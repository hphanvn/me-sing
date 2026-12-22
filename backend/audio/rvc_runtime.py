"""RVC v2 + RMVPE inference runtime supporting rvc-python, rvc-inferpy, and external CLI."""

from __future__ import annotations

import importlib.util
import logging
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

import numpy as np

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    VoiceModelSpec,
    ensure_mono_f32,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
)
from backend.config import get_settings

logger = logging.getLogger(__name__)


class _RvcPythonProtocol(Protocol):
    def load_model(self, model_path: str, version: str = ..., index_path: str = ...) -> None: ...
    def set_params(self, **kwargs: object) -> None: ...
    def infer_file(self, input_path: str, output_path: str) -> None: ...
    def unload_model(self) -> None: ...


def detect_rvc_backend() -> str | None:
    """Return active RVC v2 backend name ('rvc_python' | 'rvc_inferpy' | 'cli' | None)."""
    settings = get_settings()
    if settings.rvc_cli_cmd and settings.rvc_cli_cmd.strip():
        return "cli"
    if importlib.util.find_spec("rvc_python") is not None:
        return "rvc_python"
    if importlib.util.find_spec("rvc_inferpy") is not None:
        return "rvc_inferpy"
    return None


def _resolve_rvc_device_string(device: str) -> str:
    if device == "cuda":
        return "cuda:0"
    if device == "mps":
        return "mps"
    return "cpu"


def _validate_voice_files(spec: VoiceModelSpec) -> None:
    if not spec.pth_path.exists() or spec.pth_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"RVC v2 weights file missing or empty for voice '{spec.voice_id}': {spec.pth_path}"
        )
    if spec.index_path is not None and not spec.index_path.exists():
        raise FileNotFoundError(
            f"FAISS index file missing for voice '{spec.voice_id}': {spec.index_path}"
        )


def _format_cli_command(
    template: str,
    *,
    input_wav: Path,
    output_wav: Path,
    spec: VoiceModelSpec,
    f0_method: str,
    device: str,
) -> list[str]:
    """Tokenize and substitute placeholders safely without shell=True."""
    replacements = {
        "{input}": str(input_wav),
        "{output}": str(output_wav),
        "{pth}": str(spec.pth_path),
        "{index}": str(spec.index_path) if spec.index_path else "",
        "{pitch}": str(int(spec.pitch_shift)),
        "{index_rate}": f"{float(spec.index_rate):.3f}",
        "{protect}": f"{float(spec.protect):.3f}",
        "{rms_mix_rate}": f"{float(spec.rms_mix_rate):.3f}",
        "{f0_method}": f0_method,
        "{device}": device,
    }
    raw_tokens = shlex.split(template)
    argv: list[str] = []
    for tok in raw_tokens:
        substituted = tok
        for key, val in replacements.items():
            if key in substituted:
                substituted = substituted.replace(key, val)
        argv.append(substituted)
    if not argv:
        raise RuntimeError("RVC_CLI_CMD resolved to an empty command.")
    return argv


class RVCv2Runtime:
    """Stateful RVC v2 inference runtime with model reuse and explicit VRAM unloading."""

    def __init__(self, device: str) -> None:
        self.device = device
        self._rvc_py: _RvcPythonProtocol | None = None
        self._loaded_key: tuple[str, str] | None = None

    def convert(
        self,
        vocal_mono: np.ndarray,
        sample_rate: int,
        spec: VoiceModelSpec,
    ) -> np.ndarray:
        """Convert mono float32 vocal chunk using RVC v2 + RMVPE, preserving exact sample length."""
        mono = ensure_mono_f32(vocal_mono)
        n_samples = mono.shape[0]
        if n_samples < 32:
            return mono.copy()

        _validate_voice_files(spec)

        settings = get_settings()
        backend = detect_rvc_backend()
        if backend is None:
            raise RuntimeError(
                "No RVC v2 inference runtime installed. Install 'rvc-python' (or configure "
                "RVC_CLI_CMD in .env pointing to Applio/RVC), or set MOCK_AI=true in .env."
            )

        with tempfile.TemporaryDirectory(prefix="vs_rvc_") as tmpdir:
            tmp_dir = Path(tmpdir)
            in_wav = tmp_dir / "in.wav"
            out_wav = tmp_dir / "out.wav"
            save_wav_f32(in_wav, mono, sample_rate)

            if backend == "cli":
                assert settings.rvc_cli_cmd is not None
                self._run_cli(settings.rvc_cli_cmd, in_wav, out_wav, spec, settings.rvc_f0_method)
            elif backend == "rvc_python":
                self._run_rvc_python(in_wav, out_wav, spec, settings.rvc_f0_method)
            elif backend == "rvc_inferpy":
                self._run_rvc_inferpy(in_wav, out_wav, spec, settings.rvc_f0_method)

            if not out_wav.exists():
                raise RuntimeError(f"RVC v2 backend '{backend}' did not write output audio.")

            converted_stereo, _ = load_audio_stereo_f32(out_wav, target_sr=STANDARD_SAMPLE_RATE)
            converted_mono = ensure_mono_f32(converted_stereo)
            return pad_or_trim_exact(converted_mono, n_samples)

    def _run_rvc_python(
        self,
        in_wav: Path,
        out_wav: Path,
        spec: VoiceModelSpec,
        f0_method: str,
    ) -> None:
        from rvc_python.infer import RVCInference

        if self._rvc_py is None:
            rvc_dev = _resolve_rvc_device_string(self.device)
            logger.info("Initializing RVCInference on device %s", rvc_dev)
            self._rvc_py = RVCInference(device=rvc_dev)

        idx_str = str(spec.index_path) if spec.index_path else ""
        model_key = (str(spec.pth_path), idx_str)
        if self._loaded_key != model_key:
            # INVARIANT: Unload previous voice weights before loading a new voice so
            # alternating Duet voices never accumulate on 6-8GB VRAM GPUs.
            if self._loaded_key is not None and hasattr(self._rvc_py, "unload_model"):
                self._rvc_py.unload_model()
            logger.info("Loading RVC v2 voice model: %s", spec.pth_path.name)
            if idx_str:
                self._rvc_py.load_model(str(spec.pth_path), version="v2", index_path=idx_str)
            else:
                self._rvc_py.load_model(str(spec.pth_path), version="v2")
            self._loaded_key = model_key

        self._rvc_py.set_params(
            f0method=f0_method,
            f0up_key=int(spec.pitch_shift),
            index_rate=float(spec.index_rate) if idx_str else 0.0,
            protect=float(spec.protect),
            rms_mix_rate=float(spec.rms_mix_rate),
        )
        self._rvc_py.infer_file(str(in_wav), str(out_wav))

    def _run_rvc_inferpy(
        self,
        in_wav: Path,
        out_wav: Path,
        spec: VoiceModelSpec,
        f0_method: str,
    ) -> None:
        from rvc_inferpy import RVCConverter

        converter = RVCConverter(
            model_path=str(spec.pth_path),
            index_path=str(spec.index_path) if spec.index_path else None,
            device=self.device,
        )
        try:
            converter.infer_file(
                input_path=str(in_wav),
                output_path=str(out_wav),
                f0_method=f0_method,
                pitch_change=int(spec.pitch_shift),
                index_rate=float(spec.index_rate) if spec.index_path else 0.0,
                protect=float(spec.protect),
                rms_mix_rate=float(spec.rms_mix_rate),
            )
        finally:
            del converter

    def _run_cli(
        self,
        template: str,
        in_wav: Path,
        out_wav: Path,
        spec: VoiceModelSpec,
        f0_method: str,
    ) -> None:
        argv = _format_cli_command(
            template,
            input_wav=in_wav,
            output_wav=out_wav,
            spec=spec,
            f0_method=f0_method,
            device=self.device,
        )
        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"RVC CLI inference failed: {err}")

    def unload(self) -> None:
        """Unload cached RVC model weights from accelerator memory."""
        if self._rvc_py is not None:
            if hasattr(self._rvc_py, "unload_model"):
                self._rvc_py.unload_model()
            self._rvc_py = None
        self._loaded_key = None
