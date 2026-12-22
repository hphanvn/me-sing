"""Pluggable RVC & Stem engine implementations (MockEngine + LocalGPUEngine)."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import logging
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, sosfiltfilt

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    AudioPipelineEngine,
    VoiceModelSpec,
    ensure_mono_f32,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
)
from backend.audio.rvc_runtime import RVCv2Runtime, detect_rvc_backend
from backend.audio.separator import (
    dereverb_with_audio_separator,
    separate_with_audio_separator,
)
from backend.config import get_settings

logger = logging.getLogger(__name__)


def _voice_signature_freq(voice_id: str) -> float:
    digest = hashlib.sha256(voice_id.encode("utf-8")).digest()
    norm = int.from_bytes(digest[:2], "big") / 65535.0
    return 700.0 + norm * 1600.0


class MockEngine(AudioPipelineEngine):
    """Fast deterministic DSP engine for offline end-to-end verification without GPU weights."""

    def separate_stems(
        self,
        source_path: Path,
        stems_dir: Path,
        sample_rate: int = STANDARD_SAMPLE_RATE,
    ) -> tuple[Path, Path]:
        stereo, sr = load_audio_stereo_f32(source_path, target_sr=sample_rate)
        n_samples = stereo.shape[0]
        mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
        side = 0.5 * (stereo[:, 0] - stereo[:, 1])

        # Approximate center-channel vocal band (140 Hz - 4200 Hz) cleanly in float32.
        if n_samples > 64:
            sos_vocal = butter(4, [140.0, 4200.0], btype="bandpass", fs=sr, output="sos")
            vocals_mono = sosfiltfilt(sos_vocal, mid).astype(np.float32)
        else:
            vocals_mono = mid.astype(np.float32)

        vocals_stereo = np.stack([vocals_mono, vocals_mono], axis=-1)
        # Preserve energy balance so vocals + instrumental approximates source.
        inst_left = stereo[:, 0] - 0.72 * vocals_mono + 0.15 * side
        inst_right = stereo[:, 1] - 0.72 * vocals_mono - 0.15 * side
        instrumental = np.stack([inst_left, inst_right], axis=-1).astype(np.float32)

        vocals_raw_path = stems_dir / "vocals_raw.wav"
        instrumental_path = stems_dir / "instrumental.wav"
        save_wav_f32(vocals_raw_path, pad_or_trim_exact(vocals_stereo, n_samples), sr)
        save_wav_f32(instrumental_path, pad_or_trim_exact(instrumental, n_samples), sr)
        return vocals_raw_path, instrumental_path

    def dereverb(
        self,
        vocals_raw_path: Path,
        vocals_dry_path: Path,
        sample_rate: int = STANDARD_SAMPLE_RATE,
    ) -> Path:
        stereo, sr = load_audio_stereo_f32(vocals_raw_path, target_sr=sample_rate)
        n_samples = stereo.shape[0]
        if n_samples > 64:
            b, a = butter(2, 95.0 / (0.5 * sr), btype="highpass")
            dry_l = filtfilt(b, a, stereo[:, 0]).astype(np.float32)
            dry_r = filtfilt(b, a, stereo[:, 1]).astype(np.float32)
            dry = np.stack([dry_l, dry_r], axis=-1)
        else:
            dry = stereo
        save_wav_f32(vocals_dry_path, pad_or_trim_exact(dry, n_samples), sr)
        return vocals_dry_path

    def convert_vocal(
        self,
        vocal_mono: np.ndarray,
        sample_rate: int,
        spec: VoiceModelSpec,
    ) -> np.ndarray:
        """Apply fast deterministic spectral shift + voice formant coloration."""
        mono = ensure_mono_f32(vocal_mono)
        n_samples = mono.shape[0]
        if n_samples < 32:
            return mono.copy()

        # Simple frequency-domain pitch scaling preserving exact sample count.
        ratio = 2.0 ** (spec.pitch_shift / 12.0)
        if spec.pitch_shift != 0:
            spectrum = np.fft.rfft(mono)
            freqs = np.arange(len(spectrum), dtype=np.float32)
            src_idx = np.clip(freqs / ratio, 0.0, len(spectrum) - 1.0)
            shifted_mag = np.interp(src_idx, freqs, np.abs(spectrum))
            shifted_phase = np.interp(src_idx, freqs, np.unwrap(np.angle(spectrum)))
            converted = np.fft.irfft(
                shifted_mag * np.exp(1j * shifted_phase),
                n=n_samples,
            ).astype(np.float32)
        else:
            converted = mono.copy()

        # Add subtle deterministic formant tilt per voice_id so voices sound distinct.
        center_hz = _voice_signature_freq(spec.voice_id)
        low_hz = max(120.0, center_hz * 0.65)
        high_hz = min(sample_rate * 0.45, center_hz * 1.45)
        if n_samples > 64 and low_hz < high_hz:
            sos = butter(2, [low_hz, high_hz], btype="bandpass", fs=sample_rate, output="sos")
            formant = sosfiltfilt(sos, converted).astype(np.float32)
            blend = 0.12 + 0.18 * float(spec.index_rate)
            converted = (1.0 - blend) * converted + blend * (converted + 0.65 * formant)

        # Match input RMS envelope gently to avoid clipping.
        in_rms = float(np.sqrt(np.mean(mono**2)) + 1e-7)
        out_rms = float(np.sqrt(np.mean(converted**2)) + 1e-7)
        converted = converted * min(2.0, in_rms / out_rms)
        return pad_or_trim_exact(np.clip(converted, -0.98, 0.98), n_samples)

    def cleanup_vram(self) -> None:
        gc.collect()


class LocalGPUEngine(AudioPipelineEngine):
    """Hardware-accelerated local AI engine (CUDA -> MPS -> DirectML -> CPU)."""

    def __init__(self) -> None:
        self.device = self.detect_device()
        self._rvc_runtime = RVCv2Runtime(device=self.device)

    @staticmethod
    def detect_device() -> str:
        settings = get_settings()
        if settings.device != "auto":
            return settings.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        if importlib.util.find_spec("torch_directml") is not None:
            return "directml"
        return "cpu"

    def separate_stems(
        self,
        source_path: Path,
        stems_dir: Path,
        sample_rate: int = STANDARD_SAMPLE_RATE,
    ) -> tuple[Path, Path]:
        try:
            return separate_with_audio_separator(
                source_path=source_path,
                stems_dir=stems_dir,
                sample_rate=sample_rate,
            )
        finally:
            self.cleanup_vram()

    def dereverb(
        self,
        vocals_raw_path: Path,
        vocals_dry_path: Path,
        sample_rate: int = STANDARD_SAMPLE_RATE,
    ) -> Path:
        try:
            return dereverb_with_audio_separator(
                vocals_raw_path=vocals_raw_path,
                vocals_dry_path=vocals_dry_path,
                sample_rate=sample_rate,
            )
        finally:
            self.cleanup_vram()

    def convert_vocal(
        self,
        vocal_mono: np.ndarray,
        sample_rate: int,
        spec: VoiceModelSpec,
    ) -> np.ndarray:
        return self._rvc_runtime.convert(vocal_mono, sample_rate, spec)

    def cleanup_vram(self) -> None:
        # INVARIANT: Unload accelerator memory between separation, de-reverb, and RVC
        # stages so the full pipeline fits on 6-8GB VRAM GPUs.
        self._rvc_runtime.unload()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
                and hasattr(torch.mps, "empty_cache")
            ):
                torch.mps.empty_cache()
        except ImportError:
            pass


def audio_runtime_capabilities() -> dict[str, object]:
    """Report installed local AI/DSP backends for health & diagnostics."""
    settings = get_settings()
    rvc_backend = detect_rvc_backend()
    return {
        "detected_device": LocalGPUEngine.detect_device(),
        "separator_available": importlib.util.find_spec("audio_separator") is not None,
        "librosa_available": importlib.util.find_spec("librosa") is not None,
        "pedalboard_available": importlib.util.find_spec("pedalboard") is not None,
        "pyrubberband_available": importlib.util.find_spec("pyrubberband") is not None,
        "torch_available": importlib.util.find_spec("torch") is not None,
        "rvc_available": rvc_backend is not None,
        "rvc_backend": rvc_backend,
        "rvc_f0_method": settings.rvc_f0_method,
        "separator_model": settings.separator_model,
        "dereverb_model": settings.dereverb_model,
    }


def get_audio_engine() -> AudioPipelineEngine:
    settings = get_settings()
    if settings.mock_ai:
        return MockEngine()
    return LocalGPUEngine()
