"""Cached one-time stem separation and de-reverb pipeline (audio-separator + MockEngine)."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    AudioPipelineEngine,
    StemResult,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
)
from backend.config import get_settings
from backend.schemas import JobStage

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[JobStage, float, str], Awaitable[None]]


def _resolve_separator_outputs(raw_outputs: list[str], output_dir: Path) -> list[Path]:
    resolved: list[Path] = []
    for item in raw_outputs:
        p = Path(item)
        if not p.is_absolute():
            p = output_dir / p
        if p.exists():
            resolved.append(p)
    return resolved


def _classify_vocal_and_instrumental(paths: list[Path]) -> tuple[Path, Path]:
    """Identify (vocals_path, instrumental_path) from audio-separator output filenames."""
    vocals: Path | None = None
    instrumental: Path | None = None

    for p in paths:
        lower = p.name.lower()
        is_no_vocals = "no vocals" in lower or "no_vocals" in lower or "instrumental" in lower
        is_other = "(other)" in lower or "accompaniment" in lower
        is_vocals = "vocal" in lower and not is_no_vocals

        if is_vocals and vocals is None:
            vocals = p
        elif (is_no_vocals or is_other) and instrumental is None:
            instrumental = p

    if vocals is None or instrumental is None:
        names = [p.name for p in paths]
        raise RuntimeError(
            f"Could not classify vocals and instrumental stems from audio-separator outputs: {names}"
        )
    return vocals, instrumental


def _classify_dry_vocal(paths: list[Path]) -> Path:
    """Identify dry/de-reverbed vocal file from UVR-DeEcho-DeReverb outputs."""
    for p in paths:
        lower = p.name.lower()
        if any(tag in lower for tag in ("no reverb", "no_reverb", "no echo", "no_echo", "(dry)")):
            return p
    # Some DeReverb checkpoints emit a single processed stem without a "No Reverb" suffix.
    non_wet = [
        p
        for p in paths
        if "(reverb)" not in p.name.lower() and "(echo)" not in p.name.lower()
    ]
    if len(non_wet) == 1:
        return non_wet[0]
    if len(paths) == 1:
        return paths[0]
    names = [p.name for p in paths]
    raise RuntimeError(
        f"Could not identify dry vocal stem from de-reverb outputs: {names}"
    )


class _SeparatorProtocol(Protocol):
    def load_model(self, model_filename: str) -> None: ...
    def separate(self, audio_file_path: str) -> list[str]: ...


def _create_separator(output_dir: Path, sample_rate: int) -> _SeparatorProtocol:
    try:
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise RuntimeError(
            "audio-separator is not installed. Install 'audio-separator[gpu]' (or "
            "'audio-separator[cpu]') or set MOCK_AI=true in .env."
        ) from exc

    settings = get_settings()
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    return Separator(
        model_file_dir=str(settings.models_dir),
        output_dir=str(output_dir),
        output_format="WAV",
        sample_rate=sample_rate,
    )


def separate_with_audio_separator(
    source_path: Path,
    stems_dir: Path,
    *,
    model_filename: str | None = None,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> tuple[Path, Path]:
    """Run BS-RoFormer / Mel-Band RoFormer vocal separation and standardize stems to 44.1kHz f32."""
    settings = get_settings()
    model_name = model_filename or settings.separator_model
    source_audio, sr = load_audio_stereo_f32(source_path, target_sr=sample_rate)
    expected_samples = source_audio.shape[0]
    stems_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vs_sep_") as tmpdir:
        tmp_dir = Path(tmpdir)
        # Feed standardized WAV into audio-separator for deterministic alignment
        input_wav = tmp_dir / "input.wav"
        save_wav_f32(input_wav, source_audio, sr)

        sep = _create_separator(tmp_dir, sr)
        try:
            logger.info("Loading stem separation model: %s", model_name)
            sep.load_model(model_filename=model_name)
            raw_outputs = sep.separate(str(input_wav))
        finally:
            # INVARIANT: Explicitly drop separator instance before VRAM cleanup
            del sep

        resolved = _resolve_separator_outputs(list(raw_outputs), tmp_dir)
        vocals_tmp, inst_tmp = _classify_vocal_and_instrumental(resolved)

        vocals_audio, _ = load_audio_stereo_f32(vocals_tmp, target_sr=sr)
        inst_audio, _ = load_audio_stereo_f32(inst_tmp, target_sr=sr)

        vocals_raw_path = stems_dir / "vocals_raw.wav"
        instrumental_path = stems_dir / "instrumental.wav"
        save_wav_f32(vocals_raw_path, pad_or_trim_exact(vocals_audio, expected_samples), sr)
        save_wav_f32(instrumental_path, pad_or_trim_exact(inst_audio, expected_samples), sr)
        return vocals_raw_path, instrumental_path


def dereverb_with_audio_separator(
    vocals_raw_path: Path,
    vocals_dry_path: Path,
    *,
    model_filename: str | None = None,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> Path:
    """Run UVR-DeEcho-DeReverb pass on vocals_raw.wav and standardize exact sample length."""
    settings = get_settings()
    model_name = model_filename or settings.dereverb_model
    raw_audio, sr = load_audio_stereo_f32(vocals_raw_path, target_sr=sample_rate)
    expected_samples = raw_audio.shape[0]

    with tempfile.TemporaryDirectory(prefix="vs_dereverb_") as tmpdir:
        tmp_dir = Path(tmpdir)
        sep = _create_separator(tmp_dir, sr)
        try:
            logger.info("Loading de-reverb model: %s", model_name)
            sep.load_model(model_filename=model_name)
            raw_outputs = sep.separate(str(vocals_raw_path))
        finally:
            # INVARIANT: Explicitly drop de-reverb model before RVC stage loads
            del sep

        resolved = _resolve_separator_outputs(list(raw_outputs), tmp_dir)
        dry_tmp = _classify_dry_vocal(resolved)
        dry_audio, _ = load_audio_stereo_f32(dry_tmp, target_sr=sr)
        save_wav_f32(vocals_dry_path, pad_or_trim_exact(dry_audio, expected_samples), sr)
        return vocals_dry_path


async def run_stem_separation(
    source_path: Path,
    stems_dir: Path,
    engine: AudioPipelineEngine,
    progress_cb: ProgressCallback | None = None,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> StemResult:
    """Separate and de-reverb stems once per project, returning cached files on reuse."""
    stems_dir.mkdir(parents=True, exist_ok=True)
    vocals_raw_path = stems_dir / "vocals_raw.wav"
    vocals_dry_path = stems_dir / "vocals_dry.wav"
    instrumental_path = stems_dir / "instrumental.wav"

    # INVARIANT: Stem separation is strictly cached per project; switching Solo/Duet
    # or remixing never re-runs separation when valid cached stems exist.
    if vocals_dry_path.exists() and instrumental_path.exists():
        dry_audio, sr = await asyncio.to_thread(
            load_audio_stereo_f32, vocals_dry_path, sample_rate
        )
        total_samples = dry_audio.shape[0]
        return StemResult(
            vocals_raw_path=vocals_raw_path if vocals_raw_path.exists() else vocals_dry_path,
            vocals_dry_path=vocals_dry_path,
            instrumental_path=instrumental_path,
            sample_rate=sr,
            total_samples=total_samples,
            duration_sec=total_samples / float(sr),
        )

    if progress_cb:
        await progress_cb("separating", 0.15, "Separating vocals and instrumental...")

    raw_path, inst_path = await asyncio.to_thread(
        engine.separate_stems, source_path, stems_dir, sample_rate
    )
    await asyncio.to_thread(engine.cleanup_vram)

    if progress_cb:
        await progress_cb("dereverb", 0.55, "Removing reverb and echo from vocals...")

    dry_path = await asyncio.to_thread(
        engine.dereverb, raw_path, vocals_dry_path, sample_rate
    )
    await asyncio.to_thread(engine.cleanup_vram)

    # Enforce identical sample length across instrumental and dry vocal stems.
    inst_audio, sr = load_audio_stereo_f32(inst_path, target_sr=sample_rate)
    dry_audio, _ = load_audio_stereo_f32(dry_path, target_sr=sample_rate)
    target_samples = max(inst_audio.shape[0], dry_audio.shape[0])
    if inst_audio.shape[0] != target_samples:
        save_wav_f32(inst_path, pad_or_trim_exact(inst_audio, target_samples), sr)
    if dry_audio.shape[0] != target_samples:
        save_wav_f32(dry_path, pad_or_trim_exact(dry_audio, target_samples), sr)

    return StemResult(
        vocals_raw_path=raw_path,
        vocals_dry_path=dry_path,
        instrumental_path=inst_path,
        sample_rate=sr,
        total_samples=target_samples,
        duration_sec=target_samples / float(sr),
    )
