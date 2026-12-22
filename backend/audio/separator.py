"""Cached one-time stem separation and de-reverb pipeline."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    AudioPipelineEngine,
    StemResult,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
)
from backend.schemas import JobStage

ProgressCallback = Callable[[JobStage, float, str], Awaitable[None]]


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
        dry_audio, sr = load_audio_stereo_f32(vocals_dry_path, target_sr=sample_rate)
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

    raw_path, inst_path = engine.separate_stems(source_path, stems_dir, sample_rate=sample_rate)

    if progress_cb:
        await progress_cb("dereverb", 0.55, "Removing reverb and echo from vocals...")

    dry_path = engine.dereverb(raw_path, vocals_dry_path, sample_rate=sample_rate)

    # Enforce identical sample length across instrumental and dry vocal stems.
    inst_audio, sr = load_audio_stereo_f32(inst_path, target_sr=sample_rate)
    dry_audio, _ = load_audio_stereo_f32(dry_path, target_sr=sample_rate)
    target_samples = max(inst_audio.shape[0], dry_audio.shape[0])
    if inst_audio.shape[0] != target_samples:
        save_wav_f32(inst_path, pad_or_trim_exact(inst_audio, target_samples), sr)
    if dry_audio.shape[0] != target_samples:
        save_wav_f32(dry_path, pad_or_trim_exact(dry_audio, target_samples), sr)

    engine.cleanup_vram()

    return StemResult(
        vocals_raw_path=raw_path,
        vocals_dry_path=dry_path,
        instrumental_path=inst_path,
        sample_rate=sr,
        total_samples=target_samples,
        duration_sec=target_samples / float(sr),
    )
