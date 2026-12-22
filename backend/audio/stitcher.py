"""Solo continuous converter and Duet context-padded stitcher with stereo blending and disk cache."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy as np

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    AudioPipelineEngine,
    VoiceModelSpec,
    ensure_mono_f32,
    ensure_stereo_f32,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
)
from backend.config import get_settings
from backend.schemas import JobStage, SegmentOut

ProgressCallback = Callable[[JobStage, float, str], Awaitable[None]]

# INVARIANT: 0.5s context padding prevents RVC boundary artifacts; 60ms equal-power
# crossfade eliminates clicks/seams at phrase boundaries.
CONTEXT_PAD_SEC = 0.5
CROSSFADE_MS = 60.0


def _cache_hash(payload: dict[str, object]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _equal_power_pan(mono: np.ndarray, pan: float) -> np.ndarray:
    """Pan mono signal using constant-power law; pan in [-1.0, +1.0]."""
    clamped = max(-1.0, min(1.0, float(pan)))
    angle = (clamped + 1.0) * (math.pi / 4.0)
    left = mono * math.cos(angle)
    right = mono * math.sin(angle)
    return np.stack([left, right], axis=-1).astype(np.float32)


def _apply_boundary_fade(segment: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply equal-power sin/cos fade-in and fade-out at segment edges."""
    n = segment.shape[0]
    if n < 4 or fade_samples <= 0:
        return segment
    f = min(fade_samples, n // 2)
    t = np.linspace(0.0, math.pi / 2.0, f, dtype=np.float32)
    fade_in = np.sin(t)[:, None]
    fade_out = np.cos(t)[:, None]
    out = segment.copy()
    out[:f] *= fade_in
    out[-f:] *= fade_out
    return out


def _blend_into_buffer(
    buffer: np.ndarray,
    segment: np.ndarray,
    start_sample: int,
    end_sample: int,
    fade_samples: int,
) -> None:
    """Blend a phrase into the pre-allocated full-length buffer with 60ms equal-power crossfade."""
    seg_len = end_sample - start_sample
    if seg_len <= 0:
        return
    seg = pad_or_trim_exact(ensure_stereo_f32(segment), seg_len)
    f = min(fade_samples, seg_len // 2)
    if f <= 0:
        buffer[start_sample:end_sample] = seg
        return

    t = np.linspace(0.0, math.pi / 2.0, f, dtype=np.float32)
    sin_w = np.sin(t)[:, None]
    cos_w = np.cos(t)[:, None]

    # Leading crossfade
    buffer[start_sample : start_sample + f] = (
        buffer[start_sample : start_sample + f] * cos_w + seg[:f] * sin_w
    )
    # Interior (direct copy when non-overlapping)
    if seg_len > 2 * f:
        buffer[start_sample + f : end_sample - f] = seg[f : seg_len - f]
    # Trailing crossfade
    buffer[end_sample - f : end_sample] = (
        buffer[end_sample - f : end_sample] * sin_w + seg[seg_len - f :] * cos_w
    )


def _convert_continuous_mono(
    mono: np.ndarray,
    sample_rate: int,
    spec: VoiceModelSpec,
    engine: AudioPipelineEngine,
    chunk_seconds: float,
) -> np.ndarray:
    """Convert a whole vocal track continuously, using 0.5s overlap-add chunking if long."""
    total_samples = mono.shape[0]
    chunk_samples = int(max(10.0, chunk_seconds) * sample_rate)
    if total_samples <= chunk_samples:
        return pad_or_trim_exact(engine.convert_vocal(mono, sample_rate, spec), total_samples)

    overlap = int(CONTEXT_PAD_SEC * sample_rate)
    step = max(sample_rate, chunk_samples - overlap)
    output = np.zeros(total_samples, dtype=np.float32)
    cursor = 0
    while cursor < total_samples:
        end = min(total_samples, cursor + chunk_samples)
        converted = pad_or_trim_exact(
            engine.convert_vocal(mono[cursor:end], sample_rate, spec),
            end - cursor,
        )
        if cursor == 0:
            output[cursor:end] = converted
        else:
            f = min(overlap, end - cursor)
            t = np.linspace(0.0, math.pi / 2.0, f, dtype=np.float32)
            output[cursor : cursor + f] = (
                output[cursor : cursor + f] * np.cos(t) + converted[:f] * np.sin(t)
            )
            if end - cursor > f:
                output[cursor + f : end] = converted[f:]
        if end >= total_samples:
            break
        cursor += step
    return output


async def render_solo_vocal(
    *,
    project_id: str,
    vocals_dry_path: Path,
    cache_dir: Path,
    voice_spec: VoiceModelSpec,
    key_shift: int,
    engine: AudioPipelineEngine,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Convert whole dry vocal stem continuously with content-addressed disk caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    effective_pitch = max(-12, min(12, voice_spec.pitch_shift + key_shift))
    cache_key = _cache_hash(
        {
            "mode": "solo",
            "project_id": project_id,
            "voice_id": voice_spec.voice_id,
            "pitch_shift": effective_pitch,
            "index_rate": round(voice_spec.index_rate, 3),
            "protect": round(voice_spec.protect, 3),
            "rms_mix_rate": round(voice_spec.rms_mix_rate, 3),
            "key_shift": key_shift,
        }
    )
    cached_path = cache_dir / f"solo_{cache_key}.wav"
    if cached_path.exists():
        if progress_cb:
            await progress_cb("converting", 0.72, "Using cached solo converted vocal...")
        return cached_path

    if progress_cb:
        await progress_cb("converting", 0.25, "Converting full vocal track (Solo mode)...")

    stereo, sr = load_audio_stereo_f32(vocals_dry_path, target_sr=STANDARD_SAMPLE_RATE)
    total_samples = stereo.shape[0]
    mono = ensure_mono_f32(stereo)
    effective_spec = VoiceModelSpec(
        voice_id=voice_spec.voice_id,
        pth_path=voice_spec.pth_path,
        index_path=voice_spec.index_path,
        pitch_shift=effective_pitch,
        index_rate=voice_spec.index_rate,
        protect=voice_spec.protect,
        rms_mix_rate=voice_spec.rms_mix_rate,
    )
    settings = get_settings()
    converted_mono = _convert_continuous_mono(
        mono,
        sr,
        effective_spec,
        engine,
        chunk_seconds=settings.solo_chunk_seconds,
    )
    converted_stereo = ensure_stereo_f32(pad_or_trim_exact(converted_mono, total_samples))
    save_wav_f32(cached_path, converted_stereo, sr)
    engine.cleanup_vram()

    if progress_cb:
        await progress_cb("converting", 0.75, "Solo vocal conversion complete.")
    return cached_path


def _convert_padded_segment(
    *,
    project_id: str,
    full_mono: np.ndarray,
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    spec: VoiceModelSpec,
    key_shift: int,
    cache_dir: Path,
    engine: AudioPipelineEngine,
) -> np.ndarray:
    """Convert one duet phrase with +0.5s context padding and per-segment disk cache."""
    effective_pitch = max(-12, min(12, spec.pitch_shift + key_shift))
    seg_key = _cache_hash(
        {
            "mode": "duet_seg",
            "project_id": project_id,
            "start_sample": start_sample,
            "end_sample": end_sample,
            "voice_id": spec.voice_id,
            "pitch_shift": effective_pitch,
            "index_rate": round(spec.index_rate, 3),
            "protect": round(spec.protect, 3),
            "key_shift": key_shift,
        }
    )
    seg_cache_path = cache_dir / f"seg_{seg_key}.wav"
    seg_len = end_sample - start_sample
    if seg_cache_path.exists():
        cached, _ = load_audio_stereo_f32(seg_cache_path, target_sr=sample_rate)
        return pad_or_trim_exact(ensure_mono_f32(cached), seg_len)

    pad = int(CONTEXT_PAD_SEC * sample_rate)
    padded_start = max(0, start_sample - pad)
    padded_end = min(full_mono.shape[0], end_sample + pad)
    padded_slice = full_mono[padded_start:padded_end]

    effective_spec = VoiceModelSpec(
        voice_id=spec.voice_id,
        pth_path=spec.pth_path,
        index_path=spec.index_path,
        pitch_shift=effective_pitch,
        index_rate=spec.index_rate,
        protect=spec.protect,
        rms_mix_rate=spec.rms_mix_rate,
    )
    converted_padded = pad_or_trim_exact(
        engine.convert_vocal(padded_slice, sample_rate, effective_spec),
        padded_end - padded_start,
    )
    trim_offset = start_sample - padded_start
    trimmed = pad_or_trim_exact(
        converted_padded[trim_offset : trim_offset + seg_len],
        seg_len,
    )
    save_wav_f32(seg_cache_path, trimmed, sample_rate)
    return trimmed


async def render_duet_vocal(
    *,
    project_id: str,
    vocals_dry_path: Path,
    cache_dir: Path,
    segments: list[SegmentOut],
    voice_lookup: dict[str, tuple[Path, Path | None, float]],
    key_shift: int,
    engine: AudioPipelineEngine,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Stitch duet phrases into an exact-length zero buffer with stereo blending."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stereo_dry, sr = load_audio_stereo_f32(vocals_dry_path, target_sr=STANDARD_SAMPLE_RATE)
    total_samples = stereo_dry.shape[0]
    full_mono = ensure_mono_f32(stereo_dry)

    # INVARIANT: Pre-allocate exact-length zero buffer and anchor each segment at
    # [start_sample, end_sample]; never concatenate slices sequentially.
    master_buffer = np.zeros((total_samples, 2), dtype=np.float32)
    fade_samples = int((CROSSFADE_MS / 1000.0) * sr)

    total_segs = max(1, len(segments))
    for i, seg in enumerate(segments):
        s = max(0, min(total_samples, seg.start_sample))
        e = max(s, min(total_samples, seg.end_sample))
        if e <= s or seg.mode == "mute":
            continue

        if progress_cb:
            frac = 0.15 + 0.60 * ((i + 1) / float(total_segs))
            await progress_cb(
                "converting",
                frac,
                f"Rendering phrase {i + 1}/{total_segs} ({seg.mode})...",
            )

        if seg.mode == "original" or not seg.voices:
            orig_slice = stereo_dry[s:e]
            _blend_into_buffer(master_buffer, orig_slice, s, e, fade_samples)
            continue

        active_voices = seg.voices[:1] if seg.mode == "single" else seg.voices
        rendered_tracks: list[np.ndarray] = []
        for assignment in active_voices:
            if assignment.voice_id not in voice_lookup:
                continue
            pth_path, index_path, rms_mix_rate = voice_lookup[assignment.voice_id]
            spec = VoiceModelSpec(
                voice_id=assignment.voice_id,
                pth_path=pth_path,
                index_path=index_path,
                pitch_shift=assignment.pitch_shift,
                index_rate=assignment.index_rate,
                protect=assignment.protect,
                rms_mix_rate=rms_mix_rate,
            )
            converted = _convert_padded_segment(
                project_id=project_id,
                full_mono=full_mono,
                start_sample=s,
                end_sample=e,
                sample_rate=sr,
                spec=spec,
                key_shift=key_shift,
                cache_dir=cache_dir,
                engine=engine,
            )
            rendered_tracks.append(converted * _db_to_linear(assignment.gain_db))

        if not rendered_tracks:
            continue

        if len(rendered_tracks) == 1:
            stereo_seg = ensure_stereo_f32(rendered_tracks[0])
        else:
            # INVARIANT: Symmetrical stereo pan across [-spread, +spread] and
            # 1 / sqrt(N) energy normalization prevent duet clipping.
            n_voices = len(rendered_tracks)
            spread = max(0.0, min(0.4, float(seg.stereo_spread)))
            pans = np.linspace(-spread, spread, n_voices)
            norm = 1.0 / math.sqrt(float(n_voices))
            stereo_seg = np.zeros((e - s, 2), dtype=np.float32)
            for track, pan in zip(rendered_tracks, pans, strict=True):
                stereo_seg += _equal_power_pan(track, float(pan)) * norm

        stereo_seg = _apply_boundary_fade(stereo_seg, min(fade_samples // 2, 256))
        _blend_into_buffer(master_buffer, stereo_seg, s, e, fade_samples)

    duet_hash = _cache_hash(
        {
            "mode": "duet_master",
            "project_id": project_id,
            "key_shift": key_shift,
            "segments": [s.model_dump() for s in segments],
        }
    )
    out_path = cache_dir / f"duet_{duet_hash}.wav"
    save_wav_f32(out_path, pad_or_trim_exact(master_buffer, total_samples), sr)
    engine.cleanup_vram()
    return out_path
