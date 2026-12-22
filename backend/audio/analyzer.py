"""Vocal analyzer for track/phrase median F0 estimation and phrase segmentation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    ensure_mono_f32,
    load_audio_stereo_f32,
)


@dataclass(frozen=True)
class AnalyzedPhrase:
    id: str
    idx: int
    start_sec: float
    end_sec: float
    start_sample: int
    end_sample: int
    median_f0_hz: float | None


@dataclass(frozen=True)
class VocalAnalysisResult:
    median_f0_hz: float | None
    phrases: list[AnalyzedPhrase]


def estimate_median_f0(
    mono: np.ndarray,
    sample_rate: int = STANDARD_SAMPLE_RATE,
    fmin: float = 75.0,
    fmax: float = 650.0,
) -> float | None:
    """Estimate voiced median fundamental frequency (Hz) via normalized autocorrelation."""
    n = mono.shape[0]
    frame_len = int(0.046 * sample_rate)  # ~2048 samples at 44.1 kHz
    hop_len = int(0.020 * sample_rate)    # 20ms hop
    if n < frame_len:
        return None

    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(frame_len // 2, int(sample_rate / fmin))
    if min_lag >= max_lag:
        return None

    window = np.hanning(frame_len).astype(np.float32)
    f0_estimates: list[float] = []
    global_rms = float(np.sqrt(np.mean(mono**2)) + 1e-8)
    energy_floor = max(1e-4, global_rms * 0.15)

    for start in range(0, n - frame_len + 1, hop_len):
        frame = mono[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame**2)))
        if rms < energy_floor:
            continue
        frame_w = (frame - float(np.mean(frame))) * window
        spec = np.fft.rfft(frame_w, n=frame_len * 2)
        acf = np.fft.irfft(spec * np.conj(spec))[: frame_len]
        if acf[0] <= 1e-9:
            continue
        acf = acf / acf[0]
        region = acf[min_lag:max_lag]
        peak_offset = int(np.argmax(region))
        peak_val = float(region[peak_offset])
        if peak_val >= 0.35:
            lag = min_lag + peak_offset
            f0_estimates.append(sample_rate / float(lag))

    if not f0_estimates:
        return None
    return round(float(np.median(f0_estimates)), 1)


def _split_long_span(
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    max_phrase_sec: float = 15.0,
    target_phrase_sec: float = 10.0,
) -> list[tuple[int, int]]:
    dur = (end_sample - start_sample) / float(sample_rate)
    if dur <= max_phrase_sec:
        return [(start_sample, end_sample)]
    chunks = max(2, round(dur / target_phrase_sec))
    step = (end_sample - start_sample) // chunks
    spans: list[tuple[int, int]] = []
    cursor = start_sample
    for i in range(chunks):
        nxt = end_sample if i == chunks - 1 else cursor + step
        if nxt > cursor:
            spans.append((cursor, nxt))
        cursor = nxt
    return spans


def detect_vocal_phrases(
    mono: np.ndarray,
    sample_rate: int = STANDARD_SAMPLE_RATE,
    min_silence_sec: float = 0.6,
    merge_gap_sec: float = 1.2,
    min_phrase_sec: float = 4.0,
    max_phrase_sec: float = 15.0,
) -> list[tuple[int, int]]:
    """Detect musical phrases (4-15s) split by silences > 0.6s, merging micro-pauses < 1.2s."""
    total_samples = mono.shape[0]
    if total_samples == 0:
        return []

    hop = int(0.02 * sample_rate)  # 20ms frames
    n_frames = max(1, total_samples // hop)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed**2, axis=1))
    peak_rms = float(np.max(rms)) if len(rms) else 0.0
    threshold = max(0.008, peak_rms * 0.08)
    active = rms >= threshold

    # Extract raw active spans
    raw_spans: list[tuple[int, int]] = []
    in_span = False
    span_start = 0
    for idx, is_active in enumerate(active):
        if is_active and not in_span:
            span_start = idx * hop
            in_span = True
        elif not is_active and in_span:
            raw_spans.append((span_start, idx * hop))
            in_span = False
    if in_span:
        raw_spans.append((span_start, total_samples))

    if not raw_spans:
        return _split_long_span(0, total_samples, sample_rate, max_phrase_sec)

    # First merge micro-silences shorter than min_silence_sec (0.6s)
    min_silence_samples = int(min_silence_sec * sample_rate)
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e < min_silence_samples:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    # Merge micro-pauses (< 1.2s) into 4-15s musical phrases without bridging silences >= 1.2s
    merge_gap_samples = int(merge_gap_sec * sample_rate)
    max_phrase_samples = int(max_phrase_sec * sample_rate)
    min_phrase_samples = int(min_phrase_sec * sample_rate)
    musical: list[tuple[int, int]] = [merged[0]]
    for s, e in merged[1:]:
        prev_s, prev_e = musical[-1]
        gap = s - prev_e
        combined = e - prev_s
        short_either = (prev_e - prev_s) < min_phrase_samples or (e - s) < min_phrase_samples
        if gap < merge_gap_samples and combined <= max_phrase_samples and (
            short_either or combined <= max_phrase_samples * 0.75
        ):
            musical[-1] = (prev_s, e)
        else:
            musical.append((s, e))

    # Split overly long continuous phrases into 4-15s musical spans
    final_spans: list[tuple[int, int]] = []
    for s, e in musical:
        final_spans.extend(_split_long_span(s, e, sample_rate, max_phrase_sec))

    return [(max(0, s), min(total_samples, e)) for s, e in final_spans if e > s]


def analyze_vocals(
    vocals_dry_path: Path,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> VocalAnalysisResult:
    """Analyze track-level median F0 and detect singing phrases with per-phrase F0."""
    stereo, sr = load_audio_stereo_f32(vocals_dry_path, target_sr=sample_rate)
    mono = ensure_mono_f32(stereo)
    track_f0 = estimate_median_f0(mono, sr)
    spans = detect_vocal_phrases(mono, sr)

    phrases: list[AnalyzedPhrase] = []
    for idx, (start_sample, end_sample) in enumerate(spans):
        slice_mono = mono[start_sample:end_sample]
        phrase_f0 = estimate_median_f0(slice_mono, sr) or track_f0
        phrases.append(
            AnalyzedPhrase(
                id=uuid.uuid4().hex[:10],
                idx=idx,
                start_sec=round(start_sample / float(sr), 3),
                end_sec=round(end_sample / float(sr), 3),
                start_sample=start_sample,
                end_sample=end_sample,
                median_f0_hz=phrase_f0,
            )
        )

    return VocalAnalysisResult(median_f0_hz=track_f0, phrases=phrases)
