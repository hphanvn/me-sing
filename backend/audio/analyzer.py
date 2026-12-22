"""Vocal analyzer using librosa pYIN for singing F0 estimation and phrase segmentation."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    ensure_mono_f32,
    load_audio_stereo_f32,
    resample_audio,
)

logger = logging.getLogger(__name__)

# Downsampled analysis rate for fast, accurate singing-voice pYIN F0 tracking (75-650 Hz)
PYIN_SAMPLE_RATE = 22050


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


def _compute_pyin_contour(
    mono: np.ndarray,
    sample_rate: int,
    fmin: float = 75.0,
    fmax: float = 650.0,
) -> tuple[np.ndarray, int, int] | None:
    """Compute a single-pass voiced F0 array (NaN where unvoiced) at PYIN_SAMPLE_RATE."""
    try:
        import librosa
    except ImportError:
        return None

    y = mono
    sr = sample_rate
    if sr > PYIN_SAMPLE_RATE and y.shape[0] > 4096:
        y = resample_audio(y, sr, PYIN_SAMPLE_RATE)
        sr = PYIN_SAMPLE_RATE

    frame_len = 2048
    hop_len = 512
    if y.shape[0] < frame_len:
        return None

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_len,
        hop_length=hop_len,
    )
    if f0 is None:
        return None

    arr = np.asarray(f0, dtype=np.float32)
    mask = np.isfinite(arr) & np.asarray(voiced_flag, dtype=bool)
    if voiced_probs is not None:
        mask &= np.asarray(voiced_probs, dtype=np.float32) >= 0.45
    filtered = np.where(mask, arr, np.nan)
    if not np.any(np.isfinite(filtered)):
        filtered = arr
    return filtered, sr, hop_len


def _estimate_median_f0_pyin(
    mono: np.ndarray,
    sample_rate: int,
    fmin: float,
    fmax: float,
) -> float | None:
    """Estimate voiced singing median F0 via librosa.pyin (probabilistic YIN)."""
    contour = _compute_pyin_contour(mono, sample_rate, fmin=fmin, fmax=fmax)
    if contour is None:
        return None
    f0_arr, _, _ = contour
    valid = f0_arr[np.isfinite(f0_arr)]
    if valid.size == 0:
        return None
    return round(float(np.median(valid)), 1)


def _estimate_median_f0_autocorr(
    mono: np.ndarray,
    sample_rate: int,
    fmin: float,
    fmax: float,
) -> float | None:
    """Fast normalized FFT-autocorrelation F0 fallback when pYIN is unavailable or unvoiced."""
    n = mono.shape[0]
    frame_len = int(0.046 * sample_rate)
    hop_len = int(0.020 * sample_rate)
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
        acf = np.fft.irfft(spec * np.conj(spec))[:frame_len]
        if acf[0] <= 1e-9:
            continue
        acf = acf / acf[0]
        region = acf[min_lag:max_lag]
        peak_offset = int(np.argmax(region))
        if float(region[peak_offset]) >= 0.35:
            f0_estimates.append(sample_rate / float(min_lag + peak_offset))

    if not f0_estimates:
        return None
    return round(float(np.median(f0_estimates)), 1)


def estimate_median_f0(
    mono: np.ndarray,
    sample_rate: int = STANDARD_SAMPLE_RATE,
    fmin: float = 75.0,
    fmax: float = 650.0,
) -> float | None:
    """Estimate voiced median fundamental frequency (Hz) using pYIN with autocorr fallback."""
    pyin_est = _estimate_median_f0_pyin(mono, sample_rate, fmin=fmin, fmax=fmax)
    if pyin_est is not None:
        return pyin_est
    return _estimate_median_f0_autocorr(mono, sample_rate, fmin=fmin, fmax=fmax)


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

    hop = int(0.02 * sample_rate)  # 20ms analysis frames
    n_frames = max(1, total_samples // hop)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed**2, axis=1))
    peak_rms = float(np.max(rms)) if len(rms) else 0.0
    if peak_rms <= 1e-6:
        return _split_long_span(0, total_samples, sample_rate, max_phrase_sec)

    # Adaptive floor: -26 dB below peak (0.05 * peak) bounded above residual noise floor
    threshold = max(0.008, peak_rms * 0.06)
    active = rms >= threshold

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

    # Step 1: bridge intra-phrase pauses shorter than min_silence_sec (0.6s)
    min_silence_samples = int(min_silence_sec * sample_rate)
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e < min_silence_samples:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    # Step 2: merge micro-pauses (< 1.2s) into 4-15s musical phrases without bridging silences >= 1.2s
    merge_gap_samples = int(merge_gap_sec * sample_rate)
    max_phrase_samples = int(max_phrase_sec * sample_rate)
    min_phrase_samples = int(min_phrase_sec * sample_rate)
    musical: list[tuple[int, int]] = [merged[0]]
    for s, e in merged[1:]:
        prev_s, prev_e = musical[-1]
        gap = s - prev_e
        combined = e - prev_s
        short_either = (prev_e - prev_s) < min_phrase_samples or (e - s) < min_phrase_samples
        if (
            gap < merge_gap_samples
            and combined <= max_phrase_samples
            and (short_either or combined <= max_phrase_samples * 0.75)
        ):
            musical[-1] = (prev_s, e)
        else:
            musical.append((s, e))

    # Step 3: split overly long continuous passages into 4-15s musical spans
    final_spans: list[tuple[int, int]] = []
    for s, e in musical:
        final_spans.extend(_split_long_span(s, e, sample_rate, max_phrase_sec))

    # Step 4: gently pad phrase edges by 40ms (clipped to neighbor midpoints) to protect breath onsets
    pad_edge = int(0.04 * sample_rate)
    padded: list[tuple[int, int]] = []
    for i, (s, e) in enumerate(final_spans):
        prev_limit = (final_spans[i - 1][1] + s) // 2 if i > 0 else 0
        next_limit = (e + final_spans[i + 1][0]) // 2 if i + 1 < len(final_spans) else total_samples
        ps = max(prev_limit, s - pad_edge)
        pe = min(next_limit, e + pad_edge)
        if pe > ps:
            padded.append((ps, pe))
    return padded


def analyze_vocals(
    vocals_dry_path: Path,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> VocalAnalysisResult:
    """Analyze track-level median F0 and singing phrases using a single-pass pYIN contour."""
    stereo, sr = load_audio_stereo_f32(vocals_dry_path, target_sr=sample_rate)
    mono = ensure_mono_f32(stereo)
    spans = detect_vocal_phrases(mono, sr)

    contour = _compute_pyin_contour(mono, sr)
    if contour is not None:
        f0_arr, f0_sr, f0_hop = contour
        valid_track = f0_arr[np.isfinite(f0_arr)]
        track_f0 = (
            round(float(np.median(valid_track)), 1)
            if valid_track.size > 0
            else _estimate_median_f0_autocorr(mono, sr, 75.0, 650.0)
        )
    else:
        f0_arr, f0_sr, f0_hop = None, sr, 512
        track_f0 = _estimate_median_f0_autocorr(mono, sr, 75.0, 650.0)

    phrases: list[AnalyzedPhrase] = []
    for idx, (start_sample, end_sample) in enumerate(spans):
        start_sec = start_sample / float(sr)
        end_sec = end_sample / float(sr)
        phrase_f0: float | None = None
        if f0_arr is not None:
            f_start = max(0, int(start_sec * f0_sr / f0_hop))
            f_end = min(len(f0_arr), max(f_start + 1, int(end_sec * f0_sr / f0_hop)))
            slice_f0 = f0_arr[f_start:f_end]
            valid_phrase = slice_f0[np.isfinite(slice_f0)]
            if valid_phrase.size > 0:
                phrase_f0 = round(float(np.median(valid_phrase)), 1)
        if phrase_f0 is None:
            phrase_f0 = _estimate_median_f0_autocorr(
                mono[start_sample:end_sample], sr, 75.0, 650.0
            ) or track_f0

        phrases.append(
            AnalyzedPhrase(
                id=uuid.uuid4().hex[:10],
                idx=idx,
                start_sec=round(start_sec, 3),
                end_sec=round(end_sec, 3),
                start_sample=start_sample,
                end_sample=end_sample,
                median_f0_hz=phrase_f0,
            )
        )

    return VocalAnalysisResult(median_f0_hz=track_f0, phrases=phrases)
