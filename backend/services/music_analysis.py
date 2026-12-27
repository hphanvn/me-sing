"""Backing track music analysis: Key/Scale (Krumhansl-Schmuckler or Essentia), BPM, tuning offset."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from backend.schemas import ScaleMode

logger = logging.getLogger(__name__)

ANALYSIS_SAMPLE_RATE = 22050
PITCH_CLASSES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)

_KEY_ALIASES: dict[str, str] = {
    "c": "C",
    "c#": "C#",
    "db": "C#",
    "d": "D",
    "d#": "Eb",
    "eb": "Eb",
    "e": "E",
    "f": "F",
    "f#": "F#",
    "gb": "F#",
    "g": "G",
    "g#": "Ab",
    "ab": "Ab",
    "a": "A",
    "a#": "Bb",
    "bb": "Bb",
    "b": "B",
}

# Standard Krumhansl-Schmuckler tonal hierarchy profiles
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

_MAJOR_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_INTERVALS = (0, 2, 3, 5, 7, 8, 10)


@dataclass(frozen=True)
class MusicAnalysisResult:
    detected_key: str
    detected_scale: ScaleMode
    tuning_offset_cents: float
    bpm: float
    duration_sec: float
    analysis_backend: Literal["essentia", "librosa_ks"]


def normalize_key_name(key: str) -> str:
    """Normalize key names and enharmonic spellings to canonical PITCH_CLASSES."""
    cleaned = key.strip().lower()
    if cleaned not in _KEY_ALIASES:
        raise ValueError(f"Invalid musical key '{key}'. Expected one of {', '.join(PITCH_CLASSES)}.")
    return _KEY_ALIASES[cleaned]


def build_scale_pitch_classes(key: str, scale: ScaleMode) -> tuple[int, ...]:
    """Return sorted pitch classes (0=C .. 11=B) belonging to the given key and scale."""
    canonical = normalize_key_name(key)
    root = PITCH_CLASSES.index(canonical)
    intervals = _MAJOR_INTERVALS if scale == "major" else _MINOR_INTERVALS
    return tuple(sorted((root + iv) % 12 for iv in intervals))


def _load_mono_for_analysis(beat_path: Path) -> tuple[np.ndarray, int, float]:
    info = sf.info(str(beat_path))
    duration_sec = float(info.duration)
    data, sr = sf.read(str(beat_path), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1, dtype=np.float32)
    if sr != ANALYSIS_SAMPLE_RATE and mono.shape[0] > 0:
        gcd = math.gcd(sr, ANALYSIS_SAMPLE_RATE)
        mono = np.ascontiguousarray(
            resample_poly(mono, ANALYSIS_SAMPLE_RATE // gcd, sr // gcd),
            dtype=np.float32,
        )
        sr = ANALYSIS_SAMPLE_RATE
    return mono, sr, duration_sec


def _try_essentia_key(beat_path: Path) -> tuple[str, ScaleMode] | None:
    try:
        import essentia.standard as es
    except ImportError:
        return None
    try:
        audio = es.MonoLoader(filename=str(beat_path), sampleRate=44100)()
        key, scale, _strength = es.KeyExtractor()(audio)
        norm_key = normalize_key_name(str(key))
        norm_scale: ScaleMode = "minor" if str(scale).lower() == "minor" else "major"
        return norm_key, norm_scale
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.debug("Essentia key detection failed (%s); falling back to Krumhansl-Schmuckler", exc)
        return None


def _detect_key_krumhansl(y_mono: np.ndarray, sr: int, tuning_bins: float) -> tuple[str, ScaleMode]:
    y_harm = librosa.effects.harmonic(y_mono)
    energy = float(np.sqrt(np.mean(y_harm**2)))
    if energy < 1e-5:
        return "C", "major"

    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, tuning=tuning_bins)
    profile = np.mean(chroma, axis=1).astype(np.float64)
    if float(np.std(profile)) < 1e-8:
        return "C", "major"

    best_corr = -2.0
    best_key = "C"
    best_scale: ScaleMode = "major"
    for idx, key_name in enumerate(PITCH_CLASSES):
        rot_major = np.roll(_KS_MAJOR, idx)
        rot_minor = np.roll(_KS_MINOR, idx)
        corr_maj = float(np.corrcoef(profile, rot_major)[0, 1])
        corr_min = float(np.corrcoef(profile, rot_minor)[0, 1])
        if np.isfinite(corr_maj) and corr_maj > best_corr:
            best_corr = corr_maj
            best_key = key_name
            best_scale = "major"
        if np.isfinite(corr_min) and corr_min > best_corr:
            best_corr = corr_min
            best_key = key_name
            best_scale = "minor"
    return best_key, best_scale


def _estimate_tuning_cents(y_mono: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (tuning_bins, tuning_offset_cents) clamped to [-50, +50] cents."""
    if y_mono.shape[0] < 2048 or float(np.max(np.abs(y_mono))) < 1e-5:
        return 0.0, 0.0
    try:
        bins = float(librosa.estimate_tuning(y=y_mono, sr=sr, bins_per_octave=12))
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Tuning estimation failed (%s); defaulting to 0 cents", exc)
        return 0.0, 0.0
    if not math.isfinite(bins):
        return 0.0, 0.0
    bins = max(-0.5, min(0.5, bins))
    return bins, round(bins * 100.0, 1)


def _estimate_bpm(y_mono: np.ndarray, sr: int) -> float:
    if y_mono.shape[0] < sr or float(np.max(np.abs(y_mono))) < 1e-5:
        return 120.0
    try:
        tempo, _beats = librosa.beat.beat_track(y=y_mono, sr=sr)
        bpm = float(np.atleast_1d(tempo)[0])
        if math.isfinite(bpm) and 30.0 <= bpm <= 260.0:
            return round(bpm, 1)
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("BPM estimation failed (%s); defaulting to 120.0", exc)
    return 120.0


def analyze_backing_track(beat_path: Path) -> MusicAnalysisResult:
    """Analyze backing track WAV for key, scale, reference tuning offset (cents), BPM, and duration."""
    y_mono, sr, duration_sec = _load_mono_for_analysis(beat_path)
    tuning_bins, tuning_cents = _estimate_tuning_cents(y_mono, sr)
    bpm = _estimate_bpm(y_mono, sr)

    essentia_result = _try_essentia_key(beat_path)
    if essentia_result is not None:
        detected_key, detected_scale = essentia_result
        backend: Literal["essentia", "librosa_ks"] = "essentia"
    else:
        detected_key, detected_scale = _detect_key_krumhansl(y_mono, sr, tuning_bins)
        backend = "librosa_ks"

    return MusicAnalysisResult(
        detected_key=detected_key,
        detected_scale=detected_scale,
        tuning_offset_cents=tuning_cents,
        bpm=bpm,
        duration_sec=round(duration_sec, 3),
        analysis_backend=backend,
    )
