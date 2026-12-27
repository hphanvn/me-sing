"""Voice profile audio sample preparation and automatic F0/vocal-type analysis."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from backend.schemas import VocalType
from backend.services.pitch_correction import F0BackendPref, extract_f0_10ms
from backend.services.youtube_service import KARAOKE_SAMPLE_RATE

MIN_SAMPLE_DURATION_SEC = 0.4
MAX_SAMPLE_DURATION_SEC = 300.0
MAX_SAMPLE_CHANNELS = 8
MAX_F0_ANALYSIS_SEC = 30.0


@dataclass(frozen=True)
class VoiceSampleAnalysis:
    """Detected fundamental frequency profile for a recorded or uploaded voice sample."""

    baseline_f0_hz: float
    vocal_type: VocalType
    duration_sec: float
    voiced_ratio: float
    f0_backend: str


def classify_vocal_type(baseline_f0_hz: float) -> VocalType:
    """Classify a singer's median speaking/singing F0 into one of 4 studio vocal ranges."""
    if baseline_f0_hz < 130.0:
        return "male_low"
    if baseline_f0_hz < 172.0:
        return "male_high"
    if baseline_f0_hz < 222.0:
        return "female_low"
    return "female_high"


def _probe_duration_sec(audio_path: Path) -> float | None:
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    try:
        val = float(proc.stdout.strip())
    except ValueError:
        return None
    return val if np.isfinite(val) and val > 0.0 else None


def _validate_duration(duration_sec: float) -> None:
    if not math.isfinite(duration_sec):
        raise ValueError("Voice sample has an invalid duration.")
    if duration_sec < MIN_SAMPLE_DURATION_SEC:
        raise ValueError(
            f"Voice sample is too short ({duration_sec:.2f}s). Record at least {MIN_SAMPLE_DURATION_SEC:.1f}s."
        )
    if duration_sec > MAX_SAMPLE_DURATION_SEC:
        raise ValueError(
            f"Voice sample is too long ({duration_sec:.1f}s). Keep it under {int(MAX_SAMPLE_DURATION_SEC)}s."
        )


def _decode_sample_mono_48k(raw_audio_path: Path, tmp_wav_path: Path) -> tuple[np.ndarray, int]:
    """Decode user voice sample to bounded 48 kHz mono float32; raise ValueError for invalid audio."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_audio_path),
            "-vn",
            "-t",
            f"{MAX_SAMPLE_DURATION_SEC + 1.0:.1f}",
            "-ar",
            str(KARAOKE_SAMPLE_RATE),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(tmp_wav_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Voice sample decoding timed out.") from exc
        except OSError as exc:
            raise RuntimeError(f"Could not execute ffmpeg: {exc}") from exc
        if proc.returncode != 0 or not tmp_wav_path.is_file():
            detail = proc.stderr.strip()[:240] or "unreadable or corrupt audio file"
            raise ValueError(f"Could not decode voice sample audio: {detail}")
        try:
            data, sr = sf.read(str(tmp_wav_path), dtype="float32")
        except (sf.LibsndfileError, OSError, RuntimeError) as exc:
            raise ValueError(f"Could not decode voice sample audio: {exc}") from exc
        arr = np.asarray(data, dtype=np.float32)
        mono = np.mean(arr, axis=1, dtype=np.float32) if arr.ndim > 1 else arr
        return np.ascontiguousarray(mono, dtype=np.float32), int(sr)

    try:
        info = sf.info(str(raw_audio_path))
    except (sf.LibsndfileError, OSError, RuntimeError) as exc:
        raise ValueError(f"Could not decode voice sample audio: {exc}") from exc
    _validate_duration(float(info.duration))
    if not (8000 <= int(info.samplerate) <= 384000):
        raise ValueError(f"Unsupported voice sample rate: {info.samplerate} Hz.")
    if not (1 <= int(info.channels) <= MAX_SAMPLE_CHANNELS):
        raise ValueError(f"Unsupported voice sample channel count: {info.channels}.")
    max_frames = math.ceil(int(info.samplerate) * (MAX_SAMPLE_DURATION_SEC + 1.0))
    try:
        data, orig_sr = sf.read(
            str(raw_audio_path),
            frames=max_frames,
            dtype="float32",
            always_2d=True,
        )
    except (sf.LibsndfileError, OSError, RuntimeError) as exc:
        raise ValueError(f"Could not decode voice sample audio: {exc}") from exc
    mono = np.mean(np.asarray(data, dtype=np.float32), axis=1, dtype=np.float32)
    if not np.all(np.isfinite(mono)):
        raise ValueError("Voice sample contains non-finite audio samples.")
    if orig_sr != KARAOKE_SAMPLE_RATE and mono.shape[0] > 0:
        gcd = math.gcd(int(orig_sr), KARAOKE_SAMPLE_RATE)
        mono = np.ascontiguousarray(
            resample_poly(mono, KARAOKE_SAMPLE_RATE // gcd, int(orig_sr) // gcd),
            dtype=np.float32,
        )
    return np.ascontiguousarray(mono, dtype=np.float32), KARAOKE_SAMPLE_RATE


def prepare_and_analyze_voice_sample(
    raw_audio_path: Path,
    dest_wav_path: Path | None,
    *,
    f0_backend: F0BackendPref = "auto",
) -> VoiceSampleAnalysis:
    """Convert raw audio into an optional 48 kHz mono PCM_16 WAV sample and estimate baseline F0 on CPU."""
    probed_dur = _probe_duration_sec(raw_audio_path)
    if probed_dur is not None:
        _validate_duration(probed_dur)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_mono = Path(tmpdir) / "sample_48k_mono.wav"
        mono, sr = _decode_sample_mono_48k(raw_audio_path, tmp_mono)

    if not np.all(np.isfinite(mono)):
        raise ValueError("Voice sample contains non-finite audio samples.")
    duration_sec = round(mono.shape[0] / float(sr), 2)
    _validate_duration(duration_sec)

    if dest_wav_path is not None:
        dest_wav_path.parent.mkdir(parents=True, exist_ok=True)
        peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        if peak > 0.99:
            mono = (mono * (0.95 / peak)).astype(np.float32)
        sf.write(str(dest_wav_path), mono, sr, subtype="PCM_16")

    # Force CPU-only F0 extraction so sample analysis never touches CUDA outside JobRunner._gpu_lock.
    cpu_f0_backend: F0BackendPref = "pyin" if f0_backend == "pyin" else "swiftf0"
    f0_window = mono[: int(MAX_F0_ANALYSIS_SEC * sr)]
    f0_hz, voiced_mask, f0_used = extract_f0_10ms(f0_window, sr, f0_backend=cpu_f0_backend)
    valid = (
        np.asarray(voiced_mask, dtype=bool)
        & np.isfinite(f0_hz)
        & (f0_hz >= 65.0)
        & (f0_hz <= 550.0)
    )
    voiced_f0 = f0_hz[valid]
    total_frames = max(1, int(f0_hz.shape[0]))

    if voiced_f0.size >= 5:
        baseline_f0 = round(float(np.median(voiced_f0)), 1)
        vocal_type = classify_vocal_type(baseline_f0)
        voiced_ratio = round(float(voiced_f0.size) / total_frames, 3)
    else:
        baseline_f0 = 145.0
        vocal_type = "male_high"
        voiced_ratio = 0.0

    return VoiceSampleAnalysis(
        baseline_f0_hz=baseline_f0,
        vocal_type=vocal_type,
        duration_sec=duration_sec,
        voiced_ratio=voiced_ratio,
        f0_backend=f0_used,
    )
