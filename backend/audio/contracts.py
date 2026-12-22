"""Audio pipeline contracts, standardized I/O, and pitch math utilities."""

from __future__ import annotations

import hashlib
import math
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# INVARIANT: Every internal stem, converted vocal, and duet buffer uses 44,100 Hz float32
# so audio tracks stay sample-exact across separation, RVC, stitching, and mixing.
STANDARD_SAMPLE_RATE = 44100


@dataclass(frozen=True)
class VoiceModelSpec:
    voice_id: str
    pth_path: Path
    index_path: Path | None
    pitch_shift: int = 0
    index_rate: float = 0.65
    protect: float = 0.33
    rms_mix_rate: float = 0.25


@dataclass(frozen=True)
class StemResult:
    vocals_raw_path: Path
    vocals_dry_path: Path
    instrumental_path: Path
    sample_rate: int
    total_samples: int
    duration_sec: float


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """Convert mono or multi-channel array into contiguous (N, 2) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return np.ascontiguousarray(arr, dtype=np.float32)


def ensure_mono_f32(audio: np.ndarray) -> np.ndarray:
    """Convert mono or stereo array into contiguous (N,) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return np.asarray(audio, dtype=np.float32)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(audio, up, down, axis=0)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def pad_or_trim_exact(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Enforce exact sample length without time-stretching."""
    current = audio.shape[0]
    if current == target_samples:
        return np.ascontiguousarray(audio, dtype=np.float32)
    if current > target_samples:
        return np.ascontiguousarray(audio[:target_samples], dtype=np.float32)
    pad_len = target_samples - current
    if audio.ndim == 1:
        pad = np.zeros(pad_len, dtype=np.float32)
    else:
        pad = np.zeros((pad_len, audio.shape[1]), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([audio, pad], axis=0), dtype=np.float32)


def load_audio_stereo_f32(
    path: Path,
    target_sr: int = STANDARD_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Load any supported audio format into standardized 44.1 kHz float32 stereo."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, OSError):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-ar",
                str(target_sr),
                "-ac",
                "2",
                "-c:a",
                "pcm_f32le",
                tmp.name,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to decode audio '{path.name}': {proc.stderr.strip()}"
                )
            data, sr = sf.read(tmp.name, dtype="float32", always_2d=True)

    stereo = ensure_stereo_f32(data)
    if sr != target_sr:
        stereo = resample_audio(stereo, sr, target_sr)
    return stereo, target_sr


def save_wav_f32(
    path: Path,
    audio: np.ndarray,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sample_rate, subtype="FLOAT")
    return path


def suggest_pitch_shift(
    source_f0_hz: float | None,
    target_f0_hz: float | None,
) -> int:
    """Suggest integer semitone shift [-12, +12] from source F0 to target voice F0."""
    if not source_f0_hz or not target_f0_hz or source_f0_hz <= 0 or target_f0_hz <= 0:
        return 0
    semitones = round(12.0 * math.log2(target_f0_hz / source_f0_hz))
    return max(-12, min(12, int(semitones)))


class AudioPipelineEngine(ABC):
    """Pluggable interface for stem separation, de-reverb, and RVC conversion."""

    @abstractmethod
    def separate_stems(
        self,
        source_path: Path,
        stems_dir: Path,
        sample_rate: int = STANDARD_SAMPLE_RATE,
    ) -> tuple[Path, Path]:
        """Return (vocals_raw_path, instrumental_path) standardized to sample_rate."""

    @abstractmethod
    def dereverb(
        self,
        vocals_raw_path: Path,
        vocals_dry_path: Path,
        sample_rate: int = STANDARD_SAMPLE_RATE,
    ) -> Path:
        """Produce dry vocal stem standardized to sample_rate and exact length."""

    @abstractmethod
    def convert_vocal(
        self,
        vocal_mono: np.ndarray,
        sample_rate: int,
        spec: VoiceModelSpec,
    ) -> np.ndarray:
        """Convert mono float32 vocal chunk and return mono float32 of exact same length."""

    @abstractmethod
    def cleanup_vram(self) -> None:
        """Release model weights and clear GPU/accelerator memory."""
