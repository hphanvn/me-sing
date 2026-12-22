"""Studio FX chain, optional master key transpose, mixing, and MP3/WAV export."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
)
from backend.schemas import MixSettings

# -1.0 dBTP limiter ceiling (~0.89125)
LIMITER_CEILING = 10.0 ** (-1.0 / 20.0)


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _pitch_shift_rubberband(
    audio: np.ndarray,
    sample_rate: int,
    semitones: int,
) -> np.ndarray:
    """Transpose audio without changing duration using rubberband CLI when available."""
    if semitones == 0 or audio.shape[0] == 0:
        return audio
    rb_bin = shutil.which("rubberband")
    if rb_bin is None:
        return audio
    n_samples = audio.shape[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        in_wav = Path(tmpdir) / "in.wav"
        out_wav = Path(tmpdir) / "out.wav"
        save_wav_f32(in_wav, audio, sample_rate)
        cmd = [rb_bin, "-q", "-p", str(semitones), str(in_wav), str(out_wav)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_wav.exists():
            return audio
        shifted, _ = load_audio_stereo_f32(out_wav, target_sr=sample_rate)
        return pad_or_trim_exact(shifted, n_samples)


def _apply_highpass(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    if audio.shape[0] <= 64 or cutoff_hz <= 20.0:
        return audio
    sos = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def _apply_gentle_compressor(
    audio: np.ndarray,
    threshold_db: float = -16.0,
    ratio: float = 2.5,
) -> np.ndarray:
    threshold = _db_to_gain(threshold_db)
    mag = np.maximum(np.abs(audio), 1e-7)
    over = mag > threshold
    gain = np.ones_like(mag, dtype=np.float32)
    gain[over] = (threshold * ((mag[over] / threshold) ** (1.0 / ratio))) / mag[over]
    return (audio * gain).astype(np.float32)


def _apply_studio_reverb(
    audio: np.ndarray,
    sr: int,
    wet: float,
    room_size: float,
) -> np.ndarray:
    """Lightweight stereo multi-tap reverb (replaced/augmented by pedalboard in M4)."""
    if wet <= 0.001 or audio.shape[0] < 64:
        return audio
    wet = max(0.0, min(0.7, float(wet)))
    room = max(0.1, min(0.95, float(room_size)))
    n = audio.shape[0]
    reverb = np.zeros_like(audio, dtype=np.float32)
    # Asymmetric L/R tap delays (ms) for natural stereo width
    taps_ms = [(29.0, 33.0, 0.52), (53.0, 61.0, 0.36), (89.0, 97.0, 0.24), (137.0, 149.0, 0.15)]
    for l_ms, r_ms, decay in taps_ms:
        d_l = int((l_ms * (0.6 + room)) * sr / 1000.0)
        d_r = int((r_ms * (0.6 + room)) * sr / 1000.0)
        gain = decay * (0.5 + 0.5 * room)
        if 0 < d_l < n:
            reverb[d_l:, 0] += audio[: n - d_l, 0] * gain
        if 0 < d_r < n:
            reverb[d_r:, 1] += audio[: n - d_r, 1] * gain
    return ((1.0 - wet) * audio + wet * reverb).astype(np.float32)


def _apply_limiter(audio: np.ndarray, ceiling: float = LIMITER_CEILING) -> np.ndarray:
    """Soft-knee -1 dBTP limiter preventing digital clipping."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= ceiling:
        return audio
    return (ceiling * np.tanh(audio / ceiling)).astype(np.float32)


def mix_and_export(
    *,
    vocal_path: Path,
    instrumental_path: Path,
    output_path: Path,
    mix: MixSettings,
    vocal_extra_key_shift: int = 0,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> Path:
    """Apply studio FX to vocal, balance with instrumental, limit, and export MP3 or WAV."""
    vocal, sr = load_audio_stereo_f32(vocal_path, target_sr=sample_rate)
    inst, _ = load_audio_stereo_f32(instrumental_path, target_sr=sample_rate)

    target_samples = max(vocal.shape[0], inst.shape[0])
    vocal = pad_or_trim_exact(vocal, target_samples)
    inst = pad_or_trim_exact(inst, target_samples)

    if mix.key_shift != 0:
        inst = _pitch_shift_rubberband(inst, sr, mix.key_shift)
    if vocal_extra_key_shift != 0:
        vocal = _pitch_shift_rubberband(vocal, sr, vocal_extra_key_shift)

    # Vocal studio FX chain
    vocal = _apply_highpass(vocal, sr, mix.highpass_hz)
    vocal = _apply_gentle_compressor(vocal)
    vocal = _apply_studio_reverb(vocal, sr, mix.reverb_wet, mix.reverb_room_size)

    # Mix & master limiter
    mixed = (
        vocal * _db_to_gain(mix.vocal_volume_db)
        + inst * _db_to_gain(mix.instrumental_volume_db)
    ).astype(np.float32)
    mastered = _apply_limiter(mixed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if mix.export_format == "wav":
        sf.write(str(output_path), mastered, sr, subtype="PCM_16")
        return output_path

    # Export 320 kbps MP3 via ffmpeg
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_wav:
        sf.write(tmp_wav.name, mastered, sr, subtype="PCM_16")
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            tmp_wav.name,
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg MP3 export failed: {proc.stderr.strip()}")
    return output_path
