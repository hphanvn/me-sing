"""Studio FX chain (Spotify pedalboard + pyrubberband key shift), mixing, and MP3/WAV export."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    ensure_stereo_f32,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
)
from backend.schemas import MixSettings

logger = logging.getLogger(__name__)

# INVARIANT: -1.0 dBTP master limiter ceiling (~0.89125 linear) prevents digital clipping on export.
LIMITER_CEILING = 10.0 ** (-1.0 / 20.0)


def _db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _pitch_shift_key(
    audio: np.ndarray,
    sample_rate: int,
    semitones: int,
) -> np.ndarray:
    """Transpose audio without changing duration using pyrubberband (with rubberband CLI fallback)."""
    if semitones == 0 or audio.shape[0] == 0:
        return audio

    n_samples = audio.shape[0]
    try:
        import pyrubberband as pyrb

        shifted = pyrb.pitch_shift(audio, sample_rate, n_steps=float(semitones))
        return pad_or_trim_exact(ensure_stereo_f32(shifted), n_samples)
    except (ImportError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        logger.debug("pyrubberband unavailable or failed (%s); falling back to rubberband CLI", exc)

    rb_bin = shutil.which("rubberband")
    if rb_bin is None:
        return audio
    with tempfile.TemporaryDirectory() as tmpdir:
        in_wav = Path(tmpdir) / "in.wav"
        out_wav = Path(tmpdir) / "out.wav"
        save_wav_f32(in_wav, audio, sample_rate)
        cmd = [rb_bin, "-q", "-p", str(semitones), str(in_wav), str(out_wav)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_wav.exists():
            return audio
        shifted_cli, _ = load_audio_stereo_f32(out_wav, target_sr=sample_rate)
        return pad_or_trim_exact(shifted_cli, n_samples)


def _apply_pedalboard_vocal_fx(
    vocal: np.ndarray,
    sample_rate: int,
    mix: MixSettings,
) -> np.ndarray | None:
    """Run Spotify pedalboard vocal FX chain: Highpass -> Compressor -> Reverb."""
    try:
        from pedalboard import Compressor, HighpassFilter, Pedalboard, Reverb
    except ImportError:
        return None

    plugins: list[object] = []
    if mix.highpass_hz > 20.0:
        plugins.append(HighpassFilter(cutoff_frequency_hz=float(mix.highpass_hz)))
    plugins.append(
        Compressor(
            threshold_db=-16.0,
            ratio=2.5,
            attack_ms=10.0,
            release_ms=120.0,
        )
    )
    if mix.reverb_wet > 0.001:
        wet = max(0.0, min(0.7, float(mix.reverb_wet)))
        room = max(0.1, min(0.95, float(mix.reverb_room_size)))
        plugins.append(
            Reverb(
                room_size=room,
                damping=0.5,
                wet_level=wet,
                dry_level=max(0.35, 1.0 - wet * 0.45),
                width=1.0,
            )
        )

    board = Pedalboard(plugins)
    # Pedalboard expects (channels, samples) float32; transpose in and out cleanly
    processed = board(np.ascontiguousarray(vocal.T, dtype=np.float32), sample_rate)
    return pad_or_trim_exact(ensure_stereo_f32(processed.T), vocal.shape[0])


def _apply_pedalboard_limiter(
    mixed: np.ndarray,
    sample_rate: int,
) -> np.ndarray | None:
    """Apply Spotify pedalboard -1 dBTP master Limiter."""
    try:
        from pedalboard import Limiter, Pedalboard
    except ImportError:
        return None

    board = Pedalboard([Limiter(threshold_db=-1.0, release_ms=60.0)])
    limited = board(np.ascontiguousarray(mixed.T, dtype=np.float32), sample_rate)
    out = pad_or_trim_exact(ensure_stereo_f32(limited.T), mixed.shape[0])
    # Guard against inter-sample peaks slightly above -1 dBTP
    return np.clip(out, -LIMITER_CEILING, LIMITER_CEILING).astype(np.float32)


def _apply_highpass_fallback(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    if audio.shape[0] <= 64 or cutoff_hz <= 20.0:
        return audio
    sos = butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def _apply_compressor_fallback(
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


def _apply_reverb_fallback(
    audio: np.ndarray,
    sr: int,
    wet: float,
    room_size: float,
) -> np.ndarray:
    if wet <= 0.001 or audio.shape[0] < 64:
        return audio
    wet = max(0.0, min(0.7, float(wet)))
    room = max(0.1, min(0.95, float(room_size)))
    n = audio.shape[0]
    reverb = np.zeros_like(audio, dtype=np.float32)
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


def _apply_limiter_fallback(audio: np.ndarray, ceiling: float = LIMITER_CEILING) -> np.ndarray:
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
    """Apply Spotify pedalboard FX, optional pyrubberband key shift, limit, and export MP3 or WAV."""
    vocal, sr = load_audio_stereo_f32(vocal_path, target_sr=sample_rate)
    inst, _ = load_audio_stereo_f32(instrumental_path, target_sr=sample_rate)

    target_samples = max(vocal.shape[0], inst.shape[0])
    vocal = pad_or_trim_exact(vocal, target_samples)
    inst = pad_or_trim_exact(inst, target_samples)

    if mix.key_shift != 0:
        inst = _pitch_shift_key(inst, sr, mix.key_shift)
    if vocal_extra_key_shift != 0:
        vocal = _pitch_shift_key(vocal, sr, vocal_extra_key_shift)

    # Vocal Studio FX chain: Spotify pedalboard preferred, DSP fallback when absent
    fx_vocal = _apply_pedalboard_vocal_fx(vocal, sr, mix)
    if fx_vocal is None:
        fx_vocal = _apply_highpass_fallback(vocal, sr, mix.highpass_hz)
        fx_vocal = _apply_compressor_fallback(fx_vocal)
        fx_vocal = _apply_reverb_fallback(fx_vocal, sr, mix.reverb_wet, mix.reverb_room_size)

    # Balance Vocal vs Instrumental and master-limit at -1 dBTP
    mixed = (
        fx_vocal * _db_to_gain(mix.vocal_volume_db)
        + inst * _db_to_gain(mix.instrumental_volume_db)
    ).astype(np.float32)
    mastered = _apply_pedalboard_limiter(mixed, sr)
    if mastered is None:
        mastered = _apply_limiter_fallback(mixed)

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
