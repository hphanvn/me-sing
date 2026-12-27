"""Stage A (Sync, Cleanup, Breath Control) and Stage C (Vocal Chain, Mid-Ducking, LUFS Mastering, MP3)."""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from scipy.signal import butter, istft, resample_poly, sosfiltfilt, stft

from backend.schemas import JobStage, ScaleMode, VocalStyle
from backend.services.pitch_correction import (
    HOP_SEC,
    F0BackendPref,
    PitchCorrectionResult,
    ShifterBackendPref,
    correct_vocal_pitch,
)
from backend.services.vocal_chain import (
    _ensure_stereo,
    _envelope_follower,
    _lin_to_db,
    _pad_or_trim,
    apply_studio_vocal_chain,
)

logger = logging.getLogger(__name__)

# INVARIANT: -1.0 dBFS true-peak ceiling (~0.89125 linear) guarantees zero clipping on MP3 export.
TRUE_PEAK_CEILING_DB = -1.0
TRUE_PEAK_CEILING = 10.0 ** (TRUE_PEAK_CEILING_DB / 20.0)
BREATH_ATTENUATION_DB = -7.0
BREATH_GAIN = 10.0 ** (BREATH_ATTENUATION_DB / 20.0)
MAX_MID_DUCK_DB = 2.5

DenoiseBackendPref = Literal["auto", "deepfilternet", "noisereduce", "spectral_gate"]
ProgressHook = Callable[[JobStage, float, str], None]


@dataclass(frozen=True)
class KaraokePipelineResult:
    final_mix_path: Path
    raw_mix_path: Path
    sample_rate: int
    duration_sec: float
    key_used: str
    scale_used: ScaleMode
    tuning_offset_cents: float
    latency_offset_ms: float
    correction_strength: float
    reverb_amount: float
    vocal_gain_db: float
    auto_vocal_gain_db: float
    integrated_lufs: float
    true_peak_dbfs: float
    denoise_backend: str
    fx_backend: str
    pitch: PitchCorrectionResult
    vocal_style: VocalStyle = "natural"


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _resample_array(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or audio.shape[0] == 0:
        return np.asarray(audio, dtype=np.float32)
    try:
        import soxr

        return np.ascontiguousarray(
            soxr.resample(audio, orig_sr, target_sr, quality="VHQ"),
            dtype=np.float32,
        )
    except (ImportError, RuntimeError, ValueError):
        gcd = math.gcd(orig_sr, target_sr)
        return np.ascontiguousarray(
            resample_poly(audio, target_sr // gcd, orig_sr // gcd, axis=0),
            dtype=np.float32,
        )


def load_beat_stereo_f32(beat_path: Path, sample_rate: int = 48000) -> tuple[np.ndarray, int]:
    """Load backing track as (N, 2) float32 at target sample_rate."""
    data, sr = sf.read(str(beat_path), dtype="float32", always_2d=True)
    stereo = _ensure_stereo(data)
    if sr != sample_rate:
        stereo = _resample_array(stereo, sr, sample_rate)
    return stereo, sample_rate


def load_and_align_vocal(
    vocal_path: Path,
    target_samples: int,
    latency_offset_ms: float = 0.0,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Decode vocal to mono float32 at sample_rate and align sample-accurately by latency_offset_ms."""
    try:
        data, sr = sf.read(str(vocal_path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, OSError, RuntimeError):
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError(f"Cannot decode vocal file '{vocal_path.name}' without ffmpeg.")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_wav = Path(tmpdir) / "decoded.wav"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(vocal_path),
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-c:a",
                "pcm_f32le",
                str(tmp_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg vocal decode failed: {proc.stderr.strip()}")
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)

    mono = np.mean(data, axis=1, dtype=np.float32)
    if sr != sample_rate:
        mono = _resample_array(mono, sr, sample_rate)

    # Positive latency_offset_ms delays the vocal (prepends zeros); negative advances it (trims start).
    shift_samples = round(latency_offset_ms * sample_rate / 1000.0)
    if shift_samples > 0:
        mono = np.pad(mono, (shift_samples, 0), mode="constant")
    elif shift_samples < 0:
        trim = abs(shift_samples)
        mono = mono[trim:] if trim < mono.shape[0] else np.zeros(0, dtype=np.float32)

    return _pad_or_trim(mono, target_samples)


def _try_deepfilternet(vocal: np.ndarray, sample_rate: int, strength: float = 0.50) -> np.ndarray | None:
    try:
        import torch
        from df.enhance import enhance, init_df
    except ImportError:
        return None
    model = None
    tensor = None
    enhanced = None
    try:
        model, df_state, _ = init_df()
        df_sr = int(df_state.sr())
        work = _resample_array(vocal, sample_rate, df_sr) if sample_rate != df_sr else vocal
        tensor = torch.from_numpy(work).float().unsqueeze(0)
        atten_db = 6.0 + 12.0 * strength
        enhanced = enhance(model, df_state, tensor, atten_lim_db=atten_db)
        out = enhanced.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if df_sr != sample_rate:
            out = _resample_array(out, df_sr, sample_rate)
        return _pad_or_trim(out, vocal.shape[0])
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.debug("DeepFilterNet cleanup failed (%s); falling back", exc)
        return None
    finally:
        del enhanced, tensor, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _try_noisereduce(vocal: np.ndarray, sample_rate: int, strength: float = 0.50) -> np.ndarray | None:
    try:
        import noisereduce as nr
    except ImportError:
        return None
    try:
        prop = 0.25 + 0.60 * strength
        cleaned = nr.reduce_noise(
            y=vocal,
            sr=sample_rate,
            stationary=False,
            prop_decrease=prop,
            n_fft=2048,
            freq_mask_smooth_hz=500,
        )
        return _pad_or_trim(np.asarray(cleaned, dtype=np.float32), vocal.shape[0])
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("noisereduce cleanup failed (%s); falling back to spectral gate", exc)
        return None


def _gentle_spectral_gate(vocal: np.ndarray, sample_rate: int, strength: float = 0.50) -> np.ndarray:
    """Gentle STFT soft-floor attenuation tapered off above 8 kHz to preserve vocal air."""
    if vocal.shape[0] < 2048:
        return vocal.copy()
    floor_db = -(4.0 + 10.0 * strength)
    freqs, _times, zxx = stft(vocal, fs=sample_rate, nperseg=1024, noverlap=768)
    mag = np.abs(zxx)
    noise_floor = np.percentile(mag, 15, axis=1, keepdims=True) + 1e-8
    snr = mag / noise_floor
    gain = np.clip((snr - 1.2) / 2.2, _db_to_lin(floor_db), 1.0)
    # Taper gate strength above 8 kHz so natural breathiness/air stays open.
    air_weight = np.clip((freqs - 8000.0) / 4000.0, 0.0, 1.0)[:, None]
    gain = gain * (1.0 - air_weight) + 1.0 * air_weight
    _, out = istft(zxx * gain, fs=sample_rate, nperseg=1024, noverlap=768)
    return _pad_or_trim(np.asarray(out, dtype=np.float32), vocal.shape[0])


def cleanup_vocal_noise(
    vocal: np.ndarray,
    sample_rate: int,
    backend: DenoiseBackendPref = "auto",
    strength: float = 0.50,
) -> tuple[np.ndarray, str]:
    """Run gentle noise cleanup while preserving upper-frequency vocal air."""
    clamped = max(0.0, min(1.0, float(strength)))
    if clamped <= 0.01 or vocal.shape[0] == 0 or float(np.max(np.abs(vocal))) < 1e-5:
        return vocal.copy(), "bypass"

    if backend in ("auto", "deepfilternet"):
        out = _try_deepfilternet(vocal, sample_rate, strength=clamped)
        if out is not None:
            return out, "deepfilternet"
    if backend in ("auto", "noisereduce"):
        out = _try_noisereduce(vocal, sample_rate, strength=clamped)
        if out is not None:
            return out, "noisereduce"
    return _gentle_spectral_gate(vocal, sample_rate, strength=clamped), "spectral_gate"


def attenuate_breaths(
    vocal: np.ndarray,
    sample_rate: int,
    voiced_mask_10ms: np.ndarray | None = None,
) -> np.ndarray:
    """Attenuate unvoiced inhale/breath segments by 7 dB using smooth 30 ms cosine ramps.

    INVARIANT: Never hard-gate breaths to digital silence; always apply smooth -7 dB dip
    so the vocal sounds natural and human.
    """
    n_samples = vocal.shape[0]
    hop = max(1, round(HOP_SEC * sample_rate))
    win = hop * 2
    n_frames = max(1, math.ceil(n_samples / hop))
    if n_samples < win or float(np.max(np.abs(vocal))) < 1e-5:
        return vocal.copy()

    padded = np.pad(vocal, (win // 2, win), mode="constant")
    freqs = np.fft.rfftfreq(win, d=1.0 / sample_rate)
    band_mask = (freqs >= 300.0) & (freqs <= 8000.0)
    window = np.hanning(win).astype(np.float32)

    rms = np.zeros(n_frames, dtype=np.float32)
    flatness = np.zeros(n_frames, dtype=np.float32)
    centroid = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        frame = padded[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        spec = np.abs(np.fft.rfft(frame * window)) + 1e-10
        spec_band = spec[band_mask]
        power = spec * spec
        geo = float(np.exp(np.mean(np.log(spec_band))))
        ari = float(np.mean(spec_band))
        flatness[i] = geo / max(ari, 1e-10)
        centroid[i] = float(np.sum(freqs * power) / np.sum(power))

    active_rms = rms[rms > 1e-4]
    if active_rms.size == 0:
        return vocal.copy()
    ref_rms = float(np.percentile(active_rms, 85))
    low_floor = max(1e-4, ref_rms * 0.025)
    high_ceil = ref_rms * 0.42

    unvoiced = np.ones(n_frames, dtype=bool)
    if voiced_mask_10ms is not None and voiced_mask_10ms.size > 0:
        m_len = min(n_frames, voiced_mask_10ms.size)
        unvoiced[:m_len] = ~voiced_mask_10ms[:m_len]

    candidate = (
        unvoiced
        & (rms >= low_floor)
        & (rms <= high_ceil)
        & (flatness >= 0.15)
        & (centroid >= 500.0)
        & (centroid <= 5500.0)
    )

    # Keep breath regions between 80 ms and 1200 ms (8..120 frames at 10 ms hop)
    breath_mask = np.zeros(n_frames, dtype=bool)
    idx = 0
    while idx < n_frames:
        if not candidate[idx]:
            idx += 1
            continue
        start = idx
        while idx < n_frames and candidate[idx]:
            idx += 1
        length = idx - start
        if 8 <= length <= 120:
            breath_mask[start:idx] = True

    if not np.any(breath_mask):
        return vocal.copy()

    # Expand gain curve to samples and smooth with a 30 ms cosine ramp kernel
    frame_gain = np.where(breath_mask, BREATH_GAIN, 1.0).astype(np.float32)
    sample_idx = np.minimum(np.arange(n_samples) // hop, n_frames - 1)
    gain_curve = frame_gain[sample_idx]
    ramp_len = max(1, round(0.030 * sample_rate))
    kernel = np.hanning(ramp_len * 2 + 1).astype(np.float32)
    kernel /= float(np.sum(kernel))
    smooth_gain = np.convolve(np.pad(gain_curve, ramp_len, mode="edge"), kernel, mode="valid")[:n_samples]
    smooth_gain = np.clip(smooth_gain, BREATH_GAIN, 1.0).astype(np.float32)
    return np.ascontiguousarray(vocal * smooth_gain, dtype=np.float32)


def apply_dynamic_mid_ducking(
    beat_stereo: np.ndarray,
    vocal_mono: np.ndarray,
    sample_rate: int,
    max_duck_db: float = MAX_MID_DUCK_DB,
) -> np.ndarray:
    """Dynamically carve up to -2.5 dB from beat 1-3 kHz band whenever the vocal is active."""
    if beat_stereo.shape[0] < 128 or float(np.max(np.abs(vocal_mono))) < 1e-5:
        return beat_stereo.copy()

    env = _envelope_follower(vocal_mono, sample_rate, attack_ms=15.0, release_ms=120.0)
    active = env[env > 1e-4]
    if active.size == 0:
        return beat_stereo.copy()
    ref = float(np.percentile(active, 80))
    activity = np.clip((env - ref * 0.12) / max(ref * 0.65, 1e-5), 0.0, 1.0)
    duck_db = -abs(max_duck_db) * activity
    duck_gain = np.power(10.0, duck_db / 20.0).astype(np.float32)

    sos_mid = butter(2, [1000.0, 3000.0], btype="bandpass", fs=sample_rate, output="sos")
    beat_mid = sosfiltfilt(sos_mid, beat_stereo, axis=0).astype(np.float32)
    beat_rest = beat_stereo - beat_mid
    return np.ascontiguousarray(beat_rest + beat_mid * duck_gain[:, None], dtype=np.float32)


def auto_match_vocal_gain(
    vocal_stereo: np.ndarray,
    beat_stereo: np.ndarray,
    sample_rate: int,
    user_gain_db: float = 0.0,
) -> float:
    """Return total vocal gain (dB): auto-balance ~1.5 dB above beat 1-3 kHz presence + user_gain_db."""
    v_mono = np.mean(vocal_stereo, axis=1, dtype=np.float32)
    b_mono = np.mean(beat_stereo, axis=1, dtype=np.float32)
    v_abs = np.abs(v_mono)
    peak = float(np.max(v_abs)) if v_abs.size else 0.0
    if peak < 1e-5:
        return float(max(-6.0, min(6.0, user_gain_db)))

    mask = v_abs >= peak * 0.08
    if int(np.sum(mask)) < 64:
        mask = np.ones_like(v_mono, dtype=bool)

    if b_mono.shape[0] > 128:
        sos_mid = butter(2, [1000.0, 3000.0], btype="bandpass", fs=sample_rate, output="sos")
        b_mid = sosfiltfilt(sos_mid, b_mono).astype(np.float32)
    else:
        b_mid = b_mono

    v_rms = float(np.sqrt(np.mean(v_mono[mask] ** 2) + 1e-12))
    b_mid_rms = float(np.sqrt(np.mean(b_mid[mask] ** 2) + 1e-12))
    b_broad_rms = float(np.sqrt(np.mean(b_mono[mask] ** 2) + 1e-12))
    ref_inst_rms = max(b_mid_rms, b_broad_rms * 0.28, 1e-4)

    auto_db = (_lin_to_db(ref_inst_rms) + 1.5) - _lin_to_db(v_rms)
    auto_db = max(-18.0, min(18.0, auto_db))
    clamped_user = max(-6.0, min(6.0, float(user_gain_db)))
    return auto_db + clamped_user


def _apply_true_peak_limiter(stereo: np.ndarray, sample_rate: int) -> np.ndarray:
    try:
        from pedalboard import Limiter, Pedalboard

        board = Pedalboard([Limiter(threshold_db=TRUE_PEAK_CEILING_DB, release_ms=60.0)])
        out = board(np.ascontiguousarray(stereo.T, dtype=np.float32), sample_rate).T
        out = _pad_or_trim(_ensure_stereo(out), stereo.shape[0])
        return np.clip(out, -TRUE_PEAK_CEILING, TRUE_PEAK_CEILING).astype(np.float32)
    except ImportError:
        pass

    peak_per_sample = np.max(np.abs(stereo), axis=1)
    env = _envelope_follower(peak_per_sample, sample_rate, attack_ms=1.0, release_ms=60.0, mode="peak")
    gain = np.where(env > TRUE_PEAK_CEILING, TRUE_PEAK_CEILING / np.maximum(env, 1e-8), 1.0)
    limited = (stereo * gain[:, None]).astype(np.float32)

    # C1-continuous soft-knee above knee (~-3.5 dBFS) asymptoting to TRUE_PEAK_CEILING (-1.0 dBFS).
    # Samples below knee pass through bit-exact with zero distortion or step discontinuity.
    knee = 0.75 * TRUE_PEAK_CEILING
    span = TRUE_PEAK_CEILING - knee
    mag = np.abs(limited)
    over = mag > knee
    if np.any(over):
        shaped = knee + span * np.tanh((mag[over] - knee) / span)
        limited[over] = np.sign(limited[over]) * shaped
    return np.clip(limited, -TRUE_PEAK_CEILING, TRUE_PEAK_CEILING).astype(np.float32)


def _measure_lufs(stereo: np.ndarray, sample_rate: int) -> float | None:
    if stereo.shape[0] < int(0.45 * sample_rate) or float(np.max(np.abs(stereo))) < 1e-6:
        return None
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sample_rate)
        loudness = float(meter.integrated_loudness(stereo.astype(np.float64)))
        if math.isfinite(loudness) and loudness > -70.0:
            return loudness
    except (ImportError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("pyloudnorm measurement failed (%s)", exc)
    return None


def master_normalize_and_limit(
    mix_stereo: np.ndarray,
    sample_rate: int,
    target_lufs: float = -14.0,
) -> tuple[np.ndarray, float, float]:
    """Normalize integrated loudness to target_lufs (-14.0 LUFS) and apply -1.0 dBFS limiter."""
    work = np.ascontiguousarray(mix_stereo, dtype=np.float32)
    if work.shape[0] == 0 or float(np.max(np.abs(work))) < 1e-6:
        return work, -70.0, -120.0

    # Pass 1: loudness normalize -> true-peak limit
    cur_lufs = _measure_lufs(work, sample_rate)
    if cur_lufs is not None:
        gain_db = max(-24.0, min(24.0, target_lufs - cur_lufs))
        work = (work * _db_to_lin(gain_db)).astype(np.float32)
    else:
        rms = float(np.sqrt(np.mean(work * work) + 1e-12))
        work = (work * (_db_to_lin(target_lufs - 3.0) / rms)).astype(np.float32)

    work = _apply_true_peak_limiter(work, sample_rate)

    # Pass 2: gentle makeup if limiting pulled integrated loudness below target by > 0.5 LU
    after_lufs = _measure_lufs(work, sample_rate)
    if after_lufs is not None and (target_lufs - after_lufs) > 0.5:
        makeup = min(6.0, target_lufs - after_lufs)
        work = _apply_true_peak_limiter((work * _db_to_lin(makeup)).astype(np.float32), sample_rate)
        after_lufs = _measure_lufs(work, sample_rate)

    # Verify 4x oversampled true peak <= -1.0 dBTP in chunked 5s blocks to keep RAM bounded.
    peak_lin = float(np.max(np.abs(work))) if work.size else 0.0
    if work.shape[0] >= 32:
        chunk_n = max(1024, sample_rate * 5)
        overlap = 128
        true_peak = peak_lin
        for start in range(0, work.shape[0], chunk_n):
            seg_s = max(0, start - overlap)
            seg_e = min(work.shape[0], start + chunk_n + overlap)
            oversampled = resample_poly(work[seg_s:seg_e], 4, 1, axis=0)
            trim_s = (start - seg_s) * 4
            trim_e = trim_s + min(chunk_n, work.shape[0] - start) * 4
            block_peak = float(np.max(np.abs(oversampled[trim_s:trim_e])))
            true_peak = max(true_peak, block_peak)
    else:
        true_peak = peak_lin
    if true_peak > TRUE_PEAK_CEILING:
        work = (work * (TRUE_PEAK_CEILING / true_peak)).astype(np.float32)
        true_peak = TRUE_PEAK_CEILING
        after_lufs = _measure_lufs(work, sample_rate)

    final_lufs = round(after_lufs if after_lufs is not None else target_lufs, 2)
    final_peak_db = round(_lin_to_db(true_peak), 2)
    return np.ascontiguousarray(work, dtype=np.float32), final_lufs, final_peak_db


def export_mp3_320k(audio_stereo: np.ndarray, sample_rate: int, output_path: Path) -> Path:
    """Export stereo float32 audio as 320 kbps CBR MP3 via ffmpeg atomically."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg is required for 320 kbps MP3 export.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as tmpdir:
        tmp_wav = Path(tmpdir) / "master.wav"
        tmp_mp3 = Path(tmpdir) / "export.mp3"
        sf.write(str(tmp_wav), np.clip(audio_stereo, -1.0, 1.0), sample_rate, subtype="PCM_24")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_wav),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(tmp_mp3),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg 320 kbps MP3 export failed: {proc.stderr.strip()}")
        tmp_mp3.replace(output_path)
    return output_path


def run_karaoke_enhancement_pipeline(
    *,
    beat_path: Path,
    vocal_path: Path,
    output_dir: Path,
    key: str,
    scale: ScaleMode,
    tuning_offset_cents: float = 0.0,
    latency_offset_ms: float = 0.0,
    correction_strength: float = 0.70,
    reverb_amount: float = 0.25,
    vocal_gain_db: float = 0.0,
    vocal_style: VocalStyle = "natural",
    deadband_cents: float = 18.0,
    max_shift_cents: float = 180.0,
    target_lufs: float = -14.0,
    sample_rate: int = 48000,
    shifter_backend: ShifterBackendPref = "rubberband",
    f0_backend: F0BackendPref = "auto",
    denoise_backend: DenoiseBackendPref = "auto",
    background_cleanup_strength: float = 0.50,
    progress_cb: ProgressHook | None = None,
) -> KaraokePipelineResult:
    """Execute complete offline Stage A -> B -> C pipeline and export final_mix.mp3 & raw_mix.mp3."""
    def report(stage: JobStage, progress: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, progress, msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    report("sync_cleanup", 0.10, "Aligning vocal latency and cleaning background noise...")
    beat_stereo, sr = load_beat_stereo_f32(beat_path, sample_rate=sample_rate)
    target_samples = beat_stereo.shape[0]
    aligned_raw = load_and_align_vocal(
        vocal_path=vocal_path,
        target_samples=target_samples,
        latency_offset_ms=latency_offset_ms,
        sample_rate=sr,
    )
    cleaned, denoise_used = cleanup_vocal_noise(
        aligned_raw,
        sr,
        backend=denoise_backend,
        strength=background_cleanup_strength,
    )

    report("pitch_correction", 0.35, "Tracking notes and applying transparent pitch correction...")
    pitch_res = correct_vocal_pitch(
        vocal_mono=cleaned,
        sample_rate=sr,
        key=key,
        scale=scale,
        tuning_offset_cents=tuning_offset_cents,
        correction_strength=correction_strength,
        deadband_cents=deadband_cents,
        max_shift_cents=max_shift_cents,
        shifter_backend=shifter_backend,
        f0_backend=f0_backend,
    )

    report("studio_mix", 0.64, "Smoothing unvoiced breath levels naturally...")
    breath_controlled = attenuate_breaths(
        pitch_res.audio,
        sr,
        voiced_mask_10ms=pitch_res.voiced_mask_10ms,
    )

    report("studio_mix", 0.72, "Applying studio EQ, de-esser, compression, reverb, and mix glue...")
    fx_vocal, fx_used = apply_studio_vocal_chain(
        breath_controlled,
        sr,
        reverb_amount=reverb_amount,
        vocal_style=vocal_style,
    )
    ducked_beat = apply_dynamic_mid_ducking(beat_stereo, breath_controlled, sr)
    total_vocal_gain_db = auto_match_vocal_gain(fx_vocal, ducked_beat, sr, user_gain_db=vocal_gain_db)
    auto_only_db = round(total_vocal_gain_db - max(-6.0, min(6.0, vocal_gain_db)), 2)

    final_raw_sum = (fx_vocal * _db_to_lin(total_vocal_gain_db) + ducked_beat).astype(np.float32)
    final_mastered, measured_lufs, measured_peak_db = master_normalize_and_limit(
        final_raw_sum,
        sr,
        target_lufs=target_lufs,
    )

    # Raw A/B preview: beat + synced untuned vocal loudness-matched for honest comparison
    raw_vocal_stereo = _ensure_stereo(aligned_raw)
    raw_gain_db = auto_match_vocal_gain(raw_vocal_stereo, beat_stereo, sr, user_gain_db=vocal_gain_db)
    raw_sum = (raw_vocal_stereo * _db_to_lin(raw_gain_db) + beat_stereo).astype(np.float32)
    raw_mastered, _, _ = master_normalize_and_limit(raw_sum, sr, target_lufs=target_lufs)

    report("exporting", 0.88, "Exporting 320 kbps CBR MP3 studio mix and raw A/B preview...")
    final_mp3 = export_mp3_320k(final_mastered, sr, output_dir / "final_mix.mp3")
    raw_mp3 = export_mp3_320k(raw_mastered, sr, output_dir / "raw_mix.mp3")

    return KaraokePipelineResult(
        final_mix_path=final_mp3,
        raw_mix_path=raw_mp3,
        sample_rate=sr,
        duration_sec=round(target_samples / float(sr), 3),
        key_used=key,
        scale_used=scale,
        tuning_offset_cents=round(float(tuning_offset_cents), 1),
        latency_offset_ms=round(float(latency_offset_ms), 1),
        correction_strength=round(float(correction_strength), 2),
        reverb_amount=round(float(reverb_amount), 2),
        vocal_gain_db=round(float(vocal_gain_db), 2),
        auto_vocal_gain_db=auto_only_db,
        integrated_lufs=measured_lufs,
        true_peak_dbfs=measured_peak_db,
        denoise_backend=denoise_used,
        fx_backend=fx_used,
        pitch=pitch_res,
        vocal_style=vocal_style,
    )
