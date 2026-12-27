"""Voice-preserving pro-vocal DSP chain with style profiles, rider, mud control, warmth, plate reverb, and ducked delay."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import butter, sosfiltfilt

from backend.schemas import VocalStyle


@dataclass(frozen=True)
class VocalStyleProfile:
    rider_max_boost_db: float
    rider_max_cut_db: float
    mud_max_cut_db: float
    body_hz: float
    body_db: float
    presence_hz: float
    presence_db: float
    air_hz: float
    air_db: float
    warmth_mix: float
    predelay_ms: float
    reverb_room: float
    reverb_damp: float
    delay_mix: float


VOCAL_STYLE_PROFILES: dict[VocalStyle, VocalStyleProfile] = {
    "natural": VocalStyleProfile(
        rider_max_boost_db=3.5,
        rider_max_cut_db=3.5,
        mud_max_cut_db=2.5,
        body_hz=180.0,
        body_db=0.0,
        presence_hz=3500.0,
        presence_db=1.5,
        air_hz=10000.0,
        air_db=1.5,
        warmth_mix=0.045,
        predelay_ms=26.0,
        reverb_room=0.45,
        reverb_damp=0.60,
        delay_mix=0.045,
    ),
    "studio_pop": VocalStyleProfile(
        rider_max_boost_db=4.5,
        rider_max_cut_db=4.5,
        mud_max_cut_db=3.2,
        body_hz=180.0,
        body_db=0.0,
        presence_hz=3600.0,
        presence_db=2.1,
        air_hz=10500.0,
        air_db=2.2,
        warmth_mix=0.070,
        predelay_ms=30.0,
        reverb_room=0.50,
        reverb_damp=0.55,
        delay_mix=0.080,
    ),
    "warm_ballad": VocalStyleProfile(
        rider_max_boost_db=4.0,
        rider_max_cut_db=4.0,
        mud_max_cut_db=2.0,
        body_hz=170.0,
        body_db=1.0,
        presence_hz=3200.0,
        presence_db=1.2,
        air_hz=10000.0,
        air_db=1.4,
        warmth_mix=0.065,
        predelay_ms=34.0,
        reverb_room=0.62,
        reverb_damp=0.68,
        delay_mix=0.065,
    ),
    "acoustic": VocalStyleProfile(
        rider_max_boost_db=2.5,
        rider_max_cut_db=2.5,
        mud_max_cut_db=1.5,
        body_hz=180.0,
        body_db=0.0,
        presence_hz=3500.0,
        presence_db=0.9,
        air_hz=10000.0,
        air_db=0.9,
        warmth_mix=0.025,
        predelay_ms=20.0,
        reverb_room=0.34,
        reverb_damp=0.65,
        delay_mix=0.020,
    ),
}


def _lin_to_db(val: float) -> float:
    return float(20.0 * math.log10(max(val, 1e-12)))


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _pad_or_trim(audio: np.ndarray, target_len: int) -> np.ndarray:
    n = audio.shape[0]
    if n == target_len:
        return np.ascontiguousarray(audio, dtype=np.float32)
    if n > target_len:
        return np.ascontiguousarray(audio[:target_len], dtype=np.float32)
    pad_len = target_len - n
    if audio.ndim == 1:
        return np.ascontiguousarray(np.pad(audio, (0, pad_len), mode="constant"), dtype=np.float32)
    return np.ascontiguousarray(np.pad(audio, ((0, pad_len), (0, 0)), mode="constant"), dtype=np.float32)


def _envelope_follower(
    signal: np.ndarray,
    sample_rate: int,
    attack_ms: float,
    release_ms: float,
    mode: Literal["rms", "peak"] = "rms",
) -> np.ndarray:
    n = signal.shape[0]
    if n == 0:
        return signal
    block = max(1, round(0.005 * sample_rate))
    n_blocks = max(1, math.ceil(n / block))
    pad = np.pad(np.abs(signal), (0, n_blocks * block - n), mode="constant").reshape(n_blocks, block)
    peaks = np.max(pad, axis=1) if mode == "peak" else np.sqrt(np.mean(pad * pad, axis=1) + 1e-12)

    dt = block / float(sample_rate)
    atk_c = math.exp(-dt / max(attack_ms / 1000.0, 1e-4))
    rel_c = math.exp(-dt / max(release_ms / 1000.0, 1e-4))
    env_b = np.zeros(n_blocks, dtype=np.float32)
    cur = 0.0
    for i in range(n_blocks):
        x = float(peaks[i])
        coeff = atk_c if x > cur else rel_c
        cur = coeff * cur + (1.0 - coeff) * x
        env_b[i] = cur

    centers = (np.arange(n_blocks) + 0.5) * block
    return np.interp(np.arange(n), centers, env_b).astype(np.float32)


def _biquad_sos(
    btype: Literal["peak", "highshelf"],
    freq_hz: float,
    gain_db: float,
    q: float,
    sr: int,
) -> np.ndarray:
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / (2.0 * q)

    if btype == "peak":
        b0, b1, b2 = 1.0 + alpha * a_amp, -2.0 * cos_w, 1.0 - alpha * a_amp
        a0, a1, a2 = 1.0 + alpha / a_amp, -2.0 * cos_w, 1.0 - alpha / a_amp
    else:
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w + two_sqrt_a_alpha)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w - two_sqrt_a_alpha)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w + two_sqrt_a_alpha
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_phrase_vocal_rider(
    mono: np.ndarray,
    sample_rate: int,
    max_boost_db: float = 3.5,
    max_cut_db: float = 3.5,
) -> np.ndarray:
    """Smooth phrase-level auto-leveler that balances quiet/loud passages without raising noise floor."""
    n = mono.shape[0]
    if n < max(256, round(0.06 * sample_rate)) or float(np.max(np.abs(mono))) < 1e-5:
        return mono.copy()

    block = max(1, round(0.020 * sample_rate))  # 20 ms blocks
    n_blocks = max(1, math.ceil(n / block))
    pad = np.pad(mono, (0, n_blocks * block - n), mode="constant").reshape(n_blocks, block)
    block_rms = np.sqrt(np.mean(pad * pad, axis=1) + 1e-12)

    # Zero-phase ~300 ms Hann smoothing for natural musical phrase rides
    win_len = max(3, round(0.300 / 0.020))
    if win_len % 2 == 0:
        win_len += 1
    kernel = np.hanning(win_len).astype(np.float64)
    kernel /= max(float(np.sum(kernel)), 1e-8)
    half = win_len // 2
    smooth_rms = np.convolve(np.pad(block_rms, half, mode="edge"), kernel, mode="valid")[:n_blocks]

    active_thr = max(1e-4, float(np.percentile(smooth_rms, 98)) * 0.08)
    active = smooth_rms[smooth_rms > active_thr]
    if active.size < 3:
        return mono.copy()
    target_rms = float(np.percentile(active, 75))
    target_db = _lin_to_db(target_rms)
    ref_db = _lin_to_db(float(np.percentile(active, 85)))
    frame_db = 20.0 * np.log10(np.maximum(smooth_rms, 1e-7))
    delta_db = np.clip(target_db - frame_db, -abs(max_cut_db), abs(max_boost_db))

    # INVARIANT: Anchor noise-floor gate to p85 active vocal level so pauses/hiss cannot drag
    # the threshold down; boost fades cleanly to 0 dB whenever frame RMS sits >18 dB below ref_db.
    gate = np.clip((frame_db - (ref_db - 18.0)) / 6.0, 0.0, 1.0)
    gated_delta_db = np.where(delta_db > 0.0, delta_db * gate, delta_db)

    centers = (np.arange(n_blocks) + 0.5) * block
    gain_db_samples = np.interp(np.arange(n), centers, gated_delta_db)
    gain = np.power(10.0, gain_db_samples / 20.0).astype(np.float32)
    return np.ascontiguousarray(mono * gain, dtype=np.float32)


def apply_dynamic_mud_control(
    mono: np.ndarray,
    sample_rate: int,
    max_cut_db: float = 2.5,
) -> np.ndarray:
    """Proportionally trim boxy 210-360 Hz buildup while preserving warm vocal body."""
    if mono.shape[0] < 128 or sample_rate < 4000 or max_cut_db <= 0.01:
        return mono.copy()
    sos_mud = butter(2, [210.0, 360.0], btype="bandpass", fs=sample_rate, output="sos")
    mud_band = sosfiltfilt(sos_mud, mono).astype(np.float32)
    rest = mono - mud_band

    mud_env = _envelope_follower(mud_band, sample_rate, attack_ms=15.0, release_ms=110.0)
    full_env = _envelope_follower(mono, sample_rate, attack_ms=15.0, release_ms=110.0) + 1e-6
    ratio = mud_env / full_env
    excess = np.clip((ratio - 0.38) / 0.40, 0.0, 1.0)
    gain = np.power(10.0, (-abs(max_cut_db) * excess) / 20.0).astype(np.float32)
    return np.ascontiguousarray(rest + mud_band * gain, dtype=np.float32)


def apply_parallel_harmonic_warmth(
    mono: np.ndarray,
    sample_rate: int,
    mix: float = 0.045,
) -> np.ndarray:
    """Blend subtle asymmetric tube-style harmonic sheen in 1.2-7.5 kHz without altering timbre."""
    clamped = max(0.0, min(0.25, float(mix)))
    if clamped <= 0.001 or mono.shape[0] < 128 or sample_rate < 16000:
        return mono.copy()

    hi_hz = min(7500.0, sample_rate * 0.45)
    sos_bp = butter(2, [1200.0, hi_hz], btype="bandpass", fs=sample_rate, output="sos")
    band = sosfiltfilt(sos_bp, mono).astype(np.float32)
    band_rms = float(np.sqrt(np.mean(band * band) + 1e-12))
    if band_rms < 1e-5:
        return mono.copy()

    drive = 1.65
    norm_ref = max(float(np.percentile(np.abs(band), 98)), 1e-4)
    x = np.clip(band / norm_ref, -2.5, 2.5)
    shaped = np.tanh(drive * x) / drive + 0.06 * (np.tanh(drive * x) ** 2)
    sos_hp = butter(2, 900.0, btype="highpass", fs=sample_rate, output="sos")
    warm = sosfiltfilt(sos_hp, shaped).astype(np.float32)
    warm_rms = float(np.sqrt(np.mean(warm * warm) + 1e-12))
    warm *= band_rms / max(warm_rms, 1e-8)

    return np.ascontiguousarray(mono + clamped * (warm - band), dtype=np.float32)


def _deesser(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    if mono.shape[0] < 128 or sample_rate < 18000:
        return mono
    sos_sib = butter(2, [5500.0, min(8500.0, sample_rate * 0.45)], btype="bandpass", fs=sample_rate, output="sos")
    sib_band = sosfiltfilt(sos_sib, mono).astype(np.float32)
    rest = mono - sib_band

    sib_env = _envelope_follower(sib_band, sample_rate, attack_ms=2.0, release_ms=35.0)
    full_env = _envelope_follower(mono, sample_rate, attack_ms=10.0, release_ms=100.0) + 1e-6
    ratio = sib_env / full_env
    excess = np.clip((ratio - 0.22) / 0.55, 0.0, 1.0)
    gain = np.power(10.0, (-6.0 * excess) / 20.0).astype(np.float32)
    return np.ascontiguousarray(rest + sib_band * gain, dtype=np.float32)


def _compress_mono_soft_knee(
    mono: np.ndarray,
    sample_rate: int,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float = 6.0,
) -> np.ndarray:
    env = _envelope_follower(mono, sample_rate, attack_ms=attack_ms, release_ms=release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-7))
    half_k = knee_db * 0.5
    diff = env_db - threshold_db
    slope = 1.0 - 1.0 / ratio

    over = np.where(
        diff <= -half_k,
        0.0,
        np.where(diff >= half_k, diff, ((diff + half_k) ** 2) / (2.0 * knee_db)),
    )
    gain = np.power(10.0, -(over * slope) / 20.0).astype(np.float32)
    return np.ascontiguousarray(mono * gain, dtype=np.float32)


def _comb_filter(sig: np.ndarray, delay_samples: int, feedback: float) -> np.ndarray:
    n = sig.shape[0]
    if delay_samples <= 1 or n <= delay_samples:
        return np.zeros_like(sig)
    out = np.array(sig, dtype=np.float32, copy=True)
    for start in range(delay_samples, n, delay_samples):
        end = min(n, start + delay_samples)
        out[start:end] += feedback * out[start - delay_samples : end - delay_samples]
    return out


def _allpass_filter(sig: np.ndarray, delay_samples: int, gain: float = 0.65) -> np.ndarray:
    n = sig.shape[0]
    if delay_samples <= 1 or n <= delay_samples:
        return sig.astype(np.float32, copy=True)
    u = np.array(sig, dtype=np.float32, copy=True)
    for start in range(delay_samples, n, delay_samples):
        end = min(n, start + delay_samples)
        u[start:end] += gain * u[start - delay_samples : end - delay_samples]
    out = (-gain * u).astype(np.float32)
    out[delay_samples:] += u[:-delay_samples]
    return out


def apply_fdn_plate_reverb(
    mono: np.ndarray,
    sample_rate: int,
    room_size: float = 0.45,
    damping: float = 0.60,
    predelay_ms: float = 26.0,
) -> np.ndarray:
    """Stereo pre-delayed Schroeder/FDN plate reverb (300 Hz HPF + damped tail, block-vectorized O(N))."""
    n = mono.shape[0]
    if n < 128 or float(np.max(np.abs(mono))) < 1e-6:
        return np.zeros((n, 2), dtype=np.float32)

    sos_hp = butter(2, 300.0, btype="highpass", fs=sample_rate, output="sos")
    wet_in = sosfiltfilt(sos_hp, mono).astype(np.float32)

    predelay_n = max(0, round(predelay_ms * sample_rate / 1000.0))
    if predelay_n > 0:
        wet_in = np.pad(wet_in, (predelay_n, 0), mode="constant")[:n]

    scale = 0.70 + 0.65 * max(0.0, min(1.0, room_size))
    fb_base = 0.62 + 0.22 * max(0.0, min(1.0, room_size))
    damp_hz = max(2800.0, 8500.0 * (1.0 - max(0.0, min(1.0, damping)) * 0.55))
    sos_damp = butter(2, min(damp_hz, sample_rate * 0.45), btype="lowpass", fs=sample_rate, output="sos")

    left_ms = (29.7, 37.1, 41.9, 49.3)
    right_ms = (31.1, 38.3, 43.7, 51.7)
    wet = np.zeros((n, 2), dtype=np.float32)
    for ch, delays_ms in enumerate((left_ms, right_ms)):
        acc = np.zeros(n, dtype=np.float32)
        for d_ms in delays_ms:
            d_n = max(8, round(d_ms * scale * sample_rate / 1000.0))
            fb = min(0.86, fb_base - 0.015 * (d_ms / 50.0))
            acc += _comb_filter(wet_in, d_n, fb) * 0.25
        for ap_ms in (5.1, 1.7):
            acc = _allpass_filter(acc, max(4, round(ap_ms * sample_rate / 1000.0)), gain=0.65)
        wet[:, ch] = sosfiltfilt(sos_damp, acc).astype(np.float32)

    in_rms = float(np.sqrt(np.mean(wet_in * wet_in) + 1e-12))
    out_rms = float(np.sqrt(np.mean(wet * wet) + 1e-12))
    if out_rms > 1e-6:
        wet *= min(2.0, (in_rms * 0.90) / out_rms)
    return np.ascontiguousarray(wet, dtype=np.float32)


def apply_ducked_stereo_delay(
    mono: np.ndarray,
    sample_rate: int,
    mix: float = 0.045,
    vocal_env: np.ndarray | None = None,
) -> np.ndarray:
    """Band-limited (450-3500 Hz) ping-pong stereo slap/delay ducked up to -9 dB while singing."""
    n = mono.shape[0]
    clamped = max(0.0, min(0.25, float(mix)))
    if clamped <= 0.001 or n < 128 or float(np.max(np.abs(mono))) < 1e-6:
        return np.zeros((n, 2), dtype=np.float32)

    hi_hz = min(3500.0, sample_rate * 0.45)
    sos_bp = butter(2, [450.0, hi_hz], btype="bandpass", fs=sample_rate, output="sos")
    src = sosfiltfilt(sos_bp, mono).astype(np.float32)

    d1_l = round(0.092 * sample_rate)
    d1_r = round(0.138 * sample_rate)
    d2_l = round(0.230 * sample_rate)
    d2_r = round(0.276 * sample_rate)
    wet = np.zeros((n, 2), dtype=np.float32)
    if 0 < d1_l < n:
        wet[d1_l:, 0] += src[: n - d1_l] * 0.72
    if 0 < d1_r < n:
        wet[d1_r:, 1] += src[: n - d1_r] * 0.62
    if 0 < d2_l < n:
        wet[d2_l:, 0] += src[: n - d2_l] * 0.22
    if 0 < d2_r < n:
        wet[d2_r:, 1] += src[: n - d2_r] * 0.20

    env = vocal_env if vocal_env is not None else _envelope_follower(mono, sample_rate, attack_ms=12.0, release_ms=160.0)
    active_thr = max(1e-4, float(np.percentile(env, 98)) * 0.08)
    active = env[env > active_thr]
    if active.size > 0:
        ref = float(np.percentile(active, 75))
        activity = np.clip((env - ref * 0.14) / max(ref * 0.55, 1e-5), 0.0, 1.0)
        duck_gain = np.power(10.0, (-9.0 * activity) / 20.0).astype(np.float32)
        wet *= duck_gain[:, None]
    return np.ascontiguousarray(wet * clamped, dtype=np.float32)


def _reverb_wet_mix(reverb_amount: float) -> float:
    amt = max(0.0, min(1.0, float(reverb_amount)))
    if amt <= 0.001:
        return 0.0
    if amt < 0.15:
        return 0.10 * (amt / 0.15)
    return 0.10 + 0.12 * ((amt - 0.15) / 0.85)


def _compute_adaptive_thresholds(mono: np.ndarray) -> tuple[float, float]:
    abs_mono = np.abs(mono)
    active_thr = max(1e-4, float(np.percentile(abs_mono, 98)) * 0.08) if abs_mono.size else 1e-4
    active = abs_mono[abs_mono > active_thr]
    if active.size == 0:
        return -18.0, -24.0
    p85_db = _lin_to_db(float(np.percentile(active, 85)))
    return max(-36.0, min(-6.0, p85_db - 4.0)), max(-42.0, min(-12.0, p85_db - 10.0))


def apply_studio_vocal_chain(
    vocal_mono: np.ndarray,
    sample_rate: int,
    reverb_amount: float = 0.25,
    vocal_style: VocalStyle = "natural",
) -> tuple[np.ndarray, str]:
    """Run voice-preserving pro vocal chain returning (stereo_f32, fx_backend_name)."""
    mono = np.ascontiguousarray(vocal_mono, dtype=np.float32)
    n = mono.shape[0]
    profile = VOCAL_STYLE_PROFILES[vocal_style]
    wet_mix = _reverb_wet_mix(reverb_amount)
    delay_scale = max(0.0, min(1.0, float(reverb_amount) / 0.35)) if reverb_amount > 0.001 else 0.0

    # Shared transparent pre-conditioning (HPF -> Phrase Vocal Rider -> Dynamic Mud Control)
    x = mono.copy()
    if n > 64:
        x = sosfiltfilt(butter(1, 90.0, btype="highpass", fs=sample_rate, output="sos"), x).astype(np.float32)
    x = apply_phrase_vocal_rider(
        x,
        sample_rate,
        max_boost_db=profile.rider_max_boost_db,
        max_cut_db=profile.rider_max_cut_db,
    )
    x = apply_dynamic_mud_control(x, sample_rate, max_cut_db=profile.mud_max_cut_db)
    t1_db, t2_db = _compute_adaptive_thresholds(x)

    air_hz = min(profile.air_hz, sample_rate * 0.44)
    try:
        from pedalboard import Compressor, HighpassFilter, HighShelfFilter, PeakFilter, Pedalboard, Reverb

        eq_nodes = [
            PeakFilter(cutoff_frequency_hz=profile.presence_hz, gain_db=profile.presence_db, q=0.8),
            HighShelfFilter(cutoff_frequency_hz=air_hz, gain_db=profile.air_db, q=0.707),
        ]
        if abs(profile.body_db) > 0.05:
            eq_nodes.insert(0, PeakFilter(cutoff_frequency_hz=profile.body_hz, gain_db=profile.body_db, q=0.9))
        eq_mono = _pad_or_trim(Pedalboard(eq_nodes)(x[None, :], sample_rate).reshape(-1), n)
        deessed = _deesser(eq_mono, sample_rate)
        comp_chain = Pedalboard(
            [
                Compressor(threshold_db=t1_db, ratio=3.0, attack_ms=5.0, release_ms=60.0),
                Compressor(threshold_db=t2_db, ratio=2.0, attack_ms=20.0, release_ms=180.0),
            ]
        )
        comp_mono = _pad_or_trim(comp_chain(deessed[None, :], sample_rate).reshape(-1), n)
        warm_mono = apply_parallel_harmonic_warmth(comp_mono, sample_rate, mix=profile.warmth_mix)
        dry_stereo = _ensure_stereo(warm_mono)

        if wet_mix > 0.0:
            predelay_n = max(0, round(profile.predelay_ms * sample_rate / 1000.0))
            send_in = np.pad(warm_mono, (predelay_n, 0), mode="constant")[:n] if predelay_n > 0 else warm_mono
            send_board = Pedalboard(
                [
                    HighpassFilter(cutoff_frequency_hz=300.0),
                    Reverb(
                        room_size=profile.reverb_room,
                        damping=profile.reverb_damp,
                        wet_level=1.0,
                        dry_level=0.0,
                        width=1.0,
                    ),
                ]
            )
            wet_sig = send_board(np.ascontiguousarray(_ensure_stereo(send_in).T, dtype=np.float32), sample_rate).T
            wet_stereo = _pad_or_trim(_ensure_stereo(wet_sig), n)
            delay_stereo = apply_ducked_stereo_delay(warm_mono, sample_rate, mix=profile.delay_mix * delay_scale)
            return np.ascontiguousarray(dry_stereo + wet_stereo * wet_mix + delay_stereo, dtype=np.float32), "pedalboard"
        return dry_stereo, "pedalboard"
    except ImportError:
        pass

    # Pure SciPy/NumPy DSP chain (sosfiltfilt squares magnitude, so halve dB gains for exact EQ curve).
    if n > 64:
        if abs(profile.body_db) > 0.05:
            x = sosfiltfilt(_biquad_sos("peak", profile.body_hz, profile.body_db * 0.5, 0.9, sample_rate), x).astype(np.float32)
        x = sosfiltfilt(_biquad_sos("peak", profile.presence_hz, profile.presence_db * 0.5, 0.8, sample_rate), x).astype(np.float32)
        x = sosfiltfilt(_biquad_sos("highshelf", air_hz, profile.air_db * 0.5, 0.707, sample_rate), x).astype(np.float32)
    x = _deesser(x, sample_rate)
    x = _compress_mono_soft_knee(x, sample_rate, threshold_db=t1_db, ratio=3.0, attack_ms=5.0, release_ms=60.0)
    x = _compress_mono_soft_knee(x, sample_rate, threshold_db=t2_db, ratio=2.0, attack_ms=20.0, release_ms=180.0)
    warm_mono = apply_parallel_harmonic_warmth(x, sample_rate, mix=profile.warmth_mix)
    dry_stereo = _ensure_stereo(warm_mono)

    if wet_mix > 0.0 and n > 128:
        wet_stereo = apply_fdn_plate_reverb(
            warm_mono,
            sample_rate,
            room_size=profile.reverb_room,
            damping=profile.reverb_damp,
            predelay_ms=profile.predelay_ms,
        )
        delay_stereo = apply_ducked_stereo_delay(warm_mono, sample_rate, mix=profile.delay_mix * delay_scale)
        return np.ascontiguousarray(dry_stereo + wet_stereo * wet_mix + delay_stereo, dtype=np.float32), "scipy_dsp"
    return dry_stereo, "scipy_dsp"
