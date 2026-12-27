"""Stage B: Transparent, note-based, formant-preserving vocal pitch correction.

INVARIANT: Never apply frame-by-frame pitch flattening. Correct notes as discrete
musical segments with a single constant shift per note body so natural vibrato,
attack scoop, release decay, and unvoiced consonants remain intact.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from backend.schemas import ScaleMode
from backend.services.music_analysis import build_scale_pitch_classes

logger = logging.getLogger(__name__)

HOP_SEC = 0.010
F0_MIN_HZ = 65.0
F0_MAX_HZ = 900.0
MIN_NOTE_FRAMES = 5  # 50 ms minimum note duration
MAX_GAP_BRIDGE_FRAMES = 3  # 30 ms max unvoiced gap to bridge when pitch is continuous
PITCH_JUMP_SPLIT_CENTS = 85.0
CONTEXT_PAD_SEC = 0.120
CROSSFADE_SEC = 0.030  # Within 25-35 ms transparent transition window

ShifterBackendPref = Literal["rubberband", "parselmouth", "auto"]
F0BackendPref = Literal["auto", "swiftf0", "torchfcpe", "pyin"]


@dataclass(frozen=True)
class NoteSegment:
    start_frame: int
    end_frame: int  # exclusive


@dataclass(frozen=True)
class NoteCorrectionInfo:
    start_sec: float
    end_sec: float
    median_cents: float
    target_cents: float
    delta_cents: float
    applied_shift_cents: float


@dataclass(frozen=True)
class PitchCorrectionResult:
    audio: np.ndarray
    notes: list[NoteCorrectionInfo]
    voiced_mask_10ms: np.ndarray
    f0_backend: str
    shifter_backend: str
    notes_detected: int
    notes_corrected: int
    notes_deadband_skipped: int
    mean_abs_shift_cents: float
    max_abs_shift_cents: float


def _hz_to_midi_cents(f0_hz: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(f0_hz, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = 6900.0 + 1200.0 * np.log2(arr[valid] / 440.0)
    return out


def _resample_1d(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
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
            resample_poly(audio, target_sr // gcd, orig_sr // gcd),
            dtype=np.float32,
        )


def _compute_frame_rms_10ms(mono: np.ndarray, sample_rate: int, n_frames: int) -> np.ndarray:
    hop = max(1, round(HOP_SEC * sample_rate))
    win = hop * 2
    rms = np.zeros(n_frames, dtype=np.float32)
    padded = np.pad(mono, (win // 2, win), mode="constant")
    for idx in range(n_frames):
        s = idx * hop
        frame = padded[s : s + win]
        if frame.size:
            rms[idx] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
    return rms


def _apply_unvoiced_consonant_guard(
    mono: np.ndarray,
    sample_rate: int,
    voiced_mask: np.ndarray,
    frame_rms: np.ndarray,
) -> np.ndarray:
    """Force sibilants/fricatives (s, sh, ch, t, k, p, f) and silence to unvoiced."""
    if mono.shape[0] < 64 or voiced_mask.size == 0:
        return voiced_mask

    nyq = sample_rate * 0.5
    hi_cut = min(3500.0, nyq * 0.85)
    lo_cut = min(1500.0, nyq * 0.45)
    sos_hi = butter(2, hi_cut, btype="highpass", fs=sample_rate, output="sos")
    sos_lo = butter(2, lo_cut, btype="lowpass", fs=sample_rate, output="sos")
    hi_sig = sosfiltfilt(sos_hi, mono).astype(np.float32)
    lo_sig = sosfiltfilt(sos_lo, mono).astype(np.float32)

    hop = max(1, round(HOP_SEC * sample_rate))
    win = hop * 2
    pad_mono = np.pad(mono, (win // 2, win), mode="constant")
    pad_hi = np.pad(hi_sig, (win // 2, win), mode="constant")
    pad_lo = np.pad(lo_sig, (win // 2, win), mode="constant")

    peak_rms = float(np.max(frame_rms)) if frame_rms.size else 0.0
    silence_floor = max(1e-4, peak_rms * 0.03)
    guarded = voiced_mask.copy()

    for idx in range(guarded.size):
        if not guarded[idx]:
            continue
        if frame_rms[idx] < silence_floor:
            guarded[idx] = False
            continue
        s = idx * hop
        fr = pad_mono[s : s + win]
        hi_rms = float(np.sqrt(np.mean(pad_hi[s : s + win] ** 2) + 1e-12))
        lo_rms = float(np.sqrt(np.mean(pad_lo[s : s + win] ** 2) + 1e-12))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(fr))))) if fr.size > 1 else 0.0
        hf_ratio = hi_rms / (lo_rms + 1e-8)
        if zcr > 0.24 and hf_ratio > 1.8 or hf_ratio > 3.5:
            guarded[idx] = False
    return guarded


@lru_cache(maxsize=1)
def _get_swiftf0_detector() -> object:
    from swift_f0 import SwiftF0

    # spin=False lets the ONNX thread pool sleep between requests on a shared server.
    return SwiftF0(spin=False)


def _try_swiftf0_f0(
    mono: np.ndarray,
    sample_rate: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        from swift_f0 import SwiftF0
    except ImportError:
        return None

    if mono.shape[0] < 16 or n_frames <= 0:
        return None
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        return np.full(n_frames, np.nan, dtype=np.float64), np.zeros(n_frames, dtype=bool)

    try:
        detector = _get_swiftf0_detector()
        assert isinstance(detector, SwiftF0)
        # SwiftF0 zeros confidence where frame peak < SILENCE_PEAK (1e-3); scale quiet mics up
        # on a working copy while preserving original frame_rms for downstream consonant/silence gating.
        work = (mono * (0.5 / peak)).astype(np.float32) if peak < 0.05 else mono
        res = detector.detect(work, sample_rate, fmin=F0_MIN_HZ, fmax=F0_MAX_HZ)
        if res.timestamps.size == 0:
            return np.full(n_frames, np.nan, dtype=np.float64), np.zeros(n_frames, dtype=bool)

        t_grid = np.arange(n_frames, dtype=np.float64) * HOP_SEC
        conf_10ms = np.interp(t_grid, res.timestamps, res.confidence, left=0.0, right=0.0)
        native_valid = (
            np.isfinite(res.pitch_hz)
            & (res.confidence >= 0.50)
            & (res.pitch_hz >= F0_MIN_HZ)
            & (res.pitch_hz <= F0_MAX_HZ)
        )
        if not np.any(native_valid):
            return np.full(n_frames, np.nan, dtype=np.float64), np.zeros(n_frames, dtype=bool)

        # Require both interpolated confidence and interpolated native validity so NaN/out-of-range
        # frames never get fabricated pitches bridged across them.
        valid_10ms = np.interp(t_grid, res.timestamps, native_valid.astype(np.float64), left=0.0, right=0.0)
        voiced = (conf_10ms >= 0.50) & (valid_10ms >= 0.99)

        log_f0_valid = np.log2(res.pitch_hz[native_valid])
        t_valid = res.timestamps[native_valid]
        interp_log_f0 = np.interp(t_grid, t_valid, log_f0_valid, left=log_f0_valid[0], right=log_f0_valid[-1])
        f0_hz = np.clip(np.power(2.0, interp_log_f0), F0_MIN_HZ, F0_MAX_HZ)
        f0_out = np.where(voiced, f0_hz, np.nan)
        return f0_out, voiced
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.debug("swift-f0 inference failed (%s); falling back", exc)
        return None


def _try_torchfcpe_f0(
    mono: np.ndarray,
    sample_rate: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        import torch
        from torchfcpe import spawn_bundled_infer_model
    except ImportError:
        return None

    model = None
    wav = None
    f0_tensor = None
    try:
        fcpe_sr = 16000
        y_16k = _resample_1d(mono, sample_rate, fcpe_sr)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = spawn_bundled_infer_model(device=device)
        wav = torch.from_numpy(y_16k).float().unsqueeze(0).unsqueeze(-1).to(device)
        f0_tensor = model.infer(
            wav,
            sr=fcpe_sr,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=F0_MIN_HZ,
            f0_max=F0_MAX_HZ,
            interp_uv=False,
            output_interp_target_length=n_frames,
        )
        f0_arr = f0_tensor.detach().cpu().numpy().astype(np.float64).reshape(-1)
        if f0_arr.size < n_frames:
            f0_arr = np.pad(f0_arr, (0, n_frames - f0_arr.size), constant_values=0.0)
        f0_arr = f0_arr[:n_frames]
        voiced = np.isfinite(f0_arr) & (f0_arr >= F0_MIN_HZ) & (f0_arr <= F0_MAX_HZ)
        f0_out = np.where(voiced, f0_arr, np.nan)
        return f0_out, voiced
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.debug("torchfcpe inference failed (%s); falling back to librosa.pyin", exc)
        return None
    finally:
        del f0_tensor, wav, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _extract_pyin_f0(
    mono: np.ndarray,
    sample_rate: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    pyin_sr = 24000
    hop_len = round(HOP_SEC * pyin_sr)  # exact 240 samples = 10 ms
    y = _resample_1d(mono, sample_rate, pyin_sr)
    if y.shape[0] < 2048:
        return np.full(n_frames, np.nan, dtype=np.float64), np.zeros(n_frames, dtype=bool)

    f0_raw, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=F0_MIN_HZ,
        fmax=F0_MAX_HZ,
        sr=pyin_sr,
        frame_length=2048,
        hop_length=hop_len,
    )
    arr = np.asarray(f0_raw, dtype=np.float64)
    v_flag = np.asarray(voiced_flag, dtype=bool)
    v_prob = np.asarray(voiced_probs, dtype=np.float64) if voiced_probs is not None else np.ones_like(arr)
    mask = np.isfinite(arr) & v_flag & (v_prob >= 0.40)

    if arr.size < n_frames:
        pad_n = n_frames - arr.size
        arr = np.pad(arr, (0, pad_n), constant_values=np.nan)
        mask = np.pad(mask, (0, pad_n), constant_values=False)
    arr = arr[:n_frames]
    mask = mask[:n_frames]
    return np.where(mask, arr, np.nan), mask


def extract_f0_10ms(
    mono: np.ndarray,
    sample_rate: int,
    f0_backend: F0BackendPref = "auto",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract F0 (Hz, NaN where unvoiced) and voiced mask at exact 10 ms hop."""
    hop = max(1, round(HOP_SEC * sample_rate))
    n_frames = max(1, math.ceil(mono.shape[0] / hop))
    frame_rms = _compute_frame_rms_10ms(mono, sample_rate, n_frames)

    if float(np.max(frame_rms)) < 1e-5:
        return np.full(n_frames, np.nan, dtype=np.float64), np.zeros(n_frames, dtype=bool), "silence"

    backend_used = "pyin"
    f0_hz: np.ndarray | None = None
    voiced: np.ndarray | None = None

    if f0_backend == "swiftf0":
        res = _try_swiftf0_f0(mono, sample_rate, n_frames)
        if res is not None:
            f0_hz, voiced = res
            backend_used = "swiftf0"
    elif f0_backend == "torchfcpe":
        res = _try_torchfcpe_f0(mono, sample_rate, n_frames)
        if res is not None:
            f0_hz, voiced = res
            backend_used = "torchfcpe"
    elif f0_backend == "auto":
        swift_res = _try_swiftf0_f0(mono, sample_rate, n_frames)
        if swift_res is not None:
            f0_hz, voiced = swift_res
            backend_used = "swiftf0"
        else:
            fcpe_res = _try_torchfcpe_f0(mono, sample_rate, n_frames)
            if fcpe_res is not None:
                f0_hz, voiced = fcpe_res
                backend_used = "torchfcpe"

    if f0_hz is None or voiced is None:
        f0_hz, voiced = _extract_pyin_f0(mono, sample_rate, n_frames)
        backend_used = "pyin"

    voiced = _apply_unvoiced_consonant_guard(mono, sample_rate, voiced, frame_rms)
    f0_hz = np.where(voiced, f0_hz, np.nan)
    return f0_hz, voiced, backend_used


def _bridge_short_gaps(cents: np.ndarray, voiced: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bridge 1-3 frame (<=30 ms) unvoiced dropouts only when pitch stays within 85 cents."""
    out_cents = cents.copy()
    out_voiced = voiced.copy()
    n = out_voiced.size
    idx = 0
    while idx < n:
        if out_voiced[idx]:
            idx += 1
            continue
        gap_start = idx
        while idx < n and not out_voiced[idx]:
            idx += 1
        gap_end = idx
        gap_len = gap_end - gap_start
        if gap_len <= MAX_GAP_BRIDGE_FRAMES and gap_start > 0 and gap_end < n:
            c_left = out_cents[gap_start - 1]
            c_right = out_cents[gap_end]
            if np.isfinite(c_left) and np.isfinite(c_right) and abs(c_right - c_left) <= PITCH_JUMP_SPLIT_CENTS:
                out_voiced[gap_start:gap_end] = True
                out_cents[gap_start:gap_end] = np.linspace(c_left, c_right, gap_len + 2)[1:-1]
    return out_cents, out_voiced


def _detect_onset_energy_dips(frame_rms: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Flag voiced frames where an RMS trough (>=6 dB dip) rises sharply (>=4 dB within 40 ms)."""
    n = frame_rms.size
    boundaries = np.zeros(n, dtype=bool)
    rms_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    for i in range(3, n - 4):
        if not voiced[i]:
            continue
        local_prev_peak = float(np.max(rms_db[max(0, i - 6) : i]))
        dip_db = local_prev_peak - float(rms_db[i])
        if dip_db < 6.0:
            continue
        future_peak = float(np.max(rms_db[i + 1 : min(n, i + 5)]))
        rise_db = future_peak - float(rms_db[i])
        if rise_db >= 4.0 and float(rms_db[i]) <= float(rms_db[i - 1]):
            boundaries[i] = True
    return boundaries


def segment_voiced_notes(
    f0_hz: np.ndarray,
    voiced_mask: np.ndarray,
    frame_rms: np.ndarray,
) -> list[NoteSegment]:
    """Group voiced frames into discrete note segments, splitting on gaps, jumps, and onset dips."""
    cents_raw = _hz_to_midi_cents(f0_hz)
    cents, voiced = _bridge_short_gaps(cents_raw, voiced_mask & np.isfinite(cents_raw))
    onset_dips = _detect_onset_energy_dips(frame_rms, voiced)

    segments: list[NoteSegment] = []
    n = voiced.size
    start: int | None = None
    body_cents: list[float] = []

    for i in range(n):
        if not voiced[i] or not np.isfinite(cents[i]):
            if start is not None:
                if i - start >= MIN_NOTE_FRAMES:
                    segments.append(NoteSegment(start, i))
                start = None
                body_cents = []
            continue

        if start is None:
            start = i
            body_cents = [float(cents[i])]
            continue

        prev_c = float(cents[i - 1])
        local_med = float(np.median(body_cents[-7:]))
        jump_prev = abs(float(cents[i]) - prev_c) > PITCH_JUMP_SPLIT_CENTS
        jump_med = len(body_cents) >= 4 and abs(float(cents[i]) - local_med) > PITCH_JUMP_SPLIT_CENTS
        if jump_prev or jump_med or onset_dips[i]:
            if i - start >= MIN_NOTE_FRAMES:
                segments.append(NoteSegment(start, i))
            start = i
            body_cents = [float(cents[i])]
        else:
            body_cents.append(float(cents[i]))

    if start is not None and n - start >= MIN_NOTE_FRAMES:
        segments.append(NoteSegment(start, n))
    return segments


def compute_note_shift_cents(
    median_cents: float,
    allowed_pitch_classes: tuple[int, ...],
    tuning_offset_cents: float,
    correction_strength: float = 0.70,
    deadband_cents: float = 18.0,
    max_shift_cents: float = 180.0,
) -> tuple[float, float, float]:
    """Return (target_cents, delta_cents, applied_shift_cents) with humanization invariants."""
    aligned = median_cents - tuning_offset_cents
    center_midi = round(aligned / 100.0)

    best_midi = center_midi
    best_dist = float("inf")
    for candidate in range(center_midi - 12, center_midi + 13):
        if candidate % 12 in allowed_pitch_classes:
            dist = abs(candidate * 100.0 - aligned)
            if dist < best_dist:
                best_dist = dist
                best_midi = candidate

    target_cents = best_midi * 100.0 + tuning_offset_cents
    delta_cents = target_cents - median_cents

    # INVARIANT: Deadband leaves naturally in-tune notes untouched; partial pull preserves
    # human nuance; safety clamp prevents artifacts on extreme pitch errors or tracking glitches.
    if abs(delta_cents) <= deadband_cents:
        return target_cents, delta_cents, 0.0

    strength = max(0.0, min(1.0, float(correction_strength)))
    applied = delta_cents * strength
    applied = max(-max_shift_cents, min(max_shift_cents, applied))
    return target_cents, delta_cents, applied


def _shift_segment_rubberband(
    segment_audio: np.ndarray,
    sample_rate: int,
    shift_cents: float,
) -> np.ndarray | None:
    """Shift pitch using Rubber Band R3 finer engine with formant preservation."""
    semitones = shift_cents / 100.0
    n_samples = segment_audio.shape[0]
    rb_bin = shutil.which("rubberband")

    if rb_bin is not None:
        peak = float(np.max(np.abs(segment_audio))) if segment_audio.size else 0.0
        headroom = (0.5 / peak) if (math.isfinite(peak) and peak > 0.5) else 1.0
        with tempfile.TemporaryDirectory() as tmpdir:
            in_wav = Path(tmpdir) / "in.wav"
            out_wav = Path(tmpdir) / "out.wav"
            sf.write(str(in_wav), (segment_audio * headroom).astype(np.float32), sample_rate, subtype="FLOAT")

            # Try R3 finer engine (-3) + formant preservation (-F); fall back to -F for Rubber Band v2.
            for flags in (["-q", "-3", "-F"], ["-q", "-F"]):
                cmd = [rb_bin, *flags, "-p", f"{semitones:.6f}", str(in_wav), str(out_wav)]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
                if proc.returncode == 0 and out_wav.is_file():
                    shifted, _ = sf.read(str(out_wav), dtype="float32")
                    shifted_arr = np.asarray(shifted, dtype=np.float32)
                    if headroom < 1.0:
                        shifted_arr = shifted_arr / headroom
                    return _fit_exact_length(shifted_arr, n_samples)

    try:
        import pyrubberband as pyrb

        shifted = pyrb.pitch_shift(
            segment_audio,
            sample_rate,
            n_steps=semitones,
            rbargs={"--fine": "", "--formant": ""},
        )
        return _fit_exact_length(np.asarray(shifted, dtype=np.float32), n_samples)
    except (ImportError, RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        logger.debug("pyrubberband R3 shift failed (%s)", exc)
        return None


def _shift_segment_parselmouth(
    segment_audio: np.ndarray,
    sample_rate: int,
    shift_cents: float,
) -> np.ndarray | None:
    """Shift pitch using Praat TD-PSOLA (parselmouth) preserving vocal formants."""
    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError:
        return None

    try:
        snd = parselmouth.Sound(segment_audio.astype(np.float64), sampling_frequency=float(sample_rate))
        manipulation = call(snd, "To Manipulation", 0.01, F0_MIN_HZ, F0_MAX_HZ)
        pitch_tier = call(manipulation, "Extract pitch tier")
        ratio = 2.0 ** (shift_cents / 1200.0)
        call(pitch_tier, "Multiply frequencies", snd.xmin, snd.xmax, ratio)
        call([pitch_tier, manipulation], "Replace pitch tier")
        resynth = call(manipulation, "Get resynthesis (overlap-add)")
        shifted = np.asarray(resynth.values[0], dtype=np.float32)
        return _fit_exact_length(shifted, segment_audio.shape[0])
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("parselmouth TD-PSOLA shift failed (%s)", exc)
        return None


def _shift_segment_librosa_fallback(
    segment_audio: np.ndarray,
    sample_rate: int,
    shift_cents: float,
) -> np.ndarray:
    shifted = librosa.effects.pitch_shift(
        segment_audio.astype(np.float32),
        sr=sample_rate,
        n_steps=shift_cents / 100.0,
    )
    return _fit_exact_length(np.asarray(shifted, dtype=np.float32), segment_audio.shape[0])


def _fit_exact_length(audio: np.ndarray, target_len: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.shape[0] == target_len:
        return np.ascontiguousarray(audio, dtype=np.float32)
    if audio.shape[0] > target_len:
        return np.ascontiguousarray(audio[:target_len], dtype=np.float32)
    return np.ascontiguousarray(
        np.pad(audio, (0, target_len - audio.shape[0]), mode="constant"),
        dtype=np.float32,
    )


def _apply_shift_with_backend(
    slice_audio: np.ndarray,
    sample_rate: int,
    shift_cents: float,
    preferred: ShifterBackendPref,
) -> tuple[np.ndarray, str]:
    order = (
        ("parselmouth", "rubberband")
        if preferred == "parselmouth"
        else ("rubberband", "parselmouth")
    )
    for backend in order:
        if backend == "rubberband":
            out = _shift_segment_rubberband(slice_audio, sample_rate, shift_cents)
            if out is not None:
                return out, "rubberband_r3"
        elif backend == "parselmouth":
            out = _shift_segment_parselmouth(slice_audio, sample_rate, shift_cents)
            if out is not None:
                return out, "parselmouth_psola"
    logger.warning("Neither rubberband nor parselmouth available; using librosa pitch_shift fallback.")
    return _shift_segment_librosa_fallback(slice_audio, sample_rate, shift_cents), "librosa_fallback"


def _cosine_ramp(length: int, rising: bool) -> np.ndarray:
    if length <= 0:
        return np.empty(0, dtype=np.float32)
    t = np.linspace(0.0, np.pi, length, endpoint=True, dtype=np.float64)
    curve = 0.5 * (1.0 - np.cos(t))
    return (curve if rising else 1.0 - curve).astype(np.float32)


def _build_pitchmap_and_blend_mask(
    n_samples: int,
    sample_rate: int,
    shift_jobs: list[tuple[int, int, float]],
    pad_lead: int,
) -> tuple[list[tuple[int, float]], np.ndarray]:
    """Build strictly increasing (sample_idx, semitones) pitchmap entries and dry/wet blend mask.

    INVARIANT: Every note body holds one constant shift value so vibrato, attack scoop,
    and release stay intact; transitions use 30 ms cosine ramps; unshifted/unvoiced regions
    have blend_w == 0.0 so consonants pass through bit-exact.
    """
    fade_full = max(1, round(CROSSFADE_SEC * sample_rate))
    step_5ms = max(1, round(0.005 * sample_rate))
    pts: dict[int, float] = {0: 0.0}

    def add_pt(pos: int, semi: float) -> None:
        clamped = max(0, min(n_samples + pad_lead, pos))
        pts[clamped] = semi

    blend_w = np.zeros(n_samples, dtype=np.float32)

    for i, (s_idx, e_idx, shift_cents) in enumerate(shift_jobs):
        semi = shift_cents / 100.0
        prev_job = shift_jobs[i - 1] if i > 0 else None
        next_job = shift_jobs[i + 1] if i + 1 < len(shift_jobs) else None

        gap_prev = (s_idx - prev_job[1]) if prev_job is not None else fade_full + 1
        gap_next = (next_job[0] - e_idx) if next_job is not None else fade_full + 1
        adj_prev = prev_job is not None and gap_prev <= fade_full
        adj_next = next_job is not None and gap_next <= fade_full
        touch_prev = prev_job is not None and gap_prev <= 0
        touch_next = next_job is not None and gap_next <= 0

        if adj_prev and prev_job is not None:
            prev_semi = prev_job[2] / 100.0
            r_start = max(prev_job[0] + fade_full // 2, s_idx - fade_full // 2) if prev_job[1] - prev_job[0] > fade_full else prev_job[1]
            r_end = min(e_idx, s_idx + fade_full // 2)
            if r_end <= r_start:
                r_start = max(prev_job[0], s_idx - fade_full // 4)
                r_end = min(e_idx, s_idx + fade_full // 4)
            steps = max(2, math.ceil((r_end - r_start) / step_5ms))
            for k in range(steps + 1):
                frac = k / steps
                ease = 0.5 * (1.0 - math.cos(math.pi * frac))
                add_pt(pad_lead + round(r_start + frac * (r_end - r_start)), prev_semi + ease * (semi - prev_semi))
        else:
            r_start = max(0, s_idx - fade_full // 2)
            add_pt(pad_lead + r_start, semi)
            add_pt(pad_lead + s_idx, semi)

        # Anchor interior endpoints only when an adjacent cosine ramp does not span across them.
        if not adj_next:
            add_pt(pad_lead + e_idx, semi)
            r_end = min(n_samples, e_idx + fade_full // 2)
            add_pt(pad_lead + r_end, semi)
            reset_pos = r_end + fade_full
            next_guard = (next_job[0] - fade_full) if next_job is not None else n_samples
            if reset_pos < next_guard:
                add_pt(pad_lead + reset_pos, 0.0)

        seg_len = e_idx - s_idx
        if seg_len > 0:
            env = np.ones(seg_len, dtype=np.float32)
            # Only omit edge crossfades when segments physically touch (gap <= 0); any positive gap
            # gets a cosine fade so brief unvoiced consonants never suffer a 1-sample step click.
            fi = 0 if touch_prev else min(fade_full, seg_len // 2)
            fo = 0 if touch_next else min(fade_full, seg_len // 2)
            if fi > 0:
                env[:fi] = _cosine_ramp(fi, rising=True)
            if fo > 0:
                env[seg_len - fo :] = np.minimum(env[seg_len - fo :], _cosine_ramp(fo, rising=False))
            blend_w[s_idx:e_idx] = np.maximum(blend_w[s_idx:e_idx], env)

    entries = sorted(pts.items(), key=lambda pair: pair[0])
    return entries, blend_w


def _shift_track_rubberband_pitchmap(
    mono: np.ndarray,
    sample_rate: int,
    shift_jobs: list[tuple[int, int, float]],
) -> np.ndarray | None:
    """Shift all voiced notes in one Rubber Band R3 --pitchmap pass with bit-exact dry bypass."""
    rb_bin = shutil.which("rubberband")
    if rb_bin is None or mono.shape[0] == 0 or not shift_jobs:
        return None

    n_samples = mono.shape[0]
    pad_lead = round(0.05 * sample_rate)
    pad_tail = round(0.05 * sample_rate)
    padded = np.pad(mono, (pad_lead, pad_tail), mode="constant")
    peak = float(np.max(np.abs(padded))) if padded.size else 0.0
    headroom = (0.5 / peak) if (math.isfinite(peak) and peak > 0.5) else 1.0
    entries, blend_w = _build_pitchmap_and_blend_mask(n_samples, sample_rate, shift_jobs, pad_lead)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            in_wav = Path(tmpdir) / "in.wav"
            out_wav = Path(tmpdir) / "out.wav"
            pm_file = Path(tmpdir) / "pitchmap.txt"
            sf.write(str(in_wav), (padded * headroom).astype(np.float32), sample_rate, subtype="FLOAT")
            pm_file.write_text(
                "\n".join(f"{idx} {semi:.6f}" for idx, semi in entries) + "\n",
                encoding="utf-8",
            )
            cmd = [
                rb_bin,
                "-q",
                "-3",
                "-F",
                "--pitchmap",
                str(pm_file),
                str(in_wav),
                str(out_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            if proc.returncode != 0 or not out_wav.is_file():
                logger.debug("rubberband --pitchmap failed (%s); falling back to per-segment", proc.stderr[:240])
                return None
            shifted_raw, _ = sf.read(str(out_wav), dtype="float32")
            shifted_arr = np.asarray(shifted_raw, dtype=np.float32)
            if headroom < 1.0:
                shifted_arr = shifted_arr / headroom
            if shifted_arr.ndim > 1:
                shifted_arr = np.mean(shifted_arr, axis=1)
            if shifted_arr.shape[0] <= pad_lead:
                return None
            shifted_full = _fit_exact_length(shifted_arr[pad_lead:], n_samples)
            out = shifted_full * blend_w + mono * (1.0 - blend_w)
            return np.ascontiguousarray(out, dtype=np.float32)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logger.debug("rubberband --pitchmap raised (%s); falling back to per-segment", exc)
        return None


def correct_vocal_pitch(
    vocal_mono: np.ndarray,
    sample_rate: int,
    key: str,
    scale: ScaleMode,
    tuning_offset_cents: float = 0.0,
    correction_strength: float = 0.70,
    deadband_cents: float = 18.0,
    max_shift_cents: float = 180.0,
    shifter_backend: ShifterBackendPref = "rubberband",
    f0_backend: F0BackendPref = "auto",
    precomputed_f0: tuple[np.ndarray, np.ndarray, str] | None = None,
) -> PitchCorrectionResult:
    """Run Stage B transparent note-based pitch correction preserving vibrato and consonants."""
    mono = np.ascontiguousarray(vocal_mono, dtype=np.float32)
    n_samples = mono.shape[0]
    hop_samples = max(1, round(HOP_SEC * sample_rate))

    if precomputed_f0 is not None:
        f0_hz, voiced_mask, f0_used = precomputed_f0
    else:
        f0_hz, voiced_mask, f0_used = extract_f0_10ms(mono, sample_rate, f0_backend=f0_backend)

    n_frames = voiced_mask.size
    frame_rms = _compute_frame_rms_10ms(mono, sample_rate, n_frames)
    segments = segment_voiced_notes(f0_hz, voiced_mask, frame_rms)
    cents_all = _hz_to_midi_cents(f0_hz)
    allowed_pcs = build_scale_pitch_classes(key, scale)

    note_infos: list[NoteCorrectionInfo] = []
    shift_jobs: list[tuple[int, int, float]] = []
    deadband_skipped = 0

    for seg in segments:
        seg_cents = cents_all[seg.start_frame : seg.end_frame]
        valid = seg_cents[np.isfinite(seg_cents)]
        if valid.size == 0:
            continue
        # Trim 10% edge frames on longer notes so attack scoop/release decay don't skew median.
        if valid.size >= 12:
            trim = max(1, round(valid.size * 0.10))
            body = valid[trim : valid.size - trim]
            if body.size > 0:
                valid = body
        median_c = float(np.median(valid))
        target_c, delta_c, applied_c = compute_note_shift_cents(
            median_cents=median_c,
            allowed_pitch_classes=allowed_pcs,
            tuning_offset_cents=tuning_offset_cents,
            correction_strength=correction_strength,
            deadband_cents=deadband_cents,
            max_shift_cents=max_shift_cents,
        )
        note_infos.append(
            NoteCorrectionInfo(
                start_sec=round(seg.start_frame * HOP_SEC, 3),
                end_sec=round(seg.end_frame * HOP_SEC, 3),
                median_cents=round(median_c, 2),
                target_cents=round(target_c, 2),
                delta_cents=round(delta_c, 2),
                applied_shift_cents=round(applied_c, 2),
            )
        )
        if abs(delta_c) <= deadband_cents:
            deadband_skipped += 1
        elif applied_c != 0.0:
            s_idx = max(0, min(n_samples, seg.start_frame * hop_samples))
            e_idx = max(s_idx, min(n_samples, seg.end_frame * hop_samples))
            if e_idx > s_idx:
                shift_jobs.append((s_idx, e_idx, applied_c))

    if not shift_jobs:
        return PitchCorrectionResult(
            audio=mono.copy(),
            notes=note_infos,
            voiced_mask_10ms=voiced_mask,
            f0_backend=f0_used,
            shifter_backend="bypass",
            notes_detected=len(note_infos),
            notes_corrected=0,
            notes_deadband_skipped=deadband_skipped,
            mean_abs_shift_cents=0.0,
            max_abs_shift_cents=0.0,
        )

    abs_shifts = [abs(job[2]) for job in shift_jobs]
    if shifter_backend in ("rubberband", "auto"):
        single_pass = _shift_track_rubberband_pitchmap(mono, sample_rate, shift_jobs)
        if single_pass is not None:
            return PitchCorrectionResult(
                audio=single_pass,
                notes=note_infos,
                voiced_mask_10ms=voiced_mask,
                f0_backend=f0_used,
                shifter_backend="rubberband_r3",
                notes_detected=len(note_infos),
                notes_corrected=len(shift_jobs),
                notes_deadband_skipped=deadband_skipped,
                mean_abs_shift_cents=round(float(np.mean(abs_shifts)), 2),
                max_abs_shift_cents=round(float(np.max(abs_shifts)), 2),
            )

    # Fallback: accumulate shifted notes with smooth 30 ms cosine crossfades over untouched audio.
    shifted_num = np.zeros(n_samples, dtype=np.float32)
    weight_den = np.zeros(n_samples, dtype=np.float32)
    pad_ctx = round(CONTEXT_PAD_SEC * sample_rate)
    fade_full = max(1, round(CROSSFADE_SEC * sample_rate))
    half_fade = fade_full // 2
    shifter_used = shifter_backend

    for i, (s_idx, e_idx, shift_cents) in enumerate(shift_jobs):
        adj_prev = i > 0 and (s_idx - shift_jobs[i - 1][1]) <= fade_full
        adj_next = i + 1 < len(shift_jobs) and (shift_jobs[i + 1][0] - e_idx) <= fade_full

        win_start = max(0, s_idx - (half_fade if adj_prev else 0))
        win_end = min(n_samples, e_idx + (half_fade if adj_next else 0))
        ext_start = max(0, win_start - pad_ctx)
        ext_end = min(n_samples, win_end + pad_ctx)

        shifted_ext, shifter_used = _apply_shift_with_backend(
            mono[ext_start:ext_end],
            sample_rate,
            shift_cents,
            shifter_backend,
        )
        lead_trim = win_start - ext_start
        seg_shifted = shifted_ext[lead_trim : lead_trim + (win_end - win_start)]
        seg_len = seg_shifted.shape[0]
        if seg_len == 0:
            continue

        env = np.ones(seg_len, dtype=np.float32)
        fade_in = min(fade_full, seg_len // 2)
        fade_out = min(fade_full, seg_len // 2)
        if fade_in > 0:
            env[:fade_in] = _cosine_ramp(fade_in, rising=True)
        if fade_out > 0:
            env[seg_len - fade_out :] = np.minimum(
                env[seg_len - fade_out :],
                _cosine_ramp(fade_out, rising=False),
            )
        shifted_num[win_start:win_end] += seg_shifted * env
        weight_den[win_start:win_end] += env

    orig_w = np.clip(1.0 - weight_den, 0.0, 1.0)
    total_w = np.maximum(weight_den + orig_w, 1e-8)
    output = ((shifted_num + mono * orig_w) / total_w).astype(np.float32)

    return PitchCorrectionResult(
        audio=np.ascontiguousarray(output, dtype=np.float32),
        notes=note_infos,
        voiced_mask_10ms=voiced_mask,
        f0_backend=f0_used,
        shifter_backend=shifter_used,
        notes_detected=len(note_infos),
        notes_corrected=len(shift_jobs),
        notes_deadband_skipped=deadband_skipped,
        mean_abs_shift_cents=round(float(np.mean(abs_shifts)), 2),
        max_abs_shift_cents=round(float(np.max(abs_shifts)), 2),
    )
