"""Single-file enhancement pipeline for pre-recorded a cappella vocals or mixed songs."""

from __future__ import annotations

import importlib.util
import logging
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from backend.audio import separate_with_audio_separator
from backend.schemas import EnhanceInputType, JobStage, ScaleMode, VocalStyle
from backend.services.music_analysis import (
    analyze_backing_track,
    analyze_vocal_pitch_histogram,
    normalize_key_name,
)
from backend.services.pitch_correction import (
    HOP_SEC,
    F0BackendPref,
    PitchCorrectionResult,
    ShifterBackendPref,
    correct_vocal_pitch,
    extract_f0_10ms,
)
from backend.services.vocal_mixer import (
    DenoiseBackendPref,
    ProgressHook,
    apply_dynamic_mid_ducking,
    apply_studio_vocal_chain,
    attenuate_breaths,
    auto_match_vocal_gain,
    cleanup_vocal_noise,
    export_mp3_320k,
    load_beat_stereo_f32,
    master_normalize_and_limit,
)
from backend.services.youtube_service import KARAOKE_SAMPLE_RATE, convert_to_beat_wav_48k24

logger = logging.getLogger(__name__)

ResolvedEnhanceMode = Literal["vocal_only", "mixed_with_music"]


@dataclass(frozen=True)
class SingleFileEnhancementResult:
    final_mix_path: Path
    raw_mix_path: Path
    sample_rate: int
    duration_sec: float
    input_type_requested: EnhanceInputType
    resolved_mode: ResolvedEnhanceMode
    separation_backend: str
    detected_key: str
    detected_scale: ScaleMode
    key_used: str
    scale_used: ScaleMode
    tuning_offset_cents: float
    correction_strength: float
    reverb_amount: float
    vocal_gain_db: float
    background_cleanup_strength: float
    auto_vocal_gain_db: float
    integrated_lufs: float
    true_peak_dbfs: float
    denoise_backend: str
    fx_backend: str
    pitch: PitchCorrectionResult
    vocal_style: VocalStyle = "natural"


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _pad_or_trim_stereo(audio: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    n = arr.shape[0]
    if n == target_len:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if n > target_len:
        return np.ascontiguousarray(arr[:target_len], dtype=np.float32)
    return np.ascontiguousarray(
        np.pad(arr, ((0, target_len - n), (0, 0)), mode="constant"),
        dtype=np.float32,
    )


def _compute_frame_rms_aligned(mono: np.ndarray, sample_rate: int, n_frames: int) -> np.ndarray:
    hop = max(1, round(HOP_SEC * sample_rate))
    win = hop * 2
    padded = np.pad(mono, (win // 2, win), mode="constant")
    rms = np.zeros(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        frame = padded[idx * hop : idx * hop + win]
        if frame.size:
            rms[idx] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
    return rms


def estimate_room_noise_snr_db(mono: np.ndarray, sample_rate: int) -> float:
    """Estimate SNR (dB) comparing 85th vs 15th percentile 20 ms frame RMS."""
    win = max(16, round(0.020 * sample_rate))
    n_blocks = mono.shape[0] // win
    if n_blocks < 5:
        return 40.0
    frames = mono[: n_blocks * win].reshape(n_blocks, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    active = float(np.percentile(rms, 85))
    floor = max(float(np.percentile(rms, 15)), 1e-6)
    floor_db = 20.0 * math.log10(floor)
    # Clean continuous legato vocals have quiet pauses below -58 dBFS or no true hiss floor;
    # avoid falsely boosting denoise on pure silence or quiet sustained singing.
    if floor_db < -58.0:
        return 40.0
    return round(float(20.0 * math.log10(max(active, 1e-6) / floor)), 1)


def detect_recording_mode(
    stereo_48k: np.ndarray,
    sample_rate: int = KARAOKE_SAMPLE_RATE,
) -> ResolvedEnhanceMode:
    """Classify a recording as 'vocal_only' or 'mixed_with_music' using stereo, bass, polyphony, HPSS."""
    if stereo_48k.shape[0] < max(2048, sample_rate // 4):
        return "vocal_only"

    left = stereo_48k[:, 0]
    right = stereo_48k[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_rms = float(np.sqrt(np.mean(mid * mid) + 1e-12))
    if mid_rms < 1e-5:
        return "vocal_only"

    side_rms = float(np.sqrt(np.mean(side * side) + 1e-12))
    side_mid_ratio = side_rms / (mid_rms + 1e-8)

    # Sub-bass vs vocal core ratio detects kick drums / basslines behind a vocal.
    sub_sos = butter(2, [35.0, 100.0], btype="bandpass", fs=sample_rate, output="sos")
    core_sos = butter(2, [180.0, 3500.0], btype="bandpass", fs=sample_rate, output="sos")
    sub_rms = float(np.sqrt(np.mean(sosfiltfilt(sub_sos, mid) ** 2) + 1e-12))
    core_rms = float(np.sqrt(np.mean(sosfiltfilt(core_sos, mid) ** 2) + 1e-12))
    sub_bass_ratio = sub_rms / (core_rms + 1e-8)

    # Downsample to 22,050 Hz for fast CQT chroma polyphony and HPSS percussive cues.
    target_sr = 22050
    gcd = math.gcd(sample_rate, target_sr)
    y_22k = np.ascontiguousarray(resample_poly(mid, target_sr // gcd, sample_rate // gcd), dtype=np.float32)

    median_polyphony = 1.0
    percussive_ratio = 0.0
    if y_22k.shape[0] >= 4096:
        try:
            chroma = librosa.feature.chroma_cqt(y=y_22k, sr=target_sr)
            frame_max = np.max(chroma, axis=0)
            active_cols = frame_max > 0.15
            if np.any(active_cols):
                strong_bins = chroma[:, active_cols] >= (0.38 * frame_max[active_cols][None, :])
                median_polyphony = float(np.median(np.sum(strong_bins, axis=0)))
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Chroma polyphony check skipped (%s)", exc)

        try:
            y_harm, y_perc = librosa.effects.hpss(y_22k)
            h_e = float(np.sum(y_harm * y_harm))
            p_e = float(np.sum(y_perc * y_perc))
            percussive_ratio = p_e / max(h_e + p_e, 1e-10)
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.debug("HPSS percussive check skipped (%s)", exc)

    has_stereo_bed = side_mid_ratio >= 0.16
    has_rich_chords = median_polyphony >= 3.0
    has_bass_and_harmony = sub_bass_ratio >= 0.22 and median_polyphony >= 2.5
    has_drums_and_harmony = percussive_ratio >= 0.32 and median_polyphony >= 2.2

    if has_stereo_bed or has_rich_chords or has_bass_and_harmony or has_drums_and_harmony:
        return "mixed_with_music"
    return "vocal_only"


def _release_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _try_demucs_separate(
    input_wav_48k: Path,
    work_dir: Path,
    target_samples: int,
    sample_rate: int,
) -> tuple[Path, Path] | None:
    demucs_bin = shutil.which("demucs")
    if demucs_bin is not None:
        base_cmd = [demucs_bin]
    elif importlib.util.find_spec("demucs") is not None:
        base_cmd = [sys.executable, "-m", "demucs"]
    else:
        return None

    with tempfile.TemporaryDirectory(dir=work_dir) as tmpdir:
        out_root = Path(tmpdir) / "demucs_out"
        cmd = [*base_cmd, "-n", "htdemucs", "--two-stems=vocals", "-o", str(out_root), str(input_wav_48k)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("demucs subprocess failed (%s); trying next separator", exc)
            return None
        if proc.returncode != 0:
            logger.debug("demucs exited %d: %s", proc.returncode, proc.stderr.strip()[:300])
            return None

        vocals_candidates = list(out_root.rglob("vocals.wav"))
        inst_candidates = list(out_root.rglob("no_vocals.wav"))
        if not vocals_candidates or not inst_candidates:
            return None

        v_out = work_dir / "vocal.wav"
        i_out = work_dir / "instrumental.wav"
        v_raw, v_sr = sf.read(str(vocals_candidates[0]), dtype="float32", always_2d=True)
        i_raw, i_sr = sf.read(str(inst_candidates[0]), dtype="float32", always_2d=True)
        if v_sr != sample_rate:
            gcd = math.gcd(v_sr, sample_rate)
            v_raw = resample_poly(v_raw, sample_rate // gcd, v_sr // gcd, axis=0)
        if i_sr != sample_rate:
            gcd = math.gcd(i_sr, sample_rate)
            i_raw = resample_poly(i_raw, sample_rate // gcd, i_sr // gcd, axis=0)
        sf.write(str(v_out), _pad_or_trim_stereo(v_raw, target_samples), sample_rate, subtype="FLOAT")
        sf.write(str(i_out), _pad_or_trim_stereo(i_raw, target_samples), sample_rate, subtype="FLOAT")
        _release_cuda_cache()
        return v_out, i_out


def _try_audio_separator_48k(
    input_wav_48k: Path,
    work_dir: Path,
    target_samples: int,
    sample_rate: int,
) -> tuple[Path, Path] | None:
    if importlib.util.find_spec("audio_separator") is None:
        return None
    try:
        with tempfile.TemporaryDirectory(dir=work_dir) as tmpdir:
            v_raw_path, i_raw_path = separate_with_audio_separator(
                source_path=input_wav_48k,
                stems_dir=Path(tmpdir),
                sample_rate=sample_rate,
            )
            v_out = work_dir / "vocal.wav"
            i_out = work_dir / "instrumental.wav"
            v_data, _ = sf.read(str(v_raw_path), dtype="float32", always_2d=True)
            i_data, _ = sf.read(str(i_raw_path), dtype="float32", always_2d=True)
            sf.write(str(v_out), _pad_or_trim_stereo(v_data, target_samples), sample_rate, subtype="FLOAT")
            sf.write(str(i_out), _pad_or_trim_stereo(i_data, target_samples), sample_rate, subtype="FLOAT")
            return v_out, i_out
    except (RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.debug("audio-separator failed (%s); falling back to DSP extraction", exc)
        return None
    finally:
        _release_cuda_cache()


def _dsp_mid_side_separate(
    source_stereo: np.ndarray,
    work_dir: Path,
    sample_rate: int,
) -> tuple[Path, Path]:
    """Phase-exact Mid/Side vocal-band fallback when neither demucs nor audio-separator is installed."""
    mid = 0.5 * (source_stereo[:, 0] + source_stereo[:, 1])
    if source_stereo.shape[0] > 64:
        sos = butter(2, [180.0, min(4500.0, sample_rate * 0.45)], btype="bandpass", fs=sample_rate, output="sos")
        vocal_mid = sosfiltfilt(sos, mid).astype(np.float32)
    else:
        vocal_mid = mid.astype(np.float32)
    vocal_stereo = np.stack([vocal_mid, vocal_mid], axis=-1).astype(np.float32)
    inst_stereo = (source_stereo - vocal_stereo).astype(np.float32)

    v_out = work_dir / "vocal.wav"
    i_out = work_dir / "instrumental.wav"
    sf.write(str(v_out), vocal_stereo, sample_rate, subtype="FLOAT")
    sf.write(str(i_out), inst_stereo, sample_rate, subtype="FLOAT")
    return v_out, i_out


def separate_recording_stems(
    input_wav_48k: Path,
    work_dir: Path,
    sample_rate: int = KARAOKE_SAMPLE_RATE,
    mock_ai: bool = False,
) -> tuple[Path, Path, str]:
    """Split a mixed 48 kHz recording into exact-length (vocal.wav, instrumental.wav, backend_name)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    source_stereo, sr = load_beat_stereo_f32(input_wav_48k, sample_rate=sample_rate)
    target_samples = source_stereo.shape[0]

    if not mock_ai:
        sep_res = _try_audio_separator_48k(input_wav_48k, work_dir, target_samples, sr)
        if sep_res is not None:
            return sep_res[0], sep_res[1], "audio_separator_roformer"

        demucs_res = _try_demucs_separate(input_wav_48k, work_dir, target_samples, sr)
        if demucs_res is not None:
            return demucs_res[0], demucs_res[1], "demucs_htdemucs"

    v_out, i_out = _dsp_mid_side_separate(source_stereo, work_dir, sr)
    return v_out, i_out, "dsp_mid_side_fallback"


def run_single_file_enhancement_pipeline(
    *,
    input_path: Path,
    output_dir: Path,
    input_type: EnhanceInputType = "auto",
    key_override: str | None = None,
    scale_override: ScaleMode | None = None,
    correction_strength: float = 0.70,
    reverb_amount: float = 0.25,
    vocal_gain_db: float = 0.0,
    vocal_style: VocalStyle = "natural",
    background_cleanup_strength: float = 0.50,
    deadband_cents: float = 18.0,
    max_shift_cents: float = 180.0,
    target_lufs: float = -14.0,
    sample_rate: int = KARAOKE_SAMPLE_RATE,
    shifter_backend: ShifterBackendPref = "rubberband",
    f0_backend: F0BackendPref = "auto",
    denoise_backend: DenoiseBackendPref = "auto",
    mock_ai: bool = False,
    export_wav_path: Path | None = None,
    preseparated_stems: tuple[Path, Path] | None = None,
    export_mp3: bool = True,
    export_raw_mp3: bool = True,
    progress_cb: ProgressHook | None = None,
) -> SingleFileEnhancementResult:
    """Enhance a standalone recording (.m4a/.mp3/.wav/.ogg/.flac) via vocal-only or mixed-song branch."""
    def report(stage: JobStage, progress: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(stage, progress, msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    report("converting", 0.08, "Converting uploaded recording to 48 kHz studio WAV...")
    source_48k = output_dir / "source_48k.wav"
    convert_to_beat_wav_48k24(input_path, source_48k, sample_rate=sample_rate)
    source_stereo, sr = load_beat_stereo_f32(source_48k, sample_rate=sample_rate)
    target_samples = source_stereo.shape[0]
    duration_sec = round(target_samples / float(sr), 3)

    resolved_mode: ResolvedEnhanceMode = (
        detect_recording_mode(source_stereo, sr) if input_type == "auto" else input_type
    )

    if resolved_mode == "mixed_with_music":
        if (
            preseparated_stems is not None
            and preseparated_stems[0].is_file()
            and preseparated_stems[1].is_file()
        ):
            vocal_wav, inst_wav = preseparated_stems
            sep_backend = "project_cached_stems"
        else:
            report("separating", 0.22, "Separating vocals and backing music stems...")
            vocal_wav, inst_wav, sep_backend = separate_recording_stems(
                source_48k,
                output_dir / "stems",
                sample_rate=sr,
                mock_ai=mock_ai,
            )

        report("analyzing", 0.36, "Analyzing backing track key, scale, and tuning reference...")
        analysis = analyze_backing_track(inst_wav)
        detected_key = analysis.detected_key
        detected_scale = analysis.detected_scale
        tuning_cents = analysis.tuning_offset_cents
        key_used = normalize_key_name(key_override) if key_override else detected_key
        scale_used: ScaleMode = scale_override if scale_override else detected_scale

        inst_stereo, _ = load_beat_stereo_f32(inst_wav, sample_rate=sr)
        inst_stereo = _pad_or_trim_stereo(inst_stereo, target_samples)
        vocal_stereo_raw, _ = load_beat_stereo_f32(vocal_wav, sample_rate=sr)
        vocal_mono_raw = np.mean(_pad_or_trim_stereo(vocal_stereo_raw, target_samples), axis=1, dtype=np.float32)

        report("sync_cleanup", 0.48, "Cleaning isolated vocal stem...")
        effective_cleanup = max(0.0, min(1.0, float(background_cleanup_strength)))
        cleaned, denoise_used = cleanup_vocal_noise(
            vocal_mono_raw,
            sr,
            backend=denoise_backend,
            strength=effective_cleanup,
        )

        report("pitch_correction", 0.60, "Tracking notes and applying transparent pitch correction...")
        pitch_res = correct_vocal_pitch(
            vocal_mono=cleaned,
            sample_rate=sr,
            key=key_used,
            scale=scale_used,
            tuning_offset_cents=tuning_cents,
            correction_strength=correction_strength,
            deadband_cents=deadband_cents,
            max_shift_cents=max_shift_cents,
            shifter_backend=shifter_backend,
            f0_backend=f0_backend,
        )

        report("studio_mix", 0.76, "Applying studio chain, dynamic mid-ducking, and -14 LUFS mastering...")
        breath_controlled = attenuate_breaths(pitch_res.audio, sr, voiced_mask_10ms=pitch_res.voiced_mask_10ms)
        fx_vocal, fx_used = apply_studio_vocal_chain(
            breath_controlled,
            sr,
            reverb_amount=reverb_amount,
            vocal_style=vocal_style,
        )
        ducked_inst = apply_dynamic_mid_ducking(inst_stereo, breath_controlled, sr)
        total_gain_db = auto_match_vocal_gain(fx_vocal, ducked_inst, sr, user_gain_db=vocal_gain_db)
        auto_only_db = round(total_gain_db - max(-6.0, min(6.0, vocal_gain_db)), 2)

        final_sum = (fx_vocal * _db_to_lin(total_gain_db) + ducked_inst).astype(np.float32)
        final_mastered, measured_lufs, measured_peak_db = master_normalize_and_limit(
            final_sum,
            sr,
            target_lufs=target_lufs,
        )
        raw_mastered = (
            master_normalize_and_limit(source_stereo, sr, target_lufs=target_lufs)[0]
            if export_raw_mp3
            else None
        )
    else:
        sep_backend = "none"
        vocal_mono_raw = np.mean(source_stereo, axis=1, dtype=np.float32)
        snr_db = estimate_room_noise_snr_db(vocal_mono_raw, sr)

        # Boost noise suppression smoothly only on voice memos with an audible non-vocal floor
        # in the 6-26 dB SNR window (never boost loud continuous legato singing with p15 >= -22 dBFS).
        base_cleanup = max(0.0, min(1.0, float(background_cleanup_strength)))
        win = max(16, round(0.020 * sr))
        n_blk = vocal_mono_raw.shape[0] // win
        has_distinct_floor = False
        if n_blk >= 8:
            blk_rms = np.sqrt(np.mean(vocal_mono_raw[: n_blk * win].reshape(n_blk, win) ** 2, axis=1) + 1e-12)
            p15_val = float(np.percentile(blk_rms, 15))
            p85_val = float(np.percentile(blk_rms, 85))
            has_distinct_floor = (p15_val < (p85_val * 0.50)) and (p15_val < 0.08)
        effective_cleanup = (
            min(1.0, base_cleanup + 0.20)
            if (base_cleanup > 0.01 and has_distinct_floor and 6.0 <= snr_db < 26.0)
            else base_cleanup
        )

        # Clean noise BEFORE extracting F0 so key estimation and pitch correction share one cleaner pass.
        report("sync_cleanup", 0.24, "Applying vocal-focused room noise cleanup...")
        cleaned, denoise_used = cleanup_vocal_noise(
            vocal_mono_raw,
            sr,
            backend=denoise_backend,
            strength=effective_cleanup,
        )

        report("analyzing", 0.40, "Estimating singer's tonal center, key, and pitch contour...")
        f0_hz, voiced_mask, f0_used = extract_f0_10ms(cleaned, sr, f0_backend=f0_backend)
        frame_rms = _compute_frame_rms_aligned(cleaned, sr, f0_hz.shape[0])
        detected_key, detected_scale, tuning_cents = analyze_vocal_pitch_histogram(f0_hz, frame_rms)
        key_used = normalize_key_name(key_override) if key_override else detected_key
        scale_used = scale_override if scale_override else detected_scale

        report("pitch_correction", 0.58, "Applying transparent note-level pitch correction...")
        pitch_res = correct_vocal_pitch(
            vocal_mono=cleaned,
            sample_rate=sr,
            key=key_used,
            scale=scale_used,
            tuning_offset_cents=tuning_cents,
            correction_strength=correction_strength,
            deadband_cents=deadband_cents,
            max_shift_cents=max_shift_cents,
            shifter_backend=shifter_backend,
            f0_backend=f0_backend,
            precomputed_f0=(f0_hz, voiced_mask, f0_used),
        )

        report("studio_mix", 0.76, "Applying studio EQ, de-esser, compression, reverb, and mastering...")
        breath_controlled = attenuate_breaths(pitch_res.audio, sr, voiced_mask_10ms=pitch_res.voiced_mask_10ms)
        fx_vocal, fx_used = apply_studio_vocal_chain(
            breath_controlled,
            sr,
            reverb_amount=reverb_amount,
            vocal_style=vocal_style,
        )
        clamped_trim = max(-6.0, min(6.0, float(vocal_gain_db)))
        final_sum = (fx_vocal * _db_to_lin(clamped_trim)).astype(np.float32)
        auto_only_db = 0.0

        final_mastered, measured_lufs, measured_peak_db = master_normalize_and_limit(
            final_sum,
            sr,
            target_lufs=target_lufs,
        )
        raw_mastered = (
            master_normalize_and_limit(source_stereo, sr, target_lufs=target_lufs)[0]
            if export_raw_mp3
            else None
        )

    export_msg = (
        "Mastering to -14 LUFS & exporting lossless 48 kHz WAV..."
        if (export_wav_path is not None and not export_mp3)
        else "Exporting 320 kbps CBR MP3 master and Original A/B preview..."
    )
    report("exporting", 0.90, export_msg)
    final_mp3 = (
        export_mp3_320k(final_mastered, sr, output_dir / "final_mix.mp3")
        if export_mp3
        else None
    )
    raw_mp3 = (
        export_mp3_320k(raw_mastered, sr, output_dir / "raw_mix.mp3")
        if (export_raw_mp3 and raw_mastered is not None)
        else None
    )
    if export_wav_path is not None:
        export_wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(export_wav_path), final_mastered, sr, subtype="PCM_24")

    return SingleFileEnhancementResult(
        final_mix_path=final_mp3 or export_wav_path or source_48k,
        raw_mix_path=raw_mp3 or source_48k,
        sample_rate=sr,
        duration_sec=duration_sec,
        input_type_requested=input_type,
        resolved_mode=resolved_mode,
        separation_backend=sep_backend,
        detected_key=detected_key,
        detected_scale=detected_scale,
        key_used=key_used,
        scale_used=scale_used,
        tuning_offset_cents=round(float(tuning_cents), 1),
        correction_strength=round(float(correction_strength), 2),
        reverb_amount=round(float(reverb_amount), 2),
        vocal_gain_db=round(float(vocal_gain_db), 2),
        background_cleanup_strength=round(float(effective_cleanup), 2),
        auto_vocal_gain_db=auto_only_db,
        integrated_lufs=measured_lufs,
        true_peak_dbfs=measured_peak_db,
        denoise_backend=denoise_used,
        fx_backend=fx_used,
        pitch=pitch_res,
        vocal_style=vocal_style,
    )
