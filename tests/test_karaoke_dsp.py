"""Strong-assertion tests for Karaoke Studio Stage A/B/C DSP pipeline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.services import (
    KARAOKE_SAMPLE_RATE,
    analyze_backing_track,
    apply_dynamic_mid_ducking,
    apply_studio_vocal_chain,
    attenuate_breaths,
    build_scale_pitch_classes,
    cleanup_vocal_noise,
    compute_note_shift_cents,
    correct_vocal_pitch,
    export_mp3_320k,
    load_and_align_vocal,
    master_normalize_and_limit,
    run_karaoke_enhancement_pipeline,
)


def _synth_chord_track(
    path: Path,
    chords_hz: list[tuple[float, ...]],
    tuning_cents: float = 0.0,
    chord_sec: float = 1.5,
    sr: int = KARAOKE_SAMPLE_RATE,
) -> Path:
    ratio = 2.0 ** (tuning_cents / 1200.0)
    chunks: list[np.ndarray] = []
    for chord in chords_hz:
        n = int(chord_sec * sr)
        t = np.arange(n, dtype=np.float64) / sr
        sig = np.zeros(n, dtype=np.float64)
        for f_hz in chord:
            f = f_hz * ratio
            sig += 0.16 * np.sin(2.0 * np.pi * f * t) + 0.06 * np.sin(4.0 * np.pi * f * t)
        env = np.minimum(1.0, np.minimum(t / 0.05, (chord_sec - t) / 0.05))
        sig *= env
        chunks.append(sig.astype(np.float32))
    mono = np.concatenate(chunks)
    stereo = np.stack([mono, mono], axis=-1)
    sf.write(str(path), stereo, sr, subtype="PCM_24")
    return path


def _synth_vibrato_note(
    freq_hz: float,
    dur_sec: float,
    sr: int = KARAOKE_SAMPLE_RATE,
    vibrato_hz: float = 5.5,
    vibrato_cents: float = 15.0,
    amp: float = 0.35,
) -> np.ndarray:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    inst_freq = freq_hz * (2.0 ** ((vibrato_cents * np.sin(2.0 * np.pi * vibrato_hz * t)) / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    sig = amp * (0.75 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase))
    env = np.minimum(1.0, np.minimum(t / 0.025, (dur_sec - t) / 0.025))
    return (sig * env).astype(np.float32)


def test_key_scale_and_tuning_offset_detection(tmp_path: Path) -> None:
    # C major progression: C - F - G - C at A4=440 Hz
    c_maj = _synth_chord_track(
        tmp_path / "cmaj.wav",
        [
            (261.63, 329.63, 392.00),
            (349.23, 440.00, 523.25),
            (392.00, 493.88, 587.33),
            (261.63, 329.63, 392.00),
        ],
        tuning_cents=0.0,
    )
    res_c = analyze_backing_track(c_maj)
    assert res_c.detected_key == "C"
    assert res_c.detected_scale == "major"
    assert abs(res_c.tuning_offset_cents) <= 8.0
    assert 5.8 <= res_c.duration_sec <= 6.2

    # E minor progression shifted +25 cents off A4=440 Hz
    e_min = _synth_chord_track(
        tmp_path / "emin_sharp.wav",
        [
            (164.81, 196.00, 246.94, 329.63),
            (246.94, 293.66, 369.99, 493.88),
            (220.00, 261.63, 329.63, 440.00),
            (164.81, 196.00, 246.94, 329.63),
        ],
        tuning_cents=25.0,
    )
    res_e = analyze_backing_track(e_min)
    assert res_e.detected_key == "E"
    assert res_e.detected_scale == "minor"
    assert 15.0 <= res_e.tuning_offset_cents <= 35.0

    # Silent track edge case
    silent = tmp_path / "silent.wav"
    sf.write(str(silent), np.zeros((KARAOKE_SAMPLE_RATE, 2), dtype=np.float32), KARAOKE_SAMPLE_RATE)
    res_s = analyze_backing_track(silent)
    assert res_s.detected_key == "C"
    assert res_s.tuning_offset_cents == 0.0


def test_humanization_rules_deadband_partial_pull_and_clamp() -> None:
    c_maj_pcs = build_scale_pitch_classes("C", "major")
    # A4 = MIDI 69 = 6900 cents
    _, delta_in, shift_in = compute_note_shift_cents(6912.0, c_maj_pcs, tuning_offset_cents=0.0)
    assert abs(delta_in - (-12.0)) < 0.01
    assert shift_in == 0.0  # within 18c deadband

    _, delta_edge, shift_edge = compute_note_shift_cents(6882.0, c_maj_pcs, tuning_offset_cents=0.0)
    assert abs(delta_edge - 18.0) < 0.01
    assert shift_edge == 0.0  # exact deadband boundary

    # -60c flat -> 70% pull = +42c
    target, delta, shift = compute_note_shift_cents(
        6840.0,
        c_maj_pcs,
        tuning_offset_cents=0.0,
        correction_strength=0.70,
    )
    assert target == 6900.0
    assert abs(delta - 60.0) < 0.01
    assert abs(shift - 42.0) < 0.01

    # Tuning offset +25c shifts A4 grid to 6925c
    target_t, delta_t, shift_t = compute_note_shift_cents(
        6865.0,
        c_maj_pcs,
        tuning_offset_cents=25.0,
        correction_strength=0.70,
    )
    assert abs(target_t - 6925.0) < 0.01
    assert abs(delta_t - 60.0) < 0.01
    assert abs(shift_t - 42.0) < 0.01

    # Safety clamp at +/-180c
    _, _, shift_clamped = compute_note_shift_cents(
        6900.0,
        (0,),  # C only: +300c / -300c away
        tuning_offset_cents=0.0,
        correction_strength=1.0,
        max_shift_cents=180.0,
    )
    assert abs(shift_clamped) == 180.0


def test_latency_alignment_and_natural_breath_control(tmp_path: Path) -> None:
    sr = KARAOKE_SAMPLE_RATE
    vocal = np.zeros(sr, dtype=np.float32)
    vocal[int(0.2 * sr) : int(0.4 * sr)] = 0.5
    v_path = tmp_path / "v.wav"
    sf.write(str(v_path), vocal, sr, subtype="FLOAT")

    delayed = load_and_align_vocal(v_path, target_samples=sr, latency_offset_ms=100.0, sample_rate=sr)
    assert delayed.shape == (sr,)
    assert int(np.argmax(np.abs(delayed) > 0.1)) == int(0.3 * sr)

    advanced = load_and_align_vocal(v_path, target_samples=sr, latency_offset_ms=-100.0, sample_rate=sr)
    assert advanced.shape == (sr,)
    assert int(np.argmax(np.abs(advanced) > 0.1)) == int(0.1 * sr)

    # Breath attenuation: realistic 400-4500 Hz unvoiced breath dips smoothly without hard silence
    from scipy.signal import butter, sosfiltfilt

    rng = np.random.default_rng(7)
    note1 = _synth_vibrato_note(220.0, 0.5, sr=sr, vibrato_cents=0.0, amp=0.4)
    raw_noise = rng.standard_normal(int(0.35 * sr)).astype(np.float32)
    sos_bp = butter(3, [400.0, 4500.0], btype="bandpass", fs=sr, output="sos")
    breath = sosfiltfilt(sos_bp, raw_noise).astype(np.float32)
    breath *= 0.045 / max(float(np.sqrt(np.mean(breath * breath))), 1e-8)
    note2 = _synth_vibrato_note(261.63, 0.5, sr=sr, vibrato_cents=0.0, amp=0.4)
    combo = np.concatenate([note1, breath, note2])
    n_frames = int(np.ceil(combo.shape[0] / int(0.01 * sr)))
    voiced_mask = np.zeros(n_frames, dtype=bool)
    voiced_mask[:50] = True
    voiced_mask[85:] = True

    out = attenuate_breaths(combo, sr, voiced_mask_10ms=voiced_mask)
    b_start, b_end = int(0.58 * sr), int(0.78 * sr)
    rms_before = float(np.sqrt(np.mean(combo[b_start:b_end] ** 2)))
    rms_after = float(np.sqrt(np.mean(out[b_start:b_end] ** 2)))
    gain_db = 20.0 * np.log10(rms_after / rms_before)
    assert -8.0 <= gain_db <= -4.0  # attenuated, NOT gated to digital silence
    assert rms_after > 1e-3

    # Voiced note energy stays unchanged
    v_rms_before = float(np.sqrt(np.mean(combo[int(0.1 * sr) : int(0.4 * sr)] ** 2)))
    v_rms_after = float(np.sqrt(np.mean(out[int(0.1 * sr) : int(0.4 * sr)] ** 2)))
    assert abs(v_rms_after - v_rms_before) < 1e-3


def test_note_based_pitch_correction_preserves_vibrato_and_bypasses_sibilants() -> None:
    sr = KARAOKE_SAMPLE_RATE
    rng = np.random.default_rng(42)

    # A4 detuned -60 cents (425.01 Hz) with natural 5.5 Hz vibrato (±15 cents)
    flat_a4_hz = 440.0 * (2.0 ** (-60.0 / 1200.0))
    sil = np.zeros(int(0.15 * sr), dtype=np.float32)
    sibilant = rng.standard_normal(int(0.15 * sr)).astype(np.float32) * 0.12
    # High-pass sibilant so it resembles 's'/'sh'
    sibilant = np.diff(sibilant, prepend=0.0).astype(np.float32)
    note = _synth_vibrato_note(flat_a4_hz, 1.2, sr=sr, vibrato_hz=5.5, vibrato_cents=15.0)
    vocal = np.concatenate([sil, sibilant, sil, note, sil])

    res = correct_vocal_pitch(
        vocal,
        sample_rate=sr,
        key="A",
        scale="minor",
        tuning_offset_cents=0.0,
        correction_strength=0.70,
        shifter_backend="rubberband",
        f0_backend="pyin",
    )
    assert res.audio.shape == vocal.shape
    assert res.notes_corrected >= 1
    assert res.shifter_backend == "rubberband_r3"
    # Verify shift is near +42 cents (70% of +60c)
    assert 30.0 <= res.mean_abs_shift_cents <= 54.0

    # Verify sibilant segment is bypassed bit-for-bit
    sib_s = int(0.15 * sr)
    sib_e = int(0.30 * sr)
    assert np.allclose(res.audio[sib_s:sib_e], vocal[sib_s:sib_e], atol=1e-6)

    # Verify post-correction pitch moved closer to 440 Hz while retaining vibrato spread
    import librosa

    n_s = int(0.55 * sr)
    n_e = int(1.55 * sr)
    f0_before, _, _ = librosa.pyin(vocal[n_s:n_e], fmin=200, fmax=600, sr=sr, hop_length=480)
    f0_after, _, _ = librosa.pyin(res.audio[n_s:n_e], fmin=200, fmax=600, sr=sr, hop_length=480)
    fb = f0_before[np.isfinite(f0_before)]
    fa = f0_after[np.isfinite(f0_after)]
    med_before = float(np.median(fb))
    med_after = float(np.median(fa))
    assert abs(med_after - 440.0) < abs(med_before - 440.0)
    assert med_after > med_before + 6.0  # raised noticeably toward A4=440 Hz
    spread_before = float(np.std(1200.0 * np.log2(fb / med_before)))
    spread_after = float(np.std(1200.0 * np.log2(fa / med_after)))
    assert spread_after >= spread_before * 0.65  # vibrato contour preserved

    # In-tune note inside deadband must NOT be shifted
    intune = _synth_vibrato_note(441.0, 0.8, sr=sr, vibrato_cents=0.0)
    res_dead = correct_vocal_pitch(intune, sr, key="A", scale="minor", shifter_backend="rubberband", f0_backend="pyin")
    assert res_dead.notes_corrected == 0
    assert np.allclose(res_dead.audio, intune, atol=1e-6)


def test_vocal_chain_ducking_mastering_and_mp3_320k_export(tmp_path: Path) -> None:
    sr = KARAOKE_SAMPLE_RATE
    t = np.arange(2 * sr, dtype=np.float64) / sr
    # 2 kHz tone inside 1-3 kHz ducking band
    beat_mono = (0.3 * np.sin(2.0 * np.pi * 2000.0 * t)).astype(np.float32)
    beat = np.stack([beat_mono, beat_mono], axis=-1)
    vocal_active = np.zeros(2 * sr, dtype=np.float32)
    vocal_active[sr:] = (0.3 * np.sin(2.0 * np.pi * 440.0 * t[sr:])).astype(np.float32)

    cleaned, denoise_used = cleanup_vocal_noise(vocal_active, sr, backend="auto")
    assert cleaned.shape == vocal_active.shape
    assert denoise_used in ("deepfilternet", "noisereduce", "spectral_gate")

    fx_vocal, fx_used = apply_studio_vocal_chain(vocal_active, sr, reverb_amount=0.25)
    assert fx_vocal.shape == (2 * sr, 2)
    assert fx_used in ("pedalboard", "scipy_dsp")

    ducked = apply_dynamic_mid_ducking(beat, vocal_active, sr)
    rms_quiet = float(np.sqrt(np.mean(ducked[int(0.2 * sr) : int(0.7 * sr)] ** 2)))
    rms_active = float(np.sqrt(np.mean(ducked[int(1.2 * sr) : int(1.8 * sr)] ** 2)))
    rms_orig = float(np.sqrt(np.mean(beat[int(0.2 * sr) : int(0.7 * sr)] ** 2)))
    assert abs(rms_quiet - rms_orig) < 1e-3
    duck_db = 20.0 * np.log10(rms_active / rms_orig)
    assert -3.0 <= duck_db <= -1.0

    # Master normalize to -14 LUFS and verify -1.0 dBFS ceiling
    mastered, lufs, peak_db = master_normalize_and_limit(ducked + fx_vocal * 0.5, sr, target_lufs=-14.0)
    assert -15.5 <= lufs <= -12.5
    assert peak_db <= -0.95
    assert float(np.max(np.abs(mastered))) <= 10.0 ** (-1.0 / 20.0) + 1e-4

    # Regression: a sharp spike must NOT distort quiet passages or introduce a step cliff at ceiling
    quiet_and_spike = np.full((sr, 2), 0.05, dtype=np.float32)
    quiet_and_spike[sr // 2, :] = 1.6
    lim_out, _, lim_peak_db = master_normalize_and_limit(quiet_and_spike, sr, target_lufs=-14.0)
    assert lim_peak_db <= -0.95
    assert float(np.max(np.abs(lim_out))) <= 10.0 ** (-1.0 / 20.0) + 1e-4
    # Quiet region must remain flat (zero global tanh harmonic distortion)
    assert float(np.std(lim_out[: sr // 4])) < 1e-4
    # Ramp across knee/ceiling must be monotonically non-decreasing (no -2.36 dB step drop)
    ramp = np.linspace(0.0, 1.4, sr, dtype=np.float32)
    ramp_stereo = np.stack([ramp, ramp], axis=-1)
    ramp_out, _, _ = master_normalize_and_limit(ramp_stereo, sr, target_lufs=-14.0)
    assert np.all(np.diff(ramp_out[sr // 2 :, 0]) >= -1e-4)

    # Export 320 kbps CBR MP3 and verify stream metadata with ffprobe
    mp3_path = export_mp3_320k(mastered, sr, tmp_path / "test_320k.mp3")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(mp3_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "mp3"
    assert int(stream["bit_rate"]) == 320000
    assert int(stream["channels"]) == 2


def test_full_pipeline_produces_final_and_raw_mp3(tmp_path: Path) -> None:
    beat_path = _synth_chord_track(
        tmp_path / "beat.wav",
        [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63)],
        chord_sec=1.5,
    )
    vocal = np.concatenate(
        [
            np.zeros(int(0.3 * KARAOKE_SAMPLE_RATE), dtype=np.float32),
            _synth_vibrato_note(440.0 * (2.0 ** (-55.0 / 1200.0)), 1.4),
            np.zeros(int(1.3 * KARAOKE_SAMPLE_RATE), dtype=np.float32),
        ]
    )
    vocal_path = tmp_path / "vocal.wav"
    sf.write(str(vocal_path), vocal, KARAOKE_SAMPLE_RATE, subtype="PCM_16")

    res = run_karaoke_enhancement_pipeline(
        beat_path=beat_path,
        vocal_path=vocal_path,
        output_dir=tmp_path / "out",
        key="A",
        scale="minor",
        tuning_offset_cents=0.0,
        latency_offset_ms=0.0,
        correction_strength=0.70,
        reverb_amount=0.25,
        vocal_gain_db=0.0,
    )
    assert res.final_mix_path.is_file() and res.final_mix_path.stat().st_size > 10000
    assert res.raw_mix_path.is_file() and res.raw_mix_path.stat().st_size > 10000
    assert res.pitch.notes_corrected >= 1
    assert res.true_peak_dbfs <= -0.95
