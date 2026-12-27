"""Strong-assertion tests for Enhance Existing Recording (vocal_only, mixed_with_music, auto, .m4a, API)."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app
from backend.services import (
    KARAOKE_SAMPLE_RATE,
    analyze_vocal_pitch_histogram,
    detect_recording_mode,
    run_single_file_enhancement_pipeline,
)


def _synth_melody_mono(
    notes_hz: list[float],
    note_sec: float = 0.6,
    tuning_cents: float = 0.0,
    sr: int = KARAOKE_SAMPLE_RATE,
    noise_amp: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(11)
    ratio = 2.0 ** (tuning_cents / 1200.0)
    chunks: list[np.ndarray] = []
    for f_hz in notes_hz:
        n = int(note_sec * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f = f_hz * ratio
        sig = 0.32 * (np.sin(2.0 * np.pi * f * t) + 0.28 * np.sin(4.0 * np.pi * f * t))
        env = np.minimum(1.0, np.minimum(t / 0.03, (note_sec - t) / 0.03))
        chunks.append((sig * env).astype(np.float32))
    melody = np.concatenate(chunks)
    if noise_amp > 0.0:
        melody = (melody + rng.standard_normal(melody.shape[0]).astype(np.float32) * noise_amp).astype(
            np.float32
        )
    return melody


def _synth_mixed_stereo(sr: int = KARAOKE_SAMPLE_RATE, dur_sec: float = 3.0) -> np.ndarray:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Wide stereo C-major chord bed + sub-bass + centered slightly flat vocal line (425 Hz)
    pad_l = (
        0.14 * np.sin(2.0 * np.pi * 65.41 * t)
        + 0.14 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.12 * np.sin(2.0 * np.pi * 329.63 * t)
    )
    pad_r = (
        0.14 * np.sin(2.0 * np.pi * 65.41 * t)
        + 0.12 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.14 * np.sin(2.0 * np.pi * 392.00 * t)
    )
    vocal = np.zeros(n, dtype=np.float64)
    s, e = int(0.3 * sr), int(2.5 * sr)
    vocal[s:e] = 0.26 * (
        np.sin(2.0 * np.pi * 425.0 * t[s:e]) + 0.25 * np.sin(4.0 * np.pi * 425.0 * t[s:e])
    )
    return np.stack([(pad_l + vocal).astype(np.float32), (pad_r + vocal).astype(np.float32)], axis=-1)


def _encode_m4a(wav_path: Path, m4a_path: Path) -> Path:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-c:a", "aac", "-b:a", "192k", str(m4a_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ffmpeg AAC encode failed: {proc.stderr}"
    return m4a_path


def test_analyze_vocal_pitch_histogram_recovers_key_and_tuning_offset() -> None:
    # A minor scale notes sung +28 cents sharp of A4=440 Hz
    a_minor_hz = [220.0, 261.63, 329.63, 220.0, 293.66, 329.63, 392.00, 440.0, 220.0]
    ratio = 2.0 ** (28.0 / 1200.0)
    f0 = np.repeat(np.array(a_minor_hz, dtype=np.float64) * ratio, 12)
    rms = np.ones_like(f0, dtype=np.float32)

    key, scale, tuning_cents = analyze_vocal_pitch_histogram(f0, rms)
    assert key == "A"
    assert scale == "minor"
    assert 20.0 <= tuning_cents <= 36.0

    # Too few voiced frames returns safe C major / 0.0 fallback
    fb_key, fb_scale, fb_tuning = analyze_vocal_pitch_histogram(np.array([np.nan, 440.0, np.nan]))
    assert (fb_key, fb_scale, fb_tuning) == ("C", "major", 0.0)


def test_detect_recording_mode_distinguishes_vocal_only_and_mixed() -> None:
    mono_vocal = _synth_melody_mono([220.0, 261.63, 329.63, 293.66], note_sec=0.7)
    stereo_vocal = np.stack([mono_vocal, mono_vocal], axis=-1)
    assert detect_recording_mode(stereo_vocal, KARAOKE_SAMPLE_RATE) == "vocal_only"

    mixed = _synth_mixed_stereo(KARAOKE_SAMPLE_RATE, dur_sec=3.0)
    assert detect_recording_mode(mixed, KARAOKE_SAMPLE_RATE) == "mixed_with_music"


def test_single_file_vocal_only_m4a_and_mixed_pipelines(tmp_path: Path) -> None:
    # 1. Noisy, slightly sharp a cappella melody encoded to .m4a (iOS/Android voice memo format)
    noisy_vocal = _synth_melody_mono(
        [220.0, 261.63, 329.63, 220.0, 392.00],
        note_sec=0.6,
        tuning_cents=25.0,
        noise_amp=0.015,
    )
    v_wav = tmp_path / "memo.wav"
    sf.write(str(v_wav), noisy_vocal, KARAOKE_SAMPLE_RATE, subtype="PCM_16")
    memo_m4a = _encode_m4a(v_wav, tmp_path / "memo.m4a")

    v_res = run_single_file_enhancement_pipeline(
        input_path=memo_m4a,
        output_dir=tmp_path / "out_vocal",
        input_type="vocal_only",
        correction_strength=0.70,
        reverb_amount=0.25,
        background_cleanup_strength=0.50,
        mock_ai=True,
    )
    assert v_res.resolved_mode == "vocal_only"
    assert v_res.separation_backend == "none"
    assert 12.0 <= v_res.tuning_offset_cents <= 38.0
    assert -15.5 <= v_res.integrated_lufs <= -12.5
    assert v_res.true_peak_dbfs <= -0.95
    assert v_res.final_mix_path.is_file() and v_res.final_mix_path.stat().st_size > 10000
    assert v_res.raw_mix_path.is_file() and v_res.raw_mix_path.stat().st_size > 10000

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(v_res.final_mix_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "mp3"
    assert int(stream["bit_rate"]) == 320000

    # 2. Mixed stereo song + vocal in auto mode (detects mixed_with_music, runs stem separation + ducking)
    mixed = _synth_mixed_stereo(KARAOKE_SAMPLE_RATE, dur_sec=3.0)
    mixed_wav = tmp_path / "mixed.wav"
    sf.write(str(mixed_wav), mixed, KARAOKE_SAMPLE_RATE, subtype="PCM_16")

    m_res = run_single_file_enhancement_pipeline(
        input_path=mixed_wav,
        output_dir=tmp_path / "out_mixed",
        input_type="auto",
        correction_strength=0.70,
        reverb_amount=0.25,
        background_cleanup_strength=0.50,
        mock_ai=True,
    )
    assert m_res.resolved_mode == "mixed_with_music"
    assert m_res.separation_backend == "dsp_mid_side_fallback"
    v_stem = tmp_path / "out_mixed" / "stems" / "vocal.wav"
    i_stem = tmp_path / "out_mixed" / "stems" / "instrumental.wav"
    assert v_stem.is_file() and i_stem.is_file()
    assert sf.info(str(v_stem)).frames == sf.info(str(i_stem)).frames
    assert m_res.detected_key == "C"
    assert -16.0 <= m_res.integrated_lufs <= -12.0
    assert m_res.true_peak_dbfs <= -0.95
    assert m_res.final_mix_path.is_file() and m_res.raw_mix_path.is_file()


@pytest.mark.asyncio
async def test_enhance_file_api_e2e_and_validation(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", mock_ai=True)
    reset_settings(settings)
    await init_db()
    app = create_app()

    # Create fixtures
    mono_vocal = _synth_melody_mono([220.0, 261.63, 329.63, 220.0], note_sec=0.6)
    v_wav = tmp_path / "api_memo.wav"
    sf.write(str(v_wav), mono_vocal, KARAOKE_SAMPLE_RATE, subtype="PCM_16")
    memo_m4a = _encode_m4a(v_wav, tmp_path / "api_memo.m4a")

    mixed_wav = tmp_path / "api_mixed.wav"
    sf.write(str(mixed_wav), _synth_mixed_stereo(KARAOKE_SAMPLE_RATE, 3.0), KARAOKE_SAMPLE_RATE)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Error checks
        bad_ext = await client.post(
            "/api/jobs/enhance-file",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        bad_type = await client.post(
            "/api/jobs/enhance-file",
            data={"input_type": "karaoke_bad"},
            files={"file": ("memo.wav", v_wav.read_bytes(), "audio/wav")},
        )
        assert bad_type.status_code == 400

        bad_cleanup = await client.post(
            "/api/jobs/enhance-file",
            data={"background_cleanup_strength": "1.5"},
            files={"file": ("memo.wav", v_wav.read_bytes(), "audio/wav")},
        )
        assert bad_cleanup.status_code == 400

        empty_file = await client.post(
            "/api/jobs/enhance-file",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert empty_file.status_code == 400

        bad_style = await client.post(
            "/api/jobs/enhance-file",
            data={"vocal_style": "robot"},
            files={"file": ("memo.wav", v_wav.read_bytes(), "audio/wav")},
        )
        assert bad_style.status_code == 400

        # 1. Upload .m4a vocal-only recording
        sub_v = await client.post(
            "/api/jobs/enhance-file",
            data={
                "input_type": "vocal_only",
                "vocal_style": "warm_ballad",
                "correction_strength": "0.70",
                "reverb_amount": "0.25",
                "background_cleanup_strength": "0.60",
            },
            files={"file": ("api_memo.m4a", memo_m4a.read_bytes(), "audio/mp4")},
        )
        assert sub_v.status_code == 202
        v_job_id = sub_v.json()["job_id"]
        assert sub_v.json()["job_type"] == "enhance_file"

        done_v = None
        for _ in range(100):
            poll = await client.get(f"/api/jobs/{v_job_id}")
            assert poll.status_code == 200
            body = poll.json()
            if body["status"] in ("done", "error"):
                done_v = body
                break
            await asyncio.sleep(0.1)

        assert done_v is not None and done_v["status"] == "done", done_v
        vres = done_v["result"]
        assert vres["metrics"]["resolved_mode"] == "vocal_only"
        assert vres["metrics"]["separation_backend"] == "none"
        assert vres["metrics"]["vocal_style"] == "warm_ballad"
        raw_resp = await client.get(vres["raw_audio_url"])
        enh_resp = await client.get(vres["enhanced_audio_url"])
        dl_resp = await client.get(vres["download_url"])
        assert raw_resp.status_code == 200 and raw_resp.headers.get("content-type", "").startswith("audio/mpeg")
        assert enh_resp.status_code == 200 and enh_resp.headers.get("content-type", "").startswith("audio/mpeg")
        assert raw_resp.content[:3] == b"ID3" or raw_resp.content[:2] in (b"\xff\xfb", b"\xff\xf3")
        assert enh_resp.content[:3] == b"ID3" or enh_resp.content[:2] in (b"\xff\xfb", b"\xff\xf3")
        assert raw_resp.content != enh_resp.content
        assert dl_resp.status_code == 200
        assert "attachment" in dl_resp.headers.get("content-disposition", "")

        # 2. Upload mixed stereo recording with input_type="auto"
        sub_m = await client.post(
            "/api/jobs/enhance-file",
            data={"input_type": "auto", "key_override": "C", "scale_override": "major"},
            files={"file": ("api_mixed.wav", mixed_wav.read_bytes(), "audio/wav")},
        )
        assert sub_m.status_code == 202
        m_job_id = sub_m.json()["job_id"]

        done_m = None
        for _ in range(100):
            poll = await client.get(f"/api/jobs/{m_job_id}")
            body = poll.json()
            if body["status"] in ("done", "error"):
                done_m = body
                break
            await asyncio.sleep(0.1)

        assert done_m is not None and done_m["status"] == "done", done_m
        assert done_m["result"]["metrics"]["resolved_mode"] == "mixed_with_music"
        assert done_m["result"]["metrics"]["key_used"] == "C"
