"""Milestone 4 strong-assertion tests: Spotify pedalboard FX, pyrubberband key shift, and fast remix."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from backend.audio import (
    STANDARD_SAMPLE_RATE,
    analyze_vocals,
    load_audio_stereo_f32,
    mix_and_export,
    save_wav_f32,
)
from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app
from backend.schemas import MixSettings
from backend.workers import get_job_runner


@pytest.mark.parametrize("use_pedalboard", [True, False])
def test_studio_fx_highpass_reverb_and_limiter_ceiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_pedalboard: bool,
) -> None:
    if not use_pedalboard:
        import sys

        monkeypatch.setitem(sys.modules, "pedalboard", None)

    sr = STANDARD_SAMPLE_RATE
    n = 3 * sr
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Active vocal tone (440 Hz + 35 Hz sub-bass rumble) in first 1.5s, silence in trailing 1.5s
    vocal = np.zeros((n, 2), dtype=np.float32)
    active = int(1.5 * sr)
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t[:active]) + 0.4 * np.sin(
        2.0 * np.pi * 35.0 * t[:active]
    )
    vocal[:active, 0] = sig
    vocal[:active, 1] = sig
    vocal_path = save_wav_f32(tmp_path / "vocal.wav", vocal, sr)
    inst_path = save_wav_f32(tmp_path / "inst.wav", np.zeros((n, 2), dtype=np.float32), sr)

    dry_out = tmp_path / "dry.wav"
    wet_out = tmp_path / "wet.wav"
    hot_out = tmp_path / "hot.wav"

    mix_and_export(
        vocal_path=vocal_path,
        instrumental_path=inst_path,
        output_path=dry_out,
        mix=MixSettings(reverb_wet=0.0, highpass_hz=120.0, export_format="wav"),
    )
    mix_and_export(
        vocal_path=vocal_path,
        instrumental_path=inst_path,
        output_path=wet_out,
        mix=MixSettings(reverb_wet=0.45, reverb_room_size=0.8, highpass_hz=120.0, export_format="wav"),
    )
    mix_and_export(
        vocal_path=vocal_path,
        instrumental_path=inst_path,
        output_path=hot_out,
        mix=MixSettings(vocal_volume_db=12.0, reverb_wet=0.0, export_format="wav"),
    )

    dry_audio, _ = load_audio_stereo_f32(dry_out)
    wet_audio, _ = load_audio_stereo_f32(wet_out)
    hot_audio, _ = load_audio_stereo_f32(hot_out)

    assert dry_audio.shape == (n, 2)
    assert wet_audio.shape == (n, 2)

    # 1. Reverb produces audible wet tail in silent trailing region (1.55s - 2.3s)
    dry_tail_rms = float(np.sqrt(np.mean(dry_audio[int(1.55 * sr) : int(2.3 * sr)] ** 2)))
    wet_tail_rms = float(np.sqrt(np.mean(wet_audio[int(1.55 * sr) : int(2.3 * sr)] ** 2)))
    assert wet_tail_rms > dry_tail_rms + 0.005

    # 2. Highpass filter significantly attenuates 35 Hz rumble relative to 440 Hz tone
    spec = np.abs(np.fft.rfft(dry_audio[:active, 0]))
    freqs = np.fft.rfftfreq(active, d=1.0 / sr)
    mag_35 = float(spec[np.argmin(np.abs(freqs - 35.0))])
    mag_440 = float(spec[np.argmin(np.abs(freqs - 440.0))])
    assert mag_35 < mag_440 * 0.25

    # 3. Master -1 dBTP limiter caps even +12 dB vocal boost cleanly below 0.90 linear
    assert float(np.max(np.abs(hot_audio))) <= 0.90


def test_pyrubberband_master_key_shift_preserves_length_and_shifts_pitch(tmp_path: Path) -> None:
    sr = STANDARD_SAMPLE_RATE
    n = 3 * sr
    t = np.arange(n, dtype=np.float32) / float(sr)

    # 220 Hz pure tone instrumental shifted up +3 semitones -> ~261.6 Hz
    tone = 0.35 * np.sin(2.0 * np.pi * 220.0 * t)
    inst_path = save_wav_f32(tmp_path / "inst.wav", np.stack([tone, tone], axis=-1), sr)
    vocal_path = save_wav_f32(tmp_path / "vocal.wav", np.zeros((n, 2), dtype=np.float32), sr)

    shifted_out = tmp_path / "shifted.wav"
    mix_and_export(
        vocal_path=vocal_path,
        instrumental_path=inst_path,
        output_path=shifted_out,
        mix=MixSettings(key_shift=3, reverb_wet=0.0, export_format="wav"),
    )

    shifted_audio, out_sr = load_audio_stereo_f32(shifted_out)
    assert out_sr == sr
    assert shifted_audio.shape == (n, 2)

    analysis = analyze_vocals(shifted_out)
    assert analysis.median_f0_hz is not None
    expected_hz = 220.0 * (2.0 ** (3.0 / 12.0))  # 261.63 Hz
    assert abs(analysis.median_f0_hz - expected_hz) <= 12.0


@pytest.mark.asyncio
async def test_health_fx_capabilities_and_fast_remix_under_3s(tmp_path: Path) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=True))
    await init_db()
    app = create_app()

    sr = STANDARD_SAMPLE_RATE
    n = 4 * sr
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = 0.3 * np.sin(2.0 * np.pi * 180.0 * t)
    buf = io.BytesIO()
    sf.write(buf, np.stack([tone, tone], axis=-1), sr, format="WAV", subtype="FLOAT")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health = (await client.get("/api/health")).json()
        assert isinstance(health["pedalboard_available"], bool)
        assert health["pyrubberband_available"] is True

        v = (
            await client.post(
                "/api/voices",
                data={"name": "Lead", "vocal_type": "male_high", "baseline_f0_hz": "150"},
            )
        ).json()
        up = (
            await client.post(
                "/api/projects",
                files={"file": ("fast.wav", buf.getvalue(), "audio/wav")},
            )
        ).json()
        pid = up["project"]["id"]
        await get_job_runner().wait_all()

        solo_job = (
            await client.post(
                f"/api/projects/{pid}/render/solo",
                json={"voice_id": v["id"], "pitch_shift": 0},
            )
        ).json()
        await get_job_runner().wait_all()
        done_solo = (await client.get(f"/api/jobs/{solo_job['id']}")).json()
        render_id = done_solo["result"]["render"]["id"]

        t0 = time.monotonic()
        remix_job = (
            await client.post(
                f"/api/projects/{pid}/remix",
                json={
                    "render_id": render_id,
                    "mix": {
                        "key_shift": 2,
                        "vocal_volume_db": 2.0,
                        "instrumental_volume_db": -1.5,
                        "reverb_wet": 0.3,
                        "reverb_room_size": 0.65,
                        "highpass_hz": 90.0,
                        "export_format": "mp3",
                    },
                },
            )
        ).json()
        await get_job_runner().wait_all()
        elapsed = time.monotonic() - t0

        done_remix = (await client.get(f"/api/jobs/{remix_job['id']}")).json()
        assert done_remix["status"] == "done"
        assert elapsed < 3.0
