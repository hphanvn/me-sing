"""End-to-end async API tests for Karaoke Studio track preparation, DSP job polling, A/B streaming, and MP3 download."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from backend.api import karaoke as karaoke_api
from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app
from backend.services import KARAOKE_SAMPLE_RATE, PreparedTrackFiles


def _build_chord_wav_bytes(sr: int = 44100, dur_sec: float = 2.0) -> bytes:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    mono = (
        0.18 * np.sin(2 * np.pi * 261.63 * t)
        + 0.14 * np.sin(2 * np.pi * 329.63 * t)
        + 0.14 * np.sin(2 * np.pi * 392.00 * t)
    ).astype(np.float32)
    stereo = np.stack([mono, mono], axis=-1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _build_vocal_wav_bytes(sr: int = KARAOKE_SAMPLE_RATE, dur_sec: float = 2.0) -> bytes:
    n = int(dur_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    # Slightly flat A4 (425 Hz) so correction runs
    sig = (0.3 * np.sin(2 * np.pi * 425.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_karaoke_track_prepare_and_job_process_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(data_dir=tmp_path / "data", mock_ai=True)
    reset_settings(settings)
    await init_db()
    app = create_app()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Error checks: unsupported upload extension & non-object JSON body
        bad_file = await client.post(
            "/api/tracks/prepare",
            files={"file": ("bad.txt", b"not audio", "text/plain")},
        )
        assert bad_file.status_code == 400
        bad_json = await client.post("/api/tracks/prepare", json=["not-an-object"])
        assert bad_json.status_code == 400

        # 2. Upload 44.1 kHz beat -> converted & cached to 48 kHz 24-bit stereo WAV
        beat_bytes = _build_chord_wav_bytes(sr=44100, dur_sec=3.0)
        prep_resp = await client.post(
            "/api/tracks/prepare",
            files={"file": ("my_beat.wav", beat_bytes, "audio/wav")},
        )
        assert prep_resp.status_code == 200
        track = prep_resp.json()
        track_id = track["track_id"]
        assert track["source_type"] == "upload"
        assert track["detected_key"] == "C"
        assert track["detected_scale"] == "major"
        assert track["beat_preview_url"] == f"/api/tracks/{track_id}/beat"

        beat_file = settings.karaoke_tracks_dir / track_id / "beat.wav"
        info = sf.info(str(beat_file))
        assert info.samplerate == 48000
        assert info.channels == 2
        assert info.subtype == "PCM_24"

        # Stream beat preview + fetch metadata
        get_track = await client.get(f"/api/tracks/{track_id}")
        assert get_track.status_code == 200
        stream_beat = await client.get(track["beat_preview_url"])
        assert stream_beat.status_code == 200
        assert len(stream_beat.content) > 10000

        # 3. Mocked YouTube track preparation + cache hit + invalid URL rejection
        bad_yt = await client.post("/api/tracks/prepare", json={"youtube_url": "https://evil.com/video"})
        assert bad_yt.status_code == 400

        yt_calls = {"count": 0}

        def _fake_prepare_yt(raw_url: str, tracks_root: Path) -> PreparedTrackFiles:
            yt_calls["count"] += 1
            t_dir = tracks_root / "yt_testVid1234"
            t_dir.mkdir(parents=True, exist_ok=True)
            b_path = t_dir / "beat.wav"
            b_path.write_bytes(beat_file.read_bytes())
            return PreparedTrackFiles(
                track_id="yt_testVid1234",
                source_type="youtube",
                source_key="youtube:testVid1234",
                title="Mock Karaoke Song",
                youtube_id="testVid1234",
                beat_path=b_path,
            )

        monkeypatch.setattr(karaoke_api, "prepare_youtube_track", _fake_prepare_yt)
        yt_resp1 = await client.post(
            "/api/tracks/prepare",
            json={"youtube_url": "https://youtu.be/testVid1234"},
        )
        assert yt_resp1.status_code == 200
        assert yt_resp1.json()["youtube_id"] == "testVid1234"
        yt_resp2 = await client.post(
            "/api/tracks/prepare",
            json={"youtube_url": "https://youtu.be/testVid1234"},
        )
        assert yt_resp2.status_code == 200
        assert yt_resp2.json()["track_id"] == "yt_testVid1234"
        assert yt_calls["count"] == 1

        # 4. Validation error checks on /api/jobs/process
        vocal_bytes = _build_vocal_wav_bytes()
        missing_track = await client.post(
            "/api/jobs/process",
            data={"track_id": "does_not_exist"},
            files={"raw_vocal": ("raw_vocal.wav", vocal_bytes, "audio/wav")},
        )
        assert missing_track.status_code == 404

        bad_strength = await client.post(
            "/api/jobs/process",
            data={"track_id": track_id, "correction_strength": "1.8"},
            files={"raw_vocal": ("raw_vocal.wav", vocal_bytes, "audio/wav")},
        )
        assert bad_strength.status_code == 400

        bad_scale = await client.post(
            "/api/jobs/process",
            data={"track_id": track_id, "scale_override": "dorian"},
            files={"raw_vocal": ("raw_vocal.wav", vocal_bytes, "audio/wav")},
        )
        assert bad_scale.status_code == 400

        bad_style = await client.post(
            "/api/jobs/process",
            data={"track_id": track_id, "vocal_style": "robot"},
            files={"raw_vocal": ("raw_vocal.wav", vocal_bytes, "audio/wav")},
        )
        assert bad_style.status_code == 400

        # 5. Full job processing -> poll GET /api/jobs/{job_id} -> A/B stream & download
        submit = await client.post(
            "/api/jobs/process",
            data={
                "track_id": track_id,
                "latency_offset_ms": "15",
                "key_override": "A",
                "scale_override": "minor",
                "vocal_style": "studio_pop",
                "correction_strength": "0.70",
                "reverb_amount": "0.25",
                "vocal_gain_db": "1.0",
            },
            files={"raw_vocal": ("raw_vocal.wav", vocal_bytes, "audio/wav")},
        )
        assert submit.status_code == 202
        job_id = submit.json()["job_id"]
        assert job_id == submit.json()["id"]

        done_job = None
        for _ in range(80):
            poll = await client.get(f"/api/jobs/{job_id}")
            assert poll.status_code == 200
            body = poll.json()
            if body["status"] in ("done", "error"):
                done_job = body
                break
            await asyncio.sleep(0.1)

        assert done_job is not None
        assert done_job["status"] == "done", done_job.get("error_message")
        res = done_job["result"]
        assert res["metrics"]["notes_corrected"] >= 1
        assert res["metrics"]["true_peak_dbfs"] <= -0.95
        assert res["metrics"]["vocal_style"] == "studio_pop"

        raw_mp3 = await client.get(res["raw_audio_url"])
        enh_mp3 = await client.get(res["enhanced_audio_url"])
        dl_mp3 = await client.get(res["download_url"])
        assert raw_mp3.status_code == 200 and len(raw_mp3.content) > 5000
        assert enh_mp3.status_code == 200 and len(enh_mp3.content) > 5000
        assert dl_mp3.status_code == 200
        assert "attachment" in dl_mp3.headers.get("content-disposition", "")
        assert dl_mp3.headers.get("content-type", "").startswith("audio/mpeg")
