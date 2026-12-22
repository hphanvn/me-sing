"""End-to-end API tests covering Voices, Upload/Separation SSE, Solo, Duet, Split/Merge, and Fast Remix."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app
from backend.workers import get_job_runner


def _build_wav_bytes(duration_sec: float = 6.0, sr: int = 44100) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    audio = np.zeros((n, 2), dtype=np.float32)
    # Phrase 1: 0.3s - 2.3s (140 Hz)
    s1, e1 = int(0.3 * sr), int(2.3 * sr)
    p1 = 0.3 * np.sin(2 * np.pi * 140.0 * t[s1:e1])
    audio[s1:e1, 0] = p1
    audio[s1:e1, 1] = p1
    # Phrase 2: 3.7s - 5.7s (220 Hz)
    s2, e2 = int(3.7 * sr), int(5.7 * sr)
    p2 = 0.3 * np.sin(2 * np.pi * 220.0 * t[s2:e2])
    audio[s2:e2, 0] = p2
    audio[s2:e2, 1] = p2

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


async def _collect_sse_events(client: AsyncClient, job_id: str) -> list[dict]:
    events: list[dict] = []
    async with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


@pytest.mark.asyncio
async def test_full_dual_mode_solo_and_duet_e2e(tmp_path: Path) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=True))
    await init_db()
    app = create_app()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health check
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["mock_ai"] is True

        # 2. Create two voice profiles (Husband + Wife)
        v1_resp = await client.post(
            "/api/voices",
            data={
                "name": "My Voice",
                "vocal_type": "male_low",
                "baseline_f0_hz": "125",
                "color": "#e38b5b",
            },
        )
        assert v1_resp.status_code == 201
        v1 = v1_resp.json()
        assert v1["has_pth"] is True

        v2_resp = await client.post(
            "/api/voices",
            data={
                "name": "Wife",
                "vocal_type": "female_high",
                "baseline_f0_hz": "230",
                "color": "#5da89b",
            },
        )
        assert v2_resp.status_code == 201
        v2 = v2_resp.json()

        # Error check: reject unsupported audio format
        bad_upload = await client.post(
            "/api/projects",
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )
        assert bad_upload.status_code == 400

        # 3. Upload song -> SSE stem separation + vocal analysis
        wav_bytes = _build_wav_bytes()
        up_resp = await client.post(
            "/api/projects",
            files={"file": ("duet_demo.wav", wav_bytes, "audio/wav")},
            data={"name": "Duet Demo"},
        )
        assert up_resp.status_code == 201
        payload = up_resp.json()
        project_id = payload["project"]["id"]
        sep_job_id = payload["job"]["id"]
        assert payload["job"]["job_type"] == "separate"

        sep_events = await _collect_sse_events(client, sep_job_id)
        assert sep_events[-1]["status"] == "done"
        assert sep_events[-1]["stage"] == "done"

        proj_resp = await client.get(f"/api/projects/{project_id}")
        assert proj_resp.status_code == 200
        proj = proj_resp.json()
        assert proj["status"] == "ready"
        assert proj["has_stems"] is True
        assert len(proj["segments"]) >= 2

        # 4. Solo Mode render (1-tap)
        solo_job_resp = await client.post(
            f"/api/projects/{project_id}/render/solo",
            json={
                "voice_id": v1["id"],
                "pitch_shift": -2,
                "index_rate": 0.65,
                "protect": 0.33,
                "rms_mix_rate": 0.25,
                "mix": {
                    "key_shift": 0,
                    "vocal_volume_db": 1.0,
                    "instrumental_volume_db": -1.0,
                    "reverb_wet": 0.2,
                    "reverb_room_size": 0.45,
                    "highpass_hz": 80.0,
                    "export_format": "mp3",
                },
            },
        )
        assert solo_job_resp.status_code == 202
        solo_events = await _collect_sse_events(client, solo_job_resp.json()["id"])
        assert solo_events[-1]["status"] == "done"
        solo_render = solo_events[-1]["result"]["render"]
        assert solo_render["mode"] == "solo"
        assert solo_render["export_format"] == "mp3"

        audio_resp = await client.get(solo_render["audio_url"])
        assert audio_resp.status_code == 200
        assert len(audio_resp.content) > 2000

        # 5. Duet Mode: assign phrase 0 = Single v1, phrase 1 = Duet Blend (v1 + v2)
        seg0 = proj["segments"][0]
        seg1 = proj["segments"][1]

        p0_resp = await client.patch(
            f"/api/projects/{project_id}/segments/{seg0['id']}",
            json={
                "mode": "single",
                "voices": [{"voice_id": v1["id"], "pitch_shift": -1, "index_rate": 0.65, "protect": 0.33, "gain_db": 0.0}],
            },
        )
        assert p0_resp.status_code == 200
        assert p0_resp.json()["mode"] == "single"

        p1_resp = await client.patch(
            f"/api/projects/{project_id}/segments/{seg1['id']}",
            json={
                "mode": "duet",
                "stereo_spread": 0.35,
                "voices": [
                    {"voice_id": v1["id"], "pitch_shift": -4, "index_rate": 0.65, "protect": 0.33, "gain_db": 0.0},
                    {"voice_id": v2["id"], "pitch_shift": 2, "index_rate": 0.70, "protect": 0.33, "gain_db": 0.0},
                ],
            },
        )
        assert p1_resp.status_code == 200
        assert p1_resp.json()["mode"] == "duet"
        assert len(p1_resp.json()["voices"]) == 2

        # Test Split at Playhead & Merge Selected
        mid_sec = (seg0["start_sec"] + seg0["end_sec"]) / 2.0
        split_resp = await client.post(
            f"/api/projects/{project_id}/segments/split",
            json={"split_sec": mid_sec},
        )
        assert split_resp.status_code == 200
        after_split = split_resp.json()
        assert len(after_split) == len(proj["segments"]) + 1

        merge_resp = await client.post(
            f"/api/projects/{project_id}/segments/merge",
            json={"segment_ids": [after_split[0]["id"], after_split[1]["id"]]},
        )
        assert merge_resp.status_code == 200
        assert len(merge_resp.json()) == len(proj["segments"])

        # Render Duet Mix (WAV)
        duet_job_resp = await client.post(
            f"/api/projects/{project_id}/render/duet",
            json={
                "mix": {
                    "key_shift": 0,
                    "vocal_volume_db": 0.0,
                    "instrumental_volume_db": 0.0,
                    "reverb_wet": 0.22,
                    "reverb_room_size": 0.5,
                    "highpass_hz": 80.0,
                    "export_format": "wav",
                }
            },
        )
        assert duet_job_resp.status_code == 202
        duet_events = await _collect_sse_events(client, duet_job_resp.json()["id"])
        assert duet_events[-1]["status"] == "done"
        duet_render = duet_events[-1]["result"]["render"]
        assert duet_render["mode"] == "duet"
        assert duet_render["export_format"] == "wav"

        # 6. Fast Remix (<3s FX-only) on Solo render
        remix_job_resp = await client.post(
            f"/api/projects/{project_id}/remix",
            json={
                "render_id": solo_render["id"],
                "mix": {
                    "key_shift": 0,
                    "vocal_volume_db": 3.0,
                    "instrumental_volume_db": -2.0,
                    "reverb_wet": 0.32,
                    "reverb_room_size": 0.6,
                    "highpass_hz": 90.0,
                    "export_format": "mp3",
                },
            },
        )
        assert remix_job_resp.status_code == 202
        remix_events = await _collect_sse_events(client, remix_job_resp.json()["id"])
        assert remix_events[-1]["status"] == "done"
        remix_render = remix_events[-1]["result"]["render"]
        assert remix_render["mode"] == "solo"

        # 7. Verify Render History stores Solo + Duet + Remix versions on the same song
        final_proj = (await client.get(f"/api/projects/{project_id}")).json()
        modes = [r["mode"] for r in final_proj["renders"]]
        assert len(final_proj["renders"]) == 3
        assert "solo" in modes and "duet" in modes

        await get_job_runner().wait_all()
