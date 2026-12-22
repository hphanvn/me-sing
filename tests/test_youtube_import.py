"""Strong-assertion tests for YouTube URL validation and /api/projects/youtube ingest pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.api import projects as projects_api
from backend.audio import STANDARD_SAMPLE_RATE, YouTubeDownloadResult, save_wav_f32, validate_youtube_url
from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app
from backend.workers import get_job_runner


def _write_two_phrase_wav(path: Path, sr: int = STANDARD_SAMPLE_RATE) -> Path:
    n = 6 * sr
    t = np.arange(n, dtype=np.float32) / float(sr)
    audio = np.zeros((n, 2), dtype=np.float32)
    s1, e1 = int(0.3 * sr), int(2.2 * sr)
    p1 = 0.3 * np.sin(2 * np.pi * 145.0 * t[s1:e1])
    audio[s1:e1, 0] = audio[s1:e1, 1] = p1
    s2, e2 = int(3.7 * sr), int(5.6 * sr)
    p2 = 0.3 * np.sin(2 * np.pi * 225.0 * t[s2:e2])
    audio[s2:e2, 0] = audio[s2:e2, 1] = p2
    return save_wav_f32(path, audio, sr)


async def _collect_sse_events(client: AsyncClient, job_id: str) -> list[dict]:
    events: list[dict] = []
    async with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


@pytest.mark.parametrize(
    ("raw_url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL12345", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://music.youtube.com/watch?v=abcDEF_1234", "abcDEF_1234"),
        ("https://m.youtube.com/shorts/xyz987_-ABC", "xyz987_-ABC"),
    ],
)
def test_validate_youtube_url_accepts_and_canonicalizes(raw_url: str, expected_id: str) -> None:
    canonical, video_id = validate_youtube_url(raw_url)
    assert video_id == expected_id
    assert canonical == f"https://www.youtube.com/watch?v={expected_id}"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not-a-url",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://vimeo.com/123456789",
        "https://evil.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/playlist?list=PL12345",
        "https://youtu.be/bad;rm-rf",
    ],
)
def test_validate_youtube_url_rejects_invalid_or_non_youtube(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_youtube_url(bad_url)


@pytest.mark.asyncio
async def test_youtube_import_api_e2e_and_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=True))
    await init_db()
    app = create_app()

    def _fake_download(url: str, output_dir: Path) -> YouTubeDownloadResult:
        _, video_id = validate_youtube_url(url)
        wav = _write_two_phrase_wav(output_dir / "source.wav")
        return YouTubeDownloadResult(
            audio_path=wav,
            title="My Favorite Duet Ballad",
            video_id=video_id,
        )

    monkeypatch.setattr(projects_api, "download_youtube_audio", _fake_download)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Invalid URL rejected immediately with HTTP 400
        bad_resp = await client.post(
            "/api/projects/youtube",
            json={"url": "https://example.com/not-youtube"},
        )
        assert bad_resp.status_code == 400
        assert "YouTube" in bad_resp.json()["detail"]

        # 2. Valid YouTube URL imports, downloads, separates, analyzes via SSE
        ok_resp = await client.post(
            "/api/projects/youtube",
            json={"url": "https://youtu.be/dQw4w9WgXcQ?t=15"},
        )
        assert ok_resp.status_code == 201
        body = ok_resp.json()
        project_id = body["project"]["id"]
        job_id = body["job"]["id"]
        assert body["job"]["job_type"] == "import_youtube"

        events = await _collect_sse_events(client, job_id)
        assert events[-1]["status"] == "done"
        assert events[-1]["stage"] == "done"

        proj_resp = await client.get(f"/api/projects/{project_id}")
        assert proj_resp.status_code == 200
        proj = proj_resp.json()
        assert proj["status"] == "ready"
        assert proj["name"] == "My Favorite Duet Ballad"
        assert proj["has_stems"] is True
        assert len(proj["segments"]) >= 2

        # 3. Verify original audio streams properly for WaveSurfer/player
        audio_resp = await client.get(proj["original_audio_url"])
        assert audio_resp.status_code == 200
        assert len(audio_resp.content) > 10000

        # 4. Download failure propagates cleanly to job & project error state
        def _failing_download(_url: str, _output_dir: Path) -> YouTubeDownloadResult:
            raise RuntimeError("Video unavailable (private)")

        monkeypatch.setattr(projects_api, "download_youtube_audio", _failing_download)
        fail_resp = await client.post(
            "/api/projects/youtube",
            json={"url": "https://www.youtube.com/watch?v=abcDEF_1234", "name": "Private Track"},
        )
        assert fail_resp.status_code == 201
        fail_proj_id = fail_resp.json()["project"]["id"]
        fail_job_id = fail_resp.json()["job"]["id"]

        fail_events = await _collect_sse_events(client, fail_job_id)
        assert fail_events[-1]["status"] == "error"
        assert "Video unavailable" in (fail_events[-1]["error_message"] or "")

        failed_proj = (await client.get(f"/api/projects/{fail_proj_id}")).json()
        assert failed_proj["status"] == "error"
        assert "Video unavailable" in (failed_proj["error_message"] or "")

        await get_job_runner().wait_all()
