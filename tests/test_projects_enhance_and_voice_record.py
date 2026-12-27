"""Strong-assertion tests for Projects Quick Auto-Enhance (no voice profile) and live Voice Sample recording."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import aiosqlite
import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from backend.audio import YouTubeDownloadResult
from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app


def _synth_mono_wav_bytes(freq_hz: float, duration_sec: float = 2.5, sr: int = 48000) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.ones(n, dtype=np.float64)
    fade = min(n // 8, round(0.03 * sr))
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    sig = (
        0.35 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.14 * np.sin(2.0 * np.pi * (2.0 * freq_hz) * t)
    ) * env
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _synth_melody_wav_bytes(sr: int = 48000) -> bytes:
    """Three-note melody (C4, E4, and G4 flat by -45c) so histogram centers at A4=440 while G4 triggers tuning."""
    def _note(freq_hz: float, dur_sec: float) -> np.ndarray:
        n = int(dur_sec * sr)
        t = np.arange(n, dtype=np.float64) / float(sr)
        env = np.ones(n, dtype=np.float64)
        fade = min(n // 8, round(0.025 * sr))
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        return ((0.35 * np.sin(2.0 * np.pi * freq_hz * t) + 0.12 * np.sin(4.0 * np.pi * freq_hz * t)) * env).astype(np.float32)

    gap = np.zeros(int(0.06 * sr), dtype=np.float32)
    sig = np.concatenate([
        _note(261.63, 0.8),
        gap,
        _note(329.63, 0.8),
        gap,
        _note(392.0 * (2.0 ** (-45.0 / 1200.0)), 0.9),
    ])
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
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
async def test_voice_sample_analyze_create_stream_validation_and_migration(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Seed a legacy voices table missing sample_path & sample_duration_sec to verify idempotent migration.
    async with aiosqlite.connect(data_dir / "vocalstudio.db") as db:
        await db.execute(
            """
            CREATE TABLE voices (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                color TEXT NOT NULL,
                vocal_type TEXT NOT NULL,
                baseline_f0_hz REAL NOT NULL,
                pth_path TEXT NOT NULL,
                index_path TEXT,
                default_index_rate REAL NOT NULL DEFAULT 0.65,
                default_protect REAL NOT NULL DEFAULT 0.33,
                default_rms_mix_rate REAL NOT NULL DEFAULT 0.25,
                created_at TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            INSERT INTO voices (id, name, color, vocal_type, baseline_f0_hz, pth_path, created_at)
            VALUES ('legacy1', 'Legacy', '#e38b5b', 'male_low', 115.0, '', '2026-01-01T00:00:00Z')
            """
        )
        await db.commit()

    reset_settings(Settings(data_dir=data_dir, mock_ai=False))
    await init_db()
    app = create_app()
    sample_bytes = _synth_mono_wav_bytes(220.0, duration_sec=2.0, sr=48000)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Legacy voice survived migration safely
        legacy_list = (await client.get("/api/voices")).json()
        assert any(v["id"] == "legacy1" and v["has_sample"] is False for v in legacy_list)

        # Analyze standalone recorded sample
        analyze_resp = await client.post(
            "/api/voices/analyze-sample",
            files={"sample_file": ("my_voice.wav", sample_bytes, "audio/wav")},
        )
        assert analyze_resp.status_code == 200
        analyzed = analyze_resp.json()
        assert 210.0 <= analyzed["baseline_f0_hz"] <= 230.0
        assert analyzed["vocal_type"] == "female_low"
        assert 1.9 <= analyzed["duration_sec"] <= 2.1
        assert analyzed["voiced_ratio"] > 0.5

        # Validation error paths
        assert (
            await client.post(
                "/api/voices/analyze-sample",
                files={"sample_file": ("bad.txt", b"hello", "text/plain")},
            )
        ).status_code == 400
        assert (
            await client.post(
                "/api/voices/analyze-sample",
                files={"sample_file": ("empty.wav", b"", "audio/wav")},
            )
        ).status_code == 400
        short_wav = _synth_mono_wav_bytes(220.0, duration_sec=0.2, sr=48000)
        assert (
            await client.post(
                "/api/voices/analyze-sample",
                files={"sample_file": ("short.wav", short_wav, "audio/wav")},
            )
        ).status_code == 400

        # Unvoiced silence returns voiced_ratio == 0.0 without error
        buf_sil = io.BytesIO()
        sf.write(buf_sil, np.zeros(48000, dtype=np.float32), 48000, format="WAV", subtype="PCM_16")
        sil_resp = await client.post(
            "/api/voices/analyze-sample",
            files={"sample_file": ("silence.wav", buf_sil.getvalue(), "audio/wav")},
        )
        assert sil_resp.status_code == 200
        assert sil_resp.json()["voiced_ratio"] == 0.0

        # Blank name, bad color, and out-of-range F0 rejected
        assert (
            await client.post("/api/voices", data={"name": "   ", "color": "#5da89b"}, files={"sample_file": ("s.wav", sample_bytes, "audio/wav")})
        ).status_code == 400
        assert (
            await client.post("/api/voices", data={"name": "BadColor", "color": "nothex"}, files={"sample_file": ("s.wav", sample_bytes, "audio/wav")})
        ).status_code == 422
        assert (
            await client.post("/api/voices", data={"name": "BadF0", "baseline_f0_hz": "0"}, files={"sample_file": ("s.wav", sample_bytes, "audio/wav")})
        ).status_code == 422

        # Create voice profile with recorded sample only (no .pth file, mock_ai=False)
        create_resp = await client.post(
            "/api/voices",
            data={
                "name": "My Live Voice",
                "vocal_type": "male_low",
                "auto_detect_pitch": "true",
                "color": "#5da89b",
            },
            files={"sample_file": ("live_sample.wav", sample_bytes, "audio/wav")},
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        voice_id = created["id"]
        assert created["has_sample"] is True
        assert created["has_pth"] is False
        assert created["sample_audio_url"] == f"/api/voices/{voice_id}/sample"
        assert 210.0 <= created["baseline_f0_hz"] <= 230.0
        assert created["vocal_type"] == "female_low"
        assert 1.9 <= created["sample_duration_sec"] <= 2.1

        # Streams valid 48 kHz mono WAV
        stream_resp = await client.get(created["sample_audio_url"])
        assert stream_resp.status_code == 200
        assert "audio/wav" in stream_resp.headers["content-type"]
        assert "attachment" not in stream_resp.headers.get("content-disposition", "").lower()
        loaded, sr = sf.read(io.BytesIO(stream_resp.content), dtype="float32")
        assert sr == 48000
        assert loaded.ndim == 1
        assert len(loaded) >= 90000

        # Empty voice profile rejected when mock_ai=False
        assert (await client.post("/api/voices", data={"name": "Empty Voice"})).status_code == 400

        # Sample-only voice profile rejected on non-mock Solo & Duet renders
        proj_dir = data_dir / "projects" / "p_nomock"
        stems = proj_dir / "stems"
        stems.mkdir(parents=True, exist_ok=True)
        dry_path = stems / "vocals_dry.wav"
        inst_path = stems / "instrumental.wav"
        dry_path.write_bytes(sample_bytes)
        inst_path.write_bytes(sample_bytes)
        async with aiosqlite.connect(data_dir / "vocalstudio.db") as db:
            await db.execute(
                """
                INSERT INTO projects (
                    id, name, original_filename, source_hash, source_path,
                    vocals_raw_path, vocals_dry_path, instrumental_path,
                    duration_sec, sample_rate, total_samples, status, created_at
                ) VALUES ('p_nomock', 'Test', 't.wav', 'h', ?, ?, ?, ?, 2.0, 44100, 88200, 'ready', '2026-01-01T00:00:00Z')
                """,
                (str(dry_path), str(dry_path), str(dry_path), str(inst_path)),
            )
            await db.execute(
                """
                INSERT INTO segments (id, project_id, idx, start_sec, end_sec, start_sample, end_sample, mode, voices_json)
                VALUES ('seg1', 'p_nomock', 0, 0.0, 2.0, 0, 88200, 'single', ?)
                """,
                (json.dumps([{"voice_id": voice_id, "pitch_shift": 0, "index_rate": 0.65, "protect": 0.33, "gain_db": 0.0}]),),
            )
            await db.commit()

        assert (
            await client.post("/api/projects/p_nomock/render/solo", json={"voice_id": voice_id})
        ).status_code == 400
        assert (
            await client.post("/api/projects/p_nomock/render/duet", json={})
        ).status_code == 400

        # Corrupt audio returns HTTP 400 (not 500)
        assert (
            await client.post(
                "/api/voices/analyze-sample",
                files={"sample_file": ("corrupt.wav", b"not valid audio bytes", "audio/wav")},
            )
        ).status_code == 400
        assert (
            await client.post(
                "/api/voices",
                data={"name": "Corrupt"},
                files={"sample_file": ("corrupt.wav", b"not valid audio bytes", "audio/wav")},
            )
        ).status_code == 400

        # Oversized voice sample returns HTTP 413
        with patch("backend.api.voices._MAX_SAMPLE_BYTES", 1024):
            assert (
                await client.post(
                    "/api/voices/analyze-sample",
                    files={"sample_file": ("big.wav", b"x" * 2048, "audio/wav")},
                )
            ).status_code == 413

        # Explicit baseline_f0_hz with auto_detect_pitch=False is preserved even when uploading a 220 Hz sample
        explicit_resp = await client.post(
            "/api/voices",
            data={
                "name": "Explicit Low",
                "vocal_type": "male_low",
                "baseline_f0_hz": "120.0",
                "auto_detect_pitch": "false",
            },
            files={"sample_file": ("live_220.wav", sample_bytes, "audio/wav")},
        )
        assert explicit_resp.status_code == 201
        explicit_voice = explicit_resp.json()
        assert explicit_voice["baseline_f0_hz"] == 120.0
        assert explicit_voice["vocal_type"] == "male_low"
        assert (await client.delete(f"/api/voices/{explicit_voice['id']}")).status_code == 204

        # MAX_SAMPLE_DURATION_SEC violation returns HTTP 400
        with patch("backend.services.voice_profile.MAX_SAMPLE_DURATION_SEC", 1.0):
            assert (
                await client.post(
                    "/api/voices/analyze-sample",
                    files={"sample_file": ("too_long.wav", sample_bytes, "audio/wav")},
                )
            ).status_code == 400

        # Non-finite float32 WAV in soundfile fallback (no ffmpeg/ffprobe) returns HTTP 400
        nan_buf = io.BytesIO()
        nan_samples = np.full(48000, 0.1, dtype=np.float32)
        nan_samples[100] = np.nan
        sf.write(nan_buf, nan_samples, 48000, format="WAV", subtype="FLOAT")
        with patch("backend.services.voice_profile.shutil.which", return_value=None):
            assert (
                await client.post(
                    "/api/voices/analyze-sample",
                    files={"sample_file": ("nan.wav", nan_buf.getvalue(), "audio/wav")},
                )
            ).status_code == 400

            # Excessive channel count (>8) in soundfile fallback returns HTTP 400
            ch_buf = io.BytesIO()
            ch_samples = np.full((48000, 10), 0.1, dtype=np.float32)
            sf.write(ch_buf, ch_samples, 48000, format="WAV", subtype="PCM_16")
            assert (
                await client.post(
                    "/api/voices/analyze-sample",
                    files={"sample_file": ("ch10.wav", ch_buf.getvalue(), "audio/wav")},
                )
            ).status_code == 400

        # Voice sample F0 analysis forces CPU-only backend even when settings.f0_backend="torchfcpe"
        from backend.services import voice_profile

        seen_backends: list[str] = []
        orig_extract = voice_profile.extract_f0_10ms

        def _spy_extract(*args, **kwargs):
            seen_backends.append(str(kwargs.get("f0_backend")))
            return orig_extract(*args, **kwargs)

        reset_settings(Settings(data_dir=data_dir, mock_ai=False, f0_backend="torchfcpe"))
        try:
            with patch.object(voice_profile, "extract_f0_10ms", side_effect=_spy_extract):
                cpu_resp = await client.post(
                    "/api/voices/analyze-sample",
                    files={"sample_file": ("cpu_check.wav", sample_bytes, "audio/wav")},
                )
        finally:
            reset_settings(Settings(data_dir=data_dir, mock_ai=False))
        assert cpu_resp.status_code == 200
        assert seen_backends == ["swiftf0"]

        # Delete cleans up sample directory on disk
        assert (await client.delete(f"/api/voices/{voice_id}")).status_code == 204
        assert (await client.get(f"/api/voices/{voice_id}/sample")).status_code == 404
        assert (data_dir / "voices" / voice_id).exists() is False


@pytest.mark.asyncio
async def test_project_quick_auto_enhance_youtube_wav_and_gpu_lock(
    tmp_path: Path,
) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=True))
    await init_db()
    app = create_app()
    vocal_bytes = _synth_melody_wav_bytes(sr=48000)

    from backend.workers import get_job_runner

    runner = get_job_runner()
    seen_locks: list[bool] = []
    orig_submit = runner.submit

    async def _spy_submit(*args, **kwargs):
        seen_locks.append(bool(kwargs.get("require_gpu_lock")))
        return await orig_submit(*args, **kwargs)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/voices")).json() == []

        # 1. Upload vocal_only with auto_enhance=true and vocal_style=warm_ballad:
        #    must skip stem separation (0 calls) and hold GPU lock.
        with (
            patch.object(runner, "submit", side_effect=_spy_submit),
            patch("backend.api.projects.run_stem_separation") as sep_spy,
        ):
            up_resp = await client.post(
                "/api/projects",
                data={
                    "name": "My Phone Take",
                    "auto_enhance": "true",
                    "vocal_style": "warm_ballad",
                    "input_type": "vocal_only",
                },
                files={"file": ("take.wav", vocal_bytes, "audio/wav")},
            )
            assert up_resp.status_code == 201
            payload = up_resp.json()
            project_id = payload["project"]["id"]
            events = await _collect_sse_events(client, payload["job"]["id"])
            assert sep_spy.call_count == 0
        assert seen_locks == [True]
        final_evt = events[-1]
        assert final_evt["status"] == "done", final_evt
        mp3_render = final_evt["result"]["render"]
        assert mp3_render["mode"] == "enhance"
        assert mp3_render["export_format"] == "mp3"
        metrics = mp3_render["settings"]["metrics"]
        assert metrics["vocal_style"] == "warm_ballad"
        assert metrics["resolved_mode"] == "vocal_only"
        # Matches aligned preset default (0.72, 0.45)
        assert metrics["correction_strength"] == 0.72
        assert metrics["reverb_amount"] == 0.45
        assert metrics["notes_corrected"] > 0
        assert metrics["mean_abs_shift_cents"] > 5.0
        assert -16.0 <= metrics["integrated_lufs"] <= -12.0
        assert metrics["true_peak_dbfs"] <= -0.95

        # Stream MP3 render & verify actual 320 kbps MP3 stream via ffprobe
        audio_resp = await client.get(mp3_render["audio_url"])
        assert audio_resp.status_code == 200
        assert "audio/mpeg" in audio_resp.headers["content-type"]
        mp3_check_path = tmp_path / "out_check.mp3"
        mp3_check_path.write_bytes(audio_resp.content)
        probe = await asyncio.to_thread(
            subprocess.run,
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(mp3_check_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        stream = json.loads(probe.stdout)["streams"][0]
        assert stream["codec_name"] == "mp3"
        assert int(stream["bit_rate"]) == 320000

        # 2. Fast-remixing an enhance render returns HTTP 400
        assert (
            await client.post(
                f"/api/projects/{project_id}/remix",
                json={
                    "render_id": mp3_render["id"],
                    "mix": {
                        "key_shift": 0,
                        "vocal_volume_db": 0,
                        "instrumental_volume_db": 0,
                        "reverb_wet": 0.2,
                        "reverb_room_size": 0.5,
                        "highpass_hz": 80,
                        "export_format": "mp3",
                    },
                },
            )
        ).status_code == 400

        # 3. Invalid key_override returns HTTP 400
        assert (
            await client.post(
                f"/api/projects/{project_id}/render/enhance",
                json={"key_override": "H#"},
            )
        ).status_code == 400

        # 4. Studio Enhance tab re-render in lossless WAV 48 kHz + verify GPU lock flag
        #    and forced vocal_gain_db=0.0 persistence for vocal_only.
        seen_locks.clear()
        with patch.object(runner, "submit", side_effect=_spy_submit):
            enh_resp = await client.post(
                f"/api/projects/{project_id}/render/enhance",
                json={
                    "input_type": "vocal_only",
                    "vocal_style": "studio_pop",
                    "correction_strength": 0.82,
                    "reverb_amount": 0.35,
                    "vocal_gain_db": 4.5,
                    "export_format": "wav",
                },
            )
        assert enh_resp.status_code == 202
        assert seen_locks == [True]
        enh_events = await _collect_sse_events(client, enh_resp.json()["id"])
        assert enh_events[-1]["status"] == "done", enh_events[-1]
        wav_render = enh_events[-1]["result"]["render"]
        assert wav_render["export_format"] == "wav"
        assert wav_render["settings"]["vocal_gain_db"] == 0.0
        assert wav_render["settings"]["metrics"]["vocal_style"] == "studio_pop"

        wav_stream = await client.get(wav_render["audio_url"])
        assert wav_stream.status_code == 200
        wav_data, wav_sr = sf.read(io.BytesIO(wav_stream.content), dtype="float32")
        assert wav_sr == 48000
        assert wav_data.shape[1] == 2
        assert np.max(np.abs(wav_data)) <= 10.0 ** (-1.0 / 20.0) + 1e-3

        detail = (await client.get(f"/api/projects/{project_id}")).json()
        assert detail["latest_render"]["id"] == wav_render["id"]
        assert {r["id"] for r in detail["renders"]} == {mp3_render["id"], wav_render["id"]}

        # 5. YouTube import with auto_enhance=true (mocked download), GPU lock checked
        seen_locks.clear()

        def _fake_dl(_url: str, dest_dir: Path) -> YouTubeDownloadResult:
            out = dest_dir / "yt_source.wav"
            out.write_bytes(vocal_bytes)
            return YouTubeDownloadResult(video_id="dQw4w9WgXcQ", title="YT Demo", audio_path=out)

        with (
            patch.object(runner, "submit", side_effect=_spy_submit),
            patch("backend.api.projects.download_youtube_audio", side_effect=_fake_dl),
            patch("backend.api.projects.run_stem_separation") as yt_sep_spy,
        ):
            yt_resp = await client.post(
                "/api/projects/youtube",
                json={
                    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "auto_enhance": True,
                    "vocal_style": "acoustic",
                    "input_type": "vocal_only",
                },
            )
            assert yt_resp.status_code == 201
            yt_events = await _collect_sse_events(client, yt_resp.json()["job"]["id"])
            assert yt_sep_spy.call_count == 0
        assert seen_locks == [True]
        assert yt_events[-1]["status"] == "done", yt_events[-1]
        yt_render = yt_events[-1]["result"]["render"]
        assert yt_render["mode"] == "enhance"
        assert yt_render["settings"]["metrics"]["vocal_style"] == "acoustic"
        assert yt_render["settings"]["metrics"]["correction_strength"] == 0.50
        assert yt_render["settings"]["metrics"]["reverb_amount"] == 0.12


@pytest.mark.asyncio
async def test_mixed_auto_enhance_reuses_cached_stems_and_isolates_failure(
    tmp_path: Path,
) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=True))
    await init_db()
    app = create_app()

    # Synthesize a stereo mixed recording (centered melody + panned chord bed).
    sr = 48000
    n = int(2.5 * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    lead = 0.28 * np.sin(2.0 * np.pi * (220.0 * (2.0 ** (-35.0 / 1200.0))) * t)
    chord_l = 0.16 * np.sin(2.0 * np.pi * 261.63 * t) + 0.10 * np.sin(2.0 * np.pi * 329.63 * t)
    chord_r = 0.16 * np.sin(2.0 * np.pi * 392.00 * t) + 0.10 * np.sin(2.0 * np.pi * 196.00 * t)
    stereo = np.stack([lead + chord_l, lead + chord_r], axis=-1).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    mixed_bytes = buf.getvalue()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. auto-detected mixed_with_music auto_enhance keeps monotonic progress
        #    and reuses project stems with 0 enhancer re-separations
        with patch("backend.services.recording_enhancer.separate_recording_stems") as enh_sep_spy:
            up_resp = await client.post(
                "/api/projects",
                data={
                    "name": "Mixed Song",
                    "auto_enhance": "true",
                    "vocal_style": "natural",
                    "input_type": "auto",
                },
                files={"file": ("mixed.wav", mixed_bytes, "audio/wav")},
            )
            assert up_resp.status_code == 201
            pid = up_resp.json()["project"]["id"]
            events = await _collect_sse_events(client, up_resp.json()["job"]["id"])
            assert events[-1]["status"] == "done", events[-1]
            progs = [float(e["progress"]) for e in events]
            assert all(progs[i] >= progs[i - 1] for i in range(1, len(progs))), progs
            render1 = events[-1]["result"]["render"]
            assert render1["settings"]["metrics"]["separation_backend"] == "project_cached_stems"
            assert enh_sep_spy.call_count == 0

            # Subsequent Studio Enhance render also reuses cached project stems (0 re-separations)
            re_resp = await client.post(
                f"/api/projects/{pid}/render/enhance",
                json={"input_type": "mixed_with_music", "vocal_style": "studio_pop"},
            )
            assert re_resp.status_code == 202
            re_events = await _collect_sse_events(client, re_resp.json()["id"])
            assert re_events[-1]["status"] == "done", re_events[-1]
            assert (
                re_events[-1]["result"]["render"]["settings"]["metrics"]["separation_backend"]
                == "project_cached_stems"
            )
            assert enh_sep_spy.call_count == 0

        # 2. Failure during auto_enhance after stems are ready keeps project status='ready'
        with patch(
            "backend.api.projects.execute_project_enhance_render",
            side_effect=RuntimeError("enhance boom"),
        ):
            fail_resp = await client.post(
                "/api/projects",
                data={
                    "name": "Fail After Stems",
                    "auto_enhance": "true",
                    "vocal_style": "natural",
                    "input_type": "vocal_only",
                },
                files={"file": ("fail.wav", mixed_bytes, "audio/wav")},
            )
            assert fail_resp.status_code == 201
            fail_pid = fail_resp.json()["project"]["id"]
            fail_events = await _collect_sse_events(client, fail_resp.json()["job"]["id"])
            assert fail_events[-1]["status"] == "error"
            assert "enhance boom" in (fail_events[-1]["error_message"] or "")
            proj_detail = (await client.get(f"/api/projects/{fail_pid}")).json()
            assert proj_detail["status"] == "ready"

        # 3. Enhance on a status='pending' project returns HTTP 409
        async with aiosqlite.connect(tmp_path / "data" / "vocalstudio.db") as db:
            dummy_src = tmp_path / "data" / "pending_src.wav"
            dummy_src.write_bytes(mixed_bytes)
            await db.execute(
                """
                INSERT INTO projects (
                    id, name, original_filename, source_hash, source_path,
                    duration_sec, sample_rate, total_samples, status, created_at
                ) VALUES ('p_pending', 'Pending', 'p.wav', 'hp', ?, 0.0, 44100, 0, 'pending', '2026-01-01T00:00:00Z')
                """,
                (str(dummy_src),),
            )
            await db.commit()
        assert (
            await client.post("/api/projects/p_pending/render/enhance", json={})
        ).status_code == 409

        # 4. Duplicate source_hash stem cache ignores newer .vocal_only_ingest row and reuses real stems
        from backend.api.projects import _copy_cached_stems_if_present
        from backend.audio import sha256_file

        dup_bytes = _synth_mono_wav_bytes(261.63, duration_sec=1.5, sr=48000)
        dup_file = tmp_path / "dup.wav"
        dup_file.write_bytes(dup_bytes)
        dup_hash = sha256_file(dup_file)

        # Older project: real separated stems (no .vocal_only_ingest marker)
        cover_resp = await client.post(
            "/api/projects",
            data={"name": "Dup Cover", "auto_enhance": "false"},
            files={"file": ("dup.wav", dup_bytes, "audio/wav")},
        )
        assert cover_resp.status_code == 201
        cover_events = await _collect_sse_events(client, cover_resp.json()["job"]["id"])
        assert cover_events[-1]["status"] == "done"

        # Newer project with identical hash: vocal_only auto_enhance (writes .vocal_only_ingest)
        vo_resp = await client.post(
            "/api/projects",
            data={
                "name": "Dup VocalOnly",
                "auto_enhance": "true",
                "vocal_style": "natural",
                "input_type": "vocal_only",
            },
            files={"file": ("dup.wav", dup_bytes, "audio/wav")},
        )
        assert vo_resp.status_code == 201
        vo_events = await _collect_sse_events(client, vo_resp.json()["job"]["id"])
        assert vo_events[-1]["status"] == "done"

        # Cache lookup for a 3rd project must skip newer vocal_only row and copy older real stems
        target_stems = tmp_path / "third_stems"
        target_stems.mkdir()
        await _copy_cached_stems_if_present(dup_hash, target_stems)
        assert (target_stems / "vocals_dry.wav").is_file()
        assert (target_stems / "instrumental.wav").is_file()
        assert not (target_stems / ".vocal_only_ingest").exists()

        # 5. auto_enhance=true + input_type="auto" on dry vocal melody resolves to vocal_only with 0 separations
        dry_melody_bytes = _synth_melody_wav_bytes(sr=48000)
        with patch("backend.api.projects.run_stem_separation") as auto_sep_spy:
            auto_vo_resp = await client.post(
                "/api/projects",
                data={
                    "name": "Auto Vocal Only",
                    "auto_enhance": "true",
                    "vocal_style": "natural",
                    "input_type": "auto",
                },
                files={"file": ("dry_melody.wav", dry_melody_bytes, "audio/wav")},
            )
            assert auto_vo_resp.status_code == 201
            auto_vo_pid = auto_vo_resp.json()["project"]["id"]
            auto_vo_events = await _collect_sse_events(client, auto_vo_resp.json()["job"]["id"])
            assert auto_sep_spy.call_count == 0
        assert auto_vo_events[-1]["status"] == "done", auto_vo_events[-1]
        assert auto_vo_events[-1]["result"]["render"]["settings"]["metrics"]["resolved_mode"] == "vocal_only"

        # 6. Enhance render returns HTTP 404 when source_path is missing on disk
        (tmp_path / "data" / "projects" / auto_vo_pid / "source.wav").unlink(missing_ok=True)
        assert (
            await client.post(f"/api/projects/{auto_vo_pid}/render/enhance", json={})
        ).status_code == 404
