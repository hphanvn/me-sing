"""Strong-assertion tests for active job listing, cooperative thread cancellation, atomic SQL guards, cleanup hooks, and orphan recovery."""

from __future__ import annotations

import asyncio
import io
import json
import threading
from pathlib import Path
from unittest.mock import patch

import aiosqlite
import numpy as np
import pytest
import soundfile as sf
from httpx import ASGITransport, AsyncClient

from backend.config import Settings, reset_settings
from backend.db import execute_write, fetch_one, init_db
from backend.main import create_app
from backend.workers import JobCancelledError, JobReporter, get_job_runner, reset_job_runner


def _synth_wav_bytes(duration_sec: float = 1.5, sr: int = 44100) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.3 * np.sin(2.0 * np.pi * 261.63 * t)
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


async def _setup_app(tmp_path: Path):
    data_dir = tmp_path / "data"
    reset_settings(Settings(data_dir=data_dir, mock_ai=True))
    reset_job_runner()
    await init_db()
    app = create_app()
    transport = ASGITransport(app=app)
    client = AsyncClient(transport=transport, base_url="http://test")
    return client, data_dir


async def _instant_ok() -> dict[str, bool]:
    return {"ok": True}


async def _instant_err() -> dict[str, bool]:
    raise RuntimeError("boom")


async def _seed_project_row(project_id: str) -> None:
    await execute_write(
        """
        INSERT OR IGNORE INTO projects (
            id, name, original_filename, source_hash, source_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, 'seed.wav', 'seedhash', '/tmp/seed.wav', 1.0, 44100, 44100, 'ready', '2026-01-01T00:00:00Z')
        """,
        (project_id, project_id),
    )


@pytest.mark.asyncio
async def test_legacy_jobs_migration_and_list_filtering(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(data_dir / "vocalstudio.db") as db:
        await db.execute(
            """
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL,
                job_type TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0.0,
                message TEXT NOT NULL DEFAULT '',
                result_json TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            INSERT INTO jobs (id, project_id, job_type, status, stage, progress, message, created_at, updated_at)
            VALUES ('oldjob1', 'projA', 'separate', 'done', 'done', 1.0, 'Complete',
                    '2026-01-01T00:00:00Z', '2026-01-01T00:00:01Z')
            """
        )
        await db.commit()

    reset_settings(Settings(data_dir=data_dir, mock_ai=True))
    reset_job_runner()
    await init_db()

    runner = get_job_runner()
    gate = asyncio.Event()

    async def _blocked(reporter: JobReporter):
        await reporter.update("separating", 0.3, "Working")
        await gate.wait()
        return {"ok": True}

    await _seed_project_row("projB")
    j_active_a = await runner.submit(
        "projA", "separate", _blocked, title="Song A", auto_enhance=True, require_gpu_lock=False
    )
    j_active_b = await runner.submit(
        "projB", "render_solo", _blocked, title="Song B", auto_enhance=False, require_gpu_lock=False
    )
    await asyncio.sleep(0.05)

    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        active_all = await client.get("/api/jobs?active_only=true")
        assert active_all.status_code == 200
        active_ids = {j["id"] for j in active_all.json()}
        assert active_ids == {j_active_a.id, j_active_b.id}

        active_proj_a = await client.get("/api/jobs?active_only=true&project_id=projA")
        assert active_proj_a.status_code == 200
        assert [j["id"] for j in active_proj_a.json()] == [j_active_a.id]
        assert active_proj_a.json()[0]["title"] == "Song A"
        assert active_proj_a.json()[0]["auto_enhance"] is True

        all_proj_a = await client.get("/api/jobs?active_only=false&project_id=projA&limit=10")
        assert all_proj_a.status_code == 200
        assert {j["id"] for j in all_proj_a.json()} == {j_active_a.id, "oldjob1"}

        limited = await client.get("/api/jobs?active_only=false&limit=1")
        assert limited.status_code == 200
        assert len(limited.json()) == 1

    gate.set()
    await runner.wait_all()


@pytest.mark.asyncio
async def test_cancel_running_queued_sse_and_atomic_terminal_guards(tmp_path: Path) -> None:
    client, _ = await _setup_app(tmp_path)
    async with client:
        runner = get_job_runner()
        started = asyncio.Event()
        release = asyncio.Event()
        queued_executed = False

        async def _slow_job(reporter: JobReporter):
            await reporter.update("separating", 0.42, "Separating")
            started.set()
            while not reporter.is_cancelled and not release.is_set():
                await asyncio.sleep(0.02)
            reporter.check_cancelled()
            return {"ok": True}

        async def _should_never_run(_reporter: JobReporter):
            nonlocal queued_executed
            queued_executed = True
            return {"ok": True}

        running_job = await runner.submit(
            "p1", "separate", _slow_job, title="Slow Track", require_gpu_lock=True
        )
        await started.wait()

        await _seed_project_row("p2")
        queued_job = await runner.submit(
            "p2", "render_solo", _should_never_run, title="Queued Track", require_gpu_lock=True
        )
        await asyncio.sleep(0.02)
        q_before = await runner.get_job(queued_job.id)
        assert q_before is not None and q_before.status == "queued"

        sse_events: list[dict] = []

        async def _read_sse():
            async with client.stream("GET", f"/api/jobs/{running_job.id}/events") as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        sse_events.append(json.loads(line[len("data: ") :]))

        sse_task = asyncio.create_task(_read_sse())
        await asyncio.sleep(0.05)

        resp_q = await client.post(f"/api/jobs/{queued_job.id}/cancel")
        assert resp_q.status_code == 200
        assert resp_q.json()["status"] == "cancelled"
        assert resp_q.json()["stage"] == "cancelled"

        resp_r = await client.post(f"/api/jobs/{running_job.id}/cancel")
        assert resp_r.status_code == 200
        assert resp_r.json()["status"] == "cancelled"

        # Idempotent re-cancel returns 200 with cancelled status.
        resp_r2 = await client.post(f"/api/jobs/{running_job.id}/cancel")
        assert resp_r2.status_code == 200
        assert resp_r2.json()["status"] == "cancelled"

        await asyncio.wait_for(sse_task, timeout=3.0)
        assert sse_events[-1]["status"] == "cancelled"
        assert sse_events[-1]["stage"] == "cancelled"
        # No duplicate cancelled frame should be emitted after unwinding.
        assert sum(1 for evt in sse_events if evt["status"] == "cancelled") == 1

        # Atomic SQL guard blocks unwinding threads from overwriting cancelled status.
        assert (
            await runner.update_job(
                running_job.id, status="running", stage="mixing", progress=0.8, message="late"
            )
            is False
        )
        assert (
            await runner.update_job(
                running_job.id,
                status="done",
                stage="done",
                progress=1.0,
                message="Complete",
                result={"x": 1},
            )
            is False
        )
        # update_job_title after cancel must not mutate title.
        await runner.update_job_title(running_job.id, "Mutated Title")
        after = await runner.get_job(running_job.id)
        assert after is not None
        assert after.status == "cancelled"
        assert after.stage == "cancelled"
        assert after.title == "Slow Track"
        assert after.result is None

        # Unknown job -> 404.
        assert (await client.post("/api/jobs/does-not-exist/cancel")).status_code == 404

        # Finished jobs (done or error) -> 409 and cannot be overwritten by 'cancelled'.
        await _seed_project_row("p3")
        await _seed_project_row("p4")
        done_job = await runner.submit("p3", "remix", lambda _r: _instant_ok(), require_gpu_lock=False)
        err_job = await runner.submit("p4", "remix", lambda _r: _instant_err(), require_gpu_lock=False)
        await runner.wait_all()
        assert (await client.post(f"/api/jobs/{done_job.id}/cancel")).status_code == 409
        assert (await client.post(f"/api/jobs/{err_job.id}/cancel")).status_code == 409
        assert (
            await runner.update_job(
                done_job.id,
                status="cancelled",
                stage="cancelled",
                progress=0.5,
                message="late cancel",
            )
            is False
        )
        done_after = await runner.get_job(done_job.id)
        err_after = await runner.get_job(err_job.id)
        assert done_after is not None and done_after.status == "done" and done_after.result == {"ok": True}
        assert err_after is not None and err_after.status == "error"

        release.set()
        await runner.wait_all()
        assert queued_executed is False


@pytest.mark.asyncio
async def test_cooperative_to_thread_cancel_holds_gpu_lock_until_thread_exits(tmp_path: Path) -> None:
    client, _ = await _setup_app(tmp_path)
    async with client:
        runner = get_job_runner()
        thread_entered = threading.Event()
        thread_release = threading.Event()
        second_started = asyncio.Event()

        def _blocking_worker() -> str:
            thread_entered.set()
            thread_release.wait(timeout=5.0)
            return "finished"

        async def _job1(reporter: JobReporter):
            await reporter.update("separating", 0.35, "Running thread")
            await asyncio.to_thread(_blocking_worker)
            reporter.check_cancelled()
            return {"ok": True}

        async def _job2(reporter: JobReporter):
            second_started.set()
            await reporter.update("mixing", 0.5, "Second job")
            return {"second": True}

        j1 = await runner.submit("p1", "separate", _job1, title="Thread 1", require_gpu_lock=True)
        await asyncio.to_thread(thread_entered.wait, 3.0)
        await _seed_project_row("p2")
        j2 = await runner.submit("p2", "remix", _job2, title="Job 2", require_gpu_lock=True)

        cancel_resp = await client.post(f"/api/jobs/{j1.id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        # _gpu_lock MUST remain held while job1's OS thread is still alive.
        await asyncio.sleep(0.15)
        assert not second_started.is_set()

        # Once job1's OS thread finishes and unwinds, job2 runs cleanly.
        thread_release.set()
        await asyncio.wait_for(second_started.wait(), timeout=3.0)
        await runner.wait_all()

        j1_after = await runner.get_job(j1.id)
        j2_after = await runner.get_job(j2.id)
        assert j1_after is not None and j1_after.status == "cancelled"
        assert j2_after is not None and j2_after.status == "done" and j2_after.result == {"second": True}


@pytest.mark.asyncio
async def test_queued_enhance_file_cancel_deletes_staged_file(tmp_path: Path) -> None:
    client, data_dir = await _setup_app(tmp_path)
    async with client:
        runner = get_job_runner()
        lock_held = asyncio.Event()
        release_lock = asyncio.Event()

        async def _hold_gpu(reporter: JobReporter):
            await reporter.update("separating", 0.2, "Holding lock")
            lock_held.set()
            await release_lock.wait()
            return {"ok": True}

        await runner.submit("lockp", "separate", _hold_gpu, require_gpu_lock=True)
        await lock_held.wait()

        resp = await client.post(
            "/api/jobs/enhance-file",
            files={"file": ("memo.wav", _synth_wav_bytes(0.8, 48000), "audio/wav")},
            data={"input_type": "vocal_only"},
        )
        assert resp.status_code == 202
        queued_id = resp.json()["job_id"]
        staging_dir = data_dir / "karaoke_jobs" / "_staging"
        assert len(list(staging_dir.iterdir())) == 1

        cancel_resp = await client.post(f"/api/jobs/{queued_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"
        await asyncio.sleep(0.1)
        assert list(staging_dir.iterdir()) == []

        release_lock.set()
        await runner.wait_all()


@pytest.mark.asyncio
async def test_quick_enhance_stays_processing_until_done_and_exposes_active_job(tmp_path: Path) -> None:
    client, _ = await _setup_app(tmp_path)
    enhance_entered = asyncio.Event()
    enhance_release = asyncio.Event()

    async def _gated_enhance(
        _proj_row,
        _enhance_req,
        reporter: JobReporter,
        progress_offset: float = 0.0,
        progress_scale: float = 1.0,
    ):
        await reporter.update("studio_mix", progress_offset + 0.5 * progress_scale, "Mixing vocals")
        enhance_entered.set()
        await enhance_release.wait()
        return {"render": {"id": "rnd1", "label": "Enhance", "mode": "enhance"}}

    with patch("backend.api.projects.execute_project_enhance_render", side_effect=_gated_enhance):
        async with client:
            resp = await client.post(
                "/api/projects",
                files={"file": ("demo.wav", _synth_wav_bytes(), "audio/wav")},
                data={"auto_enhance": "true", "vocal_style": "natural", "input_type": "auto"},
            )
            assert resp.status_code == 201
            payload = resp.json()
            pid = payload["project"]["id"]
            jid = payload["job"]["id"]
            assert payload["project"]["status"] in ("pending", "processing")
            assert payload["project"]["active_job"]["id"] == jid
            assert payload["job"]["auto_enhance"] is True

            await asyncio.wait_for(enhance_entered.wait(), timeout=10.0)

            listed = await client.get("/api/projects")
            assert listed.status_code == 200
            proj_item = next(p for p in listed.json() if p["id"] == pid)
            assert proj_item["status"] == "processing"
            assert proj_item["active_job"] is not None
            assert proj_item["active_job"]["id"] == jid
            assert proj_item["active_job"]["progress"] >= 0.70

            detail = await client.get(f"/api/projects/{pid}")
            assert detail.status_code == 200
            assert detail.json()["status"] == "processing"
            assert detail.json()["active_job"]["id"] == jid

            enhance_release.set()
            await get_job_runner().wait_all()

            detail_done = await client.get(f"/api/projects/{pid}")
            assert detail_done.status_code == 200
            assert detail_done.json()["status"] == "ready"
            assert detail_done.json()["active_job"] is None


@pytest.mark.asyncio
async def test_post_stems_cancel_keeps_ready_and_delete_handles_race_and_removes_dir(tmp_path: Path) -> None:
    client, data_dir = await _setup_app(tmp_path)
    enhance_entered = asyncio.Event()

    async def _cancellable_enhance(
        _proj_row,
        _enhance_req,
        reporter: JobReporter,
        progress_offset: float = 0.0,
        progress_scale: float = 1.0,
    ):
        await reporter.update("pitch_correction", progress_offset + 0.35 * progress_scale, "Tuning")
        enhance_entered.set()
        while not reporter.is_cancelled:
            await asyncio.sleep(0.02)
        raise JobCancelledError("Cancelled by user")

    with patch("backend.api.projects.execute_project_enhance_render", side_effect=_cancellable_enhance):
        async with client:
            resp = await client.post(
                "/api/projects",
                files={"file": ("keep_stems.wav", _synth_wav_bytes(), "audio/wav")},
                data={"auto_enhance": "true"},
            )
            assert resp.status_code == 201
            pid = resp.json()["project"]["id"]
            jid = resp.json()["job"]["id"]

            await asyncio.wait_for(enhance_entered.wait(), timeout=10.0)
            cancel_resp = await client.post(f"/api/jobs/{jid}/cancel")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["status"] == "cancelled"
            await get_job_runner().wait_all()

            detail = await client.get(f"/api/projects/{pid}")
            assert detail.status_code == 200
            assert detail.json()["status"] == "ready"
            assert detail.json()["active_job"] is None

            # Verify DELETE cancels active jobs, ignores mid-loop ValueError, waits for thread, and removes dir.
            runner = get_job_runner()
            thread_started = threading.Event()
            release_thread = threading.Event()

            def _slow_write():
                thread_started.set()
                release_thread.wait(timeout=2.0)

            async def _hang(reporter: JobReporter):
                await asyncio.to_thread(_slow_write)
                reporter.check_cancelled()
                return {}

            extra_job = await runner.submit(
                pid, "render_solo", _hang, title="Hang", require_gpu_lock=False
            )
            await asyncio.to_thread(thread_started.wait, 2.0)

            # Simulate another job finishing mid-cancel_project_jobs.
            orig_list = runner.list_jobs

            async def _list_with_race(**kwargs):
                res = await orig_list(**kwargs)
                if kwargs.get("project_id") == pid and res:
                    fake_done = res[0].model_copy(update={"id": "already_done_mid_loop"})
                    return [fake_done, *res]
                return res

            orig_cancel = runner.cancel_job

            async def _cancel_with_race(job_id: str):
                if job_id == "already_done_mid_loop":
                    raise ValueError("Job already finished with status 'done'.")
                return await orig_cancel(job_id)

            timer = threading.Timer(0.15, release_thread.set)
            timer.start()
            try:
                with (
                    patch.object(runner, "list_jobs", side_effect=_list_with_race),
                    patch.object(runner, "cancel_job", side_effect=_cancel_with_race),
                ):
                    del_resp = await client.delete(f"/api/projects/{pid}")
            finally:
                timer.cancel()
                release_thread.set()
            assert del_resp.status_code == 204
            job_row = await runner.get_job(extra_job.id)
            assert job_row is not None and job_row.status == "cancelled"
            assert (await client.get(f"/api/projects/{pid}")).status_code == 404
            assert not (data_dir / "projects" / pid).exists()


@pytest.mark.asyncio
async def test_cancel_queued_or_taskless_ingest_job_reconciles_project_status(tmp_path: Path) -> None:
    client, data_dir = await _setup_app(tmp_path)
    now = "2026-01-01T00:00:00Z"
    dry_path = data_dir / "projects" / "p_stems" / "vocals_dry.wav"
    inst_path = data_dir / "projects" / "p_stems" / "instrumental.wav"
    dry_path.parent.mkdir(parents=True, exist_ok=True)
    dry_path.write_bytes(b"RIFFmock")
    inst_path.write_bytes(b"RIFFmock")

    await execute_write(
        """
        INSERT INTO projects (
            id, name, original_filename, source_hash, source_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("p_no_stems", "Pending Song", "a.wav", "h1", "/tmp/a.wav", 0.0, 44100, 0, "processing", now),
    )
    await execute_write(
        """
        INSERT INTO projects (
            id, name, original_filename, source_hash, source_path, vocals_dry_path, instrumental_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("p_stems", "Ready Stems", "b.wav", "h2", str(dry_path), str(dry_path), str(inst_path), 10.0, 44100, 441000, "processing", now),
    )
    await execute_write(
        """
        INSERT INTO jobs (id, project_id, job_type, status, stage, progress, message, created_at, updated_at)
        VALUES ('j_no_stems', 'p_no_stems', 'separate', 'running', 'separating', 0.42, 'Working', ?, ?)
        """,
        (now, now),
    )
    await execute_write(
        """
        INSERT INTO jobs (id, project_id, job_type, status, stage, progress, message, created_at, updated_at)
        VALUES ('j_stems', 'p_stems', 'separate', 'running', 'studio_mix', 0.72, 'Working', ?, ?)
        """,
        (now, now),
    )

    async with client:
        assert (await client.post("/api/jobs/j_no_stems/cancel")).status_code == 200
        assert (await client.post("/api/jobs/j_stems/cancel")).status_code == 200
        assert (await client.get("/api/projects/p_no_stems")).json()["status"] == "cancelled"
        assert (await client.get("/api/projects/p_stems")).json()["status"] == "ready"


@pytest.mark.asyncio
async def test_reconcile_orphaned_jobs_recovers_stems_and_errors_missing(tmp_path: Path) -> None:
    _, data_dir = await _setup_app(tmp_path)
    dry_path = data_dir / "projects" / "p_with_stems" / "vocals_dry.wav"
    inst_path = data_dir / "projects" / "p_with_stems" / "instrumental.wav"
    dry_path.parent.mkdir(parents=True, exist_ok=True)
    dry_path.write_bytes(b"RIFFmock")
    inst_path.write_bytes(b"RIFFmock")

    now = "2026-01-01T00:00:00Z"
    await execute_write(
        """
        INSERT INTO projects (
            id, name, original_filename, source_hash, source_path, vocals_dry_path, instrumental_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("p_with_stems", "With Stems", "a.wav", "hash1", str(dry_path), str(dry_path), str(inst_path), 10.0, 44100, 441000, "processing", now),
    )
    await execute_write(
        """
        INSERT INTO projects (
            id, name, original_filename, source_hash, source_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("p_no_stems", "No Stems", "b.wav", "hash2", "/tmp/missing.wav", 0.0, 44100, 0, "pending", now),
    )
    await execute_write(
        """
        INSERT INTO jobs (
            id, project_id, job_type, status, stage, progress, message, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("orphan1", "p_with_stems", "separate", "running", "separating", 0.5, "Working", now, now),
    )
    await execute_write(
        """
        INSERT INTO jobs (
            id, project_id, job_type, status, stage, progress, message, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("orphan2", "p_no_stems", "separate", "queued", "queued", 0.0, "Queued", now, now),
    )

    reconciled = await get_job_runner().reconcile_orphaned_jobs()
    assert reconciled == 4

    j1 = await fetch_one("SELECT status, stage, error_message FROM jobs WHERE id = 'orphan1'")
    j2 = await fetch_one("SELECT status, stage, error_message FROM jobs WHERE id = 'orphan2'")
    p1 = await fetch_one("SELECT status, error_message FROM projects WHERE id = 'p_with_stems'")
    p2 = await fetch_one("SELECT status, error_message FROM projects WHERE id = 'p_no_stems'")
    assert j1 is not None and j1["status"] == "error" and "restart" in (j1["error_message"] or "").lower()
    assert j2 is not None and j2["status"] == "error"
    assert p1 is not None and p1["status"] == "ready" and p1["error_message"] is None
    assert p2 is not None and p2["status"] == "error" and "restart" in (p2["error_message"] or "").lower()


@pytest.mark.asyncio
async def test_ingest_unwinding_exception_after_cancel_keeps_cancelled_status(tmp_path: Path) -> None:
    client, _ = await _setup_app(tmp_path)
    sep_started = threading.Event()
    sep_release = threading.Event()

    async def _failing_sep_after_cancel(**_kwargs):
        def _run():
            sep_started.set()
            sep_release.wait(timeout=3.0)
            raise RuntimeError("mid-cancel thread crash")

        await asyncio.to_thread(_run)

    with patch("backend.api.projects.run_stem_separation", side_effect=_failing_sep_after_cancel):
        async with client:
            resp = await client.post(
                "/api/projects",
                files={"file": ("unwind.wav", _synth_wav_bytes(), "audio/wav")},
                data={"auto_enhance": "false"},
            )
            assert resp.status_code == 201
            pid = resp.json()["project"]["id"]
            jid = resp.json()["job"]["id"]
            await asyncio.to_thread(sep_started.wait, 3.0)

            cancel_resp = await client.post(f"/api/jobs/{jid}/cancel")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["status"] == "cancelled"

            sep_release.set()
            await get_job_runner().wait_all()

            detail = await client.get(f"/api/projects/{pid}")
            assert detail.status_code == 200
            assert detail.json()["status"] == "cancelled"
            job_row = await get_job_runner().get_job(jid)
            assert job_row is not None and job_row.status == "cancelled"


@pytest.mark.asyncio
async def test_cancel_running_enhance_file_cleans_job_dir(tmp_path: Path) -> None:
    client, data_dir = await _setup_app(tmp_path)
    pipe_entered = threading.Event()
    pipe_release = threading.Event()

    def _blocking_pipeline(*_args, output_dir: Path, progress_cb, **_kwargs):
        (output_dir / "partial.wav").write_bytes(b"partial")
        pipe_entered.set()
        pipe_release.wait(timeout=3.0)
        progress_cb("studio_mix", 0.5, "Checking cancel")
        raise AssertionError("Should have raised JobCancelledError")

    with patch("backend.api.karaoke.run_single_file_enhancement_pipeline", side_effect=_blocking_pipeline):
        async with client:
            resp = await client.post(
                "/api/jobs/enhance-file",
                files={"file": ("running_memo.wav", _synth_wav_bytes(0.8, 48000), "audio/wav")},
                data={"input_type": "vocal_only"},
            )
            assert resp.status_code == 202
            jid = resp.json()["job_id"]
            job_dir = data_dir / "karaoke_jobs" / jid
            await asyncio.to_thread(pipe_entered.wait, 3.0)
            assert job_dir.is_dir()

            cancel_resp = await client.post(f"/api/jobs/{jid}/cancel")
            assert cancel_resp.status_code == 200
            pipe_release.set()
            await get_job_runner().wait_all()

            assert not job_dir.exists()
            job_row = await get_job_runner().get_job(jid)
            assert job_row is not None and job_row.status == "cancelled"


@pytest.mark.asyncio
async def test_cancel_studio_solo_render_unlinks_output_and_skips_render_row(tmp_path: Path) -> None:
    client, data_dir = await _setup_app(tmp_path)
    mix_entered = threading.Event()
    mix_release = threading.Event()
    captured_outputs: list[Path] = []

    def _blocking_mix(*_args, output_path: Path, **_kwargs):
        captured_outputs.append(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"ID3partial")
        mix_entered.set()
        mix_release.wait(timeout=3.0)

    async with client:
        # Upload project and let mock separation finish.
        up = await client.post(
            "/api/projects",
            files={"file": ("solo_src.wav", _synth_wav_bytes(), "audio/wav")},
            data={"auto_enhance": "false"},
        )
        assert up.status_code == 201
        pid = up.json()["project"]["id"]
        await get_job_runner().wait_all()

        voice_resp = await client.post(
            "/api/voices",
            data={"name": "Test Voice", "vocal_type": "male_low", "baseline_f0_hz": "120.0"},
        )
        assert voice_resp.status_code == 201
        vid = voice_resp.json()["id"]

        with patch("backend.api.studio.mix_and_export", side_effect=_blocking_mix):
            r_resp = await client.post(
                f"/api/projects/{pid}/render/solo",
                json={"voice_id": vid, "pitch_shift": 0},
            )
            assert r_resp.status_code == 202
            jid = r_resp.json()["id"]
            await asyncio.to_thread(mix_entered.wait, 3.0)
            assert len(captured_outputs) == 1
            assert captured_outputs[0].exists()

            cancel_resp = await client.post(f"/api/jobs/{jid}/cancel")
            assert cancel_resp.status_code == 200
            mix_release.set()
            await get_job_runner().wait_all()

        assert not captured_outputs[0].exists()
        detail = await client.get(f"/api/projects/{pid}")
        assert detail.status_code == 200
        assert detail.json()["renders"] == []
        job_row = await get_job_runner().get_job(jid)
        assert job_row is not None and job_row.status == "cancelled"
        assert (data_dir / "projects" / pid).is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_stems,expected_status", [(False, "cancelled"), (True, "ready")])
async def test_cancel_emits_sse_only_after_project_reconciled(
    tmp_path: Path, with_stems: bool, expected_status: str
) -> None:
    client, data_dir = await _setup_app(tmp_path)
    async with client:
        pid = f"sse-race-{expected_status}"
        jid = f"sse-job-{expected_status}"
        now = "2026-12-27T00:00:00+00:00"
        dry_path: str | None = None
        inst_path: str | None = None
        if with_stems:
            pdir = data_dir / "projects" / pid
            pdir.mkdir(parents=True, exist_ok=True)
            dry_file = pdir / "vocals_dry.wav"
            inst_file = pdir / "instrumental.wav"
            dry_file.write_bytes(_synth_wav_bytes(0.2))
            inst_file.write_bytes(_synth_wav_bytes(0.2))
            dry_path = str(dry_file)
            inst_path = str(inst_file)

        await execute_write(
            """
            INSERT INTO projects (
                id, name, original_filename, source_hash, source_path,
                status, vocals_dry_path, instrumental_path, created_at
            ) VALUES (?, ?, ?, ?, ?, 'processing', ?, ?, ?)
            """,
            (pid, "SSE Race Song", "race.wav", f"hash-{expected_status}", str(dry_path or data_dir / "missing.wav"), dry_path, inst_path, now),
        )
        await execute_write(
            """
            INSERT INTO jobs (
                id, project_id, job_type, status, stage, progress, message, title, auto_enhance, created_at, updated_at
            ) VALUES (?, ?, 'separate', 'running', 'separating', 0.42, 'Separating', 'SSE Race Song', 1, ?, ?)
            """,
            (jid, pid, now, now),
        )

        observed_project_status: str | None = None
        saw_running = asyncio.Event()
        runner = get_job_runner()

        async def _consume() -> None:
            nonlocal observed_project_status
            async for evt in runner.subscribe(jid):
                if evt["status"] == "running":
                    saw_running.set()
                if evt["status"] == "cancelled":
                    detail = await client.get(f"/api/projects/{pid}")
                    assert detail.status_code == 200
                    observed_project_status = detail.json()["status"]
                    return

        sub_task = asyncio.create_task(_consume())
        await asyncio.wait_for(saw_running.wait(), timeout=2.0)

        cancel_resp = await client.post(f"/api/jobs/{jid}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        await asyncio.wait_for(sub_task, timeout=2.0)
        assert observed_project_status == expected_status


@pytest.mark.asyncio
async def test_job_reporter_update_raises_when_cancel_wins_sql_guard(tmp_path: Path) -> None:
    await _setup_app(tmp_path)
    runner = get_job_runner()
    jid = "rep-sql-race"
    now = "2026-12-27T00:00:00+00:00"
    await execute_write(
        """
        INSERT INTO jobs (
            id, project_id, job_type, status, stage, progress, message, title, auto_enhance, created_at, updated_at
        ) VALUES (?, ?, 'separate', 'running', 'separating', 0.42, 'Separating', 'Race', 0, ?, ?)
        """,
        (jid, "p-race", now, now),
    )
    reporter = JobReporter(runner, jid)
    # Simulate another request winning the atomic SQL guard right before reporter.update writes.
    await execute_write(
        "UPDATE jobs SET status = 'cancelled', stage = 'cancelled' WHERE id = ?",
        (jid,),
    )
    with pytest.raises(JobCancelledError):
        await reporter.update("analyzing", 0.80, "Should abort")
    assert reporter.is_cancelled is True
    job_row = await runner.get_job(jid)
    assert job_row is not None
    assert job_row.status == "cancelled"
    assert job_row.progress == pytest.approx(0.42)


@pytest.mark.asyncio
async def test_cancel_rollback_cleans_render_when_cancel_wins_before_done(tmp_path: Path) -> None:
    client, _data_dir = await _setup_app(tmp_path)
    captured_outputs: list[Path] = []

    def _fast_mix(*_args, output_path: Path, **_kwargs):
        captured_outputs.append(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"ID3committed")

    async with client:
        up = await client.post(
            "/api/projects",
            files={"file": ("predone.wav", _synth_wav_bytes(), "audio/wav")},
            data={"auto_enhance": "false"},
        )
        assert up.status_code == 201
        pid = up.json()["project"]["id"]
        runner = get_job_runner()
        await runner.wait_all()

        voice_resp = await client.post(
            "/api/voices",
            data={"name": "Rollback Voice", "vocal_type": "male_low", "baseline_f0_hz": "120.0"},
        )
        assert voice_resp.status_code == 201
        vid = voice_resp.json()["id"]

        orig_update_job = runner.update_job
        injected = False

        async def _intercept_done(job_id: str, **kwargs):
            nonlocal injected
            if not injected and kwargs.get("status") == "done":
                injected = True
                # Simulate cancel arriving after INSERT INTO renders succeeded, before status='done'.
                await runner.cancel_job(job_id)
            return await orig_update_job(job_id, **kwargs)

        with (
            patch("backend.api.studio.mix_and_export", side_effect=_fast_mix),
            patch.object(runner, "update_job", side_effect=_intercept_done),
        ):
            r_resp = await client.post(
                f"/api/projects/{pid}/render/solo",
                json={"voice_id": vid, "pitch_shift": 0},
            )
            assert r_resp.status_code == 202
            jid = r_resp.json()["id"]
            await runner.wait_all()

        assert injected is True
        assert len(captured_outputs) == 1
        assert not captured_outputs[0].exists()
        detail = await client.get(f"/api/projects/{pid}")
        assert detail.status_code == 200
        assert detail.json()["renders"] == []
        job_row = await runner.get_job(jid)
        assert job_row is not None and job_row.status == "cancelled"


@pytest.mark.asyncio
async def test_ingest_cancel_during_segment_write_does_not_flip_project_to_ready(
    tmp_path: Path,
) -> None:
    from backend.db import replace_project_segments as real_replace_segments

    client, _data_dir = await _setup_app(tmp_path)
    runner = get_job_runner()
    cancelled_once = False

    async def _cancel_during_segments(project_id: str, segments: list[dict]):
        nonlocal cancelled_once
        await real_replace_segments(project_id, segments)
        if not cancelled_once:
            cancelled_once = True
            await runner.cancel_project_jobs(project_id)

    with patch("backend.api.projects.replace_project_segments", side_effect=_cancel_during_segments):
        async with client:
            up = await client.post(
                "/api/projects",
                files={"file": ("seg_race.wav", _synth_wav_bytes(), "audio/wav")},
                data={"auto_enhance": "false"},
            )
            assert up.status_code == 201
            pid = up.json()["project"]["id"]
            jid = up.json()["job"]["id"]
            await runner.wait_all()

            assert cancelled_once is True
            detail = await client.get(f"/api/projects/{pid}")
            assert detail.status_code == 200
            assert detail.json()["status"] == "cancelled"
            job_row = await runner.get_job(jid)
            assert job_row is not None and job_row.status == "cancelled"


@pytest.mark.asyncio
async def test_delete_project_cancels_raced_job_and_deferred_rmtree_cleans_dir(
    tmp_path: Path,
) -> None:
    import backend.api.projects as projects_mod

    client, data_dir = await _setup_app(tmp_path)
    mix_entered = threading.Event()
    mix_release = threading.Event()

    def _slow_mix(*_args, output_path: Path, **_kwargs):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"ID3slow")
        mix_entered.set()
        mix_release.wait(timeout=3.0)

    async with client:
        up = await client.post(
            "/api/projects",
            files={"file": ("del_race.wav", _synth_wav_bytes(), "audio/wav")},
            data={"auto_enhance": "false"},
        )
        assert up.status_code == 201
        pid = up.json()["project"]["id"]
        runner = get_job_runner()
        await runner.wait_all()

        voice_resp = await client.post(
            "/api/voices",
            data={"name": "Race Voice", "vocal_type": "male_low", "baseline_f0_hz": "120.0"},
        )
        assert voice_resp.status_code == 201
        vid = voice_resp.json()["id"]

        project_dir = data_dir / "projects" / pid
        assert project_dir.is_dir()

        orig_wait = runner.wait_for_project_tasks
        orig_execute_write = projects_mod.execute_write
        raced_job_id: str | None = None

        async def _short_wait(project_id: str, timeout: float = 2.0):
            return await orig_wait(project_id, timeout=0.05)

        async def _inject_raced_job(query: str, params=()):
            nonlocal raced_job_id
            if raced_job_id is None and query.startswith("DELETE FROM projects"):
                # Submit a brand-new job right after the initial cancel_project_jobs, before DELETE.
                raced = await runner.submit(
                    project_id=pid,
                    job_type="remix",
                    coro_factory=lambda rep: asyncio.sleep(0.05),
                    initial_message="Raced job",
                    require_gpu_lock=False,
                    title="Raced",
                )
                raced_job_id = raced.id
            return await orig_execute_write(query, params)

        try:
            with (
                patch("backend.api.studio.mix_and_export", side_effect=_slow_mix),
                patch.object(runner, "wait_for_project_tasks", side_effect=_short_wait),
                patch.object(projects_mod, "execute_write", side_effect=_inject_raced_job),
            ):
                r_resp = await client.post(
                    f"/api/projects/{pid}/render/solo",
                    json={"voice_id": vid, "pitch_shift": 0},
                )
                assert r_resp.status_code == 202
                first_jid = r_resp.json()["id"]
                await asyncio.to_thread(mix_entered.wait, 3.0)

                del_resp = await client.delete(f"/api/projects/{pid}")
                assert del_resp.status_code == 204
                assert len(projects_mod._CLEANUP_TASKS) == 1
                assert project_dir.exists()

                mix_release.set()
                await asyncio.gather(*list(projects_mod._CLEANUP_TASKS))
                await runner.wait_all()
        finally:
            mix_release.set()

        assert raced_job_id is not None
        first_row = await runner.get_job(first_jid)
        raced_row = await runner.get_job(raced_job_id)
        assert first_row is not None and first_row.status == "cancelled"
        assert raced_row is not None and raced_row.status == "cancelled"
        assert not project_dir.exists()
        assert len(projects_mod._CLEANUP_TASKS) == 0


@pytest.mark.asyncio
async def test_delete_project_cancels_in_flight_and_post_delete_submit(tmp_path: Path) -> None:
    import backend.workers.job_runner as jr_mod

    _client, data_dir = await _setup_app(tmp_path)
    runner = get_job_runner()
    pid = "inflight-del-proj"
    now = "2026-12-27T00:00:00+00:00"
    await execute_write(
        """
        INSERT INTO projects (
            id, name, original_filename, source_hash, source_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, ?, ?, ?, 1.0, 44100, 44100, 'ready', ?)
        """,
        (pid, "Inflight", "in.wav", "h-in", str(data_dir / "missing.wav"), now),
    )

    # (a) In-flight submit paused before INSERT INTO jobs commits must still be cancelled.
    insert_entered = asyncio.Event()
    insert_release = asyncio.Event()
    coro_called = False
    orig_exec_write = jr_mod.execute_write

    async def _slow_insert(query: str, params=()):
        if "INSERT INTO jobs" in query:
            insert_entered.set()
            await insert_release.wait()
        return await orig_exec_write(query, params)

    async def _never_run(_rep: JobReporter):
        nonlocal coro_called
        coro_called = True
        return {}

    with patch.object(jr_mod, "execute_write", side_effect=_slow_insert):
        submit_task = asyncio.create_task(
            runner.submit(
                project_id=pid,
                job_type="render_solo",
                coro_factory=_never_run,
                initial_message="Paused insert",
            )
        )
        await asyncio.wait_for(insert_entered.wait(), timeout=2.0)
        await runner.cancel_project_jobs(pid)
        insert_release.set()
        res_a = await asyncio.wait_for(submit_task, timeout=2.0)

    assert res_a.status == "cancelled"
    assert coro_called is False
    row_a = await runner.get_job(res_a.id)
    assert row_a is not None and row_a.status == "cancelled"
    assert res_a.id not in runner._cancel_events
    assert res_a.id not in runner._job_projects

    # (b) Post-delete render_solo submit must cancel immediately without running or recreating project_dir.
    deleted_pid = "already-deleted-proj"
    deleted_dir = data_dir / "projects" / deleted_pid
    assert not deleted_dir.exists()
    res_b = await runner.submit(
        project_id=deleted_pid,
        job_type="render_solo",
        coro_factory=_never_run,
        initial_message="After delete",
    )
    assert res_b.status == "cancelled"
    assert coro_called is False
    assert not deleted_dir.exists()
    row_b = await runner.get_job(res_b.id)
    assert row_b is not None and row_b.status == "cancelled"


@pytest.mark.asyncio
async def test_prepare_track_returns_499_when_client_disconnected(tmp_path: Path) -> None:
    from starlette.requests import Request as StarletteRequest

    client, _data_dir = await _setup_app(tmp_path)

    async def _always_disconnected(_self: StarletteRequest) -> bool:
        return True

    with patch.object(StarletteRequest, "is_disconnected", _always_disconnected):
        async with client:
            resp = await client.post(
                "/api/tracks/prepare",
                files={"file": ("beat.wav", _synth_wav_bytes(0.4, 48000), "audio/wav")},
            )
            assert resp.status_code == 499

    count_row = await fetch_one("SELECT COUNT(*) AS c FROM karaoke_tracks")
    assert count_row is not None and int(count_row["c"]) == 0
