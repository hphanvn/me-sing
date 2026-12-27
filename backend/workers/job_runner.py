"""Async background job runner with strict single-GPU lock and SSE progress fanout."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

from backend.db import execute_write, execute_write_rowcount, fetch_all, fetch_one, utc_now_iso
from backend.schemas import JobOut, JobStage, JobType

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = ("done", "error", "cancelled")
_PROJECT_RENDER_TYPES = ("render_solo", "render_duet", "render_enhance", "remix")


class JobCancelledError(Exception):
    """Raised cooperatively when a user cancels an active background job."""


class JobReporter:
    """Progress callback and cooperative cancellation handle passed to job coroutines."""

    def __init__(
        self,
        runner: JobRunner,
        job_id: str,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._runner = runner
        self._job_id = job_id
        self._cancel_event = cancel_event if cancel_event is not None else threading.Event()
        self._cancel_rollbacks: list[Callable[[], Awaitable[None]]] = []

    @property
    def job_id(self) -> str:
        return self._job_id

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise JobCancelledError("Cancelled by user")

    def add_cancel_rollback(self, callback: Callable[[], Awaitable[None]]) -> None:
        self._cancel_rollbacks.append(callback)

    async def run_cancel_rollbacks(self) -> None:
        callbacks = list(reversed(self._cancel_rollbacks))
        self._cancel_rollbacks.clear()
        for cb in callbacks:
            try:
                await cb()
            except Exception:
                logger.exception("Cancel rollback failed for job %s", self._job_id)

    async def update(
        self,
        stage: JobStage,
        progress: float,
        message: str,
    ) -> None:
        self.check_cancelled()
        updated = await self._runner.update_job(
            self._job_id,
            status="running",
            stage=stage,
            progress=progress,
            message=message,
        )
        if not updated:
            self.check_cancelled()
            cur = await self._runner.get_job(self._job_id)
            if cur is None or cur.status in _TERMINAL_STATUSES:
                if cur is None or cur.status == "cancelled":
                    self._cancel_event.set()
                raise JobCancelledError("Cancelled by user")


JobCoroutine = Callable[[JobReporter], Awaitable[dict[str, Any] | None]]


def _row_to_job(row: dict[str, Any]) -> JobOut:
    return JobOut(
        id=row["id"],
        project_id=row["project_id"],
        job_type=row["job_type"],
        status=row["status"],
        stage=row["stage"],
        progress=row["progress"],
        message=row["message"],
        title=row.get("title"),
        auto_enhance=bool(row.get("auto_enhance")),
        result=json.loads(row["result_json"]) if row["result_json"] else None,
        error_message=row["error_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class JobRunner:
    """Runs background audio jobs under a strict single-GPU mutex with SSE streaming."""

    def __init__(self) -> None:
        # INVARIANT: Single GPU lock prevents concurrent separation/RVC inference
        # jobs from exhausting 6-8GB VRAM GPUs with overlapping model weights.
        self._gpu_lock = asyncio.Lock()
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._started_jobs: set[str] = set()
        self._job_projects: dict[str, str] = {}

    async def submit(
        self,
        project_id: str,
        job_type: JobType,
        coro_factory: JobCoroutine,
        initial_message: str = "Queued",
        require_gpu_lock: bool = True,
        title: str | None = None,
        auto_enhance: bool = False,
        on_cleanup: Callable[[], None] | None = None,
    ) -> JobOut:
        job_id = uuid.uuid4().hex[:12]
        now = utc_now_iso()
        cancel_event = threading.Event()
        # Register cancellation handles before any await so concurrent cancel/delete cannot miss this job.
        self._cancel_events[job_id] = cancel_event
        self._job_projects[job_id] = project_id
        try:
            await execute_write(
                """
                INSERT INTO jobs (
                    id, project_id, job_type, status, stage,
                    progress, message, title, auto_enhance,
                    result_json, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    project_id,
                    job_type,
                    "queued",
                    "queued",
                    0.0,
                    initial_message,
                    title,
                    int(bool(auto_enhance)),
                    None,
                    None,
                    now,
                    now,
                ),
            )
        except BaseException:
            self._cancel_events.pop(job_id, None)
            self._job_projects.pop(job_id, None)
            raise

        cleaned = False

        def _cleanup_once(_task: asyncio.Task[None] | None = None) -> None:
            nonlocal cleaned
            if cleaned:
                return
            cleaned = True
            self._started_jobs.discard(job_id)
            self._tasks.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._job_projects.pop(job_id, None)
            if on_cleanup is not None:
                try:
                    on_cleanup()
                except OSError as exc:
                    logger.warning("Cleanup hook failed for job %s: %s", job_id, exc)

        try:
            project_missing = (
                job_type in _PROJECT_RENDER_TYPES
                and await fetch_one("SELECT 1 FROM projects WHERE id = ?", (project_id,)) is None
            )
            if cancel_event.is_set() or project_missing:
                cancel_event.set()
                await self._mark_cancelled(job_id)
                _cleanup_once()
                cancelled_job = await self.get_job(job_id)
                if cancelled_job is not None:
                    return cancelled_job
                return JobOut(
                    id=job_id,
                    project_id=project_id,
                    job_type=job_type,
                    status="cancelled",
                    stage="cancelled",
                    progress=0.0,
                    message="Cancelled by user",
                    title=title,
                    auto_enhance=bool(auto_enhance),
                    result=None,
                    error_message="Cancelled by user",
                    created_at=now,
                    updated_at=now,
                )

            task = asyncio.create_task(
                self._execute(job_id, coro_factory, require_gpu_lock, cancel_event, _cleanup_once),
                name=f"job-{job_id}",
            )
            self._tasks[job_id] = task
            task.add_done_callback(_cleanup_once)
        except BaseException:
            _cleanup_once()
            raise
        job = await self.get_job(job_id)
        if job is None:
            return JobOut(
                id=job_id,
                project_id=project_id,
                job_type=job_type,
                status="queued",
                stage="queued",
                progress=0.0,
                message=initial_message,
                title=title,
                auto_enhance=bool(auto_enhance),
                result=None,
                error_message=None,
                created_at=now,
                updated_at=now,
            )
        return job

    async def _mark_cancelled(self, job_id: str) -> None:
        existing = await self.get_job(job_id)
        if existing is None or existing.status in _TERMINAL_STATUSES:
            return
        await self.update_job(
            job_id,
            status="cancelled",
            stage="cancelled",
            progress=None,
            message="Cancelled by user",
            error_message="Cancelled by user",
        )

    async def _ensure_not_cancelled(self, job_id: str, reporter: JobReporter) -> None:
        reporter.check_cancelled()
        cur = await self.get_job(job_id)
        if cur is None or cur.status == "cancelled":
            raise JobCancelledError("Cancelled by user")

    async def _execute(
        self,
        job_id: str,
        coro_factory: JobCoroutine,
        require_gpu_lock: bool,
        cancel_event: threading.Event,
        cleanup_once: Callable[[], None],
    ) -> None:
        reporter = JobReporter(self, job_id, cancel_event)
        try:
            await self._ensure_not_cancelled(job_id, reporter)
            if require_gpu_lock:
                async with self._gpu_lock:
                    await self._ensure_not_cancelled(job_id, reporter)
                    self._started_jobs.add(job_id)
                    result = await coro_factory(reporter)
            else:
                self._started_jobs.add(job_id)
                result = await coro_factory(reporter)
            if cancel_event.is_set():
                await reporter.run_cancel_rollbacks()
                await self._mark_cancelled(job_id)
                return
            committed = await self.update_job(
                job_id,
                status="done",
                stage="done",
                progress=1.0,
                message="Complete",
                result=result,
            )
            if not committed:
                await reporter.run_cancel_rollbacks()
                await self._mark_cancelled(job_id)
                return
        except (asyncio.CancelledError, JobCancelledError):
            logger.info("Job %s cancelled", job_id)
            await reporter.run_cancel_rollbacks()
            await self._mark_cancelled(job_id)
        except Exception as exc:
            if cancel_event.is_set():
                logger.info("Job %s exited after cancellation (%s)", job_id, exc)
                await reporter.run_cancel_rollbacks()
                await self._mark_cancelled(job_id)
                return
            logger.exception("Job %s failed", job_id)
            await self.update_job(
                job_id,
                status="error",
                stage="error",
                progress=1.0,
                message=str(exc) or "Job failed",
                error_message=str(exc) or exc.__class__.__name__,
            )
        finally:
            cleanup_once()

    async def update_job(
        self,
        job_id: str,
        *,
        status: str,
        stage: JobStage,
        progress: float | None,
        message: str,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
        title: str | None = None,
        broadcast: bool = True,
    ) -> bool:
        clamped = max(0.0, min(1.0, float(progress))) if progress is not None else None
        now = utc_now_iso()
        # Atomic SQL guard ensures terminal states (done, error, cancelled) can never overwrite each other.
        rowcount = await execute_write_rowcount(
            """
            UPDATE jobs
            SET status = ?, stage = ?, progress = COALESCE(?, progress), message = ?,
                title = COALESCE(?, title),
                result_json = COALESCE(?, result_json),
                error_message = COALESCE(?, error_message),
                updated_at = ?
            WHERE id = ? AND status IN ('queued', 'running')
            """,
            (
                status,
                stage,
                clamped,
                message,
                title,
                json.dumps(result) if result is not None else None,
                error_message,
                now,
                job_id,
            ),
        )
        if rowcount == 0:
            return False
        if status == "cancelled":
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None:
                cancel_event.set()
        if not broadcast:
            return True
        job = await self.get_job(job_id)
        if job is None:
            return False
        payload = job.model_dump()
        for queue in list(self._subscribers.get(job_id, ())):
            await queue.put(payload)
        return True

    async def update_job_title(self, job_id: str, title: str) -> None:
        now = utc_now_iso()
        rowcount = await execute_write_rowcount(
            "UPDATE jobs SET title = ?, updated_at = ? WHERE id = ? AND status IN ('queued', 'running')",
            (title, now, job_id),
        )
        if rowcount == 0:
            return
        job = await self.get_job(job_id)
        if job is None:
            return
        payload = job.model_dump()
        for queue in list(self._subscribers.get(job_id, ())):
            await queue.put(payload)

    async def get_job(self, job_id: str) -> JobOut | None:
        row = await fetch_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            return None
        return _row_to_job(row)

    async def list_jobs(
        self,
        *,
        active_only: bool = True,
        project_id: str | None = None,
        limit: int = 20,
    ) -> list[JobOut]:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("status IN ('queued', 'running')")
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(100, int(limit)))
        params.append(safe_limit)
        rows = await fetch_all(
            f"SELECT * FROM jobs {where_sql} ORDER BY created_at DESC LIMIT ?",
            tuple(params),
        )
        return [_row_to_job(row) for row in rows]

    async def get_active_job_for_project(self, project_id: str) -> JobOut | None:
        row = await fetch_one(
            """
            SELECT * FROM jobs
            WHERE project_id = ? AND status IN ('queued', 'running')
            ORDER BY created_at DESC LIMIT 1
            """,
            (project_id,),
        )
        return _row_to_job(row) if row is not None else None

    async def _reconcile_cancelled_project(self, project_id: str) -> None:
        prow = await fetch_one(
            "SELECT * FROM projects WHERE id = ? AND status IN ('pending', 'processing')",
            (project_id,),
        )
        if prow is None:
            return
        dry = prow.get("vocals_dry_path")
        inst = prow.get("instrumental_path")
        has_stems = bool(dry and inst and Path(str(dry)).is_file() and Path(str(inst)).is_file())
        if has_stems:
            await execute_write(
                "UPDATE projects SET status = 'ready', error_message = NULL WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )
        else:
            await execute_write(
                "UPDATE projects SET status = 'cancelled', error_message = 'Cancelled by user' WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )

    async def cancel_job(self, job_id: str) -> JobOut | None:
        existing = await self.get_job(job_id)
        if existing is None:
            return None
        if existing.status == "cancelled":
            if existing.job_type in ("separate", "import_youtube"):
                await self._reconcile_cancelled_project(existing.project_id)
            return existing
        if existing.status in ("done", "error"):
            raise ValueError(f"Job already finished with status '{existing.status}'.")

        changed = await self.update_job(
            job_id,
            status="cancelled",
            stage="cancelled",
            progress=None,
            message="Cancelled by user",
            error_message="Cancelled by user",
            broadcast=False,
        )
        if not changed:
            latest = await self.get_job(job_id)
            if latest is None:
                return None
            if latest.status == "cancelled":
                if latest.job_type in ("separate", "import_youtube"):
                    await self._reconcile_cancelled_project(latest.project_id)
                return latest
            raise ValueError(f"Job already finished with status '{latest.status}'.")

        # cancel_event is already set synchronously inside update_job on winning rowcount > 0.
        # Only cancel queued tasks awaiting _gpu_lock; started jobs unwind cooperatively
        # so _gpu_lock stays held until any active asyncio.to_thread worker finishes.
        if job_id not in self._started_jobs:
            task = self._tasks.get(job_id)
            if task is not None and not task.done():
                task.cancel()

        # Reconcile project row BEFORE emitting the terminal SSE frame so frontend refetches never see stale 'processing'.
        if existing.job_type in ("separate", "import_youtube"):
            await self._reconcile_cancelled_project(existing.project_id)

        updated = await self.get_job(job_id)
        if updated is not None:
            payload = updated.model_dump()
            for queue in list(self._subscribers.get(job_id, ())):
                await queue.put(payload)
            return updated
        return existing

    async def cancel_project_jobs(self, project_id: str) -> list[JobOut]:
        # Signal in-memory events first to catch in-flight submit() calls before SQL INSERT commits.
        for jid, pid in list(self._job_projects.items()):
            if pid == project_id:
                ev = self._cancel_events.get(jid)
                if ev is not None:
                    ev.set()
        active = await self.list_jobs(active_only=True, project_id=project_id, limit=50)
        cancelled: list[JobOut] = []
        for job in active:
            try:
                res = await self.cancel_job(job.id)
                if res is not None:
                    cancelled.append(res)
            except ValueError:
                # Job finished naturally between list_jobs and cancel_job.
                continue
        return cancelled

    async def wait_for_project_tasks(
        self, project_id: str, timeout: float = 2.0
    ) -> list[asyncio.Task[None]]:
        tasks = [
            task
            for jid, task in list(self._tasks.items())
            if self._job_projects.get(jid) == project_id and not task.done()
        ]
        if not tasks:
            return []
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        return list(pending)

    async def reconcile_orphaned_jobs(self) -> int:
        """Mark jobs/projects left active from a prior crashed or restarted server process."""
        active_rows = await fetch_all(
            "SELECT * FROM jobs WHERE status IN ('queued', 'running')"
        )
        reconciled = 0
        for row in active_rows:
            jid = str(row["id"])
            if jid not in self._tasks:
                await self.update_job(
                    jid,
                    status="error",
                    stage="error",
                    progress=float(row["progress"]),
                    message="Interrupted by server restart",
                    error_message="Interrupted by server restart",
                )
                reconciled += 1

        proj_rows = await fetch_all(
            "SELECT * FROM projects WHERE status IN ('pending', 'processing')"
        )
        for prow in proj_rows:
            pid = str(prow["id"])
            active_job = await self.get_active_job_for_project(pid)
            if active_job is not None and active_job.id in self._tasks:
                continue
            dry = prow.get("vocals_dry_path")
            inst = prow.get("instrumental_path")
            has_stems = bool(dry and inst and Path(str(dry)).is_file() and Path(str(inst)).is_file())
            if has_stems:
                await execute_write(
                    "UPDATE projects SET status = 'ready', error_message = NULL WHERE id = ?",
                    (pid,),
                )
            else:
                await execute_write(
                    "UPDATE projects SET status = 'error', error_message = ? WHERE id = ?",
                    ("Processing interrupted by server restart", pid),
                )
            reconciled += 1
        return reconciled

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[job_id].add(queue)
        try:
            current = await self.get_job(job_id)
            if current is not None:
                yield current.model_dump()
                if current.status in _TERMINAL_STATUSES:
                    return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield event
                    if event["status"] in _TERMINAL_STATUSES:
                        return
                except TimeoutError:
                    latest = await self.get_job(job_id)
                    if latest is None:
                        return
                    yield latest.model_dump()
                    if latest.status in _TERMINAL_STATUSES:
                        return
        finally:
            self._subscribers[job_id].discard(queue)
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    async def wait_all(self) -> None:
        """Await all currently running background tasks (used in tests/shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks.values()), return_exceptions=True)


_runner: JobRunner | None = None


def get_job_runner() -> JobRunner:
    global _runner
    if _runner is None:
        _runner = JobRunner()
    return _runner


def reset_job_runner() -> JobRunner:
    global _runner
    _runner = JobRunner()
    return _runner
