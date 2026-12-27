"""Async background job runner with strict single-GPU lock and SSE progress fanout."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from backend.db import execute_write, fetch_one, utc_now_iso
from backend.schemas import JobOut, JobStage, JobType

logger = logging.getLogger(__name__)


class JobReporter:
    """Progress callback handle passed to running job coroutines."""

    def __init__(self, runner: JobRunner, job_id: str) -> None:
        self._runner = runner
        self._job_id = job_id

    @property
    def job_id(self) -> str:
        return self._job_id

    async def update(
        self,
        stage: JobStage,
        progress: float,
        message: str,
    ) -> None:
        await self._runner.update_job(
            self._job_id,
            status="running",
            stage=stage,
            progress=progress,
            message=message,
        )


JobCoroutine = Callable[[JobReporter], Awaitable[dict[str, Any] | None]]


class JobRunner:
    """Runs background audio jobs under a strict single-GPU mutex with SSE streaming."""

    def __init__(self) -> None:
        # INVARIANT: Single GPU lock prevents concurrent separation/RVC inference
        # jobs from exhausting 6-8GB VRAM GPUs with overlapping model weights.
        self._gpu_lock = asyncio.Lock()
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._tasks: set[asyncio.Task[None]] = set()

    async def submit(
        self,
        project_id: str,
        job_type: JobType,
        coro_factory: JobCoroutine,
        initial_message: str = "Queued",
        require_gpu_lock: bool = True,
    ) -> JobOut:
        job_id = uuid.uuid4().hex[:12]
        now = utc_now_iso()
        await execute_write(
            """
            INSERT INTO jobs (
                id, project_id, job_type, status, stage,
                progress, message, result_json, error_message,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                project_id,
                job_type,
                "queued",
                "queued",
                0.0,
                initial_message,
                None,
                None,
                now,
                now,
            ),
        )
        job = await self.get_job(job_id)
        assert job is not None

        task = asyncio.create_task(
            self._execute(job_id, coro_factory, require_gpu_lock),
            name=f"job-{job_id}",
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _execute(
        self,
        job_id: str,
        coro_factory: JobCoroutine,
        require_gpu_lock: bool,
    ) -> None:
        reporter = JobReporter(self, job_id)
        try:
            if require_gpu_lock:
                async with self._gpu_lock:
                    result = await coro_factory(reporter)
            else:
                result = await coro_factory(reporter)
            await self.update_job(
                job_id,
                status="done",
                stage="done",
                progress=1.0,
                message="Complete",
                result=result,
            )
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            await self.update_job(
                job_id,
                status="error",
                stage="error",
                progress=1.0,
                message=str(exc) or "Job failed",
                error_message=str(exc) or exc.__class__.__name__,
            )

    async def update_job(
        self,
        job_id: str,
        *,
        status: str,
        stage: JobStage,
        progress: float,
        message: str,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> None:
        clamped = max(0.0, min(1.0, float(progress)))
        now = utc_now_iso()
        await execute_write(
            """
            UPDATE jobs
            SET status = ?, stage = ?, progress = ?, message = ?,
                result_json = COALESCE(?, result_json),
                error_message = COALESCE(?, error_message),
                updated_at = ?
            WHERE id = ?
            """,
            (
                status,
                stage,
                clamped,
                message,
                json.dumps(result) if result is not None else None,
                error_message,
                now,
                job_id,
            ),
        )
        job = await self.get_job(job_id)
        if job is not None:
            payload = job.model_dump()
            for queue in list(self._subscribers.get(job_id, ())):
                await queue.put(payload)

    async def get_job(self, job_id: str) -> JobOut | None:
        row = await fetch_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            return None
        return JobOut(
            id=row["id"],
            project_id=row["project_id"],
            job_type=row["job_type"],
            status=row["status"],
            stage=row["stage"],
            progress=row["progress"],
            message=row["message"],
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[job_id].add(queue)
        try:
            current = await self.get_job(job_id)
            if current is not None:
                yield current.model_dump()
                if current.status in ("done", "error"):
                    return
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield event
                    if event["status"] in ("done", "error"):
                        return
                except TimeoutError:
                    latest = await self.get_job(job_id)
                    if latest is None:
                        return
                    yield latest.model_dump()
                    if latest.status in ("done", "error"):
                        return
        finally:
            self._subscribers[job_id].discard(queue)
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    async def wait_all(self) -> None:
        """Await all currently running background tasks (used in tests/shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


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
