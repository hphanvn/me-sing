"""Job status and Server-Sent Events (SSE) progress endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.schemas import JobOut
from backend.workers import get_job_runner

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.get("", response_model=list[JobOut])
async def list_jobs(
    active_only: bool = True,
    project_id: str | None = None,
    limit: int = Query(20, ge=1, le=100),
) -> list[JobOut]:
    return await get_job_runner().list_jobs(
        active_only=active_only,
        project_id=project_id,
        limit=limit,
    )


@router.get("/{job_id}", response_model=JobOut)
async def get_job_status(job_id: str) -> JobOut:
    job = await get_job_runner().get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@router.post("/{job_id}/cancel", response_model=JobOut)
async def cancel_job(job_id: str) -> JobOut:
    try:
        job = await get_job_runner().cancel_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@router.get("/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    runner = get_job_runner()
    existing = await runner.get_job(job_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def event_generator() -> AsyncIterator[str]:
        async for event in runner.subscribe(job_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
