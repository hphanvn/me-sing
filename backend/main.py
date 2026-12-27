"""FastAPI application entrypoint serving VocalStudio API and compiled React PWA."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api import jobs_router, karaoke_router, projects_router, studio_router, voices_router
from backend.audio import audio_runtime_capabilities
from backend.config import get_settings
from backend.db import init_db
from backend.workers import get_job_runner

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    get_settings().ensure_dirs()
    await init_db()
    await get_job_runner().reconcile_orphaned_jobs()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="VocalStudio",
        version="1.0.0",
        description="Personal Offline-First AI Solo & Duet Singing Studio",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(voices_router)
    app.include_router(projects_router)
    app.include_router(studio_router)
    app.include_router(karaoke_router)
    app.include_router(jobs_router)

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        settings = get_settings()
        return {
            "status": "ok",
            "mock_ai": settings.mock_ai,
            "sample_rate": settings.sample_rate,
            "device": settings.device,
            **audio_runtime_capabilities(),
        }

    # Serve compiled React PWA when present (single-command production launch)
    if FRONTEND_DIST.exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False, response_model=None)
        async def serve_spa(full_path: str) -> FileResponse | JSONResponse:
            if full_path.startswith("api/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            candidate = FRONTEND_DIST / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST / "index.html")

    return app


app = create_app()
