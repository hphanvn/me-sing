"""Async SQLite persistence layer for VocalStudio."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from backend.config import get_settings

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS voices (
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
    sample_path TEXT,
    sample_duration_sec REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    source_path TEXT NOT NULL,
    vocals_raw_path TEXT,
    vocals_dry_path TEXT,
    instrumental_path TEXT,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    sample_rate INTEGER NOT NULL DEFAULT 44100,
    total_samples INTEGER NOT NULL DEFAULT 0,
    median_f0_hz REAL,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    start_sample INTEGER NOT NULL,
    end_sample INTEGER NOT NULL,
    median_f0_hz REAL,
    mode TEXT NOT NULL DEFAULT 'single',
    voices_json TEXT NOT NULL DEFAULT '[]',
    stereo_spread REAL NOT NULL DEFAULT 0.25,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_segments_project_idx
    ON segments(project_id, idx);

CREATE TABLE IF NOT EXISTS renders (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    label TEXT NOT NULL,
    output_path TEXT NOT NULL,
    vocal_cache_path TEXT NOT NULL,
    export_format TEXT NOT NULL DEFAULT 'mp3',
    settings_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_renders_project_created
    ON renders(project_id, created_at DESC);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0.0,
    message TEXT NOT NULL DEFAULT '',
    title TEXT,
    auto_enhance INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_project_created
    ON jobs(project_id, created_at DESC);

CREATE TABLE IF NOT EXISTS karaoke_tracks (
    id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_key TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    youtube_id TEXT,
    beat_path TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    bpm REAL NOT NULL,
    detected_key TEXT NOT NULL,
    detected_scale TEXT NOT NULL,
    tuning_offset_cents REAL NOT NULL,
    created_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _db_path() -> Path:
    settings = get_settings()
    settings.ensure_dirs()
    return settings.db_path


@asynccontextmanager
async def get_db() -> AsyncIterator[aiosqlite.Connection]:
    conn = await aiosqlite.connect(_db_path())
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
    finally:
        await conn.close()


async def init_db() -> None:
    async with get_db() as db:
        await db.executescript(SCHEMA_SQL)
        cursor = await db.execute("PRAGMA table_info(voices)")
        existing_cols = {str(row["name"]) for row in await cursor.fetchall()}
        if "sample_path" not in existing_cols:
            await db.execute("ALTER TABLE voices ADD COLUMN sample_path TEXT")
        if "sample_duration_sec" not in existing_cols:
            await db.execute("ALTER TABLE voices ADD COLUMN sample_duration_sec REAL")
        job_cursor = await db.execute("PRAGMA table_info(jobs)")
        job_cols = {str(row["name"]) for row in await job_cursor.fetchall()}
        if "title" not in job_cols:
            await db.execute("ALTER TABLE jobs ADD COLUMN title TEXT")
        if "auto_enhance" not in job_cols:
            await db.execute("ALTER TABLE jobs ADD COLUMN auto_enhance INTEGER NOT NULL DEFAULT 0")
        await db.commit()


async def fetch_all(query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    async with get_db() as db:
        cursor = await db.execute(query, params)
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]


async def fetch_one(query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    async with get_db() as db:
        cursor = await db.execute(query, params)
        row = await cursor.fetchone()
        return dict(row) if row is not None else None


async def execute_write(query: str, params: tuple[Any, ...] = ()) -> None:
    async with get_db() as db:
        await db.execute(query, params)
        await db.commit()


async def execute_write_rowcount(query: str, params: tuple[Any, ...] = ()) -> int:
    async with get_db() as db:
        cursor = await db.execute(query, params)
        rowcount = int(cursor.rowcount)
        await db.commit()
        return rowcount


async def replace_project_segments(
    project_id: str,
    segments: list[dict[str, Any]],
) -> None:
    """Atomically replace all segments for a project ordered by idx."""
    async with get_db() as db:
        await db.execute("DELETE FROM segments WHERE project_id = ?", (project_id,))
        for idx, seg in enumerate(segments):
            voices_json = (
                seg["voices_json"]
                if isinstance(seg.get("voices_json"), str)
                else json.dumps(seg.get("voices", []))
            )
            await db.execute(
                """
                INSERT INTO segments (
                    id, project_id, idx, start_sec, end_sec,
                    start_sample, end_sample, median_f0_hz,
                    mode, voices_json, stereo_spread
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seg["id"],
                    project_id,
                    idx,
                    float(seg["start_sec"]),
                    float(seg["end_sec"]),
                    int(seg["start_sample"]),
                    int(seg["end_sample"]),
                    seg.get("median_f0_hz"),
                    seg.get("mode", "original"),
                    voices_json,
                    float(seg.get("stereo_spread", 0.25)),
                ),
            )
        await db.commit()
