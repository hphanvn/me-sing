"""Song upload, cached stem separation, and project management endpoints."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from backend.api._enhance_helper import (
    STYLE_PRESET_DEFAULTS,
    execute_project_enhance_render,
)
from backend.audio import (
    StemResult,
    analyze_vocals,
    download_youtube_audio,
    get_audio_engine,
    load_audio_stereo_f32,
    run_stem_separation,
    save_wav_f32,
    sha256_file,
    validate_youtube_url,
)
from backend.config import get_settings
from backend.db import (
    execute_write,
    execute_write_rowcount,
    fetch_all,
    fetch_one,
    replace_project_segments,
    utc_now_iso,
)
from backend.schemas import (
    EnhanceInputType,
    EnhanceProjectRenderRequest,
    JobOut,
    ProjectDetailOut,
    ProjectOut,
    RenderOut,
    SegmentOut,
    SegmentVoiceAssignment,
    VocalStyle,
    YouTubeImportRequest,
)
from backend.services import detect_recording_mode
from backend.workers import JobCancelledError, JobReporter, get_job_runner

router = APIRouter(prefix="/api/projects", tags=["projects"])

ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
_CLEANUP_TASKS: set[asyncio.Task[None]] = set()


def row_to_render(row: dict[str, Any]) -> RenderOut:
    pid = row["project_id"]
    rid = row["id"]
    return RenderOut(
        id=rid,
        project_id=pid,
        mode=row["mode"],
        label=row["label"],
        export_format=row["export_format"],
        audio_url=f"/api/projects/{pid}/renders/{rid}/audio",
        download_url=f"/api/projects/{pid}/renders/{rid}/download",
        settings=json.loads(row["settings_json"]),
        created_at=row["created_at"],
    )


def row_to_segment(row: dict[str, Any]) -> SegmentOut:
    raw_voices = json.loads(row["voices_json"]) if row.get("voices_json") else []
    voices = [SegmentVoiceAssignment(**v) for v in raw_voices]
    return SegmentOut(
        id=row["id"],
        project_id=row["project_id"],
        idx=int(row["idx"]),
        start_sec=float(row["start_sec"]),
        end_sec=float(row["end_sec"]),
        start_sample=int(row["start_sample"]),
        end_sample=int(row["end_sample"]),
        median_f0_hz=float(row["median_f0_hz"]) if row.get("median_f0_hz") is not None else None,
        mode=row["mode"],
        voices=voices,
        stereo_spread=float(row["stereo_spread"]),
    )


def _row_to_project(
    row: dict[str, Any],
    latest_render: RenderOut | None = None,
    active_job: JobOut | None = None,
) -> ProjectOut:
    pid = row["id"]
    has_stems = bool(
        row.get("vocals_dry_path")
        and Path(row["vocals_dry_path"]).exists()
        and row.get("instrumental_path")
        and Path(row["instrumental_path"]).exists()
    )
    return ProjectOut(
        id=pid,
        name=row["name"],
        original_filename=row["original_filename"],
        source_hash=row["source_hash"],
        duration_sec=float(row["duration_sec"]),
        sample_rate=int(row["sample_rate"]),
        total_samples=int(row["total_samples"]),
        median_f0_hz=float(row["median_f0_hz"]) if row.get("median_f0_hz") is not None else None,
        status=row["status"],
        error_message=row.get("error_message"),
        has_stems=has_stems,
        original_audio_url=f"/api/projects/{pid}/audio/original",
        vocals_audio_url=f"/api/projects/{pid}/audio/vocals" if has_stems else None,
        instrumental_audio_url=f"/api/projects/{pid}/audio/instrumental" if has_stems else None,
        latest_render=latest_render,
        active_job=active_job,
        created_at=row["created_at"],
    )


async def _run_project_ingest_job(
    project_id: str,
    source_path: Path,
    stems_dir: Path,
    reporter: JobReporter,
    *,
    auto_enhance: bool = False,
    vocal_style: VocalStyle = "natural",
    input_type: EnhanceInputType = "auto",
) -> dict[str, Any]:
    reporter.check_cancelled()
    await execute_write(
        "UPDATE projects SET status = ?, error_message = NULL WHERE id = ? AND status IN ('pending', 'processing')",
        ("processing", project_id),
    )
    stems_ready = False
    try:
        engine = get_audio_engine()
        settings = get_settings()

        effective_input_type: EnhanceInputType = input_type
        skip_sep = False
        probe_audio: np.ndarray | None = None
        probe_sr = settings.sample_rate
        if auto_enhance:
            if input_type == "vocal_only":
                skip_sep = True
            elif input_type == "auto":
                probe_audio, probe_sr = await asyncio.to_thread(
                    load_audio_stereo_f32, source_path, settings.sample_rate
                )
                reporter.check_cancelled()
                effective_input_type = await asyncio.to_thread(
                    detect_recording_mode, probe_audio, probe_sr
                )
                reporter.check_cancelled()
                skip_sep = effective_input_type == "vocal_only"

        async def _sep_progress(stage: str, progress: float, message: str) -> None:
            scaled = progress * 0.40 if auto_enhance else progress
            await reporter.update(stage, scaled, message)

        if skip_sep:
            if probe_audio is None:
                probe_audio, probe_sr = await asyncio.to_thread(
                    load_audio_stereo_f32, source_path, settings.sample_rate
                )
                reporter.check_cancelled()
            audio_arr = probe_audio
            total_samples = int(audio_arr.shape[0])
            vocals_raw_path = stems_dir / "vocals_raw.wav"
            vocals_dry_path = stems_dir / "vocals_dry.wav"
            instrumental_path = stems_dir / "instrumental.wav"
            marker_path = stems_dir / ".vocal_only_ingest"

            def _write_vocal_only_stems() -> None:
                stems_dir.mkdir(parents=True, exist_ok=True)
                zeros = np.zeros_like(audio_arr, dtype=np.float32)
                save_wav_f32(vocals_raw_path, audio_arr, probe_sr)
                save_wav_f32(vocals_dry_path, audio_arr, probe_sr)
                save_wav_f32(instrumental_path, zeros, probe_sr)
                marker_path.write_text("vocal_only\n", encoding="utf-8")

            await asyncio.to_thread(_write_vocal_only_stems)
            reporter.check_cancelled()
            stem_result = StemResult(
                vocals_raw_path=vocals_raw_path,
                vocals_dry_path=vocals_dry_path,
                instrumental_path=instrumental_path,
                duration_sec=total_samples / float(probe_sr) if probe_sr else 0.0,
                sample_rate=probe_sr,
                total_samples=total_samples,
            )
        else:
            (stems_dir / ".vocal_only_ingest").unlink(missing_ok=True)
            stem_result = await run_stem_separation(
                source_path=source_path,
                stems_dir=stems_dir,
                engine=engine,
                progress_cb=_sep_progress,
                sample_rate=settings.sample_rate,
            )

        await reporter.update(
            "analyzing",
            0.43 if auto_enhance else 0.80,
            "Estimating pitch & detecting singing phrases...",
        )
        analysis = await asyncio.to_thread(
            analyze_vocals,
            stem_result.vocals_dry_path,
            settings.sample_rate,
        )
        reporter.check_cancelled()

        seg_dicts = [
            {
                "id": p.id,
                "idx": p.idx,
                "start_sec": p.start_sec,
                "end_sec": p.end_sec,
                "start_sample": p.start_sample,
                "end_sample": p.end_sample,
                "median_f0_hz": p.median_f0_hz,
                "mode": "original",
                "voices": [],
                "stereo_spread": 0.25,
            }
            for p in analysis.phrases
        ]
        await replace_project_segments(project_id, seg_dicts)
        reporter.check_cancelled()

        updated_rows = await execute_write_rowcount(
            """
            UPDATE projects
            SET vocals_raw_path = ?, vocals_dry_path = ?, instrumental_path = ?,
                duration_sec = ?, sample_rate = ?, total_samples = ?,
                median_f0_hz = ?, status = ?, error_message = NULL
            WHERE id = ? AND status IN ('pending', 'processing')
            """,
            (
                str(stem_result.vocals_raw_path),
                str(stem_result.vocals_dry_path),
                str(stem_result.instrumental_path),
                stem_result.duration_sec,
                stem_result.sample_rate,
                stem_result.total_samples,
                analysis.median_f0_hz,
                "processing" if auto_enhance else "ready",
                project_id,
            ),
        )
        if updated_rows == 0:
            raise JobCancelledError("Cancelled by user")
        stems_ready = True
        reporter.check_cancelled()
        result_payload: dict[str, Any] = {
            "project_id": project_id,
            "duration_sec": stem_result.duration_sec,
            "median_f0_hz": analysis.median_f0_hz,
            "segment_count": len(seg_dicts),
        }
        if auto_enhance:
            proj_row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
            assert proj_row is not None
            corr, rev = STYLE_PRESET_DEFAULTS[vocal_style]
            enhance_req = EnhanceProjectRenderRequest(
                input_type=effective_input_type,
                vocal_style=vocal_style,
                correction_strength=corr,
                reverb_amount=rev,
            )
            enhance_res = await execute_project_enhance_render(
                proj_row,
                enhance_req,
                reporter,
                progress_offset=0.45,
                progress_scale=0.55,
            )
            result_payload["render"] = enhance_res["render"]
            reporter.check_cancelled()
            await execute_write(
                "UPDATE projects SET status = 'ready', error_message = NULL WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )
        return result_payload
    except (asyncio.CancelledError, JobCancelledError):
        if stems_ready:
            await execute_write(
                "UPDATE projects SET status = 'ready', error_message = NULL WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )
        else:
            await execute_write(
                "UPDATE projects SET status = 'cancelled', error_message = 'Cancelled by user' WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )
        raise
    except Exception as exc:
        if stems_ready:
            await execute_write(
                "UPDATE projects SET status = 'ready', error_message = NULL WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )
        elif reporter.is_cancelled:
            await execute_write(
                "UPDATE projects SET status = 'cancelled', error_message = 'Cancelled by user' WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )
        else:
            await execute_write(
                "UPDATE projects SET status = 'error', error_message = ? WHERE id = ? AND status IN ('pending', 'processing')",
                (str(exc), project_id),
            )
        raise


async def _copy_cached_stems_if_present(source_hash: str, stems_dir: Path) -> None:
    """Reuse already-separated stems if the exact same audio SHA-256 was processed previously."""
    rows = await fetch_all(
        "SELECT * FROM projects WHERE source_hash = ? AND status = 'ready' ORDER BY created_at DESC",
        (source_hash,),
    )
    for existing_same in rows:
        if not existing_same.get("vocals_dry_path") or not existing_same.get("instrumental_path"):
            continue
        prev_dry = Path(existing_same["vocals_dry_path"])
        prev_inst = Path(existing_same["instrumental_path"])
        if (prev_dry.parent / ".vocal_only_ingest").exists():
            continue
        if prev_dry.exists() and prev_inst.exists():
            shutil.copy2(prev_dry, stems_dir / "vocals_dry.wav")
            shutil.copy2(prev_inst, stems_dir / "instrumental.wav")
            prev_raw = (
                Path(existing_same["vocals_raw_path"])
                if existing_same.get("vocals_raw_path")
                else None
            )
            if prev_raw and prev_raw.exists():
                shutil.copy2(prev_raw, stems_dir / "vocals_raw.wav")
            return


async def _run_youtube_ingest_job(
    project_id: str,
    canonical_url: str,
    custom_name: str | None,
    project_dir: Path,
    stems_dir: Path,
    reporter: JobReporter,
    *,
    auto_enhance: bool = False,
    vocal_style: VocalStyle = "natural",
    input_type: EnhanceInputType = "auto",
) -> dict[str, Any]:
    reporter.check_cancelled()
    await execute_write(
        "UPDATE projects SET status = 'processing', error_message = NULL WHERE id = ? AND status IN ('pending', 'processing')",
        (project_id,),
    )
    try:
        await reporter.update("downloading", 0.06, "Downloading audio from YouTube...")
        dl = await asyncio.to_thread(download_youtube_audio, canonical_url, project_dir)
        reporter.check_cancelled()

        source_hash = await asyncio.to_thread(sha256_file, dl.audio_path)
        if not (auto_enhance and input_type == "vocal_only"):
            await _copy_cached_stems_if_present(source_hash, stems_dir)

        final_name = (custom_name.strip()[:100] if custom_name and custom_name.strip() else dl.title)
        reporter.check_cancelled()
        await execute_write(
            """
            UPDATE projects
            SET name = ?, original_filename = ?, source_hash = ?, source_path = ?
            WHERE id = ? AND status IN ('pending', 'processing')
            """,
            (
                final_name,
                f"{dl.video_id}{dl.audio_path.suffix}",
                source_hash,
                str(dl.audio_path),
                project_id,
            ),
        )
        await get_job_runner().update_job_title(reporter.job_id, final_name)
        reporter.check_cancelled()
    except (asyncio.CancelledError, JobCancelledError):
        await execute_write(
            "UPDATE projects SET status = 'cancelled', error_message = 'Cancelled by user' WHERE id = ? AND status IN ('pending', 'processing')",
            (project_id,),
        )
        raise
    except Exception as exc:
        if reporter.is_cancelled:
            await execute_write(
                "UPDATE projects SET status = 'cancelled', error_message = 'Cancelled by user' WHERE id = ? AND status IN ('pending', 'processing')",
                (project_id,),
            )
        else:
            await execute_write(
                "UPDATE projects SET status = 'error', error_message = ? WHERE id = ? AND status IN ('pending', 'processing')",
                (str(exc), project_id),
            )
        raise

    return await _run_project_ingest_job(
        project_id,
        dl.audio_path,
        stems_dir,
        reporter,
        auto_enhance=auto_enhance,
        vocal_style=vocal_style,
        input_type=input_type,
    )


@router.get("", response_model=list[ProjectOut])
async def list_projects() -> list[ProjectOut]:
    runner = get_job_runner()
    rows = await fetch_all("SELECT * FROM projects ORDER BY created_at DESC")
    result: list[ProjectOut] = []
    for row in rows:
        latest_row = await fetch_one(
            "SELECT * FROM renders WHERE project_id = ? ORDER BY created_at DESC LIMIT 1",
            (row["id"],),
        )
        latest = row_to_render(latest_row) if latest_row else None
        active_job = await runner.get_active_job_for_project(row["id"])
        result.append(_row_to_project(row, latest_render=latest, active_job=active_job))
    return result


@router.post("", status_code=201)
async def upload_project(
    request: Request,
    file: Annotated[UploadFile, File()],
    name: Annotated[str | None, Form()] = None,
    auto_enhance: Annotated[bool, Form()] = False,
    vocal_style: Annotated[VocalStyle, Form()] = "natural",
    input_type: Annotated[EnhanceInputType, Form()] = "auto",
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio filename is required.")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Allowed: .mp3, .wav, .flac, .m4a.",
        )

    settings = get_settings()
    project_id = uuid.uuid4().hex[:10]
    project_dir = settings.projects_dir / project_id
    stems_dir = project_dir / "stems"
    project_dir.mkdir(parents=True, exist_ok=True)
    stems_dir.mkdir(parents=True, exist_ok=True)

    source_path = project_dir / f"source{ext}"
    with source_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    if await request.is_disconnected():
        shutil.rmtree(project_dir, ignore_errors=True)
        raise HTTPException(status_code=499, detail="Client closed request")

    source_hash = sha256_file(source_path)
    if not (auto_enhance and input_type == "vocal_only"):
        await _copy_cached_stems_if_present(source_hash, stems_dir)

    if await request.is_disconnected():
        shutil.rmtree(project_dir, ignore_errors=True)
        raise HTTPException(status_code=499, detail="Client closed request")

    display_name = (name or Path(file.filename).stem).strip()[:100] or "Untitled Song"
    now = utc_now_iso()
    await execute_write(
        """
        INSERT INTO projects (
            id, name, original_filename, source_hash, source_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, ?, ?, ?, 0.0, ?, 0, 'pending', ?)
        """,
        (
            project_id,
            display_name,
            file.filename,
            source_hash,
            str(source_path),
            settings.sample_rate,
            now,
        ),
    )

    runner = get_job_runner()
    job: JobOut = await runner.submit(
        project_id=project_id,
        job_type="separate",
        coro_factory=lambda rep: _run_project_ingest_job(
            project_id,
            source_path,
            stems_dir,
            rep,
            auto_enhance=auto_enhance,
            vocal_style=vocal_style,
            input_type=input_type,
        ),
        initial_message=(
            "Queued for stem separation & quick vocal enhancement"
            if auto_enhance
            else "Queued for stem separation & vocal analysis"
        ),
        require_gpu_lock=True,
        title=display_name,
        auto_enhance=auto_enhance,
    )
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    assert row is not None
    return {
        "project": _row_to_project(row, active_job=job).model_dump(),
        "job": job.model_dump(),
    }


@router.post("/youtube", status_code=201)
async def import_youtube_project(request: Request, payload: YouTubeImportRequest) -> dict[str, Any]:
    """Import a song directly from a YouTube URL, then separate stems and analyze vocals."""
    try:
        canonical_url, video_id = validate_youtube_url(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if await request.is_disconnected():
        raise HTTPException(status_code=499, detail="Client closed request")

    settings = get_settings()
    project_id = uuid.uuid4().hex[:10]
    project_dir = settings.projects_dir / project_id
    stems_dir = project_dir / "stems"
    project_dir.mkdir(parents=True, exist_ok=True)
    stems_dir.mkdir(parents=True, exist_ok=True)

    initial_name = (
        payload.name.strip()[:100]
        if payload.name and payload.name.strip()
        else f"YouTube ({video_id})"
    )
    placeholder_source = project_dir / "source.wav"
    now = utc_now_iso()
    await execute_write(
        """
        INSERT INTO projects (
            id, name, original_filename, source_hash, source_path,
            duration_sec, sample_rate, total_samples, status, created_at
        ) VALUES (?, ?, ?, ?, ?, 0.0, ?, 0, 'pending', ?)
        """,
        (
            project_id,
            initial_name,
            f"{video_id}.wav",
            f"pending-{project_id}",
            str(placeholder_source),
            settings.sample_rate,
            now,
        ),
    )

    runner = get_job_runner()
    job: JobOut = await runner.submit(
        project_id=project_id,
        job_type="import_youtube",
        coro_factory=lambda rep: _run_youtube_ingest_job(
            project_id,
            canonical_url,
            payload.name,
            project_dir,
            stems_dir,
            rep,
            auto_enhance=payload.auto_enhance,
            vocal_style=payload.vocal_style,
            input_type=payload.input_type,
        ),
        initial_message=(
            "Queued for YouTube download & quick vocal enhancement"
            if payload.auto_enhance
            else "Queued for YouTube audio download"
        ),
        require_gpu_lock=True,
        title=initial_name,
        auto_enhance=payload.auto_enhance,
    )
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    assert row is not None
    return {
        "project": _row_to_project(row, active_job=job).model_dump(),
        "job": job.model_dump(),
    }


@router.get("/{project_id}", response_model=ProjectDetailOut)
async def get_project(project_id: str) -> ProjectDetailOut:
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    seg_rows = await fetch_all(
        "SELECT * FROM segments WHERE project_id = ? ORDER BY idx ASC",
        (project_id,),
    )
    render_rows = await fetch_all(
        "SELECT * FROM renders WHERE project_id = ? ORDER BY created_at DESC",
        (project_id,),
    )
    segments = [row_to_segment(s) for s in seg_rows]
    renders = [row_to_render(r) for r in render_rows]
    active_job = await get_job_runner().get_active_job_for_project(project_id)
    base = _row_to_project(
        row,
        latest_render=renders[0] if renders else None,
        active_job=active_job,
    )
    return ProjectDetailOut(**base.model_dump(), segments=segments, renders=renders)


@router.delete("/{project_id}", status_code=204)
async def delete_project(project_id: str) -> None:
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    runner = get_job_runner()
    await runner.cancel_project_jobs(project_id)
    await execute_write("DELETE FROM projects WHERE id = ?", (project_id,))
    # Re-cancel in case a render/remix submit raced between the initial cancel and DELETE.
    await runner.cancel_project_jobs(project_id)
    project_dir = get_settings().projects_dir / project_id
    pending = await runner.wait_for_project_tasks(project_id, timeout=2.0)
    if not pending:
        if project_dir.exists():
            shutil.rmtree(project_dir, ignore_errors=True)
    else:
        async def _deferred_rmtree(tasks: list[asyncio.Task[None]], target: Path) -> None:
            await asyncio.gather(*tasks, return_exceptions=True)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)

        cleanup_task = asyncio.create_task(_deferred_rmtree(pending, project_dir))
        _CLEANUP_TASKS.add(cleanup_task)
        cleanup_task.add_done_callback(_CLEANUP_TASKS.discard)


@router.post("/{project_id}/reanalyze", response_model=ProjectDetailOut)
async def reanalyze_project(project_id: str) -> ProjectDetailOut:
    """Re-run vocal F0 & phrase analysis on cached vocals_dry.wav without re-separating stems."""
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    raw_dry = row.get("vocals_dry_path")
    if not raw_dry or not Path(raw_dry).exists():
        raise HTTPException(status_code=409, detail="Cached dry vocals are not available yet.")

    sr = int(row["sample_rate"])
    analysis = await asyncio.to_thread(analyze_vocals, Path(raw_dry), sr)
    seg_dicts = [
        {
            "id": p.id,
            "idx": p.idx,
            "start_sec": p.start_sec,
            "end_sec": p.end_sec,
            "start_sample": p.start_sample,
            "end_sample": p.end_sample,
            "median_f0_hz": p.median_f0_hz,
            "mode": "original",
            "voices": [],
            "stereo_spread": 0.25,
        }
        for p in analysis.phrases
    ]
    await replace_project_segments(project_id, seg_dicts)
    await execute_write(
        "UPDATE projects SET median_f0_hz = ? WHERE id = ?",
        (analysis.median_f0_hz, project_id),
    )
    return await get_project(project_id)


@router.get("/{project_id}/audio/{kind}")
async def get_project_audio(project_id: str, kind: str) -> FileResponse:
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    path_map = {
        "original": row.get("source_path"),
        "vocals": row.get("vocals_dry_path"),
        "instrumental": row.get("instrumental_path"),
    }
    raw_path = path_map.get(kind)
    if not raw_path or not Path(raw_path).exists():
        raise HTTPException(status_code=404, detail=f"Audio '{kind}' not available yet.")
    path = Path(raw_path)
    media_type = "audio/wav" if path.suffix.lower() == ".wav" else "audio/mpeg"
    return FileResponse(path, media_type=media_type)
