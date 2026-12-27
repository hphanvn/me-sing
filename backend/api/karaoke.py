"""FastAPI endpoints for Karaoke Studio track preparation, offline DSP jobs, A/B streaming, and export."""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from backend.audio import validate_youtube_url
from backend.config import get_settings
from backend.db import execute_write, fetch_one, utc_now_iso
from backend.schemas import (
    JobStage,
    KaraokeJobSubmitOut,
    ScaleMode,
    TrackPrepareOut,
)
from backend.services import (
    analyze_backing_track,
    normalize_key_name,
    prepare_uploaded_track,
    prepare_youtube_track,
    run_karaoke_enhancement_pipeline,
)
from backend.workers import JobReporter, get_job_runner

router = APIRouter(prefix="/api", tags=["karaoke"])

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _row_to_track_out(row: dict[str, Any]) -> TrackPrepareOut:
    track_id = str(row["id"])
    return TrackPrepareOut(
        track_id=track_id,
        title=str(row["title"]),
        youtube_id=row.get("youtube_id"),
        source_type=cast(Literal["youtube", "upload"], row["source_type"]),
        duration_sec=float(row["duration_sec"]),
        bpm=float(row["bpm"]),
        detected_key=str(row["detected_key"]),
        detected_scale=cast(ScaleMode, row["detected_scale"]),
        tuning_offset_cents=float(row["tuning_offset_cents"]),
        beat_preview_url=f"/api/tracks/{track_id}/beat",
    )


def _safe_download_filename(title: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", title.strip()).strip("_.")
    base = cleaned[:64] if cleaned else "karaoke"
    return f"{base}_studio_mix.mp3"


async def _upsert_and_return_track(
    *,
    track_id: str,
    source_type: Literal["youtube", "upload"],
    source_key: str,
    title: str,
    youtube_id: str | None,
    beat_path: Path,
) -> TrackPrepareOut:
    existing = await fetch_one("SELECT * FROM karaoke_tracks WHERE id = ?", (track_id,))
    if existing is not None and Path(str(existing["beat_path"])).is_file():
        return _row_to_track_out(existing)

    analysis = await asyncio.to_thread(analyze_backing_track, beat_path)
    now = utc_now_iso()
    await execute_write(
        """
        INSERT INTO karaoke_tracks (
            id, source_type, source_key, title, youtube_id, beat_path,
            duration_sec, bpm, detected_key, detected_scale,
            tuning_offset_cents, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            beat_path = excluded.beat_path,
            duration_sec = excluded.duration_sec,
            bpm = excluded.bpm,
            detected_key = excluded.detected_key,
            detected_scale = excluded.detected_scale,
            tuning_offset_cents = excluded.tuning_offset_cents
        """,
        (
            track_id,
            source_type,
            source_key,
            title,
            youtube_id,
            str(beat_path),
            analysis.duration_sec,
            analysis.bpm,
            analysis.detected_key,
            analysis.detected_scale,
            analysis.tuning_offset_cents,
            now,
        ),
    )
    saved = await fetch_one("SELECT * FROM karaoke_tracks WHERE id = ?", (track_id,))
    assert saved is not None
    return _row_to_track_out(saved)


MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB safety ceiling


@router.post("/tracks/prepare", response_model=TrackPrepareOut)
async def prepare_track(request: Request) -> TrackPrepareOut:
    """Ingest a YouTube karaoke URL or uploaded beat file into a cached 48 kHz 24-bit WAV."""
    settings = get_settings()
    tracks_root = settings.karaoke_tracks_dir
    content_type = (request.headers.get("content-type") or "").lower()

    youtube_url: str | None = None
    upload_name: str | None = None
    upload_bytes: bytes | None = None

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object.")
        raw_url = body.get("youtube_url") or body.get("url")
        if isinstance(raw_url, str) and raw_url.strip():
            youtube_url = raw_url.strip()
    elif "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        raw_url = form.get("youtube_url") or form.get("url")
        if isinstance(raw_url, str) and raw_url.strip():
            youtube_url = raw_url.strip()
        raw_file = form.get("file")
        if raw_file is not None and hasattr(raw_file, "read"):
            upload_file = cast(UploadFile, raw_file)
            upload_name = upload_file.filename or "backing_track.wav"
            upload_bytes = await upload_file.read(MAX_UPLOAD_BYTES + 1)
            if len(upload_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Uploaded backing track exceeds 200 MB limit.")
    else:
        raise HTTPException(
            status_code=400,
            detail="Send JSON {'youtube_url': ...} or multipart form-data with 'youtube_url' or 'file'.",
        )

    if youtube_url and upload_bytes is not None:
        raise HTTPException(status_code=400, detail="Provide either youtube_url or file, not both.")
    if not youtube_url and upload_bytes is None:
        raise HTTPException(status_code=400, detail="Provide a YouTube karaoke URL or upload a backing track.")

    try:
        if youtube_url:
            _, video_id = validate_youtube_url(youtube_url)
            cached_row = await fetch_one("SELECT * FROM karaoke_tracks WHERE id = ?", (f"yt_{video_id}",))
            if cached_row is not None and Path(str(cached_row["beat_path"])).is_file():
                return _row_to_track_out(cached_row)
            prepared = await asyncio.to_thread(prepare_youtube_track, youtube_url, tracks_root)
        else:
            prepared = await asyncio.to_thread(
                prepare_uploaded_track,
                upload_name or "backing_track.wav",
                upload_bytes or b"",
                tracks_root,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502 if youtube_url else 500, detail=str(exc)) from exc

    return await _upsert_and_return_track(
        track_id=prepared.track_id,
        source_type=prepared.source_type,
        source_key=prepared.source_key,
        title=prepared.title,
        youtube_id=prepared.youtube_id,
        beat_path=prepared.beat_path,
    )


@router.get("/tracks/{track_id}", response_model=TrackPrepareOut)
async def get_prepared_track(track_id: str) -> TrackPrepareOut:
    row = await fetch_one("SELECT * FROM karaoke_tracks WHERE id = ?", (track_id,))
    if row is None or not Path(str(row["beat_path"])).is_file():
        raise HTTPException(status_code=404, detail="Prepared backing track not found.")
    return _row_to_track_out(row)


@router.get("/tracks/{track_id}/beat")
async def stream_prepared_beat(track_id: str) -> FileResponse:
    row = await fetch_one("SELECT beat_path, title FROM karaoke_tracks WHERE id = ?", (track_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="Prepared backing track not found.")
    beat_path = Path(str(row["beat_path"]))
    if not beat_path.is_file():
        raise HTTPException(status_code=404, detail="Cached beat.wav is missing on disk.")
    return FileResponse(beat_path, media_type="audio/wav", filename=f"{track_id}_beat.wav")


def _validate_process_params(
    *,
    latency_offset_ms: float,
    correction_strength: float,
    reverb_amount: float,
    vocal_gain_db: float,
    key_override: str | None,
    scale_override: str | None,
    default_key: str,
    default_scale: ScaleMode,
) -> tuple[str, ScaleMode]:
    if not (-250.0 <= latency_offset_ms <= 250.0):
        raise HTTPException(status_code=400, detail="latency_offset_ms must be between -250 and +250 ms.")
    if not (0.0 <= correction_strength <= 1.0):
        raise HTTPException(status_code=400, detail="correction_strength must be between 0.0 and 1.0.")
    if not (0.0 <= reverb_amount <= 1.0):
        raise HTTPException(status_code=400, detail="reverb_amount must be between 0.0 and 1.0.")
    if not (-6.0 <= vocal_gain_db <= 6.0):
        raise HTTPException(status_code=400, detail="vocal_gain_db must be between -6.0 and +6.0 dB.")

    key_used = default_key
    if key_override and key_override.strip():
        try:
            key_used = normalize_key_name(key_override)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    scale_used: ScaleMode = default_scale
    if scale_override and scale_override.strip():
        low = scale_override.strip().lower()
        if low not in ("major", "minor"):
            raise HTTPException(status_code=400, detail="scale_override must be 'major' or 'minor'.")
        scale_used = cast(ScaleMode, low)

    return key_used, scale_used


@router.post("/jobs/process", response_model=KaraokeJobSubmitOut, status_code=202)
async def submit_karaoke_job(
    track_id: Annotated[str, Form()],
    raw_vocal: Annotated[UploadFile, File()],
    latency_offset_ms: Annotated[float, Form()] = 0.0,
    key_override: Annotated[str | None, Form()] = None,
    scale_override: Annotated[str | None, Form()] = None,
    correction_strength: Annotated[float, Form()] = 0.70,
    reverb_amount: Annotated[float, Form()] = 0.25,
    vocal_gain_db: Annotated[float, Form()] = 0.0,
) -> KaraokeJobSubmitOut:
    """Upload raw_vocal.wav and run the offline transparent pitch-correction & studio mix pipeline."""
    track = await fetch_one("SELECT * FROM karaoke_tracks WHERE id = ?", (track_id,))
    if track is None:
        raise HTTPException(status_code=404, detail="Prepared backing track not found.")
    beat_path = Path(str(track["beat_path"]))
    if not beat_path.is_file():
        raise HTTPException(status_code=404, detail="Cached beat.wav file is missing.")

    key_used, scale_used = _validate_process_params(
        latency_offset_ms=latency_offset_ms,
        correction_strength=correction_strength,
        reverb_amount=reverb_amount,
        vocal_gain_db=vocal_gain_db,
        key_override=key_override,
        scale_override=scale_override,
        default_key=str(track["detected_key"]),
        default_scale=cast(ScaleMode, track["detected_scale"]),
    )

    vocal_bytes = await raw_vocal.read(MAX_UPLOAD_BYTES + 1)
    if not vocal_bytes:
        raise HTTPException(status_code=400, detail="Uploaded raw_vocal audio is empty.")
    if len(vocal_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded vocal audio exceeds 200 MB limit.")

    settings = get_settings()
    runner = get_job_runner()
    track_title = str(track["title"])
    tuning_cents = float(track["tuning_offset_cents"])
    upload_ext = Path(raw_vocal.filename or "raw_vocal.wav").suffix.lower() or ".wav"
    if upload_ext not in {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".webm"}:
        upload_ext = ".wav"

    # Stage upload to disk immediately so large vocal buffers are not held in RAM while queued on _gpu_lock.
    staging_dir = settings.karaoke_jobs_dir / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_path = staging_dir / f"{uuid.uuid4().hex}{upload_ext}"
    staged_path.write_bytes(vocal_bytes)
    del vocal_bytes

    async def _run_pipeline(reporter: JobReporter) -> dict[str, Any]:
        # Save under the runner-assigned job_id directory
        job_id = reporter.job_id
        job_dir = settings.karaoke_jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        vocal_path = job_dir / f"raw_vocal{upload_ext}"
        try:
            staged_path.replace(vocal_path)
        finally:
            staged_path.unlink(missing_ok=True)

        loop = asyncio.get_running_loop()

        def _on_progress(stage: JobStage, progress: float, message: str) -> None:
            future = asyncio.run_coroutine_threadsafe(
                reporter.update(stage, progress, message),
                loop,
            )
            try:
                future.result(timeout=5.0)
            except (TimeoutError, RuntimeError, OSError):
                future.cancel()

        res = await asyncio.to_thread(
            run_karaoke_enhancement_pipeline,
            beat_path=beat_path,
            vocal_path=vocal_path,
            output_dir=job_dir,
            key=key_used,
            scale=scale_used,
            tuning_offset_cents=tuning_cents,
            latency_offset_ms=latency_offset_ms,
            correction_strength=correction_strength,
            reverb_amount=reverb_amount,
            vocal_gain_db=vocal_gain_db,
            deadband_cents=settings.karaoke_deadband_cents,
            max_shift_cents=settings.karaoke_max_shift_cents,
            target_lufs=settings.karaoke_target_lufs,
            sample_rate=settings.karaoke_sample_rate,
            shifter_backend=settings.pitch_shifter_backend,
            f0_backend=settings.f0_backend,
            denoise_backend=settings.denoise_backend,
            progress_cb=_on_progress,
        )
        return {
            "track_id": track_id,
            "title": track_title,
            "raw_audio_url": f"/api/jobs/{job_id}/audio/raw",
            "enhanced_audio_url": f"/api/jobs/{job_id}/audio/enhanced",
            "download_url": f"/api/jobs/{job_id}/download",
            "metrics": {
                "duration_sec": res.duration_sec,
                "key_used": res.key_used,
                "scale_used": res.scale_used,
                "tuning_offset_cents": res.tuning_offset_cents,
                "latency_offset_ms": res.latency_offset_ms,
                "correction_strength": res.correction_strength,
                "reverb_amount": res.reverb_amount,
                "vocal_gain_db": res.vocal_gain_db,
                "auto_vocal_gain_db": res.auto_vocal_gain_db,
                "integrated_lufs": res.integrated_lufs,
                "true_peak_dbfs": res.true_peak_dbfs,
                "notes_detected": res.pitch.notes_detected,
                "notes_corrected": res.pitch.notes_corrected,
                "notes_deadband_skipped": res.pitch.notes_deadband_skipped,
                "mean_abs_shift_cents": res.pitch.mean_abs_shift_cents,
                "max_abs_shift_cents": res.pitch.max_abs_shift_cents,
                "f0_backend": res.pitch.f0_backend,
                "shifter_backend": res.pitch.shifter_backend,
                "denoise_backend": res.denoise_backend,
                "fx_backend": res.fx_backend,
            },
        }

    try:
        job = await runner.submit(
            project_id=track_id,
            job_type="karaoke_enhance",
            coro_factory=_run_pipeline,
            initial_message="Queued for transparent vocal enhancement...",
            require_gpu_lock=True,
        )
    except Exception:
        staged_path.unlink(missing_ok=True)
        raise
    return KaraokeJobSubmitOut(**job.model_dump(), job_id=job.id)


@router.get("/jobs/{job_id}/audio/{variant}")
async def stream_karaoke_audio(job_id: str, variant: Literal["raw", "enhanced"]) -> FileResponse:
    job = await get_job_runner().get_job(job_id)
    if job is None or job.job_type != "karaoke_enhance":
        raise HTTPException(status_code=404, detail="Karaoke job not found.")
    if job.status != "done":
        raise HTTPException(status_code=409, detail="Karaoke job is not finished yet.")

    settings = get_settings()
    filename = "raw_mix.mp3" if variant == "raw" else "final_mix.mp3"
    mp3_path = settings.karaoke_jobs_dir / job_id / filename
    if not mp3_path.is_file():
        raise HTTPException(status_code=404, detail=f"{filename} not found on disk.")
    return FileResponse(mp3_path, media_type="audio/mpeg", filename=filename)


@router.get("/jobs/{job_id}/download")
async def download_karaoke_mp3(job_id: str) -> FileResponse:
    job = await get_job_runner().get_job(job_id)
    if job is None or job.job_type != "karaoke_enhance":
        raise HTTPException(status_code=404, detail="Karaoke job not found.")
    if job.status != "done":
        raise HTTPException(status_code=409, detail="Karaoke job is not finished yet.")

    settings = get_settings()
    mp3_path = settings.karaoke_jobs_dir / job_id / "final_mix.mp3"
    if not mp3_path.is_file():
        raise HTTPException(status_code=404, detail="final_mix.mp3 not found on disk.")
    title = str((job.result or {}).get("title") or "karaoke")
    return FileResponse(
        mp3_path,
        media_type="audio/mpeg",
        filename=_safe_download_filename(title),
    )
