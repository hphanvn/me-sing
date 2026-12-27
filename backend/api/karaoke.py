"""FastAPI endpoints for Karaoke Studio track preparation, offline DSP jobs, A/B streaming, and export."""

from __future__ import annotations

import asyncio
import re
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

from backend.audio import validate_youtube_url
from backend.config import get_settings
from backend.db import execute_write, fetch_one, utc_now_iso
from backend.schemas import (
    EnhanceInputType,
    JobStage,
    KaraokeJobSubmitOut,
    ScaleMode,
    TrackPrepareOut,
    VocalStyle,
)
from backend.services import (
    analyze_backing_track,
    normalize_key_name,
    prepare_uploaded_track,
    prepare_youtube_track,
    run_karaoke_enhancement_pipeline,
    run_single_file_enhancement_pipeline,
)
from backend.workers import JobCancelledError, JobReporter, get_job_runner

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
async def prepare_track(request: Request) -> TrackPrepareOut | Response:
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

    if await request.is_disconnected():
        return Response(status_code=499)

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

    if await request.is_disconnected():
        return Response(status_code=499)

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


_ALLOWED_VOCAL_STYLES = {"natural", "studio_pop", "warm_ballad", "acoustic"}
_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _validate_vocal_style(raw: str) -> VocalStyle:
    norm = raw.strip().lower()
    if norm not in _ALLOWED_VOCAL_STYLES:
        allowed = ", ".join(sorted(_ALLOWED_VOCAL_STYLES))
        raise HTTPException(status_code=400, detail=f"vocal_style must be one of: {allowed}.")
    return cast(VocalStyle, norm)


async def _stream_upload_to_staging(upload: UploadFile, ext: str, label: str) -> Path:
    """Stream an UploadFile to disk in 1 MB chunks off the event loop, enforcing MAX_UPLOAD_BYTES."""
    staging_dir = get_settings().karaoke_jobs_dir / "_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged_path = staging_dir / f"{uuid.uuid4().hex}{ext}"
    total = 0
    try:
        fh = await asyncio.to_thread(staged_path.open, "wb")
        try:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"Uploaded {label} exceeds 200 MB limit.")
                await asyncio.to_thread(fh.write, chunk)
        finally:
            await asyncio.to_thread(fh.close)
        if total == 0:
            raise HTTPException(status_code=400, detail=f"Uploaded {label} is empty.")
        return staged_path
    except BaseException:
        staged_path.unlink(missing_ok=True)
        raise


@router.post("/jobs/process", response_model=KaraokeJobSubmitOut, status_code=202)
async def submit_karaoke_job(
    request: Request,
    track_id: Annotated[str, Form()],
    raw_vocal: Annotated[UploadFile, File()],
    latency_offset_ms: Annotated[float, Form()] = 0.0,
    key_override: Annotated[str | None, Form()] = None,
    scale_override: Annotated[str | None, Form()] = None,
    correction_strength: Annotated[float, Form()] = 0.70,
    reverb_amount: Annotated[float, Form()] = 0.25,
    vocal_gain_db: Annotated[float, Form()] = 0.0,
    vocal_style: Annotated[str, Form()] = "natural",
) -> KaraokeJobSubmitOut:
    """Upload raw_vocal.wav and run the offline transparent pitch-correction & studio mix pipeline."""
    track = await fetch_one("SELECT * FROM karaoke_tracks WHERE id = ?", (track_id,))
    if track is None:
        raise HTTPException(status_code=404, detail="Prepared backing track not found.")
    beat_path = Path(str(track["beat_path"]))
    if not beat_path.is_file():
        raise HTTPException(status_code=404, detail="Cached beat.wav file is missing.")

    parsed_style = _validate_vocal_style(vocal_style)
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

    settings = get_settings()
    runner = get_job_runner()
    track_title = str(track["title"])
    tuning_cents = float(track["tuning_offset_cents"])
    upload_ext = Path(raw_vocal.filename or "raw_vocal.wav").suffix.lower() or ".wav"
    if upload_ext not in {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".webm"}:
        upload_ext = ".wav"

    staged_path = await _stream_upload_to_staging(raw_vocal, upload_ext, "raw_vocal audio")
    if await request.is_disconnected():
        staged_path.unlink(missing_ok=True)
        raise HTTPException(status_code=499, detail="Client closed request")

    async def _run_pipeline(reporter: JobReporter) -> dict[str, Any]:
        # Save under the runner-assigned job_id directory
        job_id = reporter.job_id
        job_dir = settings.karaoke_jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        async def _rollback_job_dir() -> None:
            shutil.rmtree(job_dir, ignore_errors=True)

        reporter.add_cancel_rollback(_rollback_job_dir)
        vocal_path = job_dir / f"raw_vocal{upload_ext}"
        try:
            try:
                staged_path.replace(vocal_path)
            finally:
                staged_path.unlink(missing_ok=True)

            loop = asyncio.get_running_loop()

            def _on_progress(stage: JobStage, progress: float, message: str) -> None:
                if reporter.is_cancelled:
                    raise JobCancelledError("Cancelled by user")
                future = asyncio.run_coroutine_threadsafe(
                    reporter.update(stage, progress, message),
                    loop,
                )
                try:
                    future.result(timeout=5.0)
                except JobCancelledError:
                    raise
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
                vocal_style=parsed_style,
                deadband_cents=settings.karaoke_deadband_cents,
                max_shift_cents=settings.karaoke_max_shift_cents,
                target_lufs=settings.karaoke_target_lufs,
                sample_rate=settings.karaoke_sample_rate,
                shifter_backend=settings.pitch_shifter_backend,
                f0_backend=settings.f0_backend,
                denoise_backend=settings.denoise_backend,
                progress_cb=_on_progress,
            )
            reporter.check_cancelled()
        except (asyncio.CancelledError, JobCancelledError):
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except Exception:
            if reporter.is_cancelled:
                shutil.rmtree(job_dir, ignore_errors=True)
            raise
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
                "vocal_style": res.vocal_style,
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
            title=track_title,
            on_cleanup=lambda p=staged_path: p.unlink(missing_ok=True),
        )
    except BaseException:
        staged_path.unlink(missing_ok=True)
        raise
    return KaraokeJobSubmitOut(**job.model_dump(), job_id=job.id)


_ALLOWED_ENHANCE_EXTS = {".m4a", ".mp3", ".wav", ".ogg", ".flac", ".aac", ".webm"}
_KARAOKE_JOB_TYPES = {"karaoke_enhance", "enhance_file"}


@router.post("/jobs/enhance-file", response_model=KaraokeJobSubmitOut, status_code=202)
async def submit_enhance_file_job(
    request: Request,
    file: Annotated[UploadFile, File()],
    input_type: Annotated[str, Form()] = "auto",
    key_override: Annotated[str | None, Form()] = None,
    scale_override: Annotated[str | None, Form()] = None,
    correction_strength: Annotated[float, Form()] = 0.70,
    reverb_amount: Annotated[float, Form()] = 0.25,
    vocal_gain_db: Annotated[float, Form()] = 0.0,
    vocal_style: Annotated[str, Form()] = "natural",
    background_cleanup_strength: Annotated[float, Form()] = 0.50,
) -> KaraokeJobSubmitOut:
    """Upload a pre-recorded file (.m4a/.mp3/.wav/.ogg/.flac) and enhance as vocal-only or mixed song."""
    norm_input_type = input_type.strip().lower()
    if norm_input_type not in ("auto", "vocal_only", "mixed_with_music"):
        raise HTTPException(
            status_code=400,
            detail="input_type must be 'auto', 'vocal_only', or 'mixed_with_music'.",
        )
    if not (0.0 <= background_cleanup_strength <= 1.0):
        raise HTTPException(
            status_code=400,
            detail="background_cleanup_strength must be between 0.0 and 1.0.",
        )

    parsed_style = _validate_vocal_style(vocal_style)
    safe_name = Path(file.filename or "recording.wav").name
    ext = Path(safe_name).suffix.lower()
    if ext not in _ALLOWED_ENHANCE_EXTS:
        allowed_str = ", ".join(sorted(_ALLOWED_ENHANCE_EXTS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Supported: {allowed_str}",
        )

    parsed_key: str | None = None
    if key_override and key_override.strip():
        try:
            parsed_key = normalize_key_name(key_override)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    parsed_scale: ScaleMode | None = None
    if scale_override and scale_override.strip():
        low_scale = scale_override.strip().lower()
        if low_scale not in ("major", "minor"):
            raise HTTPException(status_code=400, detail="scale_override must be 'major' or 'minor'.")
        parsed_scale = cast(ScaleMode, low_scale)

    # Reuse range checks for correction_strength, reverb_amount, vocal_gain_db.
    _validate_process_params(
        latency_offset_ms=0.0,
        correction_strength=correction_strength,
        reverb_amount=reverb_amount,
        vocal_gain_db=vocal_gain_db,
        key_override=None,
        scale_override=None,
        default_key="C",
        default_scale="major",
    )

    settings = get_settings()
    runner = get_job_runner()
    title = Path(safe_name).stem.strip()[:120] or "Enhanced Recording"
    staged_path = await _stream_upload_to_staging(file, ext, "audio file")
    if await request.is_disconnected():
        staged_path.unlink(missing_ok=True)
        raise HTTPException(status_code=499, detail="Client closed request")

    async def _run_enhance(reporter: JobReporter) -> dict[str, Any]:
        job_id = reporter.job_id
        job_dir = settings.karaoke_jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        async def _rollback_job_dir() -> None:
            shutil.rmtree(job_dir, ignore_errors=True)

        reporter.add_cancel_rollback(_rollback_job_dir)
        input_path = job_dir / f"upload{ext}"
        try:
            try:
                staged_path.replace(input_path)
            finally:
                staged_path.unlink(missing_ok=True)

            loop = asyncio.get_running_loop()

            def _on_progress(stage: JobStage, progress: float, message: str) -> None:
                if reporter.is_cancelled:
                    raise JobCancelledError("Cancelled by user")
                future = asyncio.run_coroutine_threadsafe(
                    reporter.update(stage, progress, message),
                    loop,
                )
                try:
                    future.result(timeout=5.0)
                except JobCancelledError:
                    raise
                except (TimeoutError, RuntimeError, OSError):
                    future.cancel()

            res = await asyncio.to_thread(
                run_single_file_enhancement_pipeline,
                input_path=input_path,
                output_dir=job_dir,
                input_type=cast(EnhanceInputType, norm_input_type),
                key_override=parsed_key,
                scale_override=parsed_scale,
                correction_strength=correction_strength,
                reverb_amount=reverb_amount,
                vocal_gain_db=vocal_gain_db,
                vocal_style=parsed_style,
                background_cleanup_strength=background_cleanup_strength,
                deadband_cents=settings.karaoke_deadband_cents,
                max_shift_cents=settings.karaoke_max_shift_cents,
                target_lufs=settings.karaoke_target_lufs,
                sample_rate=settings.karaoke_sample_rate,
                shifter_backend=settings.pitch_shifter_backend,
                f0_backend=settings.f0_backend,
                denoise_backend=settings.denoise_backend,
                mock_ai=settings.mock_ai,
                progress_cb=_on_progress,
            )
            reporter.check_cancelled()
        except (asyncio.CancelledError, JobCancelledError):
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except Exception:
            if reporter.is_cancelled:
                shutil.rmtree(job_dir, ignore_errors=True)
            raise
        return {
            "track_id": f"file_{job_id}",
            "title": title,
            "raw_audio_url": f"/api/jobs/{job_id}/audio/raw",
            "enhanced_audio_url": f"/api/jobs/{job_id}/audio/enhanced",
            "download_url": f"/api/jobs/{job_id}/download",
            "metrics": {
                "duration_sec": res.duration_sec,
                "detected_key": res.detected_key,
                "detected_scale": res.detected_scale,
                "key_used": res.key_used,
                "scale_used": res.scale_used,
                "resolved_mode": res.resolved_mode,
                "separation_backend": res.separation_backend,
                "tuning_offset_cents": res.tuning_offset_cents,
                "correction_strength": res.correction_strength,
                "reverb_amount": res.reverb_amount,
                "vocal_gain_db": res.vocal_gain_db,
                "vocal_style": res.vocal_style,
                "background_cleanup_strength": res.background_cleanup_strength,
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
            project_id=f"file_{uuid.uuid4().hex[:8]}",
            job_type="enhance_file",
            coro_factory=_run_enhance,
            initial_message="Queued for existing recording enhancement...",
            require_gpu_lock=True,
            title=title,
            on_cleanup=lambda p=staged_path: p.unlink(missing_ok=True),
        )
    except BaseException:
        staged_path.unlink(missing_ok=True)
        raise
    return KaraokeJobSubmitOut(**job.model_dump(), job_id=job.id)


@router.get("/jobs/{job_id}/audio/{variant}")
async def stream_karaoke_audio(job_id: str, variant: Literal["raw", "enhanced"]) -> FileResponse:
    job = await get_job_runner().get_job(job_id)
    if job is None or job.job_type not in _KARAOKE_JOB_TYPES:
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
    if job is None or job.job_type not in _KARAOKE_JOB_TYPES:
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
