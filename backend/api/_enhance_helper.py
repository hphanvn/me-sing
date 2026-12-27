"""Shared helper to run Quick Auto-Enhance Existing Voice renders for Studio Projects."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend.config import get_settings
from backend.db import execute_write, fetch_one, utc_now_iso
from backend.schemas import (
    EnhanceProjectRenderRequest,
    JobStage,
    RenderOut,
    VocalStyle,
)
from backend.services import (
    normalize_key_name,
    run_single_file_enhancement_pipeline,
)
from backend.workers import JobCancelledError, JobReporter

logger = logging.getLogger(__name__)

# Keep in lockstep with VOCAL_STYLE_PRESETS in frontend/src/components/karaoke/StudioControls.tsx.
STYLE_PRESET_DEFAULTS: dict[VocalStyle, tuple[float, float]] = {
    "natural": (0.70, 0.25),
    "studio_pop": (0.82, 0.35),
    "warm_ballad": (0.72, 0.45),
    "acoustic": (0.50, 0.12),
}

STYLE_DISPLAY_NAMES: dict[VocalStyle, str] = {
    "natural": "Natural",
    "studio_pop": "Studio Pop",
    "warm_ballad": "Warm Ballad",
    "acoustic": "Acoustic Raw",
}


def _row_to_render_dict(row: dict[str, Any]) -> dict[str, Any]:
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
    ).model_dump()


def validate_enhance_key_override(key_override: str | None) -> str | None:
    if not key_override or not key_override.strip():
        return None
    try:
        return normalize_key_name(key_override)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def execute_project_enhance_render(
    project_row: dict[str, Any],
    payload: EnhanceProjectRenderRequest,
    reporter: JobReporter,
    *,
    progress_offset: float = 0.0,
    progress_scale: float = 1.0,
) -> dict[str, Any]:
    """Run the 48 kHz voice-preserving enhancer on a project's source audio and save a render row."""
    project_id = str(project_row["id"])
    fresh_row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    row = fresh_row if fresh_row is not None else project_row
    source_raw = row.get("source_path")
    if not source_raw or not Path(str(source_raw)).is_file():
        raise RuntimeError("Project source audio file is missing on disk.")
    source_path = Path(str(source_raw))
    parsed_key = validate_enhance_key_override(payload.key_override)

    # Reuse already-separated project stems for mixed tracks (never for vocal-only stub stems).
    preseparated_stems: tuple[Path, Path] | None = None
    inst_stem_raw = row.get("instrumental_path")
    if inst_stem_raw:
        inst_stem = Path(str(inst_stem_raw))
        vocal_candidates = [
            Path(str(p))
            for p in (row.get("vocals_raw_path"), row.get("vocals_dry_path"))
            if p
        ]
        vocal_stem = next((p for p in vocal_candidates if p.is_file()), None)
        if (
            vocal_stem is not None
            and inst_stem.is_file()
            and not (vocal_stem.parent / ".vocal_only_ingest").exists()
        ):
            preseparated_stems = (vocal_stem, inst_stem)

    effective_vocal_gain_db = 0.0 if payload.input_type == "vocal_only" else payload.vocal_gain_db

    settings = get_settings()
    renders_dir = settings.projects_dir / project_id / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    render_id = uuid.uuid4().hex[:10]
    work_dir = renders_dir / f".tmp_enhance_{render_id}"
    ext = payload.export_format
    output_path = renders_dir / f"enhance_{render_id}.{ext}"
    wav_target = (work_dir / "final_mix.wav") if ext == "wav" else None

    loop = asyncio.get_running_loop()

    def on_progress(stage: JobStage, prog: float, message: str) -> None:
        if reporter.is_cancelled:
            raise JobCancelledError("Cancelled by user")
        scaled = progress_offset + max(0.0, min(1.0, prog)) * 0.96 * progress_scale
        scaled = max(0.0, min(0.99, scaled))
        future = asyncio.run_coroutine_threadsafe(reporter.update(stage, scaled, message), loop)
        try:
            future.result(timeout=5.0)
        except JobCancelledError:
            raise
        except (TimeoutError, RuntimeError, OSError, sqlite3.Error) as exc:
            logger.warning("Enhance progress update failed (%s)", exc)
            future.cancel()

    try:
        res = await asyncio.to_thread(
            run_single_file_enhancement_pipeline,
            input_path=source_path,
            output_dir=work_dir,
            input_type=payload.input_type,
            key_override=parsed_key,
            scale_override=payload.scale_override,
            correction_strength=payload.correction_strength,
            reverb_amount=payload.reverb_amount,
            vocal_gain_db=effective_vocal_gain_db,
            vocal_style=payload.vocal_style,
            background_cleanup_strength=payload.background_cleanup_strength,
            deadband_cents=settings.karaoke_deadband_cents,
            max_shift_cents=settings.karaoke_max_shift_cents,
            target_lufs=settings.karaoke_target_lufs,
            sample_rate=settings.karaoke_sample_rate,
            shifter_backend=settings.pitch_shifter_backend,
            f0_backend=settings.f0_backend,
            denoise_backend=settings.denoise_backend,
            mock_ai=settings.mock_ai,
            export_wav_path=wav_target,
            preseparated_stems=preseparated_stems,
            export_mp3=(ext == "mp3"),
            export_raw_mp3=False,
            progress_cb=on_progress,
        )
        reporter.check_cancelled()
        if ext == "wav":
            if wav_target is None or not wav_target.is_file():
                raise RuntimeError("Lossless WAV export did not produce an output file.")
            src_artifact = wav_target
        else:
            src_artifact = res.final_mix_path
        try:
            await asyncio.to_thread(shutil.copy2, src_artifact, output_path)
            reporter.check_cancelled()
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    style_name = STYLE_DISPLAY_NAMES.get(payload.vocal_style, "Natural")
    label = (payload.label or f"Enhanced · {style_name}").strip()[:100]
    metrics = {
        "duration_sec": res.duration_sec,
        "resolved_mode": res.resolved_mode,
        "separation_backend": res.separation_backend,
        "vocal_style": res.vocal_style,
        "detected_key": res.detected_key,
        "detected_scale": res.detected_scale,
        "key_used": res.key_used,
        "scale_used": res.scale_used,
        "tuning_offset_cents": res.tuning_offset_cents,
        "correction_strength": res.correction_strength,
        "reverb_amount": res.reverb_amount,
        "vocal_gain_db": res.vocal_gain_db,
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
    }
    render_settings = {
        **payload.model_dump(),
        "vocal_gain_db": res.vocal_gain_db,
        "metrics": metrics,
    }
    now = utc_now_iso()
    try:
        await execute_write(
            """
            INSERT INTO renders (
                id, project_id, mode, label, output_path,
                vocal_cache_path, export_format, settings_json, created_at
            ) VALUES (?, ?, 'enhance', ?, ?, '', ?, ?, ?)
            """,
            (
                render_id,
                project_id,
                label,
                str(output_path),
                ext,
                json.dumps(render_settings),
                now,
            ),
        )
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise

    async def _rollback_render() -> None:
        await execute_write("DELETE FROM renders WHERE id = ?", (render_id,))
        output_path.unlink(missing_ok=True)

    reporter.add_cancel_rollback(_rollback_render)
    reporter.check_cancelled()

    row = await fetch_one("SELECT * FROM renders WHERE id = ?", (render_id,))
    assert row is not None
    return {"render": _row_to_render_dict(row)}
