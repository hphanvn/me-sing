"""Studio endpoints: Duet phrase editing, Solo & Duet rendering, Fast Remix, and Render History."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.api._enhance_helper import (
    execute_project_enhance_render,
    validate_enhance_key_override,
)
from backend.api.projects import row_to_render, row_to_segment
from backend.audio import (
    VoiceModelSpec,
    get_audio_engine,
    mix_and_export,
    render_duet_vocal,
    render_solo_vocal,
)
from backend.config import get_settings
from backend.db import (
    execute_write,
    fetch_all,
    fetch_one,
    replace_project_segments,
    utc_now_iso,
)
from backend.schemas import (
    DuetRenderRequest,
    EnhanceProjectRenderRequest,
    JobOut,
    MergeSegmentsRequest,
    RemixRequest,
    SegmentOut,
    SegmentPatch,
    SegmentsBulkReplace,
    SoloRenderRequest,
    SplitSegmentRequest,
)
from backend.workers import JobReporter, get_job_runner

router = APIRouter(prefix="/api/projects/{project_id}", tags=["studio"])


async def _require_ready_project(project_id: str) -> dict[str, Any]:
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    if row["status"] != "ready" or not row.get("vocals_dry_path") or not row.get("instrumental_path"):
        raise HTTPException(status_code=409, detail="Project stems are not ready yet.")
    return row


@router.patch("/segments/{segment_id}", response_model=SegmentOut)
async def patch_segment(project_id: str, segment_id: str, payload: SegmentPatch) -> SegmentOut:
    proj = await _require_ready_project(project_id)
    row = await fetch_one(
        "SELECT * FROM segments WHERE id = ? AND project_id = ?",
        (segment_id, project_id),
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Segment not found.")

    sr = int(proj["sample_rate"])
    total_samples = int(proj["total_samples"])
    start_sec = payload.start_sec if payload.start_sec is not None else float(row["start_sec"])
    end_sec = payload.end_sec if payload.end_sec is not None else float(row["end_sec"])
    if end_sec <= start_sec:
        raise HTTPException(status_code=400, detail="end_sec must be greater than start_sec.")

    start_sample = max(0, min(total_samples, round(start_sec * sr)))
    end_sample = max(start_sample + 1, min(total_samples, round(end_sec * sr)))
    mode = payload.mode if payload.mode is not None else row["mode"]
    voices_json = (
        json.dumps([v.model_dump() for v in payload.voices])
        if payload.voices is not None
        else row["voices_json"]
    )
    spread = payload.stereo_spread if payload.stereo_spread is not None else float(row["stereo_spread"])

    await execute_write(
        """
        UPDATE segments
        SET start_sec = ?, end_sec = ?, start_sample = ?, end_sample = ?,
            mode = ?, voices_json = ?, stereo_spread = ?
        WHERE id = ? AND project_id = ?
        """,
        (start_sec, end_sec, start_sample, end_sample, mode, voices_json, spread, segment_id, project_id),
    )
    updated = await fetch_one("SELECT * FROM segments WHERE id = ?", (segment_id,))
    assert updated is not None
    return row_to_segment(updated)


@router.put("/segments", response_model=list[SegmentOut])
async def bulk_replace_segments(project_id: str, payload: SegmentsBulkReplace) -> list[SegmentOut]:
    proj = await _require_ready_project(project_id)
    sr = int(proj["sample_rate"])
    total_samples = int(proj["total_samples"])

    ordered = sorted(payload.segments, key=lambda s: s.start_sec)
    normalized: list[dict[str, Any]] = []
    for idx, seg in enumerate(ordered):
        s_sample = max(0, min(total_samples, round(seg.start_sec * sr)))
        e_sample = max(s_sample + 1, min(total_samples, round(seg.end_sec * sr)))
        normalized.append(
            {
                "id": seg.id or uuid.uuid4().hex[:10],
                "idx": idx,
                "start_sec": round(s_sample / float(sr), 3),
                "end_sec": round(e_sample / float(sr), 3),
                "start_sample": s_sample,
                "end_sample": e_sample,
                "median_f0_hz": seg.median_f0_hz,
                "mode": seg.mode,
                "voices": [v.model_dump() for v in seg.voices],
                "stereo_spread": seg.stereo_spread,
            }
        )
    await replace_project_segments(project_id, normalized)
    rows = await fetch_all(
        "SELECT * FROM segments WHERE project_id = ? ORDER BY idx ASC",
        (project_id,),
    )
    return [row_to_segment(r) for r in rows]


@router.post("/segments/split", response_model=list[SegmentOut])
async def split_segment_at_playhead(
    project_id: str,
    payload: SplitSegmentRequest,
) -> list[SegmentOut]:
    proj = await _require_ready_project(project_id)
    sr = int(proj["sample_rate"])
    rows = await fetch_all(
        "SELECT * FROM segments WHERE project_id = ? ORDER BY idx ASC",
        (project_id,),
    )
    segments = [row_to_segment(r) for r in rows]
    split_sample = round(payload.split_sec * sr)
    min_piece = int(0.3 * sr)

    target_idx = next(
        (
            i
            for i, s in enumerate(segments)
            if s.start_sample + min_piece < split_sample < s.end_sample - min_piece
        ),
        None,
    )
    if target_idx is None:
        raise HTTPException(
            status_code=400,
            detail="Playhead must be inside an existing phrase (at least 0.3s from its edges).",
        )

    orig = segments[target_idx]
    split_sec_exact = round(split_sample / float(sr), 3)
    left = orig.model_copy(update={"end_sec": split_sec_exact, "end_sample": split_sample})
    right = orig.model_copy(
        update={
            "id": uuid.uuid4().hex[:10],
            "start_sec": split_sec_exact,
            "start_sample": split_sample,
        }
    )
    new_list = [*segments[:target_idx], left, right, *segments[target_idx + 1 :]]
    await replace_project_segments(
        project_id,
        [s.model_dump() for s in new_list],
    )
    updated_rows = await fetch_all(
        "SELECT * FROM segments WHERE project_id = ? ORDER BY idx ASC",
        (project_id,),
    )
    return [row_to_segment(r) for r in updated_rows]


@router.post("/segments/merge", response_model=list[SegmentOut])
async def merge_segments(project_id: str, payload: MergeSegmentsRequest) -> list[SegmentOut]:
    await _require_ready_project(project_id)
    rows = await fetch_all(
        "SELECT * FROM segments WHERE project_id = ? ORDER BY idx ASC",
        (project_id,),
    )
    segments = [row_to_segment(r) for r in rows]
    selected_indices = [i for i, s in enumerate(segments) if s.id in set(payload.segment_ids)]
    if len(selected_indices) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 valid segments to merge.")

    first_i, last_i = min(selected_indices), max(selected_indices)
    first_seg = segments[first_i]
    last_seg = segments[last_i]
    f0_vals = [s.median_f0_hz for s in segments[first_i : last_i + 1] if s.median_f0_hz]
    merged_f0 = round(sum(f0_vals) / len(f0_vals), 1) if f0_vals else first_seg.median_f0_hz

    merged = first_seg.model_copy(
        update={
            "end_sec": last_seg.end_sec,
            "end_sample": last_seg.end_sample,
            "median_f0_hz": merged_f0,
        }
    )
    new_list = [*segments[:first_i], merged, *segments[last_i + 1 :]]
    await replace_project_segments(project_id, [s.model_dump() for s in new_list])
    updated_rows = await fetch_all(
        "SELECT * FROM segments WHERE project_id = ? ORDER BY idx ASC",
        (project_id,),
    )
    return [row_to_segment(r) for r in updated_rows]


@router.post("/render/solo", response_model=JobOut, status_code=202)
async def start_solo_render(project_id: str, payload: SoloRenderRequest) -> JobOut:
    proj = await _require_ready_project(project_id)
    voice = await fetch_one("SELECT * FROM voices WHERE id = ?", (payload.voice_id,))
    if voice is None:
        raise HTTPException(status_code=404, detail="Selected voice profile not found.")
    pth_raw = str(voice.get("pth_path") or "")
    if not get_settings().mock_ai and (not pth_raw or not Path(pth_raw).is_file()):
        raise HTTPException(
            status_code=400,
            detail="This voice profile has a recorded sample only. Upload an RVC v2 .pth file for Solo conversion, or use the Enhance tab.",
        )

    async def _job(reporter: JobReporter) -> dict[str, Any]:
        settings = get_settings()
        project_dir = settings.projects_dir / project_id
        cache_dir = project_dir / "cache"
        renders_dir = project_dir / "renders"

        spec = VoiceModelSpec(
            voice_id=voice["id"],
            pth_path=Path(voice["pth_path"]),
            index_path=Path(voice["index_path"]) if voice.get("index_path") else None,
            pitch_shift=payload.pitch_shift,
            index_rate=payload.index_rate,
            protect=payload.protect,
            rms_mix_rate=payload.rms_mix_rate,
        )
        vocal_cache_path = await render_solo_vocal(
            project_id=project_id,
            vocals_dry_path=Path(proj["vocals_dry_path"]),
            cache_dir=cache_dir,
            voice_spec=spec,
            key_shift=payload.mix.key_shift,
            engine=get_audio_engine(),
            progress_cb=reporter.update,
        )

        await reporter.update("mixing", 0.85, "Applying studio FX and mastering...")
        render_id = uuid.uuid4().hex[:10]
        ext = payload.mix.export_format
        output_path = renders_dir / f"solo_{render_id}.{ext}"
        try:
            await asyncio.to_thread(
                mix_and_export,
                vocal_path=vocal_cache_path,
                instrumental_path=Path(proj["instrumental_path"]),
                output_path=output_path,
                mix=payload.mix,
                sample_rate=int(proj["sample_rate"]),
            )
            reporter.check_cancelled()
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise

        label = (payload.label or f"Solo · {voice['name']} ({payload.pitch_shift:+d} st)").strip()
        render_settings = payload.model_dump()
        now = utc_now_iso()
        try:
            await execute_write(
                """
                INSERT INTO renders (
                    id, project_id, mode, label, output_path,
                    vocal_cache_path, export_format, settings_json, created_at
                ) VALUES (?, ?, 'solo', ?, ?, ?, ?, ?, ?)
                """,
                (
                    render_id,
                    project_id,
                    label,
                    str(output_path),
                    str(vocal_cache_path),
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
        return {"render": row_to_render(row).model_dump()}

    return await get_job_runner().submit(
        project_id=project_id,
        job_type="render_solo",
        coro_factory=_job,
        initial_message="Queued Solo Cover render",
        require_gpu_lock=True,
        title=proj["name"],
    )


@router.post("/render/duet", response_model=JobOut, status_code=202)
async def start_duet_render(project_id: str, payload: DuetRenderRequest) -> JobOut:
    proj = await _require_ready_project(project_id)
    seg_rows = await fetch_all(
        "SELECT * FROM segments WHERE project_id = ? ORDER BY idx ASC",
        (project_id,),
    )
    if not seg_rows:
        raise HTTPException(status_code=400, detail="Project has no phrases to render.")
    segments = [row_to_segment(r) for r in seg_rows]

    voice_rows = await fetch_all("SELECT * FROM voices")
    assigned_voice_ids = {
        a.voice_id
        for s in segments
        if s.mode in ("single", "duet")
        for a in s.voices
    }
    if not get_settings().mock_ai:
        for v in voice_rows:
            if v["id"] in assigned_voice_ids:
                pth_raw = str(v.get("pth_path") or "")
                if not pth_raw or not Path(pth_raw).is_file():
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"Voice profile '{v['name']}' has a recorded sample only. "
                            "Upload an RVC v2 .pth file for Duet conversion."
                        ),
                    )
    voice_lookup = {
        v["id"]: (
            Path(v["pth_path"]) if v.get("pth_path") else Path(),
            Path(v["index_path"]) if v.get("index_path") else None,
            float(v["default_rms_mix_rate"]),
        )
        for v in voice_rows
    }

    async def _job(reporter: JobReporter) -> dict[str, Any]:
        settings = get_settings()
        project_dir = settings.projects_dir / project_id
        cache_dir = project_dir / "cache"
        renders_dir = project_dir / "renders"

        vocal_cache_path = await render_duet_vocal(
            project_id=project_id,
            vocals_dry_path=Path(proj["vocals_dry_path"]),
            cache_dir=cache_dir,
            segments=segments,
            voice_lookup=voice_lookup,
            key_shift=payload.mix.key_shift,
            engine=get_audio_engine(),
            progress_cb=reporter.update,
        )

        await reporter.update("mixing", 0.85, "Applying studio FX and mastering duet...")
        render_id = uuid.uuid4().hex[:10]
        ext = payload.mix.export_format
        output_path = renders_dir / f"duet_{render_id}.{ext}"
        try:
            await asyncio.to_thread(
                mix_and_export,
                vocal_path=vocal_cache_path,
                instrumental_path=Path(proj["instrumental_path"]),
                output_path=output_path,
                mix=payload.mix,
                sample_rate=int(proj["sample_rate"]),
            )
            reporter.check_cancelled()
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise

        label = (payload.label or f"Duet Mix ({len(segments)} phrases)").strip()
        now = utc_now_iso()
        try:
            await execute_write(
                """
                INSERT INTO renders (
                    id, project_id, mode, label, output_path,
                    vocal_cache_path, export_format, settings_json, created_at
                ) VALUES (?, ?, 'duet', ?, ?, ?, ?, ?, ?)
                """,
                (
                    render_id,
                    project_id,
                    label,
                    str(output_path),
                    str(vocal_cache_path),
                    ext,
                    json.dumps(payload.model_dump()),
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
        return {"render": row_to_render(row).model_dump()}

    return await get_job_runner().submit(
        project_id=project_id,
        job_type="render_duet",
        coro_factory=_job,
        initial_message="Queued Duet Mix render",
        require_gpu_lock=True,
        title=proj["name"],
    )


async def _require_enhanceable_project(project_id: str) -> dict[str, Any]:
    row = await fetch_one("SELECT * FROM projects WHERE id = ?", (project_id,))
    if row is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    if row["status"] in ("pending", "processing"):
        raise HTTPException(status_code=409, detail="Project is still processing.")
    source_raw = row.get("source_path")
    if not source_raw or not Path(str(source_raw)).is_file():
        raise HTTPException(status_code=404, detail="Project source audio file is missing on disk.")
    return row


@router.post("/render/enhance", response_model=JobOut, status_code=202)
async def start_enhance_render(project_id: str, payload: EnhanceProjectRenderRequest) -> JobOut:
    """Enhance the existing singer's voice in a project recording without any voice profile."""
    proj = await _require_enhanceable_project(project_id)
    validate_enhance_key_override(payload.key_override)

    return await get_job_runner().submit(
        project_id=project_id,
        job_type="render_enhance",
        coro_factory=lambda rep: execute_project_enhance_render(proj, payload, rep),
        initial_message="Queued studio enhancement of existing vocal",
        require_gpu_lock=True,
        title=proj["name"],
    )


@router.post("/remix", response_model=JobOut, status_code=202)
async def fast_remix_render(project_id: str, payload: RemixRequest) -> JobOut:
    """Re-run only the studio FX & mixer stage (<3s) using the cached converted vocal."""
    proj = await _require_ready_project(project_id)
    source_render = await fetch_one(
        "SELECT * FROM renders WHERE id = ? AND project_id = ?",
        (payload.render_id, project_id),
    )
    if source_render is None:
        raise HTTPException(status_code=404, detail="Source render not found.")
    if source_render["mode"] == "enhance":
        raise HTTPException(
            status_code=400,
            detail="Use the Enhance tab to adjust vocal style, pitch, or reverb on enhanced recordings.",
        )
    vocal_cache_path = Path(source_render["vocal_cache_path"])
    if not vocal_cache_path.exists():
        raise HTTPException(status_code=409, detail="Cached vocal stem is missing; re-render first.")

    prev_settings = json.loads(source_render["settings_json"])
    prev_key = int(prev_settings.get("mix", {}).get("key_shift", 0))
    extra_key_delta = payload.mix.key_shift - prev_key

    async def _job(reporter: JobReporter) -> dict[str, Any]:
        await reporter.update("mixing", 0.45, "Fast-remixing cached vocals with new FX...")
        settings = get_settings()
        renders_dir = settings.projects_dir / project_id / "renders"
        render_id = uuid.uuid4().hex[:10]
        ext = payload.mix.export_format
        output_path = renders_dir / f"{source_render['mode']}_remix_{render_id}.{ext}"

        try:
            await asyncio.to_thread(
                mix_and_export,
                vocal_path=vocal_cache_path,
                instrumental_path=Path(proj["instrumental_path"]),
                output_path=output_path,
                mix=payload.mix,
                vocal_extra_key_shift=extra_key_delta,
                sample_rate=int(proj["sample_rate"]),
            )
            reporter.check_cancelled()
        except BaseException:
            output_path.unlink(missing_ok=True)
            raise

        new_settings = {**prev_settings, "mix": payload.mix.model_dump()}
        label = (payload.label or f"{source_render['label']} · Remix").strip()[:100]
        now = utc_now_iso()
        try:
            await execute_write(
                """
                INSERT INTO renders (
                    id, project_id, mode, label, output_path,
                    vocal_cache_path, export_format, settings_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    render_id,
                    project_id,
                    source_render["mode"],
                    label,
                    str(output_path),
                    str(vocal_cache_path),
                    ext,
                    json.dumps(new_settings),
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
        return {"render": row_to_render(row).model_dump()}

    return await get_job_runner().submit(
        project_id=project_id,
        job_type="remix",
        coro_factory=_job,
        initial_message="Starting fast FX remix",
        require_gpu_lock=False,
        title=proj["name"],
    )


@router.get("/renders/{render_id}/audio")
async def stream_render_audio(project_id: str, render_id: str) -> FileResponse:
    row = await fetch_one(
        "SELECT * FROM renders WHERE id = ? AND project_id = ?",
        (render_id, project_id),
    )
    if row is None or not Path(row["output_path"]).exists():
        raise HTTPException(status_code=404, detail="Render audio not found.")
    path = Path(row["output_path"])
    media_type = "audio/wav" if row["export_format"] == "wav" else "audio/mpeg"
    return FileResponse(path, media_type=media_type)


@router.get("/renders/{render_id}/download")
async def download_render_audio(project_id: str, render_id: str) -> FileResponse:
    row = await fetch_one(
        "SELECT * FROM renders WHERE id = ? AND project_id = ?",
        (render_id, project_id),
    )
    if row is None or not Path(row["output_path"]).exists():
        raise HTTPException(status_code=404, detail="Render audio not found.")
    path = Path(row["output_path"])
    safe_label = "".join(c if c.isalnum() or c in "-_ " else "_" for c in row["label"]).strip()
    filename = f"{safe_label or render_id}.{row['export_format']}"
    media_type = "audio/wav" if row["export_format"] == "wav" else "audio/mpeg"
    return FileResponse(path, media_type=media_type, filename=filename)


@router.delete("/renders/{render_id}", status_code=204)
async def delete_render(project_id: str, render_id: str) -> None:
    row = await fetch_one(
        "SELECT * FROM renders WHERE id = ? AND project_id = ?",
        (render_id, project_id),
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Render not found.")
    await execute_write("DELETE FROM renders WHERE id = ?", (render_id,))
    out_path = Path(row["output_path"])
    if out_path.exists():
        out_path.unlink(missing_ok=True)
