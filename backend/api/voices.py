"""Voice Profile Manager REST endpoints (/api/voices)."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.config import get_settings
from backend.db import execute_write, fetch_all, fetch_one, utc_now_iso
from backend.schemas import (
    DEFAULT_BASELINE_F0,
    VocalType,
    VoiceOut,
    VoiceSampleAnalysisOut,
    VoiceUpdate,
)
from backend.services import prepare_and_analyze_voice_sample

router = APIRouter(prefix="/api/voices", tags=["voices"])

_ALLOWED_SAMPLE_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"}
_MAX_SAMPLE_BYTES = 50 * 1024 * 1024
_MAX_MODEL_BYTES = 200 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _row_to_voice(row: dict) -> VoiceOut:
    raw_pth = row.get("pth_path") or ""
    pth = Path(raw_pth) if raw_pth else None
    raw_idx = row.get("index_path") or ""
    idx = Path(raw_idx) if raw_idx else None
    raw_sample = row.get("sample_path") or ""
    sample = Path(raw_sample) if raw_sample else None
    has_sample = bool(sample and sample.is_file())
    voice_id = str(row["id"])
    dur_raw = row.get("sample_duration_sec")
    return VoiceOut(
        id=voice_id,
        name=row["name"],
        color=row["color"],
        vocal_type=row["vocal_type"],
        baseline_f0_hz=float(row["baseline_f0_hz"]),
        has_pth=bool(pth and pth.is_file()),
        has_index=bool(idx and idx.is_file()),
        has_sample=has_sample,
        sample_audio_url=f"/api/voices/{voice_id}/sample" if has_sample else None,
        sample_duration_sec=float(dur_raw) if (has_sample and dur_raw is not None) else None,
        default_index_rate=float(row["default_index_rate"]),
        default_protect=float(row["default_protect"]),
        default_rms_mix_rate=float(row["default_rms_mix_rate"]),
        created_at=row["created_at"],
    )


async def _stream_upload_bounded(
    upload: UploadFile,
    dest: Path,
    max_bytes: int,
    label: str,
) -> None:
    total = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded {label} exceeds {max_bytes // (1024 * 1024)} MB limit.",
                    )
                await asyncio.to_thread(out.write, chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Uploaded {label} is empty.")


def _validate_sample_ext(filename: str | None) -> str:
    if not filename or not filename.strip():
        raise HTTPException(status_code=400, detail="Voice sample filename is required.")
    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_SAMPLE_EXTS:
        allowed = ", ".join(sorted(_ALLOWED_SAMPLE_EXTS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported voice sample format '{ext}'. Allowed: {allowed}.",
        )
    return ext


@router.get("", response_model=list[VoiceOut])
async def list_voices() -> list[VoiceOut]:
    rows = await fetch_all("SELECT * FROM voices ORDER BY created_at ASC")
    return [_row_to_voice(r) for r in rows]


@router.post("/analyze-sample", response_model=VoiceSampleAnalysisOut)
async def analyze_voice_sample(
    sample_file: Annotated[UploadFile, File()],
) -> VoiceSampleAnalysisOut:
    """Analyze a recorded or uploaded voice sample and return detected F0 and vocal range."""
    ext = _validate_sample_ext(sample_file.filename)
    settings = get_settings()
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_path = Path(tmpdir) / f"upload{ext}"
        await _stream_upload_bounded(sample_file, raw_path, _MAX_SAMPLE_BYTES, "voice sample")
        try:
            analysis = await asyncio.to_thread(
                prepare_and_analyze_voice_sample,
                raw_path,
                None,
                f0_backend=settings.f0_backend,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
    return VoiceSampleAnalysisOut(
        baseline_f0_hz=analysis.baseline_f0_hz,
        vocal_type=analysis.vocal_type,
        duration_sec=analysis.duration_sec,
        voiced_ratio=analysis.voiced_ratio,
        f0_backend=analysis.f0_backend,
    )


@router.post("", response_model=VoiceOut, status_code=201)
async def create_voice(
    name: Annotated[str, Form(min_length=1, max_length=80)],
    vocal_type: Annotated[VocalType, Form()] = "male_low",
    color: Annotated[str, Form(pattern=r"^#[0-9a-fA-F]{6}$")] = "#d97757",
    baseline_f0_hz: Annotated[float | None, Form(ge=60.0, le=600.0)] = None,
    default_index_rate: Annotated[float, Form(ge=0.0, le=1.0)] = 0.65,
    default_protect: Annotated[float, Form(ge=0.0, le=0.5)] = 0.33,
    default_rms_mix_rate: Annotated[float, Form(ge=0.0, le=1.0)] = 0.25,
    auto_detect_pitch: Annotated[bool, Form()] = False,
    pth_file: Annotated[UploadFile | None, File()] = None,
    index_file: Annotated[UploadFile | None, File()] = None,
    sample_file: Annotated[UploadFile | None, File()] = None,
) -> VoiceOut:
    cleaned_name = name.strip()
    if not cleaned_name:
        raise HTTPException(status_code=400, detail="Voice profile name must not be blank.")

    settings = get_settings()
    has_sample_upload = bool(sample_file is not None and sample_file.filename)
    has_pth_upload = bool(pth_file is not None and pth_file.filename)
    if not has_pth_upload and not has_sample_upload and not settings.mock_ai:
        raise HTTPException(
            status_code=400,
            detail="Upload a .pth RVC v2 file or record/upload a voice sample when MOCK_AI=false.",
        )

    if has_pth_upload and pth_file is not None and not pth_file.filename.lower().endswith(".pth"):
        raise HTTPException(status_code=400, detail="Weights file must have .pth extension.")
    if index_file is not None and index_file.filename and not index_file.filename.lower().endswith(".index"):
        raise HTTPException(status_code=400, detail="Index file must have .index extension.")
    sample_ext = _validate_sample_ext(sample_file.filename) if (has_sample_upload and sample_file is not None) else ""

    voice_id = uuid.uuid4().hex[:10]
    voice_dir = settings.voices_dir / voice_id
    voice_dir.mkdir(parents=True, exist_ok=True)

    pth_str = ""
    index_path: Path | None = None
    sample_path: Path | None = None
    sample_duration_sec: float | None = None
    final_vocal_type: VocalType = vocal_type
    final_f0 = (
        float(baseline_f0_hz)
        if baseline_f0_hz is not None
        else DEFAULT_BASELINE_F0[vocal_type]
    )

    try:
        if has_pth_upload and pth_file is not None:
            pth_path = voice_dir / "model.pth"
            await _stream_upload_bounded(pth_file, pth_path, _MAX_MODEL_BYTES, "weights file")
            pth_str = str(pth_path)
        elif settings.mock_ai:
            # In MOCK_AI mode allow instant profile creation with a lightweight stub marker
            pth_path = voice_dir / "model.pth"
            pth_path.write_bytes(b"MOCK_RVC_V2_WEIGHTS")
            pth_str = str(pth_path)

        if index_file is not None and index_file.filename:
            index_path = voice_dir / "model.index"
            await _stream_upload_bounded(index_file, index_path, _MAX_MODEL_BYTES, "index file")

        if has_sample_upload and sample_file is not None:
            raw_sample_path = voice_dir / f"sample_upload{sample_ext}"
            sample_path = voice_dir / "sample.wav"
            try:
                await _stream_upload_bounded(
                    sample_file,
                    raw_sample_path,
                    _MAX_SAMPLE_BYTES,
                    "voice sample",
                )
                analysis = await asyncio.to_thread(
                    prepare_and_analyze_voice_sample,
                    raw_sample_path,
                    sample_path,
                    f0_backend=settings.f0_backend,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            finally:
                raw_sample_path.unlink(missing_ok=True)
            sample_duration_sec = analysis.duration_sec
            if analysis.voiced_ratio >= 0.05 and (baseline_f0_hz is None or auto_detect_pitch):
                final_f0 = analysis.baseline_f0_hz
                final_vocal_type = analysis.vocal_type

        now = utc_now_iso()
        await execute_write(
            """
            INSERT INTO voices (
                id, name, color, vocal_type, baseline_f0_hz,
                pth_path, index_path, default_index_rate,
                default_protect, default_rms_mix_rate,
                sample_path, sample_duration_sec, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                voice_id,
                cleaned_name,
                color,
                final_vocal_type,
                final_f0,
                pth_str,
                str(index_path) if index_path else None,
                default_index_rate,
                default_protect,
                default_rms_mix_rate,
                str(sample_path) if sample_path else None,
                sample_duration_sec,
                now,
            ),
        )
    except Exception:
        shutil.rmtree(voice_dir, ignore_errors=True)
        raise

    row = await fetch_one("SELECT * FROM voices WHERE id = ?", (voice_id,))
    assert row is not None
    return _row_to_voice(row)


@router.get("/{voice_id}/sample")
async def stream_voice_sample(voice_id: str) -> FileResponse:
    row = await fetch_one("SELECT sample_path FROM voices WHERE id = ?", (voice_id,))
    if row is None or not row.get("sample_path"):
        raise HTTPException(status_code=404, detail="Voice sample not found.")
    sample_path = Path(str(row["sample_path"]))
    if not sample_path.is_file():
        raise HTTPException(status_code=404, detail="Voice sample file missing on disk.")
    return FileResponse(sample_path, media_type="audio/wav")


@router.patch("/{voice_id}", response_model=VoiceOut)
async def update_voice(voice_id: str, payload: VoiceUpdate) -> VoiceOut:
    existing = await fetch_one("SELECT * FROM voices WHERE id = ?", (voice_id,))
    if existing is None:
        raise HTTPException(status_code=404, detail="Voice profile not found.")

    updates = payload.model_dump(exclude_unset=True)
    if not updates:
        return _row_to_voice(existing)

    fields = ", ".join(f"{col} = ?" for col in updates)
    values = [*updates.values(), voice_id]
    await execute_write(f"UPDATE voices SET {fields} WHERE id = ?", tuple(values))
    updated = await fetch_one("SELECT * FROM voices WHERE id = ?", (voice_id,))
    assert updated is not None
    return _row_to_voice(updated)


@router.delete("/{voice_id}", status_code=204)
async def delete_voice(voice_id: str) -> None:
    existing = await fetch_one("SELECT * FROM voices WHERE id = ?", (voice_id,))
    if existing is None:
        raise HTTPException(status_code=404, detail="Voice profile not found.")
    await execute_write("DELETE FROM voices WHERE id = ?", (voice_id,))
    voice_dir = get_settings().voices_dir / voice_id
    if voice_dir.exists():
        shutil.rmtree(voice_dir, ignore_errors=True)
