"""Voice Profile Manager REST endpoints (/api/voices)."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.config import get_settings
from backend.db import execute_write, fetch_all, fetch_one, utc_now_iso
from backend.schemas import DEFAULT_BASELINE_F0, VocalType, VoiceOut, VoiceUpdate

router = APIRouter(prefix="/api/voices", tags=["voices"])


def _row_to_voice(row: dict) -> VoiceOut:
    pth = Path(row["pth_path"]) if row.get("pth_path") else None
    idx = Path(row["index_path"]) if row.get("index_path") else None
    return VoiceOut(
        id=row["id"],
        name=row["name"],
        color=row["color"],
        vocal_type=row["vocal_type"],
        baseline_f0_hz=float(row["baseline_f0_hz"]),
        has_pth=bool(pth and pth.exists()),
        has_index=bool(idx and idx.exists()),
        default_index_rate=float(row["default_index_rate"]),
        default_protect=float(row["default_protect"]),
        default_rms_mix_rate=float(row["default_rms_mix_rate"]),
        created_at=row["created_at"],
    )


@router.get("", response_model=list[VoiceOut])
async def list_voices() -> list[VoiceOut]:
    rows = await fetch_all("SELECT * FROM voices ORDER BY created_at ASC")
    return [_row_to_voice(r) for r in rows]


@router.post("", response_model=VoiceOut, status_code=201)
async def create_voice(
    name: Annotated[str, Form(min_length=1, max_length=80)],
    vocal_type: Annotated[VocalType, Form()] = "male_low",
    color: Annotated[str, Form()] = "#d97757",
    baseline_f0_hz: Annotated[float | None, Form()] = None,
    default_index_rate: Annotated[float, Form(ge=0.0, le=1.0)] = 0.65,
    default_protect: Annotated[float, Form(ge=0.0, le=0.5)] = 0.33,
    default_rms_mix_rate: Annotated[float, Form(ge=0.0, le=1.0)] = 0.25,
    pth_file: Annotated[UploadFile | None, File()] = None,
    index_file: Annotated[UploadFile | None, File()] = None,
) -> VoiceOut:
    settings = get_settings()
    if pth_file is None and not settings.mock_ai:
        raise HTTPException(
            status_code=400,
            detail="A .pth RVC v2 weight file is required when MOCK_AI=false.",
        )

    voice_id = uuid.uuid4().hex[:10]
    voice_dir = settings.voices_dir / voice_id
    voice_dir.mkdir(parents=True, exist_ok=True)

    pth_path = voice_dir / "model.pth"
    if pth_file is not None:
        if pth_file.filename and not pth_file.filename.lower().endswith(".pth"):
            shutil.rmtree(voice_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Weights file must have .pth extension.")
        with pth_path.open("wb") as out:
            shutil.copyfileobj(pth_file.file, out)
    else:
        # In MOCK_AI mode allow instant profile creation with a lightweight stub marker
        pth_path.write_bytes(b"MOCK_RVC_V2_WEIGHTS")

    index_path: Path | None = None
    if index_file is not None and index_file.filename:
        if not index_file.filename.lower().endswith(".index"):
            shutil.rmtree(voice_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Index file must have .index extension.")
        index_path = voice_dir / "model.index"
        with index_path.open("wb") as out:
            shutil.copyfileobj(index_file.file, out)

    f0 = (
        float(baseline_f0_hz)
        if baseline_f0_hz is not None
        else DEFAULT_BASELINE_F0[vocal_type]
    )
    now = utc_now_iso()
    await execute_write(
        """
        INSERT INTO voices (
            id, name, color, vocal_type, baseline_f0_hz,
            pth_path, index_path, default_index_rate,
            default_protect, default_rms_mix_rate, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            voice_id,
            name.strip(),
            color,
            vocal_type,
            f0,
            str(pth_path),
            str(index_path) if index_path else None,
            default_index_rate,
            default_protect,
            default_rms_mix_rate,
            now,
        ),
    )
    row = await fetch_one("SELECT * FROM voices WHERE id = ?", (voice_id,))
    assert row is not None
    return _row_to_voice(row)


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
