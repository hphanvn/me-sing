# VocalStudio — Project Context

- **Stack:** FastAPI + `aiosqlite` + Pydantic v2 (`backend/`), React 18 + Vite + TypeScript + Tailwind v4 + `wavesurfer.js` v7 (`frontend/`), single-command LAN server (`run.py`).
- **Verify command:** `make verify` (runs `scripts/check_boundaries.py`, `ruff check`, `pytest`, `tsc --noEmit`, `vite build`).
- **Run locally:** `.venv/bin/python run.py` (`MOCK_AI=true` by default; `MOCK_AI=false` uses `audio-separator`, `rvc-python`/`rvc-inferpy`/`RVC_CLI_CMD`, `pedalboard`, `pyrubberband`).
- **Boundaries:** Cross-container imports must use Single Front Door `__init__.py` (`backend.audio`, `backend.workers`, `backend.api`); enforced by `scripts/check_boundaries.py`.
- **Audio invariants:** All internal stems/caches are 44,100 Hz float32 equal-length; Duet buffers are pre-allocated zero arrays with `+0.5s` context padding, `60ms` equal-power crossfades, and `1/sqrt(N)` stereo normalization; single-GPU `asyncio.Lock` + sequential VRAM cleanup between stages.
- **Runtime data:** `data/` (gitignored) stores `voices/`, `projects/`, `models/`, and `vocalstudio.db`.
