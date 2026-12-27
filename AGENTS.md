# VocalStudio — Project Context

- **Stack:** FastAPI + `aiosqlite` + Pydantic v2 (`backend/`), React 18 + Vite + TypeScript + Tailwind v4 + `wavesurfer.js` v7 (`frontend/`), single-command LAN server (`run.py`).
- **Verify command:** `make verify` (runs `scripts/check_boundaries.py`, `ruff check`, `pytest`, `tsc --noEmit`, `vite build`).
- **Run locally:** `.venv/bin/python run.py` (`MOCK_AI=true` by default; `MOCK_AI=false` uses `audio-separator`, `rvc-python`/`rvc-inferpy`/`RVC_CLI_CMD`, `pedalboard`, `pyrubberband`).
- **Boundaries:** Cross-container imports must use Single Front Door `__init__.py` (`backend.audio`, `backend.workers`, `backend.api`, `backend.services`); enforced by `scripts/check_boundaries.py`.
- **Audio invariants:** Solo/Duet stems/caches are 44,100 Hz float32 equal-length (Duet buffers: pre-allocated zero arrays, `+0.5s` context padding, `60ms` equal-power crossfades, `1/sqrt(N)` stereo normalization; single-GPU `asyncio.Lock` + sequential VRAM cleanup). Karaoke Studio & Enhance Existing File (`backend.services`, `/karaoke`) run strictly at 48,000 Hz (`swift-f0` F0 -> single-pass Rubber Band R3 `--pitchmap`, pro-vocal chain with 4 style presets, `-14 LUFS` / `-1 dBTP` chunked true-peak scan, 320 kbps CBR MP3).
- **Runtime data:** `data/` (gitignored) stores `voices/`, `projects/`, `models/`, `karaoke_tracks/`, `karaoke_jobs/`, and `vocalstudio.db`.
- **Deploy:** Home server Docker Compose + Cloudflare Tunnel via `docker-compose.prod.yml` and `.github/workflows/deploy-mac.yml` (optional `YTDLP_COOKIES_FILE`), or Cloudflare Containers via `Dockerfile`, `cloudflare/worker.js`, and `wrangler.jsonc` (`standard-1`, `max_instances: 2`, ephemeral disk, 10m idle sleep) at `https://sing.brevist.app`.
