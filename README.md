# VocalStudio

Personal, offline-first AI Solo & Duet singing studio powered by **BS-RoFormer / Mel-Band RoFormer**, **RVC v2 (RMVPE)**, built-in **Studio FX** (with optional Spotify `pedalboard` plugin), and **wavesurfer.js v7** — served as a mobile-friendly PWA over local Wi-Fi/LAN.

## Highlights
- **Dual-Mode Studio on One Song:**
  - **Solo Mode (Đơn ca):** 1-tap voice selection, F0 auto-pitch suggestion, optional key transpose, and seamless continuous vocal conversion.
  - **Duet / Multi-Voice Mode (Song ca):** Interactive `wavesurfer.js` v7 waveform with auto-detected singing phrases, Quick Duet Helpers (*Fill All*, *Alternate A/B*, *Split at Playhead*, *Merge Selected*), and stereo *Duet Blend* choruses.
- **Song Upload & YouTube Import:** Upload `.mp3`, `.wav`, `.flac`, `.m4a` files or paste a YouTube link (`yt-dlp`). Stems are separated once and cached per project.
- **Studio FX & Fast Remix (<3s):** Built-in NumPy/SciPy high-pass, compressor, stereo reverb, `-1 dBTP` limiter (plus optional Spotify `pedalboard` backend), and `pyrubberband` key shift — tweak FX without re-running RVC.
- **Bilingual & Installable PWA:** Instant `EN / VI` toggle, Day/Dark themes, and *Add to Home Screen* on iPhone/Android over LAN.

---

## 1. Prerequisites
- **Python 3.10–3.12** & **Node.js 20+**
- **FFmpeg** (external CLI for MP3/M4A decoding & 320 kbps export)
- **RubberBand CLI** (external CLI invoked by `pyrubberband` for master key shift)

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1 rubberband-cli

# macOS (Homebrew)
brew install ffmpeg libsndfile rubberband
```

---

## 2. Quickstart (Instant Mock Mode or Production GPU)

```bash
# 1. Create virtualenv & install permissive core dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Build the React PWA frontend
cd frontend && npm install && npm run build && cd ..

# 3. Copy environment template (defaults to MOCK_AI=true for instant testing)
cp .env.example .env

# 4. Launch VocalStudio on LAN (0.0.0.0:8000)
python run.py
```

`run.py` prints both your local URL (`http://127.0.0.1:8000`) and your Wi-Fi LAN URL (`http://192.168.x.x:8000`). Open the LAN URL on your phone and tap **Share → Add to Home Screen** (iOS) or **Install App** (Android).

---

## 3. Enabling Real AI Models (6–8 GB VRAM CUDA / MPS / CPU)

1. Install PyTorch for your GPU (see [pytorch.org](https://pytorch.org/get-started/locally/) for your CUDA version) plus stem separation and RVC v2:
   ```bash
   # Stem separation (BS-RoFormer + UVR De-Reverb)
   pip install "audio-separator[gpu]"   # or audio-separator[cpu]

   # RVC v2 inference (Option A: in-process Python package)
   pip install rvc-python

   # Optional: Spotify pedalboard Studio FX backend (GPLv3 — see License section)
   # pip install pedalboard
   ```
   > **Using Applio in a separate venv?** Leave `rvc-python` uninstalled and set `RVC_CLI_CMD` in `.env` to invoke your Applio CLI using placeholders `{input} {output} {pth} {index} {pitch} {index_rate} {protect} {rms_mix_rate} {f0_method} {device}`.
2. Set `MOCK_AI=false` in `.env`.
3. Separation weights (`model_bs_roformer_ep_317_sdr_12.9755.ckpt` and `UVR-DeEcho-DeReverb.pth`) auto-download into `data/models/` on first run. Models are unloaded sequentially with `gc.collect()` + `torch.cuda.empty_cache()` between stages to fit cleanly on 6–8 GB GPUs.

---

## 4. Importing Applio-Trained Voices (`.pth` + `.index`)

1. In Applio, export or locate your trained RVC v2 model inside `logs/<model_name>/`:
   - Weights file: `<model_name>.pth` (required)
   - Index file: `added_IVF..._v2.index` (optional, improves timbre similarity)
2. Open **Voices (`/voices`)** in VocalStudio → **Add Voice Profile**:
   - Name your profile (e.g., *My Voice*, *Wife*) and pick a badge color for the Duet timeline.
   - Choose a **Vocal Type** (auto-fills `baseline_f0_hz` for Smart Pitch suggestions):
     - `Male Low`: ~115–125 Hz · `Male High`: ~145 Hz
     - `Female Low`: ~200 Hz · `Female High`: ~230–245 Hz
   - Upload the `.pth` and optional `.index` file and save.

---

## 5. Development & Verification

```bash
make verify   # Runs boundary check, ruff lint, pytest suite, TypeScript check & Vite build
```

---

## 6. License & Third-Party Notices

- **VocalStudio source code** is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
- **Default dependencies** in `requirements.txt` and `frontend/package.json` use permissive or dynamically linked LGPL licenses (`MIT`, `BSD-3-Clause`, `ISC`, `Apache-2.0`, `Unlicense`, `LGPL-2.1`). No third-party model weights or copyrighted audio are bundled in this repository.
- **External CLI tools (`ffmpeg`, `rubberband-cli`)** are not bundled or linked; they are invoked only as separate OS subprocesses when installed on the host.
- **Optional `pedalboard` FX plugin** is licensed under **GPLv3** and is **not** installed by default. VocalStudio includes a native Apache-2.0 NumPy/SciPy studio FX chain so you can keep the stack 100% permissive; if you opt in to installing `pedalboard`, note that any combined redistribution including `pedalboard` must comply with GPLv3 (which is compatible with Apache-2.0).
- **Responsible Personal Use:** VocalStudio is intended for personal, offline use with audio tracks and voice models you own or have explicit permission to use. Users are responsible for complying with applicable copyright laws and third-party terms of service (including YouTube's Terms of Service) when importing audio.