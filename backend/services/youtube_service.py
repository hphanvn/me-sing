"""YouTube karaoke track download, upload ingestion, caching, and 48 kHz 24-bit WAV conversion."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from backend.audio import (
    SilentYtdlpLogger,
    format_youtube_download_error,
    is_youtube_cookie_load_error,
    validate_youtube_url,
    ytdlp_cookiefile_copy,
)

# INVARIANT: Karaoke Studio processes tracks and recordings exclusively at 48,000 Hz
# to align sample-for-sample with browser AudioWorklet 48 kHz capture without resampling loss.
KARAOKE_SAMPLE_RATE = 48000
ALLOWED_BEAT_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}


@dataclass(frozen=True)
class PreparedTrackFiles:
    track_id: str
    source_type: Literal["youtube", "upload"]
    source_key: str
    title: str
    youtube_id: str | None
    beat_path: Path


def _ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _write_meta(track_dir: Path, title: str, youtube_id: str | None) -> None:
    meta_path = track_dir / "meta.json"
    meta_path.write_text(
        json.dumps({"title": title, "youtube_id": youtube_id}, ensure_ascii=False),
        encoding="utf-8",
    )


def _read_meta(track_dir: Path, default_title: str) -> str:
    meta_path = track_dir / "meta.json"
    if not meta_path.is_file():
        return default_title
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        title = str(data.get("title", "")).strip()
        return title or default_title
    except (OSError, json.JSONDecodeError, TypeError):
        return default_title


def convert_to_beat_wav_48k24(
    input_path: Path,
    output_path: Path,
    sample_rate: int = KARAOKE_SAMPLE_RATE,
) -> Path:
    """Convert any supported audio file into a clean 48 kHz, 24-bit stereo WAV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as tmpdir:
        tmp_out = Path(tmpdir) / "beat.wav"
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(input_path),
                "-vn",
                "-ar",
                str(sample_rate),
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
                str(tmp_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg conversion to 48 kHz 24-bit WAV failed: {proc.stderr.strip()}"
                )
            tmp_out.replace(output_path)
            return output_path

        # Fallback when ffmpeg is absent (works for WAV/FLAC/OGG supported by libsndfile)
        try:
            data, orig_sr = sf.read(str(input_path), dtype="float32", always_2d=True)
        except (sf.LibsndfileError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                f"ffmpeg is not installed and soundfile cannot decode '{input_path.name}': {exc}"
            ) from exc

        stereo = _ensure_stereo_f32(data)
        if orig_sr != sample_rate and stereo.shape[0] > 0:
            gcd = math.gcd(orig_sr, sample_rate)
            stereo = np.ascontiguousarray(
                resample_poly(stereo, sample_rate // gcd, orig_sr // gcd, axis=0),
                dtype=np.float32,
            )
        clipped = np.clip(stereo, -1.0, 1.0)
        sf.write(str(tmp_out), clipped, sample_rate, subtype="PCM_24")
        tmp_out.replace(output_path)
        return output_path


def prepare_youtube_track(
    raw_url: str,
    tracks_root: Path,
    *,
    cookies_file: Path | None = None,
) -> PreparedTrackFiles:
    """Download, convert, and cache a YouTube karaoke backing track as 48 kHz 24-bit beat.wav."""
    canonical_url, video_id = validate_youtube_url(raw_url)
    track_id = f"yt_{video_id}"
    track_dir = tracks_root / track_id
    beat_path = track_dir / "beat.wav"

    if beat_path.is_file() and beat_path.stat().st_size > 1024:
        return PreparedTrackFiles(
            track_id=track_id,
            source_type="youtube",
            source_key=f"youtube:{video_id}",
            title=_read_meta(track_dir, f"YouTube Karaoke {video_id}"),
            youtube_id=video_id,
            beat_path=beat_path,
        )

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed. Run 'pip install yt-dlp' to download YouTube karaoke tracks."
        ) from exc

    track_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=track_dir) as tmpdir:
        tmp_path = Path(tmpdir)
        out_template = str(tmp_path / "source.%(ext)s")

        def _reject_live(info_dict: dict[str, object], *, incomplete: bool = False) -> str | None:
            del incomplete
            if info_dict.get("is_live"):
                return "Live streams are not supported."
            return None

        ydl_opts: dict[str, object] = {
            "format": "bestaudio/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "outtmpl": out_template,
            "socket_timeout": 30,
            "retries": 2,
            "max_filesize": 200 * 1024 * 1024,
            "match_filter": _reject_live,
            "logger": SilentYtdlpLogger(),
        }
        with ytdlp_cookiefile_copy(cookies_file) as cookiefile:
            if cookiefile:
                ydl_opts["cookiefile"] = cookiefile
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(canonical_url, download=True)
            except Exception as exc:
                has_cookies = bool(cookiefile)
                msg = format_youtube_download_error(exc, has_cookies=has_cookies)
                if is_youtube_cookie_load_error(exc, has_cookies=has_cookies):
                    raise RuntimeError(msg) from None
                raise RuntimeError(msg) from exc

        ignored_exts = {".part", ".ytdl", ".temp"}
        candidates = sorted(
            p for p in tmp_path.glob("source.*") if p.is_file() and p.suffix.lower() not in ignored_exts
        )
        if not candidates:
            raise RuntimeError("yt-dlp completed but produced no audio file.")

        title_raw = info.get("title") if isinstance(info, dict) else None
        title = str(title_raw).strip()[:120] if title_raw else f"YouTube Karaoke {video_id}"
        _write_meta(track_dir, title, video_id)
        convert_to_beat_wav_48k24(candidates[0], beat_path, sample_rate=KARAOKE_SAMPLE_RATE)

    return PreparedTrackFiles(
        track_id=track_id,
        source_type="youtube",
        source_key=f"youtube:{video_id}",
        title=title,
        youtube_id=video_id,
        beat_path=beat_path,
    )


def prepare_uploaded_track(filename: str, content: bytes, tracks_root: Path) -> PreparedTrackFiles:
    """Validate, convert, and cache an uploaded MP3/WAV/M4A/FLAC/OGG backing track."""
    if not content:
        raise ValueError("Uploaded backing track file is empty.")

    safe_name = Path(filename or "backing_track.wav").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_BEAT_EXTS:
        allowed_str = ", ".join(sorted(ALLOWED_BEAT_EXTS))
        raise ValueError(f"Unsupported backing track format '{ext}'. Supported: {allowed_str}")

    digest = hashlib.sha256(content).hexdigest()
    track_id = f"up_{digest[:16]}"
    track_dir = tracks_root / track_id
    beat_path = track_dir / "beat.wav"
    default_title = Path(safe_name).stem.strip()[:120] or "Uploaded Backing Track"

    if beat_path.is_file() and beat_path.stat().st_size > 1024:
        return PreparedTrackFiles(
            track_id=track_id,
            source_type="upload",
            source_key=f"upload:{digest}",
            title=_read_meta(track_dir, default_title),
            youtube_id=None,
            beat_path=beat_path,
        )

    track_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=track_dir) as tmpdir:
        tmp_src = Path(tmpdir) / f"upload{ext}"
        tmp_src.write_bytes(content)
        convert_to_beat_wav_48k24(tmp_src, beat_path, sample_rate=KARAOKE_SAMPLE_RATE)
        _write_meta(track_dir, default_title, None)

    return PreparedTrackFiles(
        track_id=track_id,
        source_type="upload",
        source_key=f"upload:{digest}",
        title=default_title,
        youtube_id=None,
        beat_path=beat_path,
    )
