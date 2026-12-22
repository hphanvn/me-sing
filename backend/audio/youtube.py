"""YouTube URL validation and audio download via yt-dlp."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


@dataclass(frozen=True)
class YouTubeDownloadResult:
    audio_path: Path
    title: str
    video_id: str


def validate_youtube_url(raw_url: str) -> tuple[str, str]:
    """Validate and normalize a YouTube video URL, returning (canonical_url, video_id).

    Rejects non-YouTube hosts, unsupported schemes, playlists without video IDs,
    and malformed IDs so arbitrary URLs cannot be passed to yt-dlp.
    """
    url = raw_url.strip()
    if not url:
        raise ValueError("YouTube URL is required.")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("YouTube URL must start with http:// or https://.")

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_YOUTUBE_HOSTS:
        raise ValueError(
            "Only YouTube links (youtube.com, youtu.be, music.youtube.com) are supported."
        )

    video_id: str | None = None
    path_parts = [p for p in parsed.path.split("/") if p]

    if host in ("youtu.be", "www.youtu.be"):
        if path_parts:
            video_id = path_parts[0]
    else:
        if parsed.path.rstrip("/") == "/watch":
            qs = parse_qs(parsed.query)
            video_id = qs.get("v", [None])[0]
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "embed", "live"):
            video_id = path_parts[1]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise ValueError("Could not find a valid YouTube video ID in that link.")

    # INVARIANT: Always canonicalize to a single-video watch URL so yt-dlp never
    # attempts to download full playlists or unvalidated query parameters.
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    return canonical, video_id


def download_youtube_audio(
    raw_url: str,
    output_dir: Path,
) -> YouTubeDownloadResult:
    """Download best-quality audio from a validated YouTube link into output_dir as WAV."""
    canonical_url, video_id = validate_youtube_url(raw_url)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is not installed. Run 'pip install yt-dlp' to enable YouTube import."
        ) from exc

    out_template = str(output_dir / "source.%(ext)s")
    ydl_opts: dict[str, object] = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "outtmpl": out_template,
        "socket_timeout": 30,
        "retries": 2,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "0",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical_url, download=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to download audio from YouTube: {exc}") from exc

    title = (info.get("title") if isinstance(info, dict) else None) or f"YouTube {video_id}"
    wav_path = output_dir / "source.wav"
    if not wav_path.exists():
        # Fall back to any source.* audio file produced by yt-dlp
        candidates = sorted(
            p for p in output_dir.glob("source.*") if p.is_file() and p.suffix.lower() != ".part"
        )
        if not candidates:
            raise RuntimeError("yt-dlp finished but no audio file was produced.")
        wav_path = candidates[0]

    return YouTubeDownloadResult(
        audio_path=wav_path,
        title=str(title).strip()[:100] or f"YouTube {video_id}",
        video_id=video_id,
    )
