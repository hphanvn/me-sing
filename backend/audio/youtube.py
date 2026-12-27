"""YouTube URL validation and audio download via yt-dlp."""

from __future__ import annotations

import http.cookiejar
import logging
import math
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from backend.config import get_settings

logger = logging.getLogger(__name__)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_NETSCAPE_HEADER_RE = re.compile(r"^#( Netscape)? HTTP Cookie File")
_COOKIE_EXPIRES_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
_NEWLINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")
_FORBIDDEN_COOKIE_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\x85\u2028\u2029]")
_COOKIE_DOMAIN_RE = re.compile(r"^\.?[A-Za-z0-9][A-Za-z0-9.-]*$")
_MAX_COOKIES_FILE_BYTES = 2 * 1024 * 1024
_HTTPONLY_PREFIX = "#HttpOnly_"
_BOT_GATE_MARKERS = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you\u2019re not a bot",
    "login_required",
)
_COOKIE_LOAD_ERROR_MARKERS = (
    "invalid netscape format cookies file",
    "does not look like a netscape format cookies file",
    "cookies file must be netscape",
    "failed to load cookies",
    "codec can't decode byte",
)
_INVALID_COOKIES_MSG = (
    "The configured YTDLP_COOKIES_FILE is invalid or unreadable (expected a Netscape "
    "cookies.txt file). Export a fresh Netscape cookies.txt or upload an MP3/WAV/M4A "
    "backing track instead."
)

ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


class SilentYtdlpLogger:
    """No-op yt-dlp logger preventing raw cookie lines or paths from leaking to stderr."""

    def debug(self, _msg: str) -> None:
        return None

    def warning(self, _msg: str) -> None:
        return None

    def error(self, _msg: str) -> None:
        return None


@dataclass(frozen=True)
class YouTubeDownloadResult:
    audio_path: Path
    title: str
    video_id: str


def _validate_and_normalize_netscape_cookies(raw_text: str) -> str:
    """Validate Netscape cookies.txt rows before passing to yt-dlp.

    Never include raw lines or field values in raised exception messages.
    """
    if "\x00" in raw_text:
        raise ValueError("invalid")

    lines = _NEWLINE_SPLIT_RE.split(raw_text)
    if not lines:
        raise ValueError("empty")

    header = lines[0].removeprefix("\ufeff")
    if not _NETSCAPE_HEADER_RE.match(header):
        raise ValueError("bad header")

    clean_lines = ["# Netscape HTTP Cookie File"]
    for line in lines[1:]:
        if line.startswith(_HTTPONLY_PREFIX):
            prefix, body = _HTTPONLY_PREFIX, line[len(_HTTPONLY_PREFIX) :]
        else:
            stripped = line.lstrip(" \t")
            if not stripped:
                continue
            if stripped.startswith(_HTTPONLY_PREFIX):
                raise ValueError("invalid row")
            if stripped.startswith("#"):
                continue
            prefix, body = "", line

        if _FORBIDDEN_COOKIE_CHARS_RE.search(body):
            raise ValueError("invalid row")
        fields = body.split("\t")
        if len(fields) != 7:
            raise ValueError("invalid row")
        domain = fields[0]
        if _COOKIE_DOMAIN_RE.fullmatch(domain) is None:
            raise ValueError("invalid row")
        if fields[1] not in ("TRUE", "FALSE") or fields[3] not in ("TRUE", "FALSE"):
            raise ValueError("invalid row")
        expires = fields[4]
        if expires:
            if _COOKIE_EXPIRES_RE.fullmatch(expires) is None:
                raise ValueError("invalid row")
            exp_val = float(expires)
            if not math.isfinite(exp_val) or exp_val > 1e15:
                raise ValueError("invalid row")
        if (fields[1] == "TRUE") != domain.startswith("."):
            raise ValueError("invalid row")
        clean_lines.append(f"{prefix}{body}")

    return "\n".join(clean_lines) + "\n"


def resolve_ytdlp_cookiefile(configured: Path | None = None) -> str | None:
    """Return a readable, non-empty configured cookies.txt path for yt-dlp, or None."""
    path = configured if configured is not None else get_settings().ytdlp_cookies_file
    if path is None or str(path).strip() in ("", "."):
        return None
    try:
        if path.is_file():
            with path.open("rb") as fh:
                if fh.read(1):
                    return str(path)
    except OSError as exc:
        logger.warning("Could not read configured YTDLP_COOKIES_FILE '%s': %s", path, exc)
        return None
    logger.warning("Configured YTDLP_COOKIES_FILE '%s' does not exist or is empty; ignoring.", path)
    return None


@contextmanager
def ytdlp_cookiefile_copy(configured: Path | None = None) -> Iterator[str | None]:
    """Yield a validated writable temp copy of the configured yt-dlp cookies file.

    INVARIANT: yt-dlp's YoutubeDL.__exit__ unconditionally rewrites cookiefile in 'w'
    mode (save_cookies()), and malformed lines trigger direct sys.stderr writes.
    Always pre-validate and stage a 0o600 temporary copy so :ro container mounts never
    raise EROFS, concurrent downloads never race, and raw cookie lines never leak.
    """
    source = resolve_ytdlp_cookiefile(configured)
    if source is None:
        yield None
        return

    source_path = Path(source)
    try:
        if source_path.stat().st_size > _MAX_COOKIES_FILE_BYTES:
            raise RuntimeError(_INVALID_COOKIES_MSG) from None
        raw_text = source_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        yield None
        return
    except (OSError, UnicodeDecodeError):
        raise RuntimeError(_INVALID_COOKIES_MSG) from None

    try:
        normalized = _validate_and_normalize_netscape_cookies(raw_text)
    except ValueError:
        raise RuntimeError(_INVALID_COOKIES_MSG) from None

    with tempfile.TemporaryDirectory(prefix="vs_ytdlp_cookies_") as tmpdir:
        copy_path = Path(tmpdir) / "cookies.txt"
        try:
            copy_path.touch(mode=0o600, exist_ok=True)
            copy_path.chmod(0o600)
            copy_path.write_text(normalized, encoding="utf-8")
        except OSError:
            raise RuntimeError(_INVALID_COOKIES_MSG) from None
        yield str(copy_path)


def _clean_ytdlp_message(exc: BaseException) -> str:
    clean_msg = _ANSI_ESCAPE_RE.sub("", str(exc)).strip()
    if clean_msg.upper().startswith("ERROR:"):
        clean_msg = clean_msg[6:].strip()
    return clean_msg


def is_youtube_cookie_load_error(exc: Exception, *, has_cookies: bool) -> bool:
    """Return True if exc indicates a malformed, unreadable, or non-UTF-8 cookie file.

    INVARIANT: Callers catching yt-dlp failures MUST suppress chaining (`from None`)
    whenever this returns True so raw cookie lines or temp paths never leak into logs.
    """
    if isinstance(exc, http.cookiejar.LoadError):
        return True
    if not has_cookies:
        return False
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack and len(seen) < 16:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if (
            isinstance(cur, (http.cookiejar.LoadError, UnicodeDecodeError))
            or type(cur).__name__ == "CookieLoadError"
        ):
            return True
        lower = _clean_ytdlp_message(cur).lower()
        if any(marker in lower for marker in _COOKIE_LOAD_ERROR_MARKERS):
            return True
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None and not cur.__suppress_context__:
            stack.append(cur.__context__)
    return False


def format_youtube_download_error(exc: Exception, *, has_cookies: bool) -> str:
    """Convert raw yt-dlp exceptions into actionable user-facing messages."""
    if is_youtube_cookie_load_error(exc, has_cookies=has_cookies):
        return _INVALID_COOKIES_MSG
    clean_msg = _clean_ytdlp_message(exc)
    lower = clean_msg.lower()
    if any(marker in lower for marker in _BOT_GATE_MARKERS):
        if has_cookies:
            return (
                "YouTube rejected the configured cookies (session expired or rate-limited). "
                "Refresh your cookies file or upload an MP3/WAV/M4A backing track instead."
            )
        return (
            "YouTube blocked automated download from this server and requested sign-in. "
            "Upload an MP3/WAV/M4A backing track instead, or run VocalStudio on your home server / "
            "configure YTDLP_COOKIES_FILE."
        )
    return f"Failed to download YouTube audio: {clean_msg}"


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
    *,
    cookies_file: Path | None = None,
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
        "logger": SilentYtdlpLogger(),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "0",
            }
        ],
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
