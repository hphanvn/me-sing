"""Strong-assertion tests for YouTube URL validation and /api/projects/youtube ingest pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.api import projects as projects_api
from backend.audio import STANDARD_SAMPLE_RATE, YouTubeDownloadResult, save_wav_f32, validate_youtube_url
from backend.config import Settings, reset_settings
from backend.db import init_db
from backend.main import create_app
from backend.workers import get_job_runner


def _write_two_phrase_wav(path: Path, sr: int = STANDARD_SAMPLE_RATE) -> Path:
    n = 6 * sr
    t = np.arange(n, dtype=np.float32) / float(sr)
    audio = np.zeros((n, 2), dtype=np.float32)
    s1, e1 = int(0.3 * sr), int(2.2 * sr)
    p1 = 0.3 * np.sin(2 * np.pi * 145.0 * t[s1:e1])
    audio[s1:e1, 0] = audio[s1:e1, 1] = p1
    s2, e2 = int(3.7 * sr), int(5.6 * sr)
    p2 = 0.3 * np.sin(2 * np.pi * 225.0 * t[s2:e2])
    audio[s2:e2, 0] = audio[s2:e2, 1] = p2
    return save_wav_f32(path, audio, sr)


async def _collect_sse_events(client: AsyncClient, job_id: str) -> list[dict]:
    events: list[dict] = []
    async with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        async for line in resp.aiter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
    return events


@pytest.mark.parametrize(
    ("raw_url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL12345", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://music.youtube.com/watch?v=abcDEF_1234", "abcDEF_1234"),
        ("https://m.youtube.com/shorts/xyz987_-ABC", "xyz987_-ABC"),
    ],
)
def test_validate_youtube_url_accepts_and_canonicalizes(raw_url: str, expected_id: str) -> None:
    canonical, video_id = validate_youtube_url(raw_url)
    assert video_id == expected_id
    assert canonical == f"https://www.youtube.com/watch?v={expected_id}"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not-a-url",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://vimeo.com/123456789",
        "https://evil.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/playlist?list=PL12345",
        "https://youtu.be/bad;rm-rf",
    ],
)
def test_validate_youtube_url_rejects_invalid_or_non_youtube(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_youtube_url(bad_url)


@pytest.mark.asyncio
async def test_youtube_import_api_e2e_and_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_settings(Settings(data_dir=tmp_path / "data", mock_ai=True))
    await init_db()
    app = create_app()

    def _fake_download(url: str, output_dir: Path) -> YouTubeDownloadResult:
        _, video_id = validate_youtube_url(url)
        wav = _write_two_phrase_wav(output_dir / "source.wav")
        return YouTubeDownloadResult(
            audio_path=wav,
            title="My Favorite Duet Ballad",
            video_id=video_id,
        )

    monkeypatch.setattr(projects_api, "download_youtube_audio", _fake_download)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Invalid URL rejected immediately with HTTP 400
        bad_resp = await client.post(
            "/api/projects/youtube",
            json={"url": "https://example.com/not-youtube"},
        )
        assert bad_resp.status_code == 400
        assert "YouTube" in bad_resp.json()["detail"]

        # 2. Valid YouTube URL imports, downloads, separates, analyzes via SSE
        ok_resp = await client.post(
            "/api/projects/youtube",
            json={"url": "https://youtu.be/dQw4w9WgXcQ?t=15"},
        )
        assert ok_resp.status_code == 201
        body = ok_resp.json()
        project_id = body["project"]["id"]
        job_id = body["job"]["id"]
        assert body["job"]["job_type"] == "import_youtube"

        events = await _collect_sse_events(client, job_id)
        assert events[-1]["status"] == "done"
        assert events[-1]["stage"] == "done"

        proj_resp = await client.get(f"/api/projects/{project_id}")
        assert proj_resp.status_code == 200
        proj = proj_resp.json()
        assert proj["status"] == "ready"
        assert proj["name"] == "My Favorite Duet Ballad"
        assert proj["has_stems"] is True
        assert len(proj["segments"]) >= 2

        # 3. Verify original audio streams properly for WaveSurfer/player
        audio_resp = await client.get(proj["original_audio_url"])
        assert audio_resp.status_code == 200
        assert len(audio_resp.content) > 10000

        # 4. Download failure propagates cleanly to job & project error state
        def _failing_download(_url: str, _output_dir: Path) -> YouTubeDownloadResult:
            raise RuntimeError("Video unavailable (private)")

        monkeypatch.setattr(projects_api, "download_youtube_audio", _failing_download)
        fail_resp = await client.post(
            "/api/projects/youtube",
            json={"url": "https://www.youtube.com/watch?v=abcDEF_1234", "name": "Private Track"},
        )
        assert fail_resp.status_code == 201
        fail_proj_id = fail_resp.json()["project"]["id"]
        fail_job_id = fail_resp.json()["job"]["id"]

        fail_events = await _collect_sse_events(client, fail_job_id)
        assert fail_events[-1]["status"] == "error"
        assert "Video unavailable" in (fail_events[-1]["error_message"] or "")

        failed_proj = (await client.get(f"/api/projects/{fail_proj_id}")).json()
        assert failed_proj["status"] == "error"
        assert "Video unavailable" in (failed_proj["error_message"] or "")

        await get_job_runner().wait_all()


def test_ytdlp_cookies_setting_and_resolution(tmp_path: Path) -> None:
    import os

    from backend.audio import resolve_ytdlp_cookiefile

    # Blank and whitespace-only strings from Docker Compose normalize to None.
    blank_settings = Settings.model_validate(
        {"data_dir": tmp_path / "data", "ytdlp_cookies_file": ""}
    )
    assert blank_settings.ytdlp_cookies_file is None
    ws_settings = Settings.model_validate(
        {"data_dir": tmp_path / "data", "ytdlp_cookies_file": "   "}
    )
    assert ws_settings.ytdlp_cookies_file is None
    trimmed_settings = Settings.model_validate(
        {"data_dir": tmp_path / "data", "ytdlp_cookies_file": "  /tmp/c.txt  "}
    )
    assert trimmed_settings.ytdlp_cookies_file == Path("/tmp/c.txt")

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    missing_file = tmp_path / "missing.txt"
    valid_file = tmp_path / "cookies.txt"
    valid_file.write_text(
        "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tx\n",
        encoding="utf-8",
    )

    reset_settings(Settings(data_dir=tmp_path / "data", ytdlp_cookies_file=None))
    assert resolve_ytdlp_cookiefile() is None
    assert resolve_ytdlp_cookiefile(Path("")) is None
    assert resolve_ytdlp_cookiefile(tmp_path) is None
    assert resolve_ytdlp_cookiefile(missing_file) is None
    assert resolve_ytdlp_cookiefile(empty_file) is None
    assert resolve_ytdlp_cookiefile(valid_file) == str(valid_file)

    if os.geteuid() != 0:
        unreadable_file = tmp_path / "unreadable.txt"
        unreadable_file.write_text("# secret\n", encoding="utf-8")
        unreadable_file.chmod(0o000)
        try:
            assert resolve_ytdlp_cookiefile(unreadable_file) is None
        finally:
            unreadable_file.chmod(0o644)

    reset_settings(Settings(data_dir=tmp_path / "data", ytdlp_cookies_file=valid_file))
    assert resolve_ytdlp_cookiefile() == str(valid_file)


def test_youtube_downloaders_forward_cookies_and_format_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import stat
    import sys
    import traceback
    import types
    from typing import Self

    from yt_dlp.utils import DownloadError

    from backend.audio import download_youtube_audio, format_youtube_download_error
    from backend.services import prepare_youtube_track

    original_cookie_content = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tx\n"
    cookies_file = tmp_path / "youtube.txt"
    cookies_file.write_text(original_cookie_content, encoding="utf-8")
    cookies_file.chmod(0o444)
    try:
        captured_opts: list[dict[str, object]] = []
        error_to_raise: list[Exception] = []

        class _FakeYoutubeDL:
            def __init__(self, opts: dict[str, object]) -> None:
                captured_opts.append(dict(opts))
                self._outtmpl = str(opts["outtmpl"])
                self._cookiefile = opts.get("cookiefile")

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_args: object) -> None:
                # Mirror real yt-dlp save_cookies(), which unconditionally rewrites cookiefile.
                if isinstance(self._cookiefile, str):
                    Path(self._cookiefile).write_text("# rewritten by yt-dlp\n", encoding="utf-8")

            def extract_info(self, _url: str, download: bool = True) -> dict[str, object]:
                assert download is True
                if isinstance(self._cookiefile, str):
                    cookie_path = Path(self._cookiefile)
                    assert stat.S_IMODE(cookie_path.stat().st_mode) == 0o600
                    assert cookie_path.read_text(encoding="utf-8") == original_cookie_content
                if error_to_raise:
                    raise error_to_raise[0]
                out_path = Path(self._outtmpl.replace("%(ext)s", "wav"))
                _write_two_phrase_wav(out_path)
                return {"title": "Test Karaoke Track"}

        fake_yt_dlp = types.SimpleNamespace(YoutubeDL=_FakeYoutubeDL)
        monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp)

        # 1. Read-only cookie file is staged to a writable 0o600 temp copy for both downloaders.
        reset_settings(Settings(data_dir=tmp_path / "data", ytdlp_cookies_file=cookies_file))
        dl_res = download_youtube_audio("https://youtu.be/rou4y238GNI", tmp_path / "proj_dl")
        assert len(captured_opts) == 1
        assert dl_res.video_id == "rou4y238GNI"
        assert dl_res.audio_path.is_file()
        dl_cookie = captured_opts[-1]["cookiefile"]
        assert isinstance(dl_cookie, str)
        assert dl_cookie != str(cookies_file)
        assert not Path(dl_cookie).exists()
        assert not Path(dl_cookie).parent.exists()
        assert cookies_file.read_text(encoding="utf-8") == original_cookie_content

        # Silent logger emits nothing to stdout/stderr.
        logger_obj = captured_opts[-1]["logger"]
        logger_obj.debug("secret debug")
        logger_obj.warning("secret warning")
        logger_obj.error("secret error")
        captured_io = capsys.readouterr()
        assert captured_io.out == ""
        assert captured_io.err == ""

        prep_res = prepare_youtube_track("https://youtu.be/rou4y238GNI", tmp_path / "tracks")
        assert len(captured_opts) == 2
        assert prep_res.youtube_id == "rou4y238GNI"
        assert prep_res.beat_path.is_file()
        prep_cookie = captured_opts[-1]["cookiefile"]
        assert isinstance(prep_cookie, str)
        assert prep_cookie != str(cookies_file)
        assert not Path(prep_cookie).exists()
        assert not Path(prep_cookie).parent.exists()
        assert cookies_file.read_text(encoding="utf-8") == original_cookie_content
        assert "logger" in captured_opts[-1]

        # 2. Unset/missing cookie file omits cookiefile from ydl_opts.
        reset_settings(Settings(data_dir=tmp_path / "data", ytdlp_cookies_file=tmp_path / "missing.txt"))
        download_youtube_audio("https://youtu.be/abcDEF_1234", tmp_path / "proj_nocookie")
        assert len(captured_opts) == 3
        assert "cookiefile" not in captured_opts[-1]
        prepare_youtube_track("https://youtu.be/abcDEF_1234", tmp_path / "tracks_nocookie")
        assert len(captured_opts) == 4
        assert "cookiefile" not in captured_opts[-1]

        # 3. Bot-gate error messages are friendly and not masked by cookiefile writes on __exit__.
        bot_exc = RuntimeError(
            "\x1b[0;31mERROR:\x1b[0m [youtube] rou4y238GNI: Sign in to confirm you're not a bot. "
            "Use --cookies-from-browser or --cookies for the authentication."
        )
        error_to_raise.append(bot_exc)
        with pytest.raises(RuntimeError, match="blocked automated download.*YTDLP_COOKIES_FILE"):
            prepare_youtube_track("https://youtu.be/xyz987_-ABC", tmp_path / "tracks_err")
        assert len(captured_opts) == 5

        reset_settings(Settings(data_dir=tmp_path / "data", ytdlp_cookies_file=cookies_file))
        with pytest.raises(RuntimeError, match="rejected the configured cookies"):
            download_youtube_audio("https://youtu.be/xyz987_-ABC", tmp_path / "proj_err")
        assert len(captured_opts) == 6
        err_cookie = captured_opts[-1]["cookiefile"]
        assert isinstance(err_cookie, str)
        assert not Path(err_cookie).exists()
        assert not Path(err_cookie).parent.exists()
        assert cookies_file.read_text(encoding="utf-8") == original_cookie_content

        # 4. Generic ANSI error strips escape codes and ERROR: prefix cleanly.
        generic = RuntimeError("\x1b[0;31mERROR:\x1b[0m [youtube] abc: Video unavailable")
        assert format_youtube_download_error(generic, has_cookies=False) == (
            "Failed to download YouTube audio: [youtube] abc: Video unavailable"
        )

        # 5. Age-restricted and cookie marker messages are scoped properly.
        age_restricted = RuntimeError(
            "ERROR: [youtube] abc: Sign in to confirm your age. "
            "Use --cookies-from-browser or --cookies for the authentication."
        )
        assert format_youtube_download_error(age_restricted, has_cookies=False).startswith(
            "Failed to download YouTube audio:"
        )
        assert format_youtube_download_error(
            RuntimeError("ERROR: failed to load cookies"), has_cookies=False
        ) == "Failed to download YouTube audio: failed to load cookies"

        # 6. Wrapped yt-dlp DownloadError cookie failures sanitize message and suppress __cause__.
        import http.cookiejar

        from yt_dlp.cookies import CookieLoadError

        from backend.audio import is_youtube_cookie_load_error

        # Gating & cycle safety for is_youtube_cookie_load_error
        assert is_youtube_cookie_load_error(CookieLoadError("inner"), has_cookies=False) is False
        assert (
            is_youtube_cookie_load_error(
                UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), has_cookies=False
            )
            is False
        )
        cyc_a = RuntimeError("a")
        cyc_b = RuntimeError("b")
        cyc_a.__cause__ = cyc_b
        cyc_b.__cause__ = cyc_a
        assert is_youtube_cookie_load_error(cyc_a, has_cookies=True) is False

        secret_value = "TOP_SECRET_SESSION_VALUE_123"
        cause_wrapped = DownloadError("generic wrapper")
        cause_wrapped.__cause__ = http.cookiejar.LoadError(f"bad cookie {secret_value}")
        context_wrapped = DownloadError("generic wrapper")
        context_wrapped.__context__ = UnicodeDecodeError(
            "utf-8", secret_value.encode(), 0, 1, "bad"
        )
        inner_cookie_err = CookieLoadError("inner")
        inner_cookie_err.__context__ = http.cookiejar.LoadError(f"bad {secret_value}")
        two_hop_wrapped = DownloadError("outer")
        two_hop_wrapped.__cause__ = inner_cookie_err
        wrapped_cookie_errors = [
            DownloadError(
                f"ERROR: invalid Netscape format cookies file '/tmp/vs_ytdlp_cookies_abc/cookies.txt': "
                f"'.youtube.com\\tFALSE\\t/\\tTRUE\\t0\\tSID\\t{secret_value}'"
            ),
            DownloadError(
                f"ERROR: '/tmp/vs_ytdlp_cookies_abc/cookies.txt' does not look like a Netscape format cookies file {secret_value}"
            ),
            DownloadError(f"ERROR: failed to load cookies {secret_value}"),
            DownloadError("ERROR: Cookies file must be Netscape formatted, not JSON."),
            DownloadError("ERROR: 'utf-8' codec can't decode byte 0xff in position 59: invalid start byte"),
            cause_wrapped,
            context_wrapped,
            two_hop_wrapped,
        ]
        for idx, wrapped_err in enumerate(wrapped_cookie_errors):
            error_to_raise[0] = wrapped_err
            for label, fn, out_dir in (
                ("dl", download_youtube_audio, tmp_path / f"proj_bad_{idx}"),
                ("prep", prepare_youtube_track, tmp_path / f"tracks_bad_{idx}"),
            ):
                with pytest.raises(RuntimeError) as exc_info:
                    fn("https://youtu.be/xyz987_-ABC", out_dir)
                tb_text = "".join(traceback.format_exception(exc_info.value))
                assert exc_info.value.__cause__ is None, label
                assert "YTDLP_COOKIES_FILE" in str(exc_info.value), label
                assert secret_value not in str(exc_info.value), label
                assert secret_value not in tb_text, label
                assert "/tmp/vs_ytdlp_cookies_" not in tb_text, label
                assert "vs_ytdlp_cookies_" not in tb_text, label
    finally:
        cookies_file.chmod(0o644)


def test_malformed_cookie_files_rejected_before_ytdlp_and_no_stderr_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys
    import traceback
    import types

    from yt_dlp.cookies import YoutubeDLCookieJar

    from backend.audio import download_youtube_audio, ytdlp_cookiefile_copy
    from backend.services import prepare_youtube_track

    secret = "SECRET_TOKEN_XYZ"
    captured_opts: list[dict[str, object]] = []

    class _SpyYoutubeDL:
        def __init__(self, opts: dict[str, object]) -> None:
            captured_opts.append(dict(opts))

        def __enter__(self) -> object:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def extract_info(self, _url: str, download: bool = True) -> dict[str, object]:
            raise AssertionError("yt-dlp must not be called for malformed cookies")

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_SpyYoutubeDL))

    malformed_cases: list[tuple[str, bytes]] = [
        (
            "domain_mismatch.txt",
            f"# Netscape HTTP Cookie File\n.youtube.com\tFALSE\t/\tTRUE\t0\tSID\t{secret}\n".encode(),
        ),
        (
            "invalid_utf8.txt",
            b"# Netscape HTTP Cookie File\n\xff\xfe" + secret.encode() + b"\n",
        ),
        (
            "json_cookies.txt",
            f'{{"cookies": "{secret}"}}\n'.encode(),
        ),
        (
            "bad_columns.txt",
            f"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t{secret}\n".encode(),
        ),
        (
            "overflow_309.txt",
            f"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t{'9' * 309}\tSID\t{secret}\n".encode(),
        ),
        (
            "overflow_float.txt",
            f"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t{'9' * 400}.0\tSID\t{secret}\n".encode(),
        ),
        (
            "invalid_secure.txt",
            f"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tYES\t0\tSID\t{secret}\n".encode(),
        ),
        (
            "embedded_nul.txt",
            f"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\t{secret}\x00x\n".encode(),
        ),
        (
            "indented_httponly_overflow.txt",
            f"# Netscape HTTP Cookie File\n  #HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t{'9' * 309}\tSID\t{secret}\n".encode(),
        ),
        (
            "tab_httponly_mismatch.txt",
            f"# Netscape HTTP Cookie File\n\t#HttpOnly_.youtube.com\tFALSE\t/\tTRUE\t0\tSID\t{secret}\n".encode(),
        ),
        (
            "double_httponly.txt",
            f"# Netscape HTTP Cookie File\n#HttpOnly_#HttpOnly_.youtube.com\tFALSE\t/\tTRUE\t0\tSID\t{secret}\n".encode(),
        ),
        (
            "vtab_httponly.txt",
            f"# Netscape HTTP Cookie File\n\x0b#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t0\tSID\t{secret}\n".encode(),
        ),
        (
            "ls_httponly.txt",
            f"# Netscape HTTP Cookie File\n\u2028#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t0\tSID\t{secret}\n".encode(),
        ),
        (
            "embedded_vtab_split.txt",
            f"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\t{secret}\x0b#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t0\tX\t1\n".encode(),
        ),
        (
            "bom_before_httponly.txt",
            f"# Netscape HTTP Cookie File\n\ufeff#HttpOnly_.youtube.com\tFALSE\t/\tTRUE\t0\tSID\t{secret}\n".encode(),
        ),
    ]

    for filename, payload in malformed_cases:
        bad_file = tmp_path / filename
        bad_file.write_bytes(payload)
        reset_settings(Settings(data_dir=tmp_path / "data", ytdlp_cookies_file=bad_file))
        for fn, out_dir in (
            (download_youtube_audio, tmp_path / f"dl_{filename}"),
            (prepare_youtube_track, tmp_path / f"prep_{filename}"),
        ):
            with pytest.raises(RuntimeError, match="YTDLP_COOKIES_FILE") as exc_info:
                fn("https://youtu.be/rou4y238GNI", out_dir)
            tb_text = "".join(traceback.format_exception(exc_info.value))
            assert exc_info.value.__cause__ is None
            assert secret not in str(exc_info.value)
            assert secret not in tb_text
            assert "vs_ytdlp_cookies_" not in tb_text
            io_out = capsys.readouterr()
            assert secret not in io_out.out
            assert secret not in io_out.err
    assert len(captured_opts) == 0

    # Valid #HttpOnly_, indented comment, BOM, CRLF, and empty trailing-tab cookie load cleanly.
    valid_complex = tmp_path / "complex.txt"
    valid_complex.write_bytes(
        (
            "\ufeff# Netscape HTTP Cookie File\r\n"
            "  # indented comment\r\n"
            "#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t1700000000.5\tHSID\tabc\r\n"
            ".youtube.com\tTRUE\t/\tTRUE\t\tEMPTY_VAL\t\r\n"
            "youtube.com\tFALSE\t/\tTRUE\t0\tPREF\txyz\r\n"
        ).encode("utf-8")
    )
    staged_ref: list[Path] = []
    with (
        pytest.raises(OSError, match="caller boom"),
        ytdlp_cookiefile_copy(valid_complex) as staged_path,
    ):
        assert staged_path is not None
        staged_p = Path(staged_path)
        staged_ref.append(staged_p)
        text = staged_p.read_text(encoding="utf-8")
        assert text.startswith(
            "# Netscape HTTP Cookie File\n#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t1700000000.5\tHSID\tabc\n"
        )
        assert "# indented comment" not in text
        jar = YoutubeDLCookieJar(staged_path)
        jar.load(ignore_discard=True, ignore_expires=True)
        assert len(jar) == 3
        assert capsys.readouterr().err == ""
        raise OSError("caller boom")
    assert len(staged_ref) == 1
    assert not staged_ref[0].exists()
    assert not staged_ref[0].parent.exists()
