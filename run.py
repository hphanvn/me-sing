"""Single entry point to run VocalStudio on LAN (0.0.0.0:8000)."""

from __future__ import annotations

import socket

import uvicorn

from backend.config import get_settings


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    settings = get_settings()
    lan_ip = detect_lan_ip()
    mode = "MOCK_AI (offline fast test)" if settings.mock_ai else "LOCAL AI ENGINE"
    print("\n" + "=" * 56)
    print("  VocalStudio — Personal AI Solo & Duet Singing Studio")
    print("=" * 56)
    print(f"  Engine : {mode}")
    print(f"  Local  : http://127.0.0.1:{settings.port}")
    print(f"  Wi-Fi  : http://{lan_ip}:{settings.port}")
    print("=" * 56 + "\n")
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
