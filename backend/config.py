"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for VocalStudio."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8000
    mock_ai: bool = True
    data_dir: Path = Path("data")
    separator_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    dereverb_model: str = "UVR-DeEcho-DeReverb.pth"
    rvc_f0_method: str = "rmvpe"
    rvc_cli_cmd: str | None = None
    ytdlp_cookies_file: Path | None = None
    device: Literal["auto", "cuda", "mps", "directml", "cpu"] = "auto"
    solo_chunk_seconds: float = 60.0

    # INVARIANT: All internal project audio files are standardized to 44,100 Hz float32
    # so stems, solo conversions, and duet phrase buffers align sample-for-sample.
    sample_rate: int = 44100

    # INVARIANT: Karaoke Studio (recording + transparent pitch correction + studio mix)
    # runs exclusively at 48,000 Hz to match browser AudioWorklet capture and avoid resampling
    # loss; keep strictly isolated from the 44,100 Hz RVC Solo/Duet pipeline above.
    karaoke_sample_rate: int = 48000
    pitch_shifter_backend: Literal["rubberband", "parselmouth", "auto"] = "rubberband"
    f0_backend: Literal["auto", "swiftf0", "torchfcpe", "pyin"] = "auto"
    denoise_backend: Literal["auto", "deepfilternet", "noisereduce", "spectral_gate"] = "auto"
    karaoke_default_correction_strength: float = 0.70
    karaoke_deadband_cents: float = 18.0
    karaoke_max_shift_cents: float = 180.0
    karaoke_target_lufs: float = -14.0

    @field_validator("ytdlp_cookies_file", mode="before")
    @classmethod
    def _normalize_cookies_file(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @property
    def voices_dir(self) -> Path:
        return self.data_dir / "voices"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def karaoke_tracks_dir(self) -> Path:
        return self.data_dir / "karaoke_tracks"

    @property
    def karaoke_jobs_dir(self) -> Path:
        return self.data_dir / "karaoke_jobs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "vocalstudio.db"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.karaoke_tracks_dir.mkdir(parents=True, exist_ok=True)
        self.karaoke_jobs_dir.mkdir(parents=True, exist_ok=True)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings


def reset_settings(override: Settings | None = None) -> Settings:
    """Replace the cached Settings instance (primarily for isolated tests)."""
    global _settings
    _settings = override if override is not None else Settings()
    _settings.ensure_dirs()
    return _settings
