"""Single Front Door exports for the VocalStudio audio processing pipeline."""

from backend.audio.analyzer import AnalyzedPhrase, VocalAnalysisResult, analyze_vocals
from backend.audio.contracts import (
    STANDARD_SAMPLE_RATE,
    AudioPipelineEngine,
    StemResult,
    VoiceModelSpec,
    load_audio_stereo_f32,
    pad_or_trim_exact,
    save_wav_f32,
    sha256_file,
    suggest_pitch_shift,
)
from backend.audio.mixer import mix_and_export
from backend.audio.rvc_engine import (
    LocalGPUEngine,
    MockEngine,
    audio_runtime_capabilities,
    get_audio_engine,
)
from backend.audio.rvc_runtime import RVCv2Runtime, detect_rvc_backend
from backend.audio.separator import (
    dereverb_with_audio_separator,
    run_stem_separation,
    separate_with_audio_separator,
)
from backend.audio.stitcher import render_duet_vocal, render_solo_vocal
from backend.audio.youtube import (
    SilentYtdlpLogger,
    YouTubeDownloadResult,
    download_youtube_audio,
    format_youtube_download_error,
    is_youtube_cookie_load_error,
    resolve_ytdlp_cookiefile,
    validate_youtube_url,
    ytdlp_cookiefile_copy,
)

__all__ = [
    "STANDARD_SAMPLE_RATE",
    "AnalyzedPhrase",
    "AudioPipelineEngine",
    "LocalGPUEngine",
    "MockEngine",
    "RVCv2Runtime",
    "SilentYtdlpLogger",
    "StemResult",
    "VocalAnalysisResult",
    "VoiceModelSpec",
    "YouTubeDownloadResult",
    "analyze_vocals",
    "audio_runtime_capabilities",
    "dereverb_with_audio_separator",
    "detect_rvc_backend",
    "download_youtube_audio",
    "format_youtube_download_error",
    "get_audio_engine",
    "is_youtube_cookie_load_error",
    "load_audio_stereo_f32",
    "mix_and_export",
    "pad_or_trim_exact",
    "render_duet_vocal",
    "render_solo_vocal",
    "resolve_ytdlp_cookiefile",
    "run_stem_separation",
    "save_wav_f32",
    "separate_with_audio_separator",
    "sha256_file",
    "suggest_pitch_shift",
    "validate_youtube_url",
    "ytdlp_cookiefile_copy",
]
