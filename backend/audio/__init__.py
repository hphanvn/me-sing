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
from backend.audio.rvc_engine import LocalGPUEngine, MockEngine, get_audio_engine
from backend.audio.separator import run_stem_separation
from backend.audio.stitcher import render_duet_vocal, render_solo_vocal
from backend.audio.youtube import (
    YouTubeDownloadResult,
    download_youtube_audio,
    validate_youtube_url,
)

__all__ = [
    "STANDARD_SAMPLE_RATE",
    "AnalyzedPhrase",
    "AudioPipelineEngine",
    "LocalGPUEngine",
    "MockEngine",
    "StemResult",
    "VocalAnalysisResult",
    "VoiceModelSpec",
    "YouTubeDownloadResult",
    "analyze_vocals",
    "download_youtube_audio",
    "get_audio_engine",
    "load_audio_stereo_f32",
    "mix_and_export",
    "pad_or_trim_exact",
    "render_duet_vocal",
    "render_solo_vocal",
    "run_stem_separation",
    "save_wav_f32",
    "sha256_file",
    "suggest_pitch_shift",
    "validate_youtube_url",
]
