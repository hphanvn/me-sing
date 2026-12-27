"""Pydantic v2 API and domain schemas for VocalStudio."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

VocalType = Literal["male_low", "male_high", "female_low", "female_high"]
SegmentMode = Literal["single", "duet", "original", "mute"]
RenderMode = Literal["solo", "duet", "enhance"]
ExportFormat = Literal["mp3", "wav"]
JobType = Literal[
    "separate",
    "import_youtube",
    "render_solo",
    "render_duet",
    "render_enhance",
    "remix",
    "karaoke_enhance",
    "enhance_file",
]
JobStatus = Literal["queued", "running", "done", "error", "cancelled"]
JobStage = Literal[
    "queued",
    "downloading",
    "separating",
    "dereverb",
    "analyzing",
    "converting",
    "mixing",
    "sync_cleanup",
    "pitch_correction",
    "studio_mix",
    "exporting",
    "done",
    "error",
    "cancelled",
]
ScaleMode = Literal["major", "minor"]
EnhanceInputType = Literal["auto", "vocal_only", "mixed_with_music"]
VocalStyle = Literal["natural", "studio_pop", "warm_ballad", "acoustic"]

DEFAULT_BASELINE_F0: dict[VocalType, float] = {
    "male_low": 115.0,
    "male_high": 145.0,
    "female_low": 200.0,
    "female_high": 245.0,
}


class VoiceSampleAnalysisOut(BaseModel):
    baseline_f0_hz: float
    vocal_type: VocalType
    duration_sec: float
    voiced_ratio: float
    f0_backend: str


class VoiceOut(BaseModel):
    id: str
    name: str
    color: str
    vocal_type: VocalType
    baseline_f0_hz: float
    has_pth: bool
    has_index: bool
    has_sample: bool = False
    sample_audio_url: str | None = None
    sample_duration_sec: float | None = None
    default_index_rate: float
    default_protect: float
    default_rms_mix_rate: float
    created_at: str


class VoiceUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    vocal_type: VocalType | None = None
    baseline_f0_hz: float | None = Field(default=None, ge=60.0, le=600.0)
    default_index_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    default_protect: float | None = Field(default=None, ge=0.0, le=0.5)
    default_rms_mix_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class SegmentVoiceAssignment(BaseModel):
    voice_id: str
    pitch_shift: int = Field(default=0, ge=-12, le=12)
    index_rate: float = Field(default=0.65, ge=0.0, le=1.0)
    protect: float = Field(default=0.33, ge=0.0, le=0.5)
    gain_db: float = Field(default=0.0, ge=-18.0, le=12.0)


class SegmentOut(BaseModel):
    id: str
    project_id: str
    idx: int
    start_sec: float
    end_sec: float
    start_sample: int
    end_sample: int
    median_f0_hz: float | None = None
    mode: SegmentMode
    voices: list[SegmentVoiceAssignment] = Field(default_factory=list)
    stereo_spread: float = Field(default=0.25, ge=0.0, le=0.4)


class SegmentPatch(BaseModel):
    mode: SegmentMode | None = None
    voices: list[SegmentVoiceAssignment] | None = None
    stereo_spread: float | None = Field(default=None, ge=0.0, le=0.4)
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)


class SegmentsBulkReplace(BaseModel):
    segments: list[SegmentOut]


class SplitSegmentRequest(BaseModel):
    split_sec: float = Field(gt=0.0)


class MergeSegmentsRequest(BaseModel):
    segment_ids: list[str] = Field(min_length=2)


class MixSettings(BaseModel):
    key_shift: int = Field(default=0, ge=-6, le=6)
    vocal_volume_db: float = Field(default=0.0, ge=-24.0, le=12.0)
    instrumental_volume_db: float = Field(default=0.0, ge=-24.0, le=12.0)
    reverb_wet: float = Field(default=0.18, ge=0.0, le=0.7)
    reverb_room_size: float = Field(default=0.45, ge=0.1, le=0.95)
    highpass_hz: float = Field(default=80.0, ge=20.0, le=200.0)
    export_format: ExportFormat = "mp3"


class SoloRenderRequest(BaseModel):
    voice_id: str
    pitch_shift: int = Field(default=0, ge=-12, le=12)
    index_rate: float = Field(default=0.65, ge=0.0, le=1.0)
    protect: float = Field(default=0.33, ge=0.0, le=0.5)
    rms_mix_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    mix: MixSettings = Field(default_factory=MixSettings)
    label: str | None = Field(default=None, max_length=100)


class DuetRenderRequest(BaseModel):
    mix: MixSettings = Field(default_factory=MixSettings)
    label: str | None = Field(default=None, max_length=100)


class RemixRequest(BaseModel):
    render_id: str
    mix: MixSettings
    label: str | None = Field(default=None, max_length=100)


class RenderOut(BaseModel):
    id: str
    project_id: str
    mode: RenderMode
    label: str
    export_format: ExportFormat
    audio_url: str
    download_url: str
    settings: dict[str, Any]
    created_at: str


class ProjectOut(BaseModel):
    id: str
    name: str
    original_filename: str
    source_hash: str
    duration_sec: float
    sample_rate: int
    total_samples: int
    median_f0_hz: float | None = None
    status: str
    error_message: str | None = None
    has_stems: bool
    original_audio_url: str
    vocals_audio_url: str | None = None
    instrumental_audio_url: str | None = None
    latest_render: RenderOut | None = None
    active_job: JobOut | None = None
    created_at: str


class ProjectDetailOut(ProjectOut):
    segments: list[SegmentOut] = Field(default_factory=list)
    renders: list[RenderOut] = Field(default_factory=list)


class EnhanceProjectRenderRequest(BaseModel):
    input_type: EnhanceInputType = "auto"
    vocal_style: VocalStyle = "natural"
    correction_strength: float = Field(default=0.70, ge=0.0, le=1.0)
    reverb_amount: float = Field(default=0.25, ge=0.0, le=1.0)
    vocal_gain_db: float = Field(default=0.0, ge=-6.0, le=6.0)
    background_cleanup_strength: float = Field(default=0.50, ge=0.0, le=1.0)
    key_override: str | None = None
    scale_override: ScaleMode | None = None
    export_format: ExportFormat = "mp3"
    label: str | None = Field(default=None, max_length=100)


class YouTubeImportRequest(BaseModel):
    url: str = Field(min_length=8, max_length=500)
    name: str | None = Field(default=None, max_length=100)
    auto_enhance: bool = False
    vocal_style: VocalStyle = "natural"
    input_type: EnhanceInputType = "auto"


class JobOut(BaseModel):
    id: str
    project_id: str
    job_type: JobType
    status: JobStatus
    stage: JobStage
    progress: float = Field(ge=0.0, le=1.0)
    message: str
    title: str | None = None
    auto_enhance: bool = False
    result: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str

    @field_validator("progress", mode="before")
    @classmethod
    def clamp_progress(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class TrackPrepareOut(BaseModel):
    track_id: str
    title: str
    youtube_id: str | None = None
    source_type: Literal["youtube", "upload"]
    duration_sec: float
    bpm: float
    detected_key: str
    detected_scale: ScaleMode
    tuning_offset_cents: float
    beat_preview_url: str


class KaraokeJobSubmitOut(JobOut):
    job_id: str

