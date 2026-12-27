export type VocalType = "male_low" | "male_high" | "female_low" | "female_high";
export type SegmentMode = "single" | "duet" | "original" | "mute";
export type RenderMode = "solo" | "duet" | "enhance";
export type ExportFormat = "mp3" | "wav";
export type JobStage =
  | "queued"
  | "downloading"
  | "separating"
  | "dereverb"
  | "analyzing"
  | "converting"
  | "mixing"
  | "sync_cleanup"
  | "pitch_correction"
  | "studio_mix"
  | "exporting"
  | "done"
  | "error"
  | "cancelled";

export type ScaleMode = "major" | "minor";
export const KEY_OPTIONS = [
  "C",
  "C#",
  "D",
  "Eb",
  "E",
  "F",
  "F#",
  "G",
  "Ab",
  "A",
  "Bb",
  "B",
] as const;

export interface VoiceSampleAnalysis {
  baseline_f0_hz: number;
  vocal_type: VocalType;
  duration_sec: number;
  voiced_ratio: number;
  f0_backend: string;
}

export interface VoiceProfile {
  id: string;
  name: string;
  color: string;
  vocal_type: VocalType;
  baseline_f0_hz: number;
  has_pth: boolean;
  has_index: boolean;
  has_sample?: boolean;
  sample_audio_url?: string | null;
  sample_duration_sec?: number | null;
  default_index_rate: number;
  default_protect: number;
  default_rms_mix_rate: number;
  created_at: string;
}

export interface SegmentVoiceAssignment {
  voice_id: string;
  pitch_shift: number;
  index_rate: number;
  protect: number;
  gain_db: number;
}

export interface Segment {
  id: string;
  project_id: string;
  idx: number;
  start_sec: number;
  end_sec: number;
  start_sample: number;
  end_sample: number;
  median_f0_hz: number | null;
  mode: SegmentMode;
  voices: SegmentVoiceAssignment[];
  stereo_spread: number;
}

export interface MixSettings {
  key_shift: number;
  vocal_volume_db: number;
  instrumental_volume_db: number;
  reverb_wet: number;
  reverb_room_size: number;
  highpass_hz: number;
  export_format: ExportFormat;
}

export interface RenderRecord {
  id: string;
  project_id: string;
  mode: RenderMode;
  label: string;
  export_format: ExportFormat;
  audio_url: string;
  download_url: string;
  settings: Record<string, unknown>;
  created_at: string;
}

export interface ProjectSummary {
  id: string;
  name: string;
  original_filename: string;
  source_hash: string;
  duration_sec: number;
  sample_rate: number;
  total_samples: number;
  median_f0_hz: number | null;
  status: string;
  error_message: string | null;
  has_stems: boolean;
  original_audio_url: string;
  vocals_audio_url: string | null;
  instrumental_audio_url: string | null;
  latest_render: RenderRecord | null;
  active_job?: JobStatus | null;
  created_at: string;
}

export interface ProjectDetail extends ProjectSummary {
  segments: Segment[];
  renders: RenderRecord[];
}

export type EnhanceInputType = "auto" | "vocal_only" | "mixed_with_music";
export type VocalStyle = "natural" | "studio_pop" | "warm_ballad" | "acoustic";

export interface JobStatus {
  id: string;
  project_id: string;
  job_type:
    | "separate"
    | "import_youtube"
    | "render_solo"
    | "render_duet"
    | "render_enhance"
    | "remix"
    | "karaoke_enhance"
    | "enhance_file";
  status: "queued" | "running" | "done" | "error" | "cancelled";
  stage: JobStage;
  progress: number;
  message: string;
  title?: string | null;
  auto_enhance?: boolean;
  result: Record<string, unknown> | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface KaraokeTrackInfo {
  track_id: string;
  title: string;
  youtube_id: string | null;
  source_type: "youtube" | "upload";
  duration_sec: number;
  bpm: number;
  detected_key: string;
  detected_scale: ScaleMode;
  tuning_offset_cents: number;
  beat_preview_url: string;
}

export interface KaraokeMetrics {
  duration_sec: number;
  key_used: string;
  scale_used: ScaleMode;
  detected_key?: string;
  detected_scale?: ScaleMode;
  resolved_mode?: "vocal_only" | "mixed_with_music";
  separation_backend?: string;
  background_cleanup_strength?: number;
  vocal_style?: VocalStyle;
  tuning_offset_cents: number;
  latency_offset_ms?: number;
  correction_strength: number;
  reverb_amount: number;
  vocal_gain_db: number;
  auto_vocal_gain_db: number;
  integrated_lufs: number;
  true_peak_dbfs: number;
  notes_detected: number;
  notes_corrected: number;
  notes_deadband_skipped: number;
  mean_abs_shift_cents: number;
  max_abs_shift_cents: number;
  f0_backend: string;
  shifter_backend: string;
  denoise_backend: string;
  fx_backend: string;
}

export interface KaraokeJobResult {
  track_id: string;
  title: string;
  raw_audio_url: string;
  enhanced_audio_url: string;
  download_url: string;
  metrics: KaraokeMetrics;
}

export interface KaraokeJobSubmitResponse extends JobStatus {
  job_id: string;
}

export interface HealthInfo {
  status: string;
  mock_ai: boolean;
  sample_rate: number;
  device: string;
}

export const DEFAULT_MIX_SETTINGS: MixSettings = {
  key_shift: 0,
  vocal_volume_db: 0,
  instrumental_volume_db: 0,
  reverb_wet: 0.18,
  reverb_room_size: 0.45,
  highpass_hz: 80,
  export_format: "mp3",
};

export const VOCAL_TYPE_F0: Record<VocalType, number> = {
  male_low: 115,
  male_high: 145,
  female_low: 200,
  female_high: 245,
};

export function suggestPitchShift(
  sourceF0: number | null | undefined,
  targetF0: number | null | undefined
): number {
  if (!sourceF0 || !targetF0 || sourceF0 <= 0 || targetF0 <= 0) return 0;
  const st = Math.round(12 * Math.log2(targetF0 / sourceF0));
  return Math.max(-12, Math.min(12, st));
}

export function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function formatTimePrecise(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}
