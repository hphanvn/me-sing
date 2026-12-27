import { useEffect, useState } from "react";
import type { JobStage, JobStatus } from "../types";
import type { StageMilestone } from "./StudioProgress";
import { StudioProgressBar } from "./StudioProgress";

interface StageDef {
  key: JobStage;
  label: string;
  labelKey: string;
}

const SEPARATE_STAGES: StageDef[] = [
  { key: "separating", label: "Separate", labelKey: "stageShortSeparating" },
  { key: "dereverb", label: "De-Reverb", labelKey: "stageShortDereverb" },
  { key: "analyzing", label: "Analyze", labelKey: "stageShortAnalyzing" },
  { key: "done", label: "Ready", labelKey: "stageShortDone" },
];

const YOUTUBE_SEPARATE_STAGES: StageDef[] = [
  { key: "downloading", label: "Download", labelKey: "stageShortDownloading" },
  ...SEPARATE_STAGES,
];

const RENDER_STAGES: StageDef[] = [
  { key: "converting", label: "Convert", labelKey: "stageShortConverting" },
  { key: "mixing", label: "Master", labelKey: "stageShortMastering" },
  { key: "done", label: "Ready", labelKey: "stageShortDone" },
];

const ENHANCE_STAGES: StageDef[] = [
  { key: "converting", label: "Convert", labelKey: "stageShortConverting" },
  { key: "separating", label: "Separate", labelKey: "stageShortSeparating" },
  { key: "analyzing", label: "Analyze", labelKey: "stageShortAnalyzing" },
  { key: "sync_cleanup", label: "Clean", labelKey: "stageShortCleanup" },
  { key: "pitch_correction", label: "Pitch", labelKey: "stageShortPitch" },
  { key: "studio_mix", label: "Mix", labelKey: "stageShortMix" },
  { key: "exporting", label: "Export", labelKey: "stageShortExport" },
  { key: "done", label: "Ready", labelKey: "stageShortDone" },
];

const AUTO_ENHANCE_STAGES: StageDef[] = [
  { key: "separating", label: "Separate", labelKey: "stageShortSeparating" },
  { key: "analyzing", label: "Analyze", labelKey: "stageShortAnalyzing" },
  { key: "sync_cleanup", label: "Clean", labelKey: "stageShortCleanup" },
  { key: "pitch_correction", label: "Pitch", labelKey: "stageShortPitch" },
  { key: "studio_mix", label: "Mix", labelKey: "stageShortMix" },
  { key: "exporting", label: "Export", labelKey: "stageShortExport" },
  { key: "done", label: "Ready", labelKey: "stageShortDone" },
];

const YOUTUBE_AUTO_ENHANCE_STAGES: StageDef[] = [
  { key: "downloading", label: "Download", labelKey: "stageShortDownloading" },
  ...AUTO_ENHANCE_STAGES,
];

const STAGE_HEADLINE_KEYS: Record<JobStage, string> = {
  queued: "stageQueued",
  downloading: "stageDownloading",
  converting: "stageConverting",
  separating: "stageSeparating",
  dereverb: "stageDereverb",
  analyzing: "stageAnalyzing",
  sync_cleanup: "stageSyncCleanup",
  pitch_correction: "stagePitchCorrection",
  mixing: "stageMixing",
  studio_mix: "stageStudioMix",
  exporting: "stageExporting",
  done: "stageDone",
  error: "stageError",
  cancelled: "processingCancelledTitle",
};

interface RenderProgressProps {
  job: JobStatus | null;
  autoEnhance?: boolean;
  onCancel?: () => void;
  cancelling?: boolean;
  onDismiss?: () => void;
  t?: Record<string, string>;
}

export function RenderProgress({
  job,
  autoEnhance = false,
  onCancel,
  cancelling = false,
  onDismiss,
  t,
}: RenderProgressProps) {
  const [highWater, setHighWater] = useState<{ jobId: string; idx: number }>({
    jobId: "",
    idx: -1,
  });

  const effectiveAutoEnhance = autoEnhance || Boolean(job?.auto_enhance);
  const isAutoEnhanceIngest = Boolean(
    job && effectiveAutoEnhance && (job.job_type === "separate" || job.job_type === "import_youtube")
  );
  const stageDefs = !job
    ? RENDER_STAGES
    : job.job_type === "render_enhance"
      ? ENHANCE_STAGES
      : isAutoEnhanceIngest
        ? job.job_type === "import_youtube"
          ? YOUTUBE_AUTO_ENHANCE_STAGES
          : AUTO_ENHANCE_STAGES
        : job.job_type === "import_youtube"
          ? YOUTUBE_SEPARATE_STAGES
          : job.job_type === "separate"
            ? SEPARATE_STAGES
            : RENDER_STAGES;

  const rawStageKey: JobStage = !job
    ? "queued"
    : isAutoEnhanceIngest && job.stage === "dereverb"
      ? "separating"
      : isAutoEnhanceIngest && job.stage === "converting"
        ? "analyzing"
        : job.stage;
  const rawIdx = job ? stageDefs.findIndex((s) => s.key === rawStageKey) : -1;
  const jobId = job?.id ?? "";

  useEffect(() => {
    if (!jobId) return;
    setHighWater((prev) => {
      if (prev.jobId !== jobId) {
        return { jobId, idx: rawIdx };
      }
      if (rawIdx > prev.idx) {
        return { jobId, idx: rawIdx };
      }
      return prev;
    });
  }, [jobId, rawIdx]);

  if (!job) return null;

  const activeIdx =
    highWater.jobId === job.id ? Math.max(highWater.idx, rawIdx) : rawIdx;
  const status =
    job.status === "error"
      ? "error"
      : job.status === "cancelled"
        ? "cancelled"
        : job.status === "done"
          ? "done"
          : "running";
  const stages: StageMilestone[] = stageDefs.map((s) => ({
    key: s.key,
    label: t?.[s.labelKey] || s.label,
  }));
  const isVoiceRender =
    job.job_type === "render_solo" ||
    job.job_type === "render_duet" ||
    job.job_type === "remix";
  const isStemIngest =
    !isAutoEnhanceIngest &&
    (job.job_type === "separate" || job.job_type === "import_youtube");
  const headlineKey =
    isVoiceRender && job.stage === "converting"
      ? "stageConvertingVoice"
      : isStemIngest && job.stage === "analyzing"
        ? "stageAnalyzingVocals"
        : STAGE_HEADLINE_KEYS[job.stage];
  const stageTitle =
    status === "error"
      ? t?.processingFailedTitle || "Processing failed"
      : status === "cancelled"
        ? t?.processingCancelledTitle || "Cancelled"
        : t?.[headlineKey] || job.message || job.stage;
  const isEnglishUi = !t || t.progressCompleteLabel === "Complete";
  const subtitle =
    status === "error"
      ? job.error_message || job.message
      : status === "cancelled"
        ? t?.processingCancelledDesc || job.message
        : status === "running" && isEnglishUi
          ? job.message
          : undefined;

  return (
    <StudioProgressBar
      stageTitle={stageTitle}
      titlePrefix={job.title || undefined}
      subtitle={subtitle}
      progress={job.progress}
      status={status}
      stages={stages}
      activeStageIdx={activeIdx}
      resetKey={job.id}
      onCancel={status === "running" ? onCancel : undefined}
      cancelling={cancelling}
      onDismiss={status !== "running" ? onDismiss : undefined}
      t={t}
    />
  );
}
