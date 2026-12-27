import { AlertCircle, CheckCircle2, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";
import type { JobStage, JobStatus } from "../types";

const SEPARATE_STAGES: { key: JobStage; label: string }[] = [
  { key: "separating", label: "Separating" },
  { key: "dereverb", label: "De-Reverb" },
  { key: "analyzing", label: "Analyzing" },
  { key: "done", label: "Ready" },
];

const YOUTUBE_SEPARATE_STAGES: { key: JobStage; label: string }[] = [
  { key: "downloading", label: "Downloading" },
  ...SEPARATE_STAGES,
];

const RENDER_STAGES: { key: JobStage; label: string }[] = [
  { key: "converting", label: "Converting" },
  { key: "mixing", label: "Mastering FX" },
  { key: "done", label: "Done" },
];

const ENHANCE_STAGES: { key: JobStage; label: string }[] = [
  { key: "converting", label: "Converting" },
  { key: "separating", label: "Separating" },
  { key: "sync_cleanup", label: "Cleanup" },
  { key: "analyzing", label: "Analyzing" },
  { key: "pitch_correction", label: "Pitch Polish" },
  { key: "studio_mix", label: "Studio Mix" },
  { key: "exporting", label: "Exporting" },
  { key: "done", label: "Done" },
];

const AUTO_ENHANCE_STAGES: { key: JobStage; label: string }[] = [
  { key: "separating", label: "Separating" },
  { key: "analyzing", label: "Analyzing" },
  { key: "sync_cleanup", label: "Cleanup" },
  { key: "pitch_correction", label: "Pitch Polish" },
  { key: "studio_mix", label: "Studio Mix" },
  { key: "exporting", label: "Exporting" },
  { key: "done", label: "Done" },
];

const YOUTUBE_AUTO_ENHANCE_STAGES: { key: JobStage; label: string }[] = [
  { key: "downloading", label: "Downloading" },
  ...AUTO_ENHANCE_STAGES,
];

interface RenderProgressProps {
  job: JobStatus | null;
  autoEnhance?: boolean;
  onDismiss?: () => void;
}

export function RenderProgress({ job, autoEnhance = false, onDismiss }: RenderProgressProps) {
  const [highWater, setHighWater] = useState<{ jobId: string; idx: number }>({
    jobId: "",
    idx: -1,
  });

  const isAutoEnhanceIngest = Boolean(
    job && autoEnhance && (job.job_type === "separate" || job.job_type === "import_youtube")
  );
  const stages = !job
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
  const rawIdx = job ? stages.findIndex((s) => s.key === rawStageKey) : -1;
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
  const pct = Math.round(job.progress * 100);
  const isError = job.status === "error";
  const isDone = job.status === "done";

  return (
    <div
      className="vs-card p-4 space-y-3"
      role="status"
      aria-live="polite"
    >
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          {isError ? (
            <AlertCircle className="w-4 h-4 shrink-0" style={{ color: "var(--danger)" }} />
          ) : isDone ? (
            <CheckCircle2 className="w-4 h-4 shrink-0" style={{ color: "var(--success)" }} />
          ) : (
            <Loader2
              className="w-4 h-4 shrink-0 animate-spin"
              style={{ color: "var(--accent)" }}
            />
          )}
          <span className="text-sm font-medium truncate">
            {isError ? job.error_message || job.message : job.message}
          </span>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <span className="text-xs font-medium tabular-nums" style={{ color: "var(--ink-secondary)" }}>
            {pct}%
          </span>
          {(isDone || isError) && onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              className="text-xs px-2 py-0.5 vs-btn-secondary"
            >
              Close
            </button>
          )}
        </div>
      </div>

      <div
        className="h-1.5 w-full rounded-full overflow-hidden"
        style={{ backgroundColor: "var(--surface-soft)" }}
      >
        <div
          className="h-full rounded-full transition-all duration-200"
          style={{
            width: `${Math.max(4, pct)}%`,
            backgroundColor: isError
              ? "var(--danger)"
              : isDone
                ? "var(--success)"
                : "var(--accent)",
          }}
        />
      </div>

      <div className="flex items-center gap-2 flex-wrap">
        {stages.map((st, idx) => {
          const completed = isDone || (activeIdx >= 0 && idx < activeIdx);
          const current = !isDone && !isError && idx === activeIdx;
          return (
            <span
              key={st.key}
              className="text-xs px-2.5 py-0.5 rounded-full tabular-nums"
              style={{
                backgroundColor: current
                  ? "color-mix(in srgb, var(--accent) 18%, transparent)"
                  : "var(--surface-soft)",
                color: current
                  ? "var(--accent)"
                  : completed
                    ? "var(--success)"
                    : "var(--ink-muted)",
                fontWeight: current ? 600 : 500,
              }}
            >
              {st.label}
            </span>
          );
        })}
      </div>
    </div>
  );
}
