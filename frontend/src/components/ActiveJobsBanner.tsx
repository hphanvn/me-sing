import { AlertCircle, CheckCircle2, X } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { JOB_LABEL_KEYS, getJobRoute, jobOwnedByPath, useJobs } from "../jobs";
import type { JobStatus } from "../types";

interface ActiveJobRowProps {
  job: JobStatus;
  cancelling: boolean;
  onCancel: () => void;
  to?: string;
  onView?: () => void;
  t: Record<string, string>;
}

export function ActiveJobRow({ job, cancelling, onCancel, to, onView, t }: ActiveJobRowProps) {
  const pct = Math.round(Math.max(0, Math.min(1, job.progress)) * 100);
  const title = job.title || t[JOB_LABEL_KEYS[job.job_type]] || job.message;
  return (
    <div className="vs-card px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
      <div className="flex items-center gap-3 min-w-0 flex-1">
        <span className="vs-eq-bars shrink-0" aria-hidden="true">
          <span className="vs-eq-bar" />
          <span className="vs-eq-bar" />
          <span className="vs-eq-bar" />
          <span className="vs-eq-bar" />
          <span className="vs-eq-bar" />
        </span>
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-xs font-semibold truncate">{title}</span>
            <span
              className="text-[11px] font-mono tabular-nums shrink-0"
              style={{ color: "var(--ink-muted)" }}
            >
              {pct}%
            </span>
          </div>
          <div
            role="progressbar"
            aria-label={`${title}: ${pct}%`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={pct}
            className="vs-progress-track vs-progress-track-sm max-w-[260px]"
          >
            <div
              className="vs-progress-fill"
              data-status="running"
              data-active="true"
              data-indeterminate="false"
              data-hide-cap={pct < 4 ? "true" : "false"}
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        {onView ? (
          <button
            type="button"
            onClick={onView}
            className="vs-btn-secondary px-3 py-1 text-xs font-medium cursor-pointer"
          >
            {t.viewJobBtn}
          </button>
        ) : to ? (
          <Link to={to} className="vs-btn-secondary px-3 py-1 text-xs font-medium">
            {t.viewJobBtn}
          </Link>
        ) : null}
        <button
          type="button"
          disabled={cancelling}
          onClick={onCancel}
          className="px-3 py-1 rounded-full text-xs font-medium border cursor-pointer disabled:opacity-50"
          style={{
            backgroundColor: "transparent",
            borderColor: "var(--border-strong)",
            color: "var(--danger)",
          }}
        >
          {cancelling ? t.cancellingLabel : t.cancelBtn}
        </button>
      </div>
    </div>
  );
}

interface ActiveJobsBannerProps {
  t: Record<string, string>;
}

export function ActiveJobsBanner({ t }: ActiveJobsBannerProps) {
  const location = useLocation();
  const {
    activeJobs,
    backgroundCompletedJobs,
    cancellingIds,
    cancelError,
    clearCancelError,
    cancelJob,
    dismissBackgroundNotice,
  } = useJobs();

  const visibleActive = activeJobs.filter(
    (job) => !jobOwnedByPath(job, location.pathname, location.search)
  );
  if (visibleActive.length === 0 && backgroundCompletedJobs.length === 0 && !cancelError) {
    return null;
  }

  return (
    <aside aria-label={t.backgroundJobsLabel} className="space-y-2 mb-5">
      {cancelError && (
        <div
          role="alert"
          className="vs-card px-4 py-2.5 flex items-center justify-between gap-3 text-xs"
          style={{ borderColor: "var(--danger)", color: "var(--danger)" }}
        >
          <span className="truncate">{cancelError.message || t.cancelFailedError}</span>
          <button
            type="button"
            aria-label={`${t.closeBtn}: ${t.cancelFailedError}`}
            onClick={clearCancelError}
            className="p-1 rounded-md hover:opacity-80 cursor-pointer shrink-0"
          >
            <X className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {visibleActive.map((job) => (
        <ActiveJobRow
          key={job.id}
          job={job}
          cancelling={Boolean(cancellingIds[job.id])}
          onCancel={() => void cancelJob(job.id).catch(() => {})}
          to={getJobRoute(job)}
          t={t}
        />
      ))}

      {backgroundCompletedJobs.map((job) => {
        const isErr = job.status === "error";
        const title = job.title || t[JOB_LABEL_KEYS[job.job_type]] || job.message;
        const route = getJobRoute(job);
        return (
          <div
            key={job.id}
            role={isErr ? "alert" : "status"}
            className="vs-card px-4 py-2.5 flex flex-wrap items-center justify-between gap-3"
          >
            <div className="flex items-center gap-2.5 min-w-0 flex-1">
              {isErr ? (
                <AlertCircle
                  className="w-4 h-4 shrink-0"
                  style={{ color: "var(--danger)" }}
                  aria-hidden="true"
                />
              ) : (
                <CheckCircle2
                  className="w-4 h-4 shrink-0"
                  style={{ color: "var(--success)" }}
                  aria-hidden="true"
                />
              )}
              <span className="text-xs font-semibold truncate">{title}</span>
              <span
                className="text-xs shrink-0"
                style={{ color: isErr ? "var(--danger)" : "var(--success)" }}
              >
                {isErr ? t.processingFailedTitle : t.progressCompleteLabel}
              </span>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <Link
                to={route}
                onClick={() => dismissBackgroundNotice(job.id)}
                className="vs-btn-secondary px-3 py-1 text-xs font-medium"
              >
                {t.openBtn}
              </Link>
              <button
                type="button"
                aria-label={`${t.closeBtn}: ${title}`}
                onClick={() => dismissBackgroundNotice(job.id)}
                className="p-1.5 rounded-full cursor-pointer hover:opacity-80"
                style={{ color: "var(--ink-muted)" }}
              >
                <X className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>
        );
      })}
    </aside>
  );
}
