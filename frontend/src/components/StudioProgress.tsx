import { AlertCircle, Check, CheckCircle2, X, XCircle } from "lucide-react";
import type { ReactNode } from "react";
import { useEffect, useRef, useState } from "react";
import type { JobStage } from "../types";

export interface StageMilestone {
  key: JobStage;
  label: string;
}

export interface StudioProgressProps {
  /** Primary headline describing the current operation or stage. */
  stageTitle: string;
  /** Optional item title shown in the kicker (e.g. song name). */
  titlePrefix?: string;
  /** Optional secondary detail message shown below the progress bar. */
  subtitle?: string;
  /** Progress value in 0..1 (ignored visually when indeterminate is true). */
  progress?: number;
  status?: "running" | "done" | "error" | "cancelled";
  indeterminate?: boolean;
  /** Optional ordered milestones rendered as a connected stepper (desktop) and capsule track (mobile). */
  stages?: StageMilestone[];
  activeStageIdx?: number;
  /** Unique identifier used to reset the elapsed timer when a new job starts. */
  resetKey?: string;
  compact?: boolean;
  onCancel?: () => void;
  cancelling?: boolean;
  onDismiss?: () => void;
  actionSlot?: ReactNode;
  t?: Record<string, string>;
}

function formatElapsed(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function useElapsedSeconds(active: boolean, resetKey: string): { seconds: number; hasStarted: boolean } {
  const [state, setState] = useState<{ key: string; elapsed: number; hasStarted: boolean }>({
    key: resetKey,
    elapsed: 0,
    hasStarted: false,
  });
  const startedAtRef = useRef<{ key: string; ms: number; wasActive: boolean } | null>(null);

  useEffect(() => {
    let nextRef = startedAtRef.current;
    if (!nextRef || nextRef.key !== resetKey) {
      nextRef = { key: resetKey, ms: Date.now(), wasActive: active };
    } else if (active && !nextRef.wasActive) {
      nextRef = { key: resetKey, ms: Date.now(), wasActive: true };
    } else if (!active && nextRef.wasActive) {
      nextRef = { ...nextRef, wasActive: false };
    }
    startedAtRef.current = nextRef;

    if (!active) {
      // Freeze final elapsed when the same job finishes/errors; reset only on a new job key.
      setState((prev) =>
        prev.key === resetKey ? prev : { key: resetKey, elapsed: 0, hasStarted: false }
      );
      return undefined;
    }

    const startMs = nextRef.ms;
    const tick = () => {
      const next = Math.max(0, Math.floor((Date.now() - startMs) / 1000));
      setState((prev) =>
        prev.key === resetKey && prev.elapsed === next && prev.hasStarted
          ? prev
          : { key: resetKey, elapsed: next, hasStarted: true }
      );
    };
    tick();
    const id = window.setInterval(tick, 1000);
    return () => window.clearInterval(id);
  }, [active, resetKey]);

  return state.key === resetKey
    ? { seconds: state.elapsed, hasStarted: state.hasStarted }
    : { seconds: 0, hasStarted: false };
}

function LiveEqualizer() {
  return (
    <span className="vs-eq-bars" aria-hidden="true">
      <span className="vs-eq-bar" />
      <span className="vs-eq-bar" />
      <span className="vs-eq-bar" />
      <span className="vs-eq-bar" />
      <span className="vs-eq-bar" />
    </span>
  );
}

export function StudioProgressBar({
  stageTitle,
  titlePrefix,
  subtitle,
  progress = 0,
  status = "running",
  indeterminate = false,
  stages,
  activeStageIdx = -1,
  resetKey = "default",
  compact = false,
  onCancel,
  cancelling = false,
  onDismiss,
  actionSlot,
  t,
}: StudioProgressProps) {
  const isError = status === "error";
  const isCancelled = status === "cancelled";
  const isDone = status === "done";
  const isRunning = !isError && !isCancelled && !isDone;
  const { seconds: elapsedSec, hasStarted } = useElapsedSeconds(isRunning, resetKey);

  const clampedPct = Math.round(Math.max(0, Math.min(1, progress)) * 100);
  const [lastRunningPct, setLastRunningPct] = useState<{ key: string; pct: number | null }>({
    key: resetKey,
    pct: null,
  });

  useEffect(() => {
    if (!isRunning) {
      setLastRunningPct((prev) => (prev.key === resetKey ? prev : { key: resetKey, pct: null }));
      return;
    }
    setLastRunningPct((prev) =>
      prev.key === resetKey && prev.pct === clampedPct ? prev : { key: resetKey, pct: clampedPct }
    );
  }, [isRunning, resetKey, clampedPct]);

  const savedErrorPct = lastRunningPct.key === resetKey ? lastRunningPct.pct : null;
  const displayPct = isDone
    ? 100
    : isError || isCancelled
      ? savedErrorPct !== null && savedErrorPct < 100
        ? savedErrorPct
        : clampedPct > 0 && clampedPct < 100
          ? clampedPct
          : 0
      : clampedPct;
  const isIndeterminate = indeterminate && isRunning;
  const hideCap = isIndeterminate || displayPct < 4;
  const showElapsed = !isError && !isCancelled && (isRunning || hasStarted);
  const showPercent = !isIndeterminate && !isError && !isCancelled;

  const stepPrefix = t?.processingStepPrefix || "Step";
  const completeLabel = t?.progressCompleteLabel || "Complete";
  const cancelledLabel = t?.processingCancelledTitle || "Cancelled";
  const workingLabel = t?.progressWorkingLabel || "Working";
  const queuedLabel = t?.stageQueued || "Queued";
  const nextLabel = t?.progressNextLabel || "Next";
  const closeLabel = t?.closeBtn || "Close";
  const cancelLabel = t?.cancelBtn || "Cancel";
  const cancellingLabel = t?.cancellingLabel || "Cancelling...";
  const stateDoneSr = t?.stageStateDone || "done";
  const stateFailedSr = t?.stageStateFailed || "failed";

  const hasStages = Boolean(stages && stages.length > 0);
  const totalSteps = stages?.length ?? 0;
  const resolvedIdx = isDone
    ? Math.max(0, totalSteps - 1)
    : activeStageIdx >= 0
      ? Math.min(activeStageIdx, Math.max(0, totalSteps - 1))
      : -1;
  const hasResolvedStage = resolvedIdx >= 0;
  const stepNumber = hasStages && hasResolvedStage ? Math.min(totalSteps, resolvedIdx + 1) : 0;
  const railPct =
    totalSteps > 1 && hasResolvedStage
      ? Math.round((resolvedIdx / (totalSteps - 1)) * 100)
      : isDone
        ? 100
        : 0;
  const railInsetPct = totalSteps > 0 ? 100 / (2 * totalSteps) : 0;
  const currentStage = hasStages && hasResolvedStage ? stages![resolvedIdx] : null;
  const nextStage =
    hasStages && isRunning && resolvedIdx + 1 < totalSteps ? stages![resolvedIdx + 1] : null;

  const rawKickerPrefix = isDone
    ? completeLabel
    : isCancelled
      ? cancelledLabel
      : isError
        ? currentStage?.label || ""
        : hasStages
          ? hasResolvedStage
            ? `${stepPrefix} ${stepNumber} / ${totalSteps}`
            : queuedLabel
          : workingLabel;
  const baseKicker =
    (isRunning || isCancelled) &&
    rawKickerPrefix.trim().toLowerCase() === stageTitle.trim().toLowerCase()
      ? ""
      : rawKickerPrefix;
  const kickerPrefix =
    titlePrefix && titlePrefix.trim()
      ? baseKicker
        ? `${titlePrefix.trim()} · ${baseKicker}`
        : titlePrefix.trim()
      : baseKicker;
  const showDetail = Boolean(
    subtitle &&
      subtitle.trim() &&
      subtitle.trim().toLowerCase() !== stageTitle.trim().toLowerCase() &&
      subtitle.trim().toLowerCase() !== kickerPrefix.trim().toLowerCase()
  );
  const liveAnnouncement = isError
    ? `${currentStage ? `${currentStage.label} — ` : ""}${stageTitle}${showDetail ? `. ${subtitle}` : ""}`
    : kickerPrefix && kickerPrefix !== stageTitle
      ? `${kickerPrefix}: ${stageTitle}`
      : stageTitle;
  const mobileCurrentLabel = currentStage?.label || (isError || isCancelled ? "" : queuedLabel);

  if (compact) {
    return (
      <div className="vs-well p-3.5 space-y-2.5">
        <span
          key={isError ? "alert" : "status"}
          className="sr-only"
          role={isError ? "alert" : "status"}
          aria-live={isError ? "assertive" : "polite"}
        >
          {liveAnnouncement}
        </span>

        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            {isError ? (
              <AlertCircle
                className="w-4 h-4 shrink-0"
                style={{ color: "var(--danger)" }}
                aria-hidden="true"
              />
            ) : isCancelled ? (
              <XCircle
                className="w-4 h-4 shrink-0"
                style={{ color: "var(--ink-muted)" }}
                aria-hidden="true"
              />
            ) : isDone ? (
              <CheckCircle2
                className="w-4 h-4 shrink-0"
                style={{ color: "var(--success)" }}
                aria-hidden="true"
              />
            ) : (
              <LiveEqualizer />
            )}
            <span className="text-xs font-semibold truncate" style={{ color: "var(--ink-primary)" }}>
              {stageTitle}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {!isError && !isCancelled && (
              <span
                className="text-xs font-mono tabular-nums"
                style={{ color: "var(--ink-muted)" }}
                aria-hidden={isIndeterminate ? true : undefined}
              >
                {isIndeterminate ? formatElapsed(elapsedSec) : `${displayPct}%`}
              </span>
            )}
            {isRunning && onCancel && (
              <button
                type="button"
                disabled={cancelling}
                onClick={onCancel}
                className="px-2.5 py-0.5 rounded-full text-[11px] font-medium border cursor-pointer disabled:opacity-50"
                style={{
                  backgroundColor: "transparent",
                  borderColor: "var(--border-strong)",
                  color: "var(--danger)",
                }}
              >
                {cancelling ? cancellingLabel : cancelLabel}
              </button>
            )}
          </div>
        </div>

        <div
          {...(isError || isCancelled
            ? { "aria-hidden": true }
            : {
                role: "progressbar",
                "aria-label": stageTitle,
                "aria-valuemin": 0,
                "aria-valuemax": 100,
                "aria-valuenow": isIndeterminate ? undefined : displayPct,
              })}
          className="vs-progress-track vs-progress-track-sm"
        >
          <div
            className="vs-progress-fill"
            data-status={status}
            data-active={isRunning ? "true" : "false"}
            data-indeterminate={isIndeterminate ? "true" : "false"}
            data-hide-cap={hideCap ? "true" : "false"}
            style={{ width: isIndeterminate ? undefined : `${displayPct}%` }}
          />
        </div>

        {showDetail && (
          <p className="text-[11px] leading-snug" style={{ color: isError ? "var(--danger)" : "var(--ink-muted)" }}>
            {subtitle}
          </p>
        )}
      </div>
    );
  }

  return (
    <section className="vs-card p-5 sm:p-6 space-y-4">
      <span
        key={isError ? "alert" : "status"}
        className="sr-only"
        role={isError ? "alert" : "status"}
        aria-live={isError ? "assertive" : "polite"}
      >
        {liveAnnouncement}
      </span>

      {/* Top Row: Live Equalizer / Status + Stage Headline + Hero Tabular % */}
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-start gap-3 min-w-0">
          <div className="pt-1 shrink-0">
            {isError ? (
              <AlertCircle
                className="w-5 h-5"
                style={{ color: "var(--danger)" }}
                aria-hidden="true"
              />
            ) : isCancelled ? (
              <XCircle
                className="w-5 h-5"
                style={{ color: "var(--ink-muted)" }}
                aria-hidden="true"
              />
            ) : isDone ? (
              <CheckCircle2
                className="w-5 h-5"
                style={{ color: "var(--success)" }}
                aria-hidden="true"
              />
            ) : (
              <LiveEqualizer />
            )}
          </div>
          <div className="min-w-0 space-y-0.5">
            {kickerPrefix && (
              <p
                className="text-[11px] font-mono font-medium uppercase tracking-wider tabular-nums"
                style={{ color: isError ? "var(--danger)" : isDone ? "var(--success)" : "var(--ink-muted)" }}
              >
                {kickerPrefix}
                {showElapsed && (
                  <span aria-hidden="true">{` · ${formatElapsed(elapsedSec)}`}</span>
                )}
              </p>
            )}
            <h2 className="text-sm sm:text-base font-semibold leading-snug">
              {stageTitle}
            </h2>
          </div>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          {showPercent && (
            <span
              className="text-2xl sm:text-3xl font-bold font-mono tabular-nums leading-none"
              style={{ color: isDone ? "var(--success)" : "var(--ink-primary)" }}
            >
              {displayPct}
              <span className="text-sm font-medium ml-0.5" style={{ color: "var(--ink-muted)" }}>
                %
              </span>
            </span>
          )}
          {isRunning && onCancel && (
            <button
              type="button"
              disabled={cancelling}
              onClick={onCancel}
              className="px-3 py-1.5 rounded-full text-xs font-medium border cursor-pointer disabled:opacity-50"
              style={{
                backgroundColor: "transparent",
                borderColor: "var(--border-strong)",
                color: "var(--danger)",
              }}
            >
              {cancelling ? cancellingLabel : cancelLabel}
            </button>
          )}
          {(isDone || isError || isCancelled) && onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium cursor-pointer"
            >
              {closeLabel}
            </button>
          )}
        </div>
      </div>

      {/* Sculpted Studio Progress Rail */}
      <div
        {...(isError || isCancelled
          ? { "aria-hidden": true }
          : {
              role: "progressbar",
              "aria-label": stageTitle,
              "aria-valuemin": 0,
              "aria-valuemax": 100,
              "aria-valuenow": isIndeterminate ? undefined : displayPct,
            })}
        className="vs-progress-track"
      >
        {/* Subtle studio meter reference ticks */}
        <span aria-hidden="true" className="vs-progress-tick" style={{ left: "25%" }} />
        <span aria-hidden="true" className="vs-progress-tick" style={{ left: "50%" }} />
        <span aria-hidden="true" className="vs-progress-tick" style={{ left: "75%" }} />
        <div
          className="vs-progress-fill"
          data-status={status}
          data-active={isRunning ? "true" : "false"}
          data-indeterminate={isIndeterminate ? "true" : "false"}
          data-hide-cap={hideCap ? "true" : "false"}
          style={{ width: isIndeterminate ? undefined : `${displayPct}%` }}
        />
      </div>

      {/* Connected Milestone Stepper (desktop) + Segmented Capsule Bar (mobile) */}
      {hasStages && stages && (
        <>
          <div className="hidden sm:block relative pt-1">
            {totalSteps > 1 && (
              <div
                aria-hidden="true"
                className="absolute top-[12px] h-[2px] rounded-full"
                style={{
                  left: `${railInsetPct}%`,
                  right: `${railInsetPct}%`,
                  backgroundColor: "var(--progress-track)",
                }}
              >
                <div
                  className="h-full rounded-full transition-all duration-300 ease-out"
                  style={{
                    width: `${railPct}%`,
                    backgroundColor: isError
                      ? "var(--danger)"
                      : isCancelled
                        ? "var(--ink-muted)"
                        : isDone
                          ? "var(--success)"
                          : "var(--accent)",
                  }}
                />
              </div>
            )}

            <ol className="relative flex items-start justify-between m-0 p-0 list-none">
              {stages.map((st, idx) => {
                const completed = isDone || (hasResolvedStage && idx < resolvedIdx);
                const current = isRunning && hasResolvedStage && idx === resolvedIdx;
                const failed = isError && hasResolvedStage && idx === resolvedIdx;
                const dotColor = failed
                  ? "var(--danger-ink)"
                  : completed
                    ? "var(--success-ink)"
                    : "var(--accent-ink)";
                const stepStateSr = failed
                  ? ` (${stateFailedSr})`
                  : completed
                    ? ` (${stateDoneSr})`
                    : "";
                return (
                  <li
                    key={st.key}
                    aria-current={current ? "step" : undefined}
                    className="flex flex-col items-center gap-1.5 min-w-0 flex-1 px-0.5"
                  >
                    <span
                      aria-hidden="true"
                      className={`w-[18px] h-[18px] rounded-full flex items-center justify-center transition-colors duration-200 ${
                        current ? "vs-step-dot-active" : ""
                      }`}
                      style={{
                        backgroundColor: failed
                          ? "var(--danger)"
                          : completed
                            ? "var(--success)"
                            : current
                              ? "var(--accent)"
                              : "var(--card)",
                        border:
                          completed || current || failed
                            ? "none"
                            : "1.5px solid var(--control-border)",
                        color: dotColor,
                      }}
                    >
                      {failed && <X className="w-2.5 h-2.5" strokeWidth={3} />}
                      {completed && <Check className="w-2.5 h-2.5" strokeWidth={3} />}
                      {current && (
                        <span
                          className="w-1.5 h-1.5 rounded-full"
                          style={{ backgroundColor: "var(--accent-ink)" }}
                        />
                      )}
                    </span>
                    <span
                      className="text-[11px] leading-tight text-center truncate max-w-full"
                      style={{
                        color: failed
                          ? "var(--danger)"
                          : current
                            ? "var(--ink-primary)"
                            : completed
                              ? "var(--ink-secondary)"
                              : "var(--ink-muted)",
                        fontWeight: current ? 600 : 500,
                      }}
                    >
                      {st.label}
                      {stepStateSr && <span className="sr-only">{stepStateSr}</span>}
                    </span>
                  </li>
                );
              })}
            </ol>
          </div>

          <div className="sm:hidden space-y-1.5">
            <div className="flex items-center gap-1" aria-hidden="true">
              {stages.map((st, idx) => {
                const completed = isDone || (hasResolvedStage && idx < resolvedIdx);
                const current = isRunning && hasResolvedStage && idx === resolvedIdx;
                const failed = isError && hasResolvedStage && idx === resolvedIdx;
                return (
                  <span
                    key={st.key}
                    className={`h-1.5 rounded-full transition-all duration-200 ${current ? "flex-[1.6]" : "flex-1"}`}
                    style={{
                      backgroundColor: failed
                        ? "var(--danger)"
                        : completed
                          ? "var(--success)"
                          : current
                            ? "var(--accent)"
                            : "var(--progress-track)",
                    }}
                  />
                );
              })}
            </div>
            {(mobileCurrentLabel || nextStage) && (
              <p className="text-[11px] flex items-center justify-between gap-2 tabular-nums" style={{ color: "var(--ink-muted)" }}>
                <span className="font-semibold truncate min-w-0" style={{ color: isError ? "var(--danger)" : "var(--ink-secondary)" }}>
                  {mobileCurrentLabel}
                </span>
                {nextStage && (
                  <span className="truncate min-w-0 text-right">
                    {nextLabel}: {nextStage.label}
                  </span>
                )}
              </p>
            )}
          </div>
        </>
      )}

      {(showDetail || actionSlot) && (
        <div className="flex flex-wrap items-center justify-between gap-3 pt-0.5">
          {showDetail && (
            <p className="text-xs leading-relaxed" style={{ color: isError ? "var(--danger)" : "var(--ink-muted)" }}>
              {subtitle}
            </p>
          )}
          {actionSlot}
        </div>
      )}
    </section>
  );
}
