import { AlertTriangle, Loader2 } from "lucide-react";
import { useEffect, useRef } from "react";
import { JOB_LABEL_KEYS, useJobs } from "../jobs";

interface LeaveProcessingModalProps {
  t: Record<string, string>;
}

export function LeaveProcessingModal({ t }: LeaveProcessingModalProps) {
  const { pendingLeave, stayOnScreen, keepInBackgroundAndLeave, cancelAndLeave } = useJobs();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const primaryBtnRef = useRef<HTMLButtonElement | null>(null);
  const previouslyFocusedRef = useRef<HTMLElement | null>(null);

  const isOpen = Boolean(pendingLeave);
  const errorKey = pendingLeave?.error;

  useEffect(() => {
    if (!isOpen) return undefined;
    previouslyFocusedRef.current = document.activeElement as HTMLElement | null;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    primaryBtnRef.current?.focus();
    return () => {
      document.body.style.overflow = prevOverflow;
      previouslyFocusedRef.current?.focus?.();
      previouslyFocusedRef.current = null;
    };
  }, [isOpen]);

  useEffect(() => {
    if (errorKey) {
      primaryBtnRef.current?.focus();
    }
  }, [errorKey]);

  useEffect(() => {
    if (!isOpen) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        stayOnScreen();
        return;
      }
      if (e.key === "Tab" && dialogRef.current) {
        const focusable = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusable.length === 0) {
          e.preventDefault();
          dialogRef.current.focus();
          return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        const active = document.activeElement;
        if (!dialogRef.current.contains(active) || active === dialogRef.current) {
          e.preventDefault();
          (e.shiftKey ? last : first).focus();
        } else if (e.shiftKey && active === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && active === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, stayOnScreen]);

  if (!pendingLeave) return null;

  const hasUpload = pendingLeave.uploads.length > 0;
  const hasJobs = pendingLeave.jobs.length > 0;
  const isMixed = hasUpload && hasJobs;
  const items = [
    ...pendingLeave.uploads.map((u) => ({
      id: `upload-${u.id}`,
      label: u.label,
      pct: null as number | null,
    })),
    ...pendingLeave.jobs.map((j) => ({
      id: `job-${j.id}`,
      label: j.title || t[JOB_LABEL_KEYS[j.job_type]] || j.message || j.stage,
      pct: Math.round(Math.max(0, Math.min(1, j.progress)) * 100),
    })),
  ];

  const titleText = isMixed
    ? t.leaveUploadAndProcessingTitle
    : hasUpload
      ? t.leaveUploadTitle
      : t.leaveProcessingTitle;
  const descText = isMixed
    ? t.leaveUploadAndProcessingDesc
    : hasUpload
      ? t.leaveUploadDesc
      : t.leaveProcessingDesc;
  const cancelLabel = isMixed
    ? t.cancelAllLeaveBtn
    : hasUpload
      ? t.cancelUploadLeaveBtn
      : t.cancelProcessingLeaveBtn;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: "rgba(0, 0, 0, 0.58)" }}
      onClick={stayOnScreen}
    >
      <div
        ref={dialogRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby="vs-leave-modal-title"
        aria-describedby="vs-leave-modal-desc"
        className="vs-card w-full max-w-md p-6 space-y-5 outline-none"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start gap-3">
          <div
            className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
            style={{ backgroundColor: "var(--accent-soft)", color: "var(--accent)" }}
          >
            <AlertTriangle className="w-5 h-5" aria-hidden="true" />
          </div>
          <div className="min-w-0 space-y-1">
            <h2 id="vs-leave-modal-title" className="text-base font-semibold">
              {titleText}
            </h2>
            <p id="vs-leave-modal-desc" className="text-sm leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
              {descText}
            </p>
          </div>
        </div>

        <ul className="space-y-1.5 m-0 p-0 list-none">
          {items.map((item) => (
            <li
              key={item.id}
              className="vs-well px-3 py-2 flex items-center justify-between gap-3 text-xs"
            >
              <span className="font-medium truncate">{item.label}</span>
              {item.pct !== null && (
                <span className="font-mono tabular-nums shrink-0" style={{ color: "var(--ink-muted)" }}>
                  {item.pct}%
                </span>
              )}
            </li>
          ))}
        </ul>

        {pendingLeave.error && (
          <p role="alert" className="text-xs" style={{ color: "var(--danger)" }}>
            {pendingLeave.error.message || t.cancelFailedError}
          </p>
        )}

        <div className="flex flex-col-reverse sm:flex-row sm:flex-wrap sm:items-center sm:justify-end gap-2">
          <button
            type="button"
            disabled={pendingLeave.isCancelling}
            onClick={stayOnScreen}
            ref={!hasJobs ? primaryBtnRef : undefined}
            className={
              !hasJobs
                ? "vs-btn-primary px-4 py-2 text-xs font-semibold cursor-pointer disabled:opacity-50"
                : "vs-btn-secondary px-4 py-2 text-xs font-medium cursor-pointer disabled:opacity-50"
            }
          >
            {t.stayHereBtn}
          </button>

          <button
            type="button"
            disabled={pendingLeave.isCancelling}
            onClick={() => void cancelAndLeave()}
            className="px-4 py-2 rounded-full text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 border"
            style={{
              backgroundColor: "transparent",
              borderColor: "var(--danger)",
              color: "var(--danger)",
            }}
          >
            {pendingLeave.isCancelling && (
              <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
            )}
            {cancelLabel}
          </button>

          {hasJobs && (
            <button
              ref={primaryBtnRef}
              type="button"
              disabled={pendingLeave.isCancelling}
              onClick={keepInBackgroundAndLeave}
              className="vs-btn-primary px-4 py-2 text-xs font-semibold cursor-pointer disabled:opacity-50"
            >
              {isMixed ? t.cancelUploadKeepJobsBtn : t.keepInBackgroundBtn}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
