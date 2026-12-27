import type { ReactNode } from "react";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useBlocker, useLocation } from "react-router-dom";
import { ApiError, api, subscribeToJob } from "../api/client";
import type { JobStatus } from "../types";

export interface ClientUpload {
  id: string;
  label: string;
  route: string;
  controller: AbortController;
}

export interface PendingLeaveState {
  jobs: JobStatus[];
  uploads: ClientUpload[];
  isCancelling: boolean;
  error: { message?: string } | null;
}

export const JOB_LABEL_KEYS: Record<string, string> = {
  separate: "stageSeparating",
  import_youtube: "stageDownloading",
  render_solo: "stageConvertingVoice",
  render_duet: "stageConvertingVoice",
  render_enhance: "stageStudioMix",
  remix: "stageMixing",
  karaoke_enhance: "stagePitchCorrection",
  enhance_file: "stagePitchCorrection",
};

interface JobsContextValue {
  jobsById: Record<string, JobStatus>;
  activeJobs: JobStatus[];
  backgroundCompletedJobs: JobStatus[];
  clientUploads: ClientUpload[];
  cancellingIds: Record<string, boolean>;
  cancelError: { message?: string } | null;
  clearCancelError: () => void;
  pendingLeave: PendingLeaveState | null;
  trackJob: (job: JobStatus) => void;
  subscribeTerminal: (cb: (job: JobStatus) => void) => () => void;
  refreshActiveJobs: () => Promise<void>;
  cancelJob: (jobId: string) => Promise<JobStatus | null>;
  dismissJob: (jobId: string) => void;
  dismissBackgroundNotice: (jobId: string) => void;
  getProjectActiveJob: (projectId: string | undefined) => JobStatus | null;
  beginClientUpload: (label: string, route: string, controller: AbortController) => () => void;
  stayOnScreen: () => void;
  keepInBackgroundAndLeave: () => void;
  cancelAndLeave: () => Promise<void>;
}

const JobsContext = createContext<JobsContextValue | null>(null);

export function isActiveJobStatus(status: JobStatus["status"]): boolean {
  return status === "queued" || status === "running";
}

export function isTerminalJobStatus(status: JobStatus["status"]): boolean {
  return status === "done" || status === "error" || status === "cancelled";
}

export function getJobRoute(job: JobStatus): string {
  if (job.job_type === "enhance_file") {
    return `/karaoke?tab=upload&job=${encodeURIComponent(job.id)}`;
  }
  if (job.job_type === "karaoke_enhance") {
    return `/karaoke?tab=youtube&job=${encodeURIComponent(job.id)}`;
  }
  if (job.job_type === "separate" || job.job_type === "import_youtube") return "/projects";
  return `/projects/${job.project_id}`;
}

export function jobOwnedByPath(job: JobStatus, pathname: string, search = ""): boolean {
  if (job.job_type === "separate" || job.job_type === "import_youtube") {
    return pathname === "/projects" || pathname === `/projects/${job.project_id}`;
  }
  if (job.job_type === "enhance_file") {
    const tab = new URLSearchParams(search).get("tab");
    return pathname === "/karaoke" && tab === "upload";
  }
  if (job.job_type === "karaoke_enhance") {
    const tab = new URLSearchParams(search).get("tab");
    return pathname === "/karaoke" && tab !== "upload";
  }
  return pathname === `/projects/${job.project_id}`;
}

/** Route-level ownership ignoring karaoke ?tab= so switching tabs never bypasses leave confirmation. */
export function jobOwnedByRoute(job: JobStatus, pathname: string): boolean {
  if (job.job_type === "separate" || job.job_type === "import_youtube") {
    return pathname === "/projects" || pathname === `/projects/${job.project_id}`;
  }
  if (job.job_type === "enhance_file" || job.job_type === "karaoke_enhance") {
    return pathname === "/karaoke";
  }
  return pathname === `/projects/${job.project_id}`;
}

function isNotFoundError(err: unknown): boolean {
  return err instanceof ApiError && err.status === 404;
}

export function JobsProvider({ children }: { children: ReactNode }) {
  const location = useLocation();
  const [jobsById, setJobsById] = useState<Record<string, JobStatus>>({});
  const [cancellingIds, setCancellingIds] = useState<Record<string, boolean>>({});
  const [cancelError, setCancelError] = useState<{ message?: string } | null>(null);
  const [clientUploads, setClientUploads] = useState<ClientUpload[]>([]);
  const [backgroundCompletedIds, setBackgroundCompletedIds] = useState<string[]>([]);
  const [isCancellingLeave, setIsCancellingLeave] = useState(false);
  const [leaveError, setLeaveError] = useState<{ message?: string } | null>(null);

  const mountedRef = useRef(true);
  const jobsRef = useRef<Record<string, JobStatus>>({});
  const subsRef = useRef<Map<string, () => void>>(new Map());
  const pollTimersRef = useRef<Map<string, number>>(new Map());
  const abortReconcileTimerRef = useRef<number | null>(null);
  const backgroundedIdsRef = useRef<Set<string>>(new Set());
  const dismissedIdsRef = useRef<Set<string>>(new Set());
  const terminalListenersRef = useRef<Set<(job: JobStatus) => void>>(new Set());
  const pathnameRef = useRef(location.pathname);
  const searchRef = useRef(location.search);
  const proceedingRef = useRef(false);
  const uploadSeqRef = useRef(0);

  pathnameRef.current = location.pathname;
  searchRef.current = location.search;
  jobsRef.current = jobsById;

  const clearCancelError = useCallback(() => {
    setCancelError(null);
  }, []);

  const subscribeTerminal = useCallback((cb: (job: JobStatus) => void) => {
    terminalListenersRef.current.add(cb);
    return () => {
      terminalListenersRef.current.delete(cb);
    };
  }, []);

  const stopWatching = useCallback((jobId: string) => {
    const unsub = subsRef.current.get(jobId);
    if (unsub) {
      unsub();
      subsRef.current.delete(jobId);
    }
    const timer = pollTimersRef.current.get(jobId);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      pollTimersRef.current.delete(jobId);
    }
  }, []);

  const dismissJob = useCallback(
    (jobId: string) => {
      dismissedIdsRef.current.add(jobId);
      stopWatching(jobId);
      backgroundedIdsRef.current.delete(jobId);
      setBackgroundCompletedIds((ids) => ids.filter((id) => id !== jobId));
      setJobsById((prev) => {
        if (!(jobId in prev)) return prev;
        const next = { ...prev };
        delete next[jobId];
        jobsRef.current = next;
        return next;
      });
    },
    [stopWatching]
  );

  const applyJobSnapshot = useCallback(
    (incoming: JobStatus) => {
      if (!mountedRef.current || dismissedIdsRef.current.has(incoming.id)) return;
      const prev = jobsRef.current[incoming.id];
      // Never regress a terminal job back to queued/running from a stale fetch or SSE frame.
      if (prev && isTerminalJobStatus(prev.status) && isActiveJobStatus(incoming.status)) {
        return;
      }
      const nextMap = { ...jobsRef.current, [incoming.id]: incoming };
      jobsRef.current = nextMap;
      setJobsById(nextMap);

      if (isTerminalJobStatus(incoming.status)) {
        stopWatching(incoming.id);
        const becameTerminal = Boolean(prev && isActiveJobStatus(prev.status));
        if (becameTerminal) {
          for (const listener of Array.from(terminalListenersRef.current)) {
            listener(incoming);
          }
          backgroundedIdsRef.current.delete(incoming.id);
          if (
            !jobOwnedByPath(incoming, pathnameRef.current, searchRef.current) &&
            incoming.status !== "cancelled"
          ) {
            setBackgroundCompletedIds((ids) =>
              ids.includes(incoming.id) ? ids : [...ids, incoming.id]
            );
          }
        }
      }
    },
    [stopWatching]
  );

  const startFallbackPoll = useCallback(
    (jobId: string) => {
      if (
        !mountedRef.current ||
        dismissedIdsRef.current.has(jobId) ||
        pollTimersRef.current.has(jobId)
      ) {
        return;
      }
      let consecutiveFailures = 0;

      const tick = async () => {
        pollTimersRef.current.delete(jobId);
        if (!mountedRef.current || dismissedIdsRef.current.has(jobId)) return;
        const current = jobsRef.current[jobId];
        if (current && isTerminalJobStatus(current.status)) {
          stopWatching(jobId);
          return;
        }
        try {
          const latest = await api.getJobStatus(jobId);
          consecutiveFailures = 0;
          applyJobSnapshot(latest);
          if (isActiveJobStatus(latest.status) && mountedRef.current) {
            const id = window.setTimeout(() => {
              void tick();
            }, 1500);
            pollTimersRef.current.set(jobId, id);
          }
        } catch (err) {
          if (isNotFoundError(err)) {
            dismissJob(jobId);
            return;
          }
          consecutiveFailures += 1;
          if (consecutiveFailures < 5 && mountedRef.current) {
            const id = window.setTimeout(() => {
              void tick();
            }, 2000);
            pollTimersRef.current.set(jobId, id);
          }
        }
      };

      const id = window.setTimeout(() => {
        void tick();
      }, 1500);
      pollTimersRef.current.set(jobId, id);
    },
    [applyJobSnapshot, dismissJob, stopWatching]
  );

  const watchJob = useCallback(
    (jobId: string) => {
      if (!mountedRef.current || dismissedIdsRef.current.has(jobId)) return;
      if (subsRef.current.has(jobId) || pollTimersRef.current.has(jobId)) return;
      const unsub = subscribeToJob(
        jobId,
        (evt) => applyJobSnapshot(evt),
        () => {
          unsub();
          subsRef.current.delete(jobId);
          if (dismissedIdsRef.current.has(jobId)) return;
          const cur = jobsRef.current[jobId];
          if (!cur || isActiveJobStatus(cur.status)) {
            startFallbackPoll(jobId);
          }
        }
      );
      subsRef.current.set(jobId, unsub);
    },
    [applyJobSnapshot, startFallbackPoll]
  );

  const trackJob = useCallback(
    (job: JobStatus) => {
      dismissedIdsRef.current.delete(job.id);
      applyJobSnapshot(job);
      if (isActiveJobStatus(job.status)) {
        watchJob(job.id);
      }
    },
    [applyJobSnapshot, watchJob]
  );

  const refreshActiveJobs = useCallback(async () => {
    const preFetchActiveIds = Object.values(jobsRef.current)
      .filter((j) => isActiveJobStatus(j.status))
      .map((j) => j.id);
    try {
      const list = await api.listJobs({ activeOnly: true });
      if (!mountedRef.current) return;
      const activeIdSet = new Set(list.map((j) => j.id));
      for (const job of list) {
        if (dismissedIdsRef.current.has(job.id)) continue;
        applyJobSnapshot(job);
        watchJob(job.id);
      }
      // Only reconcile jobs that were already tracked before listJobs began,
      // so a brand-new job submitted mid-flight is never flagged missing.
      const missingIds = preFetchActiveIds.filter(
        (jid) =>
          !dismissedIdsRef.current.has(jid) &&
          !activeIdSet.has(jid) &&
          jobsRef.current[jid] &&
          isActiveJobStatus(jobsRef.current[jid].status)
      );
      await Promise.all(
        missingIds.map(async (jid) => {
          try {
            const latest = await api.getJobStatus(jid);
            applyJobSnapshot(latest);
          } catch (err) {
            if (isNotFoundError(err)) {
              dismissJob(jid);
            }
          }
        })
      );
    } catch {
      // Transient list error; next visibility/poll tick retries without wiping state.
    }
  }, [applyJobSnapshot, dismissJob, watchJob]);

  const cancelJobInternal = useCallback(
    async (jobId: string, recordBannerError: boolean): Promise<JobStatus | null> => {
      if (recordBannerError) setCancelError(null);
      setCancellingIds((prev) => ({ ...prev, [jobId]: true }));
      try {
        const updated = await api.cancelJob(jobId);
        backgroundedIdsRef.current.delete(jobId);
        setBackgroundCompletedIds((ids) => ids.filter((id) => id !== jobId));
        applyJobSnapshot(updated);
        return updated;
      } catch (err) {
        if (isNotFoundError(err)) {
          dismissJob(jobId);
          return null;
        }
        // Reconcile with server state only if the job already reached a terminal status.
        try {
          const latest = await api.getJobStatus(jobId);
          applyJobSnapshot(latest);
          if (!isActiveJobStatus(latest.status)) {
            return latest;
          }
        } catch (getErr) {
          if (isNotFoundError(getErr)) {
            dismissJob(jobId);
            return null;
          }
        }
        const msg = err instanceof Error ? err.message : undefined;
        if (recordBannerError && mountedRef.current) setCancelError({ message: msg });
        throw err;
      } finally {
        if (mountedRef.current) {
          setCancellingIds((prev) => {
            const next = { ...prev };
            delete next[jobId];
            return next;
          });
        }
      }
    },
    [applyJobSnapshot, dismissJob]
  );

  const cancelJob = useCallback(
    (jobId: string): Promise<JobStatus | null> => cancelJobInternal(jobId, true),
    [cancelJobInternal]
  );

  const dismissBackgroundNotice = useCallback((jobId: string) => {
    setBackgroundCompletedIds((ids) => ids.filter((id) => id !== jobId));
  }, []);

  const schedulePostAbortRefresh = useCallback(() => {
    void refreshActiveJobs();
    if (!mountedRef.current) return;
    if (abortReconcileTimerRef.current !== null) {
      window.clearTimeout(abortReconcileTimerRef.current);
    }
    abortReconcileTimerRef.current = window.setTimeout(() => {
      abortReconcileTimerRef.current = null;
      if (mountedRef.current) {
        void refreshActiveJobs();
      }
    }, 1500);
  }, [refreshActiveJobs]);

  const beginClientUpload = useCallback(
    (label: string, route: string, controller: AbortController) => {
      const id = `upload-${++uploadSeqRef.current}`;
      setClientUploads((prev) => [...prev, { id, label, route, controller }]);
      if (controller.signal.aborted) {
        schedulePostAbortRefresh();
      } else {
        controller.signal.addEventListener("abort", schedulePostAbortRefresh, { once: true });
      }
      return () => {
        controller.signal.removeEventListener("abort", schedulePostAbortRefresh);
        setClientUploads((prev) => prev.filter((item) => item.id !== id));
      };
    },
    [schedulePostAbortRefresh]
  );

  // Clean up SSE streams and fallback polling timers on unmount.
  useEffect(() => {
    mountedRef.current = true;
    const subs = subsRef.current;
    const timers = pollTimersRef.current;
    void refreshActiveJobs();
    return () => {
      mountedRef.current = false;
      for (const unsub of subs.values()) unsub();
      subs.clear();
      for (const timer of timers.values()) window.clearTimeout(timer);
      timers.clear();
      if (abortReconcileTimerRef.current !== null) {
        window.clearTimeout(abortReconcileTimerRef.current);
        abortReconcileTimerRef.current = null;
      }
    };
  }, [refreshActiveJobs]);

  const activeJobs = useMemo(
    () =>
      Object.values(jobsById)
        .filter((j) => isActiveJobStatus(j.status))
        .sort((a, b) => (a.created_at < b.created_at ? 1 : -1)),
    [jobsById]
  );

  const backgroundCompletedJobs = useMemo(
    () =>
      backgroundCompletedIds
        .map((id) => jobsById[id])
        .filter((j): j is JobStatus => Boolean(j && isTerminalJobStatus(j.status))),
    [backgroundCompletedIds, jobsById]
  );

  // Clear backgrounded state and completion notices when the user navigates onto a job's owning route.
  useEffect(() => {
    for (const j of Object.values(jobsRef.current)) {
      if (jobOwnedByPath(j, location.pathname, location.search)) {
        backgroundedIdsRef.current.delete(j.id);
      }
    }
    setBackgroundCompletedIds((ids) => {
      const filtered = ids.filter((id) => {
        const j = jobsRef.current[id];
        return j && !jobOwnedByPath(j, location.pathname, location.search);
      });
      return filtered.length === ids.length ? ids : filtered;
    });
  }, [location.pathname, location.search]);

  // Periodically reconcile active jobs and refresh immediately when tab regains focus.
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void refreshActiveJobs();
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    if (activeJobs.length === 0) {
      return () => document.removeEventListener("visibilitychange", onVisibility);
    }
    const interval = window.setInterval(() => {
      void refreshActiveJobs();
    }, 12000);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.clearInterval(interval);
    };
  }, [activeJobs.length, refreshActiveJobs]);

  // Warn before closing or reloading tab while any upload or processing job is active.
  useEffect(() => {
    if (activeJobs.length === 0 && clientUploads.length === 0) return undefined;
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [activeJobs.length, clientUploads.length]);

  const getProjectActiveJob = useCallback(
    (projectId: string | undefined): JobStatus | null => {
      if (!projectId) return null;
      return activeJobs.find((j) => j.project_id === projectId) ?? null;
    },
    [activeJobs]
  );

  // Block in-app route transitions away from non-backgrounded active jobs or live uploads.
  // Use route-level ownership so switching tabs on /karaoke never bypasses the leave prompt.
  const blocker = useBlocker(({ currentLocation, nextLocation }) => {
    if (currentLocation.pathname === nextLocation.pathname) return false;
    const hasUploadHere = clientUploads.some((u) => u.route === currentLocation.pathname);
    if (hasUploadHere) return true;
    return activeJobs.some(
      (job) =>
        !backgroundedIdsRef.current.has(job.id) &&
        jobOwnedByRoute(job, currentLocation.pathname) &&
        !jobOwnedByRoute(job, nextLocation.pathname)
    );
  });

  useEffect(() => {
    if (blocker.state !== "blocked") {
      proceedingRef.current = false;
    }
  }, [blocker.state]);

  const proceedBlocker = useCallback(() => {
    if (blocker.state !== "blocked" || proceedingRef.current) return;
    proceedingRef.current = true;
    setLeaveError(null);
    setIsCancellingLeave(false);
    blocker.proceed();
  }, [blocker]);

  const pendingLeave = useMemo<PendingLeaveState | null>(() => {
    if (blocker.state !== "blocked") return null;
    const fromPath = location.pathname;
    const toPath = blocker.location.pathname;
    const jobs = activeJobs.filter(
      (job) =>
        !backgroundedIdsRef.current.has(job.id) &&
        jobOwnedByRoute(job, fromPath) &&
        !jobOwnedByRoute(job, toPath)
    );
    const uploads = clientUploads.filter((u) => u.route === fromPath);
    if (jobs.length === 0 && uploads.length === 0) return null;
    return { jobs, uploads, isCancelling: isCancellingLeave, error: leaveError };
  }, [activeJobs, blocker, clientUploads, isCancellingLeave, leaveError, location.pathname]);

  // Auto-proceed if every blocking job/upload finished naturally while the confirm dialog was open.
  useEffect(() => {
    if (blocker.state === "blocked" && !pendingLeave) {
      proceedBlocker();
    }
  }, [blocker.state, pendingLeave, proceedBlocker]);

  const stayOnScreen = useCallback(() => {
    if (isCancellingLeave) return;
    setLeaveError(null);
    if (blocker.state === "blocked") {
      proceedingRef.current = false;
      blocker.reset();
    }
  }, [blocker, isCancellingLeave]);

  const keepInBackgroundAndLeave = useCallback(() => {
    if (!pendingLeave || pendingLeave.jobs.length === 0 || isCancellingLeave) return;
    for (const upload of pendingLeave.uploads) {
      upload.controller.abort();
    }
    for (const job of pendingLeave.jobs) {
      backgroundedIdsRef.current.add(job.id);
    }
    proceedBlocker();
  }, [isCancellingLeave, pendingLeave, proceedBlocker]);

  const cancelAndLeave = useCallback(async () => {
    if (!pendingLeave || isCancellingLeave) return;
    setIsCancellingLeave(true);
    setLeaveError(null);
    try {
      // Cancel server jobs first so a network/500 failure does not irreversibly abort an upload.
      const results = await Promise.allSettled(
        pendingLeave.jobs.map((job) => cancelJobInternal(job.id, false))
      );
      const rejected = results.find((r): r is PromiseRejectedResult => r.status === "rejected");
      if (rejected) {
        const msg = rejected.reason instanceof Error ? rejected.reason.message : undefined;
        setLeaveError({ message: msg });
        return;
      }
      for (const upload of pendingLeave.uploads) {
        upload.controller.abort();
      }
      proceedBlocker();
    } finally {
      if (mountedRef.current) setIsCancellingLeave(false);
    }
  }, [cancelJobInternal, isCancellingLeave, pendingLeave, proceedBlocker]);

  const value = useMemo<JobsContextValue>(
    () => ({
      jobsById,
      activeJobs,
      backgroundCompletedJobs,
      clientUploads,
      cancellingIds,
      cancelError,
      clearCancelError,
      pendingLeave,
      trackJob,
      subscribeTerminal,
      refreshActiveJobs,
      cancelJob,
      dismissJob,
      dismissBackgroundNotice,
      getProjectActiveJob,
      beginClientUpload,
      stayOnScreen,
      keepInBackgroundAndLeave,
      cancelAndLeave,
    }),
    [
      jobsById,
      activeJobs,
      backgroundCompletedJobs,
      clientUploads,
      cancellingIds,
      cancelError,
      clearCancelError,
      pendingLeave,
      trackJob,
      subscribeTerminal,
      refreshActiveJobs,
      cancelJob,
      dismissJob,
      dismissBackgroundNotice,
      getProjectActiveJob,
      beginClientUpload,
      stayOnScreen,
      keepInBackgroundAndLeave,
      cancelAndLeave,
    ]
  );

  return <JobsContext.Provider value={value}>{children}</JobsContext.Provider>;
}

export function useJobs(): JobsContextValue {
  const ctx = useContext(JobsContext);
  if (!ctx) throw new Error("useJobs must be used within JobsProvider");
  return ctx;
}
