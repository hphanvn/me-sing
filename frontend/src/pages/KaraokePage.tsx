import { Check } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { ActiveJobRow } from "../components/ActiveJobsBanner";
import { EnhanceFileFlow } from "../components/karaoke/EnhanceFileFlow";
import { RecordStep } from "../components/karaoke/RecordStep";
import { ResultExportStep } from "../components/karaoke/ResultExportStep";
import { SyncSettingsStep } from "../components/karaoke/SyncSettingsStep";
import { TrackStep } from "../components/karaoke/TrackStep";
import { useWavRecorder } from "../hooks/useWavRecorder";
import { isActiveJobStatus, useJobs } from "../jobs";
import type { KaraokeTrackInfo, ScaleMode, VocalStyle } from "../types";

interface KaraokePageProps {
  t: Record<string, string>;
}

type StudioMode = "youtube" | "upload";
type StepNum = 1 | 2 | 3 | 4;

const KARAOKE_JOB_STORAGE_KEY = "vs-karaoke-job";

export function KaraokePage({ t }: KaraokePageProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const recorder = useWavRecorder();
  const {
    activeJobs,
    jobsById,
    cancellingIds,
    trackJob,
    refreshActiveJobs,
    cancelJob,
    beginClientUpload,
  } = useJobs();
  const submitGenRef = useRef(0);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const hydratedJobIdRef = useRef<string | null>(null);
  const manualSelectionRef = useRef(false);
  const mountedRef = useRef(true);

  const initialTab: StudioMode = searchParams.get("tab") === "upload" ? "upload" : "youtube";
  const [mode, setMode] = useState<StudioMode>(initialTab);
  const [jobId, setJobId] = useState<string | null>(() =>
    window.sessionStorage.getItem(KARAOKE_JOB_STORAGE_KEY)
  );
  const [step, setStep] = useState<StepNum>(() =>
    window.sessionStorage.getItem(KARAOKE_JOB_STORAGE_KEY) ? 4 : 1
  );
  const [track, setTrack] = useState<KaraokeTrackInfo | null>(null);
  const [keyOverride, setKeyOverride] = useState("C");
  const [scaleOverride, setScaleOverride] = useState<ScaleMode>("major");
  const [latencyOffsetMs, setLatencyOffsetMs] = useState(0);
  const [vocalStyle, setVocalStyle] = useState<VocalStyle>("natural");
  const [correctionStrength, setCorrectionStrength] = useState(0.7);
  const [reverbAmount, setReverbAmount] = useState(0.25);
  const [vocalGainDb, setVocalGainDb] = useState(0);

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const job = jobId ? jobsById[jobId] ?? null : null;

  useEffect(() => {
    const paramTab = searchParams.get("tab");
    const paramJob = searchParams.get("job");
    setMode(paramTab === "upload" ? "upload" : "youtube");
    if (paramTab !== "upload" && paramJob) {
      manualSelectionRef.current = true;
      if (paramJob !== jobId) {
        window.sessionStorage.setItem(KARAOKE_JOB_STORAGE_KEY, paramJob);
        hydratedJobIdRef.current = null;
        setJobId(paramJob);
      }
      setStep(4);
      const next = new URLSearchParams(searchParams);
      next.delete("job");
      setSearchParams(next, { replace: true });
    }
  }, [jobId, searchParams, setSearchParams]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      submitGenRef.current += 1;
      uploadAbortRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (mode !== "youtube" || searchParams.get("job") || manualSelectionRef.current) return;
    const activeKaraoke = activeJobs.find((j) => j.job_type === "karaoke_enhance");
    if (!activeKaraoke) return;
    const current = jobId ? jobsById[jobId] : undefined;
    if (!jobId || !current || !isActiveJobStatus(current.status)) {
      if (jobId !== activeKaraoke.id) {
        window.sessionStorage.setItem(KARAOKE_JOB_STORAGE_KEY, activeKaraoke.id);
        hydratedJobIdRef.current = activeKaraoke.id;
        setJobId(activeKaraoke.id);
        setStep(4);
      }
    }
  }, [activeJobs, jobId, jobsById, mode, searchParams]);

  useEffect(() => {
    if (!jobId) return undefined;
    if (hydratedJobIdRef.current === jobId) return undefined;
    if (jobsById[jobId]) {
      hydratedJobIdRef.current = jobId;
      setStep(4);
      return undefined;
    }
    let cancelled = false;
    void api
      .getJobStatus(jobId)
      .then((fetched) => {
        if (cancelled) return;
        hydratedJobIdRef.current = fetched.id;
        trackJob(fetched);
        setStep(4);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 404) {
          window.sessionStorage.removeItem(KARAOKE_JOB_STORAGE_KEY);
          hydratedJobIdRef.current = null;
          setJobId(null);
          setStep((prev) => (prev === 4 ? 1 : prev));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [jobId, jobsById, trackJob]);

  const handleModeSwitch = (nextMode: StudioMode) => {
    if (nextMode === mode) return;
    if (mode === "youtube" && recorder.isRecording) {
      void recorder.stop();
    }
    setMode(nextMode);
    setSearchParams(nextMode === "upload" ? { tab: "upload" } : {}, { replace: true });
  };

  const handleTrackReady = (prepared: KaraokeTrackInfo) => {
    submitGenRef.current += 1;
    manualSelectionRef.current = true;
    const trackChanged = track !== null && prepared.track_id !== track.track_id;
    setTrack(prepared);
    setKeyOverride(prepared.detected_key);
    setScaleOverride(prepared.detected_scale);
    if (trackChanged) {
      recorder.reset();
      setLatencyOffsetMs(0);
    }
    window.sessionStorage.removeItem(KARAOKE_JOB_STORAGE_KEY);
    hydratedJobIdRef.current = null;
    setJobId(null);
    setSubmitting(false);
    setSubmitError(null);
  };

  const handleProcess = async () => {
    if (!track || !recorder.recording || submitting) return;
    submitGenRef.current += 1;
    const mySubmitGen = submitGenRef.current;
    setSubmitting(true);
    setSubmitError(null);
    const controller = new AbortController();
    uploadAbortRef.current = controller;
    const endUpload = beginClientUpload(track.title, "/karaoke", controller);
    try {
      const fd = new FormData();
      fd.append("track_id", track.track_id);
      fd.append("raw_vocal", recorder.recording.wavBlob, "raw_vocal.wav");
      fd.append("latency_offset_ms", String(latencyOffsetMs));
      fd.append("key_override", keyOverride);
      fd.append("scale_override", scaleOverride);
      fd.append("vocal_style", vocalStyle);
      fd.append("correction_strength", String(correctionStrength));
      fd.append("reverb_amount", String(reverbAmount));
      fd.append("vocal_gain_db", String(vocalGainDb));

      const submitted = await api.processKaraokeJob(fd, controller.signal);
      if (!mountedRef.current || submitGenRef.current !== mySubmitGen) return;
      manualSelectionRef.current = false;
      const id = submitted.job_id || submitted.id;
      window.sessionStorage.setItem(KARAOKE_JOB_STORAGE_KEY, id);
      hydratedJobIdRef.current = id;
      trackJob(submitted);
      setJobId(id);
      setStep(4);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        void refreshActiveJobs();
      } else if (mountedRef.current && submitGenRef.current === mySubmitGen) {
        setSubmitError(err instanceof Error ? err.message : "Failed to start processing job.");
      }
    } finally {
      endUpload();
      if (uploadAbortRef.current === controller) uploadAbortRef.current = null;
      if (mountedRef.current && submitGenRef.current === mySubmitGen) {
        setSubmitting(false);
      }
    }
  };

  const steps: { num: StepNum; label: string; enabled: boolean; completed: boolean }[] = [
    { num: 1, label: t.karaokeStepTrack, enabled: true, completed: Boolean(track) },
    { num: 2, label: t.karaokeStepRecord, enabled: Boolean(track), completed: Boolean(recorder.recording) },
    {
      num: 3,
      label: t.karaokeStepSync,
      enabled: Boolean(track && recorder.recording),
      completed: Boolean(job && job.status !== "cancelled" && job.status !== "error"),
    },
    { num: 4, label: t.karaokeStepResult, enabled: Boolean(job), completed: job?.status === "done" },
  ];

  const handleModeKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const next: StudioMode = mode === "youtube" ? "upload" : "youtube";
      handleModeSwitch(next);
      const list = e.currentTarget.parentElement;
      list?.querySelector<HTMLButtonElement>(`[data-mode="${next}"]`)?.focus();
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-7">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <h1 className="text-2xl sm:text-3xl font-bold leading-tight">{t.karaokeTitle}</h1>
          <p className="text-sm max-w-[60ch]" style={{ color: "var(--ink-secondary)" }}>
            {t.karaokeSubtitle}
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Karaoke Studio mode"
          className="grid grid-cols-2 w-full sm:inline-flex sm:w-auto rounded-full p-1 shrink-0"
          style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
        >
          <button
            type="button"
            role="tab"
            data-mode="youtube"
            aria-selected={mode === "youtube"}
            tabIndex={mode === "youtube" ? 0 : -1}
            onClick={() => handleModeSwitch("youtube")}
            onKeyDown={handleModeKeyDown}
            className="vs-press px-3 sm:px-3.5 py-1.5 rounded-full text-xs font-semibold text-center whitespace-nowrap cursor-pointer"
            style={{
              backgroundColor: mode === "youtube" ? "var(--card)" : "transparent",
              color: mode === "youtube" ? "var(--ink-primary)" : "var(--ink-secondary)",
              border: mode === "youtube" ? "1px solid var(--border-hairline)" : "1px solid transparent",
              boxShadow: mode === "youtube" ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
            }}
          >
            <span className="sm:hidden">{t.modeYoutubeShort}</span>
            <span className="hidden sm:inline">{t.modeYoutubeKaraoke}</span>
          </button>
          <button
            type="button"
            role="tab"
            data-mode="upload"
            aria-selected={mode === "upload"}
            tabIndex={mode === "upload" ? 0 : -1}
            onClick={() => handleModeSwitch("upload")}
            onKeyDown={handleModeKeyDown}
            className="vs-press px-3 sm:px-3.5 py-1.5 rounded-full text-xs font-semibold text-center whitespace-nowrap cursor-pointer"
            style={{
              backgroundColor: mode === "upload" ? "var(--card)" : "transparent",
              color: mode === "upload" ? "var(--ink-primary)" : "var(--ink-secondary)",
              border: mode === "upload" ? "1px solid var(--border-hairline)" : "1px solid transparent",
              boxShadow: mode === "upload" ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
            }}
          >
            <span className="sm:hidden">{t.modeEnhanceShort}</span>
            <span className="hidden sm:inline">{t.modeEnhanceExisting}</span>
          </button>
        </div>
      </header>

      {/* INVARIANT: Use CSS hidden instead of conditional unmount so switching tabs never drops an active upload or polling job. */}
      <div hidden={mode !== "upload"}>
        <EnhanceFileFlow isActive={mode === "upload"} t={t} />
      </div>

      <div hidden={mode !== "youtube"} className="space-y-6">
        <nav aria-label="Karaoke Studio steps" className="space-y-2 pb-1">
          {/* Mobile 4-segment workflow progress bar */}
          <div className="grid grid-cols-4 gap-1.5 sm:hidden" aria-hidden="true">
            {steps.map((s) => (
              <span
                key={s.num}
                className="h-1.5 rounded-full transition-colors duration-200"
                style={{
                  backgroundColor:
                    s.num < step || (s.completed && s.num !== step)
                      ? "var(--success)"
                      : s.num === step
                        ? "var(--accent)"
                        : "var(--progress-track)",
                }}
              />
            ))}
          </div>

          <div className="relative grid grid-cols-4 sm:flex sm:items-center sm:justify-between gap-1 sm:gap-2">
            {/* Desktop continuous progress rail */}
            <div
              aria-hidden="true"
              className="hidden sm:block absolute left-6 right-6 top-[16px] h-1 rounded-full overflow-hidden pointer-events-none"
              style={{ backgroundColor: "var(--progress-track)" }}
            >
              <div
                className="h-full rounded-full"
                style={{
                  width: `${Math.round(((step - 1) / 3) * 100)}%`,
                  background: "linear-gradient(90deg, var(--success) 0%, var(--accent) 100%)",
                  transition: "width calc(380ms / var(--fg-rate)) var(--fg-curve)",
                }}
              />
            </div>

            {steps.map((s) => {
              const active = step === s.num;
              const done = s.completed && !active;
              return (
                <button
                  key={s.num}
                  type="button"
                  disabled={!s.enabled}
                  aria-current={active ? "step" : undefined}
                  onClick={() => setStep(s.num)}
                  className="vs-press relative z-10 flex flex-col sm:flex-row items-center gap-1.5 sm:gap-2 px-1 sm:px-2.5 py-1 rounded-full disabled:cursor-not-allowed cursor-pointer min-w-0"
                  style={{ backgroundColor: "var(--canvas)" }}
                >
                  <span
                    className={`w-7 h-7 rounded-full flex items-center justify-center text-xs font-mono font-semibold tabular-nums shrink-0 ${
                      active ? "vs-step-dot-active" : ""
                    }`}
                    style={{
                      backgroundColor: active
                        ? "var(--accent)"
                        : done
                          ? "var(--success)"
                          : "var(--surface-soft)",
                      color: active
                        ? "var(--accent-ink)"
                        : done
                          ? "var(--success-ink)"
                          : "var(--ink-muted)",
                      border: `1px solid ${active || done ? "transparent" : "var(--border-hairline)"}`,
                    }}
                  >
                    {done ? <Check className="w-3.5 h-3.5" strokeWidth={2.5} aria-hidden="true" /> : s.num}
                  </span>
                  <span
                    className="text-[11px] sm:text-xs font-medium text-center leading-tight sm:whitespace-nowrap max-w-full"
                    style={{
                      color: active
                        ? "var(--ink-primary)"
                        : !s.enabled
                          ? "var(--ink-muted)"
                          : "var(--ink-secondary)",
                    }}
                  >
                    {s.label}
                  </span>
                </button>
              );
            })}
          </div>
        </nav>

        {mode === "youtube" && (() => {
          const otherActiveKaraokeJobs = activeJobs.filter(
            (j) => j.job_type === "karaoke_enhance" && !(step === 4 && jobId === j.id)
          );
          if (otherActiveKaraokeJobs.length === 0) return null;
          return (
            <div className="space-y-2">
              {otherActiveKaraokeJobs.map((j) => (
                <ActiveJobRow
                  key={j.id}
                  job={j}
                  cancelling={Boolean(cancellingIds[j.id])}
                  onView={() => {
                    manualSelectionRef.current = true;
                    window.sessionStorage.setItem(KARAOKE_JOB_STORAGE_KEY, j.id);
                    hydratedJobIdRef.current = j.id;
                    setJobId(j.id);
                    setStep(4);
                  }}
                  onCancel={() => void cancelJob(j.id).catch(() => {})}
                  t={t}
                />
              ))}
            </div>
          );
        })()}

        {submitError && !(step === 4 && (job?.status === "error" || job?.status === "cancelled")) && (
          <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
            {submitError}
          </p>
        )}

        {step === 1 && (
          <TrackStep
            track={track}
            keyOverride={keyOverride}
            scaleOverride={scaleOverride}
            onTrackReady={handleTrackReady}
            onOverrideChange={(k, sc) => {
              setKeyOverride(k);
              setScaleOverride(sc);
            }}
            onNext={() => setStep(2)}
            t={t}
          />
        )}

        {step === 2 && track && (
          <RecordStep
            track={track}
            recorder={recorder}
            isActive={mode === "youtube"}
            onNext={() => setStep(3)}
            t={t}
          />
        )}

        {step === 3 && track && recorder.recording && (
          <SyncSettingsStep
            track={track}
            recording={recorder.recording}
            isActive={mode === "youtube"}
            latencyOffsetMs={latencyOffsetMs}
            vocalStyle={vocalStyle}
            correctionStrength={correctionStrength}
            reverbAmount={reverbAmount}
            vocalGainDb={vocalGainDb}
            onChangeParams={(next) => {
              if (next.latencyOffsetMs !== undefined) setLatencyOffsetMs(next.latencyOffsetMs);
              if (next.vocalStyle !== undefined) setVocalStyle(next.vocalStyle);
              if (next.correctionStrength !== undefined) setCorrectionStrength(next.correctionStrength);
              if (next.reverbAmount !== undefined) setReverbAmount(next.reverbAmount);
              if (next.vocalGainDb !== undefined) setVocalGainDb(next.vocalGainDb);
            }}
            onProcess={() => void handleProcess()}
            submitting={submitting}
            t={t}
          />
        )}

        {step === 4 && (
          <ResultExportStep
            job={job}
            isActive={mode === "youtube"}
            onAdjustSettings={() => {
              manualSelectionRef.current = true;
              const terminal = Boolean(job && !isActiveJobStatus(job.status));
              if (!track || !recorder.recording || terminal) {
                window.sessionStorage.removeItem(KARAOKE_JOB_STORAGE_KEY);
                hydratedJobIdRef.current = null;
                setJobId(null);
              }
              if (track && recorder.recording) {
                setStep(3);
              } else {
                setStep(1);
              }
            }}
            onCancel={
              job && isActiveJobStatus(job.status)
                ? () => void cancelJob(job.id).catch(() => {})
                : undefined
            }
            cancelling={Boolean(job && cancellingIds[job.id])}
            t={t}
          />
        )}
      </div>
    </div>
  );
}
