import { Check } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { EnhanceFileFlow } from "../components/karaoke/EnhanceFileFlow";
import { RecordStep } from "../components/karaoke/RecordStep";
import { ResultExportStep } from "../components/karaoke/ResultExportStep";
import { SyncSettingsStep } from "../components/karaoke/SyncSettingsStep";
import { TrackStep } from "../components/karaoke/TrackStep";
import { useWavRecorder } from "../hooks/useWavRecorder";
import type { JobStatus, KaraokeTrackInfo, ScaleMode, VocalStyle } from "../types";

interface KaraokePageProps {
  t: Record<string, string>;
}

type StudioMode = "youtube" | "upload";
type StepNum = 1 | 2 | 3 | 4;

export function KaraokePage({ t }: KaraokePageProps) {
  const recorder = useWavRecorder();
  const pollTimerRef = useRef<number | null>(null);
  const pollGenRef = useRef(0);
  const submitGenRef = useRef(0);
  const mountedRef = useRef(true);

  const [mode, setMode] = useState<StudioMode>("youtube");
  const [step, setStep] = useState<StepNum>(1);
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
  const [job, setJob] = useState<JobStatus | null>(null);

  const stopPolling = useCallback(() => {
    pollGenRef.current += 1;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      submitGenRef.current += 1;
      stopPolling();
    };
  }, [stopPolling]);

  const handleModeSwitch = (nextMode: StudioMode) => {
    if (nextMode === mode) return;
    if (mode === "youtube" && recorder.isRecording) {
      void recorder.stop();
    }
    setMode(nextMode);
  };

  const startPollingJob = useCallback(
    (jobId: string) => {
      if (!mountedRef.current) return;
      stopPolling();
      const myGen = pollGenRef.current;
      let transientErrors = 0;

      const scheduleNext = () => {
        pollTimerRef.current = window.setTimeout(() => {
          void pollOnce();
        }, 650);
      };

      const pollOnce = async () => {
        if (!mountedRef.current || pollGenRef.current !== myGen) return;
        try {
          const latest = await api.getJobStatus(jobId);
          if (!mountedRef.current || pollGenRef.current !== myGen) return;
          transientErrors = 0;
          setJob(latest);
          if (latest.status === "done" || latest.status === "error") {
            stopPolling();
            return;
          }
          scheduleNext();
        } catch (err) {
          if (!mountedRef.current || pollGenRef.current !== myGen) return;
          transientErrors += 1;
          if (transientErrors < 3) {
            scheduleNext();
            return;
          }
          stopPolling();
          const msg = err instanceof Error ? err.message : "Lost connection while polling job status.";
          setSubmitError(msg);
          setJob((prev) =>
            prev && prev.status !== "done"
              ? { ...prev, status: "error", stage: "error", error_message: msg }
              : prev
          );
        }
      };

      void pollOnce();
    },
    [stopPolling]
  );

  const handleTrackReady = (prepared: KaraokeTrackInfo) => {
    submitGenRef.current += 1;
    const trackChanged = track !== null && prepared.track_id !== track.track_id;
    setTrack(prepared);
    setKeyOverride(prepared.detected_key);
    setScaleOverride(prepared.detected_scale);
    if (trackChanged) {
      recorder.reset();
      setLatencyOffsetMs(0);
    }
    stopPolling();
    setJob(null);
    setSubmitting(false);
    setSubmitError(null);
  };

  const handleProcess = async () => {
    if (!track || !recorder.recording || submitting) return;
    submitGenRef.current += 1;
    const mySubmitGen = submitGenRef.current;
    setSubmitting(true);
    setSubmitError(null);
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

      const submitted = await api.processKaraokeJob(fd);
      if (!mountedRef.current || submitGenRef.current !== mySubmitGen) return;
      setJob(submitted);
      setStep(4);
      startPollingJob(submitted.job_id || submitted.id);
    } catch (err) {
      if (mountedRef.current && submitGenRef.current === mySubmitGen) {
        setSubmitError(err instanceof Error ? err.message : "Failed to start processing job.");
      }
    } finally {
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
      completed: Boolean(job),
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

        {submitError && !(step === 4 && job?.status === "error") && (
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
            onAdjustSettings={() => setStep(3)}
            t={t}
          />
        )}
      </div>
    </div>
  );
}
