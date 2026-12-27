import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { RecordStep } from "../components/karaoke/RecordStep";
import { ResultExportStep } from "../components/karaoke/ResultExportStep";
import { SyncSettingsStep } from "../components/karaoke/SyncSettingsStep";
import { TrackStep } from "../components/karaoke/TrackStep";
import { useWavRecorder } from "../hooks/useWavRecorder";
import type { JobStatus, KaraokeTrackInfo, ScaleMode } from "../types";

interface KaraokePageProps {
  t: Record<string, string>;
}

type StepNum = 1 | 2 | 3 | 4;

export function KaraokePage({ t }: KaraokePageProps) {
  const recorder = useWavRecorder();
  const pollTimerRef = useRef<number | null>(null);

  const [step, setStep] = useState<StepNum>(1);
  const [track, setTrack] = useState<KaraokeTrackInfo | null>(null);
  const [keyOverride, setKeyOverride] = useState("C");
  const [scaleOverride, setScaleOverride] = useState<ScaleMode>("major");
  const [latencyOffsetMs, setLatencyOffsetMs] = useState(0);
  const [correctionStrength, setCorrectionStrength] = useState(0.7);
  const [reverbAmount, setReverbAmount] = useState(0.25);
  const [vocalGainDb, setVocalGainDb] = useState(0);

  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);

  const pollGenRef = useRef(0);

  const stopPolling = useCallback(() => {
    pollGenRef.current += 1;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => stopPolling();
  }, [stopPolling]);

  const startPollingJob = useCallback(
    (jobId: string) => {
      stopPolling();
      const myGen = pollGenRef.current;
      let transientErrors = 0;

      const scheduleNext = () => {
        pollTimerRef.current = window.setTimeout(() => {
          void pollOnce();
        }, 650);
      };

      const pollOnce = async () => {
        if (pollGenRef.current !== myGen) return;
        try {
          const latest = await api.getJobStatus(jobId);
          if (pollGenRef.current !== myGen) return;
          transientErrors = 0;
          setJob(latest);
          if (latest.status === "done" || latest.status === "error") {
            stopPolling();
            return;
          }
          scheduleNext();
        } catch (err) {
          if (pollGenRef.current !== myGen) return;
          transientErrors += 1;
          if (transientErrors < 3) {
            scheduleNext();
            return;
          }
          stopPolling();
          setSubmitError(err instanceof Error ? err.message : "Lost connection while polling job status.");
        }
      };

      void pollOnce();
    },
    [stopPolling]
  );

  const handleTrackReady = (prepared: KaraokeTrackInfo) => {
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
    setSubmitError(null);
  };

  const handleProcess = async () => {
    if (!track || !recorder.recording) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const fd = new FormData();
      fd.append("track_id", track.track_id);
      fd.append("raw_vocal", recorder.recording.wavBlob, "raw_vocal.wav");
      fd.append("latency_offset_ms", String(latencyOffsetMs));
      fd.append("key_override", keyOverride);
      fd.append("scale_override", scaleOverride);
      fd.append("correction_strength", String(correctionStrength));
      fd.append("reverb_amount", String(reverbAmount));
      fd.append("vocal_gain_db", String(vocalGainDb));

      const submitted = await api.processKaraokeJob(fd);
      setJob(submitted);
      setStep(4);
      startPollingJob(submitted.job_id || submitted.id);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Failed to start processing job.");
    } finally {
      setSubmitting(false);
    }
  };

  const steps: { num: StepNum; label: string; enabled: boolean }[] = [
    { num: 1, label: t.karaokeStepTrack, enabled: true },
    { num: 2, label: t.karaokeStepRecord, enabled: Boolean(track) },
    { num: 3, label: t.karaokeStepSync, enabled: Boolean(track && recorder.recording) },
    { num: 4, label: t.karaokeStepResult, enabled: Boolean(job) },
  ];

  return (
    <div className="space-y-6">
      <header className="space-y-1">
        <h1 className="text-xl sm:text-2xl font-semibold tracking-tight">{t.karaokeTitle}</h1>
        <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
          {t.karaokeSubtitle}
        </p>
      </header>

      <nav
        aria-label="Karaoke Studio steps"
        className="grid grid-cols-2 sm:grid-cols-4 gap-2"
      >
        {steps.map((s) => {
          const active = step === s.num;
          return (
            <button
              key={s.num}
              type="button"
              disabled={!s.enabled}
              onClick={() => setStep(s.num)}
              className="px-3.5 py-2.5 rounded-xl text-left transition-colors disabled:opacity-45 disabled:cursor-not-allowed"
              style={{
                backgroundColor: active ? "var(--card)" : "var(--surface-soft)",
                border: `1px solid ${active ? "var(--accent)" : "var(--border-hairline)"}`,
                color: active ? "var(--ink-primary)" : "var(--ink-secondary)",
              }}
            >
              <span
                className="block text-[11px] font-semibold tabular-nums"
                style={{ color: active ? "var(--accent)" : "var(--ink-muted)" }}
              >
                Step {s.num}
              </span>
              <span className="text-xs sm:text-sm font-medium truncate block">{s.label}</span>
            </button>
          );
        })}
      </nav>

      {submitError && (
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
          onNext={() => setStep(3)}
          t={t}
        />
      )}

      {step === 3 && track && recorder.recording && (
        <SyncSettingsStep
          track={track}
          recording={recorder.recording}
          latencyOffsetMs={latencyOffsetMs}
          correctionStrength={correctionStrength}
          reverbAmount={reverbAmount}
          vocalGainDb={vocalGainDb}
          onChangeParams={(next) => {
            if (next.latencyOffsetMs !== undefined) setLatencyOffsetMs(next.latencyOffsetMs);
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
          onAdjustSettings={() => setStep(3)}
          t={t}
        />
      )}
    </div>
  );
}
