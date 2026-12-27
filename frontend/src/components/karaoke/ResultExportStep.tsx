import { AlertCircle, CheckCircle2, Download, Loader2, Pause, Play, SlidersHorizontal } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type { JobStage, JobStatus, KaraokeJobResult } from "../../types";
import { formatTime } from "../../types";

interface ResultExportStepProps {
  job: JobStatus | null;
  onAdjustSettings: () => void;
  t: Record<string, string>;
}

const DSP_STAGES: { key: JobStage; label: string }[] = [
  { key: "sync_cleanup", label: "Sync & Cleanup" },
  { key: "pitch_correction", label: "Pitch Correction" },
  { key: "studio_mix", label: "Studio Mix & Glue" },
  { key: "exporting", label: "MP3 Export" },
  { key: "done", label: "Ready" },
];

export function ResultExportStep({ job, onAdjustSettings, t }: ResultExportStepProps) {
  const [variant, setVariant] = useState<"raw" | "enhanced">("enhanced");
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [audioError, setAudioError] = useState<string | null>(null);

  const rawAudioRef = useRef<HTMLAudioElement | null>(null);
  const enhAudioRef = useRef<HTMLAudioElement | null>(null);

  const result = job?.status === "done" ? (job.result as unknown as KaraokeJobResult | null) : null;

  const syncPlayState = useCallback((nextVariant: "raw" | "enhanced") => {
    const rawEl = rawAudioRef.current;
    const enhEl = enhAudioRef.current;
    if (!rawEl || !enhEl) return;
    rawEl.muted = nextVariant !== "raw";
    enhEl.muted = nextVariant !== "enhanced";
  }, []);

  useEffect(() => {
    syncPlayState(variant);
  }, [syncPlayState, variant]);

  useEffect(() => {
    const enh = enhAudioRef.current;
    const raw = rawAudioRef.current;
    return () => {
      enh?.pause();
      raw?.pause();
    };
  }, [result?.enhanced_audio_url]);

  const handleTogglePlay = async () => {
    const rawEl = rawAudioRef.current;
    const enhEl = enhAudioRef.current;
    if (!rawEl || !enhEl) return;
    setAudioError(null);

    if (isPlaying) {
      rawEl.pause();
      enhEl.pause();
      setIsPlaying(false);
      return;
    }
    try {
      rawEl.currentTime = enhEl.currentTime;
      syncPlayState(variant);
      await Promise.all([rawEl.play(), enhEl.play()]);
      setIsPlaying(true);
    } catch (err) {
      rawEl.pause();
      enhEl.pause();
      setIsPlaying(false);
      setAudioError(err instanceof Error ? err.message : "Could not play audio preview.");
    }
  };

  const handleSeek = (sec: number) => {
    const rawEl = rawAudioRef.current;
    const enhEl = enhAudioRef.current;
    if (enhEl) enhEl.currentTime = sec;
    if (rawEl) rawEl.currentTime = sec;
    setCurrentTime(sec);
  };

  const handleSwitchVariant = (next: "raw" | "enhanced") => {
    const rawEl = rawAudioRef.current;
    const enhEl = enhAudioRef.current;
    if (rawEl && enhEl && Math.abs(rawEl.currentTime - enhEl.currentTime) > 0.04) {
      const target = enhEl.currentTime;
      rawEl.currentTime = target;
    }
    setVariant(next);
    syncPlayState(next);
  };

  if (!job) {
    return (
      <section className="vs-card p-6 text-center text-sm" style={{ color: "var(--ink-secondary)" }}>
        Process a vocal take from Step 3 to hear and export your studio mix.
      </section>
    );
  }

  const pct = Math.round(job.progress * 100);
  const activeIdx = DSP_STAGES.findIndex((s) => s.key === job.stage);
  const isError = job.status === "error";
  const isDone = job.status === "done";

  return (
    <div className="space-y-5">
      <section className="vs-card p-5 space-y-4" role="status" aria-live="polite">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            {isError ? (
              <AlertCircle className="w-4 h-4 shrink-0" style={{ color: "var(--danger)" }} />
            ) : isDone ? (
              <CheckCircle2 className="w-4 h-4 shrink-0" style={{ color: "var(--success)" }} />
            ) : (
              <Loader2 className="w-4 h-4 shrink-0 animate-spin" style={{ color: "var(--accent)" }} />
            )}
            <span className="text-sm font-medium truncate">
              {isError ? job.error_message || job.message : job.message}
            </span>
          </div>
          <span className="text-xs font-semibold tabular-nums" style={{ color: "var(--ink-secondary)" }}>
            {pct}%
          </span>
        </div>

        <div className="h-1.5 w-full rounded-full overflow-hidden" style={{ backgroundColor: "var(--surface-soft)" }}>
          <div
            className="h-full rounded-full transition-all duration-200"
            style={{
              width: `${Math.max(4, pct)}%`,
              backgroundColor: isError ? "var(--danger)" : isDone ? "var(--success)" : "var(--accent)",
            }}
          />
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {DSP_STAGES.map((st, idx) => {
            const completed = isDone || (activeIdx >= 0 && idx < activeIdx);
            const current = !isDone && !isError && idx === activeIdx;
            return (
              <span
                key={st.key}
                className="text-xs px-2.5 py-0.5 rounded-full"
                style={{
                  backgroundColor: current
                    ? "color-mix(in srgb, var(--accent) 18%, transparent)"
                    : "var(--surface-soft)",
                  color: current ? "var(--accent)" : completed ? "var(--success)" : "var(--ink-muted)",
                  fontWeight: current ? 600 : 500,
                }}
              >
                {st.label}
              </span>
            );
          })}
        </div>
      </section>

      {result && (
        <section className="vs-card p-6 space-y-5">
          {/* Hidden dual synchronized audio elements for instant gapless A/B switching */}
          <audio
            ref={enhAudioRef}
            src={result.enhanced_audio_url}
            preload="auto"
            onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
            onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime || 0)}
            onEnded={() => {
              setIsPlaying(false);
              rawAudioRef.current?.pause();
            }}
          />
          <audio ref={rawAudioRef} src={result.raw_audio_url} preload="auto" muted />

          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-semibold tracking-tight truncate">{result.title}</h2>
            <div
              className="inline-flex rounded-full p-1"
              style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
              role="tablist"
              aria-label="A/B audio comparison"
            >
              <button
                type="button"
                role="tab"
                aria-selected={variant === "raw"}
                onClick={() => handleSwitchVariant("raw")}
                className="px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors"
                style={{
                  backgroundColor: variant === "raw" ? "var(--card)" : "transparent",
                  color: variant === "raw" ? "var(--ink-primary)" : "var(--ink-muted)",
                }}
              >
                {t.rawVoiceLabel}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={variant === "enhanced"}
                onClick={() => handleSwitchVariant("enhanced")}
                className="px-3.5 py-1.5 rounded-full text-xs font-semibold transition-colors"
                style={{
                  backgroundColor: variant === "enhanced" ? "var(--accent)" : "transparent",
                  color: variant === "enhanced" ? "var(--accent-ink)" : "var(--ink-muted)",
                }}
              >
                {t.enhancedLabel}
              </button>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => void handleTogglePlay()}
              aria-label={isPlaying ? "Pause playback" : "Play playback"}
              className="vs-btn-primary w-10 h-10 flex items-center justify-center shrink-0"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
            </button>
            <input
              type="range"
              min={0}
              max={Math.max(0.1, duration || result.metrics.duration_sec)}
              step={0.1}
              value={currentTime}
              onChange={(e) => handleSeek(Number(e.target.value))}
              aria-label="Seek audio"
              className="flex-1"
            />
            <span className="text-xs font-medium tabular-nums shrink-0" style={{ color: "var(--ink-secondary)" }}>
              {formatTime(currentTime)} / {formatTime(duration || result.metrics.duration_sec)}
            </span>
          </div>

          {audioError && (
            <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
              {audioError}
            </p>
          )}

          <div
            className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-4 border-y text-xs"
            style={{ borderColor: "var(--border-hairline)" }}
          >
            <div>
              <span className="block" style={{ color: "var(--ink-muted)" }}>
                Scale / Tuning
              </span>
              <span className="font-semibold tabular-nums">
                {result.metrics.key_used} {result.metrics.scale_used} ({result.metrics.tuning_offset_cents >= 0 ? "+" : ""}
                {result.metrics.tuning_offset_cents}¢)
              </span>
            </div>
            <div>
              <span className="block" style={{ color: "var(--ink-muted)" }}>
                Notes Tuned
              </span>
              <span className="font-semibold tabular-nums">
                {result.metrics.notes_corrected} / {result.metrics.notes_detected} (avg {result.metrics.mean_abs_shift_cents}¢)
              </span>
            </div>
            <div>
              <span className="block" style={{ color: "var(--ink-muted)" }}>
                Loudness / Peak
              </span>
              <span className="font-semibold tabular-nums">
                {result.metrics.integrated_lufs} LUFS · {result.metrics.true_peak_dbfs} dBFS
              </span>
            </div>
            <div>
              <span className="block" style={{ color: "var(--ink-muted)" }}>
                DSP Backends
              </span>
              <span className="font-semibold">
                {result.metrics.shifter_backend} · {result.metrics.fx_backend}
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              onClick={onAdjustSettings}
              className="vs-btn-secondary px-4 py-2 text-xs font-medium inline-flex items-center gap-1.5"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              {t.adjustSettingsBtn}
            </button>
            <a
              href={result.download_url}
              download
              className="vs-btn-primary px-5 py-2.5 text-sm inline-flex items-center gap-2"
            >
              <Download className="w-4 h-4" />
              {t.downloadMp3Btn}
            </a>
          </div>
        </section>
      )}
    </div>
  );
}
