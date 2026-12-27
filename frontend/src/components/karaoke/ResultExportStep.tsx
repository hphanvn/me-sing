import {
  AlertCircle,
  ChevronDown,
  Download,
  Loader2,
  Pause,
  Play,
  SlidersHorizontal,
} from "lucide-react";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import type { JobStage, JobStatus, KaraokeJobResult } from "../../types";
import { formatTime } from "../../types";

interface ResultExportStepProps {
  job: JobStatus | null;
  isActive?: boolean;
  onAdjustSettings: () => void;
  rawLabel?: string;
  t: Record<string, string>;
}

const STAGE_LABEL_KEYS: Record<JobStage, string> = {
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
};

const STAGE_LABELS: Record<JobStage, string> = {
  queued: "Queued",
  downloading: "Downloading audio",
  converting: "Converting to 48 kHz studio WAV",
  separating: "Separating vocal and music stems",
  dereverb: "Reducing room echo",
  analyzing: "Analyzing key, scale, and tonal center",
  sync_cleanup: "Aligning timing and cleaning noise",
  pitch_correction: "Applying transparent pitch correction",
  mixing: "Mixing stems",
  studio_mix: "Polishing vocal tone, space, and mix glue",
  exporting: "Mastering to -14 LUFS & exporting 320 kbps MP3",
  done: "Ready",
  error: "Processing failed",
};

const STYLE_LABEL_KEYS: Record<string, string> = {
  natural: "styleNatural",
  studio_pop: "stylePop",
  warm_ballad: "styleBallad",
  acoustic: "styleAcoustic",
};

function stageStepIndex(job: JobStatus): { current: number; total: number } {
  const karaokeOrder: JobStage[] = ["sync_cleanup", "pitch_correction", "studio_mix", "exporting", "done"];
  const enhanceOrder: JobStage[] = [
    "converting",
    "separating",
    "sync_cleanup",
    "analyzing",
    "pitch_correction",
    "studio_mix",
    "exporting",
    "done",
  ];
  const order = job.job_type === "enhance_file" ? enhanceOrder : karaokeOrder;
  const idx = order.indexOf(job.stage);
  return { current: idx >= 0 ? idx + 1 : 1, total: order.length };
}

export function ResultExportStep({ job, isActive = true, onAdjustSettings, rawLabel, t }: ResultExportStepProps) {
  const reportId = useId();
  const [variant, setVariant] = useState<"raw" | "enhanced">("enhanced");
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [waveReady, setWaveReady] = useState(false);
  const [showTechReport, setShowTechReport] = useState(false);

  const rawAudioRef = useRef<HTMLAudioElement | null>(null);
  const enhAudioRef = useRef<HTMLAudioElement | null>(null);
  const waveContainerRef = useRef<HTMLDivElement | null>(null);
  const waveSurferRef = useRef<WaveSurfer | null>(null);
  const playGenRef = useRef(0);
  const pendingRawSeekRef = useRef<number | null>(null);

  const result = job?.status === "done" ? (job.result as unknown as KaraokeJobResult | null) : null;

  const syncRawTime = useCallback((sec: number) => {
    const rawEl = rawAudioRef.current;
    if (!rawEl) return;
    if (rawEl.readyState >= 1) {
      rawEl.currentTime = sec;
      pendingRawSeekRef.current = null;
    } else {
      pendingRawSeekRef.current = sec;
    }
  }, []);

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
    playGenRef.current += 1;
    pendingRawSeekRef.current = null;
    const enh = enhAudioRef.current;
    const raw = rawAudioRef.current;
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setAudioError(null);
    return () => {
      enh?.pause();
      raw?.pause();
    };
  }, [result?.enhanced_audio_url]);

  useEffect(() => {
    if (!isActive) {
      playGenRef.current += 1;
      rawAudioRef.current?.pause();
      enhAudioRef.current?.pause();
      setIsPlaying(false);
    } else if (waveSurferRef.current) {
      // Re-trigger layout measure in case a job finished while this tab was hidden via display:none.
      waveSurferRef.current.setOptions({});
    }
  }, [isActive]);

  // Attach WaveSurfer directly to enhAudioRef so there is only ONE audio engine (zero double-playback echo).
  useEffect(() => {
    const container = waveContainerRef.current;
    const enhEl = enhAudioRef.current;
    if (!container || !enhEl || !result?.enhanced_audio_url) {
      setWaveReady(false);
      return undefined;
    }
    const readPalette = () => {
      const style = getComputedStyle(document.documentElement);
      return {
        waveColor: style.getPropertyValue("--waveform-base").trim() || "#484d5b",
        progressColor: style.getPropertyValue("--waveform-progress").trim() || "#e68e5c",
        cursorColor: style.getPropertyValue("--ink-primary").trim() || "#f4f2ee",
      };
    };

    setWaveReady(false);
    const ws = WaveSurfer.create({
      container,
      media: enhEl,
      height: 88,
      ...readPalette(),
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      normalize: true,
      dragToSeek: true,
    });
    waveSurferRef.current = ws;

    ws.on("ready", () => setWaveReady(true));
    ws.on("error", () => setWaveReady(false));
    ws.on("interaction", (newTime: number) => {
      syncRawTime(newTime);
      setCurrentTime(newTime);
    });

    const observer = new MutationObserver(() => {
      ws.setOptions(readPalette());
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    return () => {
      observer.disconnect();
      ws.destroy();
      waveSurferRef.current = null;
    };
  }, [result?.enhanced_audio_url, syncRawTime]);

  const handleTogglePlay = useCallback(async () => {
    const rawEl = rawAudioRef.current;
    const enhEl = enhAudioRef.current;
    if (!rawEl || !enhEl) return;
    setAudioError(null);

    if (isPlaying) {
      playGenRef.current += 1;
      rawEl.pause();
      enhEl.pause();
      setIsPlaying(false);
      return;
    }
    const myGen = ++playGenRef.current;
    try {
      const atEnd =
        enhEl.ended ||
        (Number.isFinite(enhEl.duration) && enhEl.duration > 0 && enhEl.currentTime >= enhEl.duration - 0.05);
      const targetSec = atEnd ? 0 : enhEl.currentTime;
      if (atEnd) {
        enhEl.currentTime = 0;
        setCurrentTime(0);
      }
      syncRawTime(targetSec);
      syncPlayState(variant);
      await Promise.all([rawEl.play(), enhEl.play()]);
      if (myGen !== playGenRef.current) {
        rawEl.pause();
        enhEl.pause();
        return;
      }
      if (pendingRawSeekRef.current !== null || Math.abs(rawEl.currentTime - enhEl.currentTime) > 0.04) {
        rawEl.currentTime = enhEl.currentTime;
        pendingRawSeekRef.current = null;
      }
      setIsPlaying(true);
    } catch (err) {
      if (myGen !== playGenRef.current || (err instanceof DOMException && err.name === "AbortError")) {
        return;
      }
      rawEl.pause();
      enhEl.pause();
      setIsPlaying(false);
      setAudioError(err instanceof Error ? err.message : "Could not play audio preview.");
    }
  }, [isPlaying, syncPlayState, syncRawTime, variant]);

  const handleSeek = (sec: number) => {
    const enhEl = enhAudioRef.current;
    if (enhEl) enhEl.currentTime = sec;
    syncRawTime(sec);
    setCurrentTime(sec);
  };

  const handleSwitchVariant = useCallback(
    (next: "raw" | "enhanced") => {
      const rawEl = rawAudioRef.current;
      const enhEl = enhAudioRef.current;
      const anchorTime =
        rawEl && enhEl
          ? !rawEl.paused && enhEl.paused
            ? rawEl.currentTime
            : enhEl.currentTime
          : 0;
      if (rawEl && enhEl) {
        if (enhEl.readyState >= 1 && Math.abs(enhEl.currentTime - anchorTime) > 0.04) {
          enhEl.currentTime = anchorTime;
        }
        if (Math.abs(rawEl.currentTime - anchorTime) > 0.04) {
          syncRawTime(anchorTime);
        }
      }
      setVariant(next);
      syncPlayState(next);
      if (isPlaying && rawEl && enhEl) {
        for (const el of [rawEl, enhEl]) {
          const withinBounds = !Number.isFinite(el.duration) || anchorTime < el.duration - 0.05;
          if ((el.paused || el.ended) && withinBounds) {
            void el.play().catch((err: unknown) => {
              if (!(err instanceof DOMException && err.name === "AbortError")) {
                setAudioError(err instanceof Error ? err.message : "Could not play audio preview.");
              }
            });
          }
        }
      }
    },
    [isPlaying, syncPlayState, syncRawTime]
  );

  // Keyboard shortcuts strictly when this tab is visible (ignore modifiers, repeats, inputs/contentEditable)
  useEffect(() => {
    if (!result || !isActive) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el?.isContentEditable) return;
      if (e.code === "Space") {
        if (tag === "BUTTON" || tag === "A") return;
        e.preventDefault();
        void handleTogglePlay();
      } else if (e.key === "a" || e.key === "A") {
        handleSwitchVariant("raw");
      } else if (e.key === "b" || e.key === "B") {
        handleSwitchVariant("enhanced");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleSwitchVariant, handleTogglePlay, isActive, result]);

  if (!job) {
    return (
      <section className="vs-card p-8 text-center text-sm" style={{ color: "var(--ink-secondary)" }}>
        Process a vocal take from Step 3 to audition and export your studio mix.
      </section>
    );
  }

  const pct = Math.round(job.progress * 100);
  const isError = job.status === "error";
  const isDone = job.status === "done";

  if (isError) {
    return (
      <section className="vs-card p-6 sm:p-7 space-y-4" role="alert">
        <div className="flex items-start gap-3">
          <AlertCircle className="w-5 h-5 mt-0.5 shrink-0" style={{ color: "var(--danger)" }} />
          <div className="space-y-1">
            <h2 className="text-base font-semibold">{t.processingFailedTitle || "Processing failed"}</h2>
            <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
              {job.error_message || job.message}
            </p>
          </div>
        </div>
        <div>
          <button
            type="button"
            onClick={onAdjustSettings}
            className="vs-btn-secondary px-4 py-2 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            {t.adjustSettingsBtn}
          </button>
        </div>
      </section>
    );
  }

  if (!isDone || !result) {
    const stepInfo = stageStepIndex(job);
    const stageText = t[STAGE_LABEL_KEYS[job.stage]] || STAGE_LABELS[job.stage] || job.message;
    return (
      <section className="vs-card p-6 sm:p-8 space-y-5" role="status" aria-live="polite">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <Loader2 className="w-5 h-5 shrink-0 animate-spin" style={{ color: "var(--accent)" }} />
            <div className="min-w-0">
              <p className="text-xs font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
                {t.processingStepPrefix} {stepInfo.current} / {stepInfo.total}
              </p>
              <h2 className="text-base font-semibold truncate">{stageText}</h2>
            </div>
          </div>
          <span className="text-sm font-mono font-semibold tabular-nums shrink-0" style={{ color: "var(--ink-secondary)" }}>
            {pct}%
          </span>
        </div>

        <div
          role="progressbar"
          aria-label={stageText}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={pct}
          className="relative h-2 w-full rounded-full overflow-hidden"
          style={{ backgroundColor: "var(--surface-soft)" }}
        >
          <div
            className="vs-processing-sheen relative h-full rounded-full overflow-hidden transition-all duration-300"
            style={{
              width: `${Math.max(5, pct)}%`,
              backgroundColor: "var(--accent)",
            }}
          />
        </div>

        <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
          {job.message}
        </p>
      </section>
    );
  }

  const styleKey = result.metrics.vocal_style ? STYLE_LABEL_KEYS[result.metrics.vocal_style] : undefined;
  const styleLabel = styleKey ? t[styleKey] : t.styleNatural;
  const modeCaption = result.metrics.resolved_mode
    ? `${result.metrics.resolved_mode === "vocal_only" ? t.resolvedModeVocal : t.resolvedModeMixed} · ${styleLabel}`
    : styleLabel;
  const totalSec = duration || result.metrics.duration_sec;

  return (
    <section className="vs-card p-6 sm:p-7 space-y-6">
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
      <audio
        ref={rawAudioRef}
        src={result.raw_audio_url}
        preload="auto"
        muted
        onLoadedMetadata={(e) => {
          if (pendingRawSeekRef.current !== null) {
            e.currentTarget.currentTime = pendingRawSeekRef.current;
            pendingRawSeekRef.current = null;
          }
        }}
      />

      {/* Header + A/B Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="min-w-0 space-y-0.5">
          <h2 className="text-lg sm:text-xl font-semibold truncate">{result.title}</h2>
          <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
            {modeCaption}
          </p>
        </div>

        <div
          className="inline-flex rounded-full p-1 shrink-0"
          style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
          role="tablist"
          aria-label="A/B audio comparison"
        >
          <button
            type="button"
            role="tab"
            aria-selected={variant === "raw"}
            onClick={() => handleSwitchVariant("raw")}
            className="vs-press px-3.5 py-1.5 rounded-full text-xs font-semibold cursor-pointer"
            style={{
              backgroundColor: variant === "raw" ? "var(--card)" : "transparent",
              color: variant === "raw" ? "var(--ink-primary)" : "var(--ink-muted)",
              boxShadow: variant === "raw" ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
            }}
          >
            {rawLabel ?? t.rawVoiceLabel}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={variant === "enhanced"}
            onClick={() => handleSwitchVariant("enhanced")}
            className="vs-press px-3.5 py-1.5 rounded-full text-xs font-semibold cursor-pointer"
            style={{
              backgroundColor: variant === "enhanced" ? "var(--accent)" : "transparent",
              color: variant === "enhanced" ? "var(--accent-ink)" : "var(--ink-muted)",
            }}
          >
            {t.enhancedLabel}
          </button>
        </div>
      </div>

      {/* Unified interactive waveform + play/pause transport */}
      <div className="vs-well p-4 space-y-3">
        <div className="flex items-center gap-3.5">
          <button
            type="button"
            onClick={() => void handleTogglePlay()}
            aria-label={isPlaying ? "Pause playback" : "Play playback"}
            className="vs-btn-primary w-11 h-11 flex items-center justify-center shrink-0 cursor-pointer"
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
          </button>

          <div className="relative flex-1 min-w-0 min-h-[88px] flex items-center">
            <div ref={waveContainerRef} className="w-full cursor-pointer min-h-[88px]" />
            {!waveReady && (
              <div className="absolute inset-0 flex items-center">
                <input
                  type="range"
                  min={0}
                  max={Math.max(0.1, totalSec)}
                  step={0.1}
                  value={currentTime}
                  onChange={(e) => handleSeek(Number(e.target.value))}
                  aria-label="Seek audio"
                  className="vs-range"
                />
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center justify-between gap-2 text-[11px]" style={{ color: "var(--ink-muted)" }}>
          <span className="hidden sm:inline">{t.abShortcutHint}</span>
          <span className="font-mono tabular-nums ml-auto">
            {formatTime(currentTime)} / {formatTime(totalSec)}
          </span>
        </div>
      </div>

      {audioError && (
        <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
          {audioError}
        </p>
      )}

      {/* Clean 3-column human summary */}
      <dl
        className="grid grid-cols-1 sm:grid-cols-3 gap-4 py-4 border-y text-sm"
        style={{ borderColor: "var(--border-hairline)" }}
      >
        <div>
          <dt className="text-xs" style={{ color: "var(--ink-muted)" }}>
            {t.keyLabel} &amp; {t.tuningLabel}
          </dt>
          <dd className="font-mono font-semibold tabular-nums mt-0.5">
            {result.metrics.key_used} {result.metrics.scale_used} (
            {result.metrics.tuning_offset_cents >= 0 ? "+" : ""}
            {result.metrics.tuning_offset_cents}¢)
          </dd>
        </div>
        <div>
          <dt className="text-xs" style={{ color: "var(--ink-muted)" }}>
            {t.pitchPolishLabel}
          </dt>
          <dd className="font-mono font-semibold tabular-nums mt-0.5">
            {result.metrics.notes_corrected} / {result.metrics.notes_detected} {t.notesSummaryWord || "notes"} ({t.avgSummaryWord || "avg"} {result.metrics.mean_abs_shift_cents}¢)
          </dd>
        </div>
        <div>
          <dt className="text-xs" style={{ color: "var(--ink-muted)" }}>
            {t.masteringLevelLabel}
          </dt>
          <dd className="font-mono font-semibold tabular-nums mt-0.5">
            {result.metrics.integrated_lufs} LUFS · {result.metrics.true_peak_dbfs} dBTP
          </dd>
        </div>
      </dl>

      {/* Collapsible Technical Mix Report */}
      <div>
        <button
          type="button"
          aria-expanded={showTechReport}
          aria-controls={reportId}
          onClick={() => setShowTechReport((cur) => !cur)}
          className="vs-press inline-flex items-center gap-2 text-xs font-medium cursor-pointer"
          style={{ color: "var(--ink-secondary)" }}
        >
          <ChevronDown
            className="w-4 h-4 transition-transform duration-200"
            style={{ transform: showTechReport ? "rotate(180deg)" : "rotate(0deg)" }}
          />
          <span>{t.techReportToggle}</span>
        </button>

        {showTechReport && (
          <dl
            id={reportId}
            className="mt-3 pt-3 border-t grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums"
            style={{ borderColor: "var(--border-hairline)", color: "var(--ink-secondary)" }}
          >
            <div className="min-w-0">
              <dt style={{ color: "var(--ink-muted)" }}>F0 Tracker</dt>
              <dd className="font-medium mt-0.5 break-words">{result.metrics.f0_backend}</dd>
            </div>
            <div className="min-w-0">
              <dt style={{ color: "var(--ink-muted)" }}>Pitch Shifter</dt>
              <dd className="font-medium mt-0.5 break-words">{result.metrics.shifter_backend}</dd>
            </div>
            <div className="min-w-0">
              <dt style={{ color: "var(--ink-muted)" }}>Denoise / FX</dt>
              <dd className="font-medium mt-0.5 break-words">
                {result.metrics.denoise_backend} · {result.metrics.fx_backend}
              </dd>
            </div>
            <div className="min-w-0">
              <dt style={{ color: "var(--ink-muted)" }}>Style / Stems</dt>
              <dd className="font-medium mt-0.5 break-words">
                {result.metrics.vocal_style ?? "natural"}
                {result.metrics.separation_backend && result.metrics.separation_backend !== "none"
                  ? ` · ${result.metrics.separation_backend}`
                  : ""}
              </dd>
            </div>
          </dl>
        )}
      </div>

      {/* Footer Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
        <button
          type="button"
          onClick={onAdjustSettings}
          className="vs-btn-secondary px-4 py-2 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
        >
          <SlidersHorizontal className="w-3.5 h-3.5" />
          {t.adjustSettingsBtn}
        </button>
        <a
          href={result.download_url}
          download
          className="vs-btn-primary px-6 py-2.5 text-sm inline-flex items-center gap-2"
        >
          <Download className="w-4 h-4" />
          {t.downloadMp3Btn}
        </a>
      </div>
    </section>
  );
}
