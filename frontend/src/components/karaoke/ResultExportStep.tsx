import {
  ChevronDown,
  Download,
  PanelBottomOpen,
  Pause,
  Play,
  Repeat1,
  RotateCcw,
  RotateCw,
  SlidersHorizontal,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { CSSProperties } from "react";
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import {
  clampVolume,
  formatRemaining,
  nextPlaybackRate,
  notifyAudioPlay,
  resolveAbsoluteAudioUrl,
  subscribeAudioPlay,
  useAudioPlayer,
} from "../../audio";
import type { JobStage, JobStatus, KaraokeJobResult } from "../../types";
import { formatTime } from "../../types";
import type { StageMilestone } from "../StudioProgress";
import { StudioProgressBar } from "../StudioProgress";

interface ResultExportStepProps {
  job: JobStatus | null;
  isActive?: boolean;
  onAdjustSettings: () => void;
  onCancel?: () => void;
  cancelling?: boolean;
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
  cancelled: "stageCancelled",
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
  cancelled: "Cancelled",
};

const STYLE_LABEL_KEYS: Record<string, string> = {
  natural: "styleNatural",
  studio_pop: "stylePop",
  warm_ballad: "styleBallad",
  acoustic: "styleAcoustic",
};

const KARAOKE_STAGE_DEFS: { key: JobStage; label: string; labelKey: string }[] = [
  { key: "sync_cleanup", label: "Clean", labelKey: "stageShortCleanup" },
  { key: "pitch_correction", label: "Pitch", labelKey: "stageShortPitch" },
  { key: "studio_mix", label: "Mix", labelKey: "stageShortMix" },
  { key: "exporting", label: "Export", labelKey: "stageShortExport" },
  { key: "done", label: "Ready", labelKey: "stageShortDone" },
];

const ENHANCE_STAGE_DEFS: { key: JobStage; label: string; labelKey: string }[] = [
  { key: "converting", label: "Convert", labelKey: "stageShortConverting" },
  { key: "separating", label: "Separate", labelKey: "stageShortSeparating" },
  { key: "analyzing", label: "Analyze", labelKey: "stageShortAnalyzing" },
  { key: "sync_cleanup", label: "Clean", labelKey: "stageShortCleanup" },
  { key: "pitch_correction", label: "Pitch", labelKey: "stageShortPitch" },
  { key: "studio_mix", label: "Mix", labelKey: "stageShortMix" },
  { key: "exporting", label: "Export", labelKey: "stageShortExport" },
  { key: "done", label: "Ready", labelKey: "stageShortDone" },
];

export function ResultExportStep({
  job,
  isActive = true,
  onAdjustSettings,
  onCancel,
  cancelling = false,
  rawLabel,
  t,
}: ResultExportStepProps) {
  const reportId = useId();
  const playerId = useId();
  const { currentTrack: dockTrack, isPlaying: isDockPlaying, playTrack } = useAudioPlayer();
  const [variant, setVariant] = useState<"raw" | "enhanced">("enhanced");
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(1);
  const [isMuted, setIsMuted] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [isLooping, setIsLooping] = useState(false);
  const [showRemaining, setShowRemaining] = useState(false);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [waveReady, setWaveReady] = useState(false);
  const [showTechReport, setShowTechReport] = useState(false);
  const [stageHighWater, setStageHighWater] = useState<{ jobId: string; idx: number }>({
    jobId: "",
    idx: -1,
  });

  const stageDefs = job?.job_type === "enhance_file" ? ENHANCE_STAGE_DEFS : KARAOKE_STAGE_DEFS;
  const rawStageIdx = job ? stageDefs.findIndex((s) => s.key === job.stage) : -1;
  const jobId = job?.id ?? "";

  useEffect(() => {
    if (!jobId) return;
    setStageHighWater((prev) => {
      if (prev.jobId !== jobId) return { jobId, idx: rawStageIdx };
      if (rawStageIdx > prev.idx) return { jobId, idx: rawStageIdx };
      return prev;
    });
  }, [jobId, rawStageIdx]);

  const rawAudioRef = useRef<HTMLAudioElement | null>(null);
  const enhAudioRef = useRef<HTMLAudioElement | null>(null);
  const waveContainerRef = useRef<HTMLDivElement | null>(null);
  const waveSurferRef = useRef<WaveSurfer | null>(null);
  const playGenRef = useRef(0);
  const intendedPlayingRef = useRef(false);
  const pendingRawSeekRef = useRef<number | null>(null);
  const pendingEnhSeekRef = useRef<number | null>(null);

  const result = job?.status === "done" ? (job.result as unknown as KaraokeJobResult | null) : null;
  const enhancedAbsUrl = useMemo(
    () => (result?.enhanced_audio_url ? resolveAbsoluteAudioUrl(result.enhanced_audio_url) : ""),
    [result?.enhanced_audio_url]
  );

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

  const syncEnhTime = useCallback((sec: number) => {
    const enhEl = enhAudioRef.current;
    if (!enhEl) return;
    if (enhEl.readyState >= 1) {
      enhEl.currentTime = sec;
      pendingEnhSeekRef.current = null;
    } else {
      pendingEnhSeekRef.current = sec;
    }
  }, []);

  const stopDual = useCallback(() => {
    playGenRef.current += 1;
    intendedPlayingRef.current = false;
    rawAudioRef.current?.pause();
    enhAudioRef.current?.pause();
    setIsPlaying(false);
  }, []);

  const syncPlayState = useCallback(
    (nextVariant: "raw" | "enhanced", mutedOverride = isMuted) => {
      const rawEl = rawAudioRef.current;
      const enhEl = enhAudioRef.current;
      if (!rawEl || !enhEl) return;
      rawEl.muted = mutedOverride || nextVariant !== "raw";
      enhEl.muted = mutedOverride || nextVariant !== "enhanced";
      rawEl.volume = volume;
      enhEl.volume = volume;
      rawEl.playbackRate = playbackRate;
      enhEl.playbackRate = playbackRate;
    },
    [isMuted, playbackRate, volume]
  );

  useEffect(() => {
    syncPlayState(variant);
  }, [syncPlayState, variant]);

  useEffect(() => {
    return subscribeAudioPlay(playerId, stopDual);
  }, [playerId, stopDual]);

  useEffect(() => {
    stopDual();
    pendingRawSeekRef.current = null;
    pendingEnhSeekRef.current = null;
    setVariant("enhanced");
    setCurrentTime(0);
    setDuration(0);
    setAudioError(null);
    return () => {
      stopDual();
    };
  }, [enhancedAbsUrl, stopDual]);

  useEffect(() => {
    if (!isActive) {
      stopDual();
    } else if (waveSurferRef.current) {
      // Re-trigger layout measure in case a job finished while this tab was hidden via display:none.
      waveSurferRef.current.setOptions({});
    }
  }, [isActive, stopDual]);

  // Attach WaveSurfer directly to enhAudioRef with absolute url so it matches media.currentSrc.
  useEffect(() => {
    const container = waveContainerRef.current;
    const enhEl = enhAudioRef.current;
    if (!container || !enhEl || !enhancedAbsUrl) {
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
      url: enhancedAbsUrl,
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
      syncEnhTime(newTime);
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
  }, [enhancedAbsUrl, syncEnhTime, syncRawTime]);

  const startDualPlayback = useCallback(
    async (targetSec: number) => {
      const rawEl = rawAudioRef.current;
      const enhEl = enhAudioRef.current;
      if (!rawEl || !enhEl) return;
      const myGen = ++playGenRef.current;
      intendedPlayingRef.current = true;
      try {
        notifyAudioPlay(playerId);
        if (enhEl.error) enhEl.load();
        if (rawEl.error) rawEl.load();
        syncEnhTime(targetSec);
        setCurrentTime(targetSec);
        syncRawTime(targetSec);
        syncPlayState(variant);
        await Promise.all([rawEl.play(), enhEl.play()]);
        if (myGen !== playGenRef.current || !intendedPlayingRef.current) {
          if (!intendedPlayingRef.current) {
            rawEl.pause();
            enhEl.pause();
          }
          return;
        }
        if (pendingEnhSeekRef.current !== null && enhEl.readyState >= 1) {
          const enhMax =
            Number.isFinite(enhEl.duration) && enhEl.duration > 0
              ? Math.max(0, enhEl.duration - 0.05)
              : pendingEnhSeekRef.current;
          const clamped = Math.min(pendingEnhSeekRef.current, enhMax);
          enhEl.currentTime = clamped;
          pendingEnhSeekRef.current = null;
          setCurrentTime(clamped);
        }
        if (
          pendingEnhSeekRef.current === null &&
          (pendingRawSeekRef.current !== null || Math.abs(rawEl.currentTime - enhEl.currentTime) > 0.04)
        ) {
          syncRawTime(enhEl.currentTime);
        }
        setIsPlaying(true);
      } catch (err) {
        if (myGen !== playGenRef.current) return;
        stopDual();
        if (err instanceof DOMException && err.name === "AbortError") return;
        setAudioError(t.playerNoAudioError || (err instanceof Error ? err.message : "Could not play audio preview."));
      }
    },
    [playerId, stopDual, syncEnhTime, syncPlayState, syncRawTime, t.playerNoAudioError, variant]
  );

  const handleTogglePlay = useCallback(async () => {
    const rawEl = rawAudioRef.current;
    const enhEl = enhAudioRef.current;
    if (!rawEl || !enhEl) return;
    setAudioError(null);

    if (intendedPlayingRef.current || (!enhEl.paused && !enhEl.ended)) {
      stopDual();
      return;
    }
    const pendingTime = pendingEnhSeekRef.current;
    const atEnd =
      pendingTime === null &&
      (enhEl.ended ||
        (Number.isFinite(enhEl.duration) && enhEl.duration > 0 && enhEl.currentTime >= enhEl.duration - 0.05));
    const targetSec = atEnd ? 0 : (pendingTime ?? enhEl.currentTime);
    await startDualPlayback(targetSec);
  }, [startDualPlayback, stopDual]);

  const handleSeek = useCallback(
    (sec: number) => {
      const enhEl = enhAudioRef.current;
      const safeDur = enhEl && Number.isFinite(enhEl.duration) && enhEl.duration > 0 ? enhEl.duration : duration;
      const clamped = safeDur > 0 ? Math.max(0, Math.min(sec, safeDur)) : Math.max(0, sec);
      syncEnhTime(clamped);
      syncRawTime(clamped);
      setCurrentTime(clamped);
    },
    [duration, syncEnhTime, syncRawTime]
  );

  const handleSkipBy = useCallback(
    (deltaSec: number) => {
      const cur = pendingEnhSeekRef.current ?? enhAudioRef.current?.currentTime ?? currentTime;
      handleSeek(cur + deltaSec);
    },
    [currentTime, handleSeek]
  );

  const handleSwitchVariant = useCallback(
    (next: "raw" | "enhanced") => {
      const rawEl = rawAudioRef.current;
      const enhEl = enhAudioRef.current;
      const anchorTime =
        rawEl && enhEl
          ? !rawEl.paused && enhEl.paused
            ? rawEl.currentTime
            : (pendingEnhSeekRef.current ?? enhEl.currentTime)
          : (pendingEnhSeekRef.current ?? currentTime);
      if (rawEl && enhEl) {
        if (Math.abs(enhEl.currentTime - anchorTime) > 0.04 || enhEl.readyState < 1) {
          syncEnhTime(anchorTime);
        }
        if (Math.abs(rawEl.currentTime - anchorTime) > 0.04 || rawEl.readyState < 1) {
          syncRawTime(anchorTime);
        }
      }
      setVariant(next);
      syncPlayState(next);
      if (intendedPlayingRef.current && rawEl && enhEl) {
        const needsStart = [rawEl, enhEl].filter(
          (el) =>
            (el.paused || el.ended || el.error) &&
            (!Number.isFinite(el.duration) || anchorTime < el.duration - 0.05)
        );
        if (needsStart.length > 0) {
          const myGen = ++playGenRef.current;
          intendedPlayingRef.current = true;
          for (const el of needsStart) {
            if (el.error) {
              el.load();
              if (el === enhEl) syncEnhTime(anchorTime);
              else syncRawTime(anchorTime);
            }
            void el
              .play()
              .then(() => {
                if (!intendedPlayingRef.current) el.pause();
              })
              .catch((err: unknown) => {
                if (myGen !== playGenRef.current || !intendedPlayingRef.current) return;
                stopDual();
                if (!(err instanceof DOMException && err.name === "AbortError")) {
                  setAudioError(t.playerNoAudioError || (err instanceof Error ? err.message : "Could not play audio preview."));
                }
              });
          }
        }
      }
    },
    [currentTime, stopDual, syncEnhTime, syncPlayState, syncRawTime, t.playerNoAudioError]
  );

  const handleToggleMute = useCallback(() => {
    if (isMuted || volume === 0) {
      setIsMuted(false);
      if (volume === 0) setVolume(1);
    } else {
      setIsMuted(true);
    }
  }, [isMuted, volume]);

  // Keyboard shortcuts strictly when this tab is visible (yield Space while GlobalPlayerDock is playing).
  const dockPlaying = Boolean(dockTrack && isDockPlaying);
  useEffect(() => {
    if (!result || !isActive) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el?.isContentEditable) return;
      if (e.code === "Space") {
        if (e.repeat || dockPlaying || tag === "BUTTON" || tag === "A" || tag === "SUMMARY") return;
        e.preventDefault();
        void handleTogglePlay();
      } else if (e.key === "a" || e.key === "A") {
        if (e.repeat) return;
        handleSwitchVariant("raw");
      } else if (e.key === "b" || e.key === "B") {
        if (e.repeat) return;
        handleSwitchVariant("enhanced");
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        handleSkipBy(-5);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        handleSkipBy(5);
      } else if (e.key === "m" || e.key === "M") {
        if (e.repeat) return;
        e.preventDefault();
        e.stopPropagation();
        handleToggleMute();
      } else if (e.key === "l" || e.key === "L") {
        if (e.repeat) return;
        e.preventDefault();
        e.stopPropagation();
        setIsLooping((l) => !l);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [dockPlaying, handleSkipBy, handleSwitchVariant, handleToggleMute, handleTogglePlay, isActive, result]);

  if (!job) {
    return (
      <section className="vs-card p-8 text-center text-sm" style={{ color: "var(--ink-secondary)" }}>
        Process a vocal take from Step 3 to audition and export your studio mix.
      </section>
    );
  }

  const isError = job.status === "error";
  const isCancelled = job.status === "cancelled";
  const isDone = job.status === "done";
  const activeStageIdx =
    stageHighWater.jobId === job.id
      ? Math.max(stageHighWater.idx, rawStageIdx)
      : rawStageIdx;
  const localizedStages: StageMilestone[] = stageDefs.map((s) => ({
    key: s.key,
    label: t[s.labelKey] || s.label,
  }));

  if (isError) {
    return (
      <StudioProgressBar
        stageTitle={t.processingFailedTitle || "Processing failed"}
        subtitle={job.error_message || job.message}
        progress={job.progress}
        status="error"
        stages={localizedStages}
        activeStageIdx={activeStageIdx}
        resetKey={job.id}
        t={t}
        actionSlot={
          <button
            type="button"
            onClick={onAdjustSettings}
            className="vs-btn-secondary px-4 py-2 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer shrink-0"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            {t.adjustSettingsBtn}
          </button>
        }
      />
    );
  }

  if (isCancelled) {
    return (
      <StudioProgressBar
        stageTitle={t.processingCancelledTitle || "Processing cancelled"}
        subtitle={t.processingCancelledDesc || job.message}
        progress={job.progress}
        status="cancelled"
        stages={localizedStages}
        activeStageIdx={activeStageIdx}
        resetKey={job.id}
        t={t}
        actionSlot={
          <button
            type="button"
            onClick={onAdjustSettings}
            className="vs-btn-secondary px-4 py-2 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer shrink-0"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            {t.adjustSettingsBtn}
          </button>
        }
      />
    );
  }

  if (!isDone || !result) {
    const stageText = t[STAGE_LABEL_KEYS[job.stage]] || STAGE_LABELS[job.stage] || job.message;
    return (
      <StudioProgressBar
        stageTitle={stageText}
        subtitle={t.progressCompleteLabel === "Complete" ? job.message : undefined}
        progress={job.progress}
        status="running"
        stages={localizedStages}
        activeStageIdx={activeStageIdx}
        resetKey={job.id}
        onCancel={onCancel}
        cancelling={cancelling}
        t={t}
      />
    );
  }

  const styleKey = result.metrics.vocal_style ? STYLE_LABEL_KEYS[result.metrics.vocal_style] : undefined;
  const styleLabel = styleKey ? t[styleKey] : t.styleNatural;
  const modeCaption = result.metrics.resolved_mode
    ? `${result.metrics.resolved_mode === "vocal_only" ? t.resolvedModeVocal : t.resolvedModeMixed} · ${styleLabel}`
    : styleLabel;
  const totalSec = duration || result.metrics.duration_sec;
  const scrubPct = totalSec > 0 ? Math.max(0, Math.min(100, (currentTime / totalSec) * 100)) : 0;
  const volPct = (isMuted ? 0 : volume) * 100;
  const scrubStyle = { "--scrub-pct": `${scrubPct}%` } as CSSProperties;
  const volStyle = { "--scrub-pct": `${volPct}%` } as CSSProperties;
  const timeText =
    showRemaining && totalSec > 0
      ? `${formatTime(currentTime)} / ${formatRemaining(currentTime, totalSec)}`
      : `${formatTime(currentTime)} / ${formatTime(totalSec)}`;

  return (
    <section className="vs-card p-6 sm:p-7 space-y-6">
      {/* Hidden dual synchronized audio elements for instant gapless A/B switching */}
      <audio
        ref={enhAudioRef}
        src={enhancedAbsUrl}
        preload="auto"
        onLoadedMetadata={(e) => {
          const metaDur = Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0
            ? e.currentTarget.duration
            : 0;
          setDuration(metaDur);
          syncPlayState(variant);
          if (pendingEnhSeekRef.current !== null) {
            const clamped = metaDur > 0 ? Math.min(pendingEnhSeekRef.current, Math.max(0, metaDur - 0.05)) : pendingEnhSeekRef.current;
            e.currentTarget.currentTime = clamped;
            pendingEnhSeekRef.current = null;
            setCurrentTime(clamped);
          }
        }}
        onPlay={(e) => {
          if (e.currentTarget.paused) return;
          intendedPlayingRef.current = true;
          setIsPlaying(true);
          notifyAudioPlay(playerId);
        }}
        onPause={(e) => {
          if (!e.currentTarget.paused) return;
          stopDual();
        }}
        onError={() => {
          stopDual();
          setAudioError(t.playerNoAudioError || "Could not play audio preview.");
        }}
        onTimeUpdate={(e) => {
          if (pendingEnhSeekRef.current !== null) return;
          setCurrentTime(e.currentTarget.currentTime || 0);
        }}
        onEnded={() => {
          const rawEl = rawAudioRef.current;
          if (isLooping && rawEl && enhAudioRef.current) {
            void startDualPlayback(0);
            return;
          }
          stopDual();
        }}
      />
      <audio
        ref={rawAudioRef}
        src={result.raw_audio_url}
        preload="auto"
        muted
        onError={() => {
          stopDual();
          setAudioError(t.playerNoAudioError || "Could not play audio preview.");
        }}
        onLoadedMetadata={(e) => {
          e.currentTarget.muted = isMuted || variant !== "raw";
          e.currentTarget.volume = volume;
          e.currentTarget.playbackRate = playbackRate;
          if (pendingRawSeekRef.current !== null) {
            const rawDur = Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0
              ? e.currentTarget.duration
              : 0;
            const clamped = rawDur > 0 ? Math.min(pendingRawSeekRef.current, Math.max(0, rawDur - 0.05)) : pendingRawSeekRef.current;
            e.currentTarget.currentTime = clamped;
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

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex rounded-full p-1 shrink-0"
            style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
            role="tablist"
            aria-label={t.playerAbComparison}
          >
            {(["raw", "enhanced"] as const).map((tabKey, idx) => {
              const selected = variant === tabKey;
              return (
                <button
                  key={tabKey}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  tabIndex={selected ? 0 : -1}
                  onClick={() => handleSwitchVariant(tabKey)}
                  onKeyDown={(e) => {
                    if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "ArrowUp" || e.key === "ArrowDown") {
                      e.preventDefault();
                      e.stopPropagation();
                      const nextKey = tabKey === "raw" ? "enhanced" : "raw";
                      handleSwitchVariant(nextKey);
                      const tabs = e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
                      tabs?.[idx === 0 ? 1 : 0]?.focus();
                    }
                  }}
                  className="vs-press px-3.5 py-1.5 rounded-full text-xs font-semibold cursor-pointer"
                  style={{
                    backgroundColor:
                      tabKey === "enhanced"
                        ? selected
                          ? "var(--accent)"
                          : "transparent"
                        : selected
                          ? "var(--card)"
                          : "transparent",
                    color:
                      tabKey === "enhanced"
                        ? selected
                          ? "var(--accent-ink)"
                          : "var(--ink-muted)"
                        : selected
                          ? "var(--ink-primary)"
                          : "var(--ink-muted)",
                    boxShadow: tabKey === "raw" && selected ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
                  }}
                >
                  {tabKey === "raw" ? rawLabel ?? t.rawVoiceLabel : t.enhancedLabel}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            aria-label={t.miniPlayerBtn}
            onClick={() => {
              const cur = pendingEnhSeekRef.current ?? enhAudioRef.current?.currentTime ?? currentTime;
              stopDual();
              playTrack(
                {
                  id: job.id,
                  title: result.title,
                  subtitle: modeCaption,
                  url: variant === "raw" ? result.raw_audio_url : result.enhanced_audio_url,
                  downloadUrl: variant === "enhanced" ? result.download_url : undefined,
                  durationSec: totalSec,
                  activeVariantId: variant,
                  variants: [
                    {
                      id: "enhanced",
                      label: t.enhancedLabel,
                      url: result.enhanced_audio_url,
                      downloadUrl: result.download_url,
                    },
                    {
                      id: "raw",
                      label: rawLabel ?? t.rawVoiceLabel,
                      url: result.raw_audio_url,
                    },
                  ],
                },
                cur
              );
            }}
            className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
          >
            <PanelBottomOpen className="w-3.5 h-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">{t.miniPlayerBtn}</span>
          </button>
        </div>
      </div>

      {/* Unified interactive waveform + pro transport controls */}
      <div className="vs-well p-4 space-y-3">
        <div className="relative min-h-[88px] flex items-center">
          <div ref={waveContainerRef} className="w-full cursor-pointer min-h-[88px]" />
          {!waveReady && (
            <div className="absolute inset-0 flex items-center px-1">
              <input
                type="range"
                min={0}
                max={Math.max(0.1, totalSec)}
                step={0.1}
                value={Math.min(currentTime, Math.max(0.1, totalSec))}
                disabled={totalSec <= 0}
                onChange={(e) => handleSeek(Number(e.target.value))}
                aria-label={t.playerSeekLabel}
                className="vs-scrub"
                style={scrubStyle}
              />
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => handleSkipBy(-5)}
              aria-label={t.playerBack5}
              className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => void handleTogglePlay()}
              aria-label={isPlaying ? t.playerPauseTrack : t.playerPlayTrack}
              className="vs-btn-primary w-10 h-10 flex items-center justify-center shrink-0 cursor-pointer"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
            </button>
            <button
              type="button"
              onClick={() => handleSkipBy(5)}
              aria-label={t.playerForward5}
              className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
            >
              <RotateCw className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setShowRemaining((v) => !v)}
              title={t.playerElapsedToggle}
              className="ml-1 text-xs font-mono tabular-nums cursor-pointer hover:opacity-80"
              style={{ color: "var(--ink-secondary)" }}
            >
              {timeText}
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setIsLooping((l) => !l)}
              aria-pressed={isLooping}
              aria-label={isLooping ? t.playerLoopOne : t.playerLoopOff}
              className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
              style={
                isLooping
                  ? {
                      backgroundColor: "var(--accent-soft)",
                      borderColor: "var(--accent)",
                      color: "var(--accent)",
                    }
                  : undefined
              }
            >
              <Repeat1 className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => setPlaybackRate((r) => nextPlaybackRate(r))}
              aria-label={`${t.playerSpeedLabel} ${playbackRate}x`}
              className="px-2.5 h-8 rounded-full text-xs font-mono font-semibold tabular-nums cursor-pointer"
              style={{
                backgroundColor: playbackRate !== 1 ? "var(--accent-soft)" : "var(--card)",
                color: playbackRate !== 1 ? "var(--accent)" : "var(--ink-secondary)",
                border: `1px solid ${playbackRate !== 1 ? "var(--accent)" : "var(--border-hairline)"}`,
              }}
            >
              {playbackRate}×
            </button>

            <div className="hidden md:flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleToggleMute}
                aria-label={isMuted || volume === 0 ? t.playerUnmuteLabel : t.playerMuteLabel}
                className="p-1.5 rounded-full cursor-pointer hover:opacity-80"
                style={{ color: isMuted || volume === 0 ? "var(--danger)" : "var(--ink-secondary)" }}
              >
                {isMuted || volume === 0 ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
              </button>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={isMuted ? 0 : volume}
                onChange={(e) => {
                  const v = clampVolume(Number(e.target.value));
                  setVolume(v);
                  if (v > 0) setIsMuted(false);
                }}
                aria-label={t.playerVolumeLabel}
                className="vs-scrub vs-scrub-volume shrink-0"
                style={volStyle}
              />
            </div>
          </div>
        </div>

        <p className="hidden sm:block text-[11px]" style={{ color: "var(--ink-muted)" }}>
          {t.abShortcutHint}
        </p>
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
