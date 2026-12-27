import {
  Download,
  Headphones,
  PanelBottomOpen,
  Pause,
  Play,
  Repeat1,
  RotateCcw,
  RotateCw,
  Volume2,
  VolumeX,
} from "lucide-react";
import type { CSSProperties, MutableRefObject } from "react";
import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import type { PlayerTrackVariant } from "../audio";
import {
  clampVolume,
  formatRemaining,
  getOrCreateAnalyser,
  nextPlaybackRate,
  notifyAudioPlay,
  resolveAbsoluteAudioUrl,
  resumeSharedAudioContext,
  subscribeAudioPlay,
} from "../audio";
import { formatTime } from "../types";
import { AudioSpectrum } from "./AudioSpectrum";

export interface StudioAudioPlayerProps {
  src?: string;
  title?: string;
  subtitle?: string;
  downloadUrl?: string;
  variant?: "full" | "compact";
  variants?: PlayerTrackVariant[];
  activeVariantId?: string;
  onVariantChange?: (id: string) => void;
  mediaRef?: MutableRefObject<HTMLAudioElement | null>;
  ariaLabel?: string;
  preload?: "none" | "metadata" | "auto";
  showSpeed?: boolean;
  onOpenMiniPlayer?: (currentTime: number) => void;
  t?: Record<string, string>;
}

export function StudioAudioPlayer({
  src = "",
  title,
  subtitle,
  downloadUrl,
  variant = "compact",
  variants,
  activeVariantId,
  onVariantChange,
  mediaRef,
  ariaLabel,
  preload = "metadata",
  showSpeed,
  onOpenMiniPlayer,
  t,
}: StudioAudioPlayerProps) {
  const playerId = useId();
  const internalRef = useRef<HTMLAudioElement | null>(null);
  const waveContainerRef = useRef<HTMLDivElement | null>(null);
  const waveSurferRef = useRef<WaveSurfer | null>(null);
  const playGenRef = useRef(0);
  const intendedPlayingRef = useRef(false);
  const pendingResumeRef = useRef<{ time: number; shouldPlay: boolean } | null>(null);
  const lastPosRef = useRef<{ time: number; shouldPlay: boolean }>({ time: 0, shouldPlay: false });
  const prevSrcRef = useRef<string>("");
  const prevGroupRef = useRef<string>("");

  const activeVariant = useMemo(() => {
    if (!variants || variants.length === 0) return null;
    return (activeVariantId && variants.find((v) => v.id === activeVariantId)) || variants[0];
  }, [activeVariantId, variants]);

  const variantGroupKey = useMemo(
    () => (variants && variants.length > 1 ? variants.map((v) => `${v.id}:${v.url}`).join("|") : ""),
    [variants]
  );

  const resolvedSrc = activeVariant?.url ?? src;
  const absoluteSrc = useMemo(() => resolveAbsoluteAudioUrl(resolvedSrc), [resolvedSrc]);
  // Never fall back to parent downloadUrl when variants are present.
  const resolvedDownloadUrl = variants && variants.length > 0 ? activeVariant?.downloadUrl : downloadUrl;
  const shouldShowSpeed = showSpeed ?? variant === "full";

  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [volume, setVolume] = useState(1);
  const [muted, setMuted] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [looping, setLooping] = useState(false);
  const [showRemaining, setShowRemaining] = useState(false);
  const [waveReady, setWaveReady] = useState(false);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);
  const [error, setError] = useState<string | null>(null);

  const effectivelyMuted = muted || volume === 0;

  const attachRef = useCallback(
    (el: HTMLAudioElement | null) => {
      internalRef.current = el;
      if (mediaRef) mediaRef.current = el;
    },
    [mediaRef]
  );

  const startPlay = useCallback(
    (urlHint?: string) => {
      const el = internalRef.current;
      const targetUrl = urlHint || absoluteSrc;
      if (!el || !targetUrl) return;
      const myGen = ++playGenRef.current;
      intendedPlayingRef.current = true;
      setError(null);
      notifyAudioPlay(playerId);
      if (variant === "full") {
        resumeSharedAudioContext();
        const node = getOrCreateAnalyser(el, targetUrl);
        if (node) setAnalyser(node);
      }
      el.volume = volume;
      el.muted = muted;
      el.playbackRate = playbackRate;
      el.loop = looping;
      const atEnd =
        el.ended ||
        (Number.isFinite(el.duration) && el.duration > 0 && el.currentTime >= el.duration - 0.05);
      if (atEnd) {
        el.currentTime = 0;
        setCurrentTime(0);
      }
      const p = el.play();
      if (p) {
        p.then(() => {
          if (myGen !== playGenRef.current && !intendedPlayingRef.current) el.pause();
        }).catch((err: unknown) => {
          if (myGen !== playGenRef.current) return;
          if (err instanceof DOMException && err.name === "AbortError") return;
          intendedPlayingRef.current = false;
          setIsPlaying(false);
          if (pendingResumeRef.current) {
            pendingResumeRef.current = { ...pendingResumeRef.current, shouldPlay: false };
          }
          lastPosRef.current.shouldPlay = false;
          setError(t?.playerNoAudioError || "Could not play audio stream.");
        });
      }
    },
    [absoluteSrc, looping, muted, playbackRate, playerId, t?.playerNoAudioError, variant, volume]
  );

  const clearPendingPlay = useCallback(() => {
    intendedPlayingRef.current = false;
    if (pendingResumeRef.current) {
      pendingResumeRef.current = { ...pendingResumeRef.current, shouldPlay: false };
    }
    lastPosRef.current.shouldPlay = false;
  }, []);

  // Assign el.src imperatively when props change; clear cleanly when src becomes empty.
  useEffect(() => {
    const el = internalRef.current;
    const prevSrc = prevSrcRef.current;
    const prevGroup = prevGroupRef.current;
    const isSameVariantGroup = Boolean(variantGroupKey && prevGroup && prevGroup === variantGroupKey);
    prevSrcRef.current = absoluteSrc;
    prevGroupRef.current = variantGroupKey;
    if (!el) return;

    if (!absoluteSrc) {
      playGenRef.current += 1;
      intendedPlayingRef.current = false;
      el.pause();
      el.removeAttribute("src");
      el.load();
      pendingResumeRef.current = null;
      lastPosRef.current = { time: 0, shouldPlay: false };
      setCurrentTime(0);
      setDuration(0);
      setIsPlaying(false);
      setWaveReady(false);
      return;
    }

    if (prevSrc !== absoluteSrc) {
      playGenRef.current += 1;
      setError(null);
      setWaveReady(false);
      if (prevSrc && isSameVariantGroup) {
        pendingResumeRef.current =
          el.readyState < 1 && pendingResumeRef.current
            ? pendingResumeRef.current
            : { ...lastPosRef.current };
      } else {
        intendedPlayingRef.current = false;
        pendingResumeRef.current = null;
        lastPosRef.current = { time: 0, shouldPlay: false };
        setCurrentTime(0);
        setDuration(0);
        setIsPlaying(false);
      }
      if (el.src !== absoluteSrc) {
        el.src = absoluteSrc;
      }
    }
  }, [absoluteSrc, variantGroupKey]);

  // Keep audio element properties synchronized.
  useEffect(() => {
    const el = internalRef.current;
    if (!el) return;
    el.volume = volume;
    el.muted = muted;
    el.playbackRate = playbackRate;
    el.loop = looping;
  }, [volume, muted, playbackRate, looping, absoluteSrc]);

  // Pause automatically when another player or recorder starts.
  useEffect(() => {
    return subscribeAudioPlay(playerId, () => {
      playGenRef.current += 1;
      clearPendingPlay();
      internalRef.current?.pause();
    });
  }, [clearPendingPlay, playerId]);

  // Initialize WaveSurfer waveform on full-size studio players with absolute url so it matches media.currentSrc.
  useEffect(() => {
    if (variant !== "full") return undefined;
    const container = waveContainerRef.current;
    const el = internalRef.current;
    if (!container || !el || !absoluteSrc) {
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
      media: el,
      url: absoluteSrc,
      height: 76,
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
      lastPosRef.current.time = newTime;
      if (pendingResumeRef.current || el.readyState < 1) {
        pendingResumeRef.current = {
          time: newTime,
          shouldPlay: pendingResumeRef.current?.shouldPlay ?? lastPosRef.current.shouldPlay,
        };
      }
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
  }, [absoluteSrc, variant]);

  const togglePlay = useCallback(() => {
    const el = internalRef.current;
    if (!el) return;
    if (!el.paused && !el.ended) {
      playGenRef.current += 1;
      clearPendingPlay();
      lastPosRef.current.time = el.currentTime || 0;
      el.pause();
    } else {
      lastPosRef.current.shouldPlay = true;
      if (el.error) {
        pendingResumeRef.current = { time: lastPosRef.current.time, shouldPlay: true };
        el.load();
      }
      startPlay();
    }
  }, [clearPendingPlay, startPlay]);

  const handleToggleMute = useCallback(() => {
    if (muted || volume === 0) {
      setMuted(false);
      if (volume === 0) setVolume(1);
    } else {
      setMuted(true);
    }
  }, [muted, volume]);

  const seek = useCallback(
    (sec: number) => {
      const el = internalRef.current;
      const safeDur = el && Number.isFinite(el.duration) && el.duration > 0 ? el.duration : duration;
      const clamped = safeDur > 0 ? Math.max(0, Math.min(sec, safeDur)) : Math.max(0, sec);
      if (el) {
        if (el.readyState >= 1) {
          el.currentTime = clamped;
        }
        if (pendingResumeRef.current || el.readyState < 1) {
          pendingResumeRef.current = {
            time: clamped,
            shouldPlay: pendingResumeRef.current?.shouldPlay ?? lastPosRef.current.shouldPlay,
          };
        }
      }
      lastPosRef.current.time = clamped;
      setCurrentTime(clamped);
    },
    [duration]
  );

  const skipBy = useCallback(
    (delta: number) => {
      const cur =
        pendingResumeRef.current?.time ?? internalRef.current?.currentTime ?? currentTime;
      seek(cur + delta);
    },
    [currentTime, seek]
  );

  const handleLoadedMetadata = () => {
    const el = internalRef.current;
    if (!el) return;
    const metaDur = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : 0;
    if (metaDur > 0) setDuration(metaDur);
    el.volume = volume;
    el.muted = muted;
    el.playbackRate = playbackRate;
    el.loop = looping;
    const pending = pendingResumeRef.current;
    if (pending) {
      const targetTime = metaDur > 0 ? Math.min(pending.time, Math.max(0, metaDur - 0.05)) : pending.time;
      if (targetTime > 0 && Math.abs(el.currentTime - targetTime) > 0.05) {
        el.currentTime = targetTime;
      }
      lastPosRef.current = { time: targetTime, shouldPlay: pending.shouldPlay };
      setCurrentTime(targetTime);
      const shouldResume = pending.shouldPlay;
      pendingResumeRef.current = null;
      if (shouldResume && el.paused) {
        startPlay(el.currentSrc || el.getAttribute("src") || absoluteSrc);
      }
    }
  };

  // Switch variants synchronously inside the user gesture to preserve Safari/iOS AudioContext & play unlock.
  const handleVariantSwitch = (nextId: string) => {
    if (!onVariantChange || nextId === activeVariant?.id) return;
    const nextVar = variants?.find((v) => v.id === nextId);
    const el = internalRef.current;
    if (el && nextVar) {
      const nextAbsUrl = resolveAbsoluteAudioUrl(nextVar.url);
      const resumeState =
        el.readyState < 1 && pendingResumeRef.current
          ? pendingResumeRef.current
          : {
              time: el.currentTime || 0,
              shouldPlay: !el.paused && !el.ended,
            };
      pendingResumeRef.current = { ...resumeState };
      lastPosRef.current = { ...resumeState };
      prevSrcRef.current = nextAbsUrl;
      prevGroupRef.current = variantGroupKey;
      playGenRef.current += 1;
      intendedPlayingRef.current = resumeState.shouldPlay;
      setError(null);
      setWaveReady(false);
      el.src = nextAbsUrl;
      el.volume = volume;
      el.muted = muted;
      el.playbackRate = playbackRate;
      el.loop = looping;
      if (resumeState.shouldPlay) {
        startPlay(nextAbsUrl);
      }
    }
    onVariantChange(nextId);
  };

  const handleContainerKeyDown = (e: React.KeyboardEvent<HTMLElement>) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    const target = e.target as HTMLElement | null;
    const tag = target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) return;
    if (e.code === "Space" && tag !== "BUTTON" && tag !== "A" && tag !== "SUMMARY") {
      if (e.repeat) return;
      e.preventDefault();
      togglePlay();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      skipBy(-5);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      skipBy(5);
    } else if (e.key === "m" || e.key === "M") {
      if (e.repeat) return;
      e.preventDefault();
      e.stopPropagation();
      handleToggleMute();
    } else if (e.key === "l" || e.key === "L") {
      if (e.repeat) return;
      e.preventDefault();
      e.stopPropagation();
      setLooping((l) => !l);
    }
  };

  const handleVariantKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    if (!variants || !onVariantChange || variants.length < 2) return;
    let nextIdx = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      nextIdx = (idx + 1) % variants.length;
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      nextIdx = (idx - 1 + variants.length) % variants.length;
    }
    if (nextIdx >= 0) {
      e.preventDefault();
      e.stopPropagation();
      handleVariantSwitch(variants[nextIdx].id);
      const buttons = e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
      buttons?.[nextIdx]?.focus();
    }
  };

  const scrubPct = duration > 0 ? Math.max(0, Math.min(100, (currentTime / duration) * 100)) : 0;
  const volPct = (effectivelyMuted ? 0 : volume) * 100;
  const scrubStyle = { "--scrub-pct": `${scrubPct}%` } as CSSProperties;
  const volStyle = { "--scrub-pct": `${volPct}%` } as CSSProperties;
  const timeText =
    showRemaining && duration > 0
      ? `${formatTime(currentTime)} / ${formatRemaining(currentTime, duration)}`
      : `${formatTime(currentTime)} / ${formatTime(duration)}`;

  const audioEl = (
    <audio
      ref={attachRef}
      preload={preload}
      onLoadedMetadata={handleLoadedMetadata}
      onPlay={(e) => {
        if (e.currentTarget.paused) return;
        intendedPlayingRef.current = true;
        setIsPlaying(true);
        lastPosRef.current.shouldPlay = true;
        notifyAudioPlay(playerId);
      }}
      onPause={(e) => {
        if (!e.currentTarget.paused) return;
        setIsPlaying(false);
        if (!pendingResumeRef.current && e.currentTarget.currentTime > 0) {
          lastPosRef.current.time = e.currentTarget.currentTime;
        }
        if (!pendingResumeRef.current) {
          intendedPlayingRef.current = false;
          lastPosRef.current.shouldPlay = false;
        }
      }}
      onTimeUpdate={(e) => {
        if (pendingResumeRef.current) return;
        const cur = e.currentTarget.currentTime || 0;
        lastPosRef.current.time = cur;
        setCurrentTime(cur);
      }}
      onDurationChange={(e) => {
        if (Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0) {
          setDuration(e.currentTarget.duration);
        }
      }}
      onVolumeChange={(e) => {
        setVolume(e.currentTarget.volume);
        setMuted(e.currentTarget.muted);
      }}
      onEnded={() => {
        if (!looping) {
          intendedPlayingRef.current = false;
          setIsPlaying(false);
          lastPosRef.current.shouldPlay = false;
        }
      }}
      onError={() => {
        if (!resolvedSrc) return;
        intendedPlayingRef.current = false;
        pendingResumeRef.current = null;
        lastPosRef.current.shouldPlay = false;
        setIsPlaying(false);
        setError(t?.playerNoAudioError || "Could not play audio stream.");
      }}
      className="hidden"
    />
  );

  if (variant === "compact") {
    return (
      <div
        className="vs-well px-3 py-2 space-y-1.5"
        role="group"
        aria-label={ariaLabel || title || t?.audioPlayerDockLabel || "Studio audio player"}
      >
        {audioEl}
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            disabled={!resolvedSrc}
            onClick={togglePlay}
            aria-label={isPlaying ? t?.playerPauseTrack || "Pause" : t?.playerPlayTrack || "Play"}
            className="vs-btn-primary w-8 h-8 flex items-center justify-center shrink-0 cursor-pointer"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
          </button>

          <input
            type="range"
            min={0}
            max={Math.max(0.1, duration || 0.1)}
            step={0.05}
            value={Math.min(currentTime, duration || 0.1)}
            disabled={!resolvedSrc || duration <= 0}
            onChange={(e) => seek(Number(e.target.value))}
            aria-label={
              ariaLabel
                ? `${ariaLabel} - ${t?.playerSeekLabel || "Seek audio"}`
                : t?.playerSeekLabel || "Seek audio"
            }
            className="vs-scrub flex-1 min-w-[70px]"
            style={scrubStyle}
          />

          <button
            type="button"
            onClick={() => setShowRemaining((v) => !v)}
            title={t?.playerElapsedToggle || "Toggle remaining time"}
            className="text-[11px] font-mono tabular-nums shrink-0 cursor-pointer hover:opacity-80"
            style={{ color: "var(--ink-secondary)" }}
          >
            {timeText}
          </button>

          {shouldShowSpeed && (
            <button
              type="button"
              onClick={() => setPlaybackRate((r) => nextPlaybackRate(r))}
              aria-label={`${t?.playerSpeedLabel || "Playback speed"} ${playbackRate}x`}
              className="px-2 py-0.5 rounded-full text-[11px] font-mono font-semibold tabular-nums shrink-0 cursor-pointer transition-colors"
              style={{
                backgroundColor: playbackRate !== 1 ? "var(--accent-soft)" : "var(--card)",
                color: playbackRate !== 1 ? "var(--accent)" : "var(--ink-secondary)",
                border: `1px solid ${playbackRate !== 1 ? "var(--accent)" : "var(--border-hairline)"}`,
              }}
            >
              {playbackRate}×
            </button>
          )}

          <button
            type="button"
            onClick={handleToggleMute}
            aria-label={effectivelyMuted ? t?.playerUnmuteLabel || "Unmute" : t?.playerMuteLabel || "Mute"}
            className="p-1.5 rounded-full shrink-0 cursor-pointer hover:opacity-80"
            style={{ color: effectivelyMuted ? "var(--danger)" : "var(--ink-secondary)" }}
          >
            {effectivelyMuted ? <VolumeX className="w-3.5 h-3.5" /> : <Volume2 className="w-3.5 h-3.5" />}
          </button>
        </div>

        {error && (
          <p role="alert" className="text-[11px] font-medium" style={{ color: "var(--danger)" }}>
            {error}
          </p>
        )}
      </div>
    );
  }

  return (
    <section
      className="vs-card p-4 sm:p-5 space-y-3.5"
      aria-label={ariaLabel || title || t?.audioPlayerDockLabel || "Studio audio player"}
      onKeyDown={handleContainerKeyDown}
    >
      {audioEl}

      {/* Header: Track label + Variant switcher + Mini-Player & Download */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <Headphones className="w-4 h-4 shrink-0" style={{ color: "var(--accent)" }} aria-hidden="true" />
          <div className="min-w-0">
            <div className="text-sm font-semibold truncate">
              {title || activeVariant?.label || t?.playerNowPlaying || "Now playing"}
            </div>
            {subtitle && (
              <div className="text-[11px] truncate" style={{ color: "var(--ink-muted)" }}>
                {subtitle}
              </div>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {variants && variants.length > 1 && onVariantChange && (
            <div
              role="tablist"
              aria-label={t?.playerSourceLabel || "Audio source"}
              className="inline-flex max-w-full overflow-x-auto p-1 rounded-full"
              style={{
                backgroundColor: "var(--surface-soft)",
                border: "1px solid var(--border-hairline)",
              }}
            >
              {variants.map((v, idx) => {
                const active = v.id === activeVariant?.id;
                return (
                  <button
                    key={v.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    tabIndex={active ? 0 : -1}
                    onClick={() => handleVariantSwitch(v.id)}
                    onKeyDown={(e) => handleVariantKeyDown(e, idx)}
                    className="vs-press px-2.5 py-1 rounded-full text-[11px] font-semibold whitespace-nowrap shrink-0 cursor-pointer"
                    style={{
                      backgroundColor: active ? "var(--card)" : "transparent",
                      color: active ? "var(--ink-primary)" : "var(--ink-muted)",
                    }}
                  >
                    {v.label}
                  </button>
                );
              })}
            </div>
          )}

          {onOpenMiniPlayer && (
            <button
              type="button"
              aria-label={t?.miniPlayerBtn || "Mini-Player"}
              onClick={() => {
                const cur = pendingResumeRef.current
                  ? pendingResumeRef.current.time
                  : (internalRef.current?.currentTime ?? currentTime);
                playGenRef.current += 1;
                clearPendingPlay();
                internalRef.current?.pause();
                onOpenMiniPlayer(cur);
              }}
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <PanelBottomOpen className="w-3.5 h-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">{t?.miniPlayerBtn || "Mini-Player"}</span>
            </button>
          )}

          {resolvedDownloadUrl && (
            <a
              href={resolvedDownloadUrl}
              download
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" />
              {t?.downloadRenderBtn || "Download"}
            </a>
          )}
        </div>
      </div>

      {/* Interactive Waveform Stage */}
      <div className="vs-well p-3">
        <div className="relative min-h-[76px] flex items-center">
          <div ref={waveContainerRef} className="w-full cursor-pointer min-h-[76px]" />
          {!waveReady && (
            <div className="absolute inset-0 flex items-center px-1">
              <input
                type="range"
                min={0}
                max={Math.max(0.1, duration || 0.1)}
                step={0.05}
                value={Math.min(currentTime, duration || 0.1)}
                disabled={!resolvedSrc || duration <= 0}
                onChange={(e) => seek(Number(e.target.value))}
                aria-label={t?.playerSeekLabel || "Seek audio"}
                className="vs-scrub"
                style={scrubStyle}
              />
            </div>
          )}
        </div>
      </div>

      {/* Transport Row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => skipBy(-10)}
            aria-label={t?.playerSkipBack || "Back 10 seconds"}
            className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            disabled={!resolvedSrc}
            onClick={togglePlay}
            aria-label={isPlaying ? t?.playerPauseTrack || "Pause" : t?.playerPlayTrack || "Play"}
            className="vs-btn-primary w-10 h-10 flex items-center justify-center shrink-0 cursor-pointer"
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
          </button>

          <button
            type="button"
            onClick={() => skipBy(10)}
            aria-label={t?.playerSkipForward || "Forward 10 seconds"}
            className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
          >
            <RotateCw className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={() => setShowRemaining((v) => !v)}
            title={t?.playerElapsedToggle || "Toggle remaining time"}
            className="ml-1 text-xs font-mono tabular-nums cursor-pointer hover:opacity-80"
            style={{ color: "var(--ink-secondary)" }}
          >
            {timeText}
          </button>
        </div>

        <div className="flex items-center gap-2.5">
          <AudioSpectrum analyser={analyser} isPlaying={isPlaying} className="hidden sm:block" />

          <button
            type="button"
            onClick={() => setLooping((l) => !l)}
            aria-pressed={looping}
            aria-label={looping ? t?.playerLoopOne || "Loop track" : t?.playerLoopOff || "Loop off"}
            className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
            style={
              looping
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
            aria-label={`${t?.playerSpeedLabel || "Playback speed"} ${playbackRate}x`}
            className="px-2.5 h-8 rounded-full text-xs font-mono font-semibold tabular-nums cursor-pointer transition-colors"
            style={{
              backgroundColor: playbackRate !== 1 ? "var(--accent-soft)" : "var(--surface-soft)",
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
              aria-label={effectivelyMuted ? t?.playerUnmuteLabel || "Unmute" : t?.playerMuteLabel || "Mute"}
              className="p-1.5 rounded-full cursor-pointer hover:opacity-80"
              style={{ color: effectivelyMuted ? "var(--danger)" : "var(--ink-secondary)" }}
            >
              {effectivelyMuted ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
            </button>
            <input
              type="range"
              min={0}
              max={1}
              step={0.02}
              value={effectivelyMuted ? 0 : volume}
              onChange={(e) => {
                const v = clampVolume(Number(e.target.value));
                setVolume(v);
                if (v > 0) setMuted(false);
              }}
              aria-label={t?.playerVolumeLabel || "Volume"}
              className="vs-scrub vs-scrub-volume shrink-0"
              style={volStyle}
            />
          </div>
        </div>
      </div>

      {error && (
        <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
          {error}
        </p>
      )}
    </section>
  );
}
