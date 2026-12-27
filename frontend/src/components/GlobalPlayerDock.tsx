import {
  ChevronDown,
  ChevronUp,
  Disc3,
  Download,
  ListMusic,
  Pause,
  Play,
  Repeat,
  Repeat1,
  RotateCcw,
  RotateCw,
  Shuffle,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import type { CSSProperties } from "react";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { formatRemaining, useAudioPlayer } from "../audio";
import { formatTime } from "../types";
import { AudioSpectrum } from "./AudioSpectrum";

interface GlobalPlayerDockProps {
  t: Record<string, string>;
}

export function GlobalPlayerDock({ t }: GlobalPlayerDockProps) {
  const {
    queue,
    currentIndex,
    currentTrack,
    activeVariantId,
    activeDownloadUrl,
    isPlaying,
    currentTime,
    duration,
    bufferedSec,
    volume,
    muted,
    playbackRate,
    repeat,
    shuffle,
    errorCode,
    analyser,
    playQueue,
    togglePlay,
    seek,
    skipBy,
    next,
    prev,
    selectVariant,
    setVolume,
    toggleMute,
    cycleSpeed,
    cycleRepeat,
    toggleShuffle,
    close,
  } = useAudioPlayer();

  const [showRemaining, setShowRemaining] = useState(false);
  const [queueOpen, setQueueOpen] = useState(false);
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const dockRef = useRef<HTMLElement | null>(null);
  const queueBtnRef = useRef<HTMLButtonElement | null>(null);
  const queuePanelRef = useRef<HTMLDivElement | null>(null);
  const mobileToggleBtnRef = useRef<HTMLButtonElement | null>(null);
  const mobilePanelRef = useRef<HTMLDivElement | null>(null);
  const hasQueue = queue.length > 1;
  const effectivelyMuted = muted || volume === 0;
  const errorText = errorCode ? t.playerNoAudioError || "Could not play audio stream." : null;

  // Reset popover states when dock closes or queue shrinks to a single track.
  useEffect(() => {
    if (!currentTrack) {
      setQueueOpen(false);
      setMobileExpanded(false);
    } else if (!hasQueue) {
      setQueueOpen(false);
    }
  }, [currentTrack, hasQueue]);

  // Focus first meaningful control inside desktop queue popover or mobile panel on open.
  useEffect(() => {
    if (!queueOpen) return;
    const panel = queuePanelRef.current;
    const target =
      panel?.querySelector<HTMLButtonElement>('[aria-current="true"]') ??
      panel?.querySelector<HTMLButtonElement>("button:not(:disabled)");
    target?.focus();
  }, [queueOpen]);

  useEffect(() => {
    if (!mobileExpanded) return;
    const target = mobilePanelRef.current?.querySelector<HTMLElement>(
      'button:not(:disabled), a[href], input:not(:disabled)'
    );
    target?.focus();
  }, [mobileExpanded]);

  // Close popovers on Escape (restoring trigger focus) or outside pointer click.
  useEffect(() => {
    if (!queueOpen && !mobileExpanded) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (queueOpen) {
          setQueueOpen(false);
          queueBtnRef.current?.focus();
        }
        if (mobileExpanded) {
          setMobileExpanded(false);
          mobileToggleBtnRef.current?.focus();
        }
      }
    };
    const onPointerDown = (e: PointerEvent) => {
      if (dockRef.current && !dockRef.current.contains(e.target as Node)) {
        setQueueOpen(false);
        setMobileExpanded(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("pointerdown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointerdown", onPointerDown);
    };
  }, [mobileExpanded, queueOpen]);

  // Bind global Space shortcut only while dock audio plays; honor defaultPrevented and skip <summary>.
  useEffect(() => {
    if (!currentTrack || !isPlaying) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el?.isContentEditable) return;
      if (e.code === "Space" && tag !== "BUTTON" && tag !== "A" && tag !== "SUMMARY") {
        e.preventDefault();
        togglePlay();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [currentTrack, isPlaying, togglePlay]);

  if (!currentTrack) return null;

  const canNext = hasQueue && (repeat === "all" || shuffle || currentIndex + 1 < queue.length);
  const variants = currentTrack.variants ?? [];
  const scrubPct = duration > 0 ? Math.max(0, Math.min(100, (currentTime / duration) * 100)) : 0;
  const bufPct = duration > 0 ? Math.max(scrubPct, Math.min(100, (bufferedSec / duration) * 100)) : 0;
  const volPct = (effectivelyMuted ? 0 : volume) * 100;
  const scrubStyle = {
    "--scrub-pct": `${scrubPct}%`,
    "--buf-pct": `${bufPct}%`,
  } as CSSProperties;
  const volStyle = { "--scrub-pct": `${volPct}%` } as CSSProperties;
  const loopLabel =
    repeat === "one"
      ? t.playerLoopOne || "Loop track"
      : repeat === "all"
        ? t.playerLoopAll || "Loop queue"
        : t.playerLoopOff || "Loop off";
  const rightTime =
    showRemaining && duration > 0 ? formatRemaining(currentTime, duration) : formatTime(duration);
  const activeVariantLabel = variants.find((v) => v.id === activeVariantId)?.label;

  const handleDockKeyDown = (e: React.KeyboardEvent<HTMLElement>) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    const target = e.target as HTMLElement | null;
    const tag = target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      skipBy(-5);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      skipBy(5);
    } else if (e.key === "m" || e.key === "M") {
      if (e.repeat) return;
      e.preventDefault();
      e.stopPropagation();
      toggleMute();
    } else if (e.key === "l" || e.key === "L") {
      if (e.repeat) return;
      e.preventDefault();
      e.stopPropagation();
      cycleRepeat();
    } else if (e.code === "Space" && tag !== "BUTTON" && tag !== "A" && tag !== "SUMMARY" && !isPlaying) {
      if (e.repeat) return;
      e.preventDefault();
      togglePlay();
    }
  };

  return (
    <aside
      ref={dockRef}
      role="region"
      aria-label={t.audioPlayerDockLabel || "Studio audio player"}
      onKeyDown={handleDockKeyDown}
      className="fixed inset-x-0 bottom-0 z-40 vs-player-dock"
      style={{ paddingBottom: "env(safe-area-inset-bottom, 0px)" }}
    >
      {/* Full-width top interactive scrub rail (24px hit area, flush top edge) */}
      <input
        type="range"
        min={0}
        max={Math.max(0.1, duration || 0.1)}
        step={0.05}
        value={Math.min(currentTime, duration || 0.1)}
        disabled={duration <= 0}
        onChange={(e) => seek(Number(e.target.value))}
        aria-label={t.playerSeekLabel || "Seek audio"}
        className="vs-scrub vs-scrub-dock relative z-10 w-full block"
        style={scrubStyle}
      />

      {/* Desktop Queue Popover */}
      {queueOpen && hasQueue && (
        <div
          ref={queuePanelRef}
          role="region"
          aria-label={t.playerQueueLabel || "Queue"}
          className="hidden sm:block absolute bottom-full right-4 mb-2 w-80 max-h-72 overflow-y-auto vs-card p-3 space-y-1.5"
        >
          <div
            className="flex items-center justify-between px-1 pb-1 border-b"
            style={{ borderColor: "var(--border-hairline)" }}
          >
            <span className="text-xs font-semibold">
              {t.playerQueueLabel || "Queue"} ({queue.length})
            </span>
            <button
              type="button"
              onClick={() => {
                setQueueOpen(false);
                queueBtnRef.current?.focus();
              }}
              aria-label={t.closeBtn || "Close"}
              className="p-1.5 rounded-full cursor-pointer hover:opacity-80"
              style={{ color: "var(--ink-muted)" }}
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <ol className="space-y-1 m-0 p-0 list-none">
            {queue.map((item, idx) => {
              const active = idx === currentIndex;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    aria-current={active ? "true" : undefined}
                    onClick={() => playQueue(queue, idx)}
                    className="w-full flex items-center gap-2.5 px-2 py-1.5 rounded-lg text-left text-xs cursor-pointer transition-colors"
                    style={{
                      backgroundColor: active ? "var(--accent-soft)" : "transparent",
                      color: active ? "var(--accent)" : "var(--ink-primary)",
                    }}
                  >
                    <span
                      className="w-4 text-center font-mono text-[11px] shrink-0"
                      style={{ color: active ? "var(--accent)" : "var(--ink-muted)" }}
                    >
                      {idx + 1}
                    </span>
                    <span className="truncate flex-1 font-medium">{item.title}</span>
                    {item.durationSec ? (
                      <span
                        className="font-mono text-[11px] tabular-nums shrink-0"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        {formatTime(item.durationSec)}
                      </span>
                    ) : null}
                  </button>
                </li>
              );
            })}
          </ol>
        </div>
      )}

      {/* Mobile Expandable Panel */}
      {mobileExpanded && (
        <div
          ref={mobilePanelRef}
          className="sm:hidden absolute inset-x-0 bottom-full vs-player-panel p-4 space-y-3.5 max-h-[60vh] overflow-y-auto"
          role="region"
          aria-label={t.playerMoreControls || "More player controls"}
        >
          {variants.length > 1 && (
            <div className="flex flex-wrap gap-1.5" role="group" aria-label={t.playerSourceLabel || "Audio source"}>
              {variants.map((v) => {
                const active = v.id === activeVariantId;
                return (
                  <button
                    key={v.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => selectVariant(v.id)}
                    className="px-2.5 py-1 rounded-full text-xs font-semibold cursor-pointer"
                    style={{
                      backgroundColor: active ? "var(--accent)" : "var(--surface-soft)",
                      color: active ? "var(--accent-ink)" : "var(--ink-secondary)",
                    }}
                  >
                    {v.label}
                  </button>
                );
              })}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => skipBy(-10)}
                aria-label={t.playerSkipBack || "Back 10 seconds"}
                className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => skipBy(10)}
                aria-label={t.playerSkipForward || "Forward 10 seconds"}
                className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
              >
                <RotateCw className="w-3.5 h-3.5" />
              </button>
              {hasQueue && (
                <button
                  type="button"
                  onClick={toggleShuffle}
                  aria-pressed={shuffle}
                  aria-label={t.playerShuffleLabel || "Shuffle queue"}
                  className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
                  style={shuffle ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
                >
                  <Shuffle className="w-3.5 h-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={cycleRepeat}
                aria-label={loopLabel}
                className="vs-btn-secondary w-8 h-8 flex items-center justify-center cursor-pointer"
                style={repeat !== "off" ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
              >
                {repeat === "one" ? <Repeat1 className="w-3.5 h-3.5" /> : <Repeat className="w-3.5 h-3.5" />}
              </button>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={cycleSpeed}
                aria-label={`${t.playerSpeedLabel || "Playback speed"} ${playbackRate}x`}
                className="px-2.5 h-8 rounded-full text-xs font-mono font-semibold tabular-nums cursor-pointer"
                style={{
                  backgroundColor: playbackRate !== 1 ? "var(--accent-soft)" : "var(--surface-soft)",
                  color: playbackRate !== 1 ? "var(--accent)" : "var(--ink-secondary)",
                  border: `1px solid ${playbackRate !== 1 ? "var(--accent)" : "var(--border-hairline)"}`,
                }}
              >
                {playbackRate}×
              </button>
              {activeDownloadUrl && (
                <a
                  href={activeDownloadUrl}
                  download
                  aria-label={t.downloadRenderBtn || "Download"}
                  className="vs-btn-secondary w-8 h-8 flex items-center justify-center"
                >
                  <Download className="w-3.5 h-3.5" />
                </a>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={toggleMute}
              aria-label={effectivelyMuted ? t.playerUnmuteLabel || "Unmute" : t.playerMuteLabel || "Mute"}
              className="p-1.5 rounded-full cursor-pointer"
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
              onChange={(e) => setVolume(Number(e.target.value))}
              aria-label={t.playerVolumeLabel || "Volume"}
              className="vs-scrub flex-1"
              style={volStyle}
            />
            <button
              type="button"
              onClick={() => setShowRemaining((v) => !v)}
              className="text-[11px] font-mono tabular-nums shrink-0 cursor-pointer"
              style={{ color: "var(--ink-secondary)" }}
            >
              {formatTime(currentTime)} / {rightTime}
            </button>
          </div>

          {hasQueue && (
            <div className="pt-2 border-t space-y-1" style={{ borderColor: "var(--border-hairline)" }}>
              <div className="text-[11px] font-semibold" style={{ color: "var(--ink-muted)" }}>
                {t.playerQueueLabel || "Queue"} ({queue.length})
              </div>
              {queue.map((item, idx) => {
                const active = idx === currentIndex;
                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-current={active ? "true" : undefined}
                    onClick={() => playQueue(queue, idx)}
                    className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-left text-xs cursor-pointer"
                    style={{
                      backgroundColor: active ? "var(--accent-soft)" : "transparent",
                      color: active ? "var(--accent)" : "var(--ink-primary)",
                    }}
                  >
                    <span className="font-mono text-[11px] w-4 shrink-0">{idx + 1}</span>
                    <span className="truncate flex-1">{item.title}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Tablet/Desktop Bar (flex at sm, balanced auto-right at md/lg, 3-zone grid at xl) */}
      <div className="hidden sm:flex sm:items-center sm:justify-between xl:grid xl:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] gap-3 lg:gap-4 px-3.5 md:px-4 lg:px-6 h-[68px]">
        {/* Left: Now Playing + Variant Switcher */}
        <div className="flex items-center gap-2.5 md:gap-3 min-w-0 flex-1 xl:flex-none">
          <span
            className="w-9 h-9 rounded-lg hidden md:flex items-center justify-center shrink-0"
            style={{ backgroundColor: "var(--surface-soft)", color: "var(--accent)" }}
            aria-hidden="true"
          >
            {isPlaying ? (
              <span className="vs-eq-bars">
                <span className="vs-eq-bar" />
                <span className="vs-eq-bar" />
                <span className="vs-eq-bar" />
                <span className="vs-eq-bar" />
              </span>
            ) : (
              <Disc3 className="w-4 h-4" />
            )}
          </span>
          <div className="min-w-0 space-y-0.5">
            {currentTrack.projectId ? (
              <Link
                to={`/projects/${currentTrack.projectId}`}
                className="block text-sm font-semibold truncate hover:underline"
              >
                {currentTrack.title}
              </Link>
            ) : (
              <div className="text-sm font-semibold truncate">{currentTrack.title}</div>
            )}
            <div className="flex items-center gap-1.5 overflow-x-auto">
              {variants.length > 1 ? (
                variants.map((v) => {
                  const active = v.id === activeVariantId;
                  return (
                    <button
                      key={v.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => selectVariant(v.id)}
                      className="px-2 py-0.5 rounded-full text-[11px] font-semibold whitespace-nowrap shrink-0 cursor-pointer transition-colors"
                      style={{
                        backgroundColor: active ? "var(--accent-soft)" : "var(--surface-soft)",
                        color: active ? "var(--accent)" : "var(--ink-secondary)",
                        border: `1px solid ${active ? "var(--accent)" : "transparent"}`,
                      }}
                    >
                      {v.label}
                    </button>
                  );
                })
              ) : (
                <span className="text-[11px] truncate" style={{ color: "var(--ink-muted)" }}>
                  {currentTrack.subtitle || t.playerNowPlaying || "Now playing"}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Center: Pro Transport */}
        <div className="flex items-center gap-1 lg:gap-1.5 shrink-0">
          {hasQueue && (
            <button
              type="button"
              onClick={toggleShuffle}
              aria-pressed={shuffle}
              aria-label={t.playerShuffleLabel || "Shuffle queue"}
              className="hidden xl:inline-flex p-2 rounded-full cursor-pointer hover:opacity-80"
              style={{ color: shuffle ? "var(--accent)" : "var(--ink-muted)" }}
            >
              <Shuffle className="w-3.5 h-3.5" />
            </button>
          )}
          {hasQueue && (
            <button
              type="button"
              onClick={prev}
              aria-label={t.playerPrevTrack || "Previous track"}
              className="p-1.5 lg:p-2 rounded-full cursor-pointer hover:opacity-80"
              style={{ color: "var(--ink-primary)" }}
            >
              <SkipBack className="w-4 h-4" />
            </button>
          )}
          <button
            type="button"
            onClick={() => skipBy(-10)}
            aria-label={t.playerSkipBack || "Back 10 seconds"}
            className="hidden md:inline-flex p-2 rounded-full cursor-pointer hover:opacity-80"
            style={{ color: "var(--ink-secondary)" }}
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={togglePlay}
            aria-label={isPlaying ? t.playerPauseTrack || "Pause" : t.playerPlayTrack || "Play"}
            className="vs-btn-primary w-10 h-10 flex items-center justify-center shrink-0 cursor-pointer"
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
          </button>
          <button
            type="button"
            onClick={() => skipBy(10)}
            aria-label={t.playerSkipForward || "Forward 10 seconds"}
            className="hidden md:inline-flex p-2 rounded-full cursor-pointer hover:opacity-80"
            style={{ color: "var(--ink-secondary)" }}
          >
            <RotateCw className="w-3.5 h-3.5" />
          </button>
          {hasQueue && (
            <button
              type="button"
              disabled={!canNext}
              onClick={next}
              aria-label={t.playerNextTrack || "Next track"}
              className="p-1.5 lg:p-2 rounded-full cursor-pointer hover:opacity-80 disabled:opacity-35 disabled:cursor-not-allowed"
              style={{ color: "var(--ink-primary)" }}
            >
              <SkipForward className="w-4 h-4" />
            </button>
          )}
          <button
            type="button"
            onClick={cycleRepeat}
            aria-label={loopLabel}
            className="hidden md:inline-flex p-2 rounded-full cursor-pointer hover:opacity-80"
            style={{ color: repeat !== "off" ? "var(--accent)" : "var(--ink-muted)" }}
          >
            {repeat === "one" ? <Repeat1 className="w-3.5 h-3.5" /> : <Repeat className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => setShowRemaining((v) => !v)}
            title={t.playerElapsedToggle || "Toggle remaining time"}
            className="hidden xl:inline-flex ml-1 text-[11px] font-mono tabular-nums cursor-pointer hover:opacity-80 whitespace-nowrap"
            style={{ color: "var(--ink-secondary)" }}
          >
            {formatTime(currentTime)} / {rightTime}
          </button>
        </div>

        {/* Right: Spectrum + Speed + Volume + Queue + Close */}
        <div className="flex items-center justify-end gap-1.5 lg:gap-2 min-w-0 shrink-0">
          <AudioSpectrum analyser={analyser} isPlaying={isPlaying} width={70} height={22} className="hidden xl:block" />

          <button
            type="button"
            onClick={cycleSpeed}
            aria-label={`${t.playerSpeedLabel || "Playback speed"} ${playbackRate}x`}
            className="px-2 h-7 rounded-full text-[11px] font-mono font-semibold tabular-nums cursor-pointer shrink-0"
            style={{
              backgroundColor: playbackRate !== 1 ? "var(--accent-soft)" : "var(--surface-soft)",
              color: playbackRate !== 1 ? "var(--accent)" : "var(--ink-secondary)",
              border: `1px solid ${playbackRate !== 1 ? "var(--accent)" : "var(--border-hairline)"}`,
            }}
          >
            {playbackRate}×
          </button>

          <button
            type="button"
            onClick={toggleMute}
            aria-label={effectivelyMuted ? t.playerUnmuteLabel || "Unmute" : t.playerMuteLabel || "Mute"}
            className="p-1.5 rounded-full cursor-pointer hover:opacity-80 shrink-0"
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
            onChange={(e) => setVolume(Number(e.target.value))}
            aria-label={t.playerVolumeLabel || "Volume"}
            className="vs-scrub vs-scrub-volume hidden lg:block shrink-0"
            style={volStyle}
          />

          {activeDownloadUrl && (
            <a
              href={activeDownloadUrl}
              download
              aria-label={t.downloadRenderBtn || "Download"}
              className="hidden md:inline-flex p-1.5 rounded-full hover:opacity-80 shrink-0"
              style={{ color: "var(--ink-secondary)" }}
            >
              <Download className="w-4 h-4" />
            </a>
          )}

          {hasQueue && (
            <button
              ref={queueBtnRef}
              type="button"
              onClick={() => {
                setMobileExpanded(false);
                setQueueOpen((o) => !o);
              }}
              aria-expanded={queueOpen}
              aria-label={t.playerQueueLabel || "Queue"}
              className="px-2 h-7 rounded-full inline-flex items-center gap-1 text-[11px] font-mono cursor-pointer shrink-0"
              style={{
                backgroundColor: queueOpen ? "var(--accent-soft)" : "var(--surface-soft)",
                color: queueOpen ? "var(--accent)" : "var(--ink-secondary)",
                border: `1px solid ${queueOpen ? "var(--accent)" : "var(--border-hairline)"}`,
              }}
            >
              <ListMusic className="w-3.5 h-3.5" />
              {queue.length}
            </button>
          )}

          <button
            type="button"
            onClick={close}
            aria-label={t.playerCloseLabel || "Close player"}
            className="p-1.5 rounded-full cursor-pointer hover:opacity-80 shrink-0"
            style={{ color: "var(--ink-muted)" }}
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Mobile Compact Row */}
      <div className="sm:hidden flex items-center gap-2 px-3 min-h-14 pt-2.5 pb-1.5">
        <div className="min-w-0 flex-1">
          {currentTrack.projectId ? (
            <Link
              to={`/projects/${currentTrack.projectId}`}
              className="block text-xs font-semibold truncate"
            >
              {currentTrack.title}
            </Link>
          ) : (
            <div className="text-xs font-semibold truncate">{currentTrack.title}</div>
          )}
          <div
            role={errorText ? "alert" : undefined}
            className={`text-[11px] font-mono tabular-nums ${errorText ? "" : "truncate"}`}
            style={{ color: errorText ? "var(--danger)" : "var(--ink-muted)" }}
          >
            {errorText || `${activeVariantLabel ? `${activeVariantLabel} · ` : ""}${formatTime(currentTime)} / ${formatTime(duration)}`}
          </div>
        </div>

        {hasQueue && (
          <button
            type="button"
            onClick={prev}
            aria-label={t.playerPrevTrack || "Previous track"}
            className="p-1.5 rounded-full cursor-pointer"
            style={{ color: "var(--ink-secondary)" }}
          >
            <SkipBack className="w-4 h-4" />
          </button>
        )}

        <button
          type="button"
          onClick={togglePlay}
          aria-label={isPlaying ? t.playerPauseTrack || "Pause" : t.playerPlayTrack || "Play"}
          className="vs-btn-primary w-9 h-9 flex items-center justify-center shrink-0 cursor-pointer"
        >
          {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
        </button>

        {hasQueue && (
          <button
            type="button"
            disabled={!canNext}
            onClick={next}
            aria-label={t.playerNextTrack || "Next track"}
            className="p-1.5 rounded-full cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed"
            style={{ color: "var(--ink-secondary)" }}
          >
            <SkipForward className="w-4 h-4" />
          </button>
        )}

        <button
          ref={mobileToggleBtnRef}
          type="button"
          onClick={() => {
            setQueueOpen(false);
            setMobileExpanded((v) => !v);
          }}
          aria-expanded={mobileExpanded}
          aria-label={t.playerMoreControls || "More player controls"}
          className="p-1.5 rounded-full cursor-pointer"
          style={{ color: mobileExpanded ? "var(--accent)" : "var(--ink-secondary)" }}
        >
          {mobileExpanded ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
        </button>

        <button
          type="button"
          onClick={close}
          aria-label={t.playerCloseLabel || "Close player"}
          className="p-1.5 rounded-full cursor-pointer"
          style={{ color: "var(--ink-muted)" }}
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {errorText && (
        <div
          role="alert"
          className="hidden sm:block px-6 pb-2 text-[11px] font-medium"
          style={{ color: "var(--danger)" }}
        >
          {errorText}
        </div>
      )}
    </aside>
  );
}
