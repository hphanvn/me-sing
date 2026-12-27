import { formatTime } from "../types";

export const PLAYBACK_RATES = [0.75, 1, 1.25, 1.5] as const;

export function nextPlaybackRate(current: number): number {
  const idx = PLAYBACK_RATES.findIndex((r) => Math.abs(r - current) < 0.01);
  if (idx < 0 || idx === PLAYBACK_RATES.length - 1) return PLAYBACK_RATES[0];
  return PLAYBACK_RATES[idx + 1];
}

export function formatRemaining(current: number, duration: number): string {
  const safeDur = Number.isFinite(duration) && duration > 0 ? duration : 0;
  const safeCur = Number.isFinite(current) && current > 0 ? current : 0;
  return `-${formatTime(Math.max(0, safeDur - safeCur))}`;
}

export function clampVolume(value: number): number {
  if (!Number.isFinite(value)) return 1;
  return Math.max(0, Math.min(1, value));
}

/** Resolve relative /api/... paths to absolute URLs so WaveSurfer v7 matches media.currentSrc. */
export function resolveAbsoluteAudioUrl(url: string): string {
  if (!url) return "";
  if (typeof window === "undefined") return url;
  try {
    return new URL(url, window.location.origin).href;
  } catch {
    return url;
  }
}

type AudioPlayListener = (activeSourceId: string) => void;
const playListeners = new Set<AudioPlayListener>();

/** Broadcast that a player or recorder has started so all other active players pause automatically. */
export function notifyAudioPlay(sourceId: string): void {
  for (const listener of playListeners) {
    listener(sourceId);
  }
}

/** Subscribe to other players/recorders starting; returns an unsubscribe cleanup callback. */
export function subscribeAudioPlay(sourceId: string, onOtherPlay: () => void): () => void {
  const handler: AudioPlayListener = (activeId) => {
    if (activeId !== sourceId) onOtherPlay();
  };
  playListeners.add(handler);
  return () => {
    playListeners.delete(handler);
  };
}

let sharedAudioCtx: AudioContext | null = null;
const analyserCache = new WeakMap<HTMLAudioElement, AnalyserNode>();

function getAudioContextConstructor(): typeof AudioContext | null {
  if (typeof window === "undefined") return null;
  return (
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext ||
    null
  );
}

function getSharedAudioContext(): AudioContext | null {
  if (sharedAudioCtx && sharedAudioCtx.state !== "closed") {
    return sharedAudioCtx;
  }
  const AudioCtx = getAudioContextConstructor();
  if (!AudioCtx) return null;
  try {
    sharedAudioCtx = new AudioCtx();
    return sharedAudioCtx;
  } catch {
    return null;
  }
}

/** Unlock/resume the shared AudioContext synchronously inside a user gesture handler. */
export function resumeSharedAudioContext(): void {
  const ctx = getSharedAudioContext();
  if (ctx && ctx.state === "suspended") {
    void ctx.resume().catch(() => {
      // Ignore autoplay resume rejections; native element playback still runs.
    });
  }
}

function isSafeAnalyserUrl(src: string): boolean {
  if (!src || typeof window === "undefined") return false;
  if (src.startsWith("//")) return false;
  if (src.startsWith("blob:")) return src.startsWith(`blob:${window.location.origin}/`);
  try {
    const parsed = new URL(src, window.location.origin);
    return parsed.origin === window.location.origin;
  } catch {
    return false;
  }
}

/**
 * Lazily attach a Web Audio AnalyserNode using a single shared AudioContext (zero per-mount leak).
 * INVARIANT: createMediaElementSource permanently routes an element through Web Audio, so only
 * attach on verified same-origin or same-origin blob URLs (never cross-origin non-CORS streams).
 */
export function getOrCreateAnalyser(el: HTMLAudioElement, urlHint?: string): AnalyserNode | null {
  const src = urlHint || el.currentSrc || el.getAttribute("src") || "";
  if (!isSafeAnalyserUrl(src)) return null;

  const existing = analyserCache.get(el);
  if (existing) {
    resumeSharedAudioContext();
    return existing;
  }

  const ctx = getSharedAudioContext();
  if (!ctx) return null;

  try {
    const source = ctx.createMediaElementSource(el);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 64;
    analyser.smoothingTimeConstant = 0.78;
    source.connect(analyser);
    analyser.connect(ctx.destination);
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {
        // Ignore resume failure until next user gesture.
      });
    }
    analyserCache.set(el, analyser);
    return analyser;
  } catch {
    return null;
  }
}
