import type { ReactNode } from "react";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import {
  clampVolume,
  getOrCreateAnalyser,
  nextPlaybackRate,
  notifyAudioPlay,
  resumeSharedAudioContext,
  subscribeAudioPlay,
} from "./audioBus";

export type RepeatMode = "off" | "all" | "one";
export type PlayerErrorCode = "play" | "load" | null;

export interface PlayerTrackVariant {
  id: string;
  label: string;
  url: string;
  downloadUrl?: string;
}

export interface PlayerTrack {
  id: string;
  title: string;
  subtitle?: string;
  url: string;
  downloadUrl?: string;
  durationSec?: number;
  projectId?: string;
  variants?: PlayerTrackVariant[];
  activeVariantId?: string;
}

interface PendingResume {
  time: number;
  shouldPlay: boolean;
}

interface PlayerContextValue {
  queue: PlayerTrack[];
  currentIndex: number;
  currentTrack: PlayerTrack | null;
  activeVariantId: string | null;
  activeUrl: string | null;
  activeDownloadUrl: string | null;
  isPlaying: boolean;
  isLoading: boolean;
  currentTime: number;
  duration: number;
  bufferedSec: number;
  volume: number;
  muted: boolean;
  playbackRate: number;
  repeat: RepeatMode;
  shuffle: boolean;
  errorCode: PlayerErrorCode;
  analyser: AnalyserNode | null;
  playQueue: (tracks: PlayerTrack[], startIndex?: number, startTime?: number) => void;
  playTrack: (track: PlayerTrack, startTime?: number) => void;
  togglePlay: () => void;
  pause: () => void;
  seek: (sec: number) => void;
  skipBy: (deltaSec: number) => void;
  next: () => void;
  prev: () => void;
  selectVariant: (variantId: string) => void;
  setVolume: (v: number) => void;
  toggleMute: () => void;
  cycleSpeed: () => void;
  cycleRepeat: () => void;
  toggleShuffle: () => void;
  pruneTracks: (shouldRemove: (track: PlayerTrack) => boolean) => void;
  close: () => void;
}

const PlayerContext = createContext<PlayerContextValue | null>(null);

const VOLUME_STORAGE_KEY = "vs-player-vol";
const DOCK_SOURCE_ID = "global-dock";

function readInitialVolume(): number {
  try {
    const raw = localStorage.getItem(VOLUME_STORAGE_KEY);
    if (raw === null) return 1;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? clampVolume(parsed) : 1;
  } catch {
    return 1;
  }
}

function resolveTrackMedia(track: PlayerTrack | null, variantId: string | null): {
  variantId: string | null;
  url: string | null;
  downloadUrl: string | null;
} {
  if (!track) return { variantId: null, url: null, downloadUrl: null };
  const variants = track.variants;
  if (variants && variants.length > 0) {
    const matched =
      (variantId && variants.find((v) => v.id === variantId)) ||
      (track.activeVariantId && variants.find((v) => v.id === track.activeVariantId)) ||
      variants[0];
    // Never fall back to track.downloadUrl for a variant without its own downloadable asset.
    return {
      variantId: matched.id,
      url: matched.url,
      downloadUrl: matched.downloadUrl ?? null,
    };
  }
  return {
    variantId: null,
    url: track.url,
    downloadUrl: track.downloadUrl ?? null,
  };
}

function pickNextShuffledIndex(length: number, current: number): number {
  if (length <= 1) return current;
  let candidate = Math.floor(Math.random() * (length - 1));
  if (candidate >= current) candidate += 1;
  return candidate;
}

export function PlayerProvider({ children }: { children: ReactNode }) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const playGenRef = useRef(0);
  const intendedPlayingRef = useRef(false);
  const pendingResumeRef = useRef<PendingResume | null>(null);
  const queueRef = useRef<PlayerTrack[]>([]);
  const latestStateRef = useRef({
    currentIndex: -1,
    repeat: "off" as RepeatMode,
    shuffle: false,
    playbackRate: 1,
    volume: 1,
    muted: false,
    isPlaying: false,
    currentTime: 0,
    duration: 0,
  });

  const [queue, setQueue] = useState<PlayerTrack[]>([]);
  const [currentIndex, setCurrentIndex] = useState(-1);
  const [activeVariantId, setActiveVariantId] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [bufferedSec, setBufferedSec] = useState(0);
  const [volume, setVolumeState] = useState<number>(readInitialVolume);
  const [muted, setMuted] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [repeat, setRepeat] = useState<RepeatMode>("off");
  const [shuffle, setShuffle] = useState(false);
  const [errorCode, setErrorCode] = useState<PlayerErrorCode>(null);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);

  const currentTrack = currentIndex >= 0 && currentIndex < queue.length ? queue[currentIndex] : null;
  const resolved = useMemo(
    () => resolveTrackMedia(currentTrack, activeVariantId),
    [currentTrack, activeVariantId]
  );
  const activeUrl = resolved.url;
  const activeDownloadUrl = resolved.downloadUrl;

  queueRef.current = queue;
  latestStateRef.current = {
    currentIndex,
    repeat,
    shuffle,
    playbackRate,
    volume,
    muted,
    isPlaying,
    currentTime,
    duration,
  };

  const applyElementSettings = useCallback((el: HTMLAudioElement) => {
    const s = latestStateRef.current;
    el.volume = s.volume;
    el.muted = s.muted;
    el.playbackRate = s.playbackRate;
  }, []);

  const startPlayback = useCallback(
    (el: HTMLAudioElement, urlHint?: string) => {
      const myGen = ++playGenRef.current;
      intendedPlayingRef.current = true;
      if (pendingResumeRef.current) {
        pendingResumeRef.current = { ...pendingResumeRef.current, shouldPlay: true };
      }
      setErrorCode(null);
      notifyAudioPlay(DOCK_SOURCE_ID);
      applyElementSettings(el);
      resumeSharedAudioContext();
      const node = getOrCreateAnalyser(el, urlHint);
      if (node) setAnalyser(node);
      const promise = el.play();
      if (promise) {
        promise
          .then(() => {
            if (myGen !== playGenRef.current || !intendedPlayingRef.current) {
              if (!intendedPlayingRef.current) el.pause();
              return;
            }
            setIsPlaying(true);
            setIsLoading(false);
          })
          .catch((err: unknown) => {
            if (myGen !== playGenRef.current) return;
            if (err instanceof DOMException && err.name === "AbortError") return;
            intendedPlayingRef.current = false;
            setIsPlaying(false);
            setIsLoading(false);
            if (pendingResumeRef.current) {
              pendingResumeRef.current = { ...pendingResumeRef.current, shouldPlay: false };
            }
            setErrorCode("play");
          });
      }
    },
    [applyElementSettings]
  );

  /** Imperatively assign src inside user gestures so play() and AudioContext stay unlocked. */
  const loadAndMaybePlay = useCallback(
    (url: string, startTime: number, shouldPlay: boolean) => {
      const el = audioRef.current;
      if (!el) {
        intendedPlayingRef.current = shouldPlay;
        pendingResumeRef.current = { time: Math.max(0, startTime), shouldPlay };
        return;
      }
      playGenRef.current += 1;
      intendedPlayingRef.current = shouldPlay;
      if (!shouldPlay) {
        el.pause();
        setIsPlaying(false);
      }
      setErrorCode(null);
      setBufferedSec(0);
      setIsLoading(true);
      const safeStart = Math.max(0, startTime);
      const sameSrc = el.getAttribute("src") === url;

      if (!sameSrc || el.readyState < 1 || el.error) {
        pendingResumeRef.current = { time: safeStart, shouldPlay };
        if (!sameSrc) {
          el.src = url;
        } else if (el.error) {
          el.load();
        }
        applyElementSettings(el);
        if (shouldPlay) {
          startPlayback(el, url);
        }
        return;
      }

      pendingResumeRef.current = null;
      applyElementSettings(el);
      const maxT =
        Number.isFinite(el.duration) && el.duration > 0 ? Math.max(0, el.duration - 0.05) : safeStart;
      el.currentTime = Math.min(safeStart, maxT);
      setCurrentTime(el.currentTime);
      if (shouldPlay) {
        startPlayback(el, url);
      } else {
        setIsLoading(false);
      }
    },
    [applyElementSettings, startPlayback]
  );

  const pause = useCallback(() => {
    playGenRef.current += 1;
    intendedPlayingRef.current = false;
    if (pendingResumeRef.current) {
      pendingResumeRef.current = { ...pendingResumeRef.current, shouldPlay: false };
    }
    const el = audioRef.current;
    if (el) el.pause();
    setIsPlaying(false);
  }, []);

  // Pause global dock automatically whenever any inline player or mic recorder starts.
  useEffect(() => {
    return subscribeAudioPlay(DOCK_SOURCE_ID, () => {
      pause();
    });
  }, [pause]);

  // Keep volume, mute, and playback rate synced to the persistent audio element.
  useEffect(() => {
    const el = audioRef.current;
    if (el) {
      el.volume = volume;
      el.muted = muted;
      el.playbackRate = playbackRate;
    }
  }, [volume, muted, playbackRate, activeUrl]);

  const selectIndex = useCallback(
    (nextIdx: number, startTime = 0, shouldPlay = true) => {
      const tracks = queueRef.current;
      if (nextIdx < 0 || nextIdx >= tracks.length) return;
      const target = tracks[nextIdx];
      const nextVar = target.activeVariantId ?? target.variants?.[0]?.id ?? null;
      const targetResolved = resolveTrackMedia(target, nextVar);
      playGenRef.current += 1;
      latestStateRef.current.currentIndex = nextIdx;
      setCurrentIndex(nextIdx);
      setActiveVariantId(nextVar);
      setCurrentTime(Math.max(0, startTime));
      setDuration(target.durationSec ?? 0);
      setErrorCode(null);
      if (targetResolved.url) {
        loadAndMaybePlay(targetResolved.url, startTime, shouldPlay);
      }
    },
    [loadAndMaybePlay]
  );

  const playQueue = useCallback(
    (tracks: PlayerTrack[], startIndex = 0, startTime = 0) => {
      if (tracks.length === 0) return;
      const idx = Math.max(0, Math.min(startIndex, tracks.length - 1));
      const target = tracks[idx];
      const nextVar = target.activeVariantId ?? target.variants?.[0]?.id ?? null;
      const targetResolved = resolveTrackMedia(target, nextVar);
      const safeStart = Math.max(0, startTime);

      queueRef.current = tracks;
      latestStateRef.current.currentIndex = idx;
      setQueue(tracks);
      setCurrentIndex(idx);
      setActiveVariantId(nextVar);
      setErrorCode(null);
      setCurrentTime(safeStart);
      setDuration(target.durationSec ?? 0);
      if (targetResolved.url) {
        loadAndMaybePlay(targetResolved.url, safeStart, true);
      }
    },
    [loadAndMaybePlay]
  );

  const playTrack = useCallback(
    (track: PlayerTrack, startTime = 0) => {
      playQueue([track], 0, startTime);
    },
    [playQueue]
  );

  const togglePlay = useCallback(() => {
    const el = audioRef.current;
    if (!el || !activeUrl) return;
    if (!el.paused && !el.ended) {
      pause();
      return;
    }
    if (el.error) {
      loadAndMaybePlay(activeUrl, latestStateRef.current.currentTime, true);
      return;
    }
    const atEnd =
      el.ended ||
      (Number.isFinite(el.duration) && el.duration > 0 && el.currentTime >= el.duration - 0.05);
    if (atEnd) {
      el.currentTime = 0;
      setCurrentTime(0);
    }
    startPlayback(el, activeUrl);
  }, [activeUrl, loadAndMaybePlay, pause, startPlayback]);

  const seek = useCallback((sec: number) => {
    const el = audioRef.current;
    const safeDur =
      el && Number.isFinite(el.duration) && el.duration > 0
        ? el.duration
        : latestStateRef.current.duration;
    const clamped = safeDur > 0 ? Math.max(0, Math.min(sec, safeDur)) : Math.max(0, sec);
    if (el) {
      if (el.readyState >= 1) {
        el.currentTime = clamped;
        if (pendingResumeRef.current) {
          pendingResumeRef.current = { ...pendingResumeRef.current, time: clamped };
        }
      } else {
        pendingResumeRef.current = {
          time: clamped,
          shouldPlay: intendedPlayingRef.current || Boolean(pendingResumeRef.current?.shouldPlay),
        };
      }
    }
    setCurrentTime(clamped);
  }, []);

  const skipBy = useCallback(
    (deltaSec: number) => {
      const cur =
        pendingResumeRef.current?.time ?? audioRef.current?.currentTime ?? latestStateRef.current.currentTime;
      seek(cur + deltaSec);
    },
    [seek]
  );

  const next = useCallback(() => {
    const tracks = queueRef.current;
    const { currentIndex: idx, shuffle: isShuffle, repeat: rep, isPlaying: playing } = latestStateRef.current;
    if (tracks.length === 0) return;
    if (tracks.length === 1) {
      seek(0);
      if (playing && audioRef.current && activeUrl) startPlayback(audioRef.current, activeUrl);
      return;
    }
    if (isShuffle) {
      selectIndex(pickNextShuffledIndex(tracks.length, idx), 0, true);
      return;
    }
    if (idx + 1 < tracks.length) {
      selectIndex(idx + 1, 0, true);
    } else if (rep === "all") {
      selectIndex(0, 0, true);
    }
  }, [activeUrl, seek, selectIndex, startPlayback]);

  const prev = useCallback(() => {
    const tracks = queueRef.current;
    const { currentIndex: idx, repeat: rep } = latestStateRef.current;
    if (tracks.length === 0) return;
    const cur =
      pendingResumeRef.current?.time ?? audioRef.current?.currentTime ?? latestStateRef.current.currentTime;
    if (cur > 3) {
      seek(0);
      return;
    }
    if (idx > 0) {
      selectIndex(idx - 1, 0, true);
    } else if (rep === "all" && tracks.length > 1) {
      selectIndex(tracks.length - 1, 0, true);
    } else {
      seek(0);
    }
  }, [seek, selectIndex]);

  const selectVariant = useCallback(
    (variantId: string) => {
      if (!currentTrack?.variants?.some((v) => v.id === variantId)) return;
      if (variantId === resolved.variantId) return;
      const el = audioRef.current;
      // Preserve pending target if a second variant switch happens before metadata loads.
      const resumeState: PendingResume = pendingResumeRef.current
        ? pendingResumeRef.current
        : {
            time: el ? el.currentTime : latestStateRef.current.currentTime,
            shouldPlay: intendedPlayingRef.current,
          };
      const targetResolved = resolveTrackMedia(currentTrack, variantId);
      playGenRef.current += 1;
      setActiveVariantId(variantId);
      if (targetResolved.url) {
        loadAndMaybePlay(targetResolved.url, resumeState.time, resumeState.shouldPlay);
      }
    },
    [currentTrack, loadAndMaybePlay, resolved.variantId]
  );

  const setVolume = useCallback((v: number) => {
    const clamped = clampVolume(v);
    setVolumeState(clamped);
    if (clamped > 0) setMuted(false);
    try {
      localStorage.setItem(VOLUME_STORAGE_KEY, String(clamped));
    } catch {
      // Ignore storage quota / private-mode errors.
    }
  }, []);

  const toggleMute = useCallback(() => {
    const { muted: curMuted, volume: curVol } = latestStateRef.current;
    if (curMuted || curVol === 0) {
      setMuted(false);
      if (curVol === 0) {
        setVolumeState(1);
        try {
          localStorage.setItem(VOLUME_STORAGE_KEY, "1");
        } catch {
          // Ignore storage quota / private-mode errors.
        }
      }
    } else {
      setMuted(true);
    }
  }, []);

  const cycleSpeed = useCallback(() => {
    setPlaybackRate((r) => nextPlaybackRate(r));
  }, []);

  const cycleRepeat = useCallback(() => {
    setRepeat((r) => (r === "off" ? "all" : r === "all" ? "one" : "off"));
  }, []);

  const toggleShuffle = useCallback(() => {
    setShuffle((s) => !s);
  }, []);

  const close = useCallback(() => {
    playGenRef.current += 1;
    intendedPlayingRef.current = false;
    pendingResumeRef.current = null;
    const el = audioRef.current;
    if (el) {
      el.pause();
      el.removeAttribute("src");
      el.load();
    }
    queueRef.current = [];
    latestStateRef.current.currentIndex = -1;
    setQueue([]);
    setCurrentIndex(-1);
    setActiveVariantId(null);
    setIsPlaying(false);
    setIsLoading(false);
    setCurrentTime(0);
    setDuration(0);
    setBufferedSec(0);
    setErrorCode(null);
    if (typeof navigator !== "undefined" && "mediaSession" in navigator) {
      try {
        navigator.mediaSession.setPositionState?.();
      } catch {
        // Ignore clear errors on unsupported browsers.
      }
    }
  }, []);

  const pruneTracks = useCallback(
    (shouldRemove: (track: PlayerTrack) => boolean) => {
      const tracks = queueRef.current;
      if (tracks.length === 0) return;
      const curIdx = latestStateRef.current.currentIndex;
      const curTrack = curIdx >= 0 && curIdx < tracks.length ? tracks[curIdx] : null;
      const nextQueue = tracks.filter((tr) => !shouldRemove(tr));
      if (nextQueue.length === tracks.length) return;
      if (nextQueue.length === 0) {
        close();
        return;
      }
      queueRef.current = nextQueue;
      setQueue(nextQueue);
      if (curTrack && shouldRemove(curTrack)) {
        selectIndex(Math.min(Math.max(0, curIdx), nextQueue.length - 1), 0, false);
        return;
      }
      if (curTrack) {
        const nextIdx = nextQueue.findIndex((tr) => tr.id === curTrack.id);
        if (nextIdx >= 0 && nextIdx !== curIdx) {
          latestStateRef.current.currentIndex = nextIdx;
          setCurrentIndex(nextIdx);
        }
      }
    },
    [close, selectIndex]
  );

  const handleLoadedMetadata = () => {
    const el = audioRef.current;
    if (!el) return;
    const metaDur = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : 0;
    if (metaDur > 0) setDuration(metaDur);
    applyElementSettings(el);
    const pending = pendingResumeRef.current;
    if (pending) {
      const clamped = metaDur > 0 ? Math.min(pending.time, Math.max(0, metaDur - 0.05)) : pending.time;
      if (clamped > 0 && Math.abs(el.currentTime - clamped) > 0.05) {
        el.currentTime = clamped;
      }
      setCurrentTime(el.currentTime);
      const shouldResume = pending.shouldPlay;
      pendingResumeRef.current = null;
      if (shouldResume && el.paused) {
        startPlayback(el, el.currentSrc || el.getAttribute("src") || undefined);
        return;
      }
    }
    setIsLoading(false);
  };

  const handleProgress = () => {
    const el = audioRef.current;
    if (!el || el.buffered.length === 0) return;
    try {
      setBufferedSec(el.buffered.end(el.buffered.length - 1));
    } catch {
      // Ignore empty TimeRanges race.
    }
  };

  const handleEnded = () => {
    const el = audioRef.current;
    const tracks = queueRef.current;
    const { repeat: rep, currentIndex: idx, shuffle: isShuffle } = latestStateRef.current;
    if ((rep === "one" || (rep === "all" && tracks.length === 1)) && el) {
      el.currentTime = 0;
      setCurrentTime(0);
      startPlayback(el, el.currentSrc || el.getAttribute("src") || undefined);
      return;
    }
    if (tracks.length > 1 && (isShuffle || idx + 1 < tracks.length || rep === "all")) {
      const nextIdx = isShuffle
        ? pickNextShuffledIndex(tracks.length, idx)
        : idx + 1 < tracks.length
          ? idx + 1
          : 0;
      selectIndex(nextIdx, 0, true);
      return;
    }
    intendedPlayingRef.current = false;
    setIsPlaying(false);
  };

  // Keep latest handlers in refs so OS Media Session handlers register once per track without thrashing.
  const mediaHandlersRef = useRef({ togglePlay, pause, prev, next, skipBy, seek });
  mediaHandlersRef.current = { togglePlay, pause, prev, next, skipBy, seek };

  useEffect(() => {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) return undefined;
    const ms = navigator.mediaSession;
    if (!currentTrack) {
      ms.metadata = null;
      ms.playbackState = "none";
      return undefined;
    }
    try {
      if (typeof MediaMetadata !== "undefined") {
        ms.metadata = new MediaMetadata({
          title: currentTrack.title,
          artist: currentTrack.subtitle || "VocalStudio",
        });
      }
    } catch {
      // Ignore metadata errors on older browsers.
    }
    const safeSet = (action: MediaSessionAction, handler: MediaSessionActionHandler | null) => {
      try {
        ms.setActionHandler(action, handler);
      } catch {
        // Unsupported action on this platform.
      }
    };
    safeSet("play", () => mediaHandlersRef.current.togglePlay());
    safeSet("pause", () => mediaHandlersRef.current.pause());
    safeSet("previoustrack", () => mediaHandlersRef.current.prev());
    safeSet("nexttrack", () => mediaHandlersRef.current.next());
    safeSet("seekbackward", (d) => mediaHandlersRef.current.skipBy(-(d.seekOffset ?? 10)));
    safeSet("seekforward", (d) => mediaHandlersRef.current.skipBy(d.seekOffset ?? 10));
    safeSet("seekto", (d) => {
      if (typeof d.seekTime === "number") mediaHandlersRef.current.seek(d.seekTime);
    });
    return () => {
      safeSet("play", null);
      safeSet("pause", null);
      safeSet("previoustrack", null);
      safeSet("nexttrack", null);
      safeSet("seekbackward", null);
      safeSet("seekforward", null);
      safeSet("seekto", null);
    };
  }, [currentTrack]);

  useEffect(() => {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) return;
    navigator.mediaSession.playbackState = currentTrack
      ? isPlaying
        ? "playing"
        : "paused"
      : "none";
  }, [currentTrack, isPlaying]);

  useEffect(() => {
    if (typeof navigator === "undefined" || !("mediaSession" in navigator)) return;
    const ms = navigator.mediaSession;
    if (!currentTrack || typeof ms.setPositionState !== "function") return;
    if (
      Number.isFinite(duration) &&
      duration > 0 &&
      Number.isFinite(currentTime) &&
      currentTime >= 0 &&
      currentTime <= duration
    ) {
      try {
        ms.setPositionState({ duration, playbackRate, position: currentTime });
      } catch {
        // Ignore transient position clamp errors.
      }
    }
  }, [currentTime, currentTrack, duration, playbackRate]);

  const value = useMemo<PlayerContextValue>(
    () => ({
      queue,
      currentIndex,
      currentTrack,
      activeVariantId: resolved.variantId,
      activeUrl,
      activeDownloadUrl,
      isPlaying,
      isLoading,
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
      playTrack,
      togglePlay,
      pause,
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
      pruneTracks,
      close,
    }),
    [
      queue,
      currentIndex,
      currentTrack,
      resolved.variantId,
      activeUrl,
      activeDownloadUrl,
      isPlaying,
      isLoading,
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
      playTrack,
      togglePlay,
      pause,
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
      pruneTracks,
      close,
    ]
  );

  return (
    <PlayerContext.Provider value={value}>
      {children}
      <audio
        ref={audioRef}
        preload="metadata"
        onLoadedMetadata={handleLoadedMetadata}
        onCanPlay={() => setIsLoading(false)}
        onWaiting={() => setIsLoading(true)}
        onPlaying={(e) => {
          if (e.currentTarget.paused) return;
          intendedPlayingRef.current = true;
          setIsLoading(false);
          setIsPlaying(true);
        }}
        onPause={(e) => {
          if (!e.currentTarget.paused) return;
          setIsPlaying(false);
          if (!pendingResumeRef.current) {
            playGenRef.current += 1;
            intendedPlayingRef.current = false;
          }
        }}
        onTimeUpdate={(e) => {
          if (pendingResumeRef.current) return;
          setCurrentTime(e.currentTarget.currentTime || 0);
        }}
        onDurationChange={(e) => {
          if (Number.isFinite(e.currentTarget.duration) && e.currentTarget.duration > 0) {
            setDuration(e.currentTarget.duration);
          }
        }}
        onProgress={handleProgress}
        onEnded={handleEnded}
        onError={() => {
          if (!activeUrl) return;
          playGenRef.current += 1;
          intendedPlayingRef.current = false;
          pendingResumeRef.current = null;
          setIsPlaying(false);
          setIsLoading(false);
          setErrorCode("load");
        }}
        className="hidden"
      />
    </PlayerContext.Provider>
  );
}

export function useAudioPlayer(): PlayerContextValue {
  const ctx = useContext(PlayerContext);
  if (!ctx) throw new Error("useAudioPlayer must be used within PlayerProvider");
  return ctx;
}
