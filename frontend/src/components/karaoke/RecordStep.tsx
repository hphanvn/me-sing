import { AlertTriangle, ArrowRight, Headphones, Mic, RotateCcw, Square, UploadCloud } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { notifyAudioPlay } from "../../audio";
import type { UseWavRecorderState } from "../../hooks/useWavRecorder";
import type { KaraokeTrackInfo } from "../../types";
import { formatTimePrecise } from "../../types";
import { StudioAudioPlayer } from "../StudioAudioPlayer";

interface RecordStepProps {
  track: KaraokeTrackInfo;
  recorder: UseWavRecorderState;
  isActive?: boolean;
  onNext: () => void;
  t: Record<string, string>;
}

let ytApiPromise: Promise<void> | null = null;

function loadYouTubeIframeApi(): Promise<void> {
  if (typeof window === "undefined") return Promise.resolve();
  if (window.YT?.Player) return Promise.resolve();
  if (ytApiPromise) return ytApiPromise;

  ytApiPromise = new Promise<void>((resolve, reject) => {
    const prevReady = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => {
      prevReady?.();
      resolve();
    };
    const existing = document.querySelector('script[src="https://www.youtube.com/iframe_api"]');
    if (!existing) {
      const script = document.createElement("script");
      script.src = "https://www.youtube.com/iframe_api";
      script.async = true;
      script.onerror = () => {
        ytApiPromise = null;
        script.remove();
        reject(new Error("YouTube IFrame API failed to load."));
      };
      document.head.appendChild(script);
    }
  });
  return ytApiPromise;
}

export function RecordStep({ track, recorder, isActive = true, onNext, t }: RecordStepProps) {
  const ytContainerRef = useRef<HTMLDivElement | null>(null);
  const ytPlayerRef = useRef<YT.Player | null>(null);
  const ytReadyRef = useRef(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const latestPeakRef = useRef(-60);
  const [ytFailed, setYtFailed] = useState(false);
  const [peakHoldDbfs, setPeakHoldDbfs] = useState(-60);

  latestPeakRef.current = recorder.peakDbfs;

  useEffect(() => {
    if (!recorder.isRecording) {
      setPeakHoldDbfs(-60);
      return undefined;
    }
    const interval = window.setInterval(() => {
      setPeakHoldDbfs((prev) => {
        const cur = latestPeakRef.current;
        return cur >= prev ? cur : Math.max(cur, prev - 3.0);
      });
    }, 220);
    return () => window.clearInterval(interval);
  }, [recorder.isRecording]);

  useEffect(() => {
    if (recorder.isRecording && recorder.peakDbfs > peakHoldDbfs) {
      setPeakHoldDbfs(recorder.peakDbfs);
    }
  }, [peakHoldDbfs, recorder.isRecording, recorder.peakDbfs]);

  const takeAudioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    if (!isActive) {
      if (ytReadyRef.current) ytPlayerRef.current?.pauseVideo();
      audioRef.current?.pause();
      takeAudioRef.current?.pause();
    }
  }, [isActive]);

  useEffect(() => {
    setYtFailed(false);
    ytReadyRef.current = false;
    if (!track.youtube_id) return undefined;
    let cancelled = false;
    loadYouTubeIframeApi()
      .then(() => {
        if (cancelled || !ytContainerRef.current || !window.YT?.Player) return;
        ytPlayerRef.current = new window.YT.Player(ytContainerRef.current, {
          videoId: track.youtube_id ?? undefined,
          width: "100%",
          height: "100%",
          playerVars: {
            controls: 1,
            rel: 0,
            modestbranding: 1,
            playsinline: 1,
          },
          events: {
            onReady: () => {
              ytReadyRef.current = true;
            },
            onError: () => {
              setYtFailed(true);
            },
          },
        });
      })
      .catch(() => {
        if (!cancelled) setYtFailed(true);
      });
    return () => {
      cancelled = true;
      ytReadyRef.current = false;
      ytPlayerRef.current?.destroy();
      ytPlayerRef.current = null;
    };
  }, [track.youtube_id]);

  const handleToggleRecord = async () => {
    if (recorder.isRecording) {
      if (ytReadyRef.current) ytPlayerRef.current?.pauseVideo();
      audioRef.current?.pause();
      await recorder.stop();
      return;
    }

    notifyAudioPlay("karaoke-record-step");
    const ok = await recorder.start();
    if (!ok) return;
    if (track.youtube_id && !ytFailed && ytReadyRef.current && ytPlayerRef.current) {
      ytPlayerRef.current.seekTo(0, true);
      ytPlayerRef.current.playVideo();
    } else if (audioRef.current) {
      audioRef.current.currentTime = 0;
      void audioRef.current.play();
    }
  };

  const handleRetake = () => {
    recorder.reset();
    if (ytReadyRef.current) {
      ytPlayerRef.current?.pauseVideo();
      ytPlayerRef.current?.seekTo(0, true);
    }
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  };

  const meterPct = Math.max(0, Math.min(100, ((recorder.peakDbfs + 60) / 60) * 100));
  const rmsPct = Math.max(0, Math.min(100, ((recorder.rmsDbfs + 60) / 60) * 100));
  const holdPct = Math.max(0, Math.min(100, ((peakHoldDbfs + 60) / 60) * 100));

  return (
    <div className="space-y-4">
      <div className="flex items-start gap-2.5 px-1 text-xs sm:text-sm" style={{ color: "var(--ink-secondary)" }}>
        <Headphones className="w-4 h-4 mt-0.5 shrink-0" style={{ color: "var(--warning)" }} />
        <p>{t.headphoneBanner}</p>
      </div>

      <section className="vs-card p-5 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0 space-y-0.5">
            <h2 className="text-base sm:text-lg font-semibold truncate">{track.title}</h2>
            <p className="text-xs font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
              48 kHz mono PCM · Raw mic capture
            </p>
          </div>
          {recorder.recording && !recorder.isRecording && (
            <button
              type="button"
              onClick={onNext}
              className="vs-btn-primary px-5 py-2 text-xs sm:text-sm inline-flex items-center gap-1.5 shrink-0 cursor-pointer"
            >
              {t.continueToSync}
              <ArrowRight className="w-4 h-4" />
            </button>
          )}
        </div>

        {track.youtube_id && !ytFailed ? (
          <div
            className="w-full aspect-video rounded-xl overflow-hidden"
            style={{ backgroundColor: "var(--media-stage)" }}
          >
            <div ref={ytContainerRef} className="w-full h-full" />
          </div>
        ) : (
          <div className="vs-well p-4 space-y-2">
            {track.youtube_id && ytFailed && (
              <p className="text-xs" style={{ color: "var(--ink-secondary)" }}>
                YouTube video player unavailable — playing cached backing audio instead.
              </p>
            )}
            <StudioAudioPlayer
              variant="compact"
              mediaRef={audioRef}
              src={track.beat_preview_url}
              title={track.title}
              ariaLabel={`${track.title} — ${t.playerBackingTrack}`}
              t={t}
            />
          </div>
        )}

        {/* Precision studio input meter with RMS glow, peak hold, and -1 dBFS ceiling */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium" style={{ color: "var(--ink-secondary)" }}>
              Input Level ({recorder.actualSampleRate ? `${(recorder.actualSampleRate / 1000).toFixed(1)} kHz` : "48.0 kHz"})
            </span>
            <span
              className="font-mono font-semibold tabular-nums"
              style={{ color: recorder.isClipping ? "var(--danger)" : "var(--ink-primary)" }}
            >
              {recorder.peakDbfs.toFixed(1)} dBFS
            </span>
          </div>
          <div
            role="meter"
            aria-label="Microphone input level in dBFS"
            aria-valuemin={-60}
            aria-valuemax={0}
            aria-valuenow={Math.round(recorder.peakDbfs)}
            className="relative h-2.5 rounded-full overflow-hidden"
            style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
          >
            <div
              className="absolute inset-y-0 left-0 rounded-full transition-all duration-75"
              style={{
                width: `${rmsPct}%`,
                backgroundColor: "var(--success)",
                opacity: 0.4,
              }}
            />
            <div
              className="absolute inset-y-0 left-0 rounded-full transition-all duration-75"
              style={{
                width: `${meterPct}%`,
                backgroundColor: recorder.isClipping
                  ? "var(--danger)"
                  : recorder.peakDbfs > -6
                    ? "var(--warning)"
                    : "var(--success)",
              }}
            />
            {holdPct > 2 && (
              <div
                aria-hidden="true"
                className="absolute inset-y-0 w-0.5 transition-all duration-100"
                style={{
                  left: `${holdPct}%`,
                  backgroundColor: peakHoldDbfs > -1 ? "var(--danger)" : "var(--ink-primary)",
                  opacity: 0.85,
                }}
              />
            )}
            <div
              aria-hidden="true"
              className="absolute inset-y-0 w-0.5"
              style={{ left: "98.3%", backgroundColor: "var(--danger)" }}
            />
          </div>
          {recorder.isClipping && (
            <p className="text-xs font-medium inline-flex items-center gap-1.5" style={{ color: "var(--danger)" }}>
              <AlertTriangle className="w-3.5 h-3.5" />
              Peaking above -1 dBFS — step slightly back from the microphone or lower input gain.
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => void handleToggleRecord()}
              className="vs-btn-primary px-5 py-2.5 text-sm inline-flex items-center gap-2 cursor-pointer"
              style={
                recorder.isRecording
                  ? { backgroundColor: "var(--danger)", color: "var(--danger-ink)" }
                  : undefined
              }
            >
              {recorder.isRecording ? <Square className="w-4 h-4 fill-current" /> : <Mic className="w-4 h-4" />}
              {recorder.isRecording ? t.stopBtn : t.recordBtn}
            </button>

            <span className="text-sm font-mono font-semibold tabular-nums" style={{ color: "var(--ink-secondary)" }}>
              {formatTimePrecise(recorder.durationSec)}
            </span>

            {recorder.recording && !recorder.isRecording && (
              <button
                type="button"
                onClick={handleRetake}
                className="vs-btn-secondary px-3.5 py-2 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                {t.retakeBtn}
              </button>
            )}
          </div>

          <div>
            <input
              ref={uploadInputRef}
              type="file"
              accept=".wav,.flac,.ogg,.mp3,.m4a,audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void recorder.loadUploadedFile(f);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              disabled={recorder.isRecording}
              onClick={() => uploadInputRef.current?.click()}
              className="vs-btn-secondary px-3.5 py-2 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
            >
              <UploadCloud className="w-3.5 h-3.5" />
              {t.uploadRawTake}
            </button>
          </div>
        </div>

        {recorder.recording && !recorder.isRecording && (
          <div className="pt-4 space-y-2 border-t" style={{ borderColor: "var(--border-hairline)" }}>
            <span className="block text-xs font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
              Captured Take · {formatTimePrecise(recorder.recording.durationSec)} · 48 kHz WAV
            </span>
            <StudioAudioPlayer
              variant="compact"
              mediaRef={takeAudioRef}
              src={recorder.recording.objectUrl}
              title={t.capturedTakeLabel}
              showSpeed
              ariaLabel={t.capturedTakePreviewLabel}
              t={t}
            />
          </div>
        )}

        {recorder.error && (
          <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
            {recorder.error}
          </p>
        )}
      </section>
    </div>
  );
}
