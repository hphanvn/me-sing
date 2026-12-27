import { ArrowRight, ChevronDown, Link2, UploadCloud } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import { useJobs } from "../../jobs";
import type { KaraokeTrackInfo, ScaleMode } from "../../types";
import { KEY_OPTIONS, formatTime } from "../../types";
import { StudioProgressBar } from "../StudioProgress";

interface TrackStepProps {
  track: KaraokeTrackInfo | null;
  keyOverride: string;
  scaleOverride: ScaleMode;
  onTrackReady: (track: KaraokeTrackInfo) => void;
  onOverrideChange: (key: string, scale: ScaleMode) => void;
  onNext: () => void;
  t: Record<string, string>;
}

export function TrackStep({
  track,
  keyOverride,
  scaleOverride,
  onTrackReady,
  onOverrideChange,
  onNext,
  t,
}: TrackStepProps) {
  const { beginClientUpload } = useJobs();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [showOverride, setShowOverride] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      uploadAbortRef.current?.abort();
    };
  }, []);

  const handleYoutubeSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = youtubeUrl.trim();
    if (!trimmed) return;
    setBusy(true);
    setError(null);
    const controller = new AbortController();
    uploadAbortRef.current = controller;
    const endUpload = beginClientUpload(trimmed, "/karaoke", controller);
    try {
      const prepared = await api.prepareKaraokeTrack({
        youtubeUrl: trimmed,
        signal: controller.signal,
      });
      onTrackReady(prepared);
      setYoutubeUrl("");
    } catch (err) {
      if (!(err instanceof Error && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : "Failed to prepare YouTube track.");
      }
    } finally {
      endUpload();
      if (uploadAbortRef.current === controller) uploadAbortRef.current = null;
      setBusy(false);
    }
  };

  const handleFile = async (file: File) => {
    setBusy(true);
    setError(null);
    const controller = new AbortController();
    uploadAbortRef.current = controller;
    const endUpload = beginClientUpload(file.name, "/karaoke", controller);
    try {
      const prepared = await api.prepareKaraokeTrack({ file, signal: controller.signal });
      onTrackReady(prepared);
    } catch (err) {
      if (!(err instanceof Error && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : "Failed to analyze backing track.");
      }
    } finally {
      endUpload();
      if (uploadAbortRef.current === controller) uploadAbortRef.current = null;
      setBusy(false);
    }
  };

  const isOverridden =
    track !== null &&
    (keyOverride !== track.detected_key || scaleOverride !== track.detected_scale);

  return (
    <div className="space-y-5">
      <section
        onDragOver={(e) => {
          e.preventDefault();
          if (!busy) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f && !busy) void handleFile(f);
        }}
        className="vs-card p-6 sm:p-10 space-y-6 transition-colors"
        style={{
          borderStyle: "dashed",
          borderColor: dragOver ? "var(--accent)" : "var(--border-strong)",
          backgroundColor: dragOver ? "var(--accent-soft)" : "var(--card)",
        }}
      >
        <div className="max-w-xl mx-auto space-y-1.5 text-center">
          <h2 className="text-lg sm:text-xl font-semibold">{t.karaokeStepTrack}</h2>
          <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
            {t.uploadBeat}
          </p>
        </div>

        <form onSubmit={handleYoutubeSubmit} className="max-w-xl mx-auto flex flex-col sm:flex-row gap-2.5">
          <div className="relative flex-1">
            <Link2
              className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
              style={{ color: "var(--ink-muted)" }}
            />
            <input
              type="url"
              value={youtubeUrl}
              onChange={(e) => setYoutubeUrl(e.target.value)}
              placeholder={t.youtubePlaceholder}
              disabled={busy}
              aria-label="YouTube karaoke URL"
              className="vs-input w-full pl-10 pr-3.5 py-2.5 text-sm"
            />
          </div>
          <button
            type="submit"
            disabled={busy || !youtubeUrl.trim()}
            className="vs-btn-primary px-5 py-2.5 text-sm inline-flex items-center justify-center gap-2 shrink-0 cursor-pointer"
          >
            {busy ? t.preparingTrack : t.prepareTrack}
          </button>
        </form>

        <div className="flex items-center justify-center">
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp3,.wav,.m4a,.flac,.ogg,audio/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFile(f);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            disabled={busy}
            onClick={() => fileInputRef.current?.click()}
            className="vs-btn-secondary px-4 py-2 text-xs font-medium inline-flex items-center gap-2 cursor-pointer"
          >
            <UploadCloud className="w-3.5 h-3.5" />
            {t.chooseFile}
          </button>
        </div>

        {busy && (
          <div className="max-w-xl mx-auto text-left">
            <StudioProgressBar
              compact
              indeterminate
              stageTitle={t.preparingTrack}
              subtitle={t.preparingTrackHint}
              resetKey="track-prepare"
              onCancel={() => uploadAbortRef.current?.abort()}
              t={t}
            />
          </div>
        )}

        {error && (
          <p
            role="alert"
            className="max-w-xl mx-auto text-xs text-center font-medium"
            style={{ color: "var(--danger)" }}
          >
            {error}
          </p>
        )}
      </section>

      {track && (
        <section className="vs-card p-6 sm:p-7 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="space-y-0.5 min-w-0">
              <p className="text-xs font-medium" style={{ color: "var(--ink-muted)" }}>
                {t.readyToSingLabel}
              </p>
              <h3 className="text-lg font-semibold truncate">{track.title}</h3>
            </div>
            <button
              type="button"
              onClick={onNext}
              className="vs-btn-primary px-6 py-2.5 text-sm inline-flex items-center justify-center gap-2 shrink-0 cursor-pointer"
            >
              {t.recordBtn}
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          <dl
            className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-4 border-y"
            style={{ borderColor: "var(--border-hairline)" }}
          >
            <div>
              <dt className="text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.keyLabel} &amp; {t.scaleLabel}
              </dt>
              <dd className="text-sm font-mono font-semibold tabular-nums mt-0.5">
                {keyOverride} {scaleOverride}
              </dd>
            </div>
            <div>
              <dt className="text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.bpmLabel}
              </dt>
              <dd className="text-sm font-mono font-semibold tabular-nums mt-0.5">
                {track.bpm.toFixed(1)}
              </dd>
            </div>
            <div>
              <dt className="text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.tuningLabel}
              </dt>
              <dd className="text-sm font-mono font-semibold tabular-nums mt-0.5">
                {track.tuning_offset_cents >= 0 ? "+" : ""}
                {track.tuning_offset_cents.toFixed(1)}¢
              </dd>
            </div>
            <div>
              <dt className="text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.durationLabel}
              </dt>
              <dd className="text-sm font-mono font-semibold tabular-nums mt-0.5">
                {formatTime(track.duration_sec)}
              </dd>
            </div>
          </dl>

          <div>
            <button
              type="button"
              aria-expanded={showOverride}
              aria-controls="track-key-override-panel"
              onClick={() => setShowOverride((cur) => !cur)}
              className="vs-press inline-flex items-center gap-2 text-xs font-medium cursor-pointer"
              style={{ color: "var(--ink-secondary)" }}
            >
              <ChevronDown
                className="w-4 h-4 transition-transform duration-200"
                style={{ transform: showOverride ? "rotate(180deg)" : "rotate(0deg)" }}
              />
              <span>{t.overrideKeyScaleToggle}</span>
              {!showOverride && isOverridden && (
                <span
                  className="text-[11px] font-mono tabular-nums px-1.5 py-0.5 rounded"
                  style={{ backgroundColor: "var(--accent-soft)", color: "var(--accent)" }}
                >
                  {keyOverride} {scaleOverride}
                </span>
              )}
            </button>

            {showOverride && (
              <div id="track-key-override-panel" className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-4">
                <label className="space-y-1.5 block">
                  <span className="text-xs font-medium" style={{ color: "var(--ink-secondary)" }}>
                    {t.keyLabel}
                  </span>
                  <select
                    value={keyOverride}
                    onChange={(e) => onOverrideChange(e.target.value, scaleOverride)}
                    className="vs-input w-full px-3 py-2 text-sm"
                  >
                    {KEY_OPTIONS.map((k) => (
                      <option key={k} value={k}>
                        {k}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="space-y-1.5 block">
                  <span className="text-xs font-medium" style={{ color: "var(--ink-secondary)" }}>
                    {t.scaleLabel}
                  </span>
                  <select
                    value={scaleOverride}
                    onChange={(e) => onOverrideChange(keyOverride, e.target.value as ScaleMode)}
                    className="vs-input w-full px-3 py-2 text-sm"
                  >
                    <option value="major">Major</option>
                    <option value="minor">Minor</option>
                  </select>
                </label>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
