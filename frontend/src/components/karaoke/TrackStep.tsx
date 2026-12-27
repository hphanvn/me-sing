import { ArrowRight, Link2, Loader2, Music, UploadCloud } from "lucide-react";
import { useRef, useState } from "react";
import { api } from "../../api/client";
import type { KaraokeTrackInfo, ScaleMode } from "../../types";
import { KEY_OPTIONS, formatTime } from "../../types";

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
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleYoutubeSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = youtubeUrl.trim();
    if (!trimmed) return;
    setBusy(true);
    setError(null);
    try {
      const prepared = await api.prepareKaraokeTrack({ youtubeUrl: trimmed });
      onTrackReady(prepared);
      setYoutubeUrl("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to prepare YouTube track");
    } finally {
      setBusy(false);
    }
  };

  const handleFile = async (file: File) => {
    setBusy(true);
    setError(null);
    try {
      const prepared = await api.prepareKaraokeTrack({ file });
      onTrackReady(prepared);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to analyze backing track");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <section
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const f = e.dataTransfer.files?.[0];
          if (f && !busy) void handleFile(f);
        }}
        className="vs-card p-6 sm:p-8 space-y-5 transition-colors"
        style={{
          borderStyle: "dashed",
          borderColor: dragOver ? "var(--accent)" : "var(--border-strong)",
        }}
      >
        <div className="max-w-xl mx-auto space-y-2 text-center">
          <div
            className="w-11 h-11 rounded-full mx-auto flex items-center justify-center"
            style={{ backgroundColor: "var(--surface-soft)", color: "var(--accent)" }}
          >
            {busy ? <Loader2 className="w-5 h-5 animate-spin" /> : <Music className="w-5 h-5" />}
          </div>
          <h2 className="text-lg font-semibold tracking-tight">{t.karaokeStepTrack}</h2>
          <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
            {t.karaokeSubtitle}
          </p>
        </div>

        <form onSubmit={handleYoutubeSubmit} className="max-w-xl mx-auto flex flex-col sm:flex-row gap-2.5">
          <div className="relative flex-1">
            <Link2
              className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              style={{ color: "var(--ink-muted)" }}
            />
            <input
              type="url"
              value={youtubeUrl}
              onChange={(e) => setYoutubeUrl(e.target.value)}
              placeholder={t.youtubePlaceholder}
              disabled={busy}
              aria-label="YouTube karaoke URL"
              className="vs-input w-full pl-9 pr-3 py-2.5 text-sm"
            />
          </div>
          <button
            type="submit"
            disabled={busy || !youtubeUrl.trim()}
            className="vs-btn-primary px-5 py-2.5 text-sm inline-flex items-center justify-center gap-2 shrink-0"
          >
            {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : null}
            {busy ? t.preparingTrack : t.prepareTrack}
          </button>
        </form>

        <div className="flex flex-col items-center gap-2 pt-1">
          <span className="text-xs" style={{ color: "var(--ink-muted)" }}>
            {t.uploadBeat}
          </span>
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
            className="vs-btn-secondary px-4 py-2 text-xs font-medium inline-flex items-center gap-2"
          >
            <UploadCloud className="w-3.5 h-3.5" />
            {t.chooseFile}
          </button>
        </div>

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
        <section className="vs-card p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-0.5 min-w-0">
              <p className="text-xs font-medium" style={{ color: "var(--ink-muted)" }}>
                {t.detectedAnalysis}
              </p>
              <h3 className="text-base font-semibold tracking-tight truncate">{track.title}</h3>
            </div>
            <button
              type="button"
              onClick={onNext}
              className="vs-btn-primary px-5 py-2 text-sm inline-flex items-center justify-center gap-2 shrink-0"
            >
              {t.karaokeStepRecord}
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>

          <div
            className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-4 border-y"
            style={{ borderColor: "var(--border-hairline)" }}
          >
            <div>
              <span className="block text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.keyLabel} / {t.scaleLabel}
              </span>
              <span className="text-sm font-semibold tabular-nums">
                {track.detected_key} {track.detected_scale}
              </span>
            </div>
            <div>
              <span className="block text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.bpmLabel}
              </span>
              <span className="text-sm font-semibold tabular-nums">{track.bpm.toFixed(1)}</span>
            </div>
            <div>
              <span className="block text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.tuningLabel}
              </span>
              <span className="text-sm font-semibold tabular-nums">
                {track.tuning_offset_cents >= 0 ? "+" : ""}
                {track.tuning_offset_cents.toFixed(1)} ¢
              </span>
            </div>
            <div>
              <span className="block text-xs" style={{ color: "var(--ink-muted)" }}>
                Duration
              </span>
              <span className="text-sm font-semibold tabular-nums">{formatTime(track.duration_sec)}</span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="space-y-1.5 block">
              <span className="text-xs font-medium" style={{ color: "var(--ink-secondary)" }}>
                {t.keyLabel} Override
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
                {t.scaleLabel} Override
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
        </section>
      )}
    </div>
  );
}
