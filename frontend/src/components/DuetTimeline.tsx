import {
  Merge,
  Pause,
  Play,
  Scissors,
  Users,
  Wand2,
  ZoomIn,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import TimelinePlugin from "wavesurfer.js/dist/plugins/timeline.esm.js";
import { notifyAudioPlay, subscribeAudioPlay } from "../audio";
import type { Segment, VoiceProfile } from "../types";
import { formatTime, formatTimePrecise, suggestPitchShift } from "../types";
import { SegmentInspector } from "./SegmentInspector";

interface DuetTimelineProps {
  audioUrl: string;
  segments: Segment[];
  voices: VoiceProfile[];
  busy: boolean;
  onPatchSegment: (
    segmentId: string,
    patch: Parameters<typeof SegmentInspector>[0]["onChange"] extends (p: infer P) => void
      ? P & { start_sec?: number; end_sec?: number }
      : never
  ) => Promise<void>;
  onBulkReplace: (segments: Segment[]) => Promise<void>;
  onSplitAtPlayhead: (playheadSec: number) => Promise<void>;
  onMergeSegments: (segmentIds: string[]) => Promise<void>;
  onRenderDuet: () => void;
  mockAi?: boolean;
  t: Record<string, string>;
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return `rgba(227, 139, 91, ${alpha})`;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function DuetTimeline({
  audioUrl,
  segments,
  voices,
  busy,
  onPatchSegment,
  onBulkReplace,
  onSplitAtPlayhead,
  onMergeSegments,
  onRenderDuet,
  mockAi = false,
  t,
}: DuetTimelineProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const timelineRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionsRef = useRef<RegionsPlugin | null>(null);

  const convertibleVoices = voices.filter((v) => v.has_pth || mockAi);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [zoom, setZoom] = useState(25);
  const [selectedId, setSelectedId] = useState<string | null>(segments[0]?.id ?? null);
  const [mergeIds, setMergeIds] = useState<string[]>([]);
  const [fillVoiceId, setFillVoiceId] = useState<string>(convertibleVoices[0]?.id ?? "");
  const [altVoiceA, setAltVoiceA] = useState<string>(convertibleVoices[0]?.id ?? "");
  const [altVoiceB, setAltVoiceB] = useState<string>(
    convertibleVoices[1]?.id ?? convertibleVoices[0]?.id ?? ""
  );

  // Keep voice picker defaults synced when voices or mockAi load
  useEffect(() => {
    const usable = voices.filter((v) => v.has_pth || mockAi);
    if (usable.length === 0) {
      if (fillVoiceId) setFillVoiceId("");
      if (altVoiceA) setAltVoiceA("");
      if (altVoiceB) setAltVoiceB("");
      return;
    }
    if (!usable.some((v) => v.id === fillVoiceId)) setFillVoiceId(usable[0].id);
    if (!usable.some((v) => v.id === altVoiceA)) setAltVoiceA(usable[0].id);
    if (!usable.some((v) => v.id === altVoiceB)) setAltVoiceB((usable[1] ?? usable[0]).id);
  }, [voices, mockAi, fillVoiceId, altVoiceA, altVoiceB]);

  // Keep selectedId valid
  useEffect(() => {
    if (segments.length > 0 && !segments.some((s) => s.id === selectedId)) {
      setSelectedId(segments[0].id);
    }
  }, [segments, selectedId]);

  // Initialize WaveSurfer v7 with Regions & Timeline plugins
  useEffect(() => {
    if (!containerRef.current || !timelineRef.current) return;
    const regions = RegionsPlugin.create();
    const timeline = TimelinePlugin.create({
      container: timelineRef.current,
      height: 20,
    });

    const readPalette = () => {
      const styles = getComputedStyle(document.documentElement);
      const waveColor = styles.getPropertyValue("--waveform-base").trim() || "#444854";
      const progressColor = styles.getPropertyValue("--waveform-progress").trim() || "#e38b5b";
      return { waveColor, progressColor, cursorColor: progressColor };
    };

    const ws = WaveSurfer.create({
      container: containerRef.current,
      url: audioUrl,
      height: 112,
      ...readPalette(),
      cursorWidth: 2,
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      minPxPerSec: zoom,
      plugins: [regions, timeline],
    });

    ws.on("play", () => {
      if (!ws.isPlaying()) return;
      setIsPlaying(true);
      notifyAudioPlay("duet-timeline");
    });
    ws.on("pause", () => setIsPlaying(false));
    ws.on("finish", () => setIsPlaying(false));
    ws.on("timeupdate", (time) => setCurrentTime(time));
    ws.on("ready", (dur) => setDuration(dur));

    const unsubAudioBus = subscribeAudioPlay("duet-timeline", () => {
      ws.pause();
    });

    const themeObserver = new MutationObserver(() => {
      ws.setOptions(readPalette());
    });
    themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });

    regions.on("region-clicked", (region, e) => {
      e.stopPropagation();
      setSelectedId(region.id);
      ws.setTime(region.start);
    });

    regions.on("region-updated", (region) => {
      void onPatchSegment(region.id, {
        start_sec: Number(region.start.toFixed(3)),
        end_sec: Number(region.end.toFixed(3)),
      });
    });

    wsRef.current = ws;
    regionsRef.current = regions;

    return () => {
      themeObserver.disconnect();
      unsubAudioBus();
      ws.destroy();
      wsRef.current = null;
      regionsRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioUrl]);

  useEffect(() => {
    if (wsRef.current && duration > 0) {
      wsRef.current.zoom(zoom);
    }
  }, [zoom, duration]);

  // Sync segments to WaveSurfer Regions
  useEffect(() => {
    const regions = regionsRef.current;
    if (!regions) return;
    regions.clearRegions();

    const voiceMap = new Map(voices.map((v) => [v.id, v]));
    for (const seg of segments) {
      const isSelected = seg.id === selectedId;
      let color = "rgba(148, 163, 184, 0.22)";
      let label = `#${seg.idx + 1} Original`;
      if (seg.mode === "mute") {
        color = "rgba(100, 100, 100, 0.14)";
        label = `#${seg.idx + 1} Mute`;
      } else if (seg.mode === "single" && seg.voices[0]) {
        const v = voiceMap.get(seg.voices[0].voice_id);
        color = hexToRgba(v?.color ?? "#e38b5b", isSelected ? 0.42 : 0.24);
        label = `#${seg.idx + 1} ${v?.name ?? "Voice"}`;
      } else if (seg.mode === "duet") {
        color = isSelected ? "rgba(227, 139, 91, 0.46)" : "rgba(93, 168, 155, 0.30)";
        const names = seg.voices
          .map((x) => voiceMap.get(x.voice_id)?.name ?? "Voice")
          .join(" + ");
        label = `#${seg.idx + 1} Duet: ${names}`;
      }

      regions.addRegion({
        id: seg.id,
        start: seg.start_sec,
        end: seg.end_sec,
        color,
        content: label,
        drag: false,
        resize: true,
      });
    }
  }, [segments, voices, selectedId]);

  const handleFillAll = async () => {
    const voice = voices.find((v) => v.id === fillVoiceId);
    if (!voice) return;
    const next = segments.map((s) => ({
      ...s,
      mode: "single" as const,
      voices: [
        {
          voice_id: voice.id,
          pitch_shift: suggestPitchShift(s.median_f0_hz, voice.baseline_f0_hz),
          index_rate: voice.default_index_rate,
          protect: voice.default_protect,
          gain_db: 0,
        },
      ],
    }));
    await onBulkReplace(next);
  };

  const handleAlternateAB = async () => {
    const va = voices.find((v) => v.id === altVoiceA);
    const vb = voices.find((v) => v.id === altVoiceB) ?? va;
    if (!va || !vb) return;
    const next = segments.map((s, idx) => {
      const pick = idx % 2 === 0 ? va : vb;
      return {
        ...s,
        mode: "single" as const,
        voices: [
          {
            voice_id: pick.id,
            pitch_shift: suggestPitchShift(s.median_f0_hz, pick.baseline_f0_hz),
            index_rate: pick.default_index_rate,
            protect: pick.default_protect,
            gain_db: 0,
          },
        ],
      };
    });
    await onBulkReplace(next);
  };

  const toggleMergeSelection = (id: string) => {
    setMergeIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleMerge = async () => {
    if (mergeIds.length < 2) return;
    await onMergeSegments(mergeIds);
    setMergeIds([]);
  };

  const selectedSegment = segments.find((s) => s.id === selectedId) ?? null;
  const voiceMap = new Map(voices.map((v) => [v.id, v]));

  return (
    <div className="space-y-4">
      {/* Quick Duet Helpers Toolbar */}
      <section className="vs-card p-4 space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          {/* Fill All */}
          <div className="flex items-center gap-1.5">
            <select
              aria-label="Fill all voice"
              value={fillVoiceId}
              disabled={convertibleVoices.length === 0}
              onChange={(e) => setFillVoiceId(e.target.value)}
              className="vs-input px-2.5 py-1.5 text-xs disabled:opacity-50"
            >
              {voices.map((v) => {
                const convertible = v.has_pth || mockAi;
                return (
                  <option key={v.id} value={v.id} disabled={!convertible}>
                    {v.name}
                    {!convertible ? ` · ${t.noPthLabel}` : ""}
                  </option>
                );
              })}
            </select>
            <button
              type="button"
              onClick={handleFillAll}
              disabled={busy || !fillVoiceId}
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium"
            >
              {t.fillAll}
            </button>
          </div>

          {/* Alternate A / B */}
          {convertibleVoices.length >= 2 && (
            <div className="flex items-center gap-1.5">
              <select
                aria-label="Alternate voice A"
                value={altVoiceA}
                onChange={(e) => setAltVoiceA(e.target.value)}
                className="vs-input px-2 py-1.5 text-xs"
              >
                {voices.map((v) => {
                  const convertible = v.has_pth || mockAi;
                  return (
                    <option key={v.id} value={v.id} disabled={!convertible}>
                      {v.name}
                      {!convertible ? ` · ${t.noPthLabel}` : ""}
                    </option>
                  );
                })}
              </select>
              <span className="text-xs" style={{ color: "var(--ink-muted)" }}>/</span>
              <select
                aria-label="Alternate voice B"
                value={altVoiceB}
                onChange={(e) => setAltVoiceB(e.target.value)}
                className="vs-input px-2 py-1.5 text-xs"
              >
                {voices.map((v) => {
                  const convertible = v.has_pth || mockAi;
                  return (
                    <option key={v.id} value={v.id} disabled={!convertible}>
                      {v.name}
                      {!convertible ? ` · ${t.noPthLabel}` : ""}
                    </option>
                  );
                })}
              </select>
              <button
                type="button"
                onClick={handleAlternateAB}
                disabled={busy || !altVoiceA}
                className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1 whitespace-nowrap"
              >
                <Users className="w-3.5 h-3.5 shrink-0" />
                {t.alternateAB}
              </button>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-1.5 sm:ml-auto">
            <button
              type="button"
              onClick={() => onSplitAtPlayhead(currentTime)}
              disabled={busy || currentTime <= 0}
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Scissors className="w-3.5 h-3.5 shrink-0" />
              {t.splitPlayhead}
            </button>
            <button
              type="button"
              onClick={handleMerge}
              disabled={busy || mergeIds.length < 2}
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Merge className="w-3.5 h-3.5 shrink-0" />
              {t.mergeSelected} ({mergeIds.length})
            </button>
          </div>
        </div>

        {/* Waveform Stage */}
        <div className="vs-well p-3 space-y-2">
          <div ref={containerRef} className="w-full overflow-x-auto" />
          <div ref={timelineRef} className="w-full text-[10px]" style={{ color: "var(--ink-muted)" }} />
        </div>

        {/* Transport & Zoom */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => wsRef.current?.playPause()}
              className="vs-btn-primary w-10 h-10 flex items-center justify-center"
              aria-label={isPlaying ? "Pause" : "Play"}
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4 ml-0.5" />}
            </button>
            <span className="text-xs font-medium tabular-nums">
              {formatTimePrecise(currentTime)} / {formatTime(duration)}
            </span>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <ZoomIn className="w-3.5 h-3.5" style={{ color: "var(--ink-muted)" }} />
            <input
              aria-label="Waveform zoom"
              type="range"
              min={10}
              max={120}
              step={5}
              value={zoom}
              onChange={(e) => setZoom(Number(e.target.value))}
              className="w-28"
            />
          </div>
        </div>

        {/* Mobile-friendly Phrase Strip for quick tap + merge checkbox */}
        <div className="flex gap-2 overflow-x-auto pb-1">
          {segments.map((seg) => {
            const active = seg.id === selectedId;
            const checked = mergeIds.includes(seg.id);
            const firstVoice = seg.voices[0] ? voiceMap.get(seg.voices[0].voice_id) : null;
            return (
              <div
                key={seg.id}
                className="shrink-0 flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs"
                style={{
                  backgroundColor: active
                    ? "color-mix(in srgb, var(--accent) 16%, var(--surface-soft))"
                    : "var(--surface-soft)",
                  border: `1px solid ${active ? "var(--accent)" : "var(--border-hairline)"}`,
                }}
              >
                <input
                  type="checkbox"
                  aria-label={`Select phrase ${seg.idx + 1} for merge`}
                  checked={checked}
                  onChange={() => toggleMergeSelection(seg.id)}
                />
                <button
                  type="button"
                  onClick={() => {
                    setSelectedId(seg.id);
                    wsRef.current?.setTime(seg.start_sec);
                  }}
                  className="flex items-center gap-1.5 text-left"
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{
                      backgroundColor:
                        seg.mode === "mute"
                          ? "var(--ink-muted)"
                          : seg.mode === "duet"
                            ? "var(--accent)"
                            : firstVoice?.color ?? "var(--ink-secondary)",
                    }}
                  />
                  <span className="font-medium tabular-nums">#{seg.idx + 1}</span>
                  <span style={{ color: "var(--ink-muted)" }}>
                    {seg.mode === "duet"
                      ? `Duet (${seg.voices.length})`
                      : seg.mode === "single" && firstVoice
                        ? firstVoice.name
                        : seg.mode}
                  </span>
                </button>
              </div>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onRenderDuet}
          disabled={busy || segments.length === 0}
          className="w-full vs-btn-primary py-3 px-6 text-sm flex items-center justify-center gap-2"
        >
          <Wand2 className="w-4 h-4" />
          {t.renderDuet}
        </button>
      </section>

      {selectedSegment && (
        <SegmentInspector
          segment={selectedSegment}
          voices={voices}
          mockAi={mockAi}
          onChange={(patch) => void onPatchSegment(selectedSegment.id, patch)}
          t={t}
        />
      )}
    </div>
  );
}
