import { Plus, Sparkles, Trash2 } from "lucide-react";
import type { Segment, SegmentMode, SegmentVoiceAssignment, VoiceProfile } from "../types";
import { formatTimePrecise, suggestPitchShift } from "../types";

interface SegmentInspectorProps {
  segment: Segment;
  voices: VoiceProfile[];
  onChange: (patch: {
    mode?: SegmentMode;
    voices?: SegmentVoiceAssignment[];
    stereo_spread?: number;
  }) => void;
  mockAi?: boolean;
  t: Record<string, string>;
}

const MODE_OPTIONS: { value: SegmentMode; key: string }[] = [
  { value: "single", key: "singleVoice" },
  { value: "duet", key: "duetBlend" },
  { value: "original", key: "original" },
  { value: "mute", key: "mute" },
];

export function SegmentInspector({
  segment,
  voices,
  onChange,
  mockAi = false,
  t,
}: SegmentInspectorProps) {
  const convertibleVoices = voices.filter((v) => v.has_pth || mockAi);

  const handleModeChange = (mode: SegmentMode) => {
    if (mode === "original" || mode === "mute") {
      onChange({ mode, voices: [] });
      return;
    }
    if (mode === "single") {
      const fallback = convertibleVoices[0];
      const first = segment.voices[0] ?? (fallback
        ? {
            voice_id: fallback.id,
            pitch_shift: suggestPitchShift(segment.median_f0_hz, fallback.baseline_f0_hz),
            index_rate: fallback.default_index_rate,
            protect: fallback.default_protect,
            gain_db: 0,
          }
        : null);
      onChange({ mode, voices: first ? [first] : [] });
      return;
    }
    // Duet mode: ensure at least 2 convertible voices if available
    const existing = [...segment.voices];
    for (const v of convertibleVoices) {
      if (existing.length >= 2) break;
      if (!existing.some((x) => x.voice_id === v.id)) {
        existing.push({
          voice_id: v.id,
          pitch_shift: suggestPitchShift(segment.median_f0_hz, v.baseline_f0_hz),
          index_rate: v.default_index_rate,
          protect: v.default_protect,
          gain_db: 0,
        });
      }
    }
    onChange({ mode: "duet", voices: existing });
  };

  const updateVoiceAt = (index: number, patch: Partial<SegmentVoiceAssignment>) => {
    const next = segment.voices.map((v, i) => (i === index ? { ...v, ...patch } : v));
    onChange({ voices: next });
  };

  const addDuetVoice = () => {
    const unused =
      convertibleVoices.find((v) => !segment.voices.some((s) => s.voice_id === v.id)) ??
      convertibleVoices[0];
    if (!unused) return;
    const next: SegmentVoiceAssignment = {
      voice_id: unused.id,
      pitch_shift: suggestPitchShift(segment.median_f0_hz, unused.baseline_f0_hz),
      index_rate: unused.default_index_rate,
      protect: unused.default_protect,
      gain_db: 0,
    };
    onChange({ mode: "duet", voices: [...segment.voices, next] });
  };

  const removeDuetVoice = (index: number) => {
    const next = segment.voices.filter((_, i) => i !== index);
    onChange({
      mode: next.length >= 2 ? "duet" : next.length === 1 ? "single" : "original",
      voices: next,
    });
  };

  return (
    <section className="vs-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold tracking-tight">
            {t.phrase} #{segment.idx + 1}
          </h3>
          <p className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
            {formatTimePrecise(segment.start_sec)} – {formatTimePrecise(segment.end_sec)}
            {segment.median_f0_hz ? ` · F0 ~${Math.round(segment.median_f0_hz)} Hz` : ""}
          </p>
        </div>

        {/* Mode selector */}
        <div
          className="inline-flex flex-wrap gap-1 p-1 rounded-full"
          style={{ backgroundColor: "var(--surface-soft)" }}
        >
          {MODE_OPTIONS.map((opt) => {
            const active = segment.mode === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() => handleModeChange(opt.value)}
                className="px-3 py-1 text-xs font-medium rounded-full transition-colors"
                style={{
                  backgroundColor: active ? "var(--card)" : "transparent",
                  color: active ? "var(--ink-primary)" : "var(--ink-muted)",
                }}
              >
                {t[opt.key]}
              </button>
            );
          })}
        </div>
      </div>

      {(segment.mode === "single" || segment.mode === "duet") && (
        <div className="space-y-3">
          {voices.length === 0 ? (
            <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
              {t.noVoices}
            </p>
          ) : (
            <>
              {convertibleVoices.length === 0 && (
                <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
                  {t.voiceNeedsPthHint}
                </p>
              )}
              {segment.voices.map((assignment, idx) => {
              const voiceObj = voices.find((v) => v.id === assignment.voice_id);
              const suggested = suggestPitchShift(
                segment.median_f0_hz,
                voiceObj?.baseline_f0_hz
              );
              return (
                <div key={`${assignment.voice_id}-${idx}`} className="vs-well p-3.5 space-y-3">
                  <div className="flex flex-wrap items-center gap-2 justify-between">
                    <div className="flex items-center gap-2 flex-1 min-w-[160px]">
                      <span
                        className="w-3 h-3 rounded-full shrink-0"
                        style={{ backgroundColor: voiceObj?.color ?? "var(--accent)" }}
                      />
                      <select
                        aria-label={`Voice ${idx + 1}`}
                        value={assignment.voice_id}
                        onChange={(e) => {
                          const v = voices.find((x) => x.id === e.target.value);
                          updateVoiceAt(idx, {
                            voice_id: e.target.value,
                            pitch_shift: v
                              ? suggestPitchShift(segment.median_f0_hz, v.baseline_f0_hz)
                              : assignment.pitch_shift,
                            index_rate: v?.default_index_rate ?? assignment.index_rate,
                            protect: v?.default_protect ?? assignment.protect,
                          });
                        }}
                        className="vs-input px-2.5 py-1.5 text-xs font-medium flex-1"
                      >
                        {voices.map((v) => {
                          const convertible = v.has_pth || mockAi;
                          return (
                            <option key={v.id} value={v.id} disabled={!convertible}>
                              {v.name} ({Math.round(v.baseline_f0_hz)} Hz)
                              {!convertible ? ` · ${t.noPthLabel}` : ""}
                            </option>
                          );
                        })}
                      </select>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => updateVoiceAt(idx, { pitch_shift: suggested })}
                        className="vs-btn-secondary px-2.5 py-1 text-[11px] font-medium inline-flex items-center gap-1"
                      >
                        <Sparkles className="w-3 h-3" style={{ color: "var(--accent)" }} />
                        {t.autoPitch} ({suggested > 0 ? `+${suggested}` : suggested})
                      </button>

                      {segment.mode === "duet" && segment.voices.length > 1 && (
                        <button
                          type="button"
                          onClick={() => removeDuetVoice(idx)}
                          aria-label="Remove voice from duet blend"
                          className="p-1.5 rounded-lg"
                          style={{ color: "var(--ink-muted)" }}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                    <label className="space-y-1">
                      <span className="flex justify-between" style={{ color: "var(--ink-secondary)" }}>
                        <span>Pitch</span>
                        <span className="tabular-nums font-semibold">
                          {assignment.pitch_shift > 0
                            ? `+${assignment.pitch_shift}`
                            : assignment.pitch_shift}{" "}
                          st
                        </span>
                      </span>
                      <input
                        type="range"
                        min={-12}
                        max={12}
                        step={1}
                        value={assignment.pitch_shift}
                        onChange={(e) =>
                          updateVoiceAt(idx, { pitch_shift: Number(e.target.value) })
                        }
                        className="w-full"
                      />
                    </label>

                    <label className="space-y-1">
                      <span className="flex justify-between" style={{ color: "var(--ink-secondary)" }}>
                        <span>Index</span>
                        <span className="tabular-nums font-semibold">
                          {assignment.index_rate.toFixed(2)}
                        </span>
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={assignment.index_rate}
                        onChange={(e) =>
                          updateVoiceAt(idx, { index_rate: Number(e.target.value) })
                        }
                        className="w-full"
                      />
                    </label>

                    <label className="space-y-1">
                      <span className="flex justify-between" style={{ color: "var(--ink-secondary)" }}>
                        <span>Gain</span>
                        <span className="tabular-nums font-semibold">
                          {assignment.gain_db > 0 ? `+${assignment.gain_db}` : assignment.gain_db} dB
                        </span>
                      </span>
                      <input
                        type="range"
                        min={-12}
                        max={9}
                        step={0.5}
                        value={assignment.gain_db}
                        onChange={(e) =>
                          updateVoiceAt(idx, { gain_db: Number(e.target.value) })
                        }
                        className="w-full"
                      />
                    </label>
                  </div>
                </div>
              );
            })}
            </>
          )}

          {segment.mode === "duet" && (
            <div className="flex flex-wrap items-center justify-between gap-4 pt-1">
              <button
                type="button"
                onClick={addDuetVoice}
                disabled={convertibleVoices.length === 0}
                className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1.5"
              >
                <Plus className="w-3.5 h-3.5" />
                {t.addDuetVoice}
              </button>

              <label className="flex items-center gap-3 text-xs min-w-[200px] flex-1 max-w-xs">
                <span className="whitespace-nowrap" style={{ color: "var(--ink-secondary)" }}>
                  {t.stereoSpread}
                </span>
                <input
                  type="range"
                  min={0}
                  max={0.4}
                  step={0.02}
                  value={segment.stereo_spread}
                  onChange={(e) => onChange({ stereo_spread: Number(e.target.value) })}
                  className="w-full"
                />
                <span className="tabular-nums font-semibold w-9 text-right">
                  {Math.round(segment.stereo_spread * 100)}%
                </span>
              </label>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
