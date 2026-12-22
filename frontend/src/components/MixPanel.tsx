import { RefreshCw, Sliders } from "lucide-react";
import type { ExportFormat, MixSettings } from "../types";

interface MixPanelProps {
  mix: MixSettings;
  onChange: (next: MixSettings) => void;
  canFastRemix: boolean;
  onFastRemix: () => void;
  busy: boolean;
  t: Record<string, string>;
}

export function MixPanel({
  mix,
  onChange,
  canFastRemix,
  onFastRemix,
  busy,
  t,
}: MixPanelProps) {
  const patch = (partial: Partial<MixSettings>) => onChange({ ...mix, ...partial });

  return (
    <section className="vs-card p-5 space-y-5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sliders className="w-4 h-4" style={{ color: "var(--accent)" }} />
          <h2 className="text-sm font-semibold tracking-tight">{t.studioFx}</h2>
        </div>
        <div className="inline-flex rounded-full p-0.5" style={{ backgroundColor: "var(--surface-soft)" }}>
          {(["mp3", "wav"] as ExportFormat[]).map((fmt) => (
            <button
              key={fmt}
              type="button"
              onClick={() => patch({ export_format: fmt })}
              className="px-2.5 py-1 text-xs font-medium rounded-full transition-colors uppercase"
              style={{
                backgroundColor: mix.export_format === fmt ? "var(--card)" : "transparent",
                color: mix.export_format === fmt ? "var(--ink-primary)" : "var(--ink-muted)",
              }}
            >
              {fmt}
            </button>
          ))}
        </div>
      </div>

      {/* Key Shift (Master Transpose) */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <label htmlFor="mix-key-shift" style={{ color: "var(--ink-secondary)" }}>
            {t.keyShift}
          </label>
          <span className="font-semibold tabular-nums">
            {mix.key_shift > 0 ? `+${mix.key_shift}` : mix.key_shift} st
          </span>
        </div>
        <input
          id="mix-key-shift"
          type="range"
          min={-6}
          max={6}
          step={1}
          value={mix.key_shift}
          onChange={(e) => patch({ key_shift: Number(e.target.value) })}
          className="w-full"
        />
      </div>

      {/* Vocal & Instrumental Volumes */}
      <div className="space-y-3.5">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="mix-vocal-vol" style={{ color: "var(--ink-secondary)" }}>
              {t.vocalVol}
            </label>
            <span className="font-semibold tabular-nums">
              {mix.vocal_volume_db > 0 ? `+${mix.vocal_volume_db}` : mix.vocal_volume_db} dB
            </span>
          </div>
          <input
            id="mix-vocal-vol"
            type="range"
            min={-18}
            max={9}
            step={0.5}
            value={mix.vocal_volume_db}
            onChange={(e) => patch({ vocal_volume_db: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="mix-inst-vol" style={{ color: "var(--ink-secondary)" }}>
              {t.instVol}
            </label>
            <span className="font-semibold tabular-nums">
              {mix.instrumental_volume_db > 0
                ? `+${mix.instrumental_volume_db}`
                : mix.instrumental_volume_db}{" "}
              dB
            </span>
          </div>
          <input
            id="mix-inst-vol"
            type="range"
            min={-18}
            max={9}
            step={0.5}
            value={mix.instrumental_volume_db}
            onChange={(e) => patch({ instrumental_volume_db: Number(e.target.value) })}
            className="w-full"
          />
        </div>
      </div>

      {/* Reverb & Room Size */}
      <div className="grid grid-cols-2 gap-3">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="mix-reverb-wet" style={{ color: "var(--ink-secondary)" }}>
              {t.reverb}
            </label>
            <span className="font-semibold tabular-nums">{Math.round(mix.reverb_wet * 100)}%</span>
          </div>
          <input
            id="mix-reverb-wet"
            type="range"
            min={0}
            max={0.65}
            step={0.02}
            value={mix.reverb_wet}
            onChange={(e) => patch({ reverb_wet: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="mix-room" style={{ color: "var(--ink-secondary)" }}>
              {t.roomSize}
            </label>
            <span className="font-semibold tabular-nums">
              {Math.round(mix.reverb_room_size * 100)}%
            </span>
          </div>
          <input
            id="mix-room"
            type="range"
            min={0.1}
            max={0.95}
            step={0.05}
            value={mix.reverb_room_size}
            onChange={(e) => patch({ reverb_room_size: Number(e.target.value) })}
            className="w-full"
          />
        </div>
      </div>

      {canFastRemix && (
        <button
          type="button"
          onClick={onFastRemix}
          disabled={busy}
          className="w-full vs-btn-secondary py-2.5 px-4 text-sm font-medium flex items-center justify-center gap-2"
        >
          <RefreshCw className="w-4 h-4" />
          {t.fastRemix}
        </button>
      )}
    </section>
  );
}
