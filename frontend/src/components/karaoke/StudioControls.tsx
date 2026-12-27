import { ChevronDown, RotateCcw } from "lucide-react";
import { useState } from "react";
import type { ScaleMode, VocalStyle } from "../../types";
import { KEY_OPTIONS } from "../../types";

export interface VocalStylePreset {
  id: VocalStyle;
  labelKey: string;
  descKey: string;
  defaultStrength: number;
  defaultReverb: number;
}

export const VOCAL_STYLE_PRESETS: readonly VocalStylePreset[] = [
  {
    id: "natural",
    labelKey: "styleNatural",
    descKey: "styleNaturalDesc",
    defaultStrength: 0.7,
    defaultReverb: 0.25,
  },
  {
    id: "studio_pop",
    labelKey: "stylePop",
    descKey: "stylePopDesc",
    defaultStrength: 0.82,
    defaultReverb: 0.35,
  },
  {
    id: "warm_ballad",
    labelKey: "styleBallad",
    descKey: "styleBalladDesc",
    defaultStrength: 0.72,
    defaultReverb: 0.45,
  },
  {
    id: "acoustic",
    labelKey: "styleAcoustic",
    descKey: "styleAcousticDesc",
    defaultStrength: 0.5,
    defaultReverb: 0.12,
  },
];

interface VocalStylePickerProps {
  value: VocalStyle;
  onSelect: (preset: VocalStylePreset) => void;
  t: Record<string, string>;
}

export function VocalStylePicker({ value, onSelect, t }: VocalStylePickerProps) {
  const handleKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      nextIdx = (idx + 1) % VOCAL_STYLE_PRESETS.length;
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      nextIdx = (idx - 1 + VOCAL_STYLE_PRESETS.length) % VOCAL_STYLE_PRESETS.length;
    }
    if (nextIdx >= 0) {
      e.preventDefault();
      onSelect(VOCAL_STYLE_PRESETS[nextIdx]);
      const group = e.currentTarget.parentElement;
      const targetBtn = group?.querySelectorAll<HTMLButtonElement>('[role="radio"]')[nextIdx];
      targetBtn?.focus();
    }
  };

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold" style={{ color: "var(--ink-secondary)" }}>
          {t.vocalStyleLabel}
        </span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2" role="radiogroup" aria-label={t.vocalStyleLabel}>
        {VOCAL_STYLE_PRESETS.map((preset, idx) => {
          const active = value === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              role="radio"
              aria-checked={active}
              tabIndex={active ? 0 : -1}
              onClick={() => onSelect(preset)}
              onKeyDown={(e) => handleKeyDown(e, idx)}
              className="vs-press px-3.5 py-3 rounded-xl text-left space-y-0.5 cursor-pointer"
              style={{
                backgroundColor: active ? "var(--accent-soft)" : "var(--surface-soft)",
                border: `1px solid ${active ? "var(--accent)" : "var(--border-hairline)"}`,
                color: "var(--ink-primary)",
              }}
            >
              <span
                className="block text-sm font-semibold tracking-tight"
                style={{ color: active ? "var(--accent)" : "var(--ink-primary)" }}
              >
                {t[preset.labelKey]}
              </span>
              <span className="block text-xs leading-snug" style={{ color: "var(--ink-secondary)" }}>
                {t[preset.descKey]}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

interface FineTuneDisclosureProps {
  idPrefix: string;
  vocalStyle: VocalStyle;
  correctionStrength: number;
  reverbAmount: number;
  vocalGainDb: number;
  onChangeCorrection: (val: number) => void;
  onChangeReverb: (val: number) => void;
  onChangeGainDb: (val: number) => void;
  onResetPreset: () => void;
  cleanupStrength?: number;
  onChangeCleanup?: (val: number) => void;
  keyOverride?: string;
  scaleOverride?: "" | ScaleMode;
  onChangeKey?: (val: string) => void;
  onChangeScale?: (val: "" | ScaleMode) => void;
  allowAutoKeyScale?: boolean;
  showVocalGain?: boolean;
  t: Record<string, string>;
}

export function FineTuneDisclosure({
  idPrefix,
  vocalStyle,
  correctionStrength,
  reverbAmount,
  vocalGainDb,
  onChangeCorrection,
  onChangeReverb,
  onChangeGainDb,
  onResetPreset,
  cleanupStrength,
  onChangeCleanup,
  keyOverride,
  scaleOverride,
  onChangeKey,
  onChangeScale,
  allowAutoKeyScale = false,
  showVocalGain = true,
  t,
}: FineTuneDisclosureProps) {
  const [open, setOpen] = useState(false);

  const preset = VOCAL_STYLE_PRESETS.find((p) => p.id === vocalStyle) ?? VOCAL_STYLE_PRESETS[0];
  const isCustomized =
    Math.abs(correctionStrength - preset.defaultStrength) > 0.005 ||
    Math.abs(reverbAmount - preset.defaultReverb) > 0.005 ||
    (showVocalGain && Math.abs(vocalGainDb) > 0.01) ||
    (cleanupStrength !== undefined && Math.abs(cleanupStrength - 0.5) > 0.01) ||
    Boolean(allowAutoKeyScale && (keyOverride || scaleOverride));

  const panelId = `${idPrefix}-fine-tune-panel`;

  return (
    <div className="border-t pt-4" style={{ borderColor: "var(--border-hairline)" }}>
      <div className="flex items-center justify-between gap-3">
        <button
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={() => setOpen((cur) => !cur)}
          className="vs-press inline-flex items-center gap-2 text-xs font-medium cursor-pointer"
          style={{ color: "var(--ink-secondary)" }}
        >
          <ChevronDown
            className="w-4 h-4 transition-transform duration-200"
            style={{ transform: open ? "rotate(180deg)" : "rotate(0deg)" }}
          />
          <span>{t.fineTuneToggle}</span>
          {!open && isCustomized && (
            <span
              className="text-[11px] font-mono tabular-nums px-1.5 py-0.5 rounded"
              style={{ backgroundColor: "var(--accent-soft)", color: "var(--accent)" }}
            >
              {t.customBadge || "Custom"}
            </span>
          )}
        </button>

        {isCustomized && (
          <button
            type="button"
            onClick={onResetPreset}
            className="vs-press inline-flex items-center gap-1 text-xs font-medium cursor-pointer"
            style={{ color: "var(--ink-muted)" }}
          >
            <RotateCcw className="w-3 h-3" />
            {t.resetPresetBtn}
          </button>
        )}
      </div>

      {open && (
        <div id={panelId} className="pt-4 space-y-5">
          {onChangeKey && onChangeScale && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <label className="space-y-1.5 block">
                <span className="text-xs font-medium" style={{ color: "var(--ink-secondary)" }}>
                  {t.keyLabel}
                </span>
                <select
                  value={keyOverride ?? ""}
                  onChange={(e) => onChangeKey(e.target.value)}
                  className="vs-input w-full px-3 py-2 text-sm"
                >
                  {allowAutoKeyScale && <option value="">{t.autoDetectOption}</option>}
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
                  value={scaleOverride ?? ""}
                  onChange={(e) => onChangeScale(e.target.value as "" | ScaleMode)}
                  className="vs-input w-full px-3 py-2 text-sm"
                >
                  {allowAutoKeyScale && <option value="">{t.autoDetectOption}</option>}
                  <option value="major">Major</option>
                  <option value="minor">Minor</option>
                </select>
              </label>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor={`${idPrefix}-strength`} style={{ color: "var(--ink-secondary)" }}>
                  {t.tuningStrengthLabel}
                </label>
                <span className="font-mono font-medium tabular-nums">
                  {Math.round(correctionStrength * 100)}%
                </span>
              </div>
              <input
                id={`${idPrefix}-strength`}
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={correctionStrength}
                onChange={(e) => onChangeCorrection(Number(e.target.value))}
                className="vs-range"
              />
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor={`${idPrefix}-reverb`} style={{ color: "var(--ink-secondary)" }}>
                  {t.reverbAmountLabel}
                </label>
                <span className="font-mono font-medium tabular-nums">
                  {Math.round(reverbAmount * 100)}%
                </span>
              </div>
              <input
                id={`${idPrefix}-reverb`}
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={reverbAmount}
                onChange={(e) => onChangeReverb(Number(e.target.value))}
                className="vs-range"
              />
            </div>

            {cleanupStrength !== undefined && onChangeCleanup && (
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor={`${idPrefix}-cleanup`} style={{ color: "var(--ink-secondary)" }}>
                    {t.backgroundCleanupLabel}
                  </label>
                  <span className="font-mono font-medium tabular-nums">
                    {Math.round(cleanupStrength * 100)}%
                  </span>
                </div>
                <input
                  id={`${idPrefix}-cleanup`}
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={cleanupStrength}
                  onChange={(e) => onChangeCleanup(Number(e.target.value))}
                  className="vs-range"
                />
              </div>
            )}

            {showVocalGain && (
              <div className="space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor={`${idPrefix}-gain`} style={{ color: "var(--ink-secondary)" }}>
                    {t.vocalTrimLabel}
                  </label>
                  <span className="font-mono font-medium tabular-nums">
                    {vocalGainDb > 0 ? `+${vocalGainDb.toFixed(1)}` : vocalGainDb.toFixed(1)} dB
                  </span>
                </div>
                <input
                  id={`${idPrefix}-gain`}
                  type="range"
                  min={-6}
                  max={6}
                  step={0.5}
                  value={vocalGainDb}
                  onChange={(e) => onChangeGainDb(Number(e.target.value))}
                  className="vs-range"
                />
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
