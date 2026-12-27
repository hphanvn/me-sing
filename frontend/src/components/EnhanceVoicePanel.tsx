import { Loader2, Sparkles } from "lucide-react";
import type { EnhanceInputType, ExportFormat, ScaleMode, VocalStyle } from "../types";
import { FineTuneDisclosure, VOCAL_STYLE_PRESETS, VocalStylePicker } from "./karaoke/StudioControls";

interface EnhanceVoicePanelProps {
  inputType: EnhanceInputType;
  vocalStyle: VocalStyle;
  correctionStrength: number;
  reverbAmount: number;
  vocalGainDb: number;
  cleanupStrength: number;
  keyOverride: string;
  scaleOverride: "" | ScaleMode;
  exportFormat: ExportFormat;
  busy: boolean;
  onChangeInputType: (next: EnhanceInputType) => void;
  onSelectStyle: (style: VocalStyle, strength: number, reverb: number) => void;
  onChangeCorrection: (val: number) => void;
  onChangeReverb: (val: number) => void;
  onChangeGainDb: (val: number) => void;
  onChangeCleanup: (val: number) => void;
  onChangeKey: (val: string) => void;
  onChangeScale: (val: "" | ScaleMode) => void;
  onChangeFormat: (val: ExportFormat) => void;
  onResetPreset: () => void;
  onSubmit: () => void;
  t: Record<string, string>;
}

const FORMAT_OPTIONS: readonly ExportFormat[] = ["mp3", "wav"];

function handleRadioArrows<T extends string>(
  e: React.KeyboardEvent<HTMLButtonElement>,
  items: readonly T[],
  idx: number,
  onSelect: (next: T) => void
) {
  let nextIdx = -1;
  if (e.key === "ArrowRight" || e.key === "ArrowDown") {
    nextIdx = (idx + 1) % items.length;
  } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
    nextIdx = (idx - 1 + items.length) % items.length;
  }
  if (nextIdx >= 0) {
    e.preventDefault();
    onSelect(items[nextIdx]);
    const buttons = e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="radio"]');
    buttons?.[nextIdx]?.focus();
  }
}

export function EnhanceVoicePanel({
  inputType,
  vocalStyle,
  correctionStrength,
  reverbAmount,
  vocalGainDb,
  cleanupStrength,
  keyOverride,
  scaleOverride,
  exportFormat,
  busy,
  onChangeInputType,
  onSelectStyle,
  onChangeCorrection,
  onChangeReverb,
  onChangeGainDb,
  onChangeCleanup,
  onChangeKey,
  onChangeScale,
  onChangeFormat,
  onResetPreset,
  onSubmit,
  t,
}: EnhanceVoicePanelProps) {
  const inputOptions: { value: EnhanceInputType; label: string }[] = [
    { value: "auto", label: t.inputTypeAuto },
    { value: "vocal_only", label: t.inputTypeVocalOnly },
    { value: "mixed_with_music", label: t.inputTypeMixed },
  ];
  const inputValues = inputOptions.map((o) => o.value);

  const handleStylePick = (presetId: VocalStyle) => {
    const preset = VOCAL_STYLE_PRESETS.find((p) => p.id === presetId) ?? VOCAL_STYLE_PRESETS[0];
    onSelectStyle(preset.id, preset.defaultStrength, preset.defaultReverb);
  };

  return (
    <section className="vs-card p-5 sm:p-6 space-y-5">
      <div className="space-y-1">
        <h2 className="text-sm font-semibold tracking-tight">{t.uploadModeEnhance}</h2>
        <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
          {t.quickEnhanceHint}
        </p>
      </div>

      {/* Recording Type */}
      <div className="space-y-2">
        <span className="text-xs font-medium block" style={{ color: "var(--ink-secondary)" }}>
          {t.inputTypeLabel}
        </span>
        <div
          role="radiogroup"
          aria-label={t.inputTypeLabel}
          className="grid grid-cols-1 sm:grid-cols-3 gap-1 p-1 rounded-xl"
          style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
        >
          {inputOptions.map((opt, idx) => {
            const active = inputType === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                role="radio"
                aria-checked={active}
                tabIndex={active ? 0 : -1}
                onClick={() => onChangeInputType(opt.value)}
                onKeyDown={(e) => handleRadioArrows(e, inputValues, idx, onChangeInputType)}
                className="vs-press px-3 py-2 rounded-lg text-xs font-semibold cursor-pointer"
                style={{
                  backgroundColor: active ? "var(--card)" : "transparent",
                  color: active ? "var(--ink-primary)" : "var(--ink-muted)",
                  boxShadow: active ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
                }}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      <VocalStylePicker
        value={vocalStyle}
        onSelect={(preset) => handleStylePick(preset.id)}
        t={t}
      />

      <FineTuneDisclosure
        idPrefix="project-enhance"
        vocalStyle={vocalStyle}
        correctionStrength={correctionStrength}
        reverbAmount={reverbAmount}
        vocalGainDb={vocalGainDb}
        cleanupStrength={cleanupStrength}
        keyOverride={keyOverride}
        scaleOverride={scaleOverride}
        allowAutoKeyScale
        showVocalGain={inputType !== "vocal_only"}
        onChangeCorrection={onChangeCorrection}
        onChangeReverb={onChangeReverb}
        onChangeGainDb={onChangeGainDb}
        onChangeCleanup={onChangeCleanup}
        onChangeKey={onChangeKey}
        onChangeScale={onChangeScale}
        onResetPreset={onResetPreset}
        t={t}
      />

      {/* Export format + Submit */}
      <div
        className="pt-3 border-t flex flex-wrap items-center justify-between gap-3"
        style={{ borderColor: "var(--border-hairline)" }}
      >
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium" style={{ color: "var(--ink-muted)" }}>
            {t.exportFormatLabel}
          </span>
          <div
            role="radiogroup"
            aria-label={t.exportFormatLabel}
            className="inline-flex p-0.5 rounded-lg"
            style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
          >
            {FORMAT_OPTIONS.map((fmt, idx) => {
              const active = exportFormat === fmt;
              return (
                <button
                  key={fmt}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  tabIndex={active ? 0 : -1}
                  onClick={() => onChangeFormat(fmt)}
                  onKeyDown={(e) => handleRadioArrows(e, FORMAT_OPTIONS, idx, onChangeFormat)}
                  className="vs-press px-2.5 py-1 text-[11px] font-mono font-semibold uppercase rounded-md cursor-pointer"
                  style={{
                    backgroundColor: active ? "var(--card)" : "transparent",
                    color: active ? "var(--ink-primary)" : "var(--ink-muted)",
                  }}
                >
                  {fmt === "mp3" ? "MP3 320k" : "WAV 48k"}
                </button>
              );
            })}
          </div>
        </div>

        <button
          type="button"
          disabled={busy}
          onClick={onSubmit}
          className="vs-btn-primary px-6 py-2.5 text-sm inline-flex items-center justify-center gap-2 cursor-pointer w-full sm:w-auto"
        >
          {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
          {t.enhanceProjectBtn}
        </button>
      </div>
    </section>
  );
}
