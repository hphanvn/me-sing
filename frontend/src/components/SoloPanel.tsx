import { ChevronDown, ChevronUp, Minus, Plus, Sparkles, Wand2 } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import type { VoiceProfile } from "../types";
import { suggestPitchShift } from "../types";

interface SoloPanelProps {
  voices: VoiceProfile[];
  songMedianF0: number | null;
  selectedVoiceId: string | null;
  pitchShift: number;
  indexRate: number;
  protect: number;
  rmsMixRate: number;
  busy: boolean;
  onSelectVoice: (voice: VoiceProfile) => void;
  onPitchChange: (val: number) => void;
  onIndexRateChange: (val: number) => void;
  onProtectChange: (val: number) => void;
  onRmsMixRateChange: (val: number) => void;
  onRenderSolo: () => void;
  onSwitchToEnhance?: () => void;
  mockAi?: boolean;
  t: Record<string, string>;
}

export function SoloPanel({
  voices,
  songMedianF0,
  selectedVoiceId,
  pitchShift,
  indexRate,
  protect,
  rmsMixRate,
  busy,
  onSelectVoice,
  onPitchChange,
  onIndexRateChange,
  onProtectChange,
  onRmsMixRateChange,
  onRenderSolo,
  onSwitchToEnhance,
  mockAi = false,
  t,
}: SoloPanelProps) {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const hasConvertibleVoice = voices.some((v) => v.has_pth || mockAi);
  const selectedVoice = voices.find((v) => v.id === selectedVoiceId) ?? null;
  const selectedConvertible = Boolean(selectedVoice && (selectedVoice.has_pth || mockAi));
  const suggestedPitch = selectedVoice
    ? suggestPitchShift(songMedianF0, selectedVoice.baseline_f0_hz)
    : 0;

  return (
    <div className="space-y-5">
      {/* 1. Voice Picker */}
      <section className="vs-card p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold tracking-tight">{t.chooseVoiceStep}</h2>
          <Link
            to="/voices"
            className="text-xs font-medium hover:underline"
            style={{ color: "var(--accent)" }}
          >
            {t.manageVoices}
          </Link>
        </div>

        {voices.length === 0 ? (
          <div className="vs-well p-4 text-sm space-y-3">
            <p style={{ color: "var(--ink-secondary)" }}>{t.noVoices}</p>
            <div className="flex flex-wrap items-center gap-2">
              <Link to="/voices" className="inline-flex vs-btn-primary px-4 py-2 text-xs">
                {t.addVoice}
              </Link>
              {onSwitchToEnhance && (
                <button
                  type="button"
                  onClick={onSwitchToEnhance}
                  className="inline-flex items-center gap-1.5 vs-btn-secondary px-4 py-2 text-xs font-medium cursor-pointer"
                >
                  <Sparkles className="w-3.5 h-3.5" style={{ color: "var(--accent)" }} />
                  {t.orQuickEnhanceBtn}
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            {!hasConvertibleVoice && (
              <div className="vs-well p-3.5 text-xs space-y-2.5">
                <p style={{ color: "var(--ink-secondary)" }}>{t.voiceNeedsPthHint}</p>
                {onSwitchToEnhance && (
                  <button
                    type="button"
                    onClick={onSwitchToEnhance}
                    className="inline-flex items-center gap-1.5 vs-btn-secondary px-3.5 py-1.5 text-xs font-medium cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5" style={{ color: "var(--accent)" }} />
                    {t.orQuickEnhanceBtn}
                  </button>
                )}
              </div>
            )}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {voices.map((v) => {
                const convertible = v.has_pth || mockAi;
                const selected = convertible && v.id === selectedVoiceId;
                return (
                  <button
                    key={v.id}
                    type="button"
                    disabled={!convertible}
                    title={convertible ? undefined : t.voiceNeedsPthHint}
                    onClick={() => onSelectVoice(v)}
                    className="text-left p-4 rounded-xl transition-all active:scale-[0.98] disabled:opacity-60 disabled:cursor-not-allowed"
                    style={{
                      backgroundColor: selected
                        ? "color-mix(in srgb, var(--accent) 12%, var(--surface-soft))"
                        : "var(--surface-soft)",
                      border: `1.5px solid ${selected ? "var(--accent)" : "var(--border-hairline)"}`,
                    }}
                  >
                    <div className="flex items-center gap-3">
                      <span
                        className="w-3.5 h-3.5 rounded-full shrink-0"
                        style={{ backgroundColor: v.color }}
                      />
                      <div className="min-w-0 flex-1">
                        <div className="font-semibold text-sm truncate">{v.name}</div>
                        <div className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
                          {v.vocal_type.replace("_", " ")} · {Math.round(v.baseline_f0_hz)} Hz
                          {!convertible ? ` · ${t.noPthLabel}` : ""}
                        </div>
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* 2. Smart Pitch & Voice Similarity */}
      <section className="vs-card p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold tracking-tight">{t.pitchShiftStep}</h2>
            {selectedVoice && songMedianF0 && (
              <p className="text-xs mt-0.5 tabular-nums" style={{ color: "var(--ink-muted)" }}>
                ~{Math.round(songMedianF0)} Hz → {selectedVoice.name} ~
                {Math.round(selectedVoice.baseline_f0_hz)} Hz ({t.autoPitch}{" "}
                {suggestedPitch > 0 ? `+${suggestedPitch}` : suggestedPitch} st)
              </p>
            )}
          </div>

          {selectedVoice && (
            <button
              type="button"
              onClick={() => onPitchChange(suggestedPitch)}
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5" style={{ color: "var(--accent)" }} />
              {t.autoPitch} ({suggestedPitch > 0 ? `+${suggestedPitch}` : suggestedPitch} st)
            </button>
          )}
        </div>

        <div className="flex items-center gap-3">
          <button
            type="button"
            aria-label="Decrease pitch by 1 semitone"
            onClick={() => onPitchChange(Math.max(-12, pitchShift - 1))}
            className="vs-btn-secondary w-11 h-11 flex items-center justify-center shrink-0"
          >
            <Minus className="w-4 h-4" />
          </button>

          <div className="flex-1 text-center vs-well py-2.5">
            <span className="text-xl font-semibold tabular-nums">
              {pitchShift > 0 ? `+${pitchShift}` : pitchShift}
            </span>
            <span className="text-xs ml-1.5" style={{ color: "var(--ink-muted)" }}>
              {t.semitones}
            </span>
          </div>

          <button
            type="button"
            aria-label="Increase pitch by 1 semitone"
            onClick={() => onPitchChange(Math.min(12, pitchShift + 1))}
            className="vs-btn-secondary w-11 h-11 flex items-center justify-center shrink-0"
          >
            <Plus className="w-4 h-4" />
          </button>
        </div>

        {/* Voice Similarity Slider */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="solo-index-rate" style={{ color: "var(--ink-secondary)" }}>
              {t.indexRate}
            </label>
            <span className="font-semibold tabular-nums">{indexRate.toFixed(2)}</span>
          </div>
          <input
            id="solo-index-rate"
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={indexRate}
            onChange={(e) => onIndexRateChange(Number(e.target.value))}
            className="w-full"
          />
        </div>

        {/* Progressive disclosure for protect / rms_mix_rate */}
        <div>
          <button
            type="button"
            onClick={() => setShowAdvanced((v) => !v)}
            className="text-xs font-medium inline-flex items-center gap-1"
            style={{ color: "var(--ink-muted)" }}
          >
            {showAdvanced ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            {t.advancedRvc}
          </button>
          {showAdvanced && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-3 pt-3 border-t" style={{ borderColor: "var(--border-hairline)" }}>
              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <label htmlFor="solo-protect" style={{ color: "var(--ink-secondary)" }}>
                    {t.consonantProtect}
                  </label>
                  <span className="tabular-nums font-medium">{protect.toFixed(2)}</span>
                </div>
                <input
                  id="solo-protect"
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.01}
                  value={protect}
                  onChange={(e) => onProtectChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <label htmlFor="solo-rms" style={{ color: "var(--ink-secondary)" }}>
                    {t.volumeEnvelope}
                  </label>
                  <span className="tabular-nums font-medium">{rmsMixRate.toFixed(2)}</span>
                </div>
                <input
                  id="solo-rms"
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={rmsMixRate}
                  onChange={(e) => onRmsMixRateChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onRenderSolo}
          disabled={busy || !selectedConvertible}
          className="w-full vs-btn-primary py-3.5 px-6 text-sm flex items-center justify-center gap-2"
        >
          <Wand2 className="w-4 h-4" />
          {t.renderSolo}
        </button>
      </section>
    </div>
  );
}
