import { Mic2, Plus, Trash2, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { HealthInfo, VocalType, VoiceProfile } from "../types";
import { VOCAL_TYPE_F0 } from "../types";

const COLOR_SWATCHES = ["#e38b5b", "#5da89b", "#d96b7a", "#7892d6", "#c9a24b", "#8a9f65"];

interface VoicesPageProps {
  t: Record<string, string>;
}

export function VoicesPage({ t }: VoicesPageProps) {
  const [voices, setVoices] = useState<VoiceProfile[]>([]);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [name, setName] = useState("");
  const [vocalType, setVocalType] = useState<VocalType>("male_low");
  const [baselineF0, setBaselineF0] = useState<number>(VOCAL_TYPE_F0.male_low);
  const [color, setColor] = useState(COLOR_SWATCHES[0]);
  const [indexRate, setIndexRate] = useState(0.65);
  const [protect, setProtect] = useState(0.33);
  const [rmsMixRate, setRmsMixRate] = useState(0.25);
  const [pthFile, setPthFile] = useState<File | null>(null);
  const [indexFile, setIndexFile] = useState<File | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const [vList, h] = await Promise.all([api.listVoices(), api.getHealth()]);
    setVoices(vList);
    setHealth(h);
  };

  useEffect(() => {
    void load().catch((e) => setError(e instanceof Error ? e.message : "Failed to load voices"));
  }, []);

  const handleVocalTypeChange = (next: VocalType) => {
    setVocalType(next);
    setBaselineF0(VOCAL_TYPE_F0[next]);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setSubmitting(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("name", name.trim());
      fd.append("vocal_type", vocalType);
      fd.append("baseline_f0_hz", String(baselineF0));
      fd.append("color", color);
      fd.append("default_index_rate", String(indexRate));
      fd.append("default_protect", String(protect));
      fd.append("default_rms_mix_rate", String(rmsMixRate));
      if (pthFile) fd.append("pth_file", pthFile);
      if (indexFile) fd.append("index_file", indexFile);

      const created = await api.createVoice(fd);
      setVoices((prev) => [...prev, created]);
      setName("");
      setPthFile(null);
      setIndexFile(null);
      setColor(COLOR_SWATCHES[(voices.length + 1) % COLOR_SWATCHES.length]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save voice profile");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteVoice(id);
      setVoices((prev) => prev.filter((v) => v.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete voice");
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Voice List */}
      <div className="lg:col-span-7 space-y-4">
        <div className="flex items-center justify-between">
          <h1 className="text-xl font-semibold tracking-tight">{t.voices}</h1>
          <span className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
            {voices.length} {t.profilesCount}
          </span>
        </div>

        {voices.length === 0 ? (
          <div className="vs-card p-8 text-center space-y-2">
            <Mic2 className="w-8 h-8 mx-auto" style={{ color: "var(--ink-muted)" }} />
            <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
              {t.noVoices}
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {voices.map((v) => (
              <div key={v.id} className="vs-card p-4 flex items-center justify-between gap-4">
                <div className="flex items-center gap-3.5 min-w-0">
                  <span
                    className="w-10 h-10 rounded-full flex items-center justify-center text-sm font-semibold shrink-0"
                    style={{
                      backgroundColor: v.color,
                      color: "#141518",
                    }}
                  >
                    {v.name.slice(0, 2).toUpperCase()}
                  </span>
                  <div className="min-w-0">
                    <div className="font-semibold text-sm truncate">{v.name}</div>
                    <div className="text-xs tabular-nums mt-0.5" style={{ color: "var(--ink-muted)" }}>
                      {v.vocal_type.replace("_", " ")} · {Math.round(v.baseline_f0_hz)} Hz · Index{" "}
                      {v.default_index_rate.toFixed(2)} · {v.has_pth ? ".pth ready" : "no .pth"}
                      {v.has_index ? " + .index" : ""}
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => void handleDelete(v.id)}
                  aria-label={`Delete ${v.name}`}
                  className="p-2 rounded-lg hover:opacity-80 shrink-0"
                  style={{ color: "var(--ink-muted)" }}
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Add Voice Form */}
      <form onSubmit={handleSubmit} className="lg:col-span-5 vs-card p-5 space-y-4">
        <div className="flex items-center gap-2">
          <Plus className="w-4 h-4" style={{ color: "var(--accent)" }} />
          <h2 className="text-sm font-semibold tracking-tight">{t.addVoice}</h2>
        </div>

        {error && (
          <div
            className="text-xs p-3 rounded-lg"
            style={{
              backgroundColor: "color-mix(in srgb, var(--danger) 14%, transparent)",
              color: "var(--danger)",
            }}
          >
            {error}
          </div>
        )}

        <div className="space-y-1.5">
          <label htmlFor="voice-name" className="text-xs font-medium" style={{ color: "var(--ink-secondary)" }}>
            {t.profileName}
          </label>
          <input
            id="voice-name"
            type="text"
            required
            placeholder={t.profileNamePlaceholder}
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="w-full vs-input px-3 py-2 text-sm"
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1.5">
            <label htmlFor="voice-type" className="text-xs font-medium" style={{ color: "var(--ink-secondary)" }}>
              {t.vocalType}
            </label>
            <select
              id="voice-type"
              value={vocalType}
              onChange={(e) => handleVocalTypeChange(e.target.value as VocalType)}
              className="w-full vs-input px-3 py-2 text-sm"
            >
              <option value="male_low">{t.maleLow}</option>
              <option value="male_high">{t.maleHigh}</option>
              <option value="female_low">{t.femaleLow}</option>
              <option value="female_high">{t.femaleHigh}</option>
            </select>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="voice-f0" className="text-xs font-medium" style={{ color: "var(--ink-secondary)" }}>
              {t.baselineF0}
            </label>
            <input
              id="voice-f0"
              type="number"
              min={60}
              max={600}
              step={1}
              value={baselineF0}
              onChange={(e) => setBaselineF0(Number(e.target.value))}
              className="w-full vs-input px-3 py-2 text-sm tabular-nums"
            />
          </div>
        </div>

        {/* Badge Color */}
        <div className="space-y-1.5">
          <span className="text-xs font-medium block" style={{ color: "var(--ink-secondary)" }}>
            {t.badgeColor}
          </span>
          <div className="flex items-center gap-2">
            {COLOR_SWATCHES.map((hex) => (
              <button
                key={hex}
                type="button"
                aria-label={`Select color ${hex}`}
                onClick={() => setColor(hex)}
                className="w-7 h-7 rounded-full transition-transform"
                style={{
                  backgroundColor: hex,
                  transform: color === hex ? "scale(1.15)" : "scale(1)",
                  boxShadow: color === hex ? "0 0 0 2px var(--card), 0 0 0 4px var(--accent)" : "none",
                }}
              />
            ))}
          </div>
        </div>

        {/* Model Uploads */}
        <div className="space-y-2.5 pt-1">
          <label className="block space-y-1">
            <span className="text-xs font-medium flex items-center gap-1.5" style={{ color: "var(--ink-secondary)" }}>
              <Upload className="w-3.5 h-3.5" />
              {t.pthWeights}
              {health?.mock_ai ? ` — ${t.optionalInMock}` : ""}
            </span>
            <input
              type="file"
              accept=".pth"
              onChange={(e) => setPthFile(e.target.files?.[0] ?? null)}
              className="w-full vs-input px-3 py-2 text-xs"
            />
          </label>

          <label className="block space-y-1">
            <span className="text-xs font-medium block" style={{ color: "var(--ink-secondary)" }}>
              {t.faissIndex}
            </span>
            <input
              type="file"
              accept=".index"
              onChange={(e) => setIndexFile(e.target.files?.[0] ?? null)}
              className="w-full vs-input px-3 py-2 text-xs"
            />
          </label>
        </div>

        {/* Saved RVC Defaults */}
        <div className="grid grid-cols-3 gap-2.5 text-xs pt-1">
          <label className="space-y-1">
            <span style={{ color: "var(--ink-muted)" }}>Index {indexRate.toFixed(2)}</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={indexRate}
              onChange={(e) => setIndexRate(Number(e.target.value))}
              className="w-full"
            />
          </label>
          <label className="space-y-1">
            <span style={{ color: "var(--ink-muted)" }}>Protect {protect.toFixed(2)}</span>
            <input
              type="range"
              min={0}
              max={0.5}
              step={0.01}
              value={protect}
              onChange={(e) => setProtect(Number(e.target.value))}
              className="w-full"
            />
          </label>
          <label className="space-y-1">
            <span style={{ color: "var(--ink-muted)" }}>RMS {rmsMixRate.toFixed(2)}</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={rmsMixRate}
              onChange={(e) => setRmsMixRate(Number(e.target.value))}
              className="w-full"
            />
          </label>
        </div>

        <button
          type="submit"
          disabled={submitting || !name.trim()}
          className="w-full vs-btn-primary py-2.5 px-4 text-sm"
        >
          {submitting ? t.saving : t.addVoice}
        </button>
      </form>
    </div>
  );
}
