import { AlertTriangle, ChevronDown, Mic, Mic2, Plus, RotateCcw, Square, Trash2, Upload } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { notifyAudioPlay } from "../audio";
import { StudioAudioPlayer } from "../components/StudioAudioPlayer";
import { StudioProgressBar } from "../components/StudioProgress";
import { useWavRecorder } from "../hooks/useWavRecorder";
import type { HealthInfo, VocalType, VoiceProfile, VoiceSampleAnalysis } from "../types";
import { formatTimePrecise, VOCAL_TYPE_F0 } from "../types";

const COLOR_SWATCHES = ["#e38b5b", "#5da89b", "#d96b7a", "#7892d6", "#c9a24b", "#8a9f65"];

type VoiceSourceMode = "record" | "upload";

interface VoicesPageProps {
  t: Record<string, string>;
}

const VOCAL_TYPE_KEYS: Record<VocalType, string> = {
  male_low: "maleLow",
  male_high: "maleHigh",
  female_low: "femaleLow",
  female_high: "femaleHigh",
};

export function VoicesPage({ t }: VoicesPageProps) {
  const recorder = useWavRecorder();
  const [voices, setVoices] = useState<VoiceProfile[]>([]);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [name, setName] = useState("");
  const [vocalType, setVocalType] = useState<VocalType>("male_low");
  const [baselineF0, setBaselineF0] = useState<number>(VOCAL_TYPE_F0.male_low);
  const [color, setColor] = useState(COLOR_SWATCHES[0]);
  const [indexRate, setIndexRate] = useState(0.65);
  const [protect, setProtect] = useState(0.33);
  const [rmsMixRate, setRmsMixRate] = useState(0.25);
  const [sourceMode, setSourceMode] = useState<VoiceSourceMode>("record");
  const [pthFile, setPthFile] = useState<File | null>(null);
  const [indexFile, setIndexFile] = useState<File | null>(null);
  const [uploadedSample, setUploadedSample] = useState<File | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState<VoiceSampleAnalysis | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const manualPitchRef = useRef(false);
  const analyzeGenRef = useRef(0);
  const lastAnalyzedUrlRef = useRef<string | null>(null);
  const sampleInputRef = useRef<HTMLInputElement | null>(null);
  const pthInputRef = useRef<HTMLInputElement | null>(null);
  const indexInputRef = useRef<HTMLInputElement | null>(null);
  const detailsRef = useRef<HTMLDetailsElement | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    void Promise.all([api.listVoices(), api.getHealth()])
      .then(([vList, h]) => {
        if (!mountedRef.current) return;
        setVoices(vList);
        setHealth(h);
      })
      .catch((e) => {
        if (mountedRef.current) {
          setError(e instanceof Error ? e.message : "Failed to load voices");
        }
      });
    return () => {
      mountedRef.current = false;
      analyzeGenRef.current += 1;
    };
  }, []);

  // Automatically analyze pitch whenever a live recording finishes while in Record mode.
  // NOTE: useWavRecorder handles its own unmount teardown and ObjectURL cleanup.
  useEffect(() => {
    if (sourceMode !== "record") return;
    const rec = recorder.recording;
    if (!rec || recorder.isRecording) return;
    if (lastAnalyzedUrlRef.current === rec.objectUrl) return;
    lastAnalyzedUrlRef.current = rec.objectUrl;
    const myGen = ++analyzeGenRef.current;
    setAnalyzing(true);
    setError(null);
    void api
      .analyzeVoiceSample(rec.wavBlob, "voice_sample.wav")
      .then((res) => {
        if (!mountedRef.current || analyzeGenRef.current !== myGen) return;
        setAnalysis(res);
        if (res.voiced_ratio >= 0.05) {
          manualPitchRef.current = false;
          setBaselineF0(Math.round(res.baseline_f0_hz));
          setVocalType(res.vocal_type);
        }
      })
      .catch((err: unknown) => {
        if (!mountedRef.current || analyzeGenRef.current !== myGen) return;
        setError(err instanceof Error ? err.message : "Could not analyze voice sample");
      })
      .finally(() => {
        if (mountedRef.current && analyzeGenRef.current === myGen) setAnalyzing(false);
      });
  }, [sourceMode, recorder.isRecording, recorder.recording]);

  const cancelPendingAnalysis = () => {
    analyzeGenRef.current += 1;
    setAnalyzing(false);
    setAnalysis(null);
  };

  const handleSourceModeChange = (next: VoiceSourceMode) => {
    if (next === sourceMode || submitting) return;
    if (recorder.isRecording) {
      recorder.reset();
    }
    lastAnalyzedUrlRef.current = null;
    cancelPendingAnalysis();
    setSourceMode(next);
    setError(null);
  };

  const handleSourceKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const next: VoiceSourceMode = sourceMode === "record" ? "upload" : "record";
      handleSourceModeChange(next);
      const buttons = e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="radio"]');
      buttons?.[next === "record" ? 0 : 1]?.focus();
    }
  };

  const handleUploadedSampleChange = async (file: File | null) => {
    setUploadedSample(file);
    cancelPendingAnalysis();
    if (!file) return;
    const myGen = ++analyzeGenRef.current;
    setAnalyzing(true);
    setError(null);
    try {
      const res = await api.analyzeVoiceSample(file, file.name);
      if (!mountedRef.current || analyzeGenRef.current !== myGen) return;
      setAnalysis(res);
      if (res.voiced_ratio >= 0.05) {
        manualPitchRef.current = false;
        setBaselineF0(Math.round(res.baseline_f0_hz));
        setVocalType(res.vocal_type);
      }
    } catch (err) {
      if (!mountedRef.current || analyzeGenRef.current !== myGen) return;
      setUploadedSample(null);
      if (sampleInputRef.current) sampleInputRef.current.value = "";
      setError(err instanceof Error ? err.message : "Could not analyze voice sample");
    } finally {
      if (mountedRef.current && analyzeGenRef.current === myGen) setAnalyzing(false);
    }
  };

  const handleVocalTypeChange = (next: VocalType) => {
    manualPitchRef.current = true;
    setVocalType(next);
    setBaselineF0(VOCAL_TYPE_F0[next]);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting || recorder.isRecording || analyzing || !name.trim()) return;
    setSubmitting(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("name", name.trim());
      fd.append("vocal_type", vocalType);
      if (Number.isFinite(baselineF0) && baselineF0 >= 60 && baselineF0 <= 600) {
        fd.append("baseline_f0_hz", String(baselineF0));
      }
      fd.append("color", color);
      fd.append("default_index_rate", String(indexRate));
      fd.append("default_protect", String(protect));
      fd.append("default_rms_mix_rate", String(rmsMixRate));
      if (!manualPitchRef.current && !analysis) {
        fd.append("auto_detect_pitch", "true");
      }
      if (sourceMode === "record" && recorder.recording) {
        fd.append("sample_file", recorder.recording.wavBlob, "voice_sample.wav");
      } else if (sourceMode === "upload") {
        if (uploadedSample) fd.append("sample_file", uploadedSample, uploadedSample.name);
        if (pthFile) fd.append("pth_file", pthFile);
        if (indexFile) fd.append("index_file", indexFile);
      }

      const created = await api.createVoice(fd);
      if (!mountedRef.current) return;
      setVoices((prev) => [...prev, created]);
      setColor((prev) => COLOR_SWATCHES[(COLOR_SWATCHES.indexOf(prev) + 1) % COLOR_SWATCHES.length]);
      setName("");
      setPthFile(null);
      setIndexFile(null);
      setUploadedSample(null);
      manualPitchRef.current = false;
      cancelPendingAnalysis();
      lastAnalyzedUrlRef.current = null;
      if (sampleInputRef.current) sampleInputRef.current.value = "";
      if (pthInputRef.current) pthInputRef.current.value = "";
      if (indexInputRef.current) indexInputRef.current.value = "";
      recorder.reset();
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : "Could not save voice profile");
      }
    } finally {
      if (mountedRef.current) setSubmitting(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteVoice(id);
      if (mountedRef.current) {
        setVoices((prev) => prev.filter((v) => v.id !== id));
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : "Could not delete voice");
      }
    }
  };

  const meterPct = Math.max(0, Math.min(100, ((recorder.rmsDbfs + 60) / 60) * 100));
  const clipping = recorder.isClipping;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Voice List */}
      <div className="lg:col-span-7 space-y-4">
        <div className="flex items-center justify-between">
          <h1 className="text-xl font-semibold tracking-tight">{t.voices}</h1>
          <span className="text-xs font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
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
              <div key={v.id} className="vs-card p-4 space-y-3">
                <div className="flex items-center justify-between gap-4">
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
                      <div className="text-xs font-mono tabular-nums mt-0.5" style={{ color: "var(--ink-muted)" }}>
                        {t[VOCAL_TYPE_KEYS[v.vocal_type]]} · {Math.round(v.baseline_f0_hz)} Hz ·{" "}
                        {v.has_sample && v.sample_duration_sec
                          ? `${t.sampleSavedLabel} ${v.sample_duration_sec.toFixed(1)}s`
                          : v.has_pth
                            ? ".pth ready"
                            : t.noPthLabel}
                        {v.has_pth && v.has_sample && health !== null && !health.mock_ai ? " · .pth" : ""}
                        {v.has_sample && v.sample_duration_sec && !v.has_pth && health !== null && !health.mock_ai ? ` · ${t.noPthLabel}` : ""}
                        {v.has_index ? " + .index" : ""}
                      </div>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void handleDelete(v.id)}
                    aria-label={`Delete ${v.name}`}
                    className="p-2 rounded-lg hover:opacity-80 shrink-0 cursor-pointer"
                    style={{ color: "var(--ink-muted)" }}
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>

                {v.has_sample && v.sample_audio_url && (
                  <StudioAudioPlayer
                    variant="compact"
                    preload="none"
                    src={v.sample_audio_url}
                    title={v.name}
                    ariaLabel={`${v.name} — ${t.playerSamplePreview}`}
                    t={t}
                  />
                )}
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
            role="alert"
            className="text-xs p-3 rounded-lg"
            style={{
              backgroundColor: "color-mix(in srgb, var(--danger) 14%, transparent)",
              color: "var(--danger)",
            }}
          >
            {error}
          </div>
        )}

        <fieldset disabled={submitting} className="space-y-4 min-w-0">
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

        {/* Source Switcher: Record Live | Upload Files */}
        <div className="space-y-3">
          <div
            role="radiogroup"
            aria-label="Voice sample source"
            className="grid grid-cols-2 gap-1 p-1 rounded-full"
            style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
          >
            <button
              type="button"
              role="radio"
              aria-checked={sourceMode === "record"}
              tabIndex={sourceMode === "record" ? 0 : -1}
              onClick={() => handleSourceModeChange("record")}
              onKeyDown={handleSourceKeyDown}
              className="vs-press min-w-0 px-2.5 sm:px-3 py-1.5 rounded-full text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer"
              style={{
                backgroundColor: sourceMode === "record" ? "var(--card)" : "transparent",
                color: sourceMode === "record" ? "var(--ink-primary)" : "var(--ink-muted)",
                boxShadow: sourceMode === "record" ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
              }}
            >
              <Mic className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">{t.voiceSourceRecord}</span>
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={sourceMode === "upload"}
              tabIndex={sourceMode === "upload" ? 0 : -1}
              onClick={() => handleSourceModeChange("upload")}
              onKeyDown={handleSourceKeyDown}
              className="vs-press min-w-0 px-2.5 sm:px-3 py-1.5 rounded-full text-xs font-semibold inline-flex items-center justify-center gap-1.5 cursor-pointer"
              style={{
                backgroundColor: sourceMode === "upload" ? "var(--card)" : "transparent",
                color: sourceMode === "upload" ? "var(--ink-primary)" : "var(--ink-muted)",
                boxShadow: sourceMode === "upload" ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
              }}
            >
              <Upload className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">{t.voiceSourceUpload}</span>
            </button>
          </div>

          {sourceMode === "record" ? (
            <div className="vs-well p-3.5 space-y-3">
              <p className="text-xs leading-relaxed" style={{ color: "var(--ink-secondary)" }}>
                {t.voiceRecordHint}
              </p>

              <div className="flex flex-wrap items-center gap-2">
                {!recorder.isRecording ? (
                  <button
                    type="button"
                    onClick={() => {
                      lastAnalyzedUrlRef.current = null;
                      cancelPendingAnalysis();
                      notifyAudioPlay("voice-recorder");
                      void recorder.start();
                    }}
                    className="vs-btn-primary px-4 py-2 text-xs inline-flex items-center gap-1.5 cursor-pointer"
                  >
                    <Mic className="w-3.5 h-3.5" />
                    {recorder.recording ? t.retakeBtn : t.recordVoiceBtn}
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void recorder.stop()}
                    className="vs-press px-4 py-2 rounded-full text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer"
                    style={{ backgroundColor: "var(--danger)", color: "var(--danger-ink)" }}
                  >
                    <Square className="w-3 h-3 fill-current" />
                    {t.stopRecordBtn}
                  </button>
                )}

                {recorder.recording && !recorder.isRecording && (
                  <button
                    type="button"
                    onClick={() => {
                      lastAnalyzedUrlRef.current = null;
                      cancelPendingAnalysis();
                      recorder.reset();
                    }}
                    className="vs-btn-secondary px-3 py-2 text-xs font-medium inline-flex items-center gap-1 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    {t.clearBtn}
                  </button>
                )}

                <span className="ml-auto text-xs font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
                  {recorder.isRecording
                    ? `${t.recordingInProgress} ${formatTimePrecise(recorder.durationSec)}`
                    : recorder.recording
                      ? formatTimePrecise(recorder.recording.durationSec)
                      : "48 kHz WAV"}
                </span>
              </div>

              {recorder.isRecording && (
                <div className="space-y-1.5">
                  <div
                    role="meter"
                    aria-label="Microphone input level"
                    aria-valuemin={-60}
                    aria-valuemax={0}
                    aria-valuenow={Math.round(recorder.rmsDbfs)}
                    aria-valuetext={`${Math.round(recorder.rmsDbfs)} dBFS`}
                    className="h-2 w-full rounded-full overflow-hidden"
                    style={{ backgroundColor: "var(--card)" }}
                  >
                    <div
                      className="h-full rounded-full transition-all duration-75"
                      style={{
                        width: `${meterPct}%`,
                        backgroundColor: clipping ? "var(--danger)" : "var(--accent)",
                      }}
                    />
                  </div>
                  {clipping && (
                    <p className="text-[11px] flex items-center gap-1" style={{ color: "var(--danger)" }}>
                      <AlertTriangle className="w-3 h-3 shrink-0" />
                      {t.micClipWarning}
                    </p>
                  )}
                </div>
              )}

              {recorder.recording && !recorder.isRecording && (
                <StudioAudioPlayer
                  variant="compact"
                  src={recorder.recording.objectUrl}
                  title={name.trim() || t.sampleSavedLabel}
                  ariaLabel={t.playerRecordedSamplePreview}
                  t={t}
                />
              )}

              {recorder.error && (
                <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
                  {recorder.error}
                </p>
              )}
            </div>
          ) : (
            <div className="space-y-2.5">
              <label className="block space-y-1">
                <span className="text-xs font-medium flex items-center gap-1.5" style={{ color: "var(--ink-secondary)" }}>
                  <Mic className="w-3.5 h-3.5" />
                  {t.sampleAudioOptional}
                </span>
                <input
                  ref={sampleInputRef}
                  type="file"
                  accept=".wav,.mp3,.m4a,.ogg,.flac,.aac,.webm"
                  onChange={(e) => void handleUploadedSampleChange(e.target.files?.[0] ?? null)}
                  className="w-full vs-input px-3 py-2 text-xs"
                />
              </label>

              <label className="block space-y-1">
                <span className="text-xs font-medium flex items-center gap-1.5" style={{ color: "var(--ink-secondary)" }}>
                  <Upload className="w-3.5 h-3.5" />
                  {t.pthWeights}
                  {health?.mock_ai ? ` — ${t.optionalInMock}` : ""}
                </span>
                <input
                  ref={pthInputRef}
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
                  ref={indexInputRef}
                  type="file"
                  accept=".index"
                  onChange={(e) => setIndexFile(e.target.files?.[0] ?? null)}
                  className="w-full vs-input px-3 py-2 text-xs"
                />
              </label>
            </div>
          )}

          {analyzing && (
            <StudioProgressBar
              compact
              indeterminate
              stageTitle={t.analyzingSampleLabel}
              resetKey="voice-analyze"
              t={t}
            />
          )}
          {!analyzing && analysis && (
            analysis.voiced_ratio >= 0.05 ? (
              <p className="text-xs font-mono tabular-nums" style={{ color: "var(--accent)" }}>
                {t.detectedPitchPrefix}: {Math.round(analysis.baseline_f0_hz)} Hz ·{" "}
                {t[VOCAL_TYPE_KEYS[analysis.vocal_type]]} ({analysis.duration_sec.toFixed(1)}s)
              </p>
            ) : (
              <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.noClearPitchHint} ({analysis.duration_sec.toFixed(1)}s)
              </p>
            )
          )}
        </div>

        {/* Progressive disclosure: keep secondary tuning/RVC knobs 1 click away */}
        <details
          ref={detailsRef}
          className="vs-well p-3.5 group"
          onInvalidCapture={() => {
            if (detailsRef.current) detailsRef.current.open = true;
          }}
        >
          <summary className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs font-medium cursor-pointer list-none select-none rounded-lg">
            <span style={{ color: "var(--ink-secondary)" }}>{t.voiceFineTuneToggle}</span>
            <span className="inline-flex items-center gap-2 shrink-0">
              <span
                className="w-2.5 h-2.5 rounded-full shrink-0"
                style={{ backgroundColor: color }}
                aria-hidden="true"
              />
              <span className="font-mono tabular-nums whitespace-nowrap" style={{ color: "var(--ink-muted)" }}>
                {t[VOCAL_TYPE_KEYS[vocalType]]} · {Math.round(baselineF0)} Hz
              </span>
              <ChevronDown className="w-3.5 h-3.5 shrink-0 transition-transform duration-150 group-open:rotate-180" style={{ color: "var(--ink-muted)" }} />
            </span>
          </summary>

          <div className="space-y-4 pt-4">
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
                  onChange={(e) => {
                    manualPitchRef.current = true;
                    setBaselineF0(Number(e.target.value));
                  }}
                  className="w-full vs-input px-3 py-2 text-sm font-mono tabular-nums"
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
                    className="w-7 h-7 rounded-full transition-transform cursor-pointer"
                    style={{
                      backgroundColor: hex,
                      transform: color === hex ? "scale(1.15)" : "scale(1)",
                      boxShadow: color === hex ? "0 0 0 2px var(--card), 0 0 0 4px var(--accent)" : "none",
                    }}
                  />
                ))}
              </div>
            </div>

            {/* Saved RVC Defaults */}
            <div className="grid grid-cols-3 gap-2.5 text-xs pt-1">
              <label className="space-y-1.5">
                <span className="font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
                  Index {indexRate.toFixed(2)}
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={indexRate}
                  onChange={(e) => setIndexRate(Number(e.target.value))}
                  className="vs-range"
                />
              </label>
              <label className="space-y-1.5">
                <span className="font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
                  Protect {protect.toFixed(2)}
                </span>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.01}
                  value={protect}
                  onChange={(e) => setProtect(Number(e.target.value))}
                  className="vs-range"
                />
              </label>
              <label className="space-y-1.5">
                <span className="font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
                  RMS {rmsMixRate.toFixed(2)}
                </span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={rmsMixRate}
                  onChange={(e) => setRmsMixRate(Number(e.target.value))}
                  className="vs-range"
                />
              </label>
            </div>
          </div>
        </details>

        {submitting && (
          <StudioProgressBar
            compact
            indeterminate
            stageTitle={t.savingVoiceProgress}
            resetKey="voice-save"
            t={t}
          />
        )}

        <button
          type="submit"
          disabled={submitting || recorder.isRecording || analyzing || !name.trim()}
          className="w-full vs-btn-primary py-2.5 px-4 text-sm cursor-pointer"
        >
          {submitting ? t.saving : t.addVoice}
        </button>
        </fieldset>
      </form>
    </div>
  );
}
