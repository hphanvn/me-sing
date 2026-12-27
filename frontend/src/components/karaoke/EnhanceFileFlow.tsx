import { Loader2, Music2, Sparkles, UploadCloud } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import type { EnhanceInputType, JobStatus, KaraokeJobResult, ScaleMode, VocalStyle } from "../../types";
import { StudioAudioPlayer } from "../StudioAudioPlayer";
import { ResultExportStep } from "./ResultExportStep";
import { FineTuneDisclosure, VOCAL_STYLE_PRESETS, VocalStylePicker } from "./StudioControls";

interface EnhanceFileFlowProps {
  isActive?: boolean;
  t: Record<string, string>;
}

export function EnhanceFileFlow({ isActive = true, t }: EnhanceFileFlowProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const pollGenRef = useRef(0);
  const submitGenRef = useRef(0);
  const mountedRef = useRef(true);
  const objectUrlRef = useRef<string | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const [inputType, setInputType] = useState<EnhanceInputType>("auto");
  const [vocalStyle, setVocalStyle] = useState<VocalStyle>("natural");
  const [keyOverride, setKeyOverride] = useState<string>("");
  const [scaleOverride, setScaleOverride] = useState<"" | ScaleMode>("");
  const [correctionStrength, setCorrectionStrength] = useState(0.7);
  const [reverbAmount, setReverbAmount] = useState(0.25);
  const [cleanupStrength, setCleanupStrength] = useState(0.5);
  const [vocalGainDb, setVocalGainDb] = useState(0);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [showResult, setShowResult] = useState(false);

  const stopPolling = useCallback(() => {
    pollGenRef.current += 1;
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      submitGenRef.current += 1;
      stopPolling();
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
    };
  }, [stopPolling]);

  const startPollingJob = useCallback(
    (jobId: string) => {
      if (!mountedRef.current) return;
      stopPolling();
      const myGen = pollGenRef.current;
      let transientErrors = 0;

      const scheduleNext = () => {
        pollTimerRef.current = window.setTimeout(() => {
          void pollOnce();
        }, 650);
      };

      const pollOnce = async () => {
        if (!mountedRef.current || pollGenRef.current !== myGen) return;
        try {
          const latest = await api.getJobStatus(jobId);
          if (!mountedRef.current || pollGenRef.current !== myGen) return;
          transientErrors = 0;
          setJob(latest);
          if (latest.status === "done" || latest.status === "error") {
            stopPolling();
            return;
          }
          scheduleNext();
        } catch (err) {
          if (!mountedRef.current || pollGenRef.current !== myGen) return;
          transientErrors += 1;
          if (transientErrors < 3) {
            scheduleNext();
            return;
          }
          stopPolling();
          const msg = err instanceof Error ? err.message : "Lost connection while polling job status.";
          setError(msg);
          setJob((prev) =>
            prev && prev.status !== "done"
              ? { ...prev, status: "error", stage: "error", error_message: msg }
              : prev
          );
        }
      };

      void pollOnce();
    },
    [stopPolling]
  );

  const handleSelectFile = (selected: File) => {
    if (submitting) return;
    submitGenRef.current += 1;
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
    }
    const url = URL.createObjectURL(selected);
    objectUrlRef.current = url;
    setFile(selected);
    setPreviewUrl(url);
    stopPolling();
    setJob(null);
    setShowResult(false);
    setError(null);
  };

  const handleSubmit = async () => {
    if (!file || submitting) return;
    submitGenRef.current += 1;
    const mySubmitGen = submitGenRef.current;
    setSubmitting(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      fd.append("input_type", inputType);
      fd.append("vocal_style", vocalStyle);
      if (keyOverride) fd.append("key_override", keyOverride);
      if (scaleOverride) fd.append("scale_override", scaleOverride);
      fd.append("correction_strength", String(correctionStrength));
      fd.append("reverb_amount", String(reverbAmount));
      fd.append("vocal_gain_db", inputType === "vocal_only" ? "0" : String(vocalGainDb));
      fd.append("background_cleanup_strength", String(cleanupStrength));

      const submitted = await api.enhanceExistingFile(fd);
      if (!mountedRef.current || submitGenRef.current !== mySubmitGen) return;
      setJob(submitted);
      setShowResult(true);
      startPollingJob(submitted.job_id || submitted.id);
    } catch (err) {
      if (mountedRef.current && submitGenRef.current === mySubmitGen) {
        setError(err instanceof Error ? err.message : "Failed to submit recording for enhancement.");
      }
    } finally {
      if (mountedRef.current && submitGenRef.current === mySubmitGen) {
        setSubmitting(false);
      }
    }
  };

  const handleResetPreset = () => {
    const preset = VOCAL_STYLE_PRESETS.find((p) => p.id === vocalStyle) ?? VOCAL_STYLE_PRESETS[0];
    setCorrectionStrength(preset.defaultStrength);
    setReverbAmount(preset.defaultReverb);
    setCleanupStrength(0.5);
    setVocalGainDb(0);
    setKeyOverride("");
    setScaleOverride("");
  };

  const doneResult =
    job?.status === "done" ? (job.result as unknown as KaraokeJobResult | null) : null;

  const inputTypeOptions: { value: EnhanceInputType; label: string }[] = [
    { value: "auto", label: t.inputTypeAuto },
    { value: "vocal_only", label: t.inputTypeVocalOnly },
    { value: "mixed_with_music", label: t.inputTypeMixed },
  ];

  const hiddenInput = (
    <input
      ref={fileInputRef}
      type="file"
      disabled={submitting}
      accept=".m4a,.mp3,.wav,.ogg,.flac,.aac,.webm,audio/*"
      className="hidden"
      onChange={(e) => {
        const picked = e.target.files?.[0];
        if (picked && !submitting) handleSelectFile(picked);
        e.target.value = "";
      }}
    />
  );

  useEffect(() => {
    if (!isActive) {
      previewAudioRef.current?.pause();
    }
  }, [isActive]);

  if (showResult && job) {
    return (
      <ResultExportStep
        job={job}
        isActive={isActive}
        rawLabel={t.original}
        onAdjustSettings={() => setShowResult(false)}
        t={t}
      />
    );
  }

  if (!file) {
    return (
      <section
        onDragOver={(e) => {
          e.preventDefault();
          if (!submitting) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const dropped = e.dataTransfer.files?.[0];
          if (dropped && !submitting) handleSelectFile(dropped);
        }}
        className="vs-card p-8 sm:p-12 text-center space-y-4 transition-colors"
        style={{
          borderStyle: "dashed",
          borderColor: dragOver ? "var(--accent)" : "var(--border-strong)",
          backgroundColor: dragOver ? "var(--accent-soft)" : "var(--card)",
        }}
      >
        <div className="space-y-1.5 max-w-md mx-auto">
          <h2 className="text-lg sm:text-xl font-semibold">{t.enhanceDropTitle}</h2>
          <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
            {t.enhanceDropHint}
          </p>
        </div>
        {hiddenInput}
        <button
          type="button"
          disabled={submitting}
          onClick={() => fileInputRef.current?.click()}
          className="vs-btn-primary px-5 py-2.5 text-sm inline-flex items-center gap-2 cursor-pointer"
        >
          <UploadCloud className="w-4 h-4" />
          {t.chooseFile}
        </button>
      </section>
    );
  }

  return (
    <section className="vs-card p-6 sm:p-7 space-y-6">
      {hiddenInput}

      {/* Compact loaded file bar with inline audio preview */}
      <div className="space-y-3 pb-5 border-b" style={{ borderColor: "var(--border-hairline)" }}>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <span
              className="w-9 h-9 rounded-lg flex items-center justify-center shrink-0"
              style={{ backgroundColor: "var(--surface-soft)", color: "var(--accent)" }}
            >
              <Music2 className="w-4 h-4" />
            </span>
            <div className="min-w-0">
              <p className="text-sm font-semibold truncate">{file.name}</p>
              <p className="text-xs font-mono tabular-nums" style={{ color: "var(--ink-muted)" }}>
                {(file.size / (1024 * 1024)).toFixed(2)} MB
                {doneResult?.metrics.detected_key
                  ? ` · ${doneResult.metrics.detected_key} ${doneResult.metrics.detected_scale} (${doneResult.metrics.tuning_offset_cents >= 0 ? "+" : ""}${doneResult.metrics.tuning_offset_cents}¢)`
                  : ""}
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={submitting}
            onClick={() => fileInputRef.current?.click()}
            className="vs-btn-secondary px-3.5 py-1.5 text-xs font-medium shrink-0 cursor-pointer"
          >
            {t.replaceFileBtn}
          </button>
        </div>

        {previewUrl && (
          <StudioAudioPlayer
            variant="compact"
            mediaRef={previewAudioRef}
            src={previewUrl}
            title={file?.name}
            showSpeed
            ariaLabel={file?.name ? `${t.playerPreviewRecording}: ${file.name}` : t.playerPreviewRecording}
            t={t}
          />
        )}
      </div>

      {/* Recording type segmented control */}
      <div className="space-y-2.5">
        <span className="block text-xs font-semibold" style={{ color: "var(--ink-secondary)" }}>
          {t.inputTypeLabel}
        </span>
        <div
          role="radiogroup"
          aria-label={t.inputTypeLabel}
          className="grid grid-cols-1 sm:grid-cols-3 gap-1 p-1 rounded-xl"
          style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
        >
          {inputTypeOptions.map((opt) => {
            const active = inputType === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => setInputType(opt.value)}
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
        onSelect={(preset) => {
          setVocalStyle(preset.id);
          setCorrectionStrength(preset.defaultStrength);
          setReverbAmount(preset.defaultReverb);
        }}
        t={t}
      />

      <FineTuneDisclosure
        idPrefix="enhance"
        vocalStyle={vocalStyle}
        correctionStrength={correctionStrength}
        reverbAmount={reverbAmount}
        vocalGainDb={vocalGainDb}
        cleanupStrength={cleanupStrength}
        keyOverride={keyOverride}
        scaleOverride={scaleOverride}
        allowAutoKeyScale
        showVocalGain={inputType !== "vocal_only"}
        onChangeCorrection={setCorrectionStrength}
        onChangeReverb={setReverbAmount}
        onChangeGainDb={setVocalGainDb}
        onChangeCleanup={setCleanupStrength}
        onChangeKey={setKeyOverride}
        onChangeScale={setScaleOverride}
        onResetPreset={handleResetPreset}
        t={t}
      />

      {error && (
        <p role="alert" className="text-xs font-medium" style={{ color: "var(--danger)" }}>
          {error}
        </p>
      )}

      <div className="flex justify-end pt-1">
        <button
          type="button"
          disabled={submitting}
          onClick={() => void handleSubmit()}
          className="vs-btn-primary px-6 py-2.5 text-sm inline-flex items-center gap-2 cursor-pointer"
        >
          {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
          {t.enhanceSubmitBtn}
        </button>
      </div>
    </section>
  );
}
