import { Loader2, Music2, Sparkles, UploadCloud } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ApiError, api } from "../../api/client";
import { isActiveJobStatus, useJobs } from "../../jobs";
import type { EnhanceInputType, KaraokeJobResult, ScaleMode, VocalStyle } from "../../types";
import { ActiveJobRow } from "../ActiveJobsBanner";
import { StudioAudioPlayer } from "../StudioAudioPlayer";
import { ResultExportStep } from "./ResultExportStep";
import { FineTuneDisclosure, VOCAL_STYLE_PRESETS, VocalStylePicker } from "./StudioControls";

interface EnhanceFileFlowProps {
  isActive?: boolean;
  t: Record<string, string>;
}

const ENHANCE_JOB_STORAGE_KEY = "vs-enhance-file-job";

export function EnhanceFileFlow({ isActive = true, t }: EnhanceFileFlowProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const {
    activeJobs,
    jobsById,
    cancellingIds,
    trackJob,
    refreshActiveJobs,
    cancelJob,
    beginClientUpload,
  } = useJobs();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const previewAudioRef = useRef<HTMLAudioElement | null>(null);
  const submitGenRef = useRef(0);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const hydratedJobIdRef = useRef<string | null>(null);
  const manualSelectionRef = useRef(false);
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
  const [jobId, setJobId] = useState<string | null>(() =>
    window.sessionStorage.getItem(ENHANCE_JOB_STORAGE_KEY)
  );
  const [showResult, setShowResult] = useState<boolean>(() =>
    Boolean(window.sessionStorage.getItem(ENHANCE_JOB_STORAGE_KEY))
  );

  const job = jobId ? jobsById[jobId] ?? null : null;

  useEffect(() => {
    const paramTab = searchParams.get("tab");
    const paramJob = searchParams.get("job");
    if (paramTab === "upload" && paramJob) {
      manualSelectionRef.current = true;
      if (paramJob !== jobId) {
        window.sessionStorage.setItem(ENHANCE_JOB_STORAGE_KEY, paramJob);
        hydratedJobIdRef.current = null;
        setJobId(paramJob);
      }
      setShowResult(true);
      setSearchParams({ tab: "upload" }, { replace: true });
    }
  }, [jobId, searchParams, setSearchParams]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      submitGenRef.current += 1;
      uploadAbortRef.current?.abort();
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (searchParams.get("job") || manualSelectionRef.current) return;
    const activeEnh = activeJobs.find((j) => j.job_type === "enhance_file");
    if (!activeEnh) return;
    const current = jobId ? jobsById[jobId] : undefined;
    if (!jobId || !current || !isActiveJobStatus(current.status)) {
      if (jobId !== activeEnh.id) {
        window.sessionStorage.setItem(ENHANCE_JOB_STORAGE_KEY, activeEnh.id);
        hydratedJobIdRef.current = activeEnh.id;
        setJobId(activeEnh.id);
        setShowResult(true);
      }
    }
  }, [activeJobs, jobId, jobsById, searchParams]);

  useEffect(() => {
    if (!jobId) return undefined;
    if (hydratedJobIdRef.current === jobId) return undefined;
    if (jobsById[jobId]) {
      hydratedJobIdRef.current = jobId;
      return undefined;
    }
    let cancelled = false;
    void api
      .getJobStatus(jobId)
      .then((fetched) => {
        if (cancelled) return;
        hydratedJobIdRef.current = fetched.id;
        trackJob(fetched);
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 404) {
          window.sessionStorage.removeItem(ENHANCE_JOB_STORAGE_KEY);
          hydratedJobIdRef.current = null;
          setJobId(null);
          setShowResult(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [jobId, jobsById, trackJob]);

  const handleSelectFile = (selected: File) => {
    if (submitting) return;
    submitGenRef.current += 1;
    manualSelectionRef.current = true;
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
    }
    const url = URL.createObjectURL(selected);
    objectUrlRef.current = url;
    setFile(selected);
    setPreviewUrl(url);
    window.sessionStorage.removeItem(ENHANCE_JOB_STORAGE_KEY);
    hydratedJobIdRef.current = null;
    setJobId(null);
    setShowResult(false);
    setError(null);
  };

  const handleSubmit = async () => {
    if (!file || submitting) return;
    submitGenRef.current += 1;
    const mySubmitGen = submitGenRef.current;
    setSubmitting(true);
    setError(null);
    const controller = new AbortController();
    uploadAbortRef.current = controller;
    const endUpload = beginClientUpload(file.name, "/karaoke", controller);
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

      const submitted = await api.enhanceExistingFile(fd, controller.signal);
      if (!mountedRef.current || submitGenRef.current !== mySubmitGen) return;
      manualSelectionRef.current = false;
      const id = submitted.job_id || submitted.id;
      window.sessionStorage.setItem(ENHANCE_JOB_STORAGE_KEY, id);
      hydratedJobIdRef.current = id;
      trackJob(submitted);
      setJobId(id);
      setShowResult(true);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        void refreshActiveJobs();
      } else if (mountedRef.current && submitGenRef.current === mySubmitGen) {
        setError(err instanceof Error ? err.message : "Failed to submit recording for enhancement.");
      }
    } finally {
      endUpload();
      if (uploadAbortRef.current === controller) uploadAbortRef.current = null;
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

  const otherActiveEnhanceJobs = activeJobs.filter(
    (j) => j.job_type === "enhance_file" && !(showResult && jobId === j.id)
  );
  const activeEnhanceStrip =
    otherActiveEnhanceJobs.length > 0 ? (
      <div className="space-y-2 mb-4">
        {otherActiveEnhanceJobs.map((j) => (
          <ActiveJobRow
            key={j.id}
            job={j}
            cancelling={Boolean(cancellingIds[j.id])}
            onView={() => {
              manualSelectionRef.current = true;
              window.sessionStorage.setItem(ENHANCE_JOB_STORAGE_KEY, j.id);
              hydratedJobIdRef.current = j.id;
              setJobId(j.id);
              setShowResult(true);
            }}
            onCancel={() => void cancelJob(j.id).catch(() => {})}
            t={t}
          />
        ))}
      </div>
    ) : null;

  if (showResult && job) {
    return (
      <>
        {activeEnhanceStrip}
        <ResultExportStep
          job={job}
          isActive={isActive}
          rawLabel={t.original}
          onAdjustSettings={() => {
            manualSelectionRef.current = true;
            setShowResult(false);
            if (!file || !isActiveJobStatus(job.status)) {
              window.sessionStorage.removeItem(ENHANCE_JOB_STORAGE_KEY);
              hydratedJobIdRef.current = null;
              setJobId(null);
            }
          }}
          onCancel={
            isActiveJobStatus(job.status) ? () => void cancelJob(job.id).catch(() => {}) : undefined
          }
          cancelling={Boolean(cancellingIds[job.id])}
          t={t}
        />
      </>
    );
  }

  if (!file) {
    return (
      <>
        {activeEnhanceStrip}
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
      </>
    );
  }

  return (
    <>
      {activeEnhanceStrip}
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
    </>
  );
}
