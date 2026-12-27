import { ArrowRight, Link2, Music, Pause, Play, Sparkles, Trash2, UploadCloud, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { PlayerTrack, PlayerTrackVariant } from "../audio";
import { useAudioPlayer } from "../audio";
import { VOCAL_STYLE_PRESETS } from "../components/karaoke/StudioControls";
import { RenderProgress } from "../components/RenderProgress";
import { StudioProgressBar } from "../components/StudioProgress";
import { isActiveJobStatus, useJobs } from "../jobs";
import type {
  EnhanceInputType,
  JobStage,
  ProjectSummary,
  RenderRecord,
  VocalStyle,
} from "../types";
import { formatTime } from "../types";

const STAGE_LABEL_KEYS: Record<JobStage, string> = {
  queued: "stageQueued",
  downloading: "stageDownloading",
  converting: "stageConverting",
  separating: "stageSeparating",
  dereverb: "stageDereverb",
  analyzing: "stageAnalyzing",
  sync_cleanup: "stageSyncCleanup",
  pitch_correction: "stagePitchCorrection",
  mixing: "stageMixing",
  studio_mix: "stageStudioMix",
  exporting: "stageExporting",
  done: "stageDone",
  error: "stageError",
  cancelled: "stageCancelled",
};

const INPUT_TYPE_OPTIONS: { id: EnhanceInputType; labelKey: string }[] = [
  { id: "auto", labelKey: "inputTypeAuto" },
  { id: "vocal_only", labelKey: "inputTypeVocalOnly" },
  { id: "mixed_with_music", labelKey: "inputTypeMixed" },
];

interface ProjectsPageProps {
  t: Record<string, string>;
}

function buildProjectTrack(p: ProjectSummary, t: Record<string, string>): PlayerTrack {
  const variants: PlayerTrackVariant[] = [];
  if (p.latest_render) {
    variants.push({
      id: "mix",
      label: t.sourceMix || "Mix",
      url: p.latest_render.audio_url,
      downloadUrl: p.latest_render.download_url,
    });
  }
  variants.push({
    id: "original",
    label: t.sourceOriginal || "Original",
    url: p.original_audio_url,
  });
  if (p.vocals_audio_url) {
    variants.push({
      id: "vocals",
      label: t.sourceVocals || "Vocals",
      url: p.vocals_audio_url,
    });
  }
  if (p.instrumental_audio_url) {
    variants.push({
      id: "instrumental",
      label: t.sourceInstrumental || "Instrumental",
      url: p.instrumental_audio_url,
    });
  }
  const activeVar = p.latest_render ? "mix" : "original";
  const defaultVariant = variants.find((v) => v.id === activeVar) ?? variants[0];
  return {
    id: p.id,
    projectId: p.id,
    title: p.name,
    subtitle: p.latest_render ? p.latest_render.label : t.sourceOriginal || "Original",
    url: defaultVariant.url,
    downloadUrl: defaultVariant.downloadUrl,
    durationSec: p.duration_sec,
    variants,
    activeVariantId: activeVar,
  };
}

export function ProjectsPage({ t }: ProjectsPageProps) {
  const navigate = useNavigate();
  const { currentTrack, isPlaying, playQueue, togglePlay, pruneTracks } = useAudioPlayer();
  const {
    activeJobs,
    clientUploads,
    jobsById,
    cancellingIds,
    trackJob,
    subscribeTerminal,
    refreshActiveJobs,
    cancelJob,
    dismissJob,
    getProjectActiveJob,
    beginClientUpload,
  } = useJobs();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mountedRef = useRef(true);
  const loadSeqRef = useRef(0);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const abortRetryTimerRef = useRef<number | null>(null);
  const initiatedJobIdsRef = useRef<Set<string>>(new Set());
  const projectsBusyRef = useRef({ activeJobs, clientUploads });
  projectsBusyRef.current = { activeJobs, clientUploads };
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [uploading, setUploading] = useState(false);
  const [importingYoutube, setImportingYoutube] = useState(false);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [quickEnhance, setQuickEnhance] = useState(false);
  const [vocalStyle, setVocalStyle] = useState<VocalStyle>("natural");
  const [inputType, setInputType] = useState<EnhanceInputType>("auto");
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadProjects = useCallback(async () => {
    const seq = ++loadSeqRef.current;
    const list = await api.listProjects();
    if (seq !== loadSeqRef.current) return;
    setProjects(list);
    for (const p of list) {
      if (p.active_job) trackJob(p.active_job);
    }
  }, [trackJob]);

  useEffect(() => {
    void loadProjects().catch((e) =>
      setError(e instanceof Error ? e.message : "Failed to load projects")
    );
  }, [loadProjects]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      uploadAbortRef.current?.abort();
      if (abortRetryTimerRef.current !== null) {
        window.clearTimeout(abortRetryTimerRef.current);
        abortRetryTimerRef.current = null;
      }
    };
  }, []);

  const scheduleAbortReconcile = useCallback(() => {
    const reconcile = () => {
      void refreshActiveJobs()
        .then(() => (mountedRef.current ? loadProjects() : undefined))
        .catch(() => {
          // Best-effort reconcile after aborted submit.
        });
    };
    reconcile();
    if (!mountedRef.current) return;
    if (abortRetryTimerRef.current !== null) {
      window.clearTimeout(abortRetryTimerRef.current);
    }
    abortRetryTimerRef.current = window.setTimeout(() => {
      abortRetryTimerRef.current = null;
      if (mountedRef.current) reconcile();
    }, 1500);
  }, [loadProjects, refreshActiveJobs]);

  useEffect(() => {
    return subscribeTerminal((evt) => {
      void loadProjects().catch((e) =>
        setError(e instanceof Error ? e.message : "Failed to refresh projects")
      );
      if (
        evt.status === "done" &&
        (evt.job_type === "separate" || evt.job_type === "import_youtube") &&
        initiatedJobIdsRef.current.has(evt.id)
      ) {
        initiatedJobIdsRef.current.delete(evt.id);
        const { activeJobs: curActive, clientUploads: curUploads } = projectsBusyRef.current;
        const hasOtherProjectsWork =
          curUploads.some((u) => u.route === "/projects") ||
          curActive.some(
            (j) =>
              j.id !== evt.id &&
              (j.job_type === "separate" || j.job_type === "import_youtube")
          );
        if (hasOtherProjectsWork) return;
        const createdRender = (evt.result as { render?: RenderRecord } | null)?.render;
        if (evt.auto_enhance) {
          navigate(`/projects/${evt.project_id}`, {
            state: {
              initialMode: "enhance",
              initialSource: createdRender ? "mix" : "original",
              initialRenderId: createdRender?.id ?? null,
            },
          });
        } else {
          navigate(`/projects/${evt.project_id}`);
        }
      } else if (evt.status === "error" || evt.status === "cancelled") {
        initiatedJobIdsRef.current.delete(evt.id);
      }
    });
  }, [loadProjects, navigate, subscribeTerminal]);

  const ingestJobs = useMemo(
    () =>
      Object.values(jobsById)
        .filter(
          (j) =>
            (j.job_type === "separate" || j.job_type === "import_youtube") &&
            (isActiveJobStatus(j.status) || j.status === "error" || j.status === "cancelled")
        )
        .sort((a, b) => (a.created_at < b.created_at ? 1 : -1)),
    [jobsById]
  );

  const handleUploadFile = async (file: File) => {
    if (uploading || importingYoutube) return;
    setUploading(true);
    setError(null);
    const enhanced = quickEnhance;
    const controller = new AbortController();
    uploadAbortRef.current = controller;
    const endUpload = beginClientUpload(file.name, "/projects", controller);
    try {
      const { project, job } = await api.uploadProject(file, {
        autoEnhance: enhanced,
        vocalStyle,
        inputType,
        signal: controller.signal,
      });
      initiatedJobIdsRef.current.add(job.id);
      loadSeqRef.current += 1;
      setProjects((prev) => [project, ...prev.filter((p) => p.id !== project.id)]);
      trackJob(job);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        scheduleAbortReconcile();
      } else {
        setError(err instanceof Error ? err.message : "Upload failed");
      }
    } finally {
      endUpload();
      if (uploadAbortRef.current === controller) uploadAbortRef.current = null;
      setUploading(false);
    }
  };

  const handleImportYoutube = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = youtubeUrl.trim();
    if (!trimmed || uploading || importingYoutube) return;
    setImportingYoutube(true);
    setError(null);
    const enhanced = quickEnhance;
    const controller = new AbortController();
    uploadAbortRef.current = controller;
    const endUpload = beginClientUpload(trimmed, "/projects", controller);
    try {
      const { project, job } = await api.importYoutubeProject(trimmed, {
        autoEnhance: enhanced,
        vocalStyle,
        inputType,
        signal: controller.signal,
      });
      setYoutubeUrl("");
      initiatedJobIdsRef.current.add(job.id);
      loadSeqRef.current += 1;
      setProjects((prev) => [project, ...prev.filter((p) => p.id !== project.id)]);
      trackJob(job);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        scheduleAbortReconcile();
      } else {
        setError(err instanceof Error ? err.message : "YouTube import failed");
      }
    } finally {
      endUpload();
      if (uploadAbortRef.current === controller) uploadAbortRef.current = null;
      setImportingYoutube(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteProject(id);
      for (const j of Object.values(jobsById)) {
        if (j.project_id === id) {
          initiatedJobIdsRef.current.delete(j.id);
          dismissJob(j.id);
        }
      }
      loadSeqRef.current += 1;
      setProjects((prev) => prev.filter((p) => p.id !== id));
      pruneTracks((tr) => tr.projectId === id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete project");
    }
  };

  const handleStyleKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      nextIdx = (idx + 1) % VOCAL_STYLE_PRESETS.length;
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      nextIdx = (idx - 1 + VOCAL_STYLE_PRESETS.length) % VOCAL_STYLE_PRESETS.length;
    }
    if (nextIdx >= 0) {
      e.preventDefault();
      setVocalStyle(VOCAL_STYLE_PRESETS[nextIdx].id);
      const buttons = e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="radio"]');
      buttons?.[nextIdx]?.focus();
    }
  };

  const handleModeKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const next = !quickEnhance;
      setQuickEnhance(next);
      const buttons = e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="radio"]');
      buttons?.[next ? 1 : 0]?.focus();
    }
  };

  return (
    <div className="space-y-6">
      {/* Inline Song Upload Dropzone + YouTube Link Import */}
      <section
        onDragOver={(e) => {
          e.preventDefault();
          if (!uploading && !importingYoutube) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          if (uploading || importingYoutube) return;
          const f = e.dataTransfer.files?.[0];
          if (f) void handleUploadFile(f);
        }}
        className="vs-card p-6 sm:p-8 text-center space-y-4 transition-colors"
        style={{
          borderStyle: "dashed",
          borderColor: dragOver ? "var(--accent)" : "var(--border-strong)",
        }}
      >
        <div className="space-y-1.5">
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight">{t.uploadSong}</h1>
          <p className="text-sm max-w-md mx-auto" style={{ color: "var(--ink-secondary)" }}>
            {t.dropAudio}
          </p>
        </div>

        {/* Mode toggle: Studio Cover | Quick Enhance */}
        <div className="max-w-md mx-auto space-y-3">
          <div
            role="radiogroup"
            aria-label="Upload mode"
            className="grid grid-cols-2 gap-1 p-1 rounded-full"
            style={{ backgroundColor: "var(--surface-soft)", border: "1px solid var(--border-hairline)" }}
          >
            <button
              type="button"
              role="radio"
              aria-checked={!quickEnhance}
              tabIndex={!quickEnhance ? 0 : -1}
              onClick={() => setQuickEnhance(false)}
              onKeyDown={handleModeKeyDown}
              className="vs-press min-w-0 px-2.5 sm:px-3 py-1.5 rounded-full text-xs font-semibold cursor-pointer inline-flex items-center justify-center whitespace-nowrap"
              style={{
                backgroundColor: !quickEnhance ? "var(--card)" : "transparent",
                color: !quickEnhance ? "var(--ink-primary)" : "var(--ink-muted)",
                boxShadow: !quickEnhance ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
              }}
            >
              <span className="truncate">{t.uploadModeCover}</span>
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={quickEnhance}
              tabIndex={quickEnhance ? 0 : -1}
              onClick={() => setQuickEnhance(true)}
              onKeyDown={handleModeKeyDown}
              className="vs-press min-w-0 px-2.5 sm:px-3 py-1.5 rounded-full text-xs font-semibold cursor-pointer inline-flex items-center justify-center gap-1.5 whitespace-nowrap"
              style={{
                backgroundColor: quickEnhance ? "var(--card)" : "transparent",
                color: quickEnhance ? "var(--accent)" : "var(--ink-muted)",
                boxShadow: quickEnhance ? "0 1px 2px rgba(0, 0, 0, 0.08)" : "none",
              }}
            >
              <Sparkles className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">{t.uploadModeEnhanceShort || t.uploadModeEnhance}</span>
            </button>
          </div>

          {quickEnhance && (
            <div className="space-y-3 pt-1">
              <p className="text-xs" style={{ color: "var(--ink-muted)" }}>
                {t.quickEnhanceHint}
              </p>
              <div
                className="flex flex-wrap items-center justify-center gap-1.5"
                role="radiogroup"
                aria-label={t.vocalStyleLabel}
              >
                {VOCAL_STYLE_PRESETS.map((preset, idx) => {
                  const active = vocalStyle === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      tabIndex={active ? 0 : -1}
                      onClick={() => setVocalStyle(preset.id)}
                      onKeyDown={(e) => handleStyleKeyDown(e, idx)}
                      className="vs-press px-3 py-1 rounded-full text-xs font-medium cursor-pointer"
                      style={{
                        backgroundColor: active ? "var(--accent-soft)" : "var(--surface-soft)",
                        color: active ? "var(--accent)" : "var(--ink-secondary)",
                        border: `1px solid ${active ? "var(--accent)" : "var(--border-hairline)"}`,
                      }}
                    >
                      {t[preset.labelKey]}
                    </button>
                  );
                })}
              </div>
              <div className="flex items-center justify-center gap-2">
                <label
                  htmlFor="quick-enhance-input-type"
                  className="text-xs font-medium shrink-0"
                  style={{ color: "var(--ink-secondary)" }}
                >
                  {t.inputTypeLabel}
                </label>
                <select
                  id="quick-enhance-input-type"
                  value={inputType}
                  onChange={(e) => setInputType(e.target.value as EnhanceInputType)}
                  className="vs-input px-2.5 py-1.5 text-xs font-medium max-w-[220px]"
                >
                  {INPUT_TYPE_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {t[opt.labelKey]}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".mp3,.wav,.flac,.m4a,.ogg"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleUploadFile(f);
            e.target.value = "";
          }}
        />
        <button
          type="button"
          disabled={uploading || importingYoutube}
          onClick={() => fileInputRef.current?.click()}
          className="vs-btn-primary px-6 py-2.5 text-sm inline-flex items-center gap-2 cursor-pointer"
        >
          {quickEnhance ? <Sparkles className="w-4 h-4" /> : <UploadCloud className="w-4 h-4" />}
          {uploading
            ? t.uploading
            : quickEnhance
              ? t.chooseFileQuickEnhance
              : t.chooseFile}
        </button>

        {/* Subtle divider + YouTube link import */}
        <div className="max-w-lg mx-auto pt-3 space-y-3">
          <div className="flex items-center gap-3">
            <div className="h-px flex-1" style={{ backgroundColor: "var(--border-hairline)" }} />
            <span className="text-xs" style={{ color: "var(--ink-muted)" }}>
              {t.orImportYoutube}
            </span>
            <div className="h-px flex-1" style={{ backgroundColor: "var(--border-hairline)" }} />
          </div>

          <form onSubmit={handleImportYoutube} className="flex flex-col sm:flex-row gap-2">
            <div className="relative flex-1">
              <Link2
                className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                style={{ color: "var(--ink-muted)" }}
              />
              <input
                type="url"
                value={youtubeUrl}
                onChange={(e) => setYoutubeUrl(e.target.value)}
                placeholder={t.youtubePlaceholder}
                aria-label="YouTube video URL"
                className="w-full vs-input pl-9 pr-3 py-2 text-sm"
              />
            </div>
            <button
              type="submit"
              disabled={importingYoutube || uploading || !youtubeUrl.trim()}
              className="vs-btn-secondary px-5 py-2 text-sm font-medium whitespace-nowrap cursor-pointer"
            >
              {importingYoutube ? t.importingYoutube : t.importYoutube}
            </button>
          </form>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="vs-card p-4 text-sm"
          style={{
            borderColor: "var(--danger)",
            color: "var(--danger)",
          }}
        >
          {error}
        </div>
      )}

      {(uploading || importingYoutube) && (
        <StudioProgressBar
          compact
          indeterminate
          stageTitle={importingYoutube ? t.progressYoutubeConnecting : t.progressUploadingTitle}
          resetKey={importingYoutube ? "yt-connect" : "file-upload"}
          onCancel={() => uploadAbortRef.current?.abort()}
          t={t}
        />
      )}

      {ingestJobs.map((j) => (
        <RenderProgress
          key={j.id}
          job={j}
          autoEnhance={Boolean(j.auto_enhance)}
          onCancel={
            isActiveJobStatus(j.status) ? () => void cancelJob(j.id).catch(() => {}) : undefined
          }
          cancelling={Boolean(cancellingIds[j.id])}
          t={t}
          onDismiss={() => {
            initiatedJobIdsRef.current.delete(j.id);
            loadSeqRef.current += 1;
            setProjects((prev) =>
              prev.map((item) =>
                item.active_job?.id === j.id ? { ...item, active_job: null } : item
              )
            );
            dismissJob(j.id);
          }}
        />
      ))}

      {/* Project List */}
      <section className="space-y-3">
        {(() => {
          const readyProjects = projects.filter((item) => item.status === "ready");
          const readyQueue = readyProjects.map((item) => buildProjectTrack(item, t));
          return (
            <>
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-base font-semibold tracking-tight">{t.projects}</h2>
                <div className="flex items-center gap-2.5">
                  {readyQueue.length > 0 && (
                    <button
                      type="button"
                      onClick={() => playQueue(readyQueue, 0)}
                      className="vs-btn-secondary px-3 py-1 text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    >
                      <Play className="w-3 h-3 fill-current" />
                      {t.playAllBtn}
                    </button>
                  )}
                  <span className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
                    {projects.length} {t.songsCount}
                  </span>
                </div>
              </div>

              {projects.length === 0 ? (
                <div className="vs-card p-8 text-center">
                  <p className="text-sm" style={{ color: "var(--ink-muted)" }}>
                    {t.noProjects}
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {projects.map((p) => {
                    const cachedActive = p.active_job ? jobsById[p.active_job.id] : undefined;
                    const liveJob =
                      getProjectActiveJob(p.id) ??
                      (p.active_job &&
                      isActiveJobStatus(p.active_job.status) &&
                      (!cachedActive || isActiveJobStatus(cachedActive.status))
                        ? p.active_job
                        : null);
                    const isBusy =
                      Boolean(liveJob) || p.status === "processing" || p.status === "pending";
                    const pct = liveJob
                      ? Math.round(Math.max(0, Math.min(1, liveJob.progress)) * 100)
                      : null;
                    const stageLabel = liveJob
                      ? t[STAGE_LABEL_KEYS[liveJob.stage]] ||
                        liveJob.message ||
                        t.progressWorkingLabel
                      : t.progressWorkingLabel;
                    const isCancelling = Boolean(liveJob && cancellingIds[liveJob.id]);
                    const readyIdx = readyProjects.findIndex((item) => item.id === p.id);
                    const isCurrent = currentTrack?.id === p.id;
                    const isTrackPlaying = isCurrent && isPlaying;
                    return (
                      <div key={p.id} className="vs-card p-4 flex items-center justify-between gap-3">
                        <div className="flex items-center gap-3 min-w-0 flex-1">
                          {readyIdx >= 0 ? (
                            <button
                              type="button"
                              aria-label={`${isTrackPlaying ? t.playerPauseTrack : t.playerPlayTrack} ${p.name}`}
                              aria-pressed={isTrackPlaying}
                              onClick={() => {
                                if (isCurrent) togglePlay();
                                else playQueue(readyQueue, readyIdx);
                              }}
                              className="vs-press w-10 h-10 rounded-xl flex items-center justify-center shrink-0 cursor-pointer"
                              style={{
                                backgroundColor: isCurrent ? "var(--accent)" : "var(--surface-soft)",
                                color: isCurrent ? "var(--accent-ink)" : "var(--accent)",
                              }}
                            >
                              {isTrackPlaying ? (
                                <Pause className="w-4 h-4 fill-current" />
                              ) : (
                                <Play className="w-4 h-4 fill-current ml-0.5" />
                              )}
                            </button>
                          ) : (
                            <div
                              className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                              style={{ backgroundColor: "var(--surface-soft)" }}
                            >
                              <Music className="w-5 h-5" style={{ color: "var(--accent)" }} />
                            </div>
                          )}
                          <div className="min-w-0 flex-1 space-y-1">
                            <div className="font-semibold text-sm truncate">{p.name}</div>
                            {isBusy ? (
                              <div className="space-y-1">
                                <div className="flex items-center gap-2">
                                  <div
                                    role="progressbar"
                                    aria-label={`${p.name}: ${stageLabel}`}
                                    aria-valuemin={0}
                                    aria-valuemax={100}
                                    aria-valuenow={pct ?? undefined}
                                    className="vs-progress-track vs-progress-track-sm flex-1 max-w-[160px]"
                                  >
                                    {pct !== null ? (
                                      <div
                                        className="vs-progress-fill"
                                        data-status="running"
                                        data-active="true"
                                        style={{ width: `${Math.max(4, pct)}%` }}
                                      />
                                    ) : (
                                      <div
                                        className="vs-progress-fill"
                                        data-status="running"
                                        data-active="true"
                                        data-indeterminate="true"
                                      />
                                    )}
                                  </div>
                                  {pct !== null && (
                                    <span
                                      className="text-[11px] font-mono font-semibold tabular-nums shrink-0"
                                      style={{ color: "var(--accent)" }}
                                    >
                                      {pct}%
                                    </span>
                                  )}
                                </div>
                                <div className="flex items-center gap-2">
                                  <span
                                    className="text-[11px] font-medium truncate"
                                    style={{ color: "var(--ink-muted)" }}
                                  >
                                    {stageLabel}
                                  </span>
                                  {liveJob && (
                                    <button
                                      type="button"
                                      disabled={isCancelling}
                                      onClick={() => void cancelJob(liveJob.id).catch(() => {})}
                                      className="text-[11px] font-semibold inline-flex items-center gap-0.5 hover:opacity-80 disabled:opacity-50 cursor-pointer shrink-0"
                                      style={{ color: "var(--danger)" }}
                                    >
                                      <X className="w-3 h-3" aria-hidden="true" />
                                      {isCancelling ? t.cancellingLabel : t.cancelBtn}
                                    </button>
                                  )}
                                </div>
                              </div>
                            ) : (
                              <div className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
                                {p.status === "ready"
                                  ? `${formatTime(p.duration_sec)}${p.median_f0_hz ? ` · ~${Math.round(p.median_f0_hz)} Hz` : ""}`
                                  : p.status === "cancelled"
                                    ? t.cancelledStatusLabel || "Cancelled"
                                    : p.status === "error"
                                      ? t.errorStatusLabel || "Failed"
                                      : p.status}
                                {p.latest_render ? ` · ${p.latest_render.label}` : ""}
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0">
                          {!((p.status === "cancelled" || p.status === "error") && !p.has_stems) && (
                            <Link
                              to={`/projects/${p.id}`}
                              state={
                                p.latest_render?.mode === "enhance"
                                  ? {
                                      initialMode: "enhance",
                                      initialSource: "mix",
                                      initialRenderId: p.latest_render.id,
                                    }
                                  : undefined
                              }
                              className="vs-btn-secondary px-3.5 py-1.5 text-xs font-medium inline-flex items-center gap-1.5"
                            >
                              {t.openStudio}
                              <ArrowRight className="w-3.5 h-3.5 hidden sm:inline" />
                            </Link>
                          )}
                          <button
                            type="button"
                            onClick={() => void handleDelete(p.id)}
                            aria-label={`Delete ${p.name}`}
                            className="p-2 rounded-lg hover:opacity-80 cursor-pointer"
                            style={{ color: "var(--ink-muted)" }}
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </>
          );
        })()}
      </section>
    </div>
  );
}
