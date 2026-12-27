import { ArrowRight, Link2, Music, Sparkles, Trash2, UploadCloud } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, subscribeToJob } from "../api/client";
import { VOCAL_STYLE_PRESETS } from "../components/karaoke/StudioControls";
import { RenderProgress } from "../components/RenderProgress";
import type {
  EnhanceInputType,
  JobStatus,
  ProjectSummary,
  RenderRecord,
  VocalStyle,
} from "../types";
import { formatTime } from "../types";

const INPUT_TYPE_OPTIONS: { id: EnhanceInputType; labelKey: string }[] = [
  { id: "auto", labelKey: "inputTypeAuto" },
  { id: "vocal_only", labelKey: "inputTypeVocalOnly" },
  { id: "mixed_with_music", labelKey: "inputTypeMixed" },
];

interface ProjectsPageProps {
  t: Record<string, string>;
}

export function ProjectsPage({ t }: ProjectsPageProps) {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const unsubJobRef = useRef<(() => void) | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [activeJobEnhanced, setActiveJobEnhanced] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [importingYoutube, setImportingYoutube] = useState(false);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [quickEnhance, setQuickEnhance] = useState(false);
  const [vocalStyle, setVocalStyle] = useState<VocalStyle>("natural");
  const [inputType, setInputType] = useState<EnhanceInputType>("auto");
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadProjects = async () => {
    const list = await api.listProjects();
    setProjects(list);
  };

  useEffect(() => {
    void loadProjects().catch((e) =>
      setError(e instanceof Error ? e.message : "Failed to load projects")
    );
    return () => {
      unsubJobRef.current?.();
      unsubJobRef.current = null;
    };
  }, []);

  const watchIngestJob = (project: ProjectSummary, job: JobStatus, enhanced: boolean) => {
    unsubJobRef.current?.();
    setProjects((prev) => [project, ...prev]);
    setActiveJobEnhanced(enhanced);
    setActiveJob(job);

    unsubJobRef.current = subscribeToJob(
      job.id,
      (evt) => {
        setActiveJob(evt);
        if (evt.status === "done") {
          void loadProjects().catch((e) =>
            setError(e instanceof Error ? e.message : "Failed to refresh projects")
          );
          const createdRender = (evt.result as { render?: RenderRecord } | null)?.render;
          if (enhanced) {
            navigate(`/projects/${project.id}`, {
              state: {
                initialMode: "enhance",
                initialSource: createdRender ? "mix" : "original",
                initialRenderId: createdRender?.id ?? null,
              },
            });
          } else {
            navigate(`/projects/${project.id}`);
          }
        } else if (evt.status === "error") {
          void loadProjects().catch((e) =>
            setError(e instanceof Error ? e.message : "Failed to refresh projects")
          );
        }
      },
      (err) => setError(err.message)
    );
  };

  const handleUploadFile = async (file: File) => {
    if (uploading || importingYoutube) return;
    setUploading(true);
    setError(null);
    const enhanced = quickEnhance;
    try {
      const { project, job } = await api.uploadProject(file, {
        autoEnhance: enhanced,
        vocalStyle,
        inputType,
      });
      watchIngestJob(project, job, enhanced);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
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
    try {
      const { project, job } = await api.importYoutubeProject(trimmed, {
        autoEnhance: enhanced,
        vocalStyle,
        inputType,
      });
      setYoutubeUrl("");
      watchIngestJob(project, job, enhanced);
    } catch (err) {
      setError(err instanceof Error ? err.message : "YouTube import failed");
    } finally {
      setImportingYoutube(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteProject(id);
      setProjects((prev) => prev.filter((p) => p.id !== id));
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

  const handleInputTypeKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      nextIdx = (idx + 1) % INPUT_TYPE_OPTIONS.length;
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      nextIdx = (idx - 1 + INPUT_TYPE_OPTIONS.length) % INPUT_TYPE_OPTIONS.length;
    }
    if (nextIdx >= 0) {
      e.preventDefault();
      setInputType(INPUT_TYPE_OPTIONS[nextIdx].id);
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
        <div
          className="w-12 h-12 rounded-2xl mx-auto flex items-center justify-center"
          style={{ backgroundColor: "var(--surface-soft)" }}
        >
          {quickEnhance ? (
            <Sparkles className="w-6 h-6" style={{ color: "var(--accent)" }} />
          ) : (
            <UploadCloud className="w-6 h-6" style={{ color: "var(--accent)" }} />
          )}
        </div>
        <div className="space-y-1">
          <h1 className="text-lg font-semibold tracking-tight">{t.uploadSong}</h1>
          <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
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
            <div className="space-y-2.5 pt-1">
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
              <div
                className="flex flex-wrap items-center justify-center gap-1.5"
                role="radiogroup"
                aria-label={t.inputTypeLabel}
              >
                {INPUT_TYPE_OPTIONS.map((opt, idx) => {
                  const active = inputType === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      tabIndex={active ? 0 : -1}
                      onClick={() => setInputType(opt.id)}
                      onKeyDown={(e) => handleInputTypeKeyDown(e, idx)}
                      className="vs-press px-2.5 py-1 rounded-full text-[11px] font-medium cursor-pointer"
                      style={{
                        backgroundColor: active ? "var(--card)" : "transparent",
                        color: active ? "var(--ink-primary)" : "var(--ink-muted)",
                        border: `1px solid ${active ? "var(--border-strong)" : "var(--border-hairline)"}`,
                      }}
                    >
                      {t[opt.labelKey]}
                    </button>
                  );
                })}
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
          {quickEnhance && <Sparkles className="w-4 h-4" />}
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

      <RenderProgress
        job={activeJob}
        autoEnhance={activeJobEnhanced}
        onDismiss={() => {
          setActiveJob(null);
          setActiveJobEnhanced(false);
        }}
      />

      {/* Project List */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold tracking-tight">{t.projects}</h2>
          <span className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
            {projects.length} {t.songsCount}
          </span>
        </div>

        {projects.length === 0 ? (
          <div className="vs-card p-8 text-center">
            <p className="text-sm" style={{ color: "var(--ink-muted)" }}>
              {t.noProjects}
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {projects.map((p) => (
              <div key={p.id} className="vs-card p-4 flex items-center justify-between gap-3">
                <div className="flex items-center gap-3 min-w-0">
                  <div
                    className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                    style={{ backgroundColor: "var(--surface-soft)" }}
                  >
                    <Music className="w-5 h-5" style={{ color: "var(--accent)" }} />
                  </div>
                  <div className="min-w-0">
                    <div className="font-semibold text-sm truncate">{p.name}</div>
                    <div className="text-xs tabular-nums mt-0.5" style={{ color: "var(--ink-muted)" }}>
                      {p.status === "ready"
                        ? `${formatTime(p.duration_sec)}${p.median_f0_hz ? ` · ~${Math.round(p.median_f0_hz)} Hz` : ""}`
                        : p.status}
                      {p.latest_render ? ` · ${p.latest_render.label}` : ""}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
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
                    <ArrowRight className="w-3.5 h-3.5" />
                  </Link>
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
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
