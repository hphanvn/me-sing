import { ArrowRight, Link2, Music, Trash2, UploadCloud } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, subscribeToJob } from "../api/client";
import { RenderProgress } from "../components/RenderProgress";
import type { JobStatus, ProjectSummary } from "../types";
import { formatTime } from "../types";

interface ProjectsPageProps {
  t: Record<string, string>;
}

export function ProjectsPage({ t }: ProjectsPageProps) {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const unsubJobRef = useRef<(() => void) | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [uploading, setUploading] = useState(false);
  const [importingYoutube, setImportingYoutube] = useState(false);
  const [youtubeUrl, setYoutubeUrl] = useState("");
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

  const watchIngestJob = (project: ProjectSummary, job: JobStatus) => {
    unsubJobRef.current?.();
    setProjects((prev) => [project, ...prev]);
    setActiveJob(job);

    unsubJobRef.current = subscribeToJob(
      job.id,
      (evt) => {
        setActiveJob(evt);
        if (evt.status === "done") {
          void loadProjects();
          navigate(`/projects/${project.id}`);
        } else if (evt.status === "error") {
          void loadProjects();
        }
      },
      (err) => setError(err.message)
    );
  };

  const handleUploadFile = async (file: File) => {
    setUploading(true);
    setError(null);
    try {
      const { project, job } = await api.uploadProject(file);
      watchIngestJob(project, job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleImportYoutube = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = youtubeUrl.trim();
    if (!trimmed) return;
    setImportingYoutube(true);
    setError(null);
    try {
      const { project, job } = await api.importYoutubeProject(trimmed);
      setYoutubeUrl("");
      watchIngestJob(project, job);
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

  return (
    <div className="space-y-6">
      {/* Inline Song Upload Dropzone + YouTube Link Import */}
      <section
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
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
          <UploadCloud className="w-6 h-6" style={{ color: "var(--accent)" }} />
        </div>
        <div className="space-y-1">
          <h1 className="text-lg font-semibold tracking-tight">{t.uploadSong}</h1>
          <p className="text-sm" style={{ color: "var(--ink-secondary)" }}>
            {t.dropAudio}
          </p>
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
          className="vs-btn-primary px-6 py-2.5 text-sm"
        >
          {uploading ? t.uploading : t.chooseFile}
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
              className="vs-btn-secondary px-5 py-2 text-sm font-medium whitespace-nowrap"
            >
              {importingYoutube ? t.importingYoutube : t.importYoutube}
            </button>
          </form>
        </div>
      </section>

      {error && (
        <div
          className="vs-card p-4 text-sm"
          style={{
            borderColor: "var(--danger)",
            color: "var(--danger)",
          }}
        >
          {error}
        </div>
      )}

      <RenderProgress job={activeJob} onDismiss={() => setActiveJob(null)} />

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
                    className="vs-btn-secondary px-3.5 py-1.5 text-xs font-medium inline-flex items-center gap-1.5"
                  >
                    {t.openStudio}
                    <ArrowRight className="w-3.5 h-3.5" />
                  </Link>
                  <button
                    type="button"
                    onClick={() => void handleDelete(p.id)}
                    aria-label={`Delete ${p.name}`}
                    className="p-2 rounded-lg hover:opacity-80"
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
