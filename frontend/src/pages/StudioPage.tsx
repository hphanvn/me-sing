import { ArrowLeft, Headphones, Music2, Users } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, subscribeToJob } from "../api/client";
import { DuetTimeline } from "../components/DuetTimeline";
import { MixPanel } from "../components/MixPanel";
import { RenderHistory } from "../components/RenderHistory";
import { RenderProgress } from "../components/RenderProgress";
import { SoloPanel } from "../components/SoloPanel";
import type {
  JobStatus,
  MixSettings,
  ProjectDetail,
  RenderMode,
  RenderRecord,
  Segment,
  SegmentMode,
  SegmentVoiceAssignment,
  VoiceProfile,
} from "../types";
import { DEFAULT_MIX_SETTINGS, formatTime, suggestPitchShift } from "../types";

interface StudioPageProps {
  t: Record<string, string>;
}

export function StudioPage({ t }: StudioPageProps) {
  const { projectId } = useParams<{ projectId: string }>();
  const unsubJobRef = useRef<(() => void) | null>(null);
  const [project, setProject] = useState<ProjectDetail | null>(null);
  const [voices, setVoices] = useState<VoiceProfile[]>([]);
  const [mode, setMode] = useState<RenderMode>("solo");
  const [playbackSource, setPlaybackSource] = useState<"original" | "mix">("original");
  const [activeRenderId, setActiveRenderId] = useState<string | null>(null);

  // Solo state
  const [soloVoiceId, setSoloVoiceId] = useState<string | null>(null);
  const [soloPitch, setSoloPitch] = useState(0);
  const [soloIndexRate, setSoloIndexRate] = useState(0.65);
  const [soloProtect, setSoloProtect] = useState(0.33);
  const [soloRmsMix, setSoloRmsMix] = useState(0.25);

  // Shared Studio FX
  const [mix, setMix] = useState<MixSettings>(DEFAULT_MIX_SETTINGS);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    if (!projectId) return;
    const [proj, vList] = await Promise.all([api.getProject(projectId), api.listVoices()]);
    setProject(proj);
    setVoices(vList);

    if (proj.renders.length > 0 && !activeRenderId) {
      setActiveRenderId(proj.renders[0].id);
    }
    if (vList.length > 0 && !soloVoiceId) {
      const first = vList[0];
      setSoloVoiceId(first.id);
      setSoloPitch(suggestPitchShift(proj.median_f0_hz, first.baseline_f0_hz));
      setSoloIndexRate(first.default_index_rate);
      setSoloProtect(first.default_protect);
      setSoloRmsMix(first.default_rms_mix_rate);
    }
  }, [projectId, activeRenderId, soloVoiceId]);

  useEffect(() => {
    void loadAll().catch((e) =>
      setError(e instanceof Error ? e.message : "Failed to load studio project")
    );
  }, [loadAll]);

  useEffect(() => {
    return () => {
      unsubJobRef.current?.();
      unsubJobRef.current = null;
    };
  }, []);

  const watchJob = (job: JobStatus) => {
    unsubJobRef.current?.();
    setActiveJob(job);
    unsubJobRef.current = subscribeToJob(
      job.id,
      (evt) => {
        setActiveJob(evt);
        if (evt.status === "done") {
          const newRender = (evt.result as { render?: RenderRecord } | null)?.render;
          void loadAll().then(() => {
            if (newRender) {
              setActiveRenderId(newRender.id);
              setPlaybackSource("mix");
            }
          });
        }
      },
      (err) => setError(err.message)
    );
  };

  const handleSelectSoloVoice = (voice: VoiceProfile) => {
    setSoloVoiceId(voice.id);
    setSoloPitch(suggestPitchShift(project?.median_f0_hz, voice.baseline_f0_hz));
    setSoloIndexRate(voice.default_index_rate);
    setSoloProtect(voice.default_protect);
    setSoloRmsMix(voice.default_rms_mix_rate);
  };

  const handleRenderSolo = async () => {
    if (!projectId || !soloVoiceId) return;
    setError(null);
    try {
      const job = await api.renderSolo(projectId, {
        voice_id: soloVoiceId,
        pitch_shift: soloPitch,
        index_rate: soloIndexRate,
        protect: soloProtect,
        rms_mix_rate: soloRmsMix,
        mix,
      });
      watchJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Solo render failed");
    }
  };

  const handleRenderDuet = async () => {
    if (!projectId) return;
    setError(null);
    try {
      const job = await api.renderDuet(projectId, { mix });
      watchJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Duet render failed");
    }
  };

  const handleFastRemix = async () => {
    if (!projectId || !activeRenderId) return;
    setError(null);
    try {
      const job = await api.remixRender(projectId, {
        render_id: activeRenderId,
        mix,
      });
      watchJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Fast remix failed");
    }
  };

  const handlePatchSegment = async (
    segmentId: string,
    patch: {
      mode?: SegmentMode;
      voices?: SegmentVoiceAssignment[];
      stereo_spread?: number;
      start_sec?: number;
      end_sec?: number;
    }
  ) => {
    if (!projectId) return;
    try {
      const updated = await api.patchSegment(projectId, segmentId, patch);
      setProject((prev) =>
        prev
          ? {
              ...prev,
              segments: prev.segments.map((s) => (s.id === updated.id ? updated : s)),
            }
          : prev
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update phrase");
    }
  };

  const handleBulkReplace = async (segments: Segment[]) => {
    if (!projectId) return;
    try {
      const updated = await api.replaceSegments(projectId, segments);
      setProject((prev) => (prev ? { ...prev, segments: updated } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update phrases");
    }
  };

  const handleSplitAtPlayhead = async (splitSec: number) => {
    if (!projectId) return;
    try {
      const updated = await api.splitSegment(projectId, splitSec);
      setProject((prev) => (prev ? { ...prev, segments: updated } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not split phrase");
    }
  };

  const handleMergeSegments = async (ids: string[]) => {
    if (!projectId) return;
    try {
      const updated = await api.mergeSegments(projectId, ids);
      setProject((prev) => (prev ? { ...prev, segments: updated } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not merge phrases");
    }
  };

  const handleDeleteRender = async (renderId: string) => {
    if (!projectId) return;
    try {
      await api.deleteRender(projectId, renderId);
      setProject((prev) => {
        if (!prev) return prev;
        const remaining = prev.renders.filter((r) => r.id !== renderId);
        if (activeRenderId === renderId) {
          setActiveRenderId(remaining[0]?.id ?? null);
          if (remaining.length === 0) setPlaybackSource("original");
        }
        return { ...prev, renders: remaining };
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete render");
    }
  };

  if (!project) {
    return (
      <div className="vs-card p-8 text-center text-sm" style={{ color: "var(--ink-muted)" }}>
        {error || "Loading studio..."}
      </div>
    );
  }

  const activeRender =
    project.renders.find((r) => r.id === activeRenderId) ?? project.renders[0] ?? null;
  const activeAudioUrl =
    playbackSource === "mix" && activeRender
      ? activeRender.audio_url
      : project.original_audio_url;
  const busy = Boolean(activeJob && (activeJob.status === "queued" || activeJob.status === "running"));

  return (
    <div className="space-y-5">
      {/* Studio Top Bar */}
      <header className="vs-card p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <Link
            to="/projects"
            aria-label="Back to Projects"
            className="vs-btn-secondary w-9 h-9 flex items-center justify-center shrink-0"
          >
            <ArrowLeft className="w-4 h-4" />
          </Link>
          <div className="min-w-0">
            <h1 className="text-base sm:text-lg font-semibold tracking-tight truncate">
              {project.name}
            </h1>
            <p className="text-xs tabular-nums" style={{ color: "var(--ink-muted)" }}>
              {formatTime(project.duration_sec)}
              {project.median_f0_hz ? ` · Track F0 ~${Math.round(project.median_f0_hz)} Hz` : ""}
              {project.segments.length > 0 ? ` · ${project.segments.length} phrases` : ""}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Solo | Duet Mode Switcher */}
          <div
            role="tablist"
            aria-label="Studio Mode"
            className="inline-flex p-1 rounded-full"
            style={{ backgroundColor: "var(--surface-soft)" }}
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === "solo"}
              onClick={() => setMode("solo")}
              className="px-4 py-1.5 text-xs font-semibold rounded-full inline-flex items-center gap-1.5 transition-colors"
              style={{
                backgroundColor: mode === "solo" ? "var(--accent)" : "transparent",
                color: mode === "solo" ? "var(--accent-ink)" : "var(--ink-secondary)",
              }}
            >
              <Music2 className="w-3.5 h-3.5" />
              {t.solo}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "duet"}
              onClick={() => setMode("duet")}
              className="px-4 py-1.5 text-xs font-semibold rounded-full inline-flex items-center gap-1.5 transition-colors"
              style={{
                backgroundColor: mode === "duet" ? "var(--accent)" : "transparent",
                color: mode === "duet" ? "var(--accent-ink)" : "var(--ink-secondary)",
              }}
            >
              <Users className="w-3.5 h-3.5" />
              {t.duet}
            </button>
          </div>

          {/* Original | Latest Mix Toggle */}
          <div
            className="inline-flex p-1 rounded-full"
            style={{ backgroundColor: "var(--surface-soft)" }}
          >
            <button
              type="button"
              onClick={() => setPlaybackSource("original")}
              className="px-3 py-1.5 text-xs font-medium rounded-full transition-colors"
              style={{
                backgroundColor: playbackSource === "original" ? "var(--card)" : "transparent",
                color:
                  playbackSource === "original" ? "var(--ink-primary)" : "var(--ink-muted)",
              }}
            >
              {t.original}
            </button>
            <button
              type="button"
              disabled={!activeRender}
              onClick={() => setPlaybackSource("mix")}
              className="px-3 py-1.5 text-xs font-medium rounded-full transition-colors disabled:opacity-40"
              style={{
                backgroundColor: playbackSource === "mix" ? "var(--card)" : "transparent",
                color: playbackSource === "mix" ? "var(--ink-primary)" : "var(--ink-muted)",
              }}
            >
              {t.latestMix}
            </button>
          </div>
        </div>
      </header>

      {error && (
        <div
          className="vs-card p-3.5 text-xs"
          style={{ borderColor: "var(--danger)", color: "var(--danger)" }}
        >
          {error}
        </div>
      )}

      <RenderProgress job={activeJob} onDismiss={() => setActiveJob(null)} />

      {/* Compact Audition Player (shown in Solo Mode; Duet Mode uses WaveSurfer player) */}
      {mode === "solo" && (
        <div className="vs-card p-4 flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2 text-xs font-medium shrink-0">
            <Headphones className="w-4 h-4" style={{ color: "var(--accent)" }} />
            <span>
              {playbackSource === "mix" && activeRender
                ? activeRender.label
                : t.originalTrack}
            </span>
          </div>
          <audio key={activeAudioUrl} controls src={activeAudioUrl} className="flex-1 h-9 min-w-[220px]" />
        </div>
      )}

      {/* Main Studio Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-8">
          {mode === "solo" ? (
            <SoloPanel
              voices={voices}
              songMedianF0={project.median_f0_hz}
              selectedVoiceId={soloVoiceId}
              pitchShift={soloPitch}
              indexRate={soloIndexRate}
              protect={soloProtect}
              rmsMixRate={soloRmsMix}
              busy={busy}
              onSelectVoice={handleSelectSoloVoice}
              onPitchChange={setSoloPitch}
              onIndexRateChange={setSoloIndexRate}
              onProtectChange={setSoloProtect}
              onRmsMixRateChange={setSoloRmsMix}
              onRenderSolo={() => void handleRenderSolo()}
              t={t}
            />
          ) : (
            <DuetTimeline
              audioUrl={activeAudioUrl}
              segments={project.segments}
              voices={voices}
              busy={busy}
              onPatchSegment={handlePatchSegment}
              onBulkReplace={handleBulkReplace}
              onSplitAtPlayhead={handleSplitAtPlayhead}
              onMergeSegments={handleMergeSegments}
              onRenderDuet={() => void handleRenderDuet()}
              t={t}
            />
          )}
        </div>

        <aside className="lg:col-span-4 space-y-5">
          <MixPanel
            mix={mix}
            onChange={setMix}
            canFastRemix={Boolean(activeRender)}
            onFastRemix={() => void handleFastRemix()}
            busy={busy}
            t={t}
          />
          <RenderHistory
            renders={project.renders}
            activeRenderId={activeRender?.id ?? null}
            onSelectRender={(r) => {
              setActiveRenderId(r.id);
              setPlaybackSource("mix");
            }}
            onDeleteRender={(id) => void handleDeleteRender(id)}
            t={t}
          />
        </aside>
      </div>
    </div>
  );
}
