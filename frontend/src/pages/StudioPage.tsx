import { ArrowLeft, Download, Headphones, Music2, Sparkles, Users } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { api, subscribeToJob } from "../api/client";
import { DuetTimeline } from "../components/DuetTimeline";
import { EnhanceVoicePanel } from "../components/EnhanceVoicePanel";
import { VOCAL_STYLE_PRESETS } from "../components/karaoke/StudioControls";
import { MixPanel } from "../components/MixPanel";
import { RenderHistory } from "../components/RenderHistory";
import { RenderProgress } from "../components/RenderProgress";
import { SoloPanel } from "../components/SoloPanel";
import type {
  EnhanceInputType,
  ExportFormat,
  JobStatus,
  KaraokeMetrics,
  MixSettings,
  ProjectDetail,
  RenderMode,
  RenderRecord,
  ScaleMode,
  Segment,
  SegmentMode,
  SegmentVoiceAssignment,
  VocalStyle,
  VoiceProfile,
} from "../types";
import { DEFAULT_MIX_SETTINGS, formatTime, suggestPitchShift } from "../types";

interface StudioPageProps {
  t: Record<string, string>;
}

interface StudioNavState {
  initialMode?: RenderMode;
  initialSource?: "original" | "mix";
  initialRenderId?: string | null;
}

export function StudioPage({ t }: StudioPageProps) {
  const { projectId } = useParams<{ projectId: string }>();
  const location = useLocation();
  const navState = (location.state as StudioNavState | null) ?? null;

  const unsubJobRef = useRef<(() => void) | null>(null);
  const projectGenRef = useRef(0);
  const soloVoiceIdRef = useRef<string | null>(null);
  const submittingEnhanceRef = useRef(false);
  const userPickedModeRef = useRef<boolean>(Boolean(navState?.initialMode));
  const [project, setProject] = useState<ProjectDetail | null>(null);
  const [voices, setVoices] = useState<VoiceProfile[]>([]);
  const [mockAi, setMockAi] = useState(false);
  const [mode, setMode] = useState<RenderMode>(navState?.initialMode ?? "enhance");
  const [playbackSource, setPlaybackSource] = useState<"original" | "mix">(
    navState?.initialSource ?? "original"
  );
  const [activeRenderId, setActiveRenderId] = useState<string | null>(
    navState?.initialRenderId ?? null
  );

  // Enhance existing voice state (no voice profile needed)
  const [enhInputType, setEnhInputType] = useState<EnhanceInputType>("auto");
  const [enhStyle, setEnhStyle] = useState<VocalStyle>("natural");
  const [enhCorrection, setEnhCorrection] = useState(0.7);
  const [enhReverb, setEnhReverb] = useState(0.25);
  const [enhGainDb, setEnhGainDb] = useState(0.0);
  const [enhCleanup, setEnhCleanup] = useState(0.5);
  const [enhKey, setEnhKey] = useState("");
  const [enhScale, setEnhScale] = useState<"" | ScaleMode>("");
  const [enhFormat, setEnhFormat] = useState<ExportFormat>("mp3");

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
    const myGen = projectGenRef.current;
    const [proj, vList, health] = await Promise.all([
      api.getProject(projectId),
      api.listVoices(),
      api.getHealth(),
    ]);
    if (projectGenRef.current !== myGen) return;
    setProject(proj);
    setVoices(vList);
    setMockAi(health.mock_ai);

    if (proj.renders.length > 0) {
      setActiveRenderId((prev) =>
        prev && proj.renders.some((r) => r.id === prev) ? prev : proj.renders[0].id
      );
    } else {
      setActiveRenderId(null);
    }
    const convertibleVoices = vList.filter((v) => v.has_pth || health.mock_ai);
    if (!userPickedModeRef.current && convertibleVoices.length > 0) {
      setMode("solo");
    }
    if (convertibleVoices.length > 0) {
      const currentValid =
        soloVoiceIdRef.current && convertibleVoices.some((v) => v.id === soloVoiceIdRef.current);
      if (!currentValid) {
        const first = convertibleVoices[0];
        soloVoiceIdRef.current = first.id;
        setSoloVoiceId(first.id);
        setSoloPitch(suggestPitchShift(proj.median_f0_hz, first.baseline_f0_hz));
        setSoloIndexRate(first.default_index_rate);
        setSoloProtect(first.default_protect);
        setSoloRmsMix(first.default_rms_mix_rate);
      }
    } else {
      soloVoiceIdRef.current = null;
      setSoloVoiceId(null);
    }
  }, [projectId]);

  useEffect(() => {
    const myGen = ++projectGenRef.current;
    unsubJobRef.current?.();
    unsubJobRef.current = null;
    soloVoiceIdRef.current = null;
    submittingEnhanceRef.current = false;

    const state = (location.state as StudioNavState | null) ?? null;
    userPickedModeRef.current = Boolean(state?.initialMode);
    setProject(null);
    setActiveJob(null);
    setError(null);
    setMode(state?.initialMode ?? "enhance");
    setPlaybackSource(state?.initialSource ?? "original");
    setActiveRenderId(state?.initialRenderId ?? null);

    void loadAll().catch((e) => {
      if (projectGenRef.current === myGen) {
        setError(e instanceof Error ? e.message : "Failed to load studio project");
      }
    });

    return () => {
      projectGenRef.current += 1;
      unsubJobRef.current?.();
      unsubJobRef.current = null;
    };
    // Intentionally keyed by projectId so nav state seeds once per project transition without refetch loops.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, loadAll]);

  const watchJob = (job: JobStatus) => {
    unsubJobRef.current?.();
    const myGen = projectGenRef.current;
    setActiveJob(job);
    unsubJobRef.current = subscribeToJob(
      job.id,
      (evt) => {
        if (projectGenRef.current !== myGen) return;
        setActiveJob(evt);
        if (evt.status === "done") {
          const newRender = (evt.result as { render?: RenderRecord } | null)?.render;
          void loadAll()
            .then(() => {
              if (projectGenRef.current !== myGen) return;
              if (newRender) {
                setActiveRenderId(newRender.id);
                setPlaybackSource("mix");
              }
            })
            .catch((e) => {
              if (projectGenRef.current === myGen) {
                setError(e instanceof Error ? e.message : "Failed to refresh project");
              }
            });
        }
      },
      (err) => {
        if (projectGenRef.current === myGen) setError(err.message);
      }
    );
  };

  const handleSelectMode = (next: RenderMode) => {
    userPickedModeRef.current = true;
    setMode(next);
  };

  const handleSelectSoloVoice = (voice: VoiceProfile) => {
    soloVoiceIdRef.current = voice.id;
    setSoloVoiceId(voice.id);
    setSoloPitch(suggestPitchShift(project?.median_f0_hz, voice.baseline_f0_hz));
    setSoloIndexRate(voice.default_index_rate);
    setSoloProtect(voice.default_protect);
    setSoloRmsMix(voice.default_rms_mix_rate);
  };

  const handleRenderEnhance = async () => {
    if (!projectId || submittingEnhanceRef.current) return;
    submittingEnhanceRef.current = true;
    setError(null);
    try {
      const job = await api.renderEnhance(projectId, {
        input_type: enhInputType,
        vocal_style: enhStyle,
        correction_strength: enhCorrection,
        reverb_amount: enhReverb,
        vocal_gain_db: enhInputType === "vocal_only" ? 0 : enhGainDb,
        background_cleanup_strength: enhCleanup,
        key_override: enhKey || null,
        scale_override: enhScale || null,
        export_format: enhFormat,
      });
      watchJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Enhance render failed");
    } finally {
      submittingEnhanceRef.current = false;
    }
  };

  const handleResetEnhPreset = () => {
    const preset = VOCAL_STYLE_PRESETS.find((p) => p.id === enhStyle) ?? VOCAL_STYLE_PRESETS[0];
    setEnhCorrection(preset.defaultStrength);
    setEnhReverb(preset.defaultReverb);
    setEnhGainDb(0.0);
    setEnhCleanup(0.5);
    setEnhKey("");
    setEnhScale("");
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
    if (!projectId || !project) return;
    try {
      await api.deleteRender(projectId, renderId);
      const remaining = project.renders.filter((r) => r.id !== renderId);
      setProject((prev) =>
        prev ? { ...prev, renders: prev.renders.filter((r) => r.id !== renderId) } : prev
      );
      if (activeRenderId === renderId) {
        setActiveRenderId(remaining[0]?.id ?? null);
        if (remaining.length === 0) setPlaybackSource("original");
      }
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
  const enhanceMetrics =
    activeRender?.mode === "enhance"
      ? ((activeRender.settings as { metrics?: KaraokeMetrics } | undefined)?.metrics ?? null)
      : null;

  const modeOrder: RenderMode[] = ["enhance", "solo", "duet"];
  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx = -1;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      nextIdx = (idx + 1) % modeOrder.length;
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      nextIdx = (idx - 1 + modeOrder.length) % modeOrder.length;
    }
    if (nextIdx >= 0) {
      e.preventDefault();
      handleSelectMode(modeOrder[nextIdx]);
      const tabs = e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]');
      tabs?.[nextIdx]?.focus();
    }
  };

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
          {/* Enhance | Solo | Duet Mode Switcher */}
          <div
            role="tablist"
            aria-label="Studio Mode"
            className="inline-flex max-w-full overflow-x-auto p-1 rounded-full"
            style={{ backgroundColor: "var(--surface-soft)" }}
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === "enhance"}
              tabIndex={mode === "enhance" ? 0 : -1}
              onClick={() => handleSelectMode("enhance")}
              onKeyDown={(e) => handleTabKeyDown(e, 0)}
              className="px-2.5 sm:px-3.5 py-1.5 text-xs font-semibold rounded-full inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
              style={{
                backgroundColor: mode === "enhance" ? "var(--accent)" : "transparent",
                color: mode === "enhance" ? "var(--accent-ink)" : "var(--ink-secondary)",
              }}
            >
              <Sparkles className="w-3.5 h-3.5 shrink-0" />
              {t.enhanceTabLabel}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "solo"}
              tabIndex={mode === "solo" ? 0 : -1}
              onClick={() => handleSelectMode("solo")}
              onKeyDown={(e) => handleTabKeyDown(e, 1)}
              className="px-2.5 sm:px-3.5 py-1.5 text-xs font-semibold rounded-full inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
              style={{
                backgroundColor: mode === "solo" ? "var(--accent)" : "transparent",
                color: mode === "solo" ? "var(--accent-ink)" : "var(--ink-secondary)",
              }}
            >
              <Music2 className="w-3.5 h-3.5 shrink-0" />
              {t.solo}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "duet"}
              tabIndex={mode === "duet" ? 0 : -1}
              onClick={() => handleSelectMode("duet")}
              onKeyDown={(e) => handleTabKeyDown(e, 2)}
              className="px-2.5 sm:px-3.5 py-1.5 text-xs font-semibold rounded-full inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer"
              style={{
                backgroundColor: mode === "duet" ? "var(--accent)" : "transparent",
                color: mode === "duet" ? "var(--accent-ink)" : "var(--ink-secondary)",
              }}
            >
              <Users className="w-3.5 h-3.5 shrink-0" />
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
              className="px-3 py-1.5 text-xs font-medium rounded-full transition-colors cursor-pointer"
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
              className="px-3 py-1.5 text-xs font-medium rounded-full transition-colors disabled:opacity-40 cursor-pointer"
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
          role="alert"
          className="vs-card p-3.5 text-xs"
          style={{ borderColor: "var(--danger)", color: "var(--danger)" }}
        >
          {error}
        </div>
      )}

      <RenderProgress job={activeJob} onDismiss={() => setActiveJob(null)} />

      {/* Compact Audition Player (shown in Enhance & Solo Modes; Duet Mode uses WaveSurfer player) */}
      {(mode === "enhance" || mode === "solo") && (
        <div className="vs-card p-4 flex flex-wrap items-center gap-3 sm:gap-4">
          <div className="flex items-center gap-2 text-xs font-medium shrink-0">
            <Headphones className="w-4 h-4" style={{ color: "var(--accent)" }} />
            <span>
              {playbackSource === "mix" && activeRender
                ? activeRender.label
                : t.originalTrack}
            </span>
          </div>
          <audio key={activeAudioUrl} controls src={activeAudioUrl} className="flex-1 h-9 min-w-[220px]" />
          {playbackSource === "mix" && activeRender && (
            <a
              href={activeRender.download_url}
              download
              className="vs-btn-secondary px-3 py-1.5 text-xs font-medium inline-flex items-center gap-1.5 shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              {t.downloadRenderBtn}
            </a>
          )}
        </div>
      )}

      {/* Main Studio Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-8">
          {mode === "enhance" ? (
            <EnhanceVoicePanel
              inputType={enhInputType}
              vocalStyle={enhStyle}
              correctionStrength={enhCorrection}
              reverbAmount={enhReverb}
              vocalGainDb={enhGainDb}
              cleanupStrength={enhCleanup}
              keyOverride={enhKey}
              scaleOverride={enhScale}
              exportFormat={enhFormat}
              busy={busy}
              onChangeInputType={setEnhInputType}
              onSelectStyle={(style, strength, reverb) => {
                setEnhStyle(style);
                setEnhCorrection(strength);
                setEnhReverb(reverb);
              }}
              onChangeCorrection={setEnhCorrection}
              onChangeReverb={setEnhReverb}
              onChangeGainDb={setEnhGainDb}
              onChangeCleanup={setEnhCleanup}
              onChangeKey={setEnhKey}
              onChangeScale={setEnhScale}
              onChangeFormat={setEnhFormat}
              onResetPreset={handleResetEnhPreset}
              onSubmit={() => void handleRenderEnhance()}
              t={t}
            />
          ) : mode === "solo" ? (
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
              onSwitchToEnhance={() => handleSelectMode("enhance")}
              mockAi={mockAi}
              t={t}
            />
          ) : (
            <DuetTimeline
              audioUrl={activeAudioUrl}
              segments={project.segments}
              voices={voices}
              busy={busy}
              mockAi={mockAi}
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
          {mode === "enhance" ? (
            enhanceMetrics && (
              <section className="vs-card p-5 space-y-3">
                <h2 className="text-sm font-semibold tracking-tight">{t.enhanceMetricsTitle}</h2>
                <dl className="space-y-2.5 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <dt style={{ color: "var(--ink-muted)" }}>{t.keyLabel}</dt>
                    <dd className="font-mono font-semibold tabular-nums">
                      {enhanceMetrics.key_used} {enhanceMetrics.scale_used} (
                      {enhanceMetrics.tuning_offset_cents >= 0 ? "+" : ""}
                      {enhanceMetrics.tuning_offset_cents}¢)
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt style={{ color: "var(--ink-muted)" }}>{t.pitchPolishLabel}</dt>
                    <dd className="font-mono font-semibold tabular-nums">
                      {enhanceMetrics.notes_corrected} / {enhanceMetrics.notes_detected}{" "}
                      {t.notesSummaryWord} ({t.avgSummaryWord} {enhanceMetrics.mean_abs_shift_cents}¢)
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt style={{ color: "var(--ink-muted)" }}>{t.masteringLevelLabel}</dt>
                    <dd className="font-mono font-semibold tabular-nums">
                      {enhanceMetrics.integrated_lufs} LUFS · {enhanceMetrics.true_peak_dbfs} dBTP
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <dt style={{ color: "var(--ink-muted)" }}>{t.inputTypeLabel}</dt>
                    <dd className="font-medium">
                      {enhanceMetrics.resolved_mode === "vocal_only"
                        ? t.resolvedModeVocal
                        : t.resolvedModeMixed}
                    </dd>
                  </div>
                </dl>
              </section>
            )
          ) : (
            <MixPanel
              mix={mix}
              onChange={setMix}
              canFastRemix={Boolean(activeRender && activeRender.mode !== "enhance")}
              onFastRemix={() => void handleFastRemix()}
              busy={busy}
              t={t}
            />
          )}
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
