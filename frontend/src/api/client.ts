import type {
  EnhanceInputType,
  ExportFormat,
  HealthInfo,
  JobStatus,
  KaraokeJobSubmitResponse,
  KaraokeTrackInfo,
  MixSettings,
  ProjectDetail,
  ProjectSummary,
  ScaleMode,
  Segment,
  SegmentMode,
  SegmentVoiceAssignment,
  VocalStyle,
  VoiceProfile,
  VoiceSampleAnalysis,
} from "../types";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep statusText when response is not JSON
    }
    throw new ApiError(detail || `HTTP ${res.status}`, res.status);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => request<HealthInfo>("/api/health"),

  listVoices: () => request<VoiceProfile[]>("/api/voices"),

  createVoice: (formData: FormData) =>
    request<VoiceProfile>("/api/voices", { method: "POST", body: formData }),

  analyzeVoiceSample: (sampleFile: File | Blob, filename = "sample.wav") => {
    const fd = new FormData();
    fd.append("sample_file", sampleFile, filename);
    return request<VoiceSampleAnalysis>("/api/voices/analyze-sample", {
      method: "POST",
      body: fd,
    });
  },

  updateVoice: (id: string, data: Partial<VoiceProfile>) =>
    request<VoiceProfile>(`/api/voices/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),

  deleteVoice: (id: string) =>
    request<void>(`/api/voices/${id}`, { method: "DELETE" }),

  listProjects: () => request<ProjectSummary[]>("/api/projects"),

  uploadProject: (
    file: File,
    opts?: {
      name?: string;
      autoEnhance?: boolean;
      vocalStyle?: VocalStyle;
      inputType?: EnhanceInputType;
      signal?: AbortSignal;
    }
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    if (opts?.name && opts.name.trim()) fd.append("name", opts.name.trim());
    if (opts?.autoEnhance) {
      fd.append("auto_enhance", "true");
      if (opts.vocalStyle) fd.append("vocal_style", opts.vocalStyle);
      if (opts.inputType) fd.append("input_type", opts.inputType);
    }
    return request<{ project: ProjectSummary; job: JobStatus }>("/api/projects", {
      method: "POST",
      body: fd,
      signal: opts?.signal,
    });
  },

  importYoutubeProject: (
    url: string,
    opts?: {
      name?: string;
      autoEnhance?: boolean;
      vocalStyle?: VocalStyle;
      inputType?: EnhanceInputType;
      signal?: AbortSignal;
    }
  ) =>
    request<{ project: ProjectSummary; job: JobStatus }>("/api/projects/youtube", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: url.trim(),
        ...(opts?.name && opts.name.trim() ? { name: opts.name.trim() } : {}),
        ...(opts?.autoEnhance
          ? {
              auto_enhance: true,
              vocal_style: opts.vocalStyle ?? "natural",
              input_type: opts.inputType ?? "auto",
            }
          : {}),
      }),
      signal: opts?.signal,
    }),

  getProject: (id: string) => request<ProjectDetail>(`/api/projects/${id}`),

  deleteProject: (id: string) =>
    request<void>(`/api/projects/${id}`, { method: "DELETE" }),

  patchSegment: (
    projectId: string,
    segmentId: string,
    patch: {
      mode?: SegmentMode;
      voices?: SegmentVoiceAssignment[];
      stereo_spread?: number;
      start_sec?: number;
      end_sec?: number;
    }
  ) =>
    request<Segment>(`/api/projects/${projectId}/segments/${segmentId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),

  replaceSegments: (projectId: string, segments: Segment[]) =>
    request<Segment[]>(`/api/projects/${projectId}/segments`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ segments }),
    }),

  splitSegment: (projectId: string, splitSec: number) =>
    request<Segment[]>(`/api/projects/${projectId}/segments/split`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ split_sec: splitSec }),
    }),

  mergeSegments: (projectId: string, segmentIds: string[]) =>
    request<Segment[]>(`/api/projects/${projectId}/segments/merge`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ segment_ids: segmentIds }),
    }),

  renderSolo: (
    projectId: string,
    payload: {
      voice_id: string;
      pitch_shift: number;
      index_rate: number;
      protect: number;
      rms_mix_rate: number;
      mix: MixSettings;
      label?: string;
    }
  ) =>
    request<JobStatus>(`/api/projects/${projectId}/render/solo`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  renderDuet: (
    projectId: string,
    payload: { mix: MixSettings; label?: string }
  ) =>
    request<JobStatus>(`/api/projects/${projectId}/render/duet`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  renderEnhance: (
    projectId: string,
    payload: {
      input_type: EnhanceInputType;
      vocal_style: VocalStyle;
      correction_strength: number;
      reverb_amount: number;
      vocal_gain_db: number;
      background_cleanup_strength: number;
      key_override?: string | null;
      scale_override?: ScaleMode | null;
      export_format: ExportFormat;
      label?: string;
    }
  ) =>
    request<JobStatus>(`/api/projects/${projectId}/render/enhance`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  remixRender: (
    projectId: string,
    payload: { render_id: string; mix: MixSettings; label?: string }
  ) =>
    request<JobStatus>(`/api/projects/${projectId}/remix`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  deleteRender: (projectId: string, renderId: string) =>
    request<void>(`/api/projects/${projectId}/renders/${renderId}`, {
      method: "DELETE",
    }),

  prepareKaraokeTrack: (opts: { youtubeUrl?: string; file?: File; signal?: AbortSignal }) => {
    if (opts.file) {
      const fd = new FormData();
      fd.append("file", opts.file);
      return request<KaraokeTrackInfo>("/api/tracks/prepare", {
        method: "POST",
        body: fd,
        signal: opts.signal,
      });
    }
    return request<KaraokeTrackInfo>("/api/tracks/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ youtube_url: (opts.youtubeUrl ?? "").trim() }),
      signal: opts.signal,
    });
  },

  processKaraokeJob: (formData: FormData, signal?: AbortSignal) =>
    request<KaraokeJobSubmitResponse>("/api/jobs/process", {
      method: "POST",
      body: formData,
      signal,
    }),

  enhanceExistingFile: (formData: FormData, signal?: AbortSignal) =>
    request<KaraokeJobSubmitResponse>("/api/jobs/enhance-file", {
      method: "POST",
      body: formData,
      signal,
    }),

  listJobs: (opts?: { activeOnly?: boolean; projectId?: string; limit?: number }) => {
    const params = new URLSearchParams();
    if (opts?.activeOnly !== undefined) params.set("active_only", String(opts.activeOnly));
    if (opts?.projectId) params.set("project_id", opts.projectId);
    if (opts?.limit !== undefined) params.set("limit", String(opts.limit));
    const qs = params.toString();
    return request<JobStatus[]>(`/api/jobs${qs ? `?${qs}` : ""}`);
  },

  getJobStatus: (jobId: string) => request<JobStatus>(`/api/jobs/${jobId}`),

  cancelJob: (jobId: string) =>
    request<JobStatus>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),
};

export function subscribeToJob(
  jobId: string,
  onEvent: (job: JobStatus) => void,
  onError?: (err: Error) => void
): () => void {
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  es.onmessage = (evt) => {
    try {
      const parsed = JSON.parse(evt.data) as JobStatus;
      onEvent(parsed);
      if (parsed.status === "done" || parsed.status === "error" || parsed.status === "cancelled") {
        es.close();
      }
    } catch (e) {
      es.close();
      onError?.(e instanceof Error ? e : new Error("Invalid SSE event"));
    }
  };
  es.onerror = () => {
    es.close();
    onError?.(new Error("Lost connection to progress stream"));
  };
  return () => es.close();
}
