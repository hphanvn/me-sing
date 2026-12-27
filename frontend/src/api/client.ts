import type {
  HealthInfo,
  JobStatus,
  KaraokeJobSubmitResponse,
  KaraokeTrackInfo,
  MixSettings,
  ProjectDetail,
  ProjectSummary,
  Segment,
  SegmentMode,
  SegmentVoiceAssignment,
  VoiceProfile,
} from "../types";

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
    throw new Error(detail || `HTTP ${res.status}`);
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

  updateVoice: (id: string, data: Partial<VoiceProfile>) =>
    request<VoiceProfile>(`/api/voices/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),

  deleteVoice: (id: string) =>
    request<void>(`/api/voices/${id}`, { method: "DELETE" }),

  listProjects: () => request<ProjectSummary[]>("/api/projects"),

  uploadProject: (file: File, name?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (name && name.trim()) fd.append("name", name.trim());
    return request<{ project: ProjectSummary; job: JobStatus }>("/api/projects", {
      method: "POST",
      body: fd,
    });
  },

  importYoutubeProject: (url: string, name?: string) =>
    request<{ project: ProjectSummary; job: JobStatus }>("/api/projects/youtube", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: url.trim(),
        ...(name && name.trim() ? { name: name.trim() } : {}),
      }),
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

  prepareKaraokeTrack: (opts: { youtubeUrl?: string; file?: File }) => {
    if (opts.file) {
      const fd = new FormData();
      fd.append("file", opts.file);
      return request<KaraokeTrackInfo>("/api/tracks/prepare", {
        method: "POST",
        body: fd,
      });
    }
    return request<KaraokeTrackInfo>("/api/tracks/prepare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ youtube_url: (opts.youtubeUrl ?? "").trim() }),
    });
  },

  processKaraokeJob: (formData: FormData) =>
    request<KaraokeJobSubmitResponse>("/api/jobs/process", {
      method: "POST",
      body: formData,
    }),

  enhanceExistingFile: (formData: FormData) =>
    request<KaraokeJobSubmitResponse>("/api/jobs/enhance-file", {
      method: "POST",
      body: formData,
    }),

  getJobStatus: (jobId: string) => request<JobStatus>(`/api/jobs/${jobId}`),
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
      if (parsed.status === "done" || parsed.status === "error") {
        es.close();
      }
    } catch (e) {
      onError?.(e instanceof Error ? e : new Error("Invalid SSE event"));
    }
  };
  es.onerror = () => {
    es.close();
    onError?.(new Error("Lost connection to progress stream"));
  };
  return () => es.close();
}
