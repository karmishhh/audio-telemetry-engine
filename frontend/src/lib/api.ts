import type { Capabilities, JobResponse, PipelineConfig, PipelineReport, Visuals } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  ready: async (): Promise<boolean> => {
    try {
      return (await fetch("/readyz")).ok;
    } catch {
      return false;
    }
  },

  capabilities: () => fetch("/v1/capabilities").then((r) => json<Capabilities>(r)),

  process: (
    file: File,
    config: Partial<PipelineConfig>,
    hints?: { codec?: string; sample_rate?: number },
    signal?: AbortSignal,
  ) => {
    const form = new FormData();
    form.append("file", file);
    form.append("config", JSON.stringify(config));
    if (hints?.codec) form.append("codec", hints.codec);
    if (hints?.sample_rate) form.append("sample_rate", String(hints.sample_rate));
    return fetch("/v1/process", { method: "POST", body: form, signal }).then((r) =>
      json<JobResponse<PipelineReport>>(r),
    );
  },

  job: (id: string) => fetch(`/v1/jobs/${id}`).then((r) => json<JobResponse>(r)),

  visuals: (id: string, width: number) =>
    fetch(`/v1/jobs/${id}/visuals?width=${width}&max_frames=${Math.min(width, 2000)}`).then((r) =>
      json<Visuals>(r),
    ),

  audioUrl: (id: string, variant: "original" | "enhanced" | "speech", preset = "wav_16k_pcm16") =>
    `/v1/jobs/${id}/audio/${variant}?preset=${encodeURIComponent(preset)}`,

  streamUrl: () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    return `${proto}://${location.host}/v1/stream`;
  },
};
