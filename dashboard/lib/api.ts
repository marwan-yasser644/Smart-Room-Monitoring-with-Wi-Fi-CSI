// Thin typed client for the backend (proxied through Next.js rewrites).
import type {
  Alert, AnalysisResult, DatasetInfo, DecisionRecord, ModelInfo, RecordingInfo, StatusSnapshot,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { cache: "no-store", ...init });
  } catch {
    throw new ApiError(0, "Backend unreachable - is `python -m csi_pipeline.api` running on port 8000?");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* non-JSON error body */
    }
    if (res.status >= 500 && res.status !== 503) {
      detail = "Backend unreachable or failed - is `python -m csi_pipeline.api` running on port 8000?";
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

const post = <T,>(path: string, body?: unknown) =>
  request<T>(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

export const api = {
  status: () => request<StatusSnapshot>("/api/status"),
  history: (limit = 180) => request<DecisionRecord[]>(`/api/history?limit=${limit}`),
  alerts: (limit = 30) => request<Alert[]>(`/api/alerts?limit=${limit}`),
  recordings: () => request<RecordingInfo[]>("/api/recordings"),
  serialPorts: () => request<{ device: string; description: string }[]>("/api/serial/ports"),
  startReplay: (recording: string, speed: number, loop: boolean) =>
    post<StatusSnapshot>("/api/source/replay", { recording, speed, loop, use_heldout_model: true }),
  startSerial: (port: string, baud = 921600) => post<StatusSnapshot>("/api/source/serial", { port, baud }),
  stop: () => post<StatusSnapshot>("/api/source/stop"),
  analyze: async (file: File) =>
    request<AnalysisResult>(`/api/analyze?filename=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "content-type": "text/plain" },
      body: await file.text(),
    }),
  model: () => request<ModelInfo>("/api/model"),
  dataset: () => request<DatasetInfo>("/api/dataset"),
};
