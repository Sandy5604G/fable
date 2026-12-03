const BASE = "/api";

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  const text = await response.text();
  let payload: any = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = text;
  }
  if (!response.ok) {
    const detail = payload?.detail ?? payload;
    const message =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((d: any) => d.msg || JSON.stringify(d)).join("; ")
          : `Request failed (${response.status})`;
    throw new ApiError(message, response.status, detail);
  }
  return payload as T;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body?: unknown) =>
    request<T>(path, { method: "POST", body: JSON.stringify(body ?? {}) }),
};

export interface SseHandlers {
  onEvent: (event: any) => void;
  signal?: AbortSignal;
}

export async function streamSse(path: string, body: unknown, handlers: SseHandlers): Promise<void> {
  const response = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal: handlers.signal,
  });
  if (!response.ok || !response.body) {
    const text = await response.text();
    let detail = text;
    try {
      detail = JSON.parse(text)?.detail ?? text;
    } catch {
      /* keep text */
    }
    throw new ApiError(String(detail || `Stream failed (${response.status})`), response.status, detail);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";
    for (const chunk of chunks) {
      const line = chunk.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      const data = line.slice(5).trim();
      if (!data) continue;
      try {
        handlers.onEvent(JSON.parse(data));
      } catch {
        handlers.onEvent({ type: "raw", data });
      }
    }
  }
}

export const fmtMs = (value?: number | null): string =>
  value === undefined || value === null || Number.isNaN(value) ? "—" : `${value.toFixed(value < 1 ? 4 : 3)} ms`;

export const fmtX = (value?: number | null): string =>
  value === undefined || value === null || Number.isNaN(value) ? "—" : `${value.toFixed(2)}×`;

export const fmtBytes = (value?: number | null): string => {
  if (value === undefined || value === null) return "—";
  if (value >= 2 ** 30) return `${(value / 2 ** 30).toFixed(2)} GiB`;
  if (value >= 2 ** 20) return `${(value / 2 ** 20).toFixed(1)} MiB`;
  if (value >= 1024) return `${(value / 1024).toFixed(1)} KiB`;
  return `${value} B`;
};

export const fmtPct = (value?: number | null): string =>
  value === undefined || value === null ? "—" : `${value.toFixed(1)}%`;
