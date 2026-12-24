"use client";
// Browser-side calls. They only ever go to this Next.js server (/api/...), which adds
// the session from the httpOnly cookie. No tokens or API keys exist in the browser.
import { useCallback, useEffect, useRef, useState } from "react";
import type { ChatEvent } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

function errorMessage(status: number, data: unknown): string {
  const detail = (data as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (status === 422) return "Some of the information sent was not valid.";
  return `Something went wrong (error ${status}). Please try again.`;
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  let resp: Response;
  try {
    resp = await fetch(`/api/${path}`, {
      ...init,
      headers: { "content-type": "application/json", ...init.headers },
    });
  } catch {
    throw new ApiError(0, "Can't reach the server. Check your connection and try again.");
  }
  if (resp.status === 401) {
    window.location.assign("/login?expired=1");
    throw new ApiError(401, "Your session has expired.");
  }
  const data = resp.status === 204 ? null : await resp.json().catch(() => null);
  if (!resp.ok) throw new ApiError(resp.status, errorMessage(resp.status, data));
  return data as T;
}

export function post<T>(path: string, body: unknown): Promise<T> {
  return api<T>(path, { method: "POST", body: JSON.stringify(body) });
}

type State<T> = { data: T | undefined; error: ApiError | undefined; loading: boolean };

// Loads `path` (null = don't load yet) and keeps loading / error / data in one place.
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<State<T>>({ data: undefined, error: undefined, loading: path !== null });
  const latest = useRef(path);
  latest.current = path;

  const reload = useCallback(async (quiet = false) => {
    if (latest.current === null) return;
    const requested = latest.current;
    if (!quiet) setState((s) => ({ ...s, loading: true, error: undefined }));
    try {
      const data = await api<T>(requested);
      if (latest.current === requested) setState({ data, error: undefined, loading: false });
    } catch (e) {
      if (latest.current === requested) setState((s) => ({ ...s, error: e as ApiError, loading: false }));
    }
  }, []);

  useEffect(() => {
    if (path === null) return;
    setState({ data: undefined, error: undefined, loading: true });
    void reload();
  }, [path, reload]);

  return { ...state, reload };
}

// Reads the server-sent events of POST /api/chat/stream.
export async function* chatStream(message: string, conversationId: string | null): AsyncGenerator<ChatEvent> {
  let resp: Response;
  try {
    resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ message, conversation_id: conversationId }),
    });
  } catch {
    throw new ApiError(0, "Can't reach the server. Check your connection and try again.");
  }
  if (resp.status === 401) {
    window.location.assign("/login?expired=1");
    throw new ApiError(401, "Your session has expired.");
  }
  if (!resp.ok || !resp.body) {
    throw new ApiError(resp.status, errorMessage(resp.status, await resp.json().catch(() => null)));
  }

  const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const line = chunk.split("\n").find((l) => l.startsWith("data: "));
      if (line) yield JSON.parse(line.slice(6)) as ChatEvent;
    }
  }
}
