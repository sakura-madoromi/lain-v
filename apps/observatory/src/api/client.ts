import {
  AttnSliceResult,
  BackendKind,
  Breakpoint,
  BreakpointKind,
  DlaResult,
  HealthResponse,
  HistoryEntry,
  HistoryFilter,
  HistoryPage,
  InterventionSpec,
  PrecisionKind,
  ProbePacket,
  SessionState,
  WindowRequest,
  WindowResponse,
  WsEvent,
  parseLvopPacket,
} from "../types/protocol";

declare global {
  interface Window {
    __LAINV_PORT__?: number;
  }
}

let resolvedPort: number | null = null;

function readPortFromEnv(): number {
  if (resolvedPort != null) return resolvedPort;
  if (typeof window !== "undefined") {
    if (typeof window.__LAINV_PORT__ === "number" && window.__LAINV_PORT__ > 0) {
      resolvedPort = window.__LAINV_PORT__;
      return resolvedPort;
    }
    const qp = new URLSearchParams(window.location.search).get("port");
    if (qp) {
      const parsed = Number(qp);
      if (Number.isFinite(parsed) && parsed > 0) {
        resolvedPort = parsed;
        return parsed;
      }
    }
  }
  resolvedPort = 18765;
  return resolvedPort;
}

export async function detectBackendPort(): Promise<number> {
  if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const port = await invoke<number>("get_backend_port");
      if (typeof port === "number" && port > 0) {
        resolvedPort = port;
        window.__LAINV_PORT__ = port;
        return port;
      }
    } catch {
      // Fallback to query/default port when running outside full Tauri command setup
    }
  }
  return readPortFromEnv();
}

export function getApiBase(): string {
  // In Vite dev mode without explicit ?port= or Tauri override, use same-origin proxy
  if (
    typeof window !== "undefined" &&
    window.__LAINV_PORT__ == null &&
    !new URLSearchParams(window.location.search).has("port") &&
    import.meta.env.DEV
  ) {
    return "";
  }
  return `http://127.0.0.1:${readPortFromEnv()}`;
}

export function getWsUrl(): string {
  if (
    typeof window !== "undefined" &&
    window.__LAINV_PORT__ == null &&
    !new URLSearchParams(window.location.search).has("port") &&
    import.meta.env.DEV
  ) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws/events`;
  }
  return `ws://127.0.0.1:${readPortFromEnv()}/ws/events`;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBase()}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`HTTP ${res.status} ${path}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health(): Promise<HealthResponse> {
    return fetchJson<HealthResponse>("/api/health");
  },

  state(): Promise<SessionState> {
    return fetchJson<SessionState>("/api/state");
  },

  load(params: {
    preset?: string;
    elf_path?: string;
    disk_path?: string | null;
    ram_mb?: number;
    backend?: BackendKind;
  }): Promise<SessionState> {
    return fetchJson<SessionState>("/api/load", {
      method: "POST",
      body: JSON.stringify(params),
    });
  },

  control(params: {
    action: "run" | "pause" | "step" | "reset" | "fast_raw" | "fast_branch" | "set_backend";
    max_windows?: number;
    backend?: BackendKind;
  }): Promise<SessionState> {
    return fetchJson<SessionState>("/api/control", {
      method: "POST",
      body: JSON.stringify(params),
    });
  },

  uart(text: string): Promise<{ ok: boolean; queued_bytes?: number }> {
    return fetchJson<{ ok: boolean; queued_bytes?: number }>("/api/uart", {
      method: "POST",
      body: JSON.stringify({ text }),
    });
  },

  breakpoints(params: {
    action: "list" | "add" | "toggle" | "delete" | "clear";
    id?: number;
    enabled?: boolean;
    kind?: BreakpointKind;
  }): Promise<{ breakpoints: Breakpoint[] }> {
    return fetchJson<{ breakpoints: Breakpoint[] }>("/api/breakpoints", {
      method: "POST",
      body: JSON.stringify(params),
    });
  },

  history(params: {
    filter?: HistoryFilter;
    offset?: number;
    limit?: number;
  }): Promise<HistoryPage> {
    const q = new URLSearchParams();
    if (params.filter) q.set("filter", params.filter);
    if (params.offset != null) q.set("offset", String(params.offset));
    if (params.limit != null) q.set("limit", String(params.limit));
    return fetchJson<HistoryPage>(`/api/history?${q.toString()}`);
  },

  saveCheckpoint(label: string): Promise<SessionState> {
    return fetchJson<SessionState>("/api/checkpoints/save", {
      method: "POST",
      body: JSON.stringify({ label }),
    });
  },

  restoreCheckpoint(id: number | string): Promise<SessionState> {
    return fetchJson<SessionState>("/api/checkpoints/restore", {
      method: "POST",
      body: JSON.stringify({ id }),
    });
  },

  async probe(params: {
    window_idx?: number;
    request?: WindowRequest;
    fast_response?: WindowResponse;
    precision?: PrecisionKind;
    top_k_attn?: number;
    attn_threshold?: number;
    intervention?: InterventionSpec | null;
    compare_with_clean?: boolean;
  }): Promise<ProbePacket> {
    const res = await fetch(`${getApiBase()}/api/probe`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => res.statusText);
      throw new Error(`HTTP ${res.status} /api/probe: ${text}`);
    }
    const buf = await res.arrayBuffer();
    return parseLvopPacket(buf);
  },

  probeDla(params: {
    request: WindowRequest;
    lane: number;
    bit: number;
    intervention?: InterventionSpec | null;
  }): Promise<DlaResult> {
    return fetchJson<DlaResult>("/api/probe/dla", {
      method: "POST",
      body: JSON.stringify(params),
    });
  },

  async probeAttnSlice(params: {
    request: WindowRequest;
    half_step: number;
    kind: "sa" | "ca";
    head: number;
    intervention?: InterventionSpec | null;
  }): Promise<AttnSliceResult> {
    const res = await fetch(`${getApiBase()}/api/probe/attn_slice`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => res.statusText);
      throw new Error(`HTTP ${res.status} /api/probe/attn_slice: ${text}`);
    }
    const buf = await res.arrayBuffer();
    const matrix = new Float32Array(buf);
    const cols = params.kind === "sa" ? 172 : 128;
    return {
      kind: params.kind,
      half_step: params.half_step,
      head: params.head,
      rows: 172,
      cols,
      matrix,
    };
  },

  applyIntervention(params: {
    response: WindowResponse;
    window_idx?: number;
  }): Promise<SessionState> {
    return fetchJson<SessionState>("/api/apply_intervention", {
      method: "POST",
      body: JSON.stringify(params),
    });
  },

  connectWs(onEvent: (ev: WsEvent) => void, onStatus?: (connected: boolean) => void): () => void {
    let ws: WebSocket | null = null;
    let closed = false;
    let timer: number | null = null;

    const connect = () => {
      if (closed) return;
      try {
        ws = new WebSocket(getWsUrl());
      } catch {
        onStatus?.(false);
        timer = window.setTimeout(connect, 1500);
        return;
      }

      ws.onopen = () => onStatus?.(true);
      ws.onmessage = (msg) => {
        try {
          const parsed = JSON.parse(String(msg.data)) as WsEvent;
          onEvent(parsed);
        } catch {
          // ignore malformed frames
        }
      };
      ws.onerror = () => {
        onStatus?.(false);
      };
      ws.onclose = () => {
        onStatus?.(false);
        if (!closed) {
          timer = window.setTimeout(connect, 1500);
        }
      };
    };

    connect();
    return () => {
      closed = true;
      if (timer != null) window.clearTimeout(timer);
      ws?.close();
    };
  },
};

export function entryToRequest(entry: HistoryEntry | null | undefined): WindowRequest | null {
  return entry?.request ?? null;
}
