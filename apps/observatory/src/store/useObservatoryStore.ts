import { create } from "zustand";
import { api, detectBackendPort } from "../api/client";
import {
  AttnFilterMode,
  AttnSliceResult,
  BackendKind,
  Breakpoint,
  BreakpointKind,
  ColorMode,
  DlaResult,
  HealthResponse,
  HistoryEntry,
  HistoryFilter,
  InspectorTab,
  InterventionSpec,
  LayerId,
  PrecisionKind,
  ProbePacket,
  SelectedHead,
  SessionState,
  WindowRequest,
  hasIntervention,
} from "../types/protocol";

export type ThemeMode = "dark" | "light";

const THEME_STORAGE_KEY = "lainv-obs-theme";

function applyThemeToDocument(theme: ThemeMode): void {
  if (typeof document !== "undefined") {
    document.documentElement.dataset.theme = theme;
    document.documentElement.classList.toggle("dark", theme === "dark");
  }
}

function readInitialTheme(): ThemeMode {
  if (typeof window === "undefined") return "dark";
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") {
      applyThemeToDocument(saved);
      return saved;
    }
  } catch {
    // ignore storage access errors
  }
  applyThemeToDocument("dark");
  return "dark";
}

// Race-safe sequencing so rapid stepping/auto-probing only commits the latest response
let probeRequestSeq = 0;
let autoBootStarted = false;
let scenarioRunLock = false;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

async function waitForVmPause(timeoutMs = 8000): Promise<SessionState | null> {
  const deadline = Date.now() + timeoutMs;
  let lastState: SessionState | null = null;
  while (Date.now() < deadline) {
    try {
      const st = await api.state();
      lastState = st;
      if (!st.running || st.paused || st.halted) {
        return st;
      }
    } catch {
      return lastState;
    }
    await sleep(60);
  }
  try {
    return await api.control({ action: "pause" });
  } catch {
    return lastState;
  }
}

export interface ObservatoryStore {
  // Appearance
  theme: ThemeMode;
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;

  // Navigation & connectivity
  activeLayer: LayerId;
  inspectorTab: InspectorTab;
  backendPort: number;
  connected: boolean;
  wsConnected: boolean;
  health: HealthResponse | null;
  errorBanner: string | null;

  // VM & debugger state
  sessionState: SessionState | null;
  history: HistoryEntry[];
  historyTotal: number;
  historyFilter: HistoryFilter;
  breakpoints: Breakpoint[];
  selectedEntry: HistoryEntry | null;
  uartOutput: string;
  precision: PrecisionKind;

  // Probe & mechanistic analysis
  probePacket: ProbePacket | null;
  dlaResult: DlaResult | null;
  attnSlice: AttnSliceResult | null;
  interventionSpec: InterventionSpec | null;
  isProbing: boolean;
  isLoadingDla: boolean;
  isLoadingAction: boolean;
  scenarioBusy: "raw" | "branch" | "navios" | null;

  // Playback & Time-Travel (Transformer internal loop player)
  halfStep: number; // 0..2*T (default 0..24)
  isPlaying: boolean;
  playSpeedMs: number; // ms per half-step

  // Shared visualization focus state (consumed by Workspace01Inspect & SiliconScene)
  colorMode: ColorMode;
  selectedHead: SelectedHead | null;
  selectedLane: number; // 0..3
  selectedBit: number; // 0..31
  selectedSlot: number | null; // 0..171
  attnThreshold: number; // default 0.08
  attnFilterMode: AttnFilterMode;

  // Simple setters
  setActiveLayer: (layer: LayerId) => void;
  setInspectorTab: (tab: InspectorTab) => void;
  setHalfStep: (h: number) => void;
  stepHalfStep: (delta: number) => void;
  setIsPlaying: (playing: boolean) => void;
  setPlaySpeedMs: (ms: number) => void;
  setColorMode: (mode: ColorMode) => void;
  setSelectedHead: (head: SelectedHead | null) => void;
  setSelectedLane: (lane: number) => void;
  setSelectedBit: (bit: number) => void;
  setSelectedSlot: (slot: number | null) => void;
  setAttnThreshold: (threshold: number) => void;
  setAttnFilterMode: (mode: AttnFilterMode) => void;
  setPrecision: (precision: PrecisionKind) => void;
  setInterventionSpec: (spec: InterventionSpec | null) => void;
  setErrorBanner: (err: string | null) => void;

  // Helpers & inline intervention controls
  isHeadAblated: (sublayer: 0 | 1, kind: "sa" | "ca", head: number) => boolean;
  toggleHeadAblation: (sublayer: 0 | 1, kind: "sa" | "ca", head: number) => Promise<void>;
  clearIntervention: () => Promise<void>;

  // Async actions
  init: () => Promise<() => void>;
  refreshHealth: () => Promise<void>;
  refreshState: () => Promise<void>;
  refreshHistory: (filter?: HistoryFilter, offset?: number, limit?: number) => Promise<void>;
  loadPreset: (presetId: string, backend?: BackendKind, diskPath?: string | null) => Promise<void>;
  loadCustom: (elfPath: string, diskPath: string | null, backend: BackendKind, ramMb?: number) => Promise<void>;
  control: (
    action: "run" | "pause" | "step" | "reset" | "fast_raw" | "fast_branch" | "set_backend",
    maxWindows?: number,
    backend?: BackendKind,
  ) => Promise<void>;
  stepAndProbe: () => Promise<void>;
  probeCurrentWindow: (overrideEntry?: HistoryEntry | null, overrideIntervention?: InterventionSpec | null) => Promise<void>;
  runIntervention: (spec: InterventionSpec) => Promise<void>;
  applyInterventionToVm: () => Promise<void>;
  fetchDla: (lane?: number, bit?: number) => Promise<void>;
  fetchAttnSlice: (halfStep?: number, kind?: "sa" | "ca", head?: number) => Promise<void>;
  sendUart: (text: string) => Promise<void>;
  manageBreakpoints: (params: {
    action: "list" | "add" | "toggle" | "delete" | "clear";
    id?: number;
    enabled?: boolean;
    kind?: BreakpointKind;
  }) => Promise<void>;
  saveCheckpoint: (label: string) => Promise<void>;
  restoreCheckpoint: (id: number | string) => Promise<void>;
  restoreCleanAndResume: () => Promise<void>;
  selectHistoryEntry: (entry: HistoryEntry, autoProbe?: boolean) => Promise<void>;

  // Guided one-click scenarios
  startScenarioRaw: () => Promise<void>;
  startScenarioBranch: () => Promise<void>;
  startScenarioNavios: () => Promise<void>;

  // Cross-workspace navigation
  jumpToDivergingBit: (lane: number, bit: number, halfStep: number, targetLayer?: LayerId) => void;
  inspectBitInStudio: (lane: number, bit: number) => void;
  jumpToBitInLayer03: (lane: number, bit: number) => void;
}

const DEFAULT_UART_CAP = 32768;

function appendUart(prev: string, chunk: string): string {
  if (!chunk) return prev;
  const next = prev + chunk;
  return next.length > DEFAULT_UART_CAP ? next.slice(next.length - DEFAULT_UART_CAP) : next;
}

export const useObservatoryStore = create<ObservatoryStore>((set, get) => ({
  theme: readInitialTheme(),
  setTheme: (theme) => {
    applyThemeToDocument(theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage access errors
    }
    set({ theme });
  },
  toggleTheme: () => {
    const next: ThemeMode = get().theme === "dark" ? "light" : "dark";
    get().setTheme(next);
  },

  activeLayer: 0,
  inspectorTab: "heads",
  backendPort: 18765,
  connected: false,
  wsConnected: false,
  health: null,
  errorBanner: null,

  sessionState: null,
  history: [],
  historyTotal: 0,
  historyFilter: "all",
  breakpoints: [],
  selectedEntry: null,
  uartOutput: "",
  precision: "fp32",

  probePacket: null,
  dlaResult: null,
  attnSlice: null,
  interventionSpec: null,
  isProbing: false,
  isLoadingDla: false,
  isLoadingAction: false,
  scenarioBusy: null,

  halfStep: 24,
  isPlaying: false,
  playSpeedMs: 260,

  colorMode: "activation",
  selectedHead: { kind: "sa", sublayer: 0, head: 2 },
  selectedLane: 1,
  selectedBit: 0,
  selectedSlot: null,
  attnThreshold: 0.08,
  attnFilterMode: "all",

  setActiveLayer: (activeLayer) => set({ activeLayer }),
  setInspectorTab: (inspectorTab) => set({ inspectorTab }),
  setHalfStep: (h) => {
    const maxH = get().probePacket ? get().probePacket!.numHalfSteps - 1 : 24;
    set({ halfStep: Math.max(0, Math.min(maxH, Math.round(h))) });
  },
  stepHalfStep: (delta) => {
    const cur = get().halfStep;
    const maxH = get().probePacket ? get().probePacket!.numHalfSteps - 1 : 24;
    set({ halfStep: Math.max(0, Math.min(maxH, cur + delta)) });
  },
  setIsPlaying: (isPlaying) => set({ isPlaying }),
  setPlaySpeedMs: (playSpeedMs) => set({ playSpeedMs }),
  setColorMode: (colorMode) => set({ colorMode }),
  setSelectedHead: (selectedHead) => set({ selectedHead }),
  setSelectedLane: (selectedLane) => set({ selectedLane: Math.max(0, Math.min(3, selectedLane)) }),
  setSelectedBit: (selectedBit) => set({ selectedBit: Math.max(0, Math.min(31, selectedBit)) }),
  setSelectedSlot: (selectedSlot) => {
    if (selectedSlot != null && selectedSlot >= 0 && selectedSlot < 128) {
      set({
        selectedSlot,
        selectedLane: Math.floor(selectedSlot / 32),
        selectedBit: selectedSlot % 32,
      });
    } else {
      set({ selectedSlot });
    }
  },
  setAttnThreshold: (attnThreshold) => set({ attnThreshold }),
  setAttnFilterMode: (attnFilterMode) => set({ attnFilterMode }),
  setPrecision: (precision) => set({ precision }),
  setInterventionSpec: (interventionSpec) => set({ interventionSpec }),
  setErrorBanner: (errorBanner) => set({ errorBanner }),

  isHeadAblated: (sublayer, kind, head) => {
    const ablations = get().interventionSpec?.head_ablations;
    if (!ablations || ablations.length === 0) return false;
    return ablations.some(
      (a) => a.sublayer === sublayer && a.kind === kind && a.head === head,
    );
  },

  toggleHeadAblation: async (sublayer, kind, head) => {
    const cur = get().interventionSpec;
    const prevAblations = cur?.head_ablations ?? [];
    const exists = prevAblations.some(
      (a) => a.sublayer === sublayer && a.kind === kind && a.head === head,
    );
    const nextAblations = exists
      ? prevAblations.filter(
          (a) => !(a.sublayer === sublayer && a.kind === kind && a.head === head),
        )
      : [
          ...prevAblations,
          {
            loop_start: 0,
            loop_end: Math.max(0, (cur?.num_loops ?? 12) - 1),
            sublayer,
            kind,
            head,
            mode: "zero" as const,
          },
        ];

    const candidate: InterventionSpec = {
      num_loops: cur?.num_loops ?? 12,
      head_ablations: nextAblations,
      slot_interventions: cur?.slot_interventions,
    };
    const nextSpec = hasIntervention(candidate) ? candidate : null;
    set({
      interventionSpec: nextSpec,
      // When clearing the last intervention, step away from difference mode smoothly
      colorMode: !nextSpec && get().colorMode === "difference" ? "activation" : get().colorMode,
    });
    await get().probeCurrentWindow(undefined, nextSpec);
  },

  clearIntervention: async () => {
    set({
      interventionSpec: null,
      colorMode: get().colorMode === "difference" ? "activation" : get().colorMode,
    });
    const entry = get().selectedEntry ?? get().sessionState?.last_entry ?? null;
    if (entry) {
      await get().probeCurrentWindow(entry, null);
    }
  },

  init: async () => {
    const port = await detectBackendPort();
    set({ backendPort: port });

    await get().refreshHealth();
    await get().refreshState();
    await get().refreshHistory("all", 0, 200);

    const cleanup = api.connectWs(
      (ev) => {
        if (ev.type === "uart" && ev.text) {
          set((s) => ({ uartOutput: appendUart(s.uartOutput, ev.text ?? "") }));
        } else if (ev.type === "tick") {
          set((s) => {
            const prev = s.sessionState;
            if (!prev) return s;
            return {
              sessionState: {
                ...prev,
                pc: ev.pc ?? prev.pc,
                window_idx: ev.window_idx ?? prev.window_idx,
                stats: ev.stats ?? prev.stats,
                ...(ev.state ?? {}),
              },
            };
          });
        } else if (ev.type === "paused" || ev.type === "halted" || ev.type === "state") {
          void (async () => {
            await get().refreshState();
            await get().refreshHistory(get().historyFilter, 0, 200);
            if ((ev.type === "paused" || ev.type === "halted") && !scenarioRunLock) {
              const st = get().sessionState;
              const entry = st?.last_entry ?? null;
              if (entry && entry.window_idx !== get().probePacket?.header?.window_idx) {
                void get().probeCurrentWindow(entry);
              }
            }
          })();
        } else if (ev.type === "error" && ev.message) {
          set({ errorBanner: ev.message });
        }
      },
      (wsConnected) => set({ wsConnected }),
    );

    // Zero-blank cold start: if connected and no ELF loaded yet, auto-boot quicksort to first raw_depth >= 2 window
    if (!autoBootStarted && get().connected) {
      autoBootStarted = true;
      const st = get().sessionState;
      if (st && !st.loaded) {
        scenarioRunLock = true;
        set({ isLoadingAction: true });
        try {
          const loaded = await api.load({ preset: "quicksort", backend: "ref" });
          set({
            sessionState: loaded,
            selectedEntry: loaded.last_entry ?? null,
            breakpoints: loaded.breakpoints ?? [],
            uartOutput: loaded.uart_tail ?? "",
            interventionSpec: null,
          });
          // Add temp breakpoint raw_hazard { min_depth: 2 } -> run(500) -> remove temp breakpoint
          const beforeIds = new Set((loaded.breakpoints ?? []).map((b) => b.id));
          let tempBpId: number | null = null;
          let finalState = loaded;
          try {
            const added = await api.breakpoints({
              action: "add",
              enabled: true,
              kind: { type: "raw_hazard", min_depth: 2, dual_raw_only: false },
            });
            const created = added.breakpoints.find((b) => !beforeIds.has(b.id));
            tempBpId = created?.id ?? null;
            set({ breakpoints: added.breakpoints });

            await api.control({ action: "run", max_windows: 500 });
            const paused = await waitForVmPause(6000);
            if (paused) finalState = paused;
          } finally {
            if (tempBpId != null) {
              const res = await api.breakpoints({ action: "delete", id: tempBpId }).catch(() => null);
              if (res) set({ breakpoints: res.breakpoints });
            }
          }

          // Fallback to fast_raw if no raw_depth >= 2 window was hit
          if (!finalState.last_entry || finalState.last_entry.raw_depth < 2) {
            finalState = await api.control({ action: "fast_raw" }).catch(() => finalState);
          }

          set({
            sessionState: finalState,
            selectedEntry: finalState.last_entry ?? null,
            uartOutput: finalState.uart_tail ?? "",
          });
          await get().refreshHistory("all", 0, 200);
          if (finalState.last_entry) {
            void get().probeCurrentWindow(finalState.last_entry, null);
          }
        } catch (e) {
          set({ errorBanner: e instanceof Error ? e.message : String(e) });
        } finally {
          scenarioRunLock = false;
          set({ isLoadingAction: false });
        }
      } else if (st?.loaded && !get().probePacket && st.last_entry) {
        void get().probeCurrentWindow(st.last_entry);
      }
    }

    return cleanup;
  },

  refreshHealth: async () => {
    try {
      const health = await api.health();
      set({ health, connected: true, errorBanner: null });
    } catch (e) {
      set({ connected: false, errorBanner: e instanceof Error ? e.message : String(e) });
    }
  },

  refreshState: async () => {
    try {
      const st = await api.state();
      set((s) => ({
        sessionState: st,
        connected: true,
        breakpoints: st.breakpoints ?? s.breakpoints,
        uartOutput: st.uart_tail != null ? st.uart_tail : s.uartOutput,
        selectedEntry: s.selectedEntry ?? st.last_entry ?? null,
      }));
    } catch (e) {
      set({ connected: false, errorBanner: e instanceof Error ? e.message : String(e) });
    }
  },

  refreshHistory: async (filter, offset = 0, limit = 200) => {
    const f = filter ?? get().historyFilter;
    try {
      const page = await api.history({ filter: f, offset, limit });
      set({
        history: page.entries,
        historyTotal: page.total,
        historyFilter: f,
      });
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    }
  },

  loadPreset: async (presetId, backend, diskPath) => {
    set({ isLoadingAction: true, errorBanner: null });
    try {
      const st = await api.load({
        preset: presetId,
        backend: backend ?? get().sessionState?.backend ?? "ref",
        disk_path: diskPath,
      });
      set({
        sessionState: st,
        selectedEntry: st.last_entry ?? null,
        breakpoints: st.breakpoints ?? [],
        uartOutput: st.uart_tail ?? "",
        dlaResult: null,
        attnSlice: null,
        interventionSpec: null,
        colorMode: get().colorMode === "difference" ? "activation" : get().colorMode,
      });
      await get().refreshHistory(get().historyFilter, 0, 200);
      if (st.last_entry) {
        void get().probeCurrentWindow(st.last_entry, null);
      } else {
        set({ probePacket: null });
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ isLoadingAction: false });
    }
  },

  loadCustom: async (elfPath, diskPath, backend, ramMb) => {
    set({ isLoadingAction: true, errorBanner: null });
    try {
      const st = await api.load({
        elf_path: elfPath,
        disk_path: diskPath || null,
        backend,
        ram_mb: ramMb,
      });
      set({
        sessionState: st,
        selectedEntry: st.last_entry ?? null,
        breakpoints: st.breakpoints ?? [],
        uartOutput: st.uart_tail ?? "",
        dlaResult: null,
        attnSlice: null,
        interventionSpec: null,
        colorMode: get().colorMode === "difference" ? "activation" : get().colorMode,
      });
      await get().refreshHistory(get().historyFilter, 0, 200);
      if (st.last_entry) {
        void get().probeCurrentWindow(st.last_entry, null);
      } else {
        set({ probePacket: null });
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ isLoadingAction: false });
    }
  },

  control: async (action, maxWindows, backend) => {
    set({ isLoadingAction: true, errorBanner: null });
    try {
      const st = await api.control({ action, max_windows: maxWindows, backend });
      set({
        sessionState: st,
        selectedEntry: st.last_entry ?? get().selectedEntry,
        breakpoints: st.breakpoints ?? get().breakpoints,
        uartOutput: st.uart_tail ?? get().uartOutput,
      });
      if (action !== "run" && action !== "set_backend") {
        await get().refreshHistory(get().historyFilter, 0, 200);
      }
      // Auto-probe on every pause/step/fast-forward/reset event (keep previous frame while loading)
      const shouldAutoProbe =
        action === "step" ||
        action === "fast_raw" ||
        action === "fast_branch" ||
        action === "pause" ||
        action === "reset" ||
        (action === "run" && (!st.running || st.paused || st.halted));
      if (shouldAutoProbe && st.last_entry) {
        void get().probeCurrentWindow(st.last_entry);
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ isLoadingAction: false });
    }
  },

  stepAndProbe: async () => {
    await get().control("step");
  },

  probeCurrentWindow: async (overrideEntry, overrideIntervention) => {
    const entry = overrideEntry ?? get().selectedEntry ?? get().sessionState?.last_entry ?? null;
    if (!entry) {
      set({ errorBanner: "当前没有可探测的执行窗口，请先加载程序并单步执行。" });
      return;
    }
    const intervention =
      overrideIntervention !== undefined ? overrideIntervention : get().interventionSpec;
    const seq = ++probeRequestSeq;
    const prevWindowIdx = get().probePacket?.header?.window_idx;
    const isSameWindow = prevWindowIdx === entry.window_idx;

    // Never clear probePacket to null — keep showing the previous frame smoothly while in flight
    set({
      isProbing: true,
      errorBanner: null,
      selectedEntry: entry,
    });
    try {
      const packet = await api.probe({
        window_idx: entry.window_idx,
        request: entry.request,
        fast_response: entry.response,
        precision: get().precision,
        top_k_attn: 6,
        attn_threshold: 0.05,
        intervention: intervention ?? undefined,
        compare_with_clean: Boolean(intervention),
      });
      // Ignore stale responses if a newer probe has been issued
      if (seq !== probeRequestSeq) return;
      const maxH = packet.numHalfSteps - 1;
      set((s) => ({
        probePacket: packet,
        halfStep: Math.min(s.halfStep, maxH),
        dlaResult: isSameWindow ? s.dlaResult : null,
      }));
    } catch (e) {
      if (seq !== probeRequestSeq) return;
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      if (seq === probeRequestSeq) {
        set({ isProbing: false });
      }
    }
  },

  runIntervention: async (spec) => {
    set({ interventionSpec: spec });
    await get().probeCurrentWindow(undefined, spec);
  },

  applyInterventionToVm: async () => {
    const pkt = get().probePacket;
    const resp = pkt?.header?.intervened_response;
    if (!resp) {
      set({ errorBanner: "请先运行一次因果干预，再将结果应用到虚拟机。" });
      return;
    }
    set({ isLoadingAction: true, errorBanner: null });
    try {
      const st = await api.applyIntervention({
        response: resp,
        window_idx: pkt.header.window_idx,
      });
      set({
        sessionState: st,
        selectedEntry: st.last_entry ?? get().selectedEntry,
      });
      await get().refreshHistory(get().historyFilter, 0, 200);
      if (st.last_entry) {
        void get().probeCurrentWindow(st.last_entry);
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ isLoadingAction: false });
    }
  },

  fetchDla: async (lane, bit) => {
    const targetLane = lane ?? get().selectedLane;
    const targetBit = bit ?? get().selectedBit;
    const entry = get().selectedEntry ?? get().sessionState?.last_entry;
    const req: WindowRequest | null = entry?.request ?? get().probePacket?.header?.request ?? null;
    if (!req) {
      set({ errorBanner: "请先选择并探测一个执行窗口，再计算 DLA 归因。" });
      return;
    }
    set({ isLoadingDla: true, errorBanner: null, selectedLane: targetLane, selectedBit: targetBit });
    try {
      const res = await api.probeDla({
        request: req,
        lane: targetLane,
        bit: targetBit,
        intervention: get().interventionSpec ?? undefined,
      });
      set({ dlaResult: res });
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ isLoadingDla: false });
    }
  },

  fetchAttnSlice: async (halfStep, kind, head) => {
    const entry = get().selectedEntry ?? get().sessionState?.last_entry;
    const req = entry?.request ?? get().probePacket?.header?.request ?? null;
    if (!req) return;
    const sel = get().selectedHead ?? { kind: "sa", sublayer: 0, head: 2 };
    try {
      const res = await api.probeAttnSlice({
        request: req,
        half_step: halfStep ?? get().halfStep,
        kind: kind ?? sel.kind,
        head: head ?? sel.head,
        intervention: get().interventionSpec ?? undefined,
      });
      set({ attnSlice: res });
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    }
  },

  sendUart: async (text) => {
    try {
      await api.uart(text);
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    }
  },

  manageBreakpoints: async (params) => {
    try {
      const res = await api.breakpoints(params);
      set({ breakpoints: res.breakpoints });
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    }
  },

  saveCheckpoint: async (label) => {
    try {
      const st = await api.saveCheckpoint(label);
      set({ sessionState: st });
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    }
  },

  restoreCheckpoint: async (id) => {
    set({ isLoadingAction: true, errorBanner: null });
    try {
      const st = await api.restoreCheckpoint(id);
      set({
        sessionState: st,
        selectedEntry: st.last_entry ?? null,
        uartOutput: st.uart_tail ?? "",
        interventionSpec: null,
        dlaResult: null,
        colorMode: get().colorMode === "difference" ? "activation" : get().colorMode,
      });
      await get().refreshHistory(get().historyFilter, 0, 200);
      if (st.last_entry) {
        void get().probeCurrentWindow(st.last_entry, null);
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      set({ isLoadingAction: false });
    }
  },

  restoreCleanAndResume: async () => {
    const cps = get().sessionState?.checkpoints ?? [];
    const pre =
      [...cps].reverse().find((c) => c.label.toLowerCase().includes("pre-intervention")) ?? cps[0];
    if (!pre) {
      set({ errorBanner: "当前没有可恢复的原始快照检查点。" });
      return;
    }
    await get().restoreCheckpoint(pre.id);
  },

  selectHistoryEntry: async (entry, autoProbe = true) => {
    set({ selectedEntry: entry });
    if (autoProbe) {
      await get().probeCurrentWindow(entry);
    }
  },

  startScenarioRaw: async () => {
    if (scenarioRunLock) return;
    scenarioRunLock = true;
    set({ scenarioBusy: "raw", isLoadingAction: true, errorBanner: null });
    try {
      const loaded = await api.load({ preset: "quicksort", backend: "ref" });
      set({
        sessionState: loaded,
        selectedEntry: loaded.last_entry ?? null,
        breakpoints: loaded.breakpoints ?? [],
        uartOutput: loaded.uart_tail ?? "",
        interventionSpec: null,
        dlaResult: null,
      });

      const beforeIds = new Set((loaded.breakpoints ?? []).map((b) => b.id));
      let tempBpId: number | null = null;
      let finalState = loaded;
      try {
        const added = await api.breakpoints({
          action: "add",
          enabled: true,
          kind: { type: "raw_hazard", min_depth: 2, dual_raw_only: false },
        });
        const created = added.breakpoints.find((b) => !beforeIds.has(b.id));
        tempBpId = created?.id ?? null;
        set({ breakpoints: added.breakpoints });

        await api.control({ action: "run", max_windows: 500 });
        const paused = await waitForVmPause(6000);
        if (paused) finalState = paused;
      } finally {
        if (tempBpId != null) {
          const res = await api.breakpoints({ action: "delete", id: tempBpId }).catch(() => null);
          if (res) set({ breakpoints: res.breakpoints });
        }
      }

      if (!finalState.last_entry || finalState.last_entry.raw_depth < 2) {
        finalState = await api.control({ action: "fast_raw" }).catch(() => finalState);
      }

      set({
        sessionState: finalState,
        selectedEntry: finalState.last_entry ?? null,
        uartOutput: finalState.uart_tail ?? "",
        selectedHead: { kind: "sa", sublayer: 0, head: 2 },
        colorMode: "attention",
        inspectorTab: "heads",
        halfStep: 24,
        activeLayer: 1,
      });
      await get().refreshHistory("all", 0, 200);
      if (finalState.last_entry) {
        await get().probeCurrentWindow(finalState.last_entry, null);
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      scenarioRunLock = false;
      set({ scenarioBusy: null, isLoadingAction: false });
    }
  },

  startScenarioBranch: async () => {
    if (scenarioRunLock) return;
    scenarioRunLock = true;
    set({ scenarioBusy: "branch", isLoadingAction: true, errorBanner: null });
    try {
      const loaded = await api.load({ preset: "quicksort", backend: "ref" });
      set({
        sessionState: loaded,
        selectedEntry: loaded.last_entry ?? null,
        breakpoints: loaded.breakpoints ?? [],
        uartOutput: loaded.uart_tail ?? "",
        interventionSpec: null,
        dlaResult: null,
      });

      // Step 1 window past win #0 (jal) so we land on a conditional taken branch (e.g. win #97)
      let afterStep = await api.control({ action: "step" });
      const beforeIds = new Set((afterStep.breakpoints ?? []).map((b) => b.id));
      let tempBpId: number | null = null;
      let finalState = afterStep;
      try {
        const added = await api.breakpoints({
          action: "add",
          enabled: true,
          kind: { type: "branch_squash" },
        });
        const created = added.breakpoints.find((b) => !beforeIds.has(b.id));
        tempBpId = created?.id ?? null;
        set({ breakpoints: added.breakpoints });

        await api.control({ action: "run", max_windows: 500 });
        const paused = await waitForVmPause(6000);
        if (paused) finalState = paused;
      } finally {
        if (tempBpId != null) {
          const res = await api.breakpoints({ action: "delete", id: tempBpId }).catch(() => null);
          if (res) set({ breakpoints: res.breakpoints });
        }
      }

      if (!finalState.last_entry || !(finalState.last_entry.response.squashed_by_branch || finalState.last_entry.squashed_by_branch)) {
        finalState = await api.control({ action: "fast_branch" }).catch(() => finalState);
      }

      set({
        sessionState: finalState,
        selectedEntry: finalState.last_entry ?? null,
        uartOutput: finalState.uart_tail ?? "",
        colorMode: "activation",
        inspectorTab: "waveforms",
        halfStep: 24,
        activeLayer: 1,
      });
      await get().refreshHistory("all", 0, 200);
      if (finalState.last_entry) {
        await get().probeCurrentWindow(finalState.last_entry, null);
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      scenarioRunLock = false;
      set({ scenarioBusy: null, isLoadingAction: false });
    }
  },

  startScenarioNavios: async () => {
    if (scenarioRunLock) return;
    scenarioRunLock = true;
    set({ scenarioBusy: "navios", isLoadingAction: true, errorBanner: null });
    try {
      const naviosPreset = get().sessionState?.presets?.find((p) => p.id === "navios");
      const loaded = await api.load({
        preset: "navios",
        backend: "ref",
        disk_path: naviosPreset?.disk_path,
      });
      set({
        sessionState: loaded,
        selectedEntry: loaded.last_entry ?? null,
        breakpoints: loaded.breakpoints ?? [],
        uartOutput: loaded.uart_tail ?? "",
        interventionSpec: null,
        dlaResult: null,
        activeLayer: 0,
      });

      await api.control({ action: "run", max_windows: 25000 });
      const paused = await waitForVmPause(12000);
      const finalState = paused ?? (await api.state());
      set({
        sessionState: finalState,
        selectedEntry: finalState.last_entry ?? null,
        uartOutput: finalState.uart_tail ?? get().uartOutput,
        activeLayer: 0,
      });
      await get().refreshHistory("all", 0, 200);
      if (finalState.last_entry) {
        void get().probeCurrentWindow(finalState.last_entry, null);
      }
    } catch (e) {
      set({ errorBanner: e instanceof Error ? e.message : String(e) });
    } finally {
      scenarioRunLock = false;
      set({ scenarioBusy: null, isLoadingAction: false });
    }
  },

  jumpToDivergingBit: (lane, bit, halfStep, targetLayer = 1) => {
    const slot = lane * 32 + bit;
    set({
      selectedLane: lane,
      selectedBit: bit,
      selectedSlot: slot,
      halfStep,
      colorMode: "difference",
      activeLayer: targetLayer,
    });
  },

  inspectBitInStudio: (lane, bit) => {
    const slot = lane * 32 + bit;
    set({
      selectedLane: lane,
      selectedBit: bit,
      selectedSlot: slot,
      inspectorTab: "waveforms",
      activeLayer: 1,
    });
    if (get().probePacket) {
      void get().fetchDla(lane, bit);
    }
  },

  jumpToBitInLayer03: (lane, bit) => {
    get().inspectBitInStudio(lane, bit);
  },
}));
