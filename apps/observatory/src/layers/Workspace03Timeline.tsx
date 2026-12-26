import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  BookmarkPlus,
  History,
  Plus,
  RotateCcw,
  Trash2,
} from "lucide-react";
import { useObservatoryStore } from "../store/useObservatoryStore";
import { BreakpointKind, HistoryFilter, hex32 } from "../types/protocol";
import {
  FluentButton,
  PanelHeader,
  SegmentedControl,
  StatusBadge,
  ToggleSwitch,
  formatHalfStepShortZh,
  formatSlotZh,
} from "../components/Primitives";

type TimelineTab = "history" | "heatmap";
type UiHistoryFilter = HistoryFilter | "dual_raw";
type HeatMetric = "resid_norm" | "step_delta" | "diff_resid_norm";

const FILTERS: { id: UiHistoryFilter; label: string }[] = [
  { id: "all", label: "全部" },
  { id: "raw", label: "含 RAW" },
  { id: "dual_raw", label: "双 RAW" },
  { id: "branch", label: "分支冲刷" },
  { id: "mismatch", label: "Shadow 失配" },
  { id: "mdu", label: "MDU 乘除" },
];

function formatBpKindZh(kind: BreakpointKind): string {
  switch (kind.type) {
    case "pc":
      return `PC 地址等于 ${hex32(kind.addr)}`;
    case "window_index":
      return `窗口编号 #${kind.index}`;
    case "raw_hazard":
      return kind.dual_raw_only
        ? `双 RAW 依赖（深度 ≥ ${kind.min_depth}）`
        : `RAW 依赖（深度 ≥ ${kind.min_depth}）`;
    case "branch_squash":
      return "发生分支冲刷";
    case "shadow_mismatch":
      return "发生 Shadow 失配";
    case "mdu_op":
      return "包含 MDU 乘除指令";
    case "uart_contains":
      return `UART 输出包含「${kind.needle}」`;
  }
}

function heatColor(t: number, isDiff: boolean, isDark: boolean): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (isDiff) {
    if (isDark) {
      if (x < 0.5) {
        const k = x / 0.5;
        return [Math.round(30 + k * 195), Math.round(28 + k * 20), Math.round(34 + k * 34)];
      }
      const k = (x - 0.5) / 0.5;
      return [Math.round(225 + k * 30), Math.round(48 + k * 140), Math.round(68 + k * 130)];
    }
    if (x < 0.5) {
      const k = x / 0.5;
      return [Math.round(244 - k * 12), Math.round(246 - k * 116), Math.round(249 - k * 122)];
    }
    const k = (x - 0.5) / 0.5;
    return [Math.round(232 - k * 36), Math.round(130 - k * 87), Math.round(127 - k * 99)];
  }
  if (isDark) {
    if (x < 0.45) {
      const k = x / 0.45;
      return [Math.round(28 + k * 18), Math.round(32 + k * 66), Math.round(42 + k * 102)];
    }
    if (x < 0.8) {
      const k = (x - 0.45) / 0.35;
      return [Math.round(46 + k * 50), Math.round(98 + k * 107), Math.round(144 + k * 111)];
    }
    const k = (x - 0.8) / 0.2;
    return [Math.round(96 + k * 140), Math.round(205 + k * 42), 255];
  }
  if (x < 0.45) {
    const k = x / 0.45;
    return [Math.round(240 - k * 84), Math.round(244 - k * 44), Math.round(250 - k * 10)];
  }
  if (x < 0.8) {
    const k = (x - 0.45) / 0.35;
    return [Math.round(156 - k * 156), Math.round(200 - k * 97), Math.round(240 - k * 48)];
  }
  const k = (x - 0.8) / 0.2;
  return [0, Math.round(103 - k * 55), Math.round(192 - k * 64)];
}

export function Workspace03Timeline() {
  const history = useObservatoryStore((s) => s.history);
  const historyTotal = useObservatoryStore((s) => s.historyTotal);
  const historyFilter = useObservatoryStore((s) => s.historyFilter);
  const selectedEntry = useObservatoryStore((s) => s.selectedEntry);
  const breakpoints = useObservatoryStore((s) => s.breakpoints);
  const sessionState = useObservatoryStore((s) => s.sessionState);
  const probePacket = useObservatoryStore((s) => s.probePacket);
  const halfStep = useObservatoryStore((s) => s.halfStep);
  const selectedLane = useObservatoryStore((s) => s.selectedLane);
  const selectedBit = useObservatoryStore((s) => s.selectedBit);
  const selectedSlot = useObservatoryStore((s) => s.selectedSlot);
  const theme = useObservatoryStore((s) => s.theme);

  const refreshHistory = useObservatoryStore((s) => s.refreshHistory);
  const selectHistoryEntry = useObservatoryStore((s) => s.selectHistoryEntry);
  const manageBreakpoints = useObservatoryStore((s) => s.manageBreakpoints);
  const saveCheckpoint = useObservatoryStore((s) => s.saveCheckpoint);
  const restoreCheckpoint = useObservatoryStore((s) => s.restoreCheckpoint);
  const setActiveLayer = useObservatoryStore((s) => s.setActiveLayer);
  const setSelectedSlot = useObservatoryStore((s) => s.setSelectedSlot);
  const setHalfStep = useObservatoryStore((s) => s.setHalfStep);

  const minimapRef = useRef<HTMLCanvasElement | null>(null);
  const heatmapRef = useRef<HTMLCanvasElement | null>(null);

  const [tab, setTab] = useState<TimelineTab>("history");
  const [uiFilter, setUiFilter] = useState<UiHistoryFilter>(historyFilter);
  const [heatMetric, setHeatMetric] = useState<HeatMetric>("resid_norm");
  const [bpType, setBpType] = useState<BreakpointKind["type"]>("raw_hazard");
  const [bpVal, setBpVal] = useState("1");
  const [cpLabel, setCpLabel] = useState("");

  const isDark = theme === "dark";
  const H = probePacket?.numHalfSteps ?? 25;

  useEffect(() => {
    const backendFilter: HistoryFilter = uiFilter === "dual_raw" ? "raw" : uiFilter;
    void refreshHistory(backendFilter, 0, 200);
  }, [uiFilter, refreshHistory]);

  const visibleHistory = useMemo(() => {
    if (uiFilter === "dual_raw") {
      return history.filter((e) => e.is_dual_raw);
    }
    return history;
  }, [history, uiFilter]);

  // Draw History Minimap Ribbon (theme-aware)
  useEffect(() => {
    if (tab !== "history") return;
    const canvas = minimapRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = 720;
    const Ht = 34;
    canvas.width = W;
    canvas.height = Ht;
    ctx.fillStyle = isDark ? "#1C1C1C" : "#F0F2F5";
    ctx.fillRect(0, 0, W, Ht);

    if (visibleHistory.length === 0) return;
    const barW = Math.max(2, W / visibleHistory.length);
    for (let i = 0; i < visibleHistory.length; i++) {
      const e = visibleHistory[i];
      const x = (i / visibleHistory.length) * W;
      if (e.raw_depth > 0) {
        const h = Math.min(Ht, 6 + e.raw_depth * 7);
        ctx.fillStyle = e.is_dual_raw
          ? isDark
            ? "#F5B942"
            : "#C27803"
          : isDark
            ? "#60CDFF"
            : "#0067C0";
        ctx.fillRect(x, Ht - h, barW, h);
      }
      if (e.response.squashed_by_branch || e.squashed_by_branch) {
        ctx.fillStyle = isDark ? "#FF8A96" : "#C42B1C";
        ctx.fillRect(x, 0, Math.max(2, barW), 8);
      }
      if (e.shadow_diffs && e.shadow_diffs.length > 0) {
        ctx.fillStyle = "#E81123";
        ctx.fillRect(x, 0, Math.max(2.5, barW), Ht);
      }
    }
  }, [tab, visibleHistory, isDark]);

  // Draw 172 × H Residual Heatmap
  useEffect(() => {
    if (tab !== "heatmap") return;
    const canvas = heatmapRef.current;
    if (!canvas || !probePacket) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const metric =
      heatMetric === "diff_resid_norm" && !probePacket.diffResidNorm
        ? "resid_norm"
        : heatMetric;
    const data =
      metric === "diff_resid_norm"
        ? probePacket.diffResidNorm!
        : metric === "step_delta"
          ? probePacket.stepDelta
          : probePacket.residNorm;

    const width = H;
    const height = 172;
    canvas.width = width;
    canvas.height = height;
    const img = ctx.createImageData(width, height);

    let maxVal = 1e-6;
    for (let i = 0; i < data.length; i++) {
      if (data[i] > maxVal) maxVal = data[i];
    }

    const isDiff = metric === "diff_resid_norm";
    for (let s = 0; s < 172; s++) {
      for (let h = 0; h < H; h++) {
        const val = data[h * 172 + s];
        const norm = isDiff ? Math.min(1, val / Math.max(0.5, maxVal)) : val / maxVal;
        const [r, g, b] = heatColor(norm, isDiff, isDark);
        const p = (s * width + h) * 4;
        img.data[p] = r;
        img.data[p + 1] = g;
        img.data[p + 2] = b;
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [tab, probePacket, H, heatMetric, isDark]);

  const handleAddBp = async () => {
    let kind: BreakpointKind;
    if (bpType === "pc") {
      const addr = bpVal.trim().startsWith("0x") ? parseInt(bpVal.trim(), 16) : Number(bpVal.trim());
      kind = { type: "pc", addr: Number.isFinite(addr) ? addr >>> 0 : 0 };
    } else if (bpType === "window_index") {
      kind = { type: "window_index", index: Math.max(0, Number(bpVal) || 0) };
    } else if (bpType === "raw_hazard") {
      kind = {
        type: "raw_hazard",
        min_depth: Math.max(1, Number(bpVal) || 1),
        dual_raw_only: false,
      };
    } else if (bpType === "uart_contains") {
      kind = { type: "uart_contains", needle: bpVal.trim() || "OK" };
    } else if (bpType === "branch_squash") {
      kind = { type: "branch_squash" };
    } else if (bpType === "mdu_op") {
      kind = { type: "mdu_op" };
    } else {
      kind = { type: "shadow_mismatch" };
    }
    await manageBreakpoints({ action: "add", kind });
  };

  const checkpoints = sessionState?.checkpoints ?? [];

  return (
    <div className="grid h-full grid-cols-1 xl:grid-cols-12 gap-3.5 overflow-hidden p-4">
      {/* Left 8 cols: Tabbed History Table / 172 × H Residual Heatmap */}
      <div className="xl:col-span-8 fluent-card flex flex-col min-h-0 overflow-hidden">
        <PanelHeader
          title={
            tab === "history"
              ? `执行历史（${visibleHistory.length} / ${historyTotal}）`
              : `172 × ${H} 残差热力图`
          }
          subtitle={
            tab === "history"
              ? "单击行自动重探针；双击行或点击「剖析」跳转至剖析台"
              : "点击任意单元格即可定位槽位与时间半步，并可跳转剖析台"
          }
          right={
            <div className="flex items-center gap-2 flex-wrap">
              <SegmentedControl<TimelineTab>
                ariaLabel="时间线视图"
                value={tab}
                onChange={setTab}
                options={[
                  { id: "history", label: "执行历史" },
                  { id: "heatmap", label: `172 × ${H} 残差热力图` },
                ]}
              />
            </div>
          }
        />

        {tab === "history" ? (
          <>
            {/* Filter bar + Minimap Ribbon */}
            <div
              className="px-4 py-2.5 shrink-0 space-y-2"
              style={{
                borderBottom: "1px solid var(--divider-subtle)",
                backgroundColor: "var(--well-bg-subtle)",
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <SegmentedControl<UiHistoryFilter>
                  ariaLabel="历史筛选条件"
                  value={uiFilter}
                  onChange={setUiFilter}
                  options={FILTERS}
                />
                <span className="flex items-center gap-3 text-[11px]" style={{ color: "var(--text-muted)" }}>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2.5 w-2.5 rounded-[2px]" style={{ backgroundColor: "var(--accent)" }} />
                    RAW 依赖
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2.5 w-2.5 rounded-[2px]" style={{ backgroundColor: "var(--amber-fg)" }} />
                    双 RAW
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2.5 w-2.5 rounded-[2px]" style={{ backgroundColor: "var(--crimson-fg)" }} />
                    分支冲刷
                  </span>
                </span>
              </div>
              <canvas
                ref={minimapRef}
                onClick={(e) => {
                  if (visibleHistory.length === 0) return;
                  const rect = e.currentTarget.getBoundingClientRect();
                  const idx = Math.max(
                    0,
                    Math.min(
                      visibleHistory.length - 1,
                      Math.floor(((e.clientX - rect.left) / rect.width) * visibleHistory.length),
                    ),
                  );
                  void selectHistoryEntry(visibleHistory[idx], true);
                }}
                className="w-full h-[34px] rounded-[6px] border cursor-pointer"
                style={{ borderColor: "var(--divider)" }}
                title="点击微缩条跳转到对应执行窗口（自动重探针）"
              />
            </div>

            {/* History Table */}
            <div className="flex-1 min-h-0 overflow-auto">
              <table className="w-full border-collapse text-[12px]">
                <thead
                  className="sticky top-0 z-10 text-[12px] font-medium"
                  style={{
                    backgroundColor: "var(--card-bg)",
                    color: "var(--text-muted)",
                    borderBottom: "1px solid var(--divider)",
                  }}
                >
                  <tr>
                    <th className="px-3.5 py-2 text-left">窗口</th>
                    <th className="px-2.5 py-2 text-left">PC 地址</th>
                    <th className="px-2.5 py-2 text-left">Lane 0 反汇编</th>
                    <th className="px-2.5 py-2 text-center">提交指令</th>
                    <th className="px-2.5 py-2 text-center">RAW 深度</th>
                    <th className="px-2.5 py-2 text-right">标记</th>
                    <th className="px-3.5 py-2 text-right">操作</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleHistory.length === 0 ? (
                    <tr>
                      <td
                        colSpan={7}
                        className="px-4 py-12 text-center text-[13px]"
                        style={{ color: "var(--text-muted)" }}
                      >
                        <History strokeWidth={1.6} className="h-6 w-6 mx-auto mb-2 opacity-50" />
                        当前筛选条件下暂无已记录的执行窗口。
                      </td>
                    </tr>
                  ) : (
                    visibleHistory.map((e) => {
                      const selected = selectedEntry?.window_idx === e.window_idx;
                      const squashed = Boolean(e.response.squashed_by_branch || e.squashed_by_branch);
                      const mismatch = e.shadow_diffs && e.shadow_diffs.length > 0;
                      return (
                        <tr
                          key={e.window_idx}
                          onClick={() => void selectHistoryEntry(e, true)}
                          onDoubleClick={() => {
                            void selectHistoryEntry(e, true);
                            setActiveLayer(1);
                          }}
                          className="cursor-pointer transition-colors hover:bg-[var(--row-hover)]"
                          style={{
                            backgroundColor: selected ? "var(--row-selected)" : "transparent",
                            borderBottom: "1px solid var(--divider-subtle)",
                          }}
                        >
                          <td className="px-3.5 py-2 font-mono-num" style={{ color: "var(--text-secondary)" }}>
                            #{e.window_idx}
                          </td>
                          <td className="px-2.5 py-2 font-mono-num" style={{ color: "var(--accent)" }}>
                            {hex32(e.request.pc_base)}
                          </td>
                          <td
                            className="px-2.5 py-2 font-mono-num truncate max-w-[240px]"
                            style={{ color: "var(--text-primary)" }}
                          >
                            {e.disasms[0]}
                          </td>
                          <td
                            className="px-2.5 py-2 text-center font-mono-num"
                            style={{ color: "var(--text-secondary)" }}
                          >
                            {e.retired_count}
                          </td>
                          <td className="px-2.5 py-2 text-center font-mono-num">
                            {e.raw_depth > 0 ? (
                              <span
                                className="font-semibold"
                                style={{ color: e.is_dual_raw ? "var(--amber-text)" : "var(--accent)" }}
                              >
                                {e.raw_depth}
                              </span>
                            ) : (
                              <span style={{ color: "var(--text-muted)" }}>0</span>
                            )}
                          </td>
                          <td className="px-2.5 py-2 text-right space-x-1 whitespace-nowrap">
                            {e.is_dual_raw && <StatusBadge tone="amber">双 RAW</StatusBadge>}
                            {squashed && <StatusBadge tone="crimson">分支冲刷</StatusBadge>}
                            {e.has_mdu && <StatusBadge tone="amber">MDU</StatusBadge>}
                            {mismatch && <StatusBadge tone="crimson">失配</StatusBadge>}
                          </td>
                          <td
                            className="px-3.5 py-2 text-right whitespace-nowrap"
                            onClick={(ev) => ev.stopPropagation()}
                          >
                            <FluentButton
                              size="sm"
                              variant="ghost"
                              onClick={() => {
                                void selectHistoryEntry(e, true);
                                setActiveLayer(1);
                              }}
                            >
                              <span>剖析</span>
                              <ArrowRight strokeWidth={1.7} className="h-3 w-3" />
                            </FluentButton>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="flex-1 min-h-0 p-4 flex flex-col gap-3">
            {!probePacket ? (
              <div
                className="flex flex-1 items-center justify-center text-[13px]"
                style={{ color: "var(--text-muted)" }}
              >
                当前尚无已探测窗口，请先运行或点击「执行历史」中的任意一行。
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <SegmentedControl<HeatMetric>
                    ariaLabel="热力图指标"
                    value={heatMetric}
                    onChange={setHeatMetric}
                    options={[
                      { id: "resid_norm", label: "范数 ‖h‖" },
                      { id: "step_delta", label: "步变 Δh" },
                      {
                        id: "diff_resid_norm",
                        label: "差值 A−B",
                        disabled: !probePacket.diffResidNorm,
                      },
                    ]}
                  />
                  <FluentButton
                    size="sm"
                    variant="accent"
                    onClick={() => setActiveLayer(1)}
                  >
                    <span>在剖析台查看当前位</span>
                    <ArrowRight strokeWidth={1.7} className="h-3.5 w-3.5" />
                  </FluentButton>
                </div>

                <div
                  className="relative flex-1 min-h-[280px] flex rounded-[6px] border overflow-hidden"
                  style={{ borderColor: "var(--divider)", backgroundColor: "var(--well-bg)" }}
                >
                  {/* Slot bank axis */}
                  <div
                    className="flex flex-col justify-between py-2 px-2.5 font-mono-num text-[10.5px] shrink-0 select-none"
                    style={{
                      color: "var(--text-muted)",
                      borderRight: "1px solid var(--divider-subtle)",
                      backgroundColor: "var(--card-bg)",
                    }}
                  >
                    <span>L0</span>
                    <span>L1</span>
                    <span>L2</span>
                    <span>L3</span>
                    <span>控制</span>
                    <span>PC</span>
                    <span>全局</span>
                  </div>
                  <div className="relative flex-1">
                    <canvas
                      ref={heatmapRef}
                      onClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        const s = Math.max(
                          0,
                          Math.min(171, Math.floor(((e.clientY - rect.top) / rect.height) * 172)),
                        );
                        const h = Math.max(
                          0,
                          Math.min(H - 1, Math.floor(((e.clientX - rect.left) / rect.width) * H)),
                        );
                        setSelectedSlot(s);
                        setHalfStep(h);
                      }}
                      className="h-full w-full cursor-crosshair"
                      style={{ imageRendering: "pixelated" }}
                    />
                    <div
                      className="pointer-events-none absolute top-0 bottom-0 w-[2px]"
                      style={{
                        left: `${(halfStep / Math.max(1, H - 1)) * 100}%`,
                        backgroundColor: "var(--crimson-solid)",
                        opacity: 0.85,
                      }}
                    />
                    {selectedSlot != null && (
                      <div
                        className="pointer-events-none absolute left-0 right-0 h-[1.5px]"
                        style={{
                          top: `${(selectedSlot / 171) * 100}%`,
                          backgroundColor: "var(--accent)",
                          opacity: 0.9,
                        }}
                      />
                    )}
                  </div>
                </div>

                <div className="flex items-center justify-between text-[12px]">
                  <span
                    className="inline-flex items-center gap-1.5 font-medium"
                    style={{ color: "var(--text-primary)" }}
                  >
                    <Activity strokeWidth={1.7} className="h-3.5 w-3.5" style={{ color: "var(--accent)" }} />
                    {selectedSlot != null
                      ? formatSlotZh(selectedSlot)
                      : `通道 ${selectedLane} · 位 ${selectedBit}`}
                  </span>
                  <span style={{ color: "var(--text-muted)" }}>
                    窗口 #{probePacket.header.window_idx} · {formatHalfStepShortZh(halfStep)} · h={halfStep}
                  </span>
                </div>
              </>
            )}
          </div>
        )}
      </div>

      {/* Right 4 cols: Breakpoints + Checkpoints */}
      <div className="xl:col-span-4 flex flex-col gap-3 min-h-0 overflow-y-auto">
        <div className="fluent-card flex flex-col">
          <PanelHeader
            title="条件断点"
            subtitle="运行时满足条件即自动暂停虚拟机并采集探针"
            right={<StatusBadge tone="neutral">{breakpoints.length} 个</StatusBadge>}
          />
          <div
            className="p-3 space-y-2"
            style={{ borderBottom: "1px solid var(--divider-subtle)" }}
          >
            <div className="flex gap-2">
              <select
                value={bpType}
                onChange={(e) => setBpType(e.target.value as BreakpointKind["type"])}
                className="fluent-input flex-1 px-2 py-1.5 text-[12px]"
              >
                <option value="raw_hazard">RAW 数据依赖</option>
                <option value="branch_squash">分支冲刷</option>
                <option value="pc">PC 地址匹配</option>
                <option value="window_index">指定窗口编号</option>
                <option value="shadow_mismatch">Shadow 失配</option>
                <option value="mdu_op">MDU 乘除指令</option>
                <option value="uart_contains">UART 输出包含文本</option>
              </select>
              {(bpType === "pc" ||
                bpType === "window_index" ||
                bpType === "raw_hazard" ||
                bpType === "uart_contains") && (
                <input
                  type="text"
                  value={bpVal}
                  onChange={(e) => setBpVal(e.target.value)}
                  placeholder={bpType === "pc" ? "0x80000000" : "参数值"}
                  className="fluent-input w-28 px-2 py-1.5 font-mono-num text-[12px]"
                />
              )}
              <FluentButton
                variant="accent"
                size="sm"
                onClick={() => void handleAddBp()}
                title="添加断点"
              >
                <Plus strokeWidth={1.7} className="h-4 w-4" />
              </FluentButton>
            </div>
          </div>

          <div className="p-2.5 space-y-1.5 max-h-[260px] overflow-y-auto">
            {breakpoints.length === 0 ? (
              <div className="text-center py-5 text-[12px]" style={{ color: "var(--text-muted)" }}>
                暂未配置条件断点。
              </div>
            ) : (
              breakpoints.map((bp) => (
                <div
                  key={bp.id}
                  className="fluent-well flex items-center justify-between gap-2.5 px-3 py-2 text-[12px]"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <ToggleSwitch
                      checked={bp.enabled}
                      ariaLabel="开关断点"
                      onChange={() =>
                        void manageBreakpoints({
                          action: "toggle",
                          id: bp.id,
                          enabled: !bp.enabled,
                        })
                      }
                    />
                    <span
                      className={`truncate ${bp.enabled ? "font-medium" : "line-through"}`}
                      style={{ color: bp.enabled ? "var(--text-primary)" : "var(--text-muted)" }}
                    >
                      {formatBpKindZh(bp.kind)}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <StatusBadge tone={bp.hit_count > 0 ? "amber" : "neutral"}>
                      命中 {bp.hit_count}
                    </StatusBadge>
                    <button
                      type="button"
                      onClick={() => void manageBreakpoints({ action: "delete", id: bp.id })}
                      className="p-1 rounded-[4px] cursor-pointer hover:bg-[var(--crimson-bg)]"
                      style={{ color: "var(--text-muted)" }}
                      title="删除断点"
                    >
                      <Trash2 strokeWidth={1.7} className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Checkpoint Snapshot Manager */}
        <div className="fluent-card flex-1 flex flex-col min-h-[200px]">
          <PanelHeader
            title="检查点快照"
            subtitle="保存当前状态或一键回滚至历史快照（回滚后自动重探针）"
            right={<StatusBadge tone="neutral">{checkpoints.length} 个</StatusBadge>}
          />
          <div
            className="flex gap-2 p-3"
            style={{ borderBottom: "1px solid var(--divider-subtle)" }}
          >
            <input
              type="text"
              value={cpLabel}
              onChange={(e) => setCpLabel(e.target.value)}
              placeholder="输入快照名称…"
              className="fluent-input flex-1 px-2.5 py-1.5 text-[12px]"
            />
            <FluentButton
              variant="accent"
              size="sm"
              disabled={!sessionState?.loaded}
              onClick={() => {
                void saveCheckpoint(cpLabel.trim() || `窗口-${sessionState?.window_idx ?? 0}`);
                setCpLabel("");
              }}
            >
              <BookmarkPlus strokeWidth={1.7} className="h-3.5 w-3.5" />
              <span>保存</span>
            </FluentButton>
          </div>

          <div className="flex-1 p-2.5 space-y-2 overflow-y-auto">
            {checkpoints.length === 0 ? (
              <div className="text-center py-5 text-[12px]" style={{ color: "var(--text-muted)" }}>
                暂无已保存的检查点快照。
              </div>
            ) : (
              checkpoints.map((cp) => (
                <div
                  key={cp.id}
                  className="fluent-well flex items-center justify-between gap-2.5 px-3 py-2.5"
                >
                  <div className="min-w-0">
                    <div
                      className="text-[13px] font-medium truncate"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {cp.label}
                    </div>
                    <div
                      className="font-mono-num text-[11px] mt-0.5"
                      style={{ color: "var(--text-muted)" }}
                    >
                      窗口 #{cp.window_idx} · {hex32(cp.pc)} · 周期 {cp.cycles}
                    </div>
                  </div>
                  <FluentButton size="sm" onClick={() => void restoreCheckpoint(cp.id)}>
                    <RotateCcw strokeWidth={1.7} className="h-3.5 w-3.5" />
                    <span>回滚</span>
                  </FluentButton>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
