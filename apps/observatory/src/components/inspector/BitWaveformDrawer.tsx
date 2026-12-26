import { useMemo, type MouseEvent } from "react";
import { Activity, BarChart3, Crosshair } from "lucide-react";
import type { DlaResult, ProbePacket } from "../../types/protocol";
import {
  formatHalfStepLabel,
  formatHalfStepShort,
  getSlotInfo,
  type ThemeMode,
} from "../../viz/ColorMaps";
import { headRefToLabel } from "../../viz/HeadCatalog";
import type { IncomingEdge } from "../../viz/SiliconCanvas";
import { FluentButton, StatusBadge } from "../Primitives";

export interface BitWaveformDrawerProps {
  theme: ThemeMode;
  probePacket: ProbePacket | null;
  halfStep: number;
  selectedLane: number;
  selectedBit: number;
  selectedSlot: number | null;
  topIncoming: IncomingEdge[];
  dlaResult: DlaResult | null;
  isLoadingDla: boolean;
  onSelectLane: (lane: number) => void;
  onSelectBit: (bit: number) => void;
  onSelectSlot: (slot: number | null) => void;
  onSetHalfStep: (halfStep: number) => void;
  onFetchDla: (lane: number, bit: number) => void;
}

export function BitWaveformDrawer({
  theme,
  probePacket,
  halfStep,
  selectedLane,
  selectedBit,
  selectedSlot,
  topIncoming,
  dlaResult,
  isLoadingDla,
  onSelectLane,
  onSelectBit,
  onSelectSlot,
  onSetHalfStep,
  onFetchDla,
}: BitWaveformDrawerProps) {
  const isLight = theme === "light";
  const H = probePacket?.numHalfSteps ?? 25;
  const hClamped = Math.max(0, Math.min(H - 1, Math.round(halfStep)));
  const focusSlot = selectedSlot != null ? selectedSlot : selectedLane * 32 + selectedBit;
  const slotInfo = getSlotInfo(focusSlot);
  const laneColors = ["var(--lane-0)", "var(--lane-1)", "var(--lane-2)", "var(--lane-3)"];

  // Live slot telemetry
  const telemetry = useMemo(() => {
    if (!probePacket) return null;
    const idx = hClamped * 172 + focusSlot;
    return {
      residNorm: probePacket.residNorm[idx] ?? 0,
      stepDelta: probePacket.stepDelta[idx] ?? 0,
      confidence: probePacket.slotConfidence[idx] ?? 0,
      convergence: probePacket.slotConvergence[focusSlot] ?? -1,
      diffNorm: probePacket.diffResidNorm ? (probePacket.diffResidNorm[idx] ?? 0) : null,
    };
  }, [probePacket, hClamped, focusSlot]);

  // Single-bit signed margin traces
  const bitTraces = useMemo(() => {
    if (!probePacket) return null;
    const shadowBit =
      ((probePacket.header.shadow_response.alu_out[selectedLane] >>> selectedBit) & 1) === 1;
    const sign = shadowBit ? 1 : -1;
    const main: number[] = [];
    const clean: number[] = [];
    let minY = -2;
    let maxY = 2;

    for (let h = 0; h < H; h++) {
      const idx = (h * 4 + selectedLane) * 32 + selectedBit;
      const v = probePacket.aluLogits[idx] * sign;
      main.push(v);
      if (v < minY) minY = v;
      if (v > maxY) maxY = v;
      if (probePacket.cleanAluLogits) {
        const cv = probePacket.cleanAluLogits[idx] * sign;
        clean.push(cv);
        if (cv < minY) minY = cv;
        if (cv > maxY) maxY = cv;
      }
    }
    const pad = Math.max(1, (maxY - minY) * 0.14);
    return {
      main,
      clean: clean.length > 0 ? clean : null,
      shadowBit: shadowBit ? 1 : 0,
      minY: minY - pad,
      maxY: maxY + pad,
    };
  }, [probePacket, H, selectedLane, selectedBit]);

  // 4-lane commit[0..3] logic analyzer traces
  const commitTraces = useMemo(() => {
    if (!probePacket) return null;
    const traces: number[][] = [[], [], [], []];
    let minY = -4;
    let maxY = 4;
    for (let h = 0; h < H; h++) {
      for (let w = 0; w < 4; w++) {
        const v = probePacket.commitLogits[h * 4 + w];
        traces[w].push(v);
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    }
    const pad = Math.max(1, (maxY - minY) * 0.14);
    return { traces, minY: minY - pad, maxY: maxY + pad };
  }, [probePacket, H]);

  // DLA positive writers vs negative erasers
  const dlaSorted = useMemo(() => {
    if (!dlaResult) return null;
    const isSameTarget =
      dlaResult.lane === selectedLane && dlaResult.bit === selectedBit;
    const pos = [...dlaResult.components]
      .filter((c) => c.value > 0.005)
      .sort((a, b) => b.value - a.value)
      .slice(0, 6);
    const neg = [...dlaResult.components]
      .filter((c) => c.value < -0.005)
      .sort((a, b) => a.value - b.value)
      .slice(0, 6);
    const maxAbs = Math.max(
      0.1,
      ...pos.map((c) => Math.abs(c.value)),
      ...neg.map((c) => Math.abs(c.value)),
    );
    return { pos, neg, maxAbs, isSameTarget };
  }, [dlaResult, selectedLane, selectedBit]);

  // SVG chart metrics
  const svgW = 300;
  const padL = 30;
  const padR = 10;
  const padT = 10;
  const padB = 18;
  const plotW = svgW - padL - padR;

  const toX = (h: number) => padL + (h / Math.max(1, H - 1)) * plotW;
  const toY = (v: number, minY: number, maxY: number, plotH: number) =>
    padT + (1 - (v - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const handleSvgScrub = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const relX = ((e.clientX - rect.left) / rect.width) * svgW;
    const ratio = (relX - padL) / plotW;
    const nextH = Math.round(Math.max(0, Math.min(1, ratio)) * (H - 1));
    onSetHalfStep(nextH);
  };

  if (!probePacket) {
    return (
      <div className="flex flex-1 min-h-0 items-center justify-center p-4">
        <div className="fluent-well p-4 text-center text-[12px]" style={{ color: "var(--text-secondary)" }}>
          请先采集当前窗口的神经探针数据，以查看单比特裕度示波器、四通道 commit 逻辑波形及 DLA 归因分解。
        </div>
      </div>
    );
  }

  const bitH = 128;
  const bitPlotH = bitH - padT - padB;
  const commitH = 108;
  const commitPlotH = commitH - padT - padB;

  return (
    <div className="flex flex-1 min-h-0 flex-col gap-2.5 overflow-y-auto p-2.5">
      {/* 1. Focused Slot / Bit Header */}
      <section className="fluent-card p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <Crosshair className="h-3.5 w-3.5 shrink-0" strokeWidth={1.7} style={{ color: "var(--accent)" }} />
            <span className="text-[12px] font-semibold truncate" style={{ color: "var(--text-primary)" }}>
              {slotInfo.kind === "bit"
                ? `Lane ${selectedLane} · Bit ${selectedBit}`
                : slotInfo.zhTitle}
            </span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <select
              value={selectedLane}
              onChange={(e) => {
                const l = Number(e.target.value);
                onSelectLane(l);
                onSelectSlot(l * 32 + selectedBit);
              }}
              className="fluent-input px-1.5 py-0.5 font-mono-num text-[11px]"
              aria-label="选择通道"
            >
              {[0, 1, 2, 3].map((l) => (
                <option key={l} value={l}>
                  L{l}
                </option>
              ))}
            </select>
            <select
              value={selectedBit}
              onChange={(e) => {
                const b = Number(e.target.value);
                onSelectBit(b);
                onSelectSlot(selectedLane * 32 + b);
              }}
              className="fluent-input px-1.5 py-0.5 font-mono-num text-[11px]"
              aria-label="选择位"
            >
              {Array.from({ length: 32 }, (_, b) => (
                <option key={b} value={b}>
                  b{b}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* 2x2 Metrics */}
        {telemetry && (
          <div className="grid grid-cols-2 gap-1.5">
            <div className="fluent-well px-2 py-1.5">
              <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                残差范数
              </div>
              <div className="font-mono-num text-[12px] font-semibold" style={{ color: "var(--accent)" }}>
                {telemetry.residNorm.toFixed(2)}
              </div>
            </div>
            <div className="fluent-well px-2 py-1.5">
              <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                步间变化
              </div>
              <div className="font-mono-num text-[12px] font-semibold" style={{ color: "var(--text-primary)" }}>
                {telemetry.stepDelta.toFixed(2)}
              </div>
            </div>
            <div className="fluent-well px-2 py-1.5">
              <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                有符号裕度
              </div>
              <div
                className="font-mono-num text-[12px] font-semibold"
                style={{
                  color:
                    telemetry.confidence < 0
                      ? "var(--crimson-fg)"
                      : telemetry.confidence < 2
                        ? "var(--amber-text)"
                        : "var(--emerald-fg)",
                }}
              >
                {telemetry.confidence >= 0 ? "+" : ""}
                {telemetry.confidence.toFixed(2)}
              </div>
            </div>
            <div className="fluent-well px-2 py-1.5">
              <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                收敛时刻
              </div>
              <div className="text-[11px] font-semibold truncate" style={{ color: "var(--text-primary)" }}>
                {telemetry.convergence < 0
                  ? "未收敛"
                  : formatHalfStepLabel(Math.round(telemetry.convergence))}
              </div>
            </div>
          </div>
        )}

        {telemetry?.diffNorm != null && (
          <div
            className="flex items-center justify-between rounded-[6px] border px-2.5 py-1 text-[11px]"
            style={{
              backgroundColor: "var(--crimson-bg)",
              borderColor: "var(--crimson-border)",
              color: "var(--crimson-fg)",
            }}
          >
            <span>干预差值 ‖Δh‖₂</span>
            <span className="font-mono-num font-semibold">{telemetry.diffNorm.toFixed(3)}</span>
          </div>
        )}

        {/* Top-5 Incoming Attention Sources */}
        <div>
          <div
            className="mb-1 flex items-center justify-between text-[10.5px]"
            style={{ color: "var(--text-muted)" }}
          >
            <span className="inline-flex items-center gap-1 font-medium">
              <Activity className="h-3 w-3" strokeWidth={1.7} />
              Top-5 注意力来源
            </span>
            <span>权重</span>
          </div>
          {topIncoming.length === 0 ? (
            <div className="fluent-well px-2 py-1.5 text-[10.5px]" style={{ color: "var(--text-muted)" }}>
              {hClamped === 0
                ? "当前为初始化步 w0，尚未发生注意力读取"
                : "当前头在此槽位下无高于 0.01 的输入连线"}
            </div>
          ) : (
            <div className="space-y-1">
              {topIncoming.map((e, i) => {
                const srcName =
                  e.kind === "ca"
                    ? `I[${Math.floor(e.srcSlot / 32)},${e.srcSlot % 32}]`
                    : getSlotInfo(e.srcSlot).name;
                const label = headRefToLabel({
                  kind: e.kind,
                  sublayer: e.sublayer,
                  head: e.head,
                });
                const clickable = e.kind === "sa" && e.srcSlot < 172;
                return (
                  <div
                    key={`${e.kind}-${e.sublayer}-${e.head}-${e.srcSlot}-${i}`}
                    onClick={() => {
                      if (clickable) onSelectSlot(e.srcSlot);
                    }}
                    className={`fluent-well relative flex items-center justify-between overflow-hidden px-2 py-1 text-[10.5px] ${clickable ? "cursor-pointer hover:brightness-110" : ""}`}
                    title={clickable ? `点击跳转至来源槽位 ${srcName}` : undefined}
                  >
                    <div
                      className="pointer-events-none absolute inset-y-0 left-0"
                      style={{
                        width: `${Math.min(100, e.weight * 100)}%`,
                        backgroundColor: e.colorHex,
                        opacity: isLight ? 0.16 : 0.22,
                      }}
                    />
                    <span
                      className="relative flex items-center gap-1.5 font-mono-num"
                      style={{ color: "var(--text-primary)" }}
                    >
                      <span
                        className="h-1.5 w-1.5 rounded-full shrink-0"
                        style={{ backgroundColor: e.colorHex }}
                      />
                      <span className="font-semibold">{srcName}</span>
                      <span className="text-[9.5px]" style={{ color: "var(--text-muted)" }}>
                        {label}
                      </span>
                    </span>
                    <span
                      className="relative font-mono-num font-semibold"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {e.weight.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>

      {/* 2. Single-Bit 25-Half-Step Logit Oscilloscope (clickable cursor!) */}
      <section className="fluent-card p-2.5 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11.5px] font-semibold" style={{ color: "var(--text-primary)" }}>
            单比特裕度示波器
          </span>
          {bitTraces && (
            <StatusBadge
              tone={bitTraces.main[hClamped] >= 0 ? "emerald" : "crimson"}
              className="!px-1.5 !py-0 !text-[10px]"
            >
              目标 {bitTraces.shadowBit} · {bitTraces.main[hClamped].toFixed(2)}
            </StatusBadge>
          )}
        </div>

        <div className="fluent-well p-1.5">
          {bitTraces && (
            <svg
              viewBox={`0 0 ${svgW} ${bitH}`}
              onClick={handleSvgScrub}
              className="w-full h-[126px] cursor-crosshair select-none"
            >
              <title>点击曲线任意位置即可跳转时间半步</title>
              {[-10, -5, 0, 5, 10].map((tick) => {
                if (tick < bitTraces.minY || tick > bitTraces.maxY) return null;
                const y = toY(tick, bitTraces.minY, bitTraces.maxY, bitPlotH);
                return (
                  <g key={tick}>
                    <line
                      x1={padL}
                      x2={svgW - padR}
                      y1={y}
                      y2={y}
                      strokeDasharray={tick === 0 ? "4 3" : undefined}
                      style={{
                        stroke: tick === 0 ? "var(--chart-zero)" : "var(--chart-grid)",
                        strokeWidth: tick === 0 ? 1.1 : 0.7,
                      }}
                    />
                    <text
                      x={padL - 5}
                      y={y + 3}
                      textAnchor="end"
                      fontSize="8.5"
                      fontFamily="JetBrains Mono, monospace"
                      style={{ fill: tick === 0 ? "var(--text-primary)" : "var(--text-muted)" }}
                    >
                      {tick}
                    </text>
                  </g>
                );
              })}

              {/* Playhead */}
              <line
                x1={toX(hClamped)}
                x2={toX(hClamped)}
                y1={padT}
                y2={bitH - padB}
                strokeWidth="1.2"
                strokeDasharray="3 2.5"
                style={{ stroke: "var(--accent)", opacity: 0.8 }}
              />

              {/* Clean baseline overlay */}
              {bitTraces.clean && (
                <polyline
                  fill="none"
                  strokeWidth="1.5"
                  strokeDasharray="4 2.5"
                  style={{ stroke: "var(--accent)", opacity: 0.85 }}
                  points={bitTraces.clean
                    .map((v, h) => `${toX(h)},${toY(v, bitTraces.minY, bitTraces.maxY, bitPlotH)}`)
                    .join(" ")}
                />
              )}

              {/* Active / Intervened curve */}
              <polyline
                fill="none"
                strokeWidth="2"
                strokeLinejoin="round"
                style={{ stroke: bitTraces.clean ? "var(--crimson-fg)" : "var(--accent)" }}
                points={bitTraces.main
                  .map((v, h) => `${toX(h)},${toY(v, bitTraces.minY, bitTraces.maxY, bitPlotH)}`)
                  .join(" ")}
              />

              {/* Active dot */}
              <circle
                cx={toX(hClamped)}
                cy={toY(bitTraces.main[hClamped], bitTraces.minY, bitTraces.maxY, bitPlotH)}
                r="3.8"
                strokeWidth="1.4"
                style={{
                  fill:
                    bitTraces.main[hClamped] >= 0
                      ? "var(--emerald-fg)"
                      : "var(--crimson-solid)",
                  stroke: "var(--card-bg)",
                }}
              />

              {[0, Math.floor((H - 1) / 2), H - 1].map((h) => (
                <text
                  key={h}
                  x={toX(h)}
                  y={bitH - 4}
                  textAnchor="middle"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                  style={{ fill: "var(--text-muted)" }}
                >
                  h={h}
                </text>
              ))}
            </svg>
          )}
        </div>

        <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--text-muted)" }}>
          <div className="flex items-center gap-2.5">
            <span className="inline-flex items-center gap-1">
              <span
                className="inline-block h-0.5 w-3"
                style={{
                  backgroundColor: bitTraces?.clean ? "var(--crimson-fg)" : "var(--accent)",
                }}
              />
              {bitTraces?.clean ? "干预曲线" : "当前曲线"}
            </span>
            {bitTraces?.clean && (
              <span className="inline-flex items-center gap-1">
                <span
                  className="inline-block w-3 border-t-[1.5px] border-dashed"
                  style={{ borderColor: "var(--accent)" }}
                />
                原始基线
              </span>
            )}
          </div>
          <span>点击波形定位半步</span>
        </div>
      </section>

      {/* 3. 4-Lane commit[0..3] Logic Analyzer Waveform */}
      <section className="fluent-card p-2.5 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11.5px] font-semibold" style={{ color: "var(--text-primary)" }}>
            commit 逻辑分析波形
          </span>
          <div className="flex items-center gap-1.5 font-mono-num text-[9.5px]">
            {[0, 1, 2, 3].map((w) => (
              <span key={w} className="inline-flex items-center gap-0.5" style={{ color: laneColors[w] }}>
                <span className="h-1.5 w-2 rounded-full" style={{ backgroundColor: laneColors[w] }} />
                L{w}
              </span>
            ))}
          </div>
        </div>
        <div className="fluent-well p-1.5">
          {commitTraces && (
            <svg
              viewBox={`0 0 ${svgW} ${commitH}`}
              onClick={handleSvgScrub}
              className="w-full h-[106px] cursor-crosshair select-none"
            >
              <line
                x1={padL}
                x2={svgW - padR}
                y1={toY(0, commitTraces.minY, commitTraces.maxY, commitPlotH)}
                y2={toY(0, commitTraces.minY, commitTraces.maxY, commitPlotH)}
                strokeDasharray="4 3"
                style={{ stroke: "var(--chart-zero)", strokeWidth: 1 }}
              />
              <line
                x1={toX(hClamped)}
                x2={toX(hClamped)}
                y1={padT}
                y2={commitH - padB}
                strokeDasharray="3 2.5"
                style={{ stroke: "var(--accent)", strokeWidth: 1.1, opacity: 0.75 }}
              />
              {commitTraces.traces.map((tr, w) => (
                <polyline
                  key={w}
                  fill="none"
                  strokeWidth="1.6"
                  strokeLinejoin="round"
                  style={{ stroke: laneColors[w] }}
                  points={tr
                    .map(
                      (v, h) =>
                        `${toX(h)},${toY(v, commitTraces.minY, commitTraces.maxY, commitPlotH)}`,
                    )
                    .join(" ")}
                />
              ))}
              <text
                x={padL - 5}
                y={toY(0, commitTraces.minY, commitTraces.maxY, commitPlotH) + 3}
                textAnchor="end"
                fontSize="8.5"
                fontFamily="JetBrains Mono, monospace"
                style={{ fill: "var(--text-primary)" }}
              >
                0
              </text>
              {[0, Math.floor((H - 1) / 2), H - 1].map((h) => (
                <text
                  key={h}
                  x={toX(h)}
                  y={commitH - 4}
                  textAnchor="middle"
                  fontSize="8.5"
                  fontFamily="JetBrains Mono, monospace"
                  style={{ fill: "var(--text-muted)" }}
                >
                  {formatHalfStepShort(h)}
                </text>
              ))}
            </svg>
          )}
        </div>
        <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>
          分支跳转窗口中，被冲刷通道会先推测拉高，再被拉低至 0 判决线以下。
        </div>
      </section>

      {/* 4. Single-Bit DLA Waterfall */}
      <section className="fluent-card p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11.5px] font-semibold" style={{ color: "var(--text-primary)" }}>
            单比特 DLA 归因
          </span>
          <FluentButton
            variant="accent"
            size="sm"
            disabled={isLoadingDla}
            onClick={() => onFetchDla(selectedLane, selectedBit)}
          >
            <BarChart3 className="h-3 w-3" strokeWidth={1.7} />
            <span>{isLoadingDla ? "计算中…" : "计算当前位 DLA 归因"}</span>
          </FluentButton>
        </div>

        {!dlaResult || !dlaSorted ? (
          <div className="fluent-well px-2.5 py-2.5 text-[11px]" style={{ color: "var(--text-muted)" }}>
            点击上方按钮，将 Lane {selectedLane} · Bit {selectedBit} 的最终 Logit 分解为正贡献写入与负贡献擦除。
          </div>
        ) : (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {!dlaSorted.isSameTarget && (
                <StatusBadge tone="amber" className="!px-1.5 !py-0 !text-[10px]">
                  显示 L{dlaResult.lane}·b{dlaResult.bit}
                </StatusBadge>
              )}
              <StatusBadge tone="accent" className="!px-1.5 !py-0 !text-[10px]">
                Logit {dlaResult.final_logit.toFixed(3)}
              </StatusBadge>
              <StatusBadge
                tone={dlaResult.recon_err < 1e-3 ? "emerald" : "amber"}
                className="!px-1.5 !py-0 !text-[10px]"
              >
                误差 {dlaResult.recon_err.toExponential(2)}
              </StatusBadge>
            </div>

            <div className="fluent-well space-y-1 p-2">
              <div className="text-[10.5px] font-semibold" style={{ color: "var(--emerald-fg)" }}>
                正贡献写入（+）
              </div>
              {dlaSorted.pos.length === 0 ? (
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>无显著正贡献</div>
              ) : (
                dlaSorted.pos.map((c, idx) => (
                  <div key={idx} className="flex items-center gap-1.5 font-mono-num text-[10px]">
                    <span className="w-[76px] truncate" style={{ color: "var(--text-secondary)" }} title={c.label}>
                      {c.label}
                    </span>
                    <div
                      className="h-2 flex-1 overflow-hidden rounded-full"
                      style={{ backgroundColor: "var(--divider)" }}
                    >
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${(c.value / dlaSorted.maxAbs) * 100}%`,
                          backgroundColor: "var(--emerald-fg)",
                        }}
                      />
                    </div>
                    <span className="w-11 text-right" style={{ color: "var(--emerald-fg)" }}>
                      +{c.value.toFixed(2)}
                    </span>
                  </div>
                ))
              )}
            </div>

            <div className="fluent-well space-y-1 p-2">
              <div className="text-[10.5px] font-semibold" style={{ color: "var(--crimson-fg)" }}>
                负贡献擦除（−）
              </div>
              {dlaSorted.neg.length === 0 ? (
                <div className="text-[10px]" style={{ color: "var(--text-muted)" }}>无显著负贡献</div>
              ) : (
                dlaSorted.neg.map((c, idx) => (
                  <div key={idx} className="flex items-center gap-1.5 font-mono-num text-[10px]">
                    <span className="w-[76px] truncate" style={{ color: "var(--text-secondary)" }} title={c.label}>
                      {c.label}
                    </span>
                    <div
                      className="h-2 flex-1 overflow-hidden rounded-full"
                      style={{ backgroundColor: "var(--divider)" }}
                    >
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${(Math.abs(c.value) / dlaSorted.maxAbs) * 100}%`,
                          backgroundColor: "var(--crimson-solid)",
                        }}
                      />
                    </div>
                    <span className="w-11 text-right" style={{ color: "var(--crimson-fg)" }}>
                      {c.value.toFixed(2)}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
