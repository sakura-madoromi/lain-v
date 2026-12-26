import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, ChevronDown, Cpu, Layers, Scan } from "lucide-react";
import {
  ABI_NAMES,
  decodeRd,
  decodeRs1,
  decodeRs2,
  hex32,
  hex32Raw,
  type HistoryEntry,
  type ProbePacket,
} from "../../types/protocol";
import {
  FluentButton,
  SegmentedControl,
  StatusBadge,
  type BadgeTone,
} from "../Primitives";

type LeftTab = "lanes" | "regs";

interface FwdEdge {
  from: number;
  to: number;
  port: "rs1" | "rs2";
  reg: number;
}

function fwdLabelZh(code: number | undefined): { text: string; tone: BadgeTone } {
  // Exact lainv-soc convention: 0 = REG, 1 = L0, 2 = L1, 3 = L2
  if (code == null || code === 0) return { text: "寄存器读取", tone: "neutral" };
  return {
    text: `前递自 L${code - 1}`,
    tone: code >= 2 ? "crimson" : "amber",
  };
}

function normalizeFwdEdges(
  insts: [number, number, number, number],
  fwdRs1?: [number, number, number, number],
  fwdRs2?: [number, number, number, number],
): FwdEdge[] {
  const edges: FwdEdge[] = [];
  const rdByLane = insts.map((i) => decodeRd(i));

  for (let w = 0; w < 4; w++) {
    const r1 = decodeRs1(insts[w]);
    const r2 = decodeRs2(insts[w]);
    const f1 = fwdRs1?.[w];
    const f2 = fwdRs2?.[w];

    if (f1 != null && f1 >= 1 && f1 <= w) {
      edges.push({ from: f1 - 1, to: w, port: "rs1", reg: r1 });
    } else if (f1 == null && r1 !== 0) {
      for (let p = w - 1; p >= 0; p--) {
        if (rdByLane[p] === r1) {
          edges.push({ from: p, to: w, port: "rs1", reg: r1 });
          break;
        }
      }
    }

    if (f2 != null && f2 >= 1 && f2 <= w) {
      edges.push({ from: f2 - 1, to: w, port: "rs2", reg: r2 });
    } else if (f2 == null && r2 !== 0) {
      for (let p = w - 1; p >= 0; p--) {
        if (rdByLane[p] === r2) {
          edges.push({ from: p, to: w, port: "rs2", reg: r2 });
          break;
        }
      }
    }
  }
  return edges;
}

export interface LaneDagPanelProps {
  entry: HistoryEntry | null;
  probePacket: ProbePacket | null;
  sessionRegs: number[];
  halfStep: number;
  selectedLane: number;
  selectedBit: number;
  isProbing: boolean;
  hasActiveIntervention: boolean;
  onSelectLane: (lane: number) => void;
  onInspectBit: (lane: number, bit: number) => void;
  onProbe: () => void;
  onGoRun: () => void;
}

export function LaneDagPanel({
  entry,
  probePacket,
  sessionRegs,
  halfStep,
  selectedLane,
  selectedBit,
  isProbing,
  hasActiveIntervention,
  onSelectLane,
  onInspectBit,
  onProbe,
  onGoRun,
}: LaneDagPanelProps) {
  const [tab, setTab] = useState<LeftTab>("lanes");
  const [expanded, setExpanded] = useState<Record<number, boolean>>({
    0: false,
    1: false,
    2: false,
    3: false,
  });

  const req = entry?.request ?? probePacket?.header?.request ?? null;
  const cleanResp = probePacket?.header?.clean_response ?? entry?.response ?? null;
  const intervenedResp = hasActiveIntervention
    ? (probePacket?.header?.intervened_response ?? null)
    : null;
  const shadow = probePacket?.header?.shadow_response ?? entry?.shadow ?? null;
  const disasms = probePacket?.header?.disasms ?? entry?.disasms ?? ["—", "—", "—", "—"];
  const conv = probePacket?.header?.convergence ?? null;
  const diffSummary = hasActiveIntervention
    ? (probePacket?.header?.diff_summary ?? null)
    : null;
  const numHalfSteps = probePacket?.numHalfSteps ?? 25;
  const hClamped = Math.max(0, Math.min(numHalfSteps - 1, Math.round(halfStep)));

  const edges = useMemo(() => {
    if (!req) return [];
    return normalizeFwdEdges(req.insts, cleanResp?.fwd_rs1, cleanResp?.fwd_rs2);
  }, [req, cleanResp?.fwd_rs1, cleanResp?.fwd_rs2]);

  const dualRawLanes = useMemo(() => {
    const counts = [0, 0, 0, 0];
    for (const e of edges) counts[e.to]++;
    return counts.map((c) => c >= 2);
  }, [edges]);

  const rawTargetLanes = useMemo(() => {
    const s = new Set<number>();
    for (const e of edges) s.add(e.to);
    return s;
  }, [edges]);

  const laneDiverged = useMemo<[boolean, boolean, boolean, boolean]>(() => {
    if (!hasActiveIntervention) return [false, false, false, false];
    if (diffSummary?.lanes_changed) {
      return diffSummary.lanes_changed;
    }
    if (intervenedResp && cleanResp) {
      return [0, 1, 2, 3].map(
        (w) =>
          (intervenedResp.alu_out[w] >>> 0) !== (cleanResp.alu_out[w] >>> 0) ||
          intervenedResp.commit[w] !== cleanResp.commit[w],
      ) as [boolean, boolean, boolean, boolean];
    }
    return [false, false, false, false];
  }, [hasActiveIntervention, diffSummary, intervenedResp, cleanResp]);

  const modifiedRegs = useMemo(() => {
    const s = new Set<number>();
    if (!req || !cleanResp) return s;
    for (let w = 0; w < 4; w++) {
      const rd = decodeRd(req.insts[w]);
      if (cleanResp.commit[w] && cleanResp.rd_we[w] && rd !== 0) {
        s.add(rd);
      }
    }
    return s;
  }, [req, cleanResp]);

  // Auto-expand lanes that have RAW dependencies when switching windows,
  // and immediately expand any lane that diverges during intervention.
  const windowKey = entry?.window_idx ?? probePacket?.header?.window_idx ?? -1;
  useEffect(() => {
    const next: Record<number, boolean> = { 0: false, 1: false, 2: false, 3: false };
    let anyRaw = false;
    for (const w of rawTargetLanes) {
      next[w] = true;
      anyRaw = true;
    }
    if (!anyRaw) {
      next[0] = true;
    }
    setExpanded(next);
  }, [windowKey, rawTargetLanes]);

  useEffect(() => {
    if (!laneDiverged.some(Boolean)) return;
    setExpanded((prev) => {
      let changed = false;
      const next = { ...prev };
      for (let w = 0; w < 4; w++) {
        if (laneDiverged[w] && !next[w]) {
          next[w] = true;
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [laneDiverged]);

  const regs = entry?.regs_after ?? sessionRegs ?? new Array(32).fill(0);

  if (!req || !cleanResp) {
    return (
      <div className="fluent-card flex h-full flex-col items-center justify-center p-5 text-center">
        <div
          className="mb-3 flex h-10 w-10 items-center justify-center rounded-full"
          style={{
            backgroundColor: "var(--accent-soft-bg)",
            color: "var(--accent)",
          }}
        >
          <Layers className="h-5 w-5" strokeWidth={1.7} />
        </div>
        <h3 className="text-[14px] font-semibold" style={{ color: "var(--text-primary)" }}>
          尚未选中执行窗口
        </h3>
        <p className="mt-1.5 text-[12px] leading-relaxed" style={{ color: "var(--text-secondary)" }}>
          请先在「运行」工作区加载程序并单步执行一个四发射窗口，再回到「剖析台」进行联合检查。
        </p>
        <div className="mt-4">
          <FluentButton variant="accent" size="sm" onClick={onGoRun}>
            <Cpu className="h-3.5 w-3.5" strokeWidth={1.7} />
            前往「运行」
          </FluentButton>
        </div>
      </div>
    );
  }

  const windowIdx = entry?.window_idx ?? probePacket?.header?.window_idx ?? 0;

  return (
    <div className="fluent-card flex h-full min-h-0 flex-col overflow-hidden">
      {/* Header with Segmented Switcher */}
      <div
        className="flex items-center justify-between gap-2 px-3 py-2.5 shrink-0"
        style={{ borderBottom: "1px solid var(--divider-subtle)" }}
      >
        <SegmentedControl<LeftTab>
          ariaLabel="左侧面板视图"
          value={tab}
          onChange={setTab}
          options={[
            { id: "lanes", label: "四发射指令" },
            {
              id: "regs",
              label: (
                <span className="inline-flex items-center gap-1.5">
                  32 寄存器
                  {modifiedRegs.size > 0 && (
                    <span
                      className="rounded-full px-1.5 py-px font-mono-num text-[10px] font-semibold leading-tight"
                      style={{
                        backgroundColor: "var(--accent-soft-bg)",
                        color: "var(--accent)",
                      }}
                    >
                      {modifiedRegs.size}
                    </span>
                  )}
                </span>
              ),
            },
          ]}
        />
        <div className="flex items-center gap-1.5 shrink-0">
          <span
            className="font-mono-num text-[11px]"
            style={{ color: "var(--text-muted)" }}
            title={`起始地址 PC ${hex32(req.pc_base)}`}
          >
            #{windowIdx}
          </span>
          <FluentButton
            variant="ghost"
            size="sm"
            disabled={isProbing}
            onClick={onProbe}
            title={probePacket ? "重新采集当前窗口探针" : "采集当前窗口探针"}
          >
            <Scan className="h-3.5 w-3.5" strokeWidth={1.7} />
            <span className="hidden 2xl:inline">{isProbing ? "采集中" : "探测"}</span>
          </FluentButton>
        </div>
      </div>

      {/* Tab Content */}
      {tab === "lanes" ? (
        <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2.5">
          {/* Compact SVG Dependency DAG */}
          <div className="fluent-well p-2">
            <div className="mb-1.5 flex items-center justify-between px-0.5 text-[11px]">
              <span className="font-medium" style={{ color: "var(--text-secondary)" }}>
                数据依赖图 · PC{" "}
                <span className="font-mono-num" style={{ color: "var(--text-primary)" }}>
                  {hex32(req.pc_base)}
                </span>
              </span>
              <div className="flex items-center gap-1">
                {cleanResp.squashed_by_branch && (
                  <StatusBadge tone="crimson" className="!px-1.5 !py-0 !text-[10px]">
                    分支冲刷
                  </StatusBadge>
                )}
                {dualRawLanes.some(Boolean) && (
                  <StatusBadge tone="amber" className="!px-1.5 !py-0 !text-[10px]">
                    <AlertTriangle className="h-2.5 w-2.5" strokeWidth={1.8} />
                    双 RAW
                  </StatusBadge>
                )}
              </div>
            </div>

            <svg viewBox="0 0 388 106" className="w-full h-[102px] overflow-visible">
              <defs>
                <marker
                  id="insp-raw-rs1"
                  viewBox="0 0 8 8"
                  refX="6.8"
                  refY="4"
                  markerWidth="5.5"
                  markerHeight="5.5"
                  orient="auto"
                >
                  <path d="M 0 1 L 7 4 L 0 7 z" style={{ fill: "var(--crimson-fg)" }} />
                </marker>
                <marker
                  id="insp-raw-rs2"
                  viewBox="0 0 8 8"
                  refX="6.8"
                  refY="4"
                  markerWidth="5.5"
                  markerHeight="5.5"
                  orient="auto"
                >
                  <path d="M 0 1 L 7 4 L 0 7 z" style={{ fill: "var(--amber-text)" }} />
                </marker>
              </defs>

              {/* Forwarding arcs */}
              {edges.length === 0 ? (
                <text
                  x="194"
                  y="25"
                  textAnchor="middle"
                  fontSize="10"
                  style={{ fill: "var(--text-muted)" }}
                >
                  当前窗口无跨通道 RAW 前递依赖
                </text>
              ) : (
                edges.map((e, idx) => {
                  const x1 = 48 + e.from * 97;
                  const x2 = 48 + e.to * 97;
                  const span = e.to - e.from;
                  const archY = Math.max(8, 38 - span * 10 - (e.port === "rs2" ? 5 : 0));
                  const midX = (x1 + x2) / 2;
                  const strokeVar =
                    e.port === "rs1" ? "var(--crimson-fg)" : "var(--amber-text)";
                  const marker =
                    e.port === "rs1" ? "url(#insp-raw-rs1)" : "url(#insp-raw-rs2)";
                  const pillY = archY + (44 - archY) * 0.28;
                  return (
                    <g key={idx}>
                      <path
                        d={`M ${x1 + 10} 44 Q ${midX} ${archY} ${x2 - 10} 44`}
                        fill="none"
                        strokeWidth="1.6"
                        markerEnd={marker}
                        style={{ stroke: strokeVar }}
                      />
                      <rect
                        x={midX - 18}
                        y={pillY - 7}
                        width="36"
                        height="14"
                        rx="7"
                        style={{
                          fill: "var(--card-bg)",
                          stroke: strokeVar,
                          strokeWidth: 0.9,
                        }}
                      />
                      <text
                        x={midX}
                        y={pillY + 3.2}
                        textAnchor="middle"
                        fontSize="8.8"
                        fontWeight="600"
                        fontFamily="JetBrains Mono, monospace"
                        style={{ fill: strokeVar }}
                      >
                        x{e.reg}
                      </text>
                    </g>
                  );
                })
              )}

              {/* 4 Lane Nodes */}
              {[0, 1, 2, 3].map((w) => {
                const cx = 48 + w * 97;
                const committed = cleanResp.commit[w];
                const squashed = !committed;
                const diverged = laneDiverged[w];
                const isSelected = selectedLane === w;
                const laneStable = conv?.lane_final_stable?.[w];
                const convergedNow =
                  laneStable != null && laneStable >= 0 && hClamped >= laneStable;

                const borderVar = diverged
                  ? "var(--crimson-solid)"
                  : squashed
                    ? "var(--text-disabled)"
                    : isSelected
                      ? "var(--accent)"
                      : convergedNow
                        ? "var(--emerald-fg)"
                        : "var(--divider)";
                const opcodeWord = (disasms[w] ?? "—").split(/\s+/)[0] ?? "—";
                return (
                  <g
                    key={w}
                    className="cursor-pointer"
                    onClick={() => onSelectLane(w)}
                  >
                    <rect
                      x={cx - 44}
                      y={44}
                      width="88"
                      height="56"
                      rx="7"
                      style={{
                        fill: diverged
                          ? "var(--crimson-bg)"
                          : squashed
                            ? "var(--well-bg-subtle)"
                            : "var(--card-bg)",
                        stroke: borderVar,
                        strokeWidth: diverged || isSelected ? 1.8 : 1,
                        strokeDasharray: squashed && !diverged ? "3 2.5" : undefined,
                      }}
                    />
                    <text
                      x={cx - 36}
                      y={60}
                      fontSize="10.5"
                      fontWeight="700"
                      style={{
                        fill: diverged
                          ? "var(--crimson-fg)"
                          : squashed
                            ? "var(--text-muted)"
                            : `var(--lane-${w})`,
                      }}
                    >
                      L{w}
                    </text>
                    <text
                      x={cx + 36}
                      y={60}
                      textAnchor="end"
                      fontSize="8.8"
                      fontWeight="600"
                      style={{
                        fill: diverged
                          ? "var(--crimson-fg)"
                          : squashed
                            ? "var(--text-muted)"
                            : convergedNow
                              ? "var(--emerald-fg)"
                              : "var(--amber-text)",
                      }}
                    >
                      {diverged
                        ? "出错"
                        : squashed
                          ? "冲刷"
                          : probePacket
                            ? convergedNow
                              ? "收敛"
                              : "计算中"
                            : "就绪"}
                    </text>
                    <text
                      x={cx - 36}
                      y={76}
                      fontSize="10.5"
                      fontWeight="600"
                      fontFamily="JetBrains Mono, monospace"
                      textDecoration={squashed ? "line-through" : undefined}
                      style={{
                        fill: squashed ? "var(--text-muted)" : "var(--text-primary)",
                      }}
                    >
                      {opcodeWord.slice(0, 9)}
                    </text>
                    <text
                      x={cx - 36}
                      y={91}
                      fontSize="8.6"
                      fontFamily="JetBrains Mono, monospace"
                      style={{
                        fill: diverged ? "var(--crimson-fg)" : "var(--text-muted)",
                      }}
                    >
                      {diverged && intervenedResp
                        ? hex32Raw(intervenedResp.alu_out[w])
                        : hex32Raw(cleanResp.alu_out[w])}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* 4 Compact Expandable Lane Cards */}
          <div className="space-y-2">
            {[0, 1, 2, 3].map((w) => {
              const inst = req.insts[w];
              const rd = decodeRd(inst);
              const r1 = decodeRs1(inst);
              const r2 = decodeRs2(inst);
              const f1 = fwdLabelZh(cleanResp.fwd_rs1?.[w]);
              const f2 = fwdLabelZh(cleanResp.fwd_rs2?.[w]);
              const edge1 = edges.find((e) => e.to === w && e.port === "rs1");
              const edge2 = edges.find((e) => e.to === w && e.port === "rs2");
              const committed = cleanResp.commit[w];
              const diverged = laneDiverged[w];
              const isSelected = selectedLane === w;
              const shadowMatch =
                shadow == null ||
                ((shadow.alu_out[w] >>> 0) === (cleanResp.alu_out[w] >>> 0) &&
                  shadow.commit[w] === cleanResp.commit[w]);

              const cleanAlu = cleanResp.alu_out[w] >>> 0;
              const curAlu = intervenedResp
                ? (intervenedResp.alu_out[w] >>> 0)
                : cleanAlu;
              const firstArr = conv?.alu_first_correct?.[w];
              const finalArr = conv?.alu_final_stable?.[w];
              const laneStable = conv?.lane_final_stable?.[w] ?? -1;
              const convergedNow =
                probePacket != null && laneStable >= 0 && hClamped >= laneStable;
              const isOpen = expanded[w] === true;

              // Compute convergence progress fraction vs halfStep
              const progressPct = probePacket
                ? laneStable > 0
                  ? Math.min(100, Math.max(0, (hClamped / laneStable) * 100))
                  : laneStable === 0
                    ? 100
                    : Math.min(100, (hClamped / Math.max(1, numHalfSteps - 1)) * 100)
                : 0;

              let flippedBitCount = 0;
              if (hasActiveIntervention && probePacket?.cleanAluLogits) {
                for (let b = 0; b < 32; b++) {
                  const idx = (hClamped * 4 + w) * 32 + b;
                  const cBit = probePacket.cleanAluLogits[idx] >= 0 ? 1 : 0;
                  const iBit = probePacket.aluLogits[idx] >= 0 ? 1 : 0;
                  if (cBit !== iBit) flippedBitCount++;
                }
              }

              const cardBorder = diverged
                ? "var(--crimson-border)"
                : isSelected
                  ? "var(--accent-soft-border)"
                  : undefined;

              return (
                <div
                  key={w}
                  className="overflow-hidden rounded-[8px] border transition-colors"
                  style={{
                    backgroundColor: diverged
                      ? "var(--crimson-bg)"
                      : "var(--card-bg-elevated)",
                    borderColor: cardBorder ?? "var(--control-border)",
                    borderTopColor:
                      cardBorder ?? "var(--control-border-top)",
                    borderBottomColor:
                      cardBorder ?? "var(--control-border-bottom)",
                  }}
                >
                  {/* Card Header */}
                  <div
                    role="button"
                    tabIndex={0}
                    onClick={() => {
                      onSelectLane(w);
                      setExpanded((prev) => ({ ...prev, [w]: !isOpen }));
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onSelectLane(w);
                        setExpanded((prev) => ({ ...prev, [w]: !isOpen }));
                      }
                    }}
                    className="flex flex-col gap-1.5 px-2.5 py-2 cursor-pointer transition-colors hover:bg-[var(--card-bg-hover)]"
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span
                          className="h-2 w-2 rounded-full shrink-0"
                          style={{
                            backgroundColor: diverged
                              ? "var(--crimson-solid)"
                              : `var(--lane-${w})`,
                          }}
                        />
                        <span
                          className="font-mono-num text-[11px] font-semibold shrink-0"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          L{w}
                        </span>
                        <span
                          className={`font-mono-num text-[12px] font-semibold truncate ${!committed ? "line-through opacity-70" : ""}`}
                          style={{ color: "var(--text-primary)" }}
                          title={disasms[w]}
                        >
                          {disasms[w]}
                        </span>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        {diverged ? (
                          <StatusBadge tone="crimson" className="!px-1.5 !py-0 !text-[10px]">
                            干预出错
                          </StatusBadge>
                        ) : !committed ? (
                          <StatusBadge tone="neutral" className="!px-1.5 !py-0 !text-[10px]">
                            已冲刷
                          </StatusBadge>
                        ) : !probePacket ? (
                          <StatusBadge tone="neutral" className="!px-1.5 !py-0 !text-[10px]">
                            未探测
                          </StatusBadge>
                        ) : convergedNow ? (
                          <StatusBadge tone="emerald" className="!px-1.5 !py-0 !text-[10px]">
                            已收敛
                          </StatusBadge>
                        ) : (
                          <StatusBadge tone="amber" className="!px-1.5 !py-0 !text-[10px]">
                            计算中
                          </StatusBadge>
                        )}
                        <ChevronDown
                          strokeWidth={1.7}
                          className="h-3.5 w-3.5 shrink-0 transition-transform duration-200"
                          style={{
                            color: "var(--text-muted)",
                            transform: isOpen ? "rotate(180deg)" : "rotate(0deg)",
                          }}
                        />
                      </div>
                    </div>

                    {/* Convergence progress bar + inline ALU hex */}
                    <div className="flex items-center gap-2">
                      <div
                        className="h-1 flex-1 overflow-hidden rounded-full"
                        style={{ backgroundColor: "var(--divider)" }}
                        title={
                          laneStable >= 0
                            ? `当前半步 h=${hClamped} / 稳定半步 h=${laneStable}`
                            : "尚未稳定收敛"
                        }
                      >
                        <div
                          className="h-full rounded-full transition-all duration-150"
                          style={{
                            width: `${progressPct}%`,
                            backgroundColor: diverged
                              ? "var(--crimson-solid)"
                              : !committed
                                ? "var(--text-disabled)"
                                : convergedNow
                                  ? "var(--emerald-fg)"
                                  : "var(--amber-fg)",
                          }}
                        />
                      </div>
                      <div className="flex items-center gap-1 font-mono-num text-[10.5px] shrink-0">
                        {diverged && intervenedResp ? (
                          <>
                            <span
                              className="line-through opacity-75"
                              style={{ color: "var(--text-muted)" }}
                              title="原始基线输出"
                            >
                              {hex32Raw(cleanAlu)}
                            </span>
                            <span style={{ color: "var(--crimson-fg)" }}>→</span>
                            <span
                              className="font-semibold"
                              style={{ color: "var(--crimson-fg)" }}
                              title="干预后输出"
                            >
                              {hex32Raw(curAlu)}
                            </span>
                          </>
                        ) : (
                          <span style={{ color: "var(--text-secondary)" }}>
                            {hex32Raw(cleanAlu)}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Collapsible Details */}
                  <div className="fluent-expander-grid" data-open={isOpen ? "true" : "false"}>
                    <div className="fluent-expander-inner">
                      <div
                        className="space-y-2.5 px-2.5 py-2.5"
                        style={{
                          borderTop: "1px solid var(--divider-subtle)",
                          backgroundColor: "var(--well-bg-subtle)",
                        }}
                      >
                        {/* Operands & Forwarding */}
                        <div className="space-y-1 text-[11px]">
                          <div className="flex items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-1.5 font-mono-num min-w-0">
                              <span style={{ color: "var(--text-muted)" }}>rs1</span>
                              <span style={{ color: "var(--text-secondary)" }}>x{r1}</span>
                              <span className="truncate" style={{ color: "var(--text-primary)" }}>
                                {hex32(req.rs1_vals[w])}
                              </span>
                            </span>
                            <StatusBadge
                              tone={edge1 ? "crimson" : f1.tone}
                              className="!px-1.5 !py-0 !text-[10px]"
                            >
                              {edge1 ? `前递自 L${edge1.from}` : f1.text}
                            </StatusBadge>
                          </div>
                          <div className="flex items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-1.5 font-mono-num min-w-0">
                              <span style={{ color: "var(--text-muted)" }}>rs2</span>
                              <span style={{ color: "var(--text-secondary)" }}>x{r2}</span>
                              <span className="truncate" style={{ color: "var(--text-primary)" }}>
                                {hex32(req.rs2_vals[w])}
                              </span>
                            </span>
                            <StatusBadge
                              tone={edge2 ? "amber" : f2.tone}
                              className="!px-1.5 !py-0 !text-[10px]"
                            >
                              {edge2 ? `前递自 L${edge2.from}` : f2.text}
                            </StatusBadge>
                          </div>
                        </div>

                        {/* Micro-arch control badges */}
                        <div className="flex flex-wrap items-center gap-1">
                          {dualRawLanes[w] && (
                            <StatusBadge tone="amber" className="!px-1.5 !py-0 !text-[10px]">
                              双 RAW
                            </StatusBadge>
                          )}
                          <StatusBadge
                            tone={committed ? "accent" : "neutral"}
                            className="!px-1.5 !py-0 !text-[10px]"
                          >
                            {committed ? "commit" : "已冲刷"}
                          </StatusBadge>
                          {cleanResp.rd_we[w] && rd !== 0 && (
                            <StatusBadge tone="neutral" className="!px-1.5 !py-0 !text-[10px]">
                              写 x{rd}
                            </StatusBadge>
                          )}
                          {cleanResp.mem_op?.[w] && cleanResp.mem_op[w] !== "None" ? (
                            <StatusBadge tone="amber" className="!px-1.5 !py-0 !text-[10px]">
                              {cleanResp.mem_op[w]}
                            </StatusBadge>
                          ) : (
                            <>
                              {cleanResp.mem_re?.[w] && (
                                <StatusBadge tone="amber" className="!px-1.5 !py-0 !text-[10px]">
                                  访存读
                                </StatusBadge>
                              )}
                              {cleanResp.mem_we?.[w] && (
                                <StatusBadge tone="amber" className="!px-1.5 !py-0 !text-[10px]">
                                  访存写
                                </StatusBadge>
                              )}
                            </>
                          )}
                          <StatusBadge
                            tone={shadowMatch ? "emerald" : "crimson"}
                            className="!px-1.5 !py-0 !text-[10px]"
                          >
                            {shadowMatch ? "Shadow 一致" : "Shadow 失配"}
                          </StatusBadge>
                          {flippedBitCount > 0 && (
                            <StatusBadge tone="crimson" className="!px-1.5 !py-0 !text-[10px]">
                              当前步翻转 {flippedBitCount} 位
                            </StatusBadge>
                          )}
                        </div>

                        {/* Interactive 32-bit strip (2 crisp rows of 16) */}
                        <div>
                          <div
                            className="mb-1 flex items-center justify-between text-[10px]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            <span>32 位状态（点击任意位查看波形）</span>
                            <span className="font-mono-num">h={hClamped}</span>
                          </div>
                          <div className="space-y-1">
                            {[
                              { label: "31..16", start: 31 },
                              { label: "15..0", start: 15 },
                            ].map((row) => (
                              <div key={row.label} className="grid grid-cols-16 gap-[2px]">
                                {Array.from({ length: 16 }, (_, i) => {
                                  const b = row.start - i;
                                  const cleanBit = (cleanAlu >>> b) & 1;
                                  const finalDiff =
                                    intervenedResp != null &&
                                    ((intervenedResp.alu_out[w] >>> b) & 1) !== cleanBit;
                                  const firstH = firstArr?.[b] ?? -1;
                                  const finalH = finalArr?.[b] ?? -1;
                                  const isLocked = finalH >= 0 && hClamped >= finalH;
                                  const isSettling =
                                    !isLocked && firstH >= 0 && hClamped >= firstH;
                                  const isFocused = selectedLane === w && selectedBit === b;

                                  let curBit = cleanBit;
                                  let curCleanLogitBit = cleanBit;
                                  let flippedNow = false;
                                  if (probePacket) {
                                    const idx = (hClamped * 4 + w) * 32 + b;
                                    curBit = probePacket.aluLogits[idx] >= 0 ? 1 : 0;
                                    if (hasActiveIntervention && probePacket.cleanAluLogits) {
                                      curCleanLogitBit =
                                        probePacket.cleanAluLogits[idx] >= 0 ? 1 : 0;
                                      flippedNow = curBit !== curCleanLogitBit;
                                    }
                                  }

                                  const isFlipped = flippedNow || (finalDiff && hClamped >= numHalfSteps - 1);

                                  const bg = isFlipped
                                    ? "var(--crimson-bg)"
                                    : isLocked
                                      ? "var(--emerald-bg)"
                                      : isSettling
                                        ? "var(--amber-bg)"
                                        : probePacket
                                          ? curBit === cleanBit
                                            ? "var(--accent-soft-bg)"
                                            : "var(--crimson-bg)"
                                          : "var(--card-bg)";
                                  const fg = isFlipped
                                    ? "var(--crimson-fg)"
                                    : isLocked
                                      ? "var(--emerald-fg)"
                                      : isSettling
                                        ? "var(--amber-text)"
                                        : probePacket
                                          ? curBit === cleanBit
                                            ? "var(--accent)"
                                            : "var(--crimson-fg)"
                                          : "var(--text-secondary)";
                                  const bd = isFlipped
                                    ? "var(--crimson-solid)"
                                    : isFocused
                                      ? "var(--accent)"
                                      : isLocked
                                        ? "var(--emerald-border)"
                                        : isSettling
                                          ? "var(--amber-border)"
                                          : "var(--divider)";

                                  return (
                                    <button
                                      key={b}
                                      type="button"
                                      onClick={() => onInspectBit(w, b)}
                                      title={`Lane ${w} · Bit ${b}：当前=${curBit} 基线=${cleanBit}${isFlipped ? "（干预翻转）" : ""}${firstH >= 0 ? ` · 首次正确 h=${firstH}` : ""}${finalH >= 0 ? ` · 稳定 h=${finalH}` : ""}`}
                                      className="flex flex-col items-center justify-center rounded-[3px] border py-[2px] font-mono-num cursor-pointer transition-transform hover:scale-110"
                                      style={{
                                        backgroundColor: bg,
                                        color: fg,
                                        borderColor: bd,
                                        boxShadow: isFocused
                                          ? "0 0 0 1.5px var(--accent)"
                                          : isFlipped
                                            ? "0 0 0 0.5px var(--crimson-solid)"
                                            : undefined,
                                      }}
                                    >
                                      <span className="text-[10px] font-bold leading-none">
                                        {curBit}
                                      </span>
                                      <span className="text-[7px] opacity-65 mt-[1px] leading-none">
                                        {b}
                                      </span>
                                    </button>
                                  );
                                })}
                              </div>
                            ))}
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        /* 32-Register File Tab (2-column clean table) */
        <div className="flex-1 min-h-0 overflow-y-auto p-2.5">
          <div className="fluent-well grid grid-cols-2 gap-1 p-1.5">
            {Array.from({ length: 32 }, (_, idx) => {
              const isMod = modifiedRegs.has(idx);
              return (
                <div
                  key={idx}
                  className="flex items-center justify-between gap-1 rounded-[5px] border px-2 py-1 font-mono-num text-[11px] transition-colors"
                  style={
                    isMod
                      ? {
                          backgroundColor: "var(--accent-soft-bg)",
                          borderColor: "var(--accent-soft-border)",
                          color: "var(--text-primary)",
                        }
                      : {
                          backgroundColor: "transparent",
                          borderColor: "transparent",
                          color: "var(--text-secondary)",
                        }
                  }
                >
                  <div className="flex items-center gap-1 min-w-0">
                    <span
                      className="font-semibold shrink-0"
                      style={{ color: isMod ? "var(--accent)" : "var(--text-muted)" }}
                    >
                      x{idx}
                    </span>
                    <span
                      className="text-[9.5px] truncate"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {ABI_NAMES[idx]}
                    </span>
                  </div>
                  <span
                    className={isMod ? "font-semibold shrink-0" : "shrink-0"}
                    style={{
                      color: isMod ? "var(--text-primary)" : "var(--text-secondary)",
                    }}
                  >
                    {hex32Raw(regs[idx])}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Footer Next PC */}
      <div
        className="flex items-center justify-between gap-2 px-3 py-2 text-[11px] shrink-0"
        style={{ borderTop: "1px solid var(--divider-subtle)" }}
      >
        <span className="font-mono-num" style={{ color: "var(--text-muted)" }}>
          下一 PC{" "}
          <span className="font-medium" style={{ color: "var(--text-primary)" }}>
            {hex32(cleanResp.next_pc)}
          </span>
          {intervenedResp &&
            (intervenedResp.next_pc >>> 0) !== (cleanResp.next_pc >>> 0) && (
              <span className="ml-1.5 font-semibold" style={{ color: "var(--crimson-fg)" }}>
                → {hex32(intervenedResp.next_pc)}
              </span>
            )}
        </span>
        <span className="font-mono-num" style={{ color: "var(--text-muted)" }}>
          Lane {selectedLane} · b{selectedBit}
        </span>
      </div>
    </div>
  );
}
