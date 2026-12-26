import { useMemo, useState } from "react";
import {
  ArrowRight,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  Upload,
} from "lucide-react";
import { useObservatoryStore } from "../store/useObservatoryStore";
import {
  HeadAblation,
  InterventionSpec,
  SlotIntervention,
  hex32,
  hex32Raw,
} from "../types/protocol";
import {
  FluentButton,
  PanelHeader,
  StatusBadge,
  ToggleSwitch,
} from "../components/Primitives";

interface PresetExp {
  id: string;
  label: string;
  detail: string;
  spec: InterventionSpec;
}

const MECHANISTIC_PRESETS: PresetExp[] = [
  {
    id: "disable_s0_sa_h2",
    label: "关闭 S0.SA.H2（数据前递旁路）",
    detail: "全程清零该注意力头：独立指令 Lane 0 保持正确，依赖 RAW 前递的 Lane 1–3 出现分叉",
    spec: {
      num_loops: 12,
      head_ablations: [
        { loop_start: 0, loop_end: 11, sublayer: 0, kind: "sa", head: 2, mode: "zero" },
      ],
    },
  },
  {
    id: "disable_s0_sa_h7",
    label: "关闭 S0.SA.H7（独立算术）",
    detail: "全程清零该头，检验其对单通道独立 ALU 计算的因果贡献",
    spec: {
      num_loops: 12,
      head_ablations: [
        { loop_start: 0, loop_end: 11, sublayer: 0, kind: "sa", head: 7, mode: "zero" },
      ],
    },
  },
  {
    id: "disable_s1_sa_h6",
    label: "关闭 S1.SA.H6（多跳 RAW 干扰头）",
    detail: "全程清零该头，移除已知的多跳 RAW 负向干扰分量（准确率提升 +16.4%）",
    spec: {
      num_loops: 12,
      head_ablations: [
        { loop_start: 0, loop_end: 11, sublayer: 1, kind: "sa", head: 6, mode: "zero" },
      ],
    },
  },
  {
    id: "disable_s0_ca_h6",
    label: "关闭 S0.CA.H6（前端取数）",
    detail: "清零交叉注意力取数头，观察指令记忆槽读取受阻后的传播效应",
    spec: {
      num_loops: 12,
      head_ablations: [
        { loop_start: 0, loop_end: 11, sublayer: 0, kind: "ca", head: 6, mode: "zero" },
      ],
    },
  },
  {
    id: "noise_loop4",
    label: "第 4 轮注入 σ=0.35 噪声（自愈吸引子验证）",
    detail: "向全部 172 个工作槽注入高斯扰动，观察循环吸引子能否在第 12 轮前自动修复",
    spec: {
      num_loops: 12,
      slot_interventions: [
        {
          slots: Array.from({ length: 172 }, (_, i) => i),
          loop_start: 4,
          loop_end: 4,
          mode: "noise",
          sigma: 0.35,
        },
      ],
    },
  },
  {
    id: "extrap_t16",
    label: "外推至 T=16 轮",
    detail: "将循环推理步数从 12 轮外推至 16 轮（loop_step_emb 钳位至 L11）",
    spec: { num_loops: 16 },
  },
  {
    id: "extrap_t24",
    label: "外推至 T=24 轮",
    detail: "深度外推至 24 轮（共 49 个半步），测试长期稳定性与漂移",
    spec: { num_loops: 24 },
  },
];

export function Workspace02Lab() {
  const probePacket = useObservatoryStore((s) => s.probePacket);
  const selectedEntry = useObservatoryStore((s) => s.selectedEntry);
  const sessionState = useObservatoryStore((s) => s.sessionState);
  const history = useObservatoryStore((s) => s.history);
  const isProbing = useObservatoryStore((s) => s.isProbing);
  const isLoadingAction = useObservatoryStore((s) => s.isLoadingAction);

  const runIntervention = useObservatoryStore((s) => s.runIntervention);
  const applyInterventionToVm = useObservatoryStore((s) => s.applyInterventionToVm);
  const restoreCleanAndResume = useObservatoryStore((s) => s.restoreCleanAndResume);
  const jumpToDivergingBit = useObservatoryStore((s) => s.jumpToDivergingBit);

  // Builder state
  const [numLoops, setNumLoops] = useState(12);
  const [headAblations, setHeadAblations] = useState<HeadAblation[]>([
    { loop_start: 0, loop_end: 11, sublayer: 0, kind: "sa", head: 2, mode: "zero", scale: 0 },
  ]);
  const [slotMode, setSlotMode] = useState<SlotIntervention["mode"]>("noise");
  const [slotStart, setSlotStart] = useState(4);
  const [slotEnd, setSlotEnd] = useState(4);
  const [slotSigma, setSlotSigma] = useState(0.35);
  const [slotRange, setSlotRange] = useState("0-127");
  const [enableSlotInt, setEnableSlotInt] = useState(false);
  const [donorWinIdx, setDonorWinIdx] = useState<string>("");

  const activeWindow = selectedEntry ?? sessionState?.last_entry ?? null;

  const parseSlotList = (txt: string): number[] => {
    const out = new Set<number>();
    for (const part of txt.split(",")) {
      const p = part.trim();
      if (!p) continue;
      if (p.includes("-")) {
        const [aStr, bStr] = p.split("-");
        const a = Math.max(0, Math.min(171, Number(aStr)));
        const b = Math.max(0, Math.min(171, Number(bStr)));
        if (Number.isFinite(a) && Number.isFinite(b)) {
          for (let i = Math.min(a, b); i <= Math.max(a, b); i++) out.add(i);
        }
      } else {
        const v = Number(p);
        if (Number.isFinite(v) && v >= 0 && v < 172) out.add(v);
      }
    }
    return [...out];
  };

  const buildCustomSpec = (): InterventionSpec => {
    const slots: SlotIntervention[] = [];
    if (enableSlotInt) {
      const donor =
        donorWinIdx.trim() !== ""
          ? history.find((h) => h.window_idx === Number(donorWinIdx))?.request ?? null
          : null;
      slots.push({
        slots: parseSlotList(slotRange),
        loop_start: slotStart,
        loop_end: slotEnd,
        mode: slotMode,
        sigma: slotMode === "noise" ? slotSigma : undefined,
        scale: slotMode === "scale" ? slotSigma : undefined,
        donor_request: donor,
        donor_window_idx: donorWinIdx.trim() !== "" ? Number(donorWinIdx) : null,
      });
    }
    return {
      num_loops: numLoops,
      head_ablations: headAblations,
      slot_interventions: slots.length > 0 ? slots : undefined,
    };
  };

  const addHeadRow = () => {
    setHeadAblations((prev) => [
      ...prev,
      {
        loop_start: 0,
        loop_end: numLoops - 1,
        sublayer: 0,
        kind: "sa",
        head: 0,
        mode: "zero",
        scale: 0,
      },
    ]);
  };

  const cleanResp = probePacket?.header?.clean_response ?? null;
  const intResp = probePacket?.header?.intervened_response ?? null;
  const diffSummary = probePacket?.header?.diff_summary ?? null;
  const firstDiff = diffSummary?.first_diff ?? null;

  const laneRows = useMemo(() => {
    if (!cleanResp || !intResp) return null;
    return [0, 1, 2, 3].map((w) => {
      const a = cleanResp.alu_out[w] >>> 0;
      const b = intResp.alu_out[w] >>> 0;
      const xor = (a ^ b) >>> 0;
      const commitChanged = cleanResp.commit[w] !== intResp.commit[w];
      const rdChanged = cleanResp.rd_we[w] !== intResp.rd_we[w];
      return {
        lane: w,
        disasm: probePacket?.header?.disasms?.[w] ?? "—",
        a,
        b,
        xor,
        cleanCommit: cleanResp.commit[w],
        intCommit: intResp.commit[w],
        cleanRdWe: cleanResp.rd_we[w],
        intRdWe: intResp.rd_we[w],
        exact: xor === 0 && !commitChanged && !rdChanged,
      };
    });
  }, [cleanResp, intResp, probePacket?.header?.disasms]);

  return (
    <div className="grid h-full grid-cols-1 xl:grid-cols-12 gap-3.5 overflow-hidden p-4">
      {/* Left 5 cols: Presets + Custom Intervention Builder */}
      <div className="xl:col-span-5 flex flex-col gap-3 min-h-0 overflow-y-auto pr-1">
        <div className="fluent-card">
          <PanelHeader
            title="一键因果实验"
            subtitle="点击后对当前窗口自动运行原始 A 与干预 B 双对照"
          />
          <div className="p-3 space-y-1.5">
            {MECHANISTIC_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                disabled={!activeWindow || isProbing}
                onClick={() => void runIntervention(p.spec)}
                className="group flex w-full items-start justify-between gap-2.5 rounded-[7px] border px-3 py-2.5 text-left cursor-pointer transition-all hover:bg-[var(--card-bg-hover)] disabled:opacity-45 disabled:cursor-not-allowed active:scale-[0.992]"
                style={{
                  backgroundColor: "var(--well-bg)",
                  borderColor: "var(--divider-subtle)",
                }}
              >
                <div className="min-w-0">
                  <div className="text-[13px] font-medium" style={{ color: "var(--text-primary)" }}>
                    {p.label}
                  </div>
                  <div className="text-[12px] mt-0.5 leading-snug" style={{ color: "var(--text-muted)" }}>
                    {p.detail}
                  </div>
                </div>
                <ArrowRight
                  strokeWidth={1.7}
                  className="h-4 w-4 shrink-0 mt-0.5 transition-transform group-hover:translate-x-0.5"
                  style={{ color: "var(--accent)" }}
                />
              </button>
            ))}
          </div>
        </div>

        {/* Custom Intervention Builder */}
        <div className="fluent-card flex flex-col">
          <PanelHeader
            icon={<SlidersHorizontal strokeWidth={1.7} className="h-4 w-4" />}
            title="自定义干预配置"
            right={
              <FluentButton size="sm" onClick={addHeadRow}>
                <Plus strokeWidth={1.7} className="h-3.5 w-3.5" />
                添加注意力头
              </FluentButton>
            }
          />
          <div className="p-3.5 space-y-3.5 text-[13px]">
            {/* Loop Count T Slider */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[12px]">
                <span style={{ color: "var(--text-secondary)" }}>循环推理轮数 T</span>
                <span className="font-mono-num font-semibold" style={{ color: "var(--accent)" }}>
                  T = {numLoops}（共 {numLoops * 2 + 1} 个半步）
                </span>
              </div>
              <input
                type="range"
                min={1}
                max={32}
                value={numLoops}
                onChange={(e) => setNumLoops(Number(e.target.value))}
                className="fluent-slider w-full"
              />
            </div>

            {/* Head Ablation Rows */}
            <div className="space-y-2">
              <div className="text-[12px] font-medium" style={{ color: "var(--text-secondary)" }}>
                注意力头消融（24 个头可选）
              </div>
              {headAblations.length === 0 && (
                <div className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                  暂未配置注意力头干预项。
                </div>
              )}
              {headAblations.map((ab, idx) => (
                <div
                  key={idx}
                  className="fluent-well flex flex-wrap items-center gap-1.5 p-2 font-mono-num text-[12px]"
                >
                  <select
                    value={`${ab.sublayer}:${ab.kind}:${ab.head}`}
                    onChange={(e) => {
                      const [sub, k, h] = e.target.value.split(":");
                      setHeadAblations((prev) =>
                        prev.map((row, i) =>
                          i === idx
                            ? {
                                ...row,
                                sublayer: Number(sub) as 0 | 1,
                                kind: k as "sa" | "ca",
                                head: Number(h),
                              }
                            : row,
                        ),
                      );
                    }}
                    className="fluent-input px-1.5 py-1 text-[12px]"
                  >
                    {Array.from({ length: 8 }, (_, h) => (
                      <option key={`0:ca:${h}`} value={`0:ca:${h}`}>
                        S0.CA.H{h}
                      </option>
                    ))}
                    {Array.from({ length: 8 }, (_, h) => (
                      <option key={`0:sa:${h}`} value={`0:sa:${h}`}>
                        S0.SA.H{h}
                      </option>
                    ))}
                    {Array.from({ length: 8 }, (_, h) => (
                      <option key={`1:sa:${h}`} value={`1:sa:${h}`}>
                        S1.SA.H{h}
                      </option>
                    ))}
                  </select>

                  <select
                    value={ab.mode}
                    onChange={(e) =>
                      setHeadAblations((prev) =>
                        prev.map((row, i) =>
                          i === idx
                            ? { ...row, mode: e.target.value as HeadAblation["mode"] }
                            : row,
                        ),
                      )
                    }
                    className="fluent-input px-1.5 py-1 font-sans text-[12px]"
                  >
                    <option value="zero">清零</option>
                    <option value="mean">均值替换</option>
                    <option value="scale">按系数缩放</option>
                  </select>

                  {ab.mode === "scale" && (
                    <input
                      type="number"
                      step={0.1}
                      value={ab.scale ?? 1}
                      onChange={(e) =>
                        setHeadAblations((prev) =>
                          prev.map((row, i) =>
                            i === idx ? { ...row, scale: Number(e.target.value) } : row,
                          ),
                        )
                      }
                      className="fluent-input w-14 px-1.5 py-1 text-[12px]"
                    />
                  )}

                  <span className="font-sans text-[12px]" style={{ color: "var(--text-muted)" }}>
                    轮次
                  </span>
                  <input
                    type="number"
                    min={0}
                    max={numLoops - 1}
                    value={ab.loop_start}
                    onChange={(e) =>
                      setHeadAblations((prev) =>
                        prev.map((row, i) =>
                          i === idx ? { ...row, loop_start: Number(e.target.value) } : row,
                        ),
                      )
                    }
                    className="fluent-input w-12 px-1.5 py-1 text-[12px]"
                  />
                  <span style={{ color: "var(--text-muted)" }}>–</span>
                  <input
                    type="number"
                    min={0}
                    max={numLoops - 1}
                    value={ab.loop_end}
                    onChange={(e) =>
                      setHeadAblations((prev) =>
                        prev.map((row, i) =>
                          i === idx ? { ...row, loop_end: Number(e.target.value) } : row,
                        ),
                      )
                    }
                    className="fluent-input w-12 px-1.5 py-1 text-[12px]"
                  />
                  <button
                    type="button"
                    onClick={() => setHeadAblations((prev) => prev.filter((_, i) => i !== idx))}
                    className="ml-auto p-1 rounded-[4px] cursor-pointer hover:bg-[var(--crimson-bg)]"
                    style={{ color: "var(--text-muted)" }}
                    title="移除该项"
                  >
                    <Trash2 strokeWidth={1.7} className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>

            {/* Optional Slot Intervention */}
            <div className="fluent-well p-3 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <div className="text-[13px] font-medium" style={{ color: "var(--text-primary)" }}>
                    工作槽干预与跨运行移植
                  </div>
                  <div className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                    冻结、清零、噪声注入、缩放或从历史窗口移植激活
                  </div>
                </div>
                <ToggleSwitch
                  checked={enableSlotInt}
                  onChange={setEnableSlotInt}
                  ariaLabel="启用工作槽干预"
                />
              </div>

              {enableSlotInt && (
                <div className="grid grid-cols-2 gap-2 pt-1 text-[12px]">
                  <select
                    value={slotMode}
                    onChange={(e) => setSlotMode(e.target.value as SlotIntervention["mode"])}
                    className="fluent-input px-2 py-1.5"
                  >
                    <option value="noise">注入高斯噪声</option>
                    <option value="freeze">冻结槽位</option>
                    <option value="zero">槽位清零</option>
                    <option value="scale">系数缩放</option>
                    <option value="patch_from_donor">跨运行移植</option>
                  </select>
                  <input
                    type="text"
                    value={slotRange}
                    onChange={(e) => setSlotRange(e.target.value)}
                    placeholder="如 0-127 或 32-63"
                    className="fluent-input px-2 py-1.5 font-mono-num"
                  />
                  <div className="flex items-center gap-1.5">
                    <span style={{ color: "var(--text-muted)" }}>轮次</span>
                    <input
                      type="number"
                      min={0}
                      max={numLoops - 1}
                      value={slotStart}
                      onChange={(e) => setSlotStart(Number(e.target.value))}
                      className="fluent-input w-12 px-1.5 py-1 font-mono-num"
                    />
                    <span style={{ color: "var(--text-muted)" }}>–</span>
                    <input
                      type="number"
                      min={0}
                      max={numLoops - 1}
                      value={slotEnd}
                      onChange={(e) => setSlotEnd(Number(e.target.value))}
                      className="fluent-input w-12 px-1.5 py-1 font-mono-num"
                    />
                  </div>
                  {slotMode === "patch_from_donor" ? (
                    <input
                      type="number"
                      value={donorWinIdx}
                      onChange={(e) => setDonorWinIdx(e.target.value)}
                      placeholder="源窗口编号"
                      className="fluent-input px-2 py-1.5 font-mono-num"
                    />
                  ) : (
                    <input
                      type="number"
                      step={0.05}
                      value={slotSigma}
                      onChange={(e) => setSlotSigma(Number(e.target.value))}
                      placeholder="噪声 σ 或缩放系数"
                      className="fluent-input px-2 py-1.5 font-mono-num"
                    />
                  )}
                </div>
              )}
            </div>

            <FluentButton
              variant="accent"
              disabled={!activeWindow || isProbing}
              onClick={() => void runIntervention(buildCustomSpec())}
              className="w-full py-2"
            >
              <SlidersHorizontal strokeWidth={1.7} className="h-4 w-4" />
              <span>{isProbing ? "正在运行双对照…" : "运行因果干预（A/B 对照）"}</span>
            </FluentButton>
          </div>
        </div>
      </div>

      {/* Right 7 cols: Dual-Instance Run A vs Run B Comparison */}
      <div className="xl:col-span-7 fluent-card flex flex-col min-h-0 overflow-hidden">
        <PanelHeader
          title="双实例对照：原始运行 A 与干预运行 B"
          subtitle="逐通道、逐比特核对分叉位置，可直接跳转剖析台查看 2.5D 差异或写回虚拟机"
          right={
            <div className="flex items-center gap-2">
              <FluentButton
                variant="accent"
                size="sm"
                disabled={!intResp || isLoadingAction}
                onClick={() => void applyInterventionToVm()}
              >
                <Upload strokeWidth={1.7} className="h-3.5 w-3.5" />
                <span>应用到当前虚拟机</span>
              </FluentButton>
              <FluentButton
                size="sm"
                disabled={isLoadingAction}
                onClick={() => void restoreCleanAndResume()}
              >
                <RotateCcw strokeWidth={1.7} className="h-3.5 w-3.5" />
                <span>恢复干净快照并继续</span>
              </FluentButton>
            </div>
          }
        />

        <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
          {!laneRows ? (
            <div
              className="flex h-full items-center justify-center text-center text-[13px] px-6"
              style={{ color: "var(--text-muted)" }}
            >
              在左侧点击任意一键实验或运行自定义干预，即可在此处逐位对比「原始运行 A」与「干预运行 B」。
            </div>
          ) : (
            <>
              {/* Summary Bar + First Diverging Bit Jump to 剖析台 */}
              <div className="fluent-well flex flex-wrap items-center justify-between gap-2.5 px-3.5 py-2.5">
                <div className="flex items-center gap-2.5 text-[12px]">
                  <StatusBadge
                    tone={(diffSummary?.flipped_bits_total ?? 0) === 0 ? "emerald" : "crimson"}
                    dot
                  >
                    翻转比特数：{diffSummary?.flipped_bits_total ?? 0}
                  </StatusBadge>
                  <span className="font-mono-num" style={{ color: "var(--text-muted)" }}>
                    窗口 #{probePacket?.header?.window_idx} · T={probePacket?.numLoops} 轮
                  </span>
                </div>
                {firstDiff && (
                  <FluentButton
                    variant="crimson"
                    size="sm"
                    onClick={() =>
                      jumpToDivergingBit(firstDiff.lane, firstDiff.bit, firstDiff.half_step, 1)
                    }
                  >
                    <span>
                      在剖析台查看 2.5D 差异（Lane {firstDiff.lane} · Bit {firstDiff.bit}，h={firstDiff.half_step}）
                    </span>
                    <ArrowRight strokeWidth={1.7} className="h-3.5 w-3.5" />
                  </FluentButton>
                )}
              </div>

              {/* Lane-by-Lane Comparison */}
              <div className="space-y-2.5">
                {laneRows.map((row) => (
                  <div
                    key={row.lane}
                    className="rounded-[8px] border p-3.5 space-y-2.5"
                    style={
                      row.exact
                        ? {
                            backgroundColor: "var(--well-bg)",
                            borderColor: "var(--divider)",
                          }
                        : {
                            backgroundColor: "var(--crimson-bg)",
                            borderColor: "var(--crimson-border)",
                          }
                    }
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 font-mono-num text-[13px]">
                        <span
                          className="font-semibold px-2 py-0.5 rounded-[5px] text-[12px]"
                          style={{
                            backgroundColor: "var(--accent-soft-bg)",
                            color: "var(--accent)",
                          }}
                        >
                          Lane {row.lane}
                        </span>
                        <span className="font-medium" style={{ color: "var(--text-primary)" }}>
                          {row.disasm}
                        </span>
                      </div>
                      <StatusBadge tone={row.exact ? "emerald" : "crimson"}>
                        {row.exact ? "完全一致" : "出现分叉"}
                      </StatusBadge>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 font-mono-num text-[12px]">
                      <div>
                        <span className="font-sans" style={{ color: "var(--text-muted)" }}>
                          原始运行 A：
                        </span>
                        <span className="font-medium" style={{ color: "var(--accent)" }}>
                          {hex32(row.a)}
                        </span>
                        <span className="ml-1.5 text-[11px]" style={{ color: "var(--text-muted)" }}>
                          c={row.cleanCommit ? 1 : 0} we={row.cleanRdWe ? 1 : 0}
                        </span>
                      </div>
                      <div>
                        <span className="font-sans" style={{ color: "var(--text-muted)" }}>
                          干预运行 B：
                        </span>
                        <span
                          className="font-medium"
                          style={{ color: row.exact ? "var(--emerald-fg)" : "var(--crimson-fg)" }}
                        >
                          {hex32(row.b)}
                        </span>
                        <span className="ml-1.5 text-[11px]" style={{ color: "var(--text-muted)" }}>
                          c={row.intCommit ? 1 : 0} we={row.intRdWe ? 1 : 0}
                        </span>
                      </div>
                      <div>
                        <span className="font-sans" style={{ color: "var(--text-muted)" }}>
                          XOR 差异掩码：
                        </span>
                        <span
                          className={row.xor === 0 ? "" : "font-semibold"}
                          style={{ color: row.xor === 0 ? "var(--text-muted)" : "var(--crimson-fg)" }}
                        >
                          {hex32Raw(row.xor)}
                        </span>
                      </div>
                    </div>

                    {/* 32-bit XOR mask strip */}
                    <div className="grid grid-cols-16 sm:grid-cols-32 gap-[3px]">
                      {Array.from({ length: 32 }, (_, idx) => {
                        const b = 31 - idx;
                        const flipped = ((row.xor >>> b) & 1) === 1;
                        return (
                          <button
                            key={b}
                            type="button"
                            onClick={() =>
                              jumpToDivergingBit(
                                row.lane,
                                b,
                                firstDiff && firstDiff.lane === row.lane
                                  ? firstDiff.half_step
                                  : probePacket!.numHalfSteps - 1,
                                1,
                              )
                            }
                            title={`Lane ${row.lane} · Bit ${b} — ${flipped ? "发生翻转" : "未变化"}（点击在剖析台查看 2.5D 差异）`}
                            className="h-5 rounded-[3px] font-mono-num text-[9px] flex items-center justify-center cursor-pointer transition-transform hover:scale-110"
                            style={
                              flipped
                                ? {
                                    backgroundColor: "var(--crimson-solid)",
                                    color: "#FFFFFF",
                                    fontWeight: 700,
                                  }
                                : {
                                    backgroundColor: "var(--card-bg)",
                                    color: "var(--text-muted)",
                                    border: "1px solid var(--divider-subtle)",
                                  }
                            }
                          >
                            {b}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
