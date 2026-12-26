import { Filter, GitBranch, SlidersHorizontal, Zap } from "lucide-react";
import type {
  AttnFilterMode,
  HeadAblation,
  SelectedHead,
} from "../../types/protocol";
import {
  HEAD_CATALOG,
  HEAD_GROUPS,
  getHeadColor,
  getHeadMeta,
  sameHeadRef,
  type ThemeMode,
} from "../../viz/HeadCatalog";
import { ToggleSwitch } from "../Primitives";

const FILTER_OPTIONS: readonly { id: AttnFilterMode; label: string }[] = [
  { id: "all", label: "全部" },
  { id: "focused_lane", label: "当前通道" },
  { id: "focused_slot", label: "当前槽位" },
];

const LANDMARK_HEADS: readonly {
  kind: "sa" | "ca";
  sublayer: 0 | 1;
  head: number;
  label: string;
  role: string;
}[] = [
  { kind: "sa", sublayer: 0, head: 2, label: "S0.SA.H2", role: "RAW 数据前递旁路" },
  { kind: "sa", sublayer: 0, head: 7, label: "S0.SA.H7", role: "独立算术计算" },
  { kind: "sa", sublayer: 1, head: 6, label: "S1.SA.H6", role: "多跳 RAW 干扰头" },
  { kind: "ca", sublayer: 0, head: 6, label: "S0.CA.H6", role: "前端取数与译码" },
];

function isHeadAblated(
  ablations: HeadAblation[] | undefined,
  sublayer: 0 | 1,
  kind: "sa" | "ca",
  head: number,
): boolean {
  if (!ablations || ablations.length === 0) return false;
  return ablations.some(
    (a) => a.sublayer === sublayer && a.kind === kind && a.head === head,
  );
}

export interface InlineHeadDrawerProps {
  theme: ThemeMode;
  selectedHead: SelectedHead | null;
  attnThreshold: number;
  attnFilterMode: AttnFilterMode;
  headAblations: HeadAblation[];
  disabled?: boolean;
  onSelectHead: (head: SelectedHead | null) => void;
  onAttnThresholdChange: (value: number) => void;
  onAttnFilterModeChange: (mode: AttnFilterMode) => void;
  onToggleHeadAblation: (sublayer: 0 | 1, kind: "sa" | "ca", head: number) => void;
}

export function InlineHeadDrawer({
  theme,
  selectedHead,
  attnThreshold,
  attnFilterMode,
  headAblations,
  disabled = false,
  onSelectHead,
  onAttnThresholdChange,
  onAttnFilterModeChange,
  onToggleHeadAblation,
}: InlineHeadDrawerProps) {
  const activeHeadMeta = selectedHead ? getHeadMeta(selectedHead) : null;
  const activeHeadColor = activeHeadMeta ? getHeadColor(activeHeadMeta, theme) : null;
  const activeHeadAblated = activeHeadMeta
    ? isHeadAblated(headAblations, activeHeadMeta.sublayer, activeHeadMeta.kind, activeHeadMeta.head)
    : false;

  return (
    <div className="flex flex-1 min-h-0 flex-col gap-2.5 overflow-y-auto p-2.5">
      {/* 1. Quick Ablation Section */}
      <section className="fluent-card p-2.5">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div
            className="flex items-center gap-1.5 text-[12px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            <Zap className="h-3.5 w-3.5" strokeWidth={1.7} style={{ color: "var(--crimson-fg)" }} />
            一键消融实验
          </div>
          {headAblations.length > 0 && (
            <span
              className="rounded-full px-1.5 py-0.5 font-mono-num text-[10px] font-semibold"
              style={{
                backgroundColor: "var(--crimson-bg)",
                border: "1px solid var(--crimson-border)",
                color: "var(--crimson-fg)",
              }}
            >
              已关 {headAblations.length} 头
            </span>
          )}
        </div>

        <div className="space-y-1.5">
          {LANDMARK_HEADS.map((item) => {
            const meta = getHeadMeta(item);
            const hColor = getHeadColor(meta, theme);
            const ablated = isHeadAblated(headAblations, item.sublayer, item.kind, item.head);
            const isSelected = sameHeadRef(selectedHead, item);
            return (
              <div
                key={item.label}
                className="flex items-center justify-between gap-2 rounded-[6px] border px-2 py-1.5 transition-colors"
                style={{
                  backgroundColor: ablated
                    ? "var(--crimson-bg)"
                    : isSelected
                      ? "var(--accent-soft-bg)"
                      : "var(--well-bg)",
                  borderColor: ablated
                    ? "var(--crimson-border)"
                    : isSelected
                      ? "var(--accent-soft-border)"
                      : "var(--divider-subtle)",
                }}
              >
                <button
                  type="button"
                  onClick={() =>
                    onSelectHead({
                      kind: item.kind,
                      sublayer: item.sublayer,
                      head: item.head,
                    })
                  }
                  className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                  title={`点击聚焦 ${item.label} 的 2.5D 注意力连线`}
                >
                  <span
                    className="h-2 w-2 rounded-full shrink-0"
                    style={{ backgroundColor: ablated ? "var(--crimson-solid)" : hColor }}
                  />
                  <div className="min-w-0">
                    <div
                      className="font-mono-num text-[11px] font-semibold leading-tight"
                      style={{ color: ablated ? "var(--crimson-fg)" : "var(--text-primary)" }}
                    >
                      {item.label}
                    </div>
                    <div
                      className="truncate text-[10.5px] leading-tight"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {item.role}
                    </div>
                  </div>
                </button>
                <ToggleSwitch
                  checked={ablated}
                  disabled={disabled}
                  ariaLabel={`消融 ${item.label}`}
                  onChange={() =>
                    onToggleHeadAblation(item.sublayer, item.kind, item.head)
                  }
                />
              </div>
            );
          })}
        </div>
      </section>

      {/* 2. Compact 24-Head Selector Matrix */}
      <section className="fluent-card p-2.5">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div
            className="flex items-center gap-1.5 text-[12px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            <GitBranch className="h-3.5 w-3.5" strokeWidth={1.7} style={{ color: "var(--accent)" }} />
            24 注意力头矩阵
          </div>
          <button
            type="button"
            onClick={() => onSelectHead(null)}
            className="rounded-[5px] border px-2 py-0.5 text-[10.5px] font-medium cursor-pointer transition-colors"
            style={
              selectedHead === null
                ? {
                    backgroundColor: "var(--accent-soft-bg)",
                    borderColor: "var(--accent-soft-border)",
                    color: "var(--accent)",
                  }
                : {
                    backgroundColor: "var(--well-bg)",
                    borderColor: "var(--divider-subtle)",
                    color: "var(--text-secondary)",
                  }
            }
          >
            显示全部头
          </button>
        </div>

        <div className="flex flex-col gap-2">
          {HEAD_GROUPS.map((grp) => {
            const heads = HEAD_CATALOG.filter((h) => h.group === grp.group);
            return (
              <div key={grp.group}>
                <div className="mb-1 flex items-center justify-between text-[10.5px]">
                  <span className="font-semibold" style={{ color: "var(--text-secondary)" }}>
                    {grp.title}
                  </span>
                  <span className="font-mono-num" style={{ color: "var(--text-muted)" }}>
                    {grp.group}
                  </span>
                </div>
                <div className="grid grid-cols-4 gap-1">
                  {heads.map((meta) => {
                    const active = sameHeadRef(selectedHead, meta);
                    const ablated = isHeadAblated(
                      headAblations,
                      meta.sublayer,
                      meta.kind,
                      meta.head,
                    );
                    const hColor = getHeadColor(meta, theme);
                    return (
                      <button
                        key={meta.label}
                        type="button"
                        onClick={() =>
                          onSelectHead({
                            kind: meta.kind,
                            sublayer: meta.sublayer,
                            head: meta.head,
                          })
                        }
                        title={`${meta.label} — ${meta.shortTag}${ablated ? "（已消融）" : ""}\n${meta.summary}`}
                        className="relative flex flex-col items-start rounded-[5px] px-1.5 py-1 text-left cursor-pointer transition-all duration-150"
                        style={{
                          backgroundColor: ablated
                            ? "var(--crimson-bg)"
                            : active
                              ? "var(--accent-soft-bg)"
                              : "var(--well-bg)",
                          border: `1px solid ${
                            ablated
                              ? "var(--crimson-solid)"
                              : active
                                ? hColor
                                : "var(--divider-subtle)"
                          }`,
                          boxShadow: active ? `inset 2px 0 0 ${hColor}` : undefined,
                        }}
                      >
                        {ablated && (
                          <span
                            title="已消融"
                            className="absolute -top-1 -right-1 h-2.5 w-2.5 rounded-full border"
                            style={{
                              backgroundColor: "var(--crimson-solid)",
                              borderColor: "var(--card-bg)",
                            }}
                          />
                        )}
                        <div className="flex w-full items-center justify-between">
                          <span
                            className="font-mono-num text-[10.5px] font-semibold leading-tight"
                            style={{
                              color: ablated
                                ? "var(--crimson-fg)"
                                : active
                                  ? "var(--text-primary)"
                                  : "var(--text-secondary)",
                            }}
                          >
                            H{meta.head}
                          </span>
                          <span
                            className="h-1.5 w-1.5 rounded-full"
                            style={{ backgroundColor: hColor }}
                          />
                        </div>
                        <span
                          className="mt-0.5 w-full truncate text-[9.5px] leading-tight"
                          style={{
                            color: active ? "var(--text-primary)" : "var(--text-muted)",
                          }}
                        >
                          {meta.cellTag}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>

        {/* Selected head anatomical card + per-head ablation switch */}
        <div className="fluent-well mt-2.5 p-2.5">
          {activeHeadMeta && activeHeadColor ? (
            <>
              <div className="flex items-center justify-between gap-2">
                <span
                  className="flex items-center gap-1.5 font-mono-num text-[12px] font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: activeHeadColor }}
                  />
                  {activeHeadMeta.label}
                </span>
                <span
                  className="rounded-full px-2 py-0.5 text-[10px] font-medium"
                  style={{
                    backgroundColor: `${activeHeadColor}20`,
                    color: activeHeadColor,
                  }}
                >
                  {activeHeadMeta.shortTag}
                </span>
              </div>
              <p
                className="mt-1.5 text-[11px] leading-relaxed"
                style={{ color: "var(--text-secondary)" }}
              >
                {activeHeadMeta.summary}
              </p>
              <div
                className="mt-2 flex items-center justify-between gap-2 pt-2"
                style={{ borderTop: "1px solid var(--divider-subtle)" }}
              >
                <span className="text-[11px] font-medium" style={{ color: activeHeadAblated ? "var(--crimson-fg)" : "var(--text-primary)" }}>
                  消融此头
                </span>
                <ToggleSwitch
                  checked={activeHeadAblated}
                  disabled={disabled}
                  ariaLabel={`消融 ${activeHeadMeta.label}`}
                  onChange={() =>
                    onToggleHeadAblation(
                      activeHeadMeta.sublayer,
                      activeHeadMeta.kind,
                      activeHeadMeta.head,
                    )
                  }
                />
              </div>
              <div
                className="mt-1.5 flex items-center justify-between gap-2 text-[10px]"
                style={{ color: "var(--text-muted)" }}
              >
                <span className="font-mono-num shrink-0">
                  均值下降{" "}
                  <strong
                    style={{
                      color:
                        activeHeadMeta.meanDrop < 0
                          ? "var(--emerald-fg)"
                          : "var(--text-secondary)",
                    }}
                  >
                    {activeHeadMeta.meanDrop >= 0 ? "+" : ""}
                    {(activeHeadMeta.meanDrop * 100).toFixed(1)}%
                  </strong>
                </span>
                <span className="truncate text-right">{activeHeadMeta.tasks}</span>
              </div>
            </>
          ) : (
            <div className="text-[11px]" style={{ color: "var(--text-secondary)" }}>
              当前显示 <strong style={{ color: "var(--text-primary)" }}>全部 24 个头</strong> 中超过阈值的最强前 40 条连线。点击矩阵中任意头可查看其解剖说明并单独消融。
            </div>
          )}
        </div>
      </section>

      {/* 3. Threshold Slider & Scope Filter */}
      <section className="fluent-card p-2.5">
        <div className="mb-2 flex items-center justify-between">
          <div
            className="flex items-center gap-1.5 text-[11.5px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            <SlidersHorizontal
              className="h-3.5 w-3.5"
              strokeWidth={1.7}
              style={{ color: "var(--accent)" }}
            />
            权重阈值
          </div>
          <span className="font-mono-num text-[11.5px] font-semibold" style={{ color: "var(--accent)" }}>
            ≥ {attnThreshold.toFixed(2)}
          </span>
        </div>
        <input
          type="range"
          min={0.05}
          max={0.8}
          step={0.01}
          value={attnThreshold}
          onChange={(e) => onAttnThresholdChange(parseFloat(e.target.value))}
          className="fluent-slider w-full"
          aria-label="注意力权重阈值"
        />
        <div className="mt-2.5 flex items-center justify-between gap-2">
          <div
            className="flex items-center gap-1 text-[11px]"
            style={{ color: "var(--text-secondary)" }}
          >
            <Filter className="h-3 w-3" strokeWidth={1.7} />
            连线范围
          </div>
          <div className="fluent-well flex items-center gap-0.5 p-0.5">
            {FILTER_OPTIONS.map((opt) => {
              const active = attnFilterMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onAttnFilterModeChange(opt.id)}
                  className="rounded-[4px] px-2 py-0.5 text-[10.5px] font-medium cursor-pointer transition-colors"
                  style={
                    active
                      ? {
                          backgroundColor: "var(--card-bg-elevated)",
                          color: "var(--text-primary)",
                          boxShadow: "var(--shadow-card)",
                        }
                      : { color: "var(--text-muted)" }
                  }
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
