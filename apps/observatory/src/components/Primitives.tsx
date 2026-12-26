import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";
import { ChevronDown, Loader2 } from "lucide-react";
import type { ParityStatus, PresetInfo } from "../types/protocol";

export type BadgeTone = "neutral" | "accent" | "cyan" | "emerald" | "amber" | "crimson";

export interface PresetZhMeta {
  title: string;
  description: string;
}

export const PRESET_ZH_MAP: Record<string, PresetZhMeta> = {
  quicksort: {
    title: "快速排序",
    description: "原地划分与递归排序循环，适合观察均衡的 RAW 数据前递与分支跳转冲刷",
  },
  p18118_bomb: {
    title: "NOIP Bomb 竞赛题",
    description: "深层分支判断与算术依赖链基准测试，适合观察多跳数据依赖",
  },
  p1219_nqueens: {
    title: "八皇后",
    description: "基于位掩码与回溯搜索的经典算法，富含密集位操作与 RAW 依赖链",
  },
  p7075_julian: {
    title: "儒略日",
    description: "整数历法换算与除法计算基准，涵盖高频分支与算术运算",
  },
  isa_torture: {
    title: "指令集压力测试",
    description: "完整覆盖 RV32I ALU、移位、访存与分支指令的正确性压力测试",
  },
  navios: {
    title: "NAVI OS 微型操作系统",
    description: "RV32IM 内核 + NAVI 文件系统 + 交互式 Shell（挂载于临时磁盘副本，不修改原镜像）",
  },
};

export const FALLBACK_PRESETS: PresetInfo[] = [
  { id: "quicksort", name: "quicksort", elf_path: "examples/build/quicksort.elf" },
  { id: "p18118_bomb", name: "p18118_bomb", elf_path: "examples/oi/build/rv32i/p18118_bomb.elf" },
  { id: "p1219_nqueens", name: "p1219_nqueens", elf_path: "examples/oi/build/rv32i/p1219_nqueens.elf" },
  { id: "p7075_julian", name: "p7075_julian", elf_path: "examples/oi/build/rv32i/p7075_julian.elf" },
  { id: "isa_torture", name: "isa_torture", elf_path: "examples/build/isa_torture.elf" },
  {
    id: "navios",
    name: "NAVI OS + Disk",
    elf_path: "navios/build/navi_kernel.elf",
    disk_path: "navios/build/navios_disk.img",
  },
];

export function getPresetTitleZh(id: string | null | undefined, fallback?: string): string {
  if (!id) return fallback ?? "未加载程序";
  return PRESET_ZH_MAP[id]?.title ?? fallback ?? id;
}

function badgeStyle(tone: BadgeTone): CSSProperties {
  switch (tone) {
    case "emerald":
      return {
        backgroundColor: "var(--emerald-bg)",
        color: "var(--emerald-fg)",
        borderColor: "var(--emerald-border)",
      };
    case "amber":
      return {
        backgroundColor: "var(--amber-bg)",
        color: "var(--amber-text)",
        borderColor: "var(--amber-border)",
      };
    case "crimson":
      return {
        backgroundColor: "var(--crimson-bg)",
        color: "var(--crimson-fg)",
        borderColor: "var(--crimson-border)",
      };
    case "accent":
    case "cyan":
      return {
        backgroundColor: "var(--accent-soft-bg)",
        color: "var(--accent)",
        borderColor: "var(--accent-soft-border)",
      };
    default:
      return {
        backgroundColor: "var(--well-bg)",
        color: "var(--text-secondary)",
        borderColor: "var(--divider)",
      };
  }
}

export function StatusBadge({
  tone = "neutral",
  children,
  dot = false,
  spinning = false,
  className = "",
  onClick,
  title,
}: {
  tone?: BadgeTone;
  children: ReactNode;
  dot?: boolean;
  spinning?: boolean;
  className?: string;
  onClick?: () => void;
  title?: string;
}) {
  const dotColor =
    tone === "emerald"
      ? "var(--emerald-fg)"
      : tone === "amber"
        ? "var(--amber-fg)"
        : tone === "crimson"
          ? "var(--crimson-solid)"
          : tone === "accent" || tone === "cyan"
            ? "var(--accent)"
            : "var(--text-muted)";

  const base =
    "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[12px] font-medium leading-[1.35] whitespace-nowrap transition-colors";
  const style = badgeStyle(tone);

  const inner = (
    <>
      {spinning ? (
        <Loader2 strokeWidth={2} className="h-3 w-3 shrink-0 animate-spin" />
      ) : (
        dot && (
          <span
            className="h-1.5 w-1.5 rounded-full shrink-0"
            style={{ backgroundColor: dotColor }}
          />
        )
      )}
      {children}
    </>
  );

  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        title={title}
        style={style}
        className={`${base} cursor-pointer hover:brightness-110 ${className}`}
      >
        {inner}
      </button>
    );
  }
  return (
    <span title={title} style={style} className={`${base} ${className}`}>
      {inner}
    </span>
  );
}

/** Backwards-compatible alias styled with Fluent 2 StatusBadge tokens */
export const SignalBadge = StatusBadge;

export function FluentButton({
  children,
  onClick,
  disabled = false,
  variant = "default",
  size = "md",
  title,
  type = "button",
  className = "",
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  variant?: "default" | "accent" | "crimson" | "cyan" | "ghost";
  size?: "sm" | "md";
  title?: string;
  type?: "button" | "submit" | "reset";
  className?: string;
}) {
  const normalized = variant === "cyan" ? "accent" : variant;

  const style: CSSProperties =
    normalized === "accent"
      ? {
          backgroundColor: "var(--accent-fill)",
          color: "var(--accent-on-fill)",
          borderColor: "transparent",
        }
      : normalized === "crimson"
        ? {
            backgroundColor: "var(--crimson-bg)",
            color: "var(--crimson-fg)",
            borderColor: "var(--crimson-border)",
          }
        : normalized === "ghost"
          ? {
              backgroundColor: "transparent",
              color: "var(--text-secondary)",
              borderColor: "transparent",
            }
          : {
              backgroundColor: "var(--control-bg)",
              color: "var(--text-primary)",
              borderColor: "var(--control-border)",
              borderTopColor: "var(--control-border-top)",
              borderBottomColor: "var(--control-border-bottom)",
            };

  const hoverCls =
    normalized === "accent"
      ? "hover:brightness-110 active:brightness-95"
      : normalized === "ghost"
        ? "hover:bg-[var(--nav-hover)] hover:text-[var(--text-primary)]"
        : normalized === "crimson"
          ? "hover:brightness-110 active:brightness-95"
          : "hover:bg-[var(--control-bg-hover)] active:bg-[var(--control-bg-active)]";

  const sizeCls =
    size === "sm"
      ? "px-2.5 py-1 text-[12px] rounded-[6px] gap-1.5"
      : "px-3 py-1.5 text-[13px] rounded-[6px] gap-1.5";

  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      title={title}
      style={style}
      className={`inline-flex items-center justify-center border font-medium leading-tight whitespace-nowrap cursor-pointer transition-all duration-150 disabled:opacity-45 disabled:cursor-not-allowed active:scale-[0.985] ${sizeCls} ${hoverCls} ${className}`}
    >
      {children}
    </button>
  );
}

/** Backwards-compatible alias styled with FluentButton tokens */
export const ActionButton = FluentButton;

export function PanelHeader({
  title,
  subtitle,
  code,
  icon,
  right,
}: {
  title: string;
  subtitle?: string;
  code?: string;
  icon?: ReactNode;
  right?: ReactNode;
}) {
  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 shrink-0"
      style={{ borderBottom: "1px solid var(--divider-subtle)" }}
    >
      <div className="flex items-center gap-2 min-w-0">
        {icon && (
          <span className="shrink-0" style={{ color: "var(--accent)" }}>
            {icon}
          </span>
        )}
        <div className="min-w-0">
          <div className="flex items-center gap-2 min-w-0">
            <h3
              className="text-[14px] font-semibold truncate"
              style={{ color: "var(--text-primary)" }}
            >
              {title}
            </h3>
            {code && (
              <span
                className="font-mono-num text-[11px] px-1.5 py-0.5 rounded-[4px] shrink-0"
                style={{
                  backgroundColor: "var(--well-bg)",
                  color: "var(--text-muted)",
                }}
              >
                {code}
              </span>
            )}
          </div>
          {subtitle && (
            <p className="text-[12px] truncate" style={{ color: "var(--text-muted)" }}>
              {subtitle}
            </p>
          )}
        </div>
      </div>
      {right && <div className="flex items-center gap-1.5 shrink-0">{right}</div>}
    </div>
  );
}

export function ReticleCornerLabel({ children }: { children: ReactNode }) {
  return (
    <span className="text-[12px]" style={{ color: "var(--text-muted)" }}>
      {children}
    </span>
  );
}

/** WinUI 3 Segmented Control with single measured sliding highlight pill */
export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  size = "sm",
  disabled = false,
  ariaLabel,
  className = "",
}: {
  options: { id: T; label: ReactNode; title?: string; disabled?: boolean }[];
  value: T;
  onChange: (next: T) => void;
  size?: "sm" | "md";
  disabled?: boolean;
  ariaLabel?: string;
  className?: string;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const btnRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [pill, setPill] = useState<{ left: number; width: number; ready: boolean }>({
    left: 0,
    width: 0,
    ready: false,
  });

  const activeIdx = options.findIndex((o) => o.id === value);

  const measure = () => {
    const el = activeIdx >= 0 ? btnRefs.current[activeIdx] : null;
    if (!el) {
      setPill((p) => ({ ...p, ready: false }));
      return;
    }
    setPill({ left: el.offsetLeft, width: el.offsetWidth, ready: true });
  };

  useLayoutEffect(() => {
    measure();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeIdx, options.length]);

  useEffect(() => {
    const node = containerRef.current;
    if (!node) return;
    const ro = new ResizeObserver(() => measure());
    ro.observe(node);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeIdx, options.length]);

  const padCls = size === "md" ? "px-3 py-1.5 text-[13px]" : "px-2.5 py-1 text-[12px]";

  return (
    <div
      ref={containerRef}
      role="tablist"
      aria-label={ariaLabel}
      className={`relative inline-flex items-center p-[3px] rounded-[7px] border ${className}`}
      style={{
        backgroundColor: "var(--well-bg)",
        borderColor: "var(--divider-subtle)",
      }}
    >
      {pill.ready && (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-[3px] bottom-[3px] rounded-[5px] border"
          style={{
            left: 0,
            width: `${pill.width}px`,
            transform: `translateX(${pill.left}px)`,
            backgroundColor: "var(--card-bg-elevated)",
            borderColor: "var(--control-border)",
            borderTopColor: "var(--control-border-top)",
            borderBottomColor: "var(--control-border-bottom)",
            boxShadow: "var(--shadow-card)",
            transition:
              "transform 220ms var(--ease-spring), width 220ms var(--ease-spring)",
          }}
        />
      )}
      {options.map((opt, idx) => {
        const active = opt.id === value;
        const isDisabled = disabled || opt.disabled;
        return (
          <button
            key={opt.id}
            ref={(el) => {
              btnRefs.current[idx] = el;
            }}
            type="button"
            role="tab"
            aria-selected={active}
            title={opt.title}
            disabled={isDisabled}
            onClick={() => onChange(opt.id)}
            className={`relative z-10 inline-flex items-center justify-center gap-1.5 rounded-[5px] font-medium whitespace-nowrap cursor-pointer transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${padCls}`}
            style={{
              color: active ? "var(--text-primary)" : "var(--text-secondary)",
            }}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

/** WinUI 3 Fluent ToggleSwitch */
export function ToggleSwitch({
  checked,
  onChange,
  disabled = false,
  ariaLabel,
}: {
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
  ariaLabel?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel}
      data-checked={checked ? "true" : "false"}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className="fluent-switch disabled:opacity-45 disabled:cursor-not-allowed"
    >
      <span className="fluent-switch-thumb" />
    </button>
  );
}

/** WinUI 3 Collapsible SettingsExpander using CSS Grid 0fr -> 1fr */
export function SettingsExpander({
  open,
  onToggle,
  header,
  children,
  className = "",
  borderColor,
}: {
  open: boolean;
  onToggle: () => void;
  header: ReactNode;
  children: ReactNode;
  className?: string;
  borderColor?: string;
}) {
  return (
    <div
      className={`fluent-card overflow-hidden ${className}`}
      style={borderColor ? { borderColor } : undefined}
    >
      <div
        role="button"
        tabIndex={0}
        onClick={onToggle}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onToggle();
          }
        }}
        className="flex items-center justify-between gap-3 px-4 py-2.5 cursor-pointer transition-colors hover:bg-[var(--card-bg-hover)]"
      >
        <div className="flex-1 min-w-0">{header}</div>
        <ChevronDown
          strokeWidth={1.7}
          className="h-4 w-4 shrink-0 transition-transform duration-200"
          style={{
            color: "var(--text-muted)",
            transform: open ? "rotate(180deg)" : "rotate(0deg)",
          }}
        />
      </div>
      <div className="fluent-expander-grid" data-open={open ? "true" : "false"}>
        <div className="fluent-expander-inner">
          <div
            className="px-4 py-3"
            style={{
              borderTop: "1px solid var(--divider-subtle)",
              backgroundColor: "var(--well-bg-subtle)",
            }}
          >
            {children}
          </div>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Chinese Formatting Helpers
// ---------------------------------------------------------------------------

export function formatNum(n: number | undefined | null, digits = 0): string {
  if (n == null || !Number.isFinite(n)) return "—";
  if (digits === 0) return Math.round(n).toLocaleString("zh-CN");
  return n.toFixed(digits);
}

export function formatParityZh(status: ParityStatus | null): {
  label: string;
  tone: BadgeTone;
} {
  if (status === "PARITY_EXACT") return { label: "三方一致", tone: "emerald" };
  if (status === "PRECISION_DRIFT") return { label: "精度差异", tone: "amber" };
  if (status === "SHADOW_MISMATCH") return { label: "Shadow 失配", tone: "crimson" };
  return { label: "未探测", tone: "neutral" };
}

export function formatHalfStepZh(h: number): string {
  if (h <= 0) return "输入 w0（初始嵌入）";
  const loop = Math.floor((h - 1) / 2) + 1;
  const sub = (h - 1) % 2;
  return sub === 0
    ? `第 ${loop} 轮 · S0 (取数 + 自注意力 + FFN)`
    : `第 ${loop} 轮 · S1 (自注意力 + FFN)`;
}

export function formatHalfStepShortZh(h: number): string {
  if (h <= 0) return "输入 w0";
  const loop = Math.floor((h - 1) / 2) + 1;
  const sub = (h - 1) % 2;
  return `L${loop}·S${sub}`;
}

export function formatSlotZh(slot: number): string {
  if (slot >= 0 && slot < 128) {
    const lane = Math.floor(slot / 32);
    const bit = slot % 32;
    return `通道 ${lane} · 位 ${bit} (B[${lane},${bit}])`;
  }
  if (slot >= 128 && slot < 136) {
    const lane = Math.floor((slot - 128) / 2);
    const idx = (slot - 128) % 2;
    return `控制槽 C[${lane},${idx}]`;
  }
  if (slot >= 136 && slot < 168) {
    return `PC 槽位 P[${slot - 136}]`;
  }
  if (slot >= 168 && slot < 172) {
    return `全局槽 G[${slot - 168}]`;
  }
  return `槽位 S[${slot}]`;
}
