export type ColorMode =
  | 'activation'
  | 'attention'
  | 'confidence'
  | 'convergence'
  | 'attribution'
  | 'difference';

export type ThemeMode = 'dark' | 'light';

export interface RGB {
  r: number;
  g: number;
  b: number;
}

export interface ColorStop {
  t: number;
  r: number;
  g: number;
  b: number;
}

/** 分段线性 sRGB 渐变采样（直接写入 `out`，零 GC）。 */
function sampleRamp(stops: readonly ColorStop[], tRaw: number, out: RGB): RGB {
  const t = tRaw <= 0 ? 0 : tRaw >= 1 ? 1 : tRaw;
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (t <= b.t) {
      const f = (t - a.t) / (b.t - a.t || 1);
      out.r = a.r + (b.r - a.r) * f;
      out.g = a.g + (b.g - a.g) * f;
      out.b = a.b + (b.b - a.b) * f;
      return out;
    }
  }
  const last = stops[stops.length - 1];
  out.r = last.r;
  out.g = last.g;
  out.b = last.b;
  return out;
}

function hexStop(t: number, hex: number): ColorStop {
  return {
    t,
    r: ((hex >> 16) & 0xff) / 255,
    g: ((hex >> 8) & 0xff) / 255,
    b: (hex & 0xff) / 255,
  };
}

// ================= 深色中性石墨（Dark Graphite Mica）色阶 =================

const ACTIVATION_DARK: readonly ColorStop[] = [
  hexStop(0.0, 0x2c3444),
  hexStop(0.3, 0x1e5684),
  hexStop(0.62, 0x0284c7),
  hexStop(0.86, 0x60cdff),
  hexStop(1.0, 0xe8f4ff),
];

const ATTENTION_SA_DARK: readonly ColorStop[] = [
  hexStop(0.0, 0x2c3444),
  hexStop(0.24, 0x5c2235),
  hexStop(0.55, 0xc81e3a),
  hexStop(0.82, 0xf43f5e),
  hexStop(1.0, 0xffe4e6),
];

const ATTENTION_CA_DARK: readonly ColorStop[] = [
  hexStop(0.0, 0x2c3444),
  hexStop(0.24, 0x1e4469),
  hexStop(0.55, 0x0284c7),
  hexStop(0.82, 0x60cdff),
  hexStop(1.0, 0xe6f4ff),
];

const CONFIDENCE_DARK: readonly ColorStop[] = [
  hexStop(0.0, 0xc42b1c),   // 深负裕度
  hexStop(0.32, 0xf43f5e),  // 负裕度
  hexStop(0.5, 0xf59e0b),   // 决策边界（≈0）
  hexStop(0.68, 0x10b981),  // 正裕度
  hexStop(1.0, 0x60cdff),   // 高置信
];

const CONVERGENCE_DARK: readonly ColorStop[] = [
  hexStop(0.0, 0x10b981),   // 早期稳定
  hexStop(0.28, 0x60cdff),
  hexStop(0.56, 0xf59e0b),  // 中期波动
  hexStop(0.82, 0xf97316),
  hexStop(1.0, 0xe11d48),   // 晚期 / 未收敛
];

const ATTRIBUTION_DARK: readonly ColorStop[] = [
  hexStop(0.0, 0xf43f5e),   // 抑制 / 负归因
  hexStop(0.25, 0x9f1239),
  hexStop(0.5, 0x3b4456),   // 中性 0
  hexStop(0.75, 0x0284c7),
  hexStop(1.0, 0x60cdff),   // 写入 / 正归因
];

const DIFFERENCE_DARK: readonly ColorStop[] = [
  hexStop(0.0, 0x2c3444),
  hexStop(0.2, 0x6e1e36),
  hexStop(0.52, 0xe11d48),
  hexStop(0.82, 0xfb7185),
  hexStop(1.0, 0xfff1f2),
];

// ================= 浅色冷调云白（Light Cloud-White Mica）色阶 =================

const ACTIVATION_LIGHT: readonly ColorStop[] = [
  hexStop(0.0, 0xcbd5e1),   // 浅银灰（在瓷白基底上清晰可见）
  hexStop(0.28, 0x93c5fd),
  hexStop(0.6, 0x0284c7),
  hexStop(0.85, 0x0067c0),
  hexStop(1.0, 0x0c3464),
];

const ATTENTION_SA_LIGHT: readonly ColorStop[] = [
  hexStop(0.0, 0xcbd5e1),
  hexStop(0.24, 0xfda4af),
  hexStop(0.56, 0xe11d48),
  hexStop(0.82, 0xc42b1c),
  hexStop(1.0, 0x7f1d1d),
];

const ATTENTION_CA_LIGHT: readonly ColorStop[] = [
  hexStop(0.0, 0xcbd5e1),
  hexStop(0.24, 0x7dd3fc),
  hexStop(0.56, 0x0284c7),
  hexStop(0.82, 0x0067c0),
  hexStop(1.0, 0x0c3464),
];

const CONFIDENCE_LIGHT: readonly ColorStop[] = [
  hexStop(0.0, 0x991b1b),
  hexStop(0.32, 0xc42b1c),
  hexStop(0.5, 0xd97706),   // 决策边界
  hexStop(0.68, 0x0f7b0f),  // 翠绿
  hexStop(1.0, 0x0067c0),   // Fluent 钴蓝
];

const CONVERGENCE_LIGHT: readonly ColorStop[] = [
  hexStop(0.0, 0x0f7b0f),
  hexStop(0.3, 0x0067c0),
  hexStop(0.58, 0xd97706),
  hexStop(0.82, 0xc2410c),
  hexStop(1.0, 0xc42b1c),
];

const ATTRIBUTION_LIGHT: readonly ColorStop[] = [
  hexStop(0.0, 0xc42b1c),   // 负归因
  hexStop(0.26, 0xf87171),
  hexStop(0.5, 0xcbd5e1),   // 中性 0
  hexStop(0.74, 0x38bdf8),
  hexStop(1.0, 0x0067c0),   // 正归因
];

const DIFFERENCE_LIGHT: readonly ColorStop[] = [
  hexStop(0.0, 0xcbd5e1),
  hexStop(0.22, 0xfda4af),
  hexStop(0.55, 0xe11d48),
  hexStop(0.82, 0xc42b1c),
  hexStop(1.0, 0x7f1d1d),
];

export function sampleActivationColor(norm01: number, out: RGB, theme: ThemeMode = 'dark'): RGB {
  return sampleRamp(theme === 'light' ? ACTIVATION_LIGHT : ACTIVATION_DARK, norm01, out);
}

export function sampleAttentionColor(
  mass01: number,
  kind: 'sa' | 'ca',
  out: RGB,
  theme: ThemeMode = 'dark',
): RGB {
  const ramp =
    theme === 'light'
      ? kind === 'ca'
        ? ATTENTION_CA_LIGHT
        : ATTENTION_SA_LIGHT
      : kind === 'ca'
        ? ATTENTION_CA_DARK
        : ATTENTION_SA_DARK;
  return sampleRamp(ramp, mass01, out);
}

export function sampleConfidenceColor(margin: number, out: RGB, theme: ThemeMode = 'dark'): RGB {
  // 通过 tanh 平滑压缩 logit 裕度，保证边界区间 [-3, +3] 具有足够区分度
  const t = 0.5 + 0.5 * Math.tanh(margin / 6.0);
  return sampleRamp(theme === 'light' ? CONFIDENCE_LIGHT : CONFIDENCE_DARK, t, out);
}

export function sampleConvergenceColor(
  finalStep: number,
  maxHalfStep: number,
  out: RGB,
  theme: ThemeMode = 'dark',
): RGB {
  if (!Number.isFinite(finalStep) || finalStep < 0) {
    // 未收敛 / 尚未稳定
    const hex = theme === 'light' ? 0xc42b1c : 0xe11d48;
    out.r = ((hex >> 16) & 0xff) / 255;
    out.g = ((hex >> 8) & 0xff) / 255;
    out.b = (hex & 0xff) / 255;
    return out;
  }
  const denom = Math.max(1, maxHalfStep);
  const t = Math.max(0, Math.min(1, finalStep / denom));
  return sampleRamp(theme === 'light' ? CONVERGENCE_LIGHT : CONVERGENCE_DARK, t, out);
}

export function sampleAttributionColor(attrNorm: number, out: RGB, theme: ThemeMode = 'dark'): RGB {
  const t = 0.5 + 0.5 * Math.max(-1, Math.min(1, attrNorm));
  return sampleRamp(theme === 'light' ? ATTRIBUTION_LIGHT : ATTRIBUTION_DARK, t, out);
}

export function sampleDifferenceColor(diff01: number, out: RGB, theme: ThemeMode = 'dark'): RGB {
  return sampleRamp(theme === 'light' ? DIFFERENCE_LIGHT : DIFFERENCE_DARK, diff01, out);
}

export interface ColorModeMeta {
  id: ColorMode;
  label: string;
  shortDesc: string;
  gradientCss: string;
  minLabel: string;
  maxLabel: string;
}

export const COLOR_MODES: readonly ColorModeMeta[] = [
  {
    id: 'activation',
    label: '激活强度',
    shortDesc: '残差向量 L2 范数 ||h[t, s]||₂',
    gradientCss: 'linear-gradient(90deg, #2C3444 0%, #1E5684 30%, #0284C7 62%, #60CDFF 86%, #E8F4FF 100%)',
    minLabel: '低',
    maxLabel: '峰值',
  },
  {
    id: 'attention',
    label: '注意力',
    shortDesc: '选定头的目标聚合权重',
    gradientCss: 'linear-gradient(90deg, #2C3444 0%, #5C2235 24%, #C81E3A 55%, #F43F5E 82%, #FFE4E6 100%)',
    minLabel: '0.00',
    maxLabel: '1.00',
  },
  {
    id: 'confidence',
    label: '置信度',
    shortDesc: '输出比特有符号裕度（红负 / 琥珀边界 / 绿蓝正）',
    gradientCss: 'linear-gradient(90deg, #C42B1C 0%, #F43F5E 32%, #F59E0B 50%, #10B981 68%, #60CDFF 100%)',
    minLabel: '负裕度',
    maxLabel: '正裕度',
  },
  {
    id: 'convergence',
    label: '收敛时刻',
    shortDesc: '各槽位稳定收敛的半步',
    gradientCss: 'linear-gradient(90deg, #10B981 0%, #60CDFF 28%, #F59E0B 56%, #F97316 82%, #E11D48 100%)',
    minLabel: '早期',
    maxLabel: '晚期',
  },
  {
    id: 'attribution',
    label: '归因贡献',
    shortDesc: '对最终输出的因果归因强度',
    gradientCss: 'linear-gradient(90deg, #F43F5E 0%, #9F1239 25%, #3B4456 50%, #0284C7 75%, #60CDFF 100%)',
    minLabel: '抑制',
    maxLabel: '写入',
  },
  {
    id: 'difference',
    label: '差异对比',
    shortDesc: '原始 A 与干预 B 的激活差值 ||Δh||₂',
    gradientCss: 'linear-gradient(90deg, #2C3444 0%, #6E1E36 20%, #E11D48 52%, #FB7185 82%, #FFF1F2 100%)',
    minLabel: '0.00',
    maxLabel: '强偏移',
  },
];

const COLOR_MODES_LIGHT: readonly ColorModeMeta[] = [
  {
    id: 'activation',
    label: '激活强度',
    shortDesc: '残差向量 L2 范数 ||h[t, s]||₂',
    gradientCss: 'linear-gradient(90deg, #CBD5E1 0%, #93C5FD 28%, #0284C7 60%, #0067C0 85%, #0C3464 100%)',
    minLabel: '低',
    maxLabel: '峰值',
  },
  {
    id: 'attention',
    label: '注意力',
    shortDesc: '选定头的目标聚合权重',
    gradientCss: 'linear-gradient(90deg, #CBD5E1 0%, #FDA4AF 24%, #E11D48 56%, #C42B1C 82%, #7F1D1D 100%)',
    minLabel: '0.00',
    maxLabel: '1.00',
  },
  {
    id: 'confidence',
    label: '置信度',
    shortDesc: '输出比特有符号裕度（红负 / 琥珀边界 / 绿蓝正）',
    gradientCss: 'linear-gradient(90deg, #991B1B 0%, #C42B1C 32%, #D97706 50%, #0F7B0F 68%, #0067C0 100%)',
    minLabel: '负裕度',
    maxLabel: '正裕度',
  },
  {
    id: 'convergence',
    label: '收敛时刻',
    shortDesc: '各槽位稳定收敛的半步',
    gradientCss: 'linear-gradient(90deg, #0F7B0F 0%, #0067C0 30%, #D97706 58%, #C2410C 82%, #C42B1C 100%)',
    minLabel: '早期',
    maxLabel: '晚期',
  },
  {
    id: 'attribution',
    label: '归因贡献',
    shortDesc: '对最终输出的因果归因强度',
    gradientCss: 'linear-gradient(90deg, #C42B1C 0%, #F87171 26%, #CBD5E1 50%, #38BDF8 74%, #0067C0 100%)',
    minLabel: '抑制',
    maxLabel: '写入',
  },
  {
    id: 'difference',
    label: '差异对比',
    shortDesc: '原始 A 与干预 B 的激活差值 ||Δh||₂',
    gradientCss: 'linear-gradient(90deg, #CBD5E1 0%, #FDA4AF 22%, #E11D48 55%, #C42B1C 82%, #7F1D1D 100%)',
    minLabel: '0.00',
    maxLabel: '强偏移',
  },
];

export function getColorModes(theme: ThemeMode, attentionKind: 'sa' | 'ca' = 'sa'): readonly ColorModeMeta[] {
  const base = theme === 'light' ? COLOR_MODES_LIGHT : COLOR_MODES;
  if (attentionKind === 'sa') return base;
  const caGrad =
    theme === 'light'
      ? 'linear-gradient(90deg, #CBD5E1 0%, #7DD3FC 24%, #0284C7 56%, #0067C0 82%, #0C3464 100%)'
      : 'linear-gradient(90deg, #2C3444 0%, #1E4469 24%, #0284C7 55%, #60CDFF 82%, #E6F4FF 100%)';
  return base.map((m) => (m.id === 'attention' ? { ...m, gradientCss: caGrad } : m));
}

// ---- RISC-V 指令位字段配色（用于 128 个指令记忆槽位） ----
export type RiscvField = 'opcode' | 'rd' | 'funct3' | 'rs1' | 'rs2' | 'funct7';

export interface RiscvFieldInfo {
  field: RiscvField;
  label: string;
  zhLabel: string;
  hex: string;
}

export function getRiscvField(bit: number, theme: ThemeMode = 'dark'): RiscvFieldInfo {
  const light = theme === 'light';
  if (bit <= 6) return { field: 'opcode', label: 'opcode', zhLabel: '操作码', hex: light ? '#B45309' : '#D97706' };
  if (bit <= 11) return { field: 'rd', label: 'rd', zhLabel: '目标寄存器 rd', hex: light ? '#0F7B0F' : '#10B981' };
  if (bit <= 14) return { field: 'funct3', label: 'funct3', zhLabel: '功能码 funct3', hex: light ? '#D97706' : '#F59E0B' };
  if (bit <= 19) return { field: 'rs1', label: 'rs1', zhLabel: '源寄存器 rs1', hex: light ? '#0067C0' : '#60CDFF' };
  if (bit <= 24) return { field: 'rs2', label: 'rs2', zhLabel: '源寄存器 rs2', hex: light ? '#6D28D9' : '#A78BFA' };
  return { field: 'funct7', label: 'funct7/imm', zhLabel: '功能码 / 立即数', hex: light ? '#64748B' : '#94A3B8' };
}

// ---- 工作槽索引映射（core_w4.py：共 172 槽） ----
export type SlotKind = 'bit' | 'ctrl' | 'pc' | 'global';

export interface SlotInfo {
  index: number;
  kind: SlotKind;
  name: string;
  shortName: string;
  zhTitle: string;
  lane: number | null;
  bit: number | null;
  role: string;
}

export const TOTAL_WORK_SLOTS = 172;
export const TOTAL_INST_SLOTS = 128;

export function getSlotInfo(index: number): SlotInfo {
  if (index >= 0 && index < 128) {
    const lane = Math.floor(index / 32);
    const bit = index % 32;
    return {
      index,
      kind: 'bit',
      name: `B[${lane},${bit}]`,
      shortName: `L${lane}.b${bit}`,
      zhTitle: `Lane ${lane} · Bit ${bit} (B[${lane},${bit}])`,
      lane,
      bit,
      role: `通道 ${lane} 第 ${bit} 位切片（alu_out / mem_wdata）`,
    };
  }
  if (index >= 128 && index < 136) {
    const rel = index - 128;
    const lane = Math.floor(rel / 2);
    const ctrl = rel % 2;
    return {
      index,
      kind: 'ctrl',
      name: `C[${lane},${ctrl}]`,
      shortName: `L${lane}.C${ctrl}`,
      zhTitle: `Lane ${lane} · 控制槽 C${ctrl} (C[${lane},${ctrl}])`,
      lane,
      bit: null,
      role:
        ctrl === 0
          ? `通道 ${lane} 硬件控制总线（commit、rd_we、mem_op）`
          : `通道 ${lane} 记分板辅助槽（fwd_rs1、fwd_rs2）`,
    };
  }
  if (index >= 136 && index < 168) {
    const bit = index - 136;
    return {
      index,
      kind: 'pc',
      name: `P[${bit}]`,
      shortName: `PC.b${bit}`,
      zhTitle: `Next PC · Bit ${bit} (P[${bit}])`,
      lane: null,
      bit,
      role: `全局下一条 PC 第 ${bit} 位切片`,
    };
  }
  const g = Math.max(0, Math.min(3, index - 168));
  return {
    index,
    kind: 'global',
    name: `G[${g}]`,
    shortName: `G${g}`,
    zhTitle: `全局槽 G[${g}]`,
    lane: null,
    bit: null,
    role: g === 0 ? '全局控制 / 停机输出' : `全局暂存槽 ${g}`,
  };
}

export function formatHalfStepLabel(halfStep: number): string {
  if (halfStep <= 0) return '第 0 轮 · 初始化';
  const loop = Math.ceil(halfStep / 2);
  const sub = halfStep % 2 === 1 ? 'S0' : 'S1';
  return `第 ${loop} 轮 · ${sub}`;
}

export function formatHalfStepShort(halfStep: number): string {
  if (halfStep <= 0) return 'w0';
  const loop = Math.ceil(halfStep / 2);
  const sub = halfStep % 2 === 1 ? 'S0' : 'S1';
  return `L${String(loop).padStart(2, '0')}·${sub}`;
}
