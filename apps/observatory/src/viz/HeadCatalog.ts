export type HeadKind = 'sa' | 'ca';
export type ThemeMode = 'dark' | 'light';

export interface HeadRef {
  kind: HeadKind;
  sublayer: 0 | 1;
  head: number;
}

export type HeadCategory =
  | 'bypass'
  | 'crossbar'
  | 'alu'
  | 'fetch'
  | 'branch'
  | 'interference'
  | 'general'
  | 'redundant';

export interface HeadMeta {
  /** 精确代号，例如 "S0.SA.H2" */
  label: string;
  kind: HeadKind;
  sublayer: 0 | 1;
  head: number;
  /** 所属架构分组 */
  group: 'S0.CA' | 'S0.SA' | 'S1.SA';
  /** 矩阵单元格内的简短中文标签 */
  cellTag: string;
  /** 完整的中文微架构角色标签 */
  shortTag: string;
  /** 用于着色连线与矩阵标记的类别 */
  category: HeadCategory;
  /** 深色主题默认 sRGB 颜色 */
  color: string;
  /** 浅色主题高对比度 sRGB 颜色 */
  lightColor: string;
  /** 实验 4：10 项任务的均值消融准确率下降 */
  meanDrop: number;
  /** 实验 4：10 项任务的归零消融准确率下降 */
  zeroDrop: number;
  /** 直白精确的 Track 2 解剖结论 */
  summary: string;
  /** 受影响最明显的任务 */
  tasks: string;
}

export const CATEGORY_COLORS: Record<HeadCategory, string> = {
  bypass: '#FB7185',       // 绯红（RAW 数据前递旁路）
  crossbar: '#F59E0B',     // 琥珀（移位交叉开关 / 进位）
  alu: '#34D399',          // 翠绿（独立算术计算）
  fetch: '#60CDFF',        // Fluent 蔚蓝（前端取数与译码）
  branch: '#A78BFA',       // 柔紫（分支与控制）
  interference: '#F43F5E', // 警示玫红（多跳 RAW 干扰）
  general: '#60A5FA',      // 钢蓝（通用执行主干）
  redundant: '#94A3B8',    // 中性灰（低敏感 / 冗余）
};

export const CATEGORY_COLORS_LIGHT: Record<HeadCategory, string> = {
  bypass: '#C42B1C',       // 深红（高对比）
  crossbar: '#B45309',     // 深琥珀
  alu: '#0F7B0F',          // 深翠绿
  fetch: '#0067C0',        // Fluent 钴蓝
  branch: '#6D28D9',       // 深紫
  interference: '#BE123C', // 深玫红
  general: '#0369A1',      // 深天蓝
  redundant: '#64748B',    // 石板灰
};

export function getHeadColor(meta: HeadMeta, theme: ThemeMode): string {
  return theme === 'light' ? meta.lightColor : meta.color;
}

export function getCategoryColor(category: HeadCategory, theme: ThemeMode): string {
  return theme === 'light' ? CATEGORY_COLORS_LIGHT[category] : CATEGORY_COLORS[category];
}

export const HEAD_CATALOG: readonly HeadMeta[] = [
  // ---- S0.CA: 交叉注意力（172 个工作槽 -> 128 位原始指令） ----
  {
    label: 'S0.CA.H0',
    kind: 'ca',
    sublayer: 0,
    head: 0,
    group: 'S0.CA',
    cellTag: '寄存器',
    shortTag: '地址 / 寄存器匹配',
    category: 'fetch',
    color: '#60CDFF',
    lightColor: '#0067C0',
    meanDrop: 0.230,
    zeroDrop: 0.254,
    summary: '在指令层执行寄存器编号 Hamming 匹配（QK 间隔 +6.14），主要活跃于第 0 轮及第 3–5 轮。',
    tasks: '访存写 +0.59 · 分支 +0.50',
  },
  {
    label: 'S0.CA.H1',
    kind: 'ca',
    sublayer: 0,
    head: 1,
    group: 'S0.CA',
    cellTag: '辅助取数',
    shortTag: 'RAW 辅助取数',
    category: 'fetch',
    color: '#60CDFF',
    lightColor: '#0067C0',
    meanDrop: 0.091,
    zeroDrop: 0.073,
    summary: '辅助读取指令编码，协助处理多跳 RAW 数据相关链与真实 ELF 控制流。',
    tasks: '多跳 RAW +0.36 · 单跳 RAW +0.25',
  },
  {
    label: 'S0.CA.H2',
    kind: 'ca',
    sublayer: 0,
    head: 2,
    group: 'S0.CA',
    cellTag: '进位取数',
    shortTag: '寄存器与进位取数',
    category: 'fetch',
    color: '#60CDFF',
    lightColor: '#0067C0',
    meanDrop: 0.318,
    zeroDrop: 0.372,
    summary: '匹配指令寄存器字段（QK 间隔 +4.30）；在进位链 B16 位上承担约 16% 的全路径归因。',
    tasks: '单跳 RAW +0.68 · 分支 +0.62',
  },
  {
    label: 'S0.CA.H3',
    kind: 'ca',
    sublayer: 0,
    head: 3,
    group: 'S0.CA',
    cellTag: '前端译码',
    shortTag: '前端译码枢纽',
    category: 'fetch',
    color: '#60CDFF',
    lightColor: '#0067C0',
    meanDrop: 0.675,
    zeroDrop: 0.672,
    summary: '第 0 轮主要交叉注意力枢纽（消融下降 +0.48），并在第 3 轮出现次级 RAW 读取峰值（+0.55）。',
    tasks: '移位 +0.97 · 快排 ELF +0.94',
  },
  {
    label: 'S0.CA.H4',
    kind: 'ca',
    sublayer: 0,
    head: 4,
    group: 'S0.CA',
    cellTag: '前端取数',
    shortTag: '前端取数与译码',
    category: 'fetch',
    color: '#60CDFF',
    lightColor: '#0067C0',
    meanDrop: 0.788,
    zeroDrop: 0.804,
    summary: '三大前端瓶颈之一（第 0 轮单步消融影响第 1，下降 +0.52），集中在首轮读取指令记忆并供给进位、访存与译码。',
    tasks: '进位加 +1.00 · 访存写 +1.00',
  },
  {
    label: 'S0.CA.H5',
    kind: 'ca',
    sublayer: 0,
    head: 5,
    group: 'S0.CA',
    cellTag: '前端取数',
    shortTag: '前端取数与译码',
    category: 'fetch',
    color: '#60CDFF',
    lightColor: '#0067C0',
    meanDrop: 0.812,
    zeroDrop: 0.845,
    summary: '综合排名第 2 的交叉注意力瓶颈（第 0 轮单步下降 +0.50），集中在第 0 轮读取指令记忆，为 ALU、进位与按位逻辑必需。',
    tasks: '独立 ALU +1.00 · 按位逻辑 +1.00',
  },
  {
    label: 'S0.CA.H6',
    kind: 'ca',
    sublayer: 0,
    head: 6,
    group: 'S0.CA',
    cellTag: '核心取数',
    shortTag: '前端取数与译码',
    category: 'fetch',
    color: '#38BDF8',
    lightColor: '#005A9E',
    meanDrop: 0.899,
    zeroDrop: 0.943,
    summary: '全部 24 个头中综合影响最大的前端瓶颈，集中在第 0 轮读取指令记忆；指令到 ALU 的权重内积最高（92.38，聚焦 funct3）。',
    tasks: '按位逻辑 +1.00 · 进位加 +1.00',
  },
  {
    label: 'S0.CA.H7',
    kind: 'ca',
    sublayer: 0,
    head: 7,
    group: 'S0.CA',
    cellTag: '操作码',
    shortTag: '操作码与逻辑读取',
    category: 'fetch',
    color: '#60CDFF',
    lightColor: '#0067C0',
    meanDrop: 0.484,
    zeroDrop: 0.554,
    summary: '按位逻辑、独立 ALU 与真实 ELF 指令译码的关键交叉注意力读取头。',
    tasks: '按位逻辑 +0.97 · 独立 ALU +0.76',
  },

  // ---- S0.SA: 子层 0 自注意力（172 <-> 172） ----
  {
    label: 'S0.SA.H0',
    kind: 'sa',
    sublayer: 0,
    head: 0,
    group: 'S0.SA',
    cellTag: '移位进位',
    shortTag: '单跳移位 / 进位',
    category: 'crossbar',
    color: '#F59E0B',
    lightColor: '#B45309',
    meanDrop: 0.657,
    zeroDrop: 0.633,
    summary: '复合移位单跳交叉开关与进位传播核心（sh=19→0.922，sh=31→0.904），同时承担 ALU 与地址计算单元（AGU）进位。',
    tasks: '移位 +0.98 · 进位加 +0.94',
  },
  {
    label: 'S0.SA.H1',
    kind: 'sa',
    sublayer: 0,
    head: 1,
    group: 'S0.SA',
    cellTag: '移位路由',
    shortTag: '可变移位专用',
    category: 'crossbar',
    color: '#F59E0B',
    lightColor: '#B45309',
    meanDrop: 0.169,
    zeroDrop: 0.170,
    summary: '专职移位路由，与 S0.SA.H0、H3 协同处理可变移位量。',
    tasks: '移位 +0.97 · 独立 ALU +0.54',
  },
  {
    label: 'S0.SA.H2',
    kind: 'sa',
    sublayer: 0,
    head: 2,
    group: 'S0.SA',
    cellTag: 'RAW前递',
    shortTag: 'RAW 数据前递旁路',
    category: 'bypass',
    color: '#FB7185',
    lightColor: '#C42B1C',
    meanDrop: 0.304,
    zeroDrop: 0.304,
    summary: '唯一的逐位对齐 RAW 数据前递旁路：消融导致全部跨指令 RAW 转发失效（12/12 跳数与端口归零），独立指令不受影响；OV 值交换恢复率 1.000，QK 按 Hamming 距离（Δ=6.40）筛选并写入 S1.FFN。',
    tasks: '单跳 RAW +0.94 · 多跳 RAW +0.70 · 访存 +0.60',
  },
  {
    label: 'S0.SA.H3',
    kind: 'sa',
    sublayer: 0,
    head: 3,
    group: 'S0.SA',
    cellTag: '移位核心',
    shortTag: '移位路由核心',
    category: 'crossbar',
    color: '#F59E0B',
    lightColor: '#B45309',
    meanDrop: 0.173,
    zeroDrop: 0.177,
    summary: '所有自注意力头中对移位消融最敏感（+0.992），对 RAW 前递旁路影响极小。',
    tasks: '移位 +0.99 · 独立 ALU +0.63',
  },
  {
    label: 'S0.SA.H4',
    kind: 'sa',
    sublayer: 0,
    head: 4,
    group: 'S0.SA',
    cellTag: '低敏感',
    shortTag: '冗余 / 低敏感',
    category: 'redundant',
    color: '#94A3B8',
    lightColor: '#64748B',
    meanDrop: 0.000,
    zeroDrop: 0.010,
    summary: '在归零与均值两种消融模式下，全部 10 项基准任务的准确率变化均接近 0。',
    tasks: '全部任务 ≈ 0.00',
  },
  {
    label: 'S0.SA.H5',
    kind: 'sa',
    sublayer: 0,
    head: 5,
    group: 'S0.SA',
    cellTag: '移位辅助',
    shortTag: '移位边缘辅助',
    category: 'crossbar',
    color: '#FBBF24',
    lightColor: '#D97706',
    meanDrop: 0.078,
    zeroDrop: 0.121,
    summary: '辅助桶形移位路由，处理边界偏移位。',
    tasks: '移位 +0.47 · 独立 ALU +0.23',
  },
  {
    label: 'S0.SA.H6',
    kind: 'sa',
    sublayer: 0,
    head: 6,
    group: 'S0.SA',
    cellTag: '次级分支',
    shortTag: '次级分支路由',
    category: 'branch',
    color: '#A78BFA',
    lightColor: '#6D28D9',
    meanDrop: 0.008,
    zeroDrop: 0.007,
    summary: '仅对分支指令有轻微影响，在非分支任务上基本冗余。',
    tasks: '分支 +0.09',
  },
  {
    label: 'S0.SA.H7',
    kind: 'sa',
    sublayer: 0,
    head: 7,
    group: 'S0.SA',
    cellTag: 'PC推进',
    shortTag: '程序计数器 next_pc 推进',
    category: 'alu',
    color: '#34D399',
    lightColor: '#0F7B0F',
    meanDrop: 0.613,
    zeroDrop: 0.819,
    summary: '与 S0.SA.H2 构成严格双重分离：专司下一条指令地址 next_pc 更新（Exp 4 全任务 drop_alu ≈ 0.000，drop_pc 高达 0.996–1.000），不触碰 ALU 算术输出。',
    tasks: 'next_pc 推进 +1.00 · ALU 算术 0.00',
  },

  // ---- S1.SA: 子层 1 自注意力（172 <-> 172） ----
  {
    label: 'S1.SA.H0',
    kind: 'sa',
    sublayer: 1,
    head: 0,
    group: 'S1.SA',
    cellTag: '分支控制',
    shortTag: '分支裁决与冲刷',
    category: 'branch',
    color: '#A78BFA',
    lightColor: '#6D28D9',
    meanDrop: 0.133,
    zeroDrop: 0.131,
    summary: '专职分支条件裁决以及提交 / 冲刷协调。',
    tasks: '分支 +0.49 · 快排 ELF +0.48',
  },
  {
    label: 'S1.SA.H1',
    kind: 'sa',
    sublayer: 1,
    head: 1,
    group: 'S1.SA',
    cellTag: '进位主干',
    shortTag: '通用执行 / 进位主干',
    category: 'general',
    color: '#60A5FA',
    lightColor: '#0369A1',
    meanDrop: 0.708,
    zeroDrop: 0.738,
    summary: 'S1 核心通用执行与进位传播主干（进位与移位下降 +1.00）；在 C1→C1 上执行反极性记分板滤波（H0−H5 = -8.47）。',
    tasks: '进位加 +1.00 · 移位 +1.00 · 独立 ALU +0.94',
  },
  {
    label: 'S1.SA.H2',
    kind: 'sa',
    sublayer: 1,
    head: 2,
    group: 'S1.SA',
    cellTag: '低敏感',
    shortTag: '冗余 / 低敏感',
    category: 'redundant',
    color: '#94A3B8',
    lightColor: '#64748B',
    meanDrop: -0.001,
    zeroDrop: 0.000,
    summary: '全部 10 项评估任务的消融敏感度接近 0。',
    tasks: '全部任务 ≈ 0.00',
  },
  {
    label: 'S1.SA.H3',
    kind: 'sa',
    sublayer: 1,
    head: 3,
    group: 'S1.SA',
    cellTag: '执行辅助',
    shortTag: '算术与 ELF 辅助',
    category: 'general',
    color: '#60A5FA',
    lightColor: '#0369A1',
    meanDrop: 0.086,
    zeroDrop: 0.048,
    summary: '为独立 ALU、进位及真实 ELF 执行提供辅助路由支持。',
    tasks: '独立 ALU +0.14 · 快排 ELF +0.13',
  },
  {
    label: 'S1.SA.H4',
    kind: 'sa',
    sublayer: 1,
    head: 4,
    group: 'S1.SA',
    cellTag: '终层写入',
    shortTag: '移位 / 终层写入',
    category: 'crossbar',
    color: '#F59E0B',
    lightColor: '#B45309',
    meanDrop: 0.149,
    zeroDrop: 0.141,
    summary: '双胞胎单跳移位交叉开关（sh=19→0.828，sh=31→0.822）；直连输出归因最高（RAW 23.1%、进位 20.5%），ALU OV 对齐度最强（+0.680）。',
    tasks: '移位 +0.60 · 独立 ALU +0.42',
  },
  {
    label: 'S1.SA.H5',
    kind: 'sa',
    sublayer: 1,
    head: 5,
    group: 'S1.SA',
    cellTag: '低敏感',
    shortTag: '冗余 / 低敏感',
    category: 'redundant',
    color: '#94A3B8',
    lightColor: '#64748B',
    meanDrop: 0.001,
    zeroDrop: 0.000,
    summary: '归零与均值消融模式下影响极微。',
    tasks: '全部任务 ≈ 0.00',
  },
  {
    label: 'S1.SA.H6',
    kind: 'sa',
    sublayer: 1,
    head: 6,
    group: 'S1.SA',
    cellTag: 'RAW干扰',
    shortTag: '多跳 RAW 干扰头',
    category: 'interference',
    color: '#F43F5E',
    lightColor: '#BE123C',
    meanDrop: -0.016,
    zeroDrop: -0.015,
    summary: '归零或均值消融后，多跳 RAW 准确率反升 +16.4%；但置换消融会破坏 rs2 单跳 RAW（下降 0.67–0.95）。bit-RoPE 高频分量占比最高（0.60）。',
    tasks: '多跳 RAW -0.16（消融反升）· 置换影响 rs2',
  },
  {
    label: 'S1.SA.H7',
    kind: 'sa',
    sublayer: 1,
    head: 7,
    group: 'S1.SA',
    cellTag: '偏置辅助',
    shortTag: 'RAW 偏置 / 辅助',
    category: 'bypass',
    color: '#E11D48',
    lightColor: '#9F1239',
    meanDrop: 0.319,
    zeroDrop: 0.692,
    summary: '与 RAW 相关的辅助头，含显著常偏置分量（归零下降 0.692，均值下降 0.319）；OV 值交换恢复率为 0.000。',
    tasks: '单跳 RAW +0.94 · 多跳 RAW +0.70 · 访存 +0.60',
  },
] as const;

export const HEAD_LOOKUP: Record<string, HeadMeta> = Object.fromEntries(
  HEAD_CATALOG.map((meta) => [meta.label, meta]),
);

export const HEAD_GROUPS: readonly { group: 'S0.CA' | 'S0.SA' | 'S1.SA'; title: string; subtitle: string }[] = [
  { group: 'S0.CA', title: 'S0 · 交叉注意力', subtitle: '172 工作槽 → 128 指令位' },
  { group: 'S0.SA', title: 'S0 · 自注意力', subtitle: '译码 / 路由 / 前递' },
  { group: 'S1.SA', title: 'S1 · 自注意力', subtitle: '执行 / 进位 / 分支' },
];

export function headRefToLabel(ref: HeadRef | null): string {
  if (!ref) return '全部头 (Top 40)';
  return `S${ref.sublayer}.${ref.kind.toUpperCase()}.H${ref.head}`;
}

export function getHeadMeta(ref: HeadRef): HeadMeta {
  const key = headRefToLabel(ref);
  return HEAD_LOOKUP[key] ?? HEAD_CATALOG[0];
}

export function sameHeadRef(a: HeadRef | null, b: HeadRef | null): boolean {
  if (a === null || b === null) return a === b;
  return a.kind === b.kind && a.sublayer === b.sublayer && a.head === b.head;
}
