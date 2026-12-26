import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  ColorMode,
  RGB,
  TOTAL_INST_SLOTS,
  TOTAL_WORK_SLOTS,
  ThemeMode,
  getRiscvField,
  getSlotInfo,
  sampleActivationColor,
  sampleAttentionColor,
  sampleAttributionColor,
  sampleConfidenceColor,
  sampleConvergenceColor,
  sampleDifferenceColor,
} from './ColorMaps';
import { HeadRef, getHeadMeta } from './HeadCatalog';

export type RendererBackend = 'WEBGPU' | 'WEBGL2';
export type CameraPreset = 'isometric' | 'topdown' | 'profile';

export interface AttentionArc {
  kind: 'sa' | 'ca';
  sublayer: 0 | 1;
  head: number;
  dstSlot: number; // 0..171
  srcSlot: number; // 0..171 for SA, 0..127 for CA
  weight: number;
  colorHex: string;
}

export interface SiliconSceneData {
  halfStep: number;
  numHalfSteps: number;
  colorMode: ColorMode;
  theme: ThemeMode;
  selectedHead: HeadRef | null;
  selectedLane: number;
  selectedSlot: number | null;
  /** Per-slot target arrays for current halfStep (length 172) */
  residNorm: Float32Array | null;
  stepDelta: Float32Array | null;
  slotConfidence: Float32Array | null;
  slotConvergence: Float32Array | null; // length 172
  slotAttribution: Float32Array | null; // length 172
  diffResidNorm: Float32Array | null;   // length 172 (or null)
  /** Raw global max normalization hints so pillars stay comparable across half-steps */
  maxResidNorm: number;
  maxDiffNorm: number;
  maxAbsAttribution: number;
  /** Per-working-slot attention mass (length 172) for Attention mode */
  workAttnMass: Float32Array;
  /** Per-instruction-bit CA read mass (length 128) for flaring inst memory rack */
  instAttnMass: Float32Array;
  /** Filtered arcs to draw (already thresholded, focus-filtered, capped at <= MAX_ARCS) */
  arcs: AttentionArc[];
  /** Raw 4x32 instruction words (optional, gives subtle bit=1 gleam on inst pads) */
  instWords?: readonly [number, number, number, number] | null;
}

export interface SiliconSceneCallbacks {
  onRendererReady?: (backend: RendererBackend) => void;
  onFpsUpdate?: (fps: number) => void;
  onHoverSlot?: (slot: HoverTarget | null) => void;
  onSelectSlot?: (slot: HoverTarget | null) => void;
}

export type HoverTarget =
  | { kind: 'work'; index: number }
  | { kind: 'inst'; index: number; lane: number; bit: number };

// ---------------------------------------------------------------------------
// 芯片物理布局常量（世界单位）
// ---------------------------------------------------------------------------

const BIT_PITCH = 0.72;
const X_START = -((31 * BIT_PITCH) / 2) - 1.1;

const INST_Z_BASE = -8.7;
const INST_ROW_PITCH = 0.86;

const LANE_Z_BASE = -3.45;
const LANE_PITCH = 2.18;

const CTRL_X_C0 = X_START + 31 * BIT_PITCH + 1.55;
const CTRL_X_C1 = CTRL_X_C0 + 1.12;

const PC_Z = 5.72;

const GLOBAL_X = [CTRL_X_C0, CTRL_X_C1, CTRL_X_C0, CTRL_X_C1] as const;
const GLOBAL_Z = [PC_Z - 0.56, PC_Z - 0.56, PC_Z + 0.56, PC_Z + 0.56] as const;

const BOARD_CENTER_X = 0.3;
const BOARD_CENTER_Z = -1.2;
const BOARD_WIDTH = 28.4;
const BOARD_DEPTH = 18.0;

const MAX_ARCS = 240;
const ARC_SEGMENTS = 24;
const VERTS_PER_ARC = ARC_SEGMENTS * 2;

const CAMERA_PRESETS: Record<CameraPreset, { pos: THREE.Vector3; target: THREE.Vector3 }> = {
  isometric: {
    pos: new THREE.Vector3(2.8, 18.5, 22.0),
    target: new THREE.Vector3(0.4, 0.25, -0.7),
  },
  topdown: {
    pos: new THREE.Vector3(0.3, 33.0, 0.65),
    target: new THREE.Vector3(0.3, 0.0, -1.0),
  },
  profile: {
    pos: new THREE.Vector3(-22.5, 6.8, 11.8),
    target: new THREE.Vector3(0.6, 1.3, -0.6),
  },
};

// ---------------------------------------------------------------------------
// 双主题视觉调色板（Dark Graphite Mica / Light Cloud-White Mica）
// ---------------------------------------------------------------------------

interface ScenePalette {
  bgHex: number;
  fogDensity: number;
  exposure: number;
  slabHex: number;
  slabRoughness: number;
  slabMetalness: number;
  topRoughness: number;
  topMetalness: number;
  borderHex: number;
  borderOpacity: number;
  slotRoughness: number;
  slotMetalness: number;
  selectRingHex: number;
  hoverRingHex: number;
  laneHighlightHex: number;
  laneHighlightOpacity: number;
  hemiSky: number;
  hemiGround: number;
  hemiIntensity: number;
  keyColor: number;
  keyIntensity: number;
  rimColor: number;
  rimIntensity: number;
  fillColor: number;
  fillIntensity: number;
  arcSourceSaHex: number;
  arcSourceCaHex: number;
  arcOpacity: number;
  arcAdditive: boolean;
  // Die canvas colors
  dieBase: string;
  dieInner: string;
  dieOuter: string;
  dieGrid: string;
  frameCorner: string;
  frameInstStroke: string;
  frameInstFill: string;
  frameWorkStroke: string;
  frameWorkFill: string;
  frameCtrlStroke: string;
  frameCtrlFill: string;
  framePcStroke: string;
  framePcFill: string;
  frameGlobalStroke: string;
  frameGlobalFill: string;
  byteDivider: string;
  caBusLine: string;
  laneRail: string;
  laneSep: string;
  labelPrimary: string;
  labelSecondary: string;
  labelMuted: string;
  labelInst: string;
  labelCtrl: string;
  labelPc: string;
  labelGlobal: string;
  reticleMark: string;
}

const PALETTES: Record<ThemeMode, ScenePalette> = {
  dark: {
    bgHex: 0x1a1d24,
    fogDensity: 0.0085,
    exposure: 1.12,
    slabHex: 0x1e222b,
    slabRoughness: 0.72,
    slabMetalness: 0.28,
    topRoughness: 0.66,
    topMetalness: 0.14,
    borderHex: 0x3b4456,
    borderOpacity: 0.9,
    slotRoughness: 0.44,
    slotMetalness: 0.12,
    selectRingHex: 0x60cdff,
    hoverRingHex: 0xf1f5f9,
    laneHighlightHex: 0x60cdff,
    laneHighlightOpacity: 0.085,
    hemiSky: 0xf1f5f9,
    hemiGround: 0x2d3340,
    hemiIntensity: 1.25,
    keyColor: 0xf8fafc,
    keyIntensity: 1.15,
    rimColor: 0x60cdff,
    rimIntensity: 0.48,
    fillColor: 0x94a3b8,
    fillIntensity: 0.34,
    arcSourceSaHex: 0x60cdff,
    arcSourceCaHex: 0x93c5fd,
    arcOpacity: 0.92,
    arcAdditive: true,
    dieBase: '#222630',
    dieInner: '#272C38',
    dieOuter: '#1E222B',
    dieGrid: 'rgba(46, 52, 66, 0.85)',
    frameCorner: 'rgba(226, 232, 240, 0.42)',
    frameInstStroke: 'rgba(96, 205, 255, 0.38)',
    frameInstFill: 'rgba(26, 40, 56, 0.42)',
    frameWorkStroke: 'rgba(148, 163, 184, 0.34)',
    frameWorkFill: 'rgba(24, 28, 36, 0.42)',
    frameCtrlStroke: 'rgba(251, 113, 133, 0.38)',
    frameCtrlFill: 'rgba(46, 24, 34, 0.32)',
    framePcStroke: 'rgba(52, 211, 153, 0.36)',
    framePcFill: 'rgba(20, 42, 36, 0.34)',
    frameGlobalStroke: 'rgba(245, 158, 11, 0.38)',
    frameGlobalFill: 'rgba(46, 36, 20, 0.32)',
    byteDivider: 'rgba(148, 163, 184, 0.22)',
    caBusLine: 'rgba(96, 205, 255, 0.16)',
    laneRail: 'rgba(148, 163, 184, 0.2)',
    laneSep: 'rgba(46, 52, 66, 0.9)',
    labelPrimary: '#E2E8F0',
    labelSecondary: '#B4C0D0',
    labelMuted: '#7E8B9E',
    labelInst: '#60CDFF',
    labelCtrl: '#FDA4AF',
    labelPc: '#6EE7B7',
    labelGlobal: '#FCD34D',
    reticleMark: 'rgba(148, 163, 184, 0.32)',
  },
  light: {
    bgHex: 0xeef1f6,
    fogDensity: 0.006,
    exposure: 0.98,
    slabHex: 0xdbe2ec,
    slabRoughness: 0.78,
    slabMetalness: 0.05,
    topRoughness: 0.85,
    topMetalness: 0.02,
    borderHex: 0xb6c2d2,
    borderOpacity: 0.95,
    slotRoughness: 0.52,
    slotMetalness: 0.05,
    selectRingHex: 0x0067c0,
    hoverRingHex: 0x1e293b,
    laneHighlightHex: 0x0067c0,
    laneHighlightOpacity: 0.075,
    hemiSky: 0xffffff,
    hemiGround: 0xcbd5e1,
    hemiIntensity: 1.05,
    keyColor: 0xffffff,
    keyIntensity: 0.95,
    rimColor: 0x93c5fd,
    rimIntensity: 0.35,
    fillColor: 0xe2e8f0,
    fillIntensity: 0.38,
    arcSourceSaHex: 0x0284c7,
    arcSourceCaHex: 0x0067c0,
    arcOpacity: 0.88,
    arcAdditive: false,
    dieBase: '#F8FAFC',
    dieInner: '#FFFFFF',
    dieOuter: '#F1F5F9',
    dieGrid: 'rgba(220, 226, 236, 0.95)',
    frameCorner: 'rgba(51, 65, 85, 0.38)',
    frameInstStroke: 'rgba(0, 103, 192, 0.32)',
    frameInstFill: 'rgba(239, 246, 255, 0.65)',
    frameWorkStroke: 'rgba(100, 116, 139, 0.3)',
    frameWorkFill: 'rgba(241, 245, 249, 0.55)',
    frameCtrlStroke: 'rgba(196, 43, 28, 0.3)',
    frameCtrlFill: 'rgba(254, 242, 242, 0.6)',
    framePcStroke: 'rgba(15, 123, 15, 0.3)',
    framePcFill: 'rgba(240, 253, 244, 0.65)',
    frameGlobalStroke: 'rgba(180, 83, 9, 0.3)',
    frameGlobalFill: 'rgba(255, 251, 235, 0.68)',
    byteDivider: 'rgba(100, 116, 139, 0.25)',
    caBusLine: 'rgba(0, 103, 192, 0.16)',
    laneRail: 'rgba(148, 163, 184, 0.32)',
    laneSep: 'rgba(203, 213, 225, 0.9)',
    labelPrimary: '#1E293B',
    labelSecondary: '#334155',
    labelMuted: '#64748B',
    labelInst: '#0067C0',
    labelCtrl: '#B91C1C',
    labelPc: '#0F7B0F',
    labelGlobal: '#B45309',
    reticleMark: 'rgba(71, 85, 105, 0.28)',
  },
};

function workSlotPosition(slot: number, out: THREE.Vector3): THREE.Vector3 {
  if (slot < 128) {
    const lane = Math.floor(slot / 32);
    const bit = slot % 32;
    return out.set(X_START + bit * BIT_PITCH, 0, LANE_Z_BASE + lane * LANE_PITCH);
  }
  if (slot < 136) {
    const rel = slot - 128;
    const lane = Math.floor(rel / 2);
    const ctrl = rel % 2;
    return out.set(ctrl === 0 ? CTRL_X_C0 : CTRL_X_C1, 0, LANE_Z_BASE + lane * LANE_PITCH);
  }
  if (slot < 168) {
    const bit = slot - 136;
    return out.set(X_START + bit * BIT_PITCH, 0, PC_Z);
  }
  const g = Math.max(0, Math.min(3, slot - 168));
  return out.set(GLOBAL_X[g], 0, GLOBAL_Z[g]);
}

function instSlotPosition(instSlot: number, out: THREE.Vector3): THREE.Vector3 {
  const lane = Math.floor(instSlot / 32);
  const bit = instSlot % 32;
  return out.set(X_START + bit * BIT_PITCH, 0, INST_Z_BASE + lane * INST_ROW_PITCH);
}

function worldToCanvas(x: number, z: number, w: number, h: number): [number, number] {
  const u = (x - (BOARD_CENTER_X - BOARD_WIDTH / 2)) / BOARD_WIDTH;
  const v = (z - (BOARD_CENTER_Z - BOARD_DEPTH / 2)) / BOARD_DEPTH;
  return [u * w, v * h];
}

function createEtchedDieTexture(theme: ThemeMode): THREE.CanvasTexture {
  const p = PALETTES[theme];
  const W = 2048;
  const H = 1280;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d')!;

  // 平整纯净的基板底色
  ctx.fillStyle = p.dieBase;
  ctx.fillRect(0, 0, W, H);

  const grad = ctx.createRadialGradient(W * 0.48, H * 0.48, 80, W * 0.5, H * 0.5, W * 0.65);
  grad.addColorStop(0, p.dieInner);
  grad.addColorStop(0.6, p.dieBase);
  grad.addColorStop(1, p.dieOuter);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // 柔和细密的工程网格（无扫描线噪点）
  ctx.strokeStyle = p.dieGrid;
  ctx.lineWidth = 1;
  const step = 32;
  ctx.beginPath();
  for (let gx = 0; gx <= W; gx += step) {
    ctx.moveTo(gx + 0.5, 0);
    ctx.lineTo(gx + 0.5, H);
  }
  for (let gy = 0; gy <= H; gy += step) {
    ctx.moveTo(0, gy + 0.5);
    ctx.lineTo(W, gy + 0.5);
  }
  ctx.stroke();

  const drawBankFrame = (
    x0: number,
    z0: number,
    x1: number,
    z1: number,
    stroke: string,
    fill: string,
  ) => {
    const [px0, py0] = worldToCanvas(x0, z0, W, H);
    const [px1, py1] = worldToCanvas(x1, z1, W, H);
    const r = 8;
    ctx.beginPath();
    ctx.roundRect(px0, py0, px1 - px0, py1 - py0, r);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // 简洁圆角定位角标
    ctx.strokeStyle = p.frameCorner;
    ctx.lineWidth = 2;
    const t = 12;
    ctx.beginPath();
    ctx.moveTo(px0, py0 + t); ctx.lineTo(px0, py0 + 2); ctx.lineTo(px0 + t, py0 + 2);
    ctx.moveTo(px1 - t, py0 + 2); ctx.lineTo(px1, py0 + 2); ctx.lineTo(px1, py0 + t);
    ctx.moveTo(px0, py1 - t); ctx.lineTo(px0, py1 - 2); ctx.lineTo(px0 + t, py1 - 2);
    ctx.moveTo(px1 - t, py1 - 2); ctx.lineTo(px1, py1 - 2); ctx.lineTo(px1, py1 - t);
    ctx.stroke();
  };

  const bLeft = X_START - 0.55;
  const bRight = X_START + 31 * BIT_PITCH + 0.55;

  // 五大分区基板框
  drawBankFrame(bLeft, INST_Z_BASE - 0.56, bRight, INST_Z_BASE + 3 * INST_ROW_PITCH + 0.56, p.frameInstStroke, p.frameInstFill);
  drawBankFrame(bLeft, LANE_Z_BASE - 0.85, bRight, LANE_Z_BASE + 3 * LANE_PITCH + 0.85, p.frameWorkStroke, p.frameWorkFill);
  drawBankFrame(CTRL_X_C0 - 0.62, LANE_Z_BASE - 0.85, CTRL_X_C1 + 0.62, LANE_Z_BASE + 3 * LANE_PITCH + 0.85, p.frameCtrlStroke, p.frameCtrlFill);
  drawBankFrame(bLeft, PC_Z - 0.62, bRight, PC_Z + 0.62, p.framePcStroke, p.framePcFill);
  drawBankFrame(CTRL_X_C0 - 0.62, PC_Z - 1.0, CTRL_X_C1 + 0.62, PC_Z + 1.0, p.frameGlobalStroke, p.frameGlobalFill);

  // 字节垂直虚线（b7|b8, b15|b16, b23|b24）
  ctx.strokeStyle = p.byteDivider;
  ctx.setLineDash([5, 6]);
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  for (const divBit of [8, 16, 24]) {
    const x = X_START + (divBit - 0.5) * BIT_PITCH;
    const [px, py0] = worldToCanvas(x, INST_Z_BASE - 0.56, W, H);
    const [, py1] = worldToCanvas(x, PC_Z + 0.62, W, H);
    ctx.moveTo(px, py0);
    ctx.lineTo(px, py1);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // 交叉注意力总线蚀刻线（指令记忆 <-> Lane 0）
  ctx.strokeStyle = p.caBusLine;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  for (let b = 0; b < 32; b++) {
    const x = X_START + b * BIT_PITCH;
    const [px, py0] = worldToCanvas(x, INST_Z_BASE + 3 * INST_ROW_PITCH + 0.56, W, H);
    const [, py1] = worldToCanvas(x, LANE_Z_BASE - 0.85, W, H);
    ctx.moveTo(px, py0);
    ctx.lineTo(px, py1);
  }
  ctx.stroke();

  // 通道水平轨道线与分隔线
  for (let w = 0; w < 4; w++) {
    const z = LANE_Z_BASE + w * LANE_PITCH;
    const [px0, py] = worldToCanvas(bLeft + 0.2, z, W, H);
    const [px1] = worldToCanvas(CTRL_X_C1 - 0.2, z, W, H);
    ctx.strokeStyle = p.laneRail;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px0, py);
    ctx.lineTo(px1, py);
    ctx.stroke();

    if (w < 3) {
      const zSep = z + LANE_PITCH / 2;
      const [sx0, sy] = worldToCanvas(bLeft, zSep, W, H);
      const [sx1] = worldToCanvas(CTRL_X_C1 + 0.62, zSep, W, H);
      ctx.strokeStyle = p.laneSep;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(sx0, sy);
      ctx.lineTo(sx1, sy);
      ctx.stroke();
    }
  }

  // 清晰锐利的中英混排丝印字体
  const drawText = (
    text: string,
    wx: number,
    wz: number,
    color: string,
    sizePx = 18,
    align: CanvasTextAlign = 'left',
    weight: 500 | 600 | 700 = 600,
    mono = false,
  ) => {
    const [px, py] = worldToCanvas(wx, wz, W, H);
    ctx.fillStyle = color;
    const fontFamily = mono
      ? '"JetBrains Mono", "IBM Plex Mono", ui-monospace, monospace'
      : '"Segoe UI Variable Text", "Inter", "Noto Sans SC", "PingFang SC", system-ui, sans-serif';
    ctx.font = `${weight} ${sizePx}px ${fontFamily}`;
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.fillText(text, px, py);
  };

  // 顶部芯片标题与指令记忆区标注
  drawText('LAIN-V · W4-24L 神经核心', bLeft, INST_Z_BASE - 1.24, p.labelPrimary, 21, 'left', 700);
  drawText('指令记忆 128 槽 · L_enc = 0', bRight, INST_Z_BASE - 1.24, p.labelInst, 19, 'right', 600);

  // RISC-V 指令字段标尺
  const light = theme === 'light';
  const fieldSpans: readonly [number, number, string, string][] = [
    [0, 6, 'opcode', light ? '#B45309' : '#F59E0B'],
    [7, 11, 'rd', light ? '#0F7B0F' : '#34D399'],
    [12, 14, 'f3', light ? '#D97706' : '#FBBF24'],
    [15, 19, 'rs1', light ? '#0067C0' : '#60CDFF'],
    [20, 24, 'rs2', light ? '#6D28D9' : '#A78BFA'],
    [25, 31, 'funct7 / imm', light ? '#475569' : '#94A3B8'],
  ];
  for (const [b0, b1, label, color] of fieldSpans) {
    const xm = X_START + ((b0 + b1) / 2) * BIT_PITCH;
    drawText(label, xm, INST_Z_BASE - 0.8, color, 15, 'center', 600, true);
  }

  // 交叉注意力总线说明
  drawText(
    '交叉注意力总线 · S0.CA（172 工作槽 → 128 指令位）',
    X_START + 15.5 * BIT_PITCH,
    -4.96,
    p.labelInst,
    16,
    'center',
    600,
  );

  // 左侧 4 条通道标签
  for (let w = 0; w < 4; w++) {
    const z = LANE_Z_BASE + w * LANE_PITCH;
    drawText(`通道 Lane ${w}`, bLeft - 0.35, z - 0.22, p.labelPrimary, 19, 'right', 700);
    drawText(`B[${w}, 0..31]`, bLeft - 0.35, z + 0.24, p.labelMuted, 14, 'right', 500, true);
    drawText(`指令 I${w}`, bLeft - 0.35, INST_Z_BASE + w * INST_ROW_PITCH, p.labelInst, 15, 'right', 600);
  }

  // 右侧控制槽 C[8]
  drawText('控制槽 C', (CTRL_X_C0 + CTRL_X_C1) / 2, LANE_Z_BASE - 1.24, p.labelCtrl, 18, 'center', 700);
  drawText('C0', CTRL_X_C0, LANE_Z_BASE - 0.99, p.labelSecondary, 14, 'center', 600, true);
  drawText('C1', CTRL_X_C1, LANE_Z_BASE - 0.99, p.labelSecondary, 14, 'center', 600, true);

  // Next PC 标签
  drawText('Next PC', bLeft - 0.35, PC_Z - 0.18, p.labelPc, 19, 'right', 700);
  drawText('P[0..31]', bLeft - 0.35, PC_Z + 0.22, p.labelMuted, 14, 'right', 500, true);

  // 全局槽 G[4] 标签
  drawText('全局 G [4]', (CTRL_X_C0 + CTRL_X_C1) / 2, PC_Z + 1.32, p.labelGlobal, 17, 'center', 700);

  // 比特刻度尺
  for (const b of [0, 8, 16, 24, 31]) {
    const x = X_START + b * BIT_PITCH;
    drawText(`b${b}`, x, PC_Z + 0.96, p.labelSecondary, 16, 'center', 600, true);
    drawText(`b${b}`, x, LANE_Z_BASE - 1.14, p.labelMuted, 14, 'center', 500, true);
  }

  // 外围精致角标
  ctx.strokeStyle = p.reticleMark;
  ctx.lineWidth = 2.5;
  const m = 28;
  const l = 42;
  ctx.beginPath();
  ctx.moveTo(m, m + l); ctx.lineTo(m, m); ctx.lineTo(m + l, m);
  ctx.moveTo(W - m - l, m); ctx.lineTo(W - m, m); ctx.lineTo(W - m, m + l);
  ctx.moveTo(m, H - m - l); ctx.lineTo(m, H - m); ctx.lineTo(m + l, H - m);
  ctx.moveTo(W - m - l, H - m); ctx.lineTo(W - m, H - m); ctx.lineTo(W - m, H - m - l);
  ctx.stroke();

  // 左下角架构参数注释
  drawText(
    'D_MODEL=256 · H=8 · L_BODY=2 · T=12 · 2D-RoPE',
    bLeft,
    PC_Z + 1.48,
    p.labelMuted,
    14,
    'left',
    500,
    true,
  );

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function createDieBorderLines(theme: ThemeMode): THREE.LineSegments {
  const p = PALETTES[theme];
  const hw = BOARD_WIDTH / 2 + 0.12;
  const hd = BOARD_DEPTH / 2 + 0.12;
  const y = 0.02;
  const cx = BOARD_CENTER_X;
  const cz = BOARD_CENTER_Z;
  const pts = [
    cx - hw, y, cz - hd, cx + hw, y, cz - hd,
    cx + hw, y, cz - hd, cx + hw, y, cz + hd,
    cx + hw, y, cz + hd, cx - hw, y, cz + hd,
    cx - hw, y, cz + hd, cx - hw, y, cz - hd,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  const mat = new THREE.LineBasicMaterial({
    color: p.borderHex,
    transparent: true,
    opacity: p.borderOpacity,
  });
  return new THREE.LineSegments(geo, mat);
}

// ---------------------------------------------------------------------------
// 2.5D 核心场景引擎
// ---------------------------------------------------------------------------

export class SiliconScene {
  private container: HTMLElement;
  private callbacks: SiliconSceneCallbacks;
  private theme: ThemeMode;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer:
    | THREE.WebGLRenderer
    | {
        setSize: Function;
        setPixelRatio: Function;
        render: Function;
        dispose: Function;
        domElement: HTMLCanvasElement;
        toneMapping?: THREE.ToneMapping;
        toneMappingExposure?: number;
      }
    | null = null;
  private controls: OrbitControls | null = null;
  private backend: RendererBackend = 'WEBGL2';
  private disposed = false;
  private rafId = 0;

  // Lights & substrate references for instant theme switching
  private hemiLight!: THREE.HemisphereLight;
  private keyLight!: THREE.DirectionalLight;
  private rimLight!: THREE.DirectionalLight;
  private fillLight!: THREE.DirectionalLight;
  private slabMat!: THREE.MeshStandardMaterial;
  private topMat!: THREE.MeshStandardMaterial;
  private borderMat!: THREE.LineBasicMaterial;
  private dieTexture: THREE.CanvasTexture | null = null;

  // Instanced meshes
  private bitMesh!: THREE.InstancedMesh;
  private ctrlMesh!: THREE.InstancedMesh;
  private pcMesh!: THREE.InstancedMesh;
  private globalMesh!: THREE.InstancedMesh;
  private instMesh!: THREE.InstancedMesh;
  private slotMats: THREE.MeshStandardMaterial[] = [];

  // Highlight frames & lane rail
  private selectRing!: THREE.Mesh;
  private selectRingMat!: THREE.MeshBasicMaterial;
  private hoverRing!: THREE.Mesh;
  private hoverRingMat!: THREE.MeshBasicMaterial;
  private laneHighlight!: THREE.Mesh;
  private laneHighlightMat!: THREE.MeshBasicMaterial;

  // Dynamic 3D attention arcs
  private arcGeo!: THREE.BufferGeometry;
  private arcMat!: THREE.LineBasicMaterial;
  private arcPositions!: Float32Array;
  private arcColors!: Float32Array;
  private arcLine!: THREE.LineSegments;
  private activeArcs: AttentionArc[] = [];
  private activeArcCount = 0;

  // Last data cache so theme toggles repaint immediately
  private lastData: SiliconSceneData | null = null;

  // Reusable per-slot animated state (172 working + 128 inst)
  private curHeights = new Float32Array(TOTAL_WORK_SLOTS);
  private tgtHeights = new Float32Array(TOTAL_WORK_SLOTS);
  private curColors = new Float32Array(TOTAL_WORK_SLOTS * 3);
  private tgtColors = new Float32Array(TOTAL_WORK_SLOTS * 3);

  private curInstHeights = new Float32Array(TOTAL_INST_SLOTS);
  private tgtInstHeights = new Float32Array(TOTAL_INST_SLOTS);
  private curInstColors = new Float32Array(TOTAL_INST_SLOTS * 3);
  private tgtInstColors = new Float32Array(TOTAL_INST_SLOTS * 3);

  private selectedSlot: number | null = null;
  private hoverTarget: HoverTarget | null = null;

  // Camera preset lerp state
  private cameraLerpGoal: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null;

  // Raycasting
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private pointerDownPos = { x: 0, y: 0 };

  // Scratch math objects (zero GC per frame)
  private tmpMatrix = new THREE.Matrix4();
  private tmpPos = new THREE.Vector3();
  private tmpPos2 = new THREE.Vector3();
  private tmpScale = new THREE.Vector3();
  private tmpQuat = new THREE.Quaternion();
  private tmpColor = new THREE.Color();
  private tmpColor2 = new THREE.Color();
  private tmpRgb: RGB = { r: 0, g: 0, b: 0 };

  // Timing & FPS tracking
  private lastFrameTime = performance.now();
  private elapsedSec = 0;
  private fpsFrames = 0;
  private fpsAccum = 0;
  private resizeObserver: ResizeObserver | null = null;

  constructor(
    container: HTMLElement,
    callbacks: SiliconSceneCallbacks = {},
    initialTheme: ThemeMode = 'dark',
  ) {
    this.container = container;
    this.callbacks = callbacks;
    this.theme = initialTheme;

    const p = PALETTES[initialTheme];
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(p.bgHex);
    this.scene.fog = new THREE.FogExp2(p.bgHex, p.fogDensity);

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(36, w / h, 0.5, 160);
    this.camera.position.copy(CAMERA_PRESETS.isometric.pos);

    this.buildLights();
    this.buildSubstrate();
    this.buildSlotMeshes();
    this.buildHighlights();
    this.buildArcBuffer();
    this.initBaselineState();

    void this.initRenderer(w, h);
  }

  private async initRenderer(width: number, height: number): Promise<void> {
    let chosen: RendererBackend = 'WEBGL2';
    let r: SiliconScene['renderer'] = null;

    if (typeof navigator !== 'undefined' && 'gpu' in navigator) {
      try {
        const gpuNav = navigator as Navigator & { gpu: { requestAdapter: () => Promise<unknown | null> } };
        const adapter = await gpuNav.gpu.requestAdapter();
        if (adapter) {
          const webgpuMod = (await import('three/webgpu')) as unknown as {
            WebGPURenderer?: new (opts: Record<string, unknown>) => {
              init: () => Promise<void>;
              setSize: Function;
              setPixelRatio: Function;
              render: Function;
              dispose: Function;
              domElement: HTMLCanvasElement;
              toneMapping?: THREE.ToneMapping;
              toneMappingExposure?: number;
            };
          };
          if (webgpuMod.WebGPURenderer) {
            const wgpu = new webgpuMod.WebGPURenderer({
              antialias: true,
              alpha: false,
              powerPreference: 'high-performance',
            });
            wgpu.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
            wgpu.setSize(width, height);
            if ('toneMapping' in wgpu) wgpu.toneMapping = THREE.ACESFilmicToneMapping;
            if ('toneMappingExposure' in wgpu) wgpu.toneMappingExposure = PALETTES[this.theme].exposure;
            await wgpu.init();
            r = wgpu;
            chosen = 'WEBGPU';
          }
        }
      } catch {
        r = null;
        chosen = 'WEBGL2';
      }
    }

    if (this.disposed) {
      r?.dispose();
      return;
    }

    if (!r) {
      const gl = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: 'high-performance',
      });
      gl.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      gl.setSize(width, height);
      gl.outputColorSpace = THREE.SRGBColorSpace;
      gl.toneMapping = THREE.ACESFilmicToneMapping;
      gl.toneMappingExposure = PALETTES[this.theme].exposure;
      r = gl;
      chosen = 'WEBGL2';
    }

    this.renderer = r;
    this.backend = chosen;
    r.domElement.style.display = 'block';
    r.domElement.style.width = '100%';
    r.domElement.style.height = '100%';
    r.domElement.style.outline = 'none';
    this.container.appendChild(r.domElement);

    const controls = new OrbitControls(this.camera, r.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 8.5;
    controls.maxDistance = 56;
    controls.maxPolarAngle = Math.PI * 0.485;
    controls.target.copy(CAMERA_PRESETS.isometric.target);
    controls.update();
    controls.addEventListener('start', () => {
      this.cameraLerpGoal = null;
    });
    this.controls = controls;

    r.domElement.addEventListener('pointermove', this.handlePointerMove);
    r.domElement.addEventListener('pointerdown', this.handlePointerDown);
    r.domElement.addEventListener('pointerup', this.handlePointerUp);
    r.domElement.addEventListener('pointerleave', this.handlePointerLeave);

    this.resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        this.resize(cr.width, cr.height);
      }
    });
    this.resizeObserver.observe(this.container);

    this.callbacks.onRendererReady?.(this.backend);
    this.lastFrameTime = performance.now();
    this.animate();
  }

  private buildLights(): void {
    const p = PALETTES[this.theme];
    this.hemiLight = new THREE.HemisphereLight(p.hemiSky, p.hemiGround, p.hemiIntensity);
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(p.keyColor, p.keyIntensity);
    this.keyLight.position.set(14, 26, 16);
    this.scene.add(this.keyLight);

    this.rimLight = new THREE.DirectionalLight(p.rimColor, p.rimIntensity);
    this.rimLight.position.set(-12, 16, -22);
    this.scene.add(this.rimLight);

    this.fillLight = new THREE.DirectionalLight(p.fillColor, p.fillIntensity);
    this.fillLight.position.set(22, 10, 12);
    this.scene.add(this.fillLight);
  }

  private buildSubstrate(): void {
    const p = PALETTES[this.theme];
    const slabGeo = new THREE.BoxGeometry(BOARD_WIDTH + 0.6, 0.56, BOARD_DEPTH + 0.6);
    this.slabMat = new THREE.MeshStandardMaterial({
      color: p.slabHex,
      roughness: p.slabRoughness,
      metalness: p.slabMetalness,
    });
    const slab = new THREE.Mesh(slabGeo, this.slabMat);
    slab.position.set(BOARD_CENTER_X, -0.31, BOARD_CENTER_Z);
    this.scene.add(slab);

    this.dieTexture = createEtchedDieTexture(this.theme);
    const topGeo = new THREE.PlaneGeometry(BOARD_WIDTH, BOARD_DEPTH);
    topGeo.rotateX(-Math.PI / 2);
    this.topMat = new THREE.MeshStandardMaterial({
      map: this.dieTexture,
      roughness: p.topRoughness,
      metalness: p.topMetalness,
    });
    const topPlane = new THREE.Mesh(topGeo, this.topMat);
    topPlane.position.set(BOARD_CENTER_X, -0.015, BOARD_CENTER_Z);
    this.scene.add(topPlane);

    const borderLines = createDieBorderLines(this.theme);
    this.borderMat = borderLines.material as THREE.LineBasicMaterial;
    this.scene.add(borderLines);
  }

  private buildSlotMeshes(): void {
    const p = PALETTES[this.theme];
    const bitGeo = new THREE.BoxGeometry(0.54, 1.0, 0.62);
    const ctrlGeo = new THREE.BoxGeometry(0.84, 1.0, 0.74);
    const pcGeo = new THREE.BoxGeometry(0.54, 1.0, 0.56);
    const globalGeo = new THREE.BoxGeometry(0.84, 1.0, 0.72);
    const instGeo = new THREE.BoxGeometry(0.52, 1.0, 0.50);

    const makeMat = (roughBoost = 0, metalBoost = 0) => {
      const m = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: p.slotRoughness + roughBoost,
        metalness: p.slotMetalness + metalBoost,
      });
      this.slotMats.push(m);
      return m;
    };

    this.bitMesh = new THREE.InstancedMesh(bitGeo, makeMat(0, 0), 128);
    this.bitMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.bitMesh);

    this.ctrlMesh = new THREE.InstancedMesh(ctrlGeo, makeMat(-0.04, 0.04), 8);
    this.ctrlMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.ctrlMesh);

    this.pcMesh = new THREE.InstancedMesh(pcGeo, makeMat(0, 0), 32);
    this.pcMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.pcMesh);

    this.globalMesh = new THREE.InstancedMesh(globalGeo, makeMat(-0.04, 0.04), 4);
    this.globalMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.globalMesh);

    this.instMesh = new THREE.InstancedMesh(instGeo, makeMat(0.04, -0.02), TOTAL_INST_SLOTS);
    this.instMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.instMesh);
  }

  private buildHighlights(): void {
    const p = PALETTES[this.theme];

    // 选中指示框（Fluent Azure / Cobalt）
    const selGeo = new THREE.RingGeometry(0.39, 0.5, 4);
    selGeo.rotateX(-Math.PI / 2);
    selGeo.rotateY(Math.PI / 4);
    this.selectRingMat = new THREE.MeshBasicMaterial({
      color: p.selectRingHex,
      transparent: true,
      opacity: 0.96,
      side: THREE.DoubleSide,
    });
    this.selectRing = new THREE.Mesh(selGeo, this.selectRingMat);
    this.selectRing.visible = false;
    this.scene.add(this.selectRing);

    // 悬停指示框
    const hovGeo = new THREE.RingGeometry(0.37, 0.45, 4);
    hovGeo.rotateX(-Math.PI / 2);
    hovGeo.rotateY(Math.PI / 4);
    this.hoverRingMat = new THREE.MeshBasicMaterial({
      color: p.hoverRingHex,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
    });
    this.hoverRing = new THREE.Mesh(hovGeo, this.hoverRingMat);
    this.hoverRing.visible = false;
    this.scene.add(this.hoverRing);

    // 当前聚焦通道的柔和底带
    const laneWidth = 31 * BIT_PITCH + 1.0;
    const laneGeo = new THREE.PlaneGeometry(laneWidth, 1.44);
    laneGeo.rotateX(-Math.PI / 2);
    this.laneHighlightMat = new THREE.MeshBasicMaterial({
      color: p.laneHighlightHex,
      transparent: true,
      opacity: p.laneHighlightOpacity,
      depthWrite: false,
    });
    this.laneHighlight = new THREE.Mesh(laneGeo, this.laneHighlightMat);
    this.laneHighlight.position.set(X_START + 15.5 * BIT_PITCH, 0.006, LANE_Z_BASE);
    this.scene.add(this.laneHighlight);
  }

  private buildArcBuffer(): void {
    const p = PALETTES[this.theme];
    const maxVerts = MAX_ARCS * VERTS_PER_ARC;
    this.arcPositions = new Float32Array(maxVerts * 3);
    this.arcColors = new Float32Array(maxVerts * 3);
    this.arcGeo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(this.arcPositions, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const colAttr = new THREE.BufferAttribute(this.arcColors, 3);
    colAttr.setUsage(THREE.DynamicDrawUsage);
    this.arcGeo.setAttribute('position', posAttr);
    this.arcGeo.setAttribute('color', colAttr);
    this.arcGeo.setDrawRange(0, 0);

    this.arcMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: p.arcOpacity,
      blending: p.arcAdditive ? THREE.AdditiveBlending : THREE.NormalBlending,
      depthWrite: false,
    });
    this.arcLine = new THREE.LineSegments(this.arcGeo, this.arcMat);
    this.arcLine.frustumCulled = false;
    this.scene.add(this.arcLine);
  }

  public setTheme(theme: ThemeMode): void {
    if (this.theme === theme) return;
    this.theme = theme;
    const p = PALETTES[theme];

    // 场景背景、雾效与曝光
    this.scene.background = new THREE.Color(p.bgHex);
    this.scene.fog = new THREE.FogExp2(p.bgHex, p.fogDensity);
    if (this.renderer && 'toneMappingExposure' in this.renderer) {
      this.renderer.toneMappingExposure = p.exposure;
    }

    // 灯光
    this.hemiLight.color.setHex(p.hemiSky);
    this.hemiLight.groundColor.setHex(p.hemiGround);
    this.hemiLight.intensity = p.hemiIntensity;
    this.keyLight.color.setHex(p.keyColor);
    this.keyLight.intensity = p.keyIntensity;
    this.rimLight.color.setHex(p.rimColor);
    this.rimLight.intensity = p.rimIntensity;
    this.fillLight.color.setHex(p.fillColor);
    this.fillLight.intensity = p.fillIntensity;

    // 基板与丝印贴图
    this.slabMat.color.setHex(p.slabHex);
    this.slabMat.roughness = p.slabRoughness;
    this.slabMat.metalness = p.slabMetalness;
    this.borderMat.color.setHex(p.borderHex);
    this.borderMat.opacity = p.borderOpacity;

    const oldTex = this.dieTexture;
    this.dieTexture = createEtchedDieTexture(theme);
    this.topMat.map = this.dieTexture;
    this.topMat.roughness = p.topRoughness;
    this.topMat.metalness = p.topMetalness;
    this.topMat.needsUpdate = true;
    oldTex?.dispose();

    // 槽位材质
    for (let i = 0; i < this.slotMats.length; i++) {
      const m = this.slotMats[i];
      const isCtrlOrGlobal = i === 1 || i === 3;
      const isInst = i === 4;
      m.roughness = p.slotRoughness + (isCtrlOrGlobal ? -0.04 : isInst ? 0.04 : 0);
      m.metalness = p.slotMetalness + (isCtrlOrGlobal ? 0.04 : isInst ? -0.02 : 0);
    }

    // 高亮框与通道底带
    this.selectRingMat.color.setHex(p.selectRingHex);
    this.hoverRingMat.color.setHex(p.hoverRingHex);
    this.laneHighlightMat.color.setHex(p.laneHighlightHex);
    this.laneHighlightMat.opacity = p.laneHighlightOpacity;

    // 注意力连线混合模式（深色叠加发光，浅色正常混合保证高对比）
    this.arcMat.opacity = p.arcOpacity;
    this.arcMat.blending = p.arcAdditive ? THREE.AdditiveBlending : THREE.NormalBlending;
    this.arcMat.needsUpdate = true;

    // 立即按新主题重算目标色值
    if (this.lastData) {
      this.setData({ ...this.lastData, theme });
    } else {
      this.initBaselineState();
    }
  }

  private getStandbyColor(kind: 'bit' | 'ctrl' | 'pc' | 'global', rgb: RGB): void {
    if (this.theme === 'light') {
      if (kind === 'ctrl') { rgb.r = 0.87; rgb.g = 0.72; rgb.b = 0.74; }
      else if (kind === 'pc') { rgb.r = 0.70; rgb.g = 0.83; rgb.b = 0.77; }
      else if (kind === 'global') { rgb.r = 0.89; rgb.g = 0.81; rgb.b = 0.67; }
      else { rgb.r = 0.76; rgb.g = 0.81; rgb.b = 0.87; }
    } else {
      if (kind === 'ctrl') { rgb.r = 0.34; rgb.g = 0.23; rgb.b = 0.28; }
      else if (kind === 'pc') { rgb.r = 0.19; rgb.g = 0.32; rgb.b = 0.28; }
      else if (kind === 'global') { rgb.r = 0.36; rgb.g = 0.29; rgb.b = 0.19; }
      else { rgb.r = 0.22; rgb.g = 0.26; rgb.b = 0.34; }
    }
  }

  private initBaselineState(): void {
    const rgb = this.tmpRgb;
    const light = this.theme === 'light';
    for (let s = 0; s < TOTAL_WORK_SLOTS; s++) {
      const info = getSlotInfo(s);
      const h = info.kind === 'ctrl' ? 0.24 : info.kind === 'global' ? 0.28 : 0.16;
      this.curHeights[s] = h;
      this.tgtHeights[s] = h;
      this.getStandbyColor(info.kind, rgb);
      this.curColors[s * 3] = this.tgtColors[s * 3] = rgb.r;
      this.curColors[s * 3 + 1] = this.tgtColors[s * 3 + 1] = rgb.g;
      this.curColors[s * 3 + 2] = this.tgtColors[s * 3 + 2] = rgb.b;
    }

    for (let i = 0; i < TOTAL_INST_SLOTS; i++) {
      const bit = i % 32;
      const f = getRiscvField(bit, this.theme);
      this.tmpColor.set(f.hex);
      this.curInstHeights[i] = this.tgtInstHeights[i] = 0.12;
      const mul = light ? 0.45 : 0.42;
      const lift = light ? 0.42 : 0.08;
      this.curInstColors[i * 3] = this.tgtInstColors[i * 3] = Math.min(1, this.tmpColor.r * mul + lift);
      this.curInstColors[i * 3 + 1] = this.tgtInstColors[i * 3 + 1] = Math.min(1, this.tmpColor.g * mul + lift);
      this.curInstColors[i * 3 + 2] = this.tgtInstColors[i * 3 + 2] = Math.min(1, this.tmpColor.b * mul + lift);
    }

    this.flushInstances();
  }

  public setData(data: SiliconSceneData): void {
    this.lastData = data;
    if (data.theme && data.theme !== this.theme) {
      this.setTheme(data.theme);
      return;
    }

    const theme = this.theme;
    const light = theme === 'light';
    this.selectedSlot = data.selectedSlot;

    const clampedLane = Math.max(0, Math.min(3, data.selectedLane));
    this.laneHighlight.position.z = LANE_Z_BASE + clampedLane * LANE_PITCH;

    const maxH = Math.max(1, data.numHalfSteps - 1);
    const rDenom = Math.max(1e-3, data.maxResidNorm);
    const dDenom = Math.max(1e-3, data.maxDiffNorm);
    const aDenom = Math.max(1e-3, data.maxAbsAttribution);
    const activeHeadMeta = data.selectedHead ? getHeadMeta(data.selectedHead) : null;
    const attnKind: 'sa' | 'ca' = data.selectedHead?.kind ?? 'sa';

    const hasProbe = data.residNorm !== null;

    // 1. 更新 172 个工作槽的高度与双主题配色
    for (let s = 0; s < TOTAL_WORK_SLOTS; s++) {
      let h = 0.16;
      const rgb = this.tmpRgb;

      if (!hasProbe) {
        const info = getSlotInfo(s);
        h = info.kind === 'ctrl' ? 0.24 : info.kind === 'global' ? 0.28 : 0.16;
        this.getStandbyColor(info.kind, rgb);
      } else {
        const rn = data.residNorm ? Math.max(0, Math.min(1, data.residNorm[s] / rDenom)) : 0;
        const dm = data.diffResidNorm ? Math.max(0, Math.min(1, data.diffResidNorm[s] / dDenom)) : 0;
        const am = Math.max(0, Math.min(1, data.workAttnMass[s]));

        switch (data.colorMode) {
          case 'activation': {
            sampleActivationColor(rn, rgb, theme);
            h = 0.18 + rn * 2.15;
            break;
          }
          case 'attention': {
            sampleAttentionColor(am, attnKind, rgb, theme);
            h = 0.15 + am * 2.55 + rn * 0.2;
            break;
          }
          case 'confidence': {
            const margin = data.slotConfidence ? data.slotConfidence[s] : 0;
            sampleConfidenceColor(margin, rgb, theme);
            const mag = Math.min(1, Math.abs(margin) / 14.0);
            h = margin < 0 ? 0.9 + mag * 1.45 : 0.22 + mag * 1.35;
            break;
          }
          case 'convergence': {
            const conv = data.slotConvergence ? data.slotConvergence[s] : -1;
            sampleConvergenceColor(conv, maxH, rgb, theme);
            const cNorm = conv < 0 ? 1.0 : Math.max(0, Math.min(1, conv / maxH));
            h = 0.22 + cNorm * 1.85;
            break;
          }
          case 'attribution': {
            const attrRaw = data.slotAttribution ? data.slotAttribution[s] / aDenom : 0;
            sampleAttributionColor(attrRaw, rgb, theme);
            h = 0.18 + Math.min(1, Math.abs(attrRaw)) * 2.25;
            break;
          }
          case 'difference': {
            sampleDifferenceColor(dm, rgb, theme);
            h = 0.14 + Math.pow(dm, 0.78) * 3.25;
            break;
          }
        }

        if (data.colorMode === 'attention' && activeHeadMeta && am > 0.35) {
          h += 0.25;
        }
      }

      if (s >= 128 && s < 136) h = Math.max(h, 0.24);
      if (s >= 168) h = Math.max(h, 0.26);

      this.tgtHeights[s] = h;
      this.tgtColors[s * 3] = rgb.r;
      this.tgtColors[s * 3 + 1] = rgb.g;
      this.tgtColors[s * 3 + 2] = rgb.b;
    }

    // 2. 更新 128 个指令记忆槽位（RISC-V 字段配色 + 交叉注意力读取高亮）
    for (let i = 0; i < TOTAL_INST_SLOTS; i++) {
      const lane = Math.floor(i / 32);
      const bit = i % 32;
      const field = getRiscvField(bit, theme);
      this.tmpColor.set(field.hex);

      const bitIsOne = data.instWords ? ((data.instWords[lane] >>> bit) & 1) === 1 : false;
      const caMass = Math.max(0, Math.min(1, data.instAttnMass[i]));

      let r: number;
      let g: number;
      let b: number;

      if (light) {
        const baseMix = bitIsOne ? 0.68 : 0.34;
        const silver = 0.80;
        r = silver + (this.tmpColor.r - silver) * baseMix;
        g = silver + (this.tmpColor.g - silver) * baseMix;
        b = silver + (this.tmpColor.b - silver) * baseMix;
        if (caMass > 0.01) {
          const flare = Math.pow(caMass, 0.72);
          r = r + (0.0 - r) * flare;
          g = g + (0.40 - g) * flare;
          b = b + (0.75 - b) * flare;
        }
      } else {
        const baseMul = bitIsOne ? 0.76 : 0.36;
        r = this.tmpColor.r * baseMul + 0.06;
        g = this.tmpColor.g * baseMul + 0.07;
        b = this.tmpColor.b * baseMul + 0.09;
        if (caMass > 0.01) {
          const flare = Math.pow(caMass, 0.7);
          r = r + (0.38 - r) * flare + 0.35 * Math.max(0, flare - 0.55);
          g = g + (0.82 - g) * flare + 0.25 * Math.max(0, flare - 0.55);
          b = b + (1.0 - b) * flare;
        }
      }

      this.tgtInstHeights[i] = 0.11 + (bitIsOne ? 0.08 : 0) + caMass * 1.45;
      this.tgtInstColors[i * 3] = Math.max(0, Math.min(1, r));
      this.tgtInstColors[i * 3 + 1] = Math.max(0, Math.min(1, g));
      this.tgtInstColors[i * 3 + 2] = Math.max(0, Math.min(1, b));
    }

    // 3. 存储过滤后的注意力弧线
    this.activeArcs = data.arcs.length > MAX_ARCS ? data.arcs.slice(0, MAX_ARCS) : data.arcs;
    this.activeArcCount = this.activeArcs.length;
  }

  public setCameraPreset(preset: CameraPreset): void {
    const goal = CAMERA_PRESETS[preset];
    this.cameraLerpGoal = {
      pos: goal.pos.clone(),
      target: goal.target.clone(),
    };
  }

  public resize(width: number, height: number): void {
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer?.setSize(w, h);
  }

  public getBackend(): RendererBackend {
    return this.backend;
  }

  private updateArcs(): void {
    const count = this.activeArcCount;
    if (count === 0) {
      this.arcGeo.setDrawRange(0, 0);
      return;
    }

    const p = PALETTES[this.theme];
    const light = this.theme === 'light';
    const posArr = this.arcPositions;
    const colArr = this.arcColors;
    const pulsePhase = this.elapsedSec * 2.1;
    let ptr = 0;

    for (let i = 0; i < count; i++) {
      const arc = this.activeArcs[i];
      const srcVec =
        arc.kind === 'ca'
          ? instSlotPosition(arc.srcSlot, this.tmpPos)
          : workSlotPosition(arc.srcSlot, this.tmpPos);
      const dstVec = workSlotPosition(arc.dstSlot, this.tmpPos2);

      const srcTop =
        arc.kind === 'ca'
          ? this.curInstHeights[arc.srcSlot] + 0.06
          : this.curHeights[arc.srcSlot] + 0.06;
      const dstTop = this.curHeights[arc.dstSlot] + 0.06;

      const dx = dstVec.x - srcVec.x;
      const dz = dstVec.z - srcVec.z;
      const dist = Math.hypot(dx, dz);

      const baseLift = Math.max(srcTop, dstTop);
      const peakY = baseLift + Math.min(7.8, 0.95 + dist * 0.25 + arc.weight * 1.15);

      const p0x = srcVec.x;
      const p0y = srcTop;
      const p0z = srcVec.z;
      const p2x = dstVec.x;
      const p2y = dstTop;
      const p2z = dstVec.z;
      const p1x = (p0x + p2x) * 0.5;
      const p1y = peakY * 1.12;
      const p1z = (p0z + p2z) * 0.5;

      this.tmpColor2.set(arc.colorHex);
      this.tmpColor.setHex(arc.kind === 'ca' ? p.arcSourceCaHex : p.arcSourceSaHex);

      const wGain = light
        ? 0.55 + Math.min(1, Math.pow(arc.weight, 0.65)) * 0.45
        : 0.34 + Math.min(1, Math.pow(arc.weight, 0.65)) * 0.85;
      const phaseOffset = i * 0.37;

      let prevX = p0x;
      let prevY = p0y;
      let prevZ = p0z;
      let prevR = light ? this.tmpColor.r : this.tmpColor.r * wGain * 0.78;
      let prevG = light ? this.tmpColor.g : this.tmpColor.g * wGain * 0.78;
      let prevB = light ? this.tmpColor.b : this.tmpColor.b * wGain * 0.78;

      for (let s = 1; s <= ARC_SEGMENTS; s++) {
        const t = s / ARC_SEGMENTS;
        const inv = 1 - t;
        const x = inv * inv * p0x + 2 * inv * t * p1x + t * t * p2x;
        const y = inv * inv * p0y + 2 * inv * t * p1y + t * t * p2y;
        const z = inv * inv * p0z + 2 * inv * t * p1z + t * t * p2z;

        const pulseDist = Math.abs((((pulsePhase - phaseOffset) % 1.4) + 1.4) % 1.4 - t);
        const pulse = pulseDist < 0.22 ? 1 - pulseDist / 0.22 : 0;

        let r: number;
        let g: number;
        let b: number;
        if (light) {
          // 浅色背景下脉冲略微加深以提高对比度，避免发白不可见
          const br = this.tmpColor.r + (this.tmpColor2.r - this.tmpColor.r) * t;
          const bg = this.tmpColor.g + (this.tmpColor2.g - this.tmpColor.g) * t;
          const bb = this.tmpColor.b + (this.tmpColor2.b - this.tmpColor.b) * t;
          const darkFactor = 1 - pulse * 0.32;
          r = Math.max(0, Math.min(1, br * darkFactor));
          g = Math.max(0, Math.min(1, bg * darkFactor));
          b = Math.max(0, Math.min(1, bb * darkFactor));
        } else {
          const boost = pulse * 0.48;
          r = Math.min(1, (this.tmpColor.r + (this.tmpColor2.r - this.tmpColor.r) * t) * wGain + boost);
          g = Math.min(1, (this.tmpColor.g + (this.tmpColor2.g - this.tmpColor.g) * t) * wGain + boost * 0.78);
          b = Math.min(1, (this.tmpColor.b + (this.tmpColor2.b - this.tmpColor.b) * t) * wGain + boost * 0.88);
        }

        posArr[ptr] = prevX;
        posArr[ptr + 1] = prevY;
        posArr[ptr + 2] = prevZ;
        colArr[ptr] = prevR;
        colArr[ptr + 1] = prevG;
        colArr[ptr + 2] = prevB;
        ptr += 3;

        posArr[ptr] = x;
        posArr[ptr + 1] = y;
        posArr[ptr + 2] = z;
        colArr[ptr] = r;
        colArr[ptr + 1] = g;
        colArr[ptr + 2] = b;
        ptr += 3;

        prevX = x; prevY = y; prevZ = z;
        prevR = r; prevG = g; prevB = b;
      }
    }

    (this.arcGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.arcGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    this.arcGeo.setDrawRange(0, count * VERTS_PER_ARC);
  }

  private flushInstances(): void {
    this.tmpQuat.identity();

    // 1. B[0..127]
    for (let i = 0; i < 128; i++) {
      const h = this.curHeights[i];
      workSlotPosition(i, this.tmpPos);
      this.tmpPos.y = h * 0.5;
      this.tmpScale.set(1, h, 1);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.bitMesh.setMatrixAt(i, this.tmpMatrix);
      this.tmpColor.setRGB(
        this.curColors[i * 3],
        this.curColors[i * 3 + 1],
        this.curColors[i * 3 + 2],
        THREE.SRGBColorSpace,
      );
      this.bitMesh.setColorAt(i, this.tmpColor);
    }
    this.bitMesh.instanceMatrix.needsUpdate = true;
    if (this.bitMesh.instanceColor) this.bitMesh.instanceColor.needsUpdate = true;

    // 2. C[128..135]
    for (let i = 0; i < 8; i++) {
      const s = 128 + i;
      const h = this.curHeights[s];
      workSlotPosition(s, this.tmpPos);
      this.tmpPos.y = h * 0.5;
      this.tmpScale.set(1, h, 1);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.ctrlMesh.setMatrixAt(i, this.tmpMatrix);
      this.tmpColor.setRGB(
        this.curColors[s * 3],
        this.curColors[s * 3 + 1],
        this.curColors[s * 3 + 2],
        THREE.SRGBColorSpace,
      );
      this.ctrlMesh.setColorAt(i, this.tmpColor);
    }
    this.ctrlMesh.instanceMatrix.needsUpdate = true;
    if (this.ctrlMesh.instanceColor) this.ctrlMesh.instanceColor.needsUpdate = true;

    // 3. P[136..167]
    for (let i = 0; i < 32; i++) {
      const s = 136 + i;
      const h = this.curHeights[s];
      workSlotPosition(s, this.tmpPos);
      this.tmpPos.y = h * 0.5;
      this.tmpScale.set(1, h, 1);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.pcMesh.setMatrixAt(i, this.tmpMatrix);
      this.tmpColor.setRGB(
        this.curColors[s * 3],
        this.curColors[s * 3 + 1],
        this.curColors[s * 3 + 2],
        THREE.SRGBColorSpace,
      );
      this.pcMesh.setColorAt(i, this.tmpColor);
    }
    this.pcMesh.instanceMatrix.needsUpdate = true;
    if (this.pcMesh.instanceColor) this.pcMesh.instanceColor.needsUpdate = true;

    // 4. G[168..171]
    for (let i = 0; i < 4; i++) {
      const s = 168 + i;
      const h = this.curHeights[s];
      workSlotPosition(s, this.tmpPos);
      this.tmpPos.y = h * 0.5;
      this.tmpScale.set(1, h, 1);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.globalMesh.setMatrixAt(i, this.tmpMatrix);
      this.tmpColor.setRGB(
        this.curColors[s * 3],
        this.curColors[s * 3 + 1],
        this.curColors[s * 3 + 2],
        THREE.SRGBColorSpace,
      );
      this.globalMesh.setColorAt(i, this.tmpColor);
    }
    this.globalMesh.instanceMatrix.needsUpdate = true;
    if (this.globalMesh.instanceColor) this.globalMesh.instanceColor.needsUpdate = true;

    // 5. 指令记忆 [0..127]
    for (let i = 0; i < TOTAL_INST_SLOTS; i++) {
      const h = this.curInstHeights[i];
      instSlotPosition(i, this.tmpPos);
      this.tmpPos.y = h * 0.5;
      this.tmpScale.set(1, h, 1);
      this.tmpMatrix.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.instMesh.setMatrixAt(i, this.tmpMatrix);
      this.tmpColor.setRGB(
        this.curInstColors[i * 3],
        this.curInstColors[i * 3 + 1],
        this.curInstColors[i * 3 + 2],
        THREE.SRGBColorSpace,
      );
      this.instMesh.setColorAt(i, this.tmpColor);
    }
    this.instMesh.instanceMatrix.needsUpdate = true;
    if (this.instMesh.instanceColor) this.instMesh.instanceColor.needsUpdate = true;

    // 选中 / 悬停指示框
    if (this.selectedSlot != null && this.selectedSlot >= 0 && this.selectedSlot < TOTAL_WORK_SLOTS) {
      workSlotPosition(this.selectedSlot, this.tmpPos);
      this.selectRing.position.set(this.tmpPos.x, this.curHeights[this.selectedSlot] + 0.08, this.tmpPos.z);
      const scale = (this.selectedSlot >= 128 && this.selectedSlot < 136) || this.selectedSlot >= 168 ? 1.42 : 1.02;
      this.selectRing.scale.setScalar(scale);
      this.selectRing.visible = true;
    } else {
      this.selectRing.visible = false;
    }

    if (this.hoverTarget) {
      if (this.hoverTarget.kind === 'work') {
        workSlotPosition(this.hoverTarget.index, this.tmpPos);
        this.hoverRing.position.set(this.tmpPos.x, this.curHeights[this.hoverTarget.index] + 0.09, this.tmpPos.z);
        const s = this.hoverTarget.index;
        this.hoverRing.scale.setScalar((s >= 128 && s < 136) || s >= 168 ? 1.38 : 1.0);
      } else {
        instSlotPosition(this.hoverTarget.index, this.tmpPos);
        this.hoverRing.position.set(this.tmpPos.x, this.curInstHeights[this.hoverTarget.index] + 0.09, this.tmpPos.z);
        this.hoverRing.scale.setScalar(0.95);
      }
      this.hoverRing.visible = true;
    } else {
      this.hoverRing.visible = false;
    }
  }

  private animate = (): void => {
    if (this.disposed) return;
    this.rafId = requestAnimationFrame(this.animate);

    const now = performance.now();
    const dt = Math.min(0.08, Math.max(0.001, (now - this.lastFrameTime) / 1000));
    this.lastFrameTime = now;
    this.elapsedSec += dt;

    this.fpsFrames++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.5) {
      const fps = Math.round(this.fpsFrames / this.fpsAccum);
      this.fpsFrames = 0;
      this.fpsAccum = 0;
      this.callbacks.onFpsUpdate?.(fps);
    }

    const alpha = 1 - Math.exp(-dt * 12.5);
    for (let s = 0; s < TOTAL_WORK_SLOTS; s++) {
      this.curHeights[s] += (this.tgtHeights[s] - this.curHeights[s]) * alpha;
      const i3 = s * 3;
      this.curColors[i3] += (this.tgtColors[i3] - this.curColors[i3]) * alpha;
      this.curColors[i3 + 1] += (this.tgtColors[i3 + 1] - this.curColors[i3 + 1]) * alpha;
      this.curColors[i3 + 2] += (this.tgtColors[i3 + 2] - this.curColors[i3 + 2]) * alpha;
    }
    for (let i = 0; i < TOTAL_INST_SLOTS; i++) {
      this.curInstHeights[i] += (this.tgtInstHeights[i] - this.curInstHeights[i]) * alpha;
      const i3 = i * 3;
      this.curInstColors[i3] += (this.tgtInstColors[i3] - this.curInstColors[i3]) * alpha;
      this.curInstColors[i3 + 1] += (this.tgtInstColors[i3 + 1] - this.curInstColors[i3 + 1]) * alpha;
      this.curInstColors[i3 + 2] += (this.tgtInstColors[i3 + 2] - this.curInstColors[i3 + 2]) * alpha;
    }

    if (this.cameraLerpGoal && this.controls) {
      const camAlpha = 1 - Math.exp(-dt * 6.5);
      this.camera.position.lerp(this.cameraLerpGoal.pos, camAlpha);
      this.controls.target.lerp(this.cameraLerpGoal.target, camAlpha);
      if (this.camera.position.distanceTo(this.cameraLerpGoal.pos) < 0.06) {
        this.camera.position.copy(this.cameraLerpGoal.pos);
        this.controls.target.copy(this.cameraLerpGoal.target);
        this.cameraLerpGoal = null;
      }
    }

    this.controls?.update();
    this.flushInstances();
    this.updateArcs();

    this.renderer?.render(this.scene, this.camera);
  };

  private pickSlot(clientX: number, clientY: number): HoverTarget | null {
    if (!this.renderer) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    this.pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);

    const hits = this.raycaster.intersectObjects(
      [this.bitMesh, this.ctrlMesh, this.pcMesh, this.globalMesh, this.instMesh],
      false,
    );
    if (hits.length === 0) return null;
    const hit = hits[0];
    const id = hit.instanceId;
    if (id == null) return null;

    if (hit.object === this.bitMesh) return { kind: 'work', index: id };
    if (hit.object === this.ctrlMesh) return { kind: 'work', index: 128 + id };
    if (hit.object === this.pcMesh) return { kind: 'work', index: 136 + id };
    if (hit.object === this.globalMesh) return { kind: 'work', index: 168 + id };
    if (hit.object === this.instMesh) {
      return { kind: 'inst', index: id, lane: Math.floor(id / 32), bit: id % 32 };
    }
    return null;
  }

  private handlePointerMove = (e: PointerEvent): void => {
    const target = this.pickSlot(e.clientX, e.clientY);
    const changed =
      target?.kind !== this.hoverTarget?.kind || target?.index !== this.hoverTarget?.index;
    if (changed) {
      this.hoverTarget = target;
      if (this.renderer) {
        this.renderer.domElement.style.cursor = target ? 'pointer' : 'grab';
      }
      this.callbacks.onHoverSlot?.(target);
    }
  };

  private handlePointerDown = (e: PointerEvent): void => {
    this.pointerDownPos.x = e.clientX;
    this.pointerDownPos.y = e.clientY;
  };

  private handlePointerUp = (e: PointerEvent): void => {
    const dist = Math.hypot(e.clientX - this.pointerDownPos.x, e.clientY - this.pointerDownPos.y);
    if (dist > 5) return;
    const target = this.pickSlot(e.clientX, e.clientY);
    this.callbacks.onSelectSlot?.(target);
  };

  private handlePointerLeave = (): void => {
    if (this.hoverTarget !== null) {
      this.hoverTarget = null;
      this.callbacks.onHoverSlot?.(null);
    }
  };

  public dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.resizeObserver?.disconnect();
    this.controls?.dispose();

    const dom = this.renderer?.domElement;
    if (dom) {
      dom.removeEventListener('pointermove', this.handlePointerMove);
      dom.removeEventListener('pointerdown', this.handlePointerDown);
      dom.removeEventListener('pointerup', this.handlePointerUp);
      dom.removeEventListener('pointerleave', this.handlePointerLeave);
      dom.parentElement?.removeChild(dom);
    }

    this.scene.traverse((obj) => {
      if ((obj as THREE.Mesh).geometry) {
        (obj as THREE.Mesh).geometry.dispose();
      }
      const mat = (obj as THREE.Mesh).material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else if (mat) mat.dispose();
    });

    this.dieTexture?.dispose();
    this.renderer?.dispose();
    this.renderer = null;
  }
}
