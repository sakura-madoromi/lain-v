// Wire & domain types for Lain-V Observatory
// Matches Rust (`crates/lainv-observatory`) and Python (`python/lainv/observatory_probe.py`) contracts.

export type LayerId = 0 | 1 | 2 | 3;

export type InspectorTab = "heads" | "waveforms";

export type ColorMode =
  | "activation"
  | "attention"
  | "confidence"
  | "convergence"
  | "attribution"
  | "difference";

export type AttnFilterMode = "all" | "focused_lane" | "focused_slot";

export type BackendKind = "ref" | "local_neural";

export type PrecisionKind = "fp32" | "fp16";

export type ParityStatus = "PARITY_EXACT" | "PRECISION_DRIFT" | "SHADOW_MISMATCH";

export interface SelectedHead {
  kind: "sa" | "ca";
  sublayer: 0 | 1;
  head: number; // 0..7
}

// ---------------------------------------------------------------------------
// Core RV32I 4-lane superscalar window types
// ---------------------------------------------------------------------------

export interface WindowRequest {
  pc_base: number;
  insts: [number, number, number, number];
  rs1_vals: [number, number, number, number];
  rs2_vals: [number, number, number, number];
}

export interface WindowResponse {
  alu_out: [number, number, number, number];
  mem_wdata: [number, number, number, number];
  commit: [boolean, boolean, boolean, boolean];
  rd_we: [boolean, boolean, boolean, boolean];
  next_pc: number;
  halt: boolean;
  fwd_rs1?: [number, number, number, number];
  fwd_rs2?: [number, number, number, number];
  squashed_by_branch?: boolean;
  mem_addr?: [number, number, number, number];
  mem_re?: [boolean, boolean, boolean, boolean];
  mem_we?: [boolean, boolean, boolean, boolean];
  mem_op?: [string, string, string, string];
  rd_idx?: [number, number, number, number];
}

export interface PresetInfo {
  id: string;
  name: string;
  description?: string;
  elf_path: string;
  disk_path?: string | null;
  exists?: boolean;
  ram_mb?: number;
}

export interface TelemetryStats {
  cycles: number;
  windows: number;
  cpu_windows?: number;
  mdu_ops: number;
  ipc: number;
  ips: number;
  shadow_mismatches: number;
  idle_pauses: number;
  elapsed_ms?: number;
  min_margin?: number | null;
}

export interface HealthResponse {
  ok: boolean;
  version?: string;
  probe_ready: boolean;
  probe_error?: string | null;
  device?: string | null;
  precision?: string | null;
  ckpt?: string | null;
  presets?: PresetInfo[];
  repo_root?: string | null;
}

export interface CheckpointMeta {
  id: number | string;
  label: string;
  window_idx: number;
  cycles: number;
  pc: number;
  created_ms: number;
  history_len: number;
  pinned?: boolean;
  auto?: boolean;
}

export type BreakpointKind =
  | { type: "pc"; addr: number }
  | { type: "window_index"; index: number }
  | { type: "raw_hazard"; min_depth: number; dual_raw_only: boolean }
  | { type: "branch_squash" }
  | { type: "shadow_mismatch" }
  | { type: "mdu_op" }
  | { type: "uart_contains"; needle: string };

export interface Breakpoint {
  id: number;
  enabled: boolean;
  hit_count: number;
  kind: BreakpointKind;
}

export interface HistoryEntry {
  window_idx: number;
  request: WindowRequest;
  response: WindowResponse;
  shadow: WindowResponse;
  disasms: [string, string, string, string];
  mem_rdata?: [number | null, number | null, number | null, number | null];
  retired_count: number;
  raw_depth: number;
  is_dual_raw: boolean;
  has_mdu: boolean;
  shadow_diffs: string[];
  uart_text: string;
  regs_after: number[]; // length 32
  squashed_by_branch?: boolean;
}

export interface SessionState {
  loaded: boolean;
  running: boolean;
  paused: boolean;
  halted: boolean;
  pause_reason?: string | null;
  active_preset?: string | null;
  elf_path?: string | null;
  disk_path?: string | null;
  backend: BackendKind;
  pc: number;
  window_idx: number;
  regs: number[]; // length 32
  uart_tail: string;
  stats: TelemetryStats;
  last_entry?: HistoryEntry | null;
  presets: PresetInfo[];
  checkpoints: CheckpointMeta[];
  breakpoints: Breakpoint[];
  probe_ready?: boolean;
  probe_error?: string | null;
}

export type HistoryFilter = "all" | "raw" | "branch" | "mismatch" | "mdu";

export interface HistoryPage {
  total: number;
  offset: number;
  limit: number;
  entries: HistoryEntry[];
}

export interface WsEvent {
  type: "tick" | "uart" | "paused" | "halted" | "error" | "state";
  state?: Partial<SessionState>;
  text?: string;
  reason?: string;
  breakpoint_id?: number;
  message?: string;
  window_idx?: number;
  pc?: number;
  stats?: TelemetryStats;
}

// ---------------------------------------------------------------------------
// Intervention & Mechanistic Interpretability types
// ---------------------------------------------------------------------------

export interface HeadAblation {
  loop_start: number;
  loop_end: number;
  sublayer: 0 | 1;
  kind: "sa" | "ca";
  head: number; // 0..7
  mode: "zero" | "mean" | "scale";
  scale?: number;
}

export interface SlotIntervention {
  slots: number[];
  loop_start: number;
  loop_end: number;
  mode: "freeze" | "zero" | "scale" | "noise" | "patch_from_donor";
  scale?: number;
  sigma?: number;
  donor_request?: WindowRequest | null;
  donor_window_idx?: number | null;
}

export interface InterventionSpec {
  num_loops?: number; // 1..32, default 12
  head_ablations?: HeadAblation[];
  slot_interventions?: SlotIntervention[];
}

export interface ParityReport {
  status: ParityStatus;
  probe_vs_fast_diffs: string[] | number;
  probe_vs_shadow_diffs: string[] | number;
  fast_vs_shadow_diffs: string[] | number;
}

export interface ConvergenceSummary {
  alu_first_correct: number[][]; // [4][32]
  alu_final_stable: number[][]; // [4][32]
  lane_final_stable: [number, number, number, number];
  commit_final_stable: [number, number, number, number];
  next_pc_final_stable: number;
}

export interface FirstDiffInfo {
  lane: number;
  bit: number;
  half_step: number;
  clean_bit: number;
  intervened_bit: number;
  clean_margin: number;
  intervened_margin: number;
}

export interface DiffSummary {
  lanes_changed: [boolean, boolean, boolean, boolean];
  first_diff: FirstDiffInfo | null;
  flipped_bits_total: number;
}

export interface BufferDescriptor {
  offset?: number;
  byte_offset?: number;
  dtype: "float32" | "uint16" | "int32" | "uint32" | "f32" | "u16";
  shape: number[];
  length?: number;
  len?: number;
  byte_len?: number;
}

export interface LvopHeader {
  window_idx: number;
  request: WindowRequest;
  disasms: [string, string, string, string];
  num_loops: number;
  num_half_steps: number; // 2 * num_loops + 1 (default 25)
  precision: PrecisionKind;
  device: string;
  elapsed_ms: number;
  parity: ParityReport;
  clean_response: WindowResponse;
  shadow_response: WindowResponse;
  intervened_response?: WindowResponse | null;
  convergence: ConvergenceSummary;
  diff_summary?: DiffSummary | null;
  buffers: Record<string, BufferDescriptor>;
}

/** Zero-copy parsed representation of a binary LVOP v1 ProbePacket. */
export interface ProbePacket {
  header: LvopHeader;
  rawBuffer: ArrayBuffer;
  numLoops: number;
  numHalfSteps: number; // H (default 25)
  // Always-present float32 views
  aluLogits: Float32Array; // [H, 4, 32]
  memWdataLogits: Float32Array; // [H, 4, 32]
  commitLogits: Float32Array; // [H, 4]
  rdWeLogits: Float32Array; // [H, 4]
  nextPcLogits: Float32Array; // [H, 32]
  haltLogits: Float32Array; // [H]
  fwdRs1Logits: Float32Array; // [H, 4, 4]
  fwdRs2Logits: Float32Array; // [H, 4, 4]
  residNorm: Float32Array; // [H, 172]
  stepDelta: Float32Array; // [H, 172]
  slotConfidence: Float32Array; // [H, 172]
  slotConvergence: Float32Array; // [172]
  slotAttribution: Float32Array; // [172]
  // Attention sparse edge lists
  saEdgesMeta: Uint16Array; // [N_sa, 4]: [sublayer_step, head, dst, src]
  saEdgesWeight: Float32Array; // [N_sa]
  caEdgesMeta: Uint16Array; // [N_ca, 4]: [loop_idx, head, dst, src_inst_bit]
  caEdgesWeight: Float32Array; // [N_ca]
  // Optional clean/diff comparison buffers (when intervention + compare_with_clean)
  cleanAluLogits: Float32Array | null; // [H, 4, 32]
  cleanCommitLogits: Float32Array | null; // [H, 4]
  diffResidNorm: Float32Array | null; // [H, 172]
  diffAluLogits: Float32Array | null; // [H, 4, 32]
}

export interface DlaComponent {
  loop: number; // -1 for embed
  sublayer: number; // -1 for embed, 0, or 1
  kind: string; // "embed" | "ca" | "sa" | "ffn" | "bias"
  head: number; // -1 for non-head
  label: string;
  value: number;
}

export interface DlaResult {
  lane: number;
  bit: number;
  final_logit: number;
  recon_err: number;
  components: DlaComponent[];
  by_loop_sum: number[];
}

export interface AttnSliceResult {
  kind: "sa" | "ca";
  half_step: number;
  head: number;
  rows: number; // 172
  cols: number; // 172 for sa, 128 for ca
  matrix: Float32Array;
}

// ---------------------------------------------------------------------------
// LVOP v1 Zero-Copy Binary Parser
// ---------------------------------------------------------------------------

const textDecoder = new TextDecoder("utf-8");

function prod(shape: number[]): number {
  let n = 1;
  for (let i = 0; i < shape.length; i++) n *= shape[i];
  return n;
}

function getF32View(
  buffer: ArrayBuffer,
  dataStart: number,
  desc: BufferDescriptor | undefined,
  required: boolean,
  name: string,
): Float32Array | null {
  if (!desc) {
    if (required) {
      throw new Error(`LVOP packet missing required float32 buffer: ${name}`);
    }
    return null;
  }
  const relOffset = desc.offset ?? desc.byte_offset ?? 0;
  const absOffset = dataStart + relOffset;
  const byteLen = desc.byte_len ?? desc.length ?? desc.len;
  const count = byteLen != null ? byteLen / 4 : prod(desc.shape);
  if (absOffset + count * 4 > buffer.byteLength) {
    throw new Error(`LVOP buffer '${name}' exceeds packet bounds (${absOffset} + ${count * 4} > ${buffer.byteLength})`);
  }
  if (absOffset % 4 === 0) {
    return new Float32Array(buffer, absOffset, count);
  }
  // Safe fallback only if server didn't align offset
  const copy = buffer.slice(absOffset, absOffset + count * 4);
  return new Float32Array(copy);
}

function getU16View(
  buffer: ArrayBuffer,
  dataStart: number,
  desc: BufferDescriptor | undefined,
  required: boolean,
  name: string,
): Uint16Array | null {
  if (!desc) {
    if (required) {
      throw new Error(`LVOP packet missing required uint16 buffer: ${name}`);
    }
    return null;
  }
  const relOffset = desc.offset ?? desc.byte_offset ?? 0;
  const absOffset = dataStart + relOffset;
  const byteLen = desc.byte_len ?? desc.length ?? desc.len;
  const count = byteLen != null ? byteLen / 2 : prod(desc.shape);
  if (absOffset + count * 2 > buffer.byteLength) {
    throw new Error(`LVOP buffer '${name}' exceeds packet bounds`);
  }
  if (absOffset % 2 === 0) {
    return new Uint16Array(buffer, absOffset, count);
  }
  const copy = buffer.slice(absOffset, absOffset + count * 2);
  return new Uint16Array(copy);
}

/**
 * Parse a binary LVOP v1 ProbePacket into zero-copy TypedArray views.
 *
 * Layout:
 *   [0..4]    ASCII magic "LVOP"
 *   [4..8]    u32 LE version (= 1)
 *   [8..12]   u32 LE header_len (bytes)
 *   [12..12+header_len] UTF-8 JSON header (optionally padded to 4-byte boundary)
 *   [dataStart..]       Packed little-endian buffers described by header.buffers
 */
export function parseLvopPacket(buffer: ArrayBuffer): ProbePacket {
  if (buffer.byteLength < 12) {
    throw new Error(`LVOP packet too short: ${buffer.byteLength} bytes`);
  }
  const view = new DataView(buffer);
  const b0 = view.getUint8(0);
  const b1 = view.getUint8(1);
  const b2 = view.getUint8(2);
  const b3 = view.getUint8(3);
  if (b0 !== 0x4c || b1 !== 0x56 || b2 !== 0x4f || b3 !== 0x50) {
    const got = String.fromCharCode(b0, b1, b2, b3);
    throw new Error(`Invalid LVOP magic: expected "LVOP", got "${got}"`);
  }

  const version = view.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported LVOP version: ${version}`);
  }

  const headerLen = view.getUint32(8, true);
  const headerEnd = 12 + headerLen;
  if (headerEnd > buffer.byteLength) {
    throw new Error(`LVOP header length (${headerLen}) exceeds buffer (${buffer.byteLength})`);
  }

  const headerBytes = new Uint8Array(buffer, 12, headerLen);
  const headerStr = textDecoder.decode(headerBytes).replace(/\0+$/, "").trim();
  const header = JSON.parse(headerStr) as LvopHeader;

  // Align payload start to 4-byte boundary
  const dataStart = (headerEnd + 3) & ~3;
  const bufs = header.buffers ?? {};

  const numLoops = header.num_loops ?? 12;
  const numHalfSteps = header.num_half_steps ?? numLoops * 2 + 1;

  return {
    header,
    rawBuffer: buffer,
    numLoops,
    numHalfSteps,
    aluLogits: getF32View(buffer, dataStart, bufs.alu_logits, true, "alu_logits")!,
    memWdataLogits: getF32View(buffer, dataStart, bufs.mem_wdata_logits, true, "mem_wdata_logits")!,
    commitLogits: getF32View(buffer, dataStart, bufs.commit_logits, true, "commit_logits")!,
    rdWeLogits: getF32View(buffer, dataStart, bufs.rd_we_logits, true, "rd_we_logits")!,
    nextPcLogits: getF32View(buffer, dataStart, bufs.next_pc_logits, true, "next_pc_logits")!,
    haltLogits: getF32View(buffer, dataStart, bufs.halt_logits, true, "halt_logits")!,
    fwdRs1Logits: getF32View(buffer, dataStart, bufs.fwd_rs1_logits, true, "fwd_rs1_logits")!,
    fwdRs2Logits: getF32View(buffer, dataStart, bufs.fwd_rs2_logits, true, "fwd_rs2_logits")!,
    residNorm: getF32View(buffer, dataStart, bufs.resid_norm, true, "resid_norm")!,
    stepDelta: getF32View(buffer, dataStart, bufs.step_delta, true, "step_delta")!,
    slotConfidence: getF32View(buffer, dataStart, bufs.slot_confidence, true, "slot_confidence")!,
    slotConvergence: getF32View(buffer, dataStart, bufs.slot_convergence, true, "slot_convergence")!,
    slotAttribution: getF32View(buffer, dataStart, bufs.slot_attribution, true, "slot_attribution")!,
    saEdgesMeta: getU16View(buffer, dataStart, bufs.sa_edges_meta, true, "sa_edges_meta")!,
    saEdgesWeight: getF32View(buffer, dataStart, bufs.sa_edges_weight, true, "sa_edges_weight")!,
    caEdgesMeta: getU16View(buffer, dataStart, bufs.ca_edges_meta, true, "ca_edges_meta")!,
    caEdgesWeight: getF32View(buffer, dataStart, bufs.ca_edges_weight, true, "ca_edges_weight")!,
    cleanAluLogits: getF32View(buffer, dataStart, bufs.clean_alu_logits, false, "clean_alu_logits"),
    cleanCommitLogits: getF32View(buffer, dataStart, bufs.clean_commit_logits, false, "clean_commit_logits"),
    diffResidNorm: getF32View(buffer, dataStart, bufs.diff_resid_norm, false, "diff_resid_norm"),
    diffAluLogits: getF32View(buffer, dataStart, bufs.diff_alu_logits, false, "diff_alu_logits"),
  };
}

// ---------------------------------------------------------------------------
// Formatting & slot-index helpers (shared across all layers)
// ---------------------------------------------------------------------------

export const ABI_NAMES = [
  "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
  "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
  "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
  "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
] as const;

export function hex32(val: number | undefined | null): string {
  if (val == null) return "--------";
  return "0x" + (val >>> 0).toString(16).padStart(8, "0");
}

export function hex32Raw(val: number | undefined | null): string {
  if (val == null) return "--------";
  return (val >>> 0).toString(16).padStart(8, "0");
}

export function slotLabel(slot: number): string {
  if (slot >= 0 && slot < 128) {
    const lane = Math.floor(slot / 32);
    const bit = slot % 32;
    return `B[${lane},${bit}]`;
  }
  if (slot >= 128 && slot < 136) {
    const lane = Math.floor((slot - 128) / 2);
    const idx = (slot - 128) % 2;
    return `C[${lane},${idx}]`;
  }
  if (slot >= 136 && slot < 168) {
    return `P[${slot - 136}]`;
  }
  if (slot >= 168 && slot < 172) {
    return `G[${slot - 168}]`;
  }
  return `S[${slot}]`;
}

export function halfStepLabel(h: number): string {
  if (h <= 0) return "w0 (embed)";
  const loop = Math.floor((h - 1) / 2) + 1;
  const sub = (h - 1) % 2;
  return `L${String(loop).padStart(2, "0")}.S${sub}`;
}

export function decodeRd(inst: number): number {
  return (inst >>> 7) & 0x1f;
}

export function decodeRs1(inst: number): number {
  return (inst >>> 15) & 0x1f;
}

export function decodeRs2(inst: number): number {
  return (inst >>> 20) & 0x1f;
}

export function decodeOpcode(inst: number): number {
  return inst & 0x7f;
}

export function hasIntervention(spec: InterventionSpec | null | undefined): boolean {
  if (!spec) return false;
  if (spec.num_loops != null && spec.num_loops !== 12) return true;
  if (spec.head_ablations && spec.head_ablations.length > 0) return true;
  if (spec.slot_interventions && spec.slot_interventions.length > 0) return true;
  return false;
}

export function normalizeDiffCount(v: string[] | number | undefined | null): number {
  if (typeof v === "number") return v;
  if (Array.isArray(v)) return v.length;
  return 0;
}

export function getParityStatus(packet: ProbePacket | null): ParityStatus | null {
  return packet?.header?.parity?.status ?? null;
}

export function formatParityLabel(status: ParityStatus | null): string {
  if (status === "PARITY_EXACT") return "三方一致";
  if (status === "PRECISION_DRIFT") return "精度差异";
  if (status === "SHADOW_MISMATCH") return "Shadow 失配";
  return "未探测";
}
