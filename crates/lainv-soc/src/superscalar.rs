//! Stage 2 (W = 4) Superscalar RV32I Window Protocol, Reference Oracle, and Shadow Verifier.
//!
//! Hardware boundary:
//! - Rust SoC owns the 32x32-bit Register File, 64 KB RAM, UART MMIO, and the execution main loop.
//! - Each cycle, Rust fetches 4 consecutive instructions (`insts[0..4]`) plus pre-window register
//!   values (`rs1_vals[0..4]`, `rs2_vals[0..4]`) and sends a `WindowRequest` to any `WindowBackend`.
//! - The core resolves intra-window RAW forwarding, WAW overrides, x0 suppression, multi-STORE
//!   retirement, LOAD/branch/HALT window termination, and returns a minimal `WindowResponse`:
//!   `alu_out[4]`, `mem_wdata[4]`, `commit[4]`, `rd_we[4]`, `mem_op[4]`, `next_pc`, `halt`.

use serde::{Deserialize, Serialize};

use crate::rv32i::{disassemble, rd_field, rs1_field, rs2_field, step_rv32i, MemOp, StepInput};

pub const WINDOW_WIDTH: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowRequest {
    pub pc_base: u32,
    pub insts: [u32; WINDOW_WIDTH],
    pub rs1_vals: [u32; WINDOW_WIDTH],
    pub rs2_vals: [u32; WINDOW_WIDTH],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowResponse {
    /// Unified 32-bit ALU writeback value OR effective memory address (mutually exclusive in RV32I).
    pub alu_out: [u32; WINDOW_WIDTH],
    /// Forwarded 32-bit store data for committed STORE instructions.
    pub mem_wdata: [u32; WINDOW_WIDTH],
    /// Contiguous retirement prefix: true for lanes 0..k-1, false for squashed/deferred lanes k..3.
    pub commit: [bool; WINDOW_WIDTH],
    /// Register write-enable (already incorporates commit[w] and rd != x0).
    pub rd_we: [bool; WINDOW_WIDTH],
    /// Memory transaction per lane (MemOp::None for uncommitted or non-memory lanes).
    pub mem_op: [MemOp; WINDOW_WIDTH],
    /// Single architectural next PC after the last committed lane in this window.
    pub next_pc: u32,
    /// True iff a committed ECALL/EBREAK halted execution inside this window.
    pub halt: bool,
    // --- Semantic metadata for masked training loss, Shadow diff, and UI visualization ---
    pub alu_out_valid: [bool; WINDOW_WIDTH],
    pub mem_wdata_valid: [bool; WINDOW_WIDTH],
    pub op_kinds: [u8; WINDOW_WIDTH],
    pub has_raw_hazard: [bool; WINDOW_WIDTH],
    /// Ground-truth forwarding source per operand (training-only scoreboard supervision):
    /// 0 = none / regfile, 1 = lane 0, 2 = lane 1, 3 = lane 2.
    pub fwd_rs1: [u8; WINDOW_WIDTH],
    pub fwd_rs2: [u8; WINDOW_WIDTH],
    pub squashed_by_branch: bool,
}

impl Default for WindowResponse {
    fn default() -> Self {
        Self {
            alu_out: [0; WINDOW_WIDTH],
            mem_wdata: [0; WINDOW_WIDTH],
            commit: [false; WINDOW_WIDTH],
            rd_we: [false; WINDOW_WIDTH],
            mem_op: [MemOp::None; WINDOW_WIDTH],
            next_pc: 0,
            halt: false,
            alu_out_valid: [false; WINDOW_WIDTH],
            mem_wdata_valid: [false; WINDOW_WIDTH],
            op_kinds: [0; WINDOW_WIDTH],
            has_raw_hazard: [false; WINDOW_WIDTH],
            fwd_rs1: [0; WINDOW_WIDTH],
            fwd_rs2: [0; WINDOW_WIDTH],
            squashed_by_branch: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowSnapshot {
    pub window_idx: usize,
    pub pc_base: u32,
    pub insts: [u32; WINDOW_WIDTH],
    pub disasms: [String; WINDOW_WIDTH],
    pub commit: [bool; WINDOW_WIDTH],
    pub rd_idx: [u8; WINDOW_WIDTH],
    pub rd_we: [bool; WINDOW_WIDTH],
    pub rd_written: [u32; WINDOW_WIDTH],
    pub mem_op: [u8; WINDOW_WIDTH],
    pub alu_out: [u32; WINDOW_WIDTH],
    pub alu_out_valid: [bool; WINDOW_WIDTH],
    pub mem_wdata: [u32; WINDOW_WIDTH],
    pub mem_wdata_valid: [bool; WINDOW_WIDTH],
    pub mem_rdata: [Option<u32>; WINDOW_WIDTH],
    pub has_raw_hazard: [bool; WINDOW_WIDTH],
    pub squashed_by_branch: bool,
    pub next_pc: u32,
    pub halt: bool,
    pub retired_count: usize,
    pub skipped_on_mismatch: bool,
    pub uart_bytes: Vec<u8>,
    pub shadow_diffs: Vec<String>,
    pub regs_after: [u32; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowMismatch {
    pub window_idx: usize,
    pub pc_base: u32,
    pub insts: [u32; WINDOW_WIDTH],
    pub disasms: [String; WINDOW_WIDTH],
    pub rs1_vals: [u32; WINDOW_WIDTH],
    pub rs2_vals: [u32; WINDOW_WIDTH],
    pub diffs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowRunOutcome {
    pub windows: usize,
    #[serde(default)]
    pub cpu_windows: usize,
    #[serde(default)]
    pub mdu_ops: usize,
    pub retired_insts: usize,
    pub ipc: f64,
    pub halted: bool,
    pub final_pc: u32,
    pub regs: [u32; 32],
    pub uart_output: String,
    pub shadow_mismatches: usize,
    pub first_mismatch: Option<WindowMismatch>,
    pub runtime_error: Option<String>,
}

/// Pluggable superscalar execution backend (Rust reference oracle, PyTorch via PyO3, CUDA, or ONNX).
pub trait WindowBackend {
    fn execute(&mut self, req: &WindowRequest) -> Result<WindowResponse, String>;

    /// Optional minimum signed logit margin from the most recent window (for telemetry).
    fn last_min_margin(&self) -> Option<f32> {
        None
    }
}

/// Built-in Rust reference superscalar backend.
pub struct ReferenceWindowBackend;

impl WindowBackend for ReferenceWindowBackend {
    fn execute(&mut self, req: &WindowRequest) -> Result<WindowResponse, String> {
        step_rv32i_window(req)
    }
}

#[inline]
pub fn inst_reads_rs1(inst: u32) -> bool {
    matches!(inst & 0x7F, 0x67 | 0x63 | 0x03 | 0x23 | 0x13 | 0x33)
}

#[inline]
pub fn inst_reads_rs2(inst: u32) -> bool {
    matches!(inst & 0x7F, 0x63 | 0x23 | 0x33)
}

/// Execute a W=4 superscalar window with intra-window RAW forwarding and exact barrier semantics:
/// - Multiple STOREs can retire in one window (executed in order 0..3 by SoC).
/// - Window commits through lane `w` and terminates immediately on:
///   (1) any LOAD, (2) any taken branch or JAL/JALR, or (3) ECALL/EBREAK.
pub fn step_rv32i_window(req: &WindowRequest) -> Result<WindowResponse, String> {
    let mut resp = WindowResponse::default();
    let mut fwd: [Option<(u32, u8)>; 32] = [None; 32];

    for w in 0..WINDOW_WIDTH {
        let inst = req.insts[w];
        let pc_w = req.pc_base.wrapping_add((w as u32) * 4);
        let r1_idx = rs1_field(inst) as usize;
        let r2_idx = rs2_field(inst) as usize;

        let r1_fwd = if r1_idx != 0 { fwd[r1_idx] } else { None };
        let r2_fwd = if r2_idx != 0 { fwd[r2_idx] } else { None };

        let rs1_eff = if r1_idx == 0 {
            0
        } else {
            r1_fwd.map(|(v, _)| v).unwrap_or(req.rs1_vals[w])
        };
        let rs2_eff = if r2_idx == 0 {
            0
        } else {
            r2_fwd.map(|(v, _)| v).unwrap_or(req.rs2_vals[w])
        };

        let reads_r1 = inst_reads_rs1(inst);
        let reads_r2 = inst_reads_rs2(inst);
        let fwd_src1 = if reads_r1 {
            r1_fwd.map(|(_, src)| src).unwrap_or(0)
        } else {
            0
        };
        let fwd_src2 = if reads_r2 {
            r2_fwd.map(|(_, src)| src).unwrap_or(0)
        } else {
            0
        };
        let raw_hit = fwd_src1 != 0 || fwd_src2 != 0;

        let so = step_rv32i(StepInput {
            inst,
            pc: pc_w,
            rs1_val: rs1_eff,
            rs2_val: rs2_eff,
        })?;

        resp.commit[w] = true;
        resp.rd_we[w] = so.rd_we;
        resp.mem_op[w] = so.mem_op;
        resp.op_kinds[w] = so.op_kind;
        resp.has_raw_hazard[w] = raw_hit;
        resp.fwd_rs1[w] = fwd_src1;
        resp.fwd_rs2[w] = fwd_src2;

        if so.mem_addr_valid {
            resp.alu_out[w] = so.mem_addr;
            resp.alu_out_valid[w] = true;
        } else if so.rd_val_valid {
            resp.alu_out[w] = so.rd_val;
            resp.alu_out_valid[w] = true;
        }

        if so.mem_wdata_valid {
            resp.mem_wdata[w] = so.mem_wdata;
            resp.mem_wdata_valid[w] = true;
        }

        resp.next_pc = so.next_pc;

        if so.halt {
            resp.halt = true;
            break;
        }
        if so.branch_taken {
            resp.squashed_by_branch = w + 1 < WINDOW_WIDTH;
            break;
        }
        if so.mem_op.is_load() {
            break;
        }

        // Forward newly written register value & 1-indexed producer lane (1..=3) to subsequent lanes
        if so.rd_we && so.rd_idx != 0 {
            fwd[so.rd_idx as usize] = Some((so.rd_val, (w + 1) as u8));
        }
    }

    Ok(resp)
}

/// Exact Rust-side Shadow diff between predicted `WindowResponse` and reference `step_rv32i_window`.
pub fn diff_window_response(
    pred: &WindowResponse,
    ref_out: &WindowResponse,
) -> Vec<String> {
    let mut diffs = Vec::new();
    if pred.next_pc != ref_out.next_pc {
        diffs.push(format!(
            "next_pc: pred=0x{:08x} ref=0x{:08x}",
            pred.next_pc, ref_out.next_pc
        ));
    }
    if pred.halt != ref_out.halt {
        diffs.push(format!("halt: pred={} ref={}", pred.halt, ref_out.halt));
    }
    for w in 0..WINDOW_WIDTH {
        if pred.commit[w] != ref_out.commit[w] {
            diffs.push(format!(
                "lane[{w}].commit: pred={} ref={}",
                pred.commit[w], ref_out.commit[w]
            ));
        }
        if pred.rd_we[w] != ref_out.rd_we[w] {
            diffs.push(format!(
                "lane[{w}].rd_we: pred={} ref={}",
                pred.rd_we[w], ref_out.rd_we[w]
            ));
        }
        if pred.mem_op[w] != ref_out.mem_op[w] {
            diffs.push(format!(
                "lane[{w}].mem_op: pred={:?} ref={:?}",
                pred.mem_op[w], ref_out.mem_op[w]
            ));
        }
        if ref_out.alu_out_valid[w] && pred.alu_out[w] != ref_out.alu_out[w] {
            diffs.push(format!(
                "lane[{w}].alu_out: pred=0x{:08x} ref=0x{:08x}",
                pred.alu_out[w], ref_out.alu_out[w]
            ));
        }
        if ref_out.mem_wdata_valid[w] && pred.mem_wdata[w] != ref_out.mem_wdata[w] {
            diffs.push(format!(
                "lane[{w}].mem_wdata: pred=0x{:08x} ref=0x{:08x}",
                pred.mem_wdata[w], ref_out.mem_wdata[w]
            ));
        }
    }
    diffs
}

pub fn disassemble_window(req: &WindowRequest) -> [String; WINDOW_WIDTH] {
    [
        disassemble(req.insts[0], req.pc_base),
        disassemble(req.insts[1], req.pc_base.wrapping_add(4)),
        disassemble(req.insts[2], req.pc_base.wrapping_add(8)),
        disassemble(req.insts[3], req.pc_base.wrapping_add(12)),
    ]
}

#[inline]
pub fn window_rd_indices(req: &WindowRequest) -> [u8; WINDOW_WIDTH] {
    [
        rd_field(req.insts[0]),
        rd_field(req.insts[1]),
        rd_field(req.insts[2]),
        rd_field(req.insts[3]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc_i(imm: i32, rs1: u32, f3: u32, rd: u32, op: u32) -> u32 {
        (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
    }
    fn enc_r(f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32) -> u32 {
        (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33
    }
    fn enc_s(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
        let u = imm as u32;
        (((u >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 0x1F) << 7) | 0x23
    }
    fn enc_b(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
        let u = (imm as u32) & !1;
        (((u >> 12) & 1) << 31)
            | (((u >> 5) & 0x3F) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (f3 << 12)
            | (((u >> 1) & 0xF) << 8)
            | (((u >> 11) & 1) << 7)
            | 0x63
    }

    #[test]
    fn test_raw_forwarding_store_and_branch_squash() {
        // 0: addi x11, x10, 5        (x11 = 10 + 5 = 15)
        // 1: sw   x11, -4(x2)        (addr = 0xFF00 - 4 = 0xFEFC, wdata = 15!)
        // 2: blt  x10, x11, +32      (10 < 15 -> TAKEN! target = 0x108 + 32 = 0x128)
        // 3: addi x12, x0, 999       (SQUASHED!)
        let req = WindowRequest {
            pc_base: 0x100,
            insts: [
                enc_i(5, 10, 0, 11, 0x13),
                enc_s(-4, 11, 2, 2),
                enc_b(32, 11, 10, 4),
                enc_i(999, 0, 0, 12, 0x13),
            ],
            rs1_vals: [10, 0xFF00, 10, 0],
            rs2_vals: [0, 0, 0, 0], // stale x11 == 0 before window!
        };
        let out = step_rv32i_window(&req).unwrap();
        assert_eq!(out.commit, [true, true, true, false]);
        assert_eq!(out.rd_we, [true, false, false, false]);
        assert_eq!(out.alu_out[0], 15);
        assert_eq!(out.alu_out[1], 0xFEFC);
        assert_eq!(out.mem_wdata[1], 15);
        assert_eq!(out.mem_op[1], MemOp::Sw);
        assert!(out.has_raw_hazard[1]);
        assert!(out.has_raw_hazard[2]);
        assert!(out.squashed_by_branch);
        assert_eq!(out.next_pc, 0x128);
        assert!(!out.halt);
    }

    #[test]
    fn test_waw_override_and_x0_non_forwarding() {
        // 0: addi x0, x1, 99  (must NOT forward 99 into x0!)
        // 1: addi x5, x0, 7   (x5 = 0 + 7 = 7)
        // 2: addi x5, x5, 10  (WAW override: x5 = 17)
        // 3: add  x6, x5, x0  (must read latest x5=17 and x0=0 -> 17)
        let req = WindowRequest {
            pc_base: 0x200,
            insts: [
                enc_i(99, 1, 0, 0, 0x13),
                enc_i(7, 0, 0, 5, 0x13),
                enc_i(10, 5, 0, 5, 0x13),
                enc_r(0, 0, 5, 0, 6),
            ],
            rs1_vals: [1, 0, 999, 999],
            rs2_vals: [0, 0, 0, 0],
        };
        let out = step_rv32i_window(&req).unwrap();
        assert_eq!(out.commit, [true, true, true, true]);
        assert_eq!(out.rd_we, [false, true, true, true]);
        assert_eq!(out.alu_out[1], 7);
        assert_eq!(out.alu_out[2], 17);
        assert_eq!(out.alu_out[3], 17);
        assert_eq!(out.next_pc, 0x210);
    }

    #[test]
    fn test_load_barrier_terminates_window() {
        // 0: addi x2, x2, -16
        // 1: lw   x10, 0(x2)   (LOAD barrier! commits 0 and 1, defers 2 and 3)
        // 2: addi x11, x10, 1
        // 3: 0x0000_0000       (invalid word in deferred slot must not fail!)
        let req = WindowRequest {
            pc_base: 0x300,
            insts: [
                enc_i(-16, 2, 0, 2, 0x13),
                enc_i(0, 2, 2, 10, 0x03),
                enc_i(1, 10, 0, 11, 0x13),
                0x0000_0000,
            ],
            rs1_vals: [0x1000, 0x1000, 0, 0],
            rs2_vals: [0, 0, 0, 0],
        };
        let out = step_rv32i_window(&req).unwrap();
        assert_eq!(out.commit, [true, true, false, false]);
        assert_eq!(out.alu_out[0], 0x0FF0);
        assert_eq!(out.alu_out[1], 0x0FF0);
        assert_eq!(out.mem_op[1], MemOp::Lw);
        assert_eq!(out.next_pc, 0x308);
    }
}
