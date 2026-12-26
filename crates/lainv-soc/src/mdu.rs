//! RV32M Hardware Multiply/Divide Extension:
//! - Exact RISC-V M-extension oracle for all 8 instructions (MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU)
//! - Exact 18-cycle Radix-4 state machine (1 INIT + 16 STEP + 1 FINAL) for the independent Neural MDU (`LainVMduCore`)
//! - Adversarial single-step training batch generator with mid-step Radix-2 auxiliary supervision targets.

use serde::{Deserialize, Serialize};

use crate::rv32i::{rd_field, reg_name, rs1_field, rs2_field};

pub const MDU_RADIX4_STEPS: usize = 16;
pub const MDU_TOTAL_CYCLES: usize = 1 + MDU_RADIX4_STEPS + 1; // INIT(1) + STEP(16) + FINAL(1) = 18

pub const MDU_PHASE_INIT: u8 = 0;
pub const MDU_PHASE_STEP: u8 = 1;
pub const MDU_PHASE_FINAL: u8 = 2;

pub const MDU_FLAG_NEG_OUT: u8 = 1 << 0;
pub const MDU_FLAG_SPECIAL_DONE: u8 = 1 << 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MduOp {
    Mul = 0,
    Mulh = 1,
    Mulhsu = 2,
    Mulhu = 3,
    Div = 4,
    Divu = 5,
    Rem = 6,
    Remu = 7,
}

pub const ALL_MDU_OPS: [MduOp; 8] = [
    MduOp::Mul,
    MduOp::Mulh,
    MduOp::Mulhsu,
    MduOp::Mulhu,
    MduOp::Div,
    MduOp::Divu,
    MduOp::Rem,
    MduOp::Remu,
];

impl MduOp {
    #[inline]
    pub fn from_funct3(f3: u8) -> Option<Self> {
        match f3 {
            0 => Some(Self::Mul),
            1 => Some(Self::Mulh),
            2 => Some(Self::Mulhsu),
            3 => Some(Self::Mulhu),
            4 => Some(Self::Div),
            5 => Some(Self::Divu),
            6 => Some(Self::Rem),
            7 => Some(Self::Remu),
            _ => None,
        }
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Self::Mul => "mul",
            Self::Mulh => "mulh",
            Self::Mulhsu => "mulhsu",
            Self::Mulhu => "mulhu",
            Self::Div => "div",
            Self::Divu => "divu",
            Self::Rem => "rem",
            Self::Remu => "remu",
        }
    }

    #[inline]
    pub fn is_div_or_rem(self) -> bool {
        (self as u8) >= 4
    }

    #[inline]
    pub fn selects_hi_or_rem(self) -> bool {
        matches!(self, Self::Mulh | Self::Mulhsu | Self::Mulhu | Self::Rem | Self::Remu)
    }
}

/// True iff `inst` is one of the 8 standard RV32M R-type instructions (`opcode=0x33, funct7=0x01`).
#[inline]
pub fn is_rv32m_inst(inst: u32) -> bool {
    (inst & 0x7F) == 0x33 && ((inst >> 25) & 0x7F) == 0x01
}

/// Decode RV32M opcode from raw 32-bit instruction word.
#[inline]
pub fn decode_rv32m(inst: u32) -> Option<MduOp> {
    if !is_rv32m_inst(inst) {
        return None;
    }
    MduOp::from_funct3(((inst >> 12) & 0x07) as u8)
}

pub fn disassemble_rv32m(inst: u32) -> Option<String> {
    let op = decode_rv32m(inst)?;
    let rd = reg_name(rd_field(inst));
    let rs1 = reg_name(rs1_field(inst));
    let rs2 = reg_name(rs2_field(inst));
    Some(format!("{} {rd}, {rs1}, {rs2}", op.name()))
}

/// Exact architectural RISC-V RV32M specification oracle.
#[inline]
pub fn eval_rv32m_exact(op: MduOp, rs1: u32, rs2: u32) -> u32 {
    match op {
        MduOp::Mul => rs1.wrapping_mul(rs2),
        MduOp::Mulh => {
            let prod = (rs1 as i32 as i64).wrapping_mul(rs2 as i32 as i64);
            ((prod as u64) >> 32) as u32
        }
        MduOp::Mulhsu => {
            let prod = (rs1 as i32 as i128) * (rs2 as u32 as i128);
            ((prod as u128) >> 32) as u32
        }
        MduOp::Mulhu => {
            let prod = (rs1 as u64).wrapping_mul(rs2 as u64);
            (prod >> 32) as u32
        }
        MduOp::Div => {
            if rs2 == 0 {
                0xFFFF_FFFF
            } else if rs1 == 0x8000_0000 && rs2 == 0xFFFF_FFFF {
                0x8000_0000
            } else {
                ((rs1 as i32).wrapping_div(rs2 as i32)) as u32
            }
        }
        MduOp::Divu => {
            if rs2 == 0 {
                0xFFFF_FFFF
            } else {
                rs1 / rs2
            }
        }
        MduOp::Rem => {
            if rs2 == 0 {
                rs1
            } else if rs1 == 0x8000_0000 && rs2 == 0xFFFF_FFFF {
                0
            } else {
                ((rs1 as i32).wrapping_rem(rs2 as i32)) as u32
            }
        }
        MduOp::Remu => {
            if rs2 == 0 {
                rs1
            } else {
                rs1 % rs2
            }
        }
    }
}

/// Uniform input state for one cycle of the Radix-4 Neural MDU (`INIT`, `STEP`, or `FINAL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MduStepInput {
    pub phase: u8,
    pub funct3: u8,
    pub acc_hi: u32,
    pub acc_lo: u32,
    pub operand_b: u32,
    pub flags: u8,
}

/// Output state & auxiliary mid-step supervision targets for one cycle of the Radix-4 Neural MDU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MduStepOutput {
    pub next_acc_hi: u32,
    pub next_acc_lo: u32,
    pub next_operand_b: u32,
    pub next_flags: u8,
    /// Mid-step (after 1st Radix-2 sub-step) auxiliary target for training-only supervision at T/2.
    pub mid_acc_hi: u32,
    pub mid_bit: u8,
    pub mid_valid: bool,
    pub acc_hi_valid: bool,
    pub operand_b_valid: bool,
    pub flags_valid: bool,
}

#[inline]
fn mul_rad2_substep(acc_hi: u32, q_bit: u32, b: u32) -> (u32, u8) {
    let sum = (acc_hi as u64) + if q_bit != 0 { b as u64 } else { 0 };
    ((sum >> 1) as u32, (sum & 1) as u8)
}

#[inline]
fn div_rad2_substep(acc_hi: u32, top_bit: u32, b: u32) -> (u32, u8) {
    let r = ((acc_hi as u64) << 1) | ((top_bit & 1) as u64);
    let d = b as u64;
    if r >= d {
        ((r - d) as u32, 1)
    } else {
        (r as u32, 0)
    }
}

/// Exact single-cycle Radix-4 MDU state transition (`INIT`, `STEP`, or `FINAL`).
pub fn step_mdu_radix4(inp: MduStepInput) -> MduStepOutput {
    let op = MduOp::from_funct3(inp.funct3 & 0x07).expect("funct3 masked to 0..=7");
    match inp.phase {
        MDU_PHASE_INIT => {
            let rs1 = inp.acc_lo;
            let rs2 = inp.operand_b;
            let is_div = op.is_div_or_rem();
            let hi_or_rem = op.selects_hi_or_rem();

            // RISC-V division-by-zero and signed-overflow special cases
            if is_div && rs2 == 0 {
                let (h, l) = if hi_or_rem {
                    (rs1, 0)
                } else {
                    (0, 0xFFFF_FFFF)
                };
                return MduStepOutput {
                    next_acc_hi: h,
                    next_acc_lo: l,
                    next_operand_b: 0,
                    next_flags: MDU_FLAG_SPECIAL_DONE,
                    mid_acc_hi: 0,
                    mid_bit: 0,
                    mid_valid: false,
                    acc_hi_valid: true,
                    operand_b_valid: true,
                    flags_valid: true,
                };
            }
            if matches!(op, MduOp::Div | MduOp::Rem) && rs1 == 0x8000_0000 && rs2 == 0xFFFF_FFFF {
                let (h, l) = if hi_or_rem { (0, 0) } else { (0, 0x8000_0000) };
                return MduStepOutput {
                    next_acc_hi: h,
                    next_acc_lo: l,
                    next_operand_b: 1,
                    next_flags: MDU_FLAG_SPECIAL_DONE,
                    mid_acc_hi: 0,
                    mid_bit: 0,
                    mid_valid: false,
                    acc_hi_valid: true,
                    operand_b_valid: true,
                    flags_valid: true,
                };
            }

            let sign_a = (rs1 >> 31) != 0;
            let sign_b = (rs2 >> 31) != 0;
            let (norm_a, norm_b, neg_out) = match op {
                MduOp::Mul | MduOp::Mulhu | MduOp::Divu | MduOp::Remu => (false, false, false),
                MduOp::Mulh | MduOp::Div => (sign_a, sign_b, sign_a ^ sign_b),
                MduOp::Mulhsu => (sign_a, false, sign_a),
                MduOp::Rem => (sign_a, sign_b, sign_a), // RISC-V REM takes dividend sign only!
            };
            let abs_a = if norm_a { 0u32.wrapping_sub(rs1) } else { rs1 };
            let abs_b = if norm_b { 0u32.wrapping_sub(rs2) } else { rs2 };
            let flags = if neg_out { MDU_FLAG_NEG_OUT } else { 0 };

            MduStepOutput {
                next_acc_hi: 0,
                next_acc_lo: abs_a,
                next_operand_b: abs_b,
                next_flags: flags,
                mid_acc_hi: 0,
                mid_bit: 0,
                mid_valid: false,
                acc_hi_valid: true,
                operand_b_valid: true,
                flags_valid: true,
            }
        }
        MDU_PHASE_STEP => {
            if (inp.flags & MDU_FLAG_SPECIAL_DONE) != 0 {
                return MduStepOutput {
                    next_acc_hi: inp.acc_hi,
                    next_acc_lo: inp.acc_lo,
                    next_operand_b: inp.operand_b,
                    next_flags: inp.flags,
                    mid_acc_hi: inp.acc_hi,
                    mid_bit: 0,
                    mid_valid: true,
                    acc_hi_valid: true,
                    operand_b_valid: false,
                    flags_valid: false,
                };
            }
            if !op.is_div_or_rem() {
                // Radix-4 unsigned shift-add multiply decomposed into 2 cascaded Radix-2 sub-steps:
                // Algebraically identical to `sum = acc_hi + (acc_lo & 3) * B; acc_hi' = sum >> 2`.
                let q0 = inp.acc_lo & 1;
                let q1 = (inp.acc_lo >> 1) & 1;
                let (h1, b0) = mul_rad2_substep(inp.acc_hi, q0, inp.operand_b);
                let (h2, b1) = mul_rad2_substep(h1, q1, inp.operand_b);
                let next_lo = (inp.acc_lo >> 2) | ((b0 as u32) << 30) | ((b1 as u32) << 31);
                MduStepOutput {
                    next_acc_hi: h2,
                    next_acc_lo: next_lo,
                    next_operand_b: inp.operand_b,
                    next_flags: inp.flags,
                    mid_acc_hi: h1,
                    mid_bit: b0,
                    mid_valid: true,
                    acc_hi_valid: true,
                    operand_b_valid: false,
                    flags_valid: false,
                }
            } else {
                // Radix-4 unsigned restoring divide decomposed into 2 cascaded Radix-2 sub-steps:
                let top0 = (inp.acc_lo >> 31) & 1;
                let top1 = (inp.acc_lo >> 30) & 1;
                let (h1, q0) = div_rad2_substep(inp.acc_hi, top0, inp.operand_b);
                let (h2, q1) = div_rad2_substep(h1, top1, inp.operand_b);
                let next_lo = (inp.acc_lo << 2) | ((q0 as u32) << 1) | (q1 as u32);
                MduStepOutput {
                    next_acc_hi: h2,
                    next_acc_lo: next_lo,
                    next_operand_b: inp.operand_b,
                    next_flags: inp.flags,
                    mid_acc_hi: h1,
                    mid_bit: q0,
                    mid_valid: true,
                    acc_hi_valid: true,
                    operand_b_valid: false,
                    flags_valid: false,
                }
            }
        }
        _ => {
            // MDU_PHASE_FINAL: conditional sign restoration + hi/lo mux -> result in next_acc_lo
            let neg_out = (inp.flags & MDU_FLAG_NEG_OUT) != 0;
            let result = match op {
                MduOp::Mul => inp.acc_lo,
                MduOp::Mulhu => inp.acc_hi,
                MduOp::Mulh | MduOp::Mulhsu => {
                    if neg_out {
                        let carry = u32::from(inp.acc_lo == 0);
                        (!inp.acc_hi).wrapping_add(carry)
                    } else {
                        inp.acc_hi
                    }
                }
                MduOp::Divu => inp.acc_lo,
                MduOp::Div => {
                    if neg_out {
                        0u32.wrapping_sub(inp.acc_lo)
                    } else {
                        inp.acc_lo
                    }
                }
                MduOp::Remu => inp.acc_hi,
                MduOp::Rem => {
                    if neg_out {
                        0u32.wrapping_sub(inp.acc_hi)
                    } else {
                        inp.acc_hi
                    }
                }
            };
            MduStepOutput {
                next_acc_hi: 0,
                next_acc_lo: result,
                next_operand_b: inp.operand_b,
                next_flags: inp.flags,
                mid_acc_hi: 0,
                mid_bit: 0,
                mid_valid: false,
                acc_hi_valid: false,
                operand_b_valid: false,
                flags_valid: false,
            }
        }
    }
}

/// Snapshot of one MDU micro-cycle for UI visualization & step-by-step interpretability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MduCycleSnapshot {
    pub cycle: u8,
    pub phase: u8,
    pub acc_hi: u32,
    pub acc_lo: u32,
    pub operand_b: u32,
    pub flags: u8,
}

/// Execute a complete 18-cycle Radix-4 MDU operation using the Rust reference state machine.
pub fn run_mdu_radix4_reference(
    funct3: u8,
    rs1: u32,
    rs2: u32,
    record_cycles: bool,
) -> (u32, Vec<MduCycleSnapshot>) {
    let mut trace = if record_cycles {
        Vec::with_capacity(MDU_TOTAL_CYCLES)
    } else {
        Vec::new()
    };

    // Cycle 0: INIT
    let init_out = step_mdu_radix4(MduStepInput {
        phase: MDU_PHASE_INIT,
        funct3,
        acc_hi: 0,
        acc_lo: rs1,
        operand_b: rs2,
        flags: 0,
    });
    let mut acc_hi = init_out.next_acc_hi;
    let mut acc_lo = init_out.next_acc_lo;
    let op_b = init_out.next_operand_b;
    let flags = init_out.next_flags;
    if record_cycles {
        trace.push(MduCycleSnapshot {
            cycle: 0,
            phase: MDU_PHASE_INIT,
            acc_hi,
            acc_lo,
            operand_b: op_b,
            flags,
        });
    }

    // Cycles 1..=16: 16 Radix-4 STEPs
    for s in 0..MDU_RADIX4_STEPS {
        let out = step_mdu_radix4(MduStepInput {
            phase: MDU_PHASE_STEP,
            funct3,
            acc_hi,
            acc_lo,
            operand_b: op_b,
            flags,
        });
        acc_hi = out.next_acc_hi;
        acc_lo = out.next_acc_lo;
        if record_cycles {
            trace.push(MduCycleSnapshot {
                cycle: (s + 1) as u8,
                phase: MDU_PHASE_STEP,
                acc_hi,
                acc_lo,
                operand_b: op_b,
                flags,
            });
        }
    }

    // Cycle 17: FINAL
    let fin = step_mdu_radix4(MduStepInput {
        phase: MDU_PHASE_FINAL,
        funct3,
        acc_hi,
        acc_lo,
        operand_b: op_b,
        flags,
    });
    if record_cycles {
        trace.push(MduCycleSnapshot {
            cycle: (MDU_RADIX4_STEPS + 1) as u8,
            phase: MDU_PHASE_FINAL,
            acc_hi: 0,
            acc_lo: fin.next_acc_lo,
            operand_b: op_b,
            flags,
        });
    }
    (fin.next_acc_lo, trace)
}

/// Pluggable execution backend for RV32M instructions (Rust reference or Neural `LainVMduCore`).
pub trait MduBackend {
    fn execute_mdu(&mut self, funct3: u8, rs1: u32, rs2: u32) -> Result<u32, String>;
}

pub struct ReferenceMduBackend;

impl MduBackend for ReferenceMduBackend {
    fn execute_mdu(&mut self, funct3: u8, rs1: u32, rs2: u32) -> Result<u32, String> {
        let op = MduOp::from_funct3(funct3)
            .ok_or_else(|| format!("invalid RV32M funct3={funct3}"))?;
        Ok(eval_rv32m_exact(op, rs1, rs2))
    }
}

// =============================================================================
// Adversarial Single-Step Training Batch Generator for `LainVMduCore`
// =============================================================================

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn range_u32(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
}

fn sample_interesting_operand(rng: &mut Rng) -> u32 {
    match rng.range_u32(10) {
        0 => {
            const C: [u32; 14] = [
                0,
                1,
                2,
                3,
                10,
                0xFFFF_FFFF,
                0xFFFF_FFFE,
                0x7FFF_FFFF,
                0x8000_0000,
                0x8000_0001,
                0x7FFF_FFFE,
                0x0000_FFFF,
                0xFFFF_0000,
                0x4000_0000,
            ];
            C[rng.range_u32(C.len() as u32) as usize]
        }
        1 => {
            // Long carry/borrow run of 1s
            let lo = rng.range_u32(20);
            let len = 4 + rng.range_u32(32 - lo - 3);
            let mask = if len >= 32 {
                u32::MAX
            } else {
                ((1u32 << len) - 1) << lo
            };
            (rng.next_u32() & !mask) | mask
        }
        2 => rng.range_u32(1024),
        3 => (-(1 + (rng.range_u32(1024) as i32))) as u32,
        4 => {
            // Power of 2 +/- {0, 1}
            let k = rng.range_u32(32);
            let base = 1u32 << k;
            match rng.range_u32(3) {
                0 => base,
                1 => base.wrapping_sub(1),
                _ => base.wrapping_add(1),
            }
        }
        5 => {
            // High-bit divisor / operand >= 2^31
            0x8000_0000 | rng.next_u32()
        }
        6 => rng.next_u32() >> (1 + rng.range_u32(24)),
        _ => rng.next_u32(),
    }
}

fn sample_adversarial_pair(rng: &mut Rng, op: MduOp) -> (u32, u32) {
    match rng.range_u32(10) {
        0 => {
            // Boundary & spec edge cases: div-by-zero, INT_MIN / -1, zero low-word MULH carry!
            if op.is_div_or_rem() {
                match rng.range_u32(4) {
                    0 => (sample_interesting_operand(rng), 0), // div/rem by zero
                    1 => (0x8000_0000, 0xFFFF_FFFF),           // signed overflow INT_MIN / -1
                    2 => (0, sample_interesting_operand(rng)),
                    _ => (sample_interesting_operand(rng), if rng.range_u32(2) == 0 { 1 } else { 0xFFFF_FFFF }),
                }
            } else {
                // Exact multiple of 2^32 so acc_lo == 0 triggers +1 carry in FINAL for MULH/MULHSU!
                let s = 1 + rng.range_u32(31);
                let a_mag = (1 + rng.range_u32(1023)) << s;
                let b_mag = (1 + rng.range_u32(1023)) << (32 - s);
                let a = if rng.range_u32(2) == 0 { 0u32.wrapping_sub(a_mag) } else { a_mag };
                let b = if rng.range_u32(2) == 0 { 0u32.wrapping_sub(b_mag) } else { b_mag };
                (a, b)
            }
        }
        1 | 2 if op.is_div_or_rem() => {
            // Exact quotient boundary: N = q * D + {-1, 0, +1, D-1} (tests R == D-1 vs R == D!)
            let d_bits = 1 + rng.range_u32(31);
            let d = ((rng.next_u32() & ((1u32 << d_bits).wrapping_sub(1))) | 1).max(1);
            let max_q = (u32::MAX / d).max(1);
            let q = 1 + (rng.next_u32() % max_q);
            let prod = q.wrapping_mul(d);
            let n_mag = match rng.range_u32(4) {
                0 => prod,
                1 => prod.wrapping_sub(1),
                2 => prod.saturating_add(1),
                _ => prod.saturating_add(d - 1),
            };
            let signed = matches!(op, MduOp::Div | MduOp::Rem);
            let a = if signed && rng.range_u32(2) == 0 {
                0u32.wrapping_sub(n_mag & 0x7FFF_FFFF)
            } else {
                n_mag
            };
            let b = if signed && rng.range_u32(2) == 0 {
                0u32.wrapping_sub((d & 0x7FFF_FFFF).max(1))
            } else {
                d
            };
            (a, b)
        }
        3 if op.is_div_or_rem() => {
            // High-bit divisor (D >= 2^31) vs high-bit dividend (forces 33-bit r >= D check!)
            let a = 0x8000_0000 | rng.next_u32();
            let b = 0x8000_0000 | rng.next_u32();
            (a, b)
        }
        4 => {
            // Near-equal pair (a, a +/- small)
            let a = sample_interesting_operand(rng);
            let delta = (rng.range_u32(9) as i32) - 4;
            (a, a.wrapping_add(delta as u32))
        }
        _ => (sample_interesting_operand(rng), sample_interesting_operand(rng)),
    }
}

/// Training batch of single-cycle Radix-4 MDU state transitions.
pub struct MduTrainingBatch {
    pub phase: Vec<u8>,
    pub funct3: Vec<u8>,
    pub acc_hi: Vec<u32>,
    pub acc_lo: Vec<u32>,
    pub operand_b: Vec<u32>,
    pub flags: Vec<u8>,
    pub next_acc_hi: Vec<u32>,
    pub next_acc_lo: Vec<u32>,
    pub next_operand_b: Vec<u32>,
    pub next_flags: Vec<u8>,
    pub mid_acc_hi: Vec<u32>,
    pub mid_bit: Vec<u8>,
    pub mid_valid: Vec<u8>,
    pub acc_hi_valid: Vec<u8>,
    pub operand_b_valid: Vec<u8>,
    pub flags_valid: Vec<u8>,
}

/// Generate `count` single-step Radix-4 MDU transitions across all 8 RV32M ops and all 3 phases.
/// Includes both unrolled trajectory states (steps 0..16) AND direct random-state STEP transitions
/// (for arbitrary carry/borrow stress in `acc_hi < operand_b` and full 32-bit multiply sums).
pub fn generate_mdu_batch(count: usize, seed: u64, balanced_ops: bool) -> MduTrainingBatch {
    let mut rng = Rng::new(seed);
    let mut b = MduTrainingBatch {
        phase: Vec::with_capacity(count),
        funct3: Vec::with_capacity(count),
        acc_hi: Vec::with_capacity(count),
        acc_lo: Vec::with_capacity(count),
        operand_b: Vec::with_capacity(count),
        flags: Vec::with_capacity(count),
        next_acc_hi: Vec::with_capacity(count),
        next_acc_lo: Vec::with_capacity(count),
        next_operand_b: Vec::with_capacity(count),
        next_flags: Vec::with_capacity(count),
        mid_acc_hi: Vec::with_capacity(count),
        mid_bit: Vec::with_capacity(count),
        mid_valid: Vec::with_capacity(count),
        acc_hi_valid: Vec::with_capacity(count),
        operand_b_valid: Vec::with_capacity(count),
        flags_valid: Vec::with_capacity(count),
    };

    for i in 0..count {
        let funct3 = if balanced_ops {
            (i % 8) as u8
        } else {
            rng.range_u32(8) as u8
        };
        let op = MduOp::from_funct3(funct3).unwrap();

        // Phase mix: ~14% INIT, ~72% STEP (52% real unrolled trajectory + 20% direct adversarial state), ~14% FINAL
        let roll = if balanced_ops {
            // Deterministic stratified phase coverage for validation
            match (i / 8) % 10 {
                0 | 1 => 0,     // 20% INIT
                2 | 3 => 95,    // 20% FINAL
                _ => 50,        // 60% STEP
            }
        } else {
            rng.range_u32(100)
        };

        let inp = if roll < 14 {
            // INIT
            let (rs1, rs2) = sample_adversarial_pair(&mut rng, op);
            MduStepInput {
                phase: MDU_PHASE_INIT,
                funct3,
                acc_hi: 0,
                acc_lo: rs1,
                operand_b: rs2,
                flags: 0,
            }
        } else if roll >= 86 {
            // FINAL: 75% real unrolled 16-step states + 25% direct adversarial one-hot near-zero acc_lo
            // (eliminates false acc_lo==0 carry trigger on 1-bit-set products like 0x0000_0004 in MULH/MULHSU!)
            if !balanced_ops && rng.range_u32(4) == 0 {
                let h = sample_interesting_operand(&mut rng);
                let l = match rng.range_u32(4) {
                    0 => 0,                                  // exact acc_lo == 0 -> carry = 1!
                    1 => 1u32 << rng.range_u32(32),          // single 1-bit (one-hot) -> carry = 0!
                    2 => (1u32 << rng.range_u32(32)) | (1u32 << rng.range_u32(32)), // 2-bit -> carry = 0!
                    _ => sample_interesting_operand(&mut rng),
                };
                let op_b = sample_interesting_operand(&mut rng);
                let fl = match op {
                    MduOp::Mulh | MduOp::Mulhsu | MduOp::Div | MduOp::Rem => {
                        if rng.range_u32(4) == 0 { 0 } else { MDU_FLAG_NEG_OUT }
                    }
                    _ => 0,
                };
                MduStepInput {
                    phase: MDU_PHASE_FINAL,
                    funct3,
                    acc_hi: h,
                    acc_lo: l,
                    operand_b: op_b,
                    flags: fl,
                }
            } else {
                let (rs1, rs2) = sample_adversarial_pair(&mut rng, op);
                let init = step_mdu_radix4(MduStepInput {
                    phase: MDU_PHASE_INIT,
                    funct3,
                    acc_hi: 0,
                    acc_lo: rs1,
                    operand_b: rs2,
                    flags: 0,
                });
                let mut h = init.next_acc_hi;
                let mut l = init.next_acc_lo;
                let op_b = init.next_operand_b;
                let fl = init.next_flags;
                for _ in 0..MDU_RADIX4_STEPS {
                    let st = step_mdu_radix4(MduStepInput {
                        phase: MDU_PHASE_STEP,
                        funct3,
                        acc_hi: h,
                        acc_lo: l,
                        operand_b: op_b,
                        flags: fl,
                    });
                    h = st.next_acc_hi;
                    l = st.next_acc_lo;
                }
                MduStepInput {
                    phase: MDU_PHASE_FINAL,
                    funct3,
                    acc_hi: h,
                    acc_lo: l,
                    operand_b: op_b,
                    flags: fl,
                }
            }
        } else if !balanced_ops && roll < 34 {
            // Direct adversarial STEP state (hits maximal carry chains & R == D-1 / R == D directly!)
            if !op.is_div_or_rem() {
                let acc_hi = sample_interesting_operand(&mut rng);
                let acc_lo = sample_interesting_operand(&mut rng);
                let op_b = sample_interesting_operand(&mut rng);
                let fl = if rng.range_u32(2) == 0 { MDU_FLAG_NEG_OUT } else { 0 };
                MduStepInput {
                    phase: MDU_PHASE_STEP,
                    funct3,
                    acc_hi,
                    acc_lo,
                    operand_b: op_b,
                    flags: fl,
                }
            } else {
                // Valid division invariant: acc_hi < op_b (with op_b >= 1)
                let op_b = sample_interesting_operand(&mut rng).max(1);
                let acc_hi = match rng.range_u32(4) {
                    0 => op_b - 1, // maximum remainder before shift -> guaranteed borrow boundary!
                    1 => op_b >> 1, // shifts right onto exact R == op_b or op_b - 1!
                    2 => (op_b >> 1).saturating_sub(1),
                    _ => rng.next_u32() % op_b,
                };
                let acc_lo = sample_interesting_operand(&mut rng);
                let fl = if rng.range_u32(16) == 0 {
                    MDU_FLAG_SPECIAL_DONE
                } else if rng.range_u32(2) == 0 {
                    MDU_FLAG_NEG_OUT
                } else {
                    0
                };
                MduStepInput {
                    phase: MDU_PHASE_STEP,
                    funct3,
                    acc_hi,
                    acc_lo,
                    operand_b: op_b,
                    flags: fl,
                }
            }
        } else {
            // Real unrolled STEP at a uniformly random step index t in 0..16
            let (rs1, rs2) = sample_adversarial_pair(&mut rng, op);
            let init = step_mdu_radix4(MduStepInput {
                phase: MDU_PHASE_INIT,
                funct3,
                acc_hi: 0,
                acc_lo: rs1,
                operand_b: rs2,
                flags: 0,
            });
            let mut h = init.next_acc_hi;
            let mut l = init.next_acc_lo;
            let op_b = init.next_operand_b;
            let fl = init.next_flags;
            let target_t = rng.range_u32(MDU_RADIX4_STEPS as u32) as usize;
            for _ in 0..target_t {
                let st = step_mdu_radix4(MduStepInput {
                    phase: MDU_PHASE_STEP,
                    funct3,
                    acc_hi: h,
                    acc_lo: l,
                    operand_b: op_b,
                    flags: fl,
                });
                h = st.next_acc_hi;
                l = st.next_acc_lo;
            }
            MduStepInput {
                phase: MDU_PHASE_STEP,
                funct3,
                acc_hi: h,
                acc_lo: l,
                operand_b: op_b,
                flags: fl,
            }
        };

        let out = step_mdu_radix4(inp);
        b.phase.push(inp.phase);
        b.funct3.push(inp.funct3);
        b.acc_hi.push(inp.acc_hi);
        b.acc_lo.push(inp.acc_lo);
        b.operand_b.push(inp.operand_b);
        b.flags.push(inp.flags);
        b.next_acc_hi.push(out.next_acc_hi);
        b.next_acc_lo.push(out.next_acc_lo);
        b.next_operand_b.push(out.next_operand_b);
        b.next_flags.push(out.next_flags);
        b.mid_acc_hi.push(out.mid_acc_hi);
        b.mid_bit.push(out.mid_bit);
        b.mid_valid.push(u8::from(out.mid_valid));
        b.acc_hi_valid.push(u8::from(out.acc_hi_valid));
        b.operand_b_valid.push(u8::from(out.operand_b_valid));
        b.flags_valid.push(u8::from(out.flags_valid));
    }

    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix4_mdu_matches_exact_oracle_across_all_8_ops_and_corners() {
        let corners: [u32; 16] = [
            0,
            1,
            2,
            3,
            7,
            10,
            0x7FFF_FFFF,
            0x8000_0000,
            0x8000_0001,
            0xFFFF_FFFE,
            0xFFFF_FFFF,
            0x0001_0000,
            0xFFFF_0000,
            0xDEAD_BEEF,
            0x4000_0000,
            0xC000_0000,
        ];
        for op in ALL_MDU_OPS {
            for &a in &corners {
                for &b in &corners {
                    let expected = eval_rv32m_exact(op, a, b);
                    let (got, trace) = run_mdu_radix4_reference(op as u8, a, b, true);
                    assert_eq!(trace.len(), MDU_TOTAL_CYCLES);
                    assert_eq!(
                        got, expected,
                        "MDU mismatch for {:?}(0x{:08x}, 0x{:08x}): got=0x{:08x} exp=0x{:08x}",
                        op, a, b, got, expected
                    );
                }
            }
        }
    }

    #[test]
    fn test_radix4_mdu_matches_exact_oracle_50k_adversarial_pairs() {
        let mut rng = Rng::new(20261225);
        for i in 0..50_000 {
            let op = ALL_MDU_OPS[i % 8];
            let (a, b) = sample_adversarial_pair(&mut rng, op);
            let expected = eval_rv32m_exact(op, a, b);
            let (got, _) = run_mdu_radix4_reference(op as u8, a, b, false);
            assert_eq!(
                got, expected,
                "MDU mismatch #{i} for {:?}(0x{:08x}, 0x{:08x}): got=0x{:08x} exp=0x{:08x}",
                op, a, b, got, expected
            );
        }
    }

    #[test]
    fn test_radix4_mdu_lossless_skip_zero_50k_adversarial_pairs() {
        let mut rng = Rng::new(20261226);
        let mut total_steps = 0usize;
        for i in 0..50_000 {
            let op = ALL_MDU_OPS[i % 8];
            let (a, b) = sample_adversarial_pair(&mut rng, op);
            let f3 = op as u8;
            let expected = eval_rv32m_exact(op, a, b);

            let o0 = step_mdu_radix4(MduStepInput {
                phase: MDU_PHASE_INIT,
                funct3: f3,
                acc_hi: 0,
                acc_lo: a,
                operand_b: b,
                flags: 0,
            });
            let mut hi = o0.next_acc_hi;
            let mut lo = o0.next_acc_lo;
            let op_b = o0.next_operand_b;
            let fl = o0.next_flags;

            let rem_steps = if (fl & MDU_FLAG_SPECIAL_DONE) != 0 {
                0
            } else if f3 >= 4 {
                if lo == 0 {
                    0
                } else {
                    let sk = (lo.leading_zeros() as usize) >> 1;
                    lo <<= sk << 1;
                    MDU_RADIX4_STEPS - sk
                }
            } else if lo == 0 || op_b == 0 {
                hi = 0;
                lo = 0;
                0
            } else {
                let sk = (lo.trailing_zeros() as usize) >> 1;
                lo >>= sk << 1;
                MDU_RADIX4_STEPS - sk
            };
            total_steps += rem_steps;

            for _ in 0..rem_steps {
                let os = step_mdu_radix4(MduStepInput {
                    phase: MDU_PHASE_STEP,
                    funct3: f3,
                    acc_hi: hi,
                    acc_lo: lo,
                    operand_b: op_b,
                    flags: fl,
                });
                hi = os.next_acc_hi;
                lo = os.next_acc_lo;
            }
            let of = step_mdu_radix4(MduStepInput {
                phase: MDU_PHASE_FINAL,
                funct3: f3,
                acc_hi: hi,
                acc_lo: lo,
                operand_b: op_b,
                flags: fl,
            });
            assert_eq!(
                of.next_acc_lo, expected,
                "Skip-zero MDU mismatch #{i} for {:?}(0x{:08x}, 0x{:08x}): got=0x{:08x} exp=0x{:08x}",
                op, a, b, of.next_acc_lo, expected
            );
        }
        assert!(total_steps < 50_000 * MDU_RADIX4_STEPS);
    }

    #[test]
    fn test_generate_mdu_batch_shapes_and_phases() {
        let batch = generate_mdu_batch(800, 12345, true);
        assert_eq!(batch.phase.len(), 800);
        let init_n = batch.phase.iter().filter(|&&p| p == MDU_PHASE_INIT).count();
        let step_n = batch.phase.iter().filter(|&&p| p == MDU_PHASE_STEP).count();
        let fin_n = batch.phase.iter().filter(|&&p| p == MDU_PHASE_FINAL).count();
        assert!(init_n >= 100 && step_n >= 400 && fin_n >= 100);
        for op_id in 0..8u8 {
            assert_eq!(batch.funct3.iter().filter(|&&f| f == op_id).count(), 100);
        }
    }
}
