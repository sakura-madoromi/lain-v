//! Ultra-fast on-the-fly RV32I transition generator with adversarial 32-bit carry & boundary cases.
//!
//! Covers all 40 supported RV32I instructions (including FENCE/ECALL/EBREAK), explicitly enriching:
//! - Long 32-bit ripple/prefix carry chains up to bit 31 & full complement-propagate pairs (`a ^ b == 0xFFFFFFFF`)
//! - Signed/unsigned tie, near-tie, zero-tie (`beqz`/`bnez`/`bgez`/`snez`), and sign-flip `(0x7FFFFFFF, 0x80000000)` pairs
//! - Hardware-consistent `rs1 == rs2` self-ops (`v1 == v2`) and `rs1/rs2 == x0` zero operands
//! - Negative arithmetic right-shift (`SRA` / `SRAI`) and full 0..31 shift amounts
//! - Word-aligned stack offsets, frequent `imm == 0` (`mv`/`ret`/`0(base)`), `±4/±16/±32` pointer carries, and U-type corners
//! - `rd = x0` (must suppress `rd_we`) alongside `rd = x1..x31`

use crate::rv32i::{step_rv32i, OpKind, StepInput, ALL_OP_KINDS};

/// Fast deterministic SplitMix64 PRNG (zero external crate deps).
#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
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

#[inline]
fn enc_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    ((funct7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
}

#[inline]
fn enc_i(imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (((imm as u32) & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
}

#[inline]
fn enc_s(imm: i32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) -> u32 {
    let u = imm as u32;
    (((u >> 5) & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | ((u & 0x1F) << 7)
        | (opcode & 0x7F)
}

#[inline]
fn enc_b(imm: i32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) -> u32 {
    let u = (imm as u32) & !1u32;
    let b12 = (u >> 12) & 1;
    let b10_5 = (u >> 5) & 0x3F;
    let b4_1 = (u >> 1) & 0x0F;
    let b11 = (u >> 11) & 1;
    (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((funct3 & 0x7) << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | (opcode & 0x7F)
}

#[inline]
fn enc_u(imm_hi20: u32, rd: u32, opcode: u32) -> u32 {
    ((imm_hi20 & 0xF_FFFF) << 12) | ((rd & 0x1F) << 7) | (opcode & 0x7F)
}

#[inline]
fn enc_j(imm: i32, rd: u32, opcode: u32) -> u32 {
    let u = (imm as u32) & !1u32;
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3FF;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xFF;
    (b20 << 31)
        | (b10_1 << 21)
        | (b11 << 20)
        | (b19_12 << 12)
        | ((rd & 0x1F) << 7)
        | (opcode & 0x7F)
}

fn sample_interesting_u32(rng: &mut Rng) -> u32 {
    match rng.range_u32(10) {
        0 => {
            // Classic corner values
            const CORNERS: [u32; 12] = [
                0x0000_0000,
                0x0000_0001,
                0x0000_0002,
                0xFFFF_FFFF,
                0xFFFF_FFFE,
                0x7FFF_FFFF,
                0x8000_0000,
                0x8000_0001,
                0x7FFF_FFFE,
                0x0000_FFFF,
                0xFFFF_0000,
                0x5555_5555,
            ];
            CORNERS[rng.range_u32(CORNERS.len() as u32) as usize]
        }
        1..=2 => {
            // Long carry-chain generator: contiguous run of 1-bits reaching up to bit 31 (inclusive)
            let lo = rng.range_u32(16);
            let max_len = 32 - lo;
            let len = 4 + rng.range_u32(max_len - 3 + 1); // 4..=max_len (inclusive)
            let mask = if len >= 32 {
                u32::MAX
            } else {
                ((1u32 << len) - 1) << lo
            };
            let noise = rng.next_u32() & !mask;
            noise | mask
        }
        3 => {
            // Small signed integer (common in real C loops, array indices, counters)
            ((rng.range_u32(512) as i32) - 256) as u32
        }
        4 => {
            // Realistic RAM/UART/stack address range
            match rng.range_u32(4) {
                0 => 0x1000_0000,
                1 => (rng.range_u32(0x10000)) & !3,
                2 => 0x0000_FF00 + (rng.range_u32(256) & !3),
                _ => rng.range_u32(0x10000),
            }
        }
        _ => rng.next_u32(),
    }
}

fn sample_zero_boundary_u32(rng: &mut Rng) -> u32 {
    const NEAR_ZERO: [u32; 11] = [
        0x0000_0000,
        0x0000_0001,
        0x0000_0002,
        0x0000_0003,
        0xFFFF_FFFF,
        0xFFFF_FFFE,
        0xFFFF_FFFD,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0x7FFF_FFFE,
    ];
    match rng.range_u32(3) {
        0 => NEAR_ZERO[rng.range_u32(NEAR_ZERO.len() as u32) as usize],
        1 => ((rng.range_u32(33) as i32) - 16) as u32,
        _ => sample_interesting_u32(rng),
    }
}

fn sample_u_imm20(rng: &mut Rng) -> u32 {
    match rng.range_u32(10) {
        0 => {
            const CORNERS: [u32; 8] = [
                0x00000, 0x00001, 0x00002, 0x10000, 0x7FFFF, 0x80000, 0xFFFFE, 0xFFFFF,
            ];
            CORNERS[rng.range_u32(CORNERS.len() as u32) as usize]
        }
        1 => {
            // Small positive or negative high-20 offsets (common for RAM/UART/PC-relative addressing)
            if rng.range_u32(2) == 0 {
                rng.range_u32(32)
            } else {
                0xFFFFF - rng.range_u32(32)
            }
        }
        _ => rng.next_u32() & 0xF_FFFF,
    }
}

/// Generate an adversarial lexicographic comparator pair `(a, b)`:
/// - Bits `k+1..31` are identical (half the time all-0 / all-1 for small signed ints, half random prefix).
/// - Bit `k` decides the order (`a[k] = 1, b[k] = 0`, then randomly swapped).
/// - Lower bits `0..k-1` are adversarially biased in the OPPOSITE direction (e.g. `10011` vs `01000`
///   or `10000` vs `01111`), breaking any soft-weighted approximate comparator shortcut.
fn sample_msb_conflict_pair(rng: &mut Rng) -> (u32, u32) {
    let k = if rng.range_u32(2) == 0 {
        // Focus half the time on low deciding bits 1..11 (common in C counters/indices/pointers)
        1 + rng.range_u32(11)
    } else {
        1 + rng.range_u32(31)
    };
    let lo_mask = (1u32 << k) - 1;
    let hi_mask = if k == 31 { 0 } else { !((1u32 << (k + 1)) - 1) };
    let prefix = match rng.range_u32(4) {
        0 => 0u32,
        1 => u32::MAX,
        2 => rng.next_u32() & 0xFFFF_0000, // shared page / upper-16 prefix
        _ => rng.next_u32(),
    } & hi_mask;

    let (a_lo, b_lo) = match rng.range_u32(3) {
        0 => {
            // Maximum opposite bias: a_lo mostly 0s (or 0), b_lo mostly 1s (or all 1s)
            (rng.next_u32() & rng.next_u32() & lo_mask, (rng.next_u32() | rng.next_u32()) & lo_mask)
        }
        1 => {
            // Pure boundary trap: 1000..0 vs 0111..1 (plus 1-2 sparse flips)
            (0u32, lo_mask)
        }
        _ => {
            // Independent random lower bits with at least bit k-1 conflicting
            let r1 = rng.next_u32() & lo_mask;
            let r2 = rng.next_u32() & lo_mask;
            let conflict_bit = 1u32 << (k - 1);
            (r1 & !conflict_bit, r2 | conflict_bit)
        }
    };

    let a = prefix | (1u32 << k) | a_lo;
    let b = prefix | b_lo;
    if rng.range_u32(2) == 0 {
        (a, b)
    } else {
        (b, a)
    }
}

fn sample_pair(rng: &mut Rng, kind: OpKind) -> (u32, u32) {
    let mode = rng.range_u32(10);
    match kind {
        OpKind::Add | OpKind::Sub => {
            if mode < 2 {
                // Adversarial long carry/borrow chain reaching up to bit 31 (inclusive)
                let lo = rng.range_u32(12);
                let max_len = 32 - lo;
                let len = 8 + rng.range_u32(max_len - 7 + 1); // 8..=max_len (inclusive)
                let mask = if len >= 32 {
                    u32::MAX
                } else {
                    ((1u32 << len) - 1) << lo
                };
                let trigger = 1u32 << lo;
                if matches!(kind, OpKind::Add) {
                    let a = (rng.next_u32() & !mask) | mask;
                    let b_hi = if lo + len < 32 {
                        rng.next_u32() & !mask
                    } else {
                        0
                    };
                    (a, trigger | b_hi)
                } else {
                    // For SUB: 0-run minus 1 triggers long borrow chain
                    let a0 = rng.next_u32() & !mask;
                    (a0, trigger)
                }
            } else if mode == 2 {
                if matches!(kind, OpKind::Add) {
                    // Full complement-propagate pair: a ^ b == 0xFFFF_FFFF, plus a carry trigger at bit lo
                    let a = rng.next_u32();
                    let lo = rng.range_u32(24);
                    let trigger = 1u32 << lo;
                    let b = (!a) | trigger;
                    (a | trigger, b)
                } else {
                    // Sign-flip subtraction boundary (INT_MAX vs INT_MIN)
                    if rng.range_u32(2) == 0 {
                        (0x7FFF_FFFF, 0x8000_0000)
                    } else {
                        (0x8000_0000, 0x7FFF_FFFF)
                    }
                }
            } else if mode == 3 {
                // Exact tie or near-tie
                let a = sample_interesting_u32(rng);
                let d = (rng.range_u32(7) as i32) - 3;
                (a, a.wrapping_add(d as u32))
            } else {
                (sample_interesting_u32(rng), sample_interesting_u32(rng))
            }
        }
        OpKind::Beq | OpKind::Bne | OpKind::Blt | OpKind::Bge | OpKind::Bltu | OpKind::Bgeu
        | OpKind::Slt | OpKind::Sltu => {
            let cm = rng.range_u32(20);
            if cm < 3 {
                // Exact equality (15%: crucial for BEQ/BNE and <=/>= boundaries)
                let a = sample_interesting_u32(rng);
                (a, a)
            } else if cm < 7 {
                // Single-bit difference at a random bit position (20%)
                let a = rng.next_u32();
                let bit = rng.range_u32(32);
                (a, a ^ (1u32 << bit))
            } else if cm < 12 {
                // Shared high prefix + adversarially conflicting lower bits (25%!)
                sample_msb_conflict_pair(rng)
            } else if cm < 14 {
                // Explicit signed/unsigned sign-flip boundary: INT_MAX vs INT_MIN (10%)
                if rng.range_u32(2) == 0 {
                    (0x7FFF_FFFF, 0x8000_0000)
                } else {
                    (0x8000_0000, 0x7FFF_FFFF)
                }
            } else if cm < 17 {
                // Near-tie |a - b| <= 3 (15%)
                let a = sample_interesting_u32(rng);
                let d = (rng.range_u32(7) as i32) - 3;
                (a, a.wrapping_add(d as u32))
            } else {
                (sample_interesting_u32(rng), sample_interesting_u32(rng))
            }
        }
        OpKind::Sll | OpKind::Srl | OpKind::Sra => {
            let a = if mode < 4 {
                // Ensure MSB=1 half the time so SRA sign extension is heavily exercised
                rng.next_u32() | 0x8000_0000
            } else {
                sample_interesting_u32(rng)
            };
            // Low 5 bits uniformly cover 0..31, upper bits arbitrary noise to test & 0x1F masking!
            let shamt = rng.range_u32(32);
            let hi_noise = if mode < 5 { 0 } else { rng.next_u32() & !0x1F };
            (a, hi_noise | shamt)
        }
        _ => (sample_interesting_u32(rng), sample_interesting_u32(rng)),
    }
}

fn sample_imm12(rng: &mut Rng, kind: OpKind) -> i32 {
    // 14% explicit imm == 0 so mv / ret / 0(base) / seqz are richly covered
    if rng.range_u32(100) < 14 {
        return 0;
    }
    match rng.range_u32(6) {
        0 => {
            const C: [i32; 11] = [-2048, -2047, -16, -4, -1, 0, 1, 4, 16, 2046, 2047];
            C[rng.range_u32(C.len() as u32) as usize]
        }
        1 if matches!(
            kind,
            OpKind::Addi
                | OpKind::Lb
                | OpKind::Lh
                | OpKind::Lw
                | OpKind::Lbu
                | OpKind::Lhu
                | OpKind::Sb
                | OpKind::Sh
                | OpKind::Sw
        ) =>
        {
            // Word-aligned stack / struct offsets in -128..=+128 (step 4)
            ((rng.range_u32(65) as i32) - 32) * 4
        }
        _ => (rng.range_u32(4096) as i32) - 2048,
    }
}

fn sample_pc(rng: &mut Rng) -> u32 {
    match rng.range_u32(5) {
        0 => (rng.range_u32(0x4000)) << 2, // realistic 64 KB code region
        1 => {
            // PC carry-chain boundary (e.g. 0x0000_FFFC + 4, 0xFFFF_FFFC + 4)
            let lo_ones = 2 + rng.range_u32(30);
            let mask = if lo_ones >= 32 { u32::MAX } else { (1u32 << lo_ones) - 1 };
            (rng.next_u32() | mask) & !3u32
        }
        _ => rng.next_u32() & !3u32,
    }
}

fn sample_reg(rng: &mut Rng, allow_zero_prob_num: u32) -> u32 {
    if rng.range_u32(100) < allow_zero_prob_num {
        0
    } else {
        1 + rng.range_u32(31)
    }
}

fn uses_two_regs(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Beq
            | OpKind::Bne
            | OpKind::Blt
            | OpKind::Bge
            | OpKind::Bltu
            | OpKind::Bgeu
            | OpKind::Sb
            | OpKind::Sh
            | OpKind::Sw
            | OpKind::Add
            | OpKind::Sub
            | OpKind::Sll
            | OpKind::Slt
            | OpKind::Sltu
            | OpKind::Xor
            | OpKind::Srl
            | OpKind::Sra
            | OpKind::Or
            | OpKind::And
    )
}

fn synthesize_one(rng: &mut Rng, kind: OpKind) -> StepInput {
    let pc = sample_pc(rng);
    let rd = sample_reg(rng, 10); // 10% rd=x0 so model learns x0 hardwired zero suppression!
    let rs1 = sample_reg(rng, 8);
    let mut rs2 = sample_reg(rng, 8);

    // For two-register ops, explicitly sample legal rs1==rs2 self-ops ~6% of the time,
    // and ensure hardware consistency (rs1 == rs2 => v1 == v2; rs1/rs2 == 0 => val == 0).
    let two_regs = uses_two_regs(kind);
    let force_same_reg = two_regs && rs1 != 0 && rng.range_u32(100) < 6;
    if force_same_reg {
        rs2 = rs1;
    } else if two_regs && rs1 != 0 && rs1 == rs2 {
        // Pick a distinct non-zero register so pair stress tests stay intact
        rs2 = 1 + ((rs1 + rng.range_u32(30)) % 31);
    }

    let (mut v1, mut v2) = if two_regs && rs1 == 0 && rs2 != 0 {
        (0, sample_zero_boundary_u32(rng))
    } else if two_regs && rs2 == 0 && rs1 != 0 {
        (sample_zero_boundary_u32(rng), 0)
    } else if rs1 == 0 && rs2 == 0 {
        (0, 0)
    } else if force_same_reg {
        let v = sample_interesting_u32(rng);
        (v, v)
    } else {
        sample_pair(rng, kind)
    };

    if rs1 == 0 {
        v1 = 0;
    }
    if rs2 == 0 {
        v2 = 0;
    }

    let inst = match kind {
        OpKind::Lui => enc_u(sample_u_imm20(rng), rd, 0x37),
        OpKind::Auipc => enc_u(sample_u_imm20(rng), rd, 0x17),
        OpKind::Jal => {
            let imm = ((rng.range_u32(1 << 20) as i32) - (1 << 19)) << 1;
            enc_j(imm, rd, 0x6F)
        }
        OpKind::Jalr => {
            let imm = sample_imm12(rng, kind);
            // Half the time force odd rs1+imm to stress-test LSB clearing (& ~1)
            if rng.range_u32(2) == 0 && rs1 != 0 {
                v1 |= 1;
            }
            enc_i(imm, rs1, 0, rd, 0x67)
        }
        OpKind::Beq | OpKind::Bne | OpKind::Blt | OpKind::Bge | OpKind::Bltu | OpKind::Bgeu => {
            let f3 = match kind {
                OpKind::Beq => 0,
                OpKind::Bne => 1,
                OpKind::Blt => 4,
                OpKind::Bge => 5,
                OpKind::Bltu => 6,
                OpKind::Bgeu => 7,
                _ => unreachable!(),
            };
            let imm = ((rng.range_u32(1 << 12) as i32) - (1 << 11)) << 1;
            enc_b(imm, rs2, rs1, f3, 0x63)
        }
        OpKind::Lb | OpKind::Lh | OpKind::Lw | OpKind::Lbu | OpKind::Lhu => {
            let f3 = match kind {
                OpKind::Lb => 0,
                OpKind::Lh => 1,
                OpKind::Lw => 2,
                OpKind::Lbu => 4,
                OpKind::Lhu => 5,
                _ => unreachable!(),
            };
            enc_i(sample_imm12(rng, kind), rs1, f3, rd, 0x03)
        }
        OpKind::Sb | OpKind::Sh | OpKind::Sw => {
            let f3 = match kind {
                OpKind::Sb => 0,
                OpKind::Sh => 1,
                OpKind::Sw => 2,
                _ => unreachable!(),
            };
            enc_s(sample_imm12(rng, kind), rs2, rs1, f3, 0x23)
        }
        OpKind::Addi | OpKind::Slti | OpKind::Sltiu | OpKind::Xori | OpKind::Ori | OpKind::Andi => {
            let f3 = match kind {
                OpKind::Addi => 0,
                OpKind::Slti => 2,
                OpKind::Sltiu => 3,
                OpKind::Xori => 4,
                OpKind::Ori => 6,
                OpKind::Andi => 7,
                _ => unreachable!(),
            };
            let mut imm = sample_imm12(rng, kind);
            // For SLTI/SLTIU, enrich near-tie & shared-prefix conflicting-low-bits comparisons!
            if matches!(kind, OpKind::Slti | OpKind::Sltiu) && rs1 != 0 {
                match rng.range_u32(4) {
                    0 => {
                        let d = (rng.range_u32(7) as i32) - 3;
                        v1 = (imm as i32).wrapping_add(d) as u32;
                    }
                    1 => {
                        // Adversarial MSB-conflict with sign-extended 12-bit imm (deciding bit in 1..11)
                        let imm_u = imm as u32;
                        let k = 1 + rng.range_u32(10);
                        let lo_mask = (1u32 << k) - 1;
                        let bit_k = 1u32 << k;
                        let imm_k = (imm_u & bit_k) != 0;
                        // Flip bit k vs imm, and bias lower bits 0..k-1 in opposite direction
                        let v_lo = if imm_k {
                            (rng.next_u32() | rng.next_u32()) & lo_mask
                        } else {
                            (rng.next_u32() & rng.next_u32()) & lo_mask
                        };
                        v1 = (imm_u & !lo_mask ^ bit_k) | v_lo;
                    }
                    _ => {}
                }
            }
            if matches!(kind, OpKind::Addi) && rs1 != 0 && rng.range_u32(3) == 0 {
                // Adversarial 32-bit carry via small immediate (±1, ±4, ±16, ±32)
                const STEPS: [i32; 8] = [-32, -16, -4, -1, 1, 4, 16, 32];
                imm = STEPS[rng.range_u32(STEPS.len() as u32) as usize];
                let step_abs = imm.unsigned_abs();
                let lo = step_abs.trailing_zeros();
                let max_len = 32 - lo;
                let len = 8 + rng.range_u32(max_len.saturating_sub(7) + 1);
                let mask = if len >= 32 {
                    u32::MAX
                } else {
                    ((1u32 << len) - 1) << lo
                };
                v1 = if imm > 0 {
                    (rng.next_u32() & !mask) | mask
                } else {
                    rng.next_u32() & !mask
                };
            }
            enc_i(imm, rs1, f3, rd, 0x13)
        }
        OpKind::Slli | OpKind::Srli | OpKind::Srai => {
            let shamt = rng.range_u32(32);
            let (f3, f7) = match kind {
                OpKind::Slli => (1, 0x00),
                OpKind::Srli => (5, 0x00),
                OpKind::Srai => (5, 0x20),
                _ => unreachable!(),
            };
            if matches!(kind, OpKind::Srai) && rs1 != 0 && rng.range_u32(2) == 0 {
                v1 |= 0x8000_0000;
            }
            enc_r(f7, shamt, rs1, f3, rd, 0x13)
        }
        OpKind::Add
        | OpKind::Sub
        | OpKind::Sll
        | OpKind::Slt
        | OpKind::Sltu
        | OpKind::Xor
        | OpKind::Srl
        | OpKind::Sra
        | OpKind::Or
        | OpKind::And => {
            let (f3, f7) = match kind {
                OpKind::Add => (0, 0x00),
                OpKind::Sub => (0, 0x20),
                OpKind::Sll => (1, 0x00),
                OpKind::Slt => (2, 0x00),
                OpKind::Sltu => (3, 0x00),
                OpKind::Xor => (4, 0x00),
                OpKind::Srl => (5, 0x00),
                OpKind::Sra => (5, 0x20),
                OpKind::Or => (6, 0x00),
                OpKind::And => (7, 0x00),
                _ => unreachable!(),
            };
            enc_r(f7, rs2, rs1, f3, rd, 0x33)
        }
        OpKind::Ecall => 0x0000_0073,
        OpKind::Ebreak => 0x0010_0073,
        OpKind::Fence => {
            // Standard RV32I FENCE (funct3=0) and FENCE.I (funct3=1)
            if rng.range_u32(100) < 15 {
                (1 << 12) | 0x0F // fence.i
            } else {
                let pred_succ = rng.range_u32(256);
                (pred_succ << 20) | 0x0F
            }
        }
    };

    StepInput {
        inst,
        pc,
        rs1_val: v1,
        rs2_val: v2,
    }
}

pub struct TrainingBatch {
    pub inst: Vec<u32>,
    pub pc: Vec<u32>,
    pub rs1_val: Vec<u32>,
    pub rs2_val: Vec<u32>,
    pub op_kind: Vec<u8>,
    pub rd_val: Vec<u32>,
    pub next_pc: Vec<u32>,
    pub mem_addr: Vec<u32>,
    pub mem_wdata: Vec<u32>,
    pub rd_idx: Vec<u8>,
    pub rd_we: Vec<u8>,
    pub mem_op: Vec<u8>,
    pub branch_taken: Vec<u8>,
    pub halt: Vec<u8>,
    pub rd_val_valid: Vec<u8>,
    pub mem_addr_valid: Vec<u8>,
    pub mem_wdata_valid: Vec<u8>,
}

/// Generate `count` balanced, adversarial RV32I transitions deterministically from `seed`.
/// If `balanced_ops` is true, cycles evenly across all 40 OpKinds (great for fixed validation).
pub fn generate_batch(count: usize, seed: u64, balanced_ops: bool) -> TrainingBatch {
    let mut rng = Rng::new(seed);
    let mut b = TrainingBatch {
        inst: Vec::with_capacity(count),
        pc: Vec::with_capacity(count),
        rs1_val: Vec::with_capacity(count),
        rs2_val: Vec::with_capacity(count),
        op_kind: Vec::with_capacity(count),
        rd_val: Vec::with_capacity(count),
        next_pc: Vec::with_capacity(count),
        mem_addr: Vec::with_capacity(count),
        mem_wdata: Vec::with_capacity(count),
        rd_idx: Vec::with_capacity(count),
        rd_we: Vec::with_capacity(count),
        mem_op: Vec::with_capacity(count),
        branch_taken: Vec::with_capacity(count),
        halt: Vec::with_capacity(count),
        rd_val_valid: Vec::with_capacity(count),
        mem_addr_valid: Vec::with_capacity(count),
        mem_wdata_valid: Vec::with_capacity(count),
    };

    let n_ops = ALL_OP_KINDS.len();
    for i in 0..count {
        let kind = if balanced_ops {
            ALL_OP_KINDS[i % n_ops]
        } else {
            // Slight down-weight on trivial ECALL/EBREAK/FENCE during training so ALU/branch/shift get max signal
            let r = rng.range_u32(100);
            if r < 3 {
                match r {
                    0 => OpKind::Ecall,
                    1 => OpKind::Ebreak,
                    _ => OpKind::Fence,
                }
            } else {
                ALL_OP_KINDS[rng.range_u32(37) as usize]
            }
        };
        let inp = synthesize_one(&mut rng, kind);
        let out = step_rv32i(inp).expect("synthesized RV32I instruction must be valid");
        b.inst.push(inp.inst);
        b.pc.push(inp.pc);
        b.rs1_val.push(inp.rs1_val);
        b.rs2_val.push(inp.rs2_val);
        b.op_kind.push(out.op_kind);
        b.rd_val.push(out.rd_val);
        b.next_pc.push(out.next_pc);
        b.mem_addr.push(out.mem_addr);
        b.mem_wdata.push(out.mem_wdata);
        b.rd_idx.push(out.rd_idx);
        b.rd_we.push(u8::from(out.rd_we));
        b.mem_op.push(out.mem_op as u8);
        b.branch_taken.push(u8::from(out.branch_taken));
        b.halt.push(u8::from(out.halt));
        b.rd_val_valid.push(u8::from(out.rd_val_valid));
        b.mem_addr_valid.push(u8::from(out.mem_addr_valid));
        b.mem_wdata_valid.push(u8::from(out.mem_wdata_valid));
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_all_40_ops_and_register_consistency() {
        use crate::rv32i::{rs1_field, rs2_field};
        let n_ops = ALL_OP_KINDS.len();
        assert_eq!(n_ops, 40);
        let batch = generate_batch(n_ops * 50, 12345, true);
        assert_eq!(batch.inst.len(), n_ops * 50);
        let mut counts = [0usize; 40];
        for i in 0..batch.inst.len() {
            let k = batch.op_kind[i] as usize;
            counts[k] += 1;
            let inst = batch.inst[i];
            let op = ALL_OP_KINDS[k];
            if uses_two_regs(op) {
                let r1 = rs1_field(inst);
                let r2 = rs2_field(inst);
                if r1 == 0 {
                    assert_eq!(batch.rs1_val[i], 0);
                }
                if r2 == 0 {
                    assert_eq!(batch.rs2_val[i], 0);
                }
                if r1 == r2 {
                    assert_eq!(
                        batch.rs1_val[i], batch.rs2_val[i],
                        "hardware-inconsistent rs1==rs2 sample for {op:?}"
                    );
                }
            }
        }
        for (i, &c) in counts.iter().enumerate() {
            assert_eq!(c, 50, "op_kind {i} count mismatch");
        }
    }

    #[test]
    fn test_msb_conflict_pair_properties() {
        let mut rng = Rng::new(98765);
        let mut low_bit_conflicts = 0usize;
        for _ in 0..500 {
            let (a, b) = sample_msb_conflict_pair(&mut rng);
            let diff = a ^ b;
            assert_ne!(diff, 0);
            let msb = 31 - diff.leading_zeros();
            assert!(msb >= 1);
            // If lower bits differ in opposite direction to msb
            let a_gt = ((a >> msb) & 1) == 1;
            let lo_mask = (1u32 << msb) - 1;
            let has_opposite_lo = if a_gt {
                ((!a) & b & lo_mask) != 0
            } else {
                (a & (!b) & lo_mask) != 0
            };
            if msb <= 11 && has_opposite_lo {
                low_bit_conflicts += 1;
            }
        }
        assert!(
            low_bit_conflicts >= 150,
            "expected rich low-bit conflicting pairs, got {low_bit_conflicts}"
        );
    }
}
