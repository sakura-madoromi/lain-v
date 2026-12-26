//! On-the-fly adversarial W = 4 Superscalar RV32I window generator across 9 microarchitecture scenarios.
//!
//! Guarantees 100% hardware-consistent pre-window register snapshots (`init_regs[0..32]` with `x0 == 0`)
//! while eliminating positional shortcuts and covering every real GCC/Clang ELF window pattern:
//! 0. `full_ilp`      : 4-way independent ILP + WAR hazards & rd==rs1 in-place updates
//! 1. `raw_chain`     : 1-to-3 hop RAW chains across arbitrary lane spans & rs1/rs2 (ALU/STORE/LOAD/BR/JALR)
//! 2. `waw_fanout`    : Generalized WAW (L0->L1/L2/L3, L1->L2/L3, triple-WAW) & multi-consumer fanout
//! 3. `x0_self_fence` : Randomized-lane x0 non-forwarding traps, FENCE/FENCE.I on all lanes 0..3, rs1==rs2 self-ops
//! 4. `multi_store`   : 1..4 consecutive STOREs (incl. 4-store windows), arbitrary bases, STORE->LOAD
//! 5. `load_barrier`  : LOAD at lanes 0..3 with 2+ loads (`lw; lw`), STORE->LOAD, & optional RAW base calc
//! 6. `branch_squash` : Branch/JAL/JALR at lanes 0..3 with RAW->rs1/rs2/jalr, br_nt->LOAD, br_nt->BRANCH
//! 7. `halt_idioms`   : ECALL/EBREAK truncation at lanes 0..3 & realistic compiler idioms (full U-imm20)
//! 8. `realistic_mix` : Hot-register-pool (4..6 regs) GCC/Clang-like random instruction windows

use crate::rv32i::{rs1_field, rs2_field, OpKind};
use crate::superscalar::{step_rv32i_window, WindowRequest, WINDOW_WIDTH};

pub const NUM_W4_SCENARIOS: usize = 9;

pub const W4_SCENARIO_NAMES: [&str; NUM_W4_SCENARIOS] = [
    "full_ilp",
    "raw_chain",
    "waw_fanout",
    "x0_self_fence",
    "multi_store",
    "load_barrier",
    "branch_squash",
    "halt_idioms",
    "realistic_mix",
];

#[derive(Debug, Clone)]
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

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) / ((1u32 << 24) as f32)
    }
}

#[inline]
fn enc_r(f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32, op: u32) -> u32 {
    ((f7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (op & 0x7F)
}

#[inline]
fn enc_i(imm: i32, rs1: u32, f3: u32, rd: u32, op: u32) -> u32 {
    (((imm as u32) & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (op & 0x7F)
}

#[inline]
fn enc_s(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
    let u = imm as u32;
    (((u >> 5) & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((u & 0x1F) << 7)
        | 0x23
}

#[inline]
fn enc_b(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
    let u = (imm as u32) & !1;
    let b12 = (u >> 12) & 1;
    let b10_5 = (u >> 5) & 0x3F;
    let b4_1 = (u >> 1) & 0x0F;
    let b11 = (u >> 11) & 1;
    (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
}

#[inline]
fn enc_u(imm_hi20: u32, rd: u32, op: u32) -> u32 {
    ((imm_hi20 & 0xF_FFFF) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)
}

#[inline]
fn enc_j(imm: i32, rd: u32) -> u32 {
    let u = (imm as u32) & !1;
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3FF;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xFF;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | ((rd & 0x1F) << 7) | 0x6F
}

#[inline]
fn sample_fence_inst(rng: &mut Rng) -> u32 {
    if rng.range_u32(2) == 0 {
        let ps = rng.range_u32(256);
        (ps << 20) | 0x0F // FENCE
    } else {
        (1 << 12) | 0x0F // FENCE.I
    }
}

fn sample_interesting_u32(rng: &mut Rng) -> u32 {
    match rng.range_u32(8) {
        0 => {
            const C: [u32; 12] = [
                0,
                1,
                2,
                0xFFFF_FFFF,
                0xFFFF_FFFE,
                0x7FFF_FFFF,
                0x8000_0000,
                0x8000_0001,
                0x7FFF_FFFE,
                0x0000_FFFF,
                0xFFFF_0000,
                0x1000_0000,
            ];
            C[rng.range_u32(C.len() as u32) as usize]
        }
        1 => {
            // Long carry chain reaching up to bit 31
            let lo = rng.range_u32(16);
            let max_len = 32 - lo;
            let len = 4 + rng.range_u32(max_len - 3 + 1);
            let mask = if len >= 32 {
                u32::MAX
            } else {
                ((1u32 << len) - 1) << lo
            };
            (rng.next_u32() & !mask) | mask
        }
        2 => ((rng.range_u32(256) as i32) - 128) as u32,
        3 => (rng.range_u32(0x10000)) & !3,
        _ => rng.next_u32(),
    }
}

fn sample_u_imm20(rng: &mut Rng) -> u32 {
    match rng.range_u32(6) {
        0 => {
            const C: [u32; 10] = [
                0x00000, 0x00001, 0x00002, 0x0000F, 0x00010, 0x10000, 0x7FFFF, 0x80000, 0xFFFFE,
                0xFFFFF,
            ];
            C[rng.range_u32(C.len() as u32) as usize]
        }
        1 => rng.range_u32(32),
        2 => 0xF_FFFFu32.wrapping_sub(rng.range_u32(32)),
        _ => rng.next_u32() & 0xF_FFFF,
    }
}

fn sample_msb_conflict_pair(rng: &mut Rng) -> (u32, u32) {
    let k = if rng.range_u32(2) == 0 {
        1 + rng.range_u32(11)
    } else {
        1 + rng.range_u32(31)
    };
    let lo_mask = (1u32 << k) - 1;
    let hi_mask = if k == 31 {
        0
    } else {
        !((1u32 << (k + 1)) - 1)
    };
    let prefix = match rng.range_u32(4) {
        0 => 0u32,
        1 => u32::MAX,
        2 => rng.next_u32() & 0xFFFF_0000,
        _ => rng.next_u32(),
    } & hi_mask;
    let (a_lo, b_lo) = match rng.range_u32(3) {
        0 => (
            rng.next_u32() & rng.next_u32() & lo_mask,
            (rng.next_u32() | rng.next_u32()) & lo_mask,
        ),
        1 => (0u32, lo_mask),
        _ => {
            let cbit = 1u32 << (k - 1);
            (
                (rng.next_u32() & lo_mask) & !cbit,
                (rng.next_u32() & lo_mask) | cbit,
            )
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

fn sample_pc_base(rng: &mut Rng) -> u32 {
    match rng.range_u32(25) {
        0 => 0u32, // Startup entry window at pc = 0x0
        1..=5 => (rng.range_u32(0x3FF0)) << 2,
        6..=10 => {
            // PC carry boundary across +4/+8/+12/+16
            let lo_ones = 4 + rng.range_u32(28);
            let mask = if lo_ones >= 32 {
                u32::MAX
            } else {
                (1u32 << lo_ones) - 1
            };
            (rng.next_u32() | mask) & !15u32
        }
        _ => rng.next_u32() & !3u32,
    }
}

fn sample_imm12(rng: &mut Rng) -> i32 {
    match rng.range_u32(6) {
        0 => 0,
        1 => {
            // Includes Stage 1 ADDI carry-chain boundary triggers
            const C: [i32; 14] = [
                -2048, -2047, -32, -16, -4, -1, 1, 4, 8, 16, 32, 127, 2046, 2047,
            ];
            C[rng.range_u32(C.len() as u32) as usize]
        }
        2 => ((rng.range_u32(65) as i32) - 32) * 4,
        _ => (rng.range_u32(4096) as i32) - 2048,
    }
}

fn sample_nonzero_reg(rng: &mut Rng) -> u32 {
    1 + rng.range_u32(31)
}

fn sample_r_type_alu(rng: &mut Rng, rd: u32, rs1: u32, rs2: u32) -> u32 {
    match rng.range_u32(10) {
        0 => enc_r(0x00, rs2, rs1, 0, rd, 0x33), // ADD
        1 => enc_r(0x20, rs2, rs1, 0, rd, 0x33), // SUB
        2 => enc_r(0x00, rs2, rs1, 1, rd, 0x33), // SLL
        3 => enc_r(0x00, rs2, rs1, 2, rd, 0x33), // SLT
        4 => enc_r(0x00, rs2, rs1, 3, rd, 0x33), // SLTU
        5 => enc_r(0x00, rs2, rs1, 4, rd, 0x33), // XOR
        6 => enc_r(0x00, rs2, rs1, 5, rd, 0x33), // SRL
        7 => enc_r(0x20, rs2, rs1, 5, rd, 0x33), // SRA
        8 => enc_r(0x00, rs2, rs1, 6, rd, 0x33), // OR
        _ => enc_r(0x00, rs2, rs1, 7, rd, 0x33), // AND
    }
}

fn sample_alu_inst(rng: &mut Rng, rd: u32, rs1: u32, rs2: u32) -> u32 {
    match rng.range_u32(21) {
        0 => enc_u(sample_u_imm20(rng), rd, 0x37),          // LUI
        1 => enc_u(sample_u_imm20(rng), rd, 0x17),          // AUIPC
        2 => enc_i(sample_imm12(rng), rs1, 0, rd, 0x13),    // ADDI
        3 => enc_i(sample_imm12(rng), rs1, 2, rd, 0x13),    // SLTI
        4 => enc_i(sample_imm12(rng), rs1, 3, rd, 0x13),    // SLTIU
        5 => enc_i(sample_imm12(rng), rs1, 4, rd, 0x13),    // XORI
        6 => enc_i(sample_imm12(rng), rs1, 6, rd, 0x13),    // ORI
        7 => enc_i(sample_imm12(rng), rs1, 7, rd, 0x13),    // ANDI
        8 => enc_r(0x00, rng.range_u32(32), rs1, 1, rd, 0x13), // SLLI
        9 => enc_r(0x00, rng.range_u32(32), rs1, 5, rd, 0x13), // SRLI
        10 => enc_r(0x20, rng.range_u32(32), rs1, 5, rd, 0x13), // SRAI
        _ => sample_r_type_alu(rng, rd, rs1, rs2),
    }
}

fn sample_load_inst(rng: &mut Rng, rd: u32, base: u32) -> u32 {
    const F3: [u32; 5] = [0, 1, 2, 4, 5]; // LB, LH, LW, LBU, LHU
    enc_i(sample_imm12(rng), base, F3[rng.range_u32(5) as usize], rd, 0x03)
}

fn sample_store_inst(rng: &mut Rng, val_reg: u32, base: u32) -> u32 {
    const F3: [u32; 3] = [0, 1, 2]; // SB, SH, SW
    enc_s(sample_imm12(rng), val_reg, base, F3[rng.range_u32(3) as usize])
}

fn sample_branch_offset(rng: &mut Rng) -> i32 {
    if rng.range_u32(2) == 0 {
        // Small PC-relative loop/if offsets in [-64, +64] aligned by 4 (excluding 0)
        let k = (rng.range_u32(32) as i32) - 16;
        if k >= 0 { (k + 1) * 4 } else { k * 4 }
    } else {
        ((rng.range_u32(1 << 12) as i32) - (1 << 11)) << 1
    }
}

fn sample_branch_inst(rng: &mut Rng, rs1: u32, rs2: u32) -> u32 {
    const F3: [u32; 6] = [0, 1, 4, 5, 6, 7]; // BEQ, BNE, BLT, BGE, BLTU, BGEU
    let imm = sample_branch_offset(rng);
    enc_b(imm, rs2, rs1, F3[rng.range_u32(6) as usize])
}

fn sample_not_taken_branch(rng: &mut Rng, rs1: u32, rs2: u32, v1: u32, v2: u32) -> u32 {
    // Pick a branch funct3 that evaluates to NOT-TAKEN on (v1, v2) to reliably exercise
    // fall-through into LOAD / second BRANCH!
    let mut cands = [0u32; 6];
    let mut n = 0usize;
    if v1 != v2 {
        cands[n] = 0; // BEQ not taken
        n += 1;
    } else {
        cands[n] = 1; // BNE not taken
        n += 1;
    }
    if (v1 as i32) >= (v2 as i32) {
        cands[n] = 4; // BLT not taken
        n += 1;
    } else {
        cands[n] = 5; // BGE not taken
        n += 1;
    }
    if v1 >= v2 {
        cands[n] = 6; // BLTU not taken
        n += 1;
    } else {
        cands[n] = 7; // BGEU not taken
        n += 1;
    }
    let f3 = cands[rng.range_u32(n as u32) as usize];
    let imm = sample_branch_offset(rng);
    enc_b(imm, rs2, rs1, f3)
}

fn sample_jump_inst(rng: &mut Rng, rd: u32, rs1: u32) -> u32 {
    if rng.range_u32(2) == 0 {
        let imm = ((rng.range_u32(1 << 20) as i32) - (1 << 19)) << 1;
        enc_j(imm, rd)
    } else {
        enc_i(sample_imm12(rng), rs1, 0, rd, 0x67) // JALR
    }
}

fn build_request_from_regs(pc_base: u32, insts: [u32; 4], init_regs: &[u32; 32]) -> WindowRequest {
    let mut rs1_vals = [0u32; 4];
    let mut rs2_vals = [0u32; 4];
    for w in 0..4 {
        let r1 = rs1_field(insts[w]) as usize;
        let r2 = rs2_field(insts[w]) as usize;
        rs1_vals[w] = if r1 == 0 { 0 } else { init_regs[r1] };
        rs2_vals[w] = if r2 == 0 { 0 } else { init_regs[r2] };
    }
    WindowRequest {
        pc_base,
        insts,
        rs1_vals,
        rs2_vals,
    }
}

fn pick_distinct_regs(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut used = [false; 32];
    used[0] = true;
    let mut out = Vec::with_capacity(n);
    let mode = rng.range_u32(20);
    if mode < 7 {
        // 35% Hamming-1 register cluster: base + 1-bit flipped neighbors (hardest scoreboard test!)
        let base = sample_nonzero_reg(rng);
        used[base as usize] = true;
        out.push(base);
        let mut bit_order = [0u32, 1, 2, 3, 4];
        for i in (1..5).rev() {
            let j = rng.range_u32((i + 1) as u32) as usize;
            bit_order.swap(i, j);
        }
        for b in bit_order {
            if out.len() >= n {
                break;
            }
            let nb = base ^ (1u32 << b);
            if nb != 0 && !used[nb as usize] {
                used[nb as usize] = true;
                out.push(nb);
            }
        }
        // Optional Hamming-2 neighbor for larger pools
        if out.len() < n {
            let nb2 = base ^ (1u32 << bit_order[0]) ^ (1u32 << bit_order[1]);
            if nb2 != 0 && !used[nb2 as usize] {
                used[nb2 as usize] = true;
                out.push(nb2);
            }
        }
    } else if mode < 12 {
        // 25% Sequential GCC-like adjacent register cluster (a0..a7, s0..s7, t0..t6)
        let span = n.min(31) as u32;
        let start = 1 + rng.range_u32(32 - span);
        for offset in 0..span {
            let r = start + offset;
            used[r as usize] = true;
            out.push(r);
        }
    }
    while out.len() < n {
        let r = sample_nonzero_reg(rng);
        if !used[r as usize] {
            used[r as usize] = true;
            out.push(r);
        }
    }
    // Fisher-Yates shuffle so no positional shortcut exists between cluster order and lane index
    for i in (1..out.len()).rev() {
        let j = rng.range_u32((i + 1) as u32) as usize;
        out.swap(i, j);
    }
    out
}

fn synthesize_window(rng: &mut Rng, scenario: usize) -> WindowRequest {
    let pc_base = sample_pc_base(rng);
    let mut regs = [0u32; 32];
    for r in 1..32 {
        regs[r] = sample_interesting_u32(rng);
    }

    let insts: [u32; 4] = match scenario {
        // 0: Full 4-way independent ILP + WAR (later lane overwrites earlier source) & rd==rs1
        0 => {
            let pool = pick_distinct_regs(rng, 10);
            let srcs = &pool[4..10];
            let (ca, cb) = sample_msb_conflict_pair(rng);
            regs[srcs[0] as usize] = ca;
            regs[srcs[1] as usize] = cb;
            let mut out = [0u32; 4];
            if rng.range_u32(2) == 0 {
                // Strictly independent (distinct rds disjoint from srcs)
                for w in 0..4 {
                    let s1 = srcs[rng.range_u32(srcs.len() as u32) as usize];
                    let s2 = srcs[rng.range_u32(srcs.len() as u32) as usize];
                    out[w] = sample_alu_inst(rng, pool[w], s1, s2);
                }
            } else {
                // Anti-dependency (WAR) & rd==rs1 in-place update without RAW:
                // lane 0 reads s0, lane 1 writes s0 while reading s1, etc.
                let chain = &pool[0..5]; // 5 distinct regs
                for w in 0..4 {
                    let rd = if rng.range_u32(3) == 0 {
                        chain[w] // WAR wrt earlier lanes / in-place
                    } else {
                        pool[5 + w]
                    };
                    let s1 = chain[w];
                    let s2 = if rng.range_u32(2) == 0 {
                        chain[w + 1]
                    } else {
                        pool[9]
                    };
                    out[w] = sample_alu_inst(rng, rd, s1, s2);
                }
            }
            out
        }
        // 1: 1-to-3 hop RAW forwarding chains + Interleaved Dual-RAW + WAR
        1 => {
            let p = pick_distinct_regs(rng, 9);
            let mut out = [0u32; 4];
            if rng.range_u32(4) == 0 {
                // Interleaved Dual-RAW + WAR:
                //   L0 reads r_src -> writes rA (shift/ALU)
                //   L1 overwrites r_src (WAR!) or writes rB
                //   L2 consumes rA (or unrelated ALU)
                //   L3 consumes BOTH rA (from L0/L2) AND rB (from L1) in rs1 & rs2!
                let r_src = p[5];
                let r_a = p[0];
                let r_b = if rng.range_u32(2) == 0 { r_src } else { p[1] }; // 50% WAR on r_src!
                out[0] = sample_alu_inst(rng, r_a, r_src, p[6]);
                out[1] = sample_alu_inst(rng, r_b, p[7], r_src);
                let l2_writes_a = rng.range_u32(2) == 0;
                out[2] = if l2_writes_a {
                    sample_alu_inst(rng, r_a, r_a, p[8])
                } else {
                    sample_alu_inst(rng, p[2], p[4], p[8])
                };
                out[3] = if rng.range_u32(3) == 0 {
                    // Dual-RAW STORE: both data (rs2) and base (rs1) forwarded from distinct lanes!
                    if rng.range_u32(2) == 0 {
                        sample_store_inst(rng, r_a, r_b)
                    } else {
                        sample_store_inst(rng, r_b, r_a)
                    }
                } else if rng.range_u32(2) == 0 {
                    sample_r_type_alu(rng, p[3], r_b, r_a)
                } else {
                    sample_r_type_alu(rng, p[3], r_a, r_b)
                };
            } else {
                let mut written: Vec<u32> = Vec::new();
                let rd0 = p[0];
                out[0] = if rng.range_u32(4) == 0 {
                    enc_u(sample_u_imm20(rng), rd0, 0x37) // LUI
                } else if rng.range_u32(5) == 0 {
                    enc_u(sample_u_imm20(rng), rd0, 0x17) // AUIPC
                } else {
                    sample_alu_inst(rng, rd0, p[5], p[6])
                };
                written.push(rd0);

                for w in 1..4 {
                    let rd = p[w];
                    // Pick producer from earlier lanes (70% latest for deep chain, 30% non-adjacent skip)
                    let dep = if rng.range_u32(10) < 7 {
                        *written.last().unwrap()
                    } else {
                        written[rng.range_u32(written.len() as u32) as usize]
                    };
                    let other = p[5 + (rng.range_u32(4) as usize)];
                    let kind = rng.range_u32(12);
                    if kind == 0 {
                        // Forwarded STORE (either data or base) at ANY lane 1..3
                        if rng.range_u32(2) == 0 {
                            out[w] = sample_store_inst(rng, dep, other);
                        } else {
                            out[w] = sample_store_inst(rng, other, dep);
                        }
                    } else if kind == 1 && w >= 2 {
                        // Forwarded LOAD barrier at lane 2 or 3
                        out[w] = sample_load_inst(rng, rd, dep);
                    } else if kind == 2 && w >= 2 {
                        // Forwarded BRANCH (50% rs1, 50% rs2) or JALR at lane 2 or 3
                        out[w] = match rng.range_u32(3) {
                            0 => sample_branch_inst(rng, dep, other),
                            1 => sample_branch_inst(rng, other, dep),
                            _ => enc_i(sample_imm12(rng), dep, 0, rd, 0x67), // JALR
                        };
                    } else if rng.range_u32(2) == 0 {
                        out[w] = sample_alu_inst(rng, rd, dep, other);
                        written.push(rd);
                    } else {
                        out[w] = sample_alu_inst(rng, rd, other, dep);
                        written.push(rd);
                    }
                }
            }
            out
        }
        // 2: Generalized WAW overrides across ALL lane pairs (incl. triple-WAW) & multi-consumer fanout
        2 => {
            let p = pick_distinct_regs(rng, 8);
            let target = p[0];
            let mut out = [0u32; 4];
            match rng.range_u32(5) {
                // L0 -> L1 WAW, L2/L3 consume latest (L1)
                0 => {
                    out[0] = sample_alu_inst(rng, target, p[3], p[4]);
                    let s1 = if rng.range_u32(2) == 0 { target } else { p[5] };
                    out[1] = sample_alu_inst(rng, target, s1, p[6]);
                    out[2] = if rng.range_u32(2) == 0 {
                        sample_alu_inst(rng, p[1], target, p[3])
                    } else {
                        sample_alu_inst(rng, p[1], p[3], target)
                    };
                    out[3] = if rng.range_u32(2) == 0 {
                        sample_store_inst(rng, target, p[2])
                    } else {
                        sample_alu_inst(rng, p[2], p[4], target)
                    };
                }
                // L0 -> L2 WAW (L1 reads L0, L2 overwrites target, L3 must read L2!)
                1 => {
                    out[0] = sample_alu_inst(rng, target, p[3], p[4]);
                    out[1] = if rng.range_u32(2) == 0 {
                        sample_alu_inst(rng, p[1], target, p[5])
                    } else {
                        sample_alu_inst(rng, p[1], p[5], target)
                    };
                    let s2 = if rng.range_u32(2) == 0 { p[1] } else { p[6] };
                    out[2] = sample_alu_inst(rng, target, p[7], s2);
                    out[3] = match rng.range_u32(3) {
                        0 => sample_alu_inst(rng, p[2], target, p[1]),
                        1 => sample_store_inst(rng, target, p[1]),
                        _ => {
                            if rng.range_u32(2) == 0 {
                                sample_branch_inst(rng, target, p[1])
                            } else {
                                sample_branch_inst(rng, p[1], target)
                            }
                        }
                    };
                }
                // L1 -> L2 or L1 -> L3 WAW
                2 => {
                    out[0] = sample_alu_inst(rng, p[1], p[3], p[4]);
                    out[1] = sample_alu_inst(rng, target, p[1], p[5]);
                    if rng.range_u32(2) == 0 {
                        out[2] = sample_alu_inst(rng, target, p[6], p[7]);
                        out[3] = sample_alu_inst(rng, p[2], p[4], target);
                    } else {
                        out[2] = sample_alu_inst(rng, p[2], target, p[6]);
                        out[3] = sample_alu_inst(rng, target, p[2], p[7]);
                    }
                }
                // Triple-WAW: L0, L1, L2 all write target; L3 reads L2!
                3 => {
                    out[0] = sample_alu_inst(rng, target, p[3], p[4]);
                    let s1 = if rng.range_u32(2) == 0 { target } else { p[5] };
                    out[1] = sample_alu_inst(rng, target, s1, p[6]);
                    let s2 = if rng.range_u32(2) == 0 { target } else { p[7] };
                    out[2] = sample_alu_inst(rng, target, p[4], s2);
                    out[3] = match rng.range_u32(3) {
                        0 => sample_alu_inst(rng, p[1], target, p[3]),
                        1 => sample_alu_inst(rng, p[1], p[3], target),
                        _ => sample_branch_inst(rng, target, p[3]),
                    };
                }
                // 3-way fanout from L0 into L1, L2, L3 (mixed rs1/rs2)
                _ => {
                    out[0] = sample_alu_inst(rng, target, p[4], p[5]);
                    out[1] = sample_alu_inst(rng, p[1], target, p[6]);
                    out[2] = sample_alu_inst(rng, p[2], p[4], target);
                    out[3] = if rng.range_u32(2) == 0 {
                        sample_alu_inst(rng, p[3], target, p[1])
                    } else {
                        sample_alu_inst(rng, p[3], p[1], target)
                    };
                }
            }
            out
        }
        // 3: Randomized-lane x0 non-forwarding traps, FENCE/FENCE.I on ALL lanes 0..3, rs1==rs2 self-ops
        3 => {
            let p = pick_distinct_regs(rng, 7);
            let mut out = [0u32; 4];
            let trap_lane = rng.range_u32(3) as usize; // 0, 1, or 2 writes x0
            let fence_lane = rng.range_u32(4) as usize; // ANY lane 0..3 can be FENCE/FENCE.I
            let mut prev_rd = p[0];
            for w in 0..4 {
                if w == fence_lane && rng.range_u32(2) == 0 {
                    out[w] = sample_fence_inst(rng);
                } else if w == trap_lane {
                    // Writes x0 with non-zero ALU result -> MUST NOT forward!
                    out[w] = sample_alu_inst(rng, 0, p[1], p[2]);
                } else if w == trap_lane + 1 {
                    // Reads x0 in rs1 or rs2 -> MUST see 0!
                    let dst = p[3];
                    out[w] = if rng.range_u32(2) == 0 {
                        sample_alu_inst(rng, dst, 0, prev_rd)
                    } else {
                        sample_r_type_alu(rng, dst, prev_rd, 0)
                    };
                    prev_rd = dst;
                } else {
                    // True 2-reg rs1==rs2 self-op (70% R-type so both rs1 & rs2 are used!)
                    let sr = if w > 0 && rng.range_u32(2) == 0 {
                        prev_rd
                    } else {
                        p[4 + (w % 2)]
                    };
                    let dst = if rng.range_u32(4) == 0 { 0 } else { p[5 + (w % 2)] };
                    out[w] = if rng.range_u32(10) < 7 {
                        sample_r_type_alu(rng, dst, sr, sr)
                    } else {
                        sample_alu_inst(rng, dst, sr, sr)
                    };
                    if dst != 0 {
                        prev_rd = dst;
                    }
                }
            }
            out
        }
        // 4: Multi-STORE windows (1..4 stores, 2-hop base + non-RAW data, dual-RAW store across br_nt, STORE->LOAD)
        4 => {
            let p = pick_distinct_regs(rng, 8);
            let base = p[0];
            regs[base as usize] = 0x0000_D000 + (rng.range_u32(0x2F00) & !3);
            // Mix small loop-counter data values into store data regs too!
            if rng.range_u32(2) == 0 {
                regs[p[3] as usize] = rng.range_u32(256);
                regs[p[5] as usize] = rng.range_u32(256);
            }
            let mut out = [0u32; 4];
            match rng.range_u32(8) {
                // 0: 4 consecutive STOREs in one window!
                0 => {
                    for w in 0..4 {
                        let b = if rng.range_u32(2) == 0 { base } else { p[1] };
                        out[w] = sample_store_inst(rng, p[2 + w], b);
                    }
                }
                // Stack prologue: addi base, base, -frame + 3 stores
                1 => {
                    let frame = -(((1 + rng.range_u32(16)) as i32) * 4);
                    out[0] = enc_i(frame, base, 0, base, 0x13);
                    out[1] = sample_store_inst(rng, p[1], base);
                    out[2] = sample_store_inst(rng, p[2], base);
                    out[3] = sample_store_inst(rng, p[3], base);
                }
                // STORE followed by LOAD in same window (`ld_after_st`)!
                2 => {
                    let st_lane = rng.range_u32(2) as usize; // 0 or 1
                    for w in 0..st_lane {
                        out[w] = sample_alu_inst(rng, p[2], p[3], p[4]);
                    }
                    let val_r = if st_lane > 0 && rng.range_u32(2) == 0 { p[2] } else { p[5] };
                    out[st_lane] = sample_store_inst(rng, val_r, base);
                    let ld_lane = st_lane + 1 + (rng.range_u32((3 - st_lane) as u32) as usize);
                    for w in (st_lane + 1)..ld_lane {
                        out[w] = if rng.range_u32(2) == 0 {
                            sample_store_inst(rng, p[6], base)
                        } else {
                            sample_alu_inst(rng, p[4], p[5], p[6])
                        };
                    }
                    out[ld_lane] = sample_load_inst(rng, p[1], base);
                    for w in (ld_lane + 1)..4 {
                        out[w] = sample_alu_inst(rng, p[3], p[1], p[5]);
                    }
                }
                // 2-hop base-only RAW (`slli + add` + optional WAR!) into STORE with NON-forwarded rs2!
                3 | 4 => {
                    let idx_r = p[1];
                    let addr_r = p[2];
                    let data_r = p[3]; // NON-forwarded!
                    if rng.range_u32(2) == 0 {
                        // L0: slli addr, idx, 2; L1: addi idx, idx, 1 (WAR!); L2: add addr, base, addr; L3: sw data, off(addr)
                        out[0] = enc_r(0x00, 2, idx_r, 1, addr_r, 0x13);
                        out[1] = enc_i(1, idx_r, 0, idx_r, 0x13);
                        out[2] = enc_r(0x00, addr_r, base, 0, addr_r, 0x33);
                        out[3] = sample_store_inst(rng, data_r, addr_r);
                    } else {
                        // L0: slli addr, addr, 2; L1: add addr, base, addr; L2: sw data, off(addr); L3: lw ...
                        out[0] = enc_r(0x00, 1 + rng.range_u32(3), addr_r, 1, addr_r, 0x13);
                        out[1] = enc_r(0x00, addr_r, base, 0, addr_r, 0x33);
                        out[2] = sample_store_inst(rng, data_r, addr_r);
                        out[3] = sample_load_inst(rng, addr_r, base);
                    }
                }
                // Dual-RAW into STORE across a not-taken branch or unrelated ALU (3-lane skip L0->L3.rs2 + L2->L3.rs1!)
                5 => {
                    let data_r = p[1];
                    let addr_r = p[2];
                    out[0] = sample_alu_inst(rng, data_r, data_r, p[4]);
                    out[1] = if rng.range_u32(2) == 0 {
                        let v1 = regs[p[5] as usize];
                        let v2 = regs[p[6] as usize];
                        sample_not_taken_branch(rng, p[5], p[6], v1, v2)
                    } else {
                        sample_alu_inst(rng, p[7], p[5], p[6])
                    };
                    out[2] = sample_alu_inst(rng, addr_r, base, p[4]);
                    out[3] = sample_store_inst(rng, data_r, addr_r);
                }
                // 6: Consecutive SW(fwd) + SW(non-fwd) on close/Hamming-1 registers + trailing LOAD/ALU!
                6 => {
                    let r_fwd = p[1];
                    let r_nofwd = p[2]; // frequently Hamming-1 or adjacent to r_fwd!
                    let base2 = p[3];
                    regs[base2 as usize] = 0x0000_D000 + (rng.range_u32(0x2F00) & !3);
                    out[0] = if rng.range_u32(2) == 0 {
                        let delta = if rng.range_u32(2) == 0 { 1 } else { (rng.range_u32(9) as i32) - 4 };
                        enc_i(delta, r_nofwd, 0, r_fwd, 0x13) // addi r_fwd, r_nofwd, delta
                    } else {
                        sample_alu_inst(rng, r_fwd, r_nofwd, p[4])
                    };
                    if rng.range_u32(2) == 0 {
                        out[1] = sample_store_inst(rng, r_fwd, base);
                        out[2] = sample_store_inst(rng, r_nofwd, base2);
                    } else {
                        out[1] = sample_store_inst(rng, r_nofwd, base2);
                        out[2] = sample_store_inst(rng, r_fwd, base);
                    }
                    out[3] = match rng.range_u32(3) {
                        0 => sample_load_inst(rng, base2, base),
                        1 => sample_store_inst(rng, r_nofwd, base),
                        _ => sample_alu_inst(rng, p[5], r_nofwd, r_fwd),
                    };
                }
                // Mixed ALU producing forwarded data/base + 2 stores
                _ => {
                    out[0] = sample_alu_inst(rng, p[1], p[2], p[3]);
                    out[1] = sample_store_inst(rng, p[1], base);
                    out[2] = sample_alu_inst(rng, p[4], p[1], p[5]);
                    out[3] = sample_store_inst(rng, p[4], base);
                }
            }
            out
        }
        // 5: LOAD barriers at lanes 0..3 (incl. 2+ LOADs `lw; lw`, STORE->LOAD, optional RAW base)
        5 => {
            let p = pick_distinct_regs(rng, 8);
            let load_lane = rng.range_u32(4) as usize;
            let mut out = [0u32; 4];
            let mut base_reg = p[0];
            for w in 0..load_lane {
                if rng.range_u32(3) == 0 {
                    // STORE before LOAD (`ld_after_st`)
                    out[w] = sample_store_inst(rng, p[6], base_reg);
                } else if rng.range_u32(2) == 0 {
                    // Chained base calculation into LOAD
                    let rd = if w + 1 == load_lane { p[1] } else { p[2 + w] };
                    out[w] = if w == 0 && rng.range_u32(3) == 0 {
                        enc_u(sample_u_imm20(rng), rd, 0x37)
                    } else {
                        sample_alu_inst(rng, rd, base_reg, p[5])
                    };
                    base_reg = rd;
                } else {
                    // Independent ALU (breaks positional w-1 -> w.rs1 shortcut!)
                    out[w] = sample_alu_inst(rng, p[2 + w], p[6], p[7]);
                }
            }
            let load_rd = if rng.range_u32(8) == 0 { 0 } else { p[4] };
            out[load_lane] = sample_load_inst(rng, load_rd, base_reg);
            // Deferred lanes after first LOAD: heavily include trailing LOADs (`lw; lw` = 20% in real ELFs!)
            for w in (load_lane + 1)..4 {
                out[w] = match rng.range_u32(4) {
                    0 | 1 => sample_load_inst(rng, p[5 + (w % 2)], p[0]),
                    2 => sample_store_inst(rng, p[4], p[0]),
                    _ => sample_alu_inst(rng, p[5], p[4], p[6]),
                };
            }
            out
        }
        // 6: Branch/Jump speculation & squash (RAW->rs1/rs2/jalr, br_nt->LOAD, br_nt->BRANCH, symmetric pairs)
        6 => {
            let p = pick_distinct_regs(rng, 8);
            let mut out = [0u32; 4];

            let (ba, bb) = match rng.range_u32(7) {
                0 => {
                    let v = match rng.range_u32(3) {
                        0 => rng.range_u32(256),
                        1 => (-(1 + (rng.range_u32(64) as i32))) as u32, // equal negative pair (-k, -k)
                        _ => sample_interesting_u32(rng),
                    };
                    (v, v)
                }
                1 | 2 => sample_msb_conflict_pair(rng),
                3 => {
                    if rng.range_u32(2) == 0 {
                        (0x7FFF_FFFF, 0x8000_0000)
                    } else {
                        (0x8000_0000, 0x7FFF_FFFF)
                    }
                }
                4 | 5 => {
                    // Small loop-counter / index comparisons (0..256, e.g. 3 vs 2, 0x63 vs 0x69, 2 vs 0)
                    let a = rng.range_u32(256);
                    let delta = (rng.range_u32(17) as i32) - 8;
                    let b = if rng.range_u32(4) == 0 {
                        0
                    } else {
                        (a as i32).wrapping_add(delta).max(0) as u32
                    };
                    if rng.range_u32(2) == 0 { (a, b) } else { (b, a) }
                }
                _ => {
                    let a = rng.next_u32();
                    (a, a ^ (1u32 << rng.range_u32(32)))
                }
            };
            regs[p[0] as usize] = ba;
            regs[p[1] as usize] = bb;

            if rng.range_u32(2) == 0 {
                match rng.range_u32(7) {
                    // 4: 3-hop RAW + WAW chain into L3 Branch (e.g. L0->L1(WAW)->L2->L3 branch!)
                    4 => {
                        let r_a = p[2];
                        let r_b = p[3];
                        out[0] = sample_alu_inst(rng, r_a, r_b, p[4]);
                        out[1] = sample_alu_inst(rng, r_a, r_b, r_a); // WAW on r_a!
                        out[2] = sample_alu_inst(rng, r_b, r_a, r_b); // consumes L1's r_a, writes r_b!
                        out[3] = if rng.range_u32(2) == 0 {
                            sample_branch_inst(rng, p[0], r_b)
                        } else {
                            sample_branch_inst(rng, r_b, p[0])
                        };
                    }
                    // 5: Double-branch with NON-forwarded L3 branch + WAR on L1 operand & Hamming-1 distractor writers!
                    5 => {
                        let r_a = p[2]; // distractor written by L0 (frequently Hamming-1 from p[0]/p[1]!)
                        let r_b = p[3]; // read by L1 br_nt, overwritten by L2 (WAR!)
                        let r_c = p[0]; // holds ba
                        let r_d = p[1]; // holds bb
                        let vb = regs[r_b as usize];
                        out[0] = if rng.range_u32(2) == 0 {
                            enc_i(0, r_c, 0, r_a, 0x13) // mv r_a, r_c (value == ba -> false-fwd into r_d flips compare!)
                        } else {
                            sample_alu_inst(rng, r_a, r_c, p[4])
                        };
                        out[1] = sample_not_taken_branch(rng, r_b, r_c, vb, ba);
                        out[2] = if rng.range_u32(2) == 0 {
                            enc_i(0, r_a, 0, r_b, 0x13) // skip-RAW L0->L2 + WAR on r_b!
                        } else {
                            sample_alu_inst(rng, r_b, r_a, p[5])
                        };
                        out[3] = match rng.range_u32(4) {
                            0 => sample_branch_inst(rng, r_c, 0),
                            1 => sample_branch_inst(rng, r_d, r_c),
                            _ => sample_branch_inst(rng, r_c, r_d),
                        };
                    }
                    // 6: 3 independent/close-register ALU writers (L0..L2) + NON-forwarded L3 branch (50% vs zero!)
                    6 => {
                        if rng.range_u32(2) == 0 {
                            regs[p[0] as usize] = 0; // test beqz/bnez when rs1==0 while L0..L2 write non-zero!
                        }
                        for w in 0..3 {
                            let dst = p[2 + w];
                            if rng.range_u32(2) == 0 {
                                let imm = if rng.range_u32(2) == 0 { -1 } else { 1 };
                                out[w] = enc_i(imm, dst, 0, dst, 0x13); // in-place addi dst, dst, +-1
                            } else {
                                out[w] = sample_alu_inst(rng, dst, p[5], p[6]);
                            }
                        }
                        out[3] = match rng.range_u32(4) {
                            0 => sample_branch_inst(rng, p[0], 0),     // bne/beq/blt/bge r, zero
                            1 => sample_branch_inst(rng, 0, p[0]),     // zero vs r
                            2 => sample_branch_inst(rng, p[0], p[1]),  // non-forwarded two-reg branch
                            _ => sample_branch_inst(rng, p[1], p[0]),
                        };
                    }
                    // 0: Not-taken branch at L0 + two producers L1/L2 + second branch at L3 (dual-RAW!)
                    0 => {
                        out[0] = sample_not_taken_branch(rng, p[0], p[1], ba, bb);
                        let hi = sample_u_imm20(rng);
                        if rng.range_u32(2) == 0 {
                            out[1] = enc_u(hi, p[2], 0x37); // lui p2, hi
                            out[2] = enc_u(if rng.range_u32(2) == 0 { hi } else { hi ^ 1 }, p[3], 0x37);
                        } else {
                            out[1] = sample_alu_inst(rng, p[2], p[4], p[5]);
                            out[2] = sample_alu_inst(rng, p[3], p[6], p[7]);
                        }
                        out[3] = sample_branch_inst(rng, p[2], p[3]);
                    }
                    // 1: L0 ALU(rA) -> L1 br_nt -> L2 ALU(skip-RAW from L0!) -> L3 second branch (or L2 second branch!)
                    1 => {
                        let r_a = p[2];
                        let delta = (rng.range_u32(5) as i32) - 2;
                        regs[p[4] as usize] = ba.wrapping_sub(delta as u32);
                        out[0] = enc_i(delta, p[4], 0, r_a, 0x13); // rA == ba
                        out[1] = sample_not_taken_branch(rng, r_a, p[1], ba, bb);
                        if rng.range_u32(2) == 0 {
                            // Double-branch: L1 br_nt -> L2 ALU(skip-RAW L0->L2) -> L3 branch (50% forwarded, 50% non-forwarded!)
                            out[2] = sample_alu_inst(rng, p[3], r_a, p[6]);
                            out[3] = if rng.range_u32(2) == 0 {
                                sample_branch_inst(rng, p[3], p[5])
                            } else {
                                sample_branch_inst(rng, p[4], p[5])
                            };
                        } else {
                            // Consecutive double-branch: L0 ALU -> L1 br_nt -> L2 branch -> L3 ALU
                            out[2] = sample_branch_inst(rng, p[5], p[6]);
                            out[3] = sample_alu_inst(rng, p[7], r_a, p[6]);
                        }
                    }
                    // 2: L0 ALU(rA) + L1 ALU(rB) -> L2 br_nt(reads rA!) -> L3 ALU(skip-RAW from L1 across br_nt!)
                    2 => {
                        let r_a = p[2];
                        let r_b = p[3];
                        let delta = (rng.range_u32(5) as i32) - 2;
                        regs[p[4] as usize] = ba.wrapping_sub(delta as u32);
                        out[0] = enc_i(delta, p[4], 0, r_a, 0x13); // rA == ba
                        out[1] = sample_alu_inst(rng, r_b, p[5], p[6]);
                        out[2] = sample_not_taken_branch(rng, r_a, p[1], ba, bb);
                        out[3] = if rng.range_u32(2) == 0 {
                            sample_r_type_alu(rng, p[7], r_b, p[6])
                        } else {
                            sample_r_type_alu(rng, p[7], p[6], r_b)
                        };
                    }
                    // 3: Not-taken branch followed by LOAD (`br_nt -> ld`) or second BRANCH (`br_nt -> br`)
                    _ => {
                        let br_lane = rng.range_u32(3) as usize; // 0, 1, or 2
                        for w in 0..br_lane {
                            out[w] = sample_alu_inst(rng, p[4 + (w % 2)], p[6], p[7]);
                        }
                        out[br_lane] = sample_not_taken_branch(rng, p[0], p[1], ba, bb);
                        let next_lane = br_lane + 1;
                        if rng.range_u32(2) == 0 {
                            out[next_lane] = sample_load_inst(rng, p[2], p[6]);
                        } else {
                            out[next_lane] = sample_branch_inst(rng, p[1], p[0]);
                        }
                        for w in (next_lane + 1)..4 {
                            out[w] = if rng.range_u32(2) == 0 {
                                sample_store_inst(rng, p[6], p[7])
                            } else {
                                sample_alu_inst(rng, p[5], p[2], p[6])
                            };
                        }
                    }
                }
            } else {
                let br_lane = rng.range_u32(4) as usize;
                let mut cmp_r1 = p[0];
                let mut cmp_r2 = p[1];
                // 0/4: no RAW (40%!), 1: RAW->rs1, 2: RAW->rs2, 3: DUAL-RAW (both rs1 & rs2 forwarded!)
                let feed_roll = if br_lane >= 2 { rng.range_u32(5) } else { rng.range_u32(4) };
                let feed_which = if feed_roll == 4 { 0 } else { feed_roll };
                let prod_lane = if br_lane > 0 {
                    rng.range_u32(br_lane as u32) as usize
                } else {
                    4
                };
                for w in 0..br_lane {
                    if feed_which == 3 && w + 2 == br_lane {
                        let delta = (rng.range_u32(9) as i32) - 4;
                        regs[p[2] as usize] = ba.wrapping_sub(delta as u32);
                        out[w] = enc_i(delta, p[2], 0, p[3], 0x13);
                        cmp_r1 = p[3];
                    } else if feed_which == 3 && w + 1 == br_lane {
                        let delta = (rng.range_u32(9) as i32) - 4;
                        regs[p[4] as usize] = bb.wrapping_sub(delta as u32);
                        out[w] = enc_i(delta, p[4], 0, p[5], 0x13);
                        cmp_r2 = p[5];
                    } else if w == prod_lane && (feed_which == 1 || feed_which == 2) {
                        let delta = (rng.range_u32(9) as i32) - 4;
                        if feed_which == 1 {
                            regs[p[2] as usize] = ba.wrapping_sub(delta as u32);
                            out[w] = if rng.range_u32(3) == 0 {
                                enc_i((rng.range_u32(16) as i32) + 1, p[2], 7, p[3], 0x13) // andi
                            } else {
                                enc_i(delta, p[2], 0, p[3], 0x13)
                            };
                            cmp_r1 = p[3];
                        } else {
                            regs[p[2] as usize] = bb.wrapping_sub(delta as u32);
                            out[w] = enc_i(delta, p[2], 0, p[3], 0x13);
                            cmp_r2 = p[3];
                        }
                    } else {
                        let dst = p[4 + (w % 3)];
                        out[w] = sample_alu_inst(rng, dst, p[6], p[7]);
                    }
                }

                // Emit branch or JAL/JALR (feeding RAW-forwarded cmp_r1 into JALR too!)
                out[br_lane] = if rng.range_u32(4) == 0 {
                    let jrd = if rng.range_u32(3) == 0 { 0 } else { p[5] };
                    if rng.range_u32(2) == 0 && regs[cmp_r1 as usize] != 0 {
                        regs[cmp_r1 as usize] |= 1; // test JALR LSB clearing
                    }
                    sample_jump_inst(rng, jrd, cmp_r1)
                } else {
                    if feed_which != 3 && rng.range_u32(4) == 0 {
                        if feed_which == 1 {
                            cmp_r2 = 0; // RAW->rs1 compared against zero (beqz/bnez)
                        } else if feed_which == 2 {
                            cmp_r1 = 0; // zero compared against RAW->rs2
                        } else if rng.range_u32(2) == 0 {
                            cmp_r2 = 0; // non-forwarded branch against zero!
                        } else {
                            cmp_r1 = 0;
                        }
                    }
                    sample_branch_inst(rng, cmp_r1, cmp_r2)
                };

                for w in (br_lane + 1)..4 {
                    out[w] = match rng.range_u32(6) {
                        0 => sample_store_inst(rng, p[6], p[7]),
                        1 => sample_load_inst(rng, p[5], p[7]),
                        2 => if rng.range_u32(2) == 0 { 0x0010_0073 } else { 0x0000_0073 }, // Squashed EBREAK/ECALL!
                        _ => sample_alu_inst(rng, p[6], p[0], p[1]),
                    };
                }
            }
            out
        }
        // 7: HALT truncation (committed AND squashed ECALL/EBREAK after JAL/JALR/BRANCH/LOAD) & compiler idioms
        7 => {
            let p = pick_distinct_regs(rng, 7);
            let mut out = [0u32; 4];
            match rng.range_u32(4) {
                // 0: Committed ECALL/EBREAK at lane 0..3 followed by mixed LOAD/STORE/BRANCH/JUMP/ALU
                0 => {
                    let h_lane = rng.range_u32(4) as usize;
                    for w in 0..h_lane {
                        out[w] = if w > 0 && rng.range_u32(2) == 0 {
                            sample_alu_inst(rng, p[w], p[w - 1], p[5])
                        } else {
                            sample_alu_inst(rng, p[w], p[4], p[5])
                        };
                    }
                    out[h_lane] = if rng.range_u32(2) == 0 {
                        0x0000_0073 // ECALL
                    } else {
                        0x0010_0073 // EBREAK
                    };
                    for w in (h_lane + 1)..4 {
                        out[w] = match rng.range_u32(5) {
                            0 => sample_load_inst(rng, p[6], p[4]),
                            1 => sample_store_inst(rng, p[5], p[4]),
                            2 => sample_branch_inst(rng, p[4], p[5]),
                            3 => sample_jump_inst(rng, p[6], p[4]),
                            _ => sample_alu_inst(rng, p[6], p[4], p[5]),
                        };
                    }
                }
                // 1: SQUASHED ECALL/EBREAK! Barrier (JAL / JALR / taken-BRANCH / LOAD) at t_lane < h_lane -> halt MUST be false!
                1 => {
                    let t_lane = rng.range_u32(3) as usize; // 0, 1, or 2
                    let h_lane = t_lane + 1 + (rng.range_u32((3 - t_lane) as u32) as usize);
                    for w in 0..t_lane {
                        out[w] = if w == 0 && rng.range_u32(2) == 0 {
                            enc_u(sample_u_imm20(rng), p[0], 0x37) // lui (e.g. startup sp setup)
                        } else {
                            sample_alu_inst(rng, p[w.min(1)], p[0], p[5])
                        };
                    }
                    out[t_lane] = match rng.range_u32(4) {
                        0 => enc_j(((rng.range_u32(1 << 10) as i32) - 512) << 1, p[2]), // JAL (always taken!)
                        1 => enc_i(sample_imm12(rng), p[4], 0, p[2], 0x67),             // JALR (always taken!)
                        2 => sample_load_inst(rng, p[2], p[4]),                         // LOAD (terminates window!)
                        _ => {
                            // Guaranteed taken BEQ (p[5] == p[5])
                            let imm = ((rng.range_u32(512) as i32) - 256) << 1;
                            enc_b(imm, p[5], p[5], 0)
                        }
                    };
                    for w in (t_lane + 1)..4 {
                        if w == h_lane {
                            out[w] = if rng.range_u32(2) == 0 {
                                0x0010_0073 // squashed EBREAK
                            } else {
                                0x0000_0073 // squashed ECALL
                            };
                        } else {
                            out[w] = sample_alu_inst(rng, p[6], p[4], p[5]);
                        }
                    }
                }
                // 2..3: Varied compiler idioms (AUIPC+ADDI+LOAD, loop counter, epilogue JALR)
                _ => match rng.range_u32(3) {
                    0 => {
                        out[0] = enc_u(sample_u_imm20(rng), p[0], 0x17);
                        out[1] = enc_i(sample_imm12(rng), p[0], 0, p[0], 0x13);
                        out[2] = sample_load_inst(rng, p[1], p[0]);
                        out[3] = sample_alu_inst(rng, p[2], p[1], p[3]);
                    }
                    1 => {
                        let (a, b) = sample_msb_conflict_pair(rng);
                        regs[p[0] as usize] = a;
                        regs[p[1] as usize] = b;
                        out[0] = enc_i(1, p[0], 0, p[0], 0x13);
                        out[1] = enc_r(0x00, p[1], p[0], 2, p[2], 0x33);
                        out[2] = enc_b(-8, 0, p[2], 1);
                        out[3] = sample_store_inst(rng, p[0], p[3]);
                    }
                    _ => {
                        out[0] = enc_u(sample_u_imm20(rng), p[0], 0x37);
                        out[1] = enc_i(sample_imm12(rng), p[0], 0, p[0], 0x13);
                        out[2] = enc_i(sample_imm12(rng), p[0], 0, 0, 0x67);
                        out[3] = if rng.range_u32(2) == 0 {
                            0x0010_0073 // squashed EBREAK after JALR!
                        } else {
                            sample_store_inst(rng, p[1], p[2])
                        };
                    }
                },
            }
            out
        }
        // 8: Realistic GCC/Clang mixed windows (hot pool of 4..6 regs + x0 -> natural WAW/WAR/RAW/2-LOAD/br_nt->ld!)
        _ => {
            let pool_sz = 4 + (rng.range_u32(3) as usize); // 4..6 hot registers
            let hot = pick_distinct_regs(rng, pool_sz);
            // Mix realistic GCC/Clang register scales: small loop counters (0..256), RAM pointers, and MSB conflict pairs
            if rng.range_u32(2) == 0 {
                let (ca, cb) = sample_msb_conflict_pair(rng);
                regs[hot[0] as usize] = ca;
                regs[hot[1] as usize] = cb;
            } else {
                let base_small = rng.range_u32(256);
                let delta = (rng.range_u32(13) as i32) - 6;
                regs[hot[0] as usize] = base_small;
                regs[hot[1] as usize] = (base_small as i32).wrapping_add(delta).max(0) as u32;
            }
            for &hr in &hot[2..] {
                match rng.range_u32(3) {
                    0 => regs[hr as usize] = rng.range_u32(256),
                    1 => regs[hr as usize] = 0x0000_0400 + (rng.range_u32(0xFB00) & !3),
                    _ => {}
                }
            }

            let pick_reg = |rng: &mut Rng| -> u32 {
                if rng.range_u32(10) == 0 {
                    0
                } else {
                    hot[rng.range_u32(hot.len() as u32) as usize]
                }
            };

            let mut out = [0u32; 4];
            for w in 0..4 {
                let rd = pick_reg(rng);
                let rs1 = pick_reg(rng);
                let rs2 = pick_reg(rng);
                let roll = rng.range_u32(100);
                out[w] = if roll < 50 {
                    sample_alu_inst(rng, rd, rs1, rs2)
                } else if roll < 70 {
                    sample_load_inst(rng, rd, rs1)
                } else if roll < 85 {
                    sample_store_inst(rng, rs2, rs1)
                } else if roll < 95 {
                    sample_branch_inst(rng, rs1, rs2)
                } else if roll < 98 {
                    sample_jump_inst(rng, rd, rs1)
                } else {
                    sample_fence_inst(rng)
                };
            }
            out
        }
    };

    build_request_from_regs(pc_base, insts, &regs)
}

pub struct WindowTrainingBatch {
    pub pc_base: Vec<u32>,
    pub insts: Vec<u32>,          // [N * 4]
    pub rs1_vals: Vec<u32>,       // [N * 4]
    pub rs2_vals: Vec<u32>,       // [N * 4]
    pub alu_out: Vec<u32>,        // [N * 4]
    pub mem_wdata: Vec<u32>,      // [N * 4]
    pub commit: Vec<u8>,          // [N * 4]
    pub rd_we: Vec<u8>,           // [N * 4]
    pub mem_op: Vec<u8>,          // [N * 4]
    pub next_pc: Vec<u32>,        // [N]
    pub halt: Vec<u8>,            // [N]
    pub alu_out_valid: Vec<u8>,   // [N * 4]
    pub mem_wdata_valid: Vec<u8>, // [N * 4]
    pub op_kinds: Vec<u8>,        // [N * 4]
    pub fwd_rs1: Vec<u8>,         // [N * 4] in 0..=3 (0=none, 1=L0, 2=L1, 3=L2)
    pub fwd_rs2: Vec<u8>,         // [N * 4] in 0..=3 (0=none, 1=L0, 2=L1, 3=L2)
    pub scenario_id: Vec<u8>,     // [N]
}

pub fn generate_window_batch(
    count: usize,
    seed: u64,
    balanced_scenarios: bool,
    scenario_weights: Option<&[f32]>,
) -> WindowTrainingBatch {
    let mut rng = Rng::new(seed);
    let mut b = WindowTrainingBatch {
        pc_base: Vec::with_capacity(count),
        insts: Vec::with_capacity(count * WINDOW_WIDTH),
        rs1_vals: Vec::with_capacity(count * WINDOW_WIDTH),
        rs2_vals: Vec::with_capacity(count * WINDOW_WIDTH),
        alu_out: Vec::with_capacity(count * WINDOW_WIDTH),
        mem_wdata: Vec::with_capacity(count * WINDOW_WIDTH),
        commit: Vec::with_capacity(count * WINDOW_WIDTH),
        rd_we: Vec::with_capacity(count * WINDOW_WIDTH),
        mem_op: Vec::with_capacity(count * WINDOW_WIDTH),
        next_pc: Vec::with_capacity(count),
        halt: Vec::with_capacity(count),
        alu_out_valid: Vec::with_capacity(count * WINDOW_WIDTH),
        mem_wdata_valid: Vec::with_capacity(count * WINDOW_WIDTH),
        op_kinds: Vec::with_capacity(count * WINDOW_WIDTH),
        fwd_rs1: Vec::with_capacity(count * WINDOW_WIDTH),
        fwd_rs2: Vec::with_capacity(count * WINDOW_WIDTH),
        scenario_id: Vec::with_capacity(count),
    };

    // Default weighted training mix across 9 scenarios (including realistic GCC/Clang mix)
    const DEFAULT_WEIGHTS: [f32; NUM_W4_SCENARIOS] =
        [12.0, 20.0, 13.0, 9.0, 8.0, 10.0, 12.0, 4.0, 12.0];

    let mut cdf = [0.0f32; NUM_W4_SCENARIOS];
    let weights_slice: &[f32] = match scenario_weights {
        Some(w) if w.len() == NUM_W4_SCENARIOS => w,
        _ => &DEFAULT_WEIGHTS,
    };
    let mut total_w = 0.0f32;
    for &w in weights_slice {
        total_w += w.max(0.0);
    }
    if total_w <= 0.0 {
        for (i, slot) in cdf.iter_mut().enumerate() {
            *slot = (i + 1) as f32 / (NUM_W4_SCENARIOS as f32);
        }
    } else {
        let mut acc = 0.0f32;
        for i in 0..NUM_W4_SCENARIOS {
            acc += weights_slice[i].max(0.0) / total_w;
            cdf[i] = acc;
        }
        cdf[NUM_W4_SCENARIOS - 1] = 1.0;
    }

    for i in 0..count {
        let scenario = if balanced_scenarios {
            i % NUM_W4_SCENARIOS
        } else {
            let r = rng.next_f32();
            let mut picked = NUM_W4_SCENARIOS - 1;
            for (s, &edge) in cdf.iter().enumerate() {
                if r < edge {
                    picked = s;
                    break;
                }
            }
            picked
        };

        let req = synthesize_window(&mut rng, scenario);
        let out = step_rv32i_window(&req).expect("synthesized W=4 window must be valid");

        b.pc_base.push(req.pc_base);
        b.insts.extend_from_slice(&req.insts);
        b.rs1_vals.extend_from_slice(&req.rs1_vals);
        b.rs2_vals.extend_from_slice(&req.rs2_vals);
        b.alu_out.extend_from_slice(&out.alu_out);
        b.mem_wdata.extend_from_slice(&out.mem_wdata);
        for w in 0..WINDOW_WIDTH {
            b.commit.push(u8::from(out.commit[w]));
            b.rd_we.push(u8::from(out.rd_we[w]));
            b.mem_op.push(out.mem_op[w] as u8);
            b.alu_out_valid.push(u8::from(out.alu_out_valid[w]));
            b.mem_wdata_valid.push(u8::from(out.mem_wdata_valid[w]));
            b.op_kinds.push(out.op_kinds[w]);
            b.fwd_rs1.push(out.fwd_rs1[w]);
            b.fwd_rs2.push(out.fwd_rs2[w]);
        }
        b.next_pc.push(out.next_pc);
        b.halt.push(u8::from(out.halt));
        b.scenario_id.push(scenario as u8);
    }

    let _ = OpKind::Add;
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_window_batch_all_scenarios_and_ood_patterns() {
        let batch = generate_window_batch(NUM_W4_SCENARIOS * 200, 20261223, true, None);
        assert_eq!(batch.pc_base.len(), NUM_W4_SCENARIOS * 200);
        assert_eq!(batch.insts.len(), NUM_W4_SCENARIOS * 200 * 4);
        let mut counts = [0usize; NUM_W4_SCENARIOS];
        let mut squashed_any = false;
        let mut halted_any = false;
        let mut multi_load = 0usize;
        let mut four_stores = 0usize;
        let mut ld_after_st = 0usize;
        let mut br_nt_ld = 0usize;
        let mut br_nt_br = 0usize;
        let mut raw_br_rs2 = 0usize;
        let mut raw_jalr = 0usize;
        let mut squashed_halt = 0usize;
        let mut dual_raw_store = 0usize;
        let mut base_only_raw_store = 0usize;
        let mut hamming1_nonfwd_pairs = 0usize;
        let mut small_branch_offsets = 0usize;
        let mut zero_reg_branches = 0usize;
        let mut nonfwd_l3_branches = 0usize;
        let mut fence_lanes = [0usize; 4];

        for i in 0..batch.pc_base.len() {
            counts[batch.scenario_id[i] as usize] += 1;
            if batch.commit[i * 4 + 3] == 0 {
                squashed_any = true;
            }
            if batch.halt[i] == 1 {
                halted_any = true;
            }
            // Verify commit is ALWAYS a valid contiguous non-empty prefix
            assert_eq!(batch.commit[i * 4], 1);
            let mut n_loads = 0usize;
            let mut n_stores = 0usize;
            let mut seen_store = false;
            let mut prev_br_nt = false;
            for w in 0..4 {
                if w > 0 && batch.commit[i * 4 + w] == 1 {
                    assert_eq!(batch.commit[i * 4 + w - 1], 1);
                }
                let inst = batch.insts[i * 4 + w];
                let op = inst & 0x7F;
                let committed = batch.commit[i * 4 + w] == 1;
                if (inst == 0x0000_0073 || inst == 0x0010_0073) && !committed {
                    let earlier_halt = (0..w).any(|u| {
                        batch.commit[i * 4 + u] == 1
                            && (batch.insts[i * 4 + u] == 0x0000_0073
                                || batch.insts[i * 4 + u] == 0x0010_0073)
                    });
                    if !earlier_halt {
                        assert_eq!(batch.halt[i], 0, "squashed ecall/ebreak must not set halt");
                        squashed_halt += 1;
                    }
                }
                if op == 0x03 {
                    n_loads += 1;
                    if seen_store && committed {
                        ld_after_st += 1;
                    }
                    if prev_br_nt && committed {
                        br_nt_ld += 1;
                    }
                }
                if op == 0x23 && committed {
                    n_stores += 1;
                    seen_store = true;
                    if batch.fwd_rs1[i * 4 + w] != 0 && batch.fwd_rs2[i * 4 + w] != 0 {
                        dual_raw_store += 1;
                    }
                    if batch.fwd_rs1[i * 4 + w] != 0 && batch.fwd_rs2[i * 4 + w] == 0 {
                        base_only_raw_store += 1;
                    }
                }
                if op == 0x63 && committed {
                    if prev_br_nt {
                        br_nt_br += 1;
                    }
                    if batch.fwd_rs2[i * 4 + w] != 0 {
                        raw_br_rs2 += 1;
                    }
                    // Decode signed B-immediate
                    let b12 = ((inst >> 31) & 1) << 12;
                    let b11 = ((inst >> 7) & 1) << 11;
                    let b10_5 = ((inst >> 25) & 0x3F) << 5;
                    let b4_1 = ((inst >> 8) & 0x0F) << 1;
                    let raw_imm = b12 | b11 | b10_5 | b4_1;
                    let imm = ((raw_imm as i32) << 19) >> 19;
                    if (-64..=64).contains(&imm) && imm != 0 {
                        small_branch_offsets += 1;
                    }
                    let b_r1 = (inst >> 15) & 0x1F;
                    let b_r2 = (inst >> 20) & 0x1F;
                    if b_r1 == 0 || b_r2 == 0 {
                        zero_reg_branches += 1;
                    }
                    if w == 3 && batch.fwd_rs1[i * 4 + w] == 0 && batch.fwd_rs2[i * 4 + w] == 0 {
                        nonfwd_l3_branches += 1;
                    }
                }
                // Check Hamming-1 non-forwarding register pairs between earlier rd and current rs1/rs2
                if committed && w > 0 {
                    let cur_r1 = (inst >> 15) & 0x1F;
                    let cur_r2 = (inst >> 20) & 0x1F;
                    for u in 0..w {
                        if batch.rd_we[i * 4 + u] == 1 {
                            let prev_rd = (batch.insts[i * 4 + u] >> 7) & 0x1F;
                            if prev_rd != 0 {
                                if (cur_r1 != 0 && (prev_rd ^ cur_r1).count_ones() == 1)
                                    || (cur_r2 != 0 && (prev_rd ^ cur_r2).count_ones() == 1)
                                {
                                    hamming1_nonfwd_pairs += 1;
                                }
                            }
                        }
                    }
                }
                if op == 0x67 && committed && batch.fwd_rs1[i * 4 + w] != 0 {
                    raw_jalr += 1;
                }
                if op == 0x0F {
                    fence_lanes[w] += 1;
                }
                // Check if this lane was a not-taken branch (committed & next lane also committed)
                prev_br_nt = op == 0x63 && committed && w + 1 < 4 && batch.commit[i * 4 + w + 1] == 1;
                // Scoreboard forwarding source invariant: lane w can only forward from 0..w (values 0..=w)
                assert!(batch.fwd_rs1[i * 4 + w] <= w as u8);
                assert!(batch.fwd_rs2[i * 4 + w] <= w as u8);
            }
            if n_loads >= 2 {
                multi_load += 1;
            }
            if n_stores == 4 {
                four_stores += 1;
            }
        }
        for (s, &c) in counts.iter().enumerate() {
            assert_eq!(c, 200, "scenario {s} mismatch");
        }
        assert!(squashed_any);
        assert!(halted_any);
        assert!(multi_load > 20, "expected 2+ loads in window, got {multi_load}");
        assert!(four_stores > 10, "expected 4-store windows, got {four_stores}");
        assert!(ld_after_st > 10, "expected STORE->LOAD, got {ld_after_st}");
        assert!(br_nt_ld > 5, "expected br_nt->LOAD, got {br_nt_ld}");
        assert!(br_nt_br > 5, "expected br_nt->BRANCH, got {br_nt_br}");
        assert!(raw_br_rs2 > 5, "expected RAW->branch.rs2, got {raw_br_rs2}");
        assert!(raw_jalr > 5, "expected RAW->jalr.rs1, got {raw_jalr}");
        assert!(squashed_halt > 20, "expected squashed ECALL/EBREAK, got {squashed_halt}");
        assert!(dual_raw_store > 15, "expected dual-RAW STORE, got {dual_raw_store}");
        assert!(base_only_raw_store > 20, "expected base-only RAW STORE, got {base_only_raw_store}");
        assert!(hamming1_nonfwd_pairs > 200, "expected Hamming-1 non-forwarding pairs, got {hamming1_nonfwd_pairs}");
        assert!(small_branch_offsets > 50, "expected small PC-relative branch offsets, got {small_branch_offsets}");
        assert!(zero_reg_branches > 20, "expected zero-register branches (beqz/bnez/bltz/bgez), got {zero_reg_branches}");
        assert!(nonfwd_l3_branches > 15, "expected non-forwarded L3 branches, got {nonfwd_l3_branches}");
        for w in 0..4 {
            assert!(fence_lanes[w] > 0, "expected FENCE on lane {w}");
        }
    }
}
