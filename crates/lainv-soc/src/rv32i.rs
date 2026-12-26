//! Complete RV32I unprivileged single-cycle specification + disassembler.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MemOp {
    None = 0,
    Lb = 1,
    Lh = 2,
    Lw = 3,
    Lbu = 4,
    Lhu = 5,
    Sb = 6,
    Sh = 7,
    Sw = 8,
}

impl MemOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Lb),
            2 => Some(Self::Lh),
            3 => Some(Self::Lw),
            4 => Some(Self::Lbu),
            5 => Some(Self::Lhu),
            6 => Some(Self::Sb),
            7 => Some(Self::Sh),
            8 => Some(Self::Sw),
            _ => None,
        }
    }

    pub fn is_load(self) -> bool {
        matches!(self, Self::Lb | Self::Lh | Self::Lw | Self::Lbu | Self::Lhu)
    }

    pub fn is_store(self) -> bool {
        matches!(self, Self::Sb | Self::Sh | Self::Sw)
    }
}

/// Canonical enumeration of all 40 supported RV32I instructions (+ FENCE/ECALL/EBREAK).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum OpKind {
    Lui = 0,
    Auipc = 1,
    Jal = 2,
    Jalr = 3,
    Beq = 4,
    Bne = 5,
    Blt = 6,
    Bge = 7,
    Bltu = 8,
    Bgeu = 9,
    Lb = 10,
    Lh = 11,
    Lw = 12,
    Lbu = 13,
    Lhu = 14,
    Sb = 15,
    Sh = 16,
    Sw = 17,
    Addi = 18,
    Slti = 19,
    Sltiu = 20,
    Xori = 21,
    Ori = 22,
    Andi = 23,
    Slli = 24,
    Srli = 25,
    Srai = 26,
    Add = 27,
    Sub = 28,
    Sll = 29,
    Slt = 30,
    Sltu = 31,
    Xor = 32,
    Srl = 33,
    Sra = 34,
    Or = 35,
    And = 36,
    Ecall = 37,
    Ebreak = 38,
    Fence = 39,
}

pub const ALL_OP_KINDS: [OpKind; 40] = [
    OpKind::Lui,
    OpKind::Auipc,
    OpKind::Jal,
    OpKind::Jalr,
    OpKind::Beq,
    OpKind::Bne,
    OpKind::Blt,
    OpKind::Bge,
    OpKind::Bltu,
    OpKind::Bgeu,
    OpKind::Lb,
    OpKind::Lh,
    OpKind::Lw,
    OpKind::Lbu,
    OpKind::Lhu,
    OpKind::Sb,
    OpKind::Sh,
    OpKind::Sw,
    OpKind::Addi,
    OpKind::Slti,
    OpKind::Sltiu,
    OpKind::Xori,
    OpKind::Ori,
    OpKind::Andi,
    OpKind::Slli,
    OpKind::Srli,
    OpKind::Srai,
    OpKind::Add,
    OpKind::Sub,
    OpKind::Sll,
    OpKind::Slt,
    OpKind::Sltu,
    OpKind::Xor,
    OpKind::Srl,
    OpKind::Sra,
    OpKind::Or,
    OpKind::And,
    OpKind::Ecall,
    OpKind::Ebreak,
    OpKind::Fence,
];

impl OpKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Lui => "lui",
            Self::Auipc => "auipc",
            Self::Jal => "jal",
            Self::Jalr => "jalr",
            Self::Beq => "beq",
            Self::Bne => "bne",
            Self::Blt => "blt",
            Self::Bge => "bge",
            Self::Bltu => "bltu",
            Self::Bgeu => "bgeu",
            Self::Lb => "lb",
            Self::Lh => "lh",
            Self::Lw => "lw",
            Self::Lbu => "lbu",
            Self::Lhu => "lhu",
            Self::Sb => "sb",
            Self::Sh => "sh",
            Self::Sw => "sw",
            Self::Addi => "addi",
            Self::Slti => "slti",
            Self::Sltiu => "sltiu",
            Self::Xori => "xori",
            Self::Ori => "ori",
            Self::Andi => "andi",
            Self::Slli => "slli",
            Self::Srli => "srli",
            Self::Srai => "srai",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Sll => "sll",
            Self::Slt => "slt",
            Self::Sltu => "sltu",
            Self::Xor => "xor",
            Self::Srl => "srl",
            Self::Sra => "sra",
            Self::Or => "or",
            Self::And => "and",
            Self::Ecall => "ecall",
            Self::Ebreak => "ebreak",
            Self::Fence => "fence",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepInput {
    pub inst: u32,
    pub pc: u32,
    pub rs1_val: u32,
    pub rs2_val: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutput {
    pub op_kind: u8,
    pub rd_val: u32,
    pub next_pc: u32,
    pub mem_addr: u32,
    pub mem_wdata: u32,
    pub rd_idx: u8,
    pub rd_we: bool,
    pub mem_op: MemOp,
    pub branch_taken: bool,
    pub halt: bool,
    /// Masks indicating which 32-bit outputs have semantically defined values for this instruction.
    pub rd_val_valid: bool,
    pub mem_addr_valid: bool,
    pub mem_wdata_valid: bool,
}

#[inline]
pub fn rd_field(inst: u32) -> u8 {
    ((inst >> 7) & 0x1F) as u8
}

#[inline]
pub fn rs1_field(inst: u32) -> u8 {
    ((inst >> 15) & 0x1F) as u8
}

#[inline]
pub fn rs2_field(inst: u32) -> u8 {
    ((inst >> 20) & 0x1F) as u8
}

#[inline]
pub fn imm_i(inst: u32) -> u32 {
    ((inst as i32) >> 20) as u32
}

#[inline]
pub fn imm_s(inst: u32) -> u32 {
    let hi = (inst as i32) >> 25;
    let lo = ((inst >> 7) & 0x1F) as i32;
    ((hi << 5) | lo) as u32
}

#[inline]
pub fn imm_b(inst: u32) -> u32 {
    let b12 = ((inst as i32) >> 31) << 12;
    let b11 = (((inst >> 7) & 1) as i32) << 11;
    let b10_5 = (((inst >> 25) & 0x3F) as i32) << 5;
    let b4_1 = (((inst >> 8) & 0x0F) as i32) << 1;
    (b12 | b11 | b10_5 | b4_1) as u32
}

#[inline]
pub fn imm_u(inst: u32) -> u32 {
    inst & 0xFFFF_F000
}

#[inline]
pub fn imm_j(inst: u32) -> u32 {
    let b20 = ((inst as i32) >> 31) << 20;
    let b19_12 = (((inst >> 12) & 0xFF) as i32) << 12;
    let b11 = (((inst >> 20) & 1) as i32) << 11;
    let b10_1 = (((inst >> 21) & 0x3FF) as i32) << 1;
    (b20 | b19_12 | b11 | b10_1) as u32
}

/// Execute a single RV32I instruction given `(inst, pc, rs1_val, rs2_val)`.
pub fn step_rv32i(inp: StepInput) -> Result<StepOutput, String> {
    let inst = inp.inst;
    let pc = inp.pc;
    let rs1 = inp.rs1_val;
    let rs2 = inp.rs2_val;
    let opcode = inst & 0x7F;
    let rd = rd_field(inst);
    let funct3 = (inst >> 12) & 0x07;
    let funct7 = (inst >> 25) & 0x7F;
    let pc4 = pc.wrapping_add(4);

    let mut out = StepOutput {
        op_kind: 0,
        rd_val: 0,
        next_pc: pc4,
        mem_addr: 0,
        mem_wdata: 0,
        rd_idx: rd,
        rd_we: false,
        mem_op: MemOp::None,
        branch_taken: false,
        halt: false,
        rd_val_valid: false,
        mem_addr_valid: false,
        mem_wdata_valid: false,
    };

    match opcode {
        0x37 => {
            // LUI
            out.op_kind = OpKind::Lui as u8;
            out.rd_val = imm_u(inst);
            out.rd_we = rd != 0;
            out.rd_val_valid = true;
        }
        0x17 => {
            // AUIPC
            out.op_kind = OpKind::Auipc as u8;
            out.rd_val = pc.wrapping_add(imm_u(inst));
            out.rd_we = rd != 0;
            out.rd_val_valid = true;
        }
        0x6F => {
            // JAL
            out.op_kind = OpKind::Jal as u8;
            out.rd_val = pc4;
            out.next_pc = pc.wrapping_add(imm_j(inst));
            out.rd_we = rd != 0;
            out.rd_val_valid = true;
            out.branch_taken = true;
        }
        0x67 => {
            // JALR
            if funct3 != 0 {
                return Err(format!("invalid JALR funct3={funct3} in inst=0x{inst:08x}"));
            }
            out.op_kind = OpKind::Jalr as u8;
            out.rd_val = pc4;
            out.next_pc = rs1.wrapping_add(imm_i(inst)) & !1u32;
            out.rd_we = rd != 0;
            out.rd_val_valid = true;
            out.branch_taken = true;
        }
        0x63 => {
            // BRANCH
            let (kind, taken) = match funct3 {
                0 => (OpKind::Beq, rs1 == rs2),
                1 => (OpKind::Bne, rs1 != rs2),
                4 => (OpKind::Blt, (rs1 as i32) < (rs2 as i32)),
                5 => (OpKind::Bge, (rs1 as i32) >= (rs2 as i32)),
                6 => (OpKind::Bltu, rs1 < rs2),
                7 => (OpKind::Bgeu, rs1 >= rs2),
                _ => return Err(format!("invalid BRANCH funct3={funct3} in inst=0x{inst:08x}")),
            };
            out.op_kind = kind as u8;
            out.branch_taken = taken;
            if taken {
                out.next_pc = pc.wrapping_add(imm_b(inst));
            }
        }
        0x03 => {
            // LOAD
            let (kind, mop) = match funct3 {
                0 => (OpKind::Lb, MemOp::Lb),
                1 => (OpKind::Lh, MemOp::Lh),
                2 => (OpKind::Lw, MemOp::Lw),
                4 => (OpKind::Lbu, MemOp::Lbu),
                5 => (OpKind::Lhu, MemOp::Lhu),
                _ => return Err(format!("invalid LOAD funct3={funct3} in inst=0x{inst:08x}")),
            };
            out.op_kind = kind as u8;
            out.mem_op = mop;
            out.mem_addr = rs1.wrapping_add(imm_i(inst));
            out.mem_addr_valid = true;
            out.rd_we = rd != 0;
        }
        0x23 => {
            // STORE
            let (kind, mop) = match funct3 {
                0 => (OpKind::Sb, MemOp::Sb),
                1 => (OpKind::Sh, MemOp::Sh),
                2 => (OpKind::Sw, MemOp::Sw),
                _ => return Err(format!("invalid STORE funct3={funct3} in inst=0x{inst:08x}")),
            };
            out.op_kind = kind as u8;
            out.mem_op = mop;
            out.mem_addr = rs1.wrapping_add(imm_s(inst));
            out.mem_wdata = rs2;
            out.mem_addr_valid = true;
            out.mem_wdata_valid = true;
        }
        0x13 => {
            // OP-IMM
            let imm = imm_i(inst);
            let shamt = (inst >> 20) & 0x1F;
            let (kind, val) = match funct3 {
                0 => (OpKind::Addi, rs1.wrapping_add(imm)),
                2 => (OpKind::Slti, u32::from((rs1 as i32) < (imm as i32))),
                3 => (OpKind::Sltiu, u32::from(rs1 < imm)),
                4 => (OpKind::Xori, rs1 ^ imm),
                6 => (OpKind::Ori, rs1 | imm),
                7 => (OpKind::Andi, rs1 & imm),
                1 if funct7 == 0x00 => (OpKind::Slli, rs1.wrapping_shl(shamt)),
                5 if funct7 == 0x00 => (OpKind::Srli, rs1.wrapping_shr(shamt)),
                5 if funct7 == 0x20 => (OpKind::Srai, ((rs1 as i32).wrapping_shr(shamt)) as u32),
                _ => {
                    return Err(format!(
                        "invalid OP-IMM funct3={funct3} funct7=0x{funct7:02x} in inst=0x{inst:08x}"
                    ))
                }
            };
            out.op_kind = kind as u8;
            out.rd_val = val;
            out.rd_we = rd != 0;
            out.rd_val_valid = true;
        }
        0x33 => {
            // OP (RV32I + RV32M extension when funct7 == 0x01)
            if funct7 == 0x01 {
                let op = crate::mdu::MduOp::from_funct3(funct3 as u8).ok_or_else(|| {
                    format!("invalid RV32M funct3={funct3} in inst=0x{inst:08x}")
                })?;
                out.op_kind = 40 + (op as u8);
                out.rd_val = crate::mdu::eval_rv32m_exact(op, rs1, rs2);
                out.rd_we = rd != 0;
                out.rd_val_valid = true;
            } else {
                let shamt = rs2 & 0x1F;
                let (kind, val) = match (funct3, funct7) {
                    (0, 0x00) => (OpKind::Add, rs1.wrapping_add(rs2)),
                    (0, 0x20) => (OpKind::Sub, rs1.wrapping_sub(rs2)),
                    (1, 0x00) => (OpKind::Sll, rs1.wrapping_shl(shamt)),
                    (2, 0x00) => (OpKind::Slt, u32::from((rs1 as i32) < (rs2 as i32))),
                    (3, 0x00) => (OpKind::Sltu, u32::from(rs1 < rs2)),
                    (4, 0x00) => (OpKind::Xor, rs1 ^ rs2),
                    (5, 0x00) => (OpKind::Srl, rs1.wrapping_shr(shamt)),
                    (5, 0x20) => (OpKind::Sra, ((rs1 as i32).wrapping_shr(shamt)) as u32),
                    (6, 0x00) => (OpKind::Or, rs1 | rs2),
                    (7, 0x00) => (OpKind::And, rs1 & rs2),
                    _ => {
                        return Err(format!(
                            "invalid OP funct3={funct3} funct7=0x{funct7:02x} in inst=0x{inst:08x}"
                        ))
                    }
                };
                out.op_kind = kind as u8;
                out.rd_val = val;
                out.rd_we = rd != 0;
                out.rd_val_valid = true;
            }
        }
        0x0F => {
            // FENCE (funct3=0) / FENCE.I (funct3=1) -> architectural NOP
            if funct3 != 0 && funct3 != 1 {
                return Err(format!(
                    "invalid MISC-MEM funct3={funct3} in inst=0x{inst:08x}"
                ));
            }
            out.op_kind = OpKind::Fence as u8;
            out.rd_idx = rd;
            out.rd_we = false;
        }
        0x73 => {
            // SYSTEM: ECALL / EBREAK
            if inst == 0x0000_0073 {
                out.op_kind = OpKind::Ecall as u8;
                out.halt = true;
            } else if inst == 0x0010_0073 {
                out.op_kind = OpKind::Ebreak as u8;
                out.halt = true;
            } else {
                return Err(format!("unsupported SYSTEM instruction 0x{inst:08x}"));
            }
        }
        _ => return Err(format!("unsupported RV32I opcode 0x{opcode:02x} in inst=0x{inst:08x}")),
    }

    Ok(out)
}

const REG_ABI: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4",
    "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
    "t5", "t6",
];

pub fn reg_name(idx: u8) -> &'static str {
    REG_ABI[(idx & 0x1F) as usize]
}

/// Human-readable disassembly of a single RV32I instruction for CLI/UI inspection.
pub fn disassemble(inst: u32, pc: u32) -> String {
    let opcode = inst & 0x7F;
    let rd = reg_name(rd_field(inst));
    let rs1 = reg_name(rs1_field(inst));
    let rs2 = reg_name(rs2_field(inst));
    let funct3 = (inst >> 12) & 0x07;
    let funct7 = (inst >> 25) & 0x7F;

    match opcode {
        0x37 => format!("lui {rd}, 0x{:x}", imm_u(inst) >> 12),
        0x17 => format!("auipc {rd}, 0x{:x}", imm_u(inst) >> 12),
        0x6F => format!("jal {rd}, 0x{:08x}", pc.wrapping_add(imm_j(inst))),
        0x67 if funct3 == 0 => format!("jalr {rd}, {}({rs1})", imm_i(inst) as i32),
        0x63 => {
            let mn = match funct3 {
                0 => "beq",
                1 => "bne",
                4 => "blt",
                5 => "bge",
                6 => "bltu",
                7 => "bgeu",
                _ => "b?",
            };
            format!("{mn} {rs1}, {rs2}, 0x{:08x}", pc.wrapping_add(imm_b(inst)))
        }
        0x03 => {
            let mn = match funct3 {
                0 => "lb",
                1 => "lh",
                2 => "lw",
                4 => "lbu",
                5 => "lhu",
                _ => "l?",
            };
            format!("{mn} {rd}, {}({rs1})", imm_i(inst) as i32)
        }
        0x23 => {
            let mn = match funct3 {
                0 => "sb",
                1 => "sh",
                2 => "sw",
                _ => "s?",
            };
            format!("{mn} {rs2}, {}({rs1})", imm_s(inst) as i32)
        }
        0x13 => {
            let imm = imm_i(inst) as i32;
            let sh = (inst >> 20) & 0x1F;
            match funct3 {
                0 => format!("addi {rd}, {rs1}, {imm}"),
                2 => format!("slti {rd}, {rs1}, {imm}"),
                3 => format!("sltiu {rd}, {rs1}, {imm}"),
                4 => format!("xori {rd}, {rs1}, {imm}"),
                6 => format!("ori {rd}, {rs1}, {imm}"),
                7 => format!("andi {rd}, {rs1}, {imm}"),
                1 if funct7 == 0x00 => format!("slli {rd}, {rs1}, {sh}"),
                5 if funct7 == 0x00 => format!("srli {rd}, {rs1}, {sh}"),
                5 if funct7 == 0x20 => format!("srai {rd}, {rs1}, {sh}"),
                _ => format!(".word 0x{inst:08x}"),
            }
        }
        0x33 => {
            if let Some(m_disasm) = crate::mdu::disassemble_rv32m(inst) {
                return m_disasm;
            }
            let mn = match (funct3, funct7) {
                (0, 0x00) => "add",
                (0, 0x20) => "sub",
                (1, 0x00) => "sll",
                (2, 0x00) => "slt",
                (3, 0x00) => "sltu",
                (4, 0x00) => "xor",
                (5, 0x00) => "srl",
                (5, 0x20) => "sra",
                (6, 0x00) => "or",
                (7, 0x00) => "and",
                _ => "op?",
            };
            format!("{mn} {rd}, {rs1}, {rs2}")
        }
        0x0F if funct3 == 0 => "fence".to_string(),
        0x0F if funct3 == 1 => "fence.i".to_string(),
        0x73 if inst == 0x0000_0073 => "ecall".to_string(),
        0x73 if inst == 0x0010_0073 => "ebreak".to_string(),
        _ => format!(".word 0x{inst:08x}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_sub_carry_boundaries() {
        // add x3, x1, x2 -> funct7=0, rs2=2, rs1=1, funct3=0, rd=3, opcode=0x33
        let add_inst = (2 << 20) | (1 << 15) | (3 << 7) | 0x33;
        let out = step_rv32i(StepInput {
            inst: add_inst,
            pc: 0x100,
            rs1_val: 0x7FFF_FFFF,
            rs2_val: 1,
        })
        .unwrap();
        assert_eq!(out.rd_val, 0x8000_0000);
        assert_eq!(out.next_pc, 0x104);
        assert!(out.rd_we);

        let sub_inst = (0x20 << 25) | (2 << 20) | (1 << 15) | (3 << 7) | 0x33;
        let out2 = step_rv32i(StepInput {
            inst: sub_inst,
            pc: 0x100,
            rs1_val: 0,
            rs2_val: 1,
        })
        .unwrap();
        assert_eq!(out2.rd_val, 0xFFFF_FFFF);
    }

    #[test]
    fn test_jalr_clears_lsb() {
        // jalr x1, 1(x2)
        let inst = (1 << 20) | (2 << 15) | (1 << 7) | 0x67;
        let out = step_rv32i(StepInput {
            inst,
            pc: 0x40,
            rs1_val: 0x100,
            rs2_val: 0,
        })
        .unwrap();
        assert_eq!(out.rd_val, 0x44);
        assert_eq!(out.next_pc, 0x100);
        assert!(out.branch_taken);
    }

    #[test]
    fn test_signed_vs_unsigned_branch() {
        // blt x1, x2, +8
        let blt = (2 << 20) | (1 << 15) | (4 << 12) | (8 << 7) | 0x63;
        let bltu = (2 << 20) | (1 << 15) | (6 << 12) | (8 << 7) | 0x63;
        let o_s = step_rv32i(StepInput {
            inst: blt,
            pc: 0x20,
            rs1_val: 0xFFFF_FFFF, // -1 signed
            rs2_val: 1,
        })
        .unwrap();
        let o_u = step_rv32i(StepInput {
            inst: bltu,
            pc: 0x20,
            rs1_val: 0xFFFF_FFFF, // max u32
            rs2_val: 1,
        })
        .unwrap();
        assert!(o_s.branch_taken);
        assert_eq!(o_s.next_pc, 0x28);
        assert!(!o_u.branch_taken);
        assert_eq!(o_u.next_pc, 0x24);
    }

    #[test]
    fn test_fence_and_disassemble_validation() {
        let fence = 0x0FF0_000F; // fence iorw, iorw
        let out = step_rv32i(StepInput {
            inst: fence,
            pc: 0x100,
            rs1_val: 123,
            rs2_val: 456,
        })
        .unwrap();
        assert_eq!(out.op_kind, OpKind::Fence as u8);
        assert!(!out.rd_we);
        assert!(!out.rd_val_valid);
        assert_eq!(out.next_pc, 0x104);
        assert_eq!(disassemble(fence, 0x100), "fence");

        // Invalid MISC-MEM funct3=2 must fail
        let bad_fence = (2 << 12) | 0x0F;
        assert!(step_rv32i(StepInput {
            inst: bad_fence,
            pc: 0x100,
            rs1_val: 0,
            rs2_val: 0,
        })
        .is_err());

        // Invalid srli funct7=0x01 and jalr funct3=1 must disassemble as .word
        let bad_srli = (1 << 25) | (5 << 12) | 0x13;
        assert!(disassemble(bad_srli, 0).starts_with(".word"));
        let bad_jalr = (1 << 12) | 0x67;
        assert!(disassemble(bad_jalr, 0).starts_with(".word"));
    }
}
