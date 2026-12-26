"""Self-contained utilities for Track 2 Part 2 mechanistic interpretability (Experiments 7-12).

Read-only analysis helpers over the frozen Lain-V Stage 2 (W = 4) neural CPU.
Does not modify model weights, model code, or Part 1 files.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lainv import _soc
from lainv.model.core_w4 import (
    CTRL_PER_LANE,
    LainVW4Core,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    WINDOW_WIDTH,
)
from lainv.run_elf_w4 import load_w4_core
from lainv.soc_w4 import RustWindowSoc


DEFAULT_CKPT = "runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt"
MASK32 = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# RV32I encoders and bit-field helpers
# ---------------------------------------------------------------------------

def enc_r(f7: int, rs2: int, rs1: int, f3: int, rd: int, op: int = 0x33) -> int:
    return (
        ((f7 & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (op & 0x7F)
    )


def enc_i(imm: int, rs1: int, f3: int, rd: int, op: int = 0x13) -> int:
    return (
        ((imm & 0xFFF) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((rd & 0x1F) << 7)
        | (op & 0x7F)
    )


def enc_s(imm: int, rs2: int, rs1: int, f3: int) -> int:
    u = imm & 0xFFF
    return (
        (((u >> 5) & 0x7F) << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | ((u & 0x1F) << 7)
        | 0x23
    )


def enc_b(imm: int, rs2: int, rs1: int, f3: int) -> int:
    u = imm & ~1
    b12 = (u >> 12) & 1
    b10_5 = (u >> 5) & 0x3F
    b4_1 = (u >> 1) & 0x0F
    b11 = (u >> 11) & 1
    return (
        (b12 << 31)
        | (b10_5 << 25)
        | ((rs2 & 0x1F) << 20)
        | ((rs1 & 0x1F) << 15)
        | ((f3 & 0x7) << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | 0x63
    )


def enc_u(imm20_upper: int, rd: int, op: int) -> int:
    return (imm20_upper & 0xFFFFF000) | ((rd & 0x1F) << 7) | (op & 0x7F)


def enc_j(imm: int, rd: int) -> int:
    u = imm & ~1
    b20 = (u >> 20) & 1
    b10_1 = (u >> 1) & 0x3FF
    b11 = (u >> 11) & 1
    b19_12 = (u >> 12) & 0xFF
    return (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | ((rd & 0x1F) << 7) | 0x6F


def opcode_of(inst: int) -> int:
    return inst & 0x7F


def rd_of(inst: int) -> int:
    return (inst >> 7) & 0x1F


def funct3_of(inst: int) -> int:
    return (inst >> 12) & 0x7


def rs1_of(inst: int) -> int:
    return (inst >> 15) & 0x1F


def rs2_of(inst: int) -> int:
    return (inst >> 20) & 0x1F


def funct7_of(inst: int) -> int:
    return (inst >> 25) & 0x7F


def hamming5(a: int, b: int) -> int:
    return int((a ^ b) & 0x1F).bit_count()


def inst_reads_rs1(inst: int) -> bool:
    op = opcode_of(inst)
    return op in (0x67, 0x63, 0x03, 0x23, 0x13, 0x33)


def inst_reads_rs2(inst: int) -> bool:
    op = opcode_of(inst)
    return op in (0x63, 0x23, 0x33)


def inst_writes_rd(inst: int) -> bool:
    op = opcode_of(inst)
    return op in (0x37, 0x17, 0x6F, 0x67, 0x03, 0x13, 0x33)


# ---------------------------------------------------------------------------
# Reference RV32I window evaluator (matches Rust superscalar.rs oracle)
# ---------------------------------------------------------------------------

def eval_window_ref(
    pc_base: int,
    insts: list[int] | np.ndarray,
    rs1_vals: list[int] | np.ndarray,
    rs2_vals: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Evaluate a W=4 window using Rust `_soc.step_rv32i_fast` for ground truth."""
    alu_out = [0] * 4
    mem_wdata = [0] * 4
    commit = [False] * 4
    rd_we = [False] * 4
    mem_op = [0] * 4
    alu_valid = [False] * 4
    mw_valid = [False] * 4
    fwd_rs1 = [0] * 4
    fwd_rs2 = [0] * 4
    next_pc = (int(pc_base) + 16) & MASK32
    halt = False

    # Track latest committed producer lane+1 (1..3) and value for each reg 1..31
    prod_lane: dict[int, tuple[int, int]] = {}
    for w in range(4):
        inst = int(insts[w]) & MASK32
        pc = (int(pc_base) + 4 * w) & MASK32
        rs1_i = rs1_of(inst)
        rs2_i = rs2_of(inst)
        rd_i = rd_of(inst)

        r1 = int(rs1_vals[w]) & MASK32
        r2 = int(rs2_vals[w]) & MASK32
        if rs1_i == 0:
            r1 = 0
        elif inst_reads_rs1(inst) and rs1_i in prod_lane:
            pl, pv = prod_lane[rs1_i]
            fwd_rs1[w] = pl
            r1 = pv
        if rs2_i == 0:
            r2 = 0
        elif inst_reads_rs2(inst) and rs2_i in prod_lane:
            pl, pv = prod_lane[rs2_i]
            fwd_rs2[w] = pl
            r2 = pv

        # _soc.step_rv32i_fast returns a 13-tuple matching Rust `step_rv32i`:
        # (op_kind, rd_val, next_pc, mem_addr, mw_val, rd_idx, rd_we, mem_op,
        #  branch_taken, halt, rd_val_valid, mem_addr_valid, mw_valid)
        (
            _op_kind,
            o_rd_val,
            o_npc,
            o_maddr,
            o_mwdata,
            o_rd_idx,
            o_rd_we,
            o_mop,
            o_branch,
            o_halt,
            o_rd_val_valid,
            o_mem_addr_valid,
            o_mw_valid,
        ) = _soc.step_rv32i_fast(inst, pc, r1, r2)

        o_rd_val = int(o_rd_val) & MASK32
        o_npc = int(o_npc) & MASK32
        o_maddr = int(o_maddr) & MASK32
        o_mwdata = int(o_mwdata) & MASK32
        o_rd_idx = int(o_rd_idx)
        o_rd_we = bool(o_rd_we)
        o_mop = int(o_mop)
        o_branch = bool(o_branch)
        o_halt = bool(o_halt)

        commit[w] = True
        rd_we[w] = o_rd_we
        mem_op[w] = o_mop

        if o_mem_addr_valid:
            alu_out[w] = o_maddr
            alu_valid[w] = True
        elif o_rd_val_valid:
            alu_out[w] = o_rd_val
            alu_valid[w] = True

        if o_mw_valid:
            mem_wdata[w] = o_mwdata
            mw_valid[w] = True

        next_pc = o_npc
        if o_halt:
            halt = True
            break
        if o_branch:
            break
        if 1 <= o_mop <= 5:  # MemOp::is_load()
            break
        if o_rd_we and o_rd_idx != 0:
            prod_lane[o_rd_idx] = (w + 1, o_rd_val)

    return {
        "alu_out": alu_out,
        "mem_wdata": mem_wdata,
        "commit": commit,
        "rd_we": rd_we,
        "mem_op": mem_op,
        "alu_out_valid": alu_valid,
        "mem_wdata_valid": mw_valid,
        "fwd_rs1": fwd_rs1,
        "fwd_rs2": fwd_rs2,
        "next_pc": next_pc,
        "halt": halt,
    }


def build_torch_batch(
    pc_base: np.ndarray,
    insts: np.ndarray,
    rs1_vals: np.ndarray,
    rs2_vals: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Compute exact ground-truth targets for numpy arrays and move to device."""
    n = pc_base.shape[0]
    alu_out = np.zeros((n, 4), dtype=np.uint32)
    mem_wdata = np.zeros((n, 4), dtype=np.uint32)
    commit = np.zeros((n, 4), dtype=np.bool_)
    rd_we = np.zeros((n, 4), dtype=np.bool_)
    mem_op = np.zeros((n, 4), dtype=np.int64)
    alu_valid = np.zeros((n, 4), dtype=np.bool_)
    mw_valid = np.zeros((n, 4), dtype=np.bool_)
    fwd_rs1 = np.zeros((n, 4), dtype=np.int64)
    fwd_rs2 = np.zeros((n, 4), dtype=np.int64)
    next_pc = np.zeros((n,), dtype=np.uint32)
    halt = np.zeros((n,), dtype=np.bool_)

    for i in range(n):
        r = eval_window_ref(int(pc_base[i]), insts[i], rs1_vals[i], rs2_vals[i])
        alu_out[i] = r["alu_out"]
        mem_wdata[i] = r["mem_wdata"]
        commit[i] = r["commit"]
        rd_we[i] = r["rd_we"]
        mem_op[i] = r["mem_op"]
        alu_valid[i] = r["alu_out_valid"]
        mw_valid[i] = r["mem_wdata_valid"]
        fwd_rs1[i] = r["fwd_rs1"]
        fwd_rs2[i] = r["fwd_rs2"]
        next_pc[i] = r["next_pc"]
        halt[i] = r["halt"]

    return {
        "pc_base": torch.from_numpy(pc_base.astype(np.int64)).to(device),
        "insts": torch.from_numpy(insts.astype(np.int64)).to(device),
        "rs1_vals": torch.from_numpy(rs1_vals.astype(np.int64)).to(device),
        "rs2_vals": torch.from_numpy(rs2_vals.astype(np.int64)).to(device),
        "alu_out": torch.from_numpy(alu_out.astype(np.int64)).to(device),
        "mem_wdata": torch.from_numpy(mem_wdata.astype(np.int64)).to(device),
        "commit": torch.from_numpy(commit).to(device),
        "rd_we": torch.from_numpy(rd_we).to(device),
        "mem_op": torch.from_numpy(mem_op).to(device),
        "alu_out_valid": torch.from_numpy(alu_valid).to(device),
        "mem_wdata_valid": torch.from_numpy(mw_valid).to(device),
        "fwd_rs1": torch.from_numpy(fwd_rs1).to(device),
        "fwd_rs2": torch.from_numpy(fwd_rs2).to(device),
        "next_pc": torch.from_numpy(next_pc.astype(np.int64)).to(device),
        "halt": torch.from_numpy(halt).to(device),
    }


def extract_elf_windows(
    elf_path: str | Path,
    sample_count: int,
    *,
    max_windows: int = 60_000,
    seed: int = 0,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run Rust reference oracle on an ELF and sample evenly-spaced windows."""
    soc = RustWindowSoc()
    soc.load_elf_file(elf_path)
    outcome, trace = soc.run_reference_window(max_windows=max_windows, record_trace=True)
    total = len(trace)
    if total == 0:
        raise RuntimeError(f"No trace windows produced for {elf_path}")

    if sample_count >= total:
        indices = np.arange(total, dtype=np.int64)
    else:
        # Evenly spaced indices across the entire trace (deterministic, covers all phases)
        indices = np.linspace(0, total - 1, num=sample_count, dtype=np.int64)
        # Ensure uniqueness (indices are strictly increasing if sample_count <= total)
        indices = np.unique(indices)

    n = len(indices)
    pc_base = np.zeros((n,), dtype=np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    rs1_vals = np.zeros((n, 4), dtype=np.uint32)
    rs2_vals = np.zeros((n, 4), dtype=np.uint32)
    alu_out = np.zeros((n, 4), dtype=np.uint32)
    mem_wdata = np.zeros((n, 4), dtype=np.uint32)
    commit = np.zeros((n, 4), dtype=np.bool_)
    rd_we = np.zeros((n, 4), dtype=np.bool_)
    mem_op = np.zeros((n, 4), dtype=np.int64)
    alu_valid = np.zeros((n, 4), dtype=np.bool_)
    mw_valid = np.zeros((n, 4), dtype=np.bool_)
    next_pc = np.zeros((n,), dtype=np.uint32)
    halt = np.zeros((n,), dtype=np.bool_)
    has_raw = np.zeros((n, 4), dtype=np.bool_)

    # Initial architectural register state before window 0 is all zeros
    zero_regs = [0] * 32
    for out_i, idx in enumerate(indices.tolist()):
        snap = trace[idx]
        regs_before = zero_regs if idx == 0 else trace[idx - 1]["regs_after"]
        pc_base[out_i] = int(snap["pc_base"]) & MASK32
        for w in range(4):
            ins = int(snap["insts"][w]) & MASK32
            insts[out_i, w] = ins
            rs1_vals[out_i, w] = int(regs_before[rs1_of(ins)]) & MASK32
            rs2_vals[out_i, w] = int(regs_before[rs2_of(ins)]) & MASK32
        alu_out[out_i] = [int(x) & MASK32 for x in snap["alu_out"]]
        mem_wdata[out_i] = [int(x) & MASK32 for x in snap["mem_wdata"]]
        commit[out_i] = [bool(x) for x in snap["commit"]]
        rd_we[out_i] = [bool(x) for x in snap["rd_we"]]
        mem_op[out_i] = [int(x) for x in snap["mem_op"]]
        alu_valid[out_i] = [bool(x) for x in snap["alu_out_valid"]]
        mw_valid[out_i] = [bool(x) for x in snap["mem_wdata_valid"]]
        next_pc[out_i] = int(snap["next_pc"]) & MASK32
        halt[out_i] = bool(snap["halt"])
        has_raw[out_i] = [bool(x) for x in snap["has_raw_hazard"]]

    batch = {
        "pc_base": torch.from_numpy(pc_base.astype(np.int64)).to(device),
        "insts": torch.from_numpy(insts.astype(np.int64)).to(device),
        "rs1_vals": torch.from_numpy(rs1_vals.astype(np.int64)).to(device),
        "rs2_vals": torch.from_numpy(rs2_vals.astype(np.int64)).to(device),
        "alu_out": torch.from_numpy(alu_out.astype(np.int64)).to(device),
        "mem_wdata": torch.from_numpy(mem_wdata.astype(np.int64)).to(device),
        "commit": torch.from_numpy(commit).to(device),
        "rd_we": torch.from_numpy(rd_we).to(device),
        "mem_op": torch.from_numpy(mem_op).to(device),
        "alu_out_valid": torch.from_numpy(alu_valid).to(device),
        "mem_wdata_valid": torch.from_numpy(mw_valid).to(device),
        "next_pc": torch.from_numpy(next_pc.astype(np.int64)).to(device),
        "halt": torch.from_numpy(halt).to(device),
        "has_raw_hazard": torch.from_numpy(has_raw).to(device),
    }
    meta = {
        "elf_path": str(elf_path),
        "total_windows": total,
        "sampled_windows": n,
        "halted": bool(outcome["halted"]),
        "retired_insts": int(outcome["retired_insts"]),
        "seed": seed,
    }
    return batch, meta


def concat_batches(batches: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = batches[0].keys()
    return {k: torch.cat([b[k] for b in batches], dim=0) for k in keys}


# ---------------------------------------------------------------------------
# Model loader & instrumented forward execution (read-only over weights)
# ---------------------------------------------------------------------------

def load_model(ckpt_path: str | Path = DEFAULT_CKPT, device: torch.device | None = None) -> tuple[LainVW4Core, dict[str, Any]]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = {
        "ckpt_path": str(ckpt_path),
        "step": ckpt.get("step"),
        "phase": ckpt.get("phase"),
        "soup": ckpt.get("soup"),
        "has_ema": ckpt.get("ema_state_dict") is not None,
        "model_config": dict(ckpt["model_config"]),
    }
    model = load_w4_core(ckpt_path, device, use_ema=True)
    model.float()
    model.eval()
    meta["num_params"] = sum(p.numel() for p in model.parameters())
    return model, meta


def prepare_inputs(
    model: LainVW4Core,
    pc_base: torch.Tensor,
    insts: torch.Tensor,
    rs1_vals: torch.Tensor,
    rs2_vals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build w0, inst_mem, hoisted CA (k, v), and w0_reinj matching LainVW4Core.forward."""
    bsz = pc_base.shape[0]
    shifts = model._bit_shifts
    lanes = model._lane_ids

    inst_mem = model.encode_instructions(insts)
    ca_layer = model.sublayers[0].cross_attn
    assert ca_layer is not None
    pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

    pc_lanes = (pc_base.unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
    pc_bits = ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
    r1_bits = ((rs1_vals.unsqueeze(-1) >> shifts) & 1).long()
    r2_bits = ((rs2_vals.unsqueeze(-1) >> shifts) & 1).long()
    bit_state = pc_bits | (r1_bits << 1) | (r2_bits << 2)

    w_bits = (
        model.bit_state_emb(bit_state)
        + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
        + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
    ).reshape(bsz, N_BIT_TOKENS, model.config.d_model)
    w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(
        bsz, N_CTRL_TOKENS, model.config.d_model
    )
    pc_base_bits = ((pc_base.unsqueeze(-1) >> shifts) & 1).long()
    w_pc = model.pc_bit_emb(pc_base_bits) + model.pc_pos_emb(shifts).unsqueeze(0)
    w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
    w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
    w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
    return w0, inst_mem, pre_ca_kv, w0_reinj


def attn_forward_detailed(
    attn: Any,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    *,
    precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_scores: bool = False,
    head_v_swap: dict[int, tuple[torch.Tensor, list[int] | None]] | None = None,
    head_z_override: dict[int, tuple[torch.Tensor, list[int] | None]] | None = None,
    head_zero_ablate: set[int] | None = None,
    capture_head_z: set[int] | None = None,
    capture_v: set[int] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact manual MultiheadAttention2D forward exposing QK scores, attn weights, V, and z_head.

    `z_head[h]` is the exact linear residual-stream contribution `ctx_h @ W_O[:, h*Dh:(h+1)*Dh].T`
    (excluding the shared `out_proj.bias`).
    """
    bsz, l_q, d_model = query.shape
    n_h = attn.n_heads
    d_h = attn.head_dim

    q = attn.q_proj(query).view(bsz, l_q, n_h, d_h).transpose(1, 2)
    if attn.q_norm is not None and attn.log_head_scale is not None:
        q = attn.q_norm(q)
        head_mult = attn.log_head_scale.clamp(-2.0, math.log(8.0)).exp().to(q.dtype)
        q = q * head_mult
    if attn.rope_2d is not None:
        q = attn.rope_2d(q)

    if precomputed_kv is not None:
        k, v = precomputed_kv
    else:
        assert key is not None and value is not None
        k, v = attn.project_kv(key, value)

    if head_v_swap:
        v = v.clone()
        for h_idx, (v_donor, tok_idx) in head_v_swap.items():
            if tok_idx is None:
                v[:, h_idx, :, :] = v_donor
            else:
                v[:, h_idx, tok_idx, :] = v_donor[:, tok_idx, :]

    scale = 1.0 / math.sqrt(d_h)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    weights = torch.softmax(scores, dim=-1).to(v.dtype)
    ctx = torch.matmul(weights, v)  # [B, H, L_q, d_h]

    if head_zero_ablate:
        ctx = ctx.clone()
        for h_idx in head_zero_ablate:
            ctx[:, h_idx, :, :] = 0.0

    # If we need per-head z_head capture or override, compute via split W_O slices
    extras: dict[str, Any] = {}
    if need_scores:
        extras["scores"] = scores
        extras["weights"] = weights.float()
    if capture_v:
        extras["v"] = {h: v[:, h, :, :].detach() for h in capture_v}

    if head_z_override or capture_head_z:
        w_o = attn.out_proj.weight  # [d_model, d_model]
        out = torch.zeros((bsz, l_q, d_model), dtype=ctx.dtype, device=ctx.device)
        if attn.out_proj.bias is not None:
            out = out + attn.out_proj.bias.view(1, 1, -1)
        z_dict: dict[int, torch.Tensor] = {}
        for h_idx in range(n_h):
            w_slice = w_o[:, h_idx * d_h : (h_idx + 1) * d_h]  # [d_model, d_h]
            z_h = torch.matmul(ctx[:, h_idx, :, :], w_slice.transpose(0, 1))
            if capture_head_z and h_idx in capture_head_z:
                z_dict[h_idx] = z_h.detach()
            if head_z_override and h_idx in head_z_override:
                z_donor, tok_idx = head_z_override[h_idx]
                if tok_idx is None:
                    z_h = z_donor
                else:
                    z_h = z_h.clone()
                    z_h[:, tok_idx, :] = z_donor[:, tok_idx, :]
            out = out + z_h
        if capture_head_z:
            extras["z_head"] = z_dict
        return out, extras

    flat = ctx.transpose(1, 2).contiguous().view(bsz, l_q, d_model)
    return attn.out_proj(flat), extras


def ffn_forward_detailed(
    ffn: Any,
    x: torch.Tensor,
    *,
    capture_gate: bool = False,
    ablate_neurons: torch.Tensor | list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    x1, x2 = ffn.w12(x).chunk(2, dim=-1)
    gate = F.silu(x1)
    if ablate_neurons is not None:
        gate_eff = gate.clone()
        gate_eff[:, :, ablate_neurons] = 0.0
    else:
        gate_eff = gate
    out = ffn.w3(gate_eff * x2)
    return out, (gate.detach() if capture_gate else None)


def get_loop_emb(model: LainVW4Core, step_idx: int, mode: str = "clamp_last") -> torch.Tensor:
    """Return loop embedding [D] for step_idx without modifying model weights."""
    n_trained = model.config.num_loops  # 12
    if step_idx < n_trained:
        return model.loop_step_emb(torch.tensor(step_idx, device=model._loop_ids.device, dtype=torch.long))
    if mode == "clamp_last":
        return model.loop_step_emb(torch.tensor(n_trained - 1, device=model._loop_ids.device, dtype=torch.long))
    if mode == "zero_after_12":
        return torch.zeros(model.config.d_model, device=model._loop_ids.device, dtype=model.loop_step_emb.weight.dtype)
    if mode == "raw_untrained":
        idx = min(step_idx, model.loop_step_emb.num_embeddings - 1)
        return model.loop_step_emb(torch.tensor(idx, device=model._loop_ids.device, dtype=torch.long))
    raise ValueError(f"Unknown loop_emb mode: {mode}")


@torch.no_grad()
def readout_dict(model: LainVW4Core, w: torch.Tensor) -> dict[str, torch.Tensor]:
    ro = model._readout(w)
    shifts = model._bit_shifts
    return {
        "alu_logits": ro[0].float(),
        "mem_wdata_logits": ro[1].float(),
        "commit_logits": ro[2].float(),
        "rd_we_logits": ro[3].float(),
        "mem_op_logits": ro[4].float(),
        "next_pc_logits": ro[5].float(),
        "halt_logit": ro[6].float(),
        "fwd_rs1_logits": ro[7].float(),
        "fwd_rs2_logits": ro[8].float(),
        "alu_out": ((ro[0] > 0).long() << shifts).sum(dim=-1),
        "mem_wdata": ((ro[1] > 0).long() << shifts).sum(dim=-1),
        "commit": ro[2] > 0,
        "rd_we": ro[3] > 0,
        "mem_op": ro[4].argmax(dim=-1),
        "next_pc": ((ro[5] > 0).long() << shifts).sum(dim=-1),
        "halt": ro[6] > 0,
        "fwd_rs1": ro[7].argmax(dim=-1),
        "fwd_rs2": ro[8].argmax(dim=-1),
    }


@torch.no_grad()
def eval_metrics_vs_targets(
    pred: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    shifts: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute strict per-window exact match, per-lane ALU EM, bit acc, and signed margins."""
    pc_ok = pred["next_pc"] == targets["next_pc"]
    halt_ok = pred["halt"] == targets["halt"]
    com_ok = (pred["commit"] == targets["commit"]).all(dim=-1)
    we_ok = (pred["rd_we"] == targets["rd_we"]).all(dim=-1)
    mop_ok = (pred["mem_op"] == targets["mem_op"]).all(dim=-1)
    alu_lane_ok = (~targets["alu_out_valid"]) | (pred["alu_out"] == targets["alu_out"])
    alu_ok = alu_lane_ok.all(dim=-1)
    mw_lane_ok = (~targets["mem_wdata_valid"]) | (pred["mem_wdata"] == targets["mem_wdata"])
    mw_ok = mw_lane_ok.all(dim=-1)
    all_ok = pc_ok & halt_ok & com_ok & we_ok & mop_ok & alu_ok & mw_ok

    def _bin_m(logits: torch.Tensor, bits01: torch.Tensor) -> torch.Tensor:
        return logits.float() * (bits01.float() * 2.0 - 1.0)

    inf_val = torch.tensor(1e6, device=pc_ok.device, dtype=torch.float32)
    t_alu_bits = (targets["alu_out"].unsqueeze(-1) >> shifts) & 1
    t_mw_bits = (targets["mem_wdata"].unsqueeze(-1) >> shifts) & 1
    t_pc_bits = (targets["next_pc"].unsqueeze(-1) >> shifts) & 1

    m_alu_all = _bin_m(pred["alu_logits"], t_alu_bits)
    m_alu = torch.where(targets["alu_out_valid"].unsqueeze(-1), m_alu_all, inf_val).amin(dim=(1, 2))
    m_mw = torch.where(
        targets["mem_wdata_valid"].unsqueeze(-1), _bin_m(pred["mem_wdata_logits"], t_mw_bits), inf_val
    ).amin(dim=(1, 2))
    m_pc = _bin_m(pred["next_pc_logits"], t_pc_bits).amin(dim=1)
    m_com = _bin_m(pred["commit_logits"], targets["commit"]).amin(dim=1)
    m_we = _bin_m(pred["rd_we_logits"], targets["rd_we"]).amin(dim=1)
    m_halt = _bin_m(pred["halt_logit"], targets["halt"])

    bsz = pred["mem_op_logits"].shape[0]
    mop_l = pred["mem_op_logits"].reshape(-1, 9)
    mop_t = targets["mem_op"].long().reshape(-1)
    true_mop = mop_l.gather(1, mop_t.unsqueeze(1)).squeeze(1)
    other_mop = mop_l.masked_fill(F.one_hot(mop_t, 9).bool(), -1e9).amax(dim=1)
    m_mop = (true_mop - other_mop).view(bsz, WINDOW_WIDTH).amin(dim=1)

    min_margin = torch.stack([m_alu, m_mw, m_pc, m_com, m_we, m_halt, m_mop], dim=1).amin(dim=1)
    # Mean margin over valid alu_out bits (+ next_pc if no valid alu_out)
    valid_sum = targets["alu_out_valid"].float().sum(dim=1) * 32.0 + 32.0
    mean_margin = (
        (m_alu_all * targets["alu_out_valid"].float().unsqueeze(-1)).sum(dim=(1, 2))
        + _bin_m(pred["next_pc_logits"], t_pc_bits).sum(dim=1)
    ) / valid_sum

    return {
        "all_ok": all_ok,
        "alu_ok": alu_ok,
        "alu_lane_ok": alu_lane_ok,
        "pc_ok": pc_ok,
        "min_margin": min_margin,
        "mean_margin": mean_margin,
        "alu_bit_margins": m_alu_all,
    }


@torch.no_grad()
def verify_instrumented_forward(model: LainVW4Core, device: torch.device) -> float:
    """Assert exact numerical agreement between attn_forward_detailed and LainVW4Core.forward."""
    rng = np.random.default_rng(42)
    pc = torch.from_numpy((rng.integers(0x100, 0x1000, size=8, dtype=np.uint32) << 2).astype(np.int64)).to(device)
    insts = torch.full((8, 4), enc_r(0, 2, 1, 0, 3), dtype=torch.long, device=device)
    r1 = torch.from_numpy(rng.integers(0, 1 << 32, size=(8, 4), dtype=np.uint64).astype(np.int64)).to(device)
    r2 = torch.from_numpy(rng.integers(0, 1 << 32, size=(8, 4), dtype=np.uint64).astype(np.int64)).to(device)
    ref = model(pc, insts, r1, r2)

    w, inst_mem, pre_ca_kv, w0_reinj = prepare_inputs(model, pc, insts, r1, r2)
    for step_idx in range(model.config.num_loops):
        if step_idx > 0:
            w = w + w0_reinj
        w = w + get_loop_emb(model, step_idx, "clamp_last").view(1, 1, -1)
        for sub_idx, sub in enumerate(model.sublayers):
            if sub.cross_attn is not None and sub.norm_ca is not None:
                ca_out, _ = attn_forward_detailed(
                    sub.cross_attn,
                    sub.norm_ca(w),
                    precomputed_kv=pre_ca_kv,
                    need_scores=(step_idx == 0),
                    capture_head_z={0, 2} if step_idx == 0 else None,
                )
                w = w + ca_out
            h_sa = sub.norm_sa(w)
            sa_out, _ = attn_forward_detailed(
                sub.self_attn,
                h_sa,
                h_sa,
                h_sa,
                need_scores=(step_idx == 5),
                capture_head_z={2} if (step_idx == 5 and sub_idx == 0) else None,
            )
            w = w + sa_out
            ffn_out, _ = ffn_forward_detailed(sub.ffn, sub.norm_ffn(w), capture_gate=(step_idx == 3))
            w = w + ffn_out
    ro = model._readout(w)
    max_diff = float((ro[0].float() - ref.alu_out_logits.float()).abs().max().item())
    if max_diff > 1e-4:
        raise AssertionError(f"Instrumented forward mismatch vs reference: max_diff={max_diff}")
    return max_diff


# ---------------------------------------------------------------------------
# Statistical helpers (pure NumPy / PyTorch, no scipy/sklearn required)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float]:
    if n <= 0:
        return {"p": 0.0, "lo": 0.0, "hi": 1.0, "k": int(k), "n": int(n)}
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    return {
        "p": round(float(p), 6),
        "lo": round(float(max(0.0, center - half)), 6),
        "hi": round(float(min(1.0, center + half)), 6),
        "k": int(k),
        "n": int(n),
    }


def bootstrap_mean_ci(
    vals: np.ndarray, *, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.shape[0]
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n == 1 or std == 0.0:
        return {"mean": round(mean, 6), "std": round(std, 6), "lo": round(mean, 6), "hi": round(mean, 6), "n": int(n)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "lo": round(float(lo), 6),
        "hi": round(float(hi), 6),
        "n": int(n),
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    sx = x[order]
    n = len(sx)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    if xf.size < 2:
        return 0.0
    xc = xf - xf.mean()
    yc = yf - yf.mean()
    den = float(np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
    if den < 1e-15:
        return 0.0
    return float(np.dot(xc, yc) / den)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    if xf.size < 2:
        return 0.0
    return pearson_r(_average_ranks(xf), _average_ranks(yf))


def corr_with_ci(x: np.ndarray, y: np.ndarray, *, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    pr = pearson_r(xf, yf)
    sr = spearman_rho(xf, yf)
    n = xf.size
    if n < 4:
        return {"pearson_r": round(pr, 6), "spearman_rho": round(sr, 6), "pearson_lo": pr, "pearson_hi": pr, "spearman_lo": sr, "spearman_hi": sr, "n": int(n)}
    rng = np.random.default_rng(seed)
    p_bs = np.empty(n_boot, dtype=np.float64)
    s_bs = np.empty(n_boot, dtype=np.float64)
    # Fisher-z analytic CI for Pearson as cross-check is fast; bootstrap for Spearman (subsample if huge)
    sub_n = min(n, 2000)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=sub_n)
        xb, yb = xf[idx], yf[idx]
        p_bs[b] = pearson_r(xb, yb)
        s_bs[b] = spearman_rho(xb, yb)
    plo, phi = np.percentile(p_bs, [2.5, 97.5])
    slo, shi = np.percentile(s_bs, [2.5, 97.5])
    return {
        "pearson_r": round(pr, 6),
        "pearson_lo": round(float(plo), 6),
        "pearson_hi": round(float(phi), 6),
        "spearman_rho": round(sr, 6),
        "spearman_lo": round(float(slo), 6),
        "spearman_hi": round(float(shi), 6),
        "n": int(n),
    }


def binary_auroc_vectorized(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute exact tie-aware one-vs-rest AUROC for scores [N, D] vs binary labels [N]."""
    y = np.asarray(labels, dtype=np.bool_)
    n, d = scores.shape
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.full(d, 0.5, dtype=np.float64)
    # Vectorized 2D sort + tie averaging via forward/backward group bounds
    order = np.argsort(scores, axis=0, kind="mergesort")
    s_sorted = np.take_along_axis(scores, order, axis=0)
    y_sorted = y[order]
    # Fast exact rank with average ties: compute min-rank and max-rank per tied block
    is_new = np.ones((n, d), dtype=np.bool_)
    is_new[1:, :] = s_sorted[1:, :] != s_sorted[:-1, :]
    ranks_1 = np.arange(1, n + 1, dtype=np.float64)[:, None]
    has_ties = (~is_new[1:, :]).any(axis=0)
    # Start index (1-based) of each run via running max; end index via reversed min
    pos_sum = np.where(y_sorted, ranks_1, 0.0).sum(axis=0)
    if has_ties.any():
        tie_cols = np.flatnonzero(has_ties)
        for j in tie_cols:
            s_col = s_sorted[:, j]
            y_ord = y_sorted[:, j]
            eq = np.flatnonzero(s_col[1:] == s_col[:-1])
            ranks = np.arange(1, n + 1, dtype=np.float64)
            i = 0
            while i < eq.size:
                start = int(eq[i])
                end = start + 1
                while i + 1 < eq.size and eq[i + 1] == end:
                    end += 1
                    i += 1
                ranks[start : end + 1] = 0.5 * (start + end) + 1.0
                i += 1
            pos_sum[j] = ranks[y_ord].sum()
    denom = float(n_pos * n_neg)
    pos_const = n_pos * (n_pos + 1) / 2.0
    return (pos_sum - pos_const) / denom


def anova_f_eta2_vectorized(X: np.ndarray, y: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """One-way ANOVA F-statistic and eta^2 for X [N, D] across integer class labels y [N]."""
    Xf = np.asarray(X, dtype=np.float64)
    n, d = Xf.shape
    grand = Xf.mean(axis=0)
    ss_between = np.zeros(d, dtype=np.float64)
    ss_within = np.zeros(d, dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        nc = int(mask.sum())
        if nc == 0:
            continue
        xc = Xf[mask]
        mc = xc.mean(axis=0)
        ss_between += nc * (mc - grand) ** 2
        diff = xc - mc
        ss_within += (diff * diff).sum(axis=0)
    ss_total = ss_between + ss_within
    eta2 = np.where(ss_total > 1e-18, ss_between / np.maximum(ss_total, 1e-18), 0.0)
    df_b = max(n_classes - 1, 1)
    df_w = max(n - n_classes, 1)
    ms_b = ss_between / df_b
    ms_w = ss_within / df_w
    f_stat = np.where(ms_w > 1e-18, ms_b / np.maximum(ms_w, 1e-18), 0.0)
    return f_stat, eta2


def ridge_probe_binary(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
) -> dict[str, Any]:
    """Ridge linear probe predicting binary matrix Y [N, K] from X [N, D].

    Standardizes X using train stats only; selects best alpha on an inner 80/20 split of train.
    """
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    Ytr = np.asarray(Y_tr, dtype=np.float64)
    Yte = np.asarray(Y_te, dtype=np.float64)
    if Ytr.ndim == 1:
        Ytr = Ytr[:, None]
        Yte = Yte[:, None]

    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xtr_s = (Xtr - mu) / sd
    Xte_s = (Xte - mu) / sd

    y_mu = Ytr.mean(axis=0, keepdims=True)
    Ytr_c = Ytr - y_mu

    n_tr = Xtr_s.shape[0]
    n_fit = max(1, int(0.8 * n_tr))
    Xf, Xv = Xtr_s[:n_fit], Xtr_s[n_fit:]
    Yf, Yv = Ytr_c[:n_fit], Ytr[n_fit:]
    d = Xf.shape[1]
    eye = np.eye(d, dtype=np.float64)

    best_alpha = alphas[0]
    best_mse = float("inf")
    xtx_f = Xf.T @ Xf
    xty_f = Xf.T @ Yf
    for alpha in alphas:
        w = np.linalg.solve(xtx_f + alpha * eye, xty_f)
        pred_v = Xv @ w + y_mu
        mse = float(np.mean((pred_v - Yv) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    w_full = np.linalg.solve(Xtr_s.T @ Xtr_s + best_alpha * eye, Xtr_s.T @ Ytr_c)
    pred_te = Xte_s @ w_full + y_mu
    pred_bin = (pred_te >= 0.5).astype(np.float64)
    per_bit_acc = (pred_bin == Yte).mean(axis=0)
    # R^2 per target
    ss_res = ((pred_te - Yte) ** 2).sum(axis=0)
    ss_tot = ((Yte - Yte.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    r2 = np.where(ss_tot > 1e-12, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 0.0)
    return {
        "alpha": float(best_alpha),
        "mean_acc": round(float(per_bit_acc.mean()), 6),
        "min_acc": round(float(per_bit_acc.min()), 6),
        "max_acc": round(float(per_bit_acc.max()), 6),
        "per_bit_acc": [round(float(x), 5) for x in per_bit_acc],
        "mean_r2": round(float(r2.mean()), 6),
        "n_train": int(Xtr.shape[0]),
        "n_test": int(Xte.shape[0]),
    }


def ridge_probe_multiclass(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0),
) -> dict[str, Any]:
    """Multi-class one-vs-rest Ridge linear probe with train-only scaling and inner alpha selection."""
    Xtr = np.asarray(X_tr, dtype=np.float64)
    Xte = np.asarray(X_te, dtype=np.float64)
    Ytr = np.eye(n_classes, dtype=np.float64)[y_tr]
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xtr_s = (Xtr - mu) / sd
    Xte_s = (Xte - mu) / sd
    y_mu = Ytr.mean(axis=0, keepdims=True)
    Ytr_c = Ytr - y_mu

    n_fit = max(1, int(0.8 * Xtr_s.shape[0]))
    Xf, Xv = Xtr_s[:n_fit], Xtr_s[n_fit:]
    Yf, yv = Ytr_c[:n_fit], y_tr[n_fit:]
    eye = np.eye(Xtr_s.shape[1], dtype=np.float64)
    xtx_f = Xf.T @ Xf
    xty_f = Xf.T @ Yf

    best_alpha = alphas[0]
    best_acc = -1.0
    for alpha in alphas:
        w = np.linalg.solve(xtx_f + alpha * eye, xty_f)
        acc = float(((Xv @ w + y_mu).argmax(axis=1) == yv).mean())
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    w_full = np.linalg.solve(Xtr_s.T @ Xtr_s + best_alpha * eye, Xtr_s.T @ Ytr_c)
    pred = (Xte_s @ w_full + y_mu).argmax(axis=1)
    k = int((pred == y_te).sum())
    ci = wilson_ci(k, int(len(y_te)))
    return {
        "alpha": float(best_alpha),
        "acc": ci["p"],
        "ci_lo": ci["lo"],
        "ci_hi": ci["hi"],
        "chance": round(1.0 / n_classes, 6),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }


def ols_fit_stats(x: np.ndarray, y: np.ndarray, *, model_name: str) -> dict[str, Any]:
    """Fit simple 1D linear OLS y = a + b*phi(x) and return R^2, MSE, AIC, BIC."""
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    n = xf.size
    if model_name == "linear":
        phi = xf
        k = 2
    elif model_name == "log2_plus1":
        phi = np.log2(xf + 1.0)
        k = 2
    elif model_name == "log2_pos":
        phi = np.log2(np.maximum(xf, 1.0))
        k = 2
    elif model_name == "sqrt":
        phi = np.sqrt(np.maximum(xf, 0.0))
        k = 2
    elif model_name == "constant":
        phi = np.zeros_like(xf)
        k = 1
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    if k == 1:
        a = float(yf.mean())
        b = 0.0
        yhat = np.full_like(yf, a)
    else:
        X = np.stack([np.ones(n, dtype=np.float64), phi], axis=1)
        coef, *_ = np.linalg.lstsq(X, yf, rcond=None)
        a, b = float(coef[0]), float(coef[1])
        yhat = X @ coef

    resid = yf - yhat
    mse = float(np.mean(resid * resid))
    ss_tot = float(np.sum((yf - yf.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid * resid)) / ss_tot if ss_tot > 1e-12 else 0.0
    mse_safe = max(mse, 1e-12)
    aic = n * math.log(mse_safe) + 2 * k
    bic = n * math.log(mse_safe) + k * math.log(max(n, 1))
    return {
        "model": model_name,
        "a": round(a, 6),
        "b": round(b, 6),
        "r2": round(r2, 6),
        "mse": round(mse, 6),
        "rmse": round(math.sqrt(mse), 6),
        "aic": round(aic, 4),
        "bic": round(bic, 4),
        "n": int(n),
        "k": int(k),
        "pred": [round(float(v), 4) for v in yhat],
    }
