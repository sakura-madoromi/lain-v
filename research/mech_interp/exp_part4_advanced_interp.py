"""Track 2 Part 4: Advanced Mechanistic Interpretability on Frozen Lain-V W=4 Neural CPU.

Six analyses (read-only over frozen `runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt`):
  1. Tuned Lens + Exact Additive DLA (`data/part4_tuned_lens_dla.json`)
  2. Weight-Space Zero-Data QK/OV Bilinear & 2D-RoPE Spectrum (`data/part4_weight_space.json`)
  3. EAP-IG + Path Patching Minimal Sufficient Circuit (`data/part4_eap_circuit.json`)
  4. Boundless DAS Subspace Alignment & Dual-RAW Collision (`data/part4_das_subspace.json`)
  5. Recurrent Jacobian Spectral Analysis (`data/part4_jacobian_spectrum.json`)
  6. Cross-Loop Transcoder (CLT) vs Single-Step TC (`data/part4_cross_loop_tc.json`)

Usage:
  PYTHONPATH=python .venv/bin/python \
      research/mech_interp/exp_part4_advanced_interp.py --analyses 1,2,3,4,5,6
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    DEFAULT_CKPT,
    DEFAULT_ELFS,
    bit_slot,
    bootstrap_ci,
    bootstrap_paired_diff,
    build_window_batch,
    collect_elf_windows,
    concat_batches,
    enc_add,
    enc_addi,
    enc_and,
    enc_andi,
    enc_or,
    enc_ori,
    enc_sll,
    enc_slli,
    enc_slt,
    enc_sra,
    enc_srai,
    enc_srl,
    enc_srli,
    enc_sub,
    enc_xor,
    enc_xori,
    lane_bit_slots,
    load_frozen_w4,
    pearson_r,
    slice_batch,
    spearman_rho,
    summarize_binary,
    wilson_ci,
)
from lainv.model.core_w4 import (
    CTRL_PER_LANE,
    LainVW4Core,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    N_PC_TOKENS,
    TOTAL_WORK_SLOTS,
    WINDOW_WIDTH,
)
from lainv.model.rope_2d import MultiheadAttention2D
from lainv.soc_w4 import compute_w4_exact_match, generate_w4_batch, numpy_w4_batch_to_torch

MASK32 = 0xFFFFFFFF
SEED_BASE = 20260400


# ---------------------------------------------------------------------------
# JSON, stats, and forward helpers
# ---------------------------------------------------------------------------


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return round(v, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    return obj


def _write_json(out_dir: Path, filename: str, payload: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean_json(payload), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"  [saved] {path} ({path.stat().st_size / 1024:.1f} KiB)", flush=True)


def _set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_alu_op(rng: np.random.Generator, rd: int, rs1: int, rs2: int, *, include_shifts: bool = False) -> int:
    ops = [enc_add, enc_sub, enc_xor, enc_or, enc_and]
    if include_shifts:
        ops = ops + [enc_sll, enc_srl, enc_sra, enc_slt]
    fn = ops[int(rng.integers(0, len(ops)))]
    return fn(rd, rs1, rs2)


def _rand_u32(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 1 << 32, dtype=np.uint64))


def _hamming5(a: int, b: int) -> int:
    return int((a ^ b) & 0x1F).bit_count()


def _effective_rank(sv: np.ndarray) -> float:
    s = np.asarray(sv, dtype=np.float64)
    s = np.maximum(s, 0.0)
    tot = float(s.sum())
    if tot <= 0.0:
        return 0.0
    p = s / tot
    p = p[p > 0.0]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _participation_ratio(sv: np.ndarray) -> float:
    s2 = np.asarray(sv, dtype=np.float64) ** 2
    denom = float(np.sum(s2 * s2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(s2) ** 2) / denom)


def _auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Fast exact AUROC using average ranks (matches Mann-Whitney U)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.bool_).reshape(-1)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    u1 = float(ranks[y].sum()) - n1 * (n1 + 1) / 2.0
    return float(u1 / (n1 * n0))


def _prepare_w0(
    model: LainVW4Core,
    pc_base: torch.Tensor,
    insts: torch.Tensor,
    rs1_vals: torch.Tensor,
    rs2_vals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    bsz = pc_base.shape[0]
    shifts = model._bit_shifts
    lanes = model._lane_ids
    inst_mem = model.encode_instructions(insts)
    ca_layer = model.sublayers[0].cross_attn
    assert ca_layer is not None
    pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

    pc_lanes = (pc_base.unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & 0xFFFFFFFF
    bit_state = (
        ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
        | (((rs1_vals.unsqueeze(-1) >> shifts) & 1).long() << 1)
        | (((rs2_vals.unsqueeze(-1) >> shifts) & 1).long() << 2)
    )
    w_bits = (
        model.bit_state_emb(bit_state)
        + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
        + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
    ).reshape(bsz, N_BIT_TOKENS, model.config.d_model)
    w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(
        bsz, N_CTRL_TOKENS, model.config.d_model
    )
    w_pc = model.pc_bit_emb(((pc_base.unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(
        shifts
    ).unsqueeze(0)
    w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
    w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
    w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
    return w0, w0_reinj, pre_ca_kv


def _mha_explicit_per_head(
    mha: MultiheadAttention2D,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    *,
    precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit matmul-softmax-matmul MHA returning `(ctx [B,H,L,dh], out [B,L,D])`."""
    bsz, l_q, _ = query.shape
    q = mha.q_proj(query).view(bsz, l_q, mha.n_heads, mha.head_dim).transpose(1, 2)
    if mha.q_norm is not None and mha.log_head_scale is not None:
        q = mha.q_norm(q)
        head_mult = mha.log_head_scale.clamp(-2.0, math.log(8.0)).exp().to(q.dtype)
        q = q * head_mult
    if mha.rope_2d is not None:
        q = mha.rope_2d(q)
    if precomputed_kv is not None:
        k, v = precomputed_kv
    else:
        assert key is not None and value is not None
        k, v = mha.project_kv(key, value)
    scale = 1.0 / math.sqrt(mha.head_dim)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = torch.softmax(scores, dim=-1)
    ctx = torch.matmul(attn, v)  # [B, H, L, dh]
    out = mha.out_proj(ctx.transpose(1, 2).contiguous().view(bsz, l_q, mha.d_model))
    return ctx, out


def _project_head_contribs(mha: MultiheadAttention2D, ctx: torch.Tensor) -> torch.Tensor:
    """Map `ctx [B, H, L, dh]` -> per-head residual contributions `[B, H, L, D]` (no bias)."""
    # out_proj.weight: [D, D] -> [D, H, dh]
    w_o = mha.out_proj.weight.view(mha.d_model, mha.n_heads, mha.head_dim)
    return torch.einsum("bhld,ohd->bhlo", ctx, w_o)


def _node_names(num_loops: int = 12, n_heads: int = 8) -> list[str]:
    names: list[str] = []
    for t in range(num_loops):
        for h in range(n_heads):
            names.append(f"L{t:02d}.S0.CA.H{h}")
        for h in range(n_heads):
            names.append(f"L{t:02d}.S0.SA.H{h}")
        names.append(f"L{t:02d}.S0.FFN")
        for h in range(n_heads):
            names.append(f"L{t:02d}.S1.SA.H{h}")
        names.append(f"L{t:02d}.S1.FFN")
    return names


# ---------------------------------------------------------------------------
# Controlled dataset generators (all verified via Rust oracle)
# ---------------------------------------------------------------------------


def make_indep_alu_windows(n: int, seed: int, *, include_shifts: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pc = ((rng.integers(0x1000, 0x80000, size=n) << 2) & MASK32).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1v = np.zeros((n, 4), dtype=np.uint32)
    r2v = np.zeros((n, 4), dtype=np.uint32)
    for i in range(n):
        regs = rng.choice(np.arange(1, 32), size=12, replace=False)
        for w in range(4):
            rd, rs1, rs2 = int(regs[3 * w]), int(regs[3 * w + 1]), int(regs[3 * w + 2])
            insts[i, w] = _encode_alu_op(rng, rd, rs1, rs2, include_shifts=include_shifts)
            r1v[i, w] = _rand_u32(rng)
            r2v[i, w] = _rand_u32(rng)
    return build_window_batch(pc, insts, r1v, r2v)


def make_raw_chain_windows(
    n: int, hops: int, seed: int, *, include_shifts: bool = False
) -> dict[str, np.ndarray]:
    assert 1 <= hops <= 3
    rng = np.random.default_rng(seed)
    pc = ((rng.integers(0x1000, 0x80000, size=n) << 2) & MASK32).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1v = np.zeros((n, 4), dtype=np.uint32)
    r2v = np.zeros((n, 4), dtype=np.uint32)
    for i in range(n):
        regs = rng.choice(np.arange(1, 32), size=12, replace=False).tolist()
        rds = regs[0:4]
        others = regs[4:12]
        # Chain 0 -> 1 -> ... -> hops; remaining lanes independent
        insts[i, 0] = _encode_alu_op(rng, rds[0], others[0], others[1], include_shifts=include_shifts)
        r1v[i, 0] = _rand_u32(rng)
        r2v[i, 0] = _rand_u32(rng)
        oi = 2
        for w in range(1, 4):
            if w <= hops:
                use_rs1 = bool(rng.integers(0, 2))
                other = others[oi % len(others)]
                oi += 1
                rs1, rs2 = (rds[w - 1], other) if use_rs1 else (other, rds[w - 1])
                insts[i, w] = _encode_alu_op(rng, rds[w], rs1, rs2, include_shifts=include_shifts)
            else:
                a = others[oi % len(others)]
                b = others[(oi + 1) % len(others)]
                oi += 2
                insts[i, w] = _encode_alu_op(rng, rds[w], a, b, include_shifts=include_shifts)
            r1v[i, w] = _rand_u32(rng)
            r2v[i, w] = _rand_u32(rng)
    return build_window_batch(pc, insts, r1v, r2v)


def make_dual_raw_windows(n: int, seed: int, *, include_shifts: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pc = ((rng.integers(0x1000, 0x80000, size=n) << 2) & MASK32).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1v = np.zeros((n, 4), dtype=np.uint32)
    r2v = np.zeros((n, 4), dtype=np.uint32)
    for i in range(n):
        regs = rng.choice(np.arange(1, 32), size=10, replace=False).tolist()
        rd0, rd1, rd2, rd3 = regs[0:4]
        a0, b0, a1, b1, a3, b3 = regs[4:10]
        insts[i, 0] = _encode_alu_op(rng, rd0, a0, b0, include_shifts=include_shifts)
        insts[i, 1] = _encode_alu_op(rng, rd1, a1, b1, include_shifts=include_shifts)
        insts[i, 2] = _encode_alu_op(rng, rd2, rd0, rd1, include_shifts=include_shifts)
        insts[i, 3] = _encode_alu_op(rng, rd3, a3, b3, include_shifts=include_shifts)
        for w in range(4):
            r1v[i, w] = _rand_u32(rng)
            r2v[i, w] = _rand_u32(rng)
    return build_window_batch(pc, insts, r1v, r2v)


def _sample_add_operands_with_carry(
    rng: np.random.Generator, l_carry: int, *, start_bit: int | None = None, force_gen: bool | None = None
) -> tuple[int, int]:
    """Generate u32 `(a, b)` with an active carry-propagate chain of length `l_carry`."""
    assert 1 <= l_carry <= 31
    if start_bit is None:
        start_bit = int(rng.integers(0, 32 - l_carry))
    end_bit = start_bit + l_carry
    a = 0
    b = 0
    for k in range(32):
        if k == start_bit:
            gen = bool(rng.integers(0, 2)) if force_gen is None else bool(force_gen)
            if gen:
                ak, bk = 1, 1  # generate carry into start_bit + 1
            else:
                ak, bk = (0, 0) if rng.integers(0, 2) else (1, 0)
        elif start_bit < k < end_bit:
            # propagate: a[k] ^ b[k] == 1
            ak = int(rng.integers(0, 2))
            bk = 1 - ak
        elif k == end_bit:
            # terminate propagation (kill or generate) so chain stops cleanly
            v = int(rng.integers(0, 2))
            ak, bk = v, v
        else:
            ak = int(rng.integers(0, 2))
            bk = int(rng.integers(0, 2))
        a |= ak << k
        b |= bk << k
    return a, b


def make_carry_add_windows(
    n: int,
    l_min: int,
    l_max: int,
    seed: int,
    *,
    fixed_start_zero: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pc = ((rng.integers(0x1000, 0x80000, size=n) << 2) & MASK32).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1v = np.zeros((n, 4), dtype=np.uint32)
    r2v = np.zeros((n, 4), dtype=np.uint32)
    for i in range(n):
        regs = rng.choice(np.arange(1, 32), size=12, replace=False).tolist()
        insts[i, 0] = enc_add(regs[0], regs[1], regs[2])
        lc = int(rng.integers(l_min, l_max + 1))
        sb = 0 if fixed_start_zero else None
        a, b = _sample_add_operands_with_carry(rng, lc, start_bit=sb, force_gen=True)
        r1v[i, 0] = np.uint32(a)
        r2v[i, 0] = np.uint32(b)
        for w in range(1, 4):
            insts[i, w] = _encode_alu_op(rng, regs[3 * w], regs[3 * w + 1], regs[3 * w + 2])
            r1v[i, w] = _rand_u32(rng)
            r2v[i, w] = _rand_u32(rng)
    return build_window_batch(pc, insts, r1v, r2v)


# ---------------------------------------------------------------------------
# Analysis 1: Tuned Lens + Exact Additive DLA
# ---------------------------------------------------------------------------


class ResidualAffineLens(nn.Module):
    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d_model, d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + F.linear(h, self.weight, self.bias)


def _binary_kl_masked(logits_pred: torch.Tensor, probs_tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    p = probs_tgt.clamp(eps, 1.0 - eps)
    ent = -(p * p.log() + (1.0 - p) * (1.0 - p).log())
    bce = F.binary_cross_entropy_with_logits(logits_pred.float(), probs_tgt, reduction="none")
    kl = (bce - ent) * mask.float()
    return kl.sum() / mask.float().sum().clamp_min(1.0)


def _compute_lens_losses(
    model: LainVW4Core,
    ro: tuple[torch.Tensor, ...],
    tgt_probs: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(total_kl_for_optim, alu_kl)`."""
    kl_alu = _binary_kl_masked(ro[0], tgt_probs["alu"], masks["alu"])
    kl_mw = _binary_kl_masked(ro[1], tgt_probs["mw"], masks["mw"])
    kl_pc = _binary_kl_masked(ro[5], tgt_probs["pc"], torch.ones_like(ro[5]))
    kl_com = _binary_kl_masked(ro[2], tgt_probs["com"], torch.ones_like(ro[2]))
    kl_we = _binary_kl_masked(ro[3], tgt_probs["we"], torch.ones_like(ro[3]))
    kl_halt = _binary_kl_masked(ro[6], tgt_probs["halt"], torch.ones_like(ro[6]))
    p_mop = tgt_probs["mop"]
    log_q_mop = F.log_softmax(ro[4].float(), dim=-1)
    log_p_mop = (p_mop.clamp_min(1e-7)).log()
    kl_mop = (p_mop * (log_p_mop - log_q_mop)).sum(dim=-1).mean()
    total = (5.5 * kl_alu + 4.0 * kl_mw + 2.0 * kl_pc + 0.5 * kl_com + 0.4 * kl_we + 0.5 * kl_mop + 0.25 * kl_halt) / 13.15
    return total, kl_alu


def _extract_final_probs_and_masks(
    model: LainVW4Core, batch_np: dict[str, np.ndarray], device: torch.device, batch_size: int = 128
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    n = batch_np["pc_base"].shape[0]
    p_alu, p_mw, p_com, p_we, p_mop, p_pc, p_halt = [], [], [], [], [], [], []
    m_alu, m_mw = [], []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
            out = model(bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
            p_alu.append(torch.sigmoid(out.alu_out_logits.float()).cpu())
            p_mw.append(torch.sigmoid(out.mem_wdata_logits.float()).cpu())
            p_com.append(torch.sigmoid(out.commit_logits.float()).cpu())
            p_we.append(torch.sigmoid(out.rd_we_logits.float()).cpu())
            p_mop.append(torch.softmax(out.mem_op_logits.float(), dim=-1).cpu())
            p_pc.append(torch.sigmoid(out.next_pc_logits.float()).cpu())
            p_halt.append(torch.sigmoid(out.halt_logit.float()).cpu())
            m_alu.append(bt["alu_out_valid"].unsqueeze(-1).expand(-1, -1, 32).cpu())
            m_mw.append(bt["mem_wdata_valid"].unsqueeze(-1).expand(-1, -1, 32).cpu())
    probs = {
        "alu": torch.cat(p_alu, 0),
        "mw": torch.cat(p_mw, 0),
        "com": torch.cat(p_com, 0),
        "we": torch.cat(p_we, 0),
        "mop": torch.cat(p_mop, 0),
        "pc": torch.cat(p_pc, 0),
        "halt": torch.cat(p_halt, 0),
    }
    masks = {"alu": torch.cat(m_alu, 0), "mw": torch.cat(m_mw, 0)}
    return probs, masks


def _collect_states_after_s1(
    model: LainVW4Core, batch_np: dict[str, np.ndarray], loop_idx_1based: int, device: torch.device, batch_size: int = 128
) -> torch.Tensor:
    """Return tensor `[N, 172, 256]` of hidden state right after loop `loop_idx_1based` S1."""
    n = batch_np["pc_base"].shape[0]
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
            w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
            loop_embs = model.loop_step_emb(model._loop_ids[:loop_idx_1based])
            for step_idx in range(loop_idx_1based):
                if step_idx > 0:
                    w = w + w0_reinj
                w = w + loop_embs[step_idx].view(1, 1, -1)
                for sub_idx, sublayer in enumerate(model.sublayers):
                    w, _, _ = sublayer(w, None, precomputed_ca_kv=pre_ca_kv if sub_idx == 0 else None, need_weights=False)
            chunks.append(w.float().cpu())
    return torch.cat(chunks, dim=0)


def _eval_convergence_curves(
    model: LainVW4Core,
    lenses: list[ResidualAffineLens],
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    target_lane: int | None = None,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compare Raw Logit Lens vs Tuned Lens at t = 1..12."""
    n = batch_np["pc_base"].shape[0]
    loops = model.config.num_loops
    raw_ok_mat = np.zeros((loops, n), dtype=np.uint8)
    tuned_ok_mat = np.zeros((loops, n), dtype=np.uint8)
    raw_bit_acc = np.zeros((loops, n), dtype=np.float32)
    tuned_bit_acc = np.zeros((loops, n), dtype=np.float32)
    raw_kl_arr = np.zeros((loops,), dtype=np.float64)
    tuned_kl_arr = np.zeros((loops,), dtype=np.float64)
    raw_margin_arr = np.zeros((loops, n), dtype=np.float32)
    tuned_margin_arr = np.zeros((loops, n), dtype=np.float32)

    shifts = model._bit_shifts
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
            w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
            loop_embs = model.loop_step_emb(model._loop_ids[:loops])
            states_after_s1: list[torch.Tensor] = []
            for step_idx in range(loops):
                if step_idx > 0:
                    w = w + w0_reinj
                w = w + loop_embs[step_idx].view(1, 1, -1)
                for sub_idx, sublayer in enumerate(model.sublayers):
                    w, _, _ = sublayer(w, None, precomputed_ca_kv=pre_ca_kv if sub_idx == 0 else None, need_weights=False)
                states_after_s1.append(w)

            # Final targets (exact ground truth AND final model distribution for KL)
            ro_f = model._readout(states_after_s1[-1])
            p_alu_f = torch.sigmoid(ro_f[0].float())
            t_alu_bits = ((bt["alu_out"].unsqueeze(-1) >> shifts) & 1).long()
            valid_mask = bt["alu_out_valid"].unsqueeze(-1).expand(-1, -1, 32)
            if target_lane is not None:
                lane_mask = torch.zeros_like(valid_mask)
                lane_mask[:, target_lane, :] = valid_mask[:, target_lane, :]
            else:
                lane_mask = valid_mask

            for t_idx in range(loops):
                h_t = states_after_s1[t_idx]
                ro_r = model._readout(h_t)
                ro_t = model._readout(lenses[t_idx](h_t)) if t_idx < loops - 1 else ro_r

                for is_tuned, ro in ((False, ro_r), (True, ro_t)):
                    alu_logits = ro[0].float()
                    pred_bits = (alu_logits > 0).long()
                    correct_bits = (pred_bits == t_alu_bits) | (~lane_mask)
                    sample_ok = correct_bits.all(dim=(1, 2)).cpu().numpy().astype(np.uint8)
                    bit_acc = (
                        ((pred_bits == t_alu_bits).float() * lane_mask.float()).sum(dim=(1, 2))
                        / lane_mask.float().sum(dim=(1, 2)).clamp_min(1.0)
                    ).cpu().numpy()
                    signed_m = alu_logits * (t_alu_bits.float() * 2.0 - 1.0)
                    mean_m = (
                        (signed_m * lane_mask.float()).sum(dim=(1, 2))
                        / lane_mask.float().sum(dim=(1, 2)).clamp_min(1.0)
                    ).cpu().numpy()
                    kl = float(_binary_kl_masked(alu_logits, p_alu_f, lane_mask).item()) * (e - s)
                    if is_tuned:
                        tuned_ok_mat[t_idx, s:e] = sample_ok
                        tuned_bit_acc[t_idx, s:e] = bit_acc
                        tuned_margin_arr[t_idx, s:e] = mean_m
                        tuned_kl_arr[t_idx] += kl
                    else:
                        raw_ok_mat[t_idx, s:e] = sample_ok
                        raw_bit_acc[t_idx, s:e] = bit_acc
                        raw_margin_arr[t_idx, s:e] = mean_m
                        raw_kl_arr[t_idx] += kl

    raw_kl_arr /= n
    tuned_kl_arr /= n

    # First-stabilized convergence loop (first t where ok==1 and stays ok through t=12)
    def _conv_loops(ok_mat: np.ndarray) -> np.ndarray:
        out = np.full(n, loops + 1, dtype=np.float64)
        for i in range(n):
            for t_idx in range(loops):
                if ok_mat[t_idx:, i].all():
                    out[i] = float(t_idx + 1)
                    break
        return out

    conv_raw = _conv_loops(raw_ok_mat)
    conv_tuned = _conv_loops(tuned_ok_mat)
    both_pass = (raw_ok_mat[-1] == 1) & (conv_raw <= loops) & (conv_tuned <= loops)
    cr = conv_raw[both_pass]
    ct = conv_tuned[both_pass]
    gap_ci = bootstrap_paired_diff(cr, ct, seed=SEED_BASE + 11) if cr.size > 0 else {"n": 0, "mean_diff": None, "ci95": [None, None]}
    mean_r = float(cr.mean()) if cr.size > 0 else None
    mean_t = float(ct.mean()) if ct.size > 0 else None
    frac_rot = (
        float((mean_r - mean_t) / max(mean_r - 1.0, 1e-6))
        if (mean_r is not None and mean_t is not None and mean_r > 1.0)
        else None
    )

    per_loop = []
    for t_idx in range(loops):
        kl_r = float(raw_kl_arr[t_idx])
        kl_t = float(tuned_kl_arr[t_idx])
        per_loop.append(
            {
                "t": t_idx + 1,
                "raw_exact": summarize_binary(raw_ok_mat[t_idx]),
                "tuned_exact": summarize_binary(tuned_ok_mat[t_idx]),
                "raw_bit_acc": float(raw_bit_acc[t_idx].mean()),
                "tuned_bit_acc": float(tuned_bit_acc[t_idx].mean()),
                "raw_mean_margin": float(raw_margin_arr[t_idx].mean()),
                "tuned_mean_margin": float(tuned_margin_arr[t_idx].mean()),
                "raw_alu_kl": kl_r,
                "tuned_alu_kl": kl_t,
                "kl_frac_basis_rotation": float((kl_r - kl_t) / max(kl_r, 1e-9)) if kl_r > 1e-6 else 0.0,
            }
        )
    return {
        "n": n,
        "target_lane": target_lane,
        "final_exact_acc": summarize_binary(raw_ok_mat[-1]),
        "convergence_raw_mean_ci": bootstrap_ci(cr, seed=SEED_BASE + 12) if cr.size > 0 else None,
        "convergence_tuned_mean_ci": bootstrap_ci(ct, seed=SEED_BASE + 13) if ct.size > 0 else None,
        "convergence_gap_raw_minus_tuned": gap_ci,
        "frac_apparent_delay_from_basis_rotation": frac_rot,
        "per_loop": per_loop,
    }


def _compute_exact_dla(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    target_lane: int,
    bit_indices: list[int],
    batch_size: int = 64,
    label: str = "",
) -> dict[str, Any]:
    """Exact additive DLA of `alu_out[target_lane, bit_indices]` via linearized final LayerNorm."""
    n = batch_np["pc_base"].shape[0]
    if n == 0:
        return {"label": label, "n": 0}
    loops = model.config.num_loops
    n_heads = model.config.n_heads
    names = _node_names(loops, n_heads)
    n_nodes = len(names)
    per_sample_node = np.zeros((n, n_nodes), dtype=np.float64)
    per_sample_embed = np.zeros(n, dtype=np.float64)
    per_sample_reinj = np.zeros(n, dtype=np.float64)
    per_sample_loop = np.zeros(n, dtype=np.float64)
    per_sample_bias = np.zeros(n, dtype=np.float64)
    per_sample_margin = np.zeros(n, dtype=np.float64)
    per_sample_recon_err = np.zeros(n, dtype=np.float64)

    ln = model.final_norm
    assert isinstance(ln, nn.LayerNorm)
    u_vec = (model.bit_head.weight[0].float() * ln.weight.float()).detach()  # [256]
    bias_const = float((ln.bias.float() * model.bit_head.weight[0].float()).sum().item() + model.bit_head.bias[0].float().item())
    tok_idx = [bit_slot(target_lane, b) for b in bit_indices]
    shifts = model._bit_shifts

    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            bsz = e - s
            bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
            w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
            loop_embs = model.loop_step_emb(model._loop_ids[:loops])

            # Store only the target tokens [bsz, K_bits, 256]
            k_bits = len(tok_idx)
            node_vecs = torch.zeros((bsz, n_nodes, k_bits, 256), dtype=torch.float32, device=device)
            embed_v = w[:, tok_idx, :].float()
            reinj_v = torch.zeros((bsz, k_bits, 256), dtype=torch.float32, device=device)
            loop_v = torch.zeros((bsz, k_bits, 256), dtype=torch.float32, device=device)
            attn_bias_v = torch.zeros((bsz, k_bits, 256), dtype=torch.float32, device=device)

            ni = 0
            for t in range(loops):
                if t > 0:
                    w = w + w0_reinj
                    reinj_v += w0_reinj[:, tok_idx, :].float()
                le = loop_embs[t].view(1, 1, -1)
                w = w + le
                loop_v += le.float()

                # S0
                s0 = model.sublayers[0]
                assert s0.cross_attn is not None and s0.norm_ca is not None
                ca_ctx, ca_out = _mha_explicit_per_head(s0.cross_attn, s0.norm_ca(w), precomputed_kv=pre_ca_kv)
                ca_hc = _project_head_contribs(s0.cross_attn, ca_ctx)  # [B, H, 172, D]
                for h in range(n_heads):
                    node_vecs[:, ni, :, :] = ca_hc[:, h, tok_idx, :].float()
                    ni += 1
                attn_bias_v += s0.cross_attn.out_proj.bias.float().view(1, 1, -1)
                w = w + ca_out

                h_sa = s0.norm_sa(w)
                sa_ctx, sa_out = _mha_explicit_per_head(s0.self_attn, h_sa, h_sa, h_sa)
                sa_hc = _project_head_contribs(s0.self_attn, sa_ctx)
                for h in range(n_heads):
                    node_vecs[:, ni, :, :] = sa_hc[:, h, tok_idx, :].float()
                    ni += 1
                attn_bias_v += s0.self_attn.out_proj.bias.float().view(1, 1, -1)
                w = w + sa_out

                ffn_out = s0.ffn(s0.norm_ffn(w))
                node_vecs[:, ni, :, :] = ffn_out[:, tok_idx, :].float()
                ni += 1
                w = w + ffn_out

                # S1
                s1 = model.sublayers[1]
                h_sa1 = s1.norm_sa(w)
                sa1_ctx, sa1_out = _mha_explicit_per_head(s1.self_attn, h_sa1, h_sa1, h_sa1)
                sa1_hc = _project_head_contribs(s1.self_attn, sa1_ctx)
                for h in range(n_heads):
                    node_vecs[:, ni, :, :] = sa1_hc[:, h, tok_idx, :].float()
                    ni += 1
                attn_bias_v += s1.self_attn.out_proj.bias.float().view(1, 1, -1)
                w = w + sa1_out

                ffn1_out = s1.ffn(s1.norm_ffn(w))
                node_vecs[:, ni, :, :] = ffn1_out[:, tok_idx, :].float()
                ni += 1
                w = w + ffn1_out

            assert ni == n_nodes
            w_tok = w[:, tok_idx, :].float()  # [B, K, 256]
            mu = w_tok.mean(dim=-1, keepdim=True)
            var = ((w_tok - mu) ** 2).mean(dim=-1, keepdim=True)
            inv_std = torch.rsqrt(var + ln.eps)  # [B, K, 1]

            exact_logits = model._readout(w)[0][:, target_lane, bit_indices].float()  # [B, K]
            t_bits = ((bt["alu_out"][:, target_lane].unsqueeze(-1) >> shifts[bit_indices]) & 1).float()
            sgn = t_bits * 2.0 - 1.0  # [B, K]

            def _proj(v: torch.Tensor) -> torch.Tensor:
                vc = v - v.mean(dim=-1, keepdim=True)
                return torch.matmul(vc, u_vec) * inv_std.squeeze(-1)

            c_embed = _proj(embed_v)
            c_reinj = _proj(reinj_v)
            c_loop = _proj(loop_v)
            c_abias = _proj(attn_bias_v) + bias_const
            # node_vecs: [B, n_nodes, K, 256]
            nv_c = node_vecs - node_vecs.mean(dim=-1, keepdim=True)
            c_nodes = torch.matmul(nv_c, u_vec) * inv_std.squeeze(-1).unsqueeze(1)  # [B, n_nodes, K]

            recon = c_embed + c_reinj + c_loop + c_abias + c_nodes.sum(dim=1)
            err = (recon - exact_logits).abs().amax(dim=-1)

            per_sample_embed[s:e] = (c_embed * sgn).mean(dim=-1).cpu().numpy()
            per_sample_reinj[s:e] = (c_reinj * sgn).mean(dim=-1).cpu().numpy()
            per_sample_loop[s:e] = (c_loop * sgn).mean(dim=-1).cpu().numpy()
            per_sample_bias[s:e] = (c_abias * sgn).mean(dim=-1).cpu().numpy()
            per_sample_node[s:e] = (c_nodes * sgn.unsqueeze(1)).mean(dim=-1).cpu().numpy()
            per_sample_margin[s:e] = (exact_logits * sgn).mean(dim=-1).cpu().numpy()
            per_sample_recon_err[s:e] = err.cpu().numpy()

    mean_node = per_sample_node.mean(axis=0)
    order_pos = np.argsort(-mean_node)
    order_neg = np.argsort(mean_node)

    def _entry(idx: int) -> dict[str, Any]:
        return {
            "component": names[idx],
            "mean_margin_contrib": float(mean_node[idx]),
            "ci95": bootstrap_ci(per_sample_node[:, idx], n_boot=1000, seed=SEED_BASE + idx)["ci95"],
        }

    return {
        "label": label,
        "n": n,
        "target_lane": target_lane,
        "bit_indices": bit_indices,
        "final_norm_type": "nn.LayerNorm",
        "max_abs_logit_recon_err": float(per_sample_recon_err.max()),
        "mean_abs_logit_recon_err": float(per_sample_recon_err.mean()),
        "mean_exact_signed_margin": bootstrap_ci(per_sample_margin, seed=SEED_BASE + 21),
        "global_terms": {
            "embed": bootstrap_ci(per_sample_embed, seed=SEED_BASE + 22),
            "reinjection": bootstrap_ci(per_sample_reinj, seed=SEED_BASE + 23),
            "loop_emb": bootstrap_ci(per_sample_loop, seed=SEED_BASE + 24),
            "biases_ln_attn_head": bootstrap_ci(per_sample_bias, seed=SEED_BASE + 25),
            "components_sum": bootstrap_ci(per_sample_node.sum(axis=1), seed=SEED_BASE + 26),
        },
        "top_15_positive_writers": [_entry(int(i)) for i in order_pos[:15]],
        "top_15_negative_erasers": [_entry(int(i)) for i in order_neg[:15]],
        "all_component_means": {names[i]: float(mean_node[i]) for i in range(n_nodes)},
    }


def run_analysis_1_tuned_lens_dla(model: LainVW4Core, device: torch.device, out_dir: Path) -> None:
    t0 = time.perf_counter()
    print("[Analysis 1] Tuned Lens + Exact Additive DLA ...", flush=True)
    _set_seeds(SEED_BASE + 1)

    train_np = generate_w4_batch(2048, seed=SEED_BASE + 101, balanced_scenarios=True)
    eval_bal = generate_w4_batch(512, seed=SEED_BASE + 102, balanced_scenarios=True)
    eval_indep = make_indep_alu_windows(256, seed=SEED_BASE + 103)
    eval_raw1 = make_raw_chain_windows(256, 1, seed=SEED_BASE + 104)
    eval_raw2 = make_raw_chain_windows(256, 2, seed=SEED_BASE + 105)
    eval_raw3 = make_raw_chain_windows(256, 3, seed=SEED_BASE + 106)
    eval_carry = make_carry_add_windows(256, 16, 31, seed=SEED_BASE + 107)

    # Pools to find hard / failing dual-RAW and 3-hop windows
    pool_dual = make_dual_raw_windows(2048, seed=SEED_BASE + 108, include_shifts=True)
    pool_3hop = make_raw_chain_windows(2048, 3, seed=SEED_BASE + 109, include_shifts=True)

    train_probs, train_masks = _extract_final_probs_and_masks(model, train_np, device)
    eval_probs, eval_masks = _extract_final_probs_and_masks(model, eval_bal, device)

    d_model = model.config.d_model
    loops = model.config.num_loops
    lenses: list[ResidualAffineLens] = []
    lens_stats: list[dict[str, Any]] = []

    train_probs_gpu = {k: v.to(device) for k, v in train_probs.items()}
    train_masks_gpu = {k: v.to(device) for k, v in train_masks.items()}
    eval_probs_gpu = {k: v.to(device) for k, v in eval_probs.items()}
    eval_masks_gpu = {k: v.to(device) for k, v in eval_masks.items()}

    for t in range(1, loops):
        h_tr = _collect_states_after_s1(model, train_np, t, device)  # CPU [2048, 172, 256]
        h_va = _collect_states_after_s1(model, eval_bal, t, device).to(device)
        lens = ResidualAffineLens(d_model).to(device)
        opt = torch.optim.AdamW(lens.parameters(), lr=1.5e-2, weight_decay=1e-2)
        n_steps = 180
        bsz = 256
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-4)

        with torch.no_grad():
            ro_raw = model._readout(h_va)
            raw_tot_kl, raw_alu_kl = _compute_lens_losses(model, ro_raw, eval_probs_gpu, eval_masks_gpu)

        rng = torch.Generator(device="cpu").manual_seed(SEED_BASE + 1000 + t)
        # Keep training states in CPU fp32 and stream mini-batches of 256 (~45 MB) — or GPU if plenty of VRAM
        h_tr_gpu = h_tr.to(device)
        for _step in range(n_steps):
            idx = torch.randint(0, h_tr_gpu.shape[0], (bsz,), generator=rng).to(device)
            opt.zero_grad(set_to_none=True)
            h_hat = lens(h_tr_gpu[idx])
            ro = model._readout(h_hat)
            p_sub = {k: v[idx] for k, v in train_probs_gpu.items()}
            m_sub = {k: v[idx] for k, v in train_masks_gpu.items()}
            loss, _ = _compute_lens_losses(model, ro, p_sub, m_sub)
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            ro_tuned = model._readout(lens(h_va))
            tun_tot_kl, tun_alu_kl = _compute_lens_losses(model, ro_tuned, eval_probs_gpu, eval_masks_gpu)
            a_mat = lens.weight.detach().float().cpu().numpy()
            sv = np.linalg.svd(a_mat, compute_uv=False)
            lens_stats.append(
                {
                    "t": t,
                    "raw_val_total_kl": float(raw_tot_kl.item()),
                    "tuned_val_total_kl": float(tun_tot_kl.item()),
                    "raw_val_alu_kl": float(raw_alu_kl.item()),
                    "tuned_val_alu_kl": float(tun_alu_kl.item()),
                    "A_frobenius_norm": float(np.linalg.norm(a_mat, ord="fro")),
                    "A_spectral_norm": float(sv[0]),
                    "A_effective_rank": _effective_rank(sv),
                    "b_norm": float(lens.bias.detach().float().norm().item()),
                }
            )
        lens.eval()
        for p in lens.parameters():
            p.requires_grad_(False)
        lenses.append(lens)
        del h_tr, h_tr_gpu, h_va
        print(
            f"  lens t={t:2d}: val_alu_kl raw={lens_stats[-1]['raw_val_alu_kl']:.4f} -> tuned={lens_stats[-1]['tuned_val_alu_kl']:.4f}, ||A||_F={lens_stats[-1]['A_frobenius_norm']:.2f}",
            flush=True,
        )

    # Compare convergence curves
    curves = {
        "heldout_balanced": _eval_convergence_curves(model, lenses, eval_bal, device, target_lane=None),
        "indep_alu": _eval_convergence_curves(model, lenses, eval_indep, device, target_lane=None),
        "raw_1hop": _eval_convergence_curves(model, lenses, eval_raw1, device, target_lane=1),
        "raw_2hop": _eval_convergence_curves(model, lenses, eval_raw2, device, target_lane=2),
        "raw_3hop": _eval_convergence_curves(model, lenses, eval_raw3, device, target_lane=3),
        "carry_add_16_31": _eval_convergence_curves(model, lenses, eval_carry, device, target_lane=0),
    }

    # Screen pools for failing and lowest-margin dual-RAW & 3-hop windows
    def _screen_hard(pool_np: dict[str, np.ndarray], target_lane: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        n_p = pool_np["pc_base"].shape[0]
        ok = np.zeros(n_p, dtype=np.uint8)
        min_m = np.zeros(n_p, dtype=np.float32)
        shifts = model._bit_shifts
        with torch.no_grad():
            for s in range(0, n_p, 256):
                e = min(s + 256, n_p)
                bt = numpy_w4_batch_to_torch(slice_batch(pool_np, slice(s, e)), device)
                out = model(bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
                preds = model.decode_predictions(out)
                ok[s:e] = (preds["alu_out"][:, target_lane] == bt["alu_out"][:, target_lane]).cpu().numpy().astype(np.uint8)
                t_b = ((bt["alu_out"][:, target_lane].unsqueeze(-1) >> shifts) & 1).float()
                m = out.alu_out_logits[:, target_lane, :].float() * (t_b * 2.0 - 1.0)
                min_m[s:e] = m.amin(dim=-1).cpu().numpy()
        fail_idx = np.where(ok == 0)[0]
        k_low = max(64, n_p // 20)
        low_idx = np.argsort(min_m)[:k_low]
        stats = {
            "pool_n": n_p,
            "pass_summary": summarize_binary(ok),
            "fail_count": int(fail_idx.size),
            "low_margin_bucket_n": int(low_idx.size),
            "low_margin_max_val": float(min_m[low_idx].max()),
            "median_min_margin": float(np.median(min_m)),
        }
        return fail_idx, low_idx, stats

    dual_fail, dual_low, dual_stats = _screen_hard(pool_dual, target_lane=2)
    hop3_fail, hop3_low, hop3_stats = _screen_hard(pool_3hop, target_lane=3)

    # Also build exact clean passing subsets for fair comparison
    dla_results: dict[str, Any] = {
        "clean_raw_1hop_lane1": _compute_exact_dla(
            model, eval_raw1, device, target_lane=1, bit_indices=list(range(32)), label="clean_raw_1hop_lane1"
        ),
        "clean_carry_add_lane0_bit16": _compute_exact_dla(
            model, eval_carry, device, target_lane=0, bit_indices=[16], label="clean_carry_add_lane0_bit16"
        ),
        "clean_carry_add_lane0_bits16_31": _compute_exact_dla(
            model, eval_carry, device, target_lane=0, bit_indices=list(range(16, 32)), label="clean_carry_add_lane0_bits16_31"
        ),
        "pool_dual_raw_stats": dual_stats,
        "pool_3hop_stats": hop3_stats,
        "hard_dual_raw_low_margin": _compute_exact_dla(
            model, slice_batch(pool_dual, dual_low), device, target_lane=2, bit_indices=list(range(32)), label="hard_dual_raw_low_margin"
        ),
        "hard_3hop_low_margin": _compute_exact_dla(
            model, slice_batch(pool_3hop, hop3_low), device, target_lane=3, bit_indices=list(range(32)), label="hard_3hop_low_margin"
        ),
    }
    if dual_fail.size > 0:
        dla_results["failing_dual_raw"] = _compute_exact_dla(
            model, slice_batch(pool_dual, dual_fail), device, target_lane=2, bit_indices=list(range(32)), label="failing_dual_raw"
        )
    else:
        dla_results["failing_dual_raw"] = {"label": "failing_dual_raw", "n": 0, "note": "0 failures in 2048-window pool"}
    if hop3_fail.size > 0:
        dla_results["failing_3hop"] = _compute_exact_dla(
            model, slice_batch(pool_3hop, hop3_fail), device, target_lane=3, bit_indices=list(range(32)), label="failing_3hop"
        )
    else:
        dla_results["failing_3hop"] = {"label": "failing_3hop", "n": 0, "note": "0 failures in 2048-window pool"}

    # Clean vs hard/failing diff for dual-RAW and 3-hop
    eval_dual_clean = slice_batch(pool_dual, np.setdiff1d(np.arange(pool_dual["pc_base"].shape[0]), dual_low)[:256])
    eval_3hop_clean = slice_batch(pool_3hop, np.setdiff1d(np.arange(pool_3hop["pc_base"].shape[0]), hop3_low)[:256])
    dla_results["clean_dual_raw_lane2"] = _compute_exact_dla(
        model, eval_dual_clean, device, target_lane=2, bit_indices=list(range(32)), label="clean_dual_raw_lane2"
    )
    dla_results["clean_3hop_lane3"] = _compute_exact_dla(
        model, eval_3hop_clean, device, target_lane=3, bit_indices=list(range(32)), label="clean_3hop_lane3"
    )

    def _top_diff(clean_d: dict[str, Any], hard_d: dict[str, Any]) -> list[dict[str, Any]]:
        if hard_d.get("n", 0) == 0:
            return []
        cm = clean_d["all_component_means"]
        hm = hard_d["all_component_means"]
        diffs = [(k, hm[k] - cm[k], cm[k], hm[k]) for k in cm.keys()]
        diffs.sort(key=lambda x: x[1])  # most negative shift first (margin erasers)
        return [{"component": k, "delta_hard_minus_clean": d, "clean": c, "hard": h} for (k, d, c, h) in diffs[:15]]

    dla_results["dual_raw_biggest_margin_drops_low_vs_clean"] = _top_diff(
        dla_results["clean_dual_raw_lane2"], dla_results["hard_dual_raw_low_margin"]
    )
    dla_results["hop3_biggest_margin_drops_low_vs_clean"] = _top_diff(
        dla_results["clean_3hop_lane3"], dla_results["hard_3hop_low_margin"]
    )
    if dual_fail.size > 0:
        dla_results["dual_raw_biggest_margin_drops_fail_vs_clean"] = _top_diff(
            dla_results["clean_dual_raw_lane2"], dla_results["failing_dual_raw"]
        )
    if hop3_fail.size > 0:
        dla_results["hop3_biggest_margin_drops_fail_vs_clean"] = _top_diff(
            dla_results["clean_3hop_lane3"], dla_results["failing_3hop"]
        )

    payload = {
        "analysis": "part4_tuned_lens_dla",
        "seed_base": SEED_BASE + 1,
        "note_final_norm": "core_w4.py uses nn.LayerNorm(256) (not RMSNorm); DLA linearizes centering and inv_std cleanly.",
        "tuned_lens_training": {
            "n_train": 2048,
            "n_eval": 512,
            "steps": 180,
            "batch_size": 256,
            "optimizer": "AdamW(lr=1.5e-2, wd=1e-2, cosine)",
            "parameterization": "h_hat = h_t + A_t @ h_t + b_t (zero-init A_t, b_t)",
            "per_loop_stats": lens_stats,
        },
        "convergence_curves": curves,
        "dla": dla_results,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _write_json(out_dir, "part4_tuned_lens_dla.json", payload)


# ---------------------------------------------------------------------------
# Analysis 2: Weight-Space Zero-Data QK/OV Bilinear & 2D-RoPE Spectrum
# ---------------------------------------------------------------------------


def _reg_match_stats(mat: np.ndarray, hamming_mat: np.ndarray) -> dict[str, Any]:
    diag = np.diag(mat)
    mask_off = ~np.eye(32, dtype=bool)
    off = mat[mask_off]
    gap = float(diag.mean() - off.mean())
    cohen_d = float(gap / max(float(off.std(ddof=1)), 1e-12))
    r_all = pearson_r(mat.reshape(-1), hamming_mat.reshape(-1))
    rho_all = spearman_rho(mat.reshape(-1), hamming_mat.reshape(-1))
    r_off = pearson_r(off, hamming_mat[mask_off])
    rho_off = spearman_rho(off, hamming_mat[mask_off])
    sv = np.linalg.svd(mat, compute_uv=False)
    return {
        "diag_mean": float(diag.mean()),
        "offdiag_mean": float(off.mean()),
        "offdiag_std": float(off.std(ddof=1)),
        "diag_minus_offdiag": gap,
        "diag_gap_z": cohen_d,
        "pearson_r_hamming_all": r_all,
        "spearman_rho_hamming_all": rho_all,
        "pearson_r_hamming_offdiag": r_off,
        "spearman_rho_hamming_offdiag": rho_off,
        "effective_rank": _effective_rank(sv),
        "top5_singular_values": [float(x) for x in sv[:5]],
    }


def _head_bilinear_matrices(
    mha: MultiheadAttention2D,
    norm_weight: torch.Tensor | None,
    head_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(M_qk [256,256], OV [256,256], Wq_s [dh,256], Wk_s [dh,256], Wv_s [dh,256])`."""
    dh = mha.head_dim
    sl = slice(head_idx * dh, (head_idx + 1) * dh)
    wq = mha.q_proj.weight[sl, :].float()  # [dh, D]
    wk = mha.k_proj.weight[sl, :].float()
    wv = mha.v_proj.weight[sl, :].float()
    wo = mha.out_proj.weight[:, sl].float()  # [D, dh]

    if mha.q_norm is not None and mha.k_norm is not None and mha.log_head_scale is not None:
        hm = float(mha.log_head_scale[0, head_idx, 0, 0].clamp(-2.0, math.log(8.0)).exp().item())
        gq = mha.q_norm.weight.float() * hm
        gk = mha.k_norm.weight.float()
    else:
        gq = torch.ones(dh, dtype=torch.float32)
        gk = torch.ones(dh, dtype=torch.float32)

    wq_s = wq * gq.unsqueeze(1)
    wk_s = wk * gk.unsqueeze(1)
    # Include LayerNorm affine weight on query/key residual inputs (CA K has inst_mem directly)
    if norm_weight is not None:
        nw = norm_weight.float()
        wq_in = wq_s * nw.unsqueeze(0)
        wk_in = wk_s * nw.unsqueeze(0) if mha.rope_2d is not None else wk_s
        wv_in = wv * nw.unsqueeze(0) if mha.rope_2d is not None else wv
    else:
        wq_in, wk_in, wv_in = wq_s, wk_s, wv

    scale = 1.0 / math.sqrt(dh)
    m_qk = torch.matmul(wq_in.T, wk_in) * scale  # [D, D]
    ov = torch.matmul(wo, wv_in)  # [D, D]: maps input x -> x @ ov.T
    return m_qk, ov, wq_s, wk_s, wv


def run_analysis_2_weight_space(model: LainVW4Core, out_dir: Path) -> None:
    t0 = time.perf_counter()
    print("[Analysis 2] Weight-Space Zero-Data QK/OV Bilinear & 2D-RoPE Spectrum ...", flush=True)
    m_cpu = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    d = model.config.d_model
    nh = model.config.n_heads
    dh = d // nh

    # 1. Instruction memory table inspection (pure weights)
    bp_w = m_cpu["inst_bit_pos_emb.weight"]  # [64, 128]
    bp_ln_w = m_cpu["inst_bit_pos_norm.weight"]
    bp_ln_b = m_cpu["inst_bit_pos_norm.bias"]
    pos_w = m_cpu["inst_pos_emb.weight"]  # [32, 64]
    pos_ln_w = m_cpu["inst_pos_norm.weight"]
    pos_ln_b = m_cpu["inst_pos_norm.bias"]
    lane_w = m_cpu["inst_lane_emb.weight"]  # [4, 64]
    lane_ln_w = m_cpu["inst_lane_norm.weight"]
    lane_ln_b = m_cpu["inst_lane_norm.bias"]

    def _ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        std = torch.sqrt(((x - mu) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
        return ((x - mu) / std) * w + b

    bp_n = _ln(bp_w, bp_ln_w, bp_ln_b)  # [64, 128]
    pos_n = _ln(pos_w, pos_ln_w, pos_ln_b)  # [32, 64]
    lane_n = _ln(lane_w, lane_ln_w, lane_ln_b)  # [4, 64]

    bit_cos_01 = []
    bit_diff_norm = []
    for b in range(32):
        e0, e1 = bp_n[2 * b], bp_n[2 * b + 1]
        bit_cos_01.append(float(F.cosine_similarity(e0.unsqueeze(0), e1.unsqueeze(0)).item()))
        bit_diff_norm.append(float((e1 - e0).norm().item()))

    # Construct average 256-D instruction-memory representation of register r in field F (mean over 5 bit tokens)
    fields = {"rd": 7, "rs1": 15, "rs2": 20}
    reg_emb: dict[str, torch.Tensor] = {}
    for fname, off in fields.items():
        mat = torch.zeros((32, d), dtype=torch.float32)
        p_avg = pos_n[off : off + 5].mean(dim=0)
        l_avg = lane_n.mean(dim=0)
        for r in range(32):
            b_vecs = [bp_n[2 * (off + j) + ((r >> j) & 1)] for j in range(5)]
            mat[r, :128] = torch.stack(b_vecs, dim=0).mean(dim=0)
            mat[r, 128:192] = p_avg
            mat[r, 192:256] = l_avg
        reg_emb[fname] = mat  # [32, 256]

    # Exact bit-state working embedding contrasts (pc, rs1, rs2)
    bse = m_cpu["bit_state_emb.weight"]  # [8, 256], bit0=pc, bit1=rs1, bit2=rs2
    c_pc = torch.stack([bse[s] for s in range(8) if (s & 1)]).mean(0) - torch.stack([bse[s] for s in range(8) if not (s & 1)]).mean(0)
    c_r1 = torch.stack([bse[s] for s in range(8) if (s & 2)]).mean(0) - torch.stack([bse[s] for s in range(8) if not (s & 2)]).mean(0)
    c_r2 = torch.stack([bse[s] for s in range(8) if (s & 4)]).mean(0) - torch.stack([bse[s] for s in range(8) if not (s & 4)]).mean(0)

    # Readout vectors including final LayerNorm weight
    fn_w = m_cpu["final_norm.weight"]
    u_alu = fn_w * m_cpu["bit_head.weight"][0]
    u_mw = fn_w * m_cpu["bit_head.weight"][1]
    u_pc = fn_w * m_cpu["next_pc_head.weight"][0]
    u_alu_n = u_alu / u_alu.norm().clamp_min(1e-12)
    u_mw_n = u_mw / u_mw.norm().clamp_min(1e-12)
    u_pc_n = u_pc / u_pc.norm().clamp_min(1e-12)

    hamming_mat = np.array([[_hamming5(i, j) for j in range(32)] for i in range(32)], dtype=np.float64)

    # Total linear CA OV image for register fields (uniform avg across 8 CA heads)
    s0_ca = model.sublayers[0].cross_attn
    assert s0_ca is not None
    ca_ov_total = torch.zeros((d, d), dtype=torch.float32)
    for h in range(nh):
        _, ov_c, _, _, _ = _head_bilinear_matrices(s0_ca, None, h)
        ca_ov_total += ov_c.cpu()

    def _center(x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=0, keepdim=True)

    # 2. Per-head QK & OV analysis
    qk_ov_heads: dict[str, Any] = {}
    loop_emb_norms = [float(x) for x in m_cpu["loop_step_emb.weight"].norm(dim=-1)]

    # 2D-RoPE frequencies (rope_2d.py exact formula)
    half_dim = dh // 2  # 16
    bit_base = model.config.bit_rope_base
    lane_base = model.config.lane_rope_base
    inv_freq_bit = 1.0 / (bit_base ** (np.arange(0, half_dim, 2, dtype=np.float64) / half_dim))
    inv_freq_lane = 1.0 / (lane_base ** (np.arange(0, half_dim, 2, dtype=np.float64) / half_dim))
    wl_bit = (2.0 * math.pi / inv_freq_bit).tolist()
    wl_lane = (2.0 * math.pi / inv_freq_lane).tolist()
    rope_spectra: dict[str, Any] = {}

    for label, mha, nw in (
        ("S0.CA", model.sublayers[0].cross_attn, model.sublayers[0].norm_ca.weight.cpu()),
        ("S0.SA", model.sublayers[0].self_attn, model.sublayers[0].norm_sa.weight.cpu()),
        ("S1.SA", model.sublayers[1].self_attn, model.sublayers[1].norm_sa.weight.cpu()),
    ):
        assert mha is not None
        for h in range(nh):
            name = f"{label}.H{h}"
            m_qk, ov, wq_s, wk_s, _wv = _head_bilinear_matrices(mha, nw, h)
            m_np = m_qk.cpu().numpy()
            ov_np = ov.cpu().numpy()
            sv_qk = np.linalg.svd(m_np, compute_uv=False)
            sv_ov = np.linalg.svd(ov_np, compute_uv=False)
            sym = 0.5 * (m_np + m_np.T)
            sym_frac = float(np.sum(sym ** 2) / max(float(np.sum(m_np ** 2)), 1e-12))

            entry: dict[str, Any] = {
                "head_scale_mult": float(mha.log_head_scale[0, h, 0, 0].clamp(-2.0, math.log(8.0)).exp().item())
                if mha.log_head_scale is not None
                else 1.0,
                "qk_frobenius": float(np.linalg.norm(m_np, "fro")),
                "qk_effective_rank": _effective_rank(sv_qk),
                "qk_participation_ratio": _participation_ratio(sv_qk),
                "qk_symmetric_energy_frac": sym_frac,
                "qk_top6_sv": [float(x) for x in sv_qk[:6]],
                "ov_frobenius": float(np.linalg.norm(ov_np, "fro")),
                "ov_trace": float(np.trace(ov_np)),
                "ov_effective_rank": _effective_rank(sv_ov),
                "ov_top6_sv": [float(x) for x in sv_ov[:6]],
            }

            # Register-ID bilinear matrix across x0..x31
            if label == "S0.CA":
                # Energy split across inst_mem slices: [0:128] bit_pos, [128:192] pos, [192:256] lane
                col_e = np.sum(m_np ** 2, axis=0)
                tot_e = max(float(col_e.sum()), 1e-12)
                entry["ca_key_energy_frac_bitpos"] = float(col_e[:128].sum() / tot_e)
                entry["ca_key_energy_frac_pos"] = float(col_e[128:192].sum() / tot_e)
                entry["ca_key_energy_frac_lane"] = float(col_e[192:256].sum() / tot_e)

                # Per-field K-projection Hamming structure (how cleanly K encodes x0..x31 per field)
                field_k_stats = {}
                for fname, off in fields.items():
                    k_vecs = _center(torch.matmul(reg_emb[fname], wk_s.cpu().T)).numpy()  # [32, dh]
                    gram = k_vecs @ k_vecs.T
                    field_k_stats[fname] = _reg_match_stats(gram, hamming_mat)
                    # Also bit-pos energy inside field
                    norms = [float(torch.matmul(bp_n[2 * (off + j) + 1] - bp_n[2 * (off + j)], wk_s.cpu()[:dh, :128].T).norm().item()) for j in range(5)]
                    field_k_stats[fname]["bit_diff_k_norm_mean"] = float(np.mean(norms))
                entry["ca_key_field_reg_structure"] = field_k_stats

                # Field attention selectivity via avg norm of K on bit tokens per field
                field_ranges = {"opcode": (0, 7), "rd": (7, 12), "funct3": (12, 15), "rs1": (15, 20), "rs2": (20, 25), "funct7": (25, 32)}
                field_bit_diff = {}
                for fn, (a_i, b_i) in field_ranges.items():
                    diffs = [float(torch.matmul(bp_n[2 * pos + 1] - bp_n[2 * pos], wk_s.cpu()[:, :128].T).norm().item()) for pos in range(a_i, b_i)]
                    field_bit_diff[fn] = float(np.mean(diffs))
                entry["ca_field_bit_sensitivity_norm"] = field_bit_diff

                # Direct OV transport from instruction bit=1 - bit=0 onto alu_out/mem_wdata/next_pc
                inst_bit_ov_alu = []
                for pos in range(32):
                    dv = torch.zeros(d, dtype=torch.float32)
                    dv[:128] = bp_n[2 * pos + 1] - bp_n[2 * pos]
                    out_v = torch.matmul(ov.cpu(), dv)
                    inst_bit_ov_alu.append(float(torch.dot(out_v, u_alu).item()))
                entry["ov_inst_bit_to_alu_dot_max_abs"] = float(np.max(np.abs(inst_bit_ov_alu)))
                entry["ov_inst_bit_to_alu_dot_mean_abs"] = float(np.mean(np.abs(inst_bit_ov_alu)))
                # Bilinear match between CA-written rd/rs1/rs2 and inst_mem key
                q_rs1 = _center(torch.matmul(reg_emb["rs1"], ca_ov_total.T))
                k_rd = _center(reg_emb["rd"])
                entry["reg_match_ca_ov_rs1_to_rd"] = _reg_match_stats(
                    (q_rs1 @ m_qk.cpu() @ k_rd.T).numpy(), hamming_mat
                )
            else:
                # SA head: register-ID match through composed CA OV image -> SA W_Q^T W_K
                q_r1 = _center(torch.matmul(reg_emb["rs1"], ca_ov_total.T))
                q_r2 = _center(torch.matmul(reg_emb["rs2"], ca_ov_total.T))
                k_rd = _center(torch.matmul(reg_emb["rd"], ca_ov_total.T))
                entry["reg_match_rs1_vs_rd_via_ca_ov"] = _reg_match_stats((q_r1 @ m_qk.cpu() @ k_rd.T).numpy(), hamming_mat)
                entry["reg_match_rs2_vs_rd_via_ca_ov"] = _reg_match_stats((q_r2 @ m_qk.cpu() @ k_rd.T).numpy(), hamming_mat)
                entry["reg_match_rd_vs_rd_via_ca_ov"] = _reg_match_stats((k_rd @ m_qk.cpu() @ k_rd.T).numpy(), hamming_mat)

            # Bit-channel OV readout alignment (bit_state contrasts -> alu_out, mem_wdata, next_pc)
            ov_t = ov.cpu()
            bit_ov = {}
            for cname, cv in (("pc", c_pc), ("rs1", c_r1), ("rs2", c_r2)):
                mapped = torch.matmul(ov_t, cv)
                mn = mapped / mapped.norm().clamp_min(1e-12)
                bit_ov[cname] = {
                    "out_norm": float(mapped.norm().item()),
                    "dot_alu": float(torch.dot(mapped, u_alu).item()),
                    "cos_alu": float(torch.dot(mn, u_alu_n).item()),
                    "dot_mem_wdata": float(torch.dot(mapped, u_mw).item()),
                    "cos_mem_wdata": float(torch.dot(mn, u_mw_n).item()),
                    "dot_next_pc": float(torch.dot(mapped, u_pc).item()),
                    "cos_next_pc": float(torch.dot(mn, u_pc_n).item()),
                }
            # Direct OV image of readout vectors themselves (W_V W_O -> bit_head alignment)
            entry["ov_bit_channel_transport"] = bit_ov
            entry["ov_self_align_alu_cos"] = float(
                F.cosine_similarity(torch.matmul(ov_t, u_alu_n).unsqueeze(0), u_alu_n.unsqueeze(0)).item()
            )
            entry["ov_self_align_alu_dot"] = float(torch.dot(torch.matmul(ov_t, u_alu_n), u_alu_n).item())
            entry["ov_self_align_pc_cos"] = float(
                F.cosine_similarity(torch.matmul(ov_t, u_pc_n).unsqueeze(0), u_pc_n.unsqueeze(0)).item()
            )

            qk_ov_heads[name] = entry

            # 2D-RoPE pair energy: ||W_Q[2p:2p+2]|| * ||W_K[2p:2p+2]||
            wq_cpu = wq_s.cpu()
            wk_cpu = wk_s.cpu()
            pair_e = np.array(
                [
                    float(wq_cpu[2 * p : 2 * p + 2].norm().item() * wk_cpu[2 * p : 2 * p + 2].norm().item())
                    for p in range(dh // 2)
                ],
                dtype=np.float64,
            )
            e_tot = max(float(pair_e.sum()), 1e-12)
            bit_e = pair_e[:8]
            lane_e = pair_e[8:]
            bit_tot = max(float(bit_e.sum()), 1e-12)
            # Induced relative-distance cosine kernel across delta_b = 0..31 and delta_w = 0..3
            db = np.arange(32, dtype=np.float64)[:, None]
            k_bit = (np.cos(db * inv_freq_bit[None, :]) * (bit_e / bit_tot)[None, :]).sum(axis=1)
            dw = np.arange(4, dtype=np.float64)[:, None]
            lane_tot = max(float(lane_e.sum()), 1e-12)
            k_lane = (np.cos(dw * inv_freq_lane[None, :]) * (lane_e / lane_tot)[None, :]).sum(axis=1)
            # Check power-of-2 bit frequencies energy (high-freq p=0..2 vs mid p=3..4 vs low p=5..7)
            pow2_peaks = {str(d_b): float(k_bit[d_b]) for d_b in (0, 1, 2, 4, 8, 16, 31)}
            rope_spectra[name] = {
                "has_rope": label != "S0.CA",
                "bit_pair_energy_norm": (bit_e / bit_tot).tolist(),
                "lane_pair_energy_norm": (lane_e / lane_tot).tolist(),
                "bit_energy_frac_of_total": float(bit_e.sum() / e_tot),
                "lane_energy_frac_of_total": float(lane_e.sum() / e_tot),
                "bit_high_freq_frac_p0_2": float(bit_e[:3].sum() / bit_tot),
                "bit_mid_freq_frac_p3_4": float(bit_e[3:5].sum() / bit_tot),
                "bit_low_freq_frac_p5_7": float(bit_e[5:].sum() / bit_tot),
                "dominant_bit_pair_idx": int(np.argmax(bit_e)),
                "dominant_bit_wavelength": float(wl_bit[int(np.argmax(bit_e))]),
                "dominant_lane_pair_idx": int(np.argmax(lane_e)),
                "dominant_lane_wavelength": float(wl_lane[int(np.argmax(lane_e))]),
                "bit_cosine_kernel_pow2": pow2_peaks,
                "lane_cosine_kernel": k_lane.tolist(),
            }

    payload = {
        "analysis": "part4_weight_space",
        "zero_data": True,
        "loop_step_emb_norms_0_to_15": loop_emb_norms,
        "note_untrained_loop_embs": "Rows 12..15 have norm ~1.6 (=0.1*sqrt(256)), matching untouched init.",
        "inst_mem_stats": {
            "d_bit": 128,
            "d_pos": 64,
            "d_lane": 64,
            "bit_0_vs_1_cos_by_pos": bit_cos_01,
            "bit_0_vs_1_cos_mean": float(np.mean(bit_cos_01)),
            "bit_diff_norm_mean": float(np.mean(bit_diff_norm)),
            "bit_diff_norm_by_pos": bit_diff_norm,
        },
        "rope_2d_config": {
            "bit_base": bit_base,
            "lane_base": lane_base,
            "bit_inv_freq": inv_freq_bit.tolist(),
            "bit_wavelengths": wl_bit,
            "lane_inv_freq": inv_freq_lane.tolist(),
            "lane_wavelengths": wl_lane,
        },
        "heads_qk_ov": qk_ov_heads,
        "rope_spectra": rope_spectra,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _write_json(out_dir, "part4_weight_space.json", payload)


# ---------------------------------------------------------------------------
# Analysis 3: EAP-IG + Path Patching Minimal Sufficient Circuit
# ---------------------------------------------------------------------------


@torch.no_grad()
def _collect_node_outputs_mean(
    model: LainVW4Core, cal_np: dict[str, np.ndarray], device: torch.device, batch_size: int = 64
) -> torch.Tensor:
    """Return calibration-mean residual contribution `[312, 172, 256]` (exact match to 12x26 graph)."""
    loops = model.config.num_loops
    nh = model.config.n_heads
    n_nodes = loops * 26
    accum = torch.zeros((n_nodes, TOTAL_WORK_SLOTS, model.config.d_model), dtype=torch.float64, device=device)
    n = cal_np["pc_base"].shape[0]
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(cal_np, slice(s, e)), device)
        w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])
        ni = 0
        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            s0 = model.sublayers[0]
            assert s0.cross_attn is not None and s0.norm_ca is not None
            ca_ctx, ca_out = _mha_explicit_per_head(s0.cross_attn, s0.norm_ca(w), precomputed_kv=pre_ca_kv)
            ca_hc = _project_head_contribs(s0.cross_attn, ca_ctx)
            for h in range(nh):
                accum[ni] += ca_hc[:, h].double().sum(dim=0)
                ni += 1
            w = w + ca_out
            h_sa = s0.norm_sa(w)
            sa_ctx, sa_out = _mha_explicit_per_head(s0.self_attn, h_sa, h_sa, h_sa)
            sa_hc = _project_head_contribs(s0.self_attn, sa_ctx)
            for h in range(nh):
                accum[ni] += sa_hc[:, h].double().sum(dim=0)
                ni += 1
            w = w + sa_out
            ffn_out = s0.ffn(s0.norm_ffn(w))
            accum[ni] += ffn_out.double().sum(dim=0)
            ni += 1
            w = w + ffn_out

            s1 = model.sublayers[1]
            h_sa1 = s1.norm_sa(w)
            sa1_ctx, sa1_out = _mha_explicit_per_head(s1.self_attn, h_sa1, h_sa1, h_sa1)
            sa1_hc = _project_head_contribs(s1.self_attn, sa1_ctx)
            for h in range(nh):
                accum[ni] += sa1_hc[:, h].double().sum(dim=0)
                ni += 1
            w = w + sa1_out
            ffn1_out = s1.ffn(s1.norm_ffn(w))
            accum[ni] += ffn1_out.double().sum(dim=0)
            ni += 1
            w = w + ffn1_out
    return (accum / float(n)).float()


def _run_with_node_overrides(
    model: LainVW4Core,
    bt: dict[str, torch.Tensor],
    *,
    mean_nodes: torch.Tensor | None = None,
    keep_mask: np.ndarray | None = None,
    alpha_blend: float | None = None,
    clean_cache: list[torch.Tensor] | None = None,
    record_nodes: bool = False,
    ig_leaves: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    """Forward runner over the 312-node graph supporting mean-ablation & exact IG interpolation."""
    loops = model.config.num_loops
    nh = model.config.n_heads
    w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
    loop_embs = model.loop_step_emb(model._loop_ids[:loops])
    recorded: list[torch.Tensor] | None = [] if record_nodes else None
    ni = 0

    def _apply(x: torch.Tensor, idx: int) -> torch.Tensor:
        if recorded is not None:
            recorded.append(x.detach())
        if ig_leaves is not None:
            return ig_leaves[idx]
        if mean_nodes is not None and keep_mask is not None and not keep_mask[idx]:
            return mean_nodes[idx].unsqueeze(0).expand_as(x)
        return x

    for t in range(loops):
        if t > 0:
            w = w + w0_reinj
        w = w + loop_embs[t].view(1, 1, -1)
        s0 = model.sublayers[0]
        assert s0.cross_attn is not None and s0.norm_ca is not None
        ca_ctx, _ = _mha_explicit_per_head(s0.cross_attn, s0.norm_ca(w), precomputed_kv=pre_ca_kv)
        ca_hc = _project_head_contribs(s0.cross_attn, ca_ctx)
        ca_sum = s0.cross_attn.out_proj.bias.view(1, 1, -1)
        for h in range(nh):
            ca_sum = ca_sum + _apply(ca_hc[:, h], ni)
            ni += 1
        w = w + ca_sum

        h_sa = s0.norm_sa(w)
        sa_ctx, _ = _mha_explicit_per_head(s0.self_attn, h_sa, h_sa, h_sa)
        sa_hc = _project_head_contribs(s0.self_attn, sa_ctx)
        sa_sum = s0.self_attn.out_proj.bias.view(1, 1, -1)
        for h in range(nh):
            sa_sum = sa_sum + _apply(sa_hc[:, h], ni)
            ni += 1
        w = w + sa_sum

        ffn_out = s0.ffn(s0.norm_ffn(w))
        w = w + _apply(ffn_out, ni)
        ni += 1

        s1 = model.sublayers[1]
        h_sa1 = s1.norm_sa(w)
        sa1_ctx, _ = _mha_explicit_per_head(s1.self_attn, h_sa1, h_sa1, h_sa1)
        sa1_hc = _project_head_contribs(s1.self_attn, sa1_ctx)
        sa1_sum = s1.self_attn.out_proj.bias.view(1, 1, -1)
        for h in range(nh):
            sa1_sum = sa1_sum + _apply(sa1_hc[:, h], ni)
            ni += 1
        w = w + sa1_sum

        ffn1_out = s1.ffn(s1.norm_ffn(w))
        w = w + _apply(ffn1_out, ni)
        ni += 1

    alu_logits = model._readout(w)[0]
    return alu_logits, recorded


def _compute_eap_ig_and_pruning(
    model: LainVW4Core,
    task_np: dict[str, np.ndarray],
    mean_nodes: torch.Tensor,
    device: torch.device,
    *,
    target_lane: int,
    bit_indices: list[int],
    full_eval_bits: list[int],
    ig_steps: int = 5,
    ig_batch_size: int = 8,
    eval_batch_size: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    names = _node_names(model.config.num_loops, model.config.n_heads)
    n_nodes = len(names)
    n = task_np["pc_base"].shape[0]
    shifts = model._bit_shifts
    ig_scores = np.zeros(n_nodes, dtype=np.float64)
    clean_metric_sum = 0.0
    base_metric_sum = 0.0
    alphas = [(m + 0.5) / ig_steps for m in range(ig_steps)]

    def _metric_fn(alu_logits: torch.Tensor, bt: dict[str, torch.Tensor]) -> torch.Tensor:
        t_b = ((bt["alu_out"][:, target_lane].unsqueeze(-1) >> shifts[bit_indices]) & 1).float()
        return (alu_logits[:, target_lane, bit_indices].float() * (t_b * 2.0 - 1.0)).mean(dim=-1).sum()

    all_off = np.zeros(n_nodes, dtype=bool)
    for s in range(0, n, ig_batch_size):
        e = min(s + ig_batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(task_np, slice(s, e)), device)
        with torch.no_grad():
            clean_logits, clean_nodes = _run_with_node_overrides(model, bt, record_nodes=True)
            assert clean_nodes is not None
            base_logits, _ = _run_with_node_overrides(model, bt, mean_nodes=mean_nodes, keep_mask=all_off)
            clean_metric_sum += float(_metric_fn(clean_logits, bt).item())
            base_metric_sum += float(_metric_fn(base_logits, bt).item())
            deltas = [clean_nodes[i] - mean_nodes[i].unsqueeze(0) for i in range(n_nodes)]
            del clean_nodes

        for alpha in alphas:
            leaves = [
                (mean_nodes[i].unsqueeze(0) + alpha * deltas[i]).detach().requires_grad_(True)
                for i in range(n_nodes)
            ]
            logits_a, _ = _run_with_node_overrides(model, bt, ig_leaves=leaves)
            m_val = _metric_fn(logits_a, bt)
            grads = torch.autograd.grad(m_val, leaves, retain_graph=False, create_graph=False, allow_unused=False)
            for i in range(n_nodes):
                ig_scores[i] += float((deltas[i] * grads[i].detach()).sum().item()) / float(ig_steps)
            del leaves, grads, logits_a, m_val
        del deltas

    ig_scores /= float(n)
    clean_m = clean_metric_sum / float(n)
    base_m = base_metric_sum / float(n)
    ig_sum = float(ig_scores.sum())
    delta_m = clean_m - base_m
    completeness_ratio = float(ig_sum / delta_m) if abs(delta_m) > 1e-6 else None

    # Sufficiency curve (keep top-k% by |EAP-IG| vs 5 random seeds)
    order = np.argsort(-np.abs(ig_scores))
    pcts = [2, 5, 10, 15, 20, 30, 50, 75, 100]
    rng = np.random.default_rng(seed)
    rand_orders = [rng.permutation(n_nodes) for _ in range(5)]

    @torch.no_grad()
    def _eval_mask(keep_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ok_target = np.zeros(n, dtype=np.uint8)
        ok_full = np.zeros(n, dtype=np.uint8)
        margins = np.zeros(n, dtype=np.float32)
        for s in range(0, n, eval_batch_size):
            e = min(s + eval_batch_size, n)
            bt = numpy_w4_batch_to_torch(slice_batch(task_np, slice(s, e)), device)
            logits, _ = _run_with_node_overrides(model, bt, mean_nodes=mean_nodes, keep_mask=keep_mask)
            preds_b = (logits[:, target_lane, :] > 0).long()
            t_b = (bt["alu_out"][:, target_lane].unsqueeze(-1) >> shifts) & 1
            ok_target[s:e] = (preds_b[:, bit_indices] == t_b[:, bit_indices]).all(dim=-1).cpu().numpy().astype(np.uint8)
            ok_full[s:e] = (preds_b[:, full_eval_bits] == t_b[:, full_eval_bits]).all(dim=-1).cpu().numpy().astype(np.uint8)
            m_b = logits[:, target_lane, bit_indices].float() * (t_b[:, bit_indices].float() * 2.0 - 1.0)
            margins[s:e] = m_b.mean(dim=-1).cpu().numpy()
        return ok_target, ok_full, margins

    suff_curve = []
    min_k_95_full = None
    min_k_99_full = None
    min_k_95_tgt = None
    min_k_99_tgt = None

    for pct in pcts:
        k = max(1, int(round(pct * n_nodes / 100.0)))
        km = np.zeros(n_nodes, dtype=bool)
        km[order[:k]] = True
        ok_t, ok_f, m_t = _eval_mask(km)
        r_ok_t, r_ok_f, r_m = [], [], []
        for ro_idx in rand_orders:
            rm = np.zeros(n_nodes, dtype=bool)
            rm[ro_idx[:k]] = True
            ot, of, mt = _eval_mask(rm)
            r_ok_t.append(float(ot.mean()))
            r_ok_f.append(float(of.mean()))
            r_m.append(float(mt.mean()))
        s_t = summarize_binary(ok_t)
        s_f = summarize_binary(ok_f)
        if min_k_95_tgt is None and s_t["rate"] >= 0.95:
            min_k_95_tgt = {"pct": pct, "n_nodes": k}
        if min_k_99_tgt is None and s_t["rate"] >= 0.99:
            min_k_99_tgt = {"pct": pct, "n_nodes": k}
        if min_k_95_full is None and s_f["rate"] >= 0.95:
            min_k_95_full = {"pct": pct, "n_nodes": k}
        if min_k_99_full is None and s_f["rate"] >= 0.99:
            min_k_99_full = {"pct": pct, "n_nodes": k}
        suff_curve.append(
            {
                "keep_pct": pct,
                "n_kept_nodes": k,
                "eap_ig_target_exact": s_t,
                "eap_ig_full32_exact": s_f,
                "eap_ig_target_margin": bootstrap_ci(m_t, n_boot=1000, seed=seed + pct),
                "random_ctrl_target_exact_mean": float(np.mean(r_ok_t)),
                "random_ctrl_target_exact_std": float(np.std(r_ok_t, ddof=1)),
                "random_ctrl_full32_exact_mean": float(np.mean(r_ok_f)),
                "random_ctrl_full32_exact_std": float(np.std(r_ok_f, ddof=1)),
                "random_ctrl_margin_mean": float(np.mean(r_m)),
            }
        )

    return {
        "n_windows": n,
        "ig_steps": ig_steps,
        "target_lane": target_lane,
        "target_bits": bit_indices,
        "metric_clean_mean": clean_m,
        "metric_all_mean_ablated": base_m,
        "metric_delta": delta_m,
        "eap_ig_sum": ig_sum,
        "completeness_ratio": completeness_ratio,
        "minimal_circuit_95_target": min_k_95_tgt,
        "minimal_circuit_99_target": min_k_99_tgt,
        "minimal_circuit_95_full32": min_k_95_full,
        "minimal_circuit_99_full32": min_k_99_full,
        "top_20_nodes_by_abs_ig": [
            {"node": names[int(i)], "ig_score": float(ig_scores[i]), "abs_ig": float(abs(ig_scores[i]))}
            for i in order[:20]
        ],
        "sufficiency_curve": suff_curve,
        "all_node_ig_scores": {names[i]: float(ig_scores[i]) for i in range(n_nodes)},
    }


@torch.no_grad()
def _targeted_path_patching_raw(
    model: LainVW4Core,
    device: torch.device,
    *,
    sender_sub: int = 0,
    sender_head: int = 2,
    n_pairs: int = 128,
    seed: int = 0,
) -> dict[str, Any]:
    """Isolate counterfactual paths from `S0.H2` (lane 0 -> lane 1 RAW):
      (total) H2 -> everything downstream
      (i)     H2 -> FFN (no direct residual skip, SA/CA frozen clean)
      (i_all) H2 -> FFN -> downstream (SA/CA frozen only at H2-input, FFNs open)
      (ii)    H2 -> direct residual -> final_norm (all downstream frozen clean)
      (iii)   H2 -> later SA heads (FFN/CA frozen clean, no direct residual skip)
      (iv)    H2 -> later CA queries (SA/FFN frozen clean, no direct residual skip)
    """
    rng = np.random.default_rng(seed)
    pc = ((rng.integers(0x1000, 0x80000, size=n_pairs) << 2) & MASK32).astype(np.uint32)
    inst_c = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_c = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_c = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_x = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_x = np.zeros((n_pairs, 4), dtype=np.uint32)
    for i in range(n_pairs):
        regs = rng.choice(np.arange(1, 32), size=12, replace=False).tolist()
        rd0, rd1, rd2, rd3 = regs[0:4]
        inst_c[i, 0] = enc_add(rd0, regs[4], regs[5])
        inst_c[i, 1] = enc_xor(rd1, rd0, regs[6])
        inst_c[i, 2] = enc_add(rd2, regs[7], regs[8])
        inst_c[i, 3] = enc_or(rd3, regs[9], regs[10])
        for w in range(4):
            v1 = _rand_u32(rng)
            v2 = _rand_u32(rng)
            r1_c[i, w] = v1
            r2_c[i, w] = v2
            r1_x[i, w] = v1
            r2_x[i, w] = v2
        # Corrupt lane 0 rs1 only -> changes rd0 value and flips ~16 bits of lane 1!
        r1_x[i, 0] = r1_c[i, 0] ^ _rand_u32(rng)

    clean_np = build_window_batch(pc, inst_c, r1_c, r2_c)
    corr_np = build_window_batch(pc, inst_c, r1_x, r2_x)
    loops = model.config.num_loops
    shifts = model._bit_shifts
    lane1_slots = lane_bit_slots(1)
    chunk_size = 16  # keep cached per-head tensors < 1.1 GiB VRAM

    modes = [
        ("total_h2", "total"),
        ("h2_to_ffn_only_no_direct", "to_ffn_only"),
        ("h2_to_ffn_then_all_downstream", "to_ffn_then_free"),
        ("h2_to_direct_residual_only", "to_direct_only"),
        ("h2_to_later_sa_only_no_direct", "to_sa_only"),
        ("h2_to_later_ca_only_no_direct", "to_ca_only"),
    ]

    def _run_capture(bt: dict[str, torch.Tensor]) -> dict[str, Any]:
        w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])
        cache: dict[tuple[int, str], torch.Tensor] = {}
        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            s0 = model.sublayers[0]
            assert s0.cross_attn is not None and s0.norm_ca is not None
            _, ca_out = _mha_explicit_per_head(s0.cross_attn, s0.norm_ca(w), precomputed_kv=pre_ca_kv)
            cache[(t, "s0_ca")] = ca_out
            w = w + ca_out
            h_sa = s0.norm_sa(w)
            sa_ctx, _ = _mha_explicit_per_head(s0.self_attn, h_sa, h_sa, h_sa)
            sa_hc = _project_head_contribs(s0.self_attn, sa_ctx)
            cache[(t, "s0_sa_hc")] = sa_hc
            w = w + sa_hc.sum(dim=1) + s0.self_attn.out_proj.bias.view(1, 1, -1)
            f0 = s0.ffn(s0.norm_ffn(w))
            cache[(t, "s0_ffn")] = f0
            w = w + f0
            s1 = model.sublayers[1]
            h_sa1 = s1.norm_sa(w)
            sa1_ctx, _ = _mha_explicit_per_head(s1.self_attn, h_sa1, h_sa1, h_sa1)
            sa1_hc = _project_head_contribs(s1.self_attn, sa1_ctx)
            cache[(t, "s1_sa_hc")] = sa1_hc
            w = w + sa1_hc.sum(dim=1) + s1.self_attn.out_proj.bias.view(1, 1, -1)
            f1 = s1.ffn(s1.norm_ffn(w))
            cache[(t, "s1_ffn")] = f1
            w = w + f1
        logits = model._readout(w)[0][:, 1, :].float()
        return {"cache": cache, "logits": logits}

    def _run_path_chunk(
        btc: dict[str, torch.Tensor],
        cc: dict[str, Any],
        cx: dict[str, Any],
        diff_mask: torch.Tensor,
        y_x: torch.Tensor,
        dir_x: torch.Tensor,
        denom: torch.Tensor,
        mode: str,
        *,
        loop_filter: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        w, w0_reinj, pre_ca_kv = _prepare_w0(model, btc["pc_base"], btc["insts"], btc["rs1_vals"], btc["rs2_vals"])
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])
        cum_delta = torch.zeros_like(w)

        def _delta_h2(t: int) -> torch.Tensor:
            if loop_filter is not None and t != loop_filter:
                return torch.zeros_like(w)
            key = (t, "s0_sa_hc" if sender_sub == 0 else "s1_sa_hc")
            return cx["cache"][key][:, sender_head] - cc["cache"][key][:, sender_head]

        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            s0 = model.sublayers[0]
            assert s0.cross_attn is not None and s0.norm_ca is not None

            if mode in ("total", "to_ca_only"):
                _, ca_out = _mha_explicit_per_head(s0.cross_attn, s0.norm_ca(w), precomputed_kv=pre_ca_kv)
            else:
                ca_out = cc["cache"][(t, "s0_ca")]
            w = w + ca_out

            if mode in ("total", "to_sa_only"):
                h_sa = s0.norm_sa(w)
                sa_ctx, _ = _mha_explicit_per_head(s0.self_attn, h_sa, h_sa, h_sa)
                sa_hc = _project_head_contribs(s0.self_attn, sa_ctx)
                if sender_sub == 0 and (loop_filter is None or t == loop_filter):
                    sa_hc = sa_hc.clone()
                    sa_hc[:, sender_head, lane1_slots, :] = cx["cache"][(t, "s0_sa_hc")][:, sender_head, lane1_slots, :]
                sa_sum = sa_hc.sum(dim=1) + s0.self_attn.out_proj.bias.view(1, 1, -1)
                if mode == "to_sa_only" and sender_sub == 0:
                    d_h = _delta_h2(t)
                    d_replace = torch.zeros_like(d_h)
                    d_replace[:, lane1_slots, :] = d_h[:, lane1_slots, :]
                    cum_delta = cum_delta + d_replace
            else:
                sa_hc_c = cc["cache"][(t, "s0_sa_hc")]
                sa_sum = sa_hc_c.sum(dim=1) + s0.self_attn.out_proj.bias.view(1, 1, -1)
                if sender_sub == 0:
                    d_h = _delta_h2(t)
                    d_replace = torch.zeros_like(d_h)
                    d_replace[:, lane1_slots, :] = d_h[:, lane1_slots, :]
                    sa_sum = sa_sum + d_replace
                    cum_delta = cum_delta + d_replace
            w = w + sa_sum

            if mode == "to_ffn_then_free":
                f0 = s0.ffn(s0.norm_ffn(w))
                w = (w - cum_delta) + f0
                cum_delta = torch.zeros_like(w)
            elif mode in ("total", "to_ffn_only"):
                f0 = s0.ffn(s0.norm_ffn(w))
                w = w + f0
            else:
                f0 = cc["cache"][(t, "s0_ffn")]
                w = w + f0

            s1 = model.sublayers[1]
            if mode in ("total", "to_sa_only", "to_ffn_then_free"):
                h_sa1 = s1.norm_sa(w)
                sa1_ctx, _ = _mha_explicit_per_head(s1.self_attn, h_sa1, h_sa1, h_sa1)
                sa1_hc = _project_head_contribs(s1.self_attn, sa1_ctx)
                sa1_sum = sa1_hc.sum(dim=1) + s1.self_attn.out_proj.bias.view(1, 1, -1)
            else:
                sa1_hc_c = cc["cache"][(t, "s1_sa_hc")]
                sa1_sum = sa1_hc_c.sum(dim=1) + s1.self_attn.out_proj.bias.view(1, 1, -1)
            w = w + sa1_sum

            if mode in ("total", "to_ffn_only", "to_ffn_then_free"):
                f1 = s1.ffn(s1.norm_ffn(w))
            else:
                f1 = cc["cache"][(t, "s1_ffn")]
            w = w + f1

        if mode in ("to_ffn_only", "to_sa_only", "to_ca_only"):
            w = w - cum_delta

        logits_p = model._readout(w)[0][:, 1, :].float()
        num = ((logits_p - cc["logits"]) * dir_x * diff_mask).sum(dim=-1) / diff_mask.sum(dim=-1).clamp_min(1.0)
        frac = (num / denom.clamp_min(1e-4)).cpu().numpy()
        flip_acc = (((logits_p > 0).float() == y_x) * diff_mask).sum(dim=-1) / diff_mask.sum(dim=-1).clamp_min(1.0)
        return frac, flip_acc.cpu().numpy()

    all_frac: dict[str, list[np.ndarray]] = {k: [] for k, _ in modes}
    all_facc: dict[str, list[np.ndarray]] = {k: [] for k, _ in modes}
    pl_frac: dict[int, list[np.ndarray]] = {t: [] for t in range(loops)}
    pl_facc: dict[int, list[np.ndarray]] = {t: [] for t in range(loops)}
    flipped_bits_total = 0.0

    for s in range(0, n_pairs, chunk_size):
        e = min(s + chunk_size, n_pairs)
        btc = numpy_w4_batch_to_torch(slice_batch(clean_np, slice(s, e)), device)
        btx = numpy_w4_batch_to_torch(slice_batch(corr_np, slice(s, e)), device)
        cc = _run_capture(btc)
        cx = _run_capture(btx)
        y_c = ((btc["alu_out"][:, 1].unsqueeze(-1) >> shifts) & 1).float()
        y_x = ((btx["alu_out"][:, 1].unsqueeze(-1) >> shifts) & 1).float()
        diff_mask = (y_c != y_x).float()
        flipped_bits_total += float(diff_mask.sum().item())
        dir_x = y_x * 2.0 - 1.0
        denom = ((cx["logits"] - cc["logits"]) * dir_x * diff_mask).sum(dim=-1) / diff_mask.sum(dim=-1).clamp_min(1.0)
        for key_name, m_str in modes:
            frac, f_acc = _run_path_chunk(btc, cc, cx, diff_mask, y_x, dir_x, denom, m_str, loop_filter=None)
            all_frac[key_name].append(frac)
            all_facc[key_name].append(f_acc)
        for t in range(loops):
            frac, f_acc = _run_path_chunk(btc, cc, cx, diff_mask, y_x, dir_x, denom, "total", loop_filter=t)
            pl_frac[t].append(frac)
            pl_facc[t].append(f_acc)
        del cc, cx, btc, btx

    all_loops_res = {}
    for key_name, _ in modes:
        fc = np.concatenate(all_frac[key_name])
        fa = np.concatenate(all_facc[key_name])
        all_loops_res[key_name] = {
            "norm_effect_frac": bootstrap_ci(fc, n_boot=1000, seed=seed + 17),
            "flipped_bit_rate": bootstrap_ci(fa, n_boot=1000, seed=seed + 19),
        }

    per_loop_total = []
    for t in range(loops):
        fc = np.concatenate(pl_frac[t])
        fa = np.concatenate(pl_facc[t])
        per_loop_total.append(
            {
                "loop": t,
                "norm_effect_mean": float(fc.mean()),
                "norm_effect_ci95": bootstrap_ci(fc, n_boot=500, seed=seed + 100 + t)["ci95"],
                "flipped_bit_rate_mean": float(fa.mean()),
            }
        )
    peak_t = max(per_loop_total, key=lambda x: x["norm_effect_mean"])["loop"]

    pk_frac: dict[str, list[np.ndarray]] = {k: [] for k, _ in modes}
    pk_facc: dict[str, list[np.ndarray]] = {k: [] for k, _ in modes}
    for s in range(0, n_pairs, chunk_size):
        e = min(s + chunk_size, n_pairs)
        btc = numpy_w4_batch_to_torch(slice_batch(clean_np, slice(s, e)), device)
        btx = numpy_w4_batch_to_torch(slice_batch(corr_np, slice(s, e)), device)
        cc = _run_capture(btc)
        cx = _run_capture(btx)
        y_c = ((btc["alu_out"][:, 1].unsqueeze(-1) >> shifts) & 1).float()
        y_x = ((btx["alu_out"][:, 1].unsqueeze(-1) >> shifts) & 1).float()
        diff_mask = (y_c != y_x).float()
        dir_x = y_x * 2.0 - 1.0
        denom = ((cx["logits"] - cc["logits"]) * dir_x * diff_mask).sum(dim=-1) / diff_mask.sum(dim=-1).clamp_min(1.0)
        for key_name, m_str in modes:
            frac, f_acc = _run_path_chunk(btc, cc, cx, diff_mask, y_x, dir_x, denom, m_str, loop_filter=peak_t)
            pk_frac[key_name].append(frac)
            pk_facc[key_name].append(f_acc)
        del cc, cx, btc, btx

    peak_res = {}
    for key_name, _ in modes:
        fc = np.concatenate(pk_frac[key_name])
        fa = np.concatenate(pk_facc[key_name])
        peak_res[key_name] = {
            "norm_effect_frac": bootstrap_ci(fc, n_boot=1000, seed=seed + 200),
            "flipped_bit_rate": bootstrap_ci(fa, n_boot=1000, seed=seed + 201),
        }
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "sender": f"S{sender_sub}.SA.H{sender_head}",
        "n_pairs": n_pairs,
        "mean_flipped_bits_per_pair": float(flipped_bits_total / max(n_pairs, 1)),
        "all_loops_patched_lane1_slots": all_loops_res,
        "per_loop_total_effect": per_loop_total,
        "peak_loop": peak_t,
        "peak_loop_path_decomposition": peak_res,
    }


def run_analysis_3_eap_circuit(model: LainVW4Core, device: torch.device, out_dir: Path) -> None:
    t0 = time.perf_counter()
    print("[Analysis 3] EAP-IG + Path Patching Minimal Sufficient Circuit ...", flush=True)
    _set_seeds(SEED_BASE + 3)

    cal_np = generate_w4_batch(256, seed=SEED_BASE + 301, balanced_scenarios=True)
    mean_nodes = _collect_node_outputs_mean(model, cal_np, device, batch_size=64)

    raw_np = make_raw_chain_windows(128, 1, seed=SEED_BASE + 302)
    carry_np = make_carry_add_windows(128, 16, 16, seed=SEED_BASE + 303, fixed_start_zero=True)

    eap_raw = _compute_eap_ig_and_pruning(
        model,
        raw_np,
        mean_nodes,
        device,
        target_lane=1,
        bit_indices=list(range(32)),
        full_eval_bits=list(range(32)),
        ig_steps=5,
        ig_batch_size=8,
        eval_batch_size=64,
        seed=SEED_BASE + 310,
    )
    print(
        f"  RAW 0->1 EAP-IG: completeness={eap_raw['completeness_ratio']}, min95={eap_raw['minimal_circuit_95_full32']}, min99={eap_raw['minimal_circuit_99_full32']}",
        flush=True,
    )
    eap_carry = _compute_eap_ig_and_pruning(
        model,
        carry_np,
        mean_nodes,
        device,
        target_lane=0,
        bit_indices=[16],
        full_eval_bits=list(range(32)),
        ig_steps=5,
        ig_batch_size=8,
        eval_batch_size=64,
        seed=SEED_BASE + 320,
    )
    print(
        f"  Carry L=16 bit16 EAP-IG: completeness={eap_carry['completeness_ratio']}, min95_bit16={eap_carry['minimal_circuit_95_target']}, min95_full32={eap_carry['minimal_circuit_95_full32']}",
        flush=True,
    )

    pp_h2 = _targeted_path_patching_raw(model, device, sender_sub=0, sender_head=2, n_pairs=128, seed=SEED_BASE + 330)
    pp_ctrl_h0 = _targeted_path_patching_raw(model, device, sender_sub=0, sender_head=0, n_pairs=128, seed=SEED_BASE + 330)

    payload = {
        "analysis": "part4_eap_circuit",
        "seed_base": SEED_BASE + 3,
        "graph_topology": {
            "num_loops": model.config.num_loops,
            "s0_components": 17,
            "s1_components": 9,
            "components_per_loop": 26,
            "total_nodes": model.config.num_loops * 26,
            "note": "Only S0 has cross_attn in core_w4.py (has_cross_attn=(idx==0)), so exact graph is 12x26=312 nodes.",
        },
        "calibration_mean_n": 256,
        "eap_ig_raw_0to1": eap_raw,
        "eap_ig_carry_L16_bit16": eap_carry,
        "path_patching_raw_S0_H2": pp_h2,
        "path_patching_raw_S0_H0_control": pp_ctrl_h0,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _write_json(out_dir, "part4_eap_circuit.json", payload)


# ---------------------------------------------------------------------------
# Analysis 4: Boundless DAS (Rotated Subspace IIA + Dual-RAW Collision)
# ---------------------------------------------------------------------------


def _make_carry16_pairs(n_pairs: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Build `(base, src)` ADD pairs in lane 0 with identical bits `16..31` and flipped `C_16`."""
    rng = np.random.default_rng(seed)
    pc = ((rng.integers(0x1000, 0x80000, size=n_pairs) << 2) & MASK32).astype(np.uint32)
    insts = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_b = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_b = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_s = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_s = np.zeros((n_pairs, 4), dtype=np.uint32)
    cf_bit16 = np.zeros(n_pairs, dtype=np.int64)
    for i in range(n_pairs):
        regs = rng.choice(np.arange(1, 32), size=12, replace=False).tolist()
        insts[i, 0] = enc_add(regs[0], regs[1], regs[2])
        for w in range(1, 4):
            insts[i, w] = enc_xor(regs[3 * w], regs[3 * w + 1], regs[3 * w + 2])
            v1, v2 = _rand_u32(rng), _rand_u32(rng)
            r1_b[i, w] = r1_s[i, w] = v1
            r2_b[i, w] = r2_s[i, w] = v2
        # Identical upper bits 16..31 (with p[16]=0 or random); opposite carry-out C_16 via lower 16 bits
        hi_a = int(rng.integers(0, 1 << 16)) << 16
        hi_b = int(rng.integers(0, 1 << 16)) << 16
        base_c16 = int(rng.integers(0, 2))
        src_c16 = 1 - base_c16
        a_lo_b, b_lo_b = _sample_add_operands_with_carry(rng, 16, start_bit=0, force_gen=bool(base_c16))
        a_lo_s, b_lo_s = _sample_add_operands_with_carry(rng, 16, start_bit=0, force_gen=bool(src_c16))
        a_lo_b &= 0xFFFF
        b_lo_b &= 0xFFFF
        a_lo_s &= 0xFFFF
        b_lo_s &= 0xFFFF
        # Verify exact carry-out C_16
        assert ((a_lo_b + b_lo_b) >> 16) == base_c16
        assert ((a_lo_s + b_lo_s) >> 16) == src_c16
        r1_b[i, 0] = np.uint32(hi_a | a_lo_b)
        r2_b[i, 0] = np.uint32(hi_b | b_lo_b)
        r1_s[i, 0] = np.uint32(hi_a | a_lo_s)
        r2_s[i, 0] = np.uint32(hi_b | b_lo_s)
        cf_bit16[i] = ((hi_a >> 16) & 1) ^ ((hi_b >> 16) & 1) ^ src_c16
    return build_window_batch(pc, insts, r1_b, r2_b), build_window_batch(pc, insts, r1_s, r2_s), cf_bit16


def _make_dual_raw_pairs(
    n_pairs: int, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Build `(base, src)` dual-RAW `{0,1} -> 2` (`xor`) pairs where BOTH v0 and v1 change."""
    rng = np.random.default_rng(seed)
    pc = ((rng.integers(0x1000, 0x80000, size=n_pairs) << 2) & MASK32).astype(np.uint32)
    insts = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_b = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_b = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_s = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_s = np.zeros((n_pairs, 4), dtype=np.uint32)
    for i in range(n_pairs):
        regs = rng.choice(np.arange(1, 32), size=10, replace=False).tolist()
        rd0, rd1, rd2, rd3 = regs[0:4]
        insts[i, 0] = enc_add(rd0, regs[4], regs[5])
        insts[i, 1] = enc_add(rd1, regs[6], regs[7])
        insts[i, 2] = enc_xor(rd2, rd0, rd1)
        insts[i, 3] = enc_or(rd3, regs[8], regs[9])
        for w in range(4):
            vb1, vb2 = _rand_u32(rng), _rand_u32(rng)
            r1_b[i, w] = vb1
            r2_b[i, w] = vb2
            if w in (0, 1):
                r1_s[i, w] = _rand_u32(rng)
                r2_s[i, w] = _rand_u32(rng)
            else:
                r1_s[i, w] = vb1
                r2_s[i, w] = vb2
    base = build_window_batch(pc, insts, r1_b, r2_b)
    src = build_window_batch(pc, insts, r1_s, r2_s)
    # Counterfactual lane-2 outputs:
    # cf_u0 = src.v0 XOR base.v1 ; cf_u1 = base.v0 XOR src.v1
    cf_u0 = (src["alu_out"][:, 0] ^ base["alu_out"][:, 1]).astype(np.uint32)
    cf_u1 = (base["alu_out"][:, 0] ^ src["alu_out"][:, 1]).astype(np.uint32)
    return base, src, cf_u0, cf_u1


@torch.no_grad()
def _extract_state_and_suffix_ctx(
    model: LainVW4Core, batch_np: dict[str, np.ndarray], t_loop: int, device: torch.device, batch_size: int = 256
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    n = batch_np["pc_base"].shape[0]
    hs, reinjs, ks, vs = [], [], [], []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        w, w0_reinj, (k_ca, v_ca) = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        loop_embs = model.loop_step_emb(model._loop_ids[:t_loop])
        for step_idx in range(t_loop):
            if step_idx > 0:
                w = w + w0_reinj
            w = w + loop_embs[step_idx].view(1, 1, -1)
            for sub_idx, sublayer in enumerate(model.sublayers):
                w, _, _ = sublayer(w, None, precomputed_ca_kv=(k_ca, v_ca) if sub_idx == 0 else None, need_weights=False)
        hs.append(w.float().cpu())
        reinjs.append(w0_reinj.float().cpu())
        ks.append(k_ca.float().cpu())
        vs.append(v_ca.float().cpu())
    return torch.cat(hs, 0), torch.cat(reinjs, 0), (torch.cat(ks, 0), torch.cat(vs, 0))


def _run_suffix_from_t(
    model: LainVW4Core,
    w: torch.Tensor,
    w0_reinj: torch.Tensor,
    pre_ca_kv: tuple[torch.Tensor, torch.Tensor],
    t_start: int,
) -> torch.Tensor:
    loops = model.config.num_loops
    loop_embs = model.loop_step_emb(model._loop_ids[:loops])
    for step_idx in range(t_start, loops):
        if step_idx > 0:
            w = w + w0_reinj
        w = w + loop_embs[step_idx].view(1, 1, -1)
        for sub_idx, sublayer in enumerate(model.sublayers):
            w, _, _ = sublayer(w, None, precomputed_ca_kv=pre_ca_kv if sub_idx == 0 else None, need_weights=False)
    return model._readout(w)[0]  # [B, 4, 32]


def _orthogonal_from_param(a_raw: torch.Tensor) -> torch.Tensor:
    skew = a_raw - a_raw.T
    return torch.linalg.matrix_exp(skew)


def _train_das_subspace(
    model: LainVW4Core,
    h_base_tr: torch.Tensor,
    h_src_tr: torch.Tensor,
    reinj_tr: torch.Tensor,
    kv_tr: tuple[torch.Tensor, torch.Tensor],
    tgt_tr: torch.Tensor,
    h_base_te: torch.Tensor,
    h_src_te: torch.Tensor,
    reinj_te: torch.Tensor,
    kv_te: tuple[torch.Tensor, torch.Tensor],
    tgt_te: torch.Tensor,
    *,
    t_loop: int,
    d_sub: int,
    token_indices: list[int],
    target_lane: int,
    target_bits: list[int],
    device: torch.device,
    steps: int = 80,
    batch_size: int = 128,
    seed: int = 0,
    random_ctrl_only: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train `R = matrix_exp(A - A^T) in O(256)` for Boundless DAS; return `(U [256, d_sub], metrics)`."""
    d_model = model.config.d_model
    g = torch.Generator(device="cpu").manual_seed(seed)

    def _eval_R(r_mat: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        u = r_mat[:, :d_sub]  # [256, d_sub]
        proj = u @ u.T  # [256, 256]
        n = h_base_te.shape[0]
        bit_ok = []
        exact_ok = []
        with torch.no_grad():
            for s in range(0, n, 128):
                e = min(s + 128, n)
                hb = h_base_te[s:e].to(device)
                hs = h_src_te[s:e].to(device)
                w_iv = hb.clone()
                delta = (hs[:, token_indices, :] - hb[:, token_indices, :]) @ proj
                w_iv[:, token_indices, :] = hb[:, token_indices, :] + delta
                logits = _run_suffix_from_t(
                    model, w_iv, reinj_te[s:e].to(device), (kv_te[0][s:e].to(device), kv_te[1][s:e].to(device)), t_loop
                )
                pred_b = (logits[:, target_lane, target_bits] > 0).long()
                tb = tgt_te[s:e].to(device)
                eq = (pred_b == tb)
                bit_ok.append(eq.float().mean(dim=-1).cpu().numpy())
                exact_ok.append(eq.all(dim=-1).cpu().numpy().astype(np.uint8))
        return np.concatenate(bit_ok), np.concatenate(exact_ok)

    # Random Haar orthogonal controls (3 seeds)
    rand_bit_means, rand_ex_means = [], []
    for ri in range(3):
        rm = torch.randn(d_model, d_model, generator=torch.Generator().manual_seed(seed + 500 + ri))
        q_rand, _ = torch.linalg.qr(rm)
        rb, re = _eval_R(q_rand.to(device))
        rand_bit_means.append(float(rb.mean()))
        rand_ex_means.append(float(re.mean()))

    # No-intervention baseline (U=0)
    zero_proj = torch.zeros((d_model, d_sub), device=device)
    with torch.no_grad():
        logits_0 = []
        for s in range(0, h_base_te.shape[0], 128):
            e = min(s + 128, h_base_te.shape[0])
            logits_0.append(
                _run_suffix_from_t(
                    model,
                    h_base_te[s:e].to(device),
                    reinj_te[s:e].to(device),
                    (kv_te[0][s:e].to(device), kv_te[1][s:e].to(device)),
                    t_loop,
                )[:, target_lane, target_bits].cpu()
            )
        l0 = torch.cat(logits_0, 0)
        no_iv_eq = ((l0 > 0).long() == tgt_te)
        no_iv_bit = float(no_iv_eq.float().mean().item())
        no_iv_ex = float(no_iv_eq.all(dim=-1).float().mean().item())

    if random_ctrl_only:
        return zero_proj.cpu().numpy(), {"rand_bit_iia_mean": float(np.mean(rand_bit_means))}

    # Note: near-identity initialization (R = exp(A - A^T) ≈ I) starts both U0 and U1
    # at the same canonical basis span(e_0..e_{d_sub-1}), so t=4,6 Grassmann cos_theta
    # reflects initialization overlap rather than learned subspace collinearity (and at
    # t=8 U0 remains near the no-intervention baseline). The valid causal finding is
    # the t=8 U1 vs U0 bitIIA asymmetry, not early cos_theta overlap.
    a_param = nn.Parameter(torch.zeros((d_model, d_model), device=device))
    with torch.no_grad():
        a_param.copy_(0.01 * torch.randn((d_model, d_model), generator=g).to(device))
    opt = torch.optim.Adam([a_param], lr=0.06)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.005)
    n_tr = h_base_tr.shape[0]
    mb_size = min(64, batch_size)
    n_mb = max(1, batch_size // mb_size)
    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        for _mb in range(n_mb):
            idx = torch.randint(0, n_tr, (mb_size,), generator=g)
            hb = h_base_tr[idx].to(device)
            hs = h_src_tr[idx].to(device)
            rj = reinj_tr[idx].to(device)
            kv = (kv_tr[0][idx].to(device), kv_tr[1][idx].to(device))
            tb = tgt_tr[idx].to(device).float()

            r_mat = _orthogonal_from_param(a_param)
            u = r_mat[:, :d_sub]
            proj = u @ u.T
            w_iv = hb.clone()
            delta = (hs[:, token_indices, :] - hb[:, token_indices, :]) @ proj
            w_iv[:, token_indices, :] = hb[:, token_indices, :] + delta
            logits = _run_suffix_from_t(model, w_iv, rj, kv, t_loop)[:, target_lane, target_bits].float()
            loss = F.binary_cross_entropy_with_logits(logits, tb) / float(n_mb)
            loss.backward()
            del hb, hs, rj, kv, tb, w_iv, delta, logits, loss
        opt.step()
        sched.step()

    with torch.no_grad():
        r_final = _orthogonal_from_param(a_param)
        ortho_err = float((r_final.T @ r_final - torch.eye(d_model, device=device)).abs().max().item())
        u_final = r_final[:, :d_sub].detach().cpu().numpy()
        tr_bit_arr, tr_ex_arr = _eval_R(r_final)

    res = {
        "t_loop": t_loop,
        "d_sub": d_sub,
        "ortho_max_err": ortho_err,
        "no_iv_bit_iia": no_iv_bit,
        "no_iv_exact_iia": no_iv_ex,
        "das_bit_iia": bootstrap_ci(tr_bit_arr, n_boot=1000, seed=seed + 1),
        "das_exact_iia": summarize_binary(tr_ex_arr),
        "random_ortho_bit_iia_mean": float(np.mean(rand_bit_means)),
        "random_ortho_bit_iia_std": float(np.std(rand_bit_means, ddof=1)),
        "random_ortho_exact_iia_mean": float(np.mean(rand_ex_means)),
    }
    return u_final, res


def _grassmann_overlap(u0: np.ndarray, u1: np.ndarray, *, d_dim: int = 256, n_rand: int = 200, seed: int = 0) -> dict[str, Any]:
    s = np.linalg.svd(u0.T @ u1, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    k = u0.shape[1]
    rng = np.random.default_rng(seed)
    r_means, r_maxs, r_projs = [], [], []
    for _ in range(n_rand):
        a, _ = np.linalg.qr(rng.standard_normal((d_dim, k)))
        b, _ = np.linalg.qr(rng.standard_normal((d_dim, k)))
        sr = np.clip(np.linalg.svd(a.T @ b, compute_uv=False), 0.0, 1.0)
        r_means.append(float(sr.mean()))
        r_maxs.append(float(sr.max()))
        r_projs.append(float(np.sum(sr ** 2) / k))
    return {
        "d_sub": k,
        "cos_principal_angles": [float(x) for x in s],
        "mean_cos_theta": float(s.mean()),
        "max_cos_theta": float(s.max()),
        "min_cos_theta": float(s.min()),
        "proj_frob_overlap": float(np.sum(s ** 2) / k),
        "chordal_dist": float(math.sqrt(max(float(np.sum(1.0 - s ** 2)), 0.0))),
        "random_ctrl_mean_cos_theta": float(np.mean(r_means)),
        "random_ctrl_mean_cos_ci95": [float(x) for x in np.quantile(r_means, [0.025, 0.975])],
        "random_ctrl_max_cos_theta": float(np.mean(r_maxs)),
        "random_ctrl_max_cos_ci95": [float(x) for x in np.quantile(r_maxs, [0.025, 0.975])],
        "random_ctrl_proj_frob_overlap": float(np.mean(r_projs)),
    }


def run_analysis_4_das_subspace(model: LainVW4Core, device: torch.device, out_dir: Path) -> None:
    t0 = time.perf_counter()
    print("[Analysis 4] Boundless DAS Subspace Alignment & Dual-RAW Collision ...", flush=True)
    _set_seeds(SEED_BASE + 4)

    # (a) Carry-out C_16 counterfactual pairs
    c_base_tr, c_src_tr, c_cf_tr = _make_carry16_pairs(1024, seed=SEED_BASE + 401)
    c_base_te, c_src_te, c_cf_te = _make_carry16_pairs(512, seed=SEED_BASE + 402)
    c_tgt_tr = torch.from_numpy(c_cf_tr).unsqueeze(-1)  # [1024, 1]
    c_tgt_te = torch.from_numpy(c_cf_te).unsqueeze(-1)  # [512, 1]

    carry_results = []
    carry_bit15_check = []
    for t_loop in (4, 6, 8):
        hb_tr, rj_tr, kv_tr = _extract_state_and_suffix_ctx(model, c_base_tr, t_loop, device)
        hs_tr, _, _ = _extract_state_and_suffix_ctx(model, c_src_tr, t_loop, device)
        hb_te, rj_te, kv_te = _extract_state_and_suffix_ctx(model, c_base_te, t_loop, device)
        hs_te, _, _ = _extract_state_and_suffix_ctx(model, c_src_te, t_loop, device)
        for d_sub in (1, 2, 4, 8, 16):
            _, metrics = _train_das_subspace(
                model, hb_tr, hs_tr, rj_tr, kv_tr, c_tgt_tr,
                hb_te, hs_te, rj_te, kv_te, c_tgt_te,
                t_loop=t_loop, d_sub=d_sub,
                token_indices=[bit_slot(0, 16)], target_lane=0, target_bits=[16],
                device=device, steps=70, batch_size=128, seed=SEED_BASE + 410 + t_loop * 100 + d_sub,
            )
            metrics["token_site"] = "B_{0,16}"
            carry_results.append(metrics)
            print(
                f"  DAS C_16 B_{{0,16}} t={t_loop} d={d_sub:2d}: IIA={metrics['das_exact_iia']['rate']:.3f} vs rand={metrics['random_ortho_exact_iia_mean']:.3f}",
                flush=True,
            )
        # Also check B_{0,15} (producer site) at d_sub=4
        _, m15 = _train_das_subspace(
            model, hb_tr, hs_tr, rj_tr, kv_tr, c_tgt_tr,
            hb_te, hs_te, rj_te, kv_te, c_tgt_te,
            t_loop=t_loop, d_sub=4,
            token_indices=[bit_slot(0, 15)], target_lane=0, target_bits=[16],
            device=device, steps=70, batch_size=128, seed=SEED_BASE + 420 + t_loop * 100,
        )
        m15["token_site"] = "B_{0,15}"
        carry_bit15_check.append(m15)
        del hb_tr, hs_tr, hb_te, hs_te, rj_tr, rj_te, kv_tr, kv_te

    # (b) Dual-RAW subspace collision ({0, 1} -> 2)
    d_base_tr, d_src_tr, u0_cf_tr, u1_cf_tr = _make_dual_raw_pairs(1024, seed=SEED_BASE + 451)
    d_base_te, d_src_te, u0_cf_te, u1_cf_te = _make_dual_raw_pairs(512, seed=SEED_BASE + 452)
    shifts_np = np.arange(32, dtype=np.uint32)
    u0_tgt_tr = torch.from_numpy(((u0_cf_tr[:, None] >> shifts_np[None, :]) & 1).astype(np.int64))
    u1_tgt_tr = torch.from_numpy(((u1_cf_tr[:, None] >> shifts_np[None, :]) & 1).astype(np.int64))
    u0_tgt_te = torch.from_numpy(((u0_cf_te[:, None] >> shifts_np[None, :]) & 1).astype(np.int64))
    u1_tgt_te = torch.from_numpy(((u1_cf_te[:, None] >> shifts_np[None, :]) & 1).astype(np.int64))
    lane2_slots = lane_bit_slots(2)

    dual_results = []
    for t_loop in (4, 6, 8):
        hb_tr, rj_tr, kv_tr = _extract_state_and_suffix_ctx(model, d_base_tr, t_loop, device)
        hs_tr, _, _ = _extract_state_and_suffix_ctx(model, d_src_tr, t_loop, device)
        hb_te, rj_te, kv_te = _extract_state_and_suffix_ctx(model, d_base_te, t_loop, device)
        hs_te, _, _ = _extract_state_and_suffix_ctx(model, d_src_te, t_loop, device)
        for d_sub in (4, 8, 16):
            u0, m0 = _train_das_subspace(
                model, hb_tr, hs_tr, rj_tr, kv_tr, u0_tgt_tr,
                hb_te, hs_te, rj_te, kv_te, u0_tgt_te,
                t_loop=t_loop, d_sub=d_sub,
                token_indices=lane2_slots, target_lane=2, target_bits=list(range(32)),
                device=device, steps=70, batch_size=128, seed=SEED_BASE + 460 + t_loop * 100 + d_sub,
            )
            u1, m1 = _train_das_subspace(
                model, hb_tr, hs_tr, rj_tr, kv_tr, u1_tgt_tr,
                hb_te, hs_te, rj_te, kv_te, u1_tgt_te,
                t_loop=t_loop, d_sub=d_sub,
                token_indices=lane2_slots, target_lane=2, target_bits=list(range(32)),
                device=device, steps=70, batch_size=128, seed=SEED_BASE + 470 + t_loop * 100 + d_sub,
            )
            ov = _grassmann_overlap(u0, u1, d_dim=model.config.d_model, n_rand=200, seed=SEED_BASE + 480 + t_loop * 10 + d_sub)
            dual_results.append({"t_loop": t_loop, "d_sub": d_sub, "U0_lane0_val": m0, "U1_lane1_val": m1, "grassmann_overlap": ov})
            print(
                f"  DAS Dual-RAW t={t_loop} d={d_sub:2d}: U0_bitIIA={m0['das_bit_iia']['mean']:.3f} U1_bitIIA={m1['das_bit_iia']['mean']:.3f} mean_cos={ov['mean_cos_theta']:.3f} (rand={ov['random_ctrl_mean_cos_theta']:.3f}) max_cos={ov['max_cos_theta']:.3f}",
                flush=True,
            )
        del hb_tr, hs_tr, hb_te, hs_te, rj_tr, rj_te, kv_tr, kv_te

    payload = {
        "analysis": "part4_das_subspace",
        "seed_base": SEED_BASE + 4,
        "parameterization": "R = torch.linalg.matrix_exp(A - A.T) in O(256), model frozen",
        "n_train": 1024,
        "n_test": 512,
        "carry_c16_site_b0_16": carry_results,
        "carry_c16_site_b0_15_control": carry_bit15_check,
        "dual_raw_collision_lane2": dual_results,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _write_json(out_dir, "part4_das_subspace.json", payload)


# ---------------------------------------------------------------------------
# Analysis 5: Recurrent Jacobian Spectral Analysis
# ---------------------------------------------------------------------------


def _one_recurrent_step_explicit(
    model: LainVW4Core,
    w: torch.Tensor,
    w0_reinj: torch.Tensor,
    pre_ca_kv: tuple[torch.Tensor, torch.Tensor],
    step_idx: int,
) -> torch.Tensor:
    emb_idx = min(step_idx, model.config.num_loops - 1)  # clamp to trained rows 0..11!
    if step_idx > 0:
        w = w + w0_reinj
    w = w + model.loop_step_emb.weight[emb_idx].view(1, 1, -1)
    s0 = model.sublayers[0]
    assert s0.cross_attn is not None and s0.norm_ca is not None
    _, ca_out = _mha_explicit_per_head(s0.cross_attn, s0.norm_ca(w), precomputed_kv=pre_ca_kv)
    w = w + ca_out
    h_sa = s0.norm_sa(w)
    _, sa_out = _mha_explicit_per_head(s0.self_attn, h_sa, h_sa, h_sa)
    w = w + sa_out
    w = w + s0.ffn(s0.norm_ffn(w))
    s1 = model.sublayers[1]
    h_sa1 = s1.norm_sa(w)
    _, sa1_out = _mha_explicit_per_head(s1.self_attn, h_sa1, h_sa1, h_sa1)
    w = w + sa1_out
    w = w + s1.ffn(s1.norm_ffn(w))
    return w


def _batch_jacobian_spectrum(
    model: LainVW4Core,
    h_batch: torch.Tensor,
    w0_reinj: torch.Tensor,
    pre_ca_kv: tuple[torch.Tensor, torch.Tensor],
    step_idx: int,
    *,
    top_k_sv: int = 6,
    sub_iter: int = 6,
    arnoldi_m: int = 12,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute top-6 singular values, Arnoldi spectral radius, and Lyapunov exponent for `[B, 172, 256]`."""
    device = h_batch.device
    bsz, l_tok, d_mod = h_batch.shape
    dim = l_tok * d_mod
    g = torch.Generator(device="cpu").manual_seed(seed)

    def _step(h: torch.Tensor) -> torch.Tensor:
        return _one_recurrent_step_explicit(model, h, w0_reinj, pre_ca_kv, step_idx)

    # Single-sample JVP helper using PyTorch autograd JVP (exact forward-mode AD on explicit matmuls)
    def _jvp_batch(v: torch.Tensor) -> torch.Tensor:
        _, jv = torch.autograd.functional.jvp(_step, (h_batch,), (v,), create_graph=False)
        return jv.detach()

    # Reverse-mode VJP helper with graph cached once? Wait: re-forward on 2 layers is fast & low-VRAM
    h_req = h_batch.detach().requires_grad_(True)
    y_req = _step(h_req)

    def _vjp_batch(u: torch.Tensor) -> torch.Tensor:
        gu = torch.autograd.grad(y_req, h_req, grad_outputs=u, retain_graph=True, create_graph=False)[0]
        return gu.detach()

    # 1. Batched Arnoldi iteration (m=12) per sample -> exact complex eigenvalues & spectral radius!
    v0 = torch.randn((bsz, l_tok, d_mod), generator=g).to(device)
    v0 = v0 / v0.flatten(1).norm(dim=-1).view(bsz, 1, 1).clamp_min(1e-12)
    # Random single-step local Lyapunov log ||J v0||
    jv0 = _jvp_batch(v0)
    rand_lyap = torch.log(jv0.flatten(1).norm(dim=-1).clamp_min(1e-12)).cpu().numpy()

    Q_list: list[torch.Tensor] = [v0]
    H_mat = torch.zeros((bsz, arnoldi_m, arnoldi_m), dtype=torch.float64, device="cpu")
    for j in range(arnoldi_m):
        w_vec = jv0 if j == 0 else _jvp_batch(Q_list[j])
        # Modified Gram-Schmidt per sample (vectorized over bsz)
        for i in range(j + 1):
            qi = Q_list[i]
            hij = (qi * w_vec).flatten(1).sum(dim=-1)  # [B]
            H_mat[:, i, j] = hij.double().cpu()
            w_vec = w_vec - hij.view(bsz, 1, 1) * qi
        wn = w_vec.flatten(1).norm(dim=-1)
        if j + 1 < arnoldi_m:
            H_mat[:, j + 1, j] = wn.double().cpu()
            Q_list.append(w_vec / wn.view(bsz, 1, 1).clamp_min(1e-12))
    eigs = np.linalg.eigvals(H_mat.numpy())  # [B, m]
    rho = np.max(np.abs(eigs), axis=1)  # [B]
    max_lyap_arnoldi = np.log(np.maximum(rho, 1e-12))

    # 2. Batched subspace iteration (p = top_k_sv + 2) -> top-6 singular values!
    p = top_k_sv + 2
    V = torch.randn((p, bsz, l_tok, d_mod), generator=g).to(device)

    def _orth_batch(vecs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # vecs: [p, B, L, D] -> QR per sample via batched matrix [B, dim, p]
        mat = vecs.flatten(2).permute(1, 2, 0)  # [B, dim, p]
        q, r = torch.linalg.qr(mat, mode="reduced")  # [B, dim, p], [B, p, p]
        return q.permute(2, 0, 1).reshape(p, bsz, l_tok, d_mod), r

    V, _ = _orth_batch(V)
    r_sv = None
    for _it in range(sub_iter):
        U = torch.stack([_jvp_batch(V[j]) for j in range(p)], dim=0)
        U, r_sv = _orth_batch(U)
        V = torch.stack([_vjp_batch(U[j]) for j in range(p)], dim=0)
        V, _ = _orth_batch(V)
    assert r_sv is not None
    # One final exact J*V -> SVD of small [B, dim, p] yields top singular values accurately
    JV = torch.stack([_jvp_batch(V[j]) for j in range(p)], dim=0).flatten(2).permute(1, 2, 0)  # [B, dim, p]
    svs = torch.linalg.svdvals(JV)[:, :top_k_sv].cpu().numpy()  # [B, 6]

    # Step update relative norm
    with torch.no_grad():
        h_next = y_req.detach()
        rel_upd = (
            (h_next - h_batch).flatten(1).norm(dim=-1) / h_batch.flatten(1).norm(dim=-1).clamp_min(1e-12)
        ).cpu().numpy()

    del y_req, h_req, V, Q_list, jv0, JV
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "sv": svs,
        "rho": rho,
        "rand_lyap": rand_lyap,
        "arnoldi_lyap": max_lyap_arnoldi,
        "rel_upd": rel_upd,
    }


def run_analysis_5_jacobian_spectrum(model: LainVW4Core, device: torch.device, out_dir: Path) -> None:
    t0 = time.perf_counter()
    print("[Analysis 5] Recurrent Jacobian Spectral Analysis ...", flush=True)
    _set_seeds(SEED_BASE + 5)

    n_per_dom = 48
    dom_batches: dict[str, dict[str, np.ndarray]] = {
        "indep_alu": make_indep_alu_windows(n_per_dom, seed=SEED_BASE + 501),
        "raw_2hop": make_raw_chain_windows(n_per_dom, 2, seed=SEED_BASE + 502),
        "carry_add_L24": make_carry_add_windows(n_per_dom, 24, 24, seed=SEED_BASE + 503, fixed_start_zero=True),
    }
    elf_qs = collect_elf_windows(DEFAULT_ELFS[0], sample_n=24, seed=SEED_BASE + 504)
    elf_bm = collect_elf_windows(DEFAULT_ELFS[1], sample_n=24, seed=SEED_BASE + 505)
    dom_batches["real_elf"] = concat_batches([elf_qs, elf_bm])

    # Exact validation of JVP: (1) adjoint inner-product check <Jv, u> == <v, J^T u>,
    # and (2) properly scaled central finite difference (eps_abs = 5e-3 * ||w|| since ||w|| ~ 2e3 in FP32).
    bt_val = numpy_w4_batch_to_torch(slice_batch(dom_batches["indep_alu"], slice(0, 4)), device)
    with torch.no_grad():
        w_v, rj_v, kv_v = _prepare_w0(model, bt_val["pc_base"], bt_val["insts"], bt_val["rs1_vals"], bt_val["rs2_vals"])
        for si in range(3):
            w_v = _one_recurrent_step_explicit(model, w_v, rj_v, kv_v, si)
    v_dir = torch.randn_like(w_v)
    v_dir = v_dir / v_dir.flatten(1).norm(dim=-1).view(-1, 1, 1)
    u_dir = torch.randn_like(w_v)
    u_dir = u_dir / u_dir.flatten(1).norm(dim=-1).view(-1, 1, 1)
    _, jv_ad = torch.autograd.functional.jvp(
        lambda h: _one_recurrent_step_explicit(model, h, rj_v, kv_v, 3), (w_v,), (v_dir,)
    )
    w_req = w_v.detach().requires_grad_(True)
    y_req = _one_recurrent_step_explicit(model, w_req, rj_v, kv_v, 3)
    jtu = torch.autograd.grad(y_req, w_req, grad_outputs=u_dir)[0]
    lhs = float((jv_ad * u_dir).sum().item())
    rhs = float((v_dir * jtu).sum().item())
    adj_rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)
    w_norm_mean = float(w_v.flatten(1).norm(dim=-1).mean().item())
    eps_rel = 5e-3
    eps = eps_rel * w_norm_mean
    with torch.no_grad():
        fp = _one_recurrent_step_explicit(model, w_v + eps * v_dir, rj_v, kv_v, 3)
        fm = _one_recurrent_step_explicit(model, w_v - eps * v_dir, rj_v, kv_v, 3)
        jv_fd = (fp - fm) / (2.0 * eps)
    jvp_fd_max_err = float((jv_ad - jv_fd).abs().max().item())
    jvp_fd_rel_err = float(((jv_ad - jv_fd).norm() / jv_ad.norm().clamp_min(1e-12)).item())
    print(
        f"  JVP checks: adjoint_rel={adj_rel_err:.2e}, scaled-FD(eps_rel={eps_rel:.0e}, eps={eps:.2f}) rel={jvp_fd_rel_err:.2e}, max_abs={jvp_fd_max_err:.2e}",
        flush=True,
    )

    target_steps = [1, 3, 6, 9, 12, 16, 24]
    max_t = max(target_steps)
    results_by_dom: dict[str, Any] = {}

    for dname, batch_np in dom_batches.items():
        bt = numpy_w4_batch_to_torch(batch_np, device)
        with torch.no_grad():
            w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
            states_by_t: dict[int, torch.Tensor] = {}
            acc_by_t: dict[int, float] = {}
            for step_idx in range(max_t):
                w = _one_recurrent_step_explicit(model, w, w0_reinj, pre_ca_kv, step_idx)
                t_cur = step_idx + 1
                if t_cur in target_steps:
                    states_by_t[t_cur] = w.detach().clone()
                    ro = model._readout(w)
                    preds = model.decode_predictions(
                        type("O", (), {
                            "alu_out_logits": ro[0], "mem_wdata_logits": ro[1],
                            "commit_logits": ro[2], "rd_we_logits": ro[3],
                            "mem_op_logits": ro[4], "next_pc_logits": ro[5], "halt_logit": ro[6],
                        })()
                    )
                    em = compute_w4_exact_match(preds, bt)["all_ok"]
                    acc_by_t[t_cur] = float(em.float().mean().item())

        step_entries = []
        for t_cur in target_steps:
            # Evaluate in chunks of 16 to keep VRAM well under 1 GiB
            sv_all, rho_all, rl_all, al_all, ru_all = [], [], [], [], []
            for s in range(0, n_per_dom, 16):
                e = min(s + 16, n_per_dom)
                ht = states_by_t[t_cur][s:e]
                rj = w0_reinj[s:e]
                kv = (pre_ca_kv[0][s:e], pre_ca_kv[1][s:e])
                out_j = _batch_jacobian_spectrum(
                    model, ht, rj, kv, t_cur, top_k_sv=6, sub_iter=5, arnoldi_m=12,
                    seed=SEED_BASE + 550 + t_cur * 10 + s,
                )
                sv_all.append(out_j["sv"])
                rho_all.append(out_j["rho"])
                rl_all.append(out_j["rand_lyap"])
                al_all.append(out_j["arnoldi_lyap"])
                ru_all.append(out_j["rel_upd"])
            sv_c = np.concatenate(sv_all, 0)
            rho_c = np.concatenate(rho_all, 0)
            rl_c = np.concatenate(rl_all, 0)
            al_c = np.concatenate(al_all, 0)
            ru_c = np.concatenate(ru_all, 0)
            step_entries.append(
                {
                    "t": t_cur,
                    "loop_emb_idx_used": min(t_cur, model.config.num_loops - 1),
                    "exact_match_acc_at_t": acc_by_t[t_cur],
                    "sigma_1_to_6_mean": [float(sv_c[:, j].mean()) for j in range(6)],
                    "sigma_1_ci": bootstrap_ci(sv_c[:, 0], n_boot=1000, seed=SEED_BASE + t_cur),
                    "spectral_radius_rho": bootstrap_ci(rho_c, n_boot=1000, seed=SEED_BASE + 100 + t_cur),
                    "frac_rho_gt_1": summarize_binary((rho_c > 1.0).astype(np.uint8)),
                    "lyapunov_arnoldi_max": bootstrap_ci(al_c, n_boot=1000, seed=SEED_BASE + 200 + t_cur),
                    "lyapunov_random_dir": bootstrap_ci(rl_c, n_boot=1000, seed=SEED_BASE + 300 + t_cur),
                    "rel_step_update_norm": bootstrap_ci(ru_c, n_boot=1000, seed=SEED_BASE + 400 + t_cur),
                }
            )
            print(
                f"  Jac {dname:14s} t={t_cur:2d}: rho={rho_c.mean():.3f} sigma1={sv_c[:,0].mean():.3f} rel_upd={ru_c.mean():.3f} acc={acc_by_t[t_cur]:.3f}",
                flush=True,
            )
        results_by_dom[dname] = {"n": n_per_dom, "steps": step_entries}

    payload = {
        "analysis": "part4_jacobian_spectrum",
        "seed_base": SEED_BASE + 5,
        "loop_emb_extrapolation_note": "Rows 12..15 of loop_step_emb are untouched random init (norm ~1.6), so steps t >= 12 clamp emb_idx to 11 (trained final loop embedding).",
        "jvp_vs_finite_diff_validation": {
            "eps_rel": eps_rel,
            "eps_abs": eps,
            "mean_state_norm_t3": w_norm_mean,
            "adjoint_inner_product_rel_err": adj_rel_err,
            "max_abs_err": jvp_fd_max_err,
            "rel_err": jvp_fd_rel_err,
            "passed_adjoint_1e5": adj_rel_err < 1e-5,
            "passed_fd_5e4": jvp_fd_rel_err < 5e-4,
        },
        "step_definition": "J_t = dF_t(h_t)/dh_t mapping h_t -> h_{t+1} (full loop S0+S1)",
        "domains": results_by_dom,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _write_json(out_dir, "part4_jacobian_spectrum.json", payload)


# ---------------------------------------------------------------------------
# Analysis 6: Cross-Loop Transcoder (CLT) vs Single-Step TC
# ---------------------------------------------------------------------------


class CrossLoopTranscoder(nn.Module):
    def __init__(self, d_in: int = 256, d_clt: int = 1024, top_k: int = 16, max_horizon: int = 3) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_clt = d_clt
        self.top_k = top_k
        self.max_horizon = max_horizon
        self.b_in = nn.Parameter(torch.zeros(d_in))
        self.enc = nn.Linear(d_in, d_clt, bias=True)
        self.decs = nn.ParameterList([
            nn.Parameter(torch.randn(d_clt, d_in) * (1.0 / math.sqrt(d_clt)))
            for _ in range(max_horizon + 1)
        ])
        self.b_out = nn.Parameter(torch.zeros(d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.enc(x - self.b_in))
        if self.top_k >= self.d_clt:
            return pre
        vals, idx = torch.topk(pre, k=self.top_k, dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def forward_sequence(self, x_seq: torch.Tensor, *, max_d: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """`x_seq: [B, T, L, D]` -> `(y_hat [B, T, L, D], z_seq [B, T, L, d_clt])`."""
        bsz, t_len, l_tok, d_in = x_seq.shape
        z_seq = self.encode(x_seq)  # [B, T, L, d_clt]
        lim = self.max_horizon if max_d is None else min(max_d, self.max_horizon)
        y_hat = self.b_out.view(1, 1, 1, d_in).expand(bsz, t_len, l_tok, d_in).clone()
        for d_off in range(lim + 1):
            w_d = self.decs[d_off]
            if d_off == 0:
                y_hat = y_hat + torch.matmul(z_seq, w_d)
            elif d_off < t_len:
                y_hat[:, d_off:, :, :] = y_hat[:, d_off:, :, :] + torch.matmul(z_seq[:, :-d_off, :, :], w_d)
        return y_hat, z_seq


@torch.no_grad()
def _collect_ffn_io(
    model: LainVW4Core, batch_np: dict[str, np.ndarray], device: torch.device, batch_size: int = 32
) -> dict[str, torch.Tensor]:
    """Return FP16 CPU tensors `s0_x, s0_y, s1_x, s1_y` of shape `[N, 12, 172, 256]`."""
    n = batch_np["pc_base"].shape[0]
    loops = model.config.num_loops
    s0x, s0y, s1x, s1y = [], [], [], []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])
        x0_l, y0_l, x1_l, y1_l = [], [], [], []
        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            s0 = model.sublayers[0]
            assert s0.cross_attn is not None and s0.norm_ca is not None
            ca_out, _ = s0.cross_attn(s0.norm_ca(w), None, None, precomputed_kv=pre_ca_kv, need_weights=False)
            w = w + ca_out
            h_sa = s0.norm_sa(w)
            sa_out, _ = s0.self_attn(h_sa, h_sa, h_sa, need_weights=False)
            w = w + sa_out
            fx0 = s0.norm_ffn(w)
            fy0 = s0.ffn(fx0)
            x0_l.append(fx0.half().cpu())
            y0_l.append(fy0.half().cpu())
            w = w + fy0

            s1 = model.sublayers[1]
            h_sa1 = s1.norm_sa(w)
            sa1_out, _ = s1.self_attn(h_sa1, h_sa1, h_sa1, need_weights=False)
            w = w + sa1_out
            fx1 = s1.norm_ffn(w)
            fy1 = s1.ffn(fx1)
            x1_l.append(fx1.half().cpu())
            y1_l.append(fy1.half().cpu())
            w = w + fy1

        s0x.append(torch.stack(x0_l, dim=1))
        s0y.append(torch.stack(y0_l, dim=1))
        s1x.append(torch.stack(x1_l, dim=1))
        s1y.append(torch.stack(y1_l, dim=1))
    return {
        "s0_x": torch.cat(s0x, 0),
        "s0_y": torch.cat(s0y, 0),
        "s1_x": torch.cat(s1x, 0),
        "s1_y": torch.cat(s1y, 0),
    }


def _train_transcoder(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    *,
    max_horizon: int,
    d_clt: int = 1024,
    top_k: int = 16,
    steps: int = 350,
    batch_win: int = 16,
    seed: int = 0,
) -> tuple[CrossLoopTranscoder, dict[str, Any]]:
    _set_seeds(seed)
    tc = CrossLoopTranscoder(d_in=256, d_clt=d_clt, top_k=top_k, max_horizon=max_horizon).to(device)
    with torch.no_grad():
        tc.b_in.copy_(x_tr[:64].float().mean(dim=(0, 1, 2)).to(device))
        tc.b_out.copy_(y_tr[:64].float().mean(dim=(0, 1, 2)).to(device))
    opt = torch.optim.AdamW(tc.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_tr = x_tr.shape[0]
    x_tr_g = x_tr.to(device)
    y_tr_g = y_tr.to(device)
    for _step in range(steps):
        idx = torch.randint(0, n_tr, (batch_win,), generator=g).to(device)
        xb = x_tr_g[idx].float()
        yb = y_tr_g[idx].float()
        opt.zero_grad(set_to_none=True)
        yh, _ = tc.forward_sequence(xb)
        loss = F.mse_loss(yh, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tc.parameters(), 1.0)
        opt.step()
        sched.step()
    del x_tr_g, y_tr_g
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Evaluate R^2 on held-out test set
    tc.eval()
    with torch.no_grad():
        y_flat_all = y_te.float()
        y_mean = y_flat_all.mean(dim=(0, 1, 2), keepdim=True)
        ss_tot = float(((y_flat_all - y_mean) ** 2).sum().item())
        cum_ss_res = {h: 0.0 for h in range(max_horizon + 1)}
        solo_ss_res = {h: 0.0 for h in range(max_horizon + 1)}
        active_counts = torch.zeros(d_clt, dtype=torch.float64, device=device)
        l0_sum = 0.0
        n_tok = 0
        for s in range(0, x_te.shape[0], 16):
            e = min(s + 16, x_te.shape[0])
            xb = x_te[s:e].to(device).float()
            yb = y_te[s:e].to(device).float()
            zb = tc.encode(xb)
            active_counts += (zb > 0).double().sum(dim=(0, 1, 2))
            l0_sum += float((zb > 0).float().sum(dim=-1).sum().item())
            n_tok += xb.shape[0] * xb.shape[1] * xb.shape[2]
            b_base = tc.b_out.view(1, 1, 1, -1)
            for h in range(max_horizon + 1):
                yh_c, _ = tc.forward_sequence(xb, max_d=h)
                cum_ss_res[h] += float(((yb - yh_c) ** 2).sum().item())
                if h == 0:
                    ys = b_base + torch.matmul(zb, tc.decs[0])
                    solo_ss_res[h] += float(((yb - ys) ** 2).sum().item())
                else:
                    ys = b_base + torch.matmul(zb[:, :-h], tc.decs[h])
                    solo_ss_res[h] += float(((yb[:, h:] - ys) ** 2).sum().item())
        # Separate ss_tot for solo horizon h > 0 (since only loops h..11 have source t-h >= 0)
        r2_cum = {f"d_le_{h}": float(1.0 - cum_ss_res[h] / max(ss_tot, 1e-12)) for h in range(max_horizon + 1)}
        r2_solo = {}
        for h in range(max_horizon + 1):
            yt_h = y_flat_all[:, h:] if h > 0 else y_flat_all
            ym_h = yt_h.mean(dim=(0, 1, 2), keepdim=True)
            st_h = float(((yt_h - ym_h) ** 2).sum().item())
            r2_solo[f"d_eq_{h}"] = float(1.0 - solo_ss_res[h] / max(st_h, 1e-12))

        ac_np = active_counts.cpu().numpy()
        active_mask = ac_np > 0
        metrics = {
            "d_in": 256,
            "d_clt": d_clt,
            "top_k": top_k,
            "max_horizon": max_horizon,
            "steps": steps,
            "n_active_features": int(active_mask.sum()),
            "n_dead_features": int((~active_mask).sum()),
            "mean_l0": float(l0_sum / max(n_tok, 1)),
            "test_r2_cumulative": r2_cum,
            "test_r2_single_horizon": r2_solo,
            "test_r2_full": r2_cum[f"d_le_{max_horizon}"],
        }
    return tc, metrics


@torch.no_grad()
def _analyze_clt_persistence_and_concepts(
    tc: CrossLoopTranscoder,
    x_te: torch.Tensor,
    test_np: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    """Persistence ratio ||W_dec^(d>0)||_F / ||W_dec^(0)||_F and concept alignment."""
    w0_n = tc.decs[0].float().norm(dim=-1).cpu().numpy()  # [1024]
    w_later = torch.stack([tc.decs[h].float() for h in range(1, tc.max_horizon + 1)], dim=0)  # [3, 1024, 256]
    later_n = torch.sqrt((w_later ** 2).sum(dim=(0, 2))).cpu().numpy()
    p_ratio = later_n / (w0_n + 1e-8)

    # Extract activations on bit tokens only: [N, 12, 128, d_clt] (in CPU float16/float32 chunked)
    n = x_te.shape[0]
    t_len = x_te.shape[1]
    d_clt = tc.d_clt

    # Build concept binary labels [N, 128] on bit tokens (repeated across loops!)
    insts = test_np["insts"]  # [N, 4]
    opcodes = insts & 0x7F
    f3 = (insts >> 12) & 0x7
    f7 = (insts >> 25) & 0x7F
    fwd1 = test_np["fwd_rs1"]
    fwd2 = test_np["fwd_rs2"]
    alu_out = test_np["alu_out"]
    r1v = test_np["rs1_vals"]
    r2v = test_np["rs2_vals"]

    # Broadcast lane concepts across 32 bits
    def _tile_lane(arr_n4: np.ndarray) -> np.ndarray:
        return np.repeat(arr_n4.astype(np.bool_), 32, axis=1)  # [N, 128]

    is_r_alu = _tile_lane(opcodes == 0x33)
    is_i_alu = _tile_lane(opcodes == 0x13)
    is_load = _tile_lane(opcodes == 0x03)
    is_store = _tile_lane(opcodes == 0x23)
    is_branch = _tile_lane(opcodes == 0x63)
    is_add_r = (opcodes == 0x33) & (f3 == 0) & (f7 == 0x00)
    is_sub_r = (opcodes == 0x33) & (f3 == 0) & (f7 == 0x20)
    is_addi = (opcodes == 0x13) & (f3 == 0)
    is_add_sub = _tile_lane(is_add_r | is_sub_r | is_addi)
    is_raw = _tile_lane((fwd1 != 0) | (fwd2 != 0))
    is_fwd1 = _tile_lane(fwd1 != 0)
    is_fwd2 = _tile_lane(fwd2 != 0)

    # Exact second operand for RV32I ADD / SUB (~rs2) / ADDI (sign-extended imm12)
    imm_i = (insts >> 20).astype(np.int32)
    imm_i = np.where((imm_i & 0x800) != 0, imm_i - 0x1000, imm_i).astype(np.uint32)
    op2_eff = np.where(is_addi, imm_i, np.where(is_sub_r, (~r2v) & MASK32, r2v))

    shifts = np.arange(32, dtype=np.uint32)
    r1_b = ((r1v[:, :, None] >> shifts[None, None, :]) & 1).reshape(n, 128).astype(np.bool_)
    r2_b = ((r2v[:, :, None] >> shifts[None, None, :]) & 1).reshape(n, 128).astype(np.bool_)
    op2_b = ((op2_eff[:, :, None] >> shifts[None, None, :]) & 1).reshape(n, 128).astype(np.bool_)
    out_b = ((alu_out[:, :, None] >> shifts[None, None, :]) & 1).reshape(n, 128).astype(np.bool_)
    carry_g = (r1_b & op2_b) & is_add_sub
    carry_p = (r1_b ^ op2_b) & is_add_sub

    concepts: dict[str, tuple[str, np.ndarray]] = {
        "op_r_alu": ("opcode", is_r_alu),
        "op_i_alu": ("opcode", is_i_alu),
        "op_load": ("opcode", is_load),
        "op_store": ("opcode", is_store),
        "op_branch": ("opcode", is_branch),
        "op_add_sub": ("opcode", is_add_sub),
        "carry_G": ("carry_gp", carry_g),
        "carry_P": ("carry_gp", carry_p),
        "bit_rs1": ("bit_val", r1_b),
        "bit_rs2": ("bit_val", r2_b),
        "bit_alu_out": ("bit_val", out_b),
        "raw_any": ("raw_tag", is_raw),
        "raw_rs1": ("raw_tag", is_fwd1),
        "raw_rs2": ("raw_tag", is_fwd2),
    }

    # Accumulate sufficient stats for exact Pearson r between z_j and concept_k + temporal autocorr!
    n_c = len(concepts)
    c_names = list(concepts.keys())
    c_mats = np.stack([concepts[cn][1].astype(np.float32) for cn in c_names], axis=0)  # [C, N, 128]
    c_t = torch.from_numpy(c_mats).to(device)  # [C, N, 128]
    c_sum = c_t.sum(dim=(1, 2)) * float(t_len)  # [C]
    tot_n = float(n * t_len * 128)
    c_mean = c_sum / tot_n
    c_var = c_mean * (1.0 - c_mean)  # binary variance

    z_sum = torch.zeros(d_clt, dtype=torch.float64, device=device)
    z_sq = torch.zeros(d_clt, dtype=torch.float64, device=device)
    z_t_sum = torch.zeros(d_clt, dtype=torch.float64, device=device)
    zc_sum = torch.zeros((n_c, d_clt), dtype=torch.float64, device=device)
    # Temporal autocorrelation across t -> t+1
    zz_next = torch.zeros(d_clt, dtype=torch.float64, device=device)
    z_a_sum = torch.zeros(d_clt, dtype=torch.float64, device=device)
    z_a_sq = torch.zeros(d_clt, dtype=torch.float64, device=device)
    z_b_sum = torch.zeros(d_clt, dtype=torch.float64, device=device)
    z_b_sq = torch.zeros(d_clt, dtype=torch.float64, device=device)
    t_weights = torch.arange(t_len, device=device, dtype=torch.float32).view(1, t_len, 1)

    for s in range(0, n, 16):
        e = min(s + 16, n)
        xb = x_te[s:e, :, :128, :].to(device).float()  # [b, 12, 128, 256]
        zb = tc.encode(xb)  # [b, 12, 128, d_clt]
        z_sum += zb.double().sum(dim=(0, 1, 2))
        z_sq += (zb.double() ** 2).sum(dim=(0, 1, 2))
        z_t_sum += (zb * t_weights.unsqueeze(-1)).double().sum(dim=(0, 1, 2))
        # Aggregate over loop t before dot with binary concept [C, b, 128]
        z_t_agg = zb.sum(dim=1).reshape(-1, d_clt).double()  # [b*128, d_clt]
        c_sub = c_t[:, s:e, :].reshape(n_c, -1).double()  # [C, b*128]
        zc_sum += torch.matmul(c_sub, z_t_agg)

        za = zb[:, :-1].reshape(-1, d_clt).double()
        zb_n = zb[:, 1:].reshape(-1, d_clt).double()
        zz_next += (za * zb_n).sum(dim=0)
        z_a_sum += za.sum(dim=0)
        z_a_sq += (za ** 2).sum(dim=0)
        z_b_sum += zb_n.sum(dim=0)
        z_b_sq += (zb_n ** 2).sum(dim=0)

    z_mean = z_sum / tot_n
    z_var = (z_sq / tot_n - z_mean ** 2).clamp_min(0.0)
    active = z_sum.cpu().numpy() > 0
    z_std = torch.sqrt(z_var).clamp_min(1e-12)
    c_std = torch.sqrt(c_var.double()).clamp_min(1e-12)
    cov = zc_sum / tot_n - c_mean.double().unsqueeze(1) * z_mean.unsqueeze(0)
    corr_mat = (cov / (c_std.unsqueeze(1) * z_std.unsqueeze(0))).cpu().numpy()  # [C, d_clt]

    n_ab = float(n * (t_len - 1) * 128)
    ma, mb = z_a_sum / n_ab, z_b_sum / n_ab
    va = (z_a_sq / n_ab - ma ** 2).clamp_min(1e-12)
    vb = (z_b_sq / n_ab - mb ** 2).clamp_min(1e-12)
    autocorr = ((zz_next / n_ab - ma * mb) / torch.sqrt(va * vb)).cpu().numpy()
    mean_loop = (z_t_sum / z_sum.clamp_min(1e-12)).cpu().numpy()

    p_act = p_ratio[active]
    ac_act = autocorr[active]
    # Split active features into combinational (bottom quartile p_j) vs persistent (top quartile p_j)
    q25, q50, q75 = np.quantile(p_act, [0.25, 0.50, 0.75])
    comb_mask = active & (p_ratio <= q25)
    pers_mask = active & (p_ratio >= q75)

    # Concept family mapping: assign each active feature its max |corr| concept & family
    abs_corr = np.abs(corr_mat)
    best_c_idx = np.argmax(abs_corr, axis=0)
    family_stats: dict[str, Any] = {}
    families = sorted({concepts[cn][0] for cn in c_names})
    for fam in families:
        f_idx = [i for i, cn in enumerate(c_names) if concepts[cn][0] == fam]
        assigned = active & np.isin(best_c_idx, f_idx)
        max_r_fam = abs_corr[f_idx, :].max(axis=0)
        family_stats[fam] = {
            "n_assigned_active_features": int(assigned.sum()),
            "frac_of_active": float(assigned.sum() / max(int(active.sum()), 1)),
            "assigned_persistence_ratio_ci": bootstrap_ci(p_ratio[assigned], n_boot=1000, seed=SEED_BASE + 601)
            if assigned.sum() > 0
            else None,
            "assigned_temporal_autocorr_mean": float(autocorr[assigned].mean()) if assigned.sum() > 0 else None,
            "corr_with_persistence_ratio": float(pearson_r(max_r_fam[active], p_act)),
            "comb_quartile_mean_max_abs_r": float(max_r_fam[comb_mask].mean()) if comb_mask.sum() > 0 else None,
            "pers_quartile_mean_max_abs_r": float(max_r_fam[pers_mask].mean()) if pers_mask.sum() > 0 else None,
        }

    return {
        "persistence_ratio_quantiles_active": {
            "p10": float(np.quantile(p_act, 0.10)),
            "p25": float(q25),
            "p50": float(q50),
            "p75": float(q75),
            "p90": float(np.quantile(p_act, 0.90)),
            "p99": float(np.quantile(p_act, 0.99)),
            "mean": float(p_act.mean()),
        },
        "decoder_norms_mean_active": {
            f"d_{h}": float(tc.decs[h].float().norm(dim=-1).cpu().numpy()[active].mean())
            for h in range(tc.max_horizon + 1)
        },
        "temporal_autocorr_vs_persistence_r": float(pearson_r(ac_act, p_act)),
        "temporal_autocorr_comb_q25_mean": float(autocorr[comb_mask].mean()) if comb_mask.sum() > 0 else None,
        "temporal_autocorr_pers_q75_mean": float(autocorr[pers_mask].mean()) if pers_mask.sum() > 0 else None,
        "mean_firing_loop_comb_q25": float(mean_loop[comb_mask].mean()) if comb_mask.sum() > 0 else None,
        "mean_firing_loop_pers_q75": float(mean_loop[pers_mask].mean()) if pers_mask.sum() > 0 else None,
        "concept_family_mapping": family_stats,
        "per_concept_mean_abs_r": {
            c_names[i]: {
                "family": concepts[c_names[i]][0],
                "comb_q25_mean_abs_r": float(abs_corr[i, comb_mask].mean()) if comb_mask.sum() > 0 else None,
                "pers_q75_mean_abs_r": float(abs_corr[i, pers_mask].mean()) if pers_mask.sum() > 0 else None,
            }
            for i in range(n_c)
        },
    }


@torch.no_grad()
def _causal_substitute_clt(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    s0_tc: CrossLoopTranscoder | None,
    s1_tc: CrossLoopTranscoder | None,
    mean_s0: torch.Tensor | None,
    mean_s1: torch.Tensor | None,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> dict[str, Any]:
    n = batch_np["pc_base"].shape[0]
    loops = model.config.num_loops
    shifts = model._bit_shifts
    win_ok = np.zeros(n, dtype=np.uint8)
    alu_ok = np.zeros(n, dtype=np.uint8)
    bit_acc = np.zeros(n, dtype=np.float32)
    mean_margin = np.zeros(n, dtype=np.float32)
    min_margin = np.zeros(n, dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        w, w0_reinj, pre_ca_kv = _prepare_w0(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])
        z0_hist: list[torch.Tensor] = []
        z1_hist: list[torch.Tensor] = []

        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            s0 = model.sublayers[0]
            assert s0.cross_attn is not None and s0.norm_ca is not None
            ca_out, _ = s0.cross_attn(s0.norm_ca(w), None, None, precomputed_kv=pre_ca_kv, need_weights=False)
            w = w + ca_out
            h_sa = s0.norm_sa(w)
            sa_out, _ = s0.self_attn(h_sa, h_sa, h_sa, need_weights=False)
            w = w + sa_out
            fx0 = s0.norm_ffn(w)
            if mean_s0 is not None:
                fy0 = mean_s0.view(1, 1, -1).expand_as(fx0)
            elif s0_tc is not None:
                z0 = s0_tc.encode(fx0)
                z0_hist.append(z0)
                fy0 = s0_tc.b_out.view(1, 1, -1).expand_as(fx0).clone()
                for d_off in range(min(s0_tc.max_horizon, t) + 1):
                    fy0 = fy0 + torch.matmul(z0_hist[t - d_off], s0_tc.decs[d_off])
            else:
                fy0 = s0.ffn(fx0)
            w = w + fy0

            s1 = model.sublayers[1]
            h_sa1 = s1.norm_sa(w)
            sa1_out, _ = s1.self_attn(h_sa1, h_sa1, h_sa1, need_weights=False)
            w = w + sa1_out
            fx1 = s1.norm_ffn(w)
            if mean_s1 is not None:
                fy1 = mean_s1.view(1, 1, -1).expand_as(fx1)
            elif s1_tc is not None:
                z1 = s1_tc.encode(fx1)
                z1_hist.append(z1)
                fy1 = s1_tc.b_out.view(1, 1, -1).expand_as(fx1).clone()
                for d_off in range(min(s1_tc.max_horizon, t) + 1):
                    fy1 = fy1 + torch.matmul(z1_hist[t - d_off], s1_tc.decs[d_off])
            else:
                fy1 = s1.ffn(fx1)
            w = w + fy1

        ro = model._readout(w)
        out = type("O", (), {
            "alu_out_logits": ro[0], "mem_wdata_logits": ro[1],
            "commit_logits": ro[2], "rd_we_logits": ro[3],
            "mem_op_logits": ro[4], "next_pc_logits": ro[5], "halt_logit": ro[6],
        })()
        preds = model.decode_predictions(out)
        em = compute_w4_exact_match(preds, bt)
        win_ok[s:e] = em["all_ok"].cpu().numpy().astype(np.uint8)
        alu_ok[s:e] = em["alu_ok"].cpu().numpy().astype(np.uint8)

        t_b = ((bt["alu_out"].unsqueeze(-1) >> shifts) & 1).long()
        p_b = (ro[0] > 0).long()
        vm = bt["alu_out_valid"].unsqueeze(-1).expand(-1, -1, 32).float()
        bit_acc[s:e] = (((p_b == t_b).float() * vm).sum(dim=(1, 2)) / vm.sum(dim=(1, 2)).clamp_min(1.0)).cpu().numpy()
        sm = ro[0].float() * (t_b.float() * 2.0 - 1.0)
        mean_margin[s:e] = ((sm * vm).sum(dim=(1, 2)) / vm.sum(dim=(1, 2)).clamp_min(1.0)).cpu().numpy()
        min_margin[s:e] = torch.where(vm.bool(), sm, torch.tensor(1e6, device=device)).amin(dim=(1, 2)).cpu().numpy()

    return {
        "n": n,
        "window_exact_match": summarize_binary(win_ok),
        "alu_exact_match": summarize_binary(alu_ok),
        "bit_acc_mean": float(bit_acc.mean()),
        "mean_signed_margin": bootstrap_ci(mean_margin, n_boot=1000, seed=SEED_BASE + 610),
        "min_signed_margin": bootstrap_ci(min_margin, n_boot=1000, seed=SEED_BASE + 611),
    }


def run_analysis_6_cross_loop_tc(model: LainVW4Core, device: torch.device, out_dir: Path) -> None:
    t0 = time.perf_counter()
    print("[Analysis 6] Cross-Loop Transcoder (CLT) vs Single-Step TC ...", flush=True)
    _set_seeds(SEED_BASE + 6)

    train_np = generate_w4_batch(256, seed=SEED_BASE + 601, balanced_scenarios=True)
    test_np = generate_w4_batch(128, seed=SEED_BASE + 602, balanced_scenarios=True)
    eval_bal = generate_w4_batch(256, seed=SEED_BASE + 603, balanced_scenarios=True)
    eval_indep = make_indep_alu_windows(128, seed=SEED_BASE + 604)
    eval_raw2 = make_raw_chain_windows(128, 2, seed=SEED_BASE + 605)
    eval_carry = make_carry_add_windows(128, 16, 16, seed=SEED_BASE + 606, fixed_start_zero=True)

    tr_io = _collect_ffn_io(model, train_np, device)
    te_io = _collect_ffn_io(model, test_np, device)

    s0_clt, m_s0_clt = _train_transcoder(tr_io["s0_x"], tr_io["s0_y"], te_io["s0_x"], te_io["s0_y"], device, max_horizon=3, seed=SEED_BASE + 610)
    s0_sst, m_s0_sst = _train_transcoder(tr_io["s0_x"], tr_io["s0_y"], te_io["s0_x"], te_io["s0_y"], device, max_horizon=0, seed=SEED_BASE + 611)
    s1_clt, m_s1_clt = _train_transcoder(tr_io["s1_x"], tr_io["s1_y"], te_io["s1_x"], te_io["s1_y"], device, max_horizon=3, seed=SEED_BASE + 612)
    s1_sst, m_s1_sst = _train_transcoder(tr_io["s1_x"], tr_io["s1_y"], te_io["s1_x"], te_io["s1_y"], device, max_horizon=0, seed=SEED_BASE + 613)

    print(f"  S0 CLT R2={m_s0_clt['test_r2_full']:.4f} vs SST R2={m_s0_sst['test_r2_full']:.4f}", flush=True)
    print(f"  S1 CLT R2={m_s1_clt['test_r2_full']:.4f} vs SST R2={m_s1_sst['test_r2_full']:.4f}", flush=True)

    p_s0 = _analyze_clt_persistence_and_concepts(s0_clt, te_io["s0_x"], test_np, device)
    p_s1 = _analyze_clt_persistence_and_concepts(s1_clt, te_io["s1_x"], test_np, device)

    mean_s0 = tr_io["s0_y"].float().mean(dim=(0, 1, 2)).to(device)
    mean_s1 = tr_io["s1_y"].float().mean(dim=(0, 1, 2)).to(device)

    eval_sets = {
        "balanced_256": eval_bal,
        "indep_alu_128": eval_indep,
        "raw_2hop_128": eval_raw2,
        "carry_add_L16_128": eval_carry,
    }
    conditions = [
        ("clean", None, None, None, None),
        ("replace_s0_clt", s0_clt, None, None, None),
        ("replace_s1_clt", None, s1_clt, None, None),
        ("replace_both_clt", s0_clt, s1_clt, None, None),
        ("replace_both_sst", s0_sst, s1_sst, None, None),
        ("mean_ablate_both_ffn", None, None, mean_s0, mean_s1),
    ]
    causal_sub: dict[str, Any] = {}
    for ename, bnp in eval_sets.items():
        ec = {}
        clean_margin = None
        for cname, t0c, t1c, ms0, ms1 in conditions:
            res = _causal_substitute_clt(model, bnp, t0c, t1c, ms0, ms1, device)
            if cname == "clean":
                clean_margin = res["mean_signed_margin"]["mean"]
            res["margin_retention_ratio"] = (
                float(res["mean_signed_margin"]["mean"] / clean_margin)
                if (clean_margin is not None and abs(clean_margin) > 1e-6)
                else None
            )
            ec[cname] = res
        causal_sub[ename] = ec
        print(
            f"  Sub {ename}: clean_EM={ec['clean']['window_exact_match']['rate']:.3f} both_CLT_EM={ec['replace_both_clt']['window_exact_match']['rate']:.3f} (bit={ec['replace_both_clt']['bit_acc_mean']:.3f}) both_SST_EM={ec['replace_both_sst']['window_exact_match']['rate']:.3f}",
            flush=True,
        )

    payload = {
        "analysis": "part4_cross_loop_tc",
        "seed_base": SEED_BASE + 6,
        "n_train_windows": 256,
        "n_test_windows": 128,
        "tokens_per_window_all_loops": 12 * 172,
        "s0_ffn": {"clt_metrics": m_s0_clt, "sst_metrics": m_s0_sst, "persistence_and_concepts": p_s0},
        "s1_ffn": {"clt_metrics": m_s1_clt, "sst_metrics": m_s1_sst, "persistence_and_concepts": p_s1},
        "causal_substitution": causal_sub,
        "elapsed_sec": time.perf_counter() - t0,
    }
    _write_json(out_dir, "part4_cross_loop_tc.json", payload)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 Part 4 Advanced Mechanistic Interpretability")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--out-dir", type=str, default="research/mech_interp/data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--analyses", type=str, default="1,2,3,4,5,6")
    args = parser.parse_args()

    t_start = time.perf_counter()
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_dir)
    selected = {int(x.strip()) for x in args.analyses.split(",") if x.strip()}
    print(f"=== Part 4 Advanced Interp | device={dev} | analyses={sorted(selected)} ===", flush=True)

    model, meta = load_frozen_w4(args.ckpt, dev)
    print(f"Loaded frozen model: {meta}", flush=True)

    # Sanity check: explicit 312-node runner matches model.forward bit-for-bit (< 1e-4)
    with torch.no_grad():
        raw_chk = generate_w4_batch(16, seed=SEED_BASE + 999, balanced_scenarios=True)
        bt_chk = numpy_w4_batch_to_torch(raw_chk, dev)
        ref_chk = model(bt_chk["pc_base"], bt_chk["insts"], bt_chk["rs1_vals"], bt_chk["rs2_vals"])
        exp_chk, _ = _run_with_node_overrides(model, bt_chk)
        chk_diff = float((ref_chk.alu_out_logits - exp_chk).abs().max().item())
        print(f"[sanity] explicit 312-node runner max |logit diff| vs model.forward: {chk_diff:.2e}", flush=True)
        if chk_diff > 1e-3:
            raise RuntimeError(f"Explicit runner mismatch: {chk_diff}")

    def _gc() -> None:
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if 1 in selected:
        run_analysis_1_tuned_lens_dla(model, dev, out_dir)
        _gc()
    if 2 in selected:
        run_analysis_2_weight_space(model, out_dir)
    if 3 in selected:
        run_analysis_3_eap_circuit(model, dev, out_dir)
        _gc()
    if 4 in selected:
        run_analysis_4_das_subspace(model, dev, out_dir)
        _gc()
    if 5 in selected:
        run_analysis_5_jacobian_spectrum(model, dev, out_dir)
        _gc()
    if 6 in selected:
        run_analysis_6_cross_loop_tc(model, dev, out_dir)
        _gc()

    print(f"=== DONE in {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
