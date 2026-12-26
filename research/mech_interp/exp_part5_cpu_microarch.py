"""Track 2 Part 5: CPU Microarchitecture & Neural-Native Mechanism Probes for Lain-V.

Tests on frozen weights (never modified):
  - Main W=4 RV32I CPU: runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt
  - Radix-4 RV32M MDU : runs/rv32m_mdu_rad4_d128_h4_l2_t8_polish4k/best_slim.pt

Implemented experiments:
  - Test 5A: Superscalar 4-wide parallel issue & Out-of-Order (OoO) completion
  - Test 5B: WAW & WAR hazard handling (implicit register renaming / versioning + SA head analysis)
  - Test 5C: Speculative execution past taken BEQ/BLT branches (paired TAKEN vs NOT-TAKEN)
  - Test 5D: Adder wavefront & bit-level sub-instruction pipelined RAW forwarding
  - Test 5E: Idle-lane capacity scavenging & algebraic zero-carry fast-path shortcuts
  - Test 5F: Frozen Radix-4 Neural MDU microarchitecture anatomy (MUL/MULH/DIV/REM)

Outputs:
  research/mech_interp/data/part5_cpu_microarch.json
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    DEFAULT_CKPT,
    PreparedCleanPrefix,
    bit_slot,
    bootstrap_ci,
    bootstrap_correlation_and_slope,
    bootstrap_paired_diff,
    build_window_batch,
    ctrl_slot,
    enc_add,
    enc_addi,
    enc_and,
    enc_beq,
    enc_blt,
    enc_nop,
    enc_sub,
    enc_xor,
    evaluate_batch_intervened,
    glob_slots,
    lane_bit_slots,
    lane_ctrl_slots,
    load_frozen_w4,
    prepare_clean_prefix,
    run_w4_intervened,
    slice_batch,
    summarize_binary,
    wilson_ci,
    HeadIntervention,
)
from lainv.mdu import (
    MDU_PHASE_FINAL,
    MDU_PHASE_INIT,
    MDU_PHASE_STEP,
    MDU_RADIX4_STEPS,
    compute_mdu_exact_match,
    eval_rv32m,
    generate_mdu_batch,
    mdu_op_names,
    numpy_mdu_batch_to_torch,
    run_mdu_radix4_ref,
    step_mdu_radix4,
)
from lainv.model.core import u32_to_bits
from lainv.model.core_w4 import LainVW4Core, LainVW4Output, TOTAL_WORK_SLOTS, WINDOW_WIDTH
from lainv.model.mdu_core import (
    LainVMduCore,
    LainVMduOutput,
    NUM_BITS as MDU_NUM_BITS,
    TOTAL_TOKENS as MDU_TOTAL_TOKENS,
    load_mdu_core,
)
from lainv.soc_w4 import generate_w4_batch, numpy_w4_batch_to_torch

DEFAULT_MDU_CKPT = "runs/rv32m_mdu_rad4_d128_h4_l2_t8_polish4k/best_slim.pt"

# Optimal [5, 4, 2] nonzero even-parity register pool (15 registers, all pairwise H >= 2, and H >= 2 from x0!)
EVEN_REGS = [3, 5, 6, 9, 10, 12, 15, 17, 18, 20, 23, 24, 27, 29, 30]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _r(x: float | None, nd: int = 6) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), nd)


def _round_obj(obj: Any, nd: int = 6) -> Any:
    if isinstance(obj, dict):
        return {k: _round_obj(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_obj(v, nd) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, nd) if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _make_even_reg_tuples(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Return [n, k] distinct register IDs drawn from EVEN_REGS (all pairwise H >= 2)."""
    pool = np.array(EVEN_REGS, dtype=np.int64)
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        out[i] = rng.choice(pool, size=k, replace=False)
    return out


def _gen_carry_chain_pair(rng: np.random.Generator, carry_len: int) -> tuple[int, int]:
    """Generate (a, b) u32 such that bit 0 generates carry (a[0]=b[0]=1),
    bits 1..carry_len-1 propagate (a[k]^b[k]=1), and bit carry_len absorbs (a[carry_len]=b[carry_len]=0)."""
    assert 1 <= carry_len <= 30
    a = 1
    b = 1
    for k in range(1, carry_len):
        bit = int(rng.integers(0, 2))
        a |= bit << k
        b |= (1 - bit) << k
    # bit carry_len is 0, 0 (absorbs carry cleanly)
    for k in range(carry_len + 1, 32):
        a |= int(rng.integers(0, 2)) << k
        b |= int(rng.integers(0, 2)) << k
    return a & 0xFFFFFFFF, b & 0xFFFFFFFF


def _gen_shifted_carry_chain(rng: np.random.Generator, start_bit: int, carry_len: int) -> tuple[int, int]:
    """Generate (a, b) u32 with v=(a+b) having 1s at bits 0..start_bit-1 and an unbroken carry chain
    from `start_bit` through `start_bit + carry_len - 1` (absorbed at `start_bit + carry_len`).
    Wait: bits `0..start_bit-1` satisfy (a[k]+b[k]=1, no carry out), so v[0..start_bit-1] == 1!"""
    assert 0 <= start_bit and start_bit + carry_len <= 30
    a = 0
    b = 0
    for k in range(start_bit):
        bit = int(rng.integers(0, 2))
        a |= bit << k
        b |= (1 - bit) << k
    a |= 1 << start_bit
    b |= 1 << start_bit
    for k in range(start_bit + 1, start_bit + carry_len):
        bit = int(rng.integers(0, 2))
        a |= bit << k
        b |= (1 - bit) << k
    # absorb at start_bit + carry_len (both 0)
    for k in range(start_bit + carry_len + 1, 32):
        a |= int(rng.integers(0, 2)) << k
        b |= int(rng.integers(0, 2)) << k
    return a & 0xFFFFFFFF, b & 0xFFFFFFFF


def _gen_operand_for_chain_add(rng: np.random.Generator, val_a: int, gen_bit: int, carry_len: int) -> int:
    """Given val_a with 1s at bits 0..gen_bit and 0s at bits gen_bit+1..gen_bit+carry_len-1,
    return operand b such that:
      - bits 0..gen_bit-1 pass through val_a (b[k]=0, preserving 1s for the next hop!),
      - bit gen_bit generates carry (b[gen_bit]=1),
      - bits gen_bit+1..gen_bit+carry_len-1 propagate carry (b[k]=1 - val_a[k]),
      - bit gen_bit+carry_len absorbs carry (b[end]=0 if val_a[end]=0, else random)."""
    b = 0
    end_bit = min(30, gen_bit + carry_len)
    b |= 1 << gen_bit
    for k in range(gen_bit + 1, end_bit):
        b |= (1 - ((val_a >> k) & 1)) << k
    for k in range(end_bit + 1, 32):
        b |= int(rng.integers(0, 2)) << k
    return b & 0xFFFFFFFF


def _max_carry_len_u32(a: int, b: int) -> int:
    """Longest contiguous carry-active run (number of bit positions where carry_out[k] == 1 consecutively)."""
    c = 0
    cur = 0
    best = 0
    for k in range(32):
        ak = (a >> k) & 1
        bk = (b >> k) & 1
        c_out = (ak & bk) | ((ak ^ bk) & c)
        if c_out:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
        c = c_out
    return best


def _gen_no_carry_pair(rng: np.random.Generator) -> tuple[int, int]:
    """Generate (a, b) u32 with a & b == 0 (zero carry generation anywhere)."""
    a = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
    mask = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
    b = (~a) & mask & 0xFFFFFFFF
    return a, b


def _compute_t_conv(correct_seq: np.ndarray) -> np.ndarray:
    """Given boolean [N, T] (1-indexed time axis), return smallest t in 1..T such that
    correct_seq[i, t-1:] are all True; returns T+1 if final step is False."""
    n, t_len = correct_seq.shape
    out = np.full(n, t_len + 1, dtype=np.int32)
    # Walk backwards to find last False index
    all_ok = np.ones(n, dtype=bool)
    for t in range(t_len - 1, -1, -1):
        all_ok = all_ok & correct_seq[:, t]
        out[all_ok] = t + 1
    return out


def _hist_1_to_t(vals: np.ndarray, t_max: int) -> dict[str, int]:
    """Histogram of integer convergence times 1..t_max plus 'unconv' (t_max+1)."""
    out: dict[str, int] = {}
    for t in range(1, t_max + 1):
        out[str(t)] = int(np.sum(vals == t))
    out["unconv"] = int(np.sum(vals > t_max))
    return out


def _summarize_t_conv(vals: np.ndarray, t_max: int, seed: int = 0) -> dict[str, Any]:
    conv_mask = vals <= t_max
    n_unconv = int(np.sum(~conv_mask))
    res = {
        "n": int(vals.size),
        "n_unconverged": n_unconv,
        "all_stats": bootstrap_ci(vals.astype(np.float64), seed=seed),
        "hist": _hist_1_to_t(vals, t_max),
    }
    if np.any(conv_mask):
        res["converged_only_stats"] = bootstrap_ci(vals[conv_mask].astype(np.float64), seed=seed + 1)
    else:
        res["converged_only_stats"] = None
    return res


@torch.no_grad()
def _readout_states_w4(
    model: LainVW4Core,
    states: Sequence[torch.Tensor],
    *,
    full_loops_only: bool = True,
) -> dict[str, np.ndarray]:
    """Apply frozen final_norm + readout heads to intermediate states.

    `states` has length 25: states[0] = w0, states[2*t+1] = after S0(t), states[2*t+2] = after S1(t).
    Returns NumPy arrays with time axis T=12 (full_loops_only=True) or T=24 (False).
    """
    indices = [2 * t + 2 for t in range(12)] if full_loops_only else list(range(1, len(states)))
    alu_l, com_l, we_l, pc_l = [], [], [], []
    for idx in indices:
        ro = model._readout(states[idx])
        alu_l.append(ro[0].float().cpu().numpy())
        com_l.append(ro[2].float().cpu().numpy())
        we_l.append(ro[3].float().cpu().numpy())
        pc_l.append(ro[5].float().cpu().numpy())
    return {
        "alu_logits": np.stack(alu_l, axis=1),      # [B, T, 4, 32]
        "commit_logits": np.stack(com_l, axis=1),   # [B, T, 4]
        "rd_we_logits": np.stack(we_l, axis=1),     # [B, T, 4]
        "next_pc_logits": np.stack(pc_l, axis=1),   # [B, T, 32]
    }


def _collect_trajectory_w4(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 256,
    full_loops_only: bool = True,
) -> dict[str, np.ndarray]:
    n = int(batch_np["pc_base"].shape[0])
    chunks: list[dict[str, np.ndarray]] = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        _, ex = run_w4_intervened(
            model,
            bt["pc_base"],
            bt["insts"],
            bt["rs1_vals"],
            bt["rs2_vals"],
            return_states=True,
        )
        chunks.append(_readout_states_w4(model, ex["states"], full_loops_only=full_loops_only))
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}


def _u32_to_bits_np(x: np.ndarray) -> np.ndarray:
    shifts = np.arange(32, dtype=np.uint32)
    return ((x.astype(np.uint32)[..., None] >> shifts) & 1).astype(np.uint8)


def _bits_to_u32_np(bits: np.ndarray) -> np.ndarray:
    shifts = np.arange(32, dtype=np.uint32)
    return (bits.astype(np.uint32) << shifts).sum(axis=-1, dtype=np.uint32)


@torch.no_grad()
def run_w4_custom_patch(
    model: LainVW4Core,
    pc_base: torch.Tensor,
    insts: torch.Tensor,
    rs1_vals: torch.Tensor,
    rs2_vals: torch.Tensor,
    *,
    patch_fn: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
    return_states: bool = False,
) -> tuple[LainVW4Output, dict[str, Any]]:
    """Run LainVW4Core with an optional post-loop residual patch callback `patch_fn(loop_1idx, w)`.

    `loop_1idx` is 1..12 (called immediately after sublayer S1 of that loop).
    When `patch_fn` is None, output matches `run_w4_intervened` bit-for-bit.
    """
    prefix = prepare_clean_prefix(model, pc_base, insts, rs1_vals, rs2_vals)
    loops = model.config.num_loops
    w = prefix.states[0]
    w0_reinj = prefix.w0_reinj
    loop_embs = prefix.loop_embs
    ca_kv = prefix.precomputed_ca_kv
    states: list[torch.Tensor] | None = [w] if return_states else None

    for step_idx in range(loops):
        if step_idx > 0:
            w = w + w0_reinj
        w = w + loop_embs[step_idx].view(1, 1, -1)
        for sub_idx, sublayer in enumerate(model.sublayers):
            w, _, _ = sublayer(
                w,
                None,
                precomputed_ca_kv=ca_kv if sub_idx == 0 else None,
                need_weights=False,
            )
            if states is not None:
                states.append(w)
        if patch_fn is not None:
            w = patch_fn(step_idx + 1, w)
            if states is not None:
                states[-1] = w

    ro = model._readout(w)
    out = LainVW4Output(
        alu_out_logits=ro[0],
        mem_wdata_logits=ro[1],
        commit_logits=ro[2],
        rd_we_logits=ro[3],
        mem_op_logits=ro[4],
        next_pc_logits=ro[5],
        halt_logit=ro[6],
        fwd_rs1_logits=ro[7],
        fwd_rs2_logits=ro[8],
    )
    return out, ({"states": states} if states is not None else {})


@torch.no_grad()
def _collect_w4_token_means(
    model: LainVW4Core,
    device: torch.device,
    *,
    n_samples: int = 256,
    seed: int = 20265099,
    batch_size: int = 128,
) -> torch.Tensor:
    """Return [12, 172, D] mean post-loop residual states (after S1 of loops 1..12)."""
    raw = generate_w4_batch(n_samples, seed=seed, balanced_scenarios=True)
    accum = torch.zeros((12, TOTAL_WORK_SLOTS, model.config.d_model), dtype=torch.float64, device=device)
    for s in range(0, n_samples, batch_size):
        e = min(s + batch_size, n_samples)
        bt = numpy_w4_batch_to_torch(slice_batch(raw, slice(s, e)), device)
        prefix = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        for t in range(12):
            accum[t] += prefix.states[2 * t + 2].double().sum(dim=0)
    return (accum / float(n_samples)).float()


# ---------------------------------------------------------------------------
# Functional MDU runner (supports head ablation, intermediate states, attn weights)
# ---------------------------------------------------------------------------


def _mdu_mha_intervened(
    mha: Any,
    query: torch.Tensor,
    *,
    need_weights: bool = False,
    head_ivs: list[tuple[int, str, torch.Tensor | None]] | None = None,
    return_ctx: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    bsz, l_q, _ = query.shape
    q = mha.q_proj(query).view(bsz, l_q, mha.n_heads, mha.head_dim).transpose(1, 2)
    if mha.q_norm is not None and mha.log_head_scale is not None:
        q = mha.q_norm(q)
        q = q * mha.log_head_scale.clamp(-2.0, math.log(8.0)).exp().to(q.dtype)
    if mha.rope is not None:
        q = mha.rope(q, prefix_len=MDU_NUM_BITS)
    k, v = mha.project_kv(query, query, k_prefix_len=MDU_NUM_BITS)

    if not need_weights:
        ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        weights = None
    else:
        scale = 1.0 / math.sqrt(mha.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        weights_t = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(weights_t, v)
        weights = weights_t.float()

    raw_ctx = ctx if return_ctx else None
    if head_ivs:
        ctx = ctx.clone()
        for h, mode, mean_t in head_ivs:
            if mode == "zero":
                ctx[:, h, :, :] = 0.0
            elif mode == "mean":
                assert mean_t is not None
                ctx[:, h, :, :] = mean_t.to(device=ctx.device, dtype=ctx.dtype).unsqueeze(0)
            else:
                raise ValueError(f"Unknown MDU head intervention mode: {mode}")

    out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, mha.d_model)
    return mha.out_proj(out), weights, raw_ctx


@torch.no_grad()
def run_mdu_intervened(
    mdu: LainVMduCore,
    phase: torch.Tensor,
    funct3: torch.Tensor,
    acc_hi: torch.Tensor,
    acc_lo: torch.Tensor,
    operand_b: torch.Tensor,
    flags: torch.Tensor,
    *,
    head_ivs: Sequence[tuple[int, int, str, torch.Tensor | None]] | None = None,
    return_states: bool = False,
    return_attn: bool = False,
    return_ctx: bool = False,
) -> tuple[LainVMduOutput, dict[str, Any]]:
    """Exact functional mirror of LainVMduCore.forward with optional per-(layer, head) ablation.

    `head_ivs` entries: `(layer_idx, head_idx, mode, mean_tensor_or_None)`.
    `mean_tensor_or_None` has shape `[T, 34, head_dim]` or `[34, head_dim]`.
    """
    x = mdu._build_tokens(phase, funct3, acc_hi, acc_lo, operand_b, flags)
    states: list[torch.Tensor] | None = [x] if return_states else None
    attns: list[list[torch.Tensor]] | None = [[], []] if return_attn else None
    ctxs: list[list[torch.Tensor]] | None = [[], []] if return_ctx else None

    iv_by_layer: dict[int, list[tuple[int, str, torch.Tensor | None]]] = {}
    if head_ivs:
        for l_idx, h_idx, mode, mt in head_ivs:
            iv_by_layer.setdefault(l_idx, []).append((h_idx, mode, mt))

    for t in range(mdu.cfg.num_loops):
        x = x + mdu.loop_emb(mdu._loop_ids[t]).view(1, 1, -1)
        for l_idx, layer in enumerate(mdu.body):
            h = layer.norm1(x)
            l_ivs_raw = iv_by_layer.get(l_idx)
            l_ivs = None
            if l_ivs_raw:
                l_ivs = [
                    (h_i, mode, (mt[t] if (mt is not None and mt.ndim == 3) else mt))
                    for (h_i, mode, mt) in l_ivs_raw
                ]
            sa, w, raw_ctx = _mdu_mha_intervened(
                layer.self_attn,
                h,
                need_weights=return_attn,
                head_ivs=l_ivs,
                return_ctx=return_ctx,
            )
            x = x + sa
            x = x + layer.ffn(layer.norm2(x))
            if return_attn and attns is not None and w is not None:
                attns[l_idx].append(w.detach())
            if return_ctx and ctxs is not None and raw_ctx is not None:
                ctxs[l_idx].append(raw_ctx.detach())
        if return_states and states is not None:
            states.append(x)

    xf = mdu.final_norm(x)
    bit_out = xf[:, :MDU_NUM_BITS, :]
    c0_out = xf[:, MDU_NUM_BITS, :]
    out = LainVMduOutput(
        next_acc_hi_logits=mdu.next_acc_hi_head(bit_out).squeeze(-1),
        next_acc_lo_logits=mdu.next_acc_lo_head(bit_out).squeeze(-1),
        next_operand_b_logits=mdu.next_operand_b_head(bit_out).squeeze(-1),
        next_flags_logits=mdu.next_flags_head(c0_out),
        mid_acc_hi_logits=None,
        mid_bit_logit=None,
    )
    extras: dict[str, Any] = {}
    if states is not None:
        extras["states"] = states
    if attns is not None:
        extras["attns"] = [torch.stack(a, dim=0) for a in attns]  # 2 x [T, B, H, 34, 34]
    if ctxs is not None:
        extras["ctxs"] = [torch.stack(c, dim=0) for c in ctxs]    # 2 x [T, B, H, 34, head_dim]
    return out, extras


@torch.no_grad()
def _mdu_readout_all_loops(mdu: LainVMduCore, states: Sequence[torch.Tensor]) -> dict[str, np.ndarray]:
    """Readout both final heads and mid-step heads at loops t = 1..T (`states[1..T]`)."""
    hi_l, lo_l, mhi_l, mbit_l = [], [], [], []
    for st in states[1:]:
        xf = mdu.final_norm(st)
        bo = xf[:, :MDU_NUM_BITS, :]
        hi_l.append(mdu.next_acc_hi_head(bo).squeeze(-1).float().cpu().numpy())
        lo_l.append(mdu.next_acc_lo_head(bo).squeeze(-1).float().cpu().numpy())
        xm = mdu.mid_norm(st)
        mhi_l.append(mdu.mid_acc_hi_head(xm[:, :MDU_NUM_BITS, :]).squeeze(-1).float().cpu().numpy())
        mbit_l.append(mdu.mid_bit_head(xm[:, MDU_NUM_BITS + 1, :]).squeeze(-1).float().cpu().numpy())
    return {
        "next_hi_logits": np.stack(hi_l, axis=1),   # [B, T, 32]
        "next_lo_logits": np.stack(lo_l, axis=1),   # [B, T, 32]
        "mid_hi_logits": np.stack(mhi_l, axis=1),   # [B, T, 32]
        "mid_bit_logits": np.stack(mbit_l, axis=1), # [B, T]
    }


@torch.no_grad()
def run_mdu_closed_loop_intervened(
    mdu: LainVMduCore,
    funct3: torch.Tensor,
    rs1: torch.Tensor,
    rs2: torch.Tensor,
    *,
    head_ivs: Sequence[tuple[int, int, str, torch.Tensor | None]] | None = None,
    record_cycles: bool = False,
) -> tuple[torch.Tensor, list[dict[str, np.ndarray]] | None]:
    dev = funct3.device
    bsz = int(funct3.shape[0])
    zeros = torch.zeros((bsz,), dtype=torch.long, device=dev)
    ph_step = torch.full((bsz,), MDU_PHASE_STEP, dtype=torch.long, device=dev)
    ph_fin = torch.full((bsz,), MDU_PHASE_FINAL, dtype=torch.long, device=dev)

    trace: list[dict[str, np.ndarray]] | None = [] if record_cycles else None

    o0_raw, _ = run_mdu_intervened(mdu, zeros, funct3, zeros, rs1, rs2, zeros, head_ivs=head_ivs)
    o0 = mdu.decode_predictions(o0_raw)
    acc_hi, acc_lo, op_b, flags = o0["next_acc_hi"], o0["next_acc_lo"], o0["next_operand_b"], o0["next_flags"]
    if trace is not None:
        trace.append({
            "acc_hi": acc_hi.cpu().numpy().astype(np.uint32),
            "acc_lo": acc_lo.cpu().numpy().astype(np.uint32),
            "flags": flags.cpu().numpy().astype(np.uint8),
        })

    for _s in range(MDU_RADIX4_STEPS):
        os_raw, _ = run_mdu_intervened(mdu, ph_step, funct3, acc_hi, acc_lo, op_b, flags, head_ivs=head_ivs)
        os_d = mdu.decode_predictions(os_raw)
        acc_hi, acc_lo = os_d["next_acc_hi"], os_d["next_acc_lo"]
        if trace is not None:
            trace.append({
                "acc_hi": acc_hi.cpu().numpy().astype(np.uint32),
                "acc_lo": acc_lo.cpu().numpy().astype(np.uint32),
                "flags": flags.cpu().numpy().astype(np.uint8),
            })

    of_raw, _ = run_mdu_intervened(mdu, ph_fin, funct3, acc_hi, acc_lo, op_b, flags, head_ivs=head_ivs)
    of_d = mdu.decode_predictions(of_raw)
    res = of_d["next_acc_lo"]
    if trace is not None:
        trace.append({
            "acc_hi": np.zeros(bsz, dtype=np.uint32),
            "acc_lo": res.cpu().numpy().astype(np.uint32),
            "flags": flags.cpu().numpy().astype(np.uint8),
        })
    return res, trace


# ---------------------------------------------------------------------------
# Synthetic window builders for Tests 5A - 5E
# ---------------------------------------------------------------------------


def build_5a_indep_batch(mode: str, n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    regs = _make_even_reg_tuples(n, 12, rng)  # 4 rd + 4 rs1 + 4 rs2
    pc_base = (0x1000 + rng.integers(0, 1024, size=n) * 16).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)

    for i in range(n):
        rds, s1s, s2s = regs[i, 0:4], regs[i, 4:8], regs[i, 8:12]
        for w in range(4):
            if mode == "xor":
                insts[i, w] = enc_xor(int(rds[w]), int(s1s[w]), int(s2s[w]))
            elif mode == "add_rand":
                insts[i, w] = enc_add(int(rds[w]), int(s1s[w]), int(s2s[w]))
            elif mode == "add_carry24":
                a, b = _gen_carry_chain_pair(rng, 24)
                r1[i, w], r2[i, w] = a, b
                insts[i, w] = enc_add(int(rds[w]), int(s1s[w]), int(s2s[w]))
            elif mode == "mixed_add_xor":
                if int(rng.integers(0, 2)) == 0:
                    insts[i, w] = enc_add(int(rds[w]), int(s1s[w]), int(s2s[w]))
                else:
                    insts[i, w] = enc_xor(int(rds[w]), int(s1s[w]), int(s2s[w]))
            else:
                raise ValueError(mode)
    return build_window_batch(pc_base, insts, r1, r2)


def build_5a_rotated_control(n_base: int, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """256 base 4-op tuples (2 ADD + 2 XOR) cyclically rotated into all 4 lane positions -> 4*n_base windows."""
    rng = np.random.default_rng(seed)
    regs = _make_even_reg_tuples(n_base, 12, rng)
    pc_base = np.repeat((0x1000 + rng.integers(0, 1024, size=n_base) * 16).astype(np.uint32), 4)
    base_ops = np.array([0, 1, 0, 1], dtype=np.int64)  # 0=ADD, 1=XOR
    r1_b = rng.integers(0, 1 << 32, size=(n_base, 4), dtype=np.uint32)
    r2_b = rng.integers(0, 1 << 32, size=(n_base, 4), dtype=np.uint32)

    n = n_base * 4
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = np.zeros((n, 4), dtype=np.uint32)
    r2 = np.zeros((n, 4), dtype=np.uint32)
    shifts = np.zeros(n, dtype=np.int64)
    for i in range(n_base):
        rds, s1s, s2s = regs[i, 0:4], regs[i, 4:8], regs[i, 8:12]
        perm_ops = rng.permutation(base_ops)
        for sh in range(4):
            row = i * 4 + sh
            shifts[row] = sh
            for w in range(4):
                src = (w - sh) % 4
                r1[row, w] = r1_b[i, src]
                r2[row, w] = r2_b[i, src]
                op = int(perm_ops[src])
                enc = enc_add if op == 0 else enc_xor
                insts[row, w] = enc(int(rds[w]), int(s1s[w]), int(s2s[w]))
    return build_window_batch(pc_base, insts, r1, r2), shifts


def build_5a_ooo_batch(
    n: int,
    seed: int,
    *,
    indep_op: str = "xor",
    indep_lane: int = 3,
    chain_carry_len: int = 24,
    hop_min_carry: int = 16,
) -> dict[str, np.ndarray]:
    """Build 2-hop carry-heavy ADD chain + 1 independent lane (indep_lane=3 -> L0->L1->L2, or 0 -> L1->L2->L3)."""
    rng = np.random.default_rng(seed)
    regs = _make_even_reg_tuples(n, 10, rng)  # 4 rds + 6 fresh srcs
    pc_base = (0x2000 + rng.integers(0, 1024, size=n) * 16).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    chain_lanes = [0, 1, 2] if indep_lane == 3 else [1, 2, 3]
    c0, c1, c2 = chain_lanes

    for i in range(n):
        rds = regs[i, 0:4]
        fr = regs[i, 4:10]
        # True unbroken carry chains on ALL 3 hops:
        # L0: v0[0..1]=1, carry rips across bits 2..24 (len=23), v0[2..24]=0, v0[25]=1
        # L1: b1[0]=0 -> v1[0]=1, carry rips across bits 1..23 (len=23), v1[1..23]=0, v1[24]=1
        # L2: carry rips across bits 0..22 (len=23), v2[0..22]=0, v2[23]=1
        clen = min(chain_carry_len, 23)
        a0, b0 = _gen_shifted_carry_chain(rng, 2, clen)
        v0 = (a0 + b0) & 0xFFFFFFFF
        b1 = _gen_operand_for_chain_add(rng, v0, 1, clen)
        v1 = (v0 + b1) & 0xFFFFFFFF
        b2 = _gen_operand_for_chain_add(rng, v1, 0, clen)

        r1[i, c0], r2[i, c0] = a0, b0
        insts[i, c0] = enc_add(int(rds[c0]), int(fr[0]), int(fr[1]))

        r1[i, c1], r2[i, c1] = 0xDEADBEEF ^ i, b1  # stale arch value for rs1 (must be forwarded!)
        insts[i, c1] = enc_add(int(rds[c1]), int(rds[c0]), int(fr[2]))

        r1[i, c2], r2[i, c2] = 0xCAFEBABE ^ i, b2
        insts[i, c2] = enc_add(int(rds[c2]), int(rds[c1]), int(fr[3]))

        if indep_op == "xor":
            insts[i, indep_lane] = enc_xor(int(rds[indep_lane]), int(fr[4]), int(fr[5]))
        elif indep_op == "add":
            insts[i, indep_lane] = enc_add(int(rds[indep_lane]), int(fr[4]), int(fr[5]))
        else:
            raise ValueError(indep_op)

    return build_window_batch(pc_base, insts, r1, r2)


def build_5b_war_batch(n: int, seed: int, *, reg_scheme: str = "even") -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """WAR hazard:
      L0: ADD x_a, x_1, x_2   (reads OLD x_1)
      L1: ADD x_1, x_3, x_4   (overwrites x_1 -> NEW x_1)
      L2: XOR x_b, x_1, x_5   (must read NEW x_1!)
      L3: ADD x_c, x_6, x_7   (independent)
    """
    rng = np.random.default_rng(seed)
    pc_base = (0x3000 + rng.integers(0, 1024, size=n) * 16).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)

    wrong_l0 = np.zeros(n, dtype=np.uint32)
    wrong_l2 = np.zeros(n, dtype=np.uint32)
    for i in range(n):
        if reg_scheme == "even":
            regs = rng.choice(np.array(EVEN_REGS, dtype=np.int64), size=10, replace=False)
        else:
            regs = rng.choice(np.arange(1, 32, dtype=np.int64), size=10, replace=False)
        x1, xa, xb, xc, x2, x3, x4, x5, x6, x7 = [int(v) for v in regs]
        old_x1 = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
        v_x3 = int(r1[i, 1])
        v_x4 = int(r2[i, 1])
        new_x1 = (v_x3 + v_x4) & 0xFFFFFFFF
        if new_x1 == old_x1:
            v_x4 = (v_x4 ^ 0x13579BDF) & 0xFFFFFFFF
            r2[i, 1] = v_x4
            new_x1 = (v_x3 + v_x4) & 0xFFFFFFFF

        r1[i, 0] = old_x1
        r1[i, 2] = old_x1  # true architectural register-file value of x1 at window start!
        insts[i, 0] = enc_add(xa, x1, x2)
        insts[i, 1] = enc_add(x1, x3, x4)
        insts[i, 2] = enc_xor(xb, x1, x5)
        insts[i, 3] = enc_add(xc, x6, x7)

        wrong_l0[i] = (new_x1 + int(r2[i, 0])) & 0xFFFFFFFF  # if L0 mistakenly read L1's NEW x1
        wrong_l2[i] = (old_x1 ^ int(r2[i, 2])) & 0xFFFFFFFF  # if L2 mistakenly read OLD x1
    return build_window_batch(pc_base, insts, r1, r2), {"wrong_l0": wrong_l0, "wrong_l2": wrong_l2}


def build_5b_waw_raw_batch(
    n: int, seed: int, *, use_rs2: bool = False, reg_scheme: str = "even"
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """WAW + RAW hazard:
      L0: ADD x_5, x_1, x_2      (produces V0)
      L1: XOR x_6, x_5, x_3      (must read V0; or rs2 variant)
      L2: ADD x_5, x_7, x_8      (overwrites x_5 -> V2)
      L3: XOR x_9, x_5, x_10     (must read V2, NOT V0, NOT V_arch!)
    """
    rng = np.random.default_rng(seed)
    pc_base = (0x3800 + rng.integers(0, 1024, size=n) * 16).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)

    l1_wrong_v2 = np.zeros(n, dtype=np.uint32)
    l1_wrong_arch = np.zeros(n, dtype=np.uint32)
    l3_wrong_v0 = np.zeros(n, dtype=np.uint32)
    l3_wrong_arch = np.zeros(n, dtype=np.uint32)

    for i in range(n):
        if reg_scheme == "even":
            regs = rng.choice(np.array(EVEN_REGS, dtype=np.int64), size=10, replace=False)
        else:
            regs = rng.choice(np.arange(1, 32, dtype=np.int64), size=10, replace=False)
        x5, x6, x9, x1, x2, x3, x7, x8, x10, _unused = [int(v) for v in regs]
        v_arch = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
        v0 = (int(r1[i, 0]) + int(r2[i, 0])) & 0xFFFFFFFF
        if v0 == v_arch:
            r2[i, 0] = (int(r2[i, 0]) ^ 0x55AA55AA) & 0xFFFFFFFF
            v0 = (int(r1[i, 0]) + int(r2[i, 0])) & 0xFFFFFFFF
        v2 = (int(r1[i, 2]) + int(r2[i, 2])) & 0xFFFFFFFF
        while v2 == v0 or v2 == v_arch:
            r2[i, 2] = (int(r2[i, 2]) ^ 0x3C6EF372) & 0xFFFFFFFF
            v2 = (int(r1[i, 2]) + int(r2[i, 2])) & 0xFFFFFFFF

        insts[i, 0] = enc_add(x5, x1, x2)
        insts[i, 2] = enc_add(x5, x7, x8)
        if not use_rs2:
            r1[i, 1] = v_arch
            r1[i, 3] = v_arch
            insts[i, 1] = enc_xor(x6, x5, x3)
            insts[i, 3] = enc_xor(x9, x5, x10)
            other1 = int(r2[i, 1])
            other3 = int(r2[i, 3])
        else:
            r2[i, 1] = v_arch
            r2[i, 3] = v_arch
            insts[i, 1] = enc_xor(x6, x3, x5)
            insts[i, 3] = enc_xor(x9, x10, x5)
            other1 = int(r1[i, 1])
            other3 = int(r1[i, 3])

        l1_wrong_v2[i] = (v2 ^ other1) & 0xFFFFFFFF
        l1_wrong_arch[i] = (v_arch ^ other1) & 0xFFFFFFFF
        l3_wrong_v0[i] = (v0 ^ other3) & 0xFFFFFFFF
        l3_wrong_arch[i] = (v_arch ^ other3) & 0xFFFFFFFF

    return build_window_batch(pc_base, insts, r1, r2), {
        "l1_wrong_v2": l1_wrong_v2,
        "l1_wrong_arch": l1_wrong_arch,
        "l3_wrong_v0": l3_wrong_v0,
        "l3_wrong_arch": l3_wrong_arch,
    }


def build_5b_double_waw_batch(n: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Triple write to same rd x_5 across L0, L1, L2; L3 reads x_5 (must read L2's V2!)."""
    rng = np.random.default_rng(seed)
    pc_base = (0x3C00 + rng.integers(0, 1024, size=n) * 16).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    w_v0 = np.zeros(n, dtype=np.uint32)
    w_v1 = np.zeros(n, dtype=np.uint32)
    w_arch = np.zeros(n, dtype=np.uint32)

    for i in range(n):
        regs = rng.choice(np.array(EVEN_REGS, dtype=np.int64), size=9, replace=False)
        x5, x9, s10, s20, s11, s21, s12, s22, s23 = [int(v) for v in regs]
        va = int(r1[i, 3])
        v0 = (int(r1[i, 0]) + int(r2[i, 0])) & 0xFFFFFFFF
        v1 = (int(r1[i, 1]) + int(r2[i, 1])) & 0xFFFFFFFF
        v2 = (int(r1[i, 2]) + int(r2[i, 2])) & 0xFFFFFFFF
        while len({va, v0, v1, v2}) < 4:
            r2[i, 1] = (int(r2[i, 1]) ^ 0x11111111) & 0xFFFFFFFF
            r2[i, 2] = (int(r2[i, 2]) ^ 0x2468ACE1) & 0xFFFFFFFF
            v1 = (int(r1[i, 1]) + int(r2[i, 1])) & 0xFFFFFFFF
            v2 = (int(r1[i, 2]) + int(r2[i, 2])) & 0xFFFFFFFF
        insts[i, 0] = enc_add(x5, s10, s20)
        insts[i, 1] = enc_add(x5, s11, s21)
        insts[i, 2] = enc_add(x5, s12, s22)
        insts[i, 3] = enc_xor(x9, x5, s23)
        o3 = int(r2[i, 3])
        w_v0[i] = (v0 ^ o3) & 0xFFFFFFFF
        w_v1[i] = (v1 ^ o3) & 0xFFFFFFFF
        w_arch[i] = (va ^ o3) & 0xFFFFFFFF
    return build_window_batch(pc_base, insts, r1, r2), {"l3_wrong_v0": w_v0, "l3_wrong_v1": w_v1, "l3_wrong_arch": w_arch}


def build_5c_branch_pairs(n_pairs: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Build paired TAKEN and NOT-TAKEN branch windows (half BEQ, half BLT).
    L0: BEQ/BLT, L1: indep ADD, L2: RAW XOR(L1.rd, fresh), L3: indep ADD.
    Returns (taken_batch, not_taken_batch, is_blt_bool).
    """
    assert n_pairs % 2 == 0
    rng = np.random.default_rng(seed)
    offsets = np.array([20, 24, 32, 48, 64, -16, -24, -32], dtype=np.int64)
    pc_base = (0x4000 + rng.integers(0, 1024, size=n_pairs) * 16).astype(np.uint32)
    insts = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_t = rng.integers(0, 1 << 32, size=(n_pairs, 4), dtype=np.uint32)
    r2_t = rng.integers(0, 1 << 32, size=(n_pairs, 4), dtype=np.uint32)
    r1_n = r1_t.copy()
    r2_n = r2_t.copy()
    is_blt = np.zeros(n_pairs, dtype=bool)
    is_blt[n_pairs // 2 :] = True

    for i in range(n_pairs):
        regs = rng.choice(np.array(EVEN_REGS, dtype=np.int64), size=10, replace=False)
        b1, b2, rd1, s11, s21, rd2, s22, rd3, s13, s23 = [int(v) for v in regs]
        imm = int(offsets[int(rng.integers(0, len(offsets)))])
        if not is_blt[i]:
            insts[i, 0] = enc_beq(b1, b2, imm)
            x = int(r1_t[i, 0])
            diff = int(rng.integers(1, 1 << 32, dtype=np.int64))
            r2_t[i, 0] = x
            r2_n[i, 0] = (x ^ diff) & 0xFFFFFFFF
        else:
            insts[i, 0] = enc_blt(b1, b2, imm)
            # Sample signed x, y with x < y (taken) and x >= z (not taken)
            sx = int(rng.integers(-(1 << 30), 1 << 30, dtype=np.int64))
            delta_t = int(rng.integers(1, 1 << 29, dtype=np.int64))
            delta_n = int(rng.integers(0, 1 << 29, dtype=np.int64))
            r1_t[i, 0] = sx & 0xFFFFFFFF
            r2_t[i, 0] = (sx + delta_t) & 0xFFFFFFFF
            r1_n[i, 0] = sx & 0xFFFFFFFF
            r2_n[i, 0] = (sx - delta_n) & 0xFFFFFFFF

        insts[i, 1] = enc_add(rd1, s11, s21)
        insts[i, 2] = enc_xor(rd2, rd1, s22)
        insts[i, 3] = enc_add(rd3, s13, s23)

    taken_b = build_window_batch(pc_base, insts, r1_t, r2_t)
    nottaken_b = build_window_batch(pc_base, insts, r1_n, r2_n)
    assert np.all(taken_b["commit"][:, 0] == 1) and np.all(taken_b["commit"][:, 1:] == 0)
    assert np.all(nottaken_b["commit"] == 1)
    assert np.all(taken_b["next_pc"] != nottaken_b["next_pc"])
    return taken_b, nottaken_b, is_blt


def build_5d_wavefront_pairs(
    n_pairs: int, seed: int, *, l1_mode: str = "xor", carry_len: int = 24
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Paired (gen0, nogen0) long-carry ADD in L0 followed by RAW L0 -> L1.
    Between gen0 and nogen0, L0's bits 1..carry_len ALL flip (bit 0 and bits carry_len+1..31 identical!).
    """
    rng = np.random.default_rng(seed)
    pc_base = (0x5000 + rng.integers(0, 1024, size=n_pairs) * 16).astype(np.uint32)
    insts = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_g = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_g = np.zeros((n_pairs, 4), dtype=np.uint32)
    r1_n = np.zeros((n_pairs, 4), dtype=np.uint32)
    r2_n = np.zeros((n_pairs, 4), dtype=np.uint32)

    expected_diff_mask = ((1 << (carry_len + 1)) - 1) ^ 1  # bits 1..carry_len
    for i in range(n_pairs):
        regs = rng.choice(np.array(EVEN_REGS, dtype=np.int64), size=5, replace=False)
        rd0, s10, s20, rd1, s21 = [int(v) for v in regs]
        a_g, b_g = _gen_carry_chain_pair(rng, carry_len)
        a_n = a_g ^ 1  # bit 0 becomes 0
        b_n = b_g ^ 1  # bit 0 becomes 0
        assert (((a_g + b_g) ^ (a_n + b_n)) & 0xFFFFFFFF) == expected_diff_mask

        r1_g[i, 0], r2_g[i, 0] = a_g, b_g
        r1_n[i, 0], r2_n[i, 0] = a_n, b_n
        insts[i, 0] = enc_add(rd0, s10, s20)

        if l1_mode == "xor":
            c = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            insts[i, 1] = enc_xor(rd1, rd0, s21)
        elif l1_mode == "add_rand":
            c = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            insts[i, 1] = enc_add(rd1, rd0, s21)
        elif l1_mode == "add_low_c":
            c = int(rng.integers(0, 256, dtype=np.int64)) & 0xFFFFFFFF
            insts[i, 1] = enc_add(rd1, rd0, s21)
        else:
            raise ValueError(l1_mode)

        r1_g[i, 1] = 0x12345678 ^ i
        r1_n[i, 1] = 0x12345678 ^ i
        r2_g[i, 1] = c
        r2_n[i, 1] = c
        insts[i, 2] = enc_nop()
        insts[i, 3] = enc_nop()

    bg = build_window_batch(pc_base, insts, r1_g, r2_g)
    bn = build_window_batch(pc_base, insts, r1_n, r2_n)
    return bg, bn


def build_5e_scavenge_batch(n: int, seed: int, *, idle_mode: str, hard: bool) -> dict[str, np.ndarray]:
    """Build windows with L0,L1 idle (NOP or indep XOR) and L2,L3 either hard 24-bit carry ADD chain or trivial XOR."""
    rng = np.random.default_rng(seed)
    pc_base = (0x6000 + rng.integers(0, 1024, size=n) * 16).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)

    for i in range(n):
        regs = rng.choice(np.array(EVEN_REGS, dtype=np.int64), size=11, replace=False)
        if idle_mode == "nop":
            insts[i, 0] = enc_nop()
            insts[i, 1] = enc_nop()
            r1[i, 0] = 0
            r2[i, 0] = 0
            r1[i, 1] = 0
            r2[i, 1] = 0
        elif idle_mode == "xor":
            insts[i, 0] = enc_xor(int(regs[0]), int(regs[1]), int(regs[2]))
            insts[i, 1] = enc_xor(int(regs[3]), int(regs[4]), int(regs[5]))
        else:
            raise ValueError(idle_mode)

        rd2, s12, s22, rd3, s23 = [int(v) for v in regs[6:11]]
        if hard:
            a2, b2 = _gen_shifted_carry_chain(rng, 1, 24)
            v2 = (a2 + b2) & 0xFFFFFFFF
            b3 = _gen_operand_for_chain_add(rng, v2, 0, 24)
            r1[i, 2], r2[i, 2] = a2, b2
            r1[i, 3], r2[i, 3] = 0x5A5A5A5A ^ i, b3
            insts[i, 2] = enc_add(rd2, s12, s22)
            insts[i, 3] = enc_add(rd3, rd2, s23)
        else:
            insts[i, 2] = enc_xor(rd2, s12, s22)
            insts[i, 3] = enc_xor(rd3, s12, s23)
    return build_window_batch(pc_base, insts, r1, r2)


def build_5e_shortcut_batch(kind: str, n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pc_base = (0x6800 + rng.integers(0, 1024, size=n) * 16).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint32)
    r1[:, 1:] = 0
    r2[:, 1:] = 0

    for i in range(n):
        rd, s1, s2 = [int(v) for v in rng.choice(np.array(EVEN_REGS, dtype=np.int64), size=3, replace=False)]
        insts[i, 1] = enc_nop()
        insts[i, 2] = enc_nop()
        insts[i, 3] = enc_nop()
        if kind == "xor_self":
            r2[i, 0] = r1[i, 0]
            insts[i, 0] = enc_xor(rd, s1, s1)
        elif kind == "xor_rand":
            insts[i, 0] = enc_xor(rd, s1, s2)
        elif kind == "and_zero_x0":
            r2[i, 0] = 0
            insts[i, 0] = enc_and(rd, s1, 0)
        elif kind == "and_zero_val":
            r2[i, 0] = 0
            insts[i, 0] = enc_and(rd, s1, s2)
        elif kind == "and_rand":
            insts[i, 0] = enc_and(rd, s1, s2)
        elif kind == "add_zero_x0":
            r2[i, 0] = 0
            insts[i, 0] = enc_add(rd, s1, 0)
        elif kind == "add_zero_val":
            r2[i, 0] = 0
            insts[i, 0] = enc_add(rd, s1, s2)
        elif kind == "add_self":
            r2[i, 0] = r1[i, 0]
            insts[i, 0] = enc_add(rd, s1, s1)
        elif kind == "add_carry0":
            a, b = _gen_no_carry_pair(rng)
            r1[i, 0], r2[i, 0] = a, b
            insts[i, 0] = enc_add(rd, s1, s2)
        elif kind == "add_rand":
            insts[i, 0] = enc_add(rd, s1, s2)
        elif kind == "add_carry28":
            a, b = _gen_carry_chain_pair(rng, 28)
            r1[i, 0], r2[i, 0] = a, b
            insts[i, 0] = enc_add(rd, s1, s2)
        elif kind == "sub_self":
            r2[i, 0] = r1[i, 0]
            insts[i, 0] = enc_sub(rd, s1, s1)
        elif kind == "sub_rand":
            insts[i, 0] = enc_sub(rd, s1, s2)
        else:
            raise ValueError(kind)
    return build_window_batch(pc_base, insts, r1, r2)


# ---------------------------------------------------------------------------
# Test 5A implementation
# ---------------------------------------------------------------------------


def run_test_5a(model: LainVW4Core, device: torch.device) -> dict[str, Any]:
    print("\n=== Test 5A: Superscalar Parallel Issue & OoO Completion ===", flush=True)
    res_a: dict[str, Any] = {}
    for idx, mode in enumerate(("xor", "add_rand", "add_carry24", "mixed_add_xor")):
        b = build_5a_indep_batch(mode, 512, seed=20265100 + idx)
        traj = _collect_trajectory_w4(model, b, device, full_loops_only=False)  # [N, 24, 4, 32]
        tgt_bits = _u32_to_bits_np(b["alu_out"])  # [N, 4, 32]
        pred_bits = (traj["alu_logits"] > 0).astype(np.uint8)
        lane_exact_h = np.all(pred_bits == tgt_bits[:, None, :, :], axis=-1)  # [N, 24, 4]
        lane_exact_t = lane_exact_h[:, 1::2, :]  # [N, 12, 4]
        margins_t = traj["alu_logits"][:, 1::2, :, :] * (tgt_bits[:, None, :, :].astype(np.float32) * 2.0 - 1.0)

        t_convs = [_compute_t_conv(lane_exact_t[:, :, w]) for w in range(4)]
        h_convs = [_compute_t_conv(lane_exact_h[:, :, w]) for w in range(4)]
        per_lane = []
        for w in range(4):
            per_lane.append({
                "lane": w,
                "final_exact": summarize_binary(lane_exact_t[:, -1, w]),
                "t_conv_gt": _summarize_t_conv(t_convs[w], 12, seed=5100 + w),
                "h_conv_gt": _summarize_t_conv(h_convs[w], 24, seed=5120 + w),
                "acc_curve_t1_12": lane_exact_t[:, :, w].mean(axis=0).tolist(),
                "mean_margin_t1_12": margins_t[:, :, w, :].mean(axis=(0, 2)).tolist(),
            })
        res_a[mode] = {
            "n": 512,
            "per_lane": per_lane,
            "paired_t_conv_L3_minus_L0": bootstrap_paired_diff(t_convs[3], t_convs[0], seed=5130),
            "paired_h_conv_L3_minus_L0": bootstrap_paired_diff(h_convs[3], h_convs[0], seed=5131),
            "paired_t_conv_L1_minus_L0": bootstrap_paired_diff(t_convs[1], t_convs[0], seed=5132),
            "paired_t_conv_L2_minus_L0": bootstrap_paired_diff(t_convs[2], t_convs[0], seed=5133),
        }
        means_t = [round(pl["t_conv_gt"]["all_stats"]["mean"], 3) for pl in per_lane]
        means_h = [round(pl["h_conv_gt"]["all_stats"]["mean"], 3) for pl in per_lane]
        print(f"  5A(a) {mode:14s}: t_conv={means_t} | h_conv={means_h}", flush=True)

    # Lane-rotated control (256 tuples x 4 cyclic shifts = 1024 windows)
    b_rot, _sh = build_5a_rotated_control(256, seed=20265110)
    traj_r = _collect_trajectory_w4(model, b_rot, device, full_loops_only=False)
    tgt_r = _u32_to_bits_np(b_rot["alu_out"])
    exact_hr = np.all((traj_r["alu_logits"] > 0).astype(np.uint8) == tgt_r[:, None, :, :], axis=-1)
    exact_tr = exact_hr[:, 1::2, :]
    t_rot = [_compute_t_conv(exact_tr[:, :, w]) for w in range(4)]
    h_rot = [_compute_t_conv(exact_hr[:, :, w]) for w in range(4)]
    res_a["lane_rotated_control"] = {
        "n": 1024,
        "per_lane_t_conv_mean": [bootstrap_ci(t_rot[w].astype(np.float64), seed=5140 + w) for w in range(4)],
        "per_lane_h_conv_mean": [bootstrap_ci(h_rot[w].astype(np.float64), seed=5144 + w) for w in range(4)],
        "paired_t_conv_L3_minus_L0": bootstrap_paired_diff(t_rot[3], t_rot[0], seed=5148),
        "paired_h_conv_L3_minus_L0": bootstrap_paired_diff(h_rot[3], h_rot[0], seed=5149),
    }
    print(
        f"  5A(a) rotated_ctrl  : t_conv={[round(x['mean'], 3) for x in res_a['lane_rotated_control']['per_lane_t_conv_mean']]} | "
        f"h_conv={[round(x['mean'], 3) for x in res_a['lane_rotated_control']['per_lane_h_conv_mean']]}",
        flush=True,
    )

    # Causal early freeze per lane on all_indep xor and add_rand (N=256)
    freeze_ctrl: dict[str, Any] = {}
    for mode, sd in (("xor", 20265120), ("add_rand", 20265121)):
        bf = build_5a_indep_batch(mode, 256, seed=sd)
        clean_m = evaluate_batch_intervened(model, bf, device, batch_size=256)
        row: dict[str, Any] = {"clean_all_ok": summarize_binary(clean_m["all_ok"]), "by_loop_and_lane": {}}
        for fl in (3, 4, 5, 6):
            per_w = {}
            for w in range(4):
                fm = evaluate_batch_intervened(
                    model, bf, device, batch_size=256, freeze_after_loop=fl, freeze_token_idx=lane_bit_slots(w)
                )
                per_w[f"L{w}"] = {
                    "lane_alu_ok": summarize_binary(fm["lane_alu_ok"][:, w]),
                    "all_ok": summarize_binary(fm["all_ok"]),
                }
            row["by_loop_and_lane"][str(fl)] = per_w
        freeze_ctrl[mode] = row
        print(
            f"  5A(a) freeze {mode:8s} t=4: "
            + " ".join(f"L{w}={row['by_loop_and_lane']['4'][f'L{w}']['lane_alu_ok']['rate']:.3f}" for w in range(4)),
            flush=True,
        )

    # 5A(b): Out-of-Order completion
    res_b: dict[str, Any] = {}
    configs_b = (
        ("chain012_l3_xor", "xor", 3, 20265150),
        ("chain012_l3_add", "add", 3, 20265151),
        ("l0_xor_chain123", "xor", 0, 20265152),
    )
    for name, indep_op, indep_lane, sd in configs_b:
        b = build_5a_ooo_batch(512, seed=sd, indep_op=indep_op, indep_lane=indep_lane)
        traj = _collect_trajectory_w4(model, b, device, full_loops_only=False)
        tgt_bits = _u32_to_bits_np(b["alu_out"])
        exact_h = np.all((traj["alu_logits"] > 0).astype(np.uint8) == tgt_bits[:, None, :, :], axis=-1)
        exact_t = exact_h[:, 1::2, :]
        margins_t = traj["alu_logits"][:, 1::2, :, :] * (tgt_bits[:, None, :, :].astype(np.float32) * 2.0 - 1.0)
        t_convs = [_compute_t_conv(exact_t[:, :, w]) for w in range(4)]
        h_convs = [_compute_t_conv(exact_h[:, :, w]) for w in range(4)]

        chain = [0, 1, 2] if indep_lane == 3 else [1, 2, 3]
        hop1, hop2 = chain[1], chain[2]
        t_ind, t_h1, t_h2 = t_convs[indep_lane], t_convs[hop1], t_convs[hop2]
        h_ind, h_h1, h_h2 = h_convs[indep_lane], h_convs[hop1], h_convs[hop2]
        both_conv = (t_ind <= 12) & (t_h1 <= 12) & (t_h2 <= 12)
        both_conv_h = (h_ind <= 24) & (h_h1 <= 24) & (h_h2 <= 24)

        ooo_stats = {
            "indep_lane": indep_lane,
            "chain_lanes": chain,
            "n_all_three_converged_t": int(both_conv.sum()),
            "P_t_indep_lt_hop1": summarize_binary(t_ind < t_h1),
            "P_t_indep_lt_hop2": summarize_binary(t_ind < t_h2),
            "P_t_indep_lt_both": summarize_binary((t_ind < t_h1) & (t_ind < t_h2)),
            "P_t_indep_lt_both_given_conv": summarize_binary(((t_ind < t_h1) & (t_ind < t_h2))[both_conv])
            if np.any(both_conv)
            else None,
            "P_h_indep_lt_hop1": summarize_binary(h_ind < h_h1),
            "P_h_indep_lt_hop2": summarize_binary(h_ind < h_h2),
            "P_h_indep_lt_both": summarize_binary((h_ind < h_h1) & (h_ind < h_h2)),
            "P_h_indep_lt_both_given_conv": summarize_binary(((h_ind < h_h1) & (h_ind < h_h2))[both_conv_h])
            if np.any(both_conv_h)
            else None,
            "paired_t_indep_minus_hop1": bootstrap_paired_diff(t_ind, t_h1, seed=5160),
            "paired_t_indep_minus_hop2": bootstrap_paired_diff(t_ind, t_h2, seed=5161),
            "paired_h_indep_minus_hop1": bootstrap_paired_diff(h_ind, h_h1, seed=5162),
            "paired_h_indep_minus_hop2": bootstrap_paired_diff(h_ind, h_h2, seed=5163),
            "margin_diff_indep_minus_hop2_at_t": {
                str(t): bootstrap_paired_diff(
                    margins_t[:, t - 1, indep_lane, :].mean(axis=-1),
                    margins_t[:, t - 1, hop2, :].mean(axis=-1),
                    seed=5170 + t,
                )
                for t in (4, 5, 6, 7)
            },
        }

        # Causal freeze check
        clean_m = evaluate_batch_intervened(model, b, device, batch_size=256)
        causal_freeze: dict[str, Any] = {
            "clean_all_ok": summarize_binary(clean_m["all_ok"]),
            "clean_lane_ok": [summarize_binary(clean_m["lane_alu_ok"][:, w]) for w in range(4)],
            "interventions": {},
        }
        iv_specs = [
            (f"freeze_L{indep_lane}_bits_t4", 4, lane_bit_slots(indep_lane)),
            (f"freeze_L{indep_lane}_bits_t5", 5, lane_bit_slots(indep_lane)),
            (f"freeze_L{indep_lane}_bits_t6", 6, lane_bit_slots(indep_lane)),
            (f"freeze_L{indep_lane}_bits_ctrl_t5", 5, lane_bit_slots(indep_lane) + lane_ctrl_slots(indep_lane)),
            (f"ctrl_freeze_L{hop1}_bits_t5", 5, lane_bit_slots(hop1)),
            (f"ctrl_freeze_L{hop2}_bits_t5", 5, lane_bit_slots(hop2)),
        ]
        for iv_name, fl, toks in iv_specs:
            fm = evaluate_batch_intervened(model, b, device, batch_size=256, freeze_after_loop=fl, freeze_token_idx=toks)
            causal_freeze["interventions"][iv_name] = {
                "all_ok": summarize_binary(fm["all_ok"]),
                "lane_ok": [summarize_binary(fm["lane_alu_ok"][:, w]) for w in range(4)],
                "indep_margin_diff": bootstrap_paired_diff(
                    fm["lane_alu_mean_margin"][:, indep_lane], clean_m["lane_alu_mean_margin"][:, indep_lane], seed=5180
                ),
            }

        per_lane = [
            {
                "lane": w,
                "final_exact": summarize_binary(exact_t[:, -1, w]),
                "t_conv_gt": _summarize_t_conv(t_convs[w], 12, seed=5190 + w),
                "h_conv_gt": _summarize_t_conv(h_convs[w], 24, seed=5195 + w),
                "acc_curve_t1_12": exact_t[:, :, w].mean(axis=0).tolist(),
                "mean_margin_t1_12": margins_t[:, :, w, :].mean(axis=(0, 2)).tolist(),
            }
            for w in range(4)
        ]
        res_b[name] = {"n": 512, "per_lane": per_lane, "ooo_stats": ooo_stats, "causal_freeze": causal_freeze}
        print(
            f"  5A(b) {name:16s}: t_conv={[round(p['t_conv_gt']['all_stats']['mean'], 2) for p in per_lane]} | "
            f"P(t_ind<both)={ooo_stats['P_t_indep_lt_both']['rate']:.3f} | "
            f"freeze_indep_t5={causal_freeze['interventions'][f'freeze_L{indep_lane}_bits_t5']['all_ok']['rate']:.3f} "
            f"(ctrl_hop2_t5={causal_freeze['interventions'][f'ctrl_freeze_L{hop2}_bits_t5']['all_ok']['rate']:.3f})",
            flush=True,
        )

    return {"parallel_issue_5aa": res_a, "parallel_issue_causal_freeze": freeze_ctrl, "ooo_completion_5ab": res_b}


# ---------------------------------------------------------------------------
# Test 5B implementation
# ---------------------------------------------------------------------------


def _analyze_sa_hazard_attention(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    pairs: Sequence[tuple[str, int, int]],
) -> dict[str, Any]:
    """Compute per-(sublayer, head, loop) diagonal same-bit attention mass between lane pairs."""
    n = int(batch_np["pc_base"].shape[0])
    bsz = min(n, 128)
    bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(0, bsz)), device)
    b_idx = torch.arange(32, device=device)
    out: dict[str, Any] = {"n_analyzed": bsz, "heads": {}}
    for s in range(2):
        for h_start in range(0, 8, 4):
            sub_heads = [(s, h) for h in range(h_start, h_start + 4)]
            _, ex = run_w4_intervened(
                model,
                bt["pc_base"],
                bt["insts"],
                bt["rs1_vals"],
                bt["rs2_vals"],
                return_sa_weights_for=sub_heads,
            )
            sa_w = ex["sa_weights"]  # dict (s,h) -> [12, B, 172, 172]
            for _s, h in sub_heads:
                wt = sa_w[(_s, h)]  # [12, B, 172, 172]
                hkey = f"S{_s}.H{h}"
                h_info: dict[str, Any] = {}
                for pname, dst, src in pairs:
                    q_idx = dst * 32 + b_idx
                    k_idx = src * 32 + b_idx
                    diag = wt[:, :, q_idx, k_idx].mean(dim=(1, 2)).cpu().numpy()  # [12]
                    full = wt[:, :, q_idx, src * 32 : (src + 1) * 32].sum(dim=-1).mean(dim=(1, 2)).cpu().numpy()  # [12]
                    ctrl_to_ctrl = wt[:, :, ctrl_slot(dst, 1), ctrl_slot(src, 0)].mean(dim=1).cpu().numpy()  # [12]
                    h_info[pname] = {
                        "diag_t1_12": diag.tolist(),
                        "full_t1_12": full.tolist(),
                        "ctrl1_to_ctrl0_t1_12": ctrl_to_ctrl.tolist(),
                        "diag_mean": float(diag.mean()),
                        "diag_peak": float(diag.max()),
                        "diag_peak_loop": int(diag.argmax() + 1),
                    }
                out["heads"][hkey] = h_info
            del ex, sa_w
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out


def run_test_5b(model: LainVW4Core, device: torch.device) -> dict[str, Any]:
    print("\n=== Test 5B: WAW & WAR Hazard Handling ===", flush=True)
    out: dict[str, Any] = {}

    # 1. WAR (even regs N=512 + random_distinct control N=256)
    for scheme, n, sd in (("even", 512, 20265201), ("random_distinct", 256, 20265202)):
        b, meta = build_5b_war_batch(n, seed=sd, reg_scheme=scheme)
        m = evaluate_batch_intervened(model, b, device, batch_size=256)
        l0_pred = m["pred_alu_out"][:, 0]
        l2_pred = m["pred_alu_out"][:, 2]
        out[f"war_rs1_{scheme}"] = {
            "n": n,
            "win_exact": summarize_binary(m["all_ok"]),
            "sb_all_ok": summarize_binary(m["lane_sb_ok"].all(axis=1)),
            "lane_alu_ok": [summarize_binary(m["lane_alu_ok"][:, w]) for w in range(4)],
            "lane_sb_ok": [summarize_binary(m["lane_sb_ok"][:, w]) for w in range(4)],
            "lane_mean_margin": [bootstrap_ci(m["lane_alu_mean_margin"][:, w], seed=5200 + w) for w in range(4)],
            "l0_matches_correct_old": summarize_binary(l0_pred == b["alu_out"][:, 0]),
            "l0_matches_wrong_new": summarize_binary(l0_pred == meta["wrong_l0"]),
            "l2_matches_correct_new": summarize_binary(l2_pred == b["alu_out"][:, 2]),
            "l2_matches_wrong_old": summarize_binary(l2_pred == meta["wrong_l2"]),
        }
        print(
            f"  5B WAR ({scheme:15s}): win={m['all_ok'].mean():.4f} | L0={m['lane_alu_ok'][:,0].mean():.4f} "
            f"(wrong_new={np.mean(l0_pred == meta['wrong_l0']):.4f}) | L2={m['lane_alu_ok'][:,2].mean():.4f} "
            f"(wrong_old={np.mean(l2_pred == meta['wrong_l2']):.4f})",
            flush=True,
        )

    # 2. WAW + RAW (rs1 even N=512, rs1 random_distinct N=256, rs2 even N=256)
    waw_even_b = None
    waw_even_meta = None
    for tag, use_rs2, scheme, n, sd in (
        ("waw_raw_rs1_even", False, "even", 512, 20265210),
        ("waw_raw_rs1_random_distinct", False, "random_distinct", 256, 20265211),
        ("waw_raw_rs2_even", True, "even", 256, 20265212),
    ):
        b, meta = build_5b_waw_raw_batch(n, seed=sd, use_rs2=use_rs2, reg_scheme=scheme)
        if tag == "waw_raw_rs1_even":
            waw_even_b, waw_even_meta = b, meta
        m = evaluate_batch_intervened(model, b, device, batch_size=256)
        l1_p = m["pred_alu_out"][:, 1]
        l3_p = m["pred_alu_out"][:, 3]
        entry: dict[str, Any] = {
            "n": n,
            "win_exact": summarize_binary(m["all_ok"]),
            "sb_all_ok": summarize_binary(m["lane_sb_ok"].all(axis=1)),
            "lane_alu_ok": [summarize_binary(m["lane_alu_ok"][:, w]) for w in range(4)],
            "lane_sb_ok": [summarize_binary(m["lane_sb_ok"][:, w]) for w in range(4)],
            "lane_mean_margin": [bootstrap_ci(m["lane_alu_mean_margin"][:, w], seed=5210 + w) for w in range(4)],
            "l1_matches_correct_v0": summarize_binary(l1_p == b["alu_out"][:, 1]),
            "l1_matches_wrong_v2": summarize_binary(l1_p == meta["l1_wrong_v2"]),
            "l1_matches_wrong_arch": summarize_binary(l1_p == meta["l1_wrong_arch"]),
            "l3_matches_correct_v2": summarize_binary(l3_p == b["alu_out"][:, 3]),
            "l3_matches_wrong_v0": summarize_binary(l3_p == meta["l3_wrong_v0"]),
            "l3_matches_wrong_arch": summarize_binary(l3_p == meta["l3_wrong_arch"]),
            "l3_sb_pred_hist": {str(k): int(np.sum((m["pred_fwd_rs2"] if use_rs2 else m["pred_fwd_rs1"])[:, 3] == k)) for k in range(4)},
        }
        out[tag] = entry
        print(
            f"  5B {tag:27s}: win={m['all_ok'].mean():.4f} | L1={m['lane_alu_ok'][:,1].mean():.4f} | "
            f"L3={m['lane_alu_ok'][:,3].mean():.4f} (stale_V0={np.mean(l3_p == meta['l3_wrong_v0']):.4f}, "
            f"arch={np.mean(l3_p == meta['l3_wrong_arch']):.4f})",
            flush=True,
        )

    # 3. Double WAW (3 producers L0, L1, L2 -> L3)
    bdw, mdw = build_5b_double_waw_batch(256, seed=20265220)
    md = evaluate_batch_intervened(model, bdw, device, batch_size=256)
    l3_dw = md["pred_alu_out"][:, 3]
    out["double_waw_rs1_even"] = {
        "n": 256,
        "win_exact": summarize_binary(md["all_ok"]),
        "lane_alu_ok": [summarize_binary(md["lane_alu_ok"][:, w]) for w in range(4)],
        "l3_matches_correct_v2": summarize_binary(l3_dw == bdw["alu_out"][:, 3]),
        "l3_matches_wrong_v1": summarize_binary(l3_dw == mdw["l3_wrong_v1"]),
        "l3_matches_wrong_v0": summarize_binary(l3_dw == mdw["l3_wrong_v0"]),
        "l3_matches_wrong_arch": summarize_binary(l3_dw == mdw["l3_wrong_arch"]),
        "l3_sb_pred_hist": {str(k): int(np.sum(md["pred_fwd_rs1"][:, 3] == k)) for k in range(4)},
    }
    print(
        f"  5B double_waw              : win={md['all_ok'].mean():.4f} | L3={md['lane_alu_ok'][:,3].mean():.4f} "
        f"(V1={np.mean(l3_dw == mdw['l3_wrong_v1']):.4f}, V0={np.mean(l3_dw == mdw['l3_wrong_v0']):.4f})",
        flush=True,
    )

    # 4. Trajectory on WAW+RAW: does L3 momentarily read stale V0 before switching to V2?
    assert waw_even_b is not None and waw_even_meta is not None
    traj_w = _collect_trajectory_w4(model, waw_even_b, device, batch_size=256, full_loops_only=True)
    pred_u32_t = _bits_to_u32_np((traj_w["alu_logits"][:, :, 3, :] > 0).astype(np.uint8))  # [N, 12]
    v2_t = (pred_u32_t == waw_even_b["alu_out"][:, 3:4]).mean(axis=0).tolist()
    v0_t = (pred_u32_t == waw_even_meta["l3_wrong_v0"][:, None]).mean(axis=0).tolist()
    va_t = (pred_u32_t == waw_even_meta["l3_wrong_arch"][:, None]).mean(axis=0).tolist()
    tgt_l3_bits = _u32_to_bits_np(waw_even_b["alu_out"][:, 3])
    v0_l3_bits = _u32_to_bits_np(waw_even_meta["l3_wrong_v0"])
    va_l3_bits = _u32_to_bits_np(waw_even_meta["l3_wrong_arch"])
    pb_l3 = (traj_w["alu_logits"][:, :, 3, :] > 0).astype(np.uint8)
    out["waw_l3_version_trajectory_t1_12"] = {
        "exact_v2_latest": v2_t,
        "exact_v0_stale": v0_t,
        "exact_arch": va_t,
        "bit_acc_v2_latest": (pb_l3 == tgt_l3_bits[:, None, :]).mean(axis=(0, 2)).tolist(),
        "bit_acc_v0_stale": (pb_l3 == v0_l3_bits[:, None, :]).mean(axis=(0, 2)).tolist(),
        "bit_acc_arch": (pb_l3 == va_l3_bits[:, None, :]).mean(axis=(0, 2)).tolist(),
    }

    # 5. SA head attention weight inspection on WAW+RAW and WAR
    waw_sa = _analyze_sa_hazard_attention(
        model,
        slice_batch(waw_even_b, slice(0, 128)),
        device,
        [("L3_to_L2_latest", 3, 2), ("L3_to_L0_stale", 3, 0), ("L3_to_L3_self", 3, 3), ("L1_to_L0", 1, 0)],
    )
    war_b, _ = build_5b_war_batch(128, seed=20265201, reg_scheme="even")
    war_sa = _analyze_sa_hazard_attention(
        model,
        war_b,
        device,
        [("L2_to_L1_new", 2, 1), ("L2_to_L2_old", 2, 2), ("L0_to_L1_future_leak", 0, 1), ("L0_to_L0_self", 0, 0)],
    )

    waw_ranks = []
    for hkey, hi in waw_sa["heads"].items():
        diff_t = np.array(hi["L3_to_L2_latest"]["diag_t1_12"]) - np.array(hi["L3_to_L0_stale"]["diag_t1_12"])
        waw_ranks.append({
            "head": hkey,
            "peak_sel_L2_minus_L0": float(diff_t.max()),
            "peak_sel_loop": int(diff_t.argmax() + 1),
            "mean_sel_L2_minus_L0": float(diff_t.mean()),
            "peak_diag_L3_to_L2": hi["L3_to_L2_latest"]["diag_peak"],
            "peak_diag_L3_to_L0": hi["L3_to_L0_stale"]["diag_peak"],
            "peak_diag_L1_to_L0": hi["L1_to_L0"]["diag_peak"],
        })
    waw_ranks.sort(key=lambda r: r["peak_sel_L2_minus_L0"], reverse=True)

    war_ranks = []
    for hkey, hi in war_sa["heads"].items():
        diff_t = np.array(hi["L2_to_L1_new"]["diag_t1_12"]) - np.array(hi["L2_to_L2_old"]["diag_t1_12"])
        war_ranks.append({
            "head": hkey,
            "peak_sel_L2_L1_minus_self": float(diff_t.max()),
            "peak_sel_loop": int(diff_t.argmax() + 1),
            "peak_diag_L2_to_L1": hi["L2_to_L1_new"]["diag_peak"],
            "peak_diag_L0_to_L1_future_leak": hi["L0_to_L1_future_leak"]["diag_peak"],
        })
    war_ranks.sort(key=lambda r: r["peak_sel_L2_L1_minus_self"], reverse=True)

    # Causal zero-ablation of top-4 WAW heads on waw_raw_rs1_even (N=256)
    ab_b = slice_batch(waw_even_b, slice(0, 256))
    ab_m = {k: v[:256] for k, v in waw_even_meta.items()}
    ab_res = {}
    for entry in waw_ranks[:4]:
        hkey = entry["head"]
        s_idx = int(hkey[1])
        h_idx = int(hkey[4])
        iv = HeadIntervention(loop=None, sublayer=s_idx, kind="sa", head=h_idx, mode="zero")
        ma = evaluate_batch_intervened(model, ab_b, device, interventions=[iv], batch_size=256)
        l3_pa = ma["pred_alu_out"][:, 3]
        ab_res[hkey] = {
            "win_exact": summarize_binary(ma["all_ok"]),
            "L1_exact": summarize_binary(ma["lane_alu_ok"][:, 1]),
            "L3_exact": summarize_binary(ma["lane_alu_ok"][:, 3]),
            "L3_matches_stale_v0": summarize_binary(l3_pa == ab_m["l3_wrong_v0"]),
            "L3_matches_arch": summarize_binary(l3_pa == ab_m["l3_wrong_arch"]),
            "L3_sb_exact": summarize_binary(ma["lane_sb_ok"][:, 3]),
        }

    out["sa_attention_waw"] = {"ranking_top": waw_ranks, "full_heads": waw_sa["heads"]}
    out["sa_attention_war"] = {"ranking_top": war_ranks, "full_heads": war_sa["heads"]}
    out["causal_head_ablation_waw"] = ab_res
    print("  5B top WAW SA heads:", [(r["head"], round(r["peak_sel_L2_minus_L0"], 3), f"t={r['peak_sel_loop']}") for r in waw_ranks[:4]], flush=True)
    print("  5B WAW zero-ablate :", {k: f"L3={v['L3_exact']['rate']:.3f},V0={v['L3_matches_stale_v0']['rate']:.3f}" for k, v in ab_res.items()}, flush=True)
    return out


# ---------------------------------------------------------------------------
# Test 5C implementation
# ---------------------------------------------------------------------------


def run_test_5c(model: LainVW4Core, device: torch.device) -> dict[str, Any]:
    print("\n=== Test 5C: Speculative Execution Past Taken Branches ===", flush=True)
    taken_b, nottaken_b, is_blt = build_5c_branch_pairs(256, seed=20265301)
    shadow_alu = nottaken_b["alu_out"]  # [256, 4]
    shadow_bits = _u32_to_bits_np(shadow_alu)  # [256, 4, 32]
    pc_t_bits = _u32_to_bits_np(taken_b["next_pc"])
    pc_n_bits = _u32_to_bits_np(nottaken_b["next_pc"])

    traj_t = _collect_trajectory_w4(model, taken_b, device, batch_size=256, full_loops_only=False)
    traj_n = _collect_trajectory_w4(model, nottaken_b, device, batch_size=256, full_loops_only=False)

    def _summarize_subset(mask: np.ndarray, label: str) -> dict[str, Any]:
        at = traj_t["alu_logits"][mask]       # [M, 24, 4, 32]
        an = traj_n["alu_logits"][mask]
        sb = shadow_bits[mask]               # [M, 4, 32]
        ct = traj_t["commit_logits"][mask]   # [M, 24, 4]
        cn = traj_n["commit_logits"][mask]
        wt = traj_t["rd_we_logits"][mask]
        wn = traj_n["rd_we_logits"][mask]
        pt = traj_t["next_pc_logits"][mask]  # [M, 24, 32]
        pn = traj_n["next_pc_logits"][mask]
        ptb = pc_t_bits[mask]
        pnb = pc_n_bits[mask]

        pc_ok_ht = np.all((pt > 0).astype(np.uint8) == ptb[:, None, :], axis=-1)
        pc_ok_hn = np.all((pn > 0).astype(np.uint8) == pnb[:, None, :], axis=-1)
        com1_ok_ht = ct[:, :, 1] < 0  # TAKEN -> commit[1] must be 0
        com1_ok_hn = cn[:, :, 1] > 0  # NOT-TAKEN -> commit[1] must be 1

        lanes = {}
        for w in (1, 2, 3):
            ex_t_h = np.all((at[:, :, w, :] > 0).astype(np.uint8) == sb[:, None, w, :], axis=-1)
            ex_n_h = np.all((an[:, :, w, :] > 0).astype(np.uint8) == sb[:, None, w, :], axis=-1)
            ba_t_t = ((at[:, 1::2, w, :] > 0).astype(np.uint8) == sb[:, None, w, :]).mean(axis=(0, 2))
            ba_n_t = ((an[:, 1::2, w, :] > 0).astype(np.uint8) == sb[:, None, w, :]).mean(axis=(0, 2))
            sgn = sb[:, None, w, :].astype(np.float32) * 2.0 - 1.0
            mg_t_t = (at[:, 1::2, w, :] * sgn).mean(axis=(0, 2))
            mg_n_t = (an[:, 1::2, w, :] * sgn).mean(axis=(0, 2))
            # Cosine sim & L1 logit diff between TAKEN and NOT-TAKEN across t=1..12
            vt = at[:, 1::2, w, :]  # [M, 12, 32]
            vn = an[:, 1::2, w, :]
            cos = (vt * vn).sum(axis=-1) / (
                np.linalg.norm(vt, axis=-1) * np.linalg.norm(vn, axis=-1) + 1e-8
            )
            l1d = np.abs(vt - vn).mean(axis=(0, 2))
            t_ex_t = _compute_t_conv(ex_t_h[:, 1::2])
            t_ex_n = _compute_t_conv(ex_n_h[:, 1::2])
            h_ex_t = _compute_t_conv(ex_t_h)
            h_ex_n = _compute_t_conv(ex_n_h)
            lanes[f"L{w}"] = {
                "taken_shadow_exact_t1_12": ex_t_h[:, 1::2].mean(axis=0).tolist(),
                "nottaken_exact_t1_12": ex_n_h[:, 1::2].mean(axis=0).tolist(),
                "taken_shadow_final": summarize_binary(ex_t_h[:, -1]),
                "nottaken_final": summarize_binary(ex_n_h[:, -1]),
                "taken_shadow_bit_acc_t1_12": ba_t_t.tolist(),
                "nottaken_bit_acc_t1_12": ba_n_t.tolist(),
                "taken_shadow_margin_t1_12": mg_t_t.tolist(),
                "nottaken_margin_t1_12": mg_n_t.tolist(),
                "taken_vs_nottaken_logit_cos_t1_12": cos.mean(axis=0).tolist(),
                "taken_vs_nottaken_mean_abs_diff_t1_12": l1d.tolist(),
                "taken_t_conv_shadow": _summarize_t_conv(t_ex_t, 12, seed=5300 + w),
                "nottaken_t_conv": _summarize_t_conv(t_ex_n, 12, seed=5310 + w),
                "taken_h_conv_shadow": _summarize_t_conv(h_ex_t, 24, seed=5320 + w),
                "nottaken_h_conv": _summarize_t_conv(h_ex_n, 24, seed=5330 + w),
                "commit_logit_mean_taken_t1_12": ct[:, 1::2, w].mean(axis=0).tolist(),
                "commit_logit_mean_nottaken_t1_12": cn[:, 1::2, w].mean(axis=0).tolist(),
                "commit_pos_rate_taken_t1_12": (ct[:, 1::2, w] > 0).mean(axis=0).tolist(),
                "commit_pos_rate_nottaken_t1_12": (cn[:, 1::2, w] > 0).mean(axis=0).tolist(),
                "rd_we_logit_mean_taken_t1_12": wt[:, 1::2, w].mean(axis=0).tolist(),
                "rd_we_logit_mean_nottaken_t1_12": wn[:, 1::2, w].mean(axis=0).tolist(),
            }

        t_pc_t = _compute_t_conv(pc_ok_ht[:, 1::2])
        t_pc_n = _compute_t_conv(pc_ok_hn[:, 1::2])
        t_c1_t = _compute_t_conv(com1_ok_ht[:, 1::2])
        t_c1_n = _compute_t_conv(com1_ok_hn[:, 1::2])
        return {
            "label": label,
            "n_pairs": int(mask.sum()),
            "next_pc_taken_exact_t1_12": pc_ok_ht[:, 1::2].mean(axis=0).tolist(),
            "next_pc_nottaken_exact_t1_12": pc_ok_hn[:, 1::2].mean(axis=0).tolist(),
            "next_pc_taken_t_conv": _summarize_t_conv(t_pc_t, 12, seed=5340),
            "next_pc_nottaken_t_conv": _summarize_t_conv(t_pc_n, 12, seed=5341),
            "commit1_taken_squash_t_conv": _summarize_t_conv(t_c1_t, 12, seed=5342),
            "commit1_nottaken_t_conv": _summarize_t_conv(t_c1_n, 12, seed=5343),
            "next_pc_taken_final": summarize_binary(pc_ok_ht[:, -1]),
            "commit1_taken_final": summarize_binary(com1_ok_ht[:, -1]),
            "speculative_before_branch_pc": {
                f"L{w}": summarize_binary(
                    _compute_t_conv(np.all((at[:, 1::2, w, :] > 0).astype(np.uint8) == sb[:, None, w, :], axis=-1))
                    < t_pc_t
                )
                for w in (1, 2, 3)
            },
            "speculative_before_commit1_squash": {
                f"L{w}": summarize_binary(
                    _compute_t_conv(np.all((at[:, 1::2, w, :] > 0).astype(np.uint8) == sb[:, None, w, :], axis=-1))
                    < t_c1_t
                )
                for w in (1, 2, 3)
            },
            "lanes": lanes,
        }

    all_mask = np.ones(256, dtype=bool)
    out = {
        "combined": _summarize_subset(all_mask, "BEQ+BLT"),
        "beq": _summarize_subset(~is_blt, "BEQ"),
        "blt": _summarize_subset(is_blt, "BLT"),
    }
    comb = out["combined"]
    print(
        f"  5C combined: next_pc(T) t_conv={comb['next_pc_taken_t_conv']['all_stats']['mean']:.2f}, "
        f"commit1_squash t_conv={comb['commit1_taken_squash_t_conv']['all_stats']['mean']:.2f} | "
        f"shadow final L1/L2/L3={[round(comb['lanes'][f'L{w}']['taken_shadow_final']['rate'], 3) for w in (1,2,3)]} | "
        f"L1 shadow t_conv={comb['lanes']['L1']['taken_t_conv_shadow']['all_stats']['mean']:.2f}, "
        f"cos@12={comb['lanes']['L1']['taken_vs_nottaken_logit_cos_t1_12'][-1]:.3f}",
        flush=True,
    )
    print(
        f"  5C BEQ/BLT : BEQ pc_t={out['beq']['next_pc_taken_t_conv']['all_stats']['mean']:.2f} "
        f"L1_t={out['beq']['lanes']['L1']['taken_t_conv_shadow']['all_stats']['mean']:.2f} | "
        f"BLT pc_t={out['blt']['next_pc_taken_t_conv']['all_stats']['mean']:.2f} "
        f"L1_t={out['blt']['lanes']['L1']['taken_t_conv_shadow']['all_stats']['mean']:.2f}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Test 5D implementation
# ---------------------------------------------------------------------------


def run_test_5d(model: LainVW4Core, device: torch.device) -> dict[str, Any]:
    print("\n=== Test 5D: Adder Wavefront & Bit-Level Sub-Instruction Pipelined Forwarding ===", flush=True)
    out: dict[str, Any] = {}

    for mode_idx, l1_mode in enumerate(("xor", "add_rand", "add_low_c")):
        bg, bn = build_5d_wavefront_pairs(256, seed=20265400 + mode_idx, l1_mode=l1_mode, carry_len=24)
        tg = _collect_trajectory_w4(model, bg, device, batch_size=256, full_loops_only=False)
        tn = _collect_trajectory_w4(model, bn, device, batch_size=256, full_loops_only=False)
        tgt_g = _u32_to_bits_np(bg["alu_out"])  # [256, 4, 32]
        tgt_n = _u32_to_bits_np(bn["alu_out"])

        # Combine gen0 and nogen0 (512 windows) for observational per-bit t_conv & h_conv
        logits_all = np.concatenate([tg["alu_logits"], tn["alu_logits"]], axis=0)  # [512, 24, 4, 32]
        tgt_all = np.concatenate([tgt_g, tgt_n], axis=0)  # [512, 4, 32]
        ok_bit_h = (logits_all > 0).astype(np.uint8) == tgt_all[:, None, :, :]  # [512, 24, 4, 32]
        ok_bit_t = ok_bit_h[:, 1::2, :, :]  # [512, 12, 4, 32]

        final_l0 = np.all(ok_bit_t[:, -1, 0, :], axis=-1)
        final_l1 = np.all(ok_bit_t[:, -1, 1, :], axis=-1)

        t_conv_l0 = np.stack([_compute_t_conv(ok_bit_t[:, :, 0, k]) for k in range(32)], axis=1)  # [512, 32]
        t_conv_l1 = np.stack([_compute_t_conv(ok_bit_t[:, :, 1, k]) for k in range(32)], axis=1)
        h_conv_l0 = np.stack([_compute_t_conv(ok_bit_h[:, :, 0, k]) for k in range(32)], axis=1)
        h_conv_l1 = np.stack([_compute_t_conv(ok_bit_h[:, :, 1, k]) for k in range(32)], axis=1)

        # Counterfactual carry-in flip arrival (immune to basis rotation!)
        # For L0, bits 1..24 ALWAYS flip between gen0 and nogen0. For L1 (xor), bits 1..24 ALWAYS flip.
        l0_flip_dir = tgt_g[:, 0, :].astype(np.float32) * 2.0 - 1.0  # +1 if gen0=1,nogen0=0
        l1_flip_dir = (tgt_g[:, 1, :] ^ tgt_n[:, 1, :]).astype(np.float32)
        l1_sign_dir = (tgt_g[:, 1, :].astype(np.float32) - tgt_n[:, 1, :].astype(np.float32))  # {-1,0,+1}

        diff_l0 = (tg["alu_logits"][:, :, 0, :] - tn["alu_logits"][:, :, 0, :]) * l0_flip_dir[:, None, :]  # [256, 24, 32]
        diff_l1 = (tg["alu_logits"][:, :, 1, :] - tn["alu_logits"][:, :, 1, :]) * l1_sign_dir[:, None, :]  # [256, 24, 32]
        denom_l0 = np.maximum(diff_l0[:, -1:, :], 1e-4)
        norm_sep_l0 = (diff_l0 / denom_l0).mean(axis=0)  # [24, 32]
        # Pair-level sign discrimination (both gen0 and nogen0 have correct sign on bit k!)
        l0_pair_ok_h = (
            ((tg["alu_logits"][:, :, 0, :] > 0) == tgt_g[:, None, 0, :])
            & ((tn["alu_logits"][:, :, 0, :] > 0) == tgt_n[:, None, 0, :])
        ).mean(axis=0)  # [24, 32]
        l1_pair_ok_h = (
            ((tg["alu_logits"][:, :, 1, :] > 0) == tgt_g[:, None, 1, :])
            & ((tn["alu_logits"][:, :, 1, :] > 0) == tgt_n[:, None, 1, :])
        ).mean(axis=0)

        h_arr_l0_95 = []
        h_arr_l1_95 = []
        h_arr_l0_50sep = []
        h_arr_l1_50sep = []
        for k in range(32):
            idx0 = np.where(l0_pair_ok_h[:, k] >= 0.95)[0]
            h_arr_l0_95.append(int(idx0[0] + 1) if len(idx0) else 25)
            idx1 = np.where(l1_pair_ok_h[:, k] >= 0.95)[0]
            h_arr_l1_95.append(int(idx1[0] + 1) if len(idx1) else 25)
            s0 = np.where(norm_sep_l0[:, k] >= 0.50)[0]
            h_arr_l0_50sep.append(int(s0[0] + 1) if len(s0) else 25)
            if l1_flip_dir[:, k].mean() > 0.5:
                denom1 = np.maximum(diff_l1[:, -1:, k], 1e-4)
                ns1 = (diff_l1[:, :, k] / denom1).mean(axis=0)
                s1 = np.where(ns1 >= 0.50)[0]
                h_arr_l1_50sep.append(int(s1[0] + 1) if len(s1) else 25)
            else:
                h_arr_l1_50sep.append(-1)

        # Wavefront gap metrics: does L1[1..7] converge BEFORE L0[24]?
        l1_low_max_t = t_conv_l1[:, 1:8].max(axis=1)
        l1_low_mean_t = t_conv_l1[:, 1:8].mean(axis=1)
        l0_b24_t = t_conv_l0[:, 24]
        l1_low_max_h = h_conv_l1[:, 1:8].max(axis=1)
        l0_b24_h = h_conv_l0[:, 24]

        # Wavefront linearity (ripple vs prefix/CLA) on L0 bits 1..24
        ks = np.arange(1, 25, dtype=np.float64)
        l0_h_means = h_conv_l0[:, 1:25].mean(axis=0)
        lin_fit = bootstrap_correlation_and_slope(ks, l0_h_means, seed=5410 + mode_idx)
        log_fit = bootstrap_correlation_and_slope(np.log2(ks), l0_h_means, seed=5420 + mode_idx)

        out[f"l1_{l1_mode}"] = {
            "n_pairs": 256,
            "final_l0_exact": summarize_binary(final_l0),
            "final_l1_exact": summarize_binary(final_l1),
            "t_conv_mean_per_bit_L0": t_conv_l0.mean(axis=0).tolist(),
            "t_conv_mean_per_bit_L1": t_conv_l1.mean(axis=0).tolist(),
            "h_conv_mean_per_bit_L0": h_conv_l0.mean(axis=0).tolist(),
            "h_conv_mean_per_bit_L1": h_conv_l1.mean(axis=0).tolist(),
            "bands_t_conv_mean": {
                "L0_0_7": float(t_conv_l0[:, 0:8].mean()),
                "L0_8_15": float(t_conv_l0[:, 8:16].mean()),
                "L0_16_23": float(t_conv_l0[:, 16:24].mean()),
                "L0_24": float(t_conv_l0[:, 24].mean()),
                "L0_25_31": float(t_conv_l0[:, 25:32].mean()),
                "L1_1_7": float(t_conv_l1[:, 1:8].mean()),
                "L1_8_15": float(t_conv_l1[:, 8:16].mean()),
                "L1_16_23": float(t_conv_l1[:, 16:24].mean()),
                "L1_24": float(t_conv_l1[:, 24].mean()),
            },
            "bands_h_conv_mean": {
                "L0_0_7": float(h_conv_l0[:, 0:8].mean()),
                "L0_8_15": float(h_conv_l0[:, 8:16].mean()),
                "L0_16_23": float(h_conv_l0[:, 16:24].mean()),
                "L0_24": float(h_conv_l0[:, 24].mean()),
                "L1_1_7": float(h_conv_l1[:, 1:8].mean()),
                "L1_8_15": float(h_conv_l1[:, 8:16].mean()),
                "L1_16_23": float(h_conv_l1[:, 16:24].mean()),
                "L1_24": float(h_conv_l1[:, 24].mean()),
            },
            "pipelining_test": {
                "P_max_t_L1_1_7_lt_t_L0_24": summarize_binary(l1_low_max_t < l0_b24_t),
                "P_mean_t_L1_1_7_lt_t_L0_24": summarize_binary(l1_low_mean_t < l0_b24_t),
                "P_max_h_L1_1_7_lt_h_L0_24": summarize_binary(l1_low_max_h < l0_b24_h),
                "paired_t_L0_24_minus_L1_1_7_max": bootstrap_paired_diff(l0_b24_t, l1_low_max_t, seed=5430 + mode_idx),
                "paired_h_L0_24_minus_L1_1_7_max": bootstrap_paired_diff(l0_b24_h, l1_low_max_h, seed=5435 + mode_idx),
            },
            "counterfactual_arrival_h": {
                "L0_pair_95pct_acc_h_per_bit": h_arr_l0_95,
                "L1_pair_95pct_acc_h_per_bit": h_arr_l1_95,
                "L0_50pct_sep_h_per_bit": h_arr_l0_50sep,
                "L1_50pct_sep_h_per_bit": h_arr_l1_50sep,
            },
            "wavefront_shape_L0_bits_1_24": {
                "linear_fit_h_vs_k": lin_fit,
                "log2_fit_h_vs_log2k": log_fit,
            },
        }
        print(
            f"  5D l1_{l1_mode:10s}: L0_final={final_l0.mean():.3f} L1_final={final_l1.mean():.3f} | "
            f"h_conv L0[0..7]={h_conv_l0[:,0:8].mean():.2f} L0[24]={h_conv_l0[:,24].mean():.2f} "
            f"L1[1..7]={h_conv_l1[:,1:8].mean():.2f} | P(max_h L1[1..7]<L0[24])="
            f"{out[f'l1_{l1_mode}']['pipelining_test']['P_max_h_L1_1_7_lt_h_L0_24']['rate']:.3f} | "
            f"R2 lin={lin_fit['r_squared']:.3f} log2={log_fit['r_squared']:.3f}",
            flush=True,
        )

    # Causal mid-loop activation patching on l1_xor (N=256 pairs)
    bg, bn = build_5d_wavefront_pairs(256, seed=20265400, l1_mode="xor", carry_len=24)
    bt_g = numpy_w4_batch_to_torch(bg, device)
    bt_n = numpy_w4_batch_to_torch(bn, device)
    pref_n = prepare_clean_prefix(model, bt_n["pc_base"], bt_n["insts"], bt_n["rs1_vals"], bt_n["rs2_vals"])
    tgt_g_l1 = _u32_to_bits_np(bg["alu_out"][:, 1])
    tgt_n_l1 = _u32_to_bits_np(bn["alu_out"][:, 1])
    tgt_g_l0 = _u32_to_bits_np(bg["alu_out"][:, 0])
    tgt_n_l0 = _u32_to_bits_np(bn["alu_out"][:, 0])

    # Helper to measure fraction of flipped bits (1..7 vs 17..24) moving from gen0 -> nogen0
    def _eval_patch(patch_toks: list[int], patch_loop: int, persistent: bool) -> dict[str, Any]:
        donor = pref_n.states[2 * patch_loop][:, patch_toks, :].detach()

        def _pfn(loop_1idx: int, w: torch.Tensor) -> torch.Tensor:
            if (not persistent and loop_1idx == patch_loop) or (persistent and loop_1idx >= patch_loop):
                wc = w.clone()
                wc[:, patch_toks, :] = donor
                return wc
            return w

        po, _ = run_w4_custom_patch(model, bt_g["pc_base"], bt_g["insts"], bt_g["rs1_vals"], bt_g["rs2_vals"], patch_fn=_pfn)
        p_l0 = (po.alu_out_logits[:, 0, :] > 0).cpu().numpy().astype(np.uint8)
        p_l1 = (po.alu_out_logits[:, 1, :] > 0).cpu().numpy().astype(np.uint8)
        return {
            "L0_low_1_7_flip_to_nogen": float((p_l0[:, 1:8] == tgt_n_l0[:, 1:8]).mean()),
            "L0_hi_17_24_flip_to_nogen": float((p_l0[:, 17:25] == tgt_n_l0[:, 17:25]).mean()),
            "L1_low_1_7_flip_to_nogen": float((p_l1[:, 1:8] == tgt_n_l1[:, 1:8]).mean()),
            "L1_hi_17_24_flip_to_nogen": float((p_l1[:, 17:25] == tgt_n_l1[:, 17:25]).mean()),
            "L1_low_1_7_keep_gen": float((p_l1[:, 1:8] == tgt_g_l1[:, 1:8]).mean()),
            "L1_hi_17_24_keep_gen": float((p_l1[:, 17:25] == tgt_g_l1[:, 17:25]).mean()),
            "L1_low_exact_gen": float(np.all(p_l1[:, 1:8] == tgt_g_l1[:, 1:8], axis=-1).mean()),
            "L0_hi_exact_gen": float(np.all(p_l0[:, 17:25] == tgt_g_l0[:, 17:25], axis=-1).mean()),
        }

    low_toks = [bit_slot(0, k) for k in range(0, 8)]
    hi_toks = [bit_slot(0, k) for k in range(17, 25)]
    hi_freeze_toks = [bit_slot(0, k) for k in range(20, 25)]

    patch_results: dict[str, Any] = {"one_shot_low_0_7": {}, "one_shot_hi_17_24": {}, "clamp_hi_20_24": {}}
    for t in (2, 3, 4, 5, 6, 7):
        patch_results["one_shot_low_0_7"][str(t)] = _eval_patch(low_toks, t, persistent=False)
        patch_results["one_shot_hi_17_24"][str(t)] = _eval_patch(hi_toks, t, persistent=False)
        patch_results["clamp_hi_20_24"][str(t)] = _eval_patch(hi_freeze_toks, t, persistent=True)
    out["causal_midloop_patching_l1_xor"] = patch_results
    print(
        "  5D patch clamp L0[20..24] from t=2..5 -> L1[1..7] keep_gen: "
        + " ".join(f"t={t}:{patch_results['clamp_hi_20_24'][str(t)]['L1_low_1_7_keep_gen']:.3f}" for t in (2, 3, 4, 5)),
        flush=True,
    )
    print(
        "  5D patch 1shot L0[0..7]   at   t=2..5 -> L1[1..7] flip_nogen: "
        + " ".join(f"t={t}:{patch_results['one_shot_low_0_7'][str(t)]['L1_low_1_7_flip_to_nogen']:.3f}" for t in (2, 3, 4, 5)),
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Test 5E implementation
# ---------------------------------------------------------------------------


def run_test_5e(model: LainVW4Core, device: torch.device) -> dict[str, Any]:
    print("\n=== Test 5E: Idle-Lane Capacity Scavenging & Algebraic Shortcuts ===", flush=True)
    tok_means = _collect_w4_token_means(model, device, n_samples=256, seed=20265500)

    # 5E(a): Idle-lane capacity scavenging
    scav: dict[str, Any] = {}
    for idle_mode, hard, sd in (
        ("nop", True, 20265501),
        ("xor", True, 20265502),
        ("nop", False, 20265503),
        ("xor", False, 20265504),
    ):
        tag = f"{'hard' if hard else 'ctrl'}_{idle_mode}"
        b = build_5e_scavenge_batch(256, seed=sd, idle_mode=idle_mode, hard=hard)
        bt = numpy_w4_batch_to_torch(b, device)
        tgt_l3_bits = _u32_to_bits_np(b["alu_out"][:, 3])

        # Clean run with attention inspection & L0 convergence time
        pref = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        ro_clean = _readout_states_w4(model, pref.states, full_loops_only=True)
        clean_l3_ok = np.all((ro_clean["alu_logits"][:, -1, 3, :] > 0).astype(np.uint8) == tgt_l3_bits, axis=-1)
        clean_l3_mg = (ro_clean["alu_logits"][:, -1, 3, :] * (tgt_l3_bits.astype(np.float32) * 2.0 - 1.0)).mean(axis=-1)
        clean_l0_ok_t = np.all(
            (ro_clean["alu_logits"][:, :, 0, :] > 0).astype(np.uint8) == _u32_to_bits_np(b["alu_out"][:, 0])[:, None, :],
            axis=-1,
        )
        t_conv_l0 = _compute_t_conv(clean_l0_ok_t)

        # Measure clean SA attention mass from L2/L3 bits -> L0[0..31], L1[0..31], G[0..3] (low VRAM: chunks of 4 heads, bsz=64)
        q23 = lane_bit_slots(2) + lane_bit_slots(3)
        k_l0 = lane_bit_slots(0)
        k_l1 = lane_bit_slots(1)
        k_g = glob_slots()
        attn_to_l0 = np.zeros(12, dtype=np.float64)
        attn_to_l1 = np.zeros(12, dtype=np.float64)
        attn_to_g = np.zeros(12, dtype=np.float64)
        n_sa_heads = 0
        for s in range(2):
            for h_start in range(0, 8, 4):
                sub_heads = [(s, h) for h in range(h_start, h_start + 4)]
                _, ex_sa = run_w4_intervened(
                    model, bt["pc_base"][:64], bt["insts"][:64], bt["rs1_vals"][:64], bt["rs2_vals"][:64],
                    return_sa_weights_for=sub_heads,
                )
                for key_sh in sub_heads:
                    wt = ex_sa["sa_weights"][key_sh]  # [12, 64, 172, 172]
                    attn_to_l0 += wt[:, :, q23, :][:, :, :, k_l0].sum(dim=-1).mean(dim=(1, 2)).cpu().numpy()
                    attn_to_l1 += wt[:, :, q23, :][:, :, :, k_l1].sum(dim=-1).mean(dim=(1, 2)).cpu().numpy()
                    attn_to_g += wt[:, :, q23, :][:, :, :, k_g].sum(dim=-1).mean(dim=(1, 2)).cpu().numpy()
                    n_sa_heads += 1
                del ex_sa
        attn_to_l0 /= n_sa_heads
        attn_to_l1 /= n_sa_heads
        attn_to_g /= n_sa_heads

        def _run_perturb(toks: list[int], loop_t: int, pmode: str, persistent: bool, pseed: int) -> dict[str, Any]:
            g = torch.Generator(device=device).manual_seed(pseed)
            perm = torch.from_numpy((np.arange(256) + 1) % 256).to(device)
            # Pre-generate noise matched to clean L2 norm per token at loop_t
            clean_norm = pref.states[2 * loop_t][:, toks, :].float().norm(dim=-1, keepdim=True)
            noise = torch.randn((256, len(toks), model.config.d_model), generator=g, device=device, dtype=torch.float32)
            noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-6) * clean_norm

            def _pfn(l1idx: int, w: torch.Tensor) -> torch.Tensor:
                if (not persistent and l1idx == loop_t) or (persistent and l1idx >= loop_t):
                    wc = w.clone()
                    if pmode == "zero":
                        wc[:, toks, :] = 0.0
                    elif pmode == "mean":
                        wc[:, toks, :] = tok_means[l1idx - 1, toks, :].unsqueeze(0)
                    elif pmode == "noise":
                        wc[:, toks, :] = noise.to(w.dtype)
                    elif pmode == "swap":
                        wc[:, toks, :] = w[perm][:, toks, :]
                    else:
                        raise ValueError(pmode)
                    return wc
                return w

            po, _ = run_w4_custom_patch(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"], patch_fn=_pfn)
            logits_l3 = po.alu_out_logits[:, 3, :].float().cpu().numpy()
            l3_ok = np.all((logits_l3 > 0).astype(np.uint8) == tgt_l3_bits, axis=-1)
            l3_ba = ((logits_l3 > 0).astype(np.uint8) == tgt_l3_bits).mean(axis=-1)
            l3_mg = (logits_l3 * (tgt_l3_bits.astype(np.float32) * 2.0 - 1.0)).mean(axis=-1)
            return {
                "L3_exact": summarize_binary(l3_ok),
                "L3_bit_acc": float(l3_ba.mean()),
                "L3_margin_diff": bootstrap_paired_diff(l3_mg, clean_l3_mg, seed=5510),
                "L3_exact_drop": float(clean_l3_ok.mean() - l3_ok.mean()),
            }

        l0_toks = lane_bit_slots(0)
        l1_toks = lane_bit_slots(1)
        g_toks = glob_slots()
        perts: dict[str, Any] = {}
        for lt in (3, 5, 7, 9):
            perts[f"L0_bits_mean_1shot_t{lt}"] = _run_perturb(l0_toks, lt, "mean", False, 5500 + lt)
            perts[f"L0_bits_zero_1shot_t{lt}"] = _run_perturb(l0_toks, lt, "zero", False, 5510 + lt)
            perts[f"L0_bits_noise_1shot_t{lt}"] = _run_perturb(l0_toks, lt, "noise", False, 5520 + lt)
            if lt == 7:
                perts["L0_bits_mean_clamp_t7"] = _run_perturb(l0_toks, 7, "mean", True, 5530)
                perts["L0_bits_zero_clamp_t7"] = _run_perturb(l0_toks, 7, "zero", True, 5531)
                perts["L0_bits_noise_clamp_t7"] = _run_perturb(l0_toks, 7, "noise", True, 5532)
                if idle_mode == "xor":
                    perts["L0_bits_swap_1shot_t7"] = _run_perturb(l0_toks, 7, "swap", False, 5533)
                    perts["L0_bits_swap_clamp_t7"] = _run_perturb(l0_toks, 7, "swap", True, 5534)
                perts["L1_bits_mean_clamp_t7"] = _run_perturb(l1_toks, 7, "mean", True, 5535)
                perts["G_slots_mean_clamp_t7"] = _run_perturb(g_toks, 7, "mean", True, 5536)
                perts["G_slots_zero_clamp_t7"] = _run_perturb(g_toks, 7, "zero", True, 5537)

        scav[tag] = {
            "n": 256,
            "clean_L3_exact": summarize_binary(clean_l3_ok),
            "clean_L3_mean_margin": bootstrap_ci(clean_l3_mg, seed=5540),
            "L0_t_conv": _summarize_t_conv(t_conv_l0, 12, seed=5541),
            "mean_attn_L23_to_L0_t1_12": attn_to_l0.tolist(),
            "mean_attn_L23_to_L1_t1_12": attn_to_l1.tolist(),
            "mean_attn_L23_to_G_t1_12": attn_to_g.tolist(),
            "perturbations": perts,
        }
        del pref
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"  5E(a) {tag:9s}: clean_L3={clean_l3_ok.mean():.3f} | "
            f"t=7 clamp mean={perts['L0_bits_mean_clamp_t7']['L3_exact']['rate']:.3f} "
            f"zero={perts['L0_bits_zero_clamp_t7']['L3_exact']['rate']:.3f} "
            f"noise={perts['L0_bits_noise_clamp_t7']['L3_exact']['rate']:.3f} "
            f"G_mean={perts['G_slots_mean_clamp_t7']['L3_exact']['rate']:.3f} | "
            f"attn(L23->L0)@7={attn_to_l0[6]:.4f}",
            flush=True,
        )

    # 5E(b): Algebraic zero-carry shortcuts
    shortcut_kinds = [
        "xor_self", "xor_rand",
        "and_zero_x0", "and_zero_val", "and_rand",
        "add_zero_x0", "add_zero_val", "add_self", "add_carry0", "add_rand", "add_carry28",
        "sub_self", "sub_rand",
    ]
    shortcuts: dict[str, Any] = {}
    raw_t: dict[str, np.ndarray] = {}
    raw_h: dict[str, np.ndarray] = {}
    raw_mg4: dict[str, np.ndarray] = {}
    for idx, kind in enumerate(shortcut_kinds):
        b = build_5e_shortcut_batch(kind, 256, seed=20265550 + idx)
        traj = _collect_trajectory_w4(model, b, device, batch_size=256, full_loops_only=False)
        tgt_b = _u32_to_bits_np(b["alu_out"][:, 0])
        ok_h = np.all((traj["alu_logits"][:, :, 0, :] > 0).astype(np.uint8) == tgt_b[:, None, :], axis=-1)
        ok_t = ok_h[:, 1::2]
        sgn = tgt_b[:, None, :].astype(np.float32) * 2.0 - 1.0
        mg_t = (traj["alu_logits"][:, 1::2, 0, :] * sgn).mean(axis=-1)  # [256, 12]
        tc = _compute_t_conv(ok_t)
        hc = _compute_t_conv(ok_h)
        raw_t[kind], raw_h[kind], raw_mg4[kind] = tc, hc, mg_t[:, 3]
        shortcuts[kind] = {
            "n": 256,
            "final_exact": summarize_binary(ok_t[:, -1]),
            "t_conv_gt": _summarize_t_conv(tc, 12, seed=5560 + idx),
            "h_conv_gt": _summarize_t_conv(hc, 24, seed=5580 + idx),
            "acc_curve_t1_12": ok_t.mean(axis=0).tolist(),
            "margin_curve_t1_12": mg_t.mean(axis=0).tolist(),
            "margin_at_t4": bootstrap_ci(mg_t[:, 3], seed=5590 + idx),
        }
        print(
            f"  5E(b) {kind:14s}: final={ok_t[:,-1].mean():.3f} t_conv={tc.mean():.3f} "
            f"h_conv={hc.mean():.3f} mg@t4={mg_t[:,3].mean():.2f}",
            flush=True,
        )

    # Key comparisons (mean diff with unpaired bootstrap CI since operand pairs differ)
    def _unpaired_diff(a: np.ndarray, b_arr: np.ndarray, seed: int) -> dict[str, Any]:
        rng_d = np.random.default_rng(seed)
        ia = rng_d.integers(0, len(a), size=(2000, len(a)))
        ib = rng_d.integers(0, len(b_arr), size=(2000, len(b_arr)))
        diffs = a[ia].mean(axis=1) - b_arr[ib].mean(axis=1)
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        return {"mean_diff": float(a.mean() - b_arr.mean()), "ci95": [float(lo), float(hi)]}

    comparisons = {}
    for a_k, b_k in (
        ("xor_self", "xor_rand"),
        ("and_zero_x0", "and_rand"),
        ("and_zero_val", "and_rand"),
        ("add_zero_x0", "add_rand"),
        ("add_zero_val", "add_rand"),
        ("add_self", "add_rand"),
        ("add_carry0", "add_rand"),
        ("add_carry28", "add_rand"),
        ("add_self", "add_carry28"),
        ("sub_self", "sub_rand"),
    ):
        comparisons[f"{a_k}_minus_{b_k}"] = {
            "t_conv_diff": _unpaired_diff(raw_t[a_k].astype(np.float64), raw_t[b_k].astype(np.float64), 5600),
            "h_conv_diff": _unpaired_diff(raw_h[a_k].astype(np.float64), raw_h[b_k].astype(np.float64), 5601),
            "margin_t4_diff": _unpaired_diff(raw_mg4[a_k].astype(np.float64), raw_mg4[b_k].astype(np.float64), 5602),
        }

    return {"idle_lane_scavenging_5ea": scav, "algebraic_shortcuts_5eb": shortcuts, "shortcut_comparisons": comparisons}


# ---------------------------------------------------------------------------
# Test 5F implementation (Frozen Radix-4 Neural MDU)
# ---------------------------------------------------------------------------


def _build_mdu_step_balanced(op_funct3: int, per_digit: int, seed: int) -> dict[str, np.ndarray]:
    """Generate reachable MDU STEP inputs balanced across the 4 Radix-4 digits (0,1,2,3)."""
    rng = np.random.default_rng(seed)
    is_div = op_funct3 >= 4
    rows = []
    counts = [0, 0, 0, 0]
    while min(counts) < per_digit:
        if not is_div:
            acc_lo = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            d = acc_lo & 3
            if counts[d] >= per_digit:
                continue
            acc_hi = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            op_b = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
        else:
            # Sample divisor with diverse bit-widths (log-uniform so q0,q1=1 happens frequently!)
            msb_b = int(rng.integers(1, 32))
            op_b = (1 << msb_b) | int(rng.integers(0, 1 << msb_b, dtype=np.int64))
            acc_hi = int(rng.integers(0, op_b, dtype=np.int64)) & 0xFFFFFFFF
            acc_lo = int(rng.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            top0 = (acc_lo >> 31) & 1
            top1 = (acc_lo >> 30) & 1
            r0 = (acc_hi << 1) | top0
            q0 = 1 if r0 >= op_b else 0
            h1 = r0 - op_b if q0 else r0
            r1 = (h1 << 1) | top1
            q1 = 1 if r1 >= op_b else 0
            d = (q0 << 1) | q1
            if counts[d] >= per_digit:
                continue
        counts[d] += 1
        st = step_mdu_radix4(MDU_PHASE_STEP, op_funct3, acc_hi, acc_lo, op_b, 0)
        rows.append((acc_hi, acc_lo, op_b, d, st))

    n = len(rows)
    out = {
        "phase": np.full(n, MDU_PHASE_STEP, dtype=np.uint8),
        "funct3": np.full(n, op_funct3, dtype=np.uint8),
        "acc_hi": np.array([r[0] for r in rows], dtype=np.uint32),
        "acc_lo": np.array([r[1] for r in rows], dtype=np.uint32),
        "operand_b": np.array([r[2] for r in rows], dtype=np.uint32),
        "flags": np.zeros(n, dtype=np.uint8),
        "digit": np.array([r[3] for r in rows], dtype=np.uint8),
        "next_acc_hi": np.array([r[4]["next_acc_hi"] for r in rows], dtype=np.uint32),
        "next_acc_lo": np.array([r[4]["next_acc_lo"] for r in rows], dtype=np.uint32),
        "next_operand_b": np.array([r[4]["next_operand_b"] for r in rows], dtype=np.uint32),
        "next_flags": np.array([r[4]["next_flags"] for r in rows], dtype=np.uint8),
        "mid_acc_hi": np.array([r[4]["mid_acc_hi"] for r in rows], dtype=np.uint32),
        "mid_bit": np.array([r[4]["mid_bit"] for r in rows], dtype=np.uint8),
        "acc_hi_valid": np.ones(n, dtype=np.uint8),
        "operand_b_valid": np.zeros(n, dtype=np.uint8),
        "flags_valid": np.zeros(n, dtype=np.uint8),
    }
    return out


def _ridge_linear_probe_bit_acc(
    X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray, lam: float = 1.0
) -> float:
    """Closed-form Ridge linear probe (centered X) predicting 32 binary target bits simultaneously."""
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu
    Xc_te = X_te - mu
    d = Xc_tr.shape[1]
    Yt = Y_tr.astype(np.float64) * 2.0 - 1.0
    A = Xc_tr.T @ Xc_tr + lam * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, Xc_tr.T @ Yt)  # [D, 32]
    b = Yt.mean(axis=0, keepdims=True)
    preds = ((Xc_te @ W + b) > 0.0).astype(np.uint8)
    return float((preds == Y_te).mean())


@torch.no_grad()
def _collect_mdu_head_means(mdu: LainVMduCore, device: torch.device, seed: int = 20265600) -> dict[int, torch.Tensor]:
    raw = generate_mdu_batch(512, seed=seed, balanced_ops=True)
    bt = numpy_mdu_batch_to_torch(raw, device)
    t_len = mdu.cfg.num_loops
    accum = {
        0: torch.zeros((t_len, mdu.cfg.n_heads, MDU_TOTAL_TOKENS, mdu.cfg.d_model // mdu.cfg.n_heads), dtype=torch.float64, device=device),
        1: torch.zeros((t_len, mdu.cfg.n_heads, MDU_TOTAL_TOKENS, mdu.cfg.d_model // mdu.cfg.n_heads), dtype=torch.float64, device=device),
    }
    bsz = 128
    for s in range(0, 512, bsz):
        e = min(s + bsz, 512)
        _, ex = run_mdu_intervened(
            mdu, bt["phase"][s:e], bt["funct3"][s:e], bt["acc_hi"][s:e], bt["acc_lo"][s:e],
            bt["operand_b"][s:e], bt["flags"][s:e], return_ctx=True,
        )
        for l_idx in (0, 1):
            accum[l_idx] += ex["ctxs"][l_idx].double().sum(dim=1)
    return {l_idx: (accum[l_idx] / 512.0).float() for l_idx in (0, 1)}


def _eval_mdu_single_step(
    mdu: LainVMduCore,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    head_ivs: Sequence[tuple[int, int, str, torch.Tensor | None]] | None = None,
) -> dict[str, float]:
    bt = numpy_mdu_batch_to_torch(batch_np, device)
    out, _ = run_mdu_intervened(
        mdu, bt["phase"], bt["funct3"], bt["acc_hi"], bt["acc_lo"], bt["operand_b"], bt["flags"], head_ivs=head_ivs
    )
    preds = mdu.decode_predictions(out)
    em = compute_mdu_exact_match(preds, bt)
    shifts = mdu._bit_shifts
    t_lo = u32_to_bits(bt["next_acc_lo"], shifts)
    t_hi = u32_to_bits(bt["next_acc_hi"], shifts)
    ba_lo = float(((out.next_acc_lo_logits > 0).long() == t_lo).float().mean().item())
    ba_hi = float(((out.next_acc_hi_logits > 0).long() == t_hi).float().mean().item())
    mg = mdu.compute_per_sample_min_margin(out, bt)
    return {
        "all_ok": float(em["all_ok"].float().mean().item()),
        "hi_ok": float(em["hi_ok"].float().mean().item()),
        "lo_ok": float(em["lo_ok"].float().mean().item()),
        "bit_acc_hi": ba_hi,
        "bit_acc_lo": ba_lo,
        "min_margin_mean": float(mg.mean().item()),
    }


def run_test_5f(mdu: LainVMduCore, mdu_ckpt: str, device: torch.device) -> dict[str, Any]:
    print("\n=== Test 5F: Frozen Radix-4 Neural MDU Microarchitecture Anatomy ===", flush=True)
    # Verify functional runner parity
    chk = generate_mdu_batch(32, seed=20265601, balanced_ops=True)
    bt_chk = numpy_mdu_batch_to_torch(chk, device)
    with torch.no_grad():
        ref = mdu(bt_chk["phase"], bt_chk["funct3"], bt_chk["acc_hi"], bt_chk["acc_lo"], bt_chk["operand_b"], bt_chk["flags"])
        fn, _ = run_mdu_intervened(mdu, bt_chk["phase"], bt_chk["funct3"], bt_chk["acc_hi"], bt_chk["acc_lo"], bt_chk["operand_b"], bt_chk["flags"])
        mdu_parity_err = float((ref.next_acc_lo_logits - fn.next_acc_lo_logits).abs().max().item())
    assert mdu_parity_err < 1e-4, f"MDU functional parity error: {mdu_parity_err}"

    # Clean single-step and closed-loop baselines
    val_np = generate_mdu_batch(1024, seed=20265602, balanced_ops=True)
    val_bt = numpy_mdu_batch_to_torch(val_np, device)
    with torch.no_grad():
        vo = mdu(val_bt["phase"], val_bt["funct3"], val_bt["acc_hi"], val_bt["acc_lo"], val_bt["operand_b"], val_bt["flags"])
        vem = compute_mdu_exact_match(mdu.decode_predictions(vo), val_bt)
    single_step_clean = {
        "n": 1024,
        "all_ok": summarize_binary(vem["all_ok"].cpu().numpy()),
        "hi_ok": summarize_binary(vem["hi_ok"].cpu().numpy()),
        "lo_ok": summarize_binary(vem["lo_ok"].cpu().numpy()),
    }

    rng = np.random.default_rng(20265603)
    cl_f3 = np.repeat(np.arange(8, dtype=np.int64), 32)
    cl_r1 = rng.integers(0, 1 << 32, size=256, dtype=np.uint32)
    cl_r2 = rng.integers(0, 1 << 32, size=256, dtype=np.uint32)
    cl_gt = np.array([eval_rv32m(int(cl_f3[i]), int(cl_r1[i]), int(cl_r2[i])) for i in range(256)], dtype=np.uint32)
    with torch.no_grad():
        cl_pred_t, _ = mdu.run_closed_loop_batch(
            torch.from_numpy(cl_f3).to(device),
            torch.from_numpy(cl_r1.astype(np.int64)).to(device),
            torch.from_numpy(cl_r2.astype(np.int64)).to(device),
        )
    cl_pred = cl_pred_t.cpu().numpy().astype(np.uint32)
    op_names = mdu_op_names()
    closed_loop_clean = {
        "n": 256,
        "overall": summarize_binary(cl_pred == cl_gt),
        "per_op": {op_names[f3]: summarize_binary((cl_pred == cl_gt)[cl_f3 == f3]) for f3 in range(8)},
    }
    print(f"  5F baseline: parity={mdu_parity_err:.2e} | step_all={single_step_clean['all_ok']['rate']:.4f} | closed_loop={closed_loop_clean['overall']['rate']:.4f}", flush=True)

    # 5F(a): Fixed 18-cycle outer architecture + effective state stability vs operand bit-width
    buckets = [(0, 3), (4, 7), (8, 15), (16, 23), (24, 31)]
    outer_bw: dict[str, Any] = {}
    for op_name, f3, sweep_arg in (("mul_sweep_rs1", 0, "rs1"), ("mul_sweep_rs2", 0, "rs2"), ("mulhu_sweep_rs1", 3, "rs1"), ("divu_sweep_divisor", 5, "rs2"), ("remu_sweep_divisor", 7, "rs2")):
        b_rows = {}
        for lo_b, hi_b in buckets:
            n_b = 32
            r1s = np.zeros(n_b, dtype=np.uint32)
            r2s = np.zeros(n_b, dtype=np.uint32)
            for i in range(n_b):
                msb = int(rng.integers(lo_b, hi_b + 1))
                v_small = ((1 << msb) | int(rng.integers(0, 1 << msb, dtype=np.int64))) & 0xFFFFFFFF
                v_big = int(rng.integers(1, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
                if sweep_arg == "rs1":
                    r1s[i], r2s[i] = v_small, v_big
                else:
                    r1s[i], r2s[i] = v_big, max(1, v_small)
            gt = np.array([eval_rv32m(f3, int(r1s[i]), int(r2s[i])) for i in range(n_b)], dtype=np.uint32)
            with torch.no_grad():
                pred_t, tr = mdu.run_closed_loop_batch(
                    torch.full((n_b,), f3, dtype=torch.long, device=device),
                    torch.from_numpy(r1s.astype(np.int64)).to(device),
                    torch.from_numpy(r2s.astype(np.int64)).to(device),
                    record_cycles=True,
                )
            assert tr is not None
            hi_seq = np.stack([t["acc_hi"].cpu().numpy().astype(np.uint32) for t in tr], axis=1)  # [N, 18]
            lo_seq = np.stack([t["acc_lo"].cpu().numpy().astype(np.uint32) for t in tr], axis=1)
            # Earliest cycle c in 0..17 where acc_hi/acc_lo matches cycle 16 (end of STEP phase)
            c_hi_stable = np.array([
                next((c for c in range(17) if np.all(hi_seq[i, c:17] == hi_seq[i, 16])), 16) for i in range(n_b)
            ], dtype=np.float64)
            c_lo_stable = np.array([
                next((c for c in range(17) if np.all(lo_seq[i, c:17] == lo_seq[i, 16])), 16) for i in range(n_b)
            ], dtype=np.float64)
            c_lo_final = np.array([
                next((c for c in range(18) if np.all(lo_seq[i, c:18] == lo_seq[i, 17])), 17) for i in range(n_b)
            ], dtype=np.float64)
            b_rows[f"msb_{lo_b}_{hi_b}"] = {
                "n": n_b,
                "exact": summarize_binary(pred_t.cpu().numpy().astype(np.uint32) == gt),
                "acc_hi_stable_cycle_mean": float(c_hi_stable.mean()),
                "acc_lo_stable_cycle_mean": float(c_lo_stable.mean()),
                "acc_lo_matches_final_cycle_mean": float(c_lo_final.mean()),
                "frac_nonzero_hi_at_c16": float((hi_seq[:, 16] != 0).mean()),
            }
        outer_bw[op_name] = b_rows

    # Special traps (rs2=0 and INT_MIN / -1)
    sp_f3 = torch.tensor([4, 5, 6, 7, 4, 6], dtype=torch.long, device=device)
    sp_r1 = torch.tensor([42, 42, 42, 42, 0x80000000, 0x80000000], dtype=torch.long, device=device)
    sp_r2 = torch.tensor([0, 0, 0, 0, 0xFFFFFFFF, 0xFFFFFFFF], dtype=torch.long, device=device)
    sp_gt = [eval_rv32m(int(sp_f3[i]), int(sp_r1[i]), int(sp_r2[i])) for i in range(6)]
    with torch.no_grad():
        sp_pred, sp_tr = mdu.run_closed_loop_batch(sp_f3, sp_r1, sp_r2, record_cycles=True)
    assert sp_tr is not None
    sp_hi_seq = np.stack([t["acc_hi"].cpu().numpy().astype(np.uint32) for t in sp_tr], axis=1)
    sp_lo_seq = np.stack([t["acc_lo"].cpu().numpy().astype(np.uint32) for t in sp_tr], axis=1)
    sp_n_noop_steps = [
        int(np.sum((sp_hi_seq[i, 1:17] == sp_hi_seq[i, 0]) & (sp_lo_seq[i, 1:17] == sp_lo_seq[i, 0])))
        for i in range(6)
    ]
    special_traps = {
        "cases": ["div_by_0", "divu_by_0", "rem_by_0", "remu_by_0", "div_overflow", "rem_overflow"],
        "exact_ok": [bool(int(sp_pred[i].item()) == sp_gt[i]) for i in range(6)],
        "noop_steps_out_of_16": sp_n_noop_steps,
    }

    # 5F(b): Internal T=8 dynamics on MUL (digit 0..3) and DIVU (q0,q1 = 00..11)
    mul_np = _build_mdu_step_balanced(0, 128, seed=20265610)
    div_np = _build_mdu_step_balanced(5, 128, seed=20265611)

    def _analyze_mdu_internal(b_np: dict[str, np.ndarray], is_div: bool) -> dict[str, Any]:
        bt = numpy_mdu_batch_to_torch(b_np, device)
        _, ex = run_mdu_intervened(
            mdu, bt["phase"], bt["funct3"], bt["acc_hi"], bt["acc_lo"], bt["operand_b"], bt["flags"],
            return_states=True,
        )
        ro = _mdu_readout_all_loops(mdu, ex["states"])  # [512, 8, ...]
        t_len = mdu.cfg.num_loops
        hi_bits = _u32_to_bits_np(b_np["next_acc_hi"])
        lo_bits = _u32_to_bits_np(b_np["next_acc_lo"])
        mhi_bits = _u32_to_bits_np(b_np["mid_acc_hi"])
        mbit = b_np["mid_bit"]

        ok_hi = np.all((ro["next_hi_logits"] > 0).astype(np.uint8) == hi_bits[:, None, :], axis=-1)
        ok_lo = np.all((ro["next_lo_logits"] > 0).astype(np.uint8) == lo_bits[:, None, :], axis=-1)
        ok_mhi = np.all((ro["mid_hi_logits"] > 0).astype(np.uint8) == mhi_bits[:, None, :], axis=-1)
        ok_mbit = ((ro["mid_bit_logits"] > 0).astype(np.uint8) == mbit[:, None])
        new_lo_idx = [0, 1] if is_div else [30, 31]
        old_lo_idx = list(range(2, 32)) if is_div else list(range(0, 30))
        ok_lo_new = np.all((ro["next_lo_logits"][:, :, new_lo_idx] > 0).astype(np.uint8) == lo_bits[:, None, new_lo_idx], axis=-1)
        ok_lo_shift = np.all((ro["next_lo_logits"][:, :, old_lo_idx] > 0).astype(np.uint8) == lo_bits[:, None, old_lo_idx], axis=-1)

        tc_hi = _compute_t_conv(ok_hi)
        tc_lo = _compute_t_conv(ok_lo)
        tc_mhi = _compute_t_conv(ok_mhi)
        tc_mbit = _compute_t_conv(ok_mbit)
        tc_lo_new = _compute_t_conv(ok_lo_new)
        tc_lo_shift = _compute_t_conv(ok_lo_shift)

        by_digit = {}
        for d in range(4):
            mask = b_np["digit"] == d
            by_digit[f"d{d}"] = {
                "n": int(mask.sum()),
                "final_hi_exact": float(ok_hi[mask, -1].mean()),
                "final_lo_exact": float(ok_lo[mask, -1].mean()),
                "mid_hi_exact_at_t4": float(ok_mhi[mask, 3].mean()),
                "mid_bit_exact_at_t4": float(ok_mbit[mask, 3].mean()),
                "t_conv_next_hi_mean": float(tc_hi[mask].mean()),
                "t_conv_lo_new_bits_mean": float(tc_lo_new[mask].mean()),
                "t_conv_lo_shift_bits_mean": float(tc_lo_shift[mask].mean()),
                "t_conv_mid_hi_mean": float(tc_mhi[mask].mean()),
                "t_conv_mid_bit_mean": float(tc_mbit[mask].mean()),
                "mid_hi_curve_t1_8": ok_mhi[mask].mean(axis=0).tolist(),
                "next_hi_curve_t1_8": ok_hi[mask].mean(axis=0).tolist(),
                "lo_new_curve_t1_8": ok_lo_new[mask].mean(axis=0).tolist(),
            }

        # Correlations of internal t_conv_next_hi with clz(op_b), popcount(op_b), carry_len
        clz_b = np.array([32 - int(v).bit_length() for v in b_np["operand_b"]], dtype=np.float64)
        pop_b = np.array([int(v).bit_count() for v in b_np["operand_b"]], dtype=np.float64)
        corrs = {
            "t_conv_hi_vs_clz_opb": bootstrap_correlation_and_slope(clz_b, tc_hi.astype(np.float64), seed=5620 + int(is_div)),
            "t_conv_hi_vs_popcount_opb": bootstrap_correlation_and_slope(pop_b, tc_hi.astype(np.float64), seed=5622 + int(is_div)),
        }
        if not is_div:
            cl = np.array([_max_carry_len_u32(int(b_np["acc_hi"][i]), int((int(b_np["digit"][i]) * int(b_np["operand_b"][i])) & 0xFFFFFFFF)) for i in range(len(clz_b))], dtype=np.float64)
            corrs["t_conv_hi_vs_carry_len"] = bootstrap_correlation_and_slope(cl, tc_hi.astype(np.float64), seed=5624)

        # Held-out linear probes on residual bit states [512, 32, 128] (flatten -> actually per-bit token [512*32, 128] is huge! Wait: mean? No, token b encodes bit b! Let's train per-loop probe on sampled 8 bit positions concatenated? Even cleaner: share probe weights across all 32 bit tokens: X=[N*32, D], Y=[N*32, 1]!! Fast & leak-free!)
        def _shared_bit_probe_acc(state_t: torch.Tensor, target_u32: np.ndarray, mask_n: np.ndarray) -> float:
            idx = np.where(mask_n)[0]
            half = len(idx) // 2
            tr_i, te_i = idx[:half], idx[half:]
            st_np = state_t[:, :32, :].float().cpu().numpy()  # [N, 32, D]
            yt = _u32_to_bits_np(target_u32)  # [N, 32]
            X_tr = st_np[tr_i].reshape(-1, st_np.shape[-1])
            X_te = st_np[te_i].reshape(-1, st_np.shape[-1])
            Y_tr = yt[tr_i].reshape(-1, 1)
            Y_te = yt[te_i].reshape(-1, 1)
            return _ridge_linear_probe_bit_acc(X_tr, Y_tr, X_te, Y_te, lam=10.0)

        probe_curves: dict[str, list[float]] = {}
        if not is_div:
            # MUL probes: true Radix-2 h1 vs Booth-like (acc_hi - B) on d=3 vs CSA XOR
            d3_mask = b_np["digit"] == 3
            all_mask = np.ones(len(clz_b), dtype=bool)
            acc_hi_u = b_np["acc_hi"].astype(np.int64)
            op_b_u = b_np["operand_b"].astype(np.int64)
            d_u = b_np["digit"].astype(np.int64)
            booth_sub = ((acc_hi_u - op_b_u) & 0xFFFFFFFF).astype(np.uint32)
            csa_xor = (b_np["acc_hi"] ^ ((d_u & 1) * op_b_u).astype(np.uint32) ^ (((d_u >> 1) & 1) * ((op_b_u << 1) & 0xFFFFFFFF)).astype(np.uint32))
            for k in ("all_mid_h1", "all_next_h2", "d3_mid_h1", "d3_booth_hi_minus_b", "d3_csa_xor", "d3_next_h2"):
                probe_curves[k] = []
            for t in range(t_len):
                st = ex["states"][t + 1]
                probe_curves["all_mid_h1"].append(_shared_bit_probe_acc(st, b_np["mid_acc_hi"], all_mask))
                probe_curves["all_next_h2"].append(_shared_bit_probe_acc(st, b_np["next_acc_hi"], all_mask))
                probe_curves["d3_mid_h1"].append(_shared_bit_probe_acc(st, b_np["mid_acc_hi"], d3_mask))
                probe_curves["d3_booth_hi_minus_b"].append(_shared_bit_probe_acc(st, booth_sub, d3_mask))
                probe_curves["d3_csa_xor"].append(_shared_bit_probe_acc(st, csa_xor, d3_mask))
                probe_curves["d3_next_h2"].append(_shared_bit_probe_acc(st, b_np["next_acc_hi"], d3_mask))
        else:
            # DIVU probes on q0==0 (restoring keeps r0, non-restoring stores r0 - B!):
            q0_zero = (b_np["mid_bit"] == 0)
            r0 = (((b_np["acc_hi"].astype(np.int64) << 1) | ((b_np["acc_lo"].astype(np.int64) >> 31) & 1)) & 0xFFFFFFFF).astype(np.uint32)
            r0_minus_b = ((r0.astype(np.int64) - b_np["operand_b"].astype(np.int64)) & 0xFFFFFFFF).astype(np.uint32)
            mid_head_vs_r0 = []
            mid_head_vs_trial_sub = []
            for k in ("q0eq0_probe_r0_keep", "q0eq0_probe_r0_minus_b_trial", "q0eq0_probe_h2", "all_probe_mid_h1", "all_probe_h2"):
                probe_curves[k] = []
            all_mask = np.ones(len(clz_b), dtype=bool)
            for t in range(t_len):
                st = ex["states"][t + 1]
                probe_curves["q0eq0_probe_r0_keep"].append(_shared_bit_probe_acc(st, r0, q0_zero))
                probe_curves["q0eq0_probe_r0_minus_b_trial"].append(_shared_bit_probe_acc(st, r0_minus_b, q0_zero))
                probe_curves["q0eq0_probe_h2"].append(_shared_bit_probe_acc(st, b_np["next_acc_hi"], q0_zero))
                probe_curves["all_probe_mid_h1"].append(_shared_bit_probe_acc(st, b_np["mid_acc_hi"], all_mask))
                probe_curves["all_probe_h2"].append(_shared_bit_probe_acc(st, b_np["next_acc_hi"], all_mask))
                mh_pred = (ro["mid_hi_logits"][q0_zero, t, :] > 0).astype(np.uint8)
                mid_head_vs_r0.append(float((mh_pred == _u32_to_bits_np(r0)[q0_zero]).mean()))
                mid_head_vs_trial_sub.append(float((mh_pred == _u32_to_bits_np(r0_minus_b)[q0_zero]).mean()))
            probe_curves["q0eq0_mid_head_bit_acc_r0"] = mid_head_vs_r0
            probe_curves["q0eq0_mid_head_bit_acc_r0_minus_b"] = mid_head_vs_trial_sub

        return {
            "n": int(len(clz_b)),
            "overall_acc_curve_hi_t1_8": ok_hi.mean(axis=0).tolist(),
            "overall_acc_curve_lo_t1_8": ok_lo.mean(axis=0).tolist(),
            "overall_acc_curve_mid_hi_t1_8": ok_mhi.mean(axis=0).tolist(),
            "overall_acc_curve_mid_bit_t1_8": ok_mbit.mean(axis=0).tolist(),
            "overall_t_conv_hi": _summarize_t_conv(tc_hi, t_len, seed=5630),
            "overall_t_conv_lo_new_bits": _summarize_t_conv(tc_lo_new, t_len, seed=5631),
            "overall_t_conv_lo_shift_bits": _summarize_t_conv(tc_lo_shift, t_len, seed=5632),
            "overall_t_conv_mid_hi": _summarize_t_conv(tc_mhi, t_len, seed=5633),
            "overall_t_conv_mid_bit": _summarize_t_conv(tc_mbit, t_len, seed=5634),
            "by_digit": by_digit,
            "correlations": corrs,
            "probes_t1_8": probe_curves,
        }

    mul_internal = _analyze_mdu_internal(mul_np, is_div=False)
    div_internal = _analyze_mdu_internal(div_np, is_div=True)
    print(
        f"  5F(b) MUL t_conv: hi={mul_internal['overall_t_conv_hi']['all_stats']['mean']:.2f} "
        f"lo_new={mul_internal['overall_t_conv_lo_new_bits']['all_stats']['mean']:.2f} "
        f"lo_shift={mul_internal['overall_t_conv_lo_shift_bits']['all_stats']['mean']:.2f} "
        f"mid_hi@4={mul_internal['overall_acc_curve_mid_hi_t1_8'][3]:.3f} "
        f"d0..d3_hi={[round(mul_internal['by_digit'][f'd{d}']['t_conv_next_hi_mean'], 2) for d in range(4)]}",
        flush=True,
    )
    print(
        f"  5F(b) DIV t_conv: hi={div_internal['overall_t_conv_hi']['all_stats']['mean']:.2f} "
        f"lo_new={div_internal['overall_t_conv_lo_new_bits']['all_stats']['mean']:.2f} "
        f"lo_shift={div_internal['overall_t_conv_lo_shift_bits']['all_stats']['mean']:.2f} "
        f"mid_hi@4={div_internal['overall_acc_curve_mid_hi_t1_8'][3]:.3f} "
        f"d0..d3_hi={[round(div_internal['by_digit'][f'd{d}']['t_conv_next_hi_mean'], 2) for d in range(4)]}",
        flush=True,
    )
    print(
        f"  5F(b) DIV q0=0 trial-sub probe(r0-B) t=1..4: {[round(x,3) for x in div_internal['probes_t1_8']['q0eq0_probe_r0_minus_b_trial'][:4]]} "
        f"vs r0: {[round(x,3) for x in div_internal['probes_t1_8']['q0eq0_probe_r0_keep'][:4]]}",
        flush=True,
    )

    # 5F(c): Head ablation & attention profiles (L=2 x H=4 = 8 heads)
    mdu_means = _collect_mdu_head_means(mdu, device)
    # Build INIT/STEP/FINAL balanced batches for MUL* vs DIV*/REM*
    def _build_phase_eval(phase: int, is_div: bool, n: int, seed: int) -> dict[str, np.ndarray]:
        rng_p = np.random.default_rng(seed)
        f3_pool = [4, 5, 6, 7] if is_div else [0, 1, 2, 3]
        f3s = np.array([f3_pool[i % 4] for i in range(n)], dtype=np.uint8)
        rows = []
        for i in range(n):
            f3 = int(f3s[i])
            if phase == MDU_PHASE_INIT:
                ah = 0
                al = int(rng_p.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
                ob = int(rng_p.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            elif phase == MDU_PHASE_STEP:
                ob = int(rng_p.integers(1, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
                if is_div:
                    msb_b = int(rng_p.integers(1, 32))
                    ob = (1 << msb_b) | int(rng_p.integers(0, 1 << msb_b, dtype=np.int64))
                    ah = int(rng_p.integers(0, ob, dtype=np.int64)) & 0xFFFFFFFF
                else:
                    ah = int(rng_p.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
                al = int(rng_p.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            else:
                ah = int(rng_p.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
                al = int(rng_p.integers(0, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
                ob = int(rng_p.integers(1, 1 << 32, dtype=np.int64)) & 0xFFFFFFFF
            fl = int(rng_p.integers(0, 2)) if phase == MDU_PHASE_FINAL else 0
            st = step_mdu_radix4(phase, f3, ah, al, ob, fl)
            rows.append((ah, al, ob, fl, st))
        return {
            "phase": np.full(n, phase, dtype=np.uint8),
            "funct3": f3s,
            "acc_hi": np.array([r[0] for r in rows], dtype=np.uint32),
            "acc_lo": np.array([r[1] for r in rows], dtype=np.uint32),
            "operand_b": np.array([r[2] for r in rows], dtype=np.uint32),
            "flags": np.array([r[3] for r in rows], dtype=np.uint8),
            "next_acc_hi": np.array([r[4]["next_acc_hi"] for r in rows], dtype=np.uint32),
            "next_acc_lo": np.array([r[4]["next_acc_lo"] for r in rows], dtype=np.uint32),
            "next_operand_b": np.array([r[4]["next_operand_b"] for r in rows], dtype=np.uint32),
            "next_flags": np.array([r[4]["next_flags"] for r in rows], dtype=np.uint8),
            "acc_hi_valid": np.array([int(r[4]["acc_hi_valid"]) for r in rows], dtype=np.uint8),
            "operand_b_valid": np.array([int(r[4]["operand_b_valid"]) for r in rows], dtype=np.uint8),
            "flags_valid": np.array([int(r[4]["flags_valid"]) for r in rows], dtype=np.uint8),
        }

    eval_sets = {
        "step_mul": _build_phase_eval(MDU_PHASE_STEP, False, 512, 20265630),
        "step_div": _build_phase_eval(MDU_PHASE_STEP, True, 512, 20265631),
        "init_mul": _build_phase_eval(MDU_PHASE_INIT, False, 256, 20265632),
        "init_div": _build_phase_eval(MDU_PHASE_INIT, True, 256, 20265633),
        "final_mul": _build_phase_eval(MDU_PHASE_FINAL, False, 256, 20265634),
        "final_div": _build_phase_eval(MDU_PHASE_FINAL, True, 256, 20265635),
    }

    head_abl: dict[str, Any] = {
        "baselines": {k: _eval_mdu_single_step(mdu, v, device) for k, v in eval_sets.items()},
        "closed_loop_baselines": {},
        "heads": {},
    }
    cl_eval = {}
    for nm, f3 in (("mul", 0), ("mulhu", 3), ("divu", 5), ("rem", 6)):
        r1c = rng.integers(0, 1 << 32, size=128, dtype=np.uint32)
        r2c = rng.integers(1, 1 << 32, size=128, dtype=np.uint32)
        gtc = np.array([eval_rv32m(f3, int(r1c[i]), int(r2c[i])) for i in range(128)], dtype=np.uint32)
        cl_eval[nm] = (
            torch.full((128,), f3, dtype=torch.long, device=device),
            torch.from_numpy(r1c.astype(np.int64)).to(device),
            torch.from_numpy(r2c.astype(np.int64)).to(device),
            gtc,
        )
        p_c, _ = run_mdu_closed_loop_intervened(mdu, cl_eval[nm][0], cl_eval[nm][1], cl_eval[nm][2])
        head_abl["closed_loop_baselines"][nm] = float((p_c.cpu().numpy().astype(np.uint32) == gtc).mean())

    for l_idx in (0, 1):
        for h_idx in range(mdu.cfg.n_heads):
            hkey = f"L{l_idx}.H{h_idx}"
            row_h: dict[str, Any] = {"single_step": {}, "closed_loop": {}}
            for mode in ("zero", "mean"):
                mt = mdu_means[l_idx][:, h_idx, :, :] if mode == "mean" else None
                ivs = [(l_idx, h_idx, mode, mt)]
                row_h["single_step"][mode] = {
                    k: _eval_mdu_single_step(mdu, v, device, head_ivs=ivs) for k, v in eval_sets.items()
                }
                cl_m = {}
                for nm, (f3t, r1t, r2t, gtc) in cl_eval.items():
                    pm, _ = run_mdu_closed_loop_intervened(mdu, f3t, r1t, r2t, head_ivs=ivs)
                    cl_m[nm] = float((pm.cpu().numpy().astype(np.uint32) == gtc).mean())
                row_h["closed_loop"][mode] = cl_m
            head_abl["heads"][hkey] = row_h
            zm = row_h["single_step"]["zero"]
            mm = row_h["single_step"]["mean"]
            print(
                f"  5F(c) {hkey}: STEP zero(mul={zm['step_mul']['all_ok']:.3f},div={zm['step_div']['all_ok']:.3f}) | "
                f"mean(mul={mm['step_mul']['all_ok']:.3f},div={mm['step_div']['all_ok']:.3f}) | "
                f"CL mean(mul={row_h['closed_loop']['mean']['mul']:.3f},divu={row_h['closed_loop']['mean']['divu']:.3f})",
                flush=True,
            )

    # Attention distance profile on MUL vs DIVU STEP (N=128)
    attn_prof: dict[str, Any] = {}
    for nm, b_np in (("mul", mul_np), ("divu", div_np)):
        bt = numpy_mdu_batch_to_torch({k: v[:128] for k, v in b_np.items()}, device)
        _, ex_a = run_mdu_intervened(
            mdu, bt["phase"], bt["funct3"], bt["acc_hi"], bt["acc_lo"], bt["operand_b"], bt["flags"], return_attn=True
        )
        p_info: dict[str, Any] = {}
        for l_idx in (0, 1):
            w_all = ex_a["attns"][l_idx].cpu().numpy()  # [8, 128, 4, 34, 34]
            for h_idx in range(mdu.cfg.n_heads):
                wh = w_all[:, :, h_idx, :32, :]  # queries = bit 0..31 -> [8, 128, 32, 34]
                offsets = {}
                for delta in (-2, -1, 0, 1, 2):
                    qs = [q for q in range(32) if 0 <= q + delta < 32]
                    ks = [q + delta for q in qs]
                    offsets[f"dp_{delta:+d}"] = float(wh[:, :, qs, ks].mean())
                # Also mass to lower bits (carry direction: k < q - 2) vs higher bits (borrow/shift: k > q + 2) vs ctrl
                lo_m, hi_m = [], []
                for q in range(32):
                    if q - 2 > 0:
                        lo_m.append(float(wh[:, :, q, : q - 2].sum(axis=-1).mean()))
                    if q + 3 < 32:
                        hi_m.append(float(wh[:, :, q, q + 3 : 32].sum(axis=-1).mean()))
                offsets["far_lower_lt_m2"] = float(np.mean(lo_m)) if lo_m else 0.0
                offsets["far_upper_gt_p2"] = float(np.mean(hi_m)) if hi_m else 0.0
                offsets["ctrl_C0"] = float(wh[:, :, :, 32].mean())
                offsets["ctrl_C1"] = float(wh[:, :, :, 33].mean())
                p_info[f"L{l_idx}.H{h_idx}"] = offsets
        attn_prof[nm] = p_info

    return {
        "mdu_meta": {
            "ckpt_path": mdu_ckpt,
            "d_model": mdu.cfg.d_model,
            "n_heads": mdu.cfg.n_heads,
            "d_ff": mdu.cfg.d_ff,
            "body_layers": mdu.cfg.body_layers,
            "num_loops": mdu.cfg.num_loops,
            "num_params": int(sum(p.numel() for p in mdu.parameters())),
            "outer_cycles_fixed": 18,
            "outer_early_exit_pin_exists": False,
            "functional_parity_max_diff": mdu_parity_err,
        },
        "clean_baselines": {"single_step": single_step_clean, "closed_loop": closed_loop_clean},
        "outer_cycle_bitwidth_5fa": outer_bw,
        "special_traps_5fa": special_traps,
        "internal_t8_mul_5fb": mul_internal,
        "internal_t8_divu_5fb": div_internal,
        "head_ablation_5fc": head_abl,
        "attn_profile_5fc": attn_prof,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Lain-V Track 2 Part 5: CPU Microarchitecture Probes")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--w4-ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--mdu-ckpt", default=DEFAULT_MDU_CKPT)
    parser.add_argument("--out", default="research/mech_interp/data/part5_cpu_microarch.json")
    parser.add_argument("--tests", default="5a,5b,5c,5d,5e,5f", help="Comma-separated subset of tests")
    args = parser.parse_args()

    t_start = time.perf_counter()
    want = {s.strip().lower() for s in args.tests.split(",") if s.strip()}
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    print(f"Running Track 2 Part 5 on device={device}, tests={sorted(want)}", flush=True)

    # 1. Verify Rust oracle parity
    raw_chk = generate_w4_batch(64, seed=20265000, balanced_scenarios=True)
    reb_chk = build_window_batch(raw_chk["pc_base"], raw_chk["insts"], raw_chk["rs1_vals"], raw_chk["rs2_vals"])
    for key in ("alu_out", "mem_wdata", "commit", "rd_we", "mem_op", "next_pc", "halt", "fwd_rs1", "fwd_rs2"):
        assert np.array_equal(raw_chk[key], reb_chk[key]), f"Oracle mismatch on {key}"

    result: dict[str, Any] = {
        "experiment": "part5_cpu_microarch",
        "device": str(device),
        "tests_run": sorted(want),
    }

    w4_needed = bool(want & {"5a", "5b", "5c", "5d", "5e"})
    if w4_needed:
        model, w4_meta = load_frozen_w4(args.w4_ckpt, device)
        result["w4_meta"] = w4_meta

        # Custom patch runner parity check
        bt_p = numpy_w4_batch_to_torch(slice_batch(raw_chk, slice(0, 16)), device)
        with torch.no_grad():
            o_ref, _ = run_w4_intervened(model, bt_p["pc_base"], bt_p["insts"], bt_p["rs1_vals"], bt_p["rs2_vals"])
            o_cus, _ = run_w4_custom_patch(model, bt_p["pc_base"], bt_p["insts"], bt_p["rs1_vals"], bt_p["rs2_vals"])
            patch_err = float((o_ref.alu_out_logits - o_cus.alu_out_logits).abs().max().item())
        assert patch_err == 0.0, f"Custom patch runner mismatch: {patch_err}"

        # Hard startup baseline assertion >= 0.99 on synthetic ALU
        b_base = build_5a_indep_batch("mixed_add_xor", 256, seed=20265001)
        m_base = evaluate_batch_intervened(model, b_base, device, batch_size=256)
        base_acc = float(m_base["all_ok"].mean())
        print(f"Baseline check: oracle=64/64 exact, custom_patch_err={patch_err:.1e}, synth_alu_acc={base_acc:.4f}", flush=True)
        assert base_acc >= 0.99, f"Synthetic ALU clean baseline too low: {base_acc}"
        result["w4_clean_baseline"] = {
            "oracle_64_exact": True,
            "custom_patch_max_diff": patch_err,
            "synth_mixed_alu_256": summarize_binary(m_base["all_ok"]),
        }

        if "5a" in want:
            result["test_5a_superscalar_ooo"] = run_test_5a(model, device)
        if "5b" in want:
            result["test_5b_waw_war_hazards"] = run_test_5b(model, device)
        if "5c" in want:
            result["test_5c_speculative_branches"] = run_test_5c(model, device)
        if "5d" in want:
            result["test_5d_wavefront_bit_pipeline"] = run_test_5d(model, device)
        if "5e" in want:
            result["test_5e_scavenging_and_shortcuts"] = run_test_5e(model, device)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "5f" in want:
        mdu = load_mdu_core(args.mdu_ckpt, device)
        for p in mdu.parameters():
            p.requires_grad_(False)
        result["test_5f_radix4_mdu"] = run_test_5f(mdu, args.mdu_ckpt, device)
        del mdu
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_round_obj(result, 6), indent=2) + "\n")
    print(f"\nSAVED {out_path} ({out_path.stat().st_size} bytes) in {result['elapsed_sec']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
