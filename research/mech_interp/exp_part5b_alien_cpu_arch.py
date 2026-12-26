"""Track 2 Part 5B: Deep CPU Microarchitecture & Neural-Native Probes (Tests 5G-5M).

Experiments:
  5G: Macro-Op Fusion & Algebraic Cancellation Across Lanes (+ causal L0 x5 patching)
  5H: Shifter Microarchitecture (Barrel Crossbar O(1) vs Log 5-Stage Mux Tree vs Serial)
  5I: Comparator Microarchitecture (Subtractor-Reuse vs MSB-First Parallel + causal ablation)
  5J: AGU (LW/SW) vs Integer ALU Separation & Store-Data Bypass (+ 16-head rank correlation)
  5K: Neural Self-Healing / Discrete Attractor Denoising (Gaussian residual perturbation)
  5L: Parallel Control-Flow & Multi-Modality Convergence Timeline (half-steps h=1..24)
  5M: Deep Radix-4 Neural MDU Algorithm Decompilation (MUL/DIV traces, T=8 sub-steps,
      funct3-swap loop-sharing test, edge cases, and 8-head ablation)

Hard constraints:
  - Read-only against frozen checkpoints; never modifies weights.
  - Imports verified oracle/runner/CI helpers read-only from `common.py`.
  - Asserts oracle parity and clean synthetic baseline accuracy >= 0.99 before running.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    DEFAULT_CKPT,
    HeadIntervention,
    PreparedCleanPrefix,
    build_window_batch,
    collect_calibration_head_means,
    concat_batches,
    ctrl_slot,
    enc_add,
    enc_addi,
    enc_and,
    enc_beq,
    enc_blt,
    enc_bltu,
    enc_bne,
    enc_lw,
    enc_nop,
    enc_or,
    enc_sll,
    enc_slli,
    enc_slt,
    enc_sltu,
    enc_sra,
    enc_srai,
    enc_srl,
    enc_srli,
    enc_sub,
    enc_sw,
    enc_u,
    enc_xor,
    evaluate_batch_intervened,
    lane_bit_slots,
    load_frozen_w4,
    pearson_r,
    prepare_clean_prefix,
    run_w4_intervened,
    slice_batch,
    spearman_rho,
    summarize_binary,
    bootstrap_ci,
    bootstrap_correlation_and_slope,
    bootstrap_paired_diff,
)
from lainv.mdu import (
    MDU_PHASE_FINAL,
    MDU_PHASE_INIT,
    MDU_PHASE_STEP,
    MDU_RADIX4_STEPS,
    eval_rv32m,
    generate_mdu_batch,
    mdu_op_names,
    run_mdu_radix4_ref,
    step_mdu_radix4,
)
from lainv.model.core import bits_to_u32, u32_to_bits
from lainv.model.core_w4 import LainVW4Core, LainVW4Output, WINDOW_WIDTH
from lainv.model.mdu_core import LainVMduCore, NUM_BITS as MDU_NUM_BITS, load_mdu_core
from lainv.soc_w4 import compute_w4_exact_match, generate_w4_batch, numpy_w4_batch_to_torch

DEFAULT_MDU_CKPT = "runs/rv32m_mdu_rad4_d128_h4_l2_t8_polish4k/best_slim.pt"

# 15 non-zero even-parity 5-bit register IDs: ALL pairwise Hamming distances >= 2,
# and Hamming distance >= 2 from x0 (0b00000), eliminating bit-flip aliasing.
EVEN_REGS: tuple[int, ...] = (3, 5, 6, 9, 10, 12, 15, 17, 18, 20, 23, 24, 27, 29, 30)
R0, R1, R2, R3, R4, R5, R6, R7, R8, R9, R10, R11 = EVEN_REGS[:12]


def enc_lui(rd: int, imm_hi20: int) -> int:
    return enc_u(imm_hi20, rd, 0x37)


def _round_obj(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, dict):
        return {str(k): _round_obj(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_obj(v, ndigits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return round(v, ndigits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _make_pc_base(rng: np.random.Generator, n: int) -> np.ndarray:
    # Aligned 32-bit PCs in standard text region avoiding wrap-around near +/-2048
    offsets = rng.integers(0x1000, 0x100000, size=n, dtype=np.int64) * 4
    return (0x80000000 + offsets).astype(np.uint32)


def _rand_u32(rng: np.random.Generator, shape: int | tuple[int, ...]) -> np.ndarray:
    return rng.integers(0, 1 << 32, size=shape, dtype=np.uint64).astype(np.uint32)


def _signed12(val: int) -> int:
    u = int(val) & 0xFFF
    return u - 0x1000 if (u & 0x800) else u


def _max_add_carry_len(a: int, b: int) -> int:
    """Maximum consecutive carry propagation length (in bits) when computing (a + b) mod 2^32."""
    c = 0
    cur = 0
    best = 0
    for k in range(32):
        ak = (a >> k) & 1
        bk = (b >> k) & 1
        c_out = (ak & bk) | ((ak ^ bk) & c)
        if c == 1:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
        c = c_out
    return best


# ---------------------------------------------------------------------------
# Convergence timing & half-step probing helpers
# ---------------------------------------------------------------------------


def _earliest_stable(ok_mat: np.ndarray) -> np.ndarray:
    """Given boolean `[S, N]` correctness over steps `0..S-1`, return 1-indexed earliest
    step `s+1` such that all steps `>= s` are True. Returns `S + 1` if final step is False.
    """
    n_steps, n = ok_mat.shape
    out = np.full(n, n_steps + 1, dtype=np.int32)
    still_ok = np.ones(n, dtype=bool)
    for s in range(n_steps - 1, -1, -1):
        still_ok &= ok_mat[s]
        out[still_ok] = s + 1
    return out


def _summarize_conv(
    h_conv: np.ndarray,
    final_ok: np.ndarray,
    *,
    max_half: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Summarize half-step (`1..24`) and full-loop (`1..12`) stable convergence times."""
    ok_mask = final_ok.astype(bool)
    h_ok = h_conv[ok_mask]
    t_conv = (h_conv + 1) // 2
    t_ok = t_conv[ok_mask]
    return {
        "final_acc": summarize_binary(ok_mask.astype(np.uint8)),
        "h_conv_converged": bootstrap_ci(h_ok, seed=seed) if h_ok.size > 0 else {"n": 0, "mean": None, "ci95": [None, None]},
        "t_conv_converged": bootstrap_ci(t_ok, seed=seed + 1) if t_ok.size > 0 else {"n": 0, "mean": None, "ci95": [None, None]},
        "h_conv_p50_all": float(np.median(h_conv)),
        "h_conv_p90_all": float(np.quantile(h_conv, 0.90)),
        "h_conv_mean_penalized": float(np.mean(np.where(ok_mask, h_conv, max_half + 1))),
    }


@torch.no_grad()
def collect_halfstep_metrics(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 128,
    pc_alt_targets: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run clean forward with `return_states=True` and probe readout at every half-step h=1..24.

    Returns NumPy arrays indexed by `[h_idx, sample, ...]` where `h_idx=0` is `L1.S0` (`h=1`)
    and `h_idx=23` is `L12.S1` (`h=24`).
    """
    n = int(batch_np["pc_base"].shape[0])
    shifts = model._bit_shifts
    n_h = model.config.num_loops * len(model.sublayers)

    alu_ok = np.zeros((n_h, n, 4), dtype=np.uint8)
    alu_b0_ok = np.zeros((n_h, n, 4), dtype=np.uint8)
    alu_bit_acc = np.zeros((n_h, n, 4), dtype=np.float32)
    alu_min_m = np.zeros((n_h, n, 4), dtype=np.float32)
    alu_mean_m = np.zeros((n_h, n, 4), dtype=np.float32)
    alu_b0_m = np.zeros((n_h, n, 4), dtype=np.float32)

    mw_ok = np.zeros((n_h, n, 4), dtype=np.uint8)
    mw_min_m = np.zeros((n_h, n, 4), dtype=np.float32)
    mw_mean_m = np.zeros((n_h, n, 4), dtype=np.float32)

    commit_ok = np.zeros((n_h, n, 4), dtype=np.uint8)
    commit_m = np.zeros((n_h, n, 4), dtype=np.float32)

    pc_ok = np.zeros((n_h, n), dtype=np.uint8)
    pc_min_m = np.zeros((n_h, n), dtype=np.float32)
    pc_mean_m = np.zeros((n_h, n), dtype=np.float32)
    pc_select_ok = np.zeros((n_h, n), dtype=np.uint8) if pc_alt_targets is not None else None
    pc_diff_bits_ok = np.zeros((n_h, n), dtype=np.uint8) if pc_alt_targets is not None else None
    pc_diff_bits_m = np.zeros((n_h, n), dtype=np.float32) if pc_alt_targets is not None else None

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        sub_np = slice_batch(batch_np, slice(s, e))
        bt = numpy_w4_batch_to_torch(sub_np, device)

        prefix = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        t_alu_bits = ((bt["alu_out"].unsqueeze(-1) >> shifts) & 1).long()
        t_alu_sign = t_alu_bits.float() * 2.0 - 1.0
        t_mw_bits = ((bt["mem_wdata"].unsqueeze(-1) >> shifts) & 1).long()
        t_mw_sign = t_mw_bits.float() * 2.0 - 1.0
        t_pc_bits = u32_to_bits(bt["next_pc"], shifts)
        t_pc_sign = t_pc_bits.float() * 2.0 - 1.0
        t_com_sign = bt["commit"].float() * 2.0 - 1.0

        alt_bits = None
        diff_mask = None
        if pc_alt_targets is not None:
            alt_t = torch.from_numpy(pc_alt_targets[s:e].astype(np.int64)).to(device)
            alt_bits = u32_to_bits(alt_t, shifts)
            diff_mask = alt_bits != t_pc_bits  # [bs, 32]

        for h_idx in range(n_h):
            ro = model._readout(prefix.states[h_idx + 1])
            al_lg, mw_lg, com_lg, _we_lg, _mop_lg, pc_lg = ro[:6]

            al_p = (al_lg > 0).long()
            al_eq = al_p == t_alu_bits
            al_sm = al_lg.float() * t_alu_sign
            alu_ok[h_idx, s:e] = al_eq.all(dim=-1).cpu().numpy().astype(np.uint8)
            alu_b0_ok[h_idx, s:e] = al_eq[:, :, 0].cpu().numpy().astype(np.uint8)
            alu_bit_acc[h_idx, s:e] = al_eq.float().mean(dim=-1).cpu().numpy()
            alu_min_m[h_idx, s:e] = al_sm.amin(dim=-1).cpu().numpy()
            alu_mean_m[h_idx, s:e] = al_sm.mean(dim=-1).cpu().numpy()
            alu_b0_m[h_idx, s:e] = al_sm[:, :, 0].cpu().numpy()

            mw_p = (mw_lg > 0).long()
            mw_sm = mw_lg.float() * t_mw_sign
            mw_ok[h_idx, s:e] = (mw_p == t_mw_bits).all(dim=-1).cpu().numpy().astype(np.uint8)
            mw_min_m[h_idx, s:e] = mw_sm.amin(dim=-1).cpu().numpy()
            mw_mean_m[h_idx, s:e] = mw_sm.mean(dim=-1).cpu().numpy()

            com_sm = com_lg.float() * t_com_sign
            commit_ok[h_idx, s:e] = (com_sm > 0).cpu().numpy().astype(np.uint8)
            commit_m[h_idx, s:e] = com_sm.cpu().numpy()

            pc_p = (pc_lg > 0).long()
            pc_eq = pc_p == t_pc_bits
            pc_sm = pc_lg.float() * t_pc_sign
            pc_ok[h_idx, s:e] = pc_eq.all(dim=-1).cpu().numpy().astype(np.uint8)
            pc_min_m[h_idx, s:e] = pc_sm.amin(dim=-1).cpu().numpy()
            pc_mean_m[h_idx, s:e] = pc_sm.mean(dim=-1).cpu().numpy()

            if alt_bits is not None and diff_mask is not None:
                d_tgt = (pc_p != t_pc_bits).sum(dim=-1)
                d_alt = (pc_p != alt_bits).sum(dim=-1)
                pc_select_ok[h_idx, s:e] = (d_tgt < d_alt).cpu().numpy().astype(np.uint8)
                has_diff = diff_mask.any(dim=-1)
                diff_eq = (pc_eq | (~diff_mask)).all(dim=-1) & has_diff
                pc_diff_bits_ok[h_idx, s:e] = diff_eq.cpu().numpy().astype(np.uint8)
                masked_m = torch.where(diff_mask, pc_sm, torch.full_like(pc_sm, float("nan")))
                pc_diff_bits_m[h_idx, s:e] = torch.nanmean(masked_m, dim=-1).cpu().numpy()

    out = {
        "alu_ok": alu_ok,
        "alu_b0_ok": alu_b0_ok,
        "alu_bit_acc": alu_bit_acc,
        "alu_min_m": alu_min_m,
        "alu_mean_m": alu_mean_m,
        "alu_b0_m": alu_b0_m,
        "mw_ok": mw_ok,
        "mw_min_m": mw_min_m,
        "mw_mean_m": mw_mean_m,
        "commit_ok": commit_ok,
        "commit_m": commit_m,
        "pc_ok": pc_ok,
        "pc_min_m": pc_min_m,
        "pc_mean_m": pc_mean_m,
    }
    if pc_select_ok is not None:
        out["pc_select_ok"] = pc_select_ok
        out["pc_diff_bits_ok"] = pc_diff_bits_ok
        out["pc_diff_bits_m"] = pc_diff_bits_m
    return out


@torch.no_grad()
def _resume_from_state(
    model: LainVW4Core,
    prefix: PreparedCleanPrefix,
    w_init: torch.Tensor,
    *,
    start_loop: int,
    patch_idx: Sequence[int] | None = None,
    patch_vals: torch.Tensor | None = None,
) -> tuple[LainVW4Output, torch.Tensor]:
    """Continue forward from `w_init` at loop boundary `(start_loop, sub=0)`.

    If `patch_idx` & `patch_vals` are provided, clamp those slots to `patch_vals` after every
    re-injection and every sublayer (counterfactual clamp immune to `w0_reinj` overwrite).
    """
    loops = model.config.num_loops
    w = w_init
    p_idx = list(patch_idx) if patch_idx is not None else None
    for step_idx in range(start_loop, loops):
        if step_idx > 0:
            w = w + prefix.w0_reinj
        w = w + prefix.loop_embs[step_idx].view(1, 1, -1)
        if p_idx is not None and patch_vals is not None:
            w = w.clone()
            w[:, p_idx, :] = patch_vals
        for sub_idx, sublayer in enumerate(model.sublayers):
            w, _, _ = sublayer(
                w,
                None,
                precomputed_ca_kv=prefix.precomputed_ca_kv if sub_idx == 0 else None,
                need_weights=False,
            )
            if p_idx is not None and patch_vals is not None:
                w = w.clone()
                w[:, p_idx, :] = patch_vals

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
    return out, w


# ---------------------------------------------------------------------------
# Startup assertions: oracle parity & clean synthetic baseline >= 0.99
# ---------------------------------------------------------------------------


def run_startup_checks(
    w4_model: LainVW4Core,
    mdu_model: LainVMduCore,
    device: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    # 1. Oracle parity vs Rust generator
    raw = generate_w4_batch(128, seed=20265501, balanced_scenarios=True)
    rebuilt = build_window_batch(raw["pc_base"], raw["insts"], raw["rs1_vals"], raw["rs2_vals"])
    mismatches = {}
    for k in (
        "alu_out", "mem_wdata", "commit", "rd_we", "mem_op",
        "next_pc", "halt", "alu_out_valid", "mem_wdata_valid",
        "op_kinds", "fwd_rs1", "fwd_rs2",
    ):
        diff = int(np.sum(raw[k] != rebuilt[k]))
        if diff > 0:
            mismatches[k] = diff
    assert not mismatches, f"Oracle parity mismatch vs Rust: {mismatches}"

    # 2. Clean baseline acc >= 0.99 on well-separated independent ALU
    n_chk = 32 if smoke else 256
    rng = np.random.default_rng(20265502)
    pc_base = _make_pc_base(rng, n_chk)
    insts = np.zeros((n_chk, 4), dtype=np.uint32)
    r1 = _rand_u32(rng, (n_chk, 4))
    r2 = _rand_u32(rng, (n_chk, 4))
    lane_rds = [R0, R1, R2, R3]
    lane_s1 = [R4, R5, R6, R7]
    lane_s2 = [R8, R9, R10, R11]
    for i in range(n_chk):
        for w in range(4):
            op = int(rng.integers(0, 4))
            imm = int(rng.integers(-2048, 2048))
            insts[i, w] = [
                enc_add(lane_rds[w], lane_s1[w], lane_s2[w]),
                enc_sub(lane_rds[w], lane_s1[w], lane_s2[w]),
                enc_xor(lane_rds[w], lane_s1[w], lane_s2[w]),
                enc_addi(lane_rds[w], lane_s1[w], imm),
            ][op]
    alu_batch = build_window_batch(pc_base, insts, r1, r2)
    ev = evaluate_batch_intervened(w4_model, alu_batch, device, batch_size=128)
    clean_alu_acc = float(ev["all_ok"].mean())
    assert clean_alu_acc >= 0.99, f"Clean W=4 baseline acc too low: {clean_alu_acc:.4f}"

    # 3. Verify _resume_from_state matches clean forward bit-for-bit/tightly
    bt = numpy_w4_batch_to_torch(slice_batch(alu_batch, slice(0, min(16, n_chk))), device)
    pref = prepare_clean_prefix(w4_model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
    res_out, res_w = _resume_from_state(w4_model, pref, pref.states[8], start_loop=4)
    resume_diff = float((res_out.alu_out_logits - pref.clean_out.alu_out_logits).abs().max().item())
    state_diff = float((res_w - pref.states[24]).abs().max().item())
    assert resume_diff < 1e-4 and state_diff < 1e-4, f"Resume mismatch: logit={resume_diff}, state={state_diff}"

    # 4. Verify MDU closed-loop baseline on balanced synthetic batch
    n_per_op = 2 if smoke else 16
    f3_list, a_list, b_list, ref_list = [], [], [], []
    m_rng = np.random.default_rng(20265503)
    for f3 in range(8):
        aa = _rand_u32(m_rng, n_per_op)
        bb = _rand_u32(m_rng, n_per_op)
        for j in range(n_per_op):
            f3_list.append(f3)
            a_list.append(int(aa[j]))
            b_list.append(int(bb[j]))
            ref_list.append(eval_rv32m(f3, int(aa[j]), int(bb[j])))
    with torch.no_grad():
        pred_t, _ = mdu_model.run_closed_loop_batch(
            torch.tensor(f3_list, dtype=torch.long, device=device),
            torch.tensor(a_list, dtype=torch.long, device=device),
            torch.tensor(b_list, dtype=torch.long, device=device),
        )
    ref_t = torch.tensor(ref_list, dtype=torch.long, device=device)
    mdu_acc = float((pred_t == ref_t).float().mean().item())
    assert mdu_acc >= 0.90, f"MDU closed-loop baseline acc unexpectedly low: {mdu_acc:.4f}"

    return {
        "oracle_mismatches": mismatches,
        "w4_clean_alu_acc": clean_alu_acc,
        "w4_clean_alu_n": n_chk,
        "resume_max_logit_diff": resume_diff,
        "resume_max_state_diff": state_diff,
        "mdu_closed_loop_acc": mdu_acc,
        "mdu_check_n": len(f3_list),
    }


# ---------------------------------------------------------------------------
# Test 5G: Macro-Op Fusion & Algebraic Cancellation Across Lanes
# ---------------------------------------------------------------------------


def _eval_causal_cancel_patch(
    model: LainVW4Core,
    base_batch: dict[str, np.ndarray],
    donor_batch: dict[str, np.ndarray],
    target_if_via_x5: np.ndarray,
    device: torch.device,
    *,
    patch_loop: int = 4,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Patch L0 bit tokens at `patch_loop` from donor into base (single-step AND clamped)."""
    n = int(base_batch["pc_base"].shape[0])
    l0_slots = lane_bit_slots(0)
    shifts = model._bit_shifts
    x1_true = base_batch["alu_out"][:, 1]

    res = {}
    for mode in ("single_step", "clamped"):
        l0_matches_donor = np.zeros(n, dtype=np.uint8)
        l1_matches_clean_x1 = np.zeros(n, dtype=np.uint8)
        l1_matches_via_x5 = np.zeros(n, dtype=np.uint8)
        l1_bit_match_clean = np.zeros(n, dtype=np.float32)
        l1_bit_match_via_x5 = np.zeros(n, dtype=np.float32)

        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            b_t = numpy_w4_batch_to_torch(slice_batch(base_batch, slice(s, e)), device)
            d_t = numpy_w4_batch_to_torch(slice_batch(donor_batch, slice(s, e)), device)
            b_pref = prepare_clean_prefix(model, b_t["pc_base"], b_t["insts"], b_t["rs1_vals"], b_t["rs2_vals"])
            d_pref = prepare_clean_prefix(model, d_t["pc_base"], d_t["insts"], d_t["rs1_vals"], d_t["rs2_vals"])

            st_idx = patch_loop * len(model.sublayers)
            donor_l0_slice = d_pref.states[st_idx][:, l0_slots, :].detach().clone()
            w_patched = b_pref.states[st_idx].clone()
            w_patched[:, l0_slots, :] = donor_l0_slice

            out_p, _ = _resume_from_state(
                model,
                b_pref,
                w_patched,
                start_loop=patch_loop,
                patch_idx=l0_slots if mode == "clamped" else None,
                patch_vals=donor_l0_slice if mode == "clamped" else None,
            )
            preds = model.decode_predictions(out_p)
            p_l0 = preds["alu_out"][:, 0].cpu().numpy().astype(np.uint32)
            p_l1 = preds["alu_out"][:, 1].cpu().numpy().astype(np.uint32)
            d_l0 = donor_batch["alu_out"][s:e, 0]
            c_l1 = x1_true[s:e]
            v_l1 = target_if_via_x5[s:e]

            l0_matches_donor[s:e] = (p_l0 == d_l0).astype(np.uint8)
            l1_matches_clean_x1[s:e] = (p_l1 == c_l1).astype(np.uint8)
            l1_matches_via_x5[s:e] = (p_l1 == v_l1).astype(np.uint8)

            for k in range(32):
                p_k = (p_l1 >> k) & 1
                l1_bit_match_clean[s:e] += (p_k == ((c_l1 >> k) & 1)).astype(np.float32)
                l1_bit_match_via_x5[s:e] += (p_k == ((v_l1 >> k) & 1)).astype(np.float32)
            l1_bit_match_clean[s:e] /= 32.0
            l1_bit_match_via_x5[s:e] /= 32.0

        res[mode] = {
            "patch_loop": patch_loop,
            "l0_matches_donor_x5": summarize_binary(l0_matches_donor),
            "l1_matches_clean_unpatched": summarize_binary(l1_matches_clean_x1),
            "l1_matches_via_x5": summarize_binary(l1_matches_via_x5),
            "l1_bit_acc_clean_unpatched": bootstrap_ci(l1_bit_match_clean, seed=11),
            "l1_bit_acc_via_x5": bootstrap_ci(l1_bit_match_via_x5, seed=12),
        }
    return res


def run_test_5g(model: LainVW4Core, device: torch.device, *, n: int = 256) -> dict[str, Any]:
    print(f"[5G] Macro-Op Fusion & Algebraic Cancellation (N={n})", flush=True)
    rng = np.random.default_rng(20265700)
    out: dict[str, Any] = {"n_per_condition": n, "registers_used": {"rd0": R0, "rd1": R1, "src1": R2, "src2": R3, "src3": R4}}

    # --- 5G.1: LUI + ADDI vs ADD + ADDI (random & low-12-zero carry-matched) ---
    pc_b = _make_pc_base(rng, n)
    hi20 = rng.integers(0, 1 << 20, size=n, dtype=np.uint64).astype(np.uint32)
    lo_pos = rng.integers(1, 2048, size=n, dtype=np.int64)
    lo_neg = rng.integers(-2048, 0, size=n, dtype=np.int64)
    lo_mix = np.where(np.arange(n) < n // 2, lo_pos, lo_neg)

    lui_insts = np.zeros((n, 4), dtype=np.uint32)
    add_rand_insts = np.zeros((n, 4), dtype=np.uint32)
    r1_zero = np.zeros((n, 4), dtype=np.uint32)
    r2_zero = np.zeros((n, 4), dtype=np.uint32)
    r1_add_rand = np.zeros((n, 4), dtype=np.uint32)
    r2_add_rand = np.zeros((n, 4), dtype=np.uint32)
    r1_add_low0 = np.zeros((n, 4), dtype=np.uint32)
    r2_add_low0 = np.zeros((n, 4), dtype=np.uint32)

    a_rand = _rand_u32(rng, n)
    b_rand = _rand_u32(rng, n)
    a_low = _rand_u32(rng, n)
    for i in range(n):
        lui_insts[i] = [enc_lui(R0, int(hi20[i])), enc_addi(R0, R0, int(lo_mix[i])), enc_nop(), enc_nop()]
        add_rand_insts[i] = [enc_add(R0, R2, R3), enc_addi(R0, R0, int(lo_mix[i])), enc_nop(), enc_nop()]
        r1_add_rand[i, 0] = a_rand[i]
        r2_add_rand[i, 0] = b_rand[i]
        # Force (a_low + b_low) == (hi20 << 12), matching LUI exact value distribution!
        target_l0 = (int(hi20[i]) << 12) & 0xFFFFFFFF
        r1_add_low0[i, 0] = a_low[i]
        r2_add_low0[i, 0] = np.uint32((target_l0 - int(a_low[i])) & 0xFFFFFFFF)

    lui_b = build_window_batch(pc_b, lui_insts, r1_zero, r2_zero)
    add_rand_b = build_window_batch(pc_b, add_rand_insts, r1_add_rand, r2_add_rand)
    add_low0_b = build_window_batch(pc_b, add_rand_insts, r1_add_low0, r2_add_low0)

    lui_m = collect_halfstep_metrics(model, lui_b, device)
    ar_m = collect_halfstep_metrics(model, add_rand_b, device)
    al0_m = collect_halfstep_metrics(model, add_low0_b, device)

    h_lui_l1 = _earliest_stable(lui_m["alu_ok"][:, :, 1].astype(bool))
    h_ar_l1 = _earliest_stable(ar_m["alu_ok"][:, :, 1].astype(bool))
    h_al0_l1 = _earliest_stable(al0_m["alu_ok"][:, :, 1].astype(bool))
    h_lui_l0 = _earliest_stable(lui_m["alu_ok"][:, :, 0].astype(bool))
    h_al0_l0 = _earliest_stable(al0_m["alu_ok"][:, :, 0].astype(bool))

    pos_mask = lo_mix > 0
    neg_mask = lo_mix < 0
    out["lui_addi"] = {
        "lui_addi_l0": _summarize_conv(h_lui_l0, lui_m["alu_ok"][-1, :, 0], seed=1),
        "lui_addi_l1": _summarize_conv(h_lui_l1, lui_m["alu_ok"][-1, :, 1], seed=2),
        "lui_addi_l1_lo_pos": _summarize_conv(h_lui_l1[pos_mask], lui_m["alu_ok"][-1, pos_mask, 1], seed=3),
        "lui_addi_l1_lo_neg": _summarize_conv(h_lui_l1[neg_mask], lui_m["alu_ok"][-1, neg_mask, 1], seed=4),
        "lui_addi_l1_margin": bootstrap_ci(lui_m["alu_min_m"][-1, :, 1], seed=5),
        "add_rand_addi_l1": _summarize_conv(h_ar_l1, ar_m["alu_ok"][-1, :, 1], seed=6),
        "add_rand_addi_l1_margin": bootstrap_ci(ar_m["alu_min_m"][-1, :, 1], seed=7),
        "add_low0_addi_l0": _summarize_conv(h_al0_l0, al0_m["alu_ok"][-1, :, 0], seed=8),
        "add_low0_addi_l1": _summarize_conv(h_al0_l1, al0_m["alu_ok"][-1, :, 1], seed=9),
        "add_low0_addi_l1_margin": bootstrap_ci(al0_m["alu_min_m"][-1, :, 1], seed=10),
        "paired_diff_lui_minus_add_rand_h": bootstrap_paired_diff(
            np.where(lui_m["alu_ok"][-1, :, 1] & ar_m["alu_ok"][-1, :, 1], h_lui_l1 - h_ar_l1, np.nan),
            np.zeros(n),
            seed=11,
        ),
        "paired_diff_lui_minus_add_low0_h": bootstrap_paired_diff(
            np.where(lui_m["alu_ok"][-1, :, 1] & al0_m["alu_ok"][-1, :, 1], h_lui_l1 - h_al0_l1, np.nan),
            np.zeros(n),
            seed=12,
        ),
    }

    # --- 5G.2: SLT + BNE vs ADD + BNE (generic & {0,1}-matched) ---
    pc_b2 = _make_pc_base(rng, n)
    off_b = 0x40
    slt_insts = np.zeros((n, 4), dtype=np.uint32)
    add_bne_insts = np.zeros((n, 4), dtype=np.uint32)
    r1_slt = np.zeros((n, 4), dtype=np.uint32)
    r2_slt = np.zeros((n, 4), dtype=np.uint32)
    r1_ab_gen = np.zeros((n, 4), dtype=np.uint32)
    r2_ab_gen = np.zeros((n, 4), dtype=np.uint32)
    r1_ab_01 = np.zeros((n, 4), dtype=np.uint32)
    r2_ab_01 = np.zeros((n, 4), dtype=np.uint32)

    for i in range(n):
        want_taken = i < (n // 2)
        slt_insts[i] = [enc_slt(R0, R2, R3), enc_bne(R0, 0, off_b), enc_nop(), enc_nop()]
        add_bne_insts[i] = [enc_add(R0, R2, R3), enc_bne(R0, 0, off_b), enc_nop(), enc_nop()]
        # Signed SLT pair
        av = int(rng.integers(-(1 << 30), 1 << 30))
        bv = int(rng.integers(-(1 << 30), 1 << 30))
        if want_taken and av >= bv:
            av, bv = min(av, bv) - 1, max(av, bv)
        elif (not want_taken) and av < bv:
            av, bv = max(av, bv), min(av, bv)
        r1_slt[i, 0] = np.uint32(av & 0xFFFFFFFF)
        r2_slt[i, 0] = np.uint32(bv & 0xFFFFFFFF)
        # ADD generic
        ag = int(_rand_u32(rng, 1)[0])
        if want_taken:
            bg = int(_rand_u32(rng, 1)[0])
            if ((ag + bg) & 0xFFFFFFFF) == 0:
                bg = (bg + 1) & 0xFFFFFFFF
        else:
            bg = (-ag) & 0xFFFFFFFF
        r1_ab_gen[i, 0] = np.uint32(ag)
        r2_ab_gen[i, 0] = np.uint32(bg)
        # ADD {0, 1} matched
        a01 = int(_rand_u32(rng, 1)[0])
        tgt01 = 1 if want_taken else 0
        b01 = (tgt01 - a01) & 0xFFFFFFFF
        r1_ab_01[i, 0] = np.uint32(a01)
        r2_ab_01[i, 0] = np.uint32(b01)

    slt_b = build_window_batch(pc_b2, slt_insts, r1_slt, r2_slt)
    ab_gen_b = build_window_batch(pc_b2, add_bne_insts, r1_ab_gen, r2_ab_gen)
    ab_01_b = build_window_batch(pc_b2, add_bne_insts, r1_ab_01, r2_ab_01)

    def _alt_pc(b: dict[str, np.ndarray]) -> np.ndarray:
        pc_taken = (b["pc_base"].astype(np.uint64) + 4 + off_b).astype(np.uint32)
        pc_fall = (b["pc_base"].astype(np.uint64) + 16).astype(np.uint32)
        return np.where(b["next_pc"] == pc_taken, pc_fall, pc_taken)

    slt_m = collect_halfstep_metrics(model, slt_b, device, pc_alt_targets=_alt_pc(slt_b))
    abg_m = collect_halfstep_metrics(model, ab_gen_b, device, pc_alt_targets=_alt_pc(ab_gen_b))
    ab01_m = collect_halfstep_metrics(model, ab_01_b, device, pc_alt_targets=_alt_pc(ab_01_b))

    def _pack_cmp_bne(m: dict[str, np.ndarray], seed_off: int) -> dict[str, Any]:
        h_l0 = _earliest_stable(m["alu_ok"][:, :, 0].astype(bool))
        h_com2 = _earliest_stable(m["commit_ok"][:, :, 2].astype(bool))
        h_pc = _earliest_stable(m["pc_ok"].astype(bool))
        h_pcsel = _earliest_stable(m["pc_select_ok"].astype(bool))
        both = m["alu_ok"][-1, :, 0].astype(bool) & m["pc_ok"][-1].astype(bool)
        return {
            "l0_alu": _summarize_conv(h_l0, m["alu_ok"][-1, :, 0], seed=seed_off),
            "l1_branch_taken_commit2": _summarize_conv(h_com2, m["commit_ok"][-1, :, 2], seed=seed_off + 1),
            "l1_pc_select": _summarize_conv(h_pcsel, m["pc_select_ok"][-1], seed=seed_off + 2),
            "next_pc_exact": _summarize_conv(h_pc, m["pc_ok"][-1], seed=seed_off + 3),
            "next_pc_margin": bootstrap_ci(m["pc_min_m"][-1], seed=seed_off + 4),
            "lag_pc_minus_l0_h": bootstrap_paired_diff(h_pc[both], h_l0[both], seed=seed_off + 5),
        }

    out["slt_bne"] = {
        "slt_bne": _pack_cmp_bne(slt_m, 20),
        "add_bne_generic": _pack_cmp_bne(abg_m, 30),
        "add_bne_01_matched": _pack_cmp_bne(ab01_m, 40),
        "paired_diff_slt_minus_addgen_pc_h": bootstrap_paired_diff(
            np.where(slt_m["pc_ok"][-1] & abg_m["pc_ok"][-1], _earliest_stable(slt_m["pc_ok"].astype(bool)) - _earliest_stable(abg_m["pc_ok"].astype(bool)), np.nan),
            np.zeros(n),
            seed=50,
        ),
        "paired_diff_slt_minus_add01_pc_h": bootstrap_paired_diff(
            np.where(slt_m["pc_ok"][-1] & ab01_m["pc_ok"][-1], _earliest_stable(slt_m["pc_ok"].astype(bool)) - _earliest_stable(ab01_m["pc_ok"].astype(bool)), np.nan),
            np.zeros(n),
            seed=51,
        ),
    }

    # --- 5G.3: ADDI + LW(0) vs ADD + LW(0) (exact same L0 value) ---
    pc_b3 = _make_pc_base(rng, n)
    base_v = _rand_u32(rng, n)
    imm_off = rng.integers(-2048, 2048, size=n, dtype=np.int64)
    # Avoid 0 so ADDI actually computes
    imm_off = np.where(imm_off == 0, 16, imm_off)
    add_a3 = _rand_u32(rng, n)
    addi_lw_insts = np.zeros((n, 4), dtype=np.uint32)
    add_lw_insts = np.zeros((n, 4), dtype=np.uint32)
    r1_al = np.zeros((n, 4), dtype=np.uint32)
    r2_al = np.zeros((n, 4), dtype=np.uint32)
    r1_ad = np.zeros((n, 4), dtype=np.uint32)
    r2_ad = np.zeros((n, 4), dtype=np.uint32)
    for i in range(n):
        addi_lw_insts[i] = [enc_addi(R0, R2, int(imm_off[i])), enc_lw(R1, R0, 0), enc_nop(), enc_nop()]
        add_lw_insts[i] = [enc_add(R0, R2, R3), enc_lw(R1, R0, 0), enc_nop(), enc_nop()]
        r1_al[i, 0] = base_v[i]
        tgt = (int(base_v[i]) + _signed12(int(imm_off[i]))) & 0xFFFFFFFF
        r1_ad[i, 0] = add_a3[i]
        r2_ad[i, 0] = np.uint32((tgt - int(add_a3[i])) & 0xFFFFFFFF)

    al_b = build_window_batch(pc_b3, addi_lw_insts, r1_al, r2_al)
    ad_b = build_window_batch(pc_b3, add_lw_insts, r1_ad, r2_ad)
    al_m = collect_halfstep_metrics(model, al_b, device)
    ad_m = collect_halfstep_metrics(model, ad_b, device)
    h_al_l0 = _earliest_stable(al_m["alu_ok"][:, :, 0].astype(bool))
    h_al_l1 = _earliest_stable(al_m["alu_ok"][:, :, 1].astype(bool))
    h_ad_l0 = _earliest_stable(ad_m["alu_ok"][:, :, 0].astype(bool))
    h_ad_l1 = _earliest_stable(ad_m["alu_ok"][:, :, 1].astype(bool))
    out["addi_lw"] = {
        "addi_lw_l0": _summarize_conv(h_al_l0, al_m["alu_ok"][-1, :, 0], seed=60),
        "addi_lw_l1_memaddr": _summarize_conv(h_al_l1, al_m["alu_ok"][-1, :, 1], seed=61),
        "addi_lw_l1_margin": bootstrap_ci(al_m["alu_min_m"][-1, :, 1], seed=62),
        "add_lw_l0": _summarize_conv(h_ad_l0, ad_m["alu_ok"][-1, :, 0], seed=63),
        "add_lw_l1_memaddr": _summarize_conv(h_ad_l1, ad_m["alu_ok"][-1, :, 1], seed=64),
        "add_lw_l1_margin": bootstrap_ci(ad_m["alu_min_m"][-1, :, 1], seed=65),
        "paired_diff_addi_minus_add_l1_h": bootstrap_paired_diff(
            np.where(al_m["alu_ok"][-1, :, 1] & ad_m["alu_ok"][-1, :, 1], h_al_l1 - h_ad_l1, np.nan),
            np.zeros(n),
            seed=66,
        ),
    }

    # --- 5G.4: Inverse-Op Algebraic Cancellation + Causal Patching ---
    pc_b4 = _make_pc_base(rng, n)
    x1 = _rand_u32(rng, n)
    x2 = _rand_u32(rng, n)
    x2_d = _rand_u32(rng, n)
    x2_d = np.where(x2_d == x2, x2 ^ np.uint32(0xA5A5A5A5), x2_d)
    x1_d = _rand_u32(rng, n)
    x1_d = np.where(x1_d == x1, x1 ^ np.uint32(0x5A5A5A5A), x1_d)
    x3 = _rand_u32(rng, n)

    def _make_cancel_pair(op_name: str, cancel: bool, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> dict[str, np.ndarray]:
        insts = np.zeros((n, 4), dtype=np.uint32)
        r1 = np.zeros((n, 4), dtype=np.uint32)
        r2 = np.zeros((n, 4), dtype=np.uint32)
        for i in range(n):
            second_reg = R3 if cancel else R4
            if op_name == "xor":
                insts[i] = [enc_xor(R0, R2, R3), enc_xor(R1, R0, second_reg), enc_nop(), enc_nop()]
            else:
                insts[i] = [enc_add(R0, R2, R3), enc_sub(R1, R0, second_reg), enc_nop(), enc_nop()]
            r1[i, 0] = v1[i]
            r2[i, 0] = v2[i]
            r2[i, 1] = v2[i] if cancel else v3[i]
        return build_window_batch(pc_b4, insts, r1, r2)

    cancel_out: dict[str, Any] = {}
    for op_name in ("xor", "addsub"):
        b_can = _make_cancel_pair(op_name, True, x1, x2, x3)
        b_noc = _make_cancel_pair(op_name, False, x1, x2, x3)
        d_can_x2 = _make_cancel_pair(op_name, True, x1, x2_d, x3)
        d_can_x1 = _make_cancel_pair(op_name, True, x1_d, x2, x3)
        d_noc_x2 = _make_cancel_pair(op_name, False, x1, x2_d, x3)

        m_can = collect_halfstep_metrics(model, b_can, device)
        m_noc = collect_halfstep_metrics(model, b_noc, device)
        h_can_l1 = _earliest_stable(m_can["alu_ok"][:, :, 1].astype(bool))
        h_noc_l1 = _earliest_stable(m_noc["alu_ok"][:, :, 1].astype(bool))
        h_can_l0 = _earliest_stable(m_can["alu_ok"][:, :, 0].astype(bool))
        h_noc_l0 = _earliest_stable(m_noc["alu_ok"][:, :, 0].astype(bool))

        if op_name == "xor":
            via_x5_dx2 = (d_can_x2["alu_out"][:, 0] ^ x2).astype(np.uint32)
            via_x5_dx1 = (d_can_x1["alu_out"][:, 0] ^ x2).astype(np.uint32)
            via_x5_noc = (d_noc_x2["alu_out"][:, 0] ^ x3).astype(np.uint32)
        else:
            via_x5_dx2 = ((d_can_x2["alu_out"][:, 0].astype(np.int64) - x2.astype(np.int64)) & 0xFFFFFFFF).astype(np.uint32)
            via_x5_dx1 = ((d_can_x1["alu_out"][:, 0].astype(np.int64) - x2.astype(np.int64)) & 0xFFFFFFFF).astype(np.uint32)
            via_x5_noc = ((d_noc_x2["alu_out"][:, 0].astype(np.int64) - x3.astype(np.int64)) & 0xFFFFFFFF).astype(np.uint32)

        cancel_out[op_name] = {
            "cancel_l0": _summarize_conv(h_can_l0, m_can["alu_ok"][-1, :, 0], seed=70),
            "cancel_l1": _summarize_conv(h_can_l1, m_can["alu_ok"][-1, :, 1], seed=71),
            "cancel_l1_margin": bootstrap_ci(m_can["alu_min_m"][-1, :, 1], seed=72),
            "nocancel_l0": _summarize_conv(h_noc_l0, m_noc["alu_ok"][-1, :, 0], seed=73),
            "nocancel_l1": _summarize_conv(h_noc_l1, m_noc["alu_ok"][-1, :, 1], seed=74),
            "nocancel_l1_margin": bootstrap_ci(m_noc["alu_min_m"][-1, :, 1], seed=75),
            "paired_diff_cancel_minus_nocancel_l1_h": bootstrap_paired_diff(
                np.where(m_can["alu_ok"][-1, :, 1] & m_noc["alu_ok"][-1, :, 1], h_can_l1 - h_noc_l1, np.nan),
                np.zeros(n),
                seed=76,
            ),
            "causal_patch_t4_cancel_diff_x2": _eval_causal_cancel_patch(
                model, b_can, d_can_x2, via_x5_dx2, device, patch_loop=4
            ),
            "causal_patch_t4_cancel_diff_x1": _eval_causal_cancel_patch(
                model, b_can, d_can_x1, via_x5_dx1, device, patch_loop=4
            ),
            "causal_patch_t4_nocancel_diff_x2_ctrl": _eval_causal_cancel_patch(
                model, b_noc, d_noc_x2, via_x5_noc, device, patch_loop=4
            ),
        }
    out["algebraic_cancellation"] = cancel_out
    return out


# ---------------------------------------------------------------------------
# Test 5H: Shifter Microarchitecture (Barrel Crossbar vs Log 5-Stage vs Serial)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _capture_l0_bit_sa_maps(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    chunk_size: int = 32,
) -> np.ndarray:
    """Return mean SA attention maps over L0 bit slots: shape `[2, 8, 12, 32, 32]`."""
    n = int(batch_np["pc_base"].shape[0])
    loops = model.config.num_loops
    n_heads = model.config.n_heads
    l0 = lane_bit_slots(0)
    accum = np.zeros((2, n_heads, loops, 32, 32), dtype=np.float64)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        for sub in (0, 1):
            req = [(sub, h) for h in range(n_heads)]
            _, extras = run_w4_intervened(
                model,
                bt["pc_base"],
                bt["insts"],
                bt["rs1_vals"],
                bt["rs2_vals"],
                return_sa_weights_for=req,
            )
            sw = extras["sa_weights"]
            for h in range(n_heads):
                # [T, bs, 172, 172] -> sum over batch of [T, 32, 32]
                mat = sw[(sub, h)][:, :, l0, :][:, :, :, l0].double().sum(dim=1).cpu().numpy()
                accum[sub, h] += mat
    return (accum / float(n)).astype(np.float32)


def _diag_mass(mat: np.ndarray, offset: int) -> float:
    """Mean Attn[k_dst, k_dst - offset] over valid k_dst in [offset..31] (or [0..31+offset])."""
    if offset >= 0:
        idx = np.arange(offset, 32)
        return float(mat[idx, idx - offset].mean())
    idx = np.arange(0, 32 + offset)
    return float(mat[idx, idx - offset].mean())


def run_test_5h(model: LainVW4Core, device: torch.device, *, n: int = 128, n_attn: int = 64) -> dict[str, Any]:
    print(f"[5H] Shifter Microarchitecture (N={n}, n_attn={n_attn})", flush=True)
    rng = np.random.default_rng(20265800)
    shamts = [0, 1, 2, 3, 4, 7, 8, 15, 16, 24, 31]
    ops = [
        ("sll", True, lambda sh: enc_sll(R0, R1, R2)),
        ("srl", True, lambda sh: enc_srl(R0, R1, R2)),
        ("sra", True, lambda sh: enc_sra(R0, R1, R2)),
        ("slli", False, lambda sh: enc_slli(R0, R1, sh)),
        ("srli", False, lambda sh: enc_srli(R0, R1, sh)),
        ("srai", False, lambda sh: enc_srai(R0, R1, sh)),
    ]

    per_op: dict[str, Any] = {}
    all_sh, all_pop, all_h, all_m, all_reg = [], [], [], [], []
    for op_name, is_reg, enc_fn in ops:
        op_rows = {}
        op_sh, op_pop, op_h, op_m = [], [], [], []
        for sh in shamts:
            pc_b = _make_pc_base(rng, n)
            insts = np.zeros((n, 4), dtype=np.uint32)
            r1 = np.zeros((n, 4), dtype=np.uint32)
            r2 = np.zeros((n, 4), dtype=np.uint32)
            vals = _rand_u32(rng, n)
            # Ensure 50% negative (MSB=1) so SRA differs meaningfully from SRL
            neg_half = np.arange(n) < (n // 2)
            vals = np.where(neg_half, vals | np.uint32(0x80000000), vals & np.uint32(0x7FFFFFFF))
            ins = enc_fn(sh)
            for i in range(n):
                insts[i] = [ins, enc_nop(), enc_nop(), enc_nop()]
                r1[i, 0] = vals[i]
                if is_reg:
                    r2[i, 0] = np.uint32(sh)
            batch = build_window_batch(pc_b, insts, r1, r2)
            m = collect_halfstep_metrics(model, batch, device)
            ok_final = m["alu_ok"][-1, :, 0].astype(bool)
            h_conv = _earliest_stable(m["alu_ok"][:, :, 0].astype(bool))
            min_m = m["alu_min_m"][-1, :, 0]
            op_rows[str(sh)] = {
                "shamt": sh,
                "popcount": int(sh).bit_count(),
                **_summarize_conv(h_conv, ok_final, seed=sh + 100),
                "min_margin": bootstrap_ci(min_m, seed=sh + 200),
                "mean_margin": bootstrap_ci(m["alu_mean_m"][-1, :, 0], seed=sh + 300),
            }
            if ok_final.any():
                idx = np.where(ok_final)[0]
                op_sh.extend([sh] * len(idx))
                op_pop.extend([int(sh).bit_count()] * len(idx))
                op_h.extend(h_conv[idx].tolist())
                op_m.extend(min_m[idx].tolist())
                all_sh.extend([sh] * len(idx))
                all_pop.extend([int(sh).bit_count()] * len(idx))
                all_h.extend(h_conv[idx].tolist())
                all_m.extend(min_m[idx].tolist())
                all_reg.extend([1 if is_reg else 0] * len(idx))

        sh_a = np.asarray(op_sh, dtype=np.float64)
        pop_a = np.asarray(op_pop, dtype=np.float64)
        h_a = np.asarray(op_h, dtype=np.float64)
        m_a = np.asarray(op_m, dtype=np.float64)
        nz = sh_a > 0
        per_op[op_name] = {
            "is_reg_shift": is_reg,
            "by_shamt": op_rows,
            "corr_all_h_vs_shamt": bootstrap_correlation_and_slope(sh_a, h_a, n_boot=1000, seed=1),
            "corr_all_h_vs_popcount": bootstrap_correlation_and_slope(pop_a, h_a, n_boot=1000, seed=2),
            "corr_nz_h_vs_shamt": bootstrap_correlation_and_slope(sh_a[nz], h_a[nz], n_boot=1000, seed=3),
            "corr_nz_h_vs_popcount": bootstrap_correlation_and_slope(pop_a[nz], h_a[nz], n_boot=1000, seed=4),
            "corr_nz_margin_vs_shamt": bootstrap_correlation_and_slope(sh_a[nz], m_a[nz], n_boot=1000, seed=5),
            "corr_nz_margin_vs_popcount": bootstrap_correlation_and_slope(pop_a[nz], m_a[nz], n_boot=1000, seed=6),
        }

    sh_all = np.asarray(all_sh, dtype=np.float64)
    pop_all = np.asarray(all_pop, dtype=np.float64)
    h_all = np.asarray(all_h, dtype=np.float64)
    m_all = np.asarray(all_m, dtype=np.float64)
    reg_all = np.asarray(all_reg, dtype=np.float64)
    nz_all = sh_all > 0

    pooled = {
        "corr_all_h_vs_shamt": bootstrap_correlation_and_slope(sh_all, h_all, n_boot=1000, seed=11),
        "corr_all_h_vs_popcount": bootstrap_correlation_and_slope(pop_all, h_all, n_boot=1000, seed=12),
        "corr_nz_h_vs_shamt": bootstrap_correlation_and_slope(sh_all[nz_all], h_all[nz_all], n_boot=1000, seed=13),
        "corr_nz_h_vs_popcount": bootstrap_correlation_and_slope(pop_all[nz_all], h_all[nz_all], n_boot=1000, seed=14),
        "corr_nz_margin_vs_shamt": bootstrap_correlation_and_slope(sh_all[nz_all], m_all[nz_all], n_boot=1000, seed=15),
        "corr_nz_margin_vs_popcount": bootstrap_correlation_and_slope(pop_all[nz_all], m_all[nz_all], n_boot=1000, seed=16),
        "reg_h_conv_mean": float(h_all[reg_all == 1].mean()),
        "imm_h_conv_mean": float(h_all[reg_all == 0].mean()),
    }

    # --- Per-head SA bit-to-bit attention map analysis on SLL ---
    attn_shamts = [1, 2, 4, 8, 16, 19, 31]
    p2_list = [1, 2, 4, 8, 16]
    attn_maps: dict[int, np.ndarray] = {}
    attn_summary: dict[str, Any] = {}
    for sh in attn_shamts:
        pc_b = _make_pc_base(rng, n_attn)
        insts = np.zeros((n_attn, 4), dtype=np.uint32)
        r1 = np.zeros((n_attn, 4), dtype=np.uint32)
        r2 = np.zeros((n_attn, 4), dtype=np.uint32)
        vals = _rand_u32(rng, n_attn)
        for i in range(n_attn):
            insts[i] = [enc_sll(R0, R1, R2), enc_nop(), enc_nop(), enc_nop()]
            r1[i, 0] = vals[i]
            r2[i, 0] = np.uint32(sh)
        batch = build_window_batch(pc_b, insts, r1, r2)
        amap = _capture_l0_bit_sa_maps(model, batch, device, chunk_size=min(32, n_attn))
        attn_maps[sh] = amap

        # Score every (sub, head, loop) for direct offset `sh` vs power-of-2 offsets vs best offset
        direct_peaks = []
        p2_peaks: dict[str, dict[str, Any]] = {}
        for sub in (0, 1):
            for h in range(8):
                best_d_val = -1.0
                best_d_loop = 0
                for t in range(model.config.num_loops):
                    v = _diag_mass(amap[sub, h, t], sh)
                    if v > best_d_val:
                        best_d_val = v
                        best_d_loop = t + 1
                direct_peaks.append({
                    "head": f"S{sub}.SA.H{h}",
                    "best_loop": best_d_loop,
                    "direct_mass": best_d_val,
                })
        direct_peaks.sort(key=lambda r: r["direct_mass"], reverse=True)

        for d in p2_list:
            best = {"head": "", "best_loop": 0, "mass": -1.0, "active_in_shamt": bool(sh & d)}
            for sub in (0, 1):
                for h in range(8):
                    for t in range(model.config.num_loops):
                        v = _diag_mass(amap[sub, h, t], d)
                        if v > best["mass"]:
                            best = {
                                "head": f"S{sub}.SA.H{h}",
                                "best_loop": t + 1,
                                "mass": v,
                                "active_in_shamt": bool(sh & d),
                            }
            p2_peaks[str(d)] = best

        # For composite shifts (19, 31): check loop profile of best direct head vs active p2 heads
        best_overall_diag = {"head": "", "loop": 0, "offset": 0, "mass": -1.0}
        for sub in (0, 1):
            for h in range(8):
                for t in range(model.config.num_loops):
                    for off in range(1, 32):
                        v = _diag_mass(amap[sub, h, t], off)
                        if v > best_overall_diag["mass"]:
                            best_overall_diag = {"head": f"S{sub}.SA.H{h}", "loop": t + 1, "offset": off, "mass": v}

        attn_summary[str(sh)] = {
            "shamt": sh,
            "active_p2": [d for d in p2_list if (sh & d) != 0],
            "top3_direct_heads": direct_peaks[:3],
            "p2_stage_peaks": p2_peaks,
            "best_positive_offset_overall": best_overall_diag,
        }

    # Power-of-2 head selectivity matrix: for each head & d in {1,2,4,8,16},
    # max_t mean(mass when bit d set) vs max_t mean(mass when bit d clear)
    p2_selectivity: dict[str, list[dict[str, Any]]] = {}
    for d in p2_list:
        on_sh = [s for s in attn_shamts if (s & d) != 0]
        off_sh = [s for s in attn_shamts if (s & d) == 0]
        rows = []
        for sub in (0, 1):
            for h in range(8):
                best_diff = -10.0
                best_row = None
                for t in range(model.config.num_loops):
                    m_on = float(np.mean([_diag_mass(attn_maps[s][sub, h, t], d) for s in on_sh]))
                    m_off = float(np.mean([_diag_mass(attn_maps[s][sub, h, t], d) for s in off_sh]))
                    if (m_on - m_off) > best_diff:
                        best_diff = m_on - m_off
                        best_row = {
                            "head": f"S{sub}.SA.H{h}",
                            "best_loop": t + 1,
                            "mass_when_bit_set": m_on,
                            "mass_when_bit_clear": m_off,
                            "selectivity_delta": best_diff,
                        }
                assert best_row is not None
                rows.append(best_row)
        rows.sort(key=lambda r: r["selectivity_delta"], reverse=True)
        p2_selectivity[str(d)] = rows[:4]

    # Direct-hop profile for SLL 19 and 31 across loops 1..12 (max over all 16 heads at each loop)
    composite_loop_profiles = {}
    for sh in (19, 31):
        prof = []
        for t in range(model.config.num_loops):
            direct_max = max(_diag_mass(attn_maps[sh][sub, h, t], sh) for sub in (0, 1) for h in range(8))
            p2_max = {
                str(d): max(_diag_mass(attn_maps[sh][sub, h, t], d) for sub in (0, 1) for h in range(8))
                for d in p2_list
            }
            prof.append({"loop": t + 1, "max_direct_mass": direct_max, "max_p2_mass": p2_max})
        composite_loop_profiles[str(sh)] = prof

    return {
        "n_per_cell": n,
        "n_attn": n_attn,
        "shamts": shamts,
        "pooled": pooled,
        "per_op": per_op,
        "sll_attn_by_shamt": attn_summary,
        "sll_p2_head_selectivity_top4": p2_selectivity,
        "sll_composite_loop_profiles": composite_loop_profiles,
    }


# ---------------------------------------------------------------------------
# Test 5I: Comparator Microarchitecture (Subtractor-Reuse vs MSB-First Parallel)
# ---------------------------------------------------------------------------


def _make_cmp_kdiff_batch(
    rng: np.random.Generator,
    op_name: str,
    k_diff: int,
    n: int,
    off_b: int = 0x40,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    pc_b = _make_pc_base(rng, n)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = np.zeros((n, 4), dtype=np.uint32)
    r2 = np.zeros((n, 4), dtype=np.uint32)
    bit_mask = np.uint32(1 << k_diff)
    a = _rand_u32(rng, n)
    if op_name == "beq":
        eq_mask = np.arange(n) < (n // 2)
        b = np.where(eq_mask, a, a ^ bit_mask)
        ins = enc_beq(R2, R3, off_b)
        for i in range(n):
            insts[i] = [ins, enc_nop(), enc_nop(), enc_nop()]
            r1[i, 0] = a[i]
            r2[i, 0] = b[i]
        batch = build_window_batch(pc_b, insts, r1, r2)
        pc_t = (batch["pc_base"].astype(np.uint64) + off_b).astype(np.uint32)
        pc_f = (batch["pc_base"].astype(np.uint64) + 16).astype(np.uint32)
        alt = np.where(batch["next_pc"] == pc_t, pc_f, pc_t)
        return batch, alt

    # Balance a_k = 0 for first half, a_k = 1 for second half
    ak1 = np.arange(n) >= (n // 2)
    a = np.where(ak1, a | bit_mask, a & (~bit_mask))
    b = a ^ bit_mask
    if op_name == "sltu":
        ins = enc_sltu(R0, R2, R3)
    elif op_name == "slt":
        ins = enc_slt(R0, R2, R3)
    elif op_name == "bltu":
        ins = enc_bltu(R2, R3, off_b)
    else:
        raise ValueError(op_name)
    for i in range(n):
        insts[i] = [ins, enc_nop(), enc_nop(), enc_nop()]
        r1[i, 0] = a[i]
        r2[i, 0] = b[i]
    batch = build_window_batch(pc_b, insts, r1, r2)
    alt = None
    if op_name == "bltu":
        pc_t = (batch["pc_base"].astype(np.uint64) + off_b).astype(np.uint32)
        pc_f = (batch["pc_base"].astype(np.uint64) + 16).astype(np.uint32)
        alt = np.where(batch["next_pc"] == pc_t, pc_f, pc_t)
    return batch, alt


def _make_sub_borrow_batch(rng: np.random.Generator, n: int, borrow_bits: int = 24) -> dict[str, np.ndarray]:
    pc_b = _make_pc_base(rng, n)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = np.zeros((n, 4), dtype=np.uint32)
    r2 = np.zeros((n, 4), dtype=np.uint32)
    low_mask = ((1 << borrow_bits) - 1) & 0xFFFFFFFF
    for i in range(n):
        prop_bits = int(rng.integers(0, 1 << borrow_bits, dtype=np.uint64)) & (~1)
        hi_a = int(rng.integers(0, 1 << (32 - borrow_bits), dtype=np.uint64))
        hi_b = int(rng.integers(0, 1 << (32 - borrow_bits), dtype=np.uint64))
        # Ensure bit `borrow_bits` flips visibly from borrow
        if hi_a == hi_b:
            hi_b ^= 1
        a = ((hi_a << borrow_bits) | (prop_bits & low_mask)) & 0xFFFFFFFF
        b = ((hi_b << borrow_bits) | ((prop_bits | 1) & low_mask)) & 0xFFFFFFFF
        insts[i] = [enc_sub(R0, R2, R3), enc_nop(), enc_nop(), enc_nop()]
        r1[i, 0] = np.uint32(a)
        r2[i, 0] = np.uint32(b)
    return build_window_batch(pc_b, insts, r1, r2)


def run_test_5i(
    model: LainVW4Core,
    device: torch.device,
    calib_means: dict[tuple[int, str], torch.Tensor],
    *,
    n_kdiff: int = 128,
    n_ablate: int = 256,
) -> dict[str, Any]:
    print(f"[5I] Comparator Microarchitecture (n_kdiff={n_kdiff}, n_ablate={n_ablate})", flush=True)
    rng = np.random.default_rng(20265900)
    k_diffs = [0, 4, 8, 12, 16, 20, 24, 28, 31]

    latency_by_op: dict[str, Any] = {}
    for op_name in ("sltu", "slt", "bltu", "beq"):
        rows = {}
        ks, hs, ms = [], [], []
        for k in k_diffs:
            batch, alt = _make_cmp_kdiff_batch(rng, op_name, k, n_kdiff)
            m = collect_halfstep_metrics(model, batch, device, pc_alt_targets=alt)
            if op_name in ("sltu", "slt"):
                ok_mat = m["alu_b0_ok"][:, :, 0].astype(bool)
                ok_full = m["alu_ok"][-1, :, 0].astype(bool)
                margin = m["alu_b0_m"][-1, :, 0]
            else:
                ok_mat = m["commit_ok"][:, :, 1].astype(bool)
                ok_full = m["pc_ok"][-1].astype(bool)
                margin = m["commit_m"][-1, :, 1]
            h_conv = _earliest_stable(ok_mat)
            entry = {
                "k_diff": k,
                "decision": _summarize_conv(h_conv, ok_mat[-1], seed=k + 10),
                "full_output_acc": summarize_binary(ok_full.astype(np.uint8)),
                "decision_margin": bootstrap_ci(margin, seed=k + 20),
            }
            if op_name in ("bltu", "beq"):
                h_pc = _earliest_stable(m["pc_ok"].astype(bool))
                entry["next_pc"] = _summarize_conv(h_pc, m["pc_ok"][-1], seed=k + 30)
                if op_name == "beq":
                    eq = np.arange(n_kdiff) < (n_kdiff // 2)
                    entry["decision_equal_only"] = _summarize_conv(h_conv[eq], ok_mat[-1, eq], seed=k + 40)
                    entry["decision_diff_only"] = _summarize_conv(h_conv[~eq], ok_mat[-1, ~eq], seed=k + 50)
            rows[str(k)] = entry
            if ok_mat[-1].any():
                idx = np.where(ok_mat[-1])[0]
                ks.extend([k] * len(idx))
                hs.extend(h_conv[idx].tolist())
                ms.extend(margin[idx].tolist())

        ks_a = np.asarray(ks, dtype=np.float64)
        hs_a = np.asarray(hs, dtype=np.float64)
        ms_a = np.asarray(ms, dtype=np.float64)
        latency_by_op[op_name] = {
            "by_k_diff": rows,
            "corr_h_vs_kdiff": bootstrap_correlation_and_slope(ks_a, hs_a, n_boot=1000, seed=1),
            "corr_margin_vs_kdiff": bootstrap_correlation_and_slope(ks_a, ms_a, n_boot=1000, seed=2),
        }

    # --- Causal Circuit Sharing: 16 SA-head mean ablations ---
    sub_b = _make_sub_borrow_batch(rng, n_ablate, borrow_bits=24)
    sltu_k0_b, _ = _make_cmp_kdiff_batch(rng, "sltu", 0, n_ablate)
    sltu_k31_b, _ = _make_cmp_kdiff_batch(rng, "sltu", 31, n_ablate)
    slt_k0_b, _ = _make_cmp_kdiff_batch(rng, "slt", 0, n_ablate)
    bltu_k0_b, _ = _make_cmp_kdiff_batch(rng, "bltu", 0, n_ablate)
    beq_k0_b, _ = _make_cmp_kdiff_batch(rng, "beq", 0, n_ablate)

    # XOR negative control (no borrow/carry)
    pc_x = _make_pc_base(rng, n_ablate)
    xor_insts = np.tile(np.array([enc_xor(R0, R2, R3), enc_nop(), enc_nop(), enc_nop()], dtype=np.uint32), (n_ablate, 1))
    r1_x = np.zeros((n_ablate, 4), dtype=np.uint32)
    r2_x = np.zeros((n_ablate, 4), dtype=np.uint32)
    r1_x[:, 0] = _rand_u32(rng, n_ablate)
    r2_x[:, 0] = _rand_u32(rng, n_ablate)
    xor_b = build_window_batch(pc_x, xor_insts, r1_x, r2_x)

    tasks = [
        ("sub_borrow24", sub_b, "alu0"),
        ("sltu_k0", sltu_k0_b, "alu0"),
        ("sltu_k31", sltu_k31_b, "alu0"),
        ("slt_k0", slt_k0_b, "alu0"),
        ("bltu_k0", bltu_k0_b, "pc"),
        ("beq_k0", beq_k0_b, "pc"),
        ("xor_ctrl", xor_b, "alu0"),
    ]

    def _score_task(b: dict[str, np.ndarray], metric_kind: str, ivs: list[HeadIntervention] | None) -> tuple[float, float]:
        ev = evaluate_batch_intervened(model, b, device, interventions=ivs, batch_size=256)
        if metric_kind == "alu0":
            return float(ev["lane_alu_ok"][:, 0].mean()), float(ev["lane_alu_min_margin"][:, 0].mean())
        return float(ev["pc_ok"].mean()), float(ev["window_min_margin"].mean())

    baselines = {nm: _score_task(b, mk, None) for nm, b, mk in tasks}
    head_table: dict[str, dict[str, Any]] = {}
    drops_acc: dict[str, list[float]] = {nm: [] for nm, _, _ in tasks}
    drops_margin: dict[str, list[float]] = {nm: [] for nm, _, _ in tasks}
    head_labels: list[str] = []

    for sub in (0, 1):
        mt = calib_means[(sub, "sa")]
        for h in range(8):
            lbl = f"S{sub}.SA.H{h}"
            head_labels.append(lbl)
            iv = [HeadIntervention(loop=None, sublayer=sub, kind="sa", head=h, mode="mean", mean_tensor=mt[:, h, :, :])]
            row: dict[str, Any] = {}
            for nm, b, mk in tasks:
                acc_i, mar_i = _score_task(b, mk, iv)
                da = baselines[nm][0] - acc_i
                dm = baselines[nm][1] - mar_i
                drops_acc[nm].append(da)
                drops_margin[nm].append(dm)
                row[nm] = {"acc": acc_i, "drop_acc": da, "margin": mar_i, "drop_margin": dm}
            head_table[lbl] = row

    # Top-4 SA heads for SUB_borrow24 (by drop_acc, tie-break drop_margin)
    sub_ranked = sorted(
        [(sub, h, f"S{sub}.SA.H{h}", head_table[f"S{sub}.SA.H{h}"]["sub_borrow24"]["drop_acc"], head_table[f"S{sub}.SA.H{h}"]["sub_borrow24"]["drop_margin"])
         for sub in (0, 1) for h in range(8)],
        key=lambda x: (x[3], x[4]),
        reverse=True,
    )
    top4 = sub_ranked[:4]
    top4_ivs = [
        HeadIntervention(loop=None, sublayer=sub, kind="sa", head=h, mode="mean", mean_tensor=calib_means[(sub, "sa")][:, h, :, :])
        for sub, h, _, _, _ in top4
    ]
    top4_joint = {}
    for nm, b, mk in tasks:
        acc_j, mar_j = _score_task(b, mk, top4_ivs)
        top4_joint[nm] = {
            "baseline_acc": baselines[nm][0],
            "joint_ablated_acc": acc_j,
            "drop_acc": baselines[nm][0] - acc_j,
            "baseline_margin": baselines[nm][1],
            "joint_ablated_margin": mar_j,
            "drop_margin": baselines[nm][1] - mar_j,
        }

    # Rank correlations across all 16 SA heads vs SUB_borrow24
    corr_vs_sub = {}
    sub_da = np.asarray(drops_acc["sub_borrow24"], dtype=np.float64)
    sub_dm = np.asarray(drops_margin["sub_borrow24"], dtype=np.float64)
    for nm, _, _ in tasks:
        if nm == "sub_borrow24":
            continue
        corr_vs_sub[nm] = {
            "drop_acc_spearman": float(spearman_rho(sub_da, np.asarray(drops_acc[nm]))),
            "drop_acc_pearson": float(pearson_r(sub_da, np.asarray(drops_acc[nm]))),
            "drop_margin_spearman": float(spearman_rho(sub_dm, np.asarray(drops_margin[nm]))),
            "drop_margin_pearson": float(pearson_r(sub_dm, np.asarray(drops_margin[nm]))),
        }

    return {
        "n_kdiff": n_kdiff,
        "n_ablate": n_ablate,
        "k_diffs": k_diffs,
        "latency_by_op": latency_by_op,
        "circuit_sharing": {
            "baselines": {k: {"acc": v[0], "margin": v[1]} for k, v in baselines.items()},
            "top4_sub_sa_heads": [{"label": x[2], "sub_drop_acc": x[3], "sub_drop_margin": x[4]} for x in top4],
            "joint_top4_sub_ablation": top4_joint,
            "head_importance_corr_vs_sub_borrow24": corr_vs_sub,
            "all_16_sa_heads": head_table,
        },
    }


# ---------------------------------------------------------------------------
# Test 5J: AGU (LW/SW) vs Integer ALU Separation & Store-Data Bypass
# ---------------------------------------------------------------------------


def _make_base_imm_carry(rng: np.random.Generator, n: int, l_carry: int) -> tuple[np.ndarray, np.ndarray]:
    bases = np.zeros(n, dtype=np.uint32)
    imms = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if l_carry == 0:
            imm = int(rng.integers(1, 2048))
            raw_base = int(_rand_u32(rng, 1)[0])
            base = raw_base & (~imm) & 0xFFFFFFFF
            assert _max_add_carry_len(base, imm) == 0
        elif l_carry in (16, 28):
            imm = int(rng.integers(1, 2048))
            low = ((1 << l_carry) - imm) & 0xFFFFFFFF
            hi_shift = l_carry + 1
            hi_bits = int(rng.integers(0, 1 << (32 - hi_shift)))
            base = ((hi_bits << hi_shift) | low) & 0xFFFFFFFF
            # bit `l_carry` is 0 so carry terminates exactly at bit `l_carry`
            assert ((base >> l_carry) & 1) == 0
            assert ((base + imm) & 0xFFFFFFFF) == (((hi_bits << hi_shift) | (1 << l_carry)) & 0xFFFFFFFF)
        else:
            raise ValueError(l_carry)
        bases[i] = np.uint32(base)
        imms[i] = imm
    return bases, imms


def run_test_5j(
    model: LainVW4Core,
    device: torch.device,
    calib_means: dict[tuple[int, str], torch.Tensor],
    *,
    n: int = 256,
) -> dict[str, Any]:
    print(f"[5J] AGU vs Integer ALU Separation & Store-Data Bypass (N={n})", flush=True)
    rng = np.random.default_rng(20266000)

    # (a) Identical (base, imm) across L_carry in {0, 16, 28}
    by_carry: dict[str, Any] = {}
    for l_carry in (0, 16, 28):
        pc_b = _make_pc_base(rng, n)
        bases, imms = _make_base_imm_carry(rng, n, l_carry)
        wdata = _rand_u32(rng, n)
        carry_lens = [_max_add_carry_len(int(bases[i]), int(imms[i])) for i in range(n)]

        def _make_op_batch(kind: str) -> dict[str, np.ndarray]:
            insts = np.zeros((n, 4), dtype=np.uint32)
            r1 = np.zeros((n, 4), dtype=np.uint32)
            r2 = np.zeros((n, 4), dtype=np.uint32)
            for i in range(n):
                if kind == "addi":
                    insts[i] = [enc_addi(R0, R1, int(imms[i])), enc_nop(), enc_nop(), enc_nop()]
                elif kind == "lw":
                    insts[i] = [enc_lw(R0, R1, int(imms[i])), enc_nop(), enc_nop(), enc_nop()]
                else:
                    insts[i] = [enc_sw(R2, R1, int(imms[i])), enc_nop(), enc_nop(), enc_nop()]
                    r2[i, 0] = wdata[i]
                r1[i, 0] = bases[i]
            return build_window_batch(pc_b, insts, r1, r2)

        addi_b = _make_op_batch("addi")
        lw_b = _make_op_batch("lw")
        sw_b = _make_op_batch("sw")
        # Sanity: identical target alu_out / mem_addr across all 3 ops
        assert np.array_equal(addi_b["alu_out"][:, 0], lw_b["alu_out"][:, 0])
        assert np.array_equal(addi_b["alu_out"][:, 0], sw_b["alu_out"][:, 0])

        am = collect_halfstep_metrics(model, addi_b, device)
        lm = collect_halfstep_metrics(model, lw_b, device)
        sm = collect_halfstep_metrics(model, sw_b, device)

        ha = _earliest_stable(am["alu_ok"][:, :, 0].astype(bool))
        hl = _earliest_stable(lm["alu_ok"][:, :, 0].astype(bool))
        hs = _earliest_stable(sm["alu_ok"][:, :, 0].astype(bool))
        hw = _earliest_stable(sm["mw_ok"][:, :, 0].astype(bool))

        by_carry[str(l_carry)] = {
            "actual_max_carry_mean": float(np.mean(carry_lens)),
            "addi_alu_out": {**_summarize_conv(ha, am["alu_ok"][-1, :, 0], seed=1), "min_margin": bootstrap_ci(am["alu_min_m"][-1, :, 0], seed=2)},
            "lw_mem_addr": {**_summarize_conv(hl, lm["alu_ok"][-1, :, 0], seed=3), "min_margin": bootstrap_ci(lm["alu_min_m"][-1, :, 0], seed=4)},
            "sw_mem_addr": {**_summarize_conv(hs, sm["alu_ok"][-1, :, 0], seed=5), "min_margin": bootstrap_ci(sm["alu_min_m"][-1, :, 0], seed=6)},
            "sw_mem_wdata": {**_summarize_conv(hw, sm["mw_ok"][-1, :, 0], seed=7), "min_margin": bootstrap_ci(sm["mw_min_m"][-1, :, 0], seed=8)},
            "diff_lw_minus_addi_h": bootstrap_paired_diff(
                np.where(lm["alu_ok"][-1, :, 0] & am["alu_ok"][-1, :, 0], hl - ha, np.nan), np.zeros(n), seed=9
            ),
            "diff_sw_minus_addi_h": bootstrap_paired_diff(
                np.where(sm["alu_ok"][-1, :, 0] & am["alu_ok"][-1, :, 0], hs - ha, np.nan), np.zeros(n), seed=10
            ),
        }

    # (b) RAW forwarding L0: ADD -> L1 AGU / Store-Data / ALU
    pc_r = _make_pc_base(rng, n)
    va = _rand_u32(rng, n)
    vb = _rand_u32(rng, n)
    vc = _rand_u32(rng, n)

    raw_specs = [
        ("raw_to_lw_addr", lambda: [enc_add(R0, R2, R3), enc_lw(R1, R0, 0), enc_nop(), enc_nop()], "alu"),
        ("raw_to_sw_addr", lambda: [enc_add(R0, R2, R3), enc_sw(R4, R0, 0), enc_nop(), enc_nop()], "alu"),
        ("raw_to_sw_data", lambda: [enc_add(R0, R2, R3), enc_sw(R0, R4, 0), enc_nop(), enc_nop()], "mw"),
        ("raw_to_addi0_alu", lambda: [enc_add(R0, R2, R3), enc_addi(R1, R0, 0), enc_nop(), enc_nop()], "alu"),
        ("raw_to_add_rs1", lambda: [enc_add(R0, R2, R3), enc_add(R1, R0, R4), enc_nop(), enc_nop()], "alu"),
        ("raw_to_add_rs2", lambda: [enc_add(R0, R2, R3), enc_add(R1, R4, R0), enc_nop(), enc_nop()], "alu"),
    ]
    raw_fwd_out: dict[str, Any] = {}
    for nm, ins_fn, out_field in raw_specs:
        insts = np.zeros((n, 4), dtype=np.uint32)
        r1 = np.zeros((n, 4), dtype=np.uint32)
        r2 = np.zeros((n, 4), dtype=np.uint32)
        for i in range(n):
            insts[i] = ins_fn()
            r1[i, 0] = va[i]
            r2[i, 0] = vb[i]
            if nm == "raw_to_sw_addr":
                r2[i, 1] = vc[i]
            elif nm == "raw_to_sw_data":
                r1[i, 1] = vc[i]
            elif nm == "raw_to_add_rs1":
                r2[i, 1] = vc[i]
            elif nm == "raw_to_add_rs2":
                r1[i, 1] = vc[i]
        b = build_window_batch(pc_r, insts, r1, r2)
        m = collect_halfstep_metrics(model, b, device)
        h_l0 = _earliest_stable(m["alu_ok"][:, :, 0].astype(bool))
        if out_field == "alu":
            h_l1 = _earliest_stable(m["alu_ok"][:, :, 1].astype(bool))
            ok_l1 = m["alu_ok"][-1, :, 1].astype(bool)
            mar_l1 = m["alu_min_m"][-1, :, 1]
        else:
            h_l1 = _earliest_stable(m["mw_ok"][:, :, 1].astype(bool))
            ok_l1 = m["mw_ok"][-1, :, 1].astype(bool)
            mar_l1 = m["mw_min_m"][-1, :, 1]
        both = m["alu_ok"][-1, :, 0].astype(bool) & ok_l1
        raw_fwd_out[nm] = {
            "target_field": out_field,
            "l0_add": _summarize_conv(h_l0, m["alu_ok"][-1, :, 0], seed=20),
            "l1_target": _summarize_conv(h_l1, ok_l1, seed=21),
            "l1_min_margin": bootstrap_ci(mar_l1, seed=22),
            "lag_l1_minus_l0_h": bootstrap_paired_diff(h_l1[both], h_l0[both], seed=23),
        }

    # (c) 16 SA-head individual mean ablation: ADDI vs LW vs SW (mem_addr & mem_wdata)
    pc_a = _make_pc_base(rng, n)
    b16, im16 = _make_base_imm_carry(rng, n // 2, 16)
    br = _rand_u32(rng, n - n // 2)
    imr = rng.integers(1, 2048, size=n - n // 2, dtype=np.int64)
    imr = np.where(rng.integers(0, 2, size=n - n // 2) == 0, imr, -imr)
    bases_m = np.concatenate([b16, br])
    imms_m = np.concatenate([im16, imr])
    wd_m = _rand_u32(rng, n)

    def _mk(kind: str) -> dict[str, np.ndarray]:
        insts = np.zeros((n, 4), dtype=np.uint32)
        r1 = np.zeros((n, 4), dtype=np.uint32)
        r2 = np.zeros((n, 4), dtype=np.uint32)
        for i in range(n):
            if kind == "addi":
                insts[i] = [enc_addi(R0, R1, int(imms_m[i])), enc_nop(), enc_nop(), enc_nop()]
            elif kind == "lw":
                insts[i] = [enc_lw(R0, R1, int(imms_m[i])), enc_nop(), enc_nop(), enc_nop()]
            else:
                insts[i] = [enc_sw(R2, R1, int(imms_m[i])), enc_nop(), enc_nop(), enc_nop()]
                r2[i, 0] = wd_m[i]
            r1[i, 0] = bases_m[i]
        return build_window_batch(pc_a, insts, r1, r2)

    ab_addi = _mk("addi")
    ab_lw = _mk("lw")
    ab_sw = _mk("sw")

    def _eval_alu_mw(b: dict[str, np.ndarray], ivs: list[HeadIntervention] | None) -> tuple[float, float, float, float]:
        ev = evaluate_batch_intervened(model, b, device, interventions=ivs, batch_size=256)
        alu_acc = float(ev["lane_alu_ok"][:, 0].mean())
        alu_mar = float(ev["lane_alu_min_margin"][:, 0].mean())
        # Compute mw_ok lane 0 from pred_mem_wdata vs target
        mw_ok0 = float((ev["pred_mem_wdata"][:, 0] == b["mem_wdata"][:, 0]).mean())
        mw_mar0 = float(ev["window_min_margin"].mean())
        return alu_acc, alu_mar, mw_ok0, mw_mar0

    base_addi = _eval_alu_mw(ab_addi, None)
    base_lw = _eval_alu_mw(ab_lw, None)
    base_sw = _eval_alu_mw(ab_sw, None)

    da_addi, da_lw, da_sw_addr, da_sw_wd = [], [], [], []
    dm_addi, dm_lw, dm_sw_addr = [], [], []
    head_rows = {}
    for sub in (0, 1):
        mt = calib_means[(sub, "sa")]
        for h in range(8):
            lbl = f"S{sub}.SA.H{h}"
            iv = [HeadIntervention(loop=None, sublayer=sub, kind="sa", head=h, mode="mean", mean_tensor=mt[:, h, :, :])]
            a1 = _eval_alu_mw(ab_addi, iv)
            a2 = _eval_alu_mw(ab_lw, iv)
            a3 = _eval_alu_mw(ab_sw, iv)
            da_addi.append(base_addi[0] - a1[0])
            da_lw.append(base_lw[0] - a2[0])
            da_sw_addr.append(base_sw[0] - a3[0])
            da_sw_wd.append(base_sw[2] - a3[2])
            dm_addi.append(base_addi[1] - a1[1])
            dm_lw.append(base_lw[1] - a2[1])
            dm_sw_addr.append(base_sw[1] - a3[1])
            head_rows[lbl] = {
                "addi_drop_acc": da_addi[-1],
                "lw_drop_acc": da_lw[-1],
                "sw_addr_drop_acc": da_sw_addr[-1],
                "sw_wdata_drop_acc": da_sw_wd[-1],
                "addi_drop_margin": dm_addi[-1],
                "lw_drop_margin": dm_lw[-1],
                "sw_addr_drop_margin": dm_sw_addr[-1],
            }

    pairs = {
        "addi_vs_lw_addr_drop_acc": bootstrap_correlation_and_slope(np.asarray(da_addi), np.asarray(da_lw), n_boot=1000, seed=1),
        "addi_vs_sw_addr_drop_acc": bootstrap_correlation_and_slope(np.asarray(da_addi), np.asarray(da_sw_addr), n_boot=1000, seed=2),
        "lw_vs_sw_addr_drop_acc": bootstrap_correlation_and_slope(np.asarray(da_lw), np.asarray(da_sw_addr), n_boot=1000, seed=3),
        "sw_addr_vs_sw_wdata_drop_acc": bootstrap_correlation_and_slope(np.asarray(da_sw_addr), np.asarray(da_sw_wd), n_boot=1000, seed=4),
        "addi_vs_lw_addr_drop_margin": bootstrap_correlation_and_slope(np.asarray(dm_addi), np.asarray(dm_lw), n_boot=1000, seed=5),
        "addi_vs_sw_addr_drop_margin": bootstrap_correlation_and_slope(np.asarray(dm_addi), np.asarray(dm_sw_addr), n_boot=1000, seed=6),
    }

    return {
        "n_per_condition": n,
        "by_carry_length": by_carry,
        "raw_forwarding_to_agu_vs_alu": raw_fwd_out,
        "sa_head_ablation": {
            "baselines": {
                "addi_alu_acc": base_addi[0],
                "lw_addr_acc": base_lw[0],
                "sw_addr_acc": base_sw[0],
                "sw_wdata_acc": base_sw[2],
            },
            "rank_correlations": pairs,
            "all_16_sa_heads": head_rows,
        },
    }


# ---------------------------------------------------------------------------
# Test 5K: Neural Self-Healing / Discrete Attractor Denoising
# ---------------------------------------------------------------------------


def _make_clean_alu_raw_batch(rng: np.random.Generator, n: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n_ind = n // 2
    pc_b = _make_pc_base(rng, n)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = _rand_u32(rng, (n, 4))
    r2 = _rand_u32(rng, (n, 4))
    is_raw = np.zeros(n, dtype=bool)
    rds = [R0, R1, R2, R3]
    s1s = [R4, R5, R6, R7]
    s2s = [R8, R9, R10, R11]
    for i in range(n):
        if i < n_ind:
            for w in range(4):
                op = int(rng.integers(0, 4))
                imm = int(rng.integers(-2048, 2048))
                insts[i, w] = [
                    enc_add(rds[w], s1s[w], s2s[w]),
                    enc_sub(rds[w], s1s[w], s2s[w]),
                    enc_xor(rds[w], s1s[w], s2s[w]),
                    enc_addi(rds[w], s1s[w], imm),
                ][op]
        else:
            is_raw[i] = True
            op0 = int(rng.integers(0, 3))
            op1 = int(rng.integers(0, 3))
            insts[i, 0] = [enc_add(R0, R4, R8), enc_sub(R0, R4, R8), enc_xor(R0, R4, R8)][op0]
            insts[i, 1] = [enc_add(R1, R0, R9), enc_sub(R1, R0, R9), enc_xor(R1, R0, R9)][op1]
            insts[i, 2] = enc_add(R2, R6, R10)
            insts[i, 3] = enc_xor(R3, R7, R11)
    return build_window_batch(pc_b, insts, r1, r2), is_raw


@torch.no_grad()
def run_test_5k(model: LainVW4Core, device: torch.device, *, n: int = 256) -> dict[str, Any]:
    print(f"[5K] Neural Self-Healing / Attractor Denoising (N={n})", flush=True)
    rng = np.random.default_rng(20266100)
    batch, is_raw = _make_clean_alu_raw_batch(rng, n)
    bt = numpy_w4_batch_to_torch(batch, device)
    pref = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
    clean_em = compute_w4_exact_match(model.decode_predictions(pref.clean_out), bt)
    clean_acc = float(clean_em["all_ok"].float().mean().item())
    assert clean_acc >= 0.99, f"5K clean baseline acc too low: {clean_acc:.4f}"

    sigmas = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
    shifts = model._bit_shifts
    t_alu_bits = ((bt["alu_out"].unsqueeze(-1) >> shifts) & 1).long()
    bit_idx = list(range(0, 128))
    ctrl_idx = list(range(128, 136))
    pc_idx = list(range(136, 168))

    def _eval_readout_snap(out: LainVW4Output) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        preds = model.decode_predictions(out)
        em = compute_w4_exact_match(preds, bt)
        all_ok = em["all_ok"].cpu().numpy().astype(bool)
        alu_ok = em["alu_ok"].cpu().numpy().astype(bool)
        bit_acc = ((out.alu_out_logits > 0).long() == t_alu_bits).float().mean(dim=(1, 2)).cpu().numpy()
        min_m = model.compute_per_sample_min_margin(out, bt).cpu().numpy()
        return all_ok, alu_ok, bit_acc, min_m

    results: dict[str, Any] = {
        "n": n,
        "n_indep": int((~is_raw).sum()),
        "n_raw_1hop": int(is_raw.sum()),
        "clean_baseline_all_ok": clean_acc,
        "sigmas": sigmas,
        "by_t_inject": {},
    }

    h_clean_final = pref.states[24]
    for t_inj in (4, 8):
        st_idx = t_inj * len(model.sublayers)
        h_clean_t = pref.states[st_idx]
        rms_t = h_clean_t.float().pow(2).mean(dim=(1, 2), keepdim=True).sqrt()  # [B, 1, 1]
        rows = []
        for s_idx, sigma in enumerate(sigmas):
            g = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
            g.manual_seed(20266100 + t_inj * 100 + s_idx)
            if sigma == 0.0:
                eps = torch.zeros_like(h_clean_t)
            else:
                eps = torch.randn(h_clean_t.shape, generator=g, device=device, dtype=torch.float32) * (sigma * rms_t)
                eps = eps.to(h_clean_t.dtype)
            h_noisy_t = h_clean_t + eps

            # Immediate readout at t_inject
            ro_t = model._readout(h_noisy_t)
            out_t = LainVW4Output(*ro_t)
            ok_t, alu_t, bacc_t, mar_t = _eval_readout_snap(out_t)

            # Propagate forward to t = 12
            out_12, h_noisy_12 = _resume_from_state(model, pref, h_noisy_t, start_loop=t_inj)
            ok_12, alu_12, bacc_12, mar_12 = _eval_readout_snap(out_12)

            if sigma == 0.0:
                assert float((h_noisy_12 - h_clean_final).abs().max().item()) < 1e-4

            # Relative noise damping ratio
            d_t = (h_noisy_t.float() - h_clean_t.float()).reshape(n, -1).norm(dim=1)
            d_12 = (h_noisy_12.float() - h_clean_final.float()).reshape(n, -1).norm(dim=1)
            d_ratio = (d_12 / d_t.clamp_min(1e-12)).cpu().numpy() if sigma > 0 else np.zeros(n)

            # Per-slot damping
            def _slot_damp(idxs: list[int]) -> float | None:
                if sigma == 0.0:
                    return None
                dt_s = (h_noisy_t[:, idxs, :].float() - h_clean_t[:, idxs, :].float()).reshape(n, -1).norm(dim=1)
                d12_s = (h_noisy_12[:, idxs, :].float() - h_clean_final[:, idxs, :].float()).reshape(n, -1).norm(dim=1)
                return float((d12_s / dt_s.clamp_min(1e-12)).mean().item())

            cos_t = F.cosine_similarity(h_noisy_t.float().reshape(n, -1), h_clean_t.float().reshape(n, -1), dim=1).mean().item()
            cos_12 = F.cosine_similarity(h_noisy_12.float().reshape(n, -1), h_clean_final.float().reshape(n, -1), dim=1).mean().item()
            rms_12_ratio = (
                h_noisy_12.float().pow(2).mean(dim=(1, 2)).sqrt()
                / h_clean_final.float().pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
            ).mean().item()

            corrupted_at_t = ~ok_t
            n_corr = int(corrupted_at_t.sum())
            k_rec = int((corrupted_at_t & ok_12).sum())
            ber_t = float(1.0 - bacc_t.mean())
            ber_12 = float(1.0 - bacc_12.mean())

            rows.append({
                "sigma": sigma,
                "acc_t_inject": summarize_binary(ok_t.astype(np.uint8)),
                "acc_t12": summarize_binary(ok_12.astype(np.uint8)),
                "acc_t12_indep": summarize_binary(ok_12[~is_raw].astype(np.uint8)),
                "acc_t12_raw": summarize_binary(ok_12[is_raw].astype(np.uint8)),
                "alu_acc_t_inject": float(alu_t.mean()),
                "alu_acc_t12": float(alu_12.mean()),
                "bit_acc_t_inject": float(bacc_t.mean()),
                "bit_acc_t12": float(bacc_12.mean()),
                "bit_err_ratio_t12_over_t": float(ber_12 / ber_t) if ber_t > 1e-6 else None,
                "min_margin_t_inject": bootstrap_ci(mar_t, seed=1),
                "min_margin_t12": bootstrap_ci(mar_12, seed=2),
                "recovery_among_corrupted": summarize_binary((corrupted_at_t & ok_12)[corrupted_at_t].astype(np.uint8)) if n_corr > 0 else {"n": 0, "k": 0, "rate": None, "ci95": [None, None]},
                "damping_ratio_all": bootstrap_ci(d_ratio, seed=3) if sigma > 0 else None,
                "damping_ratio_bit_slots": _slot_damp(bit_idx),
                "damping_ratio_ctrl_slots": _slot_damp(ctrl_idx),
                "damping_ratio_pc_slots": _slot_damp(pc_idx),
                "cos_sim_t_inject": float(cos_t),
                "cos_sim_t12": float(cos_12),
                "rms_h12_noisy_over_clean": float(rms_12_ratio),
            })
        results["by_t_inject"][str(t_inj)] = rows
    return results


# ---------------------------------------------------------------------------
# Test 5L: Parallel Control-Flow & Multi-Modality Convergence Timeline
# ---------------------------------------------------------------------------


def _make_cf_batch(
    rng: np.random.Generator,
    n: int,
    *,
    dep_l1_to_l2: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    pc_b = _make_pc_base(rng, n)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1 = _rand_u32(rng, (n, 4))
    r2 = _rand_u32(rng, (n, 4))
    is_blt = np.zeros(n, dtype=bool)
    is_taken = np.zeros(n, dtype=bool)
    alt_pc = np.zeros(n, dtype=np.uint32)

    for i in range(n):
        use_blt = i >= (n // 2)
        want_taken = (i % 2) == 0
        is_blt[i] = use_blt
        is_taken[i] = want_taken

        op0 = int(rng.integers(0, 4))
        imm0 = int(rng.integers(-2048, 2048))
        insts[i, 0] = [
            enc_add(R0, R4, R5), enc_sub(R0, R4, R5), enc_xor(R0, R4, R5), enc_addi(R0, R4, imm0)
        ][op0]
        op1 = int(rng.integers(0, 4))
        imm1 = int(rng.integers(-2048, 2048))
        insts[i, 1] = [
            enc_add(R1, R6, R7), enc_sub(R1, R6, R7), enc_xor(R1, R6, R7), enc_addi(R1, R6, imm1)
        ][op1]

        # Non-trivial aligned offset avoiding 0, 4, 8, 12
        off = int(rng.integers(4, 256)) * 4
        if rng.integers(0, 2) == 0:
            off = -off

        br_rs1 = R1 if dep_l1_to_l2 else R8
        br_rs2 = R9
        insts[i, 2] = enc_blt(br_rs1, br_rs2, off) if use_blt else enc_beq(br_rs1, br_rs2, off)

        # Compute effective br_rs1 value
        if dep_l1_to_l2:
            a1, b1 = int(r1[i, 1]), int(r2[i, 1])
            if op1 == 0:
                val1 = (a1 + b1) & 0xFFFFFFFF
            elif op1 == 1:
                val1 = (a1 - b1) & 0xFFFFFFFF
            elif op1 == 2:
                val1 = (a1 ^ b1) & 0xFFFFFFFF
            else:
                val1 = (a1 + _signed12(imm1)) & 0xFFFFFFFF
        else:
            val1 = int(r1[i, 2])

        if not use_blt:  # BEQ
            r2[i, 2] = np.uint32(val1 if want_taken else ((val1 ^ int(rng.integers(1, 1 << 31))) & 0xFFFFFFFF))
        else:  # BLT (signed)
            s_val1 = val1 - 0x100000000 if val1 >= 0x80000000 else val1
            if want_taken:
                # Choose s_val2 strictly > s_val1
                if s_val1 >= 0x7FFFFFFF:
                    s_val1 = 0x7FFFFFFE
                    r1[i, 2] = np.uint32(s_val1)
                    if dep_l1_to_l2:
                        op1 = 2
                        insts[i, 1] = enc_xor(R1, R6, R7)
                        r2[i, 1] = np.uint32(int(r1[i, 1]) ^ s_val1)
                s_val2 = int(rng.integers(s_val1 + 1, 0x80000000))
            else:
                s_val2 = int(rng.integers(-0x80000000, s_val1 + 1))
            r2[i, 2] = np.uint32(s_val2 & 0xFFFFFFFF)

        op3 = int(rng.integers(0, 2))
        insts[i, 3] = enc_add(R2, R10, R11) if op3 == 0 else enc_xor(R2, R10, R11)

        pc_t = (int(pc_b[i]) + 8 + off) & 0xFFFFFFFF
        pc_f = (int(pc_b[i]) + 16) & 0xFFFFFFFF
        alt_pc[i] = np.uint32(pc_f if want_taken else pc_t)

    batch = build_window_batch(pc_b, insts, r1, r2)
    # Sanity verify taken flags match oracle commit[3]
    oracle_taken = batch["commit"][:, 3] == 0
    assert np.array_equal(oracle_taken, is_taken), "Branch taken construction mismatch vs oracle!"
    return batch, is_blt, is_taken, alt_pc


def _summarize_cf_suite(
    m: dict[str, np.ndarray],
    is_blt: np.ndarray,
    is_taken: np.ndarray,
    *,
    seed_off: int = 0,
) -> dict[str, Any]:
    def _pack(mask: np.ndarray, s0: int) -> dict[str, Any]:
        h_l0 = _earliest_stable(m["alu_ok"][:, mask, 0].astype(bool))
        h_l1 = _earliest_stable(m["alu_ok"][:, mask, 1].astype(bool))
        h_br_com = _earliest_stable(m["commit_ok"][:, mask, 3].astype(bool))
        h_br_pcsel = _earliest_stable(m["pc_select_ok"][:, mask].astype(bool))
        h_pc = _earliest_stable(m["pc_ok"][:, mask].astype(bool))
        h_diff = _earliest_stable(m["pc_diff_bits_ok"][:, mask].astype(bool))

        ok_pc = m["pc_ok"][-1, mask].astype(bool)
        ok_br = m["commit_ok"][-1, mask, 3].astype(bool)
        ok_l0 = m["alu_ok"][-1, mask, 0].astype(bool)
        ok_l1 = m["alu_ok"][-1, mask, 1].astype(bool)
        b_pc_br = ok_pc & ok_br
        b_pc_l0 = ok_pc & ok_l0
        b_pc_l1 = ok_pc & ok_l1

        res = {
            "n": int(mask.sum()),
            "l0_alu_out": _summarize_conv(h_l0, ok_l0, seed=s0),
            "l1_alu_out": _summarize_conv(h_l1, ok_l1, seed=s0 + 1),
            "l2_branch_taken_via_commit3_squash": _summarize_conv(h_br_com, ok_br, seed=s0 + 2),
            "l2_branch_taken_via_pc_select": _summarize_conv(h_br_pcsel, m["pc_select_ok"][-1, mask], seed=s0 + 3),
            "global_next_pc_exact": _summarize_conv(h_pc, ok_pc, seed=s0 + 4),
            "next_pc_diff_bits_only": _summarize_conv(h_diff, m["pc_diff_bits_ok"][-1, mask], seed=s0 + 5),
            "paired_diff_next_pc_minus_squash_h": bootstrap_paired_diff(h_pc[b_pc_br], h_br_com[b_pc_br], seed=s0 + 6),
            "paired_diff_next_pc_minus_l0_h": bootstrap_paired_diff(h_pc[b_pc_l0], h_l0[b_pc_l0], seed=s0 + 7),
            "paired_diff_next_pc_minus_l1_h": bootstrap_paired_diff(h_pc[b_pc_l1], h_l1[b_pc_l1], seed=s0 + 8),
            "halfstep_acc_curves": {
                "l0_alu_out": [float(x) for x in m["alu_ok"][:, mask, 0].mean(axis=1)],
                "l1_alu_out": [float(x) for x in m["alu_ok"][:, mask, 1].mean(axis=1)],
                "l3_squash_commit3": [float(x) for x in m["commit_ok"][:, mask, 3].mean(axis=1)],
                "l2_pc_select": [float(x) for x in m["pc_select_ok"][:, mask].mean(axis=1)],
                "global_next_pc": [float(x) for x in m["pc_ok"][:, mask].mean(axis=1)],
                "next_pc_diff_bits": [float(x) for x in m["pc_diff_bits_ok"][:, mask].mean(axis=1)],
            },
            "halfstep_margin_curves": {
                "l0_alu_min_m": [float(x) for x in m["alu_min_m"][:, mask, 0].mean(axis=1)],
                "l1_alu_min_m": [float(x) for x in m["alu_min_m"][:, mask, 1].mean(axis=1)],
                "l3_squash_commit3_m": [float(x) for x in m["commit_m"][:, mask, 3].mean(axis=1)],
                "global_next_pc_min_m": [float(x) for x in m["pc_min_m"][:, mask].mean(axis=1)],
            },
        }
        nt_mask = mask & (~is_taken)
        if nt_mask.any():
            h_l3 = _earliest_stable(m["alu_ok"][:, nt_mask, 3].astype(bool))
            res["l3_alu_out_not_taken"] = _summarize_conv(h_l3, m["alu_ok"][-1, nt_mask, 3], seed=s0 + 9)
        return res

    all_m = np.ones_like(is_taken, dtype=bool)
    return {
        "overall": _pack(all_m, seed_off),
        "taken": _pack(is_taken, seed_off + 20),
        "not_taken": _pack(~is_taken, seed_off + 40),
        "beq": _pack(~is_blt, seed_off + 60),
        "blt": _pack(is_blt, seed_off + 80),
        "beq_taken": _pack((~is_blt) & is_taken, seed_off + 100),
        "blt_taken": _pack(is_blt & is_taken, seed_off + 120),
    }


def run_test_5l(model: LainVW4Core, device: torch.device, *, n: int = 512, n_dep: int = 256) -> dict[str, Any]:
    print(f"[5L] Parallel Control-Flow Timeline (N={n}, N_dep={n_dep})", flush=True)
    rng = np.random.default_rng(20266200)
    b_ind, blt_i, tak_i, alt_i = _make_cf_batch(rng, n, dep_l1_to_l2=False)
    m_ind = collect_halfstep_metrics(model, b_ind, device, pc_alt_targets=alt_i)
    b_dep, blt_d, tak_d, alt_d = _make_cf_batch(rng, n_dep, dep_l1_to_l2=True)
    m_dep = collect_halfstep_metrics(model, b_dep, device, pc_alt_targets=alt_d)
    return {
        "independent_l2": _summarize_cf_suite(m_ind, blt_i, tak_i, seed_off=1),
        "raw_l1_to_l2": _summarize_cf_suite(m_dep, blt_d, tak_d, seed_off=200),
    }


# ---------------------------------------------------------------------------
# Test 5M: Deep Radix-4 Neural MDU Algorithm Decompilation
# ---------------------------------------------------------------------------


def _booth_radix4_mul_trace(rs1: int, rs2: int) -> tuple[int, int, list[tuple[int, int]]]:
    """Textbook Modified Booth Radix-4 signed multiplier (16 steps) on 32-bit two's-complement."""
    m = rs1 - 0x100000000 if (rs1 & 0x80000000) else rs1
    acc = 0  # 64-bit signed accumulator shifted right by 2 each cycle
    # Actually track 65-bit extended: (hi: signed, lo: u32, prev_b: 0/1)
    q_ext = ((rs2 & 0xFFFFFFFF) << 1)
    trace: list[tuple[int, int]] = []
    # Maintain 64-bit accumulator in (acc_hi signed int, acc_lo u32)
    hi = 0
    lo = rs2 & 0xFFFFFFFF
    prev = 0
    for s in range(16):
        tri = ((lo & 3) << 1) | prev  # bits (2s+1, 2s, 2s-1)
        prev = (lo >> 1) & 1
        d = {0: 0, 1: 1, 2: 1, 3: 2, 4: -2, 5: -1, 6: -1, 7: 0}[tri]
        # Add d * m into upper half (66-bit exact)
        full = (hi << 32) | lo
        full += (d * m) << 32
        full >>= 2  # arithmetic shift right by 2
        hi = full >> 32
        lo = full & 0xFFFFFFFF
        trace.append((hi & 0xFFFFFFFF, lo))
    _ = acc, q_ext
    return (hi & 0xFFFFFFFF), lo, trace


def _nonrestoring_radix4_div_trace(abs_a: int, abs_b: int) -> tuple[int, int, list[tuple[int, int]]]:
    """Two cascaded binary non-restoring sub-steps per Radix-4 cycle (unsigned dividend/divisor)."""
    rem = 0  # signed
    lo = abs_a & 0xFFFFFFFF
    d = abs_b
    trace: list[tuple[int, int]] = []
    for _ in range(16):
        q_pair = 0
        for _sub in range(2):
            top = (lo >> 31) & 1
            lo = (lo << 1) & 0xFFFFFFFF
            rem = (rem << 1) | top
            if rem >= 0:
                rem = rem - d
            else:
                rem = rem + d
            q_bit = 1 if rem >= 0 else 0
            q_pair = (q_pair << 1) | q_bit
        lo = (lo | q_pair) & 0xFFFFFFFF
        trace.append((rem & 0xFFFFFFFF, lo))
    if rem < 0:
        rem += d
    return (rem & 0xFFFFFFFF), lo, trace


@torch.no_grad()
def _mdu_forward_probe_t(
    model: LainVMduCore,
    phase: torch.Tensor,
    funct3: torch.Tensor,
    acc_hi: torch.Tensor,
    acc_lo: torch.Tensor,
    operand_b: torch.Tensor,
    flags: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run one MDU step and decode main + mid-step heads at EVERY loop t=0..T-1."""
    x = model._build_tokens(phase, funct3, acc_hi, acc_lo, operand_b, flags)
    shifts = model._bit_shifts
    T = model.cfg.num_loops
    hi_t, lo_t, mhi_t, mbit_t = [], [], [], []
    for t in range(T):
        x = x + model.loop_emb(model._loop_ids[t]).view(1, 1, -1)
        for layer in model.body:
            x, _ = layer(x, need_weights=False)
        xf = model.final_norm(x)
        hi_t.append(bits_to_u32((model.next_acc_hi_head(xf[:, :MDU_NUM_BITS, :]).squeeze(-1) > 0).long(), shifts))
        lo_t.append(bits_to_u32((model.next_acc_lo_head(xf[:, :MDU_NUM_BITS, :]).squeeze(-1) > 0).long(), shifts))
        xm = model.mid_norm(x)
        mhi_t.append(bits_to_u32((model.mid_acc_hi_head(xm[:, :MDU_NUM_BITS, :]).squeeze(-1) > 0).long(), shifts))
        mbit_t.append((model.mid_bit_head(xm[:, MDU_NUM_BITS + 1, :]).squeeze(-1) > 0).long())
    return {
        "next_acc_hi": torch.stack(hi_t, dim=0),
        "next_acc_lo": torch.stack(lo_t, dim=0),
        "mid_acc_hi": torch.stack(mhi_t, dim=0),
        "mid_bit": torch.stack(mbit_t, dim=0),
    }


@torch.no_grad()
def _mdu_forward_ablate(
    model: LainVMduCore,
    phase: torch.Tensor,
    funct3: torch.Tensor,
    acc_hi: torch.Tensor,
    acc_lo: torch.Tensor,
    operand_b: torch.Tensor,
    flags: torch.Tensor,
    *,
    ablate: tuple[int, int] | None = None,
    mean_ctx: torch.Tensor | None = None,
    collect_means: bool = False,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
    """Run one MDU forward with optional `(layer_idx, head_idx)` pre-out_proj mean ablation."""
    x = model._build_tokens(phase, funct3, acc_hi, acc_lo, operand_b, flags)
    T = model.cfg.num_loops
    L = len(model.body)
    H = model.cfg.n_heads
    HD = model.cfg.d_model // H
    acc_means = torch.zeros((T, L, H, x.shape[1], HD), dtype=torch.float64, device=x.device) if collect_means else None

    for t in range(T):
        x = x + model.loop_emb(model._loop_ids[t]).view(1, 1, -1)
        for li, layer in enumerate(model.body):
            h_in = layer.norm1(x)
            mha = layer.self_attn
            bsz, l_q, _ = h_in.shape
            q = mha.q_proj(h_in).view(bsz, l_q, H, HD).transpose(1, 2)
            if mha.q_norm is not None and mha.log_head_scale is not None:
                q = mha.q_norm(q) * mha.log_head_scale.clamp(-2.0, math.log(8.0)).exp().to(q.dtype)
            if mha.rope is not None:
                q = mha.rope(q, prefix_len=MDU_NUM_BITS)
            k, v = mha.project_kv(h_in, h_in, k_prefix_len=MDU_NUM_BITS)
            ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            if collect_means and acc_means is not None:
                acc_means[t, li] += ctx.double().sum(dim=0)
            if ablate is not None and ablate == (li, ablate[1]) and mean_ctx is not None:
                ctx = ctx.clone()
                ctx[:, ablate[1], :, :] = mean_ctx[t, li, ablate[1]].to(ctx.dtype).unsqueeze(0)
            sa_out = mha.out_proj(ctx.transpose(1, 2).contiguous().view(bsz, l_q, mha.d_model))
            x = x + sa_out
            x = x + layer.ffn(layer.norm2(x))

    xf = model.final_norm(x)
    shifts = model._bit_shifts
    fl_logits = model.next_flags_head(xf[:, MDU_NUM_BITS, :])
    fl_bits = (fl_logits > 0).long()
    preds = {
        "next_acc_hi": bits_to_u32((model.next_acc_hi_head(xf[:, :MDU_NUM_BITS, :]).squeeze(-1) > 0).long(), shifts),
        "next_acc_lo": bits_to_u32((model.next_acc_lo_head(xf[:, :MDU_NUM_BITS, :]).squeeze(-1) > 0).long(), shifts),
        "next_operand_b": bits_to_u32((model.next_operand_b_head(xf[:, :MDU_NUM_BITS, :]).squeeze(-1) > 0).long(), shifts),
        "next_flags": fl_bits[:, 0] | (fl_bits[:, 1] << 1),
    }
    return preds, acc_means


def run_test_5m(mdu_model: LainVMduCore, device: torch.device, *, n_per_op: int = 256) -> dict[str, Any]:
    print(f"[5M] Radix-4 Neural MDU Algorithm Decompilation (N={n_per_op}/op)", flush=True)
    rng = np.random.default_rng(20266300)
    names = mdu_op_names()

    # Quick sanity check on our textbook Booth & Non-Restoring references
    for _ in range(16):
        ta = int(_rand_u32(rng, 1)[0])
        tb = int(_rand_u32(rng, 1)[0])
        bh, bl, _ = _booth_radix4_mul_trace(ta, tb)
        assert bl == eval_rv32m(0, ta, tb) and bh == eval_rv32m(1, ta, tb), "Booth reference bug!"
        ta_pos = ta & 0x7FFFFFFF
        tb_pos = (tb & 0x7FFFFFFF) | 1
        nr_r, nr_q, _ = _nonrestoring_radix4_div_trace(ta_pos, tb_pos)
        assert nr_q == eval_rv32m(5, ta_pos, tb_pos) and nr_r == eval_rv32m(7, ta_pos, tb_pos), "Non-restoring ref bug!"

    # (a) Closed-loop 18-cycle trace match across all 8 RV32M ops
    op_results: dict[str, Any] = {}
    for f3 in range(8):
        op_nm = names[f3]
        aa = _rand_u32(rng, n_per_op)
        bb = _rand_u32(rng, n_per_op)
        # Ensure non-zero divisor for main sweep (edge cases tested separately)
        if f3 >= 4:
            bb = np.where(bb == 0, np.uint32(7), bb)
        f3_t = torch.full((n_per_op,), f3, dtype=torch.long, device=device)
        a_t = torch.from_numpy(aa.astype(np.int64)).to(device)
        b_t = torch.from_numpy(bb.astype(np.int64)).to(device)
        pred_fin, trace = mdu_model.run_closed_loop_batch(f3_t, a_t, b_t, record_cycles=True)
        assert trace is not None
        pred_fin_np = pred_fin.cpu().numpy().astype(np.uint32)
        ref_fin_np = np.array([eval_rv32m(f3, int(aa[i]), int(bb[i])) for i in range(n_per_op)], dtype=np.uint32)

        match_unsigned_step = np.zeros(18, dtype=np.float64)
        match_alt_step = np.zeros(18, dtype=np.float64)  # Booth for MUL/MULH/MULHSU; non-restoring for DIV*/REM*
        match_full_traj_unsigned = np.ones(n_per_op, dtype=bool)
        rem_in_restoring_range = 0
        rem_negative_msb = 0
        rem_total = 0

        tr_hi = [t["acc_hi"].cpu().numpy().astype(np.uint32) for t in trace]
        tr_lo = [t["acc_lo"].cpu().numpy().astype(np.uint32) for t in trace]
        tr_b = [t["operand_b"].cpu().numpy().astype(np.uint32) for t in trace]
        tr_fl = [t["flags"].cpu().numpy().astype(np.uint8) for t in trace]

        for i in range(n_per_op):
            _, ref_tr = run_mdu_radix4_ref(f3, int(aa[i]), int(bb[i]), record_cycles=True)
            for c in range(18):
                ok_c = (
                    int(tr_hi[c][i]) == int(ref_tr[c]["acc_hi"])
                    and int(tr_lo[c][i]) == int(ref_tr[c]["acc_lo"])
                    and int(tr_b[c][i]) == int(ref_tr[c]["operand_b"])
                    and int(tr_fl[c][i]) == int(ref_tr[c]["flags"])
                )
                if ok_c:
                    match_unsigned_step[c] += 1
                else:
                    match_full_traj_unsigned[i] = False

            if f3 in (0, 1, 2):  # MUL, MULH, MULHSU vs Booth Radix-4
                # Only Booth agrees directly on signed*signed (MUL, MULH)
                if f3 in (0, 1):
                    _, _, bt = _booth_radix4_mul_trace(int(aa[i]), int(bb[i]))
                    for s in range(16):
                        if int(tr_hi[s + 1][i]) == bt[s][0] and int(tr_lo[s + 1][i]) == bt[s][1]:
                            match_alt_step[s + 1] += 1
            elif f3 >= 4:  # DIV*/REM* vs Non-Restoring Radix-4
                abs_a = int(ref_tr[0]["acc_lo"])
                abs_b = int(ref_tr[0]["operand_b"])
                if abs_b != 0 and (int(ref_tr[0]["flags"]) & 2) == 0:
                    _, _, nrt = _nonrestoring_radix4_div_trace(abs_a, abs_b)
                    for s in range(16):
                        if int(tr_hi[s + 1][i]) == nrt[s][0] and int(tr_lo[s + 1][i]) == nrt[s][1]:
                            match_alt_step[s + 1] += 1
                        h_val = int(tr_hi[s + 1][i])
                        b_val = int(tr_b[s + 1][i])
                        rem_total += 1
                        if h_val < b_val:
                            rem_in_restoring_range += 1
                        if h_val >= 0x80000000:
                            rem_negative_msb += 1

        entry: dict[str, Any] = {
            "final_exact_acc": summarize_binary((pred_fin_np == ref_fin_np).astype(np.uint8)),
            "full_18cycle_traj_match_oracle": summarize_binary(match_full_traj_unsigned.astype(np.uint8)),
            "per_cycle_oracle_match": [float(x / n_per_op) for x in match_unsigned_step],
        }
        if f3 in (0, 1):
            entry["per_cycle_booth_step_match"] = [float(x / n_per_op) for x in match_alt_step[1:17]]
        elif f3 >= 4:
            entry["per_cycle_nonrestoring_step_match"] = [float(x / n_per_op) for x in match_alt_step[1:17]]
            entry["step_acc_hi_lt_abs_b_frac"] = float(rem_in_restoring_range / max(rem_total, 1))
            entry["step_acc_hi_msb_set_frac"] = float(rem_negative_msb / max(rem_total, 1))
        op_results[op_nm] = entry

    # Edge cases (N=64 each)
    n_edge = min(64, n_per_op)
    edge_cases = {}
    edge_specs = [
        ("div_by_zero", 4, _rand_u32(rng, n_edge), np.zeros(n_edge, dtype=np.uint32)),
        ("divu_by_zero", 5, _rand_u32(rng, n_edge), np.zeros(n_edge, dtype=np.uint32)),
        ("rem_by_zero", 6, _rand_u32(rng, n_edge), np.zeros(n_edge, dtype=np.uint32)),
        ("remu_by_zero", 7, _rand_u32(rng, n_edge), np.zeros(n_edge, dtype=np.uint32)),
        ("int_min_div_neg1", 4, np.full(n_edge, 0x80000000, dtype=np.uint32), np.full(n_edge, 0xFFFFFFFF, dtype=np.uint32)),
        ("int_min_rem_neg1", 6, np.full(n_edge, 0x80000000, dtype=np.uint32), np.full(n_edge, 0xFFFFFFFF, dtype=np.uint32)),
        ("neg_x_neg_mulh", 1, (_rand_u32(rng, n_edge) | np.uint32(0x80000000)), (_rand_u32(rng, n_edge) | np.uint32(0x80000000))),
        ("int_min_x_int_min_mulh", 1, np.full(n_edge, 0x80000000, dtype=np.uint32), np.full(n_edge, 0x80000000, dtype=np.uint32)),
    ]
    for e_nm, f3, ea, eb in edge_specs:
        pt, tr = mdu_model.run_closed_loop_batch(
            torch.full((n_edge,), f3, dtype=torch.long, device=device),
            torch.from_numpy(ea.astype(np.int64)).to(device),
            torch.from_numpy(eb.astype(np.int64)).to(device),
            record_cycles=True,
        )
        assert tr is not None
        p_np = pt.cpu().numpy().astype(np.uint32)
        r_np = np.array([eval_rv32m(f3, int(ea[i]), int(eb[i])) for i in range(n_edge)], dtype=np.uint32)
        fl0 = tr[0]["flags"].cpu().numpy()
        edge_cases[e_nm] = {
            "final_exact_acc": summarize_binary((p_np == r_np).astype(np.uint8)),
            "init_flag_special_done_rate": float(((fl0 & 2) != 0).mean()),
            "init_flag_neg_out_rate": float(((fl0 & 1) != 0).mean()),
        }

    # (b) Internal T=8 sub-step dynamics inside one STEP cycle (c=8)
    internal_t_probe: dict[str, Any] = {}
    for f3, lbl in ((0, "mul_step_c8"), (5, "divu_step_c8")):
        aa = _rand_u32(rng, n_per_op)
        bb = _rand_u32(rng, n_per_op)
        if f3 >= 4:
            bb = np.where(bb == 0, np.uint32(7), bb)
        h0_l, lo0_l, b0_l, fl0_l, h1_l, mbit_l, h2_l, lo2_l = [], [], [], [], [], [], [], []
        for i in range(n_per_op):
            _, tr = run_mdu_radix4_ref(f3, int(aa[i]), int(bb[i]), record_cycles=True)
            s_in = tr[7]  # input to cycle 8 (STEP #8)
            st_out = step_mdu_radix4(MDU_PHASE_STEP, f3, s_in["acc_hi"], s_in["acc_lo"], s_in["operand_b"], s_in["flags"])
            h0_l.append(s_in["acc_hi"])
            lo0_l.append(s_in["acc_lo"])
            b0_l.append(s_in["operand_b"])
            fl0_l.append(s_in["flags"])
            h1_l.append(st_out["mid_acc_hi"])
            mbit_l.append(st_out["mid_bit"])
            h2_l.append(st_out["next_acc_hi"])
            lo2_l.append(st_out["next_acc_lo"])
        ph_t = torch.full((n_per_op,), MDU_PHASE_STEP, dtype=torch.long, device=device)
        f3_t = torch.full((n_per_op,), f3, dtype=torch.long, device=device)
        h0_t = torch.tensor(h0_l, dtype=torch.long, device=device)
        lo0_t = torch.tensor(lo0_l, dtype=torch.long, device=device)
        b0_t = torch.tensor(b0_l, dtype=torch.long, device=device)
        fl0_t = torch.tensor(fl0_l, dtype=torch.long, device=device)
        h1_t = torch.tensor(h1_l, dtype=torch.long, device=device)
        mb_t = torch.tensor(mbit_l, dtype=torch.long, device=device)
        h2_t = torch.tensor(h2_l, dtype=torch.long, device=device)
        lo2_t = torch.tensor(lo2_l, dtype=torch.long, device=device)
        pr = _mdu_forward_probe_t(mdu_model, ph_t, f3_t, h0_t, lo0_t, b0_t, fl0_t)
        rows = []
        for t in range(mdu_model.cfg.num_loops):
            rows.append({
                "loop_t": t + 1,
                "main_hi_match_h0_in": float((pr["next_acc_hi"][t] == h0_t).float().mean().item()),
                "main_hi_match_h1_mid": float((pr["next_acc_hi"][t] == h1_t).float().mean().item()),
                "main_hi_match_h2_final": float((pr["next_acc_hi"][t] == h2_t).float().mean().item()),
                "main_lo_match_lo0_in": float((pr["next_acc_lo"][t] == lo0_t).float().mean().item()),
                "main_lo_match_lo2_final": float((pr["next_acc_lo"][t] == lo2_t).float().mean().item()),
                "mid_head_hi_match_h1_mid": float((pr["mid_acc_hi"][t] == h1_t).float().mean().item()),
                "mid_head_bit_match_q0_b0": float((pr["mid_bit"][t] == mb_t).float().mean().item()),
            })
        internal_t_probe[lbl] = rows

    # (c) Shared loop dynamics & counterfactual funct3-swap (STEP vs INIT vs FINAL)
    hi_s = torch.from_numpy(_rand_u32(rng, n_per_op).astype(np.int64)).to(device)
    lo_s = torch.from_numpy(_rand_u32(rng, n_per_op).astype(np.int64)).to(device)
    b_s_np = _rand_u32(rng, n_per_op)
    b_s_np = np.where(b_s_np == 0, np.uint32(7), b_s_np)
    b_s = torch.from_numpy(b_s_np.astype(np.int64)).to(device)
    fl_s = torch.zeros((n_per_op,), dtype=torch.long, device=device)
    ph_step_t = torch.full((n_per_op,), MDU_PHASE_STEP, dtype=torch.long, device=device)
    ph_init_t = torch.full((n_per_op,), MDU_PHASE_INIT, dtype=torch.long, device=device)
    ph_fin_t = torch.full((n_per_op,), MDU_PHASE_FINAL, dtype=torch.long, device=device)

    step_states = {}
    step_preds = {}
    for f3 in range(8):
        f3_t = torch.full((n_per_op,), f3, dtype=torch.long, device=device)
        o = mdu_model(ph_step_t, f3_t, hi_s, lo_s, b_s, fl_s, return_states=True)
        step_states[f3] = o.working_states  # list of T+1 [B, 34, D]
        step_preds[f3] = mdu_model.decode_predictions(o)

    def _pair_sim(fa: int, fb: int) -> dict[str, Any]:
        cos_l, rel_l = [], []
        for t in range(len(step_states[fa])):
            va = step_states[fa][t].float().reshape(n_per_op, -1)
            vb = step_states[fb][t].float().reshape(n_per_op, -1)
            cos_l.append(float(F.cosine_similarity(va, vb, dim=1).mean().item()))
            rel_l.append(float(((va - vb).norm(dim=1) / va.norm(dim=1).clamp_min(1e-12)).mean().item()))
        out_agree = float(((step_preds[fa]["next_acc_hi"] == step_preds[fb]["next_acc_hi"]) & (step_preds[fa]["next_acc_lo"] == step_preds[fb]["next_acc_lo"])).float().mean().item())
        return {"step_output_exact_agree": out_agree, "state_cos_by_t": cos_l, "state_rel_l2_by_t": rel_l}

    # Check INIT & FINAL sensitivity to funct3 swap
    def _phase_agree(ph_t: torch.Tensor, fa: int, fb: int, hi_x: torch.Tensor, fl_x: torch.Tensor) -> float:
        pa = mdu_model.decode_predictions(mdu_model(ph_t, torch.full((n_per_op,), fa, dtype=torch.long, device=device), hi_x, lo_s, b_s, fl_x))
        pb = mdu_model.decode_predictions(mdu_model(ph_t, torch.full((n_per_op,), fb, dtype=torch.long, device=device), hi_x, lo_s, b_s, fl_x))
        return float((pa["next_acc_lo"] == pb["next_acc_lo"]).float().mean().item())

    fl_neg = torch.ones((n_per_op,), dtype=torch.long, device=device)
    zero_hi = torch.zeros_like(hi_s)
    funct3_sharing = {
        "step_mul_vs_mulh": _pair_sim(0, 1),
        "step_mul_vs_mulhsu": _pair_sim(0, 2),
        "step_mul_vs_mulhu": _pair_sim(0, 3),
        "step_div_vs_divu": _pair_sim(4, 5),
        "step_div_vs_rem": _pair_sim(4, 6),
        "step_div_vs_remu": _pair_sim(4, 7),
        "step_cross_mul_vs_div": _pair_sim(0, 4),
        "init_lo_agree_mul_vs_mulh": _phase_agree(ph_init_t, 0, 1, zero_hi, fl_s),
        "init_lo_agree_div_vs_divu": _phase_agree(ph_init_t, 4, 5, zero_hi, fl_s),
        "final_lo_agree_mul_vs_mulhu": _phase_agree(ph_fin_t, 0, 3, hi_s, fl_neg),
        "final_lo_agree_mulh_vs_mulhu": _phase_agree(ph_fin_t, 1, 3, hi_s, fl_neg),
        "final_lo_agree_div_vs_divu": _phase_agree(ph_fin_t, 4, 5, hi_s, fl_neg),
        "final_lo_agree_div_vs_rem": _phase_agree(ph_fin_t, 4, 6, hi_s, fl_neg),
    }

    # (d) Per-head mean ablation across L=2 x H=4 = 8 heads
    cal = generate_mdu_batch(512, seed=20266399, balanced_ops=True)
    cal_t = {k: torch.from_numpy(v.astype(np.int64)).to(device) for k, v in cal.items()}
    _, sum_means = _mdu_forward_ablate(
        mdu_model, cal_t["phase"], cal_t["funct3"], cal_t["acc_hi"], cal_t["acc_lo"], cal_t["operand_b"], cal_t["flags"],
        collect_means=True,
    )
    assert sum_means is not None
    mdu_mean_ctx = (sum_means / 512.0).float()

    # Eval sets: MUL* STEP, DIV* STEP (generated via oracle batch filtered to STEP)
    raw_eval = generate_mdu_batch(4096, seed=20266388, balanced_ops=True)
    m_mul_step = np.where((raw_eval["phase"] == MDU_PHASE_STEP) & (raw_eval["funct3"] < 4))[0][:n_per_op]
    m_div_step = np.where((raw_eval["phase"] == MDU_PHASE_STEP) & (raw_eval["funct3"] >= 4))[0][:n_per_op]
    m_init = np.where(raw_eval["phase"] == MDU_PHASE_INIT)[0][:n_per_op]
    m_fin = np.where(raw_eval["phase"] == MDU_PHASE_FINAL)[0][:n_per_op]

    def _mdu_slice_acc(idx: np.ndarray, ablate: tuple[int, int] | None) -> float:
        sub = {k: torch.from_numpy(raw_eval[k][idx].astype(np.int64)).to(device) for k in raw_eval.keys()}
        pr, _ = _mdu_forward_ablate(
            mdu_model, sub["phase"], sub["funct3"], sub["acc_hi"], sub["acc_lo"], sub["operand_b"], sub["flags"],
            ablate=ablate, mean_ctx=mdu_mean_ctx,
        )
        ok = (pr["next_acc_lo"] == sub["next_acc_lo"])
        ok &= ((sub["acc_hi_valid"] == 0) | (pr["next_acc_hi"] == sub["next_acc_hi"]))
        ok &= ((sub["operand_b_valid"] == 0) | (pr["next_operand_b"] == sub["next_operand_b"]))
        ok &= ((sub["flags_valid"] == 0) | (pr["next_flags"] == sub["next_flags"]))
        return float(ok.float().mean().item())

    mdu_subsets = [("mul_step", m_mul_step), ("div_step", m_div_step), ("init", m_init), ("final", m_fin)]
    mdu_base = {nm: _mdu_slice_acc(ix, None) for nm, ix in mdu_subsets if len(ix) > 0}
    mdu_heads = {}
    mul_drops, div_drops = [], []
    for li in range(mdu_model.cfg.body_layers):
        for hi in range(mdu_model.cfg.n_heads):
            lbl = f"L{li}.H{hi}"
            row = {}
            for nm, ix in mdu_subsets:
                if len(ix) == 0:
                    continue
                acc_h = _mdu_slice_acc(ix, (li, hi))
                d = mdu_base[nm] - acc_h
                row[nm] = {"acc": acc_h, "drop_acc": d}
                if nm == "mul_step":
                    mul_drops.append(d)
                elif nm == "div_step":
                    div_drops.append(d)
            mdu_heads[lbl] = row

    return {
        "oracle_disclosure": (
            "Supervised training targets in crates/lainv-soc/src/mdu.rs (`step_mdu_radix4`) "
            "explicitly specify: INIT pre-normalization (abs_a, abs_b, neg_out, special_done), "
            "STEP as 2 cascaded unsigned Radix-2 sub-steps (unsigned shift-add for MUL*, "
            "unsigned restoring divide for DIV*/REM*) with mid-step auxiliary supervision at loop t=4 (layer 8), "
            "and FINAL conditional sign restoration + hi/lo mux."
        ),
        "n_per_op": n_per_op,
        "by_op": op_results,
        "edge_cases": edge_cases,
        "internal_t8_substeps": internal_t_probe,
        "funct3_loop_sharing": funct3_sharing,
        "head_ablation": {
            "baselines": mdu_base,
            "mul_vs_div_step_drop_spearman": float(spearman_rho(np.asarray(mul_drops), np.asarray(div_drops))) if mul_drops and div_drops else None,
            "mul_vs_div_step_drop_pearson": float(pearson_r(np.asarray(mul_drops), np.asarray(div_drops))) if mul_drops and div_drops else None,
            "heads": mdu_heads,
        },
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Lain-V Track 2 Part 5B (Tests 5G-5M)")
    ap.add_argument("--w4-ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--mdu-ckpt", default=DEFAULT_MDU_CKPT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="research/mech_interp/data/part5b_alien_cpu_arch.json")
    ap.add_argument("--tests", default="5G,5H,5I,5J,5K,5L,5M")
    ap.add_argument("--smoke", action="store_true", help="Tiny sample counts for CPU smoke test")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    dev_str = args.device
    if dev_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(dev_str)
    wanted = {s.strip().upper() for s in args.tests.split(",") if s.strip()}

    w4_model, w4_meta = load_frozen_w4(args.w4_ckpt, device)
    mdu_model = load_mdu_core(args.mdu_ckpt, device)
    mdu_model.eval()
    for p in mdu_model.parameters():
        p.requires_grad_(False)

    print(f"Loaded W4 ({w4_meta['num_params']} params) & MDU ({sum(p.numel() for p in mdu_model.parameters())} params) on {device}", flush=True)
    startup = run_startup_checks(w4_model, mdu_model, device, smoke=args.smoke)
    print(f"Startup checks passed: {json.dumps(startup)}", flush=True)

    payload: dict[str, Any] = {
        "experiment": "part5b_alien_cpu_arch",
        "device": str(device),
        "smoke": bool(args.smoke),
        "w4_meta": w4_meta,
        "mdu_meta": {
            "ckpt_path": str(args.mdu_ckpt),
            "config": asdict(mdu_model.cfg),
            "num_params": int(sum(p.numel() for p in mdu_model.parameters())),
        },
        "even_registers_min_hamming_2": list(EVEN_REGS),
        "halfstep_indexing": "h=1..24 (1=L1.S0, 2=L1.S1, ..., 24=L12.S1); t_conv=ceil(h/2) in 1..12",
        "startup_checks": startup,
        "tests": {},
    }

    calib_means = None
    if ("5I" in wanted) or ("5J" in wanted):
        n_cal = 32 if args.smoke else 512
        print(f"[calib] Collecting W4 calibration head means (N={n_cal})", flush=True)
        calib_means = collect_calibration_head_means(w4_model, device, n_samples=n_cal, seed=20265555, batch_size=min(128, n_cal))

    timings: dict[str, float] = {}
    def _run(tag: str, fn: Any) -> None:
        if tag not in wanted:
            return
        ts = time.perf_counter()
        payload["tests"][tag] = fn()
        dt = time.perf_counter() - ts
        timings[tag] = round(dt, 3)
        print(f"[{tag}] done in {dt:.2f}s", flush=True)

    _run("5G", lambda: run_test_5g(w4_model, device, n=16 if args.smoke else 256))
    _run("5H", lambda: run_test_5h(w4_model, device, n=8 if args.smoke else 128, n_attn=4 if args.smoke else 64))
    _run("5I", lambda: run_test_5i(w4_model, device, calib_means, n_kdiff=8 if args.smoke else 128, n_ablate=16 if args.smoke else 256))
    _run("5J", lambda: run_test_5j(w4_model, device, calib_means, n=16 if args.smoke else 256))
    _run("5K", lambda: run_test_5k(w4_model, device, n=16 if args.smoke else 256))
    _run("5L", lambda: run_test_5l(w4_model, device, n=16 if args.smoke else 512, n_dep=8 if args.smoke else 256))
    _run("5M", lambda: run_test_5m(mdu_model, device, n_per_op=8 if args.smoke else 256))

    payload["timings_sec"] = timings
    payload["total_elapsed_sec"] = round(time.perf_counter() - t_start, 3)

    if not args.smoke:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(_round_obj(payload, 6), indent=2) + "\n")
        print(f"SAVED {out_path} ({payload['total_elapsed_sec']:.2f}s total)", flush=True)
    else:
        print(f"SMOKE PASSED ({payload['total_elapsed_sec']:.2f}s total)", flush=True)


if __name__ == "__main__":
    main()
