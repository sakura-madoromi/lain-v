"""Track 2 Part 2: Mechanistic Interpretability Experiments 7-12 on Frozen Lain-V W=4 Core.

Experiments:
  7. QK attention scores vs 5-bit register-index Hamming distance H(rs, rd) in SA & CA
  8. OV circuit information transfer (Ridge probes, Logit Lens, causal V/z_head swap)
  9. Addition carry-chain length vs compute depth (ripple O(L) vs lookahead O(log L) + XOR/SUB controls)
 10. FFN SwiGLU gate instruction selectivity (16 RV32I classes + held-out causal cluster ablation)
 11. Recurrent dynamics extrapolation T=1..32 beyond trained T=12 (fixed point / limit cycle / drift / rescue)
 12. Rigorous activation patching with Target, Random-Position, Random-Sample, and Same-Value controls

Usage:
  PYTHONPATH=python .venv/bin/python \\
      research/mech_interp/exp_part2_qk_ov_ffn_t.py --exps 7,8,9,10,11,12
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
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from lainv.model.core_w4 import LainVW4Core, WINDOW_WIDTH
from lainv.soc_w4 import generate_w4_batch, numpy_w4_batch_to_torch

from utils_part2 import (
    DEFAULT_CKPT,
    MASK32,
    anova_f_eta2_vectorized,
    attn_forward_detailed,
    binary_auroc_vectorized,
    bootstrap_mean_ci,
    build_torch_batch,
    concat_batches,
    corr_with_ci,
    enc_b,
    enc_i,
    enc_j,
    enc_r,
    enc_s,
    enc_u,
    eval_metrics_vs_targets,
    extract_elf_windows,
    ffn_forward_detailed,
    get_loop_emb,
    hamming5,
    load_model,
    ols_fit_stats,
    prepare_inputs,
    rd_of,
    readout_dict,
    ridge_probe_binary,
    ridge_probe_multiclass,
    rs1_of,
    rs2_of,
    verify_instrumented_forward,
    wilson_ci,
)


def _save_json(out_dir: Path, filename: str, payload: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {path} ({path.stat().st_size / 1024:.1f} KiB)", flush=True)
    return path


def _rand_u32(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 1 << 32, dtype=np.uint64))


def _sample_reg_at_hamming(rng: np.random.Generator, ref_reg: int, h_dist: int, *, exclude: set[int] | None = None) -> int:
    """Sample a register in 1..31 at exact 5-bit Hamming distance `h_dist` from `ref_reg`."""
    excl = exclude or set()
    cands = [r for r in range(1, 32) if hamming5(r, ref_reg) == h_dist and r not in excl]
    if not cands:
        raise RuntimeError(f"No valid register at H={h_dist} from x{ref_reg} excluding {excl}")
    return int(cands[int(rng.integers(0, len(cands)))])


def _sample_far_reg(rng: np.random.Generator, ref_reg: int, *, min_h: int = 4, exclude: set[int] | None = None) -> int:
    excl = exclude or set()
    cands = [r for r in range(1, 32) if hamming5(r, ref_reg) >= min_h and r not in excl]
    if not cands:
        cands = [r for r in range(1, 32) if r != ref_reg and r not in excl]
    return int(cands[int(rng.integers(0, len(cands)))])


def _rand_alu_op(rng: np.random.Generator, rd: int, rs1: int, rs2: int) -> int:
    choice = int(rng.integers(0, 4))
    if choice == 0:
        return enc_r(0x00, rs2, rs1, 0, rd)  # add
    if choice == 1:
        return enc_r(0x20, rs2, rs1, 0, rd)  # sub
    if choice == 2:
        return enc_r(0x00, rs2, rs1, 4, rd)  # xor
    return enc_r(0x00, rs2, rs1, 6, rd)      # or


def _max_carry_chain(a: int, b: int) -> int:
    """Exact maximum consecutive carry propagation chain length for 32-bit unsigned a + b."""
    c = 0
    cur = 0
    best = 0
    for k in range(32):
        ak = (a >> k) & 1
        bk = (b >> k) & 1
        g = ak & bk
        p = ak ^ bk
        if g:
            cur = 1
            c = 1
        elif c and p:
            cur += 1
        else:
            cur = 0
            c = 0
        if cur > best:
            best = cur
    return best


def _max_borrow_chain(a: int, b: int) -> int:
    """Exact maximum consecutive borrow propagation chain length for 32-bit unsigned a - b."""
    bw = 0
    cur = 0
    best = 0
    for k in range(32):
        ak = (a >> k) & 1
        bk = (b >> k) & 1
        g = (1 - ak) & bk
        p = 1 - (ak ^ bk)  # propagate borrow when a_k == b_k
        if g:
            cur = 1
            bw = 1
        elif bw and p:
            cur += 1
        else:
            cur = 0
            bw = 0
        if cur > best:
            best = cur
    return best


def _gen_exact_carry_pair(rng: np.random.Generator, length: int, *, fixed_start: int | None = None) -> tuple[int, int, int]:
    """Generate 32-bit (a, b, start_bit) whose exact maximum carry chain length equals `length`."""
    if length == 0:
        a = 0
        b = 0
        for k in range(32):
            choice = int(rng.integers(0, 3))
            if choice == 1:
                a |= 1 << k
            elif choice == 2:
                b |= 1 << k
        assert _max_carry_chain(a, b) == 0
        return a, b, -1

    s = int(rng.integers(0, 32 - length)) if fixed_start is None else fixed_start
    a = 0
    b = 0
    # Generate at bit s
    a |= 1 << s
    b |= 1 << s
    # Propagate at bits s+1 .. s+length-1
    for k in range(s + 1, s + length):
        if int(rng.integers(0, 2)) == 0:
            a |= 1 << k
        else:
            b |= 1 << k
    # Absorb at bit s+length: (0, 0) so carry terminates cleanly at s+length
    # All other bits: choose from {(0,0), (0,1), (1,0)} so no extra generate occurs
    for k in range(32):
        if s <= k <= s + length:
            continue
        choice = int(rng.integers(0, 3))
        if choice == 1:
            a |= 1 << k
        elif choice == 2:
            b |= 1 << k
    got = _max_carry_chain(a, b)
    assert got == length, f"Expected carry chain {length}, got {got} (s={s})"
    return a, b, s


def _gen_exact_borrow_pair(rng: np.random.Generator, length: int, *, fixed_start: int | None = None) -> tuple[int, int, int]:
    """Generate 32-bit (a, b, start_bit) whose exact maximum borrow chain length equals `length`."""
    if length == 0:
        a = 0
        b = 0
        for k in range(32):
            choice = int(rng.integers(0, 3))
            if choice == 1:
                a |= 1 << k
            elif choice == 2:
                a |= 1 << k
                b |= 1 << k
        assert _max_borrow_chain(a, b) == 0
        return a, b, -1

    s = int(rng.integers(0, 32 - length)) if fixed_start is None else fixed_start
    a = 0
    b = 0
    # Generate borrow at bit s: (a=0, b=1)
    b |= 1 << s
    # Propagate borrow at bits s+1 .. s+length-1: a == b
    for k in range(s + 1, s + length):
        if int(rng.integers(0, 2)) == 1:
            a |= 1 << k
            b |= 1 << k
    # Absorb borrow at bit s+length: (a=1, b=0)
    a |= 1 << (s + length)
    # All other bits: choose from {(0,0), (1,0), (1,1)} so no extra borrow generate occurs
    for k in range(32):
        if s <= k <= s + length:
            continue
        choice = int(rng.integers(0, 3))
        if choice == 1:
            a |= 1 << k
        elif choice == 2:
            a |= 1 << k
            b |= 1 << k
    got = _max_borrow_chain(a, b)
    assert got == length, f"Expected borrow chain {length}, got {got} (s={s})"
    return a, b, s


# ===========================================================================
# Experiment 7: QK Attention Scores vs Register-Index Hamming Distance
# ===========================================================================

@torch.no_grad()
def _collect_qk_hamming_stats(
    model: LainVW4Core,
    batch: dict[str, torch.Tensor],
    *,
    consumer_lane: int,
    producer_lane: int,
    batch_chunk: int = 200,
) -> dict[str, np.ndarray]:
    """Run forward in chunks and extract pre-softmax QK logits & post-softmax attention weights.

    SA probes (shape [N, 12, 2, 8]):
      - B_same_bit: mean over b=0..31 of B_{consumer, b} -> B_{producer, b}
      - C1_to_C1:   C_{consumer, 1} -> C_{producer, 1}
      - C1_to_B:    mean over b=0..31 of C_{consumer, 1} -> B_{producer, b}
      - C0_to_C0:   C_{consumer, 0} -> C_{producer, 0}

    CA probes (shape [N, 12, 8]) over raw 4x32 instruction bit tokens (no x0..x31 regfile tokens):
      - C1_to_prod_rd:  mean over bits 7..11 of C_{consumer, 1} -> I_{producer, b}
      - C1_to_own_rs1:  mean over bits 15..19 of C_{consumer, 1} -> I_{consumer, b}
      - C1_to_own_rs2:  mean over bits 20..24 of C_{consumer, 1} -> I_{consumer, b}
      - B_to_prod_rd:   mean over q_b=0..31, k_b=7..11 of B_{consumer, q_b} -> I_{producer, k_b}
    """
    n = batch["pc_base"].shape[0]
    loops = model.config.num_loops
    n_h = model.config.n_heads
    sa_names = ("B_same_bit", "C1_to_C1", "C1_to_B", "C0_to_C0")
    ca_names = ("C1_to_prod_rd", "C1_to_own_rs1", "C1_to_own_rs2", "B_to_prod_rd")

    out: dict[str, np.ndarray] = {}
    for name in sa_names:
        out[f"sa_logit_{name}"] = np.empty((n, loops, 2, n_h), dtype=np.float32)
        out[f"sa_attn_{name}"] = np.empty((n, loops, 2, n_h), dtype=np.float32)
    for name in ca_names:
        out[f"ca_logit_{name}"] = np.empty((n, loops, n_h), dtype=np.float32)
        out[f"ca_attn_{name}"] = np.empty((n, loops, n_h), dtype=np.float32)
    out["fwd_rs1_prob_prod"] = np.empty((n,), dtype=np.float32)
    out["fwd_rs2_prob_prod"] = np.empty((n,), dtype=np.float32)

    q_b_start = consumer_lane * 32
    k_b_start = producer_lane * 32
    q_c0 = 128 + 2 * consumer_lane
    q_c1 = q_c0 + 1
    k_c0 = 128 + 2 * producer_lane
    k_c1 = k_c0 + 1
    prod_rd_idx = list(range(producer_lane * 32 + 7, producer_lane * 32 + 12))
    own_rs1_idx = list(range(consumer_lane * 32 + 15, consumer_lane * 32 + 20))
    own_rs2_idx = list(range(consumer_lane * 32 + 20, consumer_lane * 32 + 25))
    b_idx = torch.arange(32, device=batch["pc_base"].device)

    for s_idx in range(0, n, batch_chunk):
        e_idx = min(n, s_idx + batch_chunk)
        w, _, pre_ca_kv, w0_reinj = prepare_inputs(
            model,
            batch["pc_base"][s_idx:e_idx],
            batch["insts"][s_idx:e_idx],
            batch["rs1_vals"][s_idx:e_idx],
            batch["rs2_vals"][s_idx:e_idx],
        )
        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + get_loop_emb(model, t, "clamp_last").view(1, 1, -1)
            for sub_idx, sub in enumerate(model.sublayers):
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    ca_out, ca_ex = attn_forward_detailed(
                        sub.cross_attn,
                        sub.norm_ca(w),
                        precomputed_kv=pre_ca_kv,
                        need_scores=True,
                    )
                    w = w + ca_out
                    cs = ca_ex["scores"]
                    cw = ca_ex["weights"]
                    out["ca_logit_C1_to_prod_rd"][s_idx:e_idx, t] = cs[:, :, q_c1, prod_rd_idx].mean(dim=-1).cpu().numpy()
                    out["ca_attn_C1_to_prod_rd"][s_idx:e_idx, t] = cw[:, :, q_c1, prod_rd_idx].mean(dim=-1).cpu().numpy()
                    out["ca_logit_C1_to_own_rs1"][s_idx:e_idx, t] = cs[:, :, q_c1, own_rs1_idx].mean(dim=-1).cpu().numpy()
                    out["ca_attn_C1_to_own_rs1"][s_idx:e_idx, t] = cw[:, :, q_c1, own_rs1_idx].mean(dim=-1).cpu().numpy()
                    out["ca_logit_C1_to_own_rs2"][s_idx:e_idx, t] = cs[:, :, q_c1, own_rs2_idx].mean(dim=-1).cpu().numpy()
                    out["ca_attn_C1_to_own_rs2"][s_idx:e_idx, t] = cw[:, :, q_c1, own_rs2_idx].mean(dim=-1).cpu().numpy()
                    out["ca_logit_B_to_prod_rd"][s_idx:e_idx, t] = (
                        cs[:, :, q_b_start : q_b_start + 32, prod_rd_idx].mean(dim=(-2, -1)).cpu().numpy()
                    )
                    out["ca_attn_B_to_prod_rd"][s_idx:e_idx, t] = (
                        cw[:, :, q_b_start : q_b_start + 32, prod_rd_idx].mean(dim=(-2, -1)).cpu().numpy()
                    )

                h_sa = sub.norm_sa(w)
                sa_out, sa_ex = attn_forward_detailed(sub.self_attn, h_sa, h_sa, h_sa, need_scores=True)
                w = w + sa_out
                ss = sa_ex["scores"]
                sw = sa_ex["weights"]
                out["sa_logit_B_same_bit"][s_idx:e_idx, t, sub_idx] = (
                    ss[:, :, q_b_start + b_idx, k_b_start + b_idx].mean(dim=-1).cpu().numpy()
                )
                out["sa_attn_B_same_bit"][s_idx:e_idx, t, sub_idx] = (
                    sw[:, :, q_b_start + b_idx, k_b_start + b_idx].mean(dim=-1).cpu().numpy()
                )
                out["sa_logit_C1_to_C1"][s_idx:e_idx, t, sub_idx] = ss[:, :, q_c1, k_c1].cpu().numpy()
                out["sa_attn_C1_to_C1"][s_idx:e_idx, t, sub_idx] = sw[:, :, q_c1, k_c1].cpu().numpy()
                out["sa_logit_C1_to_B"][s_idx:e_idx, t, sub_idx] = (
                    ss[:, :, q_c1, k_b_start : k_b_start + 32].mean(dim=-1).cpu().numpy()
                )
                out["sa_attn_C1_to_B"][s_idx:e_idx, t, sub_idx] = (
                    sw[:, :, q_c1, k_b_start : k_b_start + 32].mean(dim=-1).cpu().numpy()
                )
                out["sa_logit_C0_to_C0"][s_idx:e_idx, t, sub_idx] = ss[:, :, q_c0, k_c0].cpu().numpy()
                out["sa_attn_C0_to_C0"][s_idx:e_idx, t, sub_idx] = sw[:, :, q_c0, k_c0].cpu().numpy()
                w = w + sub.ffn(sub.norm_ffn(w))

        ro = readout_dict(model, w)
        p1 = F.softmax(ro["fwd_rs1_logits"][:, consumer_lane, :], dim=-1)[:, producer_lane + 1]
        p2 = F.softmax(ro["fwd_rs2_logits"][:, consumer_lane, :], dim=-1)[:, producer_lane + 1]
        out["fwd_rs1_prob_prod"][s_idx:e_idx] = p1.cpu().numpy()
        out["fwd_rs2_prob_prod"][s_idx:e_idx] = p2.cpu().numpy()
    return out


def run_exp7(model: LainVW4Core, device: torch.device, out_dir: Path) -> dict[str, Any]:
    print("\n=== EXP 7: QK Attention Scores vs Register-Index Hamming Distance ===", flush=True)
    seed = 20260707
    rng = np.random.default_rng(seed)
    n_per_h = 1200

    # Build RS1-target dataset (L0 -> L1), stratified H=0..5, with H=1 evenly split across bits 0..4 and polarity
    h_vals = []
    diff_bit = []
    polarity = []  # +1 if rs1[b]=1, rd0[b]=0; -1 if rs1[b]=0, rd0[b]=1
    pc_list, inst_list, r1_list, r2_list = [], [], [], []
    for h in range(6):
        for i in range(n_per_h):
            if h == 1:
                bit_k = i % 5
                want_pol = 1 if (i // 5) % 2 == 0 else -1
                # Choose rd0 in 1..31 with bit_k matching desired polarity and rs1 != 0
                cands = []
                for rd0 in range(1, 32):
                    if want_pol == 1 and ((rd0 >> bit_k) & 1) == 0:
                        rs1_c = rd0 | (1 << bit_k)
                    elif want_pol == -1 and ((rd0 >> bit_k) & 1) == 1:
                        rs1_c = rd0 ^ (1 << bit_k)
                    else:
                        continue
                    if rs1_c != 0:
                        cands.append((rd0, rs1_c))
                rd0, rs1_c = cands[int(rng.integers(0, len(cands)))]
                db, pol = bit_k, want_pol
            else:
                rd0 = int(rng.integers(1, 31 if h == 5 else 32))
                rs1_c = _sample_reg_at_hamming(rng, rd0, h)
                db, pol = -1, 0
            rs2_c = _sample_far_reg(rng, rd0, min_h=4, exclude={rs1_c})
            rd1 = _sample_far_reg(rng, rd0, min_h=3)
            # L2, L3 independent disjoint regs
            a0, b0 = int(rng.integers(1, 32)), int(rng.integers(1, 32))
            r_other = [r for r in range(1, 32) if r not in {rd0, rd1}]
            regs2 = rng.choice(r_other, size=6, replace=False)
            insts = [
                _rand_alu_op(rng, rd0, a0, b0),
                _rand_alu_op(rng, rd1, rs1_c, rs2_c),
                _rand_alu_op(rng, int(regs2[0]), int(regs2[1]), int(regs2[2])),
                _rand_alu_op(rng, int(regs2[3]), int(regs2[4]), int(regs2[5])),
            ]
            pc_list.append(int(rng.integers(0x100, 0x2000)) << 2)
            inst_list.append(insts)
            r1_list.append([_rand_u32(rng) for _ in range(4)])
            r2_list.append([_rand_u32(rng) for _ in range(4)])
            h_vals.append(h)
            diff_bit.append(db)
            polarity.append(pol)

    h_arr = np.array(h_vals, dtype=np.int64)
    diff_bit_arr = np.array(diff_bit, dtype=np.int64)
    pol_arr = np.array(polarity, dtype=np.int64)
    bt_rs1 = build_torch_batch(
        np.array(pc_list, dtype=np.uint32),
        np.array(inst_list, dtype=np.uint32),
        np.array(r1_list, dtype=np.uint32),
        np.array(r2_list, dtype=np.uint32),
        device,
    )
    stats_rs1 = _collect_qk_hamming_stats(model, bt_rs1, consumer_lane=1, producer_lane=0, batch_chunk=200)

    # Secondary RS2-target dataset (N=600 per H) to confirm symmetric rs2 matching
    n_rs2_h = 600
    h2_vals = []
    pc2, inst2, r1_2, r2_2 = [], [], [], []
    for h in range(6):
        for _ in range(n_rs2_h):
            rd0 = int(rng.integers(1, 31 if h == 5 else 32))
            rs2_c = _sample_reg_at_hamming(rng, rd0, h)
            rs1_c = _sample_far_reg(rng, rd0, min_h=4, exclude={rs2_c})
            rd1 = _sample_far_reg(rng, rd0, min_h=3)
            a0, b0 = int(rng.integers(1, 32)), int(rng.integers(1, 32))
            r_other = [r for r in range(1, 32) if r not in {rd0, rd1}]
            regs2 = rng.choice(r_other, size=6, replace=False)
            pc2.append(int(rng.integers(0x100, 0x2000)) << 2)
            inst2.append([
                _rand_alu_op(rng, rd0, a0, b0),
                _rand_alu_op(rng, rd1, rs1_c, rs2_c),
                _rand_alu_op(rng, int(regs2[0]), int(regs2[1]), int(regs2[2])),
                _rand_alu_op(rng, int(regs2[3]), int(regs2[4]), int(regs2[5])),
            ])
            r1_2.append([_rand_u32(rng) for _ in range(4)])
            r2_2.append([_rand_u32(rng) for _ in range(4)])
            h2_vals.append(h)
    h2_arr = np.array(h2_vals, dtype=np.int64)
    bt_rs2 = build_torch_batch(
        np.array(pc2, dtype=np.uint32),
        np.array(inst2, dtype=np.uint32),
        np.array(r1_2, dtype=np.uint32),
        np.array(r2_2, dtype=np.uint32),
        device,
    )
    stats_rs2 = _collect_qk_hamming_stats(model, bt_rs2, consumer_lane=1, producer_lane=0, batch_chunk=200)

    # Summarize SA & CA heads (all 16 SA shared heads and 8 CA shared heads across t=0..11)
    def _summarize_by_h(vals_1d: np.ndarray, hs: np.ndarray) -> list[dict[str, Any]]:
        rows = []
        for h in range(6):
            ci = bootstrap_mean_ci(vals_1d[hs == h], n_boot=1000, seed=seed + h)
            rows.append({"H": h, **ci})
        return rows

    sa_head_rankings = []
    for probe in ("B_same_bit", "C1_to_C1", "C1_to_B", "C0_to_C0"):
        lg = stats_rs1[f"sa_logit_{probe}"]  # [N, 12, 2, 8]
        aw = stats_rs1[f"sa_attn_{probe}"]
        for s in range(2):
            for h_idx in range(8):
                # Find peak loop where |mean(H=0) - mean(H=5)| is maximal
                d_loop = np.abs(lg[h_arr == 0, :, s, h_idx].mean(axis=0) - lg[h_arr == 5, :, s, h_idx].mean(axis=0))
                t_peak = int(np.argmax(d_loop))
                mean_lg = lg[:, :, s, h_idx].mean(axis=1)
                mean_aw = aw[:, :, s, h_idx].mean(axis=1)
                peak_lg = lg[:, t_peak, s, h_idx]
                peak_aw = aw[:, t_peak, s, h_idx]
                gap_peak = float(peak_lg[h_arr == 0].mean() - peak_lg[h_arr == 5].mean())
                gap_h0_h1 = float(peak_lg[h_arr == 0].mean() - peak_lg[h_arr == 1].mean())
                sa_head_rankings.append({
                    "probe": probe,
                    "sublayer": s,
                    "head": h_idx,
                    "label": f"S{s}.H{h_idx}",
                    "peak_loop": t_peak,
                    "gap_H0_minus_H5_peak_logit": round(gap_peak, 5),
                    "gap_H0_minus_H1_peak_logit": round(gap_h0_h1, 5),
                    "gap_H0_minus_H5_peak_attn": round(float(peak_aw[h_arr == 0].mean() - peak_aw[h_arr == 5].mean()), 5),
                    "peak_logit_corr": {"pearson_r": round(float(np.corrcoef(h_arr, peak_lg)[0, 1]) if peak_lg.std() > 1e-12 else 0.0, 6)},
                    "mean_logit_corr": {"pearson_r": round(float(np.corrcoef(h_arr, mean_lg)[0, 1]) if mean_lg.std() > 1e-12 else 0.0, 6)},
                    "peak_logit_by_H": _summarize_by_h(peak_lg, h_arr),
                    "peak_attn_by_H": _summarize_by_h(peak_aw, h_arr),
                    "loop_gap_H0_H5_logit": [
                        round(float(lg[h_arr == 0, t, s, h_idx].mean() - lg[h_arr == 5, t, s, h_idx].mean()), 4)
                        for t in range(12)
                    ],
                })
    sa_head_rankings.sort(key=lambda r: -abs(r["gap_H0_minus_H5_peak_logit"]))
    # Full bootstrap Pearson+Spearman CIs for top-16 SA heads
    for idx_r, r in enumerate(sa_head_rankings[:16]):
        s_r, h_r, tp_r, pr_r = r["sublayer"], r["head"], r["peak_loop"], r["probe"]
        plg = stats_rs1[f"sa_logit_{pr_r}"][:, tp_r, s_r, h_r]
        mlg = stats_rs1[f"sa_logit_{pr_r}"][:, :, s_r, h_r].mean(axis=1)
        r["peak_logit_corr"] = corr_with_ci(h_arr, plg, n_boot=400, seed=seed + idx_r)
        r["mean_logit_corr"] = corr_with_ci(h_arr, mlg, n_boot=400, seed=seed + 100 + idx_r)

    ca_head_rankings = []
    for probe in ("C1_to_prod_rd", "B_to_prod_rd", "C1_to_own_rs1", "C1_to_own_rs2"):
        lg = stats_rs1[f"ca_logit_{probe}"]  # [N, 12, 8]
        aw = stats_rs1[f"ca_attn_{probe}"]
        for h_idx in range(8):
            d_loop = np.abs(lg[h_arr == 0, :, h_idx].mean(axis=0) - lg[h_arr == 5, :, h_idx].mean(axis=0))
            t_peak = int(np.argmax(d_loop))
            peak_lg = lg[:, t_peak, h_idx]
            peak_aw = aw[:, t_peak, h_idx]
            ca_head_rankings.append({
                "probe": probe,
                "head": h_idx,
                "label": f"CA.H{h_idx}",
                "peak_loop": t_peak,
                "gap_H0_minus_H5_peak_logit": round(float(peak_lg[h_arr == 0].mean() - peak_lg[h_arr == 5].mean()), 5),
                "gap_H0_minus_H1_peak_logit": round(float(peak_lg[h_arr == 0].mean() - peak_lg[h_arr == 1].mean()), 5),
                "gap_H0_minus_H5_peak_attn": round(float(peak_aw[h_arr == 0].mean() - peak_aw[h_arr == 5].mean()), 5),
                "peak_logit_corr": corr_with_ci(h_arr, peak_lg, n_boot=500, seed=seed + 200 + h_idx),
                "peak_logit_by_H": _summarize_by_h(peak_lg, h_arr),
                "peak_attn_by_H": _summarize_by_h(peak_aw, h_arr),
                "loop_gap_H0_H5_logit": [
                    round(float(lg[h_arr == 0, t, h_idx].mean() - lg[h_arr == 5, t, h_idx].mean()), 4)
                    for t in range(12)
                ],
            })
    ca_head_rankings.sort(key=lambda r: -abs(r["gap_H0_minus_H5_peak_logit"]))

    # Bit-specific sensitivity decomposition (bits 0..4) for top-5 SA & top-3 CA register-matching entries
    bit_sensitivity = []
    for entry in sa_head_rankings[:5]:
        probe, s, h_idx, tp = entry["probe"], entry["sublayer"], entry["head"], entry["peak_loop"]
        lg_p = stats_rs1[f"sa_logit_{probe}"][:, tp, s, h_idx]
        aw_p = stats_rs1[f"sa_attn_{probe}"][:, tp, s, h_idx]
        h0_mean = float(lg_p[h_arr == 0].mean())
        h0_aw = float(aw_p[h_arr == 0].mean())
        per_bit = []
        for k in range(5):
            mk = (h_arr == 1) & (diff_bit_arr == k)
            mk_pos = mk & (pol_arr == 1)
            mk_neg = mk & (pol_arr == -1)
            drop_ci = bootstrap_mean_ci(h0_mean - lg_p[mk], n_boot=1000, seed=seed + 300 + k)
            per_bit.append({
                "bit": k,
                "logit_drop_from_H0": drop_ci,
                "attn_drop_from_H0": round(h0_aw - float(aw_p[mk].mean()), 6),
                "pol_rs1_1_rd_0_mean_logit": round(float(lg_p[mk_pos].mean()), 5),
                "pol_rs1_0_rd_1_mean_logit": round(float(lg_p[mk_neg].mean()), 5),
                "polarity_asym": round(float(lg_p[mk_pos].mean() - lg_p[mk_neg].mean()), 5),
            })
        drops = np.array([b["logit_drop_from_H0"]["mean"] for b in per_bit])
        cv = float(drops.std(ddof=1) / max(abs(drops.mean()), 1e-6))
        bit_sensitivity.append({
            "kind": "SA",
            "label": entry["label"],
            "probe": probe,
            "peak_loop": tp,
            "H0_mean_logit": round(h0_mean, 5),
            "per_bit": per_bit,
            "drop_coeff_of_variation": round(cv, 4),
        })

    for entry in ca_head_rankings[:3]:
        probe, h_idx, tp = entry["probe"], entry["head"], entry["peak_loop"]
        lg_p = stats_rs1[f"ca_logit_{probe}"][:, tp, h_idx]
        aw_p = stats_rs1[f"ca_attn_{probe}"][:, tp, h_idx]
        h0_mean = float(lg_p[h_arr == 0].mean())
        per_bit = []
        for k in range(5):
            mk = (h_arr == 1) & (diff_bit_arr == k)
            per_bit.append({
                "bit": k,
                "logit_drop_from_H0": bootstrap_mean_ci(h0_mean - lg_p[mk], n_boot=1000, seed=seed + 400 + k),
                "attn_drop_from_H0": round(float(aw_p[h_arr == 0].mean() - aw_p[mk].mean()), 6),
            })
        bit_sensitivity.append({
            "kind": "CA",
            "label": entry["label"],
            "probe": probe,
            "peak_loop": tp,
            "H0_mean_logit": round(h0_mean, 5),
            "per_bit": per_bit,
        })

    # RS2 symmetry check on top SA head
    top_sa = sa_head_rankings[0]
    rs2_lg = stats_rs2[f"sa_logit_{top_sa['probe']}"][:, top_sa["peak_loop"], top_sa["sublayer"], top_sa["head"]]
    rs2_aw = stats_rs2[f"sa_attn_{top_sa['probe']}"][:, top_sa["peak_loop"], top_sa["sublayer"], top_sa["head"]]
    rs2_check = {
        "label": top_sa["label"],
        "probe": top_sa["probe"],
        "peak_loop": top_sa["peak_loop"],
        "logit_corr": corr_with_ci(h2_arr, rs2_lg, n_boot=500, seed=seed + 500),
        "logit_by_H": _summarize_by_h(rs2_lg, h2_arr),
        "attn_by_H": _summarize_by_h(rs2_aw, h2_arr),
    }

    # Distractor Leakage & Margin Degradation tests (N=512 per H in 1..5)
    n_dist = 512
    # (a) Competing distractor: L0=true producer (rd0), L1=distractor (H(rd1, rd0)=d), L2=consumer (rs1=rd0)
    comp_results = []
    # (b) Pure non-RAW false-positive distractor: L0 has H(rd0, rs1_1)=d, L1 reads rs1_1 from regfile
    fp_results = []
    top_s, top_h, top_t = top_sa["sublayer"], top_sa["head"], top_sa["peak_loop"]
    for d_h in range(1, 6):
        # Competing distractor
        pcs, insts_c, r1s, r2s = [], [], [], []
        for _ in range(n_dist):
            rd0 = int(rng.integers(1, 31 if d_h == 5 else 32))
            rd1 = _sample_reg_at_hamming(rng, rd0, d_h)
            rd2 = _sample_far_reg(rng, rd0, min_h=2, exclude={rd1})
            rs2_2 = _sample_far_reg(rng, rd0, min_h=4, exclude={rd1})
            a0, b0 = int(rng.integers(1, 32)), int(rng.integers(1, 32))
            a1, b1 = _sample_far_reg(rng, rd0, min_h=2), _sample_far_reg(rng, rd0, min_h=2)
            # L3 independent
            others = [r for r in range(1, 32) if r not in {rd0, rd1, rd2}]
            rg3 = rng.choice(others, size=3, replace=False)
            pcs.append(int(rng.integers(0x100, 0x2000)) << 2)
            insts_c.append([
                _rand_alu_op(rng, rd0, a0, b0),
                _rand_alu_op(rng, rd1, a1, b1),
                _rand_alu_op(rng, rd2, rd0, rs2_2),
                _rand_alu_op(rng, int(rg3[0]), int(rg3[1]), int(rg3[2])),
            ])
            r1s.append([_rand_u32(rng) for _ in range(4)])
            r2s.append([_rand_u32(rng) for _ in range(4)])
        bt_c = build_torch_batch(
            np.array(pcs, dtype=np.uint32),
            np.array(insts_c, dtype=np.uint32),
            np.array(r1s, dtype=np.uint32),
            np.array(r2s, dtype=np.uint32),
            device,
        )
        st_l2_l0 = _collect_qk_hamming_stats(model, bt_c, consumer_lane=2, producer_lane=0, batch_chunk=256)
        st_l2_l1 = _collect_qk_hamming_stats(model, bt_c, consumer_lane=2, producer_lane=1, batch_chunk=256)
        out_c = model(bt_c["pc_base"], bt_c["insts"], bt_c["rs1_vals"], bt_c["rs2_vals"])
        pred_c = {
            "alu_out": ((out_c.alu_out_logits > 0).long() << model._bit_shifts).sum(dim=-1),
            "alu_logits": out_c.alu_out_logits.float(),
            "fwd_rs1": out_c.fwd_rs1_logits.argmax(dim=-1),
        }
        l2_ok = (pred_c["alu_out"][:, 2] == bt_c["alu_out"][:, 2]).cpu().numpy()
        t_bits = ((bt_c["alu_out"][:, 2].unsqueeze(-1) >> model._bit_shifts) & 1).float()
        l2_m = (pred_c["alu_logits"][:, 2] * (t_bits * 2 - 1)).amin(dim=-1).cpu().numpy()
        l0_lg = st_l2_l0["sa_logit_B_same_bit"][:, top_t, top_s, top_h]
        l1_lg = st_l2_l1["sa_logit_B_same_bit"][:, top_t, top_s, top_h]
        l0_aw = st_l2_l0["sa_attn_B_same_bit"][:, top_t, top_s, top_h]
        l1_aw = st_l2_l1["sa_attn_B_same_bit"][:, top_t, top_s, top_h]
        comp_results.append({
            "distractor_H": d_h,
            "n": n_dist,
            "L2_exact_acc": wilson_ci(int(l2_ok.sum()), n_dist),
            "L2_min_margin": bootstrap_mean_ci(l2_m, n_boot=1000, seed=seed + 600 + d_h),
            "fwd_rs1_acc": wilson_ci(int((pred_c["fwd_rs1"][:, 2] == 1).sum().item()), n_dist),
            "top_sa_attn_true_L0": bootstrap_mean_ci(l0_aw, n_boot=1000, seed=seed + 610 + d_h),
            "top_sa_attn_distractor_L1": bootstrap_mean_ci(l1_aw, n_boot=1000, seed=seed + 620 + d_h),
            "top_sa_logit_margin_L0_minus_L1": bootstrap_mean_ci(l0_lg - l1_lg, n_boot=1000, seed=seed + 630 + d_h),
        })

        # Non-RAW false positive distractor (reuse rs1 batch slice where H==d_h)
        mask_d = h_arr == d_h
        idx_d = np.flatnonzero(mask_d)[:n_dist]
        idx_t = torch.from_numpy(idx_d).to(device)
        out_f = model(
            bt_rs1["pc_base"][idx_t],
            bt_rs1["insts"][idx_t],
            bt_rs1["rs1_vals"][idx_t],
            bt_rs1["rs2_vals"][idx_t],
        )
        l1_alu_pred = ((out_f.alu_out_logits[:, 1] > 0).long() << model._bit_shifts).sum(dim=-1)
        l1_ok_f = (l1_alu_pred == bt_rs1["alu_out"][idx_t, 1]).cpu().numpy()
        tb_f = ((bt_rs1["alu_out"][idx_t, 1].unsqueeze(-1) >> model._bit_shifts) & 1).float()
        l1_mf = (out_f.alu_out_logits[:, 1].float() * (tb_f * 2 - 1)).amin(dim=-1).cpu().numpy()
        fp_fwd = (out_f.fwd_rs1_logits[:, 1].argmax(dim=-1) == 1).cpu().numpy()
        fp_results.append({
            "non_raw_H": d_h,
            "n": int(len(idx_d)),
            "L1_exact_acc": wilson_ci(int(l1_ok_f.sum()), int(len(idx_d))),
            "L1_min_margin": bootstrap_mean_ci(l1_mf, n_boot=1000, seed=seed + 700 + d_h),
            "false_positive_fwd_rate": wilson_ci(int(fp_fwd.sum()), int(len(idx_d))),
            "mean_prob_fwd_L0": bootstrap_mean_ci(stats_rs1["fwd_rs1_prob_prod"][idx_d], n_boot=1000, seed=seed + 710 + d_h),
            "top_sa_attn_L1_to_L0": bootstrap_mean_ci(
                stats_rs1[f"sa_attn_{top_sa['probe']}"][idx_d, top_t, top_s, top_h],
                n_boot=1000,
                seed=seed + 720 + d_h,
            ),
            "top_sa_logit_L1_to_L0": bootstrap_mean_ci(
                stats_rs1[f"sa_logit_{top_sa['probe']}"][idx_d, top_t, top_s, top_h],
                n_boot=1000,
                seed=seed + 730 + d_h,
            ),
        })

    # Clean forwarding accuracy across H=0..5
    fwd_prob_by_H = [
        {"H": h, **bootstrap_mean_ci(stats_rs1["fwd_rs1_prob_prod"][h_arr == h], n_boot=1000, seed=seed + 800 + h)}
        for h in range(6)
    ]

    result = {
        "experiment": "Exp 7: QK Attention Scores vs Register-Index Hamming Distance",
        "seed": seed,
        "n_per_hamming_rs1": n_per_h,
        "n_per_hamming_rs2": n_rs2_h,
        "n_distractor_per_H": n_dist,
        "architecture_note": (
            "LainVW4Core Cross-Attention has NO register-file tokens (x0..x31); "
            "its 128 KV tokens are the raw 4x32 instruction machine-code bits I_{w, 0..31}. "
            "Self-Attention attends over 172 working tokens (128 B_{w,b}, 8 C_{w,0..1}, 32 P_b, 4 G). "
            "Only Sub-layer 0 contains Cross-Attention (shared across all 12 loops)."
        ),
        "top_sa_register_matching_heads": sa_head_rankings[:16],
        "top_ca_register_matching_heads": ca_head_rankings[:12],
        "all_sa_B_same_bit": [r for r in sa_head_rankings if r["probe"] == "B_same_bit"],
        "all_sa_C1_to_C1": [r for r in sa_head_rankings if r["probe"] == "C1_to_C1"],
        "all_ca_C1_to_prod_rd": [r for r in ca_head_rankings if r["probe"] == "C1_to_prod_rd"],
        "bit_specific_H1_decomposition": bit_sensitivity,
        "rs2_symmetry_check": rs2_check,
        "fwd_rs1_prob_by_H": fwd_prob_by_H,
        "distractor_competing_L0_prod_L1_dist_L2_cons": comp_results,
        "distractor_non_raw_false_positive": fp_results,
    }
    _save_json(out_dir, "part2_exp7_qk_hamming.json", result)
    print(
        f"  Top SA: {sa_head_rankings[0]['label']} ({sa_head_rankings[0]['probe']}, t={sa_head_rankings[0]['peak_loop']}) "
        f"gap H0-H5={sa_head_rankings[0]['gap_H0_minus_H5_peak_logit']:.3f} r={sa_head_rankings[0]['peak_logit_corr']['pearson_r']:.3f}",
        flush=True,
    )
    print(
        f"  Top CA: {ca_head_rankings[0]['label']} ({ca_head_rankings[0]['probe']}, t={ca_head_rankings[0]['peak_loop']}) "
        f"gap H0-H5={ca_head_rankings[0]['gap_H0_minus_H5_peak_logit']:.3f} r={ca_head_rankings[0]['peak_logit_corr']['pearson_r']:.3f}",
        flush=True,
    )
    return result


# ===========================================================================
# Experiment 8: OV Circuit Information Transfer Analysis
# ===========================================================================

def run_exp8(model: LainVW4Core, device: torch.device, out_dir: Path) -> dict[str, Any]:
    print("\n=== EXP 8: OV Circuit Information Transfer Analysis ===", flush=True)
    seed = 20260808
    rng = np.random.default_rng(seed)

    # 1. Rank all 16 SA shared heads and 8 CA shared heads by zero-ablation impact on L0->L1 RAW + mixed ops
    raw_pilot = generate_w4_batch(512, seed=seed + 1, balanced_scenarios=True)
    pilot_bt = numpy_w4_batch_to_torch(raw_pilot, device)

    @torch.no_grad()
    def _eval_with_zero_head(kind: str, sub_idx: int, head_idx: int, bt: dict[str, torch.Tensor]) -> tuple[float, float, float]:
        w, _, pre_ca_kv, w0_reinj = prepare_inputs(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        for t in range(model.config.num_loops):
            if t > 0:
                w = w + w0_reinj
            w = w + get_loop_emb(model, t, "clamp_last").view(1, 1, -1)
            for s_i, sub in enumerate(model.sublayers):
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    ca_out, _ = attn_forward_detailed(
                        sub.cross_attn,
                        sub.norm_ca(w),
                        precomputed_kv=pre_ca_kv,
                        head_zero_ablate={head_idx} if (kind == "CA" and s_i == 0) else None,
                    )
                    w = w + ca_out
                h_sa = sub.norm_sa(w)
                sa_out, _ = attn_forward_detailed(
                    sub.self_attn,
                    h_sa,
                    h_sa,
                    h_sa,
                    head_zero_ablate={head_idx} if (kind == "SA" and s_i == sub_idx) else None,
                )
                w = w + sa_out
                w = w + sub.ffn(sub.norm_ffn(w))
        pred = readout_dict(model, w)
        em = eval_metrics_vs_targets(pred, bt, model._bit_shifts)
        raw_mask = (bt["fwd_rs1"] > 0) | (bt["fwd_rs2"] > 0)
        raw_alu_ok = float(((~raw_mask) | em["alu_lane_ok"])[raw_mask].float().mean().item()) if raw_mask.any() else 1.0
        return float(em["all_ok"].float().mean().item()), float(em["alu_ok"].float().mean().item()), raw_alu_ok

    base_all, base_alu, base_raw = _eval_with_zero_head("NONE", -1, -1, pilot_bt)
    sa_impacts = []
    for s_i in range(2):
        for h_i in range(8):
            a_all, a_alu, a_raw = _eval_with_zero_head("SA", s_i, h_i, pilot_bt)
            sa_impacts.append({
                "label": f"S{s_i}.H{h_i}",
                "kind": "SA",
                "sublayer": s_i,
                "head": h_i,
                "drop_all_ok": round(base_all - a_all, 5),
                "drop_alu_ok": round(base_alu - a_alu, 5),
                "drop_raw_lane_ok": round(base_raw - a_raw, 5),
            })
    sa_impacts.sort(key=lambda r: -(r["drop_all_ok"] + r["drop_raw_lane_ok"]))

    ca_impacts = []
    for h_i in range(8):
        a_all, a_alu, a_raw = _eval_with_zero_head("CA", 0, h_i, pilot_bt)
        ca_impacts.append({
            "label": f"CA.H{h_i}",
            "kind": "CA",
            "sublayer": 0,
            "head": h_i,
            "drop_all_ok": round(base_all - a_all, 5),
            "drop_alu_ok": round(base_alu - a_alu, 5),
            "drop_raw_lane_ok": round(base_raw - a_raw, 5),
        })
    ca_impacts.sort(key=lambda r: -(r["drop_all_ok"] + r["drop_raw_lane_ok"]))

    # Always include S0.H2 + top-5 SA heads (deduped) + top-3 CA heads
    selected_sa: list[tuple[int, int]] = [(0, 2)]
    for r in sa_impacts:
        pair = (r["sublayer"], r["head"])
        if pair not in selected_sa:
            selected_sa.append(pair)
        if len(selected_sa) >= 6:
            break
    selected_ca: list[int] = [r["head"] for r in ca_impacts[:3]]

    # 2. Build Dataset A: N=1600 (1200 train / 400 test) clean L0->L1 across 8 producer opcodes
    n_a = 1600
    n_tr = 1200
    op_names_8 = ["add", "sub", "xor", "or", "and", "addi", "sll", "srl"]
    pc_a, inst_a, r1_a, r2_a = [], [], [], []
    src_rd_a, src_op_a = [], []
    for i in range(n_a):
        op_c = i % 8
        rd0 = int(rng.integers(1, 32))
        a0, b0 = int(rng.integers(1, 32)), int(rng.integers(1, 32))
        if op_c == 0:
            i0 = enc_r(0x00, b0, a0, 0, rd0)
        elif op_c == 1:
            i0 = enc_r(0x20, b0, a0, 0, rd0)
        elif op_c == 2:
            i0 = enc_r(0x00, b0, a0, 4, rd0)
        elif op_c == 3:
            i0 = enc_r(0x00, b0, a0, 6, rd0)
        elif op_c == 4:
            i0 = enc_r(0x00, b0, a0, 7, rd0)
        elif op_c == 5:
            imm = int(rng.integers(-2048, 2048))
            i0 = enc_i(imm, a0, 0, rd0)
        elif op_c == 6:
            i0 = enc_r(0x00, b0, a0, 1, rd0)
        else:
            i0 = enc_r(0x00, b0, a0, 5, rd0)
        rd1 = _sample_far_reg(rng, rd0, min_h=1)
        rs2_1 = _sample_far_reg(rng, rd0, min_h=1)
        # Consumer L1 uses xor/add/or/sub reading rd0 on rs1
        i1 = _rand_alu_op(rng, rd1, rd0, rs2_1)
        others = [r for r in range(1, 32) if r not in {rd0, rd1}]
        rg = rng.choice(others, size=6, replace=False)
        pc_a.append(int(rng.integers(0x100, 0x2000)) << 2)
        inst_a.append([
            i0,
            i1,
            _rand_alu_op(rng, int(rg[0]), int(rg[1]), int(rg[2])),
            _rand_alu_op(rng, int(rg[3]), int(rg[4]), int(rg[5])),
        ])
        r1_a.append([_rand_u32(rng) for _ in range(4)])
        r2_a.append([_rand_u32(rng) for _ in range(4)])
        src_rd_a.append(rd0)
        src_op_a.append(op_c)
    perm_a = rng.permutation(n_a)
    pc_a_np = np.array(pc_a, dtype=np.uint32)[perm_a]
    inst_a_np = np.array(inst_a, dtype=np.uint32)[perm_a]
    r1_a_np = np.array(r1_a, dtype=np.uint32)[perm_a]
    r2_a_np = np.array(r2_a, dtype=np.uint32)[perm_a]
    src_rd_arr = np.array(src_rd_a, dtype=np.int64)[perm_a]
    src_op_arr = np.array(src_op_a, dtype=np.int64)[perm_a]
    bt_a = build_torch_batch(pc_a_np, inst_a_np, r1_a_np, r2_a_np, device)

    # Dataset B: fixed consumer L3, producer varies uniformly across {L0, L1, L2} (unconfounded lane-position probe!)
    n_b = 1200
    n_b_tr = 900
    pc_b, inst_b, r1_b, r2_b, src_lane_b = [], [], [], [], []
    for i in range(n_b):
        pl = i % 3
        rd_p = int(rng.integers(1, 32))
        others = [r for r in range(1, 32) if r != rd_p]
        rg = rng.choice(others, size=10, replace=False)
        ins4 = []
        cur = 2
        for w in range(3):
            if w == pl:
                ins4.append(_rand_alu_op(rng, rd_p, int(rg[0]), int(rg[1])))
            else:
                ins4.append(_rand_alu_op(rng, int(rg[cur]), int(rg[cur + 1]), int(rg[cur + 2])))
                cur += 3
        ins4.append(enc_r(0x00, int(rg[9]), rd_p, 4, int(rg[8])))  # L3: xor rd, rd_p, far
        pc_b.append(int(rng.integers(0x100, 0x2000)) << 2)
        inst_b.append(ins4)
        r1_b.append([_rand_u32(rng) for _ in range(4)])
        r2_b.append([_rand_u32(rng) for _ in range(4)])
        src_lane_b.append(pl)
    perm_b = rng.permutation(n_b)
    bt_b = build_torch_batch(
        np.array(pc_b, dtype=np.uint32)[perm_b],
        np.array(inst_b, dtype=np.uint32)[perm_b],
        np.array(r1_b, dtype=np.uint32)[perm_b],
        np.array(r2_b, dtype=np.uint32)[perm_b],
        device,
    )
    src_lane_arr = np.array(src_lane_b, dtype=np.int64)[perm_b]

    # Pick each SA head's peak active loop for L0->L1 forwarding via attention delta (or loop=7 default)
    @torch.no_grad()
    def _capture_z_and_h(
        bt: dict[str, torch.Tensor],
        kind: str,
        sub_idx: int,
        head_idx: int,
        loop_idx: int,
        tok_start: int,
        tok_end: int,
        c1_tok: int,
        chunk: int = 200,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = bt["pc_base"].shape[0]
        d = model.config.d_model
        z_bits = np.empty((n, 32, d), dtype=np.float32)
        h_post_bits = np.empty((n, 32, d), dtype=np.float32)
        z_c1 = np.empty((n, d), dtype=np.float32)
        z_b_mean = np.empty((n, d), dtype=np.float32)
        for s_i in range(0, n, chunk):
            e_i = min(n, s_i + chunk)
            w, _, pre_ca_kv, w0_reinj = prepare_inputs(
                model, bt["pc_base"][s_i:e_i], bt["insts"][s_i:e_i], bt["rs1_vals"][s_i:e_i], bt["rs2_vals"][s_i:e_i]
            )
            for t in range(loop_idx + 1):
                if t > 0:
                    w = w + w0_reinj
                w = w + get_loop_emb(model, t, "clamp_last").view(1, 1, -1)
                for si, sub in enumerate(model.sublayers):
                    if sub.cross_attn is not None and sub.norm_ca is not None:
                        cap_ca = {head_idx} if (kind == "CA" and si == 0 and t == loop_idx) else None
                        ca_out, ca_ex = attn_forward_detailed(
                            sub.cross_attn, sub.norm_ca(w), precomputed_kv=pre_ca_kv, capture_head_z=cap_ca
                        )
                        w = w + ca_out
                        if cap_ca:
                            zh = ca_ex["z_head"][head_idx]
                            z_bits[s_i:e_i] = zh[:, tok_start:tok_end, :].cpu().numpy()
                            h_post_bits[s_i:e_i] = w[:, tok_start:tok_end, :].cpu().numpy()
                            z_c1[s_i:e_i] = zh[:, c1_tok, :].cpu().numpy()
                            z_b_mean[s_i:e_i] = zh[:, tok_start:tok_end, :].mean(dim=1).cpu().numpy()
                    h_sa = sub.norm_sa(w)
                    cap_sa = {head_idx} if (kind == "SA" and si == sub_idx and t == loop_idx) else None
                    sa_out, sa_ex = attn_forward_detailed(sub.self_attn, h_sa, h_sa, h_sa, capture_head_z=cap_sa)
                    w = w + sa_out
                    if cap_sa:
                        zh = sa_ex["z_head"][head_idx]
                        z_bits[s_i:e_i] = zh[:, tok_start:tok_end, :].cpu().numpy()
                        h_post_bits[s_i:e_i] = w[:, tok_start:tok_end, :].cpu().numpy()
                        z_c1[s_i:e_i] = zh[:, c1_tok, :].cpu().numpy()
                        z_b_mean[s_i:e_i] = zh[:, tok_start:tok_end, :].mean(dim=1).cpu().numpy()
                    w = w + sub.ffn(sub.norm_ffn(w))
        return z_bits, h_post_bits, z_c1, z_b_mean

    # Helper for direct logit-lens projection on consumer B_{1, 0..31}
    w_alu = model.bit_head.weight[0].detach().cpu().numpy().astype(np.float64)  # [256]
    w_alu_t = model.bit_head.weight[0].detach()
    b_alu_t = model.bit_head.bias[0].detach()
    w_alu_unit = w_alu / max(np.linalg.norm(w_alu), 1e-12)

    src_alu_bits = (((bt_a["alu_out"][:, 0].unsqueeze(-1) >> model._bit_shifts) & 1).cpu().numpy()).astype(np.int64)
    dst_alu_bits = (((bt_a["alu_out"][:, 1].unsqueeze(-1) >> model._bit_shifts) & 1).cpu().numpy()).astype(np.int64)
    old_r1_bits = (((bt_a["rs1_vals"][:, 1].unsqueeze(-1) >> model._bit_shifts) & 1).cpu().numpy()).astype(np.int64)
    src_rd_bits = np.stack([(src_rd_arr >> k) & 1 for k in range(5)], axis=1).astype(np.int64)

    def _logit_lens_stats(z_b: np.ndarray, h_post_b: np.ndarray, target_bits: np.ndarray) -> dict[str, Any]:
        # Un-normed linear dot product z @ W_alu^T
        unnorm = np.einsum("nbd,d->nb", z_b.astype(np.float64), w_alu)
        sign_t = target_bits * 2.0 - 1.0
        unnorm_acc = float(((unnorm > 0).astype(np.int64) == target_bits).mean())
        unnorm_align = float((unnorm * sign_t).mean())
        # Cosine with W_alu
        z_norm = np.linalg.norm(z_b.astype(np.float64), axis=-1) + 1e-12
        cos_w = np.einsum("nbd,d->nb", z_b.astype(np.float64), w_alu_unit) / z_norm
        # Normed single-head logit lens through final_norm (LayerNorm) + bit_head
        zt = torch.from_numpy(z_b).to(device)
        ht = torch.from_numpy(h_post_b).to(device)
        with torch.no_grad():
            ln_z = (model.bit_head(model.final_norm(zt))[..., 0]).cpu().numpy().astype(np.float64)
            delta_ln = (
                model.bit_head(model.final_norm(ht))[..., 0]
                - model.bit_head(model.final_norm(ht - zt))[..., 0]
            ).cpu().numpy().astype(np.float64)
        return {
            "unnorm_acc": round(unnorm_acc, 5),
            "unnorm_signed_align": round(unnorm_align, 5),
            "mean_signed_cos_W_alu": round(float((cos_w * sign_t).mean()), 5),
            "final_norm_single_head_acc": round(float(((ln_z > 0).astype(np.int64) == target_bits).mean()), 5),
            "final_norm_single_head_align": round(float((ln_z * sign_t).mean()), 5),
            "marginal_ln_delta_acc": round(float(((delta_ln > 0).astype(np.int64) == target_bits).mean()), 5),
            "marginal_ln_delta_align": round(float((delta_ln * sign_t).mean()), 5),
        }

    # Counterfactual Value-Swap dataset (N=400 pairs, identical opcodes & regs, L0 operands differ!)
    n_swap = 400
    pc_sw, inst_sw, r1a_sw, r2a_sw, r1b_sw, r2b_sw = [], [], [], [], [], []
    inst_sw_add = []
    for _ in range(n_swap):
        x5a, x6a = _rand_u32(rng), _rand_u32(rng)
        x5b, x6b = _rand_u32(rng), _rand_u32(rng)
        while ((x5a + x6a) & MASK32 ^ (x5b + x6b) & MASK32).bit_count() < 10:
            x5b, x6b = _rand_u32(rng), _rand_u32(rng)
        x7, x8, x9, x10, x11, old1 = (_rand_u32(rng) for _ in range(6))
        pc_sw.append(int(rng.integers(0x100, 0x2000)) << 2)
        inst_sw.append([
            enc_r(0x00, 6, 5, 0, 1),    # L0: add x1, x5, x6
            enc_r(0x00, 7, 1, 4, 2),    # L1: xor x2, x1, x7
            enc_r(0x00, 9, 8, 0, 3),    # L2: add x3, x8, x9
            enc_r(0x20, 11, 10, 0, 4),  # L3: sub x4, x10, x11
        ])
        inst_sw_add.append([
            enc_r(0x00, 6, 5, 0, 1),
            enc_r(0x00, 7, 1, 0, 2),    # L1: add x2, x1, x7
            enc_r(0x00, 9, 8, 0, 3),
            enc_r(0x20, 11, 10, 0, 4),
        ])
        r1a_sw.append([x5a, old1, x8, x10])
        r2a_sw.append([x6a, x7, x9, x11])
        r1b_sw.append([x5b, old1, x8, x10])
        r2b_sw.append([x6b, x7, x9, x11])
    bt_swa = build_torch_batch(
        np.array(pc_sw, dtype=np.uint32), np.array(inst_sw, dtype=np.uint32),
        np.array(r1a_sw, dtype=np.uint32), np.array(r2a_sw, dtype=np.uint32), device,
    )
    bt_swb = build_torch_batch(
        np.array(pc_sw, dtype=np.uint32), np.array(inst_sw, dtype=np.uint32),
        np.array(r1b_sw, dtype=np.uint32), np.array(r2b_sw, dtype=np.uint32), device,
    )

    @torch.no_grad()
    def _run_ov_swap(
        kind: str,
        sub_idx: int,
        head_idx: int,
        loops_to_swap: list[int],
        mode: str,  # "v_src_B0" or "z_dst_B1"
    ) -> dict[str, Any]:
        # First capture donor B's V or z_head at target loops
        donor: dict[int, torch.Tensor] = {}
        w_b, _, pre_kv_b, reinj_b = prepare_inputs(model, bt_swb["pc_base"], bt_swb["insts"], bt_swb["rs1_vals"], bt_swb["rs2_vals"])
        swap_set = set(loops_to_swap)
        for t in range(model.config.num_loops):
            if t > 0:
                w_b = w_b + reinj_b
            w_b = w_b + get_loop_emb(model, t, "clamp_last").view(1, 1, -1)
            for si, sub in enumerate(model.sublayers):
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    cap_v = {head_idx} if (kind == "CA" and si == 0 and t in swap_set and mode == "v_src_B0") else None
                    cap_z = {head_idx} if (kind == "CA" and si == 0 and t in swap_set and mode == "z_dst_B1") else None
                    ca_out, ca_ex = attn_forward_detailed(
                        sub.cross_attn, sub.norm_ca(w_b), precomputed_kv=pre_kv_b, capture_v=cap_v, capture_head_z=cap_z
                    )
                    w_b = w_b + ca_out
                    if cap_v:
                        donor[t] = ca_ex["v"][head_idx]
                    if cap_z:
                        donor[t] = ca_ex["z_head"][head_idx]
                h_sa = sub.norm_sa(w_b)
                cap_v = {head_idx} if (kind == "SA" and si == sub_idx and t in swap_set and mode == "v_src_B0") else None
                cap_z = {head_idx} if (kind == "SA" and si == sub_idx and t in swap_set and mode == "z_dst_B1") else None
                sa_out, sa_ex = attn_forward_detailed(
                    sub.self_attn, h_sa, h_sa, h_sa, capture_v=cap_v, capture_head_z=cap_z
                )
                w_b = w_b + sa_out
                if cap_v:
                    donor[t] = sa_ex["v"][head_idx]
                if cap_z:
                    donor[t] = sa_ex["z_head"][head_idx]
                w_b = w_b + sub.ffn(sub.norm_ffn(w_b))

        # Run A with Q/K untouched and ONLY head_idx's V (at B0) or z_head (at B1) swapped from B!
        tok_idx = list(range(0, 32)) if mode == "v_src_B0" else list(range(32, 64))
        w_a, _, pre_kv_a, reinj_a = prepare_inputs(model, bt_swa["pc_base"], bt_swa["insts"], bt_swa["rs1_vals"], bt_swa["rs2_vals"])
        for t in range(model.config.num_loops):
            if t > 0:
                w_a = w_a + reinj_a
            w_a = w_a + get_loop_emb(model, t, "clamp_last").view(1, 1, -1)
            for si, sub in enumerate(model.sublayers):
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    v_sw = {head_idx: (donor[t], tok_idx)} if (kind == "CA" and si == 0 and t in swap_set and mode == "v_src_B0") else None
                    z_sw = {head_idx: (donor[t], tok_idx)} if (kind == "CA" and si == 0 and t in swap_set and mode == "z_dst_B1") else None
                    ca_out, _ = attn_forward_detailed(
                        sub.cross_attn, sub.norm_ca(w_a), precomputed_kv=pre_kv_a, head_v_swap=v_sw, head_z_override=z_sw
                    )
                    w_a = w_a + ca_out
                h_sa = sub.norm_sa(w_a)
                v_sw = {head_idx: (donor[t], tok_idx)} if (kind == "SA" and si == sub_idx and t in swap_set and mode == "v_src_B0") else None
                z_sw = {head_idx: (donor[t], tok_idx)} if (kind == "SA" and si == sub_idx and t in swap_set and mode == "z_dst_B1") else None
                sa_out, _ = attn_forward_detailed(
                    sub.self_attn, h_sa, h_sa, h_sa, head_v_swap=v_sw, head_z_override=z_sw
                )
                w_a = w_a + sa_out
                w_a = w_a + sub.ffn(sub.norm_ffn(w_a))

        pred = readout_dict(model, w_a)
        sh = model._bit_shifts
        bits_p = ((pred["alu_out"][:, 1].unsqueeze(-1) >> sh) & 1)
        bits_a = ((bt_swa["alu_out"][:, 1].unsqueeze(-1) >> sh) & 1)
        bits_b = ((bt_swb["alu_out"][:, 1].unsqueeze(-1) >> sh) & 1)
        diff_mask = bits_a != bits_b
        same_mask = ~diff_mask
        # Per-sample bit flip rate toward B on differing bits
        per_sample_flip = ((bits_p == bits_b) & diff_mask).float().sum(dim=-1) / diff_mask.float().sum(dim=-1).clamp_min(1.0)
        per_sample_collat = ((bits_p != bits_a) & same_mask).float().sum(dim=-1) / same_mask.float().sum(dim=-1).clamp_min(1.0)
        l1_exact_b = (pred["alu_out"][:, 1] == bt_swb["alu_out"][:, 1]).cpu().numpy()
        l1_exact_a = (pred["alu_out"][:, 1] == bt_swa["alu_out"][:, 1]).cpu().numpy()
        l0_still_a = (pred["alu_out"][:, 0] == bt_swa["alu_out"][:, 0]).cpu().numpy()
        return {
            "mode": mode,
            "loops": loops_to_swap if len(loops_to_swap) <= 4 else f"{loops_to_swap[0]}..{loops_to_swap[-1]}({len(loops_to_swap)})",
            "bit_flip_rate_toward_B": bootstrap_mean_ci(per_sample_flip.cpu().numpy(), n_boot=1000, seed=seed + 100),
            "collateral_flip_same_bits": bootstrap_mean_ci(per_sample_collat.cpu().numpy(), n_boot=1000, seed=seed + 101),
            "L1_exact_B": wilson_ci(int(l1_exact_b.sum()), n_swap),
            "L1_exact_A": wilson_ci(int(l1_exact_a.sum()), n_swap),
            "L0_still_A": wilson_ci(int(l0_still_a.sum()), n_swap),
        }

    # Verify clean baseline on swap pair (no return_states -> avoids storing 24x attention matrices!)
    out_swa_clean = model(bt_swa["pc_base"], bt_swa["insts"], bt_swa["rs1_vals"], bt_swa["rs2_vals"])
    out_swb_clean = model(bt_swb["pc_base"], bt_swb["insts"], bt_swb["rs1_vals"], bt_swb["rs2_vals"])
    alu_swa_clean = ((out_swa_clean.alu_out_logits > 0).long() << model._bit_shifts).sum(dim=-1)
    alu_swb_clean = ((out_swb_clean.alu_out_logits > 0).long() << model._bit_shifts).sum(dim=-1)
    clean_swa_ok = float((alu_swa_clean == bt_swa["alu_out"]).all(dim=-1).float().mean().item())
    clean_swb_ok = float((alu_swb_clean == bt_swb["alu_out"]).all(dim=-1).float().mean().item())

    # 3. Run all 3 OV analyses on selected SA heads (using loop=7 as representative active loop; plus S0.H2 sweep across loops!)
    head_analyses = []
    targets_to_run = [("SA", s_i, h_i, 7) for (s_i, h_i) in selected_sa] + [("CA", 0, h_i, 1) for h_i in selected_ca]
    for kind, s_i, h_i, t_rep in targets_to_run:
        label = f"S{s_i}.H{h_i}" if kind == "SA" else f"CA.H{h_i}"
        print(f"  Analyzing OV circuit of {label} (t={t_rep})...", flush=True)
        z_bits, h_post_bits, z_c1, z_b_mean = _capture_z_and_h(bt_a, kind, s_i, h_i, t_rep, 32, 64, 131)
        # (a) Ridge decoding probes on held-out test split (400 windows)
        # Per-bit source alu_out decoding from local z_head[1, b]
        per_bit_src_acc = []
        per_bit_dst_acc = []
        per_bit_old_acc = []
        # Sample all 32 bits cleanly
        for b in range(32):
            p_src = ridge_probe_binary(z_bits[:n_tr, b, :], src_alu_bits[:n_tr, b], z_bits[n_tr:, b, :], src_alu_bits[n_tr:, b], alphas=(1.0, 10.0, 100.0, 1000.0))
            p_dst = ridge_probe_binary(z_bits[:n_tr, b, :], dst_alu_bits[:n_tr, b], z_bits[n_tr:, b, :], dst_alu_bits[n_tr:, b], alphas=(1.0, 10.0, 100.0, 1000.0))
            p_old = ridge_probe_binary(z_bits[:n_tr, b, :], old_r1_bits[:n_tr, b], z_bits[n_tr:, b, :], old_r1_bits[n_tr:, b], alphas=(1.0, 10.0, 100.0, 1000.0))
            per_bit_src_acc.append(p_src["mean_acc"])
            per_bit_dst_acc.append(p_dst["mean_acc"])
            per_bit_old_acc.append(p_old["mean_acc"])

        # rd index (5 bits), opcode (8 classes) from C1 and from mean(B1)
        rd_from_c1 = ridge_probe_binary(z_c1[:n_tr], src_rd_bits[:n_tr], z_c1[n_tr:], src_rd_bits[n_tr:])
        rd_from_b = ridge_probe_binary(z_b_mean[:n_tr], src_rd_bits[:n_tr], z_b_mean[n_tr:], src_rd_bits[n_tr:])
        op_from_c1 = ridge_probe_multiclass(z_c1[:n_tr], src_op_arr[:n_tr], z_c1[n_tr:], src_op_arr[n_tr:], 8)
        op_from_b = ridge_probe_multiclass(z_b_mean[:n_tr], src_op_arr[:n_tr], z_b_mean[n_tr:], src_op_arr[n_tr:], 8)

        # Source lane position (3 classes) from Dataset B (fixed consumer L3, producer in {L0, L1, L2})
        _, _, z_c1_b, z_bmean_b = _capture_z_and_h(bt_b, kind, s_i, h_i, t_rep, 96, 128, 135)
        lane_from_c1 = ridge_probe_multiclass(z_c1_b[:n_b_tr], src_lane_arr[:n_b_tr], z_c1_b[n_b_tr:], src_lane_arr[n_b_tr:], 3)
        lane_from_b = ridge_probe_multiclass(z_bmean_b[:n_b_tr], src_lane_arr[:n_b_tr], z_bmean_b[n_b_tr:], src_lane_arr[n_b_tr:], 3)

        # (b) Direct Logit-Lens projection
        ll_src = _logit_lens_stats(z_bits[n_tr:], h_post_bits[n_tr:], src_alu_bits[n_tr:])
        ll_dst = _logit_lens_stats(z_bits[n_tr:], h_post_bits[n_tr:], dst_alu_bits[n_tr:])
        ll_old = _logit_lens_stats(z_bits[n_tr:], h_post_bits[n_tr:], old_r1_bits[n_tr:])

        # (c) Causal OV Value-Swap Intervention
        swaps = []
        if kind == "SA":
            for l_sw in ([t_rep], list(range(4, 12)), list(range(12))):
                swaps.append(_run_ov_swap("SA", s_i, h_i, l_sw, "v_src_B0"))
                swaps.append(_run_ov_swap("SA", s_i, h_i, l_sw, "z_dst_B1"))
        else:
            # Note: A and B share identical instructions, so CA V_ca is identical; swap z_dst_B1 only (reflects Q changes from B's stream)
            swaps.append(_run_ov_swap("CA", 0, h_i, list(range(12)), "z_dst_B1"))

        head_analyses.append({
            "label": label,
            "kind": kind,
            "sublayer": s_i,
            "head": h_i,
            "rep_loop": t_rep,
            "ridge_probes": {
                "src_alu_32bits_local": {
                    "mean_bit_acc": round(float(np.mean(per_bit_src_acc)), 5),
                    "ci_across_32_bits": bootstrap_mean_ci(np.array(per_bit_src_acc), n_boot=1000, seed=seed + 10),
                    "min_bit_acc": round(float(np.min(per_bit_src_acc)), 5),
                    "max_bit_acc": round(float(np.max(per_bit_src_acc)), 5),
                    "per_bit_acc": [round(float(x), 4) for x in per_bit_src_acc],
                },
                "dst_alu_32bits_local": {
                    "mean_bit_acc": round(float(np.mean(per_bit_dst_acc)), 5),
                    "ci_across_32_bits": bootstrap_mean_ci(np.array(per_bit_dst_acc), n_boot=1000, seed=seed + 11),
                },
                "old_rs1_32bits_control": {
                    "mean_bit_acc": round(float(np.mean(per_bit_old_acc)), 5),
                    "ci_across_32_bits": bootstrap_mean_ci(np.array(per_bit_old_acc), n_boot=1000, seed=seed + 12),
                },
                "src_rd_5bits_from_C1": rd_from_c1,
                "src_rd_5bits_from_Bmean": rd_from_b,
                "src_opcode_8cls_from_C1": op_from_c1,
                "src_opcode_8cls_from_Bmean": op_from_b,
                "src_lane_3cls_from_C1": lane_from_c1,
                "src_lane_3cls_from_Bmean": lane_from_b,
            },
            "logit_lens_projection": {
                "vs_src_alu_out": ll_src,
                "vs_dst_alu_out": ll_dst,
                "vs_old_rs1_control": ll_old,
            },
            "causal_ov_value_swap": swaps,
        })

    # Loop-by-loop trajectory specifically for S0.H2 (src_alu decoding & logit lens & V-swap across t=0..11)
    s0h2_loop_sweep = []
    for t in range(12):
        zb, hp, zc1, _ = _capture_z_and_h(bt_a, "SA", 0, 2, t, 32, 64, 131)
        # Fast 8-bit sample {0, 4, 8, 12, 16, 20, 24, 31} for loop sweep
        sample_bits = [0, 4, 8, 12, 16, 20, 24, 31]
        accs = [
            ridge_probe_binary(zb[:n_tr, b, :], src_alu_bits[:n_tr, b], zb[n_tr:, b, :], src_alu_bits[n_tr:, b], alphas=(1.0, 10.0, 100.0))["mean_acc"]
            for b in sample_bits
        ]
        ll = _logit_lens_stats(zb[n_tr:], hp[n_tr:], src_alu_bits[n_tr:])
        vsw = _run_ov_swap("SA", 0, 2, [t], "v_src_B0")
        s0h2_loop_sweep.append({
            "loop": t,
            "ridge_src_alu_8bit_mean_acc": round(float(np.mean(accs)), 5),
            "logit_lens_vs_src_alu": ll,
            "single_loop_v_swap_bit_flip": vsw["bit_flip_rate_toward_B"]["mean"],
            "single_loop_v_swap_L1_exact_B": vsw["L1_exact_B"]["p"],
        })

    result = {
        "experiment": "Exp 8: OV Circuit Information Transfer Analysis",
        "seed": seed,
        "pilot_n": 512,
        "pilot_baseline": {"all_ok": round(base_all, 5), "alu_ok": round(base_alu, 5), "raw_lane_ok": round(base_raw, 5)},
        "dataset_A_n_train": n_tr,
        "dataset_A_n_test": n_a - n_tr,
        "dataset_A_opcodes": op_names_8,
        "dataset_B_lane_probe_n_train": n_b_tr,
        "dataset_B_lane_probe_n_test": n_b - n_b_tr,
        "swap_n_pairs": n_swap,
        "swap_clean_baseline": {"A_all_exact": round(clean_swa_ok, 5), "B_all_exact": round(clean_swb_ok, 5)},
        "architecture_note": "final_norm in LainVW4Core is LayerNorm(256), not RMSNorm. All three logit-lens variants (un-normed linear, final_norm(z_head), and marginalized LayerNorm delta) are reported.",
        "all_sa_head_impacts": sa_impacts,
        "all_ca_head_impacts": ca_impacts,
        "selected_head_analyses": head_analyses,
        "s0h2_loop_sweep": s0h2_loop_sweep,
    }
    _save_json(out_dir, "part2_exp8_ov_circuit.json", result)
    for ha in head_analyses[:4]:
        vsw_all = [x for x in ha["causal_ov_value_swap"] if x["mode"] == "v_src_B0" and "12" in str(x["loops"])]
        fl = vsw_all[0]["bit_flip_rate_toward_B"]["mean"] if vsw_all else None
        print(
            f"  {ha['label']}: ridge src_alu={ha['ridge_probes']['src_alu_32bits_local']['mean_bit_acc']:.3f} "
            f"rd={ha['ridge_probes']['src_rd_5bits_from_C1']['mean_acc']:.3f} "
            f"op={ha['ridge_probes']['src_opcode_8cls_from_C1']['acc']:.3f} "
            f"lane={ha['ridge_probes']['src_lane_3cls_from_C1']['acc']:.3f} "
            f"LL_delta={ha['logit_lens_projection']['vs_src_alu_out']['marginal_ln_delta_acc']:.3f} "
            f"Vswap_flip={fl}",
            flush=True,
        )
    return result


# ===========================================================================
# Experiment 9: Addition Carry-Chain Length vs Compute Depth
# ===========================================================================

@torch.no_grad()
def _probe_24_layers(
    model: LainVW4Core,
    bt: dict[str, torch.Tensor],
    *,
    chunk: int = 160,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-layer [N, 24] lane-0 exact match, [N, 24, 32] lane-0 bit ok, [N, 24, 32] signed bit margins."""
    n = bt["pc_base"].shape[0]
    n_layers = model.config.num_loops * model.config.body_layers  # 24
    l0_em = np.empty((n, n_layers), dtype=np.bool_)
    l0_bit_ok = np.empty((n, n_layers, 32), dtype=np.bool_)
    l0_bit_margin = np.empty((n, n_layers, 32), dtype=np.float32)
    shifts = model._bit_shifts
    t_alu = bt["alu_out"][:, 0]
    t_bits = ((t_alu.unsqueeze(-1) >> shifts) & 1).float()
    t_sign = t_bits * 2.0 - 1.0

    for s_i in range(0, n, chunk):
        e_i = min(n, s_i + chunk)
        w, _, pre_ca_kv, w0_reinj = prepare_inputs(
            model, bt["pc_base"][s_i:e_i], bt["insts"][s_i:e_i], bt["rs1_vals"][s_i:e_i], bt["rs2_vals"][s_i:e_i]
        )
        t_alu_c = t_alu[s_i:e_i]
        t_bits_c = t_bits[s_i:e_i]
        t_sign_c = t_sign[s_i:e_i]
        li = 0
        for step in range(model.config.num_loops):
            if step > 0:
                w = w + w0_reinj
            w = w + get_loop_emb(model, step, "clamp_last").view(1, 1, -1)
            for sub in model.sublayers:
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    ca_out, _ = attn_forward_detailed(sub.cross_attn, sub.norm_ca(w), precomputed_kv=pre_ca_kv)
                    w = w + ca_out
                h_sa = sub.norm_sa(w)
                sa_out, _ = attn_forward_detailed(sub.self_attn, h_sa, h_sa, h_sa)
                w = w + sa_out
                w = w + sub.ffn(sub.norm_ffn(w))
                ro = model._readout(w)
                logits0 = ro[0][:, 0, :].float()
                pred_b = (logits0 > 0).float()
                pred_u = ((logits0 > 0).long() << shifts).sum(dim=-1)
                l0_em[s_i:e_i, li] = (pred_u == t_alu_c).cpu().numpy()
                l0_bit_ok[s_i:e_i, li] = (pred_b == t_bits_c).cpu().numpy()
                l0_bit_margin[s_i:e_i, li] = (logits0 * t_sign_c).cpu().numpy()
                li += 1
    return l0_em, l0_bit_ok, l0_bit_margin


def _first_stable_conv(ok_mat: np.ndarray, step_values: np.ndarray) -> np.ndarray:
    """First step where ok stays True through final step (nan if final step is False)."""
    n, k = ok_mat.shape
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        row = ok_mat[i]
        if not row[-1]:
            continue
        first = k - 1
        while first > 0 and row[first - 1]:
            first -= 1
        out[i] = float(step_values[first])
    return out


def run_exp9(model: LainVW4Core, device: torch.device, out_dir: Path) -> dict[str, Any]:
    print("\n=== EXP 9: Addition Carry-Chain Length vs Compute Depth ===", flush=True)
    seed = 20260909
    rng = np.random.default_rng(seed)
    lengths = [0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 31]
    n_per_l = 320
    half_steps = np.arange(1, 25, dtype=np.float64) * 0.5  # 0.5 .. 12.0 loops (24 sublayers)
    full_steps = np.arange(1, 13, dtype=np.float64)

    def _eval_op_suite(op_name: str) -> list[dict[str, Any]]:
        rows = []
        for L in lengths:
            pcs, insts_l, r1s, r2s, starts = [], [], [], [], []
            for _ in range(n_per_l):
                if op_name in ("ADD", "XOR"):
                    a, b, s = _gen_exact_carry_pair(rng, L)
                    i0 = enc_r(0x00, 2, 1, 0 if op_name == "ADD" else 4, 3)
                else:  # SUB
                    a, b, s = _gen_exact_borrow_pair(rng, L)
                    i0 = enc_r(0x20, 2, 1, 0, 3)
                pcs.append(int(rng.integers(0x100, 0x2000)) << 2)
                insts_l.append([
                    i0,
                    _rand_alu_op(rng, 6, 4, 5),
                    _rand_alu_op(rng, 9, 7, 8),
                    _rand_alu_op(rng, 12, 10, 11),
                ])
                r1s.append([a, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
                r2s.append([b, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
                starts.append(s)
            bt = build_torch_batch(
                np.array(pcs, dtype=np.uint32), np.array(insts_l, dtype=np.uint32),
                np.array(r1s, dtype=np.uint32), np.array(r2s, dtype=np.uint32), device,
            )
            em24, bok24, bm24 = _probe_24_layers(model, bt)
            em12 = em24[:, 1::2]  # after S1 of each loop t=1..12
            tconv_half = _first_stable_conv(em24, half_steps)
            tconv_full = _first_stable_conv(em12, full_steps)
            acc_curve_24 = em24.mean(axis=0)
            t95_half = float(half_steps[np.argmax(acc_curve_24 >= 0.95)]) if (acc_curve_24 >= 0.95).any() else float("nan")
            t99_half = float(half_steps[np.argmax(acc_curve_24 >= 0.99)]) if (acc_curve_24 >= 0.99).any() else float("nan")
            # Continuous margin crossing along the final absorbed bit s+L (or min bit margin)
            final_min_m = bm24[:, -1, :].min(axis=1)
            mean_min_m_curve = bm24.min(axis=2).mean(axis=0)
            t_m0 = float("nan")
            t_m2 = float("nan")
            for idx in range(1, 24):
                if math.isnan(t_m0) and mean_min_m_curve[idx] >= 0.0 and mean_min_m_curve[idx - 1] < 0.0:
                    frac = (0.0 - mean_min_m_curve[idx - 1]) / max(mean_min_m_curve[idx] - mean_min_m_curve[idx - 1], 1e-6)
                    t_m0 = float(half_steps[idx - 1] + 0.5 * frac)
                if math.isnan(t_m2) and mean_min_m_curve[idx] >= 2.0 and mean_min_m_curve[idx - 1] < 2.0:
                    frac = (2.0 - mean_min_m_curve[idx - 1]) / max(mean_min_m_curve[idx] - mean_min_m_curve[idx - 1], 1e-6)
                    t_m2 = float(half_steps[idx - 1] + 0.5 * frac)

            rows.append({
                "L": L,
                "n": n_per_l,
                "final_exact_acc": wilson_ci(int(em24[:, -1].sum()), n_per_l),
                "final_bit_acc": round(float(bok24[:, -1, :].mean()), 6),
                "final_min_margin": bootstrap_mean_ci(final_min_m, n_boot=1000, seed=seed + L),
                "final_mean_margin": bootstrap_mean_ci(bm24[:, -1, :].mean(axis=1), n_boot=1000, seed=seed + 100 + L),
                "t_conv_half_loop": bootstrap_mean_ci(tconv_half, n_boot=1000, seed=seed + 200 + L),
                "t_conv_full_loop": bootstrap_mean_ci(tconv_full, n_boot=1000, seed=seed + 300 + L),
                "t_95_half_loop": None if math.isnan(t95_half) else round(t95_half, 2),
                "t_99_half_loop": None if math.isnan(t99_half) else round(t99_half, 2),
                "t_min_margin_cross_0": None if math.isnan(t_m0) else round(t_m0, 4),
                "t_min_margin_cross_2": None if math.isnan(t_m2) else round(t_m2, 4),
                "acc_by_half_step": [round(float(x), 4) for x in acc_curve_24],
                "mean_min_margin_by_half_step": [round(float(x), 4) for x in mean_min_m_curve],
            })
        return rows

    add_rows = _eval_op_suite("ADD")
    xor_rows = _eval_op_suite("XOR")
    sub_rows = _eval_op_suite("SUB")

    # Per-bit convergence along carry chain for fixed_start=0 and L in {16, 24, 31} (clean wavefront!)
    def _per_bit_wavefront(op_name: str, L: int, n_w: int = 320) -> dict[str, Any]:
        pcs, insts_l, r1s, r2s = [], [], [], []
        for _ in range(n_w):
            if op_name == "ADD":
                a, b, _ = _gen_exact_carry_pair(rng, L, fixed_start=0)
                i0 = enc_r(0x00, 2, 1, 0, 3)
            else:
                a, b, _ = _gen_exact_borrow_pair(rng, L, fixed_start=0)
                i0 = enc_r(0x20, 2, 1, 0, 3)
            pcs.append(int(rng.integers(0x100, 0x2000)) << 2)
            insts_l.append([
                i0,
                _rand_alu_op(rng, 6, 4, 5),
                _rand_alu_op(rng, 9, 7, 8),
                _rand_alu_op(rng, 12, 10, 11),
            ])
            r1s.append([a, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
            r2s.append([b, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
        bt = build_torch_batch(
            np.array(pcs, dtype=np.uint32), np.array(insts_l, dtype=np.uint32),
            np.array(r1s, dtype=np.uint32), np.array(r2s, dtype=np.uint32), device,
        )
        _, bok24, bm24 = _probe_24_layers(model, bt)
        bit_stats = []
        t_means = []
        for k in range(L + 1):
            tck = _first_stable_conv(bok24[:, :, k], half_steps)
            ci = bootstrap_mean_ci(tck, n_boot=500, seed=seed + 900 + L * 40 + k)
            t_means.append(ci["mean"])
            bit_stats.append({
                "bit_k": k,
                "t_conv_half_loop": ci,
                "final_bit_acc": round(float(bok24[:, -1, k].mean()), 5),
                "acc_by_half_step": [round(float(x), 3) for x in bok24[:, :, k].mean(axis=0)],
            })
        ks = np.arange(0, L + 1, dtype=np.float64)
        ys = np.array(t_means, dtype=np.float64)
        valid = np.isfinite(ys)
        fits = {
            m: ols_fit_stats(ks[valid], ys[valid], model_name=m)
            for m in ("constant", "linear", "log2_plus1", "sqrt")
        }
        return {"op": op_name, "L": L, "n": n_w, "fixed_start": 0, "per_bit": bit_stats, "wavefront_fits": fits}

    wf_add_16 = _per_bit_wavefront("ADD", 16)
    wf_add_24 = _per_bit_wavefront("ADD", 24)
    wf_add_31 = _per_bit_wavefront("ADD", 31)
    wf_sub_31 = _per_bit_wavefront("SUB", 31)

    # Fit O(L) linear vs O(log L) models to mean t_conv(L) and t_min_margin_cross_0(L)
    def _compare_depth_models(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        xs, ys = [], []
        for r in rows:
            val = r[key]["mean"] if isinstance(r[key], dict) else r[key]
            if val is not None and math.isfinite(val):
                xs.append(float(r["L"]))
                ys.append(float(val))
        xa = np.array(xs, dtype=np.float64)
        ya = np.array(ys, dtype=np.float64)
        fits = {m: ols_fit_stats(xa, ya, model_name=m) for m in ("constant", "linear", "log2_plus1", "sqrt")}
        # Also positive-L only for log2(L)
        pos = xa >= 1.0
        fits["log2_pos_L_ge_1"] = ols_fit_stats(xa[pos], ya[pos], model_name="log2_pos")
        fits["linear_L_ge_1"] = ols_fit_stats(xa[pos], ya[pos], model_name="linear")
        delta_aic = fits["linear"]["aic"] - fits["log2_plus1"]["aic"]  # > 0 favors log2_plus1
        return {
            "metric": key,
            "x_L": [int(x) for x in xa],
            "y_val": [round(float(y), 5) for y in ya],
            "fits": fits,
            "delta_aic_linear_minus_log2plus1": round(float(delta_aic), 4),
            "preferred_model_by_aic": "log2_plus1" if delta_aic > 0 else "linear",
        }

    add_model_fits = {
        "t_conv_half_loop": _compare_depth_models(add_rows, "t_conv_half_loop"),
        "t_conv_full_loop": _compare_depth_models(add_rows, "t_conv_full_loop"),
        "t_min_margin_cross_0": _compare_depth_models(add_rows, "t_min_margin_cross_0"),
        "t_min_margin_cross_2": _compare_depth_models(add_rows, "t_min_margin_cross_2"),
    }
    sub_model_fits = {
        "t_conv_half_loop": _compare_depth_models(sub_rows, "t_conv_half_loop"),
        "t_min_margin_cross_0": _compare_depth_models(sub_rows, "t_min_margin_cross_0"),
    }
    xor_model_fits = {
        "t_conv_half_loop": _compare_depth_models(xor_rows, "t_conv_half_loop"),
    }

    # Bootstrap CI on delta_R^2 = R^2(log2_plus1) - R^2(linear) across L=0..31 by resampling means from (L, mean, se)
    # Wait: even cleaner, also compute bootstrap directly using L-level residuals / parametric bootstrap from reported std/n
    rng_bs = np.random.default_rng(seed + 777)
    dr2_list = []
    for _ in range(2000):
        yb = np.array([rng_bs.normal(r["t_conv_half_loop"]["mean"], r["t_conv_half_loop"]["std"] / math.sqrt(r["n"])) for r in add_rows])
        xa = np.array([float(r["L"]) for r in add_rows])
        r2_lin = ols_fit_stats(xa, yb, model_name="linear")["r2"]
        r2_log = ols_fit_stats(xa, yb, model_name="log2_plus1")["r2"]
        dr2_list.append(r2_log - r2_lin)
    add_model_fits["delta_r2_log2_minus_linear_ci"] = bootstrap_mean_ci(np.array(dr2_list), n_boot=500, seed=seed + 778)
    add_model_fits["delta_r2_direct_p25_p975"] = [
        round(float(np.percentile(dr2_list, 2.5)), 5),
        round(float(np.percentile(dr2_list, 97.5)), 5),
    ]

    result = {
        "experiment": "Exp 9: Addition Carry-Chain Length vs Compute Depth",
        "seed": seed,
        "chain_lengths": lengths,
        "n_per_length": n_per_l,
        "add_carry_suite": add_rows,
        "xor_zero_carry_control": xor_rows,
        "sub_borrow_control": sub_rows,
        "add_depth_model_fits": add_model_fits,
        "sub_depth_model_fits": sub_model_fits,
        "xor_depth_model_fits": xor_model_fits,
        "per_bit_wavefronts": {
            "ADD_L16": wf_add_16,
            "ADD_L24": wf_add_24,
            "ADD_L31": wf_add_31,
            "SUB_L31": wf_sub_31,
        },
    }
    _save_json(out_dir, "part2_exp9_carry_depth.json", result)
    f_add = add_model_fits["t_conv_half_loop"]
    print(
        f"  ADD t_conv(L=0)={add_rows[0]['t_conv_half_loop']['mean']:.2f}, t_conv(L=31)={add_rows[-1]['t_conv_half_loop']['mean']:.2f} | "
        f"R2 lin={f_add['fits']['linear']['r2']:.3f} vs log2={f_add['fits']['log2_plus1']['r2']:.3f} "
        f"(dAIC={f_add['delta_aic_linear_minus_log2plus1']:.2f}, pref={f_add['preferred_model_by_aic']})",
        flush=True,
    )
    print(
        f"  ADD_L31 wavefront R2 lin={wf_add_31['wavefront_fits']['linear']['r2']:.3f} vs "
        f"log2={wf_add_31['wavefront_fits']['log2_plus1']['r2']:.3f}",
        flush=True,
    )
    return result


# ===========================================================================
# Experiment 10: FFN Gate Instruction Selectivity & Causal Cluster Ablation
# ===========================================================================

def _build_16_class_corpus(rng: np.random.Generator, n_per_class: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    categories = [
        "ADD", "SUB", "ADDI", "XOR_XORI", "OR_ORI", "AND_ANDI",
        "SLL_SLLI", "SRL_SRLI", "SRA_SRAI", "SLT_SLTU",
        "LUI_AUIPC", "BEQ_BNE", "BLT_BGE_U", "JAL_JALR", "LOAD", "STORE",
    ]
    pcs, insts, r1s, r2s, labels = [], [], [], [], []
    for c_idx, cat in enumerate(categories):
        for i in range(n_per_class):
            rd = int(rng.integers(1, 32))
            rs1 = int(rng.integers(1, 32))
            rs2 = int(rng.integers(1, 32))
            a_val = _rand_u32(rng)
            b_val = _rand_u32(rng)
            pc = int(rng.integers(0x100, 0x2000)) << 2

            if cat == "ADD":
                i0 = enc_r(0x00, rs2, rs1, 0, rd)
            elif cat == "SUB":
                i0 = enc_r(0x20, rs2, rs1, 0, rd)
            elif cat == "ADDI":
                i0 = enc_i(int(rng.integers(-2048, 2048)), rs1, 0, rd)
            elif cat == "XOR_XORI":
                i0 = enc_r(0x00, rs2, rs1, 4, rd) if i % 2 == 0 else enc_i(int(rng.integers(-2048, 2048)), rs1, 4, rd)
            elif cat == "OR_ORI":
                i0 = enc_r(0x00, rs2, rs1, 6, rd) if i % 2 == 0 else enc_i(int(rng.integers(-2048, 2048)), rs1, 6, rd)
            elif cat == "AND_ANDI":
                i0 = enc_r(0x00, rs2, rs1, 7, rd) if i % 2 == 0 else enc_i(int(rng.integers(-2048, 2048)), rs1, 7, rd)
            elif cat == "SLL_SLLI":
                i0 = enc_r(0x00, rs2, rs1, 1, rd) if i % 2 == 0 else enc_i(int(rng.integers(0, 32)), rs1, 1, rd)
            elif cat == "SRL_SRLI":
                i0 = enc_r(0x00, rs2, rs1, 5, rd) if i % 2 == 0 else enc_i(int(rng.integers(0, 32)), rs1, 5, rd)
            elif cat == "SRA_SRAI":
                i0 = enc_r(0x20, rs2, rs1, 5, rd) if i % 2 == 0 else enc_i((0x400 | int(rng.integers(0, 32))), rs1, 5, rd)
            elif cat == "SLT_SLTU":
                sub = i % 4
                if sub == 0:
                    i0 = enc_r(0x00, rs2, rs1, 2, rd)
                elif sub == 1:
                    i0 = enc_r(0x00, rs2, rs1, 3, rd)
                elif sub == 2:
                    i0 = enc_i(int(rng.integers(-2048, 2048)), rs1, 2, rd)
                else:
                    i0 = enc_i(int(rng.integers(-2048, 2048)), rs1, 3, rd)
            elif cat == "LUI_AUIPC":
                imm20 = int(rng.integers(0, 1 << 20)) << 12
                i0 = enc_u(imm20, rd, 0x37 if i % 2 == 0 else 0x17)
            elif cat == "BEQ_BNE":
                f3 = 0 if i % 2 == 0 else 1
                taken = (i // 2) % 2 == 0
                if (f3 == 0 and taken) or (f3 == 1 and not taken):
                    b_val = a_val
                elif b_val == a_val:
                    b_val = (a_val ^ 1) & MASK32
                imm_b = int(rng.integers(-128, 128)) * 4
                if imm_b == 0:
                    imm_b = 16
                i0 = enc_b(imm_b, rs2, rs1, f3)
            elif cat == "BLT_BGE_U":
                f3 = [4, 5, 6, 7][i % 4]
                imm_b = int(rng.integers(-128, 128)) * 4
                if imm_b == 0:
                    imm_b = 16
                i0 = enc_b(imm_b, rs2, rs1, f3)
            elif cat == "JAL_JALR":
                if i % 2 == 0:
                    imm_j = int(rng.integers(-256, 256)) * 4
                    i0 = enc_j(imm_j if imm_j != 0 else 16, rd)
                else:
                    i0 = enc_i(int(rng.integers(-128, 128)) * 2, rs1, 0, rd, op=0x67)
            elif cat == "LOAD":
                f3 = [2, 1, 0][i % 3]  # lw, lh, lb
                i0 = enc_i(int(rng.integers(-64, 64)) * 4, rs1, f3, rd, op=0x03)
                a_val = int(rng.integers(0x100, 0x3000)) * 4
            else:  # STORE
                f3 = [2, 1, 0][i % 3]  # sw, sh, sb
                i0 = enc_s(int(rng.integers(-64, 64)) * 4, rs2, rs1, f3)
                a_val = int(rng.integers(0x100, 0x3000)) * 4

            # Independent non-interfering L1..L3
            others = [r for r in range(1, 32) if r != rd]
            rg = rng.choice(others, size=9, replace=False)
            pcs.append(pc)
            insts.append([
                i0,
                _rand_alu_op(rng, int(rg[0]), int(rg[1]), int(rg[2])),
                _rand_alu_op(rng, int(rg[3]), int(rg[4]), int(rg[5])),
                _rand_alu_op(rng, int(rg[6]), int(rg[7]), int(rg[8])),
            ])
            r1s.append([a_val, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
            r2s.append([b_val, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
            labels.append(c_idx)
    return (
        np.array(pcs, dtype=np.uint32),
        np.array(insts, dtype=np.uint32),
        np.array(r1s, dtype=np.uint32),
        np.array(r2s, dtype=np.uint32),
        np.array(labels, dtype=np.int64),
        categories,
    )


def run_exp10(model: LainVW4Core, device: torch.device, out_dir: Path) -> dict[str, Any]:
    print("\n=== EXP 10: FFN Gate Instruction Selectivity ===", flush=True)
    seed = 20261010
    rng = np.random.default_rng(seed)
    n_per_cls = 256  # 128 selection + 128 held-out ablation test!
    pcs, insts, r1s, r2s, labels, categories = _build_16_class_corpus(rng, n_per_cls)
    n_cls = len(categories)
    n_total = len(labels)
    d_ff = model.config.d_ff

    # Stratified split: first 128 per class = selection, last 128 per class = held-out eval
    sel_idx = np.concatenate([np.arange(c * n_per_cls, c * n_per_cls + 128) for c in range(n_cls)])
    ev_idx = np.concatenate([np.arange(c * n_per_cls + 128, (c + 1) * n_per_cls) for c in range(n_cls)])

    bt_all = build_torch_batch(pcs, insts, r1s, r2s, device)
    bt_ev = {k: v[torch.from_numpy(ev_idx).to(device)] for k, v in bt_all.items()}
    labels_sel = labels[sel_idx]
    labels_ev = labels[ev_idx]

    # Collect SwiGLU gate activations for ALL 12 loops x 2 sublayers on lane 0 (B0_mean and C0)
    # Streaming by chunks -> materialize [N, 688] on CPU per (t, s) to stay well under 8 GB VRAM
    @torch.no_grad()
    def _eval_ffn_accuracy(bt: dict[str, torch.Tensor], ablate_map: dict[int, list[int]] | None = None) -> np.ndarray:
        n = bt["pc_base"].shape[0]
        ok = np.empty(n, dtype=np.bool_)
        for s_i in range(0, n, 256):
            e_i = min(n, s_i + 256)
            sub_bt = {k: v[s_i:e_i] for k, v in bt.items()}
            w, _, pre_ca_kv, w0_reinj = prepare_inputs(model, sub_bt["pc_base"], sub_bt["insts"], sub_bt["rs1_vals"], sub_bt["rs2_vals"])
            for t in range(model.config.num_loops):
                if t > 0:
                    w = w + w0_reinj
                w = w + get_loop_emb(model, t, "clamp_last").view(1, 1, -1)
                for si, sub in enumerate(model.sublayers):
                    if sub.cross_attn is not None and sub.norm_ca is not None:
                        ca_out, _ = attn_forward_detailed(sub.cross_attn, sub.norm_ca(w), precomputed_kv=pre_ca_kv)
                        w = w + ca_out
                    h_sa = sub.norm_sa(w)
                    sa_out, _ = attn_forward_detailed(sub.self_attn, h_sa, h_sa, h_sa)
                    w = w + sa_out
                    ab = ablate_map.get(si) if ablate_map else None
                    ffn_out, _ = ffn_forward_detailed(sub.ffn, sub.norm_ffn(w), ablate_neurons=ab)
                    w = w + ffn_out
            pred = readout_dict(model, w)
            m = eval_metrics_vs_targets(pred, sub_bt, model._bit_shifts)
            # Lane 0 exact match (alu_out when valid, mem_wdata when valid, next_pc, commit, rd_we, mem_op)
            l0_ok = (
                m["alu_lane_ok"][:, 0]
                & ((~sub_bt["mem_wdata_valid"][:, 0]) | (pred["mem_wdata"][:, 0] == sub_bt["mem_wdata"][:, 0]))
                & m["pc_ok"]
                & (pred["commit"][:, 0] == sub_bt["commit"][:, 0])
                & (pred["rd_we"][:, 0] == sub_bt["rd_we"][:, 0])
                & (pred["mem_op"][:, 0] == sub_bt["mem_op"][:, 0])
            )
            ok[s_i:e_i] = l0_ok.cpu().numpy()
        return ok

    # Verify baseline per-class accuracy on full corpus
    base_ok_all = _eval_ffn_accuracy(bt_all)
    base_ok_ev = base_ok_all[ev_idx]
    baseline_per_class = {
        cat: wilson_ci(int(base_ok_all[labels == c].sum()), n_per_cls)
        for c, cat in enumerate(categories)
    }

    # Gather gate activations into float32 CPU buffer [2, 12, N, 688] for both B0_mean (~270MB) and C0 (~270MB)
    gates_b0 = np.empty((2, 12, n_total, d_ff), dtype=np.float32)
    gates_c0 = np.empty((2, 12, n_total, d_ff), dtype=np.float32)
    with torch.no_grad():
        for s_i in range(0, n_total, 256):
            e_i = min(n_total, s_i + 256)
            w, _, pre_ca_kv, w0_reinj = prepare_inputs(
                model, bt_all["pc_base"][s_i:e_i], bt_all["insts"][s_i:e_i], bt_all["rs1_vals"][s_i:e_i], bt_all["rs2_vals"][s_i:e_i]
            )
            for t in range(model.config.num_loops):
                if t > 0:
                    w = w + w0_reinj
                w = w + get_loop_emb(model, t, "clamp_last").view(1, 1, -1)
                for si, sub in enumerate(model.sublayers):
                    if sub.cross_attn is not None and sub.norm_ca is not None:
                        ca_out, _ = attn_forward_detailed(sub.cross_attn, sub.norm_ca(w), precomputed_kv=pre_ca_kv)
                        w = w + ca_out
                    h_sa = sub.norm_sa(w)
                    sa_out, _ = attn_forward_detailed(sub.self_attn, h_sa, h_sa, h_sa)
                    w = w + sa_out
                    ffn_out, g = ffn_forward_detailed(sub.ffn, sub.norm_ffn(w), capture_gate=True)
                    assert g is not None
                    gates_b0[si, t, s_i:e_i] = g[:, :32, :].mean(dim=1).cpu().numpy()
                    gates_c0[si, t, s_i:e_i] = g[:, 128, :].cpu().numpy()
                    w = w + ffn_out

    # Per-(sublayer, loop) selectivity stats on selection split (unsigned AUROC = max(auc, 1-auc), ANOVA F/eta^2, sparsity)
    def _analyze_token_site(gates_arr: np.ndarray, site_name: str, loops_for_full_auroc: list[int]) -> dict[str, Any]:
        per_ts = []
        top_neurons_per_class: dict[str, list[dict[str, Any]]] = {c: [] for c in categories}
        for si in range(2):
            for t in loops_for_full_auroc:
                X = gates_arr[si, t, sel_idx, :].astype(np.float32)  # [2048, 688]
                sp_abs = float((np.abs(X) > 0.01).mean())
                sp_pos = float((X > 0.01).mean())
                sp_neg = float((X < -0.01).mean())
                f_stat, eta2 = anova_f_eta2_vectorized(X, labels_sel, n_cls)
                auroc_mat = np.empty((n_cls, d_ff), dtype=np.float64)
                for c in range(n_cls):
                    auroc_mat[c] = binary_auroc_vectorized(X, labels_sel == c)
                unsigned_mat = np.maximum(auroc_mat, 1.0 - auroc_mat)
                best_c = unsigned_mat.argmax(axis=0)
                best_u = unsigned_mat.max(axis=0)
                best_signed = auroc_mat[best_c, np.arange(d_ff)]

                # Class-wise mean activation and top-class specificity
                cls_means = np.stack([X[labels_sel == c].mean(axis=0) for c in range(n_cls)], axis=0)  # [16, 688]
                cls_counts_95 = {categories[c]: int((unsigned_mat[c] > 0.95).sum()) for c in range(n_cls)}
                per_ts.append({
                    "sublayer": si,
                    "loop": t,
                    "active_frac_abs_gt_001": round(sp_abs, 5),
                    "active_frac_pos_gt_001": round(sp_pos, 5),
                    "active_frac_neg_lt_m001": round(sp_neg, 5),
                    "mean_eta2": round(float(eta2.mean()), 5),
                    "p95_eta2": round(float(np.percentile(eta2, 95)), 5),
                    "mean_max_unsigned_auroc": round(float(best_u.mean()), 5),
                    "p95_max_unsigned_auroc": round(float(np.percentile(best_u, 95)), 5),
                    "n_neurons_auroc_gt_90": int((best_u > 0.90).sum()),
                    "n_neurons_auroc_gt_95": int((best_u > 0.95).sum()),
                    "n_neurons_auroc_gt_99": int((best_u > 0.99).sum()),
                    "n_neurons_auroc_gt_95_by_class": cls_counts_95,
                })
                # Track candidate top neurons per class
                for c, cname in enumerate(categories):
                    top_ids = np.argsort(-unsigned_mat[c])[:3]
                    for nid in top_ids:
                        nid_i = int(nid)
                        mu_top = float(cls_means[c, nid_i])
                        other_m = np.delete(cls_means[:, nid_i], c)
                        mu_rest = float(other_m.mean())
                        spec = (mu_top - mu_rest) / (abs(mu_top) + abs(mu_rest) + 1e-6)
                        top_neurons_per_class[cname].append({
                            "sublayer": si,
                            "loop": t,
                            "neuron": nid_i,
                            "unsigned_auroc": round(float(unsigned_mat[c, nid_i]), 5),
                            "signed_auroc": round(float(auroc_mat[c, nid_i]), 5),
                            "polarity": "+" if auroc_mat[c, nid_i] >= 0.5 else "-",
                            "eta2": round(float(eta2[nid_i]), 5),
                            "f_stat": round(float(f_stat[nid_i]), 2),
                            "mean_top_class": round(mu_top, 4),
                            "mean_other_classes": round(mu_rest, 4),
                            "specificity_index": round(float(spec), 4),
                        })
        # Deduplicate & keep top 12 per class across all (s, t)
        for cname in categories:
            top_neurons_per_class[cname].sort(key=lambda r: -r["unsigned_auroc"])
            seen = set()
            kept = []
            for r in top_neurons_per_class[cname]:
                key = (r["sublayer"], r["neuron"])
                if key in seen:
                    continue
                seen.add(key)
                kept.append(r)
                if len(kept) >= 12:
                    break
            top_neurons_per_class[cname] = kept
        return {"site": site_name, "per_sublayer_loop": per_ts, "top_neurons_by_class": top_neurons_per_class}

    b0_stats = _analyze_token_site(gates_b0, "B0_mean", list(range(12)))
    c0_stats = _analyze_token_site(gates_c0, "C0_ctrl", [0, 1, 2, 4, 6, 8, 10, 11])

    # Causal FFN neuron-cluster ablation on HELD-OUT split (128/class)!
    # Rank each (sublayer, neuron) across ALL 12 loops combined by family-vs-rest unsigned AUROC on SELECTION split.
    families = {
        "SHIFTS": ["SLL_SLLI", "SRL_SRLI", "SRA_SRAI"],
        "BRANCHES": ["BEQ_BNE", "BLT_BGE_U"],
        "LOAD_STORE": ["LOAD", "STORE"],
        "ADD_SUB": ["ADD", "SUB"],
        "SLT_SLTU": ["SLT_SLTU"],
    }
    family_ablations = []
    # Precompute loop-averaged |gate| difference / AUROC score per (sublayer, neuron) using B0_mean (or C0 for BRANCHES/LOAD_STORE!)
    for fam_name, fam_cats in families.items():
        fam_ids = [categories.index(c) for c in fam_cats]
        fam_mask_sel = np.isin(labels_sel, fam_ids)
        fam_mask_ev = np.isin(labels_ev, fam_ids)
        site_arr = gates_c0 if fam_name in ("BRANCHES", "LOAD_STORE") else gates_b0
        # Average per-loop unsigned AUROC across t=0..11 on selection split for each (sublayer, neuron)
        scores = np.zeros((2, d_ff), dtype=np.float64)
        for si in range(2):
            for t in range(12):
                X = site_arr[si, t, sel_idx, :].astype(np.float32)
                auc = binary_auroc_vectorized(X, fam_mask_sel)
                scores[si] += np.maximum(auc, 1.0 - auc) / 12.0
        # Also pick neurons with highest max-over-loops selectivity? Mean-over-loops fits all-loop zero-ablation!
        flat = [(float(scores[si, n]), si, n) for si in range(2) for n in range(d_ff)]
        flat.sort(key=lambda x: -x[0])

        base_tgt = float(base_ok_ev[fam_mask_ev].mean())
        base_oth = float(base_ok_ev[~fam_mask_ev].mean())
        k_results = []
        for K in (8, 16, 32, 64):
            chosen = flat[:K]
            ab_map: dict[int, list[int]] = {0: [], 1: []}
            for _, si, n in chosen:
                ab_map[si].append(n)
            ok_top = _eval_ffn_accuracy(bt_ev, ab_map)
            tgt_drop = base_tgt - float(ok_top[fam_mask_ev].mean())
            oth_drop = base_oth - float(ok_top[~fam_mask_ev].mean())

            # 5 random draws matched by (n_s0, n_s1) counts
            rand_tgt_drops, rand_oth_drops = [], []
            n0, n1 = len(ab_map[0]), len(ab_map[1])
            for _ in range(5):
                r_map = {
                    0: rng.choice(d_ff, size=n0, replace=False).tolist() if n0 > 0 else [],
                    1: rng.choice(d_ff, size=n1, replace=False).tolist() if n1 > 0 else [],
                }
                ok_r = _eval_ffn_accuracy(bt_ev, r_map)
                rand_tgt_drops.append(base_tgt - float(ok_r[fam_mask_ev].mean()))
                rand_oth_drops.append(base_oth - float(ok_r[~fam_mask_ev].mean()))

            k_results.append({
                "K": K,
                "n_s0": n0,
                "n_s1": n1,
                "mean_sel_auroc_of_cluster": round(float(np.mean([x[0] for x in chosen])), 4),
                "top_target_drop": round(tgt_drop, 5),
                "top_collateral_drop": round(oth_drop, 5),
                "top_specificity_gap": round(tgt_drop - oth_drop, 5),
                "top_target_acc_ci": wilson_ci(int(ok_top[fam_mask_ev].sum()), int(fam_mask_ev.sum())),
                "top_collateral_acc_ci": wilson_ci(int(ok_top[~fam_mask_ev].sum()), int((~fam_mask_ev).sum())),
                "rand_target_drop_mean": round(float(np.mean(rand_tgt_drops)), 5),
                "rand_target_drop_std": round(float(np.std(rand_tgt_drops, ddof=1)), 5),
                "rand_collateral_drop_mean": round(float(np.mean(rand_oth_drops)), 5),
            })
        family_ablations.append({
            "family": fam_name,
            "categories": fam_cats,
            "ranking_site": "C0_ctrl" if fam_name in ("BRANCHES", "LOAD_STORE") else "B0_mean",
            "held_out_base_target_acc": round(base_tgt, 5),
            "held_out_base_other_acc": round(base_oth, 5),
            "n_eval_target": int(fam_mask_ev.sum()),
            "n_eval_other": int((~fam_mask_ev).sum()),
            "k_sweep": k_results,
        })

    result = {
        "experiment": "Exp 10: FFN Gate Instruction Selectivity & Causal Cluster Ablation",
        "seed": seed,
        "categories": categories,
        "n_per_class": n_per_cls,
        "n_selection_per_class": 128,
        "n_eval_per_class": 128,
        "d_ff": d_ff,
        "baseline_lane0_acc_by_class": baseline_per_class,
        "B0_mean_selectivity": b0_stats,
        "C0_ctrl_selectivity": c0_stats,
        "causal_cluster_ablation": family_ablations,
    }
    _save_json(out_dir, "part2_exp10_ffn_gate.json", result)
    for fa in family_ablations:
        k32 = [x for x in fa["k_sweep"] if x["K"] == 32][0]
        print(
            f"  {fa['family']:10s} (K=32, {fa['ranking_site']}): tgt_drop={k32['top_target_drop']:.3f} vs "
            f"collat={k32['top_collateral_drop']:.3f} (rand_tgt={k32['rand_target_drop_mean']:.3f})",
            flush=True,
        )
    return result


# ===========================================================================
# Experiment 11: Recurrent Dynamics T = 1 .. 32 (Beyond Trained T = 12)
# ===========================================================================

@torch.no_grad()
def _run_t_trajectory(
    model: LainVW4Core,
    bt: dict[str, torch.Tensor],
    max_t: int,
    *,
    loop_emb_mode: str = "clamp_last",
    stop_reinj_after_12: bool = False,
    chunk: int = 200,
) -> dict[str, Any]:
    n = bt["pc_base"].shape[0]
    shifts = model._bit_shifts
    all_ok_mat = np.empty((n, max_t), dtype=np.bool_)
    alu_ok_mat = np.empty((n, max_t), dtype=np.bool_)
    min_m_mat = np.empty((n, max_t), dtype=np.float32)
    mean_m_mat = np.empty((n, max_t), dtype=np.float32)
    norm_mean = np.zeros(max_t, dtype=np.float64)
    norm_max = np.zeros(max_t, dtype=np.float64)
    delta1_mean = np.zeros(max_t, dtype=np.float64)
    delta1_rel = np.zeros(max_t, dtype=np.float64)
    delta2_mean = np.zeros(max_t, dtype=np.float64)
    cos_h12_sum = np.zeros(max_t, dtype=np.float64)
    cos_h12_min_sum = np.zeros(max_t, dtype=np.float64)

    for s_i in range(0, n, chunk):
        e_i = min(n, s_i + chunk)
        bc = e_i - s_i
        sub_bt = {k: v[s_i:e_i] for k, v in bt.items()}
        w, _, pre_ca_kv, w0_reinj = prepare_inputs(model, sub_bt["pc_base"], sub_bt["insts"], sub_bt["rs1_vals"], sub_bt["rs2_vals"])
        # Keep h_12 on GPU for cos(h_t, h_12) — pass 1 stores h_12 if max_t >= 12
        prev1 = w.clone()
        prev2 = None
        hist_small: list[torch.Tensor] = []  # store only t=1..12 on CPU if needed? Actually store h_12!
        h12: torch.Tensor | None = None
        chunk_h_cpu: list[torch.Tensor] = []
        for t in range(max_t):
            if t > 0 and (not stop_reinj_after_12 or t < 12):
                w = w + w0_reinj
            w = w + get_loop_emb(model, t, loop_emb_mode).view(1, 1, -1)
            for sub in model.sublayers:
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    ca_out, _ = attn_forward_detailed(sub.cross_attn, sub.norm_ca(w), precomputed_kv=pre_ca_kv)
                    w = w + ca_out
                h_sa = sub.norm_sa(w)
                sa_out, _ = attn_forward_detailed(sub.self_attn, h_sa, h_sa, h_sa)
                w = w + sa_out
                w = w + sub.ffn(sub.norm_ffn(w))
            pred = readout_dict(model, w)
            m = eval_metrics_vs_targets(pred, sub_bt, shifts)
            all_ok_mat[s_i:e_i, t] = m["all_ok"].cpu().numpy()
            alu_ok_mat[s_i:e_i, t] = m["alu_ok"].cpu().numpy()
            min_m_mat[s_i:e_i, t] = m["min_margin"].cpu().numpy()
            mean_m_mat[s_i:e_i, t] = m["mean_margin"].cpu().numpy()

            hn = w.float().norm(dim=-1)  # [B, 172]
            norm_mean[t] += float(hn.mean().item()) * bc
            norm_max[t] = max(norm_max[t], float(hn.max().item()))
            d1 = (w.float() - prev1.float()).norm(dim=-1)
            delta1_mean[t] += float(d1.mean().item()) * bc
            delta1_rel[t] += float((d1 / prev1.float().norm(dim=-1).clamp_min(1e-8)).mean().item()) * bc
            if prev2 is not None:
                d2 = (w.float() - prev2.float()).norm(dim=-1)
                delta2_mean[t] += float(d2.mean().item()) * bc
            if t == 11:
                h12 = w.float().clone()
            if h12 is not None:
                cs = F.cosine_similarity(w.float(), h12, dim=-1)
                cos_h12_sum[t] += float(cs.mean().item()) * bc
                cos_h12_min_sum[t] += float(cs.amin(dim=-1).mean().item()) * bc
            else:
                chunk_h_cpu.append(w.detach().cpu())
            prev2 = prev1
            prev1 = w.clone()

        # Fill cos(h_t, h_12) for t < 11
        if h12 is not None:
            h12_cpu = h12.cpu()
            for t_prev, ht_cpu in enumerate(chunk_h_cpu):
                cs = F.cosine_similarity(ht_cpu.float(), h12_cpu, dim=-1)
                cos_h12_sum[t_prev] += float(cs.mean().item()) * bc
                cos_h12_min_sum[t_prev] += float(cs.amin(dim=-1).mean().item()) * bc

    steps_out = []
    for t in range(max_t):
        steps_out.append({
            "T": t + 1,
            "all_ok": wilson_ci(int(all_ok_mat[:, t].sum()), n),
            "alu_ok": wilson_ci(int(alu_ok_mat[:, t].sum()), n),
            "mean_margin": round(float(mean_m_mat[:, t].mean()), 5),
            "min_margin_mean": round(float(min_m_mat[:, t].mean()), 5),
            "min_margin_p5": round(float(np.percentile(min_m_mat[:, t], 5)), 5),
            "min_margin_p1": round(float(np.percentile(min_m_mat[:, t], 1)), 5),
            "min_margin_worst": round(float(min_m_mat[:, t].min()), 5),
            "h_norm_mean": round(float(norm_mean[t] / n), 5),
            "h_norm_max": round(float(norm_max[t]), 5),
            "step_delta_l2": round(float(delta1_mean[t] / n), 5),
            "step_delta_rel": round(float(delta1_rel[t] / n), 5),
            "period2_delta_l2": round(float(delta2_mean[t] / n), 5) if t >= 1 else None,
            "cos_to_h12_mean": round(float(cos_h12_sum[t] / n), 6) if max_t >= 12 else None,
            "cos_to_h12_min_tok_mean": round(float(cos_h12_min_sum[t] / n), 6) if max_t >= 12 else None,
        })

    rescue_vs_12 = {}
    if max_t >= 12:
        ok12 = all_ok_mat[:, 11]
        for T_cmp in (14, 16, 20, 24, 28, 32):
            if T_cmp <= max_t:
                okc = all_ok_mat[:, T_cmp - 1]
                rescue_vs_12[f"T={T_cmp}"] = {
                    "t12_correct": int(ok12.sum()),
                    "t12_errors": int((~ok12).sum()),
                    "rescued_wrong12_to_right": int((~ok12 & okc).sum()),
                    "broken_right12_to_wrong": int((ok12 & ~okc).sum()),
                    "net_gain": int((~ok12 & okc).sum() - (ok12 & ~okc).sum()),
                }
    return {"n": n, "loop_emb_mode": loop_emb_mode, "stop_reinj_after_12": stop_reinj_after_12, "steps": steps_out, "rescue_vs_T12": rescue_vs_12}


def run_exp11(model: LainVW4Core, device: torch.device, out_dir: Path) -> dict[str, Any]:
    print("\n=== EXP 11: Recurrent Dynamics T = 1 .. 32 ===", flush=True)
    seed = 20261111
    rng = np.random.default_rng(seed)
    n_syn = 512

    def _build_dag(dag_name: str, n: int) -> dict[str, torch.Tensor]:
        pcs, insts, r1s, r2s = [], [], [], []
        for _ in range(n):
            rg = rng.choice(np.arange(1, 32), size=12, replace=False)
            r = [int(x) for x in rg]
            if dag_name == "indep_alu":
                ins = [_rand_alu_op(rng, r[3 * w], r[3 * w + 1], r[3 * w + 2]) for w in range(4)]
            elif dag_name == "raw_1hop":
                ins = [
                    _rand_alu_op(rng, r[0], r[1], r[2]),
                    _rand_alu_op(rng, r[3], r[0], r[4]),
                    _rand_alu_op(rng, r[5], r[6], r[7]),
                    _rand_alu_op(rng, r[8], r[9], r[10]),
                ]
            elif dag_name == "raw_2hop":
                ins = [
                    _rand_alu_op(rng, r[0], r[1], r[2]),
                    _rand_alu_op(rng, r[3], r[0], r[4]),
                    _rand_alu_op(rng, r[5], r[3], r[6]),
                    _rand_alu_op(rng, r[7], r[8], r[9]),
                ]
            elif dag_name == "raw_3hop":
                ins = [
                    _rand_alu_op(rng, r[0], r[1], r[2]),
                    _rand_alu_op(rng, r[3], r[0], r[4]),
                    _rand_alu_op(rng, r[5], r[3], r[6]),
                    _rand_alu_op(rng, r[7], r[5], r[8]),
                ]
            elif dag_name == "dual_raw_2hop":
                ins = [
                    _rand_alu_op(rng, r[0], r[1], r[2]),
                    _rand_alu_op(rng, r[3], r[4], r[5]),
                    _rand_alu_op(rng, r[6], r[0], r[3]),
                    _rand_alu_op(rng, r[7], r[8], r[9]),
                ]
            elif dag_name == "dual_raw_3hop":
                ins = [
                    _rand_alu_op(rng, r[0], r[1], r[2]),
                    _rand_alu_op(rng, r[3], r[4], r[5]),
                    _rand_alu_op(rng, r[6], r[0], r[3]),
                    _rand_alu_op(rng, r[7], r[6], r[0]),
                ]
            elif dag_name == "carry_add_24_31":
                L = int(rng.integers(24, 32))
                a, b, _ = _gen_exact_carry_pair(rng, L)
                pcs.append(int(rng.integers(0x100, 0x2000)) << 2)
                insts.append([
                    enc_r(0x00, r[1], r[0], 0, r[2]),
                    _rand_alu_op(rng, r[3], r[4], r[5]),
                    _rand_alu_op(rng, r[6], r[7], r[8]),
                    _rand_alu_op(rng, r[9], r[10], r[11]),
                ])
                r1s.append([a, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
                r2s.append([b, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
                continue
            else:
                raise ValueError(dag_name)
            pcs.append(int(rng.integers(0x100, 0x2000)) << 2)
            insts.append(ins)
            r1s.append([_rand_u32(rng) for _ in range(4)])
            r2s.append([_rand_u32(rng) for _ in range(4)])
        return build_torch_batch(
            np.array(pcs, dtype=np.uint32), np.array(insts, dtype=np.uint32),
            np.array(r1s, dtype=np.uint32), np.array(r2s, dtype=np.uint32), device,
        )

    suites = {
        name: _build_dag(name, n_syn)
        for name in ("indep_alu", "raw_1hop", "raw_2hop", "raw_3hop", "dual_raw_2hop", "dual_raw_3hop", "carry_add_24_31")
    }
    print("  Extracting real ELF windows (quicksort.elf + p18118_bomb.elf)...", flush=True)
    bt_qs, meta_qs = extract_elf_windows("examples/build/quicksort.elf", 400, max_windows=5000, seed=seed, device=device)
    bt_bomb, meta_bomb = extract_elf_windows("examples/oi/build/rv32i/p18118_bomb.elf", 400, max_windows=40000, seed=seed, device=device)
    suites["elf_quicksort"] = bt_qs
    suites["elf_p18118_bomb"] = bt_bomb

    # Mine hard raw_chain windows (errors or lowest margin at T=12) from 24000 generated windows
    print("  Mining hard raw_chain windows at T=12 (24k scan)...", flush=True)
    hard_margins = []
    hard_batches = []
    n_scan_err = 0
    for ch_i in range(6):
        raw_h = generate_w4_batch(4000, seed=20261199 + ch_i, balanced_scenarios=False, scenario_weights=[0, 1, 0, 0, 0, 0, 0, 0, 0])
        bt_h = numpy_w4_batch_to_torch(raw_h, device)
        with torch.no_grad():
            ms_list = []
            for s_i in range(0, 4000, 500):
                e_i = s_i + 500
                sub = {k: v[s_i:e_i] for k, v in bt_h.items()}
                o = model(sub["pc_base"], sub["insts"], sub["rs1_vals"], sub["rs2_vals"])
                mm = model.compute_per_sample_min_margin(o, sub)
                ms_list.append(mm.cpu())
            mms = torch.cat(ms_list, dim=0)
            n_scan_err += int((mms <= 0).sum().item())
            low_idx = torch.argsort(mms)[:64]
            hard_margins.append(mms[low_idx])
            hard_batches.append({k: v[low_idx.to(device)] for k, v in bt_h.items()})
    all_hm = torch.cat(hard_margins, dim=0)
    top_hard = torch.argsort(all_hm)[:128]
    cat_hard = concat_batches(hard_batches)
    suites["mined_hard_raw_chain"] = {k: v[top_hard.to(device)] for k, v in cat_hard.items()}
    print(f"  Mined scan (24k raw_chain): {n_scan_err} errors at T=12; worst margin={float(all_hm.min()):.3f}", flush=True)

    # Check loop_step_emb norms (trained 0..11 vs untrained 12..15!)
    emb_norms = [round(float(model.loop_step_emb.weight[i].detach().norm().item()), 5) for i in range(model.loop_step_emb.num_embeddings)]

    primary_clamp = {}
    secondary_zero = {}
    for sname, bt in suites.items():
        print(f"  T=1..32 [{sname}] (N={bt['pc_base'].shape[0]})...", flush=True)
        primary_clamp[sname] = _run_t_trajectory(model, bt, 32, loop_emb_mode="clamp_last")
        secondary_zero[sname] = _run_t_trajectory(model, bt, 32, loop_emb_mode="zero_after_12")

    no_reinj_control = {
        sname: _run_t_trajectory(model, suites[sname], 32, loop_emb_mode="clamp_last", stop_reinj_after_12=True)
        for sname in ("raw_3hop", "elf_quicksort", "mined_hard_raw_chain")
    }
    untrained_emb_check = {
        "loop_step_emb_norms_0_to_15": emb_norms,
        "elf_quicksort_T1_to_16_raw_untrained": _run_t_trajectory(model, bt_qs, 16, loop_emb_mode="raw_untrained"),
        "mined_hard_T1_to_16_raw_untrained": _run_t_trajectory(model, suites["mined_hard_raw_chain"], 16, loop_emb_mode="raw_untrained"),
    }

    result = {
        "experiment": "Exp 11: Recurrent Dynamics from T=1 to T=32",
        "seed": seed,
        "extrapolation_note": (
            "LainVW4Core has max_loops=16 (loop_step_emb indices 0..11 trained, 12..15 untrained random init). "
            "Primary extrapolation uses loop_step_emb[min(t, 11)] (clamp_last); secondary uses zero after t=11; "
            "no-reinjection ablation disables w0_reinj after t=11; raw_untrained tests indices 12..15 up to T=16."
        ),
        "elf_meta": {"quicksort": meta_qs, "p18118_bomb": meta_bomb},
        "mined_scan": {"n_scanned_raw_chain": 24000, "n_errors_at_T12": n_scan_err, "n_selected_hardest": 128},
        "primary_clamp_last": primary_clamp,
        "secondary_zero_after_12": secondary_zero,
        "no_reinj_after_12_control": no_reinj_control,
        "untrained_emb_diagnostic": untrained_emb_check,
    }
    _save_json(out_dir, "part2_exp11_recurrent_t32.json", result)
    for sname in ("raw_3hop", "dual_raw_3hop", "carry_add_24_31", "elf_quicksort", "elf_p18118_bomb", "mined_hard_raw_chain"):
        st = primary_clamp[sname]["steps"]
        print(
            f"  [{sname:20s}] T12={st[11]['all_ok']['p']:.4f} T16={st[15]['all_ok']['p']:.4f} "
            f"T24={st[23]['all_ok']['p']:.4f} T32={st[31]['all_ok']['p']:.4f} | "
            f"||dh|| T12={st[11]['step_delta_l2']:.2f}->T32={st[31]['step_delta_l2']:.2f} "
            f"cos(h32,h12)={st[31]['cos_to_h12_mean']:.4f}",
            flush=True,
        )
    return result


# ===========================================================================
# Experiment 12: Activation Patching with Rigorous Controls
# ===========================================================================

@torch.no_grad()
def _run_with_state_patch_per_sample(
    model: LainVW4Core,
    bt: dict[str, torch.Tensor],
    *,
    patch_layer: torch.Tensor | int | None = None,  # 1..24 scalar or [B]
    patch_tokens: list[int] | np.ndarray | None = None,  # fixed list or [B, K]
    donor_states: list[torch.Tensor] | None = None,  # list len 25 of [B, 172, D]
    capture_all: bool = False,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor] | None]:
    w, _, pre_ca_kv, w0_reinj = prepare_inputs(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
    states = [w.detach().cpu()] if capture_all else None
    li = 0
    bsz = w.shape[0]
    b_arange = torch.arange(bsz, device=w.device)

    for step in range(model.config.num_loops):
        if step > 0:
            w = w + w0_reinj
        w = w + get_loop_emb(model, step, "clamp_last").view(1, 1, -1)
        for sub in model.sublayers:
            if sub.cross_attn is not None and sub.norm_ca is not None:
                ca_out, _ = attn_forward_detailed(sub.cross_attn, sub.norm_ca(w), precomputed_kv=pre_ca_kv)
                w = w + ca_out
            h_sa = sub.norm_sa(w)
            sa_out, _ = attn_forward_detailed(sub.self_attn, h_sa, h_sa, h_sa)
            w = w + sa_out
            w = w + sub.ffn(sub.norm_ffn(w))
            li += 1
            if donor_states is not None and patch_layer is not None and patch_tokens is not None:
                if isinstance(patch_layer, int):
                    if li == patch_layer:
                        w = w.clone()
                        d_li = donor_states[li].to(w.device, non_blocking=True)
                        if isinstance(patch_tokens, list):
                            w[:, patch_tokens, :] = d_li[:, patch_tokens, :]
                        else:
                            pt_t = torch.from_numpy(patch_tokens).to(w.device)
                            w[b_arange.unsqueeze(1), pt_t, :] = d_li[b_arange.unsqueeze(1), pt_t, :]
                else:
                    mask = (patch_layer == li)
                    if mask.any():
                        w = w.clone()
                        d_li = donor_states[li].to(w.device, non_blocking=True)
                        idx = torch.nonzero(mask, as_tuple=True)[0]
                        if isinstance(patch_tokens, list):
                            w[idx.unsqueeze(1), patch_tokens, :] = d_li[idx.unsqueeze(1), patch_tokens, :]
                        else:
                            pt_t = torch.from_numpy(patch_tokens).to(w.device)
                            w[idx.unsqueeze(1), pt_t[idx], :] = d_li[idx.unsqueeze(1), pt_t[idx], :]
            if states is not None:
                states.append(w.detach().cpu())
    return readout_dict(model, w), states


def run_exp12(model: LainVW4Core, device: torch.device, out_dir: Path) -> dict[str, Any]:
    print("\n=== EXP 12: Activation Patching with Rigorous Controls ===", flush=True)
    seed = 20261212
    rng = np.random.default_rng(seed)
    n = 320
    layers_sweep = [2, 4, 6, 8, 10, 12, 16, 20]

    # Build unrelated random-sample donor C (from generate_w4_batch, balanced scenarios)
    raw_c = generate_w4_batch(n, seed=seed + 999, balanced_scenarios=True)
    bt_c = numpy_w4_batch_to_torch(raw_c, device)
    _, states_c = _run_with_state_patch_per_sample(model, bt_c, capture_all=True)
    assert states_c is not None

    def _eval_4cond(
        pred: dict[str, torch.Tensor],
        tgt_a: torch.Tensor,
        tgt_b: torch.Tensor,
        eval_lanes: list[int],
        other_lanes: list[int],
        full_tgt_a: torch.Tensor,
        *,
        bit_only: int | None = None,
    ) -> dict[str, Any]:
        sh = model._bit_shifts
        if bit_only is not None:
            pa = ((pred["alu_out"][:, eval_lanes[0]] >> bit_only) & 1)
            ta = ((tgt_a[:, eval_lanes[0]] >> bit_only) & 1)
            tb = ((tgt_b[:, eval_lanes[0]] >> bit_only) & 1)
            is_b = (pa == tb).cpu().numpy()
            is_a = (pa == ta).cpu().numpy()
            # Ensure A and B actually differ at bit_only
            ne = ~(is_a | is_b)
            bit_flip = is_b.astype(np.float64)
        else:
            p_sel = pred["alu_out"][:, eval_lanes]
            a_sel = tgt_a[:, eval_lanes]
            b_sel = tgt_b[:, eval_lanes]
            is_b = (p_sel == b_sel).all(dim=-1).cpu().numpy()
            is_a = (p_sel == a_sel).all(dim=-1).cpu().numpy()
            ne = ~(is_a | is_b)
            bp = ((p_sel.unsqueeze(-1) >> sh) & 1)
            ba = ((a_sel.unsqueeze(-1) >> sh) & 1)
            bb = ((b_sel.unsqueeze(-1) >> sh) & 1)
            dm = ba != bb
            bit_flip = (((bp == bb) & dm).float().sum(dim=(1, 2)) / dm.float().sum(dim=(1, 2)).clamp_min(1.0)).cpu().numpy()

        collat = (
            (pred["alu_out"][:, other_lanes] != full_tgt_a[:, other_lanes]).any(dim=-1).cpu().numpy()
            if other_lanes
            else np.zeros(n, dtype=np.bool_)
        )
        return {
            "target_flip_rate": wilson_ci(int(is_b.sum()), n),
            "base_preservation_rate": wilson_ci(int(is_a.sum()), n),
            "corrupt_neither_rate": wilson_ci(int(ne.sum()), n),
            "bit_flip_rate_toward_B": bootstrap_mean_ci(bit_flip, n_boot=1000, seed=seed + 5),
            "collateral_other_lanes_corrupt": wilson_ci(int(collat.sum()), n),
        }

    def _random_pos_patch(
        bt_a: dict[str, torch.Tensor],
        states_b: list[torch.Tensor],
        l_target: int,
        target_tok_len: int,
        forbidden_lanes: set[int],
    ) -> dict[str, torch.Tensor]:
        # Random layer != l_target AND random lane not in forbidden_lanes (same token count!)
        alt_layers = [l for l in range(1, 25) if l != l_target]
        alt_lanes = [w for w in range(4) if w not in forbidden_lanes]
        rand_l = torch.from_numpy(rng.choice(alt_layers, size=n, replace=True)).to(device)
        pt = np.empty((n, target_tok_len), dtype=np.int64)
        for i in range(n):
            ln = int(rng.choice(alt_lanes))
            if target_tok_len == 32:
                pt[i] = np.arange(ln * 32, (ln + 1) * 32)
            elif target_tok_len == 1:
                # Match B-token type for single-bit patch (carry24 B_{0,0})
                pt[i] = [ln * 32 + int(rng.integers(0, 32))]
            else:
                pt[i] = ln * 32 + rng.choice(32, size=target_tok_len, replace=False)
        pred_rp, _ = _run_with_state_patch_per_sample(
            model, bt_a, patch_layer=rand_l, patch_tokens=pt, donor_states=states_b
        )
        return pred_rp

    def _sweep_task(
        name: str,
        bt_a: dict[str, torch.Tensor],
        bt_b: dict[str, torch.Tensor],
        states_b: list[torch.Tensor],
        same_val_donors: dict[str, list[torch.Tensor]],
        patch_tokens: list[int],
        forbidden_lanes: set[int],
        eval_lanes: list[int],
        other_lanes: list[int],
        *,
        bit_only: int | None = None,
    ) -> dict[str, Any]:
        pa_clean, _ = _run_with_state_patch_per_sample(model, bt_a)
        pb_clean, _ = _run_with_state_patch_per_sample(model, bt_b)
        clean_a_ok = float((pa_clean["alu_out"] == bt_a["alu_out"]).all(dim=-1).float().mean().item())
        clean_b_ok = float((pb_clean["alu_out"] == bt_b["alu_out"]).all(dim=-1).float().mean().item())
        rows = []
        for l_p in layers_sweep:
            conds = {}
            # 1. Target intervention
            p_tgt, _ = _run_with_state_patch_per_sample(model, bt_a, patch_layer=l_p, patch_tokens=patch_tokens, donor_states=states_b)
            conds["target"] = _eval_4cond(p_tgt, bt_a["alu_out"], bt_b["alu_out"], eval_lanes, other_lanes, bt_a["alu_out"], bit_only=bit_only)
            # 2. Random-position control (different layer AND different lane!)
            p_rp = _random_pos_patch(bt_a, states_b, l_p, len(patch_tokens), forbidden_lanes)
            conds["random_position"] = _eval_4cond(p_rp, bt_a["alu_out"], bt_b["alu_out"], eval_lanes, other_lanes, bt_a["alu_out"], bit_only=bit_only)
            # 3. Random-sample control (exact target pos, unrelated window C)
            p_rs, _ = _run_with_state_patch_per_sample(model, bt_a, patch_layer=l_p, patch_tokens=patch_tokens, donor_states=states_c)
            conds["random_sample"] = _eval_4cond(p_rs, bt_a["alu_out"], bt_b["alu_out"], eval_lanes, other_lanes, bt_a["alu_out"], bit_only=bit_only)
            # 4. Same-value replacement control(s)
            for sv_name, st_sv in same_val_donors.items():
                p_sv, _ = _run_with_state_patch_per_sample(model, bt_a, patch_layer=l_p, patch_tokens=patch_tokens, donor_states=st_sv)
                conds[sv_name] = _eval_4cond(p_sv, bt_a["alu_out"], bt_b["alu_out"], eval_lanes, other_lanes, bt_a["alu_out"], bit_only=bit_only)
            rows.append({"patch_layer": l_p, "conditions": conds})
        return {
            "task": name,
            "n": n,
            "patch_tokens": patch_tokens,
            "eval_lanes": eval_lanes,
            "bit_only": bit_only,
            "clean_A_all_exact": round(clean_a_ok, 5),
            "clean_B_all_exact": round(clean_b_ok, 5),
            "sweep": rows,
        }

    # --- Task 1 & 2: RAW 1-hop (L0->L1) with same-value (same op+rd) AND same-value (diff op+rd)! ---
    pc1, i1a, r1a, r2a, r1b, r2b = [], [], [], [], [], []
    pc1p, i1p_sameop, r1p_sameop, r2p_sameop = [], [], [], []
    pc1d, i1p_diffop, r1p_diffop, r2p_diffop = [], [], [], []
    for _ in range(n):
        x5a, x6a = _rand_u32(rng), _rand_u32(rng)
        v0a = (x5a + x6a) & MASK32
        x5b, x6b = _rand_u32(rng), _rand_u32(rng)
        while ((x5b + x6b) & MASK32 ^ v0a).bit_count() < 10:
            x5b, x6b = _rand_u32(rng), _rand_u32(rng)
        x7, x8, x9, x10, x11, old1 = (_rand_u32(rng) for _ in range(6))
        ins = [
            enc_r(0x00, 6, 5, 0, 1),    # add x1, x5, x6
            enc_r(0x00, 7, 1, 4, 2),    # xor x2, x1, x7
            enc_r(0x00, 9, 8, 0, 3),    # add x3, x8, x9
            enc_r(0x20, 11, 10, 0, 4),  # sub x4, x10, x11
        ]
        pc1.append(int(rng.integers(0x100, 0x2000)) << 2)
        i1a.append(ins)
        r1a.append([x5a, old1, x8, x10])
        r2a.append([x6a, x7, x9, x11])
        r1b.append([x5b, old1, x8, x10])
        r2b.append([x6b, x7, x9, x11])

        # Same-value A' (same L0 op/rd so value+dest match, DIFFERENT x5', x6', L1..L3, pc_base!)
        x5p = _rand_u32(rng)
        x6p = (v0a - x5p) & MASK32
        pc1p.append(int(rng.integers(0x100, 0x2000)) << 2)
        i1p_sameop.append([
            enc_r(0x00, 6, 5, 0, 1),
            enc_r(0x00, 15, 14, 6, 13),  # unrelated L1
            enc_r(0x00, 18, 17, 4, 16),  # unrelated L2
            enc_r(0x20, 21, 20, 0, 19),  # unrelated L3
        ])
        r1p_sameop.append([x5p, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
        r2p_sameop.append([x6p, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])

        # Same-value A'' (DIFFERENT L0 opcode=xor AND different rd=x12, exact same output v0a!)
        x5d = _rand_u32(rng)
        x6d = v0a ^ x5d
        pc1d.append(int(rng.integers(0x100, 0x2000)) << 2)
        i1p_diffop.append([
            enc_r(0x00, 6, 5, 4, 12),    # xor x12, x5, x6 == v0a
            enc_r(0x00, 15, 14, 0, 13),
            enc_r(0x00, 18, 17, 6, 16),
            enc_r(0x20, 21, 20, 0, 19),
        ])
        r1p_diffop.append([x5d, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
        r2p_diffop.append([x6d, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])

    bt1a = build_torch_batch(np.array(pc1, np.uint32), np.array(i1a, np.uint32), np.array(r1a, np.uint32), np.array(r2a, np.uint32), device)
    bt1b = build_torch_batch(np.array(pc1, np.uint32), np.array(i1a, np.uint32), np.array(r1b, np.uint32), np.array(r2b, np.uint32), device)
    bt1_sv = build_torch_batch(np.array(pc1p, np.uint32), np.array(i1p_sameop, np.uint32), np.array(r1p_sameop, np.uint32), np.array(r2p_sameop, np.uint32), device)
    bt1_svd = build_torch_batch(np.array(pc1d, np.uint32), np.array(i1p_diffop, np.uint32), np.array(r1p_diffop, np.uint32), np.array(r2p_diffop, np.uint32), device)
    _, st1b = _run_with_state_patch_per_sample(model, bt1b, capture_all=True)
    _, st1_sv = _run_with_state_patch_per_sample(model, bt1_sv, capture_all=True)
    _, st1_svd = _run_with_state_patch_per_sample(model, bt1_svd, capture_all=True)
    assert st1b is not None and st1_sv is not None and st1_svd is not None

    # Same-value control for B1 destination token: produce exact same L1 value v1a = v0a ^ x7 via different L0/L1/pc!
    pc_dsv, i_dsv, r1_dsv, r2_dsv = [], [], [], []
    for i in range(n):
        v1a = int(bt1a["alu_out"][i, 1].item())
        x5d = _rand_u32(rng)
        x6d = v1a ^ x5d
        pc_dsv.append(int(rng.integers(0x100, 0x2000)) << 2)
        i_dsv.append([
            enc_r(0x00, 15, 14, 0, 13),
            enc_r(0x00, 6, 5, 4, 12),    # L1: xor x12, x5, x6 == v1a (different op/regs/operands/pc!)
            enc_r(0x00, 18, 17, 6, 16),
            enc_r(0x20, 21, 20, 0, 19),
        ])
        r1_dsv.append([_rand_u32(rng), x5d, _rand_u32(rng), _rand_u32(rng)])
        r2_dsv.append([_rand_u32(rng), x6d, _rand_u32(rng), _rand_u32(rng)])
    bt1_dst_sv = build_torch_batch(np.array(pc_dsv, np.uint32), np.array(i_dsv, np.uint32), np.array(r1_dsv, np.uint32), np.array(r2_dsv, np.uint32), device)
    _, st1_dst_sv = _run_with_state_patch_per_sample(model, bt1_dst_sv, capture_all=True)
    assert st1_dst_sv is not None

    task_raw1_src = _sweep_task(
        "raw_1hop_patch_src_B0", bt1a, bt1b, st1b,
        {"same_value_same_rd_op": st1_sv, "same_value_diff_rd_op": st1_svd},
        list(range(0, 32)), {0}, [1], [2, 3],
    )
    task_raw1_dst = _sweep_task(
        "raw_1hop_patch_dst_B1", bt1a, bt1b, st1b,
        {"same_value_diff_rd_op": st1_dst_sv},
        list(range(32, 64)), {1}, [1], [0, 2, 3],
    )
    del st1b, st1_dst_sv

    # --- Task 3: 3-Hop RAW cascade (L0->L1->L2->L3, patch B0) ---
    i3 = [
        enc_r(0x00, 6, 5, 0, 1),    # L0: add x1, x5, x6
        enc_r(0x00, 7, 1, 4, 2),    # L1: xor x2, x1, x7
        enc_r(0x00, 8, 2, 0, 3),    # L2: add x3, x2, x8
        enc_r(0x20, 9, 3, 0, 4),    # L3: sub x4, x3, x9
    ]
    bt3a = build_torch_batch(np.array(pc1, np.uint32), np.tile(np.array(i3, np.uint32), (n, 1)), np.array(r1a, np.uint32), np.array(r2a, np.uint32), device)
    bt3b = build_torch_batch(np.array(pc1, np.uint32), np.tile(np.array(i3, np.uint32), (n, 1)), np.array(r1b, np.uint32), np.array(r2b, np.uint32), device)
    _, st3b = _run_with_state_patch_per_sample(model, bt3b, capture_all=True)
    assert st3b is not None
    task_raw3 = _sweep_task(
        "raw_3hop_cascade_patch_src_B0", bt3a, bt3b, st3b,
        {"same_value_same_rd_op": st1_sv, "same_value_diff_rd_op": st1_svd},
        list(range(0, 32)), {0}, [1, 2, 3], [],
    )
    del st3b, st1_sv, st1_svd

    # --- Task 4 & 5: Carry-Propagation ADD (L_carry=24 at s=0; killing bit 0 flips bits 1..24!) ---
    pc_k, ik, r1ka, r2ka, r1kb, r2kb = [], [], [], [], [], []
    pc_ksv, i_ksv, r1ksv, r2ksv = [], [], [], []
    for _ in range(n):
        a_k, b_k, _ = _gen_exact_carry_pair(rng, 24, fixed_start=0)
        # B clears a[0] (kills the carry chain!)
        a_kb = a_k ^ 1
        sum_a = (a_k + b_k) & MASK32
        pc_k.append(int(rng.integers(0x100, 0x2000)) << 2)
        ik.append([
            enc_r(0x00, 2, 1, 0, 3),    # L0: add x3, x1, x2
            _rand_alu_op(rng, 6, 4, 5),
            _rand_alu_op(rng, 9, 7, 8),
            _rand_alu_op(rng, 12, 10, 11),
        ])
        r1ka.append([a_k, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
        r2ka.append([b_k, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
        r1kb.append([a_kb, r1ka[-1][1], r1ka[-1][2], r1ka[-1][3]])
        r2kb.append([b_k, r2ka[-1][1], r2ka[-1][2], r2ka[-1][3]])
        # Same-value A': different (a', b') with same bit0 (a'[0]=1, b'[0]=1) and exact same sum sum_a, different L1..L3, pc!
        a_p = (_rand_u32(rng) | 1)
        b_p = (sum_a - a_p) & MASK32  # since sum_a[0]=0 and a_p[0]=1, b_p[0]=1 automatically!
        assert (a_p & 1) == 1 and (b_p & 1) == 1 and ((a_p + b_p) & MASK32) == sum_a
        pc_ksv.append(int(rng.integers(0x100, 0x2000)) << 2)
        i_ksv.append([
            enc_r(0x00, 2, 1, 0, 3),
            _rand_alu_op(rng, 15, 13, 14),
            _rand_alu_op(rng, 18, 16, 17),
            _rand_alu_op(rng, 21, 19, 20),
        ])
        r1ksv.append([a_p, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])
        r2ksv.append([b_p, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)])

    btka = build_torch_batch(np.array(pc_k, np.uint32), np.array(ik, np.uint32), np.array(r1ka, np.uint32), np.array(r2ka, np.uint32), device)
    btkb = build_torch_batch(np.array(pc_k, np.uint32), np.array(ik, np.uint32), np.array(r1kb, np.uint32), np.array(r2kb, np.uint32), device)
    btksv = build_torch_batch(np.array(pc_ksv, np.uint32), np.array(i_ksv, np.uint32), np.array(r1ksv, np.uint32), np.array(r2ksv, np.uint32), device)
    _, stkb = _run_with_state_patch_per_sample(model, btkb, capture_all=True)
    _, stksv = _run_with_state_patch_per_sample(model, btksv, capture_all=True)
    assert stkb is not None and stksv is not None

    task_carry_bit0 = _sweep_task(
        "carry24_patch_lsb_B0_bit0_eval_bit24", btka, btkb, stkb,
        {"same_value_same_sum_bit0": stksv},
        [0], {0}, [0], [1, 2, 3], bit_only=24,
    )
    task_carry_full = _sweep_task(
        "carry24_patch_full_B0", btka, btkb, stkb,
        {"same_value_same_sum_bit0": stksv},
        list(range(0, 32)), {0}, [0], [1, 2, 3],
    )
    del stkb, stksv

    # --- Task 6: Scoreboard C_{1,1} single-token hijack (FWD -> NO-FWD) ---
    i_fwd, i_nofwd, i_sb_sv, r1_sb, r2_sb, r1_sv_sb, r2_sv_sb, pc_sv_sb = [], [], [], [], [], [], [], []
    for _ in range(n):
        x5, x6, x7, old1 = (_rand_u32(rng) for _ in range(4))
        i_fwd.append([
            enc_r(0x00, 6, 5, 0, 1),
            enc_r(0x00, 7, 1, 4, 2),   # RAW from L0!
            enc_i(1, 12, 0, 13),
            enc_i(2, 14, 0, 15),
        ])
        i_nofwd.append([
            enc_r(0x00, 6, 5, 0, 1),
            enc_r(0x00, 7, 10, 4, 2),  # NO RAW!
            enc_i(1, 12, 0, 13),
            enc_i(2, 14, 0, 15),
        ])
        r1_sb.append([x5, old1, 10, 20])
        r2_sb.append([x6, x7, 0, 0])
        # Same-value control for C_{1,1}: DIFFERENT L0 op/rd (x20), DIFFERENT L1 op/rs2, DIFFERENT L2/L3/pc, SAME fwd_rs1[1]=1!
        pc_sv_sb.append(int(rng.integers(0x100, 0x2000)) << 2)
        i_sb_sv.append([
            enc_r(0x20, 22, 21, 0, 20),  # sub x20, x21, x22
            enc_r(0x00, 24, 20, 0, 23),  # add x23, x20, x24 (still fwd_rs1[1]=1!)
            enc_r(0x00, 27, 26, 6, 25),
            enc_r(0x00, 30, 29, 4, 28),
        ])
        r1_sv_sb.append([_rand_u32(rng) for _ in range(4)])
        r2_sv_sb.append([_rand_u32(rng) for _ in range(4)])

    bts_f = build_torch_batch(np.array(pc1, np.uint32), np.array(i_fwd, np.uint32), np.array(r1_sb, np.uint32), np.array(r2_sb, np.uint32), device)
    bts_n = build_torch_batch(np.array(pc1, np.uint32), np.array(i_nofwd, np.uint32), np.array(r1_sb, np.uint32), np.array(r2_sb, np.uint32), device)
    bts_sv = build_torch_batch(np.array(pc_sv_sb, np.uint32), np.array(i_sb_sv, np.uint32), np.array(r1_sv_sb, np.uint32), np.array(r2_sv_sb, np.uint32), device)
    _, sts_n = _run_with_state_patch_per_sample(model, bts_n, capture_all=True)
    _, sts_sv = _run_with_state_patch_per_sample(model, bts_sv, capture_all=True)
    assert sts_n is not None and sts_sv is not None

    # Random-pos for C_{1,1}: patch C_{l', 1} at random lane != 1 and random layer != l_p
    sb_rows = []
    for l_p in [1, 2, 3, 4, 6, 8, 12]:
        conds = {}
        p_t, _ = _run_with_state_patch_per_sample(model, bts_f, patch_layer=l_p, patch_tokens=[131], donor_states=sts_n)
        conds["target"] = _eval_4cond(p_t, bts_f["alu_out"], bts_n["alu_out"], [1], [0, 2, 3], bts_f["alu_out"])
        conds["target"]["sb_flipped_to_0"] = wilson_ci(int((p_t["fwd_rs1"][:, 1] == 0).sum().item()), n)

        alt_l = [l for l in range(1, 25) if l != l_p]
        rand_l = torch.from_numpy(rng.choice(alt_l, size=n, replace=True)).to(device)
        rand_pt = np.array([[128 + 2 * int(rng.choice([0, 2, 3])) + 1] for _ in range(n)], dtype=np.int64)
        p_rp, _ = _run_with_state_patch_per_sample(model, bts_f, patch_layer=rand_l, patch_tokens=rand_pt, donor_states=sts_n)
        conds["random_position"] = _eval_4cond(p_rp, bts_f["alu_out"], bts_n["alu_out"], [1], [0, 2, 3], bts_f["alu_out"])
        conds["random_position"]["sb_flipped_to_0"] = wilson_ci(int((p_rp["fwd_rs1"][:, 1] == 0).sum().item()), n)

        p_rs, _ = _run_with_state_patch_per_sample(model, bts_f, patch_layer=l_p, patch_tokens=[131], donor_states=states_c)
        conds["random_sample"] = _eval_4cond(p_rs, bts_f["alu_out"], bts_n["alu_out"], [1], [0, 2, 3], bts_f["alu_out"])
        conds["random_sample"]["sb_flipped_to_0"] = wilson_ci(int((p_rs["fwd_rs1"][:, 1] == 0).sum().item()), n)

        p_sv, _ = _run_with_state_patch_per_sample(model, bts_f, patch_layer=l_p, patch_tokens=[131], donor_states=sts_sv)
        conds["same_value_same_fwd_flag"] = _eval_4cond(p_sv, bts_f["alu_out"], bts_n["alu_out"], [1], [0, 2, 3], bts_f["alu_out"])
        conds["same_value_same_fwd_flag"]["sb_flipped_to_0"] = wilson_ci(int((p_sv["fwd_rs1"][:, 1] == 0).sum().item()), n)
        sb_rows.append({"patch_layer": l_p, "conditions": conds})

    task_sb = {
        "task": "scoreboard_C1_suppress_fwd",
        "n": n,
        "patch_tokens": [131],
        "eval_lanes": [1],
        "clean_fwd_all_exact": round(float((_run_with_state_patch_per_sample(model, bts_f)[0]["alu_out"] == bts_f["alu_out"]).all(dim=-1).float().mean().item()), 5),
        "clean_nofwd_all_exact": round(float((_run_with_state_patch_per_sample(model, bts_n)[0]["alu_out"] == bts_n["alu_out"]).all(dim=-1).float().mean().item()), 5),
        "sweep": sb_rows,
    }

    result = {
        "experiment": "Exp 12: Activation Patching with Rigorous Controls",
        "seed": seed,
        "n_pairs": n,
        "tasks": [
            task_raw1_src,
            task_raw1_dst,
            task_raw3,
            task_carry_bit0,
            task_carry_full,
            task_sb,
        ],
    }
    _save_json(out_dir, "part2_exp12_patching_controls.json", result)
    for t_res in result["tasks"]:
        best = max(t_res["sweep"], key=lambda r: r["conditions"]["target"]["target_flip_rate"]["p"])
        c = best["conditions"]
        sv_key = [k for k in c if k.startswith("same_value")][0]
        print(
            f"  {t_res['task']:36s} @L{best['patch_layer']:02d}: "
            f"tgt={c['target']['target_flip_rate']['p']:.3f} | "
            f"rand_pos={c['random_position']['target_flip_rate']['p']:.3f} (pres={c['random_position']['base_preservation_rate']['p']:.3f}) | "
            f"rand_smp={c['random_sample']['target_flip_rate']['p']:.3f} (corrupt={c['random_sample']['corrupt_neither_rate']['p']:.3f}) | "
            f"{sv_key}_pres={c[sv_key]['base_preservation_rate']['p']:.3f}",
            flush=True,
        )
    return result


def _verify_oracle_and_clean_baselines(model: LainVW4Core, device: torch.device) -> None:
    """Hard startup assertions verifying eval_window_ref matches Rust oracle and model gets >=0.99."""
    from utils_part2 import eval_window_ref
    raw_ref = generate_w4_batch(256, seed=991122, balanced_scenarios=True)
    for i in range(256):
        got = eval_window_ref(int(raw_ref["pc_base"][i]), raw_ref["insts"][i], raw_ref["rs1_vals"][i], raw_ref["rs2_vals"][i])
        for k in ("alu_out", "mem_wdata", "commit", "rd_we", "mem_op", "alu_out_valid", "mem_wdata_valid", "fwd_rs1", "fwd_rs2"):
            assert list(got[k]) == [int(x) if k not in ("commit", "rd_we", "alu_out_valid", "mem_wdata_valid") else bool(x) for x in raw_ref[k][i]], (
                f"Oracle mismatch at sample {i} field {k}: got={got[k]} expected={raw_ref[k][i].tolist()}"
            )
        assert int(got["next_pc"]) == int(raw_ref["next_pc"][i]), f"next_pc mismatch at {i}"
        assert bool(got["halt"]) == bool(raw_ref["halt"][i]), f"halt mismatch at {i}"

    # Verify clean model accuracy >= 0.99 on synthetic indep_alu (N=128) and carry ADD (N=64)
    rng = np.random.default_rng(771122)
    pcs, insts, r1s, r2s = [], [], [], []
    for _ in range(128):
        rg = rng.choice(np.arange(1, 32), size=12, replace=False)
        r = [int(x) for x in rg]
        pcs.append(int(rng.integers(0x100, 0x2000)) << 2)
        insts.append([_rand_alu_op(rng, r[3 * w], r[3 * w + 1], r[3 * w + 2]) for w in range(4)])
        r1s.append([_rand_u32(rng) for _ in range(4)])
        r2s.append([_rand_u32(rng) for _ in range(4)])
    bt_ind = build_torch_batch(np.array(pcs, np.uint32), np.array(insts, np.uint32), np.array(r1s, np.uint32), np.array(r2s, np.uint32), device)
    out_ind = model(bt_ind["pc_base"], bt_ind["insts"], bt_ind["rs1_vals"], bt_ind["rs2_vals"])
    pred_ind = model.decode_predictions(out_ind)
    pred_ind["alu_logits"] = out_ind.alu_out_logits
    pred_ind["mem_wdata_logits"] = out_ind.mem_wdata_logits
    pred_ind["commit_logits"] = out_ind.commit_logits
    pred_ind["rd_we_logits"] = out_ind.rd_we_logits
    pred_ind["mem_op_logits"] = out_ind.mem_op_logits
    pred_ind["next_pc_logits"] = out_ind.next_pc_logits
    pred_ind["halt_logit"] = out_ind.halt_logit
    ind_acc = float(eval_metrics_vs_targets(pred_ind, bt_ind, model._bit_shifts)["all_ok"].float().mean().item())
    print(f"Verified Rust-oracle parity (256/256 exact) & indep_alu clean T=12 acc={ind_acc:.4f}", flush=True)
    assert ind_acc >= 0.99, f"indep_alu clean T=12 accuracy too low: {ind_acc:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 Part 2 mechanistic interpretability (Exp 7-12)")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--out-dir", default="research/mech_interp/data")
    parser.add_argument("--exps", default="7,8,9,10,11,12")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    out_dir = Path(args.out_dir)
    exps = {int(x.strip()) for x in args.exps.split(",") if x.strip()}

    model, meta = load_model(args.ckpt, device)
    print(f"Loaded {meta['ckpt_path']} on {device} (params={meta['num_params']}, soup={meta['soup']})", flush=True)
    max_diff = verify_instrumented_forward(model, device)
    print(f"Verified instrumented forward exactness: max_abs_diff={max_diff:.2e}", flush=True)

    with torch.no_grad():
        _verify_oracle_and_clean_baselines(model, device)
        for exp_id, fn in (
            (7, run_exp7),
            (8, run_exp8),
            (9, run_exp9),
            (10, run_exp10),
            (11, run_exp11),
            (12, run_exp12),
        ):
            if exp_id in exps:
                fn(model, device, out_dir)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    print(f"\nAll requested experiments ({sorted(exps)}) completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
