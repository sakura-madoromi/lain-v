"""Track 2 Part 1: Mechanistic Interpretability Experiments 1–6 on Frozen Lain-V W=4 Neural CPU.

Experiments:
  1. Exhaustive representative 4-instruction RAW dependency DAG topologies (`part1_exp1_dag.json`)
  2. Convergence loop / half-step vs RAW dependency depth correlation (`part1_exp2_depth_convergence.json`)
  3. Early completion & causal early-freeze of independent instructions (`part1_exp3_early_completion.json`)
  4. Independent ablation of all 16 shared SA + 8 shared CA heads (`part1_exp4_shared_heads.json`)
  5. Time-shared head-position ablation (192 SA + 96 CA positions) (`part1_exp5_timeshared_192.json`)
  6. Deep-dive necessity, specificity & attention patterns of S0.H2 vs comparison heads (`part1_exp6_s0h2.json`)

All experiments run in FP32 by default for exact logit-margin fidelity, use fixed RNG seeds,
verify generated topologies against the Rust RV32I oracle, and record exact sample counts N
and 95% confidence intervals (Wilson for proportions, bootstrap for continuous/paired metrics).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from common import (
    DEFAULT_CKPT,
    DEFAULT_ELFS,
    HeadIntervention,
    bit_slot,
    bootstrap_ci,
    bootstrap_correlation_and_slope,
    bootstrap_paired_diff,
    build_window_batch,
    collect_calibration_head_means,
    collect_elf_windows,
    concat_batches,
    ctrl_slot,
    enc_add,
    enc_addi,
    enc_and,
    enc_beq,
    enc_bge,
    enc_bgeu,
    enc_blt,
    enc_bltu,
    enc_bne,
    enc_lb,
    enc_lh,
    enc_lw,
    enc_or,
    enc_sb,
    enc_sh,
    enc_sll,
    enc_slli,
    enc_slt,
    enc_sra,
    enc_srai,
    enc_srl,
    enc_srli,
    enc_sub,
    enc_sw,
    enc_xor,
    eval_output_arrays,
    evaluate_batch_intervened,
    lane_bit_slots,
    lane_ctrl_slots,
    load_frozen_w4,
    make_derangement,
    pearson_r,
    prepare_clean_prefix,
    run_w4_intervened,
    slice_batch,
    spearman_rho,
    summarize_binary,
)
from lainv.model.core_w4 import LainVW4Core, N_BIT_TOKENS, N_CTRL_TOKENS, N_PC_TOKENS, WINDOW_WIDTH
from lainv.soc_w4 import numpy_w4_batch_to_torch

# ---------------------------------------------------------------------------
# JSON helpers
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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_clean_json(payload), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"  [saved] {path} ({path.stat().st_size / 1024:.1f} KiB)", flush=True)


# ---------------------------------------------------------------------------
# Canonical 4-lane RAW DAG registry & exact generator
# ---------------------------------------------------------------------------


def compute_lane_depths(edges: tuple[tuple[int, int], ...]) -> list[int]:
    """Longest-path RAW depth per lane in 0..3."""
    depths = [0, 0, 0, 0]
    for dst in range(WINDOW_WIDTH):
        preds = [src for (src, d) in edges if d == dst]
        if preds:
            depths[dst] = 1 + max(depths[p] for p in preds)
    return depths


# 28 canonical 4-instruction RAW DAG topologies covering depths 0..3,
# all 6 single-edge pairs, parallel pairs, fan-outs, dual-RAW joins,
# all 4 depth-2 chains, diamond, join->chain, chain->join, and dense 3-hop DAGs.
CANONICAL_DAGS: list[dict[str, Any]] = [
    # Depth 0
    {"name": "D0_empty", "edges": (), "note": "4 independent lanes"},
    # Depth 1 — all 6 single edges
    {"name": "D1_0to1", "edges": ((0, 1),), "note": "single edge 0->1"},
    {"name": "D1_0to2", "edges": ((0, 2),), "note": "single edge 0->2 (skip 1)"},
    {"name": "D1_0to3", "edges": ((0, 3),), "note": "single edge 0->3 (skip 2)"},
    {"name": "D1_1to2", "edges": ((1, 2),), "note": "single edge 1->2"},
    {"name": "D1_1to3", "edges": ((1, 3),), "note": "single edge 1->3 (skip 1)"},
    {"name": "D1_2to3", "edges": ((2, 3),), "note": "single edge 2->3"},
    # Depth 1 — multi-edge forks, parallel pairs, dual-RAW joins
    {"name": "D1_fork_0to12", "edges": ((0, 1), (0, 2)), "note": "2-way fan-out 0->{1,2}"},
    {"name": "D1_fork_0to123", "edges": ((0, 1), (0, 2), (0, 3)), "note": "3-way fan-out 0->{1,2,3}"},
    {"name": "D1_par_01_23", "edges": ((0, 1), (2, 3)), "note": "parallel pairs 0->1 & 2->3"},
    {"name": "D1_join_01to2", "edges": ((0, 2), (1, 2)), "note": "dual-RAW join {0,1}->2"},
    {"name": "D1_join_01to3", "edges": ((0, 3), (1, 3)), "note": "dual-RAW join {0,1}->3"},
    {"name": "D1_join_12to3", "edges": ((1, 3), (2, 3)), "note": "dual-RAW join {1,2}->3"},
    {
        "name": "D1_double_join",
        "edges": ((0, 2), (1, 2), (0, 3), (1, 3)),
        "note": "double dual-RAW {0,1}->2 & {0,1}->3",
    },
    # Depth 2 — all 4 2-hop chains + diamond + dual-RAW combos
    {"name": "D2_chain_012", "edges": ((0, 1), (1, 2)), "note": "2-hop chain 0->1->2"},
    {"name": "D2_chain_013", "edges": ((0, 1), (1, 3)), "note": "2-hop chain 0->1->3"},
    {"name": "D2_chain_023", "edges": ((0, 2), (2, 3)), "note": "2-hop chain 0->2->3"},
    {"name": "D2_chain_123", "edges": ((1, 2), (2, 3)), "note": "2-hop chain 1->2->3"},
    {
        "name": "D2_diamond_0123",
        "edges": ((0, 1), (0, 2), (1, 3), (2, 3)),
        "note": "diamond 0->{1,2}->3 (dual-RAW at L3)",
    },
    {
        "name": "D2_join_then_chain",
        "edges": ((0, 2), (1, 2), (2, 3)),
        "note": "dual-RAW into chain {0,1}->2->3",
    },
    {
        "name": "D2_fork_0123_plus_23",
        "edges": ((0, 1), (0, 2), (0, 3), (2, 3)),
        "note": "fan-out + dual-RAW at L3 from {0,2}",
    },
    {
        "name": "D2_chain_plus_join3",
        "edges": ((0, 1), (1, 2), (1, 3), (2, 3)),
        "note": "0->1->2->3? no: 0->1, 1->2, {1,2}->3 (depth 3!)",
    },
    # Depth 3 — 3-hop chain + dual-RAW dense variants
    {"name": "D3_chain_0123", "edges": ((0, 1), (1, 2), (2, 3)), "note": "3-hop chain 0->1->2->3"},
    {
        "name": "D3_chain_plus_0to2",
        "edges": ((0, 1), (0, 2), (1, 2), (2, 3)),
        "note": "3-hop + dual-RAW at L2 ({0,1}->2->3)",
    },
    {
        "name": "D3_chain_plus_0to3",
        "edges": ((0, 1), (1, 2), (0, 3), (2, 3)),
        "note": "3-hop + dual-RAW at L3 ({0,2}->3)",
    },
    {
        "name": "D3_chain_plus_1to3",
        "edges": ((0, 1), (1, 2), (1, 3), (2, 3)),
        "note": "3-hop + dual-RAW at L3 ({1,2}->3)",
    },
    {
        "name": "D3_dense_dual_raw",
        "edges": ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3)),
        "note": "3-hop + dual-RAW at BOTH L2 and L3",
    },
    {
        "name": "D3_self_dual_raw_L3",
        "edges": ((0, 1), (1, 2), (2, 3), (2, 3)),
        "note": "3-hop with L2 feeding BOTH rs1 and rs2 of L3",
    },
]
# Fix note & name for D2_chain_plus_join3 (its true longest path is depth 3!)
for _d in CANONICAL_DAGS:
    if _d["name"] == "D2_chain_plus_join3":
        _d["name"] = "D3_fork12_into_join3"
        _d["note"] = "0->1->{2,3} & 2->3 (depth 3, dual-RAW at L3)"


def generate_dag_batch(
    edges: tuple[tuple[int, int], ...],
    n: int,
    seed: int,
    *,
    op_mode: str = "mixed_alu",
    force_port: dict[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Generate N exact windows realizing `edges` with zero unintended RAW/WAW edges.

    `op_mode`: "add_only", "xor_only", or "mixed_alu" (add/xor/sub/addi).
    `force_port`: optional {dst_lane: 1 or 2} to force single incoming edge onto rs1 or rs2.
    Distinct rd registers (x1..x4) per lane and distinct non-forwarding source regs (x5..x20)
    guarantee exact 1-to-1 match with `edges`.
    """
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    insts = np.zeros((n, WINDOW_WIDTH), dtype=np.uint32)
    r1_vals = rng.integers(0, 1 << 32, size=(n, WINDOW_WIDTH), dtype=np.uint64).astype(np.uint32)
    r2_vals = rng.integers(0, 1 << 32, size=(n, WINDOW_WIDTH), dtype=np.uint64).astype(np.uint32)

    incoming: list[list[int]] = [[] for _ in range(WINDOW_WIDTH)]
    for src, dst in edges:
        assert 0 <= src < dst < WINDOW_WIDTH, f"Invalid edge {src}->{dst}"
        incoming[dst].append(src)
    for dst in range(WINDOW_WIDTH):
        assert len(incoming[dst]) <= 2, f"Lane {dst} has >2 incoming RAW edges: {incoming[dst]}"

    rd_regs = [1, 2, 3, 4]  # distinct per lane so zero WAW masking
    # Distinct non-RAW regs per (lane, port): 5..12
    fresh_r1 = [5, 7, 9, 11]
    fresh_r2 = [6, 8, 10, 12]

    def _encode_alu(choice: int, rd: int, rs1: int, rs2: int, imm: int) -> int:
        if choice == 0:
            return enc_add(rd, rs1, rs2)
        if choice == 1:
            return enc_xor(rd, rs1, rs2)
        if choice == 2:
            return enc_sub(rd, rs1, rs2)
        return enc_addi(rd, rs1, imm)

    for i in range(n):
        for w in range(WINDOW_WIDTH):
            preds = incoming[w]
            rd = rd_regs[w]
            if op_mode == "add_only":
                op_choice = 0
            elif op_mode == "xor_only":
                op_choice = 1
            elif op_mode == "mixed_alu":
                if len(preds) == 2:
                    op_choice = int(rng.integers(0, 3))  # R-type only for dual-RAW
                elif force_port and force_port.get(w) == 2:
                    op_choice = int(rng.integers(0, 3))  # R-type only if forcing rs2
                else:
                    op_choice = int(rng.integers(0, 4))  # add/xor/sub/addi
            else:
                raise ValueError(f"Unknown op_mode: {op_mode}")

            rs1 = fresh_r1[w]
            rs2 = fresh_r2[w]
            if len(preds) == 1:
                p_reg = rd_regs[preds[0]]
                if op_choice == 3:
                    rs1 = p_reg  # addi only reads rs1
                elif force_port and w in force_port:
                    if force_port[w] == 1:
                        rs1 = p_reg
                    else:
                        rs2 = p_reg
                else:
                    if rng.integers(0, 2) == 0:
                        rs1 = p_reg
                    else:
                        rs2 = p_reg
            elif len(preds) == 2:
                p0, p1 = rd_regs[preds[0]], rd_regs[preds[1]]
                if rng.integers(0, 2) == 0:
                    rs1, rs2 = p0, p1
                else:
                    rs1, rs2 = p1, p0

            imm = int(rng.integers(-2048, 2048))
            insts[i, w] = _encode_alu(op_choice, rd, rs1, rs2, imm)

    batch = build_window_batch(pc_base, insts, r1_vals, r2_vals)
    # Verify topology realized exactly on every sample!
    for w in range(WINDOW_WIDTH):
        expected_multiset = sorted(s + 1 for s in incoming[w])
        for i in range(n):
            got = []
            if batch["fwd_rs1"][i, w] > 0:
                got.append(int(batch["fwd_rs1"][i, w]))
            if batch["fwd_rs2"][i, w] > 0:
                got.append(int(batch["fwd_rs2"][i, w]))
            assert sorted(got) == expected_multiset, (
                f"Topology mismatch on lane {w}, sample {i}: got {got}, expected {expected_multiset}"
            )
    return batch


# ---------------------------------------------------------------------------
# Experiment 1: Exhaustive canonical 4-instruction RAW DAGs
# ---------------------------------------------------------------------------


def run_exp1(model: LainVW4Core, device: torch.device, out_dir: Path, n_per_dag: int = 512) -> dict[str, Any]:
    print(f"\n=== EXP 1: Canonical 4-lane RAW DAGs ({len(CANONICAL_DAGS)} DAGs × 2 suites × N={n_per_dag}) ===", flush=True)
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "experiment": "exp1_canonical_raw_dags",
        "seed_base": 20260100,
        "n_per_dag": n_per_dag,
        "n_dags": len(CANONICAL_DAGS),
        "precision": "fp32",
        "suites": {},
    }

    for suite_idx, op_mode in enumerate(("mixed_alu", "add_only")):
        dag_rows = []
        by_depth_wins: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: [], 3: []}
        by_depth_dual_raw: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: [], 3: []}
        for d_idx, spec in enumerate(CANONICAL_DAGS):
            edges = spec["edges"]
            lane_depths = compute_lane_depths(edges)
            max_depth = max(lane_depths)
            n_edges = len(edges)
            has_dual_raw = any(
                sum(1 for (_s, d) in edges if d == lane) == 2 for lane in range(WINDOW_WIDTH)
            )
            seed = 20260100 + suite_idx * 1000 + d_idx * 17
            batch = generate_dag_batch(edges, n_per_dag, seed=seed, op_mode=op_mode)
            metrics = evaluate_batch_intervened(model, batch, device, batch_size=256)

            win_ok = metrics["all_ok"]
            by_depth_wins[max_depth].append(win_ok)
            if has_dual_raw:
                by_depth_dual_raw[max_depth].append(win_ok)

            per_lane = []
            for lane in range(WINDOW_WIDTH):
                lm = metrics["lane_alu_min_margin"][:, lane]
                lmean = metrics["lane_alu_mean_margin"][:, lane]
                lbit = metrics["lane_alu_bit_acc"][:, lane]
                # Failure mode stats for this lane
                bad_mask = metrics["lane_alu_ok"][:, lane] == 0
                n_fail = int(bad_mask.sum())
                if n_fail > 0:
                    xor_diff = batch["alu_out"][bad_mask, lane] ^ metrics["pred_alu_out"][bad_mask, lane]
                    hamm = [int(int(x).bit_count()) for x in xor_diff]
                    msb_fail = float(np.mean([(int(x) >> 31) & 1 for x in xor_diff]))
                    fail_info = {
                        "count": n_fail,
                        "mean_hamming_bits": float(np.mean(hamm)),
                        "median_hamming_bits": float(np.median(hamm)),
                        "max_hamming_bits": int(np.max(hamm)),
                        "msb31_error_frac": msb_fail,
                    }
                else:
                    fail_info = {"count": 0}
                per_lane.append(
                    {
                        "lane": lane,
                        "depth": lane_depths[lane],
                        "in_degree": sum(1 for (_s, d) in edges if d == lane),
                        "alu_exact": summarize_binary(metrics["lane_alu_ok"][:, lane]),
                        "sb_exact": summarize_binary(metrics["lane_sb_ok"][:, lane]),
                        "bit_acc_mean": float(lbit.mean()),
                        "min_margin_stats": bootstrap_ci(lm, np.mean, n_boot=1000, seed=seed + lane),
                        "min_margin_worst": float(lm.min()),
                        "min_margin_median": float(np.median(lm)),
                        "mean_margin_mean": float(lmean.mean()),
                        "failures": fail_info,
                    }
                )

            wm = metrics["window_min_margin"]
            row = {
                "name": spec["name"],
                "note": spec["note"],
                "edges": [[s, d] for (s, d) in edges],
                "n_edges": n_edges,
                "max_depth": max_depth,
                "lane_depths": lane_depths,
                "has_dual_raw": has_dual_raw,
                "seed": seed,
                "window_exact": summarize_binary(win_ok),
                "pc_exact": summarize_binary(metrics["pc_ok"]),
                "ctrl_exact": summarize_binary(metrics["ctrl_ok"]),
                "window_min_margin_worst": float(wm.min()),
                "window_min_margin_stats": bootstrap_ci(wm, np.mean, n_boot=1000, seed=seed + 99),
                "window_min_margin_median": float(np.median(wm)),
                "per_lane": per_lane,
            }
            dag_rows.append(row)
            err_n = int((1 - win_ok).sum())
            if err_n > 0 or spec["name"] in ("D0_empty", "D2_chain_012", "D2_diamond_0123", "D3_chain_0123"):
                print(
                    f"  [{op_mode:9s}] {spec['name']:22s} d={max_depth} dual={int(has_dual_raw)} "
                    f"acc={win_ok.mean():.4f} (errs={err_n:3d}/{n_per_dag}) "
                    f"worst_m={wm.min():+6.2f} med_m={np.median(wm):+5.2f}",
                    flush=True,
                )

        depth_summary = {}
        for d in range(4):
            all_d = np.concatenate(by_depth_wins[d]) if by_depth_wins[d] else np.array([], dtype=np.uint8)
            dual_d = (
                np.concatenate(by_depth_dual_raw[d]) if by_depth_dual_raw[d] else np.array([], dtype=np.uint8)
            )
            depth_summary[str(d)] = {
                "all": summarize_binary(all_d) if all_d.size else None,
                "dual_raw_only": summarize_binary(dual_d) if dual_d.size else None,
            }

        results["suites"][op_mode] = {
            "dags": dag_rows,
            "summary_by_max_depth": depth_summary,
        }

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _write_json(out_dir / "part1_exp1_dag.json", results)
    return results


# ---------------------------------------------------------------------------
# Experiment 2: Convergence loop / half-step vs RAW dependency depth
# ---------------------------------------------------------------------------


@torch.no_grad()
def _probe_halfstep_trajectory(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Return exact [N, 25, 4] lane correctness, min/mean margins, and scoreboard correctness."""
    n = int(batch_np["pc_base"].shape[0])
    n_states = 1 + model.config.num_loops * len(model.sublayers)  # 25
    shifts = model._bit_shifts

    alu_ok = np.zeros((n, n_states, WINDOW_WIDTH), dtype=np.uint8)
    alu_bit_acc = np.zeros((n, n_states, WINDOW_WIDTH), dtype=np.float32)
    alu_min_m = np.zeros((n, n_states, WINDOW_WIDTH), dtype=np.float32)
    alu_mean_m = np.zeros((n, n_states, WINDOW_WIDTH), dtype=np.float32)
    alu_match_final = np.zeros((n, n_states, WINDOW_WIDTH), dtype=np.uint8)
    sb_ok = np.zeros((n, n_states, WINDOW_WIDTH), dtype=np.uint8)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        prefix = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        t_alu = bt["alu_out"]
        t_bits = ((t_alu.unsqueeze(-1) >> shifts) & 1).long()
        t_f1 = bt["fwd_rs1"]
        t_f2 = bt["fwd_rs2"]

        final_ro = model._readout(prefix.states[-1])
        final_pred = ((final_ro[0] > 0).long() << shifts).sum(dim=-1)

        for st_idx, w_st in enumerate(prefix.states):
            ro = model._readout(w_st)
            logits = ro[0].float()
            pred_bits = (logits > 0).long()
            pred_u32 = (pred_bits << shifts).sum(dim=-1)
            sm = logits * (t_bits.float() * 2.0 - 1.0)
            alu_ok[s:e, st_idx] = (pred_u32 == t_alu).cpu().numpy().astype(np.uint8)
            alu_match_final[s:e, st_idx] = (pred_u32 == final_pred).cpu().numpy().astype(np.uint8)
            alu_bit_acc[s:e, st_idx] = (pred_bits == t_bits).float().mean(dim=-1).cpu().numpy()
            alu_min_m[s:e, st_idx] = sm.amin(dim=-1).cpu().numpy()
            alu_mean_m[s:e, st_idx] = sm.mean(dim=-1).cpu().numpy()
            f1p = ro[7].argmax(dim=-1)
            f2p = ro[8].argmax(dim=-1)
            sb_ok[s:e, st_idx] = ((f1p == t_f1) & (f2p == t_f2)).cpu().numpy().astype(np.uint8)

    return {
        "alu_ok": alu_ok,
        "alu_match_final": alu_match_final,
        "alu_bit_acc": alu_bit_acc,
        "alu_min_m": alu_min_m,
        "alu_mean_m": alu_mean_m,
        "sb_ok": sb_ok,
    }


def _compute_stable_conv_steps(ok_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given ok_mat [N, 25, 4] (0=w0, 1=L1.S0, 2=L1.S1, ..., 24=L12.S1), return:
    - h_conv [N, 4]: first half-step h in 1..24 where ok==1 and stays 1 through h=24 (NaN if never/unstable)
    - t_conv [N, 4]: first full loop t in 1..12 where ok(2*t)==1 and stays 1 through t=12 (NaN if never/unstable)
    """
    n, n_st, n_lanes = ok_mat.shape
    h_conv = np.full((n, n_lanes), np.nan, dtype=np.float64)
    t_conv = np.full((n, n_lanes), np.nan, dtype=np.float64)

    for i in range(n):
        for l in range(n_lanes):
            row = ok_mat[i, :, l]
            if row[-1] == 1:
                # Find earliest h >= 1 such that row[h:] are all 1
                bad = np.flatnonzero(row[1:] == 0)
                if bad.size == 0:
                    h_conv[i, l] = 1.0
                else:
                    h_conv[i, l] = float(bad[-1] + 2)
            full_row = row[2::2]  # indices 2,4,...,24 -> loops 1..12
            if full_row[-1] == 1:
                bad_f = np.flatnonzero(full_row == 0)
                if bad_f.size == 0:
                    t_conv[i, l] = 1.0
                else:
                    t_conv[i, l] = float(bad_f[-1] + 2)
    return h_conv, t_conv


def _first_crossing(curve: np.ndarray, threshold: float) -> int | None:
    hits = np.flatnonzero(curve >= threshold)
    return int(hits[0]) if hits.size > 0 else None


def run_exp2(model: LainVW4Core, device: torch.device, out_dir: Path, n_per_topo: int = 512) -> dict[str, Any]:
    print(f"\n=== EXP 2: Convergence Loop vs Dependency Depth (N={n_per_topo}/topo) ===", flush=True)
    t0 = time.perf_counter()

    topo_names = [
        "D0_empty",
        "D1_0to1",
        "D1_0to2",
        "D1_0to3",
        "D1_1to2",
        "D1_2to3",
        "D1_join_01to2",
        "D2_chain_012",
        "D2_chain_023",
        "D2_chain_123",
        "D2_diamond_0123",
        "D2_join_then_chain",
        "D3_chain_0123",
        "D3_chain_plus_0to2",
        "D3_chain_plus_1to3",
        "D3_dense_dual_raw",
    ]
    topo_map = {d["name"]: d for d in CANONICAL_DAGS}

    suites_out: dict[str, Any] = {}
    for s_idx, op_mode in enumerate(("mixed_alu", "add_only", "xor_only")):
        all_depths = []
        all_lanes = []
        all_is_3hop = []
        all_t_gt = []
        all_h_gt = []
        all_t_fin = []
        all_h_fin = []
        all_t_sb = []
        depth_curves: dict[int, dict[str, list[np.ndarray]]] = {
            d: {"ok": [], "mean_m": [], "min_m": [], "sb_ok": []} for d in range(4)
        }
        topo_summary = []

        for t_idx, name in enumerate(topo_names):
            edges = topo_map[name]["edges"]
            ldepths = compute_lane_depths(edges)
            seed = 20260200 + s_idx * 1000 + t_idx * 23
            batch = generate_dag_batch(edges, n_per_topo, seed=seed, op_mode=op_mode)
            traj = _probe_halfstep_trajectory(model, batch, device, batch_size=128)
            h_gt, t_gt = _compute_stable_conv_steps(traj["alu_ok"])
            h_fin, t_fin = _compute_stable_conv_steps(traj["alu_match_final"])
            _h_sb, t_sb = _compute_stable_conv_steps(traj["sb_ok"])

            per_lane_conv = []
            for lane in range(WINDOW_WIDTH):
                d = ldepths[lane]
                all_depths.append(np.full(n_per_topo, d, dtype=np.int32))
                all_lanes.append(np.full(n_per_topo, lane, dtype=np.int32))
                all_is_3hop.append(np.full(n_per_topo, 1 if name == "D3_chain_0123" else 0, dtype=np.int32))
                all_t_gt.append(t_gt[:, lane])
                all_h_gt.append(h_gt[:, lane])
                all_t_fin.append(t_fin[:, lane])
                all_h_fin.append(h_fin[:, lane])
                all_t_sb.append(t_sb[:, lane])

                depth_curves[d]["ok"].append(traj["alu_ok"][:, :, lane])
                depth_curves[d]["mean_m"].append(traj["alu_mean_m"][:, :, lane])
                depth_curves[d]["min_m"].append(traj["alu_min_m"][:, :, lane])
                depth_curves[d]["sb_ok"].append(traj["sb_ok"][:, :, lane])

                acc_h = traj["alu_ok"][:, :, lane].mean(axis=0)
                per_lane_conv.append(
                    {
                        "lane": lane,
                        "depth": d,
                        "n_unconverged_gt": int(np.isnan(t_gt[:, lane]).sum()),
                        "t_conv_gt": bootstrap_ci(t_gt[:, lane], np.mean, n_boot=1000, seed=seed + lane),
                        "h_conv_gt": bootstrap_ci(h_gt[:, lane], np.mean, n_boot=1000, seed=seed + lane + 10),
                        "t_conv_sb": bootstrap_ci(t_sb[:, lane], np.mean, n_boot=1000, seed=seed + lane + 20),
                        "h_95": _first_crossing(acc_h, 0.95),
                        "t_95": _first_crossing(acc_h[2::2], 0.95) + 1
                        if _first_crossing(acc_h[2::2], 0.95) is not None
                        else None,
                    }
                )
            topo_summary.append({"name": name, "edges": [[a, b] for (a, b) in edges], "per_lane": per_lane_conv})

        d_arr = np.concatenate(all_depths)
        l_arr = np.concatenate(all_lanes)
        c3_arr = np.concatenate(all_is_3hop)
        tgt_arr = np.concatenate(all_t_gt)
        hgt_arr = np.concatenate(all_h_gt)
        tfin_arr = np.concatenate(all_t_fin)
        hfin_arr = np.concatenate(all_h_fin)
        tsb_arr = np.concatenate(all_t_sb)

        # Correlation analyses: (1) all lanes, (2) pure 3-hop chain, (3) lane 3 only (controls lane pos!)
        mask_3hop = c3_arr == 1
        mask_lane3 = l_arr == 3
        corr_all_t = bootstrap_correlation_and_slope(d_arr, tgt_arr, n_boot=2000, seed=20260291)
        corr_all_h = bootstrap_correlation_and_slope(d_arr, hgt_arr, n_boot=2000, seed=20260292)
        corr_all_t_fin = bootstrap_correlation_and_slope(d_arr, tfin_arr, n_boot=2000, seed=20260293)
        corr_3hop_t = bootstrap_correlation_and_slope(d_arr[mask_3hop], tgt_arr[mask_3hop], n_boot=2000, seed=20260294)
        corr_3hop_h = bootstrap_correlation_and_slope(d_arr[mask_3hop], hgt_arr[mask_3hop], n_boot=2000, seed=20260295)
        corr_lane3_t = bootstrap_correlation_and_slope(
            d_arr[mask_lane3], tgt_arr[mask_lane3], n_boot=2000, seed=20260296
        )
        corr_lane3_h = bootstrap_correlation_and_slope(
            d_arr[mask_lane3], hgt_arr[mask_lane3], n_boot=2000, seed=20260297
        )

        # Per-depth aggregated curves & stats
        by_depth = {}
        for d in range(4):
            ok_d = np.concatenate(depth_curves[d]["ok"], axis=0)  # [M, 25]
            mm_d = np.concatenate(depth_curves[d]["mean_m"], axis=0)
            minm_d = np.concatenate(depth_curves[d]["min_m"], axis=0)
            sb_d = np.concatenate(depth_curves[d]["sb_ok"], axis=0)
            acc_h = ok_d.mean(axis=0)
            acc_t = acc_h[2::2]
            sel = d_arr == d
            by_depth[str(d)] = {
                "n_lane_instances": int(ok_d.shape[0]),
                "n_unconverged_gt": int(np.isnan(tgt_arr[sel]).sum()),
                "t_conv_gt": bootstrap_ci(tgt_arr[sel], np.mean, n_boot=2000, seed=20260250 + d),
                "h_conv_gt": bootstrap_ci(hgt_arr[sel], np.mean, n_boot=2000, seed=20260260 + d),
                "t_conv_final": bootstrap_ci(tfin_arr[sel], np.mean, n_boot=2000, seed=20260270 + d),
                "t_conv_sb": bootstrap_ci(tsb_arr[sel], np.mean, n_boot=2000, seed=20260280 + d),
                "t_95": (_first_crossing(acc_t, 0.95) + 1) if _first_crossing(acc_t, 0.95) is not None else None,
                "t_99": (_first_crossing(acc_t, 0.99) + 1) if _first_crossing(acc_t, 0.99) is not None else None,
                "h_95": _first_crossing(acc_h, 0.95),
                "h_99": _first_crossing(acc_h, 0.99),
                "acc_curve_halfstep_0_24": acc_h.tolist(),
                "acc_curve_loop_1_12": acc_t.tolist(),
                "mean_margin_curve_halfstep_0_24": mm_d.mean(axis=0).tolist(),
                "mean_min_margin_curve_halfstep_0_24": minm_d.mean(axis=0).tolist(),
                "sb_acc_curve_halfstep_0_24": sb_d.mean(axis=0).tolist(),
            }

        suites_out[op_mode] = {
            "correlation_all_lanes_full_loop_gt": corr_all_t,
            "correlation_all_lanes_halfstep_gt": corr_all_h,
            "correlation_all_lanes_full_loop_final": corr_all_t_fin,
            "correlation_pure_3hop_full_loop_gt": corr_3hop_t,
            "correlation_pure_3hop_halfstep_gt": corr_3hop_h,
            "correlation_lane3_only_full_loop_gt": corr_lane3_t,
            "correlation_lane3_only_halfstep_gt": corr_lane3_h,
            "by_depth": by_depth,
            "per_topology": topo_summary,
        }
        print(
            f"  [{op_mode:9s}] all_lanes r={corr_all_t['pearson_r']:.3f} rho={corr_all_t['spearman_rho']:.3f} "
            f"slope={corr_all_t['linear_slope']:.2f} loops/hop | "
            f"lane3-only r={corr_lane3_t['pearson_r']:.3f} slope={corr_lane3_t['linear_slope']:.2f} | "
            f"t_95={[by_depth[str(d)]['t_95'] for d in range(4)]}",
            flush=True,
        )

    out = {
        "experiment": "exp2_depth_convergence",
        "readout_norm": "LayerNorm (model.final_norm)",
        "halfstep_indexing": "0=w0, 1=L1.S0, 2=L1.S1, ..., 24=L12.S1",
        "n_per_topo": n_per_topo,
        "topologies": topo_names,
        "suites": suites_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(out_dir / "part1_exp2_depth_convergence.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 3: Early completion & causal early-freeze of independent lanes
# ---------------------------------------------------------------------------


def _build_paired_exp3_batches(n: int, seed: int, op_mode: str = "mixed_alu") -> dict[str, dict[str, np.ndarray]]:
    """Build 4 paired batches sharing identical instructions & operands on independent lane 3 (and lane 0)."""
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, WINDOW_WIDTH), dtype=np.uint64).astype(np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, WINDOW_WIDTH), dtype=np.uint64).astype(np.uint32)

    inst_all_indep = np.zeros((n, 4), dtype=np.uint32)
    inst_c012_i3 = np.zeros((n, 4), dtype=np.uint32)
    inst_i0_c123 = np.zeros((n, 4), dtype=np.uint32)
    inst_c0123 = np.zeros((n, 4), dtype=np.uint32)

    rd = [1, 2, 3, 4]
    fr1 = [5, 7, 9, 11]
    fr2 = [6, 8, 10, 12]

    def _op(choice: int, d: int, s1: int, s2: int, imm: int) -> int:
        if choice == 0:
            return enc_add(d, s1, s2)
        if choice == 1:
            return enc_xor(d, s1, s2)
        if choice == 2:
            return enc_sub(d, s1, s2)
        return enc_addi(d, s1, imm)

    for i in range(n):
        choices = (
            [0, 0, 0, 0]
            if op_mode == "add_only"
            else ([1, 1, 1, 1] if op_mode == "xor_only" else [int(rng.integers(0, 3)) for _ in range(4)])
        )
        imms = [int(rng.integers(-2048, 2048)) for _ in range(4)]
        # All independent
        for w in range(4):
            inst_all_indep[i, w] = _op(choices[w], rd[w], fr1[w], fr2[w], imms[w])
        # chain 0->1->2, lane 3 EXACTLY IDENTICAL to all_indep[3]
        inst_c012_i3[i, 0] = inst_all_indep[i, 0]
        inst_c012_i3[i, 1] = _op(choices[1], rd[1], rd[0], fr2[1], imms[1])
        inst_c012_i3[i, 2] = _op(choices[2], rd[2], rd[1], fr2[2], imms[2])
        inst_c012_i3[i, 3] = inst_all_indep[i, 3]
        # lane 0 EXACTLY IDENTICAL to all_indep[0], chain 1->2->3
        inst_i0_c123[i, 0] = inst_all_indep[i, 0]
        inst_i0_c123[i, 1] = inst_all_indep[i, 1]
        inst_i0_c123[i, 2] = _op(choices[2], rd[2], rd[1], fr2[2], imms[2])
        inst_i0_c123[i, 3] = _op(choices[3], rd[3], rd[2], fr2[3], imms[3])
        # Full 3-hop chain 0->1->2->3
        inst_c0123[i, 0] = inst_all_indep[i, 0]
        inst_c0123[i, 1] = _op(choices[1], rd[1], rd[0], fr2[1], imms[1])
        inst_c0123[i, 2] = _op(choices[2], rd[2], rd[1], fr2[2], imms[2])
        inst_c0123[i, 3] = _op(choices[3], rd[3], rd[2], fr2[3], imms[3])

    return {
        "all_indep": build_window_batch(pc_base, inst_all_indep, r1, r2),
        "chain012_indep3": build_window_batch(pc_base, inst_c012_i3, r1, r2),
        "indep0_chain123": build_window_batch(pc_base, inst_i0_c123, r1, r2),
        "chain0123_ctrl": build_window_batch(pc_base, inst_c0123, r1, r2),
    }


def run_exp3(model: LainVW4Core, device: torch.device, out_dir: Path, n_pairs: int = 512) -> dict[str, Any]:
    print(f"\n=== EXP 3: Early Completion & Causal Early-Freeze (N={n_pairs} paired windows) ===", flush=True)
    t0 = time.perf_counter()
    freeze_steps = [2, 3, 4, 5, 6, 8, 10]
    suites: dict[str, Any] = {}

    for s_idx, op_mode in enumerate(("mixed_alu", "add_only", "xor_only")):
        seed = 20260300 + s_idx * 100
        batches = _build_paired_exp3_batches(n_pairs, seed=seed, op_mode=op_mode)
        obs: dict[str, Any] = {}
        conv_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for bname, bnp in batches.items():
            traj = _probe_halfstep_trajectory(model, bnp, device, batch_size=128)
            h_gt, t_gt = _compute_stable_conv_steps(traj["alu_ok"])
            conv_store[bname] = (h_gt, t_gt)
            obs[bname] = {
                "per_lane": [
                    {
                        "lane": l,
                        "n_unconverged": int(np.isnan(t_gt[:, l]).sum()),
                        "t_conv_gt": bootstrap_ci(t_gt[:, l], np.mean, n_boot=2000, seed=seed + l),
                        "h_conv_gt": bootstrap_ci(h_gt[:, l], np.mean, n_boot=2000, seed=seed + 10 + l),
                        "acc_curve_loop_1_12": traj["alu_ok"][:, 2::2, l].mean(axis=0).tolist(),
                        "mean_margin_curve_loop_1_12": traj["alu_mean_m"][:, 2::2, l].mean(axis=0).tolist(),
                    }
                    for l in range(WINDOW_WIDTH)
                ]
            }

        # Paired observation comparisons
        paired_tests = {
            "c012_i3_lane3_minus_lane1_t": bootstrap_paired_diff(
                conv_store["chain012_indep3"][1][:, 3], conv_store["chain012_indep3"][1][:, 1], seed=seed + 30
            ),
            "c012_i3_lane3_minus_lane2_t": bootstrap_paired_diff(
                conv_store["chain012_indep3"][1][:, 3], conv_store["chain012_indep3"][1][:, 2], seed=seed + 31
            ),
            "c012_i3_lane3_minus_lane2_h": bootstrap_paired_diff(
                conv_store["chain012_indep3"][0][:, 3], conv_store["chain012_indep3"][0][:, 2], seed=seed + 32
            ),
            "i0_c123_lane0_minus_lane2_t": bootstrap_paired_diff(
                conv_store["indep0_chain123"][1][:, 0], conv_store["indep0_chain123"][1][:, 2], seed=seed + 33
            ),
            "i0_c123_lane0_minus_lane3_t": bootstrap_paired_diff(
                conv_store["indep0_chain123"][1][:, 0], conv_store["indep0_chain123"][1][:, 3], seed=seed + 34
            ),
            "lane3_in_c012_minus_all_indep_t": bootstrap_paired_diff(
                conv_store["chain012_indep3"][1][:, 3], conv_store["all_indep"][1][:, 3], seed=seed + 35
            ),
            "lane3_in_c012_minus_all_indep_h": bootstrap_paired_diff(
                conv_store["chain012_indep3"][0][:, 3], conv_store["all_indep"][0][:, 3], seed=seed + 36
            ),
            "lane0_in_c123_minus_all_indep_t": bootstrap_paired_diff(
                conv_store["indep0_chain123"][1][:, 0], conv_store["all_indep"][1][:, 0], seed=seed + 37
            ),
        }

        # Part (b): Causal early-freeze tests
        freeze_specs = [
            ("c012_i3_freeze_indep_L3_B", "chain012_indep3", 3, lane_bit_slots(3), [0, 1, 2]),
            ("c012_i3_freeze_indep_L3_BC", "chain012_indep3", 3, lane_bit_slots(3) + lane_ctrl_slots(3), [0, 1, 2]),
            ("i0_c123_freeze_indep_L0_B", "indep0_chain123", 0, lane_bit_slots(0), [1, 2, 3]),
            ("i0_c123_freeze_indep_L0_BC", "indep0_chain123", 0, lane_bit_slots(0) + lane_ctrl_slots(0), [1, 2, 3]),
            ("c012_i3_CTRL_freeze_dep_L2_B", "chain012_indep3", 2, lane_bit_slots(2), [0, 1, 3]),
            ("i0_c123_CTRL_freeze_dep_L3_B", "indep0_chain123", 3, lane_bit_slots(3), [0, 1, 2]),
        ]

        baselines = {
            bn: evaluate_batch_intervened(model, batches[bn], device, batch_size=256)
            for bn in ("chain012_indep3", "indep0_chain123")
        }

        freeze_results = {}
        for f_label, bname, target_lane, slots, other_lanes in freeze_specs:
            base_m = baselines[bname]
            rows = []
            for t_early in freeze_steps:
                fm = evaluate_batch_intervened(
                    model,
                    batches[bname],
                    device,
                    batch_size=256,
                    freeze_after_loop=t_early,
                    freeze_token_idx=slots,
                )
                other_ok_base = base_m["lane_alu_ok"][:, other_lanes].all(axis=1)
                other_ok_frz = fm["lane_alu_ok"][:, other_lanes].all(axis=1)
                rows.append(
                    {
                        "t_early": t_early,
                        "frozen_lane_base_acc": summarize_binary(base_m["lane_alu_ok"][:, target_lane]),
                        "frozen_lane_acc": summarize_binary(fm["lane_alu_ok"][:, target_lane]),
                        "frozen_lane_delta_acc": bootstrap_paired_diff(
                            fm["lane_alu_ok"][:, target_lane], base_m["lane_alu_ok"][:, target_lane], seed=seed + t_early
                        ),
                        "frozen_lane_mean_margin": float(fm["lane_alu_mean_margin"][:, target_lane].mean()),
                        "frozen_lane_min_margin_worst": float(fm["lane_alu_min_margin"][:, target_lane].min()),
                        "other_lanes_all_base_acc": summarize_binary(other_ok_base),
                        "other_lanes_all_acc": summarize_binary(other_ok_frz),
                        "other_lanes_delta_acc": bootstrap_paired_diff(
                            other_ok_frz, other_ok_base, seed=seed + 50 + t_early
                        ),
                        "other_lanes_per_lane_acc": [
                            float(fm["lane_alu_ok"][:, ol].mean()) for ol in other_lanes
                        ],
                        "other_lanes_delta_mean_margin": bootstrap_paired_diff(
                            fm["lane_alu_mean_margin"][:, other_lanes].mean(axis=1),
                            base_m["lane_alu_mean_margin"][:, other_lanes].mean(axis=1),
                            seed=seed + 70 + t_early,
                        ),
                    }
                )
            freeze_results[f_label] = {"target_lane": target_lane, "other_lanes": other_lanes, "sweep": rows}

        suites[op_mode] = {
            "observation": obs,
            "paired_tests": paired_tests,
            "causal_freeze": freeze_results,
        }
        p_t = paired_tests["c012_i3_lane3_minus_lane2_t"]
        p_c = paired_tests["lane3_in_c012_minus_all_indep_t"]
        f4 = freeze_results["c012_i3_freeze_indep_L3_B"]["sweep"][2]  # t_early=4
        f6 = freeze_results["c012_i3_freeze_indep_L3_B"]["sweep"][4]  # t_early=6
        print(
            f"  [{op_mode:9s}] L3-L2={p_t['mean_diff']:+.2f}t | L3_chain-L3_allindep={p_c['mean_diff']:+.2f}t | "
            f"freeze L3@t4: L3={f4['frozen_lane_acc']['rate']:.3f} oth={f4['other_lanes_all_acc']['rate']:.3f} | "
            f"freeze L3@t6: L3={f6['frozen_lane_acc']['rate']:.3f} oth={f6['other_lanes_all_acc']['rate']:.3f}",
            flush=True,
        )

    out = {
        "experiment": "exp3_early_completion",
        "n_pairs": n_pairs,
        "freeze_steps": freeze_steps,
        "suites": suites,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(out_dir / "part1_exp3_early_completion.json", out)
    return out


# ---------------------------------------------------------------------------
# Structured task builders shared by Exp 4, 5, 6
# ---------------------------------------------------------------------------


def _gen_indep_op_batch(op_name: str, n: int, seed: int) -> dict[str, np.ndarray]:
    """Generate N independent 4-lane windows all using `op_name` (or random mixed if 'mixed')."""
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    rd = [1, 2, 3, 4]
    fr1 = [5, 7, 9, 11]
    fr2 = [6, 8, 10, 12]
    all_ops = ("add", "sub", "xor", "and", "or", "sll", "srl", "sra", "slt")

    def _enc(name: str, d: int, s1: int, s2: int) -> int:
        return {
            "add": enc_add,
            "sub": enc_sub,
            "xor": enc_xor,
            "and": enc_and,
            "or": enc_or,
            "sll": enc_sll,
            "srl": enc_srl,
            "sra": enc_sra,
            "slt": enc_slt,
        }[name](d, s1, s2)

    for i in range(n):
        for w in range(4):
            nm = op_name if op_name != "mixed" else all_ops[int(rng.integers(0, len(all_ops)))]
            insts[i, w] = _enc(nm, rd[w], fr1[w], fr2[w])
    return build_window_batch(pc_base, insts, r1, r2)


def _gen_carry_heavy_add_batch(n: int, seed: int, min_len: int = 12, max_len: int = 31) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    r1 = np.zeros((n, 4), dtype=np.uint32)
    r2 = np.zeros((n, 4), dtype=np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    rd = [1, 2, 3, 4]
    fr1 = [5, 7, 9, 11]
    fr2 = [6, 8, 10, 12]
    for i in range(n):
        for w in range(4):
            insts[i, w] = enc_add(rd[w], fr1[w], fr2[w])
            L = int(rng.integers(min_len, max_len + 1))
            lo = int(rng.integers(0, 32 - L))
            mask = ((1 << L) - 1) << lo
            a = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            b = int(rng.integers(0, 1 << 32, dtype=np.uint64))
            # Randomly assign propagate bit to a or b across [lo..lo+L-1] and generate (+1) at lo
            assign_a = int(rng.integers(0, 1 << L)) << lo
            a_final = (a & ~mask) | assign_a | (1 << lo)
            b_final = (b & ~mask) | (mask ^ assign_a) | (1 << lo)
            # Put generate strictly at lo, propagate at lo+1..lo+L-1
            if L > 1:
                hi_mask = mask & ~(1 << lo)
                a_final = (a_final & ~hi_mask) | (assign_a & hi_mask)
                b_final = (b_final & ~hi_mask) | ((hi_mask ^ assign_a) & hi_mask)
            if rng.integers(0, 2) == 0:
                a_final, b_final = b_final, a_final
            r1[i, w] = np.uint32(a_final & 0xFFFFFFFF)
            r2[i, w] = np.uint32(b_final & 0xFFFFFFFF)
    return build_window_batch(pc_base, insts, r1, r2)


def _gen_shifts_batch(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    r2 = rng.integers(0, 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    rd = [1, 2, 3, 4]
    fr1 = [5, 7, 9, 11]
    fr2 = [6, 8, 10, 12]
    for i in range(n):
        for w in range(4):
            kind = int(rng.integers(0, 6))
            sh = int(rng.integers(1, 32))
            if kind == 0:
                insts[i, w] = enc_sll(rd[w], fr1[w], fr2[w])
            elif kind == 1:
                insts[i, w] = enc_srl(rd[w], fr1[w], fr2[w])
            elif kind == 2:
                insts[i, w] = enc_sra(rd[w], fr1[w], fr2[w])
            elif kind == 3:
                insts[i, w] = enc_slli(rd[w], fr1[w], sh)
            elif kind == 4:
                insts[i, w] = enc_srli(rd[w], fr1[w], sh)
            else:
                insts[i, w] = enc_srai(rd[w], fr1[w], sh)
    return build_window_batch(pc_base, insts, r1, r2)


def _gen_branch_batch(
    n: int, seed: int, *, mode: str = "mixed", raw_to_branch: bool = False
) -> dict[str, np.ndarray]:
    """Generate branch windows (L0=branch or L0=add->L1=branch) with balanced taken/not-taken."""
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    br_fns = (enc_beq, enc_bne, enc_blt, enc_bge, enc_bltu, enc_bgeu)

    def _is_taken(fidx: int, a: int, b: int) -> bool:
        a = a & 0xFFFFFFFF
        b = b & 0xFFFFFFFF
        sa = a - 0x100000000 if a >= 0x80000000 else a
        sb = b - 0x100000000 if b >= 0x80000000 else b
        return [a == b, a != b, sa < sb, sa >= sb, a < b, a >= b][fidx]

    for i in range(n):
        want_taken = (i % 2 == 0) if mode == "mixed" else (mode == "taken")
        fidx = int(rng.integers(0, len(br_fns)))
        off = int(rng.choice([-48, -32, -16, -8, 16, 20, 24, 32, 48, 64, 128]))
        if raw_to_branch:
            insts[i, 0] = enc_add(1, 5, 6)
            insts[i, 1] = br_fns[fidx](1, 8, off)
            insts[i, 2] = enc_xor(3, 9, 10)
            insts[i, 3] = enc_sub(4, 11, 12)
            # Sample operands until branch direction matches want_taken
            for _ in range(64):
                x5 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
                x6 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
                v = (x5 + x6) & 0xFFFFFFFF
                if fidx in (0, 1):
                    x8 = v if (want_taken == (fidx == 0)) else (v ^ (1 << int(rng.integers(0, 32))))
                else:
                    x8 = int(rng.integers(0, 1 << 32, dtype=np.uint64))
                if _is_taken(fidx, v, x8) == want_taken:
                    r1[i, 0] = np.uint32(x5)
                    r2[i, 0] = np.uint32(x6)
                    r2[i, 1] = np.uint32(x8)
                    break
        else:
            insts[i, 0] = br_fns[fidx](5, 6, off)
            insts[i, 1] = enc_add(2, 7, 8)
            insts[i, 2] = enc_xor(3, 9, 10)
            insts[i, 3] = enc_sub(4, 11, 12)
            for _ in range(64):
                a = int(rng.integers(0, 1 << 32, dtype=np.uint64))
                if fidx in (0, 1):
                    b = a if (want_taken == (fidx == 0)) else (a ^ (1 << int(rng.integers(0, 32))))
                else:
                    b = int(rng.integers(0, 1 << 32, dtype=np.uint64))
                if _is_taken(fidx, a, b) == want_taken:
                    r1[i, 0] = np.uint32(a)
                    r2[i, 0] = np.uint32(b)
                    break
    return build_window_batch(pc_base, insts, r1, r2)


def _gen_mem_batch(n: int, seed: int, *, mode: str = "mixed") -> dict[str, np.ndarray]:
    """Generate load/store windows covering independent, RAW-base, and RAW-data forwarding."""
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    # Keep base addresses realistic in low RAM
    r1 = (r1 & 0x0000FFFC).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    ld_fns = (enc_lw, enc_lh, enc_lb)
    st_fns = (enc_sw, enc_sh, enc_sb)

    for i in range(n):
        sub = mode
        if mode == "mixed":
            sub = ("load_base_indep", "load_base_raw", "store_indep", "store_addr_raw", "store_data_raw")[i % 5]
        imm = int(rng.choice([0, 4, 8, -4, -8, 12, 16, 20, -16, 64]))
        if sub == "load_base_indep":
            insts[i, 0] = enc_add(1, 5, 6)
            insts[i, 1] = enc_xor(2, 7, 8)
            insts[i, 2] = ld_fns[i % 3](3, 9, imm)
            insts[i, 3] = enc_addi(4, 10, 4)
        elif sub == "load_base_raw":
            insts[i, 0] = enc_add(1, 5, 6)
            insts[i, 1] = ld_fns[i % 3](2, 1, imm)
            insts[i, 2] = enc_xor(3, 9, 10)
            insts[i, 3] = enc_sub(4, 11, 12)
        elif sub == "store_indep":
            insts[i, 0] = enc_add(1, 5, 6)
            insts[i, 1] = st_fns[i % 3](8, 7, imm)
            insts[i, 2] = enc_xor(3, 9, 10)
            insts[i, 3] = st_fns[(i + 1) % 3](12, 11, imm + 4)
        elif sub == "store_addr_raw":
            insts[i, 0] = enc_add(1, 5, 6)
            insts[i, 1] = st_fns[i % 3](8, 1, imm)
            insts[i, 2] = enc_xor(3, 9, 10)
            insts[i, 3] = enc_sub(4, 11, 12)
        elif sub == "store_data_raw":
            insts[i, 0] = enc_add(1, 5, 6)
            insts[i, 1] = st_fns[i % 3](1, 7, imm)
            insts[i, 2] = enc_xor(3, 9, 10)
            insts[i, 3] = enc_sub(4, 11, 12)
        else:
            raise ValueError(f"Unknown mem mode: {sub}")
    return build_window_batch(pc_base, insts, r1, r2)


def _gen_raw_1hop_batch(n: int, seed: int) -> dict[str, np.ndarray]:
    edges_pool = [((0, 1),), ((0, 2),), ((0, 3),), ((1, 2),), ((1, 3),), ((2, 3),)]
    parts = []
    base = n // len(edges_pool)
    rem = n - base * len(edges_pool)
    for k, e in enumerate(edges_pool):
        cnt = base + (1 if k < rem else 0)
        parts.append(generate_dag_batch(e, cnt, seed=seed + k * 31, op_mode="mixed_alu"))
    return concat_batches(parts)


def _gen_raw_2_3hop_batch(n: int, seed: int) -> dict[str, np.ndarray]:
    edges_pool = [
        ((0, 1), (1, 2)),
        ((1, 2), (2, 3)),
        ((0, 1), (1, 2), (2, 3)),
        ((0, 1), (0, 2), (1, 3), (2, 3)),
        ((0, 2), (1, 2), (2, 3)),
    ]
    parts = []
    base = n // len(edges_pool)
    rem = n - base * len(edges_pool)
    for k, e in enumerate(edges_pool):
        cnt = base + (1 if k < rem else 0)
        parts.append(generate_dag_batch(e, cnt, seed=seed + k * 37, op_mode="mixed_alu"))
    return concat_batches(parts)


def _gen_bitwise_batch(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pc_base = (rng.integers(0x40, 0x3F00, size=n, dtype=np.uint32) << 2).astype(np.uint32)
    r1 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    r2 = rng.integers(0, 1 << 32, size=(n, 4), dtype=np.uint64).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    rd, fr1, fr2 = [1, 2, 3, 4], [5, 7, 9, 11], [6, 8, 10, 12]
    fns = (enc_xor, enc_and, enc_or)
    for i in range(n):
        for w in range(4):
            insts[i, w] = fns[int(rng.integers(0, 3))](rd[w], fr1[w], fr2[w])
    return build_window_batch(pc_base, insts, r1, r2)


def _head_label(sub: int, kind: str, h: int) -> str:
    return f"S{sub}.{kind.upper()}.H{h}"


# ---------------------------------------------------------------------------
# Experiment 4: Independent ablation of all 16 shared SA + 8 shared CA heads
# ---------------------------------------------------------------------------


def run_exp4(
    model: LainVW4Core,
    device: torch.device,
    cal_means: dict[tuple[int, str], torch.Tensor],
    out_dir: Path,
    n_per_task: int = 512,
) -> dict[str, Any]:
    print(f"\n=== EXP 4: Shared Head Ablation (16 SA + 8 CA × zero/mean × 10 tasks, N={n_per_task}) ===", flush=True)
    t0 = time.perf_counter()

    tasks = {
        "indep_alu": _gen_indep_op_batch("mixed", n_per_task, seed=20260401),
        "raw_1hop": _gen_raw_1hop_batch(n_per_task, seed=20260402),
        "raw_2_3hop": _gen_raw_2_3hop_batch(n_per_task, seed=20260403),
        "carry_heavy_add": _gen_carry_heavy_add_batch(n_per_task, seed=20260404),
        "bitwise_logic": _gen_bitwise_batch(n_per_task, seed=20260405),
        "shifts": _gen_shifts_batch(n_per_task, seed=20260406),
        "branches": _gen_branch_batch(n_per_task, seed=20260407, mode="mixed", raw_to_branch=False),
        "mem_addr_store": _gen_mem_batch(n_per_task, seed=20260408, mode="mixed"),
        "elf_quicksort": collect_elf_windows(DEFAULT_ELFS[0], sample_n=n_per_task, seed=20260409),
        "elf_bomb": collect_elf_windows(DEFAULT_ELFS[1], sample_n=n_per_task, seed=20260410),
    }

    baselines = {
        tname: evaluate_batch_intervened(model, bnp, device, batch_size=256)
        for tname, bnp in tasks.items()
    }
    base_summary = {
        tname: {
            "n": int(bnp["pc_base"].shape[0]),
            "exact": summarize_binary(baselines[tname]["all_ok"]),
            "mean_win_min_margin": float(baselines[tname]["window_min_margin"].mean()),
            "worst_win_min_margin": float(baselines[tname]["window_min_margin"].min()),
        }
        for tname, bnp in tasks.items()
    }
    for tname, bs in base_summary.items():
        print(f"  [base] {tname:16s} n={bs['n']:3d} acc={bs['exact']['rate']:.4f} mean_m={bs['mean_win_min_margin']:+5.2f}", flush=True)

    head_specs = (
        [(0, "sa", h) for h in range(8)]
        + [(1, "sa", h) for h in range(8)]
        + [(0, "ca", h) for h in range(8)]
    )

    head_results: dict[str, Any] = {}
    ranking_rows = []
    for sub, kind, h in head_specs:
        lbl = _head_label(sub, kind, h)
        mean_t = cal_means[(sub, kind)][:, h, :, :]  # [12, 172, 32]
        entry: dict[str, Any] = {"sublayer": sub, "kind": kind, "head": h, "modes": {}}
        for mode in ("zero", "mean"):
            iv = HeadIntervention(
                loop=None,
                sublayer=sub,
                kind=kind,
                head=h,
                mode=mode,
                mean_tensor=mean_t if mode == "mean" else None,
            )
            task_out = {}
            drops_acc = []
            drops_margin = []
            for tname, bnp in tasks.items():
                bm = baselines[tname]
                am = evaluate_batch_intervened(model, bnp, device, interventions=[iv], batch_size=256)
                d_acc = bootstrap_paired_diff(bm["all_ok"], am["all_ok"], n_boot=1000, seed=20260450 + h)
                d_m = bootstrap_paired_diff(
                    bm["window_min_margin"], am["window_min_margin"], n_boot=1000, seed=20260460 + h
                )
                drops_acc.append(d_acc["mean_diff"])
                drops_margin.append(d_m["mean_diff"])
                task_out[tname] = {
                    "abl_acc": summarize_binary(am["all_ok"]),
                    "drop_acc": d_acc,
                    "drop_win_min_margin": d_m,
                    "drop_alu_acc": float(bm["alu_ok"].mean() - am["alu_ok"].mean()),
                    "drop_mw_acc": float(bm["mw_ok"].mean() - am["mw_ok"].mean()),
                    "drop_pc_acc": float(bm["pc_ok"].mean() - am["pc_ok"].mean()),
                    "drop_ctrl_acc": float(bm["ctrl_ok"].mean() - am["ctrl_ok"].mean()),
                    "drop_sb_acc": float(bm["lane_sb_ok"].mean() - am["lane_sb_ok"].mean())
                    if ("lane_sb_ok" in bm and "lane_sb_ok" in am)
                    else None,
                }
            entry["modes"][mode] = {
                "mean_drop_acc_across_tasks": float(np.mean(drops_acc)),
                "max_drop_acc_across_tasks": float(np.max(drops_acc)),
                "mean_drop_margin_across_tasks": float(np.mean(drops_margin)),
                "tasks": task_out,
            }
        ranking_rows.append(
            {
                "label": lbl,
                "sublayer": sub,
                "kind": kind,
                "head": h,
                "zero_mean_drop_acc": entry["modes"]["zero"]["mean_drop_acc_across_tasks"],
                "mean_mean_drop_acc": entry["modes"]["mean"]["mean_drop_acc_across_tasks"],
                "zero_mean_drop_margin": entry["modes"]["zero"]["mean_drop_margin_across_tasks"],
                "mean_mean_drop_margin": entry["modes"]["mean"]["mean_drop_margin_across_tasks"],
            }
        )
        head_results[lbl] = entry
        print(
            f"  [{lbl:10s}] zero_drop_acc={entry['modes']['zero']['mean_drop_acc_across_tasks']:.4f} "
            f"(max={entry['modes']['zero']['max_drop_acc_across_tasks']:.4f}) | "
            f"mean_drop_acc={entry['modes']['mean']['mean_drop_acc_across_tasks']:.4f} "
            f"(max={entry['modes']['mean']['max_drop_acc_across_tasks']:.4f})",
            flush=True,
        )

    ranking_rows.sort(key=lambda r: -(r["mean_mean_drop_acc"] + 0.001 * r["mean_mean_drop_margin"]))
    out = {
        "experiment": "exp4_shared_head_ablation",
        "calibration_n": 512,
        "calibration_seed": 20260001,
        "n_per_task_target": n_per_task,
        "baseline": base_summary,
        "ranking_by_mean_ablation": ranking_rows,
        "heads": head_results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(out_dir / "part1_exp4_shared_heads.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 5: Time-shared head-position ablation (192 SA + 96 CA)
# ---------------------------------------------------------------------------


def _concentration_stats(vals: np.ndarray) -> dict[str, Any]:
    v = np.maximum(np.asarray(vals, dtype=np.float64), 0.0)
    tot = float(v.sum())
    if tot <= 1e-12:
        return {"total": tot, "t_peak": int(np.argmax(vals)), "gini": 0.0, "entropy_norm": 1.0, "hhi": 1.0 / len(v)}
    p = v / tot
    ent = float(-np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0.0)))
    ent_norm = ent / math.log(len(v))
    hhi = float(np.sum(p * p))
    # Gini coefficient
    sv = np.sort(v)
    n = len(sv)
    gini = float((2.0 * np.sum(np.arange(1, n + 1) * sv) / (n * tot)) - (n + 1.0) / n)
    return {
        "total": tot,
        "t_peak": int(np.argmax(v)),
        "peak_val": float(v.max()),
        "early_0_3_mean": float(v[0:4].mean()),
        "mid_4_7_mean": float(v[4:8].mean()),
        "late_8_11_mean": float(v[8:12].mean()),
        "gini": gini,
        "entropy_norm": ent_norm,
        "hhi": hhi,
    }


def run_exp5(
    model: LainVW4Core,
    device: torch.device,
    cal_means: dict[tuple[int, str], torch.Tensor],
    out_dir: Path,
    n_per_subtask: int = 64,
) -> dict[str, Any]:
    n_total = n_per_subtask * 5
    print(f"\n=== EXP 5: Time-Shared 288 Head-Position Ablation (192 SA + 96 CA × zero/mean, N={n_total}) ===", flush=True)
    t0 = time.perf_counter()

    # Composite balanced evaluation suite (disjoint seed 2026050x)
    elf_half = n_per_subtask // 2
    subtasks = {
        "raw_2_3hop": _gen_raw_2_3hop_batch(n_per_subtask, seed=20260501),
        "carry_heavy_add": _gen_carry_heavy_add_batch(n_per_subtask, seed=20260502),
        "branches": _gen_branch_batch(n_per_subtask, seed=20260503, mode="mixed"),
        "mem_addr_store": _gen_mem_batch(n_per_subtask, seed=20260504, mode="mixed"),
        "elf_mix": concat_batches(
            [
                collect_elf_windows(DEFAULT_ELFS[0], sample_n=elf_half, seed=20260505),
                collect_elf_windows(DEFAULT_ELFS[1], sample_n=n_per_subtask - elf_half, seed=20260506),
            ]
        ),
    }
    sub_names = list(subtasks.keys())
    composite = concat_batches([subtasks[k] for k in sub_names])
    sub_slices = {}
    off = 0
    for k in sub_names:
        cnt = int(subtasks[k]["pc_base"].shape[0])
        sub_slices[k] = (off, off + cnt)
        off += cnt

    # Cache clean prefix ONCE in a single batch (fast bit-exact suffix resumption!)
    bt = numpy_w4_batch_to_torch(composite, device)
    prefix = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
    base_m = eval_output_arrays(model, prefix.clean_out, bt)
    base_acc = float(base_m["all_ok"].mean())
    base_margin = float(base_m["window_min_margin"].mean())
    print(f"  [base composite] n={off} acc={base_acc:.4f} mean_m={base_margin:+.2f}", flush=True)

    loops = model.config.num_loops
    head_specs = (
        [(0, "sa", h) for h in range(8)]
        + [(1, "sa", h) for h in range(8)]
        + [(0, "ca", h) for h in range(8)]
    )

    heatmaps: dict[str, dict[str, list[list[float]]]] = {
        "zero_drop_acc": {"sa": [], "ca": []},
        "mean_drop_acc": {"sa": [], "ca": []},
        "zero_drop_margin": {"sa": [], "ca": []},
        "mean_drop_margin": {"sa": [], "ca": []},
    }
    positions = []
    specialization: dict[str, Any] = {}

    for sub, kind, h in head_specs:
        lbl = _head_label(sub, kind, h)
        z_acc_row, m_acc_row = [], []
        z_mrg_row, m_mrg_row = [], []
        for loop_t in range(loops):
            row_entry: dict[str, Any] = {"label": lbl, "loop": loop_t, "sublayer": sub, "kind": kind, "head": h}
            for mode in ("zero", "mean"):
                iv = HeadIntervention(
                    loop=loop_t,
                    sublayer=sub,
                    kind=kind,
                    head=h,
                    mode=mode,
                    mean_tensor=cal_means[(sub, kind)][loop_t, h] if mode == "mean" else None,
                )
                out_iv, _ = run_w4_intervened(
                    model,
                    interventions=[iv],
                    clean_prefix=prefix,
                    start_loop=loop_t,
                    start_sub=sub,
                )
                am = eval_output_arrays(model, out_iv, bt)
                d_acc = float(base_m["all_ok"].mean() - am["all_ok"].mean())
                d_m = float(base_m["window_min_margin"].mean() - am["window_min_margin"].mean())
                by_sub = {
                    sk: round(
                        float(
                            base_m["all_ok"][lo:hi].mean() - am["all_ok"][lo:hi].mean()
                        ),
                        5,
                    )
                    for sk, (lo, hi) in sub_slices.items()
                }
                row_entry[mode] = {
                    "abl_acc": float(am["all_ok"].mean()),
                    "drop_acc": d_acc,
                    "drop_acc_ci95": bootstrap_paired_diff(
                        base_m["all_ok"], am["all_ok"], n_boot=500, seed=20260550 + loop_t * 13 + h
                    )["ci95"],
                    "drop_margin": d_m,
                    "subtask_drop_acc": by_sub,
                }
                if mode == "zero":
                    z_acc_row.append(d_acc)
                    z_mrg_row.append(d_m)
                else:
                    m_acc_row.append(d_acc)
                    m_mrg_row.append(d_m)
            positions.append(row_entry)

        heatmaps["zero_drop_acc"][kind].append(z_acc_row)
        heatmaps["mean_drop_acc"][kind].append(m_acc_row)
        heatmaps["zero_drop_margin"][kind].append(z_mrg_row)
        heatmaps["mean_drop_margin"][kind].append(m_mrg_row)
        specialization[lbl] = {
            "zero_drop_acc": _concentration_stats(np.array(z_acc_row)),
            "mean_drop_acc": _concentration_stats(np.array(m_acc_row)),
            "zero_drop_margin": _concentration_stats(np.array(z_mrg_row)),
            "mean_drop_margin": _concentration_stats(np.array(m_mrg_row)),
            "zero_minus_mean_drop_acc_mean": float(np.mean(np.array(z_acc_row) - np.array(m_acc_row))),
        }

    # Summarize phase peaks across all 16 SA and 8 CA heads
    top_pos_mean = sorted(positions, key=lambda r: -(r["mean"]["drop_acc"] + 1e-4 * r["mean"]["drop_margin"]))[:20]
    top_pos_zero = sorted(positions, key=lambda r: -(r["zero"]["drop_acc"] + 1e-4 * r["zero"]["drop_margin"]))[:20]
    sa_mat = np.array(heatmaps["mean_drop_acc"]["sa"])  # [16, 12]
    ca_mat = np.array(heatmaps["mean_drop_acc"]["ca"])  # [8, 12]
    print(
        f"  [top SA pos by mean ablation] "
        + ", ".join(f"{r['label']}@t{r['loop']}={r['mean']['drop_acc']:.3f}" for r in top_pos_mean[:6]),
        flush=True,
    )
    print(
        f"  [phase avg SA mean_drop_acc] early(0-3)={sa_mat[:,0:4].mean():.4f} "
        f"mid(4-7)={sa_mat[:,4:8].mean():.4f} late(8-11)={sa_mat[:,8:12].mean():.4f}",
        flush=True,
    )

    out = {
        "experiment": "exp5_timeshared_head_positions",
        "n_composite": off,
        "subtasks": {k: {"slice": [lo, hi], "base_acc": summarize_binary(base_m["all_ok"][lo:hi])} for k, (lo, hi) in sub_slices.items()},
        "baseline_composite": {
            "exact": summarize_binary(base_m["all_ok"]),
            "mean_win_min_margin": base_margin,
            "worst_win_min_margin": float(base_m["window_min_margin"].min()),
        },
        "heatmap_row_order": {
            "sa": [_head_label(0, "sa", h) for h in range(8)] + [_head_label(1, "sa", h) for h in range(8)],
            "ca": [_head_label(0, "ca", h) for h in range(8)],
            "cols_loop": list(range(loops)),
        },
        "heatmaps": heatmaps,
        "phase_aggregate_mean_drop_acc": {
            "sa_by_loop_mean": sa_mat.mean(axis=0).tolist(),
            "ca_by_loop_mean": ca_mat.mean(axis=0).tolist(),
            "sa_early_mid_late": [
                float(sa_mat[:, 0:4].mean()),
                float(sa_mat[:, 4:8].mean()),
                float(sa_mat[:, 8:12].mean()),
            ],
            "ca_early_mid_late": [
                float(ca_mat[:, 0:4].mean()),
                float(ca_mat[:, 4:8].mean()),
                float(ca_mat[:, 8:12].mean()),
            ],
        },
        "head_temporal_specialization": specialization,
        "top20_positions_mean_ablation": [
            {
                "label": r["label"],
                "loop": r["loop"],
                "drop_acc": r["mean"]["drop_acc"],
                "drop_margin": r["mean"]["drop_margin"],
                "subtask_drop_acc": r["mean"]["subtask_drop_acc"],
            }
            for r in top_pos_mean
        ],
        "top20_positions_zero_ablation": [
            {
                "label": r["label"],
                "loop": r["loop"],
                "drop_acc": r["zero"]["drop_acc"],
                "drop_margin": r["zero"]["drop_margin"],
                "subtask_drop_acc": r["zero"]["subtask_drop_acc"],
            }
            for r in top_pos_zero
        ],
        "positions": positions,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(out_dir / "part1_exp5_timeshared_192.json", out)
    return out


# ---------------------------------------------------------------------------
# Experiment 6: Deep-dive on S0.H2 vs data-driven comparison heads
# ---------------------------------------------------------------------------


def _select_exp6_heads(exp4_data: dict[str, Any] | None) -> list[tuple[int, str, int, str]]:
    """Select S0.SA.H2 + top-3 other SA + top-2 CA + 1 lowest-impact SA control."""
    selected: list[tuple[int, str, int, str]] = [(0, "sa", 2, "primary_target")]
    seen = {(0, "sa", 2)}
    if exp4_data is not None and "ranking_by_mean_ablation" in exp4_data:
        rows = exp4_data["ranking_by_mean_ablation"]
        sa_rows = [r for r in rows if r["kind"] == "sa" and (r["sublayer"], "sa", r["head"]) not in seen]
        ca_rows = [r for r in rows if r["kind"] == "ca"]
        for r in sa_rows[:3]:
            key = (int(r["sublayer"]), "sa", int(r["head"]))
            selected.append((*key, "top_other_sa"))
            seen.add(key)
        for r in ca_rows[:2]:
            key = (int(r["sublayer"]), "ca", int(r["head"]))
            selected.append((*key, "top_ca"))
            seen.add(key)
        if sa_rows:
            low = sa_rows[-1]
            key = (int(low["sublayer"]), "sa", int(low["head"]))
            if key not in seen:
                selected.append((*key, "low_impact_ctrl_sa"))
    else:
        selected.extend(
            [
                (0, "sa", 0, "fallback_sa"),
                (1, "sa", 0, "fallback_sa"),
                (1, "sa", 1, "fallback_sa"),
                (0, "ca", 0, "fallback_ca"),
                (0, "sa", 7, "fallback_ctrl"),
            ]
        )
    return selected


@torch.no_grad()
def _analyze_attention_patterns(
    model: LainVW4Core,
    device: torch.device,
    sa_heads: list[tuple[int, int]],
    ca_heads: list[int],
    n_probe: int = 128,
) -> dict[str, Any]:
    """Extract per-loop attention routing statistics for selected SA and CA heads."""
    part_n = n_probe // 4
    probe = concat_batches(
        [
            generate_dag_batch((), part_n, seed=20260681, op_mode="mixed_alu"),
            _gen_raw_1hop_batch(part_n, seed=20260682),
            generate_dag_batch(((0, 1), (1, 2), (2, 3)), part_n, seed=20260683, op_mode="mixed_alu"),
            concat_batches(
                [
                    _gen_branch_batch(part_n // 2, seed=20260684, mode="mixed", raw_to_branch=True),
                    _gen_mem_batch(part_n - part_n // 2, seed=20260685, mode="mixed"),
                ]
            ),
        ]
    )
    bt = numpy_w4_batch_to_torch(probe, device)
    _out, extras = run_w4_intervened(
        model,
        bt["pc_base"],
        bt["insts"],
        bt["rs1_vals"],
        bt["rs2_vals"],
        return_sa_weights_for=sa_heads,
        return_ca_weights_for=ca_heads,
    )
    f1 = bt["fwd_rs1"]  # [B, 4]
    f2 = bt["fwd_rs2"]
    com = bt["commit"]
    loops = model.config.num_loops

    bit_idx = torch.arange(32, device=device)
    lower_m = bit_idx.unsqueeze(1) > bit_idx.unsqueeze(0)
    upper_m = bit_idx.unsqueeze(1) < bit_idx.unsqueeze(0)
    diag_m = bit_idx.unsqueeze(1) == bit_idx.unsqueeze(0)
    c0_idx = [ctrl_slot(w, 0) for w in range(4)]
    c1_idx = [ctrl_slot(w, 1) for w in range(4)]
    p_start = N_BIT_TOKENS + N_CTRL_TOKENS
    g_start = p_start + N_PC_TOKENS

    sa_stats: dict[str, list[dict[str, Any]]] = {}
    for (sub, h) in sa_heads:
        lbl = _head_label(sub, "sa", h)
        w_all = extras["sa_weights"][(sub, h)]  # [12, B, 172, 172]
        rows = []
        for t in range(loops):
            a = w_all[t].float()  # [B, 172, 172]
            bsz = a.shape[0]
            # B -> B block [B, 4, 32, 4, 32]
            bb = a[:, :128, :128].view(bsz, 4, 32, 4, 32)
            intra = bb.diagonal(dim1=1, dim2=3)  # [B, 32(qb), 32(kb), 4(w)]
            intra_mean = intra.mean(dim=(0, 3))  # [32, 32]
            same_bit_self = float(intra_mean[diag_m].mean().item())
            intra_lower = float(intra_mean[lower_m].sum().item() / 32.0)
            intra_upper = float(intra_mean[upper_m].sum().item() / 32.0)

            # Producer vs non-producer same-bit & cross-bit bypass selectivity
            same_bit_lane = bb.diagonal(dim1=2, dim2=4).mean(dim=-1)  # [B, 4(qw), 4(kj)]
            all_bit_lane = bb.sum(dim=-1).mean(dim=2)  # [B, 4(qw), 4(kj)]
            prod_sb, nonprod_sb, prod_all, nonprod_all = [], [], [], []
            for qw in range(1, 4):
                for kj in range(qw):
                    hit = com[:, qw] & ((f1[:, qw] == (kj + 1)) | (f2[:, qw] == (kj + 1)))
                    miss = com[:, qw] & (~hit)
                    if hit.any():
                        prod_sb.append(same_bit_lane[hit, qw, kj].mean())
                        prod_all.append(all_bit_lane[hit, qw, kj].mean())
                    if miss.any():
                        nonprod_sb.append(same_bit_lane[miss, qw, kj].mean())
                        nonprod_all.append(all_bit_lane[miss, qw, kj].mean())
            p_sb_m = float(torch.stack(prod_sb).mean().item()) if prod_sb else 0.0
            np_sb_m = float(torch.stack(nonprod_sb).mean().item()) if nonprod_sb else 0.0
            p_all_m = float(torch.stack(prod_all).mean().item()) if prod_all else 0.0
            np_all_m = float(torch.stack(nonprod_all).mean().item()) if nonprod_all else 0.0

            # Future lane mass from B (average over lanes 0..2)
            b_to_future_exact = float(
                sum(all_bit_lane[:, qw, qw + 1 :].sum(dim=-1).mean().item() for qw in range(3)) / 3.0
            )
            # B -> C0, C1, P, G
            b_to_c0_all = float(a[:, :128, c0_idx].sum(dim=-1).mean().item())
            b_to_c1_all = float(a[:, :128, c1_idx].sum(dim=-1).mean().item())
            b_to_own_c0 = float(
                a[:, :128, c0_idx].view(bsz, 4, 32, 4).diagonal(dim1=1, dim2=3).mean().item()
            )
            b_to_own_c1 = float(
                a[:, :128, c1_idx].view(bsz, 4, 32, 4).diagonal(dim1=1, dim2=3).mean().item()
            )
            b_to_p = float(a[:, :128, p_start:g_start].sum(dim=-1).mean().item())
            b_to_g = float(a[:, :128, g_start:].sum(dim=-1).mean().item())

            # C1 -> C1, C0 -> B, P -> B/C
            c1_to_own_c1 = float(a[:, c1_idx, :][:, :, c1_idx].diagonal(dim1=1, dim2=2).mean().item())
            c1_to_prev_c1 = float(
                (
                    a[:, c1_idx[1], c1_idx[0]].mean()
                    + a[:, c1_idx[2], c1_idx[:2]].sum(dim=-1).mean()
                    + a[:, c1_idx[3], c1_idx[:3]].sum(dim=-1).mean()
                ).item()
                / 3.0
            )
            c0_to_b = float(a[:, c0_idx, :128].sum(dim=-1).mean().item())
            c1_to_b = float(a[:, c1_idx, :128].sum(dim=-1).mean().item())
            p_to_b = float(a[:, p_start:g_start, :128].sum(dim=-1).mean().item())
            p_to_c0 = float(a[:, p_start:g_start, c0_idx].sum(dim=-1).mean().item())

            # Entropy & max attention of B queries
            ab = a[:, :128, :].clamp_min(1e-12)
            ent_b = float(-(ab * ab.log()).sum(dim=-1).mean().item())
            top1_b = float(ab.amax(dim=-1).mean().item())
            # Mean signed bit offset for intra-lane attention
            off_mat = (bit_idx.unsqueeze(0) - bit_idx.unsqueeze(1)).float()  # k_b - q_b
            intra_mass = intra_mean.sum(dim=-1).clamp_min(1e-8)
            mean_k_minus_q = float(((intra_mean * off_mat).sum(dim=-1) / intra_mass).mean().item())

            # Mass on exact neighbor bits: k = q - 1, q - 2, q + 1
            def _diag_offset(delta: int) -> float:
                vals = [float(intra_mean[q, q + delta].item()) for q in range(32) if 0 <= q + delta < 32]
                return float(np.mean(vals)) if vals else 0.0

            rows.append(
                {
                    "loop": t,
                    "b_entropy_nats": ent_b,
                    "b_top1_weight": top1_b,
                    "b_intra_same_bit": same_bit_self,
                    "b_intra_lower_bits": intra_lower,
                    "b_intra_upper_bits": intra_upper,
                    "b_intra_k_minus_1": _diag_offset(-1),
                    "b_intra_k_minus_2": _diag_offset(-2),
                    "b_intra_k_plus_1": _diag_offset(1),
                    "b_intra_mean_k_minus_q": mean_k_minus_q,
                    "b_cross_prod_same_bit": p_sb_m,
                    "b_cross_nonprod_same_bit": np_sb_m,
                    "b_cross_selectivity_delta": p_sb_m - np_sb_m,
                    "b_cross_prod_all_bits": p_all_m,
                    "b_cross_nonprod_all_bits": np_all_m,
                    "b_to_future_lanes": b_to_future_exact,
                    "b_to_own_c0": b_to_own_c0,
                    "b_to_all_c0": b_to_c0_all,
                    "b_to_own_c1": b_to_own_c1,
                    "b_to_all_c1": b_to_c1_all,
                    "b_to_p": b_to_p,
                    "b_to_g": b_to_g,
                    "c0_to_b": c0_to_b,
                    "c1_to_b": c1_to_b,
                    "c1_to_own_c1": c1_to_own_c1,
                    "c1_to_prev_c1": c1_to_prev_c1,
                    "p_to_b": p_to_b,
                    "p_to_c0": p_to_c0,
                }
            )
        sa_stats[lbl] = rows

    # CA RV32I field mass stats
    fields = {
        "opcode": list(range(0, 7)),
        "rd": list(range(7, 12)),
        "funct3": list(range(12, 15)),
        "rs1": list(range(15, 20)),
        "rs2": list(range(20, 25)),
        "funct7": list(range(25, 32)),
    }
    ca_stats: dict[str, list[dict[str, Any]]] = {}
    for h in ca_heads:
        lbl = _head_label(0, "ca", h)
        w_all = extras["ca_weights"][h]  # [12, B, 172, 128]
        rows = []
        for t in range(loops):
            ca_m = w_all[t].float().mean(dim=0)  # [172, 128]
            q_groups = {
                "B": [(w * 32 + b, w) for w in range(4) for b in range(32)],
                "C0": [(ctrl_slot(w, 0), w) for w in range(4)],
                "C1": [(ctrl_slot(w, 1), w) for w in range(4)],
            }
            entry: dict[str, Any] = {"loop": t}
            for gname, qlist in q_groups.items():
                fm = {fn: 0.0 for fn in fields}
                own_l, prev_l, next_l = 0.0, 0.0, 0.0
                for qi, ql in qlist:
                    vec = ca_m[qi].view(4, 32)
                    by_b = vec.sum(dim=0)
                    by_l = vec.sum(dim=1)
                    for fn, bidx in fields.items():
                        fm[fn] += float(by_b[bidx].sum().item())
                    own_l += float(by_l[ql].item())
                    if ql > 0:
                        prev_l += float(by_l[:ql].sum().item())
                    if ql < 3:
                        next_l += float(by_l[ql + 1 :].sum().item())
                den = float(len(qlist))
                entry[gname] = {
                    "own_lane": own_l / den,
                    "prev_lanes": prev_l / den,
                    "next_lanes": next_l / den,
                    **{fn: fm[fn] / den for fn in fields},
                }
            ca_stats[lbl] = ca_stats.get(lbl, [])
            ca_stats[lbl].append(entry)

    return {"n_probe": int(probe["pc_base"].shape[0]), "sa_attention": sa_stats, "ca_attention": ca_stats}


def run_exp6(
    model: LainVW4Core,
    device: torch.device,
    cal_means: dict[tuple[int, str], torch.Tensor],
    out_dir: Path,
    exp4_data: dict[str, Any] | None = None,
    n_sub: int = 256,
) -> dict[str, Any]:
    print(f"\n=== EXP 6: Deep-Dive on S0.H2 vs Comparison Heads (N={n_sub}/subtask) ===", flush=True)
    t0 = time.perf_counter()

    selected = _select_exp6_heads(exp4_data)
    print("  Selected heads:", [(f"S{s}.{k.upper()}.H{h}", role) for (s, k, h, role) in selected], flush=True)

    # 1. Build granular subtasks
    raw_cells: dict[str, tuple[dict[str, np.ndarray], int]] = {}
    for src, dst in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        for port in (1, 2):
            cname = f"raw_{src}to{dst}_rs{port}"
            raw_cells[cname] = (
                generate_dag_batch(
                    ((src, dst),),
                    n_sub,
                    seed=20260600 + src * 30 + dst * 7 + port,
                    op_mode="mixed_alu",
                    force_port={dst: port},
                ),
                dst,
            )

    indep_ops = {
        op: _gen_indep_op_batch(op, n_sub, seed=20260620 + k)
        for k, op in enumerate(("add", "sub", "xor", "and", "or", "sll", "srl", "sra", "slt"))
    }
    br_taken = _gen_branch_batch(n_sub, seed=20260640, mode="taken", raw_to_branch=False)
    br_nottaken = _gen_branch_batch(n_sub, seed=20260641, mode="not_taken", raw_to_branch=False)
    br_raw_taken = _gen_branch_batch(n_sub, seed=20260642, mode="taken", raw_to_branch=True)
    br_raw_nt = _gen_branch_batch(n_sub, seed=20260643, mode="not_taken", raw_to_branch=True)
    mem_tasks = {
        mn: _gen_mem_batch(n_sub, seed=20260650 + k, mode=mn)
        for k, mn in enumerate(("load_base_indep", "load_base_raw", "store_indep", "store_addr_raw", "store_data_raw"))
    }

    # Loop-by-loop sweep datasets
    loop_tasks = {
        "raw_1hop": _gen_raw_1hop_batch(n_sub, seed=20260661),
        "raw_2_3hop": _gen_raw_2_3hop_batch(n_sub, seed=20260662),
        "carry_heavy_add": _gen_carry_heavy_add_batch(n_sub, seed=20260663),
        "indep_xor": _gen_indep_op_batch("xor", n_sub, seed=20260664),
        "branches_taken": br_taken,
        "elf_quicksort": collect_elf_windows(DEFAULT_ELFS[0], sample_n=n_sub, seed=20260665),
    }

    # Compute baselines once
    raw_base = {k: evaluate_batch_intervened(model, b, device, batch_size=256) for k, (b, _d) in raw_cells.items()}
    op_base = {k: evaluate_batch_intervened(model, b, device, batch_size=256) for k, b in indep_ops.items()}
    br_base = {
        "taken": evaluate_batch_intervened(model, br_taken, device, batch_size=256),
        "not_taken": evaluate_batch_intervened(model, br_nottaken, device, batch_size=256),
        "raw_taken": evaluate_batch_intervened(model, br_raw_taken, device, batch_size=256),
        "raw_not_taken": evaluate_batch_intervened(model, br_raw_nt, device, batch_size=256),
    }
    mem_base = {k: evaluate_batch_intervened(model, b, device, batch_size=256) for k, b in mem_tasks.items()}
    loop_base = {k: evaluate_batch_intervened(model, b, device, batch_size=256) for k, b in loop_tasks.items()}

    # Helper to construct intervention
    def _make_iv(sub: int, kind: str, h: int, mode: str, loop: int | None, n_rows: int, seed_off: int) -> HeadIntervention:
        return HeadIntervention(
            loop=loop,
            sublayer=sub,
            kind=kind,
            head=h,
            mode=mode,
            mean_tensor=cal_means[(sub, kind)][:, h, :, :]
            if (mode == "mean" and loop is None)
            else (cal_means[(sub, kind)][loop, h] if (mode == "mean" and loop is not None) else None),
            perm_idx=torch.from_numpy(make_derangement(n_rows, seed=20260690 + seed_off))
            if mode == "permute"
            else None,
        )

    def _br_metrics(bnp: dict[str, np.ndarray], m: dict[str, np.ndarray], br_lane: int) -> dict[str, float]:
        # Branch condition correctness: commit[br_lane+1] matches ground truth
        cond_ok = (m["pred_commit"][:, br_lane + 1] == bnp["commit"][:, br_lane + 1]).astype(np.float64)
        pc_ok = (m["pred_next_pc"] == bnp["next_pc"]).astype(np.float64)
        # Note: on taken windows lanes 2..3 are squashed (valid=0), so this measures match to ref alu_out
        alu_after_ok = m["lane_alu_ok"][:, 2:].mean(axis=1).astype(np.float64)
        return {
            "cond_acc": float(cond_ok.mean()),
            "next_pc_acc": float(pc_ok.mean()),
            "all_ok": float(m["all_ok"].mean()),
            "lanes2_3_alu_eq_ref": float(alu_after_ok.mean()),
        }

    def _mem_metrics(bnp: dict[str, np.ndarray], m: dict[str, np.ndarray], mem_lane: int, is_store: bool) -> dict[str, float]:
        addr_ok = (m["pred_alu_out"][:, mem_lane] == bnp["alu_out"][:, mem_lane]).astype(np.float64)
        out_m = {"addr_acc": float(addr_ok.mean()), "all_ok": float(m["all_ok"].mean())}
        if is_store:
            mw_ok = (m["pred_mem_wdata"][:, mem_lane] == bnp["mem_wdata"][:, mem_lane]).astype(np.float64)
            out_m["store_data_acc"] = float(mw_ok.mean())
        return out_m

    per_head: dict[str, Any] = {}
    for h_idx, (sub, kind, h, role) in enumerate(selected):
        lbl = _head_label(sub, kind, h)
        h_entry: dict[str, Any] = {"sublayer": sub, "kind": kind, "head": h, "role": role, "modes": {}}

        for mode in ("zero", "mean", "permute"):
            iv = _make_iv(sub, kind, h, mode, None, n_sub, h_idx * 100)

            # A. RAW forwarding cells
            raw_out = {}
            for cname, (bnp, dst) in raw_cells.items():
                bm = raw_base[cname]
                am = evaluate_batch_intervened(model, bnp, device, interventions=[iv], batch_size=256)
                non_dst = [w for w in range(4) if w != dst]
                raw_out[cname] = {
                    "consumer_base_acc": float(bm["lane_alu_ok"][:, dst].mean()),
                    "consumer_abl_acc": float(am["lane_alu_ok"][:, dst].mean()),
                    "consumer_drop_acc": bootstrap_paired_diff(
                        bm["lane_alu_ok"][:, dst], am["lane_alu_ok"][:, dst], n_boot=500, seed=20260700 + h
                    ),
                    "consumer_drop_margin": float(
                        bm["lane_alu_mean_margin"][:, dst].mean() - am["lane_alu_mean_margin"][:, dst].mean()
                    ),
                    "other_lanes_drop_acc": float(
                        bm["lane_alu_ok"][:, non_dst].mean() - am["lane_alu_ok"][:, non_dst].mean()
                    ),
                    "consumer_sb_drop_acc": float(
                        bm["lane_sb_ok"][:, dst].mean() - am["lane_sb_ok"][:, dst].mean()
                    ),
                }

            # B. Independent RV32I ops
            ops_out = {}
            for oname, bnp in indep_ops.items():
                bm = op_base[oname]
                am = evaluate_batch_intervened(model, bnp, device, interventions=[iv], batch_size=256)
                ops_out[oname] = {
                    "base_acc": float(bm["all_ok"].mean()),
                    "abl_acc": float(am["all_ok"].mean()),
                    "drop_acc": bootstrap_paired_diff(bm["all_ok"], am["all_ok"], n_boot=500, seed=20260720 + h),
                    "drop_mean_margin": float(
                        bm["lane_alu_mean_margin"].mean() - am["lane_alu_mean_margin"].mean()
                    ),
                }

            # C. Branches
            br_out = {}
            for bname, bnp, blane in (
                ("taken", br_taken, 0),
                ("not_taken", br_nottaken, 0),
                ("raw_taken", br_raw_taken, 1),
                ("raw_not_taken", br_raw_nt, 1),
            ):
                bm_s = _br_metrics(bnp, br_base[bname], blane)
                am = evaluate_batch_intervened(model, bnp, device, interventions=[iv], batch_size=256)
                am_s = _br_metrics(bnp, am, blane)
                br_out[bname] = {
                    "base": bm_s,
                    "abl": am_s,
                    "drop": {k: float(bm_s[k] - am_s[k]) for k in bm_s},
                }

            # D. Memory
            mem_out = {}
            for mname, bnp in mem_tasks.items():
                mlane = 2 if mname == "load_base_indep" else 1
                is_st = mname.startswith("store")
                bm_s = _mem_metrics(bnp, mem_base[mname], mlane, is_st)
                am = evaluate_batch_intervened(model, bnp, device, interventions=[iv], batch_size=256)
                am_s = _mem_metrics(bnp, am, mlane, is_st)
                mem_out[mname] = {
                    "base": bm_s,
                    "abl": am_s,
                    "drop": {k: float(bm_s[k] - am_s[k]) for k in bm_s},
                }

            h_entry["modes"][mode] = {
                "raw_by_hop_and_port": raw_out,
                "indep_ops": ops_out,
                "branches": br_out,
                "memory": mem_out,
            }

        # Print concise headline for this head
        zm = h_entry["modes"]["zero"]
        mm = h_entry["modes"]["mean"]
        pm = h_entry["modes"]["permute"]
        raw_z = float(np.mean([v["consumer_drop_acc"]["mean_diff"] for v in zm["raw_by_hop_and_port"].values()]))
        raw_m = float(np.mean([v["consumer_drop_acc"]["mean_diff"] for v in mm["raw_by_hop_and_port"].values()]))
        raw_p = float(np.mean([v["consumer_drop_acc"]["mean_diff"] for v in pm["raw_by_hop_and_port"].values()]))
        ops_m = float(np.mean([v["drop_acc"]["mean_diff"] for v in mm["indep_ops"].values()]))
        print(
            f"  [{lbl:10s} | {role:18s}] RAW drop(z/m/p)={raw_z:.3f}/{raw_m:.3f}/{raw_p:.3f} | "
            f"indep_ops(m)={ops_m:.3f} | br_raw_tk_cond(m)={mm['branches']['raw_taken']['drop']['cond_acc']:.3f} | "
            f"st_data_raw(m)={mm['memory']['store_data_raw']['drop']['store_data_acc']:.3f}",
            flush=True,
        )

        # E. Loop-by-loop necessity sweep (for S0.H2 and top comparison heads)
        if role in ("primary_target", "top_other_sa", "top_ca"):
            loops = model.config.num_loops
            single_loop: dict[str, list[dict[str, float]]] = {"zero": [], "mean": [], "permute": []}
            cum_suffix: dict[str, list[dict[str, float]]] = {"mean": [], "zero": []}
            cum_prefix: dict[str, list[dict[str, float]]] = {"mean": [], "zero": []}

            # Fast loop sweeps: cache ONE task prefix at a time to stay well within 8 GiB VRAM
            for tname, bnp in loop_tasks.items():
                bt = numpy_w4_batch_to_torch(bnp, device)
                pref = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
                n_rows = int(bt["pc_base"].shape[0])

                for mode in ("zero", "mean", "permute"):
                    for loop_t in range(loops):
                        iv = _make_iv(sub, kind, h, mode, loop_t, n_rows, h_idx * 1000 + loop_t)
                        if mode == "permute":
                            iv = HeadIntervention(
                                loop=loop_t,
                                sublayer=sub,
                                kind=kind,
                                head=h,
                                mode="permute",
                                perm_idx=iv.perm_idx.to(device),
                            )
                        o_iv, _ = run_w4_intervened(
                            model, interventions=[iv], clean_prefix=pref, start_loop=loop_t, start_sub=sub
                        )
                        am = eval_output_arrays(model, o_iv, bt)
                        if len(single_loop[mode]) <= loop_t:
                            single_loop[mode].append({"loop": loop_t})
                        single_loop[mode][loop_t][tname] = float(
                            loop_base[tname]["all_ok"].mean() - am["all_ok"].mean()
                        )

                for mode in ("zero", "mean"):
                    for k_start in range(loops):  # ablate t >= k_start
                        ivs = [
                            _make_iv(sub, kind, h, mode, lt, n_rows, 0)
                            for lt in range(k_start, loops)
                        ]
                        o_iv, _ = run_w4_intervened(
                            model, interventions=ivs, clean_prefix=pref, start_loop=k_start, start_sub=sub
                        )
                        am = eval_output_arrays(model, o_iv, bt)
                        if len(cum_suffix[mode]) <= k_start:
                            cum_suffix[mode].append({"ablate_t_ge": k_start})
                        cum_suffix[mode][k_start][tname] = float(
                            loop_base[tname]["all_ok"].mean() - am["all_ok"].mean()
                        )

                    for k_end in range(1, loops + 1):  # ablate t < k_end
                        ivs = [
                            _make_iv(sub, kind, h, mode, lt, n_rows, 0)
                            for lt in range(0, k_end)
                        ]
                        o_iv, _ = run_w4_intervened(
                            model, interventions=ivs, clean_prefix=pref, start_loop=0, start_sub=0
                        )
                        am = eval_output_arrays(model, o_iv, bt)
                        idx_k = k_end - 1
                        if len(cum_prefix[mode]) <= idx_k:
                            cum_prefix[mode].append({"ablate_t_lt": k_end})
                        cum_prefix[mode][idx_k][tname] = float(
                            loop_base[tname]["all_ok"].mean() - am["all_ok"].mean()
                        )

                del pref, bt
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            h_entry["loop_sweeps"] = {
                "single_loop_drop_acc": single_loop,
                "cumulative_suffix_t_ge_k_drop_acc": cum_suffix,
                "cumulative_prefix_t_lt_k_drop_acc": cum_prefix,
            }

        per_head[lbl] = h_entry

    # 2. Attention pattern statistics for all selected heads
    sa_list = [(s, h) for (s, k, h, _r) in selected if k == "sa"]
    ca_list = [h for (s, k, h, _r) in selected if k == "ca"]
    attn_stats = _analyze_attention_patterns(model, device, sa_list, ca_list, n_probe=128)

    out = {
        "experiment": "exp6_s0h2_necessity_and_specificity",
        "n_subtask": n_sub,
        "selected_heads": [
            {"label": _head_label(s, k, h), "sublayer": s, "kind": k, "head": h, "role": r}
            for (s, k, h, r) in selected
        ],
        "loop_sweep_baselines": {
            tname: summarize_binary(m["all_ok"]) for tname, m in loop_base.items()
        },
        "heads": per_head,
        "attention_patterns": attn_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _write_json(out_dir / "part1_exp6_s0h2.json", out)
    return out


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Lain-V W=4 Mech Interp Part 1 (Experiments 1-6)")
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default="research/mech_interp/data")
    parser.add_argument("--exps", default="1,2,3,4,5,6")
    parser.add_argument("--n-exp1", type=int, default=512)
    parser.add_argument("--n-exp2", type=int, default=512)
    parser.add_argument("--n-exp3", type=int, default=512)
    parser.add_argument("--n-exp4", type=int, default=512)
    parser.add_argument("--n-exp5-per-subtask", type=int, default=64)
    parser.add_argument("--n-exp6", type=int, default=256)
    args = parser.parse_args()

    wanted = {int(x.strip()) for x in args.exps.split(",") if x.strip()}
    out_dir = Path(args.out_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    t_all = time.perf_counter()
    model, meta = load_frozen_w4(args.ckpt, device)
    print(f"Loaded frozen model on {device}: {json.dumps(meta)}", flush=True)

    cal_means = None
    if wanted & {4, 5, 6}:
        print("Collecting disjoint calibration head activation means (N=512, seed=20260001)...", flush=True)
        cal_means = collect_calibration_head_means(model, device, n_samples=512, seed=20260001, batch_size=128)

    if 1 in wanted:
        run_exp1(model, device, out_dir, n_per_dag=args.n_exp1)
    if 2 in wanted:
        run_exp2(model, device, out_dir, n_per_topo=args.n_exp2)
    if 3 in wanted:
        run_exp3(model, device, out_dir, n_pairs=args.n_exp3)

    exp4_data = None
    if 4 in wanted:
        assert cal_means is not None
        exp4_data = run_exp4(model, device, cal_means, out_dir, n_per_task=args.n_exp4)
    elif (out_dir / "part1_exp4_shared_heads.json").exists():
        exp4_data = json.loads((out_dir / "part1_exp4_shared_heads.json").read_text(encoding="utf-8"))

    if 5 in wanted:
        assert cal_means is not None
        run_exp5(model, device, cal_means, out_dir, n_per_subtask=args.n_exp5_per_subtask)
    if 6 in wanted:
        assert cal_means is not None
        run_exp6(model, device, cal_means, out_dir, exp4_data=exp4_data, n_sub=args.n_exp6)

    print(f"\nALL SELECTED EXPERIMENTS {sorted(wanted)} DONE in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
