"""Reusable mechanistic interpretability utilities for Lain-V Stage 2 (W = 4) Neural CPU.

Provides:
- Frozen checkpoint loader (`load_frozen_w4`) without mutating model weights.
- Exact RV32I instruction encoders & Rust-oracle superscalar window builder (`build_window_batch`).
- Real ELF execution trace collector (`collect_elf_windows`).
- Pure-NumPy statistical utilities (Wilson 95% CI, bootstrap 95% CI, paired difference CI,
  Pearson r, Spearman rho with average-rank ties, OLS linear fit with bootstrap CI).
- Exact functional forward runner (`run_w4_intervened`) supporting:
    * Unrolled half-step / full-loop state collection (25 states: w0 + 24 sublayers)
    * Fast suffix resumption from cached clean states (exact bit-for-bit speedup for
      single-loop head ablations in Exp 5 / Exp 6)
    * Pre-out_proj per-head zero, calibration-mean, and batch-derangement permutation
      interventions at arbitrary `(loop_t, sublayer, kind, head)` coordinates
    * Causal token freezing after a specified loop step (Exp 3b)
    * Selective attention-weight capture without VRAM blowup
- Dataset calibration head-activation mean collector (`collect_calibration_head_means`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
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
    GLOBAL_CTRL_SLOTS,
    LainVW4Config,
    LainVW4Core,
    LainVW4Output,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    N_PC_TOKENS,
    TOTAL_WORK_SLOTS,
    WINDOW_WIDTH,
)
from lainv.model.rope_2d import MultiheadAttention2D
from lainv.soc_w4 import (
    RustWindowSoc,
    compute_w4_exact_match,
    generate_w4_batch,
    numpy_w4_batch_to_torch,
)

DEFAULT_CKPT = "runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt"
DEFAULT_ELFS = (
    "examples/build/quicksort.elf",
    "examples/oi/build/rv32i/p18118_bomb.elf",
)

# ---------------------------------------------------------------------------
# Token index helpers (172 working slots)
# ---------------------------------------------------------------------------


def bit_slot(lane: int, bit: int) -> int:
    return lane * 32 + bit


def lane_bit_slots(lane: int) -> list[int]:
    return list(range(lane * 32, (lane + 1) * 32))


def ctrl_slot(lane: int, ctrl_idx: int) -> int:
    return N_BIT_TOKENS + lane * CTRL_PER_LANE + ctrl_idx


def lane_ctrl_slots(lane: int) -> list[int]:
    return [ctrl_slot(lane, 0), ctrl_slot(lane, 1)]


def pc_slots() -> list[int]:
    off = N_BIT_TOKENS + N_CTRL_TOKENS
    return list(range(off, off + N_PC_TOKENS))


def glob_slots() -> list[int]:
    off = N_BIT_TOKENS + N_CTRL_TOKENS + N_PC_TOKENS
    return list(range(off, off + GLOBAL_CTRL_SLOTS))


# ---------------------------------------------------------------------------
# Frozen model loader
# ---------------------------------------------------------------------------


def load_frozen_w4(
    ckpt_path: str | Path = DEFAULT_CKPT,
    device: str | torch.device = "cuda",
    *,
    use_ema: bool = True,
) -> tuple[LainVW4Core, dict[str, Any]]:
    """Load frozen Lain-V W=4 model in eval() mode with gradients disabled."""
    dev = torch.device(device)
    try:
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = LainVW4Config(**ckpt["model_config"])
    model = LainVW4Core(cfg).to(dev)
    used_key = (
        "ema_state_dict"
        if (use_ema and ckpt.get("ema_state_dict") is not None)
        else "model_state_dict"
    )
    model.load_state_dict(ckpt[used_key])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta = {
        "ckpt_path": str(ckpt_path),
        "state_dict_key": used_key,
        "step": ckpt.get("step"),
        "soup": ckpt.get("soup"),
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "head_dim": cfg.d_model // cfg.n_heads,
        "d_ff": cfg.d_ff,
        "body_layers": cfg.body_layers,
        "num_loops": cfg.num_loops,
        "s0_has_cross_attn": bool(model.sublayers[0].has_cross_attn),
        "s1_has_cross_attn": bool(model.sublayers[1].has_cross_attn)
        if cfg.body_layers > 1
        else False,
        "total_work_slots": TOTAL_WORK_SLOTS,
        "num_params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, meta


# ---------------------------------------------------------------------------
# Exact RV32I encoders & Rust-oracle W=4 window evaluator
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
    u = imm & 0x1FFE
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


def enc_u(imm_hi20: int, rd: int, op: int) -> int:
    return ((imm_hi20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F)


def enc_j(imm: int, rd: int) -> int:
    u = imm & 0x1FFFFE
    b20 = (u >> 20) & 1
    b10_1 = (u >> 1) & 0x3FF
    b11 = (u >> 11) & 1
    b19_12 = (u >> 12) & 0xFF
    return (
        (b20 << 31)
        | (b10_1 << 21)
        | (b11 << 20)
        | (b19_12 << 12)
        | ((rd & 0x1F) << 7)
        | 0x6F
    )


# Convenience instruction builders
def enc_add(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x0, rd)


def enc_sub(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x20, rs2, rs1, 0x0, rd)


def enc_sll(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x1, rd)


def enc_slt(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x2, rd)


def enc_sltu(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x3, rd)


def enc_xor(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x4, rd)


def enc_srl(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x5, rd)


def enc_sra(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x20, rs2, rs1, 0x5, rd)


def enc_or(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x6, rd)


def enc_and(rd: int, rs1: int, rs2: int) -> int:
    return enc_r(0x00, rs2, rs1, 0x7, rd)


def enc_addi(rd: int, rs1: int, imm: int) -> int:
    return enc_i(imm, rs1, 0x0, rd, 0x13)


def enc_xori(rd: int, rs1: int, imm: int) -> int:
    return enc_i(imm, rs1, 0x4, rd, 0x13)


def enc_ori(rd: int, rs1: int, imm: int) -> int:
    return enc_i(imm, rs1, 0x6, rd, 0x13)


def enc_andi(rd: int, rs1: int, imm: int) -> int:
    return enc_i(imm, rs1, 0x7, rd, 0x13)


def enc_slli(rd: int, rs1: int, shamt: int) -> int:
    return enc_i(shamt & 0x1F, rs1, 0x1, rd, 0x13)


def enc_srli(rd: int, rs1: int, shamt: int) -> int:
    return enc_i(shamt & 0x1F, rs1, 0x5, rd, 0x13)


def enc_srai(rd: int, rs1: int, shamt: int) -> int:
    return enc_i(0x400 | (shamt & 0x1F), rs1, 0x5, rd, 0x13)


def enc_lw(rd: int, rs1: int, imm: int) -> int:
    return enc_i(imm, rs1, 0x2, rd, 0x03)


def enc_lh(rd: int, rs1: int, imm: int) -> int:
    return enc_i(imm, rs1, 0x1, rd, 0x03)


def enc_lb(rd: int, rs1: int, imm: int) -> int:
    return enc_i(imm, rs1, 0x0, rd, 0x03)


def enc_sw(rs2: int, rs1: int, imm: int) -> int:
    return enc_s(imm, rs2, rs1, 0x2)


def enc_sh(rs2: int, rs1: int, imm: int) -> int:
    return enc_s(imm, rs2, rs1, 0x1)


def enc_sb(rs2: int, rs1: int, imm: int) -> int:
    return enc_s(imm, rs2, rs1, 0x0)


def enc_beq(rs1: int, rs2: int, imm: int) -> int:
    return enc_b(imm, rs2, rs1, 0x0)


def enc_bne(rs1: int, rs2: int, imm: int) -> int:
    return enc_b(imm, rs2, rs1, 0x1)


def enc_blt(rs1: int, rs2: int, imm: int) -> int:
    return enc_b(imm, rs2, rs1, 0x4)


def enc_bge(rs1: int, rs2: int, imm: int) -> int:
    return enc_b(imm, rs2, rs1, 0x5)


def enc_bltu(rs1: int, rs2: int, imm: int) -> int:
    return enc_b(imm, rs2, rs1, 0x6)


def enc_bgeu(rs1: int, rs2: int, imm: int) -> int:
    return enc_b(imm, rs2, rs1, 0x7)


def enc_nop() -> int:
    return enc_addi(0, 0, 0)


_READS_RS1_OPS = frozenset((0x67, 0x63, 0x03, 0x23, 0x13, 0x33))
_READS_RS2_OPS = frozenset((0x63, 0x23, 0x33))


def step_window_oracle(
    pc_base: int,
    insts: Sequence[int],
    rs1_vals: Sequence[int],
    rs2_vals: Sequence[int],
) -> tuple[
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
    int,
    int,
    list[int],
    list[int],
    list[int],
    list[int],
    list[int],
]:
    """Exact Python mirror of Rust `step_rv32i_window` backed by `_soc.step_rv32i_fast`."""
    alu_out = [0, 0, 0, 0]
    mem_wdata = [0, 0, 0, 0]
    commit = [0, 0, 0, 0]
    rd_we_arr = [0, 0, 0, 0]
    mem_op_arr = [0, 0, 0, 0]
    alu_out_valid = [0, 0, 0, 0]
    mem_wdata_valid = [0, 0, 0, 0]
    op_kinds = [0, 0, 0, 0]
    fwd_rs1 = [0, 0, 0, 0]
    fwd_rs2 = [0, 0, 0, 0]
    win_next_pc = 0
    win_halt = 0

    fwd: dict[int, tuple[int, int]] = {}
    step_fast = _soc.step_rv32i_fast

    for w in range(WINDOW_WIDTH):
        inst = int(insts[w]) & 0xFFFFFFFF
        pc_w = (int(pc_base) + 4 * w) & 0xFFFFFFFF
        r1_idx = (inst >> 15) & 0x1F
        r2_idx = (inst >> 20) & 0x1F

        r1_fwd = fwd.get(r1_idx) if r1_idx != 0 else None
        r2_fwd = fwd.get(r2_idx) if r2_idx != 0 else None

        rs1_eff = 0 if r1_idx == 0 else (r1_fwd[0] if r1_fwd is not None else (int(rs1_vals[w]) & 0xFFFFFFFF))
        rs2_eff = 0 if r2_idx == 0 else (r2_fwd[0] if r2_fwd is not None else (int(rs2_vals[w]) & 0xFFFFFFFF))

        opcode = inst & 0x7F
        fwd_rs1[w] = r1_fwd[1] if (opcode in _READS_RS1_OPS and r1_fwd is not None) else 0
        fwd_rs2[w] = r2_fwd[1] if (opcode in _READS_RS2_OPS and r2_fwd is not None) else 0

        (
            op_kind,
            rd_val,
            next_pc,
            mem_addr,
            mw_val,
            rd_idx,
            rd_we,
            mem_op,
            branch_taken,
            halt,
            rd_val_valid,
            mem_addr_valid,
            mw_valid,
        ) = step_fast(inst, pc_w, rs1_eff, rs2_eff)

        commit[w] = 1
        rd_we_arr[w] = 1 if rd_we else 0
        mem_op_arr[w] = int(mem_op)
        op_kinds[w] = int(op_kind)

        if mem_addr_valid:
            alu_out[w] = int(mem_addr) & 0xFFFFFFFF
            alu_out_valid[w] = 1
        elif rd_val_valid:
            alu_out[w] = int(rd_val) & 0xFFFFFFFF
            alu_out_valid[w] = 1

        if mw_valid:
            mem_wdata[w] = int(mw_val) & 0xFFFFFFFF
            mem_wdata_valid[w] = 1

        win_next_pc = int(next_pc) & 0xFFFFFFFF

        if halt:
            win_halt = 1
            break
        if branch_taken:
            break
        if 1 <= int(mem_op) <= 5:  # MemOp::is_load()
            break
        if rd_we and rd_idx != 0:
            fwd[int(rd_idx)] = (int(rd_val) & 0xFFFFFFFF, w + 1)

    return (
        alu_out,
        mem_wdata,
        commit,
        rd_we_arr,
        mem_op_arr,
        win_next_pc,
        win_halt,
        alu_out_valid,
        mem_wdata_valid,
        op_kinds,
        fwd_rs1,
        fwd_rs2,
    )


def build_window_batch(
    pc_base: np.ndarray,
    insts: np.ndarray,
    rs1_vals: np.ndarray,
    rs2_vals: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact RV32I W=4 ground truth for an arbitrary batch of windows via Rust oracle."""
    pc_u32 = np.asarray(pc_base, dtype=np.uint32).reshape(-1)
    inst_u32 = np.asarray(insts, dtype=np.uint32).reshape(-1, WINDOW_WIDTH)
    r1_u32 = np.asarray(rs1_vals, dtype=np.uint32).reshape(-1, WINDOW_WIDTH)
    r2_u32 = np.asarray(rs2_vals, dtype=np.uint32).reshape(-1, WINDOW_WIDTH)
    n = pc_u32.shape[0]

    alu_out = np.zeros((n, WINDOW_WIDTH), dtype=np.uint32)
    mem_wdata = np.zeros((n, WINDOW_WIDTH), dtype=np.uint32)
    commit = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)
    rd_we = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)
    mem_op = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)
    next_pc = np.zeros((n,), dtype=np.uint32)
    halt = np.zeros((n,), dtype=np.uint8)
    alu_out_valid = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)
    mem_wdata_valid = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)
    op_kinds = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)
    fwd_rs1 = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)
    fwd_rs2 = np.zeros((n, WINDOW_WIDTH), dtype=np.uint8)

    pc_list = pc_u32.tolist()
    inst_list = inst_u32.tolist()
    r1_list = r1_u32.tolist()
    r2_list = r2_u32.tolist()

    for i in range(n):
        res = step_window_oracle(pc_list[i], inst_list[i], r1_list[i], r2_list[i])
        alu_out[i] = res[0]
        mem_wdata[i] = res[1]
        commit[i] = res[2]
        rd_we[i] = res[3]
        mem_op[i] = res[4]
        next_pc[i] = res[5]
        halt[i] = res[6]
        alu_out_valid[i] = res[7]
        mem_wdata_valid[i] = res[8]
        op_kinds[i] = res[9]
        fwd_rs1[i] = res[10]
        fwd_rs2[i] = res[11]

    return {
        "pc_base": pc_u32.copy(),
        "insts": inst_u32.copy(),
        "rs1_vals": r1_u32.copy(),
        "rs2_vals": r2_u32.copy(),
        "alu_out": alu_out,
        "mem_wdata": mem_wdata,
        "commit": commit,
        "rd_we": rd_we,
        "mem_op": mem_op,
        "next_pc": next_pc,
        "halt": halt,
        "alu_out_valid": alu_out_valid,
        "mem_wdata_valid": mem_wdata_valid,
        "op_kinds": op_kinds,
        "fwd_rs1": fwd_rs1,
        "fwd_rs2": fwd_rs2,
    }


def slice_batch(batch: dict[str, np.ndarray], idx: np.ndarray | slice) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in batch.items()}


def concat_batches(batches: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = [k for k in batches[0].keys() if all(k in b for b in batches)]
    return {k: np.concatenate([b[k] for b in batches], axis=0) for k in keys}


def collect_elf_windows(
    elf_path: str | Path,
    *,
    max_windows: int = 100_000,
    sample_n: int | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Collect real RV32I ELF execution windows from the Rust reference oracle."""
    soc = RustWindowSoc()
    soc.load_elf_file(elf_path)
    _outcome, tr = soc.run_reference_window(max_windows=max_windows, record_trace=True)
    n_total = len(tr)
    pc_base = np.array([w["pc_base"] for w in tr], dtype=np.uint32)
    insts = np.array([w["insts"] for w in tr], dtype=np.uint32)
    rs1_vals = np.zeros((n_total, WINDOW_WIDTH), dtype=np.uint32)
    rs2_vals = np.zeros((n_total, WINDOW_WIDTH), dtype=np.uint32)
    prev_regs = [0] * 32
    for i, w in enumerate(tr):
        ins = w["insts"]
        for lane in range(WINDOW_WIDTH):
            r1 = (ins[lane] >> 15) & 31
            r2 = (ins[lane] >> 20) & 31
            rs1_vals[i, lane] = prev_regs[r1] if r1 else 0
            rs2_vals[i, lane] = prev_regs[r2] if r2 else 0
        prev_regs = w["regs_after"]

    if sample_n is not None and sample_n < n_total:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_total, size=sample_n, replace=False))
        pc_base = pc_base[idx]
        insts = insts[idx]
        rs1_vals = rs1_vals[idx]
        rs2_vals = rs2_vals[idx]

    return build_window_batch(pc_base, insts, rs1_vals, rs2_vals)


# ---------------------------------------------------------------------------
# Pure-NumPy statistics & confidence intervals
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def summarize_binary(arr: np.ndarray) -> dict[str, Any]:
    """Summarize binary 0/1 array with exact count, rate, and Wilson 95% CI."""
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    n = int(a.size)
    k = int(np.round(a.sum()))
    lo, hi = wilson_ci(k, n)
    return {
        "n": n,
        "k": k,
        "rate": float(k / n) if n > 0 else float("nan"),
        "ci95": [float(lo), float(hi)],
    }


def bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Percentile bootstrap 95% CI for a 1-D array."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "ci95": [None, None]}
    point = float(stat_fn(v))
    if n == 1:
        return {
            "n": 1,
            "mean": float(v[0]),
            "std": 0.0,
            "median": float(v[0]),
            "min": float(v[0]),
            "ci95": [point, point],
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = v[idx]
    if stat_fn is np.mean:
        stats = samples.mean(axis=1)
    elif stat_fn is np.median:
        stats = np.median(samples, axis=1)
    else:
        stats = np.array([stat_fn(row) for row in samples], dtype=np.float64)
    lo, hi = np.quantile(stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "n": n,
        "estimate": point,
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "ci95": [float(lo), float(hi)],
    }


def bootstrap_paired_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired difference (a - b) mean & bootstrap 95% CI."""
    da = np.asarray(a, dtype=np.float64).reshape(-1)
    db = np.asarray(b, dtype=np.float64).reshape(-1)
    assert da.shape == db.shape, f"Shape mismatch: {da.shape} vs {db.shape}"
    mask = np.isfinite(da) & np.isfinite(db)
    diff = da[mask] - db[mask]
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "mean_diff": None, "ci95": [None, None]}
    mean_d = float(diff.mean())
    if n == 1 or float(diff.std()) == 0.0:
        return {"n": n, "mean_diff": mean_d, "ci95": [mean_d, mean_d]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"n": n, "mean_diff": mean_d, "ci95": [float(lo), float(hi)]}


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks handling ties identically to scipy.stats.rankdata."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    dx = x - x.mean()
    dy = y - y.mean()
    denom = math.sqrt(float(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom == 0.0:
        return 0.0
    return float(np.dot(dx, dy) / denom)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_r(_average_ranks(x), _average_ranks(y))


def ols_slope_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    mx = float(x.mean())
    my = float(y.mean())
    dx = x - mx
    dy = y - my
    sxx = float(np.dot(dx, dx))
    if sxx == 0.0:
        return (0.0, my, 0.0)
    slope = float(np.dot(dx, dy) / sxx)
    intercept = my - slope * mx
    r = pearson_r(x, y)
    return (slope, intercept, r * r)


def bootstrap_correlation_and_slope(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute Pearson r, Spearman rho, OLS slope/intercept/R^2 with bootstrap 95% CIs."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = int(xa.size)
    r_pt = pearson_r(xa, ya)
    rho_pt = spearman_rho(xa, ya)
    slope_pt, intercept_pt, r2_pt = ols_slope_intercept(xa, ya)

    rng = np.random.default_rng(seed)
    rs = np.empty(n_boot, dtype=np.float64)
    rhos = np.empty(n_boot, dtype=np.float64)
    slopes = np.empty(n_boot, dtype=np.float64)
    intercepts = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = xa[idx], ya[idx]
        rs[b] = pearson_r(xb, yb)
        rhos[b] = spearman_rho(xb, yb)
        sl, ic, _ = ols_slope_intercept(xb, yb)
        slopes[b] = sl
        intercepts[b] = ic

    q = [alpha / 2.0, 1.0 - alpha / 2.0]
    return {
        "n": n,
        "pearson_r": r_pt,
        "pearson_r_ci95": [float(v) for v in np.quantile(rs, q)],
        "spearman_rho": rho_pt,
        "spearman_rho_ci95": [float(v) for v in np.quantile(rhos, q)],
        "linear_slope": slope_pt,
        "linear_slope_ci95": [float(v) for v in np.quantile(slopes, q)],
        "linear_intercept": intercept_pt,
        "linear_intercept_ci95": [float(v) for v in np.quantile(intercepts, q)],
        "r_squared": r2_pt,
    }


# ---------------------------------------------------------------------------
# Functional intervention & inspection runner for LainVW4Core
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadIntervention:
    """Pre-out_proj head-level intervention specification.

    `loop`: int in 0..11 for a single time-shared position, or None for ALL loops.
    `sublayer`: 0 (S0) or 1 (S1).
    `kind`: "sa" or "ca" (note: only S0 has "ca").
    `head`: int in 0..7.
    `mode`: "zero", "mean", or "permute".
    `mean_tensor`: required for mode="mean"; shape [12, 172, 32] or [172, 32].
    `perm_idx`: required for mode="permute"; shape [B] long tensor (derangement).
    """

    loop: int | None
    sublayer: int
    kind: str
    head: int
    mode: str
    mean_tensor: torch.Tensor | None = None
    perm_idx: torch.Tensor | None = None


def make_derangement(n: int, seed: int) -> np.ndarray:
    """Fixed-seed random derangement of 0..n-1 with perm[i] != i for all i."""
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for _ in range(100):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p.astype(np.int64)
    # Deterministic fallback: cyclic shift by random non-zero offset
    shift = int(rng.integers(1, n))
    return ((np.arange(n) + shift) % n).astype(np.int64)


def _mha_forward_intervened(
    mha: MultiheadAttention2D,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
    *,
    precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    need_weights: bool = False,
    interventions: list[HeadIntervention] | None = None,
    loop_idx: int = 0,
    return_ctx: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact mirror of MultiheadAttention2D.forward with optional pre-out_proj head interventions."""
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

    if interventions:
        ctx = ctx.clone()
        for iv in interventions:
            h = iv.head
            if iv.mode == "zero":
                ctx[:, h, :, :] = 0.0
            elif iv.mode == "mean":
                assert iv.mean_tensor is not None
                mt = iv.mean_tensor
                if mt.ndim == 3:  # [12, L_q, head_dim]
                    repl = mt[loop_idx]
                else:
                    repl = mt
                ctx[:, h, :, :] = repl.to(device=ctx.device, dtype=ctx.dtype).unsqueeze(0)
            elif iv.mode == "permute":
                assert iv.perm_idx is not None
                ctx[:, h, :, :] = ctx[iv.perm_idx, h, :, :]
            else:
                raise ValueError(f"Unknown intervention mode: {iv.mode}")

    out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, mha.d_model)
    return mha.out_proj(out), weights, raw_ctx


@dataclass
class PreparedCleanPrefix:
    """Cached clean forward prefix for exact fast resumption at any (loop, sublayer)."""

    w0_reinj: torch.Tensor  # [B, 172, D]
    loop_embs: torch.Tensor  # [T, D]
    precomputed_ca_kv: tuple[torch.Tensor, torch.Tensor]
    # states[0] = w0, states[2*t + 1] = after S0(t), states[2*t + 2] = after S1(t)
    states: list[torch.Tensor]
    clean_out: LainVW4Output


@torch.no_grad()
def prepare_clean_prefix(
    model: LainVW4Core,
    pc_base: torch.Tensor,
    insts: torch.Tensor,
    rs1_vals: torch.Tensor,
    rs2_vals: torch.Tensor,
    *,
    num_loops: int | None = None,
) -> PreparedCleanPrefix:
    """Run clean forward once and cache all 25 intermediate states + hoisted CA KV."""
    bsz = pc_base.shape[0]
    shifts = model._bit_shifts
    lanes = model._lane_ids
    loops = model.config.num_loops if num_loops is None else num_loops

    inst_mem = model.encode_instructions(insts)
    ca_layer = model.sublayers[0].cross_attn
    assert ca_layer is not None
    precomputed_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

    pc_lanes = (pc_base.unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & 0xFFFFFFFF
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
    w = w0
    w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
    loop_embs = model.loop_step_emb(model._loop_ids[:loops])

    states = [w]
    for step_idx in range(loops):
        if step_idx > 0:
            w = w + w0_reinj
        w = w + loop_embs[step_idx].view(1, 1, -1)
        for sub_idx, sublayer in enumerate(model.sublayers):
            w, _, _ = sublayer(
                w,
                None,
                precomputed_ca_kv=precomputed_ca_kv if sub_idx == 0 else None,
                need_weights=False,
            )
            states.append(w)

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
    return PreparedCleanPrefix(
        w0_reinj=w0_reinj,
        loop_embs=loop_embs,
        precomputed_ca_kv=precomputed_ca_kv,
        states=states,
        clean_out=out,
    )


@torch.no_grad()
def run_w4_intervened(
    model: LainVW4Core,
    pc_base: torch.Tensor | None = None,
    insts: torch.Tensor | None = None,
    rs1_vals: torch.Tensor | None = None,
    rs2_vals: torch.Tensor | None = None,
    *,
    num_loops: int | None = None,
    interventions: Sequence[HeadIntervention] | None = None,
    freeze_after_loop: int | None = None,
    freeze_token_idx: Sequence[int] | None = None,
    return_states: bool = False,
    return_sa_weights_for: Sequence[tuple[int, int]] | None = None,
    return_ca_weights_for: Sequence[int] | None = None,
    clean_prefix: PreparedCleanPrefix | None = None,
    start_loop: int = 0,
    start_sub: int = 0,
) -> tuple[LainVW4Output, dict[str, Any]]:
    """Run LainVW4Core with optional head interventions, token freezing, or fast suffix resumption.

    `freeze_after_loop` is 1-indexed (e.g. `4` captures `freeze_token_idx` right after loop 4's S1,
    and clamps those tokens to the snapshot at every subsequent step through loop `num_loops`).
    `return_sa_weights_for`: list of `(sub_idx, head_idx)` to collect `[T, B, 172, 172]` weights.
    `return_ca_weights_for`: list of `head_idx` (in S0) to collect `[T, B, 172, 128]` weights.
    """
    loops = model.config.num_loops if num_loops is None else num_loops

    # Organize head interventions by (sub_idx, kind)
    iv_by_mod: dict[tuple[int, str], list[HeadIntervention]] = {}
    if interventions:
        for iv in interventions:
            iv_by_mod.setdefault((iv.sublayer, iv.kind), []).append(iv)

    sa_capture = set(return_sa_weights_for) if return_sa_weights_for else set()
    ca_capture = set(return_ca_weights_for) if return_ca_weights_for else set()
    need_sa_sub = {s for (s, _h) in sa_capture}
    need_ca = len(ca_capture) > 0

    if clean_prefix is not None:
        w0_reinj = clean_prefix.w0_reinj
        loop_embs = clean_prefix.loop_embs
        precomputed_ca_kv = clean_prefix.precomputed_ca_kv
        state_idx = start_loop * len(model.sublayers) + start_sub
        w = clean_prefix.states[state_idx]
        states: list[torch.Tensor] | None = (
            list(clean_prefix.states[: state_idx + 1]) if return_states else None
        )
    else:
        assert pc_base is not None and insts is not None and rs1_vals is not None and rs2_vals is not None
        assert start_loop == 0 and start_sub == 0
        bsz = pc_base.shape[0]
        shifts = model._bit_shifts
        lanes = model._lane_ids

        inst_mem = model.encode_instructions(insts)
        ca_layer = model.sublayers[0].cross_attn
        assert ca_layer is not None
        precomputed_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

        pc_lanes = (pc_base.unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & 0xFFFFFFFF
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
        w = w0
        w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])
        states = [w] if return_states else None

    sa_collected: dict[tuple[int, int], list[torch.Tensor]] = {k: [] for k in sa_capture}
    ca_collected: dict[int, list[torch.Tensor]] = {h: [] for h in ca_capture}

    freeze_idx_list = list(freeze_token_idx) if freeze_token_idx is not None else None
    frozen_snap: torch.Tensor | None = None

    for step_idx in range(start_loop, loops):
        sub_begin = start_sub if step_idx == start_loop else 0
        if sub_begin == 0:
            if step_idx > 0:
                w = w + w0_reinj
            w = w + loop_embs[step_idx].view(1, 1, -1)
            if frozen_snap is not None and freeze_idx_list is not None:
                w = w.clone()
                w[:, freeze_idx_list, :] = frozen_snap

        for sub_idx in range(sub_begin, len(model.sublayers)):
            sublayer = model.sublayers[sub_idx]
            if sublayer.cross_attn is not None and sublayer.norm_ca is not None:
                active_ca = [
                    iv
                    for iv in iv_by_mod.get((sub_idx, "ca"), [])
                    if iv.loop is None or iv.loop == step_idx
                ]
                ca_out, ca_w, _ = _mha_forward_intervened(
                    sublayer.cross_attn,
                    sublayer.norm_ca(w),
                    None,
                    None,
                    precomputed_kv=precomputed_ca_kv,
                    need_weights=need_ca,
                    interventions=active_ca or None,
                    loop_idx=step_idx,
                )
                w = w + ca_out
                if need_ca and ca_w is not None:
                    for h in ca_capture:
                        ca_collected[h].append(ca_w[:, h, :, :].detach())

            active_sa = [
                iv
                for iv in iv_by_mod.get((sub_idx, "sa"), [])
                if iv.loop is None or iv.loop == step_idx
            ]
            h_sa = sublayer.norm_sa(w)
            sa_out, sa_w, _ = _mha_forward_intervened(
                sublayer.self_attn,
                h_sa,
                h_sa,
                h_sa,
                need_weights=(sub_idx in need_sa_sub),
                interventions=active_sa or None,
                loop_idx=step_idx,
            )
            w = w + sa_out
            w = w + sublayer.ffn(sublayer.norm_ffn(w))

            if frozen_snap is not None and freeze_idx_list is not None:
                w = w.clone()
                w[:, freeze_idx_list, :] = frozen_snap

            if sa_w is not None:
                for (s, h) in sa_capture:
                    if s == sub_idx:
                        sa_collected[(s, h)].append(sa_w[:, h, :, :].detach())
            if states is not None:
                states.append(w)

        if (
            freeze_after_loop is not None
            and freeze_idx_list is not None
            and (step_idx + 1) == freeze_after_loop
        ):
            frozen_snap = w[:, freeze_idx_list, :].detach().clone()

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
    extras: dict[str, Any] = {}
    if states is not None:
        extras["states"] = states
    if sa_capture:
        extras["sa_weights"] = {k: torch.stack(v, dim=0) for k, v in sa_collected.items()}
    if ca_capture:
        extras["ca_weights"] = {h: torch.stack(v, dim=0) for h, v in ca_collected.items()}
    return out, extras


@torch.no_grad()
def collect_calibration_head_means(
    model: LainVW4Core,
    device: torch.device,
    *,
    n_samples: int = 512,
    seed: int = 20260001,
    batch_size: int = 128,
) -> dict[tuple[int, str], torch.Tensor]:
    """Compute exact per-(loop, head, token, head_dim) pre-out_proj activation means.

    Returns dict mapping `(sublayer_idx, kind)` -> tensor of shape `[12, 8, 172, 32]` on `device`:
      - `(0, "ca")`: S0 Cross-Attention head means
      - `(0, "sa")`: S0 Self-Attention head means
      - `(1, "sa")`: S1 Self-Attention head means
    """
    raw = generate_w4_batch(n_samples, seed=seed, balanced_scenarios=True)
    loops = model.config.num_loops
    n_heads = model.config.n_heads
    head_dim = model.config.d_model // n_heads

    accum: dict[tuple[int, str], torch.Tensor] = {
        (0, "ca"): torch.zeros((loops, n_heads, TOTAL_WORK_SLOTS, head_dim), dtype=torch.float64, device=device),
        (0, "sa"): torch.zeros((loops, n_heads, TOTAL_WORK_SLOTS, head_dim), dtype=torch.float64, device=device),
        (1, "sa"): torch.zeros((loops, n_heads, TOTAL_WORK_SLOTS, head_dim), dtype=torch.float64, device=device),
    }

    total = 0
    for s in range(0, n_samples, batch_size):
        e = min(s + batch_size, n_samples)
        bt = numpy_w4_batch_to_torch(slice_batch(raw, slice(s, e)), device)
        bsz = e - s
        total += bsz

        shifts = model._bit_shifts
        lanes = model._lane_ids
        inst_mem = model.encode_instructions(bt["insts"])
        ca_layer = model.sublayers[0].cross_attn
        assert ca_layer is not None
        precomputed_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

        pc_lanes = (bt["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & 0xFFFFFFFF
        bit_state = (
            ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
            | (((bt["rs1_vals"].unsqueeze(-1) >> shifts) & 1).long() << 1)
            | (((bt["rs2_vals"].unsqueeze(-1) >> shifts) & 1).long() << 2)
        )
        w_bits = (
            model.bit_state_emb(bit_state)
            + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
            + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
        ).reshape(bsz, N_BIT_TOKENS, model.config.d_model)
        w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(
            bsz, N_CTRL_TOKENS, model.config.d_model
        )
        w_pc = model.pc_bit_emb(((bt["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(
            shifts
        ).unsqueeze(0)
        w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
        w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
        w = w0
        w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])

        for step_idx in range(loops):
            if step_idx > 0:
                w = w + w0_reinj
            w = w + loop_embs[step_idx].view(1, 1, -1)
            for sub_idx, sublayer in enumerate(model.sublayers):
                if sublayer.cross_attn is not None and sublayer.norm_ca is not None:
                    ca_out, _, ca_ctx = _mha_forward_intervened(
                        sublayer.cross_attn,
                        sublayer.norm_ca(w),
                        precomputed_kv=precomputed_ca_kv,
                        return_ctx=True,
                    )
                    assert ca_ctx is not None
                    accum[(sub_idx, "ca")][step_idx] += ca_ctx.double().sum(dim=0)
                    w = w + ca_out
                h_sa = sublayer.norm_sa(w)
                sa_out, _, sa_ctx = _mha_forward_intervened(
                    sublayer.self_attn,
                    h_sa,
                    h_sa,
                    h_sa,
                    return_ctx=True,
                )
                assert sa_ctx is not None
                accum[(sub_idx, "sa")][step_idx] += sa_ctx.double().sum(dim=0)
                w = w + sa_out
                w = w + sublayer.ffn(sublayer.norm_ffn(w))

    return {k: (v / float(total)).float() for k, v in accum.items()}


# ---------------------------------------------------------------------------
# Batched evaluation metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_output_arrays(
    model: LainVW4Core,
    out: LainVW4Output,
    targets: dict[str, torch.Tensor],
) -> dict[str, np.ndarray]:
    """Compute per-sample and per-lane accuracy & signed margin arrays (NumPy)."""
    shifts = model._bit_shifts
    preds = model.decode_predictions(out)
    em = compute_w4_exact_match(preds, targets)

    t_alu_bits = ((targets["alu_out"].unsqueeze(-1) >> shifts) & 1).long()  # [B, 4, 32]
    p_alu_bits = (out.alu_out_logits > 0).long()
    signed_alu_margins = out.alu_out_logits.float() * (t_alu_bits.float() * 2.0 - 1.0)  # [B, 4, 32]

    lane_alu_ok = (preds["alu_out"] == targets["alu_out"]).cpu().numpy().astype(np.uint8)
    lane_alu_bit_acc = (p_alu_bits == t_alu_bits).float().mean(dim=-1).cpu().numpy()
    lane_alu_min_margin = signed_alu_margins.amin(dim=-1).cpu().numpy()
    lane_alu_mean_margin = signed_alu_margins.mean(dim=-1).cpu().numpy()

    win_min_margin = model.compute_per_sample_min_margin(out, targets).cpu().numpy()

    fwd1_pred = out.fwd_rs1_logits.argmax(dim=-1)
    fwd2_pred = out.fwd_rs2_logits.argmax(dim=-1)
    sb_ok = None
    if "fwd_rs1" in targets and "fwd_rs2" in targets:
        sb_ok = (
            ((fwd1_pred == targets["fwd_rs1"]) & (fwd2_pred == targets["fwd_rs2"]))
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

    res = {
        "all_ok": em["all_ok"].cpu().numpy().astype(np.uint8),
        "pc_ok": em["pc_ok"].cpu().numpy().astype(np.uint8),
        "alu_ok": em["alu_ok"].cpu().numpy().astype(np.uint8),
        "mw_ok": em["mw_ok"].cpu().numpy().astype(np.uint8),
        "ctrl_ok": em["ctrl_ok"].cpu().numpy().astype(np.uint8),
        "window_min_margin": win_min_margin,
        "lane_alu_ok": lane_alu_ok,
        "lane_alu_bit_acc": lane_alu_bit_acc,
        "lane_alu_min_margin": lane_alu_min_margin,
        "lane_alu_mean_margin": lane_alu_mean_margin,
        "pred_alu_out": preds["alu_out"].cpu().numpy().astype(np.uint32),
        "pred_mem_wdata": preds["mem_wdata"].cpu().numpy().astype(np.uint32),
        "pred_commit": preds["commit"].cpu().numpy().astype(np.uint8),
        "pred_next_pc": preds["next_pc"].cpu().numpy().astype(np.uint32),
        "pred_fwd_rs1": fwd1_pred.cpu().numpy().astype(np.uint8),
        "pred_fwd_rs2": fwd2_pred.cpu().numpy().astype(np.uint8),
    }
    if sb_ok is not None:
        res["lane_sb_ok"] = sb_ok
    return res


@torch.no_grad()
def evaluate_batch_intervened(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    interventions: Sequence[HeadIntervention] | None = None,
    batch_size: int = 256,
    num_loops: int | None = None,
    freeze_after_loop: int | None = None,
    freeze_token_idx: Sequence[int] | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, np.ndarray]:
    """Mini-batched evaluation returning concatenated per-sample metric arrays."""
    n = int(batch_np["pc_base"].shape[0])
    chunks: list[dict[str, np.ndarray]] = []
    use_amp = amp_dtype is not None and device.type == "cuda"

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        sub_np = slice_batch(batch_np, slice(s, e))
        bt = numpy_w4_batch_to_torch(sub_np, device)

        # Slice perm_idx if any intervention uses per-batch permutation
        local_ivs: list[HeadIntervention] | None = None
        if interventions:
            local_ivs = []
            for iv in interventions:
                if iv.mode == "permute":
                    # Build a fresh deterministic derangement for this mini-batch slice
                    # derived from iv.perm_idx[0] as seed offset if global size differs
                    if iv.perm_idx is not None and iv.perm_idx.shape[0] == (e - s):
                        p = iv.perm_idx.to(device)
                    else:
                        seed_off = int(iv.perm_idx[0].item()) if iv.perm_idx is not None else 0
                        p = torch.from_numpy(make_derangement(e - s, seed=100003 + s + seed_off)).to(device)
                    local_ivs.append(
                        HeadIntervention(
                            loop=iv.loop,
                            sublayer=iv.sublayer,
                            kind=iv.kind,
                            head=iv.head,
                            mode="permute",
                            perm_idx=p,
                        )
                    )
                else:
                    local_ivs.append(iv)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out, _ = run_w4_intervened(
                    model,
                    bt["pc_base"],
                    bt["insts"],
                    bt["rs1_vals"],
                    bt["rs2_vals"],
                    num_loops=num_loops,
                    interventions=local_ivs,
                    freeze_after_loop=freeze_after_loop,
                    freeze_token_idx=freeze_token_idx,
                )
        else:
            out, _ = run_w4_intervened(
                model,
                bt["pc_base"],
                bt["insts"],
                bt["rs1_vals"],
                bt["rs2_vals"],
                num_loops=num_loops,
                interventions=local_ivs,
                freeze_after_loop=freeze_after_loop,
                freeze_token_idx=freeze_token_idx,
            )
        chunks.append(eval_output_arrays(model, out, bt))

    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}


# ---------------------------------------------------------------------------
# Self-test for oracle & functional forward equivalence
# ---------------------------------------------------------------------------


def self_test(device_str: str = "cuda") -> dict[str, Any]:
    """Verify (1) Python oracle matches Rust gen_window_batch 100%,
    (2) run_w4_intervened matches model.forward bit-for-bit,
    (3) fast suffix resumption matches full intervened forward bit-for-bit,
    (4) fp16 vs fp32 accuracy & max logit diff on RTX 2060 SUPER."""
    dev = torch.device(device_str if torch.cuda.is_available() else "cpu")

    # 1. Oracle equivalence check against Rust generator
    raw = generate_w4_batch(256, seed=4242, balanced_scenarios=True)
    rebuilt = build_window_batch(raw["pc_base"], raw["insts"], raw["rs1_vals"], raw["rs2_vals"])
    oracle_mismatches = {}
    for key in (
        "alu_out",
        "mem_wdata",
        "commit",
        "rd_we",
        "mem_op",
        "next_pc",
        "halt",
        "alu_out_valid",
        "mem_wdata_valid",
        "op_kinds",
        "fwd_rs1",
        "fwd_rs2",
    ):
        diff = int(np.sum(raw[key] != rebuilt[key]))
        if diff > 0:
            oracle_mismatches[key] = diff

    # 2. Functional runner equivalence check
    model, meta = load_frozen_w4(DEFAULT_CKPT, dev)
    bt = numpy_w4_batch_to_torch(slice_batch(raw, slice(0, 64)), dev)
    with torch.no_grad():
        ref_out = model(bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        fn_out, _ = run_w4_intervened(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        max_diff_clean = float((ref_out.alu_out_logits - fn_out.alu_out_logits).abs().max().item())

        # 3. Fast suffix resumption equivalence check (ablate loop=5, S1, H3)
        iv = HeadIntervention(loop=5, sublayer=1, kind="sa", head=3, mode="zero")
        full_iv_out, _ = run_w4_intervened(
            model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"], interventions=[iv]
        )
        prefix = prepare_clean_prefix(model, bt["pc_base"], bt["insts"], bt["rs1_vals"], bt["rs2_vals"])
        fast_iv_out, _ = run_w4_intervened(
            model,
            interventions=[iv],
            clean_prefix=prefix,
            start_loop=5,
            start_sub=1,
        )
        max_diff_suffix = float(
            (full_iv_out.alu_out_logits - fast_iv_out.alu_out_logits).abs().max().item()
        )

        # 4. FP32 vs FP16 check & throughput benchmark
        import time

        bt256 = numpy_w4_batch_to_torch(raw, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        o32, _ = run_w4_intervened(model, bt256["pc_base"], bt256["insts"], bt256["rs1_vals"], bt256["rs2_vals"])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt32 = time.perf_counter() - t0

        t1 = time.perf_counter()
        if dev.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                o16, _ = run_w4_intervened(
                    model, bt256["pc_base"], bt256["insts"], bt256["rs1_vals"], bt256["rs2_vals"]
                )
            torch.cuda.synchronize()
        else:
            o16 = o32
        dt16 = time.perf_counter() - t1

        max_diff_fp16 = float((o32.alu_out_logits.float() - o16.alu_out_logits.float()).abs().max().item())
        em32 = float(compute_w4_exact_match(model.decode_predictions(o32), bt256)["all_ok"].float().mean().item())
        em16 = float(compute_w4_exact_match(model.decode_predictions(o16), bt256)["all_ok"].float().mean().item())

    return {
        "model_meta": meta,
        "oracle_mismatches": oracle_mismatches,
        "max_diff_clean": max_diff_clean,
        "max_diff_suffix": max_diff_suffix,
        "fp32_256_sec": round(dt32, 4),
        "fp16_256_sec": round(dt16, 4),
        "max_diff_fp16_logits": round(max_diff_fp16, 5),
        "em_fp32": em32,
        "em_fp16": em16,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(self_test(), indent=2))
