#!/usr/bin/env python3
"""Track 2 Part 3: Sparse Autoencoder, FFN Transcoder & Circuit Attribution Tracing
on the Frozen Lain-V Stage 2 (W = 4) Neural RV32I Core.

Produces:
  - research/mech_interp/data/part3_sae_residual.json
  - research/mech_interp/data/part3_transcoder_ffn.json
  - research/mech_interp/data/part3_circuit_trace.json
  - research/mech_interp/checkpoints/*.pt (optional saved SAE / Transcoder weights)

Hard constraints:
  - Read-only over the frozen model checkpoint and `common.py`.
  - Never mutates model weights or architecture.
  - Reports exact negative results honestly, with fixed seeds, sample counts N, and 95% CIs.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import gc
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

# Ensure read-only imports from python/ and research/mech_interp/
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
for _p in (str(_REPO_ROOT / "python"), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (  # noqa: E402
    DEFAULT_CKPT,
    DEFAULT_ELFS,
    build_window_batch,
    concat_batches,
    enc_add,
    enc_and,
    enc_b,
    enc_i,
    enc_j,
    enc_or,
    enc_r,
    enc_s,
    enc_sll,
    enc_srl,
    enc_sub,
    enc_u,
    enc_xor,
    eval_output_arrays,
    load_frozen_w4,
    slice_batch,
    summarize_binary,
    wilson_ci,
    bootstrap_ci,
    bootstrap_paired_diff,
)
from lainv import _soc  # noqa: E402
from lainv.model.core_w4 import (  # noqa: E402
    LainVW4Core,
    LainVW4Output,
    N_BIT_TOKENS,
    N_CTRL_TOKENS,
    N_PC_TOKENS,
    TOTAL_WORK_SLOTS,
    WINDOW_WIDTH,
)
from lainv.soc_w4 import RustWindowSoc, numpy_w4_batch_to_torch  # noqa: E402

MASK32 = 0xFFFFFFFF

OPCODE_FAMILIES = [
    "ADD",
    "SUB",
    "ADDI",
    "XOR_XORI",
    "OR_ORI",
    "AND_ANDI",
    "SLL_SLLI",
    "SRL_SRLI",
    "SRA_SRAI",
    "SLT_SLTU",
    "LUI_AUIPC",
    "BEQ_BNE",
    "BLT_BGE_U",
    "JAL_JALR",
    "LOAD",
    "STORE",
]
N_OPCODE_FAMILIES = len(OPCODE_FAMILIES)


# ---------------------------------------------------------------------------
# JSON & stats helpers
# ---------------------------------------------------------------------------


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return None
        return round(v, 6)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_clean(payload), f, indent=2)
    print(f"[saved] {path} ({path.stat().st_size / 1024:.1f} KiB)", flush=True)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dist_summary(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def _sign_ext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    val &= (1 << bits) - 1
    return (val ^ sign) - sign


def _classify_opcode_family(inst: int) -> int:
    """Map raw RV32I instruction word to OPCODE_FAMILIES index (0..15), or -1 if other."""
    op = inst & 0x7F
    f3 = (inst >> 12) & 0x7
    f7 = (inst >> 25) & 0x7F
    if op == 0x33:
        if f3 == 0:
            return 0 if f7 == 0x00 else (1 if f7 == 0x20 else -1)
        if f3 == 1:
            return 6
        if f3 in (2, 3):
            return 9
        if f3 == 4:
            return 3
        if f3 == 5:
            return 7 if f7 == 0x00 else (8 if f7 == 0x20 else -1)
        if f3 == 6:
            return 4
        if f3 == 7:
            return 5
        return -1
    if op == 0x13:
        if f3 == 0:
            return 2
        if f3 == 1:
            return 6
        if f3 in (2, 3):
            return 9
        if f3 == 4:
            return 3
        if f3 == 5:
            return 8 if (f7 & 0x20) else 7
        if f3 == 6:
            return 4
        if f3 == 7:
            return 5
        return -1
    if op in (0x37, 0x17):
        return 10
    if op == 0x63:
        if f3 in (0, 1):
            return 11
        if f3 in (4, 5, 6, 7):
            return 12
        return -1
    if op in (0x6F, 0x67):
        return 13
    if op == 0x03:
        return 14
    if op == 0x23:
        return 15
    return -1


def _decode_operand_b(inst: int, rs2_eff: int) -> int:
    op = inst & 0x7F
    f3 = (inst >> 12) & 0x7
    if op in (0x33, 0x63):
        return rs2_eff & MASK32
    if op == 0x13:
        if f3 in (1, 5):
            return (inst >> 20) & 0x1F
        return _sign_ext((inst >> 20) & 0xFFF, 12) & MASK32
    if op == 0x03 or op == 0x67:
        return _sign_ext((inst >> 20) & 0xFFF, 12) & MASK32
    if op == 0x23:
        imm = (((inst >> 25) & 0x7F) << 5) | ((inst >> 7) & 0x1F)
        return _sign_ext(imm, 12) & MASK32
    if op in (0x37, 0x17):
        return inst & 0xFFFFF000
    return 0


def _rand_u32(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 1 << 32, dtype=np.uint64))


def _rand_alu_inst(rng: np.random.Generator, rd: int, rs1: int, rs2: int) -> int:
    k = int(rng.integers(0, 12))
    if k == 0:
        return enc_add(rd, rs1, rs2)
    if k == 1:
        return enc_sub(rd, rs1, rs2)
    if k == 2:
        return enc_xor(rd, rs1, rs2)
    if k == 3:
        return enc_or(rd, rs1, rs2)
    if k == 4:
        return enc_and(rd, rs1, rs2)
    if k == 5:
        return enc_sll(rd, rs1, rs2)
    if k == 6:
        return enc_srl(rd, rs1, rs2)
    if k == 7:
        return enc_r(0x20, rs2, rs1, 5, rd)  # SRA
    if k == 8:
        return enc_r(0x00, rs2, rs1, 2, rd)  # SLT
    if k == 9:
        return enc_r(0x00, rs2, rs1, 3, rd)  # SLTU
    if k == 10:
        return enc_i(int(rng.integers(-2048, 2048)), rs1, 0, rd)  # ADDI
    return enc_i(int(rng.integers(-2048, 2048)), rs1, 4, rd)  # XORI


def _make_opcode_inst(rng: np.random.Generator, cat: str, i: int, rd: int, rs1: int, rs2: int) -> tuple[int, bool]:
    """Build one instruction for a given family; returns (inst, force_eq_b)."""
    if cat == "ADD":
        return enc_r(0x00, rs2, rs1, 0, rd), False
    if cat == "SUB":
        return enc_r(0x20, rs2, rs1, 0, rd), False
    if cat == "ADDI":
        return enc_i(int(rng.integers(-2048, 2048)), rs1, 0, rd), False
    if cat == "XOR_XORI":
        return (enc_r(0x00, rs2, rs1, 4, rd) if i % 2 == 0 else enc_i(int(rng.integers(-2048, 2048)), rs1, 4, rd)), False
    if cat == "OR_ORI":
        return (enc_r(0x00, rs2, rs1, 6, rd) if i % 2 == 0 else enc_i(int(rng.integers(-2048, 2048)), rs1, 6, rd)), False
    if cat == "AND_ANDI":
        return (enc_r(0x00, rs2, rs1, 7, rd) if i % 2 == 0 else enc_i(int(rng.integers(-2048, 2048)), rs1, 7, rd)), False
    if cat == "SLL_SLLI":
        return (enc_r(0x00, rs2, rs1, 1, rd) if i % 2 == 0 else enc_i(int(rng.integers(0, 32)), rs1, 1, rd)), False
    if cat == "SRL_SRLI":
        return (enc_r(0x00, rs2, rs1, 5, rd) if i % 2 == 0 else enc_i(int(rng.integers(0, 32)), rs1, 5, rd)), False
    if cat == "SRA_SRAI":
        return (enc_r(0x20, rs2, rs1, 5, rd) if i % 2 == 0 else enc_i(0x400 | int(rng.integers(0, 32)), rs1, 5, rd)), False
    if cat == "SLT_SLTU":
        sub = i % 4
        if sub == 0:
            return enc_r(0x00, rs2, rs1, 2, rd), False
        if sub == 1:
            return enc_r(0x00, rs2, rs1, 3, rd), False
        if sub == 2:
            return enc_i(int(rng.integers(-2048, 2048)), rs1, 2, rd), False
        return enc_i(int(rng.integers(-2048, 2048)), rs1, 3, rd), False
    if cat == "LUI_AUIPC":
        imm_hi = int(rng.integers(0, 1 << 20))
        return enc_u(imm_hi, rd, 0x37 if i % 2 == 0 else 0x17), False
    if cat == "BEQ_BNE":
        f3 = 0 if i % 2 == 0 else 1
        taken = (i // 2) % 2 == 0
        imm = int(rng.integers(-128, 128)) * 4
        if imm == 0:
            imm = 16
        return enc_b(imm, rs2, rs1, f3), ((f3 == 0 and taken) or (f3 == 1 and not taken))
    if cat == "BLT_BGE_U":
        f3 = [4, 5, 6, 7][i % 4]
        imm = int(rng.integers(-128, 128)) * 4
        if imm == 0:
            imm = 16
        return enc_b(imm, rs2, rs1, f3), False
    if cat == "JAL_JALR":
        if i % 2 == 0:
            imm = int(rng.integers(-256, 256)) * 4
            return enc_j(imm if imm != 0 else 16, rd), False
        return enc_i(int(rng.integers(-128, 128)) * 2, rs1, 0, rd, op=0x67), False
    if cat == "LOAD":
        f3 = [2, 1, 0][i % 3]
        return enc_i(int(rng.integers(-64, 64)) * 4, rs1, f3, rd, op=0x03), False
    # STORE
    f3 = [2, 1, 0][i % 3]
    return enc_s(int(rng.integers(-64, 64)) * 4, rs2, rs1, f3), False


def _gen_exact_carry_pair(rng: np.random.Generator, length: int, fixed_start: int | None = None) -> tuple[int, int, int]:
    """Generate u32 (a, b, start) with an exact maximal carry-propagation chain of length `length` (0..31)."""
    if length == 0:
        a = 0
        b = 0
        for bit in range(32):
            choice = int(rng.integers(0, 3))
            if choice == 1:
                a |= 1 << bit
            elif choice == 2:
                b |= 1 << bit
        return a & MASK32, b & MASK32, 0
    max_start = 31 - length
    start = int(rng.integers(0, max_start + 1)) if fixed_start is None else fixed_start
    a = 0
    b = 0
    # Generate at `start`
    a |= 1 << start
    b |= 1 << start
    # Propagate at `start+1 .. start+length-1`
    for bit in range(start + 1, start + length):
        if int(rng.integers(0, 2)) == 0:
            a |= 1 << bit
        else:
            b |= 1 << bit
    # Kill at `start+length` (both 0) so chain terminates cleanly
    # Fill remaining bits outside [start, start+length] avoiding accidental longer generate
    for bit in range(32):
        if start <= bit <= start + length:
            continue
        choice = int(rng.integers(0, 4))
        if bit == start - 1 and choice == 3:
            choice = 0
        if choice == 1:
            a |= 1 << bit
        elif choice == 2:
            b |= 1 << bit
        elif choice == 3 and (bit < start - 1 or bit > start + length + 1):
            a |= 1 << bit
            b |= 1 << bit
    return a & MASK32, b & MASK32, start


# ---------------------------------------------------------------------------
# Dataset construction (strict train / held-out split)
# ---------------------------------------------------------------------------


def _build_16class_batch(n_per_class: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_per_class * N_OPCODE_FAMILIES
    pcs = np.zeros(n, dtype=np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1s = np.zeros((n, 4), dtype=np.uint32)
    r2s = np.zeros((n, 4), dtype=np.uint32)
    idx = 0
    for cat in OPCODE_FAMILIES:
        for i in range(n_per_class):
            rd = int(rng.integers(1, 32))
            rs1 = int(rng.integers(1, 32))
            rs2 = int(rng.integers(1, 32))
            a_val = _rand_u32(rng)
            b_val = _rand_u32(rng)
            pc = int(rng.integers(0x100, 0x2000)) << 2
            i0, force_eq = _make_opcode_inst(rng, cat, i, rd, rs1, rs2)
            if force_eq:
                b_val = a_val
            elif cat == "BEQ_BNE" and b_val == a_val:
                b_val = (a_val ^ 1) & MASK32
            if cat in ("LOAD", "STORE"):
                a_val = int(rng.integers(0x100, 0x3000)) * 4
            if cat == "JAL_JALR" and (i % 2 == 1):
                a_val = int(rng.integers(0x100, 0x2000)) * 4
            others = [r for r in range(1, 32) if r != rd]
            rg = rng.choice(others, size=9, replace=False)
            pcs[idx] = pc
            insts[idx, 0] = i0
            insts[idx, 1] = _rand_alu_inst(rng, int(rg[0]), int(rg[1]), int(rg[2]))
            insts[idx, 2] = _rand_alu_inst(rng, int(rg[3]), int(rg[4]), int(rg[5]))
            insts[idx, 3] = _rand_alu_inst(rng, int(rg[6]), int(rg[7]), int(rg[8]))
            r1s[idx] = [a_val, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)]
            r2s[idx] = [b_val, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)]
            idx += 1
    b = build_window_batch(pcs, insts, r1s, r2s)
    b["suite_tag"] = np.zeros(n, dtype=np.uint8)  # 0 = 16class
    b["carry_len"] = np.full(n, -1, dtype=np.int16)
    b["raw_hops"] = np.zeros(n, dtype=np.int16)
    return b


def _build_raw_chain_batch(n_per_hop: int, seed: int, hops_list: Sequence[int] = (0, 1, 2, 3)) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_per_hop * len(hops_list)
    pcs = np.zeros(n, dtype=np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1s = np.zeros((n, 4), dtype=np.uint32)
    r2s = np.zeros((n, 4), dtype=np.uint32)
    raw_hops = np.zeros(n, dtype=np.int16)
    idx = 0
    for hop in hops_list:
        for _ in range(n_per_hop):
            regs = rng.choice(np.arange(1, 32), size=14, replace=False)
            pcs[idx] = int(rng.integers(0x100, 0x2000)) << 2
            lane_insts = []
            # Create hop-depth chain starting at lane 0 (or offset lane for 1/2-hop diversity)
            if hop == 0:
                for w in range(4):
                    lane_insts.append(_rand_alu_inst(rng, int(regs[w * 3]), int(regs[w * 3 + 1]), int(regs[w * 3 + 2])))
            elif hop == 1:
                src = int(rng.integers(0, 3))
                dst = int(rng.integers(src + 1, 4))
                for w in range(4):
                    rd = int(regs[w * 3])
                    rs1 = int(regs[w * 3 + 1])
                    rs2 = int(regs[w * 3 + 2])
                    if w == dst:
                        if int(rng.integers(0, 2)) == 0:
                            rs1 = int(regs[src * 3])
                        else:
                            rs2 = int(regs[src * 3])
                    lane_insts.append(_rand_alu_inst(rng, rd, rs1, rs2))
            elif hop == 2:
                choices = [(0, 1, 2), (0, 2, 3), (1, 2, 3)]
                a, b, c = choices[int(rng.integers(0, len(choices)))]
                for w in range(4):
                    rd = int(regs[w * 3])
                    rs1 = int(regs[w * 3 + 1])
                    rs2 = int(regs[w * 3 + 2])
                    if w == b:
                        if int(rng.integers(0, 2)) == 0:
                            rs1 = int(regs[a * 3])
                        else:
                            rs2 = int(regs[a * 3])
                    elif w == c:
                        if int(rng.integers(0, 2)) == 0:
                            rs1 = int(regs[b * 3])
                        else:
                            rs2 = int(regs[b * 3])
                    lane_insts.append(_rand_alu_inst(rng, rd, rs1, rs2))
            else:  # hop == 3: 0 -> 1 -> 2 -> 3
                for w in range(4):
                    rd = int(regs[w * 3])
                    rs1 = int(regs[w * 3 + 1])
                    rs2 = int(regs[w * 3 + 2])
                    if w > 0:
                        if int(rng.integers(0, 2)) == 0:
                            rs1 = int(regs[(w - 1) * 3])
                        else:
                            rs2 = int(regs[(w - 1) * 3])
                    lane_insts.append(_rand_alu_inst(rng, rd, rs1, rs2))
            insts[idx] = lane_insts
            r1s[idx] = [_rand_u32(rng) for _ in range(4)]
            r2s[idx] = [_rand_u32(rng) for _ in range(4)]
            raw_hops[idx] = hop
            idx += 1
    b = build_window_batch(pcs, insts, r1s, r2s)
    b["suite_tag"] = np.full(n, 1, dtype=np.uint8)
    b["carry_len"] = np.full(n, -1, dtype=np.int16)
    b["raw_hops"] = raw_hops
    return b


def _build_carry_batch(n_per_len: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_per_len * 32
    pcs = np.zeros(n, dtype=np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1s = np.zeros((n, 4), dtype=np.uint32)
    r2s = np.zeros((n, 4), dtype=np.uint32)
    clen = np.zeros(n, dtype=np.int16)
    idx = 0
    for L in range(32):
        for i in range(n_per_len):
            target_lane = i % 4
            regs = rng.choice(np.arange(1, 32), size=12, replace=False)
            pcs[idx] = int(rng.integers(0x100, 0x2000)) << 2
            a, bv, _st = _gen_exact_carry_pair(rng, L)
            for w in range(4):
                rd, rs1, rs2 = int(regs[w * 3]), int(regs[w * 3 + 1]), int(regs[w * 3 + 2])
                if w == target_lane:
                    insts[idx, w] = enc_add(rd, rs1, rs2)
                    r1s[idx, w] = a
                    r2s[idx, w] = bv
                else:
                    insts[idx, w] = _rand_alu_inst(rng, rd, rs1, rs2)
                    r1s[idx, w] = _rand_u32(rng)
                    r2s[idx, w] = _rand_u32(rng)
            clen[idx] = L
            idx += 1
    b = build_window_batch(pcs, insts, r1s, r2s)
    b["suite_tag"] = np.full(n, 2, dtype=np.uint8)
    b["carry_len"] = clen
    b["raw_hops"] = np.zeros(n, dtype=np.int16)
    return b


def _collect_elf_train_eval_split(
    elf_path: str | Path,
    n_train: int,
    n_eval: int,
    seed: int,
    suite_tag: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    soc = RustWindowSoc()
    soc.load_elf_file(elf_path)
    _outcome, tr = soc.run_reference_window(max_windows=100_000, record_trace=True)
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

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_tr = min(n_train, n_total // 2)
    n_ev = min(n_eval, n_total - n_tr)
    tr_idx = np.sort(perm[:n_tr])
    ev_idx = np.sort(perm[n_tr : n_tr + n_ev])

    b_tr = build_window_batch(pc_base[tr_idx], insts[tr_idx], rs1_vals[tr_idx], rs2_vals[tr_idx])
    b_ev = build_window_batch(pc_base[ev_idx], insts[ev_idx], rs1_vals[ev_idx], rs2_vals[ev_idx])
    for b in (b_tr, b_ev):
        b["suite_tag"] = np.full(len(b["pc_base"]), suite_tag, dtype=np.uint8)
        b["carry_len"] = np.full(len(b["pc_base"]), -1, dtype=np.int16)
        b["raw_hops"] = np.zeros(len(b["pc_base"]), dtype=np.int16)

    pc_tr_u = set(pc_base[tr_idx].tolist())
    pc_ev_u = set(pc_base[ev_idx].tolist())
    meta = {
        "elf_path": str(elf_path),
        "total_trace_windows": n_total,
        "n_train": int(n_tr),
        "n_eval": int(n_ev),
        "unique_pc_train": len(pc_tr_u),
        "unique_pc_eval": len(pc_ev_u),
        "unique_pc_overlap": len(pc_tr_u & pc_ev_u),
    }
    return b_tr, b_ev, meta


def _extract_effective_operands(batch_np: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute per-(window, lane) effective forwarded rs1/rs2, op_b, G, P, rd/rs1/rs2, opcode class."""
    n = int(batch_np["pc_base"].shape[0])
    op_cls = np.full((n, 4), -1, dtype=np.int16)
    rd_arr = np.zeros((n, 4), dtype=np.uint8)
    rs1_arr = np.zeros((n, 4), dtype=np.uint8)
    rs2_arr = np.zeros((n, 4), dtype=np.uint8)
    a_eff = np.zeros((n, 4), dtype=np.uint32)
    b_eff = np.zeros((n, 4), dtype=np.uint32)
    y_val = batch_np["alu_out"].astype(np.uint32)

    insts = batch_np["insts"]
    r1_raw = batch_np["rs1_vals"]
    r2_raw = batch_np["rs2_vals"]
    pcs = batch_np["pc_base"]
    step_fast = _soc.step_rv32i_fast

    for i in range(n):
        fwd: dict[int, int] = {}
        pc0 = int(pcs[i])
        for w in range(4):
            ins = int(insts[i, w]) & MASK32
            r1_i = (ins >> 15) & 0x1F
            r2_i = (ins >> 20) & 0x1F
            rd_i = (ins >> 7) & 0x1F
            rd_arr[i, w] = rd_i
            rs1_arr[i, w] = r1_i
            rs2_arr[i, w] = r2_i
            op_cls[i, w] = _classify_opcode_family(ins)
            e1 = 0 if r1_i == 0 else fwd.get(r1_i, int(r1_raw[i, w]) & MASK32)
            e2 = 0 if r2_i == 0 else fwd.get(r2_i, int(r2_raw[i, w]) & MASK32)
            a_eff[i, w] = e1
            b_eff[i, w] = _decode_operand_b(ins, e2)
            res = step_fast(ins, (pc0 + 4 * w) & MASK32, e1, e2)
            rd_v = int(res[1]) & MASK32
            rd_idx = int(res[5])
            rd_we = bool(res[6])
            mem_op = int(res[7])
            branch_taken = bool(res[8])
            halt = bool(res[9])
            if halt or branch_taken or (1 <= mem_op <= 5):
                break
            if rd_we and rd_idx != 0:
                fwd[rd_idx] = rd_v

    g_val = a_eff & b_eff
    p_val = a_eff ^ b_eff
    return {
        "op_cls": op_cls,
        "rd": rd_arr,
        "rs1": rs1_arr,
        "rs2": rs2_arr,
        "a_eff": a_eff,
        "b_eff": b_eff,
        "g_val": g_val,
        "p_val": p_val,
        "y_val": y_val,
        "fwd_rs1": batch_np["fwd_rs1"],
        "fwd_rs2": batch_np["fwd_rs2"],
    }


def build_datasets(smoke: bool = False) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], dict[str, Any]]:
    if smoke:
        tr_16 = _build_16class_batch(8, seed=20263000)       # 128
        tr_raw = _build_raw_chain_batch(16, seed=20263100)    # 64
        tr_car = _build_carry_batch(2, seed=20263200)         # 64
        tr_qs, ev_qs, meta_qs = _collect_elf_train_eval_split(DEFAULT_ELFS[0], 32, 32, seed=20263300, suite_tag=3)
        tr_bm, ev_bm, meta_bm = _collect_elf_train_eval_split(DEFAULT_ELFS[1], 32, 32, seed=20263400, suite_tag=4)

        ev_16 = _build_16class_batch(4, seed=20264000)        # 64
        ev_raw = _build_raw_chain_batch(8, seed=20264100)     # 32
        ev_car = _build_carry_batch(1, seed=20264200)         # 32
    else:
        tr_16 = _build_16class_batch(80, seed=20263000)      # 1280
        tr_raw = _build_raw_chain_batch(256, seed=20263100)   # 1024
        tr_car = _build_carry_batch(32, seed=20263200)        # 1024
        tr_qs, ev_qs, meta_qs = _collect_elf_train_eval_split(DEFAULT_ELFS[0], 256, 256, seed=20263300, suite_tag=3)
        tr_bm, ev_bm, meta_bm = _collect_elf_train_eval_split(DEFAULT_ELFS[1], 512, 256, seed=20263400, suite_tag=4)

        ev_16 = _build_16class_batch(32, seed=20264000)       # 512
        ev_raw = _build_raw_chain_batch(64, seed=20264100)    # 256
        ev_car = _build_carry_batch(8, seed=20264200)         # 256

    train_batch = concat_batches([tr_16, tr_raw, tr_car, tr_qs, tr_bm])
    eval_suites = {
        "indep_alu_16cls": ev_16,
        "raw_chains": ev_raw,
        "carry_add": ev_car,
        "quicksort_elf": ev_qs,
        "p18118_bomb_elf": ev_bm,
    }
    eval_all = concat_batches([ev_16, ev_raw, ev_car, ev_qs, ev_bm])
    meta = {
        "n_train_windows": int(len(train_batch["pc_base"])),
        "train_composition": {
            "indep_alu_16cls": int(len(tr_16["pc_base"])),
            "raw_chains_0_to_3hop": int(len(tr_raw["pc_base"])),
            "carry_add_L0_to_31": int(len(tr_car["pc_base"])),
            "quicksort_elf": int(len(tr_qs["pc_base"])),
            "p18118_bomb_elf": int(len(tr_bm["pc_base"])),
        },
        "n_eval_windows": int(len(eval_all["pc_base"])),
        "eval_composition": {k: int(len(v["pc_base"])) for k, v in eval_suites.items()},
        "elf_splits": {"quicksort": meta_qs, "p18118_bomb": meta_bm},
        "seeds": {
            "train_16cls": 20263000,
            "train_raw": 20263100,
            "train_carry": 20263200,
            "split_quicksort": 20263300,
            "split_bomb": 20263400,
            "eval_16cls": 20264000,
            "eval_raw": 20264100,
            "eval_carry": 20264200,
        },
    }
    return train_batch, eval_suites, eval_all, meta


# ---------------------------------------------------------------------------
# Exact tie-adjusted vectorized AUROC & cross-validated F1
# ---------------------------------------------------------------------------


def _average_ranks_1d_torch(col: torch.Tensor) -> torch.Tensor:
    """Exact 1-based average ranks on a 1D tensor, handling arbitrary ties."""
    n = col.shape[0]
    order = torch.argsort(col)
    sc = col[order]
    # Run boundaries
    is_start = torch.ones(n, dtype=torch.bool, device=col.device)
    is_start[1:] = sc[1:] != sc[:-1]
    is_end = torch.ones(n, dtype=torch.bool, device=col.device)
    is_end[:-1] = sc[1:] != sc[:-1]
    idx = torch.arange(1, n + 1, dtype=torch.float64, device=col.device)
    starts = idx[is_start]
    ends = idx[is_end]
    run_avg = 0.5 * (starts + ends)
    run_id = torch.cumsum(is_start.long(), dim=0) - 1
    sorted_ranks = run_avg[run_id]
    ranks = torch.empty(n, dtype=torch.float64, device=col.device)
    ranks[order] = sorted_ranks
    return ranks


def vectorized_auroc_matrix(
    X: torch.Tensor,
    Y: torch.Tensor,
    *,
    nonnegative_sparse: bool = True,
) -> np.ndarray:
    """Compute exact tie-adjusted AUROC matrix [C, D] for features X [N, D] and binary labels Y [N, C].

    Fast exact path when `nonnegative_sparse=True` (handles mass exact zeros identically to scipy).
    """
    device = X.device
    n, d = X.shape
    c = Y.shape[1]
    Yf = Y.float()
    n1 = Yf.sum(dim=0)  # [C]
    n0 = n - n1
    valid_c = (n1 > 0) & (n0 > 0)
    out = np.full((c, d), 0.5, dtype=np.float64)
    if not bool(valid_c.any().item()):
        return out

    # Process features in column chunks to bound peak VRAM
    col_chunk = 512
    for c0 in range(0, d, col_chunk):
        c1 = min(c0 + col_chunk, d)
        Xc = X[:, c0:c1]
        dc = c1 - c0
        sorted_vals, order = torch.sort(Xc, dim=0)
        pos_ranks = torch.arange(1, n + 1, dtype=torch.float32, device=device).unsqueeze(1).expand(n, dc)
        if nonnegative_sparse:
            # Handle exact zero mass + any rare positive ties with fully vectorized cummax/cummin (zero Python loop)
            zero_counts = (sorted_vals == 0).sum(dim=0)
            zero_avg = (zero_counts.float() + 1.0) * 0.5
            s_ranks = torch.where(sorted_vals == 0, zero_avg.unsqueeze(0), pos_ranks)
            has_pos_tie = ((sorted_vals[1:] == sorted_vals[:-1]) & (sorted_vals[1:] > 0)).any()
            if bool(has_pos_tie.item()):
                is_st = torch.ones((n, dc), dtype=torch.bool, device=device)
                is_st[1:] = sorted_vals[1:] != sorted_vals[:-1]
                is_en = torch.ones((n, dc), dtype=torch.bool, device=device)
                is_en[:-1] = sorted_vals[1:] != sorted_vals[:-1]
                st_idx = torch.where(is_st, pos_ranks, torch.zeros_like(pos_ranks)).cummax(dim=0).values
                en_idx = torch.where(is_en, pos_ranks, torch.full_like(pos_ranks, float(n + 1))).flip(0).cummin(dim=0).values.flip(0)
                s_ranks = 0.5 * (st_idx + en_idx)
        else:
            has_tie = (sorted_vals[1:] == sorted_vals[:-1]).any()
            if bool(has_tie.item()):
                is_st = torch.ones((n, dc), dtype=torch.bool, device=device)
                is_st[1:] = sorted_vals[1:] != sorted_vals[:-1]
                is_en = torch.ones((n, dc), dtype=torch.bool, device=device)
                is_en[:-1] = sorted_vals[1:] != sorted_vals[:-1]
                st_idx = torch.where(is_st, pos_ranks, torch.zeros_like(pos_ranks)).cummax(dim=0).values
                en_idx = torch.where(is_en, pos_ranks, torch.full_like(pos_ranks, float(n + 1))).flip(0).cummin(dim=0).values.flip(0)
                s_ranks = 0.5 * (st_idx + en_idx)
            else:
                s_ranks = pos_ranks
        ranks_c = torch.empty((n, dc), dtype=torch.float32, device=device)
        ranks_c.scatter_(0, order, s_ranks)
        rank_sum = torch.matmul(Yf.double().T, ranks_c.double())  # [C, dc]
        n1d = n1.double().unsqueeze(1)
        n0d = n0.double().unsqueeze(1)
        auc_np = ((rank_sum - n1d * (n1d + 1.0) * 0.5) / (n1d * n0d).clamp_min(1.0)).cpu().numpy()
        vc = valid_c.cpu().numpy()
        out[vc, c0:c1] = np.clip(auc_np[vc], 0.0, 1.0)
    return out


def best_f1_split_eval(x_col: np.ndarray, y_col: np.ndarray, positive_dir: bool = True) -> float:
    """Fit threshold on first half of samples, evaluate F1 on second half (no optimistic bias)."""
    n = x_col.shape[0]
    half = n // 2
    if half < 4:
        return 0.0
    x_fit, y_fit = x_col[:half], y_col[:half].astype(np.int32)
    x_ev, y_ev = x_col[half:], y_col[half:].astype(np.int32)
    if y_fit.sum() == 0 or y_ev.sum() == 0:
        return 0.0
    if not positive_dir:
        x_fit = -x_fit
        x_ev = -x_ev
    # Candidate thresholds: 0+eps (for sparse active > 0) + quantiles of positive-direction values
    qs = np.quantile(x_fit, [0.5, 0.75, 0.9, 0.95, 0.98, 0.99])
    cands = np.unique(np.concatenate(([0.0, 1e-5], qs)))
    best_th = 0.0
    best_f = -1.0
    for th in cands:
        pred = (x_fit > th).astype(np.int32)
        tp = int((pred & y_fit).sum())
        denom = int(pred.sum() + y_fit.sum())
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f:
            best_f = f1
            best_th = float(th)
    pred_ev = (x_ev > best_th).astype(np.int32)
    tp_ev = int((pred_ev & y_ev).sum())
    denom_ev = int(pred_ev.sum() + y_ev.sum())
    return (2.0 * tp_ev / denom_ev) if denom_ev > 0 else 0.0


def anova_eta2_vectorized(X: np.ndarray, labels: np.ndarray, n_cls: int) -> np.ndarray:
    """Compute one-way ANOVA eta^2 per feature column in X [N, D]."""
    x64 = X.astype(np.float64, copy=False)
    n, d = x64.shape
    grand = x64.mean(axis=0)
    ss_tot = ((x64 - grand) ** 2).sum(axis=0)
    ss_bet = np.zeros(d, dtype=np.float64)
    for c in range(n_cls):
        m = labels == c
        nc = int(m.sum())
        if nc > 0:
            diff = x64[m].mean(axis=0) - grand
            ss_bet += nc * (diff * diff)
    return np.where(ss_tot > 1e-12, np.clip(ss_bet / np.maximum(ss_tot, 1e-12), 0.0, 1.0), 0.0)


# ---------------------------------------------------------------------------
# TopK Sparse Autoencoder & TopK Transcoder (Gao et al. 2024 / Dunefsky 2024)
# ---------------------------------------------------------------------------


class TopKSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int, k: int, b_dec_init: torch.Tensor | None = None) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.W_dec = nn.Parameter(torch.randn(d_sae, d_in) * (1.0 / math.sqrt(d_in)))
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
        self.W_enc = nn.Parameter(self.W_dec.data.T.clone())  # tied init, untied training
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        if b_dec_init is None:
            self.b_dec = nn.Parameter(torch.zeros(d_in))
        else:
            self.b_dec = nn.Parameter(b_dec_init.float().clone())

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def topk_act(self, z_pre: torch.Tensor, k: int | None = None) -> torch.Tensor:
        kk = self.k if k is None else k
        vals, idx = torch.topk(z_pre, kk, dim=-1)
        vals = F.relu(vals)
        z = torch.zeros_like(z_pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_pre = self.encode_pre(x)
        z = self.topk_act(z_pre)
        x_hat = z @ self.W_dec + self.b_dec
        return x_hat, z, z_pre

    @torch.no_grad()
    def project_grad_and_renorm(self, before_step: bool = False) -> None:
        if before_step:
            if self.W_dec.grad is not None:
                dots = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True)
                self.W_dec.grad.sub_(dots * self.W_dec.data)
        else:
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1, eps=1e-8)


class TopKTranscoder(nn.Module):
    """Maps x = sub.norm_ffn(w_after_attn) -> y = sub.ffn(x) via sparse TopK dictionary."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_tc: int,
        k: int,
        b_in_init: torch.Tensor | None = None,
        b_out_init: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_tc = d_tc
        self.k = k
        self.W_dec = nn.Parameter(torch.randn(d_tc, d_out) * (1.0 / math.sqrt(d_out)))
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)
        self.W_enc = nn.Parameter(torch.randn(d_in, d_tc) * (1.0 / math.sqrt(d_in)))
        self.b_enc = nn.Parameter(torch.zeros(d_tc))
        self.b_in = nn.Parameter(torch.zeros(d_in) if b_in_init is None else b_in_init.float().clone())
        self.b_out = nn.Parameter(torch.zeros(d_out) if b_out_init is None else b_out_init.float().clone())

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.b_in) @ self.W_enc + self.b_enc

    def topk_act(self, z_pre: torch.Tensor, k: int | None = None) -> torch.Tensor:
        kk = self.k if k is None else k
        vals, idx = torch.topk(z_pre, kk, dim=-1)
        vals = F.relu(vals)
        z = torch.zeros_like(z_pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_pre = self.encode_pre(x)
        z = self.topk_act(z_pre)
        y_hat = z @ self.W_dec + self.b_out
        return y_hat, z, z_pre

    @torch.no_grad()
    def project_grad_and_renorm(self, before_step: bool = False) -> None:
        if before_step:
            if self.W_dec.grad is not None:
                dots = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True)
                self.W_dec.grad.sub_(dots * self.W_dec.data)
        else:
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1, eps=1e-8)


def train_topk_dict(
    model_dict: TopKSAE | TopKTranscoder,
    x_train: torch.Tensor,
    y_train: torch.Tensor | None,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    aux_coeff: float = 1.0 / 32.0,
    dead_after: int = 200,
    k_aux: int = 256,
    label: str = "",
) -> dict[str, Any]:
    """Train TopKSAE (y_train=None -> reconstruct x_train) or TopKTranscoder (x_train -> y_train)."""
    _set_seed(seed)
    device = x_train.device
    n_train = x_train.shape[0]
    d_feat = model_dict.W_dec.shape[0]
    is_tc = y_train is not None

    model_dict.train()
    opt = torch.optim.Adam(model_dict.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    steps_since_active = torch.zeros(d_feat, dtype=torch.long, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    target_ref = y_train if is_tc else x_train
    # Estimate target variance on a subsample for scale-free training loss
    var_idx = torch.randint(0, n_train, (min(16384, n_train),), generator=gen, device=device)
    tv = target_ref[var_idx].float()
    norm_var = float(((tv - tv.mean(dim=0)) ** 2).mean().item())
    norm_var = max(norm_var, 1e-6)

    t0 = time.perf_counter()
    warmup = max(20, steps // 15)
    loss_hist = []
    dead_hist = []

    for step in range(steps):
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_train, (batch_size,), generator=gen, device=device)
        xb = x_train[idx].float()
        yb = xb if not is_tc else y_train[idx].float()  # type: ignore[index]

        opt.zero_grad(set_to_none=True)
        y_hat, z, z_pre = model_dict(xb)
        mse = ((y_hat - yb) ** 2).mean()
        loss = mse / norm_var

        with torch.no_grad():
            active = (z > 0).any(dim=0)
            steps_since_active = torch.where(active, torch.zeros_like(steps_since_active), steps_since_active + 1)
            dead_mask = steps_since_active >= dead_after
            n_dead = int(dead_mask.sum().item())

        if n_dead > 0 and aux_coeff > 0.0:
            dead_idx = torch.nonzero(dead_mask, as_tuple=False).squeeze(1)
            kk = min(k_aux, n_dead)
            z_dead_pre = z_pre[:, dead_idx]
            dv, di = torch.topk(z_dead_pre, kk, dim=-1)
            dv = F.relu(dv)
            e = (yb - y_hat).detach()
            # Reconstruct residual via top-k dead latents
            # z_aux @ W_dec[dead_idx]
            z_aux = torch.zeros_like(z_dead_pre)
            z_aux.scatter_(-1, di, dv)
            e_hat = z_aux @ model_dict.W_dec[dead_idx]
            aux_mse = ((e_hat - e) ** 2).mean()
            loss = loss + aux_coeff * (aux_mse / norm_var)

        loss.backward()
        model_dict.project_grad_and_renorm(before_step=True)
        torch.nn.utils.clip_grad_norm_(model_dict.parameters(), 1.0)
        opt.step()
        model_dict.project_grad_and_renorm(before_step=False)

        if step in (0, steps // 2, steps - 1) or (step + 1) % max(1, steps // 4) == 0:
            loss_hist.append(float(mse.item()))
            dead_hist.append(n_dead)

    dt = time.perf_counter() - t0
    model_dict.eval()
    print(
        f"  [train] {label:32s} steps={steps} dt={dt:.1f}s final_mse={loss_hist[-1]:.5f} "
        f"final_dead={dead_hist[-1]}/{d_feat}",
        flush=True,
    )
    return {
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "aux_coeff": aux_coeff,
        "dead_after": dead_after,
        "seed": seed,
        "train_seconds": float(dt),
        "mse_checkpoints": loss_hist,
        "dead_count_checkpoints": dead_hist,
    }


@torch.no_grad()
def eval_dict_metrics(
    model_dict: TopKSAE | TopKTranscoder,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor | None = None,
    *,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Compute held-out MSE, R^2 (explained variance), cosine sim, L0, dead-feature fraction."""
    model_dict.eval()
    n = x_eval.shape[0]
    d_feat = model_dict.W_dec.shape[0]
    is_tc = y_eval is not None

    # Compute mean of y_eval in double precision
    sum_y = torch.zeros(model_dict.W_dec.shape[1], dtype=torch.float64, device=x_eval.device)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        yb = (x_eval[s:e] if not is_tc else y_eval[s:e]).double()  # type: ignore[index]
        sum_y += yb.sum(dim=0)
    mu_y = (sum_y / float(n)).float()

    sse = 0.0
    sst = 0.0
    cos_sum = 0.0
    l0_sum = 0.0
    fire_counts = torch.zeros(d_feat, dtype=torch.long, device=x_eval.device)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = x_eval[s:e].float()
        yb = xb if not is_tc else y_eval[s:e].float()  # type: ignore[index]
        y_hat, z, _ = model_dict(xb)
        sse += float(((y_hat - yb) ** 2).sum().item())
        sst += float(((yb - mu_y) ** 2).sum().item())
        cos = F.cosine_similarity(y_hat, yb, dim=-1, eps=1e-8)
        cos_sum += float(cos.sum().item())
        active = z > 0
        l0_sum += float(active.sum().item())
        fire_counts += active.sum(dim=0)

    denom = float(n * model_dict.W_dec.shape[1])
    mse = sse / denom
    var = sst / denom
    r2 = 1.0 - (sse / max(sst, 1e-12))
    cos_mean = cos_sum / float(n)
    l0_mean = l0_sum / float(n)
    dead_cnt = int((fire_counts == 0).sum().item())
    rare_cnt = int((fire_counts < max(1, n // 1000)).sum().item())

    return {
        "n_tokens": int(n),
        "mse": float(mse),
        "target_var": float(var),
        "explained_variance_r2": float(r2),
        "cosine_sim": float(cos_mean),
        "l0_mean": float(l0_mean),
        "dead_features": dead_cnt,
        "dead_frac": float(dead_cnt / d_feat),
        "rare_lt_0p1pct_frac": float(rare_cnt / d_feat),
        "active_features": int(d_feat - dead_cnt),
        "fire_counts": fire_counts.cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# Activation collection (streaming, bounded VRAM)
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_residual_site_pools(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    sublayer_idx: int,
    device: torch.device,
    *,
    n_mixed_per_wl: int,
    n_bit_per_wl: int,
    n_ctrl_per_wl: int,
    seed: int,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Collect S0_post or S1_post residual activations in fp16 on `device`."""
    n = int(batch_np["pc_base"].shape[0])
    loops = model.config.num_loops
    d = model.config.d_model
    rng = np.random.default_rng(seed)

    mixed = torch.empty((n * loops * n_mixed_per_wl, d), dtype=torch.float16, device=device) if n_mixed_per_wl > 0 else None
    bits = torch.empty((n * loops * n_bit_per_wl, d), dtype=torch.float16, device=device) if n_bit_per_wl > 0 else None
    ctrls = torch.empty((n * loops * n_ctrl_per_wl, d), dtype=torch.float16, device=device) if n_ctrl_per_wl > 0 else None

    pm = pb = pc = 0
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        bsz = e - s

        inst_mem = model.encode_instructions(bt["insts"])
        ca_layer = model.sublayers[0].cross_attn
        assert ca_layer is not None
        pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)
        shifts = model._bit_shifts
        lanes = model._lane_ids
        pc_lanes = (bt["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
        bit_state = (
            ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
            | (((bt["rs1_vals"].unsqueeze(-1) >> shifts) & 1).long() << 1)
            | (((bt["rs2_vals"].unsqueeze(-1) >> shifts) & 1).long() << 2)
        )
        w_bits = (
            model.bit_state_emb(bit_state)
            + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
            + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
        ).reshape(bsz, N_BIT_TOKENS, d)
        w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(bsz, N_CTRL_TOKENS, d)
        w_pc = model.pc_bit_emb(((bt["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(shifts).unsqueeze(0)
        w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
        w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
        w = w0
        w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])

        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            for si, sub in enumerate(model.sublayers):
                w, _, _ = sub(w, None, precomputed_ca_kv=pre_ca_kv if si == 0 else None, need_weights=False)
                if si == sublayer_idx:
                    if mixed is not None:
                        # Uniform over all 172 slots -> exact real slot distribution!
                        pos_m = torch.from_numpy(rng.integers(0, TOTAL_WORK_SLOTS, size=(bsz, n_mixed_per_wl))).to(device)
                        gathered = w.gather(1, pos_m.unsqueeze(-1).expand(-1, -1, d)).reshape(-1, d)
                        cnt = gathered.shape[0]
                        mixed[pm : pm + cnt] = gathered.half()
                        pm += cnt
                    if bits is not None:
                        pos_b = torch.from_numpy(rng.integers(0, N_BIT_TOKENS, size=(bsz, n_bit_per_wl))).to(device)
                        gathered = w.gather(1, pos_b.unsqueeze(-1).expand(-1, -1, d)).reshape(-1, d)
                        cnt = gathered.shape[0]
                        bits[pb : pb + cnt] = gathered.half()
                        pb += cnt
                    if ctrls is not None:
                        if n_ctrl_per_wl == N_CTRL_TOKENS:
                            gathered = w[:, N_BIT_TOKENS : N_BIT_TOKENS + N_CTRL_TOKENS, :].reshape(-1, d)
                        else:
                            pos_c = torch.from_numpy(
                                rng.integers(N_BIT_TOKENS, N_BIT_TOKENS + N_CTRL_TOKENS, size=(bsz, n_ctrl_per_wl))
                            ).to(device)
                            gathered = w.gather(1, pos_c.unsqueeze(-1).expand(-1, -1, d)).reshape(-1, d)
                        cnt = gathered.shape[0]
                        ctrls[pc : pc + cnt] = gathered.half()
                        pc += cnt

    out: dict[str, torch.Tensor] = {}
    if mixed is not None:
        out["mixed"] = mixed
    if bits is not None:
        out["bit"] = bits
    if ctrls is not None:
        out["ctrl"] = ctrls
    return out


@torch.no_grad()
def collect_ffn_io_pools(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    sublayer_idx: int,
    device: torch.device,
    *,
    n_mixed_per_wl: int,
    seed: int,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect (x_in = norm_ffn(w_after_attn), y_out = ffn(x_in)) in fp16 on `device`."""
    n = int(batch_np["pc_base"].shape[0])
    loops = model.config.num_loops
    d = model.config.d_model
    rng = np.random.default_rng(seed)

    total = n * loops * n_mixed_per_wl
    x_buf = torch.empty((total, d), dtype=torch.float16, device=device)
    y_buf = torch.empty((total, d), dtype=torch.float16, device=device)
    ptr = 0

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        bsz = e - s

        inst_mem = model.encode_instructions(bt["insts"])
        ca_layer = model.sublayers[0].cross_attn
        assert ca_layer is not None
        pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)
        shifts = model._bit_shifts
        lanes = model._lane_ids
        pc_lanes = (bt["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
        bit_state = (
            ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
            | (((bt["rs1_vals"].unsqueeze(-1) >> shifts) & 1).long() << 1)
            | (((bt["rs2_vals"].unsqueeze(-1) >> shifts) & 1).long() << 2)
        )
        w_bits = (
            model.bit_state_emb(bit_state)
            + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
            + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
        ).reshape(bsz, N_BIT_TOKENS, d)
        w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(bsz, N_CTRL_TOKENS, d)
        w_pc = model.pc_bit_emb(((bt["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(shifts).unsqueeze(0)
        w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
        w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
        w = w0
        w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])

        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            for si, sub in enumerate(model.sublayers):
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    ca_out, _ = sub.cross_attn(sub.norm_ca(w), None, None, precomputed_kv=pre_ca_kv, need_weights=False)
                    w = w + ca_out
                h_sa = sub.norm_sa(w)
                sa_out, _ = sub.self_attn(h_sa, h_sa, h_sa, need_weights=False)
                w = w + sa_out
                x_ln = sub.norm_ffn(w)
                y_ffn = sub.ffn(x_ln)
                if si == sublayer_idx:
                    pos = torch.from_numpy(rng.integers(0, TOTAL_WORK_SLOTS, size=(bsz, n_mixed_per_wl))).to(device)
                    pexp = pos.unsqueeze(-1).expand(-1, -1, d)
                    gx = x_ln.gather(1, pexp).reshape(-1, d)
                    gy = y_ffn.gather(1, pexp).reshape(-1, d)
                    cnt = gx.shape[0]
                    x_buf[ptr : ptr + cnt] = gx.half()
                    y_buf[ptr : ptr + cnt] = gy.half()
                    ptr += cnt
                w = w + y_ffn

    return x_buf, y_buf


@torch.no_grad()
def collect_labeled_eval_samples(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    eff_ops: dict[str, np.ndarray],
    sublayer_idx: int,
    device: torch.device,
    *,
    mode: str,  # "resid_post" or "ffn_in"
    loops_sample: Sequence[int] = (0, 2, 5, 8, 11),
    n_bit_per_wl: int = 4,
    seed: int = 20265000,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Collect labeled token activations for monosemanticity AUROC/F1 analysis.

    Returns:
      - `bit_acts`: [M_bit, d] (sampled bit tokens across loops_sample)
      - `bit_concepts`: dict of binary concept arrays aligned to bit_acts
      - `ctrl_acts`: [M_ctrl, d] (C_{w,0} control tokens across loops_sample, all 4 lanes)
      - `ctrl_concepts`: dict of binary concept arrays aligned to ctrl_acts
      - `perbit_acts`: [N_perbit, 32, d] lane-0 bit tokens at t=5 (for a/b/G/P[k]) and t=11 (for y[k])
    """
    n = int(batch_np["pc_base"].shape[0])
    loops = model.config.num_loops
    d = model.config.d_model
    loops_set = set(loops_sample)
    rng = np.random.default_rng(seed)

    # For per-bit k=0..31 concept evaluation, use up to 512 windows (balanced across suites via stride)
    n_pb = min(n, 512)
    pb_idx = np.linspace(0, n - 1, num=n_pb, dtype=np.int64)
    pb_map = {int(wi): pi for pi, wi in enumerate(pb_idx.tolist())}
    perbit_t5 = np.zeros((n_pb, 32, d), dtype=np.float32)
    perbit_t11 = np.zeros((n_pb, 32, d), dtype=np.float32)
    t_mid = min(5, loops - 1)
    t_end = loops - 1

    bit_acts_list = []
    bit_meta = {
        "loop": [], "lane": [], "bit_pos": [],
        "local_y": [], "local_a": [], "local_b": [], "local_G": [], "local_P": [],
        "op_cls": [], "rd": [], "rs1": [], "rs2": [],
        "raw_rs1": [], "raw_rs2": [], "raw_any": [], "raw_prev": [],
    }
    ctrl_acts_list = []
    ctrl_meta = {
        "loop": [], "lane": [], "op_cls": [],
        "rd": [], "rs1": [], "rs2": [],
        "raw_rs1": [], "raw_rs2": [], "raw_any": [], "raw_prev": [],
    }

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        bsz = e - s

        inst_mem = model.encode_instructions(bt["insts"])
        ca_layer = model.sublayers[0].cross_attn
        assert ca_layer is not None
        pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)
        shifts = model._bit_shifts
        lanes = model._lane_ids
        pc_lanes = (bt["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
        bit_state = (
            ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
            | (((bt["rs1_vals"].unsqueeze(-1) >> shifts) & 1).long() << 1)
            | (((bt["rs2_vals"].unsqueeze(-1) >> shifts) & 1).long() << 2)
        )
        w_bits = (
            model.bit_state_emb(bit_state)
            + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
            + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
        ).reshape(bsz, N_BIT_TOKENS, d)
        w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(bsz, N_CTRL_TOKENS, d)
        w_pc = model.pc_bit_emb(((bt["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(shifts).unsqueeze(0)
        w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
        w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
        w = w0
        w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
        loop_embs = model.loop_step_emb(model._loop_ids[:loops])

        for t in range(loops):
            if t > 0:
                w = w + w0_reinj
            w = w + loop_embs[t].view(1, 1, -1)
            for si, sub in enumerate(model.sublayers):
                if mode == "ffn_in":
                    if sub.cross_attn is not None and sub.norm_ca is not None:
                        ca_out, _ = sub.cross_attn(sub.norm_ca(w), None, None, precomputed_kv=pre_ca_kv, need_weights=False)
                        w = w + ca_out
                    h_sa = sub.norm_sa(w)
                    sa_out, _ = sub.self_attn(h_sa, h_sa, h_sa, need_weights=False)
                    w = w + sa_out
                    x_ln = sub.norm_ffn(w)
                    site_t = x_ln
                    w = w + sub.ffn(x_ln)
                else:
                    w, _, _ = sub(w, None, precomputed_ca_kv=pre_ca_kv if si == 0 else None, need_weights=False)
                    site_t = w

                if si == sublayer_idx:
                    if t == t_mid or t == t_end:
                        arr_l0 = site_t[:, :32, :].detach().cpu().numpy()
                        for bi in range(bsz):
                            gi = s + bi
                            if gi in pb_map:
                                pi = pb_map[gi]
                                if t == t_mid:
                                    perbit_t5[pi] = arr_l0[bi]
                                if t == t_end:
                                    perbit_t11[pi] = arr_l0[bi]
                    if t in loops_set:
                        # Bit tokens: sample n_bit_per_wl per window
                        pos_b = rng.integers(0, N_BIT_TOKENS, size=(bsz, n_bit_per_wl))
                        pos_bt = torch.from_numpy(pos_b).to(device)
                        gb = site_t.gather(1, pos_bt.unsqueeze(-1).expand(-1, -1, d)).reshape(-1, d).detach().cpu().numpy()
                        bit_acts_list.append(gb.astype(np.float16))
                        g_win = np.repeat(np.arange(s, e), n_bit_per_wl)
                        p_flat = pos_b.reshape(-1)
                        ln_flat = p_flat // 32
                        bp_flat = p_flat % 32
                        bit_meta["loop"].append(np.full(p_flat.size, t, dtype=np.int16))
                        bit_meta["lane"].append(ln_flat.astype(np.int16))
                        bit_meta["bit_pos"].append(bp_flat.astype(np.int16))
                        av = eff_ops["a_eff"][g_win, ln_flat]
                        bv = eff_ops["b_eff"][g_win, ln_flat]
                        yv = eff_ops["y_val"][g_win, ln_flat]
                        gv = eff_ops["g_val"][g_win, ln_flat]
                        pv = eff_ops["p_val"][g_win, ln_flat]
                        bit_meta["local_a"].append(((av >> bp_flat) & 1).astype(np.uint8))
                        bit_meta["local_b"].append(((bv >> bp_flat) & 1).astype(np.uint8))
                        bit_meta["local_y"].append(((yv >> bp_flat) & 1).astype(np.uint8))
                        bit_meta["local_G"].append(((gv >> bp_flat) & 1).astype(np.uint8))
                        bit_meta["local_P"].append(((pv >> bp_flat) & 1).astype(np.uint8))
                        bit_meta["op_cls"].append(eff_ops["op_cls"][g_win, ln_flat])
                        bit_meta["rd"].append(eff_ops["rd"][g_win, ln_flat])
                        bit_meta["rs1"].append(eff_ops["rs1"][g_win, ln_flat])
                        bit_meta["rs2"].append(eff_ops["rs2"][g_win, ln_flat])
                        f1 = eff_ops["fwd_rs1"][g_win, ln_flat]
                        f2 = eff_ops["fwd_rs2"][g_win, ln_flat]
                        bit_meta["raw_rs1"].append((f1 > 0).astype(np.uint8))
                        bit_meta["raw_rs2"].append((f2 > 0).astype(np.uint8))
                        bit_meta["raw_any"].append(((f1 > 0) | (f2 > 0)).astype(np.uint8))
                        bit_meta["raw_prev"].append(((ln_flat > 0) & ((f1 == ln_flat) | (f2 == ln_flat))).astype(np.uint8))

                        # Ctrl tokens C_{w,0}: slots [128, 130, 132, 134]
                        c0_idx = [N_BIT_TOKENS + w_i * 2 for w_i in range(4)]
                        gc_t = site_t[:, c0_idx, :].reshape(-1, d).detach().cpu().numpy()
                        ctrl_acts_list.append(gc_t.astype(np.float16))
                        g_win_c = np.repeat(np.arange(s, e), 4)
                        ln_c = np.tile(np.arange(4, dtype=np.int16), bsz)
                        ctrl_meta["loop"].append(np.full(g_win_c.size, t, dtype=np.int16))
                        ctrl_meta["lane"].append(ln_c)
                        ctrl_meta["op_cls"].append(eff_ops["op_cls"][g_win_c, ln_c])
                        ctrl_meta["rd"].append(eff_ops["rd"][g_win_c, ln_c])
                        ctrl_meta["rs1"].append(eff_ops["rs1"][g_win_c, ln_c])
                        ctrl_meta["rs2"].append(eff_ops["rs2"][g_win_c, ln_c])
                        fc1 = eff_ops["fwd_rs1"][g_win_c, ln_c]
                        fc2 = eff_ops["fwd_rs2"][g_win_c, ln_c]
                        ctrl_meta["raw_rs1"].append((fc1 > 0).astype(np.uint8))
                        ctrl_meta["raw_rs2"].append((fc2 > 0).astype(np.uint8))
                        ctrl_meta["raw_any"].append(((fc1 > 0) | (fc2 > 0)).astype(np.uint8))
                        ctrl_meta["raw_prev"].append(((ln_c > 0) & ((fc1 == ln_c) | (fc2 == ln_c))).astype(np.uint8))

    return {
        "bit_acts": np.concatenate(bit_acts_list, axis=0),
        "bit_meta": {k: np.concatenate(v, axis=0) for k, v in bit_meta.items()},
        "ctrl_acts": np.concatenate(ctrl_acts_list, axis=0),
        "ctrl_meta": {k: np.concatenate(v, axis=0) for k, v in ctrl_meta.items()},
        "perbit_idx": pb_idx,
        "perbit_t5": perbit_t5,
        "perbit_t11": perbit_t11,
        "perbit_t_mid": t_mid,
        "perbit_t_end": t_end,
    }


def _encode_features_batched(model_dict: TopKSAE | TopKTranscoder, acts_np: np.ndarray, device: torch.device, bs: int = 4096) -> torch.Tensor:
    n = acts_np.shape[0]
    d_feat = model_dict.W_dec.shape[0]
    z_out = torch.empty((n, d_feat), dtype=torch.float32, device=device)
    with torch.no_grad():
        for s in range(0, n, bs):
            e = min(s + bs, n)
            xb = torch.from_numpy(acts_np[s:e].astype(np.float32)).to(device)
            _, zb, _ = model_dict(xb)
            z_out[s:e] = zb
    return z_out


def analyze_monosemanticity(
    model_dict: TopKSAE | TopKTranscoder,
    labeled: dict[str, Any],
    eff_ops: dict[str, np.ndarray],
    device: torch.device,
    *,
    loops_sample: Sequence[int],
    include_perbit: bool = True,
    token_scope: str = "both",  # "both", "bit", "ctrl"
) -> dict[str, Any]:
    """Compute held-out max one-vs-rest AUROC (signed & unsigned) and split-half F1 across concepts."""
    d_feat = model_dict.W_dec.shape[0]
    concept_groups: dict[str, dict[str, Any]] = {}

    def _score_matrix(
        Z: torch.Tensor,
        Y_np: np.ndarray,
        names: list[str],
        group_name: str,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if valid_mask is not None:
            idx = np.nonzero(valid_mask)[0]
            if idx.size < 32:
                return {"n_samples": int(idx.size), "skipped": True}
            Z_use = Z[torch.from_numpy(idx).to(device)]
            Y_use = Y_np[idx]
        else:
            Z_use = Z
            Y_use = Y_np

        active_mask = (Z_use > 0).any(dim=0)
        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
        n_act = int(act_idx.numel())
        if n_act == 0:
            return {"n_samples": int(Y_use.shape[0]), "n_active_features": 0}
        Z_act = Z_use[:, act_idx]
        Y_t = torch.from_numpy(Y_use.astype(np.uint8)).to(device)
        auc_mat = vectorized_auroc_matrix(Z_act, Y_t, nonnegative_sparse=True)  # [C, n_act]
        u_mat = np.maximum(auc_mat, 1.0 - auc_mat)

        # Best concept per active feature
        best_c_signed = auc_mat.argmax(axis=0)
        best_signed = auc_mat[best_c_signed, np.arange(n_act)]
        best_c_u = u_mat.argmax(axis=0)
        best_u = u_mat[best_c_u, np.arange(n_act)]

        # Best feature per concept + split-half F1 for top features
        per_concept = {}
        z_act_cpu = None
        top_feats = []
        for ci, cname in enumerate(names):
            bf = int(np.argmax(auc_mat[ci]))
            bu = int(np.argmax(u_mat[ci]))
            top_pos_auc = float(auc_mat[ci, bf])
            top_u_auc = float(u_mat[ci, bu])
            entry = {
                "best_feature_pos": int(act_idx[bf].item()),
                "best_pos_auroc": top_pos_auc,
                "best_unsigned_auroc": top_u_auc,
                "n_features_pos_gt_90": int((auc_mat[ci] > 0.90).sum()),
                "n_features_pos_gt_95": int((auc_mat[ci] > 0.95).sum()),
                "n_features_pos_gt_99": int((auc_mat[ci] > 0.99).sum()),
                "pos_rate": float(Y_use[:, ci].mean()),
            }
            if top_pos_auc > 0.85 or len(names) <= 16:
                if z_act_cpu is None:
                    z_act_cpu = Z_act.cpu().numpy()
                entry["split_half_f1_best_pos"] = float(best_f1_split_eval(z_act_cpu[:, bf], Y_use[:, ci], positive_dir=True))
            per_concept[cname] = entry
            if top_pos_auc > 0.85:
                top_feats.append({"concept": cname, "feature": int(act_idx[bf].item()), "pos_auroc": top_pos_auc})

        top_feats.sort(key=lambda r: -r["pos_auroc"])
        return {
            "group": group_name,
            "n_samples": int(Y_use.shape[0]),
            "n_concepts": len(names),
            "n_active_features": n_act,
            "feature_best_pos_auroc": _dist_summary(best_signed),
            "feature_best_unsigned_auroc": _dist_summary(best_u),
            "n_features_pos_auroc_gt_85": int((best_signed > 0.85).sum()),
            "n_features_pos_auroc_gt_90": int((best_signed > 0.90).sum()),
            "n_features_pos_auroc_gt_95": int((best_signed > 0.95).sum()),
            "n_features_pos_auroc_gt_99": int((best_signed > 0.99).sum()),
            "frac_active_pos_auroc_gt_90": float((best_signed > 0.90).mean()),
            "frac_active_pos_auroc_gt_95": float((best_signed > 0.95).mean()),
            "per_concept": per_concept,
            "top_monosemantic_examples": top_feats[:10],
        }

    # Analyze bit tokens
    if token_scope in ("both", "bit"):
        Zb = _encode_features_batched(model_dict, labeled["bit_acts"], device)
        bm = labeled["bit_meta"]
        # Universal bit concepts: local_y, local_a, local_b, local_G, local_P
        Y_univ = np.stack([bm["local_y"], bm["local_a"], bm["local_b"], bm["local_G"], bm["local_P"]], axis=1)
        concept_groups["bit_universal_abGPy"] = _score_matrix(
            Zb, Y_univ, ["local_y", "local_a", "local_b", "local_G", "local_P"], "bit_universal_abGPy"
        )
        # Reg index bits + RAW match on bit tokens
        reg_cols = []
        reg_names = []
        for rn in ("rd", "rs1", "rs2"):
            for bi in range(5):
                reg_cols.append((bm[rn] >> bi) & 1)
                reg_names.append(f"{rn}_b{bi}")
        for rwn in ("raw_rs1", "raw_rs2", "raw_any", "raw_prev"):
            reg_cols.append(bm[rwn])
            reg_names.append(rwn)
        concept_groups["bit_regs_and_raw"] = _score_matrix(
            Zb, np.stack(reg_cols, axis=1), reg_names, "bit_regs_and_raw"
        )
        # 16 RV32I opcode families on bit tokens (excluding op_cls == -1)
        Y_op = np.stack([(bm["op_cls"] == c).astype(np.uint8) for c in range(N_OPCODE_FAMILIES)], axis=1)
        concept_groups["bit_opcode_16"] = _score_matrix(
            Zb, Y_op, OPCODE_FAMILIES, "bit_opcode_16", valid_mask=(bm["op_cls"] >= 0)
        )
        # Loop phase & lane index
        Y_lp = np.stack([(bm["loop"] == t).astype(np.uint8) for t in loops_sample], axis=1)
        concept_groups["bit_loop_phase"] = _score_matrix(
            Zb, Y_lp, [f"t{t}" for t in loops_sample], "bit_loop_phase"
        )
        Y_ln = np.stack([(bm["lane"] == l).astype(np.uint8) for l in range(4)], axis=1)
        concept_groups["bit_lane_idx"] = _score_matrix(
            Zb, Y_ln, [f"lane{l}" for l in range(4)], "bit_lane_idx"
        )
        del Zb

    # Analyze ctrl tokens C_{w,0}
    if token_scope in ("both", "ctrl"):
        Zc = _encode_features_batched(model_dict, labeled["ctrl_acts"], device)
        cm = labeled["ctrl_meta"]
        Y_op_c = np.stack([(cm["op_cls"] == c).astype(np.uint8) for c in range(N_OPCODE_FAMILIES)], axis=1)
        concept_groups["ctrl_opcode_16"] = _score_matrix(
            Zc, Y_op_c, OPCODE_FAMILIES, "ctrl_opcode_16", valid_mask=(cm["op_cls"] >= 0)
        )
        reg_cols_c = []
        reg_names_c = []
        for rn in ("rd", "rs1", "rs2"):
            for bi in range(5):
                reg_cols_c.append((cm[rn] >> bi) & 1)
                reg_names_c.append(f"{rn}_b{bi}")
        for rwn in ("raw_rs1", "raw_rs2", "raw_any", "raw_prev"):
            reg_cols_c.append(cm[rwn])
            reg_names_c.append(rwn)
        concept_groups["ctrl_regs_and_raw"] = _score_matrix(
            Zc, np.stack(reg_cols_c, axis=1), reg_names_c, "ctrl_regs_and_raw"
        )
        Y_lp_c = np.stack([(cm["loop"] == t).astype(np.uint8) for t in loops_sample], axis=1)
        concept_groups["ctrl_loop_phase"] = _score_matrix(
            Zc, Y_lp_c, [f"t{t}" for t in loops_sample], "ctrl_loop_phase"
        )
        Y_ln_c = np.stack([(cm["lane"] == l).astype(np.uint8) for l in range(4)], axis=1)
        concept_groups["ctrl_lane_idx"] = _score_matrix(
            Zc, Y_ln_c, [f"lane{l}" for l in range(4)], "ctrl_lane_idx"
        )
        del Zc

    # Per-bit k=0..31 concepts on lane 0 (y[k] at t_end, a[k]/b[k]/G[k]/P[k] at t_mid)
    if include_perbit and token_scope in ("both", "bit"):
        pb_idx = labeled["perbit_idx"]
        n_pb = len(pb_idx)
        av0 = eff_ops["a_eff"][pb_idx, 0]
        bv0 = eff_ops["b_eff"][pb_idx, 0]
        yv0 = eff_ops["y_val"][pb_idx, 0]
        gv0 = eff_ops["g_val"][pb_idx, 0]
        pv0 = eff_ops["p_val"][pb_idx, 0]
        # Flatten [n_pb, 32, d] -> encode
        Z_t5 = _encode_features_batched(model_dict, labeled["perbit_t5"].reshape(-1, labeled["perbit_t5"].shape[-1]), device).view(n_pb, 32, d_feat)
        Z_t11 = _encode_features_batched(model_dict, labeled["perbit_t11"].reshape(-1, labeled["perbit_t11"].shape[-1]), device).view(n_pb, 32, d_feat)

        perbit_summary: dict[str, Any] = {}
        for cname, arr_v, Z_src, t_used in (
            ("y", yv0, Z_t11, labeled["perbit_t_end"]),
            ("a", av0, Z_t5, labeled["perbit_t_mid"]),
            ("b", bv0, Z_t5, labeled["perbit_t_mid"]),
            ("G", gv0, Z_t5, labeled["perbit_t_mid"]),
            ("P", pv0, Z_t5, labeled["perbit_t_mid"]),
        ):
            best_aucs = []
            best_f1s = []
            n_gt90 = 0
            for k in range(32):
                yk = ((arr_v >> k) & 1).astype(np.uint8)
                if yk.sum() < 4 or (n_pb - yk.sum()) < 4:
                    continue
                Zk = Z_src[:, k, :]
                act_m = (Zk > 0).any(dim=0)
                act_i = torch.nonzero(act_m, as_tuple=False).squeeze(1)
                if act_i.numel() == 0:
                    continue
                am = vectorized_auroc_matrix(
                    Zk[:, act_i],
                    torch.from_numpy(yk[:, None]).to(device),
                    nonnegative_sparse=True,
                )[0]
                bi = int(np.argmax(am))
                bau = float(am[bi])
                best_aucs.append(bau)
                if bau > 0.90:
                    n_gt90 += 1
                col_np = Zk[:, act_i[bi]].cpu().numpy()
                best_f1s.append(float(best_f1_split_eval(col_np, yk, positive_dir=True)))
            perbit_summary[f"{cname}_k0_31_t{t_used}"] = {
                "n_windows": int(n_pb),
                "n_bits_evaluated": len(best_aucs),
                "n_bits_with_feat_auroc_gt_90": n_gt90,
                "best_pos_auroc_across_bits": _dist_summary(np.array(best_aucs)),
                "best_split_half_f1_across_bits": _dist_summary(np.array(best_f1s)),
            }
        concept_groups["perbit_lane0_k0_31"] = perbit_summary
        del Z_t5, Z_t11

    return concept_groups


# ---------------------------------------------------------------------------
# Causal intervention runners (SAE residual substitution & Transcoder FFN replacement)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_w4_with_hooks(
    model: LainVW4Core,
    bt: dict[str, torch.Tensor],
    *,
    sae_hook: tuple[int, TopKSAE | None, int | None, str] | None = None,
    # (sublayer_idx, sae_or_none, target_loop_or_none, mode="sae"|"noise")
    noise_seed: int = 0,
    tc_map: dict[int, TopKTranscoder] | None = None,
    tc_target_loop: int | None = None,
    tc_ablate_features: dict[tuple[int, int], list[int]] | None = None,
    # key = (loop_or_-1_for_all, sublayer_idx) -> list of feature indices to zero
    tc_ablate_coords: dict[tuple[int, int], list[int]] | None = None,
) -> LainVW4Output:
    """Exact LainVW4Core forward with optional SAE residual substitution or FFN Transcoder replacement."""
    bsz = bt["pc_base"].shape[0]
    shifts = model._bit_shifts
    lanes = model._lane_ids
    loops = model.config.num_loops
    d = model.config.d_model

    inst_mem = model.encode_instructions(bt["insts"])
    ca_layer = model.sublayers[0].cross_attn
    assert ca_layer is not None
    pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)
    pc_lanes = (bt["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
    bit_state = (
        ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
        | (((bt["rs1_vals"].unsqueeze(-1) >> shifts) & 1).long() << 1)
        | (((bt["rs2_vals"].unsqueeze(-1) >> shifts) & 1).long() << 2)
    )
    w_bits = (
        model.bit_state_emb(bit_state)
        + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
        + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
    ).reshape(bsz, N_BIT_TOKENS, d)
    w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(bsz, N_CTRL_TOKENS, d)
    w_pc = model.pc_bit_emb(((bt["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(shifts).unsqueeze(0)
    w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
    w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
    w = w0
    w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
    loop_embs = model.loop_step_emb(model._loop_ids[:loops])

    gen = None
    if sae_hook is not None and sae_hook[3] == "noise":
        gen = torch.Generator(device=w.device)
        gen.manual_seed(noise_seed)

    for t in range(loops):
        if t > 0:
            w = w + w0_reinj
        w = w + loop_embs[t].view(1, 1, -1)
        for si, sub in enumerate(model.sublayers):
            if sub.cross_attn is not None and sub.norm_ca is not None:
                ca_out, _ = sub.cross_attn(sub.norm_ca(w), None, None, precomputed_kv=pre_ca_kv, need_weights=False)
                w = w + ca_out
            h_sa = sub.norm_sa(w)
            sa_out, _ = sub.self_attn(h_sa, h_sa, h_sa, need_weights=False)
            w = w + sa_out
            x_ln = sub.norm_ffn(w)

            use_tc = tc_map is not None and (si in tc_map) and (tc_target_loop is None or tc_target_loop == t)
            if use_tc:
                assert tc_map is not None
                tc = tc_map[si]
                z_pre = tc.encode_pre(x_ln)
                z = tc.topk_act(z_pre)
                if tc_ablate_features:
                    ab_ids = tc_ablate_features.get((-1, si), []) + tc_ablate_features.get((t, si), [])
                    if ab_ids:
                        z = z.clone()
                        z[:, :, ab_ids] = 0.0
                if tc_ablate_coords:
                    ab_c = tc_ablate_coords.get((t, si), [])
                    if ab_c:
                        z = z.clone()
                        z[:, :, ab_c] = 0.0
                y_ffn = z @ tc.W_dec + tc.b_out
            else:
                y_ffn = sub.ffn(x_ln)
            w = w + y_ffn

            if sae_hook is not None:
                s_si, s_model, s_loop, s_mode = sae_hook
                if si == s_si and (s_loop is None or s_loop == t):
                    assert s_model is not None
                    w_hat, _, _ = s_model(w)
                    if s_mode == "sae":
                        w = w_hat
                    elif s_mode == "noise":
                        # Matched per-token L2 error norm Gaussian noise control!
                        err_norm = (w_hat - w).norm(dim=-1, keepdim=True)
                        noise = torch.randn(w.shape, generator=gen, device=w.device, dtype=w.dtype)
                        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8) * err_norm
                        w = w + noise
                    else:
                        raise ValueError(f"Unknown sae_hook mode: {s_mode}")

    ro = model._readout(w)
    return LainVW4Output(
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


def eval_suite_metrics(
    model: LainVW4Core,
    batch_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 256,
    **hook_kwargs: Any,
) -> dict[str, Any]:
    n = int(batch_np["pc_base"].shape[0])
    chunks = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bt = numpy_w4_batch_to_torch(slice_batch(batch_np, slice(s, e)), device)
        out = run_w4_with_hooks(model, bt, **hook_kwargs)
        chunks.append(eval_output_arrays(model, out, bt))
    cat = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    res = {
        "n_windows": n,
        "all_ok": summarize_binary(cat["all_ok"]),
        "alu_ok": summarize_binary(cat["alu_ok"]),
        "pc_ok": summarize_binary(cat["pc_ok"]),
        "ctrl_ok": summarize_binary(cat["ctrl_ok"]),
        "mean_lane_bit_acc": float(cat["lane_alu_bit_acc"].mean()),
        "window_min_margin_mean": float(cat["window_min_margin"].mean()),
        "window_min_margin_min": float(cat["window_min_margin"].min()),
        "lane_alu_min_margin_mean": float(cat["lane_alu_min_margin"].mean()),
        "lane_alu_mean_margin_mean": float(cat["lane_alu_mean_margin"].mean()),
    }
    if "carry_len" in batch_np and bool((batch_np["carry_len"] >= 16).any()):
        m16 = batch_np["carry_len"] >= 16
        res["carry_ge16_all_ok"] = summarize_binary(cat["all_ok"][m16])
        res["carry_ge16_alu_ok"] = summarize_binary(cat["alu_ok"][m16])
        res["carry_ge16_bit_acc"] = float(cat["lane_alu_bit_acc"][m16].mean())
    if "raw_hops" in batch_np and int(batch_np["raw_hops"].max()) > 0:
        res["by_raw_hop"] = {}
        for h in sorted(set(batch_np["raw_hops"].tolist())):
            mh = batch_np["raw_hops"] == h
            res["by_raw_hop"][f"hop{h}"] = summarize_binary(cat["all_ok"][mh])
    return res


# ---------------------------------------------------------------------------
# Part 3A: Residual-Stream TopK Sparse Autoencoders
# ---------------------------------------------------------------------------


def run_part3a(
    model: LainVW4Core,
    train_np: dict[str, np.ndarray],
    eval_suites: dict[str, dict[str, np.ndarray]],
    eval_all_np: dict[str, np.ndarray],
    eval_eff_ops: dict[str, np.ndarray],
    dataset_meta: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
    out_dir: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    print("\n=== PART 3A: Residual-Stream TopK Sparse Autoencoders ===", flush=True)
    d = model.config.d_model
    d_sae = 2048  # 8x expansion
    k_sweep = [16, 32] if args.smoke else [16, 32, 64]
    loops_mono = (0, 5, 11) if args.smoke else (0, 2, 5, 8, 11)

    # Clean baseline on all 5 eval suites
    clean_baselines = {sname: eval_suite_metrics(model, sb, device) for sname, sb in eval_suites.items()}
    print(
        "  [clean] " + " ".join(f"{k}={v['all_ok']['rate']:.4f}" for k, v in clean_baselines.items()),
        flush=True,
    )

    results_saes: list[dict[str, Any]] = []
    train_steps_mixed = args.smoke_steps if args.smoke else 2400
    train_steps_spec = args.smoke_steps if args.smoke else 1800
    bs_train = 512 if args.smoke else 2048

    # Pool sizes per (window, loop)
    if args.smoke:
        tr_m, tr_b, tr_c = 4, 4, 4
        ev_m, ev_b, ev_c = 4, 4, 4
    else:
        tr_m, tr_b, tr_c = 16, 12, 8  # mixed=786k, bit=590k, ctrl=393k tokens (~905 MB fp16 in VRAM)
        ev_m, ev_b, ev_c = 16, 8, 8   # eval mixed=295k, bit=147k, ctrl=147k tokens

    # Representative causal evaluation batch (mix of suites or separate suites)
    causal_suites_sa = ["indep_alu_16cls", "raw_chains", "carry_add", "quicksort_elf", "p18118_bomb_elf"]

    for si in (0, 1):
        site_name = f"S{si}_post"
        print(f"\n  -- Collecting residual activations for {site_name} --", flush=True)
        tr_pools = collect_residual_site_pools(
            model, train_np, si, device,
            n_mixed_per_wl=tr_m, n_bit_per_wl=tr_b, n_ctrl_per_wl=tr_c,
            seed=20263500 + si,
        )
        ev_pools = collect_residual_site_pools(
            model, eval_all_np, si, device,
            n_mixed_per_wl=ev_m, n_bit_per_wl=ev_b, n_ctrl_per_wl=ev_c,
            seed=20264500 + si,
        )
        labeled = collect_labeled_eval_samples(
            model, eval_all_np, eval_eff_ops, si, device,
            mode="resid_post", loops_sample=loops_mono,
            n_bit_per_wl=(2 if args.smoke else 4), seed=20265500 + si,
        )

        # Configs: mixed k in {16, 32, (64)}, plus bit_only & ctrl_only at k=32
        cfgs = [("mixed", k, train_steps_mixed) for k in k_sweep]
        cfgs.append(("bit", 32, train_steps_spec))
        cfgs.append(("ctrl", 32, train_steps_spec))

        for scope, k, n_steps in cfgs:
            tag = f"{site_name}_{scope}_d{d_sae}_k{k}"
            x_tr = tr_pools[scope]
            x_ev = ev_pools[scope]
            b_dec_init = x_tr[: min(16384, x_tr.shape[0])].float().mean(dim=0)
            sae = TopKSAE(d, d_sae, k, b_dec_init=b_dec_init).to(device)
            tinfo = train_topk_dict(
                sae, x_tr, None,
                steps=n_steps, batch_size=bs_train, lr=2.5e-3,
                seed=20266000 + si * 100 + k + (0 if scope == "mixed" else (10 if scope == "bit" else 20)),
                label=tag,
            )
            recon = eval_dict_metrics(sae, x_ev)
            recon_pop = recon.pop("fire_counts")
            # Cross-domain reconstruction diagnostic for specialized SAEs
            cross_recon = {}
            if scope == "bit":
                cr = eval_dict_metrics(sae, ev_pools["ctrl"])
                cr.pop("fire_counts")
                cross_recon["on_ctrl"] = cr
            elif scope == "ctrl":
                cr = eval_dict_metrics(sae, ev_pools["bit"])
                cr.pop("fire_counts")
                cross_recon["on_bit"] = cr

            # Held-out monosemanticity
            mono_scope = "both" if scope == "mixed" else scope
            mono = analyze_monosemanticity(
                sae, labeled, eval_eff_ops, device,
                loops_sample=loops_mono,
                include_perbit=(scope in ("mixed", "bit") and k == 32),
                token_scope=mono_scope,
            )

            # Causal substitution test ONLY for mixed SAEs (all 172 tokens)
            causal: dict[str, Any] = {}
            if scope == "mixed":
                # 1. ALL 12 loops substitution on all 5 suites + matched-L2 noise control
                all_loops_sae = {}
                all_loops_noise = {}
                for sname in causal_suites_sa:
                    all_loops_sae[sname] = eval_suite_metrics(
                        model, eval_suites[sname], device,
                        sae_hook=(si, sae, None, "sae"),
                    )
                    all_loops_noise[sname] = eval_suite_metrics(
                        model, eval_suites[sname], device,
                        sae_hook=(si, sae, None, "noise"),
                        noise_seed=20267000 + si * 100 + k,
                    )
                causal["all_12_loops_sae"] = all_loops_sae
                causal["all_12_loops_matched_noise"] = all_loops_noise

                # 2. Single-loop substitution curve across t = 0..11 on indep_alu + carry_add + raw_chains
                #    (plus matched-L2 noise control on raw_chains & carry_add at k=32 for clean comparison)
                single_loop_curve = []
                loop_eval_batch = eval_all_np if args.smoke else slice_batch(eval_suites["indep_alu_16cls"], slice(0, 256))
                loop_raw_batch = eval_suites["raw_chains"] if args.smoke else slice_batch(eval_suites["raw_chains"], slice(0, 256))
                for t in range(model.config.num_loops):
                    m_alu = eval_suite_metrics(model, loop_eval_batch, device, sae_hook=(si, sae, t, "sae"))
                    m_raw = eval_suite_metrics(model, loop_raw_batch, device, sae_hook=(si, sae, t, "sae"))
                    row = {
                        "loop": t,
                        "indep_alu_all_ok": m_alu["all_ok"],
                        "indep_alu_min_margin_mean": m_alu["window_min_margin_mean"],
                        "raw_all_ok": m_raw["all_ok"],
                        "raw_min_margin_mean": m_raw["window_min_margin_mean"],
                    }
                    if k == 32:
                        mn_raw = eval_suite_metrics(
                            model, loop_raw_batch, device, sae_hook=(si, sae, t, "noise"),
                            noise_seed=20267500 + si * 100 + t,
                        )
                        row["raw_matched_noise_all_ok"] = mn_raw["all_ok"]
                        row["raw_matched_noise_min_margin_mean"] = mn_raw["window_min_margin_mean"]
                    single_loop_curve.append(row)
                causal["single_loop_curve"] = single_loop_curve

                print(
                    f"  [causal {tag}] R2={recon['explained_variance_r2']:.4f} cos={recon['cosine_sim']:.4f} "
                    f"dead={recon['dead_frac']:.3f} | ALL12 raw={all_loops_sae['raw_chains']['all_ok']['rate']:.3f} "
                    f"(noise={all_loops_noise['raw_chains']['all_ok']['rate']:.3f}) "
                    f"car={all_loops_sae['carry_add']['all_ok']['rate']:.3f} "
                    f"qs={all_loops_sae['quicksort_elf']['all_ok']['rate']:.3f}",
                    flush=True,
                )

            # Save checkpoint for mixed k=32 (compact ~4 MB fp16/fp32)
            if scope == "mixed" and k in (16, 32) and not args.no_save_ckpt:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "type": "TopKSAE",
                        "site": site_name,
                        "scope": scope,
                        "d_in": d,
                        "d_sae": d_sae,
                        "k": k,
                        "state_dict": {kk: vv.cpu() for kk, vv in sae.state_dict().items()},
                    },
                    ckpt_dir / f"sae_{tag}.pt",
                )

            results_saes.append({
                "tag": tag,
                "site": site_name,
                "sublayer": si,
                "scope": scope,
                "d_in": d,
                "d_sae": d_sae,
                "expansion": d_sae / d,
                "k": k,
                "is_primary_sweep": k in (16, 32),
                "train": tinfo,
                "reconstruction": recon,
                "cross_domain_reconstruction": cross_recon,
                "fire_count_quantiles": {
                    "min": int(recon_pop.min()),
                    "median": float(np.median(recon_pop)),
                    "p95": float(np.percentile(recon_pop, 95)),
                    "max": int(recon_pop.max()),
                },
                "monosemanticity": mono,
                "causal_substitution": causal,
            })
            del sae

        del tr_pools, ev_pools, labeled
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "experiment": "part3a_residual_topk_sae",
        "checkpoint": DEFAULT_CKPT,
        "model_config": {
            "d_model": model.config.d_model,
            "d_ff_actual": model.config.d_ff,
            "n_heads": model.config.n_heads,
            "body_layers": model.config.body_layers,
            "num_loops": model.config.num_loops,
            "note_d_ff": "Checkpoint actual d_ff is 688 (SwiGLU), not 1024.",
        },
        "precision": "fp32 (activations cached in fp16)",
        "dataset": dataset_meta,
        "token_pool_counts_per_window_loop": {"mixed": tr_m, "bit": tr_b, "ctrl": tr_c},
        "eval_pool_counts_per_window_loop": {"mixed": ev_m, "bit": ev_b, "ctrl": ev_c},
        "clean_baselines": clean_baselines,
        "saes": results_saes,
    }
    _save_json(out_dir / "part3_sae_residual.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Part 3B: FFN TopK Transcoders & Superposition vs SwiGLU Neuron Comparison
# ---------------------------------------------------------------------------


@torch.no_grad()
def _collect_neuron_and_tc_comparison_data(
    model: LainVW4Core,
    eval_16_np: dict[str, np.ndarray],
    eval_carry_np: dict[str, np.ndarray],
    eff_16: dict[str, np.ndarray],
    eff_carry: dict[str, np.ndarray],
    tc_map_best: dict[int, TopKTranscoder],
    device: torch.device,
    *,
    loops_eval: Sequence[int],
) -> dict[str, Any]:
    """Compare raw SwiGLU gate neurons (d_ff=688) vs Transcoder sparse features on identical held-out data."""
    d_ff = model.config.d_ff
    n16 = int(eval_16_np["pc_base"].shape[0])
    ncar = int(eval_carry_np["pc_base"].shape[0])
    loops = model.config.num_loops
    loops_set = set(loops_eval)

    # 1. Opcode selectivity on 16-class corpus (lane 0 C0 token AND lane 0 B0_mean AND lane 0 random bit token)
    def _run_batch_collect(bnp: dict[str, np.ndarray], lane0_bits_only: bool) -> dict[tuple[int, int], dict[str, np.ndarray]]:
        n = int(bnp["pc_base"].shape[0])
        bufs: dict[tuple[int, int], dict[str, list[np.ndarray]]] = {
            (si, t): {"gate_c0": [], "tc_c0": [], "gate_bmean": [], "tc_bmean": [], "gate_bit": [], "tc_bit": []}
            for si in (0, 1)
            for t in loops_eval
        }
        for s in range(0, n, 128):
            e = min(s + 128, n)
            bt = numpy_w4_batch_to_torch(slice_batch(bnp, slice(s, e)), device)
            bsz = e - s
            inst_mem = model.encode_instructions(bt["insts"])
            ca_layer = model.sublayers[0].cross_attn
            assert ca_layer is not None
            pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)
            shifts = model._bit_shifts
            lanes = model._lane_ids
            pc_lanes = (bt["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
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
            w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(bsz, N_CTRL_TOKENS, model.config.d_model)
            w_pc = model.pc_bit_emb(((bt["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(shifts).unsqueeze(0)
            w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
            w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)
            w = w0
            w0_reinj = model.reinjection_proj(w0) * model.reinjection_gate
            loop_embs = model.loop_step_emb(model._loop_ids[:loops])

            for t in range(loops):
                if t > 0:
                    w = w + w0_reinj
                w = w + loop_embs[t].view(1, 1, -1)
                for si, sub in enumerate(model.sublayers):
                    if sub.cross_attn is not None and sub.norm_ca is not None:
                        ca_out, _ = sub.cross_attn(sub.norm_ca(w), None, None, precomputed_kv=pre_ca_kv, need_weights=False)
                        w = w + ca_out
                    h_sa = sub.norm_sa(w)
                    sa_out, _ = sub.self_attn(h_sa, h_sa, h_sa, need_weights=False)
                    w = w + sa_out
                    x_ln = sub.norm_ffn(w)
                    x1, x2 = sub.ffn.w12(x_ln).chunk(2, dim=-1)
                    gate = F.silu(x1) * x2
                    y_ffn = sub.ffn.drop(sub.ffn.w3(sub.ffn.drop(gate)))
                    if t in loops_set:
                        tc = tc_map_best[si]
                        if not lane0_bits_only:
                            bufs[(si, t)]["gate_c0"].append(gate[:, N_BIT_TOKENS, :].cpu().numpy().astype(np.float16))
                            bufs[(si, t)]["gate_bmean"].append(gate[:, :32, :].mean(dim=1).cpu().numpy().astype(np.float16))
                            _, z_c0, _ = tc(x_ln[:, N_BIT_TOKENS, :])
                            _, z_b32, _ = tc(x_ln[:, :32, :])
                            bufs[(si, t)]["tc_c0"].append(z_c0.cpu().numpy().astype(np.float16))
                            bufs[(si, t)]["tc_bmean"].append(z_b32.mean(dim=1).cpu().numpy().astype(np.float16))
                        else:
                            # Collect all 32 bit tokens of the lane carrying the carry-chain ADD
                            bufs[(si, t)]["gate_bit"].append(gate[:, :128, :].cpu().numpy().astype(np.float16))
                            _, z_b128, _ = tc(x_ln[:, :128, :])
                            bufs[(si, t)]["tc_bit"].append(z_b128.cpu().numpy().astype(np.float16))
                    w = w + y_ffn

        out_buf: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        for key, dvals in bufs.items():
            out_buf[key] = {k: np.concatenate(v, axis=0) for k, v in dvals.items() if len(v) > 0}
        return out_buf

    print("  [3B-compare] Collecting SwiGLU vs Transcoder activations on identical held-out sets...", flush=True)
    d16 = _run_batch_collect(eval_16_np, lane0_bits_only=False)
    labels_16 = eff_16["op_cls"][:, 0]
    Y16 = np.stack([(labels_16 == c).astype(np.uint8) for c in range(N_OPCODE_FAMILIES)], axis=1)
    # Selection split for causal clamping (stratified first half vs second half per class)
    sel_mask = np.zeros(n16, dtype=bool)
    for c in range(N_OPCODE_FAMILIES):
        ci = np.nonzero(labels_16 == c)[0]
        sel_mask[ci[: len(ci) // 2]] = True
    test_mask = ~sel_mask

    opcode_comparison = []
    # Also accumulate per-(sublayer, feature) selectivity across loops for clamping
    tc_opcode_scores: dict[tuple[int, int], np.ndarray] = {}  # (si, c) -> max unsigned/pos auc across loops on C0

    for si in (0, 1):
        for t in loops_eval:
            row: dict[str, Any] = {"sublayer": si, "loop": t}
            for site_lbl, g_key, t_key in (("C0", "gate_c0", "tc_c0"), ("B0_mean", "gate_bmean", "tc_bmean")):
                Xg = d16[(si, t)][g_key].astype(np.float32)
                Xt = d16[(si, t)][t_key].astype(np.float32)

                # Raw SwiGLU (signed -> nonnegative_sparse=False)
                eta_g = anova_eta2_vectorized(Xg[sel_mask], labels_16[sel_mask], N_OPCODE_FAMILIES)
                auc_g = vectorized_auroc_matrix(
                    torch.from_numpy(Xg[sel_mask]).to(device),
                    torch.from_numpy(Y16[sel_mask]).to(device),
                    nonnegative_sparse=False,
                )
                ug = np.maximum(auc_g, 1.0 - auc_g)
                best_ug = ug.max(axis=0)

                # Transcoder sparse features
                Xt_sel = Xt[sel_mask]
                act_m = (Xt_sel > 0).any(axis=0)
                act_i = np.nonzero(act_m)[0]
                eta_t = anova_eta2_vectorized(Xt_sel[:, act_i], labels_16[sel_mask], N_OPCODE_FAMILIES) if act_i.size > 0 else np.zeros(0)
                auc_t_full = np.full((N_OPCODE_FAMILIES, Xt.shape[1]), 0.5, dtype=np.float64)
                if act_i.size > 0:
                    auc_t = vectorized_auroc_matrix(
                        torch.from_numpy(Xt_sel[:, act_i]).to(device),
                        torch.from_numpy(Y16[sel_mask]).to(device),
                        nonnegative_sparse=True,
                    )
                    auc_t_full[:, act_i] = auc_t
                    ut = np.maximum(auc_t, 1.0 - auc_t)
                    best_ut = ut.max(axis=0)
                    best_pt = auc_t.max(axis=0)
                else:
                    best_ut = np.zeros(0)
                    best_pt = np.zeros(0)

                if site_lbl == "C0":
                    for c in range(N_OPCODE_FAMILIES):
                        prev = tc_opcode_scores.get((si, c))
                        cur = auc_t_full[c]
                        tc_opcode_scores[(si, c)] = cur if prev is None else np.maximum(prev, cur)

                row[site_lbl] = {
                    "swiglu_d_ff": int(d_ff),
                    "swiglu_eta2": _dist_summary(eta_g),
                    "swiglu_max_unsigned_auroc": _dist_summary(best_ug),
                    "swiglu_n_gt_90": int((best_ug > 0.90).sum()),
                    "swiglu_n_gt_95": int((best_ug > 0.95).sum()),
                    "swiglu_n_gt_99": int((best_ug > 0.99).sum()),
                    "swiglu_frac_gt_95": float((best_ug > 0.95).mean()),
                    "tc_d_tc": int(Xt.shape[1]),
                    "tc_n_active": int(act_i.size),
                    "tc_eta2": _dist_summary(eta_t),
                    "tc_max_unsigned_auroc": _dist_summary(best_ut),
                    "tc_max_pos_auroc": _dist_summary(best_pt),
                    "tc_n_pos_gt_90": int((best_pt > 0.90).sum()),
                    "tc_n_pos_gt_95": int((best_pt > 0.95).sum()),
                    "tc_n_pos_gt_99": int((best_pt > 0.99).sum()),
                    "tc_frac_active_pos_gt_95": float((best_pt > 0.95).mean()) if best_pt.size > 0 else 0.0,
                    "tc_frac_active_unsigned_gt_95": float((best_ut > 0.95).mean()) if best_ut.size > 0 else 0.0,
                }
            opcode_comparison.append(row)
    del d16

    # 2. Carry-signal (G, P) selectivity on carry_add corpus (all 4*32 bit slots!)
    dcar = _run_batch_collect(eval_carry_np, lane0_bits_only=True)
    # Build G and P ground truth [ncar, 128]
    g_bits = np.zeros((ncar, 128), dtype=np.uint8)
    p_bits = np.zeros((ncar, 128), dtype=np.uint8)
    for ln in range(4):
        for bp in range(32):
            g_bits[:, ln * 32 + bp] = ((eff_carry["g_val"][:, ln] >> bp) & 1).astype(np.uint8)
            p_bits[:, ln * 32 + bp] = ((eff_carry["p_val"][:, ln] >> bp) & 1).astype(np.uint8)
    # Subsample 8192 (window, bit_slot) pairs for speed & split half/half
    rng_c = np.random.default_rng(20268000)
    flat_n = ncar * 128
    sample_sz = min(8192, flat_n)
    pick = rng_c.choice(flat_n, size=sample_sz, replace=False)
    sel_c = pick[: sample_sz // 2]
    # Flatten G, P
    g_flat = g_bits.reshape(-1)[sel_c]
    p_flat = p_bits.reshape(-1)[sel_c]
    Ygp = np.stack([g_flat, p_flat], axis=1)

    carry_comparison = []
    tc_gp_scores: dict[int, np.ndarray] = {}
    for si in (0, 1):
        for t in loops_eval:
            Xg = dcar[(si, t)]["gate_bit"].reshape(flat_n, d_ff)[sel_c].astype(np.float32)
            Xt_all = dcar[(si, t)]["tc_bit"].reshape(flat_n, tc_map_best[si].d_tc)
            Xt = Xt_all[sel_c].astype(np.float32)

            auc_g = vectorized_auroc_matrix(
                torch.from_numpy(Xg).to(device), torch.from_numpy(Ygp).to(device), nonnegative_sparse=False
            )
            ug = np.maximum(auc_g, 1.0 - auc_g)
            act_i = np.nonzero((Xt > 0).any(axis=0))[0]
            auc_t_full = np.full((2, Xt.shape[1]), 0.5, dtype=np.float64)
            if act_i.size > 0:
                auc_t = vectorized_auroc_matrix(
                    torch.from_numpy(Xt[:, act_i]).to(device), torch.from_numpy(Ygp).to(device), nonnegative_sparse=True
                )
                auc_t_full[:, act_i] = auc_t
                ut = np.maximum(auc_t, 1.0 - auc_t)
                gp_max_t = auc_t_full.max(axis=0)
            else:
                ut = np.zeros((2, 0))
                gp_max_t = np.zeros(Xt.shape[1])

            prev = tc_gp_scores.get(si)
            tc_gp_scores[si] = gp_max_t if prev is None else np.maximum(prev, gp_max_t)

            carry_comparison.append({
                "sublayer": si,
                "loop": t,
                "n_bit_tokens": int(len(sel_c)),
                "swiglu_G_max_unsigned_auroc": float(ug[0].max()),
                "swiglu_P_max_unsigned_auroc": float(ug[1].max()),
                "swiglu_G_n_gt_85": int((ug[0] > 0.85).sum()),
                "swiglu_P_n_gt_85": int((ug[1] > 0.85).sum()),
                "swiglu_G_n_gt_90": int((ug[0] > 0.90).sum()),
                "swiglu_P_n_gt_90": int((ug[1] > 0.90).sum()),
                "tc_n_active": int(act_i.size),
                "tc_G_max_pos_auroc": float(auc_t_full[0].max()),
                "tc_P_max_pos_auroc": float(auc_t_full[1].max()),
                "tc_G_n_pos_gt_85": int((auc_t_full[0] > 0.85).sum()),
                "tc_P_n_pos_gt_85": int((auc_t_full[1] > 0.85).sum()),
                "tc_G_n_pos_gt_90": int((auc_t_full[0] > 0.90).sum()),
                "tc_P_n_pos_gt_90": int((auc_t_full[1] > 0.90).sum()),
                "tc_G_n_unsigned_gt_90": int((ut[0] > 0.90).sum()) if ut.size > 0 else 0,
                "tc_P_n_unsigned_gt_90": int((ut[1] > 0.90).sum()) if ut.size > 0 else 0,
            })
    del dcar

    return {
        "opcode_comparison": opcode_comparison,
        "carry_gp_comparison": carry_comparison,
        "sel_mask_16cls": sel_mask,
        "test_mask_16cls": test_mask,
        "tc_opcode_scores": tc_opcode_scores,
        "tc_gp_scores": tc_gp_scores,
    }


def run_part3b(
    model: LainVW4Core,
    train_np: dict[str, np.ndarray],
    eval_suites: dict[str, dict[str, np.ndarray]],
    eval_all_np: dict[str, np.ndarray],
    eval_eff_ops: dict[str, np.ndarray],
    dataset_meta: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
    out_dir: Path,
    ckpt_dir: Path,
) -> tuple[dict[str, Any], dict[int, TopKTranscoder]]:
    print("\n=== PART 3B: FFN TopK Transcoders ===", flush=True)
    d = model.config.d_model
    d_ff = model.config.d_ff
    clean_baselines = {sname: eval_suite_metrics(model, sb, device) for sname, sb in eval_suites.items()}

    if args.smoke:
        tr_m, ev_m = 4, 4
        tc_grid = [(1024, 16, args.smoke_steps), (2048, 32, args.smoke_steps)]
        loops_cmp = (0, 5, 11)
    else:
        tr_m, ev_m = 16, 16  # 786k train tokens (x+y ~804MB fp16), 295k eval tokens (~302MB fp16)
        tc_grid = [
            (1024, 16, 2200),
            (1024, 32, 2200),
            (2048, 16, 2400),
            (2048, 32, 2400),
            (2048, 64, 2400),  # diagnostic Pareto point
        ]
        loops_cmp = (0, 1, 3, 5, 8, 11)
    bs_train = 512 if args.smoke else 2048

    trained_tcs: dict[tuple[int, int, int], TopKTranscoder] = {}  # (si, d_tc, k) -> tc
    tc_entries: list[dict[str, Any]] = []

    for si in (0, 1):
        site_name = f"S{si}_ffn"
        print(f"\n  -- Collecting FFN I/O activations for {site_name} (actual d_ff={d_ff}) --", flush=True)
        x_tr, y_tr = collect_ffn_io_pools(model, train_np, si, device, n_mixed_per_wl=tr_m, seed=20263600 + si)
        x_ev, y_ev = collect_ffn_io_pools(model, eval_all_np, si, device, n_mixed_per_wl=ev_m, seed=20264600 + si)
        b_in_init = x_tr[: min(16384, x_tr.shape[0])].float().mean(dim=0)
        b_out_init = y_tr[: min(16384, y_tr.shape[0])].float().mean(dim=0)

        for d_tc, k, n_steps in tc_grid:
            tag = f"{site_name}_d{d_tc}_k{k}"
            tc = TopKTranscoder(d, d, d_tc, k, b_in_init=b_in_init, b_out_init=b_out_init).to(device)
            tinfo = train_topk_dict(
                tc, x_tr, y_tr,
                steps=n_steps, batch_size=bs_train, lr=3e-3,
                seed=20266500 + si * 1000 + d_tc + k,
                label=tag,
            )
            approx = eval_dict_metrics(tc, x_ev, y_ev)
            fire_cnt = approx.pop("fire_counts")

            # Single-sublayer replacement eval on all 5 suites
            repl_only = {
                sname: eval_suite_metrics(model, sb, device, tc_map={si: tc})
                for sname, sb in eval_suites.items()
            }
            print(
                f"  [tc-only {tag}] R2={approx['explained_variance_r2']:.4f} cos={approx['cosine_sim']:.4f} "
                f"dead={approx['dead_frac']:.3f} | alu={repl_only['indep_alu_16cls']['all_ok']['rate']:.3f} "
                f"raw={repl_only['raw_chains']['all_ok']['rate']:.3f} "
                f"car={repl_only['carry_add']['all_ok']['rate']:.3f} "
                f"qs={repl_only['quicksort_elf']['all_ok']['rate']:.3f}",
                flush=True,
            )

            trained_tcs[(si, d_tc, k)] = tc
            tc_entries.append({
                "tag": tag,
                "site": site_name,
                "sublayer": si,
                "input_site": f"sublayers[{si}].norm_ffn(w_after_attn)",
                "target_site": f"sublayers[{si}].ffn(sublayers[{si}].norm_ffn(w_after_attn))",
                "d_in": d,
                "d_out": d,
                "d_tc": d_tc,
                "k": k,
                "is_primary_sweep": (d_tc in (1024, 2048) and k in (16, 32)),
                "train": tinfo,
                "approx_quality": approx,
                "fire_count_quantiles": {
                    "min": int(fire_cnt.min()),
                    "median": float(np.median(fire_cnt)),
                    "p95": float(np.percentile(fire_cnt, 95)),
                    "max": int(fire_cnt.max()),
                },
                "causal_single_sublayer_all_loops": repl_only,
            })

            if (d_tc == 2048 and k in (32, 64)) and not args.no_save_ckpt:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "type": "TopKTranscoder",
                        "site": site_name,
                        "d_in": d,
                        "d_out": d,
                        "d_tc": d_tc,
                        "k": k,
                        "state_dict": {kk: vv.cpu() for kk, vv in tc.state_dict().items()},
                    },
                    ckpt_dir / f"tc_{tag}.pt",
                )

        del x_tr, y_tr, x_ev, y_ev
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Joint BOTH S0+S1 replacement for every (d_tc, k) config!
    joint_repl: list[dict[str, Any]] = []
    for d_tc, k, _ in tc_grid:
        tc_both = {0: trained_tcs[(0, d_tc, k)], 1: trained_tcs[(1, d_tc, k)]}
        by_suite = {
            sname: eval_suite_metrics(model, sb, device, tc_map=tc_both)
            for sname, sb in eval_suites.items()
        }
        # Single-loop replacement curve across t=0..11 on primary config (d_tc=2048, k=32 or max)
        single_loop = []
        if d_tc == 2048 and k in (32, 64):
            b_alu = eval_suites["indep_alu_16cls"] if args.smoke else slice_batch(eval_suites["indep_alu_16cls"], slice(0, 256))
            b_raw = eval_suites["raw_chains"] if args.smoke else slice_batch(eval_suites["raw_chains"], slice(0, 256))
            b_car = eval_suites["carry_add"] if args.smoke else slice_batch(eval_suites["carry_add"], slice(0, 256))
            for t in range(model.config.num_loops):
                ma = eval_suite_metrics(model, b_alu, device, tc_map=tc_both, tc_target_loop=t)
                mr = eval_suite_metrics(model, b_raw, device, tc_map=tc_both, tc_target_loop=t)
                mc = eval_suite_metrics(model, b_car, device, tc_map=tc_both, tc_target_loop=t)
                single_loop.append({
                    "loop": t,
                    "indep_alu_all_ok": ma["all_ok"],
                    "raw_all_ok": mr["all_ok"],
                    "carry_all_ok": mc["all_ok"],
                    "carry_min_margin_mean": mc["window_min_margin_mean"],
                })
        joint_repl.append({
            "d_tc": d_tc,
            "k": k,
            "by_suite": by_suite,
            "single_loop_both_replacement": single_loop,
        })
        print(
            f"  [tc-BOTH d={d_tc} k={k}] alu={by_suite['indep_alu_16cls']['all_ok']['rate']:.3f} "
            f"raw={by_suite['raw_chains']['all_ok']['rate']:.3f} "
            f"car={by_suite['carry_add']['all_ok']['rate']:.3f} "
            f"qs={by_suite['quicksort_elf']['all_ok']['rate']:.3f} "
            f"bomb={by_suite['p18118_bomb_elf']['all_ok']['rate']:.3f}",
            flush=True,
        )

    # Pick best causal-retention (d_tc=2048, k=32) for standard comparison & clamping;
    # also pass best overall (highest mean suite accuracy among d_tc=2048) to Part 3C!
    primary_key = (2048, 32)
    tc_primary = {0: trained_tcs[(0, *primary_key)], 1: trained_tcs[(1, *primary_key)]}
    best_joint = max(
        [j for j in joint_repl if j["d_tc"] == 2048],
        key=lambda j: np.mean([j["by_suite"][s]["alu_ok"]["rate"] for s in eval_suites]),
    )
    tc_best_for_trace = {0: trained_tcs[(0, best_joint["d_tc"], best_joint["k"])], 1: trained_tcs[(1, best_joint["d_tc"], best_joint["k"])]}

    # Superposition vs SwiGLU neuron basis comparison on identical held-out sets
    eff_16 = _extract_effective_operands(eval_suites["indep_alu_16cls"])
    eff_car = _extract_effective_operands(eval_suites["carry_add"])
    cmp_res = _collect_neuron_and_tc_comparison_data(
        model, eval_suites["indep_alu_16cls"], eval_suites["carry_add"],
        eff_16, eff_car, tc_primary, device, loops_eval=loops_cmp,
    )

    # Causal Transcoder feature clamping/ablation inside the TC-substituted model!
    print("  [3B-clamp] Running selective opcode & carry Transcoder feature ablations...", flush=True)
    test_mask_16 = cmp_res["test_mask_16cls"]
    labels_16 = eff_16["op_cls"][:, 0]
    ev16_test = slice_batch(eval_suites["indep_alu_16cls"], test_mask_16)
    labels_16_test = labels_16[test_mask_16]

    # Measure per-sample lane-0 exact match helper
    @torch.no_grad()
    def _eval_lane0_ok(bnp: dict[str, np.ndarray], ablate_map: dict[tuple[int, int], list[int]] | None = None) -> np.ndarray:
        n = int(bnp["pc_base"].shape[0])
        oks = []
        for s in range(0, n, 256):
            e = min(s + 256, n)
            bt = numpy_w4_batch_to_torch(slice_batch(bnp, slice(s, e)), device)
            out = run_w4_with_hooks(model, bt, tc_map=tc_primary, tc_ablate_features=ablate_map)
            ea = eval_output_arrays(model, out, bt)
            # Lane 0 ALU + ctrl + pc exact match
            l0_alu = (~bt["alu_out_valid"][:, 0].cpu().numpy()) | (ea["lane_alu_ok"][:, 0] == 1)
            l0_mw = (~bt["mem_wdata_valid"][:, 0].cpu().numpy()) | (ea["pred_mem_wdata"][:, 0] == bt["mem_wdata"][:, 0].cpu().numpy())
            l0_ctrl = (
                (ea["pred_commit"][:, 0] == bt["commit"][:, 0].cpu().numpy())
                & (ea["pred_next_pc"] == bt["next_pc"].cpu().numpy())
            )
            oks.append((l0_alu & l0_mw & l0_ctrl).astype(np.uint8))
        return np.concatenate(oks, axis=0)

    tc_base_16_ok = _eval_lane0_ok(ev16_test, None)
    clamp_opcode_results = []
    target_ops = ["ADD", "SUB", "XOR_XORI", "SLL_SLLI", "SLT_SLTU", "BEQ_BNE", "LOAD", "STORE"]
    rng_ab = np.random.default_rng(20268500)
    k_clamp = 8 if args.smoke else 16
    for oname in target_ops:
        cid = OPCODE_FAMILIES.index(oname)
        # Pick top k_clamp/2 features from S0 and k_clamp/2 from S1 on selection split (NO test leakage!)
        ab_map: dict[tuple[int, int], list[int]] = {}
        k_half = k_clamp // 2
        for si in (0, 1):
            sc = cmp_res["tc_opcode_scores"][(si, cid)]
            top_ids = np.argsort(-sc)[:k_half].tolist()
            ab_map[(-1, si)] = top_ids
        ab_ok = _eval_lane0_ok(ev16_test, ab_map)
        tgt_m = labels_16_test == cid
        oth_m = ~tgt_m
        # Random control (5 draws of k_half active features per sublayer)
        rand_tgt_rates = []
        rand_oth_rates = []
        for _ in range(5):
            rmap = {(-1, si): rng_ab.choice(2048, size=k_half, replace=False).tolist() for si in (0, 1)}
            rok = _eval_lane0_ok(ev16_test, rmap)
            rand_tgt_rates.append(float(rok[tgt_m].mean()))
            rand_oth_rates.append(float(rok[oth_m].mean()))
        clamp_opcode_results.append({
            "opcode": oname,
            "k_ablated_total": k_clamp,
            "n_target": int(tgt_m.sum()),
            "n_other": int(oth_m.sum()),
            "tc_base_target_ok": summarize_binary(tc_base_16_ok[tgt_m]),
            "tc_base_other_ok": summarize_binary(tc_base_16_ok[oth_m]),
            "ablated_target_ok": summarize_binary(ab_ok[tgt_m]),
            "ablated_other_ok": summarize_binary(ab_ok[oth_m]),
            "target_drop": float(tc_base_16_ok[tgt_m].mean() - ab_ok[tgt_m].mean()),
            "other_drop": float(tc_base_16_ok[oth_m].mean() - ab_ok[oth_m].mean()),
            "random_ctrl_target_mean": float(np.mean(rand_tgt_rates)),
            "random_ctrl_other_mean": float(np.mean(rand_oth_rates)),
            "ablated_feature_ids": {"S0": ab_map[(-1, 0)], "S1": ab_map[(-1, 1)]},
        })

    # Carry-selective (G/P) ablation on carry_add (L>=16) vs bitwise XOR/OR/AND (non-carry control)
    car_np = eval_suites["carry_add"]
    m_ge16 = car_np["carry_len"] >= 16
    car_ge16_np = slice_batch(car_np, m_ge16) if m_ge16.any() else car_np
    bw_mask = np.isin(labels_16_test, [OPCODE_FAMILIES.index("XOR_XORI"), OPCODE_FAMILIES.index("OR_ORI"), OPCODE_FAMILIES.index("AND_ANDI")])
    ev_bw_np = slice_batch(ev16_test, bw_mask)

    base_car_m = eval_suite_metrics(model, car_ge16_np, device, tc_map=tc_primary)
    base_bw_m = eval_suite_metrics(model, ev_bw_np, device, tc_map=tc_primary)
    carry_clamp_results = []
    for k_c in ([8] if args.smoke else [8, 16, 32]):
        kh = k_c // 2
        ab_map = {(-1, si): np.argsort(-cmp_res["tc_gp_scores"][si])[:kh].tolist() for si in (0, 1)}
        m_c = eval_suite_metrics(model, car_ge16_np, device, tc_map=tc_primary, tc_ablate_features=ab_map)
        m_b = eval_suite_metrics(model, ev_bw_np, device, tc_map=tc_primary, tc_ablate_features=ab_map)
        rc_rates = []
        rb_rates = []
        for _ in range(5):
            rm = {(-1, si): rng_ab.choice(2048, size=kh, replace=False).tolist() for si in (0, 1)}
            rc_rates.append(eval_suite_metrics(model, car_ge16_np, device, tc_map=tc_primary, tc_ablate_features=rm)["alu_ok"]["rate"])
            rb_rates.append(eval_suite_metrics(model, ev_bw_np, device, tc_map=tc_primary, tc_ablate_features=rm)["alu_ok"]["rate"])
        carry_clamp_results.append({
            "k_ablated_total": k_c,
            "tc_base_carry_ge16_alu_ok": base_car_m["alu_ok"],
            "tc_base_bitwise_alu_ok": base_bw_m["alu_ok"],
            "ablated_carry_ge16_alu_ok": m_c["alu_ok"],
            "ablated_bitwise_alu_ok": m_b["alu_ok"],
            "carry_drop": float(base_car_m["alu_ok"]["rate"] - m_c["alu_ok"]["rate"]),
            "bitwise_drop": float(base_bw_m["alu_ok"]["rate"] - m_b["alu_ok"]["rate"]),
            "random_ctrl_carry_mean": float(np.mean(rc_rates)),
            "random_ctrl_bitwise_mean": float(np.mean(rb_rates)),
        })

    # Clean up non-needed Transcoders from VRAM
    keep_objs = {id(tc_best_for_trace[0]), id(tc_best_for_trace[1])}
    for k_obj, obj in list(trained_tcs.items()):
        if id(obj) not in keep_objs:
            del trained_tcs[k_obj]
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    payload = {
        "experiment": "part3b_ffn_topk_transcoders",
        "checkpoint": DEFAULT_CKPT,
        "model_config": {
            "d_model": d,
            "d_ff_actual": d_ff,
            "n_heads": model.config.n_heads,
            "body_layers": model.config.body_layers,
            "num_loops": model.config.num_loops,
            "note_d_ff": "Checkpoint actual SwiGLU d_ff is 688 (not 1024). Transcoder sweep covers d_tc in {1024, 2048} x k in {16, 32}, plus d_tc=2048, k=64 Pareto diagnostic.",
        },
        "dataset": dataset_meta,
        "token_counts": {"train_per_wl": tr_m, "eval_per_wl": ev_m},
        "clean_baselines": clean_baselines,
        "transcoders": tc_entries,
        "joint_both_replacement": joint_repl,
        "selected_for_comparison": {"d_tc": primary_key[0], "k": primary_key[1]},
        "selected_for_part3c_trace": {"d_tc": best_joint["d_tc"], "k": best_joint["k"]},
        "superposition_vs_swiglu_comparison": {
            "opcode_selectivity_16cls": cmp_res["opcode_comparison"],
            "carry_gp_selectivity": cmp_res["carry_gp_comparison"],
        },
        "causal_feature_clamping": {
            "opcode_selective_ablation": clamp_opcode_results,
            "carry_gp_selective_ablation": carry_clamp_results,
        },
    }
    _save_json(out_dir / "part3_transcoder_ffn.json", payload)
    return payload, tc_best_for_trace


# ---------------------------------------------------------------------------
# Part 3C: Sparse Circuit Attribution Tracing (Frozen-Pattern Linear Jacobian)
# ---------------------------------------------------------------------------


def _build_raw_canonical_batch(n: int, seed: int) -> dict[str, np.ndarray]:
    """L0: ADD x3, x1, x2; L1: XOR x4, x3, x5; L2/L3: independent ALU."""
    rng = np.random.default_rng(seed)
    pcs = (rng.integers(0x100, 0x2000, size=n) << 2).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1s = np.zeros((n, 4), dtype=np.uint32)
    r2s = np.zeros((n, 4), dtype=np.uint32)
    for i in range(n):
        insts[i, 0] = enc_add(3, 1, 2)
        insts[i, 1] = enc_xor(4, 3, 5)
        insts[i, 2] = enc_or(9, 6, 7)
        insts[i, 3] = enc_and(12, 10, 11)
        r1s[i] = [_rand_u32(rng) for _ in range(4)]
        r2s[i] = [_rand_u32(rng) for _ in range(4)]
    return build_window_batch(pcs, insts, r1s, r2s)


def _build_carry16_canonical_batch(n: int, seed: int) -> dict[str, np.ndarray]:
    """L0: ADD x3, x1, x2 with exact P[1..15]=1, balanced G[0]=1 (c16=1) vs G[0]=0 (c16=0), a[16]=b[16]=0."""
    rng = np.random.default_rng(seed)
    pcs = (rng.integers(0x100, 0x2000, size=n) << 2).astype(np.uint32)
    insts = np.zeros((n, 4), dtype=np.uint32)
    r1s = np.zeros((n, 4), dtype=np.uint32)
    r2s = np.zeros((n, 4), dtype=np.uint32)
    g0_arr = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        g0 = i % 2  # balanced 50/50 so model MUST propagate bit 0 -> bit 16
        a = 1 if g0 else 0
        b = 1 if g0 else 0
        for bit in range(1, 16):
            if int(rng.integers(0, 2)) == 0:
                a |= 1 << bit
            else:
                b |= 1 << bit
        # bit 16: a=0, b=0 -> y[16] == carry_in[16] == g0!
        for bit in range(17, 32):
            ch = int(rng.integers(0, 3))
            if ch == 1:
                a |= 1 << bit
            elif ch == 2:
                b |= 1 << bit
        insts[i, 0] = enc_add(3, 1, 2)
        insts[i, 1] = enc_xor(9, 6, 7)
        insts[i, 2] = enc_or(12, 10, 11)
        insts[i, 3] = enc_and(15, 13, 14)
        r1s[i] = [a & MASK32, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)]
        r2s[i] = [b & MASK32, _rand_u32(rng), _rand_u32(rng), _rand_u32(rng)]
        g0_arr[i] = g0
    batch = build_window_batch(pcs, insts, r1s, r2s)
    batch["g0"] = g0_arr
    return batch


def _frozen_ln(x: torch.Tensor, ln: nn.LayerNorm, std_clean: torch.Tensor) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)
    return (x - mu) / std_clean * ln.weight + ln.bias


def _frozen_mha(
    mha: nn.Module,
    q_in: torch.Tensor,
    k_in: torch.Tensor | None,
    v_in: torch.Tensor | None,
    *,
    weights_clean: torch.Tensor,
    pre_v: torch.Tensor | None = None,
    alpha_head: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, l_q, _ = q_in.shape
    if pre_v is not None:
        v = pre_v
    else:
        assert v_in is not None
        l_k = v_in.shape[1]
        v = mha.v_proj(v_in).view(bsz, l_k, mha.n_heads, mha.head_dim).transpose(1, 2)
    ctx = torch.matmul(weights_clean, v)  # [B, H, L_q, hd]
    if alpha_head is not None:
        ctx = ctx * alpha_head.view(bsz, mha.n_heads, 1, 1)
    out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, mha.d_model)
    return mha.out_proj(out)


def _trace_circuit(
    model: LainVW4Core,
    tc_map: dict[int, TopKTranscoder],
    trace_np: dict[str, np.ndarray],
    val_np: dict[str, np.ndarray],
    *,
    target_lane: int,
    target_bit: int,
    circuit_name: str,
    device: torch.device,
    chunk_size: int = 16,
    smoke: bool = False,
) -> dict[str, Any]:
    """Compute frozen-pattern linear attribution (total-path & direct-edge DAG) and causal validation."""
    n_tr = int(trace_np["pc_base"].shape[0])
    loops = model.config.num_loops
    n_heads = model.config.n_heads
    d_tc = tc_map[0].d_tc
    d = model.config.d_model

    # 1. Clean FFN vs Live TC faithfulness check on trace & validation sets
    with torch.no_grad():
        bt_v = numpy_w4_batch_to_torch(val_np, device)
        out_clean_v = run_w4_with_hooks(model, bt_v)
        out_tc_v = run_w4_with_hooks(model, bt_v, tc_map=tc_map)
        tgt_bits_v = ((bt_v["alu_out"][:, target_lane] >> target_bit) & 1).float()
        sign_v = tgt_bits_v * 2.0 - 1.0
        lc_v = out_clean_v.alu_out_logits[:, target_lane, target_bit].float()
        lt_v = out_tc_v.alu_out_logits[:, target_lane, target_bit].float()
        clean_acc_v = summarize_binary(((lc_v > 0).float() == tgt_bits_v).cpu().numpy())
        tc_acc_v = summarize_binary(((lt_v > 0).float() == tgt_bits_v).cpu().numpy())
        corr_v = float(np.corrcoef(lc_v.cpu().numpy(), lt_v.cpu().numpy())[0, 1]) if n_tr > 2 else 1.0
        signed_clean_v = (lc_v * sign_v).cpu().numpy()
        signed_tc_v = (lt_v * sign_v).cpu().numpy()

    # Accumulators across chunks of `trace_np`
    head_total_abs = {(t, si, knd): np.zeros(n_heads, dtype=np.float64) for t in range(loops) for si in (0, 1) for knd in (("ca", "sa") if si == 0 else ("sa",))}
    head_total_signed = {(t, si, knd): np.zeros(n_heads, dtype=np.float64) for t in range(loops) for si in (0, 1) for knd in (("ca", "sa") if si == 0 else ("sa",))}
    head_direct_abs = {(t, si, knd): np.zeros(n_heads, dtype=np.float64) for t in range(loops) for si in (0, 1) for knd in (("ca", "sa") if si == 0 else ("sa",))}
    head_direct_signed = {(t, si, knd): np.zeros(n_heads, dtype=np.float64) for t in range(loops) for si in (0, 1) for knd in (("ca", "sa") if si == 0 else ("sa",))}

    # Per-(t, si, feat_j) global importance summed over positions
    tc_total_abs_tsf = np.zeros((loops, 2, d_tc), dtype=np.float64)
    tc_total_signed_tsf = np.zeros((loops, 2, d_tc), dtype=np.float64)
    tc_direct_abs_tsf = np.zeros((loops, 2, d_tc), dtype=np.float64)
    tc_direct_signed_tsf = np.zeros((loops, 2, d_tc), dtype=np.float64)
    # Per-(t, si, pos) direct attribution heatmaps
    tc_direct_abs_tsp = np.zeros((loops, 2, TOTAL_WORK_SLOTS), dtype=np.float64)
    err_direct_abs_ts = np.zeros((loops, 2), dtype=np.float64)
    err_direct_signed_ts = np.zeros((loops, 2), dtype=np.float64)
    w0_direct_abs_pos = np.zeros(TOTAL_WORK_SLOTS, dtype=np.float64)
    w0_direct_signed_pos = np.zeros(TOTAL_WORK_SLOTS, dtype=np.float64)

    # Also store per-(t, si, pos, feat) top direct nodes (accumulator using dict of coords on mean? keep [loops, 2, 172] for pos, plus top coords per chunk)
    coord_direct_abs: dict[tuple[int, int, int, int], float] = {}
    coord_direct_signed: dict[tuple[int, int, int, int], float] = {}
    max_lin_check_err = 0.0

    for s in range(0, n_tr, chunk_size):
        e = min(s + chunk_size, n_tr)
        bt = numpy_w4_batch_to_torch(slice_batch(trace_np, slice(s, e)), device)
        bsz = e - s
        tgt_bits = ((bt["alu_out"][:, target_lane] >> target_bit) & 1).float()
        sign = tgt_bits * 2.0 - 1.0

        # Pass A: capture clean attention patterns, clean LN stds, clean TC masks, clean error nodes
        attn_clean: dict[tuple[int, int, str], torch.Tensor] = {}
        ln_stds: dict[tuple[int, int, str], torch.Tensor] = {}
        tc_masks: dict[tuple[int, int], torch.Tensor] = {}
        tc_errs: dict[tuple[int, int], torch.Tensor] = {}

        with torch.no_grad():
            inst_mem = model.encode_instructions(bt["insts"])
            ca_layer = model.sublayers[0].cross_attn
            assert ca_layer is not None
            pre_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)
            pre_ca_v = pre_ca_kv[1].detach()
            shifts = model._bit_shifts
            lanes = model._lane_ids
            pc_lanes = (bt["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
            bit_state = (
                ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
                | (((bt["rs1_vals"].unsqueeze(-1) >> shifts) & 1).long() << 1)
                | (((bt["rs2_vals"].unsqueeze(-1) >> shifts) & 1).long() << 2)
            )
            w_bits = (
                model.bit_state_emb(bit_state)
                + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1)
                + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
            ).reshape(bsz, N_BIT_TOKENS, d)
            w_ctrl = model.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(bsz, N_CTRL_TOKENS, d)
            w_pc = model.pc_bit_emb(((bt["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(shifts).unsqueeze(0)
            w_glob = model.global_ctrl_init.expand(bsz, -1, -1)
            w0_clean = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1).detach()
            w = w0_clean
            w0_reinj_clean = (model.reinjection_proj(w0_clean) * model.reinjection_gate).detach()
            loop_embs = model.loop_step_emb(model._loop_ids[:loops]).detach()

            for t in range(loops):
                if t > 0:
                    w = w + w0_reinj_clean
                w = w + loop_embs[t].view(1, 1, -1)
                for si, sub in enumerate(model.sublayers):
                    if sub.cross_attn is not None and sub.norm_ca is not None:
                        ln_stds[(t, si, "ca")] = (w.var(dim=-1, keepdim=True, unbiased=False) + sub.norm_ca.eps).sqrt().detach()
                        ca_out, ca_w = sub.cross_attn(sub.norm_ca(w), None, None, precomputed_kv=pre_ca_kv, need_weights=True)
                        attn_clean[(t, si, "ca")] = ca_w.detach()
                        w = w + ca_out
                    ln_stds[(t, si, "sa")] = (w.var(dim=-1, keepdim=True, unbiased=False) + sub.norm_sa.eps).sqrt().detach()
                    h_sa = sub.norm_sa(w)
                    sa_out, sa_w = sub.self_attn(h_sa, h_sa, h_sa, need_weights=True)
                    attn_clean[(t, si, "sa")] = sa_w.detach()
                    w = w + sa_out
                    ln_stds[(t, si, "ffn")] = (w.var(dim=-1, keepdim=True, unbiased=False) + sub.norm_ffn.eps).sqrt().detach()
                    x_ln = sub.norm_ffn(w)
                    y_ffn = sub.ffn(x_ln)
                    y_tc, z_tc, _ = tc_map[si](x_ln)
                    tc_masks[(t, si)] = (z_tc > 0).detach()
                    tc_errs[(t, si)] = (y_ffn - y_tc).detach()
                    w = w + y_ffn

            final_std = (w.var(dim=-1, keepdim=True, unbiased=False) + model.final_norm.eps).sqrt().detach()
            clean_logit = model._readout(w)[0][:, target_lane, target_bit].detach()

        # Pass B: run frozen-linear graph in two modes:
        #   stop_grad_tc=False (Total-path attribution) and stop_grad_tc=True (Direct-edge DAG)
        for stop_grad_tc in (False, True):
            w0_leaf = w0_clean.clone().requires_grad_(True)
            w = w0_leaf
            w0_reinj = model.reinjection_proj(w0_leaf) * model.reinjection_gate
            alphas: dict[tuple[int, int, str], torch.Tensor] = {}
            z_vals: dict[tuple[int, int], torch.Tensor] = {}
            z_leaves: dict[tuple[int, int], torch.Tensor] = {}
            err_leaves: dict[tuple[int, int], torch.Tensor] = {}

            for t in range(loops):
                if t > 0:
                    w = w + w0_reinj
                w = w + loop_embs[t].view(1, 1, -1)
                for si, sub in enumerate(model.sublayers):
                    if sub.cross_attn is not None and sub.norm_ca is not None:
                        a_h = torch.ones((bsz, n_heads), device=device, requires_grad=True)
                        alphas[(t, si, "ca")] = a_h
                        hn = _frozen_ln(w, sub.norm_ca, ln_stds[(t, si, "ca")])
                        w = w + _frozen_mha(sub.cross_attn, hn, None, None, weights_clean=attn_clean[(t, si, "ca")], pre_v=pre_ca_v, alpha_head=a_h)
                    a_h = torch.ones((bsz, n_heads), device=device, requires_grad=True)
                    alphas[(t, si, "sa")] = a_h
                    hn = _frozen_ln(w, sub.norm_sa, ln_stds[(t, si, "sa")])
                    w = w + _frozen_mha(sub.self_attn, hn, hn, hn, weights_clean=attn_clean[(t, si, "sa")], alpha_head=a_h)
                    x_ln = _frozen_ln(w, sub.norm_ffn, ln_stds[(t, si, "ffn")])
                    tc = tc_map[si]
                    z_v = ((x_ln - tc.b_in) @ tc.W_enc + tc.b_enc) * tc_masks[(t, si)].float()
                    z_vals[(t, si)] = z_v
                    if stop_grad_tc:
                        zl = z_v.detach().requires_grad_(True)
                        el = tc_errs[(t, si)].clone().requires_grad_(True)
                        z_leaves[(t, si)] = zl
                        err_leaves[(t, si)] = el
                        w = w + (zl @ tc.W_dec + tc.b_out + el)
                    else:
                        z_v.retain_grad()
                        el = tc_errs[(t, si)].clone().requires_grad_(True)
                        err_leaves[(t, si)] = el
                        w = w + (z_v @ tc.W_dec + tc.b_out + el)

            h_fin = _frozen_ln(w, model.final_norm, final_std)
            slot_idx = target_lane * 32 + target_bit
            logit_lin = model.bit_head(h_fin[:, slot_idx, :])[:, 0]
            lin_err = float((logit_lin.detach() - clean_logit).abs().max().item())
            max_lin_check_err = max(max_lin_check_err, lin_err)

            obj = (logit_lin * sign).sum()
            obj.backward()

            if not stop_grad_tc:
                for key, ah in alphas.items():
                    g = ah.grad.detach().cpu().numpy()  # [B, H]
                    head_total_abs[key] += np.abs(g).sum(axis=0)
                    head_total_signed[key] += g.sum(axis=0)
                for (t, si), zv in z_vals.items():
                    at = (zv.grad * zv).detach()  # [B, 172, d_tc]
                    tc_total_abs_tsf[t, si] += at.abs().sum(dim=(0, 1)).cpu().numpy()
                    tc_total_signed_tsf[t, si] += at.sum(dim=(0, 1)).cpu().numpy()
            else:
                for key, ah in alphas.items():
                    g = ah.grad.detach().cpu().numpy()
                    head_direct_abs[key] += np.abs(g).sum(axis=0)
                    head_direct_signed[key] += g.sum(axis=0)
                for (t, si), zl in z_leaves.items():
                    zv = z_vals[(t, si)].detach()
                    at = (zl.grad * zv).detach()  # [B, 172, d_tc]
                    at_abs_sum = at.abs().sum(dim=0)  # [172, d_tc]
                    at_sgn_sum = at.sum(dim=0)
                    tc_direct_abs_tsf[t, si] += at_abs_sum.sum(dim=0).cpu().numpy()
                    tc_direct_signed_tsf[t, si] += at_sgn_sum.sum(dim=0).cpu().numpy()
                    tc_direct_abs_tsp[t, si] += at_abs_sum.sum(dim=1).cpu().numpy()
                    # Track top 24 (pos, feat) coords per (t, si) for compact DAG root nodes
                    flat_a = at_abs_sum.reshape(-1)
                    top_k = min(24, flat_a.numel())
                    vals, idxs = torch.topk(flat_a, top_k)
                    flat_s = at_sgn_sum.reshape(-1)
                    for vv, ii in zip(vals.cpu().tolist(), idxs.cpu().tolist()):
                        pos_i = ii // d_tc
                        fj = ii % d_tc
                        ck = (t, si, pos_i, fj)
                        coord_direct_abs[ck] = coord_direct_abs.get(ck, 0.0) + vv
                        coord_direct_signed[ck] = coord_direct_signed.get(ck, 0.0) + float(flat_s[ii].item())
                for (t, si), el in err_leaves.items():
                    ea = (el.grad * el).sum(dim=-1).detach()  # [B, 172]
                    err_direct_abs_ts[t, si] += float(ea.abs().sum().item())
                    err_direct_signed_ts[t, si] += float(ea.sum().item())
                w0a = (w0_leaf.grad * w0_leaf).sum(dim=-1).detach()  # [B, 172]
                w0_direct_abs_pos += w0a.abs().sum(dim=0).cpu().numpy()
                w0_direct_signed_pos += w0a.sum(dim=0).cpu().numpy()

            del alphas, z_vals, z_leaves, err_leaves, w0_leaf, w0_reinj, w

    # Normalize means over n_tr
    tc_total_abs_tsf /= n_tr
    tc_total_signed_tsf /= n_tr
    tc_direct_abs_tsf /= n_tr
    tc_direct_signed_tsf /= n_tr
    tc_direct_abs_tsp /= n_tr
    err_direct_abs_ts /= n_tr
    err_direct_signed_ts /= n_tr
    w0_direct_abs_pos /= n_tr
    w0_direct_signed_pos /= n_tr

    # Summarize head attribution shares (total-path AND direct-edge!)
    def _pack_head_shares(h_abs: dict, h_sgn: dict) -> dict[str, Any]:
        agg_by_head: dict[str, float] = {}
        agg_sgn_by_head: dict[str, float] = {}
        by_loop = []
        tot_all = 0.0
        for (t, si, knd), va in h_abs.items():
            for hi in range(n_heads):
                nm = f"S{si}.{knd.upper()}.H{hi}"
                val = float(va[hi] / n_tr)
                sv = float(h_sgn[(t, si, knd)][hi] / n_tr)
                agg_by_head[nm] = agg_by_head.get(nm, 0.0) + val
                agg_sgn_by_head[nm] = agg_sgn_by_head.get(nm, 0.0) + sv
                tot_all += val
        for t in range(loops):
            ld = {}
            for si in (0, 1):
                for knd in (("ca", "sa") if si == 0 else ("sa",)):
                    ld[f"S{si}.{knd.upper()}"] = [float(x / n_tr) for x in h_abs[(t, si, knd)]]
            by_loop.append({"loop": t, "heads_abs": ld})
        ranked = sorted(
            [
                {
                    "head": nm,
                    "sum_abs_attr": val,
                    "share_of_all_heads": (val / tot_all) if tot_all > 0 else 0.0,
                    "sum_signed_attr": agg_sgn_by_head[nm],
                }
                for nm, val in agg_by_head.items()
            ],
            key=lambda r: -r["sum_abs_attr"],
        )
        return {"total_abs_head_attr": tot_all, "ranked_heads": ranked, "by_loop": by_loop}

    head_total_summary = _pack_head_shares(head_total_abs, head_total_signed)
    head_direct_summary = _pack_head_shares(head_direct_abs, head_direct_signed)

    # Global direct-effect balance: TC features vs TC error nodes vs w0 embedding
    tot_tc_dir = float(tc_direct_abs_tsf.sum())
    tot_err_dir = float(err_direct_abs_ts.sum())
    tot_w0_dir = float(w0_direct_abs_pos.sum())
    denom_dir = max(tot_tc_dir + tot_err_dir + tot_w0_dir, 1e-12)

    # 2. Trace 1-hop upstream DAG edges for top-12 direct TC root nodes on a single representative chunk (size min(16, n_tr))
    top_coords = sorted(coord_direct_abs.items(), key=lambda kv: -kv[1])[: (6 if smoke else 12)]
    dag_edges = []
    # Re-run clean pass on first chunk of trace_np to extract upstream z_leaf -> root_node direct edges
    c_end = min(chunk_size, n_tr)
    bt_c = numpy_w4_batch_to_torch(slice_batch(trace_np, slice(0, c_end)), device)
    bsz_c = c_end
    with torch.no_grad():
        inst_mem = model.encode_instructions(bt_c["insts"])
        pre_ca_kv = model.sublayers[0].cross_attn.project_kv(inst_mem, inst_mem)  # type: ignore[union-attr]
        pre_ca_v = pre_ca_kv[1].detach()
        shifts = model._bit_shifts
        lanes = model._lane_ids
        pc_lanes = (bt_c["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32
        bs_c = (
            ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()
            | (((bt_c["rs1_vals"].unsqueeze(-1) >> shifts) & 1).long() << 1)
            | (((bt_c["rs2_vals"].unsqueeze(-1) >> shifts) & 1).long() << 2)
        )
        w0_c = torch.cat([
            (model.bit_state_emb(bs_c) + model.work_bit_pos_emb(shifts).view(1, 1, 32, -1) + model.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)).reshape(bsz_c, N_BIT_TOKENS, d),
            model.ctrl_lane_init.expand(bsz_c, -1, -1, -1).reshape(bsz_c, N_CTRL_TOKENS, d),
            model.pc_bit_emb(((bt_c["pc_base"].unsqueeze(-1) >> shifts) & 1).long()) + model.pc_pos_emb(shifts).unsqueeze(0),
            model.global_ctrl_init.expand(bsz_c, -1, -1),
        ], dim=1).detach()
        wc = w0_c
        w0r_c = (model.reinjection_proj(w0_c) * model.reinjection_gate).detach()
        le_c = model.loop_step_emb(model._loop_ids[:loops]).detach()
        ac_c, ls_c, tm_c, te_c = {}, {}, {}, {}
        for t in range(loops):
            if t > 0:
                wc = wc + w0r_c
            wc = wc + le_c[t].view(1, 1, -1)
            for si, sub in enumerate(model.sublayers):
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    ls_c[(t, si, "ca")] = (wc.var(dim=-1, keepdim=True, unbiased=False) + sub.norm_ca.eps).sqrt().detach()
                    co, cw = sub.cross_attn(sub.norm_ca(wc), None, None, precomputed_kv=pre_ca_kv, need_weights=True)
                    ac_c[(t, si, "ca")] = cw.detach()
                    wc = wc + co
                ls_c[(t, si, "sa")] = (wc.var(dim=-1, keepdim=True, unbiased=False) + sub.norm_sa.eps).sqrt().detach()
                hs = sub.norm_sa(wc)
                so, sw = sub.self_attn(hs, hs, hs, need_weights=True)
                ac_c[(t, si, "sa")] = sw.detach()
                wc = wc + so
                ls_c[(t, si, "ffn")] = (wc.var(dim=-1, keepdim=True, unbiased=False) + sub.norm_ffn.eps).sqrt().detach()
                xl = sub.norm_ffn(wc)
                yf = sub.ffn(xl)
                yt, zt, _ = tc_map[si](xl)
                tm_c[(t, si)] = (zt > 0).detach()
                te_c[(t, si)] = (yf - yt).detach()
                wc = wc + yf

    # Build fresh graph once per root node (clean zero grads, exact retain_graph not needed across different roots)
    for (rt, rsi, rpos, rfj), rabs in top_coords:
        # Record root -> output edge
        rsgn = coord_direct_signed[(rt, rsi, rpos, rfj)]
        dag_edges.append({
            "src": f"L{rt}.S{rsi}.pos{rpos}.F{rfj}",
            "dst": f"LOGIT_L{target_lane}_B{target_bit}",
            "mean_abs_attr": float(rabs / n_tr),
            "mean_signed_attr": float(rsgn / n_tr),
            "hop": 0,
        })
        if rt == 0 and rsi == 0:
            continue
        w0_l = w0_c.clone().requires_grad_(True)
        w = w0_l
        w0r = model.reinjection_proj(w0_l) * model.reinjection_gate
        z_l_map = {}
        z_v_map = {}
        target_val = None
        for t in range(rt + 1):
            if t > 0:
                w = w + w0r
            w = w + le_c[t].view(1, 1, -1)
            for si in range(2):
                sub = model.sublayers[si]
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    hn = _frozen_ln(w, sub.norm_ca, ls_c[(t, si, "ca")])
                    w = w + _frozen_mha(sub.cross_attn, hn, None, None, weights_clean=ac_c[(t, si, "ca")], pre_v=pre_ca_v)
                hn = _frozen_ln(w, sub.norm_sa, ls_c[(t, si, "sa")])
                w = w + _frozen_mha(sub.self_attn, hn, hn, hn, weights_clean=ac_c[(t, si, "sa")])
                xl = _frozen_ln(w, sub.norm_ffn, ls_c[(t, si, "ffn")])
                tc = tc_map[si]
                zv = ((xl - tc.b_in) @ tc.W_enc + tc.b_enc) * tm_c[(t, si)].float()
                if t == rt and si == rsi:
                    target_val = zv[:, rpos, rfj].sum()
                    break
                zl = zv.detach().requires_grad_(True)
                z_l_map[(t, si)] = zl
                z_v_map[(t, si)] = zv.detach()
                w = w + (zl @ tc.W_dec + tc.b_out + te_c[(t, si)])
            if target_val is not None:
                break
        assert target_val is not None
        target_val.backward()
        # Collect top 5 upstream edges (from earlier TC features OR w0)
        cand = []
        for (ut, usi), zl in z_l_map.items():
            if zl.grad is None:
                continue
            ua = (zl.grad * z_v_map[(ut, usi)]).detach()  # [B, 172, d_tc]
            ua_abs = ua.abs().mean(dim=0).reshape(-1)
            ua_sgn = ua.mean(dim=0).reshape(-1)
            vv, ii = torch.topk(ua_abs, min(5, ua_abs.numel()))
            for val, idx_i in zip(vv.cpu().tolist(), ii.cpu().tolist()):
                if val > 1e-4:
                    cand.append((val, float(ua_sgn[idx_i].item()), f"L{ut}.S{usi}.pos{idx_i // d_tc}.F{idx_i % d_tc}"))
        # Also w0 top 2
        if w0_l.grad is not None:
            wa = (w0_l.grad * w0_l).sum(dim=-1).detach()
            wa_abs = wa.abs().mean(dim=0)
            wa_sgn = wa.mean(dim=0)
            vv, ii = torch.topk(wa_abs, 2)
            for val, idx_i in zip(vv.cpu().tolist(), ii.cpu().tolist()):
                if val > 1e-4:
                    cand.append((val, float(wa_sgn[idx_i].item()), f"W0.pos{idx_i}"))
        cand.sort(key=lambda x: -x[0])
        for val, sgv, sname in cand[:5]:
            dag_edges.append({
                "src": sname,
                "dst": f"L{rt}.S{rsi}.pos{rpos}.F{rfj}",
                "mean_abs_attr": float(val),
                "mean_signed_attr": float(sgv),
                "hop": 1,
            })

    # 3. Causal Validation on held-out `val_np`: ablate top-M traced (t, s, feat_j) vs M random active features!
    #    Rank all (t, s, feat_j) by total-path |attr| (exact importance in the replacement graph)
    flat_imp = tc_total_abs_tsf.reshape(-1)
    order_tsf = np.argsort(-flat_imp)

    # Identify active (t, s, feat_j) pool on `val_np` for fair random control
    active_by_ts: dict[tuple[int, int], list[int]] = {}
    with torch.no_grad():
        bs_v = bt_v["pc_base"].shape[0]
        w_tmp = torch.cat([
            (model.bit_state_emb((((((bt_v["pc_base"].unsqueeze(-1) + model._lane_pc_offs.unsqueeze(0)) & MASK32).unsqueeze(-1) >> model._bit_shifts) & 1).long() | (((bt_v["rs1_vals"].unsqueeze(-1) >> model._bit_shifts) & 1).long() << 1) | (((bt_v["rs2_vals"].unsqueeze(-1) >> model._bit_shifts) & 1).long() << 2))) + model.work_bit_pos_emb(model._bit_shifts).view(1, 1, 32, -1) + model.work_lane_emb(model._lane_ids).view(1, WINDOW_WIDTH, 1, -1)).reshape(bs_v, N_BIT_TOKENS, d),
            model.ctrl_lane_init.expand(bs_v, -1, -1, -1).reshape(bs_v, N_CTRL_TOKENS, d),
            model.pc_bit_emb(((bt_v["pc_base"].unsqueeze(-1) >> model._bit_shifts) & 1).long()) + model.pc_pos_emb(model._bit_shifts).unsqueeze(0),
            model.global_ctrl_init.expand(bs_v, -1, -1),
        ], dim=1)
        w0r_v = model.reinjection_proj(w_tmp) * model.reinjection_gate
        le_v = model.loop_step_emb(model._loop_ids[:loops])
        pcv = model.sublayers[0].cross_attn.project_kv(model.encode_instructions(bt_v["insts"]), model.encode_instructions(bt_v["insts"]))  # type: ignore[union-attr]
        for t in range(loops):
            if t > 0:
                w_tmp = w_tmp + w0r_v
            w_tmp = w_tmp + le_v[t].view(1, 1, -1)
            for si, sub in enumerate(model.sublayers):
                if sub.cross_attn is not None and sub.norm_ca is not None:
                    co, _ = sub.cross_attn(sub.norm_ca(w_tmp), None, None, precomputed_kv=pcv, need_weights=False)
                    w_tmp = w_tmp + co
                hs = sub.norm_sa(w_tmp)
                so, _ = sub.self_attn(hs, hs, hs, need_weights=False)
                w_tmp = w_tmp + so
                xl = sub.norm_ffn(w_tmp)
                y_tc, z_tc, _ = tc_map[si](xl)
                act_ids = torch.nonzero((z_tc > 0).any(dim=(0, 1)), as_tuple=False).squeeze(1).cpu().tolist()
                active_by_ts[(t, si)] = act_ids
                w_tmp = w_tmp + y_tc

    ablation_curve = []
    rng_val = np.random.default_rng(20269000 + target_bit)
    m_list = [5, 10, 20] if smoke else [5, 10, 20, 40, 80]
    n_rand_draws = 3 if smoke else 10
    for M in m_list:
        top_coords_m: dict[tuple[int, int], list[int]] = {}
        for flat_i in order_tsf[:M].tolist():
            ti = flat_i // (2 * d_tc)
            rem = flat_i % (2 * d_tc)
            si_i = rem // d_tc
            fj = rem % d_tc
            top_coords_m.setdefault((ti, si_i), []).append(fj)

        with torch.no_grad():
            o_ab = run_w4_with_hooks(model, bt_v, tc_map=tc_map, tc_ablate_coords=top_coords_m)
            lt_ab = o_ab.alu_out_logits[:, target_lane, target_bit].float()
            signed_ab = (lt_ab * sign_v).cpu().numpy()
            top_drop = signed_tc_v - signed_ab
            top_acc = summarize_binary(((lt_ab > 0).float() == tgt_bits_v).cpu().numpy())

            # Matched (t, si) random active controls
            rand_drops = np.zeros((n_rand_draws, len(signed_tc_v)), dtype=np.float64)
            rand_accs = []
            for d_i in range(n_rand_draws):
                rmap: dict[tuple[int, int], list[int]] = {}
                for (ti, si_i), fids in top_coords_m.items():
                    pool = active_by_ts[(ti, si_i)]
                    take = min(len(fids), len(pool))
                    if take > 0:
                        rmap[(ti, si_i)] = rng_val.choice(pool, size=take, replace=False).tolist()
                orand = run_w4_with_hooks(model, bt_v, tc_map=tc_map, tc_ablate_coords=rmap)
                lr = orand.alu_out_logits[:, target_lane, target_bit].float()
                rand_drops[d_i] = signed_tc_v - (lr * sign_v).cpu().numpy()
                rand_accs.append(float(((lr > 0).float() == tgt_bits_v).float().mean().item()))

            mean_rand_drop_per_sample = rand_drops.mean(axis=0)

        ablation_curve.append({
            "M_ablated_coords": M,
            "top_m_signed_logit_drop": bootstrap_ci(top_drop, seed=20269100 + M),
            "random_active_signed_logit_drop": bootstrap_ci(mean_rand_drop_per_sample, seed=20269200 + M),
            "top_minus_random_paired_diff": bootstrap_paired_diff(top_drop, mean_rand_drop_per_sample, seed=20269300 + M),
            "top_m_target_bit_acc": top_acc,
            "random_active_mean_acc": float(np.mean(rand_accs)),
            "n_random_draws": n_rand_draws,
        })

    # Top-20 traced (t, si, feat_j) list
    top_tsf = []
    for flat_i in order_tsf[:20].tolist():
        ti = flat_i // (2 * d_tc)
        rem = flat_i % (2 * d_tc)
        si_i = rem // d_tc
        fj = rem % d_tc
        top_tsf.append({
            "loop": ti,
            "sublayer": si_i,
            "feature": fj,
            "total_abs_attr": float(tc_total_abs_tsf[ti, si_i, fj]),
            "total_signed_attr": float(tc_total_signed_tsf[ti, si_i, fj]),
            "direct_abs_attr": float(tc_direct_abs_tsf[ti, si_i, fj]),
        })

    # Position-group summaries across loops (B0..B3, C, P, G) for direct attribution heatmap
    def _pos_group_by_loop(mat_tsp: np.ndarray) -> list[dict[str, Any]]:
        rows = []
        for t in range(loops):
            s_vec = mat_tsp[t].sum(axis=0)  # [172] summed S0+S1
            rows.append({
                "loop": t,
                "B_lane0": float(s_vec[0:32].sum()),
                "B_lane1": float(s_vec[32:64].sum()),
                "B_lane2": float(s_vec[64:96].sum()),
                "B_lane3": float(s_vec[96:128].sum()),
                "C_ctrl": float(s_vec[128:136].sum()),
                "P_pc": float(s_vec[136:168].sum()),
                "G_glob": float(s_vec[168:172].sum()),
            })
        return rows

    # Specifically pull out S0.SA.H2 & S0.CA.H2 shares cleanly
    def _find_head_share(summary: dict[str, Any], name: str) -> float:
        for r in summary["ranked_heads"]:
            if r["head"] == name:
                return float(r["share_of_all_heads"])
        return 0.0

    # Bit-position heatmap [12, 32] on target/lane0 for carry wave visibility
    lane0_wave = tc_direct_abs_tsp[:, :, 0:32].sum(axis=1)  # [12, 32]

    print(
        f"  [3C {circuit_name} L{target_lane}.B{target_bit}] clean_acc={clean_acc_v['rate']:.3f} "
        f"tc_acc={tc_acc_v['rate']:.3f} r={corr_v:.4f} lin_err={max_lin_check_err:.2e} | "
        f"S0.SA.H2 total={_find_head_share(head_total_summary, 'S0.SA.H2'):.3f} "
        f"direct={_find_head_share(head_direct_summary, 'S0.SA.H2'):.3f} | "
        f"TC/err/w0={tot_tc_dir/denom_dir:.3f}/{tot_err_dir/denom_dir:.3f}/{tot_w0_dir/denom_dir:.3f} | "
        f"top20_drop={ablation_curve[min(2, len(ablation_curve)-1)]['top_m_signed_logit_drop']['mean']:.2f} "
        f"vs rand={ablation_curve[min(2, len(ablation_curve)-1)]['random_active_signed_logit_drop']['mean']:.2f}",
        flush=True,
    )

    return {
        "circuit": circuit_name,
        "target_lane": target_lane,
        "target_bit": target_bit,
        "n_trace": n_tr,
        "n_validation": int(val_np["pc_base"].shape[0]),
        "linearization_max_abs_err": max_lin_check_err,
        "faithfulness": {
            "clean_target_bit_acc": clean_acc_v,
            "tc_target_bit_acc": tc_acc_v,
            "logit_pearson_r_clean_vs_tc": corr_v,
            "clean_signed_logit_mean": float(signed_clean_v.mean()),
            "tc_signed_logit_mean": float(signed_tc_v.mean()),
        },
        "direct_decomposition_shares": {
            "tc_features_abs": tot_tc_dir,
            "tc_error_nodes_abs": tot_err_dir,
            "w0_embeddings_abs": tot_w0_dir,
            "tc_features_share": tot_tc_dir / denom_dir,
            "tc_error_nodes_share": tot_err_dir / denom_dir,
            "w0_embeddings_share": tot_w0_dir / denom_dir,
        },
        "head_attribution_total_path": head_total_summary,
        "head_attribution_direct_edge": head_direct_summary,
        "s0_h2_highlights": {
            "S0.SA.H2_total_share": _find_head_share(head_total_summary, "S0.SA.H2"),
            "S0.SA.H2_direct_share": _find_head_share(head_direct_summary, "S0.SA.H2"),
            "S0.CA.H2_total_share": _find_head_share(head_total_summary, "S0.CA.H2"),
            "S0.CA.H2_direct_share": _find_head_share(head_direct_summary, "S0.CA.H2"),
        },
        "top20_traced_tc_features": top_tsf,
        "position_group_direct_attr_by_loop": _pos_group_by_loop(tc_direct_abs_tsp),
        "lane0_bit_loop_direct_attr_heatmap_12x32": lane0_wave.tolist(),
        "dag_edges_top_root_and_1hop": dag_edges,
        "causal_ablation_validation": ablation_curve,
    }


def run_part3c(
    model: LainVW4Core,
    tc_map: dict[int, TopKTranscoder],
    device: torch.device,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    print("\n=== PART 3C: Sparse Circuit Attribution Tracing ===", flush=True)
    n_tr = 8 if args.smoke else 64
    n_va = 16 if args.smoke else 128

    raw_tr = _build_raw_canonical_batch(n_tr, seed=20269500)
    raw_va = _build_raw_canonical_batch(n_va, seed=20269600)
    car_tr = _build_carry16_canonical_batch(n_tr, seed=20269700)
    car_va = _build_carry16_canonical_batch(n_va, seed=20269800)

    # Trace RAW forwarding circuit across bit 8 (primary) + bit 0 and bit 24 check (skip extras in smoke)
    raw_main = _trace_circuit(
        model, tc_map, raw_tr, raw_va,
        target_lane=1, target_bit=8,
        circuit_name="RAW_L0_to_L1_ADD_then_XOR",
        device=device, chunk_size=(8 if args.smoke else 16), smoke=args.smoke,
    )
    raw_extra = []
    if not args.smoke:
        for bpos in (0, 24):
            raw_extra.append(
                _trace_circuit(
                    model, tc_map, raw_tr[:32] if isinstance(raw_tr, list) else slice_batch(raw_tr, slice(0, 32)),
                    raw_va, target_lane=1, target_bit=bpos,
                    circuit_name=f"RAW_L0_to_L1_ADD_then_XOR_b{bpos}",
                    device=device, chunk_size=16, smoke=False,
                )
            )

    carry16 = _trace_circuit(
        model, tc_map, car_tr, car_va,
        target_lane=0, target_bit=16,
        circuit_name="CarryChain_L16_ADD_bit16",
        device=device, chunk_size=(8 if args.smoke else 16), smoke=args.smoke,
    )

    payload = {
        "experiment": "part3c_sparse_circuit_attribution_tracing",
        "checkpoint": DEFAULT_CKPT,
        "transcoders_used": {
            "S0": {"d_tc": tc_map[0].d_tc, "k": tc_map[0].k},
            "S1": {"d_tc": tc_map[1].d_tc, "k": tc_map[1].k},
        },
        "method": (
            "Frozen-pattern piecewise-linear replacement model (Dunefsky et al. 2024 / Lindsey et al. 2025 style): "
            "attention softmax weights, LayerNorm std denominators, and Transcoder TopK active masks are detached at "
            "clean forward values; reconstruction error nodes (y_ffn - y_tc) are retained explicitly. Reports both "
            "total-path attribution (through downstream TCs) and direct-edge DAG attribution (stop-grad at TCs)."
        ),
        "circuits": {
            "raw_forwarding_primary_bit8": raw_main,
            "raw_forwarding_bit_checks": raw_extra,
            "carry_chain_L16_bit16": carry16,
        },
    }
    _save_json(out_dir / "part3_circuit_trace.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 Part 3: SAE, Transcoder & Circuit Attribution Tracing")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    parser.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "data"))
    parser.add_argument("--ckpt-dir", type=str, default=str(_THIS_DIR / "checkpoints"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Fast tiny end-to-end verification run")
    parser.add_argument("--smoke-steps", type=int, default=40)
    parser.add_argument("--no-save-ckpt", action="store_true")
    parser.add_argument("--parts", type=str, default="3a,3b,3c", help="Comma-separated subset: 3a,3b,3c")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir)
    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}

    print(f"[part3] device={device} smoke={args.smoke} parts={sorted(parts)} ckpt={args.ckpt}", flush=True)
    model, model_meta = load_frozen_w4(args.ckpt, device, use_ema=True)
    model.float()
    model.eval()
    print(f"[part3] loaded frozen model: {model_meta}", flush=True)

    # Confirm actual d_ff transparently
    assert model.config.d_model == 256
    assert model.config.body_layers == 2
    assert model.config.num_loops == 12

    train_np, eval_suites, eval_all_np, dataset_meta = build_datasets(smoke=args.smoke)
    print(
        f"[part3] datasets built: n_train={dataset_meta['n_train_windows']} "
        f"n_eval={dataset_meta['n_eval_windows']} comp={dataset_meta['train_composition']}",
        flush=True,
    )
    eval_eff_ops = _extract_effective_operands(eval_all_np)

    if "3a" in parts:
        run_part3a(model, train_np, eval_suites, eval_all_np, eval_eff_ops, dataset_meta, device, args, out_dir, ckpt_dir)

    tc_for_3c: dict[int, TopKTranscoder] | None = None
    if "3b" in parts:
        _, tc_for_3c = run_part3b(model, train_np, eval_suites, eval_all_np, eval_eff_ops, dataset_meta, device, args, out_dir, ckpt_dir)

    if "3c" in parts:
        if tc_for_3c is None:
            # Load saved d2048_k64 or d2048_k32 transcoder checkpoints if running 3c standalone
            tc_for_3c = {}
            for si in (0, 1):
                for k_try in (64, 32):
                    cand = ckpt_dir / f"tc_S{si}_ffn_d2048_k{k_try}.pt"
                    if cand.exists():
                        ck = torch.load(cand, map_location=device, weights_only=True)
                        tcm = TopKTranscoder(ck["d_in"], ck["d_out"], ck["d_tc"], ck["k"]).to(device)
                        tcm.load_state_dict(ck["state_dict"])
                        tcm.eval()
                        tc_for_3c[si] = tcm
                        break
            if len(tc_for_3c) != 2:
                raise RuntimeError("Part 3C standalone requires trained S0/S1 transcoder checkpoints in --ckpt-dir")
        run_part3c(model, tc_for_3c, device, args, out_dir)

    total_dt = time.perf_counter() - t_start
    print(f"\n[part3] COMPLETE in {total_dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
