"""On-the-fly Rust RV32I batch tensorization and deterministic adversarial validation sets."""

from __future__ import annotations

import numpy as np
import torch

from lainv.soc import generate_rv32i_batch, op_kind_names


def numpy_batch_to_torch(
    arrs: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    """Convert u32/u8 NumPy arrays from Rust into int64/bool PyTorch tensors on `device`."""
    out: dict[str, torch.Tensor] = {}
    for k, v in arrs.items():
        if v.dtype == np.uint32:
            # Cast via int64 so unsigned 32-bit values >= 2^31 never turn negative
            out[k] = torch.from_numpy(v.astype(np.int64, copy=False)).to(device, non_blocking=True)
        elif k in (
            "rd_we",
            "branch_taken",
            "halt",
            "rd_val_valid",
            "mem_addr_valid",
            "mem_wdata_valid",
        ):
            out[k] = torch.from_numpy(v.astype(np.bool_, copy=False)).to(device, non_blocking=True)
        else:
            out[k] = torch.from_numpy(v.astype(np.int64, copy=False)).to(device, non_blocking=True)
    return out


def make_fixed_val_batch(
    per_op: int = 1000, seed: int = 20261223
) -> dict[str, np.ndarray]:
    """Deterministic adversarial validation suite covering all 40 RV32I instructions evenly."""
    n_ops = len(op_kind_names())
    return generate_rv32i_batch(n_ops * per_op, seed=seed, balanced_ops=True)


def compute_cycle_exact_match(
    preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Return strict per-sample boolean exact-match across all semantically active outputs."""
    pc_ok = preds["next_pc"] == targets["next_pc"]
    rd_ok = (~targets["rd_val_valid"]) | (preds["rd_val"] == targets["rd_val"])
    ma_ok = (~targets["mem_addr_valid"]) | (preds["mem_addr"] == targets["mem_addr"])
    mw_ok = (~targets["mem_wdata_valid"]) | (preds["mem_wdata"] == targets["mem_wdata"])
    we_ok = preds["rd_we"] == targets["rd_we"]
    ridx_ok = (~targets["rd_we"]) | (preds["rd_idx"] == targets["rd_idx"])
    mop_ok = preds["mem_op"] == targets["mem_op"]
    br_ok = preds["branch_taken"] == targets["branch_taken"]
    halt_ok = preds["halt"] == targets["halt"]

    all_ok = pc_ok & rd_ok & ma_ok & mw_ok & we_ok & ridx_ok & mop_ok & br_ok & halt_ok
    return {
        "all_ok": all_ok,
        "pc_ok": pc_ok,
        "rd_ok": rd_ok,
        "ma_ok": ma_ok,
        "mw_ok": mw_ok,
        "ctrl_ok": we_ok & ridx_ok & mop_ok & br_ok & halt_ok,
    }
