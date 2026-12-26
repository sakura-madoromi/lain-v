"""Python wrappers for the Rust RV32M Radix-4 MDU oracle and adversarial single-step datagen."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

from lainv.soc import _require_soc

MDU_RADIX4_STEPS = 16
MDU_TOTAL_CYCLES = 18
MDU_PHASE_INIT = 0
MDU_PHASE_STEP = 1
MDU_PHASE_FINAL = 2


def mdu_op_names() -> list[str]:
    return list(_require_soc().mdu_op_names())


def eval_rv32m(funct3: int, rs1: int, rs2: int) -> int:
    return int(_require_soc().eval_rv32m_py(int(funct3), int(rs1) & 0xFFFFFFFF, int(rs2) & 0xFFFFFFFF))


def step_mdu_radix4(
    phase: int, funct3: int, acc_hi: int, acc_lo: int, operand_b: int, flags: int
) -> dict[str, Any]:
    raw = _require_soc().step_mdu_radix4_py(
        int(phase),
        int(funct3),
        int(acc_hi) & 0xFFFFFFFF,
        int(acc_lo) & 0xFFFFFFFF,
        int(operand_b) & 0xFFFFFFFF,
        int(flags),
    )
    return json.loads(raw)


def run_mdu_radix4_ref(
    funct3: int, rs1: int, rs2: int, *, record_cycles: bool = False
) -> tuple[int, list[dict[str, Any]]]:
    res, trace_raw = _require_soc().run_mdu_radix4_ref_py(
        int(funct3), int(rs1) & 0xFFFFFFFF, int(rs2) & 0xFFFFFFFF, bool(record_cycles)
    )
    return int(res), [json.loads(s) for s in trace_raw]


def generate_mdu_batch(
    count: int, seed: int, *, balanced_ops: bool = False
) -> dict[str, np.ndarray]:
    raw = _require_soc().gen_mdu_batch(int(count), int(seed), bool(balanced_ops))
    return {
        "phase": np.frombuffer(raw["phase"], dtype=np.uint8).copy(),
        "funct3": np.frombuffer(raw["funct3"], dtype=np.uint8).copy(),
        "acc_hi": np.frombuffer(raw["acc_hi"], dtype="<u4").copy(),
        "acc_lo": np.frombuffer(raw["acc_lo"], dtype="<u4").copy(),
        "operand_b": np.frombuffer(raw["operand_b"], dtype="<u4").copy(),
        "flags": np.frombuffer(raw["flags"], dtype=np.uint8).copy(),
        "next_acc_hi": np.frombuffer(raw["next_acc_hi"], dtype="<u4").copy(),
        "next_acc_lo": np.frombuffer(raw["next_acc_lo"], dtype="<u4").copy(),
        "next_operand_b": np.frombuffer(raw["next_operand_b"], dtype="<u4").copy(),
        "next_flags": np.frombuffer(raw["next_flags"], dtype=np.uint8).copy(),
        "mid_acc_hi": np.frombuffer(raw["mid_acc_hi"], dtype="<u4").copy(),
        "mid_bit": np.frombuffer(raw["mid_bit"], dtype=np.uint8).copy(),
        "mid_valid": np.frombuffer(raw["mid_valid"], dtype=np.uint8).copy(),
        "acc_hi_valid": np.frombuffer(raw["acc_hi_valid"], dtype=np.uint8).copy(),
        "operand_b_valid": np.frombuffer(raw["operand_b_valid"], dtype=np.uint8).copy(),
        "flags_valid": np.frombuffer(raw["flags_valid"], dtype=np.uint8).copy(),
    }


def make_fixed_mdu_val_batch(per_op: int = 1000, seed: int = 20261229) -> dict[str, np.ndarray]:
    return generate_mdu_batch(8 * per_op, seed=seed, balanced_ops=True)


def numpy_mdu_batch_to_torch(
    arrs: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    bool_keys = ("mid_valid", "acc_hi_valid", "operand_b_valid", "flags_valid")
    out: dict[str, torch.Tensor] = {}
    for k, v in arrs.items():
        if k in bool_keys:
            out[k] = torch.from_numpy(v.astype(np.bool_, copy=False)).to(device)
        else:
            out[k] = torch.from_numpy(v.astype(np.int64, copy=False)).to(device)
    return out


def compute_mdu_exact_match(
    preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    lo_ok = preds["next_acc_lo"] == targets["next_acc_lo"]
    hi_ok = (~targets["acc_hi_valid"]) | (preds["next_acc_hi"] == targets["next_acc_hi"])
    b_ok = (~targets["operand_b_valid"]) | (preds["next_operand_b"] == targets["next_operand_b"])
    fl_ok = (~targets["flags_valid"]) | (preds["next_flags"] == targets["next_flags"])
    all_ok = lo_ok & hi_ok & b_ok & fl_ok
    return {
        "all_ok": all_ok,
        "lo_ok": lo_ok,
        "hi_ok": hi_ok,
        "b_ok": b_ok,
        "fl_ok": fl_ok,
    }
