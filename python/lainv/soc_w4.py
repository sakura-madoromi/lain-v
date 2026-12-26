"""Python bindings for Stage 2 (W = 4) Superscalar Rust SoC host loop & adversarial datagen."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lainv.soc import _require_soc

WINDOW_WIDTH = 4


def w4_scenario_names() -> list[str]:
    return list(_require_soc().w4_scenario_names())


def generate_w4_batch(
    count: int,
    seed: int,
    *,
    balanced_scenarios: bool = False,
    scenario_weights: list[float] | None = None,
) -> dict[str, np.ndarray]:
    """Generate `count` hardware-consistent W=4 superscalar windows from Rust."""
    raw = _require_soc().gen_window_batch(
        int(count),
        int(seed),
        bool(balanced_scenarios),
        [float(w) for w in scenario_weights] if scenario_weights is not None else None,
    )
    n = int(count)
    return {
        "pc_base": np.frombuffer(raw["pc_base"], dtype="<u4").copy(),
        "insts": np.frombuffer(raw["insts"], dtype="<u4").reshape(n, WINDOW_WIDTH).copy(),
        "rs1_vals": np.frombuffer(raw["rs1_vals"], dtype="<u4").reshape(n, WINDOW_WIDTH).copy(),
        "rs2_vals": np.frombuffer(raw["rs2_vals"], dtype="<u4").reshape(n, WINDOW_WIDTH).copy(),
        "alu_out": np.frombuffer(raw["alu_out"], dtype="<u4").reshape(n, WINDOW_WIDTH).copy(),
        "mem_wdata": np.frombuffer(raw["mem_wdata"], dtype="<u4").reshape(n, WINDOW_WIDTH).copy(),
        "commit": np.frombuffer(raw["commit"], dtype=np.uint8).reshape(n, WINDOW_WIDTH).copy(),
        "rd_we": np.frombuffer(raw["rd_we"], dtype=np.uint8).reshape(n, WINDOW_WIDTH).copy(),
        "mem_op": np.frombuffer(raw["mem_op"], dtype=np.uint8).reshape(n, WINDOW_WIDTH).copy(),
        "next_pc": np.frombuffer(raw["next_pc"], dtype="<u4").copy(),
        "halt": np.frombuffer(raw["halt"], dtype=np.uint8).copy(),
        "alu_out_valid": np.frombuffer(raw["alu_out_valid"], dtype=np.uint8)
        .reshape(n, WINDOW_WIDTH)
        .copy(),
        "mem_wdata_valid": np.frombuffer(raw["mem_wdata_valid"], dtype=np.uint8)
        .reshape(n, WINDOW_WIDTH)
        .copy(),
        "op_kinds": np.frombuffer(raw["op_kinds"], dtype=np.uint8).reshape(n, WINDOW_WIDTH).copy(),
        "fwd_rs1": np.frombuffer(raw["fwd_rs1"], dtype=np.uint8).reshape(n, WINDOW_WIDTH).copy(),
        "fwd_rs2": np.frombuffer(raw["fwd_rs2"], dtype=np.uint8).reshape(n, WINDOW_WIDTH).copy(),
        "scenario_id": np.frombuffer(raw["scenario_id"], dtype=np.uint8).copy(),
    }


def make_fixed_w4_val_batch(per_scenario: int = 1000, seed: int = 20261223) -> dict[str, np.ndarray]:
    n_scen = len(w4_scenario_names())
    return generate_w4_batch(n_scen * per_scenario, seed=seed, balanced_scenarios=True)


def numpy_w4_batch_to_torch(
    arrs: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    bool_keys = ("commit", "rd_we", "halt", "alu_out_valid", "mem_wdata_valid")
    out: dict[str, torch.Tensor] = {}
    for k, v in arrs.items():
        if k in bool_keys:
            out[k] = torch.from_numpy(v.astype(np.bool_, copy=False)).to(device)
        else:
            out[k] = torch.from_numpy(v.astype(np.int64, copy=False)).to(device)
    return out


def compute_w4_exact_match(
    preds: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Strict per-window boolean exact match across all semantically active W=4 bus pins."""
    pc_ok = preds["next_pc"] == targets["next_pc"]
    halt_ok = preds["halt"] == targets["halt"]
    commit_ok = (preds["commit"] == targets["commit"]).all(dim=-1)
    rd_we_ok = (preds["rd_we"] == targets["rd_we"]).all(dim=-1)
    mem_op_ok = (preds["mem_op"] == targets["mem_op"]).all(dim=-1)
    alu_ok = ((~targets["alu_out_valid"]) | (preds["alu_out"] == targets["alu_out"])).all(dim=-1)
    mw_ok = ((~targets["mem_wdata_valid"]) | (preds["mem_wdata"] == targets["mem_wdata"])).all(
        dim=-1
    )
    all_ok = pc_ok & halt_ok & commit_ok & rd_we_ok & mem_op_ok & alu_ok & mw_ok
    return {
        "all_ok": all_ok,
        "pc_ok": pc_ok,
        "alu_ok": alu_ok,
        "mw_ok": mw_ok,
        "ctrl_ok": commit_ok & rd_we_ok & mem_op_ok & halt_ok,
    }


@dataclass
class WindowElfReport:
    elf_path: str
    windows: int
    retired_insts: int
    ipc: float
    halted: bool
    final_pc: int
    a0: int
    uart_output: str
    shadow_mismatches: int
    first_mismatch: dict[str, Any] | None
    runtime_error: str | None
    elapsed_sec: float
    cpu_windows: int = 0
    mdu_ops: int = 0


class RustWindowSoc:
    """Thin wrapper over Rust-hosted W=4 superscalar execution & Shadow verification."""

    def __init__(self) -> None:
        self._inner = _require_soc().PySoc()

    def load_elf_file(self, path: str | Path) -> int:
        return int(self._inner.load_elf_file(str(path)))

    def load_elf_bytes(self, data: bytes) -> int:
        return int(self._inner.load_elf_bytes(data))

    def run_reference_window(
        self, *, max_windows: int = 200_000, record_trace: bool = False
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        out_raw, trace_raw = self._inner.run_reference_window(int(max_windows), bool(record_trace))
        return json.loads(out_raw), [json.loads(s) for s in trace_raw]

    def run_window_with_backend(
        self,
        backend_fn: Callable[
            [int, tuple[int, ...], tuple[int, ...], tuple[int, ...]],
            tuple[
                list[int], list[int], list[bool], list[bool], list[int], int, bool
            ],
        ],
        *,
        max_windows: int = 100_000,
        shadow_check: bool = True,
        stop_on_mismatch: bool = False,
        record_trace: bool = False,
        mdu_fn: Callable[[int, int, int], int] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        out_raw, trace_raw = self._inner.run_window_with_backend(
            backend_fn,
            int(max_windows),
            bool(shadow_check),
            bool(stop_on_mismatch),
            bool(record_trace),
            mdu_fn,
        )
        return json.loads(out_raw), [json.loads(s) for s in trace_raw]

    def regs(self) -> list[int]:
        return [int(x) for x in self._inner.regs()]

    def read_ram(self, addr: int, length: int) -> bytes:
        return bytes(self._inner.read_ram(int(addr), int(length)))
