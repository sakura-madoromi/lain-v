"""Python interface to the Rust RV32I SoC shell (`lainv._soc`) and neural/shadow runners."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from lainv import _soc
except ImportError:  # pragma: no cover
    _soc = None  # type: ignore[assignment]


def _require_soc():
    if _soc is None:
        raise ImportError(
            "lainv._soc Rust extension is not built for this interpreter; rebuild crates/lainv-py"
        )
    return _soc


def op_kind_names() -> list[str]:
    return list(_require_soc().op_kind_names())


def disassemble(inst: int, pc: int) -> str:
    return str(_require_soc().disassemble_py(int(inst) & 0xFFFFFFFF, int(pc) & 0xFFFFFFFF))


def step_rv32i(inst: int, pc: int, rs1_val: int, rs2_val: int) -> dict[str, Any]:
    raw = _require_soc().step_rv32i_py(
        int(inst) & 0xFFFFFFFF,
        int(pc) & 0xFFFFFFFF,
        int(rs1_val) & 0xFFFFFFFF,
        int(rs2_val) & 0xFFFFFFFF,
    )
    return json.loads(raw)


def step_rv32i_fast(
    inst: int, pc: int, rs1_val: int, rs2_val: int
) -> tuple[int, int, int, int, int, int, bool, int, bool, bool, bool, bool, bool]:
    """Zero-JSON fast oracle returning native tuple:
    (op_kind, rd_val, next_pc, mem_addr, mem_wdata, rd_idx, rd_we, mem_op,
     branch_taken, halt, rd_val_valid, mem_addr_valid, mem_wdata_valid).
    """
    return _require_soc().step_rv32i_fast(
        int(inst) & 0xFFFFFFFF,
        int(pc) & 0xFFFFFFFF,
        int(rs1_val) & 0xFFFFFFFF,
        int(rs2_val) & 0xFFFFFFFF,
    )


def generate_rv32i_batch(
    count: int, seed: int, *, balanced_ops: bool = False
) -> dict[str, np.ndarray]:
    """Generate `count` adversarial RV32I transitions directly from Rust into zero-copy NumPy arrays."""
    raw = _require_soc().gen_training_batch(int(count), int(seed), bool(balanced_ops))
    u32_keys = ("inst", "pc", "rs1_val", "rs2_val", "rd_val", "next_pc", "mem_addr", "mem_wdata")
    u8_keys = (
        "op_kind",
        "rd_idx",
        "rd_we",
        "mem_op",
        "branch_taken",
        "halt",
        "rd_val_valid",
        "mem_addr_valid",
        "mem_wdata_valid",
    )
    out: dict[str, np.ndarray] = {}
    for k in u32_keys:
        out[k] = np.frombuffer(raw[k], dtype="<u4").copy()
    for k in u8_keys:
        out[k] = np.frombuffer(raw[k], dtype=np.uint8).copy()
    return out


@dataclass
class ElfRunReport:
    elf_path: str
    cycles: int
    halted: bool
    final_pc: int
    a0: int
    uart_output: str
    shadow_mismatches: int
    first_mismatch: dict[str, Any] | None
    elapsed_sec: float
    runtime_error: str | None = None


class RustSoc:
    """Thin ergonomic wrapper over `lainv._soc.PySoc` exposing external CPU/RAM/UART state."""

    def __init__(self) -> None:
        self._inner = _require_soc().PySoc()

    def load_elf_file(self, path: str | Path) -> int:
        return int(self._inner.load_elf_file(str(path)))

    def load_elf_bytes(self, data: bytes) -> int:
        return int(self._inner.load_elf_bytes(data))

    def fetch(self) -> tuple[int, int, int, int]:
        inst, pc, rs1, rs2 = self._inner.fetch()
        return int(inst), int(pc), int(rs1), int(rs2)

    def commit(
        self,
        *,
        inst: int,
        pc: int,
        rs1_val: int,
        rs2_val: int,
        rd_val: int,
        next_pc: int,
        mem_addr: int,
        mem_wdata: int,
        rd_idx: int,
        rd_we: bool,
        mem_op: int,
        branch_taken: bool,
        halt: bool,
        record_snapshot: bool = False,
        op_kind: int | None = None,
        rd_val_valid: bool | None = None,
        mem_addr_valid: bool | None = None,
        mem_wdata_valid: bool | None = None,
    ) -> dict[str, Any] | None:
        raw = self._inner.commit(
            int(inst) & 0xFFFFFFFF,
            int(pc) & 0xFFFFFFFF,
            int(rs1_val) & 0xFFFFFFFF,
            int(rs2_val) & 0xFFFFFFFF,
            int(rd_val) & 0xFFFFFFFF,
            int(next_pc) & 0xFFFFFFFF,
            int(mem_addr) & 0xFFFFFFFF,
            int(mem_wdata) & 0xFFFFFFFF,
            int(rd_idx) & 0x1F,
            bool(rd_we),
            int(mem_op),
            bool(branch_taken),
            bool(halt),
            bool(record_snapshot),
            op_kind,
            rd_val_valid,
            mem_addr_valid,
            mem_wdata_valid,
        )
        return json.loads(raw) if raw is not None else None

    def commit_fast(
        self,
        *,
        inst: int,
        pc: int,
        rs1_val: int,
        rs2_val: int,
        rd_val: int,
        next_pc: int,
        mem_addr: int,
        mem_wdata: int,
        rd_idx: int,
        rd_we: bool,
        mem_op: int,
        branch_taken: bool,
        halt: bool,
    ) -> int | None:
        """Zero-JSON hot-loop commit returning emitted UART byte (0..255) or None."""
        return self._inner.commit_fast(
            int(inst) & 0xFFFFFFFF,
            int(pc) & 0xFFFFFFFF,
            int(rs1_val) & 0xFFFFFFFF,
            int(rs2_val) & 0xFFFFFFFF,
            int(rd_val) & 0xFFFFFFFF,
            int(next_pc) & 0xFFFFFFFF,
            int(mem_addr) & 0xFFFFFFFF,
            int(mem_wdata) & 0xFFFFFFFF,
            int(rd_idx) & 0x1F,
            bool(rd_we),
            int(mem_op),
            bool(branch_taken),
            bool(halt),
        )

    def run_reference(
        self, *, max_cycles: int = 200_000, record_trace: bool = False
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        out_raw, trace_raw = self._inner.run_reference(int(max_cycles), bool(record_trace))
        return json.loads(out_raw), [json.loads(s) for s in trace_raw]

    @property
    def halted(self) -> bool:
        return bool(self._inner.halted)

    @property
    def cycles(self) -> int:
        return int(self._inner.cycles)

    @property
    def pc(self) -> int:
        return int(self._inner.pc)

    def regs(self) -> list[int]:
        return [int(x) for x in self._inner.regs()]

    def uart_text(self) -> str:
        return str(self._inner.uart_text())

    def read_ram(self, addr: int, length: int) -> bytes:
        return bytes(self._inner.read_ram(int(addr), int(length)))
