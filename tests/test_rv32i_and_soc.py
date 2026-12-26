"""Tests for the Rust RV32I reference core, adversarial datagen, SoC checks, and real ELFs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lainv.soc import (
    RustSoc,
    disassemble,
    generate_rv32i_batch,
    op_kind_names,
    step_rv32i,
    step_rv32i_fast,
)

EXAMPLES_BUILD = Path(__file__).resolve().parent.parent / "examples" / "build"

MEM_OP_MAP = {
    "None": 0,
    "Lb": 1,
    "Lh": 2,
    "Lw": 3,
    "Lbu": 4,
    "Lhu": 5,
    "Sb": 6,
    "Sh": 7,
    "Sw": 8,
}


def test_datagen_covers_all_40_ops_and_matches_oracles() -> None:
    names = op_kind_names()
    assert len(names) == 40
    assert "fence" in names
    batch = generate_rv32i_batch(40 * 25, seed=42, balanced_ops=True)
    counts = np.bincount(batch["op_kind"], minlength=40)
    assert np.all(counts == 25)

    # Spot-check 80 transitions against both JSON and zero-JSON fast oracles
    for i in range(80):
        inst = int(batch["inst"][i])
        pc = int(batch["pc"][i])
        r1 = int(batch["rs1_val"][i])
        r2 = int(batch["rs2_val"][i])
        ref = step_rv32i(inst, pc, r1, r2)
        fast = step_rv32i_fast(inst, pc, r1, r2)
        assert fast[0] == ref["op_kind"] == int(batch["op_kind"][i])
        assert fast[1] == ref["rd_val"] == int(batch["rd_val"][i])
        assert fast[2] == ref["next_pc"] == int(batch["next_pc"][i])
        assert fast[3] == ref["mem_addr"] == int(batch["mem_addr"][i])
        assert fast[4] == ref["mem_wdata"] == int(batch["mem_wdata"][i])
        assert fast[5] == ref["rd_idx"] == int(batch["rd_idx"][i])
        assert fast[6] == ref["rd_we"] == bool(batch["rd_we"][i])
        assert fast[7] == MEM_OP_MAP[ref["mem_op"]] == int(batch["mem_op"][i])
        assert fast[8] == ref["branch_taken"] == bool(batch["branch_taken"][i])
        assert fast[9] == ref["halt"] == bool(batch["halt"][i])
        assert fast[10] == ref["rd_val_valid"] == bool(batch["rd_val_valid"][i])
        assert fast[11] == ref["mem_addr_valid"] == bool(batch["mem_addr_valid"][i])
        assert fast[12] == ref["mem_wdata_valid"] == bool(batch["mem_wdata_valid"][i])
        assert isinstance(disassemble(inst, pc), str)


def test_baremetal_elf_programs_and_snapshot_schema() -> None:
    expected = {
        "hello.elf": (0, "Hello from Lain-V! Present day, present time.\n"),
        "fib.elf": (55, "fib: 0 1 1 2 3 5 8 13 21 34 55\n"),
        "quicksort.elf": (105, "sorted: -33 -7 -1 0 8 8 19 42 99 105\n"),
        "sieve.elf": (
            25,
            "primes<=100: 2 3 5 7 11 13 17 19 23 29 31 37 41 43 47 53 59 61 67 71 73 79 83 89 97\n",
        ),
        "isa_torture.elf": (0, "isa_torture: PASS\n"),
    }
    for fname, (exp_a0, exp_uart) in expected.items():
        elf = EXAMPLES_BUILD / fname
        assert elf.exists(), f"Missing built ELF: {elf}"
        soc = RustSoc()
        soc.load_elf_file(elf)
        record = fname == "isa_torture.elf"
        outcome, trace = soc.run_reference(max_cycles=50_000, record_trace=record)
        assert outcome["halted"] is True
        assert outcome["regs"][10] == exp_a0
        assert outcome["uart_output"] == exp_uart
        if record:
            assert len(trace) > 50
            # Verify upgraded CycleSnapshot UI fields are populated
            s0 = trace[0]
            for key in ("op_kind", "rd_val_valid", "mem_addr_valid", "mem_wdata_valid", "mem_rdata", "uart_tx_hit"):
                assert key in s0
            assert any(s["uart_tx_hit"] for s in trace)
            assert any(s["mem_rdata"] is not None for s in trace)
            # isa_torture.elf should execute auipc, fence, sra, lb, lh, lhu, ecall
            ops_seen = {op_kind_names()[s["op_kind"]] for s in trace}
            for must_op in ("auipc", "fence", "sra", "srai", "srl", "srli", "lb", "lh", "lhu", "sh", "slt", "slti", "ecall"):
                assert must_op in ops_seen, f"{must_op} not executed in isa_torture.elf"


def test_soc_ram_overflow_and_bounds_safety() -> None:
    soc = RustSoc()
    with pytest.raises(ValueError):
        soc.read_ram(0xFFFF_FFFF_FFFF_FFF0, 64)
    with pytest.raises(ValueError):
        soc.read_ram(65536, 1)
