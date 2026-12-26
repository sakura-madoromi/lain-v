"""Tests for RV32M Radix-4 MDU oracle, neural model, 18-cycle closed-loop executor, and RV32IM ELFs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from lainv.mdu import (
    compute_mdu_exact_match,
    eval_rv32m,
    generate_mdu_batch,
    mdu_op_names,
    numpy_mdu_batch_to_torch,
    run_mdu_radix4_ref,
)
from lainv.model.mdu_core import LainVMduConfig, LainVMduCore, NeuralMduExecutor
from lainv.soc import RustSoc
from lainv.soc_w4 import RustWindowSoc

OI_RV32I = Path(__file__).resolve().parent.parent / "examples" / "oi" / "build" / "rv32i"
OI_RV32IM = Path(__file__).resolve().parent.parent / "examples" / "oi" / "build" / "rv32im"


def test_mdu_oracle_and_datagen_bindings() -> None:
    names = mdu_op_names()
    assert names == ["mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"]

    # Verify all RISC-V spec traps via Python bindings
    assert eval_rv32m(4, 0x80000000, 0xFFFFFFFF) == 0x80000000
    assert eval_rv32m(6, 0x80000000, 0xFFFFFFFF) == 0
    assert eval_rv32m(4, 42, 0) == 0xFFFFFFFF
    assert eval_rv32m(6, 42, 0) == 42

    res, trace = run_mdu_radix4_ref(1, 0x80000000, 2, record_cycles=True)
    assert res == 0xFFFFFFFF
    assert len(trace) == 18

    batch = generate_mdu_batch(800, seed=77, balanced_ops=True)
    assert batch["phase"].shape == (800,)
    assert np.all(np.bincount(batch["funct3"], minlength=8) == 100)


def test_mdu_neural_core_forward_backward_margin_and_closed_loop() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = LainVMduConfig(d_model=64, n_heads=4, d_ff=128, body_layers=2, num_loops=4)
    model = LainVMduCore(cfg).to(device)

    raw = generate_mdu_batch(32, seed=99, balanced_ops=True)
    batch = numpy_mdu_batch_to_torch(raw, device)
    out = model(
        batch["phase"],
        batch["funct3"],
        batch["acc_hi"],
        batch["acc_lo"],
        batch["operand_b"],
        batch["flags"],
        targets=batch,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.mid_loss is not None and torch.isfinite(out.mid_loss)
    out.loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    margins = model.compute_per_sample_min_margin(out, batch)
    assert margins.shape == (32,)
    preds = model.decode_predictions(out)
    em = compute_mdu_exact_match(preds, batch)
    assert em["all_ok"].shape == (32,)

    # Closed-loop 18-cycle rollout + B=1 CUDA/HIP Graph executor
    model.eval()
    f3 = torch.tensor([0, 4, 6], dtype=torch.long, device=device)
    r1 = torch.tensor([123, 0x80000000, 77], dtype=torch.long, device=device)
    r2 = torch.tensor([456, 0xFFFFFFFF, 10], dtype=torch.long, device=device)
    res, tr = model.run_closed_loop_batch(f3, r1, r2, record_cycles=True)
    assert res.shape == (3,)
    assert tr is not None and len(tr) == 18

    exec_b1 = NeuralMduExecutor(model, device, use_cuda_graph=(device.type == "cuda"))
    val_b1 = exec_b1(0, 123, 456)
    assert val_b1 == int(res[0].item())


def test_rv32im_elfs_match_rv32i_and_w1_bit_for_bit() -> None:
    progs = [
        "mdu_torture",
        "p8819_galaxy",
        "p4779_dijkstra",
        "p7075_julian",
        "p1601_p3374_combo",
        "p18118_bomb",
        "p1219_nqueens",
    ]
    for name in progs:
        im_elf = OI_RV32IM / f"{name}.elf"
        assert im_elf.exists(), f"Missing RV32IM ELF: {im_elf}"

        # 1. W=1 reference execution on RV32IM
        soc1 = RustSoc()
        soc1.load_elf_file(im_elf)
        out1, _ = soc1.run_reference(max_cycles=300_000, record_trace=False)
        assert out1["halted"] is True

        # 2. W=4 + MDU frontend dispatch execution on RV32IM
        soc4 = RustWindowSoc()
        soc4.load_elf_file(im_elf)
        out4, _ = soc4.run_reference_window(max_windows=150_000, record_trace=False)
        assert out4["halted"] is True
        assert out4["shadow_mismatches"] == 0
        assert out4["uart_output"] == out1["uart_output"]
        assert out4["regs"] == out1["regs"]
        assert out4["retired_insts"] == out1["cycles"]

        # 3. For OI programs, verify RV32IM UART & a0 match RV32I bit-for-bit!
        i_elf = OI_RV32I / f"{name}.elf"
        if i_elf.exists():
            soc_i = RustWindowSoc()
            soc_i.load_elf_file(i_elf)
            out_i, _ = soc_i.run_reference_window(max_windows=150_000, record_trace=False)
            assert out4["uart_output"] == out_i["uart_output"]
            assert out4["regs"][10] == out_i["regs"][10]
