"""Tests for Stage 2 (W = 4) Superscalar Rust SoC, 2D RoPE, LainVW4Core v2, and Rust-hosted loop."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lainv.model.core_w4 import LainVW4Config, LainVW4Core
from lainv.model.rope_2d import RotaryEmbedding2D
from lainv.run_elf_w4 import run_elf_on_w4_core
from lainv.soc import RustSoc
from lainv.soc_w4 import (
    RustWindowSoc,
    compute_w4_exact_match,
    generate_w4_batch,
    numpy_w4_batch_to_torch,
    w4_scenario_names,
)
from lainv.train.trainer_w4 import (
    W4HardExampleBuffer,
    _make_lr_schedule,
    compute_dynamic_scenario_weights,
    train_w4,
)

EXAMPLES_BUILD = Path(__file__).resolve().parent.parent / "examples" / "build"
OI_BUILD = Path(__file__).resolve().parent.parent / "examples" / "oi" / "build" / "rv32i"


def test_w4_rust_reference_matches_w1_bit_for_bit_across_all_11_elfs() -> None:
    elfs = [
        EXAMPLES_BUILD / "hello.elf",
        EXAMPLES_BUILD / "isa_torture.elf",
        EXAMPLES_BUILD / "quicksort.elf",
        EXAMPLES_BUILD / "sieve.elf",
        EXAMPLES_BUILD / "fib.elf",
        OI_BUILD / "p8819_galaxy.elf",
        OI_BUILD / "p4779_dijkstra.elf",
        OI_BUILD / "p7075_julian.elf",
        OI_BUILD / "p1601_p3374_combo.elf",
        OI_BUILD / "p18118_bomb.elf",
        OI_BUILD / "p1219_nqueens.elf",
    ]
    for elf in elfs:
        assert elf.exists(), f"Missing ELF: {elf}"
        s1 = RustSoc()
        s1.load_elf_file(elf)
        o1, _ = s1.run_reference(max_cycles=300_000, record_trace=False)

        s4 = RustWindowSoc()
        s4.load_elf_file(elf)
        o4, _ = s4.run_reference_window(max_windows=200_000, record_trace=False)

        assert o4["halted"] is True
        assert o4["retired_insts"] == o1["cycles"], f"retired mismatch on {elf.name}"
        assert o4["final_pc"] == o1["final_pc"], f"final_pc mismatch on {elf.name}"
        assert o4["regs"] == o1["regs"], f"regs mismatch on {elf.name}"
        assert o4["uart_output"] == o1["uart_output"], f"uart mismatch on {elf.name}"
        assert s4.read_ram(0, 65536) == s1.read_ram(0, 65536), f"RAM mismatch on {elf.name}"
        assert o4["ipc"] > 1.2, f"expected superscalar IPC > 1.2 on {elf.name}, got {o4['ipc']}"


def test_w4_datagen_9_scenarios_weights_and_2d_rope_invariants() -> None:
    names = w4_scenario_names()
    assert len(names) == 9
    assert "realistic_mix" in names

    raw = generate_w4_batch(9 * 25, seed=7, balanced_scenarios=True)
    counts = np.bincount(raw["scenario_id"], minlength=9)
    assert np.all(counts == 25)
    assert raw["insts"].shape == (225, 4)
    assert raw["alu_out"].shape == (225, 4)
    assert raw["fwd_rs1"].shape == (225, 4)
    assert raw["fwd_rs2"].shape == (225, 4)
    assert int(raw["fwd_rs1"][:, 0].max()) == 0
    assert int(raw["fwd_rs2"][:, 0].max()) == 0
    assert int(raw["fwd_rs1"].max()) >= 1 and int(raw["fwd_rs2"].max()) >= 1

    # Custom scenario weights strongly skewing toward scenario 8 (realistic_mix)
    w = [0.01] * 8 + [0.92]
    skewed = generate_w4_batch(400, seed=19, balanced_scenarios=False, scenario_weights=w)
    assert int((skewed["scenario_id"] == 8).sum()) > 300

    # Dynamic weight helper preserves floor and shifts weight to worst scenarios
    em_map = {n: 1.0 for n in names}
    em_map["raw_chain"] = 0.10
    dyn = compute_dynamic_scenario_weights(em_map, names, floor=0.04)
    assert len(dyn) == 9
    assert abs(sum(dyn) - 1.0) < 1e-3
    assert min(dyn) >= 0.04
    assert dyn[names.index("raw_chain")] > 0.50

    # 2D RoPE invariants: G_0..3 unrotated; C_{w} bit-half unrotated, lane-half rotated for w > 0
    rope = RotaryEmbedding2D(head_dim=32, lane_base=6.0)
    x = torch.randn(2, 8, 172, 32)
    y = rope(x)
    assert torch.allclose(x[:, :, 168:172, :], y[:, :, 168:172, :], atol=1e-6)
    assert torch.allclose(x[:, :, 128:136, :16], y[:, :, 128:136, :16], atol=1e-6)
    assert torch.allclose(x[:, :, 128:130, 16:], y[:, :, 128:130, 16:], atol=1e-6)  # lane 0
    assert not torch.allclose(x[:, :, 130:136, 16:], y[:, :, 130:136, 16:])  # lanes 1..3 rotated
    assert not torch.allclose(x[:, :, 5, :], y[:, :, 5, :])


def test_w4_core_v2_forward_backward_masking_and_rust_shadow_guards(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Default Plan-1 config check (d=256, h=8, d_ff=688, L_body=2, T=12 -> 24L, ~1.96M params)
    default_model = LainVW4Core(LainVW4Config())
    n_default = sum(p.numel() for p in default_model.parameters())
    assert 1_800_000 < n_default < 2_200_000

    cfg = LainVW4Config(d_model=64, n_heads=4, d_ff=128, body_layers=2, num_loops=4)
    model = LainVW4Core(cfg).to(device)

    raw = generate_w4_batch(36, seed=11, balanced_scenarios=True)
    batch = numpy_w4_batch_to_torch(raw, device)

    out = model(
        batch["pc_base"],
        batch["insts"],
        batch["rs1_vals"],
        batch["rs2_vals"],
        targets=batch,
        return_states=True,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.main_loss is not None and out.scoreboard_loss is not None
    assert out.alu_out_logits.shape == (36, 4, 32)
    assert out.fwd_rs1_logits.shape == (36, 4, 4)
    assert out.fwd_rs2_logits.shape == (36, 4, 4)
    assert out.next_pc_logits.shape == (36, 32)
    # 1 initial + 4 loops x 2 sublayers = 9 working states; 8 SA weights; 4 CA weights
    assert out.working_states is not None and len(out.working_states) == 9
    assert out.self_attn_weights is not None and len(out.self_attn_weights) == 8
    assert out.cross_attn_weights is not None and len(out.cross_attn_weights) == 4
    assert out.self_attn_weights[0].shape == (36, 4, 172, 172)
    assert out.cross_attn_weights[0].shape == (36, 4, 172, 128)

    margin = model.compute_min_signed_margin(out, batch)
    assert isinstance(margin, float)
    out.loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0

    # Masking invariance in compute_w4_exact_match: corrupted invalid alu_out / mem_wdata stays exact
    perfect = {
        "alu_out": batch["alu_out"].clone(),
        "mem_wdata": batch["mem_wdata"].clone(),
        "commit": batch["commit"].clone(),
        "rd_we": batch["rd_we"].clone(),
        "mem_op": batch["mem_op"].clone(),
        "next_pc": batch["next_pc"].clone(),
        "halt": batch["halt"].clone(),
    }
    perfect["alu_out"][~batch["alu_out_valid"]] ^= 0xDEAD_BEEF
    perfect["mem_wdata"][~batch["mem_wdata_valid"]] ^= 0xCAFE_BABE
    assert bool(compute_w4_exact_match(perfect, batch)["all_ok"].all().item())

    # Rust-hosted main loop catches mismatch & marks skipped_on_mismatch=True
    trace_file = tmp_path / "w4_trace.jsonl"
    rep = run_elf_on_w4_core(
        model,
        EXAMPLES_BUILD / "hello.elf",
        device,
        max_windows=10,
        shadow_check=True,
        stop_on_mismatch=True,
        trace_out=trace_file,
        use_cuda_graph=False,
    )
    assert rep.shadow_mismatches >= 1
    assert rep.first_mismatch is not None
    rec = json.loads(trace_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["skipped_on_mismatch"] is True
    assert len(rec["shadow_diffs"]) >= 1
    assert len(rec["disasms"]) == 4

    # Rust commit_window guard rejects non-contiguous commit mask [False, True, False, False]
    soc = RustWindowSoc()
    soc.load_elf_file(EXAMPLES_BUILD / "hello.elf")
    bad_out, _ = soc.run_window_with_backend(
        lambda pc, insts, r1, r2: (
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [False, True, False, False],
            [False, False, False, False],
            [0, 0, 0, 0],
            pc + 4,
            False,
        ),
        max_windows=2,
        shadow_check=False,
    )
    assert bad_out["runtime_error"] is not None
    assert "non-contiguous" in bad_out["runtime_error"]


def test_w4_hard_buffer_cursor_lr_continuity_and_two_phase_resume(tmp_path: Path) -> None:
    # 1. Verify ring-buffer cursor wraparound preservation across state_dict / load_state_dict
    buf = W4HardExampleBuffer(capacity=8)
    raw = generate_w4_batch(11, seed=5, balanced_scenarios=False)
    buf.add({k: v[:6] for k, v in raw.items()}, np.ones(6, dtype=bool))
    buf.add({k: v[6:11] for k, v in raw.items()}, np.ones(5, dtype=bool))
    assert buf.size == 8 and buf.cursor == 3
    buf2 = W4HardExampleBuffer(capacity=8)
    buf2.load_state_dict(buf.state_dict())
    assert buf2.size == 8 and buf2.cursor == 3

    sampled = buf2.sample(4, np.random.default_rng(0))
    assert sampled is not None
    _, chosen = sampled
    assert buf2.evict_mastered(chosen, np.array([True, False, True, False])) == 2
    assert buf2.size == 6 and buf2.cursor == 6

    # 2. Verify continuous Phase 1 -> Phase 2 LR handoff (zero jump!)
    lr_p1_end = _make_lr_schedule(
        1000, phase1_steps=1000, phase2_steps=500, warmup_steps=100, lr=1.2e-3, phase2_lr=2.0e-4, min_lr=1e-5
    )
    lr_p1_prev = _make_lr_schedule(
        999, phase1_steps=1000, phase2_steps=500, warmup_steps=100, lr=1.2e-3, phase2_lr=2.0e-4, min_lr=1e-5
    )
    assert abs(lr_p1_end - lr_p1_prev) < 1e-4

    # 3. End-to-end two-phase trainer + early replay collection + config-guarded resume
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_args = dict(
        output_dir=str(tmp_path / "run_w4"),
        device=device,
        precision="fp16" if device == "cuda" else "fp32",
        seed=42,
        d_model=64,
        n_heads=4,
        d_ff=128,
        body_layers=2,
        num_loops=4,
        bit_rope_base=128.0,
        lane_rope_base=6.0,
        dropout=0.0,
        no_qk_norm=False,
        deep_supervision_weight=0.0,
        scoreboard_loss_weight=0.5,
        steps=4,
        phase2_steps=2,
        warmup_steps=1,
        log_every=0,
        eval_every=2,
        val_per_scenario=4,
        final_val_per_scenario=4,
        eval_max_windows=2000,
        batch_size=8,
        grad_accum=2,
        compile=False,
        compile_mode="default",
        lr=1e-3,
        phase2_lr=2e-4,
        min_lr=1e-5,
        weight_decay=1e-2,
        ema_decay=0.99,
        replay_capacity=64,
        phase1_replay_frac=0.12,
        replay_frac=0.25,
        no_dynamic_weights=False,
        grad_clip=1.0,
        max_grad_scale=65536.0,
        init_from=None,
        resume=None,
        allow_config_override=False,
        eval_elfs=[str(EXAMPLES_BUILD / "hello.elf")],
        final_elfs=[],
    )
    res = train_w4(argparse.Namespace(**base_args))
    assert res["final_gate"] is not None
    assert res["hard_buf_size"] > 0
    run_dir = tmp_path / "run_w4"
    assert (run_dir / "best.pt").exists() and (run_dir / "last.pt").exists()

    # Mismatched config on --resume must fail loudly
    with pytest.raises(ValueError, match="Model config mismatch"):
        train_w4(
            argparse.Namespace(
                **{**base_args, "num_loops": 6, "resume": str(run_dir / "last.pt")}
            )
        )

    # Matching config on --resume advances cleanly
    res2 = train_w4(
        argparse.Namespace(**{**base_args, "phase2_steps": 4, "resume": str(run_dir / "last.pt")})
    )
    assert res2["num_params"] == res["num_params"]
