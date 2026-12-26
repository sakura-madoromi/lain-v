"""Tests for upgraded LainVCore, run_elf fast/error paths, and two-phase trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from lainv.model.core import LainVConfig, LainVCore, bits_to_u32, u32_to_bits
from lainv.run_elf import run_elf_on_neural_core
from lainv.soc import generate_rv32i_batch
from lainv.train.dataset import compute_cycle_exact_match, numpy_batch_to_torch
from lainv.train.trainer import HardExampleBuffer, build_optimizer_param_groups, train

EXAMPLES_BUILD = Path(__file__).resolve().parent.parent / "examples" / "build"


def test_u32_bit_roundtrip() -> None:
    vals = torch.tensor([0, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0x1234_5678], dtype=torch.long)
    shifts = torch.arange(32, dtype=torch.long)
    bits = u32_to_bits(vals, shifts)
    assert bits.shape == (6, 32)
    packed = bits_to_u32(bits, shifts)
    assert torch.equal(vals, packed)


def test_core_forward_backward_margin_and_state_export() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = LainVConfig(d_model=64, n_heads=4, d_ff=176, encoder_layers=0, num_loops=9)
    model = LainVCore(cfg).to(device)

    raw = generate_rv32i_batch(64, seed=7, balanced_ops=False)
    batch = numpy_batch_to_torch(raw, device)

    out = model(
        batch["inst"],
        batch["pc"],
        batch["rs1_val"],
        batch["rs2_val"],
        targets=batch,
        return_states=True,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.bit_logits.shape == (64, 32, 4)
    assert out.working_states is not None and len(out.working_states) == 10
    assert out.self_attn_weights is not None and out.self_attn_weights[0].shape == (64, 4, 36, 36)
    assert out.cross_attn_weights is not None and out.cross_attn_weights[0].shape == (64, 4, 36, 32)

    margin = model.compute_min_signed_margin(out, batch)
    assert isinstance(margin, float)

    out.loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0

    preds = model.decode_predictions(out)
    em = compute_cycle_exact_match(preds, batch)
    assert em["all_ok"].shape == (64,)

    # Verify split weight decay puts norms/biases/embeddings into 0.0 WD group
    groups = build_optimizer_param_groups(model, 1e-2)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 1e-2
    assert groups[1]["weight_decay"] == 0.0
    # Verify num_loops > max_loops guard raises ValueError
    with pytest.raises(ValueError, match="max_loops"):
        model(batch["inst"], batch["pc"], batch["rs1_val"], batch["rs2_val"], num_loops=99)


def test_hard_example_buffer_eviction_and_state_roundtrip() -> None:
    import numpy as np

    buf = HardExampleBuffer(capacity=10)
    raw = generate_rv32i_batch(12, seed=99, balanced_ops=False)
    buf.add(raw, np.ones(12, dtype=bool))
    assert buf.size == 10  # wrapped to capacity

    rng = np.random.default_rng(0)
    sampled = buf.sample(6, rng)
    assert sampled is not None
    _, chosen = sampled
    assert len(chosen) == 6
    # Evict half of the sampled entries as mastered
    mastered = np.array([True, False, True, False, True, False])
    dropped = buf.evict_mastered(chosen, mastered)
    assert dropped == 3
    assert buf.size == 7

    # State dict roundtrip preserves remaining buffer cleanly
    state = buf.state_dict()
    buf2 = HardExampleBuffer(capacity=10)
    buf2.load_state_dict(state)
    assert buf2.size == 7


def test_run_elf_stop_on_mismatch_writes_failing_trace(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = LainVConfig(d_model=64, n_heads=4, d_ff=176, encoder_layers=0, num_loops=4)
    model = LainVCore(cfg).to(device)
    trace_file = tmp_path / "fail_trace.jsonl"
    rep = run_elf_on_neural_core(
        model,
        EXAMPLES_BUILD / "hello.elf",
        device,
        max_cycles=10,
        shadow_check=True,
        stop_on_mismatch=True,
        trace_out=trace_file,
    )
    assert rep.shadow_mismatches >= 1
    assert rep.first_mismatch is not None
    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 1
    rec = json.loads(lines[-1])
    assert "shadow_diffs" in rec
    assert "neural_min_bit_conf" in rec
    assert "neural_head_min_conf" in rec


def test_trainer_two_phase_resume_and_missing_elf_error(tmp_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_args = dict(
        output_dir=str(tmp_path / "run"),
        device=device,
        precision="fp16" if device == "cuda" else "fp32",
        seed=123,
        d_model=64,
        n_heads=4,
        d_ff=176,
        encoder_layers=0,
        num_loops=4,
        rope_base=128.0,
        dropout=0.0,
        no_swiglu=False,
        no_qk_norm=False,
        no_loop_emb=False,
        no_input_reinjection=False,
        no_decouple_ctrl_rope=False,
        steps=4,
        phase2_steps=2,
        warmup_steps=1,
        log_every=0,
        eval_every=2,
        val_per_op=4,
        final_val_per_op=4,
        batch_size=16,
        grad_accum=2,
        compile=False,
        compile_mode="default",
        lr=1e-3,
        phase2_lr=2e-4,
        min_lr=1e-5,
        weight_decay=1e-2,
        ema_decay=0.99,
        replay_capacity=256,
        replay_frac=0.25,
        grad_clip=1.0,
        max_grad_scale=65536.0,
        init_from=None,
        resume=None,
        eval_elfs=[str(EXAMPLES_BUILD / "hello.elf")],
    )

    # Missing ELF must fail immediately
    bad_args = argparse.Namespace(**{**base_args, "eval_elfs": [str(tmp_path / "missing.elf")]})
    with pytest.raises(FileNotFoundError):
        train(bad_args)

    # Run Phase 1 + Phase 2 end-to-end
    res = train(argparse.Namespace(**base_args))
    assert res["final_gate"] is not None
    run_dir = tmp_path / "run"
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "final_gate.json").exists()

    # Resume from last.pt for 2 more steps
    resumed_args = argparse.Namespace(
        **{**base_args, "phase2_steps": 4, "resume": str(run_dir / "last.pt")}
    )
    res2 = train(resumed_args)
    assert res2["num_params"] == res["num_params"]
