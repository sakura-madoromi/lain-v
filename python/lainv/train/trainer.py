"""Two-phase on-the-fly infinite-stream trainer for Lain-V 32-bit Bit-Sliced RV32I Core.

Features:
- Split weight decay (0.0 on biases, LayerNorm/RMSNorm, embeddings, gates/scales)
- Exponential Moving Average (EMA) weights for crisp tail generalization
- Capped FP16 GradScaler for long-horizon hard-attention stability
- Two-phase schedule: Phase 1 broad coverage -> Phase 2 low-LR online hard-example replay
- Strict checkpoint ranking: `(total_errors, elf_fail_flag, -min_signed_margin, val_loss)`
- Resumable `last.pt` saved on every eval interval + final fresh-seed `val_per_op=5000` gate
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from lainv.model.core import LainVConfig, LainVCore
from lainv.run_elf import run_elf_on_neural_core
from lainv.soc import generate_rv32i_batch, op_kind_names
from lainv.train.dataset import (
    compute_cycle_exact_match,
    make_fixed_val_batch,
    numpy_batch_to_torch,
)

BATCH_KEYS = (
    "inst",
    "pc",
    "rs1_val",
    "rs2_val",
    "op_kind",
    "rd_val",
    "next_pc",
    "mem_addr",
    "mem_wdata",
    "rd_idx",
    "rd_we",
    "mem_op",
    "branch_taken",
    "halt",
    "rd_val_valid",
    "mem_addr_valid",
    "mem_wdata_valid",
)


def _resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def build_optimizer_param_groups(
    model: LainVCore, weight_decay: float
) -> list[dict[str, object]]:
    """Apply weight decay only to >=2D Linear weights; 0.0 on norms, biases, embeddings, scales."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    no_decay_keywords = ("bias", "norm", "emb", "ctrl_init", "scale", "gate")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name.lower() for k in no_decay_keywords):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def _atomic_torch_save(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class HardExampleBuffer:
    """Ring buffer storing mispredicted RV32I transitions with live eviction of mastered samples."""

    def __init__(self, capacity: int = 16_384) -> None:
        self.capacity = capacity
        self.size = 0
        self.cursor = 0
        self.storage: dict[str, np.ndarray] | None = None

    def add(self, batch_np: dict[str, np.ndarray], fail_mask: np.ndarray) -> int:
        idx = np.flatnonzero(fail_mask)
        n_add = int(idx.shape[0])
        if n_add == 0 or self.capacity <= 0:
            return 0
        if n_add > self.capacity:
            idx = idx[-self.capacity :]
            n_add = self.capacity

        if self.storage is None:
            self.storage = {
                k: np.empty((self.capacity,), dtype=batch_np[k].dtype) for k in BATCH_KEYS
            }

        end = self.cursor + n_add
        if end <= self.capacity:
            for k in BATCH_KEYS:
                self.storage[k][self.cursor : end] = batch_np[k][idx]
        else:
            first = self.capacity - self.cursor
            second = n_add - first
            for k in BATCH_KEYS:
                self.storage[k][self.cursor :] = batch_np[k][idx[:first]]
                self.storage[k][:second] = batch_np[k][idx[first:]]
        self.cursor = end % self.capacity
        self.size = min(self.capacity, self.size + n_add)
        return n_add

    def sample(
        self, n: int, rng: np.random.Generator
    ) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        if self.storage is None or self.size == 0 or n <= 0:
            return None
        actual_n = min(n, self.size)
        chosen = rng.choice(self.size, size=actual_n, replace=False)
        return {k: self.storage[k][chosen] for k in BATCH_KEYS}, chosen

    def evict_mastered(self, chosen_indices: np.ndarray, mastered_mask: np.ndarray) -> int:
        """Evict replayed samples that the model now predicts correctly (prevents stale overfitting)."""
        if self.storage is None or self.size == 0:
            return 0
        to_drop = np.sort(chosen_indices[mastered_mask])[::-1]
        dropped = 0
        for pos in to_drop:
            p = int(pos)
            if p >= self.size:
                continue
            last = self.size - 1
            if p != last:
                for k in BATCH_KEYS:
                    self.storage[k][p] = self.storage[k][last]
            self.size -= 1
            dropped += 1
        self.cursor = self.size % max(self.capacity, 1)
        return dropped

    def state_dict(self) -> dict[str, object]:
        return {
            "capacity": self.capacity,
            "size": self.size,
            "cursor": self.cursor,
            "storage": (
                {k: v[: self.size].copy() for k, v in self.storage.items()}
                if (self.storage is not None and self.size > 0)
                else None
            ),
        }

    def load_state_dict(self, state: dict[str, object] | None) -> None:
        if not state:
            return
        self.size = int(state.get("size", 0))
        self.cursor = int(state.get("cursor", 0)) % max(self.capacity, 1)
        raw_storage = state.get("storage")
        if raw_storage is not None and self.size > 0:
            assert isinstance(raw_storage, dict)
            self.size = min(self.size, self.capacity)
            self.storage = {
                k: np.empty((self.capacity,), dtype=raw_storage[k].dtype) for k in BATCH_KEYS
            }
            for k in BATCH_KEYS:
                self.storage[k][: self.size] = raw_storage[k][: self.size]
            self.cursor = self.size % max(self.capacity, 1)


@torch.no_grad()
def _update_ema(ema_model: LainVCore, model: LainVCore, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_fixed_val(
    model: LainVCore,
    val_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 2048,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, object]:
    model.eval()
    n = int(val_np["inst"].shape[0])
    total_loss = 0.0
    min_margin = float("inf")
    all_ok_list = []
    pc_ok_list = []
    rd_ok_list = []
    ma_ok_list = []
    mw_ok_list = []
    ctrl_ok_list = []

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else nullcontext()
    )

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sl = {k: v[start:end] for k, v in val_np.items()}
        batch = numpy_batch_to_torch(sl, device)
        with amp_ctx:
            out = model(
                batch["inst"],
                batch["pc"],
                batch["rs1_val"],
                batch["rs2_val"],
                targets=batch,
            )
        assert out.loss is not None
        total_loss += float(out.loss.item()) * (end - start)
        m = model.compute_min_signed_margin(out, batch)
        if m < min_margin:
            min_margin = m
        preds = model.decode_predictions(out)
        em = compute_cycle_exact_match(preds, batch)
        all_ok_list.append(em["all_ok"].cpu().numpy())
        pc_ok_list.append(em["pc_ok"].cpu().numpy())
        rd_ok_list.append(em["rd_ok"].cpu().numpy())
        ma_ok_list.append(em["ma_ok"].cpu().numpy())
        mw_ok_list.append(em["mw_ok"].cpu().numpy())
        ctrl_ok_list.append(em["ctrl_ok"].cpu().numpy())

    all_ok = np.concatenate(all_ok_list)
    op_kinds = val_np["op_kind"]
    names = op_kind_names()
    per_op: dict[str, float] = {}
    worst_ops: list[tuple[str, float, int]] = []
    for k, name in enumerate(names):
        mask = op_kinds == k
        if mask.any():
            acc = float(all_ok[mask].mean())
            errs = int((~all_ok[mask]).sum())
            per_op[name] = round(acc, 6)
            worst_ops.append((name, acc, errs))
    worst_ops.sort(key=lambda x: (x[1], -x[2]))

    total_errors = int((~all_ok).sum())
    exact_match = float(all_ok.mean())
    raw_loss = total_loss / max(n, 1)
    raw_margin = min_margin if math.isfinite(min_margin) else 0.0
    return {
        "loss": round(raw_loss, 6),
        "raw_loss": raw_loss,
        "cycle_exact_match": exact_match,
        "total_errors": total_errors,
        "total_examples": n,
        "min_signed_margin": round(raw_margin, 5),
        "raw_min_signed_margin": raw_margin,
        "next_pc_em": round(float(np.concatenate(pc_ok_list).mean()), 6),
        "rd_val_em": round(float(np.concatenate(rd_ok_list).mean()), 6),
        "mem_addr_em": round(float(np.concatenate(ma_ok_list).mean()), 6),
        "mem_wdata_em": round(float(np.concatenate(mw_ok_list).mean()), 6),
        "ctrl_em": round(float(np.concatenate(ctrl_ok_list).mean()), 6),
        "worst_5_ops": [
            {"op": op, "em": round(acc, 6), "errors": errs} for op, acc, errs in worst_ops[:5]
        ],
        "per_op_em": per_op,
    }


def _evaluate_elfs(
    model: LainVCore, elf_paths: list[Path], device: torch.device
) -> tuple[dict[str, object], bool, str]:
    elf_reports: dict[str, object] = {}
    parts: list[str] = []
    all_ok = True
    for ep in elf_paths:
        rep = run_elf_on_neural_core(
            model, ep, device, max_cycles=25_000, shadow_check=True, stop_on_mismatch=True
        )
        ok = rep.halted and rep.shadow_mismatches == 0 and rep.runtime_error is None
        all_ok = all_ok and ok
        elf_reports[ep.stem] = {
            "ok": ok,
            "halted": rep.halted,
            "cycles": rep.cycles,
            "a0": rep.a0,
            "mismatches": rep.shadow_mismatches,
            "runtime_error": rep.runtime_error,
            "elapsed_sec": rep.elapsed_sec,
            "uart": rep.uart_output.strip(),
        }
        status = "OK" if ok else f"ERR@{rep.cycles}"
        parts.append(f"{ep.stem}:{status}")
    return elf_reports, all_ok, " | elfs=[" + ", ".join(parts) + "]"


def _make_lr_schedule(
    step: int,
    *,
    phase1_steps: int,
    phase2_steps: int,
    warmup_steps: int,
    lr: float,
    phase2_lr: float,
    min_lr: float,
) -> float:
    """Return LR multiplier relative to base `lr` across Phase 1 + Phase 2."""
    min_ratio = min_lr / max(lr, 1e-12)
    if step < phase1_steps:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(max((step - warmup_steps) / max(1, phase1_steps - warmup_steps), 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    # Phase 2: cosine decay from phase2_lr -> min_lr * 0.5
    p2_step = step - phase1_steps
    p2_progress = min(max(p2_step / max(1, phase2_steps), 0.0), 1.0)
    p2_start = phase2_lr / max(lr, 1e-12)
    p2_end = (min_lr * 0.5) / max(lr, 1e-12)
    return p2_end + (p2_start - p2_end) * 0.5 * (1.0 + math.cos(math.pi * p2_progress))


def train(args: argparse.Namespace) -> dict[str, object]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    replay_rng = np.random.default_rng(args.seed + 77_777)

    # Validate ELF paths strictly before spending GPU time
    elf_paths: list[Path] = []
    for p in args.eval_elfs:
        ep = Path(p)
        if not ep.exists():
            raise FileNotFoundError(f"--eval-elfs path does not exist: {ep}")
        elf_paths.append(ep)

    device = _resolve_device(args.device)
    amp_dtype = _resolve_amp_dtype(args.precision, device)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=32768.0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = LainVConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        encoder_layers=args.encoder_layers,
        num_loops=args.num_loops,
        rope_base=args.rope_base,
        dropout=args.dropout,
        use_swiglu=not args.no_swiglu,
        qk_norm=not args.no_qk_norm,
        use_loop_emb=not args.no_loop_emb,
        use_input_reinjection=not args.no_input_reinjection,
        decouple_ctrl_rope=not args.no_decouple_ctrl_rope,
    )
    model = LainVCore(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    phase1_steps = args.steps
    phase2_steps = args.phase2_steps
    total_steps = phase1_steps + phase2_steps
    warmup_steps = min(args.warmup_steps, max(1, phase1_steps // 5))

    param_groups = build_optimizer_param_groups(model, args.weight_decay)
    use_fused_opt = device.type == "cuda" and torch.version.hip is None
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, fused=use_fused_opt)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _make_lr_schedule(
            s,
            phase1_steps=phase1_steps,
            phase2_steps=phase2_steps,
            warmup_steps=warmup_steps,
            lr=args.lr,
            phase2_lr=args.phase2_lr,
            min_lr=args.min_lr,
        ),
    )

    start_step = 0
    best_rank_key: tuple[int, int, float, float] = (1, 10**9, 1e9, 1e9)
    best_em = -1.0
    hard_buf = HardExampleBuffer(capacity=args.replay_capacity)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("ema_state_dict") is not None:
            ema_model.load_state_dict(ckpt["ema_state_dict"])
        else:
            ema_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("hard_buf_state") is not None:
            hard_buf.load_state_dict(ckpt["hard_buf_state"])
        if ckpt.get("replay_rng_state") is not None:
            replay_rng.bit_generator.state = ckpt["replay_rng_state"]
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu(), device=device)
        start_step = int(ckpt.get("step", 0))
        if "best_rank_key" in ckpt:
            best_rank_key = tuple(ckpt["best_rank_key"])  # type: ignore[assignment]
        best_em = float(ckpt.get("best_val_cycle_exact_match", -1.0))
        print(
            f"Resumed full training state from {args.resume} at step {start_step} "
            f"(replay_buf={hard_buf.size})",
            flush=True,
        )
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(state)
        ema_model.load_state_dict(state)
        print(f"Loaded initial weights from {args.init_from}", flush=True)

    num_params = sum(p.numel() for p in model.parameters())
    cfg_path = out_dir / "config.json"
    if not (args.resume and cfg_path.exists()):
        cfg_path.write_text(
            json.dumps({"model": asdict(cfg), "args": vars(args), "num_params": num_params}, indent=2)
            + "\n",
            encoding="utf-8",
        )

    val_np = make_fixed_val_batch(per_op=args.val_per_op, seed=args.seed + 999_999)

    train_model: torch.nn.Module = model
    if args.compile and device.type == "cuda":
        train_model = torch.compile(model, mode=args.compile_mode)

    metrics_path = out_dir / "metrics.jsonl"
    t_interval = time.perf_counter()
    t_heartbeat = time.perf_counter()
    running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    running_ok_t = torch.zeros((), device=device, dtype=torch.long)
    running_total = 0
    hb_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    hb_ok_t = torch.zeros((), device=device, dtype=torch.long)
    hb_total = 0

    grad_accum = max(1, int(args.grad_accum))
    eff_batch = args.batch_size * grad_accum
    print(
        f"Training Lain-V Core on {device} (amp={amp_dtype}, compile={args.compile}/{args.compile_mode}, "
        f"fused_opt={use_fused_opt}) | params={num_params:,} | "
        f"phase1={phase1_steps} + phase2={phase2_steps} = {total_steps} steps x "
        f"bs={args.batch_size}x{grad_accum}={eff_batch} "
        f"({total_steps * eff_batch:,} cycles) | val={val_np['inst'].shape[0]:,} ({len(op_kind_names())} ops)",
        flush=True,
    )

    for step in range(start_step + 1, total_steps + 1):
        train_model.train()
        in_phase2 = step > phase1_steps
        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )

        for micro in range(grad_accum):
            replay_n = (
                min(int(args.batch_size * args.replay_frac), hard_buf.size)
                if (in_phase2 and args.replay_frac > 0.0 and hard_buf.size > 0)
                else 0
            )
            fresh_n = args.batch_size - replay_n

            fresh_np = generate_rv32i_batch(
                fresh_n,
                seed=(args.seed * 1_000_003 + step) * grad_accum + micro,
                balanced_ops=False,
            )
            replay_chosen: np.ndarray | None = None
            if replay_n > 0:
                sampled = hard_buf.sample(replay_n, replay_rng)
                assert sampled is not None
                rep_np, replay_chosen = sampled
                raw_np = {k: np.concatenate([fresh_np[k], rep_np[k]], axis=0) for k in BATCH_KEYS}
            else:
                raw_np = fresh_np

            batch = numpy_batch_to_torch(raw_np, device)

            with amp_ctx:
                out = train_model(
                    batch["inst"],
                    batch["pc"],
                    batch["rs1_val"],
                    batch["rs2_val"],
                    targets=batch,
                )
                assert out.loss is not None
                loss = out.loss
                scaled_loss = loss / float(grad_accum)

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            with torch.no_grad():
                preds = model.decode_predictions(out, compute_bit_conf=False)
                ok = compute_cycle_exact_match(preds, batch)["all_ok"]
                bsz = int(ok.shape[0])
                loss_det = loss.detach().float() * bsz
                ok_sum = ok.sum()
                running_loss_t += loss_det
                running_ok_t += ok_sum
                running_total += bsz
                hb_loss_t += loss_det
                hb_ok_t += ok_sum
                hb_total += bsz

                # Evict mastered replay samples so Phase 2 never overfits stale Phase-1 failures
                if replay_chosen is not None:
                    rep_mastered = ok[fresh_n:].cpu().numpy()
                    if rep_mastered.any():
                        hard_buf.evict_mastered(replay_chosen, rep_mastered)

                # Collect fresh hard examples once past halfway through Phase 1 (or throughout Phase 2)
                if phase2_steps > 0 and step >= max(1, phase1_steps // 2):
                    fresh_fail = (~ok[:fresh_n]).cpu().numpy()
                    if fresh_fail.any():
                        hard_buf.add(fresh_np, fresh_fail)

        stepped = True
        if use_scaler:
            scale_before = scaler.get_scale()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            # Check overflow BEFORE applying upper cap so lowering max_grad_scale never skips scheduler/EMA
            stepped = scaler.get_scale() >= scale_before
            if scaler.get_scale() > args.max_grad_scale:
                scaler.update(args.max_grad_scale)
            if stepped:
                scheduler.step()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

        if stepped and args.ema_decay > 0.0:
            eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            _update_ema(ema_model, model, eff_decay)
        elif stepped:
            ema_model.load_state_dict(model.state_dict())

        is_boundary = step in (phase1_steps, total_steps)
        if args.log_every > 0 and step % args.log_every == 0 and step % args.eval_every != 0 and not is_boundary:
            hb_dt = round(time.perf_counter() - t_heartbeat, 2)
            t_heartbeat = time.perf_counter()
            hb_loss = float(hb_loss_t.item()) / max(hb_total, 1)
            hb_em = float(hb_ok_t.item()) / max(hb_total, 1)
            hb_loss_t.zero_()
            hb_ok_t.zero_()
            hb_total = 0
            phase_tag = "P2" if in_phase2 else "P1"
            cur_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"  [{phase_tag} {step:05d}/{total_steps:05d}] loss={hb_loss:.5f} "
                f"train_em={hb_em:.5f} lr={cur_lr:.2e} ({hb_dt}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or is_boundary:
            elapsed = round(time.perf_counter() - t_interval, 2)
            t_interval = time.perf_counter()
            t_heartbeat = t_interval
            hb_loss_t.zero_()
            hb_ok_t.zero_()
            hb_total = 0

            eval_model = ema_model if args.ema_decay > 0.0 else model
            # Evaluate in FP32 to match exact deployment precision
            val_res = evaluate_fixed_val(
                eval_model, val_np, device, batch_size=max(args.batch_size, 1024), amp_dtype=None
            )
            val_em = float(val_res["cycle_exact_match"])
            total_errors = int(val_res["total_errors"])
            min_margin = float(val_res["min_signed_margin"])
            raw_margin = float(val_res["raw_min_signed_margin"])
            val_loss = float(val_res["loss"])
            raw_val_loss = float(val_res["raw_loss"])

            train_loss = float(running_loss_t.item()) / max(running_total, 1)
            train_em = float(running_ok_t.item()) / max(running_total, 1)
            running_loss_t.zero_()
            running_ok_t.zero_()
            running_total = 0

            row: dict[str, object] = {
                "step": step,
                "phase": 2 if in_phase2 else 1,
                "examples_seen": step * eff_batch,
                "replay_buf_size": hard_buf.size,
                "elapsed_sec": elapsed,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(train_loss, 6),
                "train_em": round(train_em, 6),
                "val": val_res,
            }

            elf_summary = ""
            elfs_all_ok = False
            if elf_paths and (val_em >= 0.995 or is_boundary):
                elf_reports, elfs_all_ok, elf_summary = _evaluate_elfs(eval_model, elf_paths, device)
                row["elf_eval"] = elf_reports

            # Strict tie-breaking rank: all ELFs pass -> fewer val errors -> larger raw margin -> lower raw loss
            rank_key = (0 if elfs_all_ok else 1, total_errors, -raw_margin, raw_val_loss)
            if rank_key < best_rank_key:
                best_rank_key = rank_key
                best_em = val_em
                _atomic_torch_save(
                    {
                        "step": step,
                        "phase": 2 if in_phase2 else 1,
                        "model_config": asdict(cfg),
                        "model_state_dict": eval_model.state_dict(),
                        "ema_state_dict": ema_model.state_dict(),
                        "raw_model_state_dict": model.state_dict(),
                        "val_cycle_exact_match": best_em,
                        "val_total_errors": total_errors,
                        "val_min_signed_margin": raw_margin,
                        "elfs_all_ok": elfs_all_ok,
                    },
                    out_dir / "best.pt",
                )

            # Save full resumable checkpoint atomically on every eval interval
            _atomic_torch_save(
                {
                    "step": step,
                    "phase": 2 if in_phase2 else 1,
                    "model_config": asdict(cfg),
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                    "hard_buf_state": hard_buf.state_dict(),
                    "replay_rng_state": replay_rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(device=device)
                    if device.type == "cuda"
                    else None,
                    "best_rank_key": list(best_rank_key),
                    "best_val_cycle_exact_match": best_em,
                },
                out_dir / "last.pt",
            )

            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            w0 = val_res["worst_5_ops"][0]  # type: ignore[index]
            phase_tag = "P2" if in_phase2 else "P1"
            print(
                f"[{phase_tag} {step:05d}/{total_steps:05d}] loss={train_loss:.5f} train_em={train_em:.5f} "
                f"| val_loss={val_loss:.5f} val_em={val_em:.6f} (errs={total_errors}/{val_res['total_examples']}, "
                f"margin={min_margin:+.2f}, worst={w0['op']}:{w0['em']:.4f}, buf={hard_buf.size})"
                f"{elf_summary} ({elapsed}s)",
                flush=True,
            )

    # Final independent fresh-seed high-confidence gate on best.pt
    final_gate: dict[str, object] | None = None
    if args.final_val_per_op > 0 and (out_dir / "best.pt").exists():
        best_ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
        gate_model = LainVCore(cfg).to(device)
        gate_model.load_state_dict(best_ckpt["model_state_dict"])
        gate_model.eval()

        fresh_val = make_fixed_val_batch(
            per_op=args.final_val_per_op, seed=args.seed + 7_777_777
        )
        gate_val = evaluate_fixed_val(
            gate_model, fresh_val, device, batch_size=max(args.batch_size, 2048), amp_dtype=None
        )
        gate_elfs: dict[str, object] = {}
        gate_elfs_ok = True
        gate_elf_str = ""
        if elf_paths:
            gate_elfs, gate_elfs_ok, gate_elf_str = _evaluate_elfs(gate_model, elf_paths, device)
        final_gate = {
            "best_step": best_ckpt["step"],
            "val": gate_val,
            "elf_eval": gate_elfs,
            "elfs_all_ok": gate_elfs_ok,
        }
        (out_dir / "final_gate.json").write_text(
            json.dumps(final_gate, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[FINAL GATE best@{best_ckpt['step']}] fresh_val_em={gate_val['cycle_exact_match']:.6f} "
            f"(errs={gate_val['total_errors']}/{gate_val['total_examples']}, "
            f"margin={gate_val['min_signed_margin']:+.2f}){gate_elf_str}",
            flush=True,
        )

    return {
        "device": str(device),
        "num_params": num_params,
        "best_val_em": best_em,
        "final_gate": final_gate,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Lain-V 32-bit Bit-Sliced RV32I Core")
    parser.add_argument("--output-dir", default="runs/rv32i_w1_d256_h8_t9")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=688)
    parser.add_argument("--encoder-layers", type=int, default=0)
    parser.add_argument("--num-loops", type=int, default=9)
    parser.add_argument("--rope-base", type=float, default=128.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--no-swiglu", action="store_true")
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--no-loop-emb", action="store_true")
    parser.add_argument("--no-input-reinjection", action="store_true")
    parser.add_argument("--no-decouple-ctrl-rope", action="store_true")
    parser.add_argument("--steps", type=int, default=25000, help="Phase 1 broad-coverage steps")
    parser.add_argument(
        "--phase2-steps",
        type=int,
        default=10000,
        help="Phase 2 low-LR + online hard-example replay steps",
    )
    parser.add_argument("--warmup-steps", type=int, default=600)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--val-per-op", type=int, default=1000)
    parser.add_argument("--final-val-per-op", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--phase2-lr", type=float, default=2.5e-4)
    parser.add_argument("--min-lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--replay-capacity", type=int, default=16384)
    parser.add_argument("--replay-frac", type=float, default=0.25)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-grad-scale", type=float, default=65536.0)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--eval-elfs",
        nargs="*",
        default=[
            "examples/build/hello.elf",
            "examples/build/quicksort.elf",
            "examples/build/sieve.elf",
            "examples/build/fib.elf",
            "examples/build/isa_torture.elf",
        ],
    )
    args = parser.parse_args(argv)
    summary = train(args)
    print(
        f"Done on {summary['device']} | params={summary['num_params']:,} "
        f"| best_val_em={summary['best_val_em']:.6f}"
    )


if __name__ == "__main__":
    main()
