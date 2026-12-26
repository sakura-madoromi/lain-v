"""Two-phase on-the-fly trainer for the Independent Radix-4 Neural MDU (`LainVMduCore`).

Features:
- Dense single-step supervision (`INIT / STEP / FINAL`) + training-only mid-step Radix-2 supervision at `T/2`
- Low-margin near-miss replay mining (`--near-miss-margin 3.0`) so boundary cases (`R == D-1`, `MULH` carry,
  `INT_MIN / -1`, div-by-zero, long carry chains) are pushed cleanly past positive margin
- Periodic full 18-cycle closed-loop rollout evaluation across all 8 RV32M instructions (zero teacher forcing!)
- High-power Final Gate: 100,000 closed-loop 18-cycle ops + 80,000 fresh single-step transitions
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

from lainv.mdu import (
    compute_mdu_exact_match,
    eval_rv32m,
    generate_mdu_batch,
    make_fixed_mdu_val_batch,
    mdu_op_names,
    numpy_mdu_batch_to_torch,
)
from lainv.model.mdu_core import LainVMduConfig, LainVMduCore

MDU_BATCH_KEYS = (
    "phase",
    "funct3",
    "acc_hi",
    "acc_lo",
    "operand_b",
    "flags",
    "next_acc_hi",
    "next_acc_lo",
    "next_operand_b",
    "next_flags",
    "mid_acc_hi",
    "mid_bit",
    "mid_valid",
    "acc_hi_valid",
    "operand_b_valid",
    "flags_valid",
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


def _atomic_torch_save(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _build_param_groups(model: LainVMduCore, weight_decay: float) -> list[dict[str, object]]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    no_decay_kw = ("bias", "norm", "emb", "scale")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name.lower() for k in no_decay_kw):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class MduHardExampleBuffer:
    def __init__(self, capacity: int = 16_384) -> None:
        self.capacity = capacity
        self.size = 0
        self.cursor = 0
        self.storage: dict[str, np.ndarray] | None = None

    def add(self, batch_np: dict[str, np.ndarray], mask: np.ndarray) -> int:
        idx = np.flatnonzero(mask)
        n_add = int(idx.shape[0])
        if n_add == 0 or self.capacity <= 0:
            return 0
        if n_add > self.capacity:
            idx = idx[-self.capacity :]
            n_add = self.capacity
        if self.storage is None:
            self.storage = {
                k: np.empty((self.capacity,) + batch_np[k].shape[1:], dtype=batch_np[k].dtype)
                for k in MDU_BATCH_KEYS
            }
        end = self.cursor + n_add
        if end <= self.capacity:
            for k in MDU_BATCH_KEYS:
                self.storage[k][self.cursor : end] = batch_np[k][idx]
        else:
            first = self.capacity - self.cursor
            second = n_add - first
            for k in MDU_BATCH_KEYS:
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
        return {k: self.storage[k][chosen] for k in MDU_BATCH_KEYS}, chosen

    def evict_mastered(self, chosen_indices: np.ndarray, mastered_mask: np.ndarray) -> int:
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
                for k in MDU_BATCH_KEYS:
                    self.storage[k][p] = self.storage[k][last]
            self.size -= 1
            dropped += 1
        if self.size < self.capacity:
            self.cursor = self.size
        else:
            self.cursor = self.cursor % max(self.capacity, 1)
        return dropped


@torch.no_grad()
def _update_ema(ema_model: LainVMduCore, model: LainVMduCore, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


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
    inv_lr = 1.0 / max(lr, 1e-12)
    p1_end_ratio = (phase2_lr if phase2_steps > 0 else min_lr) * inv_lr
    min_ratio = min_lr * inv_lr
    if step < phase1_steps:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(max((step - warmup_steps) / max(1, phase1_steps - warmup_steps), 0.0), 1.0)
        return p1_end_ratio + (1.0 - p1_end_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    p2_step = step - phase1_steps
    p2_progress = min(max(p2_step / max(1, phase2_steps), 0.0), 1.0)
    p2_start = phase2_lr * inv_lr
    return min_ratio + (p2_start - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p2_progress))


@torch.no_grad()
def evaluate_mdu_val(
    model: LainVMduCore,
    val_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 1024,
) -> dict[str, object]:
    model.eval()
    n = int(val_np["phase"].shape[0])
    total_loss = 0.0
    min_margin = float("inf")
    all_ok_list = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sl = {k: v[start:end] for k, v in val_np.items()}
        batch = numpy_mdu_batch_to_torch(sl, device)
        out = model(
            batch["phase"],
            batch["funct3"],
            batch["acc_hi"],
            batch["acc_lo"],
            batch["operand_b"],
            batch["flags"],
            targets=batch,
        )
        assert out.loss is not None
        cnt = end - start
        total_loss += float(out.loss.item()) * cnt
        m = model.compute_min_signed_margin(out, batch)
        if m < min_margin:
            min_margin = m
        preds = model.decode_predictions(out)
        em = compute_mdu_exact_match(preds, batch)
        all_ok_list.append(em["all_ok"].cpu().numpy())

    all_ok = np.concatenate(all_ok_list)
    names = mdu_op_names()
    per_op: dict[str, float] = {}
    for k, name in enumerate(names):
        mask = val_np["funct3"] == k
        if mask.any():
            per_op[name] = round(float(all_ok[mask].mean()), 6)
    per_phase: dict[str, float] = {}
    for p, pname in ((0, "init"), (1, "step"), (2, "final")):
        mask = val_np["phase"] == p
        if mask.any():
            per_phase[pname] = round(float(all_ok[mask].mean()), 6)

    errs = int((~all_ok).sum())
    loss_exact = total_loss / max(n, 1)
    margin_exact = min_margin if math.isfinite(min_margin) else 0.0
    return {
        "loss": round(loss_exact, 6),
        "loss_exact": loss_exact,
        "step_em": float(all_ok.mean()),
        "total_errors": errs,
        "total_examples": n,
        "min_signed_margin": round(margin_exact, 5),
        "min_signed_margin_exact": margin_exact,
        "per_op_em": per_op,
        "per_phase_em": per_phase,
    }


def make_closed_loop_eval_pairs(count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic adversarial + uniform 32-bit (funct3, rs1, rs2, expected) closed-loop test suite."""
    # Reuse Rust's adversarial INIT sampler so corners (0, INT_MIN/-1, R==D-1, MULH carry) are heavily represented!
    init_np = generate_mdu_batch(count * 5, seed=seed, balanced_ops=True)
    init_mask = init_np["phase"] == 0
    f3 = init_np["funct3"][init_mask][:count].copy()
    rs1 = init_np["acc_lo"][init_mask][:count].copy()
    rs2 = init_np["operand_b"][init_mask][:count].copy()
    # Inject mandatory explicit RISC-V spec corners at the start of the suite
    corners = [
        (4, 0x80000000, 0xFFFFFFFF),  # DIV INT_MIN / -1
        (6, 0x80000000, 0xFFFFFFFF),  # REM INT_MIN / -1
        (4, 12345, 0),                # DIV by 0
        (5, 12345, 0),                # DIVU by 0
        (6, 12345, 0),                # REM by 0
        (7, 12345, 0),                # REMU by 0
        (1, 0x80000000, 0x80000000),  # MULH INT_MIN * INT_MIN
        (1, 0x80000000, 2),           # MULH zero-low-word carry
        (2, 0x80000000, 0xFFFFFFFF),  # MULHSU INT_MIN * u32::MAX
        (3, 0xFFFFFFFF, 0xFFFFFFFF),  # MULHU max * max
        (0, 0xFFFFFFFF, 0xFFFFFFFF),  # MUL max * max
        (4, 0xFFFFFFF9, 3),           # DIV(-7, 3) = -2
        (6, 0xFFFFFFF9, 3),           # REM(-7, 3) = -1
        (6, 7, 0xFFFFFFFD),           # REM(7, -3) = +1
        (6, 0xFFFFFFF9, 0xFFFFFFFD),  # REM(-7, -3) = -1
        (5, 0xFFFFFFFF, 0x80000000),  # DIVU high-bit divisor
    ]
    for i, (op_i, a_i, b_i) in enumerate(corners):
        if i < len(f3):
            f3[i] = op_i
            rs1[i] = a_i
            rs2[i] = b_i
    exp = np.array([eval_rv32m(int(f3[i]), int(rs1[i]), int(rs2[i])) for i in range(len(f3))], dtype="<u4")
    return f3, rs1, rs2, exp


@torch.no_grad()
def evaluate_mdu_closed_loop(
    model: LainVMduCore,
    f3_np: np.ndarray,
    rs1_np: np.ndarray,
    rs2_np: np.ndarray,
    exp_np: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 1024,
) -> dict[str, object]:
    """Run full 18-cycle closed-loop rollout (zero intermediate teacher forcing!) and compare bit-for-bit."""
    model.eval()
    n = int(f3_np.shape[0])
    ok_list = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        f3_t = torch.from_numpy(f3_np[start:end].astype(np.int64)).to(device)
        r1_t = torch.from_numpy(rs1_np[start:end].astype(np.int64)).to(device)
        r2_t = torch.from_numpy(rs2_np[start:end].astype(np.int64)).to(device)
        exp_t = torch.from_numpy(exp_np[start:end].astype(np.int64)).to(device)
        pred_t, _ = model.run_closed_loop_batch(f3_t, r1_t, r2_t)
        ok_list.append((pred_t == exp_t).cpu().numpy())

    ok = np.concatenate(ok_list)
    names = mdu_op_names()
    per_op: dict[str, float] = {}
    for k, name in enumerate(names):
        mask = f3_np == k
        if mask.any():
            per_op[name] = round(float(ok[mask].mean()), 6)
    errs = int((~ok).sum())
    return {
        "closed_loop_em": float(ok.mean()),
        "total_errors": errs,
        "total_examples": n,
        "per_op_em": per_op,
    }


def train_mdu(args: argparse.Namespace) -> dict[str, object]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    replay_rng = np.random.default_rng(args.seed + 55_555)

    device = _resolve_device(args.device)
    amp_dtype = _resolve_amp_dtype(args.precision, device)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=32768.0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = LainVMduConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        body_layers=args.body_layers,
        num_loops=args.num_loops,
        rope_base=args.rope_base,
        dropout=args.dropout,
        qk_norm=not args.no_qk_norm,
        mid_loss_weight=args.mid_loss_weight,
    )
    model = LainVMduCore(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    phase1_steps = args.steps
    phase2_steps = args.phase2_steps
    total_steps = phase1_steps + phase2_steps
    warmup_steps = min(args.warmup_steps, max(1, phase1_steps // 10))

    param_groups = _build_param_groups(model, args.weight_decay)
    use_fused = device.type == "cuda" and torch.version.hip is None
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, fused=use_fused)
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

    if args.init_from:
        try:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(state)
        ema_model.load_state_dict(state)
        print(f"Loaded initial MDU weights from {args.init_from}", flush=True)

    num_params = sum(p.numel() for p in model.parameters())
    (out_dir / "config.json").write_text(
        json.dumps({"model": asdict(cfg), "args": vars(args), "num_params": num_params}, indent=2) + "\n",
        encoding="utf-8",
    )

    val_np = make_fixed_mdu_val_batch(per_op=args.val_per_op, seed=args.seed + 999_999)
    cl_f3, cl_r1, cl_r2, cl_exp = make_closed_loop_eval_pairs(
        args.closed_loop_eval_count, seed=args.seed + 888_888
    )

    train_model: torch.nn.Module = model
    if args.compile and device.type == "cuda":
        train_model = torch.compile(model, mode=args.compile_mode)

    hard_buf = MduHardExampleBuffer(capacity=args.replay_capacity)
    best_rank_key: tuple[int, int, float, float] = (10**9, 10**9, 1e9, 1e9)
    best_cl_em = -1.0
    metrics_path = out_dir / "metrics.jsonl"

    t_interval = time.perf_counter()
    t_hb = time.perf_counter()
    run_loss = torch.zeros((), device=device, dtype=torch.float32)
    run_ok = torch.zeros((), device=device, dtype=torch.long)
    run_tot = 0
    hb_loss = torch.zeros((), device=device, dtype=torch.float32)
    hb_ok = torch.zeros((), device=device, dtype=torch.long)
    hb_tot = 0

    grad_accum = max(1, int(args.grad_accum))
    eff_batch = args.batch_size * grad_accum
    collect_start = 1 if args.init_from else min(500, max(1, phase1_steps // 15))
    near_miss_margin = float(args.near_miss_margin)

    print(
        f"Training Lain-V Radix-4 Neural MDU on {device} "
        f"(amp={amp_dtype}, compile={args.compile}/{args.compile_mode}, fused_opt={use_fused}) | "
        f"params={num_params:,} (d={cfg.d_model}, h={cfg.n_heads}, L_body={cfg.body_layers}xT={cfg.num_loops}={cfg.body_layers*cfg.num_loops}L, mid_w={cfg.mid_loss_weight}) | "
        f"phase1={phase1_steps} + phase2={phase2_steps} = {total_steps} steps x bs={args.batch_size}x{grad_accum}={eff_batch} "
        f"| val_step={val_np['phase'].shape[0]:,} | closed_loop_eval={len(cl_f3):,}",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        train_model.train()
        in_p2 = step > phase1_steps
        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        )
        cur_replay = (
            args.replay_frac
            if in_p2
            else (args.phase1_replay_frac if hard_buf.size >= args.batch_size else 0.0)
        )

        for micro in range(grad_accum):
            rep_n = min(int(args.batch_size * cur_replay), hard_buf.size) if cur_replay > 0.0 else 0
            fresh_n = args.batch_size - rep_n
            fresh_np = generate_mdu_batch(
                fresh_n, seed=(args.seed * 1_000_003 + step) * grad_accum + micro, balanced_ops=False
            )
            rep_chosen: np.ndarray | None = None
            if rep_n > 0:
                sampled = hard_buf.sample(rep_n, replay_rng)
                assert sampled is not None
                rep_np, rep_chosen = sampled
                raw_np = {k: np.concatenate([fresh_np[k], rep_np[k]], axis=0) for k in MDU_BATCH_KEYS}
            else:
                raw_np = fresh_np

            batch = numpy_mdu_batch_to_torch(raw_np, device)
            with amp_ctx:
                out = train_model(
                    batch["phase"],
                    batch["funct3"],
                    batch["acc_hi"],
                    batch["acc_lo"],
                    batch["operand_b"],
                    batch["flags"],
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
                preds = model.decode_predictions(out)
                ok = compute_mdu_exact_match(preds, batch)["all_ok"]
                bsz = int(ok.shape[0])
                ldet = loss.detach().float() * bsz
                ok_s = ok.sum()
                run_loss += ldet
                run_ok += ok_s
                run_tot += bsz
                hb_loss += ldet
                hb_ok += ok_s
                hb_tot += bsz

                if rep_chosen is not None or step >= collect_start:
                    ok_cpu = ok.cpu().numpy()
                    m_cpu = (
                        model.compute_per_sample_min_margin(out, batch).cpu().numpy()
                        if near_miss_margin > 0.0
                        else None
                    )
                    if rep_chosen is not None:
                        mastered = (
                            ok_cpu[fresh_n:] & (m_cpu[fresh_n:] >= near_miss_margin)
                            if m_cpu is not None
                            else ok_cpu[fresh_n:]
                        )
                        if mastered.any():
                            hard_buf.evict_mastered(rep_chosen, mastered)
                    if step >= collect_start:
                        fail = ~ok_cpu[:fresh_n]
                        if m_cpu is not None and hard_buf.size < (hard_buf.capacity // 2):
                            ingest = fail | (m_cpu[:fresh_n] < near_miss_margin)
                        else:
                            ingest = fail
                        if ingest.any():
                            hard_buf.add(fresh_np, ingest)

        stepped = True
        if use_scaler:
            sb = scaler.get_scale()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= sb
            if scaler.get_scale() > args.max_grad_scale:
                scaler.update(args.max_grad_scale)
            if stepped:
                scheduler.step()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()

        if stepped and args.ema_decay > 0.0:
            eff_d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            _update_ema(ema_model, model, eff_d)
        elif stepped:
            ema_model.load_state_dict(model.state_dict())

        is_boundary = step in (phase1_steps, total_steps)
        if args.log_every > 0 and step % args.log_every == 0 and step % args.eval_every != 0 and not is_boundary:
            dt = round(time.perf_counter() - t_hb, 2)
            t_hb = time.perf_counter()
            hl = float(hb_loss.item()) / max(hb_tot, 1)
            he = float(hb_ok.item()) / max(hb_tot, 1)
            hb_loss.zero_()
            hb_ok.zero_()
            hb_tot = 0
            tag = "P2" if in_p2 else "P1"
            lr_now = float(optimizer.param_groups[0]["lr"])
            print(
                f"  [{tag} {step:05d}/{total_steps:05d}] loss={hl:.5f} train_em={he:.5f} "
                f"lr={lr_now:.2e} buf={hard_buf.size} ({dt}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or is_boundary:
            elapsed = round(time.perf_counter() - t_interval, 2)
            t_interval = time.perf_counter()
            t_hb = t_interval
            hb_loss.zero_()
            hb_ok.zero_()
            hb_tot = 0

            eval_m = ema_model if args.ema_decay > 0.0 else model
            val_res = evaluate_mdu_val(eval_m, val_np, device, batch_size=max(args.batch_size, 1024))
            cl_res = evaluate_mdu_closed_loop(
                eval_m, cl_f3, cl_r1, cl_r2, cl_exp, device, batch_size=max(args.batch_size, 1024)
            )
            tl = float(run_loss.item()) / max(run_tot, 1)
            te = float(run_ok.item()) / max(run_tot, 1)
            run_loss.zero_()
            run_ok.zero_()
            run_tot = 0

            cl_errs = int(cl_res["total_errors"])
            st_errs = int(val_res["total_errors"])
            margin_ex = float(val_res["min_signed_margin_exact"])
            vloss_ex = float(val_res["loss_exact"])
            rank_key = (cl_errs, st_errs, -margin_ex, vloss_ex)

            if rank_key < best_rank_key:
                best_rank_key = rank_key
                best_cl_em = float(cl_res["closed_loop_em"])
                _atomic_torch_save(
                    {
                        "step": step,
                        "phase": 2 if in_p2 else 1,
                        "model_config": asdict(cfg),
                        "model_state_dict": eval_m.state_dict(),
                        "ema_state_dict": ema_model.state_dict(),
                        "raw_model_state_dict": model.state_dict(),
                        "val_step_em": float(val_res["step_em"]),
                        "closed_loop_em": best_cl_em,
                        "val_min_signed_margin": margin_ex,
                    },
                    out_dir / "best.pt",
                )

            _atomic_torch_save(
                {
                    "step": step,
                    "phase": 2 if in_p2 else 1,
                    "model_config": asdict(cfg),
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                },
                out_dir / "last.pt",
            )

            row = {
                "step": step,
                "phase": 2 if in_p2 else 1,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(tl, 6),
                "train_em": round(te, 6),
                "buf": hard_buf.size,
                "val": val_res,
                "closed_loop": cl_res,
                "elapsed_sec": elapsed,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            tag = "P2" if in_p2 else "P1"
            print(
                f"[{tag} {step:05d}/{total_steps:05d}] loss={tl:.5f} train_em={te:.5f} "
                f"| step_em={val_res['step_em']:.6f} (errs={st_errs}/{val_res['total_examples']}, "
                f"margin={val_res['min_signed_margin']:+.2f}, phases={val_res['per_phase_em']}) "
                f"| 18cyc_CL={cl_res['closed_loop_em']:.6f} (errs={cl_errs}/{cl_res['total_examples']}) "
                f"buf={hard_buf.size} ({elapsed}s)",
                flush=True,
            )

            # Early-exit bonus check? No, let cosine annealing push positive margin all the way!

    # Final Gate: 100,000 fresh closed-loop 18-cycle ops + 80,000 fresh single-step transitions
    final_gate: dict[str, object] | None = None
    if args.final_closed_loop_count > 0 and (out_dir / "best.pt").exists():
        best_ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
        gate_m = LainVMduCore(cfg).to(device)
        gate_m.load_state_dict(best_ck["model_state_dict"])
        gate_m.eval()

        fresh_step_val = make_fixed_mdu_val_batch(
            per_op=args.final_val_per_op, seed=args.seed + 7_777_777
        )
        gate_step = evaluate_mdu_val(gate_m, fresh_step_val, device, batch_size=max(args.batch_size, 1024))

        ff3, fr1, fr2, fexp = make_closed_loop_eval_pairs(
            args.final_closed_loop_count, seed=args.seed + 6_666_666
        )
        gate_cl = evaluate_mdu_closed_loop(
            gate_m, ff3, fr1, fr2, fexp, device, batch_size=max(args.batch_size, 1024)
        )
        # Also save a slim ~1.7MB inference-only checkpoint
        _atomic_torch_save(
            {
                "step": best_ck["step"],
                "phase": best_ck["phase"],
                "model_config": best_ck["model_config"],
                "model_state_dict": best_ck["model_state_dict"],
                "ema_state_dict": None,
                "final_closed_loop_em": gate_cl["closed_loop_em"],
                "final_step_em": gate_step["step_em"],
                "final_min_signed_margin": gate_step["min_signed_margin"],
            },
            out_dir / "best_slim.pt",
        )
        final_gate = {
            "best_step": best_ck["step"],
            "step_val": gate_step,
            "closed_loop": gate_cl,
        }
        (out_dir / "final_gate.json").write_text(
            json.dumps(final_gate, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[MDU FINAL GATE best@{best_ck['step']}] step_em={gate_step['step_em']:.6f} "
            f"(errs={gate_step['total_errors']}/{gate_step['total_examples']}, margin={gate_step['min_signed_margin']:+.2f}) "
            f"| 18cyc_CL={gate_cl['closed_loop_em']:.6f} (errs={gate_cl['total_errors']}/{gate_cl['total_examples']})",
            flush=True,
        )

    return {
        "device": str(device),
        "num_params": num_params,
        "best_closed_loop_em": best_cl_em,
        "final_gate": final_gate,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Independent Radix-4 Neural MDU (RV32M)")
    parser.add_argument("--output-dir", default="runs/rv32m_mdu_rad4_d128_h4_l2_t8")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=352)
    parser.add_argument("--body-layers", type=int, default=2)
    parser.add_argument("--num-loops", type=int, default=8)
    parser.add_argument("--rope-base", type=float, default=128.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--mid-loss-weight", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--phase2-steps", type=int, default=4000)
    parser.add_argument("--warmup-steps", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--val-per-op", type=int, default=1000)
    parser.add_argument("--closed-loop-eval-count", type=int, default=8000)
    parser.add_argument("--final-val-per-op", type=int, default=10000)
    parser.add_argument("--final-closed-loop-count", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--phase2-lr", type=float, default=3.0e-4)
    parser.add_argument("--min-lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--replay-capacity", type=int, default=16384)
    parser.add_argument("--phase1-replay-frac", type=float, default=0.15)
    parser.add_argument("--replay-frac", type=float, default=0.30)
    parser.add_argument("--near-miss-margin", type=float, default=3.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-grad-scale", type=float, default=65536.0)
    parser.add_argument("--init-from", default=None)
    args = parser.parse_args(argv)
    summary = train_mdu(args)
    print(
        f"Done on {summary['device']} | params={summary['num_params']:,} "
        f"| best_closed_loop_em={summary['best_closed_loop_em']:.6f}"
    )


if __name__ == "__main__":
    main()
