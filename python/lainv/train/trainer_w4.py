"""Two-phase on-the-fly superscalar trainer for Lain-V Stage 2 (W = 4) Core.

Features:
- 24-layer 2-sublayer recurrent core (d=256, h=8, d_ff=688, L_body=2, T=12) with joint (pos, bit) raw encoding
- Training-only Register Scoreboard auxiliary supervision on C_{w,1} (discarded at inference)
- Dynamic error-rate scenario weighting with forgetting-prevention floor + early hard-example replay
- Continuous Phase 1 -> Phase 2 cosine LR handoff (zero LR discontinuity)
- Split weight decay, EMA + raw model telemetry, capped FP16 GradScaler, torch.compile(default), fused AdamW
- Rust-hosted Shadow ELF evaluation (5 classic + 6 Luogu OI ELFs) with B=1 CUDA/HIP Graph acceleration
- Atomic checkpoint saving + config-guarded `--resume` + high-power fresh-seed final gate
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

from lainv.model.core_w4 import LainVW4Config, LainVW4Core
from lainv.run_elf_w4 import run_elf_on_w4_core
from lainv.soc_w4 import (
    compute_w4_exact_match,
    generate_w4_batch,
    make_fixed_w4_val_batch,
    numpy_w4_batch_to_torch,
    w4_scenario_names,
)

W4_BATCH_KEYS = (
    "pc_base",
    "insts",
    "rs1_vals",
    "rs2_vals",
    "alu_out",
    "mem_wdata",
    "commit",
    "rd_we",
    "mem_op",
    "next_pc",
    "halt",
    "alu_out_valid",
    "mem_wdata_valid",
    "op_kinds",
    "fwd_rs1",
    "fwd_rs2",
    "scenario_id",
)

CLASSIC_ELFS = [
    "examples/build/hello.elf",
    "examples/build/quicksort.elf",
    "examples/build/sieve.elf",
    "examples/build/fib.elf",
    "examples/build/isa_torture.elf",
]

OI_ELFS = [
    "examples/oi/build/rv32i/p8819_galaxy.elf",
    "examples/oi/build/rv32i/p4779_dijkstra.elf",
    "examples/oi/build/rv32i/p7075_julian.elf",
    "examples/oi/build/rv32i/p1601_p3374_combo.elf",
    "examples/oi/build/rv32i/p18118_bomb.elf",
    "examples/oi/build/rv32i/p1219_nqueens.elf",
]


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


def build_w4_param_groups(model: LainVW4Core, weight_decay: float) -> list[dict[str, object]]:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    no_decay_keywords = ("bias", "norm", "emb", "init", "scale", "gate")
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


def compute_dynamic_scenario_weights(
    per_scenario_em: dict[str, float],
    names: list[str],
    *,
    floor: float = 0.04,
    alpha: float = 0.85,
    eps: float = 0.01,
) -> list[float]:
    """Reweight scenarios by smoothed error rate while preserving a forgetting-prevention floor."""
    k = len(names)
    eff_floor = min(floor, 0.9 / max(k, 1))
    raw = [((1.0 - float(per_scenario_em.get(name, 0.0))) + eps) ** alpha for name in names]
    total = sum(raw)
    if total <= 0.0:
        return [1.0 / max(k, 1)] * k
    rem = 1.0 - k * eff_floor
    return [round(eff_floor + rem * (r / total), 5) for r in raw]


class W4HardExampleBuffer:
    """Ring buffer storing mispredicted W=4 windows with FIFO cursor preservation & mastered eviction."""

    def __init__(self, capacity: int = 8_192) -> None:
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
                k: np.empty((self.capacity,) + batch_np[k].shape[1:], dtype=batch_np[k].dtype)
                for k in W4_BATCH_KEYS
            }
        end = self.cursor + n_add
        if end <= self.capacity:
            for k in W4_BATCH_KEYS:
                self.storage[k][self.cursor : end] = batch_np[k][idx]
        else:
            first = self.capacity - self.cursor
            second = n_add - first
            for k in W4_BATCH_KEYS:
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
        return {k: self.storage[k][chosen] for k in W4_BATCH_KEYS}, chosen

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
                for k in W4_BATCH_KEYS:
                    self.storage[k][p] = self.storage[k][last]
            self.size -= 1
            dropped += 1
        if self.size < self.capacity:
            self.cursor = self.size
        else:
            self.cursor = self.cursor % max(self.capacity, 1)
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
        self.size = min(int(state.get("size", 0)), self.capacity)
        saved_cursor = int(state.get("cursor", self.size)) % max(self.capacity, 1)
        raw_storage = state.get("storage")
        if raw_storage is not None and self.size > 0:
            assert isinstance(raw_storage, dict)
            self.storage = {
                k: np.empty((self.capacity,) + raw_storage[k].shape[1:], dtype=raw_storage[k].dtype)
                for k in W4_BATCH_KEYS
            }
            for k in W4_BATCH_KEYS:
                self.storage[k][: self.size] = raw_storage[k][: self.size]
            self.cursor = saved_cursor if self.size == self.capacity else (self.size % max(self.capacity, 1))
        else:
            self.size = 0
            self.cursor = 0


@torch.no_grad()
def _update_ema(ema_model: LainVW4Core, model: LainVW4Core, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters(), strict=True):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_w4_val(
    model: LainVW4Core,
    val_np: dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 512,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, object]:
    model.eval()
    n = int(val_np["pc_base"].shape[0])
    total_loss = 0.0
    total_main_loss = 0.0
    total_sb_loss = 0.0
    sb_correct = 0
    sb_total = 0
    min_margin = float("inf")
    all_ok_list = []
    pc_ok_list = []
    alu_ok_list = []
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
        batch = numpy_w4_batch_to_torch(sl, device)
        with amp_ctx:
            out = model(
                batch["pc_base"],
                batch["insts"],
                batch["rs1_vals"],
                batch["rs2_vals"],
                targets=batch,
            )
        assert out.loss is not None
        cnt = end - start
        total_loss += float(out.loss.item()) * cnt
        if out.main_loss is not None:
            total_main_loss += float(out.main_loss.item()) * cnt
        if out.scoreboard_loss is not None:
            total_sb_loss += float(out.scoreboard_loss.item()) * cnt
        if "fwd_rs1" in batch and "fwd_rs2" in batch:
            cmask = batch["commit"]
            p1 = out.fwd_rs1_logits.argmax(dim=-1) == batch["fwd_rs1"]
            p2 = out.fwd_rs2_logits.argmax(dim=-1) == batch["fwd_rs2"]
            sb_correct += int((p1 & p2 & cmask).sum().item())
            sb_total += int(cmask.sum().item())

        m = model.compute_min_signed_margin(out, batch)
        if m < min_margin:
            min_margin = m
        preds = model.decode_predictions(out)
        em = compute_w4_exact_match(preds, batch)
        all_ok_list.append(em["all_ok"].cpu().numpy())
        pc_ok_list.append(em["pc_ok"].cpu().numpy())
        alu_ok_list.append(em["alu_ok"].cpu().numpy())
        mw_ok_list.append(em["mw_ok"].cpu().numpy())
        ctrl_ok_list.append(em["ctrl_ok"].cpu().numpy())

    all_ok = np.concatenate(all_ok_list)
    scen_ids = val_np["scenario_id"]
    names = w4_scenario_names()
    per_scenario: dict[str, float] = {}
    worst: list[tuple[str, float, int]] = []
    for k, name in enumerate(names):
        mask = scen_ids == k
        if mask.any():
            acc = float(all_ok[mask].mean())
            errs = int((~all_ok[mask]).sum())
            per_scenario[name] = round(acc, 6)
            worst.append((name, acc, errs))
    worst.sort(key=lambda x: (x[1], -x[2]))

    total_errors = int((~all_ok).sum())
    exact_match = float(all_ok.mean())
    loss_exact = total_loss / max(n, 1)
    margin_exact = min_margin if math.isfinite(min_margin) else 0.0
    return {
        "loss": round(loss_exact, 6),
        "loss_exact": loss_exact,
        "main_loss": round(total_main_loss / max(n, 1), 6),
        "scoreboard_loss": round(total_sb_loss / max(n, 1), 6),
        "scoreboard_acc": round(sb_correct / max(sb_total, 1), 6),
        "window_exact_match": exact_match,
        "total_errors": total_errors,
        "total_examples": n,
        "min_signed_margin": round(margin_exact, 5),
        "min_signed_margin_exact": margin_exact,
        "next_pc_em": round(float(np.concatenate(pc_ok_list).mean()), 6),
        "alu_out_em": round(float(np.concatenate(alu_ok_list).mean()), 6),
        "mem_wdata_em": round(float(np.concatenate(mw_ok_list).mean()), 6),
        "ctrl_em": round(float(np.concatenate(ctrl_ok_list).mean()), 6),
        "worst_scenario": {"scenario": worst[0][0], "em": round(worst[0][1], 6), "errors": worst[0][2]},
        "per_scenario_em": per_scenario,
    }


def _evaluate_w4_elfs(
    model: LainVW4Core,
    elf_paths: list[Path],
    device: torch.device,
    *,
    max_windows: int = 100_000,
) -> tuple[dict[str, object], bool, str]:
    reports: dict[str, object] = {}
    parts: list[str] = []
    all_ok = True
    for ep in elf_paths:
        rep = run_elf_on_w4_core(
            model, ep, device, max_windows=max_windows, shadow_check=True, stop_on_mismatch=True
        )
        ok = rep.halted and rep.shadow_mismatches == 0 and rep.runtime_error is None
        all_ok = all_ok and ok
        reports[ep.stem] = {
            "ok": ok,
            "halted": rep.halted,
            "windows": rep.windows,
            "retired_insts": rep.retired_insts,
            "ipc": rep.ipc,
            "a0": rep.a0,
            "mismatches": rep.shadow_mismatches,
            "runtime_error": rep.runtime_error,
            "elapsed_sec": rep.elapsed_sec,
            "uart": rep.uart_output.strip(),
        }
        status = f"OK({rep.ipc:.2f}ipc)" if ok else f"ERR@{rep.windows}w"
        parts.append(f"{ep.stem}:{status}")
    return reports, all_ok, " | elfs=[" + ", ".join(parts) + "]"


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
    """Continuous two-phase cosine schedule: Phase 1 decays lr -> phase2_lr (zero jump!), Phase 2 decays phase2_lr -> min_lr."""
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


def train_w4(args: argparse.Namespace) -> dict[str, object]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    replay_rng = np.random.default_rng(args.seed + 77_777)

    elf_paths: list[Path] = []
    for p in args.eval_elfs:
        ep = Path(p)
        if not ep.exists():
            raise FileNotFoundError(f"--eval-elfs path does not exist: {ep}")
        elf_paths.append(ep)

    final_elf_paths: list[Path] = list(elf_paths)
    for p in getattr(args, "final_elfs", []):
        ep = Path(p)
        if not ep.exists():
            raise FileNotFoundError(f"--final-elfs path does not exist: {ep}")
        if ep not in final_elf_paths:
            final_elf_paths.append(ep)

    device = _resolve_device(args.device)
    amp_dtype = _resolve_amp_dtype(args.precision, device)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=32768.0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = LainVW4Config(
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        body_layers=args.body_layers,
        num_loops=args.num_loops,
        bit_rope_base=args.bit_rope_base,
        lane_rope_base=args.lane_rope_base,
        dropout=args.dropout,
        qk_norm=not args.no_qk_norm,
        deep_supervision_weight=args.deep_supervision_weight,
        scoreboard_loss_weight=getattr(args, "scoreboard_loss_weight", 0.5),
    )
    model = LainVW4Core(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    phase1_steps = args.steps
    phase2_steps = args.phase2_steps
    total_steps = phase1_steps + phase2_steps
    warmup_steps = min(args.warmup_steps, max(1, phase1_steps // 5))

    param_groups = build_w4_param_groups(model, args.weight_decay)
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
    hard_buf = W4HardExampleBuffer(capacity=args.replay_capacity)
    scenario_weights: list[float] | None = None
    scenario_names = w4_scenario_names()

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        saved_cfg = ckpt.get("model_config")
        if saved_cfg is not None and saved_cfg != asdict(cfg) and not getattr(args, "allow_config_override", False):
            raise ValueError(
                f"Model config mismatch on --resume: checkpoint={saved_cfg} vs current={asdict(cfg)} "
                "(pass --allow-config-override to force)"
            )
        model.load_state_dict(ckpt["model_state_dict"])
        ema_model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("hard_buf_state") is not None:
            hard_buf.load_state_dict(ckpt["hard_buf_state"])
        if ckpt.get("scenario_weights") is not None:
            sw = list(ckpt["scenario_weights"])
            if len(sw) == len(scenario_names):
                scenario_weights = sw
        if ckpt.get("replay_rng_state") is not None:
            replay_rng.bit_generator.state = ckpt["replay_rng_state"]
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu(), device=device)
        start_step = int(ckpt.get("step", 0))
        if "best_rank_key" in ckpt:
            best_rank_key = tuple(ckpt["best_rank_key"])  # type: ignore[assignment]
        best_em = float(ckpt.get("best_val_window_exact_match", -1.0))
        print(f"Resumed W=4 training from {args.resume} at step {start_step}", flush=True)
    elif args.init_from:
        try:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(state)
        ema_model.load_state_dict(state)
        print(f"Loaded initial W=4 weights from {args.init_from}", flush=True)

    num_params = sum(p.numel() for p in model.parameters())
    cfg_path = out_dir / "config.json"
    if not (args.resume and cfg_path.exists()):
        cfg_path.write_text(
            json.dumps({"model": asdict(cfg), "args": vars(args), "num_params": num_params}, indent=2)
            + "\n",
            encoding="utf-8",
        )

    val_np = make_fixed_w4_val_batch(per_scenario=args.val_per_scenario, seed=args.seed + 999_999)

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
    p1_replay_frac = float(getattr(args, "phase1_replay_frac", 0.12))
    near_miss_margin = float(getattr(args, "near_miss_margin", 0.0))
    dyn_weights_enabled = not getattr(args, "no_dynamic_weights", False)
    eval_max_windows = int(getattr(args, "eval_max_windows", 100_000))
    collect_start = 1 if args.init_from else min(1000, max(1, phase1_steps // 10))
    p1_replay_min_buf = (
        min(256, max(args.batch_size, args.replay_capacity // 16))
        if args.init_from
        else min(1024, max(args.batch_size, args.replay_capacity // 8))
    )
    eval_counter = 0

    print(
        f"Training Lain-V W=4 Superscalar Core on {device} "
        f"(amp={amp_dtype}, compile={args.compile}/{args.compile_mode}, fused_opt={use_fused_opt}) | "
        f"params={num_params:,} (d={cfg.d_model}, h={cfg.n_heads}, L_body={cfg.body_layers}xT={cfg.num_loops}={cfg.body_layers * cfg.num_loops}L, "
        f"sb_w={cfg.scoreboard_loss_weight}, ds_w={cfg.deep_supervision_weight}, dyn_w={dyn_weights_enabled}) | "
        f"phase1={phase1_steps} + phase2={phase2_steps} = {total_steps} steps x bs={args.batch_size}x{grad_accum}={eff_batch} "
        f"({total_steps * eff_batch:,} windows) | val={val_np['pc_base'].shape[0]:,} ({len(scenario_names)} scenarios)",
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

        cur_replay_frac = (
            args.replay_frac
            if in_phase2
            else (p1_replay_frac if hard_buf.size >= p1_replay_min_buf else 0.0)
        )

        for micro in range(grad_accum):
            replay_n = (
                min(int(args.batch_size * cur_replay_frac), hard_buf.size)
                if (cur_replay_frac > 0.0 and hard_buf.size > 0)
                else 0
            )
            fresh_n = args.batch_size - replay_n
            fresh_np = generate_w4_batch(
                fresh_n,
                seed=(args.seed * 1_000_003 + step) * grad_accum + micro,
                balanced_scenarios=False,
                scenario_weights=scenario_weights if dyn_weights_enabled else None,
            )
            replay_chosen: np.ndarray | None = None
            if replay_n > 0:
                sampled = hard_buf.sample(replay_n, replay_rng)
                assert sampled is not None
                rep_np, replay_chosen = sampled
                raw_np = {k: np.concatenate([fresh_np[k], rep_np[k]], axis=0) for k in W4_BATCH_KEYS}
            else:
                raw_np = fresh_np

            batch = numpy_w4_batch_to_torch(raw_np, device)

            with amp_ctx:
                out = train_model(
                    batch["pc_base"],
                    batch["insts"],
                    batch["rs1_vals"],
                    batch["rs2_vals"],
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
                ok = compute_w4_exact_match(preds, batch)["all_ok"]
                bsz = int(ok.shape[0])
                loss_det = loss.detach().float() * bsz
                ok_sum = ok.sum()
                running_loss_t += loss_det
                running_ok_t += ok_sum
                running_total += bsz
                hb_loss_t += loss_det
                hb_ok_t += ok_sum
                hb_total += bsz

                if replay_chosen is not None or step >= collect_start:
                    ok_cpu = ok.cpu().numpy()
                    margins_cpu = (
                        model.compute_per_sample_min_margin(out, batch).cpu().numpy()
                        if near_miss_margin > 0.0
                        else None
                    )
                    if replay_chosen is not None:
                        if margins_cpu is not None:
                            rep_mastered = ok_cpu[fresh_n:] & (margins_cpu[fresh_n:] >= near_miss_margin)
                        else:
                            rep_mastered = ok_cpu[fresh_n:]
                        if rep_mastered.any():
                            hard_buf.evict_mastered(replay_chosen, rep_mastered)
                    if step >= collect_start:
                        fresh_fail = ~ok_cpu[:fresh_n]
                        if margins_cpu is not None and hard_buf.size < (hard_buf.capacity // 2):
                            fresh_ingest = fresh_fail | (margins_cpu[:fresh_n] < near_miss_margin)
                        else:
                            fresh_ingest = fresh_fail
                        if fresh_ingest.any():
                            hard_buf.add(fresh_np, fresh_ingest)

        stepped = True
        if use_scaler:
            scale_before = scaler.get_scale()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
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
                f"train_em={hb_em:.5f} lr={cur_lr:.2e} buf={hard_buf.size} ({hb_dt}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or is_boundary:
            eval_counter += 1
            elapsed = round(time.perf_counter() - t_interval, 2)
            t_interval = time.perf_counter()
            t_heartbeat = t_interval
            hb_loss_t.zero_()
            hb_ok_t.zero_()
            hb_total = 0

            eval_model = ema_model if args.ema_decay > 0.0 else model
            val_res = evaluate_w4_val(
                eval_model, val_np, device, batch_size=max(args.batch_size, 256), amp_dtype=None
            )
            val_em = float(val_res["window_exact_match"])
            total_errors = int(val_res["total_errors"])
            min_margin = float(val_res["min_signed_margin"])
            margin_exact = float(val_res["min_signed_margin_exact"])
            val_loss = float(val_res["loss"])
            val_loss_exact = float(val_res["loss_exact"])

            # Periodically compare raw weights vs EMA so grokking lag is immediately visible
            raw_model_em: float | None = None
            if args.ema_decay > 0.0 and (eval_counter % 2 == 0 or is_boundary):
                raw_val = evaluate_w4_val(
                    model, val_np, device, batch_size=max(args.batch_size, 256), amp_dtype=None
                )
                raw_model_em = float(raw_val["window_exact_match"])

            if dyn_weights_enabled:
                scenario_weights = compute_dynamic_scenario_weights(
                    val_res["per_scenario_em"],  # type: ignore[arg-type]
                    scenario_names,
                    floor=0.04,
                    alpha=0.85,
                )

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
                "raw_model_val_em": round(raw_model_em, 6) if raw_model_em is not None else None,
                "scenario_weights": scenario_weights,
            }

            elf_summary = ""
            elfs_all_ok = False
            elfs_passed = 0
            if elf_paths and (val_em >= 0.99 or is_boundary):
                elf_reports, elfs_all_ok, elf_summary = _evaluate_w4_elfs(
                    eval_model, elf_paths, device, max_windows=eval_max_windows
                )
                row["elf_eval"] = elf_reports
                elfs_passed = sum(1 for r in elf_reports.values() if bool(r["ok"]))  # type: ignore[index]

            rank_key = (-elfs_passed, total_errors, -margin_exact, val_loss_exact)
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
                        "val_window_exact_match": best_em,
                        "val_total_errors": total_errors,
                        "val_min_signed_margin": margin_exact,
                        "elfs_all_ok": elfs_all_ok,
                    },
                    out_dir / "best.pt",
                )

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
                    "scenario_weights": scenario_weights,
                    "replay_rng_state": replay_rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(device=device)
                    if device.type == "cuda"
                    else None,
                    "best_rank_key": list(best_rank_key),
                    "best_val_window_exact_match": best_em,
                },
                out_dir / "last.pt",
            )

            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

            ws = val_res["worst_scenario"]  # type: ignore[index]
            sb_acc = float(val_res["scoreboard_acc"])
            raw_tag = f" raw_em={raw_model_em:.4f}" if raw_model_em is not None else ""
            phase_tag = "P2" if in_phase2 else "P1"
            print(
                f"[{phase_tag} {step:05d}/{total_steps:05d}] loss={train_loss:.5f} train_em={train_em:.5f} "
                f"| val_loss={val_loss:.5f} val_em={val_em:.6f}{raw_tag} sb={sb_acc:.4f} "
                f"(errs={total_errors}/{val_res['total_examples']}, "
                f"margin={min_margin:+.2f}, worst={ws['scenario']}:{ws['em']:.4f}, buf={hard_buf.size})"
                f"{elf_summary} ({elapsed}s)",
                flush=True,
            )

    final_gate: dict[str, object] | None = None
    if args.final_val_per_scenario > 0 and (out_dir / "best.pt").exists():
        best_ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
        fresh_val = make_fixed_w4_val_batch(
            per_scenario=args.final_val_per_scenario, seed=args.seed + 7_777_777
        )
        gate_model = LainVW4Core(cfg).to(device)
        gate_model.load_state_dict(best_ckpt["model_state_dict"])
        gate_model.eval()
        gate_val = evaluate_w4_val(
            gate_model, fresh_val, device, batch_size=max(args.batch_size, 512), amp_dtype=None
        )
        raw_gate_val: dict[str, object] | None = None
        if "raw_model_state_dict" in best_ckpt:
            raw_gate_model = LainVW4Core(cfg).to(device)
            raw_gate_model.load_state_dict(best_ckpt["raw_model_state_dict"])
            raw_gate_model.eval()
            raw_gate_val = evaluate_w4_val(
                raw_gate_model, fresh_val, device, batch_size=max(args.batch_size, 512), amp_dtype=None
            )
            # Use raw weights for ELF gate if strictly better on fresh val
            if (
                int(raw_gate_val["total_errors"]),
                -float(raw_gate_val["min_signed_margin_exact"]),
            ) < (
                int(gate_val["total_errors"]),
                -float(gate_val["min_signed_margin_exact"]),
            ):
                gate_model = raw_gate_model

        gate_elfs: dict[str, object] = {}
        gate_elfs_ok: bool | None = None
        gate_elf_str = ""
        if final_elf_paths:
            gate_elfs, gate_elfs_ok, gate_elf_str = _evaluate_w4_elfs(
                gate_model, final_elf_paths, device, max_windows=eval_max_windows
            )
        final_gate = {
            "best_step": best_ckpt["step"],
            "val": gate_val,
            "raw_model_val": raw_gate_val,
            "elf_eval": gate_elfs,
            "elfs_all_ok": gate_elfs_ok,
        }
        (out_dir / "final_gate.json").write_text(
            json.dumps(final_gate, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[FINAL GATE best@{best_ckpt['step']}] fresh_val_em={gate_val['window_exact_match']:.6f} "
            f"(errs={gate_val['total_errors']}/{gate_val['total_examples']}, "
            f"margin={gate_val['min_signed_margin']:+.2f}){gate_elf_str}",
            flush=True,
        )

    return {
        "device": str(device),
        "num_params": num_params,
        "best_val_em": best_em,
        "hard_buf_size": hard_buf.size,
        "final_gate": final_gate,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Lain-V Stage 2 (W=4) Superscalar Core")
    parser.add_argument("--output-dir", default="runs/rv32i_w4_d256_h8_l2_t12")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=688)
    parser.add_argument("--body-layers", type=int, default=2)
    parser.add_argument("--num-loops", type=int, default=12)
    parser.add_argument("--bit-rope-base", type=float, default=128.0)
    parser.add_argument("--lane-rope-base", type=float, default=6.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--deep-supervision-weight", type=float, default=0.0)
    parser.add_argument("--scoreboard-loss-weight", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=18000)
    parser.add_argument("--phase2-steps", type=int, default=6000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--val-per-scenario", type=int, default=1000)
    parser.add_argument("--final-val-per-scenario", type=int, default=12000)
    parser.add_argument("--eval-max-windows", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--grad-accum", type=int, default=6)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="default")
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--phase2-lr", type=float, default=2.0e-4)
    parser.add_argument("--min-lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--replay-capacity", type=int, default=8192)
    parser.add_argument("--phase1-replay-frac", type=float, default=0.12)
    parser.add_argument("--replay-frac", type=float, default=0.25)
    parser.add_argument(
        "--near-miss-margin",
        type=float,
        default=0.0,
        help="Also mine low-margin (< threshold) windows into replay buffer when <50%% full, and keep until margin >= threshold",
    )
    parser.add_argument("--no-dynamic-weights", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-grad-scale", type=float, default=65536.0)
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--allow-config-override", action="store_true")
    parser.add_argument("--eval-elfs", nargs="*", default=list(CLASSIC_ELFS))
    parser.add_argument("--final-elfs", nargs="*", default=list(OI_ELFS))
    args = parser.parse_args(argv)
    summary = train_w4(args)
    print(
        f"Done on {summary['device']} | params={summary['num_params']:,} "
        f"| best_val_em={summary['best_val_em']:.6f}"
    )


if __name__ == "__main__":
    main()
