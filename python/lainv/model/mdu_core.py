"""Independent Multi-Cycle Radix-4 Neural MDU (`LainVMduCore`) for RV32M (MUL/DIV/REM).

Architecture:
- 34-token bit-aligned layout:
  * 32 bit tokens `B_0..B_31`: joint 8-entry embedding of `(acc_hi[p], acc_lo[p], operand_b[p])` + 1D Bit-RoPE
  * 2 control tokens `C_0, C_1`: `phase` (`INIT/STEP/FINAL`) + `funct3` (`MUL..REMU`) + 2-bit `flags` (`neg_out, special_done`)
- Weight-shared recurrent Transformer body (`d=128, h=4, d_ff=352, L_body=2, T=8 -> 16 effective layers`, ~420k params).
- Training-only mid-step Radix-2 auxiliary supervision at loop `T // 2 - 1` (Layer 8) predicting `(mid_acc_hi, mid_bit)`,
  discarded completely at inference!
- Full 18-cycle (`INIT -> 16x STEP -> FINAL`) closed-loop execution capturable as a single CUDA/HIP Graph replay.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from lainv.mdu import MDU_PHASE_FINAL, MDU_PHASE_INIT, MDU_PHASE_STEP, MDU_RADIX4_STEPS
from lainv.model.core import SwiGLUFFN, bits_to_u32, u32_to_bits
from lainv.model.rope import RMSNorm, RoPEMultiheadAttention

NUM_BITS = 32
NUM_CTRL_TOKENS = 2
TOTAL_TOKENS = NUM_BITS + NUM_CTRL_TOKENS  # 34


@dataclass
class LainVMduConfig:
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 352
    body_layers: int = 2
    num_loops: int = 8
    rope_base: float = 128.0
    dropout: float = 0.0
    qk_norm: bool = True
    mid_loss_weight: float = 0.35


class MduBodyLayer(nn.Module):
    def __init__(self, cfg: LainVMduConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = RoPEMultiheadAttention(
            cfg.d_model,
            cfg.n_heads,
            dropout=cfg.dropout,
            rope_base=cfg.rope_base,
            use_rope=True,
            qk_norm=cfg.qk_norm,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(
        self, x: torch.Tensor, *, need_weights: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm1(x)
        sa, w = self.self_attn(
            h,
            h,
            h,
            q_prefix_len=NUM_BITS,
            k_prefix_len=NUM_BITS,
            need_weights=need_weights,
        )
        x = x + sa
        x = x + self.ffn(self.norm2(x))
        return x, w


@dataclass
class LainVMduOutput:
    next_acc_hi_logits: torch.Tensor       # [B, 32]
    next_acc_lo_logits: torch.Tensor       # [B, 32]
    next_operand_b_logits: torch.Tensor    # [B, 32]
    next_flags_logits: torch.Tensor        # [B, 2]
    mid_acc_hi_logits: torch.Tensor | None # [B, 32] (at T/2)
    mid_bit_logit: torch.Tensor | None     # [B]     (at T/2)
    loss: torch.Tensor | None = None
    main_loss: torch.Tensor | None = None
    mid_loss: torch.Tensor | None = None
    working_states: list[torch.Tensor] | None = None
    attn_weights: list[torch.Tensor] | None = None


class LainVMduCore(nn.Module):
    """Independent 420k-parameter Radix-4 Neural MDU implementing all 8 RV32M instructions."""

    def __init__(self, cfg: LainVMduConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Bit-column joint triplet embedding: index = 4*hi + 2*lo + b in 0..7
        self.bit_triplet_emb = nn.Embedding(8, cfg.d_model)
        self.bit_pos_emb = nn.Embedding(NUM_BITS, cfg.d_model)
        self.bit_pos_norm = RMSNorm(cfg.d_model)

        # Control-token embeddings (shared context injected into C_0 and C_1)
        self.ctrl_slot_emb = nn.Embedding(NUM_CTRL_TOKENS, cfg.d_model)
        self.phase_emb = nn.Embedding(3, cfg.d_model)
        self.funct3_emb = nn.Embedding(8, cfg.d_model)
        self.flags_emb = nn.Embedding(4, cfg.d_model)

        # Shared recurrent body + step/loop tag embedding
        self.loop_emb = nn.Embedding(cfg.num_loops, cfg.d_model)
        self.body = nn.ModuleList([MduBodyLayer(cfg) for _ in range(cfg.body_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        # Primary output heads
        self.next_acc_hi_head = nn.Linear(cfg.d_model, 1)
        self.next_acc_lo_head = nn.Linear(cfg.d_model, 1)
        self.next_operand_b_head = nn.Linear(cfg.d_model, 1)
        self.next_flags_head = nn.Linear(cfg.d_model, 2)

        # Training-only mid-step auxiliary heads (applied at t = num_loops // 2 - 1; discarded at inference)
        self.mid_norm = RMSNorm(cfg.d_model)
        self.mid_acc_hi_head = nn.Linear(cfg.d_model, 1)
        self.mid_bit_head = nn.Linear(cfg.d_model, 1)

        self.register_buffer("_bit_shifts", torch.arange(NUM_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("_bit_pos_ids", torch.arange(NUM_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("_ctrl_ids", torch.arange(NUM_CTRL_TOKENS, dtype=torch.long), persistent=False)
        self.register_buffer("_loop_ids", torch.arange(cfg.num_loops, dtype=torch.long), persistent=False)

    def _build_tokens(
        self,
        phase: torch.Tensor,
        funct3: torch.Tensor,
        acc_hi: torch.Tensor,
        acc_lo: torch.Tensor,
        operand_b: torch.Tensor,
        flags: torch.Tensor,
    ) -> torch.Tensor:
        shifts = self._bit_shifts
        hi_b = u32_to_bits(acc_hi, shifts)       # [B, 32]
        lo_b = u32_to_bits(acc_lo, shifts)       # [B, 32]
        op_b = u32_to_bits(operand_b, shifts)    # [B, 32]
        triplet_idx = (hi_b << 2) | (lo_b << 1) | op_b  # [B, 32] in 0..7

        bit_tok = self.bit_triplet_emb(triplet_idx) + self.bit_pos_norm(
            self.bit_pos_emb(self._bit_pos_ids)
        ).unsqueeze(0)

        ctx = (
            self.phase_emb(phase.long().clamp(0, 2))
            + self.funct3_emb(funct3.long().clamp(0, 7))
            + self.flags_emb(flags.long().clamp(0, 3))
        )  # [B, D]
        ctrl_tok = ctx.unsqueeze(1) + self.ctrl_slot_emb(self._ctrl_ids).unsqueeze(0)  # [B, 2, D]
        return torch.cat([bit_tok, ctrl_tok], dim=1)  # [B, 34, D]

    def forward(
        self,
        phase: torch.Tensor,
        funct3: torch.Tensor,
        acc_hi: torch.Tensor,
        acc_lo: torch.Tensor,
        operand_b: torch.Tensor,
        flags: torch.Tensor,
        *,
        targets: dict[str, torch.Tensor] | None = None,
        return_states: bool = False,
        return_mid: bool = False,
    ) -> LainVMduOutput:
        x = self._build_tokens(phase, funct3, acc_hi, acc_lo, operand_b, flags)

        mid_loop = (self.cfg.num_loops // 2) - 1
        need_mid = (targets is not None and self.cfg.mid_loss_weight > 0.0) or return_mid
        mid_acc_hi_logits: torch.Tensor | None = None
        mid_bit_logit: torch.Tensor | None = None

        working_states: list[torch.Tensor] | None = [x.detach()] if return_states else None
        attn_weights: list[torch.Tensor] | None = [] if return_states else None

        for t in range(self.cfg.num_loops):
            x = x + self.loop_emb(self._loop_ids[t]).view(1, 1, -1)
            for layer in self.body:
                x, w = layer(x, need_weights=return_states)
                if return_states and attn_weights is not None and w is not None:
                    attn_weights.append(w.detach())
            if return_states and working_states is not None:
                working_states.append(x.detach())
            if need_mid and t == mid_loop:
                xm = self.mid_norm(x)
                mid_acc_hi_logits = self.mid_acc_hi_head(xm[:, :NUM_BITS, :]).squeeze(-1)
                mid_bit_logit = self.mid_bit_head(xm[:, NUM_BITS + 1, :]).squeeze(-1)

        xf = self.final_norm(x)
        bit_out = xf[:, :NUM_BITS, :]
        c0_out = xf[:, NUM_BITS, :]

        next_acc_hi_logits = self.next_acc_hi_head(bit_out).squeeze(-1)
        next_acc_lo_logits = self.next_acc_lo_head(bit_out).squeeze(-1)
        next_operand_b_logits = self.next_operand_b_head(bit_out).squeeze(-1)
        next_flags_logits = self.next_flags_head(c0_out)

        loss: torch.Tensor | None = None
        main_loss: torch.Tensor | None = None
        mid_loss: torch.Tensor | None = None
        if targets is not None:
            shifts = self._bit_shifts
            bsz = float(next_acc_lo_logits.shape[0])
            denom_bits = max(bsz * NUM_BITS, 1.0)

            t_hi = u32_to_bits(targets["next_acc_hi"], shifts).float()
            t_lo = u32_to_bits(targets["next_acc_lo"], shifts).float()
            t_b = u32_to_bits(targets["next_operand_b"], shifts).float()
            t_fl = torch.stack(
                [
                    (targets["next_flags"] & 1).float(),
                    ((targets["next_flags"] >> 1) & 1).float(),
                ],
                dim=-1,
            )

            m_hi = targets["acc_hi_valid"].float().unsqueeze(-1)
            m_b = targets["operand_b_valid"].float().unsqueeze(-1)
            m_fl = targets["flags_valid"].float().unsqueeze(-1)

            loss_lo = F.binary_cross_entropy_with_logits(next_acc_lo_logits.float(), t_lo)
            loss_hi = (
                F.binary_cross_entropy_with_logits(next_acc_hi_logits.float(), t_hi, reduction="none") * m_hi
            ).sum() / m_hi.sum().mul(NUM_BITS).clamp_min(1.0)
            loss_b = (
                F.binary_cross_entropy_with_logits(next_operand_b_logits.float(), t_b, reduction="none") * m_b
            ).sum() / m_b.sum().mul(NUM_BITS).clamp_min(1.0)
            loss_fl = (
                F.binary_cross_entropy_with_logits(next_flags_logits.float(), t_fl, reduction="none") * m_fl
            ).sum() / m_fl.sum().mul(2.0).clamp_min(1.0)

            main_loss = 3.0 * loss_lo + 3.0 * loss_hi + 1.5 * loss_b + 1.0 * loss_fl
            loss = main_loss

            if (
                self.cfg.mid_loss_weight > 0.0
                and mid_acc_hi_logits is not None
                and mid_bit_logit is not None
                and "mid_valid" in targets
            ):
                m_mid = targets["mid_valid"].float()
                t_mhi = u32_to_bits(targets["mid_acc_hi"], shifts).float()
                t_mbit = targets["mid_bit"].float()
                l_mhi = (
                    F.binary_cross_entropy_with_logits(mid_acc_hi_logits.float(), t_mhi, reduction="none")
                    * m_mid.unsqueeze(-1)
                ).sum() / m_mid.sum().mul(NUM_BITS).clamp_min(1.0)
                l_mbit = (
                    F.binary_cross_entropy_with_logits(mid_bit_logit.float(), t_mbit, reduction="none")
                    * m_mid
                ).sum() / m_mid.sum().clamp_min(1.0)
                mid_loss = l_mhi + 0.5 * l_mbit
                loss = main_loss + self.cfg.mid_loss_weight * mid_loss
            _ = denom_bits

        return LainVMduOutput(
            next_acc_hi_logits=next_acc_hi_logits,
            next_acc_lo_logits=next_acc_lo_logits,
            next_operand_b_logits=next_operand_b_logits,
            next_flags_logits=next_flags_logits,
            mid_acc_hi_logits=mid_acc_hi_logits,
            mid_bit_logit=mid_bit_logit,
            loss=loss,
            main_loss=main_loss,
            mid_loss=mid_loss,
            working_states=working_states,
            attn_weights=attn_weights,
        )

    @torch.no_grad()
    def decode_predictions(self, out: LainVMduOutput) -> dict[str, torch.Tensor]:
        shifts = self._bit_shifts
        next_acc_hi = bits_to_u32((out.next_acc_hi_logits > 0).long(), shifts)
        next_acc_lo = bits_to_u32((out.next_acc_lo_logits > 0).long(), shifts)
        next_operand_b = bits_to_u32((out.next_operand_b_logits > 0).long(), shifts)
        fl_bits = (out.next_flags_logits > 0).long()
        next_flags = fl_bits[:, 0] | (fl_bits[:, 1] << 1)
        return {
            "next_acc_hi": next_acc_hi,
            "next_acc_lo": next_acc_lo,
            "next_operand_b": next_operand_b,
            "next_flags": next_flags,
        }

    @torch.no_grad()
    def compute_per_sample_min_margin(
        self, out: LainVMduOutput, targets: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        shifts = self._bit_shifts
        inf_val = torch.tensor(1e6, device=out.next_acc_lo_logits.device, dtype=torch.float32)

        def _bin_m(logits: torch.Tensor, bits01: torch.Tensor) -> torch.Tensor:
            return logits.float() * (bits01.float() * 2.0 - 1.0)

        t_hi = u32_to_bits(targets["next_acc_hi"], shifts)
        t_lo = u32_to_bits(targets["next_acc_lo"], shifts)
        t_b = u32_to_bits(targets["next_operand_b"], shifts)
        t_fl = torch.stack([targets["next_flags"] & 1, (targets["next_flags"] >> 1) & 1], dim=-1)

        m_lo = _bin_m(out.next_acc_lo_logits, t_lo).amin(dim=1)
        m_hi = torch.where(
            targets["acc_hi_valid"].unsqueeze(-1), _bin_m(out.next_acc_hi_logits, t_hi), inf_val
        ).amin(dim=1)
        m_b = torch.where(
            targets["operand_b_valid"].unsqueeze(-1), _bin_m(out.next_operand_b_logits, t_b), inf_val
        ).amin(dim=1)
        m_fl = torch.where(
            targets["flags_valid"].unsqueeze(-1), _bin_m(out.next_flags_logits, t_fl), inf_val
        ).amin(dim=1)
        return torch.stack([m_lo, m_hi, m_b, m_fl], dim=1).amin(dim=1)

    @torch.no_grad()
    def compute_min_signed_margin(
        self, out: LainVMduOutput, targets: dict[str, torch.Tensor]
    ) -> float:
        return float(self.compute_per_sample_min_margin(out, targets).amin().item())

    @torch.no_grad()
    def run_closed_loop_batch(
        self,
        funct3: torch.Tensor,
        rs1: torch.Tensor,
        rs2: torch.Tensor,
        *,
        record_cycles: bool = False,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]] | None]:
        """Execute full 18-cycle Radix-4 MDU completely closed-loop on GPU (zero ground-truth injection)."""
        dev = funct3.device
        bsz = int(funct3.shape[0])
        zeros = torch.zeros((bsz,), dtype=torch.long, device=dev)
        ph_init = zeros
        ph_step = torch.full((bsz,), MDU_PHASE_STEP, dtype=torch.long, device=dev)
        ph_fin = torch.full((bsz,), MDU_PHASE_FINAL, dtype=torch.long, device=dev)

        trace: list[dict[str, torch.Tensor]] | None = [] if record_cycles else None

        # Cycle 0: INIT
        out0 = self.decode_predictions(self(ph_init, funct3, zeros, rs1, rs2, zeros))
        acc_hi = out0["next_acc_hi"]
        acc_lo = out0["next_acc_lo"]
        op_b = out0["next_operand_b"]
        flags = out0["next_flags"]
        if trace is not None:
            trace.append({"cycle": 0, "phase": MDU_PHASE_INIT, "acc_hi": acc_hi.clone(), "acc_lo": acc_lo.clone(), "operand_b": op_b.clone(), "flags": flags.clone()})

        # Cycles 1..16: 16 Radix-4 STEPs (operand_b and flags stay pinned on GPU!)
        for s in range(MDU_RADIX4_STEPS):
            out_s = self.decode_predictions(self(ph_step, funct3, acc_hi, acc_lo, op_b, flags))
            acc_hi = out_s["next_acc_hi"]
            acc_lo = out_s["next_acc_lo"]
            if trace is not None:
                trace.append({"cycle": s + 1, "phase": MDU_PHASE_STEP, "acc_hi": acc_hi.clone(), "acc_lo": acc_lo.clone(), "operand_b": op_b.clone(), "flags": flags.clone()})

        # Cycle 17: FINAL
        out_f = self.decode_predictions(self(ph_fin, funct3, acc_hi, acc_lo, op_b, flags))
        result = out_f["next_acc_lo"]
        if trace is not None:
            trace.append({"cycle": MDU_RADIX4_STEPS + 1, "phase": MDU_PHASE_FINAL, "acc_hi": zeros.clone(), "acc_lo": result.clone(), "operand_b": op_b.clone(), "flags": flags.clone()})
        return result, trace


def load_mdu_core(ckpt_path: str | Path, device: torch.device, *, use_ema: bool = True) -> LainVMduCore:
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = LainVMduConfig(**ckpt["model_config"])
    model = LainVMduCore(cfg).to(device)
    state = (
        ckpt["ema_state_dict"]
        if (use_ema and ckpt.get("ema_state_dict") is not None)
        else ckpt["model_state_dict"]
    )
    model.load_state_dict(state)
    model.eval()
    return model


class NeuralMduExecutor:
    """B=1 Neural MDU executor capturing the ENTIRE 18-cycle Radix-4 loop in ONE CUDA/HIP Graph replay."""

    def __init__(
        self,
        model: LainVMduCore,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = device
        self.amp_dtype = amp_dtype
        self._inp_cpu = torch.zeros((3,), dtype=torch.long)
        self._inp_dev = torch.zeros((3,), dtype=torch.long, device=device)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._out_dev: torch.Tensor | None = None

        if use_cuda_graph and device.type == "cuda":
            self._capture_graph()

    def _capture_graph(self) -> None:
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if self.amp_dtype is not None
            else nullcontext()
        )
        try:
            with torch.no_grad(), torch.cuda.device(self.device):
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(device=self.device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        with amp_ctx:
                            _, _ = self.model.run_closed_loop_batch(
                                self._inp_dev[0:1], self._inp_dev[1:2], self._inp_dev[2:3]
                            )
                torch.cuda.current_stream(device=self.device).wait_stream(s)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    with amp_ctx:
                        res, _ = self.model.run_closed_loop_batch(
                            self._inp_dev[0:1], self._inp_dev[1:2], self._inp_dev[2:3]
                        )
                torch.cuda.synchronize(device=self.device)
                self._graph = graph
                self._out_dev = res
        except Exception as exc:
            print(
                f"[warn] MDU 18-cycle CUDA/HIP Graph capture failed on {self.device}, falling back to eager: {exc}",
                file=sys.stderr,
            )
            self._graph = None
            self._out_dev = None

    @torch.no_grad()
    def __call__(self, funct3: int, rs1: int, rs2: int) -> int:
        self._inp_cpu[0] = int(funct3) & 0x7
        self._inp_cpu[1] = int(rs1) & 0xFFFFFFFF
        self._inp_cpu[2] = int(rs2) & 0xFFFFFFFF
        self._inp_dev.copy_(self._inp_cpu)

        if self._graph is not None and self._out_dev is not None:
            with torch.cuda.device(self.device):
                self._graph.replay()
            return int(self._out_dev.item()) & 0xFFFFFFFF

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if (self.amp_dtype is not None and self.device.type == "cuda")
            else nullcontext()
        )
        with amp_ctx:
            res, _ = self.model.run_closed_loop_batch(
                self._inp_dev[0:1], self._inp_dev[1:2], self._inp_dev[2:3]
            )
        return int(res.item()) & 0xFFFFFFFF
