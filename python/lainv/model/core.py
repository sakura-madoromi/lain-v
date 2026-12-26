"""Lain-V Core: 32-bit Bit-Sliced Looped Transformer for single-cycle RV32I execution.

Working sequence (36 tokens):
  - B_0 .. B_31 : bit-slice registers carrying `(pc[b], rs1[b], rs2[b])` at bit index `b`
  - C_0 .. C_3  : global control / flag slots (`rd_idx/rd_we`, `mem_op`, `branch/halt`, scratch)
                  kept unrotated (outside bit-slice RoPE) to eliminate B_28..B_31 boundary bleed

Read-only instruction memory (32 tokens):
  - I_0 .. I_31 : raw 32-bit RISC-V machine word `inst[0..31]` (Option A: zero manual pre-decoding!)
                  encoded as `[LN(bit_emb), LN(pos_emb)]` to keep addressing keys 100% bit-invariant

Recurrent core (`T = 9` default weight-shared loops with `loop_step_emb`, `QK-Norm`, `SwiGLU`, `w_0` re-injection):
  - Cross-Attention from 36 working slots -> 32 raw instruction bit tokens `I_0..I_31`
  - Partial-RoPE Self-Attention across B_0..B_31 (rotated) + C_0..C_3 (global unrotated lane)
  - SwiGLU FFN for native multiplicative carry-merge `(G_hi | P_hi & G_lo)` & conditional MUX
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from lainv.model.rope import RoPEMultiheadAttention

NUM_BITS = 32
NUM_CTRL_SLOTS = 4
NUM_WORK_SLOTS = NUM_BITS + NUM_CTRL_SLOTS  # 36
NUM_MEM_OPS = 9
# OpKind IDs for SLT/SLTU/SLTI/SLTIU (critical bit 0 up-weighting)
SLT_OP_KINDS = (19, 20, 30, 31)


@dataclass(frozen=True)
class LainVConfig:
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 688
    encoder_layers: int = 0
    num_loops: int = 9
    max_loops: int = 16
    rope_base: float = 128.0
    dropout: float = 0.0
    use_swiglu: bool = True
    qk_norm: bool = True
    use_loop_emb: bool = True
    use_input_reinjection: bool = True
    decouple_ctrl_rope: bool = True


@dataclass
class LainVOutput:
    # Bit-slice logits: [B, 32, 4] -> (rd_val, next_pc, mem_addr, mem_wdata)
    bit_logits: torch.Tensor
    # Control logits
    rd_idx_logits: torch.Tensor  # [B, 5]
    rd_we_logit: torch.Tensor  # [B]
    mem_op_logits: torch.Tensor  # [B, 9]
    branch_logit: torch.Tensor  # [B]
    halt_logit: torch.Tensor  # [B]
    loss: torch.Tensor | None = None
    working_states: list[torch.Tensor] | None = None
    self_attn_weights: list[torch.Tensor] | None = None
    cross_attn_weights: list[torch.Tensor] | None = None


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(self.drop(F.silu(x1) * x2)))


def _make_ffn(d_model: int, d_ff: int, dropout: float, use_swiglu: bool) -> nn.Module:
    if use_swiglu:
        return SwiGLUFFN(d_model, d_ff, dropout=dropout)
    return nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model),
        nn.Dropout(dropout),
    )


class EncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        rope_base: float,
        *,
        use_swiglu: bool = True,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPEMultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            rope_base=rope_base,
            use_rope=True,
            qk_norm=qk_norm,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _make_ffn(d_model, d_ff, dropout, use_swiglu)

    def forward(self, x: torch.Tensor, prefix_len: int) -> torch.Tensor:
        h = self.norm1(x)
        a_out, _ = self.attn(
            h, h, h, q_prefix_len=prefix_len, k_prefix_len=prefix_len, need_weights=False
        )
        x = x + a_out
        return x + self.ffn(self.norm2(x))


class BitSlicedRecurrentBlock(nn.Module):
    """Single weight-shared Pre-LN Decoder block looped T times over B_0..B_31 + C_0..C_3."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        rope_base: float,
        *,
        use_swiglu: bool = True,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.norm_ca = nn.LayerNorm(d_model)
        self.cross_attn = RoPEMultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            rope_base=rope_base,
            use_rope=False,
            qk_norm=qk_norm,
        )
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = RoPEMultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            rope_base=rope_base,
            use_rope=True,
            qk_norm=qk_norm,
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = _make_ffn(d_model, d_ff, dropout, use_swiglu)

    def forward(
        self,
        w: torch.Tensor,
        sa_prefix_len: int,
        inst_mem: torch.Tensor,
        *,
        precomputed_ca_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # 1. Cross-Attention: read raw 32-bit instruction memory (reusing hoisted K_mem, V_mem!)
        ca_out, ca_w = self.cross_attn(
            self.norm_ca(w),
            None if precomputed_ca_kv is not None else inst_mem,
            None if precomputed_ca_kv is not None else inst_mem,
            precomputed_kv=precomputed_ca_kv,
            need_weights=need_weights,
        )
        w = w + ca_out

        # 2. Partial-RoPE Self-Attention: B_0..B_31 carry/shift + C_0..C_3 global control lane
        h_sa = self.norm_sa(w)
        sa_out, sa_w = self.self_attn(
            h_sa,
            h_sa,
            h_sa,
            q_prefix_len=sa_prefix_len,
            k_prefix_len=sa_prefix_len,
            need_weights=need_weights,
        )
        w = w + sa_out

        # 3. Local SwiGLU FFN bit logic & MUX
        w = w + self.ffn(self.norm_ffn(w))
        return w, sa_w, ca_w


def u32_to_bits(x: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Convert `[B]` int64 tensor of unsigned 32-bit ints into `[B, 32]` int64 bits (LSB first)."""
    return ((x.unsqueeze(-1) >> shifts) & 1).long()


def bits_to_u32(bits: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Pack `[B, 32]` binary {0,1} tensor (LSB first) into `[B]` int64 unsigned 32-bit integers."""
    return (bits.long() << shifts).sum(dim=-1)


class LainVCore(nn.Module):
    def __init__(self, config: LainVConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        # Raw 32-bit instruction representation (Option A: zero manual field pre-decoding).
        # Dedicated orthogonal subspaces [bit_val (d/4), bit_pos (3d/4)] prevent bit-value jitter in CA keys.
        d_bit = max(16, d // 4)
        d_pos = d - d_bit
        self.inst_bit_emb = nn.Embedding(2, d_bit)
        self.inst_pos_emb = nn.Embedding(NUM_BITS, d_pos)
        self.inst_bit_norm = nn.LayerNorm(d_bit)
        self.inst_pos_norm = nn.LayerNorm(d_pos)
        self.inst_encoder = nn.ModuleList(
            [
                EncoderBlock(
                    d,
                    config.n_heads,
                    config.d_ff,
                    config.dropout,
                    config.rope_base,
                    use_swiglu=config.use_swiglu,
                    qk_norm=config.qk_norm,
                )
                for _ in range(config.encoder_layers)
            ]
        )
        self.inst_enc_norm = nn.LayerNorm(d) if config.encoder_layers > 0 else nn.Identity()

        # 32 bit-slice input embeddings: 3 bits (pc[b], rs1[b], rs2[b]) -> 8 discrete states
        self.bit_state_emb = nn.Embedding(8, d)
        self.ctrl_init = nn.Parameter(torch.empty(1, NUM_CTRL_SLOTS, d))
        self.work_pos_emb = nn.Embedding(NUM_WORK_SLOTS, d)

        # Iteration step signal & lightweight w_0 input re-injection
        max_loops = max(config.max_loops, config.num_loops)
        self.loop_step_emb = nn.Embedding(max_loops, d) if config.use_loop_emb else None
        if config.use_input_reinjection:
            self.reinjection_proj = nn.Linear(d, d, bias=False)
            self.reinjection_gate = nn.Parameter(torch.full((1, 1, d), 0.1))
        else:
            self.reinjection_proj = None
            self.reinjection_gate = None

        # Weight-shared recurrent core
        self.core = BitSlicedRecurrentBlock(
            d,
            config.n_heads,
            config.d_ff,
            config.dropout,
            config.rope_base,
            use_swiglu=config.use_swiglu,
            qk_norm=config.qk_norm,
        )
        self.final_norm = nn.LayerNorm(d)

        # Readout heads
        self.bit_head = nn.Linear(d, 4)  # rd_val, next_pc, mem_addr, mem_wdata per bit b
        self.rd_idx_head = nn.Linear(d, 5)  # 5 bits of rd_idx (0..31)
        self.rd_we_head = nn.Linear(d, 1)
        self.mem_op_head = nn.Linear(d, NUM_MEM_OPS)
        self.branch_halt_head = nn.Linear(d, 2)

        self.register_buffer("_bit_shifts", torch.arange(NUM_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("_inst_pos", torch.arange(NUM_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("_work_pos", torch.arange(NUM_WORK_SLOTS, dtype=torch.long), persistent=False)
        self.register_buffer("_loop_ids", torch.arange(max_loops, dtype=torch.long), persistent=False)

        self._init_embeddings()

    def _init_embeddings(self) -> None:
        # Balanced init scale across all embeddings and ctrl_init (eliminates 2500x variance mismatch)
        for emb in (self.inst_bit_emb, self.inst_pos_emb, self.bit_state_emb, self.work_pos_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.2)
        nn.init.normal_(self.ctrl_init, mean=0.0, std=0.2)
        if self.loop_step_emb is not None:
            nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=0.1)

    def encode_instruction(self, inst: torch.Tensor) -> torch.Tensor:
        shifts = self._bit_shifts.to(inst.device)
        pos = self._inst_pos.to(inst.device)
        inst_bits = u32_to_bits(inst, shifts)  # [B, 32]
        e_bit = self.inst_bit_norm(self.inst_bit_emb(inst_bits))  # [B, 32, d_bit]
        e_pos = self.inst_pos_norm(self.inst_pos_emb(pos)).unsqueeze(0).expand(inst.shape[0], -1, -1)
        x = torch.cat([e_bit, e_pos], dim=-1)  # [B, 32, d]
        for layer in self.inst_encoder:
            x = layer(x, NUM_BITS)
        return self.inst_enc_norm(x)

    def forward(
        self,
        inst: torch.Tensor,
        pc: torch.Tensor,
        rs1_val: torch.Tensor,
        rs2_val: torch.Tensor,
        *,
        targets: dict[str, torch.Tensor] | None = None,
        num_loops: int | None = None,
        return_states: bool = False,
    ) -> LainVOutput:
        bsz = inst.shape[0]
        device = inst.device
        shifts = self._bit_shifts.to(device)
        work_pos = self._work_pos.to(device)
        sa_prefix_len = NUM_BITS if self.config.decouple_ctrl_rope else NUM_WORK_SLOTS
        loops = self.config.num_loops if num_loops is None else num_loops
        if self.loop_step_emb is not None and loops > int(self._loop_ids.shape[0]):
            raise ValueError(
                f"num_loops ({loops}) exceeds configured max_loops ({int(self._loop_ids.shape[0])})"
            )

        inst_mem = self.encode_instruction(inst)
        # Hoist read-only Cross-Attention K/V projections & K-Norm out of the T-loop (exact 9x reduction!)
        precomputed_ca_kv = self.core.cross_attn.project_kv(inst_mem, inst_mem)

        pc_bits = u32_to_bits(pc, shifts)
        r1_bits = u32_to_bits(rs1_val, shifts)
        r2_bits = u32_to_bits(rs2_val, shifts)
        bit_state = pc_bits | (r1_bits << 1) | (r2_bits << 2)  # [B, 32] in 0..7

        w_bits = self.bit_state_emb(bit_state)  # [B, 32, D]
        w_ctrl = self.ctrl_init.expand(bsz, -1, -1)  # [B, 4, D]
        w0 = torch.cat([w_bits, w_ctrl], dim=1) + self.work_pos_emb(work_pos).unsqueeze(0)
        w = w0
        w0_reinj = (
            self.reinjection_proj(w0) * self.reinjection_gate
            if (self.reinjection_proj is not None and self.reinjection_gate is not None)
            else None
        )

        working_states: list[torch.Tensor] | None = [w] if return_states else None
        sa_weights: list[torch.Tensor] | None = [] if return_states else None
        ca_weights: list[torch.Tensor] | None = [] if return_states else None

        loop_embs = (
            self.loop_step_emb(self._loop_ids[:loops].to(device))
            if self.loop_step_emb is not None
            else None
        )

        for step_idx in range(loops):
            if step_idx > 0 and w0_reinj is not None:
                w = w + w0_reinj
            if loop_embs is not None:
                w = w + loop_embs[step_idx].view(1, 1, -1)
            w, sa_w, ca_w = self.core(
                w,
                sa_prefix_len,
                inst_mem,
                precomputed_ca_kv=precomputed_ca_kv,
                need_weights=return_states,
            )
            if return_states:
                assert working_states is not None and sa_weights is not None and ca_weights is not None
                assert sa_w is not None and ca_w is not None
                working_states.append(w)
                sa_weights.append(sa_w)
                ca_weights.append(ca_w)

        h = self.final_norm(w)
        bit_logits = self.bit_head(h[:, :NUM_BITS, :])  # [B, 32, 4]
        rd_idx_logits = self.rd_idx_head(h[:, 32, :])  # [B, 5]
        rd_we_logit = self.rd_we_head(h[:, 32, :]).squeeze(-1)  # [B]
        mem_op_logits = self.mem_op_head(h[:, 33, :])  # [B, 9]
        bh_logits = self.branch_halt_head(h[:, 34, :])  # [B, 2]
        branch_logit = bh_logits[:, 0]
        halt_logit = bh_logits[:, 1]

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = self._compute_loss(
                bit_logits=bit_logits,
                rd_idx_logits=rd_idx_logits,
                rd_we_logit=rd_we_logit,
                mem_op_logits=mem_op_logits,
                branch_logit=branch_logit,
                halt_logit=halt_logit,
                targets=targets,
                shifts=shifts,
            )

        return LainVOutput(
            bit_logits=bit_logits,
            rd_idx_logits=rd_idx_logits,
            rd_we_logit=rd_we_logit,
            mem_op_logits=mem_op_logits,
            branch_logit=branch_logit,
            halt_logit=halt_logit,
            loss=loss,
            working_states=working_states,
            self_attn_weights=sa_weights,
            cross_attn_weights=ca_weights,
        )

    def _compute_loss(
        self,
        *,
        bit_logits: torch.Tensor,
        rd_idx_logits: torch.Tensor,
        rd_we_logit: torch.Tensor,
        mem_op_logits: torch.Tensor,
        branch_logit: torch.Tensor,
        halt_logit: torch.Tensor,
        targets: dict[str, torch.Tensor],
        shifts: torch.Tensor,
    ) -> torch.Tensor:
        # Compute losses in FP32 for numerical stability under FP16 AMP
        bl = bit_logits.float()
        bsz = float(bl.shape[0])
        denom_bits = max(bsz * NUM_BITS, 1.0)

        t_rd = u32_to_bits(targets["rd_val"], shifts).float()
        t_pc = u32_to_bits(targets["next_pc"], shifts).float()
        t_ma = u32_to_bits(targets["mem_addr"], shifts).float()
        t_mw = u32_to_bits(targets["mem_wdata"], shifts).float()

        loss_pc = F.binary_cross_entropy_with_logits(bl[:, :, 1], t_pc)

        # Normalize masked 32-bit heads by batch_size * 32 so rare ops (e.g. stores) have 1:1 per-bit parity
        m_rd = targets["rd_val_valid"].float().unsqueeze(-1)
        rd_per_bit = F.binary_cross_entropy_with_logits(bl[:, :, 0], t_rd, reduction="none") * m_rd
        if "op_kind" in targets:
            opk = targets["op_kind"]
            is_slt = (
                (opk == SLT_OP_KINDS[0])
                | (opk == SLT_OP_KINDS[1])
                | (opk == SLT_OP_KINDS[2])
                | (opk == SLT_OP_KINDS[3])
            )
            # Counteract 1/32 bit-dilution on SLT/SLTU/SLTI/SLTIU bit 0
            rd_per_bit = rd_per_bit.clone()
            rd_per_bit[:, 0] = rd_per_bit[:, 0] * torch.where(is_slt, 4.0, 1.0)
        loss_rd = rd_per_bit.sum() / denom_bits

        m_ma = targets["mem_addr_valid"].float().unsqueeze(-1)
        loss_ma = (
            F.binary_cross_entropy_with_logits(bl[:, :, 2], t_ma, reduction="none") * m_ma
        ).sum() / denom_bits

        m_mw = targets["mem_wdata_valid"].float().unsqueeze(-1)
        loss_mw = (
            F.binary_cross_entropy_with_logits(bl[:, :, 3], t_mw, reduction="none") * m_mw
        ).sum() / denom_bits

        # Mask rd_idx by rd_we so S/B-type instructions are never forced to copy immediate bits inst[11:7]
        rd_idx_shifts = shifts[:5]
        t_rd_idx = ((targets["rd_idx"].unsqueeze(-1) >> rd_idx_shifts) & 1).float()
        m_we = targets["rd_we"].float().unsqueeze(-1)
        loss_rd_idx = (
            F.binary_cross_entropy_with_logits(rd_idx_logits.float(), t_rd_idx, reduction="none") * m_we
        ).sum() / max(bsz * 5.0, 1.0)

        loss_rd_we = F.binary_cross_entropy_with_logits(rd_we_logit.float(), targets["rd_we"].float())
        loss_mem_op = F.cross_entropy(mem_op_logits.float(), targets["mem_op"].long())
        loss_branch = F.binary_cross_entropy_with_logits(branch_logit.float(), targets["branch_taken"].float())
        loss_halt = F.binary_cross_entropy_with_logits(halt_logit.float(), targets["halt"].float())

        return (
            2.0 * loss_rd
            + 2.0 * loss_pc
            + 2.0 * loss_ma
            + 1.5 * loss_mw
            + 0.4 * loss_rd_idx
            + 0.25 * loss_rd_we
            + 0.35 * loss_mem_op
            + 0.25 * loss_branch
            + 0.25 * loss_halt
        )

    @torch.no_grad()
    def compute_min_signed_margin(
        self, out: LainVOutput, targets: dict[str, torch.Tensor]
    ) -> float:
        """Worst-case signed logit margin across all active outputs (positive iff 100% exact)."""
        shifts = self._bit_shifts.to(out.bit_logits.device)
        bl = out.bit_logits.float()

        def _bin_margin(logits: torch.Tensor, bits01: torch.Tensor) -> torch.Tensor:
            sign = bits01.float() * 2.0 - 1.0
            return logits * sign

        t_rd = u32_to_bits(targets["rd_val"], shifts)
        t_pc = u32_to_bits(targets["next_pc"], shifts)
        t_ma = u32_to_bits(targets["mem_addr"], shifts)
        t_mw = u32_to_bits(targets["mem_wdata"], shifts)

        inf_val = torch.tensor(1e6, device=bl.device, dtype=torch.float32)
        m_pc = _bin_margin(bl[:, :, 1], t_pc).amin()
        m_rd = torch.where(
            targets["rd_val_valid"].unsqueeze(-1), _bin_margin(bl[:, :, 0], t_rd), inf_val
        ).amin()
        m_ma = torch.where(
            targets["mem_addr_valid"].unsqueeze(-1), _bin_margin(bl[:, :, 2], t_ma), inf_val
        ).amin()
        m_mw = torch.where(
            targets["mem_wdata_valid"].unsqueeze(-1), _bin_margin(bl[:, :, 3], t_mw), inf_val
        ).amin()

        t_rd_idx = (targets["rd_idx"].unsqueeze(-1) >> shifts[:5]) & 1
        m_ridx = torch.where(
            targets["rd_we"].unsqueeze(-1),
            _bin_margin(out.rd_idx_logits.float(), t_rd_idx),
            inf_val,
        ).amin()
        m_we = _bin_margin(out.rd_we_logit.float(), targets["rd_we"]).amin()
        m_br = _bin_margin(out.branch_logit.float(), targets["branch_taken"]).amin()
        m_halt = _bin_margin(out.halt_logit.float(), targets["halt"]).amin()

        mop_logits = out.mem_op_logits.float()
        mop_tgt = targets["mem_op"].long()
        true_mop = mop_logits.gather(1, mop_tgt.unsqueeze(1)).squeeze(1)
        other_mop = mop_logits.masked_fill(F.one_hot(mop_tgt, NUM_MEM_OPS).bool(), -1e9).amax(dim=1)
        m_mop = (true_mop - other_mop).amin()

        return float(
            torch.stack([m_pc, m_rd, m_ma, m_mw, m_ridx, m_we, m_br, m_halt, m_mop]).amin().item()
        )

    @torch.no_grad()
    def decode_predictions(
        self, out: LainVOutput, *, compute_bit_conf: bool = True
    ) -> dict[str, torch.Tensor]:
        shifts = self._bit_shifts.to(out.bit_logits.device)
        bit_preds = (out.bit_logits > 0).long()  # [B, 32, 4]
        rd_val = bits_to_u32(bit_preds[:, :, 0], shifts)
        next_pc = bits_to_u32(bit_preds[:, :, 1], shifts)
        mem_addr = bits_to_u32(bit_preds[:, :, 2], shifts)
        mem_wdata = bits_to_u32(bit_preds[:, :, 3], shifts)
        rd_idx = ((out.rd_idx_logits > 0).long() << shifts[:5]).sum(dim=-1)
        rd_we = out.rd_we_logit > 0
        mem_op = out.mem_op_logits.argmax(dim=-1)
        branch_taken = out.branch_logit > 0
        halt = out.halt_logit > 0
        res: dict[str, torch.Tensor] = {
            "rd_val": rd_val,
            "next_pc": next_pc,
            "mem_addr": mem_addr,
            "mem_wdata": mem_wdata,
            "rd_idx": rd_idx,
            "rd_we": rd_we,
            "mem_op": mem_op,
            "branch_taken": branch_taken,
            "halt": halt,
        }
        if compute_bit_conf:
            bit_probs = torch.sigmoid(out.bit_logits.float())
            res["bit_conf"] = torch.maximum(bit_probs, 1.0 - bit_probs)  # [B, 32, 4] in [0.5, 1.0]
        return res
