"""Lain-V Stage 2 (W = 4) Superscalar Neural RV32I Core.

Architecture (24-Layer 2-Sublayer Recurrent Micro-Pipeline with Joint (pos, bit) Encoding):
  - d_model = 256, n_heads = 8 (head_dim = 32), d_ff = 688 (SwiGLU), L_body = 2, T = 12 (24 layers)
  - Raw 4x32 = 128-bit instruction memory (strictly L_enc = 0, zero cross-bit mixing):
      [LN(inst_bit_pos_emb(2*p + b)), LN(inst_pos_emb(p)), LN(inst_lane_emb(w))]
      -> lossless single-head multi-bit readout of 5-bit rd/rs1/rs2 & 7-bit opcode (eliminates popcount collapse!)
  - 172 working slots:
      [0..127]   B_{w, b}   : 4 lanes x 32 bit-slices -> outputs (alu_out[w,b], mem_wdata[w,b])
      [128..135] C_{w,0..1} : 4 lanes x 2 control slots:
                                C_{w,0} -> hardware bus (commit[w], rd_we[w], mem_op[w])
                                C_{w,1} -> training-only Register Scoreboard aux (fwd_rs1[w], fwd_rs2[w]), discarded at inference!
      [136..167] P_{0..31}  : global window next_pc bit-slices -> outputs next_pc[b]
      [168..171] G_{0..3}   : global control/scratch slots -> outputs halt
  - 2-Sublayer Recurrent Body per loop (x12 loops = 24 effective layers):
      Sub-layer 0 (Decode/Route/Forward) : CA(172 -> 128 hoisted KV) -> 2D-RoPE SA -> SwiGLU
      Sub-layer 1 (Execute/Bit/Carry)    : 2D-RoPE SA -> SwiGLU
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from lainv.model.core import NUM_BITS, NUM_MEM_OPS, SLT_OP_KINDS, SwiGLUFFN, bits_to_u32, u32_to_bits
from lainv.model.rope_2d import MultiheadAttention2D, RotaryEmbedding2D

WINDOW_WIDTH = 4
CTRL_PER_LANE = 2
GLOBAL_CTRL_SLOTS = 4
N_BIT_TOKENS = WINDOW_WIDTH * NUM_BITS  # 128
N_CTRL_TOKENS = WINDOW_WIDTH * CTRL_PER_LANE  # 8
N_PC_TOKENS = NUM_BITS  # 32
TOTAL_WORK_SLOTS = N_BIT_TOKENS + N_CTRL_TOKENS + N_PC_TOKENS + GLOBAL_CTRL_SLOTS  # 172


@dataclass(frozen=True)
class LainVW4Config:
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 688
    body_layers: int = 2
    num_loops: int = 12
    max_loops: int = 16
    bit_rope_base: float = 128.0
    lane_rope_base: float = 6.0
    dropout: float = 0.0
    qk_norm: bool = True
    deep_supervision_weight: float = 0.0
    scoreboard_loss_weight: float = 0.5


@dataclass
class LainVW4Output:
    alu_out_logits: torch.Tensor  # [B, 4, 32]
    mem_wdata_logits: torch.Tensor  # [B, 4, 32]
    commit_logits: torch.Tensor  # [B, 4]
    rd_we_logits: torch.Tensor  # [B, 4]
    mem_op_logits: torch.Tensor  # [B, 4, 9]
    next_pc_logits: torch.Tensor  # [B, 32]
    halt_logit: torch.Tensor  # [B]
    fwd_rs1_logits: torch.Tensor  # [B, 4, 4] (training-only scoreboard / interpretability probe)
    fwd_rs2_logits: torch.Tensor  # [B, 4, 4] (training-only scoreboard / interpretability probe)
    loss: torch.Tensor | None = None
    main_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    scoreboard_loss: torch.Tensor | None = None
    working_states: list[torch.Tensor] | None = None
    self_attn_weights: list[torch.Tensor] | None = None
    cross_attn_weights: list[torch.Tensor] | None = None


class PipelineSubLayer(nn.Module):
    """One sub-layer inside the recurrent micro-pipeline (Sub-layer 0 includes hoisted Cross-Attention)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        has_cross_attn: bool,
        rope_2d: RotaryEmbedding2D,
        dropout: float = 0.0,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.has_cross_attn = has_cross_attn
        if has_cross_attn:
            self.norm_ca = nn.LayerNorm(d_model)
            self.cross_attn = MultiheadAttention2D(
                d_model, n_heads, dropout=dropout, rope_2d=None, qk_norm=qk_norm
            )
        else:
            self.norm_ca = None
            self.cross_attn = None

        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = MultiheadAttention2D(
            d_model, n_heads, dropout=dropout, rope_2d=rope_2d, qk_norm=qk_norm
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        w: torch.Tensor,
        inst_mem: torch.Tensor | None = None,
        *,
        precomputed_ca_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        ca_w = None
        if self.cross_attn is not None and self.norm_ca is not None:
            ca_out, ca_w = self.cross_attn(
                self.norm_ca(w),
                None if precomputed_ca_kv is not None else inst_mem,
                None if precomputed_ca_kv is not None else inst_mem,
                precomputed_kv=precomputed_ca_kv,
                need_weights=need_weights,
            )
            w = w + ca_out

        h_sa = self.norm_sa(w)
        sa_out, sa_w = self.self_attn(h_sa, h_sa, h_sa, need_weights=need_weights)
        w = w + sa_out
        w = w + self.ffn(self.norm_ffn(w))
        return w, sa_w, ca_w


class LainVW4Core(nn.Module):
    def __init__(self, config: LainVW4Config) -> None:
        super().__init__()
        if config.body_layers < 1:
            raise ValueError(f"body_layers must be >= 1, got {config.body_layers}")
        self.config = config
        d = config.d_model
        head_dim = d // config.n_heads

        # 1. Raw 4x32 = 128-bit instruction memory (strictly L_enc = 0):
        #    Joint (pos, bit) table (64 entries) prevents additive v_proj popcount collapse,
        #    while separate LN(pos) and LN(lane) keep bit-position and lane axes orthogonal.
        d_bit = d // 2
        d_pos = d // 4
        d_lane = d - d_bit - d_pos
        self.inst_bit_pos_emb = nn.Embedding(NUM_BITS * 2, d_bit)
        self.inst_pos_emb = nn.Embedding(NUM_BITS, d_pos)
        self.inst_lane_emb = nn.Embedding(WINDOW_WIDTH, d_lane)
        self.inst_bit_pos_norm = nn.LayerNorm(d_bit)
        self.inst_pos_norm = nn.LayerNorm(d_pos)
        self.inst_lane_norm = nn.LayerNorm(d_lane)

        # 2. Working state embeddings (172 tokens)
        self.bit_state_emb = nn.Embedding(8, d)  # (pc_w[b], rs1_w[b], rs2_w[b])
        self.work_bit_pos_emb = nn.Embedding(NUM_BITS, d)
        self.work_lane_emb = nn.Embedding(WINDOW_WIDTH, d)

        self.ctrl_lane_init = nn.Parameter(torch.empty(1, WINDOW_WIDTH, CTRL_PER_LANE, d))
        self.pc_bit_emb = nn.Embedding(2, d)
        self.pc_pos_emb = nn.Embedding(NUM_BITS, d)
        self.global_ctrl_init = nn.Parameter(torch.empty(1, GLOBAL_CTRL_SLOTS, d))

        # Loop step signal + lightweight w_0 input re-injection
        max_loops = max(config.max_loops, config.num_loops)
        self.loop_step_emb = nn.Embedding(max_loops, d)
        self.reinjection_proj = nn.Linear(d, d, bias=False)
        self.reinjection_gate = nn.Parameter(torch.full((1, 1, d), 0.1))

        # 3. Shared 2D RoPE + L_body distinct sub-layers per loop
        self.rope_2d = RotaryEmbedding2D(
            head_dim,
            window_width=WINDOW_WIDTH,
            ctrl_per_lane=CTRL_PER_LANE,
            global_ctrl_slots=GLOBAL_CTRL_SLOTS,
            bit_base=config.bit_rope_base,
            lane_base=config.lane_rope_base,
        )
        self.sublayers = nn.ModuleList(
            [
                PipelineSubLayer(
                    d,
                    config.n_heads,
                    config.d_ff,
                    has_cross_attn=(idx == 0),
                    rope_2d=self.rope_2d,
                    dropout=config.dropout,
                    qk_norm=config.qk_norm,
                )
                for idx in range(config.body_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # 4. Minimal Hardware Bus Readout Heads (zero redundant bus pins!)
        self.bit_head = nn.Linear(d, 2)  # (alu_out[w,b], mem_wdata[w,b])
        self.commit_head = nn.Linear(d, 1)
        self.rd_we_head = nn.Linear(d, 1)
        self.mem_op_head = nn.Linear(d, NUM_MEM_OPS)
        self.next_pc_head = nn.Linear(d, 1)
        self.halt_head = nn.Linear(d, 1)

        # 5. Training-only Register Scoreboard auxiliary heads on C_{w,1} (discarded at inference)
        self.fwd_rs1_head = nn.Linear(d, WINDOW_WIDTH)  # {0=none, 1=L0, 2=L1, 3=L2}
        self.fwd_rs2_head = nn.Linear(d, WINDOW_WIDTH)

        # Non-persistent index buffers
        self.register_buffer("_bit_shifts", torch.arange(NUM_BITS, dtype=torch.long), persistent=False)
        self.register_buffer("_lane_ids", torch.arange(WINDOW_WIDTH, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_lane_pc_offs", torch.arange(WINDOW_WIDTH, dtype=torch.long) * 4, persistent=False
        )
        self.register_buffer("_loop_ids", torch.arange(max_loops, dtype=torch.long), persistent=False)

        self._init_embeddings()

    def _init_embeddings(self) -> None:
        for emb in (
            self.inst_bit_pos_emb,
            self.inst_pos_emb,
            self.inst_lane_emb,
            self.bit_state_emb,
            self.work_bit_pos_emb,
            self.work_lane_emb,
            self.pc_bit_emb,
            self.pc_pos_emb,
        ):
            nn.init.normal_(emb.weight, mean=0.0, std=0.2)
        nn.init.normal_(self.ctrl_lane_init, mean=0.0, std=0.2)
        nn.init.normal_(self.global_ctrl_init, mean=0.0, std=0.2)
        nn.init.normal_(self.loop_step_emb.weight, mean=0.0, std=0.1)

    def encode_instructions(self, insts: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 4]` raw u32 machine words into `[B, 128, D]` raw instruction bit memory."""
        bsz = insts.shape[0]
        shifts = self._bit_shifts
        lanes = self._lane_ids
        # [B, 4, 32] in {0, 1}
        bits = ((insts.unsqueeze(-1) >> shifts) & 1).long()
        bit_pos_idx = shifts.view(1, 1, NUM_BITS) * 2 + bits  # [B, 4, 32] in 0..63
        e_bitpos = self.inst_bit_pos_norm(self.inst_bit_pos_emb(bit_pos_idx))  # [B, 4, 32, d_bit]
        e_pos = (
            self.inst_pos_norm(self.inst_pos_emb(shifts))
            .view(1, 1, NUM_BITS, -1)
            .expand(bsz, WINDOW_WIDTH, -1, -1)
        )
        e_lane = (
            self.inst_lane_norm(self.inst_lane_emb(lanes))
            .view(1, WINDOW_WIDTH, 1, -1)
            .expand(bsz, -1, NUM_BITS, -1)
        )
        return torch.cat([e_bitpos, e_pos, e_lane], dim=-1).reshape(
            bsz, N_BIT_TOKENS, self.config.d_model
        )

    def _readout(
        self, w: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bsz = w.shape[0]
        h = self.final_norm(w)
        h_bits = h[:, :N_BIT_TOKENS, :].view(bsz, WINDOW_WIDTH, NUM_BITS, self.config.d_model)
        bit_out = self.bit_head(h_bits)  # [B, 4, 32, 2]
        alu_out_logits = bit_out[..., 0]
        mem_wdata_logits = bit_out[..., 1]

        off_c = N_BIT_TOKENS
        h_ctrl = h[:, off_c : off_c + N_CTRL_TOKENS, :].view(
            bsz, WINDOW_WIDTH, CTRL_PER_LANE, self.config.d_model
        )
        c0 = h_ctrl[:, :, 0, :]  # [B, 4, D] -> Hardware bus control signals
        c1 = h_ctrl[:, :, 1, :]  # [B, 4, D] -> Register Scoreboard (training-only aux / probe)
        commit_logits = self.commit_head(c0).squeeze(-1)  # [B, 4]
        rd_we_logits = self.rd_we_head(c0).squeeze(-1)  # [B, 4]
        mem_op_logits = self.mem_op_head(c0)  # [B, 4, 9]
        fwd_rs1_logits = self.fwd_rs1_head(c1)  # [B, 4, 4]
        fwd_rs2_logits = self.fwd_rs2_head(c1)  # [B, 4, 4]

        off_p = off_c + N_CTRL_TOKENS
        h_pc = h[:, off_p : off_p + N_PC_TOKENS, :]  # [B, 32, D]
        next_pc_logits = self.next_pc_head(h_pc).squeeze(-1)  # [B, 32]

        off_g = off_p + N_PC_TOKENS
        halt_logit = self.halt_head(h[:, off_g, :]).squeeze(-1)  # [B]
        return (
            alu_out_logits,
            mem_wdata_logits,
            commit_logits,
            rd_we_logits,
            mem_op_logits,
            next_pc_logits,
            halt_logit,
            fwd_rs1_logits,
            fwd_rs2_logits,
        )

    def forward(
        self,
        pc_base: torch.Tensor,
        insts: torch.Tensor,
        rs1_vals: torch.Tensor,
        rs2_vals: torch.Tensor,
        *,
        targets: dict[str, torch.Tensor] | None = None,
        num_loops: int | None = None,
        return_states: bool = False,
    ) -> LainVW4Output:
        bsz = pc_base.shape[0]
        shifts = self._bit_shifts
        lanes = self._lane_ids
        loops = self.config.num_loops if num_loops is None else num_loops
        if loops > int(self._loop_ids.shape[0]):
            raise ValueError(
                f"num_loops ({loops}) exceeds configured max_loops ({int(self._loop_ids.shape[0])})"
            )

        inst_mem = self.encode_instructions(insts)  # [B, 128, D]
        # Hoist Cross-Attention K/V projection & K-Norm out of the T-loop (12x savings!)
        ca_layer = self.sublayers[0].cross_attn
        assert ca_layer is not None
        precomputed_ca_kv = ca_layer.project_kv(inst_mem, inst_mem)

        # Build 4x32 bit-slice inputs (pc_w, rs1_old, rs2_old)
        pc_lanes = (pc_base.unsqueeze(-1) + self._lane_pc_offs.unsqueeze(0)) & 0xFFFFFFFF  # [B, 4]
        pc_bits = ((pc_lanes.unsqueeze(-1) >> shifts) & 1).long()  # [B, 4, 32]
        r1_bits = ((rs1_vals.unsqueeze(-1) >> shifts) & 1).long()
        r2_bits = ((rs2_vals.unsqueeze(-1) >> shifts) & 1).long()
        bit_state = pc_bits | (r1_bits << 1) | (r2_bits << 2)  # [B, 4, 32] in 0..7

        w_bits = (
            self.bit_state_emb(bit_state)
            + self.work_bit_pos_emb(shifts).view(1, 1, NUM_BITS, -1)
            + self.work_lane_emb(lanes).view(1, WINDOW_WIDTH, 1, -1)
        ).reshape(bsz, N_BIT_TOKENS, self.config.d_model)

        w_ctrl = self.ctrl_lane_init.expand(bsz, -1, -1, -1).reshape(
            bsz, N_CTRL_TOKENS, self.config.d_model
        )
        pc_base_bits = u32_to_bits(pc_base, shifts)  # [B, 32]
        w_pc = self.pc_bit_emb(pc_base_bits) + self.pc_pos_emb(shifts).unsqueeze(0)  # [B, 32, D]
        w_glob = self.global_ctrl_init.expand(bsz, -1, -1)  # [B, 4, D]

        w0 = torch.cat([w_bits, w_ctrl, w_pc, w_glob], dim=1)  # [B, 172, D]
        w = w0
        w0_reinj = self.reinjection_proj(w0) * self.reinjection_gate
        loop_embs = self.loop_step_emb(self._loop_ids[:loops])

        working_states: list[torch.Tensor] | None = [w] if return_states else None
        sa_weights: list[torch.Tensor] | None = [] if return_states else None
        ca_weights: list[torch.Tensor] | None = [] if return_states else None

        aux_loss: torch.Tensor | None = None
        ds_w = self.config.deep_supervision_weight

        for step_idx in range(loops):
            if step_idx > 0:
                w = w + w0_reinj
            w = w + loop_embs[step_idx].view(1, 1, -1)

            for sub_idx, sublayer in enumerate(self.sublayers):
                w, sa_w, ca_w = sublayer(
                    w,
                    inst_mem if sub_idx == 0 else None,
                    precomputed_ca_kv=precomputed_ca_kv if sub_idx == 0 else None,
                    need_weights=return_states,
                )
                if return_states:
                    assert working_states is not None and sa_weights is not None and ca_weights is not None
                    assert sa_w is not None
                    working_states.append(w)
                    sa_weights.append(sa_w)
                    if ca_w is not None:
                        ca_weights.append(ca_w)

            # Optional late-loop supervision at loop T-1 (default 0.0 for 24L 3-hop pipelines)
            if targets is not None and ds_w > 0.0 and loops >= 2 and step_idx == loops - 2:
                ro_prev = self._readout(w)
                aux_loss = self._compute_single_loss(*ro_prev[:7], targets=targets, shifts=shifts)

        ro_final = self._readout(w)
        (
            alu_out_logits,
            mem_wdata_logits,
            commit_logits,
            rd_we_logits,
            mem_op_logits,
            next_pc_logits,
            halt_logit,
            fwd_rs1_logits,
            fwd_rs2_logits,
        ) = ro_final

        loss: torch.Tensor | None = None
        main_loss: torch.Tensor | None = None
        sb_loss: torch.Tensor | None = None
        if targets is not None:
            main_loss = self._compute_single_loss(*ro_final[:7], targets=targets, shifts=shifts)
            loss = main_loss
            if aux_loss is not None:
                loss = loss + ds_w * aux_loss
            sb_w = self.config.scoreboard_loss_weight
            if sb_w > 0.0 and "fwd_rs1" in targets and "fwd_rs2" in targets:
                sb_loss = self._compute_scoreboard_loss(
                    fwd_rs1_logits, fwd_rs2_logits, targets=targets
                )
                loss = loss + sb_w * sb_loss

        return LainVW4Output(
            alu_out_logits=alu_out_logits,
            mem_wdata_logits=mem_wdata_logits,
            commit_logits=commit_logits,
            rd_we_logits=rd_we_logits,
            mem_op_logits=mem_op_logits,
            next_pc_logits=next_pc_logits,
            halt_logit=halt_logit,
            fwd_rs1_logits=fwd_rs1_logits,
            fwd_rs2_logits=fwd_rs2_logits,
            loss=loss,
            main_loss=main_loss,
            aux_loss=aux_loss,
            scoreboard_loss=sb_loss,
            working_states=working_states,
            self_attn_weights=sa_weights,
            cross_attn_weights=ca_weights,
        )

    def _compute_scoreboard_loss(
        self,
        fwd_rs1_logits: torch.Tensor,
        fwd_rs2_logits: torch.Tensor,
        *,
        targets: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Training-only masked cross-entropy on C_{w,1} predicting true RAW forwarding sources."""
        mask = targets["commit"].float()  # [B, 4]
        denom = mask.sum().clamp_min(1.0)
        ce1 = F.cross_entropy(
            fwd_rs1_logits.float().reshape(-1, WINDOW_WIDTH),
            targets["fwd_rs1"].long().reshape(-1),
            reduction="none",
        ).view_as(mask)
        ce2 = F.cross_entropy(
            fwd_rs2_logits.float().reshape(-1, WINDOW_WIDTH),
            targets["fwd_rs2"].long().reshape(-1),
            reduction="none",
        ).view_as(mask)
        return 0.5 * ((ce1 * mask).sum() + (ce2 * mask).sum()) / denom

    def _compute_single_loss(
        self,
        alu_out_logits: torch.Tensor,
        mem_wdata_logits: torch.Tensor,
        commit_logits: torch.Tensor,
        rd_we_logits: torch.Tensor,
        mem_op_logits: torch.Tensor,
        next_pc_logits: torch.Tensor,
        halt_logit: torch.Tensor,
        *,
        targets: dict[str, torch.Tensor],
        shifts: torch.Tensor,
    ) -> torch.Tensor:
        bsz = float(alu_out_logits.shape[0])
        denom_lane_bits = max(bsz * WINDOW_WIDTH * NUM_BITS, 1.0)

        t_alu = ((targets["alu_out"].unsqueeze(-1) >> shifts) & 1).float()  # [B, 4, 32]
        t_mw = ((targets["mem_wdata"].unsqueeze(-1) >> shifts) & 1).float()
        t_pc = u32_to_bits(targets["next_pc"], shifts).float()  # [B, 32]

        m_alu = targets["alu_out_valid"].float().unsqueeze(-1)  # [B, 4, 1]
        alu_bce = F.binary_cross_entropy_with_logits(
            alu_out_logits.float(), t_alu, reduction="none"
        ) * m_alu
        if "op_kinds" in targets:
            opk = targets["op_kinds"]  # [B, 4]
            is_slt = (
                (opk == SLT_OP_KINDS[0])
                | (opk == SLT_OP_KINDS[1])
                | (opk == SLT_OP_KINDS[2])
                | (opk == SLT_OP_KINDS[3])
            )
            alu_bce = alu_bce.clone()
            alu_bce[:, :, 0] = alu_bce[:, :, 0] * torch.where(is_slt, 4.0, 1.0)
        loss_alu = alu_bce.sum() / denom_lane_bits

        m_mw = targets["mem_wdata_valid"].float().unsqueeze(-1)
        loss_mw = (
            F.binary_cross_entropy_with_logits(mem_wdata_logits.float(), t_mw, reduction="none") * m_mw
        ).sum() / denom_lane_bits

        loss_pc = F.binary_cross_entropy_with_logits(next_pc_logits.float(), t_pc)
        loss_commit = F.binary_cross_entropy_with_logits(
            commit_logits.float(), targets["commit"].float()
        )
        loss_rd_we = F.binary_cross_entropy_with_logits(
            rd_we_logits.float(), targets["rd_we"].float()
        )
        loss_mem_op = F.cross_entropy(
            mem_op_logits.float().reshape(-1, NUM_MEM_OPS), targets["mem_op"].long().reshape(-1)
        )
        loss_halt = F.binary_cross_entropy_with_logits(halt_logit.float(), targets["halt"].float())

        return (
            5.5 * loss_alu
            + 4.0 * loss_mw
            + 2.0 * loss_pc
            + 0.5 * loss_commit
            + 0.4 * loss_rd_we
            + 0.5 * loss_mem_op
            + 0.25 * loss_halt
        )

    @torch.no_grad()
    def compute_per_sample_min_margin(
        self, out: LainVW4Output, targets: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Return per-sample worst-case signed margin across all valid output bits/classes, shape [B]."""
        shifts = self._bit_shifts
        inf_val = torch.tensor(1e6, device=out.alu_out_logits.device, dtype=torch.float32)

        def _bin_m(logits: torch.Tensor, bits01: torch.Tensor) -> torch.Tensor:
            return logits.float() * (bits01.float() * 2.0 - 1.0)

        t_alu = (targets["alu_out"].unsqueeze(-1) >> shifts) & 1
        t_mw = (targets["mem_wdata"].unsqueeze(-1) >> shifts) & 1
        t_pc = u32_to_bits(targets["next_pc"], shifts)

        m_alu = torch.where(
            targets["alu_out_valid"].unsqueeze(-1), _bin_m(out.alu_out_logits, t_alu), inf_val
        ).amin(dim=(1, 2))
        m_mw = torch.where(
            targets["mem_wdata_valid"].unsqueeze(-1), _bin_m(out.mem_wdata_logits, t_mw), inf_val
        ).amin(dim=(1, 2))
        m_pc = _bin_m(out.next_pc_logits, t_pc).amin(dim=1)
        m_com = _bin_m(out.commit_logits, targets["commit"]).amin(dim=1)
        m_we = _bin_m(out.rd_we_logits, targets["rd_we"]).amin(dim=1)
        m_halt = _bin_m(out.halt_logit, targets["halt"])

        bsz = out.mem_op_logits.shape[0]
        mop_logits = out.mem_op_logits.float().reshape(-1, NUM_MEM_OPS)
        mop_tgt = targets["mem_op"].long().reshape(-1)
        true_mop = mop_logits.gather(1, mop_tgt.unsqueeze(1)).squeeze(1)
        other_mop = mop_logits.masked_fill(F.one_hot(mop_tgt, NUM_MEM_OPS).bool(), -1e9).amax(dim=1)
        m_mop = (true_mop - other_mop).view(bsz, WINDOW_WIDTH).amin(dim=1)

        return torch.stack([m_alu, m_mw, m_pc, m_com, m_we, m_halt, m_mop], dim=1).amin(dim=1)

    @torch.no_grad()
    def compute_min_signed_margin(
        self, out: LainVW4Output, targets: dict[str, torch.Tensor]
    ) -> float:
        return float(self.compute_per_sample_min_margin(out, targets).amin().item())

    @torch.no_grad()
    def decode_predictions(self, out: LainVW4Output) -> dict[str, torch.Tensor]:
        shifts = self._bit_shifts
        alu_out = ((out.alu_out_logits > 0).long() << shifts).sum(dim=-1)  # [B, 4]
        mem_wdata = ((out.mem_wdata_logits > 0).long() << shifts).sum(dim=-1)  # [B, 4]
        next_pc = bits_to_u32((out.next_pc_logits > 0).long(), shifts)  # [B]
        commit = out.commit_logits > 0  # [B, 4]
        rd_we = out.rd_we_logits > 0  # [B, 4]
        mem_op = out.mem_op_logits.argmax(dim=-1)  # [B, 4]
        halt = out.halt_logit > 0  # [B]
        return {
            "alu_out": alu_out,
            "mem_wdata": mem_wdata,
            "commit": commit,
            "rd_we": rd_we,
            "mem_op": mem_op,
            "next_pc": next_pc,
            "halt": halt,
        }
