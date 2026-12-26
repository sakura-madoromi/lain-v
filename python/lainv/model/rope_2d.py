"""2D Factorized (bit_idx, lane_idx) Rotary Position Embedding & QK-Norm Attention for W=4 Lain-V."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lainv.model.rope import RMSNorm


class RotaryEmbedding2D(nn.Module):
    """Pre-baked zero-sync 2D factorized RoPE for the 172-token W=4 working layout:

      - [0..127]   B_{w, b}  : rotated by (bit = b in 0..31, lane = w in 0..3)
      - [128..135] C_{w,0..1}: bit unrotated (1, 0), lane rotated by w in 0..3
      - [136..167] P_{0..31} : bit rotated by b in 0..31, lane rotated by 4 (distinct global PC lane)
      - [168..171] G_{0..3}  : both bit & lane unrotated (1, 0)

    Uses half of head_dim for bit_idx and half for lane_idx (requires head_dim % 4 == 0).
    """

    def __init__(
        self,
        head_dim: int,
        *,
        window_width: int = 4,
        ctrl_per_lane: int = 2,
        global_ctrl_slots: int = 4,
        bit_base: float = 128.0,
        lane_base: float = 6.0,
    ) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"2D RoPE head_dim must be divisible by 4, got {head_dim}")
        self.head_dim = head_dim
        half_dim = head_dim // 2
        n_pairs = half_dim // 2  # pairs per axis

        inv_freq_bit = 1.0 / (bit_base ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim))
        inv_freq_lane = 1.0 / (lane_base ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim))

        n_bit_tokens = window_width * 32
        n_ctrl_tokens = window_width * ctrl_per_lane
        n_pc_tokens = 32
        total_len = n_bit_tokens + n_ctrl_tokens + n_pc_tokens + global_ctrl_slots
        self.total_len = total_len

        # Identity default (cos=1, sin=0) across all tokens & both axes
        cos_bit = torch.ones((total_len, n_pairs), dtype=torch.float32)
        sin_bit = torch.zeros((total_len, n_pairs), dtype=torch.float32)
        cos_lane = torch.ones((total_len, n_pairs), dtype=torch.float32)
        sin_lane = torch.zeros((total_len, n_pairs), dtype=torch.float32)

        # 1. B_{w, b} at [0 .. W*32 - 1]
        for w in range(window_width):
            for b in range(32):
                idx = w * 32 + b
                fb = float(b) * inv_freq_bit
                fl = float(w) * inv_freq_lane
                cos_bit[idx] = fb.cos()
                sin_bit[idx] = fb.sin()
                cos_lane[idx] = fl.cos()
                sin_lane[idx] = fl.sin()

        # 2. C_{w, c} at [W*32 .. W*32 + W*ctrl_per_lane - 1] -> bit identity, lane = w
        off_c = n_bit_tokens
        for w in range(window_width):
            fl = float(w) * inv_freq_lane
            cl, sl = fl.cos(), fl.sin()
            for c in range(ctrl_per_lane):
                idx = off_c + w * ctrl_per_lane + c
                cos_lane[idx] = cl
                sin_lane[idx] = sl

        # 3. P_{0..31} at [off_c + n_ctrl .. +32] -> bit = b, lane = window_width (4)
        off_p = off_c + n_ctrl_tokens
        fl_pc = float(window_width) * inv_freq_lane
        cl_pc, sl_pc = fl_pc.cos(), fl_pc.sin()
        for b in range(32):
            idx = off_p + b
            fb = float(b) * inv_freq_bit
            cos_bit[idx] = fb.cos()
            sin_bit[idx] = fb.sin()
            cos_lane[idx] = cl_pc
            sin_lane[idx] = sl_pc

        # 4. G_{0..3} remain exact identity (1, 0) on both axes
        cos_full = torch.cat([cos_bit, cos_lane], dim=-1).unsqueeze(0).unsqueeze(0)  # [1, 1, L, D/2]
        sin_full = torch.cat([sin_bit, sin_lane], dim=-1).unsqueeze(0).unsqueeze(0)
        self.register_buffer("_cos", cos_full, persistent=False)
        self.register_buffer("_sin", sin_full, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pre-baked 2D RoPE across all `total_len` tokens with zero sync/cat overhead."""
        if x.shape[2] != self.total_len:
            raise ValueError(f"Expected sequence length {self.total_len}, got {x.shape[2]}")
        orig_dtype = x.dtype
        xf = x.float()
        x_even = xf[..., 0::2]
        x_odd = xf[..., 1::2]
        out_even = x_even * self._cos - x_odd * self._sin
        out_odd = x_even * self._sin + x_odd * self._cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(orig_dtype)


class MultiheadAttention2D(nn.Module):
    """QK-Norm Multihead Attention supporting optional 2D RoPE and hoisted KV projection."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        rope_2d: RotaryEmbedding2D | None = None,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.rope_2d = rope_2d

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            self.log_head_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), math.log(1.5)))
        else:
            self.q_norm = None
            self.k_norm = None
            self.log_head_scale = None

    def project_kv(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, l_k, _ = key.shape
        k = self.k_proj(key).view(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)
        if self.k_norm is not None:
            k = self.k_norm(k)
        if self.rope_2d is not None:
            k = self.rope_2d(k)
        return k, v

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        *,
        precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, l_q, _ = query.shape
        q = self.q_proj(query).view(bsz, l_q, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None and self.log_head_scale is not None:
            q = self.q_norm(q)
            head_mult = self.log_head_scale.clamp(-2.0, math.log(8.0)).exp().to(q.dtype)
            q = q * head_mult
        if self.rope_2d is not None:
            q = self.rope_2d(q)

        if precomputed_kv is not None:
            k, v = precomputed_kv
        else:
            assert key is not None and value is not None
            k, v = self.project_kv(key, value)

        if not need_weights:
            drop_p = self.dropout if self.training else 0.0
            ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=False)
            out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.d_model)
            return self.out_proj(out), None

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        weights = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(weights, v)
        out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.d_model)
        return self.out_proj(out), weights.float()
