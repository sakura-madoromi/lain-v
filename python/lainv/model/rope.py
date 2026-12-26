"""1D Rotary Position Embedding (RoPE) with QK-Norm, identity-padded partial rotation, and Triton SDPA."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Cached 1D RoPE with identity-padded partial rotation (zero `torch.cat`, zero GPU->CPU sync).

    For partial rotation (`prefix_len < total_len`, e.g. B_0..B_31 rotated and C_0..C_3 unrotated),
    positions >= `prefix_len` use exact identity `(cos=1, sin=0)` so all tokens run in one fused pass.
    """

    def __init__(self, dim: int, base: float = 128.0, max_cached_len: int = 64) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE dimension must be even, got {dim}")
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        pos = torch.arange(max_cached_len, dtype=torch.float32)
        freqs = pos.unsqueeze(-1) * inv_freq
        cos_full = freqs.cos().unsqueeze(0).unsqueeze(0)  # [1, 1, max_len, D/2]
        sin_full = freqs.sin().unsqueeze(0).unsqueeze(0)
        self.register_buffer("_cos_cache", cos_full, persistent=False)
        self.register_buffer("_sin_cache", sin_full, persistent=False)

        # Pre-baked exact identity-padded cache for Stage 1 (36, 32) and MDU (34, 32)
        cos_36_32 = torch.ones((1, 1, 36, dim // 2), dtype=torch.float32)
        sin_36_32 = torch.zeros((1, 1, 36, dim // 2), dtype=torch.float32)
        cos_36_32[:, :, :32, :] = cos_full[:, :, :32, :]
        sin_36_32[:, :, :32, :] = sin_full[:, :, :32, :]
        self.register_buffer("_cos_36_32", cos_36_32, persistent=False)
        self.register_buffer("_sin_36_32", sin_36_32, persistent=False)

        cos_34_32 = torch.ones((1, 1, 34, dim // 2), dtype=torch.float32)
        sin_34_32 = torch.zeros((1, 1, 34, dim // 2), dtype=torch.float32)
        cos_34_32[:, :, :32, :] = cos_full[:, :, :32, :]
        sin_34_32[:, :, :32, :] = sin_full[:, :, :32, :]
        self.register_buffer("_cos_34_32", cos_34_32, persistent=False)
        self.register_buffer("_sin_34_32", sin_34_32, persistent=False)

    def _get_cos_sin(
        self,
        *,
        l_total: int,
        prefix_len: int | None,
        positions: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        if prefix_len is not None:
            if prefix_len > l_total:
                raise ValueError(f"RoPE rotation length ({prefix_len}) exceeds sequence length ({l_total})")
            # Hot zero-allocation paths for Stage 1 (36, 32) and MDU (34, 32)
            if l_total == 36 and prefix_len == 32:
                return self._cos_36_32, self._sin_36_32, 36
            if l_total == 34 and prefix_len == 32:
                return self._cos_34_32, self._sin_34_32, 34
            if prefix_len == l_total and l_total <= self._cos_cache.shape[2]:
                return self._cos_cache[:, :, :l_total, :], self._sin_cache[:, :, :l_total, :], l_total
            # General partial or extended prefix: build identity-padded [1, 1, l_total, D/2]
            pos = torch.arange(prefix_len, device=device, dtype=torch.float32)
            freqs = pos.unsqueeze(-1) * self.inv_freq
            cos = torch.ones((1, 1, l_total, self.dim // 2), device=device, dtype=torch.float32)
            sin = torch.zeros((1, 1, l_total, self.dim // 2), device=device, dtype=torch.float32)
            cos[:, :, :prefix_len, :] = freqs.cos().unsqueeze(0).unsqueeze(0)
            sin[:, :, :prefix_len, :] = freqs.sin().unsqueeze(0).unsqueeze(0)
            return cos, sin, l_total

        assert positions is not None
        l_rot = int(positions.shape[0])
        if l_rot > l_total:
            raise ValueError(f"RoPE rotation length ({l_rot}) exceeds sequence length ({l_total})")
        pos = positions.to(device=device, dtype=torch.float32)
        freqs = pos.unsqueeze(-1) * self.inv_freq
        if l_rot == l_total:
            return freqs.cos().unsqueeze(0).unsqueeze(0), freqs.sin().unsqueeze(0).unsqueeze(0), l_total
        cos = torch.ones((1, 1, l_total, self.dim // 2), device=device, dtype=torch.float32)
        sin = torch.zeros((1, 1, l_total, self.dim // 2), device=device, dtype=torch.float32)
        cos[:, :, :l_rot, :] = freqs.cos().unsqueeze(0).unsqueeze(0)
        sin[:, :, :l_rot, :] = freqs.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin, l_total

    def forward(
        self,
        x: torch.Tensor,
        *,
        prefix_len: int | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply 1D RoPE across all `l_total` tokens using identity `(1, 0)` on unrotated tail."""
        orig_dtype = x.dtype
        l_total = x.shape[2]
        cos, sin, _ = self._get_cos_sin(
            l_total=l_total, prefix_len=prefix_len, positions=positions, device=x.device
        )
        xf = x.float()
        x_even = xf[..., 0::2]
        x_odd = xf[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2).to(orig_dtype)


class RoPEMultiheadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        rope_base: float = 128.0,
        use_rope: bool = True,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qk_norm = qk_norm

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.rope = RotaryEmbedding(self.head_dim, base=rope_base) if use_rope else None
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
            # Learnable per-head sharpness multiplier (log-clamped in [-2, ln(8)])
            self.log_head_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), math.log(1.5)))
        else:
            self.q_norm = None
            self.k_norm = None
            self.log_head_scale = None

    def project_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        k_prefix_len: int | None = None,
        k_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project, normalize, and optionally RoPE-rotate `(K, V)` once (hoisted out of loops)."""
        bsz, l_k, _ = key.shape
        k = self.k_proj(key).view(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)
        if self.k_norm is not None:
            k = self.k_norm(k)
        if self.rope is not None and (k_prefix_len is not None or k_positions is not None):
            k = self.rope(k, prefix_len=k_prefix_len, positions=k_positions)
        return k, v

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        *,
        precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        q_prefix_len: int | None = None,
        k_prefix_len: int | None = None,
        q_positions: torch.Tensor | None = None,
        k_positions: torch.Tensor | None = None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, l_q, _ = query.shape

        q = self.q_proj(query).view(bsz, l_q, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None and self.log_head_scale is not None:
            q = self.q_norm(q)
            head_mult = self.log_head_scale.clamp(-2.0, math.log(8.0)).exp().to(q.dtype)
            q = q * head_mult

        if self.rope is not None and (q_prefix_len is not None or q_positions is not None):
            q = self.rope(q, prefix_len=q_prefix_len, positions=q_positions)

        if precomputed_kv is not None:
            k, v = precomputed_kv
        else:
            assert key is not None and value is not None
            k, v = self.project_kv(key, value, k_prefix_len=k_prefix_len, k_positions=k_positions)

        if not need_weights:
            drop_p = self.dropout if self.training else 0.0
            ctx = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=False)
            out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.d_model)
            return self.out_proj(out), None

        # Always compute interpretability attention logits in FP32 to prevent FP16 overflow
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
        weights = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.matmul(weights, v)
        out = ctx.transpose(1, 2).contiguous().view(bsz, l_q, self.d_model)
        return self.out_proj(out), weights.float()
