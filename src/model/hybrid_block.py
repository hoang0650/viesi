from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear


@dataclass
class HybridBlockConfig:
    hidden_dim: int
    sliding_window: int = 512
    latent_dim: int = 128
    num_heads: int = 12
    use_bitlinear: bool = True
    dropout: float = 0.0


def _make_proj(in_dim: int, out_dim: int, use_bitlinear: bool, bias: bool = False) -> nn.Module:
    if use_bitlinear:
        return BitLinear(in_dim, out_dim, bias=bias)
    return nn.Linear(in_dim, out_dim, bias=bias)


class LinearSSMBlock(nn.Module):
    """Mamba-2 / selective linear State Space Model block with O(N) sequence scan."""

    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__()
        d = config.hidden_dim
        self.norm = nn.RMSNorm(d)
        self.in_proj = _make_proj(d, d * 2, config.use_bitlinear)
        self.dt_proj = _make_proj(d, d, config.use_bitlinear, bias=True)
        self.b_proj = _make_proj(d, d, config.use_bitlinear)
        self.c_proj = _make_proj(d, d, config.use_bitlinear)
        self.out_proj = _make_proj(d, d, config.use_bitlinear)
        self.dropout = nn.Dropout(config.dropout)

        # Negative log decay parameter A < 0 for stability
        self.log_decay = nn.Parameter(torch.full((d,), -1.5))
        self.d_skip = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        bsz, seq_len, dim = x.shape
        h_in = self.norm(x)
        u, gate = self.in_proj(h_in).chunk(2, dim=-1)
        u = F.silu(u)

        dt = F.softplus(self.dt_proj(h_in))  # [B, T, D]
        b_vec = self.b_proj(h_in)  # [B, T, D]
        c_vec = self.c_proj(h_in)  # [B, T, D]

        decay_base = -F.softplus(self.log_decay).view(1, 1, dim)  # < 0
        alpha = torch.exp(decay_base * dt)  # [B, T, D] in (0, 1)
        bu = b_vec * u  # [B, T, D]

        # Sequential recurrence along T (clean, deterministic reference implementation)
        state = torch.zeros((bsz, dim), device=x.device, dtype=torch.float32)
        ys = []
        alpha_f = alpha.float()
        bu_f = bu.float()
        c_f = c_vec.float()
        u_f = u.float()
        d_skip_f = self.d_skip.float().view(1, dim)

        for t in range(seq_len):
            state = alpha_f[:, t, :] * state + bu_f[:, t, :]
            y_t = c_f[:, t, :] * state + d_skip_f * u_f[:, t, :]
            ys.append(y_t)

        y = torch.stack(ys, dim=1).to(dtype=x.dtype)
        y = y * F.silu(gate)
        out = self.out_proj(self.dropout(y))
        return x + out


class SparseSlidingWindowMLA(nn.Module):
    """Sliding window causal attention with Multi-head Latent Attention (MLA) KV compression."""

    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__()
        d = config.hidden_dim
        if d % config.num_heads != 0:
            raise ValueError(f"hidden_dim ({d}) must be divisible by num_heads ({config.num_heads})")

        self.num_heads = config.num_heads
        self.head_dim = d // config.num_heads
        self.sliding_window = config.sliding_window
        self.latent_dim = config.latent_dim

        self.norm = nn.RMSNorm(d)
        self.q_proj = _make_proj(d, d, config.use_bitlinear)
        # Compress KV into low-rank latent vector c_kv
        self.kv_down_proj = _make_proj(d, config.latent_dim, config.use_bitlinear)
        self.k_up_proj = _make_proj(config.latent_dim, d, config.use_bitlinear)
        self.v_up_proj = _make_proj(config.latent_dim, d, config.use_bitlinear)
        self.out_proj = _make_proj(d, d, config.use_bitlinear)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        bsz, seq_len, dim = x.shape
        h = self.norm(x)

        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        c_kv = self.kv_down_proj(h)  # [B, T, latent_dim]
        k = self.k_up_proj(c_kv).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_up_proj(c_kv).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Build causal sliding-window mask: allow j <= i and i - j < sliding_window
        idx = torch.arange(seq_len, device=x.device)
        row = idx.unsqueeze(1)
        col = idx.unsqueeze(0)
        allowed = (col <= row) & ((row - col) < self.sliding_window)
        # Ensure at least diagonal is allowed
        allowed = allowed | (row == col)

        attn_mask = torch.zeros((seq_len, seq_len), device=x.device, dtype=q.dtype)
        attn_mask = attn_mask.masked_fill(~allowed, float("-inf"))

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask.unsqueeze(0).unsqueeze(0),
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return x + self.out_proj(self.dropout(merged))


class HybridBlock(nn.Module):
    """Single VIESI backbone block: either Linear SSM or Sparse Sliding Window MLA."""

    def __init__(self, config: HybridBlockConfig, use_attention: bool = False) -> None:
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.core: nn.Module = SparseSlidingWindowMLA(config)
        else:
            self.core = LinearSSMBlock(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x)
