from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear
from .mod_moe import VectorizedBitMoE
from .ssm_kernel import ssm_scan

__all__ = [
    "HybridBlock",
    "HybridBlockConfig",
    "LinearSSMBlock",
    "MultiHeadLatentAttention",
    "SparseSlidingWindowMLA",
    "VectorizedBitMoE",
]


@dataclass
class HybridBlockConfig:
    hidden_dim: int
    sliding_window: int = 512
    latent_dim: int = 128
    num_heads: int = 12
    use_bitlinear: bool = True
    weight_bits: float = 1.58
    act_bits: int = 8
    dropout: float = 0.0
    eps: float = 1e-5
    hidden_size: Optional[int] = None
    kv_latent_dim: Optional[int] = None

    def __post_init__(self) -> None:
        if self.hidden_size is not None:
            self.hidden_dim = int(self.hidden_size)
        if self.kv_latent_dim is not None:
            self.latent_dim = int(self.kv_latent_dim)


def _make_proj(in_dim: int, out_dim: int, cfg: HybridBlockConfig, bias: bool = False) -> nn.Module:
    if cfg.use_bitlinear:
        return BitLinear(
            in_dim,
            out_dim,
            bias=bias,
            weight_bits=cfg.weight_bits,
            act_bits=cfg.act_bits,
            eps=cfg.eps,
        )
    return nn.Linear(in_dim, out_dim, bias=bias)


class LinearSSMBlock(nn.Module):
    """Diagonal selective SSM. The scan is parallel/chunked; decode passes ``state``."""

    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__()
        d = config.hidden_dim
        self.norm = nn.RMSNorm(d)
        self.in_proj = _make_proj(d, d * 2, config)
        self.dt_proj = _make_proj(d, d, config, bias=True)
        self.b_proj = _make_proj(d, d, config)
        self.c_proj = _make_proj(d, d, config)
        self.out_proj = _make_proj(d, d, config)
        self.dropout = nn.Dropout(config.dropout)
        self.log_decay = nn.Parameter(torch.full((d,), -1.5))
        self.d_skip = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None, use_cache: bool = False):
        h_in = self.norm(x)
        u, gate = self.in_proj(h_in).chunk(2, dim=-1)
        u = F.silu(u)
        dt = F.softplus(self.dt_proj(h_in))
        b_vec = self.b_proj(h_in)
        c_vec = self.c_proj(h_in)
        decay_base = -F.softplus(self.log_decay).view(1, 1, -1)
        alpha = torch.exp(decay_base * dt).float()
        bu = (b_vec * u).float()
        state_f = None if state is None else state.float()
        hidden = ssm_scan(alpha, bu, state_f)
        y = c_vec.float() * hidden + self.d_skip.float().view(1, 1, -1) * u.float()
        y = y.to(dtype=x.dtype) * F.silu(gate)
        out = x + self.out_proj(self.dropout(y))
        if use_cache or state is not None:
            return out, hidden[:, -1].detach()
        return out


class MultiHeadLatentAttention(nn.Module):
    """Sliding-window MLA. SDPA never builds a full T×T mask.

    KV is the low-rank latent, trimmed to ``sliding_window``, so decode attention
    is O(window) rather than O(sequence).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_latent_dim: int,
        dropout: float = 0.0,
        sliding_window: Optional[int] = None,
        use_bitlinear: bool = False,
        weight_bits: float = 1.58,
        act_bits: int = 8,
        eps: float = 1e-5,
        use_input_norm: bool = True,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.kv_latent_dim = kv_latent_dim
        self.sliding_window = sliding_window if sliding_window is not None else 10**9
        self.dropout_p = dropout
        self.norm = nn.RMSNorm(hidden_size) if use_input_norm else nn.Identity()
        cfg = HybridBlockConfig(
            hidden_dim=hidden_size,
            latent_dim=kv_latent_dim,
            num_heads=num_heads,
            use_bitlinear=use_bitlinear,
            weight_bits=weight_bits,
            act_bits=act_bits,
            eps=eps,
            dropout=dropout,
        )
        self.q_proj = _make_proj(hidden_size, hidden_size, cfg)
        self.kv_down = _make_proj(hidden_size, kv_latent_dim, cfg)
        self.k_up = _make_proj(kv_latent_dim, hidden_size, cfg)
        self.v_up = _make_proj(kv_latent_dim, hidden_size, cfg)
        self.o_proj = _make_proj(hidden_size, hidden_size, cfg)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, t: torch.Tensor, batch: int, length: int) -> torch.Tensor:
        return t.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_pos0: int, k_pos0: int) -> torch.Tensor:
        qlen = q.shape[-2]
        klen = k.shape[-2]
        window = self.sliding_window
        dropout = self.dropout_p if self.training else 0.0
        full_causal = k_pos0 == 0 and q_pos0 == 0 and qlen == klen and window >= qlen
        if full_causal:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
        q_abs = q_pos0 + torch.arange(qlen, device=q.device).view(-1, 1)
        k_abs = k_pos0 + torch.arange(klen, device=q.device).view(1, -1)
        allowed = (k_abs <= q_abs) & ((q_abs - k_abs) < window) | (q_abs == k_abs)
        mask = torch.zeros(qlen, klen, device=q.device, dtype=q.dtype)
        mask = mask.masked_fill(~allowed, float("-inf"))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout, is_causal=False)

    def forward(self, x: torch.Tensor, kv_cache: Optional[torch.Tensor] = None, use_cache: bool = False):
        batch, qlen, dim = x.shape
        h = self.norm(x)
        q = self._shape(self.q_proj(h), batch, qlen)
        c_new = self.kv_down(h)
        if kv_cache is not None and kv_cache.numel() > 0:
            c_all = torch.cat((kv_cache, c_new), dim=1)
        else:
            c_all = c_new
        hist = c_all.shape[1] - qlen
        k0 = 0 if self.sliding_window >= 10**8 else max(0, hist - self.sliding_window + 1)
        c_slice = c_all[:, k0:]
        k = self._shape(self.k_up(c_slice), batch, c_slice.shape[1])
        v = self._shape(self.v_up(c_slice), batch, c_slice.shape[1])
        attn = self._attend(q, k, v, q_pos0=hist, k_pos0=k0)
        merged = attn.transpose(1, 2).contiguous().view(batch, qlen, dim)
        out = x + self.o_proj(self.dropout(merged))
        if use_cache or kv_cache is not None:
            if self.sliding_window < 10**8 and c_all.shape[1] > self.sliding_window:
                stored = c_all[:, -self.sliding_window :].detach()
            else:
                stored = c_all.detach()
            return out, stored
        return out


class SparseSlidingWindowMLA(MultiHeadLatentAttention):
    """0.3.0 name. Constructed from `HybridBlockConfig`."""

    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__(
            hidden_size=config.hidden_dim,
            num_heads=config.num_heads,
            kv_latent_dim=config.latent_dim,
            dropout=config.dropout,
            sliding_window=config.sliding_window,
            use_bitlinear=config.use_bitlinear,
            weight_bits=config.weight_bits,
            act_bits=config.act_bits,
            eps=config.eps,
            use_input_norm=True,
        )


class HybridBlock(nn.Module):
    """One backbone block: SSM, or sliding-window MLA when ``use_attention`` is set."""

    def __init__(self, config: HybridBlockConfig, use_attention: bool = False) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.core: nn.Module = SparseSlidingWindowMLA(config) if use_attention else LinearSSMBlock(config)

    def forward(self, x: torch.Tensor, cache: Optional[torch.Tensor] = None, use_cache: bool = False):
        want = use_cache or cache is not None
        if self.use_attention:
            return self.core(x, kv_cache=cache, use_cache=want)
        return self.core(x, state=cache, use_cache=want)
