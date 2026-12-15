from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear
from .mamba2_block import AttnRing, Mamba2Block, fused_rms_norm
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
    quantize_activations: bool = True
    ssm_impl: str = "diagonal"
    d_state: int = 64
    d_conv: int = 4
    expand: int = 2
    headdim: int = 64
    static_kv_cache: bool = False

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
            quantize_activations=cfg.quantize_activations,
        )
    return nn.Linear(in_dim, out_dim, bias=bias)


class LinearSSMBlock(nn.Module):
    """Diagonal selective SSM. The scan is parallel/chunked; decode passes ``state``."""

    def __init__(self, config: HybridBlockConfig) -> None:
        super().__init__()
        d = config.hidden_dim
        self.norm = nn.RMSNorm(d, eps=1e-6)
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


def _blocked_sliding(q, k, v, window, q_pos0, k_pos0, dropout, block=256):
    """Sliding-window SDPA in blocks so the mask is O(block * window), never O(L^2)."""
    out = torch.empty_like(q)
    qlen = q.shape[-2]
    for start in range(0, qlen, block):
        end = min(start + block, qlen)
        q_abs0 = q_pos0 + start
        k_begin = max(0, (q_abs0 - window + 1) - k_pos0)
        k_end = min(k.shape[-2], (q_pos0 + end) - k_pos0)
        q_b = q[:, :, start:end]
        k_b = k[:, :, k_begin:k_end]
        v_b = v[:, :, k_begin:k_end]
        qb = end - start
        kb = k_end - k_begin
        q_abs = q_abs0 + torch.arange(qb, device=q.device).view(-1, 1)
        k_abs = k_pos0 + k_begin + torch.arange(kb, device=q.device).view(1, -1)
        allowed = (k_abs <= q_abs) & ((q_abs - k_abs) < window) | (q_abs == k_abs)
        mask = torch.zeros(qb, kb, device=q.device, dtype=q.dtype)
        mask = mask.masked_fill(~allowed, float("-inf"))
        out[:, :, start:end] = F.scaled_dot_product_attention(
            q_b, k_b, v_b, attn_mask=mask, dropout_p=dropout, is_causal=False
        )
    return out


def _flash_sliding(q, k, v, window, dropout):
    try:
        from flash_attn import flash_attn_func
    except Exception:
        return None
    try:
        # ``window - 1`` tokens to the left. Unlimited only for a non-sliding mask.
        # Lengths may differ: flash aligns a causal mask to the bottom right, which
        # is the KV-prefix case (queries are the suffix of the keys).
        left = -1 if window >= 10**8 else max(int(window) - 1, 0)
        out = flash_attn_func(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=dropout,
            causal=True,
            window_size=(left, 0),
        )
        return out.transpose(1, 2)
    except Exception:
        return None


def _flex_sliding(q, k, v, window):
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except Exception:
        return None
    try:
        _b, _h, length, _d = q.shape

        def mask_mod(batch, head, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)

        block = create_block_mask(mask_mod, None, None, length, length, device=q.device)
        return flex_attention(q, k, v, block_mask=block)
    except Exception:
        return None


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
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6) if use_input_norm else nn.Identity()
        self.zeta_rope = False
        self.rope_cos = None
        self.rope_sin = None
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
        self.q_kv = _make_proj(hidden_size, hidden_size + kv_latent_dim, cfg)
        self.k_up = _make_proj(kv_latent_dim, hidden_size, cfg)
        self.v_up = _make_proj(kv_latent_dim, hidden_size, cfg)
        self.o_proj = _make_proj(hidden_size, hidden_size, cfg)
        self.dropout = nn.Dropout(dropout)
        self.static_kv_cache = False

    def _q_and_latent(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.q_kv(hidden)
        query, latent = fused.split((self.hidden_size, self.kv_latent_dim), dim=-1)
        return query, latent

    def _grow_zeta_rope(self, q_pos: torch.Tensor, k_pos: torch.Tensor, ref: torch.Tensor) -> None:
        """Extend ``rope_cos`` / ``rope_sin`` to cover the positions this call uses.

        Eager only. A ``.item()`` here would break the compiled one-token path; that path
        uses the table the eager prefill already grew.
        """
        positions = torch.cat((q_pos.reshape(-1), k_pos.reshape(-1)))
        if positions.numel() == 0:
            return
        need = int(positions.detach().max().clamp_min(0).item()) + 1
        device = ref.device
        have = 0 if self.rope_cos is None else int(self.rope_cos.shape[0])
        wrong_device = self.rope_cos is not None and self.rope_cos.device != device
        if have >= need and not wrong_device:
            return
        if have == 0 or wrong_device:
            new_len = max(need, 1)
        else:
            new_len = have
            while new_len < need:
                new_len *= 2
        dtype = self.rope_cos.dtype if self.rope_cos is not None else torch.float32
        from ..reasoning.riemann_priors import zeta_rope_tables

        cos, sin = zeta_rope_tables(self.head_dim, new_len, device=device, dtype=dtype)
        self.rope_cos = cos
        self.rope_sin = sin

    def _maybe_rope(self, q: torch.Tensor, k: torch.Tensor, q_pos: torch.Tensor, k_pos: torch.Tensor):
        if not self.zeta_rope:
            return q, k
        if not torch.compiler.is_compiling():
            self._grow_zeta_rope(q_pos, k_pos, q)
        if self.rope_cos is None or self.rope_sin is None:
            return q, k
        cos_q = self.rope_cos.index_select(0, q_pos.reshape(-1).clamp(min=0))
        sin_q = self.rope_sin.index_select(0, q_pos.reshape(-1).clamp(min=0))
        cos_k = self.rope_cos.index_select(0, k_pos.reshape(-1).clamp(min=0))
        sin_k = self.rope_sin.index_select(0, k_pos.reshape(-1).clamp(min=0))
        from ..reasoning.riemann_priors import apply_rope

        return apply_rope(q, cos_q, sin_q), apply_rope(k, cos_k, sin_k)

    def _shape(self, t: torch.Tensor, batch: int, length: int) -> torch.Tensor:
        return t.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_pos0: int, k_pos0: int) -> torch.Tensor:
        qlen = q.shape[-2]
        klen = k.shape[-2]
        window = self.sliding_window
        dropout = self.dropout_p if self.training else 0.0
        end_aligned = (k_pos0 + klen) == (q_pos0 + qlen)
        if q.is_cuda and end_aligned:
            flashed = _flash_sliding(q, k, v, window, dropout)
            if flashed is not None:
                return flashed
            if qlen == klen and q_pos0 == k_pos0:
                flexed = _flex_sliding(q, k, v, window)
                if flexed is not None:
                    return flexed
        full_causal = k_pos0 == 0 and q_pos0 == 0 and qlen == klen and window >= qlen
        if full_causal:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
        if qlen > 512 and window < qlen:
            return _blocked_sliding(q, k, v, window, q_pos0, k_pos0, dropout)
        q_abs = q_pos0 + torch.arange(qlen, device=q.device).view(-1, 1)
        k_abs = k_pos0 + torch.arange(klen, device=q.device).view(1, -1)
        allowed = (k_abs <= q_abs) & ((q_abs - k_abs) < window) | (q_abs == k_abs)
        mask = torch.zeros(qlen, klen, device=q.device, dtype=q.dtype)
        mask = mask.masked_fill(~allowed, float("-inf"))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout, is_causal=False)

    def forward(self, x: torch.Tensor, kv_cache=None, use_cache: bool = False):
        if isinstance(kv_cache, AttnRing) or (use_cache and kv_cache is None and self.static_kv_cache):
            return self._forward_ring(x, kv_cache if isinstance(kv_cache, AttnRing) else None, use_cache)
        batch, qlen, dim = x.shape
        h = fused_rms_norm(x, self.norm) if isinstance(self.norm, nn.RMSNorm) else self.norm(x)
        q_lin, c_new = self._q_and_latent(h)
        q = self._shape(q_lin, batch, qlen)
        if kv_cache is not None and kv_cache.numel() > 0:
            c_all = torch.cat((kv_cache, c_new), dim=1)
        else:
            c_all = c_new
        hist = c_all.shape[1] - qlen
        k0 = 0 if self.sliding_window >= 10**8 else max(0, hist - self.sliding_window + 1)
        c_slice = c_all[:, k0:]
        k = self._shape(self.k_up(c_slice), batch, c_slice.shape[1])
        v = self._shape(self.v_up(c_slice), batch, c_slice.shape[1])
        if self.zeta_rope:
            q_pos = torch.arange(qlen, device=q.device) + hist
            k_pos = torch.arange(k.shape[-2], device=q.device) + k0
            q, k = self._maybe_rope(q, k, q_pos, k_pos)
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

    def _ordered_history(self, ring: AttnRing) -> torch.Tensor:
        valid = ring.valid_pos >= 0
        count = int(valid.sum())
        if count <= 0:
            return ring.latent[:, :0]
        order = torch.argsort(ring.valid_pos)
        return ring.latent.index_select(1, order[-count:])

    def _ring_step(self, x: torch.Tensor, q: torch.Tensor, c_new: torch.Tensor, ring: AttnRing) -> torch.Tensor:
        """One token. Positions are tensors; nothing here reads a Python length."""
        window = ring.latent.shape[1]
        slot = ring.cache_pos.remainder(window)
        ring.latent.index_copy_(1, slot, c_new)
        ring.valid_pos.index_copy_(0, slot, ring.cache_pos)
        k = self._shape(self.k_up(ring.latent), x.shape[0], window)
        v = self._shape(self.v_up(ring.latent), x.shape[0], window)
        if self.zeta_rope:
            q, k = self._maybe_rope(q, k, ring.cache_pos, ring.valid_pos.clamp(min=0))
        allow = (ring.valid_pos >= 0) & (ring.valid_pos <= ring.cache_pos) & ((ring.cache_pos - ring.valid_pos) < window)
        blocked = ~allow.view(1, 1, 1, window)
        if ring.attn_mask.dtype != q.dtype or ring.attn_mask.device != q.device:
            ring.attn_mask = torch.zeros(1, 1, 1, window, device=q.device, dtype=q.dtype)
        ring.attn_mask.zero_()
        ring.attn_mask.masked_fill_(blocked, float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=ring.attn_mask, dropout_p=0.0, is_causal=False)
        merged = attn.transpose(1, 2).contiguous().view(x.shape[0], 1, x.shape[-1])
        ring.cache_pos.add_(1)
        return x + self.o_proj(self.dropout(merged))

    def _forward_ring(self, x: torch.Tensor, ring: Optional[AttnRing], use_cache: bool):
        batch, qlen, dim = x.shape
        h = fused_rms_norm(x, self.norm) if isinstance(self.norm, nn.RMSNorm) else self.norm(x)
        q_lin, c_new = self._q_and_latent(h)
        q = self._shape(q_lin, batch, qlen)
        if ring is None:
            ring = AttnRing.allocate(batch, self.sliding_window, self.kv_latent_dim, x.device, c_new.dtype)
        if qlen == 1:
            out = self._ring_step(x, q, c_new.detach(), ring)
            if use_cache:
                return out, ring
            return out
        hist = self._ordered_history(ring)
        if hist.numel() == 0:
            c_all = c_new
            hist_len = 0
        else:
            c_all = torch.cat((hist, c_new), dim=1)
            hist_len = hist.shape[1]
        k = self._shape(self.k_up(c_all), batch, c_all.shape[1])
        v = self._shape(self.v_up(c_all), batch, c_all.shape[1])
        if self.zeta_rope:
            start = int(ring.cache_pos[0])
            q_pos = torch.arange(qlen, device=q.device) + start
            k_pos = torch.arange(k.shape[-2], device=q.device) + (start - hist_len)
            q, k = self._maybe_rope(q, k, q_pos, k_pos)
        attn = self._attend(q, k, v, q_pos0=hist_len, k_pos0=0)
        merged = attn.transpose(1, 2).contiguous().view(batch, qlen, dim)
        out = x + self.o_proj(self.dropout(merged))
        end_pos = int(ring.cache_pos[0]) + qlen
        ring.repack_tail(c_all.detach(), end_pos)
        if use_cache or ring is not None:
            return out, ring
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
    """One backbone block: diagonal SSM, Mamba-2, or sliding-window MLA."""

    def __init__(self, config: HybridBlockConfig, use_attention: bool = False) -> None:
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.core: nn.Module = SparseSlidingWindowMLA(config)
            self.core.static_kv_cache = config.static_kv_cache
        elif config.ssm_impl == "mamba2":
            self.core = Mamba2Block(
                d_model=config.hidden_dim,
                d_state=config.d_state,
                d_conv=config.d_conv,
                expand=config.expand,
                headdim=config.headdim,
                use_bitlinear=config.use_bitlinear,
                weight_bits=config.weight_bits,
                act_bits=config.act_bits,
                eps=config.eps,
                quantize_activations=config.quantize_activations,
                dropout=config.dropout,
            )
        else:
            self.core = LinearSSMBlock(config)

    def forward(self, x: torch.Tensor, cache: Optional[torch.Tensor] = None, use_cache: bool = False):
        want = use_cache or cache is not None
        if self.use_attention:
            return self.core(x, kv_cache=cache, use_cache=want)
        return self.core(x, state=cache, use_cache=want)
