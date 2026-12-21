from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear
from .attention_cache import AttnRing
from .mamba2_block import Mamba2Block, fused_rms_norm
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


def _blocked_sliding(q, k, v, window, q_pos0, k_pos0, dropout, block=256, key_valid=None):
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
        if key_valid is not None:
            allowed = allowed & key_valid[k_begin:k_end]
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

    Static inference caches projected keys and values, so decode attention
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
        self.use_global_mla = False
        self.global_kv_dtype = "native"
        self.global_retrieval_heads = 0
        self.global_retrieval_scale = 1.0
        self.rotary = None
        self.spectral_rope = None
        self.q_norm = None
        self.k_norm = None

    def enable_spectral_rope(self, kind="zeta", dim=8, base=10000., scale=1.):
        """Add the optional Global MLA positional branch before training."""
        from .spectral_rope import ZetaSpectralRoPE

        if not self.use_global_mla or self.zeta_rope or self.rotary is not None:
            raise ValueError("Spectral RoPE requires Global MLA without content RoPE")
        if self.spectral_rope is not None:
            raise ValueError("Spectral RoPE is already enabled")
        ref = self.q_kv.weight
        self.spectral_rope = ZetaSpectralRoPE(
            self.hidden_size, self.kv_latent_dim, self.num_heads, kind=kind, dim=dim,
            base=base, scale=scale, device=ref.device, dtype=ref.dtype,
        )

    def rotate(self, t, offset):
        """Apply the configured RoPE at an absolute token offset."""
        if self.rotary is None:
            return t
        # Content heads stay position independent. Both Q and K pass here,
        # including paged history and Ulysses before it partitions heads.
        n = self.global_retrieval_heads
        if n == 0:
            return self.rotary(t, offset)
        if n == self.num_heads:
            return t
        return torch.cat((t[:, :n], self.rotary(t[:, n:], offset)), dim=1)

    def enable_qk_norm(self, eps):
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)

    def _query(self, linear, batch, length):
        q = self._shape(linear, batch, length)
        if self.q_norm is not None:
            q = self.q_norm(q).to(q.dtype)
        if self.global_retrieval_scale != 1:
            n = self.global_retrieval_heads
            q = torch.cat((q[:, :n] * self.global_retrieval_scale, q[:, n:]), dim=1)
        return q

    def _keys(self, latent, batch, length):
        k = self._shape(self.k_up(latent), batch, length)
        return k if self.k_norm is None else self.k_norm(k).to(k.dtype)

    def _q_and_latent(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.q_kv(hidden)
        query, latent = fused.split((self.hidden_size, self.kv_latent_dim), dim=-1)
        return query, latent

    def _grow_zeta_rope(self, need: int, ref: torch.Tensor) -> None:
        """Grow the optional eager table using positions already known on the host."""
        device = ref.device
        have = 0 if self.rope_cos is None else self.rope_cos.shape[0]
        wrong_device = self.rope_cos is not None and self.rope_cos.device != device
        if have >= need and not wrong_device:
            return
        new_len = max(need, have * 2 if not wrong_device else 0)
        dtype = self.rope_cos.dtype if self.rope_cos is not None else torch.float32
        from ..reasoning.riemann_priors import zeta_rope_tables

        self.rope_cos, self.rope_sin = zeta_rope_tables(
            self.head_dim, new_len, device=device, dtype=dtype
        )

    def _maybe_rope(self, q, k, q_pos, k_pos, known_end: Optional[int] = None):
        from ..reasoning.riemann_priors import apply_rope, zeta_rope_inv_freq

        if known_end is not None:
            self._grow_zeta_rope(known_end, q)
            cos_q = self.rope_cos.index_select(0, q_pos.reshape(-1))
            sin_q = self.rope_sin.index_select(0, q_pos.reshape(-1))
            cos_k = self.rope_cos.index_select(0, k_pos.reshape(-1))
            sin_k = self.rope_sin.index_select(0, k_pos.reshape(-1))
        else:
            # Cached decode can run beyond the eager table. Calculate only the
            # requested positions on-device, rather than reading/growing a bound.
            inv = zeta_rope_inv_freq(self.head_dim, device=q.device)

            def angles(pos):
                freq = torch.outer(pos.reshape(-1).float(), inv)
                cos = freq.cos().repeat_interleave(2, dim=-1)[:, :self.head_dim]
                sin = freq.sin().repeat_interleave(2, dim=-1)[:, :self.head_dim]
                return cos, sin

            cos_q, sin_q = angles(q_pos)
            cos_k, sin_k = (cos_q, sin_q) if k_pos is q_pos else angles(k_pos)
        return apply_rope(q, cos_q, sin_q), apply_rope(k, cos_k, sin_k)

    def _shape(self, t: torch.Tensor, batch: int, length: int) -> torch.Tensor:
        return t.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                q_pos0: int, k_pos0: int, key_valid=None) -> torch.Tensor:
        qlen = q.shape[-2]
        klen = k.shape[-2]
        window = self.sliding_window
        dropout = self.dropout_p if self.training else 0.0
        end_aligned = (k_pos0 + klen) == (q_pos0 + qlen)
        if q.is_cuda and end_aligned and key_valid is None:
            flashed = _flash_sliding(q, k, v, window, dropout)
            if flashed is not None:
                return flashed
            if qlen == klen and q_pos0 == k_pos0:
                flexed = _flex_sliding(q, k, v, window)
                if flexed is not None:
                    return flexed
        full_causal = key_valid is None and k_pos0 == 0 and q_pos0 == 0 and qlen == klen and window >= qlen
        if full_causal:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
        if qlen > 512 and (window < qlen or key_valid is not None):
            return _blocked_sliding(q, k, v, window, q_pos0, k_pos0, dropout, key_valid=key_valid)
        q_abs = q_pos0 + torch.arange(qlen, device=q.device).view(-1, 1)
        k_abs = k_pos0 + torch.arange(klen, device=q.device).view(1, -1)
        allowed = (k_abs <= q_abs) & ((q_abs - k_abs) < window) | (q_abs == k_abs)
        if key_valid is not None:
            allowed = allowed & key_valid
        mask = torch.zeros(qlen, klen, device=q.device, dtype=q.dtype)
        mask = mask.masked_fill(~allowed, float("-inf"))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout, is_causal=False)

    def forward(self, x: torch.Tensor, kv_cache=None, use_cache: bool = False, *, prefill_start=None,
                retrieval=None, ngram=None):
        if self.spectral_rope is not None and (not self.use_global_mla or self.rotary is not None):
            raise ValueError("Spectral RoPE requires Global MLA without content RoPE")
        if self.rotary is not None and self.zeta_rope:
            raise ValueError("Qwen RoPE and experimental zeta RoPE are mutually exclusive")
        if self.use_global_mla:
            from .global_mla import global_attention

            if self.zeta_rope:
                raise ValueError("Global MLA does not support experimental zeta RoPE")
            batch, length, _ = x.shape
            h = fused_rms_norm(x, self.norm) if isinstance(self.norm, nn.RMSNorm) else self.norm(x)
            q_lin, latent = self._q_and_latent(h)
            # Only the terminal dense reader may discard unrequested rows.
            # Keep every latent, including chunks with no requested logits.
            if ngram is not None and ngram.keep < length:
                start = length - ngram.keep
                x, q_lin = x[:, start:], q_lin[:, start:]
            q = self._query(q_lin, batch, x.size(1))
            if self.spectral_rope is not None:
                start = length - x.size(1)
                prefix = 0 if kv_cache is None else kv_cache.length
                q_pe = self.spectral_rope.query(h[:, start:], prefix + start)
                q = torch.cat((q, q_pe), dim=-1)
            result, auxiliary = global_attention(self, q, latent, kv_cache, use_cache,
                                                  retrieval=retrieval, ngram=ngram)
            out = x if x.size(1) == 0 else x + self.o_proj(self.dropout(result.transpose(1, 2).reshape_as(x)))
            return (out, auxiliary) if use_cache or retrieval is not None else out
        if retrieval is not None:
            raise ValueError("Only Global MLA accepts retrieval supervision")
        if isinstance(kv_cache, AttnRing) or (use_cache and kv_cache is None and self.static_kv_cache):
            return self._forward_ring(x, kv_cache if isinstance(kv_cache, AttnRing) else None,
                                      use_cache, prefill_start)
        batch, qlen, dim = x.shape
        h = fused_rms_norm(x, self.norm) if isinstance(self.norm, nn.RMSNorm) else self.norm(x)
        q_lin, c_new = self._q_and_latent(h)
        q = self._query(q_lin, batch, qlen)
        if kv_cache is not None and kv_cache.numel() > 0:
            c_all = torch.cat((kv_cache, c_new), dim=1)
        else:
            c_all = c_new
        hist = c_all.shape[1] - qlen
        k0 = 0 if self.sliding_window >= 10**8 else max(0, hist - self.sliding_window + 1)
        c_slice = c_all[:, k0:]
        k = self._keys(c_slice, batch, c_slice.shape[1])
        v = self._shape(self.v_up(c_slice), batch, c_slice.shape[1])
        if self.zeta_rope:
            q_pos = torch.arange(qlen, device=q.device) + hist
            k_pos = torch.arange(k.shape[-2], device=q.device) + k0
            q, k = self._maybe_rope(q, k, q_pos, k_pos, hist + qlen)
        elif self.rotary is not None:
            # The non-static cache stores unrotated latents. Rebase both
            # positions by the same amount when its window has been evicted.
            q, k = self.rotate(q, hist), self.rotate(k, k0)
        attn = self._attend(q, k, v, q_pos0=hist, k_pos0=k0)
        merged = attn.transpose(1, 2).contiguous().view(batch, qlen, dim)
        out = x + self.o_proj(self.dropout(merged))
        if use_cache or kv_cache is not None:
            if self.sliding_window < 10**8 and c_all.shape[1] > self.sliding_window:
                stored = c_all[:, -self.sliding_window :].detach()
            else:
                stored = c_all.detach()
            # A detached slice can still pin the full prompt projection or
            # concatenated chunk. Decode already allocates only window + 1 rows.
            if not hist or (qlen > 1 and stored.shape[1] < c_all.shape[1]):
                stored = stored.clone(memory_format=torch.contiguous_format)
            return out, stored
        return out

    def _ring_step(self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
                   v: torch.Tensor, ring: AttnRing) -> torch.Tensor:
        if self.zeta_rope:
            q, k = self._maybe_rope(q, k, ring.cache_pos, ring.cache_pos)
        elif self.rotary is not None:
            q, k = self.rotate(q, ring.cache_pos), self.rotate(k, ring.cache_pos)
        ring.append(k, v)
        attn = ring.attend_one(q)
        merged = attn.transpose(1, 2).contiguous().view_as(x)
        return x + self.o_proj(self.dropout(merged))

    def _forward_ring(self, x: torch.Tensor, ring: Optional[AttnRing], use_cache: bool,
                      prefill_start: Optional[int]):
        batch, qlen, dim = x.shape
        h = fused_rms_norm(x, self.norm) if isinstance(self.norm, nn.RMSNorm) else self.norm(x)
        q_lin, latent = self._q_and_latent(h)
        q = self._query(q_lin, batch, qlen)
        k = self._keys(latent, batch, qlen)
        v = self._shape(self.v_up(latent), batch, qlen)
        if ring is not None and qlen == 1:
            out = self._ring_step(x, q, k, v, ring)
            return (out, ring) if use_cache else out

        # A fresh chunked prefill knows its offset from the input shape and loop.
        # A resumed prefill has only device positions: gather a bounded, right-
        # aligned prefix and mask the unfilled slots without reading a scalar.
        start = 0 if ring is None else prefill_start
        if ring is None:
            ring = AttnRing.allocate(batch, self.num_heads, self.sliding_window,
                                     self.head_dim, k.device, k.dtype)
        hist_len = ring.window - 1 if start is None else min(start, ring.window - 1)
        if self.zeta_rope:
            positions = torch.arange(qlen, device=q.device) + (ring.cache_pos if start is None else start)
            q, k = self._maybe_rope(q, k, positions, positions, None if start is None else start + qlen)
        elif self.rotary is not None:
            offset = ring.cache_pos if start is None else start
            q, k = self.rotate(q, offset), self.rotate(k, offset)
        key_valid = None
        if hist_len:
            k_hist, v_hist = ring.history(hist_len)
            k_all = torch.cat((k_hist, k), dim=2)
            v_all = torch.cat((v_hist, v), dim=2)
            if start is None:
                key_valid = torch.cat((ring.history_valid(hist_len), k.new_ones(qlen, dtype=torch.bool)))
        else:
            k_all, v_all = k, v
        attn = self._attend(q, k_all, v_all, q_pos0=hist_len, k_pos0=0, key_valid=key_valid)
        merged = attn.transpose(1, 2).contiguous().view(batch, qlen, dim)
        out = x + self.o_proj(self.dropout(merged))
        ring.write_tail(k, v, start)
        return out, ring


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

    def forward(self, x: torch.Tensor, cache: Optional[torch.Tensor] = None, use_cache: bool = False,
                *, prefill_start: Optional[int] = None, retrieval=None, ngram=None):
        parallel = getattr(self, "sequence_parallel", None)
        if ngram is not None:
            if parallel is not None or retrieval is not None or not self.use_attention or not self.core.use_global_mla:
                raise ValueError("N-gram memory requires unsharded Global MLA inference")
            return self.core(x, kv_cache=cache, use_cache=use_cache, ngram=ngram)
        if retrieval is not None:
            if parallel is not None or not self.use_attention or cache is not None or use_cache:
                raise ValueError("Expected uncached, unsharded Global MLA for retrieval supervision")
            return self.core(x, retrieval=retrieval)
        if parallel is not None:
            if cache is not None or use_cache or prefill_start is not None:
                raise ValueError("Sequence parallel training does not accept a cache")
            return parallel(self.core, x)
        want = use_cache or cache is not None
        if self.use_attention:
            return self.core(x, kv_cache=cache, use_cache=want, prefill_start=prefill_start)
        return self.core(x, state=cache, use_cache=want)
