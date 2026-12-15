"""Mamba-2 mixer used by the fast inference path.

The reference is a chunk-carried SSD scan whose state is ``(B, heads, headdim, d_state)``.
It never builds ``(B, L, D, d_state)``. On CUDA, ``mamba_ssm``'s fused chunk scan
(and causal-conv1d) or flash-linear-attention is used only after a one-time
comparison against that reference. Otherwise the PyTorch loop runs, which is
what CPU CI executes.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear

_BACKEND: Optional[str] = None


def active_ssm_backend() -> str:
    """Name of the SSD kernel that matched the reference, or ``pytorch``."""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _probe_backend()
    return _BACKEND


def reset_ssm_backend_cache() -> None:
    global _BACKEND
    _BACKEND = None


def _prepare_dt(
    dt: torch.Tensor,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
) -> torch.Tensor:
    """Match ``mamba_chunk_scan_combined``: add ``dt_bias``, optional softplus, then clamp."""
    if dt_bias is not None:
        dt = dt + dt_bias.reshape(*([1] * (dt.ndim - 1)), -1)
    if dt_softplus:
        dt = F.softplus(dt)
    return dt.clamp(min=dt_limit[0], max=dt_limit[1])


def _negative_A(A: torch.Tensor) -> torch.Tensor:
    """``A_log`` (positive) -> the negative decay the fused kernel consumes."""
    return -F.softplus(A.float())


def _as_grouped(B: torch.Tensor, nheads: int) -> torch.Tensor:
    """``(B, L, N)`` or ``(B, L, H, N)`` -> ``(B, L, H, N)``."""
    if B.ndim == 3:
        return B.unsqueeze(2).expand(-1, -1, nheads, -1)
    return B


def pytorch_ssd_sequential(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token loop with ``dA = exp(dt * A)`` and input ``dt * x * B``. ``A`` is ``A_log``."""
    batch, length, nheads, _headdim = x.shape
    nstate = B.shape[-1]
    h = x.new_zeros(batch, nheads, x.shape[-1], nstate) if state is None else state.to(dtype=torch.float32)
    a_neg = _negative_A(A)
    dt_f = _prepare_dt(dt.float(), dt_bias, dt_softplus, dt_limit)
    x_f = x.float()
    b_f = _as_grouped(B.float(), nheads)
    c_f = _as_grouped(C.float(), nheads)
    ys: list[torch.Tensor] = []
    for t in range(length):
        decay = torch.exp(dt_f[:, t] * a_neg)
        step = dt_f[:, t, :, None, None] * x_f[:, t, :, :, None] * b_f[:, t, :, None, :]
        h = h * decay[:, :, None, None] + step
        ys.append(torch.einsum("bhpn,bhn->bhp", h, c_f[:, t]))
    y = torch.stack(ys, dim=1)
    y = y + x_f * D.float().view(1, 1, nheads, 1)
    return y.to(dtype=x.dtype), h


def _scan_chunk(decay: torch.Tensor, update: torch.Tensor, h0: Optional[torch.Tensor]) -> torch.Tensor:
    """``h_t = decay_t * h_{t-1} + update_t`` over a short chunk. No ``(B, L, ...)`` outside the chunk."""
    # decay: (B, C, H), update: (B, C, H, P, N)
    a = decay.unsqueeze(-1).unsqueeze(-1)
    b = update if h0 is None else update.clone()
    if h0 is not None:
        b0 = b[:, :1] + decay[:, :1, :, None, None] * h0[:, None]
        b = b0 if b.shape[1] == 1 else torch.cat((b0, b[:, 1:]), dim=1)
    length = a.shape[1]
    step = 1
    while step < length:
        a_left = torch.cat((torch.ones_like(a[:, :step]), a[:, :-step]), dim=1)
        b_left = torch.cat((torch.zeros_like(b[:, :step]), b[:, :-step]), dim=1)
        b = a * b_left + b
        a = a * a_left
        step *= 2
    return b


def pytorch_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized chunked SSD. Same recurrence as ``pytorch_ssd_sequential``."""
    _batch, length, nheads, _headdim = x.shape
    a_neg = _negative_A(A)
    dt_f = _prepare_dt(dt.float(), dt_bias, dt_softplus, dt_limit)
    x_f = x.float()
    b_f = _as_grouped(B.float(), nheads)
    c_f = _as_grouped(C.float(), nheads)
    h = None if state is None else state.float()
    pieces: list[torch.Tensor] = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        decay = torch.exp(dt_f[:, start:end] * a_neg)
        update = dt_f[:, start:end, :, None, None] * x_f[:, start:end, :, :, None] * b_f[:, start:end, :, None, :]
        hidden = _scan_chunk(decay, update, h)
        y = torch.einsum("bchpn,bchn->bchp", hidden, c_f[:, start:end])
        pieces.append(y)
        h = hidden[:, -1]
    y = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
    y = y + x_f * D.float().view(1, 1, nheads, 1)
    assert h is not None
    return y.to(dtype=x.dtype), h


def pytorch_ssd_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: torch.Tensor,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
) -> tuple[torch.Tensor, torch.Tensor]:
    """One token. ``x`` is ``(B, H, P)``, ``dt`` is ``(B, H)``, state is ``(B, H, P, N)``."""
    nheads = x.shape[1]
    a_neg = _negative_A(A)
    dt_f = _prepare_dt(dt.float(), dt_bias, dt_softplus, dt_limit)
    b_f = B.float()
    c_f = C.float()
    if b_f.ndim == 2:
        b_f = b_f.unsqueeze(1).expand(-1, nheads, -1)
        c_f = c_f.unsqueeze(1).expand(-1, nheads, -1)
    decay = torch.exp(dt_f * a_neg)
    h = state.float() * decay[:, :, None, None]
    h = h + dt_f[:, :, None, None] * x.float()[:, :, :, None] * b_f[:, :, None, :]
    y = torch.einsum("bhpn,bhn->bhp", h, c_f)
    y = y + x.float() * D.float().view(1, nheads, 1)
    return y.to(dtype=x.dtype), h


def _mamba_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_neg: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """``dt`` is already bias/softplus/clamped. ``A_neg`` is already negative."""
    if not x.is_cuda:
        return None
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    except Exception:
        return None
    try:
        out = mamba_chunk_scan_combined(
            x,
            dt,
            A_neg,
            B.unsqueeze(2) if B.ndim == 3 else B,
            C.unsqueeze(2) if C.ndim == 3 else C,
            chunk_size=64,
            D=D,
            z=None,
            dt_bias=None,
            dt_softplus=False,
            initial_states=state,
            return_final_states=True,
        )
        if not isinstance(out, tuple):
            return None
        return out[0], out[1]
    except Exception:
        return None


def _mamba_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_neg: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: torch.Tensor,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Single-token Mamba-2 update. ``x`` is ``(B, H, P)``, ``dt`` is ``(B, H)``."""
    if not x.is_cuda:
        return None
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update
    except Exception:
        return None
    try:
        b = B.unsqueeze(1) if B.ndim == 2 else B
        c = C.unsqueeze(1) if C.ndim == 2 else C
        y = selective_state_update(state, x, dt, A_neg, b, c, D=D, z=None, dt_bias=None, dt_softplus=False)
        return y, state
    except Exception:
        return None


def _fla_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Map SSD onto simple GLA only when ``d_state == 1`` (a scalar state per head/value)."""
    if not x.is_cuda or B.shape[-1] != 1:
        return None
    try:
        if x.shape[1] == 1:
            from fla.ops.simple_gla import fused_recurrent_gla as gla_fn
        else:
            from fla.ops.simple_gla import chunk_simple_gla as gla_fn
    except Exception:
        return None
    try:
        g = dt.float() * (-F.softplus(A.float())).view(1, 1, -1)
        # q = C, k = B, v = x. State is (B, H, P, 1); GLA wants (B, H, K, V).
        q = C.unsqueeze(-1).expand(-1, -1, x.shape[2], x.shape[3]).contiguous()
        k = B.unsqueeze(-1).expand_as(q).contiguous()
        v = x.contiguous()
        out = gla_fn(q, k, v, g, scale=1.0, initial_state=None, output_final_state=True)
        y = out[0] if isinstance(out, tuple) else out
        final = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        if y.shape != x.shape or final is None:
            return None
        y = y + x * D.view(1, 1, -1, 1)
        return y, final
    except Exception:
        return None


def _probe_backend() -> str:
    forced = os.environ.get("VIESI_SSM_BACKEND", "auto").strip().lower()
    if forced in {"pytorch", "torch", "reference"}:
        return "pytorch"
    if not torch.cuda.is_available():
        return "pytorch"
    torch.manual_seed(0)
    x = torch.randn(1, 8, 2, 4, device="cuda", dtype=torch.float32)
    dt = torch.rand(1, 8, 2, device="cuda", dtype=torch.float32) + 0.1
    A = torch.arange(1, 3, device="cuda", dtype=torch.float32)
    B = torch.randn(1, 8, 4, device="cuda", dtype=torch.float32)
    C = torch.randn(1, 8, 4, device="cuda", dtype=torch.float32)
    D = torch.ones(2, device="cuda", dtype=torch.float32)
    # Sequential reference is the spec the fused kernel is checked against.
    ref, _ = pytorch_ssd_sequential(x, dt, A, B, C, D, None)
    a_neg = _negative_A(A)
    if forced in {"auto", "mamba_ssm", "mamba", "mamba2"}:
        got = _mamba_ssd(x, dt, a_neg, B, C, D, None)
        if got is not None and torch.allclose(got[0], ref, rtol=1e-2, atol=1e-2):
            return "mamba_ssm"
    if forced in {"auto", "fla"}:
        b1 = torch.randn(1, 8, 1, device="cuda", dtype=torch.float32)
        c1 = torch.randn(1, 8, 1, device="cuda", dtype=torch.float32)
        ref1, _ = pytorch_ssd_sequential(x, dt, A, b1, c1, D, None)
        got1 = _fla_ssd(x, dt, A, b1, c1, D, None)
        if got1 is not None and torch.allclose(got1[0], ref1, rtol=1e-2, atol=1e-2):
            return "fla"
    return "pytorch"


def ssd_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    backend = active_ssm_backend()
    prepared = _prepare_dt(dt.float(), dt_bias, dt_softplus)
    a_neg = _negative_A(A)
    if x.shape[1] == 1:
        x1 = x[:, 0]
        dt1 = prepared[:, 0]
        h0 = x.new_zeros(x.shape[0], x.shape[2], x.shape[3], B.shape[-1]) if state is None else state
        if backend == "mamba_ssm":
            got = _mamba_step(x1, dt1, a_neg, B[:, 0], C[:, 0], D, h0)
            if got is not None:
                y, h = got
                return y.unsqueeze(1), h
        y, h = pytorch_ssd_step(x1, dt1, A, B[:, 0], C[:, 0], D, h0)
        return y.unsqueeze(1), h
    if backend == "mamba_ssm":
        got = _mamba_ssd(x, prepared, a_neg, B, C, D, state)
        if got is not None:
            return got
    elif backend == "fla" and B.shape[-1] == 1:
        got = _fla_ssd(x, prepared, A, B, C, D, state)
        if got is not None:
            return got
    return pytorch_ssd(x, prepared, A, B, C, D, state)


class AttnRing:
    """Fixed ``(batch, window, latent)`` KV ring. ``length`` is a host counter, not a GPU read."""

    def __init__(self, latent: torch.Tensor, length: int = 0) -> None:
        self.latent = latent
        self.length = length

    @classmethod
    def allocate(cls, batch: int, window: int, latent_dim: int, device, dtype) -> "AttnRing":
        return cls(torch.zeros(batch, window, latent_dim, device=device, dtype=dtype), 0)

    def valid(self) -> torch.Tensor:
        if self.length <= 0:
            return self.latent[:, :0]
        return self.latent[:, : self.length]

    def append(self, new: torch.Tensor) -> None:
        window = self.latent.shape[1]
        step = new.shape[1]
        if step >= window:
            self.latent.copy_(new[:, -window:])
            self.length = window
            return
        if self.length + step <= window:
            self.latent[:, self.length : self.length + step] = new
            self.length += step
            return
        keep = window - step
        if keep > 0:
            self.latent[:, :keep] = self.latent[:, self.length - keep : self.length].clone()
        self.latent[:, keep:] = new
        self.length = window


class Mamba2Block(nn.Module):
    """Mamba-2 mixer: fused scan when it matches, otherwise the PyTorch SSD reference."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        use_bitlinear: bool = False,
        weight_bits: float = 1.58,
        act_bits: int = 8,
        eps: float = 1e-5,
        quantize_activations: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model
        self.headdim = _fit_headdim(self.d_inner, headdim)
        self.nheads = self.d_inner // self.headdim
        proj = (
            lambda i, o, bias=False: BitLinear(
                i,
                o,
                bias=bias,
                weight_bits=weight_bits,
                act_bits=act_bits,
                eps=eps,
                quantize_activations=quantize_activations,
            )
            if use_bitlinear
            else nn.Linear(i, o, bias=bias)
        )
        d_in = 2 * self.d_inner + 2 * d_state + self.nheads
        self.norm = nn.RMSNorm(d_model)
        self.in_proj = proj(d_model, d_in, False)
        self.conv_weight = nn.Parameter(torch.empty(self.d_inner, 1, d_conv))
        self.conv_bias = nn.Parameter(torch.zeros(self.d_inner))
        nn.init.kaiming_uniform_(self.conv_weight, a=5**0.5)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.nheads + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.out_proj = proj(self.d_inner, d_model, False)
        self.dropout = nn.Dropout(dropout)
        self.backend_name = "pytorch"

    def forward(self, x: torch.Tensor, state: Optional[tuple[torch.Tensor, torch.Tensor]] = None, use_cache: bool = False):
        self.backend_name = active_ssm_backend()
        h = self.norm(x)
        proj = self.in_proj(h)
        x_inner, z, B, C, dt = proj.split(
            [self.d_inner, self.d_inner, self.d_state, self.d_state, self.nheads],
            dim=-1,
        )
        conv_state = None if state is None else state[0]
        ssm_state = None if state is None else state[1]
        x_c, new_conv = _causal_conv(x_inner, self.conv_weight, self.conv_bias, conv_state, self.d_conv)
        x_c = F.silu(x_c)
        batch, length, _ = x_c.shape
        x_h = x_c.view(batch, length, self.nheads, self.headdim)
        y, new_ssm = ssd_scan(
            x_h,
            dt,
            self.A_log.float(),
            B,
            C,
            self.D.float(),
            ssm_state,
            dt_softplus=True,
        )
        y = y.reshape(batch, length, self.d_inner) * F.silu(z)
        out = x + self.out_proj(self.dropout(y))
        if use_cache or state is not None:
            return out, (new_conv.detach(), new_ssm.detach())
        return out


def _fit_headdim(d_inner: int, requested: int) -> int:
    if requested > 0 and d_inner % requested == 0:
        return requested
    for cand in (64, 32, 16, 8, 4, 2, 1):
        if d_inner % cand == 0:
            return cand
    return 1


def _causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    state: Optional[torch.Tensor],
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv. ``state`` is ``(B, D, width-1)`` and is not a function of L."""
    x_t = x.transpose(1, 2)
    if state is None:
        context = F.pad(x_t, (width - 1, 0))
    else:
        context = torch.cat((state.to(dtype=x.dtype), x_t), dim=-1)
    y = F.conv1d(context, weight, bias, groups=x_t.shape[1])
    new_state = context[:, :, -(width - 1) :].contiguous()
    fused = _causal_conv1d(x_t, weight, bias, state, width)
    if fused is not None:
        return fused
    return y.transpose(1, 2), new_state


def _causal_conv1d(x_t, weight, bias, state, width):
    """Fused conv. Multi-token chunks with a state use ``causal_conv1d_fn(initial_states=...)``."""
    if not x_t.is_cuda or active_ssm_backend() != "mamba_ssm":
        return None
    try:
        w = weight.squeeze(1)
        seqlen = x_t.shape[-1]
        if seqlen == 1 and state is not None:
            from causal_conv1d import causal_conv1d_update

            y = causal_conv1d_update(x_t.squeeze(-1), state, w, bias, activation=None)
            return y.unsqueeze(-1).transpose(1, 2), state
        from causal_conv1d import causal_conv1d_fn

        out = causal_conv1d_fn(
            x_t,
            w,
            bias,
            initial_states=state,
            return_final_states=True,
            activation=None,
        )
        if isinstance(out, tuple):
            y, new_state = out
        else:
            y = out
            context = x_t if state is None else torch.cat((state, x_t), dim=-1)
            new_state = context[:, :, -(width - 1) :]
        return y.transpose(1, 2), new_state
    except Exception:
        return None
