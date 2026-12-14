"""SSM scans and the optional Mamba-2 block.

`parallel_ssm_scan` is the numeric reference used by `LinearSSMBlock`: a chunked
Hillis–Steele associative scan of ``h_t = alpha_t * h_{t-1} + bu_t``. It matches
the 0.3.0 Python loop within floating-point tolerance and does not sync the host
once per token.

When CUDA and a fused library are installed, `VIESI_SSM_BACKEND=auto` (the
default) tries mamba-ssm's selective scan and flash-linear-attention. A one-time
numeric check against the PyTorch scan gates that path; any mismatch or missing
package stays on the pure PyTorch scan. Decode steps pass an explicit state and
always use the O(1) PyTorch update.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba2 as _Mamba2

    HAS_MAMBA2 = True
except ImportError:
    _Mamba2 = None
    HAS_MAMBA2 = False

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _selective_scan_fn
except Exception:
    _selective_scan_fn = None

try:
    from fla.ops.simple_gla import chunk_simple_gla as _chunk_simple_gla
except Exception:
    _chunk_simple_gla = None

_FUSED_OK: Optional[bool] = None


def sequential_ssm_scan(
    alpha: torch.Tensor,
    bu: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference loop. ``alpha`` and ``bu`` are ``[B, T, D]``; state is ``[B, D]``."""
    batch, length, dim = alpha.shape
    h = torch.zeros(batch, dim, device=alpha.device, dtype=alpha.dtype) if state is None else state
    if length == 1:
        h = alpha[:, 0] * h + bu[:, 0] if state is not None else bu[:, 0]
        return h.unsqueeze(1)
    outputs = torch.empty(batch, length, dim, device=alpha.device, dtype=alpha.dtype)
    for t in range(length):
        h = alpha[:, t] * h + bu[:, t]
        outputs[:, t] = h
    return outputs


def _assoc_scan(alpha: torch.Tensor, bu: torch.Tensor) -> torch.Tensor:
    """Hillis–Steele scan. Position ``t`` depends only on inputs ``0..t``."""
    length = alpha.shape[1]
    if length == 1:
        return bu
    batch, _, dim = alpha.shape
    a = alpha
    b = bu
    step = 1
    while step < length:
        ones = a.new_ones(batch, step, dim)
        zeros = b.new_zeros(batch, step, dim)
        a_left = torch.cat((ones, a[:, :-step]), dim=1)
        b_left = torch.cat((zeros, b[:, :-step]), dim=1)
        b = a * b_left + b
        a = a * a_left
        step *= 2
    return b


def parallel_ssm_scan(
    alpha: torch.Tensor,
    bu: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Chunked parallel scan. Same recurrence as `sequential_ssm_scan`."""
    batch, length, dim = alpha.shape
    if length == 1:
        if state is None:
            return bu
        return (alpha[:, 0] * state + bu[:, 0]).unsqueeze(1)
    if chunk_size is None:
        env = os.environ.get("VIESI_SSM_CHUNK")
        if env:
            chunk_size = max(1, int(env))
        else:
            chunk_size = 1024 if alpha.is_cuda else 256
    h = state
    pieces = []
    for start in range(0, length, chunk_size):
        a = alpha[:, start : start + chunk_size]
        b = bu[:, start : start + chunk_size]
        if h is not None:
            b0 = b[:, :1] + (a[:, :1] * h.unsqueeze(1))
            b = torch.cat((b0, b[:, 1:]), dim=1) if b.shape[1] > 1 else b0
        local = _assoc_scan(a, b)
        pieces.append(local)
        h = local[:, -1]
    if len(pieces) == 1:
        return pieces[0]
    return torch.cat(pieces, dim=1)


def _fla_states(alpha: torch.Tensor, bu: torch.Tensor) -> Optional[torch.Tensor]:
    if _chunk_simple_gla is None or not alpha.is_cuda:
        return None
    try:
        batch, length, dim = alpha.shape
        g = torch.log(alpha.clamp_min(1e-20))
        q = torch.ones(batch, length, dim, 1, device=alpha.device, dtype=torch.float32)
        k = torch.ones_like(q)
        v = bu.unsqueeze(-1).float()
        out = _chunk_simple_gla(q, k, v, g.float(), scale=1.0)
        y = out[0] if isinstance(out, tuple) else out
        if y.shape[:3] != (batch, length, dim):
            return None
        return y.squeeze(-1).to(dtype=alpha.dtype)
    except Exception:
        return None


def _mamba_states(alpha: torch.Tensor, bu: torch.Tensor) -> Optional[torch.Tensor]:
    if _selective_scan_fn is None or not alpha.is_cuda:
        return None
    try:
        batch, length, dim = alpha.shape
        delta = (-torch.log(alpha.clamp_min(1e-20))).permute(0, 2, 1).contiguous().float()
        u = torch.ones(batch, dim, length, device=alpha.device, dtype=torch.float32)
        A = -torch.ones(dim, 1, device=alpha.device, dtype=torch.float32)
        bu_d = bu.permute(0, 2, 1).contiguous().float()
        b_param = (bu_d / delta.clamp_min(1e-8)).unsqueeze(2)
        c_param = torch.ones(batch, dim, 1, length, device=alpha.device, dtype=torch.float32)
        y = _selective_scan_fn(u, delta, A, b_param, c_param, D=None, z=None, delta_softplus=False)
        if tuple(y.shape) != (batch, dim, length):
            return None
        return y.permute(0, 2, 1).contiguous().to(dtype=alpha.dtype)
    except Exception:
        return None


def _fused_matches_reference() -> bool:
    if not torch.cuda.is_available():
        return False
    alpha = torch.empty(1, 8, 4, device="cuda").uniform_(0.3, 0.95)
    bu = torch.randn(1, 8, 4, device="cuda")
    ref = parallel_ssm_scan(alpha, bu)
    for fn in (_mamba_states, _fla_states):
        got = fn(alpha, bu)
        if got is not None and torch.allclose(got, ref, rtol=1e-3, atol=1e-3):
            _fused_matches_reference.impl = fn  # type: ignore[attr-defined]
            return True
    return False


def ssm_scan(
    alpha: torch.Tensor,
    bu: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Public scan used by the backbone. PyTorch fallback is always available."""
    global _FUSED_OK
    backend = os.environ.get("VIESI_SSM_BACKEND", "auto").strip().lower()
    if os.environ.get("VIESI_SSM_SEQUENTIAL") == "1" or backend in {"sequential", "reference", "loop"}:
        return sequential_ssm_scan(alpha, bu, state)
    # A carried state is one step (or a short chunk) of the same recurrence.
    # Fused prefill is only used when it matched this recurrence.
    if state is None and backend not in {"0", "pytorch", "torch", "parallel"} and alpha.is_cuda:
        if _FUSED_OK is None:
            _FUSED_OK = _fused_matches_reference()
        if _FUSED_OK:
            impl = getattr(_fused_matches_reference, "impl", None)
            if impl is not None:
                got = impl(alpha, bu)
                if got is not None:
                    return got
    return parallel_ssm_scan(alpha, bu, state)


class FastSSMBlock(nn.Module):
    """Optional Mamba-2 block. CUDA + mamba-ssm uses the fused kernel; otherwise a depthwise conv.

    This is a separate module from `LinearSSMBlock`. The backbone keeps VIESI's
    diagonal recurrence so checkpoints and numeric tests stay on `ssm_scan`.
    """

    def __init__(self, d_model: int, d_state: int = 64, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.use_fast_kernel = HAS_MAMBA2 and torch.cuda.is_available()

        if self.use_fast_kernel and _Mamba2 is not None:
            self.ssm = _Mamba2(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            self.fallback_norm = None
            self.fallback_conv = None
            self.fallback_proj = None
        else:
            self.ssm = None
            self.fallback_norm = nn.LayerNorm(d_model)
            self.fallback_conv = nn.Conv1d(
                d_model,
                d_model,
                kernel_size=d_conv,
                padding=d_conv - 1,
                groups=d_model,
            )
            self.fallback_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fast_kernel and self.ssm is not None and x.is_cuda:
            return self.ssm(x)

        assert self.fallback_norm is not None
        assert self.fallback_conv is not None
        assert self.fallback_proj is not None
        h = self.fallback_norm(x).transpose(1, 2)
        h = self.fallback_conv(h)[..., : x.size(1)].transpose(1, 2)
        return x + self.fallback_proj(F.silu(h))
