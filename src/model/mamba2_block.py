"""Mamba-2 mixer used by the fast inference path.

The reference is a chunk-carried SSD scan whose state is ``(B, heads, headdim, d_state)``.
It never builds ``(B, L, D, d_state)``. On CUDA, ``mamba_ssm``'s fused chunk scan
(and causal-conv1d) or flash-linear-attention is used only after a one-time
comparison against that reference. Otherwise the PyTorch loop runs, which is
what CPU CI executes.
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import BitLinear

_BACKEND: Optional[str] = None
_STEP_WARNED = False
STEP_KERNEL_HITS = 0


def active_ssm_backend() -> str:
    """Name of the SSD kernel that matched the reference, or ``pytorch``."""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _probe_backend()
    return _BACKEND


def reset_ssm_backend_cache() -> None:
    global _BACKEND, _STEP_WARNED, STEP_KERNEL_HITS, _FUSED_NORM_OK, FUSED_NORM_HITS
    _BACKEND = None
    _STEP_WARNED = False
    STEP_KERNEL_HITS = 0
    _FUSED_NORM_OK = True
    FUSED_NORM_HITS = 0


def _strict_ssm() -> bool:
    return os.environ.get("VIESI_SSM_STRICT", "").strip().lower() in {"1", "true", "yes"}


def _note_step_failure(exc: BaseException) -> None:
    """Warn once. ``VIESI_SSM_STRICT=1`` raises instead of falling back."""
    global _STEP_WARNED
    message = f"selective_state_update was not used ({exc}). Decode is using the PyTorch step."
    if not _STEP_WARNED:
        _STEP_WARNED = True
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    if _strict_ssm():
        raise RuntimeError(message) from exc


def mamba2_dt_bias_init(nheads: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Inverse-softplus of a log-uniform dt in ``[0.001, 0.1]``, as in Mamba-2."""
    u = torch.rand(nheads, device=device, dtype=dtype)
    dt = torch.exp(u * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    dt = dt.clamp(min=1e-4)
    return dt + torch.log(-torch.expm1(-dt))


def _expand_mamba2_step_args(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_neg: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    d_state: int,
    dt_bias: Optional[torch.Tensor] = None,
):
    """Mamba-2 step layouts. ``dt_bias`` is always a tensor so the kernel can read its stride.

    Stride-0 expands keep ``tie_hdim`` (the kernel special-cases ``stride(-1) == 0``).
    """
    nheads, headdim = x.shape[1], x.shape[2]
    dt_k = dt if dt.ndim == 3 else dt.unsqueeze(-1).expand(-1, -1, headdim)
    A_k = A_neg.reshape(nheads, 1, 1).expand(nheads, headdim, d_state)
    D_k = D.reshape(nheads, 1).expand(nheads, headdim)
    if dt_bias is None:
        dt_bias_k = dt.new_zeros(nheads, 1).expand(nheads, headdim)
    else:
        dt_bias_k = dt_bias.to(dtype=dt.dtype).reshape(nheads, 1).expand(nheads, headdim)
    if B.ndim == 2:
        B_k = B.unsqueeze(1)
        C_k = C.unsqueeze(1)
    else:
        B_k = B
        C_k = C
    return dt_k, A_k, B_k, C_k, D_k, dt_bias_k


_SSM_STEP = None


def _ssm_step_op():
    """``viesi::ssm_step`` mutates ``state`` and has a fake so compile does not graph-break."""
    global _SSM_STEP
    if _SSM_STEP is not None:
        return _SSM_STEP
    if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
        return None

    @torch.library.custom_op("viesi::ssm_step", mutates_args=("state",))
    def ssm_step(
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> torch.Tensor:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update

        return selective_state_update(
            state, x, dt, A, B, C, D=D, z=None, dt_bias=dt_bias, dt_softplus=True
        )

    @ssm_step.register_fake
    def _ssm_step_fake(state, x, dt, A, B, C, D, dt_bias):
        return torch.empty_like(x)

    _SSM_STEP = ssm_step
    return ssm_step


# Register once outside Dynamo; first use can otherwise be a compiled decode.
_ssm_step_op()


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
    """Map the unconstrained A_log parameter to the kernel's negative rate."""
    return -F.softplus(A.float())


def bias_half_lives(A_log, dt_bias, *, complex_state=False):
    """Token half-lives at zero input-dependent dt, using the actual SSD recurrence."""
    if complex_state:
        from .spectral_ssm import damping

        return math.log(2) / (damping(A_log) * F.softplus(dt_bias.float()))
    return math.log(2) / (-_negative_A(A_log) * F.softplus(dt_bias.float()))


@torch.no_grad()
def ensure_long_horizon_ssm_heads_(model, max_target_len=1_048_576, fraction=0.25):
    """Seed the slowest heads once at the layerwise -> E2E boundary.

    Preserve head ordering. With real SSD, split the log-rate correction equally
    between softplus(A_log) and softplus(dt_bias). With bounded rotary damping,
    adjust only dt_bias. Input-dependent dt can still change the horizon.
    """
    if not 0 <= fraction <= 1 or not math.isfinite(max_target_len) or max_target_len < 1:
        raise ValueError("Invalid fraction or target length")
    if not fraction:
        return model

    def full(p):
        if not hasattr(p, "full_tensor"):
            return p
        # FSDP CPU offload leaves storage on host even with an NCCL mesh.
        # Stage just the small local rate shard on the collective device.
        if p.device.type != p.device_mesh.device_type:
            p = p.to(device=p.device_mesh.device_type)
        return p.full_tensor()

    def write(p, values):
        values = values.to(p.dtype)
        if hasattr(p, "placements"):
            from torch.distributed.tensor import distribute_tensor
            values = distribute_tensor(values, p.device_mesh, p.placements)
            p.to_local().copy_(values.to_local())
        else:
            p.copy_(values)

    for block in model.modules():
        if not isinstance(block, Mamba2Block):
            continue
        a, bias = full(block.A_log).float().clone(), full(block.dt_bias).float().clone()
        rotary = block.complex_state_kind is not None
        half = bias_half_lives(a, bias, complex_state=rotary)
        if not torch.isfinite(half).all() or (half <= 0).any():
            raise ValueError("Invalid Mamba decay parameters")
        count = max(1, round(fraction * block.nheads))
        indices = half.argsort(descending=True, stable=True)[:count]
        upper = min(float(max_target_len), 1_000_000.0)
        target = torch.logspace(math.log10(upper), math.log10(upper / 10),
                                count, device=a.device, dtype=torch.float32)
        if rotary:
            # Keep bounded sigma intact, so the full correction goes to dt.
            rate = F.softplus(bias[indices]) * (half[indices] / target)
            bias[indices] = rate + torch.log(-torch.expm1(-rate))
            write(block.dt_bias, bias)
            continue
        scale = (half[indices] / target).sqrt()
        for vector, param in ((a, block.A_log), (bias, block.dt_bias)):
            rate = F.softplus(vector[indices]) * scale
            vector[indices] = rate + torch.log(-torch.expm1(-rate))
            write(param, vector)
    return model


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
    inplace: bool = False,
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
    if inplace:
        state.copy_(h.to(dtype=state.dtype))
        h = state
    return y.to(dtype=x.dtype), h


def _mamba_ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_neg: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    state: Optional[torch.Tensor],
    z: Optional[torch.Tensor] = None,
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
            z=z,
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
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = True,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Single-token update. ``dt`` is raw when ``dt_softplus`` is true; the kernel adds ``dt_bias``."""
    global STEP_KERNEL_HITS
    if not x.is_cuda:
        return None
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update
    except Exception as exc:
        _note_step_failure(exc)
        return None
    try:
        dt_k, A_k, B_k, C_k, D_k, dt_bias_k = _expand_mamba2_step_args(
            x, dt, A_neg, B, C, D, state.shape[-1], dt_bias
        )
        op = _SSM_STEP if dt_softplus else None
        if op is not None:
            y = op(state, x, dt_k, A_k, B_k, C_k, D_k, dt_bias_k)
        else:
            y = selective_state_update(
                state,
                x,
                dt_k,
                A_k,
                B_k,
                C_k,
                D=D_k,
                z=None,
                dt_bias=dt_bias_k,
                dt_softplus=dt_softplus,
            )
    except Exception as exc:
        _note_step_failure(exc)
        return None
    # A Python global that changes every step makes Dynamo recompile the decode graph.
    if not torch.compiler.is_compiling():
        STEP_KERNEL_HITS += 1
    return y, state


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
    return _check_ssm_kernels(forced, "cuda")


def _check_ssm_kernels(forced: str, device: str) -> str:
    # This may be the first forward after restoring a training checkpoint.
    # Keep probe fixtures independent of the caller's per-step RNG stream.
    rng = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(1, 8, 2, 4, device=device, dtype=torch.float32, generator=rng)
    dt = torch.rand(1, 8, 2, device=device, dtype=torch.float32, generator=rng) + 0.1
    A = torch.arange(1, 3, device=device, dtype=torch.float32)
    B = torch.randn(1, 8, 4, device=device, dtype=torch.float32, generator=rng)
    C = torch.randn(1, 8, 4, device=device, dtype=torch.float32, generator=rng)
    D = torch.ones(2, device=device, dtype=torch.float32)
    # Sequential reference is the spec the fused kernel is checked against.
    ref, _ = pytorch_ssd_sequential(x, dt, A, B, C, D, None)
    a_neg = _negative_A(A)
    if forced in {"auto", "mamba_ssm", "mamba", "mamba2"}:
        got = _mamba_ssd(x, dt, a_neg, B, C, D, None)
        if got is not None and torch.allclose(got[0], ref, rtol=1e-2, atol=1e-2):
            return "mamba_ssm"
    if forced in {"auto", "fla"}:
        b1 = torch.randn(1, 8, 1, device=device, dtype=torch.float32, generator=rng)
        c1 = torch.randn(1, 8, 1, device=device, dtype=torch.float32, generator=rng)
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
    a_neg = _negative_A(A)
    if x.shape[1] == 1:
        x1 = x[:, 0]
        dt1 = dt[:, 0].float()
        # Match the reference chunk scan's FP32 accumulator. Rounding slow
        # decays into BF16 state after every step can freeze the recurrence.
        h0 = state
        if h0 is None:
            h0 = x.new_zeros((x.shape[0], x.shape[2], x.shape[3], B.shape[-1]), dtype=torch.float32)
        if backend == "mamba_ssm":
            got = _mamba_step(x1, dt1, a_neg, B[:, 0], C[:, 0], D, h0, dt_bias=dt_bias, dt_softplus=dt_softplus)
            if got is not None:
                y, h = got
                return y.unsqueeze(1), h
        y, h = pytorch_ssd_step(
            x1, dt1, A, B[:, 0], C[:, 0], D, h0, dt_bias=dt_bias, dt_softplus=dt_softplus, inplace=True
        )
        return y.unsqueeze(1), h
    prepared = _prepare_dt(dt.float(), dt_bias, dt_softplus)
    if backend == "mamba_ssm":
        got = _mamba_ssd(x, prepared, a_neg, B, C, D, state)
        if got is not None:
            return got
    elif backend == "fla" and B.shape[-1] == 1:
        got = _fla_ssd(x, prepared, A, B, C, D, state)
        if got is not None:
            return got
    return pytorch_ssd(x, prepared, A, B, C, D, state)


_FUSED_NORM_OK = True
FUSED_NORM_HITS = 0


def rms_norm_eps(norm: nn.RMSNorm, x: torch.Tensor) -> float:
    """``nn.RMSNorm(d)`` leaves ``eps`` as None. Never pass that into Triton."""
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    return float(eps)


def fused_rms_norm(x: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
    """Triton RMSNorm on CUDA inference. Same formula as ``nn.RMSNorm``; residual stays a separate add.

    A failed Triton call disables the fused path for the rest of the process. ``VIESI_SSM_STRICT=1`` raises.
    """
    global _FUSED_NORM_OK
    if (not _FUSED_NORM_OK) or (not x.is_cuda) or torch.is_grad_enabled():
        return norm(x)
    return _fused_rms_norm_cuda(x, norm)


def _rms_norm_inference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    from mamba_ssm.ops.triton.layer_norm import rms_norm_fn

    return rms_norm_fn(x, weight, None, eps=eps)


if hasattr(torch.library, "custom_op"):
    _compiled_rms_norm = torch.library.custom_op(
        "viesi::rms_norm_inference", _rms_norm_inference, mutates_args=(), device_types="cuda",
    )

    @_compiled_rms_norm.register_fake
    def _rms_norm_inference_fake(x, weight, eps):
        return torch.empty_like(x, memory_format=torch.contiguous_format)
else:
    _compiled_rms_norm = None


def _fused_rms_norm_cuda(x: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
    global _FUSED_NORM_OK, FUSED_NORM_HITS
    if not _FUSED_NORM_OK:
        return norm(x)
    eps = rms_norm_eps(norm, x)
    if x.is_cuda and torch.compiler.is_compiling():
        if _compiled_rms_norm is not None:
            return _compiled_rms_norm(x, norm.weight, eps)
        return norm(x)
    try:
        from mamba_ssm.ops.triton.layer_norm import rms_norm_fn

        out = rms_norm_fn(x, norm.weight, None, eps=eps)
    except Exception as exc:
        _FUSED_NORM_OK = False
        if _strict_ssm():
            raise RuntimeError(f"fused RMSNorm failed: {exc}") from exc
        warnings.warn(f"fused RMSNorm disabled after one failure: {exc}", RuntimeWarning, stacklevel=2)
        return norm(x)
    # Count only outside torch.compile. Incrementing this global inside the graph
    # makes Dynamo guard on its value and recompile every decode step.
    if not torch.compiler.is_compiling():
        FUSED_NORM_HITS += 1
    return out


class Mamba2Block(nn.Module):
    """Mamba-2 mixer: fused scan when it matches, otherwise the PyTorch SSD reference."""

    complex_state_kind: Optional[str] = None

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
        self.norm = nn.RMSNorm(d_model, eps=1e-6)
        self.in_proj = proj(d_model, d_in, False)
        self.conv_weight = nn.Parameter(torch.empty(self.d_inner, 1, d_conv))
        self.conv_bias = nn.Parameter(torch.zeros(self.d_inner))
        nn.init.kaiming_uniform_(self.conv_weight, a=5**0.5)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.nheads + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.dt_bias = nn.Parameter(mamba2_dt_bias_init(self.nheads))
        self.dt_bias._no_weight_decay = True
        self.out_proj = proj(self.d_inner, d_model, False)
        self.dropout = nn.Dropout(dropout)
        self.backend_name = "pytorch"

    def enable_complex_state(self, kind: str = "zeta") -> None:
        """Configure before loading weights or creating any decode cache."""
        from .spectral_ssm import rotary_frequencies

        omega = rotary_frequencies(kind, self.d_state)
        if self.complex_state_kind is None:
            self.register_buffer("complex_omega", omega, persistent=False)
            self.register_load_state_dict_post_hook(self._restore_complex_state)
        self.complex_state_kind = kind
        self.complex_omega = omega.to(self.A_log.device)
        self._protect_state_precision()

    def _state_parameters(self):
        return self.A_log, self.D, self.dt_bias, self.conv_bias, self.norm.weight

    def _protect_state_precision(self):
        for p in self._state_parameters():
            if p.dtype != torch.float32:
                p.data = p.data.float()
            p._no_weight_decay = True

    def _restore_complex_state(self, module, incompatible_keys):
        # assign=True can materialize parameters without moving any buffers.
        from .spectral_ssm import rotary_frequencies

        self.complex_omega = rotary_frequencies(self.complex_state_kind, self.d_state).to(self.A_log.device)
        self._protect_state_precision()

    def _apply(self, fn, recurse=True):
        if self.complex_state_kind is None:
            return super()._apply(fn, recurse=recurse)
        from .spectral_ssm import rotary_frequencies

        # Preserve FP32 values *before* a parent .bfloat16() rounds them.
        keep = {id(t) for p in self._state_parameters() for t in (p, p.grad) if t is not None}

        def protected(t):
            result = fn(t)
            if t is self.complex_omega:
                # to_empty() leaves even nonpersistent buffers uninitialized.
                return rotary_frequencies(self.complex_state_kind, self.d_state).to(result.device)
            if id(t) in keep and result.dtype != torch.float32:
                return t.to(device=result.device, dtype=torch.float32)
            return result

        return super()._apply(protected, recurse=recurse)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        incoming = dict(state_dict)
        if "dt_bias" not in incoming and any(not k.startswith("_") for k in incoming):
            incoming["dt_bias"] = self.dt_bias.detach().clone()
        try:
            return super().load_state_dict(incoming, strict=strict, assign=assign)
        except TypeError:
            return super().load_state_dict(incoming, strict=strict)

    def forward(self, x: torch.Tensor, state: Optional[tuple[torch.Tensor, torch.Tensor]] = None, use_cache: bool = False):
        rotary = self.complex_state_kind is not None
        self.backend_name = "pytorch_complex" if rotary else active_ssm_backend()
        h = self.norm(x.float()).to(x.dtype) if rotary else fused_rms_norm(x, self.norm)
        proj = self.in_proj(h)
        x_inner, z, B, C, dt = proj.split(
            [self.d_inner, self.d_inner, self.d_state, self.d_state, self.nheads],
            dim=-1,
        )
        conv_state = None if state is None else state[0]
        ssm_state = None if state is None else state[1]
        bias = None if rotary else self.conv_bias
        x_c, new_conv = _causal_conv(x_inner, self.conv_weight, bias, conv_state, self.d_conv)
        x_c = F.silu(x_c.float() + self.conv_bias).to(x_c.dtype) if rotary else F.silu(x_c)
        batch, length, _ = x_c.shape
        x_h = x_c.view(batch, length, self.nheads, self.headdim)
        # VIESI 0.3.7 convolves x only, not B/C. Upstream split-conv-scan
        # convolves and activates x/B/C together, which would change old weights'
        # behavior. Fuse the gate into the combined scan instead.
        fused = None
        if (length > 1 and x.is_cuda and not self.training and
                not torch.is_grad_enabled() and self.backend_name == "mamba_ssm"):
            fused = _mamba_ssd(
                x_h, _prepare_dt(dt.float(), self.dt_bias, True), _negative_A(self.A_log),
                B, C, self.D.float(), ssm_state, z=z.reshape_as(x_h),
            )
        if rotary:
            from .spectral_ssm import complex_ssd

            y, new_ssm = complex_ssd(x_h, dt, self.A_log, B, C, self.D, self.dt_bias,
                                     self.complex_omega, ssm_state)
            y = y.reshape(batch, length, self.d_inner) * F.silu(z)
        elif fused is not None:
            y, new_ssm = fused
            y = y.reshape(batch, length, self.d_inner)
        else:
            y, new_ssm = ssd_scan(
                x_h, dt, self.A_log.float(), B, C, self.D.float(), ssm_state,
                dt_bias=self.dt_bias, dt_softplus=True,
            )
            y = y.reshape(batch, length, self.d_inner) * F.silu(z)
        out = x + self.out_proj(self.dropout(y))
        if not use_cache and state is None:
            return out
        if length > 1:
            # SSD backends may return a view into an entire chunk's states.
            # A detached view would pin that workspace in every cached layer.
            # Preserve the in-place single-token path and its static addresses.
            new_ssm = new_ssm.detach().clone(memory_format=torch.contiguous_format)
            if state is None or new_conv is not state[0]:
                new_conv = new_conv.detach().clone(memory_format=torch.contiguous_format)
        if state is None:
            return out, (new_conv.detach(), new_ssm.detach())
        conv_out = new_conv if new_conv is state[0] else new_conv.detach()
        ssm_out = new_ssm if new_ssm is state[1] else new_ssm.detach()
        if conv_out is state[0] and ssm_out is state[1]:
            return out, state
        return out, (conv_out, ssm_out)


def _fit_headdim(d_inner: int, requested: int) -> int:
    if requested > 0 and d_inner % requested == 0:
        return requested
    for cand in (64, 32, 16, 8, 4, 2, 1):
        if d_inner % cand == 0:
            return cand
    return 1


def _pytorch_causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    state: Optional[torch.Tensor],
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv. ``state`` is ``(B, D, width-1)`` and is not a function of L."""
    x_t = x.transpose(1, 2)
    if state is None:
        context = F.pad(x_t, (width - 1, 0))
        y = F.conv1d(context, weight, bias, groups=x_t.shape[1])
        return y.transpose(1, 2), context[:, :, x_t.shape[-1]:].contiguous()
    context = torch.cat((state.to(dtype=x.dtype), x_t), dim=-1)
    y = F.conv1d(context, weight, bias, groups=x_t.shape[1])
    # Clone before copy_: the tail aliases ``state``.
    tail = context[:, :, x_t.shape[-1]:].clone()
    if state.shape == tail.shape and state.dtype == tail.dtype:
        state.copy_(tail)
        new_state = state
    else:
        new_state = tail
    return y.transpose(1, 2), new_state


def _causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    state: Optional[torch.Tensor],
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One conv implementation. The fused kernel is not run on top of the PyTorch conv."""
    x_t = x.transpose(1, 2)
    fused = _causal_conv1d(x_t, weight, bias, state, width)
    if fused is not None:
        return fused
    return _pytorch_causal_conv(x, weight, bias, state, width)


def _causal_conv1d(x_t, weight, bias, state, width):
    """Fused conv. Multi-token chunks with a state use ``causal_conv1d_fn(initial_states=...)``."""
    if width == 1 or not x_t.is_cuda or active_ssm_backend() != "mamba_ssm":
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
            new_state = context[:, :, -(width - 1) :].contiguous()
        if state is not None and new_state is not state and state.shape == new_state.shape:
            state.copy_(new_state)
            new_state = state
        return y.transpose(1, 2), new_state
    except Exception:
        return None
