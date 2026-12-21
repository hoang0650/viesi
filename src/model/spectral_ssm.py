"""Optional paired-real representation of a damped complex SSD recurrence."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .mamba2_block import _scan_chunk


def rotary_frequencies(kind: str, d_state: int) -> torch.Tensor:
    """Fixed angular speeds per state pair, shared across all heads."""
    if d_state < 2 or d_state % 2:
        raise ValueError("Complex state requires an even d_state >= 2")
    pairs = d_state // 2
    if kind == "zeta":
        from ..reasoning.spectral_frequencies import zeta_ordinates

        values = zeta_ordinates(pairs)
    elif kind == "standard":
        values = torch.arange(1, pairs + 1, dtype=torch.float64, device="cpu")
    else:
        raise ValueError("Complex state frequencies must be 'standard' or 'zeta'")
    return (values / values[-1]).float()


def damping(a_log: torch.Tensor) -> torch.Tensor:
    """Bound the real decay rate per head in [1/4, 3/4]."""
    return 0.25 + 0.5 * torch.sigmoid(a_log.float())


def _rotate(pairs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    re, im = pairs[..., ::2], pairs[..., 1::2]
    return torch.stack((re * cos - im * sin, re * sin + im * cos), dim=-1).flatten(-2)


def _decode(x, step, sigma, b, c, omega, state):
    """Rotate the prior cache once. A single step needs no change of frame."""
    h = (step[..., None] * x).unsqueeze(-1) * b[:, None, None]
    if state is not None:
        phase = step[..., None, None] * omega
        prior = _rotate(state, phase.cos(), phase.sin())
        h = h + torch.exp(-step * sigma)[..., None, None] * prior
        if not torch.is_grad_enabled():
            state.copy_(h)
            h = state
    return torch.einsum("bhpn,bn->bhp", h, c).unsqueeze(1), h


def complex_ssd(x, dt, a_log, b, c, skip, dt_bias, omega, state=None):
    """Run the causal scan with the same real cache layout and width as Mamba-2.

    Within each chunk use a frame rotating by phase = omega * cumulative_delta.
    For g_t = R(-phase_t) h_t, the transition of g is a scalar decay, the
    input vector is R(-phase_t) B_t and the readout vector is R(-phase_t) C_t.
    Rotate the carry back to physical coordinates at chunk boundaries only.
    Resetting phase each chunk bounds angle growth over long prompts.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        delta = F.softplus(dt.float() + dt_bias.float())
        sigma = damping(a_log)
        residual = x.float() * skip.float().view(1, 1, -1, 1)
        if x.shape[1] == 1:
            y, h = _decode(x[:, 0].float(), delta[:, 0], sigma, b[:, 0].float(),
                           c[:, 0].float(), omega, state)
            return (y + residual).to(x.dtype), h
        h = state
        pieces = []
        for start in range(0, x.shape[1], 64):
            block = slice(start, start + 64)
            steps = delta[:, block]
            phase = steps.cumsum(dim=1).unsqueeze(-1) * omega
            cos, sin = phase.cos(), phase.sin()
            b_rot = _rotate(b[:, block, None].float(), cos, -sin)
            c_rot = _rotate(c[:, block, None].float(), cos, -sin)
            decay = torch.exp(-steps * sigma)
            drive = (steps[..., None] * x[:, block].float()).unsqueeze(-1)
            hidden = _scan_chunk(decay, drive * b_rot.unsqueeze(-2), h)
            pieces.append(torch.einsum("bthpn,bthn->bthp", hidden, c_rot))
            h = _rotate(hidden[:, -1], cos[:, -1, :, None], sin[:, -1, :, None])
        y = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
        return (y + residual).to(x.dtype), h
