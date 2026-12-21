"""A gated positional score for Global MLA, independent of content rotation."""
from __future__ import annotations

import math
import random

import torch
import torch.nn as nn

from ..reasoning.spectral_frequencies import zeta_ordinates


def _frequencies(kind, dim, base, scale):
    if type(dim) is not int or dim < 4 or dim % 2:
        raise ValueError("Spectral RoPE needs an even dimension of at least four")
    if not math.isfinite(base) or base <= 1 or not math.isfinite(scale) or scale < 1:
        raise ValueError("Expected a finite RoPE base > 1 and position scale >= 1")
    # Partition the same log-frequency interval by n positive spacings.
    # The ordinary grid has exponents i/n, including zero and excluding one.
    n = dim // 2
    if kind == "standard":
        grid = torch.arange(n + 1, device="cpu", dtype=torch.float64)
    elif kind == "random":
        # sqrt(m² + 1) is irrational for positive integer m. Local RNG keeps
        # model initialization identical for the three frequency schedules.
        rng = random.Random(7351)
        steps = [math.sqrt(rng.randint(1, 1000) ** 2 + 1) for _ in range(n)]
        grid = torch.tensor([0., *steps], device="cpu", dtype=torch.float64).cumsum(0)
    elif kind == "zeta":
        zeros = zeta_ordinates(n + 1)
        grid = zeros - zeros[0]
    else:
        raise ValueError("Unknown spectral RoPE schedule")
    # Set scale = target_length / training_length for linear interpolation.
    # It stays fixed across chunks, including a growing decode cache.
    return tuple((base ** (-grid[:-1] / grid[-1]) / scale).tolist())


class ZetaSpectralRoPE(nn.Module):
    """Append gated Q and shared K coordinates for the positional dot product.

    Content Q, K, V and the cached latent are unchanged. K positions can be
    reconstructed from any latent page with its absolute offset. Tables are
    lazily precomputed in FP32 and shared across heads, never checkpointed.
    """

    def __init__(self, hidden_size, latent_dim, num_heads, *, dim=8, kind="zeta",
                 base=10000., scale=1., device=None, dtype=None):
        super().__init__()
        self.dim = dim
        self.heads = num_heads
        self.frequencies = _frequencies(kind, dim, base, scale)
        self.q_pe = nn.Linear(hidden_size, num_heads * dim, bias=False, device=device, dtype=dtype)
        self.k_pe = nn.Linear(latent_dim, dim, bias=False, device=device, dtype=dtype)
        self.alpha = nn.Parameter(torch.full((num_heads,), -4., device=device, dtype=torch.float32))
        self.register_buffer("cos", None, persistent=False)
        self.register_buffer("sin", None, persistent=False)

    def _apply(self, fn, recurse=True):
        # Drop computed tables when changing dtype/device or materializing a
        # meta model. Preserve the gate and its gradients without BF16 rounding.
        self.cos = self.sin = None

        def convert(t):
            result = fn(t)
            if (t is self.alpha or t is self.alpha.grad) and result.dtype != torch.float32:
                return t.to(device=result.device, dtype=torch.float32)
            return result

        return super()._apply(convert, recurse=recurse)

    @torch.inference_mode(False)
    def _precompute(self, end, device):
        # Compute angles once in FP64 to avoid phase drift at large offsets.
        # Ordinary tensors also support training after an inference-mode prefill.
        length = max(4096, 1 << (end - 1).bit_length())
        inv = torch.tensor(self.frequencies, device=device, dtype=torch.float64)
        angles = torch.outer(torch.arange(length, device=device, dtype=torch.float64), inv)
        self.cos, self.sin = angles.cos().float(), angles.sin().float()

    def _rotate(self, x, offset):
        end = offset + x.size(-2)
        if self.cos is None or self.cos.device != x.device or self.cos.size(0) < end:
            self._precompute(end, x.device)
        c, s = self.cos[offset:end], self.sin[offset:end]
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).to(x.dtype)

    def query(self, hidden, offset):
        q = self.q_pe(hidden).unflatten(-1, (self.heads, self.dim)).transpose(1, 2)
        gate = self.alpha.sigmoid().to(q.dtype)[None, :, None, None]
        return self._rotate(q, offset) * gate

    def key(self, latent, offset):
        k = self._rotate(self.k_pe(latent), offset)
        return k.unsqueeze(1).expand(-1, self.heads, -1, -1)
