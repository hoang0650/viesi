"""Qwen half-split RoPE with global-only ABF and YaRN interpolation."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LongRoPE:
    theta: float
    factor: float = 1.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    original_context: int = 32768

    def inverse_frequencies(self, dim: int, device):
        # Position i rotates original_context * inv[i] / (2*pi) times in the
        # original context. Interpolate low frequencies, preserve fast ones.
        if dim % 2:
            raise ValueError("Qwen rotary head width must be even")
        indices = torch.arange(dim // 2, device=device, dtype=torch.float32)
        inv = self.theta ** (-2 * indices / dim)
        if self.factor == 1:
            return inv

        def boundary(rotations):
            return dim * math.log(self.original_context / (2 * math.pi * rotations)) / (
                2 * math.log(self.theta)
            )

        low = math.floor(boundary(self.beta_fast))
        high = math.ceil(boundary(self.beta_slow))
        ramp = ((indices - low) / max(1, high - low)).clamp(0, 1)
        return inv * (1 - ramp + ramp / self.factor)

    def __call__(self, x, offset):
        # Build only the requested range, including one-token decode. Keep
        # phases fp32 even under autocast and when the model is on meta first.
        positions = torch.arange(x.shape[-2], device=x.device, dtype=torch.long) + offset
        inv = self.inverse_frequencies(x.shape[-1], x.device)
        phase = positions.float()[:, None] * inv[None, :]
        gain = 1.0 + 0.1 * math.log(self.factor)
        cos, sin = phase.cos() * gain, phase.sin() * gain
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)
