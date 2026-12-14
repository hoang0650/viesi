from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ste_round_clip(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """Straight-Through Estimator (STE) for round + clip."""
    rounded = torch.clamp(torch.round(x), min=min_val, max=max_val)
    return x + (rounded - x).detach()


def quantize_weights_ternary(weight: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize weight matrix into ternary values {-1, 0, +1} with mean-abs scale."""
    scale = weight.detach().abs().mean().clamp_min(eps)
    scaled_w = weight / scale
    q_w = _ste_round_clip(scaled_w, -1.0, 1.0)
    return q_w, scale


def quantize_weights_int_n(weight: torch.Tensor, num_bits: int, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-tensor weight quantization for num_bits >= 2."""
    q_max = float((1 << (num_bits - 1)) - 1)
    scale = (weight.detach().abs().max() / q_max).clamp_min(eps)
    q_w = _ste_round_clip(weight / scale, -q_max, q_max)
    return q_w, scale


def quantize_activations_int_n(x: torch.Tensor, num_bits: int = 8, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token absmax quantization for activations using STE."""
    q_max = float((1 << (num_bits - 1)) - 1)
    max_abs = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    scale = max_abs / q_max
    q_x = _ste_round_clip(x / scale, -q_max, q_max)
    return q_x, scale


class BitLinear(nn.Module):
    """Configurable BitLinear layer supporting 1.58-bit ternary, 4-bit, 8-bit, or unquantized mode."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        weight_bits: float = 1.58,
        act_bits: int = 8,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.eps = eps

        self.norm = nn.RMSNorm(in_features, eps=eps)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm(x)

        if self.weight_bits >= 16.0:
            w_eff = self.weight
            x_eff = norm_x
        else:
            if self.act_bits > 0:
                q_x, x_scale = quantize_activations_int_n(norm_x, num_bits=self.act_bits, eps=self.eps)
                x_eff = q_x * x_scale
            else:
                x_eff = norm_x

            if abs(self.weight_bits - 1.58) < 0.2:
                q_w, w_scale = quantize_weights_ternary(self.weight, eps=self.eps)
                w_eff = q_w * w_scale
            else:
                q_w, w_scale = quantize_weights_int_n(self.weight, num_bits=int(round(self.weight_bits)), eps=self.eps)
                w_eff = q_w * w_scale

        out = F.linear(x_eff, w_eff, bias=None)
        if self.bias is not None:
            out = out + self.bias
        return out
