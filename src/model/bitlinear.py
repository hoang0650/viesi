from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def _ste_round_clip(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """Straight-through estimator for round + clip."""
    rounded = torch.clamp(torch.round(x), min=min_val, max=max_val)
    return x + (rounded - x).detach()


def quantize_weights_ternary(weight: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a weight matrix to ternary ``{-1, 0, +1}`` with a mean-abs scale."""
    scale = weight.detach().abs().mean().clamp_min(eps)
    q_w = _ste_round_clip(weight / scale, -1.0, 1.0)
    return q_w, scale


def quantize_weights_int_n(weight: torch.Tensor, num_bits: int, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-tensor weight quantization for ``num_bits >= 2``."""
    q_max = float((1 << (num_bits - 1)) - 1)
    scale = (weight.detach().abs().max() / q_max).clamp_min(eps)
    q_w = _ste_round_clip(weight / scale, -q_max, q_max)
    return q_w, scale


def quantize_activations_int_n(x: torch.Tensor, num_bits: int = 8, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token absmax activation quantization with STE."""
    q_max = float((1 << (num_bits - 1)) - 1)
    max_abs = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    scale = max_abs / q_max
    q_x = _ste_round_clip(x / scale, -q_max, q_max)
    return q_x, scale


def pack_ternary_weights(w_ternary: torch.Tensor) -> torch.Tensor:
    """Pack ternary ``{-1, 0, 1}`` of shape ``(out, in)`` into uint8 ``(out, ceil(in / 4))``."""
    out_f, in_f = w_ternary.shape
    pad = (4 - (in_f % 4)) % 4
    if pad > 0:
        w_ternary = F.pad(w_ternary, (0, pad), value=0.0)
        in_f = w_ternary.shape[1]
    w_shifted = (w_ternary.to(torch.int8) + 1).to(torch.uint8)
    w_reshaped = w_shifted.view(out_f, in_f // 4, 4)
    packed = (
        w_reshaped[..., 0]
        | (w_reshaped[..., 1] << 2)
        | (w_reshaped[..., 2] << 4)
        | (w_reshaped[..., 3] << 6)
    )
    return packed.contiguous()


def unpack_ternary_weights(w_packed: torch.Tensor, orig_in_features: int, dtype: torch.dtype) -> torch.Tensor:
    """Unpack uint8 weights back to ``(out, orig_in_features)``."""
    b0 = (w_packed & 0x03).to(dtype) - 1.0
    b1 = ((w_packed >> 2) & 0x03).to(dtype) - 1.0
    b2 = ((w_packed >> 4) & 0x03).to(dtype) - 1.0
    b3 = ((w_packed >> 6) & 0x03).to(dtype) - 1.0
    unpacked = torch.stack((b0, b1, b2, b3), dim=-1).flatten(start_dim=1)
    return unpacked[:, :orig_in_features].contiguous()


def _bits_from_mode(bit_mode: str | None, weight_bits: float) -> tuple[float, str]:
    if bit_mode is None:
        if weight_bits >= 16.0:
            return weight_bits, "fp"
        if abs(weight_bits - 1.58) < 0.2:
            return 1.58, "1.58bit"
        return weight_bits, f"{weight_bits:g}bit"
    mode = bit_mode.strip().lower()
    if mode in {"1.58bit", "1.58", "ternary"}:
        return 1.58, "1.58bit"
    if mode in {"fp", "fp16", "fp32", "none", "16bit", "bf16"}:
        return 16.0, mode
    cleaned = mode.replace("bit", "")
    return float(cleaned), mode


class BitLinear(nn.Module):
    """BitLinear with STE training and a cached packed-weight inference path.

    Eval mode quantizes weights once (ternary values are packed 4-per-byte) and
    reuses them until the weights change. Activation quantization still runs
    per forward so outputs match the eager quantizer. The optional Triton GEMM
    stays off unless ``VIESI_BITLINEAR_TRITON=1``; CPU and the default path use
    the unpacked PyTorch matmul, so CI does not need Triton or CUDA.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        weight_bits: float = 1.58,
        act_bits: int = 8,
        eps: float = 1e-5,
        bit_mode: str | None = None,
        use_packed_inference: bool = True,
        quantize_activations: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        resolved_bits, resolved_mode = _bits_from_mode(bit_mode, weight_bits)
        self.weight_bits = resolved_bits
        self.bit_mode = resolved_mode
        self.act_bits = act_bits
        self.eps = eps
        self.use_packed_inference = use_packed_inference
        self.quantize_activations = quantize_activations

        self.norm = nn.RMSNorm(in_features, eps=eps)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.register_buffer("packed_weight", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32), persistent=False)
        self._cached_w_eff: torch.Tensor | None = None
        self._packed_dirty = True
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        self._packed_dirty = True
        self._cached_w_eff = None

    def _quantize_pair(self) -> tuple[torch.Tensor, torch.Tensor]:
        if abs(self.weight_bits - 1.58) < 0.2:
            return quantize_weights_ternary(self.weight, eps=self.eps)
        return quantize_weights_int_n(self.weight, num_bits=max(2, int(round(self.weight_bits))), eps=self.eps)

    def refresh_packed_cache(self) -> None:
        """Quantize the current weight once and store the packed (or dense) cache."""
        if self.weight_bits >= 16.0:
            self._cached_w_eff = self.weight.detach()
            self._packed_dirty = False
            return
        with torch.no_grad():
            if abs(self.weight_bits - 1.58) < 0.2:
                scale = self.weight.detach().abs().mean().clamp_min(self.eps)
                q = torch.round(self.weight.detach() / scale).clamp(-1.0, 1.0)
                packed = pack_ternary_weights(q)
                self.packed_weight = packed
                self.weight_scale = scale.reshape(1).to(dtype=torch.float32)
                unpacked = unpack_ternary_weights(packed, self.in_features, self.weight.dtype)
                self._cached_w_eff = unpacked * self.weight_scale.to(dtype=self.weight.dtype)
            else:
                q, scale = self._quantize_pair()
                self.weight_scale = scale.detach().reshape(1).to(dtype=torch.float32)
                self.packed_weight = torch.empty(0, dtype=torch.uint8, device=self.weight.device)
                self._cached_w_eff = (q * scale).detach().to(dtype=self.weight.dtype)
            self._packed_dirty = False

    def train(self, mode: bool = True) -> "BitLinear":
        super().train(mode)
        if mode:
            self._packed_dirty = True
            self._cached_w_eff = None
        elif self._packed_dirty or self._cached_w_eff is None:
            if not torch.is_inference_mode_enabled():
                self.refresh_packed_cache()
            else:
                self._packed_dirty = True
        return self

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._packed_dirty = True
        self._cached_w_eff = None

    def _apply(self, fn, recurse=True):
        out = super()._apply(fn, recurse=recurse)
        self._packed_dirty = True
        self._cached_w_eff = None
        return out

    def _activation(self, norm_x: torch.Tensor) -> torch.Tensor:
        if not self.quantize_activations or self.weight_bits >= 16.0 or self.act_bits <= 0:
            return norm_x
        q_x, x_scale = quantize_activations_int_n(norm_x, num_bits=self.act_bits, eps=self.eps)
        return q_x * x_scale

    def _eager_weight(self) -> torch.Tensor:
        if self.weight_bits >= 16.0:
            return self.weight
        q_w, w_scale = self._quantize_pair()
        return q_w * w_scale.to(dtype=self.weight.dtype)

    def _cached_weight(self) -> torch.Tensor:
        if (
            self.use_packed_inference
            and not self.training
            and self._cached_w_eff is not None
            and not self._packed_dirty
        ):
            return self._cached_w_eff
        if not self.training and self.use_packed_inference and not torch.is_inference_mode_enabled():
            self.refresh_packed_cache()
            if self._cached_w_eff is not None:
                return self._cached_w_eff
        return self._eager_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm(x)
        x_eff = self._activation(norm_x)
        orig_shape = x_eff.shape
        x_2d = x_eff.reshape(-1, self.in_features)
        w_eff = self._cached_weight()
        out = F.linear(x_2d, w_eff, bias=None)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)
