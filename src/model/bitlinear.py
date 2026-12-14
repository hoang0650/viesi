from __future__ import annotations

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


def pack_ternary_weights(w_ternary: torch.Tensor) -> torch.Tensor:
    """Pack ternary {-1, 0, 1} matrix (out_f, in_f) into uint8 (out_f, in_f // 4)."""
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
    """Unpack uint8 (out_f, padded_in // 4) back to (out_f, orig_in_features) in target dtype."""
    b0 = (w_packed & 0x03).to(dtype) - 1.0
    b1 = ((w_packed >> 2) & 0x03).to(dtype) - 1.0
    b2 = ((w_packed >> 4) & 0x03).to(dtype) - 1.0
    b3 = ((w_packed >> 6) & 0x03).to(dtype) - 1.0
    unpacked = torch.stack([b0, b1, b2, b3], dim=-1).flatten(start_dim=1)
    return unpacked[:, :orig_in_features].contiguous()


if HAS_TRITON:
    @triton.jit
    def _bitlinear_unpack_gemm_kernel(
        x_ptr,
        w_packed_ptr,
        scale_ptr,
        out_ptr,
        M,
        N,
        K_PACKED,
        ORIG_K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KP: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for kp_start in range(0, K_PACKED, BLOCK_KP):
            offs_kp = kp_start + tl.arange(0, BLOCK_KP)
            mask_kp = offs_kp < K_PACKED

            # (BLOCK_N, BLOCK_KP) -> transpose to (BLOCK_KP, BLOCK_N)
            w_bytes = tl.load(
                w_packed_ptr + offs_n[None, :] * stride_wn + offs_kp[:, None] * stride_wk,
                mask=(offs_n[None, :] < N) & mask_kp[:, None],
                other=1,
            )
            w0 = ((w_bytes & 0x03).to(tl.float32) - 1.0)
            w1 = (((w_bytes >> 2) & 0x03).to(tl.float32) - 1.0)
            w2 = (((w_bytes >> 4) & 0x03).to(tl.float32) - 1.0)
            w3 = (((w_bytes >> 6) & 0x03).to(tl.float32) - 1.0)

            base_k = offs_kp * 4
            for sub_idx, w_sub in enumerate((w0, w1, w2, w3)):
                k_idx = base_k + sub_idx
                k_mask = (k_idx < ORIG_K) & mask_kp
                x_tile = tl.load(
                    x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
                    mask=(offs_m[:, None] < M) & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(x_tile, w_sub)

        scale_val = tl.load(scale_ptr)
        out_tile = (acc * scale_val).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            out_tile,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


class BitLinear(nn.Module):
    """High-efficiency BitLinear with 1.58-bit ternary quantization, 2-bit packing, and Triton CUDA path."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        bit_mode: str = "1.58bit",
        use_packed_inference: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bit_mode = bit_mode
        self.use_packed_inference = use_packed_inference
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        self.register_buffer("packed_weight", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("weight_scale", torch.ones(1, dtype=torch.float32), persistent=False)
        self._packed_dirty = True

    def _quantize_ternary(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = w.abs().mean().clamp(min=1e-5)
        w_q = (w / scale).round().clamp(-1.0, 1.0)
        return w_q, scale

    def refresh_packed_cache(self) -> None:
        with torch.no_grad():
            w_q, scale = self._quantize_ternary(self.weight)
            self.packed_weight = pack_ternary_weights(w_q).to(self.weight.device)
            self.weight_scale = scale.to(device=self.weight.device, dtype=torch.float32).reshape(1)
            self._packed_dirty = False

    def train(self, mode: bool = True) -> "BitLinear":
        super().train(mode)
        if not mode:
            self._packed_dirty = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bit_mode != "1.58bit" or self.training or not self.use_packed_inference:
            if self.bit_mode == "1.58bit":
                w_q, scale = self._quantize_ternary(self.weight)
                w_eff = (w_q - self.weight.detach() + self.weight) * scale.to(self.weight.dtype)
            else:
                w_eff = self.weight
            out = F.linear(x, w_eff, self.bias)
            return out

        if self._packed_dirty or self.packed_weight.numel() == 0:
            self.refresh_packed_cache()

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).contiguous()
        m_rows, k_cols = x_2d.shape
        n_cols = self.out_features

        if HAS_TRITON and x_2d.is_cuda and m_rows >= 1:
            out_2d = torch.empty((m_rows, n_cols), device=x_2d.device, dtype=x_2d.dtype)
            block_m = 16
            block_n = 32
            block_kp = 16
            grid = (triton.cdiv(m_rows, block_m), triton.cdiv(n_cols, block_n))
            _bitlinear_unpack_gemm_kernel[grid](
                x_2d,
                self.packed_weight,
                self.weight_scale,
                out_2d,
                m_rows,
                n_cols,
                self.packed_weight.shape[1],
                k_cols,
                x_2d.stride(0),
                x_2d.stride(1),
                self.packed_weight.stride(0),
                self.packed_weight.stride(1),
                out_2d.stride(0),
                out_2d.stride(1),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_KP=block_kp,
            )
            if self.bias is not None:
                out_2d = out_2d + self.bias.to(dtype=out_2d.dtype)
            return out_2d.reshape(*orig_shape[:-1], n_cols)

        w_unpacked = unpack_ternary_weights(self.packed_weight, self.in_features, x_2d.dtype)
        w_eff = w_unpacked * self.weight_scale.to(x_2d.dtype)
        out_2d = F.linear(x_2d, w_eff, self.bias)
        return out_2d.reshape(*orig_shape[:-1], n_cols)
