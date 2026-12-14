from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba2 as _Mamba2
    HAS_MAMBA2 = True
except ImportError:
    _Mamba2 = None
    HAS_MAMBA2 = False


class FastSSMBlock(nn.Module):
    """High-throughput SSM block using Mamba-2 kernel on CUDA when available, with PyTorch fallback."""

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
