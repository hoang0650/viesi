"""Compatibility shim for the owner's ``bitlinear_triton`` import.

Triton is optional. `BitLinear` falls back to pure PyTorch when Triton or CUDA
is absent, which is what CPU CI runs.
"""

from .bitlinear import HAS_TRITON, BitLinear, pack_ternary_weights, unpack_ternary_weights

__all__ = [
    "HAS_TRITON",
    "BitLinear",
    "pack_ternary_weights",
    "unpack_ternary_weights",
]
