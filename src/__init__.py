"""Installable VIESI package (``import viesi``)."""

from .model import (
    BitLinear,
    FastSSMBlock,
    HybridBlock,
    HybridBlockConfig,
    MultiHeadLatentAttention,
    RecurrentDepthConfig,
    RecurrentDepthOutput,
    RecurrentHiddenSpaceDepthLoop,
    StepVerifierHead,
    VectorizedBitMoE,
    VerifierOutput,
    ViesiCache,
    ViesiClient,
    ViesiConfig,
    ViesiModel,
    ViesiOutput,
)

from .model.mamba2_block import ensure_long_horizon_ssm_heads_

__version__ = "0.3.9"

__all__ = [
    "ensure_long_horizon_ssm_heads_",
    "__version__",
    "BitLinear",
    "FastSSMBlock",
    "HybridBlock",
    "HybridBlockConfig",
    "MultiHeadLatentAttention",
    "RecurrentDepthConfig",
    "RecurrentDepthOutput",
    "RecurrentHiddenSpaceDepthLoop",
    "StepVerifierHead",
    "VectorizedBitMoE",
    "VerifierOutput",
    "ViesiCache",
    "ViesiClient",
    "ViesiConfig",
    "ViesiModel",
    "ViesiOutput",
]
