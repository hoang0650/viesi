"""Path-insert entry point (``sys.path.insert(0, "src"); import viesi``).

The installed package loads ``src/__init__.py``. This module stays so the
historical snippet keeps working, and re-exports the same public names.
"""

try:
    from .model.mamba2_block import ensure_long_horizon_ssm_heads_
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
except ImportError:
    from model.mamba2_block import ensure_long_horizon_ssm_heads_
    from model import (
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
