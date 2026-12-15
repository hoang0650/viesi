"""Optional verifiable depth and Riemann-hypothesis-inspired priors.

Nothing in this package runs unless a config flag turns it on. Untrained
heads are not a verifier.
"""

from .riemann_priors import (
    ZETA_GAMMA,
    critical_line_penalty,
    gue_log_gas_loss,
    init_mamba2_zeta_,
    zeta_rope_inv_freq,
    zeta_rope_tables,
)
from .verifiable import VerifiableDepth, VerifiableOutput

__all__ = [
    "ZETA_GAMMA",
    "VerifiableDepth",
    "VerifiableOutput",
    "critical_line_penalty",
    "gue_log_gas_loss",
    "init_mamba2_zeta_",
    "zeta_rope_inv_freq",
    "zeta_rope_tables",
]
