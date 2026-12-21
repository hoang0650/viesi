"""Deterministic zeta ordinates shared by the optional position and state paths."""
from __future__ import annotations

from functools import lru_cache

import torch

from .riemann_priors import _ZETA_GAMMA_LIST


@lru_cache(maxsize=len(_ZETA_GAMMA_LIST))
def _ordinate(index: int) -> float:
    """Use the same eight decimal places with and without mpmath."""
    saved = _ZETA_GAMMA_LIST[index]
    try:
        import mpmath
    except ImportError:
        return saved
    with mpmath.workdps(20):
        measured = float(mpmath.zetazero(index + 1).imag)
    if abs(measured - saved) > 5.01e-9:
        raise ValueError(f"Invalid stored zeta ordinate at index {index + 1}")
    return saved


def zeta_ordinates(count: int) -> torch.Tensor:
    """Return a fresh CPU float64 vector. No extrapolation beyond stored zeros."""
    if type(count) is not int or not 1 <= count <= len(_ZETA_GAMMA_LIST):
        raise ValueError(f"Expected 1 to {len(_ZETA_GAMMA_LIST)} ordinates")
    return torch.tensor([_ordinate(i) for i in range(count)], dtype=torch.float64, device="cpu")
