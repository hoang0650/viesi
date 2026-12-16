"""Make ``import viesi`` work from a checkout before ``pip install -e .``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"


def _ensure_viesi() -> None:
    # A different wheel in the active venv must not shadow this checkout.
    sys.path.insert(0, str(_SRC.parent))
    spec = importlib.util.spec_from_file_location(
        "viesi",
        _SRC / "__init__.py",
        submodule_search_locations=[str(_SRC)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the viesi package from {_SRC}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["viesi"] = module
    spec.loader.exec_module(module)


_ensure_viesi()


@pytest.fixture(autouse=True)
def _isolate_ssm_backend():
    """Keep the process-global SSM backend cache from leaking across tests."""
    from viesi.model.mamba2_block import reset_ssm_backend_cache

    reset_ssm_backend_cache()
    yield
    reset_ssm_backend_cache()
