"""Make ``import viesi`` work from a checkout before ``pip install -e .``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"


def _ensure_viesi() -> None:
    try:
        import viesi.model  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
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
