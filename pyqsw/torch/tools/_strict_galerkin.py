"""Fail-closed compatibility module for deprecated strict Galerkin builders.

Strict Galerkin and local-windowed strict builders are deprecated/N/A in
PyQSW (``logs/v20261228.txt`` §5).  The module is importable for upstream
private-path compatibility, while every builder entry point raises a clear
``NotImplementedError``.
"""
from __future__ import annotations

STRICT_GALERKIN_SCHEMA = "pyqcu.strict_galerkin"
STRICT_GALERKIN_SCHEMA_VERSION = 1
_MESSAGE = (
    "PYQSW::TORCH_TOOLS::STRICT_GALERKIN:\n strict Galerkin builders are "
    "deprecated and N/A in PyQSW (see docs/{en,zh}/synchronization.md)")


class StrictGalerkinResult:
    """Placeholder result type; construction fails closed."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MESSAGE)


def strict_galerkin_memory_model(*args, **kwargs):
    raise NotImplementedError(_MESSAGE)


def strict_galerkin_colored_memory_model(*args, **kwargs):
    raise NotImplementedError(_MESSAGE)


def apply_strict_links(*args, **kwargs):
    raise NotImplementedError(_MESSAGE)


def build_strict_galerkin(*args, **kwargs):
    raise NotImplementedError(_MESSAGE)


def build_strict_galerkin_colored(*args, **kwargs):
    raise NotImplementedError(_MESSAGE)


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(name)
    def _fail(*args, **kwargs):
        raise NotImplementedError(_MESSAGE)
    return _fail


__all__ = [
    "STRICT_GALERKIN_SCHEMA",
    "STRICT_GALERKIN_SCHEMA_VERSION",
    "StrictGalerkinResult",
    "strict_galerkin_memory_model",
    "strict_galerkin_colored_memory_model",
    "apply_strict_links",
    "build_strict_galerkin",
    "build_strict_galerkin_colored",
]
