"""Fail-closed compatibility module for deprecated strict-MG internals.

Strict multigrid and the strict Galerkin/local-windowed builders are
deprecated and N/A in PyQSW (see ``docs/{en,zh}/synchronization.md`` and
``logs/v20261228.txt`` §5).  The module remains importable so upstream private
imports fail with a clear ``NotImplementedError`` instead of an
``ImportError``; no strict hierarchy is built.
"""
from __future__ import annotations

_MESSAGE = (
    "PYQSW::TORCH_SOLVER::STRICT_MULTIGRID:\n strict-MG / strict Galerkin "
    "internals are deprecated and N/A in PyQSW (see logs/v20261228.txt §5)")


class _StrictDeprecated:
    """Placeholder type whose construction fails closed."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MESSAGE)

    @classmethod
    def __class_getitem__(cls, item):
        return cls


def _strict_fail_closed(*args, **kwargs):
    raise NotImplementedError(_MESSAGE)


class StrictTransfer(_StrictDeprecated):
    pass


class StrictCoarseOperator(_StrictDeprecated):
    pass


class StrictMatPCOperator(_StrictDeprecated):
    pass


class Checkerboard(_StrictDeprecated):
    pass


class CompactParityLayout(_StrictDeprecated):
    pass


class CompactParityOperator(_StrictDeprecated):
    pass


class ParitySchurOperator(_StrictDeprecated):
    pass


class QcuStrictAssetBinding(_StrictDeprecated):
    pass


class _Level(_StrictDeprecated):
    pass


class _FineOperator(_StrictDeprecated):
    pass


class _LeftPreconditionedOperator(_StrictDeprecated):
    pass


class _MultigridHierarchy(_StrictDeprecated):
    pass


def __getattr__(name: str):
    """Map any upstream strict helper to a fail-closed placeholder."""
    if name.startswith("_"):
        return _strict_fail_closed
    return _StrictDeprecated


__all__ = [
    "StrictTransfer",
    "StrictCoarseOperator",
    "StrictMatPCOperator",
    "Checkerboard",
    "CompactParityLayout",
    "CompactParityOperator",
    "ParitySchurOperator",
    "QcuStrictAssetBinding",
]
