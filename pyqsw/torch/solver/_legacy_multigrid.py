"""Compatibility shim for ``pyqcu.torch.solver._legacy_multigrid``.

The Sunway port keeps the Torch reference implementation in
:mod:`pyqsw.qsw.torch_backend`; this module only re-exports the names the
upstream private module exposes.  The CUDA bindings (``qcu``/``define``) are
N/A on the SW backend and remain lazy placeholders whose ``_module`` stays
``None`` so importing this module never pulls in a CUDA binding.
"""
from __future__ import annotations

from ...qsw.torch_backend import (
    LegacyMultigrid as LegacyMultigrid,
    LegacyMultigridConfig as LegacyMultigridConfig,
    _CachedLegacyCoarseOperator as _CachedLegacyCoarseOperator,
    _LazyGalerkinOperator as _LazyGalerkinOperator,
    load_legacy_mg_assets_torch as load_legacy_mg_assets,
)

# Upstream exposes these module attributes (tests/callers may monkeypatch
# tools/operator hooks).  Re-export the local equivalents for import parity.
from ... import tools as tools
from ...torch import dslash as dslash


class _LazyCudaBinding:
    """Fail-closed placeholder for the N/A CUDA ``qcu``/``define`` binding."""

    def __init__(self, name: str):
        self._name = name
        self._module = None

    def _load(self):
        raise RuntimeError(
            f"PYQSW::TORCH_SOLVER::LEGACY_MULTIGRID:\n CUDA binding "
            f"{self._name!r} is N/A on the SW backend; use pyqsw.qsw")

    def __getattr__(self, name: str):
        return getattr(self._load(), name)


qcu = _LazyCudaBinding("qcu")
define = _LazyCudaBinding("define")

__all__ = [
    "LegacyMultigrid",
    "LegacyMultigridConfig",
    "_CachedLegacyCoarseOperator",
    "_LazyGalerkinOperator",
    "load_legacy_mg_assets",
    "qcu",
    "define",
]
