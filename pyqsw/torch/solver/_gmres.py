"""Compatibility shim for ``pyqcu.torch.solver._gmres``.

The Sunway Torch reference solver lives in :mod:`pyqsw.qsw.torch_backend`;
this module re-exports the public FGMRES wrapper and its historical private
helpers under the upstream module path.
"""
from __future__ import annotations

from . import fgmres as fgmres
from ...qsw.torch_backend import (
    _givens_rotation_torch as _givens_rotation,
    _solve_upper_triangular_torch as _solve_upper_triangular,
)

__all__ = ["fgmres", "_givens_rotation", "_solve_upper_triangular"]
