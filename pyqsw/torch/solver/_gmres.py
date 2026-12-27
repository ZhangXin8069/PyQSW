"""Compatibility module for upstream ``pyqcu.torch.solver._gmres``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb
from ...qsw.torch_backend import (
    _givens_rotation_torch as _givens_rotation,
    _solve_upper_triangular_torch as _solve_upper_triangular,
)


def fgmres(b, matvec, tol=1e-6, max_iter=1000, restart=30, x0=None,
           precond=None, if_rtol=False, verbose=True, history=None,
           stats=None):
    return _tb.fgmres_torch(
        b, matvec, tol=tol, max_iter=max_iter, restart=restart, x0=x0,
        precond=precond, if_rtol=if_rtol, verbose=verbose, history=history,
        stats=stats)


__all__ = ["fgmres", "_givens_rotation", "_solve_upper_triangular"]
