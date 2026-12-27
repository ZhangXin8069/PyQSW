"""Compatibility module for upstream ``pyqcu.torch.solver._cacg``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb


def cacg(b, matvec, tol=1e-6, max_iter=1000, x0=None, n_krylov=8,
         if_rtol=False, verbose=True, history=None):
    return _tb.cacg_torch(
        b, matvec, tol=tol, max_iter=max_iter, x0=x0, n_krylov=n_krylov,
        if_rtol=if_rtol, verbose=verbose, history=history)


__all__ = ["cacg"]
