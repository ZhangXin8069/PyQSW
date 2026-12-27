"""Compatibility module for upstream ``pyqcu.torch.solver._bistabcg``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb


def bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False,
             verbose=True, history=None):
    return _tb.bistabcg_torch(
        b, matvec, tol=tol, max_iter=max_iter, x0=x0, if_rtol=if_rtol,
        verbose=verbose, history=history)


def bistabcg_history(b, matvec, tol=1e-6, max_iter=2000, if_rtol=False):
    return _tb.bistabcg_history_torch(
        b, matvec, tol=tol, max_iter=max_iter, if_rtol=if_rtol)


__all__ = ["bistabcg", "bistabcg_history"]
