"""Compatibility module for upstream ``pyqcu.torch.solver._mr``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb


def mr(b, matvec, tol=1e-6, max_iter=1000, x0=None, matvec_dag=None,
       omega=1.0, if_rtol=False, verbose=True, history=None):
    return _tb.mr_torch(
        b, matvec, tol=tol, max_iter=max_iter, x0=x0,
        matvec_dag=matvec_dag, omega=omega, if_rtol=if_rtol,
        verbose=verbose, history=history)


__all__ = ["mr"]
