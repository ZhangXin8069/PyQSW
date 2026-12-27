"""Wilson/Clover operator classes for the Torch backend.

Compatibility module for upstream ``pyqcu.torch.dslash._operator``.  The
classes implemented in :mod:`pyqsw.qsw.torch_backend` are exposed through
factory functions with the upstream constructor arguments.
"""
from __future__ import annotations

from ...qsw import torch_backend as _tb
from ._wilson import _norm_ward  # noqa: F401  (upstream helper namespace)


def hopping(U=None, kappa=0.1, u_0=1.0, support_parity=False,
            parity_only=False, boundary_phase=None, t_boundary=None):
    return _tb.HoppingTorch(U=U, kappa=kappa, u_0=u_0,
                            support_parity=support_parity,
                            parity_only=parity_only,
                            boundary_phase=boundary_phase,
                            t_boundary=t_boundary)


def sitting(clover_term=None, clover_ee_inv=None, clover_oo_inv=None,
            support_parity=False, parity_only=False):
    return _tb.SittingTorch(clover_term=clover_term,
                            clover_ee_inv=clover_ee_inv,
                            clover_oo_inv=clover_oo_inv,
                            support_parity=support_parity,
                            parity_only=parity_only)


def operator(U=None, clover_term=None, clover_ee_inv=None,
             clover_oo_inv=None, fine_hopping=None, fine_sitting=None,
             local_ortho_null_vecs=None, kappa=0.1, u_0=1.0,
             support_parity=False, parity_only=False, verbose=True,
             boundary_phase=None, t_boundary=None):
    return _tb.OperatorTorch(
        U=U, clover_term=clover_term, clover_ee_inv=clover_ee_inv,
        clover_oo_inv=clover_oo_inv, fine_hopping=fine_hopping,
        fine_sitting=fine_sitting,
        local_ortho_null_vecs=local_ortho_null_vecs,
        kappa=kappa, u_0=u_0, support_parity=support_parity,
        parity_only=parity_only, verbose=verbose,
        boundary_phase=boundary_phase, t_boundary=t_boundary)


__all__ = ["hopping", "sitting", "operator"]
