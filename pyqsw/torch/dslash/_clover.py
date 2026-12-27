"""Clover-term construction, inversion and application for the Torch backend.

Compatibility module for upstream ``pyqcu.torch.dslash._clover``; delegates to
the Sunway Torch reference implementation in
:mod:`pyqsw.qsw.torch_backend`.
"""
from __future__ import annotations

from ...qsw import torch_backend as _tb


def make_clover(U, kappa=0.1, u_0=1.0, support_parallel=False,
                verbose=False, csw=1.0):
    return _tb.make_clover(U, kappa=kappa, u_0=u_0,
                           support_parallel=support_parallel,
                           verbose=verbose, csw=csw)


def add_I(clover_term, verbose=False):
    return _tb.add_I(clover_term, verbose=verbose)


def cut_I(clover_term, verbose=False):
    return _tb.cut_I(clover_term, verbose=verbose)


def inverse(clover_term, verbose=False):
    return _tb.inverse(clover_term, verbose=verbose)


def give_clover(src, clover_term, verbose=False):
    return _tb.give_clover(src, clover_term, verbose=verbose)


def give_clover_ee(src_e, clover_e):
    return _tb.give_clover_ee_torch(src_e, clover_e)


def give_clover_oo(src_o, clover_o):
    return _tb.give_clover_oo_torch(src_o, clover_o)


__all__ = [
    "make_clover",
    "add_I",
    "cut_I",
    "inverse",
    "give_clover",
    "give_clover_ee",
    "give_clover_oo",
]
