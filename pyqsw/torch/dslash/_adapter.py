"""Torch adapter for the backend-neutral LinearOperator protocol.

Compatibility shim for upstream ``pyqcu.torch.dslash._adapter``.  The
implementation lives in :mod:`pyqsw.qsw.torch_backend`; this module re-exports
the class (preserving its defining module for identity checks) and the
historical private helpers.
"""
from __future__ import annotations

from ...qsw import torch_backend as _tb

TorchLinearOperator = _tb.TorchLinearOperator
_gamma5_apply = _tb._gamma5_apply_torch


def _dtype_name(dtype) -> str:
    names = {
        _tb.torch.complex64: "c64",
        _tb.torch.complex128: "c128",
    }
    try:
        return names[dtype]
    except KeyError as error:
        raise TypeError(
            "operator supports complex64 or complex128 only") from error


__all__ = ["TorchLinearOperator"]
