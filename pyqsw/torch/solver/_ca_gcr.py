"""Compatibility module for upstream ``pyqcu.torch.solver._ca_gcr``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb

_mg_gram_solve = _tb._ca_gcr_gram_solve
ca_gcr = _tb.ca_gcr_torch


def _is_finite(value: complex) -> bool:
    return bool(abs(value) == abs(value) and abs(value) != float("inf"))


__all__ = ["ca_gcr"]
