"""Compatibility module for upstream ``pyqcu.torch.solver._mixed_mg``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb

MixedPrecisionVCycle = _tb.MixedPrecisionVCycle_torch
LegacyCyclePreconditioner = _tb.LegacyCyclePreconditioner_torch
_mr_smooth = _tb._mixed_mg_mr_smooth
_coarse_mr_solve = _tb._mixed_mg_coarse_mr_solve


def _vdot(left, right):
    return _tb._vdot_compat(left.reshape(-1), right.reshape(-1))


__all__ = ["LegacyCyclePreconditioner", "MixedPrecisionVCycle"]
