"""Compatibility module for upstream ``pyqcu.torch.solver._multishift_cg``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb

multishift_cg = _tb.multishift_cg_torch
multishift_cg_true_residuals = _tb.multishift_cg_true_residuals_torch

__all__ = ["multishift_cg", "multishift_cg_true_residuals"]
