"""Compatibility module for upstream ``pyqcu.torch.solver._two_stage``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb

DEFAULT_STAGE_ATOL = 1.0e-6
solve_two_stage = _tb.solve_two_stage_torch

__all__ = ["solve_two_stage"]
