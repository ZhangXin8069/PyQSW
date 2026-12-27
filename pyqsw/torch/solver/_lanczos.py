"""Compatibility module for upstream ``pyqcu.torch.solver._lanczos``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb

tr_lanczos = _tb.tr_lanczos_torch

__all__ = ["tr_lanczos"]
