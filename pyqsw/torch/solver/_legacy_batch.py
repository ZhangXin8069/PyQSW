"""Compatibility module for upstream ``pyqcu.torch.solver._legacy_batch``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb

solve_batch_tensors = _tb.solve_batch_tensors_torch
solve_batch_sources = _tb.solve_batch_sources_torch

__all__ = ["solve_batch_tensors", "solve_batch_sources"]
