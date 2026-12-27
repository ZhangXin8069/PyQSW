"""Compatibility module for upstream ``pyqcu.torch.solver._mixed_bistabcg``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb

DEFAULT_MIXED_CHUNK = _tb.DEFAULT_MIXED_CHUNK
mixed_bistabcg = _tb.mixed_bistabcg_torch
mixed_bistabcg_batch = _tb.mixed_bistabcg_batch_torch


def _norm(value):
    from ...torch import tools as torch_tools

    return float(torch_tools.norm(value))


__all__ = ["DEFAULT_MIXED_CHUNK", "mixed_bistabcg", "mixed_bistabcg_batch"]
