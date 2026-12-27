"""Compatibility shim for ``pyqcu.torch.solver._laplacian_eigen``."""
from __future__ import annotations

from ...qsw.torch_backend import (
    laplacian_eigenpairs_torch as laplacian_eigenpairs,
)

__all__ = ["laplacian_eigenpairs"]
