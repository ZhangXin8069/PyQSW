"""Fail-closed solver-side alias for deprecated strict Galerkin builders.

Upstream places ``_strict_galerkin.py`` under ``pyqcu.torch.tools``; this
alias keeps the solver-side private path importable as well while failing
closed for every builder call (strict-Galerkin is N/A in PyQSW).
"""
from __future__ import annotations

from ..tools._strict_galerkin import *  # noqa: F401,F403
from ..tools._strict_galerkin import __all__ as __all__
