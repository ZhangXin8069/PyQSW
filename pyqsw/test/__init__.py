"""Formal ``pyqsw.test`` port: shipped, stdlib-only quick correctness gates.

``pyqsw.test`` is the formal package-installed test port.  It ships in the
sdist, does not import pytest or the non-shipped ``pyqsw.testing`` tree, and
can list its cases without loading heavy backends::

    python -m pyqsw.test --list
    python -m pyqsw.test --check
    python -m pyqsw.test --quick
    python -m pyqsw.test --quick --json

The informal research/performance suite remains under ``pyqsw/testing`` and
is excluded from the sdist.
"""
from __future__ import annotations

from .. import __version__ as _PACKAGE_VERSION
from .cases import CASES
from .common import Case, Result, Test, TestReport

QUICK_LATTICE = (4, 4, 4, 4)
__version__ = _PACKAGE_VERSION

__all__ = [
    "Case",
    "Result",
    "Test",
    "TestReport",
    "CASES",
    "QUICK_LATTICE",
    "__version__",
]
