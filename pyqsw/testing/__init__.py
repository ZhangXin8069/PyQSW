"""Non-shipped tests and release helpers for the placeholder pyqsw package.

This package is excluded from source distributions by ``MANIFEST.in`` and
``setup.py``.
"""


def test_matmul(*args, **kwargs):
    """Upstream-compatible TileLang matmul probe used by optional tests.

    When TileLang is unavailable this raises ``pytest.skip`` (if pytest is
    installed) so the optional test is skipped, matching upstream
    ``pyqcu.testing.test_matmul``.  GPU/DCU/NPU TileLang kernels are N/A on
    the SW backend; the SW native contraction backend is ``pyqsw.einsum``.
    """
    from .._tilelang import import_tilelang

    if import_tilelang() is None:
        try:
            import pytest
        except Exception:
            return None
        pytest.skip("TileLang is unavailable")
    raise NotImplementedError(
        "TileLang GPU/DCU/NPU matmul is N/A in PyQSW; use pyqsw.einsum")
