"""PyQCU-compatible Torch backend namespace (SW port).

Subpackages lazily mirror the public upstream layout while delegating to the
local torch reference implementation in :mod:`pyqsw.qsw.torch_backend`.
"""
from importlib import import_module
_SUBPACKAGES={"dslash","smear","solver","tools"}
def __getattr__(name):
    if name in _SUBPACKAGES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module 'pyqsw.torch' has no attribute {name!r}")
__all__=["dslash","smear","solver","tools"]
