"""ctypes bridge for the Sunway SW ``cpp/qsw`` native library.

The module mirrors the PyQCU/cuda-qcu flat ABI for the implemented single-rank
operations and exposes ``*Qsw`` entry points plus ``*Qcu`` compatibility aliases.
Tensors may be NumPy arrays or CPU torch tensors; only raw addresses are passed
to C, so callers must provide C-contiguous arrays with the canonical layouts:

* gauge:   ``[2, 3, 3, 4, X, Y, Z, T/2]``
* fermion: ``[4, 3, X, Y, Z, T/2]`` for single-parity Wilson dslash calls, or
  ``[2, 4, 3, X, Y, Z, T/2]`` for whole-field solver calls.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import define

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LIB = _REPO_ROOT / "cpp" / "qsw" / "libpyqsw_qsw.so"
_LL = ctypes.c_longlong
_I = ctypes.c_int

_SIGNATURES = {
    "applyInitQsw": (_LL, _LL, _LL),
    "applyEndQsw": (_LL, _LL),
    "applyWilsonDslashQsw": (_LL,) * 5,
    "testWilsonDslashQsw": (_LL,) * 5,
    "applyWilsonBistabCgQsw": (_LL,) * 5,
    "applyWilsonBistabCgDslashQsw": (_LL,) * 5,
    "applyWilsonCgQsw": (_LL,) * 5,
    "applyWilsonCgDslashQsw": (_LL,) * 5,
    "getCloverBistabCgIterationsQsw": (_LL, _LL),
    "getMpiRankQsw": (),
    "getMpiSizeQsw": (),
    "barrierMpiQsw": (),
    "finalizeMpiQsw": (),
}
_STATUS_FUNCTIONS = {
    "applyInitQsw", "applyEndQsw",
    "applyWilsonDslashQsw", "testWilsonDslashQsw",
    "applyWilsonBistabCgQsw", "applyWilsonBistabCgDslashQsw",
    "applyWilsonCgQsw", "applyWilsonCgDslashQsw",
    "getCloverBistabCgIterationsQsw",
    "getMpiRankQsw", "getMpiSizeQsw", "barrierMpiQsw", "finalizeMpiQsw",
}


class QswUnavailable(RuntimeError):
    """Raised when the Sunway qsw native library cannot be loaded."""


class QswNativeError(RuntimeError):
    """Raised when a native qsw call returns a non-zero status code."""


_LIBRARY: Any = None
_LOAD_FAILURE: str | None = None


def library_path() -> Path:
    requested = os.environ.get("PYQSW_QSW_LIB")
    if requested:
        return Path(requested).expanduser()
    packaged = Path(__file__).resolve().with_name("libpyqsw_qsw.so")
    if packaged.is_file():
        return packaged
    return _DEFAULT_LIB


def _load_library() -> Any:
    global _LIBRARY, _LOAD_FAILURE
    if _LIBRARY is not None:
        return _LIBRARY
    if _LOAD_FAILURE is not None:
        raise QswUnavailable(_LOAD_FAILURE)
    path = library_path()
    if not path.is_file():
        _LOAD_FAILURE = f"qsw native library not found at {path}"
        raise QswUnavailable(_LOAD_FAILURE)
    try:
        lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    except OSError as exc:
        _LOAD_FAILURE = f"failed to load qsw native library {path}: {exc}"
        raise QswUnavailable(_LOAD_FAILURE) from exc
    for name, argtypes in _SIGNATURES.items():
        try:
            fn = getattr(lib, name)
        except AttributeError as exc:
            raise QswUnavailable(f"{path} does not export {name}") from exc
        fn.argtypes = list(argtypes)
        fn.restype = ctypes.c_int if name in _STATUS_FUNCTIONS else None
    _LIBRARY = lib
    return lib


def available() -> bool:
    try:
        _load_library()
    except QswUnavailable:
        return False
    return True


def _abi_array(value: Any) -> Any:
    return getattr(value, "array", value)


def _numel(value: Any) -> int:
    numel = getattr(value, "numel", None)
    if callable(numel):
        return int(numel())
    return int(getattr(value, "size"))


def _pointer(value: Any, name: str = "tensor") -> int:
    """Return a dense CPU tensor/array address for a raw ctypes call."""
    if value is None:
        raise ValueError(f"{name} must not be None")
    if hasattr(value, "data_ptr"):
        device = getattr(value, "device", None)
        if device is not None and str(device) != "cpu":
            raise ValueError(f"{name} must be a CPU tensor, got device={device}")
        if not bool(value.is_contiguous()):
            raise ValueError(f"{name} must be contiguous")
        return int(value.data_ptr())
    array = np.asarray(_abi_array(value))
    if not array.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    return int(array.ctypes.data)


def _table_pointers(params: Any, set_ptrs: Any) -> tuple[int, int]:
    p = _abi_array(params)
    s = _abi_array(set_ptrs)
    if _numel(p) != define._PARAMS_SIZE_:
        raise ValueError(f"params must have {define._PARAMS_SIZE_} entries")
    if _numel(s) != define._SET_PTRS_SIZE_:
        raise ValueError(f"set_ptrs must have {define._SET_PTRS_SIZE_} entries")
    if getattr(p, "dtype", None) is None or "int32" not in str(p.dtype):
        raise ValueError(f"params must be int32, got {getattr(p, 'dtype', None)}")
    if getattr(s, "dtype", None) is None or "int64" not in str(s.dtype):
        raise ValueError(f"set_ptrs must be int64, got {getattr(s, 'dtype', None)}")
    return _pointer(p, "params"), _pointer(s, "set_ptrs")


def _check(status: int, name: str) -> None:
    if status != 0:
        messages = {
            1: "invalid argument",
            2: "out of memory",
            3: "internal SW kernel error",
            4: "operation not implemented in this milestone",
        }
        raise QswNativeError(
            f"{name} failed with status {status} ({messages.get(status, 'unknown')})")


def applyInitQsw(set_ptrs: Any, params: Any, argv: Any) -> None:
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    argv_arr = _abi_array(argv)
    if _numel(argv_arr) != define._ARGV_SIZE_:
        raise ValueError(f"argv must have {define._ARGV_SIZE_} entries")
    _check(_load_library().applyInitQsw(
        set_ptrs_ptr, params_ptr, _pointer(argv_arr, "argv")), "applyInitQsw")


def applyEndQsw(set_ptrs: Any, params: Any) -> None:
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(_load_library().applyEndQsw(set_ptrs_ptr, params_ptr), "applyEndQsw")


def _call_dslash(name: str, out: Any, src: Any, gauge: Any,
                 set_ptrs: Any, params: Any) -> None:
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    fn = getattr(_load_library(), name)
    _check(fn(_pointer(out, "fermion_out"), _pointer(src, "fermion_in"),
              _pointer(gauge, "gauge"), set_ptrs_ptr, params_ptr), name)


def applyWilsonDslashQsw(out, src, gauge, set_ptrs, params) -> None:
    """Apply bare Wilson hopping from the complementary parity into ``out``."""
    _call_dslash("applyWilsonDslashQsw", out, src, gauge, set_ptrs, params)


def testWilsonDslashQsw(out, src, gauge, set_ptrs, params) -> None:
    _call_dslash("testWilsonDslashQsw", out, src, gauge, set_ptrs, params)


def applyWilsonBistabCgQsw(out, src, gauge, set_ptrs, params) -> None:
    _call_dslash("applyWilsonBistabCgQsw", out, src, gauge, set_ptrs, params)


def applyWilsonBistabCgDslashQsw(out, src, gauge, set_ptrs, params) -> None:
    _call_dslash("applyWilsonBistabCgDslashQsw", out, src, gauge, set_ptrs, params)


def applyWilsonCgQsw(out, src, gauge, set_ptrs, params) -> None:
    _call_dslash("applyWilsonCgQsw", out, src, gauge, set_ptrs, params)


def applyWilsonCgDslashQsw(out, src, gauge, set_ptrs, params) -> None:
    _call_dslash("applyWilsonCgDslashQsw", out, src, gauge, set_ptrs, params)


def getCloverBistabCgIterationsQsw(set_ptrs, params) -> int:
    """Return the Krylov iteration count of the last solver call in this slot."""
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(_load_library().getCloverBistabCgIterationsQsw(
        set_ptrs_ptr, params_ptr))


def getMpiRankQsw() -> int:
    """Return this process's MPI rank (initializing SW MPI if needed)."""
    return int(_load_library().getMpiRankQsw())


def getMpiSizeQsw() -> int:
    """Return MPI_COMM_WORLD size (initializing SW MPI if needed)."""
    return int(_load_library().getMpiSizeQsw())


def barrierMpiQsw() -> None:
    _check(_load_library().barrierMpiQsw(), "barrierMpiQsw")


def finalizeMpiQsw() -> None:
    _check(_load_library().finalizeMpiQsw(), "finalizeMpiQsw")


def mpi_rank() -> int:
    return getMpiRankQsw()


def mpi_size() -> int:
    return getMpiSizeQsw()


def mpi_barrier() -> None:
    barrierMpiQsw()


def mpi_finalize() -> None:
    finalizeMpiQsw()


# Compatibility spellings for callers porting pyqcu.qcu code.
applyInitQcu = applyInitQsw
applyEndQcu = applyEndQsw
applyWilsonDslashQcu = applyWilsonDslashQsw
testWilsonDslashQcu = testWilsonDslashQsw
applyWilsonBistabCgQcu = applyWilsonBistabCgQsw
applyWilsonBistabCgDslashQcu = applyWilsonBistabCgDslashQsw
applyWilsonCgQcu = applyWilsonCgQsw
applyWilsonCgDslashQcu = applyWilsonCgDslashQsw
getCloverBistabCgIterationsQcu = getCloverBistabCgIterationsQsw
