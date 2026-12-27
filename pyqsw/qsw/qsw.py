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
    "applyLaplacianQsw": (_LL,) * 5,
    "applyStoutSmearQsw": (_LL,) * 4 + (_I, ctypes.c_double, _I, _I),
    "applyGaussGaugeQsw": (_LL,) * 3,
    "applyMultigridRestrictQsw": (_LL,) * 5,
    "applyMultigridProLongQsw": (_LL,) * 5,
    "applyMultigridCoarseDslashQsw": (_LL,) * 6,
    "applyMultigridCoarseDslashWideQsw": (_LL,) * 7,
    "applyMultigridACoarseSolveQsw": (_LL,) * 7 + (_I, ctypes.c_double),
    "applyMultigridBuildNullVectorsQsw": ((_LL,) * 8 + (_I,) * 11 +
                                          (ctypes.c_ulonglong, ctypes.c_double)),
    "applyMultigridPhysicalProlongQsw": (_LL,) * 5 + (_I,) * 10,
    "applyMultigridPhysicalRestrictQsw": (_LL,) * 5 + (_I,) * 10,
    "applyMultigridStrictRestrictQsw": (_LL,) * 5 + (_I,) * 11,
    "applyMultigridStrictProLongQsw": (_LL,) * 5 + (_I,) * 11,
    "applyMultigridStrictCoarseQsw": (_LL,) * 6 + (_I,) * 6,
    "applyMultigridStrictMatPCQsw": (_LL,) * 6 + (_I,) * 6,
    "applyMultigridStrictPrepareQsw": (_LL,) * 7 + (_I,) * 6,
    "applyMultigridStrictReconstructQsw": (_LL,) * 8 + (_I,) * 6,
    "applyMultigridStrictFineMatPCQsw": (_LL,) * 9 + (_I,),
    "applyCloverMultigridQsw": (_LL,) * 9,
    "verifyCloverMultigridQsw": (_LL,) * 9,
    "applyCloverMultigridPreconditionerInitQsw": (_LL,) * 9,
    "applyCloverMultigridPreconditionerQsw": (_LL,) * 4,
    "applyCloverMultigridGroupSolveQsw": (_LL,) * 4,
    "applyCloverMultigridMultiRhsQsw": (_LL,) * 6 + (_I, _I),
    "applyCloverMultigridPreconditionerEndQsw": (_LL,) * 2,
    "applyMultigridBuildTransitionStencilQsw": (_LL,) * 9 + (_I,) * 11,
    "applyMultigridBuildTransitionNullVectorsQsw": (
        (_LL,) * 6 + (_I,) * 11 + (ctypes.c_ulonglong, ctypes.c_double)),
    "applyMultigridBuildStencilLocalQsw": (_LL,) * 11 + (_I,) * 12,
    "applyMultigridBuildStencilTaggedQsw": (_LL,) * 11 + (_I,) * 10,
    "applyCloverWideMgFgmresQsw": ((_LL,) * 13 + (_I,) * 10 + (_I,) * 2 +
                                   (ctypes.c_double,) + (_I,) * 2 + (_I,) +
                                   (ctypes.c_double,) + (_LL,) * 4),
    "applyCloverWideMgFgmresBatchQsw": (
        (_LL,) * 13 + (_I,) * 10 + (_I,) * 2 + (ctypes.c_double,) +
        (_I,) * 2 + (_I,) + (ctypes.c_double,) + (_I,) + (_LL,) * 4),
    "qswBuildStencilLocalWithLeft": ((_LL,) * 11 + (_I,) * 12 + (_LL,)),
    "applyMultigridStrictInitQsw": (_LL,) * 2 + (_I,) + (_LL,),
    "applyMultigridStrictEndQsw": (_LL,) * 2,
    "applyMultigridStrictVCycleQsw": (_LL,) * 4 + (_I,) + (_LL,),
    "applyMultigridStrictFgmresQsw": ((_LL,) * 10 + (_I,) * 13 +
                                       (ctypes.c_double,) + (_I,) * 2 +
                                       (ctypes.c_ulonglong,) + (_LL,) * 4),
    "applyMultigridLocalOrthogonalizeQsw": (_LL, _LL) + (_I,) * 11,
    "applyCloverQsw": (_LL,) * 4,
    "applyCloversQsw": (_LL,) * 5,
    "applyCloverDslashQsw": (_LL,) * 5,
    "testCloverDslashQsw": (_LL,) * 5,
    "applyDslashQsw": (_LL,) * 6,
    "applyCloverDiracQsw": (_LL,) * 9,
    "applyCloverBistabCgQsw": (_LL,) * 9,
    "applyCloverBistabCgDslashQsw": (_LL,) * 9,
    "applyCloverBistabCgMultiRhsQsw": (_LL,) * 11 + (_I, _I),
    "applyCloverBistabCgPrepareQsw": (_LL,) * 9,
    "applyCloverBistabCgReconstructQsw": (_LL,) * 10,
    "getMpiRankQsw": (),
    "getMpiSizeQsw": (),
    "getMpiGlobalRankQsw": (),
    "getMpiGlobalSizeQsw": (),
    "getMpiLocalRankQsw": (),
    "getMpiLocalSizeQsw": (),
    "barrierMpiQsw": (),
    "finalizeMpiQsw": (),
}
_STATUS_FUNCTIONS = {
    "applyInitQsw", "applyEndQsw",
    "applyWilsonDslashQsw", "testWilsonDslashQsw",
    "applyWilsonBistabCgQsw", "applyWilsonBistabCgDslashQsw",
    "applyWilsonCgQsw", "applyWilsonCgDslashQsw",
    "getCloverBistabCgIterationsQsw",
    "applyLaplacianQsw",
    "applyStoutSmearQsw",
    "applyGaussGaugeQsw",
    "applyMultigridRestrictQsw", "applyMultigridProLongQsw",
    "applyMultigridCoarseDslashQsw",
    "applyMultigridCoarseDslashWideQsw",
    "applyMultigridACoarseSolveQsw",
    "applyMultigridBuildNullVectorsQsw",
    "applyMultigridPhysicalProlongQsw",
    "applyMultigridPhysicalRestrictQsw",
    "applyMultigridStrictRestrictQsw",
    "applyMultigridStrictProLongQsw",
    "applyMultigridStrictCoarseQsw",
    "applyMultigridStrictMatPCQsw",
    "applyMultigridStrictPrepareQsw",
    "applyMultigridStrictReconstructQsw",
    "applyMultigridStrictFineMatPCQsw",
    "applyCloverMultigridQsw",
    "verifyCloverMultigridQsw",
    "applyCloverMultigridPreconditionerInitQsw",
    "applyCloverMultigridPreconditionerQsw",
    "applyCloverMultigridGroupSolveQsw",
    "applyCloverMultigridMultiRhsQsw",
    "applyCloverMultigridPreconditionerEndQsw",
    "applyMultigridBuildTransitionStencilQsw",
    "applyMultigridBuildTransitionNullVectorsQsw",
    "applyMultigridBuildStencilLocalQsw",
    "applyMultigridBuildStencilTaggedQsw",
    "applyCloverWideMgFgmresQsw",
    "applyCloverWideMgFgmresBatchQsw",
    "qswBuildStencilLocalWithLeft",
    "applyMultigridStrictInitQsw",
    "applyMultigridStrictEndQsw",
    "applyMultigridStrictVCycleQsw",
    "applyMultigridStrictFgmresQsw",
    "applyMultigridLocalOrthogonalizeQsw",
    "applyCloverQsw", "applyCloversQsw", "applyCloverDslashQsw",
    "testCloverDslashQsw", "applyDslashQsw", "applyCloverDiracQsw",
    "applyCloverBistabCgQsw", "applyCloverBistabCgDslashQsw",
    "applyCloverBistabCgPrepareQsw", "applyCloverBistabCgReconstructQsw",
    "applyCloverBistabCgMultiRhsQsw",
    "getMpiRankQsw", "getMpiSizeQsw", "getMpiGlobalRankQsw",
    "getMpiGlobalSizeQsw", "getMpiLocalRankQsw", "getMpiLocalSizeQsw",
    "barrierMpiQsw", "finalizeMpiQsw",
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


def applyLaplacianQsw(out, src, gauge, set_ptrs, params) -> None:
    """Apply the 3D colour Laplacian (plan -2, T=1) on rank-local fields."""
    _call_dslash("applyLaplacianQsw", out, src, gauge, set_ptrs, params)


def applyStoutSmearQsw(gauge_out, gauge_in, set_ptrs, params,
                       nstep: int = 1, rho: float = 0.12,
                       dir_ignore: int = 4,
                       staple_convention: str | int = "quda") -> None:
    """Apply Stout gauge smearing to a compact gauge field.

    ``gauge_out``/``gauge_in`` use the canonical ``[2,3,3,4,X,Y,Z,T/2]``
    layout and must not alias when ``nstep`` is odd (the native wrapper
    handles in-place calls through an internal ping-pong buffer).  The
    multi-rank path is reserved and currently fails closed.
    """
    if isinstance(staple_convention, str):
        key = staple_convention.lower()
        if key in ("quda", "adjoint"):
            convention = 0
        elif key == "legacy":
            convention = 1
        else:
            raise ValueError(
                "staple_convention must be 'quda' or 'legacy', got "
                f"{staple_convention!r}")
    elif int(staple_convention) in (0, 1):
        convention = int(staple_convention)
    else:
        raise ValueError(
            f"staple_convention must be 'quda' or 'legacy', got "
            f"{staple_convention!r}")
    if int(nstep) < 0:
        raise ValueError(f"nstep must be >= 0, got {nstep}")
    fn = _load_library().applyStoutSmearQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(gauge_out, "gauge_out"),
              _pointer(gauge_in, "gauge_in"),
              set_ptrs_ptr, params_ptr, int(nstep), float(rho),
              int(dir_ignore), convention), "applyStoutSmearQsw")



def _clover_call(name: str, tensors: dict[str, Any], set_ptrs: Any,
                 params: Any) -> None:
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    fn = getattr(_load_library(), name)
    args = [_pointer(value, key) for key, value in tensors.items()]
    _check(fn(*args, set_ptrs_ptr, params_ptr), name)



def applyGaussGaugeQsw(gauge, set_ptrs, params) -> None:
    """Fill compact gauge with deterministic Gaussian SU(3) links (plan -1)."""
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(_load_library().applyGaussGaugeQsw(
        _pointer(gauge, "gauge"), set_ptrs_ptr, params_ptr),
        "applyGaussGaugeQsw")



def applyMultigridRestrictQsw(coarse_out, fine_in, null_vecs, set_ptrs,
                              params) -> None:
    """Apply the local MG restriction R = P^H on fine/e coarse layouts."""
    _clover_call("applyMultigridRestrictQsw",
                 {"coarse_out": coarse_out, "fine_in": fine_in,
                  "null_vecs": null_vecs}, set_ptrs, params)


def applyMultigridProLongQsw(fine_out, coarse_in, null_vecs, set_ptrs,
                             params) -> None:
    """Apply the local MG prolongation P on coarse/e coarse layouts."""
    _clover_call("applyMultigridProLongQsw",
                 {"fine_out": fine_out, "coarse_in": coarse_in,
                  "null_vecs": null_vecs}, set_ptrs, params)


def applyMultigridCoarseDslashQsw(out, src, hopping, sitting, set_ptrs,
                                  params) -> None:
    """Apply the coarse-grid Dirac operator D_c = sitting + hopping."""
    _clover_call("applyMultigridCoarseDslashQsw",
                 {"out": out, "src": src, "hopping": hopping,
                  "sitting": sitting}, set_ptrs, params)


def applyMultigridCoarseDslashWideQsw(out, src, sitting, hop_nn, hop_diag,
                                      set_ptrs, params) -> None:
    """Apply the 33-point coarse MG operator A_c = sitting + nn + diag hops."""
    _clover_call("applyMultigridCoarseDslashWideQsw",
                 {"out": out, "src": src, "sitting": sitting,
                  "hop_nn": hop_nn, "hop_diag": hop_diag}, set_ptrs, params)


def applyMultigridACoarseSolveQsw(x_out, b_in, sitting, hop_nn, hop_diag,
                                   set_ptrs, params, max_iter=100,
                                   tol=1e-6) -> int:
    """Coarse-grid BiCGStab for the 33-point A operator; returns iterations."""
    fn = _load_library().applyMultigridACoarseSolveQsw
    diag_ptr = 0 if hop_diag is None else _pointer(hop_diag, "hop_diag")
    return int(fn(_pointer(x_out, "x_out"), _pointer(b_in, "b_in"),
                  _pointer(sitting, "sitting"),
                  _pointer(hop_nn, "hop_nn"), diag_ptr,
                  _table_pointers(params, set_ptrs)[1],
                  _table_pointers(params, set_ptrs)[0],
                  int(max_iter), float(tol)))


def applyMultigridBuildNullVectorsQsw(
        blocked_out, gauge, clover_even, clover_odd, clover_even_inv,
        clover_odd_inv, set_ptrs, params, E, e, Xf, Yf, Zf, Tf,
        Xc, Yc, Zc, Tc, nv_iters=1, seed=42, nv_tol=1e-2) -> None:
    """Build MG near-null vectors by block-subspace inverse iteration+CGS2."""
    fn = _load_library().applyMultigridBuildNullVectorsQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(blocked_out, "blocked_out"),
              _pointer(gauge, "gauge"),
              _pointer(clover_even, "clover_even"),
              _pointer(clover_odd, "clover_odd"),
              _pointer(clover_even_inv, "clover_even_inv"),
              _pointer(clover_odd_inv, "clover_odd_inv"),
              set_ptrs_ptr, params_ptr, int(E), int(e),
              int(Xf), int(Yf), int(Zf), int(Tf),
              int(Xc), int(Yc), int(Zc), int(Tc),
              int(nv_iters), ctypes.c_ulonglong(int(seed)), float(nv_tol)),
           "applyMultigridBuildNullVectorsQsw")


def applyMultigridPhysicalProlongQsw(fine_out, coarse_in, null_vectors,
                                      set_ptrs, params, E, e, Xf, Yf, Zf, Tf,
                                      Xc, Yc, Zc, Tc) -> None:
    """Physical-coordinate MG prolongation for the full-operator A basis."""
    fn = _load_library().applyMultigridPhysicalProlongQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(fine_out, "fine_out"),
              _pointer(coarse_in, "coarse_in"),
              _pointer(null_vectors, "null_vectors"),
              set_ptrs_ptr, params_ptr, int(E), int(e),
              int(Xf), int(Yf), int(Zf), int(Tf),
              int(Xc), int(Yc), int(Zc), int(Tc)),
           "applyMultigridPhysicalProlongQsw")


def applyMultigridPhysicalRestrictQsw(coarse_out, fine_in, null_vectors,
                                       set_ptrs, params, E, e, Xf, Yf, Zf,
                                       Tf, Xc, Yc, Zc, Tc) -> None:
    """Physical-coordinate MG restriction for the full-operator A basis."""
    fn = _load_library().applyMultigridPhysicalRestrictQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(coarse_out, "coarse_out"),
              _pointer(fine_in, "fine_in"),
              _pointer(null_vectors, "null_vectors"),
              set_ptrs_ptr, params_ptr, int(E), int(e),
              int(Xf), int(Yf), int(Zf), int(Tf),
              int(Xc), int(Yc), int(Zc), int(Tc)),
           "applyMultigridPhysicalRestrictQsw")


def applyMultigridStrictRestrictQsw(coarse_out, fine_in, null_vectors,
                                     set_ptrs, params, E, e,
                                     Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                                     parity) -> None:
    """Strict-MG parity restriction for the deprecated Strict interface."""
    fn = _load_library().applyMultigridStrictRestrictQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(coarse_out, "coarse_out"),
              _pointer(fine_in, "fine_in"),
              _pointer(null_vectors, "null_vectors"),
              set_ptrs_ptr, params_ptr, int(E), int(e),
              int(Xf), int(Yf), int(Zf), int(Tf),
              int(Xc), int(Yc), int(Zc), int(Tc), int(parity)),
           "applyMultigridStrictRestrictQsw")


def applyMultigridStrictProLongQsw(fine_out, coarse_in, null_vectors,
                                    set_ptrs, params, E, e,
                                    Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                                    parity) -> None:
    """Strict-MG parity prolongation for the deprecated Strict interface."""
    fn = _load_library().applyMultigridStrictProLongQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(fine_out, "fine_out"),
              _pointer(coarse_in, "coarse_in"),
              _pointer(null_vectors, "null_vectors"),
              set_ptrs_ptr, params_ptr, int(E), int(e),
              int(Xf), int(Yf), int(Zf), int(Tf),
              int(Xc), int(Yc), int(Zc), int(Tc), int(parity)),
           "applyMultigridStrictProLongQsw")


def applyMultigridStrictCoarseQsw(fermion_out, fermion_in, links,
                                   onsite_pair, set_ptrs, params, E, X, Y, Z,
                                   T, onsite_index) -> None:
    """Strict-MG coarse-grid hopping operator (single-rank or MPI halo)."""
    fn = _load_library().applyMultigridStrictCoarseQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(fermion_out, "fermion_out"),
              _pointer(fermion_in, "fermion_in"),
              _pointer(links, "links"),
              _pointer(onsite_pair, "onsite_pair"),
              set_ptrs_ptr, params_ptr, int(E), int(X), int(Y), int(Z),
              int(T), int(onsite_index)),
           "applyMultigridStrictCoarseQsw")


def applyMultigridStrictMatPCQsw(fermion_out, fermion_in, links, scratch,
                                  set_ptrs, params, E, X, Y, Z, T,
                                  parity) -> None:
    """Strict-MG parity-preserving hopping matpc operator (single-rank or MPI halo)."""
    fn = _load_library().applyMultigridStrictMatPCQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(fermion_out, "fermion_out"),
              _pointer(fermion_in, "fermion_in"),
              _pointer(links, "links"),
              _pointer(scratch, "scratch"),
              set_ptrs_ptr, params_ptr, int(E), int(X), int(Y), int(Z),
              int(T), int(parity)),
           "applyMultigridStrictMatPCQsw")


def applyMultigridStrictPrepareQsw(fermion_out, full_rhs, links,
                                    onsite_pair, scratch, set_ptrs, params,
                                    E, X, Y, Z, T, parity) -> None:
    """Strict-MG prepare: compact opposite parity and base-minus-hop target."""
    fn = _load_library().applyMultigridStrictPrepareQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(fermion_out, "fermion_out"),
              _pointer(full_rhs, "full_rhs"),
              _pointer(links, "links"),
              _pointer(onsite_pair, "onsite_pair"),
              _pointer(scratch, "scratch"),
              set_ptrs_ptr, params_ptr, int(E), int(X), int(Y), int(Z),
              int(T), int(parity)),
           "applyMultigridStrictPrepareQsw")


def applyMultigridStrictReconstructQsw(full_out, full_rhs, target_solution,
                                        links, onsite_pair, scratch,
                                        set_ptrs, params,
                                        E, X, Y, Z, T, parity) -> None:
    """Strict-MG reconstruct: join solved parity with hopping remainder."""
    fn = _load_library().applyMultigridStrictReconstructQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(full_out, "full_out"),
              _pointer(full_rhs, "full_rhs"),
              _pointer(target_solution, "target_solution"),
              _pointer(links, "links"),
              _pointer(onsite_pair, "onsite_pair"),
              _pointer(scratch, "scratch"),
              set_ptrs_ptr, params_ptr, int(E), int(X), int(Y), int(Z),
              int(T), int(parity)),
           "applyMultigridStrictReconstructQsw")


def applyMultigridStrictFineMatPCQsw(fermion_out, fermion_in, gauge,
                                      clover_ee, clover_oo, clover_ee_inv,
                                      clover_oo_inv, set_ptrs, params,
                                      parity) -> None:
    """Strict-MG fine parity MATPC (odd/even Schur preconditioned action)."""
    fn = _load_library().applyMultigridStrictFineMatPCQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    _check(fn(_pointer(fermion_out, "fermion_out"),
              _pointer(fermion_in, "fermion_in"),
              _pointer(gauge, "gauge"),
              _pointer(clover_ee, "clover_ee"),
              _pointer(clover_oo, "clover_oo"),
              _pointer(clover_ee_inv, "clover_ee_inv"),
              _pointer(clover_oo_inv, "clover_oo_inv"),
              set_ptrs_ptr, params_ptr, int(parity)),
           "applyMultigridStrictFineMatPCQsw")


def applyMultigridLocalOrthogonalizeQsw(flat_in, blocked_out, E, e,
                                        Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                                        data_type) -> None:
    """Block-local CGS2 orthonormalization of E MG null vectors."""
    fn = _load_library().applyMultigridLocalOrthogonalizeQsw
    _check(fn(_pointer(flat_in, "flat_in"),
              _pointer(blocked_out, "blocked_out"),
              int(E), int(e), int(Xf), int(Yf), int(Zf), int(Tf),
              int(Xc), int(Yc), int(Zc), int(Tc), int(data_type)),
           "applyMultigridLocalOrthogonalizeQsw")


def applyCloverMultigridQsw(fermion_out, fermion_in, gauge, clover_ee,
                             clover_oo, clover_ee_inv, clover_oo_inv,
                             set_ptrs, params) -> None:
    """Legacy Clover MG solve entry.

    levels=2 routes the compact odd-Schur system through the native two-level
    wide 33-point MG FGMRES engine (coarse assets from
    ``set_ptrs[30..33]`` and ``_MG_LEVEL1_*`` params).  levels=1 is the
    upstream fine-only reference solve (fine Clover BiCGStab); levels>2 fail
    closed.  ``verifyCloverMultigridQsw`` still checks the coarse-transfer /
    Galerkin consistency.
    """
    _clover_call("applyCloverMultigridQsw",
                 {"fermion_out": fermion_out, "fermion_in": fermion_in,
                  "gauge": gauge, "clover_ee": clover_ee,
                  "clover_oo": clover_oo,
                  "clover_ee_inv": clover_ee_inv,
                  "clover_oo_inv": clover_oo_inv}, set_ptrs, params)


def verifyCloverMultigridQsw(fermion_out, fermion_in, gauge, clover_ee,
                              clover_oo, clover_ee_inv, clover_oo_inv,
                              set_ptrs, params) -> int:
    """Verify Legacy-MG assets and fine preconditioned Clover consistency (0/1/2).

    Prefers the compact odd-Schur asset layout used by real builders (fine
    null ``[E,12,X,Y,Z,T/2]``, odd Schur ``S_1`` for the parent Galerkin
    check, MPI halo aware), then falls back to the historical full-time
    identity-state layout for backward compatibility.
    """
    fn = _load_library().verifyCloverMultigridQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(fermion_out, "fermion_out"),
                  _pointer(fermion_in, "fermion_in"),
                  _pointer(gauge, "gauge"),
                  _pointer(clover_ee, "clover_ee"),
                  _pointer(clover_oo, "clover_oo"),
                  _pointer(clover_ee_inv, "clover_ee_inv"),
                  _pointer(clover_oo_inv, "clover_oo_inv"),
                  set_ptrs_ptr, params_ptr))


def applyCloverMultigridPreconditionerInitQsw(
        fermion_out, fermion_in, gauge, clover_ee, clover_oo,
        clover_ee_inv, clover_oo_inv, set_ptrs, params) -> int:
    """Initialize persistent Legacy Clover MG state for V-cycle/group/RHS use.

    The hierarchy fields and coarse assets are read from
    ``set_ptrs``/``params``; the persistent entry is keyed by the set_ptrs
    address and ``_SET_INDEX_`` slot.
    """
    fn = _load_library().applyCloverMultigridPreconditionerInitQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(fermion_out, "fermion_out"),
                  _pointer(fermion_in, "fermion_in"),
                  _pointer(gauge, "gauge"),
                  _pointer(clover_ee, "clover_ee"),
                  _pointer(clover_oo, "clover_oo"),
                  _pointer(clover_ee_inv, "clover_ee_inv"),
                  _pointer(clover_oo_inv, "clover_oo_inv"),
                  set_ptrs_ptr, params_ptr))


def applyCloverMultigridPreconditionerQsw(fermion_out, fermion_in,
                                          set_ptrs, params) -> int:
    """Apply one true Legacy-MG V-cycle on an odd-half Schur vector.

    Input/output are compact odd vectors ``[12, X, Y, Z, T/2]`` (upstream
    ``applyCloverMultigridPreconditionerQcu`` convention).  The two-level
    hierarchy uses the native wide MG restrict/coarse/prolong kernels and MR
    smoothing; it is not a fine-grid solve.  Mixed c128-fine/c64-coarse assets
    (``PYQSW_MG_FINE64=1`` + ``_MG_LEVEL1_DATA_TYPE_=c64``) use the c64 fine
    mirror V-cycle path.
    """
    fn = _load_library().applyCloverMultigridPreconditionerQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(fermion_out, "fermion_out"),
                  _pointer(fermion_in, "fermion_in"),
                  set_ptrs_ptr, params_ptr))


def applyCloverMultigridGroupSolveQsw(fermion_out, fermion_in, set_ptrs,
                                      params) -> int:
    """Solve one full RHS with the persistent Legacy-MG hierarchy (true MG)."""
    fn = _load_library().applyCloverMultigridGroupSolveQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(fermion_out, "fermion_out"),
                  _pointer(fermion_in, "fermion_in"),
                  set_ptrs_ptr, params_ptr))


def applyCloverMultigridMultiRhsQsw(
        fermion_out_batch, fermion_in_batch, iterations_out, relative_out,
        set_ptrs, params, n_rhs, rhs_tile) -> int:
    """Multi-RHS Legacy-MG solve on persistent state.

    c128 only (status 3 for non-c128).  Mixed c64-coarse hierarchies (opt-in
    ``PYQSW_MG_FINE64=1``; upstream-compatible aliases ``PYQCU_MG_FINE64=1``
    and ``PYQCU_MG_COARSE_C64=1`` are accepted) use the fused batch wide-MG
    engine for arbitrary n_rhs in tiles of at most ``rhs_tile`` (when positive
    and smaller than n_rhs, otherwise all n_rhs; capped at 16) RHS, repacking
    each tile to contiguous ``[B][2][vec]`` and verifying per-RHS true
    residuals after unpacking.  Homogeneous c128 solves each RHS through the
    same two-level wide-MG engine.
    """
    fn = _load_library().applyCloverMultigridMultiRhsQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(fermion_out_batch, "fermion_out_batch"),
                  _pointer(fermion_in_batch, "fermion_in_batch"),
                  _pointer(iterations_out, "iterations_out"),
                  _pointer(relative_out, "relative_out"),
                  set_ptrs_ptr, params_ptr, int(n_rhs), int(rhs_tile)))


def applyCloverMultigridPreconditionerEndQsw(set_ptrs, params) -> int:
    """Release persistent Clover MG preconditioner state."""
    fn = _load_library().applyCloverMultigridPreconditionerEndQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(set_ptrs_ptr, params_ptr))


def applyMultigridBuildTransitionStencilQsw(
        sitting, hop_nn, hop_diag, null_vectors, parent_sitting,
        parent_hop_nn, parent_hop_diag, set_ptrs, params,
        E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, batch_size=8) -> int:
    """Build child 33-point Galerkin transition stencil from parent wide op."""
    fn = _load_library().applyMultigridBuildTransitionStencilQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(sitting, "sitting"),
                  _pointer(hop_nn, "hop_nn"),
                  _pointer(hop_diag, "hop_diag"),
                  _pointer(null_vectors, "null_vectors"),
                  _pointer(parent_sitting, "parent_sitting"),
                  _pointer(parent_hop_nn, "parent_hop_nn"),
                  _pointer(parent_hop_diag, "parent_hop_diag"),
                  set_ptrs_ptr, params_ptr, int(E), int(e),
                  int(Xf), int(Yf), int(Zf), int(Tf),
                  int(Xc), int(Yc), int(Zc), int(Tc), int(batch_size)))


def applyMultigridBuildTransitionNullVectorsQsw(
        blocked_out, sitting, hop_nn, hop_diag, set_ptrs, params,
        E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
        nv_iters=1, seed=42, nv_tol=1e-2) -> int:
    """Build child-level Legacy-MG null vectors from a parent coarse stencil."""
    fn = _load_library().applyMultigridBuildTransitionNullVectorsQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(blocked_out, "blocked_out"),
                  _pointer(sitting, "sitting"),
                  _pointer(hop_nn, "hop_nn"),
                  _pointer(hop_diag, "hop_diag"),
                  set_ptrs_ptr, params_ptr, int(E), int(e),
                  int(Xf), int(Yf), int(Zf), int(Tf),
                  int(Xc), int(Yc), int(Zc), int(Tc),
                  int(nv_iters), ctypes.c_ulonglong(int(seed)),
                  float(nv_tol)))


def applyMultigridBuildStencilLocalQsw(
        sitting, hop_nn, hop_diag, null_vectors, gauge, clover_even,
        clover_odd, clover_even_inv, clover_odd_inv, set_ptrs, params,
        E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, window=8,
        batch_size=8, null_vectors_left=None) -> int:
    """Build local 33-point Galerkin coarse stencil from fine Clover operator."""
    lib = _load_library()
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    args = (_pointer(sitting, "sitting"),
            _pointer(hop_nn, "hop_nn"),
            _pointer(hop_diag, "hop_diag"),
            _pointer(null_vectors, "null_vectors"),
            _pointer(gauge, "gauge"),
            _pointer(clover_even, "clover_even"),
            _pointer(clover_odd, "clover_odd"),
            _pointer(clover_even_inv, "clover_even_inv"),
            _pointer(clover_odd_inv, "clover_odd_inv"),
            set_ptrs_ptr, params_ptr, int(E), int(e),
            int(Xf), int(Yf), int(Zf), int(Tf),
            int(Xc), int(Yc), int(Zc), int(Tc),
            int(window), int(batch_size))
    if null_vectors_left is None:
        return int(lib.applyMultigridBuildStencilLocalQsw(*args))
    left_ptr = _pointer(null_vectors_left, "null_vectors_left")
    return int(lib.qswBuildStencilLocalWithLeft(*args, left_ptr))


def applyMultigridBuildStencilTaggedQsw(
        sitting, hop_nn, hop_diag, null_vectors, gauge, clover_even,
        clover_odd, clover_even_inv, clover_odd_inv, set_ptrs, params,
        E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc) -> int:
    """Build 33-point Galerkin coarse stencil via tagged distributed sweep.

    When compact block-diagonal Clover inverses are available the S
    application batches ``apply_chunk`` run vectors (default 4, env
    ``PYQSW_MG_TAGGED_APPLY_BATCH=1..16``; 1 disables) through the c64/c128
    batch dslash and row-major compact Clover kernels; dense Clover or null
    smoothing falls back to the per-run kernels.
    """
    lib = _load_library()
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(lib.applyMultigridBuildStencilTaggedQsw(
        _pointer(sitting, "sitting"),
        _pointer(hop_nn, "hop_nn"),
        _pointer(hop_diag, "hop_diag"),
        _pointer(null_vectors, "null_vectors"),
        _pointer(gauge, "gauge"),
        _pointer(clover_even, "clover_even"),
        _pointer(clover_odd, "clover_odd"),
        _pointer(clover_even_inv, "clover_even_inv"),
        _pointer(clover_odd_inv, "clover_odd_inv"),
        set_ptrs_ptr, params_ptr, int(E), int(e),
        int(Xf), int(Yf), int(Zf), int(Tf),
        int(Xc), int(Yc), int(Zc), int(Tc)))


def applyMultigridStrictInitQsw(set_ptrs, params, start_level,
                                 allocated_bytes) -> int:
    """Initialize persistent Strict-MG hierarchy state (set_ptrs slot 80)."""
    fn = _load_library().applyMultigridStrictInitQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(set_ptrs_ptr, params_ptr, int(start_level),
                  _pointer(allocated_bytes, "allocated_bytes")))


def applyMultigridStrictEndQsw(set_ptrs, params) -> int:
    """Release persistent Strict-MG hierarchy state and its V-cycle workspace."""
    fn = _load_library().applyMultigridStrictEndQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(set_ptrs_ptr, params_ptr))


def applyMultigridStrictVCycleQsw(full_out, full_rhs, set_ptrs, params,
                                  start_level, allocated_bytes) -> int:
    """Run multi-level recursive Strict-MG V-cycle (persistent or temporary ctx)."""
    fn = _load_library().applyMultigridStrictVCycleQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(full_out, "full_out"),
                  _pointer(full_rhs, "full_rhs"),
                  set_ptrs_ptr, params_ptr, int(start_level),
                  _pointer(allocated_bytes, "allocated_bytes")))


def applyCloverWideMgFgmresQsw(
        full_out, full_rhs, gauge, clover_ee, clover_oo, clover_ee_inv,
        clover_oo_inv, fine_null_vectors, sitting, hop_nn, hop_diag,
        set_ptrs, params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
        restart=20, max_iter=200, tolerance=1e-8, nu_pre=2, nu_post=2,
        coarse_max_iter=100, coarse_tol=1e-2,
        iterations=None, converged=None, final_true_residual=None,
        allocated_bytes=None) -> int:
    """Run two-level wide-stencil Clover MG FGMRES on the odd Schur S operator.

    Follows the CUDA Legacy-MG convention (`fine_dslash_op` / `setup_b__o`):
    the fine operator is the unpreconditioned odd-even Schur complement
    ``S_p = A_p - kappa^2 H_{p,1-p} A_{1-p}^{-1} H_{1-p,p}`` and the prepared
    RHS is ``b_p + kappa H_{p,1-p} A_{1-p}^{-1} b_{1-p}`` (no final
    ``A_p^{-1}``), matching the tagged 33-point Galerkin stencil ``P^H S P``.
    """
    fn = _load_library().applyCloverWideMgFgmresQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    if iterations is None:
        iterations = np.zeros(1, dtype=np.int32)
    if converged is None:
        converged = np.zeros(1, dtype=np.int32)
    if final_true_residual is None:
        final_true_residual = np.zeros(1, dtype=np.float64)
    if allocated_bytes is None:
        allocated_bytes = np.zeros(1, dtype=np.uint64)
    return int(fn(_pointer(full_out, "full_out"),
                  _pointer(full_rhs, "full_rhs"),
                  _pointer(gauge, "gauge"),
                  _pointer(clover_ee, "clover_ee"),
                  _pointer(clover_oo, "clover_oo"),
                  _pointer(clover_ee_inv, "clover_ee_inv"),
                  _pointer(clover_oo_inv, "clover_oo_inv"),
                  _pointer(fine_null_vectors, "fine_null_vectors"),
                  _pointer(sitting, "sitting"),
                  _pointer(hop_nn, "hop_nn"),
                  _pointer(hop_diag, "hop_diag"),
                  set_ptrs_ptr, params_ptr,
                  int(E), int(e), int(Xf), int(Yf), int(Zf), int(Tf),
                  int(Xc), int(Yc), int(Zc), int(Tc),
                  int(restart), int(max_iter), float(tolerance),
                  int(nu_pre), int(nu_post), int(coarse_max_iter),
                  float(coarse_tol),
                  _pointer(iterations, "iterations"),
                  _pointer(converged, "converged"),
                  _pointer(final_true_residual, "final_true_residual"),
                  _pointer(allocated_bytes, "allocated_bytes")))


def applyCloverWideMgFgmresBatchQsw(
        full_out_batch, full_rhs_batch, gauge, clover_ee, clover_oo,
        clover_ee_inv, clover_oo_inv, fine_null_vectors, sitting, hop_nn,
        hop_diag, set_ptrs, params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
        restart=20, max_iter=200, tolerance=1e-8, nu_pre=2, nu_post=2,
        coarse_max_iter=100, coarse_tol=1e-2, n_rhs=2,
        iterations=None, converged=None, final_true_residual=None,
        allocated_bytes=None) -> int:
    """Multi-RHS counterpart of applyCloverWideMgFgmresQsw (c128+c64 mirror).

    full_out_batch/full_rhs_batch layout is [n_rhs][2][e*half_sites]
    complex128; iterations/converged/final_true_residual are per-RHS arrays.
    Supports single-rank, uniform multi-rank, and axis-separable non-uniform
    multi-rank fine/coarse blocks; non-uniform coarse blocks solve per RHS
    with the native distributed coarse solver, while uniform coarse blocks
    use the replicated lockstep batch path with per-RHS tolerance stopping.
    ``n_rhs <= 16`` solves the whole batch in one fused call; larger batches
    are processed in tiles of at most ``PYQSW_MG_MRHS_TILE`` (default 4, max
    16) RHS, reporting the peak per-tile ``allocated_bytes``.
    """
    fn = _load_library().applyCloverWideMgFgmresBatchQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    if iterations is None:
        iterations = np.zeros(n_rhs, dtype=np.int32)
    if converged is None:
        converged = np.zeros(n_rhs, dtype=np.int32)
    if final_true_residual is None:
        final_true_residual = np.zeros(n_rhs, dtype=np.float64)
    if allocated_bytes is None:
        allocated_bytes = np.zeros(1, dtype=np.uint64)
    return int(fn(_pointer(full_out_batch, "full_out_batch"),
                  _pointer(full_rhs_batch, "full_rhs_batch"),
                  _pointer(gauge, "gauge"),
                  _pointer(clover_ee, "clover_ee"),
                  _pointer(clover_oo, "clover_oo"),
                  _pointer(clover_ee_inv, "clover_ee_inv"),
                  _pointer(clover_oo_inv, "clover_oo_inv"),
                  _pointer(fine_null_vectors, "fine_null_vectors"),
                  _pointer(sitting, "sitting"),
                  _pointer(hop_nn, "hop_nn"),
                  _pointer(hop_diag, "hop_diag"),
                  set_ptrs_ptr, params_ptr,
                  int(E), int(e), int(Xf), int(Yf), int(Zf), int(Tf),
                  int(Xc), int(Yc), int(Zc), int(Tc),
                  int(restart), int(max_iter), float(tolerance),
                  int(nu_pre), int(nu_post), int(coarse_max_iter),
                  float(coarse_tol), int(n_rhs),
                  _pointer(iterations, "iterations"),
                  _pointer(converged, "converged"),
                  _pointer(final_true_residual, "final_true_residual"),
                  _pointer(allocated_bytes, "allocated_bytes")))


def applyMultigridStrictFgmresQsw(
        full_out, full_rhs, gauge, clover_ee, clover_oo, clover_ee_inv,
        clover_oo_inv, fine_null_vectors, set_ptrs, params,
        fine_E, fine_X, fine_Y, fine_Z, fine_T,
        coarse_E, coarse_X, coarse_Y, coarse_Z, coarse_T,
        element_bytes, restart, max_iter, tolerance, nu_pre, nu_post,
        max_workspace_bytes, iterations, converged, final_true_residual,
        allocated_bytes) -> int:
    """Run right-preconditioned Strict-MG FGMRES with recursive V-cycle preconditioner."""
    fn = _load_library().applyMultigridStrictFgmresQsw
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    return int(fn(_pointer(full_out, "full_out"),
                  _pointer(full_rhs, "full_rhs"),
                  _pointer(gauge, "gauge"),
                  _pointer(clover_ee, "clover_ee"),
                  _pointer(clover_oo, "clover_oo"),
                  _pointer(clover_ee_inv, "clover_ee_inv"),
                  _pointer(clover_oo_inv, "clover_oo_inv"),
                  _pointer(fine_null_vectors, "fine_null_vectors"),
                  set_ptrs_ptr, params_ptr,
                  int(fine_E), int(fine_X), int(fine_Y), int(fine_Z),
                  int(fine_T), int(coarse_E), int(coarse_X),
                  int(coarse_Y), int(coarse_Z), int(coarse_T),
                  int(element_bytes), int(restart), int(max_iter),
                  float(tolerance), int(nu_pre), int(nu_post),
                  ctypes.c_ulonglong(int(max_workspace_bytes)),
                  _pointer(iterations, "iterations"),
                  _pointer(converged, "converged"),
                  _pointer(final_true_residual, "final_true_residual"),
                  _pointer(allocated_bytes, "allocated_bytes")))


def applyCloverQsw(clover, gauge, set_ptrs, params) -> None:
    """Build the parity-selected Clover onsite matrix A = I + T."""
    _clover_call("applyCloverQsw",
                 {"clover": clover, "gauge": gauge}, set_ptrs, params)


def applyCloversQsw(clover, clover_inv, gauge, set_ptrs, params) -> None:
    """Build A and its inverse A^{-1} for the parity selected by params."""
    _clover_call("applyCloversQsw",
                 {"clover": clover, "clover_inv": clover_inv, "gauge": gauge},
                 set_ptrs, params)


def applyCloverDslashQsw(out, src, gauge, set_ptrs, params) -> None:
    """Apply A^{-1} times the bare Wilson hopping to a compact parity field."""
    _clover_call("applyCloverDslashQsw",
                 {"out": out, "src": src, "gauge": gauge}, set_ptrs, params)


def testCloverDslashQsw(out, src, gauge, set_ptrs, params) -> None:
    _clover_call("testCloverDslashQsw",
                 {"out": out, "src": src, "gauge": gauge}, set_ptrs, params)


def applyDslashQsw(out, src, gauge, clover, set_ptrs, params) -> None:
    """Apply bare hopping and optionally multiply by a supplied Clover matrix."""
    _clover_call("applyDslashQsw",
                 {"out": out, "src": src, "gauge": gauge, "clover": clover},
                 set_ptrs, params)


def applyCloverDiracQsw(out, src, gauge, clover_ee, clover_oo,
                        clover_ee_inv, clover_oo_inv, set_ptrs, params) -> None:
    _clover_call("applyCloverDiracQsw",
                 {"out": out, "src": src, "gauge": gauge,
                  "clover_ee": clover_ee, "clover_oo": clover_oo,
                  "clover_ee_inv": clover_ee_inv,
                  "clover_oo_inv": clover_oo_inv}, set_ptrs, params)


def applyCloverBistabCgQsw(out, src, gauge, clover_ee, clover_oo,
                            clover_ee_inv, clover_oo_inv, set_ptrs,
                            params) -> None:
    """Solve the full Clover-Wilson system with odd-Schur BiCGStab."""
    _clover_call("applyCloverBistabCgQsw",
                 {"out": out, "src": src, "gauge": gauge,
                  "clover_ee": clover_ee, "clover_oo": clover_oo,
                  "clover_ee_inv": clover_ee_inv,
                  "clover_oo_inv": clover_oo_inv}, set_ptrs, params)


def applyCloverBistabCgDslashQsw(out, src, gauge, clover_ee, clover_oo,
                                  clover_ee_inv, clover_oo_inv, set_ptrs,
                                  params) -> None:
    """Apply Clover Schur complement S_p = A_p - kappa^2 H A^{-1} H."""
    _clover_call("applyCloverBistabCgDslashQsw",
                 {"out": out, "src": src, "gauge": gauge,
                  "clover_ee": clover_ee, "clover_oo": clover_oo,
                  "clover_ee_inv": clover_ee_inv,
                  "clover_oo_inv": clover_oo_inv}, set_ptrs, params)



def applyCloverBistabCgMultiRhsQsw(fermion_out_batch, fermion_in_batch,
                                   iterations_out, relative_out, gauge,
                                   clover_ee, clover_oo, clover_ee_inv,
                                   clover_oo_inv, set_ptrs, params,
                                   n_rhs: int, rhs_tile: int = 8) -> None:
    """Solve a planar compact batch of Clover-Wilson right-hand sides.

    The batch layout is planar compact: parity-0 block of ``n_rhs`` vectors
    followed by the parity-1 block. Per-RHS iteration counts (int32) and full
    relative residuals (float64) are written into the caller's arrays.

    Eligible c64/c128 plain calls (single-rank or any multi-rank 4D grid split
    with even T) use the shared row-major batch Clover lockstep path by default
    and accept arbitrary ``n_rhs``: sources are solved in tiles of at most
    ``rhs_tile`` RHS (when ``rhs_tile > 0`` and smaller than ``n_rhs``) capped
    at 16, with one packed block-diagonal inverse and workspace reused across
    tiles while preserving the planar layout and per-RHS iteration/residual
    arrays. ``PYQSW_MRHS_C64_BATCH=0`` / ``PYQSW_MRHS_C128_BATCH=0`` force the
    generic serial fallback. Mixed c128 (opt-in ``PYQSW_CLOVER_MIXED=1`` or
    upstream alias ``PYQCU_CLOVER_BISTABCG_MIXED=1``) also accepts arbitrary
    ``n_rhs`` (default tile 4, cap 8). Plain c64/c128 warm start
    (``_USE_INITIAL_GUESS_``) reads the initial odd block from the planar
    output buffer and skips converged RHS with zero iterations in the same
    lockstep tiles; dense Clover matrices and unsupported geometries keep the
    fail-closed serial path with compact inverse/workspace caching (whose warm
    start also preserves and honours the caller's initial odd guess).
    """
    if int(n_rhs) <= 0:
        raise ValueError(f"n_rhs must be positive, got {n_rhs}")
    params_ptr, set_ptrs_ptr = _table_pointers(params, set_ptrs)
    fn = _load_library().applyCloverBistabCgMultiRhsQsw
    _check(fn(_pointer(fermion_out_batch, "fermion_out_batch"),
              _pointer(fermion_in_batch, "fermion_in_batch"),
              _pointer(iterations_out, "iterations_out"),
              _pointer(relative_out, "relative_out"),
              _pointer(gauge, "gauge"),
              _pointer(clover_ee, "clover_ee"),
              _pointer(clover_oo, "clover_oo"),
              _pointer(clover_ee_inv, "clover_ee_inv"),
              _pointer(clover_oo_inv, "clover_oo_inv"),
              set_ptrs_ptr, params_ptr, int(n_rhs), int(rhs_tile)),
          "applyCloverBistabCgMultiRhsQsw")


def applyCloverBistabCgPrepareQsw(compact_rhs, full_rhs, gauge, clover_ee,
                                   clover_oo, clover_ee_inv, clover_oo_inv,
                                   set_ptrs, params) -> None:
    _clover_call("applyCloverBistabCgPrepareQsw",
                 {"compact_rhs": compact_rhs, "full_rhs": full_rhs,
                  "gauge": gauge, "clover_ee": clover_ee,
                  "clover_oo": clover_oo,
                  "clover_ee_inv": clover_ee_inv,
                  "clover_oo_inv": clover_oo_inv}, set_ptrs, params)


def applyCloverBistabCgReconstructQsw(full_out, full_rhs, target_odd, gauge,
                                       clover_ee, clover_oo, clover_ee_inv,
                                       clover_oo_inv, set_ptrs, params) -> None:
    _clover_call("applyCloverBistabCgReconstructQsw",
                 {"full_out": full_out, "full_rhs": full_rhs,
                  "target_odd": target_odd, "gauge": gauge,
                  "clover_ee": clover_ee, "clover_oo": clover_oo,
                  "clover_ee_inv": clover_ee_inv,
                  "clover_oo_inv": clover_oo_inv}, set_ptrs, params)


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


def getMpiGlobalRankQsw() -> int:
    """Return the global MPI_COMM_WORLD rank."""
    return int(_load_library().getMpiGlobalRankQsw())


def getMpiGlobalSizeQsw() -> int:
    """Return the global MPI_COMM_WORLD process count."""
    return int(_load_library().getMpiGlobalSizeQsw())


def getMpiLocalRankQsw() -> int:
    """Return the node-local SW-MPI rank (shared-memory/node domain)."""
    return int(_load_library().getMpiLocalRankQsw())


def getMpiLocalSizeQsw() -> int:
    """Return the node-local SW-MPI process count."""
    return int(_load_library().getMpiLocalSizeQsw())


def barrierMpiQsw() -> None:
    _check(_load_library().barrierMpiQsw(), "barrierMpiQsw")


def finalizeMpiQsw() -> None:
    _check(_load_library().finalizeMpiQsw(), "finalizeMpiQsw")


def mpi_rank() -> int:
    """Global MPI rank (commonly used for the 4D process-grid decomposition)."""
    return getMpiRankQsw()


def mpi_size() -> int:
    """Global MPI process count (product of the 4D process grid)."""
    return getMpiSizeQsw()


def mpi_global_rank() -> int:
    return getMpiGlobalRankQsw()


def mpi_global_size() -> int:
    return getMpiGlobalSizeQsw()


def mpi_local_rank() -> int:
    return getMpiLocalRankQsw()


def mpi_local_size() -> int:
    return getMpiLocalSizeQsw()


def mpi_barrier() -> None:
    barrierMpiQsw()


def mpi_finalize() -> None:
    finalizeMpiQsw()


# Compatibility spellings for callers porting pyqcu.qcu code.
applyInitQcu = applyInitQsw
applyEndQcu = applyEndQsw
applyStoutSmearQcu = applyStoutSmearQsw
applyGaussGaugeQcu = applyGaussGaugeQsw
applyMultigridRestrictQcu = applyMultigridRestrictQsw
applyMultigridProLongQcu = applyMultigridProLongQsw
applyMultigridCoarseDslashQcu = applyMultigridCoarseDslashQsw
applyMultigridCoarseDslashWideQcu = applyMultigridCoarseDslashWideQsw
applyMultigridACoarseSolveQcu = applyMultigridACoarseSolveQsw
applyMultigridPhysicalProlongQcu = applyMultigridPhysicalProlongQsw
applyMultigridBuildNullVectorsQcu = applyMultigridBuildNullVectorsQsw
applyMultigridPhysicalRestrictQcu = applyMultigridPhysicalRestrictQsw
applyMultigridStrictRestrictQcu = applyMultigridStrictRestrictQsw
applyMultigridStrictProLongQcu = applyMultigridStrictProLongQsw
applyMultigridStrictCoarseQcu = applyMultigridStrictCoarseQsw
applyMultigridStrictMatPCQcu = applyMultigridStrictMatPCQsw
applyMultigridStrictPrepareQcu = applyMultigridStrictPrepareQsw
applyMultigridStrictReconstructQcu = applyMultigridStrictReconstructQsw
applyMultigridStrictFineMatPCQcu = applyMultigridStrictFineMatPCQsw
applyMultigridLocalOrthogonalizeQcu = applyMultigridLocalOrthogonalizeQsw
applyCloverMultigridQcu = applyCloverMultigridQsw
verifyCloverMultigridQcu = verifyCloverMultigridQsw
applyCloverMultigridPreconditionerInitQcu = applyCloverMultigridPreconditionerInitQsw
applyCloverMultigridPreconditionerQcu = applyCloverMultigridPreconditionerQsw
applyCloverMultigridGroupSolveQcu = applyCloverMultigridGroupSolveQsw
applyCloverMultigridMultiRhsQcu = applyCloverMultigridMultiRhsQsw
applyCloverMultigridPreconditionerEndQcu = applyCloverMultigridPreconditionerEndQsw
applyMultigridBuildTransitionStencilQcu = applyMultigridBuildTransitionStencilQsw
applyMultigridBuildTransitionNullVectorsQcu = applyMultigridBuildTransitionNullVectorsQsw
applyMultigridBuildStencilLocalQcu = applyMultigridBuildStencilLocalQsw
applyMultigridStrictInitQcu = applyMultigridStrictInitQsw
applyMultigridStrictEndQcu = applyMultigridStrictEndQsw
applyMultigridStrictVCycleQcu = applyMultigridStrictVCycleQsw
applyMultigridStrictFgmresQcu = applyMultigridStrictFgmresQsw
applyCloverQcu = applyCloverQsw
applyCloversQcu = applyCloversQsw
applyCloverDslashQcu = applyCloverDslashQsw
testCloverDslashQcu = testCloverDslashQsw
applyDslashQcu = applyDslashQsw
applyCloverDiracQcu = applyCloverDiracQsw
applyCloverBistabCgQcu = applyCloverBistabCgQsw
applyCloverBistabCgDslashQcu = applyCloverBistabCgDslashQsw
applyCloverBistabCgPrepareQcu = applyCloverBistabCgPrepareQsw
applyCloverBistabCgMultiRhsQcu = applyCloverBistabCgMultiRhsQsw
applyCloverBistabCgReconstructQcu = applyCloverBistabCgReconstructQsw
applyWilsonDslashQcu = applyWilsonDslashQsw
testWilsonDslashQcu = testWilsonDslashQsw
applyWilsonBistabCgQcu = applyWilsonBistabCgQsw
applyWilsonBistabCgDslashQcu = applyWilsonBistabCgDslashQsw
applyWilsonCgQcu = applyWilsonCgQsw
applyWilsonCgDslashQcu = applyWilsonCgDslashQsw
applyLaplacianQcu = applyLaplacianQsw
getCloverBistabCgIterationsQcu = getCloverBistabCgIterationsQsw
