"""Installation self-test for the packaged PyQSW layers.

The self-test uses only packaged public APIs. Each layer is independent:

* ``torch`` always runs on CPU;
* ``qsw`` runs when the native SW ``libpyqsw_qsw.so`` can be loaded and the
  process is a single MPI rank.

A missing native backend is reported as ``SKIP``, not as a failure. Any layer
that runs must pass its independent residual check.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Iterable

import torch

from . import __version__


def mpi_info() -> tuple[int, int]:
    """Return ``(size, rank)`` without importing mpi4py if it is unused.

    ``mpi4py.MPI`` being imported is not the same as MPI being initialized:
    calling ``Get_size``/``Get_rank`` before ``MPI_Init`` aborts the process
    inside the MPI library (it is not a Python exception).  Query the
    communicator only when it is initialized, and otherwise fall back to the
    launcher environment.
    """
    if "mpi4py" in sys.modules:
        try:
            from mpi4py import MPI

            if MPI.Is_initialized():
                communicator = MPI.COMM_WORLD
                return (int(communicator.Get_size()),
                        int(communicator.Get_rank()))
        except Exception:
            pass
    from ._launcher import launcher_rank, launcher_size

    rank = launcher_rank()
    size = launcher_size()
    if rank is None:
        rank = 0
    if size is None:
        size = 1 if rank == 0 else rank + 1
    return size, rank


def _native_mpi_skip(backend: str) -> dict[str, Any] | None:
    size, _ = mpi_info()
    if size == 1:
        return None
    return {
        "status": "SKIP",
        "backend": backend,
        "reason": (
            f"native self-test requires one MPI rank, got size={size}; "
            "run pyqsw --selftest outside mpirun"),
    }


def _validate_lattice(lattice_shape: Iterable[int]) -> tuple[int, int, int, int]:
    shape = tuple(int(value) for value in lattice_shape)
    if len(shape) != 4 or any(value <= 0 or value % 2 for value in shape):
        raise ValueError("self-test lattice must be four positive even integers")
    if any(value < 4 for value in shape):
        raise ValueError("self-test lattice extents must be at least 4")
    return shape  # type: ignore[return-value]


def _loaded_library_paths(basename: str) -> set[str]:
    """Return real paths of every mapped library matching ``basename``."""
    loaded: set[str] = set()
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as handle:
            for line in handle:
                fields = line.split()
                if not fields:
                    continue
                path = fields[-1]
                if path.startswith("/") and os.path.basename(path) == basename:
                    loaded.add(os.path.realpath(path))
    except OSError:
        pass
    return loaded


def _loaded_libqcu_paths() -> set[str]:
    """Compatibility alias for upstream ``libqcu.so`` library checks."""
    return _loaded_library_paths("libqcu.so")


def _verify_loaded_library(backend: str, expected: str) -> str:
    """Fail closed if the process mapped a different native library."""
    expected_path = os.path.realpath(str(expected))
    basename = os.path.basename(expected_path)
    loaded = (_loaded_libqcu_paths() if basename == "libqcu.so"
              else _loaded_library_paths(basename))
    if loaded and expected_path not in loaded:
        raise RuntimeError(
            f"{backend} loaded wrong {os.path.basename(expected_path)}: "
            f"expected {expected_path}, loaded {sorted(loaded)}")
    return expected_path


def _source(shape: tuple[int, int, int, int], seed: int,
            device: torch.device) -> torch.Tensor:
    compact = (*shape[:3], shape[3] // 2)
    generator = torch.Generator().manual_seed(seed)
    return torch.complex(
        torch.randn((2, 4, 3, *compact), generator=generator),
        torch.randn((2, 4, 3, *compact), generator=generator),
    ).to(device)


def _torch_layer(shape: tuple[int, int, int, int]) -> dict[str, Any]:
    from . import lattice
    from .torch import dslash, solver

    started = time.perf_counter()
    full_gauge = torch.empty((3, 3, 4, *shape), dtype=torch.complex64)
    lattice.generate_gauge_field(
        full_gauge, seed=7, sigma=0.1, verbose=False)
    if not lattice.check_su3(full_gauge, tol=1e-3, verbose=False):
        raise RuntimeError("generated gauge field failed the SU(3) check")
    kappa = torch.tensor([0.125])
    clover = dslash.make_clover(U=full_gauge, kappa=kappa)
    generator = torch.Generator().manual_seed(1234)
    source = torch.randn(
        (4, 3, *shape), generator=generator, dtype=torch.complex64)
    operator = dslash.operator(
        U=full_gauge, clover_term=clover, kappa=kappa, verbose=False)
    history: list[float] = []
    solution = solver.bistabcg(
        b=source, matvec=operator.matvec, tol=1e-5, max_iter=200,
        x0=torch.zeros_like(source), verbose=False, history=history)
    residual = float(
        torch.linalg.vector_norm(operator.matvec(solution) - source)
        / torch.linalg.vector_norm(source))
    if not residual < 1e-3:
        raise RuntimeError(
            f"Torch BiCGStab residual {residual:.3e} is not below 1e-3")
    return {
        "status": "PASS",
        "backend": "torch",
        "device": "cpu",
        "iterations": max(len(history) - 1, 0),
        "true_residual": residual,
        "seconds": time.perf_counter() - started,
    }


def _qsw_layer(shape: tuple[int, int, int, int]) -> dict[str, Any]:
    skipped = _native_mpi_skip("qsw")
    if skipped is not None:
        return skipped
    try:
        from .qsw import define
        from .qsw import qsw as native_qsw
    except Exception as error:
        return {
            "status": "SKIP",
            "backend": "qsw",
            "reason": f"{type(error).__name__}: {error}",
        }
    path = native_qsw.library_path()
    if not path.is_file():
        return {
            "status": "SKIP",
            "backend": "qsw",
            "reason": f"native qsw library not found: {path}",
        }

    import numpy as np

    started = time.perf_counter()
    X, Y, Z, T = shape
    Ht = T // 2
    dtid = define._LAT_C64_
    sp = np.zeros(101, dtype=np.int64)
    sp[define._SET_PTRS_BOUNDARY_PHASE_] = define.encode_boundary_phase(
        (1, 1, 1, -1))
    gp = define.make_params(
        shape, data_type=dtid, plan=-1, seed=59, grid=(1, 1, 1, 1),
        node_rank=0, node_size=1)
    gargv = define.make_argv(
        0.17, atol=1e-7, sigma=0.1, csw=1.0, data_type=dtid)
    native_qsw.applyInitQsw(sp, gp, gargv)
    gauge = np.zeros((2, 3, 3, 4, X, Y, Z, Ht), dtype=np.complex64)
    try:
        native_qsw.applyGaussGaugeQsw(gauge, sp, gp)
    finally:
        native_qsw.applyEndQsw(sp, gp)
    clover: list[Any] = []
    clover_inv: list[Any] = []
    for parity in (0, 1):
        pp = define.make_params(
            shape, parity=parity, data_type=dtid, plan=2, max_iter=200,
            grid=(1, 1, 1, 1), set_index=parity)
        pargv = define.make_argv(
            0.17, atol=1e-7, csw=1.0, data_type=dtid)
        native_qsw.applyInitQsw(sp, pp, pargv)
        c = np.zeros((4, 3, 4, 3, X, Y, Z, Ht), dtype=np.complex64)
        ci = np.zeros_like(c)
        try:
            native_qsw.applyCloversQsw(c, ci, gauge, sp, pp)
        finally:
            native_qsw.applyEndQsw(sp, pp)
        clover.append(c)
        clover_inv.append(ci)
    rng = np.random.default_rng(61)
    source = np.ascontiguousarray(
        (rng.standard_normal((2, 4, 3, X, Y, Z, Ht)) +
         1j * rng.standard_normal((2, 4, 3, X, Y, Z, Ht))).astype(
             np.complex64))
    solution = np.zeros_like(source)
    ps = define.make_params(
        shape, parity=1, data_type=dtid, plan=1, max_iter=200,
        grid=(1, 1, 1, 1), set_index=2)
    sargv = define.make_argv(
        0.17, atol=1e-7, csw=1.0, data_type=dtid)
    native_qsw.applyInitQsw(sp, ps, sargv)
    try:
        status = native_qsw.applyCloverBistabCgQsw(
            solution, source, gauge, clover[0], clover[1], clover_inv[0],
            clover_inv[1], sp, ps)
        if status not in (0, None):
            raise RuntimeError(
                f"qsw native BiCGStab failed with status {status}")
        iterations = int(native_qsw.getCloverBistabCgIterationsQsw(sp, ps))
        check = np.zeros_like(solution)
        native_qsw.applyCloverDiracQsw(
            check, solution, gauge, clover[0], clover[1], clover_inv[0],
            clover_inv[1], sp, ps)
    finally:
        native_qsw.applyEndQsw(sp, ps)
    diff = check - source
    relative = float(np.sqrt(
        max(float(np.vdot(diff, diff).real), 0.0) /
        max(float(np.vdot(source, source).real), 1e-300)))
    if not iterations > 0 or not iterations < 200:
        raise RuntimeError(
            f"qsw iteration count {iterations} is invalid")
    if not relative < 2.0e-4:
        raise RuntimeError(
            f"qsw full residual {relative:.3e} is not below 2e-4")
    library = _verify_loaded_library("qsw", str(path))
    return {
        "status": "PASS",
        "backend": "qsw",
        "device": "cpu",
        "library": library,
        "iterations": iterations,
        "true_residual": relative,
        "seconds": time.perf_counter() - started,
    }


_LAYERS = {
    "torch": _torch_layer,
    "qsw": _qsw_layer,
}


def run_all(
        lattice_shape: Iterable[int] = (4, 4, 4, 4),
        include: Iterable[str] | None = None) -> dict[str, Any]:
    """Run the requested layers and return a JSON-safe report."""
    shape = _validate_lattice(lattice_shape)
    if isinstance(include, str):
        names = (include,)
    else:
        names = tuple(include) if include is not None else tuple(_LAYERS)
    if not names:
        raise ValueError("include must select at least one self-test layer")
    layers: dict[str, dict[str, Any]] = {}
    for name in names:
        function = _LAYERS.get(name)
        if function is None:
            raise ValueError(
                f"unknown self-test layer {name!r}; choose from "
                f"{', '.join(_LAYERS)}")
        try:
            layers[name] = function(shape)
        except Exception as error:
            layers[name] = {
                "status": "FAIL",
                "backend": name,
                "error": f"{type(error).__name__}: {error}",
            }
    status = "FAIL" if any(
        layer["status"] == "FAIL" for layer in layers.values()) else "PASS"
    mpi_size, mpi_rank = mpi_info()
    return {
        "package": "pyqsw",
        "version": __version__,
        "lattice": list(shape),
        "mpi_size": mpi_size,
        "mpi_rank": mpi_rank,
        "layers": layers,
        "status": status,
    }


__all__ = ["mpi_info", "run_all"]
