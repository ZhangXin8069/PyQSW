"""Minimal Torch MPI worker fixtures for the upstream failure/worker tests.

Only the collective-I/O, publishing, geometry and independent true-residual
contracts are ported; the full production CLI worker is outside the scope of
``pyqsw.testing`` (which is never shipped in sdists).  The functions keep the
upstream names and collective failure semantics so the adapted upstream tests
``test_torch_mpi_failure`` and ``test_torch_mpi_worker`` can execute.
"""
from __future__ import annotations

import os
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ._common import (
    canonical_fermion,
    canonical_gauge,
    read_gauge,
    read_h5,
    read_h5_metadata,
    read_source,
    write_h5,
)


def _collective_call(comm, label: str, function):
    """Run one rank-local phase, then fail uniformly if any rank failed."""
    rank = int(comm.Get_rank())
    try:
        result = function()
        local_failure = None
    except Exception as exc:
        result = None
        local_failure = (
            rank, type(exc).__name__, str(exc), traceback.format_exc())
    failures = [
        failure for failure in comm.allgather(local_failure)
        if failure is not None
    ]
    if failures:
        failed_rank, error_type, message, detail = failures[0]
        raise RuntimeError(
            f"{label} failed on rank {failed_rank} ({error_type}): "
            f"{message}\n{detail}") from None
    return result


def _publish_rename_or_raise(partial: Path, output: Path, comm,
                             rank: int) -> None:
    error = None
    if rank == 0:
        try:
            os.replace(partial, output)
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
            try:
                partial.unlink()
            except OSError:
                pass
    if comm is None:
        if error:
            raise RuntimeError(f"publishing {output} failed: {error}")
        return
    errors = comm.allgather(error)
    first_error = next((text for text in errors if text), None)
    if first_error:
        raise RuntimeError(f"publishing {output} failed: {first_error}")


def _torch_publish_solution(
        args, rank: int, local_lattice: Sequence[int], *,
        mpi_size: int, torch_num_threads: int, kappa: float,
        local_solution, coordinate, comm,
        source_index: int | None = None) -> dict[str, Any]:
    """Atomically publish a Torch solution (gather or h5py MPI-IO slab)."""
    import h5py

    started = time.perf_counter()
    numpy_dtype = np.dtype(
        np.complex64 if args.dtype == "c64" else np.complex128)
    output = Path(args.output).expanduser()
    if source_index is not None:
        output = output.with_name(
            f"{output.stem}.src{source_index + 1}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    metadata = {
        "backend": "torch",
        "solver": "LegacyMultigrid",
        "mass": args.mass,
        "kappa": kappa,
        "csw": args.csw,
        "atol": args.atol,
        "lattice": list(args.lat),
        "grid": list(args.grid),
        "mpi_size": mpi_size,
        "torch_num_threads": torch_num_threads,
        "warmup_runs": args.warmup,
        "timed_samples": args.repeat,
        "num_src": int(getattr(args, "num_src", 1)),
        "source": (None if source_index is None else source_index + 1),
        "layout": "[spin,color,x,y,z,t]",
    }
    attributes = {"format": "pyqcu.simple.v1", "source_path": str(partial)}
    attributes.update(metadata)
    parallel = bool(int(mpi_size) > 1 and h5py.get_config().mpi and comm)
    try:
        if parallel:
            local_shape = tuple(int(value) for value in local_lattice)
            with h5py.File(partial, "w", driver="mpio",
                           comm=comm) as handle:
                dataset = handle.create_dataset(
                    "data", shape=(4, 3, *args.lat),
                    dtype=numpy_dtype, chunks=(1, 1, *local_shape))
                starts = tuple(
                    int(coordinate[axis]) * local_lattice[axis]
                    for axis in range(4))
                dataset[(slice(None), slice(None), *(
                    slice(starts[axis],
                          starts[axis] + local_lattice[axis])
                    for axis in range(4)))] = local_solution
                for key, value in attributes.items():
                    if value is not None:
                        handle.attrs[key] = value
            comm.Barrier()
            _publish_rename_or_raise(partial, output, comm, rank)
            return {
                "writer": "mpio",
                "path": str(output),
                "seconds": round(time.perf_counter() - started, 6),
                "bytes": int(output.stat().st_size) if rank == 0 else None,
            }
        parts = comm.gather(
            (tuple(coordinate), local_solution), root=0)
        writer_error = None
        if rank == 0:
            try:
                solution_full = np.zeros(
                    (4, 3, *args.lat), dtype=numpy_dtype)
                for part_coordinate, part in parts:
                    part_starts = tuple(
                        int(part_coordinate[axis]) * local_lattice[axis]
                        for axis in range(4))
                    selection = (slice(None), slice(None), *(
                        slice(part_starts[axis],
                              part_starts[axis] + local_lattice[axis])
                        for axis in range(4)))
                    solution_full[selection] = part
                write_h5(partial, solution_full, metadata=metadata)
            except Exception as exc:
                writer_error = f"{type(exc).__name__}: {exc}"
                try:
                    partial.unlink()
                except OSError:
                    pass
        # Broadcast the rank-0 write failure before the rename collective so
        # every rank raises the same error without mismatched collectives.
        errors = comm.allgather(writer_error)
        first_error = next((text for text in errors if text), None)
        if first_error:
            raise RuntimeError(f"Torch rank-0 HDF5 write failed: {first_error}")
        _publish_rename_or_raise(partial, output, comm, rank)
        return {
            "writer": "gather",
            "path": str(output),
            "seconds": round(time.perf_counter() - started, 6),
            "bytes": int(output.stat().st_size) if rank == 0 else None,
        }
    except BaseException:
        if rank == 0:
            try:
                partial.unlink()
            except OSError:
                pass
        raise


def _torch_hierarchy_extents(
        local_lattice: Sequence[int], max_level: int, min_size: int,
        mg_grid: Sequence[int]) -> tuple[int, list[list[int]]]:
    local = [int(value) for value in local_lattice]
    block = [int(value) for value in mg_grid]
    if len(local) != 4 or len(block) != 4 or any(value <= 0 for value in block):
        raise ValueError(
            "local_lattice and mg_grid must contain four positive integers")
    effective_min_size = min(max(2, int(min_size)), min(local))
    current = list(local)
    extents: list[list[int]] = []
    while (len(extents) < int(max_level) and
           all(value >= effective_min_size for value in current)):
        extents.append(list(current))
        current = [current[axis] // block[axis] for axis in range(4)]
    if not extents:
        raise ValueError(
            f"local lattice {tuple(local)} cannot construct a Torch level")
    return effective_min_size, extents


def _torch_solution_parity(solution, local_lattice: Sequence[int]) -> np.ndarray:
    solution_local = solution.reshape(
        4, 3, *local_lattice).detach().cpu().numpy()
    parity_shape = (*local_lattice[:3], local_lattice[3] // 2)
    return canonical_fermion(solution_local).reshape(
        2, 12, *parity_shape)


def _torch_true_residual(
        solution, source_parity: np.ndarray, gauge_parity: np.ndarray,
        clover_parity: np.ndarray, kappa: float, comm,
        coordinate: Sequence[int], process_grid: Sequence[int],
        local_lattice: Sequence[int],
        solution_parity: np.ndarray | None = None,
        phase: Sequence[int] | None = None) -> float:
    """Evaluate the rank-local solution with an independent NumPy operator."""
    from ..kupl_residual import distributed_relative_residual

    if solution_parity is None:
        solution_parity = _torch_solution_parity(solution, local_lattice)
    return distributed_relative_residual(
        solution_parity, source_parity, gauge_parity,
        clover_parity[0], clover_parity[1], kappa, comm,
        tuple(coordinate), tuple(process_grid),
        phase=(tuple(int(v) for v in phase) if phase is not None else None))


def _run_torch(args, comm):
    """Minimal Torch worker phase: collective input loading before any halo."""
    rank = int(comm.Get_rank())
    lattice = tuple(int(value) for value in args.lat)
    grid = tuple(int(value) for value in args.grid)
    local_lattice = tuple(lattice[axis] // grid[axis] for axis in range(4))
    coordinate = tuple(int(v) for v in np.unravel_index(rank, grid, order="C"))
    dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)
    gauge, gauge_meta, gauge_format = _collective_call(
        comm, "Torch gauge load",
        lambda: read_gauge(args.gauge, lattice, dtype))
    source, source_meta, source_format = _collective_call(
        comm, "Torch source load",
        lambda: read_source(args.source, lattice, dtype))
    del gauge, gauge_meta, gauge_format, source_meta, source_format
    del local_lattice, coordinate
    # The minimal fixture stops after the collective input contract; full
    # production solve/publication lives in the SW qsw workflow.
    return {
        "backend": "torch",
        "rank": rank,
        "status": "input_loaded",
        "lattice": list(lattice),
        "grid": list(grid),
    }


__all__ = [
    "_collective_call",
    "_publish_rename_or_raise",
    "_run_torch",
    "_torch_hierarchy_extents",
    "_torch_publish_solution",
    "_torch_solution_parity",
    "_torch_true_residual",
    "read_gauge",
    "read_h5",
    "read_h5_metadata",
    "read_source",
    "write_h5",
]
