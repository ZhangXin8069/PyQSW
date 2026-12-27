"""Domain-decomposed 3D-Laplacian eigenpairs for the Torch reference operator.

Compatibility module for upstream
``pyqcu.torch.solver._laplacian_eigen_mpi``.  The Sunway port drives the
rank-local slab with explicit periodic halo exchange and global MPI reductions
for ``alpha``/``beta``/re-orthogonalization/residuals, so the same algorithm
works on a single rank and on a process grid (``grid[3]`` must be 1).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..._mpi_compat import MPI
from ...qsw import torch_backend as _tb


def _comm_of(comm: Any = None) -> Any:
    return MPI.COMM_WORLD if comm is None else comm


def _global_dot(comm: Any, a: Any, b: Any) -> complex:
    local = complex(_tb._vdot_compat(a.reshape(-1), b.reshape(-1)).item())
    if int(comm.Get_size()) == 1:
        return local
    return complex(comm.allreduce(local, op=MPI.SUM))


def _global_norm(comm: Any, a: Any) -> float:
    local = float(_tb.torch.sum(_tb.torch.abs(a.reshape(-1)) ** 2).item())
    if int(comm.Get_size()) == 1:
        return math.sqrt(max(0.0, local))
    return math.sqrt(max(0.0, float(comm.allreduce(local, op=MPI.SUM))))


def _global_norm_of(comm: Any, a: Any) -> float:
    return _global_norm(comm, a)


def _tridiagonal(alphas: Sequence[float], betas: Sequence[float]) -> np.ndarray:
    size = len(alphas)
    matrix = np.diag(np.asarray(alphas, dtype=np.float64))
    for index in range(size - 1):
        matrix[index, index + 1] = betas[index]
        matrix[index + 1, index] = betas[index]
    return matrix


def _rank_coordinate(rank: int, grid: Sequence[int]) -> tuple[int, int, int, int]:
    remainder = int(rank)
    coordinate = []
    for axis in range(4):
        stride = int(np.prod(grid[axis + 1:]))
        coordinate.append(remainder // stride)
        remainder %= stride
    return tuple(coordinate)  # type: ignore[return-value]


def _linear_rank(coordinate: Sequence[int], grid: Sequence[int]) -> int:
    value = 0
    for axis in range(4):
        value = value * int(grid[axis]) + int(coordinate[axis])
    return value


def _neighbor(rank: int, coordinate: Sequence[int], grid: Sequence[int],
              axis: int, delta: int) -> int:
    shifted = list(coordinate)
    shifted[axis] = (int(shifted[axis]) + int(delta)) % int(grid[axis])
    return _linear_rank(shifted, grid)


def _face(array: Any, axis: int, index: int, offset: int = 1) -> Any:
    selector = [slice(None)] * array.ndim
    selector[offset + axis] = index
    return np.ascontiguousarray(array[tuple(selector)])


def _exchange_face(array: np.ndarray, axis: int, comm: Any, rank: int,
                   coordinate: Sequence[int], grid: Sequence[int],
                   forward: bool, offset: int = 1) -> np.ndarray:
    """Return a copy of ``array`` with one periodic halo slice exchanged.

    ``forward=True`` implements ``roll(+1)``: interior ``new[i] = old[i-1]``
    and the low face receives the minus neighbour's high face.
    ``forward=False`` implements ``roll(-1)``: interior ``new[i] = old[i+1]``
    and the high face receives the plus neighbour's low face.  ``offset`` is
    the number of leading non-spatial axes (color/spin indices).
    """
    result = np.array(array, copy=True)
    dim = offset + axis
    if int(grid[axis]) == 1:
        return np.roll(result, 1 if forward else -1, axis=dim)
    extent = int(result.shape[dim])
    if extent < 1:
        return result
    if forward:
        sl = [slice(None)] * result.ndim
        sl[dim] = slice(1, extent)
        src_sl = list(sl)
        src_sl[dim] = slice(0, extent - 1)
        result[tuple(sl)] = array[tuple(src_sl)]
        send = _face(array, axis, extent - 1, offset)
        recv = np.empty_like(send)
        dest = _neighbor(rank, coordinate, grid, axis, +1)
        source = _neighbor(rank, coordinate, grid, axis, -1)
        comm.Sendrecv(sendbuf=send, dest=dest, sendtag=104 + axis,
                      recvbuf=recv, source=source, recvtag=104 + axis)
        sl = [slice(None)] * result.ndim
        sl[dim] = 0
        result[tuple(sl)] = recv
    else:
        sl = [slice(None)] * result.ndim
        sl[dim] = slice(0, extent - 1)
        src_sl = list(sl)
        src_sl[dim] = slice(1, extent)
        result[tuple(sl)] = array[tuple(src_sl)]
        send = _face(array, axis, 0, offset)
        recv = np.empty_like(send)
        dest = _neighbor(rank, coordinate, grid, axis, -1)
        source = _neighbor(rank, coordinate, grid, axis, +1)
        comm.Sendrecv(sendbuf=send, dest=dest, sendtag=105 + axis,
                      recvbuf=recv, source=source, recvtag=105 + axis)
        sl = [slice(None)] * result.ndim
        sl[dim] = extent - 1
        result[tuple(sl)] = recv
    return result


def _local_laplacian(field: Any, gauge: Any, grid: Sequence[int], comm: Any,
                     rank: int, coordinate: Sequence[int]) -> Any:
    torch = _tb.torch
    x, y, z = int(field.shape[1]), int(field.shape[2]), int(field.shape[3])
    dtype = field.dtype
    device = field.device
    eye = torch.eye(3, dtype=dtype, device=device)
    out = 6.0 * field
    field_np = field.resolve_conj().detach().cpu().numpy()
    gauge_t = None if gauge is None else gauge.to(device=device, dtype=dtype)
    if gauge_t is None:
        gauge_full = torch.zeros((3, 3, 3, x, y, z), dtype=dtype, device=device)
        for d in range(3):
            gauge_full[:, :, d] = eye[..., None, None, None]
        gauge_t = gauge_full
    gauge_np = gauge_t.resolve_conj().detach().cpu().numpy()
    for d in range(3):
        axis = 1 + d
        u_mu = gauge_t[:, :, d, ...]
        u_dag = torch.conj(u_mu.transpose(0, 1))
        if int(grid[d]) == 1:
            f_plus = torch.roll(field, shifts=-1, dims=axis)
            f_minus = torch.roll(field, shifts=1, dims=axis)
            u_dag_minus = torch.roll(u_dag, shifts=1, dims=d + 2)
        else:
            f_plus_np = _exchange_face(field_np, d, comm, rank, coordinate,
                                       grid, forward=False)
            f_minus_np = _exchange_face(field_np, d, comm, rank, coordinate,
                                        grid, forward=True)
            u_dag_minus_np = _exchange_face(
                u_dag.resolve_conj().detach().cpu().numpy(), d, comm, rank,
                coordinate, grid, forward=True, offset=2)
            f_plus = torch.as_tensor(f_plus_np, dtype=dtype, device=device)
            f_minus = torch.as_tensor(f_minus_np, dtype=dtype, device=device)
            u_dag_minus = torch.as_tensor(
                u_dag_minus_np, dtype=dtype, device=device)
        term_f = torch.einsum("rc...,c...->r...", u_mu, f_plus)
        term_b = torch.einsum("rc...,c...->r...", u_dag_minus, f_minus)
        out = out - term_f - term_b
    return out


def laplacian_eigenpairs_mpi(
    *,
    backend: str,
    gauge: Any,
    lattice: Sequence[int],
    grid: Sequence[int],
    n_conv: int = 6,
    ncv: int = 60,
    tol: float = 1e-8,
    atol: float = 1e-8,
    dtype: Any = None,
    device: Any = None,
    v0: Any = None,
    seed: Optional[int] = None,
    comm: Any = None,
    verbose: bool = False,
):
    """Return ``(evals, evecs, info)`` for the domain-decomposed Laplacian."""
    torch = _tb.torch
    comm = _comm_of(comm)
    grid = tuple(int(value) for value in grid)
    if len(grid) == 3:
        grid = (grid[0], grid[1], grid[2], 1)
    if len(grid) != 4 or int(grid[3]) != 1:
        raise ValueError(f"grid must be 3D with grid[3]==1, got {grid}")
    lattice = tuple(int(value) for value in lattice)
    if len(lattice) != 3:
        raise ValueError(f"lattice must be [Lx,Ly,Lz], got {lattice}")
    if any(lattice[axis] % grid[axis] for axis in range(3)):
        raise ValueError(f"grid {grid} does not divide lattice {lattice}")
    if int(n_conv) <= 0 or int(ncv) <= 0:
        raise ValueError("n_conv and ncv must be positive")
    if int(ncv) < int(n_conv):
        raise ValueError("ncv must be at least n_conv")
    size = int(comm.Get_size())
    rank = int(comm.Get_rank())
    if int(np.prod(grid)) != size:
        raise ValueError(
            f"grid {grid} product does not match communicator size {size}")
    local = tuple(lattice[axis] // grid[axis] for axis in range(3))
    coordinate = _rank_coordinate(rank, grid)
    target_dtype = dtype
    if target_dtype is None:
        target_dtype = (gauge.dtype if hasattr(gauge, "dtype") and
                        _tb.torch.is_complex(gauge.dtype)
                        else torch.complex128)
    target_device = device
    if target_device is None and hasattr(gauge, "device"):
        target_device = gauge.device
    if gauge is None:
        eye = torch.eye(3, dtype=target_dtype, device=target_device)
        gauge = torch.zeros((3, 3, 3, *local), dtype=target_dtype,
                            device=target_device)
        for d in range(3):
            gauge[:, :, d] = eye[..., None, None, None]
    else:
        gauge = torch.as_tensor(gauge, dtype=target_dtype,
                                device=target_device)
    gauge_local = gauge

    def matvec(vector: Any) -> Any:
        return _local_laplacian(vector, gauge_local, grid, comm, rank,
                                coordinate)

    if v0 is None:
        rng = np.random.default_rng(
            None if seed is None else int(seed) + rank * 7919)
        flat = rng.standard_normal((3, *local)).astype(np.complex128)
        start = torch.as_tensor(flat, dtype=target_dtype,
                                device=target_device)
    else:
        start = torch.as_tensor(v0, dtype=target_dtype,
                                device=target_device)
    norm0 = _global_norm(comm, start)
    if norm0 <= 0.0:
        raise RuntimeError("zero Lanczos start vector")
    vectors = [start / norm0]
    alphas: list[float] = []
    betas: list[float] = []
    w = matvec(vectors[0])
    for step in range(int(ncv)):
        if step > 0:
            w = w - betas[step - 1] * vectors[step - 1]
        alpha = _global_dot(comm, vectors[step], w).real
        w = w - alpha * vectors[step]
        for _ in range(2):
            for basis in vectors:
                coefficient = _global_dot(comm, basis, w)
                w = w - coefficient * basis
        beta = _global_norm(comm, w)
        alphas.append(float(alpha))
        betas.append(float(beta))
        if verbose:
            print(
                f"PYQCU::SOLVER::LAPLACIENEIGENMPI:\n step={step} "
                f"alpha={alpha:.6e} beta={beta:.3e}", flush=True)
        if beta <= 1e-14 or step == int(ncv) - 1:
            break
        vectors.append(w / beta)
        w = matvec(vectors[-1])
    matrix = _tridiagonal(alphas, betas[:-1])
    theta, rotation = np.linalg.eigh(matrix)
    count = min(int(n_conv), len(theta))
    evals: list[float] = []
    evecs: list[Any] = []
    residuals: list[float] = []
    for index in range(count):
        coefficients = rotation[:, index]
        vector = None
        for weight, basis in zip(coefficients, vectors):
            term = basis * float(weight)
            vector = term if vector is None else vector + term
        image = matvec(vector)
        difference = image - float(theta[index]) * vector
        residual = _global_norm(comm, difference)
        evals.append(float(theta[index]))
        evecs.append(vector)
        residuals.append(float(residual))
    accepted = [
        residual <= max(float(tol) * abs(value), float(atol))
        for value, residual in zip(evals, residuals)
    ]
    info = {
        "status": "converged" if all(accepted) else "partial",
        "backend": backend,
        "lattice": list(lattice),
        "grid": list(grid),
        "local": list(local),
        "n_conv": int(n_conv),
        "ncv": int(ncv),
        "lanczos_steps": len(alphas),
        "converged": accepted,
        "true_residuals": residuals,
        "matvecs": len(alphas) + count,
    }
    return evals, evecs, info


__all__ = ["laplacian_eigenpairs_mpi"]
