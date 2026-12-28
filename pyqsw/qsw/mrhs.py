"""Four-stage multi-RHS production solver facade (``pyqsw.qsw.mrhs``).

SW port of the upstream ``pyqcu.mrhs`` production facade.  The public class
:class:`mrhs` (aliases :data:`MRHS` and :data:`dirac_mrhs`) manages a
shared-setup solve over a mutable group of rank-local right-hand sides:

1. :meth:`mrhs.give` stores the production inputs and parameters without
   copying the caller's tensors.  The hard-checked input form is a list of
   rank-local ``[spin=4, color=3, x, y, z, t]`` output tensors, a list of
   matching source tensors, a rank-local gauge ``[color=3, color=3, dir=4,
   x, y, z, t]``, the global ``[X, Y, Z, T]`` lattice and four-dimensional
   process grid.
2. :meth:`mrhs.init` initializes the solver once (Clover terms and optional
   Legacy-MG hierarchy/assets).
3. :meth:`mrhs.run` solves the **current** contents of the input list into
   the **current** caller-owned output tensors.  ``mrhs_batch`` groups
   sources into chunks of at most that size (a shorter tail is allowed);
   ``mrhs_batch=1`` runs one independent single-source transaction per
   source.  Results are written in place; the input list is never modified.
4. :meth:`mrhs.end` releases solver/intermediate resources.  It never clears
   or frees the caller's input, output or gauge objects.

Backends: ``"qsw"`` (default; SW native ``cpp/qsw`` library) and ``"torch"``
(reference :mod:`pyqsw.qsw.torch_backend`).  CUDA/KUPL backends are not
available in pyqsw and are rejected fail-closed.  Numpy arrays and CPU torch
tensors with matching complex64/complex128 dtype are accepted.

Reports are available through :attr:`mrhs.last_report` and
:attr:`mrhs.last_run_seconds`; per-source rows include iterations, relative
residual, convergence, stop reason, and the native multi-RHS scope/tile/
granularity fields.

The default Legacy-MG preset (``default_mg``) uses the SW-tuned qsw-mg
``best_mg`` configuration (L24/L32/L48 production tuning): ``dof=(12, 4)``
(E=4, e=12), ``mg_grid=(4, 4, 4, 4)``, ``outer="fgmres"``, ``smoother="mr"``,
``mu_pre=1``, ``mu_post=28``, ``nv_iters=3``, ``nv_tol=0.1``, ``restart=20``,
``coarse_max_iter=8``, ``coarse_tol=1e-16``, ``coarse_tol_factor=1e9`` and
``min_size=4`` for both ``qsw`` and ``torch`` backends.  Production SW
measurements additionally use ``tol=5e-9``, ``max_iter=80`` and
``PYQSW_MG_FINE64=1`` (L48 used per-axis coarse factors 4,4,4,2 when the
local half-time extent was not divisible by four).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from . import define, reference
from . import qsw as _qsw

__all__ = ["MRHS", "dirac_mrhs", "mrhs"]


def _env_truthy(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value != "" and value != "0"


def _env_int(name: str, default: int, low: int = 1, high: int = 16) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    if parsed < low or parsed > high:
        return default
    return parsed


def _torch_module() -> Any:
    try:
        import torch
        return torch
    except Exception:
        return None


def _is_torch_tensor(value: Any) -> bool:
    return (hasattr(value, "detach") and hasattr(value, "is_contiguous")
            and hasattr(value, "device") and hasattr(value, "dtype"))


def _is_tensor(value: Any) -> bool:
    return isinstance(value, np.ndarray) or _is_torch_tensor(value)


def _dtype_key(value: Any) -> str:
    dtype = str(value.dtype)
    if dtype in ("complex64", "torch.complex64"):
        return "complex64"
    if dtype in ("complex128", "torch.complex128"):
        return "complex128"
    return dtype


def _require_tensor(value: Any, name: str) -> Any:
    if not _is_tensor(value):
        raise TypeError(
            f"{name} must be a numpy.ndarray or CPU torch.Tensor "
            f"(complex64/complex128), got {type(value)!r}")
    key = _dtype_key(value)
    if key not in ("complex64", "complex128"):
        raise TypeError(
            f"{name} must be complex64 or complex128, got {value.dtype}")
    if _is_torch_tensor(value):
        device = str(getattr(value, "device", "cpu"))
        if device != "cpu":
            raise ValueError(f"{name} must be a CPU tensor, got device={device}")
        if not bool(value.is_contiguous()):
            raise ValueError(f"{name} must be contiguous")
    elif not bool(value.flags.c_contiguous):
        raise ValueError(f"{name} must be C-contiguous")
    return value


def _tuple4(values: Sequence[int], name: str) -> tuple[int, int, int, int]:
    try:
        result = tuple(int(value) for value in values)
    except TypeError as exc:
        raise TypeError(f"{name} must be four positive integers") from exc
    if len(result) != 4:
        raise ValueError(f"{name} must contain four extents, got {result}")
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} extents must be positive, got {result}")
    return result  # type: ignore[return-value]


def _mpi_state() -> tuple[int, int]:
    """Return (rank, size) for the active SW native MPI communicator."""
    if not _qsw.available():
        return 0, 1
    try:
        return int(_qsw.mpi_rank()), int(_qsw.mpi_size())
    except Exception:
        return 0, 1


def _as_numpy(value: Any) -> np.ndarray:
    if _is_torch_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _write_full(destination: Any, source_np: np.ndarray) -> None:
    """Write a full-lattice numpy result into the caller's output tensor."""
    if isinstance(destination, np.ndarray):
        if _dtype_key(destination) != _dtype_key(source_np):
            raise TypeError("output dtype changed between give() and solve")
        if tuple(destination.shape) != tuple(source_np.shape):
            raise RuntimeError("output shape changed between give() and solve")
        np.copyto(destination, source_np, casting="no")
        return
    if _is_torch_tensor(destination):
        torch = _torch_module()
        if torch is None:
            raise RuntimeError("torch backend tensor output requires torch")
        tensor = torch.from_numpy(np.ascontiguousarray(source_np))
        tensor = tensor.to(dtype=destination.dtype, device=destination.device)
        destination.copy_(tensor.reshape(tuple(destination.shape)))
        return
    raise TypeError(f"unsupported output tensor type {type(destination)!r}")


def _full_gauge_to_compact(gauge: np.ndarray) -> np.ndarray:
    """Convert ``[3,3,4,X,Y,Z,T]`` to compact parity gauge ``[2,3,3,4,X,Y,Z,T/2]``."""
    if gauge.ndim != 7 or tuple(gauge.shape[:3]) != (3, 3, 4):
        raise ValueError(
            f"expected full gauge [3,3,4,X,Y,Z,T], got {tuple(gauge.shape)}")
    if gauge.shape[6] % 2:
        raise ValueError("gauge time extent must be even")
    x, y, z, t = gauge.shape[3:]
    ht = t // 2
    compact = np.empty((2, 3, 3, 4, x, y, z, ht), dtype=gauge.dtype)
    flat = gauge.reshape(3, 3, 4, -1)
    for parity in (0, 1):
        idx = reference._parity_full_indices(x, y, z, ht, parity)
        compact[parity] = flat[..., idx].reshape(3, 3, 4, x, y, z, ht)
    return np.ascontiguousarray(compact)


def _full_fermion_to_planar(field: np.ndarray) -> np.ndarray:
    """Convert ``[4,3,X,Y,Z,T]`` to planar compact ``[2,4,3,X,Y,Z,T/2]``."""
    compact0 = reference.full_fermion_to_compact(field, 0)
    compact1 = reference.full_fermion_to_compact(field, 1)
    return np.ascontiguousarray(np.stack((compact0, compact1), axis=0))


def _planar_to_full(planar: np.ndarray) -> np.ndarray:
    out = reference.compact_fermion_to_full(np.ascontiguousarray(planar[0]), 0)
    out += reference.compact_fermion_to_full(np.ascontiguousarray(planar[1]), 1)
    return out


class _EnvGuard:
    """Temporarily set/unset env flags and restore them exactly on close."""

    def __init__(self, updates: dict[str, str | None]) -> None:
        self._updates = updates
        self._saved: dict[str, str | None] = {}

    def __enter__(self) -> "_EnvGuard":
        for key, value in self._updates.items():
            self._saved[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _native_report_row(row: dict[str, Any], *, source_index: int,
                       batch_index: int, iterations: Any, relative: Any,
                       converged: bool, stop_reason: str,
                       fused: bool, granularity: str, scope: str | None,
                       tile: int | None, group_solver: str | None) -> dict[str, Any]:
    row.update({
        "source_index": int(source_index),
        "batch_index": int(batch_index),
        "iterations": None if iterations is None else int(iterations),
        "vcycles": None,
        "relative_residual": relative,
        "independent_relative_residual": None,
        "native_full_relative_residual": relative,
        "native_relative_residual": relative,
        "residual_source": "qsw_native_full_operator_true_residual",
        "converged": bool(converged),
        "preconditioner_gate_events": 0,
        "stop_reason": stop_reason,
        "native_residual": None,
        "fused_multi_rhs_kernel": bool(fused),
        "native_multi_rhs_kernel": bool(fused),
        "fused_multi_rhs_scope": scope if fused else None,
        "native_multi_rhs_scope": scope if fused else None,
        "fused_rhs_width": int(tile or 0) if fused else 0,
        "batch_kernel_granularity": granularity,
        "native_group_solver": group_solver,
    })
    return row


class _QswStandaloneAdapter:
    """SW native Clover BiCGStab (levels=1) shared-setup adapter."""

    def __init__(self, owner: "mrhs", gauge_np: np.ndarray,
                 local_shape: tuple[int, int, int, int],
                 grid: tuple[int, int, int, int], rank: int, size: int,
                 phase: tuple[int, int, int, int], mixed: bool) -> None:
        self.owner = owner
        self.local_shape = local_shape
        self.grid = grid
        self.mixed = bool(mixed)
        np_dtype = gauge_np.dtype
        if self.mixed and _dtype_key(gauge_np) != "complex128":
            raise ValueError(
                "mixed_precision requires complex128 gauge/fermion inputs "
                "(the low-precision mirror is derived internally)")
        dtid = (define._LAT_C128_ if _dtype_key(gauge_np) == "complex128"
                else define._LAT_C64_)
        self.dtid = dtid
        self.np_dtype = np_dtype
        self.x, self.y, self.z, self.t = local_shape
        self.ht = self.t // 2
        self.g_compact = _full_gauge_to_compact(gauge_np)
        self.sp = np.zeros(101, dtype=np.int64)
        self.sp[define._SET_PTRS_BOUNDARY_PHASE_] = \
            define.encode_boundary_phase(phase)
        argv = define.make_argv(owner.mass, atol=owner.atol, csw=owner.csw,
                                data_type=dtid)
        self.clover = [None, None]
        self.clover_inv = [None, None]
        for parity in (0, 1):
            params = define.make_params(
                local_shape, parity=parity, data_type=dtid, plan=2,
                max_iter=owner.max_iter, grid=grid, node_rank=rank,
                node_size=size, set_index=parity)
            _qsw.applyInitQsw(self.sp, params, argv)
            clover = np.zeros((4, 3, 4, 3, self.x, self.y, self.z, self.ht),
                              dtype=np_dtype)
            clover_inv = np.zeros_like(clover)
            _qsw.applyCloversQsw(clover, clover_inv, self.g_compact,
                                 self.sp, params)
            _qsw.applyEndQsw(self.sp, params)
            self.clover[parity] = clover
            self.clover_inv[parity] = clover_inv
        self.solver_params = define.make_params(
            local_shape, parity=1, data_type=dtid, plan=1,
            max_iter=owner.max_iter, grid=grid, node_rank=rank,
            node_size=size, set_index=3)
        _qsw.applyInitQsw(self.sp, self.solver_params, argv)
        self._env: _EnvGuard | None = None
        if owner.mixed_precision:
            self._env = _EnvGuard({"PYQSW_CLOVER_MIXED": "1"})
            self._env.__enter__()
        self._closed = False

    def solve_batch(self, sources: list[np.ndarray], *, source_indices: list[int],
                    batch_index: int, tolerance: float) -> list[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("mrhs solver has been closed")
        count = len(sources)
        planar_in = np.empty((2, count, 4, 3, self.x, self.y, self.z,
                              self.ht), dtype=self.np_dtype)
        for index, source in enumerate(sources):
            planar_in[:, index] = _full_fermion_to_planar(source)
        planar_out = np.empty_like(planar_in)
        iterations = np.zeros(count, dtype=np.int32)
        relative = np.zeros(count, dtype=np.float64)
        tile = _env_int("PYQSW_MRHS_TILE", 8, 1, 16)
        if tile > count:
            tile = count
        started = perf_counter()
        _qsw.applyCloverBistabCgMultiRhsQsw(
            planar_out, planar_in, iterations, relative, self.g_compact,
            self.clover[0], self.clover[1], self.clover_inv[0],
            self.clover_inv[1], self.sp, self.solver_params,
            n_rhs=count, rhs_tile=tile)
        elapsed = perf_counter() - started
        outputs = [_planar_to_full(planar_out[:, index])
                   for index in range(count)]
        fused = count > 1
        scope = ("qsw_standalone_clover_bicgstab_fused_multi_rhs" if fused
                 else "qsw_standalone_clover_bicgstab_single_rhs")
        granularity = ("fused_multi_rhs_kernel" if fused
                       else "per_source_single_rhs")
        rows = []
        for offset in range(count):
            row: dict[str, Any] = {
                "seconds": float(elapsed),
                "batch_seconds": float(elapsed),
                "output": outputs[offset],
            }
            rel = float(relative[offset])
            ok = bool(np.isfinite(rel) and rel <= max(
                float(tolerance), 2048.0 * float(np.finfo(
                    np.float32 if self.dtid == define._LAT_C64_
                    else np.float64).eps)))
            _native_report_row(
                row, source_index=source_indices[offset],
                batch_index=batch_index, iterations=int(iterations[offset]),
                relative=rel, converged=ok,
                stop_reason="converged" if ok else "fail_closed",
                fused=fused, granularity=granularity, scope=scope,
                tile=tile if fused else None,
                group_solver="applyCloverBistabCgMultiRhsQsw")
            rows.append(row)
        return rows

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _qsw.applyEndQsw(self.sp, self.solver_params)
        except Exception:
            pass
        if self._env is not None:
            self._env.__exit__(None, None, None)
            self._env = None


def _qsw_legacy_mg_outer_words(
        outer: str, smoother: str, mu_pre: Any,
        mu_post: Any, ca_gcr_block_dim: int = 4) -> tuple[int, int]:
    """Encode the SW C Legacy-MG outer-mode word and ``mu_pre`` slot.

    Layout (vv shared with cuda-qcu/kupl):
      bits 0..7   : FGMRES(1) / MR(2) / Chebyshev(4) / CA-GCR(8) mode bits
      bits 16..23 : packed ``mu_post + 1`` (0 = unset)
      bits 24..31 : SW extension: CA-GCR block_dim (0 => CUDA default 4)

    ``outer='bicgstab'`` preserves the historical SW default word (zero ->
    FGMRES/MR/post20, pre=2) for ``smoother='default'/'mr'``.  CA-GCR
    (``outer='ca-gcr'``) and the Chebyshev smoother (``smoother='chebyshev'``)
    are implemented by the generic native kernels; Chebyshev spectral bounds
    are estimated once per smoothing call from ||A r||/||r|| (CUDA semantics:
    lambda_max=8*ratio, lambda_min=0.05*lambda_max) and have no free ABI
    parameters.  Invalid combinations fail closed.
    """
    outer_name = str(outer).strip().lower().replace("_", "-")
    smoother_name = str(smoother).strip().lower()
    if outer_name in {"cagcr", "gcr"}:
        outer_name = "ca-gcr"
    if outer_name not in ("bicgstab", "fgmres", "ca-gcr"):
        raise NotImplementedError(
            "qsw Legacy-MG supports outer='bicgstab', 'fgmres' or 'ca-gcr' "
            f"(chebyshev is a smoother); got outer={outer!r} "
            f"smoother={smoother!r}")
    if smoother_name not in ("", "default", "mr", "chebyshev"):
        raise NotImplementedError(
            "qsw Legacy-MG supports default/MR/Chebyshev smoother; got "
            f"outer={outer!r} smoother={smoother!r}")
    try:
        block_dim = int(ca_gcr_block_dim)
    except (TypeError, ValueError) as exc:
        raise ValueError("ca_gcr_block_dim must be an integer in [1, 16]") from exc
    if block_dim < 1 or block_dim > 16:
        raise ValueError(
            f"ca_gcr_block_dim must be in [1, 16], got {block_dim}")
    post = 20 if mu_post is None else int(mu_post)
    if post < 0 or post >= 255:
        raise ValueError(f"mu_post must be in [0, 254], got {post}")
    pre = None if mu_pre is None else int(mu_pre)
    if pre is not None and pre < 0:
        raise ValueError(f"mu_pre must be nonnegative or None, got {pre}")
    if outer_name == "bicgstab" and smoother_name in ("", "default", "mr"):
        nu_pre = 2 if pre is None else pre
        if post == 20:
            return 0, nu_pre
        raw = (((post + 1) & 0xFF) << 16) | 1
        return raw, (nu_pre if nu_pre > 0 else -1)
    if outer_name == "bicgstab":
        # Raw zero/legacy word cannot express Chebyshev; map to the equivalent
        # explicit FGMRES+Chebyshev word.
        outer_name = "fgmres"
    outer_bit = 8 if outer_name == "ca-gcr" else 1
    smooth_bit = 4 if smoother_name == "chebyshev" else 2
    raw = outer_bit | smooth_bit | (((post + 1) & 0xFF) << 16)
    if outer_name == "ca-gcr" and block_dim != 4:
        raw |= (block_dim & 0xFF) << 24
    nu_pre = 0 if pre is None else pre
    return raw, (nu_pre if nu_pre > 0 else -1)


def _load_qsw_coarse_asset(
        source: Any, *, transition: int, parent_shape: tuple[int, int, int, int],
        child_shape: tuple[int, int, int, int], e_parent: int, E_child: int,
        asset_np: Any, owner: Any, gauge_full: np.ndarray,
        phase: tuple[int, int, int, int], rank: int, size: int) -> dict[str, np.ndarray]:
    """Load and validate one Legacy-MG 33-tensor cached transition for qsw.

    Accepts an in-memory mapping or a global/ranked HDF5 cache path with
    sidecar manifest identity validation.  Returns contiguous arrays matching
    the native SW layouts (``lonv`` flat [E,e,Xf,Yf,Zf,Tf]).
    """
    from pathlib import Path as _Path
    from ..tools import _legacy_mg_cache as _cache

    def _as_arr(value: Any) -> np.ndarray:
        if _is_torch_tensor(value):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    bx = parent_shape[0] // child_shape[0]
    by = parent_shape[1] // child_shape[1]
    bz = parent_shape[2] // child_shape[2]
    bt = parent_shape[3] // child_shape[3]
    flat_lonv = (int(E_child), int(e_parent), *[int(v) for v in parent_shape])
    blocked_lonv = (int(E_child), int(e_parent),
                    int(child_shape[0]), int(bx),
                    int(child_shape[1]), int(by),
                    int(child_shape[2]), int(bz),
                    int(child_shape[3]), int(bt))
    expected = {
        "lonv": blocked_lonv,
        "hnn": (2, 4, int(E_child), int(E_child), *[int(v) for v in child_shape]),
        "hdg": (2, 2, 6, int(E_child), int(E_child),
                *[int(v) for v in child_shape]),
        "sit": (int(E_child), int(E_child), *[int(v) for v in child_shape]),
    }

    def _validate(values: dict[str, np.ndarray], origin: str) -> dict[str, np.ndarray]:
        missing = sorted(set(("lonv", "hnn", "hdg", "sit")) - set(values))
        if missing:
            raise ValueError(
                f"Legacy MG {origin} is missing datasets {missing}")
        out: dict[str, np.ndarray] = {}
        lonv = np.asarray(values["lonv"])
        if tuple(lonv.shape) == blocked_lonv:
            lonv = lonv.reshape(flat_lonv)
        elif tuple(lonv.shape) != flat_lonv:
            raise ValueError(
                f"Legacy MG {origin} lonv shape {tuple(lonv.shape)} != "
                f"expected {blocked_lonv} (or flat {flat_lonv})")
        if lonv.dtype not in (np.complex64, np.complex128):
            raise TypeError(
                f"Legacy MG {origin} lonv dtype {lonv.dtype} is not complex")
        out["lonv"] = np.ascontiguousarray(lonv, dtype=asset_np)
        for name in ("hnn", "hdg", "sit"):
            arr = np.asarray(values[name])
            if tuple(arr.shape) != expected[name]:
                raise ValueError(
                    f"Legacy MG {origin} {name} shape {tuple(arr.shape)} != "
                    f"expected {expected[name]}")
            if arr.dtype not in (np.complex64, np.complex128):
                raise TypeError(
                    f"Legacy MG {origin} {name} dtype {arr.dtype} is not complex")
            out[name] = np.ascontiguousarray(arr, dtype=asset_np)
        return out

    if isinstance(source, dict):
        return _validate({name: _as_arr(source[name]) for name in
                          ("lonv", "hnn", "hdg", "sit") if name in source},
                         f"asset mapping (transition {transition})")
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError(
            "coarse_assets entries must be HDF5 cache paths or mappings, got "
            f"{type(source)!r}")
    path = _Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Legacy MG asset cache not found: {path}")
    dtype_name = "c64" if np.dtype(asset_np) == np.dtype(np.complex64) else "c128"
    gauge_raw = np.ascontiguousarray(gauge_full)
    canonical_hash = _cache.logical_array_sha256(gauge_raw)
    builder = str(getattr(owner, "nv_builder", "") or _cache.NULL_VECTOR_BUILDER)
    identity = _cache.legacy_mg_cache_identity(
        lattice=tuple(int(v) for v in owner.whole_lat_size),
        dtype=dtype_name,
        mass=float(owner.mass),
        csw=float(owner.csw),
        dof=[int(e_parent), int(E_child)],
        mg_grid=tuple(int(v) for v in owner.mg_grid),
        nv_iters=int(owner.nv_iters),
        seed=int(owner.seed),
        nv_builder=builder,
        boundary_phase=[int(v) for v in phase],
        gauge_canonical_sha256=canonical_hash,
        gauge_sha256=canonical_hash,
        transition=int(transition),
    )
    ranked = _cache.is_legacy_mg_ranked_cache(path)
    verify_file = bool(_env_truthy("PYQSW_MG_CACHE_VERIFY_FILE_SHA"))
    _cache.validate_legacy_mg_cache(
        path, identity, verify_file_sha256=verify_file,
        verify_dataset_sha256=True,
        ranks=([int(rank)] if ranked and size > 1 else None))
    if ranked:
        manifest = _cache.read_legacy_mg_ranked_manifest(path)
        if tuple(int(v) for v in manifest.get("process_grid", ())) != tuple(
                int(v) for v in owner.grid_size):
            raise ValueError(
                f"ranked cache process_grid {manifest.get('process_grid')} != "
                f"grid_size {tuple(owner.grid_size)}")
        if tuple(int(v) for v in manifest.get("local_coarse", ())) != tuple(
                int(v) for v in child_shape):
            raise ValueError(
                f"ranked cache local_coarse {manifest.get('local_coarse')} != "
                f"expected {child_shape}")
        coordinate = tuple(int(v) for v in np.unravel_index(
            int(rank), tuple(int(v) for v in owner.grid_size), order="C"))
        starts = tuple(coordinate[axis] * int(child_shape[axis])
                       for axis in range(4))
        raw_assets = _cache.load_legacy_mg_cache_slab(
            path, asset_np, starts=starts, local_shape=child_shape)
    else:
        raw_assets = _cache.load_legacy_mg_cache_slab(path, asset_np)
        if size > 1:
            # A global cache read by a multi-rank run: slice each rank's local
            # coarse hyperslab from the assembled tensors.
            coordinate = tuple(int(v) for v in np.unravel_index(
                int(rank), tuple(int(v) for v in owner.grid_size), order="C"))
            starts = tuple(coordinate[axis] * int(child_shape[axis])
                           for axis in range(4))
            sliced: dict[str, np.ndarray] = {}
            for name, value in raw_assets.items():
                if name == "lonv":
                    axes = (2, 4, 6, 8)
                elif name == "hnn":
                    axes = (4, 5, 6, 7)
                elif name == "hdg":
                    axes = (5, 6, 7, 8)
                else:
                    axes = (2, 3, 4, 5)
                if value.ndim == 10 and name == "lonv":
                    # local blocked shape uses child extents on coarse axes
                    selection = [slice(None)] * 10
                    for axis, h5_axis in enumerate(axes):
                        selection[h5_axis] = slice(
                            starts[axis], starts[axis] + child_shape[axis])
                    sliced[name] = np.ascontiguousarray(value[tuple(selection)])
                else:
                    selection = [slice(None)] * value.ndim
                    for axis, h5_axis in enumerate(axes):
                        selection[h5_axis] = slice(
                            starts[axis], starts[axis] + child_shape[axis])
                    sliced[name] = np.ascontiguousarray(value[tuple(selection)])
            raw_assets = sliced
    return _validate(raw_assets, f"cache {path}")


class _QswLegacyMgAdapter:
    """SW native two-level Legacy-MG shared-setup adapter (c128 API)."""

    def __init__(self, owner: "mrhs", gauge_np: np.ndarray,
                 local_shape: tuple[int, int, int, int],
                 grid: tuple[int, int, int, int], rank: int, size: int,
                 phase: tuple[int, int, int, int]) -> None:
        self.owner = owner
        self.local_shape = local_shape
        self.grid = grid
        if _dtype_key(gauge_np) != "complex128":
            raise ValueError(
                "qsw Legacy-MG requires complex128 gauge/fermion inputs "
                f"(got {gauge_np.dtype})")
        self.x, self.y, self.z, self.t = local_shape
        self.ht = self.t // 2
        self.xf, self.yf, self.zf, self.tf = (
            self.x, self.y, self.z, self.ht)
        self.mixed = bool(
            owner.mixed_precision or _env_truthy("PYQSW_MG_FINE64")
            or _env_truthy("PYQCU_MG_COARSE_C64")
            or _env_truthy("PYQCU_MG_FINE64"))
        self.num_levels = int(owner.levels)
        if self.num_levels < 2:
            raise NotImplementedError(
                "qsw Legacy-MG requires levels>=2")
        if self.mixed and self.num_levels > 2:
            raise NotImplementedError(
                "qsw mixed-precision Legacy-MG supports levels=2 only; "
                f"levels={self.num_levels} is fail-closed")
        raw_assets = owner.coarse_assets
        if raw_assets is None:
            self.asset_sources: list[Any] = []
        elif isinstance(raw_assets, (str, os.PathLike, dict)):
            self.asset_sources = [raw_assets]
        else:
            self.asset_sources = list(raw_assets)
        if self.asset_sources and len(self.asset_sources) < self.num_levels - 1:
            raise ValueError(
                f"levels={self.num_levels} requires {self.num_levels - 1} "
                f"coarse_assets transitions, got {len(self.asset_sources)}")
        if self.num_levels > 2 and int(size) > 1 and len(
                self.asset_sources) < self.num_levels - 1:
            raise NotImplementedError(
                "qsw Legacy-MG levels>2 multi-rank in-run hierarchy "
                "construction is fail-closed (the transition stencil builder "
                "is single-rank); supply cached coarse_assets for all "
                "transitions or use levels=2")
        self.outer_mode_word, self.mu_pre_word = _qsw_legacy_mg_outer_words(
            owner.outer, owner.smoother, owner.mu_pre, owner.mu_post,
            ca_gcr_block_dim=getattr(owner, "ca_gcr_block_dim", 4))
        self.phase = tuple(int(v) for v in phase)
        self.rank = int(rank)
        self.size = int(size)
        self._gauge_full = np.ascontiguousarray(gauge_np)
        mgx, mgy, mgz, mgt = (int(v) for v in owner.mg_grid)
        self.level_shapes: list[tuple[int, int, int, int]] = []
        parent_shape = (self.xf, self.yf, self.zf, self.tf)
        for _level in range(1, self.num_levels):
            if (parent_shape[0] % mgx or parent_shape[1] % mgy or
                    parent_shape[2] % mgz or parent_shape[3] % mgt):
                raise ValueError(
                    f"mg_grid {owner.mg_grid} does not divide Legacy-MG "
                    f"geometry {parent_shape} at level {_level}")
            child_shape = (parent_shape[0] // mgx, parent_shape[1] // mgy,
                           parent_shape[2] // mgz, parent_shape[3] // mgt)
            if min(child_shape) < 1:
                raise ValueError(
                    "every coarse Legacy-MG extent must be positive")
            self.level_shapes.append(child_shape)
            parent_shape = child_shape
        self.xc, self.yc, self.zc, self.tc = self.level_shapes[0]
        self.e = 12
        self.E = int(owner.dof[1]) if len(owner.dof) > 1 else 0
        if self.E <= 0:
            raise ValueError("dof[1] (Legacy-MG null-vector count) must be positive")
        if len(owner.dof) < self.num_levels:
            raise ValueError(
                f"dof must provide {self.num_levels} levels, got {owner.dof}")
        self.sp = np.zeros(101, dtype=np.int64)
        self.sp[define._SET_PTRS_BOUNDARY_PHASE_] = \
            define.encode_boundary_phase(phase)
        self.g128 = _full_gauge_to_compact(gauge_np)
        self.g64 = np.ascontiguousarray(self.g128.astype(np.complex64))
        argv128 = define.make_argv(owner.mass, atol=owner.atol, csw=owner.csw,
                                   data_type=define._LAT_C128_)
        self.cl128 = [None, None]
        self.ci128 = [None, None]
        for parity in (0, 1):
            params = define.make_params(
                local_shape, parity=parity, data_type=define._LAT_C128_,
                plan=2, max_iter=owner.max_iter, grid=grid, node_rank=rank,
                node_size=size, set_index=parity)
            _qsw.applyInitQsw(self.sp, params, argv128)
            clover = np.zeros((4, 3, 4, 3, self.x, self.y, self.z, self.ht),
                              dtype=np.complex128)
            cinv = np.zeros_like(clover)
            _qsw.applyCloversQsw(clover, cinv, self.g128, self.sp, params)
            _qsw.applyEndQsw(self.sp, params)
            self.cl128[parity] = clover
            self.ci128[parity] = cinv
        self.cl64 = [np.ascontiguousarray(c.astype(np.complex64))
                     for c in self.cl128]
        self.ci64 = [np.ascontiguousarray(c.astype(np.complex64))
                     for c in self.ci128]
        updates: dict[str, str | None] = {}
        if self.mixed:
            updates["PYQSW_MG_FINE64"] = "1"
        else:
            updates["PYQSW_MG_FINE64"] = None
        self._env: _EnvGuard | None = _EnvGuard(updates)
        self._env.__enter__()
        asset_dtid = (define._LAT_C64_ if self.mixed
                      else define._LAT_C128_)
        asset_np = (np.complex64 if self.mixed else np.complex128)
        g_asset = self.g64 if self.mixed else self.g128
        cl_asset = self.cl64 if self.mixed else self.cl128
        ci_asset = self.ci64 if self.mixed else self.ci128
        p_asset = define.make_params(
            local_shape, parity=1, data_type=asset_dtid, plan=1,
            max_iter=owner.max_iter, grid=grid, node_rank=rank,
            node_size=size, set_index=2)
        for li in range(1, self.num_levels):
            base = define._MG_LEVEL1_E_ + 8 * (li - 1)
            p_asset[base + 0] = int(owner.dof[li])
            shape = self.level_shapes[li - 1]
            p_asset[base + 1] = int(shape[0])
            p_asset[base + 2] = int(shape[1])
            p_asset[base + 3] = int(shape[2])
            p_asset[base + 4] = int(shape[3])
            p_asset[base + 6] = asset_dtid
        asset_argv = define.make_argv(
            owner.mass, atol=owner.atol, csw=owner.csw, data_type=asset_dtid)
        _qsw.applyInitQsw(self.sp, p_asset, asset_argv)
        self._assets: list[dict[str, np.ndarray]] = []
        self._asset_refs: list[Any] = [g_asset, cl_asset, ci_asset]
        prev_sit = prev_hnn = prev_hdg = None
        try:
            for li in range(1, self.num_levels):
                transition = li - 1
                parent_shape = ((self.xf, self.yf, self.zf, self.tf)
                                if li == 1 else self.level_shapes[li - 2])
                child_shape = self.level_shapes[li - 1]
                e_parent = 12 if li == 1 else int(owner.dof[li - 1])
                E_child = int(owner.dof[li])
                if E_child <= 0:
                    raise ValueError(
                        f"dof[{li}] (Legacy-MG null-vector count) must be positive")
                source = (self.asset_sources[transition]
                          if transition < len(self.asset_sources) else None)
                if source is not None:
                    loaded = _load_qsw_coarse_asset(
                        source, transition=transition,
                        parent_shape=tuple(int(v) for v in parent_shape),
                        child_shape=tuple(int(v) for v in child_shape),
                        e_parent=e_parent, E_child=E_child,
                        asset_np=asset_np, owner=owner,
                        gauge_full=self._gauge_full, phase=self.phase,
                        rank=rank, size=size)
                    nv = loaded["lonv"]
                    sit = loaded["sit"]
                    hnn = loaded["hnn"]
                    hdg = loaded["hdg"]
                elif li == 1:
                    nv = np.zeros(
                        (E_child, e_parent, *parent_shape), dtype=asset_np)
                    _qsw.applyMultigridBuildNullVectorsQsw(
                        nv, g_asset, cl_asset[0], cl_asset[1],
                        ci_asset[0], ci_asset[1], self.sp, p_asset,
                        E_child, e_parent, *parent_shape, *child_shape,
                        nv_iters=owner.nv_iters, seed=owner.seed,
                        nv_tol=owner.nv_tol)
                    sit = np.zeros(
                        (E_child, E_child, *child_shape), dtype=asset_np)
                    hnn = np.zeros(
                        (2, 4, E_child, E_child, *child_shape), dtype=asset_np)
                    hdg = np.zeros(
                        (2, 2, 6, E_child, E_child, *child_shape),
                        dtype=asset_np)
                    rc = _qsw.applyMultigridBuildStencilTaggedQsw(
                        sit, hnn, hdg, nv, g_asset, cl_asset[0], cl_asset[1],
                        ci_asset[0], ci_asset[1], self.sp, p_asset,
                        E_child, e_parent, *parent_shape, *child_shape)
                    if rc != 0:
                        raise RuntimeError(
                            f"Legacy-MG tagged stencil builder failed: {rc}")
                else:
                    nv = np.zeros(
                        (E_child, e_parent, *parent_shape), dtype=asset_np)
                    rc = _qsw.applyMultigridBuildTransitionNullVectorsQsw(
                        nv, prev_sit, prev_hnn, prev_hdg, self.sp, p_asset,
                        E_child, e_parent, *parent_shape, *child_shape,
                        nv_iters=owner.nv_iters, seed=owner.seed,
                        nv_tol=owner.nv_tol)
                    if rc != 0:
                        raise RuntimeError(
                            "Legacy-MG transition null-vector builder failed: "
                            f"{rc}")
                    sit = np.zeros(
                        (E_child, E_child, *child_shape), dtype=asset_np)
                    hnn = np.zeros(
                        (2, 4, E_child, E_child, *child_shape), dtype=asset_np)
                    hdg = np.zeros(
                        (2, 2, 6, E_child, E_child, *child_shape),
                        dtype=asset_np)
                    rc = _qsw.applyMultigridBuildTransitionStencilQsw(
                        sit, hnn, hdg, nv, prev_sit, prev_hnn, prev_hdg,
                        self.sp, p_asset, E_child, e_parent,
                        *parent_shape, *child_shape,
                        batch_size=_env_int("PYQSW_MG_TRANSITION_BATCH", 8, 1, 64))
                    if rc != 0:
                        raise RuntimeError(
                            "Legacy-MG transition stencil builder failed: "
                            f"{rc}")
                slot = 30 + 4 * transition
                self.sp[slot + 0] = nv.ctypes.data
                self.sp[slot + 1] = hnn.ctypes.data
                self.sp[slot + 2] = hdg.ctypes.data
                self.sp[slot + 3] = sit.ctypes.data
                self._assets.append(
                    {"lonv": nv, "sit": sit, "hnn": hnn, "hdg": hdg})
                prev_sit, prev_hnn, prev_hdg = sit, hnn, hdg
        except Exception:
            try:
                _qsw.applyEndQsw(self.sp, p_asset)
            except Exception:
                pass
            raise
        _qsw.applyEndQsw(self.sp, p_asset)
        self.p_solver = define.make_params(
            local_shape, parity=1, data_type=define._LAT_C128_, plan=1,
            max_iter=owner.max_iter, grid=grid, node_rank=rank,
            node_size=size, set_index=0)
        self.p_solver[define._MG_NUM_LEVEL_] = int(self.num_levels)
        for li in range(1, self.num_levels):
            base = define._MG_LEVEL1_E_ + 8 * (li - 1)
            shape = self.level_shapes[li - 1]
            self.p_solver[base + 0] = int(owner.dof[li])
            self.p_solver[base + 1] = int(shape[0])
            self.p_solver[base + 2] = int(shape[1])
            self.p_solver[base + 3] = int(shape[2])
            self.p_solver[base + 4] = int(shape[3])
            self.p_solver[base + 5] = int(owner.coarse_max_iter)
            self.p_solver[base + 6] = asset_dtid
            self.p_solver[base + 7] = int(owner.restart)
        self.p_solver[define._MG_USE_OUTER_MODE_] = int(self.outer_mode_word)
        self.p_solver[define._MG_MU_PRE_] = int(self.mu_pre_word)
        solver_argv = define.make_argv(
            owner.mass, atol=owner.atol, csw=owner.csw,
            data_type=define._LAT_C128_)
        for li in range(1, self.num_levels):
            idx = define._MG_LEVEL1_ATOL_ + (li - 1)
            if idx < len(solver_argv):
                solver_argv[idx] = float(owner.coarse_tol)
        _qsw.applyInitQsw(self.sp, self.p_solver, solver_argv)
        dummy_out = np.zeros((2, 4, 3, self.xf, self.yf, self.zf, self.tf),
                             dtype=np.complex128)
        dummy_in = np.zeros_like(dummy_out)
        rc = _qsw.applyCloverMultigridPreconditionerInitQsw(
            dummy_out, dummy_in, self.g128, self.cl128[0], self.cl128[1],
            self.ci128[0], self.ci128[1], self.sp, self.p_solver)
        if rc != 0:
            self._env.__exit__(None, None, None)
            raise RuntimeError(
                f"Legacy-MG preconditioner init failed: status {rc}")
        self._closed = False

    def solve_batch(self, sources: list[np.ndarray], *, source_indices: list[int],
                    batch_index: int, tolerance: float) -> list[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("mrhs solver has been closed")
        count = len(sources)
        planar_in = np.empty((2, count, 4, 3, self.xf, self.yf, self.zf,
                              self.tf), dtype=np.complex128)
        for index, source in enumerate(sources):
            planar_in[:, index] = _full_fermion_to_planar(source)
        planar_out = np.empty_like(planar_in)
        iterations = np.zeros(count, dtype=np.int32)
        relative = np.zeros(count, dtype=np.float64)
        tile = _env_int("PYQSW_MG_MRHS_TILE", 4, 1, 16)
        started = perf_counter()
        rc = _qsw.applyCloverMultigridMultiRhsQsw(
            planar_out, planar_in, iterations, relative, self.sp,
            self.p_solver, count, tile)
        elapsed = perf_counter() - started
        if rc != 0:
            raise RuntimeError(
                f"applyCloverMultigridMultiRhsQsw failed: status {rc}")
        outputs = [_planar_to_full(planar_out[:, index])
                   for index in range(count)]
        fused = bool(self.mixed and count > 1)
        scope = ("qsw_legacy_mg_mixed_fused_multi_rhs" if self.mixed
                 else "qsw_legacy_mg_homogeneous_per_source")
        granularity = ("fused_multi_rhs_kernel" if fused
                       else "per_source_single_rhs")
        rows = []
        for offset in range(count):
            row: dict[str, Any] = {
                "seconds": float(elapsed),
                "batch_seconds": float(elapsed),
                "output": outputs[offset],
            }
            rel = float(relative[offset])
            ok = bool(np.isfinite(rel) and rel <= max(
                float(tolerance), 128.0 * float(np.finfo(np.float64).eps)))
            _native_report_row(
                row, source_index=source_indices[offset],
                batch_index=batch_index, iterations=int(iterations[offset]),
                relative=rel, converged=ok,
                stop_reason="converged" if ok else "fail_closed",
                fused=fused, granularity=granularity, scope=scope,
                tile=min(tile, count) if fused else None,
                group_solver="persistent_CloverMg_qsw")
            rows.append(row)
        return rows

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _qsw.applyCloverMultigridPreconditionerEndQsw(self.sp,
                                                          self.p_solver)
        except Exception:
            pass
        try:
            _qsw.applyEndQsw(self.sp, self.p_solver)
        except Exception:
            pass
        if self._env is not None:
            self._env.__exit__(None, None, None)
            self._env = None


class _TorchAdapter:
    """Torch reference backend adapter (levels=1 mixed/plain, levels>=2 MG)."""

    def __init__(self, owner: "mrhs", gauge_np: np.ndarray,
                 local_shape: tuple[int, int, int, int],
                 grid: tuple[int, int, int, int], phase: tuple[int, int, int, int],
                 ) -> None:
        self.owner = owner
        self.local_shape = local_shape
        self.grid = grid
        torch = _torch_module()
        if torch is None:
            raise RuntimeError("torch backend requested but torch is unavailable")
        self.torch = torch
        self.tb = __import__("pyqsw.qsw.torch_backend", fromlist=["_"])
        self.gauge_key = _dtype_key(gauge_np)
        if owner.mixed_precision and self.gauge_key != "complex128":
            raise ValueError(
                "mixed_precision requires complex128 gauge/fermion inputs "
                "(the low-precision mirror is derived internally)")
        if _is_torch_tensor(owner.local_gauge_in_CCDxyzt):
            self.gauge = owner.local_gauge_in_CCDxyzt
        else:
            self.gauge = torch.from_numpy(np.ascontiguousarray(gauge_np))
        self.kappa = float(owner.kappa)
        self.u_0 = float(owner.u_0) if not _is_tensor(owner.u_0) else \
            float(np.asarray(owner.u_0).reshape(-1)[0])
        real_dtype = (torch.float64 if _dtype_key(gauge_np) == "complex128"
                      else torch.float32)
        self.u0_tensor = torch.tensor([self.u_0], dtype=real_dtype)
        self.levels = owner.levels
        if str(owner.smoother).strip().lower() not in ("", "default", "mr"):
            raise NotImplementedError(
                "torch backend Legacy-MG supports default/MR smoother only; "
                f"got smoother={owner.smoother!r}")
        self.mg = None
        if owner.mixed_precision and (
                owner.solver != "bicgstab" or owner.levels != 1
                or owner.support_parity):
            raise ValueError(
                "mixed_precision standalone BiCGStab requires "
                "solver='bicgstab' (levels=1) and support_parity=False")
        clover = self.tb.make_clover(
            self.gauge, kappa=self.kappa, u_0=self.u_0,
            support_parallel=(math.prod(grid) > 1), verbose=False,
            csw=float(owner.csw))
        self.clover = clover
        self._ops: dict[str, Any] = {}
        # Upstream torch mrhs uses LegacyMultigrid for all non-mixed paths
        # (including solver='bicgstab'/levels=1); mixed uses the standalone
        # reliable-update solver.
        self.use_mg = not bool(owner.mixed_precision)
        if self.use_mg:
            from pyqsw.torch import solver as _torch_solver
            mg_cls = getattr(
                _torch_solver, "LegacyMultigrid", self.tb.LegacyMultigrid)
            self.mg = mg_cls(
                dtype_list=[self.gauge.dtype] * int(owner.levels),
                device_list=[self.gauge.device] * int(owner.levels),
                U=self.gauge, clover_term=clover, kappa=self.kappa,
                u_0=self.u0_tensor, min_size=int(owner.min_size),
                max_level=int(owner.levels), mg_grid_size=list(owner.mg_grid),
                dof_list=list(owner.dof), tol=float(owner.atol),
                max_iter=int(owner.max_iter), num_restart=int(owner.restart),
                support_parity=bool(owner.support_parity),
                verbose=bool(owner.qcu_verbose), seed=int(owner.seed),
                coarse_assets=owner.coarse_assets,
                coarse_tol=float(owner.coarse_tol),
                coarse_max_iter=int(owner.coarse_max_iter),
                process_grid=list(grid), outer_solver=str(owner.outer),
                ca_gcr_block_dim=int(getattr(owner, "ca_gcr_block_dim", 4)),
                boundary_phase=owner.boundary_phase,
                t_boundary=owner.t_boundary, mu_pre=owner.mu_pre,
                mu_post=owner.mu_post)
            self.mg.init()
        self._closed = False

    def _operator(self, dtype: Any) -> Any:
        key = str(dtype)
        if key in self._ops:
            return self._ops[key]
        tb = self.tb
        gauge_dt = self.gauge.to(dtype=dtype)
        clover_dt = tb.make_clover(
            gauge_dt, kappa=self.kappa, u_0=self.u_0,
            csw=float(self.owner.csw),
            support_parallel=(math.prod(self.grid) > 1), verbose=False)
        op = tb.OperatorTorch(
            U=gauge_dt, clover_term=clover_dt,
            kappa=self.kappa, u_0=self.u_0,
            support_parity=False, parity_only=False, verbose=False,
            boundary_phase=self.owner.boundary_phase,
            t_boundary=self.owner.t_boundary)
        self._ops[key] = op
        return op

    def fused_batch_available(self) -> bool:
        if os.environ.get("PYQCU_MRHS_FUSED", "1").lower() in (
                "0", "false", "off", "no"):
            return False
        if self.mg is not None:
            fn = getattr(self.mg, "fused_batch_available", None)
            return bool(fn()) if fn is not None else False
        return True

    def _single_row(self, report: dict[str, Any], *, source_index: int,
                    batch_index: int, seconds: float) -> dict[str, Any]:
        relative = report.get("full_relative_residual")
        if relative is None:
            relative = report.get("native_relative_residual")
        if relative is None:
            samples = report.get("iteration_samples")
            if isinstance(samples, list) and samples:
                relative = samples[-1].get("relative_residual")
        if relative is None:
            history = report.get("convergence_history")
            if isinstance(history, list) and history:
                hv = history[-1]
                if isinstance(hv, (int, float)):
                    relative = float(hv)
        if relative is None:
            relative = report.get("relative_true_residual")
        return {
            "source_index": int(source_index),
            "batch_index": int(batch_index),
            "seconds": float(seconds),
            "iterations": report.get("iterations"),
            "vcycles": report.get("vcycles"),
            "relative_residual": relative,
            "independent_relative_residual": report.get(
                "independent_relative_residual"),
            "native_full_relative_residual": report.get(
                "native_full_relative_residual"),
            "residual_source": report.get("residual_source"),
            "converged": report.get("converged"),
            "preconditioner_gate_events": report.get(
                "preconditioner_gate_events"),
            "stop_reason": report.get("stop_reason"),
            "native_residual": report.get("native_residual"),
        }

    def solve_batch(self, sources: list[np.ndarray], *, source_indices: list[int],
                    batch_index: int, tolerance: float) -> list[dict[str, Any]]:
        if self._closed:
            raise RuntimeError("mrhs solver has been closed")
        torch = self.torch
        tb = self.tb
        count = len(sources)
        dtype = self.gauge.dtype
        started = perf_counter()
        if self.mg is not None:
            tensors = []
            for s in sources:
                if _is_torch_tensor(s):
                    tensors.append(s if s.dtype == dtype else s.to(dtype=dtype))
                else:
                    tensors.append(torch.from_numpy(
                        np.ascontiguousarray(s)).to(dtype=dtype))
            outputs = [torch.empty_like(t) for t in tensors]
            out_rows = []
            if count > 1 and self.fused_batch_available():
                rows = self.mg.solve_batch(
                    tensors, outputs, source_indices=source_indices,
                    batch_index=batch_index, tolerance=float(tolerance))
                for offset, row in enumerate(rows):
                    r = dict(row)
                    if r.get("seconds") is None:
                        r["seconds"] = None
                    r["output"] = outputs[offset].detach().cpu().numpy()
                    out_rows.append(r)
            else:
                for i in range(count):
                    t0 = perf_counter()
                    x = self.mg.solve(tensors[i])
                    seconds = perf_counter() - t0
                    outputs[i].copy_(x)
                    report = getattr(self.mg, "last_solve_report", None) or {}
                    row = self._single_row(
                        report, source_index=source_indices[i],
                        batch_index=batch_index, seconds=seconds)
                    row["output"] = outputs[i].detach().cpu().numpy()
                    out_rows.append(row)
            return out_rows
        # mixed-precision standalone path
        flat_sources = [torch.from_numpy(np.ascontiguousarray(s)).to(
            dtype=torch.complex128).reshape(12, *self.local_shape)
            for s in sources]
        if count > 1:
            batch = torch.stack(flat_sources, dim=0)
            x, report = tb.mixed_bistabcg_batch_torch(
                batch, self._operator, low_dtype=torch.complex64,
                high_dtype=torch.complex128, tol=float(self.owner.atol),
                max_iter=int(self.owner.max_iter), chunk=70, verbose=False)
            elapsed = perf_counter() - started
            per_source = elapsed / float(count)
            rel_list = report["relative_true_residuals"]
            iter_list = report["iterations"]
            stop_list = report["stop_reasons"]
            rows = []
            for offset in range(count):
                relative = float(rel_list[offset])
                row = {
                    "source_index": int(source_indices[offset]),
                    "batch_index": int(batch_index),
                    "seconds": float(per_source),
                    "batch_seconds": float(elapsed),
                    "iterations": int(iter_list[offset]),
                    "vcycles": None,
                    "relative_residual": relative,
                    "full_relative_residual": relative,
                    "independent_relative_residual": relative,
                    "native_full_relative_residual": None,
                    "native_relative_residual": None,
                    "residual_source": "torch_batched_high_precision_true_residual",
                    "preconditioner_gate_events": 0,
                    "stop_reason": str(stop_list[offset]),
                    "native_residual": None,
                    "converged": bool(relative <= float(tolerance)),
                    "fused_multi_rhs_kernel": True,
                    "native_multi_rhs_kernel": False,
                    "batch_kernel_granularity": "batched_torch_operator_krylov",
                    "fused_rhs_width": int(count),
                    "fused_rhs_total": int(count),
                    "fused_multi_rhs_scope": (
                        "torch_batched_mixed_standalone_low_c64_high_c128_"
                        "bicgstab_matvec_vector_ops;reliable_update_batched"),
                    "native_group_solver": "torch_mixed_bistabcg_batched",
                }
                x_full = x[offset].reshape(4, 3, *self.local_shape)
                row["output"] = x_full.detach().cpu().numpy()
                rows.append(row)
            return rows
        t0 = perf_counter()
        x, report = tb.mixed_bistabcg_torch(
            flat_sources[0], self._operator, low_dtype=torch.complex64,
            high_dtype=torch.complex128, tol=float(self.owner.atol),
            max_iter=int(self.owner.max_iter), chunk=70, verbose=False)
        seconds = perf_counter() - t0
        report = {
            **report,
            "backend": "torch",
            "variant": "mixed_standalone",
            "stop_reason": ("converged" if report.get("converged")
                            else "iteration_limit"),
        }
        # preserve relative_true_residual for generic report mapping
        report["full_relative_residual"] = report.get("relative_true_residual")
        row = self._single_row(report, source_index=source_indices[0],
                               batch_index=batch_index, seconds=seconds)
        row["output"] = x.reshape(4, 3, *self.local_shape).detach().cpu().numpy()
        return [row]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.mg is not None:
            try:
                close = getattr(self.mg, "close", None)
                if callable(close):
                    close()
                else:
                    end = getattr(self.mg, "end", None)
                    if callable(end):
                        end()
            except Exception:
                pass
        self._ops.clear()


class mrhs:
    """Four-stage shared-setup multi-RHS solver (give / init / run / end)."""

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._solver: Any = None
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None
        self._init_seconds: float | None = None
        self._init_gauge_ref: Any = None
        self.mrhs_batch = 4
        self.qcu_verbose = False
        self.mrhs_verbose = False
        self.backend = "qsw"

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_fermion_out_list_in_SCxyzt: Any = None,
            local_gauge_in_CCDxyzt: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            mrhs_verbose: Any = False,
            *,
            local_fermion_in_list_in_SCxyzt: Any = None,
            mrhs_batch: int = 4,
            backend: str = "qsw",
            mass: float | None = 0.05,
            csw: float = 1.0,
            kappa: float | None = None,
            atol: float | None = 1.0e-6,
            acceptance_atol: float | None = None,
            max_iter: int = 1000,
            solver: str | None = None,
            levels: int | None = None,
            dof: Sequence[int] | int = (12, 4),
            mg_grid: Sequence[int] = (4, 4, 4, 4),
            nv_iters: int = 3,
            nv_tol: float = 1.0e-1,
            restart: int = 20,
            coarse_max_iter: int = 8,
            coarse_tol: float = 1.0e-16,
            coarse_tol_factor: float = 1.0e9,
            min_size: int = 4,
            outer: str = "fgmres",
            smoother: str = "mr",
            mu_pre: int | None = 1,
            mu_post: int | None = 28,
            ca_gcr_block_dim: int = 4,
            support_parity: bool = False,
            mixed_precision: bool = False,
            boundary_phase: Sequence[int] | None = None,
            t_boundary: int | None = None,
            seed: int = 42,
            u_0: Any = 1.0,
            coarse_assets: Any = None,
            coarse_cache: Any = None,
            dtype: Any = None,
            device: Any = None,
            **extra: Any) -> "mrhs":
        """Store production inputs and parameters (no tensor copies)."""
        if self._initialized:
            raise RuntimeError(
                "mrhs is already initialized; call end() before give()")
        if local_fermion_in_list_in_SCxyzt is None:
            raise ValueError(
                "give() requires local_fermion_in_list_in_SCxyzt (list of "
                "rank-local [S,C,x,y,z,t] source tensors)")
        if local_fermion_out_list_in_SCxyzt is None:
            raise ValueError(
                "give() requires local_fermion_out_list_in_SCxyzt (list of "
                "rank-local [S,C,x,y,z,t] output tensors)")
        if local_gauge_in_CCDxyzt is None:
            raise ValueError(
                "give() requires local_gauge_in_CCDxyzt "
                "([C,C,D,x,y,z,t] rank-local gauge tensor)")
        if whole_lat_size is None or grid_size is None:
            raise ValueError(
                "give() requires whole_lat_size and grid_size ([X,Y,Z,T] and "
                "[Gx,Gy,Gz,Gt])")
        if not isinstance(local_fermion_in_list_in_SCxyzt, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_SCxyzt must be a non-empty list of "
                "tensors")
        if not isinstance(local_fermion_out_list_in_SCxyzt, (list, tuple)):
            raise TypeError(
                "local_fermion_out_list_in_SCxyzt must be a non-empty list of "
                "tensors")
        inputs = local_fermion_in_list_in_SCxyzt
        outputs = local_fermion_out_list_in_SCxyzt
        if not inputs or not outputs:
            raise ValueError(
                "local_fermion_in_list_in_SCxyzt and "
                "local_fermion_out_list_in_SCxyzt must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"input and output source lists differ in length: "
                f"{len(inputs)} != {len(outputs)}")
        if isinstance(mrhs_batch, bool):
            raise TypeError("mrhs_batch must be a positive integer")
        try:
            batch = int(mrhs_batch)
        except (TypeError, ValueError) as exc:
            raise TypeError("mrhs_batch must be a positive integer") from exc
        if batch < 1:
            raise ValueError(f"mrhs_batch must be >= 1, got {mrhs_batch}")
        if batch > len(inputs):
            raise ValueError(
                f"mrhs_batch={batch} must be <= the number of input sources "
                f"({len(inputs)})")
        whole = _tuple4(whole_lat_size, "whole_lat_size")
        grid = _tuple4(grid_size, "grid_size")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the "
                f"MPI communicator has {size} ranks")
        for axis in range(4):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(4))
        gauge = _require_tensor(local_gauge_in_CCDxyzt,
                                "local_gauge_in_CCDxyzt")
        if tuple(int(v) for v in gauge.shape) != (3, 3, 4, *local_shape):
            raise ValueError(
                "local_gauge_in_CCDxyzt must have shape "
                f"[3,3,4,{local_shape[0]},{local_shape[1]},{local_shape[2]},"
                f"{local_shape[3]}], got {tuple(gauge.shape)}")
        expected_fermion = (4, 3, *local_shape)
        gauge_dtype = _dtype_key(gauge)
        gauge_device = (str(getattr(gauge, "device", "cpu"))
                        if _is_torch_tensor(gauge) else "cpu")
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor,
                            f"local_fermion_in_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_fermion:
                raise ValueError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must have "
                    f"shape {expected_fermion}, got {tuple(tensor.shape)}")
            tensor_device = (str(getattr(tensor, "device", "cpu"))
                             if _is_torch_tensor(tensor) else "cpu")
            if _dtype_key(tensor) != gauge_dtype or \
                    tensor_device != gauge_device:
                raise TypeError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor,
                            f"local_fermion_out_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_fermion:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must have "
                    f"shape {expected_fermion}, got {tuple(tensor.shape)}")
            tensor_device = (str(getattr(tensor, "device", "cpu"))
                             if _is_torch_tensor(tensor) else "cpu")
            if _dtype_key(tensor) != gauge_dtype or \
                    tensor_device != gauge_device:
                raise TypeError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        if dtype is not None:
            if isinstance(dtype, str):
                aliases = {"c64": "complex64", "c128": "complex128",
                           "complex64": "complex64",
                           "complex128": "complex128",
                           "torch.complex64": "complex64",
                           "torch.complex128": "complex128"}
                wanted = aliases.get(dtype.lower(), dtype)
            else:
                wanted = _dtype_key(type("_D", (), {"dtype": dtype})())
            if gauge_dtype != wanted:
                raise TypeError(
                    f"dtype {dtype!r} does not match gauge dtype {gauge.dtype}")
        if device is not None and str(device) != gauge_device:
            raise ValueError(
                f"device {device!r} does not match gauge device {gauge_device}")
        backend_name = str(backend).strip().lower()
        if backend_name in ("qsw", "sw", "native", "pyqsw"):
            backend_name = "qsw"
        elif backend_name in ("torch", "reference", "torch_backend", "cpu"):
            backend_name = "torch"
        elif backend_name in ("cuda", "dcu", "kupl"):
            raise ValueError(
                f"backend {backend!r} is not available in pyqsw; use 'qsw' "
                "(SW native) or 'torch' (reference)")
        else:
            raise ValueError(
                "backend must be 'qsw' (aliases sw/native), 'torch' "
                f"(aliases reference/cpu), got {backend!r}")
        if not math.isfinite(float(csw)):
            raise ValueError("csw must be finite")
        mass_value = 0.05 if mass is None else float(mass)
        if kappa is None:
            if not math.isfinite(mass_value) or 2.0 * mass_value + 8.0 == 0.0:
                raise ValueError("mass must be finite and kappa must be finite")
            kappa_value = 1.0 / (2.0 * mass_value + 8.0)
        else:
            kappa_value = float(kappa)
        if not math.isfinite(kappa_value) or kappa_value <= 0.0:
            raise ValueError("kappa must be finite and positive")
        if atol is None:
            atol = 1.0e-6
        if not math.isfinite(float(atol)) or float(atol) <= 0.0:
            raise ValueError("atol must be finite and positive")
        if acceptance_atol is None:
            acceptance_atol = float(atol)
        if not math.isfinite(float(acceptance_atol)) or \
                float(acceptance_atol) <= 0.0:
            raise ValueError("acceptance_atol must be finite and positive")
        if int(max_iter) <= 0:
            raise ValueError("max_iter must be positive")
        solver_raw = solver
        if solver_raw is None:
            levels_value = 2 if levels is None else int(levels)
            if levels_value <= 0:
                raise ValueError("levels must be positive")
            solver_name = "multigrid" if levels_value >= 2 else "bicgstab"
        else:
            solver_name = str(solver_raw).strip().lower().replace("_", "-")
            solver_aliases = {
                "bicgstab": "bicgstab", "bistabcg": "bicgstab",
                "clover-bicgstab": "bicgstab", "cg": "bicgstab",
                "multigrid": "multigrid", "mg": "multigrid",
                "legacy-mg": "multigrid", "legacy-multigrid": "multigrid",
            }
            if solver_name not in solver_aliases:
                raise ValueError(
                    "solver must be 'bicgstab' or 'multigrid' "
                    f"(aliases: bistabcg, mg, legacy-mg), got {solver_raw!r}")
            solver_name = solver_aliases[solver_name]
            if solver_name == "bicgstab":
                if levels is not None and int(levels) != 1:
                    raise ValueError(
                        "solver='bicgstab' requires levels=1 (or omit levels); "
                        f"got levels={levels}")
                levels_value = 1
            else:
                levels_value = 2 if levels is None else int(levels)
                if levels_value < 2:
                    raise ValueError(
                        "solver='multigrid' requires levels>=2; "
                        f"got levels={levels_value}")
        if isinstance(dof, (int, np.integer)):
            dof_values = (int(dof),)
        else:
            dof_values = tuple(int(v) for v in dof)
        if not dof_values or any(v <= 0 for v in dof_values):
            raise ValueError("dof must contain positive extents")
        if len(dof_values) < levels_value:
            dof_values = dof_values + (dof_values[-1],) * (
                levels_value - len(dof_values))
        else:
            dof_values = dof_values[:levels_value]
        mg_grid_values = _tuple4(mg_grid, "mg_grid")
        if int(min_size) <= 0:
            raise ValueError("min_size must be positive")
        if int(nv_iters) < 0:
            raise ValueError("nv_iters must be nonnegative")
        if float(nv_tol) <= 0.0 or not math.isfinite(float(nv_tol)):
            raise ValueError("nv_tol must be finite and positive")
        if int(restart) < 0:
            raise ValueError("restart must be nonnegative")
        if int(coarse_max_iter) <= 0:
            raise ValueError("coarse_max_iter must be positive")
        if not math.isfinite(float(coarse_tol)) or float(coarse_tol) <= 0.0:
            raise ValueError("coarse_tol must be finite and positive")
        if not math.isfinite(float(coarse_tol_factor)) or \
                float(coarse_tol_factor) <= 0.0:
            raise ValueError("coarse_tol_factor must be finite and positive")
        outer_name = str(outer).strip().lower().replace("_", "-")
        if outer_name in {"bistabcg", "bicgstab-default"}:
            outer_name = "bicgstab"
        elif outer_name in {"cagcr", "gcr"}:
            outer_name = "ca-gcr"
        elif outer_name in {"gmres"}:
            outer_name = "fgmres"
        if outer_name not in ("bicgstab", "ca-gcr", "fgmres"):
            raise ValueError(
                "Legacy-MG supports outer 'bicgstab', 'ca-gcr' or "
                f"'fgmres', got {outer!r}")
        if mu_pre is not None and int(mu_pre) < 0:
            raise ValueError("mu_pre must be nonnegative or None")
        if mu_post is not None and int(mu_post) < 0:
            raise ValueError("mu_post must be nonnegative or None")
        if isinstance(ca_gcr_block_dim, bool) or not isinstance(
                ca_gcr_block_dim, (int, np.integer)):
            raise TypeError("ca_gcr_block_dim must be an integer in [1, 16]")
        if int(ca_gcr_block_dim) < 1 or int(ca_gcr_block_dim) > 16:
            raise ValueError(
                f"ca_gcr_block_dim must be in [1, 16], got {ca_gcr_block_dim}")
        if boundary_phase is not None:
            phase = tuple(int(v) for v in boundary_phase)
            if len(phase) != 4 or any(v not in (-1, 1) for v in phase):
                raise ValueError(
                    "boundary_phase must contain four entries in {-1, +1}, "
                    f"got {boundary_phase}")
        else:
            phase = None
        if t_boundary is not None:
            if int(t_boundary) not in (-1, 1):
                raise ValueError("t_boundary must be +1 or -1")
            if phase is not None:
                raise ValueError("pass either boundary_phase or t_boundary, not both")
            phase = (1, 1, 1, int(t_boundary))
        if coarse_assets is None and coarse_cache is not None:
            coarse_assets = ([coarse_cache] if isinstance(
                coarse_cache, (str, os.PathLike)) else list(coarse_cache))
        self.local_fermion_in_list_in_SCxyzt = local_fermion_in_list_in_SCxyzt
        self.local_fermion_out_list_in_SCxyzt = local_fermion_out_list_in_SCxyzt
        self.local_gauge_in_CCDxyzt = local_gauge_in_CCDxyzt
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.mrhs_verbose = mrhs_verbose
        self.mrhs_batch = batch
        self.backend = backend_name
        self.mass = mass_value
        self.csw = float(csw)
        self.kappa = kappa_value
        self.atol = float(atol)
        self.acceptance_atol = float(acceptance_atol)
        self.max_iter = int(max_iter)
        self.solver = solver_name
        self.levels = levels_value
        self.dof = dof_values
        self.mg_grid = mg_grid_values
        self.nv_iters = int(nv_iters)
        self.nv_tol = float(nv_tol)
        self.restart = int(restart)
        self.coarse_max_iter = int(coarse_max_iter)
        self.coarse_tol = float(coarse_tol)
        self.coarse_tol_factor = float(coarse_tol_factor)
        self.min_size = int(min_size)
        self.outer = outer_name
        self.smoother = str(smoother)
        self.mu_pre = None if mu_pre is None else int(mu_pre)
        self.mu_post = None if mu_post is None else int(mu_post)
        self.ca_gcr_block_dim = int(ca_gcr_block_dim)
        self.support_parity = bool(support_parity)
        self.mixed_precision = bool(mixed_precision)
        self.boundary_phase = phase
        self.t_boundary = None if t_boundary is None else int(t_boundary)
        self.seed = int(seed)
        self.u_0 = u_0
        self.coarse_assets = coarse_assets
        self.dtype = gauge.dtype
        self.device = gauge_device
        self.extra_params = dict(extra)
        for name, value in extra.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        self._given = True
        self._initialized = False
        self._ended = False
        self._solver = None
        self._init_gauge_ref = None
        self._last_report = None
        self._last_run_seconds = None
        if bool(mrhs_verbose):
            print(
                "PYQSW::MRHS::GIVE:\n"
                f" solver={self.solver} backend={self.backend} "
                f"local_lattice={local_shape} grid={grid} "
                f"nsrc={len(inputs)} mrhs_batch={batch} "
                f"dtype={self.dtype} device={self.device}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Active-field validation
    # ------------------------------------------------------------------
    def _validate_current_fields(self, *, label: str) -> tuple[
            list[Any], list[Any], tuple[int, int, int, int],
            tuple[int, int, int, int]]:
        if not self._given:
            raise RuntimeError(f"{label}: give() must be called first")
        gauge = self.local_gauge_in_CCDxyzt
        _require_tensor(gauge, "local_gauge_in_CCDxyzt")
        whole = _tuple4(self.whole_lat_size, "whole_lat_size")
        grid = _tuple4(self.grid_size, "grid_size")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the "
                f"MPI communicator has {size} ranks")
        for axis in range(4):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(4))
        if tuple(int(v) for v in gauge.shape) != (3, 3, 4, *local_shape):
            raise ValueError(
                f"local_gauge_in_CCDxyzt shape {tuple(gauge.shape)} does not "
                f"match local lattice {local_shape}")
        inputs = self.local_fermion_in_list_in_SCxyzt
        outputs = self.local_fermion_out_list_in_SCxyzt
        if not isinstance(inputs, (list, tuple)) or \
                not isinstance(outputs, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_SCxyzt and "
                "local_fermion_out_list_in_SCxyzt must be lists of tensors")
        if not inputs or not outputs:
            raise ValueError("fermion input/output lists must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"input/output list length mismatch: {len(inputs)} != "
                f"{len(outputs)}")
        batch = self.mrhs_batch
        if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
            raise TypeError("mrhs_batch must be a positive integer")
        batch = int(batch)
        if batch < 1:
            raise ValueError(f"mrhs_batch must be >= 1, got {batch}")
        if batch > len(inputs):
            raise ValueError(
                f"mrhs_batch={batch} must be <= the number of input sources "
                f"({len(inputs)})")
        expected = (4, 3, *local_shape)
        gauge_dtype = _dtype_key(gauge)
        gauge_device = (str(getattr(gauge, "device", "cpu"))
                        if _is_torch_tensor(gauge) else "cpu")
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor,
                            f"local_fermion_in_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must have "
                    f"shape {expected}, got {tuple(tensor.shape)}")
            tensor_device = (str(getattr(tensor, "device", "cpu"))
                             if _is_torch_tensor(tensor) else "cpu")
            if _dtype_key(tensor) != gauge_dtype or \
                    tensor_device != gauge_device:
                raise TypeError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor,
                            f"local_fermion_out_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must have "
                    f"shape {expected}, got {tuple(tensor.shape)}")
            tensor_device = (str(getattr(tensor, "device", "cpu"))
                             if _is_torch_tensor(tensor) else "cpu")
            if _dtype_key(tensor) != gauge_dtype or \
                    tensor_device != gauge_device:
                raise TypeError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        return (list(inputs), list(outputs), local_shape, grid)

    def _pinned_phase(self) -> tuple[int, int, int, int]:
        if self.boundary_phase is not None:
            return tuple(int(v) for v in self.boundary_phase)  # type: ignore[return-value]
        if self.t_boundary is not None:
            return (1, 1, 1, int(self.t_boundary))
        return (1, 1, 1, 1)

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "mrhs":
        """Initialize the solver and optional Legacy-MG hierarchy."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError("this mrhs instance has ended; call give() again")
        if self._initialized:
            return self
        _inputs, _outputs, local_shape, grid = self._validate_current_fields(
            label="init")
        gauge = self.local_gauge_in_CCDxyzt
        gauge_np = _as_numpy(gauge)
        started = perf_counter()
        if not _is_torch_tensor(gauge) and gauge_np.dtype == np.complex64:
            gauge_np = np.ascontiguousarray(gauge_np)
        else:
            gauge_np = np.ascontiguousarray(gauge_np)
        if self.backend == "qsw":
            if not _qsw.available():
                raise _qsw.QswUnavailable(
                    f"qsw native library unavailable at {_qsw.library_path()}")
            rank, size = _mpi_state()
            if self.solver == "multigrid":
                solver = _QswLegacyMgAdapter(
                    self, gauge_np, local_shape, grid, rank, size,
                    self._pinned_phase())
            else:
                solver = _QswStandaloneAdapter(
                    self, gauge_np, local_shape, grid, rank, size,
                    self._pinned_phase(),
                    bool(self.mixed_precision
                         or _env_truthy("PYQSW_CLOVER_MIXED")
                         or _env_truthy("PYQCU_CLOVER_BISTABCG_MIXED")))
            mode = ("native_legacy_mg" if self.solver == "multigrid"
                    else "native_standalone")
        else:
            os.environ["PYQCU_PROCESS_GRID"] = ",".join(
                str(int(value)) for value in grid)
            solver = _TorchAdapter(self, gauge_np, local_shape, grid,
                                   self._pinned_phase())
            mode = ("torch_legacy_mg" if self.solver == "multigrid"
                    else "torch_standalone")
        self._solver = solver
        self._init_gauge_ref = gauge
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.mrhs_verbose):
            print(
                "PYQSW::MRHS::INIT:\n"
                f" backend={self.backend} mode={mode} levels={self.levels} "
                f"local_lattice={local_shape} grid={grid} "
                f"seconds={self._init_seconds:.3f}", flush=True)
        return self

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def run(self) -> Any:
        """Solve current inputs into the current output list in place."""
        if not self._initialized or self._solver is None:
            raise RuntimeError("init() must be called before run()")
        inputs, outputs, _local_shape, grid = self._validate_current_fields(
            label="run")
        if self.local_gauge_in_CCDxyzt is not self._init_gauge_ref:
            raise RuntimeError(
                "local_gauge_in_CCDxyzt changed after init(); call end() and "
                "give() again (the hierarchy is tied to the gauge identity)")
        if self.backend == "torch":
            expected_grid = ",".join(str(int(value)) for value in grid)
            if os.environ.get("PYQCU_PROCESS_GRID") != expected_grid:
                raise RuntimeError(
                    "PYQCU_PROCESS_GRID changed after init(); call end() and "
                    "give() again with the same grid_size")
        batch = int(self.mrhs_batch)
        count = len(inputs)
        batch_count = (count + batch - 1) // batch
        batch_sizes = [min(batch, count - index * batch)
                       for index in range(batch_count)]
        started = perf_counter()
        rows: list[dict[str, Any]] = []
        mode = "single_source_fallback" if batch == 1 else "mrhs_shared_setup"
        for batch_index in range(batch_count):
            begin = batch_index * batch
            end = min(begin + batch, count)
            if self.backend == "torch":
                # Keep the caller's torch tensors so the Torch adapter/fakes
                # see the original tensor identities (upstream contract).
                sources_batch = [
                    inputs[index]
                    if _is_torch_tensor(inputs[index])
                    else _as_numpy(inputs[index])
                    for index in range(begin, end)
                ]
            else:
                sources_batch = [_as_numpy(inputs[index])
                                 for index in range(begin, end)]
            batch_rows = self._solver.solve_batch(
                sources_batch, source_indices=list(range(begin, end)),
                batch_index=batch_index, tolerance=self.acceptance_atol)
            if len(batch_rows) != end - begin:
                raise RuntimeError("solver returned wrong number of source rows")
            for offset, row in enumerate(batch_rows):
                index = begin + offset
                out_np = row.pop("output")
                if tuple(out_np.shape) != tuple(
                        int(v) for v in outputs[index].shape):
                    raise RuntimeError(
                        f"mrhs solve returned shape {tuple(out_np.shape)}, "
                        f"expected {tuple(outputs[index].shape)}")
                _write_full(outputs[index], out_np)
                rows.append(row)
        elapsed = perf_counter() - started
        self._last_run_seconds = elapsed
        fused_used = any(bool(row.get("fused_multi_rhs_kernel"))
                         for row in rows)
        native_used = any(bool(row.get("native_multi_rhs_kernel"))
                          for row in rows)
        fused_widths = [int(row.get("fused_rhs_width") or 0)
                        for row in rows if row.get("fused_rhs_width")]
        row_granularities = [str(row.get("batch_kernel_granularity"))
                             for row in rows
                             if row.get("batch_kernel_granularity")]
        fused_scopes: list[str] = []
        for row in rows:
            scope = (row.get("fused_multi_rhs_scope")
                     or row.get("native_multi_rhs_scope"))
            if scope and scope not in fused_scopes:
                fused_scopes.append(scope)
        row_solvers = [row.get("native_group_solver") for row in rows
                       if row.get("native_group_solver")]
        if row_solvers:
            native_group_solver = row_solvers[-1]
        elif self.backend == "qsw" and self.solver == "bicgstab":
            native_group_solver = "applyCloverBistabCgMultiRhsQsw"
        elif self.backend == "qsw":
            native_group_solver = "persistent_CloverMg_qsw"
        else:
            native_group_solver = None
        self._last_report = {
            "backend": self.backend,
            "mode": mode,
            "mrhs_batch": batch,
            "batch_count": batch_count,
            "batch_sizes": batch_sizes,
            "source_count": count,
            "batch_grouping": (
                "shared_qcu_session_per_group" if batch > 1
                else "independent_single_source_transactions"),
            "fused_multi_rhs_kernel": bool(fused_used),
            "native_multi_rhs_kernel": bool(native_used),
            "batch_kernel_granularity": (
                row_granularities[-1] if row_granularities else
                ("fused_multi_rhs_kernel" if fused_used
                 else "per_source_single_rhs")),
            "fused_multi_rhs_scope": (
                ";".join(fused_scopes) if fused_used and fused_scopes
                else None),
            "native_multi_rhs_scope": (
                ";".join(fused_scopes) if native_used and fused_scopes
                else None),
            "native_rhs_tile": (max(fused_widths) if fused_widths else None),
            "native_group_solver": native_group_solver,
            "seconds": float(elapsed),
            "sources": [dict(row) for row in rows],
        }
        if bool(self.mrhs_verbose):
            print(
                "PYQSW::MRHS::RUN:\n"
                f" mode={mode} mrhs_batch={batch} batches={batch_count} "
                f"sources={count} seconds={elapsed:.3f}", flush=True)
        return self.local_fermion_out_list_in_SCxyzt

    # ------------------------------------------------------------------
    # Solver tuning (SW qsw native Legacy-MG; CUDA reference parity)
    # ------------------------------------------------------------------
    def tune_solver(self, source: Any, *, repeat: int = 1,
                    budget: float = 600.0, cache: Any = None,
                    use_cache: bool = True,
                    log: Any = None) -> dict[str, Any]:
        """Tune outer/mu_pre/mu_post on the active SW qsw Legacy-MG hierarchy.

        Sweeps 12 arms: the SW-tuned production ``best_mg`` arm
        ``fgmres-mu28-pre1`` followed by the 11 upstream arms.  Candidate
        configurations are encoded with the SW Legacy-MG outer-mode word.
        On multi-rank runs timing is consolidated with MPI-MAX, acceptance is
        fail-closed and collective, and only rank 0 writes the
        ``pyqsw.tools.tune`` cache and profile/record sidecars.  The winning
        configuration is applied to subsequent solves and returned in the
        payload (``best_label``, ``best_config``, ``best_seconds``,
        ``samples``, ``cache_path``).
        """
        if not self.initialized or self._solver is None:
            raise RuntimeError("init() must be called before tune_solver()")
        if (self.solver != "multigrid" or self.backend != "qsw"
                or not isinstance(self._solver, _QswLegacyMgAdapter)):
            raise NotImplementedError(
                "tune_solver requires the native qsw Legacy-MG adapter")
        from . import define as _define
        from .. import _mpi_compat
        import pyqsw.tools.tune as _tune
        adapter = self._solver
        src_np = _as_numpy(source)
        if src_np.ndim != 6 or src_np.shape[:2] != (4, 3):
            raise ValueError(
                "tune_solver source must be [4,3,x,y,z,t], got "
                f"{src_np.shape}")
        # Keep the upstream 11-arm contract and prepend the SW-tuned qsw-mg
        # production best_mg candidate (fgmres+MR, mu_pre=1, mu_post=28).
        candidates = [
            ("fgmres-mu28-pre1",
             {"outer": "fgmres", "mu_post": 28, "mu_pre": 1}),
            ("fgmres-mu20", {"outer": "fgmres", "mu_post": 20, "mu_pre": 0}),
            ("fgmres-mu35", {"outer": "fgmres", "mu_post": 35, "mu_pre": 0}),
            ("fgmres-mu24", {"outer": "fgmres", "mu_post": 24, "mu_pre": 0}),
            ("fgmres-mu16", {"outer": "fgmres", "mu_post": 16, "mu_pre": 0}),
            ("fgmres-mu10", {"outer": "fgmres", "mu_post": 10, "mu_pre": 0}),
            ("fgmres-mu8", {"outer": "fgmres", "mu_post": 8, "mu_pre": 0}),
            ("fgmres-mu6", {"outer": "fgmres", "mu_post": 6, "mu_pre": 0}),
            ("fgmres-mu6-pre4",
             {"outer": "fgmres", "mu_post": 6, "mu_pre": 4}),
            ("fgmres-mu8-pre4",
             {"outer": "fgmres", "mu_post": 8, "mu_pre": 4}),
            ("fgmres-mu0", {"outer": "fgmres", "mu_post": 0, "mu_pre": 0}),
            ("bicgstab", {"outer": "bicgstab", "mu_post": 0, "mu_pre": 0}),
        ]

        def _apply(config: dict[str, Any]) -> None:
            outer = str(config["outer"])
            mu_post = int(config.get("mu_post", 0))
            mu_pre = int(config.get("mu_pre", 0))
            raw, pre_word = _qsw_legacy_mg_outer_words(
                outer, self.smoother, mu_pre, mu_post,
                ca_gcr_block_dim=int(getattr(self, "ca_gcr_block_dim", 4)))
            adapter.p_solver[_define._MG_USE_OUTER_MODE_] = int(raw)
            adapter.p_solver[_define._MG_MU_PRE_] = int(pre_word)

        rank = int(getattr(adapter, "rank", 0))
        size = int(getattr(adapter, "size", 1))
        comm = (_mpi_compat.MPI.COMM_WORLD
                if (size > 1 and _mpi_compat.MPI is not None) else None)
        if comm is not None and int(comm.Get_size()) != size:
            raise RuntimeError(
                "tune_solver MPI communicator size mismatch: "
                f"comm={comm.Get_size()} adapter={size}")

        def _measure(config: dict[str, Any]) -> dict[str, Any]:
            _apply(config)
            if comm is not None:
                comm.Barrier()
            started = perf_counter()
            rows = adapter.solve_batch(
                [src_np], source_indices=[0], batch_index=0,
                tolerance=max(float(self.atol), float(self.acceptance_atol)))
            local_seconds = perf_counter() - started
            seconds = (float(comm.allreduce(
                local_seconds, op=_mpi_compat.MPI.MAX))
                if comm is not None else float(local_seconds))
            row = rows[0]
            rel = row.get("relative_residual")
            tolerance = max(float(self.atol), float(self.acceptance_atol))
            ok = row.get("iterations") is not None and rel is not None
            if ok:
                try:
                    value = float(rel)
                    ok = math.isfinite(value) and value <= tolerance
                except (TypeError, ValueError):
                    ok = False
            if comm is not None:
                ok = bool(comm.allreduce(
                    1 if ok else 0, op=_mpi_compat.MPI.MIN))
            if not ok:
                if row.get("iterations") is None or rel is None:
                    raise RuntimeError(
                        "tuning candidate produced no native evidence on "
                        f"one or more ranks: {row}")
                raise RuntimeError(
                    "tuning candidate exceeded acceptance tolerance or was "
                    f"non-finite on one or more ranks: {row}")
            return {
                "solve_seconds": float(seconds),
                "iterations": row.get("iterations"),
                "relative_residual": rel,
                "preconditioner_gate_events": row.get(
                    "preconditioner_gate_events", 0),
            }

        key = _tune.TuneKey(
            backend=self.backend,
            operation="clover-solve",
            geometry=("lat" + "x".join(str(int(v)) for v in self.whole_lat_size)
                      + "_grid" + "x".join(str(int(v)) for v in self.grid_size)),
            dtype=str(self.dtype),
            device="cpu",
            aux=("mass=%.10g;csw=%.10g;levels=%d;dof=%s;mg_grid=%s;"
                 "nv_iters=%d;smoother=%s") % (
                float(self.mass), float(self.csw), int(self.levels),
                ",".join(str(int(v)) for v in self.dof),
                "x".join(str(int(v)) for v in self.mg_grid),
                int(self.nv_iters), str(self.smoother)),
        )
        cache_path = (Path(cache).expanduser() if cache is not None
                      else _tune.default_cache_path())
        is_rank0 = (rank == 0)
        tune_cache = _tune.TuneCache(cache_path, save_enabled=is_rank0)
        if not use_cache:
            tune_cache.rows.pop(key.row_id(), None)
        result = _tune.search(
            key, candidates, _measure, repeat=int(repeat),
            budget=float(budget), cache=tune_cache, use_cache=True, log=log)
        best = dict(result.best_config)
        _apply(best)
        self.outer = str(best.get("outer", self.outer))
        self.mu_pre = int(best.get("mu_pre", 0))
        self.mu_post = int(best.get("mu_post", 0))
        payload = result.as_dict()
        payload["cache_path"] = str(cache_path)
        self._last_tune_result = payload
        return payload

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release solver/intermediate resources; never free given inputs."""
        if self._solver is not None:
            try:
                self._solver.close()
            finally:
                self._solver = None
                self._init_gauge_ref = None
                self._initialized = False
                self._ended = True
        elif self._given:
            self._initialized = False
            self._ended = True
        if bool(getattr(self, "mrhs_verbose", False)):
            print("PYQSW::MRHS::END:\n intermediate solver resources released",
                  flush=True)

    @property
    def initialized(self) -> bool:
        return bool(self._initialized)

    @property
    def last_report(self) -> dict[str, Any] | None:
        return self._last_report

    @property
    def last_run_seconds(self) -> float | None:
        return self._last_run_seconds

    def __enter__(self) -> "mrhs":
        return self.init()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.end()


MRHS = mrhs
dirac_mrhs = mrhs
