"""SW native backend helpers for the PyQCU-compatible top-level facades."""
from __future__ import annotations

import numpy as np
import torch

from . import define as _define
from . import qsw as _qsw
from . import reference as _reference
from .mrhs import (
    _full_gauge_to_compact, _full_fermion_to_planar, _planar_to_full,
)


def _to_np(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _to_torch(array, like):
    arr = np.ascontiguousarray(array)
    if isinstance(like, torch.Tensor):
        return torch.as_tensor(arr).to(device=like.device, dtype=like.dtype)
    return arr


def compact_gauge_to_full(compact):
    return np.ascontiguousarray(_reference.compact_gauge_to_full(
        np.ascontiguousarray(compact)))


def _require_native():
    if not _qsw.available():
        raise RuntimeError(
            "pyqsw native qsw backend unavailable; build cpp/qsw/libpyqsw_qsw.so "
            "or use backend='torch'")


def _native_rank_size():
    _require_native()
    try:
        return int(_qsw.mpi_rank()), int(_qsw.mpi_size())
    except Exception:
        return 0, 1


def _dtype_info(np_dtype):
    if np_dtype == np.complex64:
        return np.complex64, _define._LAT_C64_
    if np_dtype == np.complex128:
        return np.complex128, _define._LAT_C128_
    raise TypeError(f"unsupported complex dtype {np_dtype}")


def qsw_generate_gauge_full(output, local_shape, grid, seed, sigma):
    """Fill full ``[3,3,4,x,y,z,t]`` output tensor via native Gauss gauge."""
    npdt = np.dtype(_to_np(output).dtype)
    Lx, Ly, Lz, T = (int(v) for v in local_shape)
    Ht = T // 2
    rank, size = _native_rank_size()
    dt, dtid = _dtype_info(np.dtype(npdt))
    sp = np.zeros(101, dtype=np.int64)
    params = _define.make_params(
        (Lx, Ly, Lz, T), parity=0, data_type=dtid, plan=-1, seed=int(seed),
        grid=tuple(int(v) for v in grid), node_rank=rank, node_size=size)
    argv = _define.make_argv(0.05, atol=1e-6, sigma=float(sigma),
                             data_type=dtid)
    _qsw.applyInitQsw(sp, params, argv)
    compact = np.zeros((2, 3, 3, 4, Lx, Ly, Lz, Ht), dtype=dt)
    _qsw.applyGaussGaugeQsw(compact, sp, params)
    _qsw.applyEndQsw(sp, params)
    full = compact_gauge_to_full(compact)
    if isinstance(output, torch.Tensor):
        output.copy_(_to_torch(full, output))
    else:
        np.asarray(output)[...] = full
    return output


def qsw_stout_full(source, grid, nstep, rho, dir_ignore, staple_convention):
    """Return full-gauge stout-smear result via native Stout kernel."""
    src_np = _to_np(source)
    npdt = np.dtype(src_np.dtype)
    dt, dtid = _dtype_info(npdt)
    g = np.ascontiguousarray(src_np, dtype=dt)
    compact = _full_gauge_to_compact(g)
    Lx, Ly, Lz = int(compact.shape[4]), int(compact.shape[5]), int(compact.shape[6])
    T = int(compact.shape[7]) * 2
    rank, size = _native_rank_size()
    sp = np.zeros(101, dtype=np.int64)
    params = _define.make_params(
        (Lx, Ly, Lz, T), parity=0, data_type=dtid, plan=-1,
        grid=tuple(int(v) for v in grid), node_rank=rank, node_size=size)
    argv = _define.make_argv(0.05, atol=1e-6, data_type=dtid)
    _qsw.applyInitQsw(sp, params, argv)
    out_compact = np.zeros_like(compact)
    _qsw.applyStoutSmearQsw(
        out_compact, compact, sp, params, nstep=int(nstep), rho=float(rho),
        dir_ignore=int(dir_ignore), staple_convention=str(staple_convention))
    _qsw.applyEndQsw(sp, params)
    out_full = compact_gauge_to_full(out_compact)
    return _to_torch(out_full, source) if isinstance(source, torch.Tensor) else out_full


class QswCloverMatvecSession:
    """Native SW Clover Dirac matvec session for the ``matvec`` facade."""
    def __init__(self, gauge, local_shape, grid, mass, csw, boundary_phase,
                 dtype):
        _require_native()
        g_np = _to_np(gauge)
        npdt = np.dtype(g_np.dtype)
        self.dtype, dtid = _dtype_info(npdt)
        self.local_shape = tuple(int(v) for v in local_shape)
        self.grid = tuple(int(v) for v in grid)
        self.rank, self.size = _native_rank_size()
        self.g_compact = _full_gauge_to_compact(np.ascontiguousarray(g_np, dtype=self.dtype))
        self.sp = np.zeros(101, dtype=np.int64)
        self.sp[_define._SET_PTRS_BOUNDARY_PHASE_] = \
            _define.encode_boundary_phase(tuple(boundary_phase))
        argv = _define.make_argv(float(mass), atol=1e-6, csw=float(csw),
                                 data_type=dtid)
        self.clover = [None, None]
        self.clover_inv = [None, None]
        Lx, Ly, Lz, T = self.local_shape
        Ht = T // 2
        sp0 = np.zeros(101, dtype=np.int64)
        for parity in (0, 1):
            params = _define.make_params(
                self.local_shape, parity=parity, data_type=dtid, plan=2,
                max_iter=1000, grid=self.grid, node_rank=self.rank,
                node_size=self.size, set_index=parity)
            sp0[_define._SET_PTRS_BOUNDARY_PHASE_] = \
                _define.encode_boundary_phase(tuple(boundary_phase))
            _qsw.applyInitQsw(sp0, params, argv)
            cl = np.zeros((4, 3, 4, 3, Lx, Ly, Lz, Ht), dtype=self.dtype)
            ci = np.zeros_like(cl)
            _qsw.applyCloversQsw(cl, ci, self.g_compact, sp0, params)
            _qsw.applyEndQsw(sp0, params)
            self.clover[parity] = cl
            self.clover_inv[parity] = ci
        self.params = _define.make_params(
            self.local_shape, parity=1, data_type=dtid, plan=1,
            max_iter=1000, grid=self.grid, node_rank=self.rank,
            node_size=self.size, set_index=3)
        _qsw.applyInitQsw(self.sp, self.params, argv)
        self._closed = False

    def apply_full(self, source):
        src_np = _to_np(source)
        planar = _full_fermion_to_planar(
            np.ascontiguousarray(src_np, dtype=self.dtype))
        out = np.zeros_like(planar)
        _qsw.applyCloverDiracQsw(
            out, planar, self.g_compact,
            self.clover[0], self.clover[1],
            self.clover_inv[0], self.clover_inv[1], self.sp, self.params)
        full = _planar_to_full(out)
        if isinstance(source, torch.Tensor):
            return _to_torch(full, source)
        return full

    def apply_full_into(self, source, output):
        result = self.apply_full(source)
        if isinstance(output, torch.Tensor):
            output.copy_(result.to(device=output.device, dtype=output.dtype))
        else:
            np.asarray(output)[...] = result
        return output

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                _qsw.applyEndQsw(self.sp, self.params)
            except Exception:
                pass
