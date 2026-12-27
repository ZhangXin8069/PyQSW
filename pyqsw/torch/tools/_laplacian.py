"""Native Laplacian matvec session for the SW qsw backend + reference helpers."""
from __future__ import annotations
import numpy as np
import torch

from ...qsw import qsw as _qsw
from ...qsw import define as _define


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _to_torch(arr, like):
    t = torch.as_tensor(np.ascontiguousarray(arr))
    if isinstance(like, torch.Tensor):
        return t.to(device=like.device, dtype=like.dtype)
    return t


def laplacian_reference_matvec(x, *, boundary_phase=None, dtype=None):
    """Reference 3D colour Laplacian matvec using torch ops."""
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    phase = (1, 1, 1, 1) if boundary_phase is None else tuple(int(p) for p in boundary_phase)
    out = 6.0 * x
    for axis in range(3):
        dim = x.ndim - 3 + axis
        fwd = torch.roll(x, -1, dim)
        bwd = torch.roll(x, 1, dim)
        if phase[axis] < 0:
            sel = [slice(None)] * x.ndim
            sel[dim] = -1
            fwd = fwd.clone(); fwd[tuple(sel)] = -fwd[tuple(sel)]
            sel = [slice(None)] * x.ndim
            sel[dim] = 0
            bwd = bwd.clone(); bwd[tuple(sel)] = -bwd[tuple(sel)]
        out = out - fwd - bwd
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype=dtype)
    return out


class NativeLaplacianSession:
    """Persistent native 3D Laplacian session for backend ``qsw``/``sw``.

    Accepts canonical full gauge ``[3,3,3,lx,ly,lz]`` and fields
    ``[3,lx,ly,lz]`` (torch tensors or NumPy arrays).  Uses the SW native
    ``applyLaplacianQsw`` kernel (plan -2, T=1), including multi-rank grids.
    """
    def __init__(self, scratch, *, backend="qsw", gauge=None, grid=(1,1,1,1),
                 device=None, dtype=None):
        b = str(backend).strip().lower()
        if b not in ("qsw", "sw", "qcu", "auto"):
            raise NotImplementedError(
                f"NativeLaplacianSession qsw backend does not support backend={backend!r}")
        self.backend = "qsw"
        g = _to_np(gauge)
        self.gauge = np.ascontiguousarray(g)
        if self.gauge.ndim != 6 or self.gauge.shape[:3] != (3, 3, 3):
            raise ValueError(f"expected gauge [3,3,3,x,y,z], got {self.gauge.shape}")
        _, _, _, lx, ly, lz = self.gauge.shape
        self.local_shape = (int(lx), int(ly), int(lz))
        gtuple = tuple(int(v) for v in grid)
        if len(gtuple) == 4 and gtuple[3] == 1:
            gtuple = gtuple[:3]
        self.grid = gtuple
        if len(self.grid) != 3:
            raise ValueError(f"grid must have three entries, got {grid}")
        self.dtype = self.gauge.dtype
        if self.dtype not in (np.complex64, np.complex128):
            raise TypeError(f"unsupported dtype {self.dtype}")
        if not _qsw.available():
            raise RuntimeError("pyqsw native qsw library unavailable")
        lat_dt = _define._LAT_C64_ if self.dtype == np.complex64 else _define._LAT_C128_
        self.params = _define.make_params(
            (lx, ly, lz, 1), parity=0, data_type=lat_dt, plan=-2,
            grid=(self.grid[0], self.grid[1], self.grid[2], 1),
            node_rank=int(_qsw.mpi_rank()), node_size=int(_qsw.mpi_size()))
        self.set_ptrs = np.zeros(101, dtype=np.int64)
        self.set_ptrs[_define._SET_PTRS_BOUNDARY_PHASE_] = \
            _define.encode_boundary_phase((1, 1, 1, 1))
        argv = _define.make_argv(0.05, data_type=lat_dt)
        _qsw.applyInitQsw(self.set_ptrs, self.params, argv)
        self._closed = False

    def _apply_np(self, src_np):
        src_c = np.ascontiguousarray(src_np, dtype=self.dtype)
        out = np.empty_like(src_c)
        _qsw.applyLaplacianQsw(out, src_c, self.gauge,
                               self.set_ptrs, self.params)
        return out

    def matvec(self, src):
        src_np = _to_np(src)
        out_np = self._apply_np(src_np)
        return _to_torch(out_np, src)

    def matvec_into(self, src, out):
        out_np = self._apply_np(_to_np(src))
        if isinstance(out, torch.Tensor):
            out.copy_(torch.as_tensor(out_np).to(device=out.device, dtype=out.dtype))
        else:
            np.asarray(out)[...] = out_np

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                _qsw.applyEndQsw(self.set_ptrs, self.params)
            except Exception:
                pass


def laplacian_matvec(x, gauge_axes=None, **kwargs):
    return laplacian_reference_matvec(x)
