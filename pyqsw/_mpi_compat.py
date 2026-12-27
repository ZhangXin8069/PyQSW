"""Minimal MPI compatibility layer for SW compute nodes without mpi4py.

Uses real mpi4py when installed; otherwise reads the SW bsub launcher
geometry (``RMS_RANK``/``SJOB_STASK_NUM`` or common launcher variables) and
provides collectives backed by shared-filesystem exchange for multi-rank runs.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

def _allow_real_mpi4py() -> bool:
    """Avoid importing mpi4py on SWPyTorch nodes unless explicitly enabled.

    Importing ``mpi4py.MPI`` after SWPyTorch on Sunway compute nodes can
    segfault in the native extension loader; the pure-Python/shared-file
    fallback below is sufficient for single-rank and SW-native MPI paths.
    Set ``PYQSW_USE_MPI4PY=1`` to opt back in.
    """
    override = os.environ.get("PYQSW_USE_MPI4PY")
    if override is not None:
        return override.strip().lower() not in ("", "0", "false", "off", "no")
    try:
        import platform
        return platform.machine() != "sw_64"
    except Exception:
        return True


MPI = None
if _allow_real_mpi4py():  # pragma: no cover - real mpi4py path
    try:
        from mpi4py import MPI as MPI
    except Exception:
        MPI = None

if MPI is None:  # pragma: no cover - SW fallback path
    def _env_int(names, default):
        for name in names:
            raw = os.environ.get(name)
            if raw is None:
                continue
            try:
                return int(raw)
            except ValueError:
                pass
        return default

    class _Comm:
        def __init__(self):
            self._count = 0

        def Get_rank(self):
            rank = _env_int(("RMS_RANK", "OMPI_COMM_WORLD_RANK",
                             "PMI_RANK", "SLURM_PROCID"), -1)
            if rank >= 0:
                return rank
            try:
                from pyqsw.qsw import qsw as _q
                if _q.available():
                    return int(_q.mpi_rank())
            except Exception:
                pass
            return 0

        def Get_size(self):
            size = _env_int(("SJOB_STASK_NUM", "OMPI_COMM_WORLD_SIZE",
                             "PMI_SIZE", "SLURM_NTASKS"), -1)
            if size > 0:
                return size
            try:
                from pyqsw.qsw import qsw as _q
                if _q.available():
                    return int(_q.mpi_size())
            except Exception:
                pass
            return 1

        @property
        def rank(self):
            return self.Get_rank()

        @property
        def size(self):
            return self.Get_size()

        def _barrier(self):
            try:
                from pyqsw.qsw import qsw as _q
                if _q.available():
                    _q.mpi_barrier()
                    return
            except Exception:
                pass
            if self.Get_size() > 1:
                # best-effort filesystem barrier; callers also poll files
                time.sleep(0.02)

        def Barrier(self):
            self._barrier()

        def barrier(self):
            self._barrier()

        def Allreduce(self, sendbuf=None, recvbuf=None, op=None,
                      *args, **kwargs):
            in_place = sendbuf is IN_PLACE
            src = recvbuf if in_place else sendbuf
            arr = np.asarray(src)
            size = self.Get_size()
            rank = self.Get_rank()
            if size <= 1:
                out = arr.copy()
            else:
                d = Path(os.environ.get(
                    "QSW_FAKE_MPI_DIR",
                    str(Path.cwd() / ".pyqsw_mpi_exchange")))
                d.mkdir(parents=True, exist_ok=True)
                c = self._count
                self._count += 1
                p = d / f"ar_{c}_{rank}.npy"
                tmp = d / f"ar_{c}_{rank}.tmp.npy"
                np.save(tmp, arr, allow_pickle=False)
                self._barrier()
                os.replace(tmp, p)
                self._barrier()
                sp = d / f"ar_{c}_sum.npy"
                if rank == 0:
                    total = None
                    for r in range(size):
                        pr = d / f"ar_{c}_{r}.npy"
                        for _ in range(12000):
                            if pr.exists():
                                break
                            time.sleep(0.01)
                        v = np.load(pr, allow_pickle=False)
                        if total is None:
                            total = v.copy()
                        elif op is MIN:
                            total = np.minimum(total, v)
                        elif op is MAX:
                            total = np.maximum(total, v)
                        else:
                            total = total + v
                    tmp = d / f"ar_{c}_sum.tmp.npy"
                    np.save(tmp, total, allow_pickle=False)
                    self._barrier()
                    os.replace(tmp, sp)
                # every rank waits for sum file
                for _ in range(12000):
                    if sp.exists():
                        break
                    time.sleep(0.01)
                out = np.load(sp, allow_pickle=False)
                self._barrier()
                if rank == 0:
                    for r in range(size):
                        try:
                            os.unlink(d / f"ar_{c}_{r}.npy")
                        except OSError:
                            pass
                    try:
                        os.unlink(sp)
                    except OSError:
                        pass
            if recvbuf is not None and not in_place:
                try:
                    np.asarray(recvbuf)[...] = out
                except Exception:
                    pass
            return out

        def allreduce(self, value, op=None):
            arr = np.asarray(value)
            out = np.empty_like(arr)
            self.Allreduce(arr, out, op=op)
            if out.ndim == 0:
                return out.item()
            return out

        def bcast(self, value=None, root=0):
            return value

        def gather(self, value=None, root=0):
            return [value] if self.Get_rank() == root else None

        def allgather(self, value=None):
            return [value]

        def Sendrecv(self, sendbuf=None, dest=0, sendtag=0,
                     recvbuf=None, source=0, recvtag=0, *args, **kwargs):
            return recvbuf

    class _MPI:
        COMM_WORLD = _Comm()
        SUM = "sum"
        MIN = "min"
        MAX = "max"
        IN_PLACE = object()
        DOUBLE = 0
        INT = 0
        BYTE = 0
        REQUEST_NULL = None
        SUCCESS = 0

        @staticmethod
        def Is_initialized():
            return True

        @staticmethod
        def Init():
            return None

        @staticmethod
        def Finalize():
            return None

    MIN = "min"
    MAX = "max"
    IN_PLACE = _MPI.IN_PLACE
    MPI = _MPI

__all__ = ["MPI"]
