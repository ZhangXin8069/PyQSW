# Installation & Troubleshooting

## Requirements

- Python 3.9 or newer.
- Linux for the SW native backends (`sw64` compute nodes); the Torch/NumPy
  reference path also runs on x86_64/aarch64 (including local development
  hosts).
- `numpy>=1.20` (runtime dependency); `torch`, `h5py` and `mpi4py` are needed
  by the Torch reference, LIME/HDF5 I/O and MPI paths.
- Native SW build toolchain: `swgcc`/`swg++` (SWCC/SWCXX, 7.1) and SW-MPI
  headers under `QSW_MPI_ROOT` (default `/usr/sw/mpi/mpi_current`) for
  `cpp/qsw`; `cpp/einsum` needs `swgcc`/`swg++` only. The sdist ships the C
  sources and `make.sh` scripts; native `.so` files are built on the target
  environment.

```bash
pip install pyqsw
```

PyQSW is published as a source archive. `pip install` installs the Python
package and does not build the SW64 `.so` archives; the pure-Python/NumPy
paths and the Torch reference remain usable without native libraries.
macOS is supported for the Torch/NumPy reference path only.

## Build the SW native libraries

On a Sunway SW64 login/compute node (from a source checkout or unpacked
sdist):

```bash
git clone https://github.com/ZhangXin8069/PyQSW.git
cd PyQSW

bash cpp/qsw/make.sh       # -> cpp/qsw/libpyqsw_qsw.so
bash cpp/einsum/make.sh    # -> cpp/einsum/libpyqswdeinsum_sw.so

export PYQSW_QSW_LIB="$PWD/cpp/qsw/libpyqsw_qsw.so"
export PYQSW_EINSUM_SW_LIB="$PWD/cpp/einsum/libpyqswdeinsum_sw.so"
```

The `qsw` bridge also searches ``<package>/qsw/libpyqsw_qsw.so`` and the
source-tree path `cpp/qsw/libpyqsw_qsw.so`; the `einsum` bridge searches
`cpp/einsum/libpyqswdeinsum_sw.so`. `make.sh` compiles host and SW64 slave
translation units separately and links with `swgcc -mdynamic -shared`. The
slave LDM pool is compiled at the maximum runtime-safe capacity
`QSW_LDM_POOL_BYTES=225024 B` (256 KiB hardware LDM minus toolchain/static
headroom; static LDM `251656 B`); do not reduce the default to the legacy
96 KiB subset. Check the object with `ldmreport` after any LDM change.

## SWPyTorch runtime environment and multi-rank jobs

Within a compute-node job, source the SWPython/SWPyTorch environment and export
the package path (do not rely on an interactive login shell environment
inherited across job boundaries):

```bash
source /home/export/online1/share/swpytorch1.13/setenv-swpython
source /home/export/online1/share/swpytorch1.13/setenv-swpytorch
export PYTHONPATH=/path/to/pyqsw_sw:$PYTHONPATH
export SWDNN=OFF
export SWT_BLACKLIST=<swt-blacklist-path>
```

Launch native multi-rank jobs as `bsub` MPE tasks with one process per rank
(for example `-N 4 -np 6` for four 6CG nodes, giving 24 ranks):

```bash
bsub -q q_sw_expr -shared -akernel -N 4 -np 6 -cgsp 64 -share_size 8192 \
  -o run.log python3 my_production_script.py
```

Set `grid_size` so `prod(grid_size) == MPI size`, with local extents equal to
`whole_lat_size // grid_size`. On `sw_64`, `pyqsw._mpi_compat` defaults to its
pure-Python/shared-file MPI fallback to avoid a SWPyTorch import crash after
`torch`; set `PYQSW_USE_MPI4PY=1` to force the real `mpi4py` binding. Record
the job ID, node/core-group allocation, wall time and any scheduler quota
rejection before comparing measurements.

## Verify

```bash
pyqsw                          # console script: version and backend summary
python -m pyqsw --json         # machine-readable backend report
python -m pyqsw --selftest     # small Torch/QSW solves with true residual
python -m pyqsw --selftest --lattice 4 4 4 8
pyqsw --version
python -m pyqsw.test --list --json
python -m pyqsw.test --quick --json
```

`--selftest` reports a missing native library as `SKIP`, not as a failed
installation; the Torch reference layer still runs and prints `PASS`. The
self-test recomputes independent residuals and makes no performance claim.
`--lattice` takes four even integers (>= 4); a bare `--lattice` without
values is rejected. The shipped formal test port `python -m pyqsw.test`
(`pyqsw/test/`) runs stdlib-runner quick checks after installation; it is
separate from the checkout-only `pyqsw/testing/` suite.

```python
import json
import subprocess
import sys

report = json.loads(subprocess.run(
    [sys.executable, "-m", "pyqsw", "--json"],
    check=True, capture_output=True, text=True).stdout)
assert report["package"] == "pyqsw"
assert report["version"] == "0.4.1"
print("diagnostics OK", report["version"],
      {k: v.get("available") for k, v in report["backends"].items()})
```

## Runtime variables

- `PYQSW_QSW_LIB`: path to the SW native `libpyqsw_qsw.so` (overrides the
  default package/source-tree lookup).
- `PYQSW_EINSUM_SW_LIB`: path to the SW native `libpyqswdeinsum_sw.so`.
- `QSW_LDM_POOL_BYTES`: compiled slave LDM pool default `225024 B`; hardware
  LDM is 256 KiB, and this is the maximum runtime-safe pool. Do not shrink the
  default to 96 KiB.
- `PYQSW_MG_FINE64=1`: mixed c128-fine/c64-coarse Legacy-MG hierarchy
  (`levels=2`) with the c64 fine smoother mirror; `mixed_precision=True`
  selects c128/c64 mixed standalone Clover BiCGStab (`solver="bicgstab"`,
  `levels=1`) and also enables the mixed Legacy-MG path for `levels=2`.
- `PYQSW_MRHS_TILE` / `PYQSW_MG_MRHS_TILE`: override the multi-RHS batch tile
  (defaults follow the kernel: `mrhs` standalone 8, Legacy-MG 4/8 chunking;
  G3.2 tiles `n_rhs <= 16` with `tile=8` and larger batches with `tile=4`).
- `PYQSW_MG_CACHE_VERIFY_FILE_SHA=1`: verify HDF5 coarse-asset file SHA-256
  identity when loading caches.
- `PYQSW_USE_MPI4PY=1`: on `sw_64`, opt into real `mpi4py` instead of the
  pure-Python/shared-file fallback.
- `OMP_NUM_THREADS`: control host OpenMP threads when using the Torch
  reference on CPU; avoid oversubscribing core groups on SW nodes.
- Never disable the MG preconditioner gate in production; a valid MG run has
  `preconditioner_gate_events == 0` and `preconditioner_gate_disabled == False`
  in `last_report`.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `python -m pyqsw --json` shows `qsw.available=false` | `libpyqsw_qsw.so` not built or not on lookup path | Build with `bash cpp/qsw/make.sh` on SW64 or set `PYQSW_QSW_LIB` |
| `einsum.available=false` | `libpyqswdeinsum_sw.so` missing | Build with `bash cpp/einsum/make.sh` or set `PYQSW_EINSUM_SW_LIB`; NumPy fallback still works |
| `pyqsw --selftest` shows `qsw: SKIP`, `torch: PASS` | Native SW library absent on this host | Expected on non-SW hosts; run on SW compute nodes with the library present |
| `qsw native library unavailable ...` | Selected `backend="qsw"` without a loadable native library | Build the library, set `PYQSW_QSW_LIB`, or use `backend="torch"` for reference |
| `... requires complex128 gauge/fermion inputs` | Native qsw Legacy-MG input dtype is complex64 | Convert gauge/sources/outputs to `complex128` (mixed mode derives c64 internally) |
| `... requires CPU tensors` | Native qsw backend given a non-CPU tensor | Use CPU tensors; SW native does not accept CUDA/DCU/NPU devices |
| `... requires even local lattice extents` | Parity-compact layout given an odd local extent | Use even local extents for `gauss_gauge`, `stout_smear`, `matvec`, `laplace_*` and `mrhs` |
| `grid_size ... contains N ranks but MPI communicator has M ranks` | `prod(grid_size) != MPI size` | Fix `grid_size` or the number of MPE ranks |
| `whole_lat_size ... is not divisible by grid_size` | Grid does not divide lattice | Choose a grid dividing `[X,Y,Z,T]`; L48 production grids are e.g. `(6,1,1,8)`/`(4,2,1,12)` |
| `job submit failed ... Exceed user avail resource quota` (bsub) | Requested nodes exceed the per-user allocation (e.g. 192CG/32 nodes) | Keep within the quota (e.g. 48CG/96CG); record the rejection and do not retry in a loop |
| `ImportError`/SIGSEGV importing `mpi4py` after `torch` on `sw_64` | SWPyTorch native extension conflict | Use the default `_mpi_compat` fallback; set `PYQSW_USE_MPI4PY=1` only when real mpi4py is needed and verified |
| `ModuleNotFoundError: torch` in a compute job | SWPyTorch environment not sourced inside the job | Source `setenv-swpython` and `setenv-swpytorch` in the job script, set `PYTHONPATH`, `SWDNN=OFF`, `SWT_BLACKLIST` |
| `coarse_assets ... does not match` | Cache identity, shape or precision mismatch | Rebuild cache with the same lattice/block/precision or pass in-run assets; verify SHA-256 identity |
| Residual above acceptance gate | Wrong scope/precision or non-convergence | Check `last_report` (`converged`, `relative_residual`), recompute with `pyqsw.matvec`; c64 floor is `max(atol, 2048*eps32) ≈ 2.4414e-4` |
| `Sphinx` warning treated as error | Broken doc reference or MyST syntax | Build with `sphinx-build -W docs/en docs/en/_build/html` (and `docs/zh`) |
| `No space left on device` during build | Small `/tmp` | Point `TMPDIR` to a larger disk before building |

Additional known boundaries: one process per MPI rank; parity layouts require
even local extents; use root helpers or tensor norms for norms; native SW
backends are built on the target machine and their library path/SHA-256 must
be recorded with benchmarks; PyPI/Read the Docs publication requires explicit
user authorization.
