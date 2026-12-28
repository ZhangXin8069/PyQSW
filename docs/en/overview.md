# Overview

This documentation describes PyQSW 0.3.0. PyQSW provides lattice-QCD Dirac
operators, multigrid solvers and a single-rank `pyqcd.einsum` port for
four-dimensional gauge fields on the Sunway `switp` (SW64) computing
environment. The public Python port is the set of **root shortcuts** exported
directly on `pyqsw`:

- six four-stage production facades: `pyqsw.mrhs` (`dirac_mrhs`),
  `pyqsw.matvec` (`dirac_matvec`), `pyqsw.laplace_matvec`,
  `pyqsw.laplace_eigen`, `pyqsw.stout_smear`, `pyqsw.gauss_gauge`
  (`GaussGauge`);
- root production helpers: `pyqsw.get_*` and `pyqsw.save_*` for layouts,
  LIME/HDF5/NPY I/O, sources, boundary phases, spin bases, eigen lists,
  perambulators and propagators;
- the `pyqsw.einsum` namespace implementing the single-rank `pyqcd.einsum`
  contract.

Internal modules, ctypes/native bindings and compatibility shims are
implementation details and are not part of the user port.

## Production backends

| Backend | Target | Implementation | Role |
|---|---|---|---|
| `sw-qsw` (`backend="qsw"`) | Sunway SW64 compute nodes | C/SW64 slave-core LDM/DMA kernels + SW-MPI bridge (`cpp/qsw/libpyqsw_qsw.so`) | **production** |
| `torch-qsw` (`backend="torch"`) | CPU (portable) | PyTorch (`pyqsw.qsw.torch_backend`, `pyqsw.torch`) | reference, compatibility and same-environment comparison |
| `sw-einsum` | Sunway SW64 | `cpp/einsum/libpyqswdeinsum_sw.so` with C++ greedy planner and slave-core LDM/DMA tiling | **production for `pyqsw.einsum`**; NumPy fallback when absent |

`sw-qsw` uses one Python process per MPI rank, a 4D process grid
(`grid_size`) and rank-local compact fields; native kernels use the SW64 slave
LDM pool with the default maximum runtime-safe capacity
`QSW_LDM_POOL_BYTES=225024 B` (256 KiB hardware LDM minus static/toolchain
headroom). Multi-rank communication separates node-local and global ranks and
runs over SW-MPI. Strict-MG, CUDA/KUPL and DCU/NPU backends are **N/A** and
fail closed.

## Root API contract

All six facades share one lifecycle:

1. `give(...)` stores caller-owned inputs/outputs and parameters by reference
   (no tensor copies);
2. `init()` opens the native hierarchy/session (or builds the reference
   operator);
3. `run()` executes over the current input/output lists and writes the output
   tensors in place;
4. `end()` releases intermediate/native resources without freeing the caller's
   tensors.

Input and output tensors are **rank-local**: gauge `[3,3,4,x,y,z,t]`, fermion
`[4,3,x,y,z,t]`; `whole_lat_size` is the global `[X,Y,Z,T]` and `grid_size`
the process grid `[Gx,Gy,Gz,Gt]`, whose product must equal the MPI
communicator size. Batch options (`mrhs_batch`, `matvec_batch`,
`stout_smear_batch`, ...) must divide the list length; lists may be replaced
between `init()` and `end()`. Parity layouts require even local extents.

## Production scope

- `pyqsw.mrhs`: real Legacy multigrid (`solver="multigrid"`, `levels>=2`,
  FGMRES/MR default; native also supports CA-GCR outer and Chebyshev smoother
  and multi-level cached transitions) and standalone Clover BiCGStab
  (`solver="bicgstab"`, `levels=1`), including shared-setup multi-RHS,
  c128/c64 mixed precision (`mixed_precision=True` or `PYQSW_MG_FINE64=1`;
  native Legacy-MG requires complex128 inputs and mixed MG uses `levels=2`)
  and fused multi-RHS batching/tiling.
- `pyqsw.matvec`: full Wilson-Clover dslash;
  `pyqsw.laplace_matvec`: 3D gauge-covariant Laplacian;
  `pyqsw.laplace_eigen`: multi-batch Laplacian eigenpairs;
  `pyqsw.stout_smear`: multi-gauge stout smearing;
  `pyqsw.gauss_gauge`: deterministic multi-field Gaussian SU(3) gauge
  generation on the native and Torch backends (canonical full-layout
  outputs).
- Root production helpers for rank decomposition, format conversion, source
  construction, contractions, perambulators/propagators and HDF5/LIME/NPY I/O.
- `pyqsw.einsum`: single-rank `contract`, `contract_path`,
  `contract_expression`, path planning and NumPy/SW native backends.

## Measured production baseline

All figures below were measured on the Sunway `switp` compute nodes with the
native `sw-qsw` backend, LIME gauge inputs, mass `-0.277`, csw `1.160920226`,
boundary phase `(1,1,1,-1)`, complex128 fields, no MG cache, and independent
true-residual acceptance at `1e-8`/`5e-9` (every rank finite, solver status 0):

| Case | Resources / grid | Sources | Solve time (s) | Production total (s)* | Independent true residual |
|---|---|---:|---:|---:|---|
| L48 point, Legacy-MG (`fgmres`+MR, E=4) | 48CG, 8 nodes x 6, grid `(6,1,1,8)` | 12 | 822.774 | 986.213 | max 2.730e-9 |
| L48 wall, Legacy-MG (`fgmres`+MR, E=4) | 48CG, 8 nodes x 6, grid `(6,1,1,8)` | 12 | 789.627 | 958.146 | max 3.972e-9 |
| L48 laplace, Legacy-MG (`fgmres`+MR, E=4) | 48CG, 8 nodes x 6, grid `(6,1,1,8)` | 12 | 855.915 | 1016.424 | max 5.718e-9 |
| L48 point, mixed-precision BiCGStab | 96CG, 16 nodes x 6, grid `(4,2,1,12)` | 12 | 1061.472 | 1114.349 | max 4.561e-9 |
| L48 wall, mixed-precision BiCGStab | 96CG, 16 nodes x 6, grid `(4,2,1,12)` | 12 | 1053.733 | 1107.887 | max 4.989e-9 |
| L48 laplace, mixed-precision BiCGStab | 96CG, 16 nodes x 6, grid `(4,2,1,12)` | 12 | 1128.003 | 1179.552 | max 4.968e-9 |
| L32 point, Legacy-MG v8 | 48CG, 8 nodes x 6, grid `(4,2,2,3)` | 12 | 180.158 | 211.077 | max 5.426e-9 |
| L32 wall, Legacy-MG v8 | 48CG, 8 nodes x 6, grid `(4,2,2,3)` | 12 | 126.298 | 158.790 | max 7.898e-9 |
| L32 laplace, Legacy-MG v8 | 48CG, 8 nodes x 6, grid `(4,2,2,3)` | 12 | 148.932 | 179.981 | max 5.289e-9 |
| L32 point, mixed-precision BiCGStab | 48CG, 8 nodes x 6, grid `(4,2,2,3)` | 12 | 226.216 | 254.183 | max 4.748e-9 |
| L32 wall, mixed-precision BiCGStab | 48CG, 8 nodes x 6, grid `(4,2,2,3)` | 12 | 220.841 | 246.625 | max 4.934e-9 |
| L32 laplace, mixed-precision BiCGStab | 48CG, 8 nodes x 6, grid `(4,2,2,3)` | 12 | 247.384 | 272.145 | max 4.900e-9 |

*Legacy-MG production total is `prod_total_s` (excludes the independent check
time); mixed BiCGStab total is the probe `total_s` (includes its independent
checks). See the workbook for separate solve/check/raw columns and full L24/L32/
L48 12-source matrices.*

L48 uses 48CG/96CG production grids (8/16 nodes x 6CG); a 192CG request
(32 nodes x 6) was refused by the scheduler's per-user resource quota
(`Exceed user avail resource quota`). L48 single-node (6CG) setup fits the
memory/LDM boundary with `direct_out`, but full production solves use
multi-node 48CG/96CG as required for practical wall-clock time. Full job
records, all point/wall/laplace x MG/mixed matrix entries and the LIME gauge
metadata are archived in the source repository under `logs/` and the final
measurements workbook `docs/PyQSW_final_measurements_20261228.xlsx`; the
complete workbook is the reference for comparing runs.

Wall-clock numbers are conditional on the hardware, input and environment
recorded in the Supplement; always verify the configuration and LIME input
identity before comparing runs.

## Documentation map

- Quick Start — install and one complete production `pyqsw.mrhs` solve
  (preset block at the top, gauge from `pyqsw.gauss_gauge` or LIME/HDF5 and
  always smeared by `pyqsw.stout_smear`).
- Core Features — `qsw` and `torch` facades and recipes.
- Auxiliary Features — root production helpers, `pyqsw.einsum`, portable
  validation and diagnostic commands.
- Installation & Troubleshooting — native SW build, SWPyTorch runtime
  environment, environment variables and common failure modes.
- Supplement — canonical layouts, ABI/parity notes, LDM policy, verification
  gates and release notes.
