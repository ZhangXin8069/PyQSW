# Overview

This documentation describes release `0.1.0` of PyQSW.

PyQSW is a lattice-QCD project targeting the `switp` (Sunway) computing
environment. The project will port:

- PyQCU — multi-rank;
- PyQCD — primarily `pyqcd.einsum`, single-rank;
- the local reference implementation kept under `refer/` (local-only, never
  published).

The overall repository form inherits `refer/git-rep/PyQCU`.

## Current status

Release `0.1.0` is the first preview release: it provides the importable
`pyqsw` package, command-line diagnostics, non-shipped tests, and this bilingual
Read the Docs site, together with three ported components:

- `pyqsw.einsum` — a single-rank public API compatible with `pyqcd.einsum`,
  backed on SW compute nodes by `cpp/einsum` (slave-core LDM/DMA tiled
  contraction kernels);
- `pyqsw.qsw` — an initial `pyqcu.qcu`-style port supporting compact-parity
  Wilson hopping/dslash and parity-Schur Wilson BiCGStab/CG solvers for both
  single-rank and MPI multi-rank process grids, backed by `cpp/qsw`;
- the SWPyTorch-based `torch_qsw` reference path for same-environment
  comparison.

Remaining PyQCU/PyQCD entry points (Clover, stout, Laplacian, multigrid and
other qcu operations), deeper qsw coverage, and the local reference workflow
are still under development and are not part of this preview release.

## Package interface

- `pyqsw.__version__` — the distribution version string;
- `python -m pyqsw` / `pyqsw` — diagnostics with `--version` and `--json`;
- `pyqsw.einsum` — `contract`, `contract_path`, `contract_expression`,
  `PathInfo`, `shared_intermediates`, `paths`, `backends`, `helpers`, `parser`.
  On SW compute nodes the ctypes bridge loads `cpp/einsum/libpyqswdeinsum_sw.so`;
  without the archive it falls back to NumPy execution.
- `pyqsw.qsw` — `pyqcu.qcu`-style flat ABI helpers, parity-layout NumPy/torch
  references, and ctypes wrappers for `applyWilsonDslashQsw`,
  `applyWilsonBistabCgQsw`, `applyWilsonCgQsw`, their Schur companion entries,
  the iteration getter, and `mpi_rank()`/`mpi_size()`/`mpi_barrier()` helpers.
  Single-rank and four-dimensional MPI process-grid multi-rank runs are
  supported with rank-local compact fields. On SW compute nodes the bridge loads
  `cpp/qsw/libpyqsw_qsw.so`; multi-rank Python jobs must be launched directly as
  the `bsub` MPE task (for example `bsub ... -n 4 ... python3 script.py`) with
  the SWPyTorch environment exported at submit time. The torch backend under
  `pyqsw.qsw.torch_backend` provides the same-environment performance baseline.
