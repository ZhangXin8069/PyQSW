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
- `pyqsw.qsw` — a `pyqcu.qcu`-style port supporting compact-parity Wilson
  hopping/dslash, parity-Schur Wilson BiCGStab/CG, 3D colour Laplacian,
  deterministic Gaussian SU(3) gauge generation (single- and multi-rank),
  Stout smearing, single-rank Clover construction/inverse/dslash/Dirac and
  Clover BiCGStab entries (including planar multi-RHS), and basic MG
  restrict/prolong/coarse-dslash entries, backed by `cpp/qsw` LDM/DMA kernels
  (Wilson/Laplacian/Clover/Stout and related operations) and SW-MPI multi-rank
  communication (node-local vs global rank split);
- the SWPyTorch-based `torch_qsw` reference path for the same operations and
  same-environment comparison.

Subsequent `main`-branch development after the `0.1.0` preview completed the
Legacy-MG 2-level wide 33-point hierarchy (MR/FGMRES outers, fine64/coarse_c64
mixed precision, multi-RHS batching/tiling with arbitrary RHS counts, v8 SIMD
kernels, nonuniform 4D grids), LDM/DMA high-bandwidth kernels, SW-MPI
local/global rank communication with extended ghost halos, and the PyQCU
top-level compatibility layer (`pyqsw.api`, `cann`, `dslash`, `lattice`,
`smear`, `solver`, `tools`, `production`, `torch`, `qsw.mrhs`). The public
export/signature audit matches upstream; the Torch backend passes adapted
upstream contracts including 1/2/4-rank MPI cases, and `python -m pyqsw
--selftest` checks Torch and native SW layers with independent residuals. Real
L24/L32 LIME production is validated (48 core groups, point/wall/laplace,
MG/mixed/v8). Remaining boundaries: Strict-MG and CUDA/KUPL backends are N/A;
local reference workflow and heavy L16/L48 production runs are quota-gated.

## Package interface

- `pyqsw.__version__` — the distribution version string;
- `python -m pyqsw` / `pyqsw` — diagnostics with `--version`/`--json` and `--selftest`;
- `pyqsw.einsum` — `contract`, `contract_path`, `contract_expression`,
  `PathInfo`, `shared_intermediates`, `paths`, `backends`, `helpers`, `parser`.
  On SW compute nodes the ctypes bridge loads `cpp/einsum/libpyqswdeinsum_sw.so`;
  without the archive it falls back to NumPy execution.
- `pyqsw.qsw` — `pyqcu.qcu`-style flat ABI helpers, parity-layout NumPy/torch
  references, and ctypes wrappers for `applyWilsonDslashQsw`,
  `applyWilsonBistabCgQsw`, `applyWilsonCgQsw`, their Schur companion entries,
  `applyLaplacianQsw`, `applyStoutSmearQsw`, `applyGaussGaugeQsw`,
  `applyCloverQsw`/`applyCloversQsw`/`applyCloverDslashQsw`/`applyDslashQsw`/
  `applyCloverDiracQsw`/`applyCloverBistabCg*Qsw`, the iteration getter, and
  `mpi_rank()`/`mpi_size()`/`mpi_barrier()` plus
  `mpi_global_rank()`/`mpi_global_size()`/`mpi_local_rank()`/`mpi_local_size()`
  helpers. Wilson dslash/solvers,
  Laplacian, Gauss gauge, Stout and Clover are supported on single-rank and
  four-dimensional MPI process grids with rank-local compact fields (Stout and
  Clover use a host-side extended ghost halo around the LDM kernels). On SW compute nodes the bridge loads
  `cpp/qsw/libpyqsw_qsw.so`; multi-rank Python jobs must be launched directly as
  the `bsub` MPE task (for example `bsub ... -n 4 ... python3 script.py`) with
  the SWPyTorch environment exported at submit time. The torch backend under
  `pyqsw.qsw.torch_backend` provides the same-environment performance baseline.
- `pyqsw.tools` — shared tools ported from `pyqcu.tools`; currently
  `_legacy_mg_cache`, the backend-neutral Legacy-MG 33-tensor HDF5/ranked-slab
  cache writer, manifest builder, slab/patch loader and validator (including
  `pyqsw.tools._legacy_mg_cache.load_legacy_mg_cache_slab` and
  `assemble_legacy_mg_cache`).

- `pyqsw.api`, `pyqsw.dslash`, `pyqsw.lattice`, `pyqsw.smear`,
  `pyqsw.solver`, `pyqsw.production`, `pyqsw.torch` — PyQCU-compatible public
  surfaces (top-level 103 lazy exports, validated configs/results, layout/source/
  LIME/HDF5/propagator helpers, Torch dslash/smear/Krylov/MG and remote-cache
  tools), including `python -m pyqsw --selftest` for Torch/QSW layers.
- `pyqsw.qsw.mrhs` — high-level four-stage multi-RHS facade (`mrhs`/`MRHS`/
  `dirac_mrhs`: give/init/run/end, `mrhs_batch` grouping, qsw native and
  torch_backend routing, `last_report` report surface).
