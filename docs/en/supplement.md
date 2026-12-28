# Supplement

## Canonical layouts and conventions

- Gauge: `[3, 3, 4, x, y, z, t]` (canonical `CCDxyzt`); fermion:
  `[4, 3, x, y, z, t]` (`SCxyzt`); spacetime axes are always the last four.
- Root helpers encode the layout in every name (`CCDXYZT`, `SCXYZT`,
  `CCDxyzt`, `SCxyzt`, `Cxyz`, `ECxyz`, ...). Whole-lattice arrays are
  `XYZT`; rank-local arrays are `xyzt`; upper/lower letters distinguish the
  global and local extents and must not be mixed.
- HDF5/LIME datasets store `t` fastest (`z,y,x` in LIME payload order); use the
  root `get_*` / `save_*` helpers to convert between LIME/QDP, HDF5, NPY and
  canonical layouts instead of reshaping by hand.
- Boundary phases are four +/-1 signs (`boundary_phase`) or the temporal sign
  (`t_boundary`); `get_boundary_phase_word_from_boundary_phase` produces the
  4-bit ABI word for diagnostics. Parity-split fields compress the time axis to
  `T/2`; do not reshape a full field into parity layout manually.
- One Python process is one MPI rank. `grid_size` defines the 4D process grid;
  each rank owns a local block of size `whole_lat_size / grid_size` and loads
  or generates only its own rank-local fields. Parity layouts require even
  local extents.

## Native backends and ABI parity

| Property | `sw-qsw` (`backend="qsw"`) | `torch-qsw` (`backend="torch"`) |
|---|---|---|
| Target | Sunway SW64 compute nodes | CPU (portable) |
| Implementation | C/SW64 slave-core LDM/DMA kernels + SW-MPI bridge (`cpp/qsw`) | PyTorch (`pyqsw.qsw.torch_backend`, `pyqsw.torch`) |
| Role | production | reference, compatibility, same-environment comparison |
| Native C ABI symbols | frozen C ABI wrappers (`apply*Qsw`, `get*Qsw`, `verify*Qsw`; ctypes bridge) | not applicable (Python/Torch) |
| Legacy MG | levels 2..5 recursive V-cycle; in-run setup and cached `coarse_assets`; FGMRES/CA-GCR outer; MR/Chebyshev smoother | levels >= 2 reference LegacyMultigrid; default/MR smoother |
| Fused multi-RHS | Legacy-MG and standalone Clover BiCGStab; batch tiling (12-RHS batch -> B8+4 by default) | batched Torch Krylov / reference multi-RHS |
| Mixed coarse / fine64 | c128-fine/c64-coarse mixed Legacy-MG (`levels=2`) and standalone c128/c64 mixed BiCGStab | c128/c64 mixed standalone BiCGStab (`levels=1`) |
| Multi-rank | SW-MPI local/global ranks, extended ghost halos for Stout/Clover | MPI halo context for distributed parity checks |

`sw-einsum` (`cpp/einsum/libpyqswdeinsum_sw.so`) is the single-rank
`pyqsw.einsum` native backend with a C++ greedy planner (`applyPlanQcd`) and
slave-core LDM/DMA tiled contraction kernels; NumPy is the fallback when the
archive is absent. `python -m pyqsw --json` reports `qsw`, `einsum`, `kupl`
and `cuda`; the latter two are explicit `N/A` (fail-closed) in PyQSW.

Internal C ABI entry points are implementation details; user programs use the
root facades and root helpers documented on the previous pages.

## LDM capacity policy

The SW64 slave hardware has 256 KiB of private LDM per slave core. PyQSW
compiles the slave pool at the maximum runtime-safe capacity
`QSW_LDM_POOL_BYTES=225024 B` (219.75 KiB; static LDM `251656 B`, dynamic
headroom about 10 KiB, alignment 192 B for three 75008 B buffers). This
default is a hard requirement: do not shrink it back to the legacy 96 KiB
subset. Kernels must lay out the full pool dynamically for the largest safe
tile, DMA segment length, double buffering and batch contraction; after any LDM
layout change, run `ldmreport` on the slave object and verify total private
LDM <= 256 KiB and record actual occupancy/payload. Kernels that cannot fit a
given geometry fail closed with a nonzero status instead of silently truncating
the pool.

## Input LIME gauge provenance

Production runs use the supplied SW-side single-file USQCD/QIO LIME
configurations. Their filenames encode ensemble parameters
(`beta6.20_mu-0.2770_ms-<ms>_L<X>x<T>_cfg_<cfg>.lime`), and their full
records are preserved in the measurements workbook:

| Lattice | LIME file | Size (bytes) | SHA-256 (prefix) | SciDAC suma/sumb | Chroma |
|---|---|---:|---|---|---|
| L24 | `beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime` | 509,748,592 | `a49773fa...` | `78701b4c` / `e66a379a` | 3.43.0 |
| L32 | `beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime` | 1,208,077,112 | `daa59a53...` | `3d0aeffd` / `d77be5d2` | 3.43.0 |
| L48 | `beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime` | 6,115,435,952 | `e3b27a2e...` | `798198ce` / `6768db7f` | 3.44.1 |

The full LIME records contain QIO/SciDAC file/record XML (dimensions,
precision D/64-bit, `QDP_D3_ColorMatrix`, colors 3, spins 4, datatype size
144, creation dates) plus Chroma `ProgramInfo`, `HMCTrj` and `MCControl` XML:
`SEOPREC_CLOVER` fermion action with HMC masses including `-0.277` and
`-0.240`/`-0.231`, `clovCoeff=1.160920225783` (precision 12), Stout
`n_smear=1, rho=0.125`, boundary `1 1 1 -1`, gauge `beta=6.2/6.20`,
`LCM_STS_FORCE_GRAD` integrator (outer `n_steps` 8/10/15), RNG seeds,
`StartUpdateNum` equal to the configuration number, save interval/prefix and
run dates. The measurements workbook (`docs/PyQSW_final_measurements_20261228.xlsx`,
sheets `08_LIME_Gauge_Provenance` and `08b_LIME_XML_Records`) is the reference
for the full record dump; never compare runs without checking file SHA-256 or
SciDAC checksum identity.

## Production verification gates

- **Independent residual:** always recompute `||A x - b|| / ||b||` with a
  different operator path (for example root `pyqsw.matvec` or the independent
  probe operator); never use only a solver recurrence residual.
- **MG gate:** a valid MG run has `preconditioner_gate_events == 0` and
  `preconditioner_gate_disabled == False` in the per-source report.
- **Configuration identity:** before comparing performance, record the
  lattice, local shape, MPI grid, dtype, mass/kappa, csw, boundary phase,
  solver/levels, `dof`, `mg_grid`, `mu_pre`/`mu_post`, tolerances, source type
  and coordinates (including lapace eigen source files if used), gauge
  identity/SHA-256 and LIME file metadata (filename, size, checksum, XML
  gauge provenance such as `cfg`, `beta`, `mu`, `ms`, dimensions and
  precision), hardware (SW64 nodes, core groups, memory), compiler/toolkit
  versions, remote library path and SHA-256. Wall-clock numbers without this
  identity are not comparable.
- **Quick gate:** `python -m pyqsw --selftest` runs small Torch and (when
  available) native `qsw` solves with independent residuals; a missing native
  library is `SKIP`, never `PASS`. `python -m pyqsw --selftest --lattice 4 4 4 8`
  selects an explicit even lattice. It is a correctness check, not a
  performance benchmark.
- **Multi-rank gate:** `prod(grid_size)` must equal the MPI communicator size;
  verify all ranks report status 0, finite outputs, consistent iteration
  counts/true residuals and global reductions on at least 2-rank / 4-rank
  grids, and record the `bsub` resource allocation.
- **L48 production gate:** production measurements use 48CG/96CG (8/16 nodes
  x 6CG) as specified; 192CG (32 nodes x 6) requires scheduler quota and is
  recorded as rejected if quota denies it. L48 single-node 6CG setup is
  validated as a memory/LDM boundary check (direct_out Clover make), not as a
  full production timing row.

## Release notes

- Version `0.4.1` (supersedes the 0.4.0 default-preset attempt): 18 real SW
  `sw-qsw` Legacy-MG scaling runs (`default_mg`/`best_mg` x L24/L32/L48 x
  24/48/96CG; L24/L32 12 point sources B8+4; L48 4-source B4 temporary
  compromise, L48 24CG `best_mg` B2+2 to fit host memory at `restart=20`)
  compare the PyQCU-style `default_mg` arm (E=20, `dof=(12,20)`, block `4^4`,
  `mu_pre=0`, `mu_post=20`, `restart=5`, `max_iter=500`) with the SW-tuned
  qsw-mg production `best_mg` arm (E=4, `dof=(12,4)`, block `4^4`,
  `mu_pre=1`, `mu_post=28`, `restart=20`, `max_iter=80`), both FGMRES+MR,
  `tol=5e-9`, `coarse_max_iter=8`, `coarse_tol=1e-16`, `nv_iters=3`,
  `nv_tol=0.1`, `seed=42`, `PYQSW_MG_FINE64=1`. All ranks status 0,
  converged, finite; max independent true residual `<= 2.799e-9` (`best_mg`
  arm `<= 2.609e-9`). SW-tuned `best_mg` wins every cell (default/best solve
  ratio 1.247-1.950x; L48 24CG 1.010x solve and 1.306x total from lower E=4
  setup), so its general settings become the shared `qsw`/`torch` default
  `mrhs` MG preset: `levels=2`, `dof=(12,4)`, `mg_grid=(4,4,4,4)`,
  `outer="fgmres"`, `smoother="mr"`, `mu_pre=1`, `mu_post=28`, `nv_iters=3`,
  `nv_tol=0.1`, `restart=20`, `coarse_max_iter=8`, `coarse_tol=1e-16`,
  `coarse_tol_factor=1e9`, `min_size=4` (SW production additionally uses
  `tol=5e-9`, `max_iter=80`, `PYQSW_MG_FINE64=1`). `13_Extended_MG_Scaling` records the raw 18 extended rows, and those rows are integrated with the 18 current production `best_mg`/`mixed_bicgstab` rows in `02_Summary_Matrix` (36 current summary cells), details/stages/iterations/config/job-ledger sheets, and 44 dashboard charts comparing old `default_mg` (pre-stab58) vs SW-tuned `best_mg` by CG plus current `best_mg` vs mixed BiCGStab production timings (19 sheets). `10_Baseline_stab88` copies the full 54-row PyQCU stab88 reference (including `default_mg`), `10b_Comparison_vs_stab88` compares all 36 current QSW rows against both qcu and quda (72 context rows, with `our_cg`/`our_role` columns), and `10d_QSW_Coverage` lists measured and missing CG groups as explicit gaps. `14_Chart_Annotations` provides one detailed caption/config row per chart (arm parameters, source counts, hardware/library, caveats, cell refs); all sheets use canonical batch labels `B8+4`, `B4`, `B2+2`, `B12 (tile=8)`.
  Tune fixes in the same release: `pyqsw.tools.tune` uses schema
  `pyqsw.tune.v1`, sidecars `pyqsw.solver.{profile,record}.csv`, default cache
  `$PYQCU_ROOT/data/tune/pyqsw-tune.json` (else `~/.cache/pyqsw/tune.json`)
  and `pyqsw_version`; `mrhs.tune_solver` uses the SW Legacy-MG mode-word
  encoder, prepends the SW `fgmres-mu28-pre1` arm (12 arms total), consolidates
  timing with MPI-MAX, gates acceptance collectively and writes cache only on
  rank 0; the SW fallback `_mpi_compat` `Allreduce` collective deadlock is
  fixed. Caveats: SW wide Legacy-MG requires `PYQSW_MG_FINE64=1` (PyQCU L48
  `fine64=0` is not reproducible on this path) and SW grids/CG counts differ
  from the PyQCU baseline.
- Version `0.3.0` closes the post-preview gap set: full L24/L32/L48
  production matrices (L48 48CG Legacy-MG and 96CG mixed BiCGStab, 12 sources
  per point/wall/laplace scenario; 192CG request rejected by scheduler user
  quota; single-node 6CG setup boundary Job11959654); native Legacy-MG
  `levels>2`, CA-GCR/Chebyshev, cached `coarse_assets` transitions and Torch
  parity; G3.2 multi-RHS batch tiling (12-RHS batch default B8+4 split, L16/L24/L32 A/B up to
  1.476x) with negative G3.3 batch-null rollback; real SWPyTorch L16 2-MPE
  comparisons (B5 compact parity, B1 LegacyMultigrid, B3 build_stencil);
  `pyqsw.einsum` SW native performance boundary against `opt_einsum`;
  LDM/Resource KPI audit; local reference workflow contract (optional,
  fail-closed); full L24/L32/L48 production matrices including L48
  point/wall/laplace, MG/mixed and eigen assets; and this seven-page bilingual
  Read the Docs site aligned with the PyQCU documentation structure.
- The final measurement workbook `docs/PyQSW_final_measurements_20261228.xlsx`
  collects all production and differential evidence (19 sheets, 36 current
  summary cells, full 54-row PyQCU stab88 reference, 72-row all-current-arm
  comparison, explicit CG-group coverage gaps, 44 charts in 4 groups, and a
  44-row chart caption/config catalog) with LIME gauge provenance (filename
  ensemble parameters, SHA-256, SciDAC checksums, and Chroma
  ProgramInfo/HMCTrj/MCControl XML records).
  Historical logs and temporary probes remain in the source repository under
  `logs/` and `data/` (ignored for temporary probes), not in this
  documentation site.
- Strict-MG, CUDA/KUPL and DCU/NPU paths are N/A/deprecated in PyQSW and are
  rejected fail-closed or reported as `N/A` in diagnostics.
- The shipped source distribution contains `pyqsw/`, `cpp/` and packaging
  files; tests (`pyqsw/testing/`), docs, logs, skills and `refer/` are
  source-repository-only. PyPI and Read the Docs publication is performed only
  with explicit user authorization.
