# Core Features

PyQSW `0.2.0` is the lattice-QCD port to `switp` (Sunway), including the
PyQCU-compatible public layer (`api`, `cann`, `dslash`, `lattice`, `smear`,
`solver`, `tools`, `production`, `torch`, `qsw.mrhs`) and the components below:

- **`pyqsw.einsum`** — single-rank `pyqcd.einsum`-compatible planning and
  contraction API (`contract`, `contract_path`, `contract_expression`,
  `PathInfo`, `shared_intermediates`, paths/backends/helpers/parser), with an
  optional Sunway SW64 slave-core native backend in `cpp/einsum`
  (LDM/DMA tiled GEMM and general kernels);
- **`pyqsw.qsw`** — `pyqcu.qcu`-style port with flat ABI helpers, NumPy/torch
  reference layouts, and SW slave-core `cpp/qsw` kernels for compact-parity
  Wilson hopping/dslash, parity-Schur Wilson BiCGStab/CG, 3D Laplacian,
  deterministic Gaussian SU(3) gauge generation (single/multi-rank), Stout
  smearing, and Clover make/inverse/dslash/Dirac/BiCGStab entries.
  Wilson dslash/solvers, Laplacian, Gauss gauge, Stout and Clover support
  single-rank and four-dimensional MPI process-grid multi-rank runs
  (rank-local compact fields and halo exchange; Stout/Clover use a host-side
  one-cell extended ghost halo around the local LDM kernels);
- **`torch_qsw` baseline** — `pyqsw.qsw.torch_backend` eager torch reference
  for correctness and same-environment performance comparison, including torch
  Wilson/Clover solvers, Clover construction/inverse/dslash, and Stout smearing;
  on SWPyTorch builds without LAPACK, `inverse` falls back to a pure-torch
  Faddeev-LeVerrier implementation.

Core SW kernels (`cpp/qsw`) use private LDM staging (96 KiB per slave) with
CRTS DMA for Wilson dslash (single/multi-rank), vector updates, conjugate dot,
Clover matvec/construction/inverse, Laplacian, Stout smearing,
and Gauss gauge generation; the dslash kernel reconstructs the third SU(3)
gauge row from six stored complex entries following cuda-qcu practice (checking
row orthonormality per time slice and reloading all 9 entries for non-unitary
3x3 input), the
Stout kernel keeps the center gauge, staple, and neighbor link matrices in LDM
while performing projection and exponentiation, Clover construction stages
plaquette neighbor links and the 144-row Clover matrix in LDM, and Gauss
generation builds 72 link rows per spatial block in LDM and writes them back
with one strided DMA, coarse multigrid Dslash stages spinor, hopping, and
sitting rows in LDM, and multigrid and Strict-MG parity restrict/prolong stage
fine/null/coarse rows in LDM; Strict prepare/reconstruct and fine MATPC reuse LDM
dslash and Clover-apply kernels, and Strict hierarchy/FGMRES vector dots and
updates offload to the 64 slave cores through LDM/DMA (`qsw_vec_slave` mode 5
scale copy) once the vector length reaches `QSW_STRICT_OFFLOAD_MIN=32768`.
Multi-rank communication distinguishes node-local
SW-MPI ranks from global `MPI_COMM_WORLD` ranks. Basic MG transfer/coarse-dslash (coarse/wide with MPI halo), 33-point coarse wide-stencil Dslash, coarse A BiCGStab, physical-coordinate A-MG restrict/prolong (Strict parity LDM/DMA backed), Clover MG lifecycle entries (currently fine-grid Clover BiCGStab solve fallback; verify validates coarse level geometry/dtype, short-vector transfer projection and Galerkin error on single or multiple ranks), Strict-MG parity restrict/prolong, coarse hopping, prepare/reconstruct/matpc and fine MATPC, near-null-vector inverse-iteration builder, block-local CGS2 null-vector
orthonormalization, and Clover multi-RHS entries are available; Clover BiCGStab
validates the full-operator true residual after reconstruction (fail-closed) and
supports `params[57]` odd-block warm starts; all single-rank kernels have LDM/DMA paths and
multi-rank Stout/Clover are supported through the extended ghost halo and were
validated in production on a real L24 gauge with 12 ranks over 2 nodes (Stout
warm ~1.13–1.24s/rank, Clover make+inv p0≈2.10s/p1≈1.40s) and a real L32 gauge
with 8 ranks over 2 nodes (Stout warm ~3.96s/rank, unit≤6.55e-14), plus an L24
12-rank/2-node Clover solve (11 iterations, true residual≈9.67e-8). The upstream `pyqcu.qcu` ABI symbol surface is fully exported (51/51); the
local/transition Galerkin stencil builders and the Strict hierarchy Init/End/multi-level recursive V-cycle/FGMRES entries are implemented (the V-cycle supports full recursive levels for any valid start_level, and FGMRES implements true right-preconditioned Krylov with warm start and a recursive coarse V-cycle preconditioner). Strict coarse/MATPC/prepare/reconstruct/V-cycle/FGMRES now run across MPI ranks (host boundary halo exchange and global reductions; upstream 1/2/4-rank Strict checks and SW 2-rank Job `11840638` pass). Clover BiCGStab supports warm start and a full-operator true-residual fail-closed check, and LDM dslash automatically reloads all 9 gauge entries for general non-unitary 3x3 links; `applyCloverBistabCgDslash` matches the upstream Schur-complement `S_p` contract, the base MG coarse/wide operators and null-vector builder run across MPI ranks, and the local stencil builder follows the 23-argument KUPL ABI with short compressed-time support. Coarse-grid Clover-MG acceleration, still larger
multi-node production, and the local reference workflow remain under development. Native backends are built
out-of-tree on SW with the provided `make.sh` scripts.

## Production-scenario L24/LIME benchmarking and SW kernel tuning

The production benchmark protocol mirrors the `stab88` AC9R T7/T8 workbook
(c128, one QUDA-convention Stout step rho=0.125 with dir_ignore=4,
mass=-0.277, csw=1.160920226, atol=5e-9, t_boundary=-1, twelve spin-color
point/wall sources at t=0) and reads real LIME configurations from the SW
online `lime_data/` directory.  LDM dslash kernels are z-tiled
(`qsw_dslash_ldm_tiled.h`, `qsw_dslash_ldm_tiled_mr.h`) with compile-time
specialized span hops (`qsw_hop_ldm_span.h`), and rank-local x/time halo
phase 1 is offloaded through LDM DMA (`qsw_dslash_halo_phase1.h`).  On L24 at
6 ranks this reduced dslash from 33.6 ms to 9.0 ms and the Clover Dirac
operator from 96.9 ms to 48.1 ms; Clover matrix-vector products use a packed
72-row (2 x 6x6 block-diagonal) path when all sites are block diagonal and
fall back to dense 144-row storage otherwise, with a per-iteration BiCGStab
cost of about 0.087 s after these changes.  Full L24/L32/L48 production
comparisons against the eight-card AC9R baseline remain in progress.

Measured production numbers (single-node SW with the current optimized kernels):
L24 at 6 ranks completes 12 point sources in 597.5 s solve time (49.8 s/source,
650-731 BiCGStab iterations, true residual 2.55e-9; setup LIME load 7.4 s +
Stout 2.8 s + Clover 5.3 s, total 615.3 s).  The single-core-group DMA
microbenchmark peaks at 28.5 GB/s contiguous read+write (23.9 GB/s strided) and
116.9 GFLOPS double, so the dslash/Clover kernels are already at ~70-80% of
strided DMA bandwidth.  L32 at 4 ranks (maximum equal split on one node) gives
226.0 s for a single converged source (877 iterations; setup 55.4 s).  These
numbers remain 13-61x slower per source than the AC9R stab88 reference; further
gains require multi-RHS reuse and Clover multigrid/mixed-precision algorithms
rather than kernel micro-tuning alone.
Single-node L48 currently exceeds the per-rank share memory in the multi-rank Clover extended-halo path (`clover_ext` about 2.6 GB per rank) for both x/time grids tested; a 12-rank cross-node run (grid `(1,1,1,12)`) completes Clover setup in about 20 s per parity and is still under solver measurement.
Multi-rank Clover construction now supports a direct interior output mode: when the extended-gauge LDM kernel fits, it maps the interior box to the local compact parity layout on the fly and writes directly into the caller's Clover buffer, eliminating the temporary full extended Clover allocation (about 2.6 GB on L48). This lets the L48 single-node 6-rank grid `(1,1,1,6)` complete Clover setup in about 20 s per parity without out-of-memory failures. A 12-rank two-node L48 run (grid `(1,1,1,12)`) converged one point source in 895 iterations and 679.4 s solve time (792.0 s total).
With the direct-output Clover memory fix, the L48 single-node 6-rank grid `(1,1,1,6)` run completes: 93.2 s load, 25.3 s Stout, 40.7 s Clover setup, 1456.6 s solve for one point source (977 iterations), 1641.8 s total. Fused BiCGStab kernels (`qsw_vec2_dot_slave` combining `out = a + alpha*b` with `||out||^2`, and `qsw_dot2_slave` computing `<tv,sv>` and `<tv,tv>` in one pass) reduce single-rank Clover BiCGStab from 16.73 ms to 14.65 ms and lower the L24 production single-source solve from 51.23 s to 49.37 s with unchanged convergence and residual.

## Optimization roadmap (2026-12-25)

The current SW qsw baseline is L24 49.365 s per converged point source (699 BiCGStab iterations), L32 226.005 s (877 iterations), L48 single-node 1456.591 s (977 iterations) and L48 two-node 12-rank 679.419 s (895 iterations), still 15-66x slower per source than the AC9R stab88 reference.  A single core group measures 28.54 GB/s contiguous read+write DMA, 23.89 GB/s strided DMA and 116.85 GFLOPS double compute, while the current dslash/Clover kernels already reach 15-19 GB/s.  The optimization plan in `logs/v20261225.txt` therefore prioritizes: real Clover multigrid (windowed slave stencil builder, coarse c64 assets, recursive V-cycle/FGMRES), mixed-precision c64 Krylov with c128 residual refinement, multi-RHS batched dslash/Clover/vector kernels sharing gauge and Clover matrices, low-mode deflation, workspace reduction, explicit SW doublev8/floatv8 SIMD, site-major/larger DMA segments, DMA-compute overlap, LDM Clover make time-blocking for large Ht, L32 six-core-group non-uniform grids, cross-node smaller-halo decompositions such as L48 `(3,1,1,4)`, and setup/I/O plus asset caching.  Each stage requires SW compute-node A/B measurements, true-residual fail-closed validation and synchronized logs/documentation/skills.

### Upstream synchronization, SW utilization, and delivery convention (2026-12-25)

Two additional gaps are tracked in `logs/v20261225.txt`.  First, upstream synchronization is
incomplete: although sw-qsw exports the 51/51 cuda-qcu ABI symbols, behavioral/algorithmic
parity is low (Clover multigrid lifecycle entries still fall back to fine-grid BiCGStab,
stencil builders are single-rank/full-grid spawn with host contraction, multi-RHS calls are
sequential rather than fused, mixed precision/coarse-c64 assets and tuning behavior are
missing, and some multi-rank Laplacian/phase-1 paths remain unsupported).  Likewise torch-qsw
(`pyqsw/qsw/torch_backend.py`) covers only a basic subset of upstream torch-qcu; distributed
rollout/context, multigrid/Strict-Galerkin, mixed/block Krylov, GMRES/CA-GCR/CACG/two-stage/
Lanczos, Wuppertal smear and matul/einsum tooling are not synchronized.  A per-API
synchronization matrix with numerical and performance status is required for both backends.

2026-12-26 status update (torch-qsw, B1/B3/B4/B5): the torch reference backend now
includes the distributed roll context (`_mpi_roll` port) with global-boundary phase
gating, distributed global reductions for vdot/vdot_many/norm/norm_many/block_vdot/
batch_vdot/batch_norm2, OperatorTorch parity_only/coarse-Galerkin and batch parity
hops, optional TileLang matmul surface, and the LegacyMultigrid hierarchy core
(init/cycle with BiCGStab+periodic coarse correction, CA-GCR, FGMRES(10), MR V-cycle
preconditioner, warm start, parity finalization, cached coarse assets and batched
solve_batch driver).  Direct upstream torch-qcu differentials on standard L8
(c64 8^3x16 dof[12,24]) and 3-level small-lattice cases are 0.0; Strict-MG remains
N/A (deprecated).  A per-API synchronization matrix is maintained in
`synchronization.md`.  SWPyTorch single-rank LegacyMultigrid full-field and
parity solves were also validated on a compute node (c64 4^4,
Jobs 11993737/11993890); real multi-rank torch was then validated with
independent MPE processes plus a filesystem Sendrecv/Allreduce/Barrier
communicator and `RMS_RANK`/`SJOB_STASK_NUM` (2 ranks, c64 8x4x4x4 grid
(2,1,1,1): full-field, parity, full-batch and parity-batch all PASS with
global residuals 1.87e-5/3.79e-5/1.87e-5/3.79e-5, Jobs 11998906/11999292;
parity-batch required replacing in-place `dest +=` with functional adds for
SWPyTorch 1.13 complex tensors).  Real 2-MPE-process compact parity
OperatorTorch (x/t-split, 8 methods) matches the global single-rank reference
maxdiff=0 (Job12008580).  Python-thread/fork fake-MPI remains
unreliable under SWPyTorch; L16-scale real-process runs are pending.

2026-12-26 late status (SW qsw alignment): the all-even 6CG grid (2,1,1,3)
(B7) was validated on L8/L16 independent references and on L24/L32 real
gauges (Jobs11997653/11997441/11997974/11998298/11999757; L32 Clover+BiCGStab
solve 2.24-2.47s, rel3.879e-7 finite).  Axis-separable nonuniform local dims
are now supported across the legacy MG stack (tagged builder/demux global
origins via MPI allgather, batch wide-MG fused path; Jobs12002157/12004371/
12028892/12028950/12028988) and native Gauss/Stout match single-rank global
references bitwise on nonuniform 6-rank grids (Jobs12002840/12004909).
Plain and mixed multi-RHS solvers reuse already computed true residuals to
remove duplicate Dirac matvecs, improving L16 mixed single-source solve by
~4.4% and L16 plain c128 solve-only to 0.988x serial (L8 c64 1.018x);
L16 mixed multi-RHS was aligned on 2/4-rank grids.  A per-call compact
Clover-inverse packing cache plus 9-vector workspace reuse in the plain
multi-RHS driver (Jobs12011625/12011728/12012163/12012209) removes per-RHS
repacking and workspace allocation, raising plain solve-only to 1.12-1.35x
serial (L16 c128 1.349/1.352x, L8 c64 1.154x, all-in 2.36-2.80x, maxdiff0),
with production SW library 1520252 B sha b16ccc4f…b813ff (pack/workspace cache).
A c64/c128 row-major batch compact Clover kernel (`compact=3`) and default-on
eligible plain lockstep paths (single-rank or x/t-split multi-rank with
`grid[1]=grid[2]=1` and even T; `PYQSW_MRHS_C64_BATCH=0` /
`PYQSW_MRHS_C128_BATCH=0` fall back to generic) are now in production SW
library **1579869 B** sha256 `ccef3c1b…64d5`; the single-source alpha half-step
early convergence check was mirrored, eliminating the L8 maxdiff (1.192e-6 ->
0). c128 adds `qsw_dslash_batch_ldm_c128.h` (RHS chunking preserving full
z-tile), a c128 batch Clover kernel and an 8-vector persistent workspace
(<=512 MB).  L8 default c128 multi134.87/114.90ms (solve-only1.421/1.578,
all-in2.830/3.234, its[10,9,10,9], max_true3.085e-9, maxdiff0), c64
80.14/71.63ms (maxdiff0); L16 c128 2019.84/1763.52ms vs generic2064.87/
2058.11ms (cold -2.2%/warm -14.3%, solve-only1.393/1.594, all-in2.737/3.084,
its[9,9,10,9], max_true7.256e-9, maxdiff0); L16 2-rank x-split c128
560.21/499.69ms vs generic619.01/606.29ms, 4-rank x-split 316.59/263.90ms vs
generic337.25/307.51ms, 4-rank xz-split c128 **344.58/283.96ms** vs current
generic367.45/333.89ms and c64 **159.61/138.96ms** vs generic164.87/163.43ms,
maxdiff0; c64 L8/L16/2-rank/4-rank/xz all maxdiff0
(Jobs12018052/12018105/12018166/12018258/12018405/12018867/12018944/12019045/
12020091/12020291/12020579/12022558); arbitrary 4D multi-rank Gy>1 is also
covered: 4-rank xy-split grid(2,2,1,1) default c128 **306.27/248.59ms** vs
generic334.13/305.80ms and c64 **156.24/138.40ms** vs generic162.83/161.17ms,
and yz-split grid(1,2,2,1) c128 339.55/284.54ms, c64 160.52/141.69ms, all
maxdiff0 (Jobs12022965/12023009/12023036/12023338).  Mixed multi-RHS is also
optimized: the persistent c64 solver workspace covers compact2/4, mixed B>=2
uses row-major compact4 (16-site blocked transpose cache `cei_rm/coi_rm`, float
scale matching the single-source order) while B=1 uses site-major compact2;
L16 mixed 3529.50/2803.27 -> **3283.44/2473.15ms** (-7.0%/-11.8%,
solve-only0.771/1.005, its[11,11,11,11], maxdiff0), L8 mixed 256.65/198.31 ->
**252.34/186.71ms** (maxdiff0); a follow-up reuses rfull as residual matvec
scratch (neutral: L16 3281.73/2477.40ms, L8 252.70/186.04ms, maxdiff0); outer
mws_* workspace caching further lowers L16 tile1 to 3214.97ms (tile2
2462.29ms) and L8 to 253.47/185.99ms, all maxdiff0.  Real SWPyTorch 2-MPE compact parity matches the
global reference maxdiff=0 (Job12008580), and antiperiodic multi-rank
Legacy-MG phases pass L16 2/4-rank (Jobs12010478/12010554).  Remaining major
gaps: shared c128 batch dslash/Clover/vecdot kernels and multi-rank plain batch
paths, real-process L16-scale torch comparison, and quota-gated L32/L48
production tuning.

Second, SW compute-potential utilization and absorption of the local confidential SW
documentation skill are still low: single-core-group microbenchmarks reach 23.89 GB/s
strided DMA (28.54 GB/s contiguous read+write, 43.61 GB/s read) and 116.85 GFLOPS double,
while kernels achieve 15-19 GB/s with no explicit SIMD, no DMA/compute double-buffering,
no communication overlap, only 4/6 core groups on L32 single-node, and setup/I/O overhead
such as L48's 93 s LIME load.  Each benchmark must record utilization KPIs (active core
groups/slaves, effective bandwidth/peak, GFLOPS, LDM occupancy, DMA calls per tile,
spawn/join count, halo/setup fraction, asynchronous overlap) and the local confidential
documentation skill needs a structured absorption matrix linking features to code, tests,
and measured gains (without copying confidential content into public documents).

For delivery, the taskbook records the user convention that when a larger stage goal is
completed, the stage is committed, tagged and pushed (`push~tag`), after local tests, Sphinx,
form/data/diff and large-file gates; PyPI/RTD publication still requires separate explicit
authorization.

### L24-first iterative development gate (2026-12-25 user hard requirement)

Per user instruction, optimization iteration is restricted to L24 fast benchmarks until L24
reaches cuda-qcu performance; L32 and L48 production measurements are frozen until then
(the running L48 cross-node `(3,1,1,4)` job was terminated accordingly).  The gate in
`logs/v20261225.txt` requires L24 under the stab88 protocol to reach at least 12-source
total <=47.492 s and per-source solve <=3.231 s (AC9R QCU mixed batch4 reference; final goal
remains significantly exceeding the AC9R eight-card 2.109-3.231 s/source), with recorded
SW evidence, before restoring L32/L48 production tests.
Per the 2026-12-25 compute-budget instruction, the L48 cross-node job was stopped and no
L32/L48 or long production jobs are submitted while the L24 gate is active; L24 iteration
uses short single-source/small-iteration jobs (e.g., 10-50 iterations for per-iteration
slopes) and checks `bjobs` before/after submission to avoid stale or duplicate jobs.

Recent L24 quick iteration results (2026-12-25 01:36): the Clover BiCGStab solver workspace
was reduced from 13 to 9 vectors with in-place mode-2 Clover apply; 1-rank ABI/probe tests
and the L24 6-rank 10-iteration check pass with bit-identical residual `1.953134e-02`
(source 1.095-1.105 s).  A c64 Krylov + c128 refinement prototype measured 41.7 ms per c64
iteration (about 1.69x faster than c128) and rel=6.38e-7 after 527 iterations, but two
independent c64 solves (1088 total iterations, 45.38 s) only save about 5% versus the
49.37 s c128 solve; the next A2 step is an in-iteration c128 reliable residual update or
c64-preconditioned c128 FGMRES rather than two full solves.
A tuned two-stage mixed-precision schedule was validated on L24: first c64 solve with
atol=1e-4 (240 iterations, 10.11 s, residual 4.96e-5), then a c64 c128-residual correction
with atol=1e-5 (518 iterations, 21.66 s), reaching final c128 residual 2.76e-9 in 31.78 s
solve time (~33.2 s including one-time c64 cast) vs 49.37 s for the c128 solve, about a
1.49x speedup on L24.
The mixed-precision c64 Krylov / c128 residual driver is now implemented in the native C
host (`PYQSW_CLOVER_MIXED=1` opt-in).  It caches c64 gauge/Clover casts per pointer set
(half_sites <= 300000, L24/L32; L48 falls back to c128), runs a loose first c64 solve
(default atol 1e-4) followed by c64 correction solves against the true c128 residual
(default atol 1e-5), and preserves the c128 ABI output plus fail-closed true-residual
validation.  On L24 6 ranks a single point source converged in 34.724 s solve time
(source 34.14 s, 777 total iterations, true residual 2.606e-9) versus 49.365 s for the
c128 path, about a 1.42x solve speedup.
Tuning the mixed-precision correction tolerance to 2e-5 on L24 (Job 11862211) yields 33.131 s
solve time (source 32.56 s, 739 total iterations) with final c128 residual 2.672e-9, about
1.49-1.50x faster than the 49.365 s c128 solve; the default remains corr_atol=1e-5 for
additional margin.
The Clover apply LDM inner loops now compute in the native scalar type (`T`) instead of
promoting to double, preserving c128 double arithmetic while letting c64 use native float
operations.  On L24 with the mixed driver and corr_atol=2e-5 this gives solve time 32.527 s
(source 32.0 s, 729 iterations, true residual 2.785e-9), about 1.52x faster than the 49.365 s
c128 solve.
The mixed-precision cache now packs c64 Clover inverses in a site-major `[half_sites][72]`
layout and applies them with one contiguous DMA per chunk (`clover_apply_compact_sm_c64`).
On L24 the mixed driver with corr_atol=2e-5 reaches 29.926 s solve time (source 29.31 s,
729 iterations, true residual 2.692e-9), about 1.65x faster than the 49.365 s c128 solve.
Two-level Clover multigrid is now prototyped end to end on SW: the tagged 33-run
distributed Galerkin stencil builder (`applyMultigridBuildStencilTaggedQsw`)
matches the exact host builder to 6.2e-16 (c128) / 3.0e-8 (c64) on a small
lattice and to 8.8e-16 / 4.3e-8 on two ranks, and the wide-stencil two-level MG
FGMRES (`applyCloverWideMgFgmresQsw`) converges in 13 iterations with true Dirac
residual 6.6e-11 on c128 (7.36e-11 on two ranks). On L24 6 ranks the E=2
prototype runs correctly but converges too slowly (50 iterations, rel 7.84e-4);
the stencil builder takes 13.27 s/rank at E=2, so E=12 setup/null optimization is
the active next step.

LDM capacity is a hard performance requirement: each SW slave core has 256 KiB of
software-managed LDM at the default `-cache_size 0`. The library pool now defaults
to the maximum usable hardware capacity (the maximum runtime-safe pool: 225024 B (219.75 KiB) = 256 KiB minus the
64 B toolchain header, ~26.5 KiB runtime-reserved private LDM, and ~10.5 KiB
runtime headroom, checked with `ldmreport` and swld (251656 B static LDM)) rather than the earlier 96 KiB subset; kernels are expected to
partition the full pool for larger tiles, DMA segments, double buffering and
batched contraction. Any LDM layout change must keep total private LDM <= 256 KiB
and record measured occupancy. Communication uses node-local SW-MPI communicators
for same-node peers and `MPI_COMM_WORLD` for cross-node peers, with two-phase
non-blocking halo swaps; isolated halo/allreduce latency and overlap KPIs remain
to be instrumented.
SW toolchain constraints found while maximizing LDM: swgcc 7.1 truncates/corrupts
slave identifiers around 27 characters (short qsw_hsp128/qsw_hsp64 names plus a
separate qsw_hop_span.c fix this), and single CRTS DMA calls above ~32 KiB fail
on large tiles (all DMA now goes through bounded <=32 KiB chunked helpers). The
L24 E=2 tagged-builder stencil time dropped from 13.27 s to 5.06 s per rank
(fill 0.32, apply 1.04, contract 0.97, demux 2.54 s) and Clover setup from
5.23 s to 3.46 s with the 225024 B LDM pool.

On the L24 6-rank production lattice the tagged 33-run Galerkin builder with the
225024 B LDM pool now takes 2.47 s/rank at E=2 (tag 0.27, fill 0.32, apply 1.07,
contract 0.53, slave demux 0.11 s; old 13.27 s) and 10.06-10.13 s/rank at E=8
(fill 1.29, apply 4.25, contract 3.55, demux 0.53 s; old 31.36 s). The wide
two-level MG FGMRES stage profiler (`PYQSW_MG_FGMRES_PROF=1`) on L24 E=8 with
`nu_post=0` measures per 20 outer iterations: pre-smooth 0.50 s, restrict 0.11 s,
coarse BiCGStab 3.09 s, prolong 0.28 s, Arnoldi matvec 0.44 s and orthogonalisation
0.24 s (coarse ~63% of solve; solve 4.98 s versus 5.65 s before skipping the
redundant residual matvec, identical residual 1.167e-2). The coarse wide kernel
was rewritten to stream whole z-lines with one strided DMA row call per stencil
slot (about 12x fewer DMA calls; small-lattice correctness c128 4.7e-16 /
c64 1.0e-7), but L24 E=8 coarse time only dropped from 3.27 s to 3.09 s: the
inner 33-point matrix-vector product was still promoted to scalar double
(`qsw_acc`) on the slave cores, so native-Type/SIMD compute is the dominant next
optimization rather than DMA call count. Multi-RHS and mixed precision remain
active priorities: `applyCloverBistabCgMultiRhsQsw` currently loops over RHS
sequentially with no shared gauge/Clover loads; the task book now tracks fused
batch LDM dslash/Clover kernels, a lockstep/block multi-RHS BiCGStab driver,
mixed multi-RHS c64/c128 refinement and batched MG kernels (M1-M8).

L24 mixed-precision profiling (Job 11889067, 6 ranks, 754 total c64 iterations,
solve 29.42 s, true residual 2.613e-9) splits the c64 BiCGStab time into Wilson
dslash 63-64% (23.4 ms/iteration), compact Clover apply 23-24% (8.7 ms/iteration)
and vector/dot/spawn overhead 13%.  The hop-span kernel assembly contains only
scalar fmuls/fmuld instructions (no SIMD vector instructions) even with explicit
-ftree-vectorize; the SW slave `floatv8` types and `simd_load/store/set_floatv8`
from shared_include/simd.h are available.  Multi-RHS batch Clover apply, batch
vec/dot, lockstep c64 BiCGStab, mixed multi-RHS and batch c64 phase1/phase2
dslash (with batched MPI halo exchange) are implemented and validated on a
small lattice (3 RHS, iterations 9, relative residuals ~1e-10) and L24 2-RHS
(2.68e-9 / 1.16e-9), but L24 solve 68.61 s for 2 RHS (34.3 s/source) is only
3.8% faster than the serial-dslash variant and still slower than single-source
mixed 29.93 s, because per-RHS scalar compute/DMA dominates.  The next active
step is explicit floatv8 SoA multi-RHS SIMD kernels (8 RHS lanes) for dslash,
Clover apply and vector/dot operations.

An explicit spatial-SoA floatv8 mixed-precision path was implemented and A/B tested:
vectors use separate real/imag planes, gauge and compact Clover inverses use
SoA planes, and `qsw_hsp64_soa` processes 8 spatial sites per floatv8 (assembly
contains vlds/vsts/vmuls/vadds/vsubs).  It is numerically correct on an 8^3x16
SU(3) test (mixed_simd true residual 3.415e-10; dslash 1.97e-9 vs legacy,
Clover bit-identical, dot bit-identical) and on L24 6 ranks (755 iterations,
true residual 2.841e-9).  However L24 solve takes 40.888 s versus 29.420 s for
the legacy c64 mixed path: per-round dslash (5.62 s vs 5.72 s) and Clover
(2.19 s vs 2.12 s) are unchanged because these kernels are limited by strided
DMA traffic (loading 9 SoA gauge rows adds traffic, offsetting SIMD compute),
and the scalar SoA vec/dot kernels are ~4x slower (19.3 vs 4.98 ms/iteration).
The SoA SIMD path is therefore opt-in via `PYQSW_CLOVER_SIMD=1` and the legacy
path remains default.  MR smoothing of MG null vectors (`PYQSW_MG_NULL_SMOOTH`,
10 steps, 1.86 s) was also tested, but did not change the L24 E8 20-iteration
MG residual (1.286e-2); it remains opt-in.  Next directions are reducing
memory traffic via RHS-lane v8 sharing of gauge/Clover matrices across sources
and/or improving iteration count.

Using more core groups is now supported and validated for L24 production: a
single SW compute node has 6 core groups (`/proc/cpuinfo cpus active=6`), so
12 core groups use two nodes with 6 MPE tasks each (`bsub -N 2 -np 6 -cgsp 64`,
grid `(6,1,1,2)`, local `(4,24,24,32)`).  On L24 production mixed precision
(Job 11892578) the 12-core-group run reaches solve 18.303 s (versus 29.420 s
on one node / 6 core groups, 1.61x), total 30.693 s, true relative residual
3.105e-9, 771 iterations; load 5.385 s, Stout 3.619 s (cross-node x-halo
overhead), Clover 2.191 s.  The c64 rounds break down as 245 it / 5.478 s
(dslash 3.727 s, Clover 1.118 s, other 0.636 s) and 526 it / 11.709 s
(dslash 8.00 s, Clover 2.40 s, other 1.30 s).  L24 benchmark evidence should
record both 6-core-group and 12-core-group results.

RHS-lane `qsw_v8` multi-RHS kernels were implemented as an opt-in
(`PYQSW_MRHS_V8=1`): 8 RHS packed in floatv8 lanes with shared gauge/Clover
loads, site-major Clover apply, dslash phase1/phase2, and vec/dot kernels.
A small 3-RHS lattice test passes (relative residuals 7.6e-11/3.8e-11/1.2e-10,
maxdiff 7.46e-10).  On L24 with 12 core groups (2 nodes x 6, grid (6,1,1,2)),
profiling for 2 iterations shows per-batch-call total 1.081 s: prepare 0.137,
reconstruct 0.123, dslash 0.287, Clover 0.024, vec/dot 0.510.  Clover apply is
about 3x faster per RHS thanks to matrix sharing, but dslash source spinor and
MPI halo traffic scale with the 8 RHS (plus very slow scalar-double vec/dot
kernels), so batch8 is far slower than the single-source 12-core-group mixed
solve (18.303 s).  The v8 path therefore stays opt-in; the default path remains
the 12-core-group single-source mixed solver.  Next work must reduce
halo/source traffic (e.g. node partitioning along time), fuse/SIMD vec/dot, or
reduce iteration count via proper low-mode/multilevel MG.

Scaling further to 24 core groups (4 nodes x 6 MPE, `bsub -N 4 -np 6 -cgsp 64`,
L24 grid `(3,1,1,8)`, local `(8,24,24,8)`, Ht=4) also works: Job 11895282
reaches solve 12.372 s, total 19.602 s, true relative residual 2.525e-9,
767 iterations; load 4.206 s, Stout 1.365 s, Clover 1.046 s.  Relative to
6 core groups on one node (solve 29.420 s) this is 2.38x; relative to 12 core
groups (solve 18.303 s) it is 1.48x.  Time-dimension splitting (8 ranks in t)
reduces the per-rank spatial face and halo volume while staying within LDM
Clover/dslash caps, making higher core-group counts attractive for L24.

For 24 core groups, topology matters: `(6,1,1,4)` (local `(4,24,24,16)`)
improves solve to **10.886 s** / total **18.884 s** (Job 11895721, residual
2.816e-9, 758 it), 12% faster than `(3,1,1,8)` because x neighbours stay on
the same node while the cross-node t face halves.  In contrast `(3,2,1,4)`
(Job 11895616) is slow (34.710 s solve) because `Gy>1` breaks the fast
phase-1 dispatch condition (`grid[1]==grid[2]==1`), falling back to the full
scalar `dslash_c64` sweep; supporting y/z halo faces in phase 1 is required
before using such grids.

Profiling `spawn_dslash` on L24 24 core groups `(6,1,1,4)` (Job 11896528,
round 1: 243 iterations, 974 spawns) splits the dslash time into phase 1
0.444 s, MPI halo exchange 0.311 s and phase 2 1.547 s (per spawn 0.456 ms,
0.319 ms and 1.588 ms; phase 2 is 67%).  Phase 2 moves about 21 MB of
gauge/source plus 1.8 MB output per spawn per rank (~13.4 GB/s, 56% of the
single-core-group strided DMA peak of 23.89 GB/s), so it is DMA-bandwidth
bound rather than compute bound, consistent with the earlier spatial-SoA SIMD
hop showing no gain.

A load-balancing A/B test on `(6,1,1,4)` (Job 11897214) split the phase-1 x
face into 64 small chunks (span 72) and the phase-2 tile into 96-site
tiles (192 tiles, 3 per slave): solve regressed to 13.417 s (23% slower
than 10.886 s).  Per spawn, phase 1 rose 0.456→1.20 ms while phase 2 rose
1.588→1.644 ms and MPI stayed 0.32 ms.  On SW, many small concurrent DMAs
cost more in call/contention overhead than the load-balance gain, so both
changes were reverted; the original `(6,1,1,4)` layout remains the best
24-core-group result at 10.886 s solve.

For the 96-row/64-slave imbalance, a hybrid tiling keeps two tiles per slave
by assigning one full-z row (192 sites) plus one half-row segment (96 sites)
of the remaining rows: Job 11897948 on `(6,1,1,4)` improves solve from
10.886 s to **10.571 s** (total 18.726 s, residual 2.816e-9, 758 it), with
phase-2 per spawn 1.588→1.470 ms while phase 1 and MPI stay at 0.45/0.32 ms.

A fourth LDM buffer (`ldm_own`) keeps each tile's own source once per spawn
and reuses it across z and time hops (only Ht boundary slices still come
from global memory); Job 11898648 on `(6,1,1,4)` reaches solve **10.263 s**
(total 18.123 s, residual 2.816e-9, 758 it), with phase-2 per spawn
1.470→1.378 ms.  Best 24-core-group sequence: 12.372 (`(3,1,1,8)`) → 10.886
(`(6,1,1,4)`) → 10.571 (hybrid tiling) → 10.263 s (own-source reuse).

Scaling to 48 core groups (8 nodes x 6 MPE, grid `(6,1,1,8)`, local
`(4,24,24,8)`, Ht4, Job 11898802) reaches solve **7.484 s** / total **14.406 s**
(residual 2.855e-9, 766 it), 1.37x over 24 core groups rather than 2x:
phase 2 per spawn drops to 0.923 ms and Clover to 0.29 ms, but phase 1 stays
0.429 ms because the x-face tile uses a fixed 768-site span, so per-slave
hop work does not shrink with more ranks; MPI is 0.223 ms per spawn.

Capping the phase-1 x-face span at 256 sites (24.6 KB per strided DMA)
reduces per-slave hop work as core groups grow: on 48 core groups
(Job 11899120) phase 1 drops 0.900→0.643 s and solve 7.484→**7.081 s**
(residual 2.855e-9, 766 it).

Mixed-precision tolerance tuning on 24 core groups `(6,1,1,4)` with cap-256
phase 1: `CORR_ATOL=1.5e-5` gives solve 9.627 s / 738 it / residual 2.831e-9
(Job 11899222) and `CORR_ATOL=5e-5` gives 9.116 s / 690 it / 3.504e-9
(Job 11899329, still below the 5e-9 production tolerance).  The default stays
1e-5 to keep fail-closed margin; `3e-5`–`5e-5` can be selected via env.

An async-DMA batch gather for the phase-1 time face (12/18 strided
`CRTS_dma_iget_stride` requests plus one wait) gave p1 0.647 s vs 0.643 s
synchronous (Job 11899647), so small per-slave strided gathers are not wait
latency limited; the change was reverted.

Current best L24 production mixed single-source results (5e-9 fail-closed):
24 core groups `(6,1,1,4)` solve 10.263 s default corr_atol / 9.116 s with
`CORR_ATOL=5e-5`; 48 core groups `(6,1,1,8)` on 8 nodes solve **7.081 s**
(total 14.45 s, Job 11899120) with cap-256 phase 1, hybrid balanced tiling,
own-source LDM reuse and default corr_atol.  The L24 gate (about 3.23 s solve)
is still open; next levers are real low-mode/multilevel MG (to cut the ~700
iterations), further p2 traffic reduction, and avoiding compute-heavy scaling
beyond 8 nodes unless budget allows.

Best L24 production mixed result: 48 core groups `(6,1,1,8)` with
`CORR_ATOL=5e-5` (Job 11900138) reaches solve **6.450 s** / total **11.879 s**
/ relative residual **3.589e-9** (<5e-9) / 693 iterations; round 2 is 451 it /
3.662 s with dslash 2.629 s (p1 0.550, MPI 0.413, p2 1.663), Clover 0.518 s
and other 0.515 s.  This is 8.9% faster than default corr_atol (7.081 s) and
4.56x faster than the single-node 6-core-group 29.420 s; the ~3.23 s gate is
still about 2x away.

A register-tiled column sweep in the c64 site-major Clover apply (each
6x6 block loads each source component once and accumulates six output rows
in the same summation order) cuts `msym_clover` from 0.518 to 0.468 s (-9.7%)
in round 2 of 48 core groups + `CORR_ATOL=5e-5` (Job 11900710), with identical
residual 3.589e-9 and 693 iterations; the overall solve is 6.486 s (noise
around 6.45 s).

Two-source robustness at 48 core groups + `CORR_ATOL=5e-5` (Job 11901861):
solve 12.912 s (6.456 s/source), iterations 670-693, max residual 3.589e-9,
total 19.433 s; extrapolated 12-source total is about 83 s, roughly 1.75x the
47.492 s gate (full 12-source job not run to conserve compute quota).

Scaling further to 96 core groups (16 nodes x 6 MPE, grid `(6,1,1,16)`,
Ht2, Job 11902071) saturates: solve **5.995 s** / total **10.070 s**
(residual 3.351e-9, 683 it), only 7.6% faster than 48 core groups (6.450 s).
Round 2 (439 it, 2.806 s) gives dslash 2.054 s (p1 0.549, MPI 0.288, p2
1.214), Clover 0.267 s and other 0.484 s: phase 1 and vector/collective
latency stay flat while p2 drops only 27%.  48 core groups on 8 nodes is the
best efficiency point; closing the gate needs algorithmic (MG/iteration)
reduction rather than more ranks.

BiCGStab's two per-iteration `vec2_dot` norm reductions can be
periodized with `PYQSW_NORM_CHECK=8` (Job 11902581): other drops
0.515→0.489 s and round 2 3.600→3.553 s, solve 6.410 s / 696 it /
residual 3.129e-9; effect is only 1-2% and changes the stopping iteration,
so the default remains 1 with the env knob opt-in.

A two-level Clover MG convergence check with E=8 random block-orthonormal null
vectors (Job 11902970, one node/6 ranks) reaches only dirac_rel 2.42e-3 after
80 FGMRES iterations (solve 18.88 s; stencil 11.8 s; coarse stage 12.14 s =
64%), versus 1.17e-2 at 20 iterations.  Extrapolating needs ~400 iterations
for 1e-9, so the current random-null MG is not competitive; production MG
requires real low-mode null vectors (inverse iteration / larger E / multilevel)
and a faster coarse operator.

Fusing the c64 site-major Clover apply into the dslash phase-2 tile kernel
(eliminating all four per-iteration Clover spawns and the intermediate vector
write/read, with the same summation order) improves 48 core-group + corr5
solve from 6.486 to **6.248 s** (Job 11903742; residual 3.589e-9 / 693 it
unchanged).  Round 2 drops 3.600→3.484 s; `msym_clover` 0.464→0 and phase 2
1.662→2.015 s including the fused multiply.

The fused dslash+Clover path also validates on 24 core groups (span_cap 192,
LDM usage 198,144 B of 225,024 B; Job 11903946): solve 8.511 s vs 9.116 s
(-6.6%), residual 3.504e-9 / 690 it unchanged.

Combining fused dslash+Clover with the opt-in `PYQSW_NORM_CHECK=8` gives solve
**6.208 s** / total 12.220 s / residual 3.129e-9 / 696 it (Job 11904121;
round 2 448 it / 3.424 s), slightly better than the default-check fused
6.248 s while remaining fail-closed; the default stays `check_every=1`.

Precomputing the phase-1 high-time gauge slice cache `[2][9][Ft]` c64 in the
mixed cache replaces six strided gathers plus gauge reconstruction per time
chunk with one 9-row DMA: Job 11906597 reaches solve **6.095 s** / round 2
3.368 s with p1 0.548→0.484 s and phase 2 2.015→1.970 s, residual 3.589e-9 /
693 it unchanged.

Combining the time-gauge cache with fused dslash+Clover and opt-in
`PYQSW_NORM_CHECK=8` (Job 11906806) reaches solve **6.014 s** / total 12.677 s
/ residual 3.129e-9 / 696 it; round 2 is 3.317 s (p1 0.487, MPI 0.390,
p2 1.958, other 0.480).

The time-gauge cache also validates at 24 core groups (Ht8, Ft2304, span192;
Job 11906976): solve 8.375 s vs 8.511 s (-1.6%), residual 3.504e-9 / 690 it
identical.

The opt-in `PYQSW_MRHS_V8` multi-RHS vec/dot kernels were vectorized with
floatv8 (8 RHS lanes, 32-element float blocks converted to double): small
SU(3) Job 11907761 matches legacy to rel diff 6.66e-12; L24 24-core-group
2-iteration profile (Job 11907907) still shows vecdot dominant
(total 0.348 s/2 it: dslash 0.072, clover 0.011, vecdot 0.133), so batch8
remains slower per RHS than the fused single-source path and stays opt-in.

Actual 12-source L24 production run (Job 11909032, 48 core groups
`(6,1,1,8)`, fused+TGC, `CORR_ATOL=5e-5`): solve **78.533 s** (6.544 s per
source), total **84.990 s** (load 3.270 / stout 1.187 / clover 1.697 s),
max residual **4.461e-9** (<5e-9 all 12 sources, fail-closed pass), iterations
638-1073.  Against the 47.492 s 12-source gate this is **1.79x**.

Adding `-funroll-loops` to the slave compile flags (Job 11909852) gives solve
6.088 s / round 2 3.355 s with `other` 0.513→0.482 s and identical residual
3.589e-9 / 693 it; the option is retained.

**Porting and verification policy (2026-12-25 19:00 user directive):** the
project is a function-by-function port of `PyQCU` (`cuda-qcu`, with
`kupl-qcu`/`torch-qcu` as L8 numerical stand-ins) and `PyQCD` (especially
`pyqcd.einsum`).  Each API/kernel must be validated numerically against the
reference at L8 geometry (layouts, dtypes, boundary phases, single/multi-rank;
max/relative differences, true residual, iterations) before judging algorithm
or performance.  Previous L24 MG observations used random block-orthonormal
null vectors (`nv_iters=0`) and a first inverse-iteration E4/nv_iters=1 test
(Job 11918797: 20 it, `dirac_rel 1.737e-2`) — neither is equivalent to the
CUDA-qcu MG algorithm/configuration.  MG is therefore under a component-by-
component L8 audit (null builder, CGS2, restrict/prolong, tagged 33-point
stencil, wide coarse dslash, coarse Krylov, fine MATPC, MR smoother,
V-cycle/FGMRES) against torch/kupl references, with SW performance work
following after numerical parity.  Already-validated SW optimizations
(fused dslash+Clover, TGC, corr5; 12-source total 84.990 s) remain in place.

**L8 differential audit results and MG fixes (2026-12-25 19:00–20:45):**
L8 comparisons now pass for c64/c128 `local_orthogonalize`/`restrict`/`prolong`
(Jobs 11919377/11919927), base and wide 33-point coarse dslash
(11920090/11919622), coarse BiCGStab (11920312), null builder + tagged
33-point stencil against exact Galerkin `P^H S P` on single rank and 4-rank
X+T-split MPI (11920835/11924346; c64 ~4e-7, c128 1.05e-12), full two-level
wide FGMRES c64/c128 (11921320/11921498), physical prolong/restrict
(11922699), and L8 production-parameter convergence (11921577: BiCG 8 it,
MG 4 it).  Local PyQCD/PyQSW einsum parity passes 278/278 checks.  Key fixes
found during the audit: (i) leftover screen environment variables such as
`PYQSW_MG_NULL_SMOOTH=10` silently altered the tagged builder and were cleaned;
(ii) the null builder now overrides the inner solver atol with `nv_tol` and
restores it like CUDA; (iii) wide MG FGMRES now applies the same unpreconditioned
odd Schur operator `S` and prepared RHS as CUDA Legacy-MG (`fine_dslash_op` /
`setup_b__o`), removing a MATPC/S mismatch with the Galerkin stencil;
(iv) local CGS2 orthonormalization now streams one column through LDM (matching
CUDA shared-memory strategy), removing the `(E+1)*K` LDM limit; and (v) tagged
contract/demux accept E>16 with column-streamed demux RHS (LDM ~35 KB), enabling
the CUDA `best_mg` E=20 / 4^4-block configuration.  A local C harness verifies
the streaming CGS2 kernel (c128 Gram maxerr 1.332e-15, in-place identical).
Remote L8 E20 and L24 re-tests remain pending because both SW screen SSH
sessions were reset at 20:12 and require re-login.

**Core-operator L8 parity and null-builder relaxation (2026-12-25 21:20):**
Against `pyqcu.torch` references at L8 4³×8 (analytic SU(3) gauge, c64/c128),
SW Wilson hopping (anti-periodic T), 3D Laplacian, Stout (`dir_ignore=4/3`,
QUDA staple convention), and Clover make/inverse all match (Job 11929648; c64
relative differences ≤~1e-8, c128 matches to printed precision).  The null-
vector builder now matches CUDA semantics for inner-solve non-convergence: a
`g_mg_null_relax` flag is enabled only inside `applyMultigridBuildNullVectorsQsw`
so the approximate iterate after `max_iter` is used instead of aborting on a
small residual miss; standalone Clover BiCGStab calls remain fail-closed.

**Wide-MG S-matvec optimization and mixed fine64/c128 path (2026-12-25
22:00–22:20):** c64 wide-MG packs dense block-diagonal Clover matrices into
site-major compact2 form (`pack_clover_sm_c64`/`mixed_pack_inverse_sm`), caches
them plus TGC time-gauge slices in `QswWideMgCache`, and uses fused dslash+Clover
mode1/mode2 where LDM capacity permits (otherwise compact2 separate applies).
On L24 6CG the cached S matvec dropped ~22.9→17.1 ms (-21.5%; mu0_20 10-outer
solve 5.925→4.653 s; first-call packing ~4.1 s amortized by the cache).  An
opt-in `PYQSW_MG_FINE64=1` mixed path keeps the outer FGMRES/Arnoldi/restart on
c128 S while running the V-cycle on a cached c64 mirror (cast gauge, compact2
Clover/TGC, c64 MR smoothing, transfer, coarse BiCGStab via a local `p64`
params copy, cast back); callers pass c128 gauge/Clover with c64 null/stencil
assets.  L8 mixed validation passed (Job 11934314, 1 iteration, true rel
1.244e-7).  On L24 6CG E4/4^4-block mixed MG reaches 6.006e-4 at 10 iterations
(6.716 s incl first pack) and 1.787e-5 at 25 iterations (13.075 s); the c64
post-smoothing accounts for most of the cost, and convergence is similar to
the homogeneous c64 path (~58 outer iterations to 5e-9 extrapolated).

**Multi-RHS floatv8 wide MG and batch coarse solver (2026-12-25 23:00–2026-12-26 00:48):**
The wide-MG path now exposes `applyCloverWideMgFgmresBatchQsw` (Python
`pyqsw.qsw.applyCloverWideMgFgmresBatchQsw`): `full_out_batch`/`full_rhs_batch`
use `[n_rhs][2][e*half_sites]` complex128; per-RHS `iterations`/`converged`/
`final_true_residual` arrays are returned.  For `n_rhs <= 8` the fine64 mirror
runs on 8-RHS `qsw_v8` floatv8 lanes (`PYQSW_MG_NO_V8` disables): two v8 dslash
phase1/2 passes, site-major Clover mode0/mode1 applies, `v8_dot2_op` and
`v8_vec_op` for MR smoothing, with `qsw_simd_v8_ldm.h` phase2 hybrid row tiling
(for X*Y=96: 64 full-z + 64 half-z segments, 1.5 rows/slave).  `PYQSW_V8_FUSE=1`
optionally fuses Clover into the v8 phase2 kernel (mode1 `C*dslash`, mode3
`C*src - kappa^2*dslash`); A/B showed the separate balanced v8 Clover kernel is
faster, so fusion defaults off.  The coarse 33-point solve is batched by
`applyMultigridACoarseSolveBatchQsw`: each matvec does one `MPI_Allgather` of
the B local coarse vectors and evaluates the local Galerkin rows against the
replicated global neighbor field on the host, sharing stencil coefficients over
RHS; lockstep BiCGStab uses 3 batched allreduces per iteration and fixed
`max_iter` steps (CUDA min_iters=8 contract).  On L24 48CG (grid 6,1,1,8, real
LIME gauge, E4/block4/nv3/post20, cached setup `_g6118`) 8 sources converge in
60-62 outer iterations to true rel 2.783e-9..5.321e-9 with solve 29.709 s,
per-source 3.714 s (2.02x over single-source 7.493 s); profile: pre 1.574,
restrict+coarse+prolong 5.007, pack+add 0.990, post 16.076, outer mat 3.899,
ortho 1.042 s.  L8 validation matches the single-source solve to 8.1e-8 max
difference (float op order).  Negative results recorded: prefetching v8 lane
unpack with r-inner loops regressed cast/unpack; fusing Clover into v8 dslash
was slower even with hybrid balance; null-builder unpreconditioned odd-Schur
fused helper is correct but slightly slower than the M_sym scalar path.
Remaining gate gap: per-source 3.714 s vs 3.231 s and 12-source total 47.492 s
(still needs two v8 groups for 12 lanes plus setup/null compression).

**v8 phase breakdown and fused MR update (2026-12-26 01:06):** On 48CG B=8, 62 outer iterations (2604 v8 dslash/Clover calls) spend v8p1 1.716 s (11%), v8mpi 4.364 s (27%), v8p2 5.738 s (35%), v8clov 1.723 s (11%), and dot/vec/other 2.339 s (15%) inside post 15.880 s. A fused `qsw_v8_mr_update_slave` updates x and r in one spawn but only saves ~0.2 s, confirming the v8 post cost is dominated by MPI halo exchange and phase2 memory/compute rather than spawn overhead. Best B=8: solve 29.676 s, per-source 3.709 s, total 44.437 s; L8 maxdiff 8.121e-8.

**v8 full-z own-source reuse (2026-12-26 01:18):** For full-z tiles in `dslash_v8_p2_c64`, the own source tile is loaded once into LDM and reused across z-forward, z-backward, time-forward and time-backward hops (generic path keeps half-z tiles separate), removing two tile source reads (~17% v8 source traffic). On 48CG B=8 (Job 11945263) v8p2 drops 5.738→5.139 s (-10.4%), post 15.880→15.287 s, solve 29.106 s, per-source 3.638 s, total 41.785 s (2.06x vs single 7.493 s); L8 validation is bitwise identical (maxdiff 8.121e-8). Remaining v8 post breakdown: v8p1 1.759, v8mpi 4.377, v8p2 5.139, v8clov 1.724, dot/vec 2.288 s; remaining gate gap per-source 3.231 s (12.6%) and 12-source total 47.492 s.

**Cached coarse neighbor offsets (2026-12-26 01:27):** `coarse_rep_matvec_c64` now caches the vol*33 neighbor offsets keyed by geometry/grid/coord/n_rhs/nranks, removing per-site div/mod and rank mapping from every coarse matvec. On 48CG B=8 (Job 11945802) restrict+coarse+prolong drops 4.991→4.418 s, solve 29.106→28.576 s, per-source 3.572 s, total 42.282 s (2.10x vs single 7.493 s); L8 remains bitwise consistent (maxdiff 8.121e-8). Remaining v8 post breakdown: v8p1 1.756, v8mpi 4.378, v8p2 5.140, v8clov 1.731, dot/vec 2.276 s; gate gap per-source 3.231 s (10.6%).

**Fused v8 Clover-output dot2 and A/B (2026-12-26 02:25):** The v8 Clover
mode-1 kernel now accumulates `<out,src>` and `<out,out>` partial sums per
lane during the final Clover application of each MR step (`QswCloverApplyArgs`
`dot_mode/dot_ab/dot_aa`, `clover_v8_apply_dot_c64`, `wide_mg_schur_v8_dot_raw`),
eliminating the separate `v8_dot2_op` spawn.  L8 validation is bitwise
consistent.  On 48CG B=8 (Jobs 11947522/11947867) iterations and true residuals
are identical; a same-binary A/B with `PYQSW_V8_DOT=0` (Job 11948409, solve
29.429 s) shows the fused path saves 0.543 s solve (post 15.366→14.877 s);
restrict+coarse+prolong moved 4.40→5.40 s across rebuilds but is identical for
both runtime paths, so it is not caused by fusion.  Section timing of the probe:
LIME load 2.955 s + compact 0.281 s + Stout 1.118 s + Clover 1.248 s + cast
0.121 s + npz cache load 0.790 s + RHS build 0.109 s = 6.62 s; the 8 c128 Dirac
residual checks take 6.482 s.

**v8 half-spinor halo compression (2026-12-26 02:35):** Using `P = gamma(dir,
sign)` with `P^2 = 2P`, its image is spanned by spinors 0 and 1 (6 complex
components/site); spinors 2/3 follow from the four direction relations
(`qsw_v8c_expand_pair`).  Phase-1 packs projected 6-row faces (`v8_project_compact`)
and phase-2 receives/expands them (`v8_expand_compact`), with
`v8_color_hop` applying the color matrix without a second projector.  All four
v8 halo buffers (x/t forward raw and backward precomputed) shrink from
`[12][face_sites]` to `[6][face_sites]`, halving MPI payload and face traffic.
Validation: 4-rank grid `(2,1,1,2)` local `(4,4,4,8)` against the pre-change
library reference (Job 11948704) gives global relative difference `3.160e-10`
with identical iterations/residuals (Job 11948998); L8 matches bitwise
(maxdiff 8.607e-8, Job 11949054).  On 48CG B=8 (Job 11949209) solve drops
29.429→25.564 s (-11.5% vs the same-binary dot-off path), per-source 3.195 s
(reaching the 3.231 s gate), total 38.607 s (including 6.48 s residual checks;
~32.1 s excluding checks and with cached MG assets).  Profile: pre 1.576,
restrict+coarse+prolong 4.576, pack+add 0.965, post 11.908, mat 3.918, ortho
1.071 s; v8p1 1.311, v8mpi 2.211 (halved), v8p2 4.888, v8clov 0.715 s.
Remaining 12-source gate: 12-lane/dual-group parallel solve, fresh null/stencil
setup compression (E4 null ~16.3 s + stencil 0.78 s when not cached), and
further post/mat/restrict/pre reductions.

**v8 batch MG restrict/prolong and host section timing (2026-12-26 02:58):**
`QswMgTransferV8Args` plus `qsw_mg_transfer_v8_slave` batch the c64 coarse
transfer across the eight v8 RHS lanes.  Restrict is one task per coarse spatial
block (36 on L24 48CG) staging the whole `12*nsp*Tf` qsw_v8 fine block
(196608 B) and per-component null slabs (8192 B) in LDM, accumulating each
component in floatv8 and converting into per-lane double accumulators; prolong
uses `(coarse block, component)` tasks (432 tasks, balanced over 64 slaves).
`applyCloverWideMgFgmresBatchQsw` now feeds `v8w` directly to v8 restrict,
unpacks/packs only the tiny coarse batches, and prolongs directly into `v8w`,
eliminating the per-outer host unpack/pack loops and 16 sequential scalar
transfer spawns; unsupported LDM shapes fall back to the scalar path.
Validation: 4-rank grid `(2,1,1,2)` Job 11950420 matches the old reference
with global relative difference 3.455e-10 and identical iterations/residuals;
L8 single-rank Job 11950703 (falls back to scalar transfer because its block
does not fit LDM) matches bitwise (maxdiff 8.607e-8).  On 48CG B=8 Job 11950515
iterations/true residuals are unchanged; solve drops 25.564→22.137 s (-13.4%),
per-source 3.195→2.767 s, total 34.912 s (including 6.48 s checks).  Profile:
pre 1.556, unpack+restrict 0.285 (`txr`), coarse solve 1.859 (`txc`),
prolong+add 0.140, post 12.128, mat 3.874, ortho 1.049 s.  The coarse solver is
now the dominant transfer cost (1984+ MPI collectives); coarse_max_iter=4
halves it to 0.949 s but increases outer 62→68 and worsens solve to 22.928 s,
so 8 coarse steps remain.  Fresh null builder A/B: nv1 null 1.56 s but outer 80
not converged; nv2 null 7.73 s → outer 70-71; nv3 with nv_tol=0.1 null 5.64 s
→ outer 70-71; keep nv3 / nv_tol=1e-2.

**Host conversion offload and coarse rho fusion (2026-12-26 03:25):** The
per-column c128 host transposes into/out of qsw_v8 (packing `v8in` and
unpacking `v8z`) are now executed on the 64-slave array by `qsw_v8_conv_slave`
(`QswV8ConvArgs`; mode 0 c128→v8, mode 1 v8→c128, modes 2/3 c64 equivalents),
2048-site LDM chunks (163840 B) with automatic DMA chunking.  L8 Job 11951881
passes (maxdiff 8.601e-8); 48CG B=8 Job 11951941 drops pre 1.266→0.232 s and
mat (including unpack) 3.770→2.769 s, giving solve 19.365 s, per-source
2.421 s, total 33.338 s (with 6.48 s checks; ~26.9 s without) and 3.10× per
RHS over the original single-source 7.493 s.  Profile: restrict 0.288, coarse
1.846, prolong 0.138, post 11.900, mat 2.769, ortho 1.049 s; new timers show
v8dot 1.020, v8mr 1.316, v8vec 0.080 s inside post.  Fusing the next rho into
the coarse BiCGStab ts/tt allreduce (rs/rt) leaves txc at 1.854 s, proving the
coarse cost is dominated by the two per-iteration replicated allgathers rather
than allreduce latency; the fusion is kept (no regression).  A 1024-site host
blocked transpose alone only saved 0.53 s because the MPE conversion is already
host-memory-bandwidth limited (~1 GB/s).

**v8 batch null builder (2026-12-26 03:33):** `null_schur_solve_round_v8_c64`
solves up to 8 null-vector columns (E≤8, Gy=Gz=1) in parallel qsw_v8 lanes
with lockstep BiCGStab using `QswV8ConvArgs` modes 2/3 for c64 pack/unpack,
shared S applies/dots and per-lane active masks derived only from globally
reduced dots (collective-safe; converged lanes frozen and zeroed).
`PYQSW_NULL_NO_V8=1` falls back to the scalar solver.  Fresh 48CG B=8
(seed42, nv3, tol 1e-2): scalar Job 11952314 null 16.168 s / stencil 0.761 s /
solve 19.260 s / per-source 2.407 s / total 49.500 s (with 6.48 s checks and
~0.75 s cache save; ~43.0 s without checks); v8 null Job 11952454 null
11.955 s (-26.1%) / stencil 0.762 s / identical iterations
`[62,60,60,62,62,62,60,62]` / true_rel 2.850e-9..5.057e-9 / solve 19.387 s /
per-source 2.423 s / total 46.021 s (~39.5 s without checks).  L8 Job 11952229
passes (maxdiff 8.606e-8).  Batch4 control Job 11952570 (cached assets): solve
16.016 s, per-source 4.004 s; 12 sources as 8+4 ≈35.4 s solve (2.95 s/source)
meets the per-source gate, but the full protocol total is still ~54.7 s vs
47.492 s; next targets are coarse neighbor exchange (replacing replicated
allgathers), algebraic rnorm in the null solver, and v8p2/time-face traffic.

**Coarse neighbor exchange, half-z reuse, streaming coarse matvec, nu_pre=1
(2026-12-26 03:45-03:55):** When the local coarse block is X=1,T=1 with
Gy=Gz=1 (the 48CG gate geometry), `coarse_nb_exchange` replaces the replicated
coarse allgather with eight point-to-point neighbor exchanges placed at the
same gather offsets; Job 11952959 is bitwise identical in iterations/residuals
and drops coarse solve 1.846→1.342 s (solve 19.022 s, per-source 2.378 s).
`coarse_rep_matvec_c64` now streams coefficients in slot→(j,e)→c→rr order with
the compact output accumulator in cache, dropping txc 1.336→1.222 s
(Job 11953553; bitwise identical result).  Half-z v8 phase2 tiles now load the
own source tile once and reuse shifted slices for internal z hops plus a
dedicated `ldm_ext` (12*Ht qsw_v8) for the boundary slices, with the time hops
reusing the same `ldm_src`; Job 11953232 is bitwise identical and v8p2 moves
4.893→4.815 s (smaller than the ~0.4 s byte-roofline estimate; v8p1 noise
offset the difference).  A `nu_pre=1` A/B (Job 11953643) reduces outer
iterations to 59 for all 8 sources and gives the current best: solve 18.382 s,
per-source 2.298 s, total 31.588 s (with 6.48 s checks; ~25.1 s without),
profile pre 0.768 (includes one pre-smooth), restrict 0.270, coarse 1.202,
prolong 0.137, post 11.270, mat 2.755, ortho 0.957 s.  `nu_pre=2` (Job
11953723) reaches 57 outer iterations but solve 18.469 s is slightly slower;
keep nu_pre=1.  Final 4-rank MPI validation Job 11953806 keeps reldiff
3.455e-10 vs old reference; final L8 Job 11953841 passes (maxdiff 8.606e-8).

**Final validation and fresh 8-source protocol (2026-12-26 04:05):** Job
11953806 (4-rank grid `(2,1,1,2)`) keeps relative difference 3.455e-10 vs the
old reference; Job 11953841 (L8) passes (maxdiff 8.606e-8).  `nu_pre=2`
(Job 11953723) reaches 57 outer iterations but solve 18.469 s is slightly worse
than `nu_pre=1` (18.382 s cached Job 11953643); keep `nu_pre=1`.  Fresh full
protocol 8 sources Job 11953875 (no cache, nu_pre=1, seed42, nv3, tol1e-2):
null 11.712 s (algebraic rnorm saved 0.243 s), stencil 0.770 s, probe cache
save ~1.17 s, solve 18.743 s, per-source 2.343 s, total 46.184 s including
6.48 s checks and the 1.17 s save; production-equivalent fresh 8-source total
is ~38.535 s.  Per-source gate (2.298-2.343 s ≤ 3.231 s) is met with ~27-29%
margin; 12 sources as 8+4 estimate full total ~53.0 s vs 47.492 s (gap ~5.5 s,
dominated by two 8-lane batches and null setup).

**Time-face checkerboard packing and L24 12-source gate (2026-12-26 04:35):**
For even Z the v8 time halo buffers now carry only the checkerboard subset
needed by each direction: `send_fwd[3]` keeps b==1 sites (t2=0 source for the
receiver's forward hop) and `send_bwd[3]` keeps b==0 sites (precomputed
backward contribution), halving time-face buffer bytes and MPI payloads; p1
packs per (x,y) row at stride 2*Ht with `v8_project_compact`, and p2 indexes the
compact face by `((x*Y+y)*Z/2)+((z-par)/2)`.  Odd Z keeps the full path.
Validation: 4-rank grid `(2,1,1,2)` Gt=2 Job 11955123 matches the old
reference (reldiff 3.455e-10, identical iterations/residuals); 48CG cached
Job 11955185 is bitwise identical with solve 19.839→18.656 s (v8p1
1.666→1.218, v8mpi 2.576→2.059, post 13.491→12.491); batch4 Job 11955271
drops 17.473→16.324 s.  Parameter sweeps: nu_pre=1/nu_post=28 is best
(cached Job 11954272 solve 17.572 s, 45 outer); fresh null with nv_tol=0.1
costs 4.589 s vs 11.712 s; E8 (Job 11954668) cuts outer to 40-41 but raises
coarse to 3.247 s (E^2×4 host matvec), slightly worse overall than E4.
**L24 12-source fresh full-protocol gate run (Job 11955629)** (no cache,
MG_CACHE_SAVE=0, MG_BATCH_SIZES=8,4, E4/block4/nv3/nv_tol=0.1, nu_pre=1,
nu_post=28, seed42, 48CG): null 4.337 s, stencil 0.778 s, 12/12 converged
its=[50,50,50,51,50,50,50,51,50,50,50,50], true_rel 1.493e-9..4.960e-9;
solve_total 34.667 s, per_src 2.889 s ≤ 3.231 s; 12 c128 Dirac residual
checks 10.145 s separately; raw total 56.577 s incl. checks;
prod_total_s=46.433 s ≤ 47.492 s (margin 1.06 s).  A second run with probe
cache save (Job 11955445) gives prod 47.807 s including 0.678 s save
(~47.13 s without), consistent.  Both per-source and 12-source total L24
gates are therefore met, so the L32/L48 freeze can be lifted and production/
cross-node validation resumed.

**Post-gate tuning: FGMRES restart=20 (2026-12-26 04:45):** With the tol0.1
cache and nu_pre=1/nu_post=28, setting MG_RESTART=20 reduces outer iterations
to 48 for all sources (batch8 Job 11956154: solve 18.099 s, per-source
2.262 s; ortho 0.972→1.309 s but post 12.741→11.734 s and mat 2.296→2.148 s);
batch4 Job 11956237 drops 16.324→15.598 s.  Estimated 12-source 8+4 solve is
33.697 s (2.808 s/source) and fresh full protocol ≈45.46 s, giving ~2.0 s
margin under 47.492 s.  Recommended SW parameters: MG_RESTART=20, nu_pre=1,
nu_post=28, nv_tol=0.1, E4/block4, 48CG 8+4 two-stage.  No source changes
since stab2; next phase is resuming L32 full-core-group / L48 single-node and
cross-node validation after preparing L32/large-block v8 transfer and coarse
adaptation plus probes.

**Post-gate L32 64-core-group validation (2026-12-26 04:50):** First L32
production-scale two-stage batch-MG run Job 11956595 (real L32x64 LIME,
grid `(8,1,1,8)` = 64 ranks on 16 nodes x 4 ranks/node, local
`(4,32,32,8)`, E4/block4/nv3/tol0.1, nu_pre=1/post28/restart20, sizes 8+4,
no cache save): setup load 5.168, compact 0.493, Stout 1.821, Clover 1.214,
null 7.808, stencil 1.216, rhs 0.252 s; all 12 sources converged (batch8
its=66, batch4 its=69, true_rel 1.359e-9..5.241e-9); batch8 profile pre 1.362,
restrict 0.467, coarse 2.541, prolong 0.264, post 26.377, mat 5.008, ortho
2.739, v8p1 2.463, v8mpi 3.553, v8p2 11.784, v8clov 2.115, v8dot 2.824,
v8mr 3.909 s; solve_total 76.860 s, per-source 6.405 s, checks 12.144 s,
prod_total 96.594 s (raw with checks 108.734 s).  Versus AC9R L32 QCU mixed
batch4 (4r grid(1,1,1,4): solve 77.501 s, per-source 6.458 s, total
88.033 s), solve/per-source values are slightly better but this run uses 64
core groups on 16 nodes (4/6 per node) and its prod total is 8.56 s higher
due to MG setup (null 7.8 s + stencil 1.2 s) and outer 66 vs CUDA 45-49;
L32 full-core-group single-node (B7 nonuniform grid) remains pending;
L48 single-node B6 large-Ht Clover make/direct_out is validated (Job11959654:
clover p0/p1 ~20.4 s, sampled inverse error <=7.77e-16, direct_out 188544 B).

**Generalized coarse neighbor exchange (2026-12-26 05:00):** `coarse_nb_exchange`
no longer assumes the fixed 8 `(dx,dt)` directions or X=T=1/Gy=Gz=1; it scans
the cached `nb_off[vol*33]` table to derive the actual set of peer ranks needed
by this rank (deduplicated, ≤64) and exchanges full local coarse blocks with
self plus those peers into the same `gather[peer]` slots used by
`coarse_rep_matvec_c64`.  This covers L32 local coarse `Xc=2/Tc=2` and L48
`Xc=2/Tc=1` without replicated allgather.  Validation: 4-rank grid `(2,1,1,2)`
(local coarse Xc=2,Tc=2, previously allgather) Job 11957161 now exercises the
generalized exchange and keeps reldiff 3.455e-10 with identical
iterations/residuals; L24 48CG cached Job 11957235 is bitwise identical
(its all 48, solve 18.133 s).  L48 grid `(6,1,1,12)` = 72 ranks (12 nodes x 6
full core groups, local `(8,48,48,8)`, coarse `(2,12,12,1)`, nsp32/Tf4 v8
transfer fine_b 98 KB fits LDM, even Z=48 time-face subset, generalized
neighbor exchange) is now structurally supported; estimated ~5.1 GB/rank for
batch8 restart20 needs `share_size>=12000`, but the 72CG job was not submitted
this round to conserve quota.


**Taskbook update (2026-12-27):** active taskbook moved to
`logs/v20261227.txt` (2026-12-26 history archived in `logs/v20261226.txt`).
It carries the next optimization plans: A1 M1-M3 shared batch kernels,
A5/A6 nonuniform fused allgatherv, A2 levels>2, A4 builder perf/dedup,
quota-gated L32/L48 production, B1/B3/B5 real-process L16-scale comparisons,
B6 continuous upstream differentials, C4 einsum regression and SW utilization
KPIs.  Deprecated upstream paths (e.g. strict-MG / local-windowed strict
builder, `BatchedLocalSchur`/`build_stencil_local`) remain N/A and are not
ported.  L24 gate passed; L32 64CG and L48 single-node B6 setup validated;
L48 full MG production awaits quota.

**Legacy Clover MG old-entry alignment (2026-12-26, A2):** the old
`applyCloverMultigridQsw` / persistent preconditioner / group / multiRhs
lifecycle entries now route levels=2 through the native wide 33-point MG
engine and a true odd-Schur V-cycle instead of the fine Clover BiCGStab
fallback.  L8/L16 single-rank and 2-rank x-split c128/c64 runs match exact
Galerkin stencils, the direct wide-MG solve, an independent Clover BiCGStab
reference, and global Dirac true residuals (old-MG vs direct diff=0; Dirac
true residual 3.3e-16..1.6e-7; V-cycle vs independent reference 1.7e-16..
1.4e-7).  `verifyCloverMultigridQsw` now checks compact odd-Schur assets
first (MPI aware) and retains the historical full-time fallback; levels=1
remains the fine-only reference, while levels>2 and mixed persistent
V-cycles fail closed.

**Nonuniform batch wide-MG and batch coarse convergence fix (2026-12-27,
A5/A6):** `applyCloverWideMgFgmresBatchQsw` now runs fused wide-MG for
axis-separable nonuniform fine/coarse blocks (the sequential single-RHS
fallback was removed): fine halo faces depend only on the three non-normal
axes (shared by axis neighbors), each rank has its own divisible fine/coarse
block, and nonuniform coarse blocks default to per-RHS native
`applyMultigridACoarseSolveQsw` with tolerance stopping.  Uniform coarse blocks
keep the host replicated lockstep batch path and now stop early once every
RHS meets the relative residual tolerance (all-reduced after each BiCGStab
step; coarse_its 44 -> 6 in the measured case).  `QswCoarseNbCache` was
generalized to axis-separable variable gather offsets / peer tables and
variable-size point-to-point exchange; the host variable-offset replicated
path remains opt-in via `PYQSW_MG_COARSE_HOST_NONUNIFORM=1`.  Nonuniform B<=2
disables v8 (lane-padding overhead exceeds fusion gain).  L16 6-rank
grid(2,1,1,3): B2 fused **0.698 s vs sequential 0.771 s (1.10x)**, B8 fused
**1.898 s vs sequential 3.086 s (1.626x)**, true_rel 3.541e-14/3.552e-14
finite; uniform L8 single-rank/2-rank MRHS regressions PASS
(Jobs12028670/12028790).  Details in `logs/v20261227060900.txt`.

**Batched S application in tagged builder (2026-12-27, A4):**
`applyMultigridBuildStencilTaggedQsw` now, when both compact block-diagonal
Clover inverses are packed row-major [72][half_sites], applies the 33xE S
applications in chunks of `apply_chunk` run vectors (default 4; override with
`PYQSW_MG_TAGGED_APPLY_BATCH=1..16`, 1 disables) through batch c64/c128
dslash and compact3 batch Clover kernels, sharing gauge/Clover LDM/DMA loads
and writing directly into `schur_batch`; dense Clover, null smoothing, or
chunk<=1 falls back to the four per-run kernels.  Extra buffers cost
`3*chunk*vbytes`; approximate per-rank peak is
`(3+batch+3*chunk)*vbytes + 33*lvol*csize + 33*E*E*lvol*csize +
33*gvol*csize + 2*72*half_sites*csize` (packed compact; no extra dense
allocation).  Measured L16 6-rank nonuniform E4 stencil **0.932-0.939 ->
0.800-0.807 s (-14.5%)**, uniform L8 2-rank **0.212 -> 0.151 s (-28.8%)**,
L8 c128 single-rank **0.323 -> 0.271 s (-16.1%)**, with bit-identical
Galerkin/true_rel vs baseline; chunk8 is neutral (double buffers), so default
stays 4.  See `logs/v20261227064200.txt`.

**SWPyTorch compatibility fixes and B3 real build_stencil PASS (2026-12-27):**
`LegacyMultigrid` default `kappa/u_0` tensors in `pyqsw/qsw/torch_backend.py`
now construct inside `__init__` instead of as signature defaults, avoiding an
8GB cross malloc error at import under SWPyTorch; `apply_stencil_torch` /
`_stencil_matvec_batch_torch` `out += torch.einsum` additions were changed to
functional `out = out + ...` to avoid the SWPyTorch complex `__iadd__`
dispatch failure.  Real 2-MPE SWPyTorch (wrapper sourcing setenv inside the
job) `build_stencil_torch`/`build_stencil_mt_torch`: MT_FAST/MT_SLOW/MT_BATCH
maxdiff0, Galerkin rel2.436953e-7, identical rank stencil SHA, PASS
(Job12032626).  See `logs/v20261227074200.txt`.

**Builder contract batch 33 (2026-12-27, A4):** `PYQSW_MG_CONTRACT_BATCH`
default rises 12 -> 33 (slave runs cap 33), contracting all 33 shifts in one
call so each probe reloads null vectors once instead of three times;
`schur_batch` grows to 33*vbytes (about +149MB/rank for L24 6-rank E8;
env can lower it).  L16 6-rank nonuniform contract 0.208 -> 0.179-0.180 s
(-13.6%), stencil 0.800-0.806 -> 0.780-0.790 s; L8 2-rank stencil 0.151 ->
0.146 s; c128 contract 0.068 -> 0.057 s; all numerics bit-identical;
production library 1579946 B sha `57025ba4…29dcc`.  See
`logs/v20261227084700.txt`.

**Arbitrary n_rhs and rhs_tile tiling for multi-RHS (2026-12-27, 4.E-2):**
`applyCloverBistabCgMultiRhsQsw` plain c64/c128 shared batch paths now accept
arbitrary `n_rhs`: lockstep tiles of at most `rhs_tile` RHS (when positive and
smaller than `n_rhs`, otherwise `n_rhs`, always capped at 16) with the
block-diagonal inverse packed once per call and a persistent per-tile
workspace; `clover_mrhs_c64_solve`/`clover_mrhs_c128_solve` take a global
planar stride and read/write `[2][n_rhs]` directly without chunk copies, while
each tile keeps the fail-closed full-operator true-residual check and writes
global `iterations_out`/`relative_out`.  Mixed c128 (`PYQSW_CLOVER_MIXED=1`)
lifts the `n_rhs<=16` cap and keeps `rhs_tile` tiling (default 4, cap 8) with
the persistent `mws_*` workspace.  L8 single-rank B=20, L8 2-rank
grid(2,1,1,1) and 4-rank grid(2,2,1,1) B=18, and L16 single-rank B=20 all match
generic serial solves with maxdiff0, identical iteration counts and passing
true residuals (Jobs12037444/12037572/12037616/12037651); production library
1579956 B sha `62cb57ab…`.  See `logs/v20261227095353.txt`.

**Arbitrary n_rhs and rhs_tile tiling for Legacy-MG / wide-MG multi-RHS
(2026-12-27, 4.E-2 follow-up):** `applyCloverMultigridMultiRhsQsw` mixed_coarse
now accepts arbitrary `n_rhs`, packing planar `[2][B]` tiles of at most
`rhs_tile` (cap 16) into `[B][2]` calls to `applyCloverWideMgFgmresBatchQsw`,
checking per-tile FGMRES convergence/true residuals and writing global
`iterations`/`relative`, with scratch sized to the current tile only.  Direct
`applyCloverWideMgFgmresBatchQsw` keeps the original single-tile kernel for
`n_rhs<=16` and adds a public tiling wrapper for `n_rhs>16` (default tile 4,
`PYQSW_MG_MRHS_TILE`, cap 16, reporting peak per-tile `allocated_bytes`).
L8 single-rank E4 mixed B=18 (Legacy tile0/8/1 = 1.72/1.08/2.93 s; direct
batch default/env8 = 1.30/1.05 s; vs_single≈2.1e-14, true_rel≈1.7e-14,
maxdiff0) and L16 single-rank B=17 (Legacy tile8/4 = 41.74/39.41 s; direct
batch default/env8 = 38.87/37.68 s; same numerics) pass; L16 single-rank batch
is ~1.8-2x slower than the 21.16 s single-source reference, recorded for later
optimization.  Production library 1588202 B sha `367ce02d…`.  See
`logs/v20261227101700.txt`.

**High-level multi-RHS facade `pyqsw.qsw.mrhs` (2026-12-27, 4.E-1/4.E-4):**
New `pyqsw/qsw/mrhs.py` exported as callable `mrhs`/`MRHS`/`dirac_mrhs` from
`pyqsw.qsw` (`from pyqsw.qsw import mrhs` or `from pyqsw.qsw.mrhs import MRHS`)
implements the give/init/run/end lifecycle.  `give` strictly validates the
rank-local output/input lists, gauge `[3,3,4,X,Y,Z,T]`, whole lattice/grid,
`mrhs_batch`, dtype/contiguity, solver/levels/dof/mg_grid/thresholds/boundary
phase, and stores the caller's list references without copying; `run` rereads
the current attributes and writes outputs in place without modifying inputs;
`end` releases solver resources without clearing caller objects.
`mrhs_batch=1` uses `single_source_fallback`; `mrhs_batch>1` uses
`mrhs_shared_setup` group calls (short tail group allowed).  `backend="qsw"`
(default) maps SW native standalone c64/c128 (with `mixed_precision=True`
enabling `PYQSW_CLOVER_MIXED` temporarily) and levels=2 Legacy-MG (homogeneous
c128 or mixed c128+c64, building null/stencil assets and a persistent
preconditioner, batch via `applyCloverMultigridMultiRhsQsw`);
`backend="torch"` maps `torch_backend` `mixed_bistabcg[_batch]_torch` and
`LegacyMultigrid`; CUDA/KUPL backends fail closed (N/A).  `last_report` exposes
backend/mode/batch_count/sizes/batch_grouping/fused_multi_rhs_kernel/
native_multi_rhs_kernel/batch_kernel_granularity/fused_multi_rhs_scope/
native_multi_rhs_scope/native_rhs_tile/native_group_solver/stop_reasons/
seconds/sources plus per-source rows (iterations/relative_residual/converged/
stop_reason); CUDA-specific QcuSession/Krylov GPU runtime classes are N/A and
represented by the facade's persistent adapter/session state.  SW results: L8
single-rank standalone B=4 run0.43s true_rel5.47e-9, list-replaced single run
0.23s, mixed B=2 rel3.88e-10, MG mixed B=2 its2 rel1.22e-14; L16 single-rank
standalone B=4 run6.73s true_rel6.66e-9; L8 2/4-rank batch vs single maxdiff0
(Jobs12039348/12039398/12039448/12039502).  Local 88 tests OK.  See
`logs/v20261227104000.txt`.

**Batched multi-RHS warm start and upstream env aliases (2026-12-27,
4.E-2/4.E-3):** `applyCloverBistabCgMultiRhsQsw` plain c64/c128 shared batch
paths honor `_USE_INITIAL_GUESS_`: each RHS loads the odd block of the planar
output buffer, a shared batch msym apply forms `r = rhs_sym - M_sym x_o`, and
the single-source initial-convergence rule freezes converged RHS with zero
iterations (`bnorm2==0` clears the guess); lockstep BiCGStab, reconstruction
and fail-closed full true-residual checks then run per `rhs_tile` chunk.  The
generic serial fallback now copies the initial odd block; mixed c128 remains
cold-start routed (warm requests use plain c128 batch) and Legacy-MG fused
stays cold-start fail-closed (matching cuda-qcu fused semantics; plain warm
batch is a functional superset).  Upstream-compatible aliases are accepted:
`PYQCU_CLOVER_BISTABCG_MIXED` for `PYQSW_CLOVER_MIXED` and
`PYQCU_MG_FINE64`/`PYQCU_MG_COARSE_C64` for `PYQSW_MG_FINE64` (Legacy-MG
level1 dtype may be inferred as c64 coarse from the mixed env).  L8/L16
single-rank n_rhs=18: warm vs generic maxdiff0 and identical iterations, c64
cold8->warm5 / c128 9->7 (L8) and 7->5 / 10->7 (L16), zero-iteration initial
guesses all 0 iterations, env alias maxdiff0; production library 1588533 B sha
`43568ff3…`.  See `logs/v20261227105500.txt`.

**ABI behavior audit (2026-12-27, 4.E-5):** Added three missing declarations to
`qsw_abi.h` (`applyCloverWideMgFgmresQsw`, `applyCloverWideMgFgmresBatchQsw`,
`applyMultigridBuildStencilTaggedQsw`); header QSW_API and `qsw.py`
`_SIGNATURES` now both contain 64 entries with empty symmetric difference;
all 51 upstream ABI symbols remain exported and are checked at Python bridge
load.  Audited Init/End protocol, Wilson/Clover (including multi-RHS arbitrary
n_rhs/rhs_tile/warm/mixed aliases), MG base/wide/transfer/null/ortho/
ACoarseSolve, Legacy-MG levels=2/outer-mode fail-closed/mixed precision/tiling,
Strict entries (N/A deprecated), Laplacian/Stout/Gauss/wideMG/tagged builder/
MPI helpers, and CUDA-only runtime classes (N/A).  Explicit open items:
nonuniform coarse defaults to per-RHS native (full-RHS fused host path opt-in),
Legacy-MG levels>2/unsupported CA-GCR/Chebyshev algorithms not implemented and fail closed
(`outer='fgmres'` implemented, Job12053656; upstream KUPL also rejects levels>2), facade coarse_assets/torch combinations
fail closed, and L16 single-rank MG batch performance remains to optimize.
No production binary change (1588533 B sha `43568ff3…`).  See
`logs/v20261227110000.txt`.

**L16 single-rank MG batch coarse optimization (2026-12-27):** profiling showed
the host replicated coarse solve took 11.93s of 19.27s for L16 E4 mixed B=8;
reordering `coarse_rep_matvec_c64` by RHS regressed coarse to 16.76s and was
reverted.  `applyMultigridACoarseSolveBatchQsw` now has an `nranks == 1`
branch calling the native 64-slave LDM/DMA wide coarse BiCGStab per RHS
(multi-rank unchanged).  L16 single-rank B=8 coarse 11.93 -> **0.148s
(80.6x)**, batch 19.27 -> **7.51s (2.57x)**, per-RHS 0.94s beating the
single-source 1.24s; L8 B=18 Legacy tile0/8/1 = 1.55/0.89/2.59s and batch
default/env8 = 1.11/0.86s with true_rel≈1.7e-14, maxdiff0.  Production library
1588537 B sha `61159d35…`.  See `logs/v20261227112500.txt`.

**Torch facade multi-level Legacy-MG (2026-12-27):** `_TorchAdapter` no
longer rejects levels>2 and forwards `max_level`/`dof` to
`torch_backend.LegacyMultigrid`; the batch=1 per-source MG path now fills
`relative_residual`/`converged` from the backend report.  Added a tiny
levels=3 unit test; 89 local tests OK (1 skipped); production SW library
unchanged (1588537 B sha `61159d35…`).  See `logs/v20261227113500.txt`.

**Facade upstream differential validation test (2026-12-27):** a new local test
loads the read-only upstream `pyqcu/_mrhs.py` and compares pyqsw vs upstream
on valid give (aliases, attributes, retained list references) and 15 invalid
input classes (missing/empty/mismatched lists, mrhs_batch type/range, grid
mismatch, gauge/fermion shape/dtype/contiguity, solver/levels conflict,
invalid backend, boundary phase): valid attributes match and both raise the
same exception types.  90 local tests OK (1 skipped); no SW library change.
See `logs/v20261227114000.txt`.

**Torch facade levels=1 `support_parity` (2026-12-27):** non-mixed requests
with `support_parity=True` (including levels=1) now route through
`LegacyMultigrid` (forwarding max_level/dof/support_parity, matching upstream
torch mrhs); `mixed_precision=True` validates `solver='bicgstab'`, levels=1
and `support_parity=False` like upstream, raising ValueError otherwise.  Added
tests; 91 local tests OK (1 skipped); SW production library unchanged
(1588537 B sha `61159d35…`).  See `logs/v20261227114500.txt`.

**L24-stab88 production measurement (2026-12-27, Job12043262, stab25):**
48 core groups on grid(6,1,1,8), local(4,24,24,8), real L24x64 LIME, fresh MG
assets (E4/block4/nv3/nv_tol0.1/restart20/batch8+4 with a fresh `MG_CACHE_DIR`),
nu_pre1/nu_post28, 12 point sources.  load2.836/compact0.281, Stout1.921,
Clover0.884, null4.372, stencil0.666s; all 12 converged with its=48x8+47x4 and
true_rel=1.327e-9..5.578e-9; solve_total=**33.577s**, per_source=**2.798s**,
check=10.345s, prod_total=**45.683s** (<= AC9R stab88 47.492s, margin 1.809s,
~1.040x faster; per_source <=3.231s); 48/48 ranks st0/finite.  Versus prior
gate Job11955629 46.433s/34.667s/2.889s: -0.75s/-1.09s/-0.091s.  Note stale
`mg_cache` loads even with `MG_CACHE_SAVE=0`; fresh runs need a new/empty
`MG_CACHE_DIR`.  Production library unchanged 1588537 B sha `61159d35…`; see
`logs/v20261227114253.txt`.

**L24-stab88 complete test-matrix production run (2026-12-27):** the
`refer/git-rep/PyQCU/refer/runs/` matrix was mapped to
`{point, wall, laplace-eigen} x {multigrid, mixed bistabcg}` (6 scenarios) on
48 core groups (`bsub -N 8 -np 6 -cgsp 64 -share_size 8192`), grid `(6,1,1,8)`,
local `(4,24,24,8)`, real L24x64 LIME, mass=-0.277/csw=1.160920226, Stout
1x0.125 dir_ignore4; fresh MG E4/block4/nv3/nv_tol0.1/restart20/batch8+4/
nu_pre1/nu_post28/iter80/tol1e-8/coarse8/1e-16; mixed
`PYQSW_CLOVER_MIXED=1` n_rhs=12/rhs_tile=8/iter2000/atol5e-9; 12 sources
(laplace-eigen generated from 10x0.12 Stout spatial links at t=0 and the
lowest eigenvector of the native 3D Laplacian Lanczos solve, then t_list
[0,16,32] x 4 spins).  All 48/48 ranks st=0, conv=1, finite=True and passed
independent true-residual checks:
* point/MG: solve 33.577s, per_src 2.798s, prod_total **45.683s** (<=47.492s
  AC9R baseline, ~1.040x), its=48x8+47x4, true_rel<=5.578e-9;
* wall/MG: solve 33.787s, per_src 2.816s, prod_total **46.986s**,
  its=49x8+48x4, true_rel<=8.007e-9;
* laplace-eigen/MG: solve 37.100s, per_src 3.092s, prod_total **48.498s**,
  its=58x8+48x4, true_rel<=9.955e-9;
* point/mixed: solve 83.754s, per_src 6.980s, total **98.452s**,
  its max 1132, true_rel<=4.020e-9;
* wall/mixed: solve 96.254s, per_src 8.021s, total **113.639s**,
  its max 1185, true_rel<=4.932e-9;
* laplace-eigen/mixed: solve 103.414s, per_src 8.618s, total **119.957s**,
  its max 1359, true_rel<=4.489e-9.
MG is ~2.15-2.47x faster than mixed in total time and ~2.49-2.79x per source
for the same source/scenario.  Production library unchanged (1588537 B sha
`61159d35…`); see `logs/v20261227122100.txt`.

**L32 48-core-group nonuniform measurement (2026-12-27, MG and
laplace-eigen source):** 48 core groups cannot divide 32^3x64 uniformly (48
has a factor 3), so an axis-separable nonuniform grid `(4,2,2,3)` with spatial
local `(8,16,16)` and T parts `[24,24,16]` (Ht 12/12/8, coarse Xc2/Yc4/Zc4/
Tc3/3/2, global coarse 8^4) was used; the extended ghost halo for Stout/
Clover/Dslash supports axis-separable nonuniform blocks (slices exclude the
normal axis while neighbors share all other-axis coordinates, so message sizes
match).  The laplace-eigen source followed the same L24 recipe: Job12045620
(48 ranks) extracted t=0 spatial links from 10x0.12 Stout into 16 boxes
(8,16,16), load8.366/stout10.406s, unitarity2.890e-10; Job12045731 (single
rank, `-share_size 8192`) ran native `applyLaplacianQsw` plain Lanczos on the
32^3 vector (400 it / 401 mv), lambda0=7.155126440142e-02,
true_res=8.950e-6, total56.592s.  MG results (48/48 ranks st0/finite, all
conv=1): point/MG Job12045361 load7.643+compact0.741/stout2.914/clover1.241/
null15.075/stencil1.315s, its 60-67, true_rel<=5.426e-9, solve217.645s,
per_src18.137s, prod_total **249.540s**; wall/MG Job12045802 solve208.052s,
per_src17.338s, prod_total **242.198s**, true_rel<=7.898e-9; laplace/MG
Job12046109 solve236.709s, per_src19.726s, prod_total **269.178s**,
its 76x8+63x4, max true_rel 1.214e-8 (solver conv=1; slightly above the 1e-8
acceptance line; a tightened MG_TOL=5e-9 rerun Job12047196 gave
its=[80x8,66x4], max true_rel 5.289e-9 (<1e-8), solve249.853s, per20.821s,
prod281.746s, 48/48 st0 finite, confirming convergence).  Mixed BiCGStab (n12/tile8/atol5e-9, all finite and passing
independent true residuals): point Job12046282 solve226.216s/per18.851s/
total254.183s, max_true_rel4.748e-9; wall Job12046489 solve220.841s/per18.403s/
total246.625s, max_true_rel4.934e-9; laplace Job12046764 solve247.384s/
per20.615s/total272.145s, max_true_rel4.900e-9.  L32 MG total 242.2-269.2s is
essentially on par with mixed 246.6-272.1s (~1.01-1.02x), unlike L24 where MG
was 2.15-2.47x faster; see `logs/v20261227125900.txt`.

**§4.F Top-level PyQCU full API/numerical compatibility layer (2026-12-27):**
added `pyqsw/cann`, `api`, `lattice`, `tools` (full upstream pure-Python tools),
`production.py` (87 layout/source/LIME/HDF5/propagator/perambulator helpers with
upstream HDF5 format/schema strings preserved), `smear`, `solver`, and public
`torch` shims; `pyqsw/__init__.py` now mirrors all 103 upstream lazy exports.
The five four-stage facades (gauss_gauge/stout_smear/matvec/laplace_matvec/
laplace_eigen) gained SW native `backend='qsw'` (sw/qcu aliases) while keeping
upstream torch numerics.  Local random 4^4/L8 torch facade and production helper
diffs are 0; `mrhs` torch non-mixed (LegacyMultigrid) and mixed (mixed_bistabcg
chunk70, per-dtype make_clover) across four combinations match upstream output
maxdiff=0 with identical iterations/report keys; new
`pyqsw/testing/test_pyqcu_compat.py`; 95 local tests OK (1 skipped); C4
`pyqcd.einsum` 278/278 retained.  SW random L8: matvec diff4.227e-14, lap
3.972e-15, eigen eval3.886e-16/vec3.092e-15, production diff0; random L16:
lap7.161e-15, eigen eval1.943e-16/vec2.075e-15, qsw eigen 32.25s vs torch
42.25s, mrhs mixed(mass0.1) 49it rel2.364e-10 finite.  Physical L24 Job12050807
(48 core groups, real LIME, top-level production+qsw stout+matvec+mrhs Legacy-MG
12 sources): load11.114+stout3.606, matvec0.266, MG init4.880/solve51.743,
total72.870s, fused=True, its 50/51, rel1.708e-9..5.163e-9, all finite.
SWPyTorch torch Stout reference NaN fixed via a NumPy fallback (L8 qsw-vs-torch maxdiff8.892e-16); `applyPlanQcd` C ABI now ported (C++ greedy planner `swg++ -std=c++17`, SW Job12053064 fixed/random/plan-dispatch/numeric PASS); qsw Legacy-MG facade supports `outer='fgmres'` (SW Job12053656 L8 same-param bicgstab/fgmres maxdiff0/its2/rel5.629e-6, CA-GCR fail-closed), with only earlier C performance boundaries remaining; see `logs/v20261227144300.txt`/`v20261227145700.txt`/`v20261227151000.txt`/`v20261227152500.txt`.

**L32 nonuniform MG batch fused Schur optimization (2026-12-27):** For L32
48 core groups grid(4,2,2,3)/Tparts[24,24,16], MG post-smoothing previously
fell back to the per-RHS scalar path because `dslash_fuse_ok` required
Gy=Gz=1 (2-iter profile post3.171s/solve6.033s). Added `dslash_batch_fuse_ok`
using the batch LDM layout (rows=12*B+21+72) to enable the arbitrary-Gy/Gz
batch fused Schur two-pass path, and populated `gauge_time_cache` in
`spawn_dslash_batch_c64` while preserving the single-RHS/old fused checks.
2-iter profile: post3.171->2.491s (-21.4%), solve6.033->5.327s, identical
true_rel; full L32 point/MG 12-source production Job12054519 keeps identical
iterations and true_rel (<=5.426e-9), solve217.645->180.158s (-17.2%),
prod249.540->211.077s (-15.4%, 1.182x), 48/48 st0/finite; mixed point
prod254.183s so MG now leads 1.204x. Final library 1588580B sha `b60743fd...`
2-iter smoke Job12054965 solve5.345s same residual; alternative
grid(16,1,1,3)/factors(2,4,4,4) Job12054767 2-iter solve4.462s (-16.2%)
awaits full convergence validation. See `logs/v20261227155400.txt`.

**L32 batch fused Schur multi-rank regression (2026-12-27):** L8 8^3x16
4-rank grid(2,2,1,1) qsw Legacy-MG mrhs facade (mixed c64 fine,
mg_grid(2,2,2,2), 2 random sources) Job12055290: batch B=2 (new fused batch
path) vs single B=1 maxdiff=0.000e+00, its[1,1], rel1.02e-7/1.01e-7,
finite=True, ok=True on final library sha `b60743fd...`; see
`logs/v20261227160000.txt`.

**L32 v8 Gy/Gz extension and MG production optimization (2026-12-27):**
`cpp/qsw/src/qsw_simd_v8_ldm.h` added Gy/Gz compact halos to `dslash_v8_p1_c64`
and `dslash_v8_p2_c64` (y face [x][z][t2], z face [x][y][t2], Gz>1 full-z/
half-z boundary recv compact expand+color_hop/add while preserving Gz=1 paths);
host `spawn_dslash_v8_c64`/wide-MG `use_v8` and slave dispatch no longer require
Gy=Gz=1 (still n_rhs<=8, PYQSW_MG_NO_V8, nonuniform B<=2 scalar). L8 4-rank
Gy=2 Job12055964 and Gz=2 Job12056009: batch B=2 vs single B=1 maxdiff=0,
its[1,1], rel1.01e-7, finite. L32 grid(4,2,2,3) 2-iter profile Job12056033:
post2.474->1.155s (-53.3%), solve5.345->4.000s; full L32 point/MG 12-source
Job12056115 keeps identical iterations/true_rel (<=5.426e-9): solve133.706s
(-25.8% vs no-v8 180.158s, -38.6% vs initial 217.645s), per11.142s,
prod166.186s (-21.3% vs 211.077s, -33.4% vs 249.540s), 48/48 st0 finite;
vs mixed point (prod254.183s/solve226.216s) advantage 1.529x/1.692x; remote
library 1588636B sha `a5a3c1a8...`. Alternative grid(16,1,1,3)/
Tparts[24,16,24]/factors(2,4,4,4) full production Job12055593: solve156.634s,
prod193.671s, its/conv/true_rel (<=5.745e-9) pass, 48/48 st0 finite; now
slower than v8 grid(4,2,2,3), kept as fallback. See `logs/v20261227162500.txt`.

**L32 wall/MG v8 production validation (2026-12-27):** Job12056638 (48 core
groups, grid(4,2,2,3), Tparts[24,24,16], real L32 LIME, wall 12 sources):
setup load7.730+compact0.746/stout3.562/clover1.253/null14.803/stencil1.346s;
its=[63,63,60,60,60,63,63,63,62,60,62,62] identical to baseline Job12045802,
conv all 1, true_rel identical item-by-item (max7.898e-9); solve126.298s
(baseline208.052s, -39.3%, 1.647x), per10.525s, check10.932s, prod158.790s
(baseline242.198s, -34.4%, 1.525x), raw169.722s, 48/48 st0 finite; vs mixed
wall baseline (prod246.625s/solve220.841s) 1.553x/1.748x. L32 laplace/MG v8
full 12-source rerun is closed in the next section (Job12061681); see
`logs/v20261227164100.txt`.

**PyQCU CLI and installation self-test completion (2026-12-27):** Added
`pyqsw/_selftest.py` with a `torch` layer (CPU 4^4 independent full-operator
residual) and a `qsw` layer (native SW c64 Gauss/Clover/BiCGStab with
independent full-field residual, SKIP when the native library is missing or
MPI size > 1, and `/proc/self/maps` library-path verification); `run_all`
validates lattice shapes and layer selection. Rewrote `pyqsw/__main__.py` to
match upstream `--selftest [--json] [--lattice]` and `collect()` (dependencies,
MPI, qsw/einsum backend status) while preserving legacy `--version`/`--json`
preview fields. Fixed SWPyTorch-without-LAPACK `torch.linalg.det` failures by
using an explicit 3x3 cofactor determinant in `lattice.check_su3` and
`torch_backend.check_su3_torch`. Local 99 tests OK (1 skip); SW Job12057405
(torch FAIL/qsw PASS) -> Job12057891 (torch PASS its87 rel1.234e-6 5.301s;
qsw PASS its14 rel3.816e-7 0.269s; overall PASS). See
`logs/v20261227171200.txt`.

**pyqsw.dslash compatibility facade (2026-12-27):** Added
`pyqsw/dslash/__init__.py` mirroring upstream `pyqcu.dslash` and re-exporting
the 17 functions from `pyqsw.torch.dslash` (`give_clover*`, `add_I`, `cut_I`,
`give_hopping_*`, `give_wilson*`, `hopping`, `inverse`, `make_clover`,
`operator`, `sitting`); `.dslash` is included in the public module-surface
test in `test_pyqcu_compat`.

**Upstream mrhs batch-backend contract test port (2026-12-27):** Ported the
upstream `test_mrhs_batch_backends.py` torch contract into
`test_pyqcu_compat.py` ((4,4,4,8), mass0.05/csw1, standalone levels1
outer=fgmres and levels2 MG outer=fgmres/smoother=mr/mu_pre0/mu_post20/
dof(12,12)/coarse_max_iter8/coarse_tol_factor1e5), checking batch-vs-single
independent Clover residual <=5e-6, relative difference <=2e-4(MG)/2e-5
(standalone), report fused/native/mode and per-source convergence fields.
Both modes PASS; local full suite 99 tests OK (1 skipped).
**PyQCU full API/numerical contract closure (2026-12-27):**
`pyqsw.qsw.torch_backend` dropped its local API mirror classes and now imports
`pyqsw.api` (`ResidualScope`/`LatticeGeometry`/`BackendCapabilities`/
`SolveStatus`/`CGOperator`/`SolverControl`/`BiCGStabControl`/`CGControl`/
`FGMRESControl`/`MRHSControl`/`SolveResult`/`CoarsenConfig`/`MRConfig`/
`CycleConfig`/`StrictMultigridConfig`/`LegacyMultigridConfig`), fixing
`TorchBiCGStabDriver`/`TorchCGDriver` control-type checks and the `SolveResult`
contract; `pyqsw.torch.dslash.TorchLinearOperator` is now the real
`(operator, *, mode='full')` adapter (it previously pointed at
`OperatorTorch`). `pyqsw.torch.solver` restores upstream positional signatures
and `verbose=True` defaults (bistabcg/history/fgmres/mr/cacg), with the FGMRES
Arnoldi inner product routed through the `pyqsw.tools.vdot` hook. Added private
compatibility shims `_gmres.py`/`_laplacian_eigen.py`/`_legacy_multigrid.py`/
`multigrid/legacy_multigrid.py` (`qcu`/`define` lazy placeholders with
`_module=None`, no CUDA import); `LegacyMultigrid` context management matches
upstream (`__enter__` calls setup, `__exit__` calls close). The
`pyqsw.qsw.mrhs` torch path preserves original torch gauge/input object
identity, resolves `pyqsw.torch.solver.LegacyMultigrid` dynamically, pins
`PYQCU_PROCESS_GRID` at init and detects changes at run, and supports both
close/end on teardown; fixed leftover `pyqcu` imports in
`production.get_gamma_matrix_in_SS_from_gamma_index` and
`torch/tools/_multigrid.py`, and added the `_selftest._loaded_libqcu_paths`
compatibility alias. A public-module `__all__`/signature audit shows exact
parity with upstream (strict classes remain fail-closed N/A by request).
Adapted upstream public contract tests run: namespace 5/5, krylov torch 5/5,
fgmres 4/4, mixed_bistabcg 3/3, mixed_mg 4/4, two_stage 4/4, solver_tune 19/19,
kappa 3/3, production_helpers_extended 8/8, io 3/3, convert 3/3,
depth_warning 6/6, nullvec_device 3/3, mrhs_shared 3/3, distributed_stencil 1/1,
parity_mg 4/4, production_mrhs 7/9 (the two remaining differ only because the
adaptation rewrote expected format strings to pyqsw while the implementation
keeps upstream `pyqcu.perambulator.v1`/`pyqcu.propagator.v1`), tune 12/12
(upstream literals); remaining N/A are CUDA/KUPL/strict-MG/test-fixture paths.
Local full suite 101 tests OK (1 skipped).

**SW mpi4py import compatibility fix (2026-12-27):** Under SWPyTorch, importing
`mpi4py.MPI` after torch segfaulted in the native extension loader
(Job12059664/12059854; faulthandler pointed at `_mpi_compat.py:16`, output only
contained the SWTensor blacklist). `pyqsw/_mpi_compat.py` now guards real
mpi4py with `_allow_real_mpi4py()`: on `platform.machine()=="sw_64"` it defaults
to the existing pure-Python/shared-file `_Comm/_MPI` fallback (rank/size/env,
Barrier, Allreduce, Sendrecv, allgather), while non-SW hosts keep real mpi4py;
`PYQSW_USE_MPI4PY=1` overrides. Added regression
`test_mpi_compat_sw_fallback_without_mpi4py`. After re-upload, SW Job12060208
(4x4x4x4) selftest: torch PASS its87 true_res1.234304e-6 5.294s, qsw PASS
its14 true_res3.816238e-7 0.316611s, overall PASS/EXIT_CODE=0; local full
suite 102 tests OK (1 skipped).

**PyQCU torch MPI distributed contract closure (2026-12-27):**
`torch_backend` now reuses the shared `pyqsw.torch.tools._mpi_roll` context
(duplicate local implementation removed), adds `_auto_roll_context` to build a
halo context from `PYQCU_PROCESS_GRID`/`give_grid_size()` when no explicit
context is active and MPI size > 1, and wraps the `HoppingTorch`/`OperatorTorch`
constructors and matvec methods; `LegacyMultigrid` uses MPI COMM_WORLD plus
`give_grid_size()` when no active context exists;
`_distributed_reduction_comm_torch` falls back to MPI COMM_WORLD for multi-rank
runs; `TorchBiCGStabDriver`/`TorchCGDriver` use shared
`torch_tools.norm_many/vdot/vdot_many/norm` (batched mode 6 collectives for one
iteration, scalar fallback 10, covered by new local regression
`test_torch_krylov_driver_collective_counts`). Upstream
`test_torch_mpi_optimizations` non-strict six tests PASS on local 1/2/4 ranks;
local full suite 103 tests OK (1 skipped); SW Job12061329 selftest still PASS
(torch its87 rel1.234304e-6 5.956s; qsw its14 rel3.816238e-7 0.2566s; overall
PASS/EXIT_CODE=0). See `logs/v20261227183200.txt`.

**L32 laplace/MG v8 full 12-source production validation (2026-12-27):**
regenerated the L32 eigen assets: Job12061561 (48 ranks,
grid(4,2,2,3)/Tparts[24,24,16], real L32 LIME, 10x0.12 Stout) load8.274 +
stout10.459s, boxes=16, unitarity=2.890e-10, total19.072s; Job12061617
(single-rank Lanczos, 32^3) load0.308s, 400 it/401 mv,
lambda0=7.155126440142e-02, true_res=8.950e-6, total56.296s,
`eigen_l32_t0_n0.npy` 1,572,992B (lambda bitwise identical to baseline).
Then Job12061681 (48 core groups, fresh cache, MG_TOL=5e-9,
PYQSW_MG_FINE64=1, MG v8): setup load6.381-8.382 (rank0 7.076)+compact0.744/
stout2.711/clover1.260/null14.852 (3 it)/stencil1.343s; 12 sources
`its=[80x8,66x4]`, conv all 1, true_rel identical to the tol5e-9 baseline
(max5.289e-9), rank0 solve_total=148.932s, per_src12.411s, check11.214s,
prod_total=179.981s, raw191.195s, 48/48 ranks st=0 finite=True; vs baseline
Job12047196 (solve249.853s/prod281.746s) -40.4%/-36.1% (1.677x/1.565x), and
vs mixed laplace baseline (247.384/272.145s) 1.661x/1.512x. The L32 48-core
point/wall/laplace matrix and v8 MG re-validation are now closed;
`laplace_boxes_l32` cleaned up while keeping the eigen asset; see
`logs/v20261227185000.txt`.

**Negative result: lifting the v8 null-builder Gy/Gz gate (2026-12-27):**
Attempted to remove the `grid[1]==1 && grid[2]==1` guard in
`null_schur_solve_round_v8_c64` to speed up L32 nonuniform grid(4,2,2,3)
null construction (E=4). L8 4-rank Gy=2 Job12062307 and Gz=2 Job12062408 both
passed ok=True/maxdiff0/its[1,1]/finite; L32 laplace/MG 12-source
Job12062490 kept 48/48 st=0/finite and identical `its=[80x8,66x4]`, but
`null` took 15.064s vs baseline 14.852s, prod_total 181.671s vs 179.981s
(+0.94%), and true_rel shifted slightly due to 8-lane reduction order
(max5.183e-9 vs 5.289e-9). Cause: with E=4, half of the 8 v8 lanes are idle
while the padded 8n vector doubles bandwidth, cancelling SIMD gains. Restored
the production library sha `a5a3c1a8...` and original guard; not adopted;
see `logs/v20261227191500.txt`.
**Taskbook update (2026-12-28):** the active taskbook moved to
`logs/v20261228.txt`; all remaining gaps in section 4 are marked [must complete],
while section 5 retains only explicit N/A/deprecated items; monitoring was
re-dispatched for the new taskbook (100s session monitor + independent daemon
PID 43006).

**G7 private-module/CLI/test-harness closure (2026-12-27):** the upstream
private paths are now importable and delegate to the Sunway Torch reference
implementation: `pyqsw.torch.solver` shims (`_bistabcg`, `_ca_gcr`, `_cacg`,
`_krylov_drivers`, `_lanczos`, `_laplacian_eigen_mpi`, `_legacy_batch`,
`_mixed_bistabcg`, `_mixed_mg`, `_mr`, `_multishift_cg`, `_two_stage`), and
`pyqsw.torch.dslash` private modules (`_wilson`, `_clover`, `_operator`,
`_adapter`) with identity-preserving public re-exports. `_laplacian_eigen_mpi`
implements domain-decomposed Lanczos with periodic halo exchange and global
reductions (single-rank and 2-rank 4^3 checks converged, residual ~1e-15);
strict-MG private paths (`_multigrid_core.py`, `_strict_galerkin.py`) remain
importable but fail closed with `NotImplementedError` (explicit N/A).
`LegacyMultigrid.init` resolves `pyqsw.tools`/`pyqsw.torch.dslash` hooks
dynamically so upstream monkeypatches work. CLI `--version` now matches
upstream (`pyqsw <version>`); `collect()` keeps legacy preview keys plus
upstream fields and adds explicit fail-closed N/A `backends['kupl']`/
`backends['cuda']` entries. Minimal non-shipped fixtures under
`pyqsw/testing/simple/` (NumPy layouts/independent residual/MPI worker
publish/collective failure helpers) make adapted upstream
`test_lime_slab`, `test_torch_mpi_worker`, `test_torch_mpi_failure`,
`test_multigrid_api` (non-strict), `test_cli_selftest`, `test_api_contract`,
`test_mg_cache_reuse` (legacy) and `test_tilelang_optional` pass with explicit
N/A skips for strict/CUDA/KUPL. Local suite 107 tests OK (1 skipped); see
`logs/v20261227233500.txt`.

## 2026-12-28 G2 native Legacy-MG closure (levels>2, CA-GCR, Chebyshev, cached assets)

The native SW Legacy-MG engine (`cpp/qsw/src/qsw_host.c`, `qsw_slave.c`,
`qsw_mg_transfer_ldm.h`, `qsw_abi.h`) now supports dynamic transfer `e`, a generic
homogeneous multi-level context for levels 2..5 (recursive V-cycle, generic
33-point coarse apply and BiCGStab, FGMRES and CA-GCR outers, MR and Chebyshev
smoothers), and the new `applyMultigridBuildTransitionNullVectorsQsw` ABI.  The
outer mode word encodes `FGMRES=1`, `MR=2`, `CHEBYSHEV=4`, `CA_GCR=8`, `mu_post`
in bits 16..23 and the SW CA-GCR `block_dim` extension in bits 24..31 (0 =>
default 4); invalid combinations and mixed precision at levels>2 fail closed,
and multi-rank levels>2 in-run hierarchy construction requires cached assets
for every transition (or levels=2).  Levels=3 single-rank and cached runs are
validated on random L8 (Job12079537) and L16 (Job12079909): native FGMRES/MR,
CA-GCR and Chebyshev converge with finite true residuals (L8 L3 vs L2 diff
3.872e-14, CA-GCR diff3.765e-10, Chebyshev diff1.568e-8; L16 CA-GCR diff
7.731e-10, Chebyshev diff2.669e-8), and H5/mapping cached transitions reproduce
the uncached solution exactly (diff0).

`pyqsw.qsw.mrhs` now consumes global HDF5, ranked slab HDF5 and in-memory
mapping `coarse_assets` with per-transition shape/dtype/identity validation
(`legacy_mg_cache_shapes(..., transition=k)`, optional `transition` identity
field keeping transition-0 hashes compatible), multi-rank global cache slicing
and fail-closed rejection for tampered/wrong-transition/malformed assets.
Torch reference differentials: L8 Torch cached parity levels=3 with native
assets matches the native solution to maxdiff9.130e-13 (relnorm1.743e-15,
its1, true rel1.454e-9); L16 Torch uncached parity levels=3 matches native to
maxdiff8.803e-9 (relnorm4.217e-12), Torch CA-GCR matches native to maxdiff
8.191e-9 (relnorm3.923e-12), and Torch cached parity levels=3 using the
downloaded native assets matches native to maxdiff1.472e-14 (relnorm7.052e-18);
L8 Torch cached vs uncached (Torch-built assets) diff7.510e-9 (relnorm1.434e-11).  SWPyTorch large-array compatibility fixes:
SW64 `torch.sum` complex128 is exact at 32768 elements but returns ~1e40 at
49152 (real-part NaN; `vector_norm` 0.0), and `torch.linalg.inv` is unavailable
without LAPACK; `pyqsw.cann.sum_chunked` (<=8192 chunk, dim-aware),
`torch_backend._safe_sum_flat`, and chunked-64 finite-validated Faddeev
`inverse()` fix vdot/norm and Clover inverse on L8/L16.  Local full suite:
111 tests OK (1 skipped).  Production SW library 1,614,911 B sha
`8ab0377d52cc40e46382c24ad95dcfbb9964c247b6c39448d0fa21e8286430a0`; details
and jobs in `logs/v20261228022300.txt`.

## 2026-12-28 G3.1 nonuniform full-RHS fused allgatherv A/B (negative, reverted)

An opt-in full-RHS fused variable-size `MPI_Allgatherv` path was implemented in
`applyMultigridACoarseSolveBatchQsw` (`q_mpi_allgatherv`, `coarse_allgatherv_rhs`)
using the existing `QswCoarseNbCache` rank offsets/extents.  Single-node/2-node
nonuniform random benchmarks (B=8, mixed c128 API + c64 coarse, `PYQSW_MG_FINE64=1`):
L16 6-rank grid(2,1,1,3) Job12081114, L24 6-rank Job12081538, L32 12-rank/2-node
Job12081610.  All paths converge identically (its=[2x8], conv=1, finite;
true_rel max 3.564e-14/1.024e-13/7.181e-14); `hostallgatherv` is bit-identical to
`hostfused` (diff0) and differs from `native` by 3.769e-13/1.099e-12/5.452e-13.
Timing: native per-RHS **1.936/11.547/14.448 s** vs hostfused 2.215/23.071/36.851 s
vs allgatherv 2.221/23.101/36.888 s; allgatherv is +14.7%/2.00x/2.55x slower than
native, so the default stays per-RHS native and the experiment patch was reverted
(restored G2 source sha `4da3ed3d...`; production library 1,614,911 B sha
`8ab0377d52cc40e46382c24ad95dcfbb9964c247b6c39448d0fa21e8286430a0`);
`logs/v20261228024200.txt`.

## 2026-12-28 G6 pyqsw.einsum SW A/B and C boundary audit

Single-rank SW compute-node A/B (Job12082004; fixed seed=20261228, dtype f64/c128,
opt_einsum v3.3.0 dp, interleaved medians 3/5 rounds) over 13 representative
generic contractions: all correct (max diff 2.05e-12) and faster than opt_einsum
(ratio>1).  Target GEMM/chain/batch/outer/elementwise/reduction cases: **2.30x–178.25x**
(f64 256^3 matmul 178.25x; c128 128^3 14.42x; c128 chain3 15.53x; c128 batched
GEMM 8x64x64 16.14x).  Small single-operator trace/diagonal/transpose at 512^2
stay 1.15x–1.27x faster, dominated by <1ms Python/planning overhead (boundary
recorded).  Historical production-size GEMM baselines (Job11783943: f64 45.57x/
1140.61x, c128 208.78x, bmm 3.67x) unchanged.  C4 parity 278/278 PASS; no C
code changes were needed; production library unchanged (sha `8ab0377d...`);
details `logs/v20261228030200.txt`.

## 2026-12-28 G8 SW LDM/resource KPI audit

Remote `ldmreport build/qsw_slave.o` confirms the shared `qsw_ldm_pool` is
225024 B (private total 225088 B ≤262144 B; shared 0 B; swld static 251656 B).
All active LDM kernels were audited: tiled/multi-rank/halo dslash and batched
c64/c128 dslash dynamically fill the 225024 B pool with maximum z-tiles/chunks
(3x75008 B buffers for tiled; `(12B+12+9)*span*elem`, c128 `(12*b_chunk+21)`
limit for batch); Clover make/Stout/Gauss use fixed per-site footprints
(333*Ht, 144*Ht, 72*Ht complex) bounded by the pool with outHt tiling/fallback;
MG transfer/ortho stream per-block/per-column (`K*elem<=POOL`), coarse dslash
uses `(5E+1)*T`, coarse-wide line-stream `(10E+1)*Z*T*elem+2*Z*T*8` with
`(29E+1)*T` fallback; v8/SoA experiment paths validate `POOL_SAFE` dynamically;
Clover apply selects max fitting site chunks.  Existing measured KPIs: single
CG DMA contiguous RW 28.54 GB/s, read 43.61 GB/s, strided 23.89 GB/s, 64-slave
double 116.85 GFLOPS; L24 dslash effective 13.4 GB/s/rank (56% strided) with
p1/mpi/p2 0.456/0.319/1.588 ms per spawn (Job11896528, spawns974/243it); dslash/
Clover effective 15-19 GB/s (63-80% strided); L32 48CG production grid(4,2,2,3)
prod_total158.790 s with 48/48 active core groups.  Fixed-footprint kernels are
limited by array geometry and strided bandwidth rather than spare LDM capacity;
no C code changes; production library sha `8ab0377d...`; details
`logs/v20261228030800.txt`.

## 2026-12-28 G1 local reference workflow port and de-sensitized test entry

A local-only adapter (kept outside version control within the confidential local
reference boundary) loads the workflow's own configuration defaults, exercises
its dry-run planning path, runs its single-process CPU smoke workflow, and
independently cross-checks orthonormal Gram, perambulator contraction and
save/load round-trip errors with `pyqsw.einsum.contract`; the detailed local
record stays under ignored `data/tmp/`.  The public tree contains no
confidential content: `pyqsw/testing/test_pyqcu_compat.py` adds
`test_local_reference_workflow_optional_contract`, which loads an optional
local plugin via `PYQSW_LOCAL_WORKFLOW_PLUGIN` and skips fail-closed with an
explanation when unconfigured/absent (public tree ships no confidential assets),
or validates `smoke()` PASS/finite/error thresholds when configured.  Local
suite 112 tests OK (2 skipped); no C changes; production library unchanged
(sha `8ab0377d...`); details `logs/v20261228031100.txt`.

## 2026-12-28 G3 closure: large-batch tiling (G3.2) and L32 null-setup evaluation (G3.3)

- G3.2: `applyCloverWideMgFgmresBatchQsw` keeps direct single-tile execution for
  `n_rhs <= 8`, and for `n_rhs > 8` uses the chunk loop with default `tile=8`
  when `n_rhs <= 16` (`tile=4` for larger batches; `PYQSW_MG_MRHS_TILE` still
  overrides 1..16).  B=12 therefore runs as 8+4 tiles and the 8-RHS chunk hits
  the v8/fused Schur path.  SW A/B (B=12, c64 coarse, E=4, `PYQSW_MG_FINE64=1`,
  all finite/its=[2]x12/conv all1): L16 6-rank Job12090394 vs Job12090627
  4.019 s -> 3.162 s (1.271x), final library Job12093850 3.293 s; L24 6-rank
  Job12092238 vs Job12092045 26.484 s -> 19.315 s (1.371x), compare Job12092359
  maxdiff 5.466942e-12 rel 4.210767e-14; L32 48-rank production grid(4,2,2,3)
  Job12093200 vs Job12093291 9.940 s -> 6.734 s (1.476x), compare Job12093400
  maxdiff 2.469821e-11 rel 3.691782e-14.  L32 12-rank B12 attempts with
  share_size 8192/4096 hung after setup with SWCH DST_RQ_INVALID (Jobs12092438/
  12092745, killed); the 48-rank production grid completed cleanly.
- G3.3: candidate batch-c64 null inner solver (`PYQSW_NULL_BATCH=1`) was
  bit-identical (maxdiff 0) on L16/L32 but L32 real-LIME Job12091553 gave
  null 14.9144-14.9146 s vs 14.9023-14.9030 s (-0.08%, noise); nv_iters=0
  Job12091682 was 0.273 s showing 14.6 s is dominated by per-column BiCGStab
  S matvec; E=8 Job12093488 was 13.93-14.08 s (base) / 16.25-16.40 s (batch)
  versus E=4 base 9.2 s, also slower.  Batch c64 only amortizes gauge/MPI, not
  per-RHS arithmetic; E8/4-lane not adopted, G3.3/debug patches reverted.
  Final source contains only G3.2 sha `9a6dd30c...`; remote library 1,614,911 B
  sha `3eca94ab0c143c648b0359e20593f608e0504d5a8387be9609643aa1c6f9b47d`;
  local suite 112 tests OK (2 skipped); details `logs/v20261228100600.txt`.

## 2026-12-28 G5 real SWPyTorch L16 standard-scale 2-MPE comparison

- Torch `inverse()` fast path: try full-batch `torch.linalg.inv(batched)`; if
  finite return; without LAPACK try full-batch Faddeev-LeVerrier (finite for
  c64) and only fall back to finiteness-checked 64-matrix chunks when the
  full result is non-finite (SWPyTorch large complex128 reduction bug).  This
  restores B5/B1 L16 construction from >10 min stalls to quota-feasible time;
  local suite 112 tests OK (2 skipped).
- G5.1 B5 compact parity L16 Job12095591 (2-MPE, global 16x16x16x32, x-split
  and t-split distributed OperatorTorch parity_only=True, phase=(-1,1,1,-1)):
  x total 236.1968/236.2998 s (op_s 58.6079/58.9223 s), t total
  233.6802/233.7230 s (op_s 58.7043/58.8845 s); all 8 compact parity methods
  (`full/eo/oe/ee/oo/par/give_b/give_x`) maxdiff=0 rel=0 finite=True ok=True,
  `B5_DIST2_SUMMARY PASS` on both ranks.
- G5.2 B1 LegacyMultigrid L16 Job12099065 (2-MPE x-split, support_parity=True,
  dof_list=[12,4], min_size=2, max_level=2, tol=1e-4, max_iter=6,
  num_restart=2, seed=123): native G2 global L16 parity 33-tensor assets
  (`g2_l16_assets_t0.h5`, 84,942,848 B) sliced per x-split rank to local
  coarse (4,8,8,8) and passed via mapping `coarse_assets`; CONSTRUCT
  59.118/59.310 s, INIT 0.230/0.037 s, SOLVE 371.635/371.637 s, it=2,
  xnorm=628.3593/627.7244, independent residual rel=3.818823e-5 on both ranks,
  finite=True, PASS.
- G5.3 B3 build_stencil/build_stencil_mt L16 coarse8^4 256-probe subset
  Job12099543 (2-MPE, fine16^4/coarse8^4/E=2/e=2, 128 selected coarse points
  x 2 = 256 probes): MT_FAST 27.562/27.695 s, MT_SLOW 46.271/46.416 s,
  MT_BATCH 20.027/20.138 s (both ranks); MT_SLOW/MT_BATCH vs MT_FAST maxdiff=0,
  Galerkin sample maxdiff=0, local 3-tensor SHA
  `751a9192d804befd65a8ad384aa57a5a0a2a3d1e1b5580e2ccbf5c158d82376b`
  identical on both ranks, PASS.  Mid-size fine8^4/coarse4^4 512-probe
  reference Job12096110 also maxdiff0/Galerkin 1.96e-7; full 8192-probe attempt
  Job12096214 was killed by quota after >7 min in single-thread reference.
- No C changes; production qsw library remains G3.2 1,614,911 B sha
  `3eca94ab...`; details `logs/v20261228115500.txt`.
