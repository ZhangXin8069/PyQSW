# Core Features

PyQSW `0.1.0` is the first preview release of the lattice-QCD port to
`switp` (Sunway). It includes:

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
