# Upstream synchronization matrix (2026-12-25, initial)

This page tracks the initial gap between the public PyQCU backends and the PyQSW SW
implementations.  It is updated as items are closed; it does not replace the detailed
logs under `logs/` or the task book `logs/v20261225.txt`.

## cuda-qcu → sw-qsw

Legend: **OK** = implemented and SW numerical/ABI verified; **PARTIAL** = entry exists but
falls back or lacks a production feature; **IMPL** = core implementation exists but setup or
scale validation is incomplete; **N/A** = not supported (documented).

| Area / entry | cuda-qcu capability | sw-qsw status | Notes / SW evidence |
|---|---|---|---|
| ABI symbol surface | 51 symbols | OK | 51/51 exported; upstream ABI tests and SW 1/2/4-rank checks pass |
| Wilson dslash / test dslash | c64/c128, parity, phase, dagger | OK | LDM/DMA z-tile + span hop; SW 8³×16 c128 0.874 ms; L24 6-rank 9.0 ms; general 3×3 gauge fallback |
| Wilson BiCGStab / CG + Schur | c128/c64, MPI | OK | SW 2/4-rank and L24 production single source pass true residual; fused dot kernels |
| Laplacian | 3D, MPI | PARTIAL | Supported for grid[3]=1; time-split grid returns unsupported (upstream test_new_abi time grid: laplacian=1.0) |
| Stout / Gauss | single & multi-rank | OK | LDM kernels; multi-rank ghost halo; L24/L32/L48 production Stout verified |
| Clover make / inverse / apply | c64/c128, single & multi-rank | OK | block-diag compact path; multi-rank direct_out removes extended clover temp; L48 setup verified |
| Clover dslash / Dirac / reconstruction | S_p contract | OK | Schur contract aligned; warm start params[57]; true-residual fail-closed |
| Clover BiCGStab / multi-RHS | fused mrhs / mixed precision / batches | PARTIAL | single-RHS c128 + opt-in C mixed c64/c128 (1.65× on L24, Job 11866162); multi-RHS entry exists but calls RHS sequentially and ignores `rhs_tile` (no shared batch kernels); M1-M8 plan in task book (fused batch dslash/Clover LDM, lockstep/block Krylov, mixed multi-RHS) |
| Base MG transfer / coarse / wide / A-coarse solve | LDM + MPI halo | IMPL | Core kernels implemented/validated on small lattices; coarse-grid Clover-MG solve not wired |
| Strict-MG restrict/prolong/coarse/onsite/join/prepare/reconstruct/fine MATPC | MPI, recursion | IMPL | Kernels + multi-rank halos implemented; upstream strict checks 1/2/4-rank pass; no production stencil assets |
| Strict Init/End/VCycle/FGMRES | recursive levels, FGMRES | IMPL | Implemented and small-lattice validated; not yet driving Clover production |
| Clover MG lifecycle / preconditioner / multi-RHS | real coarse MG, fine64/coarse_c64, MR/FGMRES smoothing | PARTIAL | Lifecycle/verify/preconditioner entries delegate to fine-grid Clover BiCGStab; two-level wide FGMRES + tagged builder validated on small/large lattices (L24 E8 stencil 10.1s, solve profiling coarse 63%, random null convergence slow); M4 batched MG/mixed MG planned |
| Local/transition stencil builder | windowed/colored GPU builder, multi-rank | PARTIAL | 23-argument KUPL ABI + left extension; single-rank full-grid spawn + host contraction; no production windowed slave builder |
| Null-vector builder / block-local CGS2 | inverse iteration / orthonormalization | IMPL | Implemented and small tests pass; not connected to production MG setup |
| Mixed precision / coarse c64 / fine64 | c64 Krylov + c128 reliable residual, coarse c64 | PARTIAL | C opt-in mixed driver (c64 solve + c128 residual refinement) verified on L24 1.65× (Job 11866162); no multi-RHS mixed, no MG fine64/coarse_c64 assets yet; M3/M6 planned |
| Tuning / cache / runtime knobs | solver/MG tuning cache | PARTIAL | No tuning cache; env tolerance knobs only in mixed driver |
| Multi-rank Stout/Clover halo | kernel-local GPU halo | PARTIAL | Host extended ghost halo; free of clover_ext via direct_out, but not kernel-internal overlap |
| Performance parity L24/L32/L48 | AC9R stab88 reference | GAP | L24 ~1.49× improved mixed still far from AC9R; L32/L48 frozen by L24-first gate |

## torch-qcu → torch-qsw

`pyqsw/qsw/torch_backend.py` is currently a compact reference subset (~613 lines).

| Upstream torch-qcu area | torch-qsw status | Missing / notes |
|---|---|---|
| Wilson dslash / Schur / Wilson BiCGStab / CG | OK (basic) | Host eager reference with SWDNN=OFF / SWT_BLACKLIST |
| Laplacian | OK (basic) | Reference operator |
| Clover make/inverse/apply/split | OK (basic) | Faddeev–Leverrier inverse, parity split |
| Stout smear | OK (basic) | Stout projection/exponential; no Wuppertal smear |
| Distributed rollout / MPI context / linalg helpers | MISSING | No multi-rank torch context or block/batch dot helpers |
| Multigrid / Strict-Galerkin / hierarchical tools | MISSING | No build_strict_galerkin, hierarchical or MG solver modules |
| Mixed/block Krylov, GMRES, CA-GCR, CACG, two-stage, Lanczos, multishift, eigen | MISSING | Only basic single-source BiCGStab/CG present |
| matul / einsum / tuning / session utilities | MISSING | No GPU/CPU matmul utility or tuning helpers |

## Closure requirements

1. Maintain per-entry status and link every OK/IMPL claim to SW Job IDs and logs.
2. Prioritize high-impact fallback/missing items: real Clover-MG path, mixed precision
   integration with sparse/coarse assets, multi-RHS shared kernels, torch reference coverage.
3. Record SW-utilization KPIs and local confidential SW documentation absorption progress in
   the task book (`logs/v20261225.txt`); do not copy confidential contents into public docs.
4. Per the 2026-12-25 hard gate, all performance iteration stays on L24 until the L24
   cuda-qcu performance gate is met; L32/L48 production tests remain frozen until then.

> Latest update (2026-12-25): LDM pool raised to maximum runtime-safe 225024 B, DMAs bounded to <=32 KiB chunks, swgcc slave symbol-length/DMA constraints documented; L24 two-level MG prototype and builder run correctly, performance gate not yet met, L32/L48 remain frozen.

> Latest update (2026-12-25 09:03): L24 MG profiling shows coarse stage ~63% of solve and scalar-double inner compute as the wide-kernel bottleneck (line-streaming DMA cut calls ~12x but coarse 3.27->3.09s); `nu_post=0` skip optimization reduces solve 5.65->4.98s. Multi-RHS/mixed acceleration plan M1-M8 (fused batch dslash/Clover LDM, lockstep/block BiCGStab, mixed multi-RHS, batch MG, native c64/SIMD) is recorded in task book §4.E.

> 2026-12-25 11:15 update: L24 12-core-group (2 nodes x 6 MPE, grid (6,1,1,2)) production mixed single-source Job 11892578 reaches solve 18.303 s / total 30.693 s / true residual 3.105e-9 (6-core-group single node 29.420 s solve; 1.61x speedup). A single compute node exposes 6 core groups; 12 core groups require 2 nodes.
> 2026-12-25 11:55 update: RHS-lane qsw_v8 (8 RHS floatv8 lanes) is implemented and small-lattice verified (Job 11893470); L24 12-core-group batch8 profiling (2it call: dslash 0.287s, Clover 0.024s, vecdot 0.510s, prep 0.137s, recon 0.123s) shows Clover ~3x/RHS faster but dslash halo/source traffic scaling and scalar vec/dot dominate, so v8 stays opt-in (`PYQSW_MRHS_V8=1`) and default remains the 12-core-group single-source path.
> 2026-12-25 12:05 update: L24 24-core-group (4 nodes x 6 MPE, grid (3,1,1,8), local (8,24,24,8)) production mixed single-source Job 11895282 reaches solve 12.372 s / total 19.602 s / true residual 2.525e-9 / 767 iterations (2.38x over single-node 6 core groups, 1.48x over 12 core groups); time-split topologies reduce per-rank halo while respecting LDM caps.
> 2026-12-25 13:50 update: L24 production mixed single-source best is 48 core groups (8 nodes x 6 MPE, grid (6,1,1,8)) with hybrid tiling, own-source LDM reuse, phase-1 x-span cap 256 and Clover apply register tiling: Job 11900138 with CORR_ATOL=5e-5 reaches solve 6.450 s / total 11.879 s / true residual 3.589e-9 / 693 it (4.56x over single-node 6 core groups; L24 gate ~3.23 s still ~2x away).  Negative results reverted: small-chunk DMA load balancing, phase-1 async iget gathers.  Remaining gap requires low-mode/multilevel MG to cut the ~700 BiCGStab iterations and further DMA traffic reduction.
> 2026-12-25 16:00 update: Actual 12-source L24 production run at 48 core groups (8 nodes x 6 MPE, grid (6,1,1,8), fused dslash+Clover + TGC, CORR_ATOL=5e-5; Job 11909032): solve 78.533 s (6.544 s/source), total 84.990 s, max true residual 4.461e-9 (<5e-9 all 12 sources, fail-closed pass), iterations 638-1073.  Against the 47.492 s 12-source gate this is 1.79x; the remaining gap requires low-mode/MG iteration reduction or new memory-traffic/synchronization breakthroughs.

> 2026-12-25 19:00 update: Verification policy tightened to a function-by-function port of PyQCU/PyQCD with L8 numerical differential tests against kupl-qcu/torch-qcu (and PyQCD references).  Previous MG conclusions based on random null vectors (nv_iters=0) and the first E4/nv_iters=1 test are not equivalent to CUDA-qcu Legacy-MG; MG components (null inverse iteration, CGS2, restrict/prolong, tagged 33-point stencil, wide coarse operator, coarse Krylov, fine MATPC, smoothing/V-cycle/FGMRES) are now enumerated for component-wise L8 alignment before further performance claims.

> 2026-12-25 18:55 L8 functional parity (first items): MG `local_orthogonalize`, `restrict`, `prolong` (c64, L8 8^3x16, E4, e12, coarse4^4; Job 11919377) match the `pyqcu.torch.tools._multigrid` reference to c64 rounding: ortho norm 32.0000000007 vs 32.0000001272 with projection differences ~4e-7; coarse/prolong likewise ~1e-7 relative; Gram maxerr 7.153e-7 vs 8.345e-7.  Remaining MG components (null builder, tagged 33-point stencil, wide coarse dslash, coarse Krylov, fine MATPC, smoother/V-cycle/FGMRES), c128 checks, and PyQCD/einsum parity are next in the L8 differential matrix.

> 2026-12-25 19:05 L8 functional parity: wide 33-point coarse dslash `applyMultigridCoarseDslashWideQsw` matches `pyqcu.torch.tools._multigrid.apply_stencil` (L8, c64, E4, coarse 4^4, seed 301-305; Job 11919622): norm 2.397334099641e+02 vs 2.397334094296e+02 (rel 2.2e-9), projections within ~1.7e-7.

> 2026-12-25 19:20 L8 functional parity (continued): c128 `local_orthogonalize`/`restrict`/`prolong` match torch to printed precision (Gram maxerr 1.554e-15, Job 11919927); base coarse dslash matches torch `apply_stencil(hop_nn, diag=0, sit, v)` (norm rel 1.8e-9, Job 11920090); coarse BiCGStab matches a same-algorithm numpy reference (4 iterations both, solution norm rel 1.6e-8, A*x rel 1.9e-8, Job 11920312).

> 2026-12-25 19:30 L8 functional parity (builders): with a clean environment (no leftover experimental `PYQSW_*`/`MG_*` variables; `PYQSW_MG_NULL_SMOOTH` was found set to 10 and caused a 12% false mismatch), the L8 c64 E4 Gauss+Clover probe (Job 11920835) gives block Gram error 7.153e-7 for ``applyMultigridBuildNullVectorsQsw`` (nv_iters=2), null residual ||Sv||/||v|| 0.863-0.866 vs 1.034 random, and `applyMultigridBuildStencilTaggedQsw` matches exact Galerkin P^H S P to 3.58e-7..3.93e-7 across 4 random coarse vectors. The null builder now also overrides the inner solver atol with nv_tol and restores it, matching CUDA.

> 2026-12-25 19:40 L8 functional parity: c128 full MG chain (null builder nv_iters=2 + tagged 33-point stencil + wide coarse BiCGStab + two-level FGMRES) passes on L8 c128 E4 (Job 11921498): block Gram error 1.998e-15, exact Galerkin P^H S P relative difference 1.048e-12, FGMRES 7 iterations true Dirac residual 2.973e-9.

> 2026-12-25 19:45 L8 MG convergence at production parameters (mass -0.277, csw 1.160920226, anti-periodic time; Job 11921577): plain Clover BiCGStab 8 iterations (true rel 1.55e-7); two-level wide FGMRES with E4/E8 and nu_pre=nu_post=2, coarse tol 1e-3 converges in 4 iterations (true rel 1.40e-7). Earlier L24 MG negatives are attributed to leftover environment contamination (`PYQSW_MG_NULL_SMOOTH` etc.) and are being re-tested clean.

> 2026-12-25 19:50 L8 functional parity: physical `applyMultigridPhysicalProlongQsw`/`RestrictQsw` match the CUDA `apply_multigrid_a.cu` formula reference at L8 (E2,e3,4^4,coarse 2^3x1; Job 11922699): c64 norm rel <= 8.3e-8, c128 matches to printed precision, adjointness 1.4e-6 (c64) and 1.776e-15 (c128).

> 2026-12-25 20:40 Local PyQCD/PyQSW einsum parity: 278/278 checks pass across 15 equations, 4 dtypes (f32/f64/c64/c128), 4 optimize modes, contract_path/contract_expression/shared_intermediates/shape_only/format_const/query_specialization (PyQSW intentionally defaults specialize_enabled=False; other fields match). SW remote verification is temporarily blocked because both screen SSH sessions were reset and require re-login.

> 2026-12-25 20:05 Implementation fixes (pending SW re-verification after screen reconnect): wide two-level MG FGMRES now applies the same unpreconditioned odd Schur operator S and prepared RHS as CUDA Legacy-MG (`fine_dslash_op`/`setup_b__o`), fixing a mismatch with the S-based tagged Galerkin stencil; local block CGS2 was rewritten to a single-column LDM streaming kernel (matching CUDA shared-memory strategy), and tagged contract/demux were extended beyond E=16 with column-streamed demux RHS (LDM ~35 KB), enabling the CUDA best_mg E=20 / 4^4-block configuration. Local C harness validated the streaming ortho kernel (c128 Gram maxerr 1.33e-15, in-place identical). Remote L8/L24 re-tests are pending restoration of the SW screen SSH sessions (both reset at 20:12; old credentials rejected).
