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
| Laplacian | 3D, MPI | N/A for grid[3]!=1 (aligned) | 3D plan -2 Laplacian has T=1 and upstream CUDA/DCU communicates only x/y/z faces; t-split process grid has no 3D slab meaning. SW supports grid[3]=1 (single/multi-rank) and fails closed on grid[3]!=1, matching upstream semantics. |
| Stout / Gauss | single & multi-rank | OK | LDM kernels; multi-rank ghost halo; L24/L32/L48 production Stout verified; native Gauss and Stout nonuniform 6-rank grid(2,1,1,3) bit-identical to single-rank global references (Jobs12002840/12004909 maxdiff0) |
| Clover make / inverse / apply | c64/c128, single & multi-rank | OK | block-diag compact path; multi-rank direct_out removes extended clover temp; L48 setup verified; nonuniform all-even 6CG grid(2,1,1,3) validated L24/L32 real gauge (Jobs11998298/11999757, inv~1e-16 finite) |
| Clover dslash / Dirac / reconstruction | S_p contract | OK | Schur contract aligned; warm start params[57]; true-residual fail-closed |
| Clover BiCGStab / multi-RHS | fused mrhs / mixed precision / batches | PARTIAL (functional multi-RHS/mixed aligned; c64/c128 plain single-rank and arbitrary 4D splits batched/default-on; mixed multi-RHS workspace+compact4 reuse optimized, remainder pending) | Single-RHS c128 + opt-in C mixed c64/c128 (1.65x on L24, Job 11866162); multi-RHS entry `rhs_tile=1/2` matches per-source solves maxdiff=0 on L8/L16 single/2/4-rank + time-split c128/c64 (Jobs 11975654/11976258/11976544/11976640/11977938); mixed c64/c128 reliable update verified L8/L16 1/2/4-rank/time-split (Jobs 11976037/11978566/11982563/11983605/11983756/11983820/11985409/11985526/11985700, reldiff ~2-8e-9); B=4 all-in (incl. per-source init/end/residual checks) speedup 1.85-2.34x, but isolated solve-only speedup is 0.881-0.966x: generic plain driver is serial per RHS (rhs_tile ignored); only mixed path uses tiled c64 batch kernels; shared plain batch kernels (M1-M3) pending (SW Jobs 11991668/11990717/11990771, maxdiff0); L16 single-rank mixed B=4 Job12000692: tile1 solve-only0.725/all-in1.463, tile2 0.888/1.799, its[11,11,11,11], rel3.301e-10, maxdiff0.0; L16 single-rank plain c128 B=4 Job12000792: tile1 solve-only0.939/all-in1.858, tile2 0.941/1.837, its[9,9,10,9], rel7.256e-9, maxdiff0.0; after reusing solver-computed true residual in plain multi-RHS driver (no duplicate Dirac per RHS): Job12005300 L16 c128 tile1/2 solve-only0.988/0.988 all-in1.953/1.928; Job12005351 L8 c128 solve-only0.968/0.973 all-in1.963/2.023 and c64 solve-only1.018/1.014 all-in2.457/2.438 (same its/rel/maxdiff0); mixed multi-RHS also reuses converged round residual (Job12005808 L16 B=4 tile1/2 solve-only0.755/0.928 all-in1.524/1.880, its[11,11,11,11], rel3.301e-10, maxdiff0.0); single-source mixed reuses converged round residual too (Job12006156 L16 B=4 per-source mixed solve_total2642.7→2527.1ms and2597.0→2482.8ms, ~4.4% faster, multi absolute unchanged); L16 2/4-rank mixed multi-RHS B=2 Jobs12006606/12006744: 2-rank x-split c128 tile1/2 1105.0/720.2ms its[11,11] rel3.401e-10 maxdiff0.0, c64 plain 315.9/314.8ms its[7,7] rel2.736e-7 maxdiff0.0; 4-rank xz-split c128 tile1/2 1118.0/931.4ms its[11,11] rel3.999e-10 maxdiff0.0, c64 plain 508.9/509.4ms its[7,7] rel2.801e-7 maxdiff0.0; plain multi-RHS per-call compact Clover-inverse packing cache + 9-vector workspace reuse (Jobs12011625/12011728/12012163/12012209, library 1520252 B sha256 b16ccc4f…b813ff): L8 c128 solve-only1.117/1.131, c64 1.154/1.152, L16 c128 1.349/1.352 (multi2064.9/2058.1ms vs single solve_total2784.6/2781.6ms; pack-cache-only1.219/1.223), all-in2.356-2.803, maxdiff0.0/its/rel unchanged; 2026-12-27 M1 first step: c64 row-major batch compact Clover kernel (compact=3) + opt-in `PYQSW_MRHS_C64_BATCH=1` lockstep plain path, library 1528881 B sha256 9709b465…81de (direct planar I/O + workspace cache): L8 c64 multi81.56/73.18ms vs generic97.33/97.40ms (cold -16%/warm -24.8%, solve-only1.372/1.516, maxdiff1.192e-6), L16 c64 multi967.08/830.90ms vs generic1047.18/1028.81ms (cold -5.6-7.7%/warm -15-19%, solve-only1.536/1.788, maxdiff0.0); default stays generic (maxdiff0 gate); L16 mixed regression unchanged (Job12015611, its11 rel3.301e-10 maxdiff0); mixed multi-RHS reuse optimized (workspace cache + row-major compact4/B=1 site-major), A5/A6 etc remain; 2026-12-27 follow-up: mirrored single-source early alpha half-step check, eliminating L8 maxdiff (1.192e-6 -> 0), default-on single-rank plain c64 lockstep (`PYQSW_MRHS_C64_BATCH=0` falls back to generic), production library 1528881 B sha256 9d4c5ed7…94de0, L8 B=4 c64 81.20/72.79ms (solve-only1.361/1.521), L16 968.51/835.43ms (solve-only1.535/1.777), L8 B=2/B=8 maxdiff0 (Jobs12018052/12018105/12018166/12018258/12018405), c128 unaffected |
| Base MG transfer / coarse / wide / A-coarse solve | LDM + MPI halo | IMPL | Core kernels implemented and validated on small/2/4-rank cases (L16 4-rank time-split Jobs 11990917/11990983: Galerkin1.595e-11/4.829e-7, direct diff0, V-cycle2.343e-16/1.171e-7); nonuniform 6-rank L16 grid(2,1,1,3) tagged stencil/demux uses MPI-allgathered axis origins/global extents (Job12002157 Galerkin c64 rel4.870e-7, mixed solve rel3.541e-14, V-cycle deterministic; uniform regression Job12002238 rel3.721e-7/2.153e-14); nonuniform batch wide-MG now defaults to fused (2026-12-27: axis-separable fine/coarse blocks; per-RHS native coarse tol stopping; B2 0.698s vs sequential 0.771s, B8 1.898s vs 3.086s, true_rel3.541e-14/3.552e-14, Jobs12028892/12028950/12028988); `QswCoarseNbCache` generalized to variable gather offsets / peer tables and variable-size P2P exchange (host variable-offset replicated path opt-in `PYQSW_MG_COARSE_HOST_NONUNIFORM=1`); batch coarse adds per-RHS relative-residual early stopping (coarse_its 44 -> 6); nonuniform B<=2 disables v8; uniform L8 single/2-rank MRHS regressions PASS (Jobs12028670/12028790); tagged builder batched S application (apply_chunk=4, batch dslash/compact3 Clover) lowers L16 nonuniform stencil 0.932-0.939 -> 0.800-0.807 s (-14.5%), L8 2-rank 0.212 -> 0.151 s (-28.8%), L8 c128 0.323 -> 0.271 s (-16.1%) with bit-identical numerics (Jobs12030160/12030225/12030291/12030337); wider halo/neighbor-block cache optimization pending |
| Strict-MG restrict/prolong/coarse/onsite/join/prepare/reconstruct/fine MATPC | MPI, recursion | N/A (deprecated) | Upstream strict-MG path is deprecated per 2026-12-26 user instruction; no longer ported/aligned (historical kernels kept, frozen) |
| Strict Init/End/VCycle/FGMRES | recursive levels, FGMRES | N/A (deprecated) | Upstream strict-MG path deprecated per 2026-12-26 user instruction; no longer ported/aligned |
| Clover MG lifecycle / preconditioner / multi-RHS | real coarse MG, fine64/coarse_c64, MR/FGMRES smoothing | PARTIAL (2-level true MG routed) | Old lifecycle/preconditioner/group/multiRhs entries route levels=2 through native wide-MG/true V-cycle (L8/L16 single/2/4-rank c128/c64 PASS, exact Galerkin/direct wide-MG/BiCGStab/Dirac residual aligned; levels=1 fine-only reference; levels>2 fail-closed; mixed fine64/coarse_c64 V-cycle aligned L8/L16 single-rank; compact+full-time verify); two-level wide FGMRES + tagged builder validated on L24/L32/L48 setup; mixed fine c128 + coarse c64 2-rank x-split and 4-rank xz-split verified L16 (Jobs 11991131/11991253: Galerkin5.44e-7/6.17e-7, old its2 true_rel3.45e-14/3.53e-14, deterministic V-cycle); mixed 6-rank nonuniform L16 grid(2,1,1,3) PASS after tagged-builder/demux nonuniform origin fix (Job12002157: Galerkin4.870e-7, old its2 true_rel3.541e-14, V-cycle deterministic; Job12002238 uniform L8 regression); nonuniform fused batch wide-MG default enabled with B2/B8 1.10x/1.626x vs sequential fallback (Jobs12028892/12028950/12028988); uniform L8 2-rank mixed MRHS regression Job12028790 PASS; fine c64/coarse c128 reverse fails closed (host dtype check) |
| Local/transition stencil builder | windowed/colored GPU builder, multi-rank | IMPL (aligned builders; perf pending) | 23-argument KUPL ABI + left extension; distributed tagged 33-run Galerkin builder (deterministic global tag + Cholesky demux, single/2-rank exact builder rel~1e-15 c128); local/windowed vs tagged 2-rank x-split matched (c64/c128; Job 11985812), block4/degenerate extent/local/transition probes aligned; remaining degenerate odd-local extent stays fail-closed consistent with upstream PyQCU parity even-local requirement (A9 retargeted to all-even 6CG grid); dedup/memory/perf quantification remains |
| Null-vector builder / block-local CGS2 | inverse iteration / orthonormalization | OK/IMPL | Implemented and connected to production MG setup; L8/L16/L24/L32/L48 builder runs validated (E2/E4/E8+block variants); degenerate odd-local extent fail-closed consistent with upstream even-local requirement; A4 further performance optimization remains |
| Mixed precision / coarse c64 / fine64 | c64 Krylov + c128 reliable residual, coarse c64 | PARTIAL | C opt-in mixed driver (c64 solve + c128 residual refinement) verified on L24 1.65x (Job 11866162); Clover BiCGStab mixed verified L8/L16 single/2/4-rank/time-split (reldiff ~2-8e-9); Legacy-MG fine64/coarse_c64 mixed V-cycle aligned L8/L16 single-rank (Jobs 11982447/11982492); mixed Legacy-MG multi-rank 2/4-rank verified (Jobs 11991131/11991253); fine c64/coarse c128 reverse fail-closed |
| Tuning / cache / runtime knobs | solver/MG tuning cache | N/A (CUDA tuning) / SW env+cache audited | Upstream by_cuda tools.tune/QcuSession/block-size tuning are CUDA host-specific (A8 audit); SW internal wide-MG/mixed caches and env switches audited with clean-environment production runs; tolerance knobs in mixed/MG drivers |
| Multi-rank Stout/Clover halo | kernel-local GPU halo | PARTIAL | Host extended ghost halo; free of clover_ext via direct_out; multi-rank Stout/Clover/Gauss verified on L8/L16/L24/L32/L48; nonuniform even T split 6CG grid(2,1,1,3) verified on L24/L32 real gauge and L8/L16 independent refs (Jobs11997653/11997974/11998298/11999757); kernel-internal overlap/async not implemented |
| Performance parity L24/L32/L48 | AC9R stab88 reference | GAP | L24 ~1.49× improved mixed still far from AC9R; L32/L48 frozen by L24-first gate |

## torch-qcu → torch-qsw

`pyqsw/qsw/torch_backend.py` is the torch reference backend (basic operators plus Wuppertal/Stout smear, Eexyzt contraction, SU(3) gauge generator/checker, lattice sources, local linalg/stencil/transfer/null-vector builders, Wilson/Clover public APIs and Hopping/Sitting/Operator/LinearOperator classes, local API control drivers, HDF5/hierarchical cache; MR, FGMRES, CACG, multi-shift CG, generic/block BiCGStab, two-stage, TR-Lanczos/CA-GCR/Laplacian eigenpairs, mixed-precision BiCGStab single/batch and mixed MG V-cycle classes; distributed roll context with global reductions, LegacyMultigrid hierarchy/cached assets/batched driver, and optional TileLang matmul surface).  Strict-MG/strict builders remain frozen N/A (deprecated).

| Upstream torch-qcu area | torch-qsw status | Missing / notes |
|---|---|---|
| Wilson dslash / Schur / Wilson BiCGStab / CG | OK (basic + distributed parity/batch) | Host eager reference plus give_wilson/give_wilson_eo/oe, give_hopping_plus/minus, give_wilson_plus/minus, HoppingTorch/OperatorTorch; parity_only release and coarse-Galerkin P^H D P branch aligned with upstream (44/44 diff=0); distributed roll context wired into Hopping/Operator/apply_stencil with global-boundary phase gating, batch parity hops aligned to upstream `_parity_batch_hop`; fake 2-rank x/t-split compact parity and Hopping/Operator diffs 0; real SWPyTorch 2-process parity/batch PASS (Jobs11998906/11999292) and compact parity x/t-split all 8 methods maxdiff=0 PASS (Job12008580); 8x4x4x8 (1024-site) 2-MPE compact parity 16/16 maxdiff=0 PASS (Job12026434); standard L8 8x8x8x16 (8192-site) 2-MPE 16/16 maxdiff=0 PASS (Job12027130); L16-scale pending |
| Laplacian | OK (basic) | Reference operator, gamma/gamma5/gamma_gamma constants; single-rank laplacian_eigenpairs reference |
| Clover make/inverse/apply/split | OK (basic) | Faddeev–Leverrier inverse, parity split, parity t/2 layout helpers, SittingTorch, upstream-compatible parameter ordering and give_clover_ee/oo |
| Stout smear | OK (basic) | Stout projection/exponential and single-rank Wuppertal Gaussian smear |
| Distributed rollout / MPI context / linalg helpers | OK (fake/2-rank + real SWPyTorch 2-process full/parity/batch; L16-scale pending) | Ported upstream `_mpi_roll` (RollContext/activate/deactivate/distributed_roll/global_shape/local_coordinate/face_tag/roll); vdot/vdot_many/norm/norm_many/block_vdot/batch_vdot/batch_norm2 use the active context communicator Allreduce (one packed collective, fail-closed without mpi4py); fake 2-rank tests match global reference (<1e-12) and upstream tools (diff=0); real SWPyTorch independent 2-MPE-process LegacyMultigrid full-field/parity/full-batch/parity-batch all PASS on 4^4 (Jobs11998906/11999292: file Sendrecv/Allreduce/Barrier + RMS_RANK/SJOB_STASK_NUM; global residuals1.87e-5/3.79e-5/1.87e-5/3.79e-5 finite; functional adds work around SWPyTorch complex `+=` dispatch failure) and L8-size 8^3x8 2-rank full-field PASS (Job12000507: local(4,8,8,8), init37.7s/solve8.4s/it3, global residual2.01e-7 finite); standard L8 8^3x16 (8192-site) 2-rank PASS (Job12027333: local(4,8,8,16), init71.64s/solve10.98s/it2, global residual1.93e-5 finite); 2-rank fgmres outer executes finite and matches local-CPU non-converged behavior at max_iter6 (Job12006326 rel7.13e-1/5.05e-1 vs CPU7.13e-1/5.10e-1); real-process L16-scale runs pending; build_stencil remains single-rank like upstream |
| Multigrid / Strict-Galerkin / hierarchical tools | PARTIAL (Legacy core/cached/batch aligned; ranked/slab HDF5 cache tools ported; real 2-process full/parity/batch PASS; L16-scale pending) | local_orthogonalize/restrict/prolong (single+batch), apply_stencil, build_stencil, give_null_vecs, mixed MG V-cycle/cycle preconditioner; LegacyMultigrid core (init/cycle BiCGStab+coarse correction/CA-GCR/FGMRES/V-cycle/warm/parity), cached/lazy coarse operators, Mapping/global-HDF5 coarse assets, batched solve_batch driver, absolute-tolerance oracle, multi-level 3-level and standard L8 8^3x16 dof[12,24] direct upstream diffs 0.0; fake 2-rank full/parity/batch solves pass global residual; real SWPyTorch independent 2-MPE-process full-field/parity/full-batch/parity-batch all PASS on 4^4 (Jobs11998906/11999292 residuals1.87e-5/3.79e-5/1.87e-5/3.79e-5 finite) L8-size 8^3x8 2-rank full-field PASS (Job12000507 residual2.01e-7 finite; file comm); standard L8 8^3x16 (8192 sites) 2-rank PASS (Job12027333 init71.64s/solve10.98s/its2/rel1.93e-5 finite); `pyqsw.tools._legacy_mg_cache` ported (global/ranked-slab HDF5 writer/reader/manifest/patch/validate, roundtrip+upstream assemble diff0, 84 local tests); real L16-scale pending; strict-MG/local-windowed strict builder N/A (deprecated) |
| Mixed/block Krylov, GMRES, CA-GCR, CACG, two-stage, Lanczos, multishift, eigen | PARTIAL | Implemented MR/FGMRES/CACG/multishift/generic BiCGStab/block BiCGStab/two-stage/TR-Lanczos/CA-GCR/mixed_bistabcg single+batch; TorchBiCGStabDriver/TorchCGDriver control-plane drivers; LegacyMultigrid batched driver (solve_batch_tensors/solve_batch_sources, BiCGStab/FGMRES) and distributed global reductions aligned (c64 L8/batch/fake-MPI diff 0); remaining real SW-MPI torch and L16-scale comparisons |
| matul / einsum / tuning / session utilities | PARTIAL (matul surface present; CUDA tuning/session N/A) | Eexyzt_exyzt2Exyzt contraction helper, SU(3) gauge generator/checker, lattice source generators, HDF5 tensor save/load and hierarchical RAM/disk cache; optional TileLang surface TileLangUnavailable/matmul_gpu/matmul_cpu/Eexyzt alias with PrimFunc factory or fail-closed; pyqcu.tools.tune/QcuSession are CUDA host tuning/session N/A per A8 audit |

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

> 2026-12-25 21:10 SW screens restored; Job 11926114 confirms L8 c64 E=20/4^4-block S-basis full chain: null 2.284 s, tagged stencil 3.130 s, Gram 2.325e-6, exact Galerkin 4.783e-8; FGMRES with mu_pre=0/mu_post=20/coarse 8 it converges in 1 iteration (true rel 1.660e-7).

> 2026-12-25 21:20 L8 core-operator parity: Wilson hopping (anti-periodic T), Laplacian, Stout (dir_ignore 4/3, quda), Clover make/inverse all match torch-qcu L8 references (Job 11929648; c64 rel <= ~1e-8, c128 match to printed precision). The null builder now relaxes the inner-solver residual gate only internally like CUDA (`g_mg_null_relax`), while standalone solves remain fail-closed.

> 2026-12-25 21:30 L24 clean S-basis MG (E4/4^4-block, nv3, mu_pre=0/mu_post=20, coarse 8 it; Job 11931007): null builder 74.37 s, stencil 4.05 s, FGMRES 20 iterations (true rel 5.95e-5, conv=0 at tol 1e-5) solve 11.69 s; profile coarse=0.955 s/post=9.626 s; coarse block-4 cost dropped from ~60 s to 0.955 s, and c64 floor requires mixed fine64/c128 MG later.

**Multi-RHS MG / v8 / batch coarse synchronization status (2026-12-26 00:48):**
- L8 batch validation (Job 11943578, n_rhs=2, v8+hybrid+batch coarse):
  iterations `[1,1]`, converged `[1,1]`, true rel `1.315e-7/1.311e-7`,
  maxdiff vs single `8.121e-8`, finite.
- L24 48CG B=8 best (Job 11943579, `_g6118`, E4/block4/nv3/post20, tol 1e-8):
  8/8 converged in 60-62 outer iterations, true rel `2.783e-9..5.321e-9`,
  solve 29.709 s, per-source 3.714 s, total 43.131 s.
- L24 48CG fused+hybrid A/B (Job 11943771, `PYQSW_V8_FUSE=1`): solve
  31.638 s / per-source 3.955 s (slower; keep fusion off by default).
- L24 48CG single-source referenced baseline: solve 7.493 s (61 its,
  rel 4.723e-9).  4-source mixed multi-RHS BiCGStab control (Job 11939066):
  per-source 6.014 s (no effective batching).
- New env/API: `applyCloverWideMgFgmresBatchQsw`; `PYQSW_MG_NO_V8=1` disables
  the v8 fine path; `PYQSW_V8_FUSE=1` enables optional fused v8 Clover.
  Coarse batch uses `applyMultigridACoarseSolveBatchQsw` (host replicated
  Galerkin matvec + batched MPI allreduce/allgather).

## 2026-12-26 02:25-02:35 — v8 fused dot2 and half-spinor halo

- v8 Clover mode-1 fused dot2 (`QswCloverApplyArgs.dot_mode`, `PYQSW_V8_DOT=0`
  runtime fallback): L8 bitwise consistent; 48CG B=8 Jobs 11947522/11947867
  iterations/true residuals identical to before; same-binary A/B Job 11948409
  shows -0.543 s solve (post 15.366→14.877 s).  Probe section timing: LIME
  2.955 s, Stout 1.118 s, Clover 1.248 s, cache load 0.790 s, 8 residual checks
  6.482 s.
- v8 half-spinor halo compression (`v8_project_compact`/`v8_expand_compact`/
  `v8_color_hop`; face buffers 12→6 components/site): 4-rank grid (2,1,1,2)
  Job 11948998 vs old-library reference Job 11948704 has global relative
  difference 3.160e-10 with identical iterations/residuals; L8 Job 11949054
  bitwise consistent; 48CG B=8 Job 11949209 gives solve 25.564 s, per-source
  3.195 s (meets the 3.231 s gate), total 38.607 s with profile pre 1.576 /
  restrict 4.576 / post 11.908 / mat 3.918 / ortho 1.071 s; v8mpi halved
  4.372→2.211 s, v8p1 1.674→1.311 s, v8p2 5.208→4.888 s.
- Remaining 12-source gate needs 12-lane/dual-group solve, fresh null/stencil
  setup compression (E4 null ~16.3 s when uncached) and further post/mat/
  restrict/pre reduction; keep `PYQSW_MG_FINE64=1`, `PYQSW_V8_FUSE` off.

## 2026-12-26 02:58-03:05 — v8 MG transfer and coarse A/B

- v8 batch restrict/prolong (`qsw_mg_transfer_v8_slave`, 8 RHS lanes sharing
  scalar null vectors, eliminates host unpack/pack and 16 scalar spawns):
  4-rank Job 11950420 reldiff 3.455e-10 vs old reference; L8 Job 11950703
  bitwise consistent (scalar fallback path); 48CG B=8 Job 11950515 solve
  22.137 s, per-source 2.767 s, total 34.912 s; profile txr 0.285, txc 1.859,
  prolong+add 0.140, post 12.128, mat 3.874, pre 1.556, ortho 1.049 s.
- Coarse iteration A/B: `MG_COARSE_MAX_ITER=4` (Job 11950755) cuts coarse
  1.859→0.949 s but outer 62→68, solve 22.137→22.928 s; keep 8.
- Fresh null builder: nv1 1.56 s but outer 80 non-converged; nv2 7.73 s /
  stencil 0.76 s outer 70-71; nv3 tol 0.1 5.64 s outer 70-71; keep nv3 tol 1e-2.

## 2026-12-26 03:25 — conversion offload and coarse A/B

- Host transposes offloaded to `qsw_v8_conv_slave` (modes 0/1 c128, later 2/3
  c64): L8 Job 11951881 passes (maxdiff 8.601e-8); 48CG B=8 Job 11951941
  solve 19.365 s, per-source 2.421 s, total 33.338 s; pre 0.232, mat 2.769
  (includes unpack), post 11.900, coarse 1.846, restrict 0.288, prolong 0.138,
  ortho 1.049 s; v8dot 1.020, v8mr 1.316, v8vec 0.080 s.
- Coarse rho fusion (rs/rt in ts/tt allreduce): txc 1.859→1.854 s, showing the
  replicated allgathers dominate; kept with no regression.
- Host blocked transpose alone saved only 0.53 s (MPE ~1 GB/s memory bound).

## 2026-12-26 03:33 — v8 batched null builder fresh comparison

- L8 Job 11952229 passes (maxdiff 8.606e-8); 48CG fresh scalar Job 11952314:
  null 16.168 s, stencil 0.761 s, solve 19.260 s, per-source 2.407 s, total
  49.500 s; v8 null Job 11952454: null 11.955 s (-26.1%), stencil 0.762 s,
  identical outer iterations, true_rel 2.850e-9..5.057e-9, solve 19.387 s,
  per-source 2.423 s, total 46.021 s (with checks/save; ~39.5 s without).
- Batch4 control Job 11952570: solve 16.016 s, per-source 4.004 s; 12 sources
  as 8+4 ≈35.4 s solve (2.95 s/source) meets per-source gate; full protocol
  total still ~54.7 s vs 47.492 s, needing coarse neighbor exchange, null
  algebraic rnorm, and v8p2/time-face traffic reductions.

## 2026-12-26 03:45-03:55 — coarse exchange/streaming matvec, half-z, nu_pre=1

- `coarse_nb_exchange`: Job 11952959 bitwise identical its/residuals; coarse
  1.846→1.342 s, solve 19.022 s, per-source 2.378 s.
- Streaming `coarse_rep_matvec_c64`: Job 11953553 txc 1.336→1.222 s, solve
  18.864 s, per-source 2.358 s (bitwise identical).
- Half-z own-source reuse + `ldm_ext`: Job 11953232 bitwise identical, v8p2
  4.893→4.815 s, solve 19.026 s.
- `nu_pre=1` best Job 11953643: outer 59 all, solve 18.382 s, per-source
  2.298 s, total 31.588 s (with checks; ~25.1 s without).  `nu_pre=2` Job
  11953723: outer 57, solve 18.469 s (slightly slower); keep nu_pre=1.
- Final validation: 4-rank Job 11953806 reldiff 3.455e-10; L8 Job 11953841
  maxdiff 8.606e-8.

## 2026-12-26 04:35 — L24 12-source gate achieved (Job 11955629)

- time-face checkerboard subset packing (even Z, Gt>1): 4-rank Gt=2 Job
  11955123 reldiff 3.455e-10 identical fingerprint; 48CG Job 11955185
  bitwise identical, batch8 solve 18.656 s (v8p1 -0.448, v8mpi -0.517),
  batch4 Job 11955271 solve 16.324 s.
- Parameter sweeps: nu_pre=1/nu_post=28 best (Job 11954272 cached 17.572 s,
  45 outer); fresh null nv_tol=0.1 4.589 s; E8 Job 11954668 outer 40-41 but
  coarse 3.247 s (host E^2×4), slightly worse total than E4.
- **Gate run Job 11955629** (fresh, no cache save, MG_BATCH_SIZES=8,4,
  E4/block4/nv3/tol0.1, nu_pre=1/post28, 48CG): null 4.337 s, stencil
  0.778 s, 12/12 converged, true_rel 1.493e-9..4.960e-9, solve_total
  34.667 s, per_src 2.889 s ≤ 3.231 s; checks 10.145 s separately; raw
  total 56.577 s; prod_total_s 46.433 s ≤ 47.492 s (margin 1.06 s).
  Job 11955445 with cache save confirms (~47.13 s without save).
- Both L24 gates met; L32/L48 freeze can be lifted.

## 2026-12-26 04:45 — post-gate restart=20 tuning

- MG_RESTART=20 + tol0.1 cache + nu_pre=1/nu_post=28: batch8 Job 11956154
  its=48 all, solve 18.099 s, per-source 2.262 s; batch4 Job 11956237 solve
  15.598 s; estimated 12-source solve 33.697 s / 2.808 s per source and fresh
  protocol ≈45.46 s (margin ~2.0 s).  No source changes after stab2; next is
  L32/L48 production and cross-node validation preparation.

## 2026-12-26 04:50 — L32 64-core-group post-gate run (Job 11956595)

- grid (8,1,1,8), 64 ranks on 16 nodes x 4 ranks/node, local (4,32,32,8);
  E4/block4/nv3/tol0.1, nu_pre=1/post28/restart20, two-stage 8+4, no cache
  save.  12/12 converged (its 66/69, true_rel 1.359e-9..5.241e-9);
  solve_total 76.860 s, per-source 6.405 s, checks 12.144 s, prod_total
  96.594 s, raw 108.734 s.  Setup: load 5.168, Stout 1.821, Clover 1.214,
  null 7.808, stencil 1.216 s.  Compared with AC9R L32 mixed batch4
  (solve 77.501 s, per-source 6.458 s, total 88.033 s): solve/per-source
  slightly better but 64 core groups/16 nodes used and MG setup makes prod
  total 8.56 s higher; B7 single-node 6-core-group nonuniform grid and B6
  L48 large-Ht Clover make remain pending.

## 2026-12-26 05:00 — generalized coarse neighbor exchange

- `coarse_nb_exchange` derives peers from cached `nb_off[vol*33]` for arbitrary
  local coarse dims; validated on 4-rank grid(2,1,1,2) local coarse Xc=2,Tc=2
  (Job 11957161 reldiff 3.455e-10 identical) and L24 cached Job 11957235
  (bitwise identical its 48, solve 18.133 s).  L48 grid(6,1,1,12) 72CG
  structural support ready (v8 transfer 98 KB fits LDM; ~5.1 GB/rank for
  batch8 restart20, share_size>=12000); not submitted to conserve quota.

> 2026-12-26 05:05 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> (now 680 lines) adds `mr_torch`, matching upstream
> `pyqcu.torch.solver.mr` minimal-residual smoothing/iteration (p=A^dag r,
> Ap=A p, alpha=omega*<p,p>/<Ap,Ap>; x0/matvec_dag/omega/if_rtol/history,
> explicit dagger required for non-Hermitian operators).  Local torch smoke on
> a well-conditioned complex operator reached relative true residual 8.79e-13.
> Remaining missing torch-qsw modules: distributed/multi-rank context,
> multigrid/Strict tools, mixed/block Krylov/GMRES/CA-GCR/CACG/two-stage/
> Lanczos/multishift/eigen, matul/einsum/tuning helpers.

> 2026-12-26 05:10 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> (now 806 lines) adds `fgmres_torch` matching upstream
> `pyqcu.torch.solver.fgmres` (right-preconditioned flexible GMRES(m), complex
> Givens rotations, restart, x0/precond/if_rtol/history/stats; local torch
> smoke true residual 7.42e-12 unpreconditioned / 5.92e-12 preconditioned on
> a 32-dim complex operator; test_fgmres_torch_reference added).

> 2026-12-26 05:15 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> (now 967 lines) adds `cacg_torch` (s-step/MGS CA-CG with c128 Gram solve and
> reliable true-residual update) plus `multishift_cg_torch` and
> `multishift_cg_true_residuals_torch` (Jegerlehner multi-shift CG), matching
> upstream `pyqcu.torch.solver.{cacg,multishift_cg}`.  Local torch smoke:
> CACG rel 3.13e-15 on a 32-dim HPD complex operator; multishift true residuals
> 2.45e-11/6.99e-11/7.86e-11 for shifts [0,0.1,0.5];
> test_cacg_and_multishift_torch_reference added (40 tests).

> 2026-12-26 05:20 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `bistabcg_torch`, `bistabcg_history_torch` and `solve_two_stage_torch`
> matching upstream `pyqcu.torch.solver.{bistabcg,bistabcg_history,
> solve_two_stage}` (generic non-Hermitian BiCGStab with random default x0
> like upstream, deterministic history helper, two-stage c64-presolve +
> warm-started c128 correction with build_operator factory/report fields).
> Local torch smoke: BiCGStab rel 2.29e-12, history len 13 rel 8.05e-10,
> two-stage final rel 8.78e-11; test_bistabcg_and_two_stage_torch_reference
> added (41 tests).


> 2026-12-26 05:25 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `tr_lanczos_torch` matching upstream `pyqcu.torch.solver.tr_lanczos`
> (thick-restart Hermitian Lanczos with full reorthogonalization, Wu-Simon
> arrowhead restart, estimated/true residual gates, optional `atol` zero-mode
> floor and random-direction breakdown injection).  Local torch smoke: 24-dim
> Hermitian operator lowest-3 eigenvalues agree with `eigvalsh` to 3.7e-15 with
> true residuals <=1.0e-10; periodic 4^3 Laplacian with `atol=1e-8` returns
> zero mode 1.3e-15 and first excited 2.0 with residuals <=5.4e-15;
> `test_tr_lanczos_torch_reference` added (42 tests).


> 2026-12-26 05:30 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `ca_gcr_torch` matching upstream `pyqcu.torch.solver.ca_gcr`
> (communication-avoiding block GCR with right preconditioner, power basis,
> two MGS passes preserving the GCR preconditioner invariant, complex Gram
> solve with rank-decreasing retry, true residual per block and breakdown /
> divergence fail-closed stats).  Local torch smoke: 24-dim complex operator,
> block_dim=4, approximate preconditioner, true residual relative 9.44e-13 in
> 6 blocks/24 counted directions; `test_ca_gcr_torch_reference` added (43 tests).


> 2026-12-26 05:35 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `DEFAULT_MIXED_CHUNK = 70` and `mixed_bistabcg_torch` matching upstream
> `pyqcu.torch.solver.mixed_bistabcg` (sloppy low-precision BiCGStab chunks +
> high-precision solution accumulation, true-residual refresh, floor/stall
> handover to high-precision BiCGStab, breakdown fallback, report fields).
> Local torch smoke: 24-dim complex operator, chunk=8, c64 sloppy + c128
> high, independent true residual relative 1.41e-11 in 12 iterations / 2
> refreshes; `test_mixed_bistabcg_torch_reference` added (44 tests).


> 2026-12-26 05:40 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds local `block_vdot_torch` and `block_bicgstab_torch` matching upstream
> `pyqcu.torch.solver.block_bicgstab` (block-Krylov `[a,a]` coefficients and
> conservative diagonal variant, SVD-deflated small-system solve, convergence
> locking with true-residual confirmation, residual replacement, trace/stats
> return shape).  Active coefficient state is sized to the initial active RHS
> set so already-converged zero right-hand sides remain excluded.  Local torch
> smoke: 4-RHS 24-dim HPD operator converges with relative true residuals
> <=9.8e-11 in 41-43 block iterations and <=4.7e-11 in 13 diagonal-variant
> iterations; zero-RHS locking validated; `test_block_bicgstab_torch_reference`
> added (45 tests).


> 2026-12-26 05:45 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds local reduction helpers `batch_vdot_torch`/`batch_norm2_torch`, the
> independent-per-RHS `_batched_bicgstab_torch`, and
> `mixed_bistabcg_batch_torch` matching upstream
> `pyqcu.torch.solver.mixed_bistabcg_batch` (active-block matvec_batch sloppy
> chunks, per-column locking/handover/high fallback, report fields).  Fixes
> initial already-converged columns' `stop_reasons[i] = "zero_or_initial"`
> indexing and rejects non-callable `matvec_batch` robustly.  Local torch
> smoke: 4-RHS 24-dim complex operator converges in 12 iterations / 1 refresh
> / 1 high fallback per RHS with independent relative true residuals
> <=7.9e-11; zero-RHS column keeps 0 iterations and reason
> `zero_or_initial`; `test_mixed_bistabcg_batch_torch_reference` added (46 tests).


> 2026-12-26 05:50 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds MG tool references `local_orthogonalize_torch` (block-local CGS2,
> 10-dim blocked layout), `restrict_torch`/`prolong_torch`,
> `restrict_batch_torch`/`prolong_batch_torch`, `block_norm_many_torch`, and
> duck-typed `MixedPrecisionVCycle_torch`/`LegacyCyclePreconditioner_torch`
> matching upstream mixed-MG classes.  Local torch smoke: block orthonormality
> error 2.2e-16; c64 restrict/prolong match direct einsum to <=9.3e-8 / 4.8e-8;
> batch matches single path exactly; mixed V-cycle returns c128 correction
> with identity-operator exactness 0; LegacyCyclePreconditioner parameter and
> state-reset contract verified;
> `test_mg_tools_and_mixed_vcycle_torch_reference` added (47 tests).


> 2026-12-26 05:55 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `laplacian_eigenpairs_torch` plus plain-Lanczos helper matching upstream
> `pyqcu.torch.solver.laplacian_eigenpairs` on the single-rank reference
> backend (lowest/highest/aliases, boundary phases, default `atol=1e-8`,
> power-iteration deflation sigma, explicit multiplicity deflation,
> Gram-Schmidt orthonormalization, true-residual/orthonormality info and
> CamelCase aliases; LI/SI degenerate selectors rejected).  Local torch smoke:
> periodic 4^3 color Laplacian lowest four `[0,0,0,2]` (zero-mode multiplicity
> 3) converged with true residuals <=5.6e-15 and orthonormality error 3.8e-15;
> highest 12.0; plain Lanczos 0.0; antiperiodic-x lowest
> 0.5857864376269 exact; `test_laplacian_eigenpairs_torch_reference` added
> (48 tests).


> 2026-12-26 06:00 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `Eexyzt_exyzt2Exyzt_torch` (dtype-checked on-site contraction) and
> single-rank `wuppertal_smear_torch` matching upstream Wuppertal Gaussian
> smearing convention (spatial 3D, sigma=rho^2/(4*nstep), U dagger backward
> roll; ``support_parallel`` accepted for API parity without MPI halos).
> Local torch smoke: contraction matches einsum exactly and rejects dtype
> mismatch; U=I constant field preserved to 7.8e-15 over 5 steps; random
> nonconstant phase gauge matches an explicit Python step reference to 0.0;
> shape assertion verified; `test_wuppertal_and_onsite_einsum_torch_reference`
> added (49 tests).


> 2026-12-26 06:05 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds local scalar linalg references `vdot_torch`, `vdot_many_torch`,
> `norm_torch`, `norm_many_torch`, constants `PAIRS`/`SIGN`, and
> `apply_stencil_torch` for the 33-tensor coarse-grid operator
> (``PAIRS``/``SIGN`` diagonal shifts; unbatched and batched periodic-roll
> paths).  Local torch smoke: vdot/norm match torch directly; stencil matches
> direct einsum reference exactly (unbatched) and batched equals single RHS to
> 2.9e-6; `test_linalg_and_stencil_torch_reference` added (50 tests).


> 2026-12-26 06:10 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `build_stencil_torch` and slice-based `_probe_point_fast_torch` matching
> upstream 33-tensor Galerkin stencil builder (`sit`, `hop_nn`, `hop_diag`;
> coarse extents must be >=2 for Legacy half-split convention).  Local torch
> smoke on 2-color, coarse 2^4, fine 4^4: Galerkin stencil application matches
> `restrict(matvec(prolong(x)))` to 4.9e-16 relative; extent-1 rejection
> validated; `test_build_stencil_torch_reference` added (51 tests).


> 2026-12-26 06:15 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `give_null_vecs_torch` matching upstream column-wise near-null
> construction (`v <- v - A^{-1} A v` with relative BiCGStab, optional
> ortho_r/ortho_null_vecs per-column Gram-Schmidt, normalization and verbose
> Gram/||Av/v|| diagnostics; template supplies shape/dtype only).  Local torch
> smoke: 2-column c64 field yields finite normalized columns with Gram
> diagonal 1.0 and off-diagonal <=5.6e-9; custom BiCGStab callback invoked once
> per column with tol forwarding; `test_give_null_vecs_torch_reference`
> added (52 tests).


> 2026-12-26 06:20 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `_gell_mann_torch`, `generate_gauge_field_torch` (private-generator
> reproducible SU(3) links via exp(i*sigma*H)) and `check_su3_torch`
> (unitarity/det/cofactor checks), matching upstream `pyqcu.lattice` helpers.
> Local torch smoke: Gell-Mann matrices Hermitian/traceless to 1e-12; c64 and
> c128 seeds pass check_su3_torch (tol 1e-4 / 1e-10); same-seed bitwise
> reproducible, different seed differs by 0.59; perturbed link rejected;
> `test_gauge_field_generator_torch_reference` added (53 tests).


> 2026-12-26 06:25 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds source generators `point_source_torch`, `wall_source_torch`,
> `volume_source_torch`, `z2_source_torch`, `momentum_source_torch` and
> unified `fermion_source_torch` matching upstream `pyqcu.lattice` source
> semantics (spin/color selection, reproducible Z2 seed, plane-wave phases).
> Local torch smoke: point/wall/volume norms exact; Z2 values +/-1 with
> zero imag and same-seed bitwise repeat; momentum phases match cos/sin to
> 1e-12; all dispatch kinds equal direct calls; `test_lattice_sources_torch_reference`
> added (54 tests).


> 2026-12-26 06:30 B6 capacity recheck: for L48 single-node grid (3,1,1,2),
> local dims (16,48,48,48) give Hte=25/Htl=24.  With the current runtime-safe
> LDM pool 225024 B, Clover make needs 133248 B (333*25*16 aligned) +
> 55296 B direct_out Aout = 188544 B <= 225024 B (c64 94272 B), so the
> existing `direct_ok` path avoids the former ~2.59 GB/rank `clover_ext`
> allocation.  B6 now only needs an SW single-node 6-core-group validation
> job when compute quota allows; B7 nonuniform local dims remains code work.


> 2026-12-26 06:35 torch-qsw parity correction: `_gell_mann_torch` now builds
> the eight Gell-Mann constants in complex64 (including float32-rounded λ8
> entries) before casting to the requested dtype, matching upstream
> `pyqcu.lattice.gell_mann` exactly for both c64 and c128 gauge generation.
> Hermitian/traceless error remains 0.0; 54 tests pass.


> 2026-12-26 06:45 B6 validated (Job 11959654): L48 single-node 6-core-group
> grid (3,1,1,2), local (16,48,48,48), c128, real L48x96 LIME.  All six ranks
> completed Stout and both-parity `applyCloversQsw` with direct_out (no OOM):
> load 116.6–119.0 s, Stout 23.9–26.4 s, parity0 20.43–20.46 s, parity1
> 20.25–20.44 s, sampled M*M^-1-I max 5.55e-16–7.77e-16 (parity0) and
> 4.44e-16–6.66e-16 (parity1), finite=True, total 249.8–250.0 s.  B6 closed;
> full L48 single-node MG/solve remains for a quota-permitting run and B7
> nonuniform local dims remains code work.


> 2026-12-26 06:55 torch-qsw parity increment: `make_clover` now accepts the
> upstream optional defaults/ordering (`kappa=0.1`, `u_0=1.0`,
> `support_parallel=False`, `verbose=False`, `csw=1.0`); `add_I`/`cut_I`/
> `inverse`/`give_clover` accept `verbose`; added `give_clover_ee_torch`/
> `give_clover_oo_torch` and `stout_smear_full_torch` (upstream full-gauge
> Stout positional signature with `support_parallel` accepted for single-rank
> API parity).  Local smoke tests cover defaults, roundtrip inverse, parity
> contractions and full Stout equivalence (55 tests).


> 2026-12-26 07:00 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `build_stencil_mt_torch` as a single-rank sequential reference for
> upstream `build_stencil_mt` (operator-list or callable input; delegates to
> the slice-probe builder; `nthreads/fast/batch` accepted for API parity).
> Local smoke verifies exact equality with `build_stencil_torch` (55 tests).


> 2026-12-26 07:15 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `_bistabcg_batch_torch` and `give_null_vecs_mt_torch` matching upstream
> `give_null_vecs_mt` inverse-iteration near-null construction with
> per-column seeded generators, relative-tolerance BiCGStab, breakdown
> resampling/fallback, and optional chunked `batch_matvec` path.  Local torch
> smoke: sequential and batched (chunk=1) c64 fields have shape [2,2,2,2,2,2],
> finite normalized columns norm=1.0; `test_give_null_vecs_mt_torch_reference`
> added (56 tests).


> 2026-12-26 07:20 torch-qsw parity increment: `gamma_torch`, `gamma5_torch`
> and `gamma_gamma_torch` expose the upstream `pyqcu.lattice` gamma constants
> ([4,4,4], [4,4], [6,4,4] in xy,xz,xt,yz,yt,zt order).  Local smoke verifies
> gamma5^2=I, gamma5 Hermitian and all six gamma_gamma products; 57 tests.


> 2026-12-26 07:30 torch-qsw parity increment: `pyqsw/qsw/torch_backend.py`
> adds `normalize_boundary_phase_torch`, `give_wilson_torch`,
> `give_wilson_eo_torch` and `give_wilson_oe_torch` matching upstream
> `pyqcu.torch.dslash` Wilson hopping APIs (full `with_I`/hopping form,
> compact odd->even/even->odd hopping, kappa/u_0 factor, boundary_phase and
> t_boundary consistency).  Local smoke verifies compact eo/oe equal compact
> extraction of full Wilson hopping for periodic and antiperiodic-t phases
> (max diff 0.0), and with_I/hopping relation; 58 tests.


> 2026-12-26 07:40 torch-qsw parity increment: `give_hopping_plus_torch` and
> `give_hopping_minus_torch` build directional Wilson hopping matrices
> ``[12,12,X,Y,Z,T]`` (kappa/u_0 factor, gamma projection, boundary phase,
> optional U_head face halo).  Local smoke: summing all directions contracted
> with rolled spinor equals `give_wilson_torch(with_I=False)` to <=2.4e-7 for
> periodic and antiperiodic phases; U_head face matches periodic roll exactly;
> 59 tests.


> 2026-12-26 07:50 torch-qsw parity increment: `give_wilson_plus_torch`,
> `give_wilson_minus_torch` and `_eo_mask_torch` apply directional hopping
> matrices to flattened ``[12,X,Y,Z,T]`` spinors with periodic rolls,
> optional ``src_tail``/``src_head`` face replacement and spatial parity masks
> matching upstream `give_wilson_plus`/`give_wilson_minus`.  Local smoke
> verifies the four-direction sum equals full Wilson hopping (max diff
> 2.4e-7), face halo replacement equals periodic roll exactly, and parity mask
> matches an explicit reference; 59 tests.


> 2026-12-26 08:00 torch-qsw parity increment: `SittingTorch` implements the
> upstream `dslash.sitting` on-site block (`I + Clover`, full and batched
> matvec; pure-Wilson identity; `support_parity` sectors `M_e/M_o` with
> inverses; `parity_only` release).  Local smoke verifies matvec/batch against
> explicit 12x12 contraction, parity-sector shapes and inverse residuals
> <=3.6e-7; 60 tests.


> 2026-12-26 08:15 torch-qsw parity increment: `oooxyzt2poooxyzt_torch` and
> `poooxyzt2oooxyzt_torch` (plus `_parity_even_mask_torch`) implement the
> canonical parity/t-half layout split/restore helpers with optional validated
> `out=` buffers.  Local smoke verifies exact roundtrip, out-buffer identity,
> parity mask content and odd-time/shape errors; 61 tests.


> 2026-12-26 08:30 torch-qsw parity increment: `HoppingTorch` implements a
> single-rank reference for upstream `dslash.hopping` with directional
> `M_plus_list`/`M_minus_list`, optional parity sectors
> `M_e/M_o_*_list`, `matvec`, fused `matvec_batch`, and compact `matvec_eo`/
> `matvec_oe` via full expansion/extraction, plus `parity_only` release.
> Local smoke verifies full matvec vs Wilson hopping (2.4e-7), batch vs
> single (2.7e-7), parity sector shapes, and parity-only errors; 62 tests.


> 2026-12-26 08:45 torch-qsw parity increment: `OperatorTorch` implements the
> single-rank fine-lattice `dslash.operator` reference (canonical/flat
> `matvec`, `matvec_batch`, compact `eo/oe/ee/oo` and inverse blocks, Schur
> `matvec_parity`, `give_b_parity`, `give_x_e`, `matvec_all` and fermion-layout
> wrappers; coarse-Galerkin/parity-only paths raise `NotImplementedError`).
> Local smoke verifies canonical/flat equality, parity blocks sum to full
> matvec (diff 0), Schur reconstruction and batch consistency (<=5e-7);
> 63 tests.


> 2026-12-26 09:00 torch-qsw coverage snapshot: `pyqsw/qsw/torch_backend.py`
> (~4205 lines, 63 local tests) now covers upstream solver exports
> MR/FGMRES/CACG/multishift/generic+block+batch mixed BiCGStab/two-stage/
> TR-Lanczos/CA-GCR/laplacian_eigenpairs and mixed MG preconditioners; tools
> reduce/transfer/stencil/null-vector builders, parity layout helpers, gamma
> and source/gauge utilities; and dslash Wilson/Clover helpers plus
> HoppingTorch/SittingTorch/OperatorTorch single-rank classes.  Remaining:
> distributed MPI roll contexts, Legacy/Strict
> MG hierarchies + Krylov drivers + colored/local strict Galerkin builders,
> tilelang matul and tuning/session utilities.


> 2026-12-26 09:30 torch-qsw parity increment: local mirror models
> `ResidualScope`/`LatticeGeometry`/`BackendCapabilities` and
> `TorchLinearOperator` adapter (full/Schur/parity modes, apply/apply_adjoint
> via gamma5, diagonal, apply_normal, capability_report; apply_matpc rejected).
> Local smoke verifies full apply, gamma5 adjoint definition, diagonal
> identity/Clover shape, Schur compact/canonical apply, geometry/scope and
> capability fields; 64 tests.


> 2026-12-26 09:45 torch-qsw parity increment: adds HDF5 helpers
> `save_tensor_h5_torch`/`load_tensor_h5_torch`,
> `HierarchicalTensorTorch`/`HierarchicalCacheTorch` and
> `offload_to_ram_torch`/`offload_to_disk_torch`/`reload_to_vram_torch`
> (three-tier VRAM/RAM/disk cache with CPU-safe VRAM checks).  Local smoke
> verifies HDF5 roundtrip, tier transitions VRAM->RAM/DISK->VRAM, cache status
> and reload equality; 65 tests.


> 2026-12-26 10:00 torch-qsw parity increment: adds strict Galerkin helpers
> `apply_strict_links_torch`, `strict_galerkin_memory_model_torch`,
> `strict_galerkin_colored_memory_model_torch` and supporting target/color
> geometry helpers matching upstream formulas.  Local smoke verifies
> apply_strict_links against explicit roll/einsum reference (diff 0) and
> memory-model fields (support points 5, canonical blocks 5, packed bytes
> 18432, colored calls 8); 66 tests.


> 2026-12-26 10:15 torch-qsw parity increment: adds
> `StrictGalerkinResultTorch` dataclass with `coarse_dof`/`X`/`X_inv`,
> `assets`, `apply_raw`, `apply_preconditioned_hopping`, `apply_matpc`
> (periodic checkerboard parity cropping) and `cache_payload`.  Local smoke
> verifies raw/preconditioned apply and MATPC composition against explicit
> masking, odd-coarse-shape/raw-missing errors and payload schema; 67 tests.


> 2026-12-26 10:30 torch-qsw parity increment: `build_strict_galerkin_torch`
> implements the single-rank site-batch strict Galerkin probe builder (X/Y/
> Yhat packed assets, fine support leakage check, workspace cap, retain
> blocks).  Local smoke on 2-color coarse 2^4/fine 4^4: `apply_raw(x)` matches
> `restrict(lonv, matvec(prolong(lonv,x)))` to 4.0e-16 relative, support
> leakage 0, MATPC shape and error paths verified; 68 tests.


> 2026-12-26 10:45 torch-qsw parity increment:
> `build_strict_galerkin_colored_torch` implements single-rank non-overlapping
> colored source probes with column/projection batching, workspace budget
> selection and offload hook.  Local smoke verifies exact block/apply_raw
> equality against site-batch builder (2.6e-16), source_colors/calls=8,
> retained blocks equality and budget/parameter errors; 69 tests.


> 2026-12-26 11:00 torch-qsw parity increment: local solver-control mirror
> classes `SolveStatus`/`CGOperator`/`SolverControl`/`BiCGStabControl`/
> `CGControl`/`SolveResult` and `TorchBiCGStabDriver`/`TorchCGDriver`
> (breakdown restart, true-residual monitoring, x0 checks, result diagnostics).
> Local smoke verifies BiCGStab/CG convergence, warm-start zero iterations,
> capability and mismatch errors; 70 tests.


> 2026-12-26 12:30 torch-qsw parity increment: adds `FGMRESControl` local
> mirror API model (restart validation 1 <= restart <= max_iter) with driver
> test coverage; 70 tests.


> 2026-12-26 13:15 torch-qsw parity increment: adds `MRHSControl` local mirror
> API model (`block_size`/`convergence_policy` joint|per_rhs/
> `parity_preconditioned`/`locks_per_rhs`) with validation tests; 70 tests.


> 2026-12-26 13:30 torch-qsw parity increment: adds remaining API config
> mirrors `CoarsenConfig`, `MRConfig`, `CycleConfig`,
> `StrictMultigridConfig`, `LegacyMultigridConfig` with validation and default
> factories matching upstream; 71 tests.


> 2026-12-26: user guidance — deprecated upstream components (e.g. strict-MG) are
> no longer ported to pyqsw; strict-MG sync-matrix entries are marked N/A
> (deprecated) and removed from active alignment scope.  New taskbook:
> `logs/v20261226.txt` with L8/L16 fast-iteration alignment plan.


> 2026-12-26 new taskbook: `logs/v20261226.txt` organizes all remaining
> unaligned items under an L8/L16 fast-iteration parity workflow (L8 per-API
> differential -> L16 integration/multi-rank -> L24 regression -> quota-gated
> L32/L48 production).  Deprecated components (e.g. strict-MG) are marked N/A
> and excluded from porting/alignment; monitoring is updated to the new
> taskbook (session 100 s Monitor and independent OS daemon).


> 2026-12-26 L8/L16 torch-qsw direct differential (first round): local harness
> `data/tmp/align_l8_torch_diff.py` compared `torch_backend.py` against upstream
> `refer/git-rep/PyQCU` `pyqcu.torch` on identical inputs: L8 76/76 PASS
> (solvers/linalg/tools/gamma/gauge/sources/dslash classes/Stout+Wuppertal) and
> L16 9/9 PASS (Laplacian/sources/transfer/identity-gauge Wilson rel 6.2e-8).
> Remaining direct-diff items: mixed_bistabcg_batch, give_null_vecs_mt, Krylov
> drivers, TorchLinearOperator adapter, Laplacian eigenpairs, build_stencil_mt;
> strict-MG excluded as deprecated.


> 2026-12-26 torch-qsw direct differential (extended): L8 extra 20/20 PASS
> covering mixed_bistabcg_batch, block_norm_many, build_stencil_mt,
> give_null_vecs_mt (seq/batch), TorchBiCGStabDriver/TorchCGDriver,
> TorchLinearOperator (full/adjoint/diagonal/schur) and laplacian_eigenpairs;
> total L8 96/96 + L16 9/9 PASS.  `_vdot_compat` matches upstream
> `pyqcu.cann.vdot` explicit complex sum semantics; local 71 tests pass.


> 2026-12-26 SW L8 alignment (A1 first pass): Job 11975654, single-rank L8
> 8^3x16 ordinary Clover BiCGStab multi-RHS B=4 with rhs_tile=1/2 matches
> per-source single solves exactly (maxdiff 0.0): c128 its [10,9,10,9],
> max true rel 3.085e-9; c64 its [8,7,7,7], max true rel 2.116e-7; finite.
> L16/multi-rank/mixed-precision combos remain.  Torch-qsw OperatorTorch parity
> methods and TorchLinearOperator geometry/capability fields also match upstream
> (diff 0 / identical fields).


> 2026-12-26 SW L8 mixed precision alignment (A1): Job 11976037 single-rank L8
> 8^3x16 plain c128 Clover BiCGStab its=9, 58.9 ms, true_rel 3.728e-9;
> PYQSW_CLOVER_MIXED=1 its=11, 119.2 ms (small-volume cast/cache overhead),
> true_rel 1.228e-10, solution maxdiff vs plain 5.385e-8 / rel 4.857e-9,
> finite=True.  L16 multi-rank/mixed grid of configurations remains.


> 2026-12-26 SW L16 A1 single-rank (Job 11976258): L16 16^3x32 ordinary
> Clover BiCGStab multi-RHS B=2, rhs_tile=1/2 matches per-source single solves
> exactly (maxdiff 0.0): c128 its [10,10], max true rel 4.041e-9, 1.53 s;
> c64 its [7,7], max true rel 2.809e-7, 0.806 s; finite.  L16 multi-rank and
> mixed configurations remain.


> 2026-12-26 SW L16 A1 multi-rank: Job 11976544 (2-rank grid(2,1,1,1),
> local (8,16,16,32)) and Job 11976640 (4-rank grid(2,1,2,1),
> local (8,16,8,32)), B=2 c128/c64, rhs_tile=1/2, each matches per-source
> single solves exactly (global maxdiff 0.0): 2-rank c128 its [9,9],
> max true rel 5.451e-9, 0.79-0.81s; c64 [7,7], 2.736e-7, 0.33-0.35s;
> 4-rank c128 [10,10], 2.406e-9, 0.81-0.86s; c64 [7,7], 2.801e-7, 0.52s;
> finite=True.  Mixed multi-config/shared-batch performance remain.


> 2026-12-26 SW L16 time-split multi-RHS (Job 11977938): 2-rank grid(1,1,1,2),
> local (16,16,16,16), boundary phase (1,1,1,-1), B=2 rhs_tile=1/2 matches
> per-source single solves exactly (maxdiff 0.0): c128 its [9,9], max true rel
> 7.098e-9, 0.87-0.89 s; c64 [7,7], 2.787e-7, 0.39-0.41 s; finite=True.
> Together with Jobs 11976544/11976640 covers x-split, 2D xz-split and
> time-split 2/4-rank Clover multi-RHS + Dirac global true residuals.


> 2026-12-26 SW L16 mixed precision (Job 11978566): single-rank L16 16^3x32
> plain c128 its=10, 848.8 ms, true_rel 2.514e-9; PYQSW_CLOVER_MIXED=1 its=11,
> 1705.8 ms (cast/cache fixed overhead dominates single-source L16), true_rel
> 3.164e-10, solution maxdiff 3.442e-8 / rel 3.390e-9 vs plain, finite.
> L8/L16 mixed single-rank parity done; multi-rank/multi-config remains.


> 2026-12-26 A2 old Clover MG lifecycle entries routed to true Legacy-MG:
> `applyCloverMultigridQsw`, `applyCloverMultigridPreconditionerQsw`,
> `GroupSolveQsw` and `MultiRhsQsw` no longer forward to fine Clover BiCGStab.
> levels=2 uses the native wide 33-point MG engine (`_MG_LEVEL1_*` params,
> set_ptrs[30..33] compact odd assets) with a true V-cycle preconditioner;
> MultiRhs uses the old planar `[parity][n_rhs]` layout (c128 fused mixed
> batch or per-RHS wide MG; c64 returns status 3).  `verifyCloverMultigridQsw`
> now verifies compact odd-Schur assets first (MPI-halo aware) and keeps the
> historical full-time fallback.  L8/L16 single-rank and 2-rank x-split
> c128/c64 evidence (Jobs 11981339/11981425/11981489/11981545/11980894/
> 11980982/11981117): exact Galerkin rel 9.2e-13..5.6e-7; old MG vs direct
> wide MG diff=0; Dirac global true residual 3.3e-16..1.6e-7; vs independent
> Clover BiCGStab rel 3.3e-11..5.1e-7; preconditioner vs independent Python
> V-cycle rel 1.7e-16..1.4e-7; Group/MultiRhs true residual aligned; warm
> start 0 iter; compact verify=0.  Regressions: upstream legacy contract Job
> 11980705 (levels=1/2 verify 2/0, warm 0) and legacy full-time lifecycle Job
> 11981359 (verify=0, precond_diff=0, c128/c64 maxdiff 4.7e-15/2.4e-7, mrhs
> ok/3) pass.  Remaining boundaries are explicit fail-closed: levels>2,
> unsupported outer modes, mixed persistent V-cycle (A5).


> 2026-12-26 B5 OperatorTorch parity_only / coarse Galerkin alignment:
> `OperatorTorch` now forwards `parity_only` to HoppingTorch/SittingTorch
> (full stencils released after compact sectors are built), implements direct
> compact `matvec_eo`/`matvec_oe`/`matvec_ee`/`matvec_oo`/`matvec_ee_inv`/
> `matvec_oo_inv`/`matvec_parity` paths, and materializes the blocked coarse
> Galerkin operator `P^H D_fine P` when fine hopping/sitting and null vectors
> are supplied (factor-2 convention, clover and Wilson cases).  Direct
> differential against upstream torch reference: 44/44 PASS, maxdiff=0 across
> c64/c128, periodic and (1,1,1,-1) boundary, single/batch and coarse
> matvec/sitting/hopping block comparisons.  HoppingTorch multi-rank MPI halo
> remains pending (single-rank torch path only).


> 2026-12-26 A5 mixed fine64/coarse_c64 Legacy-MG completion (single-rank):
> `legacy_mg_vcycle_odd` now supports the mixed c128-fine/c64-coarse persistent
> V-cycle via packed c64 mirror assets (clover/inverse site-major cache, c64
> gauge mirror and time-gauge cache); old MG solve/Group/MultiRhs already used
> wide-MG split paths.  L8 Job11982447: c64 Galerkin rel4.343e-7, old-MG its2
> true_rel1.684e-14 vs direct diff=0, V-cycle vs independent c128 reference
> rel1.354e-7, Group rel1.684e-14, MultiRhs trel1.687e-14, old-vs-BiCG
> 5.476e-11.  L16 Job11982492: Galerkin rel5.830e-7, old-MG rel1.675e-14,
> direct diff=0, V-cycle ref_rel1.359e-7, Group rel1.675e-14, MultiRhs trel
> 1.680e-14/1.682e-14, old-vs-BiCG5.675e-11.  Remaining: mixed multi-rank MG
> combinations and reverse c64-fine/c128-coarse (fail-closed if unsupported).


> 2026-12-26 B4 partial (TileLang matmul surface): `torch_backend` now exposes
> `TileLangUnavailable`, `matmul_gpu`/`matmul_cpu` (optional TileLang import;
> returns PrimFunc when TileLang is available locally, raises
> `TileLangUnavailable("TileLang is unavailable")` when absent) and
> `Eexyzt_exyzt2Exyzt` alias (direct differential c64/c128 diff=0).  Tuning
> cache/session reference utilities remain pending/N/A for SW runtime.


> 2026-12-26 A7 Laplacian time-split: marked N/A (aligned with upstream
> 3D plan -2 semantics).  Upstream CUDA/DCU `LatticeLaplacian` has physical
> `T=1` and only x/y/z face communication (`_GRID_X_/Y/Z_`); a t-split process
> grid has no 3D slab meaning.  SW supports grid[3]=1 single/multi-rank and
> fails closed (`UNSUPPORTED`) for grid[3]!=1 rather than silently producing
> undefined results.


> 2026-12-26 A8 tuning/cache/runtime audit: CUDA-only runtime session/block-size
> tuning and host-side autotune cache entries have no SW ABI counterpart and are
> marked N/A with rationale in the matrix; SW internal caches (wide-MG and mixed
> Clover) and environment knobs (`PYQSW_CLOVER_MIXED*`, `PYQSW_CLOVER_SIMD`,
> `PYQSW_MRHS_V8`, `PYQSW_NULL_NO_V8`, `PYQSW_MG_FINE64`, `PYQSW_MG_NO_V8`,
> `PYQSW_V8_FUSE`, `PYQSW_V8_DOT`, profiling/contract flags,
> `KUPL_REQUIRE_MG_CORRECTION`, `PYQCU_MG_MU_POST`) were audited for defaults and
> fail-closed behavior; production/alignment jobs clear them explicitly.


> 2026-12-26 B3 partial (distributed roll context): ported upstream
> `_mpi_roll` core (`RollContext`, `activate/deactivate`,
> `set_local_extents`, `distributed_roll`, `global_shape`,
> `local_coordinate`, `is_distributed`, `face_tag`, `roll`) into
> `torch_backend.py`.  Local 2-rank fake-communicator test matches
> `torch.roll` and upstream exactly on all four axes (diff=0), with matching
> face_tag/global_shape/local_coordinate; unit test added.  Remaining:
> wiring HoppingTorch/MG tools through the context and L8/L16 multi-rank
> SW-MPI comparison.


> 2026-12-26 SW L16 mixed multi-rank (Job 11983605): 2-rank grid(2,1,1,1),
> local(8,16,16,32), boundary phase (1,1,1,-1), c128 API with
> PYQSW_CLOVER_MIXED=1.  Plain c128 its=10, 427.577 ms, true_rel 2.413e-9;
> mixed its=11, 872.653 ms, true_rel 5.324e-10, solution reldiff 2.967e-9 vs
> plain, finite=True.  Small-volume cast/cache fixed overhead makes mixed
> slower here; L24 production remains the performance target.


> 2026-12-26 SW L16 mixed multi-rank coverage (Jobs 11983605/11983756/11983820):
> 2-rank x-split (2,1,1,1) plain its10/427.577ms/true_rel2.413e-9, mixed its11/
> 872.653ms/true_rel5.324e-10/reldiff2.967e-9; 4-rank xz-split (2,1,2,1) plain
> its9/426.424ms/5.810e-9, mixed its11/721.638ms/2.369e-10/reldiff7.771e-9;
> 2-rank time-split (1,1,1,2) with (1,1,1,-1) phase plain its9/455.718ms/5.549e-9,
> mixed its11/920.883ms/4.202e-10/reldiff7.941e-9; all finite=True.  Small-volume
> mixed cast/cache overhead remains slower than plain; performance target is L24
> production.


> 2026-12-26 A4 tagged builder block4 variants (L8/L16): L8 Job11983972
> (fine 8^3x8 compact -> coarse 2^4, E=4) c128 gram6.661e-15/gal2.278e-15,
> c64 gram1.669e-6/gal4.757e-8; L16 Job11984034 (fine 16^3x16 compact ->
> coarse 4^4, E=4) c128 gram7.772e-15/gal1.354e-12, c64 gram2.623e-6/
> gal3.524e-7; all rc=0.  Degenerate extent-1/odd, local/windowed/transition
> builder exact/torch comparisons remain.


> 2026-12-26 A4 tagged builder degenerate extents (Jobs 11984182/11984307):
> coarse extent=1 supported on fine 4^3x4 compact -> coarse 1^4 E=2 (rc=0,
> Galerkin rel1.909e-15); larger fine 8^3x8 -> 1^4 hits null-vector LDM
> capacity (`K*elem > QSW_LDM_POOL_BYTES`) and fails closed with status 2;
> odd coarsening block3 fine 6^3x6 compact -> coarse (2,2,2,3) E=2 supported
> (rc=0, Galerkin rel1.281e-15).  Local/windowed/transition builder exact/torch
> comparisons remain.


> 2026-12-26 A4 local/windowed vs tagged and transition builder (final lib):
> Job11984435 same 4^3x4 compact -> coarse (2,2,2,1) E2 operator: local/windowed
> builder vs tagged builder c64 rel sit7.983e-9/hnn9.328e-9/hdg6.608e-7,
> c128 rel sit6.220e-16/hnn6.305e-16/hdg1.570e-14 (status0, finite);
> Job11984512 random parent 33-point 4^4 -> 2^4 (e=2,E=2) transition builder
> exact R A_parent P Galerkin err4.210e-16 (status0, finite).  Remaining:
> multi-rank local windowed/degenerate local block and dedup/memory/perf
> regression quantification.


> 2026-12-26 A2/A6 multi-rank Legacy-MG coverage: L16 4-rank xz-split Job
> 11984648 (grid(2,1,2,1), local(8,16,8,32)) Galerkin rel2.915e-11, old MG
> its2 true_rel2.596e-14 vs direct diff=0, V-cycle ref2.234e-16, Group/MultiRhs
> 2.596e-14, old-vs-BiCG1.127e-10; L16 2-rank time-split Job 11984724
> (grid(1,1,1,2), local(16,16,16,16)) Galerkin rel2.231e-11, old MG its2
> true_rel2.576e-14 vs direct diff=0, V-cycle ref2.355e-16, old-vs-BiCG
> 7.711e-11; all warm0 and finite.


> 2026-12-26 A2/A6 L16 4-rank xz-split c64 (Job 11984838): grid(2,1,2,1),
> local(8,16,8,32), Galerkin rel5.642e-7, old MG its1 true_rel1.622e-7 vs
> direct diff=0, V-cycle ref1.229e-7, Group1.622e-7, old-vs-BiCG6.051e-7;
> warm0, finite.


> 2026-12-26 A2/A6 L16 2-rank time-split c64 (Job 11985055): grid(1,1,1,2),
> local(16,16,16,16), Galerkin rel5.950e-7, old MG its1 true_rel1.620e-7 vs
> direct diff=0, V-cycle ref1.310e-7, Group1.620e-7, old-vs-BiCG5.154e-7;
> warm0, finite.


> 2026-12-26 B3/B5 torch distributed Hopping/Operator via roll context:
> `give_hopping_minus_torch`, `give_wilson_plus/minus_torch` and
> `HoppingTorch.matvec_batch` now use the distributed roll context (fallback
> torch.roll without context).  With a fake 2-rank communicator in threads,
> full-field `HoppingTorch`/`OperatorTorch` matvec matches the global
> single-rank operator with diff=0 (c128; new unit test
> `test_distributed_hopping_operator_fake_mpi`; 75 local tests).  Upstream
> direct differentials remain L8 96/96 + L16 9/9.  Remaining: build_stencil
> rollout, compact parity multi-rank and real MPI/SW-MPI comparisons.


> 2026-12-26 SW L8 2-rank mixed Clover BiCGStab (Job 11985409):
> grid(2,1,1,1), local(4,8,8,16), phase(1,1,1,-1): plain c128 its9,
> 39.535 ms, true_rel2.968e-9; mixed its11, 68.519 ms, true_rel3.151e-10,
> reldiff4.244e-9, finite=True.


> 2026-12-26 SW L8 4-rank xz-split mixed Clover BiCGStab (Job 11985526):
> grid(2,1,2,1), local(4,8,4,16), c128 API with PYQSW_CLOVER_MIXED=1: plain
> its9, 48.667 ms, true_rel4.127e-9; mixed its11, 71.539 ms, true_rel2.237e-10,
> reldiff5.950e-9, finite=True.


> 2026-12-26 SW L8 2-rank time-split mixed Clover BiCGStab (Job 11985700):
> grid(1,1,1,2), local(8,8,8,8), phase(1,1,1,-1): plain its9, 39.377 ms,
> true_rel2.688e-9; mixed its11, 68.765 ms, true_rel3.416e-10, reldiff
> 3.556e-9, finite=True.

> 2026-12-26 A4 local/windowed builder vs tagged builder 2-rank x-split (final
> lib, Job 11985812): grid(2,1,1,1), fine compact 4x4x4x2 -> coarse (2,2,2,1),
> per-rank local compact (2,4,4,2)/local coarse (1,2,2,1): local/windowed
> builder matches tagged builder with c64 rel sit1.129e-8/hnn1.319e-8/
> hdg9.345e-7 (max 1.788e-6/1.788e-6/8.172e-7) and c128 rel sit8.796e-16/
> hnn8.917e-16/hdg2.221e-14 (max 1.990e-13/1.990e-13/3.147e-14); both ranks
> status0 and finite.  Remaining: degenerate local block (local extent 1/odd)
> and dedup/memory/perf regression quantification.


> 2026-12-26 B3/B5 torch compact parity multi-rank (fake 2-rank MPI):
> added `wrap_slice_is_global_torch` mirroring upstream
> `wrap_slice_is_global` semantics; `give_hopping_plus/minus_torch` and
> `wilson_hopping_full` now apply boundary-phase signs only on the rank that
> owns the global boundary slice (fixes x/t-split antiperiodic sign flip on
> interior rank boundaries; pre-fix t-split diffs up to 0.44, post-fix 0.0).
> New `test_distributed_compact_parity_operator_fake_mpi` covers x-split
> grid(2,1,1,1) phase(-1,1,1,-1) with parity_only=True and t-split
> grid(1,1,1,2) phase(1,1,1,-1): OperatorTorch full/eo/oe/ee/oo/
> matvec_parity/give_b_parity/give_x_e match global single-rank maxdiff=0
> (c128); 76 local tests; upstream direct differentials L8 96/96 + L16 9/9
> PASS. Remaining: real MPI/SW-MPI comparison and build_stencil rollout.


> 2026-12-26 B5 real SWPyTorch 2-MPE compact parity (Job 12008580):
> with two independent MPE processes, RMS_RANK/SJOB_STASK_NUM and a
> filesystem Sendrecv/Allreduce/Barrier comm, `OperatorTorch` distributed
> compact parity (x-split grid(2,1,1,1) local(2,2,2,4)
> phase(-1,1,1,-1)+parity_only=True; t-split grid(1,1,1,2) local(4,2,2,2)
> phase(1,1,1,-1)) matches the global single-rank reference maxdiff=0/rel=0
> for full/eo/oe/ee/oo/matvec_parity/give_b_parity/give_x_e (complex64
> 4x2x2x4, both cases PASS, finite; torch import 14.79s). Remaining:
> build_stencil rollout and larger-scale real-process comparison.


> 2026-12-26 B6 torch-qsw upstream differential suite integrated:
> `pyqsw/testing/torch_upstream_diff.py` (dynamic repo-root upstream path)
> plus `test_torch_upstream_direct_diff_harness` in `pyqsw/testing/test_qsw.py`
> runs the L8 base 76 + extra 20 and L16 9 same-input diffs against
> `refer/git-rep/PyQCU/pyqcu.torch` under unittest (skips if submodule absent).
> Latest run: 83 local tests PASS (1 skipped); L8 76/76 + extra 20/20 + L16
> 9/9 PASS. Remaining B6: keep adding same-input diffs for every new ported
> function and record per-item evidence in the synchronization matrix.


> 2026-12-26 A6 multi-rank Legacy-MG antiperiodic phase combinations
> (Jobs12010478/12010554): L16 2-rank x-split grid(2,1,1,1)
> local(8,16,16,32) phase(-1,1,1,-1): setup null3.004/3.008s, stencil
> 1.787/1.789s, Galerkin5.092642e-7, MG solve its2 rel3.452335e-14 s1.187
> finite, V-cycle st0 s0.240 norm5.529e2 finite; 4-rank xz-split
> grid(2,1,2,1) local(8,16,8,32) phase(-1,1,-1,-1): null1.892–1.896s,
> stencil2.339s, Galerkin5.404230e-7, solve its2 rel3.496567e-14 s1.180
> finite, V-cycle st0 s0.389 norm3.915e2 finite.  Consistent with existing
> phase(1,1,1,-1)/time-split runs; remaining A6 nonuniform fused allgatherv.


> 2026-12-26 B2 scope clarification: `BatchedLocalSchur`,
> `BatchedLocalWilsonClover` and `build_stencil_local` from upstream
> `pyqcu.torch.tools._multigrid` belong to the deprecated local-windowed
> strict builder (B2 N/A deprecated) and are not ported/aligned.  The B3/B5
> "build_stencil rollout" remaining item refers only to real multi-process
> comparison of the already-ported `build_stencil`/`build_stencil_mt`
> tools, not to the deprecated local strict builder.  An experimental local
> port was reverted uncommitted (working tree clean; 83 local tests).


> 2026-12-26 A1 plain multi-RHS compact Clover-inverse packing cache
> (Jobs12011625/12011728): `applyCloverBistabCgMultiRhsQsw` generic loop
> reused the same Clover inverses but re-ran `pack_clover_blockdiag` per RHS
> (hundreds of MB host scan/copy at L16 c128).  Added a per-call
> `QswPlainPackCache` active only during the synchronous multi-RHS loop:
> first RHS packs, later RHS reuse compact pointers (dense fallback kept when
> block-diagonal packing is unavailable), single-source calls do not cache,
> freed at loop end.  Extended in Jobs12012163/12012209 to reuse the
> single-source 9-vector solver workspace across RHS (avoiding repeated
> malloc/mmap/page faults; single-source and mixed paths unchanged).  Current
> production library 1520252 B sha256 b16ccc4f…b813ff: L8 B=4 c128
> tile1/2 solve-only1.117/1.131 (was 0.968/0.973), c64 1.154/1.152 (was
> 1.018/1.014), all-in2.290-2.803; L16 c128 tile1/2 multi2064.867/2058.112ms
> vs single solve_total2784.619/2781.626ms, solve-only1.349/1.352 (was
> 0.988/0.988; pack-cache-only Jobs12011625/12011728 1.219/1.223, library
> 9070ba2d…caaa), all-in2.666/2.637; its[9,9,10,9]/[8,7,7,7],
> max_true_rel unchanged, maxdiff0.0, finite.  Shared M1-M3 batch kernels
> remain pending.


> 2026-12-26 B1 LegacyMultigrid helpers (first step): ported
> `_CachedLegacyCoarseOperator` (33-tensor coarse apply_stencil wrapper using
> the distributed roll context) and `_LazyGalerkinOperator`
> (prolong -> fine matvec -> restrict, single/batch).  Same-input direct
> differential vs upstream `_legacy_multigrid` helpers on a c64 E=2 small
> stencil/null-vector case gives matvec/matvec_batch maxdiff=0.0 (new unit
> test `test_legacy_mg_coarse_operator_helpers_torch_reference`; 77 local
> tests).  Remaining B1: LegacyMultigrid hierarchy __init__/init/setup/
> levels_back/cycle/V-cycle preconditioner/CA-GCR/FGMRES/solve/solve_batch/
> end and asset caches.


> 2026-12-26 B1 LegacyMultigrid core (partial): ported upstream
> `LegacyMultigrid` control plane to torch_backend: __init__/init/setup/
> levels_back/adaptive/cycle (BiCGStab + periodic/deflation coarse
> correction, CA-GCR, FGMRES(10)), MR V-cycle preconditioner, warm start,
> parity odd-Schur finalization and solve/report/plot; full-field Galerkin
> and lazy parity hierarchy built via give_null_vecs_torch, local CGS2 and
> _LazyGalerkinOperator/OperatorTorch.  Aligned scalar/norm conventions in
> bistabcg_torch (tensor scalars), fgmres_torch and ca_gcr_torch (norm_torch
> = upstream tools.norm) so direct differentials match exactly.  c64 4^4
> (min_size=2, levels=2, dof [12,24]): support_parity False/True x
> bicgstab/fgmres/ca-gcr all diff=0.0 with identical stop/iterations; forced
> correction (tol1e-12, num_restart=1, adaptive_correction=False) full
> bicgstab vcycles=1 diff=0.0; 78 local tests; upstream differentials
> remain L8 96/96 + L16 9/9.  Remaining B1: coarse_assets HDF5, solve_batch/
> _legacy_batch, _cycle_absolute_tolerance_reference, real multi-rank and
> larger L8/L16 comparisons (4^4 small-lattice alignment is not yet an
> L8/L16 equivalence claim).


> 2026-12-26 B1 LegacyMultigrid batched driver (partial): ported upstream
> _legacy_batch (`solve_batch_tensors_torch`/`solve_batch_sources_torch`,
> batched BiCGStab + periodic coarse correction, batched FGMRES(10),
> per-RHS locking/breakdown, MR V-cycle, parity batch RHS/Schur, reporting
> rows); LegacyMultigrid.fused_batch_available True for non-CUDA
> bicgstab/fgmres and solve_batch wired (ca-gcr batch raises
> NotImplementedError per upstream).  Rewrote OperatorTorch
> matvec_eo_batch/oe_batch to upstream `_parity_batch_hop` batched einsum
> summation with distributed roll context support.  Direct upstream diff
> c64 4^4 B=2 support_parity False/True x bicgstab/fgmres: solve_batch_tensors
> solution maxdiff=0.0 and identical iterations/vcycles/stop_reasons/
> relative/absolute residuals; solve_batch_sources outputs diff=0.0 and same
> report keys; 78 local tests; upstream differentials L8 96/96 + L16 9/9.
> Remaining B1: coarse_assets HDF5 loading, _cycle_absolute_tolerance_reference,
> real multi-rank and larger L8/L16 comparisons.


> 2026-12-26 B1 LegacyMultigrid cached coarse assets: added
> `load_legacy_mg_assets_torch` (mapping or global HDF5 lonv/hnn/hdg/sit
> with shape validation, dtype/device conversion and upstream-matching
> file/dataset sha256 identities) and wired `coarse_assets` into
> LegacyMultigrid full-field/parity init (transition count, coarse_shape/
> dof/blocked-fine checks, `_CachedLegacyCoarseOperator`, asset_identities,
> level-0 parity_only).  Direct upstream diff c64 4^3x8 L=4^4x8 dof[12,4]:
> parity cached asset (build_stencil_torch) and HDF5 roundtrip bicgstab/
> fgmres solution diff=0.0 with identical stop/it/full residual/identities;
> cached batch diff=0.0; full-field cached asset bicgstab/fgmres diff=0.0.
> New unit test `test_legacy_multigrid_cached_assets_torch_reference`;
> 79 local tests; upstream differentials L8 96/96 + L16 9/9.  Remaining B1:
> ranked/slab multi-rank HDF5 cache manifests, _cycle_absolute_tolerance_reference
> oracle, real multi-rank and larger L8/L16 comparisons.


> 2026-12-26 B1 LegacyMultigrid absolute-tolerance oracle: ported
> `_cycle_absolute_tolerance_reference(level=0)` (pre-parity control path,
> BiCGStab breakdown restart, periodic coarse correction, adaptive call,
> history, parity finalize).  Direct upstream diff c64 4^4 tol1e-5 max_iter8:
> full-field solution diff=0.0 with matching convergence_history length;
> parity path inherits upstream oracle's own shape RuntimeError (full-field
> residual restricted with compact lonv; mirrored fail-closed, not used as a
> gate).  79 local tests; upstream differentials L8 96/96 + L16 9/9.
> Remaining B1: ranked/slab multi-rank HDF5 manifests, multi-rank torch
> global reductions (vdot/norm/batch_vdot currently single-rank), real
> multi-rank and larger L8/L16 comparisons.


> 2026-12-26 B3/B1 torch distributed global reductions (fake MPI): added
> `_distributed_reduction_comm_torch`/`_allreduce_tensor_torch`; with an
> active distributed roll context, `vdot_torch`, `vdot_many_torch` (one
> packed Allreduce), `norm_torch`/`norm_many_torch`, `batch_vdot_torch`,
> `batch_norm2_torch` and `block_vdot_torch` return global sums via the
> communicator (local fast path without context; fail-closed without
> mpi4py).  Fake 2-rank x-split thread test (c128) matches the global
> single-rank reference within 1e-12 (new
> `test_distributed_reductions_fake_mpi`); direct differential against
> upstream `pyqcu.torch.tools` in the same fake context is diff=0.0 for
> vdot/vdot_many/norm/norm_many/batch_vdot/batch_norm2 (upstream does not
> export block_vdot from tools; checked against the global Gram reference).
> 80 local tests; upstream differentials L8 96/96 + L16 9/9.  Remaining B3:
> build_stencil rollout and real MPI/SW-MPI comparison; remaining B1:
> ranked/slab HDF5 manifests and real multi-rank/larger L8/L16 comparisons.


> 2026-12-26 B1 LegacyMultigrid fake 2-rank MPI: new
> `test_legacy_multigrid_fake_mpi` runs a 2-rank x-split thread communicator
> with Sendrecv + Allreduce (local X=4,Y=4,Z=4,T=4; global X=8; min_size=2;
> levels=2; dof[12,2]; c64; tol1e-4; max_iter=6).  Full-field single-source,
> parity single-source (compact odd Schur + lazy Galerkin) and full-field
> batch solve all finish finite; reassembled global true residuals computed
> with the global single-rank OperatorTorch are ~2.2e-5 / 3.6e-7 / 2.2e-5
> (below the 1e-3 gate).  This exercises roll-context halos, distributed
> Allreduce reductions and parity batch hops together.  81 local tests;
> upstream differentials L8 96/96 + L16 9/9.  Remaining B1: ranked/slab
> multi-rank HDF5 manifests, real SW-MPI torch runs and larger L8/L16
> comparisons.


> 2026-12-26 B1 LegacyMultigrid standard L8 direct diff (c64 8^3x16,
> min_size=4, levels=2, dof[12,24], tol1e-8, max_iter=8): full-field
> bicgstab solution diff=0.0 (it4/native_tolerance, init ~12.9s, solve 0.26s);
> parity bicgstab diff=0.0 (it4/full_rel1.4114e-7, init ~4.6s, solve 0.6s);
> parity batch B=2 diff=0.0 (it[8,8], rel1.4358e-7).  8^3x8 dof[12,8]
> full/parity x bicgstab/fgmres plus batch and dof[12,24] bicgstab also
> diff=0.0.  81 local tests; upstream differentials L8 96/96 + L16 9/9.
> Remaining B1: ranked/slab HDF5 manifests, real SW-MPI torch multi-rank,
> L16-scale comparisons.


> 2026-12-26 B1 LegacyMultigrid 3-level direct diff (c64 8^3x8,
> min_size=2, max_level=3, dof[12,4,4], levels 8^4/4^4/2^4, num_restart=1):
> full-field and parity x bicgstab/fgmres all diff=0.0 with identical
> stop/iterations/full residuals (full fgmres 2.056e-8, parity fgmres
> 3.724e-7).  81 local tests; upstream differentials L8 96/96 + L16 9/9.
> Remaining B1: ranked/slab HDF5 manifests, real SW-MPI torch multi-rank and
> L16-scale comparisons.


> 2026-12-26 B1 LegacyMultigrid warm start/deflate/adaptive behavior:
> c64 4^4 dof[12,4] direct upstream diff: full/parity warm start solution and
> iterations 0.0/identical (1 vs 2); deflate=True solution diff=0.0 with
> identical deflation records (full pre78.507/post77.807, parity
> pre55.500/post54.892, accepted True) and vcycles 1; adaptive_correction=True
> full bicgstab/fgmres solution diff=0.0 with identical iterations/stop/
> calibration state.  81 local tests; upstream differentials L8 96/96 +
> L16 9/9.  Remaining B1: ranked/slab HDF5 manifests, real SW-MPI torch and
> L16-scale comparisons.


> 2026-12-26 B1 LegacyMultigrid batch FGMRES/warm and fake-MPI parity batch:
> c64 4^4 dof[12,4] B=2 solve_batch_tensors outer=fgmres full/parity with
> warm x0_batch direct upstream diff=0.0 with identical iterations/stop/
> relative residuals.  test_legacy_multigrid_fake_mpi now also covers
> fake-2-rank parity batch solve (global true residual ~3.63e-7).  Upstream
> load_legacy_mg_assets rejects ranked/slab roots (manifest only, missing
> tensor datasets) with ValueError; local loader mirrors fail-closed.
> 81 local tests; upstream differentials L8 96/96 + L16 9/9.  Remaining B1:
> real SW-MPI torch multi-rank and L16-scale comparisons.


> 2026-12-26 B3 build_stencil_mt probe paths: added `_probe_point_torch`
> (prolong/restrict slow probe), `_probe_point_batch_torch` (batched E-probe)
> and `_stencil_matvec_batch_torch` (batched 33-tensor coarse matvec with roll
> context); build_stencil_mt_torch now supports fast=True/False,
> batch=True/False, thread sharding and matvec_ops lists.  Direct upstream
> diff c64 E2e2 coarse2^4: fast/slow/batch paths all maxdiff=0.0, local
> fast/slow/batch agree <1e-12.  81 local tests; upstream differentials
> L8 96/96 + L16 9/9.  Remaining B3: real SW-MPI torch multi-rank comparison
> (upstream build_stencil itself is single-rank).


> 2026-12-26 B1 LegacyMultigrid antiperiodic-t boundary_phase: c64 4^4
> dof[12,4] B=2 boundary_phase=(1,1,1,-1) direct upstream diff: full/parity
> x bicgstab/fgmres and parity batch fgmres all solution diff=0.0 with
> identical iterations/stop/full residuals (full fgmres 1.5771e-7, parity
> fgmres 3.4112e-7, batch rel 2.7238e-7).  81 local tests; upstream
> differentials L8 96/96 + L16 9/9.  Remaining B1: real SW-MPI torch and
> L16-scale comparisons.


> 2026-12-26 A6 L8 multi-axis antiperiodic phase (SW Jobs 11989203/11989306/
> 11989371/11989403): probe `probe_a6_phase_mpi.py` on L8 8^3x16 B=2 with
> plain c128 and PYQSW_CLOVER_MIXED=1:
> x-split grid(2,1,1,1) phase(-1,1,1,-1) plain its9/40.348ms/rel4.127e-9,
> mixed its11/68.460ms/6.212e-10/reldiff5.576e-9 (Job 11989203);
> y-split grid(1,2,1,1) phase(1,-1,1,-1) plain 59.252ms/2.652e-9, mixed
> 102.030ms/1.716e-10/reldiff3.567e-9 (Job 11989306);
> z-split grid(1,1,2,1) phase(1,1,-1,-1) plain 57.334ms/3.416e-9, mixed
> 92.807ms/3.300e-10/reldiff4.862e-9 (Job 11989371);
> 4-rank xz-split grid(2,1,2,1) phase(-1,1,-1,-1) plain 48.300ms/3.477e-9,
> mixed its12/78.598ms/1.604e-11/reldiff4.571e-9 (Job 11989403); all finite.


> 2026-12-26 B1 LegacyMultigrid L16 geometry (c64 16^3x32, dof[12,4] E4 proxy,
> min_size=8, levels 16^4/8^4): full-field bicgstab solution diff=0.0 (it3/
> native_tolerance, init 27.0s vs 26.9s, solve 4.09s vs 6.06s); parity
> bicgstab diff=0.0 (it2/full_residual, full_rel 3.2858e-7, init 15.9s vs
> 20.7s).  Default dof[12,24] L16 and real SW-MPI remain.  A9 preliminary SW
> probe Job11989681: manual odd local dims (8,8,7,16) rejected by native
> validate_geometry with status 1 invalid; even control accepted (fail-closed
> confirmed; odd/non-uniform local dims require C geometry/parity/halo
> refactor).


> 2026-12-26 A4 performance/memory baseline: L8 block4 E4 null/stencil
> 0.259/0.394s (c128), 0.371/0.343s (c64); L16 4.396/4.222s (c128),
> 6.789/3.229s (c64); tiny 4^3x4 local/tagged c128 8.1ms vs 31.3ms
> (Job11984435).  Working-set models: local/windowed 4*vbytes + 33-tensor
> outputs; tagged 3*vbytes + tags_local(33*lvol*csize) + gtags(33*gvol*csize)
> + q(33*E*E*lvol*csize) + schur_batch(batch*vbytes); degenerate repeated
> shifts merged via mult[33] modulo coordinates.  Degenerate odd/one local
> extent remains linked to A9 even-extent validate_geometry fail-closed
> (Job11989681).


> 2026-12-26 B1 LegacyMultigrid L16 default dof[12,24] full differential:
> c64 16^3x32 min_size=8 levels 16^4/8^4: full-field bicgstab solution
> diff=0.0 (it3/native_tolerance, init 247.1s vs 269.4s, solve 4.65s vs
> 4.56s); parity bicgstab diff=0.0 (it2/full_residual, full_rel 3.2858e-7,
> init 90.4s vs 90.2s, solve 4.85s vs 5.54s).  81 local tests; upstream
> differentials L8 96/96 + L16 9/9.  Remaining B1: real SW-MPI torch
> multi-rank comparison (CPU single-rank numerical surface aligned across
> L8/L16 E4/E24, 3-level, caches, batches and boundary phases).


> 2026-12-26 A1 multi-RHS shared-batch performance (SW Jobs 11990717/11990771,
> single rank B=4): L8 c128 tile1 196.853ms vs sequential 374.426ms
> (speedup 1.902), tile2 182.522ms vs 373.022ms (2.044), maxdiff0/rel3.085e-9;
> c64 tile1 116.189ms vs 265.945ms (2.289), tile2 116.322ms vs 265.812ms
> (2.285), maxdiff0/rel2.116e-7.  L16 c128 tile1 2960.208ms vs 5495.893ms
> (1.857), tile2 2946.969ms vs 5418.083ms (1.839), maxdiff0/rel7.256e-9; all
> finite with matching iteration counts.


> 2026-12-26 A2/A6 L16 4-rank time-split Legacy-MG (Jobs 11990917/11990983,
> grid(1,1,1,4), local(16,16,16,8), coarse(8,8,8,2)): c128 Galerkin1.595e-11,
> old MG its2 true_rel2.530e-14, direct diff=0, warm0, V-cycle ref2.343e-16,
> Group/MultiRhs2.530e-14, old-vs-BiCG8.217e-11; c64 Galerkin4.829e-7, old MG
> its1 true_rel1.617e-7, direct diff=0, warm0, V-cycle ref1.171e-7,
> Group1.617e-7, old-vs-BiCG4.206e-7.


> 2026-12-26 A5 mixed Legacy-MG multi-rank (SW Jobs 11991131/11991253, c128
> API + c64 coarse assets, L16 E4): 2-rank x-split grid(2,1,1,1) c64
> Galerkin5.442e-7, old mixed MG its2 true_rel3.447e-14, V-cycle st0
> deterministic finite (norm5.529e+02); 4-rank xz-split grid(2,1,2,1) c64
> Galerkin6.168e-7, old mixed MG its2 true_rel3.531e-14, V-cycle st0 finite
> (norm3.913e+02).  Reverse c64-fine/c128-coarse is rejected by host code
> (PYQSW_MG_FINE64 requires coarse c64) fail-closed.


> 2026-12-26 A1 multi-RHS B=8 (SW Job 11991445, L8): c128 tile1 364.651ms
> vs sequential 716.393ms (1.965), tile2 359.879ms vs 710.586ms (1.975),
> maxdiff0/rel6.785e-9; c64 tile1 228.698ms vs 524.700ms (2.294), tile2
> 229.897ms vs 523.554ms (2.277), maxdiff0/rel2.800e-7; finite.  Scaling
> from B=4 to B=8 is flat (shared-batch bottleneck remains).



> 2026-12-26 A1 performance correction (SW Job 11991668): earlier "1.8-2.3x
> speedup" included per-source applyInit/End and external true-residual checks
> in single_total while multi-RHS timed only the native call.  Isolated L8 B=4
> solve-only: c128 tile1 multi196.611ms vs single173.269ms (0.881), tile2
> 182.735ms vs 173.243ms (0.948); c64 tile1 115.772ms vs 111.868ms (0.966),
> tile2 116.449ms vs 111.876ms (0.961); all-in remains 1.85-2.34x.  Generic
> applyCloverBistabCgMultiRhsQsw ignores rhs_tile and loops RHS serially; only
> mixed clover_mrhs_mixed_impl uses tiled c64 batch solver; plain shared-batch
> kernels M1-M3 remain a real gap.


> 2026-12-26 A5 reverse c64-fine/c128-coarse fail-closed (SW Job 11991970):
> single-rank L8 c64 API with level1 dtype c128 reports "unsupported
> Legacy-MG dtype combination fine=2 coarse=3" and raises QswNativeError
> status 4 (not implemented) — explicit fail-closed.


> 2026-12-26 A5 missing-env fail-closed (SW Job 11992213): c128 API + c64
> coarse assets without PYQSW_MG_FINE64=1 completes setup/Galerkin
> (4.343e-7) but applyCloverMultigridQsw reports "mixed coarse c64 Legacy-MG
> requires PYQSW_MG_FINE64=1" and raises status 4 fail-closed.


> 2026-12-26 A1 c64 plain multi-RHS reuse of existing batch solver — negative
> result (SW Job 11992648, temp PYQSW_QSW_LIB library not installed): routing
> single-rank c64 multi-RHS to `clover_mrhs_c64_solve` gave L8 B=4 solve-only
> ~200.6ms vs serial 111.8ms (0.557/0.548x), slower than generic path, with
> maxdiff1.390e-6; reverted and temp sources/objects/library deleted; production
> libpyqsw_qsw.so unchanged.


> 2026-12-26 SWPyTorch compatibility and multi-rank probe: fixed 6 PEP 646
> starred tuple subscripts in torch_backend.py for Python 3.10 (SWPython
> SyntaxError Job 11993030); local py3.9 compile, 81 tests and upstream
> differentials pass.  Job 11993343 imported torch_backend on SWPyTorch 1.13
> but the 2-rank fake-MPI Python-thread LegacyMultigrid probe made no
> progress for >3 min and was killed; real multi-rank torch comparison needs
> a multi-process/MPI design (still pending).


> 2026-12-26 B1 SWPyTorch single-rank LegacyMultigrid (SW Job 11993737):
> c64 4^4 full-field dof[12,4] min_size=2 levels=2 under SWPyTorch 1.13
> (SWDNN=OFF+blacklist): init1.34s, solve0.20s, iterations3, independent
> Dirac true residual 1.9414e-7, finite=True PASS.  Earlier fake-MPI Python
> thread probe stall is thread-specific; real multi-rank torch needs a
> multi-process/MPI design.


> 2026-12-26 B1 SWPyTorch single-rank parity LegacyMultigrid (SW Job 11993890):
> c64 4^4 parity dof[12,4] under SWPyTorch 1.13: init1.81s, solve0.63s,
> iterations4, Dirac true residual 3.8596e-5, finite=True PASS (<1e-4;
> higher than local CPU 3.2858e-7 consistent with recorded SWPyTorch 4^4 c64
> Clover inverse/complex op ~2e-4 precision).  Full-field Job11993737 also
> passed; single-process SWPyTorch full/parity work; Python-thread fake MPI
> remains unreliable.


> 2026-12-26 A9 odd-extent kernel exploration (temp library SW Jobs 11994210/
> 11994333, not installed): relaxing validate_geometry to allow odd X/Y/Z
> (T even) on single-rank (8,8,7,16) c64 gives finite Gauss, Stout (unitarity
> 2.387e-7) and Clover make/inverse (A*inv 2.980e-7), but Wilson dslash vs
> NumPy reference fails rel0.194.  Root cause: compact parity layout
> t=2*t2+(((x+y+z)&1)^p) needs a t2 shift across odd-extent spatial wraps
> (z=0<->Z-1 does not flip spatial parity while target parity flips), while
> dslash wrappers keep the same t2.  Fix scope: odd-wrap temporal fold in all
> dslash/hopping variants plus variable-size multi-rank halo/global parity
> origin; temp library cleaned, production library unchanged.


> 2026-12-26 A9 odd-extent root cause (corrected): single-rank odd global
> spatial extents make nearest-neighbour wrap connect the same 4D
> checkerboard parity (non-bipartite), so compact parity dslash cannot close;
> reference includes same-parity wrap hops while native compact blocks omit
> them (~2/Z error).  The L32 6CG target has even global dims (32^3x64) with
> odd local extents 11/11/10, so global bipartiteness holds; required work is
> global parity-origin metadata, variable-size halo exchange and parity-
> consistent compact layout per rank (plus Gauss/Stout/Clover already shown
> usable on odd extents).


> 2026-12-26 A1/A6 L16 4-rank time-split mixed Clover BiCGStab (SW Job
> 11994515): grid(1,1,1,4), local(16,16,16,8), phase(1,1,1,-1), B=2:
> plain its9/265.362ms/true_rel4.354e-9; mixed its11/485.850ms/
> 3.972e-10/reldiff6.626e-9, finite=True.


> 2026-12-26 A1 L8 B=4 mixed multi-RHS (SW Job 11994659,
> PYQSW_CLOVER_MIXED=1): c128 its[11,11,11,11], max_true_rel1.021e-10,
> maxdiff vs single mixed5.634e-9, finite; solve-only speedup0.768/0.949,
> all-in1.55/1.91.  c64 path unchanged (mixed env applies to c128 API):
> maxdiff0, solve-only0.960, all-in2.22.  Mixed multi-RHS correct but shared-
> batch solve still not accelerated.


> 2026-12-26 B1 multi-process fake-MPI (SW Job 11994818): local CPU fork+Queue
> 2-rank LegacyMultigrid passes (rel2.0966e-5 finite), but under SWPyTorch
> 1.13 the forked torch child processes produced no result and the parent
> Queue.get(180s) raised Empty (exit1, no child traceback).  Both Python-thread
> and fork multi-process fake MPI are unreliable on SWPyTorch; real multi-rank
> torch needs independent processes with a real MPI launch/comm layer.


> 2026-12-26 A1 PYQSW_MRHS_V8=1 mixed multi-RHS negative result (SW Job
> 11994997, L8 B=4): c128 tile1 497.866ms/tile2 268.684ms (slower than
> non-v8 mixed 263.580/208.636ms), solve-only speedup0.399/0.739; numerics
> correct (rel1.021e-10/maxdiff5.621e-9).  v8 batch path stays opt-in.


> 2026-12-26 A9 non-uniform even z-split 3-rank (SW Job 11995320):
> L16 16^3x32 grid(1,1,3,1), local Z=(6,6,4), origins even: local gauge/Clover
> make+inverse and Clover BiCGStab its9/524.536ms/true_rel5.7065e-9 finite
> PASS.  Odd split (6,5,5) Job11995383 fails early in make_params (local extent
> 5 odd) before native; odd local extents still need relaxed entry validation +
> global parity-origin/variable-halo/compact-layout support.


> 2026-12-26 A9 non-uniform even x-split 3-rank (SW Job 11995535): L16
> 16^3x32 grid(3,1,1,1), local X=(6,6,4), origins even: Clover make/inverse +
> Clover BiCGStab its9/319.544ms/true_rel5.1276e-9 finite PASS; together with
> z-split Job11995320, even non-uniform x/z splits work without C changes when
> origins are even; odd local extents still require validation/parity-origin/
> variable-halo support.


> 2026-12-26 A9 non-uniform even z-split Stout (SW Job 11995654):
> grid(1,1,3,1) local Z=(6,6,4), Stout finite with compact->full unitarity
> err1.075e-9; Clover solve reproduces its9/529.622ms/true_rel5.7065e-9.


> 2026-12-26 A9 odd-split internal-consistency exploration (SW Job 11995959,
> temp library not installed): relaxing validate_geometry to odd X/Y/Z (T
> even) + monkeypatched make_params on 3-rank z split (6,5,5) origins
> (0,6,11) gives Stout unit_err1.075e-9 and Clover BiCGStab its9/529.032ms/
> internal true_rel5.8283e-9 finite.  This true residual uses the same
> multi-rank operator; independent global single-rank operator/solution
> comparison is still required (rank2 origin z=11 odd).  Temp library cleaned,
> production unchanged.

> 2026-12-26 A9 independent global-reference probe attempts (SW Jobs 11996305/
> 11996414, failed/hung): 3-rank L8 z-split (3,3,2) `probe_a9_odd_ref_332.py`
> under the temp odd library first exited with `NameError: make_gauge` (probe
> helper bug, fixed to `make_gauge_local(..., origin=(0,0,0,0))`); the
> resubmitted Job11996414 produced no progress for >2 min (rank0 attempted a
> serial global reference solve inside the MPI job and was suspected to hang)
> and was killed, so no independent reference was obtained.  This is not proof
> of correctness for the Job11995959 internal-consistency result.  Next design:
> precompute and save the serial global reference in a separate single-rank
> bsub job, then compare multi-rank results pointwise.  Temp odd source/library
> cleaned; production library unchanged; local 82 tests pass (1 skipped).

> 2026-12-26 A9 independent global-reference verdict (SW Jobs 11996929/
> 11997277/11997124): a single-rank production-library reference on L8
> 8^3x16 with boundary phase (1,1,1,-1), c128 gives global Clover BiCGStab
> its11/65.263ms/true_rel4.5216e-11 and is saved to disk.  The even control
> split (4,2,2) (3 ranks, origins 0/4/6, production library) matches this
> reference at vs_global_rel2.1268e-16, validating the comparison probe.  The
> odd split (3,3,2) (3 ranks, origins 0/3/6, temp odd library with
> validate_geometry relaxed only for X/Y/Z odd and T even) is internally
> self-consistent (its11/internal true_rel3.6245e-11) but fails against the
> global reference at vs_global_rel2.0979e-1 (per-rank 0.174..0.240).  Thus
> relaxing validate_geometry alone is NOT globally correct; the earlier
> Job11995959 (6,5,5) internal true_rel cannot be taken as correctness
> evidence.  A9 still requires global parity-origin/compact-layout/variable-
> halo support before validation can be relaxed; current Python/C odd-local
> rejection is the correct fail-closed behavior.  Computing the global
> reference in a separate single-rank job (instead of a rank0 serial solve
> inside an MPI job) avoids the earlier hang.  Temp odd source/library cleaned;
> production library unchanged; local 82 tests pass (1 skipped).

> 2026-12-26 A9 retargeted / B7 all-even 6CG grid (SW Jobs 11997441/
> 11997653): upstream PyQCU torch `_operator.py` rejects odd local extents
> on any domain-decomposed parity axis (and KUPL/production docs likewise
> require even local extents), so odd-local parity support is not part of
> upstream alignment; current qsw fail-closed validation is consistent with
> upstream.  B7 L32 6CG is therefore retargeted to all-even grid (2,1,1,3):
> X split 2 (16), T split 3 (64 -> 22/22/20, all even), Y/Z unsplit.
> * Job11997441: L8 8^3x16, 3-rank grid(1,1,1,3), local T=(6,6,4) origins
>   0/6/12, production library, boundary phase (1,1,1,-1), c128; Clover
>   BiCGStab each rank its11/internal true_rel4.5216e-11 finite; versus the
>   saved independent global reference vs_global_rel1.6638e-16 PASS.
> * Job11997653: L8, 6-rank grid(2,1,1,3), local X=4 origins 0/4 and local T
>   by t-coord (6,6,4) origins 0/6/12 (2D non-uniform even x/T); each rank
>   its11/internal4.5216e-11 finite; vs_global_rel1.6336e-16 PASS.
> Thus existing host halo/compact already handles variable even 2D x/T
> splits with no C changes.  Next: L16 6-rank grid(2,1,1,3) (local X8, T
> 12/12/8), then one L32 6CG grid(2,1,1,3) job when quota allows.

> 2026-12-26 B7 L16 6-rank grid(2,1,1,3) independent reference (SW Jobs
> 11997893/11997974): single-rank production L16 16^3x32 phase(1,1,1,-1)
> c128 global Clover BiCGStab its12/908.883ms/true_rel3.0820e-11 finite
> (norm2.0873e+03, saved).  Six-rank grid(2,1,1,3) with X split origins 0/8
> and T split origins 0/12/24 gives local dims (8,16,16,12) for t-coords
> 0/1 and (8,16,16,8) for t-coord 2 (all even); each rank its12/
> 202.2..264.1ms/internal true_rel3.0820e-11 finite and matches the global
> reference at vs_global_rel1.8357e-16 (per-rank 1.8298e-16..1.8415e-16)
> PASS.  Together with L8 Job11997653, B7 all-even 6CG grid(2,1,1,3) passes
> L8/L16 independent-reference validation.  Next: L24 6CG grid(2,1,1,3)
> (local X12,Y24,Z24,T22/22/20) baseline/performance, then one L32 6CG
> grid(2,1,1,3) job when quota allows.

> 2026-12-26 B7 L24 real-gauge 6CG grid(2,1,1,3) (SW Job 11998298):
> geometry correction: the real L24 LIME is 24^3x64 (not x48), so grid
> (2,1,1,3) has local X12,Y24,Z24 and T split (22,22,20) origins 0/22/44
> (all even; earlier T16/16/16 notes corrected).  Six-rank single-node
> production library, -share_size 8192, c128, phase(1,1,1,-1): local dims
> (12,24,24,22) for t-coords 0/1 and (12,24,24,20) for t-coord 2; LIME load
> 8.756..9.254s; gauge unitarity 4.4e-16..6.7e-16; Clover make p0
> 2095.5..2716.9ms, p1 1348.7..1448.6ms, inverse check 4.4e-16..7.77e-16
> finite; Clover BiCGStab mass0.1/atol1e-6 its10, solve 949.3..1005.1ms,
> distributed Dirac true_rel5.589e-7 finite; all ranks DONE.  Initial L32
> memory estimate ~12.3GiB suggested arbitrary deferral; however the
> memory-optimized sample-check probe succeeded on real L32 gauge below.
>
> 2026-12-26 B7 L32 real-gauge 6CG grid(2,1,1,3) (SW Job 11999757, PASS):
> 6 ranks, -share_size 15000, c128, phase(1,1,1,-1), online L32x64 LIME;
> X origins0/16 (local X16), T origins0/22/44 (local T22/22/20), Y/Z=32.
> LIME load 20.507..21.439s; gauge unitarity4.4e-16..8.9e-16; Clover p0
> 5078.8..6203.6ms, p1 4321.1..4538.1ms, inv5.55e-16..6.66e-16 finite;
> Clover BiCGStab mass0.1/atol1e-6 its10, solve2236.0..2471.9ms, distributed
> Dirac true_rel3.879e-7 finite=True; peak RSS2.74..3.00GB/rank (~17GB RSS
> total incl. solver workspace); all DONE.  Together with Jobs11997653/
> 11997974/11998298, B7 all-even 6CG grid(2,1,1,3) is validated on L8/L16
> independent references and L24/L32 real gauges; remaining A10 L32 outer/
> post tuning and L48/cross-node runs are quota-gated.


> 2026-12-27 new taskbook: active taskbook moved to `logs/v20261227.txt`
> (2026-12-26 history archived in `logs/v20261226.txt`).  It records the
> next-wave optimization plans: A1 M1-M3 shared batch LDM/DMA kernels without
> shrinking the full z-tile, A5/A6 nonuniform fused allgatherv, A2 levels>2,
> A4 local builder perf/dedup, quota-gated L32/L48 production, B1/B3/B5
> real-process L16-scale comparisons, B6 continuous upstream differentials,
> C4 PyQCD/einsum 278/278 regression with `PYQCD_EINSUM_PROFILE=0`, and SW
> utilization/skills absorption KPIs.  B2 deprecated local strict-windowed
> builder components remain N/A.  Monitoring switched to the new taskbook
> (session 100 s Monitor `bocg9x1v6`, re-armed after `bozzp9tak` expired; independent daemon PID 18585).


> 2026-12-27 A1 M1 first step (Jobs12015291/12015381/12015535/12015611):
> added c64 row-major batch compact Clover kernel `compact=3`
> (`clover_apply_compact_ldm_batch_c64`, loads the 72-row inverse tile once
> per site tile and streams per-RHS src/sub/out through fixed LDM buffers with
> the single-source summation order) and an opt-in single-rank plain c64
> lockstep path (`PYQSW_MRHS_C64_BATCH=1`; pack row-major inverses once,
> planar<->RHS-major conversion, fail-closed true-residual checks,
> `iterations_out/relative_out`).  Production SW library 1523173 B sha256
> e4ab6297…7bed.  L8 c64 multi 84.13/86.85ms vs generic 97.33/97.40ms
> (solve-only 1.338/1.275, maxdiff1.192e-6), L16 c64 multi 1064.79/1063.99ms
> (solve-only 1.397/1.399, maxdiff0.0), but L16 generic baseline
> 1047.18/1028.81ms is slightly faster, so opt-in remains default-off;
> L16 mixed multi-RHS regression unchanged (its[11,11,11,11], rel3.301e-10,
> maxdiff0).  A debugging fix set `b.gauge = gauge` after resolve_solver for
> the batch path (pre-fix Job12014927 hit CPE DMA alignment fault).

> 2026-12-27 A1 M1 closure (Jobs12018052/12018105/12018166/12018258/12018405):
> the L8 maxdiff 1.192e-6 came from the single-source BiCGStab early
> `||r-alpha v||<=tol` half-step (`x_o += alpha*pvec`, stop before the omega
> step), which the batch lockstep loop only checked after the full step.
> Mirroring the per-RHS alpha half-step check/update/freeze dropped L8 maxdiff
> to **0.000e+00** (RHS0 rel 1.170e-7 -> 1.576e-7 matching single, its
> [8,7,7,7], max_true2.116e-7).  The row-major batch compact Clover lockstep
> path is now default-on for eligible single-rank plain c64 multi-RHS
> (`PYQSW_MRHS_C64_BATCH=0` falls back to generic; non-block-diag/mpi/n_rhs>16/
> warm-start/c128 keep the existing fallback).  New production library
> 1528881 B sha256
> `9d4c5ed7cdbb6e29bf9c91ad71643cf72c1f530503810e501c7e7db2c2d94de0`
> (qsw_host.c sha256 `070f6dbbe7cc51000bf9c684d63625f46b104f016631ff2bf6a0e33017400c3d`,
> slave unchanged `3e3fa035…3aa`).  Single-rank measurements (B=4):
> - L8 c64 default (Job12018405): multi **81.20/72.79ms** vs generic
>   97.33/97.40ms, solve-only1.361/1.521, all-in3.326/3.706, maxdiff0; c128
>   unaffected (161.55/155.60ms, maxdiff0);
> - L16 c64 (Job12018105): multi **968.51/835.43ms**, its[7,7,7,7],
>   max_true2.768e-7, maxdiff0, solve-only1.535/1.777, all-in3.758/4.214;
> - L8 B=2 (Job12018166): 40.32/40.50ms, its[7,7], maxdiff0; B=8
>   (Job12018258): 138.12/121.70ms, its all 7, solve-only1.601/1.827, maxdiff0;
> - negative: dense prepare/initial rhs_sym matching (Job12017485) did not
>   change the L8 difference and added slight overhead; reverted
>   (log v20261227012651.txt).

> 2026-12-27 A1 multi-rank plain c64 extension (Jobs12018867/12018944/12019045):
> batch lockstep is gated by geometry `grid[1]=grid[2]=1` with valid dims/even
> T instead of `!b.mpi_mode`, enabling single-rank and x/t-split multi-rank
> while xz-split falls back to generic.  L16 multi-rank checks (B=2,
> `probe_l16_mrhs_mpi_align.py`, c128 unaffected):
> - 2-rank x-split grid(2,1,1,1) local(8,16,16,32) (Job12018867): c64
>   tile1/2 **278.599/243.536ms** (previous generic Job12006606
>   315.885/314.817ms, about -12%/-23%), its[7,7], max_true2.736e-7,
>   **maxdiff0.0** finite;
> - 2-rank t-split grid(1,1,1,2) local(16,16,16,16) (Job12018944): c64
>   **342.518/308.603ms**, max_true2.787e-7, maxdiff0.0;
> - 4-rank x-split grid(4,1,1,1) local(4,16,16,32) (Job12019045): c64
>   **132.907/131.513ms**, max_true2.833e-7, maxdiff0.0; c128 maxdiff0.
> Final production library rebuilt from byte-identical committed source:
> `libpyqsw_qsw.so` 1528881 B sha256
> `8d5e2dae3386856c80405b6c27ecb5c86dd2799801fce90d3489b3bd27de3be9`,
> `qsw_host.c` sha256
> `a4b6a6b5bf5d5e5c6642bdf8e7f9e8ff4ed2e36f78cf0e6fc99acc1209506c5c`;
> Job12019154 default L8 recheck c64 81.086/72.501ms, maxdiff0.

> 2026-12-27 A1 M1 c128 shared batch kernels and default enable
> (Jobs12019541/12019650/12019903/12019977/12020012/12020091/12020291/
> 12020579): added `qsw_dslash_batch_ldm_c128.h` (RHS chunking within the LDM
> budget preserving the full z-tile; halo buffers [n_rhs][12][face] for
> x/t-split multi-rank), a c128 row-major batch compact Clover kernel, and a
> c128 lockstep BiCGStab.  The c128 workspace uses 8 batch vectors
> (x_o/rv/r_tilde/pvec/v/sv/tv/tmp, reusing v/pvec during initialization;
> persistent <=512MB), and c128 now passes the default-enable gate (same
> geometry gate as c64; `PYQSW_MRHS_C128_BATCH=0` falls back to generic).
> An 8-vector aliasing bug (b__o/rhs_sym wrongly aliased prepare temps sv/tv;
> Job12019903 hit fail-closed true residual 1.32e3) was fixed by aliasing
> v/pvec instead.  Final production library **1562805 B** sha256
> `75ec81e995cb53f949c05276e2bd95dd17ef7ccb8285ecb6a5320544d76ec69a`
> (qsw_host.c `41b5f546…ace60`, qsw_slave.c `0ef60461…f109`, new header
> `330b4cd8…4d0d`).  Measurements:
> - L8 final default (Job12020579): c128 multi **134.865/114.902ms**
>   (its[10,9,10,9], rel max3.085e-9, max_true3.085e-9, maxdiff0,
>   solve-only1.421/1.578, all-in2.830/3.234), c64 80.14/71.63ms maxdiff0;
> - L16 c128 8-vec (Job12020012): **2019.843/1763.524ms** vs generic
>   2064.867/2058.112ms (cold -2.2%/warm -14.3%), solve-only1.393/1.594,
>   all-in2.737/3.084, its[9,9,10,9], max_true7.256e-9, maxdiff0; 9-vec
>   initial version Job12019650 was 2074.06/1784.16ms;
> - multi-rank L16 B=2: 2-rank x-split c128 Job12020091 **560.206/499.688ms**
>   vs old generic 619.005/606.287ms (-9.5%/-17.6%); 4-rank x-split default
>   Job12020291 c128 **316.589/263.895ms** vs generic 337.253/307.512ms
>   (-6.1%/-14.2%), c64 148.016/134.811ms; all maxdiff0/true residual pass.

> 2026-12-27 A1 M1 xz-split batch path (Jobs12021482/12021661/12021826/
> 12022003/12022045/12022150/12022558): phase1 halo header gained Gz>1 low/high
> z-face packing and high-face backward-hop precompute (compact scalar hop
> `hop_compact_c64/c128`); c64/c128 batch dslash headers support Gz>1 (forward
> last slice uses recv_fwd[2] + local gauge, backward first slice accumulates
> recv_bwd[2]); geometry gate is now `grid[1]=1` (includes xz-split) and
> single-RHS Gz>1 also routes to the tiled phase1/p2 path.  Final production
> library **1579249 B** sha256
> `22174f6b94da63d78f7a14390381c61a09d864e5539bcc5eac594d05e3238f35`
> (host `a706611a…929d2`, slave `0f910e6c…49eab`, batch headers
> `dd0131e6…ad95e`/`ebaa2dd0…3e64d`, phase1 header `0bd31283…e011f`).
> L16 4-rank xz-split grid(2,1,2,1) B=2: final default c128
> **344.575/283.955ms** (its[10,10], rel[2.078e-9,2.406e-9], max_true2.406e-9,
> maxdiff0), c64 **159.609/138.957ms** (its[7,7], max_true2.802e-7,
> maxdiff0); current generic (env=0) c128 367.450/333.885ms, c64
> 164.871/163.432ms, batch ~3-15% faster; L8 default single-rank regression
> Job12022150 passed (c128 134.587/115.133ms, c64 79.657/71.348ms, maxdiff0).

> 2026-12-27 A1 M1 Gy-split / arbitrary 4D multi-rank splits
> (Jobs12022965/12023009/12023036/12023338): phase1 halo header gained Gy>1
> low/high y-face packing and high-face backward-hop; c64/c128 batch headers
> removed the Gy=1 restriction and fixed y-face halo indexing; batch geometry
> gate/dispatch generalized to arbitrary grids (dims>0, even T), with single-RHS
> Gy>1 using phase1/tiled_mr too.  Final production library **1571820 B**
> sha256 `52c36dadd4155284bd4fd8be867f1f95097bc61941a65ccd0559544c5170e24c`
> (host `defe7ee2…b066a`, slave `778cc087…6eee97`, c64 header `a455e9a2…fbcf19`,
> c128 header `3c17ba3c…6231`, phase1 header `e91e11b5…6b8f`).
> L16 4-rank xy-split grid(2,2,1,1) B=2: default c128
> **306.269/248.589ms** (its[9,9], rel[5.413e-9,5.752e-9], max_true5.752e-9,
> maxdiff0), c64 **156.242/138.403ms** (its[7,7], max_true2.782e-7, maxdiff0);
> current generic (env=0) c128 334.127/305.804ms, c64 162.826/161.173ms,
> batch ~4-19% faster; combined yz-split grid(1,2,2,1) c128 339.551/284.540ms,
> c64 160.520/141.685ms, maxdiff0.

> 2026-12-27 A1 M3 mixed multi-RHS reuse (Jobs12023613/12023706/12024749/
> 12024815/12024910): c64 solver persistent workspace now covers compact2/4;
> mixed B>=2 switches to row-major compact4 (`QswMixedCache` adds
> `cei_rm/coi_rm`, 16-site blocked transpose from site-major cache, float scale
> matching single-source; not built for rhs_tile=1), while B=1 keeps
> site-major compact2; `PYQSW_MRHS_V8=1` unchanged.  First attempt packed from
> the Clover matrix instead of inverse and was caught by fail-closed true
> residual 14.37 (Job12023805); transpose fixed it.  Final production library
> **1579821 B** sha256
> `8cf622d2ed7c46ab6b8b5443db770fd93e968394a6c9f9594d9ab9afef71557d`
> (host `286c36f8…166c`, slave `96637023…de82`).  L16 mixed
> 3529.495/2803.266 -> **3283.438/2473.146ms** (-7.0%/-11.8%,
> solve-only0.771/1.005, maxdiff0); L8 mixed 256.652/198.311 ->
> **252.344/186.712ms** (maxdiff0); plain L8 default regression Job12024910
> passed (c128 140.25/120.54ms, c64 80.92/72.38ms, maxdiff0).

> 2026-12-27 follow-up (Jobs12025864/12025902/12025214/12026075/12026163):
> caching the mixed outer mws_* workspace lowers L16 tile1 3281.73 ->
> 3214.97ms (tile2 2462.29ms) and L8 to 253.47/185.99ms, maxdiff0; current
> production library 1579869 B sha `cc44aa57…d74d` (host `7bf0905e…782c`).
> L24 6CG regression Job12025214 rel5.589e-7/its10 matches; nonuniform batch
> MG fallback Job12026075 Galerkin4.870039e-7, batch its[2,2]
> true_rel3.541e-14; mixed 2-rank Job12026163 c128 1084.39/721.04ms
> maxdiff0, c64 plain 245.07/245.06ms.

> 2026-12-27 A5/A6 nonuniform fused batch and batch coarse convergence fix
> (Jobs12028192/12028370/12028438/12028600/12028641/12028892/12028950/
> 12028988/12028670/12028790): `QswCoarseNbCache` supports axis-separable
> variable gather offsets / per-peer volume strides and variable-size P2P
> exchange (host path opt-in); batch coarse adds per-RHS relative-residual
> all-reduced early stopping (L16 6-rank coarse_its 44 -> 6); nonuniform
> coarse defaults to per-RHS native `applyMultigridACoarseSolveQsw`;
> nonuniform B<=2 disables v8 and uses scalar batch; the nonuniform
> sequential fallback was removed.  L16 6-rank grid(2,1,1,3) B2 0.698 s vs
> sequential 0.771 s (1.10x, true_rel3.541e-14), B8 1.898 s vs sequential
> 3.086 s (1.626x, true_rel3.552e-14); uniform L8 single/2-rank MRHS
> regressions PASS (REL1.68e-14/2.1e-14).  Final production library 1579946 B
> sha `a83f4577…94a0` (host `3ab4439c…3e30`); see `logs/v20261227060900.txt`.

> 2026-12-27 A4 batched S application in tagged builder (Jobs12030160/12030225/
> 12030291/12030337/12030395/12030493): `PYQSW_MG_TAGGED_APPLY_BATCH` default
> 4 batches c64/c128 batch dslash + compact3 Clover; extra buffers
> 3*chunk*vbytes; dense/smoothing fall back to per-run kernels.  L16 6-rank
> nonuniform stencil 0.932-0.939 -> 0.800-0.807 s (-14.5%), L8 2-rank
> 0.212 -> 0.151 s (-28.8%), L8 c128 0.323 -> 0.271 s (-16.1%), Galerkin/
> true_rel bit-identical to baseline; chunk8 neutral; final production library
> 1579946 B sha `541070f9…c50e` (host `b3544e40…79b1`); see
> `logs/v20261227064200.txt`.

> 2026-12-27 B3 real SWPyTorch 2-MPE `build_stencil` attempt (no production
> change): module-level default `torch.Tensor(...)` triggered an 8GB cross
> malloc error at import (temporary None defaults bypassed it); after generating
> inputs/matvec in numpy, `build_stencil_torch` still hit the same malloc error
> inside `_probe_point_fast_torch`, and extending SWT_BLACKLIST did not help
> (Jobs12031813/12031921/12032052).  Local/CPU upstream diffs remain PASS;
> later resolved: direct shell-inherited env caused the malloc error; wrapper
> sourcing env inside the job plus functional apply_stencil additions passed
> Job12032626 (see next block).

> 2026-12-27 B3 real SWPyTorch 2-MPE `build_stencil`/`build_stencil_mt` PASS
> (Job12032626, wrapper sourcing environment inside the job): replaced
> `out += torch.einsum` in `apply_stencil_torch`/`_stencil_matvec_batch_torch`
> with functional additions (avoiding SWPyTorch complex `__iadd__` dispatch
> failure), and deferred LegacyMultigrid default tensor construction to init;
> MT_FAST/MT_SLOW/MT_BATCH maxdiff0 (both ranks), Galerkin rel2.436953e-7,
> identical rank stencil SHA `dfd1b254…`, PASS=True; 84 local tests OK; see
> logs/v20261227074200.txt.

> 2026-12-27 A4 builder contract batch 12 -> 33 (Jobs12034992/12035083/
> 12035159): L16 6-rank nonuniform contract 0.208 -> 0.179-0.180 s (-13.6%),
> stencil 0.800-0.806 -> 0.780-0.790 s; uniform L8 2-rank stencil 0.151 ->
> 0.146 s; c128 contract 0.068 -> 0.057 s; all numerics bit-identical;
> production library 1579946 B sha `57025ba4…29dcc` (host `456d376d…0b06`,
> slave `c577b882…5346`); see logs/v20261227084700.txt.

> 2026-12-27 A2 levels>2 contract conclusion: upstream
> `test_pyqcu_test_mg_levels.py` states KUPL has no coarse-to-coarser operator
> builder and refuses mg_levels>2 with a named ValueError (wiring tests only);
> pyqsw C Legacy-MG keeps explicit fail-closed aligned with upstream KUPL;
> torch LegacyMultigrid multi-level remains the Python reference.

> 2026-12-27 4.E-2 plain/mixed multi-RHS arbitrary n_rhs and rhs_tile tiling
> (Jobs12037444/12037572/12037616/12037651): plain c64/c128 accept arbitrary
> `n_rhs` with lockstep tiles of at most `rhs_tile` (cap 16), one packed
> block-diagonal inverse plus persistent workspace, global planar-stride direct
> I/O (no chunk copies) and per-tile fail-closed true residuals; mixed c128
> lifts the `n_rhs<=16` cap (default tile 4, cap 8) with `mws_*` reuse.  L8
> single-rank B=20, 2-rank grid(2,1,1,1) and 4-rank grid(2,2,1,1) B=18, and L16
> single-rank B=20 all match generic serial solves with maxdiff0, identical
> iterations and passing true residuals.  Production library 1579956 B sha
> `62cb57ab…` (host `87e15591…`, qsw.py `3d9971e0…`); see
> `logs/v20261227095353.txt`.

> 2026-12-27 4.E-2 follow-up: Legacy-MG MultiRhs and wide-MG batch accept
> arbitrary n_rhs with rhs_tile tiling (Jobs12038278/12038576).  Mixed_coarse
> MultiRhs packs per-tile planar inputs for the wide batch kernel and writes
> global iterations/residuals; direct wide batch adds a public tiling wrapper
> for n_rhs>16 (default tile 4, `PYQSW_MG_MRHS_TILE`, peak per-tile
> allocated_bytes).  L8 single-rank B=18 and L16 single-rank B=17 match the
> single-source reference with vs_single≈2e-14, true_rel≈1.7e-14, maxdiff0 and
> all converged; L16 batch is ~1.8-2x slower than the single-source reference
> (performance follow-up).  Production library 1588202 B sha `367ce02d…`
> (host `2e552537…`, qsw.py `51ad0db9…`); see
> `logs/v20261227101700.txt`.

> 2026-12-27 4.E-1/4.E-4: new `pyqsw.qsw.mrhs`/`MRHS`/`dirac_mrhs` high-level
> facade (`pyqsw/qsw/mrhs.py`) with give/init/run/end, strict validation and
> reference retention, list replacement, `mrhs_batch` grouping, qsw native
> standalone/mixed/MG and torch backend routing, and full report scope/tile/
> granularity/stop_reasons fields; CUDA/KUPL backends and qsw `coarse_assets`
> fail closed.  SW: L8 single-rank standalone/mixed/MG PASS (Job12039348), L16
> single-rank standalone PASS (Job12039398), L8 2-rank grid(2,1,1,1)/4-rank
> grid(2,2,1,1) batch vs single maxdiff0 (Jobs12039448/12039502); local 88
> tests OK.  See `logs/v20261227104000.txt`.

> 2026-12-27 4.E-2/3 batched warm start and env aliases
> (Jobs12040100/12040412): plain c64/c128 multi-RHS reads the odd initial
> guess block, freezes initial-converged RHS at zero iterations, fixes the
> generic serial guess copy, and warms per rhs_tile chunk (mixed stays cold,
> MG fused cold fail-closed); upstream aliases `PYQCU_CLOVER_BISTABCG_MIXED`/
> `PYQCU_MG_FINE64`/`PYQCU_MG_COARSE_C64` accepted.  L8/L16 single-rank B=18
> maxdiff0, fewer iterations, zero-iteration initial guesses and env-alias
> maxdiff0 all PASS; production library 1588533 B sha `43568ff3…` (host
> `afe8c283…`, qsw.py `fca23e08…`, mrhs.py `ae023a43…`); see
> `logs/v20261227105500.txt`.

> 2026-12-27 4.E-5 ABI behavior audit: added 3 missing header declarations so
> header 64 == ctypes `_SIGNATURES` 64; audited Init/End, Wilson, Clover/
> multi-RHS (n_rhs/rhs_tile/warm/mixed), MG, Legacy-MG (levels2/outer
> fail-closed/mixed), Strict (N/A)/extensions/CUDA (N/A) behavior and
> fail-closed contracts; explicit open items recorded (nonuniform per-RHS
> default, levels>2/non-FGMRES outer, facade coarse_assets/upstream diffs,
> L16 batch performance).  No binary change (1588533 B sha `43568ff3…`); see
> `logs/v20261227110000.txt`.

> 2026-12-27 L16 single-rank MG batch coarse closure (Jobs12041388/12041636/
> 12041956/12042268/12042345): single-rank uniform coarse uses native per-RHS
> BiCGStab (multi-rank unchanged), coarse 11.93 -> 0.148s (80.6x), batch
> 19.27 -> 7.51s (2.57x, per-RHS 0.94s beats single 1.24s); L8 B=18 all PASS;
> loop-reorder negative result 16.76s reverted.  Production library 1588537 B
> sha `61159d35…` (host `fe777641…`); see `logs/v20261227112500.txt`.

> 2026-12-27 4.E open-item audit closure (no binary change): verified per-RHS
> freeze/stop paths in plain `done[r]`, mixed `active[r]`, wide-MG
> `conv[r]/est_done[r]` and coarse batch tol allreduce; facade
> `coarse_assets` matches upstream native non-consumption (qsw fail-closed,
> torch passes through); see `logs/v20261227113000.txt`.

> 2026-12-27 L24-stab88 complete-matrix production run (48 core groups,
> grid(6,1,1,8), real L24 LIME): all 6 scenarios of
> point/wall/laplace-eigen x MG/mixed passed (48/48 ranks st=0, conv=1,
> finite=True, true-residual fail-closed); MG prod_total 45.683/46.986/
> 48.498s (solve 33.577/33.787/37.100s, per_src 2.798/2.816/3.092s;
> point/MG <=47.492s AC9R baseline); mixed solve 83.754/96.254/103.414s,
> total 98.452/113.639/119.957s; laplace-eigen used 48-rank 10x0.12 Stout
> spatial links at t=0 plus a single-rank native Laplacian plain Lanczos
> (lambda=7.657117468309e-02, true_res=6.608e-7, 310 it).  Production library
> unchanged 1588537 B sha `61159d35…`; see `logs/v20261227122100.txt`.

> 2026-12-27 L32 48-core-group nonuniform run (grid(4,2,2,3), T parts
> [24,24,16]): laplace-eigen source from 48-rank 10x0.12 Stout spatial links
> at t=0 (Job12045620 load8.366/stout10.406/boxes16/unitarity2.890e-10) plus
> single-rank native Laplacian plain Lanczos (Job12045731
> lambda=7.155126440142e-02, true_res=8.950e-6, 400 it/401 mv, total56.592s);
> MG point Job12045361 solve217.645s per18.137s prod249.540s, wall Job12045802
> solve208.052s per17.338s prod242.198s, laplace Job12046109 solve236.709s
> per19.726s prod269.178s (48/48 ranks st0 finite conv1; laplace max true_rel
> 1.214e-8 slightly above 1e-8).  point/mixed Job12046282 solve226.216s
> per18.851s total254.183s max_true_rel4.748e-9; wall Job12046489 solve220.841s
> per18.403s total246.625s max_true_rel4.934e-9; laplace Job12046764
> solve247.384s per20.615s total272.145s max_true_rel4.900e-9; laplace/MG
> rerun Job12047196 with MG_TOL=5e-9 gives max true_rel5.289e-9, solve249.853s,
> prod281.746s, its80x8+66x4 all passing; L32 MG and mixed total times are
> essentially on par (1.01-1.02x); see logs/v20261227125900.txt.

> 2026-12-27 §4.F top-level PyQCU full API/numerical compatibility layer
> (`logs/v20261227144300.txt`): added `pyqsw/{cann,api,lattice,tools,smear,
> solver,torch}`, `production.py` (87 helpers, upstream HDF5 schema), all 103
> top-level lazy exports resolve; five four-stage facades gained SW
> `backend='qsw'`; torch 4^4/L8 diffs exact, mrhs Torch four combinations
> maxdiff0/report keys match; 95 local tests OK (1 skip), C4 278/278; SW random
> L8/L16 matvec/lap/eigen diffs ~1e-14/1e-15; L16 mrhs mixed mass0.1 PASS;
> physical L24 Job12050807 top-level production+stout+matvec+mrhs MG 12 sources
> total72.870s solve51.743s rel<=5.163e-9 all finite; SWPyTorch torch Stout NaN
> fixed via NumPy fallback, and `applyPlanQcd` C ABI ported (C++ greedy planner
> compiled with `swg++ -std=c++17`; SW Job12053064 fixed 12 cases /
> `_native.plan` 3/3 / random 120/120 / numeric 44/44 PASS); only prior C
> performance boundaries remain.

> 2026-12-27 §4.F `applyPlanQcd` C ABI closure (`logs/v20261227151000.txt`):
> ported upstream `plan_core.cpp`/`apply_plan.cpp` into
> `cpp/einsum/src/{plan_core.cpp,sw_plan.cpp}` + `include/einsum_plan.h`;
> `make.sh` builds host C++ planner with `swg++ -std=c++17`; greedy path/cost/
> largest match Python `contract_path(optimize='greedy')`; unsupported
> planner/memory-limited requests fail closed for Python fallback; local
> `libsw_plan_test.dylib` differential 500 random cases PASS; SW compute node
> Job12053064 12 fixed + 3 `_native.plan` + 120 random + 44 numeric regression
> PASS; C4 local 278/278 retained.

> 2026-12-27 qsw Legacy-MG facade `outer='fgmres'` closure
> (`logs/v20261227152500.txt`): `pyqsw.qsw.mrhs._qsw_legacy_mg_outer_words`
> encodes the SW C outer word; `bicgstab` keeps the historical SW default
> (raw0/pre2/post20), `fgmres` writes the `FGMRES|MR|encode_mu_post` layout,
> and CA-GCR/Chebyshev/levels>2 stay fail-closed; added a local unit test.
> SW L8 Job12053656: same-parameter bicgstab vs fgmres maxdiff0, its2/2,
> rel5.629e-6, finite; default fgmres pre0/post20 its2 rel1.102e-5; CA-GCR
> raises NotImplementedError; total12.284s PASS.

> 2026-12-27 L32 nonuniform MG batch fused Schur optimization
> (`logs/v20261227155400.txt`): `dslash_fuse_ok`'s Gy=Gz=1 guard forced L32
> grid(4,2,2,3) post-smoothing onto per-RHS scalar `wide_mg_schur_raw`, while
> `dslash_batch_p2_c64`/`dslash_halo_phase1_c64` already support arbitrary 4D
> splits and fused Clover. Added `dslash_batch_fuse_ok` (batch LDM
> rows=12*B+21+72, tz capacity check) into `wide_mg_schur_batch_raw` preserving
> the old fuse check, and populated `gauge_time_cache` in
> `spawn_dslash_batch_c64`. 2-iter profile Job12054043->12054393: post
> 3.171->2.491s, solve 6.033->5.327s, identical true_rel; full L32 point/MG
> 12-source production Job12054519: identical iterations/true_rel
> (<=5.426e-9), solve217.645->180.158s (-17.2%), prod249.540->211.077s
> (-15.4%, 1.182x), 48/48 st0 finite; vs mixed point 254.183s MG leads 1.204x.
> Final library 1588580B sha `b60743fd...` smoke Job12054965 post2.474s/
> solve5.345s same residual; alternative grid(16,1,1,3)/factors(2,4,4,4)
> Job12054767 2-iter solve4.462s (-16.2%) awaits full convergence validation.

> 2026-12-27 16:00 L32 batch fused Schur multi-rank regression
> (`logs/v20261227160000.txt`): L8 4-rank grid(2,2,1,1) qsw Legacy-MG mrhs
> facade (mixed c64 fine, mg_grid(2,2,2,2), 2 random sources) Job12055290:
> batch B=2 (new fused batch path) vs single B=1 maxdiff=0.000e+00,
> its[1,1], rel1.02e-7/1.01e-7, finite=True, ok=True on final library sha
> `b60743fd...`.

> 2026-12-27 16:25 L32 v8 Gy/Gz extension + alternative grid validation
> (`logs/v20261227162500.txt`): `dslash_v8_p1/p2_c64` gained Gy/Gz compact
> halos and host/slave dropped the Gy=Gz=1 guard; L8 4-rank Gy=2 Job12055964
> and Gz=2 Job12056009 batch vs single maxdiff0/its[1,1]/rel1.01e-7/finite;
> L32 grid(4,2,2,3) 2-iter profile Job12056033 post2.474->1.155s, solve
> 5.345->4.000s; full point/MG 12-source Job12056115 identical its/true_rel
> (<=5.426e-9), solve133.706s (-25.8% vs no-v8 180.158s), prod166.186s
> (-21.3% vs 211.077s), per11.142s, 48/48 st0 finite, 1.529x prod/1.692x
> solve vs mixed point; library 1588636B sha `a5a3c1a8...`. Alternative
> grid(16,1,1,3)/Tparts[24,16,24]/factors(2,4,4,4) full production
> Job12055593 solve156.634s/prod193.671s/48 ranks st0 finite/true_rel
> <=5.745e-9, now slower after v8, kept as fallback.

> 2026-12-27 16:41 L32 wall/MG v8 full 12-source production validation
> Job12056638 (`logs/v20261227164100.txt`): iterations identical to baseline
> [63,63,60,...], conv all1, true_rel identical item-by-item (max7.898e-9);
> solve126.298s (-39.3% vs 208.052s), per10.525s, check10.932s, prod158.790s
> (-34.4% vs 242.198s), raw169.722s, 48/48 st0 finite; vs mixed wall
> 1.553x/1.748x; library sha `a5a3c1a8...`; L32 laplace/MG v8 full rerun
> closed later in Job12061681.

> 2026-12-27 17:12 PyQCU CLI/self-test interface completion
> (`logs/v20261227171200.txt`): added `pyqsw/_selftest.py` (torch/qsw layers
> with independent residuals, lattice/MPI/rank contracts, native library path
> check) and rewrote `pyqsw/__main__.py` (`--selftest [--json] [--lattice]`,
> `collect()` dependencies/backends, legacy `--version`/`--json` preserved);
> fixed SWPyTorch-without-LAPACK `torch.linalg.det` via explicit 3x3 cofactor
> determinant in lattice/torch_backend. Local 99 tests OK (1 skip); SW
> Job12057405 (torch FAIL/qsw PASS) -> Job12057891 (torch PASS its87
> rel1.234e-6 5.301s, qsw PASS its14 rel3.816e-7 0.269s, overall PASS).

> 2026-12-27 17:23 Upstream mrhs batch-backend contract test port
> (`logs/v20261227172300.txt`): `test_pyqcu_compat` adds the torch batch-vs-
> single contract (outer=fgmres, smoother=mr, mu_pre0/mu_post20, standalone
> and levels2 MG); independent residual/difference/report checks PASS; local
> 99 tests OK (1 skip).
> 2026-12-27 PyQCU public API/numerical contract closure
> (`logs/v20261227180000.txt`): torch_backend now uses `pyqsw.api` types
> (removing mirror classes), fixed the `TorchLinearOperator` facade pointer,
> restored upstream torch-solver signatures and the `tools.vdot` hook, added
> `_gmres`/`_laplacian_eigen`/`_legacy_multigrid` compatibility shims and the
> LegacyMultigrid `with` lifecycle; the mrhs torch path preserves object
> identity, resolves LegacyMultigrid dynamically, pins `PYQCU_PROCESS_GRID` and
> supports close/end; fixed leftover pyqcu imports in production/multigrid.
> Public `__all__` and signature audits match upstream; adapted upstream public
> contract tests mostly PASS (remaining are CUDA/KUPL/strict-MG/fixture N/A or
> test-string rewrites); local 101 tests OK (1 skipped).
> Same-day SW mpi4py compatibility fix: importing mpi4py after torch on
> SWPyTorch segfaulted in the native extension loader (faulthandler at
> `_mpi_compat.py:16`); `_mpi_compat.py` now skips real mpi4py on `sw_64` by
> default and uses the pure-Python/shared-file fallback (`PYQSW_USE_MPI4PY=1`
> overrides; non-SW hosts keep real mpi4py), with a new fallback regression.
> After re-upload, SW Job12060208 selftest PASS (torch its87
> rel1.234304e-6 5.294s; qsw its14 rel3.816238e-7 0.316611s; overall PASS/
> EXIT_CODE=0); local 102 tests OK (1 skipped).
> 2026-12-27 torch MPI distributed contract closure
> (`logs/v20261227183200.txt`): `torch_backend` reuses the shared `_mpi_roll`
> context and auto-activates the halo context for multi-rank MPI runs, wrapping
> Hopping/Operator constructors and matvec; LegacyMultigrid uses MPI
> COMM_WORLD/give_grid_size; reductions fall back to MPI COMM_WORLD; the
> BiCGStab/CG drivers use shared `norm_many`/`vdot`/`vdot_many`/`norm` (batched
> 6 vs scalar 10 collectives regression). Upstream torch MPI tests pass 6
> non-strict cases on local 1/2/4 ranks; local 103 tests OK (1 skipped); SW
> Job12061329 selftest PASS (overall PASS/EXIT_CODE=0).
> 2026-12-27 L32 laplace/MG v8 full 12-source production re-validation
> (`logs/v20261227185000.txt`): regenerated eigen assets (Job12061561
> 48-rank Stout boxes load8.274+stout10.459s, boxes16/unitarity2.890e-10;
> Job12061617 Lanczos 400 it lambda=7.155126440142e-2, res8.950e-6,
> 56.296s); Job12061681 48 core groups v8 MG_TOL=5e-9 fresh cache: 12
> sources its=[80x8,66x4], conv all 1, true_rel max5.289e-9 identical to
> baseline, 48/48 st=0 finite, solve148.932s/prod179.981s (baseline
> 249.853/281.746s, -40.4%/-36.1%, 1.677x/1.565x; vs mixed laplace
> 1.661x/1.512x); L32 48-core point/wall/laplace matrix and v8
> re-validation closed.
> 2026-12-27 negative result (`logs/v20261227191500.txt`): lifting the
> `null_schur_solve_round_v8_c64` Gy=Gz=1 guard gave no L32 E4 gain (null
> 15.064s vs baseline14.852s; prod181.671s vs179.981s +0.94%; half of the 8
> lanes idle and doubled vector bandwidth); restored production library sha
> `a5a3c1a8...` and original guard, not adopted.
> 2026-12-28 new taskbook: active taskbook moved to `logs/v20261228.txt`
> (`logs/v20261227.txt` archived); every open gap in section 4 is marked
> [must complete] (local reference workflow, native Legacy-MG levels>2/CA-GCR/
> Chebyshev/coarse_assets, nonuniform fused coarse/mixed performance/L32 null,
> full L48 matrix, real SWPyTorch L16 B1/B3/B5, einsum C performance boundary,
> private module/test-harness closure, LDM KPI audit); section 5 retains only
> explicitly N/A/deprecated items (strict-MG, CUDA/KUPL, etc.). Monitoring was
> re-dispatched for the new taskbook (100s session monitor + independent daemon
> PID 43006).

> 2026-12-27 G7 private-module/CLI/test-harness closure
> (`logs/v20261227233500.txt`): all upstream non-strict private solver/dslash
> module paths are importable and delegating (identity-preserving public
> re-exports; `_laplacian_eigen_mpi` real domain-decomposed Lanczos passing
> single/2-rank 4^3 checks); strict `_multigrid_core`/`_strict_galerkin`
> importable but fail-closed NotImplementedError (N/A); LegacyMultigrid hook
> monkeypatch contract verified; CLI `--version` unified to `pyqsw <version>`
> with explicit N/A kupl/cuda collect fields; minimal `pyqsw/testing/simple`
> fixtures and worker publish/collective-failure helpers added. Adapted
> upstream tests: multigrid_api 4P/4S, cli_selftest 25P/2S, api_contract
> 6P/1S, lime_slab 3P, mpia_worker 3P, mpi_failure 3P x 2 ranks, tilelang 6P,
> mg_cache_reuse2 11P/5S. Local suite 107 tests OK (1 skipped).

> **2026-12-28 G2 native Legacy-MG extension closure** (`logs/v20261228022300.txt`):
> native `cpp/qsw` now implements levels 2..5 recursive multi-level transfer/V-cycle
> (dynamic `e`), generic coarse apply/BiCGStab, FGMRES and CA-GCR outers, MR and
> Chebyshev smoothers, outer mode bit encoding plus the new transition-null ABI
> `applyMultigridBuildTransitionNullVectorsQsw`; invalid combinations and mixed
> precision at levels>2 fail closed, multi-rank levels>2 in-run setup requires
> cached transitions.  `mrhs`/`_legacy_mg_cache` consume global HDF5, ranked-slab
> HDF5 and mapping cached assets with per-transition shape/identity validation
> (`legacy_mg_cache_shapes(..., transition=k)`; transition-0 hash compatibility).
> SW evidence: L8 Job12079537 native L3 FGMRES/CA-GCR/Chebyshev/cache (diff0)
> and Torch cached L3 vs native diff9.130e-13 relnorm1.743e-15; L16 Job12079909
> native L3 FGMRES/CA-GCR diff7.731e-10/Chebyshev diff2.669e-8/cache diff0,
> local Torch uncached vs native maxdiff8.803e-9 relnorm4.217e-12, Torch CA-GCR
> vs native maxdiff8.191e-9 relnorm3.923e-12, Torch cached parity with native
> assets vs native maxdiff1.472e-14 relnorm7.052e-18, L8 Torch cached vs uncached diff
> 7.510e-9 relnorm1.434e-11.  SWPyTorch large complex128 `torch.sum` >32k bug
> (49152 -> ~1e40/NaN, vector_norm 0) and no-LAPACK inverse are fixed by chunked
> reductions (`cann.sum_chunked`, `_safe_sum_flat`) and chunked-64 Faddeev
> inverse with finite validation.  Local suite 111 tests OK (1 skipped); remote
> production library sha `8ab0377d...`.

> **2026-12-28 G3.1 nonuniform full-RHS fused allgatherv closure (negative)**:
> opt-in `MPI_Allgatherv` variable-size full-RHS path implemented in
> `applyMultigridACoarseSolveBatchQsw`, A/B on L16 6-rank Job12081114, L24 6-rank
> Job12081538, L32 12-rank/2-node Job12081610.  hostallgatherv == hostfused diff0;
> vs native maxdiff 3.769e-13/1.099e-12/5.452e-13; its=[2x8]/conv all1/finite
> consistent.  Timing native 1.936/11.547/14.448s vs hostfused 2.215/23.071/36.851s
> vs allgatherv 2.221/23.101/36.888s (+14.7%/2.00x/2.55x slower than native), so
> default stays per-RHS native and patch reverted; restored production library
> 1,614,911 B sha `8ab0377d...`; see `logs/v20261228024200.txt`.

> **2026-12-28 G6 pyqsw.einsum A/B closure**: Job12082004 single-rank SW
> 13-case representative A/B (fixed seed/dtypes/dp/interleaved medians) all
> correct (diff<=2.05e-12) and faster than opt_einsum: target GEMM/chain/batch/
> outer/elementwise/reduction 2.30x-178.25x; small trace/diagonal/transpose
> 512^2 cases 1.15x-1.27x (<1ms Python/planning boundary recorded); historical
> production GEMM 45x-1141x preserved; C4 parity 278/278 PASS; no C changes;
> production library sha `8ab0377d...`; see `logs/v20261228030200.txt`.

> **2026-12-28 G8 LDM/resource KPI audit closure**: remote ldmreport verifies
> qsw_ldm_pool 225024 B / private 225088 B <= 256 KiB (swld static 251656 B);
> audited all active LDM kernels (tiled/mr/halo/batch dslash, Clover
> make/apply, Stout, Gauss, MG transfer/ortho/coarse/coarse-wide/tagged/v8/SoA)
> for pool usage, dynamic tile/chunk sizing, fallbacks and geometry limits.
> Recorded existing KPIs (DMA 28.54/43.61/23.89 GB/s, 116.85 GFLOPS, L24
> Job11896528 spawns974/p1-p2/MPI, L24/L32 production).  No C changes;
> production library sha `8ab0377d...`; see `logs/v20261228030800.txt`.

> **2026-12-28 G1 local reference workflow closure**: local-only confidential
> adapter (ignored, never uploaded) loads config defaults, dry-run planning,
> CPU smoke workflow and cross-checks Gram/contraction/roundtrip with
> `pyqsw.einsum`; public tree adds optional de-sensitized test
> `test_local_reference_workflow_optional_contract` (env
> `PYQSW_LOCAL_WORKFLOW_PLUGIN`, fail-closed skip when absent); no confidential
> content in public files; local suite 112 tests OK (2 skipped); production
> library unchanged sha `8ab0377d...`; see `logs/v20261228031100.txt`.

> **2026-12-28 G3 closure (G3.2 positive, G3.3 negative/reverted)**: G3.2
> default tiling in `applyCloverWideMgFgmresBatchQsw` (n_rhs<=8 direct;
> 9..16 tile=8; >16 tile=4; env override) gives L16 6-rank 4.019->3.162 s
> (Job12090394/12090627, final Job12093850 3.293 s, 1.271x), L24 6-rank
> 26.484->19.315 s (Job12092238/12092045, 1.371x; compare Job12092359
> maxdiff 5.466942e-12 rel 4.210767e-14), L32 48-rank grid(4,2,2,3)
> 9.940->6.734 s (Job12093200/12093291, 1.476x; compare Job12093400
> maxdiff 2.469821e-11 rel 3.691782e-14), with its/conv/true_rel/finite preserved.
> G3.3 batch-c64 null solver was bit-identical but real-LIME L32 null
> 14.9144-14.9146->14.9023-14.9030 s (-0.08%), E=8 slower (13.93-14.08 s base /
> 16.25-16.40 s batch vs E4 9.2 s), and nv_iters=0 Job12091682 0.273 s showed
> inner S matvec dominance; G3.3/debug reverted.  Final source sha `9a6dd30c...`,
> remote library 1,614,911 B sha `3eca94ab...`; local suite 112 tests OK
> (2 skipped); see `logs/v20261228100600.txt`.

> **2026-12-28 G5 real SWPyTorch L16 2-MPE closure**: Torch `inverse()` fast path
> (full-batch linalg.inv / full-batch Faddeev if finite, chunk64 only on
> non-finite) restores B5/B1 build within quota.  B5 Job12095591 x/t-split
> 8/8 methods maxdiff0/rel0/finite (x total236.2s, t total233.7s); B1 Job12099065
> with G2 L16 parity assets sliced x-split (CONSTRUCT59.1s/INIT0.04-0.23s/
> SOLVE371.64s, it2, rel3.818823e-5 both ranks, finite/PASS); B3 Job12099543
> L16 coarse8^4 256-probe subset MT_FAST27.56-27.70/MT_SLOW46.27-46.42/
> MT_BATCH20.03-20.14s, maxdiff0/Galerkin0/SHA751a9192.../both ranks PASS.
> No C changes; local suite 112 tests OK (2 skipped); production qsw library
> sha `3eca94ab...`; see `logs/v20261228115500.txt`.
