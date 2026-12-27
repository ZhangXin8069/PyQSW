#ifndef PYQSW_QSW_ABI_H
#define PYQSW_QSW_ABI_H

#include <stdint.h>

#if defined(_WIN32)
#define QSW_API __declspec(dllexport)
#else
#define QSW_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QSW_STATUS_OK = 0,
    QSW_STATUS_INVALID = 1,
    QSW_STATUS_MEMORY = 2,
    QSW_STATUS_INTERNAL = 3,
    QSW_STATUS_UNSUPPORTED = 4
};

/* Flat ABI mirrored from PyQCU/cuda-qcu:
 *   params   int32[58]
 *   argv     real[8] (float for c64 data type, double for c128)
 *   set_ptrs int64[101] (slot 100 = four-direction boundary phase mask)
 *
 * The first milestone implements stateless single-rank operations on the SW
 * slave array: applyInitQsw/applyEndQsw are lightweight validation hooks and
 * the compact-parity Wilson hopping kernel runs on 64 slave cores. */
QSW_API int applyInitQsw(long long set_ptrs, long long params, long long argv);
QSW_API int applyEndQsw(long long set_ptrs, long long params);

QSW_API int applyWilsonDslashQsw(long long fermion_out, long long fermion_in,
                                 long long gauge, long long set_ptrs,
                                 long long params);
QSW_API int testWilsonDslashQsw(long long fermion_out, long long fermion_in,
                                long long gauge, long long set_ptrs,
                                long long params);

/* Solver entries reserved for the next milestone (fail closed now). */
QSW_API int applyWilsonBistabCgQsw(long long fermion_out, long long fermion_in,
                                   long long gauge, long long set_ptrs,
                                   long long params);
QSW_API int applyWilsonBistabCgDslashQsw(long long fermion_out,
                                         long long fermion_in, long long gauge,
                                         long long set_ptrs, long long params);
QSW_API int applyWilsonCgQsw(long long fermion_out, long long fermion_in,
                             long long gauge, long long set_ptrs,
                             long long params);
QSW_API int applyWilsonCgDslashQsw(long long fermion_out, long long fermion_in,
                                   long long gauge, long long set_ptrs,
                                   long long params);
QSW_API int getCloverBistabCgIterationsQsw(long long set_ptrs, long long params);


/* Clover onsite block and Clover-Wilson operations (single-rank implemented;
 * multi-rank fails closed).  Clover field layout: one parity selected by
 * params[_PARITY_], [4,3,4,3,X,Y,Z,T/2], storing A = I + T with
 * T = -(kappa*csw/8) sum_{mu<nu} sigma_{mu,nu} F_{mu,nu}. */
QSW_API int applyCloverQsw(long long clover, long long gauge,
                           long long set_ptrs, long long params);
QSW_API int applyCloversQsw(long long clover, long long clover_inv,
                            long long gauge, long long set_ptrs,
                            long long params);
QSW_API int applyCloverDslashQsw(long long fermion_out, long long fermion_in,
                                 long long gauge, long long set_ptrs,
                                 long long params);
QSW_API int testCloverDslashQsw(long long fermion_out, long long fermion_in,
                                long long gauge, long long set_ptrs,
                                long long params);
QSW_API int applyDslashQsw(long long fermion_out, long long fermion_in,
                           long long gauge, long long clover,
                           long long set_ptrs, long long params);
QSW_API int applyCloverDiracQsw(long long fermion_out, long long fermion_in,
                                long long gauge, long long clover_ee,
                                long long clover_oo, long long clover_ee_inv,
                                long long clover_oo_inv, long long set_ptrs,
                                long long params);
QSW_API int applyCloverBistabCgQsw(long long fermion_out,
                                   long long fermion_in, long long gauge,
                                   long long clover_ee, long long clover_oo,
                                   long long clover_ee_inv,
                                   long long clover_oo_inv, long long set_ptrs,
                                   long long params);
QSW_API int applyCloverBistabCgDslashQsw(long long fermion_out,
                                         long long fermion_in, long long gauge,
                                         long long clover_ee,
                                         long long clover_oo,
                                         long long clover_ee_inv,
                                         long long clover_oo_inv,
                                         long long set_ptrs, long long params);
QSW_API int applyCloverBistabCgMultiRhsQsw(long long fermion_out_batch,
                                           long long fermion_in_batch,
                                           long long iterations_out,
                                           long long relative_out,
                                           long long gauge, long long clover_ee,
                                           long long clover_oo,
                                           long long clover_ee_inv,
                                           long long clover_oo_inv,
                                           long long set_ptrs, long long params,
                                           int n_rhs, int rhs_tile);
QSW_API int applyCloverBistabCgPrepareQsw(long long compact_rhs,
                                          long long full_rhs, long long gauge,
                                          long long clover_ee,
                                          long long clover_oo,
                                          long long clover_ee_inv,
                                          long long clover_oo_inv,
                                          long long set_ptrs, long long params);
QSW_API int applyCloverBistabCgReconstructQsw(long long full_out,
                                              long long full_rhs,
                                              long long target_odd,
                                              long long gauge,
                                              long long clover_ee,
                                              long long clover_oo,
                                              long long clover_ee_inv,
                                              long long clover_oo_inv,
                                              long long set_ptrs,
                                              long long params);

/* Basic multigrid transfers and coarse-grid operator (single-rank). */
QSW_API int applyMultigridRestrictQsw(long long coarse_out, long long fine_in,
                                      long long null_vecs, long long set_ptrs,
                                      long long params);
QSW_API int applyMultigridProLongQsw(long long fine_out, long long coarse_in,
                                     long long null_vecs, long long set_ptrs,
                                     long long params);
QSW_API int applyMultigridCoarseDslashQsw(long long fermion_out,
                                          long long fermion_in,
                                          long long hopping, long long sitting,
                                          long long set_ptrs, long long params);
QSW_API int applyMultigridCoarseDslashWideQsw(
    long long fermion_out, long long fermion_in, long long sitting,
    long long hop_nn, long long hop_diag, long long set_ptrs, long long params);
QSW_API int applyMultigridBuildNullVectorsQsw(
    long long blocked_out, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv, long long clover_odd_inv,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int nv_iters, unsigned long long seed, double nv_tol);
QSW_API int applyMultigridPhysicalProlongQsw(
    long long fine_out, long long coarse_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
QSW_API int applyMultigridPhysicalRestrictQsw(
    long long coarse_out, long long fine_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
QSW_API int applyMultigridACoarseSolveQsw(
    long long x_out, long long b_in, long long sitting, long long hop_nn,
    long long hop_diag, long long set_ptrs, long long params,
    int max_iter, double tol);
QSW_API int applyMultigridLocalOrthogonalizeQsw(
    long long flat_in, long long blocked_out, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int data_type);
QSW_API int applyMultigridStrictRestrictQsw(
    long long coarse_out, long long fine_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity);
QSW_API int applyMultigridStrictProLongQsw(
    long long fine_out, long long coarse_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity);
QSW_API int applyMultigridStrictCoarseQsw(
    long long fermion_out, long long fermion_in, long long links,
    long long onsite_pair, long long set_ptrs, long long params,
    int E, int X, int Y, int Z, int T, int onsite_index);
QSW_API int applyMultigridStrictFineMatPCQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int parity);
QSW_API int applyCloverMultigridQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo, long long clover_ee_inv,
    long long clover_oo_inv, long long set_ptrs, long long params);
QSW_API int verifyCloverMultigridQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo, long long clover_ee_inv,
    long long clover_oo_inv, long long set_ptrs, long long params);
QSW_API int applyCloverMultigridPreconditionerInitQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo, long long clover_ee_inv,
    long long clover_oo_inv, long long set_ptrs, long long params);
QSW_API int applyCloverMultigridPreconditionerQsw(
    long long fermion_out, long long fermion_in, long long set_ptrs,
    long long params);
QSW_API int applyCloverMultigridGroupSolveQsw(
    long long fermion_out, long long fermion_in, long long set_ptrs,
    long long params);
QSW_API int applyCloverMultigridMultiRhsQsw(
    long long fermion_out_batch, long long fermion_in_batch,
    long long iterations_out, long long relative_out,
    long long set_ptrs, long long params, int n_rhs, int rhs_tile);
QSW_API int applyCloverMultigridPreconditionerEndQsw(
    long long set_ptrs, long long params);

/* Remaining upstream ABI surface: fail-closed unsupported stubs. */
QSW_API int applyMultigridBuildTransitionStencilQsw(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long parent_sitting,
    long long parent_hop_nn, long long parent_hop_diag,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int batch_size);
QSW_API int applyMultigridBuildStencilLocalQsw(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv,
    long long clover_odd_inv, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int window, int batch_size);
/* Optional CUDA-ABI extension with trailing left null-vector pointer. */
QSW_API int qswBuildStencilLocalWithLeft(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv,
    long long clover_odd_inv, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int window, int batch_size,
    long long null_vectors_left);
QSW_API int applyMultigridStrictInitQsw(
    long long set_ptrs, long long params, int start_level,
    unsigned long long *allocated_bytes);
QSW_API int applyMultigridStrictEndQsw(long long set_ptrs, long long params);
QSW_API int applyMultigridStrictVCycleQsw(
    long long full_out, long long full_rhs, long long set_ptrs,
    long long params, int start_level,
    unsigned long long *allocated_bytes);
QSW_API int applyMultigridStrictFgmresQsw(
    long long full_out, long long full_rhs, long long gauge,
    long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long fine_null_vectors, long long set_ptrs, long long params,
    int fine_E, int fine_X, int fine_Y, int fine_Z, int fine_T,
    int coarse_E, int coarse_X, int coarse_Y, int coarse_Z, int coarse_T,
    int element_bytes, int restart, int max_iter, double tolerance,
    int nu_pre, int nu_post, unsigned long long max_workspace_bytes,
    int *iterations, int *converged, double *final_true_residual,
    unsigned long long *allocated_bytes);
QSW_API int applyMultigridStrictMatPCQsw(
    long long fermion_out, long long fermion_in, long long links,
    long long scratch, long long set_ptrs, long long params,
    int E, int X, int Y, int Z, int T, int parity);
QSW_API int applyMultigridStrictPrepareQsw(
    long long fermion_out, long long full_rhs, long long links,
    long long onsite_pair, long long scratch, long long set_ptrs,
    long long params, int E, int X, int Y, int Z, int T, int parity);
QSW_API int applyMultigridStrictReconstructQsw(
    long long full_out, long long full_rhs, long long target_solution,
    long long links, long long onsite_pair, long long scratch,
    long long set_ptrs, long long params,
    int E, int X, int Y, int Z, int T, int parity);

/* Deterministic Gaussian SU(3) gauge generation into compact gauge
 * [2,3,3,4,X,Y,Z,T/2] (plan -1).  Single-rank and multi-rank coordinates
 * are supported; sigma comes from argv[2] and seed from params[52]. */
QSW_API int applyGaussGaugeQsw(long long gauge, long long set_ptrs,
                               long long params);

/* Stout gauge smearing on compact gauge [2,3,3,4,X,Y,Z,T/2].
 * dir_ignore 0..3 excludes that direction (anything else = 4D);
 * staple_convention 0 = QUDA adjoint (covariant), 1 = legacy conj
 * (not covariant).  Single-rank implemented; multi-rank fails closed. */
QSW_API int applyStoutSmearQsw(long long gauge_out, long long gauge_in,
                               long long set_ptrs, long long params,
                               int nstep, double rho, int dir_ignore,
                               int staple_convention);

/* 3D colour Laplacian (plan -2, T=1), field [3,X,Y,Z] */
QSW_API int applyLaplacianQsw(long long laplacian_out, long long laplacian_in,
                              long long gauge, long long set_ptrs,
                              long long params);

/* SW MPI helpers (needed because mpi4py is not reliable in the SWPyTorch
 * runtime; the Python process must be launched directly as the bsub task). */
QSW_API int getMpiRankQsw(void);        /* global MPI_COMM_WORLD rank */
QSW_API int getMpiSizeQsw(void);        /* global MPI_COMM_WORLD size */
QSW_API int getMpiGlobalRankQsw(void);  /* alias of global rank */
QSW_API int getMpiGlobalSizeQsw(void);  /* alias of global size */
QSW_API int getMpiLocalRankQsw(void);   /* node-local SW-MPI rank */
QSW_API int getMpiLocalSizeQsw(void);   /* node-local SW-MPI size */
QSW_API int barrierMpiQsw(void);
QSW_API int finalizeMpiQsw(void);


/* PyQSW production/batch extensions (cuda-qcu-compatible fused paths and
 * distributed tagged stencil builder). */
QSW_API int applyCloverWideMgFgmresQsw(
    long long full_out, long long full_rhs, long long gauge,
    long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long fine_null_vectors, long long sitting, long long hop_nn,
    long long hop_diag, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc,
    int restart, int max_iter, double tolerance,
    int nu_pre, int nu_post, int coarse_max_iter, double coarse_tol,
    int *iterations, int *converged, double *final_true_residual,
    unsigned long long *allocated_bytes);
QSW_API int applyCloverWideMgFgmresBatchQsw(
    long long full_out_batch, long long full_rhs_batch, long long gauge,
    long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long fine_null_vectors, long long sitting, long long hop_nn,
    long long hop_diag, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc,
    int restart, int max_iter, double tolerance,
    int nu_pre, int nu_post, int coarse_max_iter, double coarse_tol,
    int n_rhs,
    int *iterations, int *converged, double *final_true_residual,
    unsigned long long *allocated_bytes);
QSW_API int applyMultigridBuildStencilTaggedQsw(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv,
    long long clover_odd_inv, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc);
/* Build child-level null vectors for Legacy-MG levels>=3 using the parent
 * 33-point coarse operator and block-local CGS2.  Output flat layout
 * [E][e][Xf][Yf][Zf][Tf]. */
QSW_API int applyMultigridBuildTransitionNullVectorsQsw(
    long long blocked_out, long long sitting, long long hop_nn,
    long long hop_diag, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc,
    int nv_iters, unsigned long long seed, double nv_tol);

#ifdef __cplusplus
}
#endif

#endif
