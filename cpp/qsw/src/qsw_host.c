/*
 * qsw_host.c — host-side ABI bridge for the Sunway SW qsw backend.
 *
 * Validates the PyQCU/cuda-qcu flat parameter protocol (params int32[58],
 * argv real[8], set_ptrs int64[101], boundary phase in slot 100), builds the
 * slave argument block, and spawns the 64-core slave kernels.
 *
 * Implemented single-rank operations:
 *   - bare Wilson hopping / dslash (c64/c128, parity-compressed)
 *   - parity-Schur Wilson BiCGStab solver (odd-sector Schur complement)
 *   - parity-Schur Wilson CG solver on normal equations (S^dagger S)
 *   - companion Schur dslash entries for both solvers
 *   - solver iteration getter
 *
 * Performance roadmap (2026-12-25, see logs/v20261225.txt): current production
 * kernels are near the SW strided-DMA roofline (~24 GB/s per core group), so
 * closing the cuda-qcu gap requires real Clover multigrid, mixed-precision
 * c64 Krylov/c128 residual refinement, multi-RHS batched matvec sharing,
 * upstream-sync matrix closure, SW utilization KPI tracking, and SW-specific
 * layout/SIMD/DMA-overlap work rather than single-RHS instruction tuning.
 * Hard delivery gate (2026-12-25): iterate rapidly on L24 only until L24
 * reaches cuda-qcu performance; L32/L48 production jobs are frozen until then.
 * LDM hard requirement (2026-12-25): SW slave-core hardware LDM is 256 KiB
 * (default -cache_size 0); the shared pool must default to the maximum usable
 * hardware capacity (see QSW_LDM_POOL_BYTES in qsw_internal.h), not the legacy
 * 96 KiB subset.  Verify every LDM sizing change with ldmreport (<=256 KiB).
 *
 * The solver recurrence matches cuda-qcu's LatticeWilsonBistabCg /
 * LatticeWilsonCg:
 *   S = I - kappa^2 H_oe H_eo (odd Schur operator)
 *   b__o = b_o + kappa H_oe b_e
 *   S x_o = b__o, x_e = b_e + kappa H_eo x_o
 * All dslash and vector updates run on the 64 slave cores; the host core only
 * orchestrates Krylov scalar updates and spawn/join.
 */
#include <crts.h>

#include <float.h>
#include <stdio.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#ifdef QSW_WITH_MPI
#include <mpi.h>
#include <dlfcn.h>
#endif

#include "qsw_abi.h"
#include "qsw_internal.h"
typedef struct { float re[8]; float im[8]; } QswHostV8;

#define QSW_LAT_X 0
#define QSW_LAT_Y 1
#define QSW_LAT_Z 2
#define QSW_LAT_T 3
#define QSW_GRID_X 5
#define QSW_GRID_Y 6
#define QSW_GRID_Z 7
#define QSW_GRID_T 8
#define QSW_PARITY 9
#define QSW_NODE_RANK 10
#define QSW_NODE_SIZE 11
#define QSW_DAGGER 12
#define QSW_MAX_ITER 13
#define QSW_DATA_TYPE 14
#define QSW_SET_INDEX 15
#define QSW_SET_PLAN 16
#define QSW_SEED 52
#define QSW_MG_NUM_LEVEL 17
#define QSW_MG_MU_PRE 56
#define QSW_MG_USE_OUTER_MODE 54
#define QSW_USE_INITIAL_GUESS 57
#define QSW_MG_LEVEL1_E 19
#define QSW_MG_LEVEL1_X 20
#define QSW_MG_LEVEL1_Y 21
#define QSW_MG_LEVEL1_Z 22
#define QSW_MG_LEVEL1_T 23
#define QSW_LAT_C64 2
#define QSW_LAT_C128 3
#define QSW_SET_PTRS_BOUNDARY_PHASE 100
#define QSW_PARAMS_SIZE 58
#define QSW_SET_PTRS_SIZE 101
#define QSW_MAX_SET_SLOTS 128
#define QSW_SET_PTRS_COARSE_BASE 30
#define QSW_SLAVE_COUNT 64

extern SLAVE_FUN(qsw_dslash_slave)(void *);
extern SLAVE_FUN(qsw_vec_slave)(void *);
extern SLAVE_FUN(qsw_dot_slave)(void *);
extern SLAVE_FUN(qsw_vec2_dot_slave)(void *);
extern SLAVE_FUN(qsw_dot2_slave)(void *);
extern SLAVE_FUN(qsw_mr_update_slave)(void *);
extern SLAVE_FUN(qsw_vec_batch_slave)(void *);
extern SLAVE_FUN(qsw_dot_batch_slave)(void *);
extern SLAVE_FUN(qsw_vec2_dot_batch_slave)(void *);
extern SLAVE_FUN(qsw_dot2_batch_slave)(void *);
extern SLAVE_FUN(qsw_soa_vec_slave)(void *);
extern SLAVE_FUN(qsw_soa_dot_slave)(void *);
extern SLAVE_FUN(qsw_soa_vec2_dot_slave)(void *);
extern SLAVE_FUN(qsw_soa_dot2_slave)(void *);
extern SLAVE_FUN(qsw_v8_vec_slave)(void *);
extern SLAVE_FUN(qsw_v8_dot_slave)(void *);
extern SLAVE_FUN(qsw_v8_vec2_dot_slave)(void *);
extern SLAVE_FUN(qsw_v8_dot2_slave)(void *);
extern SLAVE_FUN(qsw_v8_mr_update_slave)(void *);
extern SLAVE_FUN(qsw_mg_transfer_v8_slave)(void *);
extern SLAVE_FUN(qsw_v8_conv_slave)(void *);
extern SLAVE_FUN(qsw_laplacian_slave)(void *);
extern SLAVE_FUN(qsw_stout_slave)(void *);
extern SLAVE_FUN(qsw_clover_make_slave)(void *);
extern SLAVE_FUN(qsw_clover_inverse_slave)(void *);
extern SLAVE_FUN(qsw_clover_apply_slave)(void *);
extern SLAVE_FUN(qsw_gauss_slave)(void *);
extern SLAVE_FUN(qsw_mg_transfer_slave)(void *);
extern SLAVE_FUN(qsw_mg_coarse_dslash_slave)(void *);
extern SLAVE_FUN(qsw_mg_ortho_slave)(void *);
extern SLAVE_FUN(qsw_mg_coarse_wide_slave)(void *);
extern SLAVE_FUN(qsw_mg_strict_transfer_slave)(void *);
extern SLAVE_FUN(qsw_mg_strict_coarse_slave)(void *);
extern SLAVE_FUN(qsw_mg_strict_onsite_slave)(void *);
extern SLAVE_FUN(qsw_mg_strict_join_slave)(void *);
extern SLAVE_FUN(qsw_mg_strict_hop_slave)(void *);
extern SLAVE_FUN(qsw_mg_tagged_fill_slave)(void *);
extern SLAVE_FUN(qsw_mg_tagged_contract_slave)(void *);
extern SLAVE_FUN(qsw_mg_tagged_demux_slave)(void *);
extern SLAVE_FUN(qsw_mg_wide_fix_slave)(void *);
static int mixed_env_on(void);
static int clover_mrhs_mixed_impl(
    long long fermion_out_batch, long long fermion_in_batch,
    long long iterations_out, long long relative_out,
    long long gauge, long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int max_iter, double atol,
    int slot, int n_rhs, int rhs_tile);


typedef struct {
    int32_t dtype;
    int32_t dims[4];
    int32_t phase[4];
    int64_t half_sites;
    const void *gauge;
    double kappa;
    double csw;
    int32_t grid[4];
    int32_t coord[4];
    int mpi_mode;
} QswBase;

typedef struct {
    int valid;
    int32_t dtype;
    int32_t parity;
    int32_t plan;
    int32_t max_iter;
    int32_t dims[4];
    int64_t half_sites;
    double mass;
    double atol;
    double csw;
    double sigma;
    double level_atol[4];
    int phase[4];
} QswSetState;

static QswSetState g_sets[QSW_MAX_SET_SLOTS];
static int g_iterations[QSW_MAX_SET_SLOTS];
/* Last single-RHS Clover BiCGStab relative true residual ||M x-b||/||b||
 * already computed by the solver's fail-closed check; reused by the planar
 * multi-RHS driver to avoid a duplicate full Dirac matvec per RHS. */
static double g_true_rel[QSW_MAX_SET_SLOTS];
/* CUDA null-vector builder ignores inner solver residual misses and uses the
 * iterate after max_iter; relax the standalone solver fail-closed residual gate
 * only inside applyMultigridBuildNullVectorsQsw. */
static int g_mg_null_relax = 0;

#ifdef QSW_WITH_MPI
static int g_mpi_ready = 0;
static int g_mpi_rank = 0;
static int g_mpi_size = 1;
static void *g_mpi_handle = 0;
static int (*q_mpi_init)(int *, char ***) = 0;
static int (*q_mpi_initialized)(int *) = 0;
static int (*q_mpi_finalized)(int *) = 0;
static int (*q_mpi_finalize)(void) = 0;
static int (*q_mpi_comm_rank)(MPI_Comm, int *) = 0;
static int (*q_mpi_comm_size)(MPI_Comm, int *) = 0;
static int (*q_mpi_allreduce)(const void *, void *, int, MPI_Datatype,
                              MPI_Op, MPI_Comm) = 0;
static int (*q_mpi_irecv)(void *, int, MPI_Datatype, int, int, MPI_Comm,
                          MPI_Request *) = 0;
static int (*q_mpi_isend)(const void *, int, MPI_Datatype, int, int, MPI_Comm,
                          MPI_Request *) = 0;
static int (*q_mpi_waitall)(int, MPI_Request *, MPI_Status *) = 0;
static int (*q_mpi_barrier)(MPI_Comm) = 0;
static int (*q_mpi_comm_split)(MPI_Comm, int, int, MPI_Comm *) = 0;
static int (*q_mpi_comm_split_type)(MPI_Comm, int, int, MPI_Info,
                                    MPI_Comm *) = 0;
static int (*q_mpi_comm_free)(MPI_Comm *) = 0;
static int (*q_mpi_get_processor_name)(char *, int *) = 0;
static int (*q_mpi_allgather)(const void *, int, MPI_Datatype, void *, int,
                              MPI_Datatype, MPI_Comm) = 0;
static MPI_Comm g_mpi_local_comm = MPI_COMM_NULL;
static int g_mpi_local_rank = 0;
static int g_mpi_local_size = 1;
static int g_local_comm_ready = 0;
static int *g_rank_local_map = 0;

/* Dynamically bind libmpi.so.0 instead of linking the qsw library against
 * libmpi.  Linking the SW hybrid shared library against libmpi changes the
 * slave-section layout on this toolchain and crashes slave entry; dlopen keeps
 * the native slave image identical to the proven single-rank build. */
static int load_mpi_symbols(void)
{
    if (g_mpi_handle != 0) return QSW_STATUS_OK;
    g_mpi_handle = dlopen("libmpi.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (g_mpi_handle == 0) return QSW_STATUS_INTERNAL;
#define QSW_MPI_SYM(field, name)                                               \
    do {                                                                       \
        *(void **)(&field) = dlsym(g_mpi_handle, name);                        \
        if ((void *)field == 0) return QSW_STATUS_INTERNAL;                    \
    } while (0)
    QSW_MPI_SYM(q_mpi_init, "MPI_Init");
    QSW_MPI_SYM(q_mpi_initialized, "MPI_Initialized");
    QSW_MPI_SYM(q_mpi_finalized, "MPI_Finalized");
    QSW_MPI_SYM(q_mpi_finalize, "MPI_Finalize");
    QSW_MPI_SYM(q_mpi_comm_rank, "MPI_Comm_rank");
    QSW_MPI_SYM(q_mpi_comm_size, "MPI_Comm_size");
    QSW_MPI_SYM(q_mpi_allreduce, "MPI_Allreduce");
    QSW_MPI_SYM(q_mpi_irecv, "MPI_Irecv");
    QSW_MPI_SYM(q_mpi_isend, "MPI_Isend");
    QSW_MPI_SYM(q_mpi_waitall, "MPI_Waitall");
    QSW_MPI_SYM(q_mpi_barrier, "MPI_Barrier");
#undef QSW_MPI_SYM
#define QSW_MPI_OPT(field, name)                                                \
    do {                                                                        \
        *(void **)(&field) = dlsym(g_mpi_handle, name);                         \
    } while (0)
    QSW_MPI_OPT(q_mpi_comm_split, "MPI_Comm_split");
    QSW_MPI_OPT(q_mpi_comm_split_type, "MPI_Comm_split_type");
    QSW_MPI_OPT(q_mpi_comm_free, "MPI_Comm_free");
    QSW_MPI_OPT(q_mpi_get_processor_name, "MPI_Get_processor_name");
    QSW_MPI_OPT(q_mpi_allgather, "MPI_Allgather");
#undef QSW_MPI_OPT
    return QSW_STATUS_OK;
}

/* Build a node-local SW-MPI communicator for intra-node/core-group halo
 * exchanges.  Local rank/size describe ranks sharing a node; global
 * rank/size always refer to MPI_COMM_WORLD.  Cross-node messages continue to
 * use MPI_COMM_WORLD with global ranks. */
static int init_local_comm(void)
{
    int i;
    MPI_Comm lc = MPI_COMM_NULL;
    int ok = 0;
    if (g_local_comm_ready) return QSW_STATUS_OK;
    if (g_mpi_size > 0) {
        g_rank_local_map = (int *)malloc((size_t)g_mpi_size * sizeof(int));
        if (g_rank_local_map == 0) return QSW_STATUS_MEMORY;
        for (i = 0; i < g_mpi_size; ++i) g_rank_local_map[i] = -1;
    }
    if (q_mpi_get_processor_name != 0 && q_mpi_comm_split != 0) {
        char name[256];
        int len = 0;
        unsigned long hash = 1469598103934665603UL;
        if (q_mpi_get_processor_name(name, &len) == MPI_SUCCESS && len > 0) {
            int j;
            if (len > 255) len = 255;
            name[len] = '\0';
            for (j = 0; j < len; ++j) {
                hash ^= (unsigned char)name[j];
                hash *= 1099511628211UL;
            }
            if (q_mpi_comm_split(MPI_COMM_WORLD, (int)(hash & 0x7fffffff),
                                 g_mpi_rank, &lc) == MPI_SUCCESS) {
                ok = 1;
            }
        }
    }
    if (!ok && q_mpi_comm_split_type != 0) {
        if (q_mpi_comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
                                  g_mpi_rank, MPI_INFO_NULL,
                                  &lc) == MPI_SUCCESS) {
            ok = 1;
        }
    }
    if (ok && lc != MPI_COMM_NULL) {
        int *ranks;
        if (q_mpi_comm_rank(lc, &g_mpi_local_rank) == MPI_SUCCESS &&
            q_mpi_comm_size(lc, &g_mpi_local_size) == MPI_SUCCESS &&
            q_mpi_allgather != 0) {
            ranks = (int *)malloc((size_t)g_mpi_local_size * sizeof(int));
            if (ranks != 0) {
                if (q_mpi_allgather(&g_mpi_rank, 1, MPI_INT, ranks, 1, MPI_INT,
                                    lc) == MPI_SUCCESS) {
                    for (i = 0; i < g_mpi_local_size; ++i) {
                        int gr = ranks[i];
                        if (gr >= 0 && gr < g_mpi_size) {
                            g_rank_local_map[gr] = i;
                        }
                    }
                    g_mpi_local_comm = lc;
                    g_local_comm_ready = 1;
                    free(ranks);
                    return QSW_STATUS_OK;
                }
                free(ranks);
            }
        }
        if (q_mpi_comm_free != 0) q_mpi_comm_free(&lc);
    }
    /* Fallback: only this rank in its local communicator. */
    g_mpi_local_rank = 0;
    g_mpi_local_size = 1;
    if (g_rank_local_map != 0 && g_mpi_rank >= 0 && g_mpi_rank < g_mpi_size) {
        g_rank_local_map[g_mpi_rank] = 0;
    }
    g_local_comm_ready = 1;
    return QSW_STATUS_OK;
}

/* Route a neighbor exchange to the node-local communicator when the peer is
 * on the same node (local rank), otherwise to MPI_COMM_WORLD (global rank). */
static void qsw_comm_for_rank(int global_rank, int *rank_out,
                              MPI_Comm *comm_out)
{
    if (g_local_comm_ready && g_rank_local_map != 0 &&
        global_rank >= 0 && global_rank < g_mpi_size &&
        g_mpi_local_comm != MPI_COMM_NULL) {
        int lr = g_rank_local_map[global_rank];
        if (lr >= 0) {
            *rank_out = lr;
            *comm_out = g_mpi_local_comm;
            return;
        }
    }
    *rank_out = global_rank;
    *comm_out = MPI_COMM_WORLD;
}

/* Initialize MPI lazily only for multi-rank operations.  The Python process
 * must be launched directly as the bsub MPE task (not via a shell wrapper) for
 * MPI_Init to discover its rank on Sunway. */
static int ensure_mpi(void)
{
    int flag = 0;
    int status;
    if (g_mpi_ready) return QSW_STATUS_OK;
    status = load_mpi_symbols();
    if (status != QSW_STATUS_OK) return status;
    if (q_mpi_initialized(&flag) != MPI_SUCCESS) return QSW_STATUS_INTERNAL;
    if (!flag) {
        if (q_mpi_init(NULL, NULL) != MPI_SUCCESS) return QSW_STATUS_INTERNAL;
    }
    if (q_mpi_comm_rank(MPI_COMM_WORLD, &g_mpi_rank) != MPI_SUCCESS) {
        return QSW_STATUS_INTERNAL;
    }
    if (q_mpi_comm_size(MPI_COMM_WORLD, &g_mpi_size) != MPI_SUCCESS) {
        return QSW_STATUS_INTERNAL;
    }
    status = init_local_comm();
    if (status != QSW_STATUS_OK) return status;
    g_mpi_ready = 1;
    return QSW_STATUS_OK;
}

static int mpi_multi(void)
{
    return g_mpi_ready && g_mpi_size > 1;
}

static int linear_rank(const int coord[4], const int grid[4])
{
    return coord[3] + grid[3] * (coord[2] + grid[2] *
           (coord[1] + grid[1] * coord[0]));
}
#else
static int ensure_mpi(void) { return QSW_STATUS_UNSUPPORTED; }
static int mpi_multi(void) { return 0; }
#endif

/* Axis-separable non-uniform local extents: gather each rank's local extent
 * per axis and build per-axis segment tables (axis[d][coord]), global extent
 * G[d], and this rank's origin O[d].  Falls back to the historical uniform
 * formula when MPI allgather is unavailable.  Returns 0 on inconsistent
 * segment tables (fail-closed for non-separable decompositions). */
#define QSW_MG_AXIS_MAX 256
static int mg_axis_tables(const QswBase *b, const int local[4],
                          int64_t G[4], int64_t O[4],
                          int axis[4][QSW_MG_AXIS_MAX])
{
    int d, k;
    for (d = 0; d < 4; ++d) {
        for (k = 0; k < QSW_MG_AXIS_MAX; ++k) axis[d][k] = 0;
        G[d] = local[d];
        O[d] = 0;
    }
    if (b == 0 || b->mpi_mode == 0) {
        for (d = 0; d < 4; ++d) axis[d][0] = local[d];
        return 1;
    }
#ifdef QSW_WITH_MPI
    if (q_mpi_allgather != 0 && g_mpi_size > 0) {
        int ok = 1;
        int *gathered;
        int r;
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] <= 0 || b->grid[d] >= QSW_MG_AXIS_MAX) return 0;
        }
        gathered = (int *)malloc((size_t)g_mpi_size * 4u * sizeof(int));
        if (gathered == 0) return 0;
        if (q_mpi_allgather(local, 4, MPI_INT, gathered, 4, MPI_INT,
                            MPI_COMM_WORLD) != MPI_SUCCESS) {
            free(gathered);
            return 0;
        }
        for (r = 0; r < g_mpi_size; ++r) {
            int rem = r;
            int c[4];
            c[3] = rem % b->grid[3]; rem /= b->grid[3];
            c[2] = rem % b->grid[2]; rem /= b->grid[2];
            c[1] = rem % b->grid[1]; rem /= b->grid[1];
            c[0] = rem;
            for (d = 0; d < 4; ++d) {
                int kk = c[d];
                int v = gathered[4 * r + d];
                if (kk < 0 || kk >= b->grid[d] || v <= 0) {
                    ok = 0;
                    continue;
                }
                if (axis[d][kk] == 0) axis[d][kk] = v;
                else if (axis[d][kk] != v) ok = 0;
            }
        }
        free(gathered);
        if (!ok) return 0;
        for (d = 0; d < 4; ++d) {
            int64_t sum = 0, orig = 0;
            for (k = 0; k < b->grid[d]; ++k) {
                if (axis[d][k] <= 0) return 0;
                if (k < b->coord[d]) orig += axis[d][k];
                sum += axis[d][k];
            }
            G[d] = sum; O[d] = orig;
        }
        return 1;
    }
    /* Fallback when MPI allgather is unavailable: uniform-local table. */
    for (d = 0; d < 4; ++d) {
        for (k = 0; k < QSW_MG_AXIS_MAX; ++k) axis[d][k] = local[d];
        G[d] = (int64_t)local[d] * b->grid[d];
        O[d] = (int64_t)b->coord[d] * local[d];
    }
    return 1;
#else
    for (d = 0; d < 4; ++d) {
        for (k = 0; k < QSW_MG_AXIS_MAX; ++k) axis[d][k] = local[d];
        G[d] = (int64_t)local[d] * b->grid[d];
        O[d] = (int64_t)b->coord[d] * local[d];
    }
    return 1;
#endif
}

/* ------------------------- small complex helpers ------------------------- */

static qsw_acc qc_make(double re, double im)
{
    qsw_acc v;
    v.re = re;
    v.im = im;
    return v;
}

static qsw_acc qc_add(qsw_acc a, qsw_acc b)
{
    return qc_make(a.re + b.re, a.im + b.im);
}

static qsw_acc qc_sub(qsw_acc a, qsw_acc b)
{
    return qc_make(a.re - b.re, a.im - b.im);
}

static qsw_acc qc_neg(qsw_acc a)
{
    return qc_make(-a.re, -a.im);
}

static qsw_acc qc_conj(qsw_acc a)
{
    return qc_make(a.re, -a.im);
}

static qsw_acc qc_mul(qsw_acc a, qsw_acc b)
{
    return qc_make(a.re * b.re - a.im * b.im,
                   a.re * b.im + a.im * b.re);
}

static qsw_acc qc_div(qsw_acc a, qsw_acc b)
{
    double d = b.re * b.re + b.im * b.im;
    if (d == 0.0) return qc_make(0.0, 0.0);
    return qc_make((a.re * b.re + a.im * b.im) / d,
                   (a.im * b.re - a.re * b.im) / d);
}

static double qc_abs2(qsw_acc a)
{
    return a.re * a.re + a.im * a.im;
}

static int qc_finite(qsw_acc a)
{
    return isfinite(a.re) && isfinite(a.im);
}

static int mul_checked(int64_t a, int64_t b, int64_t *out)
{
    if (a < 0 || b < 0) return 0;
    if (a != 0 && b > INT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

/* --------------------------- parameter decoding -------------------------- */

static int validate_geometry(const int32_t *params, int dims[4],
                             int64_t *half_sites)
{
    int d;
    int64_t hs = 1;
    if (params == 0) return QSW_STATUS_INVALID;
    for (d = 0; d < 4; ++d) {
        int extent = params[QSW_LAT_X + d];
        if (extent <= 0 || (extent & 1) != 0) return QSW_STATUS_INVALID;
        dims[d] = extent;
    }
    if (params[QSW_PARITY] != 0 && params[QSW_PARITY] != 1) {
        return QSW_STATUS_INVALID;
    }
    if (params[QSW_DATA_TYPE] != QSW_LAT_C64 &&
        params[QSW_DATA_TYPE] != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    if (!mul_checked(dims[0], dims[1], &hs) ||
        !mul_checked(hs, dims[2], &hs) ||
        !mul_checked(hs, dims[3] / 2, &hs)) {
        return QSW_STATUS_INVALID;
    }
    *half_sites = hs;
    return QSW_STATUS_OK;
}

/* Validate the process-grid / MPI-rank protocol and fill b->grid/coord/mpi_mode.
 * Pure single-rank calls (grid all ones, node_size == 1) never initialize MPI
 * and remain usable from shell-wrapped bsub jobs and local stubs. */
static int prepare_distribution(const int32_t *p, QswBase *b)
{
    int d;
    int grid[4];
    int coord[4];
    int64_t prod = 1;
    int node_rank, node_size;
    int all_one = 1;
    if (p == 0) return QSW_STATUS_INVALID;
    for (d = 0; d < 4; ++d) {
        grid[d] = p[QSW_GRID_X + d];
        if (grid[d] <= 0) return QSW_STATUS_INVALID;
        if (!mul_checked(prod, grid[d], &prod)) return QSW_STATUS_INVALID;
        if (grid[d] != 1) all_one = 0;
    }
    node_rank = p[QSW_NODE_RANK + 0];
    node_size = p[QSW_NODE_SIZE + 0];
    if (node_size <= 0 || node_rank < 0 || node_rank >= node_size) {
        return QSW_STATUS_INVALID;
    }
    if (all_one && node_size == 1) {
        for (d = 0; d < 4; ++d) { b->grid[d] = 1; b->coord[d] = 0; }
        b->mpi_mode = 0;
        return QSW_STATUS_OK;
    }
#ifdef QSW_WITH_MPI
    {
        int status = ensure_mpi();
        int rem;
        if (status != QSW_STATUS_OK) return status;
        if (prod != (int64_t)g_mpi_size || node_size != g_mpi_size ||
            node_rank != g_mpi_rank) {
            return QSW_STATUS_INVALID;
        }
        rem = g_mpi_rank;
        coord[3] = rem % grid[3]; rem /= grid[3];
        coord[2] = rem % grid[2]; rem /= grid[2];
        coord[1] = rem % grid[1]; rem /= grid[1];
        coord[0] = rem;
        for (d = 0; d < 4; ++d) {
            if (coord[d] < 0 || coord[d] >= grid[d]) return QSW_STATUS_INVALID;
            b->grid[d] = grid[d];
            b->coord[d] = coord[d];
        }
        b->mpi_mode = 1;
        return QSW_STATUS_OK;
    }
#else
    (void)coord;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int validate_laplacian_params(const int32_t *params, int dims[4],
                                     int64_t *sites)
{
    int64_t v = 1;
    if (params == 0) return QSW_STATUS_INVALID;
    dims[0] = params[QSW_LAT_X];
    dims[1] = params[QSW_LAT_Y];
    dims[2] = params[QSW_LAT_Z];
    dims[3] = params[QSW_LAT_T];
    if (dims[3] != 1) return QSW_STATUS_INVALID;
    if (dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0) {
        return QSW_STATUS_INVALID;
    }
    if (params[QSW_DATA_TYPE] != QSW_LAT_C64 &&
        params[QSW_DATA_TYPE] != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    if (!mul_checked(dims[0], dims[1], &v) ||
        !mul_checked(v, dims[2], &v)) {
        return QSW_STATUS_INVALID;
    }
    *sites = v;
    return QSW_STATUS_OK;
}

static int spawn_laplacian(const QswBase *b, const void *in, const void *gauge,
                           void *out)
{
    QswLaplacianArgs args;
    int d;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.dims[0] = b->dims[0];
    args.dims[1] = b->dims[1];
    args.dims[2] = b->dims[2];
    args.sites = b->half_sites;
    args.in = in;
    args.gauge = gauge;
    args.out = out;
    args.error = 0;
    for (d = 0; d < 3; ++d) {
        args.grid[d] = b->grid[d];
        args.coord[d] = b->coord[d];
    }
    args.halo_phase = 0;
    if (!b->mpi_mode) {
        if (athread_spawn(qsw_laplacian_slave, &args) != 0) {
            return QSW_STATUS_INTERNAL;
        }
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
    }
#ifdef QSW_WITH_MPI
    {
        int64_t face_sites[3];
        int csize = (b->dtype == QSW_LAT_C128) ? 16 : 8;
        size_t total = 0;
        size_t bytes[3] = {0, 0, 0};
        void *mem = 0;
        char *cursor;
        int status;
        face_sites[0] = (int64_t)b->dims[1] * b->dims[2];
        face_sites[1] = (int64_t)b->dims[0] * b->dims[2];
        face_sites[2] = (int64_t)b->dims[0] * b->dims[1];
        for (d = 0; d < 3; ++d) {
            if (b->grid[d] > 1) {
                size_t one;
                if ((uint64_t)face_sites[d] >
                    (uint64_t)SIZE_MAX / (uint64_t)(3 * csize)) {
                    return QSW_STATUS_MEMORY;
                }
                one = (size_t)face_sites[d] * (size_t)(3 * csize);
                bytes[d] = one;
                if (total > SIZE_MAX - 4 * one) return QSW_STATUS_MEMORY;
                total += 4 * one;
            }
        }
        if (total > 0) {
            mem = malloc(total);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
        cursor = (char *)mem;
        for (d = 0; d < 3; ++d) {
            if (b->grid[d] > 1) {
                args.send_fwd[d] = cursor; cursor += bytes[d];
                args.send_bwd[d] = cursor; cursor += bytes[d];
                args.recv_fwd[d] = cursor; cursor += bytes[d];
                args.recv_bwd[d] = cursor; cursor += bytes[d];
            } else {
                args.send_fwd[d] = 0;
                args.send_bwd[d] = 0;
                args.recv_fwd[d] = 0;
                args.recv_bwd[d] = 0;
            }
        }
        args.halo_phase = 1;
        if (athread_spawn(qsw_laplacian_slave, &args) != 0 ||
            athread_join() != 0 || args.error != 0) {
            free(mem);
            return QSW_STATUS_INTERNAL;
        }
        {
            MPI_Request reqs[12];
            int nreq = 0;
            for (d = 0; d < 3; ++d) {
                int cplus[4], cminus[4];
                int rplus, rminus, count, tag_fwd, tag_bwd;
                if (b->grid[d] <= 1) continue;
                cplus[0] = b->coord[0]; cplus[1] = b->coord[1];
                cplus[2] = b->coord[2]; cplus[3] = 0;
                cminus[0] = cplus[0]; cminus[1] = cplus[1];
                cminus[2] = cplus[2]; cminus[3] = 0;
                cplus[d] = (b->coord[d] + 1 == b->grid[d]) ? 0 : b->coord[d] + 1;
                cminus[d] = (b->coord[d] == 0) ? b->grid[d] - 1 : b->coord[d] - 1;
                rplus = linear_rank(cplus, b->grid);
                rminus = linear_rank(cminus, b->grid);
                if (bytes[d] > (size_t)INT_MAX) {
                    free(mem);
                    return QSW_STATUS_MEMORY;
                }
                count = (int)bytes[d];
                tag_fwd = 1300 + d;
                tag_bwd = 1400 + d;
                {
                    int rp_r, rm_r;
                    MPI_Comm rp_c, rm_c;
                    qsw_comm_for_rank(rplus, &rp_r, &rp_c);
                    qsw_comm_for_rank(rminus, &rm_r, &rm_c);
                    if (q_mpi_irecv((void *)args.recv_fwd[d], count, MPI_BYTE,
                                    rp_r, tag_fwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_irecv((void *)args.recv_bwd[d], count, MPI_BYTE,
                                    rm_r, tag_bwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_fwd[d], count, MPI_BYTE, rm_r,
                                    tag_fwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_bwd[d], count, MPI_BYTE, rp_r,
                                    tag_bwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS) {
                        free(mem);
                        return QSW_STATUS_INTERNAL;
                    }
                }
            }
            if (nreq > 0 &&
                q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
        }
        args.halo_phase = 2;
        status = QSW_STATUS_OK;
        if (athread_spawn(qsw_laplacian_slave, &args) != 0 ||
            athread_join() != 0 || args.error != 0) {
            status = QSW_STATUS_INTERNAL;
        }
        free(mem);
        return status;
    }
#else
    (void)in; (void)gauge; (void)out;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int decode_boundary_phase(const int64_t *set_ptrs, int phase[4])
{
    int d;
    long long word = 0;
    if (set_ptrs != 0) word = set_ptrs[QSW_SET_PTRS_BOUNDARY_PHASE];
    if (word < 0 || (word & ~0xFLL) != 0) return 0;
    for (d = 0; d < 4; ++d) phase[d] = ((word >> d) & 1) ? -1 : 1;
    return 1;
}

static int slot_index(const int32_t *params)
{
    int idx;
    if (params == 0) return -1;
    idx = params[QSW_SET_INDEX];
    if (idx < 0 || idx >= QSW_SET_PTRS_COARSE_BASE) return -1;
    return idx;
}

/* Ordinary INIT/END own set_ptrs[0, 30); emit upstream-compatible
 * diagnostics before reporting QSW_STATUS_INVALID. */
static int ordinary_slot_or_report(const int32_t *params)
{
    int idx = params[QSW_SET_INDEX];
    if (idx < 0 || idx >= QSW_SET_PTRS_SIZE) {
        fprintf(stderr,
                "PYQSW::SET:\n"
                " params[_SET_INDEX_] is outside set_ptrs\n");
        return -1;
    }
    if (idx >= QSW_SET_PTRS_COARSE_BASE) {
        fprintf(stderr,
                "PYQSW::SET:\n"
                " params[_SET_INDEX_] is reserved for multigrid assets, "
                "ordinary transactions are limited to "
                "[0, _SET_PTRS_COARSE_BASE_)\n");
        return -1;
    }
    return idx;
}

static int read_argv(const void *argv, int32_t dtype, double *mass,
                     double *atol, double *csw, double *sigma)
{
    if (argv == 0) return 0;
    if (dtype == QSW_LAT_C64) {
        const float *a = (const float *)argv;
        *mass = (double)a[0];
        *atol = (double)a[1];
        *sigma = (double)a[2];
        *csw = (double)a[7];
    } else {
        const double *a = (const double *)argv;
        *mass = a[0];
        *atol = a[1];
        *sigma = a[2];
        *csw = a[7];
    }
    return 1;
}

static void fill_dslash_args(QswDslashArgs *a, const QswBase *b,
                             int32_t parity, int32_t dagger,
                             void *out, const void *in)
{
    memset(a, 0, sizeof(*a));
    a->dtype = b->dtype;
    a->parity = parity;
    a->dims[0] = b->dims[0];
    a->dims[1] = b->dims[1];
    a->dims[2] = b->dims[2];
    a->dims[3] = b->dims[3];
    a->phase[0] = b->phase[0];
    a->phase[1] = b->phase[1];
    a->phase[2] = b->phase[2];
    a->phase[3] = b->phase[3];
    a->dagger = dagger;
    a->half_sites = b->half_sites;
    a->in = in;
    a->out = out;
    a->gauge = b->gauge;
    a->error = 0;
    a->grid[0] = b->grid[0];
    a->grid[1] = b->grid[1];
    a->grid[2] = b->grid[2];
    a->grid[3] = b->grid[3];
    a->coord[0] = b->coord[0];
    a->coord[1] = b->coord[1];
    a->coord[2] = b->coord[2];
    a->coord[3] = b->coord[3];
    a->halo_phase = 0;
}

/* ------------------------------ slave calls ------------------------------ */

static double host_prof_now(void);
static int host_clover_prof_on(void);
static double g_msym_p1_s = 0.0, g_msym_mpi_s = 0.0, g_msym_p2_s = 0.0;
static long long g_msym_dslash_spawns = 0;
static double g_v8p1_s = 0.0, g_v8mpi_s = 0.0, g_v8p2_s = 0.0;
static double g_v8clov_s = 0.0;
static double g_v8dot_s = 0.0, g_v8mr_s = 0.0, g_v8vec_s = 0.0;
static long long g_v8dslash_spawns = 0, g_v8clov_spawns = 0;
static int32_t g_fuse_mode = 0;
static const void *g_fuse_clover = 0;
static const void *g_fuse_src = 0;
static double g_fuse_scale = 0.0;
static const void *g_time_gauge_cache = 0;
static const void *g_time_gauge_owner = 0;

static int spawn_dslash(const QswBase *b, int32_t parity, int32_t dagger,
                        void *out, const void *in)
{
    QswDslashArgs args;
    fill_dslash_args(&args, b, parity, dagger, out, in);
    args.clover_fuse = g_fuse_mode;
    args.clover = g_fuse_clover;
    args.src_vec = g_fuse_src;
    args.clover_scale = g_fuse_scale;
    if (b->dtype == QSW_LAT_C64 && g_time_gauge_cache != 0 &&
        b->gauge == g_time_gauge_owner)
        args.gauge_time_cache = g_time_gauge_cache;
    if (!b->mpi_mode) {
        if (athread_spawn(qsw_dslash_slave, &args) != 0) {
            return QSW_STATUS_INTERNAL;
        }
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
    }
#ifdef QSW_WITH_MPI
    {
        const int Ht = b->dims[3] / 2;
        int64_t face_sites[4];
        int csize = (b->dtype == QSW_LAT_C128) ? 16 : 8;
        size_t total = 0;
        size_t bytes[4] = {0, 0, 0, 0};
        void *mem = 0;
        char *cursor;
        int d;
        int status;
        face_sites[0] = (int64_t)b->dims[1] * b->dims[2] * Ht;
        face_sites[1] = (int64_t)b->dims[0] * b->dims[2] * Ht;
        face_sites[2] = (int64_t)b->dims[0] * b->dims[1] * Ht;
        face_sites[3] = (int64_t)b->dims[0] * b->dims[1] * b->dims[2];
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                size_t one;
                if ((uint64_t)face_sites[d] >
                    (uint64_t)SIZE_MAX / (uint64_t)(12 * csize)) {
                    return QSW_STATUS_MEMORY;
                }
                one = (size_t)face_sites[d] * (size_t)(12 * csize);
                bytes[d] = one;
                if (total > SIZE_MAX - 4 * one) return QSW_STATUS_MEMORY;
                total += 4 * one;
            }
        }
        if (total > 0) {
            mem = malloc(total);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
        cursor = (char *)mem;
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                args.send_fwd[d] = cursor; cursor += bytes[d];
                args.send_bwd[d] = cursor; cursor += bytes[d];
                args.recv_fwd[d] = cursor; cursor += bytes[d];
                args.recv_bwd[d] = cursor; cursor += bytes[d];
            } else {
                args.send_fwd[d] = 0;
                args.send_bwd[d] = 0;
                args.recv_fwd[d] = 0;
                args.recv_bwd[d] = 0;
            }
        }
        /* Phase 1: pack raw low faces and precompute high-face backward hops. */
        {
            int prof = host_clover_prof_on();
            double tp0 = prof ? host_prof_now() : 0.0;
            args.halo_phase = 1;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0) {
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
            if (prof) g_msym_p1_s += host_prof_now() - tp0;
        }
        /* Halo exchange: raw low face to rank-minus, high-face contribution to
         * rank-plus; receive from rank-plus (fwd) and rank-minus (bwd). */
        {
            int prof = host_clover_prof_on();
            double tm0 = prof ? host_prof_now() : 0.0;
            MPI_Request reqs[16];
            int nreq = 0;
            for (d = 0; d < 4; ++d) {
                int cplus[4], cminus[4];
                int rplus, rminus, count, tag_fwd, tag_bwd;
                if (b->grid[d] <= 1) continue;
                cplus[0] = b->coord[0]; cplus[1] = b->coord[1];
                cplus[2] = b->coord[2]; cplus[3] = b->coord[3];
                cminus[0] = cplus[0]; cminus[1] = cplus[1];
                cminus[2] = cplus[2]; cminus[3] = cplus[3];
                cplus[d] = (b->coord[d] + 1 == b->grid[d]) ? 0 : b->coord[d] + 1;
                cminus[d] = (b->coord[d] == 0) ? b->grid[d] - 1 : b->coord[d] - 1;
                rplus = linear_rank(cplus, b->grid);
                rminus = linear_rank(cminus, b->grid);
                if (bytes[d] > (size_t)INT_MAX) {
                    free(mem);
                    return QSW_STATUS_MEMORY;
                }
                count = (int)bytes[d];
                tag_fwd = 1100 + d;
                tag_bwd = 1200 + d;
                {
                    int rp_r, rm_r;
                    MPI_Comm rp_c, rm_c;
                    qsw_comm_for_rank(rplus, &rp_r, &rp_c);
                    qsw_comm_for_rank(rminus, &rm_r, &rm_c);
                    if (q_mpi_irecv((void *)args.recv_fwd[d], count, MPI_BYTE,
                                    rp_r, tag_fwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_irecv((void *)args.recv_bwd[d], count, MPI_BYTE,
                                    rm_r, tag_bwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_fwd[d], count, MPI_BYTE, rm_r,
                                    tag_fwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_bwd[d], count, MPI_BYTE, rp_r,
                                    tag_bwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS) {
                        free(mem);
                        return QSW_STATUS_INTERNAL;
                    }
                }
            }
            {
                int werr = (nreq > 0 &&
                    q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS);
                if (prof) g_msym_mpi_s += host_prof_now() - tm0;
                if (werr) {
                    free(mem);
                    return QSW_STATUS_INTERNAL;
                }
            }
        }
        /* Phase 2: local stencil + received halo contributions. */
        {
            int prof = host_clover_prof_on();
            double tp2 = prof ? host_prof_now() : 0.0;
            args.halo_phase = 2;
            status = QSW_STATUS_OK;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0) {
                status = QSW_STATUS_INTERNAL;
            }
            if (prof) { g_msym_p2_s += host_prof_now() - tp2;
                        g_msym_dslash_spawns++; }
        }
        free(mem);
        return status;
    }
#else
    (void)out; (void)in; (void)parity; (void)dagger;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int dslash_fuse_ok(const QswBase *b, int fuse_mode)
{
    int Ht, Z, max_tz, tz;
    size_t span_cap, b12, b9, inv_b, svec_b;
    if (b == 0 || (fuse_mode != 1 && fuse_mode != 2 && fuse_mode != 3))
        return 0;
    if (b->dtype != QSW_LAT_C64 || !b->mpi_mode) return 0;
    if (b->grid[1] != 1 || b->grid[2] != 1) return 0;
    if (!(b->grid[0] > 1 || b->grid[3] > 1)) return 0;
    Ht = b->dims[3] / 2;
    Z = b->dims[2];
    if (Ht <= 0 || Z <= 0) return 0;
    max_tz = (int)(QSW_LDM_BUF_BYTES / (12 * 8)) / Ht;
    if (max_tz > Z) max_tz = Z;
    /* Try the largest z-tile divisor that fits both the base dslash buffers
     * and the fused Clover inverse/src buffers.  At 6 core groups L24
     * (Ht=16, Z=24) the full tz=24 tile overflows LDM once inv_b is added;
     * tz=12 (span=192) fits and enables the fused fine64 Schur matvec. */
    for (tz = max_tz; tz >= 2; --tz) {
        if ((Z % tz) != 0) continue;
        span_cap = (size_t)tz * (size_t)Ht;
        if (span_cap > (size_t)(QSW_LDM_BUF_BYTES / (12 * 8))) continue;
        if (9u * span_cap * 8u > (size_t)QSW_LDM_BUF_BYTES) continue;
        b12 = ((size_t)12 * span_cap * 8u + 63u) & ~(size_t)63u;
        b9 = ((size_t)9 * span_cap * 8u + 63u) & ~(size_t)63u;
        inv_b = ((size_t)72 * span_cap * 8u + 63u) & ~(size_t)63u;
        svec_b = (fuse_mode == 2 || fuse_mode == 3)
            ? (((size_t)12 * span_cap * 8u + 63u) & ~(size_t)63u) : 0u;
        if ((3u * b12 + b9 + inv_b + svec_b) <=
            (size_t)QSW_LDM_POOL_BYTES)
            return 1;
    }
    return 0;
}

/* Batch multi-RHS counterpart: dslash_batch_p2_c64 and
 * dslash_halo_phase1_c64 support arbitrary 4D process grids, so the batch
 * Schur fused two-pass path may use fused Clover for Gy/Gz > 1 too when the
 * batch LDM layout fits (rows = 12*B + 21 + 72 per coarse z tile). */
static int dslash_batch_fuse_ok(const QswBase *b, int n_rhs, int fuse_mode)
{
    int Ht, Z, tz;
    int64_t rows;
    if (b == 0 || b->dtype != QSW_LAT_C64 || !b->mpi_mode) return 0;
    if (fuse_mode != 1 && fuse_mode != 3) return 0;
    if (n_rhs <= 1 || n_rhs > 16) return 0;
    Ht = b->dims[3] / 2;
    Z = b->dims[2];
    if (b->dims[3] <= 0 || (b->dims[3] & 1) || Ht <= 0 || Z <= 0)
        return 0;
    rows = (int64_t)12 * n_rhs + 21 + 72;
    for (tz = Z; tz >= 2; --tz) {
        if ((Z % tz) != 0) continue;
        if (rows * tz * Ht * 8 <= (int64_t)QSW_LDM_POOL_BYTES)
            return 1;
    }
    return 0;
}

static int spawn_dslash_clover(const QswBase *b, int32_t parity, int32_t dagger,
                               void *out, const void *in, int fuse_mode,
                               const void *clover, const void *src_vec,
                               double scale)
{
    int status;
    g_fuse_mode = (int32_t)fuse_mode;
    g_fuse_clover = clover;
    g_fuse_src = src_vec;
    g_fuse_scale = scale;
    status = spawn_dslash(b, parity, dagger, out, in);
    g_fuse_mode = 0;
    g_fuse_clover = 0;
    g_fuse_src = 0;
    g_fuse_scale = 0.0;
    return status;
}

/* Multi-RHS c64 Wilson dslash (arbitrary 4D phase1+phase2 path; batch
 * phase1/p2 kernels support Gy/Gz > 1 and fused Clover via
 * dslash_batch_fuse_ok).  Shares each gauge tile across the RHS tile and
 * exchanges all RHS faces in one message per direction. */
static int spawn_dslash_batch_c64(const QswBase *b, int32_t parity,
                                  int32_t dagger, void *out, const void *in,
                                  int n_rhs, int64_t stride)
{
    QswDslashArgs args;
    int status;
    if (b == 0 || b->dtype != QSW_LAT_C64 || n_rhs < 1 || n_rhs > 16 ||
        b->dims[3] <= 0 ||
        (b->dims[3] & 1))
        return QSW_STATUS_INVALID;
    if (n_rhs == 1)
        return spawn_dslash(b, parity, dagger, out, in);
    fill_dslash_args(&args, b, parity, dagger, out, in);
    args.n_rhs = n_rhs;
    args.rhs_stride = stride;
    args.clover_fuse = g_fuse_mode;
    args.clover = g_fuse_clover;
    args.src_vec = g_fuse_src;
    args.clover_scale = g_fuse_scale;
    if (b->dtype == QSW_LAT_C64 && g_time_gauge_cache != 0 &&
        b->gauge == g_time_gauge_owner)
        args.gauge_time_cache = g_time_gauge_cache;
    if (!b->mpi_mode) {
        args.halo_phase = 0;
        if (athread_spawn(qsw_dslash_slave, &args) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (args.error == 2) return QSW_STATUS_MEMORY;
        return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
    }
#ifdef QSW_WITH_MPI
    {
        const int Ht = b->dims[3] / 2;
        int64_t face_sites[4];
        size_t bytes[4] = {0, 0, 0, 0};
        size_t total = 0;
        void *mem = 0;
        char *cursor;
        int d;
        face_sites[0] = (int64_t)b->dims[1] * b->dims[2] * Ht;
        face_sites[1] = (int64_t)b->dims[0] * b->dims[2] * Ht;
        face_sites[2] = (int64_t)b->dims[0] * b->dims[1] * Ht;
        face_sites[3] = (int64_t)b->dims[0] * b->dims[1] * b->dims[2];
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                size_t one;
                if ((uint64_t)face_sites[d] >
                    (uint64_t)SIZE_MAX / (uint64_t)(12 * 8 * n_rhs))
                    return QSW_STATUS_MEMORY;
                one = (size_t)face_sites[d] * (size_t)(12 * 8 * n_rhs);
                bytes[d] = one;
                if (total > SIZE_MAX - 4 * one) return QSW_STATUS_MEMORY;
                total += 4 * one;
            }
        }
        if (total > 0) {
            mem = malloc(total);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
        cursor = (char *)mem;
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                args.send_fwd[d] = cursor; cursor += bytes[d];
                args.send_bwd[d] = cursor; cursor += bytes[d];
                args.recv_fwd[d] = cursor; cursor += bytes[d];
                args.recv_bwd[d] = cursor; cursor += bytes[d];
            } else {
                args.send_fwd[d] = 0; args.send_bwd[d] = 0;
                args.recv_fwd[d] = 0; args.recv_bwd[d] = 0;
            }
        }
        args.halo_phase = 1;
        {
            int prof = host_clover_prof_on();
            double tp0 = prof ? host_prof_now() : 0.0;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0) {
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
            if (prof) g_msym_p1_s += host_prof_now() - tp0;
        }
        {
            int prof = host_clover_prof_on();
            double tm0 = prof ? host_prof_now() : 0.0;
            MPI_Request reqs[16];
            int nreq = 0;
            for (d = 0; d < 4; ++d) {
                int cplus[4], cminus[4];
                int rplus, rminus, count, tag_fwd, tag_bwd;
                if (b->grid[d] <= 1) continue;
                cplus[0] = b->coord[0]; cplus[1] = b->coord[1];
                cplus[2] = b->coord[2]; cplus[3] = b->coord[3];
                cminus[0] = cplus[0]; cminus[1] = cplus[1];
                cminus[2] = cplus[2]; cminus[3] = cplus[3];
                cplus[d] = (b->coord[d] + 1 == b->grid[d]) ? 0 : b->coord[d] + 1;
                cminus[d] = (b->coord[d] == 0) ? b->grid[d] - 1 : b->coord[d] - 1;
                rplus = linear_rank(cplus, b->grid);
                rminus = linear_rank(cminus, b->grid);
                if (bytes[d] > (size_t)INT_MAX) {
                    free(mem);
                    return QSW_STATUS_MEMORY;
                }
                count = (int)bytes[d];
                tag_fwd = 1300 + d;
                tag_bwd = 1400 + d;
                {
                    int rp_r, rm_r;
                    MPI_Comm rp_c, rm_c;
                    qsw_comm_for_rank(rplus, &rp_r, &rp_c);
                    qsw_comm_for_rank(rminus, &rm_r, &rm_c);
                    if (q_mpi_irecv((void *)args.recv_fwd[d], count, MPI_BYTE,
                                    rp_r, tag_fwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_irecv((void *)args.recv_bwd[d], count, MPI_BYTE,
                                    rm_r, tag_bwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_fwd[d], count, MPI_BYTE, rm_r,
                                    tag_fwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_bwd[d], count, MPI_BYTE, rp_r,
                                    tag_bwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS) {
                        free(mem);
                        return QSW_STATUS_INTERNAL;
                    }
                }
            }
            if (nreq > 0 &&
                q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
                if (prof) g_msym_mpi_s += host_prof_now() - tm0;
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
            if (prof) g_msym_mpi_s += host_prof_now() - tm0;
        }
        args.halo_phase = 2;
        status = QSW_STATUS_OK;
        {
            int prof = host_clover_prof_on();
            double tp2 = prof ? host_prof_now() : 0.0;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0)
                status = QSW_STATUS_INTERNAL;
            if (prof) { g_msym_p2_s += host_prof_now() - tp2;
                        g_msym_dslash_spawns++; }
        }
        free(mem);
        return status;
    }
#else
    return QSW_STATUS_UNSUPPORTED;
#endif
}


static int spawn_dslash_batch_c128(const QswBase *b, int32_t parity,
                                  int32_t dagger, void *out, const void *in,
                                  int n_rhs, int64_t stride)
{
    QswDslashArgs args;
    int status;
    if (b == 0 || b->dtype != QSW_LAT_C128 || n_rhs < 1 || n_rhs > 16 ||
        b->dims[3] <= 0 ||
        (b->dims[3] & 1))
        return QSW_STATUS_INVALID;
    if (n_rhs == 1)
        return spawn_dslash(b, parity, dagger, out, in);
    fill_dslash_args(&args, b, parity, dagger, out, in);
    args.n_rhs = n_rhs;
    args.rhs_stride = stride;
    args.clover_fuse = g_fuse_mode;
    args.clover = g_fuse_clover;
    args.src_vec = g_fuse_src;
    args.clover_scale = g_fuse_scale;
    if (!b->mpi_mode) {
        args.halo_phase = 0;
        if (athread_spawn(qsw_dslash_slave, &args) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (args.error == 2) return QSW_STATUS_MEMORY;
        return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
    }
#ifdef QSW_WITH_MPI
    {
        const int Ht = b->dims[3] / 2;
        int64_t face_sites[4];
        size_t bytes[4] = {0, 0, 0, 0};
        size_t total = 0;
        void *mem = 0;
        char *cursor;
        int d;
        face_sites[0] = (int64_t)b->dims[1] * b->dims[2] * Ht;
        face_sites[1] = (int64_t)b->dims[0] * b->dims[2] * Ht;
        face_sites[2] = (int64_t)b->dims[0] * b->dims[1] * Ht;
        face_sites[3] = (int64_t)b->dims[0] * b->dims[1] * b->dims[2];
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                size_t one;
                if ((uint64_t)face_sites[d] >
                    (uint64_t)SIZE_MAX / (uint64_t)(12 * 16 * n_rhs))
                    return QSW_STATUS_MEMORY;
                one = (size_t)face_sites[d] * (size_t)(12 * 16 * n_rhs);
                bytes[d] = one;
                if (total > SIZE_MAX - 4 * one) return QSW_STATUS_MEMORY;
                total += 4 * one;
            }
        }
        if (total > 0) {
            mem = malloc(total);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
        cursor = (char *)mem;
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                args.send_fwd[d] = cursor; cursor += bytes[d];
                args.send_bwd[d] = cursor; cursor += bytes[d];
                args.recv_fwd[d] = cursor; cursor += bytes[d];
                args.recv_bwd[d] = cursor; cursor += bytes[d];
            } else {
                args.send_fwd[d] = 0; args.send_bwd[d] = 0;
                args.recv_fwd[d] = 0; args.recv_bwd[d] = 0;
            }
        }
        args.halo_phase = 1;
        {
            int prof = host_clover_prof_on();
            double tp0 = prof ? host_prof_now() : 0.0;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0) {
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
            if (prof) g_msym_p1_s += host_prof_now() - tp0;
        }
        {
            int prof = host_clover_prof_on();
            double tm0 = prof ? host_prof_now() : 0.0;
            MPI_Request reqs[16];
            int nreq = 0;
            for (d = 0; d < 4; ++d) {
                int cplus[4], cminus[4];
                int rplus, rminus, count, tag_fwd, tag_bwd;
                if (b->grid[d] <= 1) continue;
                cplus[0] = b->coord[0]; cplus[1] = b->coord[1];
                cplus[2] = b->coord[2]; cplus[3] = b->coord[3];
                cminus[0] = cplus[0]; cminus[1] = cplus[1];
                cminus[2] = cplus[2]; cminus[3] = cplus[3];
                cplus[d] = (b->coord[d] + 1 == b->grid[d]) ? 0 : b->coord[d] + 1;
                cminus[d] = (b->coord[d] == 0) ? b->grid[d] - 1 : b->coord[d] - 1;
                rplus = linear_rank(cplus, b->grid);
                rminus = linear_rank(cminus, b->grid);
                if (bytes[d] > (size_t)INT_MAX) {
                    free(mem);
                    return QSW_STATUS_MEMORY;
                }
                count = (int)bytes[d];
                tag_fwd = 1300 + d;
                tag_bwd = 1400 + d;
                {
                    int rp_r, rm_r;
                    MPI_Comm rp_c, rm_c;
                    qsw_comm_for_rank(rplus, &rp_r, &rp_c);
                    qsw_comm_for_rank(rminus, &rm_r, &rm_c);
                    if (q_mpi_irecv((void *)args.recv_fwd[d], count, MPI_BYTE,
                                    rp_r, tag_fwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_irecv((void *)args.recv_bwd[d], count, MPI_BYTE,
                                    rm_r, tag_bwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_fwd[d], count, MPI_BYTE, rm_r,
                                    tag_fwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_bwd[d], count, MPI_BYTE, rp_r,
                                    tag_bwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS) {
                        free(mem);
                        return QSW_STATUS_INTERNAL;
                    }
                }
            }
            if (nreq > 0 &&
                q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
                if (prof) g_msym_mpi_s += host_prof_now() - tm0;
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
            if (prof) g_msym_mpi_s += host_prof_now() - tm0;
        }
        args.halo_phase = 2;
        status = QSW_STATUS_OK;
        {
            int prof = host_clover_prof_on();
            double tp2 = prof ? host_prof_now() : 0.0;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0)
                status = QSW_STATUS_INTERNAL;
            if (prof) { g_msym_p2_s += host_prof_now() - tp2;
                        g_msym_dslash_spawns++; }
        }
        free(mem);
        return status;
    }
#else
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int spawn_dslash_clover_batch_c64(const QswBase *b, int32_t parity,
                                         int32_t dagger, void *out,
                                         const void *in, int n_rhs,
                                         int64_t stride, int fuse_mode,
                                         const void *clover,
                                         const void *src_vec, double scale)
{
    int status;
    g_fuse_mode = (int32_t)fuse_mode;
    g_fuse_clover = clover;
    g_fuse_src = src_vec;
    g_fuse_scale = scale;
    status = spawn_dslash_batch_c64(b, parity, dagger, out, in, n_rhs,
                                    stride);
    g_fuse_mode = 0;
    g_fuse_clover = 0;
    g_fuse_src = 0;
    g_fuse_scale = 0.0;
    return status;
}


/* Single-RHS c64 spatial-SoA dslash (production Gy=Gz=1 path). */
static int spawn_dslash_soa_c64(const QswBase *b, int32_t parity,
                                int32_t dagger, void *out, const void *in)
{
    QswDslashArgs args;
    int status;
    if (b == 0 || b->dtype != QSW_LAT_C64 || b->grid[1] != 1 ||
        b->grid[2] != 1 || b->dims[3] <= 0 || (b->dims[3] & 1))
        return QSW_STATUS_INVALID;
    fill_dslash_args(&args, b, parity, dagger, out, in);
    args.simd_soa = 1;
    if (!b->mpi_mode) {
        args.halo_phase = 0;
        if (athread_spawn(qsw_dslash_slave, &args) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (args.error == 2) return QSW_STATUS_MEMORY;
        return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
    }
#ifdef QSW_WITH_MPI
    {
        const int Ht = b->dims[3] / 2;
        int64_t face_sites[4];
        size_t bytes[4] = {0, 0, 0, 0};
        size_t total = 0;
        void *mem = 0;
        char *cursor;
        int d;
        face_sites[0] = (int64_t)b->dims[1] * b->dims[2] * Ht;
        face_sites[1] = (int64_t)b->dims[0] * b->dims[2] * Ht;
        face_sites[2] = (int64_t)b->dims[0] * b->dims[1] * Ht;
        face_sites[3] = (int64_t)b->dims[0] * b->dims[1] * b->dims[2];
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                size_t one;
                if ((uint64_t)face_sites[d] >
                    (uint64_t)SIZE_MAX / (uint64_t)(12 * 8))
                    return QSW_STATUS_MEMORY;
                one = (size_t)face_sites[d] * (size_t)(12 * 8);
                bytes[d] = one;
                if (total > SIZE_MAX - 4 * one) return QSW_STATUS_MEMORY;
                total += 4 * one;
            }
        }
        if (total > 0) {
            mem = malloc(total);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
        cursor = (char *)mem;
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                args.send_fwd[d] = cursor; cursor += bytes[d];
                args.send_bwd[d] = cursor; cursor += bytes[d];
                args.recv_fwd[d] = cursor; cursor += bytes[d];
                args.recv_bwd[d] = cursor; cursor += bytes[d];
            } else {
                args.send_fwd[d] = 0; args.send_bwd[d] = 0;
                args.recv_fwd[d] = 0; args.recv_bwd[d] = 0;
            }
        }
        args.halo_phase = 1;
        if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
            athread_join() != 0 || args.error != 0) {
            free(mem);
            return QSW_STATUS_INTERNAL;
        }
        {
            MPI_Request reqs[16];
            int nreq = 0;
            for (d = 0; d < 4; ++d) {
                int cplus[4], cminus[4];
                int rplus, rminus, count, tag_fwd, tag_bwd;
                if (b->grid[d] <= 1) continue;
                cplus[0] = b->coord[0]; cplus[1] = b->coord[1];
                cplus[2] = b->coord[2]; cplus[3] = b->coord[3];
                cminus[0] = cplus[0]; cminus[1] = cplus[1];
                cminus[2] = cplus[2]; cminus[3] = cplus[3];
                cplus[d] = (b->coord[d] + 1 == b->grid[d]) ? 0 : b->coord[d] + 1;
                cminus[d] = (b->coord[d] == 0) ? b->grid[d] - 1 : b->coord[d] - 1;
                rplus = linear_rank(cplus, b->grid);
                rminus = linear_rank(cminus, b->grid);
                if (bytes[d] > (size_t)INT_MAX) {
                    free(mem);
                    return QSW_STATUS_MEMORY;
                }
                count = (int)bytes[d];
                tag_fwd = 1100 + d;
                tag_bwd = 1200 + d;
                {
                    int rp_r, rm_r;
                    MPI_Comm rp_c, rm_c;
                    qsw_comm_for_rank(rplus, &rp_r, &rp_c);
                    qsw_comm_for_rank(rminus, &rm_r, &rm_c);
                    if (q_mpi_irecv((void *)args.recv_fwd[d], count, MPI_BYTE,
                                    rp_r, tag_fwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_irecv((void *)args.recv_bwd[d], count, MPI_BYTE,
                                    rm_r, tag_bwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_fwd[d], count, MPI_BYTE, rm_r,
                                    tag_fwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_bwd[d], count, MPI_BYTE, rp_r,
                                    tag_bwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS) {
                        free(mem);
                        return QSW_STATUS_INTERNAL;
                    }
                }
            }
            if (nreq > 0 &&
                q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
        }
        args.halo_phase = 2;
        status = QSW_STATUS_OK;
        if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
            athread_join() != 0 || args.error != 0)
            status = QSW_STATUS_INTERNAL;
        free(mem);
        return status;
    }
#else
    return QSW_STATUS_UNSUPPORTED;
#endif
}

/* Multi-RHS QswHostV8 c64 Wilson dslash (8 RHS lanes; arbitrary 4D grids,
 * phase1/p2 compact halo supported for Gy/Gz > 1). */
static int spawn_dslash_v8_c64(const QswBase *b, int32_t parity,
                               int32_t dagger, void *out, const void *in)
{
    QswDslashArgs args;
    int status;
    if (b == 0 || b->dtype != QSW_LAT_C64 ||
        b->dims[3] <= 0 || (b->dims[3] & 1))
        return QSW_STATUS_INVALID;
    fill_dslash_args(&args, b, parity, dagger, out, in);
    args.simd_v8 = 1;
    args.clover_fuse = g_fuse_mode;
    args.clover = g_fuse_clover;
    args.src_vec = g_fuse_src;
    args.clover_scale = g_fuse_scale;
    if (b->dtype == QSW_LAT_C64 && g_time_gauge_cache != 0 &&
        b->gauge == g_time_gauge_owner)
        args.gauge_time_cache = g_time_gauge_cache;
    if (!b->mpi_mode) {
        args.halo_phase = 0;
        if (athread_spawn(qsw_dslash_slave, &args) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (args.error == 2) return QSW_STATUS_MEMORY;
        return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
    }
#ifdef QSW_WITH_MPI
    {
        const int Ht = b->dims[3] / 2;
        int64_t face_sites[4];
        size_t bytes[4] = {0, 0, 0, 0};
        size_t total = 0;
        void *mem = 0;
        char *cursor;
        int d;
        face_sites[0] = (int64_t)b->dims[1] * b->dims[2] * Ht;
        face_sites[1] = (int64_t)b->dims[0] * b->dims[2] * Ht;
        face_sites[2] = (int64_t)b->dims[0] * b->dims[1] * Ht;
        face_sites[3] = (int64_t)b->dims[0] * b->dims[1] * b->dims[2];
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                size_t one;
                int64_t fs = face_sites[d];
                /* Time faces carry only the b==1 (fwd) / b==0 (bwd)
                 * checkerboard sites when Z is even (kernel sub3 path). */
                if (d == 3 && (b->dims[2] & 1) == 0) fs /= 2;
                if ((uint64_t)fs > (uint64_t)SIZE_MAX / (uint64_t)(6 * 64))
                    return QSW_STATUS_MEMORY;
                one = (size_t)fs * (size_t)(6 * 64);
                bytes[d] = one;
                if (total > SIZE_MAX - 4 * one) return QSW_STATUS_MEMORY;
                total += 4 * one;
            }
        }
        if (total > 0) {
            mem = malloc(total + 64);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
        cursor = (char *)(((uintptr_t)mem + 63u) & ~(uintptr_t)63u);
        for (d = 0; d < 4; ++d) {
            if (b->grid[d] > 1) {
                args.send_fwd[d] = cursor; cursor += bytes[d];
                args.send_bwd[d] = cursor; cursor += bytes[d];
                args.recv_fwd[d] = cursor; cursor += bytes[d];
                args.recv_bwd[d] = cursor; cursor += bytes[d];
            } else {
                args.send_fwd[d] = 0; args.send_bwd[d] = 0;
                args.recv_fwd[d] = 0; args.recv_bwd[d] = 0;
            }
        }
        args.halo_phase = 1;
        {
            int prof = host_clover_prof_on();
            double tp0 = prof ? host_prof_now() : 0.0;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0) {
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
            if (prof) g_v8p1_s += host_prof_now() - tp0;
        }
        {
            int prof = host_clover_prof_on();
            double tm0 = prof ? host_prof_now() : 0.0;
            MPI_Request reqs[16];
            int nreq = 0;
            for (d = 0; d < 4; ++d) {
                int cplus[4], cminus[4];
                int rplus, rminus, count, tag_fwd, tag_bwd;
                if (b->grid[d] <= 1) continue;
                cplus[0] = b->coord[0]; cplus[1] = b->coord[1];
                cplus[2] = b->coord[2]; cplus[3] = b->coord[3];
                cminus[0] = cplus[0]; cminus[1] = cplus[1];
                cminus[2] = cplus[2]; cminus[3] = cplus[3];
                cplus[d] = (b->coord[d] + 1 == b->grid[d]) ? 0 : b->coord[d] + 1;
                cminus[d] = (b->coord[d] == 0) ? b->grid[d] - 1 : b->coord[d] - 1;
                rplus = linear_rank(cplus, b->grid);
                rminus = linear_rank(cminus, b->grid);
                if (bytes[d] > (size_t)INT_MAX) {
                    free(mem);
                    return QSW_STATUS_MEMORY;
                }
                count = (int)bytes[d];
                tag_fwd = 1500 + d;
                tag_bwd = 1600 + d;
                {
                    int rp_r, rm_r;
                    MPI_Comm rp_c, rm_c;
                    qsw_comm_for_rank(rplus, &rp_r, &rp_c);
                    qsw_comm_for_rank(rminus, &rm_r, &rm_c);
                    if (q_mpi_irecv((void *)args.recv_fwd[d], count, MPI_BYTE,
                                    rp_r, tag_fwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_irecv((void *)args.recv_bwd[d], count, MPI_BYTE,
                                    rm_r, tag_bwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_fwd[d], count, MPI_BYTE, rm_r,
                                    tag_fwd, rm_c,
                                    &reqs[nreq++]) != MPI_SUCCESS ||
                        q_mpi_isend(args.send_bwd[d], count, MPI_BYTE, rp_r,
                                    tag_bwd, rp_c,
                                    &reqs[nreq++]) != MPI_SUCCESS) {
                        free(mem);
                        return QSW_STATUS_INTERNAL;
                    }
                }
            }
            if (nreq > 0 &&
                q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
                if (prof) g_v8mpi_s += host_prof_now() - tm0;
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
            if (prof) g_v8mpi_s += host_prof_now() - tm0;
        }
        args.halo_phase = 2;
        status = QSW_STATUS_OK;
        {
            int prof = host_clover_prof_on();
            double tp2 = prof ? host_prof_now() : 0.0;
            if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
                athread_join() != 0 || args.error != 0)
                status = QSW_STATUS_INTERNAL;
            if (prof) { g_v8p2_s += host_prof_now() - tp2;
                        g_v8dslash_spawns++; }
        }
        free(mem);
        return status;
    }
#else
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int spawn_dslash_clover_v8_c64(const QswBase *b, int32_t parity,
                                      int32_t dagger, void *out,
                                      const void *in, int fuse_mode,
                                      const void *clover, const void *src_vec,
                                      double scale)
{
    int status;
    g_fuse_mode = (int32_t)fuse_mode;
    g_fuse_clover = clover;
    g_fuse_src = src_vec;
    g_fuse_scale = scale;
    status = spawn_dslash_v8_c64(b, parity, dagger, out, in);
    g_fuse_mode = 0;
    g_fuse_clover = 0;
    g_fuse_src = 0;
    g_fuse_scale = 0.0;
    return status;
}


static int spawn_vec(const QswVecArgs *v)
{
    if (athread_spawn(qsw_vec_slave, (void *)v) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return QSW_STATUS_OK;
}

static int vec_op(int32_t dtype, int64_t len, int32_t mode,
                  const void *a, const void *b, const void *c, void *out,
                  qsw_acc alpha, qsw_acc omega, qsw_acc beta)
{
    QswVecArgs v;
    if (len <= 0) return QSW_STATUS_INVALID;
    memset(&v, 0, sizeof(v));
    v.dtype = dtype;
    v.mode = mode;
    v.len = len;
    v.a = a;
    v.b = b;
    v.c = c;
    v.out = out;
    v.alpha_re = alpha.re;
    v.alpha_im = alpha.im;
    v.omega_re = omega.re;
    v.omega_im = omega.im;
    v.beta_re = beta.re;
    v.beta_im = beta.im;
    return spawn_vec(&v);
}

static int vec_zero(int32_t dtype, int64_t len, void *out)
{
    return vec_op(dtype, len, 0, 0, 0, 0, out,
                  qc_make(0.0, 0.0), qc_make(0.0, 0.0), qc_make(0.0, 0.0));
}

static int vec_copy(int32_t dtype, int64_t len, void *out, const void *a)
{
    return vec_op(dtype, len, 1, a, 0, 0, out,
                  qc_make(0.0, 0.0), qc_make(0.0, 0.0), qc_make(0.0, 0.0));
}

static int vec_add_scaled(int32_t dtype, int64_t len, void *out,
                          const void *a, const void *b, qsw_acc alpha)
{
    return vec_op(dtype, len, 2, a, b, 0, out,
                  alpha, qc_make(0.0, 0.0), qc_make(0.0, 0.0));
}

static int dot_op(int32_t dtype, int64_t len, const void *a, const void *b,
                  qsw_acc *result)
{
    qsw_acc partials[QSW_SLAVE_COUNT];
    QswDotArgs d;
    int i;
    qsw_acc sum = qc_make(0.0, 0.0);
    if (len <= 0 || result == 0) return QSW_STATUS_INVALID;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        partials[i].re = 0.0;
        partials[i].im = 0.0;
    }
    memset(&d, 0, sizeof(d));
    d.dtype = dtype;
    d.len = len;
    d.a = a;
    d.b = b;
    d.partials = partials;
    if (athread_spawn(qsw_dot_slave, &d) != 0) return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        sum.re += partials[i].re;
        sum.im += partials[i].im;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        double in2[2], out2[2];
        in2[0] = sum.re;
        in2[1] = sum.im;
        if (q_mpi_allreduce(in2, out2, 2, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS) {
            return QSW_STATUS_INTERNAL;
        }
        sum.re = out2[0];
        sum.im = out2[1];
    }
#endif
    *result = sum;
    return QSW_STATUS_OK;
}

static int g_skip_norm_reduce = 0;

static int vec2_dot_op(int32_t dtype, int64_t len, void *out,
                       const void *a, const void *b, qsw_acc alpha,
                       qsw_acc *norm2)
{
    QswVec2DotArgs v;
    qsw_acc partials[QSW_SLAVE_COUNT];
    qsw_acc sum = qc_make(0.0, 0.0);
    int i;
    if (len <= 0 || out == 0 || a == 0 || b == 0 || norm2 == 0) {
        return QSW_STATUS_INVALID;
    }
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        partials[i].re = 0.0;
        partials[i].im = 0.0;
    }
    memset(&v, 0, sizeof(v));
    v.dtype = dtype;
    v.len = len;
    v.a = a;
    v.b = b;
    v.out = out;
    v.alpha_re = alpha.re;
    v.alpha_im = alpha.im;
    v.partials = partials;
    if (athread_spawn(qsw_vec2_dot_slave, &v) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) sum.re += partials[i].re;
    sum.im = 0.0;
#ifdef QSW_WITH_MPI
    if (mpi_multi() && !g_skip_norm_reduce) {
        double in2[2], out2[2];
        in2[0] = sum.re;
        in2[1] = 0.0;
        if (q_mpi_allreduce(in2, out2, 2, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS) {
            return QSW_STATUS_INTERNAL;
        }
        sum.re = out2[0];
    }
#endif
    *norm2 = sum;
    return QSW_STATUS_OK;
}

static int dot2_op(int32_t dtype, int64_t len, const void *a, const void *b,
                   qsw_acc *ab, qsw_acc *aa)
{
    QswDot2Args d;
    qsw_acc p_ab[QSW_SLAVE_COUNT], p_aa[QSW_SLAVE_COUNT];
    qsw_acc s_ab = qc_make(0.0, 0.0), s_aa = qc_make(0.0, 0.0);
    int i;
    if (len <= 0 || a == 0 || b == 0 || ab == 0 || aa == 0) {
        return QSW_STATUS_INVALID;
    }
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        p_ab[i].re = p_ab[i].im = 0.0;
        p_aa[i].re = p_aa[i].im = 0.0;
    }
    memset(&d, 0, sizeof(d));
    d.dtype = dtype;
    d.len = len;
    d.a = a;
    d.b = b;
    d.partials_ab = p_ab;
    d.partials_aa = p_aa;
    if (athread_spawn(qsw_dot2_slave, &d) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        s_ab.re += p_ab[i].re;
        s_ab.im += p_ab[i].im;
        s_aa.re += p_aa[i].re;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        double in4[4], out4[4];
        in4[0] = s_ab.re; in4[1] = s_ab.im;
        in4[2] = s_aa.re; in4[3] = 0.0;
        if (q_mpi_allreduce(in4, out4, 4, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS) {
            return QSW_STATUS_INTERNAL;
        }
        s_ab.re = out4[0]; s_ab.im = out4[1]; s_aa.re = out4[2];
    }
#endif
    *ab = s_ab;
    *aa = s_aa;
    return QSW_STATUS_OK;
}


/* ------------------------ spatial-SoA c64 wrappers ------------------------ */
static int soa_vec_op(int32_t dtype, int64_t len, int32_t mode,
                      const void *a, const void *b, const void *c, void *out,
                      qsw_acc alpha, qsw_acc omega, qsw_acc beta)
{
    QswVecArgs v;
    if (len <= 0) return QSW_STATUS_INVALID;
    memset(&v, 0, sizeof(v));
    v.dtype = dtype; v.mode = mode; v.len = len;
    v.a = a; v.b = b; v.c = c; v.out = out;
    v.alpha_re = alpha.re; v.alpha_im = alpha.im;
    v.omega_re = omega.re; v.omega_im = omega.im;
    v.beta_re = beta.re; v.beta_im = beta.im;
    if (athread_spawn(qsw_soa_vec_slave, &v) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return QSW_STATUS_OK;
}
static int soa_dot_op(int32_t dtype, int64_t len, const void *a, const void *b,
                      qsw_acc *result)
{
    qsw_acc partials[QSW_SLAVE_COUNT];
    QswDotArgs d;
    int i;
    qsw_acc sum = qc_make(0.0, 0.0);
    if (len <= 0 || result == 0) return QSW_STATUS_INVALID;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        partials[i].re = 0.0; partials[i].im = 0.0;
    }
    memset(&d, 0, sizeof(d));
    d.dtype = dtype; d.len = len; d.a = a; d.b = b; d.partials = partials;
    if (athread_spawn(qsw_soa_dot_slave, &d) != 0) return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        sum.re += partials[i].re; sum.im += partials[i].im;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        double in2[2], out2[2];
        in2[0] = sum.re; in2[1] = sum.im;
        if (q_mpi_allreduce(in2, out2, 2, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        sum.re = out2[0]; sum.im = out2[1];
    }
#endif
    *result = sum;
    return QSW_STATUS_OK;
}
static int soa_vec2_dot_op(int32_t dtype, int64_t len, void *out,
                           const void *a, const void *b, qsw_acc alpha,
                           qsw_acc *norm2)
{
    QswVec2DotArgs v;
    qsw_acc partials[QSW_SLAVE_COUNT];
    qsw_acc sum = qc_make(0.0, 0.0);
    int i;
    if (len <= 0 || out == 0 || a == 0 || b == 0 || norm2 == 0)
        return QSW_STATUS_INVALID;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        partials[i].re = 0.0; partials[i].im = 0.0;
    }
    memset(&v, 0, sizeof(v));
    v.dtype = dtype; v.len = len; v.a = a; v.b = b; v.out = out;
    v.alpha_re = alpha.re; v.alpha_im = alpha.im; v.partials = partials;
    if (athread_spawn(qsw_soa_vec2_dot_slave, &v) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) sum.re += partials[i].re;
    sum.im = 0.0;
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        double in2[2], out2[2];
        in2[0] = sum.re; in2[1] = 0.0;
        if (q_mpi_allreduce(in2, out2, 2, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        sum.re = out2[0];
    }
#endif
    *norm2 = sum;
    return QSW_STATUS_OK;
}
static int soa_dot2_op(int32_t dtype, int64_t len, const void *a, const void *b,
                       qsw_acc *ab, qsw_acc *aa)
{
    QswDot2Args d;
    qsw_acc pab[QSW_SLAVE_COUNT], paa[QSW_SLAVE_COUNT];
    qsw_acc sab = qc_make(0.0, 0.0), saa = qc_make(0.0, 0.0);
    int i;
    if (len <= 0 || a == 0 || b == 0 || ab == 0 || aa == 0)
        return QSW_STATUS_INVALID;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        pab[i].re = pab[i].im = 0.0; paa[i].re = paa[i].im = 0.0;
    }
    memset(&d, 0, sizeof(d));
    d.dtype = dtype; d.len = len; d.a = a; d.b = b;
    d.partials_ab = pab; d.partials_aa = paa;
    if (athread_spawn(qsw_soa_dot2_slave, &d) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
        sab.re += pab[i].re; sab.im += pab[i].im; saa.re += paa[i].re;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        double in4[4], out4[4];
        in4[0] = sab.re; in4[1] = sab.im; in4[2] = saa.re; in4[3] = 0.0;
        if (q_mpi_allreduce(in4, out4, 4, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        sab.re = out4[0]; sab.im = out4[1]; saa.re = out4[2];
    }
#endif
    *ab = sab; *aa = saa;
    return QSW_STATUS_OK;
}

/* ------------------------ multi-RHS QswHostV8 wrappers ----------------------- */
static int spawn_v8_conv(int mode, int n_rhs, int64_t len,
                         const void *src[8], void *dst[8])
{
    QswV8ConvArgs c;
    int r;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 8) return QSW_STATUS_INVALID;
    memset(&c, 0, sizeof(c));
    c.mode = mode;
    c.n_rhs = n_rhs;
    c.len = len;
    for (r = 0; r < n_rhs; ++r) {
        c.src[r] = src ? src[r] : 0;
        c.dst[r] = dst ? dst[r] : 0;
    }
    if (mode == 0 && dst != 0) c.dst[0] = dst[0];
    if (mode == 1 && src != 0) c.src[0] = src[0];
    if (c.src[0] == 0 || c.dst[0] == 0) return QSW_STATUS_INVALID;
    if (athread_spawn(qsw_v8_conv_slave, &c) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return c.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int v8_vec_op(int64_t len, int32_t mode,
                     const void *a, const void *b, const void *c, void *out,
                     const qsw_acc *alpha, const qsw_acc *omega,
                     const qsw_acc *beta)
{
    QswVecBatchArgs v;
    int r;
    if (len <= 0) return QSW_STATUS_INVALID;
    memset(&v, 0, sizeof(v));
    v.dtype = QSW_LAT_C64;
    v.mode = mode;
    v.n_rhs = 8;
    v.len = len;
    v.stride = len;
    v.a = a; v.b = b; v.c = c; v.out = out;
    v.simd_v8 = 1;
    for (r = 0; r < 8; ++r) {
        if (alpha) { v.alpha_re[r] = alpha[r].re; v.alpha_im[r] = alpha[r].im; }
        if (omega) { v.omega_re[r] = omega[r].re; v.omega_im[r] = omega[r].im; }
        if (beta) { v.beta_re[r] = beta[r].re; v.beta_im[r] = beta[r].im; }
    }
    {
        int prof = host_clover_prof_on();
        double tp0 = prof ? host_prof_now() : 0.0;
        if (athread_spawn(qsw_v8_vec_slave, &v) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (prof) g_v8vec_s += host_prof_now() - tp0;
    }
    return QSW_STATUS_OK;
}
static int v8_dot_op(int64_t len, const void *a, const void *b, qsw_acc *out8)
{
    QswDotBatchArgs d;
    qsw_acc parts[8 * QSW_SLAVE_COUNT];
    double in[16], red[16];
    int r, i;
    if (len <= 0 || a == 0 || b == 0 || out8 == 0)
        return QSW_STATUS_INVALID;
    memset(&d, 0, sizeof(d));
    d.dtype = QSW_LAT_C64; d.n_rhs = 8; d.len = len;
    d.a = a; d.b = b; d.partials = parts; d.simd_v8 = 1;
    if (athread_spawn(qsw_v8_dot_slave, &d) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (r = 0; r < 8; ++r) {
        qsw_acc sum = qc_make(0.0, 0.0);
        for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
            sum.re += parts[r * QSW_SLAVE_COUNT + i].re;
            sum.im += parts[r * QSW_SLAVE_COUNT + i].im;
        }
        out8[r] = sum;
        in[2 * r] = sum.re; in[2 * r + 1] = sum.im;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        if (q_mpi_allreduce(in, red, 16, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        for (r = 0; r < 8; ++r) out8[r] = qc_make(red[2 * r], red[2 * r + 1]);
    }
#endif
    return QSW_STATUS_OK;
}
static int v8_vec2_dot_op(int64_t len, void *out, const void *a, const void *b,
                          const qsw_acc *alpha, double *norm2_8)
{
    QswVec2DotBatchArgs v;
    qsw_acc parts[8 * QSW_SLAVE_COUNT];
    double in[8], red[8];
    int r, i;
    if (len <= 0 || out == 0 || a == 0 || b == 0 || norm2_8 == 0)
        return QSW_STATUS_INVALID;
    memset(&v, 0, sizeof(v));
    v.dtype = QSW_LAT_C64; v.n_rhs = 8; v.len = len;
    v.a = a; v.b = b; v.out = out; v.stride_out = len;
    v.partials = parts; v.simd_v8 = 1;
    for (r = 0; r < 8; ++r) {
        v.alpha_re[r] = alpha ? alpha[r].re : 0.0;
        v.alpha_im[r] = alpha ? alpha[r].im : 0.0;
    }
    if (athread_spawn(qsw_v8_vec2_dot_slave, &v) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (r = 0; r < 8; ++r) {
        double sum = 0.0;
        for (i = 0; i < QSW_SLAVE_COUNT; ++i)
            sum += parts[r * QSW_SLAVE_COUNT + i].re;
        norm2_8[r] = sum; in[r] = sum;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        if (q_mpi_allreduce(in, red, 8, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        for (r = 0; r < 8; ++r) norm2_8[r] = red[r];
    }
#endif
    return QSW_STATUS_OK;
}
static int v8_dot2_op(int64_t len, const void *a, const void *b,
                      qsw_acc *ab8, qsw_acc *aa8)
{
    QswDot2BatchArgs d;
    qsw_acc pab[8 * QSW_SLAVE_COUNT], paa[8 * QSW_SLAVE_COUNT];
    double in[32], red[32];
    int r, i;
    if (len <= 0 || a == 0 || b == 0 || ab8 == 0 || aa8 == 0)
        return QSW_STATUS_INVALID;
    memset(&d, 0, sizeof(d));
    d.dtype = QSW_LAT_C64; d.n_rhs = 8; d.len = len;
    d.a = a; d.b = b; d.partials_ab = pab; d.partials_aa = paa;
    d.simd_v8 = 1;
    if (athread_spawn(qsw_v8_dot2_slave, &d) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (r = 0; r < 8; ++r) {
        qsw_acc sab = qc_make(0.0, 0.0), saa = qc_make(0.0, 0.0);
        for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
            sab.re += pab[r * QSW_SLAVE_COUNT + i].re;
            sab.im += pab[r * QSW_SLAVE_COUNT + i].im;
            saa.re += paa[r * QSW_SLAVE_COUNT + i].re;
        }
        ab8[r] = sab; aa8[r] = saa;
        in[4 * r] = sab.re; in[4 * r + 1] = sab.im;
        in[4 * r + 2] = saa.re; in[4 * r + 3] = 0.0;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        if (q_mpi_allreduce(in, red, 32, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        for (r = 0; r < 8; ++r) {
            ab8[r] = qc_make(red[4 * r], red[4 * r + 1]);
            aa8[r] = qc_make(red[4 * r + 2], 0.0);
        }
    }
#endif
    return QSW_STATUS_OK;
}

static int v8_mr_update_op(int64_t len, void *x, void *r, const void *v,
                           const qsw_acc *alphas)
{
    QswV8MrArgs m;
    int rr;
    if (len <= 0 || x == 0 || r == 0 || v == 0 || alphas == 0)
        return QSW_STATUS_INVALID;
    memset(&m, 0, sizeof(m));
    m.len = len;
    m.x = x; m.r = r; m.v = v;
    m.x_out = x; m.r_out = r;
    for (rr = 0; rr < 8; ++rr) {
        m.alpha_re[rr] = alphas[rr].re;
        m.alpha_im[rr] = alphas[rr].im;
    }
    {
        int prof = host_clover_prof_on();
        double tp0 = prof ? host_prof_now() : 0.0;
        if (athread_spawn(qsw_v8_mr_update_slave, &m) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (prof) g_v8mr_s += host_prof_now() - tp0;
    }
    return QSW_STATUS_OK;
}

/* ------------------------- multi-RHS batch helpers ------------------------ */
static int vec_batch_op(int32_t dtype, int n_rhs, int64_t len, int64_t stride,
                        int32_t mode, const void *a, const void *b,
                        const void *c, void *out,
                        const qsw_acc *alpha, const qsw_acc *omega,
                        const qsw_acc *beta)
{
    QswVecBatchArgs v;
    int r;
    if (len <= 0 || stride < len || n_rhs <= 0 || n_rhs > 16)
        return QSW_STATUS_INVALID;
    memset(&v, 0, sizeof(v));
    v.dtype = dtype;
    v.mode = mode;
    v.n_rhs = n_rhs;
    v.len = len;
    v.stride = stride;
    v.a = a; v.b = b; v.c = c; v.out = out;
    for (r = 0; r < n_rhs; ++r) {
        if (alpha) {
            v.alpha_re[r] = alpha[r].re; v.alpha_im[r] = alpha[r].im;
        }
        if (omega) {
            v.omega_re[r] = omega[r].re; v.omega_im[r] = omega[r].im;
        }
        if (beta) {
            v.beta_re[r] = beta[r].re; v.beta_im[r] = beta[r].im;
        }
    }
    if (athread_spawn(qsw_vec_batch_slave, &v) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return QSW_STATUS_OK;
}

static int dot_batch_op(int32_t dtype, int n_rhs, int64_t len,
                        int64_t stride_a, int64_t stride_b,
                        const void *a, const void *b, qsw_acc *out)
{
    QswDotBatchArgs d;
    qsw_acc parts[16 * QSW_SLAVE_COUNT];
    double in[32], red[32];
    int r, i;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 16 ||
        stride_a < len || stride_b < len || out == 0)
        return QSW_STATUS_INVALID;
    memset(&d, 0, sizeof(d));
    d.dtype = dtype; d.n_rhs = n_rhs; d.len = len;
    d.stride_a = stride_a; d.stride_b = stride_b;
    d.a = a; d.b = b; d.partials = parts;
    for (i = 0; i < 16 * QSW_SLAVE_COUNT; ++i) {
        parts[i].re = 0.0; parts[i].im = 0.0;
    }
    if (athread_spawn(qsw_dot_batch_slave, &d) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (r = 0; r < n_rhs; ++r) {
        qsw_acc sum = qc_make(0.0, 0.0);
        for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
            sum.re += parts[r * QSW_SLAVE_COUNT + i].re;
            sum.im += parts[r * QSW_SLAVE_COUNT + i].im;
        }
        out[r] = sum;
        in[2 * r] = sum.re; in[2 * r + 1] = sum.im;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        if (q_mpi_allreduce(in, red, 2 * n_rhs, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        for (r = 0; r < n_rhs; ++r)
            out[r] = qc_make(red[2 * r], red[2 * r + 1]);
    }
#endif
    return QSW_STATUS_OK;
}

static int vec2_dot_batch_op(int32_t dtype, int n_rhs, int64_t len,
                             int64_t stride_a, int64_t stride_b,
                             const void *a, const void *b,
                             const qsw_acc *alpha, void *out,
                             int64_t stride_out, double *norm2)
{
    QswVec2DotBatchArgs v;
    qsw_acc parts[16 * QSW_SLAVE_COUNT];
    double in[16], red[16];
    int r, i;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 16 ||
        stride_a < len || stride_b < len || stride_out < len ||
        out == 0 || norm2 == 0)
        return QSW_STATUS_INVALID;
    memset(&v, 0, sizeof(v));
    v.dtype = dtype; v.n_rhs = n_rhs; v.len = len;
    v.stride_a = stride_a; v.stride_b = stride_b; v.stride_out = stride_out;
    v.a = a; v.b = b; v.out = out; v.partials = parts;
    for (r = 0; r < n_rhs; ++r) {
        v.alpha_re[r] = alpha[r].re; v.alpha_im[r] = alpha[r].im;
    }
    for (i = 0; i < 16 * QSW_SLAVE_COUNT; ++i) {
        parts[i].re = 0.0; parts[i].im = 0.0;
    }
    if (athread_spawn(qsw_vec2_dot_batch_slave, &v) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (r = 0; r < n_rhs; ++r) {
        double sum = 0.0;
        for (i = 0; i < QSW_SLAVE_COUNT; ++i)
            sum += parts[r * QSW_SLAVE_COUNT + i].re;
        norm2[r] = sum;
        in[r] = sum;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        if (q_mpi_allreduce(in, red, n_rhs, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        for (r = 0; r < n_rhs; ++r) norm2[r] = red[r];
    }
#endif
    return QSW_STATUS_OK;
}

static int dot2_batch_op(int32_t dtype, int n_rhs, int64_t len,
                         int64_t stride_a, int64_t stride_b,
                         const void *a, const void *b,
                         qsw_acc *ab, qsw_acc *aa)
{
    QswDot2BatchArgs d;
    qsw_acc pab[16 * QSW_SLAVE_COUNT], paa[16 * QSW_SLAVE_COUNT];
    double in[64], red[64];
    int r, i;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 16 ||
        stride_a < len || stride_b < len || ab == 0 || aa == 0)
        return QSW_STATUS_INVALID;
    memset(&d, 0, sizeof(d));
    d.dtype = dtype; d.n_rhs = n_rhs; d.len = len;
    d.stride_a = stride_a; d.stride_b = stride_b; d.a = a; d.b = b;
    d.partials_ab = pab; d.partials_aa = paa;
    for (i = 0; i < 16 * QSW_SLAVE_COUNT; ++i) {
        pab[i].re = pab[i].im = 0.0;
        paa[i].re = paa[i].im = 0.0;
    }
    if (athread_spawn(qsw_dot2_batch_slave, &d) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    for (r = 0; r < n_rhs; ++r) {
        qsw_acc sab = qc_make(0.0, 0.0), saa = qc_make(0.0, 0.0);
        for (i = 0; i < QSW_SLAVE_COUNT; ++i) {
            sab.re += pab[r * QSW_SLAVE_COUNT + i].re;
            sab.im += pab[r * QSW_SLAVE_COUNT + i].im;
            saa.re += paa[r * QSW_SLAVE_COUNT + i].re;
        }
        ab[r] = sab; aa[r] = saa;
        in[4 * r] = sab.re; in[4 * r + 1] = sab.im;
        in[4 * r + 2] = saa.re; in[4 * r + 3] = 0.0;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        if (q_mpi_allreduce(in, red, 4 * n_rhs, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
        for (r = 0; r < n_rhs; ++r) {
            ab[r] = qc_make(red[4 * r], red[4 * r + 1]);
            aa[r] = qc_make(red[4 * r + 2], 0.0);
        }
    }
#endif
    return QSW_STATUS_OK;
}

/* Apply the odd-even Schur complement S or its adjoint S^dagger to one
 * compact parity vector:
 *   S      : out = in - kappa^2 * H_oe H_eo in
 *   S^dag  : out = in - kappa^2 * H_eo^dag H_oe^dag in
 * The two intermediate dslash products use tmp_even and tmp_odd (each one
 * compact parity vector); input and output may alias. */
static int schur_apply(const QswBase *b, const void *in, void *out,
                       int32_t dagger, void *tmp_even, void *tmp_odd)
{
    int32_t dtype = b->dtype;
    int64_t len = b->half_sites * 12;
    qsw_acc alpha;
    int status;
    status = spawn_dslash(b, 0, dagger, tmp_even, in);
    if (status != QSW_STATUS_OK) return status;
    status = spawn_dslash(b, 1, dagger, tmp_odd, tmp_even);
    if (status != QSW_STATUS_OK) return status;
    alpha = qc_make(-(b->kappa * b->kappa), 0.0);
    return vec_add_scaled(dtype, len, out, in, tmp_odd, alpha);
}

/* ------------------------------- ABI entries ----------------------------- */

QSW_API int applyInitQsw(long long set_ptrs, long long params, long long argv)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    const void *a = (const void *)(intptr_t)argv;
    int dims[4];
    int64_t half_sites;
    int phase[4];
    double mass, atol, csw, sigma;
    int status;
    int slot;
    if (s == 0) {
        fprintf(stderr, "PYQSW::SET:\n set_ptrs pointer is null\n");
        return QSW_STATUS_INVALID;
    }
    if (p == 0) {
        fprintf(stderr, "PYQSW::SET:\n params pointer is null\n");
        return QSW_STATUS_INVALID;
    }
    slot = ordinary_slot_or_report(p);
    if (slot < 0) return QSW_STATUS_INVALID;
    if (p[QSW_SET_PLAN] == -2) {
        status = validate_laplacian_params(p, dims, &half_sites);
        if (status != QSW_STATUS_OK) return status;
    } else {
        status = validate_geometry(p, dims, &half_sites);
        if (status != QSW_STATUS_OK) return status;
    }
    {
        QswBase pb;
        memset(&pb, 0, sizeof(pb));
        status = prepare_distribution(p, &pb);
        if (status != QSW_STATUS_OK) return status;
        if (p[QSW_SET_PLAN] == -2 &&
            (pb.grid[3] != 1 || pb.coord[3] != 0)) {
            return QSW_STATUS_UNSUPPORTED;
        }
    }
    if (argv == 0) return QSW_STATUS_INVALID;
    if (!decode_boundary_phase(s, phase)) return QSW_STATUS_INVALID;
    if (!read_argv(a, p[QSW_DATA_TYPE], &mass, &atol, &csw, &sigma)) {
        return QSW_STATUS_INVALID;
    }
    if (!isfinite(mass) || !isfinite(atol) || !isfinite(csw) ||
        !isfinite(sigma)) {
        return QSW_STATUS_INVALID;
    }
    memset(&g_sets[slot], 0, sizeof(g_sets[slot]));
    g_sets[slot].valid = 1;
    g_sets[slot].dtype = p[QSW_DATA_TYPE];
    g_sets[slot].parity = p[QSW_PARITY];
    g_sets[slot].plan = p[QSW_SET_PLAN];
    g_sets[slot].max_iter = p[QSW_MAX_ITER];
    g_sets[slot].dims[0] = dims[0];
    g_sets[slot].dims[1] = dims[1];
    g_sets[slot].dims[2] = dims[2];
    g_sets[slot].dims[3] = dims[3];
    g_sets[slot].half_sites = half_sites;
    g_sets[slot].mass = mass;
    g_sets[slot].atol = atol;
    g_sets[slot].csw = csw;
    g_sets[slot].sigma = sigma;
    for (int li = 0; li < 4; ++li) {
        double lv;
        if (p[QSW_DATA_TYPE] == QSW_LAT_C64) lv = ((const float *)a)[3 + li];
        else lv = ((const double *)a)[3 + li];
        g_sets[slot].level_atol[li] =
            (isfinite(lv) && lv > 0.0 && lv < 1.0) ? lv : 0.0;
    }
    g_sets[slot].phase[0] = phase[0];
    g_sets[slot].phase[1] = phase[1];
    g_sets[slot].phase[2] = phase[2];
    g_sets[slot].phase[3] = phase[3];
    g_iterations[slot] = 0;
    g_true_rel[slot] = 0.0;
    return QSW_STATUS_OK;
}

QSW_API int applyEndQsw(long long set_ptrs, long long params)
{
    if (set_ptrs == 0) {
        fprintf(stderr, "PYQSW::SET:\n set_ptrs pointer is null\n");
        return QSW_STATUS_INVALID;
    }
    if (params == 0) {
        fprintf(stderr, "PYQSW::SET:\n params pointer is null\n");
        return QSW_STATUS_INVALID;
    }
    /* Keep g_iterations readable until the next solve; the state slot is
     * invalidated so stale operations fail closed. */
    {
        const int32_t *p = (const int32_t *)(intptr_t)params;
        int slot = ordinary_slot_or_report(p);
        if (slot < 0) return QSW_STATUS_INVALID;
        g_sets[slot].valid = 0;
    }
    return QSW_STATUS_OK;
}

QSW_API int applyWilsonDslashQsw(long long fermion_out, long long fermion_in,
                                 long long gauge, long long set_ptrs,
                                 long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int dims[4];
    int64_t half_sites;
    int phase[4];
    int dag;
    QswBase b;
    int status;
    status = validate_geometry(p, dims, &half_sites);
    if (status != QSW_STATUS_OK) return status;
    if (p[QSW_SET_PLAN] != 0 && p[QSW_SET_PLAN] != 1) {
        return QSW_STATUS_UNSUPPORTED;
    }
    if (fermion_out == 0 || fermion_in == 0 || gauge == 0) {
        return QSW_STATUS_INVALID;
    }
    if (!decode_boundary_phase((const int64_t *)(intptr_t)set_ptrs, phase)) {
        return QSW_STATUS_INVALID;
    }
    dag = p[QSW_DAGGER];
    if (dag != 0 && dag != 1) return QSW_STATUS_INVALID;
    b.dtype = p[QSW_DATA_TYPE];
    b.dims[0] = dims[0];
    b.dims[1] = dims[1];
    b.dims[2] = dims[2];
    b.dims[3] = dims[3];
    b.phase[0] = phase[0];
    b.phase[1] = phase[1];
    b.phase[2] = phase[2];
    b.phase[3] = phase[3];
    b.half_sites = half_sites;
    b.gauge = (const void *)(intptr_t)gauge;
    b.kappa = 0.0;
    status = prepare_distribution(p, &b);
    if (status != QSW_STATUS_OK) return status;
    return spawn_dslash(&b, p[QSW_PARITY], dag,
                        (void *)(intptr_t)fermion_out,
                        (const void *)(intptr_t)fermion_in);
}

QSW_API int testWilsonDslashQsw(long long fermion_out, long long fermion_in,
                                long long gauge, long long set_ptrs,
                                long long params)
{
    return applyWilsonDslashQsw(fermion_out, fermion_in, gauge, set_ptrs,
                                params);
}

/* Resolve common solver controls from params/set_ptrs + applyInit state. */
static int resolve_solver(const int32_t *p, const int64_t *s, QswBase *b,
                          int *max_iter, double *atol, int *slot_out)
{
    int dims[4];
    int64_t half_sites;
    int phase[4];
    int slot;
    double mass, atol_v, csw, denom;
    int status;
    slot = slot_index(p);
    if (slot < 0) return QSW_STATUS_INVALID;
    if (!g_sets[slot].valid) return QSW_STATUS_INVALID;
    status = validate_geometry(p, dims, &half_sites);
    if (status != QSW_STATUS_OK) return status;
    if (p[QSW_SET_PLAN] != 0 && p[QSW_SET_PLAN] != 1 &&
        p[QSW_SET_PLAN] != 2) {
        return QSW_STATUS_UNSUPPORTED;
    }
    if (!decode_boundary_phase(s, phase)) return QSW_STATUS_INVALID;
    mass = g_sets[slot].mass;
    atol_v = g_sets[slot].atol;
    csw = g_sets[slot].csw;
    (void)csw;
    if (!isfinite(mass) || !isfinite(atol_v) || atol_v <= 0.0) {
        return QSW_STATUS_INVALID;
    }
    denom = 2.0 * mass + 8.0;
    if (denom == 0.0) return QSW_STATUS_INVALID;
    if (p[QSW_MAX_ITER] <= 0) return QSW_STATUS_INVALID;
    b->dtype = p[QSW_DATA_TYPE];
    b->dims[0] = dims[0];
    b->dims[1] = dims[1];
    b->dims[2] = dims[2];
    b->dims[3] = dims[3];
    b->phase[0] = phase[0];
    b->phase[1] = phase[1];
    b->phase[2] = phase[2];
    b->phase[3] = phase[3];
    b->half_sites = half_sites;
    b->gauge = 0;
    b->kappa = 1.0 / denom;
    status = prepare_distribution(p, b);
    if (status != QSW_STATUS_OK) return status;
    *max_iter = p[QSW_MAX_ITER];
    *atol = atol_v;
    if (slot_out != 0) *slot_out = slot;
    return QSW_STATUS_OK;
}

static int solve_wilson_bistabcg(long long fermion_out, long long fermion_in,
                                 long long gauge, long long set_ptrs,
                                 long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int max_iter, slot;
    double atol;
    int32_t dtype;
    int64_t len;
    size_t csize, vec_bytes;
    void *mem = 0;
    char *base;
    void *x_o, *r, *r_tilde, *pvec, *v, *sv, *tv, *b__o, *tmp_a, *tmp_b;
    void *b_e, *b_o, *out_e, *out_o;
    qsw_acc zero = qc_make(0.0, 0.0);
    qsw_acc one = qc_make(1.0, 0.0);
    qsw_acc kappa_c;
    qsw_acc rho_prev = qc_make(1.0, 0.0);
    qsw_acc rho = qc_make(0.0, 0.0);
    qsw_acc alpha_s = qc_make(1.0, 0.0);
    qsw_acc omega_s = qc_make(1.0, 0.0);
    qsw_acc norm2 = zero;
    double atol2;
    int iter, iterations = 0;
    int status = QSW_STATUS_OK;

    if (params == 0 || gauge == 0 || fermion_out == 0 || fermion_in == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_solver(p, s, &b, &max_iter, &atol, &slot);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    len = b.half_sites * 12;
    if (len <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)len > (uint64_t)SIZE_MAX / (uint64_t)csize) {
        return QSW_STATUS_MEMORY;
    }
    vec_bytes = (size_t)len * csize;
    if (vec_bytes > SIZE_MAX / 12) return QSW_STATUS_MEMORY;
    mem = malloc(vec_bytes * 12);
    if (mem == 0) return QSW_STATUS_MEMORY;
    base = (char *)mem;
    x_o = base + 0 * vec_bytes;
    r = base + 1 * vec_bytes;
    r_tilde = base + 2 * vec_bytes;
    pvec = base + 3 * vec_bytes;
    v = base + 4 * vec_bytes;
    sv = base + 5 * vec_bytes;
    tv = base + 6 * vec_bytes;
    b__o = base + 7 * vec_bytes;
    tmp_a = base + 8 * vec_bytes;
    tmp_b = base + 9 * vec_bytes;
    b_e = (void *)(intptr_t)fermion_in;
    b_o = (char *)b_e + vec_bytes;
    out_e = (void *)(intptr_t)fermion_out;
    out_o = (char *)out_e + vec_bytes;
    atol2 = atol * atol;

    /* b__o = b_o + kappa * H_oe b_e (target odd reads source even b_e). */
    status = vec_copy(dtype, len, b__o, b_o);
    if (status != QSW_STATUS_OK) goto done;
    status = spawn_dslash(&b, 1, 0, tmp_a, b_e);
    if (status != QSW_STATUS_OK) goto done;
    kappa_c = qc_make(b.kappa, 0.0);
    status = vec_add_scaled(dtype, len, b__o, b__o, tmp_a, kappa_c);
    if (status != QSW_STATUS_OK) goto done;

    status = vec_zero(dtype, len, x_o);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len, r, b__o);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len, r_tilde, r);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_zero(dtype, len, pvec);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_zero(dtype, len, v);
    if (status != QSW_STATUS_OK) goto done;

    for (iter = 0; iter < max_iter; ++iter) {
        qsw_acc beta = zero;
        qsw_acc denom, t_alpha, ts, tt;
        qsw_acc neg_alpha, neg_omega;
        status = dot_op(dtype, len, r_tilde, r, &rho);
        if (status != QSW_STATUS_OK) goto done;
        if (iter == 0) {
            beta = zero;
            /* p = r + beta*(p - omega*v); p/v are zero so p = r */
            status = vec_op(dtype, len, 4, r, pvec, v, pvec,
                            zero, omega_s, beta);
        } else {
            qsw_acc rp = qc_div(rho, rho_prev);
            qsw_acc aw = qc_div(alpha_s, omega_s);
            beta = qc_mul(rp, aw);
            status = vec_op(dtype, len, 4, r, pvec, v, pvec,
                            zero, omega_s, beta);
        }
        if (status != QSW_STATUS_OK) goto done;
        rho_prev = rho;

        /* v = S p */
        status = schur_apply(&b, pvec, v, 0, tmp_a, tmp_b);
        if (status != QSW_STATUS_OK) goto done;
        status = dot_op(dtype, len, r_tilde, v, &denom);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_abs2(denom) == 0.0) break;
        alpha_s = qc_div(rho, denom);
        neg_alpha = qc_neg(alpha_s);

        /* s = r - alpha v */
        status = vec_add_scaled(dtype, len, sv, r, v, neg_alpha);
        if (status != QSW_STATUS_OK) goto done;
        /* t = S s */
        status = schur_apply(&b, sv, tv, 0, tmp_a, tmp_b);
        if (status != QSW_STATUS_OK) goto done;
        status = dot2_op(dtype, len, tv, sv, &ts, &tt);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_abs2(tt) == 0.0) break;
        omega_s = qc_div(ts, tt);
        neg_omega = qc_neg(omega_s);

        /* r = s - omega t */
        status = vec_add_scaled(dtype, len, r, sv, tv, neg_omega);
        if (status != QSW_STATUS_OK) goto done;
        /* x = x + alpha p + omega s */
        status = vec_op(dtype, len, 3, x_o, pvec, sv, x_o,
                        alpha_s, omega_s, zero);
        if (status != QSW_STATUS_OK) goto done;
        iterations = iter + 1;
        status = dot_op(dtype, len, r, r, &norm2);
        if (status != QSW_STATUS_OK) goto done;
        if (!qc_finite(norm2)) break;
        if (norm2.re <= atol2) break;
        if (qc_abs2(alpha_s) == 0.0 || qc_abs2(omega_s) == 0.0) break;
    }
    g_iterations[slot] = iterations;

    /* x_e = b_e + kappa H_eo x_o, x_o is already the odd solution. */
    status = spawn_dslash(&b, 0, 0, tmp_a, x_o);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_add_scaled(dtype, len, out_e, b_e, tmp_a, kappa_c);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len, out_o, x_o);
    if (status != QSW_STATUS_OK) goto done;

done:
    free(mem);
    return status;
}

static int solve_wilson_cg(long long fermion_out, long long fermion_in,
                           long long gauge, long long set_ptrs,
                           long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int max_iter, slot;
    double atol;
    int32_t dtype;
    int64_t len;
    size_t csize, vec_bytes;
    void *mem = 0;
    char *base;
    void *x_o, *r, *pvec, *v, *sp, *b__o, *b_cg, *tmp_a, *tmp_b;
    void *b_e, *b_o, *out_e, *out_o;
    qsw_acc zero = qc_make(0.0, 0.0);
    qsw_acc kappa_c;
    qsw_acc rho = zero;
    qsw_acc norm2 = zero;
    double atol2;
    int iter, iterations = 0;
    int status = QSW_STATUS_OK;

    if (params == 0 || gauge == 0 || fermion_out == 0 || fermion_in == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_solver(p, s, &b, &max_iter, &atol, &slot);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    len = b.half_sites * 12;
    if (len <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)len > (uint64_t)SIZE_MAX / (uint64_t)csize) {
        return QSW_STATUS_MEMORY;
    }
    vec_bytes = (size_t)len * csize;
    if (vec_bytes > SIZE_MAX / 10) return QSW_STATUS_MEMORY;
    mem = malloc(vec_bytes * 10);
    if (mem == 0) return QSW_STATUS_MEMORY;
    base = (char *)mem;
    x_o = base + 0 * vec_bytes;
    r = base + 1 * vec_bytes;
    pvec = base + 2 * vec_bytes;
    v = base + 3 * vec_bytes;
    sp = base + 4 * vec_bytes;
    b__o = base + 5 * vec_bytes;
    b_cg = base + 6 * vec_bytes;
    tmp_a = base + 7 * vec_bytes;
    tmp_b = base + 8 * vec_bytes;
    b_e = (void *)(intptr_t)fermion_in;
    b_o = (char *)b_e + vec_bytes;
    out_e = (void *)(intptr_t)fermion_out;
    out_o = (char *)out_e + vec_bytes;
    atol2 = atol * atol;
    kappa_c = qc_make(b.kappa, 0.0);

    /* b__o = b_o + kappa * H_oe b_e */
    status = vec_copy(dtype, len, b__o, b_o);
    if (status != QSW_STATUS_OK) goto done;
    status = spawn_dslash(&b, 1, 0, tmp_a, b_e);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_add_scaled(dtype, len, b__o, b__o, tmp_a, kappa_c);
    if (status != QSW_STATUS_OK) goto done;

    /* RHS for normal equations: b_cg = S^dagger b__o */
    status = schur_apply(&b, b__o, b_cg, 1, tmp_a, tmp_b);
    if (status != QSW_STATUS_OK) goto done;

    status = vec_zero(dtype, len, x_o);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len, r, b_cg);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len, pvec, r);
    if (status != QSW_STATUS_OK) goto done;
    status = dot_op(dtype, len, r, r, &rho);
    if (status != QSW_STATUS_OK) goto done;

    for (iter = 0; iter < max_iter; ++iter) {
        qsw_acc rho_prev = rho;
        qsw_acc pv, alpha_s, beta;
        qsw_acc neg_alpha, zero_s = zero;
        status = schur_apply(&b, pvec, sp, 0, tmp_a, tmp_b);
        if (status != QSW_STATUS_OK) goto done;
        status = schur_apply(&b, sp, v, 1, tmp_a, tmp_b);
        if (status != QSW_STATUS_OK) goto done;
        status = dot_op(dtype, len, pvec, v, &pv);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_abs2(pv) == 0.0) break;
        alpha_s = qc_div(rho, pv);
        neg_alpha = qc_neg(alpha_s);

        /* r = r - alpha v; x = x + alpha p */
        status = vec_add_scaled(dtype, len, r, r, v, neg_alpha);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_add_scaled(dtype, len, x_o, x_o, pvec, alpha_s);
        if (status != QSW_STATUS_OK) goto done;

        status = dot_op(dtype, len, r, r, &norm2);
        if (status != QSW_STATUS_OK) goto done;
        iterations = iter + 1;
        if (!qc_finite(norm2)) break;
        if (norm2.re <= atol2) {
            rho = norm2;
            break;
        }
        if (qc_abs2(rho_prev) == 0.0) break;
        beta = qc_div(norm2, rho_prev);
        /* p = r + beta p */
        status = vec_add_scaled(dtype, len, pvec, r, pvec, beta);
        if (status != QSW_STATUS_OK) goto done;
        rho = norm2;
        (void)zero_s;
    }
    g_iterations[slot] = iterations;

    status = spawn_dslash(&b, 0, 0, tmp_a, x_o);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_add_scaled(dtype, len, out_e, b_e, tmp_a, kappa_c);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len, out_o, x_o);
    if (status != QSW_STATUS_OK) goto done;

done:
    free(mem);
    return status;
}

QSW_API int applyWilsonBistabCgQsw(long long fermion_out, long long fermion_in,
                                   long long gauge, long long set_ptrs,
                                   long long params)
{
    return solve_wilson_bistabcg(fermion_out, fermion_in, gauge, set_ptrs,
                                 params);
}

QSW_API int applyWilsonCgQsw(long long fermion_out, long long fermion_in,
                             long long gauge, long long set_ptrs,
                             long long params)
{
    return solve_wilson_cg(fermion_out, fermion_in, gauge, set_ptrs, params);
}

static int schur_dslash_entry(long long fermion_out, long long fermion_in,
                              long long gauge, long long set_ptrs,
                              long long params, int32_t dagger)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int max_iter, slot;
    double atol;
    int32_t dtype;
    int64_t len;
    size_t csize, vec_bytes;
    void *mem = 0;
    char *base;
    void *tmp_a, *tmp_b;
    int status;

    if (params == 0 || gauge == 0 || fermion_out == 0 || fermion_in == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_solver(p, s, &b, &max_iter, &atol, &slot);
    (void)max_iter;
    (void)atol;
    (void)slot;
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    len = b.half_sites * 12;
    if (len <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)len > (uint64_t)SIZE_MAX / (uint64_t)csize) {
        return QSW_STATUS_MEMORY;
    }
    vec_bytes = (size_t)len * csize;
    if (vec_bytes > SIZE_MAX / 2) return QSW_STATUS_MEMORY;
    mem = malloc(vec_bytes * 2);
    if (mem == 0) return QSW_STATUS_MEMORY;
    base = (char *)mem;
    tmp_a = base;
    tmp_b = base + vec_bytes;
    status = schur_apply(&b, (const void *)(intptr_t)fermion_in,
                         (void *)(intptr_t)fermion_out, dagger, tmp_a, tmp_b);
    free(mem);
    return status;
}

QSW_API int applyWilsonBistabCgDslashQsw(long long fermion_out,
                                         long long fermion_in, long long gauge,
                                         long long set_ptrs, long long params)
{
    return schur_dslash_entry(fermion_out, fermion_in, gauge, set_ptrs,
                              params, 0);
}

QSW_API int applyWilsonCgDslashQsw(long long fermion_out, long long fermion_in,
                                   long long gauge, long long set_ptrs,
                                   long long params)
{
    /* Normal-equation CG companion: out = S^dagger S src. */
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int max_iter, slot;
    double atol;
    int32_t dtype;
    int64_t len;
    size_t csize, vec_bytes;
    void *mem = 0;
    char *base;
    void *sp, *tmp_a, *tmp_b;
    int status;

    if (params == 0 || gauge == 0 || fermion_out == 0 || fermion_in == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_solver(p, s, &b, &max_iter, &atol, &slot);
    (void)max_iter;
    (void)atol;
    (void)slot;
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    len = b.half_sites * 12;
    if (len <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)len > (uint64_t)SIZE_MAX / (uint64_t)csize) {
        return QSW_STATUS_MEMORY;
    }
    vec_bytes = (size_t)len * csize;
    if (vec_bytes > SIZE_MAX / 3) return QSW_STATUS_MEMORY;
    mem = malloc(vec_bytes * 3);
    if (mem == 0) return QSW_STATUS_MEMORY;
    base = (char *)mem;
    sp = base;
    tmp_a = base + vec_bytes;
    tmp_b = base + 2 * vec_bytes;
    status = schur_apply(&b, (const void *)(intptr_t)fermion_in, sp, 0,
                         tmp_a, tmp_b);
    if (status == QSW_STATUS_OK) {
        status = schur_apply(&b, sp, (void *)(intptr_t)fermion_out, 1,
                             tmp_a, tmp_b);
    }
    free(mem);
    return status;
}


#ifdef QSW_WITH_MPI

/* -------- Multi-rank gauge halo extension for Stout / Clover make --------
 *
 * The single-rank LDM/direct Stout and Clover kernels assume a local compact
 * gauge with periodic wrap and compute for every local site.  For a process
 * grid we build an extended compact gauge with a one-cell ghost shell in all
 * four full dimensions (X+2,Y+2,Z+2,T+2; Hte=T/2+1), fill the shell by a
 * 4-pass x/y/z/t sweep over MPI neighbors (node-local communicator for
 * same-node peers, MPI_COMM_WORLD across nodes), then run the same kernel on
 * the extended lattice and extract the interior.  One ghost cell suffices
 * because every Stout/Clover staple lookup is within Chebyshev distance 1.
 */
static inline void halo_copy_cplx(unsigned char *dst,
                                  const unsigned char *src, int csize)
{
    if (csize == 16) {
        uint64_t a0, a1;
        memcpy(&a0, src, 8);
        memcpy(&a1, src + 8, 8);
        memcpy(dst, &a0, 8);
        memcpy(dst + 8, &a1, 8);
    } else {
        uint64_t a0;
        memcpy(&a0, src, 8);
        memcpy(dst, &a0, 8);
    }
}

static void halo_slice_ranges(const QswBase *b, int axis, int ranges[4][2])
{
    int a;
    for (a = 0; a < 4; ++a) {
        if (a == axis) {
            ranges[a][0] = ranges[a][1] = 0;
        } else if (a < axis) {
            ranges[a][0] = 0;
            ranges[a][1] = b->dims[a] + 2;
        } else {
            ranges[a][0] = 1;
            ranges[a][1] = b->dims[a] + 1;
        }
    }
}

static void halo_pack_slice(const unsigned char *full, const int de[4],
                            int axis, int sd, const int ranges[4][2],
                            unsigned char *out, size_t block)
{
    int other[3];
    int k = 0, a;
    size_t idx = 0;
    int i0, i1, i2;
    for (a = 0; a < 4; ++a) if (a != axis) other[k++] = a;
    for (i0 = ranges[other[0]][0]; i0 < ranges[other[0]][1]; ++i0) {
        for (i1 = ranges[other[1]][0]; i1 < ranges[other[1]][1]; ++i1) {
            for (i2 = ranges[other[2]][0]; i2 < ranges[other[2]][1]; ++i2) {
                int c[4];
                int64_t site;
                c[other[0]] = i0;
                c[other[1]] = i1;
                c[other[2]] = i2;
                c[axis] = sd;
                site = (((int64_t)c[0] * de[1] + c[1]) * de[2] + c[2]) *
                       de[3] + c[3];
                memcpy(out + idx * block, full + (size_t)site * block, block);
                ++idx;
            }
        }
    }
}

static void halo_unpack_slice(unsigned char *full, const int de[4],
                              int axis, int sd, const int ranges[4][2],
                              const unsigned char *in, size_t block)
{
    int other[3];
    int k = 0, a;
    size_t idx = 0;
    int i0, i1, i2;
    for (a = 0; a < 4; ++a) if (a != axis) other[k++] = a;
    for (i0 = ranges[other[0]][0]; i0 < ranges[other[0]][1]; ++i0) {
        for (i1 = ranges[other[1]][0]; i1 < ranges[other[1]][1]; ++i1) {
            for (i2 = ranges[other[2]][0]; i2 < ranges[other[2]][1]; ++i2) {
                int c[4];
                int64_t site;
                c[other[0]] = i0;
                c[other[1]] = i1;
                c[other[2]] = i2;
                c[axis] = sd;
                site = (((int64_t)c[0] * de[1] + c[1]) * de[2] + c[2]) *
                       de[3] + c[3];
                memcpy(full + (size_t)site * block, in + idx * block, block);
                ++idx;
            }
        }
    }
}

static int build_halo_gauge(const QswBase *b, const void *gauge_in,
                            void **gauge_ext_out)
{
    const int X = b->dims[0], Y = b->dims[1];
    const int Z = b->dims[2], T = b->dims[3];
    const int Xe = X + 2, Ye = Y + 2, Ze = Z + 2, Te = T + 2;
    const int Ht = T / 2, Hte = Te / 2;
    const int csize = (b->dtype == QSW_LAT_C128) ? 16 : 8;
    const size_t block = (size_t)36 * csize;
    const int de[4] = {Xe, Ye, Ze, Te};
    int64_t ext_sites, ext_hs;
    unsigned char *full = 0;
    unsigned char *gext = 0;
    int x, y, z, p, t2, comp;
    const unsigned char *gin = (const unsigned char *)gauge_in;
    if (!mul_checked(Xe, Ye, &ext_sites) ||
        !mul_checked(ext_sites, Ze, &ext_sites) ||
        !mul_checked(ext_sites, Te, &ext_sites) ||
        !mul_checked(Xe, Ye, &ext_hs) ||
        !mul_checked(ext_hs, Ze, &ext_hs) ||
        !mul_checked(ext_hs, Hte, &ext_hs)) {
        return QSW_STATUS_MEMORY;
    }
    if ((uint64_t)ext_sites > (uint64_t)SIZE_MAX / block ||
        (uint64_t)ext_hs > (uint64_t)SIZE_MAX / ((size_t)72 * csize)) {
        return QSW_STATUS_MEMORY;
    }
    full = (unsigned char *)malloc((size_t)ext_sites * block);
    gext = (unsigned char *)malloc((size_t)ext_hs * 72 * csize);
    if (full == 0 || gext == 0) {
        free(full);
        free(gext);
        return QSW_STATUS_MEMORY;
    }
    /* Fill interior from local compact gauge [2,3,3,4,X,Y,Z,Ht]. */
    for (p = 0; p < 2; ++p) {
        for (x = 0; x < X; ++x) {
            for (y = 0; y < Y; ++y) {
                for (z = 0; z < Z; ++z) {
                    for (t2 = 0; t2 < Ht; ++t2) {
                        int t = 2 * t2 + (((x + y + z) & 1) ^ p);
                        int xe = x + 1, ye = y + 1, ze = z + 1, te = t + 1;
                        int64_t site_in = ((int64_t)((x * Y + y) * Z + z)) * Ht + t2;
                        int64_t site_ext = (((int64_t)xe * Ye + ye) * Ze + ze) * Te + te;
                        const unsigned char *src =
                            gin + ((int64_t)(p * 36) * b->half_sites +
                                   site_in) * csize;
                        unsigned char *dst = full + (size_t)site_ext * block;
                        for (comp = 0; comp < 36; ++comp) {
                            halo_copy_cplx(dst + (size_t)comp * csize,
                                   src + (int64_t)comp * b->half_sites * csize,
                                   csize);
                        }
                    }
                }
            }
        }
    }
    /* Halo sweep along x, y, z, t. */
    {
        int d;
        for (d = 0; d < 4; ++d) {
            int ranges[4][2];
            int Ld = b->dims[d];
            int64_t count = 1;
            int a;
            size_t slice_bytes;
            unsigned char *send_lo, *send_hi, *recv_lo, *recv_hi;
            halo_slice_ranges(b, d, ranges);
            for (a = 0; a < 4; ++a) {
                if (a == d) continue;
                if (!mul_checked(count, ranges[a][1] - ranges[a][0], &count)) {
                    free(full); free(gext);
                    return QSW_STATUS_MEMORY;
                }
            }
            if ((uint64_t)count > (uint64_t)SIZE_MAX / block) {
                free(full); free(gext);
                return QSW_STATUS_MEMORY;
            }
            slice_bytes = (size_t)count * block;
            if (slice_bytes > (size_t)INT_MAX) {
                free(full); free(gext);
                return QSW_STATUS_MEMORY;
            }
            send_lo = (unsigned char *)malloc(slice_bytes);
            send_hi = (unsigned char *)malloc(slice_bytes);
            recv_lo = (unsigned char *)malloc(slice_bytes);
            recv_hi = (unsigned char *)malloc(slice_bytes);
            if (!send_lo || !send_hi || !recv_lo || !recv_hi) {
                free(send_lo); free(send_hi); free(recv_lo); free(recv_hi);
                free(full); free(gext);
                return QSW_STATUS_MEMORY;
            }
            halo_pack_slice(full, de, d, 1, ranges, send_lo, block);
            halo_pack_slice(full, de, d, Ld, ranges, send_hi, block);
            if (b->grid[d] == 1) {
                halo_unpack_slice(full, de, d, 0, ranges, send_hi, block);
                halo_unpack_slice(full, de, d, Ld + 1, ranges, send_lo, block);
            } else {
                int cp[4], cn[4], rp, rn, pr, nr;
                MPI_Comm pc, nc;
                MPI_Request reqs[4];
                int nreq = 0;
                int flag = 0;
                for (a = 0; a < 4; ++a) {
                    cp[a] = b->coord[a];
                    cn[a] = b->coord[a];
                }
                cp[d] = (b->coord[d] - 1 + b->grid[d]) % b->grid[d];
                cn[d] = (b->coord[d] + 1) % b->grid[d];
                rp = linear_rank(cp, b->grid);
                rn = linear_rank(cn, b->grid);
                qsw_comm_for_rank(rp, &pr, &pc);
                qsw_comm_for_rank(rn, &nr, &nc);
                if (q_mpi_irecv(recv_lo, (int)slice_bytes, MPI_BYTE, pr,
                                300 + d, pc, &reqs[nreq++]) != MPI_SUCCESS ||
                    q_mpi_irecv(recv_hi, (int)slice_bytes, MPI_BYTE, nr,
                                200 + d, nc, &reqs[nreq++]) != MPI_SUCCESS ||
                    q_mpi_isend(send_lo, (int)slice_bytes, MPI_BYTE, pr,
                                200 + d, pc, &reqs[nreq++]) != MPI_SUCCESS ||
                    q_mpi_isend(send_hi, (int)slice_bytes, MPI_BYTE, nr,
                                300 + d, nc, &reqs[nreq++]) != MPI_SUCCESS) {
                    flag = 1;
                }
                if (!flag &&
                    q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
                    flag = 1;
                }
                if (flag) {
                    free(send_lo); free(send_hi); free(recv_lo); free(recv_hi);
                    free(full); free(gext);
                    return QSW_STATUS_INTERNAL;
                }
                halo_unpack_slice(full, de, d, 0, ranges, recv_lo, block);
                halo_unpack_slice(full, de, d, Ld + 1, ranges, recv_hi, block);
            }
            free(send_lo); free(send_hi); free(recv_lo); free(recv_hi);
        }
    }
    /* Convert extended full gauge [Xe,Ye,Ze,Te,36] to extended compact. */
    {
        int xe, ye, ze, te;
        for (xe = 0; xe < Xe; ++xe) {
            for (ye = 0; ye < Ye; ++ye) {
                for (ze = 0; ze < Ze; ++ze) {
                    for (te = 0; te < Te; ++te) {
                        int pe = (xe + ye + ze + te) & 1;
                        int t2e = te >> 1;
                        int64_t site_c = (((int64_t)xe * Ye + ye) * Ze + ze) *
                                         Hte + t2e;
                        const unsigned char *src =
                            full + (size_t)((((int64_t)xe * Ye + ye) * Ze + ze) *
                                            Te + te) * block;
                        for (comp = 0; comp < 36; ++comp) {
                            unsigned char *dst =
                                gext + ((int64_t)(pe * 36 + comp) * ext_hs +
                                        site_c) * csize;
                            halo_copy_cplx(dst, src + (size_t)comp * csize, csize);
                        }
                    }
                }
            }
        }
    }
    free(full);
    *gauge_ext_out = gext;
    return QSW_STATUS_OK;
}

static void extract_halo_gauge(const QswBase *b, const void *gauge_ext,
                               void *gauge_out)
{
    const int X = b->dims[0], Y = b->dims[1];
    const int Z = b->dims[2], T = b->dims[3];
    const int Xe = X + 2, Ye = Y + 2, Ze = Z + 2, Te = T + 2;
    const int Ht = T / 2, Hte = Te / 2;
    const int csize = (b->dtype == QSW_LAT_C128) ? 16 : 8;
    const int64_t ext_hs = (int64_t)Xe * Ye * Ze * Hte;
    const unsigned char *gext = (const unsigned char *)gauge_ext;
    unsigned char *gout = (unsigned char *)gauge_out;
    int x, y, z, p, t2, comp;
    for (p = 0; p < 2; ++p) {
        for (x = 0; x < X; ++x) {
            for (y = 0; y < Y; ++y) {
                for (z = 0; z < Z; ++z) {
                    int bit = ((x + y + z) & 1) ^ p;
                    int xe = x + 1, ye = y + 1, ze = z + 1;
                    int64_t site_ext = (((int64_t)xe * Ye + ye) * Ze + ze) *
                                       Hte + bit;
                    int64_t site_out = ((int64_t)((x * Y + y) * Z + z)) * Ht;
                    for (comp = 0; comp < 36; ++comp) {
                        const unsigned char *src =
                            gext + ((int64_t)(p * 36 + comp) * ext_hs +
                                    site_ext) * csize;
                        unsigned char *dst =
                            gout + ((int64_t)(p * 36 + comp) * b->half_sites +
                                    site_out) * csize;
                        for (t2 = 0; t2 < Ht; ++t2) {
                            halo_copy_cplx(dst + (size_t)t2 * csize,
                                           src + (size_t)t2 * csize, csize);
                        }
                    }
                }
            }
        }
    }
}

static int extract_halo_clover(const QswBase *b, int parity,
                               const void *clover_ext, void *clover_out)
{
    const int X = b->dims[0], Y = b->dims[1];
    const int Z = b->dims[2], T = b->dims[3];
    const int Xe = X + 2, Ye = Y + 2, Ze = Z + 2, Te = T + 2;
    const int Ht = T / 2, Hte = Te / 2;
    const int csize = (b->dtype == QSW_LAT_C128) ? 16 : 8;
    const int64_t ext_hs = (int64_t)Xe * Ye * Ze * Hte;
    const unsigned char *cext = (const unsigned char *)clover_ext;
    unsigned char *cout = (unsigned char *)clover_out;
    int x, y, z, t2, slot;
    for (x = 0; x < X; ++x) {
        for (y = 0; y < Y; ++y) {
            for (z = 0; z < Z; ++z) {
                int bit = ((x + y + z) & 1) ^ parity;
                int xe = x + 1, ye = y + 1, ze = z + 1;
                int64_t site_ext = (((int64_t)xe * Ye + ye) * Ze + ze) *
                                   Hte + bit;
                int64_t site_out = ((int64_t)((x * Y + y) * Z + z)) * Ht;
                for (slot = 0; slot < 144; ++slot) {
                    const unsigned char *src =
                        cext + ((int64_t)slot * ext_hs + site_ext) * csize;
                    unsigned char *dst =
                        cout + ((int64_t)slot * b->half_sites + site_out) *
                        csize;
                    for (t2 = 0; t2 < Ht; ++t2) {
                        halo_copy_cplx(dst + (size_t)t2 * csize,
                                       src + (size_t)t2 * csize, csize);
                    }
                }
            }
        }
    }
    return QSW_STATUS_OK;
}

#endif /* QSW_WITH_MPI */

static int spawn_stout_step(const QswBase *b, const void *in, void *out,
                            double rho, int dir_ignore, int quda_staple)
{
    QswStoutArgs args;
    int d;
    if (b->mpi_mode) {
#ifdef QSW_WITH_MPI
        void *gauge_ext = 0;
        void *out_ext = 0;
        int status, Xe, Ye, Ze, Te, Hte;
        int64_t ext_hs;
        size_t csize, bytes;
        status = build_halo_gauge(b, in, &gauge_ext);
        if (status != QSW_STATUS_OK) return status;
        Xe = b->dims[0] + 2; Ye = b->dims[1] + 2;
        Ze = b->dims[2] + 2; Te = b->dims[3] + 2; Hte = Te / 2;
        ext_hs = (int64_t)Xe * Ye * Ze * Hte;
        csize = (b->dtype == QSW_LAT_C128) ? 16u : 8u;
        bytes = (size_t)(ext_hs * 72) * csize;
        out_ext = malloc(bytes);
        if (out_ext == 0) {
            free(gauge_ext);
            return QSW_STATUS_MEMORY;
        }
        memset(&args, 0, sizeof(args));
        args.dtype = b->dtype;
        args.dims[0] = Xe; args.dims[1] = Ye;
        args.dims[2] = Ze; args.dims[3] = Te;
        args.half_sites = ext_hs;
        args.dir_ignore = dir_ignore;
        args.quda_staple = quda_staple;
        args.rho = rho;
        args.in = gauge_ext;
        args.out = out_ext;
        args.error = 0;
        for (d = 0; d < 4; ++d) { args.grid[d] = 1; args.coord[d] = 0; }
        args.box_lo[0] = 1; args.box_lo[1] = 1; args.box_lo[2] = 1;
        args.box_ext[0] = b->dims[0]; args.box_ext[1] = b->dims[1];
        args.box_ext[2] = b->dims[2];
        status = athread_spawn(qsw_stout_slave, &args) == 0 &&
                 athread_join() == 0 && args.error == 0
                     ? QSW_STATUS_OK : QSW_STATUS_INTERNAL;
        if (status == QSW_STATUS_OK) {
            extract_halo_gauge(b, out_ext, out);
        }
        free(out_ext);
        free(gauge_ext);
        return status;
#else
        return QSW_STATUS_UNSUPPORTED;
#endif
    }
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    for (d = 0; d < 4; ++d) args.dims[d] = b->dims[d];
    args.half_sites = b->half_sites;
    args.dir_ignore = dir_ignore;
    args.quda_staple = quda_staple;
    args.rho = rho;
    args.in = in;
    args.out = out;
    args.error = 0;
    for (d = 0; d < 4; ++d) {
        args.grid[d] = b->grid[d];
        args.coord[d] = b->coord[d];
    }
    if (athread_spawn(qsw_stout_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

QSW_API int getCloverBistabCgIterationsQsw(long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    (void)set_ptrs;
    if (p == 0) return 0;
    {
        int slot = slot_index(p);
        if (slot < 0) return 0;
        return g_iterations[slot];
    }
}

QSW_API int applyLaplacianQsw(long long laplacian_out,
                              long long laplacian_in, long long gauge,
                              long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int dims[4];
    int64_t sites;
    QswBase b;
    int status;
    (void)set_ptrs;
    if (laplacian_out == 0 || laplacian_in == 0 || gauge == 0) {
        return QSW_STATUS_INVALID;
    }
    status = validate_laplacian_params(p, dims, &sites);
    if (status != QSW_STATUS_OK) return status;
    if (p[QSW_SET_PLAN] != -2 && p[QSW_SET_PLAN] != 0 &&
        p[QSW_SET_PLAN] != 1) {
        return QSW_STATUS_UNSUPPORTED;
    }
    memset(&b, 0, sizeof(b));
    b.dtype = p[QSW_DATA_TYPE];
    b.dims[0] = dims[0];
    b.dims[1] = dims[1];
    b.dims[2] = dims[2];
    b.dims[3] = 1;
    b.half_sites = sites;
    status = prepare_distribution(p, &b);
    if (status != QSW_STATUS_OK) return status;
    if (b.grid[3] != 1 || b.coord[3] != 0) return QSW_STATUS_UNSUPPORTED;
    return spawn_laplacian(&b, (const void *)(intptr_t)laplacian_in,
                           (const void *)(intptr_t)gauge,
                           (void *)(intptr_t)laplacian_out);
}


QSW_API int applyStoutSmearQsw(long long gauge_out, long long gauge_in,
                               long long set_ptrs, long long params,
                               int nstep, double rho, int dir_ignore,
                               int staple_convention)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int dims[4];
    int64_t hs, elems;
    size_t bytes, csize;
    QswBase b;
    int status, ignored, quda, d;
    int64_t step;
    const void *source;
    void *target;
    void *scratch = 0;
    (void)set_ptrs;
    if (p == 0 || gauge_out == 0 || gauge_in == 0) return QSW_STATUS_INVALID;
    status = validate_geometry(p, dims, &hs);
    if (status != QSW_STATUS_OK) return status;
    if (nstep < 0 || !isfinite(rho)) return QSW_STATUS_INVALID;
    if (staple_convention != 0 && staple_convention != 1) {
        return QSW_STATUS_INVALID;
    }
    quda = (staple_convention == 0) ? 1 : 0;
    ignored = (dir_ignore < 0 || dir_ignore > 3) ? -1 : dir_ignore;
    if (!mul_checked(hs, 72, &elems)) return QSW_STATUS_MEMORY;
    csize = (p[QSW_DATA_TYPE] == QSW_LAT_C128) ? 16u : 8u;
    if ((uint64_t)elems > (uint64_t)SIZE_MAX / csize) {
        return QSW_STATUS_MEMORY;
    }
    bytes = (size_t)elems * csize;
    memset(&b, 0, sizeof(b));
    b.dtype = p[QSW_DATA_TYPE];
    for (d = 0; d < 4; ++d) b.dims[d] = dims[d];
    b.half_sites = hs;
    status = prepare_distribution(p, &b);
    if (status != QSW_STATUS_OK) return status;
    if (nstep == 0) {
        if (gauge_out != gauge_in) memcpy((void *)(intptr_t)gauge_out,
                                          (const void *)(intptr_t)gauge_in,
                                          bytes);
        return QSW_STATUS_OK;
    }
    if (gauge_out == gauge_in || (nstep % 2) == 0) {
        scratch = malloc(bytes);
        if (scratch == 0) return QSW_STATUS_MEMORY;
    }
    source = (const void *)(intptr_t)gauge_in;
    target = (gauge_out == gauge_in || (nstep % 2) == 0)
                 ? scratch : (void *)(intptr_t)gauge_out;
    for (step = 0; step < nstep; ++step) {
        status = spawn_stout_step(&b, source, target, rho, ignored, quda);
        if (status != QSW_STATUS_OK) {
            free(scratch);
            return status;
        }
        source = target;
        target = (target == scratch) ? (void *)(intptr_t)gauge_out : scratch;
    }
    if (source != (const void *)(intptr_t)gauge_out) {
        memcpy((void *)(intptr_t)gauge_out, source, bytes);
    }
    free(scratch);
    return QSW_STATUS_OK;
}


/* ------------------------------ Clover support ------------------------------ */

static int resolve_clover_state(const int32_t *p, const int64_t *s,
                                QswBase *b, int *slot_out)
{
    int dims[4];
    int64_t half_sites;
    int phase[4];
    int slot;
    double mass, csw, denom;
    int status;
    slot = slot_index(p);
    if (slot < 0) return QSW_STATUS_INVALID;
    if (!g_sets[slot].valid) return QSW_STATUS_INVALID;
    status = validate_geometry(p, dims, &half_sites);
    if (status != QSW_STATUS_OK) return status;
    if (!decode_boundary_phase(s, phase)) return QSW_STATUS_INVALID;
    mass = g_sets[slot].mass;
    csw = g_sets[slot].csw;
    if (!isfinite(mass) || !isfinite(csw)) return QSW_STATUS_INVALID;
    denom = 2.0 * mass + 8.0;
    if (denom == 0.0) return QSW_STATUS_INVALID;
    memset(b, 0, sizeof(*b));
    b->dtype = p[QSW_DATA_TYPE];
    b->dims[0] = dims[0];
    b->dims[1] = dims[1];
    b->dims[2] = dims[2];
    b->dims[3] = dims[3];
    b->phase[0] = phase[0];
    b->phase[1] = phase[1];
    b->phase[2] = phase[2];
    b->phase[3] = phase[3];
    b->half_sites = half_sites;
    b->gauge = 0;
    b->kappa = 1.0 / denom;
    b->csw = csw;
    status = prepare_distribution(p, b);
    if (status != QSW_STATUS_OK) return status;
    if (slot_out != 0) *slot_out = slot;
    return QSW_STATUS_OK;
}

static int spawn_clover_make(const QswBase *b, int parity,
                             const void *gauge, void *clover)
{
    QswCloverMakeArgs args;
    if (b->mpi_mode) {
#ifdef QSW_WITH_MPI
        void *gauge_ext = 0;
        void *clover_ext = 0;
        int status, Xe, Ye, Ze, Te, Hte;
        int64_t ext_hs;
        size_t csize, bytes;
        status = build_halo_gauge(b, gauge, &gauge_ext);
        if (status != QSW_STATUS_OK) return status;
        Xe = b->dims[0] + 2; Ye = b->dims[1] + 2;
        Ze = b->dims[2] + 2; Te = b->dims[3] + 2; Hte = Te / 2;
        ext_hs = (int64_t)Xe * Ye * Ze * Hte;
        csize = (b->dtype == QSW_LAT_C128) ? 16u : 8u;
        memset(&args, 0, sizeof(args));
        args.dtype = b->dtype;
        args.parity = parity;
        args.dims[0] = Xe; args.dims[1] = Ye;
        args.dims[2] = Ze; args.dims[3] = Te;
        args.half_sites = ext_hs;
        args.gauge = gauge_ext;
        args.factor = -0.125 * b->kappa * b->csw;
        args.error = 0;
        args.box_lo[0] = 1; args.box_lo[1] = 1; args.box_lo[2] = 1;
        args.box_ext[0] = b->dims[0]; args.box_ext[1] = b->dims[1];
        args.box_ext[2] = b->dims[2];
        {
            int Htl = b->dims[3] / 2;
            int64_t ldm_used = ((int64_t)333 * Hte * csize + 63) & ~(int64_t)63;
            int direct_ok = (Hte > 0 && Htl > 0 &&
                             ldm_used + (int64_t)144 * Htl * csize <=
                                 QSW_LDM_POOL_BYTES);
            if (direct_ok) {
                args.clover = (void *)(intptr_t)clover;
                args.direct_out = 1;
                args.out_dims[0] = b->dims[0];
                args.out_dims[1] = b->dims[1];
                args.out_dims[2] = b->dims[2];
                args.out_dims[3] = b->dims[3];
                args.out_half_sites = b->half_sites;
                status = athread_spawn(qsw_clover_make_slave, &args) == 0 &&
                         athread_join() == 0 && args.error == 0
                             ? QSW_STATUS_OK : QSW_STATUS_INTERNAL;
                free(gauge_ext);
                return status;
            }
        }
        bytes = (size_t)(ext_hs * 144) * csize;
        clover_ext = malloc(bytes);
        if (clover_ext == 0) {
            free(gauge_ext);
            return QSW_STATUS_MEMORY;
        }
        args.clover = clover_ext;
        status = athread_spawn(qsw_clover_make_slave, &args) == 0 &&
                 athread_join() == 0 && args.error == 0
                     ? QSW_STATUS_OK : QSW_STATUS_INTERNAL;
        if (status == QSW_STATUS_OK) {
            status = extract_halo_clover(b, parity, clover_ext, clover);
        }
        free(clover_ext);
        free(gauge_ext);
        return status;
#else
        return QSW_STATUS_UNSUPPORTED;
#endif
    }
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.parity = parity;
    args.dims[0] = b->dims[0];
    args.dims[1] = b->dims[1];
    args.dims[2] = b->dims[2];
    args.dims[3] = b->dims[3];
    args.half_sites = b->half_sites;
    args.gauge = gauge;
    args.clover = clover;
    args.factor = -0.125 * b->kappa * b->csw;
    args.error = 0;
    if (athread_spawn(qsw_clover_make_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_clover_inverse(const QswBase *b, void *clover)
{
    QswCloverInvArgs args;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.half_sites = b->half_sites;
    args.clover = clover;
    args.error = 0;
    if (athread_spawn(qsw_clover_inverse_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_clover_apply_ex(const QswBase *b, int mode,
                                 const void *clover, const void *src,
                                 const void *subtract, void *out,
                                 double scale, int compact)
{
    QswCloverApplyArgs args;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.mode = mode;
    args.half_sites = b->half_sites;
    args.clover = clover;
    args.src = src;
    args.subtract = subtract;
    args.out = out;
    args.scale = scale;
    args.error = 0;
    args.compact = compact;
    if (athread_spawn(qsw_clover_apply_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_clover_apply(const QswBase *b, int mode,
                              const void *clover, const void *src,
                              const void *subtract, void *out,
                              double scale)
{
    return spawn_clover_apply_ex(b, mode, clover, src, subtract, out, scale,
                                 0);
}

/* Multi-RHS c64 site-major compact Clover apply (compact=2 layout). */
static int spawn_clover_apply_batch(const QswBase *b, int mode,
                                    const void *clover, const void *src,
                                    const void *subtract, void *out,
                                    double scale, int n_rhs,
                                    int64_t rhs_stride_elem,
                                    int compact_mode)
{
    QswCloverApplyArgs args;
    if (b == 0 ||
        (b->dtype != QSW_LAT_C64 && b->dtype != QSW_LAT_C128) ||
        clover == 0 || n_rhs < 1 || n_rhs > 16 ||
        (compact_mode != 2 && compact_mode != 3 && compact_mode != 4))
        return QSW_STATUS_INVALID;
    if (b->dtype == QSW_LAT_C128 && compact_mode != 3)
        return QSW_STATUS_INVALID;
    if (n_rhs == 1)
        return spawn_clover_apply_ex(b, mode, clover, src, subtract, out,
                                     scale, compact_mode >= 3 ? 1 : 2);
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.mode = mode;
    args.half_sites = b->half_sites;
    args.clover = clover;
    args.src = src;
    args.subtract = subtract;
    args.out = out;
    args.scale = scale;
    args.error = 0;
    args.compact = compact_mode;
    args.n_rhs = n_rhs;
    args.rhs_stride = rhs_stride_elem;
    if (athread_spawn(qsw_clover_apply_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

/* Single-RHS c64 spatial-SoA Clover apply (clover compact SoA planes). */
static int spawn_clover_apply_soa_c64(const QswBase *b, int mode,
                                      const void *clover, const void *src,
                                      const void *subtract, void *out,
                                      double scale)
{
    QswCloverApplyArgs args;
    if (b == 0 || b->dtype != QSW_LAT_C64 || clover == 0)
        return QSW_STATUS_INVALID;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.mode = mode;
    args.half_sites = b->half_sites;
    args.clover = clover;
    args.src = src;
    args.subtract = subtract;
    args.out = out;
    args.scale = scale;
    args.error = 0;
    args.compact = 2;
    args.simd_soa = 1;
    if (athread_spawn(qsw_clover_apply_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

/* Multi-RHS QswHostV8 c64 Clover apply (site-major compact cache layout). */
static int spawn_clover_apply_v8_c64(const QswBase *b, int mode,
                                     const void *clover, const void *src,
                                     const void *subtract, void *out,
                                     double scale)
{
    QswCloverApplyArgs args;
    if (b == 0 || b->dtype != QSW_LAT_C64 || clover == 0)
        return QSW_STATUS_INVALID;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.mode = mode;
    args.half_sites = b->half_sites;
    args.clover = clover;
    args.src = src;
    args.subtract = subtract;
    args.out = out;
    args.scale = scale;
    args.error = 0;
    args.compact = 2;
    args.simd_v8 = 1;
    {
        int prof = host_clover_prof_on();
        double t0 = prof ? host_prof_now() : 0.0;
        if (athread_spawn(qsw_clover_apply_slave, &args) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (prof) { g_v8clov_s += host_prof_now() - t0;
                    g_v8clov_spawns++; }
    }
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

/* v8 Clover mode1 apply plus fused <out,src> and <out,out> lane dots. */
static int clover_v8_apply_dot_c64(const QswBase *b, const void *clover,
                                   const void *src, const void *subtract,
                                   void *out, double scale,
                                   qsw_acc *ab8, qsw_acc *aa8)
{
    QswCloverApplyArgs args;
    qsw_acc pab[64 * 8], paa[64 * 8];
    double loc[32], red[32];
    int q, tid, status;
    if (b == 0 || clover == 0 || src == 0 || subtract == 0 || out == 0 ||
        ab8 == 0 || aa8 == 0)
        return QSW_STATUS_INVALID;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.mode = 1;
    args.half_sites = b->half_sites;
    args.clover = clover;
    args.src = src;
    args.subtract = subtract;
    args.out = out;
    args.scale = scale;
    args.error = 0;
    args.compact = 2;
    args.simd_v8 = 1;
    args.dot_mode = 1;
    args.dot_ab = pab;
    args.dot_aa = paa;
    memset(pab, 0, sizeof(pab));
    memset(paa, 0, sizeof(paa));
    {
        int prof = host_clover_prof_on();
        double tp0 = prof ? host_prof_now() : 0.0;
        if (athread_spawn(qsw_clover_apply_slave, &args) != 0)
            return QSW_STATUS_INTERNAL;
        if (athread_join() != 0) return QSW_STATUS_INTERNAL;
        if (prof) g_v8dot_s += host_prof_now() - tp0;
    }
    if (args.error != 0) return QSW_STATUS_INTERNAL;
    for (q = 0; q < 8; ++q) {
        qsw_acc sab = qc_make(0.0, 0.0), saa = qc_make(0.0, 0.0);
        for (tid = 0; tid < 64; ++tid) {
            sab.re += pab[tid * 8 + q].re;
            sab.im += pab[tid * 8 + q].im;
            saa.re += paa[tid * 8 + q].re;
        }
        loc[4 * q] = sab.re; loc[4 * q + 1] = sab.im;
        loc[4 * q + 2] = saa.re; loc[4 * q + 3] = 0.0;
        ab8[q] = sab; aa8[q] = saa;
    }
#ifdef QSW_WITH_MPI
    if (b->mpi_mode && mpi_multi()) {
        status = q_mpi_allreduce(loc, red, 32, MPI_DOUBLE, MPI_SUM,
                                 MPI_COMM_WORLD);
        if (status != MPI_SUCCESS) return QSW_STATUS_INTERNAL;
        for (q = 0; q < 8; ++q) {
            ab8[q] = qc_make(red[4 * q], red[4 * q + 1]);
            aa8[q] = qc_make(red[4 * q + 2], 0.0);
        }
    }
#endif
    (void)status;
    return QSW_STATUS_OK;
}

/* Pack a block-diagonal (2 x 6x6) Clover matrix [144][half_sites] into
 * [72][half_sites] when every site has zero off-diagonal 6x6 blocks.
 * Returns 1 for packed, 0 for general dense (caller keeps dense path),
 * -1 on allocation failure. */
static int pack_clover_blockdiag(const void *src, int32_t dtype,
                                 int64_t half_sites, void **out)
{
    size_t elem = (dtype == QSW_LAT_C128) ? 16u : 8u;
    size_t rowbytes;
    const char *s = (const char *)src;
    char *d;
    int r, c;
    *out = 0;
    if (half_sites <= 0) return 0;
    rowbytes = (size_t)half_sites * elem;
    for (r = 0; r < 6; ++r) {
        for (c = 6; c < 12; ++c) {
            const char *row = s + (size_t)(r * 12 + c) * rowbytes;
            int64_t i;
            if (dtype == QSW_LAT_C128) {
                const double *p = (const double *)row;
                for (i = 0; i < half_sites; ++i)
                    if (p[2 * i] != 0.0 || p[2 * i + 1] != 0.0) return 0;
            } else {
                const float *p = (const float *)row;
                for (i = 0; i < half_sites; ++i)
                    if (p[2 * i] != 0.0f || p[2 * i + 1] != 0.0f) return 0;
            }
        }
    }
    for (r = 6; r < 12; ++r) {
        for (c = 0; c < 6; ++c) {
            const char *row = s + (size_t)(r * 12 + c) * rowbytes;
            int64_t i;
            if (dtype == QSW_LAT_C128) {
                const double *p = (const double *)row;
                for (i = 0; i < half_sites; ++i)
                    if (p[2 * i] != 0.0 || p[2 * i + 1] != 0.0) return 0;
            } else {
                const float *p = (const float *)row;
                for (i = 0; i < half_sites; ++i)
                    if (p[2 * i] != 0.0f || p[2 * i + 1] != 0.0f) return 0;
            }
        }
    }
    d = (char *)malloc(72 * rowbytes);
    if (d == 0) return -1;
    for (r = 0; r < 6; ++r)
        for (c = 0; c < 6; ++c)
            memcpy(d + (size_t)(r * 6 + c) * rowbytes,
                   s + (size_t)(r * 12 + c) * rowbytes, rowbytes);
    for (r = 6; r < 12; ++r)
        for (c = 6; c < 12; ++c)
            memcpy(d + (size_t)(36 + (r - 6) * 6 + (c - 6)) * rowbytes,
                   s + (size_t)(r * 12 + c) * rowbytes, rowbytes);
    *out = d;
    return 1;
}

static int clover_prepare_compact(const QswBase *b, void *compact_rhs,
                                  const void *full_rhs, const void *gauge,
                                  const void *clover_ee_inv, int compact,
                                  void *tmp_e, void *tmp_o)
{
    size_t csize = (b->dtype == QSW_LAT_C128) ? 16u : 8u;
    size_t bytes = (size_t)(b->half_sites * 12) * csize;
    const char *rhs = (const char *)full_rhs;
    const void *rhs_even = rhs;
    const void *rhs_odd = rhs + bytes;
    int status;
    status = spawn_clover_apply_ex(b, 0, clover_ee_inv, rhs_even, 0,
                                   tmp_e, 0.0, compact);
    if (status != QSW_STATUS_OK) return status;
    status = spawn_dslash(b, 1, 0, tmp_o, tmp_e);
    if (status != QSW_STATUS_OK) return status;
    status = vec_copy(b->dtype, (int64_t)(b->half_sites * 12),
                      compact_rhs, rhs_odd);
    if (status != QSW_STATUS_OK) return status;
    return vec_add_scaled(b->dtype, (int64_t)(b->half_sites * 12),
                          compact_rhs, compact_rhs, tmp_o,
                          qc_make(b->kappa, 0.0));
}

/* Same as clover_prepare_compact but with separate even/odd RHS pointers
 * (planar batch input layout). */
static int clover_prepare_compact_ptrs(const QswBase *b, void *compact_rhs,
                                       const void *rhs_even,
                                       const void *rhs_odd,
                                       const void *clover_ee_inv,
                                       int compact, void *tmp_e, void *tmp_o)
{
    int status;
    status = spawn_clover_apply_ex(b, 0, clover_ee_inv, rhs_even, 0,
                                   tmp_e, 0.0, compact);
    if (status != QSW_STATUS_OK) return status;
    status = spawn_dslash(b, 1, 0, tmp_o, tmp_e);
    if (status != QSW_STATUS_OK) return status;
    status = vec_copy(b->dtype, (int64_t)(b->half_sites * 12),
                      compact_rhs, rhs_odd);
    if (status != QSW_STATUS_OK) return status;
    return vec_add_scaled(b->dtype, (int64_t)(b->half_sites * 12),
                          compact_rhs, compact_rhs, tmp_o,
                          qc_make(b->kappa, 0.0));
}

static double host_prof_now(void)
{
    struct timeval tv;
    gettimeofday(&tv, 0);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}
static double g_msym_dslash_s = 0.0, g_msym_clover_s = 0.0;
static int host_clover_prof_on(void)
{
    static int flag = -1;
    if (flag < 0) flag = getenv("PYQSW_CLOVER_PROF") != 0 ? 1 : 0;
    return flag;
}
static int clover_msym_apply(const QswBase *b, const void *clover_ee_inv,
                             const void *clover_oo_inv, const void *in,
                             void *out, void *tmp_e, int compact)
{
    int status;
    int prof = host_clover_prof_on();
    double t0 = 0.0;
    if (prof) t0 = host_prof_now();
    if (compact == 2 && dslash_fuse_ok(b, 1)) {
        status = spawn_dslash_clover(b, 0, 0, tmp_e, in, 1,
                                     clover_ee_inv, 0, 0.0);
        if (status != QSW_STATUS_OK) return status;
        if (prof) { double t1 = host_prof_now();
            g_msym_dslash_s += t1 - t0; t0 = t1; }
    } else {
        status = spawn_dslash(b, 0, 0, tmp_e, in);
        if (status != QSW_STATUS_OK) return status;
        if (prof) { double t1 = host_prof_now();
            g_msym_dslash_s += t1 - t0; t0 = t1; }
        status = spawn_clover_apply_ex(b, 0, clover_ee_inv, tmp_e, 0,
                                       tmp_e, 0.0, compact);
        if (status != QSW_STATUS_OK) return status;
        if (prof) { double t1 = host_prof_now();
            g_msym_clover_s += t1 - t0; t0 = t1; }
    }
    /* Reuse out for the odd intermediate and in-place mode-2 final apply. */
    if (compact == 2 && dslash_fuse_ok(b, 2)) {
        status = spawn_dslash_clover(b, 1, 0, out, tmp_e, 2,
                                     clover_oo_inv, in,
                                     b->kappa * b->kappa);
        if (prof) { double t1 = host_prof_now();
            g_msym_dslash_s += t1 - t0; (void)t1; }
        return status;
    }
    status = spawn_dslash(b, 1, 0, out, tmp_e);
    if (status != QSW_STATUS_OK) return status;
    if (prof) { double t1 = host_prof_now();
        g_msym_dslash_s += t1 - t0; t0 = t1; }
    status = spawn_clover_apply_ex(b, 2, clover_oo_inv, in, out, out,
                                   b->kappa * b->kappa, compact);
    if (prof) { double t1 = host_prof_now();
        g_msym_clover_s += t1 - t0; (void)t1; }
    return status;
}

QSW_API int applyCloverQsw(long long clover, long long gauge,
                           long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    if (params == 0 || clover == 0 || gauge == 0) return QSW_STATUS_INVALID;
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    return spawn_clover_make(&b, p[QSW_PARITY],
                             (const void *)(intptr_t)gauge,
                             (void *)(intptr_t)clover);
}

QSW_API int applyCloversQsw(long long clover, long long clover_inv,
                            long long gauge, long long set_ptrs,
                            long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    size_t csize, bytes;
    if (params == 0 || clover == 0 || clover_inv == 0 || gauge == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    status = spawn_clover_make(&b, p[QSW_PARITY],
                               (const void *)(intptr_t)gauge,
                               (void *)(intptr_t)clover);
    if (status != QSW_STATUS_OK) return status;
    if (clover_inv != clover) {
        csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
        bytes = (size_t)(b.half_sites * 144) * csize;
        memcpy((void *)(intptr_t)clover_inv,
               (const void *)(intptr_t)clover, bytes);
    }
    return spawn_clover_inverse(&b, (void *)(intptr_t)clover_inv);
}

static int clover_dslash_impl(long long fermion_out, long long fermion_in,
                              long long gauge, long long set_ptrs,
                              long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    size_t csize, clover_bytes;
    void *tmp_clover;
    if (params == 0 || fermion_out == 0 || fermion_in == 0 || gauge == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    status = spawn_dslash(&b, p[QSW_PARITY], 0,
                          (void *)(intptr_t)fermion_out,
                          (const void *)(intptr_t)fermion_in);
    if (status != QSW_STATUS_OK) return status;
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    clover_bytes = (size_t)(b.half_sites * 144) * csize;
    tmp_clover = malloc(clover_bytes);
    if (tmp_clover == 0) return QSW_STATUS_MEMORY;
    status = spawn_clover_make(&b, p[QSW_PARITY],
                               (const void *)(intptr_t)gauge, tmp_clover);
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_inverse(&b, tmp_clover);
    }
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_apply(&b, 0, tmp_clover,
                                    (const void *)(intptr_t)fermion_out, 0,
                                    (void *)(intptr_t)fermion_out, 0.0);
    }
    free(tmp_clover);
    return status;
}

QSW_API int applyCloverDslashQsw(long long fermion_out, long long fermion_in,
                                 long long gauge, long long set_ptrs,
                                 long long params)
{
    return clover_dslash_impl(fermion_out, fermion_in, gauge, set_ptrs, params);
}

QSW_API int testCloverDslashQsw(long long fermion_out, long long fermion_in,
                                long long gauge, long long set_ptrs,
                                long long params)
{
    return clover_dslash_impl(fermion_out, fermion_in, gauge, set_ptrs, params);
}

QSW_API int applyDslashQsw(long long fermion_out, long long fermion_in,
                           long long gauge, long long clover,
                           long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    if (params == 0 || fermion_out == 0 || fermion_in == 0 || gauge == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    status = spawn_dslash(&b, p[QSW_PARITY], 0,
                          (void *)(intptr_t)fermion_out,
                          (const void *)(intptr_t)fermion_in);
    if (status != QSW_STATUS_OK || clover == 0) return status;
    return spawn_clover_apply(&b, 0, (const void *)(intptr_t)clover,
                              (const void *)(intptr_t)fermion_out, 0,
                              (void *)(intptr_t)fermion_out, 0.0);
}

QSW_API int applyCloverDiracQsw(long long fermion_out, long long fermion_in,
                                long long gauge, long long clover_ee,
                                long long clover_oo, long long clover_ee_inv,
                                long long clover_oo_inv, long long set_ptrs,
                                long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    size_t csize, bytes;
    void *tmp;
    (void)clover_ee_inv; (void)clover_oo_inv;
    if (params == 0 || fermion_out == 0 || fermion_in == 0 || gauge == 0 ||
        clover_ee == 0 || clover_oo == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    bytes = (size_t)(b.half_sites * 12) * csize;
    tmp = malloc(bytes);
    if (tmp == 0) return QSW_STATUS_MEMORY;
    status = spawn_dslash(&b, 0, 0, tmp,
                          (const void *)((const char *)(intptr_t)fermion_in
                                         + bytes));
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_apply(&b, 1,
                                    (const void *)(intptr_t)clover_ee,
                                    (const void *)(intptr_t)fermion_in,
                                    tmp,
                                    (void *)(intptr_t)fermion_out,
                                    b.kappa);
    }
    if (status == QSW_STATUS_OK) {
        status = spawn_dslash(&b, 1, 0, tmp,
                              (const void *)(intptr_t)fermion_in);
    }
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_apply(
            &b, 1, (const void *)(intptr_t)clover_oo,
            (const void *)((const char *)(intptr_t)fermion_in + bytes),
            tmp,
            (void *)((char *)(intptr_t)fermion_out + bytes),
            b.kappa);
    }
    free(tmp);
    return status;
}

QSW_API int applyCloverBistabCgDslashQsw(long long fermion_out,
                                         long long fermion_in, long long gauge,
                                         long long clover_ee,
                                         long long clover_oo,
                                         long long clover_ee_inv,
                                         long long clover_oo_inv,
                                         long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status, parity, other;
    size_t csize, bytes;
    void *tmp_a, *tmp_b;
    const void *clover_parity, *inv_other;
    if (params == 0 || fermion_out == 0 || fermion_in == 0 || gauge == 0 ||
        clover_ee == 0 || clover_oo == 0 ||
        clover_ee_inv == 0 || clover_oo_inv == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    parity = p[QSW_PARITY];
    if (parity != 0 && parity != 1) return QSW_STATUS_INVALID;
    other = 1 - parity;
    clover_parity = parity == 0
        ? (const void *)(intptr_t)clover_ee
        : (const void *)(intptr_t)clover_oo;
    inv_other = other == 0
        ? (const void *)(intptr_t)clover_ee_inv
        : (const void *)(intptr_t)clover_oo_inv;
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    bytes = (size_t)(b.half_sites * 12) * csize;
    if (bytes > SIZE_MAX / 2) return QSW_STATUS_MEMORY;
    tmp_a = malloc(bytes * 2);
    if (tmp_a == 0) return QSW_STATUS_MEMORY;
    tmp_b = (char *)tmp_a + bytes;
    /* Upstream apply_schur: S_p in = A_p in - kappa^2 H_{p,1-p}
     * A_{1-p}^{-1} H_{1-p,p} in (no A_p^{-1}). */
    status = spawn_dslash(&b, other, 0, tmp_a,
                          (const void *)(intptr_t)fermion_in);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(&b, 0, inv_other, tmp_a, 0,
                                    tmp_a, 0.0);
    if (status == QSW_STATUS_OK)
        status = spawn_dslash(&b, parity, 0, tmp_b, tmp_a);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(&b, 1, clover_parity,
                                    (const void *)(intptr_t)fermion_in,
                                    tmp_b, (void *)(intptr_t)fermion_out,
                                    b.kappa * b.kappa);
    free(tmp_a);
    return status;
}


/* Per-call cache for compact block-diagonal Clover inverse packing in the
 * plain multi-RHS driver: the Clover inverses are identical for every RHS,
 * so pack them once (450 MB host traffic at L16 c128 per RHS otherwise) and
 * reuse them across the RHS loop.  Only active while the synchronous
 * multi-RHS entry below runs; direct single-source calls do not cache. */
typedef struct {
    int active;
    int attempted;
    int valid;
    int32_t dtype;
    int64_t half_sites;
    const void *ee_src;
    const void *oo_src;
    void *ee_pack;
    void *oo_pack;
    void *work_mem;
    size_t work_bytes;
} QswPlainPackCache;
static QswPlainPackCache g_plain_pack;

static int clover_mrhs_c64_plain_batch_impl(
    const QswBase *b, long long fermion_out_batch,
    long long fermion_in_batch, long long iterations_out,
    long long relative_out, long long gauge, long long clover_ee,
    long long clover_oo, long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int max_iter, double atol,
    int slot, int n_rhs, int rhs_tile);

static int clover_mrhs_c128_plain_batch_impl(
    const QswBase *b, long long fermion_out_batch,
    long long fermion_in_batch, long long iterations_out,
    long long relative_out, long long gauge, long long clover_ee,
    long long clover_oo, long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int max_iter, double atol,
    int slot, int n_rhs, int rhs_tile);

/* Multi-RHS Clover BiCGStab entry point.
 * Planar compact batch layout [2][n_rhs][12][half_sites] is preserved and
 * per-RHS iterations_out/relative_out contract is kept.  Eligible c64/c128
 * plain calls use the shared row-major batch Clover lockstep path with
 * automatic tiling: tile = (rhs_tile > 0 && rhs_tile < n_rhs) ? rhs_tile :
 * n_rhs, capped at the 16-RHS kernel width; each tile shares one packed
 * block-diagonal inverse and one workspace.  Mixed c128 calls tile with
 * default 4 (cap 8) and arbitrary n_rhs.  Other cases (warm start, dense
 * Clover, unsupported dtype/geometry) fall back to the serial per-RHS path
 * with compact inverse/workspace caching (g_plain_pack). */
QSW_API int applyCloverBistabCgMultiRhsQsw(long long fermion_out_batch,
                                           long long fermion_in_batch,
                                           long long iterations_out,
                                           long long relative_out,
                                           long long gauge, long long clover_ee,
                                           long long clover_oo,
                                           long long clover_ee_inv,
                                           long long clover_oo_inv,
                                           long long set_ptrs, long long params,
                                           int n_rhs, int rhs_tile)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int max_iter, slot, status = QSW_STATUS_OK;
    double atol;
    int64_t nvec;
    size_t csize, vec_bytes;
    void *mem = 0;
    char *base;
    void *tmp_in, *tmp_out;
    int rhs;
    int32_t *it_out = (int32_t *)(intptr_t)iterations_out;
    double *rel_out = (double *)(intptr_t)relative_out;
    if (params == 0 || fermion_out_batch == 0 || fermion_in_batch == 0 ||
        iterations_out == 0 || relative_out == 0 || gauge == 0 ||
        clover_ee == 0 || clover_oo == 0 || clover_ee_inv == 0 ||
        clover_oo_inv == 0 || n_rhs <= 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_solver(p, s, &b, &max_iter, &atol, &slot);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    {
        /* Default-on for eligible c64 plain multi-RHS (single-rank or any
         * multi-rank grid split with even T);
         * PYQSW_MRHS_C64_BATCH=0 forces the generic serial path. */
        const char *e64b = getenv("PYQSW_MRHS_C64_BATCH");
        int batch_on = !(e64b != 0 && e64b[0] == '0');
        int batch_geom_ok = (b.dims[0] > 0 && b.dims[1] > 0 &&
                             b.dims[2] > 0 && b.dims[3] > 0 &&
                             (b.dims[3] & 1) == 0);
        if (batch_on && b.dtype == QSW_LAT_C64 && batch_geom_ok &&
            n_rhs > 1) {
            int bst = clover_mrhs_c64_plain_batch_impl(
                &b, fermion_out_batch, fermion_in_batch, iterations_out,
                relative_out, gauge, clover_ee, clover_oo, clover_ee_inv,
                clover_oo_inv, set_ptrs, params, max_iter, atol, slot,
                n_rhs, rhs_tile);
            if (bst != QSW_STATUS_UNSUPPORTED) return bst;
        }
    }
    if (b.dtype == QSW_LAT_C128 && mixed_env_on() &&
        p[QSW_USE_INITIAL_GUESS] == 0) {
        int mst = clover_mrhs_mixed_impl(
            fermion_out_batch, fermion_in_batch, iterations_out, relative_out,
            gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv,
            set_ptrs, params, max_iter, atol, slot, n_rhs, rhs_tile);
        if (mst != QSW_STATUS_UNSUPPORTED) {
            if (mst == QSW_STATUS_OK) {
                int rr, mx = 0;
                const int32_t *its = (const int32_t *)(intptr_t)iterations_out;
                for (rr = 0; rr < n_rhs; ++rr) if (its[rr] > mx) mx = its[rr];
                g_iterations[slot] = mx;
            }
            return mst;
        }
    }
    if (b.dtype == QSW_LAT_C128 && n_rhs > 1 &&
        b.dims[0] > 0 && b.dims[1] > 0 && b.dims[2] > 0 &&
        b.dims[3] > 0 && (b.dims[3] & 1) == 0) {
        /* Default-on for eligible c128 plain multi-RHS (single-rank or any
         * multi-rank grid split with even T);
         * PYQSW_MRHS_C128_BATCH=0 forces the generic serial path. */
        const char *e128b = getenv("PYQSW_MRHS_C128_BATCH");
        int batch128_on = !(e128b != 0 && e128b[0] == '0');
        if (batch128_on) {
            int bst = clover_mrhs_c128_plain_batch_impl(
                &b, fermion_out_batch, fermion_in_batch, iterations_out,
                relative_out, gauge, clover_ee, clover_oo, clover_ee_inv,
                clover_oo_inv, set_ptrs, params, max_iter, atol, slot,
                n_rhs, rhs_tile);
            if (bst != QSW_STATUS_UNSUPPORTED) return bst;
        }
    }
    nvec = b.half_sites * 12;
    if (nvec <= 0) return QSW_STATUS_INVALID;
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    if ((uint64_t)nvec > (uint64_t)SIZE_MAX / csize) return QSW_STATUS_MEMORY;
    vec_bytes = (size_t)nvec * csize;
    if (vec_bytes > SIZE_MAX / 4) return QSW_STATUS_MEMORY;
    mem = malloc(vec_bytes * 4);
    if (mem == 0) return QSW_STATUS_MEMORY;
    base = (char *)mem;
    tmp_in = base + 0 * vec_bytes;
    tmp_out = base + 2 * vec_bytes;
    memset(&g_plain_pack, 0, sizeof(g_plain_pack));
    g_plain_pack.active = 1;
    g_plain_pack.dtype = b.dtype;
    g_plain_pack.half_sites = b.half_sites;
    g_plain_pack.ee_src = (const void *)(intptr_t)clover_ee_inv;
    g_plain_pack.oo_src = (const void *)(intptr_t)clover_oo_inv;
    for (rhs = 0; rhs < n_rhs; ++rhs) {
        const char *in_ptr = (const char *)(intptr_t)fermion_in_batch;
        char *out_ptr = (char *)(intptr_t)fermion_out_batch;
        /* Planar batch: parity0 block has n_rhs vectors, parity1 follows. */
        const void *in_e = in_ptr + (size_t)rhs * vec_bytes;
        const void *in_o = in_ptr + (size_t)(n_rhs + rhs) * vec_bytes;
        status = vec_copy(b.dtype, nvec, tmp_in, in_e);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_copy(b.dtype, nvec,
                          (char *)tmp_in + vec_bytes, in_o);
        if (status != QSW_STATUS_OK) goto done;
        if (p[QSW_USE_INITIAL_GUESS] != 0) {
            const char *guess_odd = out_ptr +
                (size_t)(n_rhs + rhs) * vec_bytes;
            status = vec_copy(b.dtype, nvec,
                              (char *)tmp_out + vec_bytes, guess_odd);
            if (status != QSW_STATUS_OK) goto done;
        }
        status = applyCloverBistabCgQsw(
            (long long)(intptr_t)tmp_out, (long long)(intptr_t)tmp_in,
            gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv,
            set_ptrs, params);
        if (status != QSW_STATUS_OK) goto done;
        it_out[rhs] = g_iterations[slot];
        status = vec_copy(b.dtype, nvec,
                          out_ptr + (size_t)rhs * vec_bytes, tmp_out);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_copy(b.dtype, nvec,
                          out_ptr + (size_t)(n_rhs + rhs) * vec_bytes,
                          (char *)tmp_out + vec_bytes);
        if (status != QSW_STATUS_OK) goto done;
        /* Reuse the solver's fail-closed true residual (same full operator
         * norm) instead of recomputing an identical Dirac matvec + dots. */
        rel_out[rhs] = g_true_rel[slot];
    }
done:
    if (g_plain_pack.active) {
        g_plain_pack.active = 0;
        free(g_plain_pack.ee_pack);
        free(g_plain_pack.oo_pack);
        free(g_plain_pack.work_mem);
        memset(&g_plain_pack, 0, sizeof(g_plain_pack));
    }
    free(mem);
    return status;
}

QSW_API int applyCloverBistabCgPrepareQsw(long long compact_rhs,
                                          long long full_rhs, long long gauge,
                                          long long clover_ee,
                                          long long clover_oo,
                                          long long clover_ee_inv,
                                          long long clover_oo_inv,
                                          long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    size_t csize, bytes;
    void *tmp;
    (void)clover_ee; (void)clover_oo; (void)clover_oo_inv;
    if (params == 0 || compact_rhs == 0 || full_rhs == 0 || gauge == 0 ||
        clover_ee_inv == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    bytes = (size_t)(b.half_sites * 12) * csize;
    tmp = malloc(bytes * 2);
    if (tmp == 0) return QSW_STATUS_MEMORY;
    status = clover_prepare_compact(
        &b, (void *)(intptr_t)compact_rhs,
        (const void *)(intptr_t)full_rhs,
        (const void *)(intptr_t)gauge,
        (const void *)(intptr_t)clover_ee_inv, 0,
        tmp, (char *)tmp + bytes);
    free(tmp);
    return status;
}

QSW_API int applyCloverBistabCgReconstructQsw(long long full_out,
                                              long long full_rhs,
                                              long long target_odd,
                                              long long gauge,
                                              long long clover_ee,
                                              long long clover_oo,
                                              long long clover_ee_inv,
                                              long long clover_oo_inv,
                                              long long set_ptrs,
                                              long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    size_t csize, bytes;
    void *tmp_e, *tmp_sum;
    (void)clover_ee; (void)clover_oo; (void)clover_oo_inv;
    if (params == 0 || full_out == 0 || full_rhs == 0 || target_odd == 0 ||
        gauge == 0 || clover_ee_inv == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    bytes = (size_t)(b.half_sites * 12) * csize;
    tmp_e = malloc(bytes * 2);
    if (tmp_e == 0) return QSW_STATUS_MEMORY;
    tmp_sum = (char *)tmp_e + bytes;
    status = spawn_dslash(&b, 0, 0, tmp_e,
                          (const void *)(intptr_t)target_odd);
    if (status == QSW_STATUS_OK) {
        status = vec_copy(b.dtype, (int64_t)(b.half_sites * 12),
                          tmp_sum, (const void *)(intptr_t)full_rhs);
    }
    if (status == QSW_STATUS_OK) {
        status = vec_add_scaled(b.dtype, (int64_t)(b.half_sites * 12),
                                tmp_sum, tmp_sum, tmp_e,
                                qc_make(b.kappa, 0.0));
    }
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_apply(&b, 0,
                                    (const void *)(intptr_t)clover_ee_inv,
                                    tmp_sum, 0,
                                    (void *)(intptr_t)full_out, 0.0);
    }
    if (status == QSW_STATUS_OK) {
        memcpy((char *)(intptr_t)full_out + bytes,
               (const void *)(intptr_t)target_odd, bytes);
    }
    free(tmp_e);
    return status;
}


/* --------------------- Mixed-precision Clover BiCGStab ---------------------
 *
 * Opt-in (PYQSW_CLOVER_MIXED=1) L24/L32 driver: keep the caller's c128 ABI,
 * cast gauge/Clover assets to c64 once per pointer set, solve in c64 with a
 * loose first tolerance (default 1e-4), then refine against the true c128
 * residual with a c64 correction solve (default 1e-5) until the c128
 * relative residual passes the caller's atol.  The c64 casts are cached
 * across repeated source solves sharing the same gauge/Clover pointers.
 * L48 is excluded by the half_sites guard and normal c128 path is used when
 * the env flag is unset, allocation fails, or warm-start is requested. */
#define QSW_MIXED_MAX_SITES 300000
static int g_mixed_active = 0;
static int g_sm_active = 0;
static const void *g_sm_ee_inv = 0;
static const void *g_sm_oo_inv = 0;

typedef struct {
    int valid;
    const void *gauge, *ce, *co, *cei, *coi;
    int32_t dims[4];
    int64_t half_sites;
    void *g64, *ce64, *co64, *cei_sm, *coi_sm;
    void *cei_rm, *coi_rm;
    void *mws_rhs64, *mws_out64, *mws_x128;
    void *mws_bfull, *mws_chk, *mws_rfull;
    int mws_Bcap;
    void *g64_soa, *cei_soa, *coi_soa;
    void *time_gauge;
    size_t time_gauge_bytes;
    int simd_ready;
    size_t gauge_bytes, clover_bytes, sm_bytes;
} QswMixedCache;
static QswMixedCache g_mixed_cache;

static int env_flag_on(const char *name)
{
    const char *e = getenv(name);
    if (e == 0 || e[0] == 0) return 0;
    if (e[0] == '0' && e[1] == 0) return 0;
    return 1;
}

static int mixed_env_on(void)
{
    /* PYQCU_CLOVER_BISTABCG_MIXED is accepted as an upstream-compatible
     * alias of the PyQSW mixed-precision opt-in flag. */
    return env_flag_on("PYQSW_CLOVER_MIXED") ||
           env_flag_on("PYQCU_CLOVER_BISTABCG_MIXED");
}

static int mg_fine64_env_on(void)
{
    /* c64 fine mirror / mixed coarse Legacy-MG flag; accept the upstream
     * PyQCU names as aliases of PYQSW_MG_FINE64. */
    return env_flag_on("PYQSW_MG_FINE64") ||
           env_flag_on("PYQCU_MG_FINE64") ||
           env_flag_on("PYQCU_MG_COARSE_C64");
}

static void mixed_cache_clear(void)
{
    g_time_gauge_cache = 0;
    g_time_gauge_owner = 0;
    free(g_mixed_cache.time_gauge);
    free(g_mixed_cache.g64);
    free(g_mixed_cache.ce64);
    free(g_mixed_cache.co64);
    free(g_mixed_cache.cei_sm);
    free(g_mixed_cache.coi_sm);
    free(g_mixed_cache.cei_rm);
    free(g_mixed_cache.coi_rm);
    free(g_mixed_cache.mws_rhs64);
    free(g_mixed_cache.mws_out64);
    free(g_mixed_cache.mws_x128);
    free(g_mixed_cache.mws_bfull);
    free(g_mixed_cache.mws_chk);
    free(g_mixed_cache.mws_rfull);
    free(g_mixed_cache.g64_soa);
    free(g_mixed_cache.cei_soa);
    free(g_mixed_cache.coi_soa);
    memset(&g_mixed_cache, 0, sizeof(g_mixed_cache));
}

static void mixed_cast_c128_to_c64(const void *src, void *dst,
                                   size_t ncomplex)
{
    const double *s = (const double *)src;
    float *d = (float *)dst;
    size_t i;
    for (i = 0; i < ncomplex; ++i) {
        d[2 * i] = (float)s[2 * i];
        d[2 * i + 1] = (float)s[2 * i + 1];
    }
}

/* Split an interleaved float complex array (2*n floats) into SoA planes:
 * dst[0..n-1] = real, dst[n..2n-1] = imag. */
static void mixed_float_to_soa_planes(const float *src, size_t ncomplex,
                                      float *dst)
{
    size_t i;
    float *re = dst, *im = dst + ncomplex;
    for (i = 0; i < ncomplex; ++i) {
        re[i] = src[2 * i];
        im[i] = src[2 * i + 1];
    }
}

/* Pack one c128 dense [144][HS] block-diagonal inverse into c64 spatial-SoA
 * compact planes: re[72][HS] then im[72][HS] (slot order 2 x row-major 6x6).
 * Returns 1 on success, 0 if any site has nonzero off-diagonal 6x6 blocks. */
static int mixed_pack_inverse_soa(const void *src, void *dst, int64_t hs)
{
    const double *s = (const double *)src;
    float *re = (float *)dst;
    float *im = re + 72 * hs;
    int r, c;
    int64_t site;
    for (r = 0; r < 6; ++r)
        for (c = 6; c < 12; ++c) {
            const double *row = s + (size_t)(r * 12 + c) * (size_t)hs * 2u;
            for (site = 0; site < hs; ++site)
                if (row[2 * site] != 0.0 || row[2 * site + 1] != 0.0)
                    return 0;
        }
    for (r = 6; r < 12; ++r)
        for (c = 0; c < 6; ++c) {
            const double *row = s + (size_t)(r * 12 + c) * (size_t)hs * 2u;
            for (site = 0; site < hs; ++site)
                if (row[2 * site] != 0.0 || row[2 * site + 1] != 0.0)
                    return 0;
        }
    for (r = 0; r < 12; ++r) {
        int c0 = (r < 6) ? 0 : 6;
        int c1 = (r < 6) ? 6 : 12;
        for (c = c0; c < c1; ++c) {
            int slot = (r < 6) ? (r * 6 + c)
                               : (36 + (r - 6) * 6 + (c - 6));
            const double *row = s + (size_t)(r * 12 + c) * (size_t)hs * 2u;
            float *dr = re + (size_t)slot * hs;
            float *di = im + (size_t)slot * hs;
            for (site = 0; site < hs; ++site) {
                dr[site] = (float)row[2 * site];
                di[site] = (float)row[2 * site + 1];
            }
        }
    }
    return 1;
}

/* Pack one c128 dense [144][HS] block-diagonal inverse into c64 site-major
 * [HS][72] (2x6x6 blocks per site).  Returns 1 on success, 0 if any site has
 * nonzero off-diagonal 6x6 blocks (caller falls back to c128 path). */
static int mixed_pack_inverse_sm(const void *src, void *dst, int64_t hs)
{
    enum { BS = 64 };
    const double *s = (const double *)src;
    float *d = (float *)dst;
    float *tmp = (float *)malloc((size_t)BS * 72u * 2u * sizeof(float));
    int64_t base;
    if (tmp == 0) return 0;
    for (base = 0; base < hs; base += BS) {
        int n = (int)((hs - base < BS) ? (hs - base) : BS);
        int r, c, site;
        for (r = 0; r < 6; ++r) {
            for (c = 6; c < 12; ++c) {
                const double *row = s + (size_t)(r * 12 + c) * (size_t)hs * 2u;
                for (site = 0; site < n; ++site) {
                    if (row[2 * (base + site)] != 0.0 ||
                        row[2 * (base + site) + 1] != 0.0) {
                        free(tmp); return 0;
                    }
                }
            }
        }
        for (r = 6; r < 12; ++r) {
            for (c = 0; c < 6; ++c) {
                const double *row = s + (size_t)(r * 12 + c) * (size_t)hs * 2u;
                for (site = 0; site < n; ++site) {
                    if (row[2 * (base + site)] != 0.0 ||
                        row[2 * (base + site) + 1] != 0.0) {
                        free(tmp); return 0;
                    }
                }
            }
        }
        for (r = 0; r < 6; ++r) {
            for (c = 0; c < 6; ++c) {
                const double *row = s + (size_t)(r * 12 + c) * (size_t)hs * 2u;
                int slot = r * 6 + c;
                for (site = 0; site < n; ++site) {
                    tmp[(site * 72 + slot) * 2] =
                        (float)row[2 * (base + site)];
                    tmp[(site * 72 + slot) * 2 + 1] =
                        (float)row[2 * (base + site) + 1];
                }
            }
        }
        for (r = 6; r < 12; ++r) {
            for (c = 6; c < 12; ++c) {
                const double *row = s + (size_t)(r * 12 + c) * (size_t)hs * 2u;
                int slot = 36 + (r - 6) * 6 + (c - 6);
                for (site = 0; site < n; ++site) {
                    tmp[(site * 72 + slot) * 2] =
                        (float)row[2 * (base + site)];
                    tmp[(site * 72 + slot) * 2 + 1] =
                        (float)row[2 * (base + site) + 1];
                }
            }
        }
        memcpy(d + base * 72 * 2, tmp,
               (size_t)n * 72u * 2u * sizeof(float));
    }
    free(tmp);
    return 1;
}

/* Transpose cached c64 site-major compact inverse [hs][72] into row-major
 * compact [72][hs] for the shared batch Clover kernel (exact bit copy of the
 * cached float values). */
static int mixed_transpose_inverse_sm_to_rm(const void *src, void *dst,
                                            int64_t hs)
{
    const float *s = (const float *)src;
    float *d = (float *)dst;
    int64_t site;
    int slot;
    if (hs <= 0) return 0;
    {
        enum { SBLK = 16 };
        float tile[SBLK * 72 * 2];
        int64_t sb;
        for (sb = 0; sb < hs; sb += SBLK) {
            int64_t n = (hs - sb < SBLK) ? (hs - sb) : SBLK;
            int64_t j;
            memcpy(tile, s + (size_t)sb * 72u * 2u,
                   (size_t)n * 72u * 2u * sizeof(float));
            for (slot = 0; slot < 72; ++slot) {
                float *drow = d + (size_t)slot * (size_t)hs * 2u;
                for (j = 0; j < n; ++j) {
                    drow[2 * (sb + j)] = tile[(size_t)j * 72u * 2u + 2 * slot];
                    drow[2 * (sb + j) + 1] =
                        tile[(size_t)j * 72u * 2u + 2 * slot + 1];
                }
            }
        }
    }
    return 1;
}

/* Pack one c64 dense-compact [12][12][hs] block-diagonal Clover matrix into
 * c64 site-major [hs][72] (two 6x6 blocks per site, re/im interleaved as
 * qsw_c64).  Returns 1 on success, 0 if an off-block entry is nonzero (caller
 * falls back to the dense path), -1 on allocation failure. */
static int pack_clover_sm_c64(const void *src, int64_t hs, void **out)
{
    const qsw_c64 *s = (const qsw_c64 *)src;
    qsw_c64 *d;
    int64_t site;
    int r, c;
    *out = 0;
    if (hs <= 0) return 0;
    for (r = 0; r < 6; ++r)
        for (c = 6; c < 12; ++c)
            for (site = 0; site < hs; ++site) {
                const qsw_c64 v = s[(int64_t)(r * 12 + c) * hs + site];
                if (v.re != 0.0f || v.im != 0.0f) return 0;
            }
    for (r = 6; r < 12; ++r)
        for (c = 0; c < 6; ++c)
            for (site = 0; site < hs; ++site) {
                const qsw_c64 v = s[(int64_t)(r * 12 + c) * hs + site];
                if (v.re != 0.0f || v.im != 0.0f) return 0;
            }
    d = (qsw_c64 *)malloc((size_t)hs * 72u * sizeof(qsw_c64));
    if (d == 0) return -1;
    for (site = 0; site < hs; ++site) {
        qsw_c64 *dst = d + site * 72;
        for (r = 0; r < 6; ++r)
            for (c = 0; c < 6; ++c)
                dst[r * 6 + c] = s[(int64_t)(r * 12 + c) * hs + site];
        for (r = 6; r < 12; ++r)
            for (c = 6; c < 12; ++c)
                dst[36 + (r - 6) * 6 + (c - 6)] =
                    s[(int64_t)(r * 12 + c) * hs + site];
    }
    *out = d;
    return 1;
}

static void cast_c64_to_c128(const void *src, void *dst, int64_t n)
{
    const float *s = (const float *)src;
    double *d = (double *)dst;
    int64_t i;
    for (i = 0; i < n; ++i) {
        d[2 * i] = (double)s[2 * i];
        d[2 * i + 1] = (double)s[2 * i + 1];
    }
}

/* Precompute reconstructed 9-row gauge slices for the phase-1 high-time
 * boundary (both source parities): layout [2][9][Ft] c64 with Ft=X*Y*Z.
 * Replaces 6 strided gathers + gauge_recon per time chunk with one DMA. */
static int mixed_build_time_gauge(const QswBase *b, const char *g64,
                                  void **out, size_t *out_bytes)
{
    int X = b->dims[0], Y = b->dims[1], Z = b->dims[2];
    int Ht = b->dims[3] / 2;
    int64_t Ft = (int64_t)X * Y * Z;
    int64_t HS = b->half_sites;
    size_t bytes;
    qsw_c64 *cache;
    int sp;
    int64_t pos;
    *out = 0;
    *out_bytes = 0;
    if (Ht <= 0 || Ft <= 0 || HS <= 0) return 1;
    bytes = 2u * 9u * (size_t)Ft * sizeof(qsw_c64);
    cache = (qsw_c64 *)malloc(bytes);
    if (cache == 0) return 0;
    for (sp = 0; sp < 2; ++sp) {
        for (pos = 0; pos < Ft; ++pos) {
            int64_t base_hi = pos * Ht + (Ht - 1);
            qsw_c64 u[6];
            qsw_c64 *dst = cache + (int64_t)sp * 9 * Ft + pos;
            qsw_c64 c6, c7, c8, p;
            int c;
            for (c = 0; c < 6; ++c) {
                int64_t slot = (int64_t)(sp * 36 + (c / 3) * 12 +
                                         (c % 3) * 4 + 3);
                u[c] = ((const qsw_c64 *)g64)[slot * HS + base_hi];
                dst[(int64_t)c * Ft] = u[c];
            }
            c6.re = u[1].re * u[5].re - u[1].im * u[5].im;
            c6.im = u[1].re * u[5].im + u[1].im * u[5].re;
            p.re = u[2].re * u[4].re - u[2].im * u[4].im;
            p.im = u[2].re * u[4].im + u[2].im * u[4].re;
            c6.re -= p.re; c6.im -= p.im;
            c7.re = u[2].re * u[3].re - u[2].im * u[3].im;
            c7.im = u[2].re * u[3].im + u[2].im * u[3].re;
            p.re = u[0].re * u[5].re - u[0].im * u[5].im;
            p.im = u[0].re * u[5].im + u[0].im * u[5].re;
            c7.re -= p.re; c7.im -= p.im;
            c8.re = u[0].re * u[4].re - u[0].im * u[4].im;
            c8.im = u[0].re * u[4].im + u[0].im * u[4].re;
            p.re = u[1].re * u[3].re - u[1].im * u[3].im;
            p.im = u[1].re * u[3].im + u[1].im * u[3].re;
            c8.re -= p.re; c8.im -= p.im;
            dst[6 * Ft].re = c6.re; dst[6 * Ft].im = -c6.im;
            dst[7 * Ft].re = c7.re; dst[7 * Ft].im = -c7.im;
            dst[8 * Ft].re = c8.re; dst[8 * Ft].im = -c8.im;
        }
    }
    *out = cache;
    *out_bytes = bytes;
    return 1;
}

typedef struct {
    int valid;
    int dtype;
    const void *gauge;
    const void *ce;
    const void *co;
    const void *cei;
    const void *coi;
    int64_t half_sites;
    int dims[4];
    void *sm_ee;
    void *sm_oo;
    void *sm_eei;
    void *sm_ooi;
    void *g64;
    void *tgc;
    size_t tgc_bytes;
} QswWideMgCache;
static QswWideMgCache g_wide_mg_cache;

static void wide_mg_cache_clear(void)
{
    free(g_wide_mg_cache.g64);
    free(g_wide_mg_cache.sm_ee);
    free(g_wide_mg_cache.sm_oo);
    free(g_wide_mg_cache.sm_eei);
    free(g_wide_mg_cache.sm_ooi);
    free(g_wide_mg_cache.tgc);
    memset(&g_wide_mg_cache, 0, sizeof(g_wide_mg_cache));
}

static int mixed_prepare_cache(const QswBase *b, const void *gauge,
                               const void *ce, const void *co,
                               const void *cei, const void *coi)
{
    size_t gauge_n, clover_n;
    if (b->half_sites <= 0 || b->half_sites > QSW_MIXED_MAX_SITES)
        return QSW_STATUS_UNSUPPORTED;
    if (g_mixed_cache.valid &&
        g_mixed_cache.gauge == gauge && g_mixed_cache.ce == ce &&
        g_mixed_cache.co == co && g_mixed_cache.cei == cei &&
        g_mixed_cache.coi == coi &&
        g_mixed_cache.half_sites == b->half_sites &&
        memcmp(g_mixed_cache.dims, b->dims, sizeof(b->dims)) == 0) {
        return QSW_STATUS_OK;
    }
    mixed_cache_clear();
    gauge_n = (size_t)(72 * b->half_sites);
    clover_n = (size_t)(144 * b->half_sites);
    g_mixed_cache.gauge_bytes = gauge_n * sizeof(float) * 2;
    g_mixed_cache.clover_bytes = clover_n * sizeof(float) * 2;
    g_mixed_cache.sm_bytes = (size_t)(72 * b->half_sites) * sizeof(float) * 2;
    g_mixed_cache.g64 = malloc(g_mixed_cache.gauge_bytes);
    g_mixed_cache.ce64 = malloc(g_mixed_cache.clover_bytes);
    g_mixed_cache.co64 = malloc(g_mixed_cache.clover_bytes);
    g_mixed_cache.cei_sm = malloc(g_mixed_cache.sm_bytes);
    g_mixed_cache.coi_sm = malloc(g_mixed_cache.sm_bytes);
    g_mixed_cache.g64_soa = malloc(g_mixed_cache.gauge_bytes);
    g_mixed_cache.cei_soa = malloc(g_mixed_cache.sm_bytes);
    g_mixed_cache.coi_soa = malloc(g_mixed_cache.sm_bytes);
    if (g_mixed_cache.g64 == 0 || g_mixed_cache.ce64 == 0 ||
        g_mixed_cache.co64 == 0 || g_mixed_cache.cei_sm == 0 ||
        g_mixed_cache.coi_sm == 0 || g_mixed_cache.g64_soa == 0 ||
        g_mixed_cache.cei_soa == 0 || g_mixed_cache.coi_soa == 0) {
        mixed_cache_clear();
        return QSW_STATUS_UNSUPPORTED;
    }
    mixed_cast_c128_to_c64(gauge, g_mixed_cache.g64, gauge_n);
    if (b->grid[3] > 1) {
        if (!mixed_build_time_gauge(b, (const char *)g_mixed_cache.g64,
                                    &g_mixed_cache.time_gauge,
                                    &g_mixed_cache.time_gauge_bytes)) {
            mixed_cache_clear();
            return QSW_STATUS_MEMORY;
        }
        g_time_gauge_cache = g_mixed_cache.time_gauge;
        g_time_gauge_owner = g_mixed_cache.g64;
    }
    mixed_cast_c128_to_c64(ce, g_mixed_cache.ce64, clover_n);
    mixed_cast_c128_to_c64(co, g_mixed_cache.co64, clover_n);
    if (!mixed_pack_inverse_sm(cei, g_mixed_cache.cei_sm, b->half_sites) ||
        !mixed_pack_inverse_sm(coi, g_mixed_cache.coi_sm, b->half_sites)) {
        mixed_cache_clear();
        return QSW_STATUS_UNSUPPORTED;
    }
    mixed_float_to_soa_planes((const float *)g_mixed_cache.g64, gauge_n,
                              (float *)g_mixed_cache.g64_soa);
    if (!mixed_pack_inverse_soa(cei, g_mixed_cache.cei_soa, b->half_sites) ||
        !mixed_pack_inverse_soa(coi, g_mixed_cache.coi_soa, b->half_sites)) {
        free(g_mixed_cache.g64_soa); g_mixed_cache.g64_soa = 0;
        free(g_mixed_cache.cei_soa); g_mixed_cache.cei_soa = 0;
        free(g_mixed_cache.coi_soa); g_mixed_cache.coi_soa = 0;
    } else if (b->grid[1] == 1 && b->grid[2] == 1) {
        g_mixed_cache.simd_ready = 1;
    }
    g_mixed_cache.valid = 1;
    g_mixed_cache.gauge = gauge;
    g_mixed_cache.ce = ce;
    g_mixed_cache.co = co;
    g_mixed_cache.cei = cei;
    g_mixed_cache.coi = coi;
    g_mixed_cache.half_sites = b->half_sites;
    memcpy(g_mixed_cache.dims, b->dims, sizeof(b->dims));
    return QSW_STATUS_OK;
}

static void mixed_init_slot(int slot, const QswSetState *base,
                            const int32_t *p, int max_iter, double atol)
{
    QswSetState *t = &g_sets[slot];
    memset(t, 0, sizeof(*t));
    t->valid = 1;
    t->dtype = QSW_LAT_C64;
    t->parity = p[QSW_PARITY];
    t->plan = 1;
    t->max_iter = max_iter;
    memcpy(t->dims, base->dims, sizeof(t->dims));
    t->half_sites = base->half_sites;
    t->mass = base->mass;
    t->atol = atol;
    t->csw = base->csw;
    t->sigma = base->sigma;
    memcpy(t->level_atol, base->level_atol, sizeof(t->level_atol));
    memcpy(t->phase, base->phase, sizeof(t->phase));
    g_iterations[slot] = 0;
}

/* Spatial-SoA SIMD c64 Clover BiCGStab for the mixed-precision driver.
 * The caller's full compact RHS/out are interleaved c64; prepare and final
 * reconstruction use the existing interleaved kernels, while the Krylov loop
 * runs entirely on SoA planes using floatv8 dslash/Clover kernels and the
 * same double-precision scalar/unpacked arithmetic as the legacy loop. */
static int clover_bistabcg_soa_c64_impl(
    const QswBase *b128, const void *g64_int, const void *g64_soa,
    const void *ee_sm, const void *oo_sm,
    const void *ee_soa, const void *oo_soa,
    const void *fermion_in, void *fermion_out, int max_iter, double atol,
    int *iterations_out)
{
    QswBase bI, bS;
    int64_t len;
    size_t vec_bytes;
    void *mem = 0, *rm = 0;
    float *xre, *xim, *rsre, *rsim, *rre, *rim, *rtre, *rtim;
    float *pre, *pim, *vre, *vim, *sre, *sim, *tre, *tim, *tmpre, *tmpim;
    void *b__o, *rhs_sym, *x_o_int, *tmp_e, *tmp_sum;
    qsw_acc zero = qc_make(0.0, 0.0), norm2, rho, denom, ts, tt;
    qsw_acc rho_prev = qc_make(1.0, 0.0), alpha_s = zero, omega_s = zero;
    double bnorm2, tol2, tol, eps = (double)FLT_EPSILON;
    double kappa2;
    int iter, iterations = 0, status = QSW_STATUS_OK;
    int64_t k;
    int prof = host_clover_prof_on();
    double tp0 = prof ? host_prof_now() : 0.0;
    double tprof_d = 0.0, tprof_c = 0.0, tprof_v = 0.0, tprof_t = 0.0;
    if (b128 == 0 || g64_int == 0 || g64_soa == 0 || ee_sm == 0 ||
        oo_sm == 0 || ee_soa == 0 || oo_soa == 0 || fermion_in == 0 ||
        fermion_out == 0 || max_iter <= 0 || atol <= 0.0 ||
        iterations_out == 0)
        return QSW_STATUS_INVALID;
    if (b128->half_sites <= 0) return QSW_STATUS_INVALID;
    len = b128->half_sites * 12;
    vec_bytes = (size_t)len * 8u;
    bI = *b128;
    bI.dtype = QSW_LAT_C64;
    bI.gauge = g64_int;
    bS = bI;
    bS.gauge = g64_soa;
    kappa2 = bI.kappa * bI.kappa;
    mem = calloc(1u, vec_bytes * 9u);
    rm = malloc(vec_bytes * 5u);
    if (mem == 0 || rm == 0) {
        free(mem); free(rm);
        return QSW_STATUS_MEMORY;
    }
    xre = (float *)mem;
    xim = xre + len;
    tmpim = xim; /* placeholder; real assignment below */
    {
        char *base = (char *)mem;
        vre = (float *)(base + 0 * vec_bytes);
        vim = vre + len;
        /* vector layout: [0]x_o [1]r [2]r_tilde [3]pvec [4]v [5]sv [6]tv
         * [7]tmp [8]rhs_sym */
        xre = (float *)(base + 0 * vec_bytes);
        xim = xre + len;
        rre = (float *)(base + 1 * vec_bytes); rim = rre + len;
        rtre = (float *)(base + 2 * vec_bytes); rtim = rtre + len;
        pre = (float *)(base + 3 * vec_bytes); pim = pre + len;
        vre = (float *)(base + 4 * vec_bytes); vim = vre + len;
        sre = (float *)(base + 5 * vec_bytes); sim = sre + len;
        tre = (float *)(base + 6 * vec_bytes); tim = tre + len;
        tmpre = (float *)(base + 7 * vec_bytes); tmpim = tmpre + len;
        rsre = (float *)(base + 8 * vec_bytes); rsim = rsre + len;
    }
    {
        char *rb = (char *)rm;
        b__o = rb + 0 * vec_bytes;
        rhs_sym = rb + 1 * vec_bytes;
        x_o_int = rb + 2 * vec_bytes;
        tmp_e = rb + 3 * vec_bytes;
        tmp_sum = rb + 4 * vec_bytes;
    }
    status = clover_prepare_compact(&bI, b__o, fermion_in, g64_int,
                                    ee_sm, 2, tmp_e, tmp_sum);
    if (status != QSW_STATUS_OK) goto done;
    status = spawn_clover_apply_ex(&bI, 0, oo_sm, b__o, 0, rhs_sym,
                                   0.0, 2);
    if (status != QSW_STATUS_OK) goto done;
    for (k = 0; k < len; ++k) {
        const qsw_c64 *src = (const qsw_c64 *)rhs_sym + k;
        rsre[k] = src->re; rsim[k] = src->im;
        rre[k] = src->re; rim[k] = src->im;
        rtre[k] = src->re; rtim[k] = src->im;
    }
    /* r vector equals rhs_sym; use vector slot 1 as r, slot 8 as copy for dot */
    status = soa_dot_op(QSW_LAT_C64, len, rre, rre, &norm2);
    if (status != QSW_STATUS_OK) goto done;
    if (prof && getenv("PYQSW_SIMD_DBG") != 0) {
        qsw_acc nold;
        double maxd_d = 0.0, maxd_c = 0.0, nd = 0.0, nc = 0.0;
        status = dot_op(QSW_LAT_C64, len, rhs_sym, rhs_sym, &nold);
        if (status != QSW_STATUS_OK) goto done;
        fprintf(stderr, "PYQSW::SIMD_DBG dot_soa=%.6e dot_old=%.6e\n",
                norm2.re, nold.re);
        status = spawn_dslash_soa_c64(&bS, 0, 0, tmpre, rre);
        if (status == QSW_STATUS_OK)
            status = spawn_dslash(&bI, 0, 0, tmp_sum, rhs_sym);
        if (status == QSW_STATUS_OK) {
            for (k = 0; k < len; ++k) {
                const qsw_c64 *o = (const qsw_c64 *)tmp_sum + k;
                double dr = (double)tmpre[k] - o->re;
                double di = (double)tmpim[k] - o->im;
                double d = dr * dr + di * di;
                if (d > maxd_d) maxd_d = d;
                nd += (double)o->re * o->re + (double)o->im * o->im;
            }
            fprintf(stderr, "PYQSW::SIMD_DBG dslash maxd=%.3e norm=%.3e rel=%.3e\n",
                    sqrt(maxd_d), sqrt(nd), sqrt(maxd_d) / (sqrt(nd) + 1e-30));
        }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_soa_c64(&bS, 0, ee_soa, rre, 0,
                                                tmpre, 0.0);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_ex(&bI, 0, ee_sm, rhs_sym, 0,
                                           tmp_sum, 0.0, 2);
        if (status == QSW_STATUS_OK) {
            for (k = 0; k < len; ++k) {
                const qsw_c64 *o = (const qsw_c64 *)tmp_sum + k;
                double dr = (double)tmpre[k] - o->re;
                double di = (double)tmpim[k] - o->im;
                double d = dr * dr + di * di;
                if (d > maxd_c) maxd_c = d;
                nc += (double)o->re * o->re + (double)o->im * o->im;
            }
            fprintf(stderr, "PYQSW::SIMD_DBG clover maxd=%.3e norm=%.3e rel=%.3e\n",
                    sqrt(maxd_c), sqrt(nc), sqrt(maxd_c) / (sqrt(nc) + 1e-30));
        }
        if (status != QSW_STATUS_OK) goto done;
    }
    bnorm2 = norm2.re > 0.0 ? norm2.re : 0.0;
    tol = 4.0 * eps;
    if (atol > tol) tol = atol;
    tol2 = tol * tol * bnorm2;
    if (bnorm2 == 0.0) {
        memset(x_o_int, 0, vec_bytes);
        goto reconstruct;
    }
    for (iter = 0; iter < max_iter; ++iter) {
        qsw_acc beta = zero, neg_alpha, neg_omega;
        status = soa_dot_op(QSW_LAT_C64, len, rtre, rre, &rho);
        if (status != QSW_STATUS_OK) goto done;
        if (iter == 0) {
            if (prof) tprof_t = host_prof_now();
        status = soa_vec_op(QSW_LAT_C64, len, 4, rre, pre, vre, pre,
                                zero, omega_s, zero);
        if (prof) { tprof_v += host_prof_now() - tprof_t; }
        } else {
            qsw_acc rp = qc_div(rho, rho_prev);
            qsw_acc aw = qc_div(alpha_s, omega_s);
            beta = qc_mul(rp, aw);
            if (prof) tprof_t = host_prof_now();
            status = soa_vec_op(QSW_LAT_C64, len, 4, rre, pre, vre, pre,
                                zero, omega_s, beta);
            if (prof) { tprof_v += host_prof_now() - tprof_t; }
        }
        if (status != QSW_STATUS_OK) goto done;
        rho_prev = rho;
        if (prof) tprof_t = host_prof_now();
        status = spawn_dslash_soa_c64(&bS, 0, 0, tmpre, pre);
        if (prof) { tprof_d += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_soa_c64(&bS, 0, ee_soa, tmpre, 0,
                                                tmpre, 0.0);
        if (prof) { tprof_c += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_dslash_soa_c64(&bS, 1, 0, vre, tmpre);
        if (prof) { tprof_d += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_soa_c64(&bS, 2, oo_soa, pre,
                                                vre, vre, kappa2);
        if (prof) { tprof_c += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status != QSW_STATUS_OK) goto done;
        status = soa_dot_op(QSW_LAT_C64, len, rtre, vre, &denom);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_abs2(denom) == 0.0) break;
        alpha_s = qc_div(rho, denom);
        neg_alpha = qc_neg(alpha_s);
        status = soa_vec2_dot_op(QSW_LAT_C64, len, sre, rre, vre,
                                 neg_alpha, &norm2);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_finite(norm2) && norm2.re <= tol2) {
            status = soa_vec_op(QSW_LAT_C64, len, 2, xre, pre, 0, xre,
                                alpha_s, zero, zero);
            if (status != QSW_STATUS_OK) goto done;
            iterations = iter + 1;
            break;
        }
        if (prof) tprof_t = host_prof_now();
        status = spawn_dslash_soa_c64(&bS, 0, 0, tmpre, sre);
        if (prof) { tprof_d += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_soa_c64(&bS, 0, ee_soa, tmpre, 0,
                                                tmpre, 0.0);
        if (prof) { tprof_c += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_dslash_soa_c64(&bS, 1, 0, tre, tmpre);
        if (prof) { tprof_d += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_soa_c64(&bS, 2, oo_soa, sre,
                                                tre, tre, kappa2);
        if (prof) { tprof_c += host_prof_now() - tprof_t; tprof_t = host_prof_now(); }
        if (status != QSW_STATUS_OK) goto done;
        status = soa_dot2_op(QSW_LAT_C64, len, tre, sre, &ts, &tt);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_abs2(tt) == 0.0) break;
        omega_s = qc_div(ts, tt);
        neg_omega = qc_neg(omega_s);
        status = soa_vec2_dot_op(QSW_LAT_C64, len, rre, sre, tre,
                                 neg_omega, &norm2);
        if (status != QSW_STATUS_OK) goto done;
        status = soa_vec_op(QSW_LAT_C64, len, 3, xre, pre, sre, xre,
                            alpha_s, omega_s, zero);
        if (status != QSW_STATUS_OK) goto done;
        iterations = iter + 1;
        if (!qc_finite(norm2)) break;
        if (norm2.re <= tol2) break;
        if (qc_abs2(alpha_s) == 0.0 || qc_abs2(omega_s) == 0.0) break;
    }
reconstruct:
    for (k = 0; k < len; ++k) {
        qsw_c64 *dst = (qsw_c64 *)x_o_int + k;
        dst->re = xre[k]; dst->im = xim[k];
    }
    status = spawn_dslash(&bI, 0, 0, tmp_e, x_o_int);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(QSW_LAT_C64, len, tmp_sum, fermion_in);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_add_scaled(QSW_LAT_C64, len, tmp_sum, tmp_sum, tmp_e,
                            qc_make(bI.kappa, 0.0));
    if (status != QSW_STATUS_OK) goto done;
    status = spawn_clover_apply_ex(&bI, 0, ee_sm, tmp_sum, 0,
                                   fermion_out, 0.0, 2);
    if (status != QSW_STATUS_OK) goto done;
    memcpy((char *)fermion_out + vec_bytes, x_o_int, vec_bytes);
    *iterations_out = iterations;
done:
    if (prof) {
        double totp = host_prof_now() - tp0;
        fprintf(stderr,
                "PYQSW::CLOVER_SIMD its=%d total=%.3f dslash=%.3f "
                "clover=%.3f vec=%.3f other=%.3f status=%d\n",
                iterations, totp, tprof_d, tprof_c, tprof_v,
                totp - tprof_d - tprof_c - tprof_v, status);
    }
    free(mem);
    free(rm);
    (void)rsim; (void)pim; (void)vim; (void)sim; (void)tim; (void)tmpim;
    return status;
}

static int clover_bistabcg_mixed_impl(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo, long long clover_ee_inv,
    long long clover_oo_inv, long long set_ptrs, long long params,
    const QswBase *b, int max_iter, double atol, int slot)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswSetState save27, save28;
    int save_it27, save_it28;
    size_t nvec = (size_t)b->half_sites * 12u;
    size_t full128 = 2u * nvec * 16u;
    size_t full64 = 2u * nvec * 8u;
    void *x = 0, *chk = 0, *r = 0, *rhs64 = 0, *d64 = 0;
    int32_t p64[QSW_PARAMS_SIZE];
    double first_atol = 1e-4, corr_atol = 1e-5, bnorm, accept_rel;
    double target_tol;
    int max_rounds = 4, round, total_it = 0;
    int rel_valid = 0;
    double last_rnorm = 0.0, last_rel = 0.0;
    int status = QSW_STATUS_OK;
    const char *e;
    qsw_acc b2, res2;
    if (max_iter <= 0 || atol <= 0.0 || b == 0) return QSW_STATUS_UNSUPPORTED;
    if (p[QSW_USE_INITIAL_GUESS] != 0) return QSW_STATUS_UNSUPPORTED;
    status = mixed_prepare_cache(b, (const void *)(intptr_t)gauge,
                                 (const void *)(intptr_t)clover_ee,
                                 (const void *)(intptr_t)clover_oo,
                                 (const void *)(intptr_t)clover_ee_inv,
                                 (const void *)(intptr_t)clover_oo_inv);
    if (status != QSW_STATUS_OK) return status;
    e = getenv("PYQSW_CLOVER_MIXED_FIRST_ATOL");
    if (e != 0 && e[0] != 0) {
        double v = strtod(e, 0);
        if (v > 0.0 && isfinite(v)) first_atol = v;
    }
    e = getenv("PYQSW_CLOVER_MIXED_CORR_ATOL");
    if (e != 0 && e[0] != 0) {
        double v = strtod(e, 0);
        if (v > 0.0 && isfinite(v)) corr_atol = v;
    }
    e = getenv("PYQSW_CLOVER_MIXED_MAX_ROUNDS");
    if (e != 0 && e[0] != 0) {
        int v = atoi(e);
        if (v >= 1 && v <= 8) max_rounds = v;
    }
    x = calloc(1, full128);
    chk = malloc(full128);
    r = malloc(full128);
    rhs64 = malloc(full64);
    d64 = calloc(1, full64);
    if (x == 0 || chk == 0 || r == 0 || rhs64 == 0 || d64 == 0) {
        free(x); free(chk); free(r); free(rhs64); free(d64);
        return QSW_STATUS_UNSUPPORTED;
    }
    g_sm_ee_inv = g_mixed_cache.cei_sm;
    g_sm_oo_inv = g_mixed_cache.coi_sm;
    g_sm_active = 1;
    memcpy(&save27, &g_sets[27], sizeof(save27));
    memcpy(&save28, &g_sets[28], sizeof(save28));
    save_it27 = g_iterations[27];
    save_it28 = g_iterations[28];
    mixed_init_slot(27, &g_sets[slot], p, max_iter, first_atol);
    mixed_init_slot(28, &g_sets[slot], p, max_iter, corr_atol);
    memcpy(p64, p, sizeof(p64));
    p64[QSW_DATA_TYPE] = QSW_LAT_C64;
    p64[QSW_SET_PLAN] = 1;
    p64[QSW_USE_INITIAL_GUESS] = 0;

    status = dot_op(QSW_LAT_C128, (int64_t)(2u * nvec),
                    (const void *)(intptr_t)fermion_in,
                    (const void *)(intptr_t)fermion_in, &b2);
    if (status != QSW_STATUS_OK) goto cleanup;
    bnorm = sqrt(b2.re > 0.0 ? b2.re : 0.0);
    accept_rel = atol * ((bnorm > 1.0) ? bnorm : 1.0);

    for (round = 0; round < max_rounds; ++round) {
        double rnorm, rel;
        int iters;
        if (round > 0) {
            status = applyCloverDiracQsw(
                (long long)(intptr_t)chk, (long long)(intptr_t)x,
                gauge, clover_ee, clover_oo, clover_ee_inv,
                clover_oo_inv, set_ptrs, params);
            if (status != QSW_STATUS_OK) goto cleanup;
            status = vec_add_scaled(QSW_LAT_C128, (int64_t)(2u * nvec),
                                    r, (const void *)(intptr_t)fermion_in,
                                    chk, qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto cleanup;
            status = dot_op(QSW_LAT_C128, (int64_t)(2u * nvec), r, r, &res2);
            if (status != QSW_STATUS_OK) goto cleanup;
            rnorm = sqrt(res2.re > 0.0 ? res2.re : 0.0);
            rel = rnorm / (bnorm > 1e-300 ? bnorm : 1e-300);
            if (!isfinite(rnorm) || !isfinite(rel) || rnorm <= accept_rel) {
                rel_valid = 1;
                last_rnorm = rnorm;
                last_rel = rel;
                break;
            }
        }
        if (round == 0) {
            mixed_cast_c128_to_c64((const void *)(intptr_t)fermion_in,
                                   rhs64, 2u * nvec);
            p64[QSW_SET_INDEX] = 27;
        } else {
            mixed_cast_c128_to_c64(r, rhs64, 2u * nvec);
            p64[QSW_SET_INDEX] = 28;
        }
        memset(d64, 0, full64);
        {
            const char *simd_env = getenv("PYQSW_CLOVER_SIMD");
            int use_simd = g_mixed_cache.simd_ready &&
                simd_env != 0 && simd_env[0] == '1';
            /* Spatial-SoA floatv8 solver: numerically verified but slower
             * than the legacy c64 kernels on L24 because those are bandwidth
             * bound and SoA vec/dot is scalar; opt-in via PYQSW_CLOVER_SIMD=1. */
            if (use_simd) {
                int its_simd = 0;
                status = clover_bistabcg_soa_c64_impl(
                    b, g_mixed_cache.g64, g_mixed_cache.g64_soa,
                    g_mixed_cache.cei_sm, g_mixed_cache.coi_sm,
                    g_mixed_cache.cei_soa, g_mixed_cache.coi_soa,
                    rhs64, d64, max_iter,
                    round == 0 ? first_atol : corr_atol, &its_simd);
                if (status != QSW_STATUS_OK) goto cleanup;
                iters = its_simd;
            } else {
                status = applyCloverBistabCgQsw(
                    (long long)(intptr_t)d64, (long long)(intptr_t)rhs64,
                    (long long)(intptr_t)g_mixed_cache.g64,
                    (long long)(intptr_t)g_mixed_cache.ce64,
                    (long long)(intptr_t)g_mixed_cache.co64,
                    (long long)(intptr_t)g_mixed_cache.cei_sm,
                    (long long)(intptr_t)g_mixed_cache.coi_sm,
                    set_ptrs, (long long)(intptr_t)p64);
                if (status != QSW_STATUS_OK) goto cleanup;
                iters = g_iterations[p64[QSW_SET_INDEX]];
            }
        }
        total_it += iters;
        {
            size_t i;
            const float *src = (const float *)d64;
            double *dst = (double *)x;
            for (i = 0; i < 2u * nvec; ++i) {
                dst[2 * i] += (double)src[2 * i];
                dst[2 * i + 1] += (double)src[2 * i + 1];
            }
        }
        if (round == max_rounds - 1) {
            /* final residual check below after loop exit */
        }
    }
    /* Reuse the converged round residual when x was not updated after it;
     * otherwise compute the final c128 true residual for fail-closed check. */
    if (!rel_valid) {
        status = applyCloverDiracQsw(
            (long long)(intptr_t)chk, (long long)(intptr_t)x,
            gauge, clover_ee, clover_oo, clover_ee_inv,
            clover_oo_inv, set_ptrs, params);
        if (status != QSW_STATUS_OK) goto cleanup;
        status = vec_add_scaled(QSW_LAT_C128, (int64_t)(2u * nvec), r,
                                (const void *)(intptr_t)fermion_in, chk,
                                qc_make(-1.0, 0.0));
        if (status != QSW_STATUS_OK) goto cleanup;
        status = dot_op(QSW_LAT_C128, (int64_t)(2u * nvec), r, r, &res2);
        if (status != QSW_STATUS_OK) goto cleanup;
        last_rnorm = sqrt(res2.re > 0.0 ? res2.re : 0.0);
        last_rel = last_rnorm / (bnorm > 1e-300 ? bnorm : 1e-300);
    }
    {
        double rnorm = last_rnorm;
        double rel = last_rel;
        target_tol = atol;
        if (!isfinite(rnorm) || !isfinite(rel) || rnorm > accept_rel) {
            if (!(g_mg_null_relax && isfinite(rnorm) && isfinite(rel))) {
                fprintf(stderr,
                        "PYQSW::CLOVER_BISTABCG:\n "
                        "true residual %.6e exceeds tolerance %.6e "
                        "(relative %.6e)\n",
                        rnorm, accept_rel, rel);
                status = QSW_STATUS_INTERNAL;
            }
        }
    }
    if (status == QSW_STATUS_OK) {
        memcpy((void *)(intptr_t)fermion_out, x, full128);
    }
    g_iterations[slot] = total_it;
cleanup:
    g_sm_active = 0;
    g_sm_ee_inv = 0;
    g_sm_oo_inv = 0;
    memcpy(&g_sets[27], &save27, sizeof(save27));
    memcpy(&g_sets[28], &save28, sizeof(save28));
    g_iterations[27] = save_it27;
    g_iterations[28] = save_it28;
    free(x); free(chk); free(r); free(rhs64); free(d64);
    (void)target_tol;
    return status;
}


/* ---------------- multi-RHS c64 Clover BiCGStab (M1/M2 core) ------------- */
/* Apply the odd-Schur M_sym operator to a batch of c64 compact vectors using
 * one shared site-major Clover inverse load per Clover apply; the two Wilson
 * dslash calls still use the existing single-RHS LDM kernels (batch dslash is
 * the next M1 step).  All vectors are RHS-major [B][12*half_sites], stride
 * len elements. */
static int clover_mrhs_msym_apply_c64(const QswBase *b,
                                      const void *ee_sm, const void *oo_sm,
                                      const void *in, void *out, void *tmp,
                                      int n_rhs, int64_t len,
                                      int compact_mode)
{
    size_t vec_bytes = (size_t)len * 8u;
    const char *in_b = (const char *)in;
    char *out_b = (char *)out;
    char *tmp_b = (char *)tmp;
    int status;
    (void)vec_bytes; (void)in_b; (void)out_b; (void)tmp_b;
    if (n_rhs > 1 && b->dtype == QSW_LAT_C64) {
        status = spawn_dslash_batch_c64(b, 0, 0, tmp, in, n_rhs, len);
    } else {
        int r;
        status = QSW_STATUS_OK;
        for (r = 0; r < n_rhs && status == QSW_STATUS_OK; ++r)
            status = spawn_dslash(b, 0, 0, tmp_b + (size_t)r * vec_bytes,
                                  in_b + (size_t)r * vec_bytes);
    }
    if (status != QSW_STATUS_OK) return status;
    status = spawn_clover_apply_batch(b, 0, ee_sm, tmp, 0, tmp, 0.0,
                                      n_rhs, len, compact_mode);
    if (status != QSW_STATUS_OK) return status;
    if (n_rhs > 1 && b->dtype == QSW_LAT_C64) {
        status = spawn_dslash_batch_c64(b, 1, 0, out, tmp, n_rhs, len);
    } else {
        int r;
        status = QSW_STATUS_OK;
        for (r = 0; r < n_rhs && status == QSW_STATUS_OK; ++r)
            status = spawn_dslash(b, 1, 0, out_b + (size_t)r * vec_bytes,
                                  tmp_b + (size_t)r * vec_bytes);
    }
    if (status != QSW_STATUS_OK) return status;
    return spawn_clover_apply_batch(b, 2, oo_sm, in, out, out,
                                    b->kappa * b->kappa, n_rhs, len,
                                    compact_mode);
}

/* Solve n_rhs c64 full-compact Clover systems in lockstep.  rhs_batch and
 * out_batch have layout [n_rhs][2][12*half_sites] (each RHS full compact:
 * even block then odd block).  active_in[r]==0 skips an already converged
 * RHS; iters_out receives the per-RHS BiCGStab iteration count. */
static int clover_mrhs_c64_solve(const QswBase *b64,
                                 const void *ee_sm, const void *oo_sm,
                                 int max_iter, double atol, int n_rhs,
                                 const void *rhs_batch, void *out_batch,
                                 int *iters_out,
                                 const unsigned char *active_in,
                                 int compact_mode, int planar_io,
                                 int planar_stride, int use_initial_guess)
{
    int64_t len = b64->half_sites * 12;
    size_t vec_bytes = (size_t)len * 8u;
    size_t batch_bytes = vec_bytes * (size_t)n_rhs;
    void *mem = 0, *x_o, *b__o, *rhs_sym, *rv, *r_tilde, *pvec, *v, *sv, *tv;
    char *base;
    unsigned char done[16];
    int r, iter, status = QSW_STATUS_OK;
    int planar_n = planar_stride > 0 ? planar_stride : n_rhs;
    int iter_count[16];
    double tol2[16], bnorm2[16], norm2_now[16];
    qsw_acc rho_prev[16], alpha_s[16], omega_s[16], beta_b[16];
    qsw_acc rho[16], den[16], neg_alpha[16], neg_omega[16];
    qsw_acc ts[16], tt[16];
    qsw_acc init_r2[16];
    double eps = (double)FLT_EPSILON;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 16 || max_iter <= 0 ||
        atol <= 0.0 || rhs_batch == 0 || out_batch == 0 ||
        (planar_stride > 0 && planar_stride < n_rhs))
        return QSW_STATUS_INVALID;
    {
        size_t work_need = batch_bytes * 9u;
        if (work_need <= (size_t)300u * 1024u * 1024u) {
            static void *ws_mem = 0;
            static size_t ws_bytes = 0;
            if (ws_bytes < work_need) {
                void *fresh = malloc(work_need);
                if (fresh == 0) return QSW_STATUS_MEMORY;
                free(ws_mem);
                ws_mem = fresh;
                ws_bytes = work_need;
            }
            /* Only x_o (accumulated), pvec and v (read in the iter-0
             * beta=0 recurrence) need zeroing; other vectors are overwritten
             * before use. */
            memset(ws_mem, 0, batch_bytes);
            memset((char *)ws_mem + 5u * batch_bytes, 0,
                   2u * batch_bytes);
            mem = ws_mem;
        } else {
            mem = calloc(1, work_need);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
    }
    base = (char *)mem;
    x_o = base + 0 * batch_bytes;
    b__o = base + 1 * batch_bytes;
    rhs_sym = base + 2 * batch_bytes;
    rv = base + 3 * batch_bytes;
    r_tilde = base + 4 * batch_bytes;
    pvec = base + 5 * batch_bytes;
    v = base + 6 * batch_bytes;
    sv = base + 7 * batch_bytes;
    tv = base + 8 * batch_bytes;
    if (!((compact_mode == 3 || compact_mode == 4) && active_in == 0))
        memset(out_batch, 0, batch_bytes * 2u);
    if (use_initial_guess) {
        for (r = 0; r < n_rhs; ++r) {
            const char *guess;
            if (planar_io)
                guess = (const char *)out_batch +
                        (size_t)(planar_n + r) * vec_bytes;
            else
                guess = (const char *)out_batch +
                        (size_t)r * 2u * vec_bytes + vec_bytes;
            memcpy((char *)x_o + (size_t)r * vec_bytes, guess, vec_bytes);
        }
    }
    /* Prepare b__o and rhs_sym per RHS (prepare uses one full-compact RHS). */
    for (r = 0; r < n_rhs; ++r) {
        unsigned char act = active_in ? active_in[r] : 1;
        done[r] = act ? 0 : 1;
        iter_count[r] = 0;
        tol2[r] = 0.0;
        bnorm2[r] = 0.0;
        rho_prev[r] = qc_make(1.0, 0.0);
        alpha_s[r] = qc_make(1.0, 0.0);
        omega_s[r] = qc_make(1.0, 0.0);
        beta_b[r] = qc_make(0.0, 0.0);
        if (!act) continue;
        {
            char *bo = (char *)b__o + (size_t)r * vec_bytes;
            if (planar_io) {
                const char *rbe = (const char *)rhs_batch +
                                  (size_t)r * vec_bytes;
                const char *rbo = (const char *)rhs_batch +
                                  (size_t)(planar_n + r) * vec_bytes;
                status = clover_prepare_compact_ptrs(
                    b64, bo, rbe, rbo, ee_sm,
                    compact_mode >= 3 ? 1 : 2, (char *)sv, (char *)tv);
            } else {
                const char *rb = (const char *)rhs_batch +
                                 (size_t)r * 2u * vec_bytes;
                status = clover_prepare_compact(
                    b64, bo, rb, b64->gauge, ee_sm,
                    compact_mode >= 3 ? 1 : 2, (char *)sv, (char *)tv);
            }
            if (status != QSW_STATUS_OK) goto done;
        }
    }
    /* rhs_sym = A_oo^{-1} b__o for the whole tile (shared inverse load). */
    status = spawn_clover_apply_batch(b64, 0, oo_sm, b__o, 0, rhs_sym,
                                      0.0, n_rhs, len, compact_mode);
    if (status != QSW_STATUS_OK) goto done;
    if (use_initial_guess) {
        status = clover_mrhs_msym_apply_c64(
            b64, ee_sm, oo_sm, x_o, rv, b__o, n_rhs, len, compact_mode);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            status = vec_add_scaled(
                QSW_LAT_C64, len,
                (char *)rv + (size_t)r * vec_bytes,
                (char *)rhs_sym + (size_t)r * vec_bytes,
                (char *)rv + (size_t)r * vec_bytes,
                qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto done;
        }
        memcpy(r_tilde, rv, batch_bytes);
    } else {
        memcpy(rv, rhs_sym, batch_bytes);
        memcpy(r_tilde, rhs_sym, batch_bytes);
    }
    status = dot_batch_op(QSW_LAT_C64, n_rhs, len, len, len,
                          rhs_sym, rhs_sym, rho);
    if (status != QSW_STATUS_OK) goto done;
    for (r = 0; r < n_rhs; ++r) {
        double tol;
        if (done[r]) continue;
        bnorm2[r] = rho[r].re > 0.0 ? rho[r].re : 0.0;
        if (!(bnorm2[r] > 0.0)) {
            if (use_initial_guess)
                memset((char *)x_o + (size_t)r * vec_bytes, 0, vec_bytes);
            done[r] = 1;
            continue;
        }
        tol = 4.0 * eps;
        if (atol > tol) tol = atol;
        tol2[r] = tol * tol * bnorm2[r];
    }
    if (use_initial_guess) {
        status = dot_batch_op(QSW_LAT_C64, n_rhs, len, len, len,
                              rv, rv, init_r2);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r]) continue;
            if (qc_finite(init_r2[r]) && init_r2[r].re <= tol2[r])
                done[r] = 1;
        }
    }
    for (iter = 0; iter < max_iter; ++iter) {
        int any = 0;
        for (r = 0; r < n_rhs; ++r) if (!done[r]) any = 1;
        if (!any) break;
        status = dot_batch_op(QSW_LAT_C64, n_rhs, len, len, len,
                              r_tilde, rv, rho);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r]) {
                beta_b[r] = qc_make(0.0, 0.0);
                alpha_s[r] = qc_make(0.0, 0.0);
                omega_s[r] = qc_make(0.0, 0.0);
                rho_prev[r] = qc_make(1.0, 0.0);
                continue;
            }
            if (iter == 0) {
                beta_b[r] = qc_make(0.0, 0.0);
                omega_s[r] = qc_make(1.0, 0.0);
                alpha_s[r] = qc_make(1.0, 0.0);
            } else {
                qsw_acc rp = qc_div(rho[r], rho_prev[r]);
                qsw_acc aw = qc_div(alpha_s[r], omega_s[r]);
                beta_b[r] = qc_mul(rp, aw);
                if (!qc_finite(beta_b[r])) beta_b[r] = qc_make(0.0, 0.0);
            }
            rho_prev[r] = rho[r];
        }
        status = vec_batch_op(QSW_LAT_C64, n_rhs, len, len, 4,
                              rv, pvec, v, pvec, 0, omega_s, beta_b);
        if (status != QSW_STATUS_OK) goto done;
        status = clover_mrhs_msym_apply_c64(
            b64, ee_sm, oo_sm, pvec, v, b__o, n_rhs, len,
            compact_mode);
        if (status != QSW_STATUS_OK) goto done;
        status = dot_batch_op(QSW_LAT_C64, n_rhs, len, len, len,
                              r_tilde, v, den);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r] || qc_abs2(den[r]) < 1.0e-300) {
                alpha_s[r] = qc_make(0.0, 0.0);
            } else {
                alpha_s[r] = qc_div(rho[r], den[r]);
                if (!qc_finite(alpha_s[r])) alpha_s[r] = qc_make(0.0, 0.0);
            }
            neg_alpha[r] = qc_neg(alpha_s[r]);
        }
        status = vec2_dot_batch_op(QSW_LAT_C64, n_rhs, len, len, len,
                                   rv, v, neg_alpha, sv, len, norm2_now);
        if (status != QSW_STATUS_OK) goto done;
        /* Match the single-source solver's early alpha half-step check:
         * when ||r - alpha v|| <= tol, update x_o += alpha pvec and stop
         * this RHS before the omega step. */
        {
            unsigned char half_done[16];
            qsw_acc alpha_half[16];
            int half_any = 0;
            for (r = 0; r < n_rhs; ++r) {
                half_done[r] = 0;
                alpha_half[r] = qc_make(0.0, 0.0);
                if (!done[r] && isfinite(norm2_now[r]) &&
                    norm2_now[r] <= tol2[r]) {
                    half_done[r] = 1;
                    alpha_half[r] = alpha_s[r];
                    half_any = 1;
                }
            }
            if (half_any) {
                status = vec_batch_op(QSW_LAT_C64, n_rhs, len, len, 2,
                                      x_o, pvec, 0, x_o, alpha_half, 0, 0);
                if (status != QSW_STATUS_OK) goto done;
                for (r = 0; r < n_rhs; ++r) {
                    if (!half_done[r]) continue;
                    ++iter_count[r];
                    done[r] = 1;
                    alpha_s[r] = qc_make(0.0, 0.0);
                    omega_s[r] = qc_make(0.0, 0.0);
                }
            }
        }
        status = clover_mrhs_msym_apply_c64(
            b64, ee_sm, oo_sm, sv, tv, b__o, n_rhs, len,
            compact_mode);
        if (status != QSW_STATUS_OK) goto done;
        status = dot2_batch_op(QSW_LAT_C64, n_rhs, len, len, len,
                               tv, sv, ts, tt);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r] || qc_abs2(tt[r]) < 1.0e-300) {
                omega_s[r] = qc_make(0.0, 0.0);
            } else {
                omega_s[r] = qc_div(ts[r], tt[r]);
                if (!qc_finite(omega_s[r])) omega_s[r] = qc_make(0.0, 0.0);
            }
            neg_omega[r] = qc_neg(omega_s[r]);
        }
        status = vec2_dot_batch_op(QSW_LAT_C64, n_rhs, len, len, len,
                                   sv, tv, neg_omega, rv, len, norm2_now);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_batch_op(QSW_LAT_C64, n_rhs, len, len, 3,
                              x_o, pvec, sv, x_o, alpha_s, omega_s, 0);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r]) continue;
            ++iter_count[r];
            if (!isfinite(norm2_now[r]) || norm2_now[r] <= tol2[r] ||
                qc_abs2(alpha_s[r]) == 0.0 || qc_abs2(omega_s[r]) == 0.0)
                done[r] = 1;
        }
    }
    for (r = 0; r < n_rhs; ++r)
        if (iters_out) iters_out[r] = iter_count[r];
    /* Reconstruct x_e = A_ee^{-1}(b_e + kappa H_eo x_o), out_o = x_o. */
    for (r = 0; r < n_rhs; ++r) {
        unsigned char act = active_in ? active_in[r] : 1;
        const char *rbe;
        char *obe, *obo, *xo;
        if (!act) continue;
        if (planar_io) {
            rbe = (const char *)rhs_batch + (size_t)r * vec_bytes;
            obe = (char *)out_batch + (size_t)r * vec_bytes;
            obo = (char *)out_batch + (size_t)(planar_n + r) * vec_bytes;
        } else {
            rbe = (const char *)rhs_batch + (size_t)r * 2u * vec_bytes;
            obe = (char *)out_batch + (size_t)r * 2u * vec_bytes;
            obo = obe + vec_bytes;
        }
        xo = (char *)x_o + (size_t)r * vec_bytes;
        status = spawn_dslash(b64, 0, 0, (char *)pvec, xo);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_copy(QSW_LAT_C64, len, (char *)v, rbe);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_add_scaled(QSW_LAT_C64, len, v, v, pvec,
                                qc_make(b64->kappa, 0.0));
        if (status != QSW_STATUS_OK) goto done;
        status = spawn_clover_apply_ex(
            b64, 0, ee_sm, v, 0, obe, 0.0, compact_mode >= 3 ? 1 : 2);
        if (status != QSW_STATUS_OK) goto done;
        memcpy(obo, xo, vec_bytes);
    }
done:
    if (batch_bytes * 9u > (size_t)300u * 1024u * 1024u)
        free(mem);
    return status;
}

/* Plain c64 multi-RHS lockstep path: row-major compact Clover inverses packed
 * once per call (compact=3 batch kernel shares each inverse tile across the
 * RHS batch), followed by the same fail-closed true-residual check contract as
 * the single-source solver.  Enabled by default for eligible c64 plain
 * multi-RHS calls (single-rank or any multi-rank grid geometry);
 * PYQSW_MRHS_C64_BATCH=0 forces the generic path. */
static int clover_mrhs_c64_plain_batch_impl(
    const QswBase *b, long long fermion_out_batch,
    long long fermion_in_batch, long long iterations_out,
    long long relative_out, long long gauge, long long clover_ee,
    long long clover_oo, long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int max_iter, double atol,
    int slot, int n_rhs, int rhs_tile)
{
    int64_t len = b->half_sites * 12;
    size_t vec_bytes, full_bytes;
    void *ce = 0, *co = 0, *chk = 0, *diff = 0;
    int iters[16];
    int tile, r0, r, status = QSW_STATUS_OK, max_iters = 0;
    int use_guess = ((const int32_t *)(intptr_t)params)[QSW_USE_INITIAL_GUESS] != 0;
    int32_t *it_out = (int32_t *)(intptr_t)iterations_out;
    double *rel_out = (double *)(intptr_t)relative_out;
    const char *in_b = (const char *)(intptr_t)fermion_in_batch;
    char *out_b = (char *)(intptr_t)fermion_out_batch;
    if (len <= 0 || n_rhs <= 1)
        return QSW_STATUS_UNSUPPORTED;
    tile = (rhs_tile > 0 && rhs_tile < n_rhs) ? rhs_tile : n_rhs;
    if (tile > 16) tile = 16;
    if (tile < 1) tile = 1;
    vec_bytes = (size_t)len * 8u;
    full_bytes = 2u * vec_bytes;
    {
        int pe = pack_clover_blockdiag(
            (const void *)(intptr_t)clover_ee_inv, QSW_LAT_C64,
            b->half_sites, &ce);
        int po = pack_clover_blockdiag(
            (const void *)(intptr_t)clover_oo_inv, QSW_LAT_C64,
            b->half_sites, &co);
        if (pe < 0 || po < 0) {
            free(ce);
            free(co);
            return QSW_STATUS_MEMORY;
        }
        if (pe != 1 || po != 1) {
            free(ce);
            free(co);
            return QSW_STATUS_UNSUPPORTED;
        }
    }
    chk = malloc(vec_bytes);
    diff = malloc(full_bytes);
    if (chk == 0 || diff == 0) {
        status = QSW_STATUS_MEMORY;
        goto done;
    }
    for (r0 = 0; r0 < n_rhs; r0 += tile) {
        int B = n_rhs - r0 < tile ? n_rhs - r0 : tile;
        size_t off = (size_t)r0 * vec_bytes;
        for (r = 0; r < B; ++r) iters[r] = 0;
        status = clover_mrhs_c64_solve(b, ce, co, max_iter, atol, B,
                                       in_b + off, out_b + off, iters, 0,
                                       3, 1, n_rhs, use_guess);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < B; ++r) {
            int rg = r0 + r;
            const char *be = in_b + (size_t)rg * vec_bytes;
            const char *bo = in_b + (size_t)(n_rhs + rg) * vec_bytes;
            const char *xe = out_b + (size_t)rg * vec_bytes;
            const char *xo = out_b + (size_t)(n_rhs + rg) * vec_bytes;
            qsw_acc r2, b2e, b2o;
            double rnorm, bnorm, rel, floor, accept_tol, limit;
            /* Compute M*x into diff (reuse one temporary parity vector) with
             * the same dense Clover Dirac formula as applyCloverDiracQsw,
             * avoiding per-RHS state resolution and temp allocation. */
            status = spawn_dslash(b, 0, 0, chk, (const void *)xo);
            if (status == QSW_STATUS_OK)
                status = spawn_clover_apply(
                    b, 1, (const void *)(intptr_t)clover_ee,
                    (const void *)xe, chk, diff, b->kappa);
            if (status == QSW_STATUS_OK)
                status = spawn_dslash(b, 1, 0, chk, (const void *)xe);
            if (status == QSW_STATUS_OK)
                status = spawn_clover_apply(
                    b, 1, (const void *)(intptr_t)clover_oo,
                    (const void *)xo, chk, diff + vec_bytes, b->kappa);
            if (status != QSW_STATUS_OK) goto done;
            status = vec_add_scaled(QSW_LAT_C64, len, diff,
                                    diff, be, qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto done;
            status = vec_add_scaled(QSW_LAT_C64, len, diff + vec_bytes,
                                    diff + vec_bytes, bo,
                                    qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto done;
            status = dot_op(QSW_LAT_C64, (int64_t)(2 * len), diff, diff, &r2);
            if (status != QSW_STATUS_OK) goto done;
            status = dot_op(QSW_LAT_C64, len, be, be, &b2e);
            if (status != QSW_STATUS_OK) goto done;
            status = dot_op(QSW_LAT_C64, len, bo, bo, &b2o);
            if (status != QSW_STATUS_OK) goto done;
            rnorm = sqrt(r2.re > 0.0 ? r2.re : 0.0);
            bnorm = sqrt((b2e.re > 0.0 ? b2e.re : 0.0) +
                         (b2o.re > 0.0 ? b2o.re : 0.0));
            rel = rnorm / (bnorm > 1e-300 ? bnorm : 1e-300);
            floor = 2048.0 * FLT_EPSILON;
            accept_tol = atol > floor ? atol : floor;
            limit = accept_tol * (bnorm > 1.0 ? bnorm : 1.0);
            it_out[rg] = iters[r];
            rel_out[rg] = rel;
            if (iters[r] > max_iters) max_iters = iters[r];
            if (!isfinite(rnorm) || !isfinite(limit) || rnorm > limit) {
                fprintf(stderr,
                        "PYQSW::CLOVER_BISTABCG:\n "
                        "true residual %.6e exceeds tolerance %.6e "
                        "(relative %.6e)\n",
                        rnorm, limit, rel);
                status = QSW_STATUS_INTERNAL;
                goto done;
            }
        }
    }
    g_iterations[slot] = max_iters;
    if (n_rhs > 0) g_true_rel[slot] = rel_out[n_rhs - 1];
done:
    free(ce);
    free(co);
    free(chk);
    free(diff);
    return status;
}

static int clover_mrhs_msym_apply_c128(const QswBase *b,
                                      const void *ee_sm, const void *oo_sm,
                                      const void *in, void *out, void *tmp,
                                      int n_rhs, int64_t len,
                                      int compact_mode)
{
    size_t vec_bytes = (size_t)len * 16u;
    const char *in_b = (const char *)in;
    char *out_b = (char *)out;
    char *tmp_b = (char *)tmp;
    int status;
    (void)vec_bytes; (void)in_b; (void)out_b; (void)tmp_b;
    if (n_rhs > 1 && b->dtype == QSW_LAT_C128) {
        status = spawn_dslash_batch_c128(b, 0, 0, tmp, in, n_rhs, len);
    } else {
        int r;
        status = QSW_STATUS_OK;
        for (r = 0; r < n_rhs && status == QSW_STATUS_OK; ++r)
            status = spawn_dslash(b, 0, 0, tmp_b + (size_t)r * vec_bytes,
                                  in_b + (size_t)r * vec_bytes);
    }
    if (status != QSW_STATUS_OK) return status;
    status = spawn_clover_apply_batch(b, 0, ee_sm, tmp, 0, tmp, 0.0,
                                      n_rhs, len, compact_mode);
    if (status != QSW_STATUS_OK) return status;
    if (n_rhs > 1 && b->dtype == QSW_LAT_C128) {
        status = spawn_dslash_batch_c128(b, 1, 0, out, tmp, n_rhs, len);
    } else {
        int r;
        status = QSW_STATUS_OK;
        for (r = 0; r < n_rhs && status == QSW_STATUS_OK; ++r)
            status = spawn_dslash(b, 1, 0, out_b + (size_t)r * vec_bytes,
                                  tmp_b + (size_t)r * vec_bytes);
    }
    if (status != QSW_STATUS_OK) return status;
    return spawn_clover_apply_batch(b, 2, oo_sm, in, out, out,
                                    b->kappa * b->kappa, n_rhs, len,
                                    compact_mode);
}

/* Solve n_rhs c128 full-compact Clover systems in lockstep.  rhs_batch and
 * out_batch have layout [n_rhs][2][12*half_sites] (each RHS full compact:
 * even block then odd block).  active_in[r]==0 skips an already converged
 * RHS; iters_out receives the per-RHS BiCGStab iteration count. */
static int clover_mrhs_c128_solve(const QswBase *b128,
                                 const void *ee_sm, const void *oo_sm,
                                 int max_iter, double atol, int n_rhs,
                                 const void *rhs_batch, void *out_batch,
                                 int *iters_out,
                                 const unsigned char *active_in,
                                 int compact_mode, int planar_io,
                                 int planar_stride, int use_initial_guess)
{
    int64_t len = b128->half_sites * 12;
    size_t vec_bytes = (size_t)len * 16u;
    size_t batch_bytes = vec_bytes * (size_t)n_rhs;
    void *mem = 0, *x_o, *b__o, *rhs_sym, *rv, *r_tilde, *pvec, *v, *sv, *tv, *tmp;
    char *base;
    unsigned char done[16];
    int r, iter, status = QSW_STATUS_OK;
    int planar_n = planar_stride > 0 ? planar_stride : n_rhs;
    int iter_count[16];
    double tol2[16], bnorm2[16], norm2_now[16];
    qsw_acc rho_prev[16], alpha_s[16], omega_s[16], beta_b[16];
    qsw_acc rho[16], den[16], neg_alpha[16], neg_omega[16];
    qsw_acc ts[16], tt[16];
    qsw_acc init_r2[16];
    double eps = (double)DBL_EPSILON;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 16 || max_iter <= 0 ||
        atol <= 0.0 || rhs_batch == 0 || out_batch == 0 ||
        (planar_stride > 0 && planar_stride < n_rhs))
        return QSW_STATUS_INVALID;
    {
        size_t work_need = batch_bytes * 8u;
        if (compact_mode == 3 && work_need <= (size_t)512u * 1024u * 1024u) {
            static void *ws_mem = 0;
            static size_t ws_bytes = 0;
            if (ws_bytes < work_need) {
                void *fresh = malloc(work_need);
                if (fresh == 0) return QSW_STATUS_MEMORY;
                free(ws_mem);
                ws_mem = fresh;
                ws_bytes = work_need;
            }
            /* Only x_o (accumulated) needs zeroing; pvec is initialized by
             * the iter-0 copy and every other vector is overwritten before
             * first use. */
            memset(ws_mem, 0, batch_bytes);
            mem = ws_mem;
        } else {
            mem = calloc(1, work_need);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
    }
    base = (char *)mem;
    x_o = base + 0 * batch_bytes;
    rv = base + 1 * batch_bytes;
    r_tilde = base + 2 * batch_bytes;
    pvec = base + 3 * batch_bytes;
    v = base + 4 * batch_bytes;
    sv = base + 5 * batch_bytes;
    tv = base + 6 * batch_bytes;
    tmp = base + 7 * batch_bytes;
    /* b__o is only live through initial rhs_sym preparation; rhs_sym is
     * dead after initialization.  Reuse v/pvec storage during initialization
     * (sv/tv remain prepare temps), then use tmp as the msym-apply scratch,
     * reducing the lockstep workspace from 9 to 8 batch vectors. */
    b__o = v;
    rhs_sym = pvec;
    if (!(compact_mode == 3 && active_in == 0))
        memset(out_batch, 0, batch_bytes * 2u);
    if (use_initial_guess) {
        for (r = 0; r < n_rhs; ++r) {
            const char *guess;
            if (planar_io)
                guess = (const char *)out_batch +
                        (size_t)(planar_n + r) * vec_bytes;
            else
                guess = (const char *)out_batch +
                        (size_t)r * 2u * vec_bytes + vec_bytes;
            memcpy((char *)x_o + (size_t)r * vec_bytes, guess, vec_bytes);
        }
    }
    /* Prepare b__o and rhs_sym per RHS (prepare uses one full-compact RHS). */
    for (r = 0; r < n_rhs; ++r) {
        unsigned char act = active_in ? active_in[r] : 1;
        done[r] = act ? 0 : 1;
        iter_count[r] = 0;
        tol2[r] = 0.0;
        bnorm2[r] = 0.0;
        rho_prev[r] = qc_make(1.0, 0.0);
        alpha_s[r] = qc_make(1.0, 0.0);
        omega_s[r] = qc_make(1.0, 0.0);
        beta_b[r] = qc_make(0.0, 0.0);
        if (!act) continue;
        {
            char *bo = (char *)b__o + (size_t)r * vec_bytes;
            if (planar_io) {
                const char *rbe = (const char *)rhs_batch +
                                  (size_t)r * vec_bytes;
                const char *rbo = (const char *)rhs_batch +
                                  (size_t)(planar_n + r) * vec_bytes;
                status = clover_prepare_compact_ptrs(
                    b128, bo, rbe, rbo, ee_sm,
                    compact_mode == 3 ? 1 : 2, (char *)sv, (char *)tv);
            } else {
                const char *rb = (const char *)rhs_batch +
                                 (size_t)r * 2u * vec_bytes;
                status = clover_prepare_compact(
                    b128, bo, rb, b128->gauge, ee_sm,
                    compact_mode == 3 ? 1 : 2, (char *)sv, (char *)tv);
            }
            if (status != QSW_STATUS_OK) goto done;
        }
    }
    /* rhs_sym = A_oo^{-1} b__o for the whole tile (shared inverse load). */
    status = spawn_clover_apply_batch(b128, 0, oo_sm, b__o, 0, rhs_sym,
                                      0.0, n_rhs, len, compact_mode);
    if (status != QSW_STATUS_OK) goto done;
    if (use_initial_guess) {
        status = clover_mrhs_msym_apply_c128(
            b128, ee_sm, oo_sm, x_o, rv, tmp, n_rhs, len, compact_mode);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            status = vec_add_scaled(
                QSW_LAT_C128, len,
                (char *)rv + (size_t)r * vec_bytes,
                (char *)rhs_sym + (size_t)r * vec_bytes,
                (char *)rv + (size_t)r * vec_bytes,
                qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto done;
        }
        memcpy(r_tilde, rv, batch_bytes);
    } else {
        memcpy(rv, rhs_sym, batch_bytes);
        memcpy(r_tilde, rhs_sym, batch_bytes);
    }
    status = dot_batch_op(QSW_LAT_C128, n_rhs, len, len, len,
                          rhs_sym, rhs_sym, rho);
    if (status != QSW_STATUS_OK) goto done;
    for (r = 0; r < n_rhs; ++r) {
        double tol;
        if (done[r]) continue;
        bnorm2[r] = rho[r].re > 0.0 ? rho[r].re : 0.0;
        if (!(bnorm2[r] > 0.0)) {
            if (use_initial_guess)
                memset((char *)x_o + (size_t)r * vec_bytes, 0, vec_bytes);
            done[r] = 1;
            continue;
        }
        tol = 4.0 * eps;
        if (atol > tol) tol = atol;
        tol2[r] = tol * tol * bnorm2[r];
    }
    if (use_initial_guess) {
        status = dot_batch_op(QSW_LAT_C128, n_rhs, len, len, len,
                              rv, rv, init_r2);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r]) continue;
            if (qc_finite(init_r2[r]) && init_r2[r].re <= tol2[r])
                done[r] = 1;
        }
    }
    for (iter = 0; iter < max_iter; ++iter) {
        int any = 0;
        for (r = 0; r < n_rhs; ++r) if (!done[r]) any = 1;
        if (!any) break;
        status = dot_batch_op(QSW_LAT_C128, n_rhs, len, len, len,
                              r_tilde, rv, rho);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r]) {
                beta_b[r] = qc_make(0.0, 0.0);
                alpha_s[r] = qc_make(0.0, 0.0);
                omega_s[r] = qc_make(0.0, 0.0);
                rho_prev[r] = qc_make(1.0, 0.0);
                continue;
            }
            if (iter == 0) {
                beta_b[r] = qc_make(0.0, 0.0);
                omega_s[r] = qc_make(1.0, 0.0);
                alpha_s[r] = qc_make(1.0, 0.0);
            } else {
                qsw_acc rp = qc_div(rho[r], rho_prev[r]);
                qsw_acc aw = qc_div(alpha_s[r], omega_s[r]);
                beta_b[r] = qc_mul(rp, aw);
                if (!qc_finite(beta_b[r])) beta_b[r] = qc_make(0.0, 0.0);
            }
            rho_prev[r] = rho[r];
        }
        if (iter == 0) {
            status = vec_batch_op(QSW_LAT_C128, n_rhs, len, len, 1,
                                  rv, 0, 0, pvec, 0, 0, 0);
        } else {
            status = vec_batch_op(QSW_LAT_C128, n_rhs, len, len, 4,
                                  rv, pvec, v, pvec, 0, omega_s, beta_b);
        }
        if (status != QSW_STATUS_OK) goto done;
        status = clover_mrhs_msym_apply_c128(
            b128, ee_sm, oo_sm, pvec, v, tmp, n_rhs, len,
            compact_mode);
        if (status != QSW_STATUS_OK) goto done;
        status = dot_batch_op(QSW_LAT_C128, n_rhs, len, len, len,
                              r_tilde, v, den);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r] || qc_abs2(den[r]) < 1.0e-300) {
                alpha_s[r] = qc_make(0.0, 0.0);
            } else {
                alpha_s[r] = qc_div(rho[r], den[r]);
                if (!qc_finite(alpha_s[r])) alpha_s[r] = qc_make(0.0, 0.0);
            }
            neg_alpha[r] = qc_neg(alpha_s[r]);
        }
        status = vec2_dot_batch_op(QSW_LAT_C128, n_rhs, len, len, len,
                                   rv, v, neg_alpha, sv, len, norm2_now);
        if (status != QSW_STATUS_OK) goto done;
        /* Match the single-source solver's early alpha half-step check:
         * when ||r - alpha v|| <= tol, update x_o += alpha pvec and stop
         * this RHS before the omega step. */
        {
            unsigned char half_done[16];
            qsw_acc alpha_half[16];
            int half_any = 0;
            for (r = 0; r < n_rhs; ++r) {
                half_done[r] = 0;
                alpha_half[r] = qc_make(0.0, 0.0);
                if (!done[r] && isfinite(norm2_now[r]) &&
                    norm2_now[r] <= tol2[r]) {
                    half_done[r] = 1;
                    alpha_half[r] = alpha_s[r];
                    half_any = 1;
                }
            }
            if (half_any) {
                status = vec_batch_op(QSW_LAT_C128, n_rhs, len, len, 2,
                                      x_o, pvec, 0, x_o, alpha_half, 0, 0);
                if (status != QSW_STATUS_OK) goto done;
                for (r = 0; r < n_rhs; ++r) {
                    if (!half_done[r]) continue;
                    ++iter_count[r];
                    done[r] = 1;
                    alpha_s[r] = qc_make(0.0, 0.0);
                    omega_s[r] = qc_make(0.0, 0.0);
                }
            }
        }
        status = clover_mrhs_msym_apply_c128(
            b128, ee_sm, oo_sm, sv, tv, tmp, n_rhs, len,
            compact_mode);
        if (status != QSW_STATUS_OK) goto done;
        status = dot2_batch_op(QSW_LAT_C128, n_rhs, len, len, len,
                               tv, sv, ts, tt);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r] || qc_abs2(tt[r]) < 1.0e-300) {
                omega_s[r] = qc_make(0.0, 0.0);
            } else {
                omega_s[r] = qc_div(ts[r], tt[r]);
                if (!qc_finite(omega_s[r])) omega_s[r] = qc_make(0.0, 0.0);
            }
            neg_omega[r] = qc_neg(omega_s[r]);
        }
        status = vec2_dot_batch_op(QSW_LAT_C128, n_rhs, len, len, len,
                                   sv, tv, neg_omega, rv, len, norm2_now);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_batch_op(QSW_LAT_C128, n_rhs, len, len, 3,
                              x_o, pvec, sv, x_o, alpha_s, omega_s, 0);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r]) continue;
            ++iter_count[r];
            if (!isfinite(norm2_now[r]) || norm2_now[r] <= tol2[r] ||
                qc_abs2(alpha_s[r]) == 0.0 || qc_abs2(omega_s[r]) == 0.0)
                done[r] = 1;
        }
    }
    for (r = 0; r < n_rhs; ++r)
        if (iters_out) iters_out[r] = iter_count[r];
    /* Reconstruct x_e = A_ee^{-1}(b_e + kappa H_eo x_o), out_o = x_o. */
    for (r = 0; r < n_rhs; ++r) {
        unsigned char act = active_in ? active_in[r] : 1;
        const char *rbe;
        char *obe, *obo, *xo;
        if (!act) continue;
        if (planar_io) {
            rbe = (const char *)rhs_batch + (size_t)r * vec_bytes;
            obe = (char *)out_batch + (size_t)r * vec_bytes;
            obo = (char *)out_batch + (size_t)(planar_n + r) * vec_bytes;
        } else {
            rbe = (const char *)rhs_batch + (size_t)r * 2u * vec_bytes;
            obe = (char *)out_batch + (size_t)r * 2u * vec_bytes;
            obo = obe + vec_bytes;
        }
        xo = (char *)x_o + (size_t)r * vec_bytes;
        status = spawn_dslash(b128, 0, 0, (char *)pvec, xo);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_copy(QSW_LAT_C128, len, (char *)v, rbe);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_add_scaled(QSW_LAT_C128, len, v, v, pvec,
                                qc_make(b128->kappa, 0.0));
        if (status != QSW_STATUS_OK) goto done;
        status = spawn_clover_apply_ex(
            b128, 0, ee_sm, v, 0, obe, 0.0, compact_mode == 3 ? 1 : 2);
        if (status != QSW_STATUS_OK) goto done;
        memcpy(obo, xo, vec_bytes);
    }
done:
    if (compact_mode != 3 || batch_bytes * 8u > (size_t)512u * 1024u * 1024u)
        free(mem);
    return status;
}

/* Plain c128 multi-RHS lockstep path: row-major compact Clover inverses packed
 * once per call (compact=3 batch kernel shares each inverse tile across the
 * RHS batch), followed by the same fail-closed true-residual check contract as
 * the single-source solver.  Enabled by default for eligible c128 plain
 * multi-RHS calls (single-rank or any multi-rank grid geometry);
 * PYQSW_MRHS_C128_BATCH=0 forces the generic path. */
static int clover_mrhs_c128_plain_batch_impl(
    const QswBase *b, long long fermion_out_batch,
    long long fermion_in_batch, long long iterations_out,
    long long relative_out, long long gauge, long long clover_ee,
    long long clover_oo, long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int max_iter, double atol,
    int slot, int n_rhs, int rhs_tile)
{
    int64_t len = b->half_sites * 12;
    size_t vec_bytes, full_bytes;
    void *ce = 0, *co = 0, *chk = 0, *diff = 0;
    int iters[16];
    int tile, r0, r, status = QSW_STATUS_OK, max_iters = 0;
    int use_guess = ((const int32_t *)(intptr_t)params)[QSW_USE_INITIAL_GUESS] != 0;
    int32_t *it_out = (int32_t *)(intptr_t)iterations_out;
    double *rel_out = (double *)(intptr_t)relative_out;
    const char *in_b = (const char *)(intptr_t)fermion_in_batch;
    char *out_b = (char *)(intptr_t)fermion_out_batch;
    if (len <= 0 || n_rhs <= 1)
        return QSW_STATUS_UNSUPPORTED;
    tile = (rhs_tile > 0 && rhs_tile < n_rhs) ? rhs_tile : n_rhs;
    if (tile > 16) tile = 16;
    if (tile < 1) tile = 1;
    vec_bytes = (size_t)len * 16u;
    full_bytes = 2u * vec_bytes;
    {
        int pe = pack_clover_blockdiag(
            (const void *)(intptr_t)clover_ee_inv, QSW_LAT_C128,
            b->half_sites, &ce);
        int po = pack_clover_blockdiag(
            (const void *)(intptr_t)clover_oo_inv, QSW_LAT_C128,
            b->half_sites, &co);
        if (pe < 0 || po < 0) {
            free(ce);
            free(co);
            return QSW_STATUS_MEMORY;
        }
        if (pe != 1 || po != 1) {
            free(ce);
            free(co);
            return QSW_STATUS_UNSUPPORTED;
        }
    }
    chk = malloc(vec_bytes);
    diff = malloc(full_bytes);
    if (chk == 0 || diff == 0) {
        status = QSW_STATUS_MEMORY;
        goto done;
    }
    for (r0 = 0; r0 < n_rhs; r0 += tile) {
        int B = n_rhs - r0 < tile ? n_rhs - r0 : tile;
        size_t off = (size_t)r0 * vec_bytes;
        for (r = 0; r < B; ++r) iters[r] = 0;
        status = clover_mrhs_c128_solve(b, ce, co, max_iter, atol, B,
                                        in_b + off, out_b + off, iters, 0,
                                        3, 1, n_rhs, use_guess);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < B; ++r) {
            int rg = r0 + r;
            const char *be = in_b + (size_t)rg * vec_bytes;
            const char *bo = in_b + (size_t)(n_rhs + rg) * vec_bytes;
            const char *xe = out_b + (size_t)rg * vec_bytes;
            const char *xo = out_b + (size_t)(n_rhs + rg) * vec_bytes;
            qsw_acc r2, b2e, b2o;
            double rnorm, bnorm, rel, floor, accept_tol, limit;
            /* Compute M*x into diff (reuse one temporary parity vector) with
             * the same dense Clover Dirac formula as applyCloverDiracQsw,
             * avoiding per-RHS state resolution and temp allocation. */
            status = spawn_dslash(b, 0, 0, chk, (const void *)xo);
            if (status == QSW_STATUS_OK)
                status = spawn_clover_apply(
                    b, 1, (const void *)(intptr_t)clover_ee,
                    (const void *)xe, chk, diff, b->kappa);
            if (status == QSW_STATUS_OK)
                status = spawn_dslash(b, 1, 0, chk, (const void *)xe);
            if (status == QSW_STATUS_OK)
                status = spawn_clover_apply(
                    b, 1, (const void *)(intptr_t)clover_oo,
                    (const void *)xo, chk, diff + vec_bytes, b->kappa);
            if (status != QSW_STATUS_OK) goto done;
            status = vec_add_scaled(QSW_LAT_C128, len, diff,
                                    diff, be, qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto done;
            status = vec_add_scaled(QSW_LAT_C128, len, diff + vec_bytes,
                                    diff + vec_bytes, bo,
                                    qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto done;
            status = dot_op(QSW_LAT_C128, (int64_t)(2 * len), diff, diff, &r2);
            if (status != QSW_STATUS_OK) goto done;
            status = dot_op(QSW_LAT_C128, len, be, be, &b2e);
            if (status != QSW_STATUS_OK) goto done;
            status = dot_op(QSW_LAT_C128, len, bo, bo, &b2o);
            if (status != QSW_STATUS_OK) goto done;
            rnorm = sqrt(r2.re > 0.0 ? r2.re : 0.0);
            bnorm = sqrt((b2e.re > 0.0 ? b2e.re : 0.0) +
                         (b2o.re > 0.0 ? b2o.re : 0.0));
            rel = rnorm / (bnorm > 1e-300 ? bnorm : 1e-300);
            floor = 128.0 * DBL_EPSILON;
            accept_tol = atol > floor ? atol : floor;
            limit = accept_tol * (bnorm > 1.0 ? bnorm : 1.0);
            it_out[rg] = iters[r];
            rel_out[rg] = rel;
            if (iters[r] > max_iters) max_iters = iters[r];
            if (!isfinite(rnorm) || !isfinite(limit) || rnorm > limit) {
                fprintf(stderr,
                        "PYQSW::CLOVER_BISTABCG:\n "
                        "true residual %.6e exceeds tolerance %.6e "
                        "(relative %.6e)\n",
                        rnorm, limit, rel);
                status = QSW_STATUS_INTERNAL;
                goto done;
            }
        }
    }
    g_iterations[slot] = max_iters;
    if (n_rhs > 0) g_true_rel[slot] = rel_out[n_rhs - 1];
done:
    free(ce);
    free(co);
    free(chk);
    free(diff);
    return status;
}

/* Multi-RHS QswHostV8 c64 BiCGStab: 8 RHS packed in floatv8 lanes; shares
 * gauge and site-major Clover inverse loads across all RHS.  Caller keeps the
 * legacy [n_rhs][2][len] interleaved RHS/out layout; conversion is done once
 * around the Krylov loop. */
static int clover_mrhs_c64_solve_v8(
    const QswBase *b64, const void *ee_sm, const void *oo_sm,
    int max_iter, double atol, int n_rhs,
    const void *rhs_batch, void *out_batch, int *iters_out,
    const unsigned char *active_in)
{
    int64_t len = b64->half_sites * 12;
    size_t vec_bytes = (size_t)len * 8u;
    size_t v8b = (size_t)len * 64u;
    void *raw = 0, *rm = 0;
    QswHostV8 *base, *xv, *rv, *rtv, *pv, *vv, *sv, *tv, *tmpv;
    void *b__o, *rhs_sym, *x_o_int, *tmp_e, *tmp_sum;
    unsigned char done[8];
    int iter_count[8], r, iter, status = QSW_STATUS_OK;
    double tol2[8], bnorm2[8], norm2[8];
    qsw_acc rho_prev[8], alpha_s[8], omega_s[8], beta_b[8];
    qsw_acc rho[8], den[8], neg_alpha[8], neg_omega[8], ts[8], tt[8];
    double eps = (double)FLT_EPSILON;
    double kappa2;
    int prof = host_clover_prof_on();
    double tp0 = prof ? host_prof_now() : 0.0, td = 0.0, tc = 0.0, tprep = 0.0, trecon = 0.0, tq = 0.0;
    int64_t k;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 8 || max_iter <= 0 ||
        atol <= 0.0 || rhs_batch == 0 || out_batch == 0)
        return QSW_STATUS_INVALID;
    raw = malloc(v8b * 8u + 64u);
    rm = malloc(vec_bytes * 5u);
    if (raw == 0 || rm == 0) { free(raw); free(rm); return QSW_STATUS_MEMORY; }
    base = (QswHostV8 *)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
    memset(base, 0, v8b * 8u);
    xv = (QswHostV8 *)((char *)base + 0 * v8b);
    rv = (QswHostV8 *)((char *)base + 1 * v8b);
    rtv = (QswHostV8 *)((char *)base + 2 * v8b);
    pv = (QswHostV8 *)((char *)base + 3 * v8b);
    vv = (QswHostV8 *)((char *)base + 4 * v8b);
    sv = (QswHostV8 *)((char *)base + 5 * v8b);
    tv = (QswHostV8 *)((char *)base + 6 * v8b);
    tmpv = (QswHostV8 *)((char *)base + 7 * v8b);
    {
        char *rb = (char *)rm;
        b__o = rb + 0 * vec_bytes;
        rhs_sym = rb + 1 * vec_bytes;
        x_o_int = rb + 2 * vec_bytes;
        tmp_e = rb + 3 * vec_bytes;
        tmp_sum = rb + 4 * vec_bytes;
    }
    memset(out_batch, 0, (size_t)n_rhs * 2u * vec_bytes);
    kappa2 = b64->kappa * b64->kappa;
    if (prof) tq = host_prof_now();
    for (r = 0; r < n_rhs; ++r) {
        unsigned char act = active_in ? active_in[r] : 1;
        done[r] = act ? 0 : 1;
        iter_count[r] = 0;
        tol2[r] = 0.0; bnorm2[r] = 0.0; norm2[r] = 0.0;
        rho_prev[r] = qc_make(1.0, 0.0);
        alpha_s[r] = qc_make(1.0, 0.0);
        omega_s[r] = qc_make(1.0, 0.0);
        beta_b[r] = qc_make(0.0, 0.0);
        if (!act) continue;
        {
            const char *rb = (const char *)rhs_batch + (size_t)r * 2u * vec_bytes;
            status = clover_prepare_compact(b64, b__o, rb, b64->gauge,
                                            ee_sm, 2, tmp_e, tmp_sum);
            if (status != QSW_STATUS_OK) goto done;
            status = spawn_clover_apply_ex(b64, 0, oo_sm, b__o, 0,
                                           rhs_sym, 0.0, 2);
            if (status != QSW_STATUS_OK) goto done;
            for (k = 0; k < len; ++k) {
                const qsw_c64 *src = (const qsw_c64 *)rhs_sym + k;
                rv[k].re[r] = src->re; rv[k].im[r] = src->im;
            }
        }
    }
    if (prof) { tprep += host_prof_now() - tq; }
    for (r = n_rhs; r < 8; ++r) {
        done[r] = 1; iter_count[r] = 0; tol2[r] = 0.0; bnorm2[r] = 0.0;
        norm2[r] = 0.0;
        rho_prev[r] = qc_make(1.0, 0.0);
        alpha_s[r] = qc_make(1.0, 0.0);
        omega_s[r] = qc_make(1.0, 0.0);
        beta_b[r] = qc_make(0.0, 0.0);
    }
    memcpy(rtv, rv, v8b);
    status = v8_dot_op(len, rv, rv, rho);
    if (status != QSW_STATUS_OK) goto done;
    for (r = 0; r < n_rhs; ++r) {
        double tol;
        if (done[r]) continue;
        bnorm2[r] = rho[r].re > 0.0 ? rho[r].re : 0.0;
        if (!(bnorm2[r] > 0.0)) { done[r] = 1; continue; }
        tol = 4.0 * eps; /* c64 BiCGStab tolerance floor as legacy solver */
        if (atol > tol) tol = atol;
        tol2[r] = tol * tol * bnorm2[r];
    }
    for (iter = 0; iter < max_iter; ++iter) {
        int any = 0;
        for (r = 0; r < n_rhs; ++r) if (!done[r]) any = 1;
        if (!any) break;
        status = v8_dot_op(len, rtv, rv, rho);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < 8; ++r) {
            if (done[r]) {
                beta_b[r] = qc_make(0.0, 0.0);
                alpha_s[r] = qc_make(0.0, 0.0);
                omega_s[r] = qc_make(0.0, 0.0);
                rho_prev[r] = qc_make(1.0, 0.0);
                continue;
            }
            if (iter == 0) {
                beta_b[r] = qc_make(0.0, 0.0);
                omega_s[r] = qc_make(1.0, 0.0);
                alpha_s[r] = qc_make(1.0, 0.0);
            } else {
                qsw_acc rp = qc_div(rho[r], rho_prev[r]);
                qsw_acc aw = qc_div(alpha_s[r], omega_s[r]);
                beta_b[r] = qc_mul(rp, aw);
                if (!qc_finite(beta_b[r])) beta_b[r] = qc_make(0.0, 0.0);
            }
            rho_prev[r] = rho[r];
        }
        status = v8_vec_op(len, 4, rv, pv, vv, pv, 0, omega_s, beta_b);
        if (status != QSW_STATUS_OK) goto done;
        if (prof) tq = host_prof_now();
        status = spawn_dslash_v8_c64(b64, 0, 0, tmpv, pv);
        if (prof) { td += host_prof_now() - tq; tq = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_v8_c64(b64, 0, ee_sm, tmpv, 0,
                                               tmpv, 0.0);
        if (prof) { tc += host_prof_now() - tq; tq = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_dslash_v8_c64(b64, 1, 0, vv, tmpv);
        if (prof) { td += host_prof_now() - tq; tq = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_v8_c64(b64, 2, oo_sm, pv,
                                               vv, vv, kappa2);
        if (prof) { tc += host_prof_now() - tq; }
        if (status != QSW_STATUS_OK) goto done;
        status = v8_dot_op(len, rtv, vv, den);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < 8; ++r) {
            if (done[r] || qc_abs2(den[r]) < 1.0e-300)
                alpha_s[r] = qc_make(0.0, 0.0);
            else {
                alpha_s[r] = qc_div(rho[r], den[r]);
                if (!qc_finite(alpha_s[r])) alpha_s[r] = qc_make(0.0, 0.0);
            }
            neg_alpha[r] = qc_neg(alpha_s[r]);
        }
        status = v8_vec2_dot_op(len, sv, rv, vv, neg_alpha, norm2);
        if (status != QSW_STATUS_OK) goto done;
        if (prof) tq = host_prof_now();
        status = spawn_dslash_v8_c64(b64, 0, 0, tmpv, sv);
        if (prof) { td += host_prof_now() - tq; tq = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_v8_c64(b64, 0, ee_sm, tmpv, 0,
                                               tmpv, 0.0);
        if (prof) { tc += host_prof_now() - tq; tq = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_dslash_v8_c64(b64, 1, 0, tv, tmpv);
        if (prof) { td += host_prof_now() - tq; tq = host_prof_now(); }
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_v8_c64(b64, 2, oo_sm, sv,
                                               tv, tv, kappa2);
        if (prof) { tc += host_prof_now() - tq; }
        if (status != QSW_STATUS_OK) goto done;
        status = v8_dot2_op(len, tv, sv, ts, tt);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < 8; ++r) {
            if (done[r] || qc_abs2(tt[r]) < 1.0e-300)
                omega_s[r] = qc_make(0.0, 0.0);
            else {
                omega_s[r] = qc_div(ts[r], tt[r]);
                if (!qc_finite(omega_s[r])) omega_s[r] = qc_make(0.0, 0.0);
            }
            neg_omega[r] = qc_neg(omega_s[r]);
        }
        status = v8_vec2_dot_op(len, rv, sv, tv, neg_omega, norm2);
        if (status != QSW_STATUS_OK) goto done;
        status = v8_vec_op(len, 3, xv, pv, sv, xv, alpha_s, omega_s, 0);
        if (status != QSW_STATUS_OK) goto done;
        for (r = 0; r < n_rhs; ++r) {
            if (done[r]) continue;
            ++iter_count[r];
            if (!isfinite(norm2[r]) || norm2[r] <= tol2[r] ||
                qc_abs2(alpha_s[r]) == 0.0 || qc_abs2(omega_s[r]) == 0.0)
                done[r] = 1;
        }
    }
    for (r = 0; r < n_rhs; ++r)
        if (iters_out) iters_out[r] = iter_count[r];
    if (prof) tq = host_prof_now();
    for (r = 0; r < n_rhs; ++r) {
        unsigned char act = active_in ? active_in[r] : 1;
        const char *rb;
        char *ob;
        if (!act) continue;
        rb = (const char *)rhs_batch + (size_t)r * 2u * vec_bytes;
        ob = (char *)out_batch + (size_t)r * 2u * vec_bytes;
        for (k = 0; k < len; ++k) {
            qsw_c64 *dst = (qsw_c64 *)x_o_int + k;
            dst->re = xv[k].re[r]; dst->im = xv[k].im[r];
        }
        status = spawn_dslash(b64, 0, 0, tmp_e, x_o_int);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_copy(QSW_LAT_C64, len, tmp_sum, rb);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_add_scaled(QSW_LAT_C64, len, tmp_sum, tmp_sum, tmp_e,
                                qc_make(b64->kappa, 0.0));
        if (status != QSW_STATUS_OK) goto done;
        status = spawn_clover_apply_ex(b64, 0, ee_sm, tmp_sum, 0, ob,
                                       0.0, 2);
        if (status != QSW_STATUS_OK) goto done;
        memcpy(ob + vec_bytes, x_o_int, vec_bytes);
    }
    if (prof) { trecon += host_prof_now() - tq; }
done:
    if (prof)
        fprintf(stderr, "PYQSW::MRHS_V8 its=%d total=%.3f prep=%.3f "
                "recon=%.3f dslash=%.3f clover=%.3f vecdot=%.3f status=%d\n",
                iter_count[0], host_prof_now() - tp0, tprep, trecon, td, tc,
                host_prof_now() - tp0 - tprep - trecon - td - tc, status);
    free(raw);
    free(rm);
    return status;
}

/* Mixed-precision multi-RHS driver: casts each tile RHS to c64, solves the
 * whole tile with the shared-inverse batch c64 solver (c128 true residual +
 * correction rounds), and verifies each RHS with the c128 full operator. */
/* Mixed multi-RHS c128 residual matvec: same dense Clover Dirac formula as
 * applyCloverDiracQsw, but uses caller-provided half-vector scratch instead
 * of allocating/freeing one per RHS and re-resolving solver state. */
static int mixed_clover_dirac_c128(const QswBase *b, long long clover_ee,
                                   long long clover_oo, const void *x,
                                   void *out, void *tmp)
{
    size_t bytes = (size_t)(b->half_sites * 12) * sizeof(qsw_c128);
    const char *in = (const char *)x;
    char *o = (char *)out;
    int status;
    status = spawn_dslash(b, 0, 0, tmp, in + bytes);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(b, 1, (const void *)(intptr_t)clover_ee,
                                    in, tmp, o, b->kappa);
    if (status == QSW_STATUS_OK)
        status = spawn_dslash(b, 1, 0, tmp, in);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(b, 1, (const void *)(intptr_t)clover_oo,
                                    in + bytes, tmp, o + bytes, b->kappa);
    return status;
}

static int clover_mrhs_mixed_impl(
    long long fermion_out_batch, long long fermion_in_batch,
    long long iterations_out, long long relative_out,
    long long gauge, long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int max_iter, double atol,
    int slot, int n_rhs, int rhs_tile)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b, b64;
    int32_t *it_out = (int32_t *)(intptr_t)iterations_out;
    double *rel_out = (double *)(intptr_t)relative_out;
    int tile, status = QSW_STATUS_OK;
    double first_atol = 1e-4, corr_atol = 1e-5;
    int max_rounds = 4;
    int64_t len;
    size_t vec128, vec64, full128;
    const char *e;
    (void)slot;
    if (n_rhs <= 0 || fermion_out_batch == 0 ||
        fermion_in_batch == 0 || iterations_out == 0 || relative_out == 0 ||
        max_iter <= 0 || atol <= 0.0)
        return QSW_STATUS_UNSUPPORTED;
    if (p[QSW_USE_INITIAL_GUESS] != 0) return QSW_STATUS_UNSUPPORTED;
    status = resolve_solver(p, s, &b, &max_iter, &atol, &slot);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    if (b.dtype != QSW_LAT_C128) return QSW_STATUS_UNSUPPORTED;
    status = mixed_prepare_cache(&b, (const void *)(intptr_t)gauge,
                                 (const void *)(intptr_t)clover_ee,
                                 (const void *)(intptr_t)clover_oo,
                                 (const void *)(intptr_t)clover_ee_inv,
                                 (const void *)(intptr_t)clover_oo_inv);
    if (status != QSW_STATUS_OK) return status;
    e = getenv("PYQSW_CLOVER_MIXED_FIRST_ATOL");
    if (e != 0 && e[0] != 0) {
        double v = strtod(e, 0);
        if (v > 0.0 && isfinite(v)) first_atol = v;
    }
    e = getenv("PYQSW_CLOVER_MIXED_CORR_ATOL");
    if (e != 0 && e[0] != 0) {
        double v = strtod(e, 0);
        if (v > 0.0 && isfinite(v)) corr_atol = v;
    }
    e = getenv("PYQSW_CLOVER_MIXED_MAX_ROUNDS");
    if (e != 0 && e[0] != 0) {
        int v = atoi(e);
        if (v >= 1 && v <= 8) max_rounds = v;
    }
    b64 = b;
    b64.dtype = QSW_LAT_C64;
    b64.gauge = g_mixed_cache.g64;
    if (getenv("PYQSW_MRHS_DEBUG") != 0)
        fprintf(stderr, "PYQSW::MRHS_MIXED_START n_rhs=%d rhs_tile=%d "
                "max_iter=%d atol=%.1e first_atol=%.1e corr_atol=%.1e\n",
                n_rhs, rhs_tile, max_iter, atol, first_atol, corr_atol);
    len = b.half_sites * 12;
    vec128 = (size_t)len * 16u;
    vec64 = (size_t)len * 8u;
    full128 = 2u * vec128;
    tile = rhs_tile > 0 ? rhs_tile : 4;
    if (tile > 8) tile = 8;
    if (tile > n_rhs) tile = n_rhs;
    /* Mixed multi-RHS uses the row-major batch compact Clover path
     * (compact=3): pack the cached c64 dense inverses into [72][hs] once per
     * mixed-cache lifetime.  Single-source mixed keeps site-major compact=2. */
    if (tile >= 2 && n_rhs >= 2 && g_mixed_cache.cei_rm == 0) {
        void *ce_rm = malloc(g_mixed_cache.sm_bytes);
        void *co_rm = malloc(g_mixed_cache.sm_bytes);
        if (ce_rm == 0 || co_rm == 0 ||
            !mixed_transpose_inverse_sm_to_rm(g_mixed_cache.cei_sm, ce_rm,
                                              b.half_sites) ||
            !mixed_transpose_inverse_sm_to_rm(g_mixed_cache.coi_sm, co_rm,
                                              b.half_sites)) {
            free(ce_rm); free(co_rm);
            return QSW_STATUS_UNSUPPORTED;
        }
        g_mixed_cache.cei_rm = ce_rm;
        g_mixed_cache.coi_rm = co_rm;
    }
    {
        int cap = (tile < n_rhs) ? tile : n_rhs;
        if (cap < 1) cap = 1;
        if (g_mixed_cache.mws_Bcap < cap) {
            void *n_rhs64 = malloc((size_t)cap * 2u * vec64);
            void *n_out64 = malloc((size_t)cap * 2u * vec64);
            void *n_x128 = malloc((size_t)cap * 2u * vec128);
            void *n_bfull = malloc(full128);
            void *n_chk = malloc(full128);
            void *n_rfull = malloc(full128);
            if (n_rhs64 == 0 || n_out64 == 0 || n_x128 == 0 ||
                n_bfull == 0 || n_chk == 0 || n_rfull == 0) {
                free(n_rhs64); free(n_out64); free(n_x128);
                free(n_bfull); free(n_chk); free(n_rfull);
                return QSW_STATUS_MEMORY;
            }
            free(g_mixed_cache.mws_rhs64);
            free(g_mixed_cache.mws_out64);
            free(g_mixed_cache.mws_x128);
            free(g_mixed_cache.mws_bfull);
            free(g_mixed_cache.mws_chk);
            free(g_mixed_cache.mws_rfull);
            g_mixed_cache.mws_rhs64 = n_rhs64;
            g_mixed_cache.mws_out64 = n_out64;
            g_mixed_cache.mws_x128 = n_x128;
            g_mixed_cache.mws_bfull = n_bfull;
            g_mixed_cache.mws_chk = n_chk;
            g_mixed_cache.mws_rfull = n_rfull;
            g_mixed_cache.mws_Bcap = cap;
        }
        int r0;
        for (r0 = 0; r0 < n_rhs; r0 += tile) {
            int B = n_rhs - r0;
            char *rhs64 = (char *)g_mixed_cache.mws_rhs64;
            char *out64 = (char *)g_mixed_cache.mws_out64;
            char *x128 = (char *)g_mixed_cache.mws_x128;
            char *bfull = (char *)g_mixed_cache.mws_bfull;
            char *chk = (char *)g_mixed_cache.mws_chk;
            char *rfull = (char *)g_mixed_cache.mws_rfull;
            int total_it[8], iters_b[16];
            unsigned char active[16], rel_valid[16];
            double bnorm[8], accept_rel[8], last_rel[8];
            int r, round;
            if (B > tile) B = tile;
            memset(x128, 0, (size_t)B * 2u * vec128);
            for (r = 0; r < B; ++r) {
                int rg = r0 + r;
                const char *src_pub = (const char *)(intptr_t)fermion_in_batch;
                const char *even_p = src_pub + (size_t)rg * vec128;
                const char *odd_p = src_pub + (size_t)(n_rhs + rg) * vec128;
                char *r64 = rhs64 + (size_t)r * 2u * vec64;
                size_t i;
                qsw_acc b2;
                memcpy(bfull, even_p, vec128);
                memcpy(bfull + vec128, odd_p, vec128);
                for (i = 0; i < 2u * (size_t)len; ++i) {
                    const qsw_c128 *v128 = (const qsw_c128 *)bfull + i;
                    qsw_c64 *v64 = (qsw_c64 *)r64 + i;
                    v64->re = (float)v128->re;
                    v64->im = (float)v128->im;
                }
                status = dot_op(QSW_LAT_C128, (int64_t)(2 * len),
                                bfull, bfull, &b2);
                if (status != QSW_STATUS_OK) goto tile_done;
                bnorm[r] = sqrt(b2.re > 0.0 ? b2.re : 0.0);
                accept_rel[r] = atol * (bnorm[r] > 1.0 ? bnorm[r] : 1.0);
                total_it[r] = 0;
                last_rel[r] = 0.0;
                active[r] = 1;
                rel_valid[r] = 0;
            }
            for (round = 0; round < max_rounds; ++round) {
                int any = 0;
                if (round > 0) {
                    for (r = 0; r < B; ++r) {
                        int rg = r0 + r;
                        const char *src_pub = (const char *)(intptr_t)fermion_in_batch;
                        const char *even_p = src_pub + (size_t)rg * vec128;
                        const char *odd_p = src_pub + (size_t)(n_rhs + rg) * vec128;
                        char *r64 = rhs64 + (size_t)r * 2u * vec64;
                        char *xr = x128 + (size_t)r * 2u * vec128;
                        qsw_acc res2;
                        double rnorm, rel;
                        if (!active[r]) {
                            memset(r64, 0, 2u * vec64);
                            continue;
                        }
                        memcpy(bfull, even_p, vec128);
                        memcpy(bfull + vec128, odd_p, vec128);
                        status = mixed_clover_dirac_c128(
                            &b, clover_ee, clover_oo, xr, chk, rfull);
                        if (status != QSW_STATUS_OK) goto tile_done;
                        status = vec_add_scaled(QSW_LAT_C128, (int64_t)(2 * len),
                                                rfull, bfull, chk,
                                                qc_make(-1.0, 0.0));
                        if (status != QSW_STATUS_OK) goto tile_done;
                        status = dot_op(QSW_LAT_C128, (int64_t)(2 * len),
                                        rfull, rfull, &res2);
                        if (status != QSW_STATUS_OK) goto tile_done;
                        rnorm = sqrt(res2.re > 0.0 ? res2.re : 0.0);
                        rel = rnorm / (bnorm[r] > 1e-300 ? bnorm[r] : 1e-300);
                        last_rel[r] = rel;
                        rel_valid[r] = 1;
                        if (!isfinite(rnorm) || rnorm <= accept_rel[r]) {
                            active[r] = 0;
                            memset(r64, 0, 2u * vec64);
                            continue;
                        }
                        {
                            size_t i;
                            for (i = 0; i < 2u * (size_t)len; ++i) {
                                const qsw_c128 *v128 = (const qsw_c128 *)rfull + i;
                                qsw_c64 *v64 = (qsw_c64 *)r64 + i;
                                v64->re = (float)v128->re;
                                v64->im = (float)v128->im;
                            }
                        }
                    }
                }
                for (r = 0; r < B; ++r) if (active[r]) any = 1;
                if (!any) break;
                memset(iters_b, 0, sizeof(iters_b));
                {
                    const char *v8env = getenv("PYQSW_MRHS_V8");
                    /* Opt-in 8-RHS qsw_v8 solver: small-lattice verified, but
                     * L24 profiling shows dslash halo/source traffic x8 and
                     * slow scalar vec/dot dominate; default stays legacy. */
                    int use_v8 = v8env != 0 && v8env[0] == '1' &&
                        B <= 8 && b64.grid[1] == 1 && b64.grid[2] == 1;
                    if (use_v8)
                        status = clover_mrhs_c64_solve_v8(
                            &b64, g_mixed_cache.cei_sm, g_mixed_cache.coi_sm,
                            max_iter, round == 0 ? first_atol : corr_atol,
                            B, rhs64, out64, iters_b, active);
                    else if (B == 1)
                        status = clover_mrhs_c64_solve(
                            &b64, g_mixed_cache.cei_sm, g_mixed_cache.coi_sm,
                            max_iter, round == 0 ? first_atol : corr_atol,
                            B, rhs64, out64, iters_b, active, 2, 0, 0,
                            0);
                    else
                        status = clover_mrhs_c64_solve(
                            &b64, g_mixed_cache.cei_rm, g_mixed_cache.coi_rm,
                            max_iter, round == 0 ? first_atol : corr_atol,
                            B, rhs64, out64, iters_b, active, 4, 0, 0,
                            0);
                }
                if (status != QSW_STATUS_OK) goto tile_done;
                for (r = 0; r < B; ++r) {
                    char *xr = x128 + (size_t)r * 2u * vec128;
                    const char *d64 = out64 + (size_t)r * 2u * vec64;
                    size_t i;
                    if (!active[r]) continue;
                    total_it[r] += iters_b[r];
                    rel_valid[r] = 0;
                    for (i = 0; i < 2u * (size_t)len; ++i) {
                        const qsw_c64 *v64 = (const qsw_c64 *)d64 + i;
                        qsw_c128 *v128 = (qsw_c128 *)xr + i;
                        v128->re += (double)v64->re;
                        v128->im += (double)v64->im;
                    }
                }
            }
            for (r = 0; r < B; ++r) {
                int rg = r0 + r;
                const char *src_pub = (const char *)(intptr_t)fermion_in_batch;
                const char *even_p = src_pub + (size_t)rg * vec128;
                const char *odd_p = src_pub + (size_t)(n_rhs + rg) * vec128;
                char *dst_pub = (char *)(intptr_t)fermion_out_batch;
                char *xr = x128 + (size_t)r * 2u * vec128;
                qsw_acc res2;
                double rnorm, rel;
                if (rel_valid[r]) {
                    /* Residual already computed at the top of the round that
                     * deactivated this RHS; x128 has not changed since. */
                    rel = last_rel[r];
                    rnorm = rel * (bnorm[r] > 1e-300 ? bnorm[r] : 1e-300);
                } else {
                    memcpy(bfull, even_p, vec128);
                    memcpy(bfull + vec128, odd_p, vec128);
                    status = mixed_clover_dirac_c128(
                        &b, clover_ee, clover_oo, xr, chk, rfull);
                    if (status != QSW_STATUS_OK) goto tile_done;
                    status = vec_add_scaled(QSW_LAT_C128,
                                            (int64_t)(2 * len),
                                            rfull, bfull, chk,
                                            qc_make(-1.0, 0.0));
                    if (status != QSW_STATUS_OK) goto tile_done;
                    status = dot_op(QSW_LAT_C128, (int64_t)(2 * len),
                                    rfull, rfull, &res2);
                    if (status != QSW_STATUS_OK) goto tile_done;
                    rnorm = sqrt(res2.re > 0.0 ? res2.re : 0.0);
                    rel = rnorm / (bnorm[r] > 1e-300 ? bnorm[r] : 1e-300);
                }
                it_out[rg] = total_it[r];
                rel_out[rg] = rel;
                memcpy(dst_pub + (size_t)rg * vec128, xr, vec128);
                memcpy(dst_pub + (size_t)(n_rhs + rg) * vec128,
                       xr + vec128, vec128);
                if (!isfinite(rnorm) || rnorm > accept_rel[r]) {
                    fprintf(stderr,
                            "PYQSW::CLOVER_BISTABCG:\n "
                            "true residual %.6e exceeds tolerance %.6e "
                            "(relative %.6e)\n",
                            rnorm, accept_rel[r], rel);
                    status = QSW_STATUS_INTERNAL;
                }
            }
tile_done:
            if (status != QSW_STATUS_OK) return status;
        }
    }
    return status;
}

QSW_API int applyCloverBistabCgQsw(long long fermion_out,
                                   long long fermion_in, long long gauge,
                                   long long clover_ee, long long clover_oo,
                                   long long clover_ee_inv,
                                   long long clover_oo_inv, long long set_ptrs,
                                   long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int max_iter, slot, iter, iterations = 0, status = QSW_STATUS_OK;
    double atol, eps, tol, bnorm2, tol2;
    int32_t dtype;
    int64_t len;
    size_t csize, vec_bytes;
    void *mem = 0, *base;
    int use_cached_work = 0;
    void *x_o, *b__o, *rhs_sym, *r, *r_tilde, *pvec, *v, *sv, *tv;
    void *tmp_e, *tmp_o, *tmp_sum;
    void *compact_ee_inv = 0, *compact_oo_inv = 0;
    const void *cache_pack_ee = 0, *cache_pack_oo = 0;
    const void *msym_ee, *msym_oo;
    int use_compact = 0, sm_ok = 0;
    qsw_acc zero = qc_make(0.0, 0.0);
    qsw_acc rho_prev = qc_make(1.0, 0.0);
    qsw_acc rho = zero, alpha_s = zero, omega_s = zero;
    qsw_acc norm2 = zero;
    double t_prof0 = host_prof_now();
    int prof_on = host_clover_prof_on();
    if (prof_on) { g_msym_dslash_s = 0.0; g_msym_clover_s = 0.0;
        g_msym_p1_s = 0.0; g_msym_mpi_s = 0.0; g_msym_p2_s = 0.0;
        g_msym_dslash_spawns = 0; }
    if (params == 0 || fermion_out == 0 || fermion_in == 0 || gauge == 0 ||
        clover_ee == 0 || clover_oo == 0 || clover_ee_inv == 0 ||
        clover_oo_inv == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_solver(p, s, &b, &max_iter, &atol, &slot);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    dtype = b.dtype;
    sm_ok = (dtype == QSW_LAT_C64 && g_mixed_active && g_sm_active &&
             g_sm_ee_inv != 0 && g_sm_oo_inv != 0);
    if (dtype == QSW_LAT_C128 && !g_mixed_active && mixed_env_on()) {
        int mst;
        g_mixed_active = 1;
        mst = clover_bistabcg_mixed_impl(
            fermion_out, fermion_in, gauge, clover_ee, clover_oo,
            clover_ee_inv, clover_oo_inv, set_ptrs, params, &b, max_iter,
            atol, slot);
        g_mixed_active = 0;
        if (mst != QSW_STATUS_UNSUPPORTED) return mst;
    }
    if (sm_ok) {
        use_compact = 2;
    } else {
        int pack_match = g_plain_pack.active &&
            g_plain_pack.dtype == dtype &&
            g_plain_pack.half_sites == b.half_sites &&
            g_plain_pack.ee_src == (const void *)(intptr_t)clover_ee_inv &&
            g_plain_pack.oo_src == (const void *)(intptr_t)clover_oo_inv;
        if (pack_match && g_plain_pack.attempted) {
            if (g_plain_pack.valid) {
                cache_pack_ee = g_plain_pack.ee_pack;
                cache_pack_oo = g_plain_pack.oo_pack;
                use_compact = 1;
            }
        } else {
            /* Keep the optional compact Clover copies bounded on huge lattices
             * (for example single-node L48) where they can exhaust share memory. */
            int pr_e = (b.half_sites <= 600000)
                ? pack_clover_blockdiag(
                      (const void *)(intptr_t)clover_ee_inv, dtype,
                      b.half_sites, &compact_ee_inv)
                : 0;
            int pr_o = (b.half_sites <= 600000)
                ? pack_clover_blockdiag(
                      (const void *)(intptr_t)clover_oo_inv, dtype,
                      b.half_sites, &compact_oo_inv)
                : 0;
            if (pr_e < 0 || pr_o < 0) {
                free(compact_ee_inv);
                free(compact_oo_inv);
                return QSW_STATUS_MEMORY;
            }
            if (pr_e == 1 && pr_o == 1) {
                use_compact = 1;
                if (pack_match) {
                    g_plain_pack.attempted = 1;
                    g_plain_pack.valid = 1;
                    g_plain_pack.ee_pack = compact_ee_inv;
                    g_plain_pack.oo_pack = compact_oo_inv;
                    cache_pack_ee = compact_ee_inv;
                    cache_pack_oo = compact_oo_inv;
                    compact_ee_inv = 0;
                    compact_oo_inv = 0;
                }
            } else {
                free(compact_ee_inv);
                free(compact_oo_inv);
                compact_ee_inv = 0;
                compact_oo_inv = 0;
                if (pack_match) {
                    g_plain_pack.attempted = 1;
                    g_plain_pack.valid = 0;
                }
            }
        }
    }
    if (sm_ok) {
        msym_ee = g_sm_ee_inv;
        msym_oo = g_sm_oo_inv;
    } else if (cache_pack_ee != 0) {
        msym_ee = cache_pack_ee;
        msym_oo = cache_pack_oo;
    } else {
        msym_ee = use_compact ? compact_ee_inv
                              : (const void *)(intptr_t)clover_ee_inv;
        msym_oo = use_compact ? compact_oo_inv
                              : (const void *)(intptr_t)clover_oo_inv;
    }
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    len = b.half_sites * 12;
    if (len <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)len > (uint64_t)SIZE_MAX / (uint64_t)csize) {
        return QSW_STATUS_MEMORY;
    }
    vec_bytes = (size_t)len * csize;
    if (vec_bytes > SIZE_MAX / 9) return QSW_STATUS_MEMORY;
    /* Nine vectors: x_o, b__o(prepare)/tmp_e, rhs_sym, r, r_tilde, pvec/
     * tmp_sum(reconstruct), v, sv, tv.  tmp_o is folded into out by
     * clover_msym_apply and final residual reuses tmp_e for odd dslash.
     * During the plain multi-RHS loop the workspace is allocated once and
     * reused across RHS (all vectors are initialized before use). */
    {
        size_t work_need = vec_bytes * 9u;
        int work_match = g_plain_pack.active &&
            g_plain_pack.dtype == dtype &&
            g_plain_pack.half_sites == b.half_sites;
        if (work_match && g_plain_pack.work_mem == 0) {
            mem = malloc(work_need);
            if (mem == 0) return QSW_STATUS_MEMORY;
            g_plain_pack.work_mem = mem;
            g_plain_pack.work_bytes = work_need;
            use_cached_work = 1;
        } else if (work_match && g_plain_pack.work_bytes == work_need) {
            mem = g_plain_pack.work_mem;
            use_cached_work = 1;
        } else {
            mem = malloc(work_need);
            if (mem == 0) return QSW_STATUS_MEMORY;
        }
    }
    base = (char *)mem;
    x_o = (char *)base + 0 * vec_bytes;
    b__o = (char *)base + 1 * vec_bytes;
    rhs_sym = (char *)base + 2 * vec_bytes;
    r = (char *)base + 3 * vec_bytes;
    r_tilde = (char *)base + 4 * vec_bytes;
    pvec = (char *)base + 5 * vec_bytes;
    v = (char *)base + 6 * vec_bytes;
    sv = (char *)base + 7 * vec_bytes;
    tv = (char *)base + 8 * vec_bytes;
    tmp_e = sv; /* prepare temporaries before sv/tv are used in iterations */
    tmp_o = tv;

    /* b__o = b_o + kappa * H_oe A_ee^{-1} b_e */
    status = clover_prepare_compact(
        &b, b__o, (const void *)(intptr_t)fermion_in,
        (const void *)(intptr_t)gauge,
        (use_compact == 2) ? msym_ee
                           : (const void *)(intptr_t)clover_ee_inv,
        (use_compact == 2) ? 2 : 0, tmp_e, tmp_o);
    if (status != QSW_STATUS_OK) goto done;
    /* rhs_sym = A_oo^{-1} b__o */
    status = spawn_clover_apply_ex(
        &b, 0,
        (use_compact == 2) ? msym_oo
                           : (const void *)(intptr_t)clover_oo_inv,
        b__o, 0, rhs_sym, 0.0, (use_compact == 2) ? 2 : 0);
    if (status != QSW_STATUS_OK) goto done;
    tmp_e = b__o;   /* b__o is dead after rhs_sym; reuse as dslash temp */
    tmp_sum = pvec; /* pvec is dead after convergence; reuse in reconstruct */
    if (p[QSW_USE_INITIAL_GUESS] != 0) {
        /* Warm start from the odd block of the caller's output buffer. */
        status = vec_copy(
            dtype, len, x_o,
            (const char *)(intptr_t)fermion_out + vec_bytes);
        if (status != QSW_STATUS_OK) goto done;
        status = clover_msym_apply(
            &b, msym_ee, msym_oo, x_o, v, tmp_e, use_compact);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_add_scaled(dtype, len, r, rhs_sym, v,
                                qc_make(-1.0, 0.0));
        if (status != QSW_STATUS_OK) goto done;
    } else {
        status = vec_zero(dtype, len, x_o);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_copy(dtype, len, r, rhs_sym);
        if (status != QSW_STATUS_OK) goto done;
    }
    status = vec_copy(dtype, len, r_tilde, r);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_zero(dtype, len, pvec);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_zero(dtype, len, v);
    if (status != QSW_STATUS_OK) goto done;
    eps = (dtype == QSW_LAT_C128) ? DBL_EPSILON : (double)FLT_EPSILON;
    tol = 4.0 * eps;
    if (atol > tol) tol = atol;
    status = dot_op(dtype, len, rhs_sym, rhs_sym, &norm2);
    if (status != QSW_STATUS_OK) goto done;
    bnorm2 = norm2.re;
    if (!(bnorm2 > 0.0)) bnorm2 = 0.0;
    tol2 = tol * tol * bnorm2;

    if (bnorm2 == 0.0) {
        status = vec_zero(dtype, len, x_o);
        if (status != QSW_STATUS_OK) goto done;
    } else if (p[QSW_USE_INITIAL_GUESS] != 0) {
        status = dot_op(dtype, len, r, r, &norm2);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_finite(norm2) && norm2.re <= tol2) {
            iterations = 0;
            bnorm2 = 0.0;
        }
    }
    {
    int check_every = 1;
    const char *ce = getenv("PYQSW_NORM_CHECK");
    if (ce != 0 && ce[0] != 0) {
        int v = atoi(ce);
        if (v >= 1 && v <= 64) check_every = v;
    }
    for (iter = 0; iter < max_iter && bnorm2 > 0.0; ++iter) {
        qsw_acc beta = zero, denom, neg_alpha, neg_omega, ts, tt;
        int do_check = (check_every <= 1) || (((iter + 1) % check_every) == 0);
        status = dot_op(dtype, len, r_tilde, r, &rho);
        if (status != QSW_STATUS_OK) goto done;
        if (iter == 0) {
            status = vec_op(dtype, len, 4, r, pvec, v, pvec,
                            zero, omega_s, zero);
        } else {
            qsw_acc rp = qc_div(rho, rho_prev);
            qsw_acc aw = qc_div(alpha_s, omega_s);
            beta = qc_mul(rp, aw);
            status = vec_op(dtype, len, 4, r, pvec, v, pvec,
                            zero, omega_s, beta);
        }
        if (status != QSW_STATUS_OK) goto done;
        rho_prev = rho;
        status = clover_msym_apply(
            &b, msym_ee, msym_oo, pvec, v, tmp_e, use_compact);
        if (status != QSW_STATUS_OK) goto done;
        status = dot_op(dtype, len, r_tilde, v, &denom);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_abs2(denom) == 0.0) break;
        alpha_s = qc_div(rho, denom);
        neg_alpha = qc_neg(alpha_s);
        g_skip_norm_reduce = do_check ? 0 : 1;
        status = vec2_dot_op(dtype, len, sv, r, v, neg_alpha, &norm2);
        g_skip_norm_reduce = 0;
        if (status != QSW_STATUS_OK) goto done;
        if (do_check && qc_finite(norm2) && norm2.re <= tol2) {
            status = vec_add_scaled(dtype, len, x_o, x_o, pvec, alpha_s);
            if (status != QSW_STATUS_OK) goto done;
            iterations = iter + 1;
            break;
        }
        status = clover_msym_apply(
            &b, msym_ee, msym_oo, sv, tv, tmp_e, use_compact);
        if (status != QSW_STATUS_OK) goto done;
        status = dot2_op(dtype, len, tv, sv, &ts, &tt);
        if (status != QSW_STATUS_OK) goto done;
        if (qc_abs2(tt) == 0.0) break;
        omega_s = qc_div(ts, tt);
        neg_omega = qc_neg(omega_s);
        g_skip_norm_reduce = do_check ? 0 : 1;
        status = vec2_dot_op(dtype, len, r, sv, tv, neg_omega, &norm2);
        g_skip_norm_reduce = 0;
        if (status != QSW_STATUS_OK) goto done;
        status = vec_op(dtype, len, 3, x_o, pvec, sv, x_o,
                        alpha_s, omega_s, zero);
        if (status != QSW_STATUS_OK) goto done;
        iterations = iter + 1;
        if (do_check && !qc_finite(norm2)) break;
        if (do_check && norm2.re <= tol2) break;
        if (qc_abs2(alpha_s) == 0.0 || qc_abs2(omega_s) == 0.0) break;
    }
    }
    g_iterations[slot] = iterations;

    /* Reconstruct x_e = A_ee^{-1}(b_e + kappa H_eo x_o), out_o = x_o. */
    status = spawn_dslash(&b, 0, 0, tmp_e, x_o);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len, tmp_sum,
                      (const void *)(intptr_t)fermion_in);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_add_scaled(dtype, len, tmp_sum, tmp_sum, tmp_e,
                            qc_make(b.kappa, 0.0));
    if (status != QSW_STATUS_OK) goto done;
    status = spawn_clover_apply_ex(&b, 0, msym_ee, tmp_sum, 0,
                                   (void *)(intptr_t)fermion_out, 0.0,
                                   use_compact);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_copy(dtype, len,
                      (void *)((char *)(intptr_t)fermion_out + vec_bytes),
                      x_o);
    if (status == QSW_STATUS_OK) {
        qsw_acc ne, no, be, bo;
        double rnorm, bnorm, limit, accept_tol, floor;
        int have_rel = 0;
        status = spawn_dslash(&b, 0, 0, tmp_e,
                              (const char *)(intptr_t)fermion_out + vec_bytes);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply(&b, 1,
                                        (const void *)(intptr_t)clover_ee,
                                        (const void *)(intptr_t)fermion_out,
                                        tmp_e, sv, b.kappa);
        if (status == QSW_STATUS_OK)
            status = spawn_dslash(&b, 1, 0, tmp_e,
                                  (const void *)(intptr_t)fermion_out);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply(
                &b, 1, (const void *)(intptr_t)clover_oo,
                (const char *)(intptr_t)fermion_out + vec_bytes,
                tmp_e, tv, b.kappa);
        if (status == QSW_STATUS_OK)
            status = vec_add_scaled(dtype, len, sv, sv,
                                    (const void *)(intptr_t)fermion_in,
                                    qc_make(-1.0, 0.0));
        if (status == QSW_STATUS_OK)
            status = vec_add_scaled(
                dtype, len, tv, tv,
                (const char *)(intptr_t)fermion_in + vec_bytes,
                qc_make(-1.0, 0.0));
        if (status == QSW_STATUS_OK) status = dot_op(dtype, len, sv, sv, &ne);
        if (status == QSW_STATUS_OK) status = dot_op(dtype, len, tv, tv, &no);
        if (status == QSW_STATUS_OK)
            status = dot_op(dtype, len, (const void *)(intptr_t)fermion_in,
                            (const void *)(intptr_t)fermion_in, &be);
        if (status == QSW_STATUS_OK)
            status = dot_op(dtype, len,
                            (const char *)(intptr_t)fermion_in + vec_bytes,
                            (const char *)(intptr_t)fermion_in + vec_bytes,
                            &bo);
        if (status == QSW_STATUS_OK) {
            rnorm = sqrt((ne.re > 0.0 ? ne.re : 0.0) +
                         (no.re > 0.0 ? no.re : 0.0));
            bnorm = sqrt((be.re > 0.0 ? be.re : 0.0) +
                         (bo.re > 0.0 ? bo.re : 0.0));
            floor = (dtype == QSW_LAT_C64) ? 2048.0 * FLT_EPSILON
                                           : 128.0 * DBL_EPSILON;
            accept_tol = atol > floor ? atol : floor;
            limit = accept_tol * (bnorm > 1.0 ? bnorm : 1.0);
            have_rel = 1;
            g_true_rel[slot] = rnorm / (bnorm > 1e-300 ? bnorm : 1e-300);
            if (!isfinite(rnorm) || !isfinite(limit) || rnorm > limit) {
                if (!(g_mg_null_relax && isfinite(rnorm))) {
                    fprintf(stderr,
                            "PYQSW::CLOVER_BISTABCG:\n "
                            "true residual %.6e exceeds tolerance %.6e "
                            "(relative %.6e)\n",
                            rnorm, limit,
                            rnorm / (bnorm > 1e-30 ? bnorm : 1e-30));
                    status = QSW_STATUS_INTERNAL;
                }
            }
        }
        if (!have_rel) g_true_rel[slot] = 0.0;
    }
done:
    if (prof_on) {
        double tot = host_prof_now() - t_prof0;
        fprintf(stderr,
                "PYQSW::CLOVER_PROF dtype=%d its=%d total=%.3f "
                "msym_dslash=%.3f msym_clover=%.3f other=%.3f "
                "dslash_spawns=%lld p1=%.3f mpi=%.3f p2=%.3f\n",
                dtype, iterations, tot, g_msym_dslash_s,
                g_msym_clover_s, tot - g_msym_dslash_s - g_msym_clover_s,
                g_msym_dslash_spawns, g_msym_p1_s, g_msym_mpi_s, g_msym_p2_s);
    }
    free(compact_ee_inv);
    free(compact_oo_inv);
    if (!use_cached_work) free(mem);
    return status;
}


static int resolve_mg_state(const int32_t *p, const int64_t *s, QswBase *b);

static int build_mg_full_halo(const QswBase *mb, int E, const void *in,
                              void **ext_out, int64_t *ext_vol_out);
static int mg_coarse_wide_mpi_correct(
    const QswBase *mb, int E, const void *hop_nn, const void *hop_diag,
    const void *in, void *out, const void *ext, int64_t ext_vol);

QSW_API int applyMultigridCoarseDslashWideQsw(
    long long fermion_out, long long fermion_in, long long sitting,
    long long hop_nn, long long hop_diag, long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    QswMgCoarseWideArgs args;
    int status, E, X, Y, Z, Lt, elem;
    if (params == 0 || fermion_out == 0 || fermion_in == 0 || sitting == 0 ||
        hop_nn == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_mg_state(p, s, &b);
    if (status != QSW_STATUS_OK) return status;
    E = p[QSW_MG_LEVEL1_E];
    X = p[QSW_MG_LEVEL1_X];
    Y = p[QSW_MG_LEVEL1_Y];
    Z = p[QSW_MG_LEVEL1_Z];
    Lt = p[QSW_MG_LEVEL1_T];
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || Lt <= 0) {
        return QSW_STATUS_INVALID;
    }
    elem = (b.dtype == QSW_LAT_C128) ? 16 : (b.dtype == QSW_LAT_C64) ? 8 : 0;
    if (elem == 0) return QSW_STATUS_INVALID;
    if ((int64_t)(29 * E + 1) * Lt * elem > QSW_LDM_POOL_BYTES) {
        return QSW_STATUS_MEMORY;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = b.dtype;
    args.E = E; args.X = X; args.Y = Y; args.Z = Z; args.T = Lt;
    args.in = (const void *)(intptr_t)fermion_in;
    args.sitting = (const void *)(intptr_t)sitting;
    args.hop_nn = (const void *)(intptr_t)hop_nn;
    args.hop_diag = (const void *)(intptr_t)hop_diag;
    args.out = (void *)(intptr_t)fermion_out;
    args.diag_zero = (hop_diag == 0) ? 1 : 0;
    args.error = 0;
    if (athread_spawn(qsw_mg_coarse_wide_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    if (args.error == 1) return QSW_STATUS_INTERNAL;
    if (args.error == 2) return QSW_STATUS_MEMORY;
    if (b.mpi_mode) {
        QswBase cb = b;
        void *ext = 0;
        int64_t ext_vol = 0;
        cb.dims[0] = X; cb.dims[1] = Y; cb.dims[2] = Z; cb.dims[3] = Lt;
        status = build_mg_full_halo(&cb, E,
                                    (const void *)(intptr_t)fermion_in,
                                    &ext, &ext_vol);
        if (status == QSW_STATUS_OK)
            status = mg_coarse_wide_mpi_correct(
                &cb, E, (const void *)(intptr_t)hop_nn,
                hop_diag ? (const void *)(intptr_t)hop_diag : 0,
                (const void *)(intptr_t)fermion_in,
                (void *)(intptr_t)fermion_out, ext, ext_vol);
        free(ext);
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}

static qsw_acc wide_vecc_get(const void *base, int dtype, int64_t i)
{
    if (dtype == QSW_LAT_C128) {
        const qsw_c128 *p = (const qsw_c128 *)base;
        return qc_make(p[i].re, p[i].im);
    } else {
        const qsw_c64 *p = (const qsw_c64 *)base;
        return qc_make((double)p[i].re, (double)p[i].im);
    }
}

static void wide_vecc_set(void *base, int dtype, int64_t i, qsw_acc v)
{
    if (dtype == QSW_LAT_C128) {
        qsw_c128 *p = (qsw_c128 *)base;
        p[i].re = v.re;
        p[i].im = v.im;
    } else {
        qsw_c64 *p = (qsw_c64 *)base;
        p[i].re = (float)v.re;
        p[i].im = (float)v.im;
    }
}

static qsw_acc wide_dot(const void *a, const void *b, int dtype, int64_t n)
{
    qsw_acc sum = qc_make(0.0, 0.0);
    int64_t i;
    for (i = 0; i < n; ++i) {
        qsw_acc av = wide_vecc_get(a, dtype, i);
        qsw_acc bv = wide_vecc_get(b, dtype, i);
        sum = qc_add(sum, qc_mul(qc_make(av.re, -av.im), bv));
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        double in2[2], out2[2];
        in2[0] = sum.re;
        in2[1] = sum.im;
        if (q_mpi_allreduce(in2, out2, 2, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) == MPI_SUCCESS) {
            sum.re = out2[0];
            sum.im = out2[1];
        }
    }
#endif
    return sum;
}

static double wide_norm(const void *a, int dtype, int64_t n)
{
    qsw_acc d = wide_dot(a, a, dtype, n);
    return d.re > 0.0 ? sqrt(d.re) : 0.0;
}

static void wide_zero(void *a, int dtype, int64_t n)
{
    size_t csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    memset(a, 0, (size_t)n * csize);
}

static void wide_copy(const void *src, void *dst, int dtype, int64_t n)
{
    size_t csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    memcpy(dst, src, (size_t)n * csize);
}

static void wide_axpy(qsw_acc alpha, const void *a, void *c, int dtype,
                      int64_t n)
{
    int64_t i;
    for (i = 0; i < n; ++i) {
        qsw_acc cv = wide_vecc_get(c, dtype, i);
        qsw_acc av = wide_vecc_get(a, dtype, i);
        wide_vecc_set(c, dtype, i, qc_add(cv, qc_mul(alpha, av)));
    }
}

QSW_API int applyMultigridACoarseSolveQsw(
    long long x_out, long long b_in, long long sitting, long long hop_nn,
    long long hop_diag, long long set_ptrs, long long params,
    int max_iter, double tol)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status, E, X, Y, Z, Lt, dtype, it = 0;
    int64_t n;
    size_t csize, bytes;
    void *mem = 0;
    char *base;
    void *r, *rhat, *pvec, *v, *ss, *t, *w;
    qsw_acc rho, alpha, omega, rho_new, beta, den, tt;
    double bnorm;
    if (x_out == 0 || b_in == 0 || sitting == 0 || hop_nn == 0 ||
        params == 0 || max_iter < 0) {
        return 0;
    }
    if (!isfinite(tol) || tol <= 0.0) return 0;
    status = resolve_mg_state(p, s, &b);
    if (status != QSW_STATUS_OK) return 0;
    E = p[QSW_MG_LEVEL1_E]; X = p[QSW_MG_LEVEL1_X];
    Y = p[QSW_MG_LEVEL1_Y]; Z = p[QSW_MG_LEVEL1_Z];
    Lt = p[QSW_MG_LEVEL1_T];
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || Lt <= 0) return 0;
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    n = (int64_t)E * X * Y * Z * Lt;
    if (n <= 0) return 0;
    if ((uint64_t)n > (uint64_t)SIZE_MAX / (csize * 7u)) return 0;
    bytes = (size_t)n * csize;
    mem = malloc(bytes * 7);
    if (mem == 0) return 0;
    base = (char *)mem;
    r = base + 0 * bytes;
    rhat = base + 1 * bytes;
    pvec = base + 2 * bytes;
    v = base + 3 * bytes;
    ss = base + 4 * bytes;
    t = base + 5 * bytes;
    w = base + 6 * bytes;
    wide_zero((void *)(intptr_t)x_out, dtype, n);
    wide_zero(pvec, dtype, n);
    wide_zero(v, dtype, n);
    wide_copy((const void *)(intptr_t)b_in, r, dtype, n);
    wide_copy((const void *)(intptr_t)b_in, rhat, dtype, n);
    bnorm = wide_norm((const void *)(intptr_t)b_in, dtype, n);
    if (bnorm == 0.0) {
        free(mem);
        return 0;
    }
    rho = qc_make(1.0, 0.0);
    alpha = qc_make(1.0, 0.0);
    omega = qc_make(1.0, 0.0);
    for (it = 0; it < max_iter; ++it) {
        rho_new = wide_dot(rhat, r, dtype, n);
        if (qc_abs2(rho_new) < 1.0e-300) break;
        beta = qc_mul(qc_div(rho_new, rho), qc_div(alpha, omega));
        wide_copy(pvec, w, dtype, n);
        wide_axpy(qc_neg(omega), v, w, dtype, n);
        wide_copy(r, pvec, dtype, n);
        wide_axpy(beta, w, pvec, dtype, n);
        {
            long long xo = (long long)(intptr_t)v;
            long long pi = (long long)(intptr_t)pvec;
            if (applyMultigridCoarseDslashWideQsw(
                    xo, pi, sitting, hop_nn, hop_diag, set_ptrs, params) !=
                QSW_STATUS_OK) {
                break;
            }
        }
        den = wide_dot(rhat, v, dtype, n);
        if (qc_abs2(den) < 1.0e-300) break;
        alpha = qc_div(rho_new, den);
        wide_copy(r, ss, dtype, n);
        wide_axpy(qc_neg(alpha), v, ss, dtype, n);
        {
            long long ti = (long long)(intptr_t)t;
            long long si = (long long)(intptr_t)ss;
            if (applyMultigridCoarseDslashWideQsw(
                    ti, si, sitting, hop_nn, hop_diag, set_ptrs, params) !=
                QSW_STATUS_OK) {
                break;
            }
        }
        tt = wide_dot(t, t, dtype, n);
        if (qc_abs2(tt) < 1.0e-300) break;
        omega = qc_div(wide_dot(t, ss, dtype, n), tt);
        wide_axpy(alpha, pvec, (void *)(intptr_t)x_out, dtype, n);
        wide_axpy(omega, ss, (void *)(intptr_t)x_out, dtype, n);
        wide_copy(ss, r, dtype, n);
        wide_axpy(qc_neg(omega), t, r, dtype, n);
        rho = rho_new;
        if (wide_norm(r, dtype, n) / bnorm < tol) {
            ++it;
            break;
        }
    }
    free(mem);
    return it;
}

/* Replicated-input batch coarse stencil apply (c64, host MPE).
 * Allgathers the B local coarse vectors once, then each rank evaluates its
 * local stencil rows (33 shifts, shared coefficients across B RHS) against
 * the replicated global neighbor fields.  Avoids per-RHS slave spawns and
 * per-direction halo messages of the scalar distributed coarse dslash.
 * Supports axis-separable non-uniform grids: each rank block has its own
 * local volume/layout inside the concatenated gather (variable offsets,
 * variable-point-to-point peer exchange, per-neighbor volume stride). */
typedef struct {
    int valid, E, X, Y, Z, T, n_rhs, nranks;
    int grid[4], coord[4];
    uint64_t axis_sig;
    int64_t total_elems;
    int64_t *rank_off;
    int64_t *rank_elems;
    int64_t *rank_vol;
    int64_t *nb_off;
    int64_t *nb_vol;
    int *nb_peer;
} QswCoarseNbCache;
static QswCoarseNbCache g_coarse_nb_cache;

static void coarse_nb_cache_free(QswCoarseNbCache *c)
{
    free(c->rank_off);
    free(c->rank_elems);
    free(c->rank_vol);
    free(c->nb_off);
    free(c->nb_vol);
    free(c->nb_peer);
    memset(c, 0, sizeof(*c));
}

static uint64_t coarse_axis_sig(const QswBase *b,
                                const int axis[4][QSW_MG_AXIS_MAX],
                                const int64_t G[4])
{
    uint64_t sig = UINT64_C(1469598103934665603);
    int d, k;
    for (d = 0; d < 4; ++d) {
        sig = (sig ^ (uint64_t)(uint32_t)b->grid[d]) *
              UINT64_C(1099511628211);
        sig = (sig ^ (uint64_t)G[d]) * UINT64_C(1099511628211);
        for (k = 0; k < b->grid[d]; ++k)
            sig = (sig ^ (uint64_t)(uint32_t)axis[d][k]) *
                  UINT64_C(1099511628211);
    }
    return sig;
}

static const QswCoarseNbCache *coarse_nb_table(
    const QswBase *b, int E, int X, int Y, int Z, int T, int n_rhs,
    int nranks, const int axis[4][QSW_MG_AXIS_MAX], const int64_t G[4])
{
    QswCoarseNbCache *c = &g_coarse_nb_cache;
    int gd[4];
    int64_t origin[4][QSW_MG_AXIS_MAX];
    int64_t vol = (int64_t)X * Y * Z * T;
    uint64_t sig;
    int d, k, r, cidx;
    static const int pairs[6][2] = {
        {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
    };
    if (vol <= 0 || E <= 0 || n_rhs <= 0 || nranks <= 0) return 0;
    for (d = 0; d < 4; ++d) gd[d] = b->grid[d];
    sig = coarse_axis_sig(b, axis, G);
    if (c->valid && c->E == E && c->X == X && c->Y == Y && c->Z == Z &&
        c->T == T && c->n_rhs == n_rhs && c->nranks == nranks &&
        c->axis_sig == sig &&
        memcmp(c->grid, b->grid, sizeof(gd)) == 0 &&
        memcmp(c->coord, b->coord, sizeof(gd)) == 0)
        return c;
    coarse_nb_cache_free(c);
    for (d = 0; d < 4; ++d) {
        int64_t acc = 0;
        int64_t expect = (d == 0) ? X : (d == 1) ? Y : (d == 2) ? Z : T;
        if (gd[d] <= 0 || b->coord[d] < 0 || b->coord[d] >= gd[d])
            return 0;
        for (k = 0; k < gd[d]; ++k) {
            if (axis[d][k] <= 0) return 0;
            origin[d][k] = acc;
            acc += axis[d][k];
        }
        if (acc != G[d]) return 0;
        if (axis[d][b->coord[d]] != expect) return 0;
    }
    c->rank_off = (int64_t *)malloc((size_t)nranks * sizeof(int64_t));
    c->rank_elems = (int64_t *)malloc((size_t)nranks * sizeof(int64_t));
    c->rank_vol = (int64_t *)malloc((size_t)nranks * sizeof(int64_t));
    c->nb_off = (int64_t *)malloc((size_t)vol * 33u * sizeof(int64_t));
    c->nb_vol = (int64_t *)malloc((size_t)vol * 33u * sizeof(int64_t));
    c->nb_peer = (int *)malloc((size_t)vol * 33u * sizeof(int));
    if (c->rank_off == 0 || c->rank_elems == 0 || c->rank_vol == 0 ||
        c->nb_off == 0 || c->nb_vol == 0 || c->nb_peer == 0) {
        coarse_nb_cache_free(c);
        return 0;
    }
    {
        int64_t off = 0;
        for (r = 0; r < nranks; ++r) {
            int rem = r, coord_r[4], vol_r = 1;
            int64_t elems;
            for (d = 3; d >= 0; --d) {
                coord_r[d] = rem % gd[d];
                rem /= gd[d];
                vol_r *= axis[d][coord_r[d]];
            }
            if (rem != 0 || vol_r <= 0) {
                coarse_nb_cache_free(c);
                return 0;
            }
            elems = (int64_t)n_rhs * E * (int64_t)vol_r;
            if (elems <= 0 || off > INT64_MAX - elems) {
                coarse_nb_cache_free(c);
                return 0;
            }
            c->rank_off[r] = off;
            c->rank_elems[r] = elems;
            c->rank_vol[r] = vol_r;
            off += elems;
        }
        c->total_elems = off;
    }
    for (cidx = 0; cidx < (int)vol; ++cidx) {
        int t = cidx % T, rem = cidx / T;
        int z = rem % Z; rem /= Z;
        int y = rem % Y, x = rem / Y;
        int g0[4];
        int slot;
        g0[0] = (int)(origin[0][b->coord[0]] + x);
        g0[1] = (int)(origin[1][b->coord[1]] + y);
        g0[2] = (int)(origin[2][b->coord[2]] + z);
        g0[3] = (int)(origin[3][b->coord[3]] + t);
        for (slot = 0; slot < 33; ++slot) {
            int ds[4] = {0, 0, 0, 0};
            int cx[4], lx[4], j, rk;
            int64_t li, off, vp = 1;
            if (slot >= 1 && slot <= 8) {
                int idx = slot - 1;
                int pm = idx / 4, dd = idx % 4;
                ds[dd] = (pm == 0) ? 1 : -1;
            } else if (slot >= 9) {
                int dslot = slot - 9;
                int pi = dslot / 4, rem2 = dslot % 4;
                int s1i = rem2 / 2, s2i = rem2 % 2;
                ds[pairs[pi][0]] += (s1i == 0) ? 1 : -1;
                ds[pairs[pi][1]] += (s2i == 0) ? 1 : -1;
            }
            for (j = 0; j < 4; ++j) {
                int v = g0[j] + ds[j];
                int ng = (int)(((int64_t)v % G[j] + G[j]) % G[j]);
                int seg = 0;
                while (seg < gd[j] - 1 &&
                       ng >= origin[j][seg] + axis[j][seg])
                    ++seg;
                cx[j] = seg;
                lx[j] = (int)(ng - origin[j][seg]);
                vp *= axis[j][seg];
            }
            rk = cx[3] + gd[3] * (cx[2] + gd[2] *
                 (cx[1] + gd[1] * cx[0]));
            if (rk < 0 || rk >= nranks) {
                coarse_nb_cache_free(c);
                return 0;
            }
            li = (((int64_t)lx[0] * axis[1][cx[1]] + lx[1]) *
                  axis[2][cx[2]] + lx[2]) * axis[3][cx[3]] + lx[3];
            off = c->rank_off[rk] + li;
            c->nb_off[(int64_t)cidx * 33 + slot] = off;
            c->nb_vol[(int64_t)cidx * 33 + slot] = vp;
            c->nb_peer[(int64_t)cidx * 33 + slot] = rk;
        }
    }
    c->valid = 1;
    c->E = E; c->X = X; c->Y = Y; c->Z = Z; c->T = T;
    c->n_rhs = n_rhs; c->nranks = nranks;
    c->axis_sig = sig;
    memcpy(c->grid, b->grid, sizeof(gd));
    memcpy(c->coord, b->coord, sizeof(gd));
    return c;
}

static int coarse_rep_matvec_c64(int E, int X, int Y, int Z, int T,
                                 const void *sitting, const void *hop_nn,
                                 const void *hop_diag, int n_rhs,
                                 const QswCoarseNbCache *cache,
                                 const void *gather, void *out_local)
{
    const qsw_c64 *sit = (const qsw_c64 *)sitting;
    const qsw_c64 *nn = (const qsw_c64 *)hop_nn;
    const qsw_c64 *dg = (const qsw_c64 *)hop_diag;
    const qsw_c64 *gin = (const qsw_c64 *)gather;
    qsw_c64 *out = (qsw_c64 *)out_local;
    int64_t vol = (int64_t)X * Y * Z * T;
    const int64_t *nb_off, *nb_vol;
    int c, slot;
    if (n_rhs <= 0 || n_rhs > 16 || E <= 0 || E > 64) return QSW_STATUS_INVALID;
    if (cache == 0 || !cache->valid) return QSW_STATUS_INTERNAL;
    nb_off = cache->nb_off;
    nb_vol = cache->nb_vol;
    memset(out, 0, (size_t)n_rhs * (size_t)E * (size_t)vol *
                    sizeof(qsw_c64));
    /* Coefficient-streaming order: for each slot and (j,e) matrix element,
     * stream the vol coefficients contiguously while accumulating all c
     * sites / RHS in the compact local output buffer (fits cache for the
     * production vol=36 coarse block).  Previous site/slot order strided
     * through the 150 KB stencil for every c and copied iv tiles twice. */
    for (slot = 0; slot < 33; ++slot) {
        const qsw_c64 *cbase;
        int j, e, rr;
        if (slot == 0) {
            cbase = sit;
        } else if (slot <= 8) {
            int idx = slot - 1;
            int pm = idx / 4;
            int d = idx % 4;
            cbase = nn + ((int64_t)(pm * 4 + d) * E * E) * vol;
        } else {
            int dslot = slot - 9;
            int pi = dslot / 4;
            int rem2 = dslot % 4;
            int s1i = rem2 / 2;
            int s2i = rem2 % 2;
            cbase = dg + ((int64_t)((s1i * 2 + s2i) * 6 + pi) *
                          E * E) * vol;
        }
        for (j = 0; j < E; ++j) {
            for (e = 0; e < E; ++e) {
                const qsw_c64 *coefb = cbase +
                    (int64_t)(j * E + e) * vol;
                for (c = 0; c < (int)vol; ++c) {
                    qsw_c64 coef = coefb[c];
                    int64_t idx = (int64_t)c * 33 + slot;
                    int64_t vp = nb_vol[idx];
                    const qsw_c64 *src0 = gin + nb_off[idx] +
                                          (int64_t)e * vp;
                    for (rr = 0; rr < n_rhs; ++rr) {
                        const qsw_c64 *xp = src0 + (int64_t)rr * E * vp;
                        qsw_c64 *op = out +
                            (int64_t)(rr * E + j) * vol + c;
                        float xr = xp->re, xi = xp->im;
                        op->re += coef.re * xr - coef.im * xi;
                        op->im += coef.re * xi + coef.im * xr;
                    }
                }
            }
        }
    }
    return QSW_STATUS_OK;
}

#ifdef QSW_WITH_MPI
/* Sparse neighbor exchange for replicated coarse-matvec input.  Derives the
 * distinct neighbor ranks from the cached 33-shift table and exchanges each
 * rank's own variable-size [r][E][local_site] block into the peer-specific
 * gather offset; supports axis-separable non-uniform local volumes. */
static int coarse_nb_exchange(const QswBase *b, const void *local,
                              void *gather, int myrank, int nranks,
                              const QswCoarseNbCache *cache,
                              size_t bytes_local)
{
    int peers[64], npeers = 0, i, j;
    MPI_Request reqs[128];
    int nreq = 0;
    int64_t c, slot;
    if (cache == 0 || !cache->valid || myrank < 0 || myrank >= nranks)
        return QSW_STATUS_INTERNAL;
    if (bytes_local > (size_t)INT_MAX) return QSW_STATUS_MEMORY;
    memcpy((char *)gather +
               (size_t)cache->rank_off[myrank] * sizeof(qsw_c64),
           local, bytes_local);
    for (c = 0; c < cache->rank_vol[myrank]; ++c) {
        for (slot = 0; slot < 33; ++slot) {
            int peer = cache->nb_peer[(int64_t)c * 33 + slot];
            if (peer == myrank || peer < 0 || peer >= nranks) continue;
            for (j = 0; j < npeers; ++j)
                if (peers[j] == peer) break;
            if (j == npeers) {
                if (npeers >= 64) return QSW_STATUS_MEMORY;
                peers[npeers++] = peer;
            }
        }
    }
    (void)b;
    for (i = 0; i < npeers; ++i) {
        int peer = peers[i];
        int pr = 0;
        MPI_Comm comm = MPI_COMM_WORLD;
        int send_tag = 4300 + myrank * nranks + peer;
        int recv_tag = 4300 + peer * nranks + myrank;
        size_t peer_bytes;
        int recv_count, send_count;
        if (cache->rank_elems[peer] <= 0 ||
            (uint64_t)cache->rank_elems[peer] >
                (uint64_t)SIZE_MAX / sizeof(qsw_c64))
            return QSW_STATUS_MEMORY;
        peer_bytes = (size_t)cache->rank_elems[peer] * sizeof(qsw_c64);
        if (peer_bytes > (size_t)INT_MAX) return QSW_STATUS_MEMORY;
        recv_count = (int)peer_bytes;
        send_count = (int)bytes_local;
        qsw_comm_for_rank(peer, &pr, &comm);
        if (q_mpi_irecv((void *)((char *)gather +
                                 (size_t)cache->rank_off[peer] *
                                     sizeof(qsw_c64)),
                        recv_count, MPI_BYTE, pr, recv_tag, comm,
                        &reqs[nreq++]) != MPI_SUCCESS ||
            q_mpi_isend((void *)local, send_count, MPI_BYTE, pr, send_tag,
                        comm, &reqs[nreq++]) != MPI_SUCCESS)
            return QSW_STATUS_INTERNAL;
    }
    if (nreq > 0 &&
        q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS)
        return QSW_STATUS_INTERNAL;
    return QSW_STATUS_OK;
}
#endif

/* Lockstep batch version of applyMultigridACoarseSolveQsw for c64 coarse
 * fields: B RHS BiCGStab recurrences sharing replicated-input matvec and
 * batched MPI collective dots.  Convergence checks the per-RHS relative
 * residual against tol after each iteration (matching the single-RHS native
 * coarse solver contract) and stops when all RHS meet tol or max_iter.
 * Uniform axis decompositions use the host replicated batch matvec; for
 * axis-separable non-uniform local blocks the default routes to per-RHS
 * native applyMultigridACoarseSolveQsw (variable-offset host path opt-in via
 * PYQSW_MG_COARSE_HOST_NONUNIFORM=1).  Returns completed iterations. */
static int applyMultigridACoarseSolveBatchQsw(
    long long x_out_batch, long long b_in_batch, long long sitting,
    long long hop_nn, long long hop_diag, long long set_ptrs,
    long long params, int max_iter, double tol, int n_rhs, int *out_it)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status, E, X, Y, Z, T, dtype, it = 0, rr;
    int n_local, rank_elems, nranks = 1, vol;
    int use_nb = 0, myrank = 0, nonuniform = 0;
    const QswCoarseNbCache *cache = 0;
    size_t bytes_local, gather_bytes = 0;
    void *mem = 0, *gather = 0;
    char *base;
    qsw_c64 *x, *r, *rhat, *pvec, *v, *ss, *t, *w;
    qsw_acc rho[16], rho_old[16], alpha[16], omega[16], beta[16];
    qsw_acc rho_new[16], den[16], ts[16], tt[16];
    qsw_acc rs[16], rt[16], rho_cache[16];
    int rho_valid = 0;
    double loc[256], red[256];
    double bnorm[16], res_norm[16], res_red[16];
    if (out_it) *out_it = 0;
    if (x_out_batch == 0 || b_in_batch == 0 || sitting == 0 ||
        hop_nn == 0 || params == 0 || max_iter < 0 || n_rhs <= 0 ||
        n_rhs > 16 || !isfinite(tol) || tol <= 0.0)
        return QSW_STATUS_INVALID;
    status = resolve_mg_state(p, s, &b);
    if (status != QSW_STATUS_OK) return status;
    dtype = b.dtype;
    if (dtype != QSW_LAT_C64) return QSW_STATUS_UNSUPPORTED;
    E = p[QSW_MG_LEVEL1_E]; X = p[QSW_MG_LEVEL1_X];
    Y = p[QSW_MG_LEVEL1_Y]; Z = p[QSW_MG_LEVEL1_Z];
    T = p[QSW_MG_LEVEL1_T];
    if (E <= 0 || E > 64 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0)
        return QSW_STATUS_INVALID;
    for (rr = 0; rr < 4; ++rr)
        nranks *= b.grid[rr];
    if (nranks <= 0) return QSW_STATUS_INTERNAL;
    {
        int local_c[4] = {X, Y, Z, T};
        int axis_c[4][QSW_MG_AXIS_MAX];
        int64_t Gc[4], Oc[4];
        if (!mg_axis_tables(&b, local_c, Gc, Oc, axis_c))
            return QSW_STATUS_UNSUPPORTED;
        if (b.coord[0] < 0 || b.coord[0] >= b.grid[0] ||
            b.coord[1] < 0 || b.coord[1] >= b.grid[1] ||
            b.coord[2] < 0 || b.coord[2] >= b.grid[2] ||
            b.coord[3] < 0 || b.coord[3] >= b.grid[3] ||
            axis_c[0][b.coord[0]] != X || axis_c[1][b.coord[1]] != Y ||
            axis_c[2][b.coord[2]] != Z || axis_c[3][b.coord[3]] != T)
            return QSW_STATUS_UNSUPPORTED;
        {
            int d, k;
            for (d = 0; d < 4; ++d) {
                int own = (d == 0) ? X : (d == 1) ? Y : (d == 2) ? Z : T;
                for (k = 0; k < b.grid[d]; ++k)
                    if (axis_c[d][k] != own) nonuniform = 1;
            }
        }
        cache = coarse_nb_table(&b, E, X, Y, Z, T, n_rhs, nranks,
                                axis_c, Gc);
        if (cache == 0) return QSW_STATUS_MEMORY;
    }
    vol = X * Y * Z * T;
    n_local = E * vol;
    rank_elems = n_rhs * n_local;
    bytes_local = (size_t)rank_elems * sizeof(qsw_c64);
    if (n_rhs > INT_MAX / (E * vol)) return QSW_STATUS_MEMORY;
#ifdef QSW_WITH_MPI
    if (b.mpi_mode && mpi_multi() && nranks > 1) {
        use_nb = 1;
        myrank = g_mpi_rank;
        if (myrank < 0 || myrank >= nranks) return QSW_STATUS_INTERNAL;
    }
#endif
    if (cache->rank_vol[myrank] != vol ||
        cache->rank_elems[myrank] != rank_elems)
        return QSW_STATUS_INTERNAL;
    if (nranks == 1) {
        /* Single-rank uniform coarse blocks: use the native wide coarse
         * BiCGStab per RHS (64-slave LDM/DMA kernel) instead of the scalar
         * host replicated batch matvec, which dominates at larger coarse
         * volumes (L16 E4: host replicated ~12s vs ~0.15s native per-RHS). */
        size_t per_rhs = (size_t)E * (size_t)vol * sizeof(qsw_c64);
        int max_it = 0;
        for (rr = 0; rr < n_rhs; ++rr) {
            long long xo = (long long)(intptr_t)(
                (char *)(intptr_t)x_out_batch + (size_t)rr * per_rhs);
            long long bi = (long long)(intptr_t)(
                (char *)(intptr_t)b_in_batch + (size_t)rr * per_rhs);
            int it_r = applyMultigridACoarseSolveQsw(
                xo, bi, sitting, hop_nn, hop_diag, set_ptrs, params,
                max_iter, tol);
            if (it_r > max_it) max_it = it_r;
        }
        if (out_it) *out_it = max_it;
        return QSW_STATUS_OK;
    }
    if (nonuniform) {
        const char *he = getenv("PYQSW_MG_COARSE_HOST_NONUNIFORM");
        int host_nonuniform = he != 0 && he[0] != '\0' && he[0] != '0';
        if (!host_nonuniform) {
            /* Axis-separable non-uniform local coarse blocks: the native
             * distributed coarse BiCGStab (per RHS) is faster than the host
             * replicated scalar matvec on the swapped/non-uniform path while
             * preserving the same per-RHS tolerance contract.  The generic
             * variable-offset host replicated batch path above/after remains
             * available via PYQSW_MG_COARSE_HOST_NONUNIFORM=1. */
            size_t per_rhs = (size_t)E * (size_t)vol * sizeof(qsw_c64);
            int max_it = 0;
            for (rr = 0; rr < n_rhs; ++rr) {
                long long xo = (long long)(intptr_t)(
                    (char *)(intptr_t)x_out_batch + (size_t)rr * per_rhs);
                long long bi = (long long)(intptr_t)(
                    (char *)(intptr_t)b_in_batch + (size_t)rr * per_rhs);
                int it_r = applyMultigridACoarseSolveQsw(
                    xo, bi, sitting, hop_nn, hop_diag, set_ptrs, params,
                    max_iter, tol);
                if (it_r > max_it) max_it = it_r;
            }
            if (out_it) *out_it = max_it;
            return QSW_STATUS_OK;
        }
    }
    if (cache->total_elems <= 0 ||
        (uint64_t)cache->total_elems >
            (uint64_t)SIZE_MAX / sizeof(qsw_c64))
        return QSW_STATUS_MEMORY;
    gather_bytes = (size_t)cache->total_elems * sizeof(qsw_c64);
    mem = malloc(bytes_local * 7u);
    if (mem == 0) return QSW_STATUS_MEMORY;
    if (nranks > 1) {
        gather = malloc(gather_bytes);
        if (gather == 0) { free(mem); return QSW_STATUS_MEMORY; }
    }
    base = (char *)mem;
    x = (qsw_c64 *)(base + 0 * bytes_local);
    r = (qsw_c64 *)(base + 1 * bytes_local);
    rhat = (qsw_c64 *)(base + 2 * bytes_local);
    pvec = (qsw_c64 *)(base + 3 * bytes_local);
    v = (qsw_c64 *)(base + 4 * bytes_local);
    ss = (qsw_c64 *)(base + 5 * bytes_local);
    t = (qsw_c64 *)(base + 6 * bytes_local);
    w = ss; /* reuse ss as p-update scratch (single solver had separate w) */
    memset(x, 0, bytes_local);
    memset(pvec, 0, bytes_local);
    memset(v, 0, bytes_local);
    memcpy(r, (const void *)(intptr_t)b_in_batch, bytes_local);
    memcpy(rhat, (const void *)(intptr_t)b_in_batch, bytes_local);
    for (rr = 0; rr < n_rhs; ++rr) {
        const qsw_c64 *bb = r + (int64_t)rr * n_local;
        double sum = 0.0;
        int i;
        for (i = 0; i < n_local; ++i) {
            double ar = (double)bb[i].re, ai = (double)bb[i].im;
            sum += ar * ar + ai * ai;
        }
        res_norm[rr] = sum;
    }
#ifdef QSW_WITH_MPI
    if (b.mpi_mode && mpi_multi()) {
        if (q_mpi_allreduce(res_norm, res_red, n_rhs, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS) {
            free(gather); free(mem); return QSW_STATUS_INTERNAL;
        }
        for (rr = 0; rr < n_rhs; ++rr)
            bnorm[rr] = sqrt(res_red[rr] > 0.0 ? res_red[rr] : 0.0);
    } else
#endif
    {
        for (rr = 0; rr < n_rhs; ++rr)
            bnorm[rr] = sqrt(res_norm[rr] > 0.0 ? res_norm[rr] : 0.0);
    }
    {
        int all_zero = 1;
        for (rr = 0; rr < n_rhs; ++rr)
            if (bnorm[rr] != 0.0) all_zero = 0;
        if (all_zero) {
            memcpy((void *)(intptr_t)x_out_batch, x, bytes_local);
            if (out_it) *out_it = 0;
            free(gather);
            free(mem);
            return QSW_STATUS_OK;
        }
    }
    for (rr = 0; rr < n_rhs; ++rr) {
        rho[rr] = qc_make(1.0, 0.0);
        rho_old[rr] = qc_make(1.0, 0.0);
        alpha[rr] = qc_make(1.0, 0.0);
        omega[rr] = qc_make(1.0, 0.0);
        beta[rr] = qc_make(0.0, 0.0);
    }
    for (it = 0; it < max_iter; ++it) {
        int stop = 0;
        /* rho_new = <rhat, r>; iterations after the first reuse the value
         * combined into the previous step's ts/tt/rs/rt allreduce. */
        if (rho_valid) {
            for (rr = 0; rr < n_rhs; ++rr) rho_new[rr] = rho_cache[rr];
            rho_valid = 0;
        } else {
            for (rr = 0; rr < n_rhs; ++rr) {
                qsw_acc sum = qc_make(0.0, 0.0);
                int i;
                const qsw_c64 *a = rhat + (int64_t)rr * n_local;
                const qsw_c64 *bb = r + (int64_t)rr * n_local;
                for (i = 0; i < n_local; ++i) {
                    qsw_acc av = qc_make(a[i].re, a[i].im);
                    qsw_acc bv = qc_make(bb[i].re, bb[i].im);
                    sum = qc_add(sum, qc_mul(qc_make(av.re, -av.im), bv));
                }
                loc[2 * rr] = sum.re; loc[2 * rr + 1] = sum.im;
                rho_new[rr] = sum;
            }
#ifdef QSW_WITH_MPI
            if (b.mpi_mode && mpi_multi()) {
                if (q_mpi_allreduce(loc, red, 2 * n_rhs, MPI_DOUBLE, MPI_SUM,
                                    MPI_COMM_WORLD) != MPI_SUCCESS) {
                    free(gather); free(mem); return QSW_STATUS_INTERNAL;
                }
                for (rr = 0; rr < n_rhs; ++rr)
                    rho_new[rr] = qc_make(red[2 * rr], red[2 * rr + 1]);
            }
#endif
        }
        for (rr = 0; rr < n_rhs; ++rr) {
            if (qc_abs2(rho_new[rr]) < 1.0e-300) stop = 1;
            beta[rr] = qc_mul(qc_div(rho_new[rr], rho[rr]),
                              qc_div(alpha[rr], omega[rr]));
        }
        if (stop) break;
        /* w = p - omega*v; p = r + beta*w */
        for (rr = 0; rr < n_rhs; ++rr) {
            int i;
            qsw_c64 *pr = pvec + (int64_t)rr * n_local;
            const qsw_c64 *vr = v + (int64_t)rr * n_local;
            const qsw_c64 *rrv = r + (int64_t)rr * n_local;
            qsw_acc om = omega[rr], bt = beta[rr];
            for (i = 0; i < n_local; ++i) {
                qsw_acc pv = qc_make(pr[i].re, pr[i].im);
                qsw_acc vv = qc_make(vr[i].re, vr[i].im);
                qsw_acc rv = qc_make(rrv[i].re, rrv[i].im);
                qsw_acc tmp = qc_sub(pv, qc_mul(om, vv));
                qsw_acc outv = qc_add(rv, qc_mul(bt, tmp));
                pr[i].re = (float)outv.re; pr[i].im = (float)outv.im;
            }
        }
        /* v = A p */
        {
            const void *gp;
            if (nranks == 1) gp = pvec;
            else {
#ifdef QSW_WITH_MPI
                if (use_nb) {
                    status = coarse_nb_exchange(&b, pvec, gather,
                                                myrank, nranks, cache,
                                                bytes_local);
                    if (status != QSW_STATUS_OK) {
                        free(gather); free(mem); return status;
                    }
                } else if (q_mpi_allgather(
                               pvec, (int)bytes_local, MPI_BYTE,
                               gather, (int)bytes_local, MPI_BYTE,
                               MPI_COMM_WORLD) != MPI_SUCCESS) {
                    free(gather); free(mem); return QSW_STATUS_INTERNAL;
                }
                gp = gather;
#else
                gp = pvec;
#endif
            }
            status = coarse_rep_matvec_c64(E, X, Y, Z, T,
                                           (const void *)(intptr_t)sitting,
                                           (const void *)(intptr_t)hop_nn,
                                           (const void *)(intptr_t)hop_diag,
                                           n_rhs, cache, gp, v);
            if (status != QSW_STATUS_OK) { free(gather); free(mem); return status; }
        }
        /* den = <rhat, v> */
        for (rr = 0; rr < n_rhs; ++rr) {
            qsw_acc sum = qc_make(0.0, 0.0);
            int i;
            const qsw_c64 *a = rhat + (int64_t)rr * n_local;
            const qsw_c64 *bb = v + (int64_t)rr * n_local;
            for (i = 0; i < n_local; ++i) {
                qsw_acc av = qc_make(a[i].re, a[i].im);
                qsw_acc bv = qc_make(bb[i].re, bb[i].im);
                sum = qc_add(sum, qc_mul(qc_make(av.re, -av.im), bv));
            }
            loc[2 * rr] = sum.re; loc[2 * rr + 1] = sum.im;
            den[rr] = sum;
        }
#ifdef QSW_WITH_MPI
        if (b.mpi_mode && mpi_multi()) {
            if (q_mpi_allreduce(loc, red, 2 * n_rhs, MPI_DOUBLE, MPI_SUM,
                                MPI_COMM_WORLD) != MPI_SUCCESS) {
                free(gather); free(mem); return QSW_STATUS_INTERNAL;
            }
            for (rr = 0; rr < n_rhs; ++rr)
                den[rr] = qc_make(red[2 * rr], red[2 * rr + 1]);
        }
#endif
        for (rr = 0; rr < n_rhs; ++rr) {
            if (qc_abs2(den[rr]) < 1.0e-300) stop = 1;
            alpha[rr] = qc_div(rho_new[rr], den[rr]);
        }
        if (stop) break;
        /* ss = r - alpha*v */
        for (rr = 0; rr < n_rhs; ++rr) {
            int i;
            qsw_c64 *sr = ss + (int64_t)rr * n_local;
            const qsw_c64 *rrv = r + (int64_t)rr * n_local;
            const qsw_c64 *vr = v + (int64_t)rr * n_local;
            qsw_acc al = alpha[rr];
            for (i = 0; i < n_local; ++i) {
                qsw_acc rv = qc_make(rrv[i].re, rrv[i].im);
                qsw_acc vv = qc_make(vr[i].re, vr[i].im);
                qsw_acc outv = qc_sub(rv, qc_mul(al, vv));
                sr[i].re = (float)outv.re; sr[i].im = (float)outv.im;
            }
        }
        /* t = A ss */
        {
            const void *gs;
            if (nranks == 1) gs = ss;
            else {
#ifdef QSW_WITH_MPI
                if (use_nb) {
                    status = coarse_nb_exchange(&b, ss, gather,
                                                myrank, nranks, cache,
                                                bytes_local);
                    if (status != QSW_STATUS_OK) {
                        free(gather); free(mem); return status;
                    }
                } else if (q_mpi_allgather(
                               ss, (int)bytes_local, MPI_BYTE,
                               gather, (int)bytes_local, MPI_BYTE,
                               MPI_COMM_WORLD) != MPI_SUCCESS) {
                    free(gather); free(mem); return QSW_STATUS_INTERNAL;
                }
                gs = gather;
#else
                gs = ss;
#endif
            }
            status = coarse_rep_matvec_c64(E, X, Y, Z, T,
                                           (const void *)(intptr_t)sitting,
                                           (const void *)(intptr_t)hop_nn,
                                           (const void *)(intptr_t)hop_diag,
                                           n_rhs, cache, gs, t);
            if (status != QSW_STATUS_OK) { free(gather); free(mem); return status; }
        }
        /* ts = <t,ss>, tt = <t,t>, plus rs = <rhat,ss> and rt = <rhat,t>
         * fused into one allreduce so next iteration's rho needs no
         * collective: <rhat, ss - omega*t> = rs - omega*rt. */
        for (rr = 0; rr < n_rhs; ++rr) {
            qsw_acc sts = qc_make(0.0, 0.0), stt = qc_make(0.0, 0.0);
            qsw_acc srs = qc_make(0.0, 0.0), srt = qc_make(0.0, 0.0);
            int i;
            const qsw_c64 *tr = t + (int64_t)rr * n_local;
            const qsw_c64 *sr = ss + (int64_t)rr * n_local;
            const qsw_c64 *hr = rhat + (int64_t)rr * n_local;
            for (i = 0; i < n_local; ++i) {
                qsw_acc tv = qc_make(tr[i].re, tr[i].im);
                qsw_acc sv = qc_make(sr[i].re, sr[i].im);
                qsw_acc hv = qc_make(hr[i].re, hr[i].im);
                sts = qc_add(sts, qc_mul(qc_make(tv.re, -tv.im), sv));
                stt = qc_add(stt, qc_mul(qc_make(tv.re, -tv.im), tv));
                srs = qc_add(srs, qc_mul(qc_make(hv.re, -hv.im), sv));
                srt = qc_add(srt, qc_mul(qc_make(hv.re, -hv.im), tv));
            }
            loc[8 * rr] = sts.re; loc[8 * rr + 1] = sts.im;
            loc[8 * rr + 2] = stt.re; loc[8 * rr + 3] = stt.im;
            loc[8 * rr + 4] = srs.re; loc[8 * rr + 5] = srs.im;
            loc[8 * rr + 6] = srt.re; loc[8 * rr + 7] = srt.im;
            ts[rr] = sts; tt[rr] = stt; rs[rr] = srs; rt[rr] = srt;
        }
#ifdef QSW_WITH_MPI
        if (b.mpi_mode && mpi_multi()) {
            if (q_mpi_allreduce(loc, red, 8 * n_rhs, MPI_DOUBLE, MPI_SUM,
                                MPI_COMM_WORLD) != MPI_SUCCESS) {
                free(gather); free(mem); return QSW_STATUS_INTERNAL;
            }
            for (rr = 0; rr < n_rhs; ++rr) {
                ts[rr] = qc_make(red[8 * rr], red[8 * rr + 1]);
                tt[rr] = qc_make(red[8 * rr + 2], red[8 * rr + 3]);
                rs[rr] = qc_make(red[8 * rr + 4], red[8 * rr + 5]);
                rt[rr] = qc_make(red[8 * rr + 6], red[8 * rr + 7]);
            }
        }
#endif
        for (rr = 0; rr < n_rhs; ++rr) {
            if (qc_abs2(tt[rr]) < 1.0e-300) stop = 1;
            omega[rr] = qc_div(ts[rr], tt[rr]);
        }
        if (stop) break;
        /* x += alpha*p + omega*ss; r = ss - omega*t */
        for (rr = 0; rr < n_rhs; ++rr) {
            int i;
            qsw_c64 *xr = x + (int64_t)rr * n_local;
            qsw_c64 *rrv = r + (int64_t)rr * n_local;
            const qsw_c64 *pr = pvec + (int64_t)rr * n_local;
            const qsw_c64 *sr = ss + (int64_t)rr * n_local;
            const qsw_c64 *tr = t + (int64_t)rr * n_local;
            qsw_acc al = alpha[rr], om = omega[rr];
            for (i = 0; i < n_local; ++i) {
                qsw_acc xv = qc_make(xr[i].re, xr[i].im);
                qsw_acc pv = qc_make(pr[i].re, pr[i].im);
                qsw_acc sv = qc_make(sr[i].re, sr[i].im);
                qsw_acc tv = qc_make(tr[i].re, tr[i].im);
                qsw_acc nv = qc_add(xv, qc_add(qc_mul(al, pv),
                                               qc_mul(om, sv)));
                qsw_acc nr = qc_sub(sv, qc_mul(om, tv));
                xr[i].re = (float)nv.re; xr[i].im = (float)nv.im;
                rrv[i].re = (float)nr.re; rrv[i].im = (float)nr.im;
            }
            rho_old[rr] = rho[rr];
            rho[rr] = rho_new[rr];
            rho_cache[rr] = qc_sub(rs[rr], qc_mul(omega[rr], rt[rr]));
        }
        rho_valid = 1;
        for (rr = 0; rr < n_rhs; ++rr) {
            const qsw_c64 *rrv = r + (int64_t)rr * n_local;
            double sum = 0.0;
            int i;
            for (i = 0; i < n_local; ++i) {
                double ar = (double)rrv[i].re, ai = (double)rrv[i].im;
                sum += ar * ar + ai * ai;
            }
            res_norm[rr] = sum;
        }
#ifdef QSW_WITH_MPI
        if (b.mpi_mode && mpi_multi()) {
            if (q_mpi_allreduce(res_norm, res_red, n_rhs, MPI_DOUBLE,
                                MPI_SUM, MPI_COMM_WORLD) != MPI_SUCCESS) {
                free(gather); free(mem); return QSW_STATUS_INTERNAL;
            }
            for (rr = 0; rr < n_rhs; ++rr)
                res_norm[rr] = res_red[rr] > 0.0 ? res_red[rr] : 0.0;
        }
#endif
        {
            int all_done = 1;
            for (rr = 0; rr < n_rhs; ++rr) {
                if (bnorm[rr] == 0.0) continue;
                if (!(sqrt(res_norm[rr]) / bnorm[rr] < tol))
                    all_done = 0;
            }
            if (all_done) { ++it; break; }
        }
    }
    memcpy((void *)(intptr_t)x_out_batch, x, bytes_local);
    if (out_it) *out_it = it;
    free(gather);
    free(mem);
    return QSW_STATUS_OK;
}

static int64_t physical_null_index(int E_idx, int e_idx,
                                   int xf, int yf, int zf, int tf,
                                   int e, int Xf, int Yf, int Zf, int Tf,
                                   int Xc, int Yc, int Zc, int Tc)
{
    int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    int xc = xf / bx, dx = xf - xc * bx;
    int yc = yf / by, dy = yf - yc * by;
    int zc = zf / bz, dz = zf - zc * bz;
    int tc = tf / bt, dt = tf - tc * bt;
    int64_t idx = E_idx;
    idx = idx * e + e_idx;
    idx = idx * Xc + xc;
    idx = idx * bx + dx;
    idx = idx * Yc + yc;
    idx = idx * by + dy;
    idx = idx * Zc + zc;
    idx = idx * bz + dz;
    idx = idx * Tc + tc;
    idx = idx * bt + dt;
    return idx;
}

static int physical_transfer_common(int64_t E, int e, int Xf, int Yf, int Zf,
                                    int Tf, int Xc, int Yc, int Zc, int Tc,
                                    int dtype)
{
    if (E <= 0 || e <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0) return 0;
    if (Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc || (Tf & 1) != 0) return 0;
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) return 0;
    return 1;
}

static uint64_t nv_mix64(uint64_t x)
{
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static uint64_t nv_next(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

static qsw_acc nv_gauss(uint64_t *state)
{
    const double two_pi = 6.2831853071795864769;
    double u1 = ((double)(nv_next(state) >> 11) + 0.5) /
                9007199254740992.0;
    double u2 = ((double)(nv_next(state) >> 11) + 0.5) /
                9007199254740992.0;
    double r = sqrt(-2.0 * log(u1));
    return qc_make(r * cos(two_pi * u2), r * sin(two_pi * u2));
}

/* Function-port note (2026-12-25): CUDA-qcu Legacy-MG uses block-subspace
 * inverse iteration (nv_iters>=2, nv_tol~1e-2) + local CGS2, NOT random null
 * vectors.  Every MG component here must be numerically aligned against
 * PyQCU torch/kupl (or CUDA) at L8 before performance conclusions; random-null
 * and early E4/nv1 runs are not equivalent algorithm/config baselines. */
/* Forward declarations for the CUDA-aligned c64 null-builder inner solver
 * (defined below after the strict vector helpers). */
static qsw_acc strict_vdot(const void *a, const void *b, int dtype, int64_t n);
static void strict_vdot2(const void *a, const void *b, int dtype, int64_t n,
                         qsw_acc *ab, qsw_acc *aa);
static void strict_vzero(void *dst, int dtype, int64_t n);
static void strict_vcopy(void *dst, const void *src, int dtype, int64_t n);
static void strict_vaxpy(void *y, const void *x, qsw_acc alpha, int dtype,
                         int64_t n);
static void strict_vsubmul(void *y, const void *x, qsw_acc scale, int dtype,
                           int64_t n);
static void strict_vadd3(void *dst, const void *a, const void *b,
                         qsw_acc sb, const void *c, qsw_acc sc,
                         int dtype, int64_t n);
static void strict_vp_update(void *dst, const void *r, const void *p,
                             const void *v, qsw_acc omega, qsw_acc beta,
                             int dtype, int64_t n);
static int wide_mg_schur_raw(const QswBase *b, void *out, const void *in,
                             const void *clover_target,
                             const void *inv_other,
                             const void *sm_clover_target,
                             const void *sm_inv_other,
                             const void *sm_inv_target,
                             int parity, void *tmp0, void *tmp1,
                             size_t bytes);
static int null_schur_solve_round_c64(const QswBase *b, int parity,
                                      const void *sm_clover_target,
                                      const void *sm_inv_other,
                                      const void *sm_inv_target,
                                      int max_iter, double atol, int E,
                                      size_t bytes, void *flat, void *tmp0,
                                      void *tmp1);
static int null_schur_solve_round_v8_c64(const QswBase *b, int parity,
                                         const void *sm_clover_target,
                                         const void *sm_inv_other,
                                         int max_iter, double atol, int E,
                                         size_t bytes, void *flat);

/* Function-port note (2026-12-25): CUDA-qcu Legacy-MG uses block-subspace
 * inverse iteration (nv_iters>=2, nv_tol~1e-2) + local CGS2, NOT random null
 * vectors.  The c64 fast path below solves the unpreconditioned odd Schur
 * system S x = v (the same operator as the wide MG fine op) via the fused
 * mode3 S matvec and strict vector recurrences, matching CUDA's forced
 * odd-Schur inner solver/rhs.  c128 and pack-failure cases keep the original
 * full Clover BiCGStab path.
 * Every MG component here must be numerically aligned against PyQCU
 * torch/kupl (or CUDA) at L8 before performance conclusions. */
QSW_API int applyMultigridBuildNullVectorsQsw(
    long long blocked_out, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv, long long clover_odd_inv,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int nv_iters, unsigned long long seed, double nv_tol)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status = QSW_STATUS_OK, dtype, col, round, slot, parity;
    int64_t sites, nsites, bytes, st;
    size_t csize;
    double saved_atol = 0.0;
    int atol_saved = 0;
    void *flat = 0, *full_rhs = 0, *full_solution = 0;
    void *sm_ee = 0, *sm_oo = 0, *sm_eei = 0, *sm_ooi = 0;
    void *tmp0 = 0, *tmp1 = 0, *tgc = 0;
    const void *saved_tgc = 0, *saved_owner = 0;
    size_t tgc_bytes = 0;
    int tgc_set = 0, use_schur = 0;
    int max_iter = 0;
    (void)s;
    if (blocked_out == 0 || gauge == 0 || clover_even == 0 ||
        clover_odd == 0 || clover_even_inv == 0 || clover_odd_inv == 0 ||
        params == 0 || set_ptrs == 0 || E <= 0 || e != 12 ||
        Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
        nv_iters < 0 || !(nv_tol > 0.0) || !isfinite(nv_tol)) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    slot = slot_index(p);
    if (slot < 0 || !g_sets[slot].valid) return QSW_STATUS_INVALID;
    max_iter = p[QSW_MAX_ITER];
    parity = p[QSW_PARITY];
    if (parity != 0 && parity != 1) return QSW_STATUS_INVALID;
    if (b.dims[0] != Xf || b.dims[1] != Yf ||
        b.dims[2] != Zf || b.dims[3] != 2 * Tf) {
        return QSW_STATUS_INVALID;
    }
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    sites = (int64_t)Xf * Yf * Zf * Tf;
    nsites = (int64_t)e * sites;
    if (nsites <= 0 || (uint64_t)nsites > (uint64_t)SIZE_MAX / csize) {
        return QSW_STATUS_INVALID;
    }
    bytes = (int64_t)((uint64_t)nsites * csize);
    if ((uint64_t)E > (uint64_t)SIZE_MAX / (uint64_t)bytes ||
        (uint64_t)bytes > (uint64_t)SIZE_MAX / 4u) {
        return QSW_STATUS_MEMORY;
    }
    {
        int64_t blockvol = (int64_t)(Xf / Xc) * (Yf / Yc) *
                           (Zf / Zc) * (Tf / Tc);
        int64_t K = (int64_t)e * blockvol;
        if (E > K || K * (int64_t)csize > QSW_LDM_POOL_BYTES) {
            return QSW_STATUS_MEMORY;
        }
    }
    flat = malloc((size_t)E * (size_t)bytes);
    if (flat == 0) return QSW_STATUS_MEMORY;
    if (nv_iters > 0) {
        full_rhs = calloc(1, (size_t)(2 * bytes));
        full_solution = calloc(1, (size_t)(2 * bytes));
        if (full_rhs == 0 || full_solution == 0) {
            free(flat); free(full_rhs); free(full_solution);
            return QSW_STATUS_MEMORY;
        }
    }
    /* c64 fast path: pack the site-major S operator blocks once and solve
     * each round's columns with the fused mode3 Schur matvec. */
    if (dtype == QSW_LAT_C64 && nv_iters > 0 && max_iter > 0) {
        if (pack_clover_sm_c64((const void *)(intptr_t)clover_even,
                               b.half_sites, &sm_ee) == 1 &&
            pack_clover_sm_c64((const void *)(intptr_t)clover_odd,
                               b.half_sites, &sm_oo) == 1 &&
            pack_clover_sm_c64((const void *)(intptr_t)clover_even_inv,
                               b.half_sites, &sm_eei) == 1 &&
            pack_clover_sm_c64((const void *)(intptr_t)clover_odd_inv,
                               b.half_sites, &sm_ooi) == 1) {
            tmp0 = malloc((size_t)bytes);
            tmp1 = malloc((size_t)bytes);
            if (tmp0 != 0 && tmp1 != 0) {
                use_schur = 1;
                b.gauge = (const void *)(intptr_t)gauge;
                if (b.grid[3] > 1 &&
                    mixed_build_time_gauge(
                        &b, (const char *)(intptr_t)gauge, &tgc,
                        &tgc_bytes)) {
                    saved_tgc = g_time_gauge_cache;
                    saved_owner = g_time_gauge_owner;
                    g_time_gauge_cache = tgc;
                    g_time_gauge_owner = (const void *)(intptr_t)gauge;
                    tgc_set = 1;
                }
            }
        }
        if (!use_schur) {
            free(sm_ee); free(sm_oo); free(sm_eei); free(sm_ooi);
            free(tmp0); free(tmp1);
            sm_ee = sm_oo = sm_eei = sm_ooi = tmp0 = tmp1 = 0;
        }
    }
    /* Upstream CUDA null builder overrides the stored solver atol with
     * nv_tol for the inner Schur solves and restores it afterwards. */
    saved_atol = g_sets[slot].atol;
    g_sets[slot].atol = nv_tol;
    atol_saved = 1;
    g_mg_null_relax = 1;
    /* Deterministic complex Gaussian initial columns. */
    for (col = 0; col < E; ++col) {
        uint64_t state = nv_mix64(seed ^ (uint64_t)(0x9e3779b97f4a7c15ULL *
                                                   (uint64_t)(col + 1)));
        int64_t k;
        if (state == 0) state = UINT64_C(88172645463325252);
        for (k = 0; k < nsites; ++k) {
            wide_vecc_set((char *)flat + (size_t)col * (size_t)bytes,
                          dtype, k, nv_gauss(&state));
        }
    }
    for (round = 0; round < nv_iters; ++round) {
        if (use_schur) {
            const void *tgt = parity == 0 ? sm_ee : sm_oo;
            const void *inv_o = parity == 0 ? sm_ooi : sm_eei;
            const void *inv_t = parity == 0 ? sm_eei : sm_ooi;
            st = QSW_STATUS_UNSUPPORTED;
            if (E <= 8 && getenv("PYQSW_NULL_NO_V8") == 0)
                st = null_schur_solve_round_v8_c64(
                    &b, parity, tgt, inv_o, max_iter, nv_tol, E,
                    (size_t)bytes, flat);
            if (st == QSW_STATUS_UNSUPPORTED)
                st = null_schur_solve_round_c64(
                    &b, parity, tgt, inv_o, inv_t, max_iter, nv_tol, E,
                    (size_t)bytes, flat, tmp0, tmp1);
            if (st != QSW_STATUS_OK) { status = st; goto done; }
        } else {
            for (col = 0; col < E; ++col) {
                memset(full_rhs, 0, (size_t)(2 * bytes));
                memset(full_solution, 0, (size_t)(2 * bytes));
                memcpy((char *)full_rhs + bytes,
                       (char *)flat + (size_t)col * (size_t)bytes,
                       (size_t)bytes);
                st = applyCloverBistabCgQsw(
                    (long long)(intptr_t)full_solution,
                    (long long)(intptr_t)full_rhs,
                    gauge, clover_even, clover_odd, clover_even_inv,
                    clover_odd_inv, set_ptrs, params);
                if (st != QSW_STATUS_OK) { status = st; goto done; }
                memcpy((char *)flat + (size_t)col * (size_t)bytes,
                       (char *)full_solution + bytes, (size_t)bytes);
            }
        }
        {
            void *dest = (round + 1 < nv_iters)
                ? flat : (void *)(intptr_t)blocked_out;
            st = applyMultigridLocalOrthogonalizeQsw(
                (long long)(intptr_t)flat, (long long)(intptr_t)dest,
                E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, dtype);
            if (st != QSW_STATUS_OK) { status = st; goto done; }
        }
    }
    if (nv_iters == 0) {
        status = applyMultigridLocalOrthogonalizeQsw(
            (long long)(intptr_t)flat, blocked_out,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, dtype);
    }
done:
    if (tgc_set) {
        g_time_gauge_cache = saved_tgc;
        g_time_gauge_owner = saved_owner;
    }
    if (atol_saved) { g_sets[slot].atol = saved_atol; g_mg_null_relax = 0; }
    free(sm_ee); free(sm_oo); free(sm_eei); free(sm_ooi);
    free(tmp0); free(tmp1); free(tgc);
    free(flat); free(full_rhs); free(full_solution);
    return status;
}

static int spawn_mg_strict_transfer(
    const int32_t *p, int mode, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity, const void *null_vecs, const void *fine_in,
    const void *coarse_in, void *coarse_out, void *fine_out);

QSW_API int applyMultigridPhysicalProlongQsw(
    long long fine_out, long long coarse_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int dtype, parity, status;
    int64_t sites32;
    size_t csize, parity_bytes;
    char *fbase;
    (void)set_ptrs;
    if (params == 0 || fine_out == 0 || coarse_in == 0 || null_vectors == 0)
        return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (!physical_transfer_common(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                                  dtype))
        return QSW_STATUS_INVALID;
    sites32 = (int64_t)Xf * Yf * Zf * (Tf / 2);
    csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    if (sites32 <= 0 || (uint64_t)e > (uint64_t)SIZE_MAX / (uint64_t)csize ||
        (uint64_t)sites32 >
            (uint64_t)SIZE_MAX / ((uint64_t)e * (uint64_t)csize)) {
        return QSW_STATUS_MEMORY;
    }
    parity_bytes = (size_t)((int64_t)e * sites32) * csize;
    fbase = (char *)(intptr_t)fine_out;
    for (parity = 0; parity < 2; ++parity) {
        status = spawn_mg_strict_transfer(
            p, 1, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity,
            (const void *)(intptr_t)null_vectors, 0,
            (const void *)(intptr_t)coarse_in, 0,
            (void *)(fbase + (size_t)parity * parity_bytes));
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}

QSW_API int applyMultigridPhysicalRestrictQsw(
    long long coarse_out, long long fine_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int dtype, parity, status;
    int64_t sites32, cvol;
    size_t csize, parity_bytes, coarse_bytes;
    char *fbase;
    void *tmp;
    (void)set_ptrs;
    if (params == 0 || coarse_out == 0 || fine_in == 0 || null_vectors == 0)
        return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (!physical_transfer_common(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                                  dtype))
        return QSW_STATUS_INVALID;
    sites32 = (int64_t)Xf * Yf * Zf * (Tf / 2);
    cvol = (int64_t)Xc * Yc * Zc * Tc;
    csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    if (sites32 <= 0 || cvol <= 0 ||
        (uint64_t)e > (uint64_t)SIZE_MAX / (uint64_t)csize ||
        (uint64_t)sites32 >
            (uint64_t)SIZE_MAX / ((uint64_t)e * (uint64_t)csize) ||
        (uint64_t)E > (uint64_t)SIZE_MAX / (uint64_t)csize ||
        (uint64_t)cvol >
            (uint64_t)SIZE_MAX / ((uint64_t)E * (uint64_t)csize)) {
        return QSW_STATUS_MEMORY;
    }
    parity_bytes = (size_t)((int64_t)e * sites32) * csize;
    coarse_bytes = (size_t)((int64_t)E * cvol) * csize;
    tmp = malloc(coarse_bytes);
    if (tmp == 0) return QSW_STATUS_MEMORY;
    fbase = (char *)(intptr_t)fine_in;
    status = spawn_mg_strict_transfer(
        p, 0, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, 0,
        (const void *)(intptr_t)null_vectors,
        (const void *)(fbase), 0,
        (void *)(intptr_t)coarse_out, 0);
    if (status == QSW_STATUS_OK) {
        status = spawn_mg_strict_transfer(
            p, 0, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, 1,
            (const void *)(intptr_t)null_vectors,
            (const void *)(fbase + parity_bytes), 0,
            tmp, 0);
    }
    if (status == QSW_STATUS_OK) {
        status = vec_add_scaled(dtype, (int64_t)E * cvol,
                                (void *)(intptr_t)coarse_out,
                                (const void *)(intptr_t)coarse_out,
                                tmp, qc_make(1.0, 0.0));
    }
    free(tmp);
    return status;
}

QSW_API int applyMultigridLocalOrthogonalizeQsw(
    long long flat_in, long long blocked_out, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int data_type)
{
    QswMgOrthoArgs args;
    int64_t local_dim, bytes;
    size_t elem;
    int status;
    if (flat_in == 0 || blocked_out == 0 || E <= 0 || e <= 0 ||
        Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
        return QSW_STATUS_INVALID;
    }
    if (data_type != QSW_LAT_C64 && data_type != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    elem = (data_type == QSW_LAT_C128) ? 16u : 8u;
    local_dim = (int64_t)e * (Xf / Xc) * (Yf / Yc) * (Zf / Zc) * (Tf / Tc);
    if (local_dim <= 0 || E > local_dim) return QSW_STATUS_UNSUPPORTED;
    if ((uint64_t)local_dim > (uint64_t)SIZE_MAX / elem) {
        return QSW_STATUS_MEMORY;
    }
    bytes = local_dim * (int64_t)elem;
    if (bytes > (int64_t)QSW_LDM_POOL_BYTES) return QSW_STATUS_MEMORY;
    memset(&args, 0, sizeof(args));
    args.dtype = data_type;
    args.E = E; args.e = e;
    args.Xf = Xf; args.Yf = Yf; args.Zf = Zf; args.Tf = Tf;
    args.Xc = Xc; args.Yc = Yc; args.Zc = Zc; args.Tc = Tc;
    args.flat_in = (const void *)(intptr_t)flat_in;
    args.blocked_out = (void *)(intptr_t)blocked_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_ortho_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    if (args.error == 1) return QSW_STATUS_INVALID;
    if (args.error == 2) return QSW_STATUS_MEMORY;
    status = args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
    return status;
}

QSW_API int applyGaussGaugeQsw(long long gauge, long long set_ptrs,
                               long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    QswGaussArgs args;
    int dims[4];
    int64_t hs;
    int slot;
    int status;
    double sigma;
    if (params == 0 || gauge == 0) return QSW_STATUS_INVALID;
    slot = slot_index(p);
    if (slot < 0 || !g_sets[slot].valid) return QSW_STATUS_INVALID;
    status = validate_geometry(p, dims, &hs);
    if (status != QSW_STATUS_OK) return status;
    sigma = g_sets[slot].sigma;
    if (!isfinite(sigma) || sigma < 0.0) return QSW_STATUS_INVALID;
    memset(&b, 0, sizeof(b));
    b.dtype = p[QSW_DATA_TYPE];
    b.dims[0] = dims[0];
    b.dims[1] = dims[1];
    b.dims[2] = dims[2];
    b.dims[3] = dims[3];
    b.half_sites = hs;
    status = prepare_distribution(p, &b);
    if (status != QSW_STATUS_OK) return status;
    (void)s;
    memset(&args, 0, sizeof(args));
    args.dtype = b.dtype;
    args.dims[0] = b.dims[0];
    args.dims[1] = b.dims[1];
    args.dims[2] = b.dims[2];
    args.dims[3] = b.dims[3];
    args.half_sites = b.half_sites;
    args.sigma = sigma;
    args.seed = (uint64_t)(uint32_t)p[QSW_SEED];
    args.gauge = (void *)(intptr_t)gauge;
    args.grid[0] = b.grid[0];
    args.grid[1] = b.grid[1];
    args.grid[2] = b.grid[2];
    args.grid[3] = b.grid[3];
    args.coord[0] = b.coord[0];
    args.coord[1] = b.coord[1];
    args.coord[2] = b.coord[2];
    args.coord[3] = b.coord[3];
    {
        int local_d[4] = {b.dims[0], b.dims[1], b.dims[2], b.dims[3]};
        int axis_d[4][QSW_MG_AXIS_MAX];
        int64_t Gd[4], Od[4];
        int d;
        if (!mg_axis_tables(&b, local_d, Gd, Od, axis_d)) {
            return QSW_STATUS_INVALID;
        }
        for (d = 0; d < 4; ++d) {
            args.gdims[d] = Gd[d];
            args.origin[d] = Od[d];
        }
    }
    args.error = 0;
    if (athread_spawn(qsw_gauss_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}


/* ------------------------------ Multigrid basics ---------------------------- */

static int resolve_mg_state(const int32_t *p, const int64_t *s, QswBase *b)
{
    int dims[4];
    int64_t hs;
    int status;
    if (p == 0) return QSW_STATUS_INVALID;
    if (slot_index(p) < 0 || !g_sets[slot_index(p)].valid) {
        return QSW_STATUS_INVALID;
    }
    status = validate_geometry(p, dims, &hs);
    if (status != QSW_STATUS_OK) return status;
    memset(b, 0, sizeof(*b));
    b->dtype = p[QSW_DATA_TYPE];
    b->dims[0] = dims[0];
    b->dims[1] = dims[1];
    b->dims[2] = dims[2];
    b->dims[3] = dims[3];
    b->half_sites = hs;
    status = prepare_distribution(p, b);
    if (status != QSW_STATUS_OK) return status;
    /* Base MG transfer/coarse kernels are rank-local (caller supplies local
     * slices/ghosts), so MPI geometry is validated but not rejected. */
    (void)s;
    return QSW_STATUS_OK;
}

/* Generic 1-cell extended ghost field for full-site MG fields [E, X,Y,Z,T]
 * (component-major).  Four-pass sweep x->y->z->t fills faces, edges and
 * corners; interior local data sits at offset (1,1,1,1). */
static int build_mg_full_halo(const QswBase *mb, int E, const void *in,
                              void **ext_out, int64_t *ext_vol_out)
{
#ifdef QSW_WITH_MPI
    const int X = mb->dims[0], Y = mb->dims[1];
    const int Z = mb->dims[2], T = mb->dims[3];
    const int Xe = X + 2, Ye = Y + 2, Ze = Z + 2, Te = T + 2;
    const int de[4] = {Xe, Ye, Ze, Te};
    const size_t csize = (mb->dtype == QSW_LAT_C128) ? 16u : 8u;
    int64_t vol = (int64_t)X * Y * Z * T;
    int64_t ext_vol = (int64_t)Xe * Ye * Ze * Te;
    unsigned char *ext;
    int x, y, z, t, comp, d;
    if (!mb->mpi_mode || E <= 0 || vol <= 0 || ext_vol <= 0) {
        return QSW_STATUS_INVALID;
    }
    if ((uint64_t)E > SIZE_MAX / (uint64_t)ext_vol ||
        (uint64_t)E * (uint64_t)ext_vol > SIZE_MAX / csize) {
        return QSW_STATUS_MEMORY;
    }
    ext = (unsigned char *)malloc((size_t)E * (size_t)ext_vol * csize);
    if (ext == 0) return QSW_STATUS_MEMORY;
    memset(ext, 0, (size_t)E * (size_t)ext_vol * csize);
    for (comp = 0; comp < E; ++comp) {
        for (x = 0; x < X; ++x)
            for (y = 0; y < Y; ++y)
                for (z = 0; z < Z; ++z)
                    for (t = 0; t < T; ++t) {
                        int64_t si = (((int64_t)(x * Y + y) * Z + z) * T + t);
                        int64_t ei = ((((int64_t)(x + 1) * Ye + (y + 1)) * Ze +
                                       (z + 1)) * Te + (t + 1));
                        memcpy(ext + ((size_t)comp * (size_t)ext_vol +
                                      (size_t)ei) * csize,
                               (const unsigned char *)in +
                                   ((size_t)comp * (size_t)vol +
                                    (size_t)si) * csize, csize);
                    }
    }
    for (d = 0; d < 4; ++d) {
        int ranges[4][2];
        int other[3], k = 0;
        int a, i0, i1, i2;
        int Ld = de[d]; /* extended extent; interior slab indices 1 and Ld-2 */
        int64_t count = 1;
        size_t bbytes;
        unsigned char *send_lo, *send_hi, *recv_lo, *recv_hi;
        int slab_lo = 1, slab_hi = mb->dims[d];
        halo_slice_ranges(mb, d, ranges);
        for (a = 0; a < 4; ++a) if (a != d) other[k++] = a;
        for (a = 0; a < 4; ++a) {
            if (a == d) continue;
            count *= (ranges[a][1] - ranges[a][0]);
        }
        if ((uint64_t)count * (uint64_t)E > SIZE_MAX / csize)
            { free(ext); return QSW_STATUS_MEMORY; }
        bbytes = (size_t)count * (size_t)E * csize;
        if (bbytes > (size_t)INT_MAX) { free(ext); return QSW_STATUS_MEMORY; }
        send_lo = (unsigned char *)malloc(bbytes);
        send_hi = (unsigned char *)malloc(bbytes);
        recv_lo = (unsigned char *)malloc(bbytes);
        recv_hi = (unsigned char *)malloc(bbytes);
        if (!send_lo || !send_hi || !recv_lo || !recv_hi) {
            free(send_lo); free(send_hi); free(recv_lo); free(recv_hi);
            free(ext);
            return QSW_STATUS_MEMORY;
        }
#define MG_HALO_PACK(BUF, SLAB)                                                \
        do {                                                                   \
            int idx = 0;                                                       \
            for (i0 = ranges[other[0]][0]; i0 < ranges[other[0]][1]; ++i0)     \
                for (i1 = ranges[other[1]][0]; i1 < ranges[other[1]][1]; ++i1) \
                    for (i2 = ranges[other[2]][0]; i2 < ranges[other[2]][1]; ++i2) { \
                        int c[4]; int64_t es; int cc;                        \
                        c[other[0]] = i0; c[other[1]] = i1; c[other[2]] = i2; \
                        c[d] = (SLAB);                                     \
                        es = (((int64_t)c[0] * Ye + c[1]) * Ze + c[2]) * Te + c[3]; \
                        for (cc = 0; cc < E; ++cc)                         \
                            memcpy((BUF) + ((size_t)cc * (size_t)count +    \
                                           (size_t)idx) * csize,           \
                                   ext + ((size_t)cc * (size_t)ext_vol +   \
                                          (size_t)es) * csize, csize);     \
                        ++idx;                                             \
                    }                                                       \
        } while (0)
#define MG_HALO_UNPACK(BUF, SLAB)                                              \
        do {                                                                   \
            int idx = 0;                                                       \
            for (i0 = ranges[other[0]][0]; i0 < ranges[other[0]][1]; ++i0)     \
                for (i1 = ranges[other[1]][0]; i1 < ranges[other[1]][1]; ++i1) \
                    for (i2 = ranges[other[2]][0]; i2 < ranges[other[2]][1]; ++i2) { \
                        int c[4]; int64_t es; int cc;                        \
                        c[other[0]] = i0; c[other[1]] = i1; c[other[2]] = i2; \
                        c[d] = (SLAB);                                     \
                        es = (((int64_t)c[0] * Ye + c[1]) * Ze + c[2]) * Te + c[3]; \
                        for (cc = 0; cc < E; ++cc)                         \
                            memcpy(ext + ((size_t)cc * (size_t)ext_vol +   \
                                          (size_t)es) * csize,             \
                                   (BUF) + ((size_t)cc * (size_t)count +    \
                                            (size_t)idx) * csize, csize);   \
                        ++idx;                                             \
                    }                                                       \
        } while (0)
        MG_HALO_PACK(send_lo, slab_lo);
        MG_HALO_PACK(send_hi, slab_hi);
        if (mb->grid[d] <= 1) {
            MG_HALO_UNPACK(send_hi, 0);
            MG_HALO_UNPACK(send_lo, Ld - 1);
        } else {
            int cp[4], cn[4], rp, rn, pr, nr, tag_a, tag_b;
            MPI_Comm pc, nc;
            MPI_Request reqs[4];
            int nreq = 0, flag = 0;
            for (a = 0; a < 4; ++a) { cp[a] = mb->coord[a]; cn[a] = mb->coord[a]; }
            cp[d] = (mb->coord[d] + mb->grid[d] - 1) % mb->grid[d];
            cn[d] = (mb->coord[d] + 1) % mb->grid[d];
            rp = linear_rank(cp, mb->grid);
            rn = linear_rank(cn, mb->grid);
            qsw_comm_for_rank(rp, &pr, &pc);
            qsw_comm_for_rank(rn, &nr, &nc);
            tag_a = 3300 + d * 4 + 0; /* low face sent to prev */
            tag_b = 3300 + d * 4 + 1; /* high face sent to next */
            if (q_mpi_irecv(recv_lo, (int)bbytes, MPI_BYTE, pr,
                            tag_b, pc, &reqs[nreq++]) != MPI_SUCCESS ||
                q_mpi_irecv(recv_hi, (int)bbytes, MPI_BYTE, nr,
                            tag_a, nc, &reqs[nreq++]) != MPI_SUCCESS ||
                q_mpi_isend(send_hi, (int)bbytes, MPI_BYTE, nr,
                            tag_b, nc, &reqs[nreq++]) != MPI_SUCCESS ||
                q_mpi_isend(send_lo, (int)bbytes, MPI_BYTE, pr,
                            tag_a, pc, &reqs[nreq++]) != MPI_SUCCESS)
                flag = 1;
            if (!flag &&
                q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS)
                flag = 1;
            if (flag) {
                free(send_lo); free(send_hi); free(recv_lo); free(recv_hi);
                free(ext);
                return QSW_STATUS_INTERNAL;
            }
            MG_HALO_UNPACK(recv_lo, 0);
            MG_HALO_UNPACK(recv_hi, Ld - 1);
        }
#undef MG_HALO_PACK
#undef MG_HALO_UNPACK
        free(send_lo); free(send_hi); free(recv_lo); free(recv_hi);
    }
    *ext_out = ext;
    *ext_vol_out = ext_vol;
    return QSW_STATUS_OK;
#else
    (void)mb; (void)E; (void)in; (void)ext_out; (void)ext_vol_out;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int mg_coarse_dslash_mpi_correct(
    const QswBase *mb, int E, const void *hopping, const void *in, void *out,
    const void *ext, int64_t ext_vol)
{
#ifdef QSW_WITH_MPI
    const int X = mb->dims[0], Y = mb->dims[1];
    const int Z = mb->dims[2], T = mb->dims[3];
    const int Ye = Y + 2, Ze = Z + 2, Te = T + 2;
    const int dtype = mb->dtype;
    int64_t vol = (int64_t)X * Y * Z * T;
    if (!mb->mpi_mode) return QSW_STATUS_OK;
    {
        int x, y, z, t, dim, sign_idx, r, c;
        int coords[4];
        for (x = 0; x < X; ++x) {
            coords[0] = x;
            for (y = 0; y < Y; ++y) {
                coords[1] = y;
                for (z = 0; z < Z; ++z) {
                    coords[2] = z;
                    for (t = 0; t < T; ++t) {
                        int boundary = 0;
                        coords[3] = t;
                        for (dim = 0; dim < 4; ++dim) {
                            if (mb->grid[dim] > 1 &&
                                (coords[dim] == 0 ||
                                 coords[dim] == mb->dims[dim] - 1)) {
                                boundary = 1;
                                break;
                            }
                        }
                        if (!boundary) continue;
                        {
                            int64_t site = (((int64_t)(x * Y + y) * Z + z) * T + t);
                            for (dim = 0; dim < 4; ++dim) {
                                int Ld = mb->dims[dim];
                                int shift;
                                if (mb->grid[dim] <= 1) continue;
                                for (sign_idx = 0; sign_idx < 2; ++sign_idx) {
                                    int ncoord, ec[4], wc[4];
                                    int64_t esite, wsite;
                                    shift = (sign_idx == 0) ? 1 : -1;
                                    ncoord = coords[dim] + shift;
                                    if (ncoord >= 0 && ncoord < Ld) continue;
                                    {
                                        int dim2;
                                        for (dim2 = 0; dim2 < 4; ++dim2) {
                                            ec[dim2] = coords[dim2] + 1;
                                            wc[dim2] = coords[dim2];
                                        }
                                    }
                                    ec[dim] = coords[dim] + 1 + shift;
                                    wc[dim] = (ncoord + Ld) % Ld;
                                    {
                                        int xe = ec[0], ye = ec[1], ze = ec[2],
                                            te = ec[3];
                                        esite = (((int64_t)xe * Ye + ye) * Ze +
                                                 ze) * Te + te;
                                    }
                                    wsite = ((((int64_t)wc[0] * Y + wc[1]) * Z +
                                              wc[2]) * T + wc[3]);
                                    for (r = 0; r < E; ++r) {
                                        qsw_acc delta = qc_make(0.0, 0.0);
                                        for (c = 0; c < E; ++c) {
                                            int64_t ci = (((int64_t)
                                                (sign_idx * 4 + dim) * E + r) *
                                                E + c) * vol + site;
                                            qsw_acc coef = wide_vecc_get(
                                                hopping, dtype, ci);
                                            qsw_acc ve = wide_vecc_get(
                                                ext, dtype,
                                                (int64_t)c * ext_vol + esite);
                                            qsw_acc vw = wide_vecc_get(
                                                in, dtype,
                                                (int64_t)c * vol + wsite);
                                            delta = qc_add(delta, qc_mul(
                                                coef, qc_sub(ve, vw)));
                                        }
                                        if (delta.re != 0.0 || delta.im != 0.0) {
                                            qsw_acc cur = wide_vecc_get(
                                                out, dtype,
                                                (int64_t)r * vol + site);
                                            wide_vecc_set(
                                                out, dtype,
                                                (int64_t)r * vol + site,
                                                qc_add(cur, delta));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return QSW_STATUS_OK;
#else
    (void)mb; (void)E; (void)hopping; (void)in; (void)out; (void)ext;
    (void)ext_vol;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int mg_coarse_wide_mpi_correct(
    const QswBase *mb, int E, const void *hop_nn, const void *hop_diag,
    const void *in, void *out, const void *ext, int64_t ext_vol)
{
#ifdef QSW_WITH_MPI
    QswMgCoarseFixArgs args;
    if (!mb->mpi_mode) return QSW_STATUS_OK;
    memset(&args, 0, sizeof(args));
    args.dtype = mb->dtype;
    args.E = E;
    args.dims[0] = mb->dims[0]; args.dims[1] = mb->dims[1];
    args.dims[2] = mb->dims[2]; args.dims[3] = mb->dims[3];
    args.grid[0] = mb->grid[0]; args.grid[1] = mb->grid[1];
    args.grid[2] = mb->grid[2]; args.grid[3] = mb->grid[3];
    args.coord[0] = mb->coord[0]; args.coord[1] = mb->coord[1];
    args.coord[2] = mb->coord[2]; args.coord[3] = mb->coord[3];
    args.vol = (int64_t)mb->dims[0] * mb->dims[1] * mb->dims[2] * mb->dims[3];
    args.ext_vol = ext_vol;
    args.hop_nn = hop_nn;
    args.hop_diag = hop_diag;
    args.in = in;
    args.out = out;
    args.ext = ext;
    args.error = 0;
    if (athread_spawn(qsw_mg_wide_fix_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
#else
    (void)mb; (void)E; (void)hop_nn; (void)hop_diag; (void)in; (void)out;
    (void)ext; (void)ext_vol;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int mg_transfer_v8_supported(const QswBase *b, int E,
                                    int Xc, int Yc, int Zc, int Tc)
{
    int Xf, Yf, Zf, Tf, bx, by, bz;
    int64_t nsp;
    size_t fine_b, null_b, cout_b, out_b, off_out;
    if (b == 0 || E <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0)
        return 0;
    Xf = b->dims[0]; Yf = b->dims[1]; Zf = b->dims[2];
    if (b->dims[3] <= 0 || (b->dims[3] & 1)) return 0;
    Tf = b->dims[3] / 2;
    if (Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) return 0;
    bx = Xf / Xc; by = Yf / Yc; bz = Zf / Zc;
    if (bx <= 0 || by <= 0 || bz <= 0) return 0;
    nsp = (int64_t)bx * by * bz;
    fine_b = (size_t)12 * (size_t)nsp * (size_t)Tf * 64u;
    null_b = (size_t)E * (size_t)nsp * (size_t)Tf * 8u;
    cout_b = (size_t)E * (size_t)Tc * 64u;
    out_b = (size_t)nsp * (size_t)Tf * 64u;
    off_out = (null_b + 63u) & ~(size_t)63u;
    if (E * Tc > 16) return 0;
    if (fine_b + off_out + cout_b > (size_t)QSW_LDM_POOL_BYTES) return 0;
    if ((size_t)E * (size_t)Tc * 64u + off_out + out_b >
        (size_t)QSW_LDM_POOL_BYTES) return 0;
    return 1;
}

static int spawn_mg_transfer_v8(const QswBase *b, int mode, int E,
                                int Xc, int Yc, int Zc, int Tc,
                                const void *null_vecs, const void *fine,
                                const void *coarse_in, void *coarse_out,
                                void *fine_out)
{
    QswMgTransferV8Args args;
    if (b == 0 || mode < 0 || mode > 1 || null_vecs == 0)
        return QSW_STATUS_INVALID;
    if (mode == 0 && (fine == 0 || coarse_out == 0))
        return QSW_STATUS_INVALID;
    if (mode == 1 && (coarse_in == 0 || fine_out == 0))
        return QSW_STATUS_INVALID;
    if (!mg_transfer_v8_supported(b, E, Xc, Yc, Zc, Tc))
        return QSW_STATUS_UNSUPPORTED;
    memset(&args, 0, sizeof(args));
    args.mode = mode;
    args.E = E;
    args.Xf = b->dims[0]; args.Yf = b->dims[1];
    args.Zf = b->dims[2]; args.Tf = b->dims[3] / 2;
    args.Xc = Xc; args.Yc = Yc; args.Zc = Zc; args.Tc = Tc;
    args.null_vecs = null_vecs;
    args.fine = fine;
    args.coarse_in = coarse_in;
    args.coarse_out = coarse_out;
    args.fine_out = fine_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_transfer_v8_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_mg_transfer_generic(const QswBase *b, int mode, int E,
                                     int e,
                                     int Xf, int Yf, int Zf, int Tf,
                                     int Xc, int Yc, int Zc, int Tc,
                                     const void *null_vecs, const void *fine,
                                     const void *coarse_in, void *coarse_out,
                                     void *fine_out)
{
    QswMgTransferArgs args;
    if (E <= 0 || e <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
        return QSW_STATUS_INVALID;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.mode = mode;
    args.E = E;
    args.e = e;
    args.Xf = Xf; args.Yf = Yf; args.Zf = Zf; args.Tf = Tf;
    args.Xc = Xc; args.Yc = Yc; args.Zc = Zc; args.Tc = Tc;
    args.null_vecs = null_vecs;
    args.fine = fine;
    args.coarse_in = coarse_in;
    args.coarse_out = coarse_out;
    args.fine_out = fine_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_transfer_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_mg_transfer(const QswBase *b, int mode, int E,
                             int Xc, int Yc, int Zc, int Tc,
                             const void *null_vecs, const void *fine,
                             const void *coarse_in, void *coarse_out,
                             void *fine_out)
{
    if (b == 0) return QSW_STATUS_INVALID;
    return spawn_mg_transfer_generic(
        b, mode, E, 12, b->dims[0], b->dims[1], b->dims[2],
        b->dims[3] / 2, Xc, Yc, Zc, Tc, null_vecs, fine, coarse_in,
        coarse_out, fine_out);
}

QSW_API int applyMultigridRestrictQsw(long long coarse_out, long long fine_in,
                                      long long null_vecs, long long set_ptrs,
                                      long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    if (params == 0 || coarse_out == 0 || fine_in == 0 || null_vecs == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_mg_state(p, s, &b);
    if (status != QSW_STATUS_OK) return status;
    return spawn_mg_transfer(&b, 0, p[QSW_MG_LEVEL1_E],
                             p[QSW_MG_LEVEL1_X], p[QSW_MG_LEVEL1_Y],
                             p[QSW_MG_LEVEL1_Z], p[QSW_MG_LEVEL1_T],
                             (const void *)(intptr_t)null_vecs,
                             (const void *)(intptr_t)fine_in, 0,
                             (void *)(intptr_t)coarse_out, 0);
}

QSW_API int applyMultigridProLongQsw(long long fine_out, long long coarse_in,
                                     long long null_vecs, long long set_ptrs,
                                     long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status;
    if (params == 0 || fine_out == 0 || coarse_in == 0 || null_vecs == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_mg_state(p, s, &b);
    if (status != QSW_STATUS_OK) return status;
    return spawn_mg_transfer(&b, 1, p[QSW_MG_LEVEL1_E],
                             p[QSW_MG_LEVEL1_X], p[QSW_MG_LEVEL1_Y],
                             p[QSW_MG_LEVEL1_Z], p[QSW_MG_LEVEL1_T],
                             (const void *)(intptr_t)null_vecs,
                             0, (const void *)(intptr_t)coarse_in,
                             0, (void *)(intptr_t)fine_out);
}

QSW_API int applyMultigridCoarseDslashQsw(long long fermion_out,
                                          long long fermion_in,
                                          long long hopping, long long sitting,
                                          long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    QswMgCoarseDslashArgs args;
    int status;
    int E, X, Y, Z, Lt;
    if (params == 0 || fermion_out == 0 || fermion_in == 0 || hopping == 0 ||
        sitting == 0) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_mg_state(p, s, &b);
    if (status != QSW_STATUS_OK) return status;
    E = p[QSW_MG_LEVEL1_E];
    X = p[QSW_MG_LEVEL1_X];
    Y = p[QSW_MG_LEVEL1_Y];
    Z = p[QSW_MG_LEVEL1_Z];
    Lt = p[QSW_MG_LEVEL1_T];
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || Lt <= 0) {
        return QSW_STATUS_INVALID;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = b.dtype;
    args.E = E;
    args.X = X; args.Y = Y; args.Z = Z; args.T = Lt;
    args.fermion_in = (const void *)(intptr_t)fermion_in;
    args.hopping = (const void *)(intptr_t)hopping;
    args.sitting = (const void *)(intptr_t)sitting;
    args.fermion_out = (void *)(intptr_t)fermion_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_coarse_dslash_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    if (args.error != 0) return QSW_STATUS_INTERNAL;
    if (b.mpi_mode) {
        void *ext = 0;
        int64_t ext_vol = 0;
        status = build_mg_full_halo(&b, E, (const void *)(intptr_t)fermion_in,
                                    &ext, &ext_vol);
        if (status == QSW_STATUS_OK)
            status = mg_coarse_dslash_mpi_correct(
                &b, E, (const void *)(intptr_t)hopping,
                (const void *)(intptr_t)fermion_in,
                (void *)(intptr_t)fermion_out, ext, ext_vol);
        free(ext);
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}


QSW_API int getMpiLocalRankQsw(void)
{
#ifdef QSW_WITH_MPI
    if (ensure_mpi() != QSW_STATUS_OK) return -1;
    return g_mpi_local_rank;
#else
    return 0;
#endif
}

QSW_API int getMpiLocalSizeQsw(void)
{
#ifdef QSW_WITH_MPI
    if (ensure_mpi() != QSW_STATUS_OK) return -1;
    return g_mpi_local_size;
#else
    return 1;
#endif
}

QSW_API int getMpiGlobalRankQsw(void)
{
#ifdef QSW_WITH_MPI
    if (ensure_mpi() != QSW_STATUS_OK) return -1;
    return g_mpi_rank;
#else
    return 0;
#endif
}

QSW_API int getMpiGlobalSizeQsw(void)
{
#ifdef QSW_WITH_MPI
    if (ensure_mpi() != QSW_STATUS_OK) return -1;
    return g_mpi_size;
#else
    return 1;
#endif
}

QSW_API int getMpiRankQsw(void)
{
#ifdef QSW_WITH_MPI
    if (ensure_mpi() != QSW_STATUS_OK) return -1;
    return g_mpi_rank;
#else
    return 0;
#endif
}

QSW_API int getMpiSizeQsw(void)
{
#ifdef QSW_WITH_MPI
    if (ensure_mpi() != QSW_STATUS_OK) return -1;
    return g_mpi_size;
#else
    return 1;
#endif
}

QSW_API int barrierMpiQsw(void)
{
#ifdef QSW_WITH_MPI
    int status = ensure_mpi();
    if (status != QSW_STATUS_OK) return status;
    return q_mpi_barrier(MPI_COMM_WORLD) == MPI_SUCCESS ?
        QSW_STATUS_OK : QSW_STATUS_INTERNAL;
#else
    return QSW_STATUS_UNSUPPORTED;
#endif
}

QSW_API int finalizeMpiQsw(void)
{
#ifdef QSW_WITH_MPI
    int flag = 0, f2 = 0;
    if (g_mpi_handle == 0) return QSW_STATUS_OK;
    if (q_mpi_initialized(&flag) != MPI_SUCCESS) return QSW_STATUS_INTERNAL;
    if (q_mpi_finalized(&f2) != MPI_SUCCESS) return QSW_STATUS_INTERNAL;
    if (flag && !f2) {
        if (g_mpi_local_comm != MPI_COMM_NULL && q_mpi_comm_free != 0) {
            q_mpi_comm_free(&g_mpi_local_comm);
            g_mpi_local_comm = MPI_COMM_NULL;
        }
        if (q_mpi_finalize() != MPI_SUCCESS) return QSW_STATUS_INTERNAL;
    }
    if (g_rank_local_map != 0) {
        free(g_rank_local_map);
        g_rank_local_map = 0;
    }
    g_local_comm_ready = 0;
    g_mpi_ready = 0;
    return QSW_STATUS_OK;
#else
    return QSW_STATUS_UNSUPPORTED;
#endif
}


/* ------------------------ Strict-MG parity transfers ----------------------- */

static int strict_transfer_geometry_ok(int E, int e,
                                       int Xf, int Yf, int Zf, int Tf,
                                       int Xc, int Yc, int Zc, int Tc,
                                       int parity)
{
    if (E <= 0 || e <= 0 || parity < 0 || parity > 1) return 0;
    if (Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0) return 0;
    if ((Xf & 1) || (Yf & 1) || (Zf & 1) || (Tf & 1)) return 0;
    if (Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) return 0;
    return 1;
}

static int spawn_mg_strict_transfer(
    const int32_t *p, int mode, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity, const void *null_vecs, const void *fine_in,
    const void *coarse_in, void *coarse_out, void *fine_out)
{
    QswMgStrictTransferArgs args;
    int32_t dtype;
    if (p == 0) return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = dtype;
    args.mode = mode;
    args.E = E; args.e = e;
    args.Xf = Xf; args.Yf = Yf; args.Zf = Zf; args.Tf = Tf;
    args.Xc = Xc; args.Yc = Yc; args.Zc = Zc; args.Tc = Tc;
    args.parity = parity;
    args.null_vecs = null_vecs;
    args.fine_in = fine_in;
    args.coarse_in = coarse_in;
    args.coarse_out = coarse_out;
    args.fine_out = fine_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_strict_transfer_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

QSW_API int applyMultigridStrictRestrictQsw(
    long long coarse_out, long long fine_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    if (params == 0 || set_ptrs == 0 || coarse_out == 0 || fine_in == 0 ||
        null_vectors == 0) {
        return QSW_STATUS_INVALID;
    }
    if (!strict_transfer_geometry_ok(E, e, Xf, Yf, Zf, Tf,
                                     Xc, Yc, Zc, Tc, parity)) {
        return QSW_STATUS_INVALID;
    }
    return spawn_mg_strict_transfer(
        p, 0, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity,
        (const void *)(intptr_t)null_vectors,
        (const void *)(intptr_t)fine_in, 0,
        (void *)(intptr_t)coarse_out, 0);
}

QSW_API int applyMultigridStrictProLongQsw(
    long long fine_out, long long coarse_in, long long null_vectors,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    if (params == 0 || set_ptrs == 0 || fine_out == 0 || coarse_in == 0 ||
        null_vectors == 0) {
        return QSW_STATUS_INVALID;
    }
    if (!strict_transfer_geometry_ok(E, e, Xf, Yf, Zf, Tf,
                                     Xc, Yc, Zc, Tc, parity)) {
        return QSW_STATUS_INVALID;
    }
    return spawn_mg_strict_transfer(
        p, 1, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity,
        (const void *)(intptr_t)null_vectors,
        0, (const void *)(intptr_t)coarse_in,
        0, (void *)(intptr_t)fine_out);
}


static int strict_params_mpi_geometry(const int32_t *p)
{
    int64_t grid;
    if (p[QSW_NODE_SIZE] > 1) return 1;
    grid = (int64_t)p[QSW_GRID_X] * p[QSW_GRID_Y] *
           p[QSW_GRID_Z] * p[QSW_GRID_T];
    return grid > 1;
}

/* Multi-rank Strict-MG halo support.  The slave kernels keep the single-rank
 * periodic fast path; for distributed runs the host exchanges boundary faces
 * and replaces the periodic wrap terms at rank boundaries with neighbour
 * contributions.  Placement (x extents even) preserves the compact parity
 * fold, so local coordinates map directly to global parity. */
static int strict_mpi_prepare(const int32_t *p, QswBase *mb)
{
    memset(mb, 0, sizeof(*mb));
    if (!strict_params_mpi_geometry(p)) return QSW_STATUS_OK;
    return prepare_distribution(p, mb);
}

static void strict_face_coords(int idx, const int dims[4], int skip,
                               int coords[4])
{
    int e;
    for (e = 0; e < 4; ++e) coords[e] = 0;
    for (e = 3; e >= 0; --e) {
        if (e == skip) continue;
        coords[e] = idx % dims[e];
        idx /= dims[e];
    }
}

static int strict_face_index(const int coords[4], const int dims[4],
                             int skip)
{
    int e, idx = 0;
    for (e = 0; e < 4; ++e) {
        if (e == skip) continue;
        idx = idx * dims[e] + coords[e];
    }
    return idx;
}

static int64_t strict_site4(const int coords[4], const int dims[4])
{
    return (((int64_t)coords[0] * dims[1] + coords[1]) * dims[2] +
            coords[2]) * dims[3] + coords[3];
}

#ifdef QSW_WITH_MPI
static int strict_exchange_faces(
    const QswBase *mb, int d, int esize,
    void *send_low_in, size_t low_bytes,
    void *send_high_in, void *send_high_link, size_t high_link_bytes,
    void *recv_low_in, void *recv_low_link, void *recv_high_in)
{
    int rplus, rminus, rp_r, rm_r;
    int cplus[4], cminus[4];
    int tag_in_low, tag_in_high, tag_link_high;
    MPI_Comm rp_c, rm_c;
    MPI_Request reqs[6];
    int nreq = 0;
    if (d < 0 || d > 3 || mb->grid[d] <= 1) return QSW_STATUS_OK;
    if (low_bytes > (size_t)INT_MAX || high_link_bytes > (size_t)INT_MAX)
        return QSW_STATUS_MEMORY;
    memcpy(cplus, mb->coord, sizeof(cplus));
    memcpy(cminus, mb->coord, sizeof(cminus));
    cplus[d] = (mb->coord[d] + 1 == mb->grid[d]) ? 0 : mb->coord[d] + 1;
    cminus[d] = (mb->coord[d] == 0) ? mb->grid[d] - 1 : mb->coord[d] - 1;
    rplus = linear_rank(cplus, mb->grid);
    rminus = linear_rank(cminus, mb->grid);
    qsw_comm_for_rank(rplus, &rp_r, &rp_c);
    qsw_comm_for_rank(rminus, &rm_r, &rm_c);
    tag_in_low = 2500 + d * 8 + 0;
    tag_in_high = 2500 + d * 8 + 1;
    tag_link_high = 2500 + d * 8 + 2;
    if (q_mpi_irecv(recv_low_in, (int)low_bytes, MPI_BYTE, rm_r,
                    tag_in_high, rm_c, &reqs[nreq++]) != MPI_SUCCESS ||
        q_mpi_irecv(recv_low_link, (int)high_link_bytes, MPI_BYTE, rm_r,
                    tag_link_high, rm_c, &reqs[nreq++]) != MPI_SUCCESS ||
        q_mpi_irecv(recv_high_in, (int)low_bytes, MPI_BYTE, rp_r,
                    tag_in_low, rp_c, &reqs[nreq++]) != MPI_SUCCESS ||
        q_mpi_isend(send_high_in, (int)low_bytes, MPI_BYTE, rp_r,
                    tag_in_high, rp_c, &reqs[nreq++]) != MPI_SUCCESS ||
        q_mpi_isend(send_high_link, (int)high_link_bytes, MPI_BYTE, rp_r,
                    tag_link_high, rp_c, &reqs[nreq++]) != MPI_SUCCESS ||
        q_mpi_isend(send_low_in, (int)low_bytes, MPI_BYTE, rm_r,
                    tag_in_low, rm_c, &reqs[nreq++]) != MPI_SUCCESS)
        return QSW_STATUS_INTERNAL;
    if (q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS)
        return QSW_STATUS_INTERNAL;
    return QSW_STATUS_OK;
}
#endif

static int strict_coarse_halo_correct(
    const int32_t *p, int E, int X, int Y, int Z, int T,
    const void *links, const void *in, void *out)
{
    QswBase mb;
    int status, d, dtype, esize;
    if (!strict_params_mpi_geometry(p)) return QSW_STATUS_OK;
#ifdef QSW_WITH_MPI
    status = strict_mpi_prepare(p, &mb);
    if (status != QSW_STATUS_OK) return status;
    if (!mb.mpi_mode) return QSW_STATUS_OK;
    dtype = p[QSW_DATA_TYPE];
    esize = (dtype == QSW_LAT_C128) ? 16 : 8;
    {
        const int dims[4] = {X, Y, Z, T};
        int64_t vol = (int64_t)X * Y * Z * T;
        for (d = 0; d < 4; ++d) {
            int64_t fs, in_elems, link_elems, i, fidx;
            size_t low_bytes, link_bytes, total;
            char *mem;
            void *send_low_in, *send_high_in, *send_high_link;
            void *recv_low_in, *recv_low_link, *recv_high_in;
            if (mb.grid[d] <= 1) continue;
            if (dims[d] < 2) return QSW_STATUS_INVALID;
            fs = 1;
            for (i = 0; i < 4; ++i) if (i != d) fs *= dims[i];
            in_elems = (int64_t)E * fs;
            link_elems = (int64_t)E * E * fs;
            if (in_elems <= 0 || link_elems <= 0 ||
                (uint64_t)in_elems > SIZE_MAX / (uint64_t)esize ||
                (uint64_t)link_elems > SIZE_MAX / (uint64_t)esize)
                return QSW_STATUS_MEMORY;
            low_bytes = (size_t)in_elems * (size_t)esize;
            link_bytes = (size_t)link_elems * (size_t)esize;
            if (low_bytes > SIZE_MAX / 4 || link_bytes > SIZE_MAX / 2 ||
                low_bytes * 4 + link_bytes * 2 > SIZE_MAX)
                return QSW_STATUS_MEMORY;
            total = low_bytes * 4 + link_bytes * 2;
            mem = (char *)malloc(total);
            if (mem == 0) return QSW_STATUS_MEMORY;
            send_low_in = mem;
            send_high_in = mem + low_bytes;
            recv_low_in = mem + 2 * low_bytes;
            recv_high_in = mem + 3 * low_bytes;
            send_high_link = mem + 4 * low_bytes;
            recv_low_link = mem + 4 * low_bytes + link_bytes;
            /* Pack our low/high source faces and high-face backward links. */
            for (fidx = 0; fidx < fs; ++fidx) {
                int coords[4];
                int64_t site_low, site_high;
                int comp, row, col;
                strict_face_coords((int)fidx, dims, d, coords);
                coords[d] = 0;
                site_low = strict_site4(coords, dims);
                coords[d] = dims[d] - 1;
                site_high = strict_site4(coords, dims);
                for (comp = 0; comp < E; ++comp) {
                    qsw_acc v = wide_vecc_get(in, dtype,
                                              (int64_t)comp * vol + site_low);
                    wide_vecc_set(send_low_in, dtype,
                                  (int64_t)comp * fs + fidx, v);
                    v = wide_vecc_get(in, dtype,
                                      (int64_t)comp * vol + site_high);
                    wide_vecc_set(send_high_in, dtype,
                                  (int64_t)comp * fs + fidx, v);
                }
                for (col = 0; col < E; ++col) {
                    for (row = 0; row < E; ++row) {
                        int64_t li = (((int64_t)(4 + d) * E + col) * E +
                                      row) * vol + site_high;
                        qsw_acc v = wide_vecc_get(links, dtype, li);
                        wide_vecc_set(send_high_link, dtype,
                                      ((int64_t)col * E + row) * fs + fidx,
                                      v);
                    }
                }
            }
            status = strict_exchange_faces(
                &mb, d, esize, send_low_in, low_bytes, send_high_in,
                send_high_link, link_bytes, recv_low_in, recv_low_link,
                recv_high_in);
            if (status != QSW_STATUS_OK) {
                free(mem);
                return status;
            }
            /* Replace periodic wrap contributions on both faces. */
            for (fidx = 0; fidx < fs; ++fidx) {
                int coords[4];
                int64_t site_low, site_high;
                int row, col;
                strict_face_coords((int)fidx, dims, d, coords);
                coords[d] = 0;
                site_low = strict_site4(coords, dims);
                coords[d] = dims[d] - 1;
                site_high = strict_site4(coords, dims);
                for (row = 0; row < E; ++row) {
                    qsw_acc delta_low = qc_make(0.0, 0.0);
                    qsw_acc delta_high = qc_make(0.0, 0.0);
                    qsw_acc cur_low = wide_vecc_get(
                        out, dtype, (int64_t)row * vol + site_low);
                    qsw_acc cur_high = wide_vecc_get(
                        out, dtype, (int64_t)row * vol + site_high);
                    for (col = 0; col < E; ++col) {
                        int64_t bi = (((int64_t)(4 + d) * E + col) * E +
                                      row) * vol + site_high;
                        int64_t fi = (((int64_t)d * E + row) * E +
                                      col) * vol + site_high;
                        qsw_acc bw_link = wide_vecc_get(links, dtype, bi);
                        qsw_acc bw_in = wide_vecc_get(
                            in, dtype, (int64_t)col * vol + site_high);
                        qsw_acc tr_link = wide_vecc_get(
                            recv_low_link, dtype,
                            ((int64_t)col * E + row) * fs + fidx);
                        qsw_acc tr_in = wide_vecc_get(
                            recv_low_in, dtype,
                            (int64_t)col * fs + fidx);
                        delta_low = qc_add(
                            delta_low,
                            qc_sub(qc_mul(qc_conj(tr_link), tr_in),
                                   qc_mul(qc_conj(bw_link), bw_in)));
                        qsw_acc fw_link = wide_vecc_get(links, dtype, fi);
                        qsw_acc wr_in = wide_vecc_get(
                            in, dtype, (int64_t)col * vol + site_low);
                        qsw_acc tn_in = wide_vecc_get(
                            recv_high_in, dtype,
                            (int64_t)col * fs + fidx);
                        delta_high = qc_add(
                            delta_high,
                            qc_mul(fw_link, qc_sub(tn_in, wr_in)));
                    }
                    wide_vecc_set(out, dtype, (int64_t)row * vol + site_low,
                                  qc_add(cur_low, delta_low));
                    wide_vecc_set(out, dtype, (int64_t)row * vol + site_high,
                                  qc_add(cur_high, delta_high));
                }
            }
            free(mem);
        }
    }
    return QSW_STATUS_OK;
#else
    (void)d; (void)E; (void)X; (void)Y; (void)Z; (void)T;
    (void)links; (void)in; (void)out; (void)dtype; (void)esize;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

static int strict_hop_halo_correct(
    const int32_t *p, int E, int X, int Y, int Z, int T,
    int target_parity, const void *links, const void *in,
    int base_present, void *out)
{
    QswBase mb;
    int status, d, dtype, esize, sign;
    if (!strict_params_mpi_geometry(p)) return QSW_STATUS_OK;
#ifdef QSW_WITH_MPI
    status = strict_mpi_prepare(p, &mb);
    if (status != QSW_STATUS_OK) return status;
    if (!mb.mpi_mode) return QSW_STATUS_OK;
    dtype = p[QSW_DATA_TYPE];
    esize = (dtype == QSW_LAT_C128) ? 16 : 8;
    sign = base_present ? -1 : 1;
    {
        const int dims[4] = {X, Y, Z, T};
        const int Ht = T / 2;
        int dims_c[4];
        int64_t vol = (int64_t)X * Y * Z * T;
        int64_t half_vol = (int64_t)X * Y * Z * Ht;
        dims_c[0] = X; dims_c[1] = Y; dims_c[2] = Z; dims_c[3] = Ht;
        for (d = 0; d < 4; ++d) {
            int64_t fs_src, fs_link, in_elems, link_elems, fidx;
            size_t src_bytes, link_bytes, total;
            char *mem;
            void *send_low_in, *send_high_in, *send_high_link;
            void *recv_low_in, *recv_low_link, *recv_high_in;
            if (mb.grid[d] <= 1) continue;
            if (dims[d] < 2) return QSW_STATUS_INVALID;
            if (d < 3) {
                int64_t other_sp = 1;
                for (int e = 0; e < 3; ++e)
                    if (e != d) other_sp *= dims[e];
                fs_src = other_sp * Ht;
                fs_link = other_sp * T;
            } else {
                fs_src = (int64_t)X * Y * Z;
                fs_link = (int64_t)X * Y * Z;
            }
            in_elems = (int64_t)E * fs_src;
            link_elems = (int64_t)E * E * fs_link;
            if (in_elems <= 0 || link_elems <= 0 ||
                (uint64_t)in_elems > SIZE_MAX / (uint64_t)esize ||
                (uint64_t)link_elems > SIZE_MAX / (uint64_t)esize)
                return QSW_STATUS_MEMORY;
            src_bytes = (size_t)in_elems * (size_t)esize;
            link_bytes = (size_t)link_elems * (size_t)esize;
            if (src_bytes > SIZE_MAX / 4 || link_bytes > SIZE_MAX / 2 ||
                src_bytes * 4 + link_bytes * 2 > SIZE_MAX)
                return QSW_STATUS_MEMORY;
            total = src_bytes * 4 + link_bytes * 2;
            mem = (char *)malloc(total);
            if (mem == 0) return QSW_STATUS_MEMORY;
            send_low_in = mem;
            send_high_in = mem + src_bytes;
            recv_low_in = mem + 2 * src_bytes;
            recv_high_in = mem + 3 * src_bytes;
            send_high_link = mem + 4 * src_bytes;
            recv_low_link = mem + 4 * src_bytes + link_bytes;
            /* Source faces: compact showing the output lattice coordinates. */
            for (fidx = 0; fidx < fs_src; ++fidx) {
                int comp;
                int64_t low_cidx, high_cidx;
                if (d < 3) {
                    int coords[4];
                    int64_t spatial;
                    strict_face_coords((int)fidx, dims_c, d, coords);
                    coords[d] = 0;
                    spatial = ((int64_t)coords[0] * Y + coords[1]) * Z +
                              coords[2];
                    low_cidx = spatial * Ht + coords[3];
                    coords[d] = dims[d] - 1;
                    spatial = ((int64_t)coords[0] * Y + coords[1]) * Z +
                              coords[2];
                    high_cidx = spatial * Ht + coords[3];
                } else {
                    int x, y, z;
                    int64_t spatial;
                    int rem = (int)fidx;
                    z = rem % Z; rem /= Z;
                    y = rem % Y; rem /= Y;
                    x = rem;
                    spatial = ((int64_t)x * Y + y) * Z + z;
                    low_cidx = spatial * Ht + 0;
                    high_cidx = spatial * Ht + (Ht - 1);
                }
                for (comp = 0; comp < E; ++comp) {
                    qsw_acc v = wide_vecc_get(
                        in, dtype, (int64_t)comp * half_vol + low_cidx);
                    wide_vecc_set(send_low_in, dtype,
                                  (int64_t)comp * fs_src + fidx, v);
                    v = wide_vecc_get(
                        in, dtype, (int64_t)comp * half_vol + high_cidx);
                    wide_vecc_set(send_high_in, dtype,
                                  (int64_t)comp * fs_src + fidx, v);
                }
            }
            for (fidx = 0; fidx < fs_link; ++fidx) {
                int coords[4], col, row;
                int64_t site_high;
                strict_face_coords((int)fidx, dims, d, coords);
                coords[d] = dims[d] - 1;
                site_high = strict_site4(coords, dims);
                for (col = 0; col < E; ++col) {
                    for (row = 0; row < E; ++row) {
                        int64_t li = (((int64_t)(4 + d) * E + col) * E +
                                      row) * vol + site_high;
                        qsw_acc v = wide_vecc_get(links, dtype, li);
                        wide_vecc_set(send_high_link, dtype,
                                      ((int64_t)col * E + row) * fs_link +
                                      fidx, v);
                    }
                }
            }
            status = strict_exchange_faces(
                &mb, d, esize, send_low_in, src_bytes, send_high_in,
                send_high_link, link_bytes, recv_low_in, recv_low_link,
                recv_high_in);
            if (status != QSW_STATUS_OK) {
                free(mem);
                return status;
            }
            /* Correct boundary outputs.  For d<3 every face compact slot is a
             * valid target site; for d=3 only t=0 (or T-1) is a rank face. */
            for (fidx = 0; fidx < fs_src; ++fidx) {
                int side;
                for (side = 0; side < 2; ++side) {
                    int coords[4], t, row, col;
                    int x, y, z, th, spatial_parity;
                    int64_t spatial, cidx, site_out;
                    int64_t fidx_src = fidx;
                    int64_t fidx_link = 0;
                    int is_low = side == 0;
                    if (d < 3) {
                        strict_face_coords((int)fidx, dims_c, d, coords);
                        coords[d] = is_low ? 0 : dims[d] - 1;
                        x = coords[0]; y = coords[1]; z = coords[2];
                        th = coords[3];
                    } else {
                        int rem = (int)fidx;
                        z = rem % Z; rem /= Z;
                        y = rem % Y; rem /= Y;
                        x = rem;
                        coords[0] = x; coords[1] = y; coords[2] = z;
                        th = is_low ? 0 : (Ht - 1);
                    }
                    spatial_parity = (x + y + z) & 1;
                    if (d == 3) {
                        int want_low = 0, want_high = 0;
                        want_low = (spatial_parity == target_parity);
                        want_high = (spatial_parity != target_parity);
                        if ((is_low && !want_low) ||
                            (!is_low && !want_high)) continue;
                    }
                    t = 2 * th + (target_parity ^ spatial_parity);
                    coords[3] = t;
                    if (d != 3) coords[d] = is_low ? 0 : dims[d] - 1;
                    spatial = ((int64_t)x * Y + y) * Z + z;
                    cidx = spatial * Ht + th;
                    site_out = strict_site4(coords, dims);
                    if (d < 3)
                        fidx_link = strict_face_index(coords, dims, d);
                    for (row = 0; row < E; ++row) {
                        qsw_acc delta = qc_make(0.0, 0.0);
                        for (col = 0; col < E; ++col) {
                            if (is_low) {
                                int bcoords[4];
                                int64_t bsite, bspatial, bcidx;
                                qsw_acc bw_link, bw_in, tr_link, tr_in;
                                memcpy(bcoords, coords, sizeof(bcoords));
                                if (d < 3) {
                                    bcoords[d] = dims[d] - 1;
                                } else {
                                    bcoords[3] = T - 1;
                                }
                                bsite = strict_site4(bcoords, dims);
                                bspatial = ((int64_t)bcoords[0] * Y +
                                            bcoords[1]) * Z + bcoords[2];
                                bcidx = bspatial * Ht + bcoords[3] / 2;
                                bw_link = wide_vecc_get(
                                    links, dtype,
                                    (((int64_t)(4 + d) * E + col) * E +
                                     row) * vol + bsite);
                                bw_in = wide_vecc_get(
                                    in, dtype,
                                    (int64_t)col * half_vol + bcidx);
                                tr_link = wide_vecc_get(
                                    recv_low_link, dtype,
                                    ((int64_t)col * E + row) * fs_link +
                                    fidx_link);
                                tr_in = wide_vecc_get(
                                    recv_low_in, dtype,
                                    (int64_t)col * fs_src + fidx_src);
                                delta = qc_add(
                                    delta,
                                    qc_sub(qc_mul(qc_conj(tr_link), tr_in),
                                           qc_mul(qc_conj(bw_link), bw_in)));
                            } else {
                                int fcoords[4];
                                int64_t fsite, fspatial, fcidx;
                                qsw_acc fw_link, wr_in, tn_in;
                                memcpy(fcoords, coords, sizeof(fcoords));
                                if (d < 3) {
                                    fcoords[d] = 0;
                                } else {
                                    fcoords[3] = 0;
                                }
                                fsite = strict_site4(fcoords, dims);
                                fspatial = ((int64_t)fcoords[0] * Y +
                                            fcoords[1]) * Z + fcoords[2];
                                fcidx = fspatial * Ht + fcoords[3] / 2;
                                fw_link = wide_vecc_get(
                                    links, dtype,
                                    (((int64_t)d * E + row) * E + col) *
                                    vol + site_out);
                                wr_in = wide_vecc_get(
                                    in, dtype,
                                    (int64_t)col * half_vol + fcidx);
                                tn_in = wide_vecc_get(
                                    recv_high_in, dtype,
                                    (int64_t)col * fs_src + fidx_src);
                                delta = qc_add(
                                    delta,
                                    qc_mul(fw_link, qc_sub(tn_in, wr_in)));
                            }
                        }
                        {
                            qsw_acc cur = wide_vecc_get(
                                out, dtype, (int64_t)row * half_vol + cidx);
                            if (sign < 0)
                                cur = qc_sub(cur, delta);
                            else
                                cur = qc_add(cur, delta);
                            wide_vecc_set(
                                out, dtype,
                                (int64_t)row * half_vol + cidx, cur);
                        }
                    }
                }
            }
            free(mem);
        }
    }
    return QSW_STATUS_OK;
#else
    (void)d; (void)E; (void)X; (void)Y; (void)Z; (void)T;
    (void)target_parity; (void)links; (void)in; (void)base_present;
    (void)out; (void)dtype; (void)esize; (void)sign;
    return QSW_STATUS_UNSUPPORTED;
#endif
}

QSW_API int applyMultigridStrictCoarseQsw(
    long long fermion_out, long long fermion_in, long long links,
    long long onsite_pair, long long set_ptrs, long long params,
    int E, int X, int Y, int Z, int T, int onsite_index)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    QswMgStrictCoarseArgs args;
    int32_t dtype;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 ||
        fermion_in == 0 || links == 0 || E <= 0 || X <= 0 ||
        Y <= 0 || Z <= 0 || T <= 0 ||
        onsite_index < -1 || onsite_index > 1 ||
        (onsite_index >= 0 && onsite_pair == 0)) {
        return QSW_STATUS_INVALID;
    }
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = dtype;
    args.E = E;
    args.X = X; args.Y = Y; args.Z = Z; args.T = T;
    args.onsite_index = onsite_index;
    args.fermion_in = (const void *)(intptr_t)fermion_in;
    args.links = (const void *)(intptr_t)links;
    args.onsite = (const void *)(intptr_t)onsite_pair;
    args.fermion_out = (void *)(intptr_t)fermion_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_strict_coarse_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    if (args.error != 0) return QSW_STATUS_INTERNAL;
    return strict_coarse_halo_correct(
        p, E, X, Y, Z, T, (const void *)(intptr_t)links,
        (const void *)(intptr_t)fermion_in, (void *)(intptr_t)fermion_out);
}


/* Strict-MG prepare / reconstruct / matpc building blocks. */

static int strict_parity_geometry_ok(int E, int X, int Y, int Z, int T,
                                     int parity)
{
    if (E <= 0 || parity < 0 || parity > 1) return 0;
    if (X <= 0 || Y <= 0 || Z <= 0 || T <= 0) return 0;
    if ((X & 1) || (Y & 1) || (Z & 1) || (T & 1)) return 0;
    return 1;
}

static int spawn_mg_strict_onsite(
    const int32_t *p, int E, int X, int Y, int Z, int T,
    int onsite_index, int parity, const void *full_in,
    const void *onsite, void *compact_out)
{
    QswMgStrictOnsiteArgs args;
    int32_t dtype;
    if (p == 0) return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = dtype;
    args.E = E;
    args.X = X; args.Y = Y; args.Z = Z; args.T = T;
    args.onsite_index = onsite_index;
    args.parity = parity;
    args.full_in = full_in;
    args.onsite = onsite;
    args.compact_out = compact_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_strict_onsite_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_mg_strict_hop(
    const int32_t *p, int E, int X, int Y, int Z, int T,
    int target_parity, const void *links, const void *in,
    const void *base, int base_present, void *out)
{
    QswMgStrictHopArgs args;
    int32_t dtype;
    if (p == 0) return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = dtype;
    args.E = E;
    args.X = X; args.Y = Y; args.Z = Z; args.T = T;
    args.target_parity = target_parity;
    args.base_present = base_present;
    args.links = links;
    args.in = in;
    args.base = base;
    args.out = out;
    args.error = 0;
    if (athread_spawn(qsw_mg_strict_hop_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    if (args.error != 0) return QSW_STATUS_INTERNAL;
    return strict_hop_halo_correct(
        p, E, X, Y, Z, T, target_parity, links, in, base_present, out);
}

static int spawn_mg_strict_join(
    const int32_t *p, int E, int X, int Y, int Z, int T,
    int target_parity, const void *target, const void *other,
    void *full_out)
{
    QswMgStrictJoinArgs args;
    int32_t dtype;
    if (p == 0) return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) {
        return QSW_STATUS_INVALID;
    }
    memset(&args, 0, sizeof(args));
    args.dtype = dtype;
    args.E = E;
    args.X = X; args.Y = Y; args.Z = Z; args.T = T;
    args.target_parity = target_parity;
    args.target = target;
    args.other = other;
    args.full_out = full_out;
    args.error = 0;
    if (athread_spawn(qsw_mg_strict_join_slave, &args) != 0) {
        return QSW_STATUS_INTERNAL;
    }
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

QSW_API int applyMultigridStrictMatPCQsw(
    long long fermion_out, long long fermion_in, long long links,
    long long scratch, long long set_ptrs, long long params,
    int E, int X, int Y, int Z, int T, int parity)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int st;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 ||
        fermion_in == 0 || links == 0 || scratch == 0) {
        return QSW_STATUS_INVALID;
    }
    if (!strict_parity_geometry_ok(E, X, Y, Z, T, parity)) {
        return QSW_STATUS_INVALID;
    }
    st = spawn_mg_strict_hop(
        p, E, X, Y, Z, T, 1 - parity,
        (const void *)(intptr_t)links,
        (const void *)(intptr_t)fermion_in, 0, 0,
        (void *)(intptr_t)scratch);
    if (st != QSW_STATUS_OK) return st;
    return spawn_mg_strict_hop(
        p, E, X, Y, Z, T, parity,
        (const void *)(intptr_t)links,
        (const void *)(intptr_t)scratch,
        (const void *)(intptr_t)fermion_in, 1,
        (void *)(intptr_t)fermion_out);
}

QSW_API int applyMultigridStrictPrepareQsw(
    long long fermion_out, long long full_rhs, long long links,
    long long onsite_pair, long long scratch, long long set_ptrs,
    long long params, int E, int X, int Y, int Z, int T, int parity)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int st;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 ||
        full_rhs == 0 || links == 0 || onsite_pair == 0 || scratch == 0) {
        return QSW_STATUS_INVALID;
    }
    if (!strict_parity_geometry_ok(E, X, Y, Z, T, parity)) {
        return QSW_STATUS_INVALID;
    }
    st = spawn_mg_strict_onsite(
        p, E, X, Y, Z, T, 1, parity,
        (const void *)(intptr_t)full_rhs,
        (const void *)(intptr_t)onsite_pair,
        (void *)(intptr_t)fermion_out);
    if (st != QSW_STATUS_OK) return st;
    st = spawn_mg_strict_onsite(
        p, E, X, Y, Z, T, 1, 1 - parity,
        (const void *)(intptr_t)full_rhs,
        (const void *)(intptr_t)onsite_pair,
        (void *)(intptr_t)scratch);
    if (st != QSW_STATUS_OK) return st;
    return spawn_mg_strict_hop(
        p, E, X, Y, Z, T, parity,
        (const void *)(intptr_t)links,
        (const void *)(intptr_t)scratch,
        (const void *)(intptr_t)fermion_out, 1,
        (void *)(intptr_t)fermion_out);
}

QSW_API int applyMultigridStrictReconstructQsw(
    long long full_out, long long full_rhs, long long target_solution,
    long long links, long long onsite_pair, long long scratch,
    long long set_ptrs, long long params,
    int E, int X, int Y, int Z, int T, int parity)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int st;
    if (params == 0 || set_ptrs == 0 || full_out == 0 ||
        full_rhs == 0 || target_solution == 0 || links == 0 ||
        onsite_pair == 0 || scratch == 0) {
        return QSW_STATUS_INVALID;
    }
    if (!strict_parity_geometry_ok(E, X, Y, Z, T, parity)) {
        return QSW_STATUS_INVALID;
    }
    st = spawn_mg_strict_onsite(
        p, E, X, Y, Z, T, 1, 1 - parity,
        (const void *)(intptr_t)full_rhs,
        (const void *)(intptr_t)onsite_pair,
        (void *)(intptr_t)scratch);
    if (st != QSW_STATUS_OK) return st;
    st = spawn_mg_strict_hop(
        p, E, X, Y, Z, T, 1 - parity,
        (const void *)(intptr_t)links,
        (const void *)(intptr_t)target_solution,
        (const void *)(intptr_t)scratch, 1,
        (void *)(intptr_t)scratch);
    if (st != QSW_STATUS_OK) return st;
    return spawn_mg_strict_join(
        p, E, X, Y, Z, T, parity,
        (const void *)(intptr_t)target_solution,
        (const void *)(intptr_t)scratch,
        (void *)(intptr_t)full_out);
}

QSW_API int applyMultigridStrictFineMatPCQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params, int parity)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status, d;
    size_t csize, bytes;
    int64_t n;
    void *tmp0, *tmp1;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 ||
        fermion_in == 0 || gauge == 0 || clover_ee == 0 ||
        clover_oo == 0 || clover_ee_inv == 0 || clover_oo_inv == 0 ||
        parity < 0 || parity > 1) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    for (d = 0; d < 4; ++d) {
        if (b.phase[d] != 1) return QSW_STATUS_INVALID;
    }
    b.gauge = (const void *)(intptr_t)gauge;
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    if ((uint64_t)b.half_sites > (uint64_t)SIZE_MAX / (12u * csize)) {
        return QSW_STATUS_MEMORY;
    }
    bytes = (size_t)(b.half_sites * 12) * csize;
    n = (int64_t)b.half_sites * 12;
    tmp0 = malloc(bytes);
    tmp1 = malloc(bytes);
    if (tmp0 == 0 || tmp1 == 0) {
        free(tmp0);
        free(tmp1);
        return QSW_STATUS_MEMORY;
    }
    if (parity == 0) {
        /* H_{1,0}, A_odd^{-1}, H_{0,1}, A_even^{-1}. */
        status = spawn_dslash(&b, 1, 0, tmp0,
                              (const void *)(intptr_t)fermion_in);
        if (status == QSW_STATUS_OK) {
            status = spawn_clover_apply(
                &b, 0, (const void *)(intptr_t)clover_oo_inv,
                tmp0, 0, tmp0, 0.0);
        }
        if (status == QSW_STATUS_OK) {
            status = spawn_dslash(&b, 0, 0, tmp1, tmp0);
        }
        if (status == QSW_STATUS_OK) {
            status = spawn_clover_apply(
                &b, 0, (const void *)(intptr_t)clover_ee_inv,
                tmp1, 0, tmp1, 0.0);
        }
    } else {
        /* H_{0,1}, A_even^{-1}, H_{1,0}, A_odd^{-1}. */
        status = spawn_dslash(&b, 0, 0, tmp0,
                              (const void *)(intptr_t)fermion_in);
        if (status == QSW_STATUS_OK) {
            status = spawn_clover_apply(
                &b, 0, (const void *)(intptr_t)clover_ee_inv,
                tmp0, 0, tmp0, 0.0);
        }
        if (status == QSW_STATUS_OK) {
            status = spawn_dslash(&b, 1, 0, tmp1, tmp0);
        }
        if (status == QSW_STATUS_OK) {
            status = spawn_clover_apply(
                &b, 0, (const void *)(intptr_t)clover_oo_inv,
                tmp1, 0, tmp1, 0.0);
        }
    }
    if (status == QSW_STATUS_OK) {
        memcpy((void *)(intptr_t)fermion_out,
               (const void *)(intptr_t)fermion_in, bytes);
        status = vec_add_scaled(b.dtype, n,
                                (void *)(intptr_t)fermion_out,
                                (const void *)(intptr_t)fermion_out,
                                tmp1, qc_make(-b.kappa * b.kappa, 0.0));
    }
    free(tmp0);
    free(tmp1);
    return status;
}

static qsw_acc strict_vdot(const void *a, const void *b, int dtype,
                           int64_t n);
static void strict_vdot2(const void *a, const void *b, int dtype, int64_t n,
                         qsw_acc *ab, qsw_acc *aa);
static void strict_vaxpy(void *y, const void *x, qsw_acc alpha, int dtype,
                         int64_t n);
static void strict_vsubmul(void *y, const void *x, qsw_acc scale, int dtype,
                           int64_t n);
static void strict_mr_update(void *x, void *r, const void *v, qsw_acc alpha,
                             int dtype, int64_t n);

static int strict_fine_matpc_raw(const QswBase *b, void *out, const void *in,
                                 const void *inv_ee, const void *inv_oo,
                                 int parity, void *tmp0, void *tmp1,
                                 size_t bytes)
{
    int64_t n = (int64_t)b->half_sites * 12;
    int status;
    if (parity == 0) {
        status = spawn_dslash(b, 1, 0, tmp0, in);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply(b, 0, inv_oo, tmp0, 0, tmp0, 0.0);
        if (status == QSW_STATUS_OK)
            status = spawn_dslash(b, 0, 0, tmp1, tmp0);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply(b, 0, inv_ee, tmp1, 0, tmp1, 0.0);
    } else {
        status = spawn_dslash(b, 0, 0, tmp0, in);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply(b, 0, inv_ee, tmp0, 0, tmp0, 0.0);
        if (status == QSW_STATUS_OK)
            status = spawn_dslash(b, 1, 0, tmp1, tmp0);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply(b, 0, inv_oo, tmp1, 0, tmp1, 0.0);
    }
    if (status != QSW_STATUS_OK) return status;
    memcpy(out, in, bytes);
    return vec_add_scaled(b->dtype, n, out, out, tmp1,
                          qc_make(-b->kappa * b->kappa, 0.0));
}

static int strict_fine_prepare_raw(const QswBase *b, void *compact_rhs,
                                   const void *full_rhs, const void *inv_ee,
                                   const void *inv_oo, int parity,
                                   void *tmp0, void *tmp1, size_t bytes)
{
    int64_t n = (int64_t)b->half_sites * 12;
    const char *rhs = (const char *)full_rhs;
    const void *rhs_target = rhs + (size_t)parity * bytes;
    const void *rhs_other = rhs + (size_t)(1 - parity) * bytes;
    const void *inv_target = parity == 0 ? inv_ee : inv_oo;
    const void *inv_other = parity == 0 ? inv_oo : inv_ee;
    int status;
    status = spawn_clover_apply(b, 0, inv_other, rhs_other, 0, tmp0, 0.0);
    if (status != QSW_STATUS_OK) return status;
    status = spawn_dslash(b, parity, 0, tmp1, tmp0);
    if (status != QSW_STATUS_OK) return status;
    status = vec_copy(b->dtype, n, compact_rhs, rhs_target);
    if (status != QSW_STATUS_OK) return status;
    status = vec_add_scaled(b->dtype, n, compact_rhs, compact_rhs, tmp1,
                            qc_make(b->kappa, 0.0));
    if (status != QSW_STATUS_OK) return status;
    return spawn_clover_apply(b, 0, inv_target, compact_rhs, 0,
                              compact_rhs, 0.0);
}

static int strict_fine_reconstruct_raw(const QswBase *b, void *full_out,
                                       const void *full_rhs, const void *target,
                                       const void *inv_ee, const void *inv_oo,
                                       int parity, void *tmp0, void *tmp1,
                                       size_t bytes)
{
    int64_t n = (int64_t)b->half_sites * 12;
    char *out = (char *)full_out;
    const char *rhs = (const char *)full_rhs;
    char *out_target = out + (size_t)parity * bytes;
    char *out_other = out + (size_t)(1 - parity) * bytes;
    const void *rhs_other = rhs + (size_t)(1 - parity) * bytes;
    const void *inv_other = parity == 0 ? inv_oo : inv_ee;
    int status;
    memcpy(out_target, target, bytes);
    status = spawn_dslash(b, 1 - parity, 0, tmp0, target);
    if (status != QSW_STATUS_OK) return status;
    status = vec_copy(b->dtype, n, tmp1, rhs_other);
    if (status != QSW_STATUS_OK) return status;
    status = vec_add_scaled(b->dtype, n, tmp1, tmp1, tmp0,
                            qc_make(b->kappa, 0.0));
    if (status != QSW_STATUS_OK) return status;
    return spawn_clover_apply(b, 0, inv_other, tmp1, 0, out_other, 0.0);
}

static int strict_fine_smooth_raw(const QswBase *b, void *x, void *r,
                                  const void *inv_ee, const void *inv_oo,
                                  int parity, int steps, void *tmp0,
                                  void *tmp1, void *v, int64_t n,
                                  size_t bytes)
{
    int step, status;
    double floor = (b->dtype == QSW_LAT_C128) ? 1e-40 : 1e-20;
    for (step = 0; step < steps; ++step) {
        qsw_acc num, vv, alpha;
        status = strict_fine_matpc_raw(b, v, r, inv_ee, inv_oo, parity,
                                       tmp0, tmp1, bytes);
        if (status != QSW_STATUS_OK) return status;
        strict_vdot2(v, r, b->dtype, n, &num, &vv);
        if (!(vv.re > floor) || !isfinite((double)num.re) ||
            !isfinite((double)num.im) || !isfinite((double)vv.re))
            return QSW_STATUS_OK;
        alpha = qc_div(num, qc_make(vv.re, 0.0));
        strict_mr_update(x, r, v, alpha, b->dtype, n);
    }
    return QSW_STATUS_OK;
}

/* Away from Strict-MG MATPC: CUDA Legacy-MG fine operator is the odd-even
 * Schur complement S_p = A_p - kappa^2 H_{p,1-p} A_{1-p}^{-1} H_{1-p,p}
 * and its RHS is b_p + kappa H_{p,1-p} A_{1-p}^{-1} b_{1-p} WITHOUT a final
 * A_p^{-1} (see lattice_clover_multigrid.h fine_dslash_op/setup_b__o).  The
 * wide 33-point Galerkin stencil is built from this S, so FGMRES and MR
 * smoothing must apply the same S. */
static int wide_mg_schur_raw(const QswBase *b, void *out, const void *in,
                             const void *clover_target,
                             const void *inv_other,
                             const void *sm_clover_target,
                             const void *sm_inv_other,
                             const void *sm_inv_target,
                             int parity, void *tmp0, void *tmp1,
                             size_t bytes)
{
    int other = 1 - parity;
    int status;
    (void)bytes;
    if (sm_clover_target != 0 && sm_inv_other != 0 && sm_inv_target != 0) {
        if (dslash_fuse_ok(b, 1) && dslash_fuse_ok(b, 3)) {
            /* Fused mode3 computes C_target*in - kappa^2*H(tmp0) in the
             * second dslash pass, eliminating the previous mode2
             * C_inv_target multiply and the separate C_target spawn
             * (C_target*C_inv_target=I mathematically). */
            status = spawn_dslash_clover(b, other, 0, tmp0, in, 1,
                                         sm_inv_other, 0, 0.0);
            if (status == QSW_STATUS_OK)
                status = spawn_dslash_clover(b, parity, 0, out, tmp0, 3,
                                             sm_clover_target, in,
                                             b->kappa * b->kappa);
            return status;
        }
        if (dslash_fuse_ok(b, 1) && dslash_fuse_ok(b, 2)) {
            status = spawn_dslash_clover(b, other, 0, tmp0, in, 1,
                                         sm_inv_other, 0, 0.0);
            if (status == QSW_STATUS_OK)
                status = spawn_dslash_clover(b, parity, 0, tmp1, tmp0, 2,
                                             sm_inv_target, in,
                                             b->kappa * b->kappa);
            if (status == QSW_STATUS_OK)
                status = spawn_clover_apply_ex(b, 0, sm_clover_target, tmp1,
                                               0, out, 0.0, 2);
            return status;
        }
        status = spawn_dslash(b, other, 0, tmp0, in);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_ex(b, 0, sm_inv_other, tmp0, 0, tmp0,
                                           0.0, 2);
        if (status == QSW_STATUS_OK)
            status = spawn_dslash(b, parity, 0, tmp1, tmp0);
        if (status == QSW_STATUS_OK)
            status = spawn_clover_apply_ex(b, 1, sm_clover_target, in, tmp1,
                                           out, b->kappa * b->kappa, 2);
        return status;
    }
    status = spawn_dslash(b, other, 0, tmp0, in);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(b, 0, inv_other, tmp0, 0, tmp0, 0.0);
    if (status == QSW_STATUS_OK)
        status = spawn_dslash(b, parity, 0, tmp1, tmp0);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(b, 1, clover_target, in, tmp1, out,
                                    b->kappa * b->kappa);
    return status;
}

/* Multi-RHS counterpart of wide_mg_schur_raw: applies the odd-Schur S to B
 * compact c64 vectors using the shared-gauge/fused-Clover batch dslash. */
static int wide_mg_schur_batch_raw(const QswBase *b, void *out,
                                   const void *in,
                                   const void *sm_clover_target,
                                   const void *sm_inv_other,
                                   const void *sm_inv_target,
                                   int parity, int n_rhs, int64_t stride,
                                   void *tmp0, void *tmp1, size_t bytes)
{
    int other = 1 - parity, r, status;
    int64_t len = stride;
    if (n_rhs <= 0 || n_rhs > 16) return QSW_STATUS_INVALID;
    if (n_rhs == 1)
        return wide_mg_schur_raw(b, out, in, 0, 0, sm_clover_target,
                                 sm_inv_other, sm_inv_target, parity,
                                 tmp0, tmp1, bytes);
    if (sm_clover_target != 0 && sm_inv_other != 0 && sm_inv_target != 0 &&
        ((dslash_fuse_ok(b, 1) && dslash_fuse_ok(b, 3)) ||
         (n_rhs > 1 && dslash_batch_fuse_ok(b, n_rhs, 1) &&
          dslash_batch_fuse_ok(b, n_rhs, 3)))) {
        status = spawn_dslash_clover_batch_c64(
            b, other, 0, tmp0, in, n_rhs, len, 1, sm_inv_other, 0, 0.0);
        if (status == QSW_STATUS_OK)
            status = spawn_dslash_clover_batch_c64(
                b, parity, 0, out, tmp0, n_rhs, len, 3, sm_clover_target,
                in, b->kappa * b->kappa);
        return status;
    }
    for (r = 0; r < n_rhs; ++r) {
        status = wide_mg_schur_raw(
            b, (char *)out + (size_t)r * bytes,
            (const char *)in + (size_t)r * bytes, 0, 0,
            sm_clover_target, sm_inv_other, sm_inv_target, parity,
            (char *)tmp0 + (size_t)r * bytes,
            (char *)tmp1 + (size_t)r * bytes, bytes);
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}

static int wide_mg_smooth_batch_raw(const QswBase *b, void *x, void *r,
                                    const void *sm_clover_target,
                                    const void *sm_inv_other,
                                    const void *sm_inv_target,
                                    int parity, int n_rhs, int64_t stride,
                                    int steps, void *tmp0, void *tmp1,
                                    void *v, int64_t len, size_t bytes)
{
    int step, rr;
    double floor = 1e-20;
    qsw_acc nums[16], vvs[16], alphas[16], negs[16];
    for (step = 0; step < steps; ++step) {
        int status = wide_mg_schur_batch_raw(
            b, v, r, sm_clover_target, sm_inv_other, sm_inv_target,
            parity, n_rhs, stride, tmp0, tmp1, bytes);
        if (status != QSW_STATUS_OK) return status;
        status = dot2_batch_op(QSW_LAT_C64, n_rhs, len, stride, stride,
                               v, r, nums, vvs);
        if (status != QSW_STATUS_OK) return status;
        for (rr = 0; rr < n_rhs; ++rr) {
            if (!(vvs[rr].re > floor) || !isfinite((double)nums[rr].re) ||
                !isfinite((double)nums[rr].im) ||
                !isfinite((double)vvs[rr].re)) {
                alphas[rr] = qc_make(0.0, 0.0);
            } else {
                alphas[rr] = qc_div(nums[rr], qc_make(vvs[rr].re, 0.0));
            }
            negs[rr] = qc_neg(alphas[rr]);
        }
        /* x += alpha*r */
        status = vec_batch_op(QSW_LAT_C64, n_rhs, len, stride, 2,
                              x, r, 0, x, alphas, 0, 0);
        if (status != QSW_STATUS_OK) return status;
        /* r -= alpha*v  (out = r + (-alpha)*v) */
        status = vec_batch_op(QSW_LAT_C64, n_rhs, len, stride, 2,
                              r, v, 0, r, negs, 0, 0);
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}

/* 8-RHS floatv8 (qsw_v8 lanes) unfused odd-Schur S and MR smoother.
 * Uses the existing SW SIMD phase1/phase2 dslash and site-major Clover
 * kernels (mode0 out=C*src, mode1 out=C*src - scale*subtract). */
static int wide_mg_schur_v8_raw(const QswBase *b, void *out, const void *in,
                                const void *sm_clover_target,
                                const void *sm_inv_other, int parity,
                                void *tmp0, void *tmp1)
{
    int other = 1 - parity, status;
    const char *fuse_env = getenv("PYQSW_V8_FUSE");
    if (fuse_env != 0 && fuse_env[0] != '\0' && fuse_env[0] != '0') {
        status = spawn_dslash_clover_v8_c64(
            b, other, 0, tmp0, in, 1, sm_inv_other, 0, 0.0);
        if (status == QSW_STATUS_OK)
            status = spawn_dslash_clover_v8_c64(
                b, parity, 0, out, tmp0, 3, sm_clover_target, in,
                b->kappa * b->kappa);
        return status;
    }
    status = spawn_dslash_v8_c64(b, other, 0, tmp0, in);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply_v8_c64(b, 0, sm_inv_other, tmp0, 0,
                                           tmp0, 0.0);
    if (status == QSW_STATUS_OK)
        status = spawn_dslash_v8_c64(b, parity, 0, tmp1, tmp0);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply_v8_c64(b, 1, sm_clover_target, in,
                                           tmp1, out,
                                           b->kappa * b->kappa);
    return status;
}

static int wide_mg_schur_v8_dot_raw(const QswBase *b, void *out,
                                    const void *in,
                                    const void *sm_clover_target,
                                    const void *sm_inv_other, int parity,
                                    void *tmp0, void *tmp1,
                                    int64_t len, qsw_acc *nums,
                                    qsw_acc *vvs)
{
    int other = 1 - parity, status;
    (void)len;
    status = spawn_dslash_v8_c64(b, other, 0, tmp0, in);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply_v8_c64(b, 0, sm_inv_other, tmp0, 0,
                                           tmp0, 0.0);
    if (status == QSW_STATUS_OK)
        status = spawn_dslash_v8_c64(b, parity, 0, tmp1, tmp0);
    if (status == QSW_STATUS_OK)
        status = clover_v8_apply_dot_c64(b, sm_clover_target, in, tmp1, out,
                                         b->kappa * b->kappa, nums, vvs);
    return status;
}

static int wide_mg_smooth_v8_raw(const QswBase *b, void *x, void *r,
                                 const void *sm_clover_target,
                                 const void *sm_inv_other, int parity,
                                 int steps, void *tmp0, void *tmp1, void *v,
                                 int64_t len)
{
    int step;
    double floor = 1e-20;
    qsw_acc nums[8], vvs[8], alphas[8];
    const char *fuse_env = getenv("PYQSW_V8_FUSE");
    int use_fuse = (fuse_env != 0 && fuse_env[0] != '\0' &&
                    fuse_env[0] != '0');
    const char *dot_env = getenv("PYQSW_V8_DOT");
    int use_dot_fuse = !(dot_env != 0 && dot_env[0] == '0');
    for (step = 0; step < steps; ++step) {
        int rr, status;
        if (use_fuse || !use_dot_fuse) {
            status = wide_mg_schur_v8_raw(
                b, v, r, sm_clover_target, sm_inv_other, parity, tmp0, tmp1);
            if (status != QSW_STATUS_OK) return status;
            status = v8_dot2_op(len, v, r, nums, vvs);
        } else {
            status = wide_mg_schur_v8_dot_raw(
                b, v, r, sm_clover_target, sm_inv_other, parity, tmp0, tmp1,
                len, nums, vvs);
        }
        if (status != QSW_STATUS_OK) return status;
        for (rr = 0; rr < 8; ++rr) {
            if (!(vvs[rr].re > floor) || !isfinite((double)nums[rr].re) ||
                !isfinite((double)nums[rr].im) ||
                !isfinite((double)vvs[rr].re)) {
                alphas[rr] = qc_make(0.0, 0.0);
            } else {
                alphas[rr] = qc_div(nums[rr], qc_make(vvs[rr].re, 0.0));
            }
        }
        status = v8_mr_update_op(len, x, r, v, alphas);
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}

static int wide_mg_prepare_raw(const QswBase *b, void *compact_rhs,
                               const void *full_rhs, const void *inv_other,
                               int parity, void *tmp0, void *tmp1,
                               size_t bytes)
{
    int64_t n = (int64_t)b->half_sites * 12;
    const char *rhs = (const char *)full_rhs;
    const void *rhs_target = rhs + (size_t)parity * bytes;
    const void *rhs_other = rhs + (size_t)(1 - parity) * bytes;
    int status;
    status = spawn_clover_apply(b, 0, inv_other, rhs_other, 0, tmp0, 0.0);
    if (status == QSW_STATUS_OK)
        status = spawn_dslash(b, parity, 0, tmp1, tmp0);
    if (status == QSW_STATUS_OK)
        status = vec_copy(b->dtype, n, compact_rhs, rhs_target);
    if (status == QSW_STATUS_OK)
        status = vec_add_scaled(b->dtype, n, compact_rhs, compact_rhs, tmp1,
                                qc_make(b->kappa, 0.0));
    return status;
}

static int wide_mg_smooth_raw(const QswBase *b, void *x, void *r,
                              const void *clover_target,
                              const void *inv_other,
                              const void *sm_clover_target,
                              const void *sm_inv_other,
                              const void *sm_inv_target,
                              int parity, int steps,
                              void *tmp0, void *tmp1, void *v, int64_t n,
                              size_t bytes)
{
    int step;
    double floor = (b->dtype == QSW_LAT_C128) ? 1e-40 : 1e-20;
    for (step = 0; step < steps; ++step) {
        qsw_acc num, vv, alpha;
        int status = wide_mg_schur_raw(b, v, r, clover_target, inv_other,
                                       sm_clover_target, sm_inv_other,
                                       sm_inv_target, parity, tmp0, tmp1,
                                       bytes);
        if (status != QSW_STATUS_OK) return status;
        num = strict_vdot(v, r, b->dtype, n);
        vv = strict_vdot(v, v, b->dtype, n);
        if (!(vv.re > floor) || !isfinite((double)num.re) ||
            !isfinite((double)num.im) || !isfinite((double)vv.re))
            return QSW_STATUS_OK;
        alpha = qc_div(num, qc_make(vv.re, 0.0));
        strict_vaxpy(x, r, alpha, b->dtype, n);
        strict_vsubmul(r, v, alpha, b->dtype, n);
    }
    return QSW_STATUS_OK;
}

/* ---- Distributed tagged 33-run Galerkin stencil builder (SW MG) ----------
 * Port of cuda-qcu's legacy tagged setup: for each probe, 33 random complex
 * tag runs fill the local parity field from blocked null vectors, apply the
 * local fine Schur operator S, and contract over local centre blocks into Q.
 * A host demultiplex (normal equations + Cholesky) recovers the exact 33-shift
 * Galerkin blocks for the local coarse sites.  Neighbour source blocks across
 * rank boundaries are handled by the existing MPI fine-operator halos; tags
 * are a deterministic function of the global coarse site so every rank agrees
 * on its neighbour columns without extra communication. */
typedef struct { double re, im; } MgtCplx;

static double mgt_now(void)
{
    struct timeval tv;
    gettimeofday(&tv, 0);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static uint64_t mgt_mix64(uint64_t v)
{
    v += UINT64_C(0x9e3779b97f4a7c15);
    v = (v ^ (v >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    v = (v ^ (v >> 27)) * UINT64_C(0x94d049bb133111eb);
    return v ^ (v >> 31);
}

static double mgt_uniform(uint64_t seed, int run, int64_t gsite, int ch)
{
    uint64_t k = mgt_mix64(seed ^ (UINT64_C(0x9e3779b97f4a7c15) *
                                   (uint64_t)(run + 1)));
    k ^= mgt_mix64((uint64_t)gsite + UINT64_C(0x243f6a8885a308d3));
    k = mgt_mix64(k ^ (uint64_t)(0x13198a2e03707344ULL * (uint64_t)(ch + 1)));
    return ((double)(k >> 11) + 0.5) / 9007199254740992.0;
}

static double mgt_normal(uint64_t seed, int run, int64_t gsite, int ch)
{
    double u1 = mgt_uniform(seed, run, gsite, 2 * ch);
    double u2 = mgt_uniform(seed, run, gsite, 2 * ch + 1);
    const double two_pi = 6.2831853071795864769;
    if (u1 < DBL_MIN) u1 = DBL_MIN;
    return sqrt(-2.0 * log(u1)) * cos(two_pi * u2);
}

static void mgt_tag_value(uint64_t seed, int run, int64_t gsite, int dtype,
                          double *re, double *im)
{
    double r = mgt_normal(seed, run, gsite, 0);
    double i = mgt_normal(seed, run, gsite, 1);
    if (dtype == QSW_LAT_C64) {
        r = (double)(float)r;
        i = (double)(float)i;
    }
    *re = r;
    *im = i;
}

static void mgt_cput(void *base, int dtype, int64_t idx, double re, double im)
{
    if (dtype == QSW_LAT_C128) {
        qsw_c128 *p = (qsw_c128 *)base;
        p[idx].re = re; p[idx].im = im;
    } else {
        qsw_c64 *p = (qsw_c64 *)base;
        p[idx].re = (float)re; p[idx].im = (float)im;
    }
}

static void mgt_cget(const void *base, int dtype, int64_t idx,
                     double *re, double *im)
{
    if (dtype == QSW_LAT_C128) {
        const qsw_c128 *p = (const qsw_c128 *)base;
        *re = p[idx].re; *im = p[idx].im;
    } else {
        const qsw_c64 *p = (const qsw_c64 *)base;
        *re = p[idx].re; *im = p[idx].im;
    }
}

static int mgt_cholesky(double *a, int n)
{
    int i, j, k;
    for (i = 0; i < n; ++i) {
        for (j = 0; j <= i; ++j) {
            double sr = a[2 * (i * n + j)];
            double si = a[2 * (i * n + j) + 1];
            for (k = 0; k < j; ++k) {
                double ar = a[2 * (i * n + k)], ai = a[2 * (i * n + k) + 1];
                double br = a[2 * (j * n + k)], bi = a[2 * (j * n + k) + 1];
                /* sum -= a[i,k] * conj(a[j,k]) */
                sr -= ar * br + ai * bi;
                si -= ai * br - ar * bi;
            }
            if (i == j) {
                if (!(sr > 0.0) || !isfinite(sr)) return 0;
                a[2 * (i * n + i)] = sqrt(sr);
                a[2 * (i * n + i) + 1] = 0.0;
            } else {
                double lr = a[2 * (j * n + j)], li = a[2 * (j * n + j) + 1];
                double den = lr * lr + li * li;
                if (!(den > 0.0) || !isfinite(den)) return 0;
                a[2 * (i * n + j)] = (sr * lr + si * li) / den;
                a[2 * (i * n + j) + 1] = (si * lr - sr * li) / den;
            }
        }
    }
    return 1;
}

static void mgt_cholesky_solve(const double *l, int n, double *x)
{
    int i, k;
    for (i = 0; i < n; ++i) {
        double sr = x[2 * i], si = x[2 * i + 1];
        for (k = 0; k < i; ++k) {
            double lr = l[2 * (i * n + k)], li = l[2 * (i * n + k) + 1];
            double xr = x[2 * k], xi = x[2 * k + 1];
            sr -= lr * xr - li * xi;
            si -= lr * xi + li * xr;
        }
        {
            double lr = l[2 * (i * n + i)], li = l[2 * (i * n + i) + 1];
            double den = lr * lr + li * li;
            x[2 * i] = (sr * lr + si * li) / den;
            x[2 * i + 1] = (si * lr - sr * li) / den;
        }
    }
    for (i = n - 1; i >= 0; --i) {
        double sr = x[2 * i], si = x[2 * i + 1];
        for (k = i + 1; k < n; ++k) {
            double lr = l[2 * (k * n + i)], li = l[2 * (k * n + i) + 1];
            double xr = x[2 * k], xi = x[2 * k + 1];
            /* conj(l[k,i]) * x[k] */
            sr -= lr * xr + li * xi;
            si -= lr * xi - li * xr;
        }
        {
            double lr = l[2 * (i * n + i)], li = l[2 * (i * n + i) + 1];
            double den = lr * lr + li * li;
            x[2 * i] = (sr * lr + si * li) / den;
            x[2 * i + 1] = (si * lr - sr * li) / den;
        }
    }
}

static void mgt_cholesky_solve_multi(const double *l, int n, double *rhs,
                                    int nrhs)
{
    int i, k, c;
    for (i = 0; i < n; ++i) {
        double dr = l[2 * (i * n + i)], di = l[2 * (i * n + i) + 1];
        double den = dr * dr + di * di;
        for (k = 0; k < i; ++k) {
            double lr = l[2 * (i * n + k)], li = l[2 * (i * n + k) + 1];
            double *ri = rhs + 2 * (int64_t)i * nrhs;
            const double *rk = rhs + 2 * (int64_t)k * nrhs;
            for (c = 0; c < nrhs; ++c) {
                double xr = rk[2 * c], xi = rk[2 * c + 1];
                ri[2 * c] -= lr * xr - li * xi;
                ri[2 * c + 1] -= lr * xi + li * xr;
            }
        }
        if (den > 0.0) {
            double *ri = rhs + 2 * (int64_t)i * nrhs;
            for (c = 0; c < nrhs; ++c) {
                double sr = ri[2 * c], si = ri[2 * c + 1];
                ri[2 * c] = (sr * dr + si * di) / den;
                ri[2 * c + 1] = (si * dr - sr * di) / den;
            }
        }
    }
    for (i = n - 1; i >= 0; --i) {
        double dr = l[2 * (i * n + i)], di = l[2 * (i * n + i) + 1];
        double den = dr * dr + di * di;
        for (k = i + 1; k < n; ++k) {
            double lr = l[2 * (k * n + i)], li = l[2 * (k * n + i) + 1];
            double *ri = rhs + 2 * (int64_t)i * nrhs;
            const double *rk = rhs + 2 * (int64_t)k * nrhs;
            for (c = 0; c < nrhs; ++c) {
                double xr = rk[2 * c], xi = rk[2 * c + 1];
                ri[2 * c] -= lr * xr + li * xi;
                ri[2 * c + 1] -= lr * xi - li * xr;
            }
        }
        if (den > 0.0) {
            double *ri = rhs + 2 * (int64_t)i * nrhs;
            for (c = 0; c < nrhs; ++c) {
                double sr = ri[2 * c], si = ri[2 * c + 1];
                ri[2 * c] = (sr * dr + si * di) / den;
                ri[2 * c + 1] = (si * dr - sr * di) / den;
            }
        }
    }
}

static int spawn_mg_tagged_demux(QswBase *b, const void *q,
                                 const void *gtags, void *sitting,
                                 void *hop_nn, void *hop_diag, int E,
                                 int Xc, int Yc, int Zc, int Tc,
                                 int64_t GXc, int64_t GYc, int64_t GZc,
                                 int64_t GTc, int64_t Gvol, int64_t cvol,
                                 const int64_t O[4])
{
    QswMgTaggedDemuxArgs args;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.E = E;
    args.Xc = Xc; args.Yc = Yc; args.Zc = Zc; args.Tc = Tc;
    args.grid[0] = b->grid[0]; args.grid[1] = b->grid[1];
    args.grid[2] = b->grid[2]; args.grid[3] = b->grid[3];
    args.coord[0] = b->coord[0]; args.coord[1] = b->coord[1];
    args.coord[2] = b->coord[2]; args.coord[3] = b->coord[3];
    args.GXc = GXc; args.GYc = GYc; args.GZc = GZc; args.GTc = GTc;
    args.Gvol = Gvol; args.cvol = cvol;
    args.OXc = O[0]; args.OYc = O[1]; args.OZc = O[2]; args.OTc = O[3];
    args.tags = gtags; args.q = q;
    args.sitting = sitting; args.hop_nn = hop_nn; args.hop_diag = hop_diag;
    args.error = 0;
    if (athread_spawn(qsw_mg_tagged_demux_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_mg_tagged_fill(QswBase *b, const void *null_vecs,
                                const void *tags, int run, int probe,
                                int E, int e, int Xf, int Yf, int Zf, int Tf,
                                int Xc, int Yc, int Zc, int Tc, void *source)
{
    QswMgTaggedFillArgs args;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.E = E; args.e = e;
    args.Xf = Xf; args.Yf = Yf; args.Zf = Zf; args.Tf = Tf;
    args.Xc = Xc; args.Yc = Yc; args.Zc = Zc; args.Tc = Tc;
    args.run = run; args.probe = probe;
    args.null_vecs = null_vecs; args.tags = tags; args.source = source;
    args.error = 0;
    if (athread_spawn(qsw_mg_tagged_fill_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

static int spawn_mg_tagged_contract(QswBase *b, const void *null_vecs,
                                    const void *schur, void *q,
                                    int run0, int runs, int probe,
                                    int E, int e,
                                    int Xf, int Yf, int Zf, int Tf,
                                    int Xc, int Yc, int Zc, int Tc)
{
    QswMgTaggedContractArgs args;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.E = E; args.e = e;
    args.Xf = Xf; args.Yf = Yf; args.Zf = Zf; args.Tf = Tf;
    args.Xc = Xc; args.Yc = Yc; args.Zc = Zc; args.Tc = Tc;
    args.run0 = run0; args.runs = runs; args.probe = probe;
    args.null_vecs = null_vecs; args.schur = schur; args.q = q;
    args.error = 0;
    if (athread_spawn(qsw_mg_tagged_contract_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return args.error != 0 ? QSW_STATUS_INTERNAL : QSW_STATUS_OK;
}

QSW_API int applyMultigridBuildStencilTaggedQsw(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv,
    long long clover_odd_inv, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc)
{
    static const int shifts[33][4] = {
        {0, 0, 0, 0},
        {1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0},
        {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}, {0, 0, 0, -1},
        {1, 1, 0, 0}, {-1, -1, 0, 0}, {1, -1, 0, 0}, {-1, 1, 0, 0},
        {1, 0, 1, 0}, {-1, 0, -1, 0}, {1, 0, -1, 0}, {-1, 0, 1, 0},
        {1, 0, 0, 1}, {-1, 0, 0, -1}, {1, 0, 0, -1}, {-1, 0, 0, 1},
        {0, 1, 1, 0}, {0, -1, -1, 0}, {0, 1, -1, 0}, {0, -1, 1, 0},
        {0, 1, 0, 1}, {0, -1, 0, -1}, {0, 1, 0, -1}, {0, -1, 0, 1},
        {0, 0, 1, 1}, {0, 0, -1, -1}, {0, 0, 1, -1}, {0, 0, -1, 1}
    };
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status, probe, run, dtype;
    int bx, by, bz, bt;
    int64_t sites, lvol, cvol, gvol, nsites, vbytes, qelems;
    int64_t GXc, GYc, GZc, GTc;
    int64_t Gc[4], Oc[4];
    int axis_c[4][QSW_MG_AXIS_MAX];
    int local_c[4];
    size_t csize;
    void *src = 0, *tmp_a = 0, *tmp_b = 0, *schur = 0;
    void *tags_local = 0, *q = 0, *schur_batch = 0, *gtags = 0;
    int batch = 33;
    void *packed_ee = 0, *packed_odd = 0;
    void *src_w = 0, *tmp_a_w = 0, *tmp_b_w = 0;
    int use_compact_ee = 0, use_compact_odd = 0;
    int use_apply_batch = 0, apply_chunk = 4;
    int prof = 0;
    double t_prof0 = 0.0, t_fill = 0.0, t_apply = 0.0, t_contract = 0.0;
    double t_tag = 0.0, t_demux = 0.0, t_smooth = 0.0;
    int smooth_steps = 0;
    void *null_work = 0, *null_norm = 0, *smooth_x = 0, *smooth_r = 0;
    const void *null_ptr = (const void *)(intptr_t)null_vectors;
    const void *ee_ptr, *odd_ptr;
    static const uint64_t seed = UINT64_C(0x51a7e5eed1234567);
    if (sitting == 0 || hop_nn == 0 || hop_diag == 0 ||
        null_vectors == 0 || gauge == 0 || clover_even == 0 ||
        clover_odd == 0 || clover_even_inv == 0 || clover_odd_inv == 0 ||
        set_ptrs == 0 || params == 0) {
        return QSW_STATUS_INVALID;
    }
    if (E <= 0 || e != 12 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
        return QSW_STATUS_INVALID;
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    if (b.dims[0] != Xf || b.dims[1] != Yf ||
        b.dims[2] != Zf || b.dims[3] != 2 * Tf) {
        return QSW_STATUS_INVALID;
    }
    bx = Xf / Xc; by = Yf / Yc; bz = Zf / Zc; bt = Tf / Tc;
    if (bx < 1 || by < 1 || bz < 1 || bt < 1) return QSW_STATUS_INVALID;
    b.gauge = (const void *)(intptr_t)gauge;
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    sites = (int64_t)Xf * Yf * Zf * Tf;
    lvol = (int64_t)Xc * Yc * Zc * Tc;
    cvol = lvol;
    local_c[0] = Xc; local_c[1] = Yc; local_c[2] = Zc; local_c[3] = Tc;
    if (!mg_axis_tables(&b, local_c, Gc, Oc, axis_c)) {
        return QSW_STATUS_INVALID;
    }
    GXc = Gc[0]; GYc = Gc[1]; GZc = Gc[2]; GTc = Gc[3];
    gvol = GXc * GYc * GZc * GTc;
    nsites = (int64_t)e * sites;
    if (sites <= 0 || (uint64_t)nsites > (uint64_t)SIZE_MAX / csize)
        return QSW_STATUS_MEMORY;
    vbytes = nsites * (int64_t)csize;
    if ((uint64_t)lvol > (uint64_t)SIZE_MAX / (33u * csize) ||
        (uint64_t)E * E * 33u * (uint64_t)lvol >
            (uint64_t)SIZE_MAX / csize) {
        return QSW_STATUS_MEMORY;
    }
    src = malloc((size_t)vbytes);
    tmp_a = malloc((size_t)vbytes);
    tmp_b = malloc((size_t)vbytes);
    tags_local = malloc((size_t)(33 * lvol) * csize);
    if ((uint64_t)gvol > (uint64_t)SIZE_MAX / (33u * csize))
        return QSW_STATUS_MEMORY;
    gtags = malloc((size_t)(33 * gvol) * csize);
    qelems = (int64_t)33 * E * E * lvol;
    q = calloc(1, (size_t)qelems * csize);
    {
        const char *envb = getenv("PYQSW_MG_CONTRACT_BATCH");
        if (envb != 0 && envb[0] != '\0') batch = atoi(envb);
        if (batch < 1) batch = 1;
        if (batch > 33) batch = 33;
        schur_batch = malloc((size_t)batch * (size_t)vbytes);
    }
    if (src == 0 || tmp_a == 0 || tmp_b == 0 ||
        tags_local == 0 || q == 0 || schur_batch == 0 || gtags == 0) {
        status = QSW_STATUS_MEMORY;
        goto done;
    }
    schur = tmp_b;
    prof = getenv("PYQSW_MG_TAGGED_PROF") != 0;
    schur = schur_batch;
    if (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) {
        int pr = pack_clover_blockdiag((const void *)(intptr_t)clover_even_inv,
                                       dtype, b.half_sites, &packed_ee);
        if (pr == 1) use_compact_ee = 1;
        pr = pack_clover_blockdiag((const void *)(intptr_t)clover_odd,
                                   dtype, b.half_sites, &packed_odd);
        if (pr == 1) use_compact_odd = 1;
    }
    ee_ptr = use_compact_ee ? packed_ee : (const void *)(intptr_t)clover_even_inv;
    odd_ptr = use_compact_odd ? packed_odd : (const void *)(intptr_t)clover_odd;
    {
        const char *envs = getenv("PYQSW_MG_NULL_SMOOTH");
        if (envs != 0 && envs[0] != '\0') smooth_steps = atoi(envs);
        if (smooth_steps < 0) smooth_steps = 0;
        if (smooth_steps > 50) smooth_steps = 50;
    }
    /* Batched S application (c64/c128): when both compact block-diagonal
     * Clover operators are packed row-major [72][half_sites], process
     * apply_chunk run vectors together through the batch dslash + compact3
     * Clover kernels, sharing gauge/Clover DMA across the chunk.  Default
     * chunk 4 caps the extra work buffers at 3*4*vbytes; env
     * PYQSW_MG_TAGGED_APPLY_BATCH overrides (1 disables; chunk 8 measured
     * neutral on L16 6-rank while doubling memory).  Dense Clover or null
     * smoothing falls back to the per-run four-kernel path. */
    {
        const char *eb = getenv("PYQSW_MG_TAGGED_APPLY_BATCH");
        if (eb != 0 && eb[0] != '\0') apply_chunk = atoi(eb);
        if (apply_chunk < 1) apply_chunk = 1;
        if (apply_chunk > 16) apply_chunk = 16;
        if (apply_chunk > batch) apply_chunk = batch;
        if (use_compact_ee && use_compact_odd && smooth_steps == 0 &&
            batch > 1 && apply_chunk > 1 &&
            (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128)) {
            size_t wbytes = (size_t)apply_chunk * (size_t)vbytes;
            src_w = malloc(wbytes);
            tmp_a_w = malloc(wbytes);
            tmp_b_w = malloc(wbytes);
            if (src_w == 0 || tmp_a_w == 0 || tmp_b_w == 0) {
                free(src_w); free(tmp_a_w); free(tmp_b_w);
                src_w = tmp_a_w = tmp_b_w = 0;
                status = QSW_STATUS_MEMORY;
                goto done;
            }
            use_apply_batch = 1;
        }
    }
    /* Opt-in MR smoothing of block null vectors (x ~= S^{-1} b) for tests;
     * L24 E=8 10-step run took 1.86s but did not improve 20-iteration MG
     * residual (S is close to identity), so default stays disabled. */
    if (smooth_steps > 0) {
        double ts = mgt_now();
        int col, st;
        null_work = malloc((size_t)E * (size_t)vbytes);
        null_norm = malloc((size_t)E * (size_t)vbytes);
        smooth_x = malloc((size_t)vbytes);
        smooth_r = malloc((size_t)vbytes);
        if (null_work == 0 || null_norm == 0 || smooth_x == 0 ||
            smooth_r == 0) {
            status = QSW_STATUS_MEMORY;
            goto done;
        }
        memcpy(null_work, (const void *)(intptr_t)null_vectors,
               (size_t)E * (size_t)vbytes);
        for (col = 0; col < E; ++col) {
            void *bcol = (char *)null_work + (size_t)col * (size_t)vbytes;
            void *xv = smooth_x, *rv = smooth_r, *vv = schur_batch;
            memcpy(xv, 0, 0);
            memset(xv, 0, (size_t)vbytes);
            memcpy(rv, bcol, (size_t)vbytes);
            for (st = 0; st < smooth_steps; ++st) {
                qsw_acc num, den, alpha;
                status = spawn_dslash(&b, 0, 0, tmp_a, rv);
                if (status != QSW_STATUS_OK) goto done;
                status = spawn_clover_apply_ex(
                    &b, 0, ee_ptr, tmp_a, 0, tmp_b, 0.0,
                    use_compact_ee ? 1 : 0);
                if (status != QSW_STATUS_OK) goto done;
                status = spawn_dslash(&b, 1, 0, tmp_a, tmp_b);
                if (status != QSW_STATUS_OK) goto done;
                status = spawn_clover_apply_ex(
                    &b, 1, odd_ptr, rv, tmp_a, vv,
                    b.kappa * b.kappa, use_compact_odd ? 1 : 0);
                if (status != QSW_STATUS_OK) goto done;
                status = dot_op(dtype, nsites, vv, rv, &num);
                if (status != QSW_STATUS_OK) goto done;
                status = dot_op(dtype, nsites, vv, vv, &den);
                if (status != QSW_STATUS_OK) goto done;
                if (qc_abs2(den) < 1.0e-300) break;
                alpha = qc_div(num, den);
                if (!qc_finite(alpha)) break;
                status = vec_add_scaled(dtype, nsites, xv, xv, rv, alpha);
                if (status != QSW_STATUS_OK) goto done;
                status = vec_add_scaled(dtype, nsites, rv, rv, vv,
                                        qc_neg(alpha));
                if (status != QSW_STATUS_OK) goto done;
            }
            memcpy(bcol, xv, (size_t)vbytes);
        }
        status = applyMultigridLocalOrthogonalizeQsw(
            (long long)(intptr_t)null_work, (long long)(intptr_t)null_norm,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, dtype);
        if (status != QSW_STATUS_OK) goto done;
        null_ptr = null_norm;
        t_smooth = mgt_now() - ts;
        if (prof)
            fprintf(stderr, "PYQSW::MG_NULL_SMOOTH rank=%d steps=%d s=%.3f\n",
                    b.coord[0] + b.grid[0] * (b.coord[1] + b.grid[1] *
                    (b.coord[2] + b.grid[2] * b.coord[3])),
                    smooth_steps, t_smooth);
    }
    t_prof0 = mgt_now();
    /* Deterministic global tag table sliced to local coarse blocks. */
    for (run = 0; run < 33; ++run) {
        int64_t cx, cy, cz, ct;
        for (ct = 0; ct < Tc; ++ct)
        for (cz = 0; cz < Zc; ++cz)
        for (cy = 0; cy < Yc; ++cy)
        for (cx = 0; cx < Xc; ++cx) {
            int64_t gx = Oc[0] + cx;
            int64_t gy = Oc[1] + cy;
            int64_t gz = Oc[2] + cz;
            int64_t gt = Oc[3] + ct;
            int64_t gi = (((gx * GYc + gy) * GZc + gz) * GTc + gt);
            int64_t lc = (((cx * Yc + cy) * Zc + cz) * Tc + ct);
            double tr, ti;
            mgt_tag_value(seed, run, gi, dtype, &tr, &ti);
            mgt_cput(tags_local, dtype, (int64_t)run * lvol + lc, tr, ti);
        }
    }
    {
        int64_t gi;
        for (run = 0; run < 33; ++run) {
            for (gi = 0; gi < gvol; ++gi) {
                double tr, ti;
                mgt_tag_value(seed, run, gi, dtype, &tr, &ti);
                mgt_cput(gtags, dtype, (int64_t)run * gvol + gi, tr, ti);
            }
        }
    }
    t_tag = mgt_now() - t_prof0;
    for (probe = 0; probe < E; ++probe) {
        for (run = 0; run < 33; run += batch) {
            int ng = 33 - run;
            int gr;
            double ta;
            if (ng > batch) ng = batch;
            if (use_apply_batch) {
                int cs;
                int64_t len = (int64_t)e * sites;
                for (cs = 0; cs < ng; cs += apply_chunk) {
                    int cng = ng - cs;
                    int g2;
                    if (cng > apply_chunk) cng = apply_chunk;
                    for (g2 = 0; g2 < cng; ++g2) {
                        void *src_slot = (char *)src_w + (size_t)g2 * vbytes;
                        ta = mgt_now();
                        status = spawn_mg_tagged_fill(
                            &b, (const void *)(intptr_t)null_ptr, tags_local,
                            run + cs + g2, probe, E, e, Xf, Yf, Zf, Tf,
                            Xc, Yc, Zc, Tc, src_slot);
                        if (status != QSW_STATUS_OK) {
                            fprintf(stderr, "MGT_ERR stage=fill probe=%d run=%d st=%d\n", probe, run + cs + g2, status);
                            goto done;
                        }
                        t_fill += mgt_now() - ta;
                    }
                    ta = mgt_now();
                    status = (dtype == QSW_LAT_C64)
                        ? spawn_dslash_batch_c64(&b, 0, 0, tmp_a_w, src_w,
                                                  cng, len)
                        : spawn_dslash_batch_c128(&b, 0, 0, tmp_a_w, src_w,
                                                  cng, len);
                    if (status == QSW_STATUS_OK)
                        status = spawn_clover_apply_batch(
                            &b, 0, ee_ptr, tmp_a_w, 0, tmp_b_w, 0.0,
                            cng, len, 3);
                    if (status == QSW_STATUS_OK)
                        status = (dtype == QSW_LAT_C64)
                            ? spawn_dslash_batch_c64(&b, 1, 0, tmp_a_w,
                                                      tmp_b_w, cng, len)
                            : spawn_dslash_batch_c128(&b, 1, 0, tmp_a_w,
                                                      tmp_b_w, cng, len);
                    if (status == QSW_STATUS_OK)
                        status = spawn_clover_apply_batch(
                            &b, 1, odd_ptr, src_w, tmp_a_w,
                            (char *)schur_batch + (size_t)cs * vbytes,
                            b.kappa * b.kappa, cng, len, 3);
                    if (status != QSW_STATUS_OK) {
                        fprintf(stderr, "MGT_ERR stage=batch_apply probe=%d run=%d cng=%d st=%d\n", probe, run + cs, cng, status);
                        goto done;
                    }
                    t_apply += mgt_now() - ta;
                }
            } else {
                for (gr = 0; gr < ng; ++gr) {
                    void *schur_gr = (char *)schur_batch + (size_t)gr * vbytes;
                    ta = mgt_now();
                    status = spawn_mg_tagged_fill(
                        &b, (const void *)(intptr_t)null_ptr, tags_local,
                        run + gr, probe, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                        src);
                    if (status != QSW_STATUS_OK) {
                        fprintf(stderr, "MGT_ERR stage=fill probe=%d run=%d st=%d\n", probe, run + gr, status);
                        goto done;
                    }
                    t_fill += mgt_now() - ta;
                    ta = mgt_now();
                    status = spawn_dslash(&b, 0, 0, tmp_a, src);
                    if (status != QSW_STATUS_OK) {
                        fprintf(stderr, "MGT_ERR stage=dslash0 probe=%d run=%d st=%d\n", probe, run + gr, status);
                        goto done;
                    }
                    status = spawn_clover_apply_ex(
                        &b, 0, ee_ptr, tmp_a, 0, tmp_b, 0.0,
                        use_compact_ee ? 1 : 0);
                    if (status != QSW_STATUS_OK) {
                        fprintf(stderr, "MGT_ERR stage=capply0 probe=%d run=%d st=%d\n", probe, run + gr, status);
                        goto done;
                    }
                    status = spawn_dslash(&b, 1, 0, tmp_a, tmp_b);
                    if (status != QSW_STATUS_OK) {
                        fprintf(stderr, "MGT_ERR stage=dslash1 probe=%d run=%d st=%d\n", probe, run + gr, status);
                        goto done;
                    }
                    status = spawn_clover_apply_ex(
                        &b, 1, odd_ptr, src, tmp_a, schur_gr,
                        b.kappa * b.kappa, use_compact_odd ? 1 : 0);
                    if (status != QSW_STATUS_OK) {
                        fprintf(stderr, "MGT_ERR stage=capply1 probe=%d run=%d st=%d\n", probe, run + gr, status);
                        goto done;
                    }
                    t_apply += mgt_now() - ta;
                }
            }
            ta = mgt_now();
            status = spawn_mg_tagged_contract(
                &b, null_ptr, schur_batch, q,
                run, ng, probe, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
            if (status != QSW_STATUS_OK) {
                fprintf(stderr, "MGT_ERR stage=contract probe=%d run=%d ng=%d st=%d\n", probe, run, ng, status);
                goto done;
            }
            t_contract += mgt_now() - ta;
        }
    }
    t_demux = mgt_now();
    /* Slave-side demultiplex: 33-shift fit per local coarse centre. */
    status = spawn_mg_tagged_demux(
        &b, q, gtags, (void *)(intptr_t)sitting,
        (void *)(intptr_t)hop_nn, (void *)(intptr_t)hop_diag,
        E, Xc, Yc, Zc, Tc, GXc, GYc, GZc, GTc, gvol, lvol, Oc);
    if (status != QSW_STATUS_OK) goto done;
    t_demux = mgt_now() - t_demux;
    status = QSW_STATUS_OK;
    if (prof) {
        fprintf(stderr,
                "PYQSW::MG_TAGGED_PROF rank=%d E=%d e=%d fgrid=%dx%dx%dx%d "
                "cgrid=%dx%dx%dx%d tag=%.3f fill=%.3f apply=%.3f "
                "contract=%.3f demux=%.3f smooth=%.3f compact=%d/%d "
                "abatch=%d\n",
                b.coord[0] + b.grid[0] * (b.coord[1] + b.grid[1] *
                (b.coord[2] + b.grid[2] * b.coord[3])),
                E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                t_tag, t_fill, t_apply, t_contract, t_demux, t_smooth,
                use_compact_ee, use_compact_odd,
                use_apply_batch ? apply_chunk : 0);
    }
done:
    free(src); free(tmp_a); free(tmp_b);
    free(tags_local); free(q); free(schur_batch); free(gtags);
    free(packed_ee); free(packed_odd);
    free(src_w); free(tmp_a_w); free(tmp_b_w);
    free(null_work); free(null_norm);
    free(smooth_x); free(smooth_r);
    return status;
}

/* --------------------- Clover multigrid entry points ----------------------- */
static int clover_mg_mode_valid(const int32_t *p)
{
    unsigned int mode, cycle_bits;
    if (p == 0) return 0;
    if (p[QSW_MG_USE_OUTER_MODE] < 0) return 0;
    mode = (unsigned int)p[QSW_MG_USE_OUTER_MODE];
    /* Allowed: low mode bits 0..7, mu_post bits 16..23, and the SW
     * CA-GCR block_dim extension bits 24..31 (0 => CUDA default 4). */
    if ((mode & ~0xFFFF00FFu) != 0) return 0;
    if ((mode & 1u) && (mode & 8u)) return 0;
    if ((mode & 2u) && (mode & 4u)) return 0;
    cycle_bits = mode & (16u | 32u | 64u);
    if (cycle_bits != 0 && (cycle_bits & (cycle_bits - 1u)) != 0) return 0;
    if ((mode & 128u) && ((mode & 1u) || (mode & 8u))) return 0;
    return 1;
}

static int clover_mg_require_correction_fail(const int32_t *p)
{
    const char *env = getenv("KUPL_REQUIRE_MG_CORRECTION");
    int enabled = env != 0 && env[0] != '\0' && env[0] != '0';
    if (!enabled) return 0;
    /* A true two-level Legacy-MG solve always enters the coarse stencil and
     * coarse BiCGStab in applyCloverWideMgFgmresQsw; the diagnostic gate now
     * only rejects the levels<=1 fine-only path, which has no coarse
     * correction to accept. */
    if (p != 0 && p[QSW_MG_NUM_LEVEL] > 1) return 0;
    if (p != 0 && p[QSW_MG_NUM_LEVEL] <= 1) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "KUPL_REQUIRE_MG_CORRECTION=1 requires levels>1, but levels=%d\n",
                p[QSW_MG_NUM_LEVEL]);
    } else {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "KUPL_REQUIRE_MG_CORRECTION=1 completed without an accepted "
                "coarse correction\n");
    }
    return 1;
}

/*
 * The SW backend currently solves the fine-grid Clover system through the
 * existing 64-slave Clover BiCGStab path.  These entries implement the
 * persistent lifecycle and grouped/preconditioned ABI contracts around that
 * solver; coarse-grid acceleration is not yet applied to the solve itself.
 */

typedef struct {
    int used;
    const int64_t *set_ptrs;
    int set_index;
    int dtype;
    int num_levels;
    const void *gauge;
    const void *clover_ee;
    const void *clover_oo;
    const void *clover_ee_inv;
    const void *clover_oo_inv;
    void *full_rhs;
    void *full_sol;
    size_t half_bytes;
    size_t full_bytes;
} QswCloverMgEntry;

#define QSW_CLOVER_MG_SLOTS 32
static QswCloverMgEntry g_clover_mg[QSW_CLOVER_MG_SLOTS];

static QswCloverMgEntry *clover_mg_find(const int64_t *s, const int32_t *p)
{
    int slot, i;
    if (p == 0) return 0;
    slot = slot_index(p);
    if (slot < 0) return 0;
    for (i = 0; i < QSW_CLOVER_MG_SLOTS; ++i) {
        if (g_clover_mg[i].used && g_clover_mg[i].set_ptrs == s &&
            g_clover_mg[i].set_index == slot) {
            return &g_clover_mg[i];
        }
    }
    return 0;
}

/* --------------------- True Legacy-MG routing helpers --------------------
 * Upstream applyCloverMultigridQcu / PreconditionerQcu / GroupSolveQcu /
 * MultiRhsQcu are active Legacy-MG entries (not deprecated).  Their hierarchy
 * is the compact odd-Schur system S_p = A_p - kappa^2 H A_{1-p}^{-1} H with
 * prepared RHS b_p + kappa H A_{1-p}^{-1} b_{1-p}, the same convention as
 * applyCloverWideMgFgmresQsw and the CUDA LatticeCloverMultigrid.  The SW
 * legacy entries therefore route a levels=2 hierarchy through the native wide
 * 33-point MG engine instead of forwarding to the fine-grid BiCGStab solver.
 * levels=1 has no coarse transition (upstream uses a fine odd-Schur solve);
 * levels>2 and unsupported outer modes fail closed instead of silently
 * falling back to a fine solver. */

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

/* Prepare/reuse the c64 fine mirror assets for mixed c128-fine/c64-coarse
 * Legacy-MG.  Mirrors applyCloverWideMgFgmresQsw's cache block: packed
 * site-major clover/inverse c64 arrays and a c64 gauge copy (plus optional
 * time-gauge reconstruction cache).  Returns QSW_STATUS_OK with pointers into
 * g_wide_mg_cache; the caller must not free them. */
static int legacy_mg_mix64_assets(
    const QswBase *b, const void *g_p, const void *ce_p, const void *co_p,
    const void *cei_p, const void *coi_p,
    void **sm_ee_out, void **sm_oo_out, void **sm_eei_out, void **sm_ooi_out,
    void **g64_out, void **tgc_out, size_t *tgc_bytes_out)
{
    void *sm_ee, *sm_oo, *sm_eei, *sm_ooi, *g64, *tgc = 0;
    size_t tgc_bytes = 0;
    if (b == 0 || b->half_sites <= 0 || g_p == 0 || ce_p == 0 ||
        co_p == 0 || cei_p == 0 || coi_p == 0)
        return QSW_STATUS_INVALID;
    if (g_wide_mg_cache.valid &&
        g_wide_mg_cache.dtype == QSW_LAT_C128 &&
        g_wide_mg_cache.gauge == g_p &&
        g_wide_mg_cache.ce == ce_p && g_wide_mg_cache.co == co_p &&
        g_wide_mg_cache.cei == cei_p && g_wide_mg_cache.coi == coi_p &&
        g_wide_mg_cache.half_sites == b->half_sites &&
        memcmp(g_wide_mg_cache.dims, b->dims, sizeof(b->dims)) == 0) {
        sm_ee = g_wide_mg_cache.sm_ee;
        sm_oo = g_wide_mg_cache.sm_oo;
        sm_eei = g_wide_mg_cache.sm_eei;
        sm_ooi = g_wide_mg_cache.sm_ooi;
        g64 = g_wide_mg_cache.g64;
        tgc = g_wide_mg_cache.tgc;
        tgc_bytes = g_wide_mg_cache.tgc_bytes;
        goto out;
    }
    wide_mg_cache_clear();
    {
        size_t sm_bytes = (size_t)b->half_sites * 72u * 8u;
        size_t g_bytes = (size_t)72u * (size_t)b->half_sites * 8u;
        sm_ee = malloc(sm_bytes); sm_oo = malloc(sm_bytes);
        sm_eei = malloc(sm_bytes); sm_ooi = malloc(sm_bytes);
        g64 = malloc(g_bytes);
        if (sm_ee == 0 || sm_oo == 0 || sm_eei == 0 || sm_ooi == 0 ||
            g64 == 0 ||
            !mixed_pack_inverse_sm(ce_p, sm_ee, b->half_sites) ||
            !mixed_pack_inverse_sm(co_p, sm_oo, b->half_sites) ||
            !mixed_pack_inverse_sm(cei_p, sm_eei, b->half_sites) ||
            !mixed_pack_inverse_sm(coi_p, sm_ooi, b->half_sites)) {
            free(sm_ee); free(sm_oo); free(sm_eei); free(sm_ooi);
            free(g64);
            return QSW_STATUS_UNSUPPORTED;
        }
        mixed_cast_c128_to_c64(g_p, g64,
                               (size_t)72u * (size_t)b->half_sites);
        if (b->grid[3] > 1 && b->dims[2] > 0) {
            if (!mixed_build_time_gauge(b, (const char *)g64,
                                        &tgc, &tgc_bytes)) {
                free(tgc); tgc = 0; tgc_bytes = 0;
            }
        }
        g_wide_mg_cache.valid = 1;
        g_wide_mg_cache.dtype = QSW_LAT_C128;
        g_wide_mg_cache.gauge = g_p;
        g_wide_mg_cache.ce = ce_p;
        g_wide_mg_cache.co = co_p;
        g_wide_mg_cache.cei = cei_p;
        g_wide_mg_cache.coi = coi_p;
        g_wide_mg_cache.half_sites = b->half_sites;
        memcpy(g_wide_mg_cache.dims, b->dims, sizeof(b->dims));
        g_wide_mg_cache.sm_ee = sm_ee;
        g_wide_mg_cache.sm_oo = sm_oo;
        g_wide_mg_cache.sm_eei = sm_eei;
        g_wide_mg_cache.sm_ooi = sm_ooi;
        g_wide_mg_cache.g64 = g64;
        g_wide_mg_cache.tgc = tgc;
        g_wide_mg_cache.tgc_bytes = tgc_bytes;
    }
out:
    *sm_ee_out = sm_ee; *sm_oo_out = sm_oo;
    *sm_eei_out = sm_eei; *sm_ooi_out = sm_ooi;
    *g64_out = g64; *tgc_out = tgc; *tgc_bytes_out = tgc_bytes;
    return QSW_STATUS_OK;
}

typedef struct {
    int32_t p[QSW_PARAMS_SIZE];
    int slot;
    int E, Xc, Yc, Zc, Tc;
    int Xf, Yf, Zf, Tf;
    int nu_pre, nu_post, restart, max_iter, coarse_max_iter;
    double tol, coarse_tol;
    int mixed_coarse;
    int num_levels;
    int outer_kind;          /* 0 = FGMRES, 1 = CA-GCR */
    int smoother_kind;       /* 0 = MR, 1 = Chebyshev */
    int ca_gcr_block_dim;    /* CUDA default 4 */
} QswLegacyMgArgs;

static int legacy_mg_prepare(const int32_t *p, const int64_t *s,
                             QswBase *b, QswLegacyMgArgs *a)
{
    int slot, levels, raw, mode, cdtype, fine_type, fdtype;
    double mu_env;
    if (p == 0 || s == 0 || b == 0 || a == 0) return QSW_STATUS_INVALID;
    if (!clover_mg_mode_valid(p)) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "unsupported _MG_USE_OUTER_MODE_ mode bits=%d\n",
                p[QSW_MG_USE_OUTER_MODE]);
        return QSW_STATUS_INVALID;
    }
    slot = slot_index(p);
    if (slot < 0 || !g_sets[slot].valid) return QSW_STATUS_INVALID;
    levels = p[QSW_MG_NUM_LEVEL];
    if (levels < 2 || levels > 5) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "Legacy-MG supports levels 2..5 (got %d)\n", levels);
        return QSW_STATUS_UNSUPPORTED;
    }
    memset(a, 0, sizeof(*a));
    memcpy(a->p, p, sizeof(a->p));
    a->num_levels = levels;
    a->outer_kind = 0;
    a->smoother_kind = 0;
    a->ca_gcr_block_dim = 4;
    /* Legacy-MG always operates on the compact odd half-field; params parity
     * selects the generic Clover dslash parity, not the Legacy Schur sector. */
    a->p[QSW_PARITY] = 1;
    a->slot = slot;
    if (resolve_clover_state(p, s, b, 0) != QSW_STATUS_OK)
        return QSW_STATUS_INVALID;
    a->E = p[QSW_MG_LEVEL1_E];
    a->Xc = p[QSW_MG_LEVEL1_X];
    a->Yc = p[QSW_MG_LEVEL1_Y];
    a->Zc = p[QSW_MG_LEVEL1_Z];
    a->Tc = p[QSW_MG_LEVEL1_T];
    a->Xf = b->dims[0]; a->Yf = b->dims[1];
    a->Zf = b->dims[2]; a->Tf = b->dims[3] / 2;
    if (a->E <= 0 || a->Xc <= 0 || a->Yc <= 0 || a->Zc <= 0 ||
        a->Tc <= 0 || (b->dims[3] & 1) ||
        a->Xf % a->Xc || a->Yf % a->Yc || a->Zf % a->Zc ||
        a->Tf <= 0 || a->Tf % a->Tc) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "invalid Legacy-MG coarse geometry E=%d block=(%d,%d,%d,%d)\n",
                a->E, a->Xc, a->Yc, a->Zc, a->Tc);
        return QSW_STATUS_INVALID;
    }
    if (s[QSW_SET_PTRS_COARSE_BASE + 0] == 0 ||
        s[QSW_SET_PTRS_COARSE_BASE + 1] == 0 ||
        s[QSW_SET_PTRS_COARSE_BASE + 2] == 0 ||
        s[QSW_SET_PTRS_COARSE_BASE + 3] == 0) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "coarse operator pointers are incomplete at level transition 0 "
                "(need null_vecs, hop_nn, hop_diag and sitting)\n");
        return QSW_STATUS_INVALID;
    }
    fine_type = p[QSW_DATA_TYPE];
    cdtype = p[QSW_MG_LEVEL1_E + 6];
    if (cdtype == 0)
        cdtype = (fine_type == QSW_LAT_C128 && mg_fine64_env_on())
                     ? QSW_LAT_C64 : fine_type;
    if (cdtype != fine_type) {
        if (fine_type == QSW_LAT_C128 && cdtype == QSW_LAT_C64) {
            fdtype = mg_fine64_env_on();
            if (!fdtype) {
                fprintf(stderr,
                        "PYQSW::CLOVER_MULTIGRID:\n "
                        "mixed coarse c64 Legacy-MG requires "
                        "PYQSW_MG_FINE64=1 (or PYQCU_MG_COARSE_C64=1)\n");
                return QSW_STATUS_UNSUPPORTED;
            }
            a->mixed_coarse = 1;
        } else {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n "
                    "unsupported Legacy-MG dtype combination fine=%d coarse=%d\n",
                    fine_type, cdtype);
            return QSW_STATUS_UNSUPPORTED;
        }
    } else if (fine_type == QSW_LAT_C128) {
        if (mg_fine64_env_on()) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n "
                    "PYQSW_MG_FINE64=1 requires coarse dtype c64 "
                    "(level1 data_type=%d)\n", cdtype);
            return QSW_STATUS_INVALID;
        }
    }
    raw = p[QSW_MG_USE_OUTER_MODE];
    if (raw == 0) {
        a->nu_pre = p[QSW_MG_MU_PRE] > 0 ? p[QSW_MG_MU_PRE] : 0;
        a->nu_post = 20;
    } else {
        unsigned int mode_bits = (unsigned int)raw & ~(0xFFu << 16);
        unsigned int block_bits = (mode_bits >> 24) & 0xFFu;
        int has_fg, has_gcr;
        mode_bits &= ~(0xFFu << 24);
        mode = (int)mode_bits;
        has_fg = (mode_bits & 1u) != 0;
        has_gcr = (mode_bits & 8u) != 0;
        if ((mode_bits & ~(1u | 2u | 4u | 8u)) != 0 ||
            has_fg == has_gcr ||
            ((mode_bits & 2u) && (mode_bits & 4u))) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n "
                    "unsupported Legacy-MG outer mode bits=%d\n", raw);
            return QSW_STATUS_UNSUPPORTED;
        }
        a->outer_kind = has_gcr ? 1 : 0;
        a->smoother_kind = (mode_bits & 4u) ? 1 : 0;
        if (block_bits != 0) {
            if (block_bits > 16u) {
                fprintf(stderr,
                        "PYQSW::CLOVER_MULTIGRID:\n "
                        "CA-GCR block_dim=%u exceeds 16\n", block_bits);
                return QSW_STATUS_INVALID;
            }
            a->ca_gcr_block_dim = (int)block_bits;
        } else {
            a->ca_gcr_block_dim = 4;
        }
        if (p[QSW_MG_MU_PRE] < 0) a->nu_pre = 0;
        else if (p[QSW_MG_MU_PRE] == 0) a->nu_pre = 4;
        else a->nu_pre = p[QSW_MG_MU_PRE];
        a->nu_post = (raw >> 16) & 0xFF;
        if (a->nu_post > 0) {
            a->nu_post -= 1;
        } else {
            const char *e = getenv("PYQCU_MG_MU_POST");
            mu_env = e != 0 ? (double)atoi(e) : 0.0;
            a->nu_post = mu_env > 0.0 ? (int)mu_env : 0;
        }
    }
    a->tol = g_sets[slot].atol;
    if (!isfinite(a->tol) || !(a->tol > 0.0) || a->tol >= 1.0)
        return QSW_STATUS_INVALID;
    {
        double tfloor = (b->dtype == QSW_LAT_C64)
                            ? 4.0 * FLT_EPSILON
                            : 4.0 * DBL_EPSILON;
        if (a->tol < tfloor) a->tol = tfloor;
    }
    a->restart = 10; /* CUDA Legacy-MG FGMRES(10) */
    a->max_iter = p[QSW_MAX_ITER] > 0 ? p[QSW_MAX_ITER]
                                       : g_sets[slot].max_iter;
    if (a->max_iter <= 0) a->max_iter = 200;
    a->coarse_max_iter = p[QSW_MG_LEVEL1_E + 5];
    if (a->coarse_max_iter <= 0) a->coarse_max_iter = 50;
    a->coarse_tol = g_sets[slot].level_atol[0];
    if (!isfinite(a->coarse_tol) || !(a->coarse_tol > 0.0) ||
        a->coarse_tol >= 1.0)
        a->coarse_tol = a->tol * 0.1;
    if (!isfinite(a->coarse_tol) || !(a->coarse_tol > 0.0))
        return QSW_STATUS_INVALID;
    return QSW_STATUS_OK;
}

/* --------------------- Generic homogeneous Legacy-MG helpers ------------
 * Extends the SW Legacy-MG engine to arbitrary coarsening depth (2..5
 * levels), CA-GCR outer, and MR/Chebyshev smoothing.  The default 2-level
 * FGMRES+MR path above stays unchanged and production-fast; this generic
 * path is used for levels>2 and for CA-GCR/Chebyshev configurations. */
#define QSW_ML_MAX_LEVELS 5

typedef struct {
    int num_levels;
    int dtype;
    QswBase base;
    int dof[QSW_ML_MAX_LEVELS];
    int dims[QSW_ML_MAX_LEVELS][4];
    const void *null_vecs[QSW_ML_MAX_LEVELS];
    const void *sitting[QSW_ML_MAX_LEVELS];
    const void *hop_nn[QSW_ML_MAX_LEVELS];
    const void *hop_diag[QSW_ML_MAX_LEVELS];
    int max_iter[QSW_ML_MAX_LEVELS];
    double tol[QSW_ML_MAX_LEVELS];
} QswMgMlCtx;

typedef struct {
    const QswBase *b;
    int parity;
    const void *clover_target;
    const void *inv_other;
    const void *sm_clover_target;
    const void *sm_inv_other;
    const void *sm_inv_target;
    int64_t n;
    size_t bytes;
} QswMgFineOp;

static void ml_vscale(void *v, qsw_acc factor, int dtype, int64_t n)
{
    int64_t i;
    for (i = 0; i < n; ++i) {
        qsw_acc x = wide_vecc_get(v, dtype, i);
        wide_vecc_set(v, dtype, i, qc_mul(x, factor));
    }
}

static int ml_ctx_build(const QswBase *b, const int32_t *p, const int64_t *s,
                        double default_tol, int default_max_iter,
                        QswMgMlCtx *c)
{
    int l, slot, off, slot_idx;
    if (b == 0 || p == 0 || s == 0 || c == 0) return QSW_STATUS_INVALID;
    memset(c, 0, sizeof(*c));
    c->num_levels = p[QSW_MG_NUM_LEVEL];
    c->dtype = b->dtype;
    c->base = *b;
    c->base.dtype = c->dtype;
    if (c->num_levels < 2 || c->num_levels > QSW_ML_MAX_LEVELS) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n generic Legacy-MG supports levels "
                "2..%d (got %d)\n", QSW_ML_MAX_LEVELS, c->num_levels);
        return QSW_STATUS_UNSUPPORTED;
    }
    if (b->dims[3] <= 0 || (b->dims[3] & 1)) return QSW_STATUS_INVALID;
    if (c->dtype != QSW_LAT_C64 && c->dtype != QSW_LAT_C128)
        return QSW_STATUS_INVALID;
    c->dof[0] = 12;
    c->dims[0][0] = b->dims[0];
    c->dims[0][1] = b->dims[1];
    c->dims[0][2] = b->dims[2];
    c->dims[0][3] = b->dims[3] / 2;
    c->max_iter[0] = default_max_iter;
    c->tol[0] = default_tol;
    slot_idx = slot_index(p);
    for (l = 1; l < c->num_levels; ++l) {
        int E, X, Y, Z, T, ldt, mi;
        double ltol = 0.0;
        off = 19 + 8 * (l - 1);
        E = p[off];
        X = p[off + 1]; Y = p[off + 2]; Z = p[off + 3]; T = p[off + 4];
        mi = p[off + 5];
        ldt = p[off + 6];
        if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n invalid level %d geometry\n", l);
            return QSW_STATUS_INVALID;
        }
        if (c->dims[l - 1][0] % X || c->dims[l - 1][1] % Y ||
            c->dims[l - 1][2] % Z || c->dims[l - 1][3] % T) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n level %d geometry "
                    "(%d,%d,%d,%d) does not divide parent (%d,%d,%d,%d)\n",
                    l, X, Y, Z, T, c->dims[l - 1][0], c->dims[l - 1][1],
                    c->dims[l - 1][2], c->dims[l - 1][3]);
            return QSW_STATUS_INVALID;
        }
        if (ldt == 0) ldt = c->dtype;
        if (ldt != c->dtype) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n mixed level %d dtype %d != "
                    "fine dtype %d (fail-closed for this path)\n",
                    l, ldt, c->dtype);
            return QSW_STATUS_UNSUPPORTED;
        }
        slot = QSW_SET_PTRS_COARSE_BASE + 4 * (l - 1);
        c->dof[l] = E;
        c->dims[l][0] = X; c->dims[l][1] = Y;
        c->dims[l][2] = Z; c->dims[l][3] = T;
        c->null_vecs[l] = (const void *)(intptr_t)s[slot + 0];
        c->hop_nn[l] = (const void *)(intptr_t)s[slot + 1];
        c->hop_diag[l] = (const void *)(intptr_t)s[slot + 2];
        c->sitting[l] = (const void *)(intptr_t)s[slot + 3];
        if (c->null_vecs[l] == 0 || c->hop_nn[l] == 0 ||
            c->hop_diag[l] == 0 || c->sitting[l] == 0) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n coarse operator pointers are "
                    "incomplete at transition %d\n", l - 1);
            return QSW_STATUS_INVALID;
        }
        c->max_iter[l] = mi > 0 ? mi : default_max_iter;
        if (slot_idx >= 0 && l - 1 < 4)
            ltol = g_sets[slot_idx].level_atol[l - 1];
        if (!(ltol > 0.0) || !isfinite(ltol))
            ltol = (l == 1) ? default_tol : c->tol[l - 1];
        c->tol[l] = ltol;
    }
    return QSW_STATUS_OK;
}

static int ml_coarse_apply(const QswBase *b, int dtype, int E,
                           const int dims[4], const void *sitting,
                           const void *hop_nn, const void *hop_diag,
                           const void *in, void *out)
{
    QswMgCoarseWideArgs args;
    QswBase cb;
    int elem, status;
    void *ext = 0;
    int64_t ext_vol = 0;
    if (b == 0 || E <= 0 || dims == 0 || sitting == 0 || hop_nn == 0 ||
        in == 0 || out == 0)
        return QSW_STATUS_INVALID;
    if (dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 || dims[3] <= 0)
        return QSW_STATUS_INVALID;
    elem = (dtype == QSW_LAT_C128) ? 16 : (dtype == QSW_LAT_C64) ? 8 : 0;
    if (elem == 0) return QSW_STATUS_INVALID;
    if ((int64_t)(29 * E + 1) * dims[3] * elem > QSW_LDM_POOL_BYTES)
        return QSW_STATUS_MEMORY;
    memset(&args, 0, sizeof(args));
    args.dtype = dtype;
    args.E = E;
    args.X = dims[0]; args.Y = dims[1];
    args.Z = dims[2]; args.T = dims[3];
    args.in = in;
    args.sitting = sitting;
    args.hop_nn = hop_nn;
    args.hop_diag = hop_diag;
    args.out = out;
    args.diag_zero = (hop_diag == 0) ? 1 : 0;
    args.error = 0;
    if (athread_spawn(qsw_mg_coarse_wide_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    if (args.error == 1) return QSW_STATUS_INTERNAL;
    if (args.error == 2) return QSW_STATUS_MEMORY;
    if (b->mpi_mode) {
        cb = *b;
        cb.dtype = dtype;
        cb.dims[0] = dims[0]; cb.dims[1] = dims[1];
        cb.dims[2] = dims[2]; cb.dims[3] = dims[3];
        status = build_mg_full_halo(&cb, E, in, &ext, &ext_vol);
        if (status == QSW_STATUS_OK)
            status = mg_coarse_wide_mpi_correct(
                &cb, E, hop_nn, hop_diag, in, out, ext, ext_vol);
        free(ext);
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}

static int ml_coarse_bicgstab(const QswBase *b, int dtype, int E,
                              const int dims[4], const void *sitting,
                              const void *hop_nn, const void *hop_diag,
                              void *x_out, const void *b_in,
                              int max_iter, double tol, int *iters_out)
{
    int64_t n, i;
    size_t csize, bytes;
    void *mem = 0, *r, *rhat, *pvec, *v, *ss, *t, *ww;
    qsw_acc rho, alpha, omega, rho_new, beta, den, tt;
    double bnorm;
    int it = 0, st;
    if (iters_out != 0) *iters_out = 0;
    if (b == 0 || x_out == 0 || b_in == 0 || sitting == 0 || hop_nn == 0 ||
        E <= 0 || max_iter < 0 || !(tol > 0.0) || !isfinite(tol))
        return QSW_STATUS_INVALID;
    csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    n = (int64_t)E * dims[0] * dims[1] * dims[2] * dims[3];
    if (n <= 0 || (uint64_t)n > (uint64_t)SIZE_MAX / (csize * 7u))
        return QSW_STATUS_MEMORY;
    bytes = (size_t)n * csize;
    mem = malloc(bytes * 7u);
    if (mem == 0) return QSW_STATUS_MEMORY;
    r = mem;
    rhat = (char *)mem + bytes;
    pvec = (char *)mem + 2u * bytes;
    v = (char *)mem + 3u * bytes;
    ss = (char *)mem + 4u * bytes;
    t = (char *)mem + 5u * bytes;
    ww = (char *)mem + 6u * bytes;
    wide_zero(x_out, dtype, n);
    wide_zero(pvec, dtype, n);
    wide_zero(v, dtype, n);
    wide_copy(b_in, r, dtype, n);
    wide_copy(b_in, rhat, dtype, n);
    bnorm = wide_norm(b_in, dtype, n);
    if (!(bnorm > 0.0)) {
        free(mem);
        return QSW_STATUS_OK;
    }
    rho = qc_make(1.0, 0.0);
    alpha = qc_make(1.0, 0.0);
    omega = qc_make(1.0, 0.0);
    for (it = 0; it < max_iter; ++it) {
        rho_new = wide_dot(rhat, r, dtype, n);
        if (qc_abs2(rho_new) < 1.0e-300) break;
        beta = qc_mul(qc_div(rho_new, rho), qc_div(alpha, omega));
        wide_copy(pvec, ww, dtype, n);
        wide_axpy(qc_neg(omega), v, ww, dtype, n);
        wide_copy(r, pvec, dtype, n);
        wide_axpy(beta, ww, pvec, dtype, n);
        st = ml_coarse_apply(b, dtype, E, dims, sitting, hop_nn, hop_diag,
                             pvec, v);
        if (st != QSW_STATUS_OK) { free(mem); return st; }
        den = wide_dot(rhat, v, dtype, n);
        if (qc_abs2(den) < 1.0e-300) break;
        alpha = qc_div(rho_new, den);
        wide_copy(r, ss, dtype, n);
        wide_axpy(qc_neg(alpha), v, ss, dtype, n);
        st = ml_coarse_apply(b, dtype, E, dims, sitting, hop_nn, hop_diag,
                             ss, t);
        if (st != QSW_STATUS_OK) { free(mem); return st; }
        tt = wide_dot(t, t, dtype, n);
        if (qc_abs2(tt) < 1.0e-300) break;
        omega = qc_div(wide_dot(t, ss, dtype, n), tt);
        wide_axpy(alpha, pvec, x_out, dtype, n);
        wide_axpy(omega, ss, x_out, dtype, n);
        wide_copy(ss, r, dtype, n);
        wide_axpy(qc_neg(omega), t, r, dtype, n);
        rho = rho_new;
        if (wide_norm(r, dtype, n) / bnorm < tol) {
            ++it;
            break;
        }
    }
    if (iters_out != 0) *iters_out = it;
    (void)i;
    free(mem);
    return QSW_STATUS_OK;
}

static void mg_cheb_bounds(double ratio, double *lambda_min,
                           double *lambda_max)
{
    double theta;
    if (!isfinite(ratio) || ratio <= 0.0) ratio = 1.0;
    *lambda_max = 8.0 * ratio;
    if (!isfinite(*lambda_max) || *lambda_max < 1.0) *lambda_max = 1.0;
    if (*lambda_max > 1.0e6) *lambda_max = 1.0e6;
    *lambda_min = 0.05 * (*lambda_max);
    theta = (*lambda_max + *lambda_min) * 0.5;
    if (!isfinite(theta) || theta <= 0.0) {
        *lambda_min = 0.05;
        *lambda_max = 1.0;
    }
}

static int ml_fine_apply(const QswMgFineOp *f, void *out, const void *in,
                         void *tmp0, void *tmp1)
{
    return wide_mg_schur_raw(
        f->b, out, in, f->clover_target, f->inv_other,
        f->sm_clover_target, f->sm_inv_other, f->sm_inv_target,
        f->parity, tmp0, tmp1, f->bytes);
}

static int ml_fine_mr_smooth(const QswMgFineOp *f, void *x, void *r,
                             int steps, void *v, void *tmp0, void *tmp1)
{
    int k, dtype = f->b->dtype;
    int64_t n = f->n;
    double floor = (dtype == QSW_LAT_C128) ? 1e-40 : 1e-20;
    for (k = 0; k < steps; ++k) {
        qsw_acc num, vv, alpha;
        int st = ml_fine_apply(f, v, r, tmp0, tmp1);
        if (st != QSW_STATUS_OK) return st;
        num = wide_dot(v, r, dtype, n);
        vv = wide_dot(v, v, dtype, n);
        if (!(vv.re > floor) || !qc_finite(num) || !qc_finite(vv))
            return QSW_STATUS_OK;
        alpha = qc_div(num, qc_make(vv.re, 0.0));
        wide_axpy(alpha, r, x, dtype, n);
        wide_axpy(qc_neg(alpha), v, r, dtype, n);
    }
    return QSW_STATUS_OK;
}

static int ml_fine_cheb_smooth(const QswMgFineOp *f, void *x, void *r,
                               int steps, void *v, void *p,
                               void *tmp0, void *tmp1)
{
    int dtype = f->b->dtype, k, st;
    int64_t n = f->n, i;
    double rr2, ar2, ratio, lmin, lmax, theta, delta, alpha, beta;
    if (steps <= 0) return QSW_STATUS_OK;
    st = ml_fine_apply(f, v, r, tmp0, tmp1);
    if (st != QSW_STATUS_OK) return st;
    rr2 = wide_dot(r, r, dtype, n).re;
    ar2 = wide_dot(v, v, dtype, n).re;
    ratio = (rr2 > 0.0 && ar2 >= 0.0) ? sqrt(ar2 / rr2) : 1.0;
    mg_cheb_bounds(ratio, &lmin, &lmax);
    theta = (lmax + lmin) * 0.5;
    delta = (lmax - lmin) * 0.5;
    alpha = theta > 0.0 ? 1.0 / theta : 0.0;
    beta = 0.0;
    if (!isfinite(alpha) || alpha <= 0.0) {
        alpha = 1.0 / lmax;
        beta = 0.0;
    }
    wide_zero(p, dtype, n);
    for (k = 0; k < steps; ++k) {
        int bad = 0;
        for (i = 0; i < n; ++i) {
            qsw_acc ri = wide_vecc_get(r, dtype, i);
            qsw_acc pi = wide_vecc_get(p, dtype, i);
            qsw_acc xi = wide_vecc_get(x, dtype, i);
            qsw_acc pn = qc_add(qc_mul(ri, qc_make(alpha, 0.0)),
                                qc_mul(pi, qc_make(beta, 0.0)));
            qsw_acc xn = qc_add(xi, pn);
            if (!qc_finite(pn) || !qc_finite(xn)) { bad = 1; continue; }
            wide_vecc_set(p, dtype, i, pn);
            wide_vecc_set(x, dtype, i, xn);
        }
        if (bad) break;
        st = ml_fine_apply(f, v, p, tmp0, tmp1);
        if (st != QSW_STATUS_OK) return st;
        for (i = 0; i < n; ++i) {
            qsw_acc ri = wide_vecc_get(r, dtype, i);
            qsw_acc vi = wide_vecc_get(v, dtype, i);
            qsw_acc rn = qc_sub(ri, vi);
            if (!qc_finite(rn)) { bad = 1; continue; }
            wide_vecc_set(r, dtype, i, rn);
        }
        if (bad) break;
        {
            double t = delta * alpha * 0.5;
            double next_beta = t * t;
            double denom = theta - next_beta;
            if (!isfinite(next_beta) || !isfinite(denom) || denom <= 0.0) {
                beta = 0.0;
                alpha = 0.8 / lmax;
            } else {
                beta = next_beta;
                alpha = 1.0 / denom;
            }
        }
    }
    return QSW_STATUS_OK;
}

static int ml_coarse_mr_smooth(const QswMgMlCtx *c, int level, void *x,
                               void *r, int steps, void *v)
{
    int dtype = c->dtype, k;
    int64_t n = (int64_t)c->dof[level] * c->dims[level][0] *
                c->dims[level][1] * c->dims[level][2] * c->dims[level][3];
    double floor = (dtype == QSW_LAT_C128) ? 1e-40 : 1e-20;
    for (k = 0; k < steps; ++k) {
        qsw_acc num, vv, alpha;
        int st = ml_coarse_apply(&c->base, dtype, c->dof[level],
                                 c->dims[level], c->sitting[level],
                                 c->hop_nn[level], c->hop_diag[level], r, v);
        if (st != QSW_STATUS_OK) return st;
        num = wide_dot(v, r, dtype, n);
        vv = wide_dot(v, v, dtype, n);
        if (!(vv.re > floor) || !qc_finite(num) || !qc_finite(vv))
            return QSW_STATUS_OK;
        alpha = qc_div(num, qc_make(vv.re, 0.0));
        wide_axpy(alpha, r, x, dtype, n);
        wide_axpy(qc_neg(alpha), v, r, dtype, n);
    }
    return QSW_STATUS_OK;
}

static int ml_coarse_cheb_smooth(const QswMgMlCtx *c, int level, void *x,
                                 void *r, int steps, void *p, void *v)
{
    int dtype = c->dtype, k, st;
    int64_t n = (int64_t)c->dof[level] * c->dims[level][0] *
                c->dims[level][1] * c->dims[level][2] * c->dims[level][3];
    int64_t i;
    double rr2, ar2, ratio, lmin, lmax, theta, delta, alpha, beta;
    if (steps <= 0) return QSW_STATUS_OK;
    st = ml_coarse_apply(&c->base, dtype, c->dof[level], c->dims[level],
                         c->sitting[level], c->hop_nn[level],
                         c->hop_diag[level], r, v);
    if (st != QSW_STATUS_OK) return st;
    rr2 = wide_dot(r, r, dtype, n).re;
    ar2 = wide_dot(v, v, dtype, n).re;
    ratio = (rr2 > 0.0 && ar2 >= 0.0) ? sqrt(ar2 / rr2) : 1.0;
    mg_cheb_bounds(ratio, &lmin, &lmax);
    theta = (lmax + lmin) * 0.5;
    delta = (lmax - lmin) * 0.5;
    alpha = theta > 0.0 ? 1.0 / theta : 0.0;
    beta = 0.0;
    if (!isfinite(alpha) || alpha <= 0.0) {
        alpha = 1.0 / lmax;
        beta = 0.0;
    }
    wide_zero(p, dtype, n);
    for (k = 0; k < steps; ++k) {
        int bad = 0;
        for (i = 0; i < n; ++i) {
            qsw_acc ri = wide_vecc_get(r, dtype, i);
            qsw_acc pi = wide_vecc_get(p, dtype, i);
            qsw_acc xi = wide_vecc_get(x, dtype, i);
            qsw_acc pn = qc_add(qc_mul(ri, qc_make(alpha, 0.0)),
                                qc_mul(pi, qc_make(beta, 0.0)));
            qsw_acc xn = qc_add(xi, pn);
            if (!qc_finite(pn) || !qc_finite(xn)) { bad = 1; continue; }
            wide_vecc_set(p, dtype, i, pn);
            wide_vecc_set(x, dtype, i, xn);
        }
        if (bad) break;
        st = ml_coarse_apply(&c->base, dtype, c->dof[level],
                             c->dims[level], c->sitting[level],
                             c->hop_nn[level], c->hop_diag[level], p, v);
        if (st != QSW_STATUS_OK) return st;
        for (i = 0; i < n; ++i) {
            qsw_acc ri = wide_vecc_get(r, dtype, i);
            qsw_acc vi = wide_vecc_get(v, dtype, i);
            qsw_acc rn = qc_sub(ri, vi);
            if (!qc_finite(rn)) { bad = 1; continue; }
            wide_vecc_set(r, dtype, i, rn);
        }
        if (bad) break;
        {
            double t = delta * alpha * 0.5;
            double next_beta = t * t;
            double denom = theta - next_beta;
            if (!isfinite(next_beta) || !isfinite(denom) || denom <= 0.0) {
                beta = 0.0;
                alpha = 0.8 / lmax;
            } else {
                beta = next_beta;
                alpha = 1.0 / denom;
            }
        }
    }
    return QSW_STATUS_OK;
}

static int ml_vcycle(const QswMgMlCtx *c, const QswMgFineOp *fop,
                     int level, void *x, const void *rhs,
                     int nu_pre, int nu_post, int smoother_kind)
{
    int dtype = c->dtype;
    size_t csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    int64_t n = (int64_t)c->dof[level] * c->dims[level][0] *
                c->dims[level][1] * c->dims[level][2] * c->dims[level][3];
    size_t bytes;
    void *r = 0, *v = 0, *p = 0, *tmp0 = 0, *tmp1 = 0;
    int st = QSW_STATUS_OK;
    if (n <= 0 || (uint64_t)n > (uint64_t)SIZE_MAX / csize)
        return QSW_STATUS_MEMORY;
    bytes = (size_t)n * csize;
    if (level == c->num_levels - 1 && level > 0) {
        int it = 0;
        wide_zero(x, dtype, n);
        st = ml_coarse_bicgstab(&c->base, dtype, c->dof[level],
                                c->dims[level], c->sitting[level],
                                c->hop_nn[level], c->hop_diag[level],
                                x, rhs, c->max_iter[level], c->tol[level],
                                &it);
        return st;
    }
    if (bytes > SIZE_MAX / 5u) return QSW_STATUS_MEMORY;
    r = malloc(bytes); v = malloc(bytes); p = malloc(bytes);
    tmp0 = malloc(bytes); tmp1 = malloc(bytes);
    if (r == 0 || v == 0 || p == 0 || tmp0 == 0 || tmp1 == 0) {
        free(r); free(v); free(p); free(tmp0); free(tmp1);
        return QSW_STATUS_MEMORY;
    }
    memset(x, 0, bytes);
    memcpy(r, rhs, bytes);
    if (nu_pre > 0) {
        if (level == 0) {
            if (smoother_kind == 1)
                st = ml_fine_cheb_smooth(fop, x, r, nu_pre, v, p, tmp0, tmp1);
            else
                st = ml_fine_mr_smooth(fop, x, r, nu_pre, v, tmp0, tmp1);
        } else {
            if (smoother_kind == 1)
                st = ml_coarse_cheb_smooth(c, level, x, r, nu_pre, p, v);
            else
                st = ml_coarse_mr_smooth(c, level, x, r, nu_pre, v);
        }
        if (st != QSW_STATUS_OK) goto done;
    }
    if (level < c->num_levels - 1) {
        int child = level + 1;
        int64_t child_n = (int64_t)c->dof[child] * c->dims[child][0] *
                          c->dims[child][1] * c->dims[child][2] *
                          c->dims[child][3];
        size_t child_bytes;
        void *child_rhs = 0, *child_x = 0;
        if (child_n <= 0 || (uint64_t)child_n > (uint64_t)SIZE_MAX / csize) {
            st = QSW_STATUS_MEMORY; goto done;
        }
        child_bytes = (size_t)child_n * csize;
        child_rhs = calloc(1, child_bytes);
        child_x = calloc(1, child_bytes);
        if (child_rhs == 0 || child_x == 0) {
            free(child_rhs); free(child_x);
            st = QSW_STATUS_MEMORY; goto done;
        }
        st = spawn_mg_transfer_generic(
            &c->base, 0, c->dof[child], c->dof[level],
            c->dims[level][0], c->dims[level][1], c->dims[level][2],
            c->dims[level][3], c->dims[child][0], c->dims[child][1],
            c->dims[child][2], c->dims[child][3], c->null_vecs[child],
            r, 0, child_rhs, 0);
        if (st == QSW_STATUS_OK)
            st = ml_vcycle(c, fop, child, child_x, child_rhs,
                           nu_pre, nu_post, smoother_kind);
        if (st == QSW_STATUS_OK)
            st = spawn_mg_transfer_generic(
                &c->base, 1, c->dof[child], c->dof[level],
                c->dims[level][0], c->dims[level][1], c->dims[level][2],
                c->dims[level][3], c->dims[child][0], c->dims[child][1],
                c->dims[child][2], c->dims[child][3], c->null_vecs[child],
                0, child_x, 0, v);
        if (st == QSW_STATUS_OK)
            wide_axpy(qc_make(1.0, 0.0), v, x, dtype, n);
        free(child_rhs); free(child_x);
        if (st != QSW_STATUS_OK) goto done;
        if (nu_post > 0) {
            memcpy(r, rhs, bytes);
            if (level == 0) {
                st = ml_fine_apply(fop, v, x, tmp0, tmp1);
                if (st != QSW_STATUS_OK) goto done;
                wide_axpy(qc_make(-1.0, 0.0), v, r, dtype, n);
                st = ml_fine_mr_smooth(fop, x, r, nu_post, v, tmp0, tmp1);
            } else {
                st = ml_coarse_apply(&c->base, dtype, c->dof[level],
                                     c->dims[level], c->sitting[level],
                                     c->hop_nn[level], c->hop_diag[level],
                                     x, v);
                if (st != QSW_STATUS_OK) goto done;
                wide_axpy(qc_make(-1.0, 0.0), v, r, dtype, n);
                if (smoother_kind == 1)
                    st = ml_coarse_cheb_smooth(c, level, x, r, nu_post, p, v);
                else
                    st = ml_coarse_mr_smooth(c, level, x, r, nu_post, v);
            }
            if (st != QSW_STATUS_OK) goto done;
        }
    }
done:
    free(r); free(v); free(p); free(tmp0); free(tmp1);
    return st;
}

static int ml_gram_solve(qsw_acc *matrix, qsw_acc *rhs, qsw_acc *alpha, int n)
{
    int col, row, k;
    double scale2 = 0.0;
    if (n <= 0) return 0;
    for (row = 0; row < n; ++row)
        for (col = 0; col < n; ++col) {
            double a = qc_abs2(matrix[row * n + col]);
            if (a > scale2) scale2 = a;
        }
    if (!(scale2 > 0.0) || !isfinite(scale2)) return 0;
    for (col = 0; col < n; ++col) {
        int pivot = col;
        double best = qc_abs2(matrix[col * n + col]);
        for (row = col + 1; row < n; ++row) {
            double a = qc_abs2(matrix[row * n + col]);
            if (a > best) { best = a; pivot = row; }
        }
        if (!isfinite(best) || best <= 1.0e-24 * scale2) return 0;
        if (pivot != col) {
            for (k = col; k < n; ++k) {
                qsw_acc tmp = matrix[col * n + k];
                matrix[col * n + k] = matrix[pivot * n + k];
                matrix[pivot * n + k] = tmp;
            }
            {
                qsw_acc tmp = rhs[col];
                rhs[col] = rhs[pivot];
                rhs[pivot] = tmp;
            }
        }
        for (row = col + 1; row < n; ++row) {
            qsw_acc factor = qc_div(matrix[row * n + col],
                                    matrix[col * n + col]);
            if (!qc_finite(factor)) return 0;
            for (k = col; k < n; ++k)
                matrix[row * n + k] = qc_sub(
                    matrix[row * n + k],
                    qc_mul(factor, matrix[col * n + k]));
            rhs[row] = qc_sub(rhs[row], qc_mul(factor, rhs[col]));
        }
    }
    for (row = n - 1; row >= 0; --row) {
        qsw_acc value = rhs[row];
        for (k = row + 1; k < n; ++k)
            value = qc_sub(value, qc_mul(matrix[row * n + k], alpha[k]));
        if (qc_abs2(matrix[row * n + row]) == 0.0)
            alpha[row] = qc_make(0.0, 0.0);
        else
            alpha[row] = qc_div(value, matrix[row * n + row]);
        if (!qc_finite(alpha[row])) return 0;
    }
    return 1;
}

static int ml_solve_odd_generic(
    long long full_out, long long full_rhs,
    long long gauge, long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, const QswBase *b_in, const QswLegacyMgArgs *a,
    int *iterations_out, int force_fgmres)
{
    const int32_t *p = a->p;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswMgMlCtx c;
    QswMgFineOp fop;
    QswBase b = *b_in;
    int dtype = b.dtype;
    int parity = p[QSW_PARITY];
    size_t csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    int64_t fine_n = (int64_t)12 * b.half_sites;
    size_t fine_bytes;
    int status = QSW_STATUS_OK;
    if (iterations_out != 0) *iterations_out = 0;
    if (parity != 0 && parity != 1) return QSW_STATUS_INVALID;
    if (fine_n <= 0 || (uint64_t)fine_n > (uint64_t)SIZE_MAX / csize)
        return QSW_STATUS_MEMORY;
    fine_bytes = (size_t)fine_n * csize;
    b.gauge = (const void *)(intptr_t)gauge;
    status = ml_ctx_build(&b, p, s, a->coarse_tol, a->coarse_max_iter, &c);
    if (status != QSW_STATUS_OK) return status;
    fop.b = &b;
    fop.parity = parity;
    fop.clover_target = parity == 0 ? (const void *)(intptr_t)clover_ee
                                    : (const void *)(intptr_t)clover_oo;
    fop.inv_other = parity == 0 ? (const void *)(intptr_t)clover_oo_inv
                                : (const void *)(intptr_t)clover_ee_inv;
    fop.sm_clover_target = 0;
    fop.sm_inv_other = 0;
    fop.sm_inv_target = 0;
    fop.n = fine_n;
    fop.bytes = fine_bytes;

    if (force_fgmres || a->outer_kind == 0) {
        /* Generic FGMRES(restart) + recursive V-cycle preconditioner. */
        int restart = a->restart > 0 ? a->restart : 10;
        int max_iter = a->max_iter;
        int num_iter = 0, conv = 0, inner, col, row, cycle;
        int64_t i;
        size_t total_bytes;
        char *mem = 0, *Vbase, *Zbase;
        void *rvec, *wvec, *xvec, *tmp0, *tmp1;
        qsw_acc *H = 0, *cs = 0, *sn = 0, *g = 0, *y = 0;
        double bnorm, residual, target, beta, next_norm, denom_d;
        double eps = (dtype == QSW_LAT_C64) ? 1e-20 : 1e-30;
        if (restart <= 0 || max_iter <= 0 || !(a->tol > 0.0) ||
            a->tol >= 1.0 || a->nu_pre < 0 || a->nu_post < 0)
            return QSW_STATUS_INVALID;
        if ((uint64_t)fine_n >
            (uint64_t)SIZE_MAX / (uint64_t)(2 * restart + 6)) {
            return QSW_STATUS_MEMORY;
        }
        if (fine_bytes > SIZE_MAX / (size_t)(2 * restart + 6))
            return QSW_STATUS_MEMORY;
        total_bytes = fine_bytes * (size_t)(2 * restart + 6);
        mem = (char *)malloc(total_bytes);
        if (mem == 0) return QSW_STATUS_MEMORY;
        Vbase = mem;
        Zbase = Vbase + (size_t)(restart + 1) * fine_bytes;
        rvec = Zbase + (size_t)restart * fine_bytes;
        wvec = (char *)rvec + fine_bytes;
        xvec = (char *)wvec + fine_bytes;
        tmp0 = (char *)xvec + fine_bytes;
        tmp1 = (char *)tmp0 + fine_bytes;
        H = (qsw_acc *)calloc((size_t)(restart + 1) * (size_t)restart,
                              sizeof(qsw_acc));
        cs = (qsw_acc *)malloc((size_t)restart * sizeof(qsw_acc));
        sn = (qsw_acc *)malloc((size_t)restart * sizeof(qsw_acc));
        g = (qsw_acc *)malloc((size_t)(restart + 1) * sizeof(qsw_acc));
        y = (qsw_acc *)malloc((size_t)(restart + 1) * sizeof(qsw_acc));
        if (H == 0 || cs == 0 || sn == 0 || g == 0 || y == 0) {
            status = QSW_STATUS_MEMORY;
            goto fgmres_done;
        }
        status = wide_mg_prepare_raw(
            &b, rvec, (const void *)(intptr_t)full_rhs, fop.inv_other,
            parity, tmp0, tmp1, fine_bytes);
        if (status != QSW_STATUS_OK) goto fgmres_done;
        bnorm = wide_norm(rvec, dtype, fine_n);
        if (p[QSW_USE_INITIAL_GUESS] != 0) {
            const void *initial = (const char *)(intptr_t)full_out +
                                  (size_t)parity * fine_bytes;
            wide_copy(initial, xvec, dtype, fine_n);
        } else {
            wide_zero(xvec, dtype, fine_n);
        }
        status = ml_fine_apply(&fop, wvec, xvec, tmp0, tmp1);
        if (status != QSW_STATUS_OK) goto fgmres_done;
        status = wide_mg_prepare_raw(
            &b, rvec, (const void *)(intptr_t)full_rhs, fop.inv_other,
            parity, tmp0, tmp1, fine_bytes);
        if (status != QSW_STATUS_OK) goto fgmres_done;
        wide_axpy(qc_make(-1.0, 0.0), wvec, rvec, dtype, fine_n);
        residual = wide_norm(rvec, dtype, fine_n);
        if (!(bnorm > 0.0)) {
            wide_zero(xvec, dtype, fine_n);
            residual = 0.0;
            num_iter = 0;
            conv = 1;
        }
        target = a->tol * bnorm;
        if (!conv) conv = residual <= target;
        while (!conv && num_iter < max_iter) {
            void *V0 = Vbase;
            inner = 0;
            beta = residual;
            if (!(beta > 0.0) || !isfinite(beta)) {
                status = QSW_STATUS_INTERNAL;
                goto fgmres_done;
            }
            wide_copy(rvec, V0, dtype, fine_n);
            ml_vscale(V0, qc_make(1.0 / beta, 0.0), dtype, fine_n);
            memset(H, 0, (size_t)(restart + 1) * (size_t)restart *
                   sizeof(qsw_acc));
            for (i = 0; i < restart; ++i) {
                cs[i] = qc_make(1.0, 0.0);
                sn[i] = qc_make(0.0, 0.0);
                y[i] = qc_make(0.0, 0.0);
            }
            for (i = 0; i <= restart; ++i) g[i] = qc_make(0.0, 0.0);
            g[0] = qc_make(beta, 0.0);
            cycle = restart;
            if (cycle > max_iter - num_iter) cycle = max_iter - num_iter;
            for (col = 0; col < cycle; ++col) {
                void *Vcol = Vbase + (size_t)col * fine_bytes;
                void *Zcol = Zbase + (size_t)col * fine_bytes;
                void *Vnext = Vbase + (size_t)(col + 1) * fine_bytes;
                qsw_acc diagonal, next_h, old_g;
                status = ml_vcycle(&c, &fop, 0, Zcol, Vcol,
                                   a->nu_pre, a->nu_post, a->smoother_kind);
                if (status != QSW_STATUS_OK) goto fgmres_done;
                status = ml_fine_apply(&fop, wvec, Zcol, tmp0, tmp1);
                if (status != QSW_STATUS_OK) goto fgmres_done;
                for (row = 0; row <= col; ++row) {
                    void *Vrow = Vbase + (size_t)row * fine_bytes;
                    qsw_acc coeff = wide_dot(Vrow, wvec, dtype, fine_n);
                    H[(size_t)row * restart + col] = coeff;
                    wide_axpy(qc_neg(coeff), Vrow, wvec, dtype, fine_n);
                }
                next_norm = wide_norm(wvec, dtype, fine_n);
                H[(size_t)(col + 1) * restart + col] =
                    qc_make(next_norm, 0.0);
                if (next_norm > eps) {
                    wide_copy(wvec, Vnext, dtype, fine_n);
                    ml_vscale(Vnext, qc_make(1.0 / next_norm, 0.0),
                              dtype, fine_n);
                } else {
                    wide_zero(Vnext, dtype, fine_n);
                }
                for (row = 0; row < col; ++row) {
                    qsw_acc upper = H[(size_t)row * restart + col];
                    qsw_acc lower = H[(size_t)(row + 1) * restart + col];
                    H[(size_t)row * restart + col] = qc_add(
                        qc_mul(qc_conj(cs[row]), upper),
                        qc_mul(qc_conj(sn[row]), lower));
                    H[(size_t)(row + 1) * restart + col] = qc_add(
                        qc_mul(qc_neg(sn[row]), upper),
                        qc_mul(cs[row], lower));
                }
                diagonal = H[(size_t)col * restart + col];
                next_h = H[(size_t)(col + 1) * restart + col];
                denom_d = sqrt(qc_abs2(diagonal) + qc_abs2(next_h));
                if (denom_d > 0.0) {
                    qsw_acc invd = qc_make(1.0 / denom_d, 0.0);
                    sn[col] = qc_mul(next_h, invd);
                    cs[col] = qc_mul(diagonal, invd);
                    H[(size_t)col * restart + col] = qc_add(
                        qc_mul(qc_conj(cs[col]), diagonal),
                        qc_mul(qc_conj(sn[col]), next_h));
                    H[(size_t)(col + 1) * restart + col] =
                        qc_make(0.0, 0.0);
                }
                old_g = g[col];
                g[col + 1] = qc_mul(qc_neg(sn[col]), old_g);
                g[col] = qc_mul(qc_conj(cs[col]), old_g);
                ++num_iter;
                inner = col + 1;
                if (sqrt(qc_abs2(g[col + 1])) <= target ||
                    next_norm <= eps)
                    break;
            }
            if (inner <= 0) {
                status = QSW_STATUS_INTERNAL;
                goto fgmres_done;
            }
            for (row = inner - 1; row >= 0; --row) {
                qsw_acc value = g[row], diagonal2;
                for (col = row + 1; col < inner; ++col)
                    value = qc_sub(value, qc_mul(
                        H[(size_t)row * restart + col], y[col]));
                diagonal2 = H[(size_t)row * restart + row];
                y[row] = qc_abs2(diagonal2) == 0.0 ? qc_make(0.0, 0.0)
                                                   : qc_div(value, diagonal2);
            }
            for (col = 0; col < inner; ++col) {
                void *Zcol = Zbase + (size_t)col * fine_bytes;
                wide_axpy(y[col], Zcol, xvec, dtype, fine_n);
            }
            status = ml_fine_apply(&fop, wvec, xvec, tmp0, tmp1);
            if (status != QSW_STATUS_OK) goto fgmres_done;
            status = wide_mg_prepare_raw(
                &b, rvec, (const void *)(intptr_t)full_rhs, fop.inv_other,
                parity, tmp0, tmp1, fine_bytes);
            if (status != QSW_STATUS_OK) goto fgmres_done;
            wide_axpy(qc_make(-1.0, 0.0), wvec, rvec, dtype, fine_n);
            residual = wide_norm(rvec, dtype, fine_n);
            conv = residual <= target;
        }
        if (iterations_out != 0) *iterations_out = num_iter;
        if (!conv || !isfinite(residual)) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n Legacy-MG FGMRES did not "
                    "converge: its=%d fres=%.6e tol=%.3e max_iter=%d\n",
                    num_iter, residual, a->tol, max_iter);
            status = QSW_STATUS_INTERNAL;
            goto fgmres_done;
        }
        status = strict_fine_reconstruct_raw(
            &b, (void *)(intptr_t)full_out,
            (const void *)(intptr_t)full_rhs, xvec,
            (const void *)(intptr_t)clover_ee_inv,
            (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
            fine_bytes);
fgmres_done:
        free(H); free(cs); free(sn); free(g); free(y);
        free(mem);
        return status;
    }

    /* CA-GCR outer with block_dim directions per block. */
    {
        int block_dim = a->ca_gcr_block_dim > 0 ? a->ca_gcr_block_dim : 4;
        int max_iter = a->max_iter;
        int total = 0, fallback = 0, q, j, kk, row, col, sk;
        int64_t i;
        size_t total_bytes;
        char *mem = 0, *raw_base, *image_base, *corr_base;
        void *prep = 0, *r = 0, *x = 0, *w = 0, *tmp0 = 0, *tmp1 = 0;
        qsw_acc *gram = 0, *rhs_g = 0, *alpha = 0, *submat = 0, *subrhs = 0;
        double bnorm, residual, target;
        if (block_dim < 1 || block_dim > 16 || max_iter <= 0 ||
            !(a->tol > 0.0) || a->tol >= 1.0)
            return QSW_STATUS_INVALID;
        if (fine_bytes > SIZE_MAX / (size_t)(3 * block_dim + 6))
            return QSW_STATUS_MEMORY;
        total_bytes = fine_bytes * (size_t)(3 * block_dim + 6);
        mem = (char *)malloc(total_bytes);
        if (mem == 0) return QSW_STATUS_MEMORY;
        raw_base = mem;
        image_base = raw_base + (size_t)block_dim * fine_bytes;
        corr_base = image_base + (size_t)block_dim * fine_bytes;
        prep = corr_base + (size_t)block_dim * fine_bytes;
        r = (char *)prep + fine_bytes;
        x = (char *)r + fine_bytes;
        w = (char *)x + fine_bytes;
        tmp0 = (char *)w + fine_bytes;
        tmp1 = (char *)tmp0 + fine_bytes;
        gram = (qsw_acc *)malloc((size_t)block_dim * block_dim *
                                 sizeof(qsw_acc));
        rhs_g = (qsw_acc *)malloc((size_t)block_dim * sizeof(qsw_acc));
        alpha = (qsw_acc *)malloc((size_t)block_dim * sizeof(qsw_acc));
        submat = (qsw_acc *)malloc((size_t)block_dim * block_dim *
                                   sizeof(qsw_acc));
        subrhs = (qsw_acc *)malloc((size_t)block_dim * sizeof(qsw_acc));
        if (gram == 0 || rhs_g == 0 || alpha == 0 || submat == 0 ||
            subrhs == 0) {
            status = QSW_STATUS_MEMORY;
            goto gcr_done;
        }
        status = wide_mg_prepare_raw(
            &b, prep, (const void *)(intptr_t)full_rhs, fop.inv_other,
            parity, tmp0, tmp1, fine_bytes);
        if (status != QSW_STATUS_OK) goto gcr_done;
        bnorm = wide_norm(prep, dtype, fine_n);
        if (p[QSW_USE_INITIAL_GUESS] != 0) {
            const void *initial = (const char *)(intptr_t)full_out +
                                  (size_t)parity * fine_bytes;
            wide_copy(initial, x, dtype, fine_n);
        } else {
            wide_zero(x, dtype, fine_n);
        }
        status = ml_fine_apply(&fop, w, x, tmp0, tmp1);
        if (status != QSW_STATUS_OK) goto gcr_done;
        wide_copy(prep, r, dtype, fine_n);
        wide_axpy(qc_make(-1.0, 0.0), w, r, dtype, fine_n);
        residual = wide_norm(r, dtype, fine_n);
        if (!(bnorm > 0.0)) {
            wide_zero(x, dtype, fine_n);
            residual = 0.0;
            total = 0;
        }
        target = a->tol * bnorm;
        while (total < max_iter && isfinite(residual) &&
               residual > target && !fallback) {
            int remaining = max_iter - total;
            int m = block_dim < remaining ? block_dim : remaining;
            double floor = 1e-12 * (bnorm > 1e-30 ? bnorm : 1e-30);
            void *raw0 = raw_base;
            wide_copy(r, raw0, dtype, fine_n);
            for (j = 0; j < m; ++j) {
                void *rawj = raw_base + (size_t)j * fine_bytes;
                void *imgj = image_base + (size_t)j * fine_bytes;
                status = ml_fine_apply(&fop, imgj, rawj, tmp0, tmp1);
                if (status != QSW_STATUS_OK) goto gcr_done;
                if (j + 1 < m) {
                    void *rawn = raw_base + (size_t)(j + 1) * fine_bytes;
                    wide_copy(imgj, rawn, dtype, fine_n);
                }
            }
            kk = 0;
            for (j = 0; j < m; ++j) {
                void *rawj = raw_base + (size_t)j * fine_bytes;
                void *imgj = image_base + (size_t)j * fine_bytes;
                for (i = 0; i < kk; ++i) {
                    void *rawi = raw_base + (size_t)i * fine_bytes;
                    qsw_acc hij = wide_dot(rawi, rawj, dtype, fine_n);
                    if (!qc_finite(hij)) { fallback = 1; break; }
                    wide_axpy(qc_neg(hij), rawi, rawj, dtype, fine_n);
                }
                if (fallback) break;
                {
                    double qnorm = wide_norm(rawj, dtype, fine_n);
                    if (!isfinite(qnorm) || qnorm <= floor) break;
                    ml_vscale(rawj, qc_make(1.0 / qnorm, 0.0), dtype, fine_n);
                    ml_vscale(imgj, qc_make(1.0 / qnorm, 0.0), dtype, fine_n);
                }
                for (i = 0; i < kk; ++i) {
                    void *rawi = raw_base + (size_t)i * fine_bytes;
                    void *imgi = image_base + (size_t)i * fine_bytes;
                    qsw_acc hij = wide_dot(rawi, rawj, dtype, fine_n);
                    if (!qc_finite(hij)) { fallback = 1; break; }
                    wide_axpy(qc_neg(hij), rawi, rawj, dtype, fine_n);
                    wide_axpy(qc_neg(hij), imgi, imgj, dtype, fine_n);
                }
                if (fallback) break;
                ++kk;
            }
            if (kk == 0) fallback = 1;
            if (fallback) break;
            for (j = 0; j < kk; ++j) {
                void *rawj = raw_base + (size_t)j * fine_bytes;
                void *corrj = corr_base + (size_t)j * fine_bytes;
                void *imgj = image_base + (size_t)j * fine_bytes;
                status = ml_vcycle(&c, &fop, 0, corrj, rawj,
                                   a->nu_pre, a->nu_post, a->smoother_kind);
                if (status != QSW_STATUS_OK) goto gcr_done;
                status = ml_fine_apply(&fop, imgj, corrj, tmp0, tmp1);
                if (status != QSW_STATUS_OK) goto gcr_done;
            }
            q = 0;
            for (j = 0; j < kk; ++j) {
                void *imgj = image_base + (size_t)j * fine_bytes;
                void *corrj = corr_base + (size_t)j * fine_bytes;
                for (i = 0; i < q; ++i) {
                    void *imgi = image_base + (size_t)i * fine_bytes;
                    void *corri = corr_base + (size_t)i * fine_bytes;
                    qsw_acc hij = wide_dot(imgi, imgj, dtype, fine_n);
                    if (!qc_finite(hij)) { fallback = 1; break; }
                    wide_axpy(qc_neg(hij), imgi, imgj, dtype, fine_n);
                    wide_axpy(qc_neg(hij), corri, corrj, dtype, fine_n);
                }
                if (fallback) break;
                {
                    double qnorm = wide_norm(imgj, dtype, fine_n);
                    if (!isfinite(qnorm)) { fallback = 1; break; }
                    if (qnorm <= floor) break;
                    ml_vscale(imgj, qc_make(1.0 / qnorm, 0.0), dtype, fine_n);
                    ml_vscale(corrj, qc_make(1.0 / qnorm, 0.0), dtype, fine_n);
                }
                ++q;
            }
            if (q == 0) fallback = 1;
            if (fallback) break;
            for (i = 0; i < q; ++i) {
                void *imgi = image_base + (size_t)i * fine_bytes;
                rhs_g[i] = wide_dot(imgi, r, dtype, fine_n);
                for (j = 0; j < q; ++j) {
                    void *imgj = image_base + (size_t)j * fine_bytes;
                    gram[i * q + j] = wide_dot(imgi, imgj, dtype, fine_n);
                }
            }
            sk = q;
            while (sk > 0) {
                int got;
                for (i = 0; i < sk; ++i) {
                    subrhs[i] = rhs_g[i];
                    for (j = 0; j < sk; ++j)
                        submat[i * sk + j] = gram[i * q + j];
                }
                got = ml_gram_solve(submat, subrhs, alpha, sk);
                if (got) break;
                --sk;
            }
            if (sk == 0) { fallback = 1; break; }
            for (i = 0; i < sk; ++i) {
                void *corri = corr_base + (size_t)i * fine_bytes;
                wide_axpy(alpha[i], corri, x, dtype, fine_n);
            }
            status = ml_fine_apply(&fop, w, x, tmp0, tmp1);
            if (status != QSW_STATUS_OK) goto gcr_done;
            wide_copy(prep, r, dtype, fine_n);
            wide_axpy(qc_make(-1.0, 0.0), w, r, dtype, fine_n);
            residual = wide_norm(r, dtype, fine_n);
            total += m;
            if (!isfinite(residual)) { fallback = 1; break; }
        }
        if (fallback) {
            free(gram); free(rhs_g); free(alpha); free(submat); free(subrhs);
            free(mem);
            return ml_solve_odd_generic(
                full_out, full_rhs, gauge, clover_ee, clover_oo,
                clover_ee_inv, clover_oo_inv, set_ptrs, b_in, a,
                iterations_out, 1);
        }
        if (iterations_out != 0) *iterations_out = total;
        if (!isfinite(residual) || (bnorm > 0.0 && residual > target)) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n Legacy-MG CA-GCR did not "
                    "converge: its=%d fres=%.6e tol=%.3e max_iter=%d\n",
                    total, residual, a->tol, max_iter);
            status = QSW_STATUS_INTERNAL;
            goto gcr_done;
        }
        status = strict_fine_reconstruct_raw(
            &b, (void *)(intptr_t)full_out,
            (const void *)(intptr_t)full_rhs, x,
            (const void *)(intptr_t)clover_ee_inv,
            (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
            fine_bytes);
gcr_done:
        free(gram); free(rhs_g); free(alpha); free(submat); free(subrhs);
        free(mem);
        return status;
    }
}


/* Build null vectors for a generic coarse transition (levels>=3) using
 * inverse iteration with the parent 33-point coarse operator and the native
 * block-local CGS2 orthogonalizer.  Output flat layout
 * [E][e][Xf][Yf][Zf][Tf] matches both the native transfer kernel and the
 * blocked HDF5 cache layout. */
QSW_API int applyMultigridBuildTransitionNullVectorsQsw(
    long long blocked_out, long long sitting, long long hop_nn,
    long long hop_diag, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc,
    int nv_iters, unsigned long long seed, double nv_tol)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b, cb;
    int status, dtype, round, col, max_iter = 200;
    int64_t parent_n, col_bytes;
    size_t csize, bytes;
    void *flat = 0, *col_in = 0, *col_out = 0;
    int dims[4];
    if (blocked_out == 0 || sitting == 0 || hop_nn == 0 || p == 0 ||
        s == 0 || E <= 0 || e <= 0 ||
        Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
        nv_iters < 0 || !(nv_tol > 0.0) || !isfinite(nv_tol))
        return QSW_STATUS_INVALID;
    {
        uint64_t need = (uint64_t)e * (uint64_t)Tf * (uint64_t)Xf *
                        (uint64_t)Yf * (uint64_t)Zf;
        if (need > (uint64_t)SIZE_MAX / 4u ||
            (uint64_t)E * (uint64_t)e > (uint64_t)SIZE_MAX / 8u)
            return QSW_STATUS_MEMORY;
    }
    status = resolve_mg_state(p, s, &b);
    if (status != QSW_STATUS_OK) return status;
    dtype = b.dtype;
    csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    parent_n = (int64_t)e * Xf * Yf * Zf * Tf;
    col_bytes = parent_n * (int64_t)csize;
    if (parent_n <= 0 || col_bytes <= 0 ||
        (uint64_t)E > (uint64_t)SIZE_MAX / (uint64_t)col_bytes)
        return QSW_STATUS_MEMORY;
    bytes = (size_t)col_bytes;
    flat = malloc((size_t)E * bytes);
    col_in = malloc(bytes);
    col_out = malloc(bytes);
    if (flat == 0 || col_in == 0 || col_out == 0) {
        free(flat); free(col_in); free(col_out);
        return QSW_STATUS_MEMORY;
    }
    cb = b;
    cb.dtype = dtype;
    cb.dims[0] = Xf; cb.dims[1] = Yf;
    cb.dims[2] = Zf; cb.dims[3] = Tf;
    dims[0] = Xf; dims[1] = Yf; dims[2] = Zf; dims[3] = Tf;
    if (p[QSW_MAX_ITER] > 0) max_iter = p[QSW_MAX_ITER];
    /* Deterministic complex Gaussian initial columns. */
    for (col = 0; col < E; ++col) {
        uint64_t state = seed ^ (uint64_t)(0x9e3779b97f4a7c15ULL *
                                           (uint64_t)(col + 1));
        int64_t k;
        if (state == 0) state = UINT64_C(88172645463325252);
        for (k = 0; k < parent_n; ++k)
            wide_vecc_set((char *)flat + (size_t)col * bytes, dtype, k,
                          nv_gauss(&state));
    }
    for (round = 0; round < nv_iters; ++round) {
        void *dest = (round + 1 < nv_iters) ? flat
                                            : (void *)(intptr_t)blocked_out;
        for (col = 0; col < E; ++col) {
            int it = 0;
            memcpy(col_in, (char *)flat + (size_t)col * bytes, bytes);
            status = ml_coarse_bicgstab(
                &cb, dtype, e, dims,
                (const void *)(intptr_t)sitting,
                (const void *)(intptr_t)hop_nn,
                (const void *)(intptr_t)hop_diag,
                col_out, col_in, max_iter, nv_tol, &it);
            if (status != QSW_STATUS_OK) goto done;
            memcpy((char *)flat + (size_t)col * bytes, col_out, bytes);
        }
        status = applyMultigridLocalOrthogonalizeQsw(
            (long long)(intptr_t)flat, (long long)(intptr_t)dest,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, dtype);
        if (status != QSW_STATUS_OK) goto done;
    }
    if (nv_iters == 0)
        status = applyMultigridLocalOrthogonalizeQsw(
            (long long)(intptr_t)flat, blocked_out,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, dtype);
done:
    free(flat); free(col_in); free(col_out);
    return status;
}

static int legacy_mg_full_true_residual(
    const QswBase *b, const int32_t *p, const int64_t *s,
    long long gauge, long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long full_out, long long full_rhs,
    double *rnorm_out, double *rel_out)
{
    int64_t nvec = b->half_sites * 12;
    int64_t total = 2 * nvec;
    size_t csize = (b->dtype == QSW_LAT_C128) ? 16u : 8u;
    size_t bytes;
    void *chk = 0, *res = 0;
    qsw_acc br, rr;
    double bnorm, rnorm, rel;
    int status;
    if (nvec <= 0 || (uint64_t)total > (uint64_t)SIZE_MAX / csize)
        return QSW_STATUS_INVALID;
    bytes = (size_t)total * csize;
    chk = malloc(bytes);
    res = malloc(bytes);
    if (chk == 0 || res == 0) {
        free(chk); free(res);
        return QSW_STATUS_MEMORY;
    }
    status = applyCloverDiracQsw(
        (long long)(intptr_t)chk, full_out, gauge, clover_ee, clover_oo,
        clover_ee_inv, clover_oo_inv, (long long)(intptr_t)s,
        (long long)(intptr_t)p);
    if (status == QSW_STATUS_OK)
        status = vec_add_scaled(b->dtype, total, res,
                                (const void *)(intptr_t)full_rhs, chk,
                                qc_make(-1.0, 0.0));
    if (status != QSW_STATUS_OK) {
        free(chk); free(res);
        return status;
    }
    rr = strict_vdot(res, res, b->dtype, total);
    br = strict_vdot((const void *)(intptr_t)full_rhs,
                     (const void *)(intptr_t)full_rhs, b->dtype, total);
    rnorm = rr.re > 0.0 ? sqrt(rr.re) : 0.0;
    bnorm = br.re > 0.0 ? sqrt(br.re) : 0.0;
    rel = rnorm / (bnorm > 1e-300 ? bnorm : 1e-300);
    if (rnorm_out != 0) *rnorm_out = rnorm;
    if (rel_out != 0) *rel_out = rel;
    free(chk); free(res);
    return (isfinite(rnorm) && isfinite(rel)) ? QSW_STATUS_OK
                                              : QSW_STATUS_INTERNAL;
}

static int legacy_mg_solve_full(
    long long fermion_out, long long fermion_in,
    long long gauge, long long clover_ee, long long clover_oo,
    long long clover_ee_inv, long long clover_oo_inv,
    long long set_ptrs, long long params,
    int *iterations_out, double *relative_out)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    QswLegacyMgArgs a;
    int status, iterations = 0, converged = 0;
    double fres = INFINITY, rnorm = INFINITY, rel = INFINITY, bnorm;
    unsigned long long allocated = 0;
    qsw_acc br;
    double floor, accept_tol, limit;
    if (p == 0 || s == 0 || fermion_out == 0 || fermion_in == 0 ||
        gauge == 0 || clover_ee == 0 || clover_oo == 0 ||
        clover_ee_inv == 0 || clover_oo_inv == 0)
        return QSW_STATUS_INVALID;
    status = legacy_mg_prepare(p, s, &b, &a);
    if (status != QSW_STATUS_OK) return status;
    if ((a.nu_pre < 0) || (a.nu_post < 0) || a.coarse_max_iter < 0)
        return QSW_STATUS_INVALID;
    b.gauge = (const void *)(intptr_t)gauge;
    {
        int fast_default = (a.num_levels == 2 && a.outer_kind == 0 &&
                            a.smoother_kind == 0);
        if (a.mixed_coarse && !fast_default) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n "
                    "mixed-precision Legacy-MG currently supports the default "
                    "2-level FGMRES+MR path only; CA-GCR/Chebyshev/levels>2 "
                    "mixed combinations are fail-closed\n");
            return QSW_STATUS_UNSUPPORTED;
        }
        if (fast_default) {
            status = applyCloverWideMgFgmresQsw(
                fermion_out, fermion_in, gauge, clover_ee, clover_oo,
                clover_ee_inv, clover_oo_inv,
                s[QSW_SET_PTRS_COARSE_BASE + 0],
                s[QSW_SET_PTRS_COARSE_BASE + 3],
                s[QSW_SET_PTRS_COARSE_BASE + 1],
                s[QSW_SET_PTRS_COARSE_BASE + 2],
                set_ptrs, (long long)(intptr_t)a.p,
                a.E, 12, a.Xf, a.Yf, a.Zf, a.Tf, a.Xc, a.Yc, a.Zc, a.Tc,
                a.restart, a.max_iter, a.tol, a.nu_pre, a.nu_post,
                a.coarse_max_iter, a.coarse_tol,
                &iterations, &converged, &fres, &allocated);
            if (status != QSW_STATUS_OK) return status;
            if (!converged || !isfinite(fres)) {
                fprintf(stderr,
                        "PYQSW::CLOVER_MULTIGRID:\n "
                        "Legacy-MG FGMRES did not converge: its=%d fres=%.6e "
                        "tol=%.3e max_iter=%d\n",
                        iterations, fres, a.tol, a.max_iter);
                return QSW_STATUS_INTERNAL;
            }
        } else {
            status = ml_solve_odd_generic(
                fermion_out, fermion_in, gauge, clover_ee, clover_oo,
                clover_ee_inv, clover_oo_inv, set_ptrs, &b, &a,
                &iterations, 0);
            if (status != QSW_STATUS_OK) return status;
            converged = 1;
            fres = 0.0;
        }
    }
    status = legacy_mg_full_true_residual(
        &b, a.p, s, gauge, clover_ee, clover_oo, clover_ee_inv,
        clover_oo_inv, fermion_out, fermion_in, &rnorm, &rel);
    if (status != QSW_STATUS_OK) return status;
    br = strict_vdot((const void *)(intptr_t)fermion_in,
                     (const void *)(intptr_t)fermion_in,
                     b.dtype, 2 * b.half_sites * 12);
    bnorm = br.re > 0.0 ? sqrt(br.re) : 0.0;
    floor = (b.dtype == QSW_LAT_C64) ? 2048.0 * FLT_EPSILON
                                     : 128.0 * DBL_EPSILON;
    accept_tol = a.tol > floor ? a.tol : floor;
    limit = accept_tol * (bnorm > 1.0 ? bnorm : 1.0);
    if (!isfinite(rnorm) || rnorm > limit) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "true residual %.6e exceeds tolerance %.6e "
                "(relative %.6e)\n", rnorm, limit, rel);
        return QSW_STATUS_INTERNAL;
    }
    g_iterations[a.slot] = iterations;
    if (iterations_out != 0) *iterations_out = iterations;
    if (relative_out != 0) *relative_out = rel;
    return QSW_STATUS_OK;
}

static int legacy_mg_vcycle_odd(const QswCloverMgEntry *e,
                                const int32_t *p, const int64_t *s,
                                long long fermion_out, long long fermion_in)
{
    QswBase b;
    QswLegacyMgArgs a;
    int64_t fine_n, coarse_n;
    size_t csize, fine_bytes, coarse_bytes;
    void *mem = 0;
    char *x = 0, *r = 0, *tmp0 = 0, *tmp1 = 0, *v = 0, *w = 0;
    char *crhs = 0, *cout = 0;
    int status;
    (void)e;
    if (p == 0 || s == 0 || fermion_out == 0 || fermion_in == 0 ||
        clover_mg_mode_valid(p) == 0)
        return QSW_STATUS_INVALID;
    if (e == 0 || e->dtype != p[QSW_DATA_TYPE]) return QSW_STATUS_INVALID;
    if (p[QSW_MG_NUM_LEVEL] <= 1) {
        int mu_only;
        if (p[QSW_MG_NUM_LEVEL] < 1) return QSW_STATUS_INVALID;
        if (resolve_clover_state(p, s, &b, 0) != QSW_STATUS_OK)
            return QSW_STATUS_INVALID;
        b.gauge = e->gauge;
        fine_n = (int64_t)b.half_sites * 12;
        csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
        if (fine_n <= 0 || (uint64_t)fine_n > (uint64_t)SIZE_MAX / csize)
            return QSW_STATUS_INVALID;
        fine_bytes = (size_t)fine_n * csize;
        if (p[QSW_MG_USE_OUTER_MODE] == 0) mu_only = 20;
        else {
            mu_only = (p[QSW_MG_USE_OUTER_MODE] >> 16) & 0xFF;
            mu_only = mu_only > 0 ? mu_only - 1 : 0;
        }
        if (mu_only <= 0) {
            memcpy((void *)(intptr_t)fermion_out,
                   (const void *)(intptr_t)fermion_in, fine_bytes);
            return QSW_STATUS_OK;
        }
        mem = malloc(fine_bytes * 5u);
        if (mem == 0) return QSW_STATUS_MEMORY;
        x = (char *)mem;
        r = x + fine_bytes;
        tmp0 = r + fine_bytes;
        tmp1 = tmp0 + fine_bytes;
        v = tmp1 + fine_bytes;
        memset(x, 0, fine_bytes);
        memcpy(r, (const void *)(intptr_t)fermion_in, fine_bytes);
        status = wide_mg_smooth_raw(
            &b, x, r, e->clover_oo, e->clover_ee_inv, 0, 0, 0, 1,
            mu_only, tmp0, tmp1, v, fine_n, fine_bytes);
        if (status == QSW_STATUS_OK)
            memcpy((void *)(intptr_t)fermion_out, x, fine_bytes);
        free(mem);
        return status;
    }
    if (p[QSW_MG_NUM_LEVEL] > 5) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "persistent Legacy-MG V-cycle supports levels 2..5 (got %d)\n",
                p[QSW_MG_NUM_LEVEL]);
        return QSW_STATUS_UNSUPPORTED;
    }
    status = legacy_mg_prepare(p, s, &b, &a);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = e->gauge;
    if (a.num_levels > 2 || a.outer_kind != 0 || a.smoother_kind != 0) {
        QswMgMlCtx c;
        QswMgFineOp fop;
        int64_t fine_n2 = (int64_t)12 * b.half_sites;
        size_t csize2 = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
        if (a.mixed_coarse) {
            fprintf(stderr,
                    "PYQSW::CLOVER_MULTIGRID:\n mixed coarse preconditioner "
                    "supports the default 2-level FGMRES+MR path only\n");
            return QSW_STATUS_UNSUPPORTED;
        }
        if (fine_n2 <= 0 || (uint64_t)fine_n2 > (uint64_t)SIZE_MAX / csize2)
            return QSW_STATUS_MEMORY;
        status = ml_ctx_build(&b, a.p, s, a.coarse_tol, a.coarse_max_iter, &c);
        if (status != QSW_STATUS_OK) return status;
        fop.b = &b;
        fop.parity = 1;
        fop.clover_target = e->clover_oo;
        fop.inv_other = e->clover_ee_inv;
        fop.sm_clover_target = 0;
        fop.sm_inv_other = 0;
        fop.sm_inv_target = 0;
        fop.n = fine_n2;
        fop.bytes = (size_t)fine_n2 * csize2;
        return ml_vcycle(&c, &fop, 0, (void *)(intptr_t)fermion_out,
                         (const void *)(intptr_t)fermion_in,
                         a.nu_pre, a.nu_post, a.smoother_kind);
    }
    fine_n = (int64_t)12 * b.half_sites;
    coarse_n = (int64_t)a.E * a.Xc * a.Yc * a.Zc * a.Tc;
    if (a.mixed_coarse) {
        QswBase b64;
        int32_t p64[QSW_PARAMS_SIZE];
        void *sm_ee = 0, *sm_oo = 0, *sm_eei = 0, *sm_ooi = 0;
        void *g64 = 0, *tgc = 0;
        size_t tgc_bytes = 0;
        const void *saved_tgc, *saved_owner;
        int tgc_set = 0;
        size_t c64_fine, c64_coarse;
        char *mem64 = 0;
        char *in64, *x64, *r64, *w64, *tmp64a, *tmp64b, *v64;
        char *crhs64, *cout64;
        if (b.dtype != QSW_LAT_C128 || fine_n <= 0 || coarse_n <= 0 ||
            (uint64_t)fine_n > (uint64_t)SIZE_MAX / (7u * 8u) ||
            (uint64_t)coarse_n > (uint64_t)SIZE_MAX / (2u * 8u))
            return QSW_STATUS_INVALID;
        status = legacy_mg_mix64_assets(
            &b, e->gauge, e->clover_ee, e->clover_oo,
            e->clover_ee_inv, e->clover_oo_inv,
            &sm_ee, &sm_oo, &sm_eei, &sm_ooi, &g64, &tgc, &tgc_bytes);
        if (status != QSW_STATUS_OK) return status;
        b64 = b;
        b64.dtype = QSW_LAT_C64;
        b64.gauge = g64;
        memcpy(p64, a.p, sizeof(p64));
        p64[QSW_DATA_TYPE] = QSW_LAT_C64;
        p64[QSW_SET_PLAN] = 1;
        p64[QSW_USE_INITIAL_GUESS] = 0;
        c64_fine = (size_t)fine_n * 8u;
        c64_coarse = (size_t)coarse_n * 8u;
        mem64 = (char *)malloc(c64_fine * 7u + c64_coarse * 2u);
        if (mem64 == 0) return QSW_STATUS_MEMORY;
        in64 = mem64;
        x64 = in64 + c64_fine;
        r64 = x64 + c64_fine;
        w64 = r64 + c64_fine;
        tmp64a = w64 + c64_fine;
        tmp64b = tmp64a + c64_fine;
        v64 = tmp64b + c64_fine;
        crhs64 = v64 + c64_fine;
        cout64 = crhs64 + c64_coarse;
        if (tgc != 0 && b.grid[3] > 1) {
            saved_tgc = g_time_gauge_cache;
            saved_owner = g_time_gauge_owner;
            g_time_gauge_cache = (const void *)tgc;
            g_time_gauge_owner = g64;
            tgc_set = 1;
        }
        mixed_cast_c128_to_c64((const void *)(intptr_t)fermion_in,
                               in64, (size_t)fine_n);
        memset(x64, 0, c64_fine);
        memcpy(r64, in64, c64_fine);
        if (a.nu_pre > 0) {
            status = wide_mg_smooth_raw(
                &b64, x64, r64, 0, 0, sm_oo, sm_eei, sm_ooi, 1,
                a.nu_pre, tmp64a, tmp64b, v64, fine_n, c64_fine);
            if (status != QSW_STATUS_OK) goto mix_done;
        }
        status = spawn_mg_transfer(
            &b64, 0, a.E, a.Xc, a.Yc, a.Zc, a.Tc,
            (const void *)(intptr_t)s[QSW_SET_PTRS_COARSE_BASE + 0],
            r64, 0, crhs64, 0);
        if (status != QSW_STATUS_OK) goto mix_done;
        memset(cout64, 0, c64_coarse);
        (void)applyMultigridACoarseSolveQsw(
            (long long)(intptr_t)cout64, (long long)(intptr_t)crhs64,
            s[QSW_SET_PTRS_COARSE_BASE + 3],
            s[QSW_SET_PTRS_COARSE_BASE + 1],
            s[QSW_SET_PTRS_COARSE_BASE + 2], (long long)(intptr_t)s,
            (long long)(intptr_t)p64, a.coarse_max_iter, a.coarse_tol);
        status = spawn_mg_transfer(
            &b64, 1, a.E, a.Xc, a.Yc, a.Zc, a.Tc,
            (const void *)(intptr_t)s[QSW_SET_PTRS_COARSE_BASE + 0],
            0, cout64, 0, w64);
        if (status != QSW_STATUS_OK) goto mix_done;
        status = vec_add_scaled(QSW_LAT_C64, fine_n, x64, x64, w64,
                                qc_make(1.0, 0.0));
        if (status != QSW_STATUS_OK) goto mix_done;
        if (a.nu_post > 0) {
            status = wide_mg_schur_raw(
                &b64, w64, x64, 0, 0, sm_oo, sm_eei, sm_ooi, 1,
                tmp64a, tmp64b, c64_fine);
            if (status != QSW_STATUS_OK) goto mix_done;
            status = vec_copy(QSW_LAT_C64, fine_n, r64, in64);
            if (status != QSW_STATUS_OK) goto mix_done;
            status = vec_add_scaled(QSW_LAT_C64, fine_n, r64, r64, w64,
                                    qc_make(-1.0, 0.0));
            if (status != QSW_STATUS_OK) goto mix_done;
            status = wide_mg_smooth_raw(
                &b64, x64, r64, 0, 0, sm_oo, sm_eei, sm_ooi, 1,
                a.nu_post, tmp64a, tmp64b, v64, fine_n, c64_fine);
            if (status != QSW_STATUS_OK) goto mix_done;
        }
        cast_c64_to_c128(x64, (void *)(intptr_t)fermion_out, fine_n);
        status = QSW_STATUS_OK;
mix_done:
        if (tgc_set) {
            g_time_gauge_cache = saved_tgc;
            g_time_gauge_owner = saved_owner;
        }
        free(mem64);
        return status;
    }
    csize = (b.dtype == QSW_LAT_C128) ? 16u : 8u;
    if (fine_n <= 0 || coarse_n <= 0 ||
        (uint64_t)fine_n > (uint64_t)SIZE_MAX / (6u * csize) ||
        (uint64_t)coarse_n > (uint64_t)SIZE_MAX / (2u * csize))
        return QSW_STATUS_MEMORY;
    fine_bytes = (size_t)fine_n * csize;
    coarse_bytes = (size_t)coarse_n * csize;
    mem = malloc(fine_bytes * 6u + coarse_bytes * 2u);
    if (mem == 0) return QSW_STATUS_MEMORY;
    x = (char *)mem;
    r = x + fine_bytes;
    tmp0 = r + fine_bytes;
    tmp1 = tmp0 + fine_bytes;
    v = tmp1 + fine_bytes;
    w = v + fine_bytes;
    crhs = w + fine_bytes;
    cout = crhs + coarse_bytes;
    memset(x, 0, fine_bytes);
    memcpy(r, (const void *)(intptr_t)fermion_in, fine_bytes);
    if (a.nu_pre > 0) {
        status = wide_mg_smooth_raw(
            &b, x, r, e->clover_oo, e->clover_ee_inv, 0, 0, 0, 1,
            a.nu_pre, tmp0, tmp1, v, fine_n, fine_bytes);
        if (status != QSW_STATUS_OK) goto done;
    }
    status = spawn_mg_transfer(
        &b, 0, a.E, a.Xc, a.Yc, a.Zc, a.Tc,
        (const void *)(intptr_t)s[QSW_SET_PTRS_COARSE_BASE + 0],
        r, 0, crhs, 0);
    if (status != QSW_STATUS_OK) goto done;
    memset(cout, 0, coarse_bytes);
    (void)applyMultigridACoarseSolveQsw(
        (long long)(intptr_t)cout, (long long)(intptr_t)crhs,
        s[QSW_SET_PTRS_COARSE_BASE + 3], s[QSW_SET_PTRS_COARSE_BASE + 1],
        s[QSW_SET_PTRS_COARSE_BASE + 2], (long long)(intptr_t)s,
        (long long)(intptr_t)a.p, a.coarse_max_iter, a.coarse_tol);
    status = spawn_mg_transfer(
        &b, 1, a.E, a.Xc, a.Yc, a.Zc, a.Tc,
        (const void *)(intptr_t)s[QSW_SET_PTRS_COARSE_BASE + 0],
        0, cout, 0, v);
    if (status != QSW_STATUS_OK) goto done;
    status = vec_add_scaled(b.dtype, fine_n, x, x, v,
                            qc_make(1.0, 0.0));
    if (status != QSW_STATUS_OK) goto done;
    if (a.nu_post > 0) {
        status = wide_mg_schur_raw(
            &b, w, x, e->clover_oo, e->clover_ee_inv, 0, 0, 0, 1,
            tmp0, tmp1, fine_bytes);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_copy(b.dtype, fine_n, r,
                          (const void *)(intptr_t)fermion_in);
        if (status != QSW_STATUS_OK) goto done;
        status = vec_add_scaled(b.dtype, fine_n, r, r, w,
                                qc_make(-1.0, 0.0));
        if (status != QSW_STATUS_OK) goto done;
        status = wide_mg_smooth_raw(
            &b, x, r, e->clover_oo, e->clover_ee_inv, 0, 0, 0, 1,
            a.nu_post, tmp0, tmp1, w, fine_n, fine_bytes);
        if (status != QSW_STATUS_OK) goto done;
    }
    memcpy((void *)(intptr_t)fermion_out, x, fine_bytes);
done:
    free(mem);
    return status;
}

QSW_API int applyCloverMultigridPreconditionerInitQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo, long long clover_ee_inv,
    long long clover_oo_inv, long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    QswCloverMgEntry *e = 0;
    int status, slot, i;
    size_t csize;
    int64_t nvec;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 ||
        fermion_in == 0 || gauge == 0 || clover_ee == 0 ||
        clover_oo == 0 || clover_ee_inv == 0 || clover_oo_inv == 0) {
        return 1;
    }
    if (!clover_mg_mode_valid(p)) return 1;
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return 1;
    slot = slot_index(p);
    if (slot < 0) return 1;
    e = clover_mg_find(s, p);
    if (e == 0) {
        for (i = 0; i < QSW_CLOVER_MG_SLOTS; ++i) {
            if (!g_clover_mg[i].used) {
                e = &g_clover_mg[i];
                break;
            }
        }
    }
    if (e == 0) return 2;
    if (e->used) {
        free(e->full_rhs);
        free(e->full_sol);
    }
    memset(e, 0, sizeof(*e));
    csize = (b.dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    nvec = b.half_sites * 12;
    if (nvec <= 0 || (uint64_t)nvec > (uint64_t)SIZE_MAX / 2u / csize) {
        return 2;
    }
    e->half_bytes = (size_t)nvec * csize;
    e->full_bytes = 2u * e->half_bytes;
    e->full_rhs = malloc(e->full_bytes);
    e->full_sol = malloc(e->full_bytes);
    if (e->full_rhs == 0 || e->full_sol == 0) {
        free(e->full_rhs);
        free(e->full_sol);
        memset(e, 0, sizeof(*e));
        return 2;
    }
    e->used = 1;
    e->set_ptrs = s;
    e->set_index = slot;
    e->dtype = b.dtype;
    e->num_levels = p[QSW_MG_NUM_LEVEL];
    e->gauge = (const void *)(intptr_t)gauge;
    e->clover_ee = (const void *)(intptr_t)clover_ee;
    e->clover_oo = (const void *)(intptr_t)clover_oo;
    e->clover_ee_inv = (const void *)(intptr_t)clover_ee_inv;
    e->clover_oo_inv = (const void *)(intptr_t)clover_oo_inv;
    return 0;
}

QSW_API int applyCloverMultigridPreconditionerQsw(
    long long fermion_out, long long fermion_in, long long set_ptrs,
    long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswCloverMgEntry *e;
    int status;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 || fermion_in == 0)
        return 1;
    if (!clover_mg_mode_valid(p)) return 1;
    e = clover_mg_find(s, p);
    if (e == 0) return 2;
    if (p[QSW_DATA_TYPE] != e->dtype) return 1;
    status = legacy_mg_vcycle_odd(e, p, s, fermion_out, fermion_in);
    if (status == QSW_STATUS_OK) return 0;
    return status == QSW_STATUS_MEMORY ? 2 : 1;
}

QSW_API int applyCloverMultigridGroupSolveQsw(
    long long fermion_out, long long fermion_in, long long set_ptrs,
    long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswCloverMgEntry *e;
    int status;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 || fermion_in == 0)
        return 1;
    if (!clover_mg_mode_valid(p)) return 1;
    e = clover_mg_find(s, p);
    if (e == 0) return 2;
    if (p[QSW_DATA_TYPE] != e->dtype) return 1;
    if (p[QSW_MG_NUM_LEVEL] <= 1) {
        status = applyCloverBistabCgQsw(
            fermion_out, fermion_in, (long long)(intptr_t)e->gauge,
            (long long)(intptr_t)e->clover_ee,
            (long long)(intptr_t)e->clover_oo,
            (long long)(intptr_t)e->clover_ee_inv,
            (long long)(intptr_t)e->clover_oo_inv, set_ptrs, params);
        return status == QSW_STATUS_OK ? 0
             : (status == QSW_STATUS_MEMORY ? 2 : 1);
    }
    status = legacy_mg_solve_full(
        fermion_out, fermion_in, (long long)(intptr_t)e->gauge,
        (long long)(intptr_t)e->clover_ee,
        (long long)(intptr_t)e->clover_oo,
        (long long)(intptr_t)e->clover_ee_inv,
        (long long)(intptr_t)e->clover_oo_inv,
        set_ptrs, params, 0, 0);
    return status == QSW_STATUS_OK ? 0
         : (status == QSW_STATUS_MEMORY ? 2 : 1);
}

QSW_API int applyCloverMultigridMultiRhsQsw(
    long long fermion_out_batch, long long fermion_in_batch,
    long long iterations_out, long long relative_out,
    long long set_ptrs, long long params, int n_rhs, int rhs_tile)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswCloverMgEntry *e;
    int status;
    if (params == 0 || set_ptrs == 0 || fermion_out_batch == 0 ||
        fermion_in_batch == 0 || iterations_out == 0 || relative_out == 0 ||
        n_rhs <= 0) {
        return 1;
    }
    if (!clover_mg_mode_valid(p)) return 1;
    e = clover_mg_find(s, p);
    if (e == 0) return 2;
    if (p[QSW_DATA_TYPE] != QSW_LAT_C128) return 3;
    if (e->dtype != QSW_LAT_C128) return 3;
    if (p[QSW_MG_NUM_LEVEL] <= 1) {
        status = applyCloverBistabCgMultiRhsQsw(
            fermion_out_batch, fermion_in_batch, iterations_out, relative_out,
            (long long)(intptr_t)e->gauge,
            (long long)(intptr_t)e->clover_ee,
            (long long)(intptr_t)e->clover_oo,
            (long long)(intptr_t)e->clover_ee_inv,
            (long long)(intptr_t)e->clover_oo_inv, set_ptrs, params,
            n_rhs, rhs_tile);
        return status == 0 ? 0 : (status == QSW_STATUS_MEMORY ? 2 : 1);
    }
    {
        QswBase b;
        QswLegacyMgArgs a;
        int r, max_it = 0, *itp = (int *)(intptr_t)iterations_out;
        double *relp = (double *)(intptr_t)relative_out;
        const char *in_base = (const char *)(intptr_t)fermion_in_batch;
        char *out_base = (char *)(intptr_t)fermion_out_batch;
        size_t half_bytes = e->half_bytes;
        size_t full_bytes;
        status = legacy_mg_prepare(p, s, &b, &a);
        if (status != QSW_STATUS_OK)
            return status == QSW_STATUS_MEMORY ? 2 : 1;
        if (half_bytes == 0 || half_bytes > SIZE_MAX / 2u)
            return 2;
        full_bytes = 2u * half_bytes;
        if ((uint64_t)n_rhs > (uint64_t)SIZE_MAX / full_bytes) return 2;
        if (a.mixed_coarse) {
            int its[16], conv[16];
            if (a.num_levels != 2 || a.outer_kind != 0 ||
                a.smoother_kind != 0) {
                fprintf(stderr,
                        "PYQSW::CLOVER_MULTIGRID:\n mixed multi-RHS batch "
                        "supports the default 2-level FGMRES+MR path only\n");
                return QSW_STATUS_UNSUPPORTED;
            }
            double fres[16], rel[16];
            unsigned long long alloc = 0;
            char *rhs_batch, *out_batch;
            int i, r0, tile = (rhs_tile > 0 && rhs_tile < n_rhs) ?
                              rhs_tile : n_rhs;
            size_t max_b;
            if (tile > 16) tile = 16;
            if (tile < 1) tile = 1;
            max_b = (size_t)(n_rhs < tile ? n_rhs : tile);
            if (max_b > SIZE_MAX / full_bytes) return 2;
            rhs_batch = (char *)malloc(max_b * full_bytes);
            out_batch = (char *)malloc(max_b * full_bytes);
            if (rhs_batch == 0 || out_batch == 0) {
                free(rhs_batch); free(out_batch);
                return 2;
            }
            b.gauge = e->gauge;
            /* Legacy batch layout is planar [parity][n_rhs][vec]; the fused
             * wide-MG batch kernel uses contiguous [B][2][vec].  Process
             * arbitrary n_rhs in tiles of at most tile (<=16) RHS, packing and
             * unpacking only the current tile; a single packed inverse/asset
             * cache is reused across tiles and each RHS keeps fail-closed
             * per-tile FGMRES convergence plus global true-residual checks. */
            for (r0 = 0; r0 < n_rhs; r0 += tile) {
                int B = n_rhs - r0 < tile ? n_rhs - r0 : tile;
                for (i = 0; i < B; ++i) {
                    int rg = r0 + i;
                    char *dst = rhs_batch + (size_t)i * full_bytes;
                    memcpy(dst, in_base + (size_t)rg * half_bytes, half_bytes);
                    memcpy(dst + half_bytes,
                           in_base + (size_t)(n_rhs + rg) * half_bytes,
                           half_bytes);
                    its[i] = 0; conv[i] = 0; fres[i] = INFINITY; rel[i] = 0.0;
                }
                status = applyCloverWideMgFgmresBatchQsw(
                    (long long)(intptr_t)out_batch,
                    (long long)(intptr_t)rhs_batch,
                    (long long)(intptr_t)e->gauge,
                    (long long)(intptr_t)e->clover_ee,
                    (long long)(intptr_t)e->clover_oo,
                    (long long)(intptr_t)e->clover_ee_inv,
                    (long long)(intptr_t)e->clover_oo_inv,
                    s[QSW_SET_PTRS_COARSE_BASE + 0],
                    s[QSW_SET_PTRS_COARSE_BASE + 3],
                    s[QSW_SET_PTRS_COARSE_BASE + 1],
                    s[QSW_SET_PTRS_COARSE_BASE + 2],
                    set_ptrs, (long long)(intptr_t)a.p,
                    a.E, 12, a.Xf, a.Yf, a.Zf, a.Tf, a.Xc, a.Yc, a.Zc,
                    a.Tc, a.restart, a.max_iter, a.tol, a.nu_pre, a.nu_post,
                    a.coarse_max_iter, a.coarse_tol, B,
                    its, conv, fres, &alloc);
                if (status != QSW_STATUS_OK) {
                    free(rhs_batch); free(out_batch);
                    return status == QSW_STATUS_MEMORY ? 2 : 1;
                }
                for (i = 0; i < B; ++i) {
                    int rg = r0 + i;
                    double rnorm = INFINITY, rel_i = INFINITY;
                    const char *out_i = out_batch + (size_t)i * full_bytes;
                    const char *in_i = rhs_batch + (size_t)i * full_bytes;
                    if (!conv[i] || !isfinite(fres[i])) {
                        fprintf(stderr,
                                "PYQSW::CLOVER_MULTIGRID:\n "
                                "multi-RHS Legacy-MG FGMRES rhs=%d did not "
                                "converge its=%d fres=%.6e\n",
                                rg, its[i], fres[i]);
                        free(rhs_batch); free(out_batch);
                        return 1;
                    }
                    status = legacy_mg_full_true_residual(
                        &b, a.p, s, (long long)(intptr_t)e->gauge,
                        (long long)(intptr_t)e->clover_ee,
                        (long long)(intptr_t)e->clover_oo,
                        (long long)(intptr_t)e->clover_ee_inv,
                        (long long)(intptr_t)e->clover_oo_inv,
                        (long long)(intptr_t)out_i,
                        (long long)(intptr_t)in_i, &rnorm, &rel_i);
                    if (status != QSW_STATUS_OK) {
                        free(rhs_batch); free(out_batch);
                        return 1;
                    }
                    memcpy(out_base + (size_t)rg * half_bytes, out_i,
                           half_bytes);
                    memcpy(out_base + (size_t)(n_rhs + rg) * half_bytes,
                           out_i + half_bytes, half_bytes);
                    itp[rg] = its[i];
                    relp[rg] = rel_i;
                    if (its[i] > max_it) max_it = its[i];
                }
            }
            free(rhs_batch); free(out_batch);
            g_iterations[a.slot] = max_it;
            return 0;
        }
        {
            char *in_buf = (char *)malloc(full_bytes);
            char *out_buf = (char *)malloc(full_bytes);
            if (in_buf == 0 || out_buf == 0) {
                free(in_buf); free(out_buf);
                return 2;
            }
            for (r = 0; r < n_rhs; ++r) {
                int it = 0;
                double rel_r = 0.0;
                memcpy(in_buf, in_base + (size_t)r * half_bytes, half_bytes);
                memcpy(in_buf + half_bytes,
                       in_base + (size_t)(n_rhs + r) * half_bytes, half_bytes);
                status = legacy_mg_solve_full(
                    (long long)(intptr_t)out_buf,
                    (long long)(intptr_t)in_buf,
                    (long long)(intptr_t)e->gauge,
                    (long long)(intptr_t)e->clover_ee,
                    (long long)(intptr_t)e->clover_oo,
                    (long long)(intptr_t)e->clover_ee_inv,
                    (long long)(intptr_t)e->clover_oo_inv,
                    set_ptrs, params, &it, &rel_r);
                if (status != QSW_STATUS_OK) {
                    free(in_buf); free(out_buf);
                    return status == QSW_STATUS_MEMORY ? 2 : 1;
                }
                memcpy(out_base + (size_t)r * half_bytes, out_buf, half_bytes);
                memcpy(out_base + (size_t)(n_rhs + r) * half_bytes,
                       out_buf + half_bytes, half_bytes);
                itp[r] = it;
                relp[r] = rel_r;
                if (it > max_it) max_it = it;
            }
            free(in_buf); free(out_buf);
        }
        g_iterations[a.slot] = max_it;
        return 0;
    }
}

QSW_API int applyCloverMultigridPreconditionerEndQsw(long long set_ptrs,
                                                     long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswCloverMgEntry *e;
    if (params == 0 || set_ptrs == 0) return 1;
    e = clover_mg_find(s, p);
    if (e == 0) return 0;
    free(e->full_rhs);
    free(e->full_sol);
    memset(e, 0, sizeof(*e));
    return 0;
}

QSW_API int applyCloverMultigridQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo, long long clover_ee_inv,
    long long clover_oo_inv, long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    if (params == 0 || set_ptrs == 0 || fermion_out == 0 ||
        fermion_in == 0 || gauge == 0 || clover_ee == 0 ||
        clover_oo == 0 || clover_ee_inv == 0 || clover_oo_inv == 0) {
        fprintf(stderr, "PYQSW::CLOVER_MULTIGRID:\n null pointer\n");
        return QSW_STATUS_INVALID;
    }
    if (!clover_mg_mode_valid(p)) {
        fprintf(stderr,
                "PYQSW::CLOVER_MULTIGRID:\n "
                "KUPL legacy MG rejects _MG_USE_OUTER_MODE_ mode bits=%d\n",
                p[QSW_MG_USE_OUTER_MODE]);
        return QSW_STATUS_INVALID;
    }
    if (clover_mg_require_correction_fail(p)) return QSW_STATUS_INVALID;
    if (p[QSW_MG_NUM_LEVEL] <= 1) {
        /* No coarse transition exists for levels=1; this is the upstream
         * fine-only reference solve rather than a coarse-corrected MG run. */
        return applyCloverBistabCgQsw(
            fermion_out, fermion_in, gauge, clover_ee, clover_oo,
            clover_ee_inv, clover_oo_inv, set_ptrs, params);
    }
    return legacy_mg_solve_full(
        fermion_out, fermion_in, gauge, clover_ee, clover_oo,
        clover_ee_inv, clover_oo_inv, set_ptrs, params, 0, 0);
}

static int verify_spawn_coarse_wide(const QswBase *b, int E, int X, int Y,
                                    int Z, int T, const void *sitting,
                                    const void *hop_nn, const void *hop_diag,
                                    const void *in, void *out)
{
    QswMgCoarseWideArgs args;
    int elem;
    if (b == 0 || sitting == 0 || hop_nn == 0 || in == 0 || out == 0 ||
        E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0)
        return QSW_STATUS_INVALID;
    elem = (b->dtype == QSW_LAT_C128) ? 16 : (b->dtype == QSW_LAT_C64) ? 8 : 0;
    if (elem == 0) return QSW_STATUS_INVALID;
    if ((int64_t)(29 * E + 1) * T * elem > QSW_LDM_POOL_BYTES)
        return QSW_STATUS_MEMORY;
    memset(&args, 0, sizeof(args));
    args.dtype = b->dtype;
    args.E = E; args.X = X; args.Y = Y; args.Z = Z; args.T = T;
    args.in = in;
    args.sitting = sitting;
    args.hop_nn = hop_nn;
    args.hop_diag = hop_diag;
    args.out = out;
    args.diag_zero = (hop_diag == 0) ? 1 : 0;
    args.error = 0;
    if (athread_spawn(qsw_mg_coarse_wide_slave, &args) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    if (args.error == 1) return QSW_STATUS_INTERNAL;
    if (args.error == 2) return QSW_STATUS_MEMORY;
    if (b->mpi_mode) {
        QswBase cb = *b;
        void *ext = 0;
        int64_t ext_vol = 0;
        int status;
        cb.dims[0] = X; cb.dims[1] = Y; cb.dims[2] = Z; cb.dims[3] = T;
        status = build_mg_full_halo(&cb, E, in, &ext, &ext_vol);
        if (status == QSW_STATUS_OK)
            status = mg_coarse_wide_mpi_correct(
                &cb, E, hop_nn, hop_diag, in, out, ext, ext_vol);
        free(ext);
        if (status != QSW_STATUS_OK) return status;
    }
    return QSW_STATUS_OK;
}

static void verify_full_to_canonical(const QswBase *b, const void *full,
                                     void *canonical)
{
    const int X = b->dims[0], Y = b->dims[1];
    const int Z = b->dims[2], T = b->dims[3], Ht = T / 2;
    const int dtype = b->dtype;
    const int64_t plane = (int64_t)X * Y * Z * T;
    const int64_t half_sites = b->half_sites;
    int64_t hs;
    int comp;
    for (hs = 0; hs < half_sites; ++hs) {
        int64_t rem = hs;
        int t2 = (int)(rem % Ht);
        rem /= Ht;
        int z = (int)(rem % Z);
        rem /= Z;
        int y = (int)(rem % Y);
        rem /= Y;
        int x = (int)rem;
        int even = (x + y + z) & 1;
        int64_t site = ((int64_t)(x * Y + y) * Z + z) * T;
        for (comp = 0; comp < 12; ++comp) {
            int64_t src = (int64_t)comp * plane + site;
            qsw_acc v0 = wide_vecc_get(full, dtype, src + 2 * t2 + even);
            qsw_acc v1 = wide_vecc_get(full, dtype, src + 2 * t2 + (even ^ 1));
            wide_vecc_set(canonical, dtype, (int64_t)comp * half_sites + hs, v0);
            wide_vecc_set(canonical, dtype,
                          (int64_t)(12 + comp) * half_sites + hs, v1);
        }
    }
}

static void verify_canonical_to_full(const QswBase *b, const void *canonical,
                                     void *full)
{
    const int X = b->dims[0], Y = b->dims[1];
    const int Z = b->dims[2], T = b->dims[3], Ht = T / 2;
    const int dtype = b->dtype;
    const int64_t plane = (int64_t)X * Y * Z * T;
    const int64_t half_sites = b->half_sites;
    int64_t hs;
    int comp;
    for (hs = 0; hs < half_sites; ++hs) {
        int64_t rem = hs;
        int t2 = (int)(rem % Ht);
        rem /= Ht;
        int z = (int)(rem % Z);
        rem /= Z;
        int y = (int)(rem % Y);
        rem /= Y;
        int x = (int)rem;
        int even = (x + y + z) & 1;
        int64_t site = ((int64_t)(x * Y + y) * Z + z) * T;
        for (comp = 0; comp < 12; ++comp) {
            int64_t dst = (int64_t)comp * plane + site;
            qsw_acc v0 = wide_vecc_get(canonical, dtype,
                                       (int64_t)comp * half_sites + hs);
            qsw_acc v1 = wide_vecc_get(canonical, dtype,
                                       (int64_t)(12 + comp) * half_sites + hs);
            wide_vecc_set(full, dtype, dst + 2 * t2 + even, v0);
            wide_vecc_set(full, dtype, dst + 2 * t2 + (even ^ 1), v1);
        }
    }
}

static int verify_fine_full_apply(const QswBase *b, const void *clover_ee,
                                  const void *clover_oo, const void *in_full,
                                  void *out_full, void *canon_in,
                                  void *canon_out, void *half_tmp)
{
    int64_t nvec = b->half_sites * 12;
    size_t csize = (b->dtype == QSW_LAT_C128) ? 16u : 8u;
    size_t bytes = (size_t)nvec * csize;
    int status;
    verify_full_to_canonical(b, in_full, canon_in);
    status = spawn_dslash(b, 0, 0, half_tmp,
                          (const char *)canon_in + bytes);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(b, 1, clover_ee, canon_in, half_tmp,
                                    canon_out, b->kappa);
    if (status == QSW_STATUS_OK)
        status = spawn_dslash(b, 1, 0, half_tmp, canon_in);
    if (status == QSW_STATUS_OK)
        status = spawn_clover_apply(b, 1, clover_oo,
                                    (const char *)canon_in + bytes, half_tmp,
                                    (char *)canon_out + bytes, b->kappa);
    if (status != QSW_STATUS_OK) return status;
    verify_canonical_to_full(b, canon_out, out_full);
    return QSW_STATUS_OK;
}

static void verify_prolong_layer(int dtype, int E, int e, int Xf, int Yf,
                                 int Zf, int Tf, int Xc, int Yc, int Zc,
                                 int Tc, const void *null_vecs,
                                 const void *coarse, void *fine_out)
{
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int64_t fv = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cv = (int64_t)Xc * Yc * Zc * Tc;
    int Ei, ei, xc, dx, yc, dy, zc, dz, tc, dt;
    vec_zero(dtype, (int64_t)e * fv, fine_out);
    for (Ei = 0; Ei < E; ++Ei) {
        for (ei = 0; ei < e; ++ei) {
            int64_t cursor = 0;
            int64_t nbase = ((int64_t)Ei * e + ei) * fv;
            int64_t fbase = (int64_t)ei * fv;
            for (xc = 0; xc < Xc; ++xc)
                for (dx = 0; dx < bx; ++dx) {
                    int x = xc * bx + dx;
                    for (yc = 0; yc < Yc; ++yc)
                        for (dy = 0; dy < by; ++dy) {
                            int y = yc * by + dy;
                            for (zc = 0; zc < Zc; ++zc)
                                for (dz = 0; dz < bz; ++dz) {
                                    int z = zc * bz + dz;
                                    for (tc = 0; tc < Tc; ++tc)
                                        for (dt = 0; dt < bt; ++dt) {
                                            int t = tc * bt + dt;
                                            int64_t fs =
                                                ((int64_t)((x * Yf + y) * Zf + z)) *
                                                Tf + t;
                                            int64_t cs =
                                                ((int64_t)((xc * Yc + yc) * Zc + zc)) *
                                                Tc + tc;
                                            qsw_acc nv = wide_vecc_get(
                                                null_vecs, dtype, nbase + cursor);
                                            qsw_acc cvv = wide_vecc_get(
                                                coarse, dtype,
                                                (int64_t)Ei * cv + cs);
                                            qsw_acc cur = wide_vecc_get(
                                                fine_out, dtype, fbase + fs);
                                            wide_vecc_set(
                                                fine_out, dtype, fbase + fs,
                                                qc_add(cur, qc_mul(nv, cvv)));
                                            ++cursor;
                                        }
                                }
                        }
                }
        }
    }
}

static void verify_restrict_layer(int dtype, int E, int e, int Xf, int Yf,
                                  int Zf, int Tf, int Xc, int Yc, int Zc,
                                  int Tc, const void *null_vecs,
                                  const void *fine_in, void *coarse_out)
{
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int64_t fv = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cv = (int64_t)Xc * Yc * Zc * Tc;
    int Ei, ei, xc, dx, yc, dy, zc, dz, tc, dt;
    vec_zero(dtype, (int64_t)E * cv, coarse_out);
    for (Ei = 0; Ei < E; ++Ei) {
        for (ei = 0; ei < e; ++ei) {
            int64_t cursor = 0;
            int64_t nbase = ((int64_t)Ei * e + ei) * fv;
            int64_t fbase = (int64_t)ei * fv;
            for (xc = 0; xc < Xc; ++xc)
                for (dx = 0; dx < bx; ++dx) {
                    int x = xc * bx + dx;
                    for (yc = 0; yc < Yc; ++yc)
                        for (dy = 0; dy < by; ++dy) {
                            int y = yc * by + dy;
                            for (zc = 0; zc < Zc; ++zc)
                                for (dz = 0; dz < bz; ++dz) {
                                    int z = zc * bz + dz;
                                    for (tc = 0; tc < Tc; ++tc)
                                        for (dt = 0; dt < bt; ++dt) {
                                            int t = tc * bt + dt;
                                            int64_t fs =
                                                ((int64_t)((x * Yf + y) * Zf + z)) *
                                                Tf + t;
                                            int64_t cs =
                                                ((int64_t)((xc * Yc + yc) * Zc + zc)) *
                                                Tc + tc;
                                            qsw_acc nv = wide_vecc_get(
                                                null_vecs, dtype, nbase + cursor);
                                            qsw_acc fv_i = wide_vecc_get(
                                                fine_in, dtype, fbase + fs);
                                            qsw_acc prod = qc_mul(
                                                qc_make(nv.re, -nv.im), fv_i);
                                            int64_t oi = (int64_t)Ei * cv + cs;
                                            qsw_acc cur = wide_vecc_get(
                                                coarse_out, dtype, oi);
                                            wide_vecc_set(coarse_out, dtype, oi,
                                                          qc_add(cur, prod));
                                            ++cursor;
                                        }
                                }
                        }
                }
        }
    }
}

static double verify_diff_norm(const void *a, const void *b, int dtype,
                               int64_t n)
{
    double sum = 0.0;
    int64_t i;
    for (i = 0; i < n; ++i) {
        qsw_acc va = wide_vecc_get(a, dtype, i);
        qsw_acc vb = wide_vecc_get(b, dtype, i);
        double dr = va.re - vb.re, di = va.im - vb.im;
        sum += dr * dr + di * di;
    }
    return sqrt(sum);
}

static double verify_sq_norm(const void *a, int dtype, int64_t n)
{
    double sum = 0.0;
    int64_t i;
    for (i = 0; i < n; ++i) {
        qsw_acc va = wide_vecc_get(a, dtype, i);
        sum += va.re * va.re + va.im * va.im;
    }
    return sqrt(sum);
}

static int verify_galerkin_checks(const QswBase *b, const int32_t *p,
                                  const int64_t *s, const void *clover_ee,
                                  const void *clover_oo)
{
    const int levels = p[QSW_MG_NUM_LEVEL];
    const int dtype = b->dtype;
    const size_t csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    int pd[4], parent;
    int pe = 12;
    pd[0] = p[QSW_LAT_X]; pd[1] = p[QSW_LAT_Y];
    pd[2] = p[QSW_LAT_Z]; pd[3] = p[QSW_LAT_T];
    for (parent = 0; parent + 1 < levels; ++parent) {
        int base = 19 + 8 * parent;
        int cd[4];
        int E, slot, prev;
        int64_t pvol, cvol, psize, cn;
        size_t pbytes, cbytes;
        const void *null_vecs, *hnn_child, *hdg_child, *sit_child;
        void *seed = 0, *back = 0, *gal = 0, *direct = 0;
        void *image = 0, *pimg = 0;
        void *canon_in = 0, *canon_out = 0, *half_tmp = 0;
        int status = 0;
        double proj_err, gal_err, seed_norm, direct_norm;
        int64_t i;
        E = p[base];
        cd[0] = p[base + 1]; cd[1] = p[base + 2];
        cd[2] = p[base + 3]; cd[3] = p[base + 4];
        slot = 30 + 4 * parent;
        null_vecs = (const void *)(intptr_t)s[slot + 0];
        hnn_child = (const void *)(intptr_t)s[slot + 1];
        hdg_child = (const void *)(intptr_t)s[slot + 2];
        sit_child = (const void *)(intptr_t)s[slot + 3];
        pvol = (int64_t)pd[0] * pd[1] * pd[2] * pd[3];
        cvol = (int64_t)cd[0] * cd[1] * cd[2] * cd[3];
        psize = (int64_t)pe * pvol;
        cn = (int64_t)E * cvol;
        if (pvol <= 0 || cvol <= 0 || psize <= 0 || cn <= 0 ||
            (uint64_t)psize > (uint64_t)SIZE_MAX / csize ||
            (uint64_t)cn > (uint64_t)SIZE_MAX / csize) {
            status = 2;
            goto layer_done;
        }
        pbytes = (size_t)psize * csize;
        cbytes = (size_t)cn * csize;
        seed = malloc(cbytes);
        back = malloc(cbytes);
        gal = malloc(cbytes);
        direct = malloc(cbytes);
        image = malloc(pbytes);
        pimg = malloc(pbytes);
        if (seed == 0 || back == 0 || gal == 0 || direct == 0 ||
            image == 0 || pimg == 0) {
            status = 2;
            goto layer_done;
        }
        if (parent == 0) {
            canon_in = malloc(pbytes);
            canon_out = malloc(pbytes);
            half_tmp = malloc(pbytes / 2);
            if (canon_in == 0 || canon_out == 0 || half_tmp == 0) {
                status = 2;
                goto layer_done;
            }
        }
        for (i = 0; i < cn; ++i) {
            double phase = 0.013 * (double)((i * 17 + parent * 31) % 101);
            wide_vecc_set(seed, dtype, i,
                          qc_make(cos(phase), 0.7 * sin(phase)));
        }
        verify_prolong_layer(dtype, E, pe, pd[0], pd[1], pd[2], pd[3],
                             cd[0], cd[1], cd[2], cd[3], null_vecs,
                             seed, image);
        verify_restrict_layer(dtype, E, pe, pd[0], pd[1], pd[2], pd[3],
                              cd[0], cd[1], cd[2], cd[3], null_vecs,
                              image, back);
        seed_norm = verify_sq_norm(seed, dtype, cn);
        proj_err = seed_norm > 0.0
                       ? verify_diff_norm(back, seed, dtype, cn) / seed_norm
                       : 0.0;
        if (parent == 0) {
            status = verify_fine_full_apply(b, clover_ee, clover_oo,
                                            image, pimg, canon_in,
                                            canon_out, half_tmp);
        } else {
            prev = 30 + 4 * (parent - 1);
            status = verify_spawn_coarse_wide(
                b, pe, pd[0], pd[1], pd[2], pd[3],
                (const void *)(intptr_t)s[prev + 3],
                (const void *)(intptr_t)s[prev + 1],
                (const void *)(intptr_t)s[prev + 2], image, pimg);
        }
        if (status != QSW_STATUS_OK) {
            status = 2;
            goto layer_done;
        }
        verify_restrict_layer(dtype, E, pe, pd[0], pd[1], pd[2], pd[3],
                              cd[0], cd[1], cd[2], cd[3], null_vecs,
                              pimg, gal);
        status = verify_spawn_coarse_wide(
            b, E, cd[0], cd[1], cd[2], cd[3], sit_child, hnn_child,
            hdg_child, seed, direct);
        if (status != QSW_STATUS_OK) {
            status = 2;
            goto layer_done;
        }
        direct_norm = verify_sq_norm(direct, dtype, cn);
        gal_err = verify_diff_norm(gal, direct, dtype, cn) /
                  (direct_norm > 1.0 ? direct_norm : 1.0);
        if (!isfinite(proj_err) || !isfinite(gal_err)) {
            status = 1;
            goto layer_done;
        }
        if (dtype == QSW_LAT_C64) {
            if (proj_err > 2e-3 || gal_err > 5e-2) status = 1;
        } else {
            if (proj_err > 1e-8 || gal_err > 1e-6) status = 1;
        }
        if (status == 1)
            fprintf(stderr,
                    "PYQSW::CLOVER_MG_VERIFY parent=%d proj=%.6e gal=%.6e\n",
                    parent, proj_err, gal_err);
layer_done:
        free(seed); free(back); free(gal); free(direct);
        free(image); free(pimg);
        free(canon_in); free(canon_out); free(half_tmp);
        if (status != 0) return status;
        pd[0] = cd[0]; pd[1] = cd[1]; pd[2] = cd[2]; pd[3] = cd[3];
        pe = E;
    }
    return 0;
}

/* Compact odd-Schur Legacy-MG verifier (upstream builder convention):
 * fine parent dims are [X, Y, Z, T/2] with e=12 components and the coarse
 * transfer/Galerkin blocks use the compact odd-Schur fine operator
 * S_1 = A_oo - kappa^2 H_oe A_ee^{-1} H_eo.  On success this returns 0.
 * When projection passes (proj_ok=1) the assets follow the compact layout,
 * so a Galerkin/transfer failure is definitive; when projection fails
 * (proj_ok=0) the historical full-time verifier may still handle assets
 * built with the legacy full-time convention. */
static int verify_galerkin_checks_compact(
    const QswBase *b, const int32_t *p, const int64_t *s,
    const void *clover_oo, const void *clover_ee_inv, int *proj_ok)
{
    const int levels = p[QSW_MG_NUM_LEVEL];
    const int dtype = b->dtype;
    const size_t csize = (dtype == QSW_LAT_C128) ? 16u : 8u;
    int pd[4], parent;
    int pe = 12;
    if (proj_ok != 0) *proj_ok = 0;
    if ((p[QSW_LAT_T] & 1) != 0) return 1;
    pd[0] = p[QSW_LAT_X]; pd[1] = p[QSW_LAT_Y];
    pd[2] = p[QSW_LAT_Z]; pd[3] = p[QSW_LAT_T] / 2;
    if (pd[3] <= 0) return 1;
    if (proj_ok != 0) *proj_ok = 1;
    for (parent = 0; parent + 1 < levels; ++parent) {
        int base = 19 + 8 * parent;
        int cd[4];
        int E, slot, prev;
        int64_t pvol, cvol, psize, cn;
        size_t pbytes, cbytes;
        const void *null_vecs, *hnn_child, *hdg_child, *sit_child;
        void *seed = 0, *back = 0, *gal = 0, *direct = 0;
        void *image = 0, *pimg = 0, *tmp0 = 0, *tmp1 = 0;
        int status = 0;
        double proj_err, gal_err, seed_norm, direct_norm;
        int64_t i;
        E = p[base];
        cd[0] = p[base + 1]; cd[1] = p[base + 2];
        cd[2] = p[base + 3]; cd[3] = p[base + 4];
        slot = 30 + 4 * parent;
        null_vecs = (const void *)(intptr_t)s[slot + 0];
        hnn_child = (const void *)(intptr_t)s[slot + 1];
        hdg_child = (const void *)(intptr_t)s[slot + 2];
        sit_child = (const void *)(intptr_t)s[slot + 3];
        if (E <= 0 || cd[0] <= 0 || cd[1] <= 0 || cd[2] <= 0 ||
            cd[3] <= 0 ||
            pd[0] % cd[0] || pd[1] % cd[1] || pd[2] % cd[2] ||
            pd[3] % cd[3]) {
            if (proj_ok != 0) *proj_ok = 0;
            return 1;
        }
        pvol = (int64_t)pd[0] * pd[1] * pd[2] * pd[3];
        cvol = (int64_t)cd[0] * cd[1] * cd[2] * cd[3];
        psize = (int64_t)pe * pvol;
        cn = (int64_t)E * cvol;
        if (pvol <= 0 || cvol <= 0 || psize <= 0 || cn <= 0 ||
            (uint64_t)psize > (uint64_t)SIZE_MAX / csize ||
            (uint64_t)cn > (uint64_t)SIZE_MAX / csize) {
            if (proj_ok != 0) *proj_ok = 0;
            return 2;
        }
        pbytes = (size_t)psize * csize;
        cbytes = (size_t)cn * csize;
        seed = malloc(cbytes);
        back = malloc(cbytes);
        gal = malloc(cbytes);
        direct = malloc(cbytes);
        image = malloc(pbytes);
        pimg = malloc(pbytes);
        if (parent == 0) {
            tmp0 = malloc(pbytes);
            tmp1 = malloc(pbytes);
        }
        if (seed == 0 || back == 0 || gal == 0 || direct == 0 ||
            image == 0 || pimg == 0 ||
            (parent == 0 && (tmp0 == 0 || tmp1 == 0))) {
            status = 2;
            if (proj_ok != 0) *proj_ok = 0;
            goto layer_done;
        }
        for (i = 0; i < cn; ++i) {
            double phase = 0.013 * (double)((i * 17 + parent * 31) % 101);
            wide_vecc_set(seed, dtype, i,
                          qc_make(cos(phase), 0.7 * sin(phase)));
        }
        verify_prolong_layer(dtype, E, pe, pd[0], pd[1], pd[2], pd[3],
                             cd[0], cd[1], cd[2], cd[3], null_vecs,
                             seed, image);
        verify_restrict_layer(dtype, E, pe, pd[0], pd[1], pd[2], pd[3],
                              cd[0], cd[1], cd[2], cd[3], null_vecs,
                              image, back);
        seed_norm = verify_sq_norm(seed, dtype, cn);
        proj_err = seed_norm > 0.0
                       ? verify_diff_norm(back, seed, dtype, cn) / seed_norm
                       : 0.0;
        if (!isfinite(proj_err) ||
            proj_err > (dtype == QSW_LAT_C64 ? 2e-3 : 1e-8)) {
            /* Not the compact layout (or a broken projector); let the
             * historical full-time verifier decide if it can. */
            if (proj_ok != 0) *proj_ok = 0;
            status = 1;
            goto layer_done;
        }
        if (parent == 0) {
            status = spawn_dslash(b, 0, 0, tmp0, image);
            if (status == QSW_STATUS_OK)
                status = spawn_clover_apply(b, 0, clover_ee_inv, tmp0, 0,
                                            tmp0, 0.0);
            if (status == QSW_STATUS_OK)
                status = spawn_dslash(b, 1, 0, tmp1, tmp0);
            if (status == QSW_STATUS_OK)
                status = spawn_clover_apply(b, 1, clover_oo, image, tmp1,
                                            pimg, b->kappa * b->kappa);
        } else {
            prev = 30 + 4 * (parent - 1);
            status = verify_spawn_coarse_wide(
                b, pe, pd[0], pd[1], pd[2], pd[3],
                (const void *)(intptr_t)s[prev + 3],
                (const void *)(intptr_t)s[prev + 1],
                (const void *)(intptr_t)s[prev + 2], image, pimg);
        }
        if (status != QSW_STATUS_OK) { status = 2; goto layer_done; }
        verify_restrict_layer(dtype, E, pe, pd[0], pd[1], pd[2], pd[3],
                              cd[0], cd[1], cd[2], cd[3], null_vecs,
                              pimg, gal);
        status = verify_spawn_coarse_wide(
            b, E, cd[0], cd[1], cd[2], cd[3], sit_child, hnn_child,
            hdg_child, seed, direct);
        if (status != QSW_STATUS_OK) { status = 2; goto layer_done; }
        direct_norm = verify_sq_norm(direct, dtype, cn);
        gal_err = verify_diff_norm(gal, direct, dtype, cn) /
                  (direct_norm > 1.0 ? direct_norm : 1.0);
        if (!isfinite(gal_err)) { status = 1; goto layer_done; }
        if (dtype == QSW_LAT_C64) {
            if (gal_err > 5e-2) status = 1;
        } else {
            if (gal_err > 1e-6) status = 1;
        }
        if (status == 1)
            fprintf(stderr,
                    "PYQSW::CLOVER_MG_VERIFY compact parent=%d proj=%.6e "
                    "gal=%.6e\n", parent, proj_err, gal_err);
layer_done:
        free(seed); free(back); free(gal); free(direct);
        free(image); free(pimg); free(tmp0); free(tmp1);
        if (status != 0) return status;
        pd[0] = cd[0]; pd[1] = cd[1]; pd[2] = cd[2]; pd[3] = cd[3];
        pe = E;
    }
    return 0;
}

QSW_API int verifyCloverMultigridQsw(
    long long fermion_out, long long fermion_in, long long gauge,
    long long clover_ee, long long clover_oo, long long clover_ee_inv,
    long long clover_oo_inv, long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status, i;
    int64_t nvec;
    size_t csize, bytes;
    void *mem = 0, *v, *tmp_e, *tmp_o, *sv, *w, *aw;
    uint64_t state;
    double tol, sn, dn, rel;
    qsw_acc dotn;
    (void)fermion_out;
    (void)fermion_in;
    if (params == 0 || set_ptrs == 0 || gauge == 0 || clover_ee == 0 ||
        clover_oo == 0 || clover_ee_inv == 0 || clover_oo_inv == 0) {
        return 2;
    }
    if (!clover_mg_mode_valid(p)) return 2;
    if (p[QSW_MG_NUM_LEVEL] < 2) return 2;
    if (p[QSW_MG_NUM_LEVEL] > 1 + (QSW_SET_PTRS_SIZE - 30) / 4) return 2;
    for (i = 0; i + 1 < p[QSW_MG_NUM_LEVEL]; ++i) {
        const int base = 30 + 4 * i;
        if (s[base + 0] == 0 || s[base + 1] == 0 ||
            s[base + 2] == 0 || s[base + 3] == 0)
            return 1;
    }
    if (p[QSW_MG_NUM_LEVEL] > 5) return 2;
    {
        int levels = p[QSW_MG_NUM_LEVEL];
        int lev, pd[4];
        pd[0] = p[QSW_LAT_X]; pd[1] = p[QSW_LAT_Y];
        pd[2] = p[QSW_LAT_Z]; pd[3] = p[QSW_LAT_T];
        for (lev = 1; lev < levels; ++lev) {
            int base = 19 + (lev - 1) * 8;
            int E = p[base];
            int Xc = p[base + 1], Yc = p[base + 2];
            int Zc = p[base + 3], Tc = p[base + 4];
            int lv_dtype = p[base + 6];
            if (E <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
                lv_dtype != p[QSW_DATA_TYPE])
                return 2;
            if (pd[0] % Xc || pd[1] % Yc || pd[2] % Zc || pd[3] % Tc)
                return 2;
            pd[0] = Xc; pd[1] = Yc; pd[2] = Zc; pd[3] = Tc;
        }
    }
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return 2;
    b.gauge = (const void *)(intptr_t)gauge;
    csize = (b.dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    nvec = b.half_sites * 12;
    if (nvec <= 0 || (uint64_t)nvec > (uint64_t)SIZE_MAX / (6u * csize)) {
        return 2;
    }
    bytes = (size_t)nvec * csize;
    mem = malloc(bytes * 6u);
    if (mem == 0) return 2;
    v = (char *)mem + 0 * bytes;
    tmp_e = (char *)mem + 1 * bytes;
    tmp_o = (char *)mem + 2 * bytes;
    sv = (char *)mem + 3 * bytes;
    w = (char *)mem + 4 * bytes;
    aw = (char *)mem + 5 * bytes;
    state = UINT64_C(0x9e3779b97f4a7c15);
    for (i = 0; i < (int)nvec; ++i) {
        wide_vecc_set(v, b.dtype, i, nv_gauss(&state));
    }
    /* sv = A_oo * v - kappa^2 H_oe A_ee^{-1} H_eo * v */
    status = spawn_dslash(&b, 0, 0, tmp_e, v);
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_apply(&b, 0,
                                    (const void *)(intptr_t)clover_ee_inv,
                                    tmp_e, 0, tmp_e, 0.0);
    }
    if (status == QSW_STATUS_OK) {
        status = spawn_dslash(&b, 1, 0, tmp_o, tmp_e);
    }
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_apply(&b, 1,
                                    (const void *)(intptr_t)clover_oo,
                                    v, tmp_o, sv, b.kappa * b.kappa);
    }
    /* w = A_oo^{-1} S v, then aw = A_oo w should equal sv. */
    if (status == QSW_STATUS_OK) {
        status = clover_msym_apply(
            &b, (const void *)(intptr_t)clover_ee_inv,
            (const void *)(intptr_t)clover_oo_inv, v, w, tmp_e, 0);
    }
    if (status == QSW_STATUS_OK) {
        status = spawn_clover_apply(&b, 0,
                                    (const void *)(intptr_t)clover_oo,
                                    w, 0, aw, 0.0);
    }
    if (status == QSW_STATUS_OK) {
        status = vec_add_scaled(b.dtype, nvec, tmp_e, sv, aw,
                                qc_make(-1.0, 0.0));
    }
    if (status != QSW_STATUS_OK) {
        free(mem);
        return 2;
    }
    status = dot_op(b.dtype, nvec, tmp_e, tmp_e, &dotn);
    if (status != QSW_STATUS_OK) {
        free(mem);
        return 2;
    }
    dn = dotn.re;
    status = dot_op(b.dtype, nvec, sv, sv, &dotn);
    if (status != QSW_STATUS_OK) {
        free(mem);
        return 2;
    }
    sn = dotn.re;
    free(mem);
    if (!isfinite(dn) || !isfinite(sn) || dn < 0.0 || sn < 0.0) return 1;
    rel = sqrt(dn / (sn > 1e-30 ? sn : 1e-30));
    tol = (b.dtype == QSW_LAT_C128) ? 1e-8 : 2e-3;
    if (rel > tol) return 1;
    {
        int proj_ok = 0;
        int cstatus = verify_galerkin_checks_compact(
            &b, p, s, (const void *)(intptr_t)clover_oo,
            (const void *)(intptr_t)clover_ee_inv, &proj_ok);
        if (cstatus == 0) return 0;
        if (proj_ok) return cstatus;
    }
    return verify_galerkin_checks(&b, p, s,
                                  (const void *)(intptr_t)clover_ee,
                                  (const void *)(intptr_t)clover_oo);
}

/* ----------------- remaining upstream ABI fail-closed stubs ---------------- */
QSW_API int applyMultigridBuildTransitionStencilQsw(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long parent_sitting,
    long long parent_hop_nn, long long parent_hop_diag,
    long long set_ptrs, long long params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int batch_size)
{
    static const int shifts[33][4] = {
        {0, 0, 0, 0},
        {1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0},
        {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}, {0, 0, 0, -1},
        {1, 1, 0, 0}, {-1, -1, 0, 0}, {1, -1, 0, 0}, {-1, 1, 0, 0},
        {1, 0, 1, 0}, {-1, 0, -1, 0}, {1, 0, -1, 0}, {-1, 0, 1, 0},
        {1, 0, 0, 1}, {-1, 0, 0, -1}, {1, 0, 0, -1}, {-1, 0, 0, 1},
        {0, 1, 1, 0}, {0, -1, -1, 0}, {0, 1, -1, 0}, {0, -1, 1, 0},
        {0, 1, 0, 1}, {0, -1, 0, -1}, {0, 1, 0, -1}, {0, -1, 0, 1},
        {0, 0, 1, 1}, {0, 0, -1, -1}, {0, 0, 1, -1}, {0, 0, -1, 1}
    };
    const int32_t *p = (const int32_t *)(intptr_t)params;
    QswMgCoarseWideArgs pargs;
    int status, bx, by, bz, bt, probe, slot, out, component;
    int dim, dx, dy, dz, dt, dims_c[4], target[4], mult[33];
    int dtype;
    int64_t sites, coarse_vol, local_site, b_in_site, csite, out_index;
    int64_t nidx, sidx;
    size_t csize, bytes;
    void *source = 0, *schur = 0;
    (void)set_ptrs;
    if (sitting == 0 || hop_nn == 0 || hop_diag == 0 ||
        null_vectors == 0 || parent_sitting == 0 || parent_hop_nn == 0 ||
        parent_hop_diag == 0 || set_ptrs == 0 || params == 0) {
        return QSW_STATUS_INVALID;
    }
    if (E <= 0 || e <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
        batch_size <= 0 || batch_size > 64) {
        return QSW_STATUS_INVALID;
    }
    bx = Xf / Xc; by = Yf / Yc; bz = Zf / Zc; bt = Tf / Tc;
    if (bx < 2 || by < 2 || bz < 2 || bt < 2) return 7;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128)
        return QSW_STATUS_INVALID;
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    sites = (int64_t)Xf * Yf * Zf * Tf;
    coarse_vol = (int64_t)Xc * Yc * Zc * Tc;
    if (sites <= 0 || coarse_vol <= 0 ||
        (uint64_t)e > (uint64_t)SIZE_MAX / 2u / csize ||
        (uint64_t)sites >
            (uint64_t)SIZE_MAX / ((uint64_t)e * 2u * (uint64_t)csize)) {
        return QSW_STATUS_MEMORY;
    }
    bytes = (size_t)((int64_t)e * sites) * csize;
    source = calloc(1, bytes);
    schur = malloc(bytes);
    if (source == 0 || schur == 0) {
        free(source);
        free(schur);
        return QSW_STATUS_MEMORY;
    }
    memset(&pargs, 0, sizeof(pargs));
    pargs.dtype = dtype;
    pargs.E = e;
    pargs.X = Xf; pargs.Y = Yf; pargs.Z = Zf; pargs.T = Tf;
    pargs.sitting = (const void *)(intptr_t)parent_sitting;
    pargs.hop_nn = (const void *)(intptr_t)parent_hop_nn;
    pargs.hop_diag = (const void *)(intptr_t)parent_hop_diag;
    pargs.in = source;
    pargs.out = schur;
    pargs.diag_zero = 0;
    pargs.error = 0;
    dims_c[0] = Xc; dims_c[1] = Yc; dims_c[2] = Zc; dims_c[3] = Tc;
    for (slot = 0; slot < 33; ++slot) {
        int m = 0, os, d2;
        for (os = 0; os < 33; ++os) {
            int same = 1;
            for (d2 = 0; d2 < 4; ++d2) {
                int delta = shifts[os][d2] - shifts[slot][d2];
                delta %= dims_c[d2];
                if (delta < 0) delta += dims_c[d2];
                if (delta != 0) same = 0;
            }
            m += same;
        }
        mult[slot] = m > 0 ? m : 1;
    }
    for (probe = 0; probe < E; ++probe) {
        for (b_in_site = 0; b_in_site < coarse_vol; ++b_in_site) {
            int bcoord[4], center[4];
            int64_t rest = b_in_site;
            bcoord[3] = (int)(rest % Tc); rest /= Tc;
            bcoord[2] = (int)(rest % Zc); rest /= Zc;
            bcoord[1] = (int)(rest % Yc); rest /= Yc;
            bcoord[0] = (int)rest;
            for (dt = 0; dt < bt; ++dt) {
                int gt = bcoord[3] * bt + dt;
                for (dz = 0; dz < bz; ++dz) {
                    int gz = bcoord[2] * bz + dz;
                    for (dy = 0; dy < by; ++dy) {
                        int gy = bcoord[1] * by + dy;
                        for (dx = 0; dx < bx; ++dx) {
                            int gx = bcoord[0] * bx + dx;
                            local_site =
                                ((int64_t)((gx * Yf + gy) * Zf + gz)) * Tf +
                                gt;
                            for (component = 0; component < e; ++component) {
                                sidx = (int64_t)component * sites + local_site;
                                nidx = ((int64_t)probe * e + component) *
                                       sites + local_site;
                                wide_vecc_set(
                                    source, dtype, sidx,
                                    wide_vecc_get(
                                        (const void *)(intptr_t)null_vectors,
                                        dtype, nidx));
                            }
                        }
                    }
                }
            }
            pargs.error = 0;
            if (athread_spawn(qsw_mg_coarse_wide_slave, &pargs) != 0 ||
                athread_join() != 0 || pargs.error != 0) {
                free(source);
                free(schur);
                return QSW_STATUS_INTERNAL;
            }
            /* Source is block-local; clear only this block for reuse. */
            for (dt = 0; dt < bt; ++dt) {
                int gt = bcoord[3] * bt + dt;
                for (dz = 0; dz < bz; ++dz) {
                    int gz = bcoord[2] * bz + dz;
                    for (dy = 0; dy < by; ++dy) {
                        int gy = bcoord[1] * by + dy;
                        for (dx = 0; dx < bx; ++dx) {
                            int gx = bcoord[0] * bx + dx;
                            int64_t ls = ((int64_t)((gx * Yf + gy) * Zf + gz)) *
                                         Tf + gt;
                            for (component = 0; component < e; ++component) {
                                wide_vecc_set(source, dtype,
                                              (int64_t)component * sites + ls,
                                              qc_make(0.0, 0.0));
                            }
                        }
                    }
                }
            }
            if (dtype == QSW_LAT_C128 || dtype == QSW_LAT_C64) {
#define QSW_TRANSITION_CONTRACT(T)                                            \
                do {                                                          \
                    const T *rv = (const T *)null_vectors;                    \
                    const T *sv = (const T *)schur;                           \
                    for (slot = 0; slot < 33; ++slot) {                       \
                        int multiplicity = mult[slot];                        \
                        for (dim = 0; dim < 4; ++dim) {                       \
                            center[dim] =                                     \
                                (bcoord[dim] - shifts[slot][dim] +            \
                                 dims_c[dim] * 4) % dims_c[dim];              \
                        }                                                     \
                        csite = (((int64_t)center[0] * Yc + center[1]) * Zc + \
                                 center[2]) * Tc + center[3];                 \
                        for (out = 0; out < E; ++out) {                       \
                            double sr = 0.0, si = 0.0;                        \
                            for (dt = 0; dt < bt; ++dt) {                     \
                                int gt = center[3] * bt + dt;                 \
                                for (dz = 0; dz < bz; ++dz) {                 \
                                    int gz = center[2] * bz + dz;             \
                                    for (dy = 0; dy < by; ++dy) {             \
                                        int gy = center[1] * by + dy;         \
                                        for (dx = 0; dx < bx; ++dx) {         \
                                            int gx = center[0] * bx + dx;     \
                                            int64_t lsite =                   \
                                                ((int64_t)((gx * Yf + gy) *   \
                                                           Zf + gz)) * Tf +   \
                                                gt;                           \
                                            const T *np =                     \
                                                rv + (int64_t)out * e *       \
                                                sites + lsite;                \
                                            const T *sp = sv + lsite;         \
                                            int comp;                         \
                                            for (comp = 0; comp < e;          \
                                                 ++comp) {                    \
                                                double nr = np->re;           \
                                                double ni = np->im;           \
                                                double xr = sp->re;           \
                                                double xi = sp->im;           \
                                                sr += nr * xr + ni * xi;      \
                                                si += nr * xi - ni * xr;      \
                                                np += sites;                  \
                                                sp += sites;                  \
                                            }                                 \
                                        }                                     \
                                    }                                         \
                                }                                             \
                            }                                                 \
                            {                                                 \
                                qsw_acc sum = qc_make(                        \
                                    sr / (double)multiplicity,                \
                                    si / (double)multiplicity);               \
                                if (slot == 0) {                              \
                                    out_index =                               \
                                        ((int64_t)out * E + probe) *          \
                                        coarse_vol + csite;                   \
                                    wide_vecc_set(                            \
                                        (void *)(intptr_t)sitting, dtype,     \
                                        out_index, sum);                      \
                                } else if (slot <= 8) {                       \
                                    int raw = slot - 1;                       \
                                    int d = raw / 2;                          \
                                    int neg = raw % 2;                        \
                                    int dir = neg * 4 + d;                    \
                                    out_index =                               \
                                        (((int64_t)dir * E + out) * E +       \
                                         probe) * coarse_vol + csite;         \
                                    wide_vecc_set(                            \
                                        (void *)(intptr_t)hop_nn, dtype,      \
                                        out_index, sum);                      \
                                } else {                                      \
                                    int raw = slot - 9;                       \
                                    int pair = raw / 4;                       \
                                    int enc = raw % 4;                        \
                                    int comb = enc == 0 ? 0 :                 \
                                               enc == 1 ? 3 :                 \
                                               enc == 2 ? 1 : 2;              \
                                    int dir = comb * 6 + pair;                \
                                    out_index =                               \
                                        (((int64_t)dir * E + out) * E +       \
                                         probe) * coarse_vol + csite;         \
                                    wide_vecc_set(                            \
                                        (void *)(intptr_t)hop_diag, dtype,    \
                                        out_index, sum);                      \
                                }                                             \
                            }                                                 \
                        }                                                     \
                    }                                                         \
                } while (0)
                if (dtype == QSW_LAT_C128)
                    QSW_TRANSITION_CONTRACT(qsw_c128);
                else
                    QSW_TRANSITION_CONTRACT(qsw_c64);
#undef QSW_TRANSITION_CONTRACT
            } else {
                free(source);
                free(schur);
                return QSW_STATUS_INVALID;
            }
        }
    }
    free(source);
    free(schur);
    return QSW_STATUS_OK;
}

/* CUDA ABI extension: optional trailing left null-vector pointer.  The
 * KUPL-compatible 23-argument applyMultigridBuildStencilLocalQsw wrapper is
 * defined after this implementation and passes 0. */
QSW_API int qswBuildStencilLocalWithLeft(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv,
    long long clover_odd_inv, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int window, int batch_size,
    long long null_vectors_left)
{
    static const int shifts[33][4] = {
        {0, 0, 0, 0},
        {1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0},
        {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}, {0, 0, 0, -1},
        {1, 1, 0, 0}, {-1, -1, 0, 0}, {1, -1, 0, 0}, {-1, 1, 0, 0},
        {1, 0, 1, 0}, {-1, 0, -1, 0}, {1, 0, -1, 0}, {-1, 0, 1, 0},
        {1, 0, 0, 1}, {-1, 0, 0, -1}, {1, 0, 0, -1}, {-1, 0, 0, 1},
        {0, 1, 1, 0}, {0, -1, -1, 0}, {0, 1, -1, 0}, {0, -1, 1, 0},
        {0, 1, 0, 1}, {0, -1, 0, -1}, {0, 1, 0, -1}, {0, -1, 0, 1},
        {0, 0, 1, 1}, {0, 0, -1, -1}, {0, 0, 1, -1}, {0, 0, -1, 1}
    };
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    int status, bx, by, bz, bt, required_window, probe, slot, out, component;
    int dim, dx, dy, dz, dt, dims_c[4], target[4], mult[33];
    int64_t sites, coarse_vol, local_site, csite, nidx, sidx, out_index;
    size_t csize, bytes;
    void *mem = 0, *source, *even_dslash, *even_inverse, *schur;
    const void *restrictor;
    if (sitting == 0 || hop_nn == 0 || hop_diag == 0 ||
        null_vectors == 0 || gauge == 0 || clover_even == 0 ||
        clover_odd == 0 || clover_even_inv == 0 || clover_odd_inv == 0 ||
        set_ptrs == 0 || params == 0) {
        return QSW_STATUS_INVALID;
    }
    if (E <= 0 || e != 12 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
        batch_size <= 0 || batch_size > 64) {
        return QSW_STATUS_INVALID;
    }
    bx = Xf / Xc; by = Yf / Yc; bz = Zf / Zc; bt = Tf / Tc;
    if (bx < 1 || by < 1 || bz < 1 || bt < 1) return QSW_STATUS_INVALID;
    if (p == 0 || Xf != p[QSW_LAT_X] || Yf != p[QSW_LAT_Y] ||
        Zf != p[QSW_LAT_Z] || Tf != p[QSW_LAT_T] / 2) {
        return QSW_STATUS_INVALID;
    }
    required_window = 0;
    {
        int req1 = 3 * bx + 2;
        int req2 = 3 * by + 2;
        int req3 = 3 * bz + 2;
        int req4 = 3 * bt + 2;
        if (req1 > Xf) req1 = Xf;
        if (req2 > Yf) req2 = Yf;
        if (req3 > Zf) req3 = Zf;
        if (req4 > Tf) req4 = Tf;
        required_window = req1;
        if (req2 > required_window) required_window = req2;
        if (req3 > required_window) required_window = req3;
        if (req4 > required_window) required_window = req4;
    }
    if (window < required_window) return QSW_STATUS_INVALID;
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    if (b.grid[0] != 1 || b.grid[1] != 1 || b.grid[2] != 1 ||
        b.grid[3] != 1 || b.dims[0] != Xf || b.dims[1] != Yf ||
        b.dims[2] != Zf || b.dims[3] != 2 * Tf) {
        return QSW_STATUS_INVALID;
    }
    b.gauge = (const void *)(intptr_t)gauge;
    csize = (b.dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    sites = (int64_t)Xf * Yf * Zf * Tf;
    coarse_vol = (int64_t)Xc * Yc * Zc * Tc;
    if (sites <= 0 || coarse_vol <= 0 ||
        (uint64_t)e > (uint64_t)SIZE_MAX / 4u / csize ||
        (uint64_t)sites >
            (uint64_t)SIZE_MAX / ((uint64_t)e * 4u * (uint64_t)csize)) {
        return QSW_STATUS_MEMORY;
    }
    bytes = (size_t)((int64_t)e * sites) * csize;
    mem = malloc(bytes * 4u);
    if (mem == 0) return QSW_STATUS_MEMORY;
    source = (char *)mem + 0 * bytes;
    even_dslash = (char *)mem + 1 * bytes;
    even_inverse = (char *)mem + 2 * bytes;
    schur = (char *)mem + 3 * bytes;
    memset(source, 0, bytes);
    restrictor = null_vectors_left != 0
        ? (const void *)(intptr_t)null_vectors_left
        : (const void *)(intptr_t)null_vectors;
    dims_c[0] = Xc; dims_c[1] = Yc; dims_c[2] = Zc; dims_c[3] = Tc;
    for (slot = 0; slot < 33; ++slot) {
        int m = 0, os, d2;
        for (os = 0; os < 33; ++os) {
            int same = 1;
            for (d2 = 0; d2 < 4; ++d2) {
                int delta = shifts[os][d2] - shifts[slot][d2];
                delta %= dims_c[d2];
                if (delta < 0) delta += dims_c[d2];
                if (delta != 0) same = 0;
            }
            m += same;
        }
        mult[slot] = m > 0 ? m : 1;
    }
    for (probe = 0; probe < E; ++probe) {
        int64_t b_in_site;
        for (b_in_site = 0; b_in_site < coarse_vol; ++b_in_site) {
            int bcoord[4], center[4], target[4];
            int64_t rest = b_in_site;
            bcoord[3] = (int)(rest % Tc); rest /= Tc;
            bcoord[2] = (int)(rest % Zc); rest /= Zc;
            bcoord[1] = (int)(rest % Yc); rest /= Yc;
            bcoord[0] = (int)rest;
            for (dt = 0; dt < bt; ++dt) {
                int gt = bcoord[3] * bt + dt;
                for (dz = 0; dz < bz; ++dz) {
                    int gz = bcoord[2] * bz + dz;
                    for (dy = 0; dy < by; ++dy) {
                        int gy = bcoord[1] * by + dy;
                        for (dx = 0; dx < bx; ++dx) {
                            int gx = bcoord[0] * bx + dx;
                            local_site =
                                ((int64_t)((gx * Yf + gy) * Zf + gz)) * Tf +
                                gt;
                            for (component = 0; component < e; ++component) {
                                sidx = (int64_t)component * sites + local_site;
                                nidx = ((int64_t)probe * e + component) *
                                       sites + local_site;
                                wide_vecc_set(
                                    source, b.dtype, sidx,
                                    wide_vecc_get(
                                        (const void *)(intptr_t)null_vectors,
                                        b.dtype, nidx));
                            }
                        }
                    }
                }
            }
            status = spawn_dslash(&b, 0, 0, even_dslash, source);
            if (status == QSW_STATUS_OK) {
                status = spawn_clover_apply(
                    &b, 0, (const void *)(intptr_t)clover_even_inv,
                    even_dslash, 0, even_inverse, 0.0);
            }
            if (status == QSW_STATUS_OK) {
                status = spawn_dslash(&b, 1, 0, schur, even_inverse);
            }
            if (status == QSW_STATUS_OK) {
                status = spawn_clover_apply(
                    &b, 1, (const void *)(intptr_t)clover_odd,
                    source, schur, schur, b.kappa * b.kappa);
            }
            if (status != QSW_STATUS_OK) {
                free(mem);
                return status;
            }
            /* Source is block-local; clear only this block for reuse. */
            for (dt = 0; dt < bt; ++dt) {
                int gt = bcoord[3] * bt + dt;
                for (dz = 0; dz < bz; ++dz) {
                    int gz = bcoord[2] * bz + dz;
                    for (dy = 0; dy < by; ++dy) {
                        int gy = bcoord[1] * by + dy;
                        for (dx = 0; dx < bx; ++dx) {
                            int gx = bcoord[0] * bx + dx;
                            int64_t ls = ((int64_t)((gx * Yf + gy) * Zf + gz)) *
                                         Tf + gt;
                            for (component = 0; component < e; ++component) {
                                wide_vecc_set(source, b.dtype,
                                              (int64_t)component * sites + ls,
                                              qc_make(0.0, 0.0));
                            }
                        }
                    }
                }
            }
            if (b.dtype == QSW_LAT_C128 || b.dtype == QSW_LAT_C64) {
#define QSW_BUILDER_CONTRACT(T)                                               \
                do {                                                          \
                    const T *rv = (const T *)restrictor;                      \
                    const T *sv = (const T *)schur;                           \
                    for (slot = 0; slot < 33; ++slot) {                       \
                        int multiplicity = mult[slot];                        \
                        for (dim = 0; dim < 4; ++dim) {                       \
                            center[dim] =                                     \
                                (bcoord[dim] - shifts[slot][dim] +            \
                                 dims_c[dim] * 4) % dims_c[dim];              \
                        }                                                     \
                        csite = (((int64_t)center[0] * Yc + center[1]) * Zc + \
                                 center[2]) * Tc + center[3];                 \
                        for (out = 0; out < E; ++out) {                       \
                            double sr = 0.0, si = 0.0;                        \
                            for (dt = 0; dt < bt; ++dt) {                     \
                                int gt = center[3] * bt + dt;                 \
                                for (dz = 0; dz < bz; ++dz) {                 \
                                    int gz = center[2] * bz + dz;             \
                                    for (dy = 0; dy < by; ++dy) {             \
                                        int gy = center[1] * by + dy;         \
                                        for (dx = 0; dx < bx; ++dx) {         \
                                            int gx = center[0] * bx + dx;     \
                                            int64_t lsite =                   \
                                                ((int64_t)((gx * Yf + gy) *   \
                                                           Zf + gz)) * Tf +   \
                                                gt;                           \
                                            const T *np =                     \
                                                rv + (int64_t)out * e *       \
                                                sites + lsite;                \
                                            const T *sp = sv + lsite;         \
                                            int comp;                         \
                                            for (comp = 0; comp < e;          \
                                                 ++comp) {                    \
                                                double nr = np->re;           \
                                                double ni = np->im;           \
                                                double xr = sp->re;           \
                                                double xi = sp->im;           \
                                                sr += nr * xr + ni * xi;      \
                                                si += nr * xi - ni * xr;      \
                                                np += sites;                  \
                                                sp += sites;                  \
                                            }                                 \
                                        }                                     \
                                    }                                         \
                                }                                             \
                            }                                                 \
                            {                                                 \
                                qsw_acc sum = qc_make(                        \
                                    sr / (double)multiplicity,                \
                                    si / (double)multiplicity);               \
                                if (slot == 0) {                              \
                                    out_index =                               \
                                        ((int64_t)out * E + probe) *          \
                                        coarse_vol + csite;                   \
                                    wide_vecc_set(                            \
                                        (void *)(intptr_t)sitting, b.dtype,   \
                                        out_index, sum);                      \
                                } else if (slot <= 8) {                       \
                                    int raw = slot - 1;                       \
                                    int d = raw / 2;                          \
                                    int neg = raw % 2;                        \
                                    int dir = neg * 4 + d;                    \
                                    out_index =                               \
                                        (((int64_t)dir * E + out) * E +       \
                                         probe) * coarse_vol + csite;         \
                                    wide_vecc_set(                            \
                                        (void *)(intptr_t)hop_nn, b.dtype,    \
                                        out_index, sum);                      \
                                } else {                                      \
                                    int raw = slot - 9;                       \
                                    int pair = raw / 4;                       \
                                    int enc = raw % 4;                        \
                                    int comb = enc == 0 ? 0 :                 \
                                               enc == 1 ? 3 :                 \
                                               enc == 2 ? 1 : 2;              \
                                    int dir = comb * 6 + pair;                \
                                    out_index =                               \
                                        (((int64_t)dir * E + out) * E +       \
                                         probe) * coarse_vol + csite;         \
                                    wide_vecc_set(                            \
                                        (void *)(intptr_t)hop_diag, b.dtype,  \
                                        out_index, sum);                      \
                                }                                             \
                            }                                                 \
                        }                                                     \
                    }                                                         \
                } while (0)
                if (b.dtype == QSW_LAT_C128)
                    QSW_BUILDER_CONTRACT(qsw_c128);
                else
                    QSW_BUILDER_CONTRACT(qsw_c64);
#undef QSW_BUILDER_CONTRACT
            }
        }
    }
    free(mem);
    return QSW_STATUS_OK;
}

QSW_API int applyMultigridBuildStencilLocalQsw(
    long long sitting, long long hop_nn, long long hop_diag,
    long long null_vectors, long long gauge, long long clover_even,
    long long clover_odd, long long clover_even_inv,
    long long clover_odd_inv, long long set_ptrs, long long params,
    int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int window, int batch_size)
{
    return qswBuildStencilLocalWithLeft(
        sitting, hop_nn, hop_diag, null_vectors, gauge, clover_even,
        clover_odd, clover_even_inv, clover_odd_inv, set_ptrs, params,
        E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, window, batch_size, 0);
}

typedef struct {
    uint64_t magic;
    int dtype;
    int start_level;
    int num_levels;
    unsigned long long allocated_bytes;
    void *vctx;
} QswStrictHierarchy;

#define QSW_STRICT_HIERARCHY_MAGIC UINT64_C(0x5354524d47535448)

static QswStrictHierarchy *strict_hierarchy_get(const int64_t *s, const int32_t *p)
{
    uintptr_t raw;
    QswStrictHierarchy *h;
    int slot;
    if (s == 0 || p == 0) return 0;
    raw = (uintptr_t)s[80];
    if (raw == 0) return 0;
    h = (QswStrictHierarchy *)raw;
    if (h->magic != QSW_STRICT_HIERARCHY_MAGIC) return 0;
    if (h->dtype != p[QSW_DATA_TYPE]) return 0;
    slot = slot_index(p);
    (void)slot;
    return h;
}

static int strict_read_level_params(const int32_t *p, int level,
                                    int *E, int *X, int *Y, int *Z, int *T,
                                    int *max_iter, int *dtype)
{
    int base = QSW_MG_LEVEL1_E + (level - 1) * 8;
    if (level < 1 || level > 4) return 0;
    *E = p[base + 0];
    *X = p[base + 1];
    *Y = p[base + 2];
    *Z = p[base + 3];
    *T = p[base + 4];
    *max_iter = p[base + 5];
    *dtype = p[base + 6];
    if (*E <= 0 || *X <= 0 || *Y <= 0 || *Z <= 0 || *T <= 0) return 0;
    if ((*X & 1) || (*Y & 1) || (*Z & 1) || (*T & 1)) return 0;
    return 1;
}

#define QSW_STRICT_OFFLOAD_MIN 32768

static qsw_acc strict_vdot(const void *a, const void *b, int dtype,
                           int64_t n)
{
    double re = 0.0, im = 0.0;
    int64_t i;
    qsw_acc res;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        dot_op(dtype, n, a, b, &res) == QSW_STATUS_OK)
        return res;
    for (i = 0; i < n; ++i) {
        qsw_acc va = wide_vecc_get(a, dtype, i);
        qsw_acc vb = wide_vecc_get(b, dtype, i);
        re += va.re * vb.re + va.im * vb.im;
        im += va.re * vb.im - va.im * vb.re;
    }
#ifdef QSW_WITH_MPI
    if (mpi_multi()) {
        double in2[2], out2[2];
        in2[0] = re;
        in2[1] = im;
        if (q_mpi_allreduce(in2, out2, 2, MPI_DOUBLE, MPI_SUM,
                            MPI_COMM_WORLD) != MPI_SUCCESS)
            return qc_make(0.0, 0.0);
        re = out2[0];
        im = out2[1];
    }
#endif
    return qc_make(re, im);
}

static void strict_vzero(void *dst, int dtype, int64_t n)
{
    int64_t i;
    qsw_acc z = qc_make(0.0, 0.0);
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_zero(dtype, n, dst) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i) wide_vecc_set(dst, dtype, i, z);
}

static void strict_vcopy(void *dst, const void *src, int dtype, int64_t n)
{
    int64_t i;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_copy(dtype, n, dst, src) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i)
        wide_vecc_set(dst, dtype, i, wide_vecc_get(src, dtype, i));
}

static void strict_vaxpy(void *y, const void *x, qsw_acc alpha,
                         int dtype, int64_t n)
{
    int64_t i;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_add_scaled(dtype, n, y, y, x, alpha) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i) {
        qsw_acc vy = wide_vecc_get(y, dtype, i);
        qsw_acc vx = wide_vecc_get(x, dtype, i);
        wide_vecc_set(y, dtype, i, qc_add(vy, qc_mul(alpha, vx)));
    }
}

static void strict_vadd_scaled(void *dst, const void *a, const void *b,
                               qsw_acc alpha, int dtype, int64_t n)
{
    int64_t i;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_add_scaled(dtype, n, dst, a, b, alpha) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i) {
        qsw_acc va = wide_vecc_get(a, dtype, i);
        qsw_acc vb = wide_vecc_get(b, dtype, i);
        wide_vecc_set(dst, dtype, i, qc_add(va, qc_mul(alpha, vb)));
    }
}

static void strict_vscale_copy(void *dst, const void *src, qsw_acc scale,
                               int dtype, int64_t n)
{
    int64_t i;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_op(dtype, n, 5, src, 0, 0, dst, scale, qc_make(0.0, 0.0),
               qc_make(0.0, 0.0)) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i) {
        qsw_acc v = wide_vecc_get(src, dtype, i);
        wide_vecc_set(dst, dtype, i, qc_mul(scale, v));
    }
}

static void strict_vsubmul(void *y, const void *x, qsw_acc scale,
                           int dtype, int64_t n)
{
    int64_t i;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_add_scaled(dtype, n, y, y, x, qc_neg(scale)) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i) {
        qsw_acc vy = wide_vecc_get(y, dtype, i);
        qsw_acc vx = wide_vecc_get(x, dtype, i);
        wide_vecc_set(y, dtype, i, qc_sub(vy, qc_mul(scale, vx)));
    }
}

static int mr_update_op(int32_t dtype, int64_t len, const void *x,
                        const void *r, const void *v, void *x_out,
                        void *r_out, qsw_acc alpha)
{
    QswMrUpdateArgs m;
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) return QSW_STATUS_INVALID;
    if (len <= 0 || x == 0 || r == 0 || v == 0 || x_out == 0 || r_out == 0)
        return QSW_STATUS_INVALID;
    memset(&m, 0, sizeof(m));
    m.dtype = dtype;
    m.len = len;
    m.x = x;
    m.r = r;
    m.v = v;
    m.x_out = x_out;
    m.r_out = r_out;
    m.alpha_re = alpha.re;
    m.alpha_im = alpha.im;
    if (athread_spawn(qsw_mr_update_slave, &m) != 0)
        return QSW_STATUS_INTERNAL;
    if (athread_join() != 0) return QSW_STATUS_INTERNAL;
    return QSW_STATUS_OK;
}

static void strict_vdot2(const void *a, const void *b, int dtype, int64_t n,
                         qsw_acc *ab, qsw_acc *aa)
{
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        dot2_op(dtype, n, a, b, ab, aa) == QSW_STATUS_OK)
        return;
    *ab = strict_vdot(a, b, dtype, n);
    *aa = strict_vdot(a, a, dtype, n);
}

static void strict_mr_update(void *x, void *r, const void *v, qsw_acc alpha,
                             int dtype, int64_t n)
{
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        mr_update_op(dtype, n, x, r, v, x, r, alpha) == QSW_STATUS_OK)
        return;
    strict_vaxpy(x, r, alpha, dtype, n);
    strict_vsubmul(r, v, alpha, dtype, n);
}

static void strict_vadd3(void *dst, const void *a, const void *b,
                         qsw_acc sb, const void *c, qsw_acc sc,
                         int dtype, int64_t n)
{
    int64_t i;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_op(dtype, n, 3, a, b, c, dst, sb, sc,
               qc_make(0.0, 0.0)) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i) {
        qsw_acc va = wide_vecc_get(a, dtype, i);
        qsw_acc vb = wide_vecc_get(b, dtype, i);
        qsw_acc vc = wide_vecc_get(c, dtype, i);
        wide_vecc_set(dst, dtype, i,
                      qc_add(qc_add(va, qc_mul(sb, vb)), qc_mul(sc, vc)));
    }
}

static void strict_vp_update(void *dst, const void *r, const void *p,
                             const void *v, qsw_acc omega, qsw_acc beta,
                             int dtype, int64_t n)
{
    int64_t i;
    if (n >= QSW_STRICT_OFFLOAD_MIN &&
        (dtype == QSW_LAT_C64 || dtype == QSW_LAT_C128) &&
        vec_op(dtype, n, 4, r, p, v, dst, qc_make(0.0, 0.0), omega,
               beta) == QSW_STATUS_OK)
        return;
    for (i = 0; i < n; ++i) {
        qsw_acc pr = wide_vecc_get(p, dtype, i);
        qsw_acc vr = wide_vecc_get(v, dtype, i);
        qsw_acc rr = wide_vecc_get(r, dtype, i);
        qsw_acc tmp = qc_sub(pr, qc_mul(omega, vr));
        wide_vecc_set(dst, dtype, i, qc_add(rr, qc_mul(beta, tmp)));
    }
}

static double strict_norm2(const void *v, int dtype, int64_t n)
{
    qsw_acc d = strict_vdot(v, v, dtype, n);
    return d.re > 0.0 ? d.re : 0.0;
}

/* Solve all E inverse-iteration columns on the unpreconditioned odd Schur
 * operator S x = v (c64) using the fused mode3 wide_mg_schur_raw matvec.
 * This matches CUDA's forced odd-Schur inner solver and rhs contract; a
 * fixed number of BiCGStab iterations per column is bounded by max_iter and
 * the inner stopping tolerance is relative to ||v||. */
static int null_schur_solve_round_c64(const QswBase *b, int parity,
                                      const void *sm_clover_target,
                                      const void *sm_inv_other,
                                      const void *sm_inv_target,
                                      int max_iter, double atol, int E,
                                      size_t bytes, void *flat, void *tmp0,
                                      void *tmp1)
{
    int64_t n = (int64_t)(bytes / 8u);
    void *mem, *x, *r, *rhat, *p, *v, *sv, *tv;
    char *base;
    int col, iter, status = QSW_STATUS_OK;
    double floor = 1e-300;
    if (n <= 0 || max_iter <= 0 || !(atol > 0.0)) return QSW_STATUS_INVALID;
    mem = malloc(bytes * 7u);
    if (mem == 0) return QSW_STATUS_MEMORY;
    base = (char *)mem;
    x = base + 0 * bytes;
    r = base + 1 * bytes;
    rhat = base + 2 * bytes;
    p = base + 3 * bytes;
    v = base + 4 * bytes;
    sv = base + 5 * bytes;
    tv = base + 6 * bytes;
    for (col = 0; col < E && status == QSW_STATUS_OK; ++col) {
        const void *src = (const char *)flat + (size_t)col * bytes;
        qsw_acc rho, rho_old, alpha, omega, beta, den, ts, tt;
        qsw_acc bnorm = strict_vdot(src, src, QSW_LAT_C64, n);
        double target2 = atol * atol * (bnorm.re > 0.0 ? bnorm.re : 0.0);
        strict_vzero(x, QSW_LAT_C64, n);
        strict_vcopy(r, src, QSW_LAT_C64, n);
        strict_vcopy(rhat, src, QSW_LAT_C64, n);
        strict_vzero(p, QSW_LAT_C64, n);
        strict_vzero(v, QSW_LAT_C64, n);
        rho_old = qc_make(1.0, 0.0);
        alpha = qc_make(1.0, 0.0);
        omega = qc_make(1.0, 0.0);
        for (iter = 0; iter < max_iter; ++iter) {
            rho = strict_vdot(rhat, r, QSW_LAT_C64, n);
            if (qc_abs2(rho) <= floor) break;
            if (iter == 0) {
                strict_vcopy(p, r, QSW_LAT_C64, n);
            } else {
                beta = qc_mul(qc_div(rho, rho_old),
                              qc_div(alpha, omega));
                strict_vp_update(p, r, p, v, omega, beta, QSW_LAT_C64, n);
            }
            status = wide_mg_schur_raw(
                b, v, p, 0, 0, sm_clover_target, sm_inv_other,
                sm_inv_target, parity, tmp0, tmp1, bytes);
            if (status != QSW_STATUS_OK) break;
            den = strict_vdot(rhat, v, QSW_LAT_C64, n);
            if (qc_abs2(den) <= floor) break;
            alpha = qc_div(rho, den);
            strict_vcopy(sv, r, QSW_LAT_C64, n);
            strict_vsubmul(sv, v, alpha, QSW_LAT_C64, n);
            {
                qsw_acc sn = strict_vdot(sv, sv, QSW_LAT_C64, n);
                if (sn.re <= target2) {
                    strict_vaxpy(x, p, alpha, QSW_LAT_C64, n);
                    break;
                }
            }
            status = wide_mg_schur_raw(
                b, tv, sv, 0, 0, sm_clover_target, sm_inv_other,
                sm_inv_target, parity, tmp0, tmp1, bytes);
            if (status != QSW_STATUS_OK) break;
            strict_vdot2(tv, sv, QSW_LAT_C64, n, &ts, &tt);
            if (qc_abs2(tt) <= floor) break;
            omega = qc_div(ts, tt);
            if (qc_abs2(omega) <= floor) break;
            strict_vadd3(x, x, p, alpha, sv, omega, QSW_LAT_C64, n);
            strict_vcopy(r, sv, QSW_LAT_C64, n);
            strict_vsubmul(r, tv, omega, QSW_LAT_C64, n);
            {
                qsw_acc rn = strict_vdot(r, r, QSW_LAT_C64, n);
                if (rn.re <= target2) break;
            }
            rho_old = rho;
        }
        if (status == QSW_STATUS_OK)
            memcpy((char *)flat + (size_t)col * bytes, x, bytes);
    }
    free(mem);
    return status;
}

static void qsw_host_v8_zero_lane(void *vec, int64_t n, int rr)
{
    QswHostV8 *v = (QswHostV8 *)vec;
    int64_t i;
    for (i = 0; i < n; ++i) {
        v[i].re[rr] = 0.0f;
        v[i].im[rr] = 0.0f;
    }
}

/* Multi-RHS qsw_v8 null-vector builder inner solver: solves the c64 odd-Schur
 * system S x = flat for up to 8 columns in parallel lanes, sharing all
 * gauge/Clover DMA and all dot MPI reductions.  Lockstep per-lane active masks
 * are derived only from globally reduced dots, keeping all ranks collective-
 * synchronous; converged lanes are frozen (updates zeroed, r zeroed). */
static int null_schur_solve_round_v8_c64(const QswBase *b, int parity,
                                         const void *sm_clover_target,
                                         const void *sm_inv_other,
                                         int max_iter, double atol, int E,
                                         size_t bytes, void *flat)
{
    int64_t n = (int64_t)(bytes / 8u);
    int64_t v8b;
    void *raw, *vx, *vr, *vrhat, *vp, *vv, *vsv, *vtv, *vtmp0, *vtmp1;
    qsw_acc rho[8], rho_old[8], alpha[8], omega[8], beta[8];
    qsw_acc den[8], ts[8], tt[8], srcn[8], rnorm[8], snacc[8];
    qsw_acc a_scale[8], a_neg[8], zero8[8];
    double target2[8];
    int active[8], sv_done[8];
    const void *srcp[8];
    void *dstp[8];
    int col, iter, rr, any, status = QSW_STATUS_OK;
    char *aligned;
    if (b == 0 || b->dtype != QSW_LAT_C64 || b->grid[1] != 1 ||
        b->grid[2] != 1 || n <= 0 || E <= 0 || E > 8 || max_iter <= 0 ||
        !(atol > 0.0) || flat == 0)
        return QSW_STATUS_UNSUPPORTED;
    if ((uint64_t)n > (uint64_t)SIZE_MAX / (64u * 9u))
        return QSW_STATUS_MEMORY;
    v8b = n * 64;
    raw = malloc((size_t)v8b * 9u + 64u);
    if (raw == 0) return QSW_STATUS_MEMORY;
    aligned = (char *)(((uintptr_t)raw + 63u) & ~(uintptr_t)63u);
    vx = aligned + 0 * v8b;
    vr = aligned + 1 * v8b;
    vrhat = aligned + 2 * v8b;
    vp = aligned + 3 * v8b;
    vv = aligned + 4 * v8b;
    vsv = aligned + 5 * v8b;
    vtv = aligned + 6 * v8b;
    vtmp0 = aligned + 7 * v8b;
    vtmp1 = aligned + 8 * v8b;
    for (rr = 0; rr < 8; ++rr) {
        rho[rr] = qc_make(0.0, 0.0);
        rho_old[rr] = qc_make(1.0, 0.0);
        alpha[rr] = qc_make(1.0, 0.0);
        omega[rr] = qc_make(1.0, 0.0);
        beta[rr] = qc_make(0.0, 0.0);
        zero8[rr] = qc_make(0.0, 0.0);
        a_scale[rr] = qc_make(0.0, 0.0);
        a_neg[rr] = qc_make(0.0, 0.0);
        active[rr] = rr < E ? 1 : 0;
        sv_done[rr] = 0;
    }
    for (rr = 0; rr < 8; ++rr) { srcp[rr] = 0; dstp[rr] = 0; }
    for (col = 0; col < E; ++col)
        srcp[col] = (const char *)flat + (size_t)col * bytes;
    dstp[0] = vr;
    status = spawn_v8_conv(2, E, n, srcp, dstp);
    if (status == QSW_STATUS_OK)
        status = v8_vec_op(n, 1, vr, 0, 0, vrhat, 0, 0, 0);
    if (status == QSW_STATUS_OK)
        status = v8_vec_op(n, 0, 0, 0, 0, vx, 0, 0, 0);
    if (status == QSW_STATUS_OK)
        status = v8_vec_op(n, 0, 0, 0, 0, vp, 0, 0, 0);
    if (status == QSW_STATUS_OK)
        status = v8_vec_op(n, 0, 0, 0, 0, vv, 0, 0, 0);
    if (status != QSW_STATUS_OK) goto done;
    status = v8_dot_op(n, vr, vr, srcn);
    if (status != QSW_STATUS_OK) goto done;
    for (rr = 0; rr < 8; ++rr)
        target2[rr] = atol * atol * (srcn[rr].re > 0.0 ? srcn[rr].re : 0.0);
    for (iter = 0; iter < max_iter; ++iter) {
        status = v8_dot_op(n, vrhat, vr, rho);
        if (status != QSW_STATUS_OK) break;
        for (rr = 0; rr < 8; ++rr) {
            if (!active[rr]) {
                beta[rr] = zero8[rr];
                continue;
            }
            if (qc_abs2(rho[rr]) <= 1e-300) {
                active[rr] = 0;
                beta[rr] = zero8[rr];
                qsw_host_v8_zero_lane(vr, n, rr);
                continue;
            }
            if (iter == 0) {
                beta[rr] = zero8[rr];
            } else if (qc_abs2(rho_old[rr]) <= 1e-300 ||
                       qc_abs2(omega[rr]) <= 1e-300) {
                active[rr] = 0;
                beta[rr] = zero8[rr];
                qsw_host_v8_zero_lane(vr, n, rr);
            } else {
                beta[rr] = qc_mul(qc_div(rho[rr], rho_old[rr]),
                                  qc_div(alpha[rr], omega[rr]));
            }
        }
        if (iter == 0) {
            for (rr = 0; rr < 8; ++rr)
                a_scale[rr] = active[rr] ? qc_make(1.0, 0.0) : zero8[rr];
            status = v8_vec_op(n, 5, vr, 0, 0, vp, a_scale, 0, 0);
        } else {
            status = v8_vec_op(n, 4, vr, vp, vv, vp, 0, omega, beta);
        }
        if (status != QSW_STATUS_OK) break;
        status = wide_mg_schur_v8_raw(b, vv, vp, sm_clover_target,
                                      sm_inv_other, parity, vtmp0, vtmp1);
        if (status != QSW_STATUS_OK) break;
        status = v8_dot_op(n, vrhat, vv, den);
        if (status != QSW_STATUS_OK) break;
        for (rr = 0; rr < 8; ++rr) {
            if (!active[rr] || qc_abs2(den[rr]) <= 1e-300) {
                alpha[rr] = zero8[rr];
                if (active[rr]) {
                    active[rr] = 0;
                    qsw_host_v8_zero_lane(vr, n, rr);
                }
            } else {
                alpha[rr] = qc_div(rho[rr], den[rr]);
            }
            a_neg[rr] = qc_make(-alpha[rr].re, -alpha[rr].im);
            sv_done[rr] = 0;
        }
        status = v8_vec_op(n, 2, vr, vv, 0, vsv, a_neg, 0, 0);
        if (status != QSW_STATUS_OK) break;
        status = v8_dot_op(n, vsv, vsv, snacc);
        if (status != QSW_STATUS_OK) break;
        for (rr = 0; rr < 8; ++rr)
            if (active[rr] && snacc[rr].re <= target2[rr]) sv_done[rr] = 1;
        status = wide_mg_schur_v8_raw(b, vtv, vsv, sm_clover_target,
                                      sm_inv_other, parity, vtmp0, vtmp1);
        if (status != QSW_STATUS_OK) break;
        status = v8_dot2_op(n, vtv, vsv, ts, tt);
        if (status != QSW_STATUS_OK) break;
        for (rr = 0; rr < 8; ++rr) {
            if (!active[rr]) {
                omega[rr] = zero8[rr];
                alpha[rr] = zero8[rr];
                continue;
            }
            if (sv_done[rr]) {
                omega[rr] = zero8[rr];
                continue;
            }
            if (qc_abs2(tt[rr]) <= 1e-300 || qc_abs2(ts[rr]) <= 1e-300) {
                omega[rr] = zero8[rr];
                alpha[rr] = zero8[rr];
                active[rr] = 0;
                qsw_host_v8_zero_lane(vr, n, rr);
                continue;
            }
            omega[rr] = qc_div(ts[rr], tt[rr]);
            if (qc_abs2(omega[rr]) <= 1e-300) {
                omega[rr] = zero8[rr];
                alpha[rr] = zero8[rr];
                active[rr] = 0;
                qsw_host_v8_zero_lane(vr, n, rr);
            }
        }
        status = v8_vec_op(n, 3, vx, vp, vsv, vx, alpha, omega, 0);
        if (status != QSW_STATUS_OK) break;
        for (rr = 0; rr < 8; ++rr)
            a_neg[rr] = qc_make(-omega[rr].re, -omega[rr].im);
        status = v8_vec_op(n, 2, vsv, vtv, 0, vr, a_neg, 0, 0);
        if (status != QSW_STATUS_OK) break;
        /* ||r||^2 with r = sv - omega*tv from already-reduced dots:
         * <r,r> = <sv,sv> - w*<sv,tv> - conj(w)*<tv,sv> + |w|^2*<tv,tv>. */
        for (rr = 0; rr < 8; ++rr) {
            if (!active[rr]) {
                rnorm[rr] = zero8[rr];
                continue;
            }
            {
                qsw_acc t1 = qc_mul(omega[rr], qc_conj(ts[rr]));
                qsw_acc t2 = qc_mul(qc_conj(omega[rr]), ts[rr]);
                double om2 = omega[rr].re * omega[rr].re +
                             omega[rr].im * omega[rr].im;
                qsw_acc rn = qc_sub(qc_sub(snacc[rr], t1), t2);
                rn = qc_add(rn, qc_make(om2 * tt[rr].re, 0.0));
                rnorm[rr] = rn;
            }
        }
        for (rr = 0; rr < 8; ++rr) {
            if (!active[rr]) continue;
            rho_old[rr] = rho[rr];
            if (sv_done[rr] || rnorm[rr].re <= target2[rr]) {
                active[rr] = 0;
                qsw_host_v8_zero_lane(vr, n, rr);
            }
        }
        any = 0;
        for (rr = 0; rr < E; ++rr)
            if (active[rr]) any = 1;
        if (!any) break;
    }
    if (status == QSW_STATUS_OK) {
        for (rr = 0; rr < 8; ++rr) { srcp[rr] = 0; dstp[rr] = 0; }
        srcp[0] = vx;
        for (col = 0; col < E; ++col)
            dstp[col] = (char *)flat + (size_t)col * bytes;
        status = spawn_v8_conv(3, E, n, srcp, dstp);
    }
done:
    free(raw);
    return status;
}

typedef struct {
    int E, X, Y, Z, T, max_iter;
    int64_t ncompact, nfull;
} QswStrictLevelGeom;

static int strict_fill_geom(const int32_t *p, int level, int dtype,
                            QswStrictLevelGeom *g)
{
    int E, X, Y, Z, T, max_iter, lv_dtype, i;
    int dims[5];
    int64_t v;
    if (!strict_read_level_params(p, level, &E, &X, &Y, &Z, &T,
                                  &max_iter, &lv_dtype))
        return 0;
    if (lv_dtype != dtype) return 0;
    dims[0] = E; dims[1] = X; dims[2] = Y; dims[3] = Z; dims[4] = T;
    v = 1;
    for (i = 0; i < 5; ++i) {
        if ((uint64_t)v > (uint64_t)INT64_MAX / (uint64_t)dims[i])
            return 0;
        v *= dims[i];
    }
    g->E = E; g->X = X; g->Y = Y; g->Z = Z; g->T = T;
    g->max_iter = max_iter;
    g->nfull = v;
    g->ncompact = v / 2;
    return 1;
}

typedef struct {
    const int32_t *p;
    const int64_t *s;
    int dtype;
    int parity;
    int start_level;
    int num_levels;
    int smoother_steps;
    double tol[5];
    QswStrictLevelGeom geom[5];
    int64_t links[5];
    int64_t onsite[5];
    int64_t null_vecs[5];
    void *pc[5];
    void *x[5];
    void *r[5];
    void *v[5];
    void *tmp[5];
    void *scratch[5];
    void *rhat[5];
    void *pvec[5];
    void *tvec[5];
    void *full_in[5];
    void *corr[5];
    void *mem;
    unsigned long long bytes;
} QswStrictVcycleCtx;

static int strict_vcycle_smooth(QswStrictVcycleCtx *c, int level,
                                void *x, void *r)
{
    int64_t i, n = c->geom[level].ncompact;
    int step, status;
    double floor = (c->dtype == QSW_LAT_C64) ? 1e-20 : 1e-40;
    for (step = 0; step < c->smoother_steps; ++step) {
        qsw_acc num, vv, alpha;
        status = applyMultigridStrictMatPCQsw(
            (long long)(intptr_t)c->v[level], (long long)(intptr_t)r,
            c->links[level], (long long)(intptr_t)c->scratch[level],
            (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
            c->geom[level].E, c->geom[level].X, c->geom[level].Y,
            c->geom[level].Z, c->geom[level].T, c->parity);
        if (status != QSW_STATUS_OK) return status;
        num = strict_vdot(c->v[level], r, c->dtype, n);
        vv = strict_vdot(c->v[level], c->v[level], c->dtype, n);
        if (!(vv.re > floor) || !isfinite((double)num.re) ||
            !isfinite((double)num.im) || !isfinite((double)vv.re))
            return QSW_STATUS_OK;
        alpha = qc_div(num, vv);
        strict_vaxpy(x, r, alpha, c->dtype, n);
        strict_vsubmul(r, c->v[level], alpha, c->dtype, n);
    }
    return QSW_STATUS_OK;
}

static int strict_vcycle_coarsest(QswStrictVcycleCtx *c, int level,
                                  int max_iter, double tol)
{
    void *x = c->x[level];
    void *r = c->r[level];
    void *v = c->v[level];
    void *svec = c->tmp[level];
    void *rhat = c->rhat[level];
    void *pvec = c->pvec[level];
    void *tvec = c->tvec[level];
    const void *prep = c->pc[level];
    int64_t i, n = c->geom[level].ncompact;
    qsw_acc rho, rho_old, alpha, omega, beta, denom, ts_acc, tt_acc;
    double floor = (c->dtype == QSW_LAT_C64) ? 1e-20 : 1e-40;
    qsw_acc bnorm;
    double bnorm2;
    if (!(tol > 0.0 && tol < 1.0))
        tol = (c->dtype == QSW_LAT_C64) ? 1e-6 : 1e-12;
    strict_vzero(x, c->dtype, n);
    strict_vcopy(r, prep, c->dtype, n);
    strict_vcopy(rhat, r, c->dtype, n);
    strict_vzero(pvec, c->dtype, n);
    strict_vzero(v, c->dtype, n);
    bnorm = strict_vdot(prep, prep, c->dtype, n);
    bnorm2 = bnorm.re > 0.0 ? bnorm.re : 0.0;
    if (!(bnorm2 > 0.0)) return QSW_STATUS_OK;
    if (max_iter <= 0) max_iter = 100;
    rho_old = qc_make(1.0, 0.0);
    alpha = qc_make(1.0, 0.0);
    omega = qc_make(1.0, 0.0);
    {
        double target = tol * tol * bnorm2;
        int iter;
        for (iter = 0; iter < max_iter; ++iter) {
            int status;
            rho = strict_vdot(rhat, r, c->dtype, n);
            if (qc_abs2(rho) <= floor) break;
            beta = qc_mul(qc_div(rho, rho_old), qc_div(alpha, omega));
            strict_vp_update(pvec, r, pvec, v, omega, beta,
                             c->dtype, n);
            status = applyMultigridStrictMatPCQsw(
                (long long)(intptr_t)v, (long long)(intptr_t)pvec,
                c->links[level], (long long)(intptr_t)c->scratch[level],
                (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
                c->geom[level].E, c->geom[level].X, c->geom[level].Y,
                c->geom[level].Z, c->geom[level].T, c->parity);
            if (status != QSW_STATUS_OK) return status;
            denom = strict_vdot(rhat, v, c->dtype, n);
            if (qc_abs2(denom) <= floor) break;
            alpha = qc_div(rho, denom);
            strict_vadd_scaled(svec, r, v, qc_neg(alpha), c->dtype, n);
            {
                qsw_acc sn = strict_vdot(svec, svec, c->dtype, n);
                if (sn.re <= target) {
                    strict_vaxpy(x, pvec, alpha, c->dtype, n);
                    break;
                }
            }
            status = applyMultigridStrictMatPCQsw(
                (long long)(intptr_t)tvec, (long long)(intptr_t)svec,
                c->links[level], (long long)(intptr_t)c->scratch[level],
                (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
                c->geom[level].E, c->geom[level].X, c->geom[level].Y,
                c->geom[level].Z, c->geom[level].T, c->parity);
            if (status != QSW_STATUS_OK) return status;
            ts_acc = strict_vdot(tvec, svec, c->dtype, n);
            tt_acc = strict_vdot(tvec, tvec, c->dtype, n);
            if (qc_abs2(tt_acc) <= floor) break;
            omega = qc_div(ts_acc, tt_acc);
            if (qc_abs2(omega) <= floor) break;
            strict_vadd3(x, x, pvec, alpha, svec, omega, c->dtype, n);
            strict_vadd_scaled(r, svec, tvec, qc_neg(omega), c->dtype, n);
            {
                qsw_acc rn = strict_vdot(r, r, c->dtype, n);
                if (rn.re <= target) break;
            }
            rho_old = rho;
        }
    }
    return QSW_STATUS_OK;
}

static int strict_vcycle_recurse(QswStrictVcycleCtx *c, int level,
                                 const void *full_rhs, void *full_out)
{
    QswStrictLevelGeom *g = &c->geom[level];
    int status;
    status = applyMultigridStrictPrepareQsw(
        (long long)(intptr_t)c->pc[level], (long long)(intptr_t)full_rhs,
        c->links[level], c->onsite[level],
        (long long)(intptr_t)c->scratch[level],
        (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
        g->E, g->X, g->Y, g->Z, g->T, c->parity);
    if (status != QSW_STATUS_OK) return status;
    strict_vzero(c->x[level], c->dtype, g->ncompact);
    if (level == c->num_levels - 1) {
        status = strict_vcycle_coarsest(c, level, g->max_iter, c->tol[level]);
    } else {
        QswStrictLevelGeom *child = &c->geom[level + 1];
        int64_t i, n = g->ncompact;
        strict_vcopy(c->r[level], c->pc[level], c->dtype, n);
        status = strict_vcycle_smooth(c, level, c->x[level], c->r[level]);
        if (status != QSW_STATUS_OK) return status;
        status = applyMultigridStrictRestrictQsw(
            (long long)(intptr_t)c->full_in[level + 1],
            (long long)(intptr_t)c->r[level], c->null_vecs[level],
            (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
            child->E, g->E, g->X, g->Y, g->Z, g->T,
            child->X, child->Y, child->Z, child->T, c->parity);
        if (status != QSW_STATUS_OK) return status;
        status = strict_vcycle_recurse(
            c, level + 1, c->full_in[level + 1], c->corr[level]);
        if (status != QSW_STATUS_OK) return status;
        status = applyMultigridStrictProLongQsw(
            (long long)(intptr_t)c->tmp[level],
            (long long)(intptr_t)c->corr[level], c->null_vecs[level],
            (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
            child->E, g->E, g->X, g->Y, g->Z, g->T,
            child->X, child->Y, child->Z, child->T, c->parity);
        if (status != QSW_STATUS_OK) return status;
        strict_vaxpy(c->x[level], c->tmp[level], qc_make(1.0, 0.0),
                     c->dtype, n);
        status = applyMultigridStrictMatPCQsw(
            (long long)(intptr_t)c->v[level],
            (long long)(intptr_t)c->x[level],
            c->links[level], (long long)(intptr_t)c->scratch[level],
            (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
            g->E, g->X, g->Y, g->Z, g->T, c->parity);
        if (status != QSW_STATUS_OK) return status;
        strict_vadd_scaled(c->r[level], c->pc[level], c->v[level],
                           qc_make(-1.0, 0.0), c->dtype, n);
        status = strict_vcycle_smooth(c, level, c->x[level], c->r[level]);
    }
    if (status != QSW_STATUS_OK) return status;
    return applyMultigridStrictReconstructQsw(
        (long long)(intptr_t)full_out, (long long)(intptr_t)full_rhs,
        (long long)(intptr_t)c->x[level], c->links[level], c->onsite[level],
        (long long)(intptr_t)c->scratch[level],
        (long long)(intptr_t)c->s, (long long)(intptr_t)c->p,
        g->E, g->X, g->Y, g->Z, g->T, c->parity);
}

static void strict_vcycle_ctx_free(QswStrictVcycleCtx *c)
{
    if (c != 0) {
        free(c->mem);
        free(c);
    }
}

static int strict_vcycle_ctx_build(const int32_t *p, const int64_t *s,
                                   int start_level, int num_levels,
                                   int dtype, int parity,
                                   QswStrictVcycleCtx **out_ctx)
{
    QswStrictVcycleCtx *c;
    int lev, start, last, slot;
    uint64_t elems = 0;
    size_t csize, bytes = 0;
    void *mem = 0;
    char *cur;
    if (out_ctx == 0) return QSW_STATUS_INVALID;
    *out_ctx = 0;
    if (p == 0 || s == 0 ||
        (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128) ||
        num_levels < 2 || num_levels > 5 ||
        start_level < 1 || start_level >= num_levels ||
        (parity != 0 && parity != 1))
        return QSW_STATUS_INVALID;
    c = (QswStrictVcycleCtx *)calloc(1, sizeof(*c));
    if (c == 0) return QSW_STATUS_MEMORY;
    c->p = p;
    c->s = s;
    c->dtype = dtype;
    c->parity = parity;
    c->start_level = start_level;
    c->num_levels = num_levels;
    c->smoother_steps = p[QSW_MG_MU_PRE] > 0 ? p[QSW_MG_MU_PRE] : 2;
    start = start_level;
    last = num_levels - 1;
    for (lev = start; lev <= last; ++lev) {
        int ab = 60 + 4 * (lev - 1);
        if (!strict_fill_geom(p, lev, dtype, &c->geom[lev])) {
            free(c);
            return QSW_STATUS_INVALID;
        }
        c->links[lev] = s[ab + 2];
        c->onsite[lev] = s[ab + 3];
        if (c->links[lev] == 0 || c->onsite[lev] == 0) {
            free(c);
            return QSW_STATUS_INVALID;
        }
        if (lev < last) {
            c->null_vecs[lev] = s[ab + 0];
            if (c->null_vecs[lev] == 0) {
                free(c);
                return QSW_STATUS_INVALID;
            }
        }
    }
    c->tol[last] = 0.0;
    slot = slot_index(p);
    if (slot >= 0 && slot < QSW_MAX_SET_SLOTS && g_sets[slot].valid) {
        int li = last - 1;
        if (li >= 0 && li < 4) c->tol[last] = g_sets[slot].level_atol[li];
    }
    if (!(c->tol[last] > 0.0) || !isfinite(c->tol[last])) {
        free(c);
        return QSW_STATUS_INVALID;
    }
    for (lev = start; lev <= last; ++lev) {
        uint64_t ncomp = (uint64_t)c->geom[lev].ncompact;
        uint64_t nfull = (uint64_t)c->geom[lev].nfull;
        if (ncomp > (UINT64_MAX - elems) / 9ULL) {
            free(c);
            return QSW_STATUS_MEMORY;
        }
        elems += 9ULL * ncomp;
        if (lev > start) {
            if (nfull > UINT64_MAX - elems) {
                free(c);
                return QSW_STATUS_MEMORY;
            }
            elems += nfull;
        }
        if (lev < last) {
            uint64_t child_full = (uint64_t)c->geom[lev + 1].nfull;
            if (child_full > UINT64_MAX - elems) {
                free(c);
                return QSW_STATUS_MEMORY;
            }
            elems += child_full;
        }
    }
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    if (elems > (uint64_t)SIZE_MAX / (uint64_t)csize) {
        free(c);
        return QSW_STATUS_MEMORY;
    }
    bytes = (size_t)elems * csize;
    mem = malloc(bytes);
    if (mem == 0) {
        free(c);
        return QSW_STATUS_MEMORY;
    }
    cur = (char *)mem;
    for (lev = start; lev <= last; ++lev) {
        size_t nbytes = (size_t)c->geom[lev].ncompact * csize;
        c->pc[lev] = cur; cur += nbytes;
        c->x[lev] = cur; cur += nbytes;
        c->r[lev] = cur; cur += nbytes;
        c->v[lev] = cur; cur += nbytes;
        c->tmp[lev] = cur; cur += nbytes;
        c->scratch[lev] = cur; cur += nbytes;
        c->rhat[lev] = cur; cur += nbytes;
        c->pvec[lev] = cur; cur += nbytes;
        c->tvec[lev] = cur; cur += nbytes;
        if (lev > start) {
            c->full_in[lev] = cur;
            cur += (size_t)c->geom[lev].nfull * csize;
        }
        if (lev < last) {
            c->corr[lev] = cur;
            cur += (size_t)c->geom[lev + 1].nfull * csize;
        }
    }
    c->mem = mem;
    c->bytes = (unsigned long long)bytes;
    *out_ctx = c;
    return QSW_STATUS_OK;
}

QSW_API int applyMultigridStrictInitQsw(
    long long set_ptrs, long long params, int start_level,
    unsigned long long *allocated_bytes)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int64_t *s = (int64_t *)(intptr_t)set_ptrs;
    QswStrictHierarchy *h;
    QswStrictVcycleCtx *ctx = 0;
    int dtype, num_levels, lev, E, X, Y, Z, T, max_iter, lv_dtype, parity;
    int status;
    if (allocated_bytes != 0) *allocated_bytes = 0;
    if (p == 0 || s == 0 || allocated_bytes == 0) return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128)
        return QSW_STATUS_INVALID;
    num_levels = p[QSW_MG_NUM_LEVEL];
    if (num_levels < 2 || num_levels > 5 ||
        start_level < 1 || start_level >= num_levels)
        return QSW_STATUS_INVALID;
    parity = p[QSW_PARITY];
    if (parity != 0 && parity != 1) return QSW_STATUS_INVALID;
    if (s[80] != 0) return QSW_STATUS_INVALID;
    for (lev = start_level; lev < num_levels; ++lev) {
        if (!strict_read_level_params(p, lev, &E, &X, &Y, &Z, &T,
                                      &max_iter, &lv_dtype))
            return QSW_STATUS_INVALID;
        if (lv_dtype != dtype) return QSW_STATUS_INVALID;
        if (s[60 + 4 * (lev - 1) + 2] == 0 ||
            s[60 + 4 * (lev - 1) + 3] == 0)
            return QSW_STATUS_INVALID;
        if (lev < num_levels - 1 && s[60 + 4 * (lev - 1)] == 0)
            return QSW_STATUS_INVALID;
    }
    status = strict_vcycle_ctx_build(p, s, start_level, num_levels, dtype,
                                     parity, &ctx);
    if (status != QSW_STATUS_OK) return status;
    h = (QswStrictHierarchy *)malloc(sizeof(*h));
    if (h == 0) {
        strict_vcycle_ctx_free(ctx);
        return QSW_STATUS_MEMORY;
    }
    memset(h, 0, sizeof(*h));
    h->magic = QSW_STRICT_HIERARCHY_MAGIC;
    h->dtype = dtype;
    h->start_level = start_level;
    h->num_levels = num_levels;
    h->allocated_bytes = 4096ULL + (ctx != 0 ? ctx->bytes : 0ULL);
    h->vctx = ctx;
    s[80] = (int64_t)(intptr_t)h;
    if (allocated_bytes != 0) *allocated_bytes = h->allocated_bytes;
    return QSW_STATUS_OK;
}

QSW_API int applyMultigridStrictEndQsw(long long set_ptrs, long long params)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    int64_t *s = (int64_t *)(intptr_t)set_ptrs;
    int dtype;
    if (p == 0 || s == 0) return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128)
        return QSW_STATUS_INVALID;
    if (s[80] == 0) return QSW_STATUS_OK;
    {
        QswStrictHierarchy *h = (QswStrictHierarchy *)(uintptr_t)s[80];
        if (h->magic != QSW_STRICT_HIERARCHY_MAGIC) return QSW_STATUS_INVALID;
        if (h->dtype != dtype) return QSW_STATUS_INVALID;
        strict_vcycle_ctx_free((QswStrictVcycleCtx *)h->vctx);
        h->vctx = 0;
        h->magic = 0;
        free(h);
        s[80] = 0;
    }
    return QSW_STATUS_OK;
}

QSW_API int applyMultigridStrictVCycleQsw(
    long long full_out, long long full_rhs, long long set_ptrs,
    long long params, int start_level, unsigned long long *allocated_bytes)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswStrictHierarchy *h;
    QswStrictVcycleCtx *c;
    QswStrictVcycleCtx *temp = 0;
    int dtype, parity, status;
    if (allocated_bytes != 0) *allocated_bytes = 0;
    if (p == 0 || s == 0 || full_out == 0 || full_rhs == 0 ||
        allocated_bytes == 0)
        return QSW_STATUS_INVALID;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128)
        return QSW_STATUS_INVALID;
    if (s[80] == 0) {
        parity = p[QSW_PARITY];
        status = strict_vcycle_ctx_build(p, s, start_level, p[QSW_MG_NUM_LEVEL],
                                         dtype, parity, &temp);
        if (status != QSW_STATUS_OK) return status;
        if (allocated_bytes != 0)
            *allocated_bytes = 4096ULL + temp->bytes;
        status = strict_vcycle_recurse(temp, start_level,
                                       (const void *)(intptr_t)full_rhs,
                                       (void *)(intptr_t)full_out);
        strict_vcycle_ctx_free(temp);
        return status;
    }
    h = strict_hierarchy_get(s, p);
    if (h == 0) return QSW_STATUS_INVALID;
    if (start_level != h->start_level) return QSW_STATUS_INVALID;
    if (allocated_bytes != 0) *allocated_bytes = h->allocated_bytes;
    c = (QswStrictVcycleCtx *)h->vctx;
    if (c == 0) return QSW_STATUS_INVALID;
    if (p[QSW_PARITY] != c->parity) return QSW_STATUS_INVALID;
    return strict_vcycle_recurse(c, start_level, (const void *)(intptr_t)full_rhs,
                                 (void *)(intptr_t)full_out);
}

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
    unsigned long long *allocated_bytes)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswStrictHierarchy *h;
    QswBase b;
    QswStrictLevelGeom lg;
    int dtype, status = QSW_STATUS_OK, parity, d, num_iter = 0;
    int conv = 0, inner = 0, col, row, cycle, step;
    int64_t fine_n, coarse_n, i;
    size_t csize, fine_bytes, coarse_bytes;
    unsigned long long required;
    uint64_t felems, elems;
    qsw_acc *H = 0, *cs = 0, *sn = 0, *g = 0, *y = 0;
    void *mem = 0, *tmp0 = 0, *tmp1 = 0;
    void *rvec, *wvec, *xvec, *svec, *crhs, *cout;
    char *cur, *vbase, *zbase;
    double bnorm, residual, target, beta, next_norm, denom_d;
    double eps = (p != 0 && p[QSW_DATA_TYPE] == QSW_LAT_C64) ? 1e-20 : 1e-30;
    double floor = (p != 0 && p[QSW_DATA_TYPE] == QSW_LAT_C64) ? 1e-20 : 1e-40;
    if (iterations != 0) *iterations = 0;
    if (converged != 0) *converged = 0;
    if (final_true_residual != 0) *final_true_residual = INFINITY;
    if (allocated_bytes != 0) *allocated_bytes = 0;
    if (p == 0 || s == 0 || full_out == 0 || full_rhs == 0 || gauge == 0 ||
        clover_ee == 0 || clover_oo == 0 || clover_ee_inv == 0 ||
        clover_oo_inv == 0 || fine_null_vectors == 0 ||
        iterations == 0 || converged == 0 || final_true_residual == 0 ||
        allocated_bytes == 0 || fine_E <= 0 || fine_X <= 0 || fine_Y <= 0 ||
        fine_Z <= 0 || fine_T <= 0 || coarse_E <= 0 || coarse_X <= 0 ||
        coarse_Y <= 0 || coarse_Z <= 0 || coarse_T <= 0 ||
        restart <= 0 || max_iter <= 0 || !(tolerance > 0.0) ||
        tolerance >= 1.0 || nu_pre < 0 || nu_post < 0) {
        return QSW_STATUS_INVALID;
    }
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128)
        return QSW_STATUS_INVALID;
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    if ((size_t)element_bytes != csize) return QSW_STATUS_INVALID;
    h = strict_hierarchy_get(s, p);
    if (h == 0 || h->start_level != 1) return QSW_STATUS_INVALID;
    parity = p[QSW_PARITY];
    if (parity != 0 && parity != 1) return QSW_STATUS_INVALID;
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    for (d = 0; d < 4; ++d) {
        if (b.phase[d] != 1) return QSW_STATUS_INVALID;
    }
    b.gauge = (const void *)(intptr_t)gauge;
    if (fine_E != 12 || fine_X != b.dims[0] || fine_Y != b.dims[1] ||
        fine_Z != b.dims[2] || fine_T != b.dims[3])
        return QSW_STATUS_INVALID;
    fine_n = (int64_t)fine_E * (int64_t)b.half_sites;
    if (fine_n <= 0) return QSW_STATUS_INVALID;
    if (!strict_fill_geom(p, 1, dtype, &lg)) return QSW_STATUS_INVALID;
    if (lg.E != coarse_E || lg.X != coarse_X || lg.Y != coarse_Y ||
        lg.Z != coarse_Z || lg.T != coarse_T)
        return QSW_STATUS_INVALID;
    coarse_n = lg.nfull;
    if (coarse_n <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)fine_n >
        UINT64_MAX / (uint64_t)(2ULL * (uint64_t)restart + 5ULL))
        return QSW_STATUS_MEMORY;
    felems = (2ULL * (uint64_t)restart + 5ULL) * (uint64_t)fine_n;
    if ((uint64_t)coarse_n > (UINT64_MAX - felems) / 2ULL)
        return QSW_STATUS_MEMORY;
    elems = felems + 2ULL * (uint64_t)coarse_n;
    if (elems > (uint64_t)SIZE_MAX / (uint64_t)csize)
        return QSW_STATUS_MEMORY;
    required = (unsigned long long)(elems * (uint64_t)csize);
    if (max_workspace_bytes < required) return QSW_STATUS_MEMORY;
    fine_bytes = (size_t)fine_n * csize;
    coarse_bytes = (size_t)coarse_n * csize;
    mem = malloc((size_t)required);
    if (mem == 0) return QSW_STATUS_MEMORY;
    tmp0 = malloc(fine_bytes);
    tmp1 = malloc(fine_bytes);
    if (tmp0 == 0 || tmp1 == 0) {
        status = QSW_STATUS_MEMORY;
        goto cleanup;
    }
    if ((uint64_t)(restart + 1) * (uint64_t)restart >
        (uint64_t)SIZE_MAX / sizeof(qsw_acc)) {
        status = QSW_STATUS_MEMORY;
        goto cleanup;
    }
    H = (qsw_acc *)calloc((size_t)(restart + 1) * (size_t)restart,
                          sizeof(qsw_acc));
    cs = (qsw_acc *)malloc((size_t)restart * sizeof(qsw_acc));
    sn = (qsw_acc *)malloc((size_t)restart * sizeof(qsw_acc));
    g = (qsw_acc *)malloc((size_t)(restart + 1) * sizeof(qsw_acc));
    y = (qsw_acc *)malloc((size_t)(restart + 1) * sizeof(qsw_acc));
    if (H == 0 || cs == 0 || sn == 0 || g == 0 || y == 0) {
        status = QSW_STATUS_MEMORY;
        goto cleanup;
    }
    *allocated_bytes = required;
    cur = (char *)mem;
    vbase = cur;
    cur += (size_t)(restart + 1) * fine_bytes;
    zbase = cur;
    cur += (size_t)restart * fine_bytes;
    rvec = cur; cur += fine_bytes;
    wvec = cur; cur += fine_bytes;
    xvec = cur; cur += fine_bytes;
    svec = cur; cur += fine_bytes;
    crhs = cur; cur += coarse_bytes;
    cout = cur; cur += coarse_bytes;

    status = strict_fine_prepare_raw(
        &b, rvec, (const void *)(intptr_t)full_rhs,
        (const void *)(intptr_t)clover_ee_inv,
        (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
        fine_bytes);
    if (status != QSW_STATUS_OK) goto cleanup;
    bnorm = sqrt(strict_norm2(rvec, dtype, fine_n));
    if (p[QSW_USE_INITIAL_GUESS] != 0) {
        const void *initial = (const char *)(intptr_t)full_out +
                              (size_t)parity * fine_bytes;
        strict_vcopy(xvec, initial, dtype, fine_n);
    } else {
        strict_vzero(xvec, dtype, fine_n);
    }
    status = strict_fine_matpc_raw(
        &b, wvec, xvec, (const void *)(intptr_t)clover_ee_inv,
        (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
        fine_bytes);
    if (status != QSW_STATUS_OK) goto cleanup;
    strict_vsubmul(rvec, wvec, qc_make(1.0, 0.0), dtype, fine_n);
    residual = sqrt(strict_norm2(rvec, dtype, fine_n));
    if (!(bnorm > 0.0)) {
        strict_vzero(xvec, dtype, fine_n);
        strict_vzero(rvec, dtype, fine_n);
        residual = 0.0;
        num_iter = 0;
        conv = 1;
        status = strict_fine_reconstruct_raw(
            &b, (void *)(intptr_t)full_out,
            (const void *)(intptr_t)full_rhs, xvec,
            (const void *)(intptr_t)clover_ee_inv,
            (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
            fine_bytes);
        *iterations = 0;
        *converged = 1;
        *final_true_residual = 0.0;
        goto cleanup;
    }
    target = tolerance * bnorm;
    conv = residual <= target;
    while (!conv && num_iter < max_iter) {
        void *V0 = vbase;
        inner = 0;
        beta = residual;
        if (!(beta > 0.0) || !isfinite(beta)) {
            status = QSW_STATUS_INTERNAL;
            goto cleanup;
        }
        strict_vscale_copy(V0, rvec, qc_make(1.0 / beta, 0.0),
                           dtype, fine_n);
        memset(H, 0, (size_t)(restart + 1) * (size_t)restart *
                       sizeof(qsw_acc));
        for (i = 0; i < restart; ++i) {
            cs[i] = qc_make(1.0, 0.0);
            sn[i] = qc_make(0.0, 0.0);
            y[i] = qc_make(0.0, 0.0);
        }
        for (i = 0; i <= restart; ++i) g[i] = qc_make(0.0, 0.0);
        g[0] = qc_make(beta, 0.0);
        cycle = restart;
        if (cycle > max_iter - num_iter) cycle = max_iter - num_iter;
        for (col = 0; col < cycle; ++col) {
            void *Vcol = vbase + (size_t)col * fine_bytes;
            void *Zcol = zbase + (size_t)col * fine_bytes;
            void *Vnext = vbase + (size_t)(col + 1) * fine_bytes;
            qsw_acc diagonal, next_h, old_g;
            /* Precondition: fine smooth -> restrict -> recursive coarse
             * V-cycle -> prolong -> residual -> fine smooth. */
            strict_vzero(Zcol, dtype, fine_n);
            strict_vcopy(rvec, Vcol, dtype, fine_n);
            status = strict_fine_smooth_raw(
                &b, Zcol, rvec, (const void *)(intptr_t)clover_ee_inv,
                (const void *)(intptr_t)clover_oo_inv, parity, nu_pre,
                tmp0, tmp1, svec, fine_n, fine_bytes);
            if (status != QSW_STATUS_OK) goto cleanup;
            status = applyMultigridStrictRestrictQsw(
                (long long)(intptr_t)crhs, (long long)(intptr_t)rvec,
                fine_null_vectors, set_ptrs, params, coarse_E, fine_E,
                fine_X, fine_Y, fine_Z, fine_T, coarse_X, coarse_Y,
                coarse_Z, coarse_T, parity);
            if (status != QSW_STATUS_OK) goto cleanup;
            {
                unsigned long long tmp_alloc = 0;
                status = applyMultigridStrictVCycleQsw(
                    (long long)(intptr_t)cout, (long long)(intptr_t)crhs,
                    set_ptrs, params, h->start_level, &tmp_alloc);
                if (status != QSW_STATUS_OK) goto cleanup;
            }
            status = applyMultigridStrictProLongQsw(
                (long long)(intptr_t)svec, (long long)(intptr_t)cout,
                fine_null_vectors, set_ptrs, params, coarse_E, fine_E,
                fine_X, fine_Y, fine_Z, fine_T, coarse_X, coarse_Y,
                coarse_Z, coarse_T, parity);
            if (status != QSW_STATUS_OK) goto cleanup;
            strict_vaxpy(Zcol, svec, qc_make(1.0, 0.0), dtype, fine_n);
            if (nu_post > 0) {
                status = strict_fine_matpc_raw(
                    &b, wvec, Zcol, (const void *)(intptr_t)clover_ee_inv,
                    (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
                    fine_bytes);
                if (status != QSW_STATUS_OK) goto cleanup;
                strict_vadd_scaled(rvec, Vcol, wvec, qc_make(-1.0, 0.0),
                                   dtype, fine_n);
                status = strict_fine_smooth_raw(
                    &b, Zcol, rvec, (const void *)(intptr_t)clover_ee_inv,
                    (const void *)(intptr_t)clover_oo_inv, parity, nu_post,
                    tmp0, tmp1, svec, fine_n, fine_bytes);
                if (status != QSW_STATUS_OK) goto cleanup;
            }
            status = strict_fine_matpc_raw(
                &b, wvec, Zcol, (const void *)(intptr_t)clover_ee_inv,
                (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
                fine_bytes);
            if (status != QSW_STATUS_OK) goto cleanup;
            for (row = 0; row <= col; ++row) {
                void *Vrow = vbase + (size_t)row * fine_bytes;
                qsw_acc coeff = strict_vdot(Vrow, wvec, dtype, fine_n);
                H[(size_t)row * restart + col] = coeff;
                strict_vsubmul(wvec, Vrow, coeff, dtype, fine_n);
            }
            next_norm = sqrt(strict_norm2(wvec, dtype, fine_n));
            H[(size_t)(col + 1) * restart + col] =
                qc_make(next_norm, 0.0);
            if (next_norm > eps) {
                strict_vscale_copy(Vnext, wvec,
                                   qc_make(1.0 / next_norm, 0.0),
                                   dtype, fine_n);
            } else {
                strict_vzero(Vnext, dtype, fine_n);
            }
            for (row = 0; row < col; ++row) {
                qsw_acc upper = H[(size_t)row * restart + col];
                qsw_acc lower = H[(size_t)(row + 1) * restart + col];
                H[(size_t)row * restart + col] =
                    qc_add(qc_mul(qc_conj(cs[row]), upper),
                           qc_mul(qc_conj(sn[row]), lower));
                H[(size_t)(row + 1) * restart + col] =
                    qc_add(qc_mul(qc_neg(sn[row]), upper),
                           qc_mul(cs[row], lower));
            }
            diagonal = H[(size_t)col * restart + col];
            next_h = H[(size_t)(col + 1) * restart + col];
            denom_d = sqrt(qc_abs2(diagonal) + qc_abs2(next_h));
            if (denom_d > 0.0) {
                qsw_acc invd = qc_make(1.0 / denom_d, 0.0);
                sn[col] = qc_mul(next_h, invd);
                cs[col] = qc_mul(diagonal, invd);
                H[(size_t)col * restart + col] =
                    qc_add(qc_mul(qc_conj(cs[col]), diagonal),
                           qc_mul(qc_conj(sn[col]), next_h));
                H[(size_t)(col + 1) * restart + col] =
                    qc_make(0.0, 0.0);
            }
            old_g = g[col];
            g[col + 1] = qc_mul(qc_neg(sn[col]), old_g);
            g[col] = qc_mul(qc_conj(cs[col]), old_g);
            ++num_iter;
            inner = col + 1;
            if (sqrt(qc_abs2(g[col + 1])) <= target ||
                next_norm <= eps)
                break;
        }
        if (inner <= 0) {
            status = QSW_STATUS_INTERNAL;
            goto cleanup;
        }
        for (row = inner - 1; row >= 0; --row) {
            qsw_acc value = g[row];
            qsw_acc diagonal;
            for (col = row + 1; col < inner; ++col)
                value = qc_sub(value, qc_mul(
                    H[(size_t)row * restart + col], y[col]));
            diagonal = H[(size_t)row * restart + row];
            y[row] = qc_abs2(diagonal) == 0.0
                         ? qc_make(0.0, 0.0)
                         : qc_div(value, diagonal);
        }
        for (col = 0; col < inner; ++col) {
            void *Zcol = zbase + (size_t)col * fine_bytes;
            strict_vaxpy(xvec, Zcol, y[col], dtype, fine_n);
        }
        status = strict_fine_matpc_raw(
            &b, wvec, xvec, (const void *)(intptr_t)clover_ee_inv,
            (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
            fine_bytes);
        if (status != QSW_STATUS_OK) goto cleanup;
        status = strict_fine_prepare_raw(
            &b, rvec, (const void *)(intptr_t)full_rhs,
            (const void *)(intptr_t)clover_ee_inv,
            (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
            fine_bytes);
        if (status != QSW_STATUS_OK) goto cleanup;
        strict_vsubmul(rvec, wvec, qc_make(1.0, 0.0), dtype, fine_n);
        residual = sqrt(strict_norm2(rvec, dtype, fine_n));
        conv = residual <= target;
    }
    *iterations = num_iter;
    *converged = conv ? 1 : 0;
    *final_true_residual = residual;
    status = strict_fine_reconstruct_raw(
        &b, (void *)(intptr_t)full_out,
        (const void *)(intptr_t)full_rhs, xvec,
        (const void *)(intptr_t)clover_ee_inv,
        (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
        fine_bytes);

cleanup:
    free(H);
    free(cs);
    free(sn);
    free(g);
    free(y);
    free(tmp0);
    free(tmp1);
    free(mem);
    (void)inner;
    (void)step;
    return status;
}

/* Two-level Clover multigrid: restarted right-preconditioned FGMRES on the
 * fine odd-Schur MATPC operator (strict_fine_* helpers) with a wide 33-point
 * Galerkin coarse operator from applyMultigridBuildStencilTaggedQsw.  The
 * preconditioner is MR pre-smooth -> restrict -> coarse BiCGStab -> prolong ->
 * residual -> MR post-smooth.  Multi-rank rank-local slices use the existing
 * MPI coarse halo correction and collective coarse reductions.
 * When nu_post==0 the prolonged vector is complete, so the intermediate
 * residual matvec and duplicate post-smooth are skipped (L24 E8 20it solve
 * 5.65s -> 4.98s, identical residual).  Env PYQSW_MG_FGMRES_PROF=1 reports
 * per-stage timings; L24 profiling showed coarse ~63% of solve and scalar
 * double inner compute in the wide kernel as the next bottleneck. */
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
    unsigned long long *allocated_bytes)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    const void *mg_clover_target = 0;
    const void *mg_inv_other = 0;
    void *sm_clover_target = 0;
    void *sm_inv_other = 0;
    void *sm_inv_target = 0;
    void *sm_ee = 0, *sm_oo = 0, *sm_eei = 0, *sm_ooi = 0;
    const void *sm64_clover = 0, *sm64_inv_other = 0, *sm64_inv_target = 0;
    QswBase b64;
    void *g64 = 0;
    int mix64 = 0;
    int32_t p64[QSW_PARAMS_SIZE];
    void *in64 = 0, *z64 = 0, *w64 = 0, *tmp64a = 0, *tmp64b = 0;
    void *v64 = 0, *crhs64 = 0, *cout64 = 0;
    size_t c64_fine_bytes = 0, c64_coarse_bytes = 0;
    void *tgc = 0;
    size_t tgc_bytes = 0;
    const void *saved_tgc = 0;
    const void *saved_tgc_owner = 0;
    int tgc_set = 0;
    int dtype, status = QSW_STATUS_OK, parity, d, num_iter = 0;
    int conv = 0, inner = 0, col, row, cycle;
    int64_t fine_n, coarse_n, i;
    size_t csize, fine_bytes, coarse_bytes;
    unsigned long long required;
    uint64_t felems, elems;
    qsw_acc *H = 0, *cs = 0, *sn = 0, *g = 0, *y = 0;
    void *mem = 0, *tmp0 = 0, *tmp1 = 0;
    void *rvec, *wvec, *xvec, *svec, *crhs, *cout;
    char *cur, *vbase, *zbase;
    double bnorm, residual, target, beta, next_norm, denom_d;
    double eps = (p != 0 && p[QSW_DATA_TYPE] == QSW_LAT_C64) ? 1e-20 : 1e-30;
    double prof_pre = 0.0, prof_restrict = 0.0, prof_coarse = 0.0;
    double prof_prolong = 0.0, prof_post = 0.0, prof_mat = 0.0;
    double prof_ortho = 0.0, t_prof = 0.0;
    long long coarse_its_sum = 0;
    int prof_on = getenv("PYQSW_MG_FGMRES_PROF") != 0;
    int cits = 0;
    if (prof_on) {
        g_msym_dslash_s = g_msym_clover_s = 0.0;
        g_msym_p1_s = g_msym_mpi_s = g_msym_p2_s = 0.0;
        g_msym_dslash_spawns = 0;
    }
    if (iterations != 0) *iterations = 0;
    if (converged != 0) *converged = 0;
    if (final_true_residual != 0) *final_true_residual = INFINITY;
    if (allocated_bytes != 0) *allocated_bytes = 0;
    if (p == 0 || s == 0 || full_out == 0 || full_rhs == 0 || gauge == 0 ||
        clover_ee == 0 || clover_oo == 0 || clover_ee_inv == 0 ||
        clover_oo_inv == 0 || fine_null_vectors == 0 || sitting == 0 ||
        hop_nn == 0 || iterations == 0 || converged == 0 ||
        final_true_residual == 0 || allocated_bytes == 0 ||
        E <= 0 || e != 12 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
        restart <= 0 || max_iter <= 0 || !(tolerance > 0.0) ||
        tolerance >= 1.0 || nu_pre < 0 || nu_post < 0 ||
        coarse_max_iter < 0 || !(coarse_tol > 0.0)) {
        return QSW_STATUS_INVALID;
    }
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C64 && dtype != QSW_LAT_C128)
        return QSW_STATUS_INVALID;
    csize = (dtype == QSW_LAT_C128) ? sizeof(qsw_c128) : sizeof(qsw_c64);
    parity = p[QSW_PARITY];
    if (parity != 0 && parity != 1) return QSW_STATUS_INVALID;
    mg_clover_target = parity == 0
        ? (const void *)(intptr_t)clover_ee
        : (const void *)(intptr_t)clover_oo;
    mg_inv_other = parity == 0
        ? (const void *)(intptr_t)clover_oo_inv
        : (const void *)(intptr_t)clover_ee_inv;
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    if (dtype == QSW_LAT_C128 && mg_fine64_env_on())
        mix64 = 1;
    if ((dtype == QSW_LAT_C64 || mix64) && b.half_sites > 0) {
        const void *ce_p = (const void *)(intptr_t)clover_ee;
        const void *co_p = (const void *)(intptr_t)clover_oo;
        const void *cei_p = (const void *)(intptr_t)clover_ee_inv;
        const void *coi_p = (const void *)(intptr_t)clover_oo_inv;
        const void *g_p = (const void *)(intptr_t)gauge;
        int want_dtype = mix64 ? QSW_LAT_C128 : QSW_LAT_C64;
        if (g_wide_mg_cache.valid &&
            g_wide_mg_cache.dtype == want_dtype &&
            g_wide_mg_cache.gauge == g_p &&
            g_wide_mg_cache.ce == ce_p && g_wide_mg_cache.co == co_p &&
            g_wide_mg_cache.cei == cei_p && g_wide_mg_cache.coi == coi_p &&
            g_wide_mg_cache.half_sites == b.half_sites &&
            memcmp(g_wide_mg_cache.dims, b.dims, sizeof(b.dims)) == 0) {
            sm_ee = g_wide_mg_cache.sm_ee;
            sm_oo = g_wide_mg_cache.sm_oo;
            sm_eei = g_wide_mg_cache.sm_eei;
            sm_ooi = g_wide_mg_cache.sm_ooi;
            g64 = g_wide_mg_cache.g64;
            tgc = g_wide_mg_cache.tgc;
            tgc_bytes = g_wide_mg_cache.tgc_bytes;
        } else {
            int pack_ok = 0;
            wide_mg_cache_clear();
            if (!mix64) {
                if (pack_clover_sm_c64(ce_p, b.half_sites, &sm_ee) == 1 &&
                    pack_clover_sm_c64(co_p, b.half_sites, &sm_oo) == 1 &&
                    pack_clover_sm_c64(cei_p, b.half_sites, &sm_eei) == 1 &&
                    pack_clover_sm_c64(coi_p, b.half_sites, &sm_ooi) == 1)
                    pack_ok = 1;
            } else {
                size_t sm_bytes = (size_t)b.half_sites * 72u * 8u;
                size_t g_bytes = (size_t)72u * (size_t)b.half_sites * 8u;
                sm_ee = malloc(sm_bytes); sm_oo = malloc(sm_bytes);
                sm_eei = malloc(sm_bytes); sm_ooi = malloc(sm_bytes);
                g64 = malloc(g_bytes);
                if (sm_ee != 0 && sm_oo != 0 && sm_eei != 0 && sm_ooi != 0 &&
                    g64 != 0 &&
                    mixed_pack_inverse_sm(ce_p, sm_ee, b.half_sites) &&
                    mixed_pack_inverse_sm(co_p, sm_oo, b.half_sites) &&
                    mixed_pack_inverse_sm(cei_p, sm_eei, b.half_sites) &&
                    mixed_pack_inverse_sm(coi_p, sm_ooi, b.half_sites)) {
                    mixed_cast_c128_to_c64(g_p, g64,
                                           (size_t)72u * (size_t)b.half_sites);
                    pack_ok = 1;
                }
            }
            if (!pack_ok) {
                free(sm_ee); free(sm_oo); free(sm_eei); free(sm_ooi);
                sm_ee = sm_oo = sm_eei = sm_ooi = 0;
                free(g64); g64 = 0;
            } else {
                if (b.grid[3] > 1 && b.dims[2] > 0) {
                    const char *gc = mix64 ? (const char *)g64
                                            : (const char *)g_p;
                    if (!mixed_build_time_gauge(&b, gc, &tgc, &tgc_bytes)) {
                        free(tgc);
                        tgc = 0;
                        tgc_bytes = 0;
                    }
                }
                g_wide_mg_cache.valid = 1;
                g_wide_mg_cache.dtype = want_dtype;
                g_wide_mg_cache.gauge = g_p;
                g_wide_mg_cache.ce = ce_p;
                g_wide_mg_cache.co = co_p;
                g_wide_mg_cache.cei = cei_p;
                g_wide_mg_cache.coi = coi_p;
                g_wide_mg_cache.half_sites = b.half_sites;
                memcpy(g_wide_mg_cache.dims, b.dims, sizeof(b.dims));
                g_wide_mg_cache.sm_ee = sm_ee;
                g_wide_mg_cache.sm_oo = sm_oo;
                g_wide_mg_cache.sm_eei = sm_eei;
                g_wide_mg_cache.sm_ooi = sm_ooi;
                g_wide_mg_cache.g64 = g64;
                g_wide_mg_cache.tgc = tgc;
                g_wide_mg_cache.tgc_bytes = tgc_bytes;
            }
        }
    }
    if (mix64) {
        if (sm_ee == 0 || g64 == 0) return QSW_STATUS_UNSUPPORTED;
        b64 = b;
        b64.dtype = QSW_LAT_C64;
        b64.gauge = g64;
        sm64_clover = parity == 0 ? sm_ee : sm_oo;
        sm64_inv_target = parity == 0 ? sm_eei : sm_ooi;
        sm64_inv_other = parity == 0 ? sm_ooi : sm_eei;
        memcpy(p64, p, sizeof(p64));
        p64[QSW_DATA_TYPE] = QSW_LAT_C64;
        p64[QSW_SET_PLAN] = 1;
        p64[QSW_USE_INITIAL_GUESS] = 0;
    }
    if (!mix64 && sm_ee != 0) {
        sm_clover_target = parity == 0 ? sm_ee : sm_oo;
        sm_inv_target = parity == 0 ? sm_eei : sm_ooi;
        sm_inv_other = parity == 0 ? sm_ooi : sm_eei;
    }
    if (tgc != 0 && (dtype == QSW_LAT_C64 || mix64) && b.grid[3] > 1) {
        saved_tgc = g_time_gauge_cache;
        saved_tgc_owner = g_time_gauge_owner;
        g_time_gauge_cache = (const void *)tgc;
        g_time_gauge_owner = mix64 ? (const void *)g64
                                   : (const void *)(intptr_t)gauge;
        tgc_set = 1;
    }
    if (b.dims[0] != Xf || b.dims[1] != Yf ||
        b.dims[2] != Zf || b.dims[3] != 2 * Tf) {
        return QSW_STATUS_INVALID;
    }
    if (p[QSW_MG_LEVEL1_E] != E ||
        p[QSW_MG_LEVEL1_X] != Xc || p[QSW_MG_LEVEL1_Y] != Yc ||
        p[QSW_MG_LEVEL1_Z] != Zc || p[QSW_MG_LEVEL1_T] != Tc) {
        return QSW_STATUS_INVALID;
    }
    fine_n = (int64_t)e * (int64_t)b.half_sites;
    coarse_n = (int64_t)E * Xc * Yc * Zc * Tc;
    if (fine_n <= 0 || coarse_n <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)fine_n >
        UINT64_MAX / (uint64_t)(2ULL * (uint64_t)restart + 5ULL))
        return QSW_STATUS_MEMORY;
    felems = (2ULL * (uint64_t)restart + 5ULL) * (uint64_t)fine_n;
    if ((uint64_t)coarse_n > (UINT64_MAX - felems) / 2ULL)
        return QSW_STATUS_MEMORY;
    elems = felems + 2ULL * (uint64_t)coarse_n;
    if (elems > (uint64_t)SIZE_MAX / (uint64_t)csize)
        return QSW_STATUS_MEMORY;
    required = (unsigned long long)(elems * (uint64_t)csize);
    if (allocated_bytes != 0) *allocated_bytes = required;
    fine_bytes = (size_t)fine_n * csize;
    coarse_bytes = (size_t)coarse_n * csize;
    mem = malloc((size_t)required);
    if (mem == 0) return QSW_STATUS_MEMORY;
    tmp0 = malloc(fine_bytes);
    tmp1 = malloc(fine_bytes);
    if (tmp0 == 0 || tmp1 == 0) {
        status = QSW_STATUS_MEMORY;
        goto cleanup;
    }
    if (mix64) {
        c64_fine_bytes = (size_t)fine_n * 8u;
        c64_coarse_bytes = (size_t)coarse_n * 8u;
        in64 = malloc(c64_fine_bytes);
        z64 = malloc(c64_fine_bytes);
        w64 = malloc(c64_fine_bytes);
        tmp64a = malloc(c64_fine_bytes);
        tmp64b = malloc(c64_fine_bytes);
        v64 = malloc(c64_fine_bytes);
        crhs64 = malloc(c64_coarse_bytes);
        cout64 = malloc(c64_coarse_bytes);
        if (in64 == 0 || z64 == 0 || w64 == 0 || tmp64a == 0 ||
            tmp64b == 0 || v64 == 0 || crhs64 == 0 || cout64 == 0) {
            status = QSW_STATUS_MEMORY;
            goto cleanup;
        }
    }
    H = (qsw_acc *)calloc((size_t)(restart + 1) * (size_t)restart,
                          sizeof(qsw_acc));
    cs = (qsw_acc *)malloc((size_t)restart * sizeof(qsw_acc));
    sn = (qsw_acc *)malloc((size_t)restart * sizeof(qsw_acc));
    g = (qsw_acc *)malloc((size_t)(restart + 1) * sizeof(qsw_acc));
    y = (qsw_acc *)malloc((size_t)(restart + 1) * sizeof(qsw_acc));
    if (H == 0 || cs == 0 || sn == 0 || g == 0 || y == 0) {
        status = QSW_STATUS_MEMORY;
        goto cleanup;
    }
    cur = (char *)mem;
    vbase = cur;
    cur += (size_t)(restart + 1) * fine_bytes;
    zbase = cur;
    cur += (size_t)restart * fine_bytes;
    rvec = cur; cur += fine_bytes;
    wvec = cur; cur += fine_bytes;
    xvec = cur; cur += fine_bytes;
    svec = cur; cur += fine_bytes;
    crhs = cur; cur += coarse_bytes;
    cout = cur; cur += coarse_bytes;

    status = wide_mg_prepare_raw(
        &b, rvec, (const void *)(intptr_t)full_rhs, mg_inv_other,
        parity, tmp0, tmp1, fine_bytes);
    if (status != QSW_STATUS_OK) goto cleanup;
    bnorm = sqrt(strict_norm2(rvec, dtype, fine_n));
    if (p[QSW_USE_INITIAL_GUESS] != 0) {
        const void *initial = (const char *)(intptr_t)full_out +
                              (size_t)parity * fine_bytes;
        strict_vcopy(xvec, initial, dtype, fine_n);
    } else {
        strict_vzero(xvec, dtype, fine_n);
    }
    status = wide_mg_schur_raw(
        &b, wvec, xvec, mg_clover_target, mg_inv_other,
        sm_clover_target, sm_inv_other, sm_inv_target, parity,
        tmp0, tmp1, fine_bytes);
    if (status != QSW_STATUS_OK) goto cleanup;
    strict_vsubmul(rvec, wvec, qc_make(1.0, 0.0), dtype, fine_n);
    residual = sqrt(strict_norm2(rvec, dtype, fine_n));
    if (!(bnorm > 0.0)) {
        strict_vzero(xvec, dtype, fine_n);
        strict_vzero(rvec, dtype, fine_n);
        residual = 0.0;
        num_iter = 0;
        conv = 1;
        status = strict_fine_reconstruct_raw(
            &b, (void *)(intptr_t)full_out,
            (const void *)(intptr_t)full_rhs, xvec,
            (const void *)(intptr_t)clover_ee_inv,
            (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
            fine_bytes);
        *iterations = 0;
        *converged = 1;
        *final_true_residual = 0.0;
        goto cleanup;
    }
    target = tolerance * bnorm;
    conv = residual <= target;
    while (!conv && num_iter < max_iter) {
        void *V0 = vbase;
        inner = 0;
        beta = residual;
        if (!(beta > 0.0) || !isfinite(beta)) {
            status = QSW_STATUS_INTERNAL;
            goto cleanup;
        }
        strict_vscale_copy(V0, rvec, qc_make(1.0 / beta, 0.0),
                           dtype, fine_n);
        memset(H, 0, (size_t)(restart + 1) * (size_t)restart *
                       sizeof(qsw_acc));
        for (i = 0; i < restart; ++i) {
            cs[i] = qc_make(1.0, 0.0);
            sn[i] = qc_make(0.0, 0.0);
            y[i] = qc_make(0.0, 0.0);
        }
        for (i = 0; i <= restart; ++i) g[i] = qc_make(0.0, 0.0);
        g[0] = qc_make(beta, 0.0);
        cycle = restart;
        if (cycle > max_iter - num_iter) cycle = max_iter - num_iter;
        for (col = 0; col < cycle; ++col) {
            void *Vcol = vbase + (size_t)col * fine_bytes;
            void *Zcol = zbase + (size_t)col * fine_bytes;
            void *Vnext = vbase + (size_t)(col + 1) * fine_bytes;
            qsw_acc diagonal, next_h, old_g;
            if (prof_on) t_prof = mgt_now();
            if (mix64) {
                mixed_cast_c128_to_c64(Vcol, in64, (size_t)fine_n);
                memset(z64, 0, c64_fine_bytes);
                memcpy(w64, in64, c64_fine_bytes);
                status = wide_mg_smooth_raw(
                    &b64, z64, w64, 0, 0, sm64_clover, sm64_inv_other,
                    sm64_inv_target, parity, nu_pre, tmp64a, tmp64b, v64,
                    fine_n, c64_fine_bytes);
                if (status != QSW_STATUS_OK) goto cleanup;
                if (prof_on) { prof_pre += mgt_now() - t_prof; t_prof = mgt_now(); }
                status = spawn_mg_transfer(
                    &b64, 0, E, Xc, Yc, Zc, Tc,
                    (const void *)(intptr_t)fine_null_vectors,
                    w64, 0, crhs64, 0);
                if (status != QSW_STATUS_OK) goto cleanup;
                if (prof_on) {
                    prof_restrict += mgt_now() - t_prof; t_prof = mgt_now();
                }
                memset(cout64, 0, c64_coarse_bytes);
                cits = applyMultigridACoarseSolveQsw(
                    (long long)(intptr_t)cout64, (long long)(intptr_t)crhs64,
                    sitting, hop_nn, hop_diag, set_ptrs,
                    (long long)(intptr_t)p64, coarse_max_iter, coarse_tol);
                coarse_its_sum += cits;
                if (prof_on) { prof_coarse += mgt_now() - t_prof; t_prof = mgt_now(); }
                status = spawn_mg_transfer(
                    &b64, 1, E, Xc, Yc, Zc, Tc,
                    (const void *)(intptr_t)fine_null_vectors,
                    0, cout64, 0, w64);
                if (status != QSW_STATUS_OK) goto cleanup;
                status = vec_add_scaled(QSW_LAT_C64, fine_n, z64, z64, w64,
                                        qc_make(1.0, 0.0));
                if (status != QSW_STATUS_OK) goto cleanup;
                if (prof_on) { prof_prolong += mgt_now() - t_prof; t_prof = mgt_now(); }
                if (nu_post > 0) {
                    status = wide_mg_schur_raw(
                        &b64, w64, z64, 0, 0, sm64_clover, sm64_inv_other,
                        sm64_inv_target, parity, tmp64a, tmp64b,
                        c64_fine_bytes);
                    if (status != QSW_STATUS_OK) goto cleanup;
                    status = vec_add_scaled(QSW_LAT_C64, fine_n, in64, in64,
                                            w64, qc_make(-1.0, 0.0));
                    if (status != QSW_STATUS_OK) goto cleanup;
                    status = wide_mg_smooth_raw(
                        &b64, z64, in64, 0, 0, sm64_clover, sm64_inv_other,
                        sm64_inv_target, parity, nu_post, tmp64a, tmp64b, v64,
                        fine_n, c64_fine_bytes);
                    if (status != QSW_STATUS_OK) goto cleanup;
                }
                cast_c64_to_c128(z64, Zcol, fine_n);
            } else {
                strict_vzero(Zcol, dtype, fine_n);
                strict_vcopy(rvec, Vcol, dtype, fine_n);
                status = wide_mg_smooth_raw(
                    &b, Zcol, rvec, mg_clover_target, mg_inv_other,
                    sm_clover_target, sm_inv_other, sm_inv_target, parity,
                    nu_pre, tmp0, tmp1, svec, fine_n, fine_bytes);
                if (status != QSW_STATUS_OK) goto cleanup;
                if (prof_on) { prof_pre += mgt_now() - t_prof; t_prof = mgt_now(); }
                status = applyMultigridRestrictQsw(
                    (long long)(intptr_t)crhs, (long long)(intptr_t)rvec,
                    fine_null_vectors, set_ptrs, params);
                if (status != QSW_STATUS_OK) goto cleanup;
                if (prof_on) {
                    prof_restrict += mgt_now() - t_prof; t_prof = mgt_now();
                }
                wide_zero(cout, dtype, coarse_n);
                cits = applyMultigridACoarseSolveQsw(
                    (long long)(intptr_t)cout, (long long)(intptr_t)crhs,
                    sitting, hop_nn, hop_diag, set_ptrs, params,
                    coarse_max_iter, coarse_tol);
                coarse_its_sum += cits;
                if (prof_on) { prof_coarse += mgt_now() - t_prof; t_prof = mgt_now(); }
                status = applyMultigridProLongQsw(
                    (long long)(intptr_t)svec, (long long)(intptr_t)cout,
                    fine_null_vectors, set_ptrs, params);
                if (status != QSW_STATUS_OK) goto cleanup;
                strict_vaxpy(Zcol, svec, qc_make(1.0, 0.0), dtype, fine_n);
                if (prof_on) { prof_prolong += mgt_now() - t_prof; t_prof = mgt_now(); }
                /* With nu_post==0 the prolonged Zcol is complete: skip the
                 * intermediate residual matvec and only form A*Zcol once for
                 * the Arnoldi orthogonalisation below. */
                if (nu_post > 0) {
                    status = wide_mg_schur_raw(
                        &b, wvec, Zcol, mg_clover_target, mg_inv_other,
                        sm_clover_target, sm_inv_other, sm_inv_target, parity,
                        tmp0, tmp1, fine_bytes);
                    if (status != QSW_STATUS_OK) goto cleanup;
                    strict_vadd_scaled(rvec, Vcol, wvec, qc_make(-1.0, 0.0),
                                       dtype, fine_n);
                    status = wide_mg_smooth_raw(
                        &b, Zcol, rvec, mg_clover_target, mg_inv_other,
                        sm_clover_target, sm_inv_other, sm_inv_target, parity,
                        nu_post, tmp0, tmp1, svec, fine_n, fine_bytes);
                    if (status != QSW_STATUS_OK) goto cleanup;
                }
            }
            if (prof_on) { prof_post += mgt_now() - t_prof; t_prof = mgt_now(); }
            status = wide_mg_schur_raw(
                &b, wvec, Zcol, mg_clover_target, mg_inv_other,
                sm_clover_target, sm_inv_other, sm_inv_target, parity,
                tmp0, tmp1, fine_bytes);
            if (status != QSW_STATUS_OK) goto cleanup;
            if (prof_on) { prof_mat += mgt_now() - t_prof; t_prof = mgt_now(); }
            for (row = 0; row <= col; ++row) {
                void *Vrow = vbase + (size_t)row * fine_bytes;
                qsw_acc coeff = strict_vdot(Vrow, wvec, dtype, fine_n);
                H[(size_t)row * restart + col] = coeff;
                strict_vsubmul(wvec, Vrow, coeff, dtype, fine_n);
            }
            next_norm = sqrt(strict_norm2(wvec, dtype, fine_n));
            H[(size_t)(col + 1) * restart + col] =
                qc_make(next_norm, 0.0);
            if (next_norm > eps) {
                strict_vscale_copy(Vnext, wvec,
                                   qc_make(1.0 / next_norm, 0.0),
                                   dtype, fine_n);
            } else {
                strict_vzero(Vnext, dtype, fine_n);
            }
            for (row = 0; row < col; ++row) {
                qsw_acc upper = H[(size_t)row * restart + col];
                qsw_acc lower = H[(size_t)(row + 1) * restart + col];
                H[(size_t)row * restart + col] =
                    qc_add(qc_mul(qc_conj(cs[row]), upper),
                           qc_mul(qc_conj(sn[row]), lower));
                H[(size_t)(row + 1) * restart + col] =
                    qc_add(qc_mul(qc_neg(sn[row]), upper),
                           qc_mul(cs[row], lower));
            }
            diagonal = H[(size_t)col * restart + col];
            next_h = H[(size_t)(col + 1) * restart + col];
            denom_d = sqrt(qc_abs2(diagonal) + qc_abs2(next_h));
            if (denom_d > 0.0) {
                qsw_acc invd = qc_make(1.0 / denom_d, 0.0);
                sn[col] = qc_mul(next_h, invd);
                cs[col] = qc_mul(diagonal, invd);
                H[(size_t)col * restart + col] =
                    qc_add(qc_mul(qc_conj(cs[col]), diagonal),
                           qc_mul(qc_conj(sn[col]), next_h));
                H[(size_t)(col + 1) * restart + col] =
                    qc_make(0.0, 0.0);
            }
            old_g = g[col];
            g[col + 1] = qc_mul(qc_neg(sn[col]), old_g);
            g[col] = qc_mul(qc_conj(cs[col]), old_g);
            if (prof_on) { prof_ortho += mgt_now() - t_prof; }
            ++num_iter;
            inner = col + 1;
            if (sqrt(qc_abs2(g[col + 1])) <= target ||
                next_norm <= eps)
                break;
        }
        if (inner <= 0) {
            status = QSW_STATUS_INTERNAL;
            goto cleanup;
        }
        for (row = inner - 1; row >= 0; --row) {
            qsw_acc value = g[row];
            qsw_acc diagonal;
            for (col = row + 1; col < inner; ++col)
                value = qc_sub(value, qc_mul(
                    H[(size_t)row * restart + col], y[col]));
            diagonal = H[(size_t)row * restart + row];
            y[row] = qc_abs2(diagonal) == 0.0
                         ? qc_make(0.0, 0.0)
                         : qc_div(value, diagonal);
        }
        for (col = 0; col < inner; ++col) {
            void *Zcol = zbase + (size_t)col * fine_bytes;
            strict_vaxpy(xvec, Zcol, y[col], dtype, fine_n);
        }
        status = wide_mg_schur_raw(
            &b, wvec, xvec, mg_clover_target, mg_inv_other,
            sm_clover_target, sm_inv_other, sm_inv_target, parity,
            tmp0, tmp1, fine_bytes);
        if (status != QSW_STATUS_OK) goto cleanup;
        status = wide_mg_prepare_raw(
            &b, rvec, (const void *)(intptr_t)full_rhs, mg_inv_other,
            parity, tmp0, tmp1, fine_bytes);
        if (status != QSW_STATUS_OK) goto cleanup;
        strict_vsubmul(rvec, wvec, qc_make(1.0, 0.0), dtype, fine_n);
        residual = sqrt(strict_norm2(rvec, dtype, fine_n));
        conv = residual <= target;
    }
    *iterations = num_iter;
    *converged = conv ? 1 : 0;
    *final_true_residual = residual;
    if (prof_on) {
        fprintf(stderr,
                "PYQSW::MG_FGMRES_PROF rank=%d its=%d coarse_its=%lld "
                "pre=%.3f restrict=%.3f coarse=%.3f prolong=%.3f "
                "post=%.3f mat=%.3f ortho=%.3f ds=%.3f p1=%.3f mpi=%.3f "
                "p2=%.3f spawns=%lld\n",
                b.coord[0] + b.grid[0] * (b.coord[1] + b.grid[1] *
                (b.coord[2] + b.grid[2] * b.coord[3])),
                num_iter, coarse_its_sum, prof_pre, prof_restrict,
                prof_coarse, prof_prolong, prof_post, prof_mat, prof_ortho,
                g_msym_dslash_s, g_msym_p1_s, g_msym_mpi_s, g_msym_p2_s,
                g_msym_dslash_spawns);
    }
    status = strict_fine_reconstruct_raw(
        &b, (void *)(intptr_t)full_out,
        (const void *)(intptr_t)full_rhs, xvec,
        (const void *)(intptr_t)clover_ee_inv,
        (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
        fine_bytes);

cleanup:
    if (tgc_set) {
        g_time_gauge_cache = saved_tgc;
        g_time_gauge_owner = saved_tgc_owner;
    }
    free(in64); free(z64); free(w64); free(tmp64a); free(tmp64b);
    free(v64); free(crhs64); free(cout64);
    free(H);
    free(cs);
    free(sn);
    free(g);
    free(y);
    free(tmp0);
    free(tmp1);
    free(mem);
    return status;
}

/* Multi-RHS wide Legacy-MG FGMRES (c128 outer + c64 fine mirror).
 * full_out_batch/full_rhs_batch layout [n_rhs][2][e*half_sites] complex128.
 * Each RHS keeps its own FGMRES Krylov recurrence, while the fine64 MR
 * smoothing/restrict-prolong cycle batches the fused Schur S matvec, dots and
 * vector updates across all n_rhs vectors so gauge/Clover loads and MPI halo
 * exchanges are amortized.  iterations/converged/final_true_residual are
 * per-RHS arrays of length n_rhs. */
static int clover_wide_mg_fgmres_batch_tile(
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
    unsigned long long *allocated_bytes)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b, b64;
    const void *mg_clover_target = 0, *mg_inv_other = 0;
    const void *sm64_clover = 0, *sm64_inv_other = 0, *sm64_inv_target = 0;
    void *sm_ee = 0, *sm_oo = 0, *sm_eei = 0, *sm_ooi = 0;
    void *g64 = 0, *tgc = 0;
    size_t tgc_bytes = 0;
    const void *saved_tgc = 0, *saved_tgc_owner = 0;
    int tgc_set = 0;
    int32_t p64[QSW_PARAMS_SIZE];
    int dtype, status = QSW_STATUS_OK, parity, r, col, row, cycle;
    int num_iter = 0, all_conv = 0, cits = 0, inner_cycle = 0;
    int est_done[16];
    int64_t fine_n, coarse_n, i;
    size_t csize, fine_bytes, coarse_bytes, c64_fine_bytes, c64_coarse_bytes;
    uint64_t felems, elems;
    unsigned long long required;
    void *mem = 0, *tmp0 = 0, *tmp1 = 0;
    void *crhs = 0, *cout = 0;
    void *crhs_b = 0, *cout_b = 0;
    void *in64 = 0, *z64 = 0, *w64 = 0, *tmp64a = 0, *tmp64b = 0,
         *v64 = 0;
    void *v8raw = 0, *v8in = 0, *v8z = 0, *v8w = 0, *v8tmp0 = 0,
         *v8tmp1 = 0, *v8v = 0;
    void *v8craw = 0, *v8coarse = 0;
    size_t v8_bytes = 0, coarse_v8_bytes = 0;
    int use_v8 = 0, use_v8_tx = 0, nonuniform = 0;
    qsw_acc one8[8], neg_one8[8];
    char *cur, *Vbase, *Zbase, *rvec_b, *wvec_b, *xvec_b;
    qsw_acc *H = 0, *cs = 0, *sn = 0, *g = 0, *y = 0;
    double bnorm[16], residual[16], target[16], eps = 1e-30;
    int conv[16], iters[16];
    qsw_acc ones[16], neg_ones[16];
    int prof_on = getenv("PYQSW_MG_FGMRES_PROF") != 0;
    long long coarse_its_sum = 0;
    if (prof_on) {
        g_msym_dslash_s = g_msym_clover_s = 0.0;
        g_msym_p1_s = g_msym_mpi_s = g_msym_p2_s = 0.0;
        g_msym_dslash_spawns = 0;
        g_v8p1_s = g_v8mpi_s = g_v8p2_s = g_v8clov_s = 0.0;
        g_v8dot_s = g_v8mr_s = g_v8vec_s = 0.0;
        g_v8dslash_spawns = g_v8clov_spawns = 0;
    }
    double prof_pre = 0, prof_restrict = 0, prof_coarse = 0,
           prof_prolong = 0, prof_post = 0, prof_mat = 0, prof_ortho = 0;
    double prof_txr = 0, prof_txc = 0, prof_txp = 0;
    double t_prof = 0;
    if (iterations == 0 || converged == 0 || final_true_residual == 0 ||
        allocated_bytes == 0 || n_rhs <= 0 || n_rhs > 16 ||
        p == 0 || s == 0 || full_out_batch == 0 || full_rhs_batch == 0 ||
        gauge == 0 || clover_ee == 0 || clover_oo == 0 ||
        clover_ee_inv == 0 || clover_oo_inv == 0 ||
        fine_null_vectors == 0 || sitting == 0 || hop_nn == 0 ||
        E <= 0 || e != 12 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
        restart <= 0 || max_iter <= 0 || !(tolerance > 0.0) ||
        tolerance >= 1.0 || nu_pre < 0 || nu_post < 0 ||
        coarse_max_iter < 0 || !(coarse_tol > 0.0)) {
        return QSW_STATUS_INVALID;
    }
    *allocated_bytes = 0;
    dtype = p[QSW_DATA_TYPE];
    if (dtype != QSW_LAT_C128) return QSW_STATUS_UNSUPPORTED;
    if (!mg_fine64_env_on()) return QSW_STATUS_UNSUPPORTED;
    if (p[QSW_USE_INITIAL_GUESS] != 0) return QSW_STATUS_UNSUPPORTED;
    parity = p[QSW_PARITY];
    if (parity != 0 && parity != 1) return QSW_STATUS_INVALID;
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    b.gauge = (const void *)(intptr_t)gauge;
    if (b.dims[0] != Xf || b.dims[1] != Yf ||
        b.dims[2] != Zf || b.dims[3] != 2 * Tf) {
        return QSW_STATUS_INVALID;
    }
    if (p[QSW_MG_LEVEL1_E] != E ||
        p[QSW_MG_LEVEL1_X] != Xc || p[QSW_MG_LEVEL1_Y] != Yc ||
        p[QSW_MG_LEVEL1_Z] != Zc || p[QSW_MG_LEVEL1_T] != Tc) {
        return QSW_STATUS_INVALID;
    }
    /* Validate axis-separable local decompositions for the fine and coarse
     * levels.  The fused batch fine64 path now supports non-uniform axis
     * splits: fine halo face sizes depend only on the three non-normal axes
     * (shared by axis-neighbors), local restrict/prolong only needs each
     * rank's own divisible fine/coarse block, and the coarse batch solver
     * uses variable-offset replicated gather/exchange (coarse_nb_table). */
    if (b.mpi_mode && mpi_multi()) {
        int local_f[4] = {Xf, Yf, Zf, Tf};
        int local_c[4] = {Xc, Yc, Zc, Tc};
        int axis_c[4][QSW_MG_AXIS_MAX];
        int64_t Gc[4], Oc[4];
        int d, k;
        if (!mg_axis_tables(&b, local_f, Gc, Oc, axis_c))
            return QSW_STATUS_UNSUPPORTED;
        for (d = 0; d < 4; ++d)
            for (k = 0; k < b.grid[d]; ++k)
                if (axis_c[d][k] != local_f[d]) nonuniform = 1;
        if (!mg_axis_tables(&b, local_c, Gc, Oc, axis_c))
            return QSW_STATUS_UNSUPPORTED;
        for (d = 0; d < 4; ++d)
            for (k = 0; k < b.grid[d]; ++k)
                if (axis_c[d][k] != local_c[d]) nonuniform = 1;
    }
    mg_clover_target = parity == 0 ? (const void *)(intptr_t)clover_ee
                                   : (const void *)(intptr_t)clover_oo;
    mg_inv_other = parity == 0 ? (const void *)(intptr_t)clover_oo_inv
                               : (const void *)(intptr_t)clover_ee_inv;
    /* Fine64 c64 mirror assets via the shared wide-MG cache. */
    if (b.half_sites > 0) {
        const void *ce_p = (const void *)(intptr_t)clover_ee;
        const void *co_p = (const void *)(intptr_t)clover_oo;
        const void *cei_p = (const void *)(intptr_t)clover_ee_inv;
        const void *coi_p = (const void *)(intptr_t)clover_oo_inv;
        const void *g_p = (const void *)(intptr_t)gauge;
        if (g_wide_mg_cache.valid &&
            g_wide_mg_cache.dtype == QSW_LAT_C128 &&
            g_wide_mg_cache.gauge == g_p &&
            g_wide_mg_cache.ce == ce_p && g_wide_mg_cache.co == co_p &&
            g_wide_mg_cache.cei == cei_p && g_wide_mg_cache.coi == coi_p &&
            g_wide_mg_cache.half_sites == b.half_sites &&
            memcmp(g_wide_mg_cache.dims, b.dims, sizeof(b.dims)) == 0) {
            sm_ee = g_wide_mg_cache.sm_ee;
            sm_oo = g_wide_mg_cache.sm_oo;
            sm_eei = g_wide_mg_cache.sm_eei;
            sm_ooi = g_wide_mg_cache.sm_ooi;
            g64 = g_wide_mg_cache.g64;
            tgc = g_wide_mg_cache.tgc;
            tgc_bytes = g_wide_mg_cache.tgc_bytes;
        } else {
            size_t sm_bytes = (size_t)b.half_sites * 72u * 8u;
            size_t g_bytes = (size_t)72u * (size_t)b.half_sites * 8u;
            int pack_ok = 0;
            wide_mg_cache_clear();
            sm_ee = malloc(sm_bytes); sm_oo = malloc(sm_bytes);
            sm_eei = malloc(sm_bytes); sm_ooi = malloc(sm_bytes);
            g64 = malloc(g_bytes);
            if (sm_ee && sm_oo && sm_eei && sm_ooi && g64 &&
                mixed_pack_inverse_sm(ce_p, sm_ee, b.half_sites) &&
                mixed_pack_inverse_sm(co_p, sm_oo, b.half_sites) &&
                mixed_pack_inverse_sm(cei_p, sm_eei, b.half_sites) &&
                mixed_pack_inverse_sm(coi_p, sm_ooi, b.half_sites)) {
                mixed_cast_c128_to_c64(g_p, g64,
                                       (size_t)72u * (size_t)b.half_sites);
                tgc = 0; tgc_bytes = 0;
                if (b.grid[3] > 1 && b.dims[2] > 0) {
                    if (!mixed_build_time_gauge(&b, (const char *)g64,
                                                &tgc, &tgc_bytes)) {
                        free(tgc); tgc = 0; tgc_bytes = 0;
                    }
                }
                pack_ok = 1;
            }
            if (!pack_ok) {
                free(sm_ee); free(sm_oo); free(sm_eei); free(sm_ooi);
                free(g64); free(tgc);
                sm_ee = sm_oo = sm_eei = sm_ooi = g64 = tgc = 0;
                return QSW_STATUS_MEMORY;
            }
            g_wide_mg_cache.valid = 1;
            g_wide_mg_cache.dtype = QSW_LAT_C128;
            g_wide_mg_cache.gauge = g_p;
            g_wide_mg_cache.ce = ce_p;
            g_wide_mg_cache.co = co_p;
            g_wide_mg_cache.cei = cei_p;
            g_wide_mg_cache.coi = coi_p;
            g_wide_mg_cache.half_sites = b.half_sites;
            memcpy(g_wide_mg_cache.dims, b.dims, sizeof(b.dims));
            g_wide_mg_cache.sm_ee = sm_ee;
            g_wide_mg_cache.sm_oo = sm_oo;
            g_wide_mg_cache.sm_eei = sm_eei;
            g_wide_mg_cache.sm_ooi = sm_ooi;
            g_wide_mg_cache.g64 = g64;
            g_wide_mg_cache.tgc = tgc;
            g_wide_mg_cache.tgc_bytes = tgc_bytes;
        }
    }
    if (sm_ee == 0 || g64 == 0) return QSW_STATUS_UNSUPPORTED;
    b64 = b;
    b64.dtype = QSW_LAT_C64;
    b64.gauge = g64;
    sm64_clover = parity == 0 ? sm_ee : sm_oo;
    sm64_inv_target = parity == 0 ? sm_eei : sm_ooi;
    sm64_inv_other = parity == 0 ? sm_ooi : sm_eei;
    memcpy(p64, p, sizeof(p64));
    p64[QSW_DATA_TYPE] = QSW_LAT_C64;
    p64[QSW_SET_PLAN] = 1;
    p64[QSW_USE_INITIAL_GUESS] = 0;
    if (tgc != 0 && b.grid[3] > 1) {
        saved_tgc = g_time_gauge_cache;
        saved_tgc_owner = g_time_gauge_owner;
        g_time_gauge_cache = (const void *)tgc;
        g_time_gauge_owner = (const void *)g64;
        tgc_set = 1;
    }
    fine_n = (int64_t)e * (int64_t)b.half_sites;
    coarse_n = (int64_t)E * Xc * Yc * Zc * Tc;
    if (fine_n <= 0 || coarse_n <= 0) return QSW_STATUS_INVALID;
    /* v8 lanes process up to 8 RHS together; for non-uniform B<=2 the
     * lane padding overhead exceeds the fused transfer/smoother gain, so
     * the scalar batch path is selected there (measured L16 6-rank). */
    use_v8 = (n_rhs <= 8 && getenv("PYQSW_MG_NO_V8") == 0 &&
              !(nonuniform && n_rhs <= 2)) ? 1 : 0;
    csize = sizeof(qsw_c128);
    fine_bytes = (size_t)fine_n * csize;
    coarse_bytes = (size_t)coarse_n * csize;
    c64_fine_bytes = (size_t)fine_n * 8u;
    c64_coarse_bytes = (size_t)coarse_n * 8u;
    felems = (uint64_t)n_rhs *
             ((uint64_t)(2 * restart + 5) * (uint64_t)fine_n +
              2ULL * (uint64_t)coarse_n);
    if ((uint64_t)n_rhs > UINT64_MAX / 16ULL) return QSW_STATUS_MEMORY;
    elems = felems;
    if (elems > (uint64_t)SIZE_MAX / csize) return QSW_STATUS_MEMORY;
    required = (unsigned long long)(elems * (uint64_t)csize);
    *allocated_bytes = required;
    mem = malloc((size_t)required);
    tmp0 = malloc(fine_bytes);
    tmp1 = malloc(fine_bytes);
    crhs = malloc(coarse_bytes);
    cout = malloc(coarse_bytes);
    crhs_b = malloc(c64_coarse_bytes * (size_t)n_rhs);
    cout_b = malloc(c64_coarse_bytes * (size_t)n_rhs);
    in64 = malloc(c64_fine_bytes * (size_t)n_rhs);
    z64 = malloc(c64_fine_bytes * (size_t)n_rhs);
    w64 = malloc(c64_fine_bytes * (size_t)n_rhs);
    tmp64a = malloc(c64_fine_bytes * (size_t)n_rhs);
    tmp64b = malloc(c64_fine_bytes * (size_t)n_rhs);
    v64 = malloc(c64_fine_bytes * (size_t)n_rhs);
    H = (qsw_acc *)calloc((size_t)n_rhs * (size_t)(restart + 1) *
                          (size_t)restart, sizeof(qsw_acc));
    cs = (qsw_acc *)malloc((size_t)n_rhs * (size_t)restart *
                           sizeof(qsw_acc));
    sn = (qsw_acc *)malloc((size_t)n_rhs * (size_t)restart *
                           sizeof(qsw_acc));
    g = (qsw_acc *)malloc((size_t)n_rhs * (size_t)(restart + 1) *
                          sizeof(qsw_acc));
    y = (qsw_acc *)malloc((size_t)n_rhs * (size_t)(restart + 1) *
                          sizeof(qsw_acc));
    if (mem == 0 || tmp0 == 0 || tmp1 == 0 || crhs == 0 || cout == 0 ||
        crhs_b == 0 || cout_b == 0 ||
        in64 == 0 || z64 == 0 || w64 == 0 || tmp64a == 0 ||
        tmp64b == 0 || v64 == 0 || H == 0 || cs == 0 || sn == 0 ||
        g == 0 || y == 0) {
        status = QSW_STATUS_MEMORY;
        goto cleanup;
    }
    if (use_v8) {
        char *aligned;
        v8_bytes = (size_t)fine_n * 64u;
        v8raw = malloc(v8_bytes * 6u + 64u);
        if (v8raw == 0) { status = QSW_STATUS_MEMORY; goto cleanup; }
        aligned = (char *)(((uintptr_t)v8raw + 63u) & ~(uintptr_t)63u);
        v8in = aligned;
        v8z = aligned + v8_bytes;
        v8w = aligned + 2u * v8_bytes;
        v8tmp0 = aligned + 3u * v8_bytes;
        v8tmp1 = aligned + 4u * v8_bytes;
        v8v = aligned + 5u * v8_bytes;
        coarse_v8_bytes = (size_t)coarse_n * 64u;
        v8craw = malloc(coarse_v8_bytes + 64u);
        if (v8craw == 0) { status = QSW_STATUS_MEMORY; goto cleanup; }
        v8coarse = (void *)(((uintptr_t)v8craw + 63u) & ~(uintptr_t)63u);
        use_v8_tx = use_v8 &&
                    mg_transfer_v8_supported(&b64, E, Xc, Yc, Zc, Tc);
        for (r = 0; r < 8; ++r) {
            one8[r] = qc_make(1.0, 0.0);
            neg_one8[r] = qc_make(-1.0, 0.0);
        }
    }
    cur = (char *)mem;
    Vbase = cur;
    cur += (size_t)n_rhs * (size_t)(restart + 1) * fine_bytes;
    Zbase = cur;
    cur += (size_t)n_rhs * (size_t)restart * fine_bytes;
    rvec_b = cur; cur += (size_t)n_rhs * fine_bytes;
    wvec_b = cur; cur += (size_t)n_rhs * fine_bytes;
    xvec_b = cur; cur += (size_t)n_rhs * fine_bytes;
    for (r = 0; r < n_rhs; ++r) {
        void *rr = rvec_b + (size_t)r * fine_bytes;
        const void *brhs = (const char *)(intptr_t)full_rhs_batch +
                           (size_t)r * 2u * fine_bytes;
        status = wide_mg_prepare_raw(&b, rr, brhs, mg_inv_other, parity,
                                     tmp0, tmp1, fine_bytes);
        if (status != QSW_STATUS_OK) goto cleanup;
        bnorm[r] = sqrt(strict_norm2(rr, dtype, fine_n));
        target[r] = tolerance * bnorm[r];
        residual[r] = bnorm[r];
        conv[r] = residual[r] <= target[r];
        iters[r] = 0;
        strict_vzero(xvec_b + (size_t)r * fine_bytes, dtype, fine_n);
        iterations[r] = 0;
        converged[r] = conv[r] ? 1 : 0;
        final_true_residual[r] = residual[r];
    }
    all_conv = 1;
    for (r = 0; r < n_rhs; ++r) if (!conv[r]) all_conv = 0;
    while (!all_conv && num_iter < max_iter) {
        cycle = restart;
        if (cycle > max_iter - num_iter) cycle = max_iter - num_iter;
        for (r = 0; r < n_rhs; ++r) {
            char *Vr = Vbase + (size_t)r * (size_t)(restart + 1) * fine_bytes;
            char *rr = rvec_b + (size_t)r * fine_bytes;
            qsw_acc *Hr = H + (size_t)r * (restart + 1) * restart;
            qsw_acc *csr = cs + (size_t)r * restart;
            qsw_acc *snr = sn + (size_t)r * restart;
            qsw_acc *gr = g + (size_t)r * (restart + 1);
            if (conv[r] || !(residual[r] > 0.0) ||
                !isfinite(residual[r])) {
                strict_vzero(Vr, dtype, fine_n);
                memset(Hr, 0, (size_t)(restart + 1) * restart *
                              sizeof(qsw_acc));
                int j;
                for (j = 0; j < restart; ++j) {
                    csr[j] = qc_make(1.0, 0.0);
                    snr[j] = qc_make(0.0, 0.0);
                }
                for (j = 0; j <= restart; ++j)
                    gr[j] = qc_make(0.0, 0.0);
            } else {
                strict_vscale_copy(Vr, rr, qc_make(1.0 / residual[r], 0.0),
                                   dtype, fine_n);
                memset(Hr, 0, (size_t)(restart + 1) * restart *
                              sizeof(qsw_acc));
                int j;
                for (j = 0; j < restart; ++j) {
                    csr[j] = qc_make(1.0, 0.0);
                    snr[j] = qc_make(0.0, 0.0);
                    y[(size_t)r * (restart + 1) + j] = qc_make(0.0, 0.0);
                }
                for (j = 0; j <= restart; ++j)
                    gr[j] = qc_make(0.0, 0.0);
                gr[0] = qc_make(residual[r], 0.0);
            }
            y[(size_t)r * (restart + 1) + restart] = qc_make(0.0, 0.0);
        }
        inner_cycle = cycle;
        for (r = 0; r < n_rhs; ++r)
            est_done[r] = (conv[r] || !(residual[r] > 0.0) ||
                           !isfinite(residual[r])) ? 1 : 0;
        for (col = 0; col < cycle; ++col) {
            if (prof_on) t_prof = mgt_now();
            if (use_v8) {
                const void *srcp[8];
                void *dstp[8];
                for (r = 0; r < 8; ++r) { srcp[r] = 0; dstp[r] = 0; }
                for (r = 0; r < n_rhs; ++r)
                    srcp[r] = Vbase +
                        (size_t)r * (size_t)(restart + 1) * fine_bytes +
                        (size_t)col * fine_bytes;
                dstp[0] = v8in;
                status = spawn_v8_conv(0, n_rhs, fine_n, srcp, dstp);
                if (status != QSW_STATUS_OK) goto cleanup;
                memset(v8z, 0, v8_bytes);
                memcpy(v8w, v8in, v8_bytes);
            } else {
                for (r = 0; r < n_rhs; ++r) {
                    void *Vcol = Vbase +
                        (size_t)r * (size_t)(restart + 1) * fine_bytes +
                        (size_t)col * fine_bytes;
                    char *inr = (char *)in64 + (size_t)r * c64_fine_bytes;
                    char *zr = (char *)z64 + (size_t)r * c64_fine_bytes;
                    char *wr = (char *)w64 + (size_t)r * c64_fine_bytes;
                    mixed_cast_c128_to_c64(Vcol, inr, (size_t)fine_n);
                    memset(zr, 0, c64_fine_bytes);
                    memcpy(wr, inr, c64_fine_bytes);
                }
            }
            if (nu_pre > 0) {
                if (use_v8) {
                    status = wide_mg_smooth_v8_raw(
                        &b64, v8z, v8w, sm64_clover, sm64_inv_other,
                        parity, nu_pre, v8tmp0, v8tmp1, v8v, fine_n);
                } else {
                    status = wide_mg_smooth_batch_raw(
                        &b64, z64, w64, sm64_clover, sm64_inv_other,
                        sm64_inv_target, parity, n_rhs, fine_n, nu_pre,
                        tmp64a, tmp64b, v64, fine_n, c64_fine_bytes);
                }
                if (status != QSW_STATUS_OK) goto cleanup;
            }
            if (prof_on) { prof_pre += mgt_now() - t_prof; t_prof = mgt_now(); }
            {
                double t_tx0 = prof_on ? mgt_now() : 0.0;
                if (use_v8_tx) {
                    status = spawn_mg_transfer_v8(
                        &b64, 0, E, Xc, Yc, Zc, Tc,
                        (const void *)(intptr_t)fine_null_vectors,
                        v8w, 0, v8coarse, 0);
                    if (status != QSW_STATUS_OK) goto cleanup;
                    {
                        const QswHostV8 *cv8 =
                            (const QswHostV8 *)v8coarse;
                        int64_t cidx;
                        for (r = 0; r < n_rhs; ++r) {
                            qsw_c64 *cr = (qsw_c64 *)((char *)crhs_b +
                                       (size_t)r * c64_coarse_bytes);
                            for (cidx = 0; cidx < coarse_n; ++cidx) {
                                cr[cidx].re = cv8[cidx].re[r];
                                cr[cidx].im = cv8[cidx].im[r];
                            }
                        }
                    }
                } else {
                    if (use_v8) {
                        const QswHostV8 *src8 = (const QswHostV8 *)v8w;
                        int64_t ii;
                        for (r = 0; r < n_rhs; ++r) {
                            qsw_c64 *dst = (qsw_c64 *)(
                                (char *)w64 + (size_t)r * c64_fine_bytes);
                            for (ii = 0; ii < fine_n; ++ii) {
                                dst[ii].re = src8[ii].re[r];
                                dst[ii].im = src8[ii].im[r];
                            }
                        }
                    }
                    for (r = 0; r < n_rhs; ++r) {
                        char *wr = (char *)w64 + (size_t)r * c64_fine_bytes;
                        char *cr = (char *)crhs_b +
                                   (size_t)r * c64_coarse_bytes;
                        status = spawn_mg_transfer(
                            &b64, 0, E, Xc, Yc, Zc, Tc,
                            (const void *)(intptr_t)fine_null_vectors,
                            wr, 0, cr, 0);
                        if (status != QSW_STATUS_OK) goto cleanup;
                    }
                }
                if (prof_on) prof_txr += mgt_now() - t_tx0;
            }
            if (prof_on) {
                prof_restrict += mgt_now() - t_prof; t_prof = mgt_now();
            }
            {
                int cit = 0;
                double t_tx0 = prof_on ? mgt_now() : 0.0;
                status = applyMultigridACoarseSolveBatchQsw(
                    (long long)(intptr_t)cout_b,
                    (long long)(intptr_t)crhs_b,
                    sitting, hop_nn, hop_diag, set_ptrs,
                    (long long)(intptr_t)p64, coarse_max_iter, coarse_tol,
                    n_rhs, &cit);
                if (status != QSW_STATUS_OK) goto cleanup;
                coarse_its_sum += cit;
                if (prof_on) prof_txc += mgt_now() - t_tx0;
            }
            if (prof_on) {
                prof_coarse += mgt_now() - t_prof; t_prof = mgt_now();
            }
            {
                if (use_v8_tx) {
                    QswHostV8 *cv8 = (QswHostV8 *)v8coarse;
                    int64_t cidx;
                    memset(v8coarse, 0, coarse_v8_bytes);
                    for (r = 0; r < n_rhs; ++r) {
                        const qsw_c64 *co = (const qsw_c64 *)(
                            (const char *)cout_b +
                            (size_t)r * c64_coarse_bytes);
                        for (cidx = 0; cidx < coarse_n; ++cidx) {
                            cv8[cidx].re[r] = co[cidx].re;
                            cv8[cidx].im[r] = co[cidx].im;
                        }
                    }
                    status = spawn_mg_transfer_v8(
                        &b64, 1, E, Xc, Yc, Zc, Tc,
                        (const void *)(intptr_t)fine_null_vectors,
                        0, v8coarse, 0, v8w);
                    if (status != QSW_STATUS_OK) goto cleanup;
                } else {
                    for (r = 0; r < n_rhs; ++r) {
                        char *wr = (char *)w64 +
                                   (size_t)r * c64_fine_bytes;
                        char *co = (char *)cout_b +
                                   (size_t)r * c64_coarse_bytes;
                        status = spawn_mg_transfer(
                            &b64, 1, E, Xc, Yc, Zc, Tc,
                            (const void *)(intptr_t)fine_null_vectors,
                            0, co, 0, wr);
                        if (status != QSW_STATUS_OK) goto cleanup;
                    }
                }
            }
            {
                double t_tx0 = prof_on ? mgt_now() : 0.0;
                if (use_v8) {
                    if (!use_v8_tx) {
                        QswHostV8 *dst8 = (QswHostV8 *)v8w;
                        const qsw_c64 *srcp[16];
                        int64_t ii;
                        if (n_rhs < 8) memset(v8w, 0, v8_bytes);
                        for (r = 0; r < n_rhs; ++r)
                            srcp[r] = (const qsw_c64 *)(
                                (const char *)w64 +
                                (size_t)r * c64_fine_bytes);
                        for (ii = 0; ii < fine_n; ++ii) {
                            for (r = 0; r < n_rhs; ++r) {
                                dst8[ii].re[r] = srcp[r][ii].re;
                                dst8[ii].im[r] = srcp[r][ii].im;
                            }
                        }
                    }
                    status = v8_vec_op(fine_n, 2, v8z, v8w, 0, v8z,
                                       one8, 0, 0);
                    if (status != QSW_STATUS_OK) goto cleanup;
                } else {
                    qsw_acc one = qc_make(1.0, 0.0);
                    for (r = 0; r < 16; ++r) {
                        ones[r] = one;
                        neg_ones[r] = qc_make(-1.0, 0.0);
                    }
                    status = vec_batch_op(QSW_LAT_C64, n_rhs, fine_n,
                                          fine_n, 2, z64, w64, 0, z64,
                                          ones, 0, 0);
                    if (status != QSW_STATUS_OK) goto cleanup;
                }
                if (prof_on) prof_txp += mgt_now() - t_tx0;
            }
            if (prof_on) {
                prof_prolong += mgt_now() - t_prof; t_prof = mgt_now();
            }
            if (nu_post > 0) {
                if (use_v8) {
                    status = wide_mg_schur_v8_raw(
                        &b64, v8w, v8z, sm64_clover, sm64_inv_other,
                        parity, v8tmp0, v8tmp1);
                    if (status != QSW_STATUS_OK) goto cleanup;
                    status = v8_vec_op(fine_n, 2, v8in, v8w, 0, v8w,
                                       neg_one8, 0, 0);
                    if (status != QSW_STATUS_OK) goto cleanup;
                    status = wide_mg_smooth_v8_raw(
                        &b64, v8z, v8w, sm64_clover, sm64_inv_other,
                        parity, nu_post, v8tmp0, v8tmp1, v8v, fine_n);
                    if (status != QSW_STATUS_OK) goto cleanup;
                } else {
                    status = wide_mg_schur_batch_raw(
                        &b64, w64, z64, sm64_clover, sm64_inv_other,
                        sm64_inv_target, parity, n_rhs, fine_n,
                        tmp64a, tmp64b, c64_fine_bytes);
                    if (status != QSW_STATUS_OK) goto cleanup;
                    status = vec_batch_op(QSW_LAT_C64, n_rhs, fine_n,
                                          fine_n, 2, in64, w64, 0, w64,
                                          neg_ones, 0, 0);
                    if (status != QSW_STATUS_OK) goto cleanup;
                    status = wide_mg_smooth_batch_raw(
                        &b64, z64, w64, sm64_clover, sm64_inv_other,
                        sm64_inv_target, parity, n_rhs, fine_n, nu_post,
                        tmp64a, tmp64b, v64, fine_n, c64_fine_bytes);
                    if (status != QSW_STATUS_OK) goto cleanup;
                }
            }
            if (prof_on) { prof_post += mgt_now() - t_prof; t_prof = mgt_now(); }
            if (use_v8) {
                const void *srcp[8];
                void *dstp[8];
                for (r = 0; r < 8; ++r) { srcp[r] = 0; dstp[r] = 0; }
                for (r = 0; r < n_rhs; ++r)
                    dstp[r] = Zbase +
                        (size_t)r * (size_t)restart * fine_bytes +
                        (size_t)col * fine_bytes;
                srcp[0] = v8z;
                status = spawn_v8_conv(1, n_rhs, fine_n, srcp, dstp);
                if (status != QSW_STATUS_OK) goto cleanup;
            } else {
                for (r = 0; r < n_rhs; ++r) {
                    char *zr = (char *)z64 + (size_t)r * c64_fine_bytes;
                    void *Zcol = Zbase +
                        (size_t)r * (size_t)restart * fine_bytes +
                        (size_t)col * fine_bytes;
                    cast_c64_to_c128(zr, Zcol, fine_n);
                }
            }
            for (r = 0; r < n_rhs; ++r) {
                void *Zcol = Zbase +
                    (size_t)r * (size_t)restart * fine_bytes +
                    (size_t)col * fine_bytes;
                char *Vr = Vbase +
                    (size_t)r * (size_t)(restart + 1) * fine_bytes;
                char *wv = wvec_b + (size_t)r * fine_bytes;
                qsw_acc *Hr = H + (size_t)r * (restart + 1) * restart;
                qsw_acc *csr = cs + (size_t)r * restart;
                qsw_acc *snr = sn + (size_t)r * restart;
                qsw_acc *gr = g + (size_t)r * (restart + 1);
                qsw_acc diagonal, next_h, old_g;
                double next_norm, denom_d;
                status = wide_mg_schur_raw(
                    &b, wv, Zcol, mg_clover_target, mg_inv_other,
                    0, 0, 0, parity, tmp0, tmp1, fine_bytes);
                if (status != QSW_STATUS_OK) goto cleanup;
                if (prof_on) { prof_mat += mgt_now() - t_prof; t_prof = mgt_now(); }
                for (row = 0; row <= col; ++row) {
                    void *Vrow = (char *)Vr + (size_t)row * fine_bytes;
                    qsw_acc coeff = strict_vdot(Vrow, wv, dtype, fine_n);
                    Hr[(size_t)row * restart + col] = coeff;
                    strict_vsubmul(wv, Vrow, coeff, dtype, fine_n);
                }
                next_norm = sqrt(strict_norm2(wv, dtype, fine_n));
                Hr[(size_t)(col + 1) * restart + col] =
                    qc_make(next_norm, 0.0);
                {
                    void *Vnext = (char *)Vr +
                                  (size_t)(col + 1) * fine_bytes;
                    if (next_norm > eps)
                        strict_vscale_copy(Vnext, wv,
                                           qc_make(1.0 / next_norm, 0.0),
                                           dtype, fine_n);
                    else
                        strict_vzero(Vnext, dtype, fine_n);
                }
                for (row = 0; row < col; ++row) {
                    qsw_acc upper = Hr[(size_t)row * restart + col];
                    qsw_acc lower = Hr[(size_t)(row + 1) * restart + col];
                    Hr[(size_t)row * restart + col] =
                        qc_add(qc_mul(qc_conj(csr[row]), upper),
                               qc_mul(qc_conj(snr[row]), lower));
                    Hr[(size_t)(row + 1) * restart + col] =
                        qc_add(qc_mul(qc_neg(snr[row]), upper),
                               qc_mul(csr[row], lower));
                }
                diagonal = Hr[(size_t)col * restart + col];
                next_h = Hr[(size_t)(col + 1) * restart + col];
                denom_d = sqrt(qc_abs2(diagonal) + qc_abs2(next_h));
                if (denom_d > 0.0) {
                    qsw_acc invd = qc_make(1.0 / denom_d, 0.0);
                    snr[col] = qc_mul(next_h, invd);
                    csr[col] = qc_mul(diagonal, invd);
                    Hr[(size_t)col * restart + col] =
                        qc_add(qc_mul(qc_conj(csr[col]), diagonal),
                               qc_mul(qc_conj(snr[col]), next_h));
                    Hr[(size_t)(col + 1) * restart + col] =
                        qc_make(0.0, 0.0);
                }
                old_g = gr[col];
                gr[col + 1] = qc_mul(qc_neg(snr[col]), old_g);
                gr[col] = qc_mul(qc_conj(csr[col]), old_g);
                if (next_norm <= eps ||
                    sqrt(qc_abs2(gr[col + 1])) <= target[r])
                    est_done[r] = 1;
                if (prof_on) { prof_ortho += mgt_now() - t_prof; t_prof = mgt_now(); }
            }
            ++num_iter;
            {
                int all_est = 1;
                for (r = 0; r < n_rhs; ++r)
                    if (!est_done[r]) all_est = 0;
                if (all_est) {
                    inner_cycle = col + 1;
                    break;
                }
            }
        }
        /* Back substitution and true-residual restart per RHS. */
        for (r = 0; r < n_rhs; ++r) {
            qsw_acc *Hr = H + (size_t)r * (restart + 1) * restart;
            qsw_acc *gr = g + (size_t)r * (restart + 1);
            qsw_acc *yr = y + (size_t)r * (restart + 1);
            char *xr = xvec_b + (size_t)r * fine_bytes;
            char *wv = wvec_b + (size_t)r * fine_bytes;
            char *rr = rvec_b + (size_t)r * fine_bytes;
            const void *brhs = (const char *)(intptr_t)full_rhs_batch +
                               (size_t)r * 2u * fine_bytes;
            for (row = inner_cycle - 1; row >= 0; --row) {
                qsw_acc value = gr[row];
                qsw_acc diagonal;
                for (col = row + 1; col < inner_cycle; ++col)
                    value = qc_sub(value, qc_mul(
                        Hr[(size_t)row * restart + col], yr[col]));
                diagonal = Hr[(size_t)row * restart + row];
                yr[row] = qc_abs2(diagonal) == 0.0
                    ? qc_make(0.0, 0.0) : qc_div(value, diagonal);
            }
            for (col = 0; col < inner_cycle; ++col) {
                void *Zcol = Zbase +
                    (size_t)r * (size_t)restart * fine_bytes +
                    (size_t)col * fine_bytes;
                strict_vaxpy(xr, Zcol, yr[col], dtype, fine_n);
            }
            status = wide_mg_schur_raw(
                &b, wv, xr, mg_clover_target, mg_inv_other,
                0, 0, 0, parity, tmp0, tmp1, fine_bytes);
            if (status != QSW_STATUS_OK) goto cleanup;
            status = wide_mg_prepare_raw(&b, rr, brhs, mg_inv_other,
                                         parity, tmp0, tmp1, fine_bytes);
            if (status != QSW_STATUS_OK) goto cleanup;
            strict_vsubmul(rr, wv, qc_make(1.0, 0.0), dtype, fine_n);
            residual[r] = sqrt(strict_norm2(rr, dtype, fine_n));
            if (!conv[r] && residual[r] <= target[r]) {
                conv[r] = 1;
                iters[r] = num_iter;
            }
            if (conv[r]) converged[r] = 1;
            iterations[r] = conv[r] ? iters[r] : num_iter;
            final_true_residual[r] = residual[r];
        }
        all_conv = 1;
        for (r = 0; r < n_rhs; ++r) if (!conv[r]) all_conv = 0;
    }
    for (r = 0; r < n_rhs; ++r) {
        if (!conv[r]) iterations[r] = num_iter;
        final_true_residual[r] = residual[r];
        {
            const void *brhs = (const char *)(intptr_t)full_rhs_batch +
                               (size_t)r * 2u * fine_bytes;
            void *bout = (char *)(intptr_t)full_out_batch +
                         (size_t)r * 2u * fine_bytes;
            char *xr = xvec_b + (size_t)r * fine_bytes;
            status = strict_fine_reconstruct_raw(
                &b, bout, brhs, xr,
                (const void *)(intptr_t)clover_ee_inv,
                (const void *)(intptr_t)clover_oo_inv, parity, tmp0, tmp1,
                fine_bytes);
            if (status != QSW_STATUS_OK) goto cleanup;
        }
    }
    if (prof_on) {
        fprintf(stderr,
                "PYQSW::MG_BATCH_PROF rank=%d n_rhs=%d its=%d "
                "coarse_its=%lld pre=%.3f restrict=%.3f coarse=%.3f "
                "prolong=%.3f post=%.3f mat=%.3f ortho=%.3f ds=%.3f "
                "p1=%.3f mpi=%.3f p2=%.3f spawns=%lld "
                "v8p1=%.3f v8mpi=%.3f v8p2=%.3f v8clov=%.3f "
                "v8ds=%lld v8cv=%lld txr=%.3f txc=%.3f txp=%.3f "
                "v8dot=%.3f v8mr=%.3f v8vec=%.3f\n",
                b.coord[0] + b.grid[0] * (b.coord[1] + b.grid[1] *
                (b.coord[2] + b.grid[2] * b.coord[3])),
                n_rhs, num_iter, coarse_its_sum, prof_pre, prof_restrict,
                prof_coarse, prof_prolong, prof_post, prof_mat, prof_ortho,
                g_msym_dslash_s, g_msym_p1_s, g_msym_mpi_s, g_msym_p2_s,
                g_msym_dslash_spawns, g_v8p1_s, g_v8mpi_s, g_v8p2_s,
                g_v8clov_s, g_v8dslash_spawns, g_v8clov_spawns,
                prof_txr, prof_txc, prof_txp,
                g_v8dot_s, g_v8mr_s, g_v8vec_s);
    }
cleanup:
    if (tgc_set) {
        g_time_gauge_cache = saved_tgc;
        g_time_gauge_owner = saved_tgc_owner;
    }
    free(tmp0); free(tmp1); free(crhs); free(cout);
    free(crhs_b); free(cout_b);
    free(in64); free(z64); free(w64); free(tmp64a); free(tmp64b);
    free(v64); free(v8raw); free(v8craw);
    free(H); free(cs); free(sn); free(g); free(y);
    free(mem);
    return status;
}

/* Public wide-MG FGMRES batch entry.  For n_rhs <= 16 this is one direct
 * call into the fused tile kernel (preserving all existing v8/fine64 batching
 * and allocation accounting).  For n_rhs > 16 the contiguous [n_rhs][2][vec]
 * batch is processed in tiles of at most PYQSW_MG_MRHS_TILE (default 4,
 * capped at 16) RHS via a temporary chunk buffer, accumulating per-RHS
 * iterations/converged/final_true_residual in place and reporting peak
 * per-tile allocated_bytes. */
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
    unsigned long long *allocated_bytes)
{
    const int32_t *p = (const int32_t *)(intptr_t)params;
    const int64_t *s = (const int64_t *)(intptr_t)set_ptrs;
    QswBase b;
    const char *src_b = (const char *)(intptr_t)full_rhs_batch;
    char *dst_b = (char *)(intptr_t)full_out_batch;
    char *in_chunk = 0, *out_chunk = 0;
    const char *env;
    size_t fine_n, fine_bytes, rhs_bytes, chunk_bytes;
    unsigned long long peak_alloc = 0, chunk_alloc = 0;
    int tile = (n_rhs <= 16) ? 8 : 4, r0, status;
    if (restart <= 0 || max_iter <= 0 || !(tolerance > 0.0) ||
        n_rhs <= 0 || iterations == 0 || converged == 0 ||
        final_true_residual == 0 || allocated_bytes == 0 ||
        full_out_batch == 0 || full_rhs_batch == 0 || params == 0 ||
        set_ptrs == 0) {
        return QSW_STATUS_INVALID;
    }
    if (n_rhs <= 8) {
        return clover_wide_mg_fgmres_batch_tile(
            full_out_batch, full_rhs_batch, gauge, clover_ee, clover_oo,
            clover_ee_inv, clover_oo_inv, fine_null_vectors, sitting,
            hop_nn, hop_diag, set_ptrs, params,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
            restart, max_iter, tolerance, nu_pre, nu_post,
            coarse_max_iter, coarse_tol, n_rhs,
            iterations, converged, final_true_residual, allocated_bytes);
    }
    *allocated_bytes = 0;
    if (e <= 0 || e != 12) return QSW_STATUS_INVALID;
    status = resolve_clover_state(p, s, &b, 0);
    if (status != QSW_STATUS_OK) return status;
    if (b.half_sites <= 0) return QSW_STATUS_INVALID;
    if ((uint64_t)e > UINT64_MAX / (uint64_t)b.half_sites)
        return QSW_STATUS_MEMORY;
    fine_n = (size_t)e * (size_t)b.half_sites;
    if (fine_n > SIZE_MAX / 32u) return QSW_STATUS_MEMORY;
    fine_bytes = fine_n * 16u;
    rhs_bytes = 2u * fine_bytes;
    if ((uint64_t)n_rhs > (uint64_t)SIZE_MAX / (uint64_t)rhs_bytes)
        return QSW_STATUS_MEMORY;
    env = getenv("PYQSW_MG_MRHS_TILE");
    if (env != 0 && env[0] != 0) {
        int v = atoi(env);
        if (v >= 1 && v <= 16) tile = v;
    }
    if (tile > n_rhs) tile = n_rhs;
    if (tile < 1) tile = 1;
    chunk_bytes = rhs_bytes * (size_t)tile;
    in_chunk = (char *)malloc(chunk_bytes);
    out_chunk = (char *)malloc(chunk_bytes);
    if (in_chunk == 0 || out_chunk == 0) {
        free(in_chunk); free(out_chunk);
        return QSW_STATUS_MEMORY;
    }
    for (r0 = 0; r0 < n_rhs; r0 += tile) {
        int B = n_rhs - r0 < tile ? n_rhs - r0 : tile;
        size_t bytes = (size_t)B * rhs_bytes;
        memcpy(in_chunk, src_b + (size_t)r0 * rhs_bytes, bytes);
        status = clover_wide_mg_fgmres_batch_tile(
            (long long)(intptr_t)out_chunk,
            (long long)(intptr_t)in_chunk,
            gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv,
            fine_null_vectors, sitting, hop_nn, hop_diag, set_ptrs, params,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
            restart, max_iter, tolerance, nu_pre, nu_post,
            coarse_max_iter, coarse_tol, B,
            iterations + r0, converged + r0, final_true_residual + r0,
            &chunk_alloc);
        if (status != QSW_STATUS_OK) {
            free(in_chunk); free(out_chunk);
            *allocated_bytes = peak_alloc;
            return status;
        }
        memcpy(dst_b + (size_t)r0 * rhs_bytes, out_chunk, bytes);
        if (chunk_alloc > peak_alloc) peak_alloc = chunk_alloc;
    }
    free(in_chunk); free(out_chunk);
    *allocated_bytes = peak_alloc;
    return QSW_STATUS_OK;
}
