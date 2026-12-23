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
 * The solver recurrence matches cuda-qcu's LatticeWilsonBistabCg /
 * LatticeWilsonCg:
 *   S = I - kappa^2 H_oe H_eo (odd Schur operator)
 *   b__o = b_o + kappa H_oe b_e
 *   S x_o = b__o, x_e = b_e + kappa H_eo x_o
 * All dslash and vector updates run on the 64 slave cores; the host core only
 * orchestrates Krylov scalar updates and spawn/join.
 */
#include <crts.h>

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef QSW_WITH_MPI
#include <mpi.h>
#include <dlfcn.h>
#endif

#include "qsw_abi.h"
#include "qsw_internal.h"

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
#define QSW_LAT_C64 2
#define QSW_LAT_C128 3
#define QSW_SET_PTRS_BOUNDARY_PHASE 100
#define QSW_PARAMS_SIZE 58
#define QSW_SET_PTRS_SIZE 101
#define QSW_MAX_SET_SLOTS 128
#define QSW_SLAVE_COUNT 64

extern SLAVE_FUN(qsw_dslash_slave)(void *);
extern SLAVE_FUN(qsw_vec_slave)(void *);
extern SLAVE_FUN(qsw_dot_slave)(void *);

typedef struct {
    int32_t dtype;
    int32_t dims[4];
    int32_t phase[4];
    int64_t half_sites;
    const void *gauge;
    double kappa;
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
    int phase[4];
} QswSetState;

static QswSetState g_sets[QSW_MAX_SET_SLOTS];
static int g_iterations[QSW_MAX_SET_SLOTS];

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
    return QSW_STATUS_OK;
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
    if (idx < 0 || idx >= QSW_MAX_SET_SLOTS) return -1;
    return idx;
}

static int read_argv(const void *argv, int32_t dtype, double *mass,
                     double *atol, double *csw)
{
    if (argv == 0) return 0;
    if (dtype == QSW_LAT_C64) {
        const float *a = (const float *)argv;
        *mass = (double)a[0];
        *atol = (double)a[1];
        *csw = (double)a[7];
    } else {
        const double *a = (const double *)argv;
        *mass = a[0];
        *atol = a[1];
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

static int spawn_dslash(const QswBase *b, int32_t parity, int32_t dagger,
                        void *out, const void *in)
{
    QswDslashArgs args;
    fill_dslash_args(&args, b, parity, dagger, out, in);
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
        args.halo_phase = 1;
        if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
            athread_join() != 0 || args.error != 0) {
            free(mem);
            return QSW_STATUS_INTERNAL;
        }
        /* Halo exchange: raw low face to rank-minus, high-face contribution to
         * rank-plus; receive from rank-plus (fwd) and rank-minus (bwd). */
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
                if (q_mpi_irecv((void *)args.recv_fwd[d], count, MPI_BYTE,
                                rplus, tag_fwd, MPI_COMM_WORLD,
                                &reqs[nreq++]) != MPI_SUCCESS ||
                    q_mpi_irecv((void *)args.recv_bwd[d], count, MPI_BYTE,
                                rminus, tag_bwd, MPI_COMM_WORLD,
                                &reqs[nreq++]) != MPI_SUCCESS ||
                    q_mpi_isend(args.send_fwd[d], count, MPI_BYTE, rminus,
                                tag_fwd, MPI_COMM_WORLD,
                                &reqs[nreq++]) != MPI_SUCCESS ||
                    q_mpi_isend(args.send_bwd[d], count, MPI_BYTE, rplus,
                                tag_bwd, MPI_COMM_WORLD,
                                &reqs[nreq++]) != MPI_SUCCESS) {
                    free(mem);
                    return QSW_STATUS_INTERNAL;
                }
            }
            if (nreq > 0 &&
                q_mpi_waitall(nreq, reqs, MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
                free(mem);
                return QSW_STATUS_INTERNAL;
            }
        }
        /* Phase 2: local stencil + received halo contributions. */
        args.halo_phase = 2;
        status = QSW_STATUS_OK;
        if (athread_spawn(qsw_dslash_slave, &args) != 0 ||
            athread_join() != 0 || args.error != 0) {
            status = QSW_STATUS_INTERNAL;
        }
        free(mem);
        return status;
    }
#else
    (void)out; (void)in; (void)parity; (void)dagger;
    return QSW_STATUS_UNSUPPORTED;
#endif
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
    double mass, atol, csw;
    int status;
    int slot;
    slot = slot_index(p);
    if (slot < 0) return QSW_STATUS_INVALID;
    status = validate_geometry(p, dims, &half_sites);
    if (status != QSW_STATUS_OK) return status;
    {
        QswBase pb;
        memset(&pb, 0, sizeof(pb));
        status = prepare_distribution(p, &pb);
        if (status != QSW_STATUS_OK) return status;
    }
    if (argv == 0) return QSW_STATUS_INVALID;
    if (!decode_boundary_phase(s, phase)) return QSW_STATUS_INVALID;
    if (!read_argv(a, p[QSW_DATA_TYPE], &mass, &atol, &csw)) {
        return QSW_STATUS_INVALID;
    }
    if (!isfinite(mass) || !isfinite(atol) || !isfinite(csw)) {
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
    g_sets[slot].phase[0] = phase[0];
    g_sets[slot].phase[1] = phase[1];
    g_sets[slot].phase[2] = phase[2];
    g_sets[slot].phase[3] = phase[3];
    g_iterations[slot] = 0;
    return QSW_STATUS_OK;
}

QSW_API int applyEndQsw(long long set_ptrs, long long params)
{
    (void)set_ptrs;
    if (params == 0) return QSW_STATUS_INVALID;
    /* Keep g_iterations readable until the next solve; the state slot is
     * invalidated so stale operations fail closed. */
    {
        const int32_t *p = (const int32_t *)(intptr_t)params;
        int slot = slot_index(p);
        if (slot >= 0) g_sets[slot].valid = 0;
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
    if (p[QSW_SET_PLAN] != 0 && p[QSW_SET_PLAN] != 1) {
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
        status = dot_op(dtype, len, tv, sv, &ts);
        if (status != QSW_STATUS_OK) goto done;
        status = dot_op(dtype, len, tv, tv, &tt);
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
        if (q_mpi_finalize() != MPI_SUCCESS) return QSW_STATUS_INTERNAL;
    }
    g_mpi_ready = 0;
    return QSW_STATUS_OK;
#else
    return QSW_STATUS_UNSUPPORTED;
#endif
}
