/*
 * qsw_slave.c — SW slave-core Wilson hopping (bare dslash) and linear-algebra
 * kernels for pyqsw.qsw.
 *
 * Dslash implements the unnormalised hopping sum used by the QCU family:
 *
 *   H psi(x) = sum_mu [ (1 - gamma_mu) U_mu(x) psi(x+mu)
 *                     + (1 + gamma_mu) U_mu(x-mu)^dag psi(x-mu) ]
 *
 * on the parity-compressed canonical layout (target parity selected by
 * params[_PARITY_]); the input/output arrays hold one compact parity
 * (12 components per half-site).  The gauge link is stored by its site parity
 * in [2,3,3,4,X,Y,Z,T/2] format.
 *
 * A dagger request swaps the gamma signs (H_dag = gamma5 H gamma5) while
 * keeping the gauge links in place.  This is the adjoint operator used by the
 * normal-equation CG companion.
 *
 * The site-to-time mapping is t = 2*t2 + (((x+y+z)&1) ^ parity).  Spatial hops
 * keep t2 unchanged; temporal hops shift t2 by the target parity bit so the
 * neighbouring site belongs to the complementary parity.  A hop wrapping the
 * global boundary is multiplied by the per-direction phase (+1/-1) decoded
 * from set_ptrs[100].
 *
 * Performance roadmap (2026-12-25, see logs/v20261225.txt): dslash and Clover
 * apply are limited by strided LDM/DMA traffic (measured 23.89 GB/s strided
 * vs 28.54 GB/s contiguous read+write per core group).  Planned SW-specific
 * work includes multi-RHS LDM residency, site-major/larger DMA segments,
 * double-buffered DMA/compute overlap, explicit doublev8/floatv8 SIMD, and
 * multi-RHS/service kernels for Clover multigrid and mixed precision.
 * 2026-12-25 experiment: spatial-SoA floatv8 kernels (qsw_simd_soa_ldm.h)
 * are numerically correct but legacy c64 mixed dslash/Clover are already
 * strided-DMA-bandwidth bound; the SIMD path is opt-in (PYQSW_CLOVER_SIMD=1)
 * and reducing matrix/source traffic or iteration count is the next lever.  The
 * taskbook also tracks the upstream cuda-qcu/torch-qcu synchronization gap
 * and SW-utilization/local-documentation-skill absorption KPIs.  Hard gate
 * (2026-12-25): iterate on L24 only until L24 reaches cuda-qcu performance;
 * L32/L48 production jobs are frozen until that gate is met.
 *
 * In addition to dslash, the file provides:
 *   - qsw_vec_slave: element-wise complex vector updates (modes in QswVecArgs)
 *   - qsw_dot_slave: conjugate dot-product partial sums (64 partials)
 */
#include <crts.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#include "qsw_internal.h"

/* Gamma transform from KUPL/QCU's spinor basis:
 *   sign = +1 -> (1 - gamma_dir), sign = -1 -> (1 + gamma_dir).
 * Directions: 0=x, 1=y, 2=z, 3=t. */
#include "qsw_gamma.h"

/* Add one directed hop contribution:
 *   transported[spin,row] = sum_col link[row,col] * src[spin,col]
 *   result[spin,color]   += hop_sign * gamma_transform(transported)
 * "dagger" conjugates/transposes the gauge link in place.  Source and gauge
 * strides are separate so the same kernel serves local fields (stride HS) and
 * face halo buffers (component-major [12][face_sites], stride face_sites). */
#define DEFINE_HOP_FUNC(NAME, T, GAMMA)                                         \
static void NAME(const T *src, int64_t src_site, int64_t src_stride,            \
                 const T *gauge, int64_t gauge_site, int64_t gauge_stride,      \
                 int parity, int dir, int dagger, int gamma_sign, int hop_sign, \
                 T result[12])                                                  \
{                                                                               \
    T transported[12];                                                          \
    T h[4];                                                                     \
    int spin, row, col, color;                                                  \
    for (spin = 0; spin < 4; ++spin) {                                          \
        for (row = 0; row < 3; ++row) {                                         \
            T sum;                                                              \
            sum.re = 0;                                                         \
            sum.im = 0;                                                         \
            for (col = 0; col < 3; ++col) {                                     \
                int ridx = dagger ? col * 12 + row * 4 : row * 12 + col * 4;    \
                const T *u = gauge +                                            \
                    (int64_t)(parity * 36 + ridx + dir) * gauge_stride +        \
                        gauge_site;                                             \
                const T *v = src +                                              \
                    (int64_t)(spin * 3 + col) * src_stride + src_site;          \
                T e = *u;                                                       \
                T p;                                                            \
                if (dagger) e.im = -e.im;                                       \
                p.re = e.re * v->re - e.im * v->im;                             \
                p.im = e.re * v->im + e.im * v->re;                             \
                sum.re += p.re;                                                 \
                sum.im += p.im;                                                 \
            }                                                                   \
            transported[spin * 3 + row] = sum;                                  \
        }                                                                       \
    }                                                                           \
    for (color = 0; color < 3; ++color) {                                       \
        T v[4];                                                                 \
        for (spin = 0; spin < 4; ++spin) {                                      \
            v[spin] = transported[spin * 3 + color];                            \
        }                                                                       \
        GAMMA(dir, gamma_sign, v, h);                                           \
        for (spin = 0; spin < 4; ++spin) {                                      \
            result[spin * 3 + color].re += hop_sign * h[spin].re;               \
            result[spin * 3 + color].im += hop_sign * h[spin].im;               \
        }                                                                       \
    }                                                                           \
}


/* -------------------------------------------------------------------------
 * LDM/DMA staging helpers.
 *
 * Direct host-memory loads from slave cores are slow on SW; the kernels below
 * use a private full-capacity LDM pool (225024 B; three aligned 75008 B
 * staging buffers) and CRTS DMA
 * to stream contiguous site chunks into LDM, compute there, and DMA results
 * back.  This mirrors the high-bandwidth strategy of cpp/einsum and CUDA-qcu's
 * single-pass gauge/source reuse and packed-matrix layout.
 * ------------------------------------------------------------------------- */
/* Three logical LDM buffers partition the maximum runtime-safe hardware-sized
 * pool (QSW_LDM_POOL_BYTES in qsw_internal.h; 75008 B per buffer at 225024 B,
 * vs the legacy 3 x 32 KiB = 96 KiB subset).  This file also includes
 * qsw_gamma.h and qsw_hop_span.c for the short-named hop span kernels; see
 * make.sh / cpp/qsw/AGENTS.md for the swgcc symbol-length workaround. */

__thread_local unsigned char qsw_ldm_pool[QSW_LDM_POOL_BYTES]
    __attribute__((aligned(64)));

/* SW CRTS DMA descriptors are limited per call; larger LDM tiles must be
 * transferred as multiple bounded chunks.  32768 bytes is the proven safe
 * single-call size from all earlier kernels (the legacy 32 KiB buffer cap). */
#define QSW_DMA_MAX_BYTES 32768

static int qsw_dma_contig_get(void *dst, const void *src, int64_t total_bytes)
{
    int64_t off = 0;
    if (total_bytes <= 0) return 0;
    if (total_bytes > INT_MAX) return 1;
    while (off < total_bytes) {
        int chunk = (int)((total_bytes - off > QSW_DMA_MAX_BYTES)
                              ? QSW_DMA_MAX_BYTES : (total_bytes - off));
        if (CRTS_dma_get((char *)dst + off,
                         (void *)((const char *)src + off), chunk) != 0)
            return 1;
        off += chunk;
    }
    return 0;
}

static int qsw_dma_contig_put(void *dst, const void *src, int64_t total_bytes)
{
    int64_t off = 0;
    if (total_bytes <= 0) return 0;
    if (total_bytes > INT_MAX) return 1;
    while (off < total_bytes) {
        int chunk = (int)((total_bytes - off > QSW_DMA_MAX_BYTES)
                              ? QSW_DMA_MAX_BYTES : (total_bytes - off));
        if (CRTS_dma_put((char *)dst + off,
                         (void *)((const char *)src + off), chunk) != 0)
            return 1;
        off += chunk;
    }
    return 0;
}

static int qsw_dma_rows_get(void *dst, const void *src,
                            int64_t src_row_elems, int nrows,
                            int len, int elem)
{
    int64_t total = (int64_t)nrows * len * elem;
    int64_t seg = (int64_t)len * elem;
    int64_t gap = (src_row_elems - len) * elem;
    if (total <= 0) return 0;
    if (total > INT_MAX || seg > INT_MAX || gap < 0 || gap > INT_MAX)
        return 1;
    if (total <= QSW_DMA_MAX_BYTES) {
        if (gap == 0) return CRTS_dma_get(dst, (void *)src, (int)total);
        return CRTS_dma_get_stride(dst, (void *)src, (int)total,
                                   (int)seg, (int)gap);
    }
    if (seg <= QSW_DMA_MAX_BYTES) {
        int rows_per = (int)(QSW_DMA_MAX_BYTES / seg);
        int r0;
        if (rows_per < 1) rows_per = 1;
        for (r0 = 0; r0 < nrows; r0 += rows_per) {
            int rn = nrows - r0;
            int64_t sub_total;
            if (rn > rows_per) rn = rows_per;
            sub_total = (int64_t)rn * seg;
            if (gap == 0) {
                if (CRTS_dma_get((char *)dst + (int64_t)r0 * seg,
                                 (void *)((const char *)src +
                                          (int64_t)r0 * src_row_elems * elem),
                                 (int)sub_total) != 0)
                    return 1;
            } else {
                if (CRTS_dma_get_stride((char *)dst + (int64_t)r0 * seg,
                                        (void *)((const char *)src +
                                                 (int64_t)r0 * src_row_elems * elem),
                                        (int)sub_total, (int)seg,
                                        (int)gap) != 0)
                    return 1;
            }
        }
        return 0;
    }
    {
        int cols_per = (int)(QSW_DMA_MAX_BYTES / elem);
        int r, c0;
        if (cols_per < 1) return 1;
        for (r = 0; r < nrows; ++r) {
            const char *srow = (const char *)src +
                               (int64_t)r * src_row_elems * elem;
            char *drow = (char *)dst + (int64_t)r * seg;
            for (c0 = 0; c0 < len; c0 += cols_per) {
                int cn = len - c0;
                if (cn > cols_per) cn = cols_per;
                if (CRTS_dma_get(drow + (int64_t)c0 * elem,
                                 (void *)(srow + (int64_t)c0 * elem),
                                 cn * elem) != 0)
                    return 1;
            }
        }
        return 0;
    }
}

static int qsw_dma_rows_put(void *dst, const void *src,
                            int64_t dst_row_elems, int nrows,
                            int len, int elem)
{
    int64_t total = (int64_t)nrows * len * elem;
    int64_t seg = (int64_t)len * elem;
    int64_t gap = (dst_row_elems - len) * elem;
    if (total <= 0) return 0;
    if (total > INT_MAX || seg > INT_MAX || gap < 0 || gap > INT_MAX)
        return 1;
    if (total <= QSW_DMA_MAX_BYTES) {
        if (gap == 0) return CRTS_dma_put(dst, (void *)src, (int)total);
        return CRTS_dma_put_stride(dst, (void *)src, (int)total,
                                   (int)seg, (int)gap);
    }
    if (seg <= QSW_DMA_MAX_BYTES) {
        int rows_per = (int)(QSW_DMA_MAX_BYTES / seg);
        int r0;
        if (rows_per < 1) rows_per = 1;
        for (r0 = 0; r0 < nrows; r0 += rows_per) {
            int rn = nrows - r0;
            int64_t sub_total;
            if (rn > rows_per) rn = rows_per;
            sub_total = (int64_t)rn * seg;
            if (gap == 0) {
                if (CRTS_dma_put((char *)dst + (int64_t)r0 * seg,
                                 (void *)((const char *)src +
                                          (int64_t)r0 * seg),
                                 (int)sub_total) != 0)
                    return 1;
            } else {
                if (CRTS_dma_put_stride((char *)dst +
                                            (int64_t)r0 * dst_row_elems * elem,
                                        (void *)((const char *)src +
                                                 (int64_t)r0 * seg),
                                        (int)sub_total, (int)seg,
                                        (int)gap) != 0)
                    return 1;
            }
        }
        return 0;
    }
    {
        int cols_per = (int)(QSW_DMA_MAX_BYTES / elem);
        int r, c0;
        if (cols_per < 1) return 1;
        for (r = 0; r < nrows; ++r) {
            char *drow = (char *)dst +
                         (int64_t)r * dst_row_elems * elem;
            const char *srow = (const char *)src + (int64_t)r * seg;
            for (c0 = 0; c0 < len; c0 += cols_per) {
                int cn = len - c0;
                if (cn > cols_per) cn = cols_per;
                if (CRTS_dma_put(drow + (int64_t)c0 * elem,
                                 (void *)(srow + (int64_t)c0 * elem),
                                 cn * elem) != 0)
                    return 1;
            }
        }
        return 0;
    }
}


#include "qsw_simd_soa_ldm.h"
#include "qsw_simd_v8_ldm.h"

#define DEFINE_DSLASH_RUN(NAME, T, HOP)                                         \
static void NAME(QswDslashArgs *a, int tid)                               \
{                                                                               \
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];                   \
    const int Tdim = a->dims[3];                                                \
    const int Ht = Tdim / 2;                                                    \
    const int target = a->parity;                                               \
    const int source = 1 - target;                                              \
    const int gs_f = a->dagger ? -1 : 1;                                        \
    const int gs_b = -gs_f;                                                     \
    const int64_t HS = a->half_sites;                                           \
    const int Gx = a->grid[0], Gy = a->grid[1];                                 \
    const int Gz = a->grid[2], Gt = a->grid[3];                                 \
    const int any_grid = (Gx > 1) || (Gy > 1) || (Gz > 1) || (Gt > 1);          \
    const int do_send = (a->halo_phase != 2) && any_grid;                       \
    const int do_compute = (a->halo_phase != 1);                                \
    const int64_t face_sites[4] = {                                             \
        (int64_t)Y * Z * Ht, (int64_t)X * Z * Ht,                               \
        (int64_t)X * Y * Ht, (int64_t)X * Y * Z                                 \
    };                                                                          \
    const int hp_fwd[4] = {                                                     \
        (Gx > 1 && a->coord[0] == Gx - 1) ? a->phase[0] : 1,                    \
        (Gy > 1 && a->coord[1] == Gy - 1) ? a->phase[1] : 1,                    \
        (Gz > 1 && a->coord[2] == Gz - 1) ? a->phase[2] : 1,                    \
        (Gt > 1 && a->coord[3] == Gt - 1) ? a->phase[3] : 1                     \
    };                                                                          \
    T *send_fwd[4];                                                             \
    T *send_bwd[4];                                                             \
    const T *recv_fwd[4];                                                       \
    const T *recv_bwd[4];                                                       \
    const T *in = (const T *)a->in;                                             \
    const T *gauge = (const T *)a->gauge;                                       \
    T *out = (T *)a->out;                                                       \
    int64_t start = (HS * tid) / 64;                                            \
    int64_t end = (HS * (tid + 1)) / 64;                                        \
    int64_t site;                                                               \
    int q;                                                                      \
    for (q = 0; q < 4; ++q) {                                                   \
        send_fwd[q] = (T *)a->send_fwd[q];                                      \
        send_bwd[q] = (T *)a->send_bwd[q];                                      \
        recv_fwd[q] = (const T *)a->recv_fwd[q];                                \
        recv_bwd[q] = (const T *)a->recv_bwd[q];                                \
    }                                                                           \
    if (a->halo_phase == 0 && any_grid) { a->error = 2; return; }               \
    for (site = start; site < end; ++site) {                                    \
        int64_t qq = site;                                                      \
        int t2 = (int)(qq % Ht);                                                \
        qq /= Ht;                                                               \
        int z = (int)(qq % Z);                                                  \
        qq /= Z;                                                                \
        int y = (int)(qq % Y);                                                  \
        qq /= Y;                                                                \
        int x = (int)qq;                                                        \
        int sm = (x + y + z) & 1;                                               \
        int b = sm ^ target;                                                    \
        int i;                                                                  \
        int64_t idx;                                                            \
        if (do_send) {                                                          \
            /* Pack raw source psi on the low faces (to rank-minus). */         \
            if (Gx > 1 && x == 0) {                                             \
                idx = ((int64_t)y * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[0][(int64_t)i * face_sites[0] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            if (Gy > 1 && y == 0) {                                             \
                idx = ((int64_t)x * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[1][(int64_t)i * face_sites[1] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            if (Gz > 1 && z == 0) {                                             \
                idx = ((int64_t)x * Y + y) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[2][(int64_t)i * face_sites[2] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            if (Gt > 1 && t2 == 0) {                                            \
                idx = ((int64_t)x * Y + y) * Z + z;                             \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[3][(int64_t)i * face_sites[3] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            /* High-face backward hop contribution (to rank-plus). */           \
            if (Gx > 1 && x == X - 1) {                                         \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 0, 1, gs_b,          \
                    hp_fwd[0], sb_res);                                         \
                idx = ((int64_t)y * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[0][(int64_t)i * face_sites[0] + idx] = sb_res[i];  \
            }                                                                   \
            if (Gy > 1 && y == Y - 1) {                                         \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 1, 1, gs_b,          \
                    hp_fwd[1], sb_res);                                         \
                idx = ((int64_t)x * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[1][(int64_t)i * face_sites[1] + idx] = sb_res[i];  \
            }                                                                   \
            if (Gz > 1 && z == Z - 1) {                                         \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 2, 1, gs_b,          \
                    hp_fwd[2], sb_res);                                         \
                idx = ((int64_t)x * Y + y) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[2][(int64_t)i * face_sites[2] + idx] = sb_res[i];  \
            }                                                                   \
            if (Gt > 1 && t2 == Ht - 1) {                                       \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 3, 1, gs_b,          \
                    hp_fwd[3], sb_res);                                         \
                idx = ((int64_t)x * Y + y) * Z + z;                             \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[3][(int64_t)i * face_sites[3] + idx] = sb_res[i];  \
            }                                                                   \
        }                                                                       \
        if (!do_compute) continue;                                              \
        T result[12];                                                           \
        for (i = 0; i < 12; ++i) { result[i].re = 0; result[i].im = 0; }        \
        /* direction x */                                                       \
        {                                                                       \
            int nx = x + 1;                                                     \
            if (nx < X) {                                                       \
                int64_t sf = ((int64_t)(nx * Y + y) * Z + z) * Ht + t2;         \
                HOP(in, sf, HS, gauge, site, HS, target, 0, 0, gs_f, 1, result);\
            } else if (Gx == 1) {                                               \
                int64_t sf = ((int64_t)y * Z + z) * Ht + t2;                    \
                HOP(in, sf, HS, gauge, site, HS, target, 0, 0, gs_f,            \
                    a->phase[0], result);                                       \
            }                                                                   \
            nx = x - 1;                                                         \
            if (nx >= 0) {                                                      \
                int64_t sb = ((int64_t)(nx * Y + y) * Z + z) * Ht + t2;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 0, 1, gs_b, 1, result);  \
            } else if (Gx == 1) {                                               \
                int64_t sb = ((int64_t)((X - 1) * Y + y) * Z + z) * Ht + t2;    \
                HOP(in, sb, HS, gauge, sb, HS, source, 0, 1, gs_b,              \
                    a->phase[0], result);                                       \
            }                                                                   \
        }                                                                       \
        /* direction y */                                                       \
        {                                                                       \
            int ny = y + 1;                                                     \
            if (ny < Y) {                                                       \
                int64_t sf = ((int64_t)(x * Y + ny) * Z + z) * Ht + t2;         \
                HOP(in, sf, HS, gauge, site, HS, target, 1, 0, gs_f, 1, result);\
            } else if (Gy == 1) {                                               \
                int64_t sf = ((int64_t)(x * Y) * Z + z) * Ht + t2;              \
                HOP(in, sf, HS, gauge, site, HS, target, 1, 0, gs_f,            \
                    a->phase[1], result);                                       \
            }                                                                   \
            ny = y - 1;                                                         \
            if (ny >= 0) {                                                      \
                int64_t sb = ((int64_t)(x * Y + ny) * Z + z) * Ht + t2;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 1, 1, gs_b, 1, result);  \
            } else if (Gy == 1) {                                               \
                int64_t sb = ((int64_t)(x * Y + (Y - 1)) * Z + z) * Ht + t2;    \
                HOP(in, sb, HS, gauge, sb, HS, source, 1, 1, gs_b,              \
                    a->phase[1], result);                                       \
            }                                                                   \
        }                                                                       \
        /* direction z */                                                       \
        {                                                                       \
            int nz = z + 1;                                                     \
            if (nz < Z) {                                                       \
                int64_t sf = ((int64_t)(x * Y + y) * Z + nz) * Ht + t2;         \
                HOP(in, sf, HS, gauge, site, HS, target, 2, 0, gs_f, 1, result);\
            } else if (Gz == 1) {                                               \
                int64_t sf = ((int64_t)(x * Y + y) * Z) * Ht + t2;              \
                HOP(in, sf, HS, gauge, site, HS, target, 2, 0, gs_f,            \
                    a->phase[2], result);                                       \
            }                                                                   \
            nz = z - 1;                                                         \
            if (nz >= 0) {                                                      \
                int64_t sb = ((int64_t)(x * Y + y) * Z + nz) * Ht + t2;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 2, 1, gs_b, 1, result);  \
            } else if (Gz == 1) {                                               \
                int64_t sb = ((int64_t)(x * Y + y) * Z + (Z - 1)) * Ht + t2;    \
                HOP(in, sb, HS, gauge, sb, HS, source, 2, 1, gs_b,              \
                    a->phase[2], result);                                       \
            }                                                                   \
        }                                                                       \
        /* direction t (parity fold may shift t2 by one) */                     \
        {                                                                       \
            int t2f = t2 + b;                                                   \
            if (t2f < Ht) {                                                     \
                int64_t sf = ((int64_t)(x * Y + y) * Z + z) * Ht + t2f;         \
                HOP(in, sf, HS, gauge, site, HS, target, 3, 0, gs_f, 1, result);\
            } else if (Gt == 1) {                                               \
                int t2w = t2f - Ht;                                             \
                int64_t sf = ((int64_t)(x * Y + y) * Z + z) * Ht + t2w;         \
                HOP(in, sf, HS, gauge, site, HS, target, 3, 0, gs_f,            \
                    a->phase[3], result);                                       \
            }                                                                   \
            int t2b = t2 - (1 - b);                                             \
            if (t2b >= 0) {                                                     \
                int64_t sb = ((int64_t)(x * Y + y) * Z + z) * Ht + t2b;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 3, 1, gs_b, 1, result);  \
            } else if (Gt == 1) {                                               \
                int t2w = t2b + Ht;                                             \
                int64_t sb = ((int64_t)(x * Y + y) * Z + z) * Ht + t2w;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 3, 1, gs_b,              \
                    a->phase[3], result);                                       \
            }                                                                   \
        }                                                                       \
        /* Halo receive contributions (grid[d] > 1). */                         \
        if (Gx > 1) {                                                           \
            idx = ((int64_t)y * Z + z) * Ht + t2;                               \
            if (x == 0) {                                                       \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[0][(int64_t)i * face_sites[0] + idx].re, \
                    result[i].im += recv_bwd[0][(int64_t)i * face_sites[0] + idx].im; \
            }                                                                   \
            if (x == X - 1) {                                                   \
                HOP(recv_fwd[0], idx, face_sites[0], gauge, site, HS, target, 0,\
                    0, gs_f, hp_fwd[0], result);                                \
            }                                                                   \
        }                                                                       \
        if (Gy > 1) {                                                           \
            idx = ((int64_t)x * Z + z) * Ht + t2;                               \
            if (y == 0) {                                                       \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[1][(int64_t)i * face_sites[1] + idx].re, \
                    result[i].im += recv_bwd[1][(int64_t)i * face_sites[1] + idx].im; \
            }                                                                   \
            if (y == Y - 1) {                                                   \
                HOP(recv_fwd[1], idx, face_sites[1], gauge, site, HS, target, 1,\
                    0, gs_f, hp_fwd[1], result);                                \
            }                                                                   \
        }                                                                       \
        if (Gz > 1) {                                                           \
            idx = ((int64_t)x * Y + y) * Ht + t2;                               \
            if (z == 0) {                                                       \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[2][(int64_t)i * face_sites[2] + idx].re, \
                    result[i].im += recv_bwd[2][(int64_t)i * face_sites[2] + idx].im; \
            }                                                                   \
            if (z == Z - 1) {                                                   \
                HOP(recv_fwd[2], idx, face_sites[2], gauge, site, HS, target, 2,\
                    0, gs_f, hp_fwd[2], result);                                \
            }                                                                   \
        }                                                                       \
        if (Gt > 1) {                                                           \
            idx = ((int64_t)x * Y + y) * Z + z;                                 \
            if (t2 == 0 && b == 0) {                                            \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[3][(int64_t)i * face_sites[3] + idx].re, \
                    result[i].im += recv_bwd[3][(int64_t)i * face_sites[3] + idx].im; \
            }                                                                   \
            if (t2 == Ht - 1 && b == 1) {                                       \
                HOP(recv_fwd[3], idx, face_sites[3], gauge, site, HS, target, 3,\
                    0, gs_f, hp_fwd[3], result);                                \
            }                                                                   \
        }                                                                       \
        for (i = 0; i < 12; ++i) {                                              \
            out[(int64_t)i * HS + site] = result[i];                            \
        }                                                                       \
    }                                                                           \
}

DEFINE_GAMMA_FUNC(gamma_c128, qsw_c128)
DEFINE_GAMMA_FUNC(gamma_c64, qsw_c64)
DEFINE_HOP_FUNC(hop_c128, qsw_c128, gamma_c128)
DEFINE_HOP_FUNC(hop_c64, qsw_c64, gamma_c64)

/* Compact-row hop for LDM-staged halo phase-1 boundary lines: g9 is
 * [9][rowstride] row-major entries, src/out are [12][rowstride], and each
 * t2 position is accumulated in the same col order as hop_c64/hop_c128. */
#define DEFINE_HOP_COMPACT_FUNC(NAME, T, GAMMA)                                 \
static void NAME(const T *src, const T *g9, int64_t rowstride,                  \
                 int dir, int dagger, int gamma_sign, int hop_sign,             \
                 T *out, int count)                                             \
{                                                                               \
    int s;                                                                      \
    for (s = 0; s < count; ++s) {                                               \
        T transported[12];                                                      \
        T h[4];                                                                 \
        int spin, row, col, color;                                              \
        for (spin = 0; spin < 4; ++spin) {                                      \
            for (row = 0; row < 3; ++row) {                                     \
                T sum;                                                          \
                sum.re = 0;                                                     \
                sum.im = 0;                                                     \
                for (col = 0; col < 3; ++col) {                                 \
                    int idx = dagger ? (col * 3 + row) : (row * 3 + col);       \
                    T e = g9[(int64_t)idx * rowstride + s];                     \
                    T v = src[(int64_t)(spin * 3 + col) * rowstride + s];       \
                    T p;                                                        \
                    if (dagger) e.im = -e.im;                                   \
                    p.re = e.re * v.re - e.im * v.im;                           \
                    p.im = e.re * v.im + e.im * v.re;                           \
                    sum.re += p.re;                                             \
                    sum.im += p.im;                                             \
                }                                                               \
                transported[spin * 3 + row] = sum;                              \
            }                                                                   \
        }                                                                       \
        for (color = 0; color < 3; ++color) {                                   \
            T v[4];                                                             \
            for (spin = 0; spin < 4; ++spin)                                    \
                v[spin] = transported[spin * 3 + color];                        \
            GAMMA(dir, gamma_sign, v, h);                                       \
            for (spin = 0; spin < 4; ++spin) {                                  \
                T *o = &out[(int64_t)(spin * 3 + color) * rowstride + s];       \
                o->re += hop_sign * h[spin].re;                                 \
                o->im += hop_sign * h[spin].im;                                 \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}
DEFINE_HOP_COMPACT_FUNC(hop_compact_c128, qsw_c128, gamma_c128)
DEFINE_HOP_COMPACT_FUNC(hop_compact_c64, qsw_c64, gamma_c64)

/* LDM-resident hop: src is [12][src_stride], gauge is [9][g_stride] with
 * matrix entry (row*3+col); out is [12][out_stride].  src_t/g_t/out_t select
 * the t2 site within the staged blocks. */
#define DEFINE_HOP_LDM_FUNC(NAME, T, GAMMA)                                     \
static void NAME(const T *src, int src_stride, const T *g9, int g_stride,       \
                 int dir, int dagger, int gamma_sign, int hop_sign,             \
                 T *out, int out_stride, int src_t, int g_t, int out_t)         \
{                                                                               \
    T transported[12];                                                          \
    T h[4];                                                                     \
    int spin, row, col, color;                                                  \
    for (spin = 0; spin < 4; ++spin) {                                          \
        for (row = 0; row < 3; ++row) {                                         \
            T sum;                                                              \
            sum.re = 0; sum.im = 0;                                             \
            for (col = 0; col < 3; ++col) {                                     \
                int slot = dagger ? (col * 3 + row) : (row * 3 + col);          \
                const T *u = g9 + slot * g_stride + g_t;                        \
                const T *v = src + (spin * 3 + col) * src_stride + src_t;       \
                T e = *u;                                                       \
                T p;                                                            \
                if (dagger) e.im = -e.im;                                       \
                p.re = e.re * v->re - e.im * v->im;                             \
                p.im = e.re * v->im + e.im * v->re;                             \
                sum.re += p.re;                                                 \
                sum.im += p.im;                                                 \
            }                                                                   \
            transported[spin * 3 + row] = sum;                                  \
        }                                                                       \
    }                                                                           \
    for (color = 0; color < 3; ++color) {                                       \
        T v[4];                                                                 \
        for (spin = 0; spin < 4; ++spin) {                                      \
            v[spin] = transported[spin * 3 + color];                            \
        }                                                                       \
        GAMMA(dir, gamma_sign, v, h);                                           \
        for (spin = 0; spin < 4; ++spin) {                                      \
            out[(spin * 3 + color) * out_stride + out_t].re +=                  \
                hop_sign * h[spin].re;                                          \
            out[(spin * 3 + color) * out_stride + out_t].im +=                  \
                hop_sign * h[spin].im;                                          \
        }                                                                       \
    }                                                                           \
}

DEFINE_HOP_LDM_FUNC(hop_ldm_c128, qsw_c128, gamma_c128)
DEFINE_HOP_LDM_FUNC(hop_ldm_c64, qsw_c64, gamma_c64)

/* Reconstruct the third row of an SU(3) link from the first six entries in
 * LDM (CUDA-qcu get_u convention): 6/9 gauge bandwidth instead of 9/9. */
/* Reconstruct the third row of an SU(3) link from the first six entries in
 * LDM (CUDA-qcu get_u convention): 6/9 gauge bandwidth instead of 9/9.
 * Returns 1 when rows 0 and 1 are orthonormal to the working tolerance, so
 * the SU(3) reconstruction is exact.  For general (non-unitary) matrices the
 * caller reloads all 9 entries from the original gauge before hopping. */
#define DEFINE_GAUGE_RECON_LDM(NAME, T)                                        \
static int NAME(T *g, int stride)                                              \
{                                                                              \
    int i;                                                                     \
    int ok = 1;                                                                \
    const double tol = (sizeof(T) == sizeof(qsw_c64)) ? 1e-4 : 1e-10;          \
    for (i = 0; i < stride; ++i) {                                             \
        T u0 = g[0 * stride + i], u1 = g[1 * stride + i];                      \
        T u2 = g[2 * stride + i], u3 = g[3 * stride + i];                      \
        T u4 = g[4 * stride + i], u5 = g[5 * stride + i];                      \
        T c6, c7, c8;                                                          \
        double n0 = (double)u0.re * u0.re + (double)u0.im * u0.im +            \
                    (double)u1.re * u1.re + (double)u1.im * u1.im +            \
                    (double)u2.re * u2.re + (double)u2.im * u2.im;             \
        double n1 = (double)u3.re * u3.re + (double)u3.im * u3.im +            \
                    (double)u4.re * u4.re + (double)u4.im * u4.im +            \
                    (double)u5.re * u5.re + (double)u5.im * u5.im;             \
        double d_re = (double)u0.re * u3.re + (double)u0.im * u3.im +          \
                      (double)u1.re * u4.re + (double)u1.im * u4.im +          \
                      (double)u2.re * u5.re + (double)u2.im * u5.im;           \
        double d_im = (double)u0.re * u3.im - (double)u0.im * u3.re +          \
                      (double)u1.re * u4.im - (double)u1.im * u4.re +          \
                      (double)u2.re * u5.im - (double)u2.im * u5.re;           \
        if (fabs(n0 - 1.0) > tol || fabs(n1 - 1.0) > tol ||                    \
            d_re * d_re + d_im * d_im > tol * tol)                             \
            ok = 0;                                                            \
        c6.re = u1.re * u5.re - u1.im * u5.im;                                  \
        c6.im = u1.re * u5.im + u1.im * u5.re;                                  \
        {                                                                       \
            T p;                                                                \
            p.re = u2.re * u4.re - u2.im * u4.im;                               \
            p.im = u2.re * u4.im + u2.im * u4.re;                               \
            c6.re -= p.re; c6.im -= p.im;                                       \
        }                                                                       \
        c7.re = u2.re * u3.re - u2.im * u3.im;                                  \
        c7.im = u2.re * u3.im + u2.im * u3.re;                                  \
        {                                                                       \
            T p;                                                                \
            p.re = u0.re * u5.re - u0.im * u5.im;                               \
            p.im = u0.re * u5.im + u0.im * u5.re;                               \
            c7.re -= p.re; c7.im -= p.im;                                       \
        }                                                                       \
        c8.re = u0.re * u4.re - u0.im * u4.im;                                  \
        c8.im = u0.re * u4.im + u0.im * u4.re;                                  \
        {                                                                       \
            T p;                                                                \
            p.re = u1.re * u3.re - u1.im * u3.im;                               \
            p.im = u1.re * u3.im + u1.im * u3.re;                               \
            c8.re -= p.re; c8.im -= p.im;                                       \
        }                                                                       \
        g[6 * stride + i].re = c6.re; g[6 * stride + i].im = -c6.im;            \
        g[7 * stride + i].re = c7.re; g[7 * stride + i].im = -c7.im;            \
        g[8 * stride + i].re = c8.re; g[8 * stride + i].im = -c8.im;            \
    }                                                                          \
    return ok;                                                                 \
}

DEFINE_GAUGE_RECON_LDM(gauge_recon_ldm_c128, qsw_c128)
DEFINE_GAUGE_RECON_LDM(gauge_recon_ldm_c64, qsw_c64)

#define QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, baddr, HS, elem, RECON)          \
    do {                                                                       \
        if (!RECON((ldm_g), (Ht)) &&                                           \
            qsw_dma_rows_get((ldm_g), (baddr), 4 * (HS), 9, (Ht), (elem)) != 0) { \
            a->error = 1;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)


DEFINE_DSLASH_RUN(dslash_c128, qsw_c128, hop_c128)
DEFINE_DSLASH_RUN(dslash_c64, qsw_c64, hop_c64)

#define DEFINE_DSLASH_LDM_RUN(NAME, T, HOPLDM, RECON)                                  \
static void NAME(QswDslashArgs *a, int tid)                                     \
{                                                                               \
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];                   \
    const int Tdim = a->dims[3];                                                \
    const int Ht = Tdim / 2;                                                    \
    const int target = a->parity;                                               \
    const int source = 1 - target;                                              \
    const int gs_f = a->dagger ? -1 : 1;                                        \
    const int gs_b = -gs_f;                                                     \
    const int64_t HS = a->half_sites;                                           \
    const int elem = (int)sizeof(T);                                            \
    const int cap = QSW_LDM_BUF_BYTES / (12 * elem);                            \
    T *ldm_out = (T *)qsw_ldm_pool;                                             \
    T *ldm_src = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);                       \
    T *ldm_g = (T *)(qsw_ldm_pool + 2 * QSW_LDM_BUF_BYTES);                     \
    const T *in = (const T *)a->in;                                             \
    const T *gauge = (const T *)a->gauge;                                       \
    T *out = (T *)a->out;                                                       \
    int64_t nblk = (int64_t)X * Y * Z;                                          \
    int64_t blk;                                                                \
    if (Ht <= 0 || Ht > cap) { a->error = 2; return; }                          \
    for (blk = tid; blk < nblk; blk += 64) {                                    \
        int z = (int)(blk % Z);                                                 \
        int64_t rem = blk / Z;                                                  \
        int y = (int)(rem % Y);                                                 \
        int x = (int)(rem / Y);                                                 \
        int64_t base = ((int64_t)(x * Y + y) * Z + z) * Ht;                     \
        const char *in_b = (const char *)in;                                    \
        const char *g_b = (const char *)gauge;                                  \
        char *out_b = (char *)out;                                              \
        int b = ((x + y + z) & 1) ^ target;                                     \
        int i;                                                                  \
        for (i = 0; i < 12 * Ht; ++i) {                                         \
            ldm_out[i].re = 0; ldm_out[i].im = 0;                               \
        }                                                                       \
        /* direction x/y/z */                                                   \
        {                                                                       \
            int d;                                                              \
            for (d = 0; d < 3; ++d) {                                           \
                int nx = x, ny = y, nz = z, wrapped = 0;                        \
                int dim = (d == 0) ? X : (d == 1) ? Y : Z;                      \
                int cur = (d == 0) ? x : (d == 1) ? y : z;                      \
                if (cur + 1 < dim) {                                            \
                    if (d == 0) nx = x + 1; else if (d == 1) ny = y + 1; else nz = z + 1; \
                } else {                                                        \
                    wrapped = 1;                                                \
                    if (d == 0) nx = 0; else if (d == 1) ny = 0; else nz = 0;   \
                }                                                               \
                {                                                               \
                    int64_t nb = ((int64_t)(nx * Y + ny) * Z + nz) * Ht;        \
                    int sign = wrapped ? a->phase[d] : 1;                       \
                    int64_t g_off = ((int64_t)(target * 36 + d) * HS + base);   \
                    if (qsw_dma_rows_get(ldm_src, in_b + nb * elem, HS, 12, Ht, elem) != 0 || \
                        qsw_dma_rows_get(ldm_g, g_b + g_off * elem, 4 * HS, 6, Ht, elem) != 0) { \
                        a->error = 1; return;                                   \
                    }                                                           \
                    QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + g_off * elem, HS, elem, RECON);                                           \
                    for (i = 0; i < Ht; ++i)                                    \
                        HOPLDM(ldm_src, Ht, ldm_g, Ht, d, 0, gs_f, sign,        \
                               ldm_out, Ht, i, i, i);                           \
                }                                                               \
                {                                                               \
                    int cur2 = cur - 1;                                         \
                    wrapped = 0;                                                \
                    nx = x; ny = y; nz = z;                                     \
                    if (cur2 >= 0) {                                            \
                        if (d == 0) nx = cur2; else if (d == 1) ny = cur2; else nz = cur2; \
                    } else {                                                    \
                        wrapped = 1;                                            \
                        int nw = dim - 1;                                       \
                        if (d == 0) nx = nw; else if (d == 1) ny = nw; else nz = nw; \
                    }                                                           \
                    int64_t nb = ((int64_t)(nx * Y + ny) * Z + nz) * Ht;        \
                    int sign = wrapped ? a->phase[d] : 1;                       \
                    int64_t g_off = ((int64_t)(source * 36 + d) * HS + nb);     \
                    if (qsw_dma_rows_get(ldm_src, in_b + nb * elem, HS, 12, Ht, elem) != 0 || \
                        qsw_dma_rows_get(ldm_g, g_b + g_off * elem, 4 * HS, 6, Ht, elem) != 0) { \
                        a->error = 1; return;                                   \
                    }                                                           \
                    QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + g_off * elem, HS, elem, RECON);                                           \
                    for (i = 0; i < Ht; ++i)                                    \
                        HOPLDM(ldm_src, Ht, ldm_g, Ht, d, 1, gs_b, sign,        \
                               ldm_out, Ht, i, i, i);                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        /* direction t */                                                       \
        {                                                                       \
            int64_t gf = ((int64_t)(target * 36 + 3) * HS + base);              \
            int64_t gb = ((int64_t)(source * 36 + 3) * HS + base);              \
            if (qsw_dma_rows_get(ldm_src, in_b + base * elem, HS, 12, Ht, elem) != 0 || \
                qsw_dma_rows_get(ldm_g, g_b + gf * elem, 4 * HS, 6, Ht, elem) != 0) { \
                a->error = 1; return;                                           \
            }                                                                   \
            QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + gf * elem, HS, elem, RECON);                                                   \
            for (i = 0; i < Ht; ++i) {                                          \
                int tf = i + b;                                                 \
                int sign = 1;                                                   \
                if (tf >= Ht) { tf -= Ht; sign = a->phase[3]; }                 \
                HOPLDM(ldm_src, Ht, ldm_g, Ht, 3, 0, gs_f, sign,                \
                       ldm_out, Ht, tf, i, i);                                  \
            }                                                                   \
            if (qsw_dma_rows_get(ldm_g, g_b + gb * elem, 4 * HS, 6, Ht, elem) != 0) { \
                a->error = 1; return;                                           \
            }                                                                   \
            QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + gb * elem, HS, elem, RECON);                                                   \
            for (i = 0; i < Ht; ++i) {                                          \
                int tb = i - (1 - b);                                           \
                int sign = 1;                                                   \
                if (tb < 0) { tb += Ht; sign = a->phase[3]; }                   \
                HOPLDM(ldm_src, Ht, ldm_g, Ht, 3, 1, gs_b, sign,                \
                       ldm_out, Ht, tb, tb, i);                                 \
            }                                                                   \
        }                                                                       \
        if (qsw_dma_rows_put(out_b + base * elem, ldm_out, HS, 12, Ht, elem) != 0) { \
            a->error = 1; return;                                               \
        }                                                                       \
    }                                                                           \
}

DEFINE_DSLASH_LDM_RUN(dslash_ldm_c128, qsw_c128, hop_ldm_c128, gauge_recon_ldm_c128)
DEFINE_DSLASH_LDM_RUN(dslash_ldm_c64, qsw_c64, hop_ldm_c64, gauge_recon_ldm_c64)

/* Compiled in qsw_hop_span.c: keeps the huge slave translation unit free of
 * the swgcc 7.1 macro-generated-inline symbol corruption bug. */
extern void qsw_hsp128(
    const qsw_c128 *restrict src, int sstride,
    const qsw_c128 *restrict g9, int gstride,
    int dir, int dagger, int gamma_sign, int hop_sign,
    qsw_c128 *restrict out, int ostride,
    int sbase, int gbase, int obase, int count);
extern void qsw_hsp64(
    const qsw_c64 *restrict src, int sstride,
    const qsw_c64 *restrict g9, int gstride,
    int dir, int dagger, int gamma_sign, int hop_sign,
    qsw_c64 *restrict out, int ostride,
    int sbase, int gbase, int obase, int count);

#define DSLASH_TILED_NAME dslash_ldm_tiled_c128
#define DSLASH_TILE_T qsw_c128
#define DSLASH_TILE_HOP hop_ldm_c128
#define DSLASH_TILE_HOP_SPAN qsw_hsp128
#define DSLASH_TILE_RECON gauge_recon_ldm_c128
#include "qsw_dslash_ldm_tiled.h"
#undef DSLASH_TILED_NAME
#undef DSLASH_TILE_T
#undef DSLASH_TILE_HOP
#undef DSLASH_TILE_HOP_SPAN
#undef DSLASH_TILE_RECON

#define DSLASH_TILED_NAME dslash_ldm_tiled_c64
#define DSLASH_TILE_T qsw_c64
#define DSLASH_TILE_HOP hop_ldm_c64
#define DSLASH_TILE_HOP_SPAN qsw_hsp64
#define DSLASH_TILE_RECON gauge_recon_ldm_c64
#include "qsw_dslash_ldm_tiled.h"
#undef DSLASH_TILED_NAME
#undef DSLASH_TILE_T
#undef DSLASH_TILE_HOP
#undef DSLASH_TILE_HOP_SPAN
#undef DSLASH_TILE_RECON

/* Multi-rank phase-2 LDM compute kernel: same site-block tiling as the
 * single-rank path, with SW-MPI halo face buffers consumed on rank boundaries
 * and local rank-to-rank contract preserved. */
#define DEFINE_DSLASH_LDM_MR_RUN(NAME, T, HOPLDM, RECON)                        \
static void NAME(QswDslashArgs *a, int tid)                                     \
{                                                                               \
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];                   \
    const int Tdim = a->dims[3];                                                \
    const int Ht = Tdim / 2;                                                    \
    const int target = a->parity;                                               \
    const int source = 1 - target;                                              \
    const int gs_f = a->dagger ? -1 : 1;                                        \
    const int gs_b = -gs_f;                                                     \
    const int64_t HS = a->half_sites;                                           \
    const int elem = (int)sizeof(T);                                            \
    const int cap = QSW_LDM_BUF_BYTES / (12 * elem);                            \
    const int Gx = a->grid[0], Gy = a->grid[1];                                 \
    const int Gz = a->grid[2], Gt = a->grid[3];                                 \
    const int64_t face_sites[4] = {                                             \
        (int64_t)Y * Z * Ht, (int64_t)X * Z * Ht,                               \
        (int64_t)X * Y * Ht, (int64_t)X * Y * Z                                 \
    };                                                                          \
    const int hp_fwd[4] = {                                                     \
        (Gx > 1 && a->coord[0] == Gx - 1) ? a->phase[0] : 1,                    \
        (Gy > 1 && a->coord[1] == Gy - 1) ? a->phase[1] : 1,                    \
        (Gz > 1 && a->coord[2] == Gz - 1) ? a->phase[2] : 1,                    \
        (Gt > 1 && a->coord[3] == Gt - 1) ? a->phase[3] : 1                     \
    };                                                                          \
    T *ldm_out = (T *)qsw_ldm_pool;                                             \
    T *ldm_src = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);                       \
    T *ldm_g = (T *)(qsw_ldm_pool + 2 * QSW_LDM_BUF_BYTES);                     \
    const T *in = (const T *)a->in;                                             \
    const T *gauge = (const T *)a->gauge;                                       \
    T *out = (T *)a->out;                                                       \
    const char *in_b = (const char *)in;                                        \
    const char *g_b = (const char *)gauge;                                      \
    char *out_b = (char *)out;                                                  \
    int64_t nblk = (int64_t)X * Y * Z;                                          \
    int64_t blk;                                                                \
    if (Ht <= 0 || Ht > cap) { a->error = 2; return; }                          \
    for (blk = tid; blk < nblk; blk += 64) {                                    \
        int z = (int)(blk % Z);                                                 \
        int64_t rem = blk / Z;                                                  \
        int y = (int)(rem % Y);                                                 \
        int x = (int)(rem / Y);                                                 \
        int64_t base = ((int64_t)(x * Y + y) * Z + z) * Ht;                     \
        int b = ((x + y + z) & 1) ^ target;                                     \
        int i;                                                                  \
        for (i = 0; i < 12 * Ht; ++i) {                                         \
            ldm_out[i].re = 0; ldm_out[i].im = 0;                               \
        }                                                                       \
        /* spatial directions */                                                \
        {                                                                       \
            int d;                                                              \
            for (d = 0; d < 3; ++d) {                                           \
                const int dim = (d == 0) ? X : (d == 1) ? Y : Z;                \
                const int cur = (d == 0) ? x : (d == 1) ? y : z;                \
                const int gdim = (d == 0) ? Gx : (d == 1) ? Gy : Gz;            \
                int nx = x, ny = y, nz = z;                                     \
                if (cur + 1 < dim) {                                            \
                    if (d == 0) nx = x + 1; else if (d == 1) ny = y + 1; else nz = z + 1; \
                    int64_t nb = ((int64_t)(nx * Y + ny) * Z + nz) * Ht;        \
                    int64_t go = ((int64_t)(target * 36 + d) * HS + base);      \
                    if (qsw_dma_rows_get(ldm_src, in_b + nb * elem, HS, 12, Ht, elem) != 0 || \
                        qsw_dma_rows_get(ldm_g, g_b + go * elem, 4 * HS, 6, Ht, elem) != 0) { \
                        a->error = 1; return;                                   \
                    }                                                           \
                    QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + go * elem, HS, elem, RECON);                                           \
                    for (i = 0; i < Ht; ++i)                                    \
                        HOPLDM(ldm_src, Ht, ldm_g, Ht, d, 0, gs_f, 1,           \
                               ldm_out, Ht, i, i, i);                           \
                } else if (gdim == 1) {                                         \
                    if (d == 0) nx = 0; else if (d == 1) ny = 0; else nz = 0;   \
                    int64_t nb = ((int64_t)(nx * Y + ny) * Z + nz) * Ht;        \
                    int64_t go = ((int64_t)(target * 36 + d) * HS + base);      \
                    if (qsw_dma_rows_get(ldm_src, in_b + nb * elem, HS, 12, Ht, elem) != 0 || \
                        qsw_dma_rows_get(ldm_g, g_b + go * elem, 4 * HS, 6, Ht, elem) != 0) { \
                        a->error = 1; return;                                   \
                    }                                                           \
                    QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + go * elem, HS, elem, RECON);                                           \
                    for (i = 0; i < Ht; ++i)                                    \
                        HOPLDM(ldm_src, Ht, ldm_g, Ht, d, 0, gs_f, a->phase[d], \
                               ldm_out, Ht, i, i, i);                           \
                } else {                                                        \
                    int64_t fbase;                                              \
                    const char *face_b = (const char *)a->recv_fwd[d];          \
                    if (d == 0) fbase = ((int64_t)y * Z + z) * Ht;              \
                    else if (d == 1) fbase = ((int64_t)x * Z + z) * Ht;         \
                    else fbase = ((int64_t)x * Y + y) * Ht;                     \
                    int64_t go = ((int64_t)(target * 36 + d) * HS + base);      \
                    if (qsw_dma_rows_get(ldm_src, face_b + fbase * elem,        \
                                         face_sites[d], 12, Ht, elem) != 0 ||   \
                        qsw_dma_rows_get(ldm_g, g_b + go * elem, 4 * HS, 6, Ht, elem) != 0) { \
                        a->error = 1; return;                                   \
                    }                                                           \
                    QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + go * elem, HS, elem, RECON);                                           \
                    for (i = 0; i < Ht; ++i)                                    \
                        HOPLDM(ldm_src, Ht, ldm_g, Ht, d, 0, gs_f, hp_fwd[d],   \
                               ldm_out, Ht, i, i, i);                           \
                }                                                               \
                nx = x; ny = y; nz = z;                                         \
                if (cur > 0) {                                                  \
                    if (d == 0) nx = x - 1; else if (d == 1) ny = y - 1; else nz = z - 1; \
                    int64_t nb = ((int64_t)(nx * Y + ny) * Z + nz) * Ht;        \
                    int64_t go = ((int64_t)(source * 36 + d) * HS + nb);        \
                    if (qsw_dma_rows_get(ldm_src, in_b + nb * elem, HS, 12, Ht, elem) != 0 || \
                        qsw_dma_rows_get(ldm_g, g_b + go * elem, 4 * HS, 6, Ht, elem) != 0) { \
                        a->error = 1; return;                                   \
                    }                                                           \
                    QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + go * elem, HS, elem, RECON);                                           \
                    for (i = 0; i < Ht; ++i)                                    \
                        HOPLDM(ldm_src, Ht, ldm_g, Ht, d, 1, gs_b, 1,           \
                               ldm_out, Ht, i, i, i);                           \
                } else if (gdim == 1) {                                         \
                    int nw = dim - 1;                                           \
                    if (d == 0) nx = nw; else if (d == 1) ny = nw; else nz = nw; \
                    int64_t nb = ((int64_t)(nx * Y + ny) * Z + nz) * Ht;        \
                    int64_t go = ((int64_t)(source * 36 + d) * HS + nb);        \
                    if (qsw_dma_rows_get(ldm_src, in_b + nb * elem, HS, 12, Ht, elem) != 0 || \
                        qsw_dma_rows_get(ldm_g, g_b + go * elem, 4 * HS, 6, Ht, elem) != 0) { \
                        a->error = 1; return;                                   \
                    }                                                           \
                    QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + go * elem, HS, elem, RECON);                                           \
                    for (i = 0; i < Ht; ++i)                                    \
                        HOPLDM(ldm_src, Ht, ldm_g, Ht, d, 1, gs_b, a->phase[d], \
                               ldm_out, Ht, i, i, i);                           \
                } else {                                                        \
                    int64_t fbase;                                              \
                    const char *face_b = (const char *)a->recv_bwd[d];          \
                    int comp, t2;                                               \
                    if (d == 0) fbase = ((int64_t)y * Z + z) * Ht;              \
                    else if (d == 1) fbase = ((int64_t)x * Z + z) * Ht;         \
                    else fbase = ((int64_t)x * Y + y) * Ht;                     \
                    if (qsw_dma_rows_get(ldm_src, face_b + fbase * elem,        \
                                         face_sites[d], 12, Ht, elem) != 0) {   \
                        a->error = 1; return;                                   \
                    }                                                           \
                    for (comp = 0; comp < 12; ++comp)                           \
                        for (t2 = 0; t2 < Ht; ++t2) {                           \
                            ldm_out[comp * Ht + t2].re += ldm_src[comp * Ht + t2].re; \
                            ldm_out[comp * Ht + t2].im += ldm_src[comp * Ht + t2].im; \
                        }                                                       \
                }                                                               \
            }                                                                   \
        }                                                                       \
        /* time direction */                                                    \
        {                                                                       \
            int64_t gof = ((int64_t)(target * 36 + 3) * HS + base);             \
            int64_t gob = ((int64_t)(source * 36 + 3) * HS + base);             \
            int64_t xyz = ((int64_t)x * Y + y) * Z + z;                         \
            if (qsw_dma_rows_get(ldm_src, in_b + base * elem, HS, 12, Ht, elem) != 0 || \
                qsw_dma_rows_get(ldm_g, g_b + gof * elem, 4 * HS, 6, Ht, elem) != 0) { \
                a->error = 1; return;                                           \
            }                                                                   \
            QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + gof * elem, HS, elem, RECON);                                                   \
            for (i = 0; i < Ht; ++i) {                                          \
                int tf = i + b;                                                 \
                if (tf < Ht) {                                                  \
                    HOPLDM(ldm_src, Ht, ldm_g, Ht, 3, 0, gs_f, 1,               \
                           ldm_out, Ht, tf, i, i);                              \
                } else if (Gt == 1) {                                           \
                    tf -= Ht;                                                   \
                    HOPLDM(ldm_src, Ht, ldm_g, Ht, 3, 0, gs_f, a->phase[3],     \
                           ldm_out, Ht, tf, i, i);                              \
                }                                                               \
            }                                                                   \
            if (Gt > 1 && b == 1) {                                             \
                T src_face[12];                                                 \
                const T *rf = (const T *)a->recv_fwd[3];                        \
                for (i = 0; i < 12; ++i)                                        \
                    src_face[i] = rf[(int64_t)i * face_sites[3] + xyz];         \
                HOPLDM(src_face, 1, ldm_g, Ht, 3, 0, gs_f, hp_fwd[3],           \
                       ldm_out, Ht, 0, Ht - 1, Ht - 1);                         \
            }                                                                   \
            if (qsw_dma_rows_get(ldm_g, g_b + gob * elem, 4 * HS, 6, Ht, elem) != 0) { \
                a->error = 1; return;                                           \
            }                                                                   \
            QSW_GAUGE_RECON_OR_GENERAL(ldm_g, Ht, g_b + gob * elem, HS, elem, RECON);                                                   \
            for (i = 0; i < Ht; ++i) {                                          \
                int tb = i - (1 - b);                                           \
                if (tb >= 0) {                                                  \
                    HOPLDM(ldm_src, Ht, ldm_g, Ht, 3, 1, gs_b, 1,               \
                           ldm_out, Ht, tb, tb, i);                             \
                } else if (Gt == 1) {                                           \
                    tb += Ht;                                                   \
                    HOPLDM(ldm_src, Ht, ldm_g, Ht, 3, 1, gs_b, a->phase[3],     \
                           ldm_out, Ht, tb, tb, i);                             \
                }                                                               \
            }                                                                   \
            if (Gt > 1 && b == 0) {                                             \
                const T *rb = (const T *)a->recv_bwd[3];                        \
                for (i = 0; i < 12; ++i) {                                      \
                    ldm_out[i * Ht].re += rb[(int64_t)i * face_sites[3] + xyz].re; \
                    ldm_out[i * Ht].im += rb[(int64_t)i * face_sites[3] + xyz].im; \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (qsw_dma_rows_put(out_b + base * elem, ldm_out, HS, 12, Ht, elem) != 0) { \
            a->error = 1; return;                                               \
        }                                                                       \
    }                                                                           \
}

DEFINE_DSLASH_LDM_MR_RUN(dslash_ldm_mr_c128, qsw_c128, hop_ldm_c128,
                         gauge_recon_ldm_c128)
DEFINE_DSLASH_LDM_MR_RUN(dslash_ldm_mr_c64, qsw_c64, hop_ldm_c64,
                         gauge_recon_ldm_c64)

#define DSLASH_TILED_NAME dslash_ldm_tiled_mr_c128
#define DSLASH_TILE_T qsw_c128
#define DSLASH_TILE_HOP hop_ldm_c128
#define DSLASH_TILE_HOP_SPAN qsw_hsp128
#define DSLASH_TILE_RECON gauge_recon_ldm_c128
#include "qsw_dslash_ldm_tiled_mr.h"
#undef DSLASH_TILED_NAME
#undef DSLASH_TILE_T
#undef DSLASH_TILE_HOP
#undef DSLASH_TILE_HOP_SPAN
#undef DSLASH_TILE_RECON

#define DSLASH_TILED_NAME dslash_ldm_tiled_mr_c64
#define DSLASH_TILE_T qsw_c64
#define DSLASH_TILE_HOP hop_ldm_c64
#define DSLASH_TILE_HOP_SPAN qsw_hsp64
#define DSLASH_TILE_RECON gauge_recon_ldm_c64
#include "qsw_dslash_ldm_tiled_mr.h"
#undef DSLASH_TILED_NAME
#undef DSLASH_TILE_T
#undef DSLASH_TILE_HOP
#undef DSLASH_TILE_HOP_SPAN
#undef DSLASH_TILE_RECON

#include "qsw_dslash_batch_ldm.h"
#include "qsw_dslash_batch_ldm_c128.h"




/* Element-wise vector updates.  All arithmetic promoting to double keeps the
 * scalar coefficients and intermediate products accurate for both dtypes. */
#define DEFINE_VEC_RUN(NAME, T)                                                 \
static void NAME(const QswVecArgs *v, int64_t start, int64_t end)               \
{                                                                               \
    const T *a = (const T *)v->a;                                               \
    const T *b = (const T *)v->b;                                               \
    const T *c = (const T *)v->c;                                               \
    T *out = (T *)v->out;                                                       \
    const int elem = (int)sizeof(T);                                            \
    const int maxe = QSW_LDM_BUF_BYTES / elem;                                  \
    T *la = (T *)qsw_ldm_pool;                                                  \
    T *lb = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);                            \
    T *lc = (T *)(qsw_ldm_pool + 2 * QSW_LDM_BUF_BYTES);                        \
    typedef double real_t;                                        \
    const real_t ar = (real_t)v->alpha_re, ai = (real_t)v->alpha_im;            \
    const real_t orr = (real_t)v->omega_re, oi = (real_t)v->omega_im;           \
    const real_t br = (real_t)v->beta_re, bi = (real_t)v->beta_im;              \
    int64_t pos;                                                                \
    for (pos = start; pos < end; pos += maxe) {                                 \
        int n = (end - pos < maxe) ? (int)(end - pos) : maxe;                   \
        int i;                                                                  \
        switch (v->mode) {                                                      \
            case 0:                                                             \
                for (i = 0; i < n; ++i) { la[i].re = 0; la[i].im = 0; }         \
                (void)qsw_dma_contig_put(out + pos, la, n * elem);                    \
                break;                                                          \
            case 1:                                                             \
                (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);            \
                (void)qsw_dma_contig_put(out + pos, la, n * elem);                    \
                break;                                                          \
            case 2:                                                             \
                (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);            \
                (void)qsw_dma_contig_get(lb, (void *)(b + pos), n * elem);            \
                for (i = 0; i < n; ++i) {                                       \
                    real_t xr = la[i].re, xi = la[i].im;                        \
                    real_t yr = lb[i].re, yi = lb[i].im;                        \
                    la[i].re = (xr + (ar * yr - ai * yi));                   \
                    la[i].im = (xi + (ar * yi + ai * yr));                   \
                }                                                               \
                (void)qsw_dma_contig_put(out + pos, la, n * elem);                    \
                break;                                                          \
            case 3:                                                             \
                (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);            \
                (void)qsw_dma_contig_get(lb, (void *)(b + pos), n * elem);            \
                (void)qsw_dma_contig_get(lc, (void *)(c + pos), n * elem);            \
                for (i = 0; i < n; ++i) {                                       \
                    real_t xr = la[i].re, xi = la[i].im;                        \
                    real_t yr = lb[i].re, yi = lb[i].im;                        \
                    real_t zr = lc[i].re, zi = lc[i].im;                        \
                    la[i].re = (xr + (ar * yr - ai * yi) +                   \
                                   (orr * zr - oi * zi));                       \
                    la[i].im = (xi + (ar * yi + ai * yr) +                   \
                                   (orr * zi + oi * zr));                       \
                }                                                               \
                (void)qsw_dma_contig_put(out + pos, la, n * elem);                    \
                break;                                                          \
            case 4:                                                             \
                (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);            \
                (void)qsw_dma_contig_get(lb, (void *)(b + pos), n * elem);            \
                (void)qsw_dma_contig_get(lc, (void *)(c + pos), n * elem);            \
                for (i = 0; i < n; ++i) {                                       \
                    real_t xr = la[i].re, xi = la[i].im;                        \
                    real_t yr = lb[i].re, yi = lb[i].im;                        \
                    real_t zr = lc[i].re, zi = lc[i].im;                        \
                    real_t dr = yr - (orr * zr - oi * zi);                      \
                    real_t di = yi - (orr * zi + oi * zr);                      \
                    la[i].re = (xr + (br * dr - bi * di));                   \
                    la[i].im = (xi + (br * di + bi * dr));                   \
                }                                                               \
                (void)qsw_dma_contig_put(out + pos, la, n * elem);                    \
                break;                                                          \
            case 5:                                                             \
                (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);            \
                for (i = 0; i < n; ++i) {                                       \
                    real_t xr = la[i].re, xi = la[i].im;                        \
                    la[i].re = (ar * xr - ai * xi);                             \
                    la[i].im = (ar * xi + ai * xr);                             \
                }                                                               \
                (void)qsw_dma_contig_put(out + pos, la, n * elem);                    \
                break;                                                          \
            default:                                                            \
                break;                                                          \
        }                                                                       \
    }                                                                           \
}

DEFINE_VEC_RUN(vec_run_c128, qsw_c128)
DEFINE_VEC_RUN(vec_run_c64, qsw_c64)

#define DEFINE_DOT_RUN(NAME, T)                                                 \
static void NAME(const void *ap, const void *bp, int64_t start, int64_t end,    \
                 qsw_acc *out)                                                  \
{                                                                               \
    const T *a = (const T *)ap;                                                 \
    const T *b = (const T *)bp;                                                 \
    const int elem = (int)sizeof(T);                                            \
    const int maxe = QSW_LDM_BUF_BYTES / elem;                                  \
    T *la = (T *)qsw_ldm_pool;                                                  \
    T *lb = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);                            \
    double sr = 0.0, si = 0.0;                                                  \
    int64_t pos;                                                                \
    for (pos = start; pos < end; pos += maxe) {                                 \
        int n = (end - pos < maxe) ? (int)(end - pos) : maxe;                   \
        int i;                                                                  \
        (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);                    \
        (void)qsw_dma_contig_get(lb, (void *)(b + pos), n * elem);                    \
        for (i = 0; i < n; ++i) {                                               \
            double ar = la[i].re, ai = la[i].im;                                \
            double br = lb[i].re, bi = lb[i].im;                                \
            sr += ar * br + ai * bi;                                            \
            si += ar * bi - ai * br;                                            \
        }                                                                       \
    }                                                                           \
    out->re = sr;                                                               \
    out->im = si;                                                               \
}

DEFINE_DOT_RUN(dot_run_c128, qsw_c128)
DEFINE_DOT_RUN(dot_run_c64, qsw_c64)

#define DEFINE_VEC2_DOT_RUN(NAME, T)                                           \
static void NAME(const QswVec2DotArgs *v, int64_t start, int64_t end,          \
                 qsw_acc *out)                                                 \
{                                                                              \
    const T *a = (const T *)v->a;                                              \
    const T *b = (const T *)v->b;                                              \
    T *o = (T *)v->out;                                                        \
    const int elem = (int)sizeof(T);                                           \
    const int maxe = QSW_LDM_BUF_BYTES / elem;                                 \
    T *la = (T *)qsw_ldm_pool;                                                 \
    T *lb = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);                           \
    typedef double real_t;                                       \
    const real_t ar = (real_t)v->alpha_re, ai = (real_t)v->alpha_im;           \
    double sr = 0.0, si = 0.0;                                                 \
    int64_t pos;                                                               \
    for (pos = start; pos < end; pos += maxe) {                                \
        int n = (end - pos < maxe) ? (int)(end - pos) : maxe;                  \
        int i;                                                                 \
        (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);                   \
        (void)qsw_dma_contig_get(lb, (void *)(b + pos), n * elem);                   \
        for (i = 0; i < n; ++i) {                                              \
            real_t xr = la[i].re, xi = la[i].im;                               \
            real_t yr = lb[i].re, yi = lb[i].im;                               \
            real_t rr = xr + (ar * yr - ai * yi);                              \
            real_t ri = xi + (ar * yi + ai * yr);                              \
            la[i].re = rr;                                                     \
            la[i].im = ri;                                                     \
            sr += (double)rr * (double)rr + (double)ri * (double)ri;           \
        }                                                                      \
        (void)qsw_dma_contig_put(o + pos, la, n * elem);                             \
    }                                                                          \
    out->re = sr;                                                              \
    out->im = si;                                                              \
}

DEFINE_VEC2_DOT_RUN(vec2_dot_run_c128, qsw_c128)
DEFINE_VEC2_DOT_RUN(vec2_dot_run_c64, qsw_c64)

#define DEFINE_DOT2_RUN(NAME, T)                                               \
static void NAME(const QswDot2Args *d, int64_t start, int64_t end,             \
                 qsw_acc *ab, qsw_acc *aa)                                     \
{                                                                              \
    const T *a = (const T *)d->a;                                              \
    const T *b = (const T *)d->b;                                              \
    const int elem = (int)sizeof(T);                                           \
    const int maxe = QSW_LDM_BUF_BYTES / elem;                                 \
    T *la = (T *)qsw_ldm_pool;                                                 \
    T *lb = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);                           \
    double abr = 0.0, abi = 0.0, aar = 0.0;                                    \
    int64_t pos;                                                               \
    for (pos = start; pos < end; pos += maxe) {                                \
        int n = (end - pos < maxe) ? (int)(end - pos) : maxe;                  \
        int i;                                                                 \
        (void)qsw_dma_contig_get(la, (void *)(a + pos), n * elem);                   \
        (void)qsw_dma_contig_get(lb, (void *)(b + pos), n * elem);                   \
        for (i = 0; i < n; ++i) {                                              \
            double xr = la[i].re, xi = la[i].im;                               \
            double yr = lb[i].re, yi = lb[i].im;                               \
            abr += xr * yr + xi * yi;                                          \
            abi += xr * yi - xi * yr;                                          \
            aar += xr * xr + xi * xi;                                          \
        }                                                                      \
    }                                                                          \
    ab->re = abr; ab->im = abi;                                                \
    aa->re = aar; aa->im = 0.0;                                                \
}

DEFINE_DOT2_RUN(dot2_run_c128, qsw_c128)
DEFINE_DOT2_RUN(dot2_run_c64, qsw_c64)

/* ------------------------- 3D colour Laplacian -------------------------- */
#define DEFINE_LAP_RUN(NAME, T)                                                 \
static void NAME(QswLaplacianArgs *a, int tid)                            \
{                                                                               \
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];                   \
    const int64_t V = a->sites;                                                 \
    const int Gx = a->grid[0], Gy = a->grid[1], Gz = a->grid[2];                 \
    const int any_grid = (Gx > 1) || (Gy > 1) || (Gz > 1);                      \
    const int do_send = (a->halo_phase != 2) && any_grid;                       \
    const int do_compute = (a->halo_phase != 1);                                \
    const int64_t face_sites[3] = {(int64_t)Y * Z, (int64_t)X * Z,              \
                                   (int64_t)X * Y};                             \
    const T *in = (const T *)a->in;                                             \
    const T *gauge = (const T *)a->gauge;                                       \
    T *out = (T *)a->out;                                                       \
    T *send_fwd[3]; T *send_bwd[3];                                             \
    const T *recv_fwd[3]; const T *recv_bwd[3];                                 \
    int64_t start = (V * tid) / 64;                                             \
    int64_t end = (V * (tid + 1)) / 64;                                         \
    int64_t site;                                                               \
    int d;                                                                      \
    for (d = 0; d < 3; ++d) {                                                   \
        send_fwd[d] = (T *)a->send_fwd[d];                                      \
        send_bwd[d] = (T *)a->send_bwd[d];                                      \
        recv_fwd[d] = (const T *)a->recv_fwd[d];                                \
        recv_bwd[d] = (const T *)a->recv_bwd[d];                                \
    }                                                                           \
    if (a->halo_phase == 0 && any_grid) { a->error = 2; return; }               \
    for (site = start; site < end; ++site) {                                    \
        int z = (int)(site % Z);                                                \
        int y = (int)((site / Z) % Y);                                          \
        int x = (int)(site / ((int64_t)Z * Y));                                 \
        int c0, c1;                                                             \
        int64_t idx;                                                            \
        if (do_send) {                                                          \
            if (Gx > 1 && x == 0) {                                             \
                idx = (int64_t)y * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) send_fwd[0][c0 * face_sites[0] + idx] = in[c0 * V + site]; \
            }                                                                   \
            if (Gy > 1 && y == 0) {                                             \
                idx = (int64_t)x * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) send_fwd[1][c0 * face_sites[1] + idx] = in[c0 * V + site]; \
            }                                                                   \
            if (Gz > 1 && z == 0) {                                             \
                idx = (int64_t)x * Y + y;                                       \
                for (c0 = 0; c0 < 3; ++c0) send_fwd[2][c0 * face_sites[2] + idx] = in[c0 * V + site]; \
            }                                                                   \
            if (Gx > 1 && x == X - 1) {                                         \
                idx = (int64_t)y * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c1 * 3 + c0) * 3 + 0) * V + site;        \
                        const T *v = in + (int64_t)c1 * V + site;               \
                        T e = *u; e.im = -e.im;                                 \
                        sum.re += e.re * v->re - e.im * v->im;                  \
                        sum.im += e.re * v->im + e.im * v->re;                  \
                    }                                                           \
                    send_bwd[0][c0 * face_sites[0] + idx] = sum;                \
                }                                                               \
            }                                                                   \
            if (Gy > 1 && y == Y - 1) {                                         \
                idx = (int64_t)x * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c1 * 3 + c0) * 3 + 1) * V + site;        \
                        const T *v = in + (int64_t)c1 * V + site;               \
                        T e = *u; e.im = -e.im;                                 \
                        sum.re += e.re * v->re - e.im * v->im;                  \
                        sum.im += e.re * v->im + e.im * v->re;                  \
                    }                                                           \
                    send_bwd[1][c0 * face_sites[1] + idx] = sum;                \
                }                                                               \
            }                                                                   \
            if (Gz > 1 && z == Z - 1) {                                         \
                idx = (int64_t)x * Y + y;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c1 * 3 + c0) * 3 + 2) * V + site;        \
                        const T *v = in + (int64_t)c1 * V + site;               \
                        T e = *u; e.im = -e.im;                                 \
                        sum.re += e.re * v->re - e.im * v->im;                  \
                        sum.im += e.re * v->im + e.im * v->re;                  \
                    }                                                           \
                    send_bwd[2][c0 * face_sites[2] + idx] = sum;                \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (!do_compute) continue;                                              \
        T result[3];                                                            \
        for (c0 = 0; c0 < 3; ++c0) {                                            \
            result[c0].re = 6.0 * in[c0 * V + site].re;                         \
            result[c0].im = 6.0 * in[c0 * V + site].im;                         \
        }                                                                       \
        /* x forward / backward */                                              \
        {                                                                       \
            int nx = x + 1;                                                     \
            if (nx < X || Gx == 1) {                                            \
                if (nx == X) nx = 0;                                            \
                int64_t ss = ((int64_t)nx * Y + y) * Z + z;                     \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c0 * 3 + c1) * 3 + 0) * V + site;        \
                        const T *v = in + (int64_t)c1 * V + ss;                 \
                        sum.re += u->re * v->re - u->im * v->im;                \
                        sum.im += u->re * v->im + u->im * v->re;                \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
            nx = x - 1;                                                         \
            if (nx >= 0 || Gx == 1) {                                           \
                if (nx < 0) nx = X - 1;                                         \
                int64_t ss = ((int64_t)nx * Y + y) * Z + z;                     \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c1 * 3 + c0) * 3 + 0) * V + ss;          \
                        const T *v = in + (int64_t)c1 * V + ss;                 \
                        T e = *u; e.im = -e.im;                                 \
                        sum.re += e.re * v->re - e.im * v->im;                  \
                        sum.im += e.re * v->im + e.im * v->re;                  \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        /* y forward / backward */                                              \
        {                                                                       \
            int ny = y + 1;                                                     \
            if (ny < Y || Gy == 1) {                                            \
                if (ny == Y) ny = 0;                                            \
                int64_t ss = ((int64_t)x * Y + ny) * Z + z;                     \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c0 * 3 + c1) * 3 + 1) * V + site;        \
                        const T *v = in + (int64_t)c1 * V + ss;                 \
                        sum.re += u->re * v->re - u->im * v->im;                \
                        sum.im += u->re * v->im + u->im * v->re;                \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
            ny = y - 1;                                                         \
            if (ny >= 0 || Gy == 1) {                                           \
                if (ny < 0) ny = Y - 1;                                         \
                int64_t ss = ((int64_t)x * Y + ny) * Z + z;                     \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c1 * 3 + c0) * 3 + 1) * V + ss;          \
                        const T *v = in + (int64_t)c1 * V + ss;                 \
                        T e = *u; e.im = -e.im;                                 \
                        sum.re += e.re * v->re - e.im * v->im;                  \
                        sum.im += e.re * v->im + e.im * v->re;                  \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        /* z forward / backward */                                              \
        {                                                                       \
            int nz = z + 1;                                                     \
            if (nz < Z || Gz == 1) {                                            \
                if (nz == Z) nz = 0;                                            \
                int64_t ss = ((int64_t)x * Y + y) * Z + nz;                     \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c0 * 3 + c1) * 3 + 2) * V + site;        \
                        const T *v = in + (int64_t)c1 * V + ss;                 \
                        sum.re += u->re * v->re - u->im * v->im;                \
                        sum.im += u->re * v->im + u->im * v->re;                \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
            nz = z - 1;                                                         \
            if (nz >= 0 || Gz == 1) {                                           \
                if (nz < 0) nz = Z - 1;                                         \
                int64_t ss = ((int64_t)x * Y + y) * Z + nz;                     \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c1 * 3 + c0) * 3 + 2) * V + ss;          \
                        const T *v = in + (int64_t)c1 * V + ss;                 \
                        T e = *u; e.im = -e.im;                                 \
                        sum.re += e.re * v->re - e.im * v->im;                  \
                        sum.im += e.re * v->im + e.im * v->re;                  \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        /* halo receives */                                                     \
        if (Gx > 1) {                                                           \
            if (x == 0) {                                                       \
                idx = (int64_t)y * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    const T *v = recv_bwd[0] + c0 * face_sites[0] + idx;        \
                    result[c0].re -= v->re; result[c0].im -= v->im;             \
                }                                                               \
            }                                                                   \
            if (x == X - 1) {                                                   \
                idx = (int64_t)y * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c0 * 3 + c1) * 3 + 0) * V + site;        \
                        const T *v = recv_fwd[0] + c1 * face_sites[0] + idx;    \
                        sum.re += u->re * v->re - u->im * v->im;                \
                        sum.im += u->re * v->im + u->im * v->re;                \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (Gy > 1) {                                                           \
            if (y == 0) {                                                       \
                idx = (int64_t)x * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    const T *v = recv_bwd[1] + c0 * face_sites[1] + idx;        \
                    result[c0].re -= v->re; result[c0].im -= v->im;             \
                }                                                               \
            }                                                                   \
            if (y == Y - 1) {                                                   \
                idx = (int64_t)x * Z + z;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c0 * 3 + c1) * 3 + 1) * V + site;        \
                        const T *v = recv_fwd[1] + c1 * face_sites[1] + idx;    \
                        sum.re += u->re * v->re - u->im * v->im;                \
                        sum.im += u->re * v->im + u->im * v->re;                \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (Gz > 1) {                                                           \
            if (z == 0) {                                                       \
                idx = (int64_t)x * Y + y;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    const T *v = recv_bwd[2] + c0 * face_sites[2] + idx;        \
                    result[c0].re -= v->re; result[c0].im -= v->im;             \
                }                                                               \
            }                                                                   \
            if (z == Z - 1) {                                                   \
                idx = (int64_t)x * Y + y;                                       \
                for (c0 = 0; c0 < 3; ++c0) {                                    \
                    T sum; sum.re = 0; sum.im = 0;                              \
                    for (c1 = 0; c1 < 3; ++c1) {                                \
                        const T *u = gauge +                                    \
                            (int64_t)((c0 * 3 + c1) * 3 + 2) * V + site;        \
                        const T *v = recv_fwd[2] + c1 * face_sites[2] + idx;    \
                        sum.re += u->re * v->re - u->im * v->im;                \
                        sum.im += u->re * v->im + u->im * v->re;                \
                    }                                                           \
                    result[c0].re -= sum.re; result[c0].im -= sum.im;           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        for (c0 = 0; c0 < 3; ++c0) out[c0 * V + site] = result[c0];             \
    }                                                                           \
}

DEFINE_LAP_RUN(laplacian_run_c128, qsw_c128)
DEFINE_LAP_RUN(laplacian_run_c64, qsw_c64)

/* LDM/DMA single-rank 3D Laplacian: process one (x,y) z-line per block. */
#define DEFINE_LAP_LDM_RUN(NAME, T)                                             \
static void NAME(QswLaplacianArgs *a, int tid)                                  \
{                                                                               \
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];                   \
    const int64_t V = a->sites;                                                 \
    const int elem = (int)sizeof(T);                                            \
    const int64_t maxz = QSW_LDM_BUF_BYTES / (9 * elem);                        \
    const T *in = (const T *)a->in;                                             \
    const T *gauge = (const T *)a->gauge;                                       \
    T *out = (T *)a->out;                                                       \
    T *ldm_out = (T *)qsw_ldm_pool;                                             \
    T *ldm_src = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);                       \
    T *ldm_g = (T *)(qsw_ldm_pool + 2 * QSW_LDM_BUF_BYTES);                     \
    int64_t nblk = (int64_t)X * Y;                                              \
    int64_t blk;                                                                \
    if (Z <= 0 || Z > maxz) { a->error = 2; return; }                           \
    for (blk = tid; blk < nblk; blk += 64) {                                    \
        int y = (int)(blk % Y);                                                 \
        int x = (int)(blk / Y);                                                 \
        int64_t base = ((int64_t)(x * Y + y)) * Z;                              \
        int k;                                                                  \
        if (qsw_dma_rows_get(ldm_src, (const char *)in + base * elem, V,        \
                             3, Z, elem) != 0) {                                \
            a->error = 1; return;                                               \
        }                                                                       \
        for (k = 0; k < 3 * Z; ++k) {                                           \
            ldm_out[k].re = 6.0 * ldm_src[k].re;                               \
            ldm_out[k].im = 6.0 * ldm_src[k].im;                               \
        }                                                                       \
        /* z direction: source and gauge are the same (x,y) line (cyclic). */   \
        if (qsw_dma_rows_get(ldm_g,                                            \
                             (const char *)gauge + (int64_t)(2 * V + base) * elem, \
                             3 * V, 9, Z, elem) != 0) {                         \
            a->error = 1; return;                                               \
        }                                                                       \
        for (k = 0; k < Z; ++k) {                                               \
            int zf = (k + 1 == Z) ? 0 : k + 1;                                  \
            int zb = (k == 0) ? Z - 1 : k - 1;                                  \
            int co, ci;                                                         \
            for (co = 0; co < 3; ++co) {                                        \
                double ar = 0.0, ai = 0.0, br = 0.0, bi = 0.0;                  \
                for (ci = 0; ci < 3; ++ci) {                                    \
                    int sl = co * 3 + ci;                                       \
                    int sd = ci * 3 + co;                                       \
                    const T *uf = &ldm_g[sl * Z + k];                           \
                    const T *sf = &ldm_src[ci * Z + zf];                        \
                    const T *ub = &ldm_g[sd * Z + zb];                          \
                    const T *sb = &ldm_src[ci * Z + zb];                        \
                    ar += uf->re * sf->re - uf->im * sf->im;                    \
                    ai += uf->re * sf->im + uf->im * sf->re;                    \
                    /* U^dag: conj(U[ci,co]) */                                 \
                    br += ub->re * sb->re + ub->im * sb->im;                    \
                    bi += ub->re * sb->im - ub->im * sb->re;                    \
                }                                                               \
                ldm_out[co * Z + k].re -= ar + br;                              \
                ldm_out[co * Z + k].im -= ai + bi;                              \
            }                                                                   \
        }                                                                       \
        /* x and y directions: neighbor lines at same z index. */               \
        {                                                                       \
            int d;                                                              \
            for (d = 0; d < 2; ++d) {                                           \
                int nx, ny;                                                     \
                int64_t nb, go;                                                 \
                /* forward */                                                   \
                if (d == 0) { nx = (x + 1 == X) ? 0 : x + 1; ny = y; }          \
                else { nx = x; ny = (y + 1 == Y) ? 0 : y + 1; }                 \
                nb = ((int64_t)(nx * Y + ny)) * Z;                              \
                go = (int64_t)d * V + base;                                     \
                if (qsw_dma_rows_get(ldm_src,                                   \
                                     (const char *)in + nb * elem, V, 3, Z, elem) != 0 || \
                    qsw_dma_rows_get(ldm_g, (const char *)gauge + go * elem,    \
                                     3 * V, 9, Z, elem) != 0) {                 \
                    a->error = 1; return;                                       \
                }                                                               \
                for (k = 0; k < Z; ++k) {                                       \
                    int co, ci;                                                 \
                    for (co = 0; co < 3; ++co) {                                \
                        double ar = 0.0, ai = 0.0;                              \
                        for (ci = 0; ci < 3; ++ci) {                            \
                            int sl = co * 3 + ci;                               \
                            const T *u = &ldm_g[sl * Z + k];                    \
                            const T *s = &ldm_src[ci * Z + k];                  \
                            ar += u->re * s->re - u->im * s->im;                \
                            ai += u->re * s->im + u->im * s->re;                \
                        }                                                       \
                        ldm_out[co * Z + k].re -= ar;                           \
                        ldm_out[co * Z + k].im -= ai;                           \
                    }                                                           \
                }                                                               \
                /* backward: neighbor gauge U_d(x-d)^dag */                     \
                if (d == 0) { nx = (x == 0) ? X - 1 : x - 1; ny = y; }          \
                else { nx = x; ny = (y == 0) ? Y - 1 : y - 1; }                 \
                nb = ((int64_t)(nx * Y + ny)) * Z;                              \
                go = (int64_t)d * V + nb;                                       \
                if (qsw_dma_rows_get(ldm_src,                                   \
                                     (const char *)in + nb * elem, V, 3, Z, elem) != 0 || \
                    qsw_dma_rows_get(ldm_g, (const char *)gauge + go * elem,    \
                                     3 * V, 9, Z, elem) != 0) {                 \
                    a->error = 1; return;                                       \
                }                                                               \
                for (k = 0; k < Z; ++k) {                                       \
                    int co, ci;                                                 \
                    for (co = 0; co < 3; ++co) {                                \
                        double ar = 0.0, ai = 0.0;                              \
                        for (ci = 0; ci < 3; ++ci) {                            \
                            int sd = ci * 3 + co;                               \
                            const T *u = &ldm_g[sd * Z + k];                    \
                            const T *s = &ldm_src[ci * Z + k];                  \
                            ar += u->re * s->re + u->im * s->im;                \
                            ai += u->re * s->im - u->im * s->re;                \
                        }                                                       \
                        ldm_out[co * Z + k].re -= ar;                           \
                        ldm_out[co * Z + k].im -= ai;                           \
                    }                                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (qsw_dma_rows_put((char *)out + base * elem, ldm_out, V, 3, Z, elem) != 0) { \
            a->error = 1; return;                                               \
        }                                                                       \
    }                                                                           \
}

DEFINE_LAP_LDM_RUN(laplacian_ldm_c128, qsw_c128)
DEFINE_LAP_LDM_RUN(laplacian_ldm_c64, qsw_c64)


#define DSLASH_TILED_NAME dslash_halo_phase1_c128
#define DSLASH_TILE_T qsw_c128
#define DSLASH_TILE_HOP hop_ldm_c128
#define DSLASH_TILE_HOP_SPAN qsw_hsp128
#define DSLASH_TILE_HOP_COMPACT hop_compact_c128
#define DSLASH_TILE_RECON gauge_recon_ldm_c128
#include "qsw_dslash_halo_phase1.h"
#undef DSLASH_TILED_NAME
#undef DSLASH_TILE_T
#undef DSLASH_TILE_HOP
#undef DSLASH_TILE_HOP_SPAN
#undef DSLASH_TILE_HOP_COMPACT
#undef DSLASH_TILE_RECON

#define DSLASH_TILED_NAME dslash_halo_phase1_c64
#define DSLASH_TILE_T qsw_c64
#define DSLASH_TILE_HOP hop_ldm_c64
#define DSLASH_TILE_HOP_SPAN qsw_hsp64
#define DSLASH_TILE_HOP_COMPACT hop_compact_c64
#define DSLASH_TILE_RECON gauge_recon_ldm_c64
#include "qsw_dslash_halo_phase1.h"
#undef DSLASH_TILED_NAME
#undef DSLASH_TILE_T
#undef DSLASH_TILE_HOP
#undef DSLASH_TILE_HOP_SPAN
#undef DSLASH_TILE_HOP_COMPACT
#undef DSLASH_TILE_RECON

void qsw_dslash_slave(void *argp)
{
    QswDslashArgs *a = (QswDslashArgs *)argp;
    int tid = (int)CRTS_tid;
    int ht, elem, cap, any_grid;
    if (a == 0 || a->half_sites <= 0) return;
    ht = a->dims[3] / 2;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    any_grid = (a->grid[0] > 1) || (a->grid[1] > 1) ||
               (a->grid[2] > 1) || (a->grid[3] > 1);
    if (a->simd_v8) {
        if (a->dtype == 2) {
            if (a->halo_phase == 1) dslash_v8_p1_c64(a, tid);
            else if (a->halo_phase == 0 || a->halo_phase == 2)
                dslash_v8_p2_c64(a, tid);
            else if (tid == 0) a->error = 2;
        } else if (tid == 0) {
            a->error = 2;
        }
        return;
    }
    if (a->simd_soa) {
        if (a->dtype == 2 && a->grid[1] == 1 && a->grid[2] == 1) {
            if (a->halo_phase == 1) dslash_soa_p1_c64(a, tid);
            else if (a->halo_phase == 0 || a->halo_phase == 2)
                dslash_soa_p2_c64(a, tid);
            else if (tid == 0) a->error = 2;
        } else if (tid == 0) {
            a->error = 2;
        }
        return;
    }
    if (a->n_rhs > 1) {
        if (a->dtype == 2) {
            if (a->halo_phase == 1) {
                dslash_halo_phase1_c64(a, tid);
            } else if (a->halo_phase == 0 || a->halo_phase == 2) {
                dslash_batch_p2_c64(a, tid);
            } else if (tid == 0) {
                a->error = 2;
            }
            return;
        }
        if (a->dtype == 3 &&
            (a->halo_phase == 0 || a->halo_phase == 2)) {
            dslash_batch_p2_c128(a, tid);
            return;
        }
    }
    cap = (elem > 0) ? (QSW_LDM_BUF_BYTES / (12 * elem)) : 0;
    if (a->halo_phase == 0 && !any_grid && ht > 0 && ht <= cap) {
        int max_tz, tz;
        if (elem <= 0) { a->error = 1; return; }
        max_tz = (QSW_LDM_BUF_BYTES / (12 * elem)) / ht;
        tz = (max_tz < a->dims[2]) ? max_tz : a->dims[2];
        while (tz > 1 && (a->dims[2] % tz) != 0) --tz;
        if (tz >= 2) {
            if (a->dtype == 3) dslash_ldm_tiled_c128(a, tid);
            else dslash_ldm_tiled_c64(a, tid);
            return;
        }
        if (a->dtype == 3) dslash_ldm_c128(a, tid);
        else dslash_ldm_c64(a, tid);
        return;
    }
    if (a->halo_phase == 1 && any_grid &&
        ht > 0 && ht <= cap) {
        if (a->dtype == 3) dslash_halo_phase1_c128(a, tid);
        else dslash_halo_phase1_c64(a, tid);
        return;
    }
    if (a->halo_phase == 2 && any_grid && ht > 0 && ht <= cap) {
        int max_tz, tz;
        if (elem <= 0) { a->error = 1; return; }
        max_tz = (QSW_LDM_BUF_BYTES / (12 * elem)) / ht;
        tz = (max_tz < a->dims[2]) ? max_tz : a->dims[2];
        while (tz > 1 && (a->dims[2] % tz) != 0) --tz;
        if (tz >= 2) {
            if (a->dtype == 3) dslash_ldm_tiled_mr_c128(a, tid);
            else dslash_ldm_tiled_mr_c64(a, tid);
            return;
        }
        if (a->dtype == 3) dslash_ldm_mr_c128(a, tid);
        else dslash_ldm_mr_c64(a, tid);
        return;
    }
    if (a->dtype == 3) {
        dslash_c128(a, tid);
    } else if (a->dtype == 2) {
        dslash_c64(a, tid);
    } else {
        a->error = 1;
    }
}

void qsw_vec_slave(void *argp)
{
    QswVecArgs *v = (QswVecArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    if (v == 0 || v->len <= 0) return;
    start = (v->len * tid) / 64;
    end = (v->len * (tid + 1)) / 64;
    if (start >= end) return;
    if (v->dtype == 3) {
        vec_run_c128(v, start, end);
    } else if (v->dtype == 2) {
        vec_run_c64(v, start, end);
    }
}

/* Fused MR update in a single spawn:
 *   x_out = x + alpha * r,   r_out = r - alpha * v.
 * Reuses the element-wise vec kernels for both updates on the same index
 * range; all callers pass non-aliasing x/r/v or in-place x_out=x, r_out=r. */
void qsw_mr_update_slave(void *argp)
{
    QswMrUpdateArgs *m = (QswMrUpdateArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    QswVecArgs one;
    if (m == 0 || m->len <= 0 || tid < 0 || tid >= 64) return;
    start = (m->len * tid) / 64;
    end = (m->len * (tid + 1)) / 64;
    if (start >= end) return;
    if (m->dtype != 2 && m->dtype != 3) return;
    memset(&one, 0, sizeof(one));
    one.dtype = m->dtype;
    one.mode = 2;
    one.len = m->len;
    one.a = m->x;
    one.b = m->r;
    one.out = m->x_out;
    one.alpha_re = m->alpha_re;
    one.alpha_im = m->alpha_im;
    if (m->dtype == 3) vec_run_c128(&one, start, end);
    else vec_run_c64(&one, start, end);
    one.a = m->r;
    one.b = m->v;
    one.out = m->r_out;
    one.alpha_re = -m->alpha_re;
    one.alpha_im = -m->alpha_im;
    if (m->dtype == 3) vec_run_c128(&one, start, end);
    else vec_run_c64(&one, start, end);
}

void qsw_dot_slave(void *argp)
{
    QswDotArgs *d = (QswDotArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    if (d == 0 || d->len <= 0 || d->partials == 0) return;
    start = (d->len * tid) / 64;
    end = (d->len * (tid + 1)) / 64;
    if (start >= end) {
        d->partials[tid].re = 0.0;
        d->partials[tid].im = 0.0;
        return;
    }
    if (d->dtype == 3) {
        dot_run_c128(d->a, d->b, start, end, &d->partials[tid]);
    } else if (d->dtype == 2) {
        dot_run_c64(d->a, d->b, start, end, &d->partials[tid]);
    } else {
        d->partials[tid].re = 0.0;
        d->partials[tid].im = 0.0;
    }
}

void qsw_vec2_dot_slave(void *argp)
{
    QswVec2DotArgs *v = (QswVec2DotArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    qsw_acc r;
    if (v == 0 || v->len <= 0 || v->partials == 0) return;
    start = (v->len * tid) / 64;
    end = (v->len * (tid + 1)) / 64;
    r.re = 0.0; r.im = 0.0;
    if (start < end) {
        if (v->dtype == 3) vec2_dot_run_c128(v, start, end, &r);
        else if (v->dtype == 2) vec2_dot_run_c64(v, start, end, &r);
    }
    v->partials[tid] = r;
}

void qsw_dot2_slave(void *argp)
{
    QswDot2Args *d = (QswDot2Args *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    qsw_acc ab, aa;
    if (d == 0 || d->len <= 0 || d->partials_ab == 0 || d->partials_aa == 0) return;
    start = (d->len * tid) / 64;
    end = (d->len * (tid + 1)) / 64;
    ab.re = 0.0; ab.im = 0.0; aa.re = 0.0; aa.im = 0.0;
    if (start < end) {
        if (d->dtype == 3) dot2_run_c128(d, start, end, &ab, &aa);
        else if (d->dtype == 2) dot2_run_c64(d, start, end, &ab, &aa);
    }
    d->partials_ab[tid] = ab;
    d->partials_aa[tid] = aa;
}


/* Multi-RHS element-wise vector update: RHS r lives at base + r*stride
 * elements; per-RHS scalars are carried in the args struct. */
void qsw_vec_batch_slave(void *argp)
{
    QswVecBatchArgs *v = (QswVecBatchArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    int r, elem;
    if (tid < 0 || tid >= 64 || v == 0 || v->len <= 0 ||
        v->n_rhs <= 0 || v->n_rhs > 16) return;
    start = (v->len * tid) / 64;
    end = (v->len * (tid + 1)) / 64;
    if (start >= end) return;
    elem = (v->dtype == 3) ? 16 : (v->dtype == 2) ? 8 : 0;
    if (elem == 0) return;
    for (r = 0; r < v->n_rhs; ++r) {
        QswVecArgs one;
        int64_t off = (int64_t)r * v->stride;
        memset(&one, 0, sizeof(one));
        one.dtype = v->dtype;
        one.mode = v->mode;
        one.len = v->len;
        one.a = v->a ? (const void *)((const char *)v->a + off * elem) : 0;
        one.b = v->b ? (const void *)((const char *)v->b + off * elem) : 0;
        one.c = v->c ? (const void *)((const char *)v->c + off * elem) : 0;
        one.out = v->out ? (void *)((char *)v->out + off * elem) : 0;
        one.alpha_re = v->alpha_re[r]; one.alpha_im = v->alpha_im[r];
        one.omega_re = v->omega_re[r]; one.omega_im = v->omega_im[r];
        one.beta_re = v->beta_re[r]; one.beta_im = v->beta_im[r];
        if (v->dtype == 3) vec_run_c128(&one, start, end);
        else vec_run_c64(&one, start, end);
    }
}

void qsw_dot_batch_slave(void *argp)
{
    QswDotBatchArgs *d = (QswDotBatchArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    int r, elem;
    if (tid < 0 || tid >= 64 || d == 0 || d->len <= 0 ||
        d->n_rhs <= 0 || d->n_rhs > 16 || d->partials == 0) return;
    start = (d->len * tid) / 64;
    end = (d->len * (tid + 1)) / 64;
    elem = (d->dtype == 3) ? 16 : (d->dtype == 2) ? 8 : 0;
    for (r = 0; r < d->n_rhs; ++r) {
        qsw_acc out;
        out.re = 0.0; out.im = 0.0;
        if (start < end && elem > 0) {
            const char *ap = (const char *)d->a +
                             (int64_t)r * d->stride_a * elem;
            const char *bp = (const char *)d->b +
                             (int64_t)r * d->stride_b * elem;
            if (d->dtype == 3) dot_run_c128(ap, bp, start, end, &out);
            else dot_run_c64(ap, bp, start, end, &out);
        }
        d->partials[(int64_t)r * 64 + tid] = out;
    }
}

void qsw_vec2_dot_batch_slave(void *argp)
{
    QswVec2DotBatchArgs *v = (QswVec2DotBatchArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    int r, elem;
    if (tid < 0 || tid >= 64 || v == 0 || v->len <= 0 ||
        v->n_rhs <= 0 || v->n_rhs > 16 || v->partials == 0) return;
    start = (v->len * tid) / 64;
    end = (v->len * (tid + 1)) / 64;
    elem = (v->dtype == 3) ? 16 : (v->dtype == 2) ? 8 : 0;
    for (r = 0; r < v->n_rhs; ++r) {
        qsw_acc out;
        out.re = 0.0; out.im = 0.0;
        if (start < end && elem > 0) {
            QswVec2DotArgs one;
            memset(&one, 0, sizeof(one));
            one.dtype = v->dtype;
            one.len = v->len;
            one.a = (const void *)((const char *)v->a +
                                   (int64_t)r * v->stride_a * elem);
            one.b = (const void *)((const char *)v->b +
                                   (int64_t)r * v->stride_b * elem);
            one.out = (void *)((char *)v->out +
                               (int64_t)r * v->stride_out * elem);
            one.alpha_re = v->alpha_re[r];
            one.alpha_im = v->alpha_im[r];
            if (v->dtype == 3) vec2_dot_run_c128(&one, start, end, &out);
            else vec2_dot_run_c64(&one, start, end, &out);
        }
        v->partials[(int64_t)r * 64 + tid] = out;
    }
}

void qsw_dot2_batch_slave(void *argp)
{
    QswDot2BatchArgs *d = (QswDot2BatchArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    int r, elem;
    if (tid < 0 || tid >= 64 || d == 0 || d->len <= 0 ||
        d->n_rhs <= 0 || d->n_rhs > 16 ||
        d->partials_ab == 0 || d->partials_aa == 0) return;
    start = (d->len * tid) / 64;
    end = (d->len * (tid + 1)) / 64;
    elem = (d->dtype == 3) ? 16 : (d->dtype == 2) ? 8 : 0;
    for (r = 0; r < d->n_rhs; ++r) {
        qsw_acc ab, aa;
        ab.re = 0.0; ab.im = 0.0; aa.re = 0.0; aa.im = 0.0;
        if (start < end && elem > 0) {
            QswDot2Args one;
            memset(&one, 0, sizeof(one));
            one.dtype = d->dtype;
            one.len = d->len;
            one.a = (const void *)((const char *)d->a +
                                   (int64_t)r * d->stride_a * elem);
            one.b = (const void *)((const char *)d->b +
                                   (int64_t)r * d->stride_b * elem);
            if (d->dtype == 3) dot2_run_c128(&one, start, end, &ab, &aa);
            else dot2_run_c64(&one, start, end, &ab, &aa);
        }
        d->partials_ab[(int64_t)r * 64 + tid] = ab;
        d->partials_aa[(int64_t)r * 64 + tid] = aa;
    }
}

void qsw_soa_vec_slave(void *argp)
{
    QswVecArgs *v = (QswVecArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64 || v == 0 || v->len <= 0) return;
    qsw_soa_vec_run(v, tid, v->len, v->dtype == 3 ? 16 : 8);
}
void qsw_soa_dot_slave(void *argp)
{
    QswDotArgs *d = (QswDotArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (d == 0 || d->len <= 0 || d->partials == 0) return;
    qsw_soa_dot_run(d, tid, d->len, d->dtype == 3 ? 16 : 8);
}
void qsw_soa_vec2_dot_slave(void *argp)
{
    QswVec2DotArgs *v = (QswVec2DotArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (v == 0 || v->len <= 0 || v->partials == 0) return;
    qsw_soa_vec2_dot_run(v, tid, v->len, v->dtype == 3 ? 16 : 8);
}
void qsw_soa_dot2_slave(void *argp)
{
    QswDot2Args *d = (QswDot2Args *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (d == 0 || d->len <= 0 || d->partials_ab == 0 ||
        d->partials_aa == 0) return;
    qsw_soa_dot2_run(d, tid, d->len, d->dtype == 3 ? 16 : 8);
}

void qsw_v8_vec_slave(void *argp)
{
    QswVecBatchArgs *v = (QswVecBatchArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64 || v == 0 || v->len <= 0) return;
    qsw_v8_vec_run(v, tid);
}
void qsw_v8_dot_slave(void *argp)
{
    QswDotBatchArgs *d = (QswDotBatchArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64 || d == 0 || d->len <= 0 || d->partials == 0) return;
    qsw_v8_dot_run(d, tid);
}
void qsw_v8_vec2_dot_slave(void *argp)
{
    QswVec2DotBatchArgs *v = (QswVec2DotBatchArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64 || v == 0 || v->len <= 0 || v->partials == 0) return;
    qsw_v8_vec2_dot_run(v, tid);
}
void qsw_v8_dot2_slave(void *argp)
{
    QswDot2BatchArgs *d = (QswDot2BatchArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64 || d == 0 || d->len <= 0 ||
        d->partials_ab == 0 || d->partials_aa == 0) return;
    qsw_v8_dot2_run(d, tid);
}

void qsw_v8_mr_update_slave(void *argp)
{
    QswV8MrArgs *m = (QswV8MrArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t len, start, end, pos;
    int maxe, i, r;
    size_t stride;
    float sar[8] __attribute__((aligned(32)));
    float sai[8] __attribute__((aligned(32)));
    floatv8 alr, ali;
    qsw_v8 *lx, *lr, *lv;
    const qsw_v8 *sx, *sr, *sv;
    qsw_v8 *ox, *or_;
    if (tid < 0 || tid >= 64 || m == 0 || m->len <= 0 ||
        m->x == 0 || m->r == 0 || m->v == 0 ||
        m->x_out == 0 || m->r_out == 0) return;
    len = m->len;
    start = (len * tid) / 64;
    end = (len * (tid + 1)) / 64;
    if (start >= end) return;
    maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (3 * 64));
    if (maxe < 1) return;
    stride = (size_t)maxe * 64u;
    for (r = 0; r < 8; ++r) {
        sar[r] = (float)m->alpha_re[r];
        sai[r] = (float)m->alpha_im[r];
    }
    simd_load(alr, sar);
    simd_load(ali, sai);
    lx = (qsw_v8 *)qsw_ldm_pool;
    lr = (qsw_v8 *)(qsw_ldm_pool + stride);
    lv = (qsw_v8 *)(qsw_ldm_pool + 2u * stride);
    sx = (const qsw_v8 *)m->x;
    sr = (const qsw_v8 *)m->r;
    sv = (const qsw_v8 *)m->v;
    ox = (qsw_v8 *)m->x_out;
    or_ = (qsw_v8 *)m->r_out;
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        if (qsw_dma_contig_get(lx, sx + pos, (int64_t)n * 64) != 0 ||
            qsw_dma_contig_get(lr, sr + pos, (int64_t)n * 64) != 0 ||
            qsw_dma_contig_get(lv, sv + pos, (int64_t)n * 64) != 0)
            return;
        for (i = 0; i < n; ++i) {
            qsw_v8c xv = qsw_v8c_load(&lx[i]);
            qsw_v8c rv = qsw_v8c_load(&lr[i]);
            qsw_v8c vv = qsw_v8c_load(&lv[i]);
            qsw_v8c tx, tv;
            tx.re = simd_vsubs(simd_vmuls(alr, rv.re),
                               simd_vmuls(ali, rv.im));
            tx.im = simd_vadds(simd_vmuls(alr, rv.im),
                               simd_vmuls(ali, rv.re));
            tv.re = simd_vsubs(simd_vmuls(alr, vv.re),
                               simd_vmuls(ali, vv.im));
            tv.im = simd_vadds(simd_vmuls(alr, vv.im),
                               simd_vmuls(ali, vv.re));
            xv.re = simd_vadds(xv.re, tx.re);
            xv.im = simd_vadds(xv.im, tx.im);
            rv.re = simd_vsubs(rv.re, tv.re);
            rv.im = simd_vsubs(rv.im, tv.im);
            qsw_v8c_store(&lx[i], xv);
            qsw_v8c_store(&lr[i], rv);
        }
        if (qsw_dma_contig_put(ox + pos, lx, (int64_t)n * 64) != 0 ||
            qsw_dma_contig_put(or_ + pos, lr, (int64_t)n * 64) != 0)
            return;
    }
}

void qsw_laplacian_slave(void *argp)
{
    QswLaplacianArgs *a = (QswLaplacianArgs *)argp;
    int tid = (int)CRTS_tid;
    int any_grid, elem, zcap;
    if (a == 0 || a->sites <= 0) return;
    any_grid = (a->grid[0] > 1) || (a->grid[1] > 1) || (a->grid[2] > 1);
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    zcap = (elem > 0) ? (QSW_LDM_BUF_BYTES / (9 * elem)) : 0;
    if (a->halo_phase == 0 && !any_grid && a->dims[2] > 0 &&
        a->dims[2] <= zcap) {
        if (a->dtype == 3) laplacian_ldm_c128(a, tid);
        else laplacian_ldm_c64(a, tid);
        return;
    }
    if (a->dtype == 3) {
        laplacian_run_c128(a, tid);
    } else if (a->dtype == 2) {
        laplacian_run_c64(a, tid);
    } else {
        a->error = 1;
    }
}

/* ------------------------------ Stout smearing ------------------------------ */

/* Small double-precision complex helpers shared by the c64/c128 slave kernels.
 * The caller precision is restored when storing links back to the tensor. */
static qsw_acc st_make(double re, double im)
{
    qsw_acc v;
    v.re = re;
    v.im = im;
    return v;
}

static qsw_acc st_add(qsw_acc a, qsw_acc b)
{
    return st_make(a.re + b.re, a.im + b.im);
}

static qsw_acc st_sub(qsw_acc a, qsw_acc b)
{
    return st_make(a.re - b.re, a.im - b.im);
}

static qsw_acc st_mul(qsw_acc a, qsw_acc b)
{
    return st_make(a.re * b.re - a.im * b.im,
                   a.re * b.im + a.im * b.re);
}

static qsw_acc st_scale(qsw_acc a, double s)
{
    return st_make(a.re * s, a.im * s);
}

static qsw_acc st_conj(qsw_acc a)
{
    return st_make(a.re, -a.im);
}

static void st_mul3(const qsw_acc a[9], const qsw_acc b[9], qsw_acc out[9])
{
    int r, c, k;
    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) {
            double re = 0.0, im = 0.0;
            for (k = 0; k < 3; ++k) {
                const qsw_acc *aa = &a[r * 3 + k];
                const qsw_acc *bb = &b[k * 3 + c];
                re += aa->re * bb->re - aa->im * bb->im;
                im += aa->re * bb->im + aa->im * bb->re;
            }
            out[r * 3 + c] = st_make(re, im);
        }
    }
}

static void st_adj3(const qsw_acc a[9], qsw_acc out[9])
{
    qsw_acc tmp[9];
    int r, c, i;
    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) {
            tmp[r * 3 + c] = st_conj(a[c * 3 + r]);
        }
    }
    for (i = 0; i < 9; ++i) out[i] = tmp[i];
}

static void st_conj3(const qsw_acc a[9], qsw_acc out[9])
{
    int i;
    for (i = 0; i < 9; ++i) out[i] = st_conj(a[i]);
}

/* SU(3) exponential of a traceless anti-Hermitian matrix via the Cayley-
 * Hamilton closed form (matches Torch/CUDA Stout conventions). */
static void st_su3_exponential(const qsw_acc q[9], qsw_acc out[9])
{
    qsw_acc square[9], cube[9];
    double c0, c1, c0_max, ratio, theta, u, w, u_sq, w_sq;
    double cos_u, sin_u, cos_2u, sin_2u, cos_w, sinc_w, denom;
    int small_q, negative, r, c, i;
    qsw_acc e_iu, e_2iu, tmp, f0, f1, f2;
    st_mul3(q, q, square);
    st_mul3(square, q, cube);
    c0 = (cube[0].re + cube[4].re + cube[8].re) / 3.0;
    c1 = (square[0].re + square[4].re + square[8].re) / 2.0;
    small_q = (c1 < 1e-12);
    if (c1 < 1e-15) c1 = 1e-15;
    negative = (c0 < 0.0);
    if (negative) c0 = -c0;
    c0_max = 2.0 * pow(c1 / 3.0, 1.5);
    ratio = c0 / c0_max;
    if (ratio < -1.0 + 1e-15) ratio = -1.0 + 1e-15;
    if (ratio >  1.0 - 1e-15) ratio =  1.0 - 1e-15;
    theta = acos(ratio);
    u = sqrt(c1 / 3.0) * cos(theta / 3.0);
    w = sqrt(c1) * sin(theta / 3.0);
    u_sq = u * u;
    w_sq = w * w;
    cos_u = cos(u);
    sin_u = sin(u);
    e_iu = st_make(cos_u, -sin_u);
    cos_2u = cos(2.0 * u);
    sin_2u = sin(2.0 * u);
    e_2iu = st_make(cos_2u, sin_2u);
    cos_w = cos(w);
    sinc_w = 1.0 - w_sq / 6.0 *
        (1.0 - w_sq / 20.0 * (1.0 - w_sq / 42.0 * (1.0 - w_sq / 72.0)));
    if (fabs(w) > 0.05) sinc_w = sin(w) / w;
    denom = 1.0 / (9.0 * u_sq - w_sq + 1e-15);
    tmp = st_make(8.0 * u_sq * cos_w, 2.0 * u * (3.0 * u_sq + w_sq) * sinc_w);
    f0 = st_add(st_scale(e_2iu, u_sq - w_sq), st_mul(e_iu, tmp));
    f0 = st_scale(f0, denom);
    tmp = st_make(2.0 * u * cos_w, -(3.0 * u_sq - w_sq) * sinc_w);
    f1 = st_sub(st_scale(e_2iu, 2.0 * u), st_mul(e_iu, tmp));
    f1 = st_scale(f1, denom);
    tmp = st_make(cos_w, 3.0 * u * sinc_w);
    f2 = st_sub(e_2iu, st_mul(e_iu, tmp));
    f2 = st_scale(f2, denom);
    if (small_q) {
        f0 = st_make(1.0, 0.0);
        f1 = st_make(0.0, 1.0);
        f2 = st_make(-0.5, 0.0);
        negative = 0;
    }
    if (negative) {
        f0 = st_conj(f0);
        f1 = st_scale(st_conj(f1), -1.0);
        f2 = st_conj(f2);
    }
    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) {
            i = r * 3 + c;
            out[i] = (r == c ? f0 : st_make(0.0, 0.0));
            out[i] = st_add(out[i], st_mul(f1, q[i]));
            out[i] = st_add(out[i], st_mul(f2, square[i]));
        }
    }
}

static void st_neighbour(int x, int y, int z, int t2, int parity,
                         int dim, int step,
                         int X, int Y, int Z, int Ht,
                         int *nx, int *ny, int *nz, int *nt2, int *np)
{
    *nx = x; *ny = y; *nz = z; *nt2 = t2; *np = 1 - parity;
    if (dim == 0) {
        *nx = x + step;
        if (*nx < 0) *nx += X;
        if (*nx >= X) *nx -= X;
    } else if (dim == 1) {
        *ny = y + step;
        if (*ny < 0) *ny += Y;
        if (*ny >= Y) *ny -= Y;
    } else if (dim == 2) {
        *nz = z + step;
        if (*nz < 0) *nz += Z;
        if (*nz >= Z) *nz -= Z;
    } else {
        int e = ((x + y + z) & 1) ^ parity;
        *nt2 = t2 + (step > 0 ? e : e - 1);
        if (*nt2 < 0) *nt2 += Ht;
        if (*nt2 >= Ht) *nt2 -= Ht;
    }
}

static int64_t st_site_index(int x, int y, int z, int t2,
                             int Y, int Z, int Ht)
{
    return ((int64_t)((x * Y + y) * Z + z)) * Ht + t2;
}

#define DEFINE_STOUT_RUN(NAME, T)                                               \
static void NAME(QswStoutArgs *a, int tid)                                      \
{                                                                               \
    const int X = a->dims[0], Y = a->dims[1];                                   \
    const int Z = a->dims[2], Tdim = a->dims[3];                                \
    const int Ht = Tdim / 2;                                                    \
    const int64_t HS = a->half_sites;                                           \
    const int ignored = a->dir_ignore;                                          \
    const int quda = a->quda_staple;                                            \
    const double rho = a->rho;                                                  \
    const T *in = (const T *)a->in;                                             \
    T *out = (T *)a->out;                                                       \
    int64_t total = 2 * HS * 4;                                                 \
    int64_t start = (total * tid) / 64;                                         \
    int64_t end = (total * (tid + 1)) / 64;                                     \
    int64_t task;                                                               \
    for (task = start; task < end; ++task) {                                    \
        int mu = (int)(task & 3);                                               \
        int64_t ps = task >> 2;                                                 \
        int p = (ps >= HS) ? 1 : 0;                                             \
        int64_t site = ps - (int64_t)p * HS;                                    \
        int t2 = (int)(site % Ht);                                              \
        int64_t rem = site / Ht;                                                \
        int z = (int)(rem % Z);                                                 \
        rem /= Z;                                                               \
        int y = (int)(rem % Y);                                                 \
        int x = (int)(rem / Y);                                                 \
        qsw_acc link[9], staple[9], first[9], second[9], third[9];              \
        qsw_acc tmp[9], total_m[9], rotated[9], qmat[9], expo[9], upd[9];       \
        int r, c;                                                               \
        for (r = 0; r < 9; ++r) {                                               \
            link[r].re = 0; link[r].re = 0; link[r].im = 0;                     \
            staple[r].re = 0; staple[r].im = 0;                                 \
        }                                                                       \
        for (r = 0; r < 3; ++r) {                                               \
            for (c = 0; c < 3; ++c) {                                           \
                int64_t idx = ((int64_t)(p * 36 + (r * 3 + c) * 4 + mu)) * HS  \
                              + site;                                           \
                T v = in[idx];                                                  \
                link[r * 3 + c].re = v.re;                                      \
                link[r * 3 + c].im = v.im;                                      \
            }                                                                   \
        }                                                                       \
        if (mu != ignored) {                                                    \
            int nu;                                                             \
            for (nu = 0; nu < 4; ++nu) {                                        \
                int nx, ny, nz, nt2, np;                                        \
                int mx, my, mz, mt2, mp;                                        \
                int64_t s_nu, s_mu;                                             \
                int r2, c2;                                                     \
                if (nu == mu || nu == ignored) continue;                        \
                /* forward: U_nu(x) U_mu(x+nu) U_nu(x+mu)^* */                  \
                for (r2 = 0; r2 < 3; ++r2) {                                    \
                    for (c2 = 0; c2 < 3; ++c2) {                                \
                        int64_t idx = ((int64_t)(p * 36 + (r2 * 3 + c2) * 4 +   \
                                                 nu)) * HS + site;              \
                        T v = in[idx];                                          \
                        first[r2 * 3 + c2].re = v.re;                           \
                        first[r2 * 3 + c2].im = v.im;                           \
                    }                                                           \
                }                                                               \
                st_neighbour(x, y, z, t2, p, nu, +1, X, Y, Z, Ht,               \
                             &nx, &ny, &nz, &nt2, &np);                         \
                s_nu = st_site_index(nx, ny, nz, nt2, Y, Z, Ht);                \
                for (r2 = 0; r2 < 3; ++r2) {                                    \
                    for (c2 = 0; c2 < 3; ++c2) {                                \
                        int64_t idx = ((int64_t)(np * 36 + (r2 * 3 + c2) * 4 +  \
                                                 mu)) * HS + s_nu;              \
                        T v = in[idx];                                          \
                        second[r2 * 3 + c2].re = v.re;                          \
                        second[r2 * 3 + c2].im = v.im;                          \
                    }                                                           \
                }                                                               \
                st_neighbour(x, y, z, t2, p, mu, +1, X, Y, Z, Ht,               \
                             &nx, &ny, &nz, &nt2, &np);                         \
                s_mu = st_site_index(nx, ny, nz, nt2, Y, Z, Ht);                \
                for (r2 = 0; r2 < 3; ++r2) {                                    \
                    for (c2 = 0; c2 < 3; ++c2) {                                \
                        int64_t idx = ((int64_t)(np * 36 + (r2 * 3 + c2) * 4 +  \
                                                 nu)) * HS + s_mu;              \
                        T v = in[idx];                                          \
                        third[r2 * 3 + c2].re = v.re;                           \
                        third[r2 * 3 + c2].im = v.im;                           \
                    }                                                           \
                }                                                               \
                if (quda) st_adj3(third, tmp); else st_conj3(third, tmp);       \
                st_mul3(first, second, third);                                  \
                st_mul3(third, tmp, total_m);                                   \
                for (r2 = 0; r2 < 9; ++r2) staple[r2] = st_add(staple[r2],      \
                                                                total_m[r2]);   \
                /* backward: U_nu(x-nu)^* U_mu(x-nu) U_nu(x-nu+mu) */           \
                st_neighbour(x, y, z, t2, p, nu, -1, X, Y, Z, Ht,               \
                             &nx, &ny, &nz, &nt2, &np);                         \
                s_nu = st_site_index(nx, ny, nz, nt2, Y, Z, Ht);                \
                for (r2 = 0; r2 < 3; ++r2) {                                    \
                    for (c2 = 0; c2 < 3; ++c2) {                                \
                        int64_t idx = ((int64_t)(np * 36 + (r2 * 3 + c2) * 4 +  \
                                                 nu)) * HS + s_nu;              \
                        T v = in[idx];                                          \
                        first[r2 * 3 + c2].re = v.re;                           \
                        first[r2 * 3 + c2].im = v.im;                           \
                    }                                                           \
                }                                                               \
                if (quda) st_adj3(first, tmp); else st_conj3(first, tmp);       \
                for (r2 = 0; r2 < 9; ++r2) first[r2] = tmp[r2];                 \
                for (r2 = 0; r2 < 3; ++r2) {                                    \
                    for (c2 = 0; c2 < 3; ++c2) {                                \
                        int64_t idx = ((int64_t)(np * 36 + (r2 * 3 + c2) * 4 +  \
                                                 mu)) * HS + s_nu;              \
                        T v = in[idx];                                          \
                        second[r2 * 3 + c2].re = v.re;                          \
                        second[r2 * 3 + c2].im = v.im;                          \
                    }                                                           \
                }                                                               \
                st_neighbour(nx, ny, nz, nt2, np, mu, +1, X, Y, Z, Ht,          \
                             &mx, &my, &mz, &mt2, &mp);                         \
                s_mu = st_site_index(mx, my, mz, mt2, Y, Z, Ht);                \
                for (r2 = 0; r2 < 3; ++r2) {                                    \
                    for (c2 = 0; c2 < 3; ++c2) {                                \
                        int64_t idx = ((int64_t)(mp * 36 + (r2 * 3 + c2) * 4 +  \
                                                 nu)) * HS + s_mu;              \
                        T v = in[idx];                                          \
                        third[r2 * 3 + c2].re = v.re;                           \
                        third[r2 * 3 + c2].im = v.im;                           \
                    }                                                           \
                }                                                               \
                st_mul3(first, second, tmp);                                    \
                st_mul3(tmp, third, total_m);                                   \
                for (r2 = 0; r2 < 9; ++r2) staple[r2] = st_add(staple[r2],      \
                                                                total_m[r2]);   \
            }                                                                   \
            /* rotated = rho * staple * link^dagger */                          \
            for (r = 0; r < 3; ++r) {                                           \
                for (c = 0; c < 3; ++c) {                                       \
                    qsw_acc sum = st_make(0.0, 0.0);                            \
                    int inner;                                                  \
                    for (inner = 0; inner < 3; ++inner) {                       \
                        sum = st_add(sum, st_mul(staple[r * 3 + inner],         \
                            st_conj(link[c * 3 + inner])));                     \
                    }                                                           \
                    rotated[r * 3 + c] = st_scale(sum, rho);                    \
                }                                                               \
            }                                                                   \
            /* Q = i/2 (rotated^dagger - rotated), then traceless */            \
            for (r = 0; r < 3; ++r) {                                           \
                for (c = 0; c < 3; ++c) {                                       \
                    qsw_acc diff = st_sub(st_conj(rotated[c * 3 + r]),          \
                                          rotated[r * 3 + c]);                  \
                    qmat[r * 3 + c] = st_make(-0.5 * diff.im, 0.5 * diff.re);   \
                }                                                               \
            }                                                                   \
            {                                                                   \
                qsw_acc trace = st_add(st_add(qmat[0], qmat[4]), qmat[8]);      \
                qsw_acc third_trace = st_scale(trace, 1.0 / 3.0);               \
                for (r = 0; r < 3; ++r) {                                       \
                    qmat[r * 3 + r] = st_sub(qmat[r * 3 + r], third_trace);     \
                }                                                               \
            }                                                                   \
            st_su3_exponential(qmat, expo);                                     \
            st_mul3(expo, link, upd);                                           \
            for (r = 0; r < 3; ++r) {                                           \
                for (c = 0; c < 3; ++c) {                                       \
                    int64_t idx = ((int64_t)(p * 36 + (r * 3 + c) * 4 + mu)) *  \
                                  HS + site;                                    \
                    T ov;                                                       \
                    ov.re = upd[r * 3 + c].re;                               \
                    ov.im = upd[r * 3 + c].im;                               \
                    out[idx] = ov;                                              \
                }                                                               \
            }                                                                   \
        } else {                                                                \
            for (r = 0; r < 3; ++r) {                                           \
                for (c = 0; c < 3; ++c) {                                       \
                    int64_t idx = ((int64_t)(p * 36 + (r * 3 + c) * 4 + mu)) *  \
                                  HS + site;                                    \
                    T ov;                                                       \
                    ov.re = link[r * 3 + c].re;                              \
                    ov.im = link[r * 3 + c].im;                              \
                    out[idx] = ov;                                              \
                }                                                               \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}

DEFINE_STOUT_RUN(stout_run_c128, qsw_c128)
DEFINE_STOUT_RUN(stout_run_c64, qsw_c64)

/* Fetch one 3x3 link matrix U_dir(parity, x,y,z) over all Ht t2 values into
 * packed LDM rows [row9][t2] using a single strided CRTS DMA. */
static int stout_ldm_fetch(void *dst, const void *gauge, int64_t hs,
                           int Y, int Z, int Ht,
                           int x, int y, int z,
                           int parity, int dir, int elem)
{
    int64_t base = ((int64_t)((x * Y + y) * Z + z)) * Ht;
    const char *src = (const char *)gauge +
        (((int64_t)(parity * 36 + dir) * hs) + base) * elem;
    return qsw_dma_rows_get(dst, src, 4 * hs, 9, Ht, elem);
}

static qsw_acc stout_get_c128(const qsw_c128 *p)
{
    return st_make(p->re, p->im);
}

static qsw_acc stout_get_c64(const qsw_c64 *p)
{
    return st_make((double)p->re, (double)p->im);
}

static void stout_set_c128(qsw_c128 *p, qsw_acc v)
{
    p->re = v.re;
    p->im = v.im;
}

static void stout_set_c64(qsw_c64 *p, qsw_acc v)
{
    p->re = (float)v.re;
    p->im = (float)v.im;
}

#define STOUT_LDM_NAME stout_ldm_c128
#define STOUT_LDM_T qsw_c128
#define STOUT_LDM_GET stout_get_c128
#define STOUT_LDM_SET stout_set_c128
#include "qsw_stout_ldm.h"
#undef STOUT_LDM_NAME
#undef STOUT_LDM_T
#undef STOUT_LDM_GET
#undef STOUT_LDM_SET

#define STOUT_LDM_NAME stout_ldm_c64
#define STOUT_LDM_T qsw_c64
#define STOUT_LDM_GET stout_get_c64
#define STOUT_LDM_SET stout_set_c64
#include "qsw_stout_ldm.h"
#undef STOUT_LDM_NAME
#undef STOUT_LDM_T
#undef STOUT_LDM_GET
#undef STOUT_LDM_SET

void qsw_stout_slave(void *argp)
{
    QswStoutArgs *a = (QswStoutArgs *)argp;
    int tid = (int)CRTS_tid;
    int any_grid, elem, ht, cap_ok;
    if (tid < 0 || tid >= 64) return;
    any_grid = (a->grid[0] > 1) || (a->grid[1] > 1) ||
               (a->grid[2] > 1) || (a->grid[3] > 1);
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    ht = a->dims[3] / 2;
    cap_ok = (elem > 0 && ht > 0 &&
              (int64_t)144 * ht * elem <= QSW_LDM_POOL_BYTES);
    if (!any_grid && cap_ok) {
        if (a->dtype == 3) stout_ldm_c128(a, tid);
        else stout_ldm_c64(a, tid);
        return;
    }
    if (a->dtype == 3) {
        stout_run_c128(a, tid);
    } else if (a->dtype == 2) {
        stout_run_c64(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

/* ------------------------------ Clover kernels ------------------------------ */

typedef struct {
    int x, y, z, t2, p;
} QswCloverSite;

static qsw_acc clog_div(qsw_acc a, qsw_acc b)
{
    double d = b.re * b.re + b.im * b.im;
    if (d == 0.0) return st_make(0.0, 0.0);
    return st_make((a.re * b.re + a.im * b.im) / d,
                   (a.im * b.re - a.re * b.im) / d);
}

static qsw_acc clog_load_scalar(const void *base, int dtype, int64_t idx)
{
    if (dtype == 3) {
        const qsw_c128 *p = (const qsw_c128 *)base;
        return st_make(p[idx].re, p[idx].im);
    } else {
        const qsw_c64 *p = (const qsw_c64 *)base;
        return st_make((double)p[idx].re, (double)p[idx].im);
    }
}

static void clog_store_scalar(void *base, int dtype, int64_t idx, qsw_acc v)
{
    if (dtype == 3) {
        qsw_c128 *p = (qsw_c128 *)base;
        p[idx].re = v.re;
        p[idx].im = v.im;
    } else {
        qsw_c64 *p = (qsw_c64 *)base;
        p[idx].re = (float)v.re;
        p[idx].im = (float)v.im;
    }
}

static void clog_load_matrix(const void *base, int dtype, int64_t HS,
                             int64_t site, qsw_acc A[144])
{
    int slot;
    for (slot = 0; slot < 144; ++slot) {
        A[slot] = clog_load_scalar(base, dtype, (int64_t)slot * HS + site);
    }
}

static void clog_store_matrix(void *base, int dtype, int64_t HS,
                              int64_t site, const qsw_acc A[144])
{
    int slot;
    for (slot = 0; slot < 144; ++slot) {
        clog_store_scalar(base, dtype, (int64_t)slot * HS + site, A[slot]);
    }
}

static void clog_load_vec(const void *base, int dtype, int64_t HS,
                          int64_t site, qsw_acc v[12])
{
    int i;
    for (i = 0; i < 12; ++i) {
        v[i] = clog_load_scalar(base, dtype, (int64_t)i * HS + site);
    }
}

static void clog_store_vec(void *base, int dtype, int64_t HS,
                           int64_t site, const qsw_acc v[12])
{
    int i;
    for (i = 0; i < 12; ++i) {
        clog_store_scalar(base, dtype, (int64_t)i * HS + site, v[i]);
    }
}

static void clog_site_step(QswCloverSite *st, int dir, int step,
                           int X, int Y, int Z, int Ht)
{
    int nx, ny, nz, nt2, np;
    st_neighbour(st->x, st->y, st->z, st->t2, st->p, dir, step,
                 X, Y, Z, Ht, &nx, &ny, &nz, &nt2, &np);
    st->x = nx; st->y = ny; st->z = nz; st->t2 = nt2; st->p = np;
}

static int64_t clog_site_of(const QswCloverSite *st, int Y, int Z, int Ht)
{
    return st_site_index(st->x, st->y, st->z, st->t2, Y, Z, Ht);
}

static void clog_load_link(const void *gauge, int dtype, int64_t HS,
                           const QswCloverSite *st, int dir,
                           int Y, int Z, int Ht, qsw_acc m[9])
{
    int r, c;
    int64_t site = clog_site_of(st, Y, Z, Ht);
    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) {
            int64_t slot = (int64_t)(st->p * 36 + (r * 3 + c) * 4 + dir);
            m[r * 3 + c] = clog_load_scalar(gauge, dtype, slot * HS + site);
        }
    }
}

/* sigma_{mu,nu} = gamma_mu gamma_nu for pairs
 * {(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)}, spin-major 4x4. */
static const qsw_acc CLOVER_SIGMA[6][16] = {
    [0] = { [0] = { 0.0, -1.0 }, [5] = { 0.0, 1.0 },
            [10] = { 0.0, -1.0 }, [15] = { 0.0, 1.0 } },
    [1] = { [1] = { -1.0, 0.0 }, [4] = { 1.0, 0.0 },
            [11] = { -1.0, 0.0 }, [14] = { 1.0, 0.0 } },
    [2] = { [1] = { 0.0, 1.0 }, [4] = { 0.0, 1.0 },
            [11] = { 0.0, -1.0 }, [14] = { 0.0, -1.0 } },
    [3] = { [1] = { 0.0, -1.0 }, [4] = { 0.0, -1.0 },
            [11] = { 0.0, -1.0 }, [14] = { 0.0, -1.0 } },
    [4] = { [1] = { -1.0, 0.0 }, [4] = { 1.0, 0.0 },
            [11] = { 1.0, 0.0 }, [14] = { -1.0, 0.0 } },
    [5] = { [0] = { 0.0, 1.0 }, [5] = { 0.0, -1.0 },
            [10] = { 0.0, -1.0 }, [15] = { 0.0, 1.0 } }
};

static void clog_make_run(QswCloverMakeArgs *a, int tid)
{
    static const int pairs[6][2] = {
        {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
    };
    const int X = a->dims[0], Y = a->dims[1];
    const int Z = a->dims[2], Tdim = a->dims[3];
    const int Ht = Tdim / 2;
    const int64_t HS = a->half_sites;
    const int dtype = a->dtype;
    const int parity = a->parity;
    const void *gauge = a->gauge;
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t site;
    if (a->direct_out) { if (tid == 0) a->error = 2; return; }
    for (site = start; site < end; ++site) {
        int t2 = (int)(site % Ht);
        int64_t rem = site / Ht;
        int z = (int)(rem % Z);
        rem /= Z;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        QswCloverSite origin;
        qsw_acc A[144];
        qsw_acc F[9], Fh[9], u1[9], u2[9], u3[9], u4[9];
        qsw_acc tmp[9], prod[9];
        int i, pi, so, si, co, ci, r, c;
        origin.x = x; origin.y = y; origin.z = z;
        origin.t2 = t2; origin.p = parity;
        for (i = 0; i < 144; ++i) A[i] = st_make(0.0, 0.0);
        for (pi = 0; pi < 6; ++pi) {
            int mu = pairs[pi][0];
            int nu = pairs[pi][1];
            QswCloverSite st, st2, st3;
            for (i = 0; i < 9; ++i) F[i] = st_make(0.0, 0.0);
            /* U1 = U_mu(x) U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x) */
            clog_load_link(gauge, dtype, HS, &origin, mu, Y, Z, Ht, u1);
            st = origin; clog_site_step(&st, mu, +1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st, nu, Y, Z, Ht, u2);
            st = origin; clog_site_step(&st, nu, +1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st, mu, Y, Z, Ht, u3);
            st_adj3(u3, u3);
            clog_load_link(gauge, dtype, HS, &origin, nu, Y, Z, Ht, u4);
            st_adj3(u4, u4);
            st_mul3(u1, u2, tmp); st_mul3(tmp, u3, prod);
            st_mul3(prod, u4, tmp);
            for (i = 0; i < 9; ++i) F[i] = st_add(F[i], tmp[i]);
            /* U2 = U_nu(x) U_mu^dag(x-mu+nu) U_nu^dag(x-mu) U_mu(x-mu) */
            clog_load_link(gauge, dtype, HS, &origin, nu, Y, Z, Ht, u1);
            st = origin;
            clog_site_step(&st, mu, -1, X, Y, Z, Ht);
            clog_site_step(&st, nu, +1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st, mu, Y, Z, Ht, u2);
            st_adj3(u2, u2);
            st = origin;
            clog_site_step(&st, mu, -1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st, nu, Y, Z, Ht, u3);
            st_adj3(u3, u3);
            clog_load_link(gauge, dtype, HS, &st, mu, Y, Z, Ht, u4);
            st_mul3(u1, u2, tmp); st_mul3(tmp, u3, prod);
            st_mul3(prod, u4, tmp);
            for (i = 0; i < 9; ++i) F[i] = st_add(F[i], tmp[i]);
            /* U3 = U_mu^dag(x-mu) U_nu^dag(x-mu-nu) U_mu(x-mu-nu)
             *      U_nu(x-nu) */
            st = origin; clog_site_step(&st, mu, -1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st, mu, Y, Z, Ht, u1);
            st_adj3(u1, u1);
            st2 = st; clog_site_step(&st2, nu, -1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st2, nu, Y, Z, Ht, u2);
            st_adj3(u2, u2);
            clog_load_link(gauge, dtype, HS, &st2, mu, Y, Z, Ht, u3);
            st3 = origin; clog_site_step(&st3, nu, -1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st3, nu, Y, Z, Ht, u4);
            st_mul3(u1, u2, tmp); st_mul3(tmp, u3, prod);
            st_mul3(prod, u4, tmp);
            for (i = 0; i < 9; ++i) F[i] = st_add(F[i], tmp[i]);
            /* U4 = U_nu^dag(x-nu) U_mu(x-nu) U_nu(x-nu+mu) U_mu^dag(x) */
            st = origin; clog_site_step(&st, nu, -1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st, nu, Y, Z, Ht, u1);
            st_adj3(u1, u1);
            clog_load_link(gauge, dtype, HS, &st, mu, Y, Z, Ht, u2);
            st2 = st; clog_site_step(&st2, mu, +1, X, Y, Z, Ht);
            clog_load_link(gauge, dtype, HS, &st2, nu, Y, Z, Ht, u3);
            clog_load_link(gauge, dtype, HS, &origin, mu, Y, Z, Ht, u4);
            st_adj3(u4, u4);
            st_mul3(u1, u2, tmp); st_mul3(tmp, u3, prod);
            st_mul3(prod, u4, tmp);
            for (i = 0; i < 9; ++i) F[i] = st_add(F[i], tmp[i]);
            /* F <- F - F^dagger */
            for (r = 0; r < 3; ++r) {
                for (c = 0; c < 3; ++c) {
                    Fh[r * 3 + c] = st_sub(F[r * 3 + c],
                                           st_conj(F[c * 3 + r]));
                }
            }
            /* A += sigma_{mu,nu} (x) F */
            for (so = 0; so < 4; ++so) {
                for (si = 0; si < 4; ++si) {
                    qsw_acc sig = CLOVER_SIGMA[pi][so * 4 + si];
                    if (sig.re == 0.0 && sig.im == 0.0) continue;
                    for (co = 0; co < 3; ++co) {
                        for (ci = 0; ci < 3; ++ci) {
                            int row = so * 3 + co;
                            int col = si * 3 + ci;
                            A[row * 12 + col] = st_add(
                                A[row * 12 + col],
                                st_mul(sig, Fh[co * 3 + ci]));
                        }
                    }
                }
            }
        }
        for (i = 0; i < 144; ++i) A[i] = st_scale(A[i], a->factor);
        for (i = 0; i < 12; ++i) {
            A[i * 12 + i] = st_add(A[i * 12 + i], st_make(1.0, 0.0));
        }
        clog_store_matrix(a->clover, dtype, HS, site, A);
    }
}

static void clog_lookup_steps(QswCloverSite *st, int kind, int mu, int nu,
                              int X, int Y, int Z, int Ht)
{
    switch (kind) {
        case 1:  clog_site_step(st, mu, +1, X, Y, Z, Ht); break;
        case 2:  clog_site_step(st, nu, +1, X, Y, Z, Ht); break;
        case 5:  clog_site_step(st, mu, -1, X, Y, Z, Ht);
                 clog_site_step(st, nu, +1, X, Y, Z, Ht); break;
        case 6:  clog_site_step(st, mu, -1, X, Y, Z, Ht); break;
        case 7:  clog_site_step(st, mu, -1, X, Y, Z, Ht); break;
        case 8:  clog_site_step(st, mu, -1, X, Y, Z, Ht); break;
        case 9:  clog_site_step(st, mu, -1, X, Y, Z, Ht);
                 clog_site_step(st, nu, -1, X, Y, Z, Ht); break;
        case 10: clog_site_step(st, mu, -1, X, Y, Z, Ht);
                 clog_site_step(st, nu, -1, X, Y, Z, Ht); break;
        case 11: clog_site_step(st, nu, -1, X, Y, Z, Ht); break;
        case 12: clog_site_step(st, nu, -1, X, Y, Z, Ht); break;
        case 13: clog_site_step(st, nu, -1, X, Y, Z, Ht); break;
        case 14: clog_site_step(st, nu, -1, X, Y, Z, Ht);
                 clog_site_step(st, mu, +1, X, Y, Z, Ht); break;
        default: break;
    }
}

static int clog_lookup_dir(int kind, int mu, int nu)
{
    static const unsigned char rel[16] = {
        0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0
    };
    return rel[kind] ? nu : mu;
}

static int clog_lookup_adj(int kind)
{
    static const unsigned char adj[16] = {
        0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1
    };
    return adj[kind];
}

#define CLOVER_LDM_NAME clover_make_ldm_c128
#define CLOVER_LDM_T qsw_c128
#define CLOVER_LDM_GET stout_get_c128
#define CLOVER_LDM_SET stout_set_c128
#include "qsw_clover_make_ldm.h"
#undef CLOVER_LDM_NAME
#undef CLOVER_LDM_T
#undef CLOVER_LDM_GET
#undef CLOVER_LDM_SET

#define CLOVER_LDM_NAME clover_make_ldm_c64
#define CLOVER_LDM_T qsw_c64
#define CLOVER_LDM_GET stout_get_c64
#define CLOVER_LDM_SET stout_set_c64
#include "qsw_clover_make_ldm.h"
#undef CLOVER_LDM_NAME
#undef CLOVER_LDM_T
#undef CLOVER_LDM_GET
#undef CLOVER_LDM_SET

void qsw_clover_make_slave(void *argp)
{
    QswCloverMakeArgs *a = (QswCloverMakeArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ht, cap_ok;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    ht = a->dims[3] / 2;
    cap_ok = (elem > 0 && ht > 0 &&
              (int64_t)333 * ht * elem <= QSW_LDM_POOL_BYTES);
    if (cap_ok && a->dtype == 3) {
        clover_make_ldm_c128(a, tid);
    } else if (cap_ok && a->dtype == 2) {
        clover_make_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        clog_make_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

static void clog_inverse_run(QswCloverInvArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int64_t HS = a->half_sites;
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t site;
    for (site = start; site < end; ++site) {
        qsw_acc A[144], inv[144];
        int i, r, c, col;
        clog_load_matrix(a->clover, dtype, HS, site, A);
        for (i = 0; i < 144; ++i) inv[i] = st_make(0.0, 0.0);
        for (i = 0; i < 12; ++i) inv[i * 12 + i] = st_make(1.0, 0.0);
        for (col = 0; col < 12; ++col) {
            int piv_row = col;
            double best = 0.0;
            qsw_acc pivot, invp;
            for (r = col; r < 12; ++r) {
                qsw_acc v = A[r * 12 + col];
                double mag = v.re * v.re + v.im * v.im;
                if (mag > best) { best = mag; piv_row = r; }
            }
            if (best == 0.0) { a->error = 1; return; }
            if (piv_row != col) {
                for (c = 0; c < 12; ++c) {
                    qsw_acc t = A[col * 12 + c];
                    A[col * 12 + c] = A[piv_row * 12 + c];
                    A[piv_row * 12 + c] = t;
                    t = inv[col * 12 + c];
                    inv[col * 12 + c] = inv[piv_row * 12 + c];
                    inv[piv_row * 12 + c] = t;
                }
            }
            pivot = A[col * 12 + col];
            invp = clog_div(st_make(1.0, 0.0), pivot);
            for (c = 0; c < 12; ++c) {
                A[col * 12 + c] = st_mul(A[col * 12 + c], invp);
                inv[col * 12 + c] = st_mul(inv[col * 12 + c], invp);
            }
            for (r = 0; r < 12; ++r) {
                qsw_acc factor;
                if (r == col) continue;
                factor = A[r * 12 + col];
                if (factor.re == 0.0 && factor.im == 0.0) continue;
                for (c = 0; c < 12; ++c) {
                    A[r * 12 + c] = st_sub(
                        A[r * 12 + c],
                        st_mul(factor, A[col * 12 + c]));
                    inv[r * 12 + c] = st_sub(
                        inv[r * 12 + c],
                        st_mul(factor, inv[col * 12 + c]));
                }
            }
        }
        clog_store_matrix(a->clover, dtype, HS, site, inv);
    }
}


#define DEFINE_CLOVER_INV_LDM_RUN(NAME, T)                                      \
static void NAME(QswCloverInvArgs *a, int tid)                                  \
{                                                                               \
    const int64_t HS = a->half_sites;                                           \
    const int elem = (int)sizeof(T);                                            \
    const int max_sites = QSW_LDM_POOL_BYTES / (144 * elem);                    \
    T *lA = (T *)qsw_ldm_pool;                                                  \
    int64_t start = (HS * tid) / 64;                                            \
    int64_t end = (HS * (tid + 1)) / 64;                                        \
    int64_t pos;                                                                \
    if (max_sites < 1) { a->error = 1; return; }                                \
    for (pos = start; pos < end; pos += max_sites) {                            \
        int ns = (end - pos < max_sites) ? (int)(end - pos) : max_sites;        \
        int s;                                                                  \
        if (qsw_dma_rows_get(lA, (const char *)a->clover + pos * elem, HS,      \
                             144, ns, elem) != 0) {                             \
            a->error = 1; return;                                               \
        }                                                                       \
        for (s = 0; s < ns; ++s) {                                              \
            qsw_acc A[144], inv[144];                                           \
            int i, r, c, col;                                                   \
            for (i = 0; i < 144; ++i) {                                         \
                A[i].re = lA[i * ns + s].re;                                    \
                A[i].im = lA[i * ns + s].im;                                    \
                inv[i].re = 0.0; inv[i].im = 0.0;                               \
            }                                                                   \
            for (i = 0; i < 12; ++i) inv[i * 12 + i].re = 1.0;                  \
            for (col = 0; col < 12; ++col) {                                    \
                int piv_row = col;                                              \
                double best = 0.0;                                              \
                qsw_acc pivot, invp;                                            \
                for (r = col; r < 12; ++r) {                                    \
                    qsw_acc v = A[r * 12 + col];                                \
                    double mag = v.re * v.re + v.im * v.im;                     \
                    if (mag > best) { best = mag; piv_row = r; }                \
                }                                                               \
                if (best == 0.0) { a->error = 1; return; }                      \
                if (piv_row != col) {                                           \
                    for (c = 0; c < 12; ++c) {                                  \
                        qsw_acc t = A[col * 12 + c];                            \
                        A[col * 12 + c] = A[piv_row * 12 + c];                  \
                        A[piv_row * 12 + c] = t;                                \
                        t = inv[col * 12 + c];                                  \
                        inv[col * 12 + c] = inv[piv_row * 12 + c];              \
                        inv[piv_row * 12 + c] = t;                              \
                    }                                                           \
                }                                                               \
                pivot = A[col * 12 + col];                                      \
                invp = clog_div(st_make(1.0, 0.0), pivot);                      \
                for (c = 0; c < 12; ++c) {                                      \
                    A[col * 12 + c] = st_mul(A[col * 12 + c], invp);            \
                    inv[col * 12 + c] = st_mul(inv[col * 12 + c], invp);        \
                }                                                               \
                for (r = 0; r < 12; ++r) {                                      \
                    qsw_acc factor;                                             \
                    if (r == col) continue;                                     \
                    factor = A[r * 12 + col];                                   \
                    if (factor.re == 0.0 && factor.im == 0.0) continue;         \
                    for (c = 0; c < 12; ++c) {                                  \
                        A[r * 12 + c] = st_sub(                                  \
                            A[r * 12 + c],                                      \
                            st_mul(factor, A[col * 12 + c]));                   \
                        inv[r * 12 + c] = st_sub(                               \
                            inv[r * 12 + c],                                    \
                            st_mul(factor, inv[col * 12 + c]));                 \
                    }                                                           \
                }                                                               \
            }                                                                   \
            for (i = 0; i < 144; ++i) {                                         \
                lA[i * ns + s].re = inv[i].re;                                  \
                lA[i * ns + s].im = inv[i].im;                                  \
            }                                                                   \
        }                                                                       \
        if (qsw_dma_rows_put((char *)a->clover + pos * elem, lA, HS, 144, ns,   \
                             elem) != 0) {                                      \
            a->error = 1; return;                                               \
        }                                                                       \
    }                                                                           \
}

DEFINE_CLOVER_INV_LDM_RUN(clover_inv_ldm_c128, qsw_c128)
DEFINE_CLOVER_INV_LDM_RUN(clover_inv_ldm_c64, qsw_c64)

void qsw_clover_inverse_slave(void *argp)
{
    QswCloverInvArgs *a = (QswCloverInvArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (a->dtype == 3) {
        clover_inv_ldm_c128(a, tid);
    } else if (a->dtype == 2) {
        clover_inv_ldm_c64(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

static void clog_apply_run(QswCloverApplyArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int64_t HS = a->half_sites;
    const int mode = a->mode;
    const double scale = a->scale;
    const void *clover = a->clover;
    const void *src = a->src;
    const void *subtract = a->subtract;
    void *out = a->out;
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t site;
    for (site = start; site < end; ++site) {
        qsw_acc A[144], v[12], sub[12], res[12];
        int row, col;
        clog_load_matrix(clover, dtype, HS, site, A);
        clog_load_vec(src, dtype, HS, site, v);
        if (mode == 1 || mode == 2) {
            clog_load_vec(subtract, dtype, HS, site, sub);
        }
        if (mode == 0 || mode == 1) {
            for (row = 0; row < 12; ++row) {
                qsw_acc sum = st_make(0.0, 0.0);
                for (col = 0; col < 12; ++col) {
                    sum = st_add(sum, st_mul(A[row * 12 + col], v[col]));
                }
                if (mode == 1) {
                    sum = st_sub(sum, st_scale(sub[row], scale));
                }
                res[row] = sum;
            }
        } else if (mode == 2) {
            for (row = 0; row < 12; ++row) {
                qsw_acc sum = st_make(0.0, 0.0);
                for (col = 0; col < 12; ++col) {
                    sum = st_add(sum, st_mul(A[row * 12 + col], sub[col]));
                }
                res[row] = st_sub(v[row], st_scale(sum, scale));
            }
        } else {
            if (tid == 0) a->error = 1;
            return;
        }
        clog_store_vec(out, dtype, HS, site, res);
    }
}


#define DEFINE_CLOVER_APPLY_LDM_RUN(NAME, T)                                    \
static void NAME(QswCloverApplyArgs *a, int tid)                                \
{                                                                               \
    const int mode = a->mode;                                                   \
    const double scale = a->scale;                                              \
    const int64_t HS = a->half_sites;                                           \
    const int elem = (int)sizeof(T);                                            \
    const int max_sites = (mode == 0)                                           \
        ? (int)(QSW_LDM_POOL_SAFE_BYTES / ((144 + 12 + 12) * elem))              \
        : (int)(QSW_LDM_POOL_SAFE_BYTES / ((144 + 12 + 12 + 12) * elem));        \
    const void *clover = a->clover;                                             \
    const void *src = a->src;                                                   \
    const void *subtract = a->subtract;                                         \
    void *out = a->out;                                                         \
    T *lA;                                                                      \
    T *lV;                                                                      \
    T *lOut;                                                                    \
    T *lS;                                                                      \
    int64_t start = (HS * tid) / 64;                                            \
    int64_t end = (HS * (tid + 1)) / 64;                                        \
    int64_t pos;                                                                \
    if (max_sites < 1) { a->error = 1; return; }                                \
    for (pos = start; pos < end; pos += max_sites) {                            \
        int ns = (end - pos < max_sites) ? (int)(end - pos) : max_sites;        \
        size_t a_bytes = (size_t)ns * 144 * elem;                               \
        size_t v_off = (a_bytes + 63u) & ~(size_t)63u;                          \
        size_t v_bytes = (size_t)ns * 12 * elem;                                \
        size_t out_off = (v_off + v_bytes + 63u) & ~(size_t)63u;                \
        size_t s_off = (out_off + v_bytes + 63u) & ~(size_t)63u;                \
        size_t end_off = s_off + ((mode != 0) ? v_bytes : 0u);                  \
        int s, row, col, block_diag = 1;                                        \
        const T *lX;                                                            \
        if (end_off > QSW_LDM_POOL_BYTES) { a->error = 1; return; }             \
        lA = (T *)qsw_ldm_pool;                                                 \
        lV = (T *)(qsw_ldm_pool + v_off);                                       \
        lOut = (T *)(qsw_ldm_pool + out_off);                                   \
        lS = (T *)(qsw_ldm_pool + s_off);                                       \
        if (qsw_dma_rows_get(lA, (const char *)clover + pos * elem, HS, 144,    \
                             ns, elem) != 0 ||                                  \
            qsw_dma_rows_get(lV, (const char *)src + pos * elem, HS, 12, ns,    \
                             elem) != 0) {                                      \
            a->error = 1; return;                                               \
        }                                                                       \
        if ((mode == 1 || mode == 2) &&                                         \
            qsw_dma_rows_get(lS, (const char *)subtract + pos * elem, HS, 12,   \
                             ns, elem) != 0) {                                  \
            a->error = 1; return;                                               \
        }                                                                       \
        if (mode < 0 || mode > 2) { a->error = 1; return; }                     \
        for (row = 0; row < 6 && block_diag; ++row) {                           \
            for (col = 6; col < 12; ++col) {                                    \
                const T *ap = lA + (row * 12 + col) * ns;                       \
                for (s = 0; s < ns; ++s) {                                      \
                    if (ap[s].re != 0 || ap[s].im != 0) {                       \
                        block_diag = 0;                                         \
                        break;                                                  \
                    }                                                           \
                }                                                               \
                if (!block_diag) break;                                         \
            }                                                                   \
        }                                                                       \
        for (row = 6; row < 12 && block_diag; ++row) {                          \
            for (col = 0; col < 6; ++col) {                                     \
                const T *ap = lA + (row * 12 + col) * ns;                       \
                for (s = 0; s < ns; ++s) {                                      \
                    if (ap[s].re != 0 || ap[s].im != 0) {                       \
                        block_diag = 0;                                         \
                        break;                                                  \
                    }                                                           \
                }                                                               \
                if (!block_diag) break;                                         \
            }                                                                   \
        }                                                                       \
        lX = (mode == 2) ? lS : lV;                                             \
        for (row = 0; row < 12; ++row) {                                        \
            int c0 = (block_diag && row >= 6) ? 6 : 0;                          \
            int c1 = (block_diag && row < 6) ? 6 : 12;                          \
            T *op = lOut + row * ns;                                            \
            for (s = 0; s < ns; ++s) {                                          \
                op[s].re = 0;                                                   \
                op[s].im = 0;                                                   \
            }                                                                   \
            for (col = c0; col < c1; ++col) {                                   \
                const T *ap = lA + (row * 12 + col) * ns;                       \
                const T *xp = lX + col * ns;                                    \
                for (s = 0; s < ns; ++s) {                                      \
                    T av = ap[s];                                           \
                    T xv = xp[s];                                           \
                    op[s].re += av.re * xv.re - av.im * xv.im;              \
                    op[s].im += av.re * xv.im + av.im * xv.re;              \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (mode == 1) {                                                        \
            for (row = 0; row < 12; ++row) {                                    \
                T *vp = lV + row * ns;                                          \
                const T *sp = lS + row * ns;                                    \
                const T *pp = lOut + row * ns;                                  \
                for (s = 0; s < ns; ++s) {                                      \
                    vp[s].re = pp[s].re - scale * sp[s].re;                     \
                    vp[s].im = pp[s].im - scale * sp[s].im;                     \
                }                                                               \
            }                                                                   \
        } else if (mode == 2) {                                                 \
            int total = 12 * ns;                                                \
            for (s = 0; s < total; ++s) {                                       \
                lV[s].re = lV[s].re - scale * lOut[s].re;                       \
                lV[s].im = lV[s].im - scale * lOut[s].im;                       \
            }                                                                   \
        }                                                                       \
        if (qsw_dma_rows_put((char *)out + pos * elem,                          \
                             (mode == 0) ? lOut : lV, HS, 12, ns, elem) != 0) { \
            a->error = 1; return;                                               \
        }                                                                       \
    }                                                                           \
}

DEFINE_CLOVER_APPLY_LDM_RUN(clover_apply_ldm_c128, qsw_c128)
DEFINE_CLOVER_APPLY_LDM_RUN(clover_apply_ldm_c64, qsw_c64)

#define DEFINE_CLOVER_APPLY_COMPACT_LDM_RUN(NAME, T)                           \
static void NAME(QswCloverApplyArgs *a, int tid)                               \
{                                                                              \
    const int mode = a->mode;                                                  \
    const double scale = a->scale;                                             \
    const int64_t HS = a->half_sites;                                          \
    const int elem = (int)sizeof(T);                                           \
    const int max_sites = (mode == 0)                                          \
        ? (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12 + 12) * elem))              \
        : (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12 + 12 + 12) * elem));        \
    const void *clover = a->clover;                                            \
    const void *src = a->src;                                                  \
    const void *subtract = a->subtract;                                        \
    void *out = a->out;                                                        \
    T *lA;                                                                     \
    T *lV;                                                                     \
    T *lOut;                                                                   \
    T *lS;                                                                     \
    int64_t start = (HS * tid) / 64;                                           \
    int64_t end = (HS * (tid + 1)) / 64;                                       \
    int64_t pos;                                                               \
    if (max_sites < 1) { a->error = 1; return; }                               \
    for (pos = start; pos < end; pos += max_sites) {                           \
        int ns = (end - pos < max_sites) ? (int)(end - pos) : max_sites;       \
        size_t a_bytes = (size_t)ns * 72 * elem;                               \
        size_t v_off = (a_bytes + 63u) & ~(size_t)63u;                         \
        size_t v_bytes = (size_t)ns * 12 * elem;                               \
        size_t out_off = (v_off + v_bytes + 63u) & ~(size_t)63u;               \
        size_t s_off = (out_off + v_bytes + 63u) & ~(size_t)63u;               \
        size_t end_off = s_off + ((mode != 0) ? v_bytes : 0u);                 \
        int s, row, col, blk;                                                  \
        const T *lX;                                                           \
        if (end_off > QSW_LDM_POOL_BYTES) { a->error = 1; return; }            \
        lA = (T *)qsw_ldm_pool;                                                \
        lV = (T *)(qsw_ldm_pool + v_off);                                      \
        lOut = (T *)(qsw_ldm_pool + out_off);                                  \
        lS = (T *)(qsw_ldm_pool + s_off);                                      \
        if (qsw_dma_rows_get(lA, (const char *)clover + pos * elem, HS, 72,    \
                             ns, elem) != 0 ||                                 \
            qsw_dma_rows_get(lV, (const char *)src + pos * elem, HS, 12, ns,   \
                             elem) != 0) {                                     \
            a->error = 1; return;                                              \
        }                                                                      \
        if ((mode == 1 || mode == 2) &&                                        \
            qsw_dma_rows_get(lS, (const char *)subtract + pos * elem, HS, 12,  \
                             ns, elem) != 0) {                                 \
            a->error = 1; return;                                              \
        }                                                                      \
        if (mode < 0 || mode > 2) { a->error = 1; return; }                    \
        lX = (mode == 2) ? lS : lV;                                            \
        for (row = 0; row < 12; ++row) {                                       \
            int cbase, bslot;                                                  \
            T *op = lOut + row * ns;                                           \
            blk = (row < 6) ? 0 : 1;                                           \
            cbase = blk * 6;                                                   \
            bslot = blk * 36 + (row - cbase) * 6;                              \
            for (s = 0; s < ns; ++s) {                                         \
                op[s].re = 0;                                                  \
                op[s].im = 0;                                                  \
            }                                                                  \
            for (col = 0; col < 6; ++col) {                                    \
                const T *ap = lA + (bslot + col) * ns;                         \
                const T *xp = lX + (cbase + col) * ns;                         \
                for (s = 0; s < ns; ++s) {                                     \
                    T av = ap[s];                                              \
                    T xv = xp[s];                                              \
                    op[s].re += av.re * xv.re - av.im * xv.im;                 \
                    op[s].im += av.re * xv.im + av.im * xv.re;                 \
                }                                                              \
            }                                                                  \
        }                                                                      \
        if (mode == 1) {                                                       \
            for (row = 0; row < 12; ++row) {                                   \
                T *vp = lV + row * ns;                                         \
                const T *sp = lS + row * ns;                                   \
                const T *pp = lOut + row * ns;                                 \
                for (s = 0; s < ns; ++s) {                                     \
                    vp[s].re = pp[s].re - scale * sp[s].re;                    \
                    vp[s].im = pp[s].im - scale * sp[s].im;                    \
                }                                                              \
            }                                                                  \
        } else if (mode == 2) {                                            \
            int total = 12 * ns;                                           \
            for (s = 0; s < total; ++s) {                                  \
                lV[s].re = lV[s].re - scale * lOut[s].re;                  \
                lV[s].im = lV[s].im - scale * lOut[s].im;                  \
            }                                                              \
        }                                                                  \
        if (qsw_dma_rows_put((char *)out + pos * elem,                         \
                             (mode == 0) ? lOut : lV, HS, 12, ns, elem) != 0) { \
            a->error = 1; return;                                              \
        }                                                                      \
    }                                                                          \
}

DEFINE_CLOVER_APPLY_COMPACT_LDM_RUN(clover_apply_compact_ldm_c128, qsw_c128)
DEFINE_CLOVER_APPLY_COMPACT_LDM_RUN(clover_apply_compact_ldm_c64, qsw_c64)

/* Site-major compact Clover apply for c64: clover layout is [half_sites][72]
 * (two 6x6 blocks per site contiguously).  One contiguous DMA loads the
 * matrix chunk instead of 72 strided rows, reducing Clover DMA overhead. */
static void clover_apply_compact_sm_c64(QswCloverApplyArgs *a, int tid)
{
    const int mode = a->mode;
    const double scale = a->scale;
    const int64_t HS = a->half_sites;
    const int elem = 8;
    const int max_sites = (mode == 0)
        ? (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12) * elem))
        : (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12 + 12) * elem));
    const qsw_c64 *clover = (const qsw_c64 *)a->clover;
    const char *src_b = (const char *)a->src;
    const char *sub_b = (const char *)a->subtract;
    char *out_b = (char *)a->out;
    qsw_c64 *lA;
    qsw_c64 *lV;
    qsw_c64 *lS;
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t pos;
    if (max_sites < 1 || mode < 0 || mode > 2) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (pos = start; pos < end; pos += max_sites) {
        int ns = (end - pos < max_sites) ? (int)(end - pos) : max_sites;
        size_t a_bytes = (size_t)ns * 72 * elem;
        size_t v_off = (a_bytes + 63u) & ~(size_t)63u;
        size_t v_bytes = (size_t)ns * 12 * elem;
        size_t s_off = (v_off + v_bytes + 63u) & ~(size_t)63u;
        int s, row, col;
        if (s_off + (mode != 0 ? v_bytes : 0u) > QSW_LDM_POOL_BYTES) {
            a->error = 1;
            return;
        }
        lA = (qsw_c64 *)qsw_ldm_pool;
        lV = (qsw_c64 *)(qsw_ldm_pool + v_off);
        lS = (qsw_c64 *)(qsw_ldm_pool + s_off);
        if (qsw_dma_contig_get(lA, (void *)(clover + pos * 72),
                         ns * 72 * elem) != 0 ||
            qsw_dma_rows_get(lV, src_b + pos * elem, HS, 12, ns, elem) != 0) {
            a->error = 1;
            return;
        }
        if (mode != 0 &&
            qsw_dma_rows_get(lS, sub_b + pos * elem, HS, 12, ns, elem) != 0) {
            a->error = 1;
            return;
        }
        for (s = 0; s < ns; ++s) {
            int blk;
            for (blk = 0; blk < 2; ++blk) {
                int cbase = blk * 6;
                const qsw_c64 *abase = lA + (int64_t)s * 72 + blk * 36;
                qsw_c64 acc[6];
                int row2;
                for (row = 0; row < 6; ++row) {
                    acc[row].re = 0.0f;
                    acc[row].im = 0.0f;
                }
                /* Column sweep: each source component is loaded once and
                 * feeds all six output rows (same per-row summation order). */
                for (col = 0; col < 6; ++col) {
                    int xrow = cbase + col;
                    const qsw_c64 xv = (mode == 2)
                        ? lS[xrow * ns + s] : lV[xrow * ns + s];
                    const qsw_c64 *acol = abase + col;
                    for (row2 = 0; row2 < 6; ++row2) {
                        const qsw_c64 av = acol[row2 * 6];
                        acc[row2].re += av.re * xv.re - av.im * xv.im;
                        acc[row2].im += av.re * xv.im + av.im * xv.re;
                    }
                }
                for (row2 = 0; row2 < 6; ++row2) {
                    int orow = cbase + row2;
                    qsw_c64 val;
                    if (mode == 1) {
                        const qsw_c64 sv = lS[orow * ns + s];
                        val.re = acc[row2].re - (float)scale * sv.re;
                        val.im = acc[row2].im - (float)scale * sv.im;
                    } else if (mode == 2) {
                        const qsw_c64 vv = lV[orow * ns + s];
                        val.re = vv.re - (float)scale * acc[row2].re;
                        val.im = vv.im - (float)scale * acc[row2].im;
                    } else {
                        val = acc[row2];
                    }
                    lV[orow * ns + s] = val;
                }
            }
        }
        if (qsw_dma_rows_put(out_b + pos * elem, lV, HS, 12, ns, elem) != 0) {
            a->error = 1;
            return;
        }
    }
}



/* Multi-RHS site-major c64 Clover apply: the packed [HS][72] inverse block
 * matrix is loaded once per site tile and reused across the RHS tile (B up to
 * 16); vectors remain RHS-major [B][12][HS].  Native float arithmetic is used
 * for the 6x6 products and double is avoided in the inner loop. */
static void clover_apply_compact_sm_c64_batch(QswCloverApplyArgs *a, int tid)
{
    const int mode = a->mode;
    const int B = a->n_rhs;
    const float scale = (float)a->scale;
    const int64_t HS = a->half_sites;
    const int elem = 8;
    const int64_t stride = a->rhs_stride;
    const qsw_c64 *clover = (const qsw_c64 *)a->clover;
    const char *src_b = (const char *)a->src;
    const char *sub_b = (const char *)a->subtract;
    char *out_b = (char *)a->out;
    int max_sites;
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t pos;
    if (B <= 0 || B > 16 || mode < 0 || mode > 2 || HS <= 0 ||
        stride < HS * 12) {
        if (tid == 0) a->error = 1;
        return;
    }
    max_sites = (int)(QSW_LDM_POOL_SAFE_BYTES /
                      ((int64_t)(72 + 12 * B * (mode != 0 ? 2 : 1)) * elem));
    if (max_sites < 1) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (pos = start; pos < end; pos += max_sites) {
        int ns = (end - pos < max_sites) ? (int)(end - pos) : max_sites;
        size_t a_bytes = (size_t)ns * 72u * elem;
        size_t v_off = (a_bytes + 63u) & ~(size_t)63u;
        size_t v_one = (size_t)ns * 12u * elem;
        size_t v_bytes = (size_t)B * v_one;
        size_t s_off = (v_off + v_bytes + 63u) & ~(size_t)63u;
        size_t s_bytes = (mode != 0 ? v_bytes : 0u);
        qsw_c64 *lA, *lV, *lS;
        int s, row, col, r;
        if (s_off + s_bytes > QSW_LDM_POOL_BYTES) {
            a->error = 1;
            return;
        }
        lA = (qsw_c64 *)qsw_ldm_pool;
        lV = (qsw_c64 *)(qsw_ldm_pool + v_off);
        lS = (qsw_c64 *)(qsw_ldm_pool + s_off);
        if (qsw_dma_contig_get(lA, (void *)(clover + pos * 72),
                               ns * 72 * elem) != 0) {
            a->error = 1;
            return;
        }
        for (r = 0; r < B; ++r) {
            if ((src_b &&
                 qsw_dma_rows_get(lV + (int64_t)r * 12 * ns,
                                  src_b + ((int64_t)r * stride + pos) * elem,
                                  HS, 12, ns, elem) != 0) ||
                (mode != 0 && sub_b &&
                 qsw_dma_rows_get(lS + (int64_t)r * 12 * ns,
                                  sub_b + ((int64_t)r * stride + pos) * elem,
                                  HS, 12, ns, elem) != 0)) {
                a->error = 1;
                return;
            }
        }
        for (s = 0; s < ns; ++s) {
            qsw_c64 p[16][12];
            for (row = 0; row < 12; ++row) {
                int blk = (row < 6) ? 0 : 1;
                int cbase = blk * 6;
                int bslot = blk * 36 + (row - cbase) * 6;
                const qsw_c64 *arow = lA + (int64_t)s * 72 + bslot;
                qsw_c64 sum[16];
                for (r = 0; r < B; ++r) { sum[r].re = 0.0f; sum[r].im = 0.0f; }
                for (col = 0; col < 6; ++col) {
                    int xrow = cbase + col;
                    const qsw_c64 av = arow[col];
                    for (r = 0; r < B; ++r) {
                        const qsw_c64 *xv =
                            (mode == 2)
                            ? &lS[((int64_t)r * 12 + xrow) * ns + s]
                            : &lV[((int64_t)r * 12 + xrow) * ns + s];
                        float xr = xv->re, xi = xv->im;
                        sum[r].re += av.re * xr - av.im * xi;
                        sum[r].im += av.re * xi + av.im * xr;
                    }
                }
                for (r = 0; r < B; ++r) {
                    if (mode == 1) {
                        const qsw_c64 *sv =
                            &lS[((int64_t)r * 12 + row) * ns + s];
                        p[r][row].re = sum[r].re - scale * sv->re;
                        p[r][row].im = sum[r].im - scale * sv->im;
                    } else if (mode == 2) {
                        const qsw_c64 *vv =
                            &lV[((int64_t)r * 12 + row) * ns + s];
                        p[r][row].re = vv->re - scale * sum[r].re;
                        p[r][row].im = vv->im - scale * sum[r].im;
                    } else {
                        p[r][row] = sum[r];
                    }
                }
            }
            for (r = 0; r < B; ++r)
                for (row = 0; row < 12; ++row)
                    lV[((int64_t)r * 12 + row) * ns + s] = p[r][row];
        }
        for (r = 0; r < B; ++r) {
            if (qsw_dma_rows_put(out_b + ((int64_t)r * stride + pos) * elem,
                                 lV + (int64_t)r * 12 * ns,
                                 HS, 12, ns, elem) != 0) {
                a->error = 1;
                return;
            }
        }
    }
}

/* Multi-RHS row-major compact c64 Clover apply (compact=3): clover layout
 * is [72][half_sites], vectors are RHS-major [B][12][half_sites] with
 * stride a->rhs_stride elements.  The inverse tile is loaded once per site
 * tile and reused across all RHS; each RHS streams src/sub/out through the
 * remaining LDM buffers using the exact single-RHS row summation order. */
static void clover_apply_compact_ldm_batch_c64(QswCloverApplyArgs *a, int tid)
{
    const int mode = a->mode;
    const double scale = a->scale;
    const int64_t HS = a->half_sites;
    const int elem = 8;
    const int B = a->n_rhs;
    const int64_t stride = a->rhs_stride;
    const qsw_c64 *clover = (const qsw_c64 *)a->clover;
    const char *src_b = (const char *)a->src;
    const char *sub_b = (const char *)a->subtract;
    char *out_b = (char *)a->out;
    const int max_sites = (mode == 0)
        ? (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12 + 12) * elem))
        : (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12 + 12 + 12) * elem));
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t pos;
    if (B <= 0 || B > 16 || mode < 0 || mode > 2 || HS <= 0 ||
        stride < HS * 12 || max_sites < 1) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (pos = start; pos < end; pos += max_sites) {
        int ns = (end - pos < max_sites) ? (int)(end - pos) : max_sites;
        size_t a_bytes = (size_t)ns * 72 * elem;
        size_t v_off = (a_bytes + 63u) & ~(size_t)63u;
        size_t v_bytes = (size_t)ns * 12 * elem;
        size_t out_off = (v_off + v_bytes + 63u) & ~(size_t)63u;
        size_t s_off = (out_off + v_bytes + 63u) & ~(size_t)63u;
        size_t end_off = s_off + ((mode != 0) ? v_bytes : 0u);
        qsw_c64 *lA, *lV, *lOut, *lS;
        int s, row, col, r;
        const qsw_c64 *lX;
        if (end_off > QSW_LDM_POOL_BYTES) { a->error = 1; return; }
        lA = (qsw_c64 *)qsw_ldm_pool;
        lV = (qsw_c64 *)(qsw_ldm_pool + v_off);
        lOut = (qsw_c64 *)(qsw_ldm_pool + out_off);
        lS = (qsw_c64 *)(qsw_ldm_pool + s_off);
        if (qsw_dma_rows_get(lA, (const char *)clover + pos * elem, HS, 72,
                             ns, elem) != 0) {
            a->error = 1;
            return;
        }
        for (r = 0; r < B; ++r) {
            int64_t off = (int64_t)r * stride + pos;
            if (qsw_dma_rows_get(lV, src_b + off * elem, HS, 12, ns,
                                 elem) != 0) {
                a->error = 1;
                return;
            }
            if ((mode == 1 || mode == 2) &&
                qsw_dma_rows_get(lS, sub_b + off * elem, HS, 12, ns,
                                 elem) != 0) {
                a->error = 1;
                return;
            }
            lX = (mode == 2) ? lS : lV;
            for (row = 0; row < 12; ++row) {
                int cbase, bslot;
                qsw_c64 *op = lOut + row * ns;
                int blk = (row < 6) ? 0 : 1;
                cbase = blk * 6;
                bslot = blk * 36 + (row - cbase) * 6;
                for (s = 0; s < ns; ++s) {
                    op[s].re = 0;
                    op[s].im = 0;
                }
                for (col = 0; col < 6; ++col) {
                    const qsw_c64 *ap = lA + (bslot + col) * ns;
                    const qsw_c64 *xp = lX + (cbase + col) * ns;
                    for (s = 0; s < ns; ++s) {
                        qsw_c64 av = ap[s];
                        qsw_c64 xv = xp[s];
                        op[s].re += av.re * xv.re - av.im * xv.im;
                        op[s].im += av.re * xv.im + av.im * xv.re;
                    }
                }
            }
            if (mode == 1) {
                const float scale_f = (float)a->scale;
                for (row = 0; row < 12; ++row) {
                    qsw_c64 *vp = lV + row * ns;
                    const qsw_c64 *sp = lS + row * ns;
                    const qsw_c64 *pp = lOut + row * ns;
                    for (s = 0; s < ns; ++s) {
                        if (a->compact == 4) {
                            vp[s].re = pp[s].re - scale_f * sp[s].re;
                            vp[s].im = pp[s].im - scale_f * sp[s].im;
                        } else {
                            vp[s].re = pp[s].re - scale * sp[s].re;
                            vp[s].im = pp[s].im - scale * sp[s].im;
                        }
                    }
                }
            } else if (mode == 2) {
                int total = 12 * ns;
                const float scale_f = (float)a->scale;
                for (s = 0; s < total; ++s) {
                    if (a->compact == 4) {
                        lV[s].re = lV[s].re - scale_f * lOut[s].re;
                        lV[s].im = lV[s].im - scale_f * lOut[s].im;
                    } else {
                        lV[s].re = lV[s].re - scale * lOut[s].re;
                        lV[s].im = lV[s].im - scale * lOut[s].im;
                    }
                }
            }
            if (qsw_dma_rows_put(out_b + off * elem,
                                 (mode == 0) ? lOut : lV, HS, 12, ns,
                                 elem) != 0) {
                a->error = 1;
                return;
            }
        }
    }
}


static void clover_apply_compact_ldm_batch_c128(QswCloverApplyArgs *a, int tid)
{
    const int mode = a->mode;
    const double scale = a->scale;
    const int64_t HS = a->half_sites;
    const int elem = 16;
    const int B = a->n_rhs;
    const int64_t stride = a->rhs_stride;
    const qsw_c128 *clover = (const qsw_c128 *)a->clover;
    const char *src_b = (const char *)a->src;
    const char *sub_b = (const char *)a->subtract;
    char *out_b = (char *)a->out;
    const int max_sites = (mode == 0)
        ? (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12 + 12) * elem))
        : (int)(QSW_LDM_POOL_SAFE_BYTES / ((72 + 12 + 12 + 12) * elem));
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t pos;
    if (B <= 0 || B > 16 || mode < 0 || mode > 2 || HS <= 0 ||
        stride < HS * 12 || max_sites < 1) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (pos = start; pos < end; pos += max_sites) {
        int ns = (end - pos < max_sites) ? (int)(end - pos) : max_sites;
        size_t a_bytes = (size_t)ns * 72 * elem;
        size_t v_off = (a_bytes + 63u) & ~(size_t)63u;
        size_t v_bytes = (size_t)ns * 12 * elem;
        size_t out_off = (v_off + v_bytes + 63u) & ~(size_t)63u;
        size_t s_off = (out_off + v_bytes + 63u) & ~(size_t)63u;
        size_t end_off = s_off + ((mode != 0) ? v_bytes : 0u);
        qsw_c128 *lA, *lV, *lOut, *lS;
        int s, row, col, r;
        const qsw_c128 *lX;
        if (end_off > QSW_LDM_POOL_BYTES) { a->error = 1; return; }
        lA = (qsw_c128 *)qsw_ldm_pool;
        lV = (qsw_c128 *)(qsw_ldm_pool + v_off);
        lOut = (qsw_c128 *)(qsw_ldm_pool + out_off);
        lS = (qsw_c128 *)(qsw_ldm_pool + s_off);
        if (qsw_dma_rows_get(lA, (const char *)clover + pos * elem, HS, 72,
                             ns, elem) != 0) {
            a->error = 1;
            return;
        }
        for (r = 0; r < B; ++r) {
            int64_t off = (int64_t)r * stride + pos;
            if (qsw_dma_rows_get(lV, src_b + off * elem, HS, 12, ns,
                                 elem) != 0) {
                a->error = 1;
                return;
            }
            if ((mode == 1 || mode == 2) &&
                qsw_dma_rows_get(lS, sub_b + off * elem, HS, 12, ns,
                                 elem) != 0) {
                a->error = 1;
                return;
            }
            lX = (mode == 2) ? lS : lV;
            for (row = 0; row < 12; ++row) {
                int cbase, bslot;
                qsw_c128 *op = lOut + row * ns;
                int blk = (row < 6) ? 0 : 1;
                cbase = blk * 6;
                bslot = blk * 36 + (row - cbase) * 6;
                for (s = 0; s < ns; ++s) {
                    op[s].re = 0;
                    op[s].im = 0;
                }
                for (col = 0; col < 6; ++col) {
                    const qsw_c128 *ap = lA + (bslot + col) * ns;
                    const qsw_c128 *xp = lX + (cbase + col) * ns;
                    for (s = 0; s < ns; ++s) {
                        qsw_c128 av = ap[s];
                        qsw_c128 xv = xp[s];
                        op[s].re += av.re * xv.re - av.im * xv.im;
                        op[s].im += av.re * xv.im + av.im * xv.re;
                    }
                }
            }
            if (mode == 1) {
                for (row = 0; row < 12; ++row) {
                    qsw_c128 *vp = lV + row * ns;
                    const qsw_c128 *sp = lS + row * ns;
                    const qsw_c128 *pp = lOut + row * ns;
                    for (s = 0; s < ns; ++s) {
                        vp[s].re = pp[s].re - scale * sp[s].re;
                        vp[s].im = pp[s].im - scale * sp[s].im;
                    }
                }
            } else if (mode == 2) {
                int total = 12 * ns;
                for (s = 0; s < total; ++s) {
                    lV[s].re = lV[s].re - scale * lOut[s].re;
                    lV[s].im = lV[s].im - scale * lOut[s].im;
                }
            }
            if (qsw_dma_rows_put(out_b + off * elem,
                                 (mode == 0) ? lOut : lV, HS, 12, ns,
                                 elem) != 0) {
                a->error = 1;
                return;
            }
        }
    }
}

void qsw_clover_apply_slave(void *argp)
{
    QswCloverApplyArgs *a = (QswCloverApplyArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (a->simd_v8) {
        if (a->dtype == 2 && a->compact == 2) {
            clover_apply_compact_sm_v8_c64(a, tid);
        } else if (tid == 0) {
            a->error = 1;
        }
        return;
    }
    if (a->simd_soa) {
        if (a->dtype == 2 && a->compact == 2 && a->n_rhs <= 1) {
            clover_apply_compact_soa_c64(a, tid);
        } else if (tid == 0) {
            a->error = 1;
        }
        return;
    }
    if (a->dtype == 3) {
        if (a->mode < 0 || a->mode > 2) { if (tid == 0) a->error = 1; return; }
        if (a->compact == 2) { if (tid == 0) a->error = 1; return; }
        if (a->compact == 3) {
            if (a->n_rhs > 1)
                clover_apply_compact_ldm_batch_c128(a, tid);
            else
                clover_apply_compact_ldm_c128(a, tid);
        } else if (a->compact) clover_apply_compact_ldm_c128(a, tid);
        else clover_apply_ldm_c128(a, tid);
    } else if (a->dtype == 2) {
        if (a->mode < 0 || a->mode > 2) { if (tid == 0) a->error = 1; return; }
        if (a->compact == 3 || a->compact == 4) {
            if (a->n_rhs > 1)
                clover_apply_compact_ldm_batch_c64(a, tid);
            else
                clover_apply_compact_ldm_c64(a, tid);
        } else if (a->compact == 2) {
            if (a->n_rhs > 1)
                clover_apply_compact_sm_c64_batch(a, tid);
            else
                clover_apply_compact_sm_c64(a, tid);
        } else if (a->compact) clover_apply_compact_ldm_c64(a, tid);
        else clover_apply_ldm_c64(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

/* ------------------------------ Gauss gauge --------------------------------- */

static uint64_t gg_mix64(uint64_t value)
{
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static double gg_uniform(uint64_t seed, uint64_t gsite, int parity,
                         int direction, int channel)
{
    uint64_t key = gg_mix64(seed ^ gsite);
    uint64_t bits;
    key ^= gg_mix64((uint64_t)((parity * 4 + direction) * 8 + channel));
    bits = gg_mix64(key) >> 11;
    return ((double)bits + 0.5) / 9007199254740992.0;
}

static double gg_normal(uint64_t seed, uint64_t gsite, int parity,
                        int direction, int channel)
{
    double first = gg_uniform(seed, gsite, parity, direction, 2 * channel);
    double second = gg_uniform(seed, gsite, parity, direction,
                               2 * channel + 1);
    const double two_pi = 6.2831853071795864769;
    if (first < DBL_MIN) first = DBL_MIN;
    return sqrt(-2.0 * log(first)) * cos(two_pi * second);
}

static void gg_make_su3(uint64_t seed, uint64_t gsite, int parity,
                        int direction, double sigma, qsw_acc out[9])
{
    static const double gell[8][9] = {
        {0, 1, 0, 1, 0, 0, 0, 0, 0},
        {0, -1, 0, 1, 0, 0, 0, 0, 0},
        {1, 0, 0, 0, -1, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 0, 1, 0, 0},
        {0, 0, -1, 0, 0, 0, 1, 0, 0},
        {0, 0, 0, 0, 0, 1, 0, 1, 0},
        {0, 0, 0, 0, 0, -1, 0, 1, 0},
        {0.5773502691896257, 0, 0, 0, 0.5773502691896257, 0, 0, 0,
         -1.1547005383792515}
    };
    qsw_acc h[9], q[9];
    int gen, entry;
    for (entry = 0; entry < 9; ++entry) h[entry] = st_make(0.0, 0.0);
    for (gen = 0; gen < 8; ++gen) {
        double sample = gg_normal(seed, gsite, parity, direction, gen);
        int imaginary = (gen == 1 || gen == 4 || gen == 6);
        for (entry = 0; entry < 9; ++entry) {
            double coefficient = sample * gell[gen][entry];
            if (imaginary) h[entry].im += coefficient;
            else h[entry].re += coefficient;
        }
    }
    for (entry = 0; entry < 9; ++entry) {
        q[entry] = st_make(sigma * h[entry].re, sigma * h[entry].im);
    }
    st_su3_exponential(q, out);
}

static void gg_run(QswGaussArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1];
    const int Z = a->dims[2], Tdim = a->dims[3];
    const int Ht = Tdim / 2;
    const int64_t HS = a->half_sites;
    const int dtype = a->dtype;
    const double sigma = a->sigma;
    const uint64_t seed = a->seed;
    const uint64_t GY = (uint64_t)a->gdims[1];
    const uint64_t GZ = (uint64_t)a->gdims[2];
    const uint64_t GT = (uint64_t)a->gdims[3];
    int64_t total = 2 * HS * 4;
    int64_t start = (total * tid) / 64;
    int64_t end = (total * (tid + 1)) / 64;
    int64_t task;
    for (task = start; task < end; ++task) {
        int dir = (int)(task & 3);
        int64_t ps = task >> 2;
        int parity = (ps >= HS) ? 1 : 0;
        int64_t site = ps - (int64_t)parity * HS;
        int t2 = (int)(site % Ht);
        int64_t rem = site / Ht;
        int z = (int)(rem % Z);
        rem /= Z;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int local_t = 2 * t2 + (((x + y + z) & 1) ^ parity);
        uint64_t gx = (uint64_t)(a->origin[0] + x);
        uint64_t gy = (uint64_t)(a->origin[1] + y);
        uint64_t gz = (uint64_t)(a->origin[2] + z);
        uint64_t gt = (uint64_t)(a->origin[3] + local_t);
        uint64_t gsite = (((gx * GY + gy) * GZ + gz) * GT + gt);
        qsw_acc matrix[9];
        int r, c;
        gg_make_su3(seed, gsite, parity, dir, sigma, matrix);
        for (r = 0; r < 3; ++r) {
            for (c = 0; c < 3; ++c) {
                int64_t slot = (int64_t)(parity * 36 +
                                         (r * 3 + c) * 4 + dir);
                clog_store_scalar(a->gauge, dtype, slot * HS + site,
                                  matrix[r * 3 + c]);
            }
        }
    }
}

#define GAUSS_LDM_NAME gauss_ldm_c128
#define GAUSS_LDM_T qsw_c128
#define GAUSS_LDM_SET stout_set_c128
#include "qsw_gauss_ldm.h"
#undef GAUSS_LDM_NAME
#undef GAUSS_LDM_T
#undef GAUSS_LDM_SET

#define GAUSS_LDM_NAME gauss_ldm_c64
#define GAUSS_LDM_T qsw_c64
#define GAUSS_LDM_SET stout_set_c64
#include "qsw_gauss_ldm.h"
#undef GAUSS_LDM_NAME
#undef GAUSS_LDM_T
#undef GAUSS_LDM_SET

void qsw_gauss_slave(void *argp)
{
    QswGaussArgs *a = (QswGaussArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ht, cap_ok;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    ht = a->dims[3] / 2;
    cap_ok = (elem > 0 && ht > 0 &&
              (int64_t)72 * ht * elem <= QSW_LDM_POOL_BYTES);
    if (cap_ok && a->dtype == 3) {
        gauss_ldm_c128(a, tid);
    } else if (cap_ok && a->dtype == 2) {
        gauss_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        gg_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

/* ------------------------------ Multigrid basics ---------------------------- */

static int64_t mg_mul_check(int64_t a, int64_t b, int64_t *out)
{
    if (a < 0 || b < 0) return 0;
    if (a != 0 && b > INT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static void mg_transfer_run(QswMgTransferArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int E = a->E;
    const int e = (a->e > 0) ? a->e : 12;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int64_t fvol = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    int64_t total = (a->mode == 0) ? (int64_t)E * cvol : (int64_t)e * fvol;
    int64_t start = (total * tid) / 64;
    int64_t end = (total * (tid + 1)) / 64;
    int64_t idx;
    const void *null = a->null_vecs;
    for (idx = start; idx < end; ++idx) {
        if (a->mode == 0) {
            int E_idx = (int)(idx / cvol);
            int64_t csite = idx - (int64_t)E_idx * cvol;
            int xc = (int)(csite / ((int64_t)Yc * Zc * Tc));
            int64_t r1 = csite - (int64_t)xc * Yc * Zc * Tc;
            int yc = (int)(r1 / ((int64_t)Zc * Tc));
            int64_t r2 = r1 - (int64_t)yc * Zc * Tc;
            int zc = (int)(r2 / Tc);
            int tc = (int)(r2 - (int64_t)zc * Tc);
            qsw_acc sum = st_make(0.0, 0.0);
            int dx, dy, dz, dt, e_idx;
            for (dx = 0; dx < bx; ++dx) {
                int xf = xc * bx + dx;
                for (dy = 0; dy < by; ++dy) {
                    int yf = yc * by + dy;
                    for (dz = 0; dz < bz; ++dz) {
                        int zf = zc * bz + dz;
                        for (dt = 0; dt < bt; ++dt) {
                            int tf = tc * bt + dt;
                            int64_t fsite = ((int64_t)(xf * Yf + yf) * Zf + zf) * Tf + tf;
                            for (e_idx = 0; e_idx < e; ++e_idx) {
                                int64_t nidx = (((int64_t)(E_idx * e + e_idx) * Xf + xf) * Yf + yf) * Zf + zf;
                                nidx = nidx * Tf + tf;
                                qsw_acc nv = clog_load_scalar(null, dtype, nidx);
                                qsw_acc fv = clog_load_scalar(
                                    a->fine, dtype, (int64_t)e_idx * fvol + fsite);
                                sum = st_add(sum, st_mul(st_conj(nv), fv));
                            }
                        }
                    }
                }
            }
            clog_store_scalar(a->coarse_out, dtype, (int64_t)E_idx * cvol + csite, sum);
        } else {
            int e_idx = (int)(idx / fvol);
            int64_t fsite = idx - (int64_t)e_idx * fvol;
            int xf = (int)(fsite / ((int64_t)Yf * Zf * Tf));
            int64_t r1 = fsite - (int64_t)xf * Yf * Zf * Tf;
            int yf = (int)(r1 / ((int64_t)Zf * Tf));
            int64_t r2 = r1 - (int64_t)yf * Zf * Tf;
            int zf = (int)(r2 / Tf);
            int tf = (int)(r2 - (int64_t)zf * Tf);
            int xc = xf / bx, yc = yf / by, zc = zf / bz, tc = tf / bt;
            int64_t csite = ((int64_t)(xc * Yc + yc) * Zc + zc) * Tc + tc;
            qsw_acc sum = st_make(0.0, 0.0);
            int E_idx;
            for (E_idx = 0; E_idx < E; ++E_idx) {
                int64_t nidx = (((int64_t)(E_idx * e + e_idx) * Xf + xf) * Yf + yf) * Zf + zf;
                nidx = nidx * Tf + tf;
                qsw_acc nv = clog_load_scalar(null, dtype, nidx);
                qsw_acc cv = clog_load_scalar(a->coarse_in, dtype,
                                              (int64_t)E_idx * cvol + csite);
                sum = st_add(sum, st_mul(nv, cv));
            }
            clog_store_scalar(a->fine_out, dtype, idx, sum);
        }
    }
}

#define MGT_LDM_NAME mg_transfer_ldm_c128
#define MGT_LDM_T qsw_c128
#define MGT_LDM_GET stout_get_c128
#define MGT_LDM_SET stout_set_c128
#include "qsw_mg_transfer_ldm.h"
#undef MGT_LDM_NAME
#undef MGT_LDM_T
#undef MGT_LDM_GET
#undef MGT_LDM_SET

#define MGT_LDM_NAME mg_transfer_ldm_c64
#define MGT_LDM_T qsw_c64
#define MGT_LDM_GET stout_get_c64
#define MGT_LDM_SET stout_set_c64
#include "qsw_mg_transfer_ldm.h"
#undef MGT_LDM_NAME
#undef MGT_LDM_T
#undef MGT_LDM_GET
#undef MGT_LDM_SET

/* Tagged 33-run Galerkin builder source fill for a local MG slice.
 * Specialized c64/c128 paths compute the block tag once per compact site. */
/* Avoid float truncation for c128 via an explicit second specialization. */
static void mgt_fill_c64(QswMgTaggedFillArgs *a, int tid)
{
    const int e = a->e;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int64_t sites = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    const int64_t start = sites * tid / 64;
    const int64_t end = sites * (tid + 1) / 64;
    const int max_span = QSW_LDM_BUF_BYTES / (12 * (int)sizeof(qsw_c64));
    const qsw_c64 *nv = (const qsw_c64 *)a->null_vecs;
    const qsw_c64 *tg = (const qsw_c64 *)a->tags;
    qsw_c64 *dst = (qsw_c64 *)a->source;
    qsw_c64 *lin = (qsw_c64 *)qsw_ldm_pool;
    qsw_c64 *lout = (qsw_c64 *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);
    int64_t pos;
    for (pos = start; pos < end; pos += max_span) {
        int len = (int)((end - pos < max_span) ? (end - pos) : max_span);
        int i, comp;
        if (qsw_dma_rows_get(lin,
                nv + (int64_t)a->probe * e * sites + pos,
                sites, e, len, (int)sizeof(qsw_c64)) != 0) {
            a->error = 1;
            return;
        }
        for (i = 0; i < len; ++i) {
            int64_t site = pos + i;
            int t2 = (int)(site % Tf);
            int64_t rest = site / Tf;
            int z = (int)(rest % Zf); rest /= Zf;
            int y = (int)(rest % Yf);
            int x = (int)(rest / Yf);
            int64_t lc = (((int64_t)(x / bx) * Yc + (y / by)) * Zc +
                          (z / bz)) * Tc + (t2 / bt);
            const qsw_c64 tag = tg[(int64_t)a->run * cvol + lc];
            for (comp = 0; comp < e; ++comp) {
                const qsw_c64 v = lin[(int64_t)comp * len + i];
                qsw_c64 o;
                o.re = v.re * tag.re - v.im * tag.im;
                o.im = v.re * tag.im + v.im * tag.re;
                lout[(int64_t)comp * len + i] = o;
            }
        }
        if (qsw_dma_rows_put(dst + pos, lout, sites, e, len,
                             (int)sizeof(qsw_c64)) != 0) {
            a->error = 1;
            return;
        }
    }
}

static void mgt_fill_c128(QswMgTaggedFillArgs *a, int tid)
{
    const int e = a->e;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int64_t sites = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    const int64_t start = sites * tid / 64;
    const int64_t end = sites * (tid + 1) / 64;
    const int max_span = QSW_LDM_BUF_BYTES / (12 * (int)sizeof(qsw_c128));
    const qsw_c128 *nv = (const qsw_c128 *)a->null_vecs;
    const qsw_c128 *tg = (const qsw_c128 *)a->tags;
    qsw_c128 *dst = (qsw_c128 *)a->source;
    qsw_c128 *lin = (qsw_c128 *)qsw_ldm_pool;
    qsw_c128 *lout = (qsw_c128 *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);
    int64_t pos;
    for (pos = start; pos < end; pos += max_span) {
        int len = (int)((end - pos < max_span) ? (end - pos) : max_span);
        int i, comp;
        if (qsw_dma_rows_get(lin,
                nv + (int64_t)a->probe * e * sites + pos,
                sites, e, len, (int)sizeof(qsw_c128)) != 0) {
            a->error = 1;
            return;
        }
        for (i = 0; i < len; ++i) {
            int64_t site = pos + i;
            int t2 = (int)(site % Tf);
            int64_t rest = site / Tf;
            int z = (int)(rest % Zf); rest /= Zf;
            int y = (int)(rest % Yf);
            int x = (int)(rest / Yf);
            int64_t lc = (((int64_t)(x / bx) * Yc + (y / by)) * Zc +
                          (z / bz)) * Tc + (t2 / bt);
            const qsw_c128 tag = tg[(int64_t)a->run * cvol + lc];
            for (comp = 0; comp < e; ++comp) {
                const qsw_c128 v = lin[(int64_t)comp * len + i];
                qsw_c128 o;
                o.re = v.re * tag.re - v.im * tag.im;
                o.im = v.re * tag.im + v.im * tag.re;
                lout[(int64_t)comp * len + i] = o;
            }
        }
        if (qsw_dma_rows_put(dst + pos, lout, sites, e, len,
                             (int)sizeof(qsw_c128)) != 0) {
            a->error = 1;
            return;
        }
    }
}

void qsw_mg_tagged_fill_slave(void *argp)
{
    QswMgTaggedFillArgs *a = (QswMgTaggedFillArgs *)argp;
    int tid = (int)CRTS_tid;
    int dtype = a->dtype;
    int E = a->E, e = a->e;
    int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    if (tid < 0 || tid >= 64) return;
    if ((dtype != 2 && dtype != 3) || E <= 0 || e <= 0 || Xf <= 0 ||
        Yf <= 0 || Zf <= 0 || Tf <= 0 || Xc <= 0 || Yc <= 0 ||
        Zc <= 0 || Tc <= 0 || Xf % Xc || Yf % Yc || Zf % Zc ||
        Tf % Tc) {
        if (tid == 0) a->error = 1;
        return;
    }
    if (dtype == 2) mgt_fill_c64(a, tid);
    else mgt_fill_c128(a, tid);
}

/* Center-block contraction for a batch of runs sharing one probe/null slice. */
static void mgt_contract_c64(QswMgTaggedContractArgs *a, int tid)
{
    const int E = a->E, e = a->e;
    const int runs = a->runs > 0 ? a->runs : 1;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int bvol = bx * by * bz * bt;
    const int64_t sites = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    const qsw_c64 *nv = (const qsw_c64 *)a->null_vecs;
    const qsw_c64 *sv = (const qsw_c64 *)a->schur;
    qsw_c64 *q = (qsw_c64 *)a->q;
    int64_t off[256];
    int64_t c;
    double *acc = (double *)qsw_ldm_pool;
    double *nre = acc + 2 * E * runs;
    double *nim = nre + E;
    if (bvol > 256 || runs > 33 || E <= 0 ||
        (size_t)(2 * E * runs + 2 * E) * sizeof(double) >
            QSW_LDM_POOL_BYTES) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (c = tid; c < cvol; c += 64) {
        int ct = (int)(c % Tc);
        int64_t r0 = c / Tc;
        int cz = (int)(r0 % Zc); r0 /= Zc;
        int cy = (int)(r0 % Yc);
        int cx = (int)(r0 / Yc);
        int k = 0;
        int dt, dz, dy, dx, out, comp, j, r;
        for (dt = 0; dt < bt; ++dt) {
            int t2 = ct * bt + dt;
            for (dz = 0; dz < bz; ++dz) {
                int gz = cz * bz + dz;
                for (dy = 0; dy < by; ++dy) {
                    int gy = cy * by + dy;
                    for (dx = 0; dx < bx; ++dx) {
                        int gx = cx * bx + dx;
                        off[k++] = ((int64_t)(gx * Yf + gy) * Zf + gz) * Tf +
                                   t2;
                    }
                }
            }
        }
        for (comp = 0; comp < 2 * E * runs; ++comp) acc[comp] = 0.0;
        for (comp = 0; comp < e; ++comp) {
            const int64_t cbase = (int64_t)comp * sites;
            for (j = 0; j < bvol; ++j) {
                const int64_t site = off[j];
                for (out = 0; out < E; ++out) {
                    const qsw_c64 n =
                        nv[((int64_t)out * e + comp) * sites + site];
                    nre[out] = (double)n.re;
                    nim[out] = (double)n.im;
                }
                for (r = 0; r < runs; ++r) {
                    const qsw_c64 s =
                        sv[(int64_t)r * e * sites + cbase + site];
                    const double sre = (double)s.re;
                    const double sim = (double)s.im;
                    double *ar = acc + 2 * ((int64_t)E * r);
                    for (out = 0; out < E; ++out) {
                        ar[2 * out] += nre[out] * sre + nim[out] * sim;
                        ar[2 * out + 1] += nre[out] * sim - nim[out] * sre;
                    }
                }
            }
        }
        for (out = 0; out < E; ++out) {
            for (r = 0; r < runs; ++r) {
                qsw_c64 *qp = q + (((int64_t)(a->run0 + r) * E + out) * E +
                                   a->probe) * cvol + c;
                const double *ar = acc + 2 * ((int64_t)E * r);
                qp->re = (float)ar[2 * out];
                qp->im = (float)ar[2 * out + 1];
            }
        }
    }
}

static void mgt_contract_c128(QswMgTaggedContractArgs *a, int tid)
{
    const int E = a->E, e = a->e;
    const int runs = a->runs > 0 ? a->runs : 1;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int bvol = bx * by * bz * bt;
    const int64_t sites = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    const qsw_c128 *nv = (const qsw_c128 *)a->null_vecs;
    const qsw_c128 *sv = (const qsw_c128 *)a->schur;
    qsw_c128 *q = (qsw_c128 *)a->q;
    int64_t off[256];
    int64_t c;
    double *acc = (double *)qsw_ldm_pool;
    double *nre = acc + 2 * E * runs;
    double *nim = nre + E;
    if (bvol > 256 || runs > 33 || E <= 0 ||
        (size_t)(2 * E * runs + 2 * E) * sizeof(double) >
            QSW_LDM_POOL_BYTES) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (c = tid; c < cvol; c += 64) {
        int ct = (int)(c % Tc);
        int64_t r0 = c / Tc;
        int cz = (int)(r0 % Zc); r0 /= Zc;
        int cy = (int)(r0 % Yc);
        int cx = (int)(r0 / Yc);
        int k = 0;
        int dt, dz, dy, dx, out, comp, j, r;
        for (dt = 0; dt < bt; ++dt) {
            int t2 = ct * bt + dt;
            for (dz = 0; dz < bz; ++dz) {
                int gz = cz * bz + dz;
                for (dy = 0; dy < by; ++dy) {
                    int gy = cy * by + dy;
                    for (dx = 0; dx < bx; ++dx) {
                        int gx = cx * bx + dx;
                        off[k++] = ((int64_t)(gx * Yf + gy) * Zf + gz) * Tf +
                                   t2;
                    }
                }
            }
        }
        for (comp = 0; comp < 2 * E * runs; ++comp) acc[comp] = 0.0;
        for (comp = 0; comp < e; ++comp) {
            const int64_t cbase = (int64_t)comp * sites;
            for (j = 0; j < bvol; ++j) {
                const int64_t site = off[j];
                for (out = 0; out < E; ++out) {
                    const qsw_c128 n =
                        nv[((int64_t)out * e + comp) * sites + site];
                    nre[out] = n.re;
                    nim[out] = n.im;
                }
                for (r = 0; r < runs; ++r) {
                    const qsw_c128 s =
                        sv[(int64_t)r * e * sites + cbase + site];
                    double *ar = acc + 2 * ((int64_t)E * r);
                    for (out = 0; out < E; ++out) {
                        ar[2 * out] += nre[out] * s.re + nim[out] * s.im;
                        ar[2 * out + 1] += nre[out] * s.im - nim[out] * s.re;
                    }
                }
            }
        }
        for (out = 0; out < E; ++out) {
            for (r = 0; r < runs; ++r) {
                qsw_c128 *qp = q + (((int64_t)(a->run0 + r) * E + out) * E +
                                    a->probe) * cvol + c;
                const double *ar = acc + 2 * ((int64_t)E * r);
                qp->re = ar[2 * out];
                qp->im = ar[2 * out + 1];
            }
        }
    }
}

void qsw_mg_tagged_contract_slave(void *argp)
{
    QswMgTaggedContractArgs *a = (QswMgTaggedContractArgs *)argp;
    int tid = (int)CRTS_tid;
    int dtype = a->dtype;
    int E = a->E, e = a->e;
    int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    if (tid < 0 || tid >= 64) return;
    if ((dtype != 2 && dtype != 3) || E <= 0 || e <= 0 || Xf <= 0 ||
        Yf <= 0 || Zf <= 0 || Tf <= 0 || Xc <= 0 || Yc <= 0 ||
        Zc <= 0 || Tc <= 0 || Xf % Xc || Yf % Yc || Zf % Zc ||
        Tf % Tc) {
        if (tid == 0) a->error = 1;
        return;
    }
    if (dtype == 2) mgt_contract_c64(a, tid);
    else mgt_contract_c128(a, tid);
}

#define MGTD_SLV_CHOLOK 1
static int mgtd_chol(double *a, int n)
{
    int i, j, k;
    for (i = 0; i < n; ++i) {
        for (j = 0; j <= i; ++j) {
            double sr = a[2 * (i * n + j)];
            double si = a[2 * (i * n + j) + 1];
            for (k = 0; k < j; ++k) {
                double ar = a[2 * (i * n + k)], ai = a[2 * (i * n + k) + 1];
                double br = a[2 * (j * n + k)], bi = a[2 * (j * n + k) + 1];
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

static void mgtd_solve_multi(const double *l, int n, double *rhs, int nrhs)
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

static void mgtd_run(QswMgTaggedDemuxArgs *a, int tid)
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
    const int dtype = a->dtype;
    const int E = a->E;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int nrhs = E * E;
    int64_t c;
    double *normal = (double *)qsw_ldm_pool;
    double *ntags = normal + 33 * 33 * 2;
    double *rhs = ntags + 33 * 33 * 2;
    (void)nrhs;
    if (E <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        (size_t)(33 * 33 * 4 + 33 * 2) * sizeof(double) >
            QSW_LDM_POOL_BYTES) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (c = tid; c < a->cvol; c += 64) {
        int target_slot[33], mult[33];
        int64_t target_gi[33];
        int slot_count = 0, s_i, r, out, in, a_i, b_i, c_i;
        int64_t lc = c;
        int ct = (int)(lc % Tc); lc /= Tc;
        int cz = (int)(lc % Zc); lc /= Zc;
        int cy = (int)(lc % Yc);
        int cx = (int)(lc / Yc);
        int64_t cgx = a->OXc + cx;
        int64_t cgy = a->OYc + cy;
        int64_t cgz = a->OZc + cz;
        int64_t cgt = a->OTc + ct;
        for (s_i = 0; s_i < 33; ++s_i) {
            int64_t gx = (cgx + shifts[s_i][0] + a->GXc * 4) % a->GXc;
            int64_t gy = (cgy + shifts[s_i][1] + a->GYc * 4) % a->GYc;
            int64_t gz = (cgz + shifts[s_i][2] + a->GZc * 4) % a->GZc;
            int64_t gt = (cgt + shifts[s_i][3] + a->GTc * 4) % a->GTc;
            int64_t gi = (((gx * a->GYc + gy) * a->GZc + gz) * a->GTc + gt);
            int found = -1;
            for (a_i = 0; a_i < slot_count; ++a_i) {
                if (target_gi[a_i] == gi) { found = a_i; break; }
            }
            if (found < 0) {
                found = slot_count++;
                target_gi[found] = gi;
                mult[found] = 0;
            }
            target_slot[s_i] = found;
            mult[found] += 1;
        }
        for (a_i = 0; a_i < slot_count; ++a_i) {
            for (r = 0; r < 33; ++r) {
                qsw_acc tv = clog_load_scalar(
                    a->tags, dtype, (int64_t)r * a->Gvol + target_gi[a_i]);
                ntags[2 * (r * slot_count + a_i)] = tv.re;
                ntags[2 * (r * slot_count + a_i) + 1] = tv.im;
            }
        }
        for (a_i = 0; a_i < slot_count; ++a_i) {
            for (b_i = 0; b_i < slot_count; ++b_i) {
                double sr = 0.0, si = 0.0;
                for (r = 0; r < 33; ++r) {
                    double ar = ntags[2 * (r * slot_count + a_i)];
                    double ai = ntags[2 * (r * slot_count + a_i) + 1];
                    double br = ntags[2 * (r * slot_count + b_i)];
                    double bi = ntags[2 * (r * slot_count + b_i) + 1];
                    sr += ar * br + ai * bi;
                    si += ar * bi - ai * br;
                }
                normal[2 * (a_i * slot_count + b_i)] = sr;
                normal[2 * (a_i * slot_count + b_i) + 1] = si;
            }
        }
        if (!mgtd_chol(normal, slot_count)) {
            if (tid == 0) a->error = 1;
            return;
        }
        for (out = 0; out < E; ++out) {
            for (in = 0; in < E; ++in) {
                int col = out * E + in;
                for (c_i = 0; c_i < (int64_t)slot_count * 2; ++c_i)
                    rhs[c_i] = 0.0;
                for (r = 0; r < 33; ++r) {
                    int64_t qidx = (((int64_t)r * E + out) * E + in) *
                                   a->cvol + c;
                    qsw_acc qv = clog_load_scalar(a->q, dtype, qidx);
                    for (a_i = 0; a_i < slot_count; ++a_i) {
                        double ar = ntags[2 * (r * slot_count + a_i)];
                        double ai = ntags[2 * (r * slot_count + a_i) + 1];
                        int64_t ri = (int64_t)a_i * 2;
                        rhs[ri] += ar * qv.re + ai * qv.im;
                        rhs[ri + 1] += ar * qv.im - ai * qv.re;
                    }
                }
                mgtd_solve_multi(normal, slot_count, rhs, 1);
                (void)col;
                for (s_i = 0; s_i < 33; ++s_i) {
                    int slot = target_slot[s_i];
                    double share = 1.0 / (double)mult[slot];
                    double vr = rhs[2 * slot] * share;
                    double vi = rhs[2 * slot + 1] * share;
                    qsw_acc ov = st_make(vr, vi);
                    int64_t out_idx;
                    if (s_i == 0) {
                        out_idx = ((int64_t)out * E + in) * a->cvol + c;
                        clog_store_scalar(a->sitting, dtype, out_idx, ov);
                    } else if (s_i <= 8) {
                        int raw = s_i - 1;
                        int dim = raw / 2;
                        int negative = raw % 2;
                        int64_t dir = (int64_t)(negative ? 4 : 0) + dim;
                        out_idx = ((dir * E + out) * E + in) * a->cvol + c;
                        clog_store_scalar(a->hop_nn, dtype, out_idx, ov);
                    } else {
                        int raw = s_i - 9;
                        int pair = raw / 4;
                        int enc = raw % 4;
                        int comb = enc == 0 ? 0 :
                                   enc == 1 ? 3 :
                                   enc == 2 ? 1 : 2;
                        int64_t dir = (int64_t)comb * 6 + pair;
                        out_idx = ((dir * E + out) * E + in) * a->cvol + c;
                        clog_store_scalar(a->hop_diag, dtype, out_idx, ov);
                    }
                }
            }
        }
    }
}

void qsw_mg_tagged_demux_slave(void *argp)
{
    QswMgTaggedDemuxArgs *a = (QswMgTaggedDemuxArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (a->dtype != 2 && a->dtype != 3) {
        if (tid == 0) a->error = 1;
        return;
    }
    mgtd_run(a, tid);
}

static void mgc_wide_fix_run(QswMgCoarseFixArgs *a, int tid)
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
    static const int pairs[6][2] = {
        {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
    };
    const int dtype = a->dtype;
    const int E = a->E;
    const int X = a->dims[0], Y = a->dims[1];
    const int Z = a->dims[2], T = a->dims[3];
    const int Ye = Y + 2, Ze = Z + 2, Te = T + 2;
    const int64_t vol = a->vol;
    int64_t site;
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0 ||
        (dtype != 2 && dtype != 3)) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (site = tid; site < vol; site += 64) {
        int x = (int)(site / ((int64_t)Y * Z * T));
        int rem = (int)(site - (int64_t)x * Y * Z * T);
        int y = rem / (Z * T);
        rem -= y * Z * T;
        int z = rem / T;
        int t = rem - z * T;
        int coords[4];
        int boundary = 0, dim, slot, r, c;
        coords[0] = x; coords[1] = y; coords[2] = z; coords[3] = t;
        for (dim = 0; dim < 4; ++dim) {
            if (a->grid[dim] > 1 &&
                (coords[dim] == 0 || coords[dim] == a->dims[dim] - 1)) {
                boundary = 1;
                break;
            }
        }
        if (!boundary) continue;
        for (slot = 0; slot < 33; ++slot) {
            int crosses = 0, ec[4], wc[4];
            int64_t esite, wsite;
            for (dim = 0; dim < 4; ++dim) {
                int nc = coords[dim] + shifts[slot][dim];
                if (a->grid[dim] > 1 &&
                    (nc < 0 || nc >= a->dims[dim]))
                    crosses = 1;
                ec[dim] = coords[dim] + 1 + shifts[slot][dim];
                wc[dim] = (nc + a->dims[dim]) % a->dims[dim];
            }
            if (!crosses) continue;
            esite = (((int64_t)ec[0] * Ye + ec[1]) * Ze + ec[2]) * Te + ec[3];
            wsite = (((int64_t)wc[0] * Y + wc[1]) * Z + wc[2]) * T + wc[3];
            for (r = 0; r < E; ++r) {
                qsw_acc delta = st_make(0.0, 0.0);
                for (c = 0; c < E; ++c) {
                    int64_t ci;
                    qsw_acc coef;
                    if (slot >= 1 && slot <= 8) {
                        int raw = slot - 1;
                        int d = raw / 2;
                        int pm = raw % 2;
                        ci = (((int64_t)(pm * 4 + d) * E + r) * E + c) *
                             vol + site;
                        coef = clog_load_scalar(a->hop_nn, dtype, ci);
                    } else {
                        int d1 = -1, d2 = -1, pair = -1, p_i;
                        int s1i, s2i;
                        for (dim = 0; dim < 4; ++dim)
                            if (shifts[slot][dim] != 0) {
                                if (d1 < 0) d1 = dim;
                                else d2 = dim;
                            }
                        for (p_i = 0; p_i < 6; ++p_i) {
                            if (pairs[p_i][0] == d1 && pairs[p_i][1] == d2) {
                                pair = p_i;
                                break;
                            }
                        }
                        s1i = shifts[slot][d1] < 0 ? 1 : 0;
                        s2i = shifts[slot][d2] < 0 ? 1 : 0;
                        ci = (((int64_t)(s1i * 2 + s2i) * 6 + pair) * E + r) *
                             E + c;
                        ci = ci * vol + site;
                        coef = clog_load_scalar(a->hop_diag, dtype, ci);
                    }
                    {
                        qsw_acc ve = clog_load_scalar(
                            a->ext, dtype, (int64_t)c * a->ext_vol + esite);
                        qsw_acc vw = clog_load_scalar(
                            a->in, dtype, (int64_t)c * vol + wsite);
                        delta = st_add(delta, st_mul(
                            coef, st_sub(ve, vw)));
                    }
                }
                if (delta.re != 0.0 || delta.im != 0.0) {
                    qsw_acc cur = clog_load_scalar(
                        a->out, dtype, (int64_t)r * vol + site);
                    clog_store_scalar(a->out, dtype, (int64_t)r * vol + site,
                                      st_add(cur, delta));
                }
            }
        }
    }
}

void qsw_mg_wide_fix_slave(void *argp)
{
    QswMgCoarseFixArgs *a = (QswMgCoarseFixArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    mgc_wide_fix_run(a, tid);
}

void qsw_mg_transfer_slave(void *argp)
{
    QswMgTransferArgs *a = (QswMgTransferArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ok = 0;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    {
        int e_val = (a->e > 0) ? a->e : 12;
        if (elem > 0 && a->E > 0 && e_val > 0 && a->Xf > 0 &&
            a->Yf > 0 && a->Zf > 0 && a->Tf > 0 && a->Xc > 0 &&
            a->Yc > 0 && a->Zc > 0 && a->Tc > 0 &&
            a->Xf % a->Xc == 0 && a->Yf % a->Yc == 0 &&
            a->Zf % a->Zc == 0 && a->Tf % a->Tc == 0) {
            if (a->mode == 1) {
                int64_t bytes = ((int64_t)a->E * (a->Tc + a->Tf) +
                                 a->Tf) * elem;
                ok = (bytes <= QSW_LDM_POOL_BYTES);
            } else if (a->mode == 0) {
                int64_t nsp = (int64_t)(a->Xf / a->Xc) *
                              (a->Yf / a->Yc) * (a->Zf / a->Zc);
                int64_t bytes = ((int64_t)e_val * nsp * a->Tf +
                                 (int64_t)e_val * a->Tf) * elem +
                                ((int64_t)a->Tc * (int64_t)sizeof(qsw_acc) +
                                 (int64_t)a->Tc * elem + 16);
                ok = (bytes <= QSW_LDM_POOL_BYTES);
            }
        }
    }
    if (ok && a->dtype == 3) {
        mg_transfer_ldm_c128(a, tid);
    } else if (ok && a->dtype == 2) {
        mg_transfer_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        mg_transfer_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

static void mg_coarse_dslash_run(QswMgCoarseDslashArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, Lt = a->T;
    const int64_t vol = (int64_t)X * Y * Z * Lt;
    const int64_t total = (int64_t)E * vol;
    int64_t start = (total * tid) / 64;
    int64_t end = (total * (tid + 1)) / 64;
    int64_t idx;
    for (idx = start; idx < end; ++idx) {
        int E_out = (int)(idx / vol);
        int64_t site = idx - (int64_t)E_out * vol;
        int x = (int)(site / ((int64_t)Y * Z * Lt));
        int64_t r1 = site - (int64_t)x * Y * Z * Lt;
        int y = (int)(r1 / ((int64_t)Z * Lt));
        int64_t r2 = r1 - (int64_t)y * Z * Lt;
        int z = (int)(r2 / Lt);
        int t = (int)(r2 - (int64_t)z * Lt);
        qsw_acc sum = st_make(0.0, 0.0);
        int e;
        int64_t sit_base = ((int64_t)E_out * E) * vol + site;
        for (e = 0; e < E; ++e) {
            qsw_acc sv = clog_load_scalar(a->sitting, dtype,
                                          sit_base + (int64_t)e * vol);
            qsw_acc fv = clog_load_scalar(a->fermion_in, dtype,
                                          (int64_t)e * vol + site);
            sum = st_add(sum, st_mul(sv, fv));
        }
        {
            int dir;
            const int coords[4] = {x, y, z, t};
            const int dims[4] = {X, Y, Z, Lt};
            const int64_t offs[4] = {
                (int64_t)Y * Z * Lt, (int64_t)Z * Lt, Lt, 1
            };
            for (dir = 0; dir < 4; ++dir) {
                int coord = coords[dir];
                int dim = dims[dir];
                int64_t off = offs[dir];
                int fwd_coord = (coord + 1 == dim) ? 0 : coord + 1;
                int bwd_coord = (coord == 0) ? dim - 1 : coord - 1;
                int64_t fwd_site = site + (int64_t)(fwd_coord - coord) * off;
                int64_t bwd_site = site + (int64_t)(bwd_coord - coord) * off;
                int64_t hbase = ((int64_t)dir * E + E_out) * E * vol + site;
                int64_t hstride_dir = (int64_t)E * E * vol;
                int64_t hstride_pm = 4 * hstride_dir;
                for (e = 0; e < E; ++e) {
                    int64_t eoff = (int64_t)e * vol;
                    qsw_acc hp = clog_load_scalar(a->hopping, dtype,
                                                 hbase + eoff);
                    qsw_acc hm = clog_load_scalar(a->hopping, dtype,
                                                 hbase + hstride_pm + eoff);
                    qsw_acc fp = clog_load_scalar(a->fermion_in, dtype,
                                                 (int64_t)e * vol + fwd_site);
                    qsw_acc fm = clog_load_scalar(a->fermion_in, dtype,
                                                 (int64_t)e * vol + bwd_site);
                    sum = st_add(sum, st_mul(hp, fp));
                    sum = st_add(sum, st_mul(hm, fm));
                }
            }
        }
        clog_store_scalar(a->fermion_out, dtype, idx, sum);
    }
}

#define MGCD_LDM_NAME mg_coarse_dslash_ldm_c128
#define MGCD_LDM_T qsw_c128
#define MGCD_LDM_GET stout_get_c128
#define MGCD_LDM_SET stout_set_c128
#include "qsw_mg_coarse_dslash_ldm.h"
#undef MGCD_LDM_NAME
#undef MGCD_LDM_T
#undef MGCD_LDM_GET
#undef MGCD_LDM_SET

#define MGCD_LDM_NAME mg_coarse_dslash_ldm_c64
#define MGCD_LDM_T qsw_c64
#define MGCD_LDM_GET stout_get_c64
#define MGCD_LDM_SET stout_set_c64
#include "qsw_mg_coarse_dslash_ldm.h"
#undef MGCD_LDM_NAME
#undef MGCD_LDM_T
#undef MGCD_LDM_GET
#undef MGCD_LDM_SET

void qsw_mg_coarse_dslash_slave(void *argp)
{
    QswMgCoarseDslashArgs *a = (QswMgCoarseDslashArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, cap_ok;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    cap_ok = (elem > 0 && a->E > 0 && a->T > 0 &&
              (int64_t)(5 * a->E + 1) * a->T * elem <= QSW_LDM_POOL_BYTES);
    if (cap_ok && a->dtype == 3) {
        mg_coarse_dslash_ldm_c128(a, tid);
    } else if (cap_ok && a->dtype == 2) {
        mg_coarse_dslash_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        mg_coarse_dslash_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

static void mgw_shift_coords(int dir, int sign, int X, int Y, int Z,
                             int *x, int *y, int *z, int *dt)
{
    if (dir == 0) {
        int v = *x + sign;
        if (v < 0) v += X;
        if (v >= X) v -= X;
        *x = v;
    } else if (dir == 1) {
        int v = *y + sign;
        if (v < 0) v += Y;
        if (v >= Y) v -= Y;
        *y = v;
    } else if (dir == 2) {
        int v = *z + sign;
        if (v < 0) v += Z;
        if (v >= Z) v -= Z;
        *z = v;
    } else {
        *dt += sign;
    }
}

#define MGW_NAME mg_coarse_wide_ldm_c128
#define MGW_T qsw_c128
#define MGW_GET stout_get_c128
#define MGW_SET stout_set_c128
#define MGW_ACC_NAME mg_coarse_wide_acc_c128
#include "qsw_mg_coarse_wide_ldm.h"
#undef MGW_NAME
#undef MGW_T
#undef MGW_GET
#undef MGW_SET
#undef MGW_ACC_NAME

#define MGW_NAME mg_coarse_wide_ldm_c64
#define MGW_T qsw_c64
#define MGW_GET stout_get_c64
#define MGW_SET stout_set_c64
#define MGW_ACC_NAME mg_coarse_wide_acc_c64
#include "qsw_mg_coarse_wide_ldm.h"
#undef MGW_NAME
#undef MGW_T
#undef MGW_GET
#undef MGW_SET
#undef MGW_ACC_NAME

void qsw_mg_coarse_wide_slave(void *argp)
{
    QswMgCoarseWideArgs *a = (QswMgCoarseWideArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (a->dtype == 3) {
        mg_coarse_wide_ldm_c128(a, tid);
    } else if (a->dtype == 2) {
        mg_coarse_wide_ldm_c64(a, tid);
    } else if (tid == 0) {
        a->error = 2;
    }
}

#define MGORTHO_NAME mg_ortho_ldm_c128
#define MGORTHO_T qsw_c128
#define MGORTHO_GET stout_get_c128
#define MGORTHO_SET stout_set_c128
#include "qsw_mg_ortho_ldm.h"
#undef MGORTHO_NAME
#undef MGORTHO_T
#undef MGORTHO_GET
#undef MGORTHO_SET

#define MGORTHO_NAME mg_ortho_ldm_c64
#define MGORTHO_T qsw_c64
#define MGORTHO_GET stout_get_c64
#define MGORTHO_SET stout_set_c64
#include "qsw_mg_ortho_ldm.h"
#undef MGORTHO_NAME
#undef MGORTHO_T
#undef MGORTHO_GET
#undef MGORTHO_SET

void qsw_mg_ortho_slave(void *argp)
{
    QswMgOrthoArgs *a = (QswMgOrthoArgs *)argp;
    int tid = (int)CRTS_tid;
    if (tid < 0 || tid >= 64) return;
    if (a->dtype == 3) {
        mg_ortho_ldm_c128(a, tid);
    } else if (a->dtype == 2) {
        mg_ortho_ldm_c64(a, tid);
    } else if (tid == 0) {
        a->error = 2;
    }
}

/* Strict-MG parity transfer: scalar fallback when the LDM working set for a
 * block exceeds the private 96 KiB pool.  Uses the same compact half-site
 * mapping as the LDM kernels. */
static void sg_transfer_run(QswMgStrictTransferArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int E = a->E, e = a->e;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int Ht = Tf / 2;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int nsp = bx * by * bz;
    const int64_t spatial_count = (int64_t)Xf * Yf * Zf;
    const int64_t fvol = spatial_count * Ht;
    const int64_t ffull = spatial_count * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    const void *null_b = a->null_vecs;
    if (a->mode == 1) {
        int64_t spatial;
        for (spatial = tid; spatial < spatial_count; spatial += 64) {
            int xf = (int)((spatial / ((int64_t)Yf * Zf)) % Xf);
            int yf = (int)((spatial / Zf) % Yf);
            int zf = (int)(spatial % Zf);
            int xc = xf / bx, yc = yf / by, zc = zf / bz;
            int64_t cs = ((int64_t)(xc * Yc + yc) * Zc + zc) * Tc;
            int bit = a->parity ^ ((xf + yf + zf) & 1);
            int comp, th, i;
            for (comp = 0; comp < e; ++comp) {
                for (th = 0; th < Ht; ++th) {
                    int tf = 2 * th + bit;
                    int tc = tf / bt;
                    qsw_acc sum = st_make(0.0, 0.0);
                    for (i = 0; i < E; ++i) {
                        int64_t ni = (int64_t)i * e * ffull +
                                     (int64_t)comp * ffull +
                                     spatial * Tf + tf;
                        qsw_acc nv = clog_load_scalar(null_b, dtype, ni);
                        qsw_acc cv = clog_load_scalar(
                            a->coarse_in, dtype, (int64_t)i * cvol + cs + tc);
                        sum = st_add(sum, st_mul(nv, cv));
                    }
                    clog_store_scalar(a->fine_out, dtype,
                                      (int64_t)comp * fvol + spatial * Ht + th,
                                      sum);
                }
            }
        }
        return;
    }
    if (a->mode == 0) {
        int64_t nblk = (int64_t)Xc * Yc * Zc;
        int64_t blk;
        for (blk = tid; blk < nblk; blk += 64) {
            int zc = (int)(blk % Zc);
            int yc = (int)((blk / Zc) % Yc);
            int xc = (int)(blk / ((int64_t)Zc * Yc));
            int64_t cbase = (int64_t)((xc * Yc + yc) * Zc + zc) * Tc;
            int i, tc, sp, comp, th;
            for (i = 0; i < E; ++i) {
                for (tc = 0; tc < Tc; ++tc) {
                    qsw_acc sum = st_make(0.0, 0.0);
                    for (sp = 0; sp < nsp; ++sp) {
                        int dx = sp / (by * bz);
                        int dy = (sp / bz) % by;
                        int dz = sp % bz;
                        int xf = xc * bx + dx;
                        int yf = yc * by + dy;
                        int zf = zc * bz + dz;
                        int64_t spatial =
                            ((int64_t)(xf * Yf + yf) * Zf + zf);
                        int bit = a->parity ^ ((xf + yf + zf) & 1);
                        for (comp = 0; comp < e; ++comp) {
                            for (th = 0; th < Ht; ++th) {
                                int tf = 2 * th + bit;
                                if (tf / bt != tc) continue;
                                int64_t ni = (int64_t)i * e * ffull +
                                             (int64_t)comp * ffull +
                                             spatial * Tf + tf;
                                int64_t fi = (int64_t)comp * fvol +
                                             spatial * Ht + th;
                                qsw_acc nv = clog_load_scalar(null_b, dtype, ni);
                                qsw_acc fv = clog_load_scalar(a->fine_in,
                                                              dtype, fi);
                                sum = st_add(
                                    sum, st_mul(st_conj(nv), fv));
                            }
                        }
                    }
                    clog_store_scalar(a->coarse_out, dtype,
                                      (int64_t)i * cvol + cbase + tc, sum);
                }
            }
        }
        return;
    }
    a->error = 2;
}

#define SGT_LDM_NAME mg_strict_transfer_ldm_c128
#define SGT_LDM_T qsw_c128
#define SGT_LDM_GET stout_get_c128
#define SGT_LDM_SET stout_set_c128
#include "qsw_mg_strict_transfer_ldm.h"
#undef SGT_LDM_NAME
#undef SGT_LDM_T
#undef SGT_LDM_GET
#undef SGT_LDM_SET

#define SGT_LDM_NAME mg_strict_transfer_ldm_c64
#define SGT_LDM_T qsw_c64
#define SGT_LDM_GET stout_get_c64
#define SGT_LDM_SET stout_set_c64
#include "qsw_mg_strict_transfer_ldm.h"
#undef SGT_LDM_NAME
#undef SGT_LDM_T
#undef SGT_LDM_GET
#undef SGT_LDM_SET

void qsw_mg_strict_transfer_slave(void *argp)
{
    QswMgStrictTransferArgs *a = (QswMgStrictTransferArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ok = 0;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    if (elem > 0 && a->E > 0 && a->e > 0 &&
        a->Xf > 0 && a->Yf > 0 && a->Zf > 0 && a->Tf > 0 &&
        a->Xc > 0 && a->Yc > 0 && a->Zc > 0 && a->Tc > 0 &&
        (a->Tf & 1) == 0 && a->Xf % a->Xc == 0 && a->Yf % a->Yc == 0 &&
        a->Zf % a->Zc == 0 && a->Tf % a->Tc == 0) {
        int bx = a->Xf / a->Xc, by = a->Yf / a->Yc, bz = a->Zf / a->Zc;
        int Ht = a->Tf / 2;
        if (a->mode == 1) {
            int64_t bytes = ((int64_t)a->E * a->Tc +
                             (int64_t)a->E * a->Tf + Ht) * elem;
            ok = (bytes <= QSW_LDM_POOL_BYTES);
        } else if (a->mode == 0) {
            int64_t nsp = (int64_t)bx * by * bz;
            int64_t bytes = ((int64_t)a->e * nsp * Ht +
                             (int64_t)a->e * a->Tf) * elem +
                            ((int64_t)a->Tc * (int64_t)sizeof(qsw_acc) +
                             (int64_t)a->Tc * elem + 16);
            ok = (bytes <= QSW_LDM_POOL_BYTES);
        }
    }
    if (ok && a->dtype == 3) {
        mg_strict_transfer_ldm_c128(a, tid);
    } else if (ok && a->dtype == 2) {
        mg_strict_transfer_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        sg_transfer_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

/* Strict-MG coarse operator scalar fallback (when LDM cap is exceeded). */
static void strict_coarse_run(QswMgStrictCoarseArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int64_t vol = (int64_t)X * Y * Z * T;
    const int64_t total = (int64_t)E * vol;
    int64_t start = (total * tid) / 64;
    int64_t end = (total * (tid + 1)) / 64;
    int64_t idx;
    for (idx = start; idx < end; ++idx) {
        int row = (int)(idx / vol);
        int64_t site = idx - (int64_t)row * vol;
        int x = (int)(site / ((int64_t)Y * Z * T));
        int64_t r1 = site - (int64_t)x * Y * Z * T;
        int y = (int)(r1 / ((int64_t)Z * T));
        int64_t r2 = r1 - (int64_t)y * Z * T;
        int z = (int)(r2 / T);
        int t = (int)(r2 - (int64_t)z * T);
        qsw_acc sum = st_make(0.0, 0.0);
        int col, dim;
        if (a->onsite_index >= 0) {
            int64_t on_base =
                (((int64_t)a->onsite_index * E + row) * E) * vol + site;
            for (col = 0; col < E; ++col) {
                qsw_acc ov = clog_load_scalar(
                    a->onsite, dtype, on_base + (int64_t)col * vol);
                qsw_acc iv = clog_load_scalar(
                    a->fermion_in, dtype, (int64_t)col * vol + site);
                sum = st_add(sum, st_mul(ov, iv));
            }
        }
        {
            const int coords[4] = {x, y, z, t};
            const int dims[4] = {X, Y, Z, T};
            for (dim = 0; dim < 4; ++dim) {
                int coord = coords[dim];
                int dimsz = dims[dim];
                int fwd = (coord + 1 == dimsz) ? 0 : coord + 1;
                int bwd = (coord == 0) ? dimsz - 1 : coord - 1;
                int64_t fsite = site + (int64_t)(fwd - coord) *
                    ((dim == 0) ? (int64_t)Y * Z * T :
                     (dim == 1) ? (int64_t)Z * T :
                     (dim == 2) ? (int64_t)T : 1);
                int64_t bsite = site + (int64_t)(bwd - coord) *
                    ((dim == 0) ? (int64_t)Y * Z * T :
                     (dim == 1) ? (int64_t)Z * T :
                     (dim == 2) ? (int64_t)T : 1);
                for (col = 0; col < E; ++col) {
                    int64_t f_link =
                        ((((int64_t)(0 * 4 + dim) * E + row) * E + col) *
                         vol + site);
                    int64_t b_link =
                        ((((int64_t)(1 * 4 + dim) * E + col) * E + row) *
                         vol + bsite);
                    qsw_acc hv = clog_load_scalar(
                        a->links, dtype, f_link);
                    qsw_acc fv = clog_load_scalar(
                        a->fermion_in, dtype, (int64_t)col * vol + fsite);
                    qsw_acc bv = clog_load_scalar(
                        a->links, dtype, b_link);
                    qsw_acc mv = clog_load_scalar(
                        a->fermion_in, dtype, (int64_t)col * vol + bsite);
                    sum = st_add(sum, st_mul(hv, fv));
                    sum = st_add(sum, st_mul(st_conj(bv), mv));
                }
            }
        }
        clog_store_scalar(a->fermion_out, dtype, idx, sum);
    }
}

#define MGC_LDM_NAME mg_strict_coarse_ldm_c128
#define MGC_LDM_T qsw_c128
#define MGC_LDM_GET stout_get_c128
#define MGC_LDM_SET stout_set_c128
#include "qsw_mg_strict_coarse_ldm.h"
#undef MGC_LDM_NAME
#undef MGC_LDM_T
#undef MGC_LDM_GET
#undef MGC_LDM_SET

#define MGC_LDM_NAME mg_strict_coarse_ldm_c64
#define MGC_LDM_T qsw_c64
#define MGC_LDM_GET stout_get_c64
#define MGC_LDM_SET stout_set_c64
#include "qsw_mg_strict_coarse_ldm.h"
#undef MGC_LDM_NAME
#undef MGC_LDM_T
#undef MGC_LDM_GET
#undef MGC_LDM_SET

void qsw_mg_strict_coarse_slave(void *argp)
{
    QswMgStrictCoarseArgs *a = (QswMgStrictCoarseArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ok = 0;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    if (elem > 0 && a->E > 0 && a->X > 0 && a->Y > 0 &&
        a->Z > 0 && a->T > 0) {
        ok = ((int64_t)(5 * a->E + 1) * a->T * elem <= QSW_LDM_POOL_BYTES);
    }
    if (ok && a->dtype == 3) {
        mg_strict_coarse_ldm_c128(a, tid);
    } else if (ok && a->dtype == 2) {
        mg_strict_coarse_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        strict_coarse_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

/* Strict-MG onsite full-field -> compact parity scalar fallback. */
static void strict_onsite_run(QswMgStrictOnsiteArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int Ht = T / 2;
    const int64_t spatial_count = (int64_t)X * Y * Z;
    const int64_t vol = spatial_count * T;
    const int64_t half_vol = spatial_count * Ht;
    const int64_t total = (int64_t)E * half_vol;
    int64_t start = (total * tid) / 64;
    int64_t end = (total * (tid + 1)) / 64;
    int64_t idx;
    for (idx = start; idx < end; ++idx) {
        int row = (int)(idx / half_vol);
        int64_t hs = idx - (int64_t)row * half_vol;
        int64_t spatial = hs / Ht;
        int th = (int)(hs - spatial * Ht);
        int z = (int)(spatial % Z);
        int y = (int)((spatial / Z) % Y);
        int x = (int)(spatial / ((int64_t)Y * Z));
        int t = 2 * th + (a->parity ^ ((x + y + z) & 1));
        int64_t full_site = spatial * T + t;
        qsw_acc sum = st_make(0.0, 0.0);
        int col;
        for (col = 0; col < E; ++col) {
            int64_t on_idx =
                (((int64_t)a->onsite_index * E + row) * E + col) * vol +
                full_site;
            qsw_acc ov = clog_load_scalar(a->onsite, dtype, on_idx);
            qsw_acc iv = clog_load_scalar(
                a->full_in, dtype, (int64_t)col * vol + full_site);
            sum = st_add(sum, st_mul(ov, iv));
        }
        clog_store_scalar(a->compact_out, dtype, idx, sum);
    }
}

/* Strict-MG join scalar fallback. */
static void strict_join_run(QswMgStrictJoinArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int Ht = T / 2;
    const int64_t vol = (int64_t)X * Y * Z * T;
    const int64_t half_vol = (int64_t)X * Y * Z * Ht;
    const int64_t total = (int64_t)E * vol;
    int64_t start = (total * tid) / 64;
    int64_t end = (total * (tid + 1)) / 64;
    int64_t idx;
    for (idx = start; idx < end; ++idx) {
        int comp = (int)(idx / vol);
        int64_t site = idx - (int64_t)comp * vol;
        int x = (int)(site / ((int64_t)Y * Z * T));
        int64_t r1 = site - (int64_t)x * Y * Z * T;
        int y = (int)(r1 / ((int64_t)Z * T));
        int64_t r2 = r1 - (int64_t)y * Z * T;
        int z = (int)(r2 / T);
        int t = (int)(r2 - (int64_t)z * T);
        int64_t hs = ((int64_t)(x * Y + y) * Z + z) * Ht + t / 2;
        int64_t cidx = (int64_t)comp * half_vol + hs;
        const void *src = (((x + y + z + t) & 1) == a->target_parity)
            ? a->target : a->other;
        clog_store_scalar(a->full_out, dtype, idx,
                          clog_load_scalar(src, dtype, cidx));
    }
}

/* Strict-MG compact hopping scalar fallback. */
static void strict_hop_run(QswMgStrictHopArgs *a, int tid)
{
    const int dtype = a->dtype;
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int Ht = T / 2;
    const int64_t spatial_count = (int64_t)X * Y * Z;
    const int64_t vol = spatial_count * T;
    const int64_t half_vol = spatial_count * Ht;
    const int64_t total = (int64_t)E * half_vol;
    int64_t start = (total * tid) / 64;
    int64_t end = (total * (tid + 1)) / 64;
    int64_t idx;
    for (idx = start; idx < end; ++idx) {
        int row = (int)(idx / half_vol);
        int64_t hs = idx - (int64_t)row * half_vol;
        int64_t spatial = hs / Ht;
        int th = (int)(hs - spatial * Ht);
        int z = (int)(spatial % Z);
        int y = (int)((spatial / Z) % Y);
        int x = (int)(spatial / ((int64_t)Y * Z));
        int bit = a->target_parity ^ ((x + y + z) & 1);
        int t = 2 * th + bit;
        int64_t site = spatial * T + t;
        qsw_acc sum = st_make(0.0, 0.0);
        int dim, col;
        const int coords[4] = {x, y, z, t};
        const int dims[4] = {X, Y, Z, T};
        for (dim = 0; dim < 4; ++dim) {
            int fcoord = (coords[dim] + 1 == dims[dim])
                ? 0 : coords[dim] + 1;
            int bcoord = (coords[dim] == 0)
                ? dims[dim] - 1 : coords[dim] - 1;
            int fxyz[4] = {x, y, z, t};
            int bxyz[4] = {x, y, z, t};
            int64_t fspatial, bspatial;
            int64_t fsite, bsite;
            fxyz[dim] = fcoord;
            bxyz[dim] = bcoord;
            fspatial = ((int64_t)(fxyz[0] * Y + fxyz[1]) * Z + fxyz[2]);
            bspatial = ((int64_t)(bxyz[0] * Y + bxyz[1]) * Z + bxyz[2]);
            fsite = fspatial * T + fxyz[3];
            bsite = bspatial * T + bxyz[3];
            for (col = 0; col < E; ++col) {
                int64_t f_link =
                    ((((int64_t)(0 * 4 + dim) * E + row) * E + col) * vol) +
                    site;
                int64_t b_link =
                    ((((int64_t)(1 * 4 + dim) * E + col) * E + row) * vol) +
                    bsite;
                int64_t f_compact = (int64_t)col * half_vol +
                    fspatial * Ht + fxyz[3] / 2;
                int64_t b_compact = (int64_t)col * half_vol +
                    bspatial * Ht + bxyz[3] / 2;
                qsw_acc hv = clog_load_scalar(a->links, dtype, f_link);
                qsw_acc fv = clog_load_scalar(a->in, dtype, f_compact);
                qsw_acc bv = clog_load_scalar(a->links, dtype, b_link);
                qsw_acc mv = clog_load_scalar(a->in, dtype, b_compact);
                sum = st_add(sum, st_mul(hv, fv));
                sum = st_add(sum, st_mul(st_conj(bv), mv));
            }
        }
        if (a->base_present) {
            qsw_acc bv = clog_load_scalar(a->base, dtype, idx);
            sum = st_sub(bv, sum);
        }
        clog_store_scalar(a->out, dtype, idx, sum);
    }
}

#define SONS_LDM_NAME mg_strict_onsite_ldm_c128
#define SONS_LDM_T qsw_c128
#define SONS_LDM_GET stout_get_c128
#define SONS_LDM_SET stout_set_c128
#include "qsw_mg_strict_onsite_ldm.h"
#undef SONS_LDM_NAME
#undef SONS_LDM_T
#undef SONS_LDM_GET
#undef SONS_LDM_SET

#define SONS_LDM_NAME mg_strict_onsite_ldm_c64
#define SONS_LDM_T qsw_c64
#define SONS_LDM_GET stout_get_c64
#define SONS_LDM_SET stout_set_c64
#include "qsw_mg_strict_onsite_ldm.h"
#undef SONS_LDM_NAME
#undef SONS_LDM_T
#undef SONS_LDM_GET
#undef SONS_LDM_SET

void qsw_mg_strict_onsite_slave(void *argp)
{
    QswMgStrictOnsiteArgs *a = (QswMgStrictOnsiteArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ok = 0;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    if (elem > 0 && a->E > 0 && a->X > 0 && a->Y > 0 &&
        a->Z > 0 && a->T > 0 && (a->T & 1) == 0) {
        ok = ((int64_t)(2 * a->E * a->T + a->T / 2) * elem <=
              QSW_LDM_POOL_BYTES);
    }
    if (ok && a->dtype == 3) {
        mg_strict_onsite_ldm_c128(a, tid);
    } else if (ok && a->dtype == 2) {
        mg_strict_onsite_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        strict_onsite_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

#define SJOIN_LDM_NAME mg_strict_join_ldm_c128
#define SJOIN_LDM_T qsw_c128
#define SJOIN_LDM_GET stout_get_c128
#define SJOIN_LDM_SET stout_set_c128
#include "qsw_mg_strict_join_ldm.h"
#undef SJOIN_LDM_NAME
#undef SJOIN_LDM_T
#undef SJOIN_LDM_GET
#undef SJOIN_LDM_SET

#define SJOIN_LDM_NAME mg_strict_join_ldm_c64
#define SJOIN_LDM_T qsw_c64
#define SJOIN_LDM_GET stout_get_c64
#define SJOIN_LDM_SET stout_set_c64
#include "qsw_mg_strict_join_ldm.h"
#undef SJOIN_LDM_NAME
#undef SJOIN_LDM_T
#undef SJOIN_LDM_GET
#undef SJOIN_LDM_SET

void qsw_mg_strict_join_slave(void *argp)
{
    QswMgStrictJoinArgs *a = (QswMgStrictJoinArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ok = 0;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    if (elem > 0 && a->E > 0 && a->X > 0 && a->Y > 0 &&
        a->Z > 0 && a->T > 0 && (a->T & 1) == 0) {
        int Ht = a->T / 2;
        ok = ((int64_t)(2 * a->E * Ht + a->E * a->T) * elem <=
              QSW_LDM_POOL_BYTES);
    }
    if (ok && a->dtype == 3) {
        mg_strict_join_ldm_c128(a, tid);
    } else if (ok && a->dtype == 2) {
        mg_strict_join_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        strict_join_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}

#define SHOP_LDM_NAME mg_strict_hop_ldm_c128
#define SHOP_LDM_T qsw_c128
#define SHOP_LDM_GET stout_get_c128
#define SHOP_LDM_SET stout_set_c128
#include "qsw_mg_strict_hop_ldm.h"
#undef SHOP_LDM_NAME
#undef SHOP_LDM_T
#undef SHOP_LDM_GET
#undef SHOP_LDM_SET

#define SHOP_LDM_NAME mg_strict_hop_ldm_c64
#define SHOP_LDM_T qsw_c64
#define SHOP_LDM_GET stout_get_c64
#define SHOP_LDM_SET stout_set_c64
#include "qsw_mg_strict_hop_ldm.h"
#undef SHOP_LDM_NAME
#undef SHOP_LDM_T
#undef SHOP_LDM_GET
#undef SHOP_LDM_SET

void qsw_mg_strict_hop_slave(void *argp)
{
    QswMgStrictHopArgs *a = (QswMgStrictHopArgs *)argp;
    int tid = (int)CRTS_tid;
    int elem, ok = 0;
    if (tid < 0 || tid >= 64) return;
    elem = (a->dtype == 3) ? 16 : (a->dtype == 2) ? 8 : 0;
    if (elem > 0 && a->E > 0 && a->X > 0 && a->Y > 0 &&
        a->Z > 0 && a->T > 0 && (a->T & 1) == 0) {
        int Ht = a->T / 2;
        ok = ((int64_t)(3 * a->E * Ht + 2 * a->E * a->T + Ht) * elem <=
              QSW_LDM_POOL_BYTES);
    }
    if (ok && a->dtype == 3) {
        mg_strict_hop_ldm_c128(a, tid);
    } else if (ok && a->dtype == 2) {
        mg_strict_hop_ldm_c64(a, tid);
    } else if (a->dtype == 2 || a->dtype == 3) {
        strict_hop_run(a, tid);
    } else if (tid == 0) {
        a->error = 1;
    }
}
