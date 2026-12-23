/*
 * sw_slave.c — Sunway slave-core contraction kernels for pyqsw.einsum.
 *
 * The host bridge spawns these two entry points with athread_spawn() and
 * joins with athread_join().  The work is split over the 64 slave cores by
 * output flat index; each slave accumulates its output elements directly from
 * the row-major input buffers and writes the result back to the output buffer.
 *
 * Supported dtypes (same layout as numpy):
 *   complex128  -> struct { double re, im; }  (16 bytes, little-endian order)
 *   complex64   -> struct { float  re, im; }  ( 8 bytes)
 *   float64     -> double
 *   float32     -> float
 *
 * The kernel handles arbitrary label order/permutation, reductions over any
 * index not present in the output, outer products and batched matrix products.
 * It is the first correctness-oriented SW backend; later optimization stages
 * can add tiled LDM/DMA and SIMD variants behind the same ABI.
 */
#include <crts.h>
#include <string.h>

#include "sw_internal.h"

static int label_in_list(int32_t label, const int32_t *labels, int32_t n)
{
    int i;
    for (i = 0; i < n; ++i) {
        if (labels[i] == label) return 1;
    }
    return 0;
}

static int find_label(int32_t label, const int32_t *labels, int32_t n)
{
    int i;
    for (i = 0; i < n; ++i) {
        if (labels[i] == label) return i;
    }
    return -1;
}

/*
 * Pair (binary) contraction:
 *   out[o...] = sum over axes absent from output of a[...] * b[...]
 *
 * The per-slave outer odometer walks a contiguous chunk of output flat
 * indices, maintaining base offsets into a and b.  Sum dimensions are shared
 * axes present in both inputs and absent from output, plus axes present in
 * only one input and absent from output.
 */
#define DEFINE_PAIR_RUN(NAME, T, ACC_STMT)                                      \
static void NAME(const SwKernelArgs *k, int64_t start, int64_t end)             \
{                                                                               \
    const T *a = (const T *)k->a;                                               \
    const T *b = (const T *)k->b;                                               \
    T *out = (T *)k->out;                                                       \
    int32_t ocoord[SW_MAX_RANK];                                                \
    int32_t sum_coord[SW_MAX_RANK];                                             \
    int64_t a_base = 0, b_base = 0;                                             \
    int64_t aout_step[SW_MAX_RANK];                                             \
    int64_t bout_step[SW_MAX_RANK];                                             \
    int64_t sum_size[SW_MAX_RANK];                                              \
    int64_t sum_step_a[SW_MAX_RANK];                                            \
    int64_t sum_step_b[SW_MAX_RANK];                                            \
    int32_t nsum = 0;                                                           \
    int32_t i, j, d;                                                            \
    int64_t rem = start;                                                        \
    int64_t total_sum = 1;                                                      \
    int64_t oi;                                                                 \
                                                                                \
    for (i = 0; i < k->orank; ++i) {                                            \
        ocoord[i] = (int32_t)(rem / k->ostride[i]);                             \
        rem %= k->ostride[i];                                                   \
    }                                                                           \
    for (i = 0; i < k->orank; ++i) {                                            \
        int pa = find_label(k->olabels[i], k->alabels, k->arank);               \
        int pb = find_label(k->olabels[i], k->blabels, k->brank);               \
        aout_step[i] = (pa >= 0) ? k->astride[pa] : 0;                          \
        bout_step[i] = (pb >= 0) ? k->bstride[pb] : 0;                          \
        a_base += (int64_t)ocoord[i] * aout_step[i];                            \
        b_base += (int64_t)ocoord[i] * bout_step[i];                            \
    }                                                                           \
    /* Shared sum axes first (present in both a and b). */                     \
    for (i = 0; i < k->arank; ++i) {                                            \
        int32_t lab = k->alabels[i];                                            \
        int pb;                                                                 \
        if (label_in_list(lab, k->olabels, k->orank)) continue;                 \
        pb = find_label(lab, k->blabels, k->brank);                             \
        sum_size[nsum] = k->ashape[i];                                          \
        sum_step_a[nsum] = k->astride[i];                                       \
        sum_step_b[nsum] = (pb >= 0) ? k->bstride[pb] : 0;                      \
        if (pb >= 0 && k->bshape[pb] != k->ashape[i]) return;                   \
        nsum++;                                                                 \
    }                                                                           \
    /* Sum axes present only in b. */                                          \
    for (j = 0; j < k->brank; ++j) {                                            \
        int32_t lab = k->blabels[j];                                            \
        if (label_in_list(lab, k->olabels, k->orank)) continue;                 \
        if (find_label(lab, k->alabels, k->arank) >= 0) continue;               \
        sum_size[nsum] = k->bshape[j];                                          \
        sum_step_a[nsum] = 0;                                                   \
        sum_step_b[nsum] = k->bstride[j];                                       \
        nsum++;                                                                 \
    }                                                                           \
    for (d = 0; d < nsum; ++d) total_sum *= sum_size[d];                        \
    if (total_sum <= 0) total_sum = 0;                                          \
                                                                                \
    for (oi = start; oi < end; ++oi) {                                          \
        T acc;                                                                  \
        memset(&acc, 0, sizeof(acc));                                           \
        if (nsum == 0) {                                                        \
            T A = a[a_base];                                                    \
            T B = b[b_base];                                                    \
            ACC_STMT;                                                           \
        } else if (nsum == 1) {                                                 \
            int64_t pa = a_base, pb = b_base;                                   \
            int64_t s;                                                          \
            int64_t sa = sum_step_a[0], sb = sum_step_b[0];                     \
            for (s = 0; s < sum_size[0]; ++s) {                                 \
                T A = a[pa];                                                    \
                T B = b[pb];                                                    \
                ACC_STMT;                                                       \
                pa += sa;                                                       \
                pb += sb;                                                       \
            }                                                                   \
        } else {                                                                \
            int64_t oa = 0, ob = 0;                                             \
            int64_t s;                                                          \
            for (d = 0; d < nsum; ++d) sum_coord[d] = 0;                        \
            for (s = 0; s < total_sum; ++s) {                                   \
                T A = a[a_base + oa];                                           \
                T B = b[b_base + ob];                                           \
                ACC_STMT;                                                       \
                for (d = nsum - 1; d >= 0; --d) {                               \
                    sum_coord[d]++;                                             \
                    oa += sum_step_a[d];                                        \
                    ob += sum_step_b[d];                                        \
                    if (sum_coord[d] < (int32_t)sum_size[d]) break;             \
                    oa -= sum_size[d] * sum_step_a[d];                          \
                    ob -= sum_size[d] * sum_step_b[d];                          \
                    sum_coord[d] = 0;                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        out[oi] = acc;                                                          \
        for (d = k->orank - 1; d >= 0; --d) {                                   \
            ocoord[d]++;                                                        \
            a_base += aout_step[d];                                             \
            b_base += bout_step[d];                                             \
            if (ocoord[d] < (int32_t)k->oshape[d]) break;                       \
            a_base -= k->oshape[d] * aout_step[d];                              \
            b_base -= k->oshape[d] * bout_step[d];                              \
            ocoord[d] = 0;                                                      \
        }                                                                       \
    }                                                                           \
}

DEFINE_PAIR_RUN(run_pair_f64, double, acc += A * B)
DEFINE_PAIR_RUN(run_pair_f32, float, acc += A * B)
DEFINE_PAIR_RUN(run_pair_c128, sw_c128,
    acc.re += A.re * B.re - A.im * B.im;
    acc.im += A.re * B.im + A.im * B.re)
DEFINE_PAIR_RUN(run_pair_c64, sw_c64,
    acc.re += A.re * B.re - A.im * B.im;
    acc.im += A.re * B.im + A.im * B.re)

/*
 * Unary contraction: sum over input axes absent from output, applying the
 * permutation implied by the output label order.
 */
#define DEFINE_UNARY_RUN(NAME, T, ACC_STMT)                                     \
static void NAME(const SwKernelArgs *k, int64_t start, int64_t end)             \
{                                                                               \
    const T *a = (const T *)k->a;                                               \
    T *out = (T *)k->out;                                                       \
    int32_t ocoord[SW_MAX_RANK];                                                \
    int32_t sum_coord[SW_MAX_RANK];                                             \
    int64_t base = 0;                                                           \
    int64_t out_step[SW_MAX_RANK];                                              \
    int64_t sum_size[SW_MAX_RANK];                                              \
    int64_t sum_step[SW_MAX_RANK];                                              \
    int32_t nsum = 0;                                                           \
    int32_t i, d;                                                               \
    int64_t rem = start;                                                        \
    int64_t total_sum = 1;                                                      \
    int64_t oi;                                                                 \
                                                                                \
    for (i = 0; i < k->orank; ++i) {                                            \
        ocoord[i] = (int32_t)(rem / k->ostride[i]);                             \
        rem %= k->ostride[i];                                                   \
    }                                                                           \
    for (i = 0; i < k->orank; ++i) {                                            \
        int pa = find_label(k->olabels[i], k->alabels, k->arank);               \
        out_step[i] = (pa >= 0) ? k->astride[pa] : 0;                           \
        base += (int64_t)ocoord[i] * out_step[i];                               \
    }                                                                           \
    for (i = 0; i < k->arank; ++i) {                                            \
        int32_t lab = k->alabels[i];                                            \
        if (label_in_list(lab, k->olabels, k->orank)) continue;                 \
        sum_size[nsum] = k->ashape[i];                                          \
        sum_step[nsum] = k->astride[i];                                         \
        nsum++;                                                                 \
    }                                                                           \
    for (d = 0; d < nsum; ++d) total_sum *= sum_size[d];                        \
    if (total_sum <= 0) total_sum = 0;                                          \
                                                                                \
    for (oi = start; oi < end; ++oi) {                                          \
        T acc;                                                                  \
        memset(&acc, 0, sizeof(acc));                                           \
        if (nsum == 0) {                                                        \
            T A = a[base];                                                      \
            ACC_STMT;                                                           \
        } else if (nsum == 1) {                                                 \
            int64_t pa = base;                                                  \
            int64_t s;                                                          \
            for (s = 0; s < sum_size[0]; ++s) {                                 \
                T A = a[pa];                                                    \
                ACC_STMT;                                                       \
                pa += sum_step[0];                                              \
            }                                                                   \
        } else {                                                                \
            int64_t off = 0;                                                    \
            int64_t s;                                                          \
            for (d = 0; d < nsum; ++d) sum_coord[d] = 0;                        \
            for (s = 0; s < total_sum; ++s) {                                   \
                T A = a[base + off];                                            \
                ACC_STMT;                                                       \
                for (d = nsum - 1; d >= 0; --d) {                               \
                    sum_coord[d]++;                                             \
                    off += sum_step[d];                                         \
                    if (sum_coord[d] < (int32_t)sum_size[d]) break;             \
                    off -= sum_size[d] * sum_step[d];                           \
                    sum_coord[d] = 0;                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        out[oi] = acc;                                                          \
        for (d = k->orank - 1; d >= 0; --d) {                                   \
            ocoord[d]++;                                                        \
            base += out_step[d];                                                \
            if (ocoord[d] < (int32_t)k->oshape[d]) break;                       \
            base -= k->oshape[d] * out_step[d];                                 \
            ocoord[d] = 0;                                                      \
        }                                                                       \
    }                                                                           \
}

DEFINE_UNARY_RUN(run_unary_f64, double, acc += A)
DEFINE_UNARY_RUN(run_unary_f32, float, acc += A)
DEFINE_UNARY_RUN(run_unary_c128, sw_c128,
    acc.re += A.re;
    acc.im += A.im)
DEFINE_UNARY_RUN(run_unary_c64, sw_c64,
    acc.re += A.re;
    acc.im += A.im)

/* -------------------------------------------------------------------------
 * Tiled GEMM fast path for canonical [B,M,K] x [B,K,N] -> [B,M,N].
 *
 * Direct slave loads from host memory are very slow on SW; each slave stages
 * a 32x64 A tile, a 64x32 B tile and a 32x32 accumulator into its 256 KiB LDM
 * using blocking CRTS DMA, computes the tile in LDM, and DMA-writes the result
 * back.  The three buffers total 80 KiB even for complex128 (16 B/element).
 * ------------------------------------------------------------------------- */
#define SW_GEMM_TM 32
#define SW_GEMM_TN 32
#define SW_GEMM_TK 64
#define SW_GEMM_A_BYTES (SW_GEMM_TM * SW_GEMM_TK * 16)
#define SW_GEMM_B_BYTES (SW_GEMM_TK * SW_GEMM_TN * 16)
#define SW_GEMM_C_BYTES (SW_GEMM_TM * SW_GEMM_TN * 16)

__thread_local unsigned char sw_ldm_a[SW_GEMM_A_BYTES] __attribute__((aligned(64)));
__thread_local unsigned char sw_ldm_b[SW_GEMM_B_BYTES] __attribute__((aligned(64)));
__thread_local unsigned char sw_ldm_c[SW_GEMM_C_BYTES] __attribute__((aligned(64)));
/* Transpose staging: max(TM*TK, TN*TK, TN*TM) * 16 = 32 KiB. */
__thread_local unsigned char sw_ldm_tmp[SW_GEMM_A_BYTES] __attribute__((aligned(64)));

/* Copy rows x cols elements from a row-major host matrix into an LDM tile
 * whose row stride is dst_row_elems.  DMA requires 4-byte aligned lengths. */
static int dma_get_rows(void *dst, int dst_row_elems, const void *src,
                        int64_t src_row_elems, int rows, int cols, int elem)
{
    int r;
    int64_t total = (int64_t)rows * cols * elem;
    if (rows <= 0 || cols <= 0) return 0;
    if (dst_row_elems == cols) {
        if (src_row_elems == cols) {
            return CRTS_dma_get(dst, (void *)src, (int)total);
        }
        return CRTS_dma_get_stride(dst, (void *)src, (int)total,
                                   cols * elem,
                                   (int)((src_row_elems - cols) * elem));
    }
    for (r = 0; r < rows; ++r) {
        void *d = (char *)dst + (int64_t)r * dst_row_elems * elem;
        const char *s = (const char *)src + (int64_t)r * src_row_elems * elem;
        if (CRTS_dma_get(d, (void *)s, cols * elem) != 0) return 1;
    }
    return 0;
}

static int dma_put_rows(void *dst, int64_t dst_row_elems, const void *src,
                        int src_row_elems, int rows, int cols, int elem)
{
    int r;
    int64_t total = (int64_t)rows * cols * elem;
    if (rows <= 0 || cols <= 0) return 0;
    if (src_row_elems == cols) {
        if (dst_row_elems == cols) {
            return CRTS_dma_put(dst, (void *)src, (int)total);
        }
        return CRTS_dma_put_stride(dst, (void *)src, (int)total,
                                   cols * elem,
                                   (int)((dst_row_elems - cols) * elem));
    }
    for (r = 0; r < rows; ++r) {
        void *d = (char *)dst + (int64_t)r * dst_row_elems * elem;
        const char *s = (const char *)src + (int64_t)r * src_row_elems * elem;
        if (CRTS_dma_put(d, (void *)s, cols * elem) != 0) return 1;
    }
    return 0;
}

#define DEFINE_GEMM_RUN(NAME, T, MULACC)                                        \
static void NAME(SwKernelArgs *k, int tid)                                      \
{                                                                               \
    T *la = (T *)sw_ldm_a;                                                      \
    T *lb = (T *)sw_ldm_b;                                                      \
    T *lc = (T *)sw_ldm_c;                                                      \
    T *lt = (T *)sw_ldm_tmp;                                                    \
    const T *a = (const T *)k->a;                                               \
    const T *b = (const T *)k->b;                                               \
    T *out = (T *)k->out;                                                       \
    int64_t B = k->g_b, M = k->g_m, N = k->g_n, K = k->g_k;                     \
    int64_t tiles_m = (M + SW_GEMM_TM - 1) / SW_GEMM_TM;                        \
    int64_t tiles_n = (N + SW_GEMM_TN - 1) / SW_GEMM_TN;                        \
    int64_t tiles_mn = tiles_m * tiles_n;                                       \
    int64_t total_tiles = B * tiles_mn;                                         \
    int elem = (int)sizeof(T);                                                  \
    int64_t tile;                                                               \
    for (tile = tid; tile < total_tiles; tile += 64) {                          \
        int64_t bn = tile / tiles_mn;                                           \
        int64_t rem = tile % tiles_mn;                                          \
        int64_t mi = rem / tiles_n;                                             \
        int64_t ni = rem % tiles_n;                                             \
        int64_t m0 = mi * SW_GEMM_TM;                                           \
        int64_t n0 = ni * SW_GEMM_TN;                                           \
        int mlen = (int)((m0 + SW_GEMM_TM <= M) ? SW_GEMM_TM : (M - m0));       \
        int nlen = (int)((n0 + SW_GEMM_TN <= N) ? SW_GEMM_TN : (N - n0));       \
        int64_t k0;                                                             \
        int i, jj, kk, j;                                                       \
        memset(lc, 0, (size_t)mlen * SW_GEMM_TN * sizeof(T));                   \
        for (k0 = 0; k0 < K; k0 += SW_GEMM_TK) {                                \
            int klen = (int)((k0 + SW_GEMM_TK <= K) ? SW_GEMM_TK : (K - k0));   \
            if (!k->a_trans) {                                                  \
                const T *ap = a + (bn * M + m0) * K + k0;                       \
                if (dma_get_rows(la, SW_GEMM_TK, ap, K, mlen, klen, elem) != 0) {\
                    k->error = 1; return;                                       \
                }                                                               \
            } else {                                                            \
                /* A stored [B,K,M]: load klen rows of mlen columns. */         \
                const T *ap = a + (bn * K + k0) * M + m0;                       \
                if (dma_get_rows(la, SW_GEMM_TM, ap, M, klen, mlen, elem) != 0) {\
                    k->error = 1; return;                                       \
                }                                                               \
            }                                                                   \
            if (!k->b_trans) {                                                  \
                const T *bp = b + (bn * K + k0) * N + n0;                       \
                if (dma_get_rows(lb, SW_GEMM_TN, bp, N, klen, nlen, elem) != 0) {\
                    k->error = 1; return;                                       \
                }                                                               \
            } else {                                                            \
                /* B stored [B,N,K]: load nlen rows of klen cols into lt, then   \
                 * transpose into lb[k][n] (stride TN) for contiguous inner j. */\
                const T *bp = b + (bn * N + n0) * K + k0;                       \
                if (dma_get_rows(lt, SW_GEMM_TK, bp, K, nlen, klen, elem) != 0) {\
                    k->error = 1; return;                                       \
                }                                                               \
                for (jj = 0; jj < nlen; ++jj)                                   \
                    for (kk = 0; kk < klen; ++kk)                               \
                        lb[(int64_t)kk * SW_GEMM_TN + jj] =                     \
                            lt[(int64_t)jj * SW_GEMM_TK + kk];                  \
            }                                                                   \
            for (i = 0; i < mlen; ++i) {                                        \
                T *crow = lc + (int64_t)i * SW_GEMM_TN;                         \
                for (kk = 0; kk < klen; ++kk) {                                 \
                    T A = k->a_trans ? la[(int64_t)kk * SW_GEMM_TM + i]         \
                                     : la[(int64_t)i * SW_GEMM_TK + kk];        \
                    const T *brow = lb + (int64_t)kk * SW_GEMM_TN;              \
                    for (j = 0; j < nlen; ++j) {                                \
                        T B = brow[j];                                          \
                        MULACC;                                                 \
                    }                                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (!k->c_trans) {                                                      \
            T *cp = out + (bn * M + m0) * N + n0;                               \
            if (dma_put_rows(cp, N, lc, SW_GEMM_TN, mlen, nlen, elem) != 0) {   \
                k->error = 1; return;                                           \
            }                                                                   \
        } else {                                                                \
            /* Output stored [B,N,M]: transpose the tile into lt[n][m]. */      \
            T *cp = out + (bn * N + n0) * M + m0;                               \
            for (i = 0; i < mlen; ++i)                                          \
                for (j = 0; j < nlen; ++j)                                      \
                    lt[(int64_t)j * SW_GEMM_TM + i] =                           \
                        lc[(int64_t)i * SW_GEMM_TN + j];                        \
            if (dma_put_rows(cp, M, lt, SW_GEMM_TM, nlen, mlen, elem) != 0) {   \
                k->error = 1; return;                                           \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}

DEFINE_GEMM_RUN(run_gemm_f64, double, crow[j] += A * B)
DEFINE_GEMM_RUN(run_gemm_f32, float, crow[j] += A * B)
DEFINE_GEMM_RUN(run_gemm_c128, sw_c128,
    crow[j].re += A.re * B.re - A.im * B.im;
    crow[j].im += A.re * B.im + A.im * B.re)
DEFINE_GEMM_RUN(run_gemm_c64, sw_c64,
    crow[j].re += A.re * B.re - A.im * B.im;
    crow[j].im += A.re * B.im + A.im * B.re)

/* -------------------------------------------------------------------------
 * Elementwise (same-index multiply), outer product and split-K dot kernels.
 * These cover common non-GEMM equations that would otherwise fall back to
 * slow direct host-memory slave loops.
 * ------------------------------------------------------------------------- */

/* Elementwise: out[0..N) = a[0..N) * b[0..N), N = g_b. */
#define DEFINE_ELEMWISE_RUN(NAME, T, SET_Z)                                     \
static void NAME(SwKernelArgs *k, int tid)                                      \
{                                                                               \
    T *la = (T *)sw_ldm_a;                                                      \
    T *lb = (T *)sw_ldm_b;                                                      \
    const T *a = (const T *)k->a;                                               \
    const T *b = (const T *)k->b;                                               \
    T *out = (T *)k->out;                                                       \
    int64_t total = k->g_b;                                                     \
    int elem = (int)sizeof(T);                                                  \
    int chunk = (int)(SW_GEMM_A_BYTES / sizeof(T));                             \
    int64_t start = (total * tid) / 64;                                         \
    int64_t end = (total * (tid + 1)) / 64;                                     \
    int64_t pos = start;                                                        \
    while (pos < end) {                                                         \
        int len = (int)((end - pos < chunk) ? (end - pos) : chunk);             \
        int i;                                                                  \
        if (CRTS_dma_get(la, (void *)(a + pos), len * elem) != 0 ||             \
            CRTS_dma_get(lb, (void *)(b + pos), len * elem) != 0) {             \
            k->error = 1; return;                                               \
        }                                                                       \
        for (i = 0; i < len; ++i) {                                             \
            T x = la[i];                                                        \
            T y = lb[i];                                                        \
            SET_Z;                                                              \
            la[i] = z;                                                          \
        }                                                                       \
        if (CRTS_dma_put(out + pos, la, len * elem) != 0) {                     \
            k->error = 1; return;                                               \
        }                                                                       \
        pos += len;                                                             \
    }                                                                           \
}

DEFINE_ELEMWISE_RUN(run_elem_f64, double, double z = x * y)
DEFINE_ELEMWISE_RUN(run_elem_f32, float, float z = x * y)
DEFINE_ELEMWISE_RUN(run_elem_c128, sw_c128,
    sw_c128 z; z.re = x.re * y.re - x.im * y.im;
    z.im = x.re * y.im + x.im * y.re)
DEFINE_ELEMWISE_RUN(run_elem_c64, sw_c64,
    sw_c64 z; z.re = x.re * y.re - x.im * y.im;
    z.im = x.re * y.im + x.im * y.re)

/* Outer / broadcast product: out[b,m,n] = a[b,m] * b[b,n]. */
#define SW_OUTER_TM 16
#define SW_OUTER_TN 128
#define DEFINE_OUTER_RUN(NAME, T, SET_Z)                                        \
static void NAME(SwKernelArgs *k, int tid)                                      \
{                                                                               \
    T *la = (T *)sw_ldm_a;                                                      \
    T *lb = (T *)sw_ldm_b;                                                      \
    T *lo = (T *)sw_ldm_tmp;                                                    \
    const T *a = (const T *)k->a;                                               \
    const T *b = (const T *)k->b;                                               \
    T *out = (T *)k->out;                                                       \
    int64_t B = k->g_b, M = k->g_m, N = k->g_n;                                 \
    int64_t tiles_m = (M + SW_OUTER_TM - 1) / SW_OUTER_TM;                      \
    int64_t tiles_n = (N + SW_OUTER_TN - 1) / SW_OUTER_TN;                      \
    int64_t tiles_mn = tiles_m * tiles_n;                                       \
    int64_t total_tiles = B * tiles_mn;                                         \
    int elem = (int)sizeof(T);                                                  \
    int64_t tile;                                                               \
    for (tile = tid; tile < total_tiles; tile += 64) {                          \
        int64_t bn = tile / tiles_mn;                                           \
        int64_t rem = tile % tiles_mn;                                          \
        int64_t mi = rem / tiles_n;                                             \
        int64_t ni = rem % tiles_n;                                             \
        int64_t m0 = mi * SW_OUTER_TM;                                          \
        int64_t n0 = ni * SW_OUTER_TN;                                          \
        int mlen = (int)((m0 + SW_OUTER_TM <= M) ? SW_OUTER_TM : (M - m0));     \
        int nlen = (int)((n0 + SW_OUTER_TN <= N) ? SW_OUTER_TN : (N - n0));     \
        int i, j;                                                               \
        if (CRTS_dma_get(la, (void *)(a + bn * M + m0), mlen * elem) != 0 ||    \
            CRTS_dma_get(lb, (void *)(b + bn * N + n0), nlen * elem) != 0) {    \
            k->error = 1; return;                                               \
        }                                                                       \
        for (i = 0; i < mlen; ++i) {                                            \
            T x = la[i];                                                        \
            for (j = 0; j < nlen; ++j) {                                        \
                T y = lb[j];                                                    \
                SET_Z;                                                          \
                lo[(int64_t)i * SW_OUTER_TN + j] = z;                           \
            }                                                                   \
        }                                                                       \
        if (dma_put_rows(out + (bn * M + m0) * N + n0, N, lo,                   \
                         SW_OUTER_TN, mlen, nlen, elem) != 0) {                 \
            k->error = 1; return;                                               \
        }                                                                       \
    }                                                                           \
}

DEFINE_OUTER_RUN(run_outer_f64, double, double z = x * y)
DEFINE_OUTER_RUN(run_outer_f32, float, float z = x * y)
DEFINE_OUTER_RUN(run_outer_c128, sw_c128,
    sw_c128 z; z.re = x.re * y.re - x.im * y.im;
    z.im = x.re * y.im + x.im * y.re)
DEFINE_OUTER_RUN(run_outer_c64, sw_c64,
    sw_c64 z; z.re = x.re * y.re - x.im * y.im;
    z.im = x.re * y.im + x.im * y.re)

/* Split-K dot: each slave reduces a contiguous K slice and writes one partial
 * into k->scratch[tid]; the host sums the 64 partials into the scalar output. */
#define DEFINE_DOT_RUN(NAME, T, ACC_STMT)                                       \
static void NAME(SwKernelArgs *k, int tid)                                      \
{                                                                               \
    T *la = (T *)sw_ldm_a;                                                      \
    T *lb = (T *)sw_ldm_b;                                                      \
    const T *a = (const T *)k->a;                                               \
    const T *b = (const T *)k->b;                                               \
    int64_t K = k->g_k;                                                         \
    int elem = (int)sizeof(T);                                                  \
    int chunk = (int)(SW_GEMM_A_BYTES / sizeof(T));                             \
    int64_t start = (K * tid) / 64;                                             \
    int64_t end = (K * (tid + 1)) / 64;                                         \
    int64_t pos = start;                                                        \
    T acc;                                                                      \
    memset(&acc, 0, sizeof(acc));                                               \
    while (pos < end) {                                                         \
        int len = (int)((end - pos < chunk) ? (end - pos) : chunk);             \
        int i;                                                                  \
        if (CRTS_dma_get(la, (void *)(a + pos), len * elem) != 0 ||             \
            CRTS_dma_get(lb, (void *)(b + pos), len * elem) != 0) {             \
            k->error = 1; return;                                               \
        }                                                                       \
        for (i = 0; i < len; ++i) {                                             \
            T x = la[i];                                                        \
            T y = lb[i];                                                        \
            ACC_STMT;                                                           \
        }                                                                       \
        pos += len;                                                             \
    }                                                                           \
    ((T *)k->scratch)[tid] = acc;                                               \
}

DEFINE_DOT_RUN(run_dot_f64, double, acc += x * y)
DEFINE_DOT_RUN(run_dot_f32, float, acc += x * y)
DEFINE_DOT_RUN(run_dot_c128, sw_c128,
    acc.re += x.re * y.re - x.im * y.im;
    acc.im += x.re * y.im + x.im * y.re)
DEFINE_DOT_RUN(run_dot_c64, sw_c64,
    acc.re += x.re * y.re - x.im * y.im;
    acc.im += x.re * y.im + x.im * y.re)

/* Unary reduction: input viewed as [outer, R, inner], output [outer, inner].
 * Each slave owns a contiguous range of outer rows and streams R slices via
 * strided DMA into LDM, accumulating into an LDM output row buffer. */
#define DEFINE_UREDUCE_RUN(NAME, T, ADD_STMT)                                   \
static void NAME(SwKernelArgs *k, int tid)                                      \
{                                                                               \
    T *la = (T *)sw_ldm_a;                                                      \
    T *lc = (T *)sw_ldm_c;                                                      \
    const T *a = (const T *)k->a;                                               \
    T *out = (T *)k->out;                                                       \
    int64_t outer = k->u_outer, R = k->u_reduce, inner = k->u_inner;            \
    int elem = (int)sizeof(T);                                                  \
    int inner_chunk = (int)(SW_GEMM_C_BYTES / sizeof(T));                       \
    int64_t ostart = (outer * tid) / 64;                                        \
    int64_t oend = (outer * (tid + 1)) / 64;                                    \
    int64_t oi;                                                                 \
    if (inner_chunk < 1) inner_chunk = 1;                                       \
    for (oi = ostart; oi < oend; ++oi) {                                        \
        int64_t in0;                                                            \
        for (in0 = 0; in0 < inner; in0 += inner_chunk) {                        \
            int ilen = (int)((inner - in0 < inner_chunk) ? (inner - in0)        \
                                                        : inner_chunk);         \
            int rblock = (int)(SW_GEMM_A_BYTES / (ilen * elem));                \
            int64_t r0;                                                         \
            if (rblock < 1) rblock = 1;                                         \
            memset(lc, 0, (size_t)ilen * sizeof(T));                            \
            for (r0 = 0; r0 < R; r0 += rblock) {                                \
                int rlen = (int)((R - r0 < rblock) ? (R - r0) : rblock);        \
                const T *src = a + (oi * R + r0) * inner + in0;                 \
                int rr, kk;                                                     \
                if (dma_get_rows(la, ilen, src, inner, rlen, ilen, elem) != 0) {\
                    k->error = 1; return;                                       \
                }                                                               \
                for (rr = 0; rr < rlen; ++rr) {                                 \
                    const T *row = la + (int64_t)rr * ilen;                     \
                    for (kk = 0; kk < ilen; ++kk) {                             \
                        T x = row[kk];                                          \
                        ADD_STMT;                                               \
                    }                                                           \
                }                                                               \
            }                                                                   \
            if (CRTS_dma_put(out + oi * inner + in0, lc, ilen * elem) != 0) {   \
                k->error = 1; return;                                           \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}

DEFINE_UREDUCE_RUN(run_ureduce_f64, double, lc[kk] += x)
DEFINE_UREDUCE_RUN(run_ureduce_f32, float, lc[kk] += x)
DEFINE_UREDUCE_RUN(run_ureduce_c128, sw_c128,
    lc[kk].re += x.re;
    lc[kk].im += x.im)
DEFINE_UREDUCE_RUN(run_ureduce_c64, sw_c64,
    lc[kk].re += x.re;
    lc[kk].im += x.im)

/* Slave entry points spawned by sw_host.c. */
void sw_pair_slave(void *argp)
{
    SwKernelArgs *k = (SwKernelArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;

    if (k == 0 || k->onumel <= 0) return;
    if (k->gemm_mode) {
        switch (k->gemm_mode) {
            case 2:
                switch (k->dtype_id) {
                    case 0: run_elem_c128(k, tid); break;
                    case 1: run_elem_c64(k, tid); break;
                    case 2: run_elem_f64(k, tid); break;
                    case 3: run_elem_f32(k, tid); break;
                    default: break;
                }
                return;
            case 3:
                switch (k->dtype_id) {
                    case 0: run_dot_c128(k, tid); break;
                    case 1: run_dot_c64(k, tid); break;
                    case 2: run_dot_f64(k, tid); break;
                    case 3: run_dot_f32(k, tid); break;
                    default: break;
                }
                return;
            case 4:
                switch (k->dtype_id) {
                    case 0: run_outer_c128(k, tid); break;
                    case 1: run_outer_c64(k, tid); break;
                    case 2: run_outer_f64(k, tid); break;
                    case 3: run_outer_f32(k, tid); break;
                    default: break;
                }
                return;
            default:
                switch (k->dtype_id) {
                    case 0: run_gemm_c128(k, tid); break;
                    case 1: run_gemm_c64(k, tid); break;
                    case 2: run_gemm_f64(k, tid); break;
                    case 3: run_gemm_f32(k, tid); break;
                    default: break;
                }
                return;
        }
    }
    start = (k->onumel * tid) / 64;
    end = (k->onumel * (tid + 1)) / 64;
    if (start >= end) return;
    switch (k->dtype_id) {
        case 0: run_pair_c128(k, start, end); break;
        case 1: run_pair_c64(k, start, end); break;
        case 2: run_pair_f64(k, start, end); break;
        case 3: run_pair_f32(k, start, end); break;
        default: break;
    }
}

void sw_unary_slave(void *argp)
{
    SwKernelArgs *k = (SwKernelArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;

    if (k == 0 || k->onumel <= 0) return;
    if (k->unary_mode == 1) {
        switch (k->dtype_id) {
            case 0: run_ureduce_c128(k, tid); break;
            case 1: run_ureduce_c64(k, tid); break;
            case 2: run_ureduce_f64(k, tid); break;
            case 3: run_ureduce_f32(k, tid); break;
            default: break;
        }
        return;
    }
    start = (k->onumel * tid) / 64;
    end = (k->onumel * (tid + 1)) / 64;
    if (start >= end) return;
    switch (k->dtype_id) {
        case 0: run_unary_c128(k, start, end); break;
        case 1: run_unary_c64(k, start, end); break;
        case 2: run_unary_f64(k, start, end); break;
        case 3: run_unary_f32(k, start, end); break;
        default: break;
    }
}
