#ifndef PYQSW_EINSUM_SW_INTERNAL_H
#define PYQSW_EINSUM_SW_INTERNAL_H

#include <stdint.h>

#define SW_MAX_RANK 64

typedef struct { double re, im; } sw_c128;
typedef struct { float re, im; } sw_c64;

/* Kernel arguments passed by the host core to the slave array.  All arrays are
 * row-major (C order), matching numpy's contiguous buffers.  The structure is
 * intentionally plain-old-data: every slave reads it directly after spawn. */
typedef struct {
    int32_t dtype_id; /* QCD_DTYPE_* (0=c128, 1=c64, 2=f64, 3=f32) */
    int32_t mode;     /* 0 = unary (copy/reduce/permute), 1 = binary pair */

    const void *a;
    const void *b;
    void *out;

    int32_t arank;
    int32_t brank;
    int32_t orank;

    int32_t alabels[SW_MAX_RANK];
    int32_t blabels[SW_MAX_RANK];
    int32_t olabels[SW_MAX_RANK];

    int64_t ashape[SW_MAX_RANK];
    int64_t bshape[SW_MAX_RANK];
    int64_t oshape[SW_MAX_RANK];

    int64_t astride[SW_MAX_RANK];
    int64_t bstride[SW_MAX_RANK];
    int64_t ostride[SW_MAX_RANK];

    int64_t anumel;
    int64_t bnumel;
    int64_t onumel;

    /* Canonical GEMM fast path descriptor (gemm_mode=1):
     *   a [B, M, K], b [B, K, N], out [B, M, N], row-major. */
    int32_t gemm_mode;
    int32_t a_trans; /* 1: A stored [B,K,M] instead of [B,M,K] */
    int32_t b_trans; /* 1: B stored [B,N,K] instead of [B,K,N] */
    int32_t c_trans; /* 1: output stored [B,N,M] instead of [B,M,N] */
    int32_t error;   /* set non-zero by a slave if a DMA transfer fails */
    int64_t g_b;
    int64_t g_m;
    int64_t g_n;
    int64_t g_k;
    void *scratch;   /* 64-element host buffer for split-K dot partial sums */

    /* Unary reduction fast path: input [outer, reduce, inner] -> output
     * [outer, inner]; unary_mode=1 enables it. */
    int32_t unary_mode;
    int64_t u_outer;
    int64_t u_reduce;
    int64_t u_inner;
} SwKernelArgs;

#endif
