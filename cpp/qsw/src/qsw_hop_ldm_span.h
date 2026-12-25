/*
 * qsw_hop_ldm_span.h — straight-line/vectorization-friendly LDM hop kernels.
 *
 * Included twice from qsw_slave.c (c128/c64).  The includer defines:
 *   HOP_SPAN_T, HOP_SPAN_GAMMA, HOP_SPAN_PREFIX
 *
 * IMPORTANT: keep HOP_SPAN_PREFIX short (e.g. qsw_hsp128): swgcc 7.1 corrupts
 * slave identifiers around ~27 chars, dropping macro-generated helpers.
 *
 * Layout of src/out is component-major [12][stride] in LDM and gauge is
 * [9][gstride] (row-major 3x3 link).  Unlike the generic HOPLDM macro these
 * kernels hoist the nine gauge elements and twelve source spinor entries out
 * of the spin/row loops, specialise on direction and dagger at compile time,
 * and run a contiguous loop over `count` t2 sites so the SW compiler can
 * vectorise and keep temporaries in registers.
 */
#define HOP_SPAN_MUL(A, B)                                                     \
    ((HOP_SPAN_T){ (A).re * (B).re - (A).im * (B).im,                          \
                   (A).re * (B).im + (A).im * (B).re })
#define HOP_SPAN_ADD(A, B)                                                     \
    ((HOP_SPAN_T){ (A).re + (B).re, (A).im + (B).im })
#define HOP_SPAN_CONJ(A)                                                       \
    ((HOP_SPAN_T){ (A).re, -(A).im })

#define HOP_SPAN_CAT_(a, b) a##b
#define HOP_SPAN_CAT(a, b) HOP_SPAN_CAT_(a, b)
#define HOP_SPAN_FN(N) HOP_SPAN_CAT(HOP_SPAN_PREFIX, N)

#define HOP_SPAN_TR(SP)                                                        \
    do {                                                                       \
        const HOP_SPAN_T a0 = src[((SP) * 3 + 0) * sstride + si];              \
        const HOP_SPAN_T a1 = src[((SP) * 3 + 1) * sstride + si];              \
        const HOP_SPAN_T a2 = src[((SP) * 3 + 2) * sstride + si];              \
        tr[(SP) * 3 + 0] = HOP_SPAN_ADD(                                       \
            HOP_SPAN_MUL(u[0], a0),                                            \
            HOP_SPAN_ADD(HOP_SPAN_MUL(u[1], a1), HOP_SPAN_MUL(u[2], a2)));     \
        tr[(SP) * 3 + 1] = HOP_SPAN_ADD(                                       \
            HOP_SPAN_MUL(u[3], a0),                                            \
            HOP_SPAN_ADD(HOP_SPAN_MUL(u[4], a1), HOP_SPAN_MUL(u[5], a2)));     \
        tr[(SP) * 3 + 2] = HOP_SPAN_ADD(                                       \
            HOP_SPAN_MUL(u[6], a0),                                            \
            HOP_SPAN_ADD(HOP_SPAN_MUL(u[7], a1), HOP_SPAN_MUL(u[8], a2)));     \
    } while (0)

#define HOP_SPAN_OUT(SP, C)                                                    \
    do {                                                                       \
        HOP_SPAN_T *o = &out[((SP) * 3 + (C)) * ostride + oi];                 \
        o->re += hop_sign * h[(SP)].re;                                        \
        o->im += hop_sign * h[(SP)].im;                                        \
    } while (0)

#define HOP_SPAN_COLOR(DIR, C)                                                 \
    do {                                                                       \
        v[0] = tr[0 * 3 + (C)];                                                \
        v[1] = tr[1 * 3 + (C)];                                                \
        v[2] = tr[2 * 3 + (C)];                                                \
        v[3] = tr[3 * 3 + (C)];                                                \
        HOP_SPAN_GAMMA(DIR, gamma_sign, v, h);                                 \
        HOP_SPAN_OUT(0, C);                                                    \
        HOP_SPAN_OUT(1, C);                                                    \
        HOP_SPAN_OUT(2, C);                                                    \
        HOP_SPAN_OUT(3, C);                                                    \
    } while (0)

#define DEFINE_HOP_SPAN_FN(NAME, DIR, DAGGER)                                  \
static inline __attribute__((always_inline)) void NAME(                       \
    const HOP_SPAN_T *restrict src, int sstride,                               \
    const HOP_SPAN_T *restrict g9, int gstride,                                \
    int gamma_sign, int hop_sign,                                              \
    HOP_SPAN_T *restrict out, int ostride,                                     \
    int sbase, int gbase, int obase, int count)                                \
{                                                                              \
    int k;                                                                     \
    _Pragma("GCC unroll 2")                                                     \
    for (k = 0; k < count; ++k) {                                              \
        const int gi = gbase + k;                                              \
        const int si = sbase + k;                                              \
        const int oi = obase + k;                                              \
        HOP_SPAN_T u[9];                                                       \
        HOP_SPAN_T tr[12];                                                     \
        HOP_SPAN_T v[4], h[4];                                                 \
        if (DAGGER) {                                                          \
            u[0] = HOP_SPAN_CONJ(g9[0 * gstride + gi]);                        \
            u[1] = HOP_SPAN_CONJ(g9[3 * gstride + gi]);                        \
            u[2] = HOP_SPAN_CONJ(g9[6 * gstride + gi]);                        \
            u[3] = HOP_SPAN_CONJ(g9[1 * gstride + gi]);                        \
            u[4] = HOP_SPAN_CONJ(g9[4 * gstride + gi]);                        \
            u[5] = HOP_SPAN_CONJ(g9[7 * gstride + gi]);                        \
            u[6] = HOP_SPAN_CONJ(g9[2 * gstride + gi]);                        \
            u[7] = HOP_SPAN_CONJ(g9[5 * gstride + gi]);                        \
            u[8] = HOP_SPAN_CONJ(g9[8 * gstride + gi]);                        \
        } else {                                                               \
            u[0] = g9[0 * gstride + gi];                                       \
            u[1] = g9[1 * gstride + gi];                                       \
            u[2] = g9[2 * gstride + gi];                                       \
            u[3] = g9[3 * gstride + gi];                                       \
            u[4] = g9[4 * gstride + gi];                                       \
            u[5] = g9[5 * gstride + gi];                                       \
            u[6] = g9[6 * gstride + gi];                                       \
            u[7] = g9[7 * gstride + gi];                                       \
            u[8] = g9[8 * gstride + gi];                                       \
        }                                                                      \
        HOP_SPAN_TR(0);                                                        \
        HOP_SPAN_TR(1);                                                        \
        HOP_SPAN_TR(2);                                                        \
        HOP_SPAN_TR(3);                                                        \
        HOP_SPAN_COLOR(DIR, 0);                                                \
        HOP_SPAN_COLOR(DIR, 1);                                                \
        HOP_SPAN_COLOR(DIR, 2);                                                     \
    }                                                                          \
}

DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d0_f), 0, 0)
DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d0_b), 0, 1)
DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d1_f), 1, 0)
DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d1_b), 1, 1)
DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d2_f), 2, 0)
DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d2_b), 2, 1)
DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d3_f), 3, 0)
DEFINE_HOP_SPAN_FN(HOP_SPAN_FN(_d3_b), 3, 1)

#ifndef HOP_SPAN_API
#define HOP_SPAN_API static inline
#endif
HOP_SPAN_API void HOP_SPAN_PREFIX(const HOP_SPAN_T *restrict src, int sstride,
                                   const HOP_SPAN_T *restrict g9, int gstride,
                                   int dir, int dagger, int gamma_sign,
                                   int hop_sign, HOP_SPAN_T *restrict out,
                                   int ostride, int sbase, int gbase,
                                   int obase, int count)
{
    if (count <= 0) return;
    switch (dir * 2 + dagger) {
    case 0: HOP_SPAN_FN(_d0_f)(src, sstride, g9, gstride, gamma_sign,
                                    hop_sign, out, ostride, sbase, gbase,
                                    obase, count); break;
    case 1: HOP_SPAN_FN(_d0_b)(src, sstride, g9, gstride, gamma_sign,
                                    hop_sign, out, ostride, sbase, gbase,
                                    obase, count); break;
    case 2: HOP_SPAN_FN(_d1_f)(src, sstride, g9, gstride, gamma_sign,
                                    hop_sign, out, ostride, sbase, gbase,
                                    obase, count); break;
    case 3: HOP_SPAN_FN(_d1_b)(src, sstride, g9, gstride, gamma_sign,
                                    hop_sign, out, ostride, sbase, gbase,
                                    obase, count); break;
    case 4: HOP_SPAN_FN(_d2_f)(src, sstride, g9, gstride, gamma_sign,
                                    hop_sign, out, ostride, sbase, gbase,
                                    obase, count); break;
    case 5: HOP_SPAN_FN(_d2_b)(src, sstride, g9, gstride, gamma_sign,
                                    hop_sign, out, ostride, sbase, gbase,
                                    obase, count); break;
    case 6: HOP_SPAN_FN(_d3_f)(src, sstride, g9, gstride, gamma_sign,
                                    hop_sign, out, ostride, sbase, gbase,
                                    obase, count); break;
    default: HOP_SPAN_FN(_d3_b)(src, sstride, g9, gstride, gamma_sign,
                                     hop_sign, out, ostride, sbase, gbase,
                                     obase, count); break;
    }
}

#undef DEFINE_HOP_SPAN_FN
#undef HOP_SPAN_OUT
#undef HOP_SPAN_COLOR
#undef HOP_SPAN_TR
#undef HOP_SPAN_FN
#undef HOP_SPAN_CAT
#undef HOP_SPAN_CAT_
#undef HOP_SPAN_CONJ
#undef HOP_SPAN_ADD
#undef HOP_SPAN_MUL
