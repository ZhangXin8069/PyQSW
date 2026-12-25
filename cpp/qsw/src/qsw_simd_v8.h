#ifndef PYQSW_SIMD_V8_H
#define PYQSW_SIMD_V8_H
/*
 * qsw_simd_v8.h — explicit SW slave floatv8 (8x float lanes) complex helpers
 * and the multi-RHS SoA hop kernel (8 RHS packed in vector lanes).
 *
 * Layout: one qsw_v8 entry holds 8 complex RHS values as [8 real][8 imag]
 * floats (64 B, 64-byte aligned).  Gauge links remain scalar complex64.
 */
#include <simd.h>

typedef struct __attribute__((aligned(64))) {
    float re[8];
    float im[8];
} qsw_v8;

typedef struct { floatv8 re, im; } qsw_v8c;

static inline floatv8 qsw_v8_bc(float s)
{
    return simd_set_floatv8(s, s, s, s, s, s, s, s);
}
static inline qsw_v8c qsw_v8c_load(const qsw_v8 *p)
{
    qsw_v8c z;
    simd_load(z.re, (float *)p->re);
    simd_load(z.im, (float *)p->im);
    return z;
}
static inline void qsw_v8c_store(qsw_v8 *p, qsw_v8c z)
{
    simd_store(z.re, p->re);
    simd_store(z.im, p->im);
}
static inline qsw_v8c qsw_v8c_zero(void)
{
    qsw_v8c z;
    z.re = qsw_v8_bc(0.0f);
    z.im = z.re;
    return z;
}
static inline qsw_v8c qsw_v8c_add(qsw_v8c a, qsw_v8c b)
{
    qsw_v8c r;
    r.re = simd_vadds(a.re, b.re);
    r.im = simd_vadds(a.im, b.im);
    return r;
}
static inline qsw_v8c qsw_v8c_mul(qsw_v8c a, qsw_v8c b)
{
    qsw_v8c r;
    r.re = simd_vsubs(simd_vmuls(a.re, b.re), simd_vmuls(a.im, b.im));
    r.im = simd_vadds(simd_vmuls(a.re, b.im), simd_vmuls(a.im, b.re));
    return r;
}
static inline qsw_v8c qsw_v8c_mul_s(qsw_v8c x, const qsw_c64 *u)
{
    qsw_v8c r;
    floatv8 ur = qsw_v8_bc(u->re), ui = qsw_v8_bc(u->im);
    r.re = simd_vsubs(simd_vmuls(ur, x.re), simd_vmuls(ui, x.im));
    r.im = simd_vadds(simd_vmuls(ur, x.im), simd_vmuls(ui, x.re));
    return r;
}
static inline floatv8 qsw_v8_add_s(floatv8 a, floatv8 b, int s)
{
    return s > 0 ? simd_vadds(a, b) : simd_vsubs(a, b);
}
static inline floatv8 qsw_v8_sub_s(floatv8 a, floatv8 b, int s)
{
    return s > 0 ? simd_vsubs(a, b) : simd_vadds(a, b);
}
static inline void qsw_v8c_gamma(int dir, int sign, const qsw_v8c v[4],
                                 qsw_v8c h[4])
{
    switch (dir) {
    case 0:
        h[0].re = qsw_v8_add_s(v[0].re, v[3].im, sign);
        h[0].im = qsw_v8_sub_s(v[0].im, v[3].re, sign);
        h[1].re = qsw_v8_add_s(v[1].re, v[2].im, sign);
        h[1].im = qsw_v8_sub_s(v[1].im, v[2].re, sign);
        h[2].re = qsw_v8_sub_s(v[2].re, v[1].im, sign);
        h[2].im = qsw_v8_add_s(v[2].im, v[1].re, sign);
        h[3].re = qsw_v8_sub_s(v[3].re, v[0].im, sign);
        h[3].im = qsw_v8_add_s(v[3].im, v[0].re, sign);
        break;
    case 1:
        h[0].re = qsw_v8_add_s(v[0].re, v[3].re, sign);
        h[0].im = qsw_v8_add_s(v[0].im, v[3].im, sign);
        h[1].re = qsw_v8_sub_s(v[1].re, v[2].re, sign);
        h[1].im = qsw_v8_sub_s(v[1].im, v[2].im, sign);
        h[2].re = qsw_v8_sub_s(v[2].re, v[1].re, sign);
        h[2].im = qsw_v8_sub_s(v[2].im, v[1].im, sign);
        h[3].re = qsw_v8_add_s(v[3].re, v[0].re, sign);
        h[3].im = qsw_v8_add_s(v[3].im, v[0].im, sign);
        break;
    case 2:
        h[0].re = qsw_v8_add_s(v[0].re, v[2].im, sign);
        h[0].im = qsw_v8_sub_s(v[0].im, v[2].re, sign);
        h[1].re = qsw_v8_sub_s(v[1].re, v[3].im, sign);
        h[1].im = qsw_v8_add_s(v[1].im, v[3].re, sign);
        h[2].re = qsw_v8_sub_s(v[2].re, v[0].im, sign);
        h[2].im = qsw_v8_add_s(v[2].im, v[0].re, sign);
        h[3].re = qsw_v8_add_s(v[3].re, v[1].im, sign);
        h[3].im = qsw_v8_sub_s(v[3].im, v[1].re, sign);
        break;
    default:
        h[0].re = qsw_v8_sub_s(v[0].re, v[2].re, sign);
        h[0].im = qsw_v8_sub_s(v[0].im, v[2].im, sign);
        h[1].re = qsw_v8_sub_s(v[1].re, v[3].re, sign);
        h[1].im = qsw_v8_sub_s(v[1].im, v[3].im, sign);
        h[2].re = qsw_v8_sub_s(v[2].re, v[0].re, sign);
        h[2].im = qsw_v8_sub_s(v[2].im, v[0].im, sign);
        h[3].re = qsw_v8_sub_s(v[3].re, v[1].re, sign);
        h[3].im = qsw_v8_sub_s(v[3].im, v[1].im, sign);
        break;
    }
}

/* Multi-RHS hop: src/gauge/out layouts match qsw_hsp64 but src/out entries
 * are qsw_v8 (8 RHS in lanes); gauge g9 is scalar qsw_c64 [9][gstride]. */
static void qsw_vh64(const qsw_v8 *restrict src, int sstride,
                     const qsw_c64 *restrict g9, int gstride,
                     int dir, int dagger, int gamma_sign, int hop_sign,
                     qsw_v8 *restrict out, int ostride,
                     int sbase, int gbase, int obase, int count)
{
    int k, sp, row, col, color;
    for (k = 0; k < count; ++k) {
        int gi = gbase + k, si = sbase + k, oi = obase + k;
        qsw_c64 u[9];
        qsw_v8c tr[12], v[4], h[4];
        if (dagger) {
            for (row = 0; row < 3; ++row)
                for (col = 0; col < 3; ++col) {
                    qsw_c64 g = g9[(col * 3 + row) * gstride + gi];
                    u[row * 3 + col].re = g.re;
                    u[row * 3 + col].im = -g.im;
                }
        } else {
            for (row = 0; row < 3; ++row)
                for (col = 0; col < 3; ++col) {
                    qsw_c64 g = g9[(row * 3 + col) * gstride + gi];
                    u[row * 3 + col] = g;
                }
        }
        for (sp = 0; sp < 4; ++sp)
            for (row = 0; row < 3; ++row) {
                qsw_v8c sum = qsw_v8c_zero();
                for (col = 0; col < 3; ++col) {
                    qsw_v8c a = qsw_v8c_load(
                        &src[(sp * 3 + col) * sstride + si]);
                    sum = qsw_v8c_add(sum, qsw_v8c_mul_s(a, &u[row * 3 + col]));
                }
                tr[sp * 3 + row] = sum;
            }
        for (color = 0; color < 3; ++color) {
            for (sp = 0; sp < 4; ++sp)
                v[sp] = tr[sp * 3 + color];
            qsw_v8c_gamma(dir, gamma_sign, v, h);
            for (sp = 0; sp < 4; ++sp) {
                qsw_v8 *op = &out[(sp * 3 + color) * ostride + oi];
                qsw_v8c cur = qsw_v8c_load(op);
                cur.re = qsw_v8_add_s(cur.re, h[sp].re, hop_sign);
                cur.im = qsw_v8_add_s(cur.im, h[sp].im, hop_sign);
                qsw_v8c_store(op, cur);
            }
        }
    }
}

#endif /* PYQSW_SIMD_V8_H */
