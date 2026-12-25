/*
 * qsw_simd_soa.h — spatial-SoA floatv8 hop for c64 dslash kernels.
 *
 * Vector layout: real plane float[len] followed by imag plane float[len]
 * (len = 12*half_sites); each component row is contiguous across sites so a
 * floatv8 processes 8 spatial sites at once.  Gauge planes follow the same
 * convention with 72 rows x half_sites (2 parities x 36 slots).
 */
#include "qsw_simd_v8.h"

static inline qsw_v8c qsw_soa_load2(const float *re, const float *im,
                                    int64_t idx)
{
    qsw_v8c z;
    simd_load(z.re, (float *)(re + idx));
    simd_load(z.im, (float *)(im + idx));
    return z;
}
static inline void qsw_soa_store2(float *re, float *im, int64_t idx, qsw_v8c z)
{
    simd_store(z.re, re + idx);
    simd_store(z.im, im + idx);
}
static inline qsw_v8c qsw_soa_ld(const float *re, const float *im, int stride,
                                 int idx)
{
    (void)stride;
    return qsw_soa_load2(re, im, idx);
}

static void qsw_hsp64_soa(const float *restrict sre, const float *restrict sim,
                          int sstride,
                          const float *restrict gre, const float *restrict gim,
                          int gstride,
                          int dir, int dagger, int gamma_sign, int hop_sign,
                          float *restrict ore, float *restrict oim,
                          int ostride,
                          int sbase, int gbase, int obase, int count)
{
    int k = 0;
    int sp, row, col, color;
    int aligned = (((sstride | gstride | ostride |
                     sbase | gbase | obase) & 7) == 0);
    for (; aligned && k + 8 <= count; k += 8) {
        int gi = gbase + k, si = sbase + k, oi = obase + k;
        qsw_v8c u[9], tr[12], v[4], h[4];
        if (dagger) {
            for (row = 0; row < 3; ++row)
                for (col = 0; col < 3; ++col) {
                    int srcslot = col * 3 + row;
                    qsw_v8c z = qsw_soa_load2(gre, gim,
                        (int64_t)srcslot * gstride + gi);
                    u[row * 3 + col].re = z.re;
                    u[row * 3 + col].im = simd_vsubs(qsw_v8_bc(0.0f), z.im);
                }
        } else {
            for (row = 0; row < 3; ++row)
                for (col = 0; col < 3; ++col)
                    u[row * 3 + col] = qsw_soa_load2(
                        gre, gim, (int64_t)(row * 3 + col) * gstride + gi);
        }
        for (sp = 0; sp < 4; ++sp)
            for (row = 0; row < 3; ++row) {
                qsw_v8c sum = qsw_v8c_zero();
                for (col = 0; col < 3; ++col) {
                    qsw_v8c x = qsw_soa_load2(
                        sre, sim, ((int64_t)(sp * 3 + col) * sstride) + si);
                    sum = qsw_v8c_add(sum, qsw_v8c_mul(u[row * 3 + col], x));
                }
                tr[sp * 3 + row] = sum;
            }
        for (color = 0; color < 3; ++color) {
            for (sp = 0; sp < 4; ++sp) v[sp] = tr[sp * 3 + color];
            qsw_v8c_gamma(dir, gamma_sign, v, h);
            for (sp = 0; sp < 4; ++sp) {
                int64_t oidx = (int64_t)(sp * 3 + color) * ostride + oi;
                qsw_v8c cur = qsw_soa_load2(ore, oim, oidx);
                cur.re = qsw_v8_add_s(cur.re, h[sp].re, hop_sign);
                cur.im = qsw_v8_add_s(cur.im, h[sp].im, hop_sign);
                qsw_soa_store2(ore, oim, oidx, cur);
            }
        }
    }
    for (; k < count; ++k) {
        int gi = gbase + k, si = sbase + k, oi = obase + k;
        float ur[9], ui[9], trr[12], tri[12], vr[4], vi[4], hr[4], hi[4];
        if (dagger) {
            for (row = 0; row < 3; ++row)
                for (col = 0; col < 3; ++col) {
                    int ss = col * 3 + row;
                    float ar = gre[(int64_t)ss * gstride + gi];
                    float ai = gim[(int64_t)ss * gstride + gi];
                    ur[row * 3 + col] = ar;
                    ui[row * 3 + col] = -ai;
                }
        } else {
            for (row = 0; row < 9; ++row) {
                ur[row] = gre[(int64_t)row * gstride + gi];
                ui[row] = gim[(int64_t)row * gstride + gi];
            }
        }
        for (sp = 0; sp < 4; ++sp)
            for (row = 0; row < 3; ++row) {
                float sr = 0.0f, si_ = 0.0f;
                for (col = 0; col < 3; ++col) {
                    int64_t idx = (int64_t)(sp * 3 + col) * sstride + si;
                    float xr = sre[idx], xi = sim[idx];
                    float ar = ur[row * 3 + col], ai = ui[row * 3 + col];
                    sr += ar * xr - ai * xi;
                    si_ += ar * xi + ai * xr;
                }
                trr[sp * 3 + row] = sr;
                tri[sp * 3 + row] = si_;
            }
        for (color = 0; color < 3; ++color) {
            int sgn = gamma_sign;
            for (sp = 0; sp < 4; ++sp) {
                vr[sp] = trr[sp * 3 + color];
                vi[sp] = tri[sp * 3 + color];
            }
            for (sp = 0; sp < 4; ++sp) {
                float a = (sgn > 0 ? 1.0f : -1.0f);
                switch (dir) {
                case 0:
                    hr[0] = vr[0] + a * vi[3]; hi[0] = vi[0] - a * vr[3];
                    hr[1] = vr[1] + a * vi[2]; hi[1] = vi[1] - a * vr[2];
                    hr[2] = vr[2] - a * vi[1]; hi[2] = vi[2] + a * vr[1];
                    hr[3] = vr[3] - a * vi[0]; hi[3] = vi[3] + a * vr[0];
                    break;
                case 1:
                    hr[0] = vr[0] + a * vr[3]; hi[0] = vi[0] + a * vi[3];
                    hr[1] = vr[1] - a * vr[2]; hi[1] = vi[1] - a * vi[2];
                    hr[2] = vr[2] - a * vr[1]; hi[2] = vi[2] - a * vi[1];
                    hr[3] = vr[3] + a * vr[0]; hi[3] = vi[3] + a * vi[0];
                    break;
                case 2:
                    hr[0] = vr[0] + a * vi[2]; hi[0] = vi[0] - a * vr[2];
                    hr[1] = vr[1] - a * vi[3]; hi[1] = vi[1] + a * vr[3];
                    hr[2] = vr[2] - a * vi[0]; hi[2] = vi[2] + a * vr[0];
                    hr[3] = vr[3] + a * vi[1]; hi[3] = vi[3] - a * vr[1];
                    break;
                default:
                    hr[0] = vr[0] - a * vr[2]; hi[0] = vi[0] - a * vi[2];
                    hr[1] = vr[1] - a * vr[3]; hi[1] = vi[1] - a * vi[3];
                    hr[2] = vr[2] - a * vr[0]; hi[2] = vi[2] - a * vi[0];
                    hr[3] = vr[3] - a * vr[1]; hi[3] = vi[3] - a * vi[1];
                    break;
                }
                break;
            }
            for (sp = 0; sp < 4; ++sp) {
                int64_t oidx = (int64_t)(sp * 3 + color) * ostride + oi;
                if (hop_sign > 0) {
                    ore[oidx] += hr[sp]; oim[oidx] += hi[sp];
                } else {
                    ore[oidx] -= hr[sp]; oim[oidx] -= hi[sp];
                }
            }
        }
    }
    (void)qsw_soa_ld;
}
