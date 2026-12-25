/*
 * qsw_simd_soa_ldm.h — c64 spatial-SoA LDM kernels for mixed-precision
 * Clover apply and dslash (production Gy=Gz=1 path, single-RHS SoA vectors).
 *
 * Vector planes: re[12*HS] then im[12*HS] floats (contiguous per component).
 * Clover compact inverse planes: re[72*HS] then im[72*HS].
 * Gauge SoA planes: re[72*HS] then im[72*HS] (slot = parity*36 + entry*4 + d).
 */
#include "qsw_simd_soa.h"

static void clover_apply_compact_soa_c64(QswCloverApplyArgs *a, int tid)
{
    const int mode = a->mode;
    const float scale = (float)a->scale;
    const int64_t HS = a->half_sites;
    const int64_t vlen = 12 * HS;
    const float *clre = (const float *)a->clover;
    const float *clim = clre + 72 * HS;
    const float *sre = (const float *)a->src;
    const float *sim = sre ? sre + vlen : 0;
    const float *bre = (const float *)a->subtract;
    const float *bim = bre ? bre + vlen : 0;
    float *ore = (float *)a->out;
    float *oim = ore + vlen;
    int max_sites = (int)(QSW_LDM_POOL_SAFE_BYTES /
        ((int64_t)(72 + 12 * (mode != 0 ? 2 : 1)) * 8));
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t pos;
    max_sites = (max_sites / 8) * 8;
    if (max_sites < 8 || mode < 0 || mode > 2 || HS <= 0) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (pos = start; pos < end; pos += max_sites) {
        int ns = (int)((end - pos < max_sites) ? (end - pos) : max_sites);
        size_t a_bytes = (size_t)72 * ns * 4u;
        size_t v_bytes = (size_t)12 * ns * 4u;
        size_t a_im_off = (a_bytes + 63u) & ~(size_t)63u;
        size_t v_re_off = (a_im_off + a_bytes + 63u) & ~(size_t)63u;
        size_t v_im_off = (v_re_off + v_bytes + 63u) & ~(size_t)63u;
        size_t s_re_off = (v_im_off + v_bytes + 63u) & ~(size_t)63u;
        size_t s_im_off = (s_re_off + (mode != 0 ? v_bytes : 0u) + 63u) &
                          ~(size_t)63u;
        size_t total = s_im_off + (mode != 0 ? v_bytes : 0u);
        float *lAre, *lAim, *lVre, *lVim, *lSre = 0, *lSim = 0;
        int s, row, col;
        if (total > QSW_LDM_POOL_BYTES) { a->error = 1; return; }
        lAre = (float *)qsw_ldm_pool;
        lAim = (float *)(qsw_ldm_pool + a_im_off);
        lVre = (float *)(qsw_ldm_pool + v_re_off);
        lVim = (float *)(qsw_ldm_pool + v_im_off);
        if (mode != 0) {
            lSre = (float *)(qsw_ldm_pool + s_re_off);
            lSim = (float *)(qsw_ldm_pool + s_im_off);
        }
        if (qsw_dma_rows_get(lAre, clre + pos, HS, 72, ns, 4) != 0 ||
            qsw_dma_rows_get(lAim, clim + pos, HS, 72, ns, 4) != 0 ||
            qsw_dma_rows_get(lVre, sre + pos, HS, 12, ns, 4) != 0 ||
            qsw_dma_rows_get(lVim, sim + pos, HS, 12, ns, 4) != 0) {
            a->error = 1; return;
        }
        if (mode != 0 &&
            (qsw_dma_rows_get(lSre, bre + pos, HS, 12, ns, 4) != 0 ||
             qsw_dma_rows_get(lSim, bim + pos, HS, 12, ns, 4) != 0)) {
            a->error = 1; return;
        }
        if ((ns & 7) == 0) {
            floatv8 scv = qsw_v8_bc(scale);
            int s8;
            for (s8 = 0; s8 < ns; s8 += 8) {
                qsw_v8c pr[12];
                for (row = 0; row < 12; ++row) {
                    int blk = (row < 6) ? 0 : 1;
                    int cbase = blk * 6;
                    int bslot = blk * 36 + (row - cbase) * 6;
                    qsw_v8c sum = qsw_v8c_zero();
                    for (col = 0; col < 6; ++col) {
                        int slot = bslot + col;
                        int xrow = cbase + col;
                        qsw_v8c av = qsw_soa_load2(lAre, lAim,
                                                   (int64_t)slot * ns + s8);
                        qsw_v8c xv = (mode == 2)
                            ? qsw_soa_load2(lSre, lSim,
                                            (int64_t)xrow * ns + s8)
                            : qsw_soa_load2(lVre, lVim,
                                            (int64_t)xrow * ns + s8);
                        sum = qsw_v8c_add(sum, qsw_v8c_mul(av, xv));
                    }
                    if (mode == 1) {
                        qsw_v8c sv = qsw_soa_load2(lSre, lSim,
                                                   (int64_t)row * ns + s8);
                        pr[row].re = simd_vsubs(sum.re, simd_vmuls(scv, sv.re));
                        pr[row].im = simd_vsubs(sum.im, simd_vmuls(scv, sv.im));
                    } else if (mode == 2) {
                        qsw_v8c vv = qsw_soa_load2(lVre, lVim,
                                                   (int64_t)row * ns + s8);
                        pr[row].re = simd_vsubs(vv.re, simd_vmuls(scv, sum.re));
                        pr[row].im = simd_vsubs(vv.im, simd_vmuls(scv, sum.im));
                    } else {
                        pr[row] = sum;
                    }
                }
                for (row = 0; row < 12; ++row)
                    qsw_soa_store2(lVre, lVim, (int64_t)row * ns + s8, pr[row]);
            }
        } else {
            for (s = 0; s < ns; ++s) {
                float pr[12], pi[12];
                for (row = 0; row < 12; ++row) {
                    int blk = (row < 6) ? 0 : 1;
                    int cbase = blk * 6;
                    int bslot = blk * 36 + (row - cbase) * 6;
                    float sr = 0.0f, si = 0.0f;
                    for (col = 0; col < 6; ++col) {
                        int slot = bslot + col;
                        int xrow = cbase + col;
                        int64_t ai = (int64_t)slot * ns + s;
                        int64_t xi = (int64_t)xrow * ns + s;
                        float ar = lAre[ai], aii = lAim[ai];
                        float xr = (mode == 2) ? lSre[xi] : lVre[xi];
                        float xim = (mode == 2) ? lSim[xi] : lVim[xi];
                        sr += ar * xr - aii * xim;
                        si += ar * xim + aii * xr;
                    }
                    if (mode == 1) {
                        pr[row] = sr - scale * lSre[(int64_t)row * ns + s];
                        pi[row] = si - scale * lSim[(int64_t)row * ns + s];
                    } else if (mode == 2) {
                        pr[row] = lVre[(int64_t)row * ns + s] - scale * sr;
                        pi[row] = lVim[(int64_t)row * ns + s] - scale * si;
                    } else {
                        pr[row] = sr; pi[row] = si;
                    }
                }
                for (row = 0; row < 12; ++row) {
                    lVre[(int64_t)row * ns + s] = pr[row];
                    lVim[(int64_t)row * ns + s] = pi[row];
                }
            }
        }
        if (qsw_dma_rows_put(ore + pos, lVre, HS, 12, ns, 4) != 0 ||
            qsw_dma_rows_put(oim + pos, lVim, HS, 12, ns, 4) != 0) {
            a->error = 1; return;
        }
    }
}

/* ---------------- spatial-SoA c64 half of production dslash ---------------- */
static void dslash_soa_p1_c64(QswDslashArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];
    const int Tdim = a->dims[3], Ht = Tdim / 2;
    const int target = a->parity, source = 1 - target;
    const int gs_b = a->dagger ? 1 : -1;
    const int64_t HS = a->half_sites, vlen = 12 * HS;
    const int Gx = a->grid[0], Gt = a->grid[3];
    const int64_t Fx = (int64_t)Y * Z * Ht;
    const int64_t Ft = (int64_t)X * Y * Z;
    const float *in_re = (const float *)a->in;
    const float *in_im = in_re + vlen;
    const float *g_re = (const float *)a->gauge;
    const float *g_im = g_re + 72 * HS;
    const int span_cap = 768;
    float *ldm_out_re = (float *)qsw_ldm_pool;
    float *ldm_out_im = ldm_out_re + 12 * span_cap;
    float *ldm_src_re = ldm_out_im + 12 * span_cap;
    float *ldm_src_im = ldm_src_re + 12 * span_cap;
    float *ldm_g_re = ldm_src_im + 12 * span_cap;
    float *ldm_g_im = ldm_g_re + 9 * span_cap;
    int64_t pos, base_hi;
    int len, c, i;
    if (Ht <= 0 || HS <= 0) { a->error = 2; return; }
    if (66 * span_cap * 4 > QSW_LDM_POOL_BYTES) { a->error = 2; return; }
    if (Gx > 1) {
        int sign_hi = (a->coord[0] == Gx - 1) ? a->phase[0] : 1;
        int span = span_cap;
        base_hi = ((int64_t)(X - 1) * Y * Z) * Ht;
        if (Fx < span) span = (int)Fx;
        /* low x face raw source: send_fwd[0] */
        for (pos = (int64_t)tid * span; pos < Fx;
             pos += (int64_t)64 * span) {
            int n = (int)((Fx - pos < span) ? (Fx - pos) : span);
            float *fr = (float *)a->send_fwd[0];
            float *fi = fr + 12 * Fx;
            if (qsw_dma_rows_get(ldm_src_re, in_re + pos, HS, 12, n, 4) != 0 ||
                qsw_dma_rows_get(ldm_src_im, in_im + pos, HS, 12, n, 4) != 0 ||
                qsw_dma_rows_put(fr + pos, ldm_src_re, Fx, 12, n, 4) != 0 ||
                qsw_dma_rows_put(fi + pos, ldm_src_im, Fx, 12, n, 4) != 0) {
                a->error = 1; return;
            }
        }
        /* high x face backward-hop contribution: send_bwd[0] */
        for (pos = (int64_t)tid * span; pos < Fx;
             pos += (int64_t)64 * span) {
            int n = (int)((Fx - pos < span) ? (Fx - pos) : span);
            float *br = (float *)a->send_bwd[0];
            float *bi = br + 12 * Fx;
            int64_t gbase = (int64_t)(source * 36 + 0) * HS + base_hi + pos;
            if (qsw_dma_rows_get(ldm_g_re, g_re + gbase, 4 * HS, 9, n, 4) != 0 ||
                qsw_dma_rows_get(ldm_g_im, g_im + gbase, 4 * HS, 9, n, 4) != 0 ||
                qsw_dma_rows_get(ldm_src_re, in_re + base_hi + pos,
                                 HS, 12, n, 4) != 0 ||
                qsw_dma_rows_get(ldm_src_im, in_im + base_hi + pos,
                                 HS, 12, n, 4) != 0) {
                a->error = 1; return;
            }
            for (i = 0; i < 12 * n; ++i) {
                ldm_out_re[i] = 0.0f; ldm_out_im[i] = 0.0f;
            }
            qsw_hsp64_soa(ldm_src_re, ldm_src_im, n,
                          ldm_g_re, ldm_g_im, n,
                          0, 1, gs_b, sign_hi,
                          ldm_out_re, ldm_out_im, n, 0, 0, 0, n);
            if (qsw_dma_rows_put(br + pos, ldm_out_re, Fx, 12, n, 4) != 0 ||
                qsw_dma_rows_put(bi + pos, ldm_out_im, Fx, 12, n, 4) != 0) {
                a->error = 1; return;
            }
        }
    }
    if (Gt > 1) {
        int sign_t = (a->coord[3] == Gt - 1) ? a->phase[3] : 1;
        int sp = span_cap < 64 ? span_cap : 64;
        if (Ft < sp) sp = (int)Ft;
        /* low time raw slice: send_fwd[3] */
        for (pos = (int64_t)tid * sp; pos < Ft;
             pos += (int64_t)64 * sp) {
            int n = (int)((Ft - pos < sp) ? (Ft - pos) : sp);
            float *fr = (float *)a->send_fwd[3];
            float *fi = fr + 12 * Ft;
            for (c = 0; c < 12; ++c) {
                if (qsw_dma_rows_get(ldm_src_re + c * n,
                                     in_re + (int64_t)c * HS + pos * Ht,
                                     Ht, n, 1, 4) != 0 ||
                    qsw_dma_rows_get(ldm_src_im + c * n,
                                     in_im + (int64_t)c * HS + pos * Ht,
                                     Ht, n, 1, 4) != 0) {
                    a->error = 1; return;
                }
            }
            if (qsw_dma_rows_put(fr + pos, ldm_src_re, Ft, 12, n, 4) != 0 ||
                qsw_dma_rows_put(fi + pos, ldm_src_im, Ft, 12, n, 4) != 0) {
                a->error = 1; return;
            }
        }
        /* high time backward-hop contribution: send_bwd[3] */
        for (pos = (int64_t)tid * sp; pos < Ft;
             pos += (int64_t)64 * sp) {
            int n = (int)((Ft - pos < sp) ? (Ft - pos) : sp);
            int64_t base_hi_t = pos * Ht + (Ht - 1);
            float *br = (float *)a->send_bwd[3];
            float *bi = br + 12 * Ft;
            for (c = 0; c < 9; ++c) {
                int row = source * 36 + c * 4 + 3;
                if (qsw_dma_rows_get(ldm_g_re + c * n,
                                     g_re + (int64_t)row * HS + base_hi_t,
                                     Ht, n, 1, 4) != 0 ||
                    qsw_dma_rows_get(ldm_g_im + c * n,
                                     g_im + (int64_t)row * HS + base_hi_t,
                                     Ht, n, 1, 4) != 0) {
                    a->error = 1; return;
                }
            }
            for (c = 0; c < 12; ++c) {
                if (qsw_dma_rows_get(ldm_src_re + c * n,
                                     in_re + (int64_t)c * HS + base_hi_t,
                                     Ht, n, 1, 4) != 0 ||
                    qsw_dma_rows_get(ldm_src_im + c * n,
                                     in_im + (int64_t)c * HS + base_hi_t,
                                     Ht, n, 1, 4) != 0) {
                    a->error = 1; return;
                }
            }
            for (i = 0; i < 12 * n; ++i) {
                ldm_out_re[i] = 0.0f; ldm_out_im[i] = 0.0f;
            }
            qsw_hsp64_soa(ldm_src_re, ldm_src_im, n,
                          ldm_g_re, ldm_g_im, n,
                          3, 1, gs_b, sign_t,
                          ldm_out_re, ldm_out_im, n, 0, 0, 0, n);
            if (qsw_dma_rows_put(br + pos, ldm_out_re, Ft, 12, n, 4) != 0 ||
                qsw_dma_rows_put(bi + pos, ldm_out_im, Ft, 12, n, 4) != 0) {
                a->error = 1; return;
            }
        }
    }
    (void)len;
}

static void dslash_soa_p2_c64(QswDslashArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];
    const int Tdim = a->dims[3], Ht = Tdim / 2;
    const int target = a->parity, source = 1 - target;
    const int gs_f = a->dagger ? -1 : 1, gs_b = -gs_f;
    const int64_t HS = a->half_sites, vlen = 12 * HS;
    const int Gx = a->grid[0], Gy = a->grid[1];
    const int Gz = a->grid[2], Gt = a->grid[3];
    const int64_t face_sites[4] = {
        (int64_t)Y * Z * Ht, (int64_t)X * Z * Ht,
        (int64_t)X * Y * Ht, (int64_t)X * Y * Z
    };
    const int hp_fwd[4] = {
        (Gx > 1 && a->coord[0] == Gx - 1) ? a->phase[0] : 1,
        (Gy > 1 && a->coord[1] == Gy - 1) ? a->phase[1] : 1,
        (Gz > 1 && a->coord[2] == Gz - 1) ? a->phase[2] : 1,
        (Gt > 1 && a->coord[3] == Gt - 1) ? a->phase[3] : 1
    };
    const float *in_re = (const float *)a->in;
    const float *in_im = in_re + vlen;
    const float *g_re = (const float *)a->gauge;
    const float *g_im = g_re + 72 * HS;
    float *out_re = (float *)a->out;
    float *out_im = out_re + vlen;
    int tz = 1, span = 0, nzt, cand;
    int64_t nblk, blk;
    float *ldm_out_re, *ldm_out_im, *ldm_src_re, *ldm_src_im, *ldm_g_re, *ldm_g_im;
    if (Ht <= 0 || Gy != 1 || Gz != 1) { a->error = 2; return; }
    for (cand = Z; cand >= 1; --cand) {
        int64_t bytes;
        if (Z % cand) continue;
        span = cand * Ht;
        bytes = (int64_t)66 * span * 4 + 512;
        if (bytes <= (int64_t)QSW_LDM_POOL_BYTES) { tz = cand; break; }
    }
    if (tz < 1 || span <= 0) { a->error = 2; return; }
    nzt = Z / tz;
    nblk = (int64_t)X * Y * nzt;
    {
        size_t psz = (size_t)12 * span * 4u;
        size_t gsz = (size_t)9 * span * 4u;
        size_t o1 = 0;
        size_t o2 = (o1 + psz + 63u) & ~(size_t)63u;
        size_t o3 = (o2 + psz + 63u) & ~(size_t)63u;
        size_t o4 = (o3 + psz + 63u) & ~(size_t)63u;
        size_t o5 = (o4 + psz + 63u) & ~(size_t)63u;
        size_t o6 = (o5 + gsz + 63u) & ~(size_t)63u;
        if (o6 + gsz > QSW_LDM_POOL_BYTES) { a->error = 2; return; }
        ldm_out_re = (float *)(qsw_ldm_pool + o1);
        ldm_out_im = (float *)(qsw_ldm_pool + o2);
        ldm_src_re = (float *)(qsw_ldm_pool + o3);
        ldm_src_im = (float *)(qsw_ldm_pool + o4);
        ldm_g_re = (float *)(qsw_ldm_pool + o5);
        ldm_g_im = (float *)(qsw_ldm_pool + o6);
    }
#define S2_SRC(BASE, LEN)                                                      \
    do {                                                                       \
        if (qsw_dma_rows_get(ldm_src_re, in_re + (BASE), HS, 12, (LEN), 4) != 0 || \
            qsw_dma_rows_get(ldm_src_im, in_im + (BASE), HS, 12, (LEN), 4) != 0) { \
            a->error = 1; return;                                              \
        }                                                                      \
    } while (0)
#define S2_G(LEN)                                                              \
    do {                                                                       \
        if (qsw_dma_rows_get(ldm_g_re, g_re + gslot, 4 * HS, 9, (LEN), 4) != 0 || \
            qsw_dma_rows_get(ldm_g_im, g_im + gslot, 4 * HS, 9, (LEN), 4) != 0) { \
            a->error = 1; return;                                              \
        }                                                                      \
    } while (0)
#define S2_HOP(DIR, DAG, GS, SIGN, SB, GB, OB, CNT)                            \
    qsw_hsp64_soa(ldm_src_re, ldm_src_im, span, ldm_g_re, ldm_g_im, span,      \
                  (DIR), (DAG), (GS), (SIGN), ldm_out_re, ldm_out_im, span,    \
                  (SB), (GB), (OB), (CNT))
    for (blk = tid; blk < nblk; blk += 64) {
        int zt = (int)(blk % nzt);
        int64_t rem = blk / nzt;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int z0 = zt * tz;
        int64_t base_tile = ((int64_t)(x * Y + y) * Z + z0) * Ht;
        int64_t own_xy = ((int64_t)(x * Y + y) * Z);
        int64_t gslot;
        int d, zl, i;
        for (i = 0; i < 12 * span; ++i) {
            ldm_out_re[i] = 0.0f; ldm_out_im[i] = 0.0f;
        }
        for (d = 0; d < 2; ++d) {
            const int dim = (d == 0) ? X : Y;
            const int cur = (d == 0) ? x : y;
            const int gdim = (d == 0) ? Gx : 1;
            int n[2], dag, sign;
            int gs;
            n[0] = x; n[1] = y;
            if (cur + 1 < dim) {
                int64_t nb_base;
                n[d] = cur + 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                gslot = (int64_t)(target * 36 + d) * HS + base_tile;
                S2_G(span);
                S2_SRC(nb_base, span);
                S2_HOP(d, 0, gs_f, 1, 0, 0, 0, span);
            } else if (gdim == 1) {
                int64_t nb_base;
                n[d] = 0;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                gslot = (int64_t)(target * 36 + d) * HS + base_tile;
                S2_G(span);
                S2_SRC(nb_base, span);
                S2_HOP(d, 0, gs_f, a->phase[d], 0, 0, 0, span);
            } else {
                int64_t fb = ((int64_t)y * Z + z0) * Ht;
                const float *fr = (const float *)a->recv_fwd[d];
                const float *fi = fr + 12 * face_sites[d];
                gslot = (int64_t)(target * 36 + d) * HS + base_tile;
                S2_G(span);
                if (qsw_dma_rows_get(ldm_src_re, fr + fb, face_sites[d],
                                     12, span, 4) != 0 ||
                    qsw_dma_rows_get(ldm_src_im, fi + fb, face_sites[d],
                                     12, span, 4) != 0) {
                    a->error = 1; return;
                }
                S2_HOP(d, 0, gs_f, hp_fwd[d], 0, 0, 0, span);
            }
            n[0] = x; n[1] = y;
            dag = 1;
            if (cur > 0) {
                int64_t nb_base;
                n[d] = cur - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                gslot = (int64_t)(source * 36 + d) * HS + nb_base;
                S2_G(span);
                S2_SRC(nb_base, span);
                S2_HOP(d, 1, gs_b, 1, 0, 0, 0, span);
            } else if (gdim == 1) {
                int64_t nb_base;
                n[d] = dim - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                gslot = (int64_t)(source * 36 + d) * HS + nb_base;
                S2_G(span);
                S2_SRC(nb_base, span);
                S2_HOP(d, 1, gs_b, a->phase[d], 0, 0, 0, span);
            } else {
                int64_t fb = ((int64_t)y * Z + z0) * Ht;
                const float *fr = (const float *)a->recv_bwd[d];
                const float *fi = fr + 12 * face_sites[d];
                if (qsw_dma_rows_get(ldm_src_re, fr + fb, face_sites[d],
                                     12, span, 4) != 0 ||
                    qsw_dma_rows_get(ldm_src_im, fi + fb, face_sites[d],
                                     12, span, 4) != 0) {
                    a->error = 1; return;
                }
                for (i = 0; i < 12 * span; ++i) {
                    ldm_out_re[i] += ldm_src_re[i];
                    ldm_out_im[i] += ldm_src_im[i];
                }
            }
        }
        if (z0 + tz < Z) {
            int64_t nb_base = (own_xy + z0 + 1) * Ht;
            gslot = (int64_t)(target * 36 + 2) * HS + base_tile;
            S2_G(span);
            S2_SRC(nb_base, span);
            S2_HOP(2, 0, gs_f, 1, 0, 0, 0, span);
        } else {
            int s1 = (tz - 1) * Ht, off = (tz - 1) * Ht;
            gslot = (int64_t)(target * 36 + 2) * HS + base_tile;
            S2_G(span);
            if (s1 > 0) {
                int64_t nb_base = (own_xy + z0 + 1) * Ht;
                S2_SRC(nb_base, s1);
                qsw_hsp64_soa(ldm_src_re, ldm_src_im, s1,
                              ldm_g_re, ldm_g_im, span,
                              2, 0, gs_f, 1, ldm_out_re, ldm_out_im, span,
                              0, 0, 0, s1);
            }
            {
                int64_t nb_base = own_xy * Ht;
                S2_SRC(nb_base, Ht);
                qsw_hsp64_soa(ldm_src_re, ldm_src_im, Ht,
                              ldm_g_re, ldm_g_im, span,
                              2, 0, gs_f, a->phase[2],
                              ldm_out_re, ldm_out_im, span, 0, off, off, Ht);
            }
        }
        if (z0 > 0) {
            int64_t nb_base = (own_xy + z0 - 1) * Ht;
            gslot = (int64_t)(source * 36 + 2) * HS + nb_base;
            S2_G(span);
            S2_SRC(nb_base, span);
            S2_HOP(2, 1, gs_b, 1, 0, 0, 0, span);
        } else {
            int s1 = (tz - 1) * Ht;
            if (s1 > 0) {
                int64_t nb_base = own_xy * Ht;
                gslot = (int64_t)(source * 36 + 2) * HS + nb_base;
                S2_G(s1);
                S2_SRC(nb_base, s1);
                qsw_hsp64_soa(ldm_src_re, ldm_src_im, s1,
                              ldm_g_re, ldm_g_im, s1,
                              2, 1, gs_b, 1, ldm_out_re, ldm_out_im, span,
                              0, 0, Ht, s1);
            }
            {
                int64_t nb_base = (own_xy + Z - 1) * Ht;
                gslot = (int64_t)(source * 36 + 2) * HS + nb_base;
                S2_G(Ht);
                S2_SRC(nb_base, Ht);
                qsw_hsp64_soa(ldm_src_re, ldm_src_im, Ht,
                              ldm_g_re, ldm_g_im, Ht,
                              2, 1, gs_b, a->phase[2],
                              ldm_out_re, ldm_out_im, span, 0, 0, 0, Ht);
            }
        }
        {
            int64_t gof = (int64_t)(target * 36 + 3) * HS + base_tile;
            int64_t gob = (int64_t)(source * 36 + 3) * HS + base_tile;
            gslot = gof;
            S2_G(span);
            S2_SRC(base_tile, span);
            for (zl = 0; zl < tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 0) {
                    S2_HOP(3, 0, gs_f, 1, off, off, off, Ht);
                } else {
                    if (Ht > 1)
                        S2_HOP(3, 0, gs_f, 1, off + 1, off, off, Ht - 1);
                    if (Gt == 1) {
                        S2_HOP(3, 0, gs_f, a->phase[3], off,
                               off + Ht - 1, off + Ht - 1, 1);
                    } else {
                        int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                        const float *fr = (const float *)a->recv_fwd[3];
                        const float *fi = fr + 12 * face_sites[3];
                        float sfr[12], sfi[12];
                        for (i = 0; i < 12; ++i) {
                            sfr[i] = fr[(int64_t)i * face_sites[3] + xyz];
                            sfi[i] = fi[(int64_t)i * face_sites[3] + xyz];
                        }
                        qsw_hsp64_soa(sfr, sfi, 1, ldm_g_re, ldm_g_im, span,
                                      3, 0, gs_f, hp_fwd[3],
                                      ldm_out_re, ldm_out_im, span,
                                      0, off + Ht - 1, off + Ht - 1, 1);
                    }
                }
            }
            gslot = gob;
            S2_G(span);
            S2_SRC(base_tile, span);
            for (zl = 0; zl < tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 1) {
                    S2_HOP(3, 1, gs_b, 1, off, off, off, Ht);
                } else {
                    if (Ht > 1)
                        S2_HOP(3, 1, gs_b, 1, off, off, off + 1, Ht - 1);
                    if (Gt == 1) {
                        S2_HOP(3, 1, gs_b, a->phase[3], off + Ht - 1,
                               off + Ht - 1, off, 1);
                    } else {
                        int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                        const float *fr = (const float *)a->recv_bwd[3];
                        const float *fi = fr + 12 * face_sites[3];
                        for (i = 0; i < 12; ++i) {
                            ldm_out_re[(int64_t)i * span + off] +=
                                fr[(int64_t)i * face_sites[3] + xyz];
                            ldm_out_im[(int64_t)i * span + off] +=
                                fi[(int64_t)i * face_sites[3] + xyz];
                        }
                    }
                }
            }
        }
        if (qsw_dma_rows_put(out_re + base_tile, ldm_out_re,
                             HS, 12, span, 4) != 0 ||
            qsw_dma_rows_put(out_im + base_tile, ldm_out_im,
                             HS, 12, span, 4) != 0) {
            a->error = 1; return;
        }
    }
#undef S2_HOP
#undef S2_G
#undef S2_SRC
}

/* ---------------- spatial-SoA scalar vec/dot kernels (c64/c128) --------- */
static inline int soa_get_plane(float *dst, const void *vec, int64_t len,
                                int64_t pos, int n, int half)
{
    const float *base = (const float *)vec + (half ? len : 0);
    return qsw_dma_contig_get(dst, (void *)(base + pos), (int64_t)n * 4);
}
static inline int soa_put_plane(void *vec, const float *src, int64_t len,
                                int64_t pos, int n, int half)
{
    float *base = (float *)vec + (half ? len : 0);
    return qsw_dma_contig_put(base + pos, (void *)src, (int64_t)n * 4);
}

static void qsw_soa_vec_run(QswVecArgs *v, int tid, int64_t len, int elem)
{
    int64_t start = (len * tid) / 64;
    int64_t end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (6 * 4));
    size_t stride = (size_t)maxe * 4u * 2u;
    float *la, *lb, *lc;
    int64_t pos;
    if (maxe < 1 || elem != 8) return;
    stride = (stride + 63u) & ~(size_t)63u;
    la = (float *)qsw_ldm_pool;
    lb = (float *)(qsw_ldm_pool + stride);
    lc = (float *)(qsw_ldm_pool + 2 * stride);
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        int i;
        if (v->a && (soa_get_plane(la, v->a, len, pos, n, 0) != 0 ||
                     soa_get_plane(la + maxe, v->a, len, pos, n, 1) != 0))
            return;
        if (v->b && (soa_get_plane(lb, v->b, len, pos, n, 0) != 0 ||
                     soa_get_plane(lb + maxe, v->b, len, pos, n, 1) != 0))
            return;
        if (v->c && (soa_get_plane(lc, v->c, len, pos, n, 0) != 0 ||
                     soa_get_plane(lc + maxe, v->c, len, pos, n, 1) != 0))
            return;
        for (i = 0; i < n; ++i) {
            double ar = la[i], ai = la[maxe + i];
            double br = lb[i], bi = lb[maxe + i];
            double cr = lc[i], ci = lc[maxe + i];
            double rr = 0.0, ri = 0.0;
            double alr = v->alpha_re, ali = v->alpha_im;
            double omr = v->omega_re, omi = v->omega_im;
            double btr = v->beta_re, bti = v->beta_im;
            switch (v->mode) {
            case 0: rr = 0.0; ri = 0.0; break;
            case 1: rr = ar; ri = ai; break;
            case 2:
                rr = ar + (alr * br - ali * bi);
                ri = ai + (alr * bi + ali * br);
                break;
            case 3:
                rr = ar + (alr * br - ali * bi) + (omr * cr - omi * ci);
                ri = ai + (alr * bi + ali * br) + (omr * ci + omi * cr);
                break;
            case 4: {
                double dr = br - (omr * cr - omi * ci);
                double di = bi - (omr * ci + omi * cr);
                rr = ar + (btr * dr - bti * di);
                ri = ai + (btr * di + bti * dr);
                break;
            }
            case 5:
                rr = alr * ar - ali * ai;
                ri = alr * ai + ali * ar;
                break;
            default: rr = ar; ri = ai; break;
            }
            la[i] = (float)rr;
            la[maxe + i] = (float)ri;
        }
        if (soa_put_plane(v->out, la, len, pos, n, 0) != 0 ||
            soa_put_plane(v->out, la + maxe, len, pos, n, 1) != 0)
            return;
    }
}
static void qsw_soa_dot_run(QswDotArgs *d, int tid, int64_t len, int elem)
{
    int64_t start = (len * tid) / 64, end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (8 * 4));
    size_t psz = (size_t)maxe * 4u;
    float *la, *lb;
    double sr = 0.0, si = 0.0;
    int64_t pos;
    if (maxe < 1 || elem != 8) { d->partials[tid].re = 0; d->partials[tid].im = 0; return; }
    la = (float *)qsw_ldm_pool;
    lb = (float *)(qsw_ldm_pool + ((psz * 2 + 63u) & ~(size_t)63u));
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        int i;
        if (soa_get_plane(la, d->a, len, pos, n, 0) != 0 ||
            soa_get_plane(la + maxe, d->a, len, pos, n, 1) != 0 ||
            soa_get_plane(lb, d->b, len, pos, n, 0) != 0 ||
            soa_get_plane(lb + maxe, d->b, len, pos, n, 1) != 0) return;
        for (i = 0; i < n; ++i) {
            double ar = la[i], ai = la[maxe + i];
            double br = lb[i], bi = lb[maxe + i];
            sr += ar * br + ai * bi;
            si += ar * bi - ai * br;
        }
    }
    d->partials[tid].re = sr; d->partials[tid].im = si;
}
static void qsw_soa_vec2_dot_run(QswVec2DotArgs *v, int tid, int64_t len,
                                 int elem)
{
    int64_t start = (len * tid) / 64, end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (6 * 4));
    size_t psz = (size_t)maxe * 4u;
    float *la, *lb;
    double sr = 0.0;
    int64_t pos;
    if (maxe < 1 || elem != 8) { v->partials[tid].re = 0; v->partials[tid].im = 0; return; }
    la = (float *)qsw_ldm_pool;
    lb = (float *)(qsw_ldm_pool + ((psz * 2 + 63u) & ~(size_t)63u));
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        int i;
        if (soa_get_plane(la, v->a, len, pos, n, 0) != 0 ||
            soa_get_plane(la + maxe, v->a, len, pos, n, 1) != 0 ||
            soa_get_plane(lb, v->b, len, pos, n, 0) != 0 ||
            soa_get_plane(lb + maxe, v->b, len, pos, n, 1) != 0) return;
        for (i = 0; i < n; ++i) {
            double ar = la[i], ai = la[maxe + i];
            double br = lb[i], bi = lb[maxe + i];
            double rr = ar + (v->alpha_re * br - v->alpha_im * bi);
            double ri = ai + (v->alpha_re * bi + v->alpha_im * br);
            la[i] = (float)rr; la[maxe + i] = (float)ri;
            sr += rr * rr + ri * ri;
        }
        if (soa_put_plane(v->out, la, len, pos, n, 0) != 0 ||
            soa_put_plane(v->out, la + maxe, len, pos, n, 1) != 0) return;
    }
    v->partials[tid].re = sr; v->partials[tid].im = 0.0;
    (void)psz;
}
static void qsw_soa_dot2_run(QswDot2Args *d, int tid, int64_t len, int elem)
{
    int64_t start = (len * tid) / 64, end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (6 * 4));
    size_t psz = (size_t)maxe * 4u;
    float *la, *lb;
    double abr = 0.0, abi = 0.0, aar = 0.0;
    int64_t pos;
    if (maxe < 1 || elem != 8) {
        d->partials_ab[tid].re = 0; d->partials_ab[tid].im = 0;
        d->partials_aa[tid].re = 0; d->partials_aa[tid].im = 0;
        return;
    }
    la = (float *)qsw_ldm_pool;
    lb = (float *)(qsw_ldm_pool + ((psz * 2 + 63u) & ~(size_t)63u));
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        int i;
        if (soa_get_plane(la, d->a, len, pos, n, 0) != 0 ||
            soa_get_plane(la + maxe, d->a, len, pos, n, 1) != 0 ||
            soa_get_plane(lb, d->b, len, pos, n, 0) != 0 ||
            soa_get_plane(lb + maxe, d->b, len, pos, n, 1) != 0) return;
        for (i = 0; i < n; ++i) {
            double ar = la[i], ai = la[maxe + i];
            double br = lb[i], bi = lb[maxe + i];
            abr += ar * br + ai * bi;
            abi += ar * bi - ai * br;
            aar += ar * ar + ai * ai;
        }
    }
    d->partials_ab[tid].re = abr; d->partials_ab[tid].im = abi;
    d->partials_aa[tid].re = aar; d->partials_aa[tid].im = 0.0;
}
