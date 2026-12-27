/*
 * Experiment note (2026-12-25): this 8-RHS qsw_v8 path is opt-in
 * (PYQSW_MRHS_V8=1); Clover matrix sharing is ~3x/RHS faster, but dslash
 * halo/source traffic scales with RHS and vec/dot are scalar-double slow, so
 * L24 batch8 is not yet competitive with the 12-core-group single-source path.
 *
 * qsw_simd_v8_ldm.h — multi-RHS qsw_v8 (8 RHS lanes) c64 LDM kernels:
 * Clover compact site-major apply, production dslash phase1/phase2, and
 * vector/dot kernels.  One vector is [12][HS] qsw_v8 entries (64 B each,
 * 8 complex RHS lanes); gauge remains scalar qsw_c64, Clover inverse uses
 * the mixed cache site-major [HS][72] layout.
 */
#include "qsw_simd_v8.h"

static int gauge_recon_ldm_c64(qsw_c64 *g, int stride);

static inline qsw_v8c qsw_v8c_sub(qsw_v8c a, qsw_v8c b)
{
    qsw_v8c r;
    r.re = simd_vsubs(a.re, b.re);
    r.im = simd_vsubs(a.im, b.im);
    return r;
}
static inline qsw_v8c qsw_v8c_scale(qsw_v8c a, float s)
{
    floatv8 sv = qsw_v8_bc(s);
    qsw_v8c r;
    r.re = simd_vmuls(a.re, sv);
    r.im = simd_vmuls(a.im, sv);
    return r;
}

static void clover_apply_compact_sm_v8_c64(QswCloverApplyArgs *a, int tid)
{
    const int mode = a->mode;
    const float scale = (float)a->scale;
    const int64_t HS = a->half_sites;
    const qsw_c64 *clover = (const qsw_c64 *)a->clover;
    const qsw_v8 *src = (const qsw_v8 *)a->src;
    const qsw_v8 *sub = (const qsw_v8 *)a->subtract;
    qsw_v8 *out = (qsw_v8 *)a->out;
    int max_sites = (int)(QSW_LDM_POOL_SAFE_BYTES /
        ((int64_t)(72 * 8 + 12 * 64 * (mode != 0 ? 2 : 1))));
    int64_t start = (HS * tid) / 64;
    int64_t end = (HS * (tid + 1)) / 64;
    int64_t pos;
    int dot_on = (a->dot_mode && mode == 1 && a->dot_ab != 0 &&
                  a->dot_aa != 0);
    double dabr[8] = {0,0,0,0,0,0,0,0};
    double dabi[8] = {0,0,0,0,0,0,0,0};
    double daa[8] = {0,0,0,0,0,0,0,0};
    if (max_sites < 1 || mode < 0 || mode > 2 || HS <= 0) {
        if (tid == 0) a->error = 1;
        return;
    }
    for (pos = start; pos < end; pos += max_sites) {
        int ns = (int)((end - pos < max_sites) ? (end - pos) : max_sites);
        size_t a_bytes = (size_t)ns * 72u * 8u;
        size_t v_bytes = (size_t)ns * 12u * 64u;
        size_t v_off = (a_bytes + 63u) & ~(size_t)63u;
        size_t s_off = (v_off + v_bytes + 63u) & ~(size_t)63u;
        size_t total = s_off + (mode != 0 ? v_bytes : 0u);
        qsw_c64 *lA;
        qsw_v8 *lV, *lS = 0;
        int s, row, col;
        if (total > QSW_LDM_POOL_BYTES) { a->error = 1; return; }
        lA = (qsw_c64 *)qsw_ldm_pool;
        lV = (qsw_v8 *)(qsw_ldm_pool + v_off);
        if (mode != 0) lS = (qsw_v8 *)(qsw_ldm_pool + s_off);
        if (qsw_dma_contig_get(lA, (const void *)(clover + pos * 72),
                               ns * 72 * 8) != 0 ||
            qsw_dma_rows_get(lV, (const void *)(src + pos), HS, 12, ns, 64) != 0 ||
            (mode != 0 &&
             qsw_dma_rows_get(lS, (const void *)(sub + pos), HS, 12, ns, 64) != 0)) {
            a->error = 1; return;
        }
        for (s = 0; s < ns; ++s) {
            qsw_v8c pr[12];
            for (row = 0; row < 12; ++row) {
                int blk = (row < 6) ? 0 : 1;
                int cbase = blk * 6;
                int bslot = blk * 36 + (row - cbase) * 6;
                qsw_v8c sum = qsw_v8c_zero();
                for (col = 0; col < 6; ++col) {
                    int slot = bslot + col;
                    int xrow = cbase + col;
                    qsw_c64 av = lA[(int64_t)s * 72 + slot];
                    qsw_v8c xv = qsw_v8c_load(
                        (mode == 2 ? &lS[(int64_t)xrow * ns + s]
                                   : &lV[(int64_t)xrow * ns + s]));
                    sum = qsw_v8c_add(sum, qsw_v8c_mul_s(xv, &av));
                }
                if (mode == 1) {
                    qsw_v8c sv = qsw_v8c_load(&lS[(int64_t)row * ns + s]);
                    pr[row] = qsw_v8c_sub(sum, qsw_v8c_scale(sv, scale));
                } else if (mode == 2) {
                    qsw_v8c vv = qsw_v8c_load(&lV[(int64_t)row * ns + s]);
                    pr[row] = qsw_v8c_sub(vv, qsw_v8c_scale(sum, scale));
                } else {
                    pr[row] = sum;
                }
            }
            if (dot_on) {
                floatv8 fabr = qsw_v8_bc(0.0f), fabi = qsw_v8_bc(0.0f),
                        faa = qsw_v8_bc(0.0f);
                float t0[8] __attribute__((aligned(32)));
                float t1[8] __attribute__((aligned(32)));
                float t2[8] __attribute__((aligned(32)));
                int q;
                for (row = 0; row < 12; ++row) {
                    qsw_v8c rv = qsw_v8c_load(&lV[(int64_t)row * ns + s]);
                    qsw_v8c ov = pr[row];
                    fabr = simd_vadds(fabr,
                        simd_vadds(simd_vmuls(ov.re, rv.re),
                                   simd_vmuls(ov.im, rv.im)));
                    fabi = simd_vadds(fabi,
                        simd_vsubs(simd_vmuls(ov.re, rv.im),
                                   simd_vmuls(ov.im, rv.re)));
                    faa = simd_vadds(faa,
                        simd_vadds(simd_vmuls(ov.re, ov.re),
                                   simd_vmuls(ov.im, ov.im)));
                }
                simd_store(fabr, t0); simd_store(fabi, t1);
                simd_store(faa, t2);
                for (q = 0; q < 8; ++q) {
                    dabr[q] += t0[q]; dabi[q] += t1[q]; daa[q] += t2[q];
                }
            }
            for (row = 0; row < 12; ++row)
                qsw_v8c_store(&lV[(int64_t)row * ns + s], pr[row]);
        }
        if (qsw_dma_rows_put(out + pos, lV, HS, 12, ns, 64) != 0) {
            a->error = 1; return;
        }
    }
    if (dot_on) {
        int q;
        for (q = 0; q < 8; ++q) {
            a->dot_ab[tid * 8 + q].re = dabr[q];
            a->dot_ab[tid * 8 + q].im = dabi[q];
            a->dot_aa[tid * 8 + q].re = daa[q];
            a->dot_aa[tid * 8 + q].im = 0.0;
        }
    }
}

/* ---------------- multi-RHS qsw_v8 vector / dot kernels ---------------- */
static void qsw_v8_vec_run(QswVecBatchArgs *v, int tid)
{
    int64_t len = v->len;
    int64_t start = (len * tid) / 64, end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (3 * 64));
    size_t stride = (size_t)maxe * 64u;
    qsw_v8 *la, *lb, *lc;
    float sar[8] __attribute__((aligned(32)));
    float sai[8] __attribute__((aligned(32)));
    float somr[8] __attribute__((aligned(32)));
    float somi[8] __attribute__((aligned(32)));
    float sbr[8] __attribute__((aligned(32)));
    float sbi[8] __attribute__((aligned(32)));
    floatv8 alr, ali, omr, omi, btr, bti, gr, gi;
    int mode = v->mode;
    int r;
    int64_t pos;
    if (maxe < 1) return;
    for (r = 0; r < 8; ++r) {
        sar[r] = (float)v->alpha_re[r]; sai[r] = (float)v->alpha_im[r];
        somr[r] = (float)v->omega_re[r]; somi[r] = (float)v->omega_im[r];
        sbr[r] = (float)v->beta_re[r]; sbi[r] = (float)v->beta_im[r];
    }
    simd_load(alr, sar); simd_load(ali, sai);
    simd_load(omr, somr); simd_load(omi, somi);
    simd_load(btr, sbr); simd_load(bti, sbi);
    if (mode == 4) {
        gr = simd_vsubs(simd_vmuls(btr, omr), simd_vmuls(bti, omi));
        gi = simd_vadds(simd_vmuls(btr, omi), simd_vmuls(bti, omr));
    } else {
        gr = omr; gi = omi;
    }
    stride = (stride + 63u) & ~(size_t)63u;
    la = (qsw_v8 *)qsw_ldm_pool;
    lb = (qsw_v8 *)(qsw_ldm_pool + stride);
    lc = (qsw_v8 *)(qsw_ldm_pool + 2 * stride);
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        int i;
        if (v->a && qsw_dma_contig_get(la, (const void *)((const qsw_v8 *)v->a + pos),
                                       (int64_t)n * 64) != 0) return;
        if (v->b && mode >= 2 && mode <= 4 &&
            qsw_dma_contig_get(lb, (const void *)((const qsw_v8 *)v->b + pos),
                               (int64_t)n * 64) != 0) return;
        if (v->c && (mode == 3 || mode == 4) &&
            qsw_dma_contig_get(lc, (const void *)((const qsw_v8 *)v->c + pos),
                               (int64_t)n * 64) != 0) return;
        switch (mode) {
        case 0:
            for (i = 0; i < n; ++i) {
                floatv8 z = qsw_v8_bc(0.0f);
                simd_store(z, la[i].re); simd_store(z, la[i].im);
            }
            break;
        case 1:
            break;
        case 2:
            for (i = 0; i < n; ++i) {
                floatv8 ar, ai, br, bi, rr, ri;
                simd_load(ar, la[i].re); simd_load(ai, la[i].im);
                simd_load(br, lb[i].re); simd_load(bi, lb[i].im);
                rr = simd_vadds(ar, simd_vsubs(simd_vmuls(alr, br), simd_vmuls(ali, bi)));
                ri = simd_vadds(ai, simd_vadds(simd_vmuls(alr, bi), simd_vmuls(ali, br)));
                simd_store(rr, la[i].re); simd_store(ri, la[i].im);
            }
            break;
        case 3:
            for (i = 0; i < n; ++i) {
                floatv8 br, bi, cr, ci, tr, ti, ar, ai;
                simd_load(br, lb[i].re); simd_load(bi, lb[i].im);
                tr = simd_vsubs(simd_vmuls(alr, br), simd_vmuls(ali, bi));
                ti = simd_vadds(simd_vmuls(alr, bi), simd_vmuls(ali, br));
                simd_load(cr, lc[i].re); simd_load(ci, lc[i].im);
                tr = simd_vadds(tr, simd_vsubs(simd_vmuls(omr, cr), simd_vmuls(omi, ci)));
                ti = simd_vadds(ti, simd_vadds(simd_vmuls(omr, ci), simd_vmuls(omi, cr)));
                simd_load(ar, la[i].re); simd_load(ai, la[i].im);
                simd_store(simd_vadds(ar, tr), la[i].re);
                simd_store(simd_vadds(ai, ti), la[i].im);
            }
            break;
        case 4:
            for (i = 0; i < n; ++i) {
                floatv8 ar, ai, br, bi, cr, ci, tr, ti;
                simd_load(ar, la[i].re); simd_load(ai, la[i].im);
                simd_load(br, lb[i].re); simd_load(bi, lb[i].im);
                tr = simd_vsubs(simd_vmuls(btr, br), simd_vmuls(bti, bi));
                ti = simd_vadds(simd_vmuls(btr, bi), simd_vmuls(bti, br));
                simd_load(cr, lc[i].re); simd_load(ci, lc[i].im);
                tr = simd_vsubs(tr, simd_vsubs(simd_vmuls(gr, cr), simd_vmuls(gi, ci)));
                ti = simd_vsubs(ti, simd_vadds(simd_vmuls(gr, ci), simd_vmuls(gi, cr)));
                simd_store(simd_vadds(ar, tr), la[i].re);
                simd_store(simd_vadds(ai, ti), la[i].im);
            }
            break;
        case 5:
            for (i = 0; i < n; ++i) {
                floatv8 ar, ai, rr, ri;
                simd_load(ar, la[i].re); simd_load(ai, la[i].im);
                rr = simd_vsubs(simd_vmuls(alr, ar), simd_vmuls(ali, ai));
                ri = simd_vadds(simd_vmuls(alr, ai), simd_vmuls(ali, ar));
                simd_store(rr, la[i].re); simd_store(ri, la[i].im);
            }
            break;
        default:
            break;
        }
        if (qsw_dma_contig_put((qsw_v8 *)v->out + pos, la,
                               (int64_t)n * 64) != 0) return;
    }
}

static void qsw_v8_dot_run(QswDotBatchArgs *d, int tid)
{
    int64_t len = d->len;
    int64_t start = (len * tid) / 64, end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (2 * 64));
    size_t stride = (size_t)maxe * 64u;
    qsw_v8 *la, *lb;
    double sr[8], si[8];
    float tfr[8] __attribute__((aligned(32)));
    float tfi[8] __attribute__((aligned(32)));
    int r, i, blk;
    int64_t pos;
    stride = (stride + 63u) & ~(size_t)63u;
    if (maxe < 1) { for (r = 0; r < 8; ++r) { d->partials[r * 64 + tid].re = 0; d->partials[r * 64 + tid].im = 0; } return; }
    la = (qsw_v8 *)qsw_ldm_pool;
    lb = (qsw_v8 *)(qsw_ldm_pool + stride);
    for (r = 0; r < 8; ++r) { sr[r] = 0.0; si[r] = 0.0; }
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        floatv8 accr = qsw_v8_bc(0.0f), acci = qsw_v8_bc(0.0f);
        if (qsw_dma_contig_get(la, (const qsw_v8 *)d->a + pos, (int64_t)n * 64) != 0 ||
            qsw_dma_contig_get(lb, (const qsw_v8 *)d->b + pos, (int64_t)n * 64) != 0)
            break;
        for (i = 0; i < n; ++i) {
            floatv8 ar, ai, br, bi;
            simd_load(ar, la[i].re); simd_load(ai, la[i].im);
            simd_load(br, lb[i].re); simd_load(bi, lb[i].im);
            accr = simd_vadds(accr, simd_vadds(simd_vmuls(ar, br), simd_vmuls(ai, bi)));
            acci = simd_vadds(acci, simd_vsubs(simd_vmuls(ar, bi), simd_vmuls(ai, br)));
            if (((i + 1) & 31) == 0) {
                simd_store(accr, tfr); simd_store(acci, tfi);
                for (r = 0; r < 8; ++r) { sr[r] += tfr[r]; si[r] += tfi[r]; }
                accr = qsw_v8_bc(0.0f); acci = qsw_v8_bc(0.0f);
            }
        }
        simd_store(accr, tfr); simd_store(acci, tfi);
        for (r = 0; r < 8; ++r) { sr[r] += tfr[r]; si[r] += tfi[r]; }
        (void)blk;
    }
    for (r = 0; r < 8; ++r) {
        d->partials[r * 64 + tid].re = sr[r];
        d->partials[r * 64 + tid].im = si[r];
    }
}

static void qsw_v8_vec2_dot_run(QswVec2DotBatchArgs *v, int tid)
{
    int64_t len = v->len;
    int64_t start = (len * tid) / 64, end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (2 * 64));
    size_t stride = (size_t)maxe * 64u;
    qsw_v8 *la, *lb;
    double sr[8];
    float sar[8] __attribute__((aligned(32)));
    float sai[8] __attribute__((aligned(32)));
    float tfn[8] __attribute__((aligned(32)));
    floatv8 alr, ali;
    int r, i;
    int64_t pos;
    stride = (stride + 63u) & ~(size_t)63u;
    if (maxe < 1) { for (r = 0; r < 8; ++r) { v->partials[r * 64 + tid].re = 0; v->partials[r * 64 + tid].im = 0; } return; }
    for (r = 0; r < 8; ++r) {
        sr[r] = 0.0;
        sar[r] = (float)v->alpha_re[r];
        sai[r] = (float)v->alpha_im[r];
    }
    simd_load(alr, sar); simd_load(ali, sai);
    la = (qsw_v8 *)qsw_ldm_pool;
    lb = (qsw_v8 *)(qsw_ldm_pool + stride);
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        floatv8 accn = qsw_v8_bc(0.0f);
        if (qsw_dma_contig_get(la, (const qsw_v8 *)v->a + pos, (int64_t)n * 64) != 0 ||
            qsw_dma_contig_get(lb, (const qsw_v8 *)v->b + pos, (int64_t)n * 64) != 0)
            break;
        for (i = 0; i < n; ++i) {
            floatv8 ar, ai, br, bi, rr, ri;
            simd_load(ar, la[i].re); simd_load(ai, la[i].im);
            simd_load(br, lb[i].re); simd_load(bi, lb[i].im);
            rr = simd_vadds(ar, simd_vsubs(simd_vmuls(alr, br), simd_vmuls(ali, bi)));
            ri = simd_vadds(ai, simd_vadds(simd_vmuls(alr, bi), simd_vmuls(ali, br)));
            simd_store(rr, la[i].re);
            simd_store(ri, la[i].im);
            accn = simd_vadds(accn, simd_vadds(simd_vmuls(rr, rr), simd_vmuls(ri, ri)));
            if (((i + 1) & 31) == 0) {
                simd_store(accn, tfn);
                for (r = 0; r < 8; ++r) sr[r] += tfn[r];
                accn = qsw_v8_bc(0.0f);
            }
        }
        simd_store(accn, tfn);
        for (r = 0; r < 8; ++r) sr[r] += tfn[r];
        if (qsw_dma_contig_put((qsw_v8 *)v->out + pos, la,
                               (int64_t)n * 64) != 0) break;
    }
    for (r = 0; r < 8; ++r) {
        v->partials[r * 64 + tid].re = sr[r];
        v->partials[r * 64 + tid].im = 0.0;
    }
}

static void qsw_v8_dot2_run(QswDot2BatchArgs *d, int tid)
{
    int64_t len = d->len;
    int64_t start = (len * tid) / 64, end = (len * (tid + 1)) / 64;
    int maxe = (int)((QSW_LDM_POOL_BYTES - 512) / (2 * 64));
    size_t stride = (size_t)maxe * 64u;
    qsw_v8 *la, *lb;
    double abr[8], abi[8], aar[8];
    float t1[8] __attribute__((aligned(32)));
    float t2[8] __attribute__((aligned(32)));
    float t3[8] __attribute__((aligned(32)));
    int r, i;
    int64_t pos;
    stride = (stride + 63u) & ~(size_t)63u;
    if (maxe < 1) {
        for (r = 0; r < 8; ++r) {
            d->partials_ab[r * 64 + tid].re = 0;
            d->partials_ab[r * 64 + tid].im = 0;
            d->partials_aa[r * 64 + tid].re = 0;
            d->partials_aa[r * 64 + tid].im = 0;
        }
        return;
    }
    la = (qsw_v8 *)qsw_ldm_pool;
    lb = (qsw_v8 *)(qsw_ldm_pool + stride);
    for (r = 0; r < 8; ++r) { abr[r] = 0.0; abi[r] = 0.0; aar[r] = 0.0; }
    for (pos = start; pos < end; pos += maxe) {
        int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
        floatv8 ab_r = qsw_v8_bc(0.0f), ab_i = qsw_v8_bc(0.0f);
        floatv8 aa_r = qsw_v8_bc(0.0f);
        if (qsw_dma_contig_get(la, (const qsw_v8 *)d->a + pos, (int64_t)n * 64) != 0 ||
            qsw_dma_contig_get(lb, (const qsw_v8 *)d->b + pos, (int64_t)n * 64) != 0)
            break;
        for (i = 0; i < n; ++i) {
            floatv8 ar, ai, br, bi;
            simd_load(ar, la[i].re); simd_load(ai, la[i].im);
            simd_load(br, lb[i].re); simd_load(bi, lb[i].im);
            ab_r = simd_vadds(ab_r, simd_vadds(simd_vmuls(ar, br), simd_vmuls(ai, bi)));
            ab_i = simd_vadds(ab_i, simd_vsubs(simd_vmuls(ar, bi), simd_vmuls(ai, br)));
            aa_r = simd_vadds(aa_r, simd_vadds(simd_vmuls(ar, ar), simd_vmuls(ai, ai)));
            if (((i + 1) & 31) == 0) {
                simd_store(ab_r, t1); simd_store(ab_i, t2); simd_store(aa_r, t3);
                for (r = 0; r < 8; ++r) {
                    abr[r] += t1[r]; abi[r] += t2[r]; aar[r] += t3[r];
                }
                ab_r = qsw_v8_bc(0.0f); ab_i = qsw_v8_bc(0.0f);
                aa_r = qsw_v8_bc(0.0f);
            }
        }
        simd_store(ab_r, t1); simd_store(ab_i, t2); simd_store(aa_r, t3);
        for (r = 0; r < 8; ++r) {
            abr[r] += t1[r]; abi[r] += t2[r]; aar[r] += t3[r];
        }
    }
    for (r = 0; r < 8; ++r) {
        d->partials_ab[r * 64 + tid].re = abr[r];
        d->partials_ab[r * 64 + tid].im = abi[r];
        d->partials_aa[r * 64 + tid].re = aar[r];
        d->partials_aa[r * 64 + tid].im = 0.0;
    }
}

/* ---------------- multi-RHS qsw_v8 production dslash ---------------- */
/* Project full 12-component qsw_v8 rows [12][S] onto the compact 6-row
 * image of gamma(dir, sign) (spinors 0 and 1 -> rows 0..5); used by phase-1
 * halo packing. */
static void v8_project_compact(qsw_v8 *dst, const qsw_v8 *src, int S,
                               int n, int dir, int sign)
{
    int col, i, sp;
    for (col = 0; col < 3; ++col) {
        for (i = 0; i < n; ++i) {
            qsw_v8c v[4], h[4];
            for (sp = 0; sp < 4; ++sp)
                v[sp] = qsw_v8c_load(&src[(sp * 3 + col) * S + i]);
            qsw_v8c_gamma(dir, sign, v, h);
            qsw_v8c_store(&dst[(0 * 3 + col) * S + i], h[0]);
            qsw_v8c_store(&dst[(1 * 3 + col) * S + i], h[1]);
        }
    }
}

/* Expand compact 6-row halo spinors (rows 0..5, stride S) to a full 12-row
 * spinor field (stride S) via qsw_v8c_expand_pair.  In-place safe when
 * dst == src and S >= n. */
static void v8_expand_compact(qsw_v8 *dst, const qsw_v8 *src, int S,
                              int n, int dir, int sign)
{
    int col, i;
    for (col = 0; col < 3; ++col) {
        for (i = 0; i < n; ++i) {
            qsw_v8c h0 = qsw_v8c_load(&src[(0 * 3 + col) * S + i]);
            qsw_v8c h1 = qsw_v8c_load(&src[(1 * 3 + col) * S + i]);
            qsw_v8c h2, h3;
            qsw_v8c_expand_pair(dir, sign, h0, h1, &h2, &h3);
            qsw_v8c_store(&dst[(2 * 3 + col) * S + i], h2);
            qsw_v8c_store(&dst[(3 * 3 + col) * S + i], h3);
            if (dst != src) {
                qsw_v8c_store(&dst[(0 * 3 + col) * S + i], h0);
                qsw_v8c_store(&dst[(1 * 3 + col) * S + i], h1);
            }
        }
    }
}

/* out += hop_sign * U * src with row-major gauge g9 [9][gstride] (no dagger
 * or gamma transform; the projector was already applied before/at packing).
 * Used by phase-2 halo receive paths with half-spinor compressed faces. */
static void v8_color_hop(const qsw_v8 *src, int sstride,
                         const qsw_c64 *g9, int gstride,
                         int hop_sign, qsw_v8 *out, int ostride,
                         int sbase, int gbase, int obase, int count)
{
    int k, sp, row, col;
    for (k = 0; k < count; ++k) {
        int gi = gbase + k, si = sbase + k, oi = obase + k;
        for (sp = 0; sp < 4; ++sp) {
            for (row = 0; row < 3; ++row) {
                qsw_v8c sum = qsw_v8c_zero();
                for (col = 0; col < 3; ++col) {
                    qsw_v8c a = qsw_v8c_load(
                        &src[(sp * 3 + col) * sstride + si]);
                    const qsw_c64 *u = &g9[(row * 3 + col) * gstride + gi];
                    sum = qsw_v8c_add(sum, qsw_v8c_mul_s(a, u));
                }
                qsw_v8 *op = &out[(sp * 3 + row) * ostride + oi];
                qsw_v8c cur = qsw_v8c_load(op);
                cur.re = qsw_v8_add_s(cur.re, sum.re, hop_sign);
                cur.im = qsw_v8_add_s(cur.im, sum.im, hop_sign);
                qsw_v8c_store(op, cur);
            }
        }
    }
}

static void dslash_v8_p1_c64(QswDslashArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];
    const int Tdim = a->dims[3], Ht = Tdim / 2;
    const int target = a->parity, source = 1 - target;
    const int gs_b = a->dagger ? 1 : -1;
    const int gs_f = -gs_b;
    const int64_t HS = a->half_sites;
    const int Gx = a->grid[0], Gy = a->grid[1], Gz = a->grid[2];
    const int Gt = a->grid[3];
    const int64_t Fx = (int64_t)Y * Z * Ht;
    const int64_t Ft = (int64_t)X * Y * Z;
    const int sub3 = ((Z & 1) == 0);
    const int Z2 = sub3 ? (Z / 2) : 0;
    const int64_t Nt3 = sub3 ? ((int64_t)X * Y * Z2) : Ft;
    const qsw_v8 *in_v8 = (const qsw_v8 *)a->in;
    const qsw_c64 *g_b = (const qsw_c64 *)a->gauge;
    const int span_cap = 128;
    qsw_v8 *ldm_out = (qsw_v8 *)qsw_ldm_pool;
    qsw_v8 *ldm_src = ldm_out + 12 * span_cap;
    qsw_c64 *ldm_g = (qsw_c64 *)(ldm_src + 12 * span_cap);
    int64_t pos, base_hi;
    int c, i;
    if (Ht <= 0 || HS <= 0) { a->error = 2; return; }
    if ((size_t)(24 * span_cap) * 64u + (size_t)(9 * span_cap) * 8u >
        (size_t)QSW_LDM_POOL_BYTES) { a->error = 2; return; }
    if (Gx > 1) {
        int sign_hi = (a->coord[0] == Gx - 1) ? a->phase[0] : 1;
        int span = span_cap;
        base_hi = ((int64_t)(X - 1) * Y * Z) * Ht;
        if (Fx < span) span = (int)Fx;
        for (pos = (int64_t)tid * span; pos < Fx;
             pos += (int64_t)64 * span) {
            int n = (int)((Fx - pos < span) ? (Fx - pos) : span);
            qsw_v8 *fr = (qsw_v8 *)a->send_fwd[0];
            if (qsw_dma_rows_get(ldm_src, (const void *)(in_v8 + pos),
                                 HS, 12, n, 64) != 0) {
                a->error = 1; return;
            }
            v8_project_compact(ldm_out, ldm_src, n, n, 0, gs_f);
            if (qsw_dma_rows_put((void *)(fr + pos), ldm_out,
                                 Fx, 6, n, 64) != 0) {
                a->error = 1; return;
            }
        }
        for (pos = (int64_t)tid * span; pos < Fx;
             pos += (int64_t)64 * span) {
            int n = (int)((Fx - pos < span) ? (Fx - pos) : span);
            qsw_v8 *br = (qsw_v8 *)a->send_bwd[0];
            int64_t go = (int64_t)(source * 36 + 0) * HS + base_hi + pos;
            if (qsw_dma_rows_get(ldm_g, (const void *)(g_b + go),
                                 4 * HS, 6, n, 8) != 0) {
                a->error = 1; return;
            }
            if (!gauge_recon_ldm_c64(ldm_g, n) &&
                qsw_dma_rows_get(ldm_g, (const void *)(g_b + go),
                                 4 * HS, 9, n, 8) != 0) {
                a->error = 1; return;
            }
            if (qsw_dma_rows_get(ldm_src, (const void *)(in_v8 + base_hi + pos),
                                 HS, 12, n, 64) != 0) {
                a->error = 1; return;
            }
            memset(ldm_out, 0, (size_t)(12 * n) * sizeof(qsw_v8));
            qsw_vh64(ldm_src, n, ldm_g, n, 0, 1, gs_b, sign_hi,
                     ldm_out, n, 0, 0, 0, n);
            if (qsw_dma_rows_put((void *)(br + pos), ldm_out,
                                 Fx, 6, n, 64) != 0) {
                a->error = 1; return;
            }
        }
    }
    if (Gy > 1) {
        int sign_y = (a->coord[1] == Gy - 1) ? a->phase[1] : 1;
        const int64_t Fy = (int64_t)X * Z * Ht;
        const int line = Z * Ht;
        int span = span_cap < line ? span_cap : line;
        int nchunk = (line + span - 1) / span;
        int64_t task, total = (int64_t)X * nchunk;
        if (span <= 0) { a->error = 2; return; }
        for (task = tid; task < total; task += 64) {
            int x = (int)(task / nchunk);
            int ch = (int)(task % nchunk);
            int pos = ch * span;
            int n = (line - pos < span) ? (line - pos) : span;
            int64_t low_base = ((int64_t)(x * Y) * Z) * Ht + pos;
            int64_t face_off = (int64_t)x * line + pos;
            qsw_v8 *fr = (qsw_v8 *)a->send_fwd[1];
            if (qsw_dma_rows_get(ldm_src, (const void *)(in_v8 + low_base),
                                 HS, 12, n, 64) != 0) {
                a->error = 1; return;
            }
            v8_project_compact(ldm_out, ldm_src, n, n, 1, gs_f);
            if (qsw_dma_rows_put((void *)(fr + face_off), ldm_out,
                                 Fy, 6, n, 64) != 0) {
                a->error = 1; return;
            }
        }
        for (task = tid; task < total; task += 64) {
            int x = (int)(task / nchunk);
            int ch = (int)(task % nchunk);
            int pos = ch * span;
            int n = (line - pos < span) ? (line - pos) : span;
            int64_t high_base = ((int64_t)(x * Y + (Y - 1)) * Z) * Ht + pos;
            int64_t face_off = (int64_t)x * line + pos;
            int64_t go = (int64_t)(source * 36 + 1) * HS + high_base;
            qsw_v8 *br = (qsw_v8 *)a->send_bwd[1];
            if (qsw_dma_rows_get(ldm_g, (const void *)(g_b + go),
                                 4 * HS, 6, n, 8) != 0) {
                a->error = 1; return;
            }
            if (!gauge_recon_ldm_c64(ldm_g, n) &&
                qsw_dma_rows_get(ldm_g, (const void *)(g_b + go),
                                 4 * HS, 9, n, 8) != 0) {
                a->error = 1; return;
            }
            if (qsw_dma_rows_get(ldm_src, (const void *)(in_v8 + high_base),
                                 HS, 12, n, 64) != 0) {
                a->error = 1; return;
            }
            memset(ldm_out, 0, (size_t)(12 * n) * sizeof(qsw_v8));
            qsw_vh64(ldm_src, n, ldm_g, n, 1, 1, gs_b, sign_y,
                     ldm_out, n, 0, 0, 0, n);
            if (qsw_dma_rows_put((void *)(br + face_off), ldm_out,
                                 Fy, 6, n, 64) != 0) {
                a->error = 1; return;
            }
        }
    }
    if (Gz > 1) {
        int sign_z = (a->coord[2] == Gz - 1) ? a->phase[2] : 1;
        const int64_t Fz = (int64_t)X * Y * Ht;
        int nchunk = (Ht + span_cap - 1) / span_cap;
        int64_t task, total = (int64_t)X * Y * nchunk;
        for (task = tid; task < total; task += 64) {
            int xy = (int)(task / nchunk);
            int ch = (int)(task % nchunk);
            int pos = ch * span_cap;
            int n = (Ht - pos < span_cap) ? (Ht - pos) : span_cap;
            int64_t low_base = ((int64_t)xy * Z) * Ht + pos;
            int64_t high_base = ((int64_t)xy * Z + (Z - 1)) * Ht + pos;
            int64_t face_off = (int64_t)xy * Ht + pos;
            qsw_v8 *fr = (qsw_v8 *)a->send_fwd[2];
            qsw_v8 *br = (qsw_v8 *)a->send_bwd[2];
            int64_t go = (int64_t)(source * 36 + 2) * HS + high_base;
            if (qsw_dma_rows_get(ldm_src, (const void *)(in_v8 + low_base),
                                 HS, 12, n, 64) != 0) {
                a->error = 1; return;
            }
            v8_project_compact(ldm_out, ldm_src, n, n, 2, gs_f);
            if (qsw_dma_rows_put((void *)(fr + face_off), ldm_out,
                                 Fz, 6, n, 64) != 0) {
                a->error = 1; return;
            }
            if (qsw_dma_rows_get(ldm_g, (const void *)(g_b + go),
                                 4 * HS, 6, n, 8) != 0) {
                a->error = 1; return;
            }
            if (!gauge_recon_ldm_c64(ldm_g, n) &&
                qsw_dma_rows_get(ldm_g, (const void *)(g_b + go),
                                 4 * HS, 9, n, 8) != 0) {
                a->error = 1; return;
            }
            if (qsw_dma_rows_get(ldm_src, (const void *)(in_v8 + high_base),
                                 HS, 12, n, 64) != 0) {
                a->error = 1; return;
            }
            memset(ldm_out, 0, (size_t)(12 * n) * sizeof(qsw_v8));
            qsw_vh64(ldm_src, n, ldm_g, n, 2, 1, gs_b, sign_z,
                     ldm_out, n, 0, 0, 0, n);
            if (qsw_dma_rows_put((void *)(br + face_off), ldm_out,
                                 Fz, 6, n, 64) != 0) {
                a->error = 1; return;
            }
        }
    }
    if (Gt > 1) {
        int sign_t = (a->coord[3] == Gt - 1) ? a->phase[3] : 1;
        if (sub3) {
            /* Even-Z time faces carry only checkerboard sites: send_fwd
             * keeps b==1 sites (t2=0 source for the receiver's forward hop),
             * send_bwd keeps b==0 sites (precomputed backward contribution). */
            int rows = X * Y;
            int idx;
            for (idx = tid; idx < rows; idx += 64) {
                int x = idx / Y, y = idx % Y;
                int par = ((1 ^ target) ^ ((x + y) & 1)) & 1;
                int64_t base = ((int64_t)(x * Y + y) * Z + par) * Ht;
                qsw_v8 *fr = (qsw_v8 *)a->send_fwd[3];
                for (c = 0; c < 12; ++c) {
                    if (qsw_dma_rows_get(
                            ldm_src + c * Z2,
                            (const void *)(in_v8 + (int64_t)c * HS + base),
                            2 * Ht, Z2, 1, 64) != 0) {
                        a->error = 1; return;
                    }
                }
                v8_project_compact(ldm_out, ldm_src, Z2, Z2, 3, gs_f);
                if (qsw_dma_rows_put(
                        (void *)(fr + (int64_t)idx * Z2), ldm_out,
                        Nt3, 6, Z2, 64) != 0) {
                    a->error = 1; return;
                }
            }
            for (idx = tid; idx < rows; idx += 64) {
                int x = idx / Y, y = idx % Y;
                int par = (target ^ ((x + y) & 1)) & 1;
                int64_t base_hi_t =
                    ((int64_t)(x * Y + y) * Z + par) * Ht + (Ht - 1);
                qsw_v8 *br = (qsw_v8 *)a->send_bwd[3];
                for (c = 0; c < 9; ++c) {
                    int64_t row = source * 36 + c * 4 + 3;
                    if (qsw_dma_rows_get(
                            ldm_g + c * Z2,
                            (const void *)(g_b + row * HS + base_hi_t),
                            2 * Ht, Z2, 1, 8) != 0) {
                        a->error = 1; return;
                    }
                }
                for (c = 0; c < 12; ++c) {
                    if (qsw_dma_rows_get(
                            ldm_src + c * Z2,
                            (const void *)(in_v8 + (int64_t)c * HS +
                                           base_hi_t),
                            2 * Ht, Z2, 1, 64) != 0) {
                        a->error = 1; return;
                    }
                }
                memset(ldm_out, 0, (size_t)(12 * Z2) * sizeof(qsw_v8));
                qsw_vh64(ldm_src, Z2, ldm_g, Z2, 3, 1, gs_b, sign_t,
                         ldm_out, Z2, 0, 0, 0, Z2);
                if (qsw_dma_rows_put(
                        (void *)(br + (int64_t)idx * Z2), ldm_out,
                        Nt3, 6, Z2, 64) != 0) {
                    a->error = 1; return;
                }
            }
        } else {
        int sp = span_cap < 64 ? span_cap : 64;
        if (Ft < sp) sp = (int)Ft;
        for (pos = (int64_t)tid * sp; pos < Ft;
             pos += (int64_t)64 * sp) {
            int n = (int)((Ft - pos < sp) ? (Ft - pos) : sp);
            qsw_v8 *fr = (qsw_v8 *)a->send_fwd[3];
            for (c = 0; c < 12; ++c) {
                if (qsw_dma_rows_get(ldm_src + c * n,
                                     (const void *)(in_v8 + (int64_t)c * HS +
                                                    pos * Ht),
                                     Ht, n, 1, 64) != 0) {
                    a->error = 1; return;
                }
            }
            v8_project_compact(ldm_out, ldm_src, n, n, 3, gs_f);
            if (qsw_dma_rows_put((void *)(fr + pos), ldm_out,
                                 Ft, 6, n, 64) != 0) {
                a->error = 1; return;
            }
        }
        for (pos = (int64_t)tid * sp; pos < Ft;
             pos += (int64_t)64 * sp) {
            int n = (int)((Ft - pos < sp) ? (Ft - pos) : sp);
            int64_t base_hi_t = pos * Ht + (Ht - 1);
            qsw_v8 *br = (qsw_v8 *)a->send_bwd[3];
            for (c = 0; c < 9; ++c) {
                int row = source * 36 + c * 4 + 3;
                if (qsw_dma_rows_get(ldm_g + c * n,
                                     (const void *)(g_b + (int64_t)row * HS +
                                                    base_hi_t),
                                     Ht, n, 1, 8) != 0) {
                    a->error = 1; return;
                }
            }
            for (c = 0; c < 12; ++c) {
                if (qsw_dma_rows_get(ldm_src + c * n,
                                     (const void *)(in_v8 + (int64_t)c * HS +
                                                    base_hi_t),
                                     Ht, n, 1, 64) != 0) {
                    a->error = 1; return;
                }
            }
            memset(ldm_out, 0, (size_t)(12 * n) * sizeof(qsw_v8));
            qsw_vh64(ldm_src, n, ldm_g, n, 3, 1, gs_b, sign_t,
                     ldm_out, n, 0, 0, 0, n);
            if (qsw_dma_rows_put((void *)(br + pos), ldm_out,
                                 Ft, 6, n, 64) != 0) {
                a->error = 1; return;
            }
        }
        }
    }
    (void)i;
}

static inline void v8_add_entries(qsw_v8 *dst, const qsw_v8 *src, int64_t n)
{
    int64_t i;
    for (i = 0; i < n; ++i) {
        qsw_v8c a = qsw_v8c_load(dst + i);
        qsw_v8c b = qsw_v8c_load(src + i);
        qsw_v8c_store(dst + i, qsw_v8c_add(a, b));
    }
}
static inline void v8_add_one(qsw_v8 *dst, const qsw_v8 *src)
{
    qsw_v8c a = qsw_v8c_load(dst);
    qsw_v8c b = qsw_v8c_load(src);
    qsw_v8c_store(dst, qsw_v8c_add(a, b));
}

static void dslash_v8_p2_c64(QswDslashArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];
    const int Tdim = a->dims[3], Ht = Tdim / 2;
    const int target = a->parity, source = 1 - target;
    const int gs_f = a->dagger ? -1 : 1, gs_b = -gs_f;
    const int64_t HS = a->half_sites;
    const int Gx = a->grid[0], Gy = a->grid[1];
    const int Gz = a->grid[2], Gt = a->grid[3];
    const int64_t face_sites[4] = {
        (int64_t)Y * Z * Ht, (int64_t)X * Z * Ht,
        (int64_t)X * Y * Ht, (int64_t)X * Y * Z
    };
    const int sub3 = ((Z & 1) == 0);
    const int Z2 = sub3 ? (Z / 2) : 0;
    const int64_t ft3 = sub3 ? ((int64_t)X * Y * Z2) : face_sites[3];
    const int hp_fwd[4] = {
        (Gx > 1 && a->coord[0] == Gx - 1) ? a->phase[0] : 1,
        (Gy > 1 && a->coord[1] == Gy - 1) ? a->phase[1] : 1,
        (Gz > 1 && a->coord[2] == Gz - 1) ? a->phase[2] : 1,
        (Gt > 1 && a->coord[3] == Gt - 1) ? a->phase[3] : 1
    };
    const qsw_v8 *in_v8 = (const qsw_v8 *)a->in;
    qsw_v8 *out_v8 = (qsw_v8 *)a->out;
    const qsw_c64 *g_b = (const qsw_c64 *)a->gauge;
    int tz = 0, span = 0, nzt, cand;
    int hyb = 0, r_rem = 0, nseg = 0;
    int64_t nblk, blk;
    qsw_v8 *ldm_out, *ldm_src, *ldm_ext;
    qsw_c64 *ldm_g, *ldm_inv = 0;
    int fuse_ok = (a->dtype == 2 && a->clover != 0 &&
                   (a->clover_fuse == 1 || a->clover_fuse == 3));
    int row_bytes = 1608 + (fuse_ok ? 576 : 0);
    if (Ht <= 0) { a->error = 2; return; }
    if (X * Y > 64 && X * Y < 128) {
        int rr = X * Y - 64;
        if (rr > 0 && (64 % rr) == 0) {
            int ns = 64 / rr;
            int64_t bytes = (int64_t)row_bytes * Z * Ht + 512 +
                            (int64_t)12 * Ht * 64;
            if (ns >= 2 && (Z % ns) == 0 &&
                bytes <= (int64_t)QSW_LDM_POOL_BYTES) {
                tz = Z; span = Z * Ht;
                r_rem = rr; nseg = ns; hyb = 1;
            }
        }
    }
    if (tz == 0) {
        for (cand = Z; cand >= 1; --cand) {
            int64_t bytes;
            if (Z % cand) continue;
            span = cand * Ht;
            bytes = (int64_t)row_bytes * span + 512 +
                    (int64_t)12 * Ht * 64;
            if (bytes <= (int64_t)QSW_LDM_POOL_BYTES) { tz = cand; break; }
        }
    }
    if (tz < 2 || span <= 0) { a->error = 2; return; }
    nzt = Z / tz;
    nblk = (int64_t)X * Y * nzt;
    if (hyb && nzt != 1) hyb = 0;
#define V8_SRC(BASE, LEN)                                                      \
    do {                                                                       \
        if (qsw_dma_rows_get(ldm_src, (const void *)(in_v8 + (BASE)),          \
                             HS, 12, (LEN), 64) != 0) {                        \
            a->error = 1; return;                                              \
        }                                                                      \
    } while (0)
#define V8_G(SLOT, SITE, LEN)                                                  \
    do {                                                                       \
        int64_t go_ = (int64_t)(SLOT) * HS + (SITE);                           \
        if (qsw_dma_rows_get(ldm_g, (const void *)(g_b + go_),                 \
                             4 * HS, 6, (LEN), 8) != 0) {                      \
            a->error = 1; return;                                              \
        }                                                                      \
        if (!gauge_recon_ldm_c64(ldm_g, (LEN)) &&                              \
            qsw_dma_rows_get(ldm_g, (const void *)(g_b + go_),                 \
                             4 * HS, 9, (LEN), 8) != 0) {                      \
            a->error = 1; return;                                              \
        }                                                                      \
    } while (0)
#define V8_HOP(DIR, DAG, GS, SIGN, SB, GB, OB, CNT)                            \
    qsw_vh64(ldm_src, span, ldm_g, span, (DIR), (DAG), (GS), (SIGN),           \
             ldm_out, span, (SB), (GB), (OB), (CNT))
    {
    int64_t ntasks = hyb ? 128 : nblk;
    for (blk = tid; blk < ntasks; blk += 64) {
        int x, y, z0, tile_tz;
        if (hyb) {
            if (blk < 64) {
                int64_t row = blk;
                x = (int)(row / Y);
                y = (int)(row % Y);
                z0 = 0;
                tile_tz = Z;
            } else {
                int h = (int)(blk - 64);
                int row = 64 + (h % r_rem);
                int seg = h / r_rem;
                x = row / Y;
                y = row % Y;
                tile_tz = Z / nseg;
                z0 = seg * tile_tz;
            }
        } else {
            int zt = (int)(blk % nzt);
            int64_t rem = blk / nzt;
            y = (int)(rem % Y);
            x = (int)(rem / Y);
            tile_tz = tz;
            z0 = zt * tile_tz;
        }
        span = tile_tz * Ht;
        ldm_out = (qsw_v8 *)qsw_ldm_pool;
        ldm_src = ldm_out + 12 * span;
        ldm_g = (qsw_c64 *)(ldm_src + 12 * span);
        ldm_inv = fuse_ok ? (ldm_g + 9 * span) : 0;
        {
            char *pend = (char *)(ldm_g + 9 * span);
            if (fuse_ok) pend = (char *)(ldm_inv + (int64_t)72 * span);
            ldm_ext = (qsw_v8 *)(((uintptr_t)pend + 63u) &
                                 ~(uintptr_t)63u);
        }
        int64_t base_tile = ((int64_t)(x * Y + y) * Z + z0) * Ht;
        int64_t own_xy = ((int64_t)(x * Y + y) * Z);
        int d, zl, i;
        memset(ldm_out, 0, (size_t)(12 * span) * sizeof(qsw_v8));
        for (d = 0; d < 2; ++d) {
            const int dim = (d == 0) ? X : Y;
            const int cur = (d == 0) ? x : y;
            const int gdim = (d == 0) ? Gx : Gy;
            int n[2];
            n[0] = x; n[1] = y;
            if (cur + 1 < dim) {
                int64_t nb_base;
                n[d] = cur + 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                V8_G(target * 36 + d, base_tile, span);
                V8_SRC(nb_base, span);
                V8_HOP(d, 0, gs_f, 1, 0, 0, 0, span);
            } else if (gdim == 1) {
                int64_t nb_base;
                n[d] = 0;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                V8_G(target * 36 + d, base_tile, span);
                V8_SRC(nb_base, span);
                V8_HOP(d, 0, gs_f, a->phase[d], 0, 0, 0, span);
            } else {
                int64_t fb = (d == 0)
                    ? ((int64_t)y * Z + z0) * Ht
                    : ((int64_t)x * Z + z0) * Ht;
                const qsw_v8 *fr = (const qsw_v8 *)a->recv_fwd[d];
                V8_G(target * 36 + d, base_tile, span);
                if (qsw_dma_rows_get(ldm_src, (const void *)(fr + fb),
                                     face_sites[d], 6, span, 64) != 0) {
                    a->error = 1; return;
                }
                v8_expand_compact(ldm_src, ldm_src, span, span, d, gs_f);
                v8_color_hop(ldm_src, span, ldm_g, span, hp_fwd[d],
                             ldm_out, span, 0, 0, 0, span);
            }
            n[0] = x; n[1] = y;
            if (cur > 0) {
                int64_t nb_base;
                n[d] = cur - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                V8_G(source * 36 + d, nb_base, span);
                V8_SRC(nb_base, span);
                V8_HOP(d, 1, gs_b, 1, 0, 0, 0, span);
            } else if (gdim == 1) {
                int64_t nb_base;
                n[d] = dim - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                V8_G(source * 36 + d, nb_base, span);
                V8_SRC(nb_base, span);
                V8_HOP(d, 1, gs_b, a->phase[d], 0, 0, 0, span);
            } else {
                int64_t fb = (d == 0)
                    ? ((int64_t)y * Z + z0) * Ht
                    : ((int64_t)x * Z + z0) * Ht;
                const qsw_v8 *fr = (const qsw_v8 *)a->recv_bwd[d];
                if (qsw_dma_rows_get(ldm_src, (const void *)(fr + fb),
                                     face_sites[d], 6, span, 64) != 0) {
                    a->error = 1; return;
                }
                v8_expand_compact(ldm_src, ldm_src, span, span, d, gs_b);
                v8_add_entries(ldm_out, ldm_src, (int64_t)12 * span);
            }
        }
        if (tile_tz == Z) {
            /* Full-z tile: load the own source tile once into LDM and reuse it
             * for both z hops and both time hops.  Saves two full tile source
             * reads (z slices + time) vs the generic path. */
            int s1 = (tile_tz - 1) * Ht, off = (tile_tz - 1) * Ht;
            V8_SRC(base_tile, span);
            V8_G(target * 36 + 2, base_tile, span);
            if (s1 > 0)
                qsw_vh64(ldm_src, span, ldm_g, span, 2, 0, gs_f, 1,
                         ldm_out, span, Ht, 0, 0, s1);
            if (Gz > 1) {
                const qsw_v8 *fr = (const qsw_v8 *)a->recv_fwd[2];
                int64_t fidx = (int64_t)(x * Y + y) * Ht;
                if (qsw_dma_rows_get(ldm_ext, (const void *)(fr + fidx),
                                     face_sites[2], 6, Ht, 64) != 0) {
                    a->error = 1; return;
                }
                v8_expand_compact(ldm_ext, ldm_ext, Ht, Ht, 2, gs_f);
                v8_color_hop(ldm_ext, Ht, ldm_g, span, hp_fwd[2],
                             ldm_out, span, 0, off, off, Ht);
            } else {
                qsw_vh64(ldm_src, span, ldm_g, span, 2, 0, gs_f,
                         a->phase[2], ldm_out, span, 0, off, off, Ht);
            }
            if (Gz > 1) {
                const qsw_v8 *rb = (const qsw_v8 *)a->recv_bwd[2];
                int64_t fidx = (int64_t)(x * Y + y) * Ht;
                int c;
                V8_G(source * 36 + 2, base_tile, span);
                if (s1 > 0)
                    qsw_vh64(ldm_src, span, ldm_g, span, 2, 1, gs_b, 1,
                             ldm_out, span, 0, 0, Ht, s1);
                if (qsw_dma_rows_get(ldm_ext, (const void *)(rb + fidx),
                                     face_sites[2], 6, Ht, 64) != 0) {
                    a->error = 1; return;
                }
                v8_expand_compact(ldm_ext, ldm_ext, Ht, Ht, 2, gs_b);
                for (c = 0; c < 12; ++c)
                    v8_add_entries(ldm_out + (int64_t)c * span,
                                   ldm_ext + (int64_t)c * Ht, Ht);
            } else {
                V8_G(source * 36 + 2, base_tile, span);
                if (s1 > 0)
                    qsw_vh64(ldm_src, span, ldm_g, span, 2, 1, gs_b, 1,
                             ldm_out, span, 0, 0, Ht, s1);
                qsw_vh64(ldm_src, span, ldm_g, span, 2, 1, gs_b,
                         a->phase[2], ldm_out, span, off, off, 0, Ht);
            }
        } else {
            /* Half-z tile: also load the own source tile once so both z hops
             * reuse it (internal shifted slices) and the time hops can reuse
             * it without the extra V8_SRC reload below. */
            int s1 = (tile_tz - 1) * Ht, off = s1;
            V8_SRC(base_tile, span);
            V8_G(target * 36 + 2, base_tile, span);
            if (s1 > 0)
                qsw_vh64(ldm_src, span, ldm_g, span, 2, 0, gs_f, 1,
                         ldm_out, span, Ht, 0, 0, s1);
            if (z0 + tile_tz < Z) {
                int64_t nb_base = (own_xy + z0 + tile_tz) * Ht;
                if (qsw_dma_rows_get(ldm_ext,
                                     (const void *)(in_v8 + nb_base),
                                     HS, 12, Ht, 64) != 0) {
                    a->error = 1; return;
                }
                qsw_vh64(ldm_ext, Ht, ldm_g, span, 2, 0, gs_f, 1,
                         ldm_out, span, 0, off, off, Ht);
            } else if (Gz > 1) {
                const qsw_v8 *fr = (const qsw_v8 *)a->recv_fwd[2];
                int64_t fidx = (int64_t)(x * Y + y) * Ht;
                if (qsw_dma_rows_get(ldm_ext, (const void *)(fr + fidx),
                                     face_sites[2], 6, Ht, 64) != 0) {
                    a->error = 1; return;
                }
                v8_expand_compact(ldm_ext, ldm_ext, Ht, Ht, 2, gs_f);
                v8_color_hop(ldm_ext, Ht, ldm_g, span, hp_fwd[2],
                             ldm_out, span, 0, off, off, Ht);
            } else {
                int64_t nb_base = own_xy * Ht;
                if (qsw_dma_rows_get(ldm_ext,
                                     (const void *)(in_v8 + nb_base),
                                     HS, 12, Ht, 64) != 0) {
                    a->error = 1; return;
                }
                qsw_vh64(ldm_ext, Ht, ldm_g, span, 2, 0, gs_f,
                         a->phase[2], ldm_out, span, 0, off, off, Ht);
            }
            if (Gz > 1) {
                if (s1 > 0) {
                    V8_G(source * 36 + 2, base_tile, span);
                    qsw_vh64(ldm_src, span, ldm_g, span, 2, 1, gs_b, 1,
                             ldm_out, span, 0, 0, Ht, s1);
                }
                if (z0 > 0) {
                    int64_t nb_base = (own_xy + z0 - 1) * Ht;
                    V8_G(source * 36 + 2, nb_base, Ht);
                    if (qsw_dma_rows_get(ldm_ext,
                                         (const void *)(in_v8 + nb_base),
                                         HS, 12, Ht, 64) != 0) {
                        a->error = 1; return;
                    }
                    qsw_vh64(ldm_ext, Ht, ldm_g, Ht, 2, 1, gs_b, 1,
                             ldm_out, span, 0, 0, 0, Ht);
                } else {
                    const qsw_v8 *rb = (const qsw_v8 *)a->recv_bwd[2];
                    int64_t fidx = (int64_t)(x * Y + y) * Ht;
                    int c;
                    if (qsw_dma_rows_get(ldm_ext, (const void *)(rb + fidx),
                                         face_sites[2], 6, Ht, 64) != 0) {
                        a->error = 1; return;
                    }
                    v8_expand_compact(ldm_ext, ldm_ext, Ht, Ht, 2, gs_b);
                    for (c = 0; c < 12; ++c)
                        v8_add_entries(ldm_out + (int64_t)c * span,
                                       ldm_ext + (int64_t)c * Ht, Ht);
                }
            } else {
                V8_G(source * 36 + 2, base_tile, span);
                if (s1 > 0)
                    qsw_vh64(ldm_src, span, ldm_g, span, 2, 1, gs_b, 1,
                             ldm_out, span, 0, 0, Ht, s1);
                {
                    int nb_z = z0 - 1;
                    int sgn = 1;
                    int64_t nb_base;
                    if (nb_z < 0) {
                        nb_z = Z - 1;
                        sgn = a->phase[2];
                    }
                    nb_base = (own_xy + nb_z) * Ht;
                    V8_G(source * 36 + 2, nb_base, Ht);
                    if (qsw_dma_rows_get(ldm_ext,
                                         (const void *)(in_v8 + nb_base),
                                         HS, 12, Ht, 64) != 0) {
                        a->error = 1; return;
                    }
                    qsw_vh64(ldm_ext, Ht, ldm_g, Ht, 2, 1, gs_b, sgn,
                             ldm_out, span, 0, 0, 0, Ht);
                }
            }
        }
        {
            V8_G(target * 36 + 3, base_tile, span);
            /* ldm_src still holds the own source tile (full-z and half-z both
             * load it once above and keep it through the z hops). */
            for (zl = 0; zl < tile_tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 0) {
                    V8_HOP(3, 0, gs_f, 1, off, off, off, Ht);
                } else {
                    if (Ht > 1)
                        V8_HOP(3, 0, gs_f, 1, off + 1, off, off, Ht - 1);
                    if (Gt == 1) {
                        V8_HOP(3, 0, gs_f, a->phase[3], off,
                               off + Ht - 1, off + Ht - 1, 1);
                    } else {
                        const qsw_v8 *fr = (const qsw_v8 *)a->recv_fwd[3];
                        qsw_v8 c6[6], sf[12];
                        int64_t cidx;
                        if (sub3) {
                            int par = ((1 ^ target) ^ ((x + y) & 1)) & 1;
                            cidx = ((int64_t)(x * Y + y) * Z2) +
                                   ((z - par) >> 1);
                        } else {
                            cidx = ((int64_t)x * Y + y) * Z + z;
                        }
                        for (i = 0; i < 6; ++i)
                            c6[i] = fr[(int64_t)i * ft3 + cidx];
                        v8_expand_compact(sf, c6, 1, 1, 3, gs_f);
                        v8_color_hop(sf, 1, ldm_g, span, hp_fwd[3],
                                     ldm_out, span, 0, off + Ht - 1,
                                     off + Ht - 1, 1);
                    }
                }
            }
            V8_G(source * 36 + 3, base_tile, span);
            /* ldm_src still holds the own source tile loaded for the forward
             * time hop above (no intervening source DMA); reuse it. */
            for (zl = 0; zl < tile_tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 1) {
                    V8_HOP(3, 1, gs_b, 1, off, off, off, Ht);
                } else {
                    if (Ht > 1)
                        V8_HOP(3, 1, gs_b, 1, off, off, off + 1, Ht - 1);
                    if (Gt == 1) {
                        V8_HOP(3, 1, gs_b, a->phase[3], off + Ht - 1,
                               off + Ht - 1, off, 1);
                    } else {
                        const qsw_v8 *fr = (const qsw_v8 *)a->recv_bwd[3];
                        qsw_v8 c6[6], sf[12];
                        int64_t cidx;
                        if (sub3) {
                            int par = (target ^ ((x + y) & 1)) & 1;
                            cidx = ((int64_t)(x * Y + y) * Z2) +
                                   ((z - par) >> 1);
                        } else {
                            cidx = ((int64_t)x * Y + y) * Z + z;
                        }
                        for (i = 0; i < 6; ++i)
                            c6[i] = fr[(int64_t)i * ft3 + cidx];
                        v8_expand_compact(sf, c6, 1, 1, 3, gs_b);
                        for (i = 0; i < 12; ++i)
                            v8_add_one(&ldm_out[(int64_t)i * span + off],
                                       &sf[i]);
                    }
                }
            }
        }
        if (fuse_ok) {
            const qsw_c64 *cl = (const qsw_c64 *)a->clover + base_tile * 72;
            int s2;
            if (qsw_dma_contig_get(ldm_inv, (const void *)cl,
                                   (int64_t)span * 72 * 8) != 0) {
                a->error = 1; return;
            }
            if (a->clover_fuse == 3) {
                if (a->src_vec == 0 ||
                    qsw_dma_rows_get(
                        ldm_src,
                        (const void *)((const qsw_v8 *)a->src_vec + base_tile),
                        HS, 12, span, 64) != 0) {
                    a->error = 1; return;
                }
            }
            for (s2 = 0; s2 < span; ++s2) {
                int blk2;
                for (blk2 = 0; blk2 < 2; ++blk2) {
                    int cbase = blk2 * 6;
                    const qsw_c64 *abase = ldm_inv +
                        (int64_t)s2 * 72 + blk2 * 36;
                    qsw_v8c acc[6];
                    int row2, col;
                    for (row2 = 0; row2 < 6; ++row2)
                        acc[row2] = qsw_v8c_zero();
                    for (col = 0; col < 6; ++col) {
                        int xrow = cbase + col;
                        qsw_v8c xv = (a->clover_fuse == 3)
                            ? qsw_v8c_load(&ldm_src[xrow * span + s2])
                            : qsw_v8c_load(&ldm_out[xrow * span + s2]);
                        const qsw_c64 *acol = abase + col;
                        for (row2 = 0; row2 < 6; ++row2) {
                            const qsw_c64 av = acol[row2 * 6];
                            acc[row2] = qsw_v8c_add(
                                acc[row2], qsw_v8c_mul_s(xv, &av));
                        }
                    }
                    for (row2 = 0; row2 < 6; ++row2) {
                        int orow = cbase + row2;
                        if (a->clover_fuse == 3) {
                            qsw_v8c dv = qsw_v8c_load(
                                &ldm_out[orow * span + s2]);
                            floatv8 sc = qsw_v8_bc((float)a->clover_scale);
                            qsw_v8c outv;
                            outv.re = simd_vsubs(acc[row2].re,
                                                 simd_vmuls(sc, dv.re));
                            outv.im = simd_vsubs(acc[row2].im,
                                                 simd_vmuls(sc, dv.im));
                            qsw_v8c_store(&ldm_out[orow * span + s2], outv);
                        } else {
                            qsw_v8c_store(&ldm_out[orow * span + s2],
                                          acc[row2]);
                        }
                    }
                }
            }
        }
        if (qsw_dma_rows_put((void *)(out_v8 + base_tile), ldm_out,
                             HS, 12, span, 64) != 0) {
            a->error = 1; return;
        }
    }
    }
#undef V8_HOP
#undef V8_G
#undef V8_SRC
}

/* ---------------- multi-RHS qsw_v8 MG restrict / prolong ----------------
 * c64 fine64 mirror: null vectors are scalar c64 [E][12][fvol] shared by
 * all 8 RHS lanes; fine vectors are [12][fvol] qsw_v8; coarse vectors are
 * [E][cvol] qsw_v8.  Restrict is parallelised over coarse spatial blocks
 * (each task loads the whole fine block once: 12*nsp*Tf*64 B) and keeps
 * per-component float vector sums converted into double per-lane
 * accumulators; prolong is parallelised over (coarse block, component)
 * tasks (nblk*12 >= 64 for production grids) so coarse/null loads and
 * fine writes are each performed exactly once. */
void qsw_mg_transfer_v8_slave(void *argp)
{
    QswMgTransferV8Args *a = (QswMgTransferV8Args *)argp;
    int tid = (int)CRTS_tid;
    int E, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc;
    int bx, by, bz, bt, nsp;
    int64_t fvol, cvol, nblk;
    if (tid < 0 || tid >= 64) return;
    E = a->E;
    Xf = a->Xf; Yf = a->Yf; Zf = a->Zf; Tf = a->Tf;
    Xc = a->Xc; Yc = a->Yc; Zc = a->Zc; Tc = a->Tc;
    if (E <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
        a->error = 2;
        return;
    }
    bx = Xf / Xc; by = Yf / Yc; bz = Zf / Zc; bt = Tf / Tc;
    if (bx <= 0 || by <= 0 || bz <= 0 || bt <= 0) {
        a->error = 2;
        return;
    }
    nsp = bx * by * bz;
    fvol = (int64_t)Xf * Yf * Zf * Tf;
    cvol = (int64_t)Xc * Yc * Zc * Tc;
    nblk = (int64_t)Xc * Yc * Zc;
    if (a->mode == 0) {
        const qsw_v8 *fine = (const qsw_v8 *)a->fine;
        const qsw_c64 *null_b = (const qsw_c64 *)a->null_vecs;
        qsw_v8 *cout = (qsw_v8 *)a->coarse_out;
        size_t fine_bytes = (size_t)12 * (size_t)nsp * (size_t)Tf * 64u;
        size_t null_bytes = (size_t)E * (size_t)nsp * (size_t)Tf * 8u;
        size_t out_bytes = (size_t)E * (size_t)Tc * 64u;
        size_t off_null = fine_bytes;
        size_t off_out = (off_null + null_bytes + 63u) & ~(size_t)63u;
        qsw_v8 *fbuf;
        qsw_c64 *nbuf;
        qsw_v8 *obuf;
        int64_t blk;
        if (E * Tc > 16 ||
            off_out + out_bytes > (size_t)QSW_LDM_POOL_BYTES) {
            if (tid == 0) a->error = 2;
            return;
        }
        fbuf = (qsw_v8 *)qsw_ldm_pool;
        nbuf = (qsw_c64 *)(qsw_ldm_pool + off_null);
        obuf = (qsw_v8 *)(qsw_ldm_pool + off_out);
        for (blk = tid; blk < nblk; blk += 64) {
            int zc = (int)(blk % Zc);
            int64_t rem = blk / Zc;
            int yc = (int)(rem % Yc);
            int xc = (int)(rem / Yc);
            int x0 = xc * bx, y0 = yc * by, z0 = zc * bz;
            int64_t cbase = ((int64_t)((xc * Yc + yc) * Zc + zc)) * Tc;
            int comp, eo, dx, sp, tf, tc, lane;
            double accr[16][8], acci[16][8];
            for (eo = 0; eo < E * Tc; ++eo)
                for (lane = 0; lane < 8; ++lane) {
                    accr[eo][lane] = 0.0;
                    acci[eo][lane] = 0.0;
                }
            for (comp = 0; comp < 12; ++comp) {
                for (dx = 0; dx < bx; ++dx) {
                    int64_t base = (((int64_t)(x0 + dx) * Yf + y0) *
                                    Zf + z0) * Tf;
                    int64_t dst_off = ((int64_t)comp * nsp +
                                       (int64_t)dx * by * bz) * Tf;
                    if (qsw_dma_rows_get(
                            fbuf + dst_off,
                            (const void *)(fine + (int64_t)comp * fvol +
                                           base),
                            (int64_t)Zf * Tf, by, bz * Tf, 64) != 0) {
                        a->error = 1;
                        return;
                    }
                }
            }
            for (comp = 0; comp < 12; ++comp) {
                for (eo = 0; eo < E; ++eo) {
                    const qsw_c64 *nsrc = null_b +
                        ((int64_t)eo * 12 + comp) * fvol;
                    for (dx = 0; dx < bx; ++dx) {
                        int64_t base = (((int64_t)(x0 + dx) * Yf + y0) *
                                        Zf + z0) * Tf;
                        int64_t dst_off = ((int64_t)eo * nsp +
                                           (int64_t)dx * by * bz) * Tf;
                        if (qsw_dma_rows_get(
                                nbuf + dst_off,
                                (const void *)(nsrc + base),
                                (int64_t)Zf * Tf, by, bz * Tf, 8) != 0) {
                            a->error = 1;
                            return;
                        }
                    }
                }
                for (eo = 0; eo < E; ++eo) {
                    qsw_v8c sums[16];
                    for (tc = 0; tc < Tc; ++tc) sums[tc] = qsw_v8c_zero();
                    for (sp = 0; sp < nsp; ++sp) {
                        const qsw_v8 *fv = &fbuf[
                            ((int64_t)comp * nsp + sp) * Tf];
                        const qsw_c64 *nv = &nbuf[
                            ((int64_t)eo * nsp + sp) * Tf];
                        for (tf = 0; tf < Tf; ++tf) {
                            qsw_v8c f = qsw_v8c_load(&fv[tf]);
                            qsw_c64 n0 = nv[tf];
                            qsw_c64 cn;
                            cn.re = n0.re;
                            cn.im = -n0.im;
                            tc = tf / bt;
                            sums[tc] = qsw_v8c_add(
                                sums[tc], qsw_v8c_mul_s(f, &cn));
                        }
                    }
                    for (tc = 0; tc < Tc; ++tc) {
                        qsw_v8 tmp __attribute__((aligned(64)));
                        qsw_v8c_store(&tmp, sums[tc]);
                        for (lane = 0; lane < 8; ++lane) {
                            accr[eo * Tc + tc][lane] += (double)tmp.re[lane];
                            acci[eo * Tc + tc][lane] += (double)tmp.im[lane];
                        }
                    }
                }
            }
            for (eo = 0; eo < E; ++eo) {
                for (tc = 0; tc < Tc; ++tc) {
                    qsw_v8 ov;
                    for (lane = 0; lane < 8; ++lane) {
                        ov.re[lane] = (float)accr[eo * Tc + tc][lane];
                        ov.im[lane] = (float)acci[eo * Tc + tc][lane];
                    }
                    obuf[eo * Tc + tc] = ov;
                }
            }
            for (eo = 0; eo < E; ++eo) {
                for (tc = 0; tc < Tc; ++tc) {
                    int64_t ci = (int64_t)eo * cvol + cbase + tc;
                    if (qsw_dma_contig_put((void *)(cout + ci),
                                           &obuf[eo * Tc + tc], 64) != 0) {
                        a->error = 1;
                        return;
                    }
                }
            }
        }
        return;
    }
    if (a->mode == 1) {
        const qsw_v8 *cin = (const qsw_v8 *)a->coarse_in;
        const qsw_c64 *null_b = (const qsw_c64 *)a->null_vecs;
        qsw_v8 *fout = (qsw_v8 *)a->fine_out;
        size_t coarse_bytes = (size_t)E * (size_t)Tc * 64u;
        size_t null_bytes = (size_t)E * (size_t)nsp * (size_t)Tf * 8u;
        size_t out_bytes = (size_t)nsp * (size_t)Tf * 64u;
        size_t off_null = coarse_bytes;
        size_t off_out = (off_null + null_bytes + 63u) & ~(size_t)63u;
        qsw_v8 *cbuf;
        qsw_c64 *nbuf;
        qsw_v8 *obuf;
        int64_t ntasks = 12 * nblk;
        int64_t task;
        if (off_out + out_bytes > (size_t)QSW_LDM_POOL_BYTES) {
            if (tid == 0) a->error = 2;
            return;
        }
        cbuf = (qsw_v8 *)qsw_ldm_pool;
        nbuf = (qsw_c64 *)(qsw_ldm_pool + off_null);
        obuf = (qsw_v8 *)(qsw_ldm_pool + off_out);
        for (task = tid; task < ntasks; task += 64) {
            int comp = (int)(task % 12);
            int64_t blk = task / 12;
            int zc = (int)(blk % Zc);
            int64_t rem = blk / Zc;
            int yc = (int)(rem % Yc);
            int xc = (int)(rem / Yc);
            int x0 = xc * bx, y0 = yc * by, z0 = zc * bz;
            int64_t cbase = ((int64_t)((xc * Yc + yc) * Zc + zc)) * Tc;
            int eo, dx, sp, tf;
            if (qsw_dma_rows_get(cbuf, (const void *)(cin + cbase),
                                 cvol, E, Tc, 64) != 0) {
                a->error = 1;
                return;
            }
            for (eo = 0; eo < E; ++eo) {
                const qsw_c64 *nsrc = null_b +
                    ((int64_t)eo * 12 + comp) * fvol;
                for (dx = 0; dx < bx; ++dx) {
                    int64_t base = (((int64_t)(x0 + dx) * Yf + y0) *
                                    Zf + z0) * Tf;
                    int64_t dst_off = ((int64_t)eo * nsp +
                                       (int64_t)dx * by * bz) * Tf;
                    if (qsw_dma_rows_get(
                            nbuf + dst_off, (const void *)(nsrc + base),
                            (int64_t)Zf * Tf, by, bz * Tf, 8) != 0) {
                        a->error = 1;
                        return;
                    }
                }
            }
            for (sp = 0; sp < nsp; ++sp) {
                for (tf = 0; tf < Tf; ++tf) {
                    int tc = tf / bt;
                    qsw_v8c sum = qsw_v8c_zero();
                    for (eo = 0; eo < E; ++eo) {
                        qsw_v8c cv = qsw_v8c_load(&cbuf[eo * Tc + tc]);
                        qsw_c64 nv = nbuf[((int64_t)eo * nsp + sp) * Tf + tf];
                        sum = qsw_v8c_add(sum, qsw_v8c_mul_s(cv, &nv));
                    }
                    qsw_v8c_store(&obuf[(int64_t)sp * Tf + tf], sum);
                }
            }
            for (dx = 0; dx < bx; ++dx) {
                int64_t base = (((int64_t)(x0 + dx) * Yf + y0) *
                                Zf + z0) * Tf;
                int64_t src_off = ((int64_t)dx * by * bz) * Tf;
                if (qsw_dma_rows_put(
                        (void *)(fout + (int64_t)comp * fvol + base),
                        obuf + src_off, (int64_t)Zf * Tf, by, bz * Tf,
                        64) != 0) {
                    a->error = 1;
                    return;
                }
            }
        }
        return;
    }
    a->error = 2;
}

/* ---------------- host c128 <-> qsw_v8 layout conversion --------------- */
void qsw_v8_conv_slave(void *argp)
{
    QswV8ConvArgs *a = (QswV8ConvArgs *)argp;
    int tid = (int)CRTS_tid;
    int n_rhs = a->n_rhs;
    int64_t len = a->len;
    int64_t start, end, pos;
    const int maxe = 2048;
    if (tid < 0 || tid >= 64) return;
    if (len <= 0 || n_rhs <= 0 || n_rhs > 8) {
        a->error = 2;
        return;
    }
    if ((size_t)maxe * 80u > (size_t)QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    start = (len * tid) / 64;
    end = (len * (tid + 1)) / 64;
    if (a->mode == 0) {
        const qsw_c128 *src[8];
        qsw_v8 *dst = (qsw_v8 *)a->dst[0];
        qsw_c128 *lsrc = (qsw_c128 *)qsw_ldm_pool;
        qsw_v8 *ldst = (qsw_v8 *)(qsw_ldm_pool +
                                  (size_t)maxe * sizeof(qsw_c128));
        int r, i;
        for (r = 0; r < n_rhs; ++r)
            src[r] = (const qsw_c128 *)a->src[r];
        if (dst == 0) { a->error = 2; return; }
        for (pos = start; pos < end; pos += maxe) {
            int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
            if (n_rhs < 8) memset(ldst, 0, (size_t)n * 64u);
            for (r = 0; r < n_rhs; ++r) {
                if (qsw_dma_contig_get(
                        lsrc, (const void *)(src[r] + pos),
                        (int64_t)n * 16) != 0) {
                    a->error = 1;
                    return;
                }
                for (i = 0; i < n; ++i) {
                    ldst[i].re[r] = (float)lsrc[i].re;
                    ldst[i].im[r] = (float)lsrc[i].im;
                }
            }
            if (qsw_dma_contig_put((void *)(dst + pos), ldst,
                                   (int64_t)n * 64) != 0) {
                a->error = 1;
                return;
            }
        }
        return;
    }
    if (a->mode == 1) {
        const qsw_v8 *src = (const qsw_v8 *)a->src[0];
        qsw_c128 *dst[8];
        qsw_v8 *lsrc = (qsw_v8 *)qsw_ldm_pool;
        qsw_c128 *ldst = (qsw_c128 *)(qsw_ldm_pool + (size_t)maxe * 64u);
        int r, i;
        if (src == 0) { a->error = 2; return; }
        for (r = 0; r < n_rhs; ++r)
            dst[r] = (qsw_c128 *)a->dst[r];
        for (pos = start; pos < end; pos += maxe) {
            int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
            if (qsw_dma_contig_get(lsrc, (const void *)(src + pos),
                                   (int64_t)n * 64) != 0) {
                a->error = 1;
                return;
            }
            for (r = 0; r < n_rhs; ++r) {
                for (i = 0; i < n; ++i) {
                    ldst[i].re = (double)lsrc[i].re[r];
                    ldst[i].im = (double)lsrc[i].im[r];
                }
                if (qsw_dma_contig_put((void *)(dst[r] + pos), ldst,
                                       (int64_t)n * 16) != 0) {
                    a->error = 1;
                    return;
                }
            }
        }
        return;
    }
    if (a->mode == 2) {
        const qsw_c64 *src[8];
        qsw_v8 *dst = (qsw_v8 *)a->dst[0];
        qsw_c64 *lsrc = (qsw_c64 *)qsw_ldm_pool;
        qsw_v8 *ldst = (qsw_v8 *)(qsw_ldm_pool + (size_t)maxe * 8u);
        int r, i;
        for (r = 0; r < n_rhs; ++r)
            src[r] = (const qsw_c64 *)a->src[r];
        if (dst == 0) { a->error = 2; return; }
        for (pos = start; pos < end; pos += maxe) {
            int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
            if (n_rhs < 8) memset(ldst, 0, (size_t)n * 64u);
            for (r = 0; r < n_rhs; ++r) {
                if (qsw_dma_contig_get(lsrc, (const void *)(src[r] + pos),
                                       (int64_t)n * 8) != 0) {
                    a->error = 1;
                    return;
                }
                for (i = 0; i < n; ++i) {
                    ldst[i].re[r] = lsrc[i].re;
                    ldst[i].im[r] = lsrc[i].im;
                }
            }
            if (qsw_dma_contig_put((void *)(dst + pos), ldst,
                                   (int64_t)n * 64) != 0) {
                a->error = 1;
                return;
            }
        }
        return;
    }
    if (a->mode == 3) {
        const qsw_v8 *src = (const qsw_v8 *)a->src[0];
        qsw_c64 *dst[8];
        qsw_v8 *lsrc = (qsw_v8 *)qsw_ldm_pool;
        qsw_c64 *ldst = (qsw_c64 *)(qsw_ldm_pool + (size_t)maxe * 64u);
        int r, i;
        if (src == 0) { a->error = 2; return; }
        for (r = 0; r < n_rhs; ++r)
            dst[r] = (qsw_c64 *)a->dst[r];
        for (pos = start; pos < end; pos += maxe) {
            int n = (int)((end - pos < maxe) ? (end - pos) : maxe);
            if (qsw_dma_contig_get(lsrc, (const void *)(src + pos),
                                   (int64_t)n * 64) != 0) {
                a->error = 1;
                return;
            }
            for (r = 0; r < n_rhs; ++r) {
                for (i = 0; i < n; ++i) {
                    ldst[i].re = lsrc[i].re[r];
                    ldst[i].im = lsrc[i].im[r];
                }
                if (qsw_dma_contig_put((void *)(dst[r] + pos), ldst,
                                       (int64_t)n * 8) != 0) {
                    a->error = 1;
                    return;
                }
            }
        }
        return;
    }
    a->error = 2;
}
