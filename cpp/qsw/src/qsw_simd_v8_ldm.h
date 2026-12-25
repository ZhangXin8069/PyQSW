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
            for (row = 0; row < 12; ++row)
                qsw_v8c_store(&lV[(int64_t)row * ns + s], pr[row]);
        }
        if (qsw_dma_rows_put(out + pos, lV, HS, 12, ns, 64) != 0) {
            a->error = 1; return;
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
static void dslash_v8_p1_c64(QswDslashArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];
    const int Tdim = a->dims[3], Ht = Tdim / 2;
    const int target = a->parity, source = 1 - target;
    const int gs_b = a->dagger ? 1 : -1;
    const int64_t HS = a->half_sites;
    const int Gx = a->grid[0], Gt = a->grid[3];
    const int64_t Fx = (int64_t)Y * Z * Ht;
    const int64_t Ft = (int64_t)X * Y * Z;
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
                                 HS, 12, n, 64) != 0 ||
                qsw_dma_rows_put((void *)(fr + pos), ldm_src,
                                 Fx, 12, n, 64) != 0) {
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
                                 Fx, 12, n, 64) != 0) {
                a->error = 1; return;
            }
        }
    }
    if (Gt > 1) {
        int sign_t = (a->coord[3] == Gt - 1) ? a->phase[3] : 1;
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
            if (qsw_dma_rows_put((void *)(fr + pos), ldm_src,
                                 Ft, 12, n, 64) != 0) {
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
                                 Ft, 12, n, 64) != 0) {
                a->error = 1; return;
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
    const int hp_fwd[4] = {
        (Gx > 1 && a->coord[0] == Gx - 1) ? a->phase[0] : 1,
        (Gy > 1 && a->coord[1] == Gy - 1) ? a->phase[1] : 1,
        (Gz > 1 && a->coord[2] == Gz - 1) ? a->phase[2] : 1,
        (Gt > 1 && a->coord[3] == Gt - 1) ? a->phase[3] : 1
    };
    const qsw_v8 *in_v8 = (const qsw_v8 *)a->in;
    qsw_v8 *out_v8 = (qsw_v8 *)a->out;
    const qsw_c64 *g_b = (const qsw_c64 *)a->gauge;
    int tz = 1, span = 0, nzt, cand;
    int64_t nblk, blk;
    qsw_v8 *ldm_out, *ldm_src;
    qsw_c64 *ldm_g;
    if (Ht <= 0 || Gy != 1 || Gz != 1) { a->error = 2; return; }
    for (cand = Z; cand >= 1; --cand) {
        int64_t bytes;
        if (Z % cand) continue;
        span = cand * Ht;
        bytes = (int64_t)1608 * span + 512;
        if (bytes <= (int64_t)QSW_LDM_POOL_BYTES) { tz = cand; break; }
    }
    if (tz < 1 || span <= 0) { a->error = 2; return; }
    nzt = Z / tz;
    nblk = (int64_t)X * Y * nzt;
    ldm_out = (qsw_v8 *)qsw_ldm_pool;
    ldm_src = ldm_out + 12 * span;
    ldm_g = (qsw_c64 *)(ldm_src + 12 * span);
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
    for (blk = tid; blk < nblk; blk += 64) {
        int zt = (int)(blk % nzt);
        int64_t rem = blk / nzt;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int z0 = zt * tz;
        int64_t base_tile = ((int64_t)(x * Y + y) * Z + z0) * Ht;
        int64_t own_xy = ((int64_t)(x * Y + y) * Z);
        int d, zl, i;
        memset(ldm_out, 0, (size_t)(12 * span) * sizeof(qsw_v8));
        for (d = 0; d < 2; ++d) {
            const int dim = (d == 0) ? X : Y;
            const int cur = (d == 0) ? x : y;
            const int gdim = (d == 0) ? Gx : 1;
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
                int64_t fb = ((int64_t)y * Z + z0) * Ht;
                const qsw_v8 *fr = (const qsw_v8 *)a->recv_fwd[d];
                V8_G(target * 36 + d, base_tile, span);
                if (qsw_dma_rows_get(ldm_src, (const void *)(fr + fb),
                                     face_sites[d], 12, span, 64) != 0) {
                    a->error = 1; return;
                }
                V8_HOP(d, 0, gs_f, hp_fwd[d], 0, 0, 0, span);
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
                int64_t fb = ((int64_t)y * Z + z0) * Ht;
                const qsw_v8 *fr = (const qsw_v8 *)a->recv_bwd[d];
                if (qsw_dma_rows_get(ldm_src, (const void *)(fr + fb),
                                     face_sites[d], 12, span, 64) != 0) {
                    a->error = 1; return;
                }
                v8_add_entries(ldm_out, ldm_src, (int64_t)12 * span);
            }
        }
        if (z0 + tz < Z) {
            int64_t nb_base = (own_xy + z0 + 1) * Ht;
            V8_G(target * 36 + 2, base_tile, span);
            V8_SRC(nb_base, span);
            V8_HOP(2, 0, gs_f, 1, 0, 0, 0, span);
        } else {
            int s1 = (tz - 1) * Ht, off = (tz - 1) * Ht;
            V8_G(target * 36 + 2, base_tile, span);
            if (s1 > 0) {
                int64_t nb_base = (own_xy + z0 + 1) * Ht;
                V8_SRC(nb_base, s1);
                qsw_vh64(ldm_src, s1, ldm_g, span, 2, 0, gs_f, 1,
                         ldm_out, span, 0, 0, 0, s1);
            }
            {
                int64_t nb_base = own_xy * Ht;
                V8_SRC(nb_base, Ht);
                qsw_vh64(ldm_src, Ht, ldm_g, span, 2, 0, gs_f, a->phase[2],
                         ldm_out, span, 0, off, off, Ht);
            }
        }
        if (z0 > 0) {
            int64_t nb_base = (own_xy + z0 - 1) * Ht;
            V8_G(source * 36 + 2, nb_base, span);
            V8_SRC(nb_base, span);
            V8_HOP(2, 1, gs_b, 1, 0, 0, 0, span);
        } else {
            int s1 = (tz - 1) * Ht;
            if (s1 > 0) {
                int64_t nb_base = own_xy * Ht;
                V8_G(source * 36 + 2, nb_base, s1);
                V8_SRC(nb_base, s1);
                qsw_vh64(ldm_src, s1, ldm_g, s1, 2, 1, gs_b, 1,
                         ldm_out, span, 0, 0, Ht, s1);
            }
            {
                int64_t nb_base = (own_xy + Z - 1) * Ht;
                V8_G(source * 36 + 2, nb_base, Ht);
                V8_SRC(nb_base, Ht);
                qsw_vh64(ldm_src, Ht, ldm_g, Ht, 2, 1, gs_b, a->phase[2],
                         ldm_out, span, 0, 0, 0, Ht);
            }
        }
        {
            V8_G(target * 36 + 3, base_tile, span);
            V8_SRC(base_tile, span);
            for (zl = 0; zl < tz; ++zl) {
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
                        int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                        const qsw_v8 *fr = (const qsw_v8 *)a->recv_fwd[3];
                        qsw_v8 sf[12];
                        for (i = 0; i < 12; ++i) sf[i] = fr[(int64_t)i * face_sites[3] + xyz];
                        qsw_vh64(sf, 1, ldm_g, span, 3, 0, gs_f, hp_fwd[3],
                                 ldm_out, span, 0, off + Ht - 1,
                                 off + Ht - 1, 1);
                    }
                }
            }
            V8_G(source * 36 + 3, base_tile, span);
            V8_SRC(base_tile, span);
            for (zl = 0; zl < tz; ++zl) {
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
                        int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                        const qsw_v8 *fr = (const qsw_v8 *)a->recv_bwd[3];
                        for (i = 0; i < 12; ++i)
                            v8_add_one(&ldm_out[(int64_t)i * span + off],
                                       &fr[(int64_t)i * face_sites[3] + xyz]);
                    }
                }
            }
        }
        if (qsw_dma_rows_put((void *)(out_v8 + base_tile), ldm_out,
                             HS, 12, span, 64) != 0) {
            a->error = 1; return;
        }
    }
#undef V8_HOP
#undef V8_G
#undef V8_SRC
}
