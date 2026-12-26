/*
 * DEPRECATED (2026-12-26): upstream Strict-MG is deprecated per user
 * instruction; no longer ported/aligned to pyqsw; historical code kept frozen
 * (sync matrix N/A). Active taskbook: logs/v20261226.txt.
 * qsw_mg_strict_coarse_ldm.h — LDM/DMA coarse-grid operator for the upstream
 * Strict-MG entry `applyMultigridStrictCoarseQcu`.
 *
 * Included twice from qsw_slave.c (c128 and c64).  The includer defines
 * MGC_LDM_NAME, MGC_LDM_T, MGC_LDM_GET, MGC_LDM_SET.
 *
 * Layouts (periodic single-rank coordinates):
 *   fermion  [E][X,Y,Z,T]
 *   links    [2][4][E][E][X,Y,Z,T]
 *   onsite   [onsite_index][E][E][X,Y,Z,T]  (optional)
 * Action at site q:
 *   out[row,q] = sum_col onsite[idx,row,col,q] * in[col,q]
 *              + sum_dim,col links[0,dim,row,col,q] * in[col,q+mu]
 *              + sum_dim,col conj(links[1,dim,col,row,q-mu]) * in[col,q-mu]
 * (the backward array is stored at q-mu with transposed indices, matching
 * strict_coarse_apply_kernel in apply_multigrid_strict.cu).
 *
 * Each slave owns spatial (x,y,z) blocks and stages the E-component center
 * spinor and neighbor spinors over all T times in LDM.  Per output component
 * the optional onsite row, forward/backward link rows and output row are
 * fetched with strided DMA; temporal shifts are folded within the LDM center.
 */
static void MGC_LDM_NAME(QswMgStrictCoarseArgs *a, int tid)
{
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int64_t vol = (int64_t)X * Y * Z * T;
    const int elem = (int)sizeof(MGC_LDM_T);
    const MGC_LDM_T *fin = (const MGC_LDM_T *)a->fermion_in;
    const MGC_LDM_T *links = (const MGC_LDM_T *)a->links;
    const MGC_LDM_T *onsite = (const MGC_LDM_T *)a->onsite;
    MGC_LDM_T *fout = (MGC_LDM_T *)a->fermion_out;
    MGC_LDM_T *center = (MGC_LDM_T *)qsw_ldm_pool;
    MGC_LDM_T *fwd = center + (int64_t)E * T;
    MGC_LDM_T *bwd = fwd + (int64_t)E * T;
    MGC_LDM_T *hop0 = bwd + (int64_t)E * T;
    MGC_LDM_T *hop1 = hop0 + (int64_t)E * T;
    MGC_LDM_T *outrow = hop1 + (int64_t)E * T;
    int64_t nblk = (int64_t)X * Y * Z;
    int64_t blk;
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0) {
        a->error = 2;
        return;
    }
    if ((int64_t)(5 * E + 1) * T * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    for (blk = tid; blk < nblk; blk += 64) {
        int z = (int)(blk % Z);
        int y = (int)((blk / Z) % Y);
        int x = (int)(blk / ((int64_t)Z * Y));
        int64_t base = ((int64_t)((x * Y + y) * Z + z)) * T;
        const char *links_b = (const char *)links;
        const char *onsite_b = (const char *)onsite;
        char *fout_b = (char *)fout;
        int eo, dir, e, t;
        if (qsw_dma_rows_get(center, (const char *)fin + base * elem,
                             vol, E, T, elem) != 0) {
            a->error = 1;
            return;
        }
        for (eo = 0; eo < E; ++eo) {
            int64_t dst_off = (int64_t)eo * vol + base;
            for (t = 0; t < T; ++t) {
                outrow[t].re = 0.0;
                outrow[t].im = 0.0;
            }
            if (a->onsite_index >= 0) {
                int64_t on_off =
                    (((int64_t)a->onsite_index * E + eo) * E) * vol + base;
                if (qsw_dma_rows_get(hop0, onsite_b + on_off * elem,
                                     vol, E, T, elem) != 0) {
                    a->error = 1;
                    return;
                }
                for (t = 0; t < T; ++t) {
                    qsw_acc sum = MGC_LDM_GET(&outrow[t]);
                    for (e = 0; e < E; ++e) {
                        qsw_acc ov = MGC_LDM_GET(
                            &hop0[(int64_t)e * T + t]);
                        qsw_acc cv = MGC_LDM_GET(
                            &center[(int64_t)e * T + t]);
                        sum = st_add(sum, st_mul(ov, cv));
                    }
                    MGC_LDM_SET(&outrow[t], sum);
                }
            }
            for (dir = 0; dir < 4; ++dir) {
                int64_t hop_f_off =
                    (((int64_t)(0 * 4 + dir) * E + eo) * E) * vol + base;
                if (qsw_dma_rows_get(hop0, links_b + hop_f_off * elem,
                                     vol, E, T, elem) != 0) {
                    a->error = 1;
                    return;
                }
                if (dir < 3) {
                    int nx = x, ny = y, nz = z;
                    int fdim = (dir == 0) ? X : (dir == 1) ? Y : Z;
                    int cur = (dir == 0) ? x : (dir == 1) ? y : z;
                    int nf = (cur + 1 == fdim) ? 0 : cur + 1;
                    int nb = (cur == 0) ? fdim - 1 : cur - 1;
                    int fx = x, fy = y, fz = z;
                    int bx = x, by = y, bz = z;
                    int64_t fbase, bbase;
                    if (dir == 0) { fx = nf; bx = nb; }
                    else if (dir == 1) { fy = nf; by = nb; }
                    else { fz = nf; bz = nb; }
                    fbase = ((int64_t)((fx * Y + fy) * Z + fz)) * T;
                    bbase = ((int64_t)((bx * Y + by) * Z + bz)) * T;
                    if (qsw_dma_rows_get(fwd, (const char *)fin +
                                         fbase * elem, vol, E, T, elem) != 0 ||
                        qsw_dma_rows_get(bwd, (const char *)fin +
                                         bbase * elem, vol, E, T, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    /* backward link at q-mu: rows e (col) stride E*vol,
                     * column eo (row), conjugated by the caller side. */
                    int64_t hop_b_off =
                        (((int64_t)(1 * 4 + dir) * E * E) + eo) * vol + bbase;
                    if (qsw_dma_rows_get(hop1, links_b + hop_b_off * elem,
                                         (int64_t)E * vol, E, T, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    for (t = 0; t < T; ++t) {
                        qsw_acc sum = MGC_LDM_GET(&outrow[t]);
                        for (e = 0; e < E; ++e) {
                            qsw_acc h0 = MGC_LDM_GET(
                                &hop0[(int64_t)e * T + t]);
                            qsw_acc h1 = MGC_LDM_GET(
                                &hop1[(int64_t)e * T + t]);
                            qsw_acc fp = MGC_LDM_GET(
                                &fwd[(int64_t)e * T + t]);
                            qsw_acc fm = MGC_LDM_GET(
                                &bwd[(int64_t)e * T + t]);
                            sum = st_add(sum, st_mul(h0, fp));
                            sum = st_add(sum, st_mul(st_conj(h1), fm));
                        }
                        MGC_LDM_SET(&outrow[t], sum);
                    }
                    (void)nx; (void)ny; (void)nz;
                } else {
                    int64_t hop_b_off =
                        (((int64_t)(1 * 4 + 3) * E * E) + eo) * vol + base;
                    if (qsw_dma_rows_get(hop1, links_b + hop_b_off * elem,
                                         (int64_t)E * vol, E, T, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    for (t = 0; t < T; ++t) {
                        int tf = (t + 1 == T) ? 0 : t + 1;
                        int tb = (t == 0) ? T - 1 : t - 1;
                        qsw_acc sum = MGC_LDM_GET(&outrow[t]);
                        for (e = 0; e < E; ++e) {
                            qsw_acc h0 = MGC_LDM_GET(
                                &hop0[(int64_t)e * T + t]);
                            qsw_acc h1 = MGC_LDM_GET(
                                &hop1[(int64_t)e * T + tb]);
                            qsw_acc fp = MGC_LDM_GET(
                                &center[(int64_t)e * T + tf]);
                            qsw_acc fm = MGC_LDM_GET(
                                &center[(int64_t)e * T + tb]);
                            sum = st_add(sum, st_mul(h0, fp));
                            sum = st_add(sum, st_mul(st_conj(h1), fm));
                        }
                        MGC_LDM_SET(&outrow[t], sum);
                    }
                }
            }
            if (qsw_dma_rows_put(fout_b + dst_off * elem, outrow,
                                 T, 1, T, elem) != 0) {
                a->error = 1;
                return;
            }
        }
    }
}
