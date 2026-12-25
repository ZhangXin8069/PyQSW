/*
 * qsw_mg_coarse_dslash_ldm.h — internal template include for the LDM/DMA
 * coarse-grid multigrid Dslash kernel.
 *
 * Included twice from qsw_slave.c (c128 and c64).  The includer defines
 * MGCD_LDM_NAME, MGCD_LDM_T, MGCD_LDM_GET, MGCD_LDM_SET.
 *
 * Layouts (full 4D coordinates, no parity folding):
 *   fermion  [E][X,Y,Z,T]             (T contiguous)
 *   sitting  [E_out][E_in][X,Y,Z,T]
 *   hopping  [2][4][E_out][E_in][X,Y,Z,T]
 * For each spatial (x,y,z) block all T times of the E-component center spinor
 * are staged in LDM once.  For each output component E_out, the sitting matrix
 * rows and each direction's hopping pair are fetched as E consecutive T-length
 * strided rows; spatial neighbor spinors (+/-x,+/-y,+/-z) are fetched the same
 * way and temporal shifts are folded within the LDM center rows.  The output
 * row for E_out is accumulated in LDM and written back with one contiguous DMA.
 *
 * Footprint: (5*E + 1) * T complex entries (center, fwd, bwd, hop0, hop1,
 * outrow); requires (5*E+1)*T*sizeof(T) <= 96 KiB, otherwise the direct kernel
 * is used.  For example E=24, T=32 fits (62 KiB for c128).
 */
static void MGCD_LDM_NAME(QswMgCoarseDslashArgs *a, int tid)
{
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int64_t vol = (int64_t)X * Y * Z * T;
    const int elem = (int)sizeof(MGCD_LDM_T);
    const MGCD_LDM_T *fin = (const MGCD_LDM_T *)a->fermion_in;
    const MGCD_LDM_T *sit = (const MGCD_LDM_T *)a->sitting;
    const MGCD_LDM_T *hop = (const MGCD_LDM_T *)a->hopping;
    MGCD_LDM_T *fout = (MGCD_LDM_T *)a->fermion_out;
    MGCD_LDM_T *center = (MGCD_LDM_T *)qsw_ldm_pool;
    MGCD_LDM_T *fwd = center + (int64_t)E * T;
    MGCD_LDM_T *bwd = fwd + (int64_t)E * T;
    MGCD_LDM_T *hop0 = bwd + (int64_t)E * T;
    MGCD_LDM_T *hop1 = hop0 + (int64_t)E * T;
    MGCD_LDM_T *outrow = hop1 + (int64_t)E * T;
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
        int64_t rem = blk / Z;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int64_t base = ((int64_t)((x * Y + y) * Z + z)) * T;
        const char *fin_b = (const char *)fin;
        const char *sit_b = (const char *)sit;
        const char *hop_b = (const char *)hop;
        char *fout_b = (char *)fout;
        int eo, dir, e, t;
        if (qsw_dma_rows_get(center, fin_b + base * elem, vol, E, T, elem) != 0) {
            a->error = 1;
            return;
        }
        for (eo = 0; eo < E; ++eo) {
            int64_t dst_off = (int64_t)eo * vol + base;
            for (t = 0; t < T; ++t) {
                outrow[t].re = 0;
                outrow[t].im = 0;
            }
            /* sitting contribution: reuse hop0 as the E-row sitting buffer */
            if (qsw_dma_rows_get(
                    hop0,
                    sit_b + ((int64_t)eo * E * vol + base) * elem,
                    vol, E, T, elem) != 0) {
                a->error = 1;
                return;
            }
            for (t = 0; t < T; ++t) {
                qsw_acc sum = MGCD_LDM_GET(&outrow[t]);
                for (e = 0; e < E; ++e) {
                    qsw_acc sv = MGCD_LDM_GET(&hop0[(int64_t)e * T + t]);
                    qsw_acc cv = MGCD_LDM_GET(&center[(int64_t)e * T + t]);
                    sum = st_add(sum, st_mul(sv, cv));
                }
                MGCD_LDM_SET(&outrow[t], sum);
            }
            for (dir = 0; dir < 4; ++dir) {
                int64_t hop_f_off =
                    ((int64_t)((0 * 4 + dir) * E + eo) * E) * vol + base;
                int64_t hop_b_off =
                    ((int64_t)((1 * 4 + dir) * E + eo) * E) * vol + base;
                if (qsw_dma_rows_get(hop0, hop_b + hop_f_off * elem,
                                     vol, E, T, elem) != 0 ||
                    qsw_dma_rows_get(hop1, hop_b + hop_b_off * elem,
                                     vol, E, T, elem) != 0) {
                    a->error = 1;
                    return;
                }
                if (dir < 3) {
                    int nx = x, ny = y, nz = z;
                    int fdim = (dir == 0) ? X : (dir == 1) ? Y : Z;
                    int cur = (dir == 0) ? x : (dir == 1) ? y : z;
                    int f = (cur + 1 == fdim) ? 0 : cur + 1;
                    int b = (cur == 0) ? fdim - 1 : cur - 1;
                    int fx = x, fy = y, fz = z;
                    int bx = x, by = y, bz = z;
                    int64_t fbase, bbase;
                    if (dir == 0) { fx = f; bx = b; }
                    else if (dir == 1) { fy = f; by = b; }
                    else { fz = f; bz = b; }
                    fbase = ((int64_t)((fx * Y + fy) * Z + fz)) * T;
                    bbase = ((int64_t)((bx * Y + by) * Z + bz)) * T;
                    (void)nx; (void)ny; (void)nz;
                    if (qsw_dma_rows_get(fwd, fin_b + fbase * elem,
                                         vol, E, T, elem) != 0 ||
                        qsw_dma_rows_get(bwd, fin_b + bbase * elem,
                                         vol, E, T, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    for (t = 0; t < T; ++t) {
                        qsw_acc sum = MGCD_LDM_GET(&outrow[t]);
                        for (e = 0; e < E; ++e) {
                            qsw_acc h0 = MGCD_LDM_GET(
                                &hop0[(int64_t)e * T + t]);
                            qsw_acc h1 = MGCD_LDM_GET(
                                &hop1[(int64_t)e * T + t]);
                            qsw_acc fp = MGCD_LDM_GET(
                                &fwd[(int64_t)e * T + t]);
                            qsw_acc fm = MGCD_LDM_GET(
                                &bwd[(int64_t)e * T + t]);
                            sum = st_add(sum, st_mul(h0, fp));
                            sum = st_add(sum, st_mul(h1, fm));
                        }
                        MGCD_LDM_SET(&outrow[t], sum);
                    }
                } else {
                    for (t = 0; t < T; ++t) {
                        int tf = (t + 1 == T) ? 0 : t + 1;
                        int tb = (t == 0) ? T - 1 : t - 1;
                        qsw_acc sum = MGCD_LDM_GET(&outrow[t]);
                        for (e = 0; e < E; ++e) {
                            qsw_acc h0 = MGCD_LDM_GET(
                                &hop0[(int64_t)e * T + t]);
                            qsw_acc h1 = MGCD_LDM_GET(
                                &hop1[(int64_t)e * T + t]);
                            qsw_acc fp = MGCD_LDM_GET(
                                &center[(int64_t)e * T + tf]);
                            qsw_acc fm = MGCD_LDM_GET(
                                &center[(int64_t)e * T + tb]);
                            sum = st_add(sum, st_mul(h0, fp));
                            sum = st_add(sum, st_mul(h1, fm));
                        }
                        MGCD_LDM_SET(&outrow[t], sum);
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
