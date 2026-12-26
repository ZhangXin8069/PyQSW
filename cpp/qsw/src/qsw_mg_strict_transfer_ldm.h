/*
 * DEPRECATED (2026-12-26): upstream Strict-MG is deprecated per user
 * instruction; no longer ported/aligned to pyqsw; historical code kept frozen
 * (sync matrix N/A). Active taskbook: logs/v20261227.txt.
 * qsw_mg_strict_transfer_ldm.h — LDM/DMA kernels for upstream Strict-MG
 * parity restrict/prolong (`applyMultigridStrictRestrictQcu` /
 * `applyMultigridStrictProLongQcu`).
 *
 * Included twice from qsw_slave.c (c128 and c64).  The includer defines
 * SGT_LDM_NAME, SGT_LDM_T, SGT_LDM_GET, SGT_LDM_SET.
 *
 * Layouts:
 *   fine        [e][Xf][Yf][Zf][Tf/2]  (one parity, compact half-site order;
 *                                      t = 2*th + (parity ^ ((x+y+z)&1)))
 *   coarse      [E][Xc][Yc][Zc][Tc]
 *   null_vecs   [E][e][Xc][bx][Yc][by][Zc][bz][Tc][bt]
 *               (row-major equivalent to [E][e][Xf][Yf][Zf][Tf] because the
 *                blocked axes flatten in order)
 *
 * Restrict: each slave owns coarse spatial blocks (xc,yc,zc).  All fine
 * values of the block are staged once in LDM (`e*bx*by*bz*Tf/2` entries);
 * per coarse component, each fine spatial site streams its `e*Tf` null
 * values with one strided DMA and contracts in double accumulators.
 *
 * Prolong: each slave owns fine spatial sites (xf,yf,zf).  The matching E
 * coarse values over Tc are staged once; per fine component, the E null rows
 * of Tf contiguous time values are streamed and combined into the Ht parity
 * outputs, which are then written with one contiguous DMA per component.
 */
static void SGT_LDM_NAME(QswMgStrictTransferArgs *a, int tid)
{
    const int E = a->E, e = a->e;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int Ht = Tf / 2;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int spatial_count = Xf * Yf * Zf;
    const int64_t fvol = (int64_t)spatial_count * Ht;
    const int64_t ffull = (int64_t)spatial_count * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    const int elem = (int)sizeof(SGT_LDM_T);
    const SGT_LDM_T *null_b = (const SGT_LDM_T *)a->null_vecs;
    if (a->mode == 1) {
        const SGT_LDM_T *coarse = (const SGT_LDM_T *)a->coarse_in;
        SGT_LDM_T *fout = (SGT_LDM_T *)a->fine_out;
        const int64_t cbuf_n = (int64_t)E * Tc;
        const int64_t nbuf_n = (int64_t)E * Tf;
        const size_t bytes =
            (size_t)(cbuf_n + nbuf_n + Ht) * (size_t)elem;
        SGT_LDM_T *cbuf, *nbuf, *outrow;
        int64_t spatial;
        if (bytes > QSW_LDM_POOL_BYTES) {
            a->error = 2;
            return;
        }
        cbuf = (SGT_LDM_T *)qsw_ldm_pool;
        nbuf = cbuf + cbuf_n;
        outrow = nbuf + nbuf_n;
        for (spatial = tid; spatial < spatial_count; spatial += 64) {
            int xf = (int)((spatial / (int64_t)(Yf * Zf)) % Xf);
            int yf = (int)((spatial / Zf) % Yf);
            int zf = (int)(spatial % Zf);
            int xc = xf / bx, yc = yf / by, zc = zf / bz;
            int64_t csite = (int64_t)((xc * Yc + yc) * Zc + zc) * Tc;
            int64_t sbase = spatial * Tf;
            int bit = a->parity ^ ((xf + yf + zf) & 1);
            int comp, th, i;
            if (qsw_dma_rows_get(cbuf, (const char *)coarse + csite * elem,
                                 cvol, E, Tc, elem) != 0) {
                a->error = 1;
                return;
            }
            for (comp = 0; comp < e; ++comp) {
                const char *nstart = (const char *)null_b +
                    ((int64_t)comp * ffull + sbase) * elem;
                if (qsw_dma_rows_get(nbuf, nstart, (int64_t)e * ffull,
                                     E, Tf, elem) != 0) {
                    a->error = 1;
                    return;
                }
                for (th = 0; th < Ht; ++th) {
                    int tf = 2 * th + bit;
                    int tc = tf / bt;
                    qsw_acc sum = st_make(0.0, 0.0);
                    for (i = 0; i < E; ++i) {
                        qsw_acc nv = SGT_LDM_GET(
                            &nbuf[(int64_t)i * Tf + tf]);
                        qsw_acc cv = SGT_LDM_GET(
                            &cbuf[(int64_t)i * Tc + tc]);
                        sum = st_add(sum, st_mul(nv, cv));
                    }
                    SGT_LDM_SET(&outrow[th], sum);
                }
                if (qsw_dma_rows_put(
                        (char *)fout +
                            ((int64_t)comp * fvol + spatial * Ht) * elem,
                        outrow, Ht, 1, Ht, elem) != 0) {
                    a->error = 1;
                    return;
                }
            }
        }
        return;
    }
    if (a->mode == 0) {
        const SGT_LDM_T *fine = (const SGT_LDM_T *)a->fine_in;
        SGT_LDM_T *cout = (SGT_LDM_T *)a->coarse_out;
        const int nsp = bx * by * bz;
        const int64_t fine_entries = (int64_t)e * nsp * Ht;
        const int64_t null_entries = (int64_t)e * Tf;
        unsigned char *p = qsw_ldm_pool;
        SGT_LDM_T *fine_buf, *null_buf, *outrow;
        qsw_acc *outacc;
        size_t bytes_fine = (size_t)fine_entries * (size_t)elem;
        size_t bytes_null = (size_t)null_entries * (size_t)elem;
        size_t bytes_acc = (size_t)Tc * sizeof(qsw_acc);
        size_t bytes_out = (size_t)Tc * (size_t)elem;
        int64_t nblk = (int64_t)Xc * Yc * Zc;
        int64_t blk;
        if (bytes_fine + bytes_null + bytes_acc + bytes_out + 16 >
            (size_t)QSW_LDM_POOL_BYTES) {
            a->error = 2;
            return;
        }
        fine_buf = (SGT_LDM_T *)p;
        p += bytes_fine;
        null_buf = (SGT_LDM_T *)p;
        p += bytes_null;
        p = (unsigned char *)(((uintptr_t)p + 15u) & ~(uintptr_t)15u);
        outacc = (qsw_acc *)p;
        p += bytes_acc;
        outrow = (SGT_LDM_T *)p;
        for (blk = tid; blk < nblk; blk += 64) {
            int zc = (int)(blk % Zc);
            int yc = (int)((blk / Zc) % Yc);
            int xc = (int)(blk / ((int64_t)Zc * Yc));
            int64_t cbase = (int64_t)((xc * Yc + yc) * Zc + zc) * Tc;
            int sp, i, comp, th;
            for (sp = 0; sp < nsp; ++sp) {
                int dx = sp / (by * bz);
                int dy = (sp / bz) % by;
                int dz = sp % bz;
                int xf = xc * bx + dx, yf = yc * by + dy, zf = zc * bz + dz;
                int64_t spatial =
                    ((int64_t)(xf * Yf + yf) * Zf + zf);
                if (qsw_dma_rows_get(
                        fine_buf + (int64_t)sp * e * Ht,
                        (const char *)fine + spatial * Ht * elem,
                        fvol, e, Ht, elem) != 0) {
                    a->error = 1;
                    return;
                }
            }
            for (i = 0; i < E; ++i) {
                for (th = 0; th < Tc; ++th)
                    outacc[th].re = outacc[th].im = 0.0;
                for (sp = 0; sp < nsp; ++sp) {
                    int dx = sp / (by * bz);
                    int dy = (sp / bz) % by;
                    int dz = sp % bz;
                    int xf = xc * bx + dx, yf = yc * by + dy;
                    int zf = zc * bz + dz;
                    int64_t spatial =
                        ((int64_t)(xf * Yf + yf) * Zf + zf);
                    int bit = a->parity ^ ((xf + yf + zf) & 1);
                    const char *nstart = (const char *)null_b +
                        ((int64_t)i * e * ffull + spatial * Tf) * elem;
                    if (qsw_dma_rows_get(null_buf, nstart, ffull,
                                         e, Tf, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    for (comp = 0; comp < e; ++comp) {
                        for (th = 0; th < Ht; ++th) {
                            int tf = 2 * th + bit;
                            int tc = tf / bt;
                            qsw_acc nv = SGT_LDM_GET(
                                &null_buf[(int64_t)comp * Tf + tf]);
                            qsw_acc fv = SGT_LDM_GET(
                                &fine_buf[((int64_t)sp * e + comp) * Ht +
                                          th]);
                            qsw_acc prod = st_mul(st_conj(nv), fv);
                            outacc[tc] = st_add(outacc[tc], prod);
                        }
                    }
                }
                for (th = 0; th < Tc; ++th)
                    SGT_LDM_SET(&outrow[th], outacc[th]);
                if (qsw_dma_rows_put(
                        (char *)cout +
                            ((int64_t)i * cvol + cbase) * elem,
                        outrow, Tc, 1, Tc, elem) != 0) {
                    a->error = 1;
                    return;
                }
            }
        }
        return;
    }
    a->error = 2;
}
