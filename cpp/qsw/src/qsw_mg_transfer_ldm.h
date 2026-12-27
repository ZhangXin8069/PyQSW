/*
 * qsw_mg_transfer_ldm.h — internal template include for LDM/DMA multigrid
 * restrict/prolong transfer kernels.
 *
 * Included twice from qsw_slave.c (c128 and c64).  The includer defines
 * MGT_LDM_NAME, MGT_LDM_T, MGT_LDM_GET, MGT_LDM_SET.
 *
 * Layouts (mode 0 restrict, mode 1 prolong):
 *   fine       [12][Xf,Yf,Zf,Tf]
 *   coarse     [E][Xc,Yc,Zc,Tc]
 *   null_vecs  [E][12][Xf,Yf,Zf,Tf]
 * Blocking factors bx=Xf/Xc, by, bz, bt=Tf/Tc.
 *
 * Restrict: each slave owns coarse spatial blocks (xc,yc,zc).  The 12
 * components of all bx*by*bz fine spatial sites in the block are gathered
 * once into LDM (12*Nsp*Tf entries); for each coarse component eo, the null
 * vector block of each fine spatial site is streamed in (12*Tf rows, one
 * strided DMA) and contracted in double-precision accumulators; the Tc
 * coarse-time outputs are written with one contiguous DMA per eo.
 *
 * Prolong: each slave owns fine spatial blocks (xf,yf,zf).  The E coarse
 * components for the matching coarse spatial block are staged once (E*Tc
 * entries); per fine component e_idx the E null rows over Tf times are
 * streamed in (E*Tf entries) and combined in LDM, then written back with one
 * contiguous DMA per component.
 */
static void MGT_LDM_NAME(QswMgTransferArgs *a, int tid)
{
    const int E = a->E;
    const int e = (a->e > 0) ? a->e : 12;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int elem = (int)sizeof(MGT_LDM_T);
    const int64_t fvol = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t cvol = (int64_t)Xc * Yc * Zc * Tc;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const MGT_LDM_T *null_b = (const MGT_LDM_T *)a->null_vecs;
    if (E <= 0 || e <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
        Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        bx <= 0 || by <= 0 || bz <= 0 || bt <= 0 ||
        Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
        a->error = 2;
        return;
    }
    if (a->mode == 1) {
        /* Prolong: fine_out[e][fbase+tf] = sum_E null[e][E,e,f] * coarse[E,c,tc] */
        const MGT_LDM_T *coarse = (const MGT_LDM_T *)a->coarse_in;
        MGT_LDM_T *fout = (MGT_LDM_T *)a->fine_out;
        const int64_t cb_rows = (int64_t)E * Tc;
        const int64_t nb_rows = (int64_t)E * Tf;
        const int64_t out_len = Tf;
        const int64_t total_bytes =
            (cb_rows + nb_rows + out_len) * elem;
        MGT_LDM_T *cbuf, *nbuf, *outrow;
        int64_t nblk = (int64_t)Xf * Yf * Zf;
        int64_t blk;
        if (total_bytes > QSW_LDM_POOL_BYTES) {
            a->error = 2;
            return;
        }
        cbuf = (MGT_LDM_T *)qsw_ldm_pool;
        nbuf = cbuf + cb_rows;
        outrow = nbuf + nb_rows;
        for (blk = tid; blk < nblk; blk += 64) {
            int zf = (int)(blk % Zf);
            int64_t rem = blk / Zf;
            int yf = (int)(rem % Yf);
            int xf = (int)(rem / Yf);
            int xc = xf / bx, yc = yf / by, zc = zf / bz;
            int64_t fbase = ((int64_t)((xf * Yf + yf) * Zf + zf)) * Tf;
            int64_t cbase = ((int64_t)((xc * Yc + yc) * Zc + zc)) * Tc;
            int e_idx, tf;
            if (qsw_dma_rows_get(cbuf, (const char *)coarse +
                                 cbase * elem, cvol, E, Tc, elem) != 0) {
                a->error = 1;
                return;
            }
            for (e_idx = 0; e_idx < e; ++e_idx) {
                const char *nstart = (const char *)null_b +
                    (((int64_t)e_idx * fvol) + fbase) * elem;
                if (qsw_dma_rows_get(nbuf, nstart, e * fvol,
                                     E, Tf, elem) != 0) {
                    a->error = 1;
                    return;
                }
                for (tf = 0; tf < Tf; ++tf) {
                    int tc = tf / bt;
                    qsw_acc sum = st_make(0.0, 0.0);
                    int e;
                    for (e = 0; e < E; ++e) {
                        qsw_acc nv = MGT_LDM_GET(
                            &nbuf[(int64_t)e * Tf + tf]);
                        qsw_acc cv = MGT_LDM_GET(
                            &cbuf[(int64_t)e * Tc + tc]);
                        sum = st_add(sum, st_mul(nv, cv));
                    }
                    MGT_LDM_SET(&outrow[tf], sum);
                }
                if (qsw_dma_rows_put(
                        (char *)fout +
                            ((int64_t)e_idx * fvol + fbase) * elem,
                        outrow, Tf, 1, Tf, elem) != 0) {
                    a->error = 1;
                    return;
                }
            }
        }
        return;
    }
    if (a->mode == 0) {
        /* Restrict: coarse_out[eo,csite] = sum fine sites comps of
         * conj(null[eo,comp,f]) * fine[comp,f]. */
        const MGT_LDM_T *fine = (const MGT_LDM_T *)a->fine;
        MGT_LDM_T *cout = (MGT_LDM_T *)a->coarse_out;
        const int nsp = bx * by * bz;
        const int64_t fine_entries = (int64_t)e * nsp * Tf;
        const int64_t null_entries = (int64_t)e * Tf;
        unsigned char *p = qsw_ldm_pool;
        MGT_LDM_T *fine_buf;
        MGT_LDM_T *null_buf;
        qsw_acc *outacc;
        MGT_LDM_T *outrow;
        size_t bytes_fine, bytes_null, bytes_acc, bytes_out;
        int64_t nblk = (int64_t)Xc * Yc * Zc;
        int64_t blk;
        bytes_fine = (size_t)fine_entries * elem;
        bytes_null = (size_t)null_entries * elem;
        bytes_acc = (size_t)Tc * sizeof(qsw_acc);
        bytes_out = (size_t)Tc * elem;
        if (bytes_fine + bytes_null + bytes_acc + bytes_out + 16 >
            (size_t)QSW_LDM_POOL_BYTES) {
            a->error = 2;
            return;
        }
        fine_buf = (MGT_LDM_T *)p;
        p += bytes_fine;
        null_buf = (MGT_LDM_T *)p;
        p += bytes_null;
        p = (unsigned char *)(((uintptr_t)p + 15u) & ~(uintptr_t)15u);
        outacc = (qsw_acc *)p;
        p += bytes_acc;
        outrow = (MGT_LDM_T *)p;
        for (blk = tid; blk < nblk; blk += 64) {
            int zc = (int)(blk % Zc);
            int64_t rem = blk / Zc;
            int yc = (int)(rem % Yc);
            int xc = (int)(rem / Yc);
            int64_t cbase = ((int64_t)((xc * Yc + yc) * Zc + zc)) * Tc;
            int eo, sp, tc, comp, dt;
            for (sp = 0; sp < nsp; ++sp) {
                int dx = sp / (by * bz);
                int64_t r = sp % (by * bz);
                int dy = (int)(r / bz);
                int dz = (int)(r % bz);
                int xf = xc * bx + dx;
                int yf = yc * by + dy;
                int zf = zc * bz + dz;
                int64_t fbase = ((int64_t)((xf * Yf + yf) * Zf + zf)) * Tf;
                if (qsw_dma_rows_get(
                        fine_buf + (int64_t)sp * e * Tf,
                        (const char *)fine + fbase * elem,
                        fvol, e, Tf, elem) != 0) {
                    a->error = 1;
                    return;
                }
            }
            for (eo = 0; eo < E; ++eo) {
                for (tc = 0; tc < Tc; ++tc) {
                    outacc[tc].re = 0.0;
                    outacc[tc].im = 0.0;
                }
                for (sp = 0; sp < nsp; ++sp) {
                    int dx = sp / (by * bz);
                    int64_t r = sp % (by * bz);
                    int dy = (int)(r / bz);
                    int dz = (int)(r % bz);
                    int xf = xc * bx + dx;
                    int yf = yc * by + dy;
                    int zf = zc * bz + dz;
                    int64_t fbase =
                        ((int64_t)((xf * Yf + yf) * Zf + zf)) * Tf;
                    const char *nstart = (const char *)null_b +
                        (((int64_t)eo * e * fvol) + fbase) * elem;
                    if (qsw_dma_rows_get(null_buf, nstart, fvol,
                                         e, Tf, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    for (tc = 0; tc < Tc; ++tc) {
                        qsw_acc sum = outacc[tc];
                        for (comp = 0; comp < e; ++comp) {
                            for (dt = 0; dt < bt; ++dt) {
                                int tf = tc * bt + dt;
                                qsw_acc nv = MGT_LDM_GET(
                                    &null_buf[(int64_t)comp * Tf + tf]);
                                qsw_acc fv = MGT_LDM_GET(
                                    &fine_buf[(int64_t)sp * e * Tf +
                                              (int64_t)comp * Tf + tf]);
                                sum = st_add(sum, st_mul(st_conj(nv), fv));
                            }
                        }
                        outacc[tc] = sum;
                    }
                }
                for (tc = 0; tc < Tc; ++tc) {
                    MGT_LDM_SET(&outrow[tc], outacc[tc]);
                }
                if (qsw_dma_rows_put(
                        (char *)cout +
                            ((int64_t)eo * cvol + cbase) * elem,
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
