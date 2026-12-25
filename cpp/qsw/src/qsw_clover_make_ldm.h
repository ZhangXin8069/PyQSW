/*
 * qsw_clover_make_ldm.h — internal template include for the LDM/DMA Clover
 * construction kernel (A = I + factor * sum sigma_{mu,nu} (x) (F - F^dagger)).
 *
 * Included twice from qsw_slave.c (c128 and c64).  The includer defines:
 *   CLOVER_LDM_NAME, CLOVER_LDM_T, CLOVER_LDM_GET, CLOVER_LDM_SET
 *
 * Per spatial site (x,y,z), the 72 gauge component rows (both parities, four
 * directions, all Ht t2 values) are staged into LDM with one strided DMA.  For
 * each of the six (mu,nu) pairs, the spatial-neighbor link matrices required by
 * the four plaquette terms are fetched once into deduplicated LDM slots and
 * reused across all Ht t2 values; center/temporal lookups read the staged
 * center gauge directly (time shifts are folded inside the t2 rows).
 *
 * LDM layout (T elements, each row holds Ht values):
 *   C : 72 rows   center gauge [parity][row][col][dir][t2]
 *   A : 144 rows  accumulated Clover block [row12][t2] (in place output)
 *   F : 9 rows    per-pair plaquette field [3x3][t2]
 *   W : 108 rows  up to 12 deduplicated neighbor matrices (9 rows each)
 * Total 333 rows; requires 333*Ht*sizeof(T) <= 96 KiB, i.e. c128 Ht <= 18
 * (T <= 36) and c64 Ht <= 36 (T <= 72).  Larger T falls back to the direct
 * kernel (multi-rank Clover is separately unsupported).
 */
static void CLOVER_LDM_NAME(QswCloverMakeArgs *a, int tid)
{
    static const int pairs[6][2] = {
        {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
    };
    const int X = a->dims[0], Y = a->dims[1];
    const int Z = a->dims[2], Tdim = a->dims[3];
    const int Ht = Tdim / 2;
    const int64_t HS = a->half_sites;
    const int outp = a->parity;
    const int elem = (int)sizeof(CLOVER_LDM_T);
    const int64_t MAT = (int64_t)9 * Ht;
    const CLOVER_LDM_T *in = (const CLOVER_LDM_T *)a->gauge;
    CLOVER_LDM_T *out = (CLOVER_LDM_T *)a->clover;
    CLOVER_LDM_T *C = (CLOVER_LDM_T *)qsw_ldm_pool;
    CLOVER_LDM_T *A = C + (int64_t)72 * Ht;
    CLOVER_LDM_T *Fbuf = A + (int64_t)144 * Ht;
    CLOVER_LDM_T *W = Fbuf + (int64_t)9 * Ht;
    const int direct_out = a->direct_out != 0;
    const int outX = direct_out ? a->out_dims[0] : 0;
    const int outY = direct_out ? a->out_dims[1] : 0;
    const int outZ = direct_out ? a->out_dims[2] : 0;
    const int outHt = direct_out ? (a->out_dims[3] / 2) : 0;
    const int64_t outHS = direct_out ? a->out_half_sites : 0;
    CLOVER_LDM_T *Aout = 0;
    int bx0 = 0, by0 = 0, bz0 = 0;
    int nbx = X, nby = Y, nbz = Z;
    int64_t nblk;
    int64_t blk;
    if (Ht <= 0 || (outp != 0 && outp != 1)) {
        a->error = 2;
        return;
    }
    if ((int64_t)333 * Ht * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    if (direct_out) {
        int64_t used = ((int64_t)333 * Ht * elem + 63) & ~(int64_t)63;
        if (outX <= 0 || outY <= 0 || outZ <= 0 || outHt <= 0 || outHS <= 0 ||
            a->box_lo[0] != 1 || a->box_lo[1] != 1 || a->box_lo[2] != 1 ||
            used + (int64_t)144 * outHt * elem > QSW_LDM_POOL_BYTES) {
            a->error = 2;
            return;
        }
        Aout = (CLOVER_LDM_T *)((char *)qsw_ldm_pool + used);
    }
    if (a->box_ext[0] > 0 && a->box_ext[1] > 0 && a->box_ext[2] > 0) {
        bx0 = a->box_lo[0]; by0 = a->box_lo[1]; bz0 = a->box_lo[2];
        nbx = a->box_ext[0]; nby = a->box_ext[1]; nbz = a->box_ext[2];
        if (bx0 < 0 || by0 < 0 || bz0 < 0 ||
            bx0 + nbx > X || by0 + nby > Y || bz0 + nbz > Z) {
            a->error = 2;
            return;
        }
    }
    nblk = (int64_t)nbx * nby * nbz;
    for (blk = tid; blk < nblk; blk += 64) {
        int z = bz0 + (int)(blk % nbz);
        int64_t rem = blk / nbz;
        int y = by0 + (int)(rem % nby);
        int x = bx0 + (int)(rem / nby);
        int64_t base = ((int64_t)((x * Y + y) * Z + z)) * Ht;
        const char *in_b = (const char *)in;
        char *out_b = (char *)out;
        int pi, slot, t2;
        if (qsw_dma_rows_get(C, in_b + base * elem, HS, 72, Ht, elem) != 0) {
            a->error = 1;
            return;
        }
        for (slot = 0; slot < 144 * Ht; ++slot) {
            A[slot].re = 0;
            A[slot].im = 0;
        }
        for (pi = 0; pi < 6; ++pi) {
            int mu = pairs[pi][0];
            int nu = pairs[pi][1];
            int lk_slot[16], lk_dir[16], lk_adj[16];
            int kx[12], ky[12], kz[12], kp[12], kd[12];
            int nkeys = 0;
            int q, ti, j, k, r, c, so, si, co, ci;
            QswCloverSite rep0;
            rep0.x = x; rep0.y = y; rep0.z = z;
            rep0.t2 = 0; rep0.p = outp;
            for (q = 0; q < 16; ++q) {
                QswCloverSite st = rep0;
                int found = -1;
                clog_lookup_steps(&st, q, mu, nu, X, Y, Z, Ht);
                lk_dir[q] = clog_lookup_dir(q, mu, nu);
                lk_adj[q] = clog_lookup_adj(q);
                if (st.x == x && st.y == y && st.z == z) {
                    lk_slot[q] = -1;
                    continue;
                }
                for (k = 0; k < nkeys; ++k) {
                    if (kx[k] == st.x && ky[k] == st.y &&
                        kz[k] == st.z && kp[k] == st.p &&
                        kd[k] == lk_dir[q]) {
                        found = k;
                        break;
                    }
                }
                if (found < 0) {
                    if (nkeys >= 12) {
                        a->error = 2;
                        return;
                    }
                    found = nkeys;
                    kx[k] = st.x; ky[k] = st.y; kz[k] = st.z;
                    kp[k] = st.p; kd[k] = lk_dir[q];
                    if (stout_ldm_fetch(W + (int64_t)found * MAT,
                                        a->gauge, HS, Y, Z, Ht,
                                        st.x, st.y, st.z, st.p,
                                        lk_dir[q], elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    ++nkeys;
                }
                lk_slot[q] = found;
            }
            for (j = 0; j < 9 * Ht; ++j) {
                Fbuf[j].re = 0;
                Fbuf[j].im = 0;
            }
            for (ti = 0; ti < 4; ++ti) {
                QswCloverSite org;
                org.x = x; org.y = y; org.z = z;
                org.p = outp;
                for (t2 = 0; t2 < Ht; ++t2) {
                    qsw_acc u[4][9], prod[9], tmp[9], adjm[9];
                    org.t2 = t2;
                    for (k = 0; k < 4; ++k) {
                        int kind = ti * 4 + k;
                        QswCloverSite st = org;
                        const CLOVER_LDM_T *m;
                        clog_lookup_steps(&st, kind, mu, nu, X, Y, Z, Ht);
                        if (lk_slot[kind] < 0) {
                            m = C + (int64_t)(st.p * 36 + lk_dir[kind]) * Ht;
                            for (j = 0; j < 9; ++j) {
                                u[k][j] = CLOVER_LDM_GET(
                                    &m[(int64_t)j * 4 * Ht + st.t2]);
                            }
                        } else {
                            m = W + (int64_t)lk_slot[kind] * MAT;
                            for (j = 0; j < 9; ++j) {
                                u[k][j] = CLOVER_LDM_GET(
                                    &m[(int64_t)j * Ht + st.t2]);
                            }
                        }
                        if (lk_adj[kind]) {
                            st_adj3(u[k], adjm);
                            for (j = 0; j < 9; ++j) u[k][j] = adjm[j];
                        }
                    }
                    st_mul3(u[0], u[1], prod);
                    st_mul3(prod, u[2], tmp);
                    st_mul3(tmp, u[3], prod);
                    for (j = 0; j < 9; ++j) {
                        int64_t fi = (int64_t)j * Ht + t2;
                        qsw_acc fv = CLOVER_LDM_GET(&Fbuf[fi]);
                        CLOVER_LDM_SET(&Fbuf[fi], st_add(fv, prod[j]));
                    }
                }
            }
            for (t2 = 0; t2 < Ht; ++t2) {
                qsw_acc F[9], Fh[9];
                for (j = 0; j < 9; ++j) {
                    F[j] = CLOVER_LDM_GET(&Fbuf[(int64_t)j * Ht + t2]);
                }
                for (r = 0; r < 3; ++r) {
                    for (c = 0; c < 3; ++c) {
                        Fh[r * 3 + c] = st_sub(F[r * 3 + c],
                                               st_conj(F[c * 3 + r]));
                    }
                }
                for (so = 0; so < 4; ++so) {
                    for (si = 0; si < 4; ++si) {
                        qsw_acc sig = CLOVER_SIGMA[pi][so * 4 + si];
                        if (sig.re == 0.0 && sig.im == 0.0) continue;
                        for (co = 0; co < 3; ++co) {
                            for (ci = 0; ci < 3; ++ci) {
                                int row = so * 3 + co;
                                int col = si * 3 + ci;
                                int64_t ai =
                                    (int64_t)(row * 12 + col) * Ht + t2;
                                qsw_acc av = CLOVER_LDM_GET(&A[ai]);
                                CLOVER_LDM_SET(&A[ai],
                                    st_add(av, st_mul(sig,
                                                      Fh[co * 3 + ci])));
                            }
                        }
                    }
                }
            }
        }
        for (slot = 0; slot < 144; ++slot) {
            int row = slot / 12;
            int col = slot % 12;
            for (t2 = 0; t2 < Ht; ++t2) {
                int64_t ai = (int64_t)slot * Ht + t2;
                qsw_acc av = CLOVER_LDM_GET(&A[ai]);
                av = st_scale(av, a->factor);
                if (row == col) av = st_add(av, st_make(1.0, 0.0));
                CLOVER_LDM_SET(&A[ai], av);
            }
        }
        if (direct_out) {
            int lx = x - 1, ly = y - 1, lz = z - 1;
            int b_loc;
            int64_t out_base;
            if (lx < 0 || ly < 0 || lz < 0 ||
                lx >= outX || ly >= outY || lz >= outZ) {
                a->error = 2;
                return;
            }
            b_loc = ((lx + ly + lz) & 1) ^ outp;
            out_base = ((int64_t)(lx * outY + ly) * outZ + lz) * outHt;
            for (slot = 0; slot < 144; ++slot) {
                for (t2 = 0; t2 < outHt; ++t2) {
                    Aout[(int64_t)slot * outHt + t2] =
                        A[(int64_t)slot * Ht + t2 + b_loc];
                }
            }
            if (qsw_dma_rows_put((char *)out + out_base * elem, Aout,
                                 outHS, 144, outHt, elem) != 0) {
                a->error = 1;
                return;
            }
        } else if (qsw_dma_rows_put(out_b + base * elem, A, HS, 144, Ht,
                                     elem) != 0) {
            a->error = 1;
            return;
        }
    }
}
