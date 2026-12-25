/*
 * qsw_stout_ldm.h — internal template include for the LDM/DMA Stout kernel.
 *
 * This file is included twice from qsw_slave.c (c128 and c64) and is not a
 * standalone header.  The includer must define:
 *   STOUT_LDM_NAME : static function name to define
 *   STOUT_LDM_T    : qsw_c128 or qsw_c64
 *   STOUT_LDM_GET  : load one complex scalar (const T *) -> qsw_acc
 *   STOUT_LDM_SET  : store one complex scalar (T *, qsw_acc) -> void
 *
 * Per spatial site (x,y,z), the 72 component rows (2 parities * 9 matrix
 * entries * 4 directions) of the compact gauge field [2,3,3,4,X,Y,Z,T/2] are
 * gathered over all t2 into LDM in one strided DMA.  Output direction mu is
 * then computed with a private staple buffer S and a small neighbor-matrix
 * workspace W; each spatial-neighbor link matrix is fetched as 9 rows of Ht
 * complex values with CRTS strided DMA and reused for both parities.
 *
 * LDM layout (in STOUT_LDM_T elements; each row holds Ht t2 values):
 *   C : 72 rows  center gauge for (x,y,z), component-major
 *   S : 18 rows  staple / updated output for one direction and both parities
 *   W : up to 54 rows  neighbor matrices (up to six 9-row matrices)
 * The 144-row footprint fits the 96 KiB pool for c128 Ht <= 42 and c64
 * Ht <= 85; larger Ht (or multi-rank) falls back to the direct kernel.
 */
static void STOUT_LDM_NAME(QswStoutArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1];
    const int Z = a->dims[2], Tdim = a->dims[3];
    const int Ht = Tdim / 2;
    const int64_t HS = a->half_sites;
    const int ignored = a->dir_ignore;
    const int quda = a->quda_staple;
    const double rho = a->rho;
    const int elem = (int)sizeof(STOUT_LDM_T);
    const int64_t MAT = (int64_t)9 * Ht;
    const STOUT_LDM_T *in = (const STOUT_LDM_T *)a->in;
    STOUT_LDM_T *out = (STOUT_LDM_T *)a->out;
    STOUT_LDM_T *C = (STOUT_LDM_T *)qsw_ldm_pool;
    STOUT_LDM_T *S = C + (int64_t)72 * Ht;
    STOUT_LDM_T *W = S + (int64_t)18 * Ht;
    int bx0 = 0, by0 = 0, bz0 = 0;
    int nbx = X, nby = Y, nbz = Z;
    int64_t nblk;
    int64_t blk;
    if (Ht <= 0) {
        a->error = 2;
        return;
    }
    if ((int64_t)144 * Ht * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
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
        int mu;
        if (qsw_dma_rows_get(C, in_b + base * elem, HS, 72, Ht, elem) != 0) {
            a->error = 1;
            return;
        }
        for (mu = 0; mu < 4; ++mu) {
            int nu, p, t2, j, q;
            STOUT_LDM_T *out_p;
            if (mu == ignored) {
                /* The ignored direction is preserved bit for bit. */
                for (p = 0; p < 2; ++p) {
                    for (j = 0; j < 9; ++j) {
                        const STOUT_LDM_T *src =
                            C + (int64_t)(p * 36 + j * 4 + mu) * Ht;
                        STOUT_LDM_T *dst = S + (int64_t)(p * 9 + j) * Ht;
                        for (t2 = 0; t2 < Ht; ++t2) dst[t2] = src[t2];
                    }
                    out_p = S + (int64_t)p * 9 * Ht;
                    if (qsw_dma_rows_put(
                            out_b + ((int64_t)(p * 36 + mu) * HS + base) * elem,
                            out_p, 4 * HS, 9, Ht, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                }
                continue;
            }
            for (j = 0; j < 18 * Ht; ++j) {
                S[j].re = 0;
                S[j].im = 0;
            }
            for (nu = 0; nu < 4; ++nu) {
                int nuspat, muspat;
                if (nu == mu || nu == ignored) continue;
                nuspat = (nu < 3);
                muspat = (mu < 3);

                /* ---------------- forward staple ---------------- */
                {
                    STOUT_LDM_T *bmat[2];
                    STOUT_LDM_T *cmat[2];
                    int bx = x, by = y, bz = z;
                    int cx = x, cy = y, cz = z;
                    int nw = 0;
                    int d1, d2, d3, d4, d5;
                    bmat[0] = 0; bmat[1] = 0;
                    cmat[0] = 0; cmat[1] = 0;
                    if (nuspat) {
                        st_neighbour(x, y, z, 0, 0, nu, +1, X, Y, Z, Ht,
                                     &bx, &by, &bz, &d1, &d2);
                        for (q = 0; q < 2; ++q) {
                            bmat[q] = W + (int64_t)(nw++) * MAT;
                            if (stout_ldm_fetch(bmat[q], a->in, HS, Y, Z, Ht,
                                                bx, by, bz, q, mu, elem) != 0) {
                                a->error = 1;
                                return;
                            }
                        }
                    }
                    if (muspat) {
                        st_neighbour(x, y, z, 0, 0, mu, +1, X, Y, Z, Ht,
                                     &cx, &cy, &cz, &d3, &d4);
                        for (q = 0; q < 2; ++q) {
                            cmat[q] = W + (int64_t)(nw++) * MAT;
                            if (stout_ldm_fetch(cmat[q], a->in, HS, Y, Z, Ht,
                                                cx, cy, cz, q, nu, elem) != 0) {
                                a->error = 1;
                                return;
                            }
                        }
                    }
                    (void)d5;
                    for (p = 0; p < 2; ++p) {
                        const STOUT_LDM_T *Aptr =
                            C + (int64_t)(p * 36 + nu) * Ht;
                        const int64_t Astr = 4 * Ht;
                        for (t2 = 0; t2 < Ht; ++t2) {
                            qsw_acc A[9], B[9], Cm[9], Cadj[9];
                            qsw_acc prod[9], total[9];
                            const STOUT_LDM_T *Bptr;
                            const STOUT_LDM_T *Cptr;
                            int64_t Bstr, Cstr;
                            int Bt, Ct;
                            if (nuspat) {
                                Bptr = bmat[1 - p];
                                Bstr = Ht;
                                Bt = t2;
                            } else {
                                int nbx, nby, nbz, nt2, np;
                                st_neighbour(x, y, z, t2, p, nu, +1,
                                             X, Y, Z, Ht, &nbx, &nby, &nbz,
                                             &nt2, &np);
                                Bptr = C + (int64_t)(np * 36 + mu) * Ht;
                                Bstr = 4 * Ht;
                                Bt = nt2;
                            }
                            if (muspat) {
                                Cptr = cmat[1 - p];
                                Cstr = Ht;
                                Ct = t2;
                            } else {
                                int ncx, ncy, ncz, nt2, np;
                                st_neighbour(x, y, z, t2, p, mu, +1,
                                             X, Y, Z, Ht, &ncx, &ncy, &ncz,
                                             &nt2, &np);
                                Cptr = C + (int64_t)(np * 36 + nu) * Ht;
                                Cstr = 4 * Ht;
                                Ct = nt2;
                            }
                            for (j = 0; j < 9; ++j) {
                                A[j] = STOUT_LDM_GET(&Aptr[(int64_t)j * Astr + t2]);
                                B[j] = STOUT_LDM_GET(&Bptr[(int64_t)j * Bstr + Bt]);
                                Cm[j] = STOUT_LDM_GET(&Cptr[(int64_t)j * Cstr + Ct]);
                            }
                            if (quda) st_adj3(Cm, Cadj);
                            else st_conj3(Cm, Cadj);
                            st_mul3(A, B, prod);
                            st_mul3(prod, Cadj, total);
                            for (j = 0; j < 9; ++j) {
                                int64_t si = (int64_t)(p * 9 + j) * Ht + t2;
                                qsw_acc sv = STOUT_LDM_GET(&S[si]);
                                STOUT_LDM_SET(&S[si], st_add(sv, total[j]));
                            }
                        }
                    }
                }

                /* ---------------- backward staple ---------------- */
                {
                    STOUT_LDM_T *amat[2];
                    STOUT_LDM_T *bmat[2];
                    STOUT_LDM_T *dmat[2];
                    STOUT_LDM_T *cmat[2];
                    int a1x = x, a1y = y, a1z = z;
                    int dx = x, dy = y, dz = z;
                    int cx = x, cy = y, cz = z;
                    int nw = 0;
                    int d1, d2;
                    amat[0] = 0; amat[1] = 0;
                    bmat[0] = 0; bmat[1] = 0;
                    dmat[0] = 0; dmat[1] = 0;
                    cmat[0] = 0; cmat[1] = 0;
                    if (nuspat) {
                        st_neighbour(x, y, z, 0, 0, nu, -1, X, Y, Z, Ht,
                                     &a1x, &a1y, &a1z, &d1, &d2);
                        for (q = 0; q < 2; ++q) {
                            amat[q] = W + (int64_t)(nw++) * MAT;
                            if (stout_ldm_fetch(amat[q], a->in, HS, Y, Z, Ht,
                                                a1x, a1y, a1z, q, nu, elem) != 0) {
                                a->error = 1;
                                return;
                            }
                        }
                        for (q = 0; q < 2; ++q) {
                            bmat[q] = W + (int64_t)(nw++) * MAT;
                            if (stout_ldm_fetch(bmat[q], a->in, HS, Y, Z, Ht,
                                                a1x, a1y, a1z, q, mu, elem) != 0) {
                                a->error = 1;
                                return;
                            }
                        }
                    }
                    if (muspat) {
                        if (nuspat) {
                            st_neighbour(a1x, a1y, a1z, 0, 0, mu, +1,
                                         X, Y, Z, Ht, &dx, &dy, &dz, &d1, &d2);
                            for (q = 0; q < 2; ++q) {
                                dmat[q] = W + (int64_t)(nw++) * MAT;
                                if (stout_ldm_fetch(dmat[q], a->in, HS,
                                                    Y, Z, Ht, dx, dy, dz,
                                                    q, nu, elem) != 0) {
                                    a->error = 1;
                                    return;
                                }
                            }
                        } else {
                            st_neighbour(x, y, z, 0, 0, mu, +1, X, Y, Z, Ht,
                                         &cx, &cy, &cz, &d1, &d2);
                            for (q = 0; q < 2; ++q) {
                                cmat[q] = W + (int64_t)(nw++) * MAT;
                                if (stout_ldm_fetch(cmat[q], a->in, HS,
                                                    Y, Z, Ht, cx, cy, cz,
                                                    q, nu, elem) != 0) {
                                    a->error = 1;
                                    return;
                                }
                            }
                        }
                    }
                    for (p = 0; p < 2; ++p) {
                        for (t2 = 0; t2 < Ht; ++t2) {
                            qsw_acc A[9], B[9], Cm[9], Afirst[9];
                            qsw_acc prod[9], total[9];
                            const STOUT_LDM_T *Aptr;
                            const STOUT_LDM_T *Bptr;
                            const STOUT_LDM_T *Cptr;
                            int64_t Astr, Bstr, Cstr;
                            int At, Bt, Ct;
                            int x1, y1, z1, t1, np1;
                            int x2, y2, z2, t2f, np2;
                            st_neighbour(x, y, z, t2, p, nu, -1, X, Y, Z, Ht,
                                         &x1, &y1, &z1, &t1, &np1);
                            if (nuspat) {
                                Aptr = amat[np1];
                                Bptr = bmat[np1];
                                Astr = Ht;
                                Bstr = Ht;
                            } else {
                                Aptr = C + (int64_t)(np1 * 36 + nu) * Ht;
                                Bptr = C + (int64_t)(np1 * 36 + mu) * Ht;
                                Astr = 4 * Ht;
                                Bstr = 4 * Ht;
                            }
                            At = t1;
                            Bt = t1;
                            st_neighbour(x1, y1, z1, t1, np1, mu, +1,
                                         X, Y, Z, Ht, &x2, &y2, &z2, &t2f, &np2);
                            if (nuspat) {
                                Cptr = muspat ? dmat[np2] : amat[np2];
                                Cstr = Ht;
                            } else {
                                Cptr = cmat[np2];
                                Cstr = Ht;
                            }
                            Ct = t2f;
                            for (j = 0; j < 9; ++j) {
                                A[j] = STOUT_LDM_GET(&Aptr[(int64_t)j * Astr + At]);
                                B[j] = STOUT_LDM_GET(&Bptr[(int64_t)j * Bstr + Bt]);
                                Cm[j] = STOUT_LDM_GET(&Cptr[(int64_t)j * Cstr + Ct]);
                            }
                            if (quda) st_adj3(A, Afirst);
                            else st_conj3(A, Afirst);
                            st_mul3(Afirst, B, prod);
                            st_mul3(prod, Cm, total);
                            for (j = 0; j < 9; ++j) {
                                int64_t si = (int64_t)(p * 9 + j) * Ht + t2;
                                qsw_acc sv = STOUT_LDM_GET(&S[si]);
                                STOUT_LDM_SET(&S[si], st_add(sv, total[j]));
                            }
                        }
                    }
                }
            }

            /* Project and exponentiate in place: S becomes the updated link
             * rows for direction mu and is written back with two DMA puts. */
            for (p = 0; p < 2; ++p) {
                const STOUT_LDM_T *link_base =
                    C + (int64_t)(p * 36 + mu) * Ht;
                const int64_t link_str = 4 * Ht;
                for (t2 = 0; t2 < Ht; ++t2) {
                    qsw_acc link[9], staple[9];
                    qsw_acc rotated[9], qmat[9], expo[9], upd[9];
                    qsw_acc trace, third_trace;
                    int r, c, inner;
                    for (j = 0; j < 9; ++j) {
                        link[j] = STOUT_LDM_GET(
                            &link_base[(int64_t)j * link_str + t2]);
                        staple[j] = STOUT_LDM_GET(
                            &S[(int64_t)(p * 9 + j) * Ht + t2]);
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            qsw_acc sum = st_make(0.0, 0.0);
                            for (inner = 0; inner < 3; ++inner) {
                                sum = st_add(sum,
                                    st_mul(staple[r * 3 + inner],
                                           st_conj(link[c * 3 + inner])));
                            }
                            rotated[r * 3 + c] = st_scale(sum, rho);
                        }
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            qsw_acc diff = st_sub(
                                st_conj(rotated[c * 3 + r]),
                                rotated[r * 3 + c]);
                            qmat[r * 3 + c] =
                                st_make(-0.5 * diff.im, 0.5 * diff.re);
                        }
                    }
                    trace = st_add(st_add(qmat[0], qmat[4]), qmat[8]);
                    third_trace = st_scale(trace, 1.0 / 3.0);
                    for (r = 0; r < 3; ++r) {
                        qmat[r * 3 + r] =
                            st_sub(qmat[r * 3 + r], third_trace);
                    }
                    st_su3_exponential(qmat, expo);
                    st_mul3(expo, link, upd);
                    for (j = 0; j < 9; ++j) {
                        STOUT_LDM_SET(&S[(int64_t)(p * 9 + j) * Ht + t2],
                                      upd[j]);
                    }
                }
                out_p = S + (int64_t)p * 9 * Ht;
                if (qsw_dma_rows_put(
                        out_b + ((int64_t)(p * 36 + mu) * HS + base) * elem,
                        out_p, 4 * HS, 9, Ht, elem) != 0) {
                    a->error = 1;
                    return;
                }
            }
        }
    }
}
