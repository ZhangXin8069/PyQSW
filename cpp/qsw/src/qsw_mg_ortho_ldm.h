/*
 * qsw_mg_ortho_ldm.h — local template include for MG block-local CGS2
 * orthonormalization (applyMultigridLocalOrthogonalizeQsw).
 *
 * Included twice from qsw_slave.c (c128/c64); includer defines
 * MGORTHO_NAME, MGORTHO_T, MGORTHO_GET, MGORTHO_SET.
 *
 * Input/output memory layout is the plain `[E][e][Xf][Yf][Zf][Tf]` order
 * shared by the blocked `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]` view (see upstream
 * CUDA note: the two flattenings coincide).  For each coarse site the E
 * columns restricted to that block (length local_dim = e*bx*by*bz*bt) are
 * orthonormalized by two-pass Modified Gram-Schmidt (CGS2) and written back
 * to the same positions.
 *
 * LDM requirement: one column local_dim*sizeof(T) <= QSW_LDM_POOL_BYTES.
 * Matches CUDA multigrid_local_orthogonalize_cgs2, which stages only one
 * column in shared memory and reads previously orthonormalized columns from
 * the global output buffer; this allows large E with 4^4 blocks (e.g. E=20,
 * local_dim=3072: c64 24 KiB, c128 48 KiB) that would not fit all E columns
 * in LDM.
 */
static void MGORTHO_NAME(QswMgOrthoArgs *a, int tid)
{
    const int E = a->E, e = a->e;
    const int Xf = a->Xf, Yf = a->Yf, Zf = a->Zf, Tf = a->Tf;
    const int Xc = a->Xc, Yc = a->Yc, Zc = a->Zc, Tc = a->Tc;
    const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
    const int blockvol = bx * by * bz * bt;
    const int K = e * blockvol;
    const int elem = (int)sizeof(MGORTHO_T);
    const int64_t sites = (int64_t)Xf * Yf * Zf * Tf;
    const int64_t col_stride = (int64_t)e * sites;
    const int64_t sx = (int64_t)Yf * Zf * Tf;
    const int64_t sy = (int64_t)Zf * Tf;
    const int64_t sz = Tf;
    const int64_t nblk = (int64_t)Xc * Yc * Zc * Tc;
    const MGORTHO_T *in = (const MGORTHO_T *)a->flat_in;
    MGORTHO_T *out = (MGORTHO_T *)a->blocked_out;
    MGORTHO_T *W = (MGORTHO_T *)qsw_ldm_pool;
    const double eps = (elem == 16) ? DBL_EPSILON : (double)FLT_EPSILON;
    const double threshold = eps * (double)(K > E ? K : E);
    int64_t blk;
    if (K <= 0 || E <= 0) {
        a->error = 2;
        return;
    }
    if ((int64_t)K * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    for (blk = tid; blk < nblk; blk += 64) {
        int tc = (int)(blk % Tc);
        int64_t rem = blk / Tc;
        int zc = (int)(rem % Zc);
        rem /= Zc;
        int yc = (int)(rem % Yc);
        int xc = (int)(rem / Yc);
        int64_t base = (int64_t)xc * bx * sx + (int64_t)yc * by * sy +
                       (int64_t)zc * bz * sz + (int64_t)tc * bt;
        int col, pass, comp, dx, dy, dz, dt, loc;
        for (col = 0; col < E; ++col) {
            /* gather column restricted to this coarse block into LDM W */
            for (comp = 0; comp < e; ++comp) {
                int64_t coff = (int64_t)col * col_stride +
                               (int64_t)comp * sites + base;
                for (dx = 0; dx < bx; ++dx) {
                    for (dy = 0; dy < by; ++dy) {
                        for (dz = 0; dz < bz; ++dz) {
                            for (dt = 0; dt < bt; ++dt) {
                                loc = comp * blockvol +
                                      (((dx * by + dy) * bz + dz) * bt + dt);
                                W[loc] = in[coff + dx * sx + dy * sy +
                                            dz * sz + dt];
                            }
                        }
                    }
                }
            }
            /* two-pass Modified Gram-Schmidt against previous output columns */
            for (pass = 0; pass < 2; ++pass) {
                int prev;
                for (prev = 0; prev < col; ++prev) {
                    qsw_acc dot = st_make(0.0, 0.0);
                    qsw_acc coeff;
                    for (comp = 0; comp < e; ++comp) {
                        int64_t poff = (int64_t)prev * col_stride +
                                       (int64_t)comp * sites + base;
                        for (dx = 0; dx < bx; ++dx) {
                            for (dy = 0; dy < by; ++dy) {
                                for (dz = 0; dz < bz; ++dz) {
                                    for (dt = 0; dt < bt; ++dt) {
                                        qsw_acc qv, wv;
                                        loc = comp * blockvol +
                                            (((dx * by + dy) * bz + dz) * bt + dt);
                                        qv = MGORTHO_GET(
                                            &out[poff + dx * sx + dy * sy +
                                                 dz * sz + dt]);
                                        wv = MGORTHO_GET(&W[loc]);
                                        dot = st_add(dot, st_mul(st_conj(qv), wv));
                                    }
                                }
                            }
                        }
                    }
                    coeff = dot;
                    for (comp = 0; comp < e; ++comp) {
                        int64_t poff = (int64_t)prev * col_stride +
                                       (int64_t)comp * sites + base;
                        for (dx = 0; dx < bx; ++dx) {
                            for (dy = 0; dy < by; ++dy) {
                                for (dz = 0; dz < bz; ++dz) {
                                    for (dt = 0; dt < bt; ++dt) {
                                        qsw_acc qv, wv;
                                        loc = comp * blockvol +
                                            (((dx * by + dy) * bz + dz) * bt + dt);
                                        qv = MGORTHO_GET(
                                            &out[poff + dx * sx + dy * sy +
                                                 dz * sz + dt]);
                                        wv = MGORTHO_GET(&W[loc]);
                                        MGORTHO_SET(&W[loc],
                                                    st_sub(wv, st_mul(coeff, qv)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            {
                double norm2 = 0.0;
                double norm;
                for (loc = 0; loc < K; ++loc) {
                    qsw_acc wv = MGORTHO_GET(&W[loc]);
                    norm2 += wv.re * wv.re + wv.im * wv.im;
                }
                norm = sqrt(norm2);
                if (!isfinite(norm) || norm <= threshold) {
                    a->error = 1;
                    return;
                }
                for (comp = 0; comp < e; ++comp) {
                    int64_t coff = (int64_t)col * col_stride +
                                   (int64_t)comp * sites + base;
                    for (dx = 0; dx < bx; ++dx) {
                        for (dy = 0; dy < by; ++dy) {
                            for (dz = 0; dz < bz; ++dz) {
                                for (dt = 0; dt < bt; ++dt) {
                                    qsw_acc wv;
                                    loc = comp * blockvol +
                                        (((dx * by + dy) * bz + dz) * bt + dt);
                                    wv = MGORTHO_GET(&W[loc]);
                                    MGORTHO_SET(&out[coff + dx * sx +
                                                     dy * sy + dz * sz + dt],
                                                st_scale(wv, 1.0 / norm));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
