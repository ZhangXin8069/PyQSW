/*
 * qsw_mg_coarse_wide_ldm.h — LDM/DMA kernel template for the 33-point
 * multigrid coarse Dslash (sitting + 8 nearest + 24 diagonal hops).
 *
 * Layouts (all T-contiguous):
 *   fermion  [E][X,Y,Z,T]
 *   sitting  [E_out][E_in][X,Y,Z,T]
 *   hop_nn   [2][4][E_out][E_in][X,Y,Z,T]      pm=0 fwd (+e_d), pm=1 bwd (-e_d)
 *   hop_diag [2][2][6][E_out][E_in][X,Y,Z,T]   (s1i,s2i,pair), pair as PAIRS
 * Convention (matches upstream torch/C++): out[j,c] = sum_e sit[j,e,c] in[e,c]
 *   + hop_nn[0,d,j,e,c] in[e,c+e_d] + hop_nn[1,d,j,e,c] in[e,c-e_d]
 *   + hop_diag[s1i,s2i,pair,j,e,c] in[e,c+s1 e_d1+s2 e_d2], s1i=0(+1)/1(-1).
 *
 * Primary path streams whole z-lines per slave core: the 9 (x+-1,y+-1) line
 * windows (E*Z*T elements each) stay resident in LDM, and every stencil
 * coefficient block is fetched for all Z sites in ONE strided DMA row call
 * (E rows of Z*T contiguous elements) instead of E*T elements per spatial
 * site.  This cuts DMA calls by ~12x and removes the per-call latency
 * bottleneck (L24 E=8 wide dslash previously ~80ms of small strided DMAs).
 * LDM requirement: (10*E + 1)*Z*T*sizeof(T) + 2*Z*T*sizeof(double) + 64.
 * When that does not fit the 225 KiB hardware-max pool, fall back to the
 * per-site block kernel (cap (29*E+1)*T*sizeof(T) <= pool).
 *
 * Measured SW note (L24 E=8): reducing DMA call count ~12x via line streaming
 * only cut the wide dslash from ~77ms to ~74ms because the inner 33-point
 * matvec promoted every c64 element to scalar double (qsw_acc) on the slave.
 * The dominant next optimization is native MGW_T/SIMD arithmetic (float for
 * c64) rather than further DMA-call reduction; see task book 4.E M4/M8.
 */
static int MGW_ACC_NAME(MGW_T *outrow, MGW_T *mat, const MGW_T *vec,
                        const void *mat_base, int64_t vol, int E, int T,
                        int elem, int64_t mat_start, int time_shift)
{
    int t, e;
    if (qsw_dma_rows_get(mat, (const char *)mat_base + mat_start * elem,
                         vol, E, T, elem) != 0) return 1;
    for (t = 0; t < T; ++t) {
        int ts = t;
        qsw_acc sum = MGW_GET(&outrow[t]);
        if (time_shift != 0) {
            ts = t + time_shift;
            while (ts < 0) ts += T;
            while (ts >= T) ts -= T;
        }
        for (e = 0; e < E; ++e) {
            qsw_acc mv = MGW_GET(&mat[(int64_t)e * T + t]);
            qsw_acc iv = MGW_GET(&vec[(int64_t)e * T + ts]);
            sum = st_add(sum, st_mul(mv, iv));
        }
        MGW_SET(&outrow[t], sum);
    }
    return 0;
}

static void MGW_NAME(QswMgCoarseWideArgs *a, int tid)
{
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int64_t vol = (int64_t)X * Y * Z * T;
    const int elem = (int)sizeof(MGW_T);
    const char *in_b = (const char *)a->in;
    const char *sit_b = (const char *)a->sitting;
    const char *nn_b = (const char *)a->hop_nn;
    const char *dg_b = (const char *)a->hop_diag;
    char *out_b = (char *)a->out;
    int64_t zt, line_elems, line_bytes;
    if (E <= 0 || T <= 0) {
        a->error = 2;
        return;
    }
    zt = (int64_t)Z * T;
    line_elems = (int64_t)E * zt;
    if ((uint64_t)line_elems > (uint64_t)SIZE_MAX / (uint64_t)elem / 11u) {
        a->error = 2;
        return;
    }
    line_bytes = (int64_t)(10 * E + 1) * zt * elem +
                 (int64_t)2 * zt * (int64_t)sizeof(double) + 128;
    if (line_bytes <= (int64_t)QSW_LDM_POOL_BYTES) {
        MGW_T *nbuf = (MGW_T *)qsw_ldm_pool;
        MGW_T *mbuf = nbuf + 9 * line_elems;
        MGW_T *obuf = mbuf + line_elems;
        double *acc = (double *)(((uintptr_t)(obuf + zt) + 7u) & ~(uintptr_t)7u);
        int64_t nlines = (int64_t)X * Y;
        int64_t line;
        for (line = tid; line < nlines; line += 64) {
            int x = (int)(line / Y);
            int y = (int)(line - (int64_t)x * Y);
            int64_t base = line * zt;
            int dx, dy, eo, slot, e, z, t;
            for (dx = -1; dx <= 1; ++dx) {
                int nx = (x + dx + X) % X;
                for (dy = -1; dy <= 1; ++dy) {
                    int ny = (y + dy + Y) % Y;
                    int bi = (dx + 1) * 3 + (dy + 1);
                    int64_t nbase = (int64_t)(nx * Y + ny) * zt;
                    if (qsw_dma_rows_get(nbuf + (int64_t)bi * line_elems,
                                         in_b + nbase * elem, vol, E,
                                         (int)zt, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                }
            }
            for (eo = 0; eo < E; ++eo) {
                double *ap0 = acc;
                int64_t nacc = 2 * zt;
                int64_t ai;
                for (ai = 0; ai < nacc; ++ai) ap0[ai] = 0.0;
                for (slot = 0; slot < 33; ++slot) {
                    const char *mbase;
                    int ox = 0, oy = 0, oz = 0, dt = 0;
                    int bi;
                    int64_t moff;
                    if (slot == 0) {
                        mbase = sit_b;
                        moff = ((int64_t)eo * E) * vol;
                    } else if (slot <= 8) {
                        int idx = slot - 1;
                        int pm = idx / 4;
                        int d = idx % 4;
                        int sg = (pm == 0) ? 1 : -1;
                        int nx = x, ny = y, nz = z, td = 0;
                        mgw_shift_coords(d, sg, X, Y, Z,
                                         &nx, &ny, &nz, &td);
                        if (d == 0) ox = sg;
                        else if (d == 1) oy = sg;
                        else if (d == 2) oz = sg;
                        else dt = sg;
                        mbase = nn_b;
                        moff = ((((int64_t)(pm * 4 + d) * E + eo) * E) * vol);
                    } else {
                        static const int pairs[6][2] = {
                            {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
                        };
                        int dslot = slot - 9;
                        int pi = dslot / 4;
                        int rem = dslot % 4;
                        int s1i = rem / 2;
                        int s2i = rem % 2;
                        int s1 = (s1i == 0) ? 1 : -1;
                        int s2 = (s2i == 0) ? 1 : -1;
                        int nx = x, ny = y, nz = z, td = 0;
                        int d1 = pairs[pi][0], d2 = pairs[pi][1];
                        mgw_shift_coords(d1, s1, X, Y, Z,
                                         &nx, &ny, &nz, &td);
                        mgw_shift_coords(d2, s2, X, Y, Z,
                                         &nx, &ny, &nz, &td);
                        if (d1 == 0) ox += s1;
                        else if (d1 == 1) oy += s1;
                        else if (d1 == 2) oz += s1;
                        if (d2 == 0) ox += s2;
                        else if (d2 == 1) oy += s2;
                        else if (d2 == 2) oz += s2;
                        dt = td;
                        mbase = dg_b;
                        moff = ((((int64_t)(s1i * 2 + s2i) * 6 + pi) * E +
                                 eo) * E) * vol;
                    }
                    if (slot >= 9 && a->diag_zero) continue;
                    if (ox < -1 || ox > 1 || oy < -1 || oy > 1) {
                        a->error = 2;
                        return;
                    }
                    bi = (ox + 1) * 3 + (oy + 1);
                    if (qsw_dma_rows_get(mbuf,
                                         mbase + (moff + base) * elem,
                                         vol, E, (int)zt, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    {
                        const MGW_T *nb = nbuf + (int64_t)bi * line_elems;
                        for (e = 0; e < E; ++e) {
                            const MGW_T *mr = mbuf + (int64_t)e * zt;
                            const MGW_T *nr0 = nb + (int64_t)e * zt;
                            for (z = 0; z < Z; ++z) {
                                int sz = z + oz;
                                double *arow = acc + 2 * (int64_t)z * T;
                                if (sz < 0) sz += Z;
                                if (sz >= Z) sz -= Z;
                                {
                                    const MGW_T *nr = nr0 + (int64_t)sz * T;
                                    const MGW_T *mrow = mr + (int64_t)z * T;
                                    int ts = dt;
                                    if (ts < 0) ts += T;
                                    if (ts >= T) ts -= T;
                                    for (t = 0; t < T; ++t) {
                                        int st = t + ts;
                                        qsw_acc mv, sv;
                                        if (st >= T) st -= T;
                                        mv = MGW_GET(&mrow[t]);
                                        sv = MGW_GET(&nr[st]);
                                        arow[2 * t] += mv.re * sv.re -
                                                       mv.im * sv.im;
                                        arow[2 * t + 1] += mv.re * sv.im +
                                                           mv.im * sv.re;
                                    }
                                }
                            }
                        }
                    }
                }
                {
                    int64_t k;
                    for (k = 0; k < zt; ++k)
                        MGW_SET(&obuf[k], st_make(acc[2 * k], acc[2 * k + 1]));
                    if (qsw_dma_rows_put(out_b + ((int64_t)eo * vol + base) * elem,
                                         obuf, zt, 1, (int)zt, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                }
            }
        }
        return;
    }
    {
    MGW_T *center = (MGW_T *)qsw_ldm_pool;
    MGW_T *mat = center + (int64_t)E * T;
    MGW_T *outrow = mat + (int64_t)E * T;
    MGW_T *cache = outrow + T;
    int64_t nblk = (int64_t)X * Y * Z;
    int64_t blk;
    if (E <= 0 || T <= 0) {
        a->error = 2;
        return;
    }
    /* center + matrix + outrow + 27 spatial neighbour blocks */
    if ((int64_t)(29 * E + 1) * T * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    for (blk = tid; blk < nblk; blk += 64) {
        int z = (int)(blk % Z);
        int64_t rem = blk / Z;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int64_t base = ((int64_t)((x * Y + y) * Z + z)) * T;
        int eo, d, pm, pi, s1i, s2i, t, dx, dy, dz;
        if (qsw_dma_rows_get(center, in_b + base * elem,
                             vol, E, T, elem) != 0) {
            a->error = 1;
            return;
        }
        /* Preload the 26 spatial neighbour blocks once per block (the
         * centre vector covers offset (0,0,0)).  Reusing them across E_out
         * avoids E redundant strided neighbour DMA fetches per stencil slot. */
        for (dx = -1; dx <= 1; ++dx) {
            int nx = (x + dx + X) % X;
            for (dy = -1; dy <= 1; ++dy) {
                int ny = (y + dy + Y) % Y;
                for (dz = -1; dz <= 1; ++dz) {
                    int nz = (z + dz + Z) % Z;
                    int cidx = (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1);
                    int64_t nbase = ((int64_t)((nx * Y + ny) * Z + nz)) * T;
                    if (dx == 0 && dy == 0 && dz == 0) continue;
                    if (qsw_dma_rows_get(cache + (int64_t)cidx * E * T,
                                         in_b + nbase * elem,
                                         vol, E, T, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                }
            }
        }
        for (eo = 0; eo < E; ++eo) {
            for (t = 0; t < T; ++t) {
                outrow[t].re = 0;
                outrow[t].im = 0;
            }
            /* onsite */
            if (MGW_ACC_NAME(outrow, mat, center, sit_b, vol, E, T, elem,
                             ((int64_t)eo * E * vol + base), 0) != 0) {
                a->error = 1; return;
            }
            /* nearest neighbours */
            for (d = 0; d < 4; ++d) {
                for (pm = 0; pm < 2; ++pm) {
                    int sign = (pm == 0) ? +1 : -1;
                    int nx = x, ny = y, nz = z, dt = 0;
                    int ox = 0, oy = 0, oz = 0;
                    int64_t mstart;
                    const MGW_T *vec;
                    mgw_shift_coords(d, sign, X, Y, Z, &nx, &ny, &nz, &dt);
                    if (d == 0) ox = sign;
                    else if (d == 1) oy = sign;
                    else if (d == 2) oz = sign;
                    mstart = ((((int64_t)(pm * 4 + d) * E + eo) * E) * vol)
                             + base;
                    if (ox == 0 && oy == 0 && oz == 0) {
                        vec = center;
                    } else {
                        int cidx = (ox + 1) * 9 + (oy + 1) * 3 + (oz + 1);
                        vec = cache + (int64_t)cidx * E * T;
                    }
                    if (MGW_ACC_NAME(outrow, mat, vec, nn_b, vol, E, T,
                                     elem, mstart, dt) != 0) {
                        a->error = 1; return;
                    }
                }
            }
            /* diagonal 9..32 */
            if (!a->diag_zero) {
                static const int pairs[6][2] = {
                    {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}
                };
                for (pi = 0; pi < 6; ++pi) {
                    for (s1i = 0; s1i < 2; ++s1i) {
                        int s1 = (s1i == 0) ? +1 : -1;
                        for (s2i = 0; s2i < 2; ++s2i) {
                            int s2 = (s2i == 0) ? +1 : -1;
                            int nx = x, ny = y, nz = z, dt = 0;
                            int ox = 0, oy = 0, oz = 0;
                            int64_t mstart;
                            const MGW_T *vec;
                            int d1 = pairs[pi][0], d2 = pairs[pi][1];
                            mgw_shift_coords(d1, s1, X, Y, Z,
                                             &nx, &ny, &nz, &dt);
                            mgw_shift_coords(d2, s2, X, Y, Z,
                                             &nx, &ny, &nz, &dt);
                            if (d1 == 0) ox += s1;
                            else if (d1 == 1) oy += s1;
                            else if (d1 == 2) oz += s1;
                            if (d2 == 0) ox += s2;
                            else if (d2 == 1) oy += s2;
                            else if (d2 == 2) oz += s2;
                            mstart = (((((int64_t)(s1i * 2 + s2i) * 6 + pi) *
                                        E + eo) * E) * vol) + base;
                            if (ox == 0 && oy == 0 && oz == 0) {
                                vec = center;
                            } else {
                                int cidx = (ox + 1) * 9 + (oy + 1) * 3 + (oz + 1);
                                vec = cache + (int64_t)cidx * E * T;
                            }
                            if (MGW_ACC_NAME(outrow, mat, vec, dg_b, vol, E,
                                             T, elem, mstart, dt) != 0) {
                                a->error = 1; return;
                            }
                        }
                    }
                }
            }
            if (qsw_dma_rows_put(out_b + ((int64_t)eo * vol + base) * elem,
                                 outrow, T, 1, T, elem) != 0) {
                a->error = 1; return;
            }
        }
    }
    }
}
