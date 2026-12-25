/*
 * qsw_dslash_batch_ldm.h — c64 multi-RHS phase-2 dslash (production grids
 * Gy=Gz=1, Gx>1 and/or Gt>1).  Gauge chunks are loaded/reconstructed once
 * per spatial/temporal direction and reused across all RHS in the tile;
 * output vectors for B RHS stay in LDM: (12*B + 12 + 9)*span elements.
 * Halo buffers hold consecutive RHS slices [n_rhs][12][face_sites].
 */
static void dslash_batch_p2_c64(QswDslashArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];
    const int Tdim = a->dims[3], Ht = Tdim / 2;
    const int target = a->parity, source = 1 - target;
    const int gs_f = a->dagger ? -1 : 1, gs_b = -gs_f;
    const int64_t HS = a->half_sites;
    const int elem = 8;
    const int Gx = a->grid[0], Gy = a->grid[1];
    const int Gz = a->grid[2], Gt = a->grid[3];
    const int B = a->n_rhs;
    const int64_t rstride = (a->rhs_stride > 0) ? a->rhs_stride : HS * 12;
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
    qsw_c64 *ldm_out, *ldm_src, *ldm_g;
    const char *in_b = (const char *)a->in;
    const char *g_b = (const char *)a->gauge;
    char *out_b = (char *)a->out;
    int tz = 1, span, nzt, cand;
    int64_t nblk, blk;
    if (Ht <= 0 || B <= 1 || B > 16 || Gy != 1 || Gz != 1) {
        a->error = 2; return;
    }
    for (cand = Z; cand >= 1; --cand) {
        int64_t bytes;
        if (Z % cand) continue;
        bytes = ((int64_t)(12 * B + 21)) * cand * Ht * elem;
        if (bytes <= (int64_t)QSW_LDM_POOL_BYTES) { tz = cand; break; }
    }
    if (tz < 2) { a->error = 2; return; }
    span = tz * Ht;
    nzt = Z / tz;
    nblk = (int64_t)X * Y * nzt;
    ldm_out = (qsw_c64 *)qsw_ldm_pool;
    ldm_src = ldm_out + (int64_t)B * 12 * span;
    ldm_g = ldm_src + 12 * span;
#define BD_GL(GADDR, LEN)                                                      \
    do {                                                                       \
        if (qsw_dma_rows_get(ldm_g, (GADDR), 4 * HS, 6, (LEN), 8) != 0) {      \
            a->error = 1; return;                                              \
        }                                                                      \
        if (!gauge_recon_ldm_c64(ldm_g, (LEN)) &&                              \
            qsw_dma_rows_get(ldm_g, (GADDR), 4 * HS, 9, (LEN), 8) != 0) {      \
            a->error = 1; return;                                              \
        }                                                                      \
    } while (0)
#define BD_SL(PTR, LEN)                                                        \
    do {                                                                       \
        if (qsw_dma_rows_get(ldm_src, (PTR), HS, 12, (LEN), 8) != 0) {         \
            a->error = 1; return;                                              \
        }                                                                      \
    } while (0)
#define BD_HOP(R, SB, GB, OB, CNT)                                             \
    qsw_hsp64(ldm_src, span, ldm_g, span, dir, dag, gs, sign,                  \
              ldm_out + (int64_t)(R) * 12 * span, span,                        \
              (SB), (GB), (OB), (CNT))
    for (blk = tid; blk < nblk; blk += 64) {
        int zt = (int)(blk % nzt);
        int64_t rem = blk / nzt;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int z0 = zt * tz;
        int64_t base_tile = ((int64_t)(x * Y + y) * Z + z0) * Ht;
        int64_t own_xy = ((int64_t)(x * Y + y) * Z);
        int d, zl, r, i;
        for (r = 0; r < B; ++r)
            for (i = 0; i < 12 * span; ++i) {
                ldm_out[(int64_t)r * 12 * span + i].re = 0;
                ldm_out[(int64_t)r * 12 * span + i].im = 0;
            }
        /* Spatial x/y (Gy==1 means y always uses local periodic wrap). */
        for (d = 0; d < 2; ++d) {
            const int dim = (d == 0) ? X : Y;
            const int cur = (d == 0) ? x : y;
            const int gdim = (d == 0) ? Gx : 1;
            int n[2];
            int dir = d;
            int dag = 0;
            int gs, sign;
            /* forward */
            n[0] = x; n[1] = y;
            if (cur + 1 < dim) {
                int64_t nb_base, go;
                n[d] = cur + 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(target * 36 + d) * HS + base_tile);
                BD_GL(g_b + go * 8, span);
                gs = gs_f; sign = 1;
                for (r = 0; r < B; ++r) {
                    BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, span);
                    BD_HOP(r, 0, 0, 0, span);
                }
            } else if (gdim == 1) {
                int64_t nb_base, go;
                n[d] = 0;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(target * 36 + d) * HS + base_tile);
                BD_GL(g_b + go * 8, span);
                gs = gs_f; sign = a->phase[d];
                for (r = 0; r < B; ++r) {
                    BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, span);
                    BD_HOP(r, 0, 0, 0, span);
                }
            } else {
                int64_t fbase = ((int64_t)y * Z + z0) * Ht;
                int64_t go = ((int64_t)(target * 36 + d) * HS + base_tile);
                BD_GL(g_b + go * 8, span);
                gs = gs_f; sign = hp_fwd[d];
                for (r = 0; r < B; ++r) {
                    const char *fr = (const char *)a->recv_fwd[d] +
                                     (int64_t)r * 12 * face_sites[d] * 8 +
                                     fbase * 8;
                    if (qsw_dma_rows_get(ldm_src, fr, face_sites[d], 12,
                                         span, 8) != 0) {
                        a->error = 1; return;
                    }
                    BD_HOP(r, 0, 0, 0, span);
                }
            }
            /* backward */
            n[0] = x; n[1] = y;
            dag = 1;
            if (cur > 0) {
                int64_t nb_base, go;
                n[d] = cur - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(source * 36 + d) * HS + nb_base);
                BD_GL(g_b + go * 8, span);
                gs = gs_b; sign = 1;
                for (r = 0; r < B; ++r) {
                    BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, span);
                    BD_HOP(r, 0, 0, 0, span);
                }
            } else if (gdim == 1) {
                int64_t nb_base, go;
                n[d] = dim - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(source * 36 + d) * HS + nb_base);
                BD_GL(g_b + go * 8, span);
                gs = gs_b; sign = a->phase[d];
                for (r = 0; r < B; ++r) {
                    BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, span);
                    BD_HOP(r, 0, 0, 0, span);
                }
            } else {
                int64_t fbase = ((int64_t)y * Z + z0) * Ht;
                for (r = 0; r < B; ++r) {
                    const char *fr = (const char *)a->recv_bwd[d] +
                                     (int64_t)r * 12 * face_sites[d] * 8 +
                                     fbase * 8;
                    int total = 12 * span;
                    int64_t outoff = (int64_t)r * 12 * span;
                    if (qsw_dma_rows_get(ldm_src, fr, face_sites[d], 12,
                                         span, 8) != 0) {
                        a->error = 1; return;
                    }
                    for (i = 0; i < total; ++i) {
                        ldm_out[outoff + i].re += ldm_src[i].re;
                        ldm_out[outoff + i].im += ldm_src[i].im;
                    }
                }
            }
        }
        /* z forward (Gz==1) */
        {
            int dir = 2, dag = 0, gs, sign;
            if (z0 + tz < Z) {
                int64_t nb_base = (own_xy + z0 + 1) * Ht;
                int64_t go = ((int64_t)(target * 36 + 2) * HS + base_tile);
                BD_GL(g_b + go * 8, span);
                gs = gs_f; sign = 1;
                for (r = 0; r < B; ++r) {
                    BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, span);
                    BD_HOP(r, 0, 0, 0, span);
                }
            } else {
                int s1 = (tz - 1) * Ht, off = (tz - 1) * Ht;
                int64_t go = ((int64_t)(target * 36 + 2) * HS + base_tile);
                BD_GL(g_b + go * 8, span);
                gs = gs_f;
                if (s1 > 0) {
                    int64_t nb_base = (own_xy + z0 + 1) * Ht;
                    sign = 1;
                    for (r = 0; r < B; ++r) {
                        BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, s1);
                        qsw_hsp64(ldm_src, s1, ldm_g, span, 2, 0, gs_f, 1,
                                  ldm_out + (int64_t)r * 12 * span, span,
                                  0, 0, 0, s1);
                    }
                }
                {
                    int64_t nb_base = own_xy * Ht;
                    sign = a->phase[2];
                    for (r = 0; r < B; ++r) {
                        BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, Ht);
                        qsw_hsp64(ldm_src, Ht, ldm_g, span, 2, 0, gs_f,
                                  sign, ldm_out + (int64_t)r * 12 * span,
                                  span, 0, off, off, Ht);
                    }
                }
            }
        }
        /* z backward (Gz==1) */
        {
            int dag = 1;
            if (z0 > 0) {
                int64_t nb_base = (own_xy + z0 - 1) * Ht;
                int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                BD_GL(g_b + go * 8, span);
                for (r = 0; r < B; ++r) {
                    BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, span);
                    qsw_hsp64(ldm_src, span, ldm_g, span, 2, 1, gs_b, 1,
                              ldm_out + (int64_t)r * 12 * span, span,
                              0, 0, 0, span);
                }
            } else {
                int s1 = (tz - 1) * Ht;
                if (s1 > 0) {
                    int64_t nb_base = own_xy * Ht;
                    int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                    BD_GL(g_b + go * 8, s1);
                    for (r = 0; r < B; ++r) {
                        BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, s1);
                        qsw_hsp64(ldm_src, s1, ldm_g, s1, 2, 1, gs_b, 1,
                                  ldm_out + (int64_t)r * 12 * span, span,
                                  0, 0, Ht, s1);
                    }
                }
                {
                    int64_t nb_base = (own_xy + Z - 1) * Ht;
                    int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                    BD_GL(g_b + go * 8, Ht);
                    for (r = 0; r < B; ++r) {
                        BD_SL(in_b + ((int64_t)r * rstride + nb_base) * 8, Ht);
                        qsw_hsp64(ldm_src, Ht, ldm_g, Ht, 2, 1, gs_b,
                                  a->phase[2],
                                  ldm_out + (int64_t)r * 12 * span, span,
                                  0, 0, 0, Ht);
                    }
                }
            }
        }
        /* time direction */
        {
            int64_t gof = ((int64_t)(target * 36 + 3) * HS + base_tile);
            int64_t gob = ((int64_t)(source * 36 + 3) * HS + base_tile);
            BD_GL(g_b + gof * 8, span);
            for (r = 0; r < B; ++r) {
                int64_t ob = (int64_t)r * 12 * span;
                BD_SL(in_b + ((int64_t)r * rstride + base_tile) * 8, span);
                for (zl = 0; zl < tz; ++zl) {
                    int z = z0 + zl;
                    int b = ((x + y + z) & 1) ^ target;
                    int off = zl * Ht;
                    if (b == 0) {
                        qsw_hsp64(ldm_src, span, ldm_g, span, 3, 0, gs_f, 1,
                                  ldm_out + ob, span, off, off, off, Ht);
                    } else {
                        if (Ht > 1)
                            qsw_hsp64(ldm_src, span, ldm_g, span, 3, 0,
                                      gs_f, 1, ldm_out + ob, span,
                                      off + 1, off, off, Ht - 1);
                        if (Gt == 1) {
                            qsw_hsp64(ldm_src, span, ldm_g, span, 3, 0,
                                      gs_f, a->phase[3], ldm_out + ob, span,
                                      off, off + Ht - 1, off + Ht - 1, 1);
                        } else {
                            int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                            const qsw_c64 *rf =
                                (const qsw_c64 *)((const char *)a->recv_fwd[3] +
                                    (int64_t)r * 12 * face_sites[3] * 8);
                            qsw_c64 sf[12];
                            for (i = 0; i < 12; ++i)
                                sf[i] = rf[(int64_t)i * face_sites[3] + xyz];
                            qsw_hsp64(sf, 1, ldm_g, span, 3, 0, gs_f,
                                      hp_fwd[3], ldm_out + ob, span,
                                      0, off + Ht - 1, off + Ht - 1, 1);
                        }
                    }
                }
            }
            BD_GL(g_b + gob * 8, span);
            for (r = 0; r < B; ++r) {
                int64_t ob = (int64_t)r * 12 * span;
                BD_SL(in_b + ((int64_t)r * rstride + base_tile) * 8, span);
                for (zl = 0; zl < tz; ++zl) {
                    int z = z0 + zl;
                    int b = ((x + y + z) & 1) ^ target;
                    int off = zl * Ht;
                    if (b == 1) {
                        qsw_hsp64(ldm_src, span, ldm_g, span, 3, 1, gs_b, 1,
                                  ldm_out + ob, span, off, off, off, Ht);
                    } else {
                        if (Ht > 1)
                            qsw_hsp64(ldm_src, span, ldm_g, span, 3, 1,
                                      gs_b, 1, ldm_out + ob, span,
                                      off, off, off + 1, Ht - 1);
                        if (Gt == 1) {
                            qsw_hsp64(ldm_src, span, ldm_g, span, 3, 1,
                                      gs_b, a->phase[3], ldm_out + ob, span,
                                      off + Ht - 1, off + Ht - 1, off, 1);
                        } else {
                            int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                            const qsw_c64 *rb =
                                (const qsw_c64 *)((const char *)a->recv_bwd[3] +
                                    (int64_t)r * 12 * face_sites[3] * 8);
                            for (i = 0; i < 12; ++i) {
                                ldm_out[ob + i * span + off].re +=
                                    rb[(int64_t)i * face_sites[3] + xyz].re;
                                ldm_out[ob + i * span + off].im +=
                                    rb[(int64_t)i * face_sites[3] + xyz].im;
                            }
                        }
                    }
                }
            }
        }
        for (r = 0; r < B; ++r) {
            if (qsw_dma_rows_put(out_b +
                                 ((int64_t)r * rstride + base_tile) * 8,
                                 ldm_out + (int64_t)r * 12 * span,
                                 HS, 12, span, 8) != 0) {
                a->error = 1; return;
            }
        }
    }
#undef BD_HOP
#undef BD_SL
#undef BD_GL
}
