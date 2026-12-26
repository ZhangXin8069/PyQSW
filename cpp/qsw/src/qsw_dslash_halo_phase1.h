/*
 * qsw_dslash_halo_phase1.h — LDM/DMA halo phase-1 pack + high-face hop.
 *
 * Used for arbitrary 4D process grids.  Replaces the old scalar full-grid
 * phase-1 sweep:
 *   - low x/y/z face raw source pack and high-face backward-hop contribution
 *   - low time t2=0 raw source gather / high time t2=Ht-1 backward hop
 * Batch mode (a->n_rhs>1, a->rhs_stride elements between RHS vectors) loops
 * RHS while loading/reconstructing each gauge chunk only once; halo buffers
 * hold consecutive RHS slices [n_rhs][12][face_sites].
 */
#define DSLASH_P1_RECON_OR_GENERAL(gaddr, len)                                 \
    do {                                                                       \
        if (!DSLASH_TILE_RECON(ldm_g, (len))) {                                \
            if (qsw_dma_rows_get(ldm_g, (gaddr), 4 * (HS), 9, (len), elem) != 0) { \
                a->error = 1;                                                  \
                return;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

static void DSLASH_TILED_NAME(QswDslashArgs *a, int tid)
{
    typedef DSLASH_TILE_T T;
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];
    const int Tdim = a->dims[3];
    const int Ht = Tdim / 2;
    const int target = a->parity;
    const int source = 1 - target;
    const int gs_b = a->dagger ? 1 : -1;
    const int64_t HS = a->half_sites;
    const int elem = (int)sizeof(T);
    const int max_span = QSW_LDM_BUF_BYTES / (12 * elem);
    const int Gx = a->grid[0], Gy = a->grid[1], Gz = a->grid[2];
    const int Gt = a->grid[3];
    const int64_t Fx = (int64_t)Y * Z * Ht;
    const int64_t Fy = (int64_t)X * Z * Ht;
    const int64_t Fz = (int64_t)X * Y * Ht;
    const int64_t Ft = (int64_t)X * Y * Z;
    const int B = (a->n_rhs > 1) ? a->n_rhs : 1;
    const int64_t rstride = (a->rhs_stride > 0) ? a->rhs_stride : HS * 12;
    T *ldm_out = (T *)qsw_ldm_pool;
    T *ldm_src = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);
    T *ldm_g = (T *)(qsw_ldm_pool + 2 * QSW_LDM_BUF_BYTES);
    const char *in_b = (const char *)a->in;
    const char *g_b = (const char *)a->gauge;
    int64_t pos;
    int r;
    if (Ht <= 0 || max_span <= 0 || B <= 0 || B > 16) { a->error = 2; return; }

    if (Gx > 1) {
        int64_t base_hi = ((int64_t)(X - 1) * Y * Z) * Ht;
        int sign_hi = (a->coord[0] == Gx - 1) ? a->phase[0] : 1;
        int span = max_span;
        /* Cap x-face chunk at 256 sites (DMA 12*256*8=24.6KB still fits a
         * single <=32KB strided descriptor) so per-slave hop work does not
         * stay fixed at 768 sites when more core groups shrink Fx. */
        if (span > 256) span = 256;
        if (span < Ht) span = Ht;
        while (span > Ht && (Fx % span) != 0 && span > 64) --span;
        if (Fx < span) span = (int)Fx;
        /* raw low face pack: send_fwd[0] <- in(x=0), all RHS */
        for (r = 0; r < B; ++r) {
            const char *in_r = in_b + (int64_t)r * rstride * elem;
            char *sf_r = (char *)a->send_fwd[0] +
                         (int64_t)r * 12 * Fx * elem;
            for (pos = (int64_t)tid * span; pos < Fx;
                 pos += (int64_t)64 * span) {
                int len = (int)((Fx - pos < span) ? (Fx - pos) : span);
                if (qsw_dma_rows_get(ldm_src, in_r + pos * elem,
                                     HS, 12, len, elem) != 0 ||
                    qsw_dma_rows_put(sf_r + pos * elem,
                                     ldm_src, Fx, 12, len, elem) != 0) {
                    a->error = 1; return;
                }
            }
        }
        /* high face backward-hop contribution: send_bwd[0], gauge loaded
         * once per spatial chunk and reused across all RHS. */
        for (pos = (int64_t)tid * span; pos < Fx;
             pos += (int64_t)64 * span) {
            int len = (int)((Fx - pos < span) ? (Fx - pos) : span);
            int64_t go = ((int64_t)(source * 36 + 0) * HS + base_hi + pos);
            if (qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                 4 * HS, 6, len, elem) != 0) {
                a->error = 1; return;
            }
            DSLASH_P1_RECON_OR_GENERAL(g_b + go * elem, len);
            for (r = 0; r < B; ++r) {
                const char *in_r = in_b + (int64_t)r * rstride * elem;
                char *sb_r = (char *)a->send_bwd[0] +
                             (int64_t)r * 12 * Fx * elem;
                int q;
                if (qsw_dma_rows_get(ldm_src,
                                     in_r + (base_hi + pos) * elem,
                                     HS, 12, len, elem) != 0) {
                    a->error = 1; return;
                }
                for (q = 0; q < 12 * len; ++q) {
                    ldm_out[q].re = 0;
                    ldm_out[q].im = 0;
                }
                DSLASH_TILE_HOP_SPAN(ldm_src, len, ldm_g, len, 0, 1,
                                     gs_b, sign_hi, ldm_out, len,
                                     0, 0, 0, len);
                if (qsw_dma_rows_put(sb_r + pos * elem,
                                     ldm_out, Fx, 12, len, elem) != 0) {
                    a->error = 1; return;
                }
            }
        }
    }

    if (Gy > 1) {
        int sign_y = (a->coord[1] == Gy - 1) ? a->phase[1] : 1;
        int line = Z * Ht;
        int span = max_span;
        if (span > 256) span = 256;
        if (span < Ht) span = Ht;
        int nchunk = (line + span - 1) / span;
        int64_t cid, total = (int64_t)X * nchunk;
        for (cid = tid; cid < total; cid += 64) {
            int x = (int)(cid / nchunk);
            int ch = (int)(cid % nchunk);
            int pos = ch * span;
            int len = (line - pos < span) ? (line - pos) : span;
            int64_t idx = ((int64_t)x * Z * Ht) + pos;
            int64_t low_base = ((int64_t)(x * Y) * Z * Ht) + pos;
            int64_t high_base = ((int64_t)(x * Y + (Y - 1)) * Z * Ht) + pos;
            for (r = 0; r < B; ++r) {
                const char *in_r = in_b + (int64_t)r * rstride * elem;
                char *sf_r = (char *)a->send_fwd[1] +
                             (int64_t)r * 12 * Fy * elem;
                if (qsw_dma_rows_get(ldm_src, in_r + low_base * elem,
                                     HS, 12, len, elem) != 0 ||
                    qsw_dma_rows_put(sf_r + idx * elem, ldm_src,
                                     Fy, 12, len, elem) != 0) {
                    a->error = 1; return;
                }
            }
            {
                int64_t go = ((int64_t)(source * 36 + 1) * HS + high_base);
                if (qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, len, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_P1_RECON_OR_GENERAL(g_b + go * elem, len);
                for (r = 0; r < B; ++r) {
                    const char *in_r = in_b + (int64_t)r * rstride * elem;
                    char *sb_r = (char *)a->send_bwd[1] +
                                 (int64_t)r * 12 * Fy * elem;
                    int q;
                    if (qsw_dma_rows_get(ldm_src, in_r + high_base * elem,
                                         HS, 12, len, elem) != 0) {
                        a->error = 1; return;
                    }
                    for (q = 0; q < 12 * len; ++q) {
                        ldm_out[q].re = 0;
                        ldm_out[q].im = 0;
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, len, ldm_g, len, 1, 1,
                                         gs_b, sign_y, ldm_out, len,
                                         0, 0, 0, len);
                    if (qsw_dma_rows_put(sb_r + idx * elem, ldm_out,
                                         Fy, 12, len, elem) != 0) {
                        a->error = 1; return;
                    }
                }
            }
        }
    }

    if (Gz > 1) {
        int sign_z = (a->coord[2] == Gz - 1) ? a->phase[2] : 1;
        int64_t xy, nxy = (int64_t)X * Y;
        for (xy = tid; xy < nxy; xy += 64) {
            int64_t idx = xy * Ht;
            int64_t low_base = (xy * Z) * Ht;
            int64_t high_base = (xy * Z + Z - 1) * Ht;
            /* raw low z slice pack: send_fwd[2] <- in(x,y,z=0) */
            for (r = 0; r < B; ++r) {
                const char *in_r = in_b + (int64_t)r * rstride * elem;
                char *sf_r = (char *)a->send_fwd[2] +
                             (int64_t)r * 12 * Fz * elem;
                if (qsw_dma_rows_get(ldm_src, in_r + low_base * elem,
                                     HS, 12, Ht, elem) != 0 ||
                    qsw_dma_rows_put(sf_r + idx * elem, ldm_src,
                                     Fz, 12, Ht, elem) != 0) {
                    a->error = 1; return;
                }
            }
            /* high z backward-hop contribution: send_bwd[2] */
            {
                int64_t go = ((int64_t)(source * 36 + 2) * HS + high_base);
                if (qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, Ht, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_P1_RECON_OR_GENERAL(g_b + go * elem, Ht);
                for (r = 0; r < B; ++r) {
                    const char *in_r = in_b + (int64_t)r * rstride * elem;
                    char *sb_r = (char *)a->send_bwd[2] +
                                 (int64_t)r * 12 * Fz * elem;
                    int q;
                    if (qsw_dma_rows_get(ldm_src, in_r + high_base * elem,
                                         HS, 12, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    for (q = 0; q < 12 * Ht; ++q) {
                        ldm_out[q].re = 0;
                        ldm_out[q].im = 0;
                    }
                    DSLASH_TILE_HOP_COMPACT(ldm_src, ldm_g, Ht, 2, 1,
                                            gs_b, sign_z, ldm_out, Ht);
                    if (qsw_dma_rows_put(sb_r + idx * elem, ldm_out,
                                         Fz, 12, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                }
            }
        }
    }

    if (Gt > 1) {
        int sign_t = (a->coord[3] == Gt - 1) ? a->phase[3] : 1;
        int sp = max_span < 64 ? max_span : 64;
        if (sp < 1) sp = 1;
        if (Ft < sp) sp = (int)Ft;
        /* raw low time slice (compact t2=0): send_fwd[3] */
        for (r = 0; r < B; ++r) {
            const char *in_r = in_b + (int64_t)r * rstride * elem;
            char *sf_r = (char *)a->send_fwd[3] +
                         (int64_t)r * 12 * Ft * elem;
            for (pos = (int64_t)tid * sp; pos < Ft;
                 pos += (int64_t)64 * sp) {
                int len = (int)((Ft - pos < sp) ? (Ft - pos) : sp);
                int c;
                for (c = 0; c < 12; ++c) {
                    const char *src = in_r +
                        ((int64_t)c * HS + pos * Ht) * elem;
                    if (qsw_dma_rows_get(ldm_src + c * len, src, Ht,
                                         len, 1, elem) != 0) {
                        a->error = 1; return;
                    }
                }
                if (qsw_dma_rows_put(sf_r + pos * elem,
                                     ldm_src, Ft, 12, len, elem) != 0) {
                    a->error = 1; return;
                }
            }
        }
        /* high time slice backward-hop contribution: send_bwd[3] */
        for (pos = (int64_t)tid * sp; pos < Ft;
             pos += (int64_t)64 * sp) {
            int len = (int)((Ft - pos < sp) ? (Ft - pos) : sp);
            int c;
            int64_t base_hi = pos * Ht + (Ht - 1);
            if (a->dtype == 2 && a->gauge_time_cache != 0) {
                int64_t Ft = (int64_t)X * Y * Z;
                const char *tcsrc = (const char *)a->gauge_time_cache +
                    ((int64_t)source * 9 * Ft + pos) * (int64_t)elem;
                if (qsw_dma_rows_get(ldm_g, tcsrc, Ft, 9, len, elem) != 0) {
                    a->error = 1; return;
                }
            } else {
                for (c = 0; c < 6; ++c) {
                    int64_t gslot = (int64_t)(source * 36 + (c / 3) * 12 +
                                              c % 3 * 4 + 3);
                    const char *gsrc = g_b + (gslot * HS + base_hi) * elem;
                    if (qsw_dma_rows_get(ldm_g + c * len, gsrc, Ht, len, 1,
                                         elem) != 0) {
                        a->error = 1; return;
                    }
                }
                if (!DSLASH_TILE_RECON(ldm_g, len)) {
                    int rr, cc;
                    for (rr = 0; rr < 3; ++rr) {
                        for (cc = 0; cc < 3; ++cc) {
                            int64_t slot = (int64_t)(source * 36 +
                                                     (rr * 3 + cc) * 4 + 3);
                            const char *gs = g_b + (slot * HS + base_hi) * elem;
                            if (qsw_dma_rows_get(ldm_g + (rr * 3 + cc) * len, gs,
                                                 Ht, len, 1, elem) != 0) {
                                a->error = 1; return;
                            }
                        }
                    }
                }
            }
            for (r = 0; r < B; ++r) {
                const char *in_r = in_b + (int64_t)r * rstride * elem;
                char *sb_r = (char *)a->send_bwd[3] +
                             (int64_t)r * 12 * Ft * elem;
                int q;
                for (c = 0; c < 12; ++c) {
                    const char *src = in_r +
                        ((int64_t)c * HS + base_hi) * elem;
                    if (qsw_dma_rows_get(ldm_src + c * len, src, Ht,
                                         len, 1, elem) != 0) {
                        a->error = 1; return;
                    }
                }
                for (q = 0; q < 12 * len; ++q) {
                    ldm_out[q].re = 0;
                    ldm_out[q].im = 0;
                }
                DSLASH_TILE_HOP_SPAN(ldm_src, len, ldm_g, len, 3, 1,
                                     gs_b, sign_t, ldm_out, len,
                                     0, 0, 0, len);
                if (qsw_dma_rows_put(sb_r + pos * elem,
                                     ldm_out, Ft, 12, len, elem) != 0) {
                    a->error = 1; return;
                }
            }
        }
    }
}
#undef DSLASH_P1_RECON_OR_GENERAL
