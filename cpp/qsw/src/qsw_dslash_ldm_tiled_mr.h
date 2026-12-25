/*
 * qsw_dslash_ldm_tiled_mr.h — z-tiled multi-rank LDM/DMA dslash phase 2.
 *
 * Consumes the phase-1 halo buffers produced by qsw_slave.c:
 *   recv_fwd[d]: raw source low-face spinors from rank-plus (d=0..3)
 *   recv_bwd[d]: precomputed backward-hop contribution from rank-minus
 *                (spatial d=0..2) or raw-source scalar contribution for the
 *                time boundary (d=3), matching the established protocol.
 * The tile size/DMA layout follows qsw_dslash_ldm_tiled.h.
 */
#define DSLASH_TILED_MR_RECON_OR_GENERAL(gaddr, len)                           \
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
    const int gs_f = a->dagger ? -1 : 1;
    const int gs_b = -gs_f;
    const int64_t HS = a->half_sites;
    const int elem = (int)sizeof(T);
    const int max_span = QSW_LDM_BUF_BYTES / (12 * elem);
    const int Gx = a->grid[0], Gy = a->grid[1];
    const int Gz = a->grid[2], Gt = a->grid[3];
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
    int tz = max_span / (Ht > 0 ? Ht : 1);
    int span, nzt;
    int hyb = 0, r_rem = 0, nseg = 0;
    int own_ok = 0;
    int fuse_ok = 0;
    T *ldm_out = 0, *ldm_src = 0, *ldm_g = 0, *ldm_own = 0;
    T *ldm_svec = 0;
    qsw_c64 *ldm_inv = 0;
    const T *in = (const T *)a->in;
    const T *gauge = (const T *)a->gauge;
    T *out = (T *)a->out;
    const char *in_b = (const char *)in;
    const char *g_b = (const char *)gauge;
    char *out_b = (char *)out;
    int64_t nblk, blk;
    if (Ht <= 0 || tz < 2) { a->error = 2; return; }
    if (tz > Z) tz = Z;
    while (tz > 1 && (Z % tz) != 0) --tz;
    if (tz < 2) { a->error = 2; return; }
    /* When a fused Clover apply is requested, the inverse (and mode-2 src)
     * tile must also fit in the same LDM pool.  Search downward for the
     * largest z-tile divisor satisfying the fused layout (e.g. 6 core groups
     * L24 Ht=16/Z=24: tz=24 overflows, tz=12 span=192 fits). */
    if (a->dtype == 2 && a->clover != 0 &&
        (a->clover_fuse == 1 || a->clover_fuse == 2 ||
         a->clover_fuse == 3)) {
        int cand;
        for (cand = tz; cand >= 2; --cand) {
            size_t span_c, b12_c, b9_c, inv_c, svec_c, total_c;
            if ((Z % cand) != 0) continue;
            span_c = (size_t)cand * (size_t)Ht;
            if (span_c > (size_t)max_span ||
                9u * span_c * (size_t)elem >
                    (size_t)QSW_LDM_BUF_BYTES) continue;
            b12_c = ((size_t)12 * span_c * 8u + 63u) & ~(size_t)63u;
            b9_c = ((size_t)9 * span_c * 8u + 63u) & ~(size_t)63u;
            inv_c = ((size_t)72 * span_c * 8u + 63u) & ~(size_t)63u;
            svec_c = (a->clover_fuse == 2 || a->clover_fuse == 3)
                ? (((size_t)12 * span_c * 8u + 63u) & ~(size_t)63u) : 0u;
            total_c = 3u * b12_c + b9_c + inv_c + svec_c;
            if (total_c <= (size_t)QSW_LDM_POOL_BYTES) {
                tz = cand;
                break;
            }
        }
    }
    span = tz * Ht;
    if (span > max_span || 9 * span * elem > QSW_LDM_BUF_BYTES) {
        a->error = 2;
        return;
    }
    {
        size_t span_cap = (size_t)tz * (size_t)Ht;
        size_t b12 = ((size_t)12 * span_cap * (size_t)elem + 63u) &
                     ~(size_t)63u;
        size_t b9 = ((size_t)9 * span_cap * (size_t)elem + 63u) &
                    ~(size_t)63u;
        if (3u * b12 + b9 <= (size_t)QSW_LDM_POOL_BYTES) {
            size_t used = 3u * b12 + b9;
            own_ok = 1;
            ldm_out = (T *)qsw_ldm_pool;
            ldm_src = (T *)((char *)ldm_out + b12);
            ldm_g = (T *)((char *)ldm_src + b12);
            ldm_own = (T *)((char *)ldm_g + b9);
            if (a->dtype == 2 && a->clover != 0 &&
                (a->clover_fuse == 1 || a->clover_fuse == 2 ||
                 a->clover_fuse == 3)) {
                size_t inv_b = ((size_t)72 * span_cap * 8u + 63u) &
                               ~(size_t)63u;
                size_t svec_b = (a->clover_fuse == 2 || a->clover_fuse == 3)
                    ? (((size_t)12 * span_cap * 8u + 63u) & ~(size_t)63u)
                    : 0u;
                if (used + inv_b + svec_b <=
                    (size_t)QSW_LDM_POOL_BYTES) {
                    fuse_ok = 1;
                    ldm_inv = (qsw_c64 *)(qsw_ldm_pool + used);
                    ldm_svec = (T *)((char *)ldm_inv + inv_b);
                }
            }
        } else {
            ldm_out = (T *)qsw_ldm_pool;
            ldm_src = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);
            ldm_g = (T *)(qsw_ldm_pool + 2 * QSW_LDM_BUF_BYTES);
        }
    }
    nzt = Z / tz;
    nblk = (int64_t)X * Y * nzt;
    /* Balanced hybrid tiling for cases such as 24 core groups grid(6,1,1,4)
     * where X*Y=96 full-z rows over 64 slaves leave half the slaves idle in
     * a second wave: 64 slaves each take one full-z row plus one half-row
     * segment of the remaining (X*Y-64) rows, balancing work at 1.5 rows
     * without increasing the per-slave tile count (2 each). */
    if (nzt == 1 && X * Y > 64 && X * Y < 128) {
        r_rem = X * Y - 64;
        if (r_rem > 0 && (64 % r_rem) == 0) {
            nseg = 64 / r_rem;
            if (nseg >= 2 && (Z % nseg) == 0) hyb = 1;
        }
    }
    {
    int64_t ntasks = hyb ? 128 : nblk;
    for (blk = tid; blk < ntasks; blk += 64) {
        int x, y, z0, tile_tz;
        if (hyb) {
            if (blk < 64) {
                int64_t row = blk;
                x = (int)(row / Y);
                y = (int)(row % Y);
                z0 = 0;
                tile_tz = Z;
            } else {
                int h = (int)(blk - 64);
                int row = 64 + (h % r_rem);
                int seg = h / r_rem;
                x = row / Y;
                y = row % Y;
                tile_tz = Z / nseg;
                z0 = seg * tile_tz;
            }
        } else {
            int zt = (int)(blk % nzt);
            int64_t rem = blk / nzt;
            y = (int)(rem % Y);
            x = (int)(rem / Y);
            tile_tz = tz;
            z0 = zt * tile_tz;
        }
        span = tile_tz * Ht;
        int64_t base_tile = ((int64_t)(x * Y + y) * Z + z0) * Ht;
        int d, zl, i;

        for (i = 0; i < 12 * span; ++i) {
            ldm_out[i].re = 0;
            ldm_out[i].im = 0;
        }
        if (own_ok) {
            /* Keep the tile's own source in LDM across z/time hops so they
             * do not re-DMA the same tile (reduces source traffic ~28%). */
            if (qsw_dma_rows_get(ldm_own, in_b + base_tile * elem,
                                 HS, 12, span, elem) != 0) {
                a->error = 1; return;
            }
        }

        /* Spatial x/y directions (z tile is contiguous in compact storage). */
        for (d = 0; d < 2; ++d) {
            const int dim = (d == 0) ? X : Y;
            const int cur = (d == 0) ? x : y;
            const int gdim = (d == 0) ? Gx : Gy;
            int n[2];
            /* forward */
            n[0] = x; n[1] = y;
            if (cur + 1 < dim) {
                int64_t nb_base;
                int64_t go;
                n[d] = cur + 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(target * 36 + d) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, d, 0,
                                     gs_f, 1, ldm_out, span, 0, 0, 0, span);
            } else if (gdim == 1) {
                int64_t nb_base, go;
                n[d] = 0;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(target * 36 + d) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, d, 0,
                                     gs_f, a->phase[d], ldm_out, span,
                                     0, 0, 0, span);
            } else {
                int64_t fbase = (d == 0)
                    ? ((int64_t)y * Z + z0) * Ht
                    : ((int64_t)x * Z + z0) * Ht;
                int64_t go = ((int64_t)(target * 36 + d) * HS + base_tile);
                const char *face_b = (const char *)a->recv_fwd[d];
                if (qsw_dma_rows_get(ldm_src, face_b + fbase * elem,
                                     face_sites[d], 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, d, 0,
                                     gs_f, hp_fwd[d], ldm_out, span,
                                     0, 0, 0, span);
            }
            /* backward */
            n[0] = x; n[1] = y;
            if (cur > 0) {
                int64_t nb_base, go;
                n[d] = cur - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(source * 36 + d) * HS + nb_base);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, d, 1,
                                     gs_b, 1, ldm_out, span, 0, 0, 0, span);
            } else if (gdim == 1) {
                int64_t nb_base, go;
                n[d] = dim - 1;
                nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                go = ((int64_t)(source * 36 + d) * HS + nb_base);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, d, 1,
                                     gs_b, a->phase[d], ldm_out, span,
                                     0, 0, 0, span);
            } else {
                int64_t fbase = (d == 0)
                    ? ((int64_t)y * Z + z0) * Ht
                    : ((int64_t)x * Z + z0) * Ht;
                const char *face_b = (const char *)a->recv_bwd[d];
                int total = 12 * span;
                if (qsw_dma_rows_get(ldm_src, face_b + fbase * elem,
                                     face_sites[d], 12, span, elem) != 0) {
                    a->error = 1; return;
                }
                for (i = 0; i < total; ++i) {
                    ldm_out[i].re += ldm_src[i].re;
                    ldm_out[i].im += ldm_src[i].im;
                }
            }
        }

        /* z forward: local shifted tile, plus rank/world boundary handling. */
        {
            int64_t own_xy = ((int64_t)(x * Y + y) * Z);
            if (own_ok && Gz == 1) {
                int s1 = (tile_tz - 1) * Ht;
                int off = (tile_tz - 1) * Ht;
                int64_t go = ((int64_t)(target * 36 + 2) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                if (s1 > 0) {
                    DSLASH_TILE_HOP_SPAN(ldm_own, span, ldm_g, span, 2, 0,
                                         gs_f, 1, ldm_out, span,
                                         Ht, 0, 0, s1);
                }
                if (tile_tz == Z) {
                    DSLASH_TILE_HOP_SPAN(ldm_own, span, ldm_g, span, 2, 0,
                                         gs_f, a->phase[2], ldm_out, span,
                                         0, off, off, Ht);
                } else if (z0 + tile_tz < Z) {
                    int64_t nb_base = (own_xy + z0 + tile_tz) * Ht;
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, span, 2, 0,
                                         gs_f, 1, ldm_out, span,
                                         0, off, off, Ht);
                } else {
                    int64_t nb_base = own_xy * Ht;
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, span, 2, 0,
                                         gs_f, a->phase[2], ldm_out, span,
                                         0, off, off, Ht);
                }
            } else if (z0 + tile_tz < Z) {
                int64_t nb_base = (own_xy + z0 + 1) * Ht;
                int64_t go = ((int64_t)(target * 36 + 2) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 2, 0,
                                     gs_f, 1, ldm_out, span, 0, 0, 0, span);
            } else {
                int s1 = (tile_tz - 1) * Ht;
                int off = (tile_tz - 1) * Ht;
                int64_t go = ((int64_t)(target * 36 + 2) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                if (s1 > 0) {
                    int64_t nb_base = (own_xy + z0 + 1) * Ht;
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, s1, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, s1, ldm_g, span, 2, 0,
                                         gs_f, 1, ldm_out, span, 0, 0, 0, s1);
                }
                if (Gz == 1) {
                    int64_t nb_base = own_xy * Ht;
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, span, 2, 0,
                                         gs_f, a->phase[2], ldm_out, span,
                                         0, off, off, Ht);
                } else {
                    int64_t fbase = ((int64_t)(x * Y + y)) * Ht;
                    const char *face_b = (const char *)a->recv_fwd[2];
                    if (qsw_dma_rows_get(ldm_src, face_b + fbase * elem,
                                         face_sites[2], 12, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, span, 2, 0,
                                         gs_f, hp_fwd[2], ldm_out, span,
                                         0, off, off, Ht);
                }
            }
        }

        /* z backward: local shifted tile, plus rank/world boundary handling. */
        {
            int64_t own_xy = ((int64_t)(x * Y + y) * Z);
            if (own_ok && Gz == 1) {
                int s1 = (tile_tz - 1) * Ht;
                if (s1 > 0) {
                    int64_t gsrc = ((int64_t)(source * 36 + 2) * HS +
                                    (own_xy + z0) * Ht);
                    if (qsw_dma_rows_get(ldm_g, g_b + gsrc * elem,
                                         4 * HS, 6, s1, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + gsrc * elem, s1);
                    DSLASH_TILE_HOP_SPAN(ldm_own, span, ldm_g, s1, 2, 1,
                                         gs_b, 1, ldm_out, span,
                                         0, 0, Ht, s1);
                }
                if (tile_tz == Z) {
                    int64_t gsrc = ((int64_t)(source * 36 + 2) * HS +
                                    (own_xy + Z - 1) * Ht);
                    if (qsw_dma_rows_get(ldm_g, g_b + gsrc * elem,
                                         4 * HS, 6, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + gsrc * elem, Ht);
                    DSLASH_TILE_HOP_SPAN(ldm_own, span, ldm_g, Ht, 2, 1,
                                         gs_b, a->phase[2], ldm_out, span,
                                         (Z - 1) * Ht, 0, 0, Ht);
                } else {
                    int64_t src_z = (z0 > 0) ? (z0 - 1) : (Z - 1);
                    int64_t nb_base = (own_xy + src_z) * Ht;
                    int64_t gsrc = ((int64_t)(source * 36 + 2) * HS +
                                    nb_base);
                    int sign = (z0 > 0) ? 1 : a->phase[2];
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, Ht, elem) != 0 ||
                        qsw_dma_rows_get(ldm_g, g_b + gsrc * elem,
                                         4 * HS, 6, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + gsrc * elem, Ht);
                    DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, Ht, 2, 1,
                                         gs_b, sign, ldm_out, span,
                                         0, 0, 0, Ht);
                }
            } else if (z0 > 0) {
                int64_t nb_base = (own_xy + z0 - 1) * Ht;
                int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1; return;
                }
                DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 2, 1,
                                     gs_b, 1, ldm_out, span, 0, 0, 0, span);
            } else {
                int s1 = (tile_tz - 1) * Ht;
                if (s1 > 0) {
                    int64_t nb_base = own_xy * Ht;
                    int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, s1, elem) != 0 ||
                        qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                         4 * HS, 6, s1, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, s1);
                    DSLASH_TILE_HOP_SPAN(ldm_src, s1, ldm_g, s1, 2, 1,
                                         gs_b, 1, ldm_out, span, 0, 0, Ht, s1);
                }
                if (Gz == 1) {
                    int64_t nb_base = (own_xy + Z - 1) * Ht;
                    int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, Ht, elem) != 0 ||
                        qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                         4 * HS, 6, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + go * elem, Ht);
                    DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, Ht, 2, 1,
                                         gs_b, a->phase[2], ldm_out, span,
                                         0, 0, 0, Ht);
                } else {
                    int64_t fbase = ((int64_t)(x * Y + y)) * Ht;
                    const char *face_b = (const char *)a->recv_bwd[2];
                    if (qsw_dma_rows_get(ldm_src, face_b + fbase * elem,
                                         face_sites[2], 12, Ht, elem) != 0) {
                        a->error = 1; return;
                    }
                    for (i = 0; i < 12; ++i) {
                        int k;
                        for (k = 0; k < Ht; ++k) {
                            ldm_out[i * span + k].re += ldm_src[i * Ht + k].re;
                            ldm_out[i * span + k].im += ldm_src[i * Ht + k].im;
                        }
                    }
                }
            }
        }

        /* time direction */
        {
            int64_t gof = ((int64_t)(target * 36 + 3) * HS + base_tile);
            int64_t gob = ((int64_t)(source * 36 + 3) * HS + base_tile);
            T *tsrc = own_ok ? ldm_own : ldm_src;
            if ((!own_ok &&
                 qsw_dma_rows_get(ldm_src, in_b + base_tile * elem,
                                  HS, 12, span, elem) != 0) ||
                qsw_dma_rows_get(ldm_g, g_b + gof * elem,
                                 4 * HS, 6, span, elem) != 0) {
                a->error = 1; return;
            }
            DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + gof * elem, span);
            for (zl = 0; zl < tile_tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 0) {
                    DSLASH_TILE_HOP_SPAN(tsrc, span, ldm_g, span, 3, 0,
                                         gs_f, 1, ldm_out, span,
                                         off, off, off, Ht);
                } else {
                    if (Ht > 1) {
                        DSLASH_TILE_HOP_SPAN(tsrc, span, ldm_g, span, 3, 0,
                                             gs_f, 1, ldm_out, span,
                                             off + 1, off, off, Ht - 1);
                    }
                    if (Gt == 1) {
                        DSLASH_TILE_HOP_SPAN(tsrc, span, ldm_g, span, 3, 0,
                                             gs_f, a->phase[3], ldm_out, span,
                                             off, off + Ht - 1, off + Ht - 1, 1);
                    } else {
                        int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                        const T *rf = (const T *)a->recv_fwd[3];
                        T src_face[12];
                        for (i = 0; i < 12; ++i)
                            src_face[i] = rf[(int64_t)i * face_sites[3] + xyz];
                        DSLASH_TILE_HOP_SPAN(src_face, 1, ldm_g, span, 3, 0,
                                             gs_f, hp_fwd[3], ldm_out, span,
                                             0, off + Ht - 1, off + Ht - 1, 1);
                    }
                }
            }
            if (qsw_dma_rows_get(ldm_g, g_b + gob * elem,
                                 4 * HS, 6, span, elem) != 0) {
                a->error = 1; return;
            }
            DSLASH_TILED_MR_RECON_OR_GENERAL(g_b + gob * elem, span);
            for (zl = 0; zl < tile_tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 1) {
                    DSLASH_TILE_HOP_SPAN(tsrc, span, ldm_g, span, 3, 1,
                                         gs_b, 1, ldm_out, span,
                                         off, off, off, Ht);
                } else {
                    if (Ht > 1) {
                        DSLASH_TILE_HOP_SPAN(tsrc, span, ldm_g, span, 3, 1,
                                             gs_b, 1, ldm_out, span,
                                             off, off, off + 1, Ht - 1);
                    }
                    if (Gt == 1) {
                        DSLASH_TILE_HOP_SPAN(tsrc, span, ldm_g, span, 3, 1,
                                             gs_b, a->phase[3], ldm_out, span,
                                             off + Ht - 1, off + Ht - 1, off, 1);
                    } else {
                        int64_t xyz = ((int64_t)x * Y + y) * Z + z;
                        const T *rb = (const T *)a->recv_bwd[3];
                        for (i = 0; i < 12; ++i) {
                            ldm_out[i * span + off].re +=
                                rb[(int64_t)i * face_sites[3] + xyz].re;
                            ldm_out[i * span + off].im +=
                                rb[(int64_t)i * face_sites[3] + xyz].im;
                        }
                    }
                }
            }
        }
        if (fuse_ok) {
            /* Fused c64 site-major Clover apply on the accumulated tile. */
            const qsw_c64 *cl = (const qsw_c64 *)a->clover +
                                base_tile * 72;
            qsw_c64 *lx = (qsw_c64 *)ldm_out;
            int s2;
            if (qsw_dma_contig_get(ldm_inv, (const void *)cl,
                                   (int64_t)span * 72 * 8) != 0) {
                a->error = 1; return;
            }
            if (a->clover_fuse == 2 || a->clover_fuse == 3) {
                if (a->src_vec == 0 || ldm_svec == 0 ||
                    qsw_dma_rows_get(ldm_svec,
                                     (const char *)a->src_vec +
                                         base_tile * 8,
                                     HS, 12, span, 8) != 0) {
                    a->error = 1; return;
                }
            }
            for (s2 = 0; s2 < span; ++s2) {
                int blk;
                for (blk = 0; blk < 2; ++blk) {
                    int cbase = blk * 6;
                    const qsw_c64 *abase = ldm_inv +
                        (int64_t)s2 * 72 + blk * 36;
                    qsw_c64 acc[6];
                    int row2, col;
                    for (row2 = 0; row2 < 6; ++row2) {
                        acc[row2].re = 0.0f;
                        acc[row2].im = 0.0f;
                    }
                    for (col = 0; col < 6; ++col) {
                        int xrow = cbase + col;
                        const qsw_c64 xv = (a->clover_fuse == 3)
                            ? ((const qsw_c64 *)ldm_svec)[xrow * span + s2]
                            : lx[xrow * span + s2];
                        const qsw_c64 *acol = abase + col;
                        for (row2 = 0; row2 < 6; ++row2) {
                            const qsw_c64 av = acol[row2 * 6];
                            acc[row2].re += av.re * xv.re - av.im * xv.im;
                            acc[row2].im += av.re * xv.im + av.im * xv.re;
                        }
                    }
                    for (row2 = 0; row2 < 6; ++row2) {
                        int orow = cbase + row2;
                        qsw_c64 val;
                        if (a->clover_fuse == 2) {
                            const qsw_c64 *svp = (const qsw_c64 *)ldm_svec;
                            const qsw_c64 sv = svp[orow * span + s2];
                            float sc = (float)a->clover_scale;
                            val.re = sv.re - sc * acc[row2].re;
                            val.im = sv.im - sc * acc[row2].im;
                        } else if (a->clover_fuse == 3) {
                            /* out = clover * src_vec - scale * dslash:
                             * acc is clover*src_vec, lx is dslash result. */
                            const qsw_c64 dv = lx[orow * span + s2];
                            float sc = (float)a->clover_scale;
                            val.re = acc[row2].re - sc * dv.re;
                            val.im = acc[row2].im - sc * dv.im;
                        } else {
                            val = acc[row2];
                        }
                        lx[orow * span + s2] = val;
                    }
                }
            }
        }
        if (qsw_dma_rows_put(out_b + base_tile * elem, ldm_out,
                             HS, 12, span, elem) != 0) {
            a->error = 1; return;
        }
    }
    }
}
#undef DSLASH_TILED_MR_RECON_OR_GENERAL
