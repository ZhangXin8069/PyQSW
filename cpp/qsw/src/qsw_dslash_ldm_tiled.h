/*
 * qsw_dslash_ldm_tiled.h — z-tiled LDM/DMA Wilson hopping kernel.
 *
 * Included twice from qsw_slave.c (c128/c64).  The includer defines:
 *   DSLASH_TILED_NAME, DSLASH_TILE_T, DSLASH_TILE_HOP, DSLASH_TILE_RECON
 *
 * The existing compact layout keeps all Ht time slices of a spatial site
 * contiguous per channel, and consecutive z sites are contiguous.  This
 * kernel processes a tile of TZ consecutive z sites together so every DMA
 * transfers TZ*Ht elements per channel (up to ~8-16x longer segments than the
 * single-site kernel), while the same 96 KiB LDM pool holds output, source
 * and gauge tiles.
 */
#define DSLASH_TILED_RECON_OR_GENERAL(gaddr, len)                               \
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
    int tz = max_span / (Ht > 0 ? Ht : 1);
    int span;
    int nzt;
    T *ldm_out = (T *)qsw_ldm_pool;
    T *ldm_src = (T *)(qsw_ldm_pool + QSW_LDM_BUF_BYTES);
    T *ldm_g = (T *)(qsw_ldm_pool + 2 * QSW_LDM_BUF_BYTES);
    const T *in = (const T *)a->in;
    const T *gauge = (const T *)a->gauge;
    T *out = (T *)a->out;
    const char *in_b = (const char *)in;
    const char *g_b = (const char *)gauge;
    char *out_b = (char *)out;
    int64_t nblk;
    int64_t blk;
    if (Ht <= 0 || tz < 2) { a->error = 2; return; }
    if (tz > Z) tz = Z;
    while (tz > 1 && (Z % tz) != 0) --tz;
    if (tz < 2) { a->error = 2; return; }
    span = tz * Ht;
    if (span > max_span || 9 * span * elem > QSW_LDM_BUF_BYTES) {
        a->error = 2;
        return;
    }
    nzt = Z / tz;
    nblk = (int64_t)X * Y * nzt;
    for (blk = tid; blk < nblk; blk += 64) {
        int zt = (int)(blk % nzt);
        int64_t rem = blk / nzt;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int z0 = zt * tz;
        int64_t base_tile = ((int64_t)(x * Y + y) * Z + z0) * Ht;
        int d, zl, i;
        for (i = 0; i < 12 * span; ++i) {
            ldm_out[i].re = 0;
            ldm_out[i].im = 0;
        }
        /* Spatial x and y directions share the same tile indexing. */
        for (d = 0; d < 2; ++d) {
            int dim = (d == 0) ? X : Y;
            int cur = (d == 0) ? x : y;
            int n[2];
            int j;
            /* forward hop */
            n[0] = x; n[1] = y;
            if (cur + 1 < dim) {
                n[d] = cur + 1;
            } else {
                n[d] = 0;
            }
            {
                int wrapped = (cur + 1 >= dim);
                int sign = wrapped ? a->phase[d] : 1;
                int64_t nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                int64_t go = ((int64_t)(target * 36 + d) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1;
                    return;
                }
                DSLASH_TILED_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, d, 0,
                                     gs_f, sign, ldm_out, span,
                                     0, 0, 0, span);
            }
            /* backward hop */
            if (cur > 0) {
                n[d] = cur - 1;
            } else {
                n[d] = dim - 1;
            }
            {
                int wrapped = (cur == 0);
                int sign = wrapped ? a->phase[d] : 1;
                int64_t nb_base = ((int64_t)(n[0] * Y + n[1]) * Z + z0) * Ht;
                int64_t go = ((int64_t)(source * 36 + d) * HS + nb_base);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1;
                    return;
                }
                DSLASH_TILED_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, d, 1,
                                     gs_b, sign, ldm_out, span,
                                     0, 0, 0, span);
            }
            (void)j;
        }
        /* z forward hop: neighbor range is shifted by one z site. */
        {
            int64_t own_xy = ((int64_t)(x * Y + y) * Z);
            if (z0 + tz < Z) {
                int64_t nb_base = (own_xy + z0 + 1) * Ht;
                int64_t go = ((int64_t)(target * 36 + 2) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1;
                    return;
                }
                DSLASH_TILED_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 2, 0,
                                     gs_f, 1, ldm_out, span,
                                     0, 0, 0, span);
            } else {
                int s1 = (tz - 1) * Ht;
                int64_t gbase = own_xy * Ht;
                int64_t go = ((int64_t)(target * 36 + 2) * HS + base_tile);
                if (qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1;
                    return;
                }
                DSLASH_TILED_RECON_OR_GENERAL(g_b + go * elem, span);
                if (s1 > 0) {
                    int64_t nb_base = (own_xy + z0 + 1) * Ht;
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, s1, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, s1, ldm_g, span, 2, 0,
                                         gs_f, 1, ldm_out, span,
                                         0, 0, 0, s1);
                }
                {
                    int64_t nb_base = own_xy * Ht;
                    int sign = a->phase[2];
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, Ht, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    {
                        int off = (tz - 1) * Ht;
                        DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, span, 2, 0,
                                             gs_f, sign, ldm_out, span,
                                             0, off, off, Ht);
                    }
                }
                (void)gbase;
            }
        }
        /* z backward hop */
        {
            int64_t own_xy = ((int64_t)(x * Y + y) * Z);
            if (z0 > 0) {
                int64_t nb_base = (own_xy + z0 - 1) * Ht;
                int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                     HS, 12, span, elem) != 0 ||
                    qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                     4 * HS, 6, span, elem) != 0) {
                    a->error = 1;
                    return;
                }
                DSLASH_TILED_RECON_OR_GENERAL(g_b + go * elem, span);
                DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 2, 1,
                                     gs_b, 1, ldm_out, span,
                                     0, 0, 0, span);
            } else {
                int s1 = (tz - 1) * Ht;
                if (s1 > 0) {
                    int64_t nb_base = own_xy * Ht;
                    int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, s1, elem) != 0 ||
                        qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                         4 * HS, 6, s1, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    DSLASH_TILED_RECON_OR_GENERAL(g_b + go * elem, s1);
                    DSLASH_TILE_HOP_SPAN(ldm_src, s1, ldm_g, s1, 2, 1,
                                         gs_b, 1, ldm_out, span,
                                         0, 0, Ht, s1);
                }
                {
                    int64_t nb_base = (own_xy + Z - 1) * Ht;
                    int64_t go = ((int64_t)(source * 36 + 2) * HS + nb_base);
                    int sign = a->phase[2];
                    if (qsw_dma_rows_get(ldm_src, in_b + nb_base * elem,
                                         HS, 12, Ht, elem) != 0 ||
                        qsw_dma_rows_get(ldm_g, g_b + go * elem,
                                         4 * HS, 6, Ht, elem) != 0) {
                        a->error = 1;
                        return;
                    }
                    DSLASH_TILED_RECON_OR_GENERAL(g_b + go * elem, Ht);
                    DSLASH_TILE_HOP_SPAN(ldm_src, Ht, ldm_g, Ht, 2, 1,
                                         gs_b, sign, ldm_out, span,
                                         0, 0, 0, Ht);
                }
            }
        }
        /* time direction: source/gauge live in the same spatial tile. */
        {
            int64_t gof = ((int64_t)(target * 36 + 3) * HS + base_tile);
            int64_t gob = ((int64_t)(source * 36 + 3) * HS + base_tile);
            if (qsw_dma_rows_get(ldm_src, in_b + base_tile * elem,
                                 HS, 12, span, elem) != 0 ||
                qsw_dma_rows_get(ldm_g, g_b + gof * elem,
                                 4 * HS, 6, span, elem) != 0) {
                a->error = 1;
                return;
            }
            DSLASH_TILED_RECON_OR_GENERAL(g_b + gof * elem, span);
            for (zl = 0; zl < tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 0) {
                    DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 3, 0,
                                         gs_f, 1, ldm_out, span,
                                         off, off, off, Ht);
                } else {
                    if (Ht > 1) {
                        DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 3, 0,
                                             gs_f, 1, ldm_out, span,
                                             off + 1, off, off, Ht - 1);
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 3, 0,
                                         gs_f, a->phase[3], ldm_out, span,
                                         off, off + Ht - 1, off + Ht - 1, 1);
                }
            }
            if (qsw_dma_rows_get(ldm_g, g_b + gob * elem,
                                 4 * HS, 6, span, elem) != 0) {
                a->error = 1;
                return;
            }
            DSLASH_TILED_RECON_OR_GENERAL(g_b + gob * elem, span);
            for (zl = 0; zl < tz; ++zl) {
                int z = z0 + zl;
                int b = ((x + y + z) & 1) ^ target;
                int off = zl * Ht;
                if (b == 1) {
                    DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 3, 1,
                                         gs_b, 1, ldm_out, span,
                                         off, off, off, Ht);
                } else {
                    if (Ht > 1) {
                        DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 3, 1,
                                             gs_b, 1, ldm_out, span,
                                             off, off, off + 1, Ht - 1);
                    }
                    DSLASH_TILE_HOP_SPAN(ldm_src, span, ldm_g, span, 3, 1,
                                         gs_b, a->phase[3], ldm_out, span,
                                         off + Ht - 1, off + Ht - 1, off, 1);
                }
            }
        }
        if (qsw_dma_rows_put(out_b + base_tile * elem, ldm_out,
                             HS, 12, span, elem) != 0) {
            a->error = 1;
            return;
        }
    }
}

#undef DSLASH_TILED_RECON_OR_GENERAL
