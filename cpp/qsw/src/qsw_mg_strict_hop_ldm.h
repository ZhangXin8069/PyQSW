/*
 * DEPRECATED (2026-12-26): upstream Strict-MG is deprecated per user
 * instruction; no longer ported/aligned to pyqsw; historical code kept frozen
 * (sync matrix N/A). Active taskbook: logs/v20261226.txt.
 * qsw_mg_strict_hop_ldm.h — LDM/DMA compact parity hopping for Strict-MG
 * prepare/reconstruct/matpc.
 *
 * Included twice from qsw_slave.c (c128 and c64); the includer defines
 * SHOP_LDM_NAME, SHOP_LDM_T, SHOP_LDM_GET, SHOP_LDM_SET.
 *
 * Inputs are compact fields of parity 1-target_parity, output/base are
 * compact fields of parity target_parity.  Links use the full-site layout
 * [2][4][E][E][X,Y,Z,T]; forward links are read at q, backward links at q-mu
 * with transposed indices and conjugated, matching strict_hopping_parity_*.
 * When base_present is set, out = base - H in; otherwise out = H in.
 *
 * Each slave owns spatial (x,y,z) blocks.  LDM holds the E-component compact
 * input over Ht times, neighbor compact slices, forward/backward link rows
 * and the output row.  Temporal shifts fold within the compact center input
 * using th_f=(th+bit)%Ht and th_b=(th+bit-1+Ht)%Ht.
 */
static void SHOP_LDM_NAME(QswMgStrictHopArgs *a, int tid)
{
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int Ht = T / 2;
    const int64_t spatial_count = (int64_t)X * Y * Z;
    const int64_t vol = spatial_count * T;
    const int64_t half_vol = spatial_count * Ht;
    const int elem = (int)sizeof(SHOP_LDM_T);
    const SHOP_LDM_T *links = (const SHOP_LDM_T *)a->links;
    const SHOP_LDM_T *in = (const SHOP_LDM_T *)a->in;
    const SHOP_LDM_T *base = (const SHOP_LDM_T *)a->base;
    SHOP_LDM_T *out = (SHOP_LDM_T *)a->out;
    SHOP_LDM_T *center = (SHOP_LDM_T *)qsw_ldm_pool;
    SHOP_LDM_T *fwd = center + (int64_t)E * Ht;
    SHOP_LDM_T *bwd = fwd + (int64_t)E * Ht;
    SHOP_LDM_T *hop0 = bwd + (int64_t)E * Ht;
    SHOP_LDM_T *hop1 = hop0 + (int64_t)E * T;
    SHOP_LDM_T *outrow = hop1 + (int64_t)E * T;
    int64_t spatial;
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0 || (T & 1)) {
        a->error = 2;
        return;
    }
    if ((int64_t)(3 * E * Ht + 2 * E * T + Ht) * elem >
        QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    for (spatial = tid; spatial < spatial_count; spatial += 64) {
        int z = (int)(spatial % Z);
        int y = (int)((spatial / Z) % Y);
        int x = (int)(spatial / ((int64_t)Y * Z));
        int sp_par = (x + y + z) & 1;
        int bit = a->target_parity ^ sp_par;
        int64_t base_sp = spatial * T;
        int eo, dim, e, th;
        if (qsw_dma_rows_get(center,
                             (const char *)in + spatial * Ht * elem,
                             half_vol, E, Ht, elem) != 0) {
            a->error = 1;
            return;
        }
        for (eo = 0; eo < E; ++eo) {
            for (th = 0; th < Ht; ++th) {
                SHOP_LDM_T zero;
                zero.re = 0.0;
                zero.im = 0.0;
                outrow[th] = zero;
            }
            for (dim = 0; dim < 3; ++dim) {
                int fx = x, fy = y, fz = z;
                int bx = x, by = y, bz = z;
                int64_t fsp, bsp;
                int64_t hop_f_off, hop_b_off;
                if (dim == 0) {
                    fx = (x + 1 == X) ? 0 : x + 1;
                    bx = (x == 0) ? X - 1 : x - 1;
                } else if (dim == 1) {
                    fy = (y + 1 == Y) ? 0 : y + 1;
                    by = (y == 0) ? Y - 1 : y - 1;
                } else {
                    fz = (z + 1 == Z) ? 0 : z + 1;
                    bz = (z == 0) ? Z - 1 : z - 1;
                }
                fsp = ((int64_t)(fx * Y + fy) * Z + fz);
                bsp = ((int64_t)(bx * Y + by) * Z + bz);
                if (qsw_dma_rows_get(fwd,
                                     (const char *)in + fsp * Ht * elem,
                                     half_vol, E, Ht, elem) != 0 ||
                    qsw_dma_rows_get(bwd,
                                     (const char *)in + bsp * Ht * elem,
                                     half_vol, E, Ht, elem) != 0) {
                    a->error = 1;
                    return;
                }
                hop_f_off = (((int64_t)(0 * 4 + dim) * E + eo) * E) * vol +
                            base_sp;
                if (qsw_dma_rows_get(hop0,
                                     (const char *)links + hop_f_off * elem,
                                     vol, E, T, elem) != 0) {
                    a->error = 1;
                    return;
                }
                hop_b_off = ((((int64_t)(1 * 4 + dim) * E * E) + eo) * vol) +
                            bsp * T;
                if (qsw_dma_rows_get(hop1,
                                     (const char *)links + hop_b_off * elem,
                                     (int64_t)E * vol, E, T, elem) != 0) {
                    a->error = 1;
                    return;
                }
                for (th = 0; th < Ht; ++th) {
                    int t = 2 * th + bit;
                    qsw_acc sum = SHOP_LDM_GET(&outrow[th]);
                    for (e = 0; e < E; ++e) {
                        qsw_acc h0 = SHOP_LDM_GET(
                            &hop0[(int64_t)e * T + t]);
                        qsw_acc h1 = SHOP_LDM_GET(
                            &hop1[(int64_t)e * T + t]);
                        qsw_acc fp = SHOP_LDM_GET(
                            &fwd[(int64_t)e * Ht + th]);
                        qsw_acc fm = SHOP_LDM_GET(
                            &bwd[(int64_t)e * Ht + th]);
                        sum = st_add(sum, st_mul(h0, fp));
                        sum = st_add(sum, st_mul(st_conj(h1), fm));
                    }
                    SHOP_LDM_SET(&outrow[th], sum);
                }
            }
            {
                int64_t hop_f_off =
                    (((int64_t)(0 * 4 + 3) * E + eo) * E) * vol + base_sp;
                int64_t hop_b_off =
                    ((((int64_t)(1 * 4 + 3) * E * E) + eo) * vol) + base_sp;
                if (qsw_dma_rows_get(hop0,
                                     (const char *)links + hop_f_off * elem,
                                     vol, E, T, elem) != 0 ||
                    qsw_dma_rows_get(hop1,
                                     (const char *)links + hop_b_off * elem,
                                     (int64_t)E * vol, E, T, elem) != 0) {
                    a->error = 1;
                    return;
                }
                for (th = 0; th < Ht; ++th) {
                    int t = 2 * th + bit;
                    int tb_time = (t == 0) ? T - 1 : t - 1;
                    int th_f = (th + bit) % Ht;
                    int th_b = (th + bit + Ht - 1) % Ht;
                    qsw_acc sum = SHOP_LDM_GET(&outrow[th]);
                    for (e = 0; e < E; ++e) {
                        qsw_acc h0 = SHOP_LDM_GET(
                            &hop0[(int64_t)e * T + t]);
                        qsw_acc h1 = SHOP_LDM_GET(
                            &hop1[(int64_t)e * T + tb_time]);
                        qsw_acc fp = SHOP_LDM_GET(
                            &center[(int64_t)e * Ht + th_f]);
                        qsw_acc fm = SHOP_LDM_GET(
                            &center[(int64_t)e * Ht + th_b]);
                        sum = st_add(sum, st_mul(h0, fp));
                        sum = st_add(sum, st_mul(st_conj(h1), fm));
                    }
                    SHOP_LDM_SET(&outrow[th], sum);
                }
            }
            if (a->base_present) {
                if (qsw_dma_rows_get(
                        fwd,
                        (const char *)base +
                            ((int64_t)eo * half_vol + spatial * Ht) * elem,
                        Ht, 1, Ht, elem) != 0) {
                    a->error = 1;
                    return;
                }
                for (th = 0; th < Ht; ++th) {
                    qsw_acc sv = SHOP_LDM_GET(&outrow[th]);
                    qsw_acc bv = SHOP_LDM_GET(&fwd[th]);
                    SHOP_LDM_SET(&outrow[th], st_sub(bv, sv));
                }
            }
            if (qsw_dma_rows_put(
                    (char *)out +
                        ((int64_t)eo * half_vol + spatial * Ht) * elem,
                    outrow, Ht, 1, Ht, elem) != 0) {
                a->error = 1;
                return;
            }
        }
    }
}
