/*
 * DEPRECATED (2026-12-26): upstream Strict-MG is deprecated per user
 * instruction; no longer ported/aligned to pyqsw; historical code kept frozen
 * (sync matrix N/A). Active taskbook: logs/v20261226.txt.
 * qsw_mg_strict_join_ldm.h — LDM/DMA join of two compact checkerboard parity
 * fields into a full Strict-MG field `[E,X,Y,Z,T]`.
 *
 * Included twice from qsw_slave.c (c128 and c64); the includer defines
 * SJOIN_LDM_NAME, SJOIN_LDM_T, SJOIN_LDM_GET, SJOIN_LDM_SET.
 *
 * target holds parity `target_parity`; other holds the opposite parity.  For
 * each full site the selected parity picks target[component*half_vol +
 * spatial*Ht + t/2], otherwise other[...].
 */
static void SJOIN_LDM_NAME(QswMgStrictJoinArgs *a, int tid)
{
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int Ht = T / 2;
    const int64_t spatial_count = (int64_t)X * Y * Z;
    const int64_t vol = spatial_count * T;
    const int64_t half_vol = spatial_count * Ht;
    const int elem = (int)sizeof(SJOIN_LDM_T);
    const SJOIN_LDM_T *target = (const SJOIN_LDM_T *)a->target;
    const SJOIN_LDM_T *other = (const SJOIN_LDM_T *)a->other;
    SJOIN_LDM_T *fout = (SJOIN_LDM_T *)a->full_out;
    SJOIN_LDM_T *tbuf = (SJOIN_LDM_T *)qsw_ldm_pool;
    SJOIN_LDM_T *obuf = tbuf + (int64_t)E * Ht;
    SJOIN_LDM_T *outbuf = obuf + (int64_t)E * Ht;
    int64_t spatial;
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0 || (T & 1)) {
        a->error = 2;
        return;
    }
    if ((int64_t)(2 * E * Ht + E * T) * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    for (spatial = tid; spatial < spatial_count; spatial += 64) {
        int z = (int)(spatial % Z);
        int y = (int)((spatial / Z) % Y);
        int x = (int)(spatial / ((int64_t)Y * Z));
        int comp, t;
        int64_t base = spatial * T;
        if (qsw_dma_rows_get(tbuf,
                             (const char *)target + spatial * Ht * elem,
                             half_vol, E, Ht, elem) != 0 ||
            qsw_dma_rows_get(obuf,
                             (const char *)other + spatial * Ht * elem,
                             half_vol, E, Ht, elem) != 0) {
            a->error = 1;
            return;
        }
        for (comp = 0; comp < E; ++comp) {
            for (t = 0; t < T; ++t) {
                int par = (x + y + z + t) & 1;
                int th = t / 2;
                SJOIN_LDM_T *src = (par == a->target_parity)
                    ? &tbuf[(int64_t)comp * Ht + th]
                    : &obuf[(int64_t)comp * Ht + th];
                SJOIN_LDM_SET(&outbuf[(int64_t)comp * T + t],
                              SJOIN_LDM_GET(src));
            }
        }
        if (qsw_dma_rows_put((char *)fout + base * elem, outbuf,
                             vol, E, T, elem) != 0) {
            a->error = 1;
            return;
        }
    }
}
