/*
 * DEPRECATED (2026-12-26): upstream Strict-MG is deprecated per user
 * instruction; no longer ported/aligned to pyqsw; historical code kept frozen
 * (sync matrix N/A). Active taskbook: logs/v20261227.txt.
 * qsw_mg_strict_onsite_ldm.h — LDM/DMA full-field to compact-parity onsite
 * transform used by Strict-MG prepare/reconstruct.
 *
 * Included twice from qsw_slave.c (c128 and c64); the includer defines
 * SONS_LDM_NAME, SONS_LDM_T, SONS_LDM_GET, SONS_LDM_SET.
 *
 * Input full field  [E][X,Y,Z,T]
 * Onsite          [onsite_index][E][E][X,Y,Z,T]
 * Output compact    [E][X,Y,Z,T/2] for the selected checkerboard parity,
 *                   compact half-site order: half_site = spatial*(T/2)+t/2,
 *                   t = 2*th + (parity ^ ((x+y+z)&1)).
 *
 * Each slave owns spatial (x,y,z) blocks.  The E-component full spinor over
 * all T times is staged once in LDM; per output row the onsite matrix rows
 * over E inputs are streamed in, the Ht parity-selected outputs are contracted
 * and written with one contiguous DMA.
 */
static void SONS_LDM_NAME(QswMgStrictOnsiteArgs *a, int tid)
{
    const int E = a->E;
    const int X = a->X, Y = a->Y, Z = a->Z, T = a->T;
    const int Ht = T / 2;
    const int64_t spatial_count = (int64_t)X * Y * Z;
    const int64_t vol = spatial_count * T;
    const int64_t half_vol = spatial_count * Ht;
    const int elem = (int)sizeof(SONS_LDM_T);
    const SONS_LDM_T *fin = (const SONS_LDM_T *)a->full_in;
    const SONS_LDM_T *onsite = (const SONS_LDM_T *)a->onsite;
    SONS_LDM_T *cout = (SONS_LDM_T *)a->compact_out;
    SONS_LDM_T *center = (SONS_LDM_T *)qsw_ldm_pool;
    SONS_LDM_T *onbuf = center + (int64_t)E * T;
    SONS_LDM_T *outrow = onbuf + (int64_t)E * T;
    int64_t spatial;
    if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || T <= 0 || (T & 1)) {
        a->error = 2;
        return;
    }
    if ((int64_t)(2 * E * T + Ht) * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    for (spatial = tid; spatial < spatial_count; spatial += 64) {
        int z = (int)(spatial % Z);
        int y = (int)((spatial / Z) % Y);
        int x = (int)(spatial / ((int64_t)Y * Z));
        int64_t base = spatial * T;
        int sp_par = (x + y + z) & 1;
        int bit = a->parity ^ sp_par;
        int eo, col, th;
        if (qsw_dma_rows_get(center, (const char *)fin + base * elem,
                             vol, E, T, elem) != 0) {
            a->error = 1;
            return;
        }
        for (eo = 0; eo < E; ++eo) {
            int64_t on_off =
                ((((int64_t)a->onsite_index * E + eo) * E) * vol) + base;
            if (qsw_dma_rows_get(onbuf,
                                 (const char *)onsite + on_off * elem,
                                 vol, E, T, elem) != 0) {
                a->error = 1;
                return;
            }
            for (th = 0; th < Ht; ++th) {
                int t = 2 * th + bit;
                qsw_acc sum = st_make(0.0, 0.0);
                for (col = 0; col < E; ++col) {
                    qsw_acc ov = SONS_LDM_GET(
                        &onbuf[(int64_t)col * T + t]);
                    qsw_acc iv = SONS_LDM_GET(
                        &center[(int64_t)col * T + t]);
                    sum = st_add(sum, st_mul(ov, iv));
                }
                SONS_LDM_SET(&outrow[th], sum);
            }
            if (qsw_dma_rows_put(
                    (char *)cout +
                        ((int64_t)eo * half_vol + spatial * Ht) * elem,
                    outrow, Ht, 1, Ht, elem) != 0) {
                a->error = 1;
                return;
            }
        }
    }
}
