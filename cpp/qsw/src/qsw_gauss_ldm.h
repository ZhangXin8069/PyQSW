/*
 * qsw_gauss_ldm.h — internal template include for the LDM/DMA Gauss SU(3)
 * gauge generation kernel.
 *
 * Included twice from qsw_slave.c (c128 and c64); the includer defines
 * GAUSS_LDM_NAME, GAUSS_LDM_T, GAUSS_LDM_SET.
 *
 * Each slave core processes spatial (x,y,z) blocks, generates all 72 link
 * component rows (2 parities x 4 directions x 9 entries) over all Ht t2 values
 * into LDM, and writes the whole block back to the compact gauge tensor with
 * one strided CRTS DMA instead of scalar per-component stores.  The generated
 * values are bit-identical to the direct kernel because gg_make_su3 receives
 * the same global site/parity/direction arguments.
 *
 * LDM footprint: 72*Ht complex entries; requires 72*Ht*sizeof(T) <= 96 KiB
 * (c128 Ht <= 85, c64 Ht <= 170). Larger T falls back to the direct kernel.
 */
static void GAUSS_LDM_NAME(QswGaussArgs *a, int tid)
{
    const int X = a->dims[0], Y = a->dims[1];
    const int Z = a->dims[2], Tdim = a->dims[3];
    const int Ht = Tdim / 2;
    const int64_t HS = a->half_sites;
    const int elem = (int)sizeof(GAUSS_LDM_T);
    const double sigma = a->sigma;
    const uint64_t seed = a->seed;
    const uint64_t GY = (uint64_t)a->grid[1] * (uint64_t)Y;
    const uint64_t GZ = (uint64_t)a->grid[2] * (uint64_t)Z;
    const uint64_t GT = (uint64_t)a->grid[3] * (uint64_t)Tdim;
    GAUSS_LDM_T *G = (GAUSS_LDM_T *)qsw_ldm_pool;
    char *out_b = (char *)a->gauge;
    int64_t nblk = (int64_t)X * Y * Z;
    int64_t blk;
    if (Ht <= 0) {
        a->error = 2;
        return;
    }
    if ((int64_t)72 * Ht * elem > QSW_LDM_POOL_BYTES) {
        a->error = 2;
        return;
    }
    for (blk = tid; blk < nblk; blk += 64) {
        int z = (int)(blk % Z);
        int64_t rem = blk / Z;
        int y = (int)(rem % Y);
        int x = (int)(rem / Y);
        int64_t base = ((int64_t)((x * Y + y) * Z + z)) * Ht;
        uint64_t gx = (uint64_t)(a->coord[0] * X + x);
        uint64_t gy = (uint64_t)(a->coord[1] * Y + y);
        uint64_t gz = (uint64_t)(a->coord[2] * Z + z);
        int parity, t2, dir, r, c;
        for (parity = 0; parity < 2; ++parity) {
            for (t2 = 0; t2 < Ht; ++t2) {
                int local_t = 2 * t2 + (((x + y + z) & 1) ^ parity);
                uint64_t gt = (uint64_t)(a->coord[3] * Tdim + local_t);
                uint64_t gsite = (((gx * GY + gy) * GZ + gz) * GT + gt);
                for (dir = 0; dir < 4; ++dir) {
                    qsw_acc matrix[9];
                    gg_make_su3(seed, gsite, parity, dir, sigma, matrix);
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            int64_t slot = (int64_t)(parity * 36 +
                                                     (r * 3 + c) * 4 + dir);
                            GAUSS_LDM_SET(&G[slot * Ht + t2],
                                          matrix[r * 3 + c]);
                        }
                    }
                }
            }
        }
        if (qsw_dma_rows_put(out_b + base * elem, G, HS, 72, Ht, elem) != 0) {
            a->error = 1;
            return;
        }
    }
}
