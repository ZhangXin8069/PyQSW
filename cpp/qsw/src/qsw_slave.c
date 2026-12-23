/*
 * qsw_slave.c — SW slave-core Wilson hopping (bare dslash) and linear-algebra
 * kernels for pyqsw.qsw.
 *
 * Dslash implements the unnormalised hopping sum used by the QCU family:
 *
 *   H psi(x) = sum_mu [ (1 - gamma_mu) U_mu(x) psi(x+mu)
 *                     + (1 + gamma_mu) U_mu(x-mu)^dag psi(x-mu) ]
 *
 * on the parity-compressed canonical layout (target parity selected by
 * params[_PARITY_]); the input/output arrays hold one compact parity
 * (12 components per half-site).  The gauge link is stored by its site parity
 * in [2,3,3,4,X,Y,Z,T/2] format.
 *
 * A dagger request swaps the gamma signs (H_dag = gamma5 H gamma5) while
 * keeping the gauge links in place.  This is the adjoint operator used by the
 * normal-equation CG companion.
 *
 * The site-to-time mapping is t = 2*t2 + (((x+y+z)&1) ^ parity).  Spatial hops
 * keep t2 unchanged; temporal hops shift t2 by the target parity bit so the
 * neighbouring site belongs to the complementary parity.  A hop wrapping the
 * global boundary is multiplied by the per-direction phase (+1/-1) decoded
 * from set_ptrs[100].
 *
 * In addition to dslash, the file provides:
 *   - qsw_vec_slave: element-wise complex vector updates (modes in QswVecArgs)
 *   - qsw_dot_slave: conjugate dot-product partial sums (64 partials)
 */
#include <crts.h>
#include <string.h>

#include "qsw_internal.h"

/* Gamma transform from KUPL/QCU's spinor basis:
 *   sign = +1 -> (1 - gamma_dir), sign = -1 -> (1 + gamma_dir).
 * Directions: 0=x, 1=y, 2=z, 3=t. */
#define DEFINE_GAMMA_FUNC(NAME, T)                                              \
static void NAME(int dir, int sign, const T v[4], T h[4])                       \
{                                                                               \
    switch (dir) {                                                              \
        case 0:                                                                 \
            h[0].re = v[0].re + sign * v[3].im;                                 \
            h[0].im = v[0].im - sign * v[3].re;                                 \
            h[1].re = v[1].re + sign * v[2].im;                                 \
            h[1].im = v[1].im - sign * v[2].re;                                 \
            h[2].re = v[2].re - sign * v[1].im;                                 \
            h[2].im = v[2].im + sign * v[1].re;                                 \
            h[3].re = v[3].re - sign * v[0].im;                                 \
            h[3].im = v[3].im + sign * v[0].re;                                 \
            break;                                                              \
        case 1:                                                                 \
            h[0].re = v[0].re + sign * v[3].re;                                 \
            h[0].im = v[0].im + sign * v[3].im;                                 \
            h[1].re = v[1].re - sign * v[2].re;                                 \
            h[1].im = v[1].im - sign * v[2].im;                                 \
            h[2].re = v[2].re - sign * v[1].re;                                 \
            h[2].im = v[2].im - sign * v[1].im;                                 \
            h[3].re = v[3].re + sign * v[0].re;                                 \
            h[3].im = v[3].im + sign * v[0].im;                                 \
            break;                                                              \
        case 2:                                                                 \
            h[0].re = v[0].re + sign * v[2].im;                                 \
            h[0].im = v[0].im - sign * v[2].re;                                 \
            h[1].re = v[1].re - sign * v[3].im;                                 \
            h[1].im = v[1].im + sign * v[3].re;                                 \
            h[2].re = v[2].re - sign * v[0].im;                                 \
            h[2].im = v[2].im + sign * v[0].re;                                 \
            h[3].re = v[3].re + sign * v[1].im;                                 \
            h[3].im = v[3].im - sign * v[1].re;                                 \
            break;                                                              \
        default:                                                                \
            h[0].re = v[0].re - sign * v[2].re;                                 \
            h[0].im = v[0].im - sign * v[2].im;                                 \
            h[1].re = v[1].re - sign * v[3].re;                                 \
            h[1].im = v[1].im - sign * v[3].im;                                 \
            h[2].re = v[2].re - sign * v[0].re;                                 \
            h[2].im = v[2].im - sign * v[0].im;                                 \
            h[3].re = v[3].re - sign * v[1].re;                                 \
            h[3].im = v[3].im - sign * v[1].im;                                 \
            break;                                                              \
    }                                                                           \
}

/* Add one directed hop contribution:
 *   transported[spin,row] = sum_col link[row,col] * src[spin,col]
 *   result[spin,color]   += hop_sign * gamma_transform(transported)
 * "dagger" conjugates/transposes the gauge link in place.  Source and gauge
 * strides are separate so the same kernel serves local fields (stride HS) and
 * face halo buffers (component-major [12][face_sites], stride face_sites). */
#define DEFINE_HOP_FUNC(NAME, T, GAMMA)                                         \
static void NAME(const T *src, int64_t src_site, int64_t src_stride,            \
                 const T *gauge, int64_t gauge_site, int64_t gauge_stride,      \
                 int parity, int dir, int dagger, int gamma_sign, int hop_sign, \
                 T result[12])                                                  \
{                                                                               \
    T transported[12];                                                          \
    T h[4];                                                                     \
    int spin, row, col, color;                                                  \
    for (spin = 0; spin < 4; ++spin) {                                          \
        for (row = 0; row < 3; ++row) {                                         \
            T sum;                                                              \
            sum.re = 0;                                                         \
            sum.im = 0;                                                         \
            for (col = 0; col < 3; ++col) {                                     \
                int ridx = dagger ? col * 12 + row * 4 : row * 12 + col * 4;    \
                const T *u = gauge +                                            \
                    (int64_t)(parity * 36 + ridx + dir) * gauge_stride +        \
                        gauge_site;                                             \
                const T *v = src +                                              \
                    (int64_t)(spin * 3 + col) * src_stride + src_site;          \
                T e = *u;                                                       \
                T p;                                                            \
                if (dagger) e.im = -e.im;                                       \
                p.re = e.re * v->re - e.im * v->im;                             \
                p.im = e.re * v->im + e.im * v->re;                             \
                sum.re += p.re;                                                 \
                sum.im += p.im;                                                 \
            }                                                                   \
            transported[spin * 3 + row] = sum;                                  \
        }                                                                       \
    }                                                                           \
    for (color = 0; color < 3; ++color) {                                       \
        T v[4];                                                                 \
        for (spin = 0; spin < 4; ++spin) {                                      \
            v[spin] = transported[spin * 3 + color];                            \
        }                                                                       \
        GAMMA(dir, gamma_sign, v, h);                                           \
        for (spin = 0; spin < 4; ++spin) {                                      \
            result[spin * 3 + color].re += hop_sign * h[spin].re;               \
            result[spin * 3 + color].im += hop_sign * h[spin].im;               \
        }                                                                       \
    }                                                                           \
}

#define DEFINE_DSLASH_RUN(NAME, T, HOP)                                         \
static void NAME(QswDslashArgs *a, int tid)                               \
{                                                                               \
    const int X = a->dims[0], Y = a->dims[1], Z = a->dims[2];                   \
    const int Tdim = a->dims[3];                                                \
    const int Ht = Tdim / 2;                                                    \
    const int target = a->parity;                                               \
    const int source = 1 - target;                                              \
    const int gs_f = a->dagger ? -1 : 1;                                        \
    const int gs_b = -gs_f;                                                     \
    const int64_t HS = a->half_sites;                                           \
    const int Gx = a->grid[0], Gy = a->grid[1];                                 \
    const int Gz = a->grid[2], Gt = a->grid[3];                                 \
    const int any_grid = (Gx > 1) || (Gy > 1) || (Gz > 1) || (Gt > 1);          \
    const int do_send = (a->halo_phase != 2) && any_grid;                       \
    const int do_compute = (a->halo_phase != 1);                                \
    const int64_t face_sites[4] = {                                             \
        (int64_t)Y * Z * Ht, (int64_t)X * Z * Ht,                               \
        (int64_t)X * Y * Ht, (int64_t)X * Y * Z                                 \
    };                                                                          \
    const int hp_fwd[4] = {                                                     \
        (Gx > 1 && a->coord[0] == Gx - 1) ? a->phase[0] : 1,                    \
        (Gy > 1 && a->coord[1] == Gy - 1) ? a->phase[1] : 1,                    \
        (Gz > 1 && a->coord[2] == Gz - 1) ? a->phase[2] : 1,                    \
        (Gt > 1 && a->coord[3] == Gt - 1) ? a->phase[3] : 1                     \
    };                                                                          \
    T *send_fwd[4];                                                             \
    T *send_bwd[4];                                                             \
    const T *recv_fwd[4];                                                       \
    const T *recv_bwd[4];                                                       \
    const T *in = (const T *)a->in;                                             \
    const T *gauge = (const T *)a->gauge;                                       \
    T *out = (T *)a->out;                                                       \
    int64_t start = (HS * tid) / 64;                                            \
    int64_t end = (HS * (tid + 1)) / 64;                                        \
    int64_t site;                                                               \
    int q;                                                                      \
    for (q = 0; q < 4; ++q) {                                                   \
        send_fwd[q] = (T *)a->send_fwd[q];                                      \
        send_bwd[q] = (T *)a->send_bwd[q];                                      \
        recv_fwd[q] = (const T *)a->recv_fwd[q];                                \
        recv_bwd[q] = (const T *)a->recv_bwd[q];                                \
    }                                                                           \
    if (a->halo_phase == 0 && any_grid) { a->error = 2; return; }               \
    for (site = start; site < end; ++site) {                                    \
        int64_t qq = site;                                                      \
        int t2 = (int)(qq % Ht);                                                \
        qq /= Ht;                                                               \
        int z = (int)(qq % Z);                                                  \
        qq /= Z;                                                                \
        int y = (int)(qq % Y);                                                  \
        qq /= Y;                                                                \
        int x = (int)qq;                                                        \
        int sm = (x + y + z) & 1;                                               \
        int b = sm ^ target;                                                    \
        int i;                                                                  \
        int64_t idx;                                                            \
        if (do_send) {                                                          \
            /* Pack raw source psi on the low faces (to rank-minus). */         \
            if (Gx > 1 && x == 0) {                                             \
                idx = ((int64_t)y * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[0][(int64_t)i * face_sites[0] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            if (Gy > 1 && y == 0) {                                             \
                idx = ((int64_t)x * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[1][(int64_t)i * face_sites[1] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            if (Gz > 1 && z == 0) {                                             \
                idx = ((int64_t)x * Y + y) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[2][(int64_t)i * face_sites[2] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            if (Gt > 1 && t2 == 0) {                                            \
                idx = ((int64_t)x * Y + y) * Z + z;                             \
                for (i = 0; i < 12; ++i)                                        \
                    send_fwd[3][(int64_t)i * face_sites[3] + idx] =             \
                        in[(int64_t)i * HS + site];                             \
            }                                                                   \
            /* High-face backward hop contribution (to rank-plus). */           \
            if (Gx > 1 && x == X - 1) {                                         \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 0, 1, gs_b,          \
                    hp_fwd[0], sb_res);                                         \
                idx = ((int64_t)y * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[0][(int64_t)i * face_sites[0] + idx] = sb_res[i];  \
            }                                                                   \
            if (Gy > 1 && y == Y - 1) {                                         \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 1, 1, gs_b,          \
                    hp_fwd[1], sb_res);                                         \
                idx = ((int64_t)x * Z + z) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[1][(int64_t)i * face_sites[1] + idx] = sb_res[i];  \
            }                                                                   \
            if (Gz > 1 && z == Z - 1) {                                         \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 2, 1, gs_b,          \
                    hp_fwd[2], sb_res);                                         \
                idx = ((int64_t)x * Y + y) * Ht + t2;                           \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[2][(int64_t)i * face_sites[2] + idx] = sb_res[i];  \
            }                                                                   \
            if (Gt > 1 && t2 == Ht - 1) {                                       \
                T sb_res[12];                                                   \
                for (i = 0; i < 12; ++i) { sb_res[i].re = 0; sb_res[i].im = 0; }\
                HOP(in, site, HS, gauge, site, HS, source, 3, 1, gs_b,          \
                    hp_fwd[3], sb_res);                                         \
                idx = ((int64_t)x * Y + y) * Z + z;                             \
                for (i = 0; i < 12; ++i)                                        \
                    send_bwd[3][(int64_t)i * face_sites[3] + idx] = sb_res[i];  \
            }                                                                   \
        }                                                                       \
        if (!do_compute) continue;                                              \
        T result[12];                                                           \
        for (i = 0; i < 12; ++i) { result[i].re = 0; result[i].im = 0; }        \
        /* direction x */                                                       \
        {                                                                       \
            int nx = x + 1;                                                     \
            if (nx < X) {                                                       \
                int64_t sf = ((int64_t)(nx * Y + y) * Z + z) * Ht + t2;         \
                HOP(in, sf, HS, gauge, site, HS, target, 0, 0, gs_f, 1, result);\
            } else if (Gx == 1) {                                               \
                int64_t sf = ((int64_t)y * Z + z) * Ht + t2;                    \
                HOP(in, sf, HS, gauge, site, HS, target, 0, 0, gs_f,            \
                    a->phase[0], result);                                       \
            }                                                                   \
            nx = x - 1;                                                         \
            if (nx >= 0) {                                                      \
                int64_t sb = ((int64_t)(nx * Y + y) * Z + z) * Ht + t2;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 0, 1, gs_b, 1, result);  \
            } else if (Gx == 1) {                                               \
                int64_t sb = ((int64_t)((X - 1) * Y + y) * Z + z) * Ht + t2;    \
                HOP(in, sb, HS, gauge, sb, HS, source, 0, 1, gs_b,              \
                    a->phase[0], result);                                       \
            }                                                                   \
        }                                                                       \
        /* direction y */                                                       \
        {                                                                       \
            int ny = y + 1;                                                     \
            if (ny < Y) {                                                       \
                int64_t sf = ((int64_t)(x * Y + ny) * Z + z) * Ht + t2;         \
                HOP(in, sf, HS, gauge, site, HS, target, 1, 0, gs_f, 1, result);\
            } else if (Gy == 1) {                                               \
                int64_t sf = ((int64_t)(x * Y) * Z + z) * Ht + t2;              \
                HOP(in, sf, HS, gauge, site, HS, target, 1, 0, gs_f,            \
                    a->phase[1], result);                                       \
            }                                                                   \
            ny = y - 1;                                                         \
            if (ny >= 0) {                                                      \
                int64_t sb = ((int64_t)(x * Y + ny) * Z + z) * Ht + t2;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 1, 1, gs_b, 1, result);  \
            } else if (Gy == 1) {                                               \
                int64_t sb = ((int64_t)(x * Y + (Y - 1)) * Z + z) * Ht + t2;    \
                HOP(in, sb, HS, gauge, sb, HS, source, 1, 1, gs_b,              \
                    a->phase[1], result);                                       \
            }                                                                   \
        }                                                                       \
        /* direction z */                                                       \
        {                                                                       \
            int nz = z + 1;                                                     \
            if (nz < Z) {                                                       \
                int64_t sf = ((int64_t)(x * Y + y) * Z + nz) * Ht + t2;         \
                HOP(in, sf, HS, gauge, site, HS, target, 2, 0, gs_f, 1, result);\
            } else if (Gz == 1) {                                               \
                int64_t sf = ((int64_t)(x * Y + y) * Z) * Ht + t2;              \
                HOP(in, sf, HS, gauge, site, HS, target, 2, 0, gs_f,            \
                    a->phase[2], result);                                       \
            }                                                                   \
            nz = z - 1;                                                         \
            if (nz >= 0) {                                                      \
                int64_t sb = ((int64_t)(x * Y + y) * Z + nz) * Ht + t2;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 2, 1, gs_b, 1, result);  \
            } else if (Gz == 1) {                                               \
                int64_t sb = ((int64_t)(x * Y + y) * Z + (Z - 1)) * Ht + t2;    \
                HOP(in, sb, HS, gauge, sb, HS, source, 2, 1, gs_b,              \
                    a->phase[2], result);                                       \
            }                                                                   \
        }                                                                       \
        /* direction t (parity fold may shift t2 by one) */                     \
        {                                                                       \
            int t2f = t2 + b;                                                   \
            if (t2f < Ht) {                                                     \
                int64_t sf = ((int64_t)(x * Y + y) * Z + z) * Ht + t2f;         \
                HOP(in, sf, HS, gauge, site, HS, target, 3, 0, gs_f, 1, result);\
            } else if (Gt == 1) {                                               \
                int t2w = t2f - Ht;                                             \
                int64_t sf = ((int64_t)(x * Y + y) * Z + z) * Ht + t2w;         \
                HOP(in, sf, HS, gauge, site, HS, target, 3, 0, gs_f,            \
                    a->phase[3], result);                                       \
            }                                                                   \
            int t2b = t2 - (1 - b);                                             \
            if (t2b >= 0) {                                                     \
                int64_t sb = ((int64_t)(x * Y + y) * Z + z) * Ht + t2b;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 3, 1, gs_b, 1, result);  \
            } else if (Gt == 1) {                                               \
                int t2w = t2b + Ht;                                             \
                int64_t sb = ((int64_t)(x * Y + y) * Z + z) * Ht + t2w;         \
                HOP(in, sb, HS, gauge, sb, HS, source, 3, 1, gs_b,              \
                    a->phase[3], result);                                       \
            }                                                                   \
        }                                                                       \
        /* Halo receive contributions (grid[d] > 1). */                         \
        if (Gx > 1) {                                                           \
            idx = ((int64_t)y * Z + z) * Ht + t2;                               \
            if (x == 0) {                                                       \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[0][(int64_t)i * face_sites[0] + idx].re, \
                    result[i].im += recv_bwd[0][(int64_t)i * face_sites[0] + idx].im; \
            }                                                                   \
            if (x == X - 1) {                                                   \
                HOP(recv_fwd[0], idx, face_sites[0], gauge, site, HS, target, 0,\
                    0, gs_f, hp_fwd[0], result);                                \
            }                                                                   \
        }                                                                       \
        if (Gy > 1) {                                                           \
            idx = ((int64_t)x * Z + z) * Ht + t2;                               \
            if (y == 0) {                                                       \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[1][(int64_t)i * face_sites[1] + idx].re, \
                    result[i].im += recv_bwd[1][(int64_t)i * face_sites[1] + idx].im; \
            }                                                                   \
            if (y == Y - 1) {                                                   \
                HOP(recv_fwd[1], idx, face_sites[1], gauge, site, HS, target, 1,\
                    0, gs_f, hp_fwd[1], result);                                \
            }                                                                   \
        }                                                                       \
        if (Gz > 1) {                                                           \
            idx = ((int64_t)x * Y + y) * Ht + t2;                               \
            if (z == 0) {                                                       \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[2][(int64_t)i * face_sites[2] + idx].re, \
                    result[i].im += recv_bwd[2][(int64_t)i * face_sites[2] + idx].im; \
            }                                                                   \
            if (z == Z - 1) {                                                   \
                HOP(recv_fwd[2], idx, face_sites[2], gauge, site, HS, target, 2,\
                    0, gs_f, hp_fwd[2], result);                                \
            }                                                                   \
        }                                                                       \
        if (Gt > 1) {                                                           \
            idx = ((int64_t)x * Y + y) * Z + z;                                 \
            if (t2 == 0 && b == 0) {                                            \
                for (i = 0; i < 12; ++i)                                        \
                    result[i].re += recv_bwd[3][(int64_t)i * face_sites[3] + idx].re, \
                    result[i].im += recv_bwd[3][(int64_t)i * face_sites[3] + idx].im; \
            }                                                                   \
            if (t2 == Ht - 1 && b == 1) {                                       \
                HOP(recv_fwd[3], idx, face_sites[3], gauge, site, HS, target, 3,\
                    0, gs_f, hp_fwd[3], result);                                \
            }                                                                   \
        }                                                                       \
        for (i = 0; i < 12; ++i) {                                              \
            out[(int64_t)i * HS + site] = result[i];                            \
        }                                                                       \
    }                                                                           \
}

DEFINE_GAMMA_FUNC(gamma_c128, qsw_c128)
DEFINE_GAMMA_FUNC(gamma_c64, qsw_c64)
DEFINE_HOP_FUNC(hop_c128, qsw_c128, gamma_c128)
DEFINE_HOP_FUNC(hop_c64, qsw_c64, gamma_c64)
DEFINE_DSLASH_RUN(dslash_c128, qsw_c128, hop_c128)
DEFINE_DSLASH_RUN(dslash_c64, qsw_c64, hop_c64)

/* Element-wise vector updates.  All arithmetic promoting to double keeps the
 * scalar coefficients and intermediate products accurate for both dtypes. */
#define DEFINE_VEC_RUN(NAME, T)                                                 \
static void NAME(const QswVecArgs *v, int64_t start, int64_t end)               \
{                                                                               \
    const T *a = (const T *)v->a;                                               \
    const T *b = (const T *)v->b;                                               \
    const T *c = (const T *)v->c;                                               \
    T *out = (T *)v->out;                                                       \
    const double ar = v->alpha_re, ai = v->alpha_im;                            \
    const double orr = v->omega_re, oi = v->omega_im;                           \
    const double br = v->beta_re, bi = v->beta_im;                              \
    int64_t i;                                                                  \
    switch (v->mode) {                                                          \
        case 0:                                                                 \
            for (i = start; i < end; ++i) { out[i].re = 0; out[i].im = 0; }     \
            break;                                                              \
        case 1:                                                                 \
            for (i = start; i < end; ++i) { out[i] = a[i]; }                    \
            break;                                                              \
        case 2:                                                                 \
            for (i = start; i < end; ++i) {                                     \
                double xr = a[i].re, xi = a[i].im;                              \
                double yr = b[i].re, yi = b[i].im;                              \
                /* out = a + alpha * b */                                       \
                out[i].re = xr + (ar * yr - ai * yi);                      \
                out[i].im = xi + (ar * yi + ai * yr);                      \
            }                                                                   \
            break;                                                              \
        case 3:                                                                 \
            for (i = start; i < end; ++i) {                                     \
                double xr = a[i].re, xi = a[i].im;                              \
                double yr = b[i].re, yi = b[i].im;                              \
                double zr = c[i].re, zi = c[i].im;                              \
                out[i].re = xr + (ar * yr - ai * yi) +                      \
                                (orr * zr - oi * zi);                          \
                out[i].im = xi + (ar * yi + ai * yr) +                      \
                                (orr * zi + oi * zr);                          \
            }                                                                   \
            break;                                                              \
        case 4:                                                                 \
            for (i = start; i < end; ++i) {                                     \
                double xr = a[i].re, xi = a[i].im;                              \
                double yr = b[i].re, yi = b[i].im;                              \
                double zr = c[i].re, zi = c[i].im;                              \
                /* d = b - omega * c */                                         \
                double dr = yr - (orr * zr - oi * zi);                          \
                double di = yi - (orr * zi + oi * zr);                          \
                /* out = a + beta * d */                                        \
                out[i].re = xr + (br * dr - bi * di);                      \
                out[i].im = xi + (br * di + bi * dr);                      \
            }                                                                   \
            break;                                                              \
        default:                                                                \
            break;                                                              \
    }                                                                           \
}

DEFINE_VEC_RUN(vec_run_c128, qsw_c128)
DEFINE_VEC_RUN(vec_run_c64, qsw_c64)

#define DEFINE_DOT_RUN(NAME, T)                                                 \
static void NAME(const void *ap, const void *bp, int64_t start, int64_t end,    \
                 qsw_acc *out)                                                  \
{                                                                               \
    const T *a = (const T *)ap;                                                 \
    const T *b = (const T *)bp;                                                 \
    double sr = 0.0, si = 0.0;                                                  \
    int64_t i;                                                                  \
    for (i = start; i < end; ++i) {                                             \
        double ar = a[i].re, ai = a[i].im;                                      \
        double br = b[i].re, bi = b[i].im;                                      \
        /* conj(a) * b = (ar*br + ai*bi) + i*(ar*bi - ai*br) */                 \
        sr += ar * br + ai * bi;                                                \
        si += ar * bi - ai * br;                                                \
    }                                                                           \
    out->re = sr;                                                               \
    out->im = si;                                                               \
}

DEFINE_DOT_RUN(dot_run_c128, qsw_c128)
DEFINE_DOT_RUN(dot_run_c64, qsw_c64)

void qsw_dslash_slave(void *argp)
{
    QswDslashArgs *a = (QswDslashArgs *)argp;
    int tid = (int)CRTS_tid;
    if (a == 0 || a->half_sites <= 0) return;
    if (a->dtype == 3) {
        dslash_c128(a, tid);
    } else if (a->dtype == 2) {
        dslash_c64(a, tid);
    } else {
        a->error = 1;
    }
}

void qsw_vec_slave(void *argp)
{
    QswVecArgs *v = (QswVecArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    if (v == 0 || v->len <= 0) return;
    start = (v->len * tid) / 64;
    end = (v->len * (tid + 1)) / 64;
    if (start >= end) return;
    if (v->dtype == 3) {
        vec_run_c128(v, start, end);
    } else if (v->dtype == 2) {
        vec_run_c64(v, start, end);
    }
}

void qsw_dot_slave(void *argp)
{
    QswDotArgs *d = (QswDotArgs *)argp;
    int tid = (int)CRTS_tid;
    int64_t start, end;
    if (d == 0 || d->len <= 0 || d->partials == 0) return;
    start = (d->len * tid) / 64;
    end = (d->len * (tid + 1)) / 64;
    if (start >= end) {
        d->partials[tid].re = 0.0;
        d->partials[tid].im = 0.0;
        return;
    }
    if (d->dtype == 3) {
        dot_run_c128(d->a, d->b, start, end, &d->partials[tid]);
    } else if (d->dtype == 2) {
        dot_run_c64(d->a, d->b, start, end, &d->partials[tid]);
    } else {
        d->partials[tid].re = 0.0;
        d->partials[tid].im = 0.0;
    }
}
