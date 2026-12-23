#ifndef PYQSW_QSW_INTERNAL_H
#define PYQSW_QSW_INTERNAL_H

#include <stdint.h>

typedef struct { double re, im; } qsw_c128;
typedef struct { float re, im; } qsw_c64;

/* Double-precision accumulator used for reductions and solver scalars. */
typedef struct { double re, im; } qsw_acc;

/* Parameters passed by the host to the 64 slave cores for one bare Wilson
 * hopping application.  Inputs/outputs follow the PyQCU parity-compressed
 * layout:
 *   gauge:   [2,3,3,4,X,Y,Z,T/2]
 *   fermion: [4,3,X,Y,Z,T/2]  (one compact parity; component-major)
 * where component c = spin*3 + color and site = ((x*Y+y)*Z+z)*(T/2)+t2. */
typedef struct {
    int32_t dtype;       /* 2 = complex64, 3 = complex128 (PyQCU constants) */
    int32_t parity;      /* target parity 0/1; source parity is 1-parity */
    int32_t dims[4];     /* X, Y, Z, T (rank-local extents) */
    int32_t phase[4];    /* +1 periodic / -1 antiperiodic per direction */
    int32_t dagger;      /* 0: H, 1: gamma5 H gamma5 (H-dagger gamma signs) */
    int64_t half_sites;  /* X*Y*Z*(T/2) */
    const void *in;      /* compact source parity field */
    void *out;           /* compact target parity field */
    const void *gauge;   /* full parity-compressed gauge field */
    int32_t error;       /* set by a slave on internal failure */

    /* Multi-rank halo protocol (grid[d] == 1 disables halo for direction d).
     * Face buffers are component-major [12][face_sites] compact spinors.
     *   send_fwd[d]: raw source psi on local low face  -> rank-minus
     *   send_bwd[d]: backward hop contribution on local high face -> rank-plus
     *   recv_fwd[d]: raw source psi low face from rank-plus
     *   recv_bwd[d]: backward hop contribution high face from rank-minus
     * halo_phase: 0 = single-rank/full compute (no halo IO),
     *             1 = pack send buffers only (no output),
     *             2 = compute output using local stencil + recv buffers. */
    int32_t grid[4];     /* process grid Gx,Gy,Gz,Gt */
    int32_t coord[4];    /* this rank's grid coordinate */
    int32_t halo_phase;
    void *send_fwd[4];
    void *send_bwd[4];
    const void *recv_fwd[4];
    const void *recv_bwd[4];
} QswDslashArgs;

/* Element-wise vector update on compact parity vectors (length = 12*half_sites):
 *   mode 0: out = 0
 *   mode 1: out = a
 *   mode 2: out = a + alpha * b
 *   mode 3: out = a + alpha * b + omega * c
 *   mode 4: out = a + beta * (b - omega * c)
 *   mode 5: out = in (unused alias documented for completeness)
 * Buffers may alias (each element is read before its output is stored). */
typedef struct {
    int32_t dtype;
    int32_t mode;
    int64_t len;         /* number of complex elements */
    const void *a;
    const void *b;
    const void *c;
    void *out;
    double alpha_re, alpha_im;
    double omega_re, omega_im;
    double beta_re, beta_im;
} QswVecArgs;

/* Partial array for conjugate dot product <a,b> = sum conj(a)*b. */
typedef struct {
    int32_t dtype;
    int64_t len;
    const void *a;
    const void *b;
    qsw_acc *partials;   /* 64 entries written by slave cores */
} QswDotArgs;

#endif
