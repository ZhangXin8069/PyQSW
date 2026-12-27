#ifndef PYQSW_QSW_INTERNAL_H
#define PYQSW_QSW_INTERNAL_H

#include <stdint.h>

/* Hard requirement (2026-12-25 user directive): per-slave-core hardware LDM is
 * 256 KiB and default loader -cache_size is 0 (fully software-managed LDM).
 * The SW pool MUST default to the maximum runtime-safe hardware capacity, not
 * the legacy 96 KiB subset.
 *
 * Link/runtime budget (measured on this toolchain):
 *   - 64 B toolchain header (ldmreport places __thread_local at 0x40);
 *   - 26,568 B static private LDM used by linked runtime/libraries;
 *   - pool 235008 B linked (261640 B static, <=262144) but failed at runtime
 *     (slave spawn/internal kernel error: too little dynamic LDM headroom);
 *   - pool 225024 B (219.75 KiB, multiple of 192 B so the three 75008 B buffers
 *     stay 64 B aligned) gives 251656 B static LDM and 10,488 B runtime
 *     headroom; small/2-rank and L24 tests pass.
 * Any LDM sizing change must be rebuilt and verified with `ldmreport
 * build/qsw_slave.o`, the swld LDM static-space gate, and a real SW job. */
#define QSW_LDM_HARDWARE_BYTES (256 * 1024)
#define QSW_LDM_RESERVED_BYTES 64
#define QSW_LDM_RUNTIME_RESERVED_BYTES 26624
#define QSW_LDM_POOL_BYTES 225024
#define QSW_LDM_BUF_BYTES (QSW_LDM_POOL_BYTES / 3)
#define QSW_LDM_POOL_SAFE_BYTES (QSW_LDM_POOL_BYTES - 256)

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
     * Scalar/batch/SoA paths use component-major [12][face_sites] compact
     * spinors.  The qsw_v8 (simd_v8) path stores only the compact two-spinor
     * projector image [6][face_sites] per site (see qsw_simd_v8.h), halving
     * face buffer bytes and MPI payloads.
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
    /* Multi-RHS batch (n_rhs>1): RHS r starts at base + r*rhs_stride complex
     * elements in in/out; halo buffers hold [n_rhs][12][face_sites]. */
    int32_t n_rhs;
    int64_t rhs_stride;
    int32_t simd_soa;  /* 1: c64 spatial-SoA planes re[len],im[len]; gauge SoA */
    int32_t simd_v8;   /* 1: c64 multi-RHS qsw_v8 entries [12][HS] */
    /* Optional fused c64 site-major Clover apply after phase-2 output tile:
     *   0 = none
     *   1 = out = A * (dslash out)              (Clover mode 0)
     *   2 = out = src_vec - scale * A * (out)   (Clover mode 2)
     * clover is the compact site-major [HS][72] c64 inverse block matrix. */
    int32_t clover_fuse;
    const void *clover;
    const void *src_vec;
    double clover_scale;
    /* Optional c64 phase-1 high-time gauge slice cache: [2][9][Ft] c64
     * (reconstructed 9 rows for both source parities, spatial face Ft). */
    const void *gauge_time_cache;
} QswDslashArgs;

/* Element-wise vector update on compact parity vectors (length = 12*half_sites):
 *   mode 0: out = 0
 *   mode 1: out = a
 *   mode 2: out = a + alpha * b
 *   mode 3: out = a + alpha * b + omega * c
 *   mode 4: out = a + beta * (b - omega * c)
 *   mode 5: out = alpha * a (scale copy)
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

/* Fused MR update: x_out = x + alpha*r (mode2), r_out = r - alpha*v.
 * Both updates run in one slave spawn to cut per-step spawn/join overhead. */
typedef struct {
    int32_t dtype;
    int64_t len;
    const void *x;
    const void *r;
    const void *v;
    void *x_out;
    void *r_out;
    double alpha_re, alpha_im;
} QswMrUpdateArgs;

/* Fused v8-lane MR update: per-lane x += alpha_r * r; r -= alpha_r * v.
 * Eight RHS are packed in qsw_v8 lanes; one spawn replaces two v8_vec_op. */
typedef struct {
    int64_t len;
    const void *x;
    const void *r;
    const void *v;
    void *x_out;
    void *r_out;
    double alpha_re[8];
    double alpha_im[8];
} QswV8MrArgs;

/* Partial array for conjugate dot product <a,b> = sum conj(a)*b. */
typedef struct {
    int32_t dtype;
    int64_t len;
    const void *a;
    const void *b;
    qsw_acc *partials;   /* 64 entries written by slave cores */
} QswDotArgs;

/* Fused out = a + alpha*b and ||out||^2 partials (BiCGStab sv/r updates). */
typedef struct {
    int32_t dtype;
    int64_t len;
    const void *a;
    const void *b;
    void *out;
    double alpha_re, alpha_im;
    qsw_acc *partials;   /* real part = ||out||^2 partial */
} QswVec2DotArgs;

/* Fused conjugate dots <a,b> and <a,a> sharing one read of a and b. */
typedef struct {
    int32_t dtype;
    int64_t len;
    const void *a;
    const void *b;
    qsw_acc *partials_ab; /* 64 entries */
    qsw_acc *partials_aa; /* 64 entries */
} QswDot2Args;


/* 3D colour Laplacian (plan -2, T=1): field [3,X,Y,Z], gauge
 * [colour_out, colour_in, direction=3, X, Y, Z].  Same face-halo protocol as
 * dslash: send_fwd is raw low-face colour vector, send_bwd is the computed
 * high-face U_d^dag psi contribution; face buffers are [3][face_sites]. */
typedef struct {
    int32_t dtype;
    int32_t dims[3];     /* Lx, Ly, Lz */
    int64_t sites;       /* Lx*Ly*Lz */
    const void *in;
    const void *gauge;
    void *out;
    int32_t grid[3];
    int32_t coord[3];
    int32_t halo_phase;  /* 0 full, 1 pack send, 2 compute with recv */
    void *send_fwd[3];
    void *send_bwd[3];
    const void *recv_fwd[3];
    const void *recv_bwd[3];
    int32_t error;
} QswLaplacianArgs;


/* Stout gauge smearing on the compact gauge field [2,3,3,4,X,Y,Z,T/2].
 * One slave spawn applies exactly one stout step; the host ping-pongs steps.
 * dir_ignore: -1 = 4D (ignore nothing), 0..3 = ignore that direction (3D). */
typedef struct {
    int32_t dtype;
    int32_t dims[4];     /* X, Y, Z, T */
    int64_t half_sites;  /* X*Y*Z*(T/2) */
    int32_t dir_ignore;  /* -1 or 0..3 */
    int32_t quda_staple; /* 1: adjoint third/first factor; 0: elementwise conj */
    double rho;
    const void *in;
    void *out;
    int32_t grid[4];
    int32_t coord[4];
    int32_t box_lo[3];   /* optional interior block origin (ext halo kernels) */
    int32_t box_ext[3];  /* optional interior block extents; zero => full dims */
    int32_t error;
} QswStoutArgs;


/* Clover onsite block A = I + T, layout [4,3,4,3,X,Y,Z,T/2] flattened as
 * (row*12 + col)*half_sites + site for one parity (params[_PARITY_]). */
typedef struct {
    int32_t dtype;
    int32_t parity;
    int32_t dims[4];
    int64_t half_sites;
    const void *gauge;   /* compact gauge [2,3,3,4,X,Y,Z,T/2] */
    void *clover;        /* 144*half_sites complex entries (one parity) */
    double factor;       /* -0.125 * kappa * csw */
    int32_t box_lo[3];   /* optional interior block origin (ext halo kernels) */
    int32_t box_ext[3];  /* optional interior block extents; zero => full dims */
    int32_t error;
    /* Optional direct interior output for multi-rank extended-gauge makes:
     * when direct_out=1, clover holds the local compact field with layout
     * determined by out_dims[0..3] / out_half_sites (the interior box of the
     * extended lattice starts at coordinate 1; compact time index shifts by
     * the local spatial parity bit). */
    int32_t direct_out;
    int32_t out_dims[4];
    int64_t out_half_sites;
} QswCloverMakeArgs;

typedef struct {
    int32_t dtype;
    int64_t half_sites;
    void *clover;
    int32_t error;
} QswCloverInvArgs;

/* Clover matrix-vector operations per parity:
 *   mode 0: out = A * src
 *   mode 1: out = A * src - scale * subtract
 *   mode 2: out = src - scale * (A * subtract)
 * A is [144][half_sites] (row-major 12x12 onsite block). */
typedef struct {
    int32_t dtype;
    int32_t mode;
    int64_t half_sites;
    const void *clover;
    const void *src;
    const void *subtract;
    void *out;
    double scale;
    int32_t error;
    int32_t compact;   /* 1: clover is packed 2 x (6x6) blocks, 72 rows;
                          2: c64 site-major [HS][72] mixed cache layout */
    int32_t n_rhs;     /* 0/1 single RHS; >1 batch (compact=2 c64 site-major) */
    int64_t rhs_stride; /* complex elements between consecutive RHS vectors */
    int32_t simd_soa;  /* 1: split SoA planes re[len],im[len]; clover plane [72][HS] */
    int32_t simd_v8;   /* 1: multi-RHS qsw_v8 lanes [12][HS] (8 RHS per vector) */
    int32_t dot_mode;  /* 1: also accumulate <out,src> and <out,out> partials */
    qsw_acc *dot_ab;   /* [64][8] partials for <out,src> */
    qsw_acc *dot_aa;   /* [64][8] partials for <out,out> */
} QswCloverApplyArgs;


/* Deterministic Gaussian SU(3) gauge generation (plan -1 gauge-only).
 * Output layout matches compact gauge [2,3,3,4,X,Y,Z,T/2]. */
typedef struct {
    int32_t dtype;
    int32_t dims[4];
    int64_t half_sites;
    double sigma;
    uint64_t seed;
    void *gauge;
    int32_t grid[4];
    int32_t coord[4];
    int64_t origin[4];
    int64_t gdims[4];
    int32_t error;
} QswGaussArgs;


/* Multigrid transfer kernels (mode 0 restrict, mode 1 prolong).
 * fine: [12, Xf, Yf, Zf, Tf]; coarse: [E, Xc, Yc, Zc, Tc];
 * null_vecs: [E, 12, Xf, Yf, Zf, Tf] in C order. */
typedef struct {
    int32_t dtype;
    int32_t mode;
    int32_t E;
    int32_t e;   /* parent (fine) spin-color dimension: 12 at level 0 */
    int32_t Xf, Yf, Zf, Tf;
    int32_t Xc, Yc, Zc, Tc;
    const void *null_vecs;
    const void *fine;
    const void *coarse_in;
    void *coarse_out;
    void *fine_out;
    int32_t error;
} QswMgTransferArgs;

/* Multi-RHS qsw_v8 (8 RHS lanes) restrict/prolong for c64 fine-grid MG:
 * null_vecs stays scalar c64 [E][12][fvol] (shared across lanes),
 * fine is [12][fvol] qsw_v8 and coarse is [E][cvol] qsw_v8 (c64 values in
 * 8 lanes, 64 B per entry).  Only valid when the CTA can stage the fine
 * block in LDM; caller falls back to the scalar transfer otherwise. */
typedef struct {
    int32_t mode;   /* 0 restrict, 1 prolong */
    int32_t E;
    int32_t Xf, Yf, Zf, Tf;
    int32_t Xc, Yc, Zc, Tc;
    const void *null_vecs;
    const void *fine;
    const void *coarse_in;
    void *coarse_out;
    void *fine_out;
    int32_t error;
} QswMgTransferV8Args;

/* Host<->v8 layout conversion (transpose + precision cast) offloaded to the
 * 64-slave LDM/DMA array: mode 0 packs n_rhs c128 vectors [n_rhs][len] into
 * one qsw_v8 vector [len] (float lanes, padding lanes zero); mode 1 unpacks
 * qsw_v8 [len] into n_rhs c128 vectors [n_rhs][len]. */
typedef struct {
    int32_t mode;
    int32_t n_rhs;
    int64_t len;
    const void *src[8];
    void *dst[8];
    int32_t error;
} QswV8ConvArgs;

/* Coarse-grid operator D_c = sitting + sum_d hopping_pm:
 * fermion [E,X,Y,Z,T], sitting [E,E,X,Y,Z,T],
 * hopping [2,4,E,E,X,Y,Z,T]. */
typedef struct {
    int32_t dtype;
    int32_t E;
    int32_t X, Y, Z, T;
    const void *fermion_in;
    const void *hopping;
    const void *sitting;
    void *fermion_out;
    int32_t error;
} QswMgCoarseDslashArgs;

/* 33-point coarse multigrid Dslash (siting + hop_nn[2,4] + hop_diag[2,2,6]):
 * fermion [E,X,Y,Z,T], sitting [E,E,...], hop_nn [2,4,E,E,...],
 * hop_diag [2,2,6,E,E,...]. */
typedef struct {
    int32_t dtype;
    int32_t E;
    int32_t X, Y, Z, T;
    const void *in;
    const void *sitting;
    const void *hop_nn;
    const void *hop_diag;
    void *out;
    int32_t diag_zero;
    int32_t error;
} QswMgCoarseWideArgs;

/* Block-local CGS2 orthonormalization for multigrid null vectors.
 * Layout [E][e][Xf][Yf][Zf][Tf] (same linear order as blocked output view). */
typedef struct {
    int32_t dtype;
    int32_t E, e;
    int32_t Xf, Yf, Zf, Tf;
    int32_t Xc, Yc, Zc, Tc;
    const void *flat_in;
    void *blocked_out;
    int32_t error;
} QswMgOrthoArgs;

/* Tagged 33-run Galerkin stencil builder for Legacy-MG (distributed local
 * patch slice).  Null vectors: [E][e][Xf][Yf][Zf][Tf]; tags: [33][Xc*Yc*Zc*Tc]
 * in dtype; source: compact parity field [e][sites]; q output layout
 * [run][out][probe][coarse_vol]. */
typedef struct {
    int32_t dtype;
    int32_t E, e;
    int32_t Xf, Yf, Zf, Tf;
    int32_t Xc, Yc, Zc, Tc;
    int32_t run, probe;
    const void *null_vecs;
    const void *tags;
    void *source;
    int32_t error;
} QswMgTaggedFillArgs;

typedef struct {
    int32_t dtype;
    int32_t E, e;
    int32_t Xf, Yf, Zf, Tf;
    int32_t Xc, Yc, Zc, Tc;
    int32_t run0, probe, runs;
    const void *null_vecs;
    const void *schur;
    void *q;
    int32_t error;
} QswMgTaggedContractArgs;

/* Slave-side demultiplexing of the tagged 33-run Galerkin Q tensor.
 * tags is the global deterministic tag table [33][Gvol] in dtype. */
typedef struct {
    int32_t dtype;
    int32_t E;
    int32_t Xc, Yc, Zc, Tc;
    int32_t grid[4], coord[4];
    int64_t GXc, GYc, GZc, GTc, Gvol, cvol;
    int64_t OXc, OYc, OZc, OTc; /* global coarse-axis origins (non-uniform) */
    const void *tags;
    const void *q;
    void *sitting;
    void *hop_nn;
    void *hop_diag;
    int32_t error;
} QswMgTaggedDemuxArgs;

/* Slave-side MPI boundary correction for the 33-point wide coarse dslash. */
typedef struct {
    int32_t dtype;
    int32_t E;
    int32_t dims[4];
    int32_t grid[4], coord[4];
    int64_t vol, ext_vol;
    const void *hop_nn;
    const void *hop_diag;
    const void *in;
    void *out;
    const void *ext;
    int32_t error;
} QswMgCoarseFixArgs;

/* Multi-RHS element-wise vector update.  The vectors live in RHS-major
 * batches: RHS r starts at base + r*stride elements.  Per-RHS complex scalars
 * are carried inline (up to 16 RHS) so one spawn updates a whole RHS tile. */
typedef struct {
    int32_t dtype;
    int32_t mode;
    int32_t n_rhs;
    int64_t len;
    int64_t stride;     /* elements between consecutive RHS vectors */
    const void *a;
    const void *b;
    const void *c;
    void *out;
    double alpha_re[16], alpha_im[16];
    double omega_re[16], omega_im[16];
    double beta_re[16], beta_im[16];
    int32_t simd_v8;
} QswVecBatchArgs;

/* Multi-RHS conjugate dots <a_r,b_r> in one spawn; partials is
 * [n_rhs][QSW_SLAVE_COUNT]. */
typedef struct {
    int32_t dtype;
    int32_t n_rhs;
    int64_t len;
    int64_t stride_a;
    int64_t stride_b;
    const void *a;
    const void *b;
    qsw_acc *partials;
    int32_t simd_v8;
} QswDotBatchArgs;

/* Multi-RHS fused out_r = a_r + alpha_r*b_r with ||out_r||^2 partials. */
typedef struct {
    int32_t dtype;
    int32_t n_rhs;
    int64_t len;
    int64_t stride_a;
    int64_t stride_b;
    const void *a;
    const void *b;
    void *out;
    int64_t stride_out;
    double alpha_re[16], alpha_im[16];
    qsw_acc *partials; /* [n_rhs][QSW_SLAVE_COUNT], real part = norm^2 */
    int32_t simd_v8;
} QswVec2DotBatchArgs;

/* Multi-RHS fused dots <a_r,b_r> and <a_r,a_r> sharing reads. */
typedef struct {
    int32_t dtype;
    int32_t n_rhs;
    int64_t len;
    int64_t stride_a;
    int64_t stride_b;
    const void *a;
    const void *b;
    qsw_acc *partials_ab; /* [n_rhs][QSW_SLAVE_COUNT] */
    qsw_acc *partials_aa; /* [n_rhs][QSW_SLAVE_COUNT] */
    int32_t simd_v8;
} QswDot2BatchArgs;

/* Strict-MG parity transfer (upstream applyMultigridStrictRestrictQcu /
 * ProLongQcu).  Fine field is one checkerboard parity in compact half-site
 * order [e][Xf][Yf][Zf][Tf/2] (strict_decode_half_site mapping); null vectors
 * are [E][e][Xf][Yf][Zf][Tf] (the blocked [Xc,bx] axes flatten to Xf). */
typedef struct {
    int32_t dtype;
    int32_t mode;
    int32_t E, e;
    int32_t Xf, Yf, Zf, Tf;
    int32_t Xc, Yc, Zc, Tc;
    int32_t parity;
    const void *null_vecs;
    const void *fine_in;
    const void *coarse_in;
    void *coarse_out;
    void *fine_out;
    int32_t error;
} QswMgStrictTransferArgs;

/* Strict-MG coarse-grid hopping operator (upstream applyMultigridStrictCoarseQcu).
 * fermion [E][X,Y,Z,T], links [2][4][E][E][X,Y,Z,T], optional onsite
 * [onsite_index][E][E][X,Y,Z,T] (disabled when onsite_index < 0). */
typedef struct {
    int32_t dtype;
    int32_t E, X, Y, Z, T;
    int32_t onsite_index;
    const void *fermion_in;
    const void *links;
    const void *onsite;
    void *fermion_out;
    int32_t error;
} QswMgStrictCoarseArgs;

/* Strict-MG onsite full-field -> compact parity transform (prepare/reconstruct). */
typedef struct {
    int32_t dtype;
    int32_t E, X, Y, Z, T;
    int32_t onsite_index;
    int32_t parity;
    const void *full_in;
    const void *onsite;
    void *compact_out;
    int32_t error;
} QswMgStrictOnsiteArgs;

/* Strict-MG compact hopping (one parity map, optional base): base ? base - H in : H in. */
typedef struct {
    int32_t dtype;
    int32_t E, X, Y, Z, T;
    int32_t target_parity;
    int32_t base_present;
    const void *links;
    const void *in;
    const void *base;
    void *out;
    int32_t error;
} QswMgStrictHopArgs;

/* Strict-MG compact parity join into full [E,X,Y,Z,T] field. */
typedef struct {
    int32_t dtype;
    int32_t E, X, Y, Z, T;
    int32_t target_parity;
    const void *target;
    const void *other;
    void *full_out;
    int32_t error;
} QswMgStrictJoinArgs;

#endif
