/*
 * sw_host.c — host-side bridge for the Sunway SW native einsum backend.
 *
 * Responsibilities:
 *   1. Parse the version-2 execution-plan byte stream produced by
 *      pyqsw.einsum._native_plan.encode_execution_plan().
 *   2. Validate input shapes/dtypes and allocate intermediate buffers.
 *   3. Spawn the slave-array kernels (sw_slave.c) for every unary or binary
 *      contraction step and join them.
 *   4. Expose the frozen C ABI from einsum_define.h via -mdynamic shared
 *      library exports.
 *
 * The Python planner stays in pure Python (applyPlanQcd fails closed with
 * status 1); the numerical work of every supported contraction runs on the
 * 64-core SW slave array.
 */
#include <crts.h>

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "einsum_define.h"
#include "sw_internal.h"

#define SW_MAX_INPUTS 65536
#define SW_MAX_STEPS 1048576
#define SW_MAX_SYMBOLS 1048576
#define SW_MAX_PLAN_BYTES (1u << 30)
#define SW_EXEC_MAGIC 0x51434532u
#define SW_EXEC_VERSION 2u

extern SLAVE_FUN(sw_pair_slave)(void *);
extern SLAVE_FUN(sw_unary_slave)(void *);

typedef struct {
    int32_t rank;
    int32_t labels[SW_MAX_RANK];
    int64_t shape[SW_MAX_RANK];
} SwMeta;

typedef struct {
    int32_t arity;
    int32_t positions[2];
    SwMeta in[2];
    SwMeta out;
} SwStep;

typedef struct {
    int32_t dtype_id;
    int32_t num_inputs;
    int32_t num_steps;
    int32_t num_symbols;
    int32_t output_ndim;
    int64_t *sizes;
    SwMeta *inputs;
    int32_t *output_labels;
    SwStep *steps;
} SwPlan;

typedef struct {
    SwPlan plan;
} SwContext;

typedef struct {
    const void *ptr;
    void *owned;
    int32_t rank;
    int32_t labels[SW_MAX_RANK];
    int64_t shape[SW_MAX_RANK];
    int has_labels;
} SwLive;

typedef struct {
    const uint8_t *data;
    size_t limit;
    size_t off;
} SwReader;

static int read_i32(SwReader *r, int32_t *value)
{
    if (r->off + 4 > r->limit) return 0;
    memcpy(value, r->data + r->off, 4);
    r->off += 4;
    return 1;
}

static int read_i64(SwReader *r, int64_t *value)
{
    size_t aligned = (r->off + 7u) & ~(size_t)7u;
    if (aligned + 8 > r->limit) return 0;
    memcpy(value, r->data + aligned, 8);
    r->off = aligned + 8;
    return 1;
}

static int mul_checked(int64_t left, int64_t right, int64_t *out)
{
    if (left < 0 || right < 0) return 0;
    if (left != 0 && right > INT64_MAX / left) return 0;
    *out = left * right;
    return 1;
}

static int product_shape(int32_t rank, const int64_t *shape, int64_t *numel)
{
    int64_t total = 1;
    int32_t i;
    for (i = 0; i < rank; ++i) {
        if (!mul_checked(total, shape[i], &total)) return 0;
    }
    *numel = total;
    return 1;
}

static int make_strides(int32_t rank, const int64_t *shape, int64_t *strides,
                        int64_t *numel)
{
    int32_t i;
    int64_t running = 1;
    if (!product_shape(rank, shape, numel)) return 0;
    for (i = rank - 1; i >= 0; --i) {
        strides[i] = running;
        if (i > 0) {
            if (!mul_checked(running, shape[i], &running)) return 0;
        }
    }
    return 1;
}

static size_t dtype_element_size(int32_t dtype_id)
{
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128: return 16u;
        case QCD_DTYPE_COMPLEX64: return 8u;
        case QCD_DTYPE_FLOAT64: return 8u;
        case QCD_DTYPE_FLOAT32: return 4u;
        default: return 0u;
    }
}

static void free_plan(SwPlan *plan)
{
    if (plan == 0) return;
    free(plan->sizes);
    free(plan->inputs);
    free(plan->output_labels);
    free(plan->steps);
    memset(plan, 0, sizeof(*plan));
}

static int read_label_vector(SwReader *r, int32_t num_symbols, SwMeta *meta)
{
    int32_t rank = 0, i, j;
    if (!read_i32(r, &rank) || rank < 0 || rank > SW_MAX_RANK) return 0;
    meta->rank = rank;
    for (i = 0; i < rank; ++i) {
        int32_t label = 0;
        if (!read_i32(r, &label)) return 0;
        if (label < 0 || label >= num_symbols) return 0;
        for (j = 0; j < i; ++j) {
            if (meta->labels[j] == label) return 0;
        }
        meta->labels[i] = label;
    }
    return 1;
}

static int parse_plan(const uint8_t *data, size_t total_bytes, SwPlan *plan)
{
    SwReader r;
    int32_t header[9];
    int32_t i, j, s;

    if (data == 0 || plan == 0) return 0;
    memset(plan, 0, sizeof(*plan));
    if (total_bytes < 9u * 4u || total_bytes > SW_MAX_PLAN_BYTES) return 0;
    memcpy(header, data, sizeof(header));
    if ((uint32_t)header[0] != SW_EXEC_MAGIC) return 0;
    if ((uint32_t)header[1] != SW_EXEC_VERSION) return 0;
    if (header[2] < 0 || (size_t)header[2] != total_bytes) return 0;
    if (header[3] < 0 || header[3] > SW_MAX_INPUTS) return 0;
    if (header[4] < 0 || header[4] > SW_MAX_STEPS) return 0;
    if (header[5] < 0 || header[5] > SW_MAX_SYMBOLS) return 0;
    if (header[6] < 0 || header[6] > SW_MAX_RANK) return 0;
    if (header[7] < QCD_DTYPE_COMPLEX128 || header[7] > QCD_DTYPE_FLOAT32) return 0;
    if (header[4] <= 0) return 0;

    plan->dtype_id = header[7];
    plan->num_inputs = header[3];
    plan->num_steps = header[4];
    plan->num_symbols = header[5];
    plan->output_ndim = header[6];

    r.data = data;
    r.limit = total_bytes;
    r.off = (size_t)9 * 4u;

    plan->sizes = (int64_t *)calloc((size_t)plan->num_symbols + 1u, sizeof(int64_t));
    if (plan->sizes == 0) goto fail;
    for (i = 0; i < plan->num_symbols; ++i) {
        int64_t extent = 0;
        if (!read_i64(&r, &extent) || extent < 0) goto fail;
        plan->sizes[i] = extent;
    }

    plan->inputs = (SwMeta *)calloc((size_t)plan->num_inputs + 1u, sizeof(SwMeta));
    if (plan->inputs == 0) goto fail;
    for (i = 0; i < plan->num_inputs; ++i) {
        int32_t rank = 0;
        if (!read_i32(&r, &rank) || rank < 0 || rank > SW_MAX_RANK) goto fail;
        plan->inputs[i].rank = rank;
        for (j = 0; j < rank; ++j) {
            int64_t extent = 0;
            if (!read_i64(&r, &extent) || extent < 0) goto fail;
            plan->inputs[i].shape[j] = extent;
        }
    }

    plan->output_labels = (int32_t *)calloc((size_t)plan->output_ndim + 1u, sizeof(int32_t));
    if (plan->output_labels == 0) goto fail;
    for (i = 0; i < plan->output_ndim; ++i) {
        int32_t label = 0;
        if (!read_i32(&r, &label) || label < 0 || label >= plan->num_symbols) goto fail;
        for (j = 0; j < i; ++j) {
            if (plan->output_labels[j] == label) goto fail;
        }
        plan->output_labels[i] = label;
    }

    plan->steps = (SwStep *)calloc((size_t)plan->num_steps, sizeof(SwStep));
    if (plan->steps == 0) goto fail;
    for (s = 0; s < plan->num_steps; ++s) {
        SwStep *step = &plan->steps[s];
        if (!read_i32(&r, &step->arity) || (step->arity != 1 && step->arity != 2)) goto fail;
        for (i = 0; i < step->arity; ++i) {
            if (!read_i32(&r, &step->positions[i]) || step->positions[i] < 0) goto fail;
        }
        if (step->arity == 2 && step->positions[0] == step->positions[1]) goto fail;
        for (i = 0; i < step->arity; ++i) {
            if (!read_label_vector(&r, plan->num_symbols, &step->in[i])) goto fail;
        }
        if (!read_label_vector(&r, plan->num_symbols, &step->out)) goto fail;
    }
    return 1;

fail:
    free_plan(plan);
    return 0;
}

static void fill_meta_args(SwKernelArgs *args, int which, const SwMeta *meta,
                           const int64_t *shape)
{
    int32_t i;
    int32_t rank = meta->rank;
    if (which == 0) {
        args->arank = rank;
        for (i = 0; i < rank; ++i) {
            args->alabels[i] = meta->labels[i];
            args->ashape[i] = shape[i];
        }
    } else if (which == 1) {
        args->brank = rank;
        for (i = 0; i < rank; ++i) {
            args->blabels[i] = meta->labels[i];
            args->bshape[i] = shape[i];
        }
    } else {
        args->orank = rank;
        for (i = 0; i < rank; ++i) {
            args->olabels[i] = meta->labels[i];
            args->oshape[i] = shape[i];
        }
    }
}

static int label_in_vec(int32_t label, const int32_t *labels, int32_t n)
{
    int32_t i;
    for (i = 0; i < n; ++i) {
        if (labels[i] == label) return 1;
    }
    return 0;
}

/* Detect the canonical row-major GEMM layout:
 *   a labels = batch + m + k
 *   b labels = batch + k + n
 *   out labels = batch + m + n
 * where batch/m/n categories appear in that order in the output.  On success
 * fill g_b/g_m/g_n/g_k and let the slave kernel run its LDM/DMA tiled GEMM. */
static int seq_matches(const int32_t *actual, int32_t n,
                       const int32_t *a, int32_t na,
                       const int32_t *b, int32_t nb,
                       const int32_t *c, int32_t nc)
{
    int32_t pos = 0, i;
    if (na + nb + nc != n) return 0;
    for (i = 0; i < na; ++i) {
        if (actual[pos++] != a[i]) return 0;
    }
    for (i = 0; i < nb; ++i) {
        if (actual[pos++] != b[i]) return 0;
    }
    for (i = 0; i < nc; ++i) {
        if (actual[pos++] != c[i]) return 0;
    }
    return pos == n;
}

/* Detect a tiled-GEMM-expressible pair step, allowing A/B/output transposes.
 * On success, fills B/M/N/K sizes and the a/b/c transpose flags. */
static int analyze_gemm_order(const SwPlan *plan, const SwStep *step, int swap,
                              int64_t *g_b, int64_t *g_m, int64_t *g_n,
                              int64_t *g_k, int *a_trans, int *b_trans,
                              int *c_trans)
{
    const int32_t *la = swap ? step->in[1].labels : step->in[0].labels;
    const int32_t *lb = swap ? step->in[0].labels : step->in[1].labels;
    int32_t arank = swap ? step->in[1].rank : step->in[0].rank;
    int32_t brank = swap ? step->in[0].rank : step->in[1].rank;
    int32_t batch[SW_MAX_RANK], m_labels[SW_MAX_RANK];
    int32_t n_labels[SW_MAX_RANK], k_la[SW_MAX_RANK], k_lb[SW_MAX_RANK];
    int32_t nb = 0, nm = 0, nn = 0, nkl = 0, nkb = 0;
    int32_t i;
    int first_cat = -1, last_cat = -1, switched = 0;
    int64_t B = 1, M = 1, N = 1, K = 1;

    /* Classify output labels into batch (in both operands), m (A only),
     * n (B only).  Batch labels must form the prefix; after that, m and n
     * may appear as at most two contiguous blocks (either m-n or n-m). */
    for (i = 0; i < step->out.rank; ++i) {
        int32_t lab = step->out.labels[i];
        int in_a = label_in_vec(lab, la, arank);
        int in_b = label_in_vec(lab, lb, brank);
        int cat;
        if (in_a && in_b) cat = 0;
        else if (in_a) cat = 1;
        else if (in_b) cat = 2;
        else return 0;
        if (cat == 0) {
            if (last_cat > 0) return 0;
            batch[nb++] = lab;
        } else {
            if (first_cat == -1) first_cat = cat;
            else if (cat != last_cat) {
                if (switched) return 0;
                switched = 1;
            }
            if (cat == 1) m_labels[nm++] = lab;
            else n_labels[nn++] = lab;
        }
        last_cat = cat;
    }

    for (i = 0; i < arank; ++i) {
        int32_t lab = la[i];
        if (label_in_vec(lab, step->out.labels, step->out.rank)) continue;
        if (!label_in_vec(lab, lb, brank)) return 0;
        k_la[nkl++] = lab;
    }
    for (i = 0; i < brank; ++i) {
        int32_t lab = lb[i];
        if (label_in_vec(lab, step->out.labels, step->out.rank)) continue;
        if (!label_in_vec(lab, la, arank)) return 0;
        k_lb[nkb++] = lab;
    }
    if (nkl != nkb) return 0;
    for (i = 0; i < nkl; ++i) {
        if (k_la[i] != k_lb[i]) return 0;
    }

    *c_trans = (first_cat == 2 && switched) ? 1 : 0;
    if (*c_trans == 0) {
        if (!seq_matches(step->out.labels, step->out.rank,
                         batch, nb, m_labels, nm, n_labels, nn)) return 0;
    } else {
        if (!seq_matches(step->out.labels, step->out.rank,
                         batch, nb, n_labels, nn, m_labels, nm)) return 0;
    }

    *a_trans = 0;
    if (!seq_matches(la, arank, batch, nb, m_labels, nm, k_la, nkl)) {
        if (!seq_matches(la, arank, batch, nb, k_la, nkl, m_labels, nm)) return 0;
        *a_trans = 1;
    }
    *b_trans = 0;
    if (!seq_matches(lb, brank, batch, nb, k_la, nkl, n_labels, nn)) {
        if (!seq_matches(lb, brank, batch, nb, n_labels, nn, k_la, nkl)) return 0;
        *b_trans = 1;
    }

    for (i = 0; i < nb; ++i) {
        int64_t extent = plan->sizes[batch[i]];
        if (extent <= 0 || !mul_checked(B, extent, &B)) return 0;
    }
    for (i = 0; i < nm; ++i) {
        int64_t extent = plan->sizes[m_labels[i]];
        if (extent <= 0 || !mul_checked(M, extent, &M)) return 0;
    }
    for (i = 0; i < nn; ++i) {
        int64_t extent = plan->sizes[n_labels[i]];
        if (extent <= 0 || !mul_checked(N, extent, &N)) return 0;
    }
    for (i = 0; i < nkl; ++i) {
        int64_t extent = plan->sizes[k_la[i]];
        if (extent <= 0 || !mul_checked(K, extent, &K)) return 0;
    }
    *g_b = B;
    *g_m = M;
    *g_n = N;
    *g_k = K;
    (void)first_cat;
    return 1;
}

static int analyze_gemm(const SwPlan *plan, const SwStep *step,
                        int64_t *g_b, int64_t *g_m, int64_t *g_n, int64_t *g_k,
                        int *swapped, int *a_trans, int *b_trans, int *c_trans)
{
    if (analyze_gemm_order(plan, step, 0, g_b, g_m, g_n, g_k,
                           a_trans, b_trans, c_trans)) {
        *swapped = 0;
        return 1;
    }
    if (analyze_gemm_order(plan, step, 1, g_b, g_m, g_n, g_k,
                           a_trans, b_trans, c_trans)) {
        *swapped = 1;
        return 1;
    }
    return 0;
}

/* Detect a unary reduction whose input axes, in order, are
 * [output-prefix ..., reduced-block ..., output-suffix ...], where the output
 * label order preserves the input order.  Returns outer/R/inner extents. */
static int analyze_unary_reduce(const SwPlan *plan, const SwStep *step,
                                int64_t *outer, int64_t *reduce, int64_t *inner)
{
    const SwMeta *in = &step->in[0];
    const SwMeta *out = &step->out;
    int32_t i;
    int32_t out_idx = 0;
    int missing_first = -1, missing_last = -1;
    int32_t prefix_count = 0;
    int saw_missing = 0, saw_after = 0;
    int64_t O = 1, R = 1, I = 1;

    for (i = 0; i < in->rank; ++i) {
        int32_t lab = in->labels[i];
        if (label_in_vec(lab, out->labels, out->rank)) {
            if (out_idx >= out->rank || out->labels[out_idx] != lab) return 0;
            if (saw_missing) saw_after = 1;
            out_idx++;
        } else {
            if (saw_after) return 0; /* reduced labels must be one block */
            if (!saw_missing) {
                missing_first = i;
                prefix_count = out_idx;
                saw_missing = 1;
            }
            missing_last = i;
        }
    }
    if (out_idx != out->rank || !saw_missing) return 0;
    if (missing_first > missing_last) return 0;
    for (i = 0; i < prefix_count; ++i) {
        int64_t e = plan->sizes[out->labels[i]];
        if (e <= 0 || !mul_checked(O, e, &O)) return 0;
    }
    for (i = prefix_count; i < out->rank; ++i) {
        int64_t e = plan->sizes[out->labels[i]];
        if (e <= 0 || !mul_checked(I, e, &I)) return 0;
    }
    for (i = missing_first; i <= missing_last; ++i) {
        int64_t e = plan->sizes[in->labels[i]];
        if (e <= 0 || !mul_checked(R, e, &R)) return 0;
    }
    if (R <= 1) return 0;
    *outer = O;
    *reduce = R;
    *inner = I;
    return 1;
}

static void reduce_dot_partials(int32_t dtype_id, const void *partials, void *out)
{
    int i;
    switch (dtype_id) {
        case QCD_DTYPE_FLOAT64: {
            const double *p = (const double *)partials;
            double acc = 0.0;
            for (i = 0; i < 64; ++i) acc += p[i];
            *(double *)out = acc;
            break;
        }
        case QCD_DTYPE_FLOAT32: {
            const float *p = (const float *)partials;
            float acc = 0.0f;
            for (i = 0; i < 64; ++i) acc += p[i];
            *(float *)out = acc;
            break;
        }
        case QCD_DTYPE_COMPLEX128: {
            const sw_c128 *p = (const sw_c128 *)partials;
            sw_c128 acc = {0.0, 0.0};
            for (i = 0; i < 64; ++i) {
                acc.re += p[i].re;
                acc.im += p[i].im;
            }
            *(sw_c128 *)out = acc;
            break;
        }
        case QCD_DTYPE_COMPLEX64: {
            const sw_c64 *p = (const sw_c64 *)partials;
            sw_c64 acc = {0.0f, 0.0f};
            for (i = 0; i < 64; ++i) {
                acc.re += p[i].re;
                acc.im += p[i].im;
            }
            *(sw_c64 *)out = acc;
            break;
        }
        default: break;
    }
}

static int spawn_kernel(int mode, SwKernelArgs *args)
{
    int rc;
    if (mode == 0) {
        rc = athread_spawn(sw_unary_slave, args);
    } else {
        rc = athread_spawn(sw_pair_slave, args);
    }
    if (rc != 0) return 0;
    rc = athread_join();
    return rc == 0;
}

static int execute_plan(const SwPlan *plan, long long tensors, long long out,
                        long long params_addr)
{
    SwLive *live = 0;
    int64_t live_count = 0;
    int32_t max_live;
    int32_t s;
    unsigned char partial_buf[64 * 16] __attribute__((aligned(16)));
    const int32_t *params = (const int32_t *)(intptr_t)params_addr;
    const int64_t *in_ptrs = (const int64_t *)(intptr_t)tensors;
    const int64_t *out_ptrs = (const int64_t *)(intptr_t)out;
    int64_t out_ptr = 0;
    int32_t i;
    int status = QCD_STATUS_INTERNAL;

    if (plan == 0 || tensors == 0 || out == 0) return QCD_STATUS_INVALID;
    if (params == 0) return QCD_STATUS_INVALID;
    if (params[QCD_PARAM_NUM_OPS] != plan->num_inputs) return QCD_STATUS_INVALID;
    if (params[QCD_PARAM_DTYPE_ID] != plan->dtype_id) return QCD_STATUS_INVALID;
    if (params[QCD_PARAM_LAYOUT_ID] != 0) return QCD_STATUS_INVALID;
    if (dtype_element_size(plan->dtype_id) == 0) return QCD_STATUS_INVALID;
    out_ptr = out_ptrs[0];
    if (out_ptr == 0) return QCD_STATUS_INVALID;

    max_live = plan->num_inputs + plan->num_steps + 1;
    live = (SwLive *)calloc((size_t)max_live, sizeof(SwLive));
    if (live == 0) return QCD_STATUS_MEMORY;
    live_count = plan->num_inputs;
    for (i = 0; i < plan->num_inputs; ++i) {
        int64_t numel = 1;
        live[i].ptr = (const void *)(intptr_t)in_ptrs[i];
        live[i].owned = 0;
        live[i].rank = plan->inputs[i].rank;
        memcpy(live[i].shape, plan->inputs[i].shape,
               (size_t)live[i].rank * sizeof(int64_t));
        live[i].has_labels = 0;
        if (!product_shape(live[i].rank, live[i].shape, &numel)) {
            status = QCD_STATUS_INVALID;
            goto cleanup;
        }
        if (numel > 0 && live[i].ptr == 0) {
            status = QCD_STATUS_INVALID;
            goto cleanup;
        }
    }

    for (s = 0; s < plan->num_steps; ++s) {
        const SwStep *step = &plan->steps[s];
        SwLive popped[2];
        SwLive result;
        SwKernelArgs args;
        int64_t out_shape[SW_MAX_RANK];
        int64_t out_numel = 0;
        int64_t anumel = 0, bnumel = 0;
        void *result_ptr = 0;
        void *result_owned = 0;
        int rc;
        int32_t pos[2];
        int32_t k;
        size_t elem_size = dtype_element_size(plan->dtype_id);

        memset(&args, 0, sizeof(args));
        memset(&result, 0, sizeof(result));
        memset(popped, 0, sizeof(popped));

        if (step->arity < 1 || step->arity > 2) {
            status = QCD_STATUS_INVALID;
            goto cleanup;
        }
        for (k = 0; k < step->arity; ++k) {
            int64_t p = step->positions[k];
            if (p < 0 || p >= live_count) {
                status = QCD_STATUS_INVALID;
                goto cleanup;
            }
            if (k == 1 && p == pos[0]) {
                status = QCD_STATUS_INVALID;
                goto cleanup;
            }
            pos[k] = (int32_t)p;
            popped[k] = live[p];
            if (step->in[k].rank != popped[k].rank) {
                status = QCD_STATUS_INVALID;
                goto cleanup;
            }
            for (i = 0; i < popped[k].rank; ++i) {
                int32_t label = step->in[k].labels[i];
                if (label < 0 || label >= plan->num_symbols ||
                    plan->sizes[label] != popped[k].shape[i]) {
                    status = QCD_STATUS_INVALID;
                    goto cleanup;
                }
            }
        }

        /* Output shape and flat extent come from the symbol-size table. */
        for (i = 0; i < step->out.rank; ++i) {
            int32_t label = step->out.labels[i];
            if (label < 0 || label >= plan->num_symbols) {
                status = QCD_STATUS_INVALID;
                goto cleanup;
            }
            out_shape[i] = plan->sizes[label];
            for (k = 0; k < i; ++k) {
                if (step->out.labels[k] == label) {
                    status = QCD_STATUS_INVALID;
                    goto cleanup;
                }
            }
        }
        if (!product_shape(step->out.rank, out_shape, &out_numel)) {
            status = QCD_STATUS_INVALID;
            goto cleanup;
        }

        if (s == plan->num_steps - 1) {
            result_ptr = (void *)(intptr_t)out_ptr;
            result_owned = 0;
        } else {
            size_t bytes = 0;
            if (out_numel > 0) {
                if (out_numel > (int64_t)(INT64_MAX / (int64_t)elem_size)) {
                    status = QCD_STATUS_MEMORY;
                    goto cleanup;
                }
                bytes = (size_t)out_numel * elem_size;
                result_ptr = malloc(bytes);
                if (result_ptr == 0) {
                    status = QCD_STATUS_MEMORY;
                    goto cleanup;
                }
                result_owned = result_ptr;
            }
        }

        args.dtype_id = plan->dtype_id;
        args.mode = (step->arity == 1) ? 0 : 1;
        args.a = popped[0].ptr;
        args.b = (step->arity == 2) ? popped[1].ptr : 0;
        args.out = result_ptr ? result_ptr : (void *)(intptr_t)out_ptr;
        args.error = 0;
        args.gemm_mode = 0;
        args.unary_mode = 0;
        args.scratch = (void *)partial_buf;
        fill_meta_args(&args, 0, &step->in[0], popped[0].shape);
        if (step->arity == 1 &&
            analyze_unary_reduce(plan, step, &args.u_outer, &args.u_reduce,
                                 &args.u_inner)) {
            args.unary_mode = 1;
        }
        if (step->arity == 2) {
            int swapped = 0;
            int a_tr = 0, b_tr = 0, c_tr = 0;
            fill_meta_args(&args, 1, &step->in[1], popped[1].shape);
            if (analyze_gemm(plan, step, &args.g_b, &args.g_m, &args.g_n,
                             &args.g_k, &swapped, &a_tr, &b_tr, &c_tr)) {
                args.a_trans = a_tr;
                args.b_trans = b_tr;
                args.c_trans = c_tr;
                args.gemm_mode = 1;
                if (!a_tr && !b_tr && !c_tr) {
                    if (args.g_m == 1 && args.g_n == 1 && args.g_k == 1) {
                        args.gemm_mode = 2; /* elementwise multiply */
                    } else if (args.g_b == 1 && args.g_m == 1 && args.g_n == 1
                               && args.g_k > 1) {
                        args.gemm_mode = 3; /* split-K dot product */
                    } else if (args.g_k == 1) {
                        args.gemm_mode = 4; /* outer / broadcast product */
                    }
                }
                if (swapped) {
                    const void *tmp = args.a;
                    args.a = args.b;
                    args.b = tmp;
                }
            }
        }
        fill_meta_args(&args, 2, &step->out, out_shape);
        if (!make_strides(args.arank, args.ashape, args.astride, &anumel) ||
            !make_strides(args.orank, args.oshape, args.ostride, &out_numel)) {
            status = QCD_STATUS_INVALID;
            free(result_owned);
            goto cleanup;
        }
        args.anumel = anumel;
        args.onumel = out_numel;
        if (step->arity == 2) {
            if (!make_strides(args.brank, args.bshape, args.bstride, &bnumel)) {
                status = QCD_STATUS_INVALID;
                free(result_owned);
                goto cleanup;
            }
            args.bnumel = bnumel;
        }

        if (step->arity == 2 && step->positions[0] > step->positions[1]) {
            int32_t tmp = pos[0]; pos[0] = pos[1]; pos[1] = tmp;
        }
        rc = spawn_kernel(args.mode, &args);
        if (!rc || args.error != 0) {
            status = QCD_STATUS_INTERNAL;
            free(result_owned);
            goto cleanup;
        }
        if (args.gemm_mode == 3) {
            reduce_dot_partials(plan->dtype_id, partial_buf, result_ptr);
        }

        /* Drop consumed operands (descending index keeps shifts valid). */
        if (step->arity == 2) {
            int32_t lo = pos[0] < pos[1] ? pos[0] : pos[1];
            int32_t hi = pos[0] < pos[1] ? pos[1] : pos[0];
            memmove(&live[hi], &live[hi + 1],
                    (size_t)(live_count - hi - 1) * sizeof(SwLive));
            live_count--;
            memmove(&live[lo], &live[lo + 1],
                    (size_t)(live_count - lo - 1) * sizeof(SwLive));
            live_count--;
        } else {
            memmove(&live[pos[0]], &live[pos[0] + 1],
                    (size_t)(live_count - pos[0] - 1) * sizeof(SwLive));
            live_count--;
        }
        result.ptr = result_ptr;
        result.owned = result_owned;
        result.rank = step->out.rank;
        result.has_labels = 1;
        memcpy(result.labels, step->out.labels,
               (size_t)result.rank * sizeof(int32_t));
        memcpy(result.shape, out_shape, (size_t)result.rank * sizeof(int64_t));
        live[live_count++] = result;

        for (k = 0; k < step->arity; ++k) {
            free(popped[k].owned);
        }
    }

    if (live_count != 1) {
        status = QCD_STATUS_INVALID;
        goto cleanup;
    }
    status = QCD_STATUS_OK;

cleanup:
    if (live != 0) {
        for (i = 0; i < live_count; ++i) {
            free(live[i].owned);
        }
        free(live);
    }
    return status;
}

static int plan_total_bytes(long long plan_addr, size_t *total_bytes)
{
    const uint8_t *data;
    int32_t header[3];
    if (plan_addr == 0 || total_bytes == 0) return 0;
    data = (const uint8_t *)(intptr_t)plan_addr;
    memcpy(header, data, sizeof(header));
    if ((uint32_t)header[0] != SW_EXEC_MAGIC) return 0;
    if ((uint32_t)header[1] != SW_EXEC_VERSION) return 0;
    if (header[2] <= 0 || (uint32_t)header[2] > SW_MAX_PLAN_BYTES) return 0;
    *total_bytes = (size_t)(uint32_t)header[2];
    return 1;
}

QCD_EINSUM_API int applyPlanQcd(long long set_ptrs, long long params)
{
    (void)set_ptrs;
    (void)params;
    /* Planning remains in pyqsw.einsum's pure-Python planner for this port. */
    return QCD_STATUS_INVALID;
}

QCD_EINSUM_API int applyContractQcd(long long plan_addr, long long tensors,
                                    long long out, long long params)
{
    size_t total_bytes = 0;
    SwPlan plan;
    int status;
    if (!plan_total_bytes(plan_addr, &total_bytes)) return QCD_STATUS_INVALID;
    if (!parse_plan((const uint8_t *)(intptr_t)plan_addr, total_bytes, &plan)) {
        return QCD_STATUS_INVALID;
    }
    status = execute_plan(&plan, tensors, out, params);
    free_plan(&plan);
    return status;
}

QCD_EINSUM_API int applyCompileQcd(long long plan_addr, long long params,
                                   long long out_context)
{
    size_t total_bytes = 0;
    SwContext *context = 0;
    if (out_context == 0) return QCD_STATUS_INVALID;
    if (!plan_total_bytes(plan_addr, &total_bytes)) return QCD_STATUS_INVALID;
    context = (SwContext *)calloc(1, sizeof(SwContext));
    if (context == 0) return QCD_STATUS_MEMORY;
    if (!parse_plan((const uint8_t *)(intptr_t)plan_addr, total_bytes,
                    &context->plan)) {
        free(context);
        return QCD_STATUS_INVALID;
    }
    (void)params;
    *((int64_t *)(intptr_t)out_context) = (int64_t)(intptr_t)context;
    return QCD_STATUS_OK;
}

QCD_EINSUM_API int applyCompiledQcd(long long context_addr, long long tensors,
                                    long long out, long long params)
{
    SwContext *context = (SwContext *)(intptr_t)context_addr;
    if (context == 0) return QCD_STATUS_INVALID;
    return execute_plan(&context->plan, tensors, out, params);
}

QCD_EINSUM_API void applyDestroyQcd(long long context_addr)
{
    SwContext *context = (SwContext *)(intptr_t)context_addr;
    if (context == 0) return;
    free_plan(&context->plan);
    free(context);
}

QCD_EINSUM_API void applyInitQcd(long long set_ptrs, long long params)
{
    (void)set_ptrs;
    (void)params;
}

QCD_EINSUM_API void applyEndQcd(long long set_ptrs, long long params)
{
    (void)set_ptrs;
    (void)params;
}
