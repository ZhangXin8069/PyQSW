/*
 * qsw_hop_span.c — straight-line LDM hop kernels compiled separately.
 *
 * Function prefixes are kept short (qsw_hsp128/qsw_hsp64) because swgcc 7.1
 * corrupts/collides slave symbol names around ~27 characters (the original
 * hop_ldm_span_c128_* macro-generated helpers hit that limit and were dropped
 * as implicit declarations).  The header stays static-inline for helpers; the
 * main entry is exported from this small translation unit.
 */
#include <crts.h>
#include <math.h>
#include <string.h>

#include "qsw_internal.h"
#include "qsw_gamma.h"

DEFINE_GAMMA_FUNC(gamma_c128, qsw_c128)
DEFINE_GAMMA_FUNC(gamma_c64, qsw_c64)

#undef HOP_SPAN_API
#define HOP_SPAN_API
#define HOP_SPAN_T qsw_c128
#define HOP_SPAN_GAMMA gamma_c128
#define HOP_SPAN_PREFIX qsw_hsp128
#include "qsw_hop_ldm_span.h"
#undef HOP_SPAN_T
#undef HOP_SPAN_GAMMA
#undef HOP_SPAN_PREFIX
#undef HOP_SPAN_API

#define HOP_SPAN_API
#define HOP_SPAN_T qsw_c64
#define HOP_SPAN_GAMMA gamma_c64
#define HOP_SPAN_PREFIX qsw_hsp64
#include "qsw_hop_ldm_span.h"
#undef HOP_SPAN_T
#undef HOP_SPAN_GAMMA
#undef HOP_SPAN_PREFIX
#undef HOP_SPAN_API
