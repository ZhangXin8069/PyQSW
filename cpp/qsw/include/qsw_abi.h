#ifndef PYQSW_QSW_ABI_H
#define PYQSW_QSW_ABI_H

#include <stdint.h>

#if defined(_WIN32)
#define QSW_API __declspec(dllexport)
#else
#define QSW_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QSW_STATUS_OK = 0,
    QSW_STATUS_INVALID = 1,
    QSW_STATUS_MEMORY = 2,
    QSW_STATUS_INTERNAL = 3,
    QSW_STATUS_UNSUPPORTED = 4
};

/* Flat ABI mirrored from PyQCU/cuda-qcu:
 *   params   int32[58]
 *   argv     real[8] (float for c64 data type, double for c128)
 *   set_ptrs int64[101] (slot 100 = four-direction boundary phase mask)
 *
 * The first milestone implements stateless single-rank operations on the SW
 * slave array: applyInitQsw/applyEndQsw are lightweight validation hooks and
 * the compact-parity Wilson hopping kernel runs on 64 slave cores. */
QSW_API int applyInitQsw(long long set_ptrs, long long params, long long argv);
QSW_API int applyEndQsw(long long set_ptrs, long long params);

QSW_API int applyWilsonDslashQsw(long long fermion_out, long long fermion_in,
                                 long long gauge, long long set_ptrs,
                                 long long params);
QSW_API int testWilsonDslashQsw(long long fermion_out, long long fermion_in,
                                long long gauge, long long set_ptrs,
                                long long params);

/* Solver entries reserved for the next milestone (fail closed now). */
QSW_API int applyWilsonBistabCgQsw(long long fermion_out, long long fermion_in,
                                   long long gauge, long long set_ptrs,
                                   long long params);
QSW_API int applyWilsonBistabCgDslashQsw(long long fermion_out,
                                         long long fermion_in, long long gauge,
                                         long long set_ptrs, long long params);
QSW_API int applyWilsonCgQsw(long long fermion_out, long long fermion_in,
                             long long gauge, long long set_ptrs,
                             long long params);
QSW_API int applyWilsonCgDslashQsw(long long fermion_out, long long fermion_in,
                                   long long gauge, long long set_ptrs,
                                   long long params);
QSW_API int getCloverBistabCgIterationsQsw(long long set_ptrs, long long params);

/* SW MPI helpers (needed because mpi4py is not reliable in the SWPyTorch
 * runtime; the Python process must be launched directly as the bsub task). */
QSW_API int getMpiRankQsw(void);
QSW_API int getMpiSizeQsw(void);
QSW_API int barrierMpiQsw(void);
QSW_API int finalizeMpiQsw(void);

#ifdef __cplusplus
}
#endif

#endif
