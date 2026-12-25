#ifndef PYQSW_QSW_GAMMA_H
#define PYQSW_QSW_GAMMA_H

/* Gamma transform from KUPL/QCU's spinor basis:
 *   sign = +1 -> (1 - gamma_dir), sign = -1 -> (1 + gamma_dir).
 * Directions: 0=x, 1=y, 2=z, 3=t. */
#define DEFINE_GAMMA_FUNC(NAME, T)                                              \
static inline __attribute__((always_inline)) void NAME(int dir, int sign,       \
                                                     const T v[4], T h[4])                       \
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


#endif /* PYQSW_QSW_GAMMA_H */
