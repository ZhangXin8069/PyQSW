"""Local unit tests for pyqsw.qsw ABI helpers and numpy Wilson reference."""
import unittest

import numpy as np

from pyqsw import qsw
from pyqsw.qsw import define, reference


class TestQswReference(unittest.TestCase):
    def test_layout_roundtrip(self):
        x, y, z, t = 4, 2, 2, 4
        g = np.arange(2 * 3 * 3 * 4 * x * y * z * (t // 2),
                      dtype=np.float32).reshape(2, 3, 3, 4, x, y, z, t // 2)
        full = reference.compact_gauge_to_full(g.astype(np.complex64))
        self.assertEqual(full.shape, (3, 3, 4, x, y, z, t))
        # Verify parity fold formula by reconstructing one component/site.
        for p in (0, 1):
            for t2 in range(t // 2):
                for xi in range(x):
                    for yi in range(y):
                        for zi in range(z):
                            tt = 2 * t2 + (((xi + yi + zi) & 1) ^ p)
                            np.testing.assert_allclose(
                                full[:, :, :, xi, yi, zi, tt],
                                g[p, :, :, :, xi, yi, zi, t2])

    def test_unit_gauge_wilson_hopping(self):
        x, y, z, t = 4, 4, 4, 4
        ht = t // 2
        gauge = np.zeros((2, 3, 3, 4, x, y, z, ht),
                         dtype=np.complex128)
        eye = np.eye(3, dtype=np.complex128)
        gauge[...] = eye.reshape(1, 3, 3, 1, 1, 1, 1, 1)
        rng = np.random.default_rng(7)
        src = (rng.standard_normal((4, 3, x, y, z, ht)) +
               1j * rng.standard_normal((4, 3, x, y, z, ht))).astype(
                   np.complex128)
        for target in (0, 1):
            out = reference.qcu_wilson_dslash_reference(src, gauge, target)
            self.assertEqual(out.shape, src.shape)
            self.assertTrue(np.all(np.isfinite(out)))
        # The kernel must be linear on the compact source.
        src2 = 2.0 * src
        out1 = reference.qcu_wilson_dslash_reference(src, gauge, 0)
        out2 = reference.qcu_wilson_dslash_reference(src2, gauge, 0)
        np.testing.assert_allclose(out2, 2.0 * out1, rtol=1e-12, atol=1e-12)

    def test_schur_reference_consistency(self):
        # Unit gauge, zero source: S is linear and keeps the compact shape.
        x, y, z, t = 4, 4, 4, 4
        ht = t // 2
        eye = np.eye(3, dtype=np.complex64)
        gauge = np.zeros((2, 3, 3, 4, x, y, z, ht), dtype=np.complex64)
        gauge[...] = eye.reshape(1, 3, 3, 1, 1, 1, 1, 1)
        src = np.zeros((4, 3, x, y, z, ht), dtype=np.complex64)
        A = reference.qcu_wilson_dslash_reference(src, gauge, 0)
        B = reference.qcu_wilson_dslash_reference(src, gauge, 1)
        self.assertEqual(A.shape, src.shape)
        self.assertEqual(B.shape, src.shape)
        self.assertTrue(np.all(A == 0))

    def test_define_helpers(self):
        params = define.make_params((4, 4, 4, 8), parity=1,
                                    data_type=define._LAT_C128_)
        self.assertEqual(params.shape, (58,))
        self.assertEqual(params[define._LAT_X_], 4)
        self.assertEqual(params[define._PARITY_], 1)
        argv = define.make_argv(0.05, data_type=define._LAT_C128_)
        self.assertEqual(argv.dtype, np.float64)
        self.assertEqual(argv.shape, (8,))
        word = define.encode_boundary_phase((1, 1, 1, -1))
        self.assertEqual(word, 8)
        self.assertEqual(define.decode_boundary_phase(word), (1, 1, 1, -1))
        self.assertTrue(hasattr(qsw, "applyWilsonDslashQsw"))
        distributed = define.make_params(
            (4, 4, 4, 4), parity=0, data_type=define._LAT_C128_, plan=0,
            grid=(2, 1, 1, 2), node_rank=3, node_size=4)
        self.assertEqual(
            [int(distributed[define._GRID_X_ + d]) for d in range(4)],
            [2, 1, 1, 2])
        self.assertEqual(distributed[define._NODE_RANK_], 3)
        self.assertEqual(distributed[define._NODE_SIZE_], 4)
        self.assertTrue(hasattr(qsw, "mpi_rank"))
        self.assertTrue(hasattr(qsw, "mpi_size"))


    @unittest.skipUnless(qsw.available(), "Sunway qsw native library unavailable")
    def test_native_solver_smoke(self):
        lat = (4, 4, 4, 4)
        x, y, z, t = lat
        ht = t // 2
        eye = np.eye(3, dtype=np.complex128)
        gauge = np.zeros((2, 3, 3, 4, x, y, z, ht), dtype=np.complex128)
        gauge[...] = eye.reshape(1, 3, 3, 1, 1, 1, 1, 1)
        rng = np.random.default_rng(3)
        src = (rng.standard_normal((4, 3, x, y, z, ht)) +
               1j * rng.standard_normal((4, 3, x, y, z, ht))).astype(
                   np.complex128)
        b = np.ascontiguousarray(np.stack([src, src], axis=0))
        out = np.zeros_like(b)
        params = define.make_params(lat, parity=0,
                                    data_type=define._LAT_C128_, plan=1,
                                    max_iter=100)
        argv = define.make_argv(0.17, atol=1e-9,
                                data_type=define._LAT_C128_)
        set_ptrs = np.zeros(101, dtype=np.int64)
        qsw.applyInitQsw(set_ptrs, params, argv)
        qsw.applyWilsonBistabCgQsw(out, b, gauge, set_ptrs, params)
        iterations = qsw.getCloverBistabCgIterationsQsw(set_ptrs, params)
        qsw.applyEndQsw(set_ptrs, params)
        self.assertGreater(iterations, 0)
        kappa = 1.0 / (2.0 * 0.17 + 8.0)
        full_x = (reference.compact_fermion_to_full(out[0], 0) +
                  reference.compact_fermion_to_full(out[1], 1))
        full_b = (reference.compact_fermion_to_full(b[0], 0) +
                  reference.compact_fermion_to_full(b[1], 1))
        full_g = reference.compact_gauge_to_full(gauge)
        residual = full_x - kappa * reference.wilson_hopping_full(
            full_x, full_g) - full_b
        self.assertLess(float(np.linalg.norm(residual) /
                              np.linalg.norm(full_b)), 1e-8)

if __name__ == "__main__":
    unittest.main()
