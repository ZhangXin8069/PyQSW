"""Local unit tests for pyqsw.qsw ABI helpers and numpy Wilson reference."""
import os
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


    def test_laplacian_reference_and_native(self):
        x, y, z = 4, 4, 4
        rng = np.random.default_rng(5)
        field = (rng.standard_normal((3, x, y, z)) +
                 1j * rng.standard_normal((3, x, y, z))).astype(np.complex128)
        # Unit gauge: 6*psi - sum neighbours.
        ref = reference.laplacian_reference(field)
        expected = 6.0 * field
        for axis in (1, 2, 3):
            expected = expected - np.roll(field, -1, axis) - np.roll(field, 1, axis)
        np.testing.assert_allclose(ref, expected, rtol=1e-12, atol=1e-12)
        # Non-trivial gauge: compare with an explicit matrix contraction.
        gauge = (rng.standard_normal((3, 3, 3, x, y, z)) +
                 1j * rng.standard_normal((3, 3, 3, x, y, z))).astype(np.complex128)
        ref_g = reference.laplacian_reference(field, gauge)
        self.assertEqual(ref_g.shape, field.shape)
        if not qsw.available():
            return
        lat = (x, y, z, 1)
        params = define.make_params(lat, parity=0,
                                    data_type=define._LAT_C128_, plan=-2)
        argv = define.make_argv(0.17, data_type=define._LAT_C128_)
        set_ptrs = np.zeros(101, dtype=np.int64)
        out = np.zeros_like(field)
        qsw.applyInitQsw(set_ptrs, params, argv)
        qsw.applyLaplacianQsw(out, field, gauge, set_ptrs, params)
        qsw.applyEndQsw(set_ptrs, params)
        rel = float(np.linalg.norm(out - ref_g) / np.linalg.norm(ref_g))
        self.assertLess(rel, 1e-10)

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

class TestQswTorchBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - torch is optional locally
            raise unittest.SkipTest(f"torch unavailable: {exc}")
        from pyqsw.qsw import torch_backend
        cls.torch = torch
        cls.tb = torch_backend

    def _random_gauge(self, x, y, z, t, seed=11):
        rng = np.random.default_rng(seed)
        g = np.empty((3, 3, 4, x, y, z, t), dtype=np.complex64)
        for d in range(4):
            q = (rng.standard_normal((x, y, z, t, 3, 3)) +
                 1j * rng.standard_normal((x, y, z, t, 3, 3)))
            q, _ = np.linalg.qr(q)
            q = np.moveaxis(q, -2, 0)
            q = np.moveaxis(q, -1, 0)
            g[:, :, d] = q
        return g

    def test_faddeev_leverrier_inverse_fallback(self):
        torch = self.torch
        tb = self.tb
        rng = np.random.default_rng(123)
        a = (rng.standard_normal((12, 12, 3)) +
             1j * rng.standard_normal((12, 12, 3))).astype(np.complex128)
        for i in range(12):
            a[i, i, :] += 4.0
        batched = torch.from_numpy(a).permute(2, 0, 1).contiguous()
        inv = tb._faddeev_leverrier_inverse(batched)
        eye = torch.eye(12, dtype=batched.dtype).unsqueeze(0).expand(
            3, -1, -1)
        self.assertLess(
            float(torch.max(torch.abs(batched @ inv - eye))), 1e-10)

    def test_inverse_chunked_batch_and_nonfinite_linalg_fallback(self):
        torch = self.torch
        tb = self.tb
        rng = np.random.default_rng(124)
        n = 130
        a = (rng.standard_normal((12, 12, n)) +
             1j * rng.standard_normal((12, 12, n))).astype(np.complex128)
        for i in range(12):
            a[i, i, :] += 4.0
        # inverse() expects a clover-shaped tensor whose trailing dims flatten
        # to n sites; use the canonical [12,12,1,1,1,n] layout here.
        clover = torch.from_numpy(a).permute(2, 0, 1).reshape(
            12, 12, 1, 1, 1, n).contiguous()
        inv = tb.inverse(clover)
        ident = torch.einsum(
            "ijp,jkp->ikp", clover.reshape(12, 12, -1),
            inv.reshape(12, 12, -1))
        eye = torch.eye(12, dtype=ident.dtype).reshape(12, 12, 1).expand(
            12, 12, n)
        self.assertLess(float(torch.max(torch.abs(ident - eye))), 1e-10)
        original = torch.linalg.inv

        def nonfinite_inv(value):
            return torch.full_like(value, complex(float("nan"), 0.0))

        torch.linalg.inv = nonfinite_inv
        try:
            inv_fallback = tb.inverse(clover)
        finally:
            torch.linalg.inv = original
        self.assertTrue(bool(torch.all(torch.isfinite(inv_fallback))))
        self.assertLess(
            float(torch.max(torch.abs(inv_fallback - inv))), 1e-10)

    def test_chunked_complex_reduction_sw_contract(self):
        from pyqsw import cann
        from pyqsw.torch.tools import _linalg
        torch = self.torch
        tb = self.tb
        rng = np.random.default_rng(125)
        n = 20000
        value = (rng.standard_normal(n) +
                 1j * rng.standard_normal(n)).astype(np.complex128)
        tensor = torch.from_numpy(value)
        total = complex(cann.sum_chunked(tensor).item())
        self.assertLess(abs(total - complex(np.sum(value))), 1e-9)
        inner = complex(cann.vdot(tensor, tensor).item())
        self.assertLess(
            abs(inner - complex(np.sum(np.conj(value) * value))), 1e-7)
        self.assertLess(
            abs(tb.norm_torch(tensor) - float(np.linalg.norm(value))), 1e-10)
        batch = torch.from_numpy(value.reshape(2, n // 2))
        row_sums = cann.sum_chunked(batch, dim=1)
        expected = np.sum(value.reshape(2, n // 2), axis=1)
        self.assertLess(
            float(torch.max(torch.abs(row_sums - torch.from_numpy(expected)))),
            1e-9)
        gram_diag = _linalg.batch_vdot(batch, batch)
        self.assertLess(
            float(torch.max(torch.abs(
                gram_diag - torch.from_numpy(
                    np.sum(np.conj(value.reshape(2, n // 2)) *
                           value.reshape(2, n // 2), axis=1))))), 1e-7)

    def test_native_wilson_dslash_general_gauge(self):
        if not qsw.available():
            return
        X = Y = Z = T = 2
        Ht = T // 2
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            tol = 1e-12 if npdt is np.complex128 else 1e-5
            rng = np.random.default_rng(20261021)
            gshape = (2, 3, 3, 4, X, Y, Z, Ht)
            srcshape = (4, 3, X, Y, Z, Ht)
            gauge = (rng.standard_normal(gshape) +
                     1j * rng.standard_normal(gshape)).astype(npdt) * 0.04
            src = (rng.standard_normal(srcshape) +
                   1j * rng.standard_normal(srcshape)).astype(npdt)
            sp = np.zeros(101, dtype=np.int64)
            for target in (0, 1):
                params = define.make_params(
                    (X, Y, Z, T), parity=target, data_type=dtid, plan=1,
                    max_iter=10)
                argv = define.make_argv(0.1, atol=1e-6, csw=1.0,
                                        data_type=dtid)
                qsw.applyInitQsw(sp, params, argv)
                out = np.zeros(srcshape, dtype=npdt)
                qsw.applyWilsonDslashQsw(
                    out.reshape(-1), src.reshape(-1), gauge.reshape(-1),
                    sp, params)
                expected = reference.qcu_wilson_dslash_reference(
                    src, gauge, target)
                self.assertLess(
                    float(np.max(np.abs(out - expected))), tol)
                qsw.applyEndQsw(sp, params)

    def test_clover_make_inverse_and_dslash(self):
        torch = self.torch
        tb = self.tb
        x, y, z, t = 2, 2, 2, 4
        g = self._random_gauge(x, y, z, t)
        gt = torch.tensor(g)
        ge = tb._full_gauge_to_compact(gt)
        rng = np.random.default_rng(12)
        field = torch.tensor(
            (rng.standard_normal((4, 3, x, y, z, t // 2)) +
             1j * rng.standard_normal((4, 3, x, y, z, t // 2))).astype(
                 np.complex64))
        kappa = 1.0 / (2.0 * 0.1 + 8.0)
        clover = tb.make_clover(gt, kappa, csw=1.0)
        cl0, cl1 = tb.split_clover_parity(clover)
        for clp in (cl0, cl1):
            a = tb.add_I(clp)
            inv = tb.inverse(a)
            ident = torch.einsum("ijp,jkp->ikp", a.reshape(12, 12, -1),
                                 inv.reshape(12, 12, -1))
            target = torch.eye(12, dtype=ident.dtype).reshape(12, 12, 1)
            self.assertLess(float(torch.max(torch.abs(ident - target))), 1e-4)
        out = tb.qcu_clover_dslash_reference_torch(field, ge, 0.1, 0, csw=1.0)
        self.assertEqual(tuple(out.shape), tuple(field.shape))
        self.assertTrue(bool(torch.all(torch.isfinite(out))))

    def test_native_clover_schur_dslash_general(self):
        if not qsw.available():
            return
        X = Y = Z = 2
        T = 4
        Ht = T // 2
        rng = np.random.default_rng(7711)
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            tol = 1e-11 if npdt is np.complex128 else 2e-5
            gshape = (2, 3, 3, 4, X, Y, Z, Ht)
            gauge = (rng.standard_normal(gshape) +
                     1j * rng.standard_normal(gshape)).astype(npdt) * 0.04
            sp = np.zeros(101, dtype=np.int64)
            params = define.make_params(
                (X, Y, Z, T), parity=0, data_type=dtid, plan=2)
            argv = define.make_argv(0.1, atol=1e-6, csw=1.0, data_type=dtid)
            qsw.applyInitQsw(sp, params, argv)
            cl = []
            ci = []
            for parity in (0, 1):
                ppar = params.copy()
                ppar[define._PARITY_] = parity
                a = np.zeros((4, 3, 4, 3, X, Y, Z, Ht), dtype=npdt)
                ai = np.zeros_like(a)
                qsw.applyCloversQsw(a, ai, gauge, sp, ppar)
                cl.append(a)
                ci.append(ai)
            qsw.applyEndQsw(sp, params)
            params = define.make_params(
                (X, Y, Z, T), parity=1, data_type=dtid, plan=1)
            qsw.applyInitQsw(sp, params, argv)
            kappa = 1.0 / (2.0 * 0.1 + 8.0)
            src = (rng.standard_normal((4, 3, X, Y, Z, Ht)) +
                   1j * rng.standard_normal((4, 3, X, Y, Z, Ht))).astype(npdt)
            for parity in (0, 1):
                other = 1 - parity
                ppar = params.copy()
                ppar[define._PARITY_] = parity
                out = np.zeros_like(src)
                qsw.applyCloverBistabCgDslashQsw(
                    out, src, gauge, cl[0], cl[1], ci[0], ci[1], sp, ppar)
                tmp = reference.qcu_wilson_dslash_reference(
                    src, gauge, other)
                mat = ci[other].reshape(12, 12, -1)
                tmp = np.einsum(
                    "ijp,jp->ip", mat, tmp.reshape(12, -1)).reshape(src.shape)
                tmp = reference.qcu_wilson_dslash_reference(
                    tmp, gauge, parity)
                mat = cl[parity].reshape(12, 12, -1)
                expected = np.einsum(
                    "ijp,jp->ip", mat, src.reshape(12, -1)).reshape(src.shape)
                expected = expected - (kappa ** 2) * tmp
                self.assertLess(
                    float(np.max(np.abs(out - expected))), tol)
            qsw.applyEndQsw(sp, params)

    def test_stout_unitarity_and_covariance(self):
        torch = self.torch
        tb = self.tb
        x, y, z, t = 2, 2, 2, 4
        g = self._random_gauge(x, y, z, t)
        gt = torch.tensor(g)
        ge = tb._full_gauge_to_compact(gt)
        out = tb.stout_smear_torch(ge, nstep=1, rho=0.12)
        full = reference.compact_gauge_to_full(out.numpy())
        prod = np.einsum("ab...,cb...->ac...", full.conj(), full)
        eye = np.eye(3).reshape(3, 3, 1, 1, 1, 1, 1)
        self.assertLess(float(np.max(np.abs(prod - eye))), 1e-4)
        same = tb.stout_smear_torch(ge, nstep=1, rho=0.0)
        self.assertLess(float(torch.max(torch.abs(same - ge))), 1e-6)
        # Gauge covariance on the full lattice.
        rng = np.random.default_rng(13)
        lam = np.empty((x, y, z, t, 3, 3), dtype=np.complex64)
        for idx in np.ndindex(x, y, z, t):
            q, _ = np.linalg.qr(rng.standard_normal((3, 3)) +
                                1j * rng.standard_normal((3, 3)))
            lam[idx] = q
        lam_t = np.moveaxis(lam, -2, 0)
        lam_t = np.moveaxis(lam_t, -1, 0)
        u_new = np.empty_like(g)
        for d, axis in enumerate((2, 3, 4, 5)):
            lam_shift = np.roll(lam_t, -1, axis=axis)
            lam_dag = np.conj(np.swapaxes(lam_shift, 0, 1))
            ud = g[:, :, d, ...]
            u_new[:, :, d, ...] = np.einsum("ab...,bc...,cd...->ad...", lam_t,
                                            ud, lam_dag)
        out2 = tb.stout_smear_torch(tb._full_gauge_to_compact(torch.tensor(u_new)),
                                    nstep=1, rho=0.12)
        full2 = reference.compact_gauge_to_full(out2.numpy())
        expected = np.empty_like(full)
        for d, axis in enumerate((2, 3, 4, 5)):
            lam_shift = np.roll(lam_t, -1, axis=axis)
            lam_dag = np.conj(np.swapaxes(lam_shift, 0, 1))
            expected[:, :, d, ...] = np.einsum(
                "ab...,bc...,cd...->ad...", lam_t, full[:, :, d, ...], lam_dag)
        self.assertLess(float(np.max(np.abs(full2 - expected))), 1e-4)

    def test_torch_solvers_residual(self):
        torch = self.torch
        tb = self.tb
        x, y, z, t = 2, 2, 2, 4
        g = self._random_gauge(x, y, z, t)
        gt = torch.tensor(g)
        ge = tb._full_gauge_to_compact(gt)
        rng = np.random.default_rng(14)
        field_in = torch.tensor(
            (rng.standard_normal((2, 4, 3, x, y, z, t // 2)) +
             1j * rng.standard_normal((2, 4, 3, x, y, z, t // 2))).astype(
                 np.complex64))
        mass = 0.1
        kappa = 1.0 / (2.0 * mass + 8.0)
        gfull = tb._compact_gauge_full(ge)
        for solver in (tb.solve_wilson_bistabcg_torch,
                       tb.solve_wilson_cg_torch):
            out = torch.zeros_like(field_in)
            it = solver(out, field_in, ge, mass, atol=1e-4, max_iter=100)
            self.assertGreater(it, 0)
            r0 = out[0] - kappa * tb._dslash_pre_compact(
                out[1], gfull, 0) - field_in[0]
            r1 = out[1] - kappa * tb._dslash_pre_compact(
                out[0], gfull, 1) - field_in[1]
            rms = float(torch.sqrt(torch.mean(torch.abs(r0) ** 2) +
                                   torch.mean(torch.abs(r1) ** 2)))
            self.assertLess(rms, 1e-3)

    def test_native_stout_and_clover_smoke(self):
        if not qsw.available():
            return
        x, y, z, t = 2, 2, 2, 4
        ht = t // 2
        rng = np.random.default_rng(33)
        compact = np.empty((2, 3, 3, 4, x, y, z, ht), dtype=np.complex128)
        for xi in range(x):
            for yi in range(y):
                for zi in range(z):
                    for ti in range(t):
                        for d in range(4):
                            q, _ = np.linalg.qr(
                                rng.standard_normal((3, 3)) +
                                1j * rng.standard_normal((3, 3)))
                            p = (xi + yi + zi + ti) & 1
                            compact[p, :, :, d, xi, yi, zi,
                                    (ti - (((xi + yi + zi) & 1) ^ p)) // 2] = q
        sp = np.zeros(101, dtype=np.int64)
        params = define.make_params((x, y, z, t), data_type=define._LAT_C128_,
                                    plan=-1)
        argv = define.make_argv(0.1, atol=1e-8, data_type=define._LAT_C128_)
        qsw.applyInitQsw(sp, params, argv)
        out = np.zeros_like(compact)
        qsw.applyStoutSmearQsw(out, compact, sp, params, nstep=1, rho=0.12,
                               dir_ignore=4, staple_convention="quda")
        # SU(3) unitarity of every smeared link.
        full = reference.compact_gauge_to_full(out)
        prod = np.einsum("ab...,cb...->ac...", full.conj(), full)
        eye = np.eye(3).reshape(3, 3, 1, 1, 1, 1, 1)
        self.assertLess(float(np.max(np.abs(prod - eye))), 1e-6)
        qsw.applyEndQsw(sp, params)

        # Clover onsite inverse and Clover-dslash consistency.
        cl = np.zeros((4, 3, 4, 3, x, y, z, ht), dtype=np.complex128)
        ci = np.zeros_like(cl)
        params = define.make_params((x, y, z, t), parity=0,
                                    data_type=define._LAT_C128_, plan=2)
        qsw.applyInitQsw(sp, params, argv)
        qsw.applyCloversQsw(cl, ci, compact, sp, params)
        mat = np.transpose(cl, (4, 5, 6, 7, 0, 1, 2, 3)).reshape(-1, 12, 12)
        inv = np.transpose(ci, (4, 5, 6, 7, 0, 1, 2, 3)).reshape(-1, 12, 12)
        ident = np.broadcast_to(np.eye(12), mat.shape)
        self.assertLess(float(np.max(np.abs(mat @ inv - ident))), 1e-9)
        psi = (rng.standard_normal((4, 3, x, y, z, ht)) +
               1j * rng.standard_normal((4, 3, x, y, z, ht)))
        d1 = np.zeros_like(psi)
        d2 = np.zeros_like(psi)
        qsw.applyCloverDslashQsw(d1, psi, compact, sp, params)
        qsw.applyDslashQsw(d2, psi, compact, ci, sp, params)
        np.testing.assert_allclose(d1, d2, rtol=1e-10, atol=1e-10)
        qsw.applyEndQsw(sp, params)

    def test_native_mg_coarse_dslash_wide(self):
        if not qsw.available():
            return
        E = 4
        X = Y = Z = T = 2
        pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        signs = (1, -1)
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            rng = np.random.default_rng(432)
            sit = (rng.standard_normal((E, E, X, Y, Z, T)) +
                   1j * rng.standard_normal((E, E, X, Y, Z, T))).astype(npdt)
            hop_nn = (rng.standard_normal((2, 4, E, E, X, Y, Z, T)) +
                      1j * rng.standard_normal((2, 4, E, E, X, Y, Z, T))
                      ).astype(npdt)
            hop_diag = (rng.standard_normal((2, 2, 6, E, E, X, Y, Z, T)) +
                        1j * rng.standard_normal((2, 2, 6, E, E, X, Y, Z, T))
                        ).astype(npdt)
            v = (rng.standard_normal((E, X, Y, Z, T)) +
                 1j * rng.standard_normal((E, X, Y, Z, T))).astype(npdt)
            out = np.zeros_like(v)
            sp = np.zeros(101, dtype=np.int64)
            params = define.make_params((2, 2, 2, 2), data_type=dtid, plan=1,
                                        set_index=5)
            argv = define.make_argv(0.1, data_type=dtid)
            params[define._MG_LEVEL1_E_] = E
            params[define._MG_LEVEL1_X_] = X
            params[define._MG_LEVEL1_Y_] = Y
            params[define._MG_LEVEL1_Z_] = Z
            params[define._MG_LEVEL1_T_] = T
            qsw.applyInitQsw(sp, params, argv)
            qsw.applyMultigridCoarseDslashWideQsw(
                out, v, sit, hop_nn, hop_diag, sp, params)
            qsw.applyEndQsw(sp, params)
            ref = np.einsum("EeXYZT,eXYZT->EXYZT", sit, v)
            for d in range(4):
                ref += np.einsum("EeXYZT,eXYZT->EXYZT", hop_nn[0, d],
                                 np.roll(v, -1, axis=d + 1))
                ref += np.einsum("EeXYZT,eXYZT->EXYZT", hop_nn[1, d],
                                 np.roll(v, 1, axis=d + 1))
            for pi, (d1, d2) in enumerate(pairs):
                for s1i, s1 in enumerate(signs):
                    for s2i, s2 in enumerate(signs):
                        shift = [0, 0, 0, 0]
                        shift[d1] = -s1
                        shift[d2] = -s2
                        vs = np.roll(v, tuple(shift), axis=(1, 2, 3, 4))
                        ref += np.einsum("EeXYZT,eXYZT->EXYZT",
                                         hop_diag[s1i, s2i, pi], vs)
            tol = 1e-11 if npdt is np.complex128 else 1e-5
            self.assertLess(float(np.max(np.abs(out - ref))), tol)

    def test_native_mg_a_coarse_solve(self):
        if not qsw.available():
            return
        E = 2
        X = Y = Z = T = 2
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            rng = np.random.default_rng(517)
            sit = np.zeros((E, E, X, Y, Z, T), dtype=npdt)
            for o in range(E):
                sit[o, o] = (rng.standard_normal((X, Y, Z, T)) +
                             1j * rng.standard_normal((X, Y, Z, T)))
                sit[o, o] += 2.0
            hop_nn = 0.05 * ((rng.standard_normal((2, 4, E, E, X, Y, Z, T)) +
                              1j * rng.standard_normal(
                                  (2, 4, E, E, X, Y, Z, T))).astype(npdt))
            hop_diag = 0.05 * ((rng.standard_normal(
                (2, 2, 6, E, E, X, Y, Z, T)) +
                1j * rng.standard_normal(
                    (2, 2, 6, E, E, X, Y, Z, T))).astype(npdt))
            b = (rng.standard_normal((E, X, Y, Z, T)) +
                 1j * rng.standard_normal((E, X, Y, Z, T))).astype(npdt)
            x = np.zeros_like(b)
            sp = np.zeros(101, dtype=np.int64)
            params = define.make_params((2, 2, 2, 2), data_type=dtid, plan=1,
                                        set_index=6)
            argv = define.make_argv(0.1, data_type=dtid)
            params[define._MG_LEVEL1_E_] = E
            params[define._MG_LEVEL1_X_] = X
            params[define._MG_LEVEL1_Y_] = Y
            params[define._MG_LEVEL1_Z_] = Z
            params[define._MG_LEVEL1_T_] = T
            qsw.applyInitQsw(sp, params, argv)
            its = qsw.applyMultigridACoarseSolveQsw(
                x, b, sit, hop_nn, hop_diag, sp, params, 100, 1e-8)
            ax = np.zeros_like(x)
            qsw.applyMultigridCoarseDslashWideQsw(
                ax, x, sit, hop_nn, hop_diag, sp, params)
            qsw.applyEndQsw(sp, params)
            rel = float(np.linalg.norm(ax - b) /
                        max(np.linalg.norm(b), 1e-30))
            self.assertGreaterEqual(its, 0)
            self.assertLess(rel, 1e-5 if npdt is np.complex128 else 1e-3)
            # hop_diag=None means zero diagonal stencil (upstream A-basis).
            x2 = np.zeros_like(b)
            qsw.applyInitQsw(sp, params, argv)
            its2 = qsw.applyMultigridACoarseSolveQsw(
                x2, b, sit, hop_nn, None, sp, params, 100, 1e-8)
            hd0 = np.zeros_like(hop_diag)
            ax2 = np.zeros_like(x2)
            qsw.applyMultigridCoarseDslashWideQsw(
                ax2, x2, sit, hop_nn, hd0, sp, params)
            qsw.applyEndQsw(sp, params)
            rel2 = float(np.linalg.norm(ax2 - b) /
                         max(np.linalg.norm(b), 1e-30))
            self.assertGreaterEqual(its2, 0)
            self.assertLess(rel2, 1e-5 if npdt is np.complex128 else 1e-3)

    def test_native_mg_physical_transfer(self):
        if not qsw.available():
            return
        E, e = 2, 3
        Xf = Yf = Zf = 4
        Tf = 4
        Xc = Yc = Zc = 2
        Tc = 1
        bx = by = bz = 2
        bt = Tf // Tc
        half_t = Tf // 2
        sites32 = Xf * Yf * Zf * half_t
        cvol = Xc * Yc * Zc * Tc

        def nidx(i, comp, x, y, z, tf):
            xc, dx = divmod(x, bx)
            yc, dy = divmod(y, by)
            zc, dz = divmod(z, bz)
            tc, dt = divmod(tf, bt)
            return (((((((((i * e + comp) * Xc + xc) * bx + dx) * Yc + yc) *
                         by + dy) * Zc + zc) * bz + dz) * Tc + tc) * bt + dt)

        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            rng = np.random.default_rng(613)
            shape = (E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt)
            null = (rng.standard_normal(shape) +
                    1j * rng.standard_normal(shape)).astype(npdt)
            coarse = (rng.standard_normal((E, Xc, Yc, Zc, Tc)) +
                      1j * rng.standard_normal((E, Xc, Yc, Zc, Tc))
                      ).astype(npdt)
            fine = (rng.standard_normal((2, e, Xf, Yf, Zf, half_t)) +
                    1j * rng.standard_normal((2, e, Xf, Yf, Zf, half_t))
                    ).astype(npdt)
            fine_out = np.zeros_like(fine)
            coarse_out = np.zeros_like(coarse)
            sp = np.zeros(101, dtype=np.int64)
            params = define.make_params((Xf, Yf, Zf, Tf), data_type=dtid,
                                        plan=1)
            qsw.applyMultigridPhysicalProlongQsw(
                fine_out, coarse, null, sp, params, E, e,
                Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc)
            qsw.applyMultigridPhysicalRestrictQsw(
                coarse_out, fine, null, sp, params, E, e,
                Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc)
            # NumPy reference for prolongation
            ref_f = np.zeros_like(fine)
            for x in range(Xf):
                for y in range(Yf):
                    for z in range(Zf):
                        eo = (x + y + z) & 1
                        for tf in range(Tf):
                            slot = eo ^ (tf & 1)
                            tc = tf // 2
                            cs = (((x // bx) * Yc + y // by) * Zc +
                                  z // bz) * Tc + tf // bt
                            site = ((x * Yf + y) * Zf + z) * half_t + tc
                            for comp in range(e):
                                s = 0j
                                for i in range(E):
                                    s += (null.reshape(-1)[nidx(i, comp, x, y, z, tf)] *
                                          coarse.reshape(-1)[i * cvol + cs])
                                ref_f[slot, comp].reshape(-1)[site] = npdt(s)
            tol = 1e-12 if npdt is np.complex128 else 5e-5
            self.assertLess(float(np.max(np.abs(fine_out - ref_f))), tol)
            # Adjointness <R f, c> = <f, P c>
            left = np.vdot(coarse_out, coarse)
            right = np.vdot(fine, fine_out)
            scale = max(abs(left), abs(right), 1.0)
            self.assertLess(abs(left - right) / scale, tol)

    def test_native_mg_strict_transfer(self):
        if not qsw.available():
            return
        E, e = 2, 3
        Xf = Yf = Zf = 4
        Tf = 4
        Xc = Yc = Zc = 2
        Tc = 2
        bx = by = bz = 2
        bt = Tf // Tc
        Ht = Tf // 2
        half_sites = Xf * Yf * Zf * Ht
        cvol = Xc * Yc * Zc * Tc
        null_shape = (E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt)

        def nidx(i, comp, x, y, z, tf):
            xc, dx = divmod(x, bx)
            yc, dy = divmod(y, by)
            zc, dz = divmod(z, bz)
            tc, dt = divmod(tf, bt)
            return (((((((((i * e + comp) * Xc + xc) * bx + dx) * Yc +
                          yc) * by + dy) * Zc + zc) * bz + dz) * Tc +
                     tc) * bt + dt)

        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            tol = 1e-12 if npdt is np.complex128 else 5e-5
            rng = np.random.default_rng(919)
            null = (rng.standard_normal(null_shape) +
                    1j * rng.standard_normal(null_shape)).astype(npdt)
            coarse = (rng.standard_normal((E, Xc, Yc, Zc, Tc)) +
                      1j * rng.standard_normal((E, Xc, Yc, Zc, Tc))
                      ).astype(npdt)
            fine = (rng.standard_normal((e, Xf, Yf, Zf, Ht)) +
                    1j * rng.standard_normal((e, Xf, Yf, Zf, Ht))
                    ).astype(npdt)
            fine_out = np.zeros_like(fine)
            coarse_out = np.zeros_like(coarse)
            sp = np.zeros(101, dtype=np.int64)
            params = define.make_params((Xf, Yf, Zf, Tf), data_type=dtid,
                                        plan=1)
            null_flat = null.reshape(-1)
            coarse_flat = coarse.reshape(-1)
            for parity in (0, 1):
                fine_out[...] = 0
                coarse_out[...] = 0
                qsw.applyMultigridStrictProLongQsw(
                    fine_out, coarse, null, sp, params, E, e,
                    Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity)
                qsw.applyMultigridStrictRestrictQsw(
                    coarse_out, fine, null, sp, params, E, e,
                    Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity)
                ref_f = np.zeros_like(fine)
                for x in range(Xf):
                    for y in range(Yf):
                        for z in range(Zf):
                            xc, yc, zc = x // bx, y // by, z // bz
                            bit = parity ^ ((x + y + z) & 1)
                            for th in range(Ht):
                                tf = 2 * th + bit
                                tc = tf // bt
                                for comp in range(e):
                                    s_val = 0j
                                    for i in range(E):
                                        s_val += (
                                            null_flat[nidx(i, comp, x, y, z, tf)] *
                                            coarse_flat[i * cvol +
                                                        (((xc * Yc + yc) * Zc +
                                                          zc) * Tc + tc)])
                                    ref_f[comp, x, y, z, th] = npdt(s_val)
                self.assertLess(
                    float(np.max(np.abs(fine_out - ref_f))), tol)
                left = np.vdot(coarse_out, coarse)
                right = np.vdot(fine, fine_out)
                scale = max(abs(left), abs(right), 1.0)
                self.assertLess(abs(left - right) / scale, tol)

    def test_native_mg_strict_coarse(self):
        if not qsw.available():
            return
        E = 3
        X, Y, Z, T = 2, 2, 2, 4
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            tol = 1e-12 if npdt is np.complex128 else 5e-5
            rng = np.random.default_rng(4242)
            fin = (rng.standard_normal((E, X, Y, Z, T)) +
                   1j * rng.standard_normal((E, X, Y, Z, T))).astype(npdt)
            links = (rng.standard_normal((2, 4, E, E, X, Y, Z, T)) +
                     1j * rng.standard_normal((2, 4, E, E, X, Y, Z, T))
                     ).astype(npdt)
            onsite = (rng.standard_normal((2, E, E, X, Y, Z, T)) +
                      1j * rng.standard_normal((2, E, E, X, Y, Z, T))
                      ).astype(npdt)
            sp = np.zeros(101, dtype=np.int64)
            sp[0] = 1
            params = define.make_params((X, Y, Z, T), data_type=dtid,
                                        plan=1)
            for onsite_index in (-1, 1):
                out = np.zeros_like(fin)
                qsw.applyMultigridStrictCoarseQsw(
                    out, fin, links, onsite, sp, params, E, X, Y, Z, T,
                    onsite_index)
                ref = np.zeros_like(fin)
                if onsite_index >= 0:
                    ref += np.einsum("roXYZT,oXYZT->rXYZT",
                                     onsite[onsite_index], fin)
                for dim in range(4):
                    ref += np.einsum(
                        "roXYZT,oXYZT->rXYZT", links[0, dim],
                        np.roll(fin, -1, axis=dim + 1))
                    b = np.roll(links[1, dim], 1, axis=dim + 2)
                    ref += np.einsum(
                        "crXYZT,cXYZT->rXYZT", b.conj(),
                        np.roll(fin, 1, axis=dim + 1))
                self.assertLess(float(np.max(np.abs(out - ref))), tol)

    def test_native_mg_strict_prepare_reconstruct_matpc(self):
        if not qsw.available():
            return
        E = 3
        X, Y, Z, T = 2, 2, 2, 4
        Ht = T // 2
        spatial_count = X * Y * Z
        vol = spatial_count * T
        half_vol = spatial_count * Ht

        def compact_indices(parity):
            """Return (flat_full_indices, parity_order_compact_indices)."""
            full_idx = []
            comp_idx = []
            for th in range(Ht):
                for x in range(X):
                    for y in range(Y):
                        for z in range(Z):
                            sp = (x * Y + y) * Z + z
                            sp_par = (x + y + z) & 1
                            t = 2 * th + (parity ^ sp_par)
                            full_idx.append(sp * T + t)
                            comp_idx.append(sp * Ht + th)
            return full_idx, comp_idx

        def to_compact(full_arr, parity):
            fi, ci = compact_indices(parity)
            out = np.zeros((E, half_vol), dtype=full_arr.dtype)
            for comp in range(E):
                out[comp, ci] = full_arr.reshape(-1)[
                    comp * vol + np.asarray(fi)]
            return out

        def onsite_compact(full_rhs, parity, onsite, onsite_index=1):
            out = np.zeros((E, half_vol), dtype=full_rhs.dtype)
            for th in range(Ht):
                for x in range(X):
                    for y in range(Y):
                        for z in range(Z):
                            sp = (x * Y + y) * Z + z
                            bit = parity ^ ((x + y + z) & 1)
                            t = 2 * th + bit
                            ci = sp * Ht + th
                            for row in range(E):
                                val = 0j
                                for col in range(E):
                                    val += onsite[onsite_index, row, col,
                                                  x, y, z, t] * \
                                        full_rhs[col, x, y, z, t]
                                out[row, ci] = val
            return out

        def hop(in_compact, target_parity, links, base=None):
            out = np.zeros_like(in_compact)
            for th in range(Ht):
                for x in range(X):
                    for y in range(Y):
                        for z in range(Z):
                            sp = (x * Y + y) * Z + z
                            bit = target_parity ^ ((x + y + z) & 1)
                            t = 2 * th + bit
                            ci = sp * Ht + th
                            coords = [x, y, z, t]
                            dims = [X, Y, Z, T]
                            for row in range(E):
                                s_val = 0j
                                for dim in range(4):
                                    f = list(coords)
                                    b = list(coords)
                                    f[dim] = (coords[dim] + 1) % dims[dim]
                                    b[dim] = (coords[dim] - 1) % dims[dim]
                                    fsp = (f[0] * Y + f[1]) * Z + f[2]
                                    bsp = (b[0] * Y + b[1]) * Z + b[2]
                                    fci = fsp * Ht + f[3] // 2
                                    bci = bsp * Ht + b[3] // 2
                                    for col in range(E):
                                        s_val += (
                                            links[0, dim, row, col,
                                                  x, y, z, t] *
                                            in_compact[col, fci] +
                                            links[1, dim, col, row,
                                                  b[0], b[1], b[2], b[3]
                                                  ].conj() *
                                            in_compact[col, bci])
                                out[row, ci] = s_val
            if base is not None:
                out = base - out
            return out

        def join_compact(target, other, parity):
            full = np.zeros((E, X, Y, Z, T), dtype=target.dtype)
            for comp in range(E):
                for x in range(X):
                    for y in range(Y):
                        for z in range(Z):
                            sp = (x * Y + y) * Z + z
                            for t in range(T):
                                par = (x + y + z + t) & 1
                                ci = sp * Ht + t // 2
                                full[comp, x, y, z, t] = (
                                    target[comp, ci] if par == parity
                                    else other[comp, ci])
            return full

        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            tol = 1e-12 if npdt is np.complex128 else 5e-5
            rng = np.random.default_rng(5353)
            links = (rng.standard_normal((2, 4, E, E, X, Y, Z, T)) +
                     1j * rng.standard_normal((2, 4, E, E, X, Y, Z, T))
                     ).astype(npdt)
            onsite = (rng.standard_normal((2, E, E, X, Y, Z, T)) +
                      1j * rng.standard_normal((2, E, E, X, Y, Z, T))
                      ).astype(npdt)
            full_rhs = (rng.standard_normal((E, X, Y, Z, T)) +
                        1j * rng.standard_normal((E, X, Y, Z, T))
                        ).astype(npdt)
            scratch_in = (rng.standard_normal((E, half_vol)) +
                          1j * rng.standard_normal((E, half_vol))
                          ).astype(npdt)
            sp = np.zeros(101, dtype=np.int64)
            sp[0] = 1
            params = define.make_params((X, Y, Z, T), data_type=dtid,
                                        plan=1)
            for parity in (0, 1):
                # MatPC: in compact parity parity.
                mat_out = np.zeros_like(scratch_in)
                mat_scratch = np.zeros_like(scratch_in)
                qsw.applyMultigridStrictMatPCQsw(
                    mat_out, scratch_in, links, mat_scratch, sp, params,
                    E, X, Y, Z, T, parity)
                mid = hop(scratch_in, 1 - parity, links)
                ref_mat = hop(mid, parity, links, base=scratch_in)
                self.assertLess(
                    float(np.max(np.abs(mat_out - ref_mat))), tol)
                # Prepare.
                prep_out = np.zeros((E, half_vol), dtype=npdt)
                prep_scratch = np.zeros_like(prep_out)
                qsw.applyMultigridStrictPrepareQsw(
                    prep_out, full_rhs, links, onsite, prep_scratch,
                    sp, params, E, X, Y, Z, T, parity)
                ref_scratch = onsite_compact(full_rhs, 1 - parity, onsite)
                ref_prep = hop(
                    ref_scratch, parity, links,
                    base=onsite_compact(full_rhs, parity, onsite))
                self.assertLess(
                    float(np.max(np.abs(prep_out - ref_prep))), tol)
                self.assertLess(
                    float(np.max(np.abs(prep_scratch - ref_scratch))), tol)
                # Reconstruct.
                target = scratch_in
                full_out = np.zeros_like(full_rhs)
                rec_scratch = np.zeros_like(prep_out)
                qsw.applyMultigridStrictReconstructQsw(
                    full_out, full_rhs, target, links, onsite, rec_scratch,
                    sp, params, E, X, Y, Z, T, parity)
                ref_rs = hop(
                    target, 1 - parity, links,
                    base=onsite_compact(full_rhs, 1 - parity, onsite))
                ref_full = join_compact(target, ref_rs, parity)
                self.assertLess(
                    float(np.max(np.abs(full_out - ref_full))), tol)
                self.assertLess(
                    float(np.max(np.abs(rec_scratch - ref_rs))), tol)

    def test_native_mg_strict_fine_matpc(self):
        if not qsw.available():
            return
        X = Y = Z = 2
        T = 4
        Ht = T // 2
        mass = 0.1
        kappa = 1.0 / (2.0 * mass + 8.0)
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            tol = 1e-11 if npdt is np.complex128 else 2e-4
            gauge = np.zeros((2, 3, 3, 4, X, Y, Z, Ht), dtype=npdt)
            eye3 = np.eye(3, dtype=npdt).reshape(1, 3, 3, 1, 1, 1, 1, 1)
            gauge[...] = eye3
            cshape = (12, 12, X, Y, Z, Ht)
            eye12 = np.eye(12, dtype=npdt)
            cl_ee = np.zeros(cshape, dtype=npdt)
            cl_oo = np.zeros(cshape, dtype=npdt)
            cl_ee_inv = np.zeros(cshape, dtype=npdt)
            cl_oo_inv = np.zeros(cshape, dtype=npdt)
            for r in range(12):
                cl_ee_inv[r, r, ...] = 2.0
                cl_oo_inv[r, r, ...] = 3.0
            rng = np.random.default_rng(7373)
            fshape = (4, 3, X, Y, Z, Ht)
            src = (rng.standard_normal(fshape) +
                   1j * rng.standard_normal(fshape)).astype(npdt)
            sp = np.zeros(101, dtype=np.int64)
            params = define.make_params((X, Y, Z, T), parity=0,
                                        data_type=dtid, plan=2)
            argv = define.make_argv(mass, atol=1e-8, csw=1.0,
                                    data_type=dtid)
            qsw.applyInitQsw(sp, params, argv)
            for parity in (0, 1):
                out = np.zeros_like(src)
                qsw.applyMultigridStrictFineMatPCQsw(
                    out, src, gauge, cl_ee, cl_oo, cl_ee_inv, cl_oo_inv,
                    sp, params, parity)
                if parity == 0:
                    v0 = reference.qcu_wilson_dslash_reference(
                        src, gauge, 1) * 3.0
                    v1 = reference.qcu_wilson_dslash_reference(
                        v0, gauge, 0) * 2.0
                else:
                    v0 = reference.qcu_wilson_dslash_reference(
                        src, gauge, 0) * 2.0
                    v1 = reference.qcu_wilson_dslash_reference(
                        v0, gauge, 1) * 3.0
                ref = src - (kappa ** 2) * v1
                self.assertLess(
                    float(np.max(np.abs(out - ref))), tol)
            qsw.applyEndQsw(sp, params)

    def test_native_clover_multigrid_lifecycle(self):
        if not qsw.available():
            return
        X = Y = Z = 2
        T = 4
        Ht = T // 2
        half_sites = X * Y * Z * Ht
        # Identity-gauge Clover operator equals I up to kappa*H; a huge mass
        # (as in upstream test_legacy_mg identity state) makes the free
        # operator ~I so the identity coarse assets pass Galerkin verify.
        mass = 1.0e12
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            tol = 1e-10 if npdt is np.complex128 else 5e-4
            eye3 = np.eye(3, dtype=npdt).reshape(1, 3, 3, 1, 1, 1, 1, 1)
            gauge = np.broadcast_to(eye3, (2, 3, 3, 4, X, Y, Z, Ht)).copy()
            params = define.make_params((X, Y, Z, T), parity=0,
                                        data_type=dtid, plan=2,
                                        max_iter=200)
            params[define._MG_NUM_LEVEL_] = 2
            argv = define.make_argv(mass, atol=1e-9, csw=1.0,
                                    data_type=dtid)
            sp = np.zeros(101, dtype=np.int64)
            params[define._MG_LEVEL1_E_] = 2
            params[define._MG_LEVEL1_X_] = 1
            params[define._MG_LEVEL1_Y_] = 1
            params[define._MG_LEVEL1_Z_] = 1
            params[define._MG_LEVEL1_T_] = 2
            params[define._MG_LEVEL1_DATA_TYPE_] = dtid
            # Ordinary set-state slots are 0..29; 30+ are reserved for MG.
            p_reserved = params.copy()
            p_reserved[define._SET_INDEX_] = 30
            rfd, wfd = os.pipe()
            saved = os.dup(2)
            os.dup2(wfd, 2)
            os.close(wfd)
            try:
                with self.assertRaises(qsw.QswNativeError):
                    qsw.applyInitQsw(sp, p_reserved, argv)
                with self.assertRaises(qsw.QswNativeError):
                    qsw.applyEndQsw(sp, p_reserved)
            finally:
                os.dup2(saved, 2)
                os.close(saved)
            with os.fdopen(rfd, "r") as fh:
                native_err = fh.read()
            self.assertIn("reserved for multigrid assets", native_err)
            self.assertIn("_SET_PTRS_COARSE_BASE_", native_err)
            # Identity gauge/free Wilson operator: constant components are
            # exact eigenmodes with eigenvalue lambda = 1 - 8*kappa.
            coarse_E = 2
            cx = cy = cz = 1
            ct = 2
            block_vol = (X // cx) * (Y // cy) * (Z // cz) * (T // ct)
            null = np.zeros((coarse_E, 12, X, Y, Z, T), dtype=npdt)
            for comp in range(coarse_E):
                null[comp, comp, :, :, :, :] = 1.0 / np.sqrt(block_vol)
            hop_nn = np.zeros(
                (2, 4, coarse_E, coarse_E, cx, cy, cz, ct), dtype=npdt)
            hop_diag = np.zeros(
                (2, 2, 6, coarse_E, coarse_E, cx, cy, cz, ct), dtype=npdt)
            kappa = 1.0 / (2.0 * mass + 8.0)
            lam = npdt(1.0 - 8.0 * kappa)
            sitting = np.zeros(
                (coarse_E, coarse_E, cx, cy, cz, ct), dtype=npdt)
            for comp in range(coarse_E):
                sitting[comp, comp, :, :, :, :] = lam
            sp[30] = null.ctypes.data
            sp[31] = hop_nn.ctypes.data
            sp[32] = hop_diag.ctypes.data
            sp[33] = sitting.ctypes.data
            qsw.applyInitQsw(sp, params, argv)
            cl_list = []
            ci_list = []
            for parity in (0, 1):
                p_par = params.copy()
                p_par[define._PARITY_] = parity
                cl = np.zeros((4, 3, 4, 3, X, Y, Z, Ht), dtype=npdt)
                ci = np.zeros_like(cl)
                qsw.applyCloversQsw(cl, ci, gauge, sp, p_par)
                cl_list.append(cl)
                ci_list.append(ci)
            cl_ee, cl_oo = cl_list[0], cl_list[1]
            ci_ee, ci_oo = ci_list[0], ci_list[1]
            rng = np.random.default_rng(6161)
            shape = (2, 4, 3, X, Y, Z, Ht)
            rhs = (rng.standard_normal(shape) +
                   1j * rng.standard_normal(shape)).astype(npdt)
            # Direct solve and verify.
            out = np.zeros_like(rhs)
            qsw.applyCloverMultigridQsw(out, rhs, gauge, cl_ee, cl_oo,
                                        ci_ee, ci_oo, sp, params)
            ref = np.zeros_like(rhs)
            qsw.applyCloverBistabCgQsw(ref, rhs, gauge, cl_ee, cl_oo,
                                       ci_ee, ci_oo, sp, params)
            self.assertLess(
                float(np.max(np.abs(out - ref))), tol)
            # Warm start (params[57]) reuses the odd block of the output
            # buffer; a converged guess needs zero iterations and reproduces
            # the same solution.
            warm_out = ref.copy()
            p_warm = params.copy()
            p_warm[define._USE_INITIAL_GUESS_] = 1
            qsw.applyCloverBistabCgQsw(
                warm_out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                sp, p_warm)
            self.assertEqual(
                qsw.getCloverBistabCgIterationsQsw(sp, p_warm), 0)
            self.assertLess(
                float(np.max(np.abs(warm_out - ref))), tol)
            self.assertEqual(
                qsw.verifyCloverMultigridQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo, sp, params),
                0)
            p1 = params.copy()
            p1[define._MG_NUM_LEVEL_] = 1
            self.assertEqual(
                qsw.verifyCloverMultigridQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo, sp, p1),
                2)
            sp_missing = sp.copy()
            sp_missing[30:34] = 0
            self.assertEqual(
                qsw.verifyCloverMultigridQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                    sp_missing, params), 1)
            p_bad_geom = params.copy()
            p_bad_geom[define._MG_LEVEL1_X_] = 3
            self.assertEqual(
                qsw.verifyCloverMultigridQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                    sp, p_bad_geom), 2)
            # Upstream clamp order: <2->2, >18->2, missing transition
            # asset pointer->1, then constructor rejects >5->2.
            for lv, exp in ((1, 2), (5, 1), (18, 1), (19, 2), (21, 2)):
                p_lv = params.copy()
                p_lv[define._MG_NUM_LEVEL_] = lv
                self.assertEqual(
                    qsw.verifyCloverMultigridQsw(
                        out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                        sp_missing, p_lv), exp)
            bad_sitting = np.zeros_like(sitting)
            sp_bad_asset = sp.copy()
            sp_bad_asset[33] = bad_sitting.ctypes.data
            self.assertEqual(
                qsw.verifyCloverMultigridQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                    sp_bad_asset, params), 1)
            p_bad_mode = params.copy()
            p_bad_mode[54] = 256
            self.assertEqual(
                qsw.verifyCloverMultigridQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                    sp, p_bad_mode), 2)
            with self.assertRaises(qsw.QswNativeError):
                qsw.applyCloverMultigridQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                    sp, p_bad_mode)
            # Non-convergence (max_iter=1, nontrivial mass=0.1) must fail
            # closed on the full reconstructed true residual.
            sp_fail = np.zeros(101, dtype=np.int64)
            p_fail = define.make_params((X, Y, Z, T), parity=1,
                                        data_type=dtid, plan=1, max_iter=1,
                                        set_index=7)
            argv_fail = define.make_argv(0.1, atol=1e-12, csw=1.0,
                                         data_type=dtid)
            qsw.applyInitQsw(sp_fail, p_fail, argv_fail)
            with self.assertRaises(qsw.QswNativeError):
                qsw.applyCloverBistabCgQsw(
                    out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo,
                    sp_fail, p_fail)
            qsw.applyEndQsw(sp_fail, p_fail)
            # Persistent lifecycle.
            st = qsw.applyCloverMultigridPreconditionerInitQsw(
                out, rhs, gauge, cl_ee, cl_oo, ci_ee, ci_oo, sp, params)
            self.assertEqual(st, 0)
            odd_in = np.ascontiguousarray(rhs[1])
            odd_out = np.zeros_like(odd_in)
            st = qsw.applyCloverMultigridPreconditionerQsw(
                odd_out, odd_in, sp, params)
            self.assertEqual(st, 0)
            self.assertTrue(np.all(np.isfinite(odd_out)))
            full_rhs = np.zeros_like(rhs)
            full_rhs[1] = odd_in
            full_sol = np.zeros_like(rhs)
            qsw.applyCloverBistabCgQsw(full_sol, full_rhs, gauge,
                                       cl_ee, cl_oo, ci_ee, ci_oo,
                                       sp, params)
            self.assertLess(
                float(np.max(np.abs(odd_out - full_sol[1]))), tol)
            grp_out = np.zeros_like(rhs)
            self.assertEqual(
                qsw.applyCloverMultigridGroupSolveQsw(
                    grp_out, rhs, sp, params), 0)
            self.assertLess(float(np.max(np.abs(grp_out - ref))), tol)
            # Multi-RHS on c128 only; c64 reports unsupported (3).
            if npdt is np.complex128:
                batch = np.ascontiguousarray(
                    np.stack([rhs, rhs * (0.5 + 0.25j)], axis=1))
                bout = np.zeros_like(batch)
                its = np.zeros(2, dtype=np.int32)
                rel = np.zeros(2, dtype=np.float64)
                self.assertEqual(
                    qsw.applyCloverMultigridMultiRhsQsw(
                        bout, batch, its, rel, sp, params, 2, 1), 0)
                self.assertLess(
                    float(np.max(np.abs(bout[:, 0] - ref))), tol)
            else:
                self.assertEqual(
                    qsw.applyCloverMultigridMultiRhsQsw(
                        rhs, rhs, np.zeros(2, dtype=np.int32),
                        np.zeros(2, dtype=np.float64), sp, params, 2, 1),
                    3)
            self.assertEqual(
                qsw.applyCloverMultigridPreconditionerEndQsw(sp, params), 0)
            self.assertEqual(
                qsw.applyCloverMultigridPreconditionerQsw(
                    odd_out, odd_in, sp, params), 2)
            qsw.applyEndQsw(sp, params)

    def test_native_mg_strict_hierarchy_multilevel_vcycle(self):
        if not qsw.available():
            return
        npdt, dtid = np.complex128, define._LAT_C128_
        rng = np.random.default_rng(7171)
        L1 = (4, 2, 2, 4)
        L2 = (2, 2, 2, 2)
        E1 = E2 = 2
        v1 = int(np.prod(L1))
        v2 = int(np.prod(L2))

        def assets(E, dims):
            vol = int(np.prod(dims))
            links = (rng.standard_normal(2 * 4 * E * E * vol) +
                     1j * rng.standard_normal(2 * 4 * E * E * vol)).astype(
                         npdt) * npdt(0.02)
            onsite = np.zeros(2 * E * E * vol, dtype=npdt)
            for inv in range(2):
                m = onsite[inv * E * E * vol:(inv + 1) * E * E * vol].reshape(
                    E, E, vol)
                m[np.arange(E), np.arange(E), :] = 1
            return links, onsite

        links1, onsite1 = assets(E1, L1)
        links2, onsite2 = assets(E2, L2)
        null = (rng.standard_normal(E2 * E1 * v1) +
                1j * rng.standard_normal(E2 * E1 * v1)).astype(npdt)
        rhs = (rng.standard_normal(E1 * v1) +
               1j * rng.standard_normal(E1 * v1)).astype(npdt)
        sp = np.zeros(101, dtype=np.int64)
        sp[60] = null.ctypes.data
        sp[62] = links1.ctypes.data
        sp[63] = onsite1.ctypes.data
        sp[66] = links2.ctypes.data
        sp[67] = onsite2.ctypes.data
        params = define.make_params(L1, parity=1, data_type=dtid, plan=1,
                                    max_iter=300)
        params[17] = 3
        for level, (E, dims) in enumerate(((E1, L1), (E2, L2)), 1):
            base = 19 + (level - 1) * 8
            params[base] = E
            params[base + 1:base + 5] = list(dims)
            params[base + 5] = 150
            params[base + 6] = dtid
            params[base + 7] = 3
        params[56] = 2
        argv = define.make_argv(0.17, atol=1e-7, csw=1.0, data_type=dtid)
        argv[3] = 1e-12
        argv[4] = 1e-12
        argv_bad = argv.copy()
        argv_bad[4] = 0.0
        qsw.applyInitQsw(sp, params, argv_bad)
        alloc = np.zeros(1, dtype=np.uint64)
        self.assertNotEqual(
            qsw.applyMultigridStrictInitQsw(sp, params, 1, alloc), 0)
        self.assertEqual(int(alloc[0]), 0)
        qsw.applyInitQsw(sp, params, argv)
        self.assertEqual(
            qsw.applyMultigridStrictInitQsw(sp, params, 1, alloc), 0)
        self.assertGreater(int(alloc[0]), 0)
        out = np.zeros_like(rhs)
        self.assertEqual(
            qsw.applyMultigridStrictVCycleQsw(out, rhs, sp, params, 1, alloc),
            0)
        out2 = np.zeros_like(rhs)
        self.assertEqual(
            qsw.applyMultigridStrictVCycleQsw(out2, rhs, sp, params, 1,
                                              alloc), 0)
        np.testing.assert_array_equal(out, out2)

        def matpc(level, x, scratch):
            if level == 1:
                E, dims, links = E1, L1, links1
            else:
                E, dims, links = E2, L2, links2
            y = np.zeros_like(x)
            qsw.applyMultigridStrictMatPCQsw(
                y, x, links, scratch, sp, params, E, *dims, 1)
            return y

        def prepare(level, full, scratch):
            if level == 1:
                E, dims, links, onsite = E1, L1, links1, onsite1
            else:
                E, dims, links, onsite = E2, L2, links2, onsite2
            y = np.zeros(E * int(np.prod(dims)) // 2, dtype=npdt)
            qsw.applyMultigridStrictPrepareQsw(
                y, full, links, onsite, scratch, sp, params, E, *dims, 1)
            return y

        def reconstruct(level, full_rhs, target, scratch):
            if level == 1:
                E, dims, links, onsite = E1, L1, links1, onsite1
            else:
                E, dims, links, onsite = E2, L2, links2, onsite2
            y = np.zeros_like(full_rhs)
            qsw.applyMultigridStrictReconstructQsw(
                y, full_rhs, target, links, onsite, scratch, sp, params,
                E, *dims, 1)
            return y

        def smooth(level, x, r, scratch):
            for _ in range(2):
                v = matpc(level, r, scratch)
                den = np.vdot(v, v).real
                if den <= 1e-40:
                    break
                alpha = np.vdot(v, r) / den
                x += alpha * r
                r -= alpha * v

        def solve(level, full_rhs, scratch):
            pc = prepare(level, full_rhs, scratch)
            x = np.zeros_like(pc)
            if level == 2:
                n = pc.size
                mat = np.zeros((n, n), dtype=npdt)
                for i in range(n):
                    e = np.zeros(n, dtype=npdt)
                    e[i] = 1
                    mat[:, i] = matpc(level, e, scratch)
                x = np.linalg.solve(mat.astype(np.complex128),
                                    pc.astype(np.complex128)).astype(npdt)
            else:
                r = pc.copy()
                smooth(level, x, r, scratch)
                coarse_rhs = np.zeros(E2 * v2, dtype=npdt)
                qsw.applyMultigridStrictRestrictQsw(
                    coarse_rhs, r, null, sp, params, E2, E1, *L1, *L2, 1)
                coarse_sol = solve(2, coarse_rhs, scratch)
                tmp = np.zeros_like(r)
                qsw.applyMultigridStrictProLongQsw(
                    tmp, coarse_sol, null, sp, params, E2, E1,
                    *L1, *L2, 1)
                x += tmp
                r = pc - matpc(level, x, scratch)
                smooth(level, x, r, scratch)
            return reconstruct(level, full_rhs, x, scratch)

        scratch = np.zeros(E1 * v1 // 2, dtype=npdt)
        ref = solve(1, rhs, scratch)
        diff = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
        self.assertLess(diff, 1e-9)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertEqual(qsw.applyMultigridStrictEndQsw(sp, params), 0)
        self.assertEqual(int(sp[80]), 0)
        # Without an active hierarchy V-cycle builds a temporary one.
        out3 = np.zeros_like(rhs)
        self.assertEqual(
            qsw.applyMultigridStrictVCycleQsw(out3, rhs, sp, params, 1,
                                              alloc), 0)
        np.testing.assert_array_equal(out3, out)
        qsw.applyEndQsw(sp, params)

    def test_native_mg_strict_fgmres_realistic(self):
        if not qsw.available():
            return
        npdt, dtid = np.complex64, define._LAT_C64_
        fine_dims = (4, 2, 2, 4)
        coarse_dims = (2, 2, 2, 2)
        fine_E, coarse_E = 12, 2
        X, Y, Z, T = fine_dims
        Ht = T // 2
        half_vol = X * Y * Z * Ht
        cvol = int(np.prod(coarse_dims))
        rng = np.random.default_rng(8123)
        sp = np.zeros(101, dtype=np.int64)
        gp = define.make_params(fine_dims, data_type=dtid, plan=-1, seed=321)
        gargv = define.make_argv(0.1, atol=1e-8, sigma=0.22, data_type=dtid)
        qsw.applyInitQsw(sp, gp, gargv)
        gauge = np.zeros((2, 3, 3, 4, X, Y, Z, Ht), dtype=npdt)
        qsw.applyGaussGaugeQsw(gauge, sp, gp)
        qsw.applyEndQsw(sp, gp)
        cl = []
        ci = []
        for parity in (0, 1):
            pp = define.make_params(fine_dims, parity=parity, data_type=dtid,
                                    plan=2, max_iter=300)
            pargv = define.make_argv(0.1, atol=1e-9, csw=1.0, data_type=dtid)
            qsw.applyInitQsw(sp, pp, pargv)
            a = np.zeros((4, 3, 4, 3, X, Y, Z, Ht), dtype=npdt)
            ai = np.zeros_like(a)
            qsw.applyCloversQsw(a, ai, gauge, sp, pp)
            qsw.applyEndQsw(sp, pp)
            cl.append(a)
            ci.append(ai)
        fine_null = (rng.standard_normal(coarse_E * fine_E * X * Y * Z * T) +
                     1j * rng.standard_normal(
                         coarse_E * fine_E * X * Y * Z * T)).astype(npdt)
        coarse_links = (rng.standard_normal(
            2 * 4 * coarse_E * coarse_E * cvol) +
            1j * rng.standard_normal(
                2 * 4 * coarse_E * coarse_E * cvol)).astype(npdt) * npdt(0.02)
        coarse_onsite = np.zeros(2 * coarse_E * coarse_E * cvol, dtype=npdt)
        for inv in range(2):
            m = coarse_onsite[inv * coarse_E * coarse_E * cvol:
                              (inv + 1) * coarse_E * coarse_E * cvol].reshape(
                                  coarse_E, coarse_E, cvol)
            m[np.arange(coarse_E), np.arange(coarse_E), :] = 1
        rhs = (rng.standard_normal((2, fine_E, X, Y, Z, Ht)) +
               1j * rng.standard_normal((2, fine_E, X, Y, Z, Ht))).astype(
                   npdt)
        full_out = np.zeros_like(rhs)
        sp[60] = fine_null.ctypes.data
        sp[62] = coarse_links.ctypes.data
        sp[63] = coarse_onsite.ctypes.data
        params = define.make_params(fine_dims, parity=1, data_type=dtid,
                                    plan=1, max_iter=300)
        params[17] = 2
        params[19] = coarse_E
        params[20:24] = list(coarse_dims)
        params[24] = 150
        params[25] = dtid
        params[26] = 3
        params[56] = 2
        params[57] = 0
        tol = 1e-4
        argv = define.make_argv(0.1, atol=1e-7, csw=1.0, data_type=dtid)
        argv[3] = tol
        qsw.applyInitQsw(sp, params, argv)
        alloc = np.zeros(1, dtype=np.uint64)
        self.assertEqual(
            qsw.applyMultigridStrictInitQsw(sp, params, 1, alloc), 0)
        restart = 16
        ws = ((2 * restart + 5) * fine_E * half_vol +
              2 * coarse_E * cvol) * np.dtype(npdt).itemsize
        its = np.zeros(1, dtype=np.int32)
        conv = np.zeros(1, dtype=np.int32)
        res = np.zeros(1, dtype=np.float64)
        allocation = np.zeros(1, dtype=np.uint64)
        add = dict(fine_E=fine_E, fine_X=X, fine_Y=Y, fine_Z=Z, fine_T=T,
                   coarse_E=coarse_E, coarse_X=coarse_dims[0],
                   coarse_Y=coarse_dims[1], coarse_Z=coarse_dims[2],
                   coarse_T=coarse_dims[3],
                   element_bytes=np.dtype(npdt).itemsize,
                   restart=restart, max_iter=160, tolerance=tol,
                   nu_pre=1, nu_post=1, max_workspace_bytes=ws,
                   iterations=its, converged=conv,
                   final_true_residual=res, allocated_bytes=allocation)
        self.assertEqual(qsw.applyMultigridStrictFgmresQsw(
            full_out, rhs, gauge, cl[0], cl[1], ci[0], ci[1],
            fine_null, sp, params, **add), 0)
        self.assertEqual(int(conv[0]), 1)
        self.assertGreater(int(its[0]), 0)
        self.assertEqual(int(allocation[0]), ws)
        chk = np.zeros_like(rhs)
        qsw.applyCloverDiracQsw(chk, full_out, gauge, cl[0], cl[1],
                                ci[0], ci[1], sp, params)
        rel = float(np.linalg.norm(chk - rhs) / np.linalg.norm(rhs))
        self.assertLess(rel, 3e-4)
        cold = full_out.copy()
        params[57] = 1
        self.assertEqual(qsw.applyMultigridStrictFgmresQsw(
            full_out, rhs, gauge, cl[0], cl[1], ci[0], ci[1],
            fine_null, sp, params, **add), 0)
        self.assertEqual(int(conv[0]), 1)
        warm_diff = float(np.linalg.norm(full_out - cold) /
                          max(np.linalg.norm(cold), 1.0))
        self.assertLess(warm_diff, 1e-5)
        self.assertTrue(np.all(np.isfinite(full_out)))
        self.assertEqual(qsw.applyMultigridStrictEndQsw(sp, params), 0)
        self.assertEqual(int(sp[80]), 0)
        qsw.applyEndQsw(sp, params)

    def test_native_mg_short_time_stencil(self):
        if not qsw.available():
            return
        Xf = Yf = Zf = 4
        Tf = 3
        Xc = Yc = Zc = 2
        Tc = 3
        E, e = 2, 12
        dtid = define._LAT_C64_
        npdt = np.complex64
        gauge = np.zeros((2, 3, 3, 4, Xf, Yf, Zf, Tf), dtype=npdt)
        gauge[...] = np.eye(3, dtype=npdt).reshape(
            1, 3, 3, 1, 1, 1, 1, 1)
        cl = np.zeros((4, 3, 4, 3, Xf, Yf, Zf, Tf), dtype=npdt)
        cl.reshape(12, 12, Xf, Yf, Zf, Tf)[
            np.arange(12), np.arange(12)] = 1
        ci = cl.copy()
        null = np.zeros((E, e, Xf, Yf, Zf, Tf), dtype=npdt)
        null[0, 0, ...] = 1.0
        null[1, 1, ...] = 1.0
        sp = np.zeros(101, dtype=np.int64)
        params = define.make_params(
            (Xf, Yf, Zf, 2 * Tf), parity=1, data_type=dtid, plan=1,
            max_iter=100)
        params[define._MG_LEVEL1_E_] = E
        params[define._MG_LEVEL1_X_] = Xc
        params[define._MG_LEVEL1_Y_] = Yc
        params[define._MG_LEVEL1_Z_] = Zc
        params[define._MG_LEVEL1_T_] = Tc
        argv = define.make_argv(0.1, atol=1e-7, csw=0.8, data_type=dtid)
        qsw.applyInitQsw(sp, params, argv)
        sit = np.zeros((E, E, Xc, Yc, Zc, Tc), dtype=npdt)
        hnn = np.zeros((2, 4, E, E, Xc, Yc, Zc, Tc), dtype=npdt)
        hdg = np.zeros((2, 2, 6, E, E, Xc, Yc, Zc, Tc), dtype=npdt)
        st = qsw.applyMultigridBuildStencilLocalQsw(
            sit, hnn, hdg, null, gauge, cl, cl, ci, ci, sp, params,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, 8, 8)
        self.assertEqual(st, 0)
        self.assertTrue(np.any(sit))
        self.assertTrue(np.any(hnn))
        # The extension symbol keeps the optional left null-vector path.
        sit_l = np.zeros_like(sit)
        hnn_l = np.zeros_like(hnn)
        hdg_l = np.zeros_like(hdg)
        st_l = qsw.applyMultigridBuildStencilLocalQsw(
            sit_l, hnn_l, hdg_l, null, gauge, cl, cl, ci, ci, sp, params,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, 8, 8,
            null_vectors_left=null)
        self.assertEqual(st_l, 0)
        np.testing.assert_array_equal(sit_l, sit)
        rng = np.random.default_rng(942)
        coarse = (rng.standard_normal((E, Xc, Yc, Zc, Tc)) +
                  1j * rng.standard_normal((E, Xc, Yc, Zc, Tc))
                  ).astype(npdt)
        fine = np.zeros((e, Xf, Yf, Zf, Tf), dtype=npdt)
        qsw.applyMultigridProLongQsw(
            fine, coarse, null.reshape(-1), sp, params)
        schur = np.zeros_like(fine)
        qsw.applyCloverBistabCgDslashQsw(
            schur, fine, gauge, cl, cl, ci, ci, sp, params)
        restricted = np.zeros_like(coarse)
        qsw.applyMultigridRestrictQsw(
            restricted, schur, null.reshape(-1), sp, params)
        stvec = np.zeros_like(coarse)
        qsw.applyMultigridCoarseDslashWideQsw(
            stvec, coarse, sit, hnn, hdg, sp, params)
        err = np.linalg.norm(stvec - restricted) / max(
            np.linalg.norm(restricted), 1.0)
        self.assertLess(float(err), 2e-5)
        qsw.applyEndQsw(sp, params)

    def test_native_fail_closed_remaining_abi(self):
        if not qsw.available():
            return
        X = Y = Z = 2
        T = 4
        Ht = T // 2
        sp = np.zeros(101, dtype=np.int64)
        params = define.make_params((X, Y, Z, T), data_type=define._LAT_C128_,
                                    plan=1)
        alloc = np.zeros(1, dtype=np.uint64)
        iters = np.zeros(1, dtype=np.int32)
        conv = np.zeros(1, dtype=np.int32)
        res = np.zeros(1, dtype=np.float64)
        buf = np.zeros((2, 4, 3, X, Y, Z, Ht), dtype=np.complex128)
        clog = np.zeros((4, 3, 4, 3, X, Y, Z, Ht), dtype=np.complex128)
        gauge = np.zeros((2, 3, 3, 4, X, Y, Z, Ht), dtype=np.complex128)
        sit = np.zeros((2, 2, 2, 2, 2, 1), dtype=np.complex128)
        hnn = np.zeros((2, 4, 2, 2, 2, 2, 2, 1), dtype=np.complex128)
        hdg = np.zeros((2, 2, 6, 2, 2, 2, 2, 2, 1), dtype=np.complex128)
        null = np.zeros((2, 12, 2, 2, 2, 2), dtype=np.complex128)
        # Now implemented; dummy geometry coarsens spatial by 1 -> status 7.
        self.assertEqual(
            qsw.applyMultigridBuildTransitionStencilQsw(
                sit, hnn, hdg, null, sit, hnn, hdg, sp, params,
                2, 12, X, Y, Z, T, 2, 2, 2, 1), 7)
        # Now implemented; this dummy geometry fails local-builder validation.
        self.assertEqual(
            qsw.applyMultigridBuildStencilLocalQsw(
                sit, hnn, hdg, null, gauge, clog, clog, clog, clog,
                sp, params, 2, 12, X, Y, Z, T, 2, 2, 2, 1), 1)
        self.assertEqual(
            qsw.applyMultigridStrictInitQsw(sp, params, 1, alloc), 1)
        self.assertEqual(int(alloc[0]), 0)
        self.assertEqual(qsw.applyMultigridStrictEndQsw(sp, params), 0)
        self.assertEqual(
            qsw.applyMultigridStrictVCycleQsw(
                buf, buf, sp, params, 1, alloc), 1)
        self.assertEqual(
            qsw.applyMultigridStrictFgmresQsw(
                buf, buf, gauge, clog, clog, clog, clog, null, sp, params,
                2, X, Y, Z, T, 2, 2, 2, 1, 16, 1, 5, 5, 1e-6, 1, 1,
                1024, iters, conv, res, alloc), 1)
        self.assertEqual(int(iters[0]), 0)
        self.assertEqual(int(conv[0]), 0)
        self.assertEqual(int(alloc[0]), 0)

    def test_native_mg_build_null_vectors(self):
        if not qsw.available():
            return
        E, e = 2, 12
        X = Y = Z = 2
        T = 4
        Xf, Yf, Zf, Tf = X, Y, Z, T // 2
        Xc = Yc = Zc = 1
        Tc = 1
        bx, by, bz, bt = Xf // Xc, Yf // Yc, Zf // Zc, Tf // Tc
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            gauge = np.zeros((2, 3, 3, 4, Xf, Yf, Zf, Tf), dtype=npdt)
            eye3 = np.eye(3, dtype=npdt)
            gauge[...] = eye3.reshape(1, 3, 3, 1, 1, 1, 1, 1)
            cl = np.zeros((4, 3, 4, 3, Xf, Yf, Zf, Tf), dtype=npdt)
            for so in range(4):
                for co in range(3):
                    for si in range(4):
                        for ci in range(3):
                            if so == si and co == ci:
                                cl[so, co, si, ci] = 1.0
            cl_inv = cl.copy()
            blocked = np.zeros((E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt),
                               dtype=npdt)
            sp = np.zeros(101, dtype=np.int64)
            params = define.make_params((X, Y, Z, T), data_type=dtid,
                                        plan=1, max_iter=100)
            params[define._MG_LEVEL1_E_] = E
            params[define._MG_LEVEL1_X_] = Xc
            params[define._MG_LEVEL1_Y_] = Yc
            params[define._MG_LEVEL1_Z_] = Zc
            params[define._MG_LEVEL1_T_] = Tc
            argv = define.make_argv(0.1, atol=1e-3, csw=1.0,
                                    data_type=dtid)
            qsw.applyInitQsw(sp, params, argv)
            qsw.applyMultigridBuildNullVectorsQsw(
                blocked, gauge, cl, cl, cl_inv, cl_inv, sp, params,
                E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                nv_iters=1, seed=42, nv_tol=1e-2)
            qsw.applyEndQsw(sp, params)
            self.assertTrue(np.all(np.isfinite(blocked)))
            v = blocked.reshape(E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt)
            # For Xc=Yc=Zc=Tc=1 there is one coarse block: Gram(E)=I.
            cols = v.reshape(E, -1).astype(np.complex128)
            gram = cols.conj() @ cols.T
            tol = 1e-10 if npdt is np.complex128 else 1e-5
            self.assertLess(float(np.max(np.abs(gram - np.eye(E)))), tol)

    def test_native_mg_local_orthogonalize(self):
        if not qsw.available():
            return
        E, e = 6, 12
        Xf = Yf = Zf = 4
        Tf = 2
        Xc = Yc = Zc = 2
        Tc = 1
        bx = by = bz = 2
        bt = 2
        for npdt, dtid in ((np.complex128, define._LAT_C128_),
                           (np.complex64, define._LAT_C64_)):
            rng = np.random.default_rng(321)
            flat = (rng.standard_normal((E, e, Xf, Yf, Zf, Tf)) +
                    1j * rng.standard_normal((E, e, Xf, Yf, Zf, Tf))).astype(
                        npdt)
            blocked = np.zeros_like(flat)
            qsw.applyMultigridLocalOrthogonalizeQsw(
                flat, blocked, E, e, Xf, Yf, Zf, Tf,
                Xc, Yc, Zc, Tc, dtid)
            # NumPy two-pass MGS reference on the plain/blocked alias view.
            ref_flat = np.zeros_like(flat)
            src_v = flat.reshape(E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt)
            ref_view = ref_flat.reshape(E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt)
            out_view = blocked.reshape(E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt)
            for xc in range(Xc):
                for yc in range(Yc):
                    for zc in range(Zc):
                        for tc in range(Tc):
                            block = np.asarray(
                                src_v[:, :, xc, :, yc, :, zc, :, tc, :],
                                dtype=np.complex128).reshape(E, -1)
                            q = np.zeros_like(block)
                            for col in range(E):
                                w = block[col].copy()
                                for _ in range(2):
                                    for prev in range(col):
                                        coeff = np.vdot(q[prev], w)
                                        w = w - coeff * q[prev]
                                q[col] = w / np.sqrt(
                                    np.real(np.vdot(w, w)))
                            ref_view[:, :, xc, :, yc, :, zc, :, tc, :] =                                 q.reshape(E, e, bx, by, bz, bt).astype(npdt)
                            out_block = out_view[:, :, xc, :, yc, :, zc, :, tc, :]
                            out_block = out_block.reshape(E, -1).astype(
                                np.complex128)
                            gram = out_block.conj() @ out_block.T
                            tol = 1e-10 if npdt is np.complex128 else 1e-5
                            self.assertLess(
                                float(np.max(np.abs(gram - np.eye(E)))), tol)
            tol = 1e-12 if npdt is np.complex128 else 5e-5
            self.assertLess(float(np.max(np.abs(blocked - ref_flat))), tol)

    def test_native_gauss_gauge_smoke(self):
        if not qsw.available():
            return
        x, y, z, t = 2, 2, 2, 4
        ht = t // 2
        sp = np.zeros(101, dtype=np.int64)
        params = define.make_params((x, y, z, t), data_type=define._LAT_C128_,
                                    plan=-1, seed=123)
        argv = define.make_argv(0.1, atol=1e-8, sigma=0.13,
                                data_type=define._LAT_C128_)
        qsw.applyInitQsw(sp, params, argv)
        out = np.zeros((2, 3, 3, 4, x, y, z, ht), dtype=np.complex128)
        qsw.applyGaussGaugeQsw(out, sp, params)
        prod = np.einsum("pab...,pcb...->pac...", out.conj(), out)
        eye = np.eye(3).reshape(1, 3, 3, 1, 1, 1, 1, 1)
        self.assertLess(float(np.max(np.abs(prod - eye))), 1e-10)
        # Deterministic per seed/sigma.
        out2 = np.zeros_like(out)
        qsw.applyGaussGaugeQsw(out2, sp, params)
        np.testing.assert_allclose(out, out2, rtol=0, atol=0)
        qsw.applyEndQsw(sp, params)
        # sigma=0 gives exact identity links.
        params0 = define.make_params((x, y, z, t), data_type=define._LAT_C128_,
                                     plan=-1, seed=7)
        argv0 = define.make_argv(0.1, atol=1e-8, sigma=0.0,
                                 data_type=define._LAT_C128_)
        qsw.applyInitQsw(sp, params0, argv0)
        out0 = np.zeros_like(out)
        qsw.applyGaussGaugeQsw(out0, sp, params0)
        np.testing.assert_allclose(out0, np.broadcast_to(eye, out0.shape),
                                   rtol=0, atol=0)
        qsw.applyEndQsw(sp, params0)

    def test_native_clover_multi_rhs_and_multigrid_smoke(self):
        if not qsw.available():
            return
        x, y, z, t = 2, 2, 2, 4
        ht = t // 2
        rng = np.random.default_rng(91)
        full = np.empty((3, 3, 4, x, y, z, t), dtype=np.complex128)
        for d in range(4):
            for xi in range(x):
                for yi in range(y):
                    for zi in range(z):
                        for ti in range(t):
                            q, _ = np.linalg.qr(
                                rng.standard_normal((3, 3)) +
                                1j * rng.standard_normal((3, 3)))
                            full[:, :, d, xi, yi, zi, ti] = q
        compact = np.empty((2, 3, 3, 4, x, y, z, ht),
                           dtype=np.complex128)
        xs = np.arange(x)[:, None, None, None]
        ys = np.arange(y)[None, :, None, None]
        zs = np.arange(z)[None, None, :, None]
        t2 = np.arange(ht)[None, None, None, :]
        for p in (0, 1):
            tf = 2 * t2 + (((xs + ys + zs) & 1) ^ p)
            compact[p] = full[:, :, :, xs, ys, zs, tf]
        compact = np.ascontiguousarray(compact)
        sp = np.zeros(101, dtype=np.int64)
        argv = define.make_argv(0.1, atol=1e-8, csw=1.0,
                                data_type=define._LAT_C128_)
        cl, ci = {}, {}
        for p in (0, 1):
            params = define.make_params((x, y, z, t), parity=p,
                                        data_type=define._LAT_C128_, plan=2,
                                        set_index=p)
            qsw.applyInitQsw(sp, params, argv)
            c = np.zeros((4, 3, 4, 3, x, y, z, ht), dtype=np.complex128)
            c_inv = np.zeros_like(c)
            qsw.applyCloversQsw(c, c_inv, compact, sp, params)
            qsw.applyEndQsw(sp, params)
            cl[p], ci[p] = c, c_inv
        n_rhs = 2
        src = (rng.standard_normal((2, n_rhs, 4, 3, x, y, z, ht)) +
               1j * rng.standard_normal((2, n_rhs, 4, 3, x, y, z, ht)))
        out = np.zeros_like(src)
        its = np.zeros(n_rhs, dtype=np.int32)
        rel = np.zeros(n_rhs, dtype=np.float64)
        params = define.make_params((x, y, z, t), parity=1,
                                    data_type=define._LAT_C128_, plan=1,
                                    max_iter=200, set_index=3)
        qsw.applyInitQsw(sp, params, argv)
        qsw.applyCloverBistabCgMultiRhsQsw(
            out, src, its, rel, compact, cl[0], cl[1], ci[0], ci[1], sp,
            params, n_rhs=n_rhs, rhs_tile=1)
        qsw.applyEndQsw(sp, params)
        self.assertTrue(np.all(its > 0))
        self.assertTrue(np.all(rel < 1e-6))
        for b in range(n_rhs):
            params_s = define.make_params((x, y, z, t), parity=1,
                                          data_type=define._LAT_C128_, plan=1,
                                          max_iter=200, set_index=4)
            qsw.applyInitQsw(sp, params_s, argv)
            src_b = np.ascontiguousarray(src[:, b])
            out_b = np.zeros_like(src_b)
            qsw.applyCloverBistabCgQsw(out_b, src_b, compact, cl[0], cl[1],
                                       ci[0], ci[1], sp, params_s)
            qsw.applyEndQsw(sp, params_s)
            np.testing.assert_allclose(out[:, b], out_b, rtol=1e-12,
                                       atol=1e-12)

        # Multigrid restrict/prolong and coarse dslash against NumPy.
        Xf, Yf, Zf, Tf = 4, 4, 4, 2
        Xc, Yc, Zc, Tc = 2, 2, 2, 1
        E = 3
        bx, by, bz, bt = (Xf // Xc, Yf // Yc, Zf // Zc, Tf // Tc)
        null_vecs = (rng.standard_normal((E, 12, Xf, Yf, Zf, Tf)) +
                     1j * rng.standard_normal((E, 12, Xf, Yf, Zf, Tf)))
        fine = (rng.standard_normal((12, Xf, Yf, Zf, Tf)) +
                1j * rng.standard_normal((12, Xf, Yf, Zf, Tf)))
        coarse = (rng.standard_normal((E, Xc, Yc, Zc, Tc)) +
                  1j * rng.standard_normal((E, Xc, Yc, Zc, Tc)))
        vb = null_vecs.reshape(E, 12, Xc, bx, Yc, by, Zc, bz, Tc, bt)
        fb = fine.reshape(12, Xc, bx, Yc, by, Zc, bz, Tc, bt)
        coarse_ref = np.einsum("EeXxYyZzTt,eXxYyZzTt->EXYZT",
                               vb.conj(), fb)
        fine_ref = np.einsum("EeXxYyZzTt,EXYZT->eXxYyZzTt",
                              vb, coarse).reshape(12, Xf, Yf, Zf, Tf)
        params = define.make_params((Xf, Yf, Zf, 2 * Tf), parity=0,
                                    data_type=define._LAT_C128_, plan=1,
                                    set_index=5)
        params[define._MG_LEVEL1_E_] = E
        params[define._MG_LEVEL1_X_] = Xc
        params[define._MG_LEVEL1_Y_] = Yc
        params[define._MG_LEVEL1_Z_] = Zc
        params[define._MG_LEVEL1_T_] = Tc
        qsw.applyInitQsw(sp, params, argv)
        c_out = np.zeros_like(coarse)
        qsw.applyMultigridRestrictQsw(c_out, fine, null_vecs, sp, params)
        f_out = np.zeros_like(fine)
        qsw.applyMultigridProLongQsw(f_out, coarse, null_vecs, sp, params)
        np.testing.assert_allclose(c_out, coarse_ref, rtol=1e-12,
                                   atol=1e-12)
        np.testing.assert_allclose(f_out, fine_ref, rtol=1e-12,
                                   atol=1e-12)
        qsw.applyEndQsw(sp, params)
        X, Y, Z, Lt = 2, 2, 2, 2
        E2 = 2
        f2 = (rng.standard_normal((E2, X, Y, Z, Lt)) +
              1j * rng.standard_normal((E2, X, Y, Z, Lt)))
        sit = (rng.standard_normal((E2, E2, X, Y, Z, Lt)) +
               1j * rng.standard_normal((E2, E2, X, Y, Z, Lt)))
        hop = (rng.standard_normal((2, 4, E2, E2, X, Y, Z, Lt)) +
               1j * rng.standard_normal((2, 4, E2, E2, X, Y, Z, Lt)))
        ref = np.einsum("EeXYZT,eXYZT->EXYZT", sit, f2)
        for d in range(4):
            ref += np.einsum("EeXYZT,eXYZT->EXYZT", hop[0, d],
                             np.roll(f2, -1, axis=d + 1))
            ref += np.einsum("EeXYZT,eXYZT->EXYZT", hop[1, d],
                             np.roll(f2, 1, axis=d + 1))
        params2 = define.make_params((Xf, Yf, Zf, 2 * Tf), parity=0,
                                     data_type=define._LAT_C128_, plan=1,
                                     set_index=6)
        params2[define._MG_LEVEL1_E_] = E2
        params2[define._MG_LEVEL1_X_] = X
        params2[define._MG_LEVEL1_Y_] = Y
        params2[define._MG_LEVEL1_Z_] = Z
        params2[define._MG_LEVEL1_T_] = Lt
        qsw.applyInitQsw(sp, params2, argv)
        d_out = np.zeros_like(f2)
        qsw.applyMultigridCoarseDslashQsw(d_out, f2, hop, sit, sp, params2)
        np.testing.assert_allclose(d_out, ref, rtol=1e-12, atol=1e-12)
        qsw.applyEndQsw(sp, params2)

    def test_mr_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(5)
        n = 24
        a = (torch.eye(n, dtype=torch.complex128) * 4.0 +
             0.2 * (torch.randn(n, n, dtype=torch.complex128) +
                    1j * torch.randn(n, n, dtype=torch.complex128)))
        b = torch.randn(n, dtype=torch.complex128)
        x = tb.mr_torch(b, lambda v: a @ v,
                        matvec_dag=lambda v: a.conj().T @ v,
                        tol=1e-11, max_iter=1000, if_rtol=True)
        rel = float(torch.linalg.vector_norm(b - a @ x) /
                    torch.linalg.vector_norm(b))
        self.assertLess(rel, 1e-10)

    def test_fgmres_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(6)
        n = 24
        a = (torch.eye(n, dtype=torch.complex128) * 3.0 +
             0.2 * (torch.randn(n, n, dtype=torch.complex128) +
                    1j * torch.randn(n, n, dtype=torch.complex128)))
        b = torch.randn(n, dtype=torch.complex128)
        stats = {}
        x = tb.fgmres_torch(b, lambda v: a @ v, tol=1e-11, max_iter=500,
                            restart=8, if_rtol=True,
                            precond=lambda v: v / 3.0, stats=stats)
        rel = float(torch.linalg.vector_norm(b - a @ x) /
                    torch.linalg.vector_norm(b))
        self.assertLess(rel, 1e-10)
        self.assertIn("iterations", stats)
        self.assertEqual(stats["true_residual_samples"][0],
                         tb.norm_torch(b - a @ torch.zeros_like(b)))

    def test_cacg_and_multishift_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(7)
        n = 16
        h = torch.randn(n, n, dtype=torch.complex128)
        a = h @ h.conj().T / n + 2.0 * torch.eye(n, dtype=torch.complex128)
        b = torch.randn(n, dtype=torch.complex128)
        x = tb.cacg_torch(b, lambda v: a @ v, tol=1e-11, max_iter=300,
                          n_krylov=4, if_rtol=True)
        rel = float(torch.linalg.vector_norm(b - a @ x) /
                    torch.linalg.vector_norm(b))
        self.assertLess(rel, 1e-10)
        shifts = [0.0, 0.1, 0.5]
        xs = tb.multishift_cg_torch(b, lambda v: a @ v, shifts,
                                    tol=1e-10, max_iter=300, if_rtol=True)
        res = tb.multishift_cg_true_residuals_torch(
            b, lambda s, v: a @ v + s * v, shifts, xs)
        for r in res:
            self.assertLess(r / float(torch.linalg.vector_norm(b)), 1e-8)

    def test_bistabcg_and_two_stage_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(8)
        n = 16
        a = (torch.eye(n, dtype=torch.complex128) * 3.0 +
             0.2 * (torch.randn(n, n, dtype=torch.complex128) +
                    1j * torch.randn(n, n, dtype=torch.complex128)))
        b = torch.randn(n, dtype=torch.complex128)
        x = tb.bistabcg_torch(b, lambda v: a @ v, tol=1e-10, max_iter=300,
                              x0=torch.zeros_like(b), if_rtol=True)
        rel = float(torch.linalg.vector_norm(b - a @ x) /
                    torch.linalg.vector_norm(b))
        self.assertLess(rel, 1e-9)
        hist = tb.bistabcg_history_torch(b, lambda v: a @ v, tol=1e-8,
                                         max_iter=100, if_rtol=True)
        self.assertGreater(len(hist), 0)
        class Op:
            def __init__(self, dtype):
                self.mat = a.to(dtype)
            def matvec(self, v):
                return self.mat @ v.to(self.mat.dtype)
        x2, report = tb.solve_two_stage_torch(
            lambda dtype: Op(dtype), b, stage_atol=1e-4, atol=1e-10,
            if_rtol=True)
        rel2 = float(torch.linalg.vector_norm(b - a @ x2) /
                     torch.linalg.vector_norm(b))
        self.assertLess(rel2, 1e-9)
        self.assertIn("final_true_residual", report)

    def test_tr_lanczos_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(9)
        n = 24
        a = torch.zeros(n, n, dtype=torch.complex128)
        for i in range(n):
            a[i, i] = 2.0 + 0.1 * i
            if i + 1 < n:
                a[i, i + 1] = -1.0 + 0.05j
                a[i + 1, i] = -1.0 - 0.05j
        v0 = torch.randn(n, dtype=torch.complex128)
        evals, evecs = tb.tr_lanczos_torch(
            lambda v: a @ v, v0, ncv=12, k=3, tol=1e-10,
            max_iter=300, verbose=False)
        ref = torch.linalg.eigvalsh(a)[:3].tolist()
        for got, want in zip(evals, ref):
            self.assertAlmostEqual(got, want, places=10)
        for lam, y in zip(evals, evecs):
            r = torch.linalg.vector_norm(a @ y - lam * y)
            self.assertLess(float(r), 1e-8)
        # Periodic 4^3 Laplacian has an exact zero mode: verify atol floor
        # converges cleanly instead of relying on the 1e-30 relative floor.
        import itertools
        import numpy as np
        lat = 4
        nlat = lat ** 3
        pmat = np.zeros((nlat, nlat), dtype=np.complex128)
        sites = list(itertools.product(range(lat), repeat=3))
        lookup = {p: i for i, p in enumerate(sites)}
        for p, i in lookup.items():
            pmat[i, i] = 6.0
            for d in range(3):
                q = list(p)
                q[d] = (q[d] + 1) % lat
                pmat[i, lookup[tuple(q)]] -= 1.0
                q = list(p)
                q[d] = (q[d] - 1) % lat
                pmat[i, lookup[tuple(q)]] -= 1.0
        bmat = torch.tensor(pmat, dtype=torch.complex128)
        ev2, evec2 = tb.tr_lanczos_torch(
            lambda v: bmat @ v,
            torch.randn(nlat, dtype=torch.complex128),
            ncv=16, k=2, tol=1e-8, max_iter=400,
            verbose=False, atol=1e-8)
        self.assertAlmostEqual(ev2[0], 0.0, places=10)
        self.assertAlmostEqual(ev2[1], 2.0, places=8)
        for lam, y in zip(ev2, evec2):
            r = torch.linalg.vector_norm(bmat @ y - lam * y)
            self.assertLess(float(r), 1e-7)
        with self.assertRaises(ValueError):
            tb.tr_lanczos_torch(lambda v: a @ v, v0, ncv=4, k=3,
                                verbose=False)

    def test_ca_gcr_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(10)
        n = 24
        a = (torch.eye(n, dtype=torch.complex128) * 3.0 +
             0.15 * (torch.randn(n, n, dtype=torch.complex128) +
                     1j * torch.randn(n, n, dtype=torch.complex128)))
        b = torch.randn(n, dtype=torch.complex128)
        stats = {}
        hist = []
        x = tb.ca_gcr_torch(
            b, lambda v: a @ v, tol=1e-10, max_iter=200, block_dim=4,
            precond=lambda v: v / 3.0, if_rtol=True, verbose=False,
            history=hist, stats=stats)
        rel = float(torch.linalg.vector_norm(b - a @ x) /
                    torch.linalg.vector_norm(b))
        self.assertLess(rel, 1e-9)
        self.assertEqual(stats["stop_reason"], "native_tolerance")
        self.assertEqual(stats["iterations"],
                         stats["blocks"] * stats["block_dim"])
        self.assertEqual(len(hist), stats["blocks"])
        self.assertIn("true_residual_samples", stats)
        with self.assertRaises(ValueError):
            tb.ca_gcr_torch(b, lambda v: a @ v, block_dim=0,
                            verbose=False)

    def test_mixed_bistabcg_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(11)
        n = 24
        a = (torch.eye(n, dtype=torch.complex128) * 3.0 +
             0.15 * (torch.randn(n, n, dtype=torch.complex128) +
                     1j * torch.randn(n, n, dtype=torch.complex128)))
        b = torch.randn(n, dtype=torch.complex128)

        class Op:
            def __init__(self, dtype):
                self.mat = a.to(dtype)
                self.dtype = dtype

            def matvec(self, v):
                return self.mat @ v.to(self.dtype)

        x, report = tb.mixed_bistabcg_torch(
            b, lambda dtype: Op(dtype), tol=1e-10, if_rtol=True,
            max_iter=500, chunk=8)
        rel = float(torch.linalg.vector_norm(b - a @ x) /
                    torch.linalg.vector_norm(b))
        self.assertLess(rel, 1e-9)
        self.assertTrue(report["converged"])
        self.assertEqual(report["solver"], "mixed_bistabcg")
        self.assertEqual(report["low_dtype"], "torch.complex64")
        self.assertEqual(report["high_dtype"], "torch.complex128")
        self.assertGreaterEqual(report["refreshes"], 2)
        self.assertEqual(report["residual_history"][-1],
                         report["true_residual"])
        self.assertIsNone(report["breakdown"])
        with self.assertRaises(ValueError):
            tb.mixed_bistabcg_torch(b, lambda dtype: Op(dtype), chunk=0)

    def test_block_bicgstab_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(12)
        n = 24
        batch = 4
        h = torch.randn(n, n, dtype=torch.complex128)
        h = h + h.conj().T
        a = h @ h.conj().T / n + 2.0 * torch.eye(n, dtype=torch.complex128)
        b = torch.randn(batch, n, dtype=torch.complex128)
        gram = tb.block_vdot_torch(b, b)
        self.assertEqual(tuple(gram.shape), (batch, batch))
        self.assertGreater(float(gram[0, 0].real), 0.0)

        def matvec_batch(x):
            return x @ a.T

        for variant in ("block", "diagonal"):
            trace = []
            x, its, conv = tb.block_bicgstab_torch(
                b, matvec_batch, tol=1e-10, max_iter=200,
                if_rtol=True, variant=variant, trace=trace)
            self.assertTrue(all(conv))
            for i in range(batch):
                rel = float(torch.linalg.vector_norm(b[i] - a @ x[i]) /
                            torch.linalg.vector_norm(b[i]))
                self.assertLess(rel, 1e-9)
            self.assertEqual(len(its), batch)
            self.assertTrue(trace[-1]["final"])
            self.assertEqual(len(trace[-1]["true_residual"]), batch)
        # Already-converged (zero) RHS is excluded from the active block.
        bz = b.clone()
        bz[1] = 0
        xz, itsz, convz = tb.block_bicgstab_torch(
            bz, matvec_batch, tol=1e-10, max_iter=200, if_rtol=True)
        self.assertEqual(itsz[1], 0)
        self.assertTrue(all(convz))
        self.assertEqual(float(torch.linalg.vector_norm(xz[1])), 0.0)
        with self.assertRaises(ValueError):
            tb.block_bicgstab_torch(b, matvec_batch, variant="bad")

    def test_mixed_bistabcg_batch_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(13)
        n = 24
        batch = 4
        a = (torch.eye(n, dtype=torch.complex128) * 3.0 +
             0.15 * (torch.randn(n, n, dtype=torch.complex128) +
                     1j * torch.randn(n, n, dtype=torch.complex128)))
        b = torch.randn(batch, n, dtype=torch.complex128)

        class Op:
            def __init__(self, dtype):
                self.mat = a.to(dtype)
                self.dtype = dtype

            def matvec(self, v):
                return self.mat @ v.to(self.dtype)

            def matvec_batch(self, v):
                return v.to(self.dtype) @ self.mat.T

        self.assertEqual(tuple(tb.batch_vdot_torch(b, b).shape), (batch,))
        self.assertEqual(tuple(tb.batch_norm2_torch(b).shape), (batch,))
        x, report = tb.mixed_bistabcg_batch_torch(
            b, lambda dtype: Op(dtype), tol=1e-10, if_rtol=True,
            max_iter=500, chunk=8)
        self.assertTrue(all(report["converged"]))
        self.assertEqual(report["solver"], "mixed_bistabcg_batch")
        self.assertEqual(len(report["iterations"]), batch)
        for i in range(batch):
            rel = float(torch.linalg.vector_norm(b[i] - a @ x[i]) /
                        torch.linalg.vector_norm(b[i]))
            self.assertLess(rel, 1e-9)
            self.assertAlmostEqual(report["relative_true_residuals"][i],
                                   rel, places=12)
        bz = b.clone()
        bz[2] = 0
        xz, rz = tb.mixed_bistabcg_batch_torch(
            bz, lambda dtype: Op(dtype), tol=1e-10, if_rtol=True,
            max_iter=500, chunk=8)
        self.assertTrue(rz["converged"][2])
        self.assertEqual(rz["iterations"][2], 0)
        self.assertEqual(rz["stop_reasons"][2], "zero_or_initial")
        self.assertEqual(float(torch.linalg.vector_norm(xz[2])), 0.0)
        with self.assertRaises(RuntimeError):
            class NoBatchOp(Op):
                matvec_batch = None
            tb.mixed_bistabcg_batch_torch(
                b, lambda dtype: NoBatchOp(dtype), verbose=False)

    def test_mg_tools_and_mixed_vcycle_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(14)
        E, e = 2, 2
        coarse = (2, 2, 1, 1)
        fine_shape = (e, 4, 4, 2, 1)
        shape = (E, e, 4, 4, 2, 1)
        raw = (torch.randn(shape, dtype=torch.complex128) +
               1j * torch.randn(shape, dtype=torch.complex128))
        lonv = tb.local_orthogonalize_torch(raw, coarse)
        # Verify block-local CGS2 orthonormality over all coarse blocks.
        blocks = (lonv.reshape(E, e, 2, 2, 2, 2, 1, 2, 1, 1)
                  .permute(2, 4, 6, 8, 0, 1, 3, 5, 7, 9)
                  .contiguous().reshape(4, E, -1))
        gram = torch.matmul(blocks.conj(), blocks.transpose(-2, -1))
        orth_err = float((gram - torch.eye(E, dtype=gram.dtype)).abs().max())
        self.assertLess(orth_err, 1e-13)
        fine = (torch.randn(fine_shape, dtype=torch.complex64) +
                1j * torch.randn(fine_shape, dtype=torch.complex64))
        coarse_vec = tb.restrict_torch(lonv, fine)
        self.assertEqual(tuple(coarse_vec.shape), (E,) + coarse)
        self.assertEqual(coarse_vec.dtype, torch.complex64)
        fine_back = tb.prolong_torch(lonv, coarse_vec)
        self.assertEqual(tuple(fine_back.shape), fine_shape)
        self.assertEqual(fine_back.dtype, torch.complex64)
        # Reference contraction over the blocked fine layout.
        fine10 = fine.to(torch.complex128).reshape(e, 2, 2, 2, 2, 1, 2, 1, 1)
        ref_c = torch.einsum("eXxYyZzTt,EeXxYyZzTt->EXYZT",
                             fine10, lonv.conj())
        self.assertLess(float((coarse_vec.to(torch.complex128) -
                               ref_c).abs().max()), 1e-6)
        # Batched transfer matches single-vector path.
        batch = 3
        fbatch = (torch.randn((batch,) + fine_shape, dtype=torch.complex128) +
                  1j * torch.randn((batch,) + fine_shape,
                                   dtype=torch.complex128))
        cb = tb.restrict_batch_torch(lonv, fbatch)
        fb = tb.prolong_batch_torch(lonv, cb)
        self.assertEqual(tuple(cb.shape), (batch, E) + coarse)
        self.assertEqual(tuple(fb.shape), (batch,) + fine_shape)
        self.assertLess(float((cb[1] - tb.restrict_torch(lonv, fbatch[1]))
                              .abs().max()), 1e-12)
        self.assertLess(float((fb[1] - tb.prolong_torch(lonv, cb[1]))
                              .abs().max()), 1e-12)
        self.assertEqual(len(tb.block_norm_many_torch(fbatch)), batch)

        class Op:
            def __init__(self, diag):
                self.diag = diag

            def matvec(self, x):
                return self.diag * x

        class MG:
            num_level = 2
            support_parity = False

            def __init__(self):
                self.dtype_list = [torch.complex64]
                self.device_list = [torch.device("cpu")]
                self.op_list = [
                    Op(torch.ones(fine_shape, dtype=torch.complex64) * 1.1),
                    Op(torch.ones((E,) + coarse,
                                  dtype=torch.complex64) * 2.1),
                ]
                self.lonv_list = [lonv.to(torch.complex64)]

        mg = MG()
        vcycle = tb.MixedPrecisionVCycle_torch(
            mg, nu_pre=2, nu_post=2, coarse_iters=8)
        res = (torch.randn(fine_shape, dtype=torch.complex128) +
               1j * torch.randn(fine_shape, dtype=torch.complex128))
        out = vcycle.apply(res)
        self.assertEqual(out.dtype, torch.complex128)
        self.assertEqual(tuple(out.shape), fine_shape)
        self.assertEqual(vcycle.applications, 1)
        self.assertTrue(bool(torch.isfinite(out).all()))
        # Fine identity operator: pre-smoothing from x=0 yields x=b already.
        mg_id = MG()
        mg_id.op_list[0] = Op(torch.ones(fine_shape, dtype=torch.complex64))
        vc_id = tb.MixedPrecisionVCycle_torch(
            mg_id, nu_pre=2, nu_post=2, coarse_iters=8)
        ones = torch.ones(fine_shape, dtype=torch.complex128)
        out_id = vc_id.apply(ones)
        self.assertLess(float(torch.linalg.vector_norm(out_id - ones)), 1e-5)

        class BadMG(MG):
            support_parity = True

        with self.assertRaises(ValueError):
            tb.MixedPrecisionVCycle_torch(BadMG())

        class MockLegacy:
            num_level = 2
            support_parity = False
            dtype_list = [torch.complex64]
            device_list = [torch.device("cpu")]

            def __init__(self):
                self.tol = 0.0
                self.max_iter = 0
                self.b_list = [None]
                self._warm_x0 = object()
                self.convergence_history = [1]
                self.convergence_tol = 1

            def levels_back(self):
                self.levels_back_called = True

            def cycle(self):
                self.cycle_call = (self.tol, self.max_iter,
                                   tuple(self.b_list[0].shape),
                                   self._warm_x0)
                return self.b_list[0] * 0.5

        mock = MockLegacy()
        precond = tb.LegacyCyclePreconditioner_torch(
            mock, inner_tol=0.6, inner_iter=4)
        out_p = precond.apply(res)
        self.assertEqual(out_p.dtype, torch.complex128)
        self.assertEqual(tuple(out_p.shape), fine_shape)
        self.assertEqual(mock.cycle_call, (0.6, 4, fine_shape, None))
        self.assertEqual(mock.convergence_history, [])
        self.assertIsNone(mock._warm_x0)
        self.assertEqual(precond.applications, 1)

    def test_laplacian_eigenpairs_torch_reference(self):
        tb = self.tb
        import math
        # Periodic 4^3 color Laplacian: zero mode multiplicity equals color
        # dimension 3; the 4th lowest pair is lambda=2.
        evals, evecs, info = tb.laplacian_eigenpairs_torch(
            n_conv=4, ncv=16, tol=1e-8, atol=1e-8, lattice=4, seed=3,
            verbose=False)
        self.assertTrue(info["converged"])
        self.assertTrue(info["Converged"])
        for lam in evals[:3]:
            self.assertLess(abs(lam), 1e-8)
        self.assertLess(abs(evals[3] - 2.0), 1e-6)
        self.assertLess(info["orthonormality_error"], 1e-8)
        self.assertEqual(len(info["TrueResiduals"]), 4)
        self.assertEqual(info["mpi_size"], 1)
        ev_h, _, info_h = tb.laplacian_eigenpairs_torch(
            n_conv=1, ncv=16, tol=1e-8, atol=1e-8, lattice=4, seed=4,
            spectrum="highest", verbose=False)
        self.assertTrue(info_h["converged"])
        self.assertLess(abs(ev_h[0] - 12.0), 1e-6)
        ev_p, _, info_p = tb.laplacian_eigenpairs_torch(
            n_conv=1, ncv=16, tol=1e-8, atol=1e-8, lattice=4, seed=5,
            method="plain", verbose=False)
        self.assertTrue(info_p["converged"])
        self.assertLess(abs(ev_p[0]), 1e-8)
        ev_a, _, info_a = tb.laplacian_eigenpairs_torch(
            n_conv=1, ncv=16, tol=1e-8, atol=1e-8, lattice=4, seed=6,
            boundary_phase=(-1, 1, 1, 1), verbose=False)
        self.assertTrue(info_a["converged"])
        self.assertLess(abs(ev_a[0] - 2.0 * (1.0 - math.sqrt(0.5))), 1e-6)
        for bad in ("li", "bogus"):
            with self.assertRaises(ValueError):
                tb.laplacian_eigenpairs_torch(
                    n_conv=1, lattice=4, spectrum=bad, verbose=False)
        with self.assertRaises(ValueError):
            tb.laplacian_eigenpairs_torch(
                n_conv=2, lattice=4, method="plain", verbose=False)

    def test_wuppertal_and_onsite_einsum_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(15)
        # On-site Eexyzt contraction
        e_tensor = (torch.randn(4, 5, 2, 3, 2, 1, dtype=torch.complex64) +
                    1j * torch.randn(4, 5, 2, 3, 2, 1,
                                     dtype=torch.complex64))
        f_tensor = (torch.randn(5, 2, 3, 2, 1, dtype=torch.complex64) +
                    1j * torch.randn(5, 2, 3, 2, 1, dtype=torch.complex64))
        out = tb.Eexyzt_exyzt2Exyzt_torch(e_tensor, f_tensor)
        ref = torch.einsum("Eexyzt,exyzt->Exyzt", e_tensor, f_tensor)
        self.assertTrue(bool(torch.allclose(out, ref)))
        with self.assertRaises(TypeError):
            tb.Eexyzt_exyzt2Exyzt_torch(
                e_tensor, f_tensor.to(torch.complex128))
        # Wuppertal smearing: constant field preserved for U=I
        lx, ly, lz, lt = 3, 3, 3, 2
        shape = (4, 3, lx, ly, lz, lt)
        eye = torch.eye(3, dtype=torch.complex128).reshape(
            3, 3, 1, 1, 1, 1, 1)
        u_id = eye.repeat(1, 1, 4, lx, ly, lz, lt)
        const = torch.randn(4, 3, 1, 1, 1, 1,
                            dtype=torch.complex128).expand(shape).clone()
        y_const = tb.wuppertal_smear_torch(const, u_id, rho=2.0, nstep=5,
                                          verbose=False)
        self.assertLess(float(torch.linalg.vector_norm(y_const - const)),
                        1e-11)
        # Nonconstant phase gauge: compare against explicit step reference
        theta = torch.randn(4, lx, ly, lz, lt, dtype=torch.float64)
        phases = torch.exp(1j * theta)
        u = eye.reshape(3, 3, 1, 1, 1, 1, 1) * phases.unsqueeze(0).unsqueeze(0)
        src = (torch.randn(shape, dtype=torch.complex128) +
               1j * torch.randn(shape, dtype=torch.complex128))
        rho, nstep = 4.0, 3
        sigma = rho * rho / (4.0 * nstep)
        y = tb.wuppertal_smear_torch(src, u, rho=rho, nstep=nstep,
                                    verbose=False)
        x = src.clone()
        for _ in range(nstep):
            acc = torch.zeros_like(x)
            for mu, axis in enumerate((2, 3, 4)):
                u_mu = u[:, :, mu]
                x_plus = torch.roll(x, -1, dims=axis)
                v_roll = torch.roll(u_mu.conj().transpose(0, 1), 1,
                                    dims=axis)
                x_minus = torch.roll(x, 1, dims=axis)
                acc = acc + torch.einsum("abxyzt,mbxyzt->maxyzt",
                                         u_mu, x_plus)
                acc = acc + torch.einsum("abxyzt,mbxyzt->maxyzt",
                                         v_roll, x_minus)
            x = (1.0 - 6.0 * sigma) * x + sigma * acc
        self.assertLess(float(torch.linalg.vector_norm(y - x)), 1e-11)
        with self.assertRaises(AssertionError):
            tb.wuppertal_smear_torch(src[:, :, 0], u)

    def test_linalg_and_stencil_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(16)
        a = (torch.randn(3, 4, dtype=torch.complex128) +
             1j * torch.randn(3, 4, dtype=torch.complex128))
        b = (torch.randn(3, 4, dtype=torch.complex128) +
             1j * torch.randn(3, 4, dtype=torch.complex128))
        self.assertTrue(bool(torch.allclose(
            tb.vdot_torch(a, b),
            torch.vdot(a.reshape(-1), b.reshape(-1)))))
        pairs = tb.vdot_many_torch([(a, b), (b, a)])
        self.assertEqual(len(pairs), 2)
        self.assertTrue(bool(torch.allclose(pairs[0], tb.vdot_torch(a, b))))
        self.assertAlmostEqual(tb.norm_torch(a),
                               float(torch.linalg.vector_norm(a)),
                               places=12)
        norms = tb.norm_many_torch([a, b])
        self.assertAlmostEqual(norms[0], float(torch.linalg.vector_norm(a)),
                               places=12)

        e, x, y, z, t = 2, 2, 2, 2, 2
        sit = (torch.randn(e, e, x, y, z, t, dtype=torch.complex64) +
               1j * torch.randn(e, e, x, y, z, t, dtype=torch.complex64))
        hop_nn = (torch.randn(2, 4, e, e, x, y, z, t,
                              dtype=torch.complex64) +
                  1j * torch.randn(2, 4, e, e, x, y, z, t,
                                   dtype=torch.complex64))
        hop_diag = (torch.randn(2, 2, 6, e, e, x, y, z, t,
                                dtype=torch.complex64) +
                    1j * torch.randn(2, 2, 6, e, e, x, y, z, t,
                                     dtype=torch.complex64))
        v = (torch.randn(e, x, y, z, t, dtype=torch.complex64) +
             1j * torch.randn(e, x, y, z, t, dtype=torch.complex64))
        out = tb.apply_stencil_torch(hop_nn, hop_diag, sit, v)
        ref = torch.einsum("EeXYZT,eXYZT->EXYZT", sit, v)
        for d in range(4):
            ref = ref + torch.einsum(
                "EeXYZT,eXYZT->EXYZT", hop_nn[0, d],
                torch.roll(v, -1, d + 1))
            ref = ref + torch.einsum(
                "EeXYZT,eXYZT->EXYZT", hop_nn[1, d],
                torch.roll(v, 1, d + 1))
        for pi, (d1, d2) in enumerate(tb.PAIRS):
            for s1i, s1 in enumerate(tb.SIGN):
                for s2i, s2 in enumerate(tb.SIGN):
                    shift = [0, 0, 0, 0]
                    shift[d1] = -s1
                    shift[d2] = -s2
                    ref = ref + torch.einsum(
                        "EeXYZT,eXYZT->EXYZT", hop_diag[s1i, s2i, pi],
                        torch.roll(v, tuple(shift), [1, 2, 3, 4]))
        self.assertLess(float((out - ref).abs().max()), 1e-4)
        batch = 3
        vb = (torch.randn(batch, e, x, y, z, t, dtype=torch.complex64) +
              1j * torch.randn(batch, e, x, y, z, t,
                               dtype=torch.complex64))
        ob = tb.apply_stencil_torch(hop_nn, hop_diag, sit, vb)
        self.assertEqual(tuple(ob.shape), (batch, e, x, y, z, t))
        self.assertLess(float((ob[1] - tb.apply_stencil_torch(
            hop_nn, hop_diag, sit, vb[1])).abs().max()), 1e-5)

    def test_build_stencil_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(17)
        E, e, x, y, z, t = 2, 2, 2, 2, 2, 2
        coarse = (2, 2, 2, 2)
        fine_shape = (e, 2 * x, 2 * y, 2 * z, 2 * t)
        raw = (torch.randn((E,) + fine_shape, dtype=torch.complex128) +
               1j * torch.randn((E,) + fine_shape, dtype=torch.complex128))
        lonv = tb.local_orthogonalize_torch(raw, coarse)
        m = (torch.randn(e, e, dtype=torch.complex128) +
             1j * torch.randn(e, e, dtype=torch.complex128)) / 10.0
        c1 = torch.randn(4, dtype=torch.complex128) * 0.3
        c2 = torch.randn(4, dtype=torch.complex128) * 0.2

        def matvec(f):
            out = torch.einsum("ij,jxyzt->ixyzt", m, f)
            for d in range(4):
                out = out + c1[d] * torch.roll(f, -1, d + 1)
                out = out + c2[d] * torch.roll(f, 1, d + 1)
            return out

        hop_nn, hop_diag, sit = tb.build_stencil_torch(
            matvec, lonv, E, e, fine_shape[1:], coarse,
            lonv.dtype, lonv.device, verbose=False)
        mt = tb.build_stencil_mt_torch(
            [matvec], lonv, E, e, fine_shape[1:], coarse,
            lonv.dtype, lonv.device, nthreads=2, verbose=False)
        for lhs_t, rhs_t in zip((hop_nn, hop_diag, sit), mt):
            self.assertTrue(bool(torch.equal(lhs_t, rhs_t)))
        mt_slow = tb.build_stencil_mt_torch(
            [matvec], lonv, E, e, fine_shape[1:], coarse,
            lonv.dtype, lonv.device, nthreads=1, verbose=False,
            fast=False)
        for lhs_t, rhs_t in zip((hop_nn, hop_diag, sit), mt_slow):
            self.assertLess(float((lhs_t - rhs_t).abs().max()), 1e-12)

        def matvec_batch(fb):
            return torch.stack([matvec(fb[i]) for i in range(fb.shape[0])],
                               dim=0)

        mt_batch = tb.build_stencil_mt_torch(
            [matvec_batch], lonv, E, e, fine_shape[1:], coarse,
            lonv.dtype, lonv.device, nthreads=1, verbose=False, batch=True)
        for lhs_t, rhs_t in zip((hop_nn, hop_diag, sit), mt_batch):
            self.assertLess(float((lhs_t - rhs_t).abs().max()), 1e-12)
        self.assertEqual(tuple(hop_nn.shape), (2, 4, E, E) + coarse)
        self.assertEqual(tuple(hop_diag.shape), (2, 2, 6, E, E) + coarse)
        self.assertEqual(tuple(sit.shape), (E, E) + coarse)
        coarse_vec = (torch.randn((E,) + coarse, dtype=torch.complex128) +
                      1j * torch.randn((E,) + coarse,
                                       dtype=torch.complex128))
        lhs = tb.apply_stencil_torch(hop_nn, hop_diag, sit, coarse_vec)
        rhs = tb.restrict_torch(
            lonv, matvec(tb.prolong_torch(lonv, coarse_vec)))
        rel = float((lhs - rhs).abs().max() / rhs.abs().max())
        self.assertLess(rel, 1e-12)
        batch_vec = torch.stack([coarse_vec, 2.0 * coarse_vec], dim=0)
        got_batch = tb._stencil_matvec_batch_torch(
            (sit, hop_nn, hop_diag), batch_vec)
        self.assertTrue(bool(torch.allclose(
            got_batch[0], lhs, atol=1e-12, rtol=0)))
        self.assertTrue(bool(torch.allclose(
            got_batch[1], 2.0 * lhs, atol=1e-12, rtol=0)))
        with self.assertRaises(ValueError):
            tb.build_stencil_torch(
                matvec, lonv, E, e, fine_shape[1:], (1, 2, 2, 2),
                lonv.dtype, lonv.device, verbose=False)

    def test_give_null_vecs_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(18)
        dof, e, lx, ly, lz, lt = 2, 12, 2, 2, 2, 2
        template = torch.empty((dof, e, lx, ly, lz, lt),
                               dtype=torch.complex64)
        scale = torch.ones((e, lx, ly, lz, lt), dtype=torch.complex64) * 2.5

        def matvec(v):
            return scale * v

        out = tb.give_null_vecs_torch(
            template, matvec, tol=1e-2, ortho_null_vecs=True, verbose=False)
        self.assertEqual(tuple(out.shape), tuple(template.shape))
        self.assertEqual(out.dtype, template.dtype)
        self.assertTrue(bool(torch.isfinite(out).all()))
        flat = out.reshape(dof, -1)
        gram = flat @ flat.conj().T
        self.assertAlmostEqual(float(gram[0, 0].real), 1.0, places=5)
        self.assertAlmostEqual(float(gram[1, 1].real), 1.0, places=5)
        off = gram.clone()
        off.fill_diagonal_(0)
        self.assertLess(float(off.abs().max()), 1e-5)
        calls = []

        def custom(b, tol, verbose):
            calls.append((tuple(b.shape), tol, verbose))
            return 0.5 * b

        out2 = tb.give_null_vecs_torch(
            template, matvec, bistabcg=custom, tol=1e-3, verbose=True)
        self.assertEqual(len(calls), dof)
        self.assertAlmostEqual(calls[0][1], 1e-3)
        self.assertTrue(bool(torch.isfinite(out2).all()))

    def test_gauge_field_generator_torch_reference(self):
        torch = self.torch
        tb = self.tb
        gm = tb._gell_mann_torch(torch.complex128, "cpu")
        self.assertTrue(bool(torch.allclose(
            gm, gm.conj().transpose(-1, -2))))
        traces = gm.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        self.assertLess(float(traces.abs().max()), 1e-12)
        shape = (3, 3, 4, 2, 2, 2, 2)
        u = torch.empty(shape, dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=7, verbose=False)
        self.assertTrue(tb.check_su3_torch(u, tol=1e-4, verbose=False))
        u2 = torch.empty_like(u)
        tb.generate_gauge_field_torch(u2, sigma=0.1, seed=7, verbose=False)
        self.assertTrue(bool(torch.equal(u, u2)))
        u3 = torch.empty_like(u)
        tb.generate_gauge_field_torch(u3, sigma=0.1, seed=8, verbose=False)
        self.assertFalse(bool(torch.equal(u, u3)))
        u128 = torch.empty(shape, dtype=torch.complex128)
        tb.generate_gauge_field_torch(u128, sigma=0.1, seed=7, verbose=False)
        self.assertTrue(tb.check_su3_torch(u128, tol=1e-10, verbose=False))
        bad = u.clone()
        bad[0, 0, 0, 0, 0, 0, 0] = bad[0, 0, 0, 0, 0, 0, 0] + 0.1
        self.assertFalse(tb.check_su3_torch(bad, tol=1e-3, verbose=False))

    def test_lattice_sources_torch_reference(self):
        torch = self.torch
        tb = self.tb
        import math
        lat = [4, 3, 2, 2]
        p = tb.point_source_torch(lat, [1, 2, 0, 1], spin=2, color=1,
                                  dtype=torch.complex64)
        self.assertEqual(tuple(p.shape), (4, 3, 4, 3, 2, 2))
        self.assertEqual(float(p.abs().sum()), 1.0)
        self.assertEqual(complex(p[2, 1, 1, 2, 0, 1]), 1.0)
        w = tb.wall_source_torch(lat, 1)
        self.assertEqual(float(w.abs().sum()), 4 * 3 * 4 * 3 * 2)
        v = tb.volume_source_torch(lat, spin=0)
        self.assertEqual(float(v.abs().sum()), 3 * 4 * 3 * 2 * 2)
        z1 = tb.z2_source_torch(lat, seed=5)
        z2 = tb.z2_source_torch(lat, seed=5)
        self.assertTrue(bool(torch.equal(z1, z2)))
        self.assertTrue(bool(torch.all((z1.real == 1) | (z1.real == -1))))
        self.assertEqual(float(z1.imag.abs().max()), 0.0)
        m = tb.momentum_source_torch(lat, [1, 0, 1, 0])
        self.assertTrue(bool(torch.allclose(m.abs(), torch.ones_like(m.abs()))))
        for x in range(lat[0]):
            expected = complex(math.cos(2 * math.pi * x / lat[0]),
                               math.sin(2 * math.pi * x / lat[0]))
            self.assertTrue(bool(torch.allclose(
                m[0, 0, x, 0, 0, 0],
                torch.tensor(expected, dtype=torch.complex128), atol=1e-12)))
        self.assertTrue(bool(torch.equal(tb.fermion_source_torch(
            lat, "point", [1, 2, 0, 1], 2, 1, dtype=torch.complex64), p)))
        self.assertTrue(bool(torch.equal(
            tb.fermion_source_torch(lat, "wall", 1), w)))
        self.assertTrue(bool(torch.equal(
            tb.fermion_source_torch(lat, "volume", spin=0), v)))
        self.assertTrue(bool(torch.equal(
            tb.fermion_source_torch(lat, "momentum", mode=[1, 0, 1, 0]), m)))
        self.assertTrue(bool(torch.equal(
            tb.fermion_source_torch(lat, "z2", seed=5), z1)))
        with self.assertRaises(ValueError):
            tb.fermion_source_torch(lat, "bad")

    def test_clover_stout_api_parity_torch_reference(self):
        torch = self.torch
        tb = self.tb
        u = torch.empty((3, 3, 4, 2, 2, 2, 2), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=21, verbose=False)
        clover = tb.make_clover(u, kappa=0.1, u_0=1.0,
                               support_parallel=True, verbose=False, csw=1.0)
        clover_default = tb.make_clover(u)
        self.assertTrue(bool(torch.equal(clover, clover_default)))
        a = tb.add_I(clover, verbose=False)
        self.assertTrue(bool(torch.allclose(
            tb.cut_I(a, verbose=False), clover, rtol=1e-5, atol=1e-6)))
        inv = tb.inverse(a, verbose=False)
        self.assertTrue(bool(torch.isfinite(inv).all()))
        src = (torch.randn(4, 3, 2, 2, 2, 2, dtype=torch.complex64) +
               1j * torch.randn(4, 3, 2, 2, 2, 2, dtype=torch.complex64))
        self.assertTrue(bool(torch.equal(
            tb.give_clover(src, clover, verbose=False),
            tb.give_clover_ee_torch(src, clover))))
        self.assertTrue(bool(torch.equal(
            tb.give_clover(src, clover, verbose=False),
            tb.give_clover_oo_torch(src, clover))))
        s1 = tb.stout_smear_full(torch.tensor(u), nstep=1, rho=0.12)
        s2 = tb.stout_smear_full_torch(u, nstep=1, rho=0.12,
                                       support_parallel=False,
                                       dir_ignore=4,
                                       staple_convention="quda")
        self.assertTrue(bool(torch.equal(s1, s2)))

    def test_give_null_vecs_mt_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(23)
        dof, e = 2, 2
        lat = (2, 2, 2, 2)
        shape = (dof, e) + lat

        def matvec(v):
            return 2.5 * v

        seq = tb.give_null_vecs_mt_torch(
            [matvec], dof, e, lat, torch.complex64, torch.device("cpu"),
            nv_iters=1, verbose=False)
        self.assertEqual(tuple(seq.shape), shape)
        self.assertTrue(bool(torch.isfinite(seq).all()))
        for i in range(dof):
            self.assertAlmostEqual(
                float(torch.linalg.vector_norm(seq[i])), 1.0, places=5)

        def batch_matvec(vb):
            return 2.5 * vb

        batch = tb.give_null_vecs_mt_torch(
            matvec, dof, e, lat, torch.complex64, torch.device("cpu"),
            nv_iters=1, batch_matvec=batch_matvec, batch_chunk=1,
            verbose=False)
        self.assertEqual(tuple(batch.shape), shape)
        self.assertTrue(bool(torch.isfinite(batch).all()))
        for i in range(dof):
            self.assertAlmostEqual(
                float(torch.linalg.vector_norm(batch[i])), 1.0, places=5)
        with self.assertRaises(TypeError):
            tb.give_null_vecs_mt_torch(
                [matvec], dof, e, lat, torch.complex64, torch.device("cpu"),
                nv_iters=1, verbose=False, batch_matvec=object())

    def test_gamma_constants_torch_reference(self):
        torch = self.torch
        tb = self.tb
        g = tb.gamma_torch()
        self.assertEqual(tuple(g.shape), (4, 4, 4))
        g5 = tb.gamma5_torch()
        self.assertEqual(tuple(g5.shape), (4, 4))
        eye = torch.eye(4, dtype=torch.complex64)
        self.assertTrue(bool(torch.allclose(g5 @ g5, eye, atol=1e-6)))
        self.assertTrue(bool(torch.allclose(g5, g5.conj().T, atol=1e-6)))
        gg = tb.gamma_gamma_torch()
        self.assertEqual(tuple(gg.shape), (6, 4, 4))
        for idx, (a, b) in enumerate(((0, 1), (0, 2), (0, 3),
                                      (1, 2), (1, 3), (2, 3))):
            self.assertTrue(bool(torch.allclose(gg[idx], g[a] @ g[b])))

    def test_wilson_hopping_api_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(27)
        x, y, z, t = 2, 2, 2, 4
        ht = t // 2
        u_full = torch.empty((3, 3, 4, x, y, z, t), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u_full, sigma=0.1, seed=5,
                                      verbose=False)
        u_eo = torch.empty((2, 3, 3, 4, x, y, z, ht),
                           dtype=torch.complex64)
        for p in (0, 1):
            xs = torch.arange(x)[:, None, None, None]
            ys = torch.arange(y)[None, :, None, None]
            zs = torch.arange(z)[None, None, :, None]
            t2 = torch.arange(ht)[None, None, None, :]
            tf = 2 * t2 + (((xs + ys + zs) & 1) ^ p)
            idx = (((xs * y + ys) * z + zs) * t + tf).reshape(-1)
            u_eo[p] = (u_full.reshape(3, 3, 4, -1)[..., idx]
                       .reshape(3, 3, 4, x, y, z, ht))
        for phase in ((1, 1, 1, 1), (-1, 1, 1, -1)):
            src_o = (torch.randn(4, 3, x, y, z, ht,
                                 dtype=torch.complex64) +
                     1j * torch.randn(4, 3, x, y, z, ht,
                                      dtype=torch.complex64))
            src_e = (torch.randn(4, 3, x, y, z, ht,
                                 dtype=torch.complex64) +
                     1j * torch.randn(4, 3, x, y, z, ht,
                                      dtype=torch.complex64))
            eo = tb.give_wilson_eo_torch(
                src_o, u_eo, kappa=0.125, u_0=1.0, boundary_phase=phase)
            oe = tb.give_wilson_oe_torch(
                src_e, u_eo, kappa=0.125, u_0=1.0, boundary_phase=phase)
            full_o = tb.compact_fermion_to_full(src_o, 1)
            full_e = tb.compact_fermion_to_full(src_e, 0)
            out_o = tb.give_wilson_torch(
                full_o, u_full, kappa=0.125, with_I=False,
                boundary_phase=phase)
            out_e = tb.give_wilson_torch(
                full_e, u_full, kappa=0.125, with_I=False,
                boundary_phase=phase)
            self.assertTrue(bool(torch.allclose(
                eo, tb.full_fermion_to_compact(out_o, 0), atol=1e-5)))
            self.assertTrue(bool(torch.allclose(
                oe, tb.full_fermion_to_compact(out_e, 1), atol=1e-5)))
        src = (torch.randn(4, 3, x, y, z, t, dtype=torch.complex64) +
               1j * torch.randn(4, 3, x, y, z, t, dtype=torch.complex64))
        w1 = tb.give_wilson_torch(src, u_full, kappa=0.125, with_I=True)
        w0 = tb.give_wilson_torch(src, u_full, kappa=0.125, with_I=False)
        self.assertTrue(bool(torch.allclose(w1, src + w0, atol=1e-6)))
        self.assertEqual(tb.normalize_boundary_phase_torch((1, 1, 1, -1),
                                                           -1),
                         (1.0, 1.0, 1.0, -1.0))
        self.assertEqual(tb.normalize_boundary_phase_torch(None, -1),
                         (1.0, 1.0, 1.0, -1.0))
        with self.assertRaises(ValueError):
            tb.normalize_boundary_phase_torch((1, 1, 1, 1), -1)

    def test_hopping_matrices_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(29)
        x, y, z, t = 2, 2, 2, 4
        u = torch.empty((3, 3, 4, x, y, z, t), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=5, verbose=False)
        src = (torch.randn(4, 3, x, y, z, t, dtype=torch.complex64) +
               1j * torch.randn(4, 3, x, y, z, t, dtype=torch.complex64))
        src_flat = src.reshape(12, x, y, z, t)
        for phase in ((1, 1, 1, 1), (-1, 1, 1, -1)):
            acc = torch.zeros_like(src_flat)
            for d in range(4):
                mp = tb.give_hopping_plus_torch(
                    d, u, kappa=0.125, boundary_phase=phase)
                mm = tb.give_hopping_minus_torch(
                    d, u, kappa=0.125, boundary_phase=phase)
                self.assertEqual(tuple(mp.shape), (12, 12, x, y, z, t))
                self.assertEqual(tuple(mm.shape), (12, 12, x, y, z, t))
                sp = torch.roll(src_flat, -1, 1 + d)
                sm = torch.roll(src_flat, 1, 1 + d)
                acc = acc + torch.einsum("ijxyzt,jxyzt->ixyzt", mp, sp)
                acc = acc + torch.einsum("ijxyzt,jxyzt->ixyzt", mm, sm)
            ref = tb.give_wilson_torch(
                src, u, kappa=0.125, with_I=False, boundary_phase=phase)
            self.assertTrue(bool(torch.allclose(
                acc.reshape(4, 3, x, y, z, t), ref, atol=1e-5)))
        for d in range(4):
            sel = [slice(None)] * 7
            sel[3 + d] = -1
            u_head = u[tuple(sel)]
            a = tb.give_hopping_minus_torch(d, u, kappa=0.125)
            b = tb.give_hopping_minus_torch(
                d, u, U_head=u_head, kappa=0.125)
            self.assertTrue(bool(torch.allclose(a, b, atol=1e-5)))
        # Application helpers produce the full hopping sum and halo/parity masks.
        acc = torch.zeros_like(src_flat)
        for d in range(4):
            mp = tb.give_hopping_plus_torch(d, u, kappa=0.125)
            mm = tb.give_hopping_minus_torch(d, u, kappa=0.125)
            acc = acc + tb.give_wilson_plus_torch(d, src_flat, mp)
            acc = acc + tb.give_wilson_minus_torch(d, src_flat, mm)
            sel = [slice(None)] * 5
            sel[1 + d] = 0
            tail = src_flat[tuple(sel)].clone()
            sel[1 + d] = -1
            head = src_flat[tuple(sel)].clone()
            self.assertTrue(bool(torch.allclose(
                tb.give_wilson_plus_torch(d, src_flat, mp),
                tb.give_wilson_plus_torch(d, src_flat, mp, src_tail=tail),
                atol=1e-6)))
            self.assertTrue(bool(torch.allclose(
                tb.give_wilson_minus_torch(d, src_flat, mm),
                tb.give_wilson_minus_torch(d, src_flat, mm,
                                           src_head=head),
                atol=1e-6)))
        ref_flat = tb.give_wilson_torch(
            src, u, kappa=0.125, with_I=False).reshape(12, x, y, z, t)
        self.assertTrue(bool(torch.allclose(acc, ref_flat, atol=1e-5)))
        d = 3
        mp = tb.give_hopping_plus_torch(d, u, kappa=0.125)
        out = tb.give_wilson_plus_torch(d, src_flat, mp, parity=0)
        shifted = torch.roll(src_flat, -1, 1 + d)
        mask = tb._eo_mask_torch(src_flat, 1)
        shifted[..., mask] = src_flat[..., mask]
        manual = torch.einsum("Eexyzt,exyzt->Exyzt", mp, shifted)
        self.assertTrue(bool(torch.allclose(out, manual)))

    def test_sitting_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(30)
        x, y, z, t = 2, 2, 2, 4
        u = torch.empty((3, 3, 4, x, y, z, t), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=5, verbose=False)
        cl = tb.make_clover(u, kappa=0.125, csw=1.0)
        src = (torch.randn(12, x, y, z, t, dtype=torch.complex64) +
               1j * torch.randn(12, x, y, z, t, dtype=torch.complex64))
        identity = tb.SittingTorch(None)
        self.assertIs(identity.matvec(src), src)
        src_batch = src.unsqueeze(0)
        self.assertIs(identity.matvec_batch(src_batch), src_batch)
        sitting = tb.SittingTorch(cl)
        out = sitting.matvec(src)
        eye = torch.eye(12, dtype=torch.complex64).reshape(12, 12, 1, 1, 1, 1)
        full = eye.expand(12, 12, x, y, z, t) + cl.reshape(12, 12, x, y, z, t)
        ref = torch.einsum("EeXYZT,eXYZT->EXYZT", full, src)
        self.assertTrue(bool(torch.allclose(out, ref)))
        batch = torch.stack([src, 2.0 * src], dim=0)
        ob = sitting.matvec_batch(batch)
        self.assertTrue(bool(torch.allclose(ob[0], out, atol=1e-6)))
        self.assertTrue(bool(torch.allclose(ob[1], 2.0 * out, atol=1e-6)))
        parity = tb.SittingTorch(cl, support_parity=True)
        self.assertEqual(tuple(parity.M_e.shape), (12, 12, x, y, z, t // 2))
        self.assertEqual(tuple(parity.M_o.shape), (12, 12, x, y, z, t // 2))
        for me, mi in ((parity.M_e, parity.M_e_inv),
                       (parity.M_o, parity.M_o_inv)):
            a = me.reshape(12, 12, -1).permute(2, 0, 1)
            b = mi.reshape(12, 12, -1).permute(2, 0, 1)
            err = float((a @ b - torch.eye(12, dtype=a.dtype)).abs().max())
            self.assertLess(err, 1e-4)
        parity_only = tb.SittingTorch(cl, support_parity=True,
                                      parity_only=True)
        self.assertIsNone(parity_only.M)
        self.assertIsNone(parity_only.clover_term)
        with self.assertRaises(ValueError):
            sitting.matvec_batch(src)

    def test_parity_layout_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(31)
        a = (torch.randn(4, 3, 2, 2, 2, 4, dtype=torch.complex64) +
             1j * torch.randn(4, 3, 2, 2, 2, 4, dtype=torch.complex64))
        parity = tb.oooxyzt2poooxyzt_torch(a)
        self.assertEqual(tuple(parity.shape), (2, 4, 3, 2, 2, 2, 2))
        restored = tb.poooxyzt2oooxyzt_torch(parity)
        self.assertTrue(bool(torch.equal(restored, a)))
        out = torch.empty_like(parity)
        self.assertIs(tb.oooxyzt2poooxyzt_torch(a, out=out), out)
        self.assertTrue(bool(torch.equal(out, parity)))
        back = torch.empty_like(a)
        self.assertIs(tb.poooxyzt2oooxyzt_torch(parity, out=back), back)
        self.assertTrue(bool(torch.equal(back, a)))
        mask = torch.zeros(2, 2, 2, 4, dtype=torch.bool)
        for x in range(2):
            for y in range(2):
                for z in range(2):
                    for t in range(4):
                        mask[x, y, z, t] = ((x + y + z + t) % 2 == 0)
        self.assertTrue(bool(torch.equal(
            parity[0], a[..., mask].reshape(4, 3, 2, 2, 2, 2))))
        with self.assertRaises(ValueError):
            tb.oooxyzt2poooxyzt_torch(torch.zeros(2, 2, 2, 3))
        with self.assertRaises(ValueError):
            tb.oooxyzt2poooxyzt_torch(a, out=torch.empty(2, 2, 2, 2))

    def test_hopping_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(32)
        x, y, z, t = 2, 2, 2, 4
        u = torch.empty((3, 3, 4, x, y, z, t), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=5, verbose=False)
        hop = tb.HoppingTorch(u, kappa=0.125, boundary_phase=(1, 1, 1, 1))
        src = (torch.randn(12, x, y, z, t, dtype=torch.complex64) +
               1j * torch.randn(12, x, y, z, t, dtype=torch.complex64))
        out = hop.matvec(src)
        ref = tb.give_wilson_torch(
            src.reshape(4, 3, x, y, z, t), u, kappa=0.125,
            with_I=False).reshape(12, x, y, z, t)
        self.assertTrue(bool(torch.allclose(out, ref, atol=1e-5)))
        batch = torch.stack([src, 2.0 * src], dim=0)
        ob = hop.matvec_batch(batch)
        self.assertTrue(bool(torch.allclose(ob[1], 2.0 * out, atol=1e-5)))
        parity = tb.oooxyzt2poooxyzt_torch(src)
        src_e, src_o = parity[0], parity[1]
        eo = hop.matvec_eo(src_o)
        oe = hop.matvec_oe(src_e)
        self.assertEqual(tuple(eo.shape), (12, x, y, z, t // 2))
        self.assertEqual(tuple(oe.shape), (12, x, y, z, t // 2))
        hp = tb.HoppingTorch(u, kappa=0.125, support_parity=True)
        self.assertEqual(tuple(hp.M_e_plus_list[0].shape),
                         (12, 12, x, y, z, t // 2))
        self.assertEqual(tuple(hp.M_o_minus_list[3].shape),
                         (12, 12, x, y, z, t // 2))
        self.assertEqual(tuple(hp.M_plus_list[0].shape),
                         (12, 12, x, y, z, t))
        hpo = tb.HoppingTorch(u, kappa=0.125, support_parity=True,
                              parity_only=True)
        self.assertIsNone(hpo.M_plus_list[0])
        self.assertIsNone(hpo.M_minus_list[0])
        with self.assertRaises(RuntimeError):
            hpo.matvec(src)
        with self.assertRaises(ValueError):
            hop.matvec_batch(src)

    def test_operator_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(33)
        x, y, z, t = 2, 2, 2, 4
        ht = t // 2
        u = torch.empty((3, 3, 4, x, y, z, t), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=5, verbose=False)
        cl = tb.make_clover(u, kappa=0.125, csw=1.0)
        op = tb.OperatorTorch(U=u, clover_term=cl, kappa=0.125,
                              support_parity=True)
        src = (torch.randn(4, 3, x, y, z, t, dtype=torch.complex64) +
               1j * torch.randn(4, 3, x, y, z, t, dtype=torch.complex64))
        out = op.matvec(src)
        flat = src.reshape(12, x, y, z, t)
        out_flat = op.matvec(flat)
        self.assertTrue(bool(torch.allclose(
            out.reshape(12, x, y, z, t), out_flat)))
        self.assertTrue(bool(torch.allclose(
            op.matvec_all(flat), out_flat, atol=1e-5)))
        par = tb.oooxyzt2poooxyzt_torch(flat)
        xe, xo = par[0], par[1]
        ye = op.matvec_eeo(xe, xo)
        yo = op.matvec_oeo(xe, xo)
        full = tb.poooxyzt2oooxyzt_torch(torch.stack([ye, yo], dim=0))
        self.assertTrue(bool(torch.allclose(full, out_flat, atol=1e-5)))
        b_e = (torch.randn(12, x, y, z, ht, dtype=torch.complex64) +
               1j * torch.randn(12, x, y, z, ht, dtype=torch.complex64))
        b_o = (torch.randn(12, x, y, z, ht, dtype=torch.complex64) +
               1j * torch.randn(12, x, y, z, ht, dtype=torch.complex64))
        x_e = op.give_x_e(b_e, b_o)
        self.assertTrue(bool(torch.allclose(
            op.matvec_eo(b_o) + op.matvec_ee(x_e), b_e, atol=1e-4)))
        bpar = op.give_b_parity(b_e, b_o)
        self.assertEqual(tuple(bpar.shape), (12, x, y, z, ht))
        self.assertEqual(tuple(op.matvec_parity(b_o).shape),
                         (12, x, y, z, ht))
        batch = torch.stack([flat, 2.0 * flat], dim=0)
        ob = op.matvec_batch(batch)
        self.assertTrue(bool(torch.allclose(
            ob[1], 2.0 * out_flat, atol=1e-5)))
        op_par = tb.OperatorTorch(
            U=u, clover_term=cl, kappa=0.125, support_parity=True,
            parity_only=True)
        self.assertTrue(op_par.parity_only)
        self.assertIsNone(op_par.hopping.M_plus_list[0])
        self.assertIsNone(op_par.sitting.M)
        self.assertTrue(bool(torch.allclose(
            op_par.matvec(src), out, atol=1e-5)))
        self.assertTrue(bool(torch.allclose(
            op_par.matvec(flat), out_flat, atol=1e-5)))
        self.assertTrue(bool(torch.allclose(
            op_par.matvec_batch(batch), ob, atol=1e-5)))
        self.assertTrue(bool(torch.allclose(
            op_par.matvec_parity(b_o), op.matvec_parity(b_o), atol=1e-5)))
        self.assertTrue(bool(torch.allclose(
            op_par.matvec_eo(b_o), op.matvec_eo(b_o), atol=1e-5)))
        self.assertTrue(bool(torch.allclose(
            op_par.matvec_oe(b_e), op.matvec_oe(b_e), atol=1e-5)))

    def test_operator_torch_coarse_galerkin_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(44)
        x, y, z, t = 2, 2, 2, 4
        u = torch.empty((3, 3, 4, x, y, z, t), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=6, verbose=False)
        cl = tb.make_clover(u, kappa=0.125, csw=1.0)
        fh = tb.HoppingTorch(U=u, kappa=0.125, u_0=1.0)
        fs = tb.SittingTorch(clover_term=cl)
        e = 2
        nv = (torch.randn(e, 12, 1, 2, 1, 2, 1, 2, 2, 2,
                          dtype=torch.complex64) +
              1j * torch.randn(e, 12, 1, 2, 1, 2, 1, 2, 2, 2,
                               dtype=torch.complex64))
        coarse = tb.OperatorTorch(
            fine_hopping=fh, fine_sitting=fs, local_ortho_null_vecs=nv,
            kappa=0.125, u_0=1.0)
        cvec = (torch.randn(e, 1, 1, 1, 2, dtype=torch.complex64) +
                1j * torch.randn(e, 1, 1, 1, 2, dtype=torch.complex64))
        fine = tb.prolong_torch(nv, cvec)
        manual = tb.restrict_torch(
            nv, fh.matvec(fine) + fs.matvec(fine))
        got = coarse.matvec(cvec)
        self.assertTrue(bool(torch.allclose(got, manual, atol=1e-5)))
        batch = torch.stack([cvec, 2.0 * cvec], dim=0)
        got_b = coarse.matvec_batch(batch)
        self.assertTrue(bool(torch.allclose(
            got_b[0], manual, atol=1e-5)))
        self.assertTrue(bool(torch.allclose(
            got_b[1], 2.0 * manual, atol=1e-5)))
        # Partial coarse inputs leave an ordinary fine operator in place.
        partial = tb.OperatorTorch(fine_hopping=fh, fine_sitting=fs)
        self.assertFalse(partial.parity_only)

    def test_legacy_mg_coarse_operator_helpers_torch_reference(self):
        tb = self.tb
        torch = self.torch
        torch.manual_seed(45)
        dtype = torch.complex64
        E, X, Y, Z, T = 2, 2, 2, 2, 2

        def rand(shape):
            return (torch.randn(*shape, dtype=dtype) +
                    1j * torch.randn(*shape, dtype=dtype))

        sit = rand((E, E, X, Y, Z, T))
        hop_nn = rand((2, 4, E, E, X, Y, Z, T))
        hop_diag = rand((2, 2, 6, E, E, X, Y, Z, T))
        src = rand((E, X, Y, Z, T))
        cached = tb._CachedLegacyCoarseOperator(
            hop_nn, hop_diag, sit, comm=None,
            process_grid=(1, 1, 1, 1), local_extents=(X, Y, Z, T))
        ref = tb.apply_stencil_torch(hop_nn, hop_diag, sit, src)
        self.assertTrue(bool(torch.allclose(cached.matvec(src), ref,
                                            atol=1e-5)))
        batch = torch.stack([src, 2.0 * src], dim=0)
        ref_b = tb.apply_stencil_torch(hop_nn, hop_diag, sit, batch)
        self.assertTrue(bool(torch.allclose(
            cached.matvec_batch(batch), ref_b, atol=1e-5)))

        e = 2
        nv = rand((E, e, 1, 2, 1, 2, 1, 2, 2, 2))
        coarse = rand((E, 1, 1, 1, 2))
        lazy = tb._LazyGalerkinOperator(
            lambda x: 2.0 * x, nv, fine_dtype=dtype, fine_device=nv.device)
        fine = tb.prolong_torch(nv, coarse)
        expected = tb.restrict_torch(nv, 2.0 * fine)
        self.assertTrue(bool(torch.allclose(
            lazy.matvec(coarse), expected, atol=2e-5)))
        cbatch = torch.stack([coarse, 3.0 * coarse], dim=0)
        fb = tb.prolong_batch_torch(nv, cbatch)
        expected_b = tb.restrict_batch_torch(nv, 2.0 * fb)
        self.assertTrue(bool(torch.allclose(
            lazy.matvec_batch(cbatch), expected_b, atol=2e-5)))

    def test_linear_operator_adapter_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(34)
        x, y, z, t = 2, 2, 2, 4
        ht = t // 2
        u = torch.empty((3, 3, 4, x, y, z, t), dtype=torch.complex64)
        tb.generate_gauge_field_torch(u, sigma=0.1, seed=5, verbose=False)
        cl = tb.make_clover(u, kappa=0.125, csw=1.0)
        op = tb.OperatorTorch(U=u, clover_term=cl, kappa=0.125,
                              support_parity=True)
        adapter = tb.TorchLinearOperator(op, mode="full")
        self.assertEqual(adapter.geometry.local_shape, (x, y, z, t))
        self.assertEqual(adapter.geometry.dtype, "c64")
        self.assertIsNone(adapter.geometry.parity)
        self.assertEqual(adapter.geometry.local_sites, x * y * z * t)
        self.assertEqual(adapter.residual_scope.name, "FULL")
        src = (torch.randn(4, 3, x, y, z, t, dtype=torch.complex64) +
               1j * torch.randn(4, 3, x, y, z, t, dtype=torch.complex64))
        out = adapter.apply(src)
        self.assertTrue(bool(torch.allclose(out, op.matvec(src))))
        g5 = tb.gamma5_torch(src.device, src.dtype)
        manual = torch.einsum(
            "ab,bcxyzt->acxyzt", g5,
            op.matvec(torch.einsum("ab,bcxyzt->acxyzt", g5, src)))
        self.assertTrue(bool(torch.allclose(
            adapter.apply_adjoint(src), manual, atol=1e-4)))
        diag = adapter.diagonal()
        self.assertEqual(tuple(diag.shape), (12, 12, x, y, z, t))
        op_wilson = tb.OperatorTorch(U=u, clover_term=None, kappa=0.125,
                                     support_parity=True)
        diag_w = tb.TorchLinearOperator(op_wilson, mode="full").diagonal()
        self.assertTrue(bool(torch.allclose(
            diag_w.reshape(12, 12, -1)[:, :, 0],
            torch.eye(12, dtype=diag_w.dtype))))
        schur = tb.TorchLinearOperator(op, mode="schur")
        self.assertEqual(schur.geometry.parity, 1)
        self.assertEqual(schur.geometry.local_sites, x * y * z * ht)
        self.assertEqual(schur.residual_scope.name, "SCHUR")
        par = tb.oooxyzt2poooxyzt_torch(src.reshape(12, x, y, z, t))
        comp = par[1]
        so = schur.apply(comp)
        ref = op.matvec_parity(comp)
        self.assertTrue(bool(torch.allclose(so, ref, atol=1e-4)))
        canon = comp.reshape(4, 3, x, y, z, ht)
        so2 = schur.apply(canon)
        self.assertEqual(tuple(so2.shape), tuple(canon.shape))
        self.assertTrue(bool(torch.allclose(
            so2.reshape(12, x, y, z, ht), ref, atol=1e-4)))
        with self.assertRaises(ValueError):
            schur.apply(comp, parity=0)
        with self.assertRaises(ValueError):
            adapter.apply(src, parity=1)
        with self.assertRaises(NotImplementedError):
            adapter.apply_matpc(src)
        with self.assertRaises(NotImplementedError):
            schur.diagonal()
        cap = adapter.capability_report()
        self.assertEqual(cap.backend, "torch")
        self.assertTrue(cap.parity)
        self.assertTrue(cap.adjoint)
        self.assertEqual(cap.supported_precisions, ("c64", "c128"))
        with self.assertRaises(ValueError):
            tb.TorchLinearOperator(out, mode="full")

    def test_hierarchical_cache_and_h5_torch_reference(self):
        torch = self.torch
        tb = self.tb
        import os
        import tempfile
        try:
            import h5py  # noqa: F401
        except ImportError:
            self.skipTest("h5py unavailable")
        torch.manual_seed(35)
        with tempfile.TemporaryDirectory() as tmp:
            t = (torch.randn(2, 3, dtype=torch.complex64) +
                 1j * torch.randn(2, 3, dtype=torch.complex64))
            path = os.path.join(tmp, "t.h5")
            tb.save_tensor_h5_torch(t, path)
            self.assertTrue(bool(torch.equal(
                tb.load_tensor_h5_torch(path), t)))
            ht = tb.HierarchicalTensorTorch(t, "a", tmp)
            self.assertEqual(ht.memory_tier(), "VRAM")
            self.assertTrue(ht.offload_to_ram())
            self.assertEqual(ht.memory_tier(), "RAM")
            self.assertTrue(bool(torch.equal(
                ht.to_device(torch.device("cpu")), t)))
            self.assertEqual(ht.memory_tier(), "VRAM")
            self.assertTrue(ht.offload_to_disk())
            self.assertEqual(ht.memory_tier(), "DISK")
            self.assertTrue(bool(torch.equal(
                ht.to_device(torch.device("cpu")), t)))
            cache = tb.HierarchicalCacheTorch(tmp)
            h1 = cache.register("x", t)
            cache.register("y", 2.0 * t)
            self.assertEqual(cache.status(),
                             {"x": "VRAM", "y": "VRAM"})
            self.assertTrue(h1.offload_to_disk())
            self.assertTrue(bool(torch.equal(
                cache.get("x", torch.device("cpu")), t)))
            self.assertEqual(cache.status()["x"], "VRAM")
            tb.offload_to_disk_torch(t, path)
            self.assertTrue(bool(torch.equal(
                tb.reload_to_vram_torch(path, "data", torch.device("cpu")),
                t)))
            cpu = tb.offload_to_ram_torch(t)
            self.assertEqual(cpu.device.type, "cpu")
            self.assertTrue(bool(torch.equal(cpu, t)))

    def test_strict_galerkin_links_and_models_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(36)
        e_dof = 2
        x, y, z, t = 2, 2, 2, 2
        links = (torch.randn(2, 4, e_dof, e_dof, x, y, z, t,
                             dtype=torch.complex64) +
                 1j * torch.randn(2, 4, e_dof, e_dof, x, y, z, t,
                                  dtype=torch.complex64))
        onsite = (torch.randn(e_dof, e_dof, x, y, z, t,
                              dtype=torch.complex64) +
                  1j * torch.randn(e_dof, e_dof, x, y, z, t,
                                   dtype=torch.complex64))
        value = (torch.randn(e_dof, x, y, z, t, dtype=torch.complex64) +
                 1j * torch.randn(e_dof, x, y, z, t, dtype=torch.complex64))
        out = tb.apply_strict_links_torch(links, value, onsite)
        ref = torch.einsum("ijxyzt,jxyzt->ixyzt", onsite, value)
        for d in range(4):
            ref = ref + torch.einsum(
                "ijxyzt,jxyzt->ixyzt", links[0, d],
                torch.roll(value, -1, 1 + d))
            back = torch.roll(links[1, d], 1, 2 + d).transpose(0, 1).conj()
            ref = ref + torch.einsum(
                "ijxyzt,jxyzt->ixyzt", back, torch.roll(value, 1, 1 + d))
        self.assertTrue(bool(torch.allclose(out, ref, atol=1e-5)))
        model = tb.strict_galerkin_memory_model_torch(
            coarse_dof=2, fine_dof=12, fine_shape=(4, 4, 4, 4),
            coarse_shape=(2, 2, 2, 2), block_size=(2, 2, 2, 2),
            site_batch_size=4, element_size=16)
        self.assertEqual(model["fine_volume"], 256)
        self.assertEqual(model["coarse_volume"], 16)
        self.assertEqual(model["support_points"], 5)
        self.assertEqual(model["canonical_blocks"], 5)
        self.assertEqual(model["packed_asset_bytes"], 18 * 2 * 2 * 16 * 16)
        self.assertEqual(model["operator_calls"], 4)
        cmodel = tb.strict_galerkin_colored_memory_model_torch(
            coarse_dof=2, fine_dof=12, fine_shape=(4, 4, 4, 4),
            coarse_shape=(2, 2, 2, 2), block_size=(2, 2, 2, 2),
            column_batch_size=2, projection_site_batch_size=4,
            element_size=16)
        self.assertGreaterEqual(cmodel["source_colors"], 1)
        self.assertEqual(cmodel["operator_calls"], 8)
        with self.assertRaises(ValueError):
            tb.apply_strict_links_torch(links[0], value)
        with self.assertRaises(ValueError):
            tb.strict_galerkin_memory_model_torch(
                coarse_dof=2, fine_dof=12, fine_shape=(4, 4, 4, 4),
                coarse_shape=(2, 2, 2, 2), block_size=(2, 2, 2, 2),
                site_batch_size=0, element_size=16)

    def test_strict_galerkin_result_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(37)
        e_dof = 2
        shape = (2, 2, 2, 2)
        x_mat = (torch.randn(e_dof, e_dof, *shape, dtype=torch.complex64) +
                 1j * torch.randn(e_dof, e_dof, *shape,
                                  dtype=torch.complex64))
        x_inv = (torch.linalg.inv(
            x_mat.reshape(e_dof, e_dof, -1).permute(2, 0, 1))
            .permute(1, 2, 0).reshape(e_dof, e_dof, *shape))
        raw = (torch.randn(2, 4, e_dof, e_dof, *shape,
                           dtype=torch.complex64) +
               1j * torch.randn(2, 4, e_dof, e_dof, *shape,
                                dtype=torch.complex64))
        pre = (torch.randn(2, 4, e_dof, e_dof, *shape,
                           dtype=torch.complex64) +
               1j * torch.randn(2, 4, e_dof, e_dof, *shape,
                                dtype=torch.complex64))
        result = tb.StrictGalerkinResultTorch(
            fine_shape=(4, 4, 4, 4), coarse_shape=shape,
            block_size=(2, 2, 2, 2), coarse_spin=2, nvec=1, fine_dof=12,
            raw_links=raw, preconditioned_links=pre,
            onsite_pair=torch.stack([x_mat, x_inv]), blocks=None, stats={})
        self.assertEqual(result.coarse_dof, 2)
        self.assertTrue(bool(torch.equal(result.X, x_mat)))
        self.assertTrue(bool(torch.equal(result.X_inv, x_inv)))
        assets = result.assets()
        self.assertIs(assets["raw_links"], raw)
        self.assertIs(result.assets(include_raw_links=False)["raw_links"],
                      None)
        value = (torch.randn(e_dof, *shape, dtype=torch.complex64) +
                 1j * torch.randn(e_dof, *shape, dtype=torch.complex64))
        self.assertTrue(bool(torch.equal(
            result.apply_raw(value),
            tb.apply_strict_links_torch(raw, value, x_mat))))
        self.assertTrue(bool(torch.equal(
            result.apply_preconditioned_hopping(value),
            tb.apply_strict_links_torch(pre, value))))
        compact = (torch.randn(e_dof, 8, dtype=torch.complex64) +
                   1j * torch.randn(e_dof, 8, dtype=torch.complex64))
        out = result.apply_matpc(compact, 0)
        coords = [(a, b, c, d) for a in range(2) for b in range(2)
                  for c in range(2) for d in range(2)]
        target = [i for i, c in enumerate(coords) if sum(c) % 2 == 0]
        other = [i for i, c in enumerate(coords) if sum(c) % 2 == 1]
        full = torch.zeros(e_dof, *shape, dtype=compact.dtype)
        full.reshape(e_dof, -1)[:, target] = compact
        first = result.apply_preconditioned_hopping(full).reshape(
            e_dof, -1)[:, other]
        full2 = torch.zeros_like(full)
        full2.reshape(e_dof, -1)[:, other] = first
        ref = compact - result.apply_preconditioned_hopping(full2).reshape(
            e_dof, -1)[:, target]
        self.assertTrue(bool(torch.allclose(out, ref)))
        nv = torch.zeros(2, 12, 2, 2, 2, 2, 2, 2, 2, 2)
        payload = result.cache_payload(nv)
        self.assertEqual(payload["schema"]["coarse_dof"], 2)
        self.assertIs(payload["null_vectors"], nv)
        no_raw = tb.StrictGalerkinResultTorch(
            fine_shape=(4, 4, 4, 4), coarse_shape=shape,
            block_size=(2, 2, 2, 2), coarse_spin=2, nvec=1, fine_dof=12,
            raw_links=None, preconditioned_links=pre,
            onsite_pair=torch.stack([x_mat, x_inv]), blocks=None, stats={})
        with self.assertRaises(RuntimeError):
            no_raw.assets()
        with self.assertRaises(RuntimeError):
            no_raw.apply_raw(value)
        odd = tb.StrictGalerkinResultTorch(
            fine_shape=(4, 4, 4, 4), coarse_shape=(3, 2, 2, 2),
            block_size=(2, 2, 2, 2), coarse_spin=2, nvec=1, fine_dof=12,
            raw_links=raw, preconditioned_links=pre,
            onsite_pair=torch.stack([x_mat, x_inv]), blocks=None, stats={})
        with self.assertRaises(ValueError):
            odd.apply_matpc(torch.zeros(2, 12, dtype=compact.dtype))

    def test_build_strict_galerkin_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(38)
        e_dof, fine_dof = 2, 2
        coarse = (2, 2, 2, 2)
        block = (2, 2, 2, 2)
        fine = tuple(c * b for c, b in zip(coarse, block))
        raw = (torch.randn(e_dof, fine_dof, *fine, dtype=torch.complex128) +
               1j * torch.randn(e_dof, fine_dof, *fine,
                                dtype=torch.complex128))
        lonv = tb.local_orthogonalize_torch(raw, coarse)

        class Transfer:
            def __init__(self):
                self.fine_shape = fine
                self.coarse_shape = coarse
                self.block_size = block
                self.coarse_spin = 2
                self.nvec = 1
                self.spin_block_size = 1
                self.coarse_dof = e_dof
                self.fine_dof = fine_dof

            def to_qcu_blocked(self):
                return lonv

        m = (torch.randn(fine_dof, fine_dof, dtype=torch.complex128) +
             1j * torch.randn(fine_dof, fine_dof, dtype=torch.complex128)) / 10.0
        c1 = torch.randn(4, dtype=torch.complex128) * 0.3
        c2 = torch.randn(4, dtype=torch.complex128) * 0.2

        def batch_mv(fb):
            out = torch.einsum("ij,bjxyzt->bixyzt", m, fb)
            for d in range(4):
                out = out + c1[d] * torch.roll(fb, -1, 2 + d)
                out = out + c2[d] * torch.roll(fb, 1, 2 + d)
            return out

        def single_mv(f):
            out = torch.einsum("ij,jxyzt->ixyzt", m, f)
            for d in range(4):
                out = out + c1[d] * torch.roll(f, -1, d + 1)
                out = out + c2[d] * torch.roll(f, 1, d + 1)
            return out

        result = tb.build_strict_galerkin_torch(
            Transfer(), batch_mv, site_batch_size=4, verbose=False)
        self.assertEqual(result.stats["scalar_columns"], 32)
        self.assertGreaterEqual(result.stats["operator_calls"], 1)
        self.assertLess(result.stats["worst_fine_support_leakage"], 1e-8)
        self.assertEqual(tuple(result.X.shape), (e_dof, e_dof) + coarse)
        coarse_vec = (torch.randn(e_dof, *coarse, dtype=torch.complex128) +
                      1j * torch.randn(e_dof, *coarse,
                                       dtype=torch.complex128))
        lhs = result.apply_raw(coarse_vec)
        rhs = tb.restrict_torch(
            lonv, single_mv(tb.prolong_torch(lonv, coarse_vec)))
        rel = float((lhs - rhs).abs().max() / rhs.abs().max())
        self.assertLess(rel, 1e-12)
        compact = (torch.randn(e_dof, 8, dtype=torch.complex128) +
                   1j * torch.randn(e_dof, 8, dtype=torch.complex128))
        self.assertEqual(tuple(result.apply_matpc(compact, 0).shape),
                         tuple(compact.shape))
        with self.assertRaises(MemoryError):
            tb.build_strict_galerkin_torch(
                Transfer(), batch_mv, max_workspace_bytes=1)
        with self.assertRaises(ValueError):
            bad = Transfer()
            bad.fine_shape = (4, 4, 4, 4)
            bad.coarse_shape = (3, 2, 2, 2)
            tb.build_strict_galerkin_torch(bad, batch_mv)

    def test_build_strict_galerkin_colored_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(39)
        e_dof, fine_dof = 2, 2
        coarse = (2, 2, 2, 2)
        block = (2, 2, 2, 2)
        fine = tuple(c * b for c, b in zip(coarse, block))
        raw = (torch.randn(e_dof, fine_dof, *fine, dtype=torch.complex128) +
               1j * torch.randn(e_dof, fine_dof, *fine,
                                dtype=torch.complex128))
        lonv = tb.local_orthogonalize_torch(raw, coarse)

        class Transfer:
            def __init__(self):
                self.fine_shape = fine
                self.coarse_shape = coarse
                self.block_size = block
                self.coarse_spin = 2
                self.nvec = 1
                self.spin_block_size = 1
                self.coarse_dof = e_dof
                self.fine_dof = fine_dof

            def to_qcu_blocked(self):
                return lonv

        m = (torch.randn(fine_dof, fine_dof, dtype=torch.complex128) +
             1j * torch.randn(fine_dof, fine_dof, dtype=torch.complex128)) / 10.0
        c1 = torch.randn(4, dtype=torch.complex128) * 0.3
        c2 = torch.randn(4, dtype=torch.complex128) * 0.2

        def batch_mv(fb):
            out = torch.einsum("ij,bjxyzt->bixyzt", m, fb)
            for d in range(4):
                out = out + c1[d] * torch.roll(fb, -1, 2 + d)
                out = out + c2[d] * torch.roll(fb, 1, 2 + d)
            return out

        site = tb.build_strict_galerkin_torch(
            Transfer(), batch_mv, site_batch_size=4, verbose=False)
        colored = tb.build_strict_galerkin_colored_torch(
            Transfer(), batch_mv, column_batch_size=2,
            projection_site_batch_size=2, verbose=False)
        self.assertEqual(colored.stats["probe_mode"], "colored")
        self.assertEqual(colored.stats["source_colors"], 8)
        self.assertEqual(colored.stats["operator_calls"], 8)
        self.assertEqual(colored.stats["column_batch_size"], 2)
        self.assertEqual(colored.stats["projection_site_batch_size"], 2)
        x = (torch.randn(e_dof, *coarse, dtype=torch.complex128) +
             1j * torch.randn(e_dof, *coarse, dtype=torch.complex128))
        self.assertTrue(bool(torch.allclose(
            colored.apply_raw(x), site.apply_raw(x), atol=1e-10)))
        site_r = tb.build_strict_galerkin_torch(
            Transfer(), batch_mv, retain_blocks=True, verbose=False)
        colored_r = tb.build_strict_galerkin_colored_torch(
            Transfer(), batch_mv, retain_blocks=True, verbose=False)
        for key in site_r.blocks:
            self.assertTrue(bool(torch.allclose(
                site_r.blocks[key], colored_r.blocks[key], atol=1e-10)))
        with self.assertRaises(MemoryError):
            tb.build_strict_galerkin_colored_torch(
                Transfer(), batch_mv, max_workspace_bytes=1)
        with self.assertRaises(ValueError):
            tb.build_strict_galerkin_colored_torch(
                Transfer(), batch_mv, column_batch_size=0)

    def test_krylov_drivers_torch_reference(self):
        torch = self.torch
        tb = self.tb
        torch.manual_seed(40)

        class Op:
            residual_scope = tb.ResidualScope.FULL
            capabilities = {"parity": True, "adjoint": True, "hpd_cg": True,
                            "normal_cg": False, "schur_cg": False,
                            "matpc": False}

            def __init__(self, matrix):
                self.matrix = matrix

            def apply(self, x):
                return self.matrix @ x

        n = 16
        a = (torch.eye(n, dtype=torch.complex128) * 3.0 +
             0.1 * (torch.randn(n, n, dtype=torch.complex128) +
                    1j * torch.randn(n, n, dtype=torch.complex128)))
        b = torch.randn(n, dtype=torch.complex128)
        driver = tb.TorchBiCGStabDriver(
            Op(a), tb.BiCGStabControl(rtol=1e-10, max_iter=200,
                                      require_true_residual=True))
        result = driver.solve_result(b)
        self.assertIs(result.status, tb.SolveStatus.CONVERGED)
        self.assertTrue(result.converged)
        self.assertLess(result.relative_true_residual, 1e-9)
        self.assertGreater(result.krylov_iterations, 0)
        x = driver.solve(b)
        self.assertTrue(bool(torch.allclose(x, result.x)))
        warm = driver.solve_result(b, x0=x)
        self.assertEqual(warm.krylov_iterations, 0)
        self.assertTrue(warm.converged)
        h = torch.randn(n, n, dtype=torch.complex128)
        h = h + h.conj().T
        apos = h @ h.conj().T / n + 2.0 * torch.eye(
            n, dtype=torch.complex128)
        cg = tb.TorchCGDriver(
            Op(apos), tb.CGControl(rtol=1e-10, max_iter=300))
        cg_result = cg.solve_result(b)
        self.assertIs(cg_result.status, tb.SolveStatus.CONVERGED)
        self.assertLess(cg_result.relative_true_residual, 1e-9)
        self.assertEqual(cg_result.diagnostics["operator_kind"], "hpd")

        class NoHPD(Op):
            capabilities = {"parity": False, "hpd_cg": False}

        with self.assertRaises(ValueError):
            tb.TorchCGDriver(NoHPD(apos), tb.CGControl())
        with self.assertRaises(TypeError):
            tb.TorchBiCGStabDriver(Op(a), tb.CGControl())
        with self.assertRaises(ValueError):
            driver.solve_result(b, x0=torch.zeros(
                3, dtype=torch.complex128))
        with self.assertRaises(ValueError):
            tb.SolverControl(rtol=0.0, atol=0.0)
        fg = tb.FGMRESControl(rtol=1e-9, max_iter=100, restart=10)
        self.assertEqual(fg.restart, 10)
        with self.assertRaises(ValueError):
            tb.FGMRESControl(max_iter=10, restart=20)
        mrhs = tb.MRHSControl(block_size=4, convergence_policy="per_rhs",
                              parity_preconditioned=True)
        self.assertEqual(mrhs.block_size, 4)
        self.assertTrue(mrhs.locks_per_rhs)
        self.assertTrue(mrhs.parity_preconditioned)
        with self.assertRaises(ValueError):
            tb.MRHSControl(block_size=0)
        with self.assertRaises(ValueError):
            tb.MRHSControl(convergence_policy="bad")

    def test_tilelang_matul_surface_torch_reference(self):
        tb = self.tb
        torch = self.torch
        self.assertTrue(issubclass(tb.TileLangUnavailable, RuntimeError))
        self.assertIs(tb.Eexyzt_exyzt2Exyzt, tb.Eexyzt_exyzt2Exyzt_torch)
        e = torch.randn(2, 3, 2, 2, 2, 2, dtype=torch.complex64)
        b = torch.randn(3, 2, 2, 2, 2, dtype=torch.complex64)
        full = torch.randn(2, 2, 2, 2, 2, dtype=torch.complex64)
        flat = torch.randn(12, 2, 2, 2, 2, dtype=torch.complex64)
        got = tb.Eexyzt_exyzt2Exyzt(e, b)
        self.assertEqual(tuple(got.shape), (2, 2, 2, 2, 2))
        manual = torch.einsum("Eexyzt,exyzt->Exyzt", e, b)
        self.assertTrue(bool(torch.allclose(got, manual)))
        saved_mod, saved_lang = tb._tilelang_mod, tb._tilelang_language
        try:
            tb._tilelang_mod = None
            tb._tilelang_language = None
            for fn in (tb.matmul_gpu, tb.matmul_cpu):
                with self.assertRaises(tb.TileLangUnavailable):
                    fn(8, 8, 8)
        finally:
            tb._tilelang_mod = saved_mod
            tb._tilelang_language = saved_lang
        if saved_mod is not None and saved_lang is not None:
            # When TileLang is available locally, factories return a PrimFunc
            # (same behavior as upstream pyqcu.torch.tools.matmul_*).
            self.assertIsNotNone(tb.matmul_gpu(4, 4, 4))
            self.assertIsNotNone(tb.matmul_cpu(4, 4, 4))
        del full, flat

    def test_distributed_roll_context_torch_reference(self):
        tb = self.tb
        torch = self.torch
        import threading
        import numpy as np
        self.assertIsNone(tb.current_context())
        self.assertFalse(tb.is_distributed())
        tensor = torch.arange(2 * 4 * 2 * 2 * 2).reshape(
            2, 4, 2, 2, 2).to(torch.complex64)
        self.assertTrue(bool(torch.equal(
            tb.roll(tensor, shifts=1, dims=-4),
            torch.roll(tensor, shifts=1, dims=-4))))
        with tb.distributed_roll() as ctx:
            self.assertFalse(ctx.distributed)
            self.assertEqual(tb.global_shape((2, 2, 2, 2)), (2, 2, 2, 2))
            self.assertEqual(tb.local_coordinate((3, 2, 2, 2),
                                                 (4, 2, 2, 2)), None)
        self.assertIsNone(tb.current_context())

        class FakeWorld:
            def __init__(self, size):
                self.size = size
                self.boxes = [{} for _ in range(size)]
                self.cond = threading.Condition()

            def sendrecv(self, rank, sendbuf, dest, tag, recvbuf, source):
                with self.cond:
                    self.boxes[dest].setdefault(tag, []).append(
                        np.array(sendbuf, copy=True))
                    self.cond.notify_all()
                    while not self.boxes[rank].get(tag):
                        self.cond.wait()
                    arr = self.boxes[rank][tag].pop(0)
                recvbuf[...] = arr

        class FakeComm:
            def __init__(self, world, rank):
                self.world = world
                self.rank = rank

            def Get_size(self):
                return self.world.size

            def Get_rank(self):
                return self.rank

            def Sendrecv(self, sendbuf, dest, sendtag, recvbuf, source,
                         recvtag):
                return self.world.sendrecv(
                    self.rank, sendbuf, dest, sendtag, recvbuf, source)

        world = FakeWorld(2)
        outputs = [None, None]

        def worker(r):
            local = tensor[:, r * 2:(r + 1) * 2].clone()
            with tb.distributed_roll(
                    FakeComm(world, r), process_grid=(2, 1, 1, 1),
                    local_extents=(2, 2, 2, 2)) as ctx:
                self.assertTrue(ctx.distributed)
                self.assertTrue(tb.is_distributed())
                self.assertEqual(tb.global_shape((2, 2, 2, 2)),
                                 (4, 2, 2, 2))
                self.assertEqual(
                    tb.local_coordinate((2 * r, 1, 1, 1), (2, 2, 2, 2)),
                    (0, 1, 1, 1))
                self.assertEqual(
                    tb.local_coordinate((2 * r + 1, 1, 1, 1), (2, 2, 2, 2)),
                    (1, 1, 1, 1))
                outputs[r] = tb.roll(local, shifts=1, dims=-4)

        threads = [threading.Thread(target=worker, args=(r,))
                   for r in (0, 1)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        joined = torch.cat(outputs, dim=1)
        self.assertTrue(bool(torch.equal(
            joined, torch.roll(tensor, shifts=1, dims=-4))))
        self.assertEqual(tb.face_tag(0, "low"), 8448)
        self.assertEqual(tb.face_tag(3, "high"), 8707)

    def test_distributed_hopping_operator_fake_mpi(self):
        tb = self.tb
        torch = self.torch
        import threading
        import numpy as np

        class FakeWorld:
            def __init__(self, size):
                self.size = size
                self.boxes = [{} for _ in range(size)]
                self.cond = threading.Condition()

            def sendrecv(self, rank, sendbuf, dest, tag, recvbuf, source):
                with self.cond:
                    self.boxes[dest].setdefault(tag, []).append(
                        np.array(sendbuf, copy=True))
                    self.cond.notify_all()
                    while not self.boxes[rank].get(tag):
                        self.cond.wait()
                    arr = self.boxes[rank][tag].pop(0)
                recvbuf[...] = arr

        class FakeComm:
            def __init__(self, world, rank):
                self.world = world
                self.rank = rank

            def Get_size(self):
                return self.world.size

            def Get_rank(self):
                return self.rank

            def Sendrecv(self, sendbuf, dest, sendtag, recvbuf, source,
                         recvtag):
                return self.world.sendrecv(
                    self.rank, sendbuf, dest, sendtag, recvbuf, source)

        torch.manual_seed(5)
        X, Y, Z, T = 4, 2, 2, 2
        dtype = torch.complex128
        U = (torch.randn(3, 3, 4, X, Y, Z, T, dtype=dtype) +
             1j * torch.randn(3, 3, 4, X, Y, Z, T, dtype=dtype)) * 0.1
        cl = (torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dtype) +
              1j * torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dtype)) * 0.01
        cl = cl + torch.eye(12, dtype=dtype).reshape(4, 3, 4, 3, 1, 1, 1, 1)
        src = (torch.randn(12, X, Y, Z, T, dtype=dtype) +
               1j * torch.randn(12, X, Y, Z, T, dtype=dtype))
        ref = tb.OperatorTorch(
            U=U, clover_term=cl, kappa=0.125, u_0=1.0,
            support_parity=False).matvec(src)
        outputs = [None, None]
        world = FakeWorld(2)

        def worker(r):
            sl = slice(r * 2, (r + 1) * 2)
            lU = U[..., sl, :, :, :].contiguous()
            lcl = cl[..., sl, :, :, :].contiguous()
            lsrc = src[..., sl, :, :, :].contiguous()
            with tb.distributed_roll(
                    FakeComm(world, r), process_grid=(2, 1, 1, 1),
                    local_extents=(2, 2, 2, 2)):
                outputs[r] = tb.OperatorTorch(
                    U=lU, clover_term=lcl, kappa=0.125, u_0=1.0,
                    support_parity=False).matvec(lsrc)

        threads = [threading.Thread(target=worker, args=(r,))
                   for r in (0, 1)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        got = torch.cat(outputs, dim=1)
        self.assertLess(float((got - ref).abs().max()), 1e-12)

    def test_distributed_compact_parity_operator_fake_mpi(self):
        tb = self.tb
        torch = self.torch
        import threading
        import numpy as np

        class FakeWorld:
            def __init__(self, size):
                self.size = size
                self.boxes = [{} for _ in range(size)]
                self.cond = threading.Condition()

            def sendrecv(self, rank, sendbuf, dest, tag, recvbuf, source):
                with self.cond:
                    self.boxes[dest].setdefault(tag, []).append(
                        np.array(sendbuf, copy=True))
                    self.cond.notify_all()
                    while not self.boxes[rank].get(tag):
                        self.cond.wait()
                    arr = self.boxes[rank][tag].pop(0)
                recvbuf[...] = arr

        class FakeComm:
            def __init__(self, world, rank):
                self.world = world
                self.rank = rank

            def Get_size(self):
                return self.world.size

            def Get_rank(self):
                return self.rank

            def Sendrecv(self, sendbuf, dest, sendtag, recvbuf, source,
                         recvtag):
                return self.world.sendrecv(
                    self.rank, sendbuf, dest, sendtag, recvbuf, source)

        def check(grid, X, Y, Z, T, phase, parity_only, seed):
            torch.manual_seed(seed)
            dtype = torch.complex128
            U = (torch.randn(3, 3, 4, X, Y, Z, T, dtype=dtype) +
                 1j * torch.randn(3, 3, 4, X, Y, Z, T, dtype=dtype)) * 0.1
            cl = (torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dtype) +
                  1j * torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dtype)) * 0.01
            cl = cl + torch.eye(12, dtype=dtype).reshape(
                4, 3, 4, 3, 1, 1, 1, 1)
            ht = T // 2
            src = (torch.randn(12, X, Y, Z, T, dtype=dtype) +
                   1j * torch.randn(12, X, Y, Z, T, dtype=dtype))
            eo = (torch.randn(12, X, Y, Z, ht, dtype=dtype) +
                  1j * torch.randn(12, X, Y, Z, ht, dtype=dtype))
            oo = (torch.randn(12, X, Y, Z, ht, dtype=dtype) +
                  1j * torch.randn(12, X, Y, Z, ht, dtype=dtype))
            refop = tb.OperatorTorch(
                U=U, clover_term=cl, kappa=0.125, u_0=1.0,
                support_parity=True, parity_only=parity_only,
                boundary_phase=phase)
            refs = {
                "full": refop.matvec(src),
                "eo": refop.matvec_eo(oo),
                "oe": refop.matvec_oe(eo),
                "ee": refop.matvec_ee(eo),
                "oo": refop.matvec_oo(oo),
                "par": refop.matvec_parity(oo),
                "give_b": refop.give_b_parity(eo, oo),
                "give_x": refop.give_x_e(eo, oo),
            }
            outs = [None, None]
            world = FakeWorld(2)

            if grid[0] == 2:
                pgrid = (2, 1, 1, 1)
                lex = (X // 2, Y, Z, T)

                def worker(r):
                    sl = slice(r * (X // 2), (r + 1) * (X // 2))
                    lU = U[..., sl, :, :, :].contiguous()
                    lcl = cl[..., sl, :, :, :].contiguous()
                    lsrc = src[..., sl, :, :, :].contiguous()
                    leo = eo[..., sl, :, :, :].contiguous()
                    loo = oo[..., sl, :, :, :].contiguous()
                    with tb.distributed_roll(
                            FakeComm(world, r), process_grid=pgrid,
                            local_extents=lex):
                        self.assertIs(
                            tb.wrap_slice_is_global_torch(0, at_start=True),
                            r == 0)
                        self.assertIs(
                            tb.wrap_slice_is_global_torch(0, at_start=False),
                            r == 1)
                        lop = tb.OperatorTorch(
                            U=lU, clover_term=lcl, kappa=0.125, u_0=1.0,
                            support_parity=True, parity_only=parity_only,
                            boundary_phase=phase)
                        outs[r] = {
                            "full": lop.matvec(lsrc),
                            "eo": lop.matvec_eo(loo),
                            "oe": lop.matvec_oe(leo),
                            "ee": lop.matvec_ee(leo),
                            "oo": lop.matvec_oo(loo),
                            "par": lop.matvec_parity(loo),
                            "give_b": lop.give_b_parity(leo, loo),
                            "give_x": lop.give_x_e(leo, loo),
                        }
                cat_dim = {key: 1 for key in refs}
            else:
                pgrid = (1, 1, 1, 2)
                lex = (X, Y, Z, T // 2)
                hloc = ht // 2

                def worker(r):
                    sl = slice(r * (T // 2), (r + 1) * (T // 2))
                    csl = slice(r * hloc, (r + 1) * hloc)
                    lU = U[..., sl].contiguous()
                    lcl = cl[..., sl].contiguous()
                    lsrc = src[..., sl].contiguous()
                    leo = eo[..., csl].contiguous()
                    loo = oo[..., csl].contiguous()
                    with tb.distributed_roll(
                            FakeComm(world, r), process_grid=pgrid,
                            local_extents=lex):
                        self.assertIs(
                            tb.wrap_slice_is_global_torch(3, at_start=True),
                            r == 0)
                        self.assertIs(
                            tb.wrap_slice_is_global_torch(3, at_start=False),
                            r == 1)
                        lop = tb.OperatorTorch(
                            U=lU, clover_term=lcl, kappa=0.125, u_0=1.0,
                            support_parity=True, parity_only=parity_only,
                            boundary_phase=phase)
                        outs[r] = {
                            "full": lop.matvec(lsrc),
                            "eo": lop.matvec_eo(loo),
                            "oe": lop.matvec_oe(leo),
                            "ee": lop.matvec_ee(leo),
                            "oo": lop.matvec_oo(loo),
                            "par": lop.matvec_parity(loo),
                            "give_b": lop.give_b_parity(leo, loo),
                            "give_x": lop.give_x_e(leo, loo),
                        }
                cat_dim = {key: 4 for key in refs}

            threads = [threading.Thread(target=worker, args=(r,))
                       for r in (0, 1)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            for key, ref in refs.items():
                got = torch.cat([outs[0][key], outs[1][key]],
                                dim=cat_dim[key])
                self.assertLess(float((got - ref).abs().max()), 1e-12,
                                (grid, key))

        check((2, 1, 1, 1), 4, 2, 2, 4, (-1, 1, 1, -1), True, 11)
        check((1, 1, 1, 2), 2, 2, 2, 4, (1, 1, 1, -1), False, 12)

    def test_legacy_multigrid_torch_reference(self):
        tb = self.tb
        torch = self.torch
        torch.manual_seed(46)
        dt = torch.complex64
        X = Y = Z = T = 4
        U = (torch.randn(3, 3, 4, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(3, 3, 4, X, Y, Z, T, dtype=dt)) * 0.1
        cl = (torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dt) +
              1j * torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dt)) * 0.01
        cl = cl + torch.eye(12, dtype=dt).reshape(
            4, 3, 4, 3, 1, 1, 1, 1)
        b = (torch.randn(4, 3, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(4, 3, X, Y, Z, T, dtype=dt))

        def build(**overrides):
            kwargs = dict(
                dtype_list=[dt, dt],
                device_list=[torch.device("cpu"), torch.device("cpu")],
                U=U, clover_term=cl, kappa=0.125, u_0=1.0, min_size=2,
                max_level=2, dof_list=[12, 24], tol=1e-8, max_iter=30,
                num_restart=2, support_parity=False, verbose=False,
                seed=123, outer_solver="bicgstab")
            kwargs.update(overrides)
            return tb.LegacyMultigrid(**kwargs)

        with self.assertRaises(ValueError):
            build(outer_solver="cg")
        with self.assertRaises(FileNotFoundError):
            build(coarse_assets=["/nonexistent/legacy_mg_asset.h5"]).init()

        mg = build()
        self.assertEqual(mg.lat_size_list,
                         [[4, 4, 4, 4], [2, 2, 2, 2]])
        mg.init()
        self.assertTrue(mg._setup_done)
        self.assertEqual(len(mg.op_list), 2)
        self.assertEqual(tuple(mg.lonv_list[0].shape),
                         (24, 12, 2, 2, 2, 2, 2, 2, 2, 2))
        self.assertEqual(tuple(mg.op_list[1].hopping.M_plus_list[0].shape),
                         (24, 24, 2, 2, 2, 2))
        x = mg.solve(b)
        self.assertEqual(tuple(x.shape), (4, 3, X, Y, Z, T))
        self.assertTrue(bool(torch.isfinite(x).all()))
        residual = (b.reshape(12, X, Y, Z, T) -
                    mg.op_list[0].matvec(x.reshape(12, X, Y, Z, T)))
        self.assertLess(float(residual.norm() /
                              b.reshape(12, X, Y, Z, T).norm()), 1e-5)
        self.assertEqual(mg.last_solve_report["outer_solver"], "BiCGStab")
        self.assertTrue(mg.fused_batch_available())
        outs = [torch.zeros_like(b), torch.zeros_like(b)]
        rows = mg.solve_batch(
            [b, b * 0.5], outs, source_indices=[0, 1], batch_index=0,
            tolerance=1e-6)
        self.assertEqual(len(rows), 2)
        for row, out in zip(rows, outs):
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertLess(row["relative_residual"], 1e-5)
            self.assertGreater(row["iterations"], 0)
            self.assertIn("torch_batched", row["residual_source"])
        x_warm = mg.solve(b, x0=x)
        self.assertTrue(bool(torch.isfinite(x_warm).all()))
        mg.b = b.reshape(12, X, Y, Z, T).clone()
        mg.b_list[0] = mg.b.clone()
        mg.convergence_history = []
        x_oracle = mg._cycle_absolute_tolerance_reference(level=0)
        self.assertEqual(tuple(x_oracle.shape), (12, X, Y, Z, T))
        self.assertTrue(bool(torch.isfinite(x_oracle).all()))
        self.assertGreater(len(mg.convergence_history), 0)

        for outer in ("fgmres", "ca-gcr"):
            mg2 = build(outer_solver=outer, max_iter=6, tol=1e-6)
            mg2.init()
            x2 = mg2.solve(b)
            self.assertTrue(bool(torch.isfinite(x2).all()))
            self.assertEqual(mg2.last_solve_report["outer_solver_selection"],
                             outer)

        gcr = build(outer_solver="ca-gcr", max_iter=4)
        gcr.init()
        with self.assertRaises(NotImplementedError):
            tb.solve_batch_tensors_torch(
                gcr, torch.stack([b, b], dim=0))
        gcr.end()

        pmg = build(support_parity=True)
        pmg.init()
        xp = pmg.solve(b)
        self.assertEqual(tuple(xp.shape), (4, 3, X, Y, Z, T))
        self.assertTrue(bool(torch.isfinite(xp).all()))
        self.assertIn("full_relative_residual", pmg.last_solve_report)
        pouts = [torch.zeros_like(b), torch.zeros_like(b)]
        prows = pmg.solve_batch(
            [b, b * 0.25], pouts, source_indices=[0, 1], batch_index=0,
            tolerance=1e-6)
        self.assertEqual(len(prows), 2)
        for row, out in zip(prows, pouts):
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertLess(row["relative_residual"], 1e-5)
        pmg.end()
        self.assertFalse(pmg._setup_done)

        phase_mg = build(
            support_parity=True, boundary_phase=(1, 1, 1, -1),
            max_iter=4, outer_solver="bicgstab")
        phase_mg.init()
        xphase = phase_mg.solve(b)
        self.assertTrue(bool(torch.isfinite(xphase).all()))
        self.assertLess(
            phase_mg.last_solve_report["full_relative_residual"], 1e-5)
        phase_mg.end()

    def test_legacy_multigrid_cached_assets_torch_reference(self):
        tb = self.tb
        torch = self.torch
        import tempfile
        import os
        torch.manual_seed(47)
        dt = torch.complex64
        X, Y, Z, T = 4, 4, 4, 8
        U = (torch.randn(3, 3, 4, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(3, 3, 4, X, Y, Z, T, dtype=dt)) * 0.1
        cl = (torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dt) +
              1j * torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dt)) * 0.01
        cl = cl + torch.eye(12, dtype=dt).reshape(
            4, 3, 4, 3, 1, 1, 1, 1)
        b = (torch.randn(4, 3, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(4, 3, X, Y, Z, T, dtype=dt))
        kwargs = dict(
            dtype_list=[dt, dt],
            device_list=[torch.device("cpu"), torch.device("cpu")],
            U=U, clover_term=cl, kappa=0.125, u_0=1.0, min_size=2,
            max_level=2, dof_list=[12, 4], tol=1e-8, max_iter=8,
            num_restart=2, support_parity=True, verbose=False, seed=123,
            adaptive_correction=False)
        base = tb.LegacyMultigrid(**kwargs)
        base.init()
        lonv = base.lonv_list[0]
        self.assertEqual(tuple(lonv.shape), (4, 12, 2, 2, 2, 2, 2, 2, 2, 2))
        hnn, hdg, sit = tb.build_stencil_torch(
            base.op_list[0].matvec_parity, lonv, 4, 12,
            (X, Y, Z, T // 2), (2, 2, 2, 2), dt, torch.device("cpu"),
            verbose=False)
        asset = {"lonv": lonv, "hnn": hnn, "hdg": hdg, "sit": sit}
        loaded = tb.load_legacy_mg_assets_torch(asset, dtype=dt)
        self.assertEqual(loaded["coarse_shape"], (2, 2, 2, 2))
        with self.assertRaises(ValueError):
            tb.load_legacy_mg_assets_torch({"lonv": lonv})
        with self.assertRaises(ValueError):
            tb.load_legacy_mg_assets_torch(
                {"lonv": lonv, "hnn": hnn[..., :-1], "hdg": hdg,
                 "sit": sit})
        cached = tb.LegacyMultigrid(**kwargs, coarse_assets=[asset])
        cached.init()
        self.assertTrue(cached._use_cached_assets)
        self.assertIsNone(cached.nv_list[0])
        x = cached.solve(b)
        self.assertEqual(tuple(x.shape), (4, 3, X, Y, Z, T))
        self.assertTrue(bool(torch.isfinite(x).all()))
        self.assertLess(
            cached.last_solve_report["full_relative_residual"], 1e-5)
        outs = [torch.zeros_like(b), torch.zeros_like(b)]
        rows = cached.solve_batch(
            [b, 0.5 * b], outs, source_indices=[0, 1], batch_index=0,
            tolerance=1e-6)
        for row, out in zip(rows, outs):
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertLess(row["relative_residual"], 1e-5)
        try:
            import h5py
        except Exception:
            h5py = None
        if h5py is not None:
            path = tempfile.mktemp(suffix=".h5")
            try:
                with h5py.File(path, "w") as handle:
                    for key, value in asset.items():
                        handle.create_dataset(key, data=value.numpy())
                loaded_h5 = tb.load_legacy_mg_assets_torch(
                    path, dtype=dt)
                self.assertEqual(loaded_h5["coarse_shape"], (2, 2, 2, 2))
                self.assertEqual(len(loaded_h5["file_sha256"]), 64)
                self.assertEqual(
                    set(loaded_h5["dataset_sha256"].keys()),
                    {"lonv", "hnn", "hdg", "sit"})
                cached_h5 = tb.LegacyMultigrid(
                    **kwargs, coarse_assets=[path])
                cached_h5.init()
                x2 = cached_h5.solve(b)
                self.assertLess(float((x - x2).abs().max()), 1e-6)
            finally:
                if os.path.exists(path):
                    os.remove(path)

    def test_distributed_reductions_fake_mpi(self):
        tb = self.tb
        torch = self.torch
        import threading
        import numpy as np

        class FakeWorld:
            def __init__(self, size):
                self.size = size
                self.cond = threading.Condition()
                self.calls = [0] * size
                self.groups = {}

            def allreduce(self, rank, sendbuf, recvbuf):
                with self.cond:
                    seq = self.calls[rank]
                    self.calls[rank] += 1
                    slot = self.groups.setdefault(seq, {"bufs": []})
                    slot["bufs"].append(np.array(sendbuf, copy=True))
                    self.cond.notify_all()
                    while len(slot["bufs"]) < self.size:
                        self.cond.wait()
                    result = np.sum(np.stack(slot["bufs"]), axis=0)
                recvbuf[...] = result

        class FakeComm:
            def __init__(self, world, rank):
                self.world = world
                self.rank = rank

            def Get_size(self):
                return self.world.size

            def Get_rank(self):
                return self.rank

            def Allreduce(self, sendbuf, recvbuf, op=None):
                return self.world.allreduce(self.rank, sendbuf, recvbuf)

        torch.manual_seed(48)
        dt = torch.complex128
        X, Y, Z, T = 4, 2, 2, 2
        glob = (torch.randn(12, X, Y, Z, T, dtype=dt) +
                1j * torch.randn(12, X, Y, Z, T, dtype=dt))
        glob2 = (torch.randn(12, X, Y, Z, T, dtype=dt) +
                 1j * torch.randn(12, X, Y, Z, T, dtype=dt))
        batch = torch.stack(
            [torch.randn(12, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(12, X, Y, Z, T, dtype=dt)
             for _ in range(3)], dim=0)
        batch2 = torch.stack(
            [torch.randn(12, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(12, X, Y, Z, T, dtype=dt)
             for _ in range(3)], dim=0)
        ref = {
            "vdot": tb.vdot_torch(glob, glob2),
            "vdot_many": tb.vdot_many_torch(((glob, glob2),
                                             (glob, glob))),
            "norm": tb.norm_torch(glob),
            "norm_many": tb.norm_many_torch((glob, glob2)),
            "batch_vdot": tb.batch_vdot_torch(batch, batch2),
            "batch_norm2": tb.batch_norm2_torch(batch),
            "block_vdot": tb.block_vdot_torch(batch, batch2),
        }
        world = FakeWorld(2)
        outputs = [None, None]

        def worker(r):
            sl = slice(r * (X // 2), (r + 1) * (X // 2))
            lv = glob[:, sl].contiguous()
            lv2 = glob2[:, sl].contiguous()
            lb = batch[:, :, sl].contiguous()
            lb2 = batch2[:, :, sl].contiguous()
            with tb.distributed_roll(
                    FakeComm(world, r), process_grid=(2, 1, 1, 1),
                    local_extents=(X // 2, Y, Z, T)):
                outputs[r] = {
                    "vdot": tb.vdot_torch(lv, lv2),
                    "vdot_many": tb.vdot_many_torch(((lv, lv2),
                                                     (lv, lv))),
                    "norm": tb.norm_torch(lv),
                    "norm_many": tb.norm_many_torch((lv, lv2)),
                    "batch_vdot": tb.batch_vdot_torch(lb, lb2),
                    "batch_norm2": tb.batch_norm2_torch(lb),
                    "block_vdot": tb.block_vdot_torch(lb, lb2),
                }

        threads = [threading.Thread(target=worker, args=(r,))
                   for r in (0, 1)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        for r in (0, 1):
            self.assertLess(
                abs(complex(outputs[r]["vdot"]) - complex(ref["vdot"])),
                1e-12)
            self.assertLess(abs(outputs[r]["norm"] - ref["norm"]), 1e-12)
            for a, b in zip(outputs[r]["vdot_many"], ref["vdot_many"]):
                self.assertLess(abs(complex(a) - complex(b)), 1e-12)
            for a, b in zip(outputs[r]["norm_many"], ref["norm_many"]):
                self.assertLess(abs(a - b), 1e-12)
            self.assertLess(
                float((outputs[r]["batch_vdot"] -
                       ref["batch_vdot"]).abs().max()), 1e-12)
            self.assertLess(
                float((outputs[r]["batch_norm2"] -
                       ref["batch_norm2"]).abs().max()), 1e-12)
            self.assertLess(
                float((outputs[r]["block_vdot"] -
                       ref["block_vdot"]).abs().max()), 1e-12)

    def test_legacy_multigrid_fake_mpi(self):
        tb = self.tb
        torch = self.torch
        import threading
        import numpy as np

        class FakeWorld:
            def __init__(self, size):
                self.size = size
                self.cond = threading.Condition()
                self.boxes = [{} for _ in range(size)]
                self.calls = [0] * size
                self.groups = {}

            def sendrecv(self, rank, sendbuf, dest, tag, recvbuf, source):
                with self.cond:
                    self.boxes[dest].setdefault(tag, []).append(
                        np.array(sendbuf, copy=True))
                    self.cond.notify_all()
                    while not self.boxes[rank].get(tag):
                        self.cond.wait()
                    arr = self.boxes[rank][tag].pop(0)
                recvbuf[...] = arr

            def allreduce(self, rank, sendbuf, recvbuf):
                with self.cond:
                    seq = self.calls[rank]
                    self.calls[rank] += 1
                    slot = self.groups.setdefault(seq, {"bufs": []})
                    slot["bufs"].append(np.array(sendbuf, copy=True))
                    self.cond.notify_all()
                    while len(slot["bufs"]) < self.size:
                        self.cond.wait()
                    result = np.sum(np.stack(slot["bufs"]), axis=0)
                recvbuf[...] = result

        class FakeComm:
            def __init__(self, world, rank):
                self.world = world
                self.rank = rank

            def Get_size(self):
                return self.world.size

            def Get_rank(self):
                return self.rank

            def Sendrecv(self, sendbuf, dest, sendtag, recvbuf, source,
                         recvtag):
                return self.world.sendrecv(
                    self.rank, sendbuf, dest, sendtag, recvbuf, source)

            def Allreduce(self, sendbuf, recvbuf, op=None):
                return self.world.allreduce(self.rank, sendbuf, recvbuf)

        torch.manual_seed(49)
        dt = torch.complex64
        X, Y, Z, T = 8, 4, 4, 4
        lx = X // 2
        U = (torch.randn(3, 3, 4, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(3, 3, 4, X, Y, Z, T, dtype=dt)) * 0.1
        cl = (torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dt) +
              1j * torch.randn(4, 3, 4, 3, X, Y, Z, T, dtype=dt)) * 0.01
        cl = cl + torch.eye(12, dtype=dt).reshape(
            4, 3, 4, 3, 1, 1, 1, 1)
        b = (torch.randn(4, 3, X, Y, Z, T, dtype=dt) +
             1j * torch.randn(4, 3, X, Y, Z, T, dtype=dt))

        def run_cases(support_parity, batched):
            world = FakeWorld(2)
            outs = [None, None]
            failures = []

            def worker(r):
                try:
                    sl = slice(r * lx, (r + 1) * lx)
                    lU = U[..., sl, :, :, :].contiguous()
                    lcl = cl[..., sl, :, :, :].contiguous()
                    lb = b[..., sl, :, :, :].contiguous()
                    with tb.distributed_roll(
                            FakeComm(world, r), process_grid=(2, 1, 1, 1),
                            local_extents=(lx, Y, Z, T)):
                        torch.manual_seed(123)
                        mg = tb.LegacyMultigrid(
                            [dt, dt],
                            [torch.device("cpu"), torch.device("cpu")],
                            lU, lcl, kappa=0.125, u_0=1.0, min_size=2,
                            max_level=2, dof_list=[12, 2], tol=1e-4,
                            max_iter=6, num_restart=2, verbose=False,
                            seed=123, adaptive_correction=False,
                            support_parity=support_parity)
                        mg.init()
                        if batched:
                            o0 = torch.zeros_like(lb)
                            o1 = torch.zeros_like(lb)
                            rows = mg.solve_batch(
                                [lb, 0.5 * lb], [o0, o1],
                                source_indices=[0, 1], batch_index=0,
                                tolerance=1e-4)
                            outs[r] = o0
                            if rows[0]["relative_residual"] >= 1e-3:
                                failures.append(r)
                        else:
                            outs[r] = mg.solve(lb)
                except Exception as exc:  # pragma: no cover
                    failures.append((r, repr(exc)))

            threads = [threading.Thread(target=worker, args=(r,))
                       for r in (0, 1)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=20)
            self.assertFalse(any(th.is_alive() for th in threads))
            self.assertEqual(failures, [])
            xg = torch.cat([outs[0], outs[1]], dim=2)
            self.assertTrue(bool(torch.isfinite(xg).all()))
            op = tb.OperatorTorch(
                U=U, clover_term=cl, kappa=0.125, u_0=1.0,
                support_parity=support_parity)
            res = b.reshape(12, X, Y, Z, T) - op.matvec(
                xg.reshape(12, X, Y, Z, T))
            self.assertLess(
                float(res.norm() / b.reshape(12, X, Y, Z, T).norm()),
                1e-3)

        run_cases(False, False)
        run_cases(True, False)
        run_cases(False, True)
        run_cases(True, True)

    def test_torch_backend_python310_syntax(self):
        import ast
        import pathlib
        source = pathlib.Path(self.tb.__file__).read_text(encoding="utf-8")
        ast.parse(source, filename="torch_backend.py", feature_version=(3, 10))

    def test_torch_upstream_direct_diff_harness(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[2]
        upstream = root / "refer" / "git-rep" / "PyQCU" / "pyqcu" / "torch"
        if not upstream.is_dir():
            self.skipTest("upstream PyQCU torch reference unavailable")
        from pyqsw.testing import torch_upstream_diff as harness
        counts, failures = harness.run_all(include_extra=True,
                                           include_l16=True)
        self.assertEqual(failures, [])
        self.assertGreaterEqual(counts.get("L8", 0), 76)
        self.assertGreaterEqual(counts.get("extra", 0), 20)
        self.assertGreaterEqual(counts.get("L16", 0), 9)

    def test_api_config_mirrors_torch_reference(self):
        tb = self.tb
        coarsen = tb.CoarsenConfig(6, (2, 2, 2, 2), 3)
        self.assertEqual(coarsen.block_size, (2, 2, 2, 2))
        self.assertEqual(coarsen.levels, 3)
        self.assertEqual(tb.MRConfig(4).steps, 4)
        cycle = tb.CycleConfig("w", 1, 3)
        self.assertEqual(cycle.kind, "W")
        self.assertEqual((cycle.pre, cycle.post), (1, 3))
        strict = tb.StrictMultigridConfig(coarsen)
        self.assertEqual(strict.smoother.steps, 2)
        self.assertEqual(strict.cycle.kind, "V")
        self.assertEqual(strict.outer.restart, 20)
        legacy = tb.LegacyMultigridConfig(coarsen)
        self.assertEqual(legacy.outer.restart, 10)
        for bad in (
                lambda: tb.CoarsenConfig(0, (2, 2, 2, 2), 2),
                lambda: tb.CoarsenConfig(1, (2, 2, 2), 2),
                lambda: tb.CoarsenConfig(1, (2, 2, 2, 2), 1),
                lambda: tb.MRConfig(-1),
                lambda: tb.CycleConfig("X"),
                lambda: tb.CycleConfig("V", -1, 0)):
            with self.assertRaises(ValueError):
                bad()


class TestLegacyMgCacheTools(unittest.TestCase):
    def test_global_and_ranked_cache_roundtrip(self):
        import importlib.util
        import pathlib
        import tempfile

        try:
            import h5py  # noqa: F401
        except Exception as exc:  # pragma: no cover - h5py optional locally
            self.skipTest(f"h5py unavailable: {exc}")
        from pyqsw.tools import _legacy_mg_cache as lm

        lattice = (8, 4, 4, 8)
        mg_grid = (2, 2, 2, 2)
        dof = [12, 4]
        identity = {
            "lattice": list(lattice), "dtype": "complex64", "mass": 0.1,
            "csw": 1.0, "dof": dof, "mg_grid": list(mg_grid),
            "nv_iters": 1, "seed": 42, "gauge_sha256": "0" * 64,
        }
        shapes = lm.legacy_mg_cache_shapes(lattice, mg_grid, dof)
        rng = np.random.default_rng(123)
        datasets = {
            name: (rng.standard_normal(shapes[name]) +
                   1j * rng.standard_normal(shapes[name])).astype(np.complex64)
            for name in lm.LEGACY_MG_ASSET_NAMES
        }
        upstream_path = (pathlib.Path(__file__).resolve().parents[2] /
                         "refer" / "git-rep" / "PyQCU" / "pyqcu" /
                         "tools" / "_legacy_mg_cache.py")
        up = None
        if upstream_path.is_file():
            spec = importlib.util.spec_from_file_location(
                "upstream_legacy_mg_cache", upstream_path)
            up = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(up)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "cache.h5"
            manifest = lm.save_legacy_mg_cache(
                root, datasets, identity=identity, setup_method="unit",
                setup_backend="torch")
            self.assertEqual(manifest["status"], "PASS")
            slab = lm.load_legacy_mg_cache_slab(root, np.complex64)
            for name in lm.LEGACY_MG_ASSET_NAMES:
                self.assertEqual(float(np.max(
                    np.abs(slab[name] - datasets[name]))), 0.0)
            self.assertEqual(lm.validate_legacy_mg_cache(
                root, identity).get("status"), "PASS")

            ranked = pathlib.Path(tmp) / "ranked.h5"
            pgrid = (2, 1, 1, 1)
            local = (2, 2, 2, 2)
            local_shapes = lm.legacy_mg_local_shapes(shapes, local)
            records = []
            for rank in range(2):
                starts = (2 * rank, 0, 0, 0)
                local_ds = {}
                for name in lm.LEGACY_MG_ASSET_NAMES:
                    axes = lm.LEGACY_MG_ASSET_COARSE_AXES[name]
                    selection = [slice(None)] * datasets[name].ndim
                    for index, axis in enumerate(axes):
                        selection[axis] = slice(
                            starts[index], starts[index] + local[index])
                    local_ds[name] = np.ascontiguousarray(
                        datasets[name][tuple(selection)])
                records.append(lm.write_legacy_mg_rank_slice(
                    ranked, local_ds, rank=rank,
                    coordinate=(rank, 0, 0, 0), process_grid=pgrid,
                    starts=starts, local_coarse=local,
                    global_shapes=shapes, identity=identity, mode="w"))
            ranked_manifest = lm.build_legacy_mg_ranked_cache_manifest(
                ranked, identity, process_grid=pgrid, ranks=records,
                global_shapes=shapes, local_shapes=local_shapes,
                global_coarse=(4, 2, 2, 2), local_coarse=local,
                setup_method="unit", setup_backend="torch")
            lm.write_legacy_mg_ranked_cache(ranked, ranked_manifest)
            self.assertTrue(lm.is_legacy_mg_ranked_cache(ranked))
            self.assertEqual(lm.read_legacy_mg_ranked_manifest(
                ranked)["status"], "PASS")
            assembled = lm.assemble_legacy_mg_cache(ranked, np.complex64)
            for name in lm.LEGACY_MG_ASSET_NAMES:
                self.assertEqual(float(np.max(
                    np.abs(assembled[name] - datasets[name]))), 0.0)
            slab1 = lm.load_legacy_mg_cache_slab(
                ranked, np.complex64, starts=(2, 0, 0, 0),
                local_shape=local)
            for name in lm.LEGACY_MG_ASSET_NAMES:
                axes = lm.LEGACY_MG_ASSET_COARSE_AXES[name]
                selection = [slice(None)] * datasets[name].ndim
                for index, axis in enumerate(axes):
                    lo = 2 if index == 0 else 0
                    selection[axis] = slice(lo, lo + local[index])
                expected = datasets[name][tuple(selection)]
                self.assertEqual(float(np.max(
                    np.abs(slab1[name] - expected))), 0.0)
            self.assertEqual(lm.validate_legacy_mg_cache(
                ranked, identity, verify_file_sha256=True).get("status"),
                "PASS")
            if up is not None:
                up_asm = up.assemble_legacy_mg_cache(ranked, np.complex64)
                for name in lm.LEGACY_MG_ASSET_NAMES:
                    self.assertEqual(float(np.max(
                        np.abs(assembled[name] - up_asm[name]))), 0.0)



class TestQswMrhsFacadeValidation(unittest.TestCase):
    def _inputs(self, dtype=np.complex128, nsrc=2, shape=(4, 4, 4, 8),
                noncontiguous=False):
        x, y, z, t = shape
        g = np.zeros((3, 3, 4, x, y, z, t), dtype=dtype)
        eye = np.eye(3, dtype=dtype).reshape(3, 3, 1, 1, 1, 1)
        for d in range(4):
            g[:, :, d] = eye
        rng = np.random.default_rng(3)
        srcs = []
        outs = []
        for _ in range(nsrc):
            src = (rng.standard_normal((4, 3, x, y, z, t)) +
                   1j * rng.standard_normal((4, 3, x, y, z, t))).astype(dtype)
            if noncontiguous:
                src = src.transpose(3, 4, 5, 0, 1, 2).transpose(2, 1, 0, 5, 4, 3)
            srcs.append(src)
            outs.append(np.zeros_like(src))
        return outs, g, srcs

    def test_validation_matches_upstream_mrhs_facade(self):
        import pathlib
        import sys
        try:
            import torch
        except Exception:
            self.skipTest("torch unavailable for upstream mrhs comparison")
        root = pathlib.Path(__file__).resolve().parents[2]
        up_root = root / "refer" / "git-rep" / "PyQCU"
        if not (up_root / "pyqcu" / "_mrhs.py").is_file():
            self.skipTest("upstream PyQCU submodule unavailable")
        if str(up_root) not in sys.path:
            sys.path.insert(0, str(up_root))
        from pyqcu._mrhs import MRHS as UpMRHS
        from pyqcu._mrhs import mrhs as up_mrhs
        from pyqsw.qsw.mrhs import MRHS as OurMRHS
        from pyqsw.qsw.mrhs import mrhs as our_mrhs
        self.assertIs(UpMRHS, up_mrhs)
        self.assertIs(OurMRHS, our_mrhs)
        g = torch.zeros((3, 3, 4, 4, 4, 4, 8), dtype=torch.complex128)
        src = torch.zeros((4, 3, 4, 4, 4, 8), dtype=torch.complex128)
        out = torch.zeros_like(src)

        def kwargs():
            return dict(
                local_fermion_out_list_in_SCxyzt=[out],
                local_gauge_in_CCDxyzt=g,
                whole_lat_size=(4, 4, 4, 8),
                grid_size=(1, 1, 1, 1),
                local_fermion_in_list_in_SCxyzt=[src],
                mrhs_batch=1, backend="torch", solver="bicgstab", levels=1)

        shared = kwargs()
        ours = our_mrhs().give(**shared)
        theirs = up_mrhs().give(**shared)
        for attr in ("backend", "solver", "levels", "mrhs_batch",
                     "whole_lat_size", "grid_size"):
            self.assertEqual(getattr(ours, attr), getattr(theirs, attr))
        self.assertIs(ours.local_fermion_in_list_in_SCxyzt,
                      theirs.local_fermion_in_list_in_SCxyzt)
        bad_cases = [
            dict(local_fermion_in_list_in_SCxyzt=None),
            dict(local_fermion_in_list_in_SCxyzt=[]),
            dict(local_fermion_in_list_in_SCxyzt=[src, src]),
            dict(mrhs_batch=True),
            dict(mrhs_batch=0),
            dict(mrhs_batch=2),
            dict(grid_size=(2, 1, 1, 1)),
            dict(local_gauge_in_CCDxyzt=g[:-1]),
            dict(local_fermion_in_list_in_SCxyzt=[src[..., :-1]]),
            dict(local_fermion_in_list_in_SCxyzt=[src.to(torch.complex64)]),
            dict(local_fermion_in_list_in_SCxyzt=[src.transpose(3, 4)]),
            dict(solver="bicgstab", levels=2),
            dict(solver="multigrid", levels=1),
            dict(backend="bogus"),
            dict(boundary_phase=(1, 1, 0, 1)),
        ]
        for override in bad_cases:
            kw = kwargs()
            kw.update(override)
            if kw.get("local_fermion_in_list_in_SCxyzt") is []:
                pass
            with self.subTest(override=override):
                exc_our = None
                exc_up = None
                try:
                    our_mrhs().give(**kw)
                except Exception as exc:
                    exc_our = exc
                try:
                    up_mrhs().give(**kw)
                except Exception as exc:
                    exc_up = exc
                self.assertIsNotNone(exc_our, "pyqsw facade accepted invalid input")
                self.assertIsNotNone(exc_up, "upstream facade accepted invalid input")
                self.assertEqual(type(exc_our), type(exc_up))

    def test_give_validation_and_stage_order(self):
        from pyqsw.qsw.mrhs import MRHS, dirac_mrhs, mrhs
        self.assertIs(MRHS, mrhs)
        self.assertIs(dirac_mrhs, mrhs)
        outs, g, srcs = self._inputs(nsrc=4)
        shape = (4, 4, 4, 8)
        with self.assertRaises(RuntimeError):
            mrhs().init()
        m_empty = mrhs()
        m_empty.end()
        self.assertFalse(m_empty.initialized)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1), backend="qsw")
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs[:-1])
        with self.assertRaises(TypeError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs,
                        mrhs_batch=True)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs, mrhs_batch=0)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs, mrhs_batch=5)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (2, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs,
                        backend="cuda")
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs,
                        solver="bicgstab", levels=2)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs,
                        solver="multigrid", levels=1)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g[:-1], shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs)
        bad_src = [source[..., :-1] for source in srcs]
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=bad_src)
        bad_dtype = [source.astype(np.complex64) for source in srcs]
        with self.assertRaises(TypeError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=bad_dtype)
        nc_outs, _, nc_srcs = self._inputs(nsrc=4, noncontiguous=True)
        with self.assertRaises(ValueError):
            mrhs().give(nc_outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=nc_srcs)
        with self.assertRaises(ValueError):
            mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs,
                        boundary_phase=(1, 1, 0, 1))
        m = mrhs().give(outs, g, shape, (1, 1, 1, 1),
                        local_fermion_in_list_in_SCxyzt=srcs,
                        mrhs_batch=2, solver="bicgstab", levels=1,
                        marker="kept")
        self.assertIs(m.local_fermion_in_list_in_SCxyzt, srcs)
        self.assertIs(m.local_fermion_out_list_in_SCxyzt, outs)
        self.assertIs(m.local_gauge_in_CCDxyzt, g)
        self.assertEqual(m.marker, "kept")
        with self.assertRaises(RuntimeError):
            m.run()
        m.end()
        self.assertIs(m.local_fermion_in_list_in_SCxyzt, srcs)
        self.assertFalse(m.initialized)


class TestQswMrhsFacadeTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except Exception as exc:  # pragma: no cover - torch optional locally
            raise unittest.SkipTest(f"torch unavailable: {exc}")

    def _problem(self, dtype=np.complex128, nsrc=2):
        shape = (4, 4, 4, 8)
        x, y, z, t = shape
        g = np.zeros((3, 3, 4, x, y, z, t), dtype=dtype)
        eye = np.eye(3, dtype=dtype).reshape(3, 3, 1, 1, 1, 1)
        for d in range(4):
            g[:, :, d] = eye
        rng = np.random.default_rng(5)
        srcs = [
            (rng.standard_normal((4, 3, x, y, z, t)) +
             1j * rng.standard_normal((4, 3, x, y, z, t))).astype(dtype)
            for _ in range(nsrc)
        ]
        outs = [np.zeros_like(s) for s in srcs]
        return outs, g, srcs, shape

    def test_torch_backend_levels1_batch_and_reference_semantics(self):
        from pyqsw.qsw.mrhs import MRHS
        outs, g, srcs, shape = self._problem()
        m = MRHS().give(
            outs, g, shape, (1, 1, 1, 1),
            local_fermion_in_list_in_SCxyzt=srcs, mrhs_batch=2,
            backend="torch", solver="bicgstab", levels=1, mass=0.1,
            csw=0.0, atol=1e-2, max_iter=20)
        with self.assertRaises(RuntimeError):
            m.run()
        m.init()
        self.assertTrue(m.initialized)
        result = m.run()
        self.assertIs(result, outs)
        report = m.last_report
        self.assertEqual(report["backend"], "torch")
        self.assertEqual(report["mode"], "mrhs_shared_setup")
        self.assertEqual(report["mrhs_batch"], 2)
        self.assertEqual(report["batch_count"], 1)
        self.assertEqual(report["source_count"], 2)
        self.assertEqual(len(report["sources"]), 2)
        self.assertEqual(
            [row["source_index"] for row in report["sources"]], [0, 1])
        for out in outs:
            self.assertTrue(bool(np.all(np.isfinite(out))))
            self.assertGreater(float(np.linalg.norm(out)), 0.0)
        self.assertGreater(m.last_run_seconds, 0.0)
        # Replace the input/output list attributes between init and end.
        new_srcs = [srcs[0].copy()]
        new_outs = [np.zeros_like(srcs[0])]
        m.local_fermion_in_list_in_SCxyzt = new_srcs
        m.local_fermion_out_list_in_SCxyzt = new_outs
        m.mrhs_batch = 1
        m.run()
        self.assertEqual(m.last_report["mode"], "single_source_fallback")
        self.assertTrue(bool(np.all(np.isfinite(new_outs[0]))))
        m.end()
        self.assertFalse(m.initialized)
        self.assertIs(m.local_fermion_in_list_in_SCxyzt, new_srcs)
        self.assertIs(m.local_fermion_out_list_in_SCxyzt, new_outs)
        with self.assertRaises(RuntimeError):
            m.init()

    def test_torch_backend_mixed_precision_dtype_validation(self):
        from pyqsw.qsw.mrhs import MRHS
        outs, g, srcs, shape = self._problem(dtype=np.complex64, nsrc=1)
        m = MRHS().give(
            outs, g, shape, (1, 1, 1, 1),
            local_fermion_in_list_in_SCxyzt=srcs, mrhs_batch=1,
            backend="torch", solver="bicgstab", levels=1,
            mixed_precision=True)
        with self.assertRaises(ValueError):
            m.init()
        outs2, g2, srcs2, shape2 = self._problem(nsrc=1)
        m2 = MRHS().give(
            outs2, g2, shape2, (1, 1, 1, 1),
            local_fermion_in_list_in_SCxyzt=srcs2, mrhs_batch=1,
            backend="torch", solver="bicgstab", levels=1,
            support_parity=True, mixed_precision=True)
        with self.assertRaises(ValueError):
            m2.init()

    def test_torch_backend_legacy_mg_levels3_tiny(self):
        from pyqsw.qsw.mrhs import MRHS
        outs, g, srcs, shape = self._problem(nsrc=1)
        m = MRHS().give(
            outs, g, shape, (1, 1, 1, 1),
            local_fermion_in_list_in_SCxyzt=srcs, mrhs_batch=1,
            backend="torch", solver="multigrid", levels=3,
            dof=(12, 2, 2), mg_grid=(2, 2, 2, 2), restart=2,
            min_size=2, mass=0.1, csw=0.0, atol=1e-2, max_iter=3)
        m.init()
        self.assertEqual(m._solver.mg.max_level, 3)
        m.run()
        row = m.last_report["sources"][0]
        self.assertIsNotNone(row["relative_residual"])
        self.assertTrue(bool(np.all(np.isfinite(outs[0]))))
        m.end()

    def test_torch_backend_support_parity_levels1(self):
        from pyqsw.qsw.mrhs import MRHS
        outs, g, srcs, shape = self._problem(nsrc=1)
        m = MRHS().give(
            outs, g, shape, (1, 1, 1, 1),
            local_fermion_in_list_in_SCxyzt=srcs, mrhs_batch=1,
            backend="torch", solver="bicgstab", levels=1,
            support_parity=True, mass=0.1, csw=0.0, atol=1e-2,
            max_iter=3, min_size=2, dof=(12, 2))
        m.init()
        self.assertIsNotNone(m._solver.mg)
        m.run()
        row = m.last_report["sources"][0]
        self.assertIsNotNone(row["relative_residual"])
        self.assertTrue(bool(np.all(np.isfinite(outs[0]))))
        m.end()

    def test_torch_backend_legacy_mg_tiny(self):
        from pyqsw.qsw.mrhs import MRHS
        outs, g, srcs, shape = self._problem(nsrc=2)
        m = MRHS().give(
            outs, g, shape, (1, 1, 1, 1),
            local_fermion_in_list_in_SCxyzt=srcs, mrhs_batch=2,
            backend="torch", solver="multigrid", levels=2, dof=(12, 2),
            mg_grid=(2, 2, 2, 2), restart=2, min_size=4, mass=0.1,
            csw=0.0, atol=1e-2, max_iter=5)
        m.init()
        m.run()
        report = m.last_report
        self.assertEqual(report["backend"], "torch")
        self.assertTrue(report["fused_multi_rhs_kernel"])
        self.assertEqual(
            report["batch_kernel_granularity"],
            "batched_torch_operator_krylov")
        for out in outs:
            self.assertTrue(bool(np.all(np.isfinite(out))))
        m.end()

if __name__ == "__main__":
    unittest.main()
