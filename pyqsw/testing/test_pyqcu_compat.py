"""Differential compatibility tests for the PyQCU top-level public API."""
import importlib
import json
import os
import pathlib
import subprocess
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
UP_ROOT = ROOT / "refer" / "git-rep" / "PyQCU"


def _ensure_upstream():
    if not (UP_ROOT / "pyqcu" / "__init__.py").is_file():
        raise unittest.SkipTest("upstream PyQCU submodule unavailable")
    if str(UP_ROOT) not in sys.path:
        sys.path.insert(0, str(UP_ROOT))


class TestPyqcuPublicCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_upstream()
        try:
            import torch  # noqa: F401
        except Exception as exc:
            raise unittest.SkipTest(f"torch unavailable: {exc}")
        import pyqcu
        import pyqsw
        cls.up = pyqcu
        cls.py = pyqsw
        cls.torch = torch

    def test_top_level_and_public_module_surfaces(self):
        modules = [
            "", ".api", ".lattice", ".smear", ".solver", ".tools",
            ".production", ".dslash", ".torch", ".torch.dslash",
            ".torch.smear", ".torch.solver", ".torch.tools",
        ]
        for suffix in modules:
            up_mod = importlib.import_module("pyqcu" + suffix)
            py_mod = importlib.import_module("pyqsw" + suffix)
            up_names = list(getattr(up_mod, "__all__", [])) or [
                n for n in dir(up_mod) if not n.startswith("_")]
            for name in up_names:
                if name.startswith("__"):
                    continue
                try:
                    getattr(py_mod, name)
                except AttributeError as exc:
                    self.fail(f"pyqsw{suffix} missing {name}: {exc}")

    def test_random_l8_torch_facades_match_upstream(self):
        lat = (8, 8, 8, 16)
        torch = self.torch
        g_u = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
        g_p = torch.zeros_like(g_u)
        for mod, out in ((self.up, g_u), (self.py, g_p)):
            f = mod.gauss_gauge().give(
                [out], lat, (1, 1, 1, 1), backend="torch", seed=42,
                sigma=0.12)
            f.init(); f.run(); f.end()
        self.assertEqual(float((g_u - g_p).abs().max()), 0.0)
        o_u = torch.zeros_like(g_u); o_p = torch.zeros_like(g_p)
        for mod, src, out in ((self.up, g_u, o_u), (self.py, g_p, o_p)):
            f = mod.stout_smear().give(
                [out], [src], lat, (1, 1, 1, 1), backend="torch",
                nstep=1, rho=0.125, dir_ignore=4)
            f.init(); f.run(); f.end()
        self.assertLess(float((o_u - o_p).abs().max()), 1e-6)
        rng = np.random.default_rng(7)
        src = torch.tensor(
            (rng.standard_normal((4, 3, *lat)) +
             1j * rng.standard_normal((4, 3, *lat))).astype(np.complex64))
        m_u = torch.zeros_like(src); m_p = torch.zeros_like(src)
        for mod, g, out in ((self.up, g_u, m_u), (self.py, g_p, m_p)):
            f = mod.matvec().give(
                [out], [src], g, lat, (1, 1, 1, 1), backend="torch",
                mass=-0.277, csw=1.160920226,
                boundary_phase=(1, 1, 1, -1))
            f.init(); f.run(); f.end()
        self.assertLess(float((m_u - m_p).abs().max()), 1e-5)

    def test_mrhs_torch_matches_upstream_numerically(self):
        lat = (4, 4, 4, 4)
        torch = self.torch
        g = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
        f = self.py.gauss_gauge().give(
            [g], lat, (1, 1, 1, 1), backend="torch", seed=7, sigma=0.12)
        f.init(); f.run(); f.end()
        rng = np.random.default_rng(7)
        srcs = [torch.tensor(
            (rng.standard_normal((4, 3, *lat)) +
             1j * rng.standard_normal((4, 3, *lat))).astype(np.complex128))
            for _ in range(2)]
        def solve(mod, **kw):
            outs = [torch.zeros_like(s) for s in srcs]
            base = dict(
                local_fermion_in_list_in_SCxyzt=srcs, backend="torch",
                mass=0.1, atol=1e-8, max_iter=200)
            base.update(kw)
            m = mod.mrhs().give(outs, g, lat, (1, 1, 1, 1), **base)
            m.init(); m.run(); report = m.last_report; m.end()
            return outs, report
        for kw in (
            dict(mrhs_batch=1, solver="bicgstab", levels=1),
            dict(mrhs_batch=1, solver="bicgstab", levels=1,
                 mixed_precision=True),
            dict(mrhs_batch=2, solver="bicgstab", levels=1,
                 mixed_precision=True),
            dict(mrhs_batch=2, solver="multigrid", levels=2,
                 dof=(12, 2), mg_grid=(2, 2, 2, 2), restart=2,
                 min_size=4),
        ):
            o_u, r_u = solve(self.up, **kw)
            o_p, r_p = solve(self.py, **kw)
            for a, b in zip(o_u, o_p):
                self.assertEqual(float((a - b).abs().max()), 0.0)
            self.assertEqual(set(r_u), set(r_p))
            self.assertEqual(len(r_u["sources"]), len(r_p["sources"]))
            self.assertEqual(set(r_u["sources"][0]),
                             set(r_p["sources"][0]))
            self.assertEqual(
                [x["iterations"] for x in r_u["sources"]],
                [x["iterations"] for x in r_p["sources"]])

    def test_qsw_legacy_mg_outer_words(self):
        from pyqsw.qsw.mrhs import _qsw_legacy_mg_outer_words as encode
        # Historical SW default (outer='bicgstab', default post=20/pre=2).
        self.assertEqual(encode("bicgstab", "default", None, None), (0, 2))
        self.assertEqual(encode("bicgstab", "mr", 0, 20), (0, 0))
        raw, pre = encode("bicgstab", "mr", 0, 0)
        self.assertEqual((raw >> 16) & 0xff, 1)
        self.assertEqual(raw & 0xffff, 1)
        self.assertEqual(pre, -1)
        # Explicit FGMRES word: FGMRES|MR|(mu_post+1)<<16.
        raw, pre = encode("fgmres", "default", None, None)
        self.assertEqual(raw & 0xffff, 3)
        self.assertEqual((raw >> 16) & 0xff, 21)
        self.assertEqual(pre, -1)
        raw, pre = encode("fgmres", "mr", 4, 6)
        self.assertEqual(raw & 0xffff, 3)
        self.assertEqual((raw >> 16) & 0xff, 7)
        self.assertEqual(pre, 4)
        with self.assertRaises(NotImplementedError):
            encode("ca-gcr", "default", None, None)
        with self.assertRaises(NotImplementedError):
            encode("fgmres", "chebyshev", None, None)
        with self.assertRaises(ValueError):
            encode("fgmres", "mr", 0, 255)
        with self.assertRaises(ValueError):
            encode("fgmres", "mr", -1, 20)

    def test_cli_diagnostics_collect_and_selftest_contract(self):
        from pyqsw.__main__ import _selftest_exit_code, collect
        report = collect()
        self.assertEqual(report["package"], "pyqsw")
        self.assertEqual(report["version"], self.py.__version__)
        self.assertIn("torch", report["dependencies"])
        self.assertIn("qsw", report["backends"])
        self.assertIn("einsum", report["backends"])
        self.assertEqual(_selftest_exit_code({"status": "PASS"}), 0)
        self.assertEqual(_selftest_exit_code({"status": "FAIL"}), 2)
        proc = subprocess.run(
            [sys.executable, "-m", "pyqsw", "--selftest", "--json",
             "--lattice", "4", "4", "4", "4"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["lattice"], [4, 4, 4, 4])
        self.assertEqual(payload["layers"]["torch"]["status"], "PASS")
        self.assertIn(payload["layers"]["qsw"]["status"], ("PASS", "SKIP"))
        # --json preserves the legacy preview keys used by README/tests.
        legacy = subprocess.run(
            [sys.executable, "-m", "pyqsw", "--json"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        legacy_report = json.loads(legacy.stdout)
        self.assertEqual(legacy_report["name"], "pyqsw")
        self.assertEqual(legacy_report["status"], "preview")

    def test_cli_selftest_validation_and_light_collect(self):
        from pyqsw import _selftest
        for bad in ((4, 4, 4, 5), (2, 2, 2, 2)):
            with self.assertRaises(ValueError):
                _selftest.run_all(lattice_shape=bad, include=("torch",))
        with self.assertRaises(ValueError):
            _selftest.run_all(include=())
        with self.assertRaises(ValueError):
            _selftest.run_all(include=("unknown",))
        proc = subprocess.run(
            [sys.executable, "-m", "pyqsw", "--selftest", "--json",
             "--lattice", "4", "4", "4", "5"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "FAIL")
        self.assertIn("positive even", payload["error"])
        code = (
            "import sys; from pyqsw.__main__ import collect; "
            "collect(); print(int('torch' in sys.modules), "
            "int('mpi4py' in sys.modules))"
        )
        light = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True)
        self.assertEqual(light.returncode, 0, light.stderr)
        self.assertEqual(light.stdout.strip(), "0 0")
        env = os.environ.copy()
        env["OMPI_COMM_WORLD_RANK"] = "1"
        env["OMPI_COMM_WORLD_SIZE"] = "2"
        code = (
            "import sys; from pyqsw._selftest import mpi_info; "
            "print(mpi_info()); print(int('mpi4py' in sys.modules))"
        )
        mpi = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env,
            capture_output=True, text=True)
        self.assertEqual(mpi.returncode, 0, mpi.stderr)
        self.assertEqual(mpi.stdout.splitlines(), ["(2, 1)", "0"])

    def test_mrhs_batch_backends_matches_upstream_contract(self):
        """Adapted upstream test_mrhs_batch_backends (torch backend)."""
        import math
        from pyqsw import dslash as dslash_mod
        from pyqsw import lattice as lattice_mod
        torch = self.torch
        lat = (4, 4, 4, 8)
        mass, csw = 0.05, 1.0
        kappa = 1.0 / (2.0 * mass + 8.0)
        gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
        lattice_mod.generate_gauge_field(
            gauge, sigma=0.15, seed=17, verbose=False)
        generator = torch.Generator().manual_seed(18)
        sources = [
            torch.randn((4, 3, *lat), dtype=torch.complex128,
                        generator=generator)
            for _ in range(2)
        ]

        def solve(gauge_in, srcs, mode, batch):
            outputs = [torch.zeros_like(source) for source in srcs]
            kwargs = dict(
                local_fermion_out_list_in_SCxyzt=outputs,
                local_fermion_in_list_in_SCxyzt=srcs,
                local_gauge_in_CCDxyzt=gauge_in,
                whole_lat_size=lat, grid_size=(1, 1, 1, 1),
                qcu_verbose=0, mrhs_verbose=0, mrhs_batch=batch,
                backend="torch", mass=mass, csw=csw, atol=1e-6,
                max_iter=500, min_size=2, mg_grid=(2, 2, 2, 2),
                restart=5, seed=42)
            if mode == "mg":
                kwargs.update(
                    solver="multigrid", levels=2, dof=(12, 12),
                    outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
                    coarse_max_iter=8, coarse_tol_factor=1e5)
            else:
                kwargs.update(
                    solver="bicgstab", levels=1, outer="fgmres")
            solver = self.py.mrhs().give(**kwargs)
            solver.init(); solver.run(); report = solver.last_report
            solutions = [output.clone() for output in outputs]
            solver.end()
            return solutions, report

        def rel_diff(left, right):
            diff = left - right
            den = max(math.sqrt(float(
                (right.real ** 2 + right.imag ** 2).sum())), 1e-300)
            return math.sqrt(float(
                (diff.real ** 2 + diff.imag ** 2).sum())) / den

        for mode in ("standalone", "mg"):
            batched, report = solve(gauge, sources, mode, 2)
            self.assertIs(report["fused_multi_rhs_kernel"], True)
            self.assertIs(report["native_multi_rhs_kernel"], False)
            self.assertEqual(report["mode"], "mrhs_shared_setup")
            self.assertEqual(len(report["sources"]), 2)
            for index, source in enumerate(sources):
                single, _ = solve(gauge, [source], mode, 1)
                solution = batched[index]
                self.assertTrue(bool(torch.isfinite(solution).all()))
                clover = dslash_mod.make_clover(
                    gauge, kappa=kappa, u_0=1.0, csw=csw)
                operator = dslash_mod.operator(
                    U=gauge, clover_term=clover, kappa=kappa, u_0=1.0,
                    boundary_phase=(1, 1, 1, 1), verbose=False)
                residual = operator.matvec(solution) - source
                den = max(math.sqrt(float(
                    (source.real ** 2 + source.imag ** 2).sum())), 1e-300)
                relative = math.sqrt(float(
                    (residual.real ** 2 + residual.imag ** 2).sum())) / den
                self.assertLessEqual(relative, 5e-6)
                diff = rel_diff(solution, single[0])
                self.assertLessEqual(diff, 2e-4 if mode == "mg" else 2e-5)
                row = report["sources"][index]
                self.assertIs(row["converged"], True)
                self.assertLessEqual(row["relative_residual"], 1e-6)

    def test_production_helpers_match_upstream(self):
        lat = (4, 4, 4, 4)
        rng = np.random.default_rng(11)
        g = (rng.standard_normal((3, 3, 4, 4, 4, 4, 4)) +
             1j * rng.standard_normal((3, 3, 4, 4, 4, 4, 4))).astype(
                 np.complex128)
        cases = [
            ("get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC",
             (np.transpose(g, (4, 5, 6, 3, 2, 0, 1)),)),
            ("get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt",
             (g,)),
            ("get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color",
             (lat, (0, 0, 0, 0))),
            ("get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color",
             (lat, 0)),
            ("get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype",
             (lat, 7)),
            ("get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t",
             (g, 0)),
        ]
        for name, args in cases:
            a = getattr(self.up, name)(*args)
            b = getattr(self.py, name)(*args)
            if hasattr(a, "detach"):
                a = a.detach().cpu().numpy()
            if hasattr(b, "detach"):
                b = b.detach().cpu().numpy()
            self.assertEqual(float(np.max(np.abs(
                np.asarray(a) - np.asarray(b)))), 0.0, name)


if __name__ == "__main__":
    unittest.main()
