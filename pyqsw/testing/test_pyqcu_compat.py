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
        legacy_mg = dict(
            outer="bicgstab", smoother="default", mu_pre=None, mu_post=None)
        for kw in (
            dict(mrhs_batch=1, solver="bicgstab", levels=1, **legacy_mg),
            dict(mrhs_batch=1, solver="bicgstab", levels=1,
                 mixed_precision=True, **legacy_mg),
            dict(mrhs_batch=2, solver="bicgstab", levels=1,
                 mixed_precision=True, **legacy_mg),
            dict(mrhs_batch=2, solver="multigrid", levels=2,
                 dof=(12, 2), mg_grid=(2, 2, 2, 2), restart=2,
                 min_size=4, outer="fgmres", smoother="mr", mu_pre=0,
                 mu_post=20, nv_tol=0.1, coarse_max_iter=8,
                 coarse_tol=1e-16, coarse_tol_factor=1e9),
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

    def test_mrhs_default_mg_preset_both_facades(self):
        torch = self.torch
        lat = (4, 4, 4, 8)
        g = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
        src = torch.zeros((4, 3, *lat), dtype=torch.complex128)
        out = torch.zeros_like(src)
        from pyqsw import mrhs as top_mrhs
        from pyqsw.qsw.mrhs import mrhs as qsw_mrhs
        for mod_cls in (top_mrhs, qsw_mrhs):
            obj = mod_cls().give(
                [out], g, lat, (1, 1, 1, 1),
                local_fermion_in_list_in_SCxyzt=[src], mrhs_batch=1,
                backend="torch", solver="bicgstab", levels=1,
                mixed_precision=True)
            self.assertEqual(obj.solver, "bicgstab")
            self.assertEqual(obj.outer, "fgmres")
            self.assertEqual(obj.smoother, "mr")
            self.assertEqual(obj.mu_pre, 1)
            self.assertEqual(obj.mu_post, 28)
            self.assertEqual(obj.nv_tol, 0.1)
            self.assertEqual(obj.restart, 20)
            self.assertEqual(obj.coarse_max_iter, 8)
            self.assertEqual(obj.coarse_tol, 1e-16)
            self.assertEqual(obj.coarse_tol_factor, 1e9)
            self.assertEqual(obj.min_size, 4)
            obj.end()
        obj = qsw_mrhs().give(
            [out], g, lat, (1, 1, 1, 1),
            local_fermion_in_list_in_SCxyzt=[src], mrhs_batch=1,
            backend="torch")
        self.assertEqual(obj.solver, "multigrid")
        self.assertEqual(obj.levels, 2)
        self.assertEqual(tuple(obj.dof), (12, 4))
        self.assertEqual(tuple(obj.mg_grid), (4, 4, 4, 4))
        self.assertEqual(obj.nv_iters, 3)
        self.assertEqual(obj.nv_tol, 0.1)
        self.assertEqual(obj.restart, 20)
        self.assertEqual(obj.outer, "fgmres")
        self.assertEqual(obj.smoother, "mr")
        self.assertEqual(obj.mu_pre, 1)
        self.assertEqual(obj.mu_post, 28)
        obj.end()

    def test_mpi_compat_sw_fallback_allreduce_is_collective(self):
        env = os.environ.copy()
        env["PYQSW_USE_MPI4PY"] = "0"
        for name in ("RMS_RANK", "SJOB_STASK_NUM", "OMPI_COMM_WORLD_RANK",
                     "OMPI_COMM_WORLD_SIZE", "PMI_RANK", "PMI_SIZE",
                     "SLURM_PROCID", "SLURM_NTASKS"):
            env.pop(name, None)
        code = """
import os, tempfile, threading
from pyqsw._mpi_compat import MPI
Comm = type(MPI.COMM_WORLD)
os.environ["QSW_FAKE_MPI_DIR"] = tempfile.mkdtemp(prefix="pyqsw-ar-")
barrier = threading.Barrier(2, timeout=2.0)
out = [None, None]
def worker(rank):
    c = Comm()
    c.Get_rank = lambda: rank
    c.Get_size = lambda: 2
    c._barrier = lambda: barrier.wait()
    out[rank] = c.allreduce(float(rank + 1), op=MPI.MAX)
threads = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
for t in threads: t.start()
for t in threads: t.join(timeout=5.0)
assert not any(t.is_alive() for t in threads)
print(out[0], out[1])
"""
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip().split(), ["2.0", "2.0"])

    def test_mrhs_tune_solver_sw_encoding_and_cache_contract(self):
        import tempfile
        from pyqsw.qsw import define
        from pyqsw.qsw.mrhs import (
            mrhs, _QswLegacyMgAdapter, _qsw_legacy_mg_outer_words)
        m = mrhs()
        m._initialized = True
        m.solver = "multigrid"
        m.backend = "qsw"
        m.smoother = "mr"
        m.outer = "fgmres"
        m.mu_pre = 1
        m.mu_post = 28
        m.ca_gcr_block_dim = 4
        m.mass = 0.1
        m.csw = 1.0
        m.levels = 2
        m.dof = (12, 4)
        m.mg_grid = (4, 4, 4, 4)
        m.nv_iters = 3
        m.atol = 1e-4
        m.acceptance_atol = 1e-4
        m.whole_lat_size = (8, 8, 8, 16)
        m.grid_size = (1, 1, 1, 1)
        m.dtype = "complex128"
        adapter = object.__new__(_QswLegacyMgAdapter)
        adapter.p_solver = np.zeros(58, dtype=np.int32)
        adapter.rank = 0
        adapter.size = 1
        sequence = []

        def fake_solve_batch(sources, *, source_indices, batch_index,
                             tolerance):
            sequence.append((
                int(adapter.p_solver[define._MG_USE_OUTER_MODE_]),
                int(adapter.p_solver[define._MG_MU_PRE_])))
            return [{"iterations": 5, "relative_residual": 1e-5,
                     "preconditioner_gate_events": 0}]

        adapter.solve_batch = fake_solve_batch
        m._solver = adapter
        src = np.zeros((4, 3, 8, 8, 8, 16), dtype=np.complex128)
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "tune.json")
            result = m.tune_solver(
                src, repeat=1, budget=120.0, cache=cache, use_cache=False)
            self.assertTrue(result["searched"])
            self.assertFalse(result["cached"])
            self.assertEqual(len(result["samples"]), 12)
            self.assertEqual(result["samples"][0]["label"],
                             "fgmres-mu28-pre1")
            self.assertEqual(
                sequence[0],
                _qsw_legacy_mg_outer_words("fgmres", "mr", 1, 28))
            self.assertEqual(
                sequence[-1],
                _qsw_legacy_mg_outer_words("bicgstab", "mr", 0, 0))
            self.assertTrue(os.path.isfile(cache))
            self.assertEqual(
                json.load(open(cache, encoding="utf-8"))["schema"],
                "pyqsw.tune.v1")
            self.assertTrue(
                os.path.isfile(os.path.join(tmp, "pyqsw.solver.profile.csv")))
            self.assertTrue(
                os.path.isfile(os.path.join(tmp, "pyqsw.solver.record.csv")))
            before = len(sequence)
            cached = m.tune_solver(
                src, repeat=1, budget=120.0, cache=cache, use_cache=True)
            self.assertTrue(cached["cached"])
            self.assertEqual(len(sequence), before)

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
        # CA-GCR outer and Chebyshev smoother encodings (G2.2).
        raw, pre = encode("ca-gcr", "default", None, None)
        self.assertEqual(raw & 0xffff, 10)
        self.assertEqual((raw >> 16) & 0xff, 21)
        self.assertEqual(pre, -1)
        raw, pre = encode("fgmres", "chebyshev", None, None)
        self.assertEqual(raw & 0xffff, 5)
        self.assertEqual((raw >> 16) & 0xff, 21)
        self.assertEqual(pre, -1)
        raw, pre = encode("ca-gcr", "chebyshev", 4, 6,
                          ca_gcr_block_dim=2)
        self.assertEqual(raw & 0xffff, 12)
        self.assertEqual((raw >> 16) & 0xff, 7)
        self.assertEqual((raw >> 24) & 0xff, 2)
        self.assertEqual(pre, 4)
        raw, pre = encode("bicgstab", "chebyshev", 0, 4)
        self.assertEqual(raw & 0xffff, 5)
        self.assertEqual((raw >> 16) & 0xff, 5)
        self.assertEqual(pre, -1)
        with self.assertRaises(NotImplementedError):
            encode("chebyshev", "mr", None, None)
        with self.assertRaises(NotImplementedError):
            encode("fgmres", "unknown", None, None)
        with self.assertRaises(ValueError):
            encode("fgmres", "mr", 0, 255)
        with self.assertRaises(ValueError):
            encode("fgmres", "mr", -1, 20)
        with self.assertRaises(ValueError):
            encode("ca-gcr", "mr", 0, 20, ca_gcr_block_dim=17)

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

    def test_mpi_compat_sw_fallback_without_mpi4py(self):
        env = os.environ.copy()
        for name in ("RMS_RANK", "SJOB_STASK_NUM", "OMPI_COMM_WORLD_RANK",
                     "OMPI_COMM_WORLD_SIZE", "PMI_RANK", "PMI_SIZE",
                     "SLURM_PROCID", "SLURM_NTASKS"):
            env.pop(name, None)
        env["PYQSW_USE_MPI4PY"] = "0"
        code = (
            "import sys; from pyqsw._mpi_compat import MPI; "
            "print(int('mpi4py' in sys.modules), "
            "MPI.COMM_WORLD.Get_size(), MPI.COMM_WORLD.Get_rank())"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env,
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "0 1 0")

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
        for index in (0, 1, 2, 4, 8, 15):
            a = self.up.get_gamma_matrix_in_SS_from_gamma_index(index)
            b = self.py.get_gamma_matrix_in_SS_from_gamma_index(index)
            self.assertEqual(float(np.max(np.abs(a - b))), 0.0,
                             f"gamma[{index}]")

    def test_torch_namespace_and_operator_contract(self):
        import pyqsw.dslash as compat_dslash
        import pyqsw.smear as compat_smear
        import pyqsw.solver as compat_solver
        import pyqsw.tools as compat_tools
        from pyqsw.qsw import torch_backend
        from pyqsw.torch import dslash as torch_dslash
        from pyqsw.torch import smear as torch_smear
        from pyqsw.torch import solver as torch_solver
        from pyqsw.torch import tools as torch_tools
        from pyqsw.api import ResidualScope
        from pyqsw.solver.multigrid import Multigrid
        from pyqsw.torch.solver import _legacy_multigrid as legacy
        from pyqsw.torch.solver import _gmres
        self.assertIs(compat_dslash.operator, torch_dslash.operator)
        self.assertIs(compat_smear.stout_smear, torch_smear.stout_smear)
        self.assertIs(compat_solver.bistabcg, torch_solver.bistabcg)
        self.assertIs(compat_tools.norm, torch_tools.norm)
        self.assertIs(compat_tools.vdot, torch_tools.vdot)
        self.assertIs(torch_dslash.TorchLinearOperator,
                      torch_backend.TorchLinearOperator)
        self.assertIs(_gmres.fgmres, torch_solver.fgmres)
        self.assertIs(legacy.LegacyMultigrid,
                      torch_solver.LegacyMultigrid)
        self.assertIsNone(legacy.qcu._module)
        self.assertIsNone(legacy.define._module)
        self.assertIsInstance(Multigrid, type)
        torch = self.torch
        gauge = torch.zeros((3, 3, 4, 2, 2, 2, 2),
                            dtype=torch.complex64)
        for color in range(3):
            gauge[color, color] = 1.0
        fine = torch_dslash.operator(
            U=gauge, kappa=torch.tensor([0.12]), verbose=False)
        adapter = torch_dslash.TorchLinearOperator(fine)
        self.assertIs(adapter.residual_scope, ResidualScope.FULL)
        self.assertIs(type(adapter).__module__, torch_backend.__name__)

        class ProbeLegacy(torch_solver.LegacyMultigrid):
            def __init__(self):
                self.calls = []

            def init(self):
                self.calls.append("init")
                return self

            def end(self):
                self.calls.append("end")

        with ProbeLegacy() as probe:
            self.assertIsInstance(probe, torch_solver.LegacyMultigrid)
        self.assertEqual(probe.calls, ["init", "end"])

    def test_torch_krylov_driver_collective_counts(self):
        from pyqsw.api import BiCGStabControl, ResidualScope
        from pyqsw.torch.solver import TorchBiCGStabDriver
        from pyqsw.torch.tools import _mpi_roll

        class DiagonalOperator:
            residual_scope = ResidualScope.FULL
            capabilities = {"python_krylov": True}

            def apply(self, value):
                return value * self.torch.arange(
                    2, 5, dtype=value.real.dtype,
                    device=value.device).reshape(3, 1)

        class CountingComm:
            def __init__(self):
                self.allreduce_calls = 0

            def Get_size(self):
                return 2

            def Get_rank(self):
                return 0

            def Allreduce(self, sendbuf, recvbuf, op=None):
                self.allreduce_calls += 1
                np.copyto(recvbuf, sendbuf)

        def count(disabled):
            old = os.environ.get("PYQCU_TORCH_BATCH_REDUCTIONS")
            comm = CountingComm()
            try:
                os.environ["PYQCU_TORCH_BATCH_REDUCTIONS"] = (
                    "0" if disabled else "1")
                with _mpi_roll.distributed_roll(
                        comm, (2, 1, 1, 1), local_extents=(2, 2, 2, 2)):
                    operator = DiagonalOperator()
                    operator.torch = self.torch
                    TorchBiCGStabDriver(
                        operator,
                        BiCGStabControl(rtol=1.0e-14, max_iter=1),
                    ).solve_result(
                        self.torch.ones((3, 2), dtype=self.torch.complex128))
            finally:
                if old is None:
                    os.environ.pop("PYQCU_TORCH_BATCH_REDUCTIONS", None)
                else:
                    os.environ["PYQCU_TORCH_BATCH_REDUCTIONS"] = old
            return comm.allreduce_calls

        self.assertEqual(count(disabled=False), 6)
        self.assertEqual(count(disabled=True), 10)

    def test_mrhs_torch_lifecycle_with_fake_multigrid(self):
        from unittest import mock
        from pyqsw import _mrhs
        import pyqsw.torch.solver as torch_solver
        torch = self.torch
        lat = (4, 4, 4, 4)

        class FakeLegacyMultigrid:
            instances = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.init_called = 0
                self.close_called = 0
                self.solved = []
                self.last_solve_report = {
                    "iterations": 7, "vcycles": 1,
                    "full_relative_residual": 2.0e-9,
                }
                type(self).instances.append(self)

            def init(self):
                self.init_called += 1
                return self

            def solve(self, source):
                self.solved.append(id(source))
                return source * 2

            def close(self):
                self.close_called += 1

        FakeLegacyMultigrid.instances = []
        saved_env = os.environ.get("PYQCU_PROCESS_GRID")
        os.environ["PYQCU_PROCESS_GRID"] = "1,1,1,1"
        try:
            with mock.patch.object(torch_solver, "LegacyMultigrid",
                                   FakeLegacyMultigrid):
                gauge = torch.zeros((3, 3, 4, *lat),
                                    dtype=torch.complex128)
                inputs = [torch.ones((4, 3, *lat),
                                     dtype=torch.complex128)
                          for _ in range(2)]
                outputs = [torch.zeros_like(value) for value in inputs]
                solver_obj = _mrhs.mrhs()
                with self.assertRaises(ValueError):
                    solver_obj.give(
                        local_fermion_out_list_in_SCxyzt=outputs,
                        local_fermion_in_list_in_SCxyzt=inputs,
                        local_gauge_in_CCDxyzt=gauge,
                        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
                        mrhs_batch=3)
                returned = solver_obj.give(
                    local_fermion_out_list_in_SCxyzt=outputs,
                    local_fermion_in_list_in_SCxyzt=inputs,
                    local_gauge_in_CCDxyzt=gauge,
                    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
                    qcu_verbose=0, mrhs_verbose=0, mrhs_batch=2,
                    backend="torch", mass=0.05, csw=1.0, atol=1e-6,
                    max_iter=5, levels=1)
                self.assertIs(returned, solver_obj)
                self.assertIs(solver_obj.local_fermion_in_list_in_SCxyzt,
                              inputs)
                solver_obj.init()
                fake = FakeLegacyMultigrid.instances[-1]
                self.assertEqual(fake.init_called, 1)
                self.assertIs(fake.kwargs["U"], gauge)
                self.assertAlmostEqual(
                    fake.kwargs["kappa"], 1.0 / (2 * 0.05 + 8.0))
                self.assertIs(solver_obj.run(), outputs)
                self.assertEqual(fake.solved,
                                 [id(inputs[0]), id(inputs[1])])
                self.assertTrue(torch.equal(outputs[0], inputs[0] * 2))
                self.assertEqual(solver_obj.last_report["mode"],
                                 "mrhs_shared_setup")
                self.assertEqual(solver_obj.last_report["batch_count"], 1)
                # A non-divisor batch keeps the shorter tail group.
                tail_inputs = [
                    torch.full((4, 3, *lat), float(i + 1),
                               dtype=torch.complex128)
                    for i in range(5)
                ]
                tail_outputs = [torch.zeros_like(v) for v in tail_inputs]
                solver_obj.local_fermion_in_list_in_SCxyzt = tail_inputs
                solver_obj.local_fermion_out_list_in_SCxyzt = tail_outputs
                solver_obj.mrhs_batch = 3
                solver_obj.run()
                self.assertEqual(solver_obj.last_report["batch_sizes"],
                                 [3, 2])
                for source, output in zip(tail_inputs, tail_outputs):
                    self.assertTrue(torch.equal(output, source * 2))
                os.environ["PYQCU_PROCESS_GRID"] = "1,1,2,1"
                with self.assertRaises(RuntimeError):
                    solver_obj.run()
                os.environ["PYQCU_PROCESS_GRID"] = "1,1,1,1"
                solver_obj.end()
                self.assertEqual(fake.close_called, 1)
                self.assertFalse(solver_obj.initialized)
        finally:
            if saved_env is None:
                os.environ.pop("PYQCU_PROCESS_GRID", None)
            else:
                os.environ["PYQCU_PROCESS_GRID"] = saved_env

    def test_private_module_paths_and_fail_closed_strict_contract(self):
        private_modules = (
            "pyqsw.torch.solver._bistabcg",
            "pyqsw.torch.solver._ca_gcr",
            "pyqsw.torch.solver._cacg",
            "pyqsw.torch.solver._gmres",
            "pyqsw.torch.solver._krylov_drivers",
            "pyqsw.torch.solver._lanczos",
            "pyqsw.torch.solver._laplacian_eigen",
            "pyqsw.torch.solver._laplacian_eigen_mpi",
            "pyqsw.torch.solver._legacy_batch",
            "pyqsw.torch.solver._legacy_multigrid",
            "pyqsw.torch.solver._mixed_bistabcg",
            "pyqsw.torch.solver._mixed_mg",
            "pyqsw.torch.solver._mr",
            "pyqsw.torch.solver._multishift_cg",
            "pyqsw.torch.solver._two_stage",
            "pyqsw.torch.dslash._adapter",
            "pyqsw.torch.dslash._clover",
            "pyqsw.torch.dslash._operator",
            "pyqsw.torch.dslash._wilson",
        )
        for name in private_modules:
            importlib.import_module(name)

        import pyqsw.torch.solver as solver
        import pyqsw.torch.dslash as dslash
        from pyqsw.torch.solver import (
            _bistabcg, _ca_gcr, _cacg, _krylov_drivers, _lanczos,
            _mixed_bistabcg, _mixed_mg, _mr, _multishift_cg, _two_stage,
        )
        from pyqsw.torch.dslash import _adapter, _clover, _operator, _wilson
        self.assertIs(_bistabcg.bistabcg, solver.bistabcg)
        self.assertIs(_bistabcg.bistabcg_history, solver.bistabcg_history)
        self.assertIs(_ca_gcr.ca_gcr, solver.ca_gcr)
        self.assertIs(_cacg.cacg, solver.cacg)
        self.assertIs(_krylov_drivers.TorchBiCGStabDriver,
                      solver.TorchBiCGStabDriver)
        self.assertIs(_krylov_drivers.TorchCGDriver, solver.TorchCGDriver)
        self.assertIs(_lanczos.tr_lanczos, solver.tr_lanczos)
        self.assertIs(_mixed_bistabcg.mixed_bistabcg, solver.mixed_bistabcg)
        self.assertIs(_mixed_mg.MixedPrecisionVCycle,
                      solver.MixedPrecisionVCycle)
        self.assertIs(_mixed_mg.LegacyCyclePreconditioner,
                      solver.LegacyCyclePreconditioner)
        self.assertIs(_mr.mr, solver.mr)
        self.assertIs(_multishift_cg.multishift_cg, solver.multishift_cg)
        self.assertIs(_two_stage.solve_two_stage, solver.solve_two_stage)
        self.assertIs(_wilson.give_wilson, dslash.give_wilson)
        self.assertIs(_clover.make_clover, dslash.make_clover)
        self.assertIs(_operator.operator, dslash.operator)
        self.assertIs(_adapter.TorchLinearOperator, dslash.TorchLinearOperator)

        # Single-rank domain-decomposed Laplacian helper must agree with the
        # direct reference matvec and converge on the analytic lowest mode.
        from pyqsw.torch.solver import _laplacian_eigen_mpi as lap_mpi
        torch = self.torch
        lat = (4, 4, 4)
        eye = torch.eye(3, dtype=torch.complex128)
        gauge = torch.zeros((3, 3, 3, *lat), dtype=torch.complex128)
        for direction in range(3):
            gauge[:, :, direction] = eye[..., None, None, None]
        evals, vectors, info = lap_mpi.laplacian_eigenpairs_mpi(
            backend="torch", gauge=gauge, lattice=lat, grid=(1, 1, 1, 1),
            n_conv=1, ncv=24, tol=1e-8, atol=1e-8,
            dtype=torch.complex128, seed=7, verbose=False)
        self.assertEqual(len(evals), 1)
        self.assertEqual(len(vectors), 1)
        self.assertIn("true_residuals", info)
        self.assertLess(abs(evals[0]), 1e-8)
        self.assertLess(info["true_residuals"][0], 1e-8)

        # Strict-MG modules stay importable for upstream private paths but
        # fail closed at construction/build time (explicit N/A).
        from pyqsw.torch.solver import _multigrid_core
        from pyqsw.torch.tools import _strict_galerkin
        with self.assertRaises(NotImplementedError):
            _multigrid_core.StrictTransfer()
        with self.assertRaises(NotImplementedError):
            _multigrid_core._FineOperator()
        with self.assertRaises(NotImplementedError):
            _strict_galerkin.build_strict_galerkin()
        with self.assertRaises(NotImplementedError):
            _strict_galerkin.build_strict_galerkin_colored()

    def test_legacy_multigrid_upstream_private_hooks(self):
        from unittest import mock
        from pyqsw.torch.solver import LegacyMultigrid
        from pyqsw.torch.solver import _legacy_multigrid as legacy
        torch = self.torch
        shape = (4, 4, 4, 4)
        gauge = torch.zeros((3, 3, 4, *shape), dtype=torch.complex64)
        for color in range(3):
            gauge[color, color] = 1.0
        clover = torch.zeros((4, 3, 4, 3, *shape), dtype=torch.complex64)
        calls = []

        def fake_give_null_vecs(*, null_vecs, **kwargs):
            calls.append(("give_null_vecs", tuple(null_vecs.shape)))
            return null_vecs

        def fake_orthogonalize(*, null_vecs, **kwargs):
            calls.append(("local_orthogonalize", tuple(null_vecs.shape)))
            return null_vecs

        def fake_operator(**kwargs):
            calls.append(("operator", sorted(kwargs)))
            return object()

        multigrid = LegacyMultigrid(
            [torch.complex64, torch.complex64],
            [torch.device("cpu"), torch.device("cpu")],
            gauge,
            clover,
            kappa=torch.tensor([0.125]),
            min_size=2,
            max_level=2,
            dof_list=[12, 2],
            mg_grid_size=[2, 2, 2, 2],
            verbose=False,
        )
        with mock.patch.object(legacy.tools, "give_null_vecs",
                               fake_give_null_vecs), \
             mock.patch.object(legacy.tools, "local_orthogonalize",
                               fake_orthogonalize), \
             mock.patch.object(legacy.dslash, "operator", fake_operator):
            with multigrid:
                self.assertEqual(len(multigrid.op_list), 2)
                self.assertEqual(len(multigrid.b_list), 2)
                self.assertEqual(len(multigrid.lonv_list), 1)
        self.assertIn("give_null_vecs", [entry[0] for entry in calls])
        self.assertIn("local_orthogonalize", [entry[0] for entry in calls])
        self.assertIn("operator", [entry[0] for entry in calls])

    def test_cli_version_and_n_a_backends_match_upstream_contract(self):
        import pyqsw.__main__ as cli
        proc = subprocess.run(
            [sys.executable, "-m", "pyqsw", "--version"],
            capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.strip(), f"pyqsw {self.py.__version__}")
        report = cli.collect()
        self.assertEqual(report["package"], "pyqsw")
        self.assertIn("path", report)
        for backend in ("kupl", "cuda"):
            entry = report["backends"][backend]
            self.assertFalse(entry["available"])
            self.assertEqual(entry["status"], "N/A")
            self.assertIn("N/A", entry["reason"])

    def test_qsw_coarse_asset_mapping_and_cache_identity_contract(self):
        import tempfile
        from pathlib import Path as _Path
        from types import SimpleNamespace
        from pyqsw.qsw.mrhs import _load_qsw_coarse_asset
        from pyqsw.tools._legacy_mg_cache import (
            NULL_VECTOR_BUILDER, cache_manifest_path,
            legacy_mg_cache_identity, logical_array_sha256,
            save_legacy_mg_cache)

        lattice = (4, 4, 4, 8)
        mg_grid = (2, 2, 2, 2)
        parent_shape = (4, 4, 4, 4)
        child_shape = (2, 2, 2, 2)
        e_parent, E_child = 12, 4
        gauge = np.zeros((3, 3, 4, *lattice), dtype=np.complex128)
        rng = np.random.default_rng(3)
        owner = SimpleNamespace(
            whole_lat_size=lattice, grid_size=(1, 1, 1, 1),
            mg_grid=mg_grid, nv_iters=2, seed=42, mass=0.1, csw=1.0,
            nv_builder=NULL_VECTOR_BUILDER)
        blocked = (E_child, e_parent, 2, 2, 2, 2, 2, 2, 2, 2)
        sit = rng.normal(size=(E_child, E_child, *child_shape)) + 1j
        hnn = rng.normal(size=(2, 4, E_child, E_child, *child_shape)) + 1j
        hdg = rng.normal(size=(2, 2, 6, E_child, E_child,
                               *child_shape)) + 1j
        values = {
            "lonv": rng.normal(size=blocked) + 1j,
            "hnn": hnn, "hdg": hdg, "sit": sit,
        }
        mapping = {
            key: np.ascontiguousarray(value, dtype=np.complex128)
            for key, value in values.items()}
        loaded = _load_qsw_coarse_asset(
            mapping, transition=0, parent_shape=parent_shape,
            child_shape=child_shape, e_parent=e_parent, E_child=E_child,
            asset_np=np.complex128, owner=owner, gauge_full=gauge,
            phase=(1, 1, 1, -1), rank=0, size=1)
        self.assertEqual(tuple(loaded["lonv"].shape),
                         (E_child, e_parent, *parent_shape))
        np.testing.assert_array_equal(
            loaded["lonv"], mapping["lonv"].reshape(
                E_child, e_parent, *parent_shape))
        np.testing.assert_array_equal(loaded["sit"], mapping["sit"])
        with self.assertRaises(ValueError):
            _load_qsw_coarse_asset(
                {**mapping, "sit": mapping["sit"][..., :-1]},
                transition=0, parent_shape=parent_shape,
                child_shape=child_shape, e_parent=e_parent,
                E_child=E_child, asset_np=np.complex128, owner=owner,
                gauge_full=gauge, phase=(1, 1, 1, -1), rank=0, size=1)
        canon = logical_array_sha256(np.ascontiguousarray(gauge))
        identity = legacy_mg_cache_identity(
            lattice=lattice, dtype="c128", mass=0.1, csw=1.0,
            dof=[e_parent, E_child], mg_grid=mg_grid, nv_iters=2, seed=42,
            nv_builder=NULL_VECTOR_BUILDER,
            boundary_phase=[1, 1, 1, -1],
            gauge_canonical_sha256=canon, gauge_sha256=canon)
        with tempfile.TemporaryDirectory() as directory:
            path = _Path(directory) / "cache.h5"
            save_legacy_mg_cache(
                path, mapping, identity=identity,
                setup_method="compat-test", setup_backend="qsw")
            cached = _load_qsw_coarse_asset(
                str(path), transition=0, parent_shape=parent_shape,
                child_shape=child_shape, e_parent=e_parent,
                E_child=E_child, asset_np=np.complex128, owner=owner,
                gauge_full=gauge, phase=(1, 1, 1, -1), rank=0, size=1)
            np.testing.assert_array_equal(cached["lonv"], loaded["lonv"])
            import json
            manifest_path = cache_manifest_path(path)
            payload = json.loads(manifest_path.read_text())
            payload["identity"]["mass"] = 0.2
            manifest_path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                _load_qsw_coarse_asset(
                    str(path), transition=0, parent_shape=parent_shape,
                    child_shape=child_shape, e_parent=e_parent,
                    E_child=E_child, asset_np=np.complex128, owner=owner,
                    gauge_full=gauge, phase=(1, 1, 1, -1), rank=0, size=1)

    def test_qsw_coarse_asset_level3_transition_cache_contract(self):
        import tempfile
        from pathlib import Path as _Path
        from types import SimpleNamespace
        from pyqsw.qsw.mrhs import _load_qsw_coarse_asset
        from pyqsw.tools._legacy_mg_cache import (
            NULL_VECTOR_BUILDER, legacy_mg_cache_identity,
            legacy_mg_cache_shapes, logical_array_sha256,
            save_legacy_mg_cache, validate_legacy_mg_cache)

        lattice = (8, 8, 8, 16)
        mg_grid = (2, 2, 2, 2)
        parent_shape = (4, 4, 4, 4)
        child_shape = (2, 2, 2, 2)
        e_parent, E_child = 4, 4
        shapes = legacy_mg_cache_shapes(
            lattice, mg_grid, [e_parent, E_child], transition=1)
        self.assertEqual(shapes["lonv"],
                         (E_child, e_parent, 2, 2, 2, 2, 2, 2, 2, 2))
        self.assertEqual(shapes["sit"], (E_child, E_child, *child_shape))
        # Transition 0 keeps its historical shape and identity compatibility.
        self.assertNotIn("transition", legacy_mg_cache_identity(
            lattice=lattice, dtype="c128", mass=0.1, csw=1.0,
            dof=[12, 4], mg_grid=mg_grid, nv_iters=2, seed=42,
            nv_builder=NULL_VECTOR_BUILDER, boundary_phase=[1, 1, 1, -1],
            gauge_canonical_sha256="0" * 64, gauge_sha256="0" * 64))
        gauge = np.zeros((3, 3, 4, *lattice), dtype=np.complex128)
        rng = np.random.default_rng(4)
        owner = SimpleNamespace(
            whole_lat_size=lattice, grid_size=(1, 1, 1, 1),
            mg_grid=mg_grid, nv_iters=2, seed=42, mass=0.1, csw=1.0,
            nv_builder=NULL_VECTOR_BUILDER)
        datasets = {
            name: np.ascontiguousarray(
                rng.normal(size=shape) + 1j * rng.normal(size=shape),
                dtype=np.complex128)
            for name, shape in shapes.items() if name != "lonv_l"}
        canon = logical_array_sha256(np.ascontiguousarray(gauge))
        identity = legacy_mg_cache_identity(
            lattice=lattice, dtype="c128", mass=0.1, csw=1.0,
            dof=[e_parent, E_child], mg_grid=mg_grid, nv_iters=2, seed=42,
            nv_builder=NULL_VECTOR_BUILDER,
            boundary_phase=[1, 1, 1, -1],
            gauge_canonical_sha256=canon, gauge_sha256=canon,
            transition=1)
        self.assertEqual(identity["transition"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = _Path(directory) / "transition1.h5"
            save_legacy_mg_cache(
                path, datasets, identity=identity,
                setup_method="compat-test", setup_backend="qsw")
            loaded = _load_qsw_coarse_asset(
                str(path), transition=1, parent_shape=parent_shape,
                child_shape=child_shape, e_parent=e_parent,
                E_child=E_child, asset_np=np.complex128, owner=owner,
                gauge_full=gauge, phase=(1, 1, 1, -1), rank=0, size=1)
            self.assertEqual(tuple(loaded["lonv"].shape),
                             (E_child, e_parent, *parent_shape))
            bad_identity = dict(identity)
            bad_identity["transition"] = 0
            with self.assertRaises(ValueError):
                validate_legacy_mg_cache(
                    path, bad_identity, verify_dataset_sha256=True)
            with self.assertRaises(ValueError):
                _load_qsw_coarse_asset(
                    str(path), transition=0, parent_shape=parent_shape,
                    child_shape=child_shape, e_parent=e_parent,
                    E_child=E_child, asset_np=np.complex128, owner=owner,
                    gauge_full=gauge, phase=(1, 1, 1, -1), rank=0, size=1)

    def test_simple_fixtures_lime_worker_and_residual_contract(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from pyqsw.tools import oooxyzt2poooxyzt
        from pyqsw.torch import dslash
        from pyqsw.tools._lime import (
            read_lime_gauge, read_lime_gauge_slab, write_lime_gauge)
        from pyqsw.testing.simple._common import read_h5, read_h5_metadata
        from pyqsw.testing.simple.mpi import worker
        from pyqsw.testing.simple.mpi._common import (
            canonical_fermion, canonical_gauge)

        torch = self.torch
        rng = np.random.default_rng(7)
        lx, ly, lz, lt = (4, 4, 4, 8)
        raw = rng.normal(size=(4, lt, lz, ly, lx, 3, 3)) + 1j * rng.normal(
            size=(4, lt, lz, ly, lx, 3, 3))
        gauge_qdp = np.ascontiguousarray(raw, dtype=np.complex128)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lime_path = root / "g.lime"
            write_lime_gauge(lime_path, gauge_qdp)
            full = read_lime_gauge(lime_path)
            np.testing.assert_array_equal(full, gauge_qdp)
            starts, shape = (1, 0, 2, 2), (2, 3, 2, 4)
            x0, y0, z0, t0 = starts
            nx, ny, nz, nt = shape
            reference = np.ascontiguousarray(
                full[:, t0:t0 + nt, z0:z0 + nz, y0:y0 + ny, x0:x0 + nx])
            np.testing.assert_array_equal(
                read_lime_gauge_slab(lime_path, starts, shape), reference)
            with self.assertRaises(ValueError):
                read_lime_gauge_slab(lime_path, (-1, 0, 0, 0), shape)

            class OneComm:
                def Get_rank(self):
                    return 0

                def Get_size(self):
                    return 1

                def gather(self, value, root=0):
                    return [value]

                def allgather(self, value):
                    return [value]

                def Barrier(self):
                    return None

            output = root / "solution.h5"
            args = SimpleNamespace(
                dtype="c64", mass=0.05, csw=1.0, atol=1e-6,
                lat=[2, 2, 2, 2], grid=[1, 1, 1, 1], warmup=0, repeat=1,
                num_src=1, output=str(output))
            local_shape = (2, 2, 2, 2)
            local_value = np.full((4, 3, *local_shape), 1.0,
                                  dtype=np.complex64)
            report = worker._torch_publish_solution(
                args, 0, local_shape, mpi_size=1, torch_num_threads=1,
                kappa=0.125, local_solution=local_value,
                coordinate=(0, 0, 0, 0), comm=OneComm())
            self.assertEqual(report["writer"], "gather")
            published = read_h5(output)
            self.assertEqual(tuple(published.shape), (4, 3, 2, 2, 2, 2))
            self.assertTrue(np.all(published == 1.0))
            self.assertEqual(read_h5_metadata(output)["backend"], "torch")

        effective, extents = worker._torch_hierarchy_extents(
            (8, 2, 8, 16), max_level=2, min_size=4, mg_grid=(2, 2, 2, 2))
        self.assertEqual(effective, 2)
        self.assertEqual(extents, [[8, 2, 8, 16]])

        lattice = (2, 2, 2, 2)
        gauge = np.zeros((3, 3, 4, *lattice), dtype=np.complex64)
        eye = np.eye(3, dtype=np.complex64)
        for direction in range(4):
            gauge[:, :, direction] = eye[..., None, None, None, None]
        source = (
            rng.normal(size=(4, 3, *lattice)) +
            1j * rng.normal(size=(4, 3, *lattice))).astype(np.complex64)
        solution = (
            rng.normal(size=(4, 3, *lattice)) +
            1j * rng.normal(size=(4, 3, *lattice))).astype(np.complex64)
        kappa = 0.125
        cpu = torch.device("cpu")
        gauge_t = torch.as_tensor(gauge, dtype=torch.complex64, device=cpu)
        kappa_t = torch.tensor([kappa], dtype=torch.float32, device=cpu)
        clover = dslash.make_clover(
            gauge_t, kappa=kappa_t,
            u_0=torch.tensor([1.0], dtype=torch.float32, device=cpu),
            support_parallel=False, verbose=False, csw=1.0)
        clover_onsite = dslash.add_I(clover)
        clover_parity = oooxyzt2poooxyzt(
            clover_onsite.reshape(12, 12, *lattice)).detach().cpu().numpy()
        parity_shape = (*lattice[:3], lattice[3] // 2)
        independent = worker._torch_true_residual(
            torch.as_tensor(solution, dtype=torch.complex64, device=cpu),
            canonical_fermion(source).reshape(2, 12, *parity_shape),
            canonical_gauge(gauge), clover_parity, kappa, None,
            (0, 0, 0, 0), (1, 1, 1, 1), lattice, phase=(1, 1, 1, 1))
        operator = dslash.operator(
            U=gauge_t, clover_term=clover, kappa=kappa_t,
            u_0=torch.tensor([1.0], dtype=torch.float32, device=cpu),
            verbose=False)
        native_image = operator.matvec(torch.as_tensor(
            solution.reshape(12, *lattice), dtype=torch.complex64,
            device=cpu)).detach().cpu().numpy()
        source_flat = source.reshape(12, *lattice)
        native = float(
            np.linalg.norm(native_image - source_flat) /
            max(np.linalg.norm(source_flat), np.finfo(float).tiny))
        self.assertAlmostEqual(independent, native, delta=2e-5 * max(native, 1e-3) + 1e-7)

    def test_local_reference_workflow_optional_contract(self):
        import importlib.util
        import os
        from pathlib import Path

        plugin = os.environ.get("PYQSW_LOCAL_WORKFLOW_PLUGIN")
        if not plugin:
            self.skipTest(
                "local confidential reference workflow plugin not configured "
                "(set PYQSW_LOCAL_WORKFLOW_PLUGIN; public tree ships no "
                "confidential assets)")
        path = Path(plugin).expanduser()
        if not path.is_file():
            self.skipTest(
                "configured local workflow plugin path is absent; fail-closed "
                "skip without confidential inputs")
        spec = importlib.util.spec_from_file_location(
            "pyqsw_local_reference_workflow", str(path))
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        smoke = getattr(module, "smoke", None)
        self.assertTrue(callable(smoke))
        result = smoke()
        self.assertEqual(result.get("status"), "PASS")
        metrics = result.get("metrics", {})
        self.assertTrue(bool(metrics.get("finite")))
        self.assertLess(float(metrics["eig_ortho_error"]), 1e-8)
        self.assertLess(float(metrics["eig_gram_vs_numpy_diff"]), 1e-8)
        self.assertLess(
            float(metrics["pyqsw_einsum_contraction_diff"]), 1e-12)
        self.assertLessEqual(
            float(metrics["perambulator_roundtrip_error"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
