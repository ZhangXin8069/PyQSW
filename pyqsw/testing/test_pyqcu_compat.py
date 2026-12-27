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


if __name__ == "__main__":
    unittest.main()
