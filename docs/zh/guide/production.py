#!/usr/bin/env python3
"""Single-source production solve example for PyQSW.

Runs the complete ``gauss_gauge -> stout_smear -> mrhs -> matvec`` lifecycle
through the root facades, checks an independent true residual, and optionally
writes a JSON report.  Use ``--backend qsw`` on Sunway SW64 compute nodes or
``--backend torch`` for the portable CPU reference.
"""
from __future__ import annotations

import argparse
import json
import math


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "qsw"), default="torch")
    parser.add_argument("--dtype", choices=("complex64", "complex128"),
                        default="complex64")
    parser.add_argument("--lat", nargs=4, type=int, default=(4, 4, 4, 4),
                        metavar=("X", "Y", "Z", "T"))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--source", choices=("point", "random"), default="point")
    parser.add_argument("--site", nargs=4, type=int, default=(0, 0, 0, 0),
                        metavar=("X", "Y", "Z", "T"))
    parser.add_argument("--spin", type=int, default=0)
    parser.add_argument("--color", type=int, default=0)
    parser.add_argument("--solver", choices=("bicgstab", "multigrid"),
                        default="bicgstab")
    parser.add_argument("--levels", type=int, default=None)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--acceptance-atol", type=float, default=1e-4)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--stout-nstep", type=int, default=1)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        import numpy as np
        import torch
        import pyqsw
    except Exception as error:  # pragma: no cover - environment dependent
        print(json.dumps({"status": "SKIP", "reason": str(error)}))
        return 2
    if args.backend == "qsw":
        try:
            from pyqsw.qsw import qsw as binding
            if not binding.library_path().is_file():
                print(json.dumps({"status": "SKIP",
                                  "reason": "libpyqsw_qsw.so not found"}))
                return 2
        except Exception as error:  # pragma: no cover - environment dependent
            print(json.dumps({"status": "SKIP", "reason": str(error)}))
            return 2
        if args.dtype != "complex128":
            raise SystemExit("native qsw requires --dtype complex128")

    lat = tuple(int(v) for v in args.lat)
    if any(v % 2 for v in lat) or any(v < 4 for v in lat):
        raise SystemExit("--lat requires four even integers >= 4")
    dtype_torch = {"complex64": torch.complex64,
                   "complex128": torch.complex128}[args.dtype]
    dtype_np = np.complex64 if args.dtype == "complex64" else np.complex128
    device = "cpu"

    raw = [torch.zeros((3, 3, 4, *lat), dtype=dtype_torch)]
    gauge_gen = pyqsw.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=raw, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), gauss_gauge_batch=1,
        backend=args.backend, seed=args.seed, sigma=args.sigma,
        dtype=args.dtype, device=device)
    gauge_gen.init()
    gauge_gen.run()
    gauge_gen.end()

    smeared = [torch.zeros_like(raw[0])]
    smear = pyqsw.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=smeared,
        local_gauge_in_list_in_CCDxyzt=raw,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        stout_smear_batch=1, backend=args.backend,
        nstep=args.stout_nstep, rho=args.stout_rho, dir_ignore=4,
        dtype=args.dtype, device=device)
    smear.init()
    smear.run()
    smear.end()
    gauge = smeared[0]

    if args.source == "point":
        whole = pyqsw.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
            lat, tuple(args.site), spin=args.spin, color=args.color,
            dtype=dtype_np)
    else:
        whole = pyqsw.get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
            lat, args.seed + 100, dtype=dtype_np)
    source = torch.as_tensor(whole, dtype=dtype_torch).contiguous()
    output = [torch.zeros_like(source)]
    solver = args.solver
    levels = args.levels if args.levels is not None else (
        2 if solver == "multigrid" else 1)
    problem = pyqsw.mrhs().give(
        local_fermion_out_list_in_SCxyzt=output,
        local_fermion_in_list_in_SCxyzt=[source],
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        mrhs_batch=1, backend=args.backend,
        solver=solver, levels=levels, dof=(12, 4),
        mg_grid=(2, 2, 2, 2), min_size=2,
        outer="fgmres", smoother="mr", mu_pre=1, mu_post=28,
        restart=20, coarse_max_iter=8, coarse_tol=1e-16,
        coarse_tol_factor=1e9,
        mass=args.mass, csw=args.csw, boundary_phase=(1, 1, 1, -1),
        atol=args.tol, acceptance_atol=args.acceptance_atol,
        max_iter=args.max_iter, seed=args.seed,
        dtype=args.dtype, device=device)
    problem.init()
    problem.run()
    report = dict(problem.last_report)
    problem.end()

    image = [torch.zeros_like(source)]
    matvec = pyqsw.matvec().give(
        local_fermion_out_list_in_SCxyzt=image,
        local_fermion_in_list_in_SCxyzt=output,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=1,
        backend=args.backend, mass=args.mass, csw=args.csw,
        boundary_phase=(1, 1, 1, -1), dtype=args.dtype, device=device)
    matvec.init()
    matvec.run()
    matvec.end()
    residual = math.sqrt(
        float(((image[0] - source).abs() ** 2).sum().item()) /
        max(float((source.abs() ** 2).sum().item()), 1e-300))
    assert math.isfinite(residual), residual
    assert residual <= args.acceptance_atol, residual
    payload = {
        "status": "PASS", "backend": args.backend, "solver": solver,
        "levels": levels, "relative_residual": residual,
        "sources": report.get("sources", []),
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
