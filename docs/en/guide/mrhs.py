#!/usr/bin/env python3
"""Multi-right-hand-side (MRHS) production example for PyQSW.

Generates a gauge configuration with ``pyqsw.gauss_gauge``, applies one
``pyqsw.stout_smear`` step, solves ``--batch B`` sources through the shared
four-stage ``pyqsw.mrhs`` facade, and checks an independent true residual
with ``pyqsw.matvec`` on every source.
"""
from __future__ import annotations

import argparse
import json
import math
import sys


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "qsw"), default="torch")
    parser.add_argument("--dtype", choices=("complex64", "complex128"),
                        default="complex64")
    parser.add_argument("--lat", nargs=4, type=int, default=(4, 4, 4, 4),
                        metavar=("X", "Y", "Z", "T"))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--solver", choices=("bicgstab", "multigrid"),
                        default="bicgstab")
    parser.add_argument("--levels", type=int, default=None)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--acceptance-atol", type=float, default=1e-4)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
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
    if args.batch < 1:
        raise SystemExit("--batch must be >= 1")
    dtype_torch = {"complex64": torch.complex64,
                   "complex128": torch.complex128}[args.dtype]
    dtype_np = "complex64" if args.dtype == "complex64" else "complex128"
    device = "cpu"

    raw = [torch.zeros((3, 3, 4, *lat), dtype=dtype_torch,
                       device=torch.device(device))]
    gauge_facade = pyqsw.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=raw, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), gauss_gauge_batch=1,
        backend=args.backend, seed=args.seed, sigma=args.sigma,
        dtype=args.dtype, device=device)
    gauge_facade.init()
    gauge_facade.run()
    gauge_facade.end()

    smeared = [torch.zeros_like(raw[0])]
    smear = pyqsw.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=smeared,
        local_gauge_in_list_in_CCDxyzt=raw,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        stout_smear_batch=1, backend=args.backend,
        nstep=1, rho=0.125, dir_ignore=4,
        dtype=args.dtype, device=device)
    smear.init()
    smear.run()
    smear.end()
    gauge = smeared[0]

    sources = []
    outputs = []
    import numpy as np
    for index in range(args.batch):
        whole = pyqsw.get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
            lat, args.seed + 100 + index, dtype=getattr(np, dtype_np))
        sources.append(torch.as_tensor(whole, dtype=dtype_torch).contiguous())
        outputs.append(torch.zeros_like(sources[-1]))

    solver = args.solver
    levels = args.levels if args.levels is not None else (
        2 if solver == "multigrid" else 1)
    problem = pyqsw.mrhs().give(
        local_fermion_out_list_in_SCxyzt=outputs,
        local_fermion_in_list_in_SCxyzt=sources,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        mrhs_batch=args.batch, backend=args.backend,
        solver=solver, levels=levels, dof=(12, 4),
        mg_grid=(2, 2, 2, 2), min_size=2,
        outer="fgmres", smoother="mr",
        mu_pre=1 if solver == "multigrid" else 1,
        mu_post=28 if solver == "multigrid" else 28,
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

    images = [torch.zeros_like(source) for source in sources]
    matvec = pyqsw.matvec().give(
        local_fermion_out_list_in_SCxyzt=images,
        local_fermion_in_list_in_SCxyzt=outputs,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=args.batch,
        backend=args.backend, mass=args.mass, csw=args.csw,
        boundary_phase=(1, 1, 1, -1), dtype=args.dtype, device=device)
    matvec.init()
    matvec.run()
    matvec.end()

    residuals = []
    for image, source in zip(images, sources):
        num = float(((image - source).abs() ** 2).sum().item())
        den = float((source.abs() ** 2).sum().item())
        residuals.append(math.sqrt(num / max(den, 1e-300)))
    assert all(math.isfinite(r) for r in residuals), residuals
    assert max(residuals) <= args.acceptance_atol, residuals
    payload = {
        "status": "PASS", "backend": args.backend, "batch": args.batch,
        "solver": solver, "levels": levels, "residuals": residuals,
        "report_sources": report.get("sources", []),
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
