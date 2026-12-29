#!/usr/bin/env python3
"""Native SW Legacy-MG production example for PyQSW.

Uses ``backend="qsw"`` with the four-stage root facades and the SW-tuned
Legacy-MG preset (``levels=2``, ``dof=(12,4)``, ``mg_grid=(4,4,4,4)``,
FGMRES+MR, ``mu_pre=1``, ``mu_post=28``, ``restart=20``).  On a host without
``libpyqsw_qsw.so`` the script reports ``SKIP`` and exits with status 2.
"""
from __future__ import annotations

import argparse
import json
import math


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 8),
                        metavar=("X", "Y", "Z", "T"))
    parser.add_argument("--mass", type=float, default=-0.277)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(2, 2, 2, 2))
    parser.add_argument("--dof", nargs=2, type=int, default=(12, 4))
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--acceptance-atol", type=float, default=1e-5)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        import torch
        import pyqsw
        from pyqsw.qsw import qsw as binding
    except Exception as error:  # pragma: no cover - environment dependent
        print(json.dumps({"status": "SKIP", "reason": str(error)}))
        return 2
    if not binding.library_path().is_file():
        print(json.dumps({"status": "SKIP",
                          "reason": "libpyqsw_qsw.so not found"}))
        return 2

    lat = tuple(int(v) for v in args.lat)
    if any(v % 2 for v in lat) or any(v < 4 for v in lat):
        raise SystemExit("--lat requires four even integers >= 4")
    dtype_torch = torch.complex128
    device = "cpu"

    raw = [torch.zeros((3, 3, 4, *lat), dtype=dtype_torch)]
    gauge_facade = pyqsw.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=raw, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), gauss_gauge_batch=1,
        backend="qsw", seed=args.seed, sigma=0.12,
        dtype="complex128", device=device)
    gauge_facade.init()
    gauge_facade.run()
    gauge_facade.end()

    smeared = [torch.zeros_like(raw[0])]
    smear = pyqsw.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=smeared,
        local_gauge_in_list_in_CCDxyzt=raw,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        stout_smear_batch=1, backend="qsw", nstep=1, rho=0.125,
        dir_ignore=4, dtype="complex128", device=device)
    smear.init()
    smear.run()
    smear.end()
    gauge = smeared[0]

    source = torch.zeros((4, 3, *lat), dtype=dtype_torch)
    source[0, 0, 0, 0, 0, 0] = 1.0
    output = [torch.zeros_like(source)]
    problem = pyqsw.mrhs().give(
        local_fermion_out_list_in_SCxyzt=output,
        local_fermion_in_list_in_SCxyzt=[source],
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        mrhs_batch=1, backend="qsw", solver="multigrid", levels=2,
        dof=tuple(args.dof), mg_grid=tuple(args.mg_grid), min_size=2,
        outer="fgmres", smoother="mr", mu_pre=1, mu_post=28,
        restart=20, coarse_max_iter=8, coarse_tol=1e-16,
        coarse_tol_factor=1e9,
        mass=args.mass, csw=args.csw, boundary_phase=(1, 1, 1, -1),
        atol=args.tol, acceptance_atol=args.acceptance_atol,
        max_iter=args.max_iter, seed=args.seed,
        dtype="complex128", device=device)
    problem.init()
    problem.run()
    report = dict(problem.last_report)
    problem.end()

    image = [torch.zeros_like(source)]
    matvec = pyqsw.matvec().give(
        local_fermion_out_list_in_SCxyzt=image,
        local_fermion_in_list_in_SCxyzt=output,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=1, backend="qsw",
        mass=args.mass, csw=args.csw, boundary_phase=(1, 1, 1, -1),
        dtype="complex128", device=device)
    matvec.init()
    matvec.run()
    matvec.end()
    residual = math.sqrt(
        float(((image[0] - source).abs() ** 2).sum().item()) /
        max(float((source.abs() ** 2).sum().item()), 1e-300))
    assert math.isfinite(residual), residual
    assert residual <= args.acceptance_atol, residual
    payload = {
        "status": "PASS", "backend": "qsw", "solver": "multigrid",
        "levels": 2, "relative_residual": residual,
        "sources": report.get("sources", []),
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
