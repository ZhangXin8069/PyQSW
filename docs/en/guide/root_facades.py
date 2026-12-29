#!/usr/bin/env python3
"""Complete root-shortcut facade example for PyQSW.

Exercises the four-stage ``give -> init -> run -> end`` lifecycle of the six
root production facades on a small portable CPU lattice:

* ``pyqsw.gauss_gauge``
* ``pyqsw.stout_smear``
* ``pyqsw.matvec``
* ``pyqsw.laplace_matvec``
* ``pyqsw.laplace_eigen``
* ``pyqsw.mrhs``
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
    parser.add_argument("--out-dir", default=None)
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
    lat3 = lat[:3]
    dtype_torch = {"complex64": torch.complex64,
                   "complex128": torch.complex128}[args.dtype]
    backend = args.backend
    mass, csw = 0.05, 1.160920226
    phase = (1, 1, 1, -1)
    report = {"backend": backend, "lat": list(lat), "checks": {}}

    raw = [torch.zeros((3, 3, 4, *lat), dtype=dtype_torch)]
    facade = pyqsw.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=raw, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), gauss_gauge_batch=1,
        backend=backend, seed=7, sigma=0.12,
        dtype=args.dtype, device="cpu")
    facade.init()
    facade.run()
    report["checks"]["gauss_gauge"] = dict(facade.last_report)
    facade.end()
    gauge_raw = raw[0]

    smeared = [torch.zeros_like(gauge_raw)]
    facade = pyqsw.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=smeared,
        local_gauge_in_list_in_CCDxyzt=[gauge_raw],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        stout_smear_batch=1, backend=backend, nstep=1, rho=0.125,
        dir_ignore=4, dtype=args.dtype, device="cpu")
    facade.init()
    facade.run()
    report["checks"]["stout_smear"] = dict(facade.last_report)
    facade.end()
    gauge = smeared[0]

    whole_source = pyqsw.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        lat, (0, 0, 0, 0), spin=0, color=0,
        dtype=np.complex64 if args.dtype == "complex64" else np.complex128)
    source = torch.as_tensor(whole_source, dtype=dtype_torch).contiguous()
    image = [torch.zeros_like(source)]
    facade = pyqsw.matvec().give(
        local_fermion_out_list_in_SCxyzt=image,
        local_fermion_in_list_in_SCxyzt=[source],
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=1, backend=backend,
        mass=mass, csw=csw, boundary_phase=phase,
        dtype=args.dtype, device="cpu")
    facade.init()
    facade.run()
    report["checks"]["matvec"] = dict(facade.last_report)
    facade.end()
    assert bool(torch.isfinite(image[0]).all())

    gauge3 = pyqsw.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
        gauge, 0)
    gauge3 = torch.as_tensor(gauge3, dtype=dtype_torch).contiguous()
    color = torch.zeros((3, *lat3), dtype=dtype_torch)
    color[0, 0, 0, 0] = 1.0
    lap_out = [torch.zeros_like(color)]
    facade = pyqsw.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=lap_out,
        local_fermion_in_list_in_Cxyz=[color],
        local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat3,
        grid_size=(1, 1, 1), matvec_batch=1, backend=backend,
        boundary_phase=phase, dtype=args.dtype, device="cpu")
    facade.init()
    facade.run()
    report["checks"]["laplace_matvec"] = dict(facade.last_report)
    facade.end()
    assert bool(torch.isfinite(lap_out[0]).all())

    eigen_out = [torch.zeros((1, 3, *lat3), dtype=dtype_torch)]
    facade = pyqsw.laplace_eigen().give(
        local_laplace_eigen_out_list_in_ECxyz=eigen_out,
        local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat3,
        grid_size=(1, 1, 1), laplace_eigen_batch=1, backend=backend,
        n_conv=1, ncv=16,
        tol=1e-3 if args.dtype == "complex64" else 1e-6,
        atol=1e-3 if args.dtype == "complex64" else 1e-6,
        spectrum="lowest", max_iter=200, seed=7,
        boundary_phase=phase, dtype=args.dtype, device="cpu")
    facade.init()
    facade.run()
    report["checks"]["laplace_eigen"] = dict(facade.last_report)
    facade.end()
    assert bool(torch.isfinite(eigen_out[0]).all())

    solution = [torch.zeros_like(source)]
    facade = pyqsw.mrhs().give(
        local_fermion_out_list_in_SCxyzt=solution,
        local_fermion_in_list_in_SCxyzt=[source],
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), mrhs_batch=1, backend=backend,
        solver="bicgstab", levels=1, mass=mass, csw=csw,
        boundary_phase=phase, atol=1e-5, acceptance_atol=1e-4,
        max_iter=500, seed=7, dtype=args.dtype, device="cpu")
    facade.init()
    facade.run()
    report["checks"]["mrhs"] = dict(facade.last_report)
    facade.end()

    residual = [torch.zeros_like(source)]
    facade = pyqsw.matvec().give(
        local_fermion_out_list_in_SCxyzt=residual,
        local_fermion_in_list_in_SCxyzt=solution,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=1, backend=backend,
        mass=mass, csw=csw, boundary_phase=phase,
        dtype=args.dtype, device="cpu")
    facade.init()
    facade.run()
    facade.end()
    relative = math.sqrt(
        float(((residual[0] - source).abs() ** 2).sum().item()) /
        max(float((source.abs() ** 2).sum().item()), 1e-300))
    assert relative <= 1e-4, relative
    report["mrhs_full_relative_residual"] = relative
    payload = {"status": "PASS", "backend": backend,
               "relative_residual": relative,
               "laplace_eigen": report["checks"]["laplace_eigen"].get(
                   "results", [])}
    if args.out_dir:
        from pathlib import Path
        out = Path(args.out_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "root_facades_report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
