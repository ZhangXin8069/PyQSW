"""Declarative formal quick checks for PyQSW.

All imports of backends happen inside each case runner so that
``python -m pyqsw.test --list`` never loads NumPy, Torch or native bridges.
"""
from __future__ import annotations

import importlib.util
import re
from typing import Any

from .common import Case


def _package_version() -> dict[str, Any]:
    import pyqsw
    import pyqsw.test as formal

    assert re.fullmatch(r"\d+\.\d+\.\d+", pyqsw.__version__), pyqsw.__version__
    assert formal.__version__ == pyqsw.__version__
    exports = set(getattr(pyqsw, "__all__", ()))
    facades = {"mrhs", "matvec", "gauss_gauge", "stout_smear",
               "laplace_matvec", "laplace_eigen"}
    assert facades.issubset(exports), sorted(facades - exports)
    assert len(exports) >= 100, len(exports)
    return {"status": "PASS",
            "metrics": {"version": pyqsw.__version__,
                        "exports": len(exports)}}


def _einsum_contract() -> dict[str, Any]:
    import numpy as np
    import pyqsw.einsum as qe

    a = np.arange(4, dtype=np.complex128).reshape(2, 2)
    b = np.eye(2, dtype=np.complex128)
    out = qe.contract("ij,jk->ik", a, b)
    assert np.allclose(out, a)
    assert out.shape == (2, 2)
    return {"status": "PASS",
            "metrics": {"shape": list(out.shape), "dtype": str(out.dtype)}}


def _root_helpers() -> dict[str, Any]:
    import numpy as np
    import pyqsw

    shape = pyqsw.get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size(
        (4, 4, 4, 8), (1, 1, 1, 1))
    assert tuple(shape) == (4, 4, 4, 8), shape
    coord = pyqsw.get_rank_coord_in_xyzt_from_rank(0, (1, 1, 1, 1))
    assert tuple(coord) == (0, 0, 0, 0), coord
    point = pyqsw.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        (4, 4, 4, 4), (0, 0, 0, 0), spin=0, color=0, dtype=np.complex64)
    assert point.shape == (4, 3, 4, 4, 4, 4), point.shape
    gamma = pyqsw.get_gamma_matrix_in_SS_from_gamma_index(0)
    assert gamma.shape == (4, 4), gamma.shape
    word = pyqsw.get_boundary_phase_word_from_boundary_phase((1, 1, 1, -1))
    assert isinstance(word, int)
    return {"status": "PASS", "metrics": {"point_shape": list(point.shape)}}


def _cli_collect() -> dict[str, Any]:
    from pyqsw.__main__ import collect

    report = collect()
    assert report["name"] == "pyqsw"
    assert report["version"]
    assert set(report["backends"]) >= {"qsw", "einsum", "kupl", "cuda"}
    assert report["backends"]["kupl"].get("status") == "N/A"
    assert report["backends"]["cuda"].get("status") == "N/A"
    return {"status": "PASS",
            "metrics": {"version": report["version"],
                        "qsw_available": bool(
                            report["backends"]["qsw"].get("available"))}}


def _torch_gauge_smoke() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"status": "SKIP", "reason": "torch unavailable"}
    import torch
    import pyqsw

    lat = (4, 4, 4, 4)
    raw = [torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)]
    facade = pyqsw.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=raw, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), gauss_gauge_batch=1,
        backend="torch", seed=7, sigma=0.12,
        dtype="complex64", device="cpu")
    facade.init()
    facade.run()
    report = dict(facade.last_report)
    facade.end()
    assert report.get("operator") == "gauss_gauge", report
    assert all(bool(torch.isfinite(field.real).all()) and
               bool(torch.isfinite(field.imag).all()) for field in raw)
    return {"status": "PASS",
            "metrics": {"operator": report.get("operator"),
                        "source_count": report.get("source_count")}}


def _native_qsw_status() -> dict[str, Any]:
    try:
        from pyqsw.qsw import qsw as binding
        path = binding.library_path()
    except Exception as error:
        return {"status": "SKIP", "reason": f"qsw binding unavailable: {error}"}
    if not path.is_file():
        return {"status": "SKIP", "reason": "libpyqsw_qsw.so unavailable"}
    return {"status": "PASS", "metrics": {"library": str(path)}}


CASES: list[Case] = [
    Case("package/version", _package_version, tier=0),
    Case("einsum/contract", _einsum_contract, tier=0),
    Case("root/helpers", _root_helpers, tier=0),
    Case("cli/collect", _cli_collect, tier=0),
    Case("torch/gauss_gauge", _torch_gauge_smoke, tier=0),
    Case("native/qsw_status", _native_qsw_status, tier=0, optional=True),
]


def selfcheck() -> dict[str, Any]:
    """Packaging/import isolation self-check (no numerical work)."""
    import pathlib

    import pyqsw.test as formal

    package_dir = pathlib.Path(__file__).resolve().parent
    files = sorted(p.name for p in package_dir.iterdir()
                   if p.is_file() and p.suffix == ".py")
    assert "__init__.py" in files and "__main__.py" in files, files
    assert not any(name.startswith("test_") for name in files), files
    assert not any("pytest" in name for name in files), files
    import sys
    assert "pyqsw.testing" not in sys.modules, "formal port imported testing"
    assert "pytest" not in sys.modules, "formal port imported pytest"
    assert formal.__version__
    return {"status": "PASS",
            "metrics": {"files": files, "version": formal.__version__}}
