"""Command-line diagnostics and self-test for an installed PyQSW.

``pyqsw`` (or ``python -m pyqsw``) prints the package version, dependency
versions, and native-backend availability. ``pyqsw --selftest`` runs the Torch
and SW QSW layers with independent residual checks; a missing native backend is
reported as ``SKIP``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import platform
import sys
import warnings
from pathlib import Path

from . import __version__


@contextlib.contextmanager
def _quiet_optional_warnings():
    """Keep optional-dependency notices out of normal CLI output."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"TileLang is unavailable.*",
            category=RuntimeWarning)
        yield


def _module_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return str(version(name))
    except Exception:
        pass
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception as error:  # pragma: no cover - diagnostic only
        return f"unavailable ({type(error).__name__}: {error})"


def _qsw_status() -> dict:
    """Report SW qsw native availability without loading the archive."""
    try:
        from .qsw import qsw as binding

        path = binding.library_path()
        if path.is_file():
            return {"available": True, "path": str(path)}
        return {"available": False, "error": f"library not found: {path}"}
    except Exception as error:  # pragma: no cover - diagnostic only
        return {"available": False, "error": f"{type(error).__name__}: {error}"}


def _einsum_status() -> dict:
    """Report SW einsum native availability without loading the archive."""
    try:
        from .einsum.kupl import einsum as binding

        path = binding.library_path()
        if path.is_file():
            return {"available": True, "path": str(path)}
        return {"available": False, "error": f"library not found: {path}"}
    except Exception as error:  # pragma: no cover - diagnostic only
        return {"available": False, "error": f"{type(error).__name__}: {error}"}


def _kupl_status() -> dict:
    """Fail-closed N/A diagnostic for the upstream KUPL backend.

    KUPL is explicit N/A in PyQSW (see ``logs/v20261228.txt`` §5); the SW
    native backend is exposed as ``backends['qsw']``.
    """
    return {
        "available": False,
        "status": "N/A",
        "reason": "KUPL backend is N/A in PyQSW; use backend='qsw' (SW native)",
    }


def _cuda_status() -> dict:
    """Fail-closed N/A diagnostic for the upstream CUDA backend."""
    return {
        "available": False,
        "status": "N/A",
        "reason": "CUDA backend is N/A in PyQSW; use backend='qsw' (SW native)",
    }


def collect() -> dict:
    import pyqsw

    mpi_size, mpi_rank = _launcher_info()
    path = Path(pyqsw.__file__).resolve()
    return {
        "name": "pyqsw",
        "package": "pyqsw",
        "version": pyqsw.__version__,
        "path": str(path),
        "location": str(path.parent.parent),
        "status": "preview",
        "port_target": "switp",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "mpi_size": mpi_size,
        "mpi_rank": mpi_rank,
        "dependencies": {
            name: _module_version(name)
            for name in ("numpy", "torch", "h5py", "mpi4py")
        },
        "backends": {
            "qsw": _qsw_status(),
            "einsum": _einsum_status(),
            "kupl": _kupl_status(),
            "cuda": _cuda_status(),
        },
    }


def _selftest_exit_code(report: dict) -> int:
    return 0 if report.get("status") == "PASS" else 2


def _one_line(value, limit: int = 180) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@contextlib.contextmanager
def _capture_native_stdout():
    """Keep native library banners out of the CLI's own stdout."""
    import os
    import tempfile

    sys.stdout.flush()
    saved = os.dup(1)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as capture:
        os.dup2(capture.fileno(), 1)
        try:
            yield capture
        finally:
            sys.stdout.flush()
            try:
                import ctypes

                ctypes.CDLL(None).fflush(None)
            except Exception:
                pass
            os.dup2(saved, 1)
            os.close(saved)


def _launcher_rank() -> int | None:
    from ._launcher import launcher_rank

    return launcher_rank()


def _launcher_size() -> int | None:
    from ._launcher import launcher_size

    return launcher_size()


def _launcher_info() -> tuple[int, int]:
    rank = _launcher_rank()
    size = _launcher_size()
    if rank is None:
        rank = 0
    if size is None:
        size = 1 if rank == 0 else rank + 1
    return size, rank


def _print_selftest(report: dict) -> None:
    print(f"pyqsw {report['version']} self-test")
    for name, layer in report["layers"].items():
        status = str(layer.get("status", "FAIL"))
        if status == "PASS":
            iterations = layer.get("iterations")
            detail = (
                f"iterations={'n/a' if iterations is None else iterations} "
                f"residual={float(layer.get('true_residual', 0.0)):.3e} "
                f"{layer.get('device', '')}")
        elif status == "SKIP":
            detail = _one_line(layer.get("reason", "unavailable"))
        else:
            detail = _one_line(layer.get("error", "unknown error"))
        print(f"  {name:<6}: {status:<4} {detail}")
    print(f"overall: {report['status']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyqsw",
        description="Show PyQSW version/backends or run the install self-test.")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}",
        help="print the pyqsw version")
    parser.add_argument(
        "--json", action="store_true", help="print a machine-readable report")
    parser.add_argument(
        "--selftest", action="store_true",
        help="run Torch/QSW layers with independent residual checks")
    parser.add_argument(
        "--lattice", nargs="*", default=("4", "4", "4", "4"),
        metavar="N",
        help="self-test lattice (four even integers >= 4)")
    argv_list = list(sys.argv[1:] if argv is None else argv)
    rank = _launcher_rank()
    if rank is not None and rank != 0 and any(
            arg in ("--version", "--help", "-h") for arg in argv_list):
        return 0
    args = parser.parse_args(argv_list)

    if args.selftest:
        values = tuple(args.lattice)

        def reject_lattice(message: str) -> int:
            if rank not in (None, 0):
                return 2
            if args.json:
                print(json.dumps({
                    "package": "pyqsw",
                    "version": __version__,
                    "lattice": list(values),
                    "layers": {},
                    "status": "FAIL",
                    "error": message,
                }, indent=2))
                return 2
            parser.error(message)
            return 2

        if len(values) != 4:
            return reject_lattice(
                "self-test lattice requires exactly four integers")
        try:
            lattice = tuple(int(value) for value in values)
        except (TypeError, ValueError):
            return reject_lattice("self-test lattice must be four integers")

        try:
            from . import _selftest
        except Exception as error:
            message = (
                f"self-test dependencies unavailable: "
                f"{type(error).__name__}: {error}")
            if rank not in (None, 0):
                return 2
            if args.json:
                print(json.dumps({
                    "package": "pyqsw",
                    "version": __version__,
                    "lattice": list(args.lattice),
                    "layers": {},
                    "status": "FAIL",
                    "error": message,
                }, indent=2))
                return 2
            print(f"pyqsw: {message}", file=sys.stderr)
            return 2

        try:
            with _quiet_optional_warnings(), _capture_native_stdout() as capture:
                report = _selftest.run_all(lattice)
                capture.seek(0)
                native_output = capture.read()
        except ValueError as error:
            if rank not in (None, 0):
                return 2
            if args.json:
                print(json.dumps({
                    "package": "pyqsw",
                    "version": __version__,
                    "lattice": list(lattice),
                    "layers": {},
                    "status": "FAIL",
                    "error": str(error),
                }, indent=2))
                return 2
            parser.error(str(error))
        except Exception as error:
            message = f"self-test failed: {type(error).__name__}: {error}"
            if rank not in (None, 0):
                return 2
            if args.json:
                print(json.dumps({
                    "package": "pyqsw",
                    "version": __version__,
                    "lattice": list(lattice),
                    "layers": {},
                    "status": "FAIL",
                    "error": message,
                }, indent=2))
                return 2
            print(f"pyqsw: {message}", file=sys.stderr)
            return 2
        if report.get("mpi_rank", 0) != 0:
            if report["status"] == "FAIL":
                print(
                    f"pyqsw self-test FAIL on MPI rank "
                    f"{report['mpi_rank']}", file=sys.stderr)
                for name, layer in report["layers"].items():
                    if layer.get("status") == "FAIL":
                        print(
                            f"  {name}: "
                            f"{_one_line(layer.get('error', 'failed'))}",
                            file=sys.stderr)
            return _selftest_exit_code(report)
        if native_output.strip() and report["status"] == "FAIL":
            report["native_output"] = _one_line(native_output, 2000)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_selftest(report)
            if report.get("native_output"):
                print("native output:", report["native_output"],
                      file=sys.stderr)
        return _selftest_exit_code(report)

    with _quiet_optional_warnings():
        report = collect()
    if report.get("mpi_rank", 0) != 0:
        return 0
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2,
                         sort_keys=True))
        return 0
    print(f"pyqsw       : {report['version']} ({report['status']})")
    print(f"location    : {report['location']}")
    print(f"python      : {report['python']} ({report['platform']})")
    for name, value in report["dependencies"].items():
        print(f"{name:<11}: {value}")
    qsw = report["backends"]["qsw"]
    print(f"qsw         : {qsw.get('path', qsw.get('error'))}")
    einsum = report["backends"]["einsum"]
    print(f"einsum      : {einsum.get('path', einsum.get('error'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
