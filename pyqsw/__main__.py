"""Command-line diagnostics for the placeholder PyQSW distribution.

``pyqsw`` (or ``python -m pyqsw``) prints the distribution version, package
location, and placeholder status.  ``--json`` emits the same fields in
machine-readable form; ``--version`` prints only the version string.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__


def _info() -> dict[str, object]:
    return {
        "name": "pyqsw",
        "version": __version__,
        "location": str(Path(__file__).resolve().parent.parent),
        "status": "placeholder",
        "port_target": "switp",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyqsw",
        description="PyQSW placeholder diagnostics (no physics kernels yet).",
    )
    parser.add_argument(
        "--version", action="store_true", help="print the pyqsw version"
    )
    parser.add_argument(
        "--json", action="store_true", help="print diagnostics as JSON"
    )
    args = parser.parse_args(argv)
    if args.version and not args.json:
        print(__version__)
        return 0
    info = _info()
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"pyqsw {info['version']} ({info['status']}) at {info['location']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
