"""``python -m pyqsw.test``: formal quick correctness gates.

Exit codes: 0 = no FAIL/ERROR, 1 = FAIL/ERROR or all cases skipped,
2 = usage/environment error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import __version__
from .cases import CASES, selfcheck
from .common import Test


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pyqsw.test",
        description="Run the formal PyQSW quick correctness test port.")
    parser.add_argument("--quick", action="store_true",
                        help="run tier-0 quick gates (default when no selector)")
    parser.add_argument("--tier", type=int, default=None,
                        help="run cases with tier <= N")
    parser.add_argument("--list", action="store_true",
                        help="list selected cases without running backends")
    parser.add_argument("--check", action="store_true",
                        help="run packaging/import isolation self-check only")
    parser.add_argument("--json", nargs="?", const="-", default=None,
                        metavar="PATH", help="write JSON report to PATH or stdout")
    parser.add_argument("--version", action="version",
                        version=f"pyqsw.test {__version__}")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.check:
        try:
            payload = selfcheck()
        except Exception as error:
            print(json.dumps({"status": "FAIL",
                              "error": f"{type(error).__name__}: {error}"}))
            return 1
        if args.json:
            text = json.dumps(payload, indent=2)
            if args.json == "-":
                print(text)
            else:
                Path(args.json).write_text(text + "\n", encoding="utf-8")
        else:
            print(f"pyqsw.test self-check PASS ({payload['metrics']['version']})")
        return 0
    if args.list:
        selected = Test(CASES, quick=args.quick, tier=args.tier).select()
        payload = {"package": "pyqsw", "version": __version__,
                   "quick": args.quick, "tier": args.tier,
                   "count": len(selected),
                   "cases": [{"name": c.name, "tier": c.tier,
                              "optional": c.optional} for c in selected]}
        if args.json:
            text = json.dumps(payload, indent=2)
            if args.json == "-":
                print(text)
            else:
                Path(args.json).write_text(text + "\n", encoding="utf-8")
        else:
            for item in payload["cases"]:
                print(f"{item['name']}\ttier={item['tier']}\t"
                      f"optional={item['optional']}")
            print(f"total: {payload['count']} cases")
        return 0
    selected = Test(CASES, quick=args.quick or args.tier is None,
                    tier=args.tier)
    report = selected.run()
    payload = report.as_dict()
    if args.json:
        text = json.dumps(payload, indent=2)
        if args.json == "-":
            print(text)
        else:
            Path(args.json).write_text(text + "\n", encoding="utf-8")
    else:
        for case in payload["cases"]:
            detail = case["reason"] or case["error"] or ""
            print(f"{case['name']:<24} {case['status']:<5} "
                  f"{case['seconds']:.3f}s {detail}".rstrip())
        print(f"overall: {payload['status']} "
              f"(PASS={payload['counts']['PASS']} "
              f"SKIP={payload['counts']['SKIP']} "
              f"FAIL={payload['counts']['FAIL']} "
              f"ERROR={payload['counts']['ERROR']})")
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
