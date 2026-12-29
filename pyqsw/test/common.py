"""Shared data types for the formal ``pyqsw.test`` port.

This module is stdlib-only: importing it never imports NumPy, Torch,
``mpi4py``, pytest or the non-shipped ``pyqsw.testing`` tree.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Case:
    """One declarative formal test case."""

    name: str
    runner: Callable[[], dict[str, Any]]
    tier: int = 0
    optional: bool = False


@dataclass
class Result:
    """Verdict, metrics and timing for one case."""

    name: str
    status: str
    seconds: float
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    error: str = ""


@dataclass
class TestReport:
    """JSON-safe aggregate report."""

    package: str
    version: str
    results: list[Result]
    duration_seconds: float
    selected: int

    @property
    def counts(self) -> dict[str, int]:
        counts = {"PASS": 0, "SKIP": 0, "FAIL": 0, "ERROR": 0}
        for result in self.results:
            counts[result.status] = counts.get(result.status, 0) + 1
        return counts

    @property
    def exit_code(self) -> int:
        counts = self.counts
        if counts["FAIL"] or counts["ERROR"]:
            return 1
        if self.results and counts["SKIP"] == len(self.results):
            return 1
        return 0

    @property
    def status(self) -> str:
        counts = self.counts
        if counts["ERROR"]:
            return "ERROR"
        if counts["FAIL"]:
            return "FAIL"
        if self.results and counts["SKIP"] == len(self.results):
            return "SKIP"
        return "PASS"

    def as_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "version": self.version,
            "status": self.status,
            "exit_code": self.exit_code,
            "selected": self.selected,
            "duration_seconds": self.duration_seconds,
            "counts": self.counts,
            "cases": [
                {
                    "name": result.name,
                    "status": result.status,
                    "seconds": result.seconds,
                    "metrics": result.metrics,
                    "reason": result.reason,
                    "error": result.error,
                }
                for result in self.results
            ],
        }


@dataclass
class Test:
    """Selected cases plus run configuration."""

    cases: list[Case]
    quick: bool = False
    tier: int | None = None

    def select(self) -> list[Case]:
        if self.quick:
            return [case for case in self.cases if case.tier == 0]
        if self.tier is not None:
            return [case for case in self.cases if case.tier <= self.tier]
        return list(self.cases)

    def run(self) -> TestReport:
        from . import __version__

        started = time.perf_counter()
        results: list[Result] = []
        selected = self.select()
        for case in selected:
            t0 = time.perf_counter()
            try:
                payload = case.runner()
                status = str(payload.get("status", "PASS")).upper()
                results.append(Result(
                    name=case.name, status=status,
                    seconds=time.perf_counter() - t0,
                    metrics=dict(payload.get("metrics", {})),
                    reason=str(payload.get("reason", "")),
                ))
            except Exception as error:  # pragma: no cover - runner failure
                results.append(Result(
                    name=case.name, status="ERROR",
                    seconds=time.perf_counter() - t0,
                    error=f"{type(error).__name__}: {error}",
                ))
        return TestReport(
            package="pyqsw", version=__version__, results=results,
            duration_seconds=time.perf_counter() - started,
            selected=len(selected),
        )
