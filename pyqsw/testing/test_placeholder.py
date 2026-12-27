"""Smoke tests for the pyqsw distribution and CLI."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

from pyqsw import __version__

ROOT = Path(__file__).resolve().parents[2]


class PlaceholderTests(unittest.TestCase):
    def test_version_matches_pyproject(self) -> None:
        config = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        match = re.search(r'(?m)^version = "([^"]+)"', config)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), __version__)

    def test_cli_json(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "pyqsw", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout)
        self.assertEqual(info["name"], "pyqsw")
        self.assertEqual(info["version"], __version__)
        self.assertEqual(info["status"], "preview")
        self.assertEqual(info["port_target"], "switp")

    def test_cli_version(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "pyqsw", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), f"pyqsw {__version__}")


if __name__ == "__main__":
    unittest.main()
