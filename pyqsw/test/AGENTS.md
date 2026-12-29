# AGENTS.md — pyqsw/test

Formal shipped quick test port for PyQSW. `SKILL`-like contract is documented
in `README.md`. Keep this directory stdlib-only at import time, do not import
`pyqsw.testing` or `pytest`, and do not add `test_*.py` files here; the
informal checkout suite lives under `pyqsw/testing/`.
