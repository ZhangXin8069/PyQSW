# Auxiliary Features

The `0.2.0` release includes the following auxiliary pieces:

- an importable `pyqsw` package exposing `__version__`;
- `python -m pyqsw` and the `pyqsw` console script with `--version`,
  `--json` diagnostics, and `--selftest` installation self-test
  (independent Torch/QSW residual checks and `--lattice` validation);
- `pyqsw.einsum` and `pyqsw.qsw` ABI/layout helpers, including MPI rank/size
  and barrier helpers for `pyqsw.qsw`;
- non-shipped tests under `pyqsw/testing/`;
- a bilingual Read the Docs source tree under `docs/en/` and `docs/zh/`.

The diagnostics report dependency versions, MPI rank/size, and native
`qsw`/`einsum` library availability; `--selftest` reports `SKIP` when a
native backend is unavailable. `--version` follows the upstream CLI contract
(`pyqsw <version>`); `collect()` keeps the legacy `name`/`status`/`port_target`
keys and exposes explicit fail-closed N/A entries for the deprecated upstream
`kupl`/`cuda` backends. Upstream private solver/dslash module paths are
importable for compatibility (strict-MG modules import but fail closed with
`NotImplementedError`); non-shipped test fixtures live under
`pyqsw/testing/simple/`.
