# Auxiliary Features

The `0.1.0` preview release includes the following auxiliary pieces:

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
native backend is unavailable.
