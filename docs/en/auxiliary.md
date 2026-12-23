# Auxiliary Features

The `0.1.0` preview release includes the following auxiliary pieces:

- an importable `pyqsw` package exposing `__version__`;
- `python -m pyqsw` and the `pyqsw` console script with `--version` and
  `--json` diagnostics;
- `pyqsw.einsum` and `pyqsw.qsw` ABI/layout helpers, including MPI rank/size
  and barrier helpers for `pyqsw.qsw`;
- non-shipped tests under `pyqsw/testing/`;
- a bilingual Read the Docs source tree under `docs/en/` and `docs/zh/`.

Additional auxiliary modules, such as I/O, layout helpers, and environment
diagnostics, will be added as the porting work progresses.
