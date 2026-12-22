# Overview

This documentation describes the placeholder release `0.0.1` of PyQSW.

PyQSW is a lattice-QCD project targeting the `switp` (Sunway) computing
environment. The project will port:

- PyQCU — multi-rank;
- PyQCD — primarily `pyqcd.einsum`, single-rank;
- the local reference implementation kept under `refer/` (local-only, never
  published).

The overall repository form inherits `refer/git-rep/PyQCU`.

## Current status

Release `0.0.1` is a placeholder: it provides distribution metadata, the
importable `pyqsw` package, command-line diagnostics, a non-shipped test
scaffold, and this bilingual Read the Docs site. No Dirac operators, solvers,
or other physics algorithms are implemented yet.

## Package interface

The placeholder exposes only:

- `pyqsw.__version__` — the distribution version string;
- `python -m pyqsw` / `pyqsw` — diagnostics with `--version` and `--json`.

Planned public interfaces will be documented here once the porting work
starts.
