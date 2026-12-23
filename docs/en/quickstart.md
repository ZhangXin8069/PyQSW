# Quick Start

## Install the package

```bash
pip install pyqsw
```

## Check the installation

```bash
python -m pyqsw
python -m pyqsw --json
pyqsw --version
```

The commands print the distribution version, installation location, and the
`preview` status. Import `pyqsw.einsum` for contraction workflows or
`pyqsw.qsw` for the Wilson dslash / solver ABI wrappers.

## What is included

The `0.1.0` preview release ships the `pyqsw` package with `pyqsw.einsum`,
`pyqsw.qsw`, the diagnostics CLI, and the native C sources under `cpp/einsum`
and `cpp/qsw` in the source distribution. The test tree under
`pyqsw/testing/` and the documentation sources under `docs/en/` and
`docs/zh/` are part of the source repository but are not included in the
source distribution.
