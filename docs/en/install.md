# Installation & Troubleshooting

## From PyPI

```bash
pip install pyqsw
```

PyQSW `0.1.0` requires Python 3.9 or newer; NumPy is required at runtime for
the numerical APIs.

## Verify the installation

```bash
python -m pyqsw --json
python -c "import pyqsw; print(pyqsw.__version__)"
```

## Build from a source archive

```bash
python -m build --sdist
python -m twine check dist/pyqsw-0.1.0.tar.gz
```

## Troubleshooting

- If `python -m pyqsw` prints an older version, confirm that the interpreter
  matches the environment where `pyqsw` was installed (`python -m pip show
  pyqsw`).
- `0.1.0` is a preview release: PyQCU/PyQCD coverage is partial (see Core
  Features), so missing advanced functionality is expected. Native SW backends
  are built out-of-tree with the provided `make.sh` scripts; without them the
  pure-Python / NumPy paths remain usable.
