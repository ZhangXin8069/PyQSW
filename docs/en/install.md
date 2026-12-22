# Installation & Troubleshooting

## From PyPI

```bash
pip install pyqsw
```

PyQSW `0.0.1` requires Python 3.9 or newer and has no third-party runtime
dependencies.

## Verify the installation

```bash
python -m pyqsw --json
python -c "import pyqsw; print(pyqsw.__version__)"
```

## Build from a source archive

```bash
python -m build --sdist
python -m twine check dist/pyqsw-0.0.1.tar.gz
```

## Troubleshooting

- If `python -m pyqsw` prints an older version, confirm that the interpreter
  matches the environment where `pyqsw` was installed (`python -m pip show
  pyqsw`).
- The current release is a placeholder; missing physics functionality is
  expected and is not an installation failure.
