# Formal `pyqsw.test` port

`pyqsw.test` is the shipped, stdlib-runner quick correctness port for PyQSW.
It is included in the sdist/wheel, never imports `pytest` or the non-shipped
`pyqsw.testing` tree, and can list its cases without loading NumPy, Torch or
native bridges:

```bash
python -m pyqsw.test --list
python -m pyqsw.test --check
python -m pyqsw.test --quick
python -m pyqsw.test --quick --json
```

Exit codes: `0` no FAIL/ERROR, `1` any FAIL/ERROR or all cases skipped,
`2` usage or environment error.  The informal checkout-only suite lives in
`pyqsw/testing/`.
