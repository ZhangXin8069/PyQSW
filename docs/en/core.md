# Core Features

PyQSW `0.0.1` is a placeholder release and contains no production
lattice-QCD kernels. The intended core scope after porting is:

- **PyQCU (multi-rank)** — distributed operators and solvers in the `switp`
  environment;
- **PyQCD (single-rank)** — workflows focused on `pyqcd.einsum`;
- **Local reference implementation** — used only as a local development
  reference and never published.

These items are planned. They are not available in this placeholder release,
and no public physics API should be assumed until documented here with
verification evidence.
