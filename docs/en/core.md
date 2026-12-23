# Core Features

PyQSW `0.1.0` is the first preview release of the lattice-QCD port to
`switp` (Sunway). It includes:

- **`pyqsw.einsum`** — single-rank `pyqcd.einsum`-compatible planning and
  contraction API (`contract`, `contract_path`, `contract_expression`,
  `PathInfo`, `shared_intermediates`, paths/backends/helpers/parser), with an
  optional Sunway SW64 slave-core native backend in `cpp/einsum`
  (LDM/DMA tiled GEMM and general kernels);
- **`pyqsw.qsw`** — initial `pyqcu.qcu`-style port with flat ABI helpers,
  NumPy/torch reference layouts, and SW slave-core `cpp/qsw` kernels for
  compact-parity Wilson hopping/dslash and parity-Schur Wilson BiCGStab/CG
  solvers. Single-rank and four-dimensional MPI process-grid multi-rank runs
  are supported (rank-local compact fields and halo exchange);
- **`torch_qsw` baseline** — `pyqsw.qsw.torch_backend` eager torch reference
  for correctness and same-environment performance comparison.

Not yet included: Clover/stout/Laplacian/Gauss/multigrid operations, further
`pyqcu.qcu` ABI entries, cross-node multi-rank tests, and the local reference
workflow. Native backends are built out-of-tree on SW with the provided
`make.sh` scripts.
