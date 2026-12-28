# Acknowledgements

PyQSW re-implements lattice-QCD algorithms and workflows published by others
and builds on open-source numerical, compiler and documentation software. We
are grateful to all authors and maintainers listed below.

This page is intentionally the first page of the site: the reference code and
the reference Git repositories that informed PyQSW are acknowledged here, up
front, rather than being scattered through the documentation.

## Reference repositories

The public reference repositories are fixed as read-only Git submodules under
`refer/git-rep/` in the source repository:

- `PyQCU` — lattice-QCD Python/Cython solver library for CUDA/DCU and CPU
  production backends; source of the repository form, packaging layout,
  compatibility layer and documentation organization inherited by PyQSW, and
  the multi-rank porting reference.
- `PyQCD` — lattice-QCD research repository; the single-rank porting focus is
  `pyqcd.einsum`, whose public contract is implemented by `pyqsw.einsum`.

Upstream URLs, pinned commits, purposes and acknowledgements are recorded in
`refer/git-rep/README.md` in the source repository. The `refer/` tree outside
`refer/git-rep/` and `refer/AGENTS.md` is local-only reference material and is
not part of the published package or documentation.

## Open-source software

PyQSW builds on and thanks the authors and maintainers of:

- **Python**, **NumPy**, **SciPy/OpenBLAS** and **h5py** — numerical,
  layering and I/O foundations;
- **PyTorch** and **SWPyTorch/SWPU** — portable reference backend and the
  Sunway Python/PyTorch runtime;
- **SW-MPI / MPI** — distributed-memory execution, local/global rank
  separation and halo exchange on Sunway nodes;
- **Sphinx**, **MyST-Parser**, **sphinx-rtd-theme** and **Read the Docs** —
  this bilingual documentation site;
- **PyQCU** and **PyQCD** — public reference implementations and
  compatibility targets.

## With our thanks

Our thanks go to the lattice-QCD groups and authors who published the
reference codes, workflows and notes that informed this port, and to every
author and maintainer of the open-source projects listed above. Making
software and documentation openly available is what makes independent
re-implementation, cross-checking and verification possible; any remaining
error is ours alone.
