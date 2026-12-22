# Acknowledgements

PyQSW is a placeholder repository for a lattice-QCD porting project targeting
the `switp` (Sunway) computing environment. Its repository form, packaging
layout, and documentation organization inherit the conventions of PyQCU by
ZhangXin8069.

## Reference repositories

The public reference repositories are fixed as submodules under
`refer/git-rep/`:

- `PyQCU` — lattice-QCD Python/Cython solver library; source of the
  repository form inherited by PyQSW, and a multi-rank porting reference.
- `PyQCD` — lattice-QCD research repository; the single-rank porting focus is
  `pyqcd.einsum`.

Upstream URLs, pinned commits, purposes, and acknowledgements are recorded in
`refer/git-rep/README.md` in the source repository.

## Open-source software

The placeholder package and documentation build on Python, setuptools,
Sphinx, MyST-Parser, and Read the Docs. Our thanks go to the authors and
maintainers of these projects and to the lattice-QCD groups whose published
software and documentation inform PyQSW.
