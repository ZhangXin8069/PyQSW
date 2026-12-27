# PyQSW

**English** | [中文](README.zh-CN.md)

PyQSW is a lattice-QCD project that ports PyQCU (multi-rank), PyQCD
(primarily `pyqcd.einsum`, single-rank), and the local reference
implementation (`refer/BlendingSystem`) to `switp`, the Sunway (SW) computing
environment. The SW environment development guide is kept in the local
confidential `refer/sw-docs/` directory and is not published. The overall
repository form inherits `refer/git-rep/PyQCU`.

> **Preview release `0.1.0`.** This first functional preview ships the
> `pyqsw.einsum` port with its Sunway SW native backend under `cpp/einsum`
> (slave-core LDM/DMA tiled contraction) and an initial `pyqsw.qsw` port
> (single-rank and MPI multi-rank Wilson hopping/dslash and parity-Schur
> BiCGStab/CG solvers) with its SW slave-core backend under `cpp/qsw`.
> Subsequent development on `main` adds 3D Laplacian, Stout smearing,
> Gaussian SU(3) gauge generation (single- and multi-rank), Clover
> construction/inverse/dslash/Dirac/BiCGStab and multi-RHS entries, LDM/DMA
> high-bandwidth kernels, SW-MPI local/global rank communication with extended
> ghost-halo multi-rank Stout/Clover, and basic/wide MG restrict/prolong,
> coarse Dslash, coarse A BiCGStab, physical A-MG transfers, null-vector
> builder/local CGS2, and Strict-MG parity transfers/coarse hopping/
> prepare/reconstruct/matpc/fine MATPC entries. Real L24 LIME production was
> validated on 6 ranks (one node) and 12 ranks (two nodes). The full multigrid
> hierarchy and the local reference workflow are still under development.

## Acknowledgements

PyQSW inherits the repository form and packaging conventions of
[PyQCU](https://gitlab.itp.ac.cn/ZhangXin8069/PyQCU), by ZhangXin8069 (MIT).
Public reference repositories are fixed as submodules under `refer/git-rep/`:
`PyQCU` and `PyQCD`; their upstream URLs, pinned commits, and acknowledgements
are listed in [`refer/git-rep/README.md`](refer/git-rep/README.md).

## Install

```bash
pip install pyqsw
```

Python 3.9 or newer is required. NumPy is required for the numerical APIs.

## Check the package

```bash
python -m pyqsw
python -m pyqsw --json
pyqsw --version
python -m pyqsw --selftest
```

## Documentation

* English — https://pyqsw.readthedocs.io/en/latest/
* 中文 — https://pyqsw.readthedocs.io/zh-cn/latest/

Both sites are built with Sphinx from `docs/en/` and `docs/zh/`; the
per-language Read the Docs configurations are `docs/en/.readthedocs.yaml` and
`docs/zh/.readthedocs.yaml`.

## Repositories

| Platform | Role | URL |
|---|---|---|
| Gitee | 国内发布 — China release | https://gitee.com/zhangxin8069/PyQSW |
| GitHub | 国外发布 — global release mirror | https://github.com/ZhangXin8069/PyQSW |

## License

MIT. See [LICENSE](LICENSE).

---

## For developers

* `pyqsw/` — package and CLI; includes `pyqsw/einsum/` (single-rank `pyqcd.einsum` port) and `pyqsw/qsw/` (single-rank and MPI multi-rank `pyqcu.qcu` port with Wilson, Laplacian, Stout, Gauss, Clover and multigrid entries).
* `cpp/einsum/`, `cpp/qsw/` — Sunway SW64 host/slave native backends (`swgcc -mdynamic -shared`).
* `pyqsw/testing/` — non-shipped tests (`test_placeholder`, `test_einsum`, `test_qsw`, `test_pyqcu_compat`).
* `docs/en/`, `docs/zh/` — bilingual Sphinx sources for Read the Docs.
* `skills/` — project skills (`form`, `pyqsw-env-switp`).
* `refer/git-rep/` — pinned public reference submodules; other `refer/`
  content is local-only and never published.
* `logs/` — task logs and phase reports.
