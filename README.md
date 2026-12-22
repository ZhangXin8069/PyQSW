# PyQSW

**English** | [中文](README.zh-CN.md)

PyQSW is a lattice-QCD project that ports PyQCU (multi-rank), PyQCD
(primarily `pyqcd.einsum`, single-rank), and the local reference
implementation (`refer/BlendingSystem`) to `switp`, the Sunway (SW) computing
environment. The SW environment development guide is kept in the local
confidential `refer/sw-docs/` directory and is not published. The overall
repository form inherits `refer/git-rep/PyQCU`.

> **Placeholder release.** The current release is a scaffold: it provides the
> distribution metadata, importable `pyqsw` package, CLI diagnostics, test
> scaffold, and the bilingual Read the Docs site. No physics kernels are
> implemented yet.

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

Python 3.9 or newer is required. The placeholder package has no third-party
runtime dependencies.

## Check the placeholder package

```bash
python -m pyqsw
python -m pyqsw --json
pyqsw --version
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

* `pyqsw/` — placeholder package and CLI.
* `pyqsw/testing/` — non-shipped test scaffold.
* `docs/en/`, `docs/zh/` — bilingual Sphinx sources for Read the Docs.
* `skills/` — project skills (`form`, `pyqsw-env-switp`).
* `refer/git-rep/` — pinned public reference submodules; other `refer/`
  content is local-only and never published.
* `logs/` — task logs and phase reports.
