# PyQSW

**English** | [中文](README.zh-CN.md)

PyQSW is a lattice-QCD project that ports PyQCU (multi-rank), PyQCD
(primarily `pyqcd.einsum`, single-rank), and the local reference
implementation (`refer/BlendingSystem`) to `switp`, the Sunway (SW) computing
environment. The SW environment development guide is kept in the local
confidential `refer/sw-docs/` directory and is not published. The overall
repository form inherits `refer/git-rep/PyQCU`.

> **Release `0.4.1`.** PyQSW ships the `pyqsw.einsum` port with its
> Sunway SW native backend under `cpp/einsum` (slave-core LDM/DMA tiled
> contraction, C++ greedy planner, 2.3-178x faster than `opt_einsum` on
> target kernels) and the `pyqsw.qsw` port with its SW slave-core backend
> under `cpp/qsw`: Wilson/Clover/Legacy-MG 2-level wide 33-stencil solver
> (v8 SIMD, fine64/coarse_c64 mixed precision, multi-RHS batch tiling,
> levels>2 / CA-GCR / Chebyshev / cached coarse assets), 3D colour Laplacian,
> Laplacian eigensolvers, Gaussian SU(3) gauge generation, Stout smearing,
> Clover construction/inverse/Dslash/Dirac/BiCGStab, and SW-MPI local/global
> rank communication with extended ghost halos. The PyQCU compatibility layer
> (`pyqsw.api`, `cann`, `dslash`, `lattice`, `smear`, `solver`, `tools`,
> `production`, `torch`, `qsw.mrhs`) mirrors the upstream public exports and
> signatures; the Torch reference backend passes upstream public contracts
> including multi-rank MPI cases. `python -m pyqsw --selftest` verifies Torch
> and SW native layers with independent residuals. Real L24/L32/L48 LIME
> production matrices (point/wall/laplace x Legacy-MG/mixed, 12 sources) and
> real SWPyTorch L16 2-MPE comparisons (B1/B3/B5) are complete; the 0.4.1
> release records 18 real SW Legacy-MG extended runs and adopts the SW-tuned
> qsw-mg `best_mg` settings as the default `mrhs` MG preset. Strict-MG and CUDA/KUPL
> backends are N/A; LDM defaults to the maximum runtime-safe pool
> `QSW_LDM_POOL_BYTES=225024 B`. The default `mrhs` MG preset (`default_mg`, both
> `qsw` and `torch` backends) uses the general best-measured configuration
> `dof=(12,4)`, `mg_grid=(4,4,4,4)`, FGMRES+MR, `mu_pre=1`, `mu_post=28`,
> `nv_iters=3`, `nv_tol=0.1`, `restart=20`, `coarse_max_iter=8`,
> `coarse_tol=1e-16`, `coarse_tol_factor=1e9`, `min_size=4` from the SW-tuned
> qsw-mg `best_mg` settings and the extended `default_mg`/`best_mg` ×
> 24/48/96CG real measurements.

## Platforms and backends

| Target | Backend | Status | Notes |
|---|---|---|---|
| Sunway SW64 (`switp`) | `backend="qsw"` / `sw-einsum` | **production** | Native slave-core LDM/DMA libraries `cpp/qsw/libpyqsw_qsw.so` and `cpp/einsum/libpyqswdeinsum_sw.so`; one process per MPI rank; complex128 native MG |
| CPU / portable | `backend="torch"` / NumPy `pyqsw.einsum` | reference | Torch reference for `qsw`; NumPy fallback for `einsum`; useful on non-SW hosts |
| CUDA / KUPL / DCU / NPU / Strict-MG | — | **N/A** | Fail-closed diagnostics; use `qsw` or `torch` |

Python 3.9+ with NumPy is required for the base package. Torch, h5py and
mpi4py are optional runtime dependencies for the corresponding facades/I/O.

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
python -m pyqsw.test --quick --json
```

`python -m pyqsw` and `--json` report installed versions and native library
availability (`qsw.available`, `einsum.available`; `kupl`/`cuda` are `N/A`).
`--selftest` reports per-layer `PASS` / `SKIP` / `FAIL`: a missing native SW
library yields `qsw: SKIP` on non-SW hosts, while numerical failures exit with
status `2`. The formal `python -m pyqsw.test` port is shipped in the sdist and
reports `PASS` / `SKIP` / `FAIL` per case.

## Quick API and layouts

| Entry | Purpose |
|---|---|
| `pyqsw.mrhs()` | Multi-RHS / single-source Clover BiCGStab and Legacy-MG solver lifecycle (`give -> init -> run -> end`) |
| `pyqsw.matvec()` | Wilson-Clover dslash / Dirac operator application |
| `pyqsw.gauss_gauge()`, `pyqsw.stout_smear()` | Gauge generation and stout smearing |
| `pyqsw.laplace_matvec()`, `pyqsw.laplace_eigen()` | 3D gauge-covariant Laplacian and eigenpairs |
| `pyqsw.get_*` / `pyqsw.save_*` | Rank slicing, LIME/HDF5/NPY I/O, sources, phases and contraction helpers |
| `pyqsw.einsum` | Single-rank `pyqcd.einsum` port (`contract`, `contract_path`, `contract_expression`) |

A minimal NumPy/SW-fallback check:

```python
import numpy as np
import pyqsw.einsum as qe

a = np.ones((2, 2), dtype=np.complex128)
b = np.eye(2, dtype=np.complex128)
out = qe.contract("ij,jk->ik", a, b)
assert out.shape == (2, 2) and np.allclose(out, a)
```

Root facades exchange **rank-local** tensors: gauge `[3, 3, 4, X, Y, Z, T]`
and fermion `[4, 3, X, Y, Z, T]`, with `whole_lat_size = [X, Y, Z, T]` and
`grid_size = [Gx, Gy, Gz, Gt]` satisfying `prod(grid_size) == MPI size`.
Parity layouts require even local extents. Inputs/outputs are caller-owned and
written in place; `last_report` carries solver status, iterations, residuals
and acceptance flags. See the Quick Start documentation for complete scripts.

## Exit status and diagnostics

| Command / status | Meaning |
|---|---|
| `python -m pyqsw --version` / `--json` | Exit `0`; prints version/backend availability |
| `python -m pyqsw --selftest` | Exit `0` when overall PASS (layer SKIP allowed if optional native layer absent); exit `2` on numerical failure |
| `python -m pyqsw.test --quick` | Exit `0` all selected cases PASS/SKIP; `1` FAIL/ERROR or all SKIP; `2` usage/environment error |
| `PASS` / `SKIP` / `FAIL` | PASS verified; SKIP optional backend/device unavailable; FAIL numerical or gate failure |

Common symptoms and fixes: `qsw.available=false` means build the SW64 library
or set `PYQSW_QSW_LIB`; `SKIP` on `qsw` is expected on non-SW hosts; a grid
error means `prod(grid_size)` must equal the MPI rank count; see the
Installation & Troubleshooting page for the full table.

## Documentation

* English — https://pyqsw.readthedocs.io/en/latest/
* 中文 — https://pyqsw.readthedocs.io/zh-cn/latest/

Both sites are built with Sphinx from `docs/en/` and `docs/zh/`; the
per-language Read the Docs configurations are `docs/en/.readthedocs.yaml` and
`docs/zh/.readthedocs.yaml`.

## Measurements

The final measurements workbook is
[`docs/PyQSW_final_measurements_20261228.xlsx`](docs/PyQSW_final_measurements_20261228.xlsx):
production/differential evidence, 18 extended `default_mg`/`best_mg` ×
24/48/96CG real SW Legacy-MG runs, 44 performance charts in 4 groups with
detailed per-chart caption/config catalog, full 54-row PyQCU stab88 reference
and 72-row all-current-arm comparison with explicit CG-group coverage gaps,
and full LIME gauge provenance (filename ensemble parameters, SHA-256, SciDAC
checksums, Chroma ProgramInfo/HMCTrj/MCControl XML). The bilingual Read the Docs sites follow
the seven-page PyQCU documentation structure (acknowledgements, overview,
quickstart, core, auxiliary, install, supplement).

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
* `pyqsw/test/` — formal shipped quick test port (`python -m pyqsw.test --quick`).
* `pyqsw/testing/` — non-shipped tests (`test_placeholder`, `test_einsum`, `test_qsw`, `test_pyqcu_compat`, `docs_examples`).
* `docs/en/`, `docs/zh/` — bilingual Sphinx sources for Read the Docs (7 pages + 4 `guide/*.py` source-checkout scripts per language).
* `skills/` — project skills (`form`, `pyqsw-env-switp`).
* `refer/git-rep/` — pinned public reference submodules; other `refer/`
  content is local-only and never published.
* `logs/` — task logs and phase reports.
