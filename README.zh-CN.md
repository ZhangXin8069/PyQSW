# PyQSW

[English](README.md) | **中文**

PyQSW 是一个格点 QCD 项目，目标是将 PyQCU（多 rank）、PyQCD（主要为
`pyqcd.einsum`，单 rank）以及本地参考实现（`refer/BlendingSystem`）移植到
`switp`（神威 SW 计算环境）。SW 计算环境开发指南为本地保密目录
`refer/sw-docs/`（仅本地保留、不对外发布）。本库整体形式继承
`refer/git-rep/PyQCU`。

> **发行版本 `0.4.1`。** PyQSW 包含单 rank `pyqsw.einsum` 移植与
> `cpp/einsum` 神威 SW 从核原生后端（LDM/DMA 分块收缩、C++ greedy 规划器，
> 目标算子相对 `opt_einsum` 加速 2.3–178×），以及 `pyqsw.qsw` 移植与
> `cpp/qsw` 神威 SW 从核后端：Wilson/Clover/Legacy-MG 两级 wide 33-point 求解器
> （v8 SIMD、fine64/coarse_c64 混合精度、多 RHS 批量/tile、levels>2 / CA-GCR /
> Chebyshev / 缓存 coarse assets）、3D Laplacian、Laplacian 本征求解、Gauss
> SU(3) 规范场生成、Stout 涂抹、Clover 构造/求逆/Dslash/Dirac/BiCGStab，以及
> SW-MPI local/global rank 通信与扩展 ghost halo。PyQCU 兼容层（`pyqsw.api`、
> `cann`、`dslash`、`lattice`、`smear`、`solver`、`tools`、`production`、
> `torch`、`qsw.mrhs`）对齐上游公共导出与调用签名；Torch 参考后端通过上游
> 公开契约（含多 rank MPI 用例）。`python -m pyqsw --selftest` 以独立残差校验
> Torch 与 SW 原生两层。真实 L24/L32/L48 LIME 生产矩阵（point/wall/laplace ×
> Legacy-MG/mixed，12 源）与真实 SWPyTorch L16 2-MPE 对比（B1/B3/B5）均已完成；
> `0.4.1` 记录 18 个真实 SW Legacy-MG 扩展 run，并将 SW tune 得到的 qsw-mg
> 自身 `best_mg` 参数组设为默认 `mrhs` MG 预设。Strict-MG 与 CUDA/KUPL 后端为 N/A；LDM 默认
> 使用最大运行安全池 `QSW_LDM_POOL_BYTES=225024 B`。默认 `mrhs` MG 预设
> （`default_mg`，`qsw` 与 `torch` 后端共同使用）采用跨格点通用最优实测配置：
> `dof=(12,4)`、`mg_grid=(4,4,4,4)`、FGMRES+MR、`mu_pre=1`、`mu_post=28`、
> `nv_iters=3`、`nv_tol=0.1`、`restart=20`、`coarse_max_iter=8`、
> `coarse_tol=1e-16`、`coarse_tol_factor=1e9`、`min_size=4`，来自 SW tune
> 得到的 qsw-mg 自身 `best_mg` 设置与 `default_mg`/`best_mg` × 24/48/96CG
> 真实实测。

## 平台与后端

| 目标 | 后端 | 状态 | 说明 |
|---|---|---|---|
| 神威 SW64（`switp`） | `backend="qsw"` / `sw-einsum` | **生产** | 原生从核 LDM/DMA 库 `cpp/qsw/libpyqsw_qsw.so` 与 `cpp/einsum/libpyqswdeinsum_sw.so`；一个进程一个 MPI rank；原生 MG 使用 complex128 |
| CPU / 可移植 | `backend="torch"` / NumPy `pyqsw.einsum` | 参考 | `qsw` 的 Torch 参考实现与 `einsum` 的 NumPy 回落，可在非 SW 主机使用 |
| CUDA / KUPL / DCU / NPU / Strict-MG | — | **N/A** | fail-closed 诊断；请使用 `qsw` 或 `torch` |

基础包需要 Python 3.9+ 与 NumPy；Torch、h5py、mpi4py 为对应门面/I/O 的可选运行时依赖。

## 致谢

PyQSW 的仓库形式与打包约定继承自 ZhangXin8069 的
[PyQCU](https://gitlab.itp.ac.cn/ZhangXin8069/PyQCU)（MIT）。公开参考仓库以
submodule 固定在 `refer/git-rep/` 下：`PyQCU` 与 `PyQCD`；上游 URL、固定提交与
致谢见 [`refer/git-rep/README.md`](refer/git-rep/README.md)。

## 安装

```bash
pip install pyqsw
```

需要 Python 3.9 或更高版本；数值接口运行时需要 NumPy。

## 检查安装

```bash
python -m pyqsw
python -m pyqsw --json
pyqsw --version
python -m pyqsw --selftest
python -m pyqsw.test --quick --json
```

`python -m pyqsw` 与 `--json` 报告安装版本与原生库可用性（`qsw.available`、
`einsum.available`；`kupl`/`cuda` 为 `N/A`）。`--selftest` 按层报告
`PASS` / `SKIP` / `FAIL`：非 SW 主机缺少原生 SW 库时 `qsw: SKIP`，数值失败以状态
`2` 退出。随 sdist 发布的正式测试端口 `python -m pyqsw.test` 逐用例报告
`PASS` / `SKIP` / `FAIL`。

## 快速 API 与数据布局

| 入口 | 用途 |
|---|---|
| `pyqsw.mrhs()` | 多右端/单源 Clover BiCGStab 与 Legacy-MG 求解器生命周期（`give -> init -> run -> end`） |
| `pyqsw.matvec()` | Wilson-Clover dslash / Dirac 算子作用 |
| `pyqsw.gauss_gauge()`、`pyqsw.stout_smear()` | 规范场生成与 stout 涂抹 |
| `pyqsw.laplace_matvec()`、`pyqsw.laplace_eigen()` | 3D 协变 Laplacian 与本征对 |
| `pyqsw.get_*` / `pyqsw.save_*` | rank 切片、LIME/HDF5/NPY I/O、源、边界相位与收缩辅助函数 |
| `pyqsw.einsum` | 单 rank `pyqcd.einsum` 移植（`contract`、`contract_path`、`contract_expression`） |

最小 NumPy/SW 回落检查：

```python
import numpy as np
import pyqsw.einsum as qe

a = np.ones((2, 2), dtype=np.complex128)
b = np.eye(2, dtype=np.complex128)
out = qe.contract("ij,jk->ik", a, b)
assert out.shape == (2, 2) and np.allclose(out, a)
```

根门面交换 **rank-local** 张量：规范场 `[3, 3, 4, X, Y, Z, T]`、费米子
`[4, 3, X, Y, Z, T]`，其中 `whole_lat_size = [X, Y, Z, T]`、`grid_size =
[Gx, Gy, Gz, Gt]` 满足 `prod(grid_size) == MPI size`；奇偶布局要求本地长度为偶数。
输入输出由调用方持有并原地写入，`last_report` 携带求解状态、迭代数、残差与验收标志；
完整脚本见快速开始文档。

## 退出状态与排错

| 命令 / 状态 | 含义 |
|---|---|
| `python -m pyqsw --version` / `--json` | 退出 `0`；输出版本/后端可用性 |
| `python -m pyqsw --selftest` | 总体 PASS 时退出 `0`（缺少可选原生层允许该层 SKIP）；数值失败退出 `2` |
| `python -m pyqsw.test --quick` | 选中用例全 PASS/SKIP 退出 `0`；出现 FAIL/ERROR 或全 SKIP 退出 `1`；用法/环境错误退出 `2` |
| `PASS` / `SKIP` / `FAIL` | PASS 已验证；SKIP 表示可选后端/设备不可用；FAIL 表示数值或门禁失败 |

常见症状与修复：`qsw.available=false` 需要构建 SW64 库或设置 `PYQSW_QSW_LIB`；非 SW
主机上 `qsw` 显示 `SKIP` 属预期；网格报错表示 `prod(grid_size)` 必须等于 MPI rank 数；
完整排错表见“安装与排错”页面。

## 文档

* English — https://pyqsw.readthedocs.io/en/latest/
* 中文 — https://pyqsw.readthedocs.io/zh-cn/latest/

两个站点均由 Sphinx 从 `docs/en/` 与 `docs/zh/` 构建；按语言的 Read the Docs
配置分别为 `docs/en/.readthedocs.yaml` 与 `docs/zh/.readthedocs.yaml`。

## 实测汇总

最终实测工作簿为
[`docs/PyQSW_final_measurements_20261228.xlsx`](docs/PyQSW_final_measurements_20261228.xlsx)：
生产/差分证据、18 个扩展 `default_mg`/`best_mg` × 24/48/96CG 真实 SW
Legacy-MG run、4 组 44 个性能图表及逐图详细图注/配置目录、完整 54 行 PyQCU
stab88 参考与 72 行当前全部 arm 对比（显式标注 CG 组覆盖缺口），以及完整 LIME
gauge 产生信息（文件名中的系综参数、SHA-256、SciDAC 校验和、Chroma
ProgramInfo/HMCTrj/MCControl XML）。
双语 Read the Docs 站点与 PyQCU 七页文档结构完全对齐（acknowledgements、
overview、quickstart、core、auxiliary、install、supplement）。

## 代码托管

| 平台 | 角色 | URL |
|---|---|---|
| Gitee | 国内发布 | https://gitee.com/zhangxin8069/PyQSW |
| GitHub | 国外发布镜像 | https://github.com/ZhangXin8069/PyQSW |

## 许可证

MIT。见 [LICENSE](LICENSE)。

---

## 开发者内容

* `pyqsw/` — 包与命令行入口，含 `pyqsw/einsum/`（单 rank `pyqcd.einsum` 移植）与 `pyqsw/qsw/`（单 rank 与 MPI 多 rank `pyqcu.qcu` 移植，含 Wilson、Laplacian、Stout、Gauss、Clover 与 multigrid 入口）。
* `cpp/einsum/`、`cpp/qsw/` — 神威 SW64 主从混合原生后端（`swgcc -mdynamic -shared`）。
* `pyqsw/test/` — 随包发行的正式快速测试端口（`python -m pyqsw.test --quick`）。
* `pyqsw/testing/` — 不随源发行包发布的测试（`test_placeholder`、`test_einsum`、`test_qsw`、`test_pyqcu_compat`、`docs_examples`）。
* `docs/en/`、`docs/zh/` — Read the Docs 双语 Sphinx 源文（每语言 7 页 + 4 个 `guide/*.py` 源码检出脚本）。
* `skills/` — 项目技能（`form`、`pyqsw-env-switp`）。
* `refer/git-rep/` — 固定的公开参考 submodule；`refer/` 其余内容仅在本地保留，
  不对外发布。
* `logs/` — 任务日志与阶段报告。
