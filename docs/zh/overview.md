# 概括

本文档描述 PyQSW `0.2.0` 发行版本。

PyQSW 是面向 `switp`（神威 SW 计算环境）的格点 QCD 项目，计划移植：

- PyQCU（多 rank）；
- PyQCD（主要为 `pyqcd.einsum`，单 rank）；
- `refer/` 下仅本地保留的参考实现（不对外发布）。

仓库整体形式继承 `refer/git-rep/PyQCU`。

## 当前状态

`0.2.0` 提供可导入的 `pyqsw` 包、带 `--selftest` 的命令行诊断、不随包发布的
测试、本双语 Read the Docs 站点，以及以下移植组件：

- `pyqsw.einsum` — 与 `pyqcd.einsum` 公共 API 兼容的单 rank 实现；在 SW 计算节点
  由 `cpp/einsum` 的从核 LDM/DMA 分块收缩内核执行；
- `pyqsw.qsw` — `pyqcu.qcu` 风格移植，支持 compact-parity Wilson hopping/dslash、
  奇偶 Schur Wilson BiCGStab/CG、3D 色空间 Laplacian、确定性高斯 SU(3) 规范场生成
  （单/多 rank）、Stout 涂抹，单 rank Clover 构造/求逆/Dslash/Dirac 与
  Clover BiCGStab（含 planar 多 RHS）入口，以及 MG restrict/prolong/coarse dslash
  基础入口，由 `cpp/qsw` LDM/DMA 高带宽从核后端（Wilson/Laplacian/Clover/Stout 等）
  与 SW-MPI（节点内 local rank 与全局 global rank 分离）执行；
- 基于 SWPyTorch 的 `torch_qsw` 同环境参考基线与性能对照。

`0.1.0` 预览版本之后的 `main` 分支开发已补齐 Legacy-MG 两级 wide 33-point 层级
（MR/FGMRES 外循环、fine64/coarse_c64 混合精度、任意多 RHS 批量/分块、v8 SIMD
内核与非均匀 4D 网格）、LDM/DMA 高带宽内核、SW-MPI local/global rank 通信与扩展
ghost halo，以及 PyQCU 顶层兼容层（`pyqsw.api`、`cann`、`dslash`、`lattice`、
`smear`、`solver`、`tools`、`production`、`torch`、`qsw.mrhs`）。公共导出/调用
签名审计与上游一致；Torch 后端通过适配的上游公开契约（含 1/2/4-rank MPI 用例），
`python -m pyqsw --selftest` 以独立残差校验 Torch 与 SW 原生两层。真实 L24/L32
LIME 生产已验证（48 核组，point/wall/laplace，MG/mixed/v8）。剩余边界：strict-MG
与 CUDA/KUPL 后端为 N/A；本地参考工作流及重配额 L16/L48 生产对比待配额。

## 包接口

- `pyqsw.__version__` — 发行版本字符串；
- `python -m pyqsw` / `pyqsw` — 支持 `--version`、`--json` 诊断与 `--selftest` 自检的命令；
- `pyqsw.einsum` — `contract`、`contract_path`、`contract_expression`、
  `PathInfo`、`shared_intermediates`、`paths`、`backends`、`helpers`、`parser`。
  在 SW 计算节点由 ctypes 加载 `cpp/einsum/libpyqswdeinsum_sw.so`；无原生库时回落
  NumPy 执行。
- `pyqsw.qsw` — `pyqcu.qcu` 风格扁平 ABI 辅助、奇偶布局 NumPy/torch 参考，以及
  `applyWilsonDslashQsw`、`applyWilsonBistabCgQsw`、`applyWilsonCgQsw`、对应 Schur
  伴随入口、`applyLaplacianQsw`、`applyStoutSmearQsw`、`applyGaussGaugeQsw`、
  `applyCloverQsw`/`applyCloversQsw`/`applyCloverDslashQsw`/`applyDslashQsw`/
  `applyCloverDiracQsw`/`applyCloverBistabCg*Qsw`、迭代计数 getter 与
  `mpi_rank()`/`mpi_size()`/`mpi_barrier()` 及
  `mpi_global_rank()`/`mpi_global_size()`/`mpi_local_rank()`/`mpi_local_size()`
  等 ctypes 封装。Wilson dslash/求解器、
  Laplacian、Gauss、Stout 与 Clover 支持单 rank 与四维 MPI 进程网格多 rank（各 rank
  使用 rank-local compact 场；Stout/Clover 由 host 扩展一格 ghost 后复用 LDM 内核）。SW 计算节点加载 `cpp/qsw/libpyqsw_qsw.so`；多 rank Python 进程须由
  `bsub` 直接作为 MPE 任务启动（例如 `bsub ... -n 4 ... python3 script.py`），并在
  提交 shell 中预先 export SWPyTorch 环境；`pyqsw.qsw.torch_backend` 提供同环境性能基线。
- `pyqsw.tools` — 从 `pyqcu.tools` 移植的共享工具；当前含
  `_legacy_mg_cache`：后端无关 Legacy-MG 33-tensor 全局/ranked-slab HDF5 缓存
  读写、manifest 构建、slab/patch 加载与校验
  （`pyqsw.tools._legacy_mg_cache.load_legacy_mg_cache_slab`、
  `assemble_legacy_mg_cache` 等）。

- `pyqsw.api`、`pyqsw.dslash`、`pyqsw.lattice`、`pyqsw.smear`、
  `pyqsw.solver`、`pyqsw.production`、`pyqsw.torch` — PyQCU 兼容公共接口
  （顶层 103 懒导出、校验配置/结果、布局/源/LIME/HDF5/传播子辅助、Torch
  dslash/smear/Krylov/MG 及远端缓存工具），含
  `python -m pyqsw --selftest` Torch/QSW 自检。
- `pyqsw.qsw.mrhs` — 高层四阶段多 RHS 门面（`mrhs`/`MRHS`/`dirac_mrhs`，
  give/init/run/end、`mrhs_batch` 分组、qsw 原生与 torch_backend 路由、
  `last_report` 报告面）。
