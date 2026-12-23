# 概括

本文档描述 PyQSW `0.1.0` 发行版本。

PyQSW 是面向 `switp`（神威 SW 计算环境）的格点 QCD 项目，计划移植：

- PyQCU（多 rank）；
- PyQCD（主要为 `pyqcd.einsum`，单 rank）；
- `refer/` 下仅本地保留的参考实现（不对外发布）。

仓库整体形式继承 `refer/git-rep/PyQCU`。

## 当前状态

`0.1.0` 是首个预览发行版本：提供可导入的 `pyqsw` 包、命令行诊断、不随包发布的
测试，以及本双语 Read the Docs 站点，并首次包含三个移植组件：

- `pyqsw.einsum` — 与 `pyqcd.einsum` 公共 API 兼容的单 rank 实现；在 SW 计算节点
  由 `cpp/einsum` 的从核 LDM/DMA 分块收缩内核执行；
- `pyqsw.qsw` — 初版 `pyqcu.qcu` 风格移植，支持单 rank 与 MPI 多 rank 进程网格的
  compact-parity Wilson hopping/dslash 与奇偶 Schur Wilson BiCGStab/CG 求解器，
  由 `cpp/qsw` 从核后端执行；
- 基于 SWPyTorch 的 `torch_qsw` 同环境参考基线。

其余 PyQCU/PyQCD 入口（Clover、stout、Laplacian、多重网格及其他 qcu 操作）、
更完整的 qsw 覆盖与本地参考工作流仍在开发中，尚未纳入本预览版本。

## 包接口

- `pyqsw.__version__` — 发行版本字符串；
- `python -m pyqsw` / `pyqsw` — 支持 `--version` 与 `--json` 的诊断命令；
- `pyqsw.einsum` — `contract`、`contract_path`、`contract_expression`、
  `PathInfo`、`shared_intermediates`、`paths`、`backends`、`helpers`、`parser`。
  在 SW 计算节点由 ctypes 加载 `cpp/einsum/libpyqswdeinsum_sw.so`；无原生库时回落
  NumPy 执行。
- `pyqsw.qsw` — `pyqcu.qcu` 风格扁平 ABI 辅助、奇偶布局 NumPy/torch 参考，以及
  `applyWilsonDslashQsw`、`applyWilsonBistabCgQsw`、`applyWilsonCgQsw`、对应 Schur
  伴随入口、迭代计数 getter 与 `mpi_rank()`/`mpi_size()`/`mpi_barrier()` 等
  ctypes 封装。支持单 rank 与四维 MPI 进程网格多 rank，各 rank 使用 rank-local
  compact 场。SW 计算节点加载 `cpp/qsw/libpyqsw_qsw.so`；多 rank Python 进程须由
  `bsub` 直接作为 MPE 任务启动（例如 `bsub ... -n 4 ... python3 script.py`），并在
  提交 shell 中预先 export SWPyTorch 环境；`pyqsw.qsw.torch_backend` 提供同环境性能基线。
