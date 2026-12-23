# 核心功能

PyQSW `0.1.0` 是面向 `switp`（神威 SW 计算环境）的格点 QCD 移植首个预览版本，
当前包含：

- **`pyqsw.einsum`** — 与 `pyqcd.einsum` 公共 API 兼容的单 rank 规划与收缩接口
  （`contract`、`contract_path`、`contract_expression`、`PathInfo`、
  `shared_intermediates` 及 paths/backends/helpers/parser），并包含 `cpp/einsum`
  神威 SW64 从核原生后端（LDM/DMA 分块 GEMM 与通用从核内核）；
- **`pyqsw.qsw`** — 初版 `pyqcu.qcu` 风格移植，提供扁平 ABI 辅助、NumPy/torch
  参考布局，以及 `cpp/qsw` 神威从核内核，支持 compact-parity Wilson
  hopping/dslash 与奇偶 Schur Wilson BiCGStab/CG 求解器；支持单 rank 与四维 MPI
  进程网格多 rank（rank-local compact 场与 halo 交换）；
- **`torch_qsw` 参考基线** — `pyqsw.qsw.torch_backend`，用于正确性与同环境性能对照。

尚未包含：Clover/stout/Laplacian/Gauss/多重网格操作、其余 `pyqcu.qcu` ABI 入口、
跨节点多 rank 实测以及本地参考工作流。原生后端在 SW 环境使用随包 `make.sh` 在
源码树外构建。
