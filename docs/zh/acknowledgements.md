# 致谢

PyQSW 重新实现了同行发表的格点 QCD 算法与工作流，并构建在开源数值、编译与
文档软件之上。感谢下列作者与维护者。

本页刻意作为站点首页：为 PyQSW 提供参考的代码与参考 Git 仓库在此集中致谢。

## 参考仓库

公开参考仓库以只读 Git submodule 固定在源码仓库 `refer/git-rep/` 下：

- `PyQCU` — 面向 CUDA/DCU 与 CPU 生产后端的格点 QCD Python/Cython 求解库；
  PyQSW 的仓库形式、打包布局、兼容层与文档组织继承自该工程，也是多 rank
  移植的主要参考；
- `PyQCD` — 格点 QCD 研究仓库；单 rank 移植重点为 `pyqcd.einsum`，其公开契约
  由 `pyqsw.einsum` 实现。

上游 URL、固定提交、用途与致谢见源码仓库的 `refer/git-rep/README.md`。
`refer/` 下除 `refer/git-rep/` 与 `refer/AGENTS.md` 外的内容为本地参考资料，
不进入发布的包或文档。

## 开源软件

PyQSW 构建于并感谢以下项目的作者与维护者：

- **Python**、**NumPy**、**SciPy/OpenBLAS** 与 **h5py** — 数值、分层与 I/O 基础；
- **PyTorch** 与 **SWPyTorch/SWPU** — 便携参考后端与神威 Python/PyTorch 运行环境；
- **SW-MPI / MPI** — 神威节点上的分布式执行、local/global rank 分离与 halo 交换；
- **Sphinx**、**MyST-Parser**、**sphinx-rtd-theme** 与 **Read the Docs** — 本双语
  文档站点；
- **PyQCU** 与 **PyQCD** — 公开参考实现与兼容目标。

## 致谢说明

感谢发表上述参考代码、工作流与说明的格点 QCD 团队与作者，以及所有列出的
开源项目作者与维护者。开放软件与文档让独立重实现、交叉核对与验证成为可能；
剩余错误由我们承担。
