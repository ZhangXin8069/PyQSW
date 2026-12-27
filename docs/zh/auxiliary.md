# 辅助功能

`0.2.0` 发行版本包含以下辅助内容：

- 可导入的 `pyqsw` 包，提供 `__version__`；
- `python -m pyqsw` 与 `pyqsw` 控制台脚本，支持 `--version`、`--json` 诊断与 `--selftest` 安装自检（Torch/QSW 层独立真残差、`--lattice` 校验）；
- `pyqsw.einsum` 与 `pyqsw.qsw` 的 ABI/布局辅助，包括 `pyqsw.qsw` 的 MPI
  rank/size/barrier 辅助；
- 位于 `pyqsw/testing/` 的非发行测试；
- 位于 `docs/en/` 与 `docs/zh/` 的双语 Read the Docs 源文。

诊断报告包含依赖版本、MPI rank/size 以及 `qsw`/`einsum` 原生库可用性；`--selftest` 在缺少原生库时报告 `SKIP`。
