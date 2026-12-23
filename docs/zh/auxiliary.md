# 辅助功能

`0.1.0` 预览版本包含以下辅助内容：

- 可导入的 `pyqsw` 包，提供 `__version__`；
- `python -m pyqsw` 与 `pyqsw` 控制台脚本，支持 `--version` 与 `--json` 诊断；
- `pyqsw.einsum` 与 `pyqsw.qsw` 的 ABI/布局辅助，包括 `pyqsw.qsw` 的 MPI
  rank/size/barrier 辅助；
- 位于 `pyqsw/testing/` 的非发行测试；
- 位于 `docs/en/` 与 `docs/zh/` 的双语 Read the Docs 源文。

I/O、布局辅助函数与环境诊断等更多辅助模块将在移植过程中逐步补充。
