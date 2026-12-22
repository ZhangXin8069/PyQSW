# 概括

本文档描述 PyQSW 的占位版本 `0.0.1`。

PyQSW 是面向 `switp`（神威 SW 计算环境）的格点 QCD 项目，计划移植：

- PyQCU（多 rank）；
- PyQCD（主要为 `pyqcd.einsum`，单 rank）；
- `refer/` 下仅本地保留的参考实现（不对外发布）。

仓库整体形式继承 `refer/git-rep/PyQCU`。

## 当前状态

`0.0.1` 为占位版本：提供发行元数据、可导入的 `pyqsw` 包、命令行诊断、不随包发布
的测试骨架，以及本双语 Read the Docs 站点。尚未实现 Dirac 算子、求解器等物理算法。

## 包接口

占位版本仅提供：

- `pyqsw.__version__` — 发行版本字符串；
- `python -m pyqsw` / `pyqsw` — 支持 `--version` 与 `--json` 的诊断命令。

后续移植工作开始后，计划中的公共接口会在此补充说明。
