# 致谢

PyQSW 是面向 `switp`（神威 SW 计算环境）的格点 QCD 移植项目占位仓库。本库的
仓库形式、打包布局与文档组织继承自 ZhangXin8069 的 PyQCU 工程约定。

## 参考仓库

公开参考仓库以 submodule 固定在 `refer/git-rep/` 下：

- `PyQCU` — 格点 QCD Python/Cython 求解库；PyQSW 仓库形式的继承来源，也是多 rank
  移植参考；
- `PyQCD` — 格点 QCD 研究仓库；单 rank 移植对象，重点为 `pyqcd.einsum`。

上游 URL、固定提交、用途与致谢记录在源码仓库的 `refer/git-rep/README.md` 中。

## 开源软件

占位包与文档构建基于 Python、setuptools、Sphinx、MyST-Parser 与 Read the Docs。
感谢这些项目的作者与维护者，以及为 PyQSW 提供参考的格点 QCD 社区公开软件与文档。
