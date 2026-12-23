# PyQSW 参考 Git 库

本目录以 Git submodule 固定两个公开上游格点 QCD 项目。参考源码以上游仓库为准，
`refer/git-rep/<name>/` 工作树只读；PyQSW 自产的分析、纯化剖析与技术报告统一保存在
`refer/git-rep/docs/`，不写回子库工作树。

`refer/` 下除 `refer/git-rep/` 外的内容均为保密本地资料，仅保留在工作区，不入库、
不上传；根 `.gitignore` 负责隔绝。

## 上游仓库

| 路径 | 上游来源 | 固定提交 | 用途 |
|---|---|---|---|
| `PyQCU` | <https://gitlab.itp.ac.cn/ZhangXin8069/PyQCU.git> | `404fc2d9f83d6d9ad63b38d388f18a73295e41ef`（`main`，2026-12-24） | 格点 QCD Python/Cython 求解库（CUDA 与鲲鹏/NUMA CPU 后端、Wilson/Clover Dirac 算子、BiStabCG、多重网格、stout smearing、规范场生成）；PyQSW 仓库形式与工程技能继承来源，多 rank 移植参考 |
| `PyQCD` | <https://gitlab.itp.ac.cn/ZhangXin8069/PyQCD.git> | `69aa7d9ea758be22877577aa1b49126bd7b263f8`（`main`，2026-12-21） | 格点 QCD 研究仓库（梯度流重整化胶子 TMD-PDF 计算与谱学分析管线）；单 rank 移植对象，重点是 `pyqcd.einsum` |

PyQSW 整体仓库形式继承 `PyQCU`，并将 `PyQCU`（多 rank）、`PyQCD`（主要为
`pyqcd.einsum`，单 rank）与 `refer/BlendingSystem`（本地参考实现，仅本地保留、不入库）
移植到 `switp`（神威 SW 计算环境）；SW 计算环境开发指南为本地保密目录 `refer/sw-docs`。

两个上游项目的作者为 ZhangXin8069，均以 MIT License 发布，在此致谢。PyQCU 上游另致谢
QUDA、PyQUDA、DDalphaAMG、DDalphaAMG-SM、kuqcd、MPI、CUDA/HIP、PyTorch/CANN、NumPy、
h5py、Cython、Sphinx 与 Read the Docs 等；PyQCD 上游致谢其引用的格点 QCD 文献与开源工具。

## 管理约定

```bash
# 初始化或恢复本库直接引用的参考库
git submodule update --init -- refer/git-rep/PyQCU refer/git-rep/PyQCD

# 查看当前固定提交与索引模式（期望 160000）
git submodule status -- refer/git-rep
git ls-files -s -- refer/git-rep
```

- 不修改 submodule 工作树中的上游文件，也不把上游文档复制进主仓库的 `docs/`。
- 更新参考版本时，先在上游仓库确认提交，再更新 gitlink、`.gitmodules`（如 URL 变化）
  和本文件；每次只把任务相关文件显式加入暂存区，禁止 `git add -A` / `git add .`。
- 需要实验补丁或裁剪构建时，在 `data/` 下的独立工作树中进行，并用补丁文件记录相对
  上游固定提交的变化。
- 两个上游仓库自身还包含嵌套 submodule（记录在各自 `.gitmodules` 中）；本库默认只固定
  这两层，需要时在对应子库内按上游说明初始化，不修改其提交指针。
- 在大小写不敏感文件系统（如 macOS 默认卷）上，PyQCD 上游存在仅大小写不同的同名路径
  （例如 `code_ratio_p0.py` 与 `code_ratio_P0.py`），检出后可能在子库工作树显示一个
  `modified` 条目。这是文件系统碰撞而非本地修改，不得提交或修改子库工作树；需要无歧义
  的完整检出时使用大小写敏感卷或按上游说明做稀疏检出。
