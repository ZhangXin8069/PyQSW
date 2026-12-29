# AGENTS.md — PyQSW skills

PyQSW 项目技能库。目录结构、frontmatter 与索引契约继承自
`refer/git-rep/PyQCU/skills/AGENTS.md`；通用工作流技能来自
`${CONFIGURE_ROOT:-$HOME/configure}/skills`（auto/all/form/log/tag 等）。

## 约定

- 每个技能目录包含 `SKILL.md` 与简短的 `AGENTS.md`；frontmatter `name` 与目录名逐字符一致。
- 按任务读取直接相关的 `AGENTS.md`、`SKILL.md` 与 `references`，不递归扫描无关目录。
- 自用领域技能使用 `pyqsw-` 前缀；通用治理技能沿用 `form` 名称。
- 技能表与计数同步维护：当前 2/2。

## 技能表（2/2）

| 技能 | 用途 |
|---|---|
| `form` | PyQSW 命名、目录、文档/日志/数据布局、参考子库与保密边界、Git 交付格式治理（本库本地特化版）。 |
| `pyqsw-env-switp` | switp（神威 SW 计算环境）环境配置、约定与实测经验（架构/SWPython/SWPyTorch/SW-MPI/LDM/DMA/作业与文件传输实测经验；只记录实测并隔离本地保密开发指南）。 |
