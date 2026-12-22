# PyQSW 形式继承与参考子库初始化（2026-12-23）

## 目标与定位

- 定位：将 `PyQCU`（多 rank）、`PyQCD`（主要为 `pyqcd.einsum`，单 rank）与
  `refer/BlendingSystem`（本地参考实现）移植到 `switp`（神威 SW 计算环境）；
  SW 计算环境开发指南为本地保密目录 `refer/sw-docs`（仅本地保留、不入库）。
- 整体仓库形式继承 `refer/git-rep/PyQCU`，并套用 `~/PyQCU/skills` 的工程约定
  （本次套用 `pyqcu-form` 的只读审计、目录/命名、参考子库与 Git 交付规则）。
- 在 `refer/git-rep/` 下以 Git submodule 固定两个公开参考库；`refer/` 下其余内容为
  保密本地资料，由 `.gitignore` 隔绝。

## 改动内容

| 路径 | 改动 |
|---|---|
| `.gitmodules`、`refer/git-rep/PyQCU`、`refer/git-rep/PyQCD` | 以 `git submodule add` 新增两个参考子库（模式 `160000`） |
| `.gitignore` | 继承 PyQCU 扩展白名单结构；第 7 节以 `/refer/*` + `!/refer/AGENTS.md` + `!/refer/git-rep/` 隔绝保密内容；第 8 节隔离 `data/` 运行内容 |
| `AGENTS.md` | 根规则：项目定位、目录职责、参考子库只读、保密边界、日志/数据约定；form 标记块由 `form-agents-sync.sh` 托管 |
| `README.md` | 补充项目定位与参考子库位置 |
| `refer/AGENTS.md`、`refer/git-rep/README.md`、`refer/git-rep/docs/AGENTS.md` | 参考目录规则、子库来源/固定提交/用途/致谢、分析文档落点 |
| `data/.gitignore`、`data/AGENTS.md`、`data/README.md` | `data/` 契约文件与双层忽略 |
| `skills/AGENTS.md`、`skills/form/SKILL.md`、`skills/form/AGENTS.md` | 继承 PyQCU 技能契约的本地技能库与本地化 form 技能 |
| `skills/pyqsw-env-switp/` | SW（switp）环境配置、约定与实测经验技能骨架；只记录实测，当前均标“待实测” |
| `docs/AGENTS.md`、本文件 | 正式文档落点与本次任务记录 |

## 参考子库固定版本

| 路径 | 来源 | 固定提交 |
|---|---|---|
| `refer/git-rep/PyQCU` | <https://gitlab.itp.ac.cn/ZhangXin8069/PyQCU.git> | `1eb30a2f42c807f0fc0d2ba1e7c2888c9bd6b6bd` |
| `refer/git-rep/PyQCD` | <https://gitlab.itp.ac.cn/ZhangXin8069/PyQCD.git> | `69aa7d9ea758be22877577aa1b49126bd7b263f8` |

## 保密边界与验证证据

- `refer/` 下除 `refer/AGENTS.md` 与 `refer/git-rep/` 外，所有子目录均被根 `.gitignore`
  第 7 节忽略：`git check-ignore -q` 对本地保密目录及其内文件返回 0（ignored）。
- `git ls-files -- refer` 仅列出 `refer/AGENTS.md` 与 `refer/git-rep/**` 公开路径；
  `git status --short` 不出现任何保密内容。
- 两个参考目录索引模式为 `160000`；`.gitmodules` 的 `path`/`url` 与
  `refer/git-rep/README.md` 的来源、固定提交、致谢一致。
- 本地 form 审计：`form-audit.sh --root . --strict` → `findings=0 errors=0 warnings=0`；
  `form-data-tracking-check.sh --root . --quiet` → exit 0；
  `form-large-files-check.sh --root .` → 通过（限制=10,000,000 字节）；
  `git diff --cached --check` → exit 0。

## 限制与后续

- 两个上游仓库的嵌套 submodule 未初始化；需要时在对应子库内按其 `.gitmodules` 初始化。
- 在大小写不敏感文件系统（macOS 默认卷）上，PyQCD 上游存在仅大小写不同的同名路径，
  检出后子库工作树出现一个 `modified` 条目；这是文件系统碰撞，不是本地修改，未改动子库
  工作树，也未将其内容纳入父库索引。
- 未整库复制 `~/PyQCU/skills` 的 47 个领域技能；本地技能库先建立 `form` 特化、
  `pyqsw-env-switp` 环境技能骨架与索引契约，后续按移植任务按需增补 `pyqsw-*` 领域技能。
- `skills/pyqsw-env-switp` 尚未在 switp 实测；首次在 SW 环境运行后按
  `references/environment-facts.md` 模板补充命令、退出码与结论。
- 该阶段尚无代码与测试套件；后续已在 `docs/placeholder_framework_pyqsw_20261223.md`
  建立占位包、双语 RTD 配置与测试骨架。本次改动未提交、未推送。
