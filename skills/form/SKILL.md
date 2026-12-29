---
name: form
description: |
  当用户要求审计或整改 PyQSW 的命名、目录、文档/日志/数据布局、参考子库
  `refer/git-rep`、保密边界与 Git 交付格式时使用。
metadata:
  openclaw:
    emoji: 📐
---

# form — PyQSW 格式治理

遵循本库根 `AGENTS.md` 的 form 章节；本库为 complex 库，主导语言 Python，
辅助语言 Bash 与 LaTeX/Markdown。通用流程与命名矩阵读取
`${CONFIGURE_ROOT:-$HOME/configure}/skills/form/` 的 `SKILL.md` 与 `references/`，
本地框架、例外、验证命令和目录白名单以根 `AGENTS.md` 为准；冲突时本地已批准规则优先。

本库工程约定继承 `~/PyQCU/skills/pyqcu-form/SKILL.md`：先只读审计，再按依赖顺序
分批整改；不以“历史文件”为由跳过新违规。

本库定位为将 `PyQCU`（多 rank）、`PyQCD`（主要为 `pyqcd.einsum`，单 rank）及
`refer/BlendingSystem`（本地参考实现）移植到 `switp`（神威 SW 计算环境）；开发指南为
本地保密目录 `refer/sw-docs`（仅本地保留）；整体形式继承 `refer/git-rep/PyQCU`。

## 本地规则

- 库类型：complex。
- 顶层目录白名单：`cpp/`、`data/`、`docs/`、`logs/`、`pyqsw/`、`refer/`、`skills/`
  （`pyqsw/` 为面向 `switp` 的 Python 包目录，含 `pyqsw/einsum`；`cpp/` 为原生后端
  源码目录，含 `cpp/einsum`；`.so`/`.o` 等构建产物不入库）。
- 根入口文件白名单：`AGENTS.md`、`.gitignore`、`.gitmodules`、`LICENSE`、`README.md`、
  `README.zh-CN.md`、`pyproject.toml`、`setup.py`、`MANIFEST.in`。
- 文件命名：Python 模块与 Bash 脚本使用小写下划线；LaTeX/Markdown 使用内容或领域名称；
  上游参考库与外部资产保留原名。
- Agent 指令文件唯一名称：`AGENTS.md`；`AGENT.md` 不是兼容别名。
- 函数/变量/对象：Python 公共接口与内部函数 `snake_case`，私有前缀 `_`；普通变量
  `snake_case`，模块级不可变常量全大写下划线，类型大驼峰；领域缩写保留完整词。
- 参考 Git 库：`refer/git-rep/<name>` 必须是 submodule（索引模式 `160000`），来源与致谢
  写入 `refer/git-rep/README.md`，本库分析文档放 `refer/git-rep/docs/`，子库工作树只读。
- **保密边界（硬性）**：`refer/` 下除 `refer/git-rep/` 与 `AGENTS.md` 外均为保密本地资料，
  只保留在工作区；禁止入库、上传、写入公开报告或日志。根 `.gitignore` 第 7 节负责隔绝，
  不得绕过或使用 `git add -f`。
- `data/` 仅跟踪 `.gitignore`、`AGENTS.md`、`README.md`；`data/cache/**` 零例外。
- `logs/` 使用紧凑时间戳 `vYYYYMMDD[HH[MM[SS]]].txt`，索引为 `logs/AGENTS.md`。
- `docs/AGENTS.md` 必须索引 `docs/` 下全部已跟踪的非 RTD 文档（文件名或 stem 出现），新增/删除文档时同步维护索引。
- Git 交付：只暂存本任务文件，禁止 `git add -A` / `git add .`；禁止 force push 与改写
  已推送标签；提交前运行大文件闸门（默认上限 `10,000,000` 字节）。

## 验证入口

```bash
bash skills/form/scripts/form-audit.sh
bash skills/form/scripts/form-audit.test.sh
python3 -m pyqsw.test --quick
python3 -m pyqsw.testing.docs_examples
python3 -m unittest pyqsw.testing.test_placeholder pyqsw.testing.test_einsum pyqsw.testing.test_qsw pyqsw.testing.test_pyqcu_compat
python3 -m pyqsw --json
python3 -m build --sdist
python3 -m twine check dist/pyqsw-*.tar.gz
python3 -m sphinx -b html -d data/release_check/doctrees-en -W docs/en data/release_check/sphinx-en
python3 -m sphinx -b html -d data/release_check/doctrees-zh -W docs/zh data/release_check/sphinx-zh
"${CONFIGURE_ROOT:-$HOME/configure}/skills/form/scripts/form-data-tracking-check.sh" \
  --root "$(git rev-parse --show-toplevel)" --quiet
git diff --check
git submodule status -- refer/git-rep
git ls-files -s -- refer/git-rep
```

当前 `pyqsw` 0.4.1 已包含 `pyqsw.einsum` 单 rank SW 原生移植、`pyqsw.qsw`
（单/多 rank Wilson/Clover/Legacy-MG、LDM/DMA 与 SW-MPI 原生内核、Torch 参考后端）、
PyQCU 兼容公共层（103 lazy exports）、正式随包测试端口 `pyqsw/test/`（`python -m
pyqsw.test --quick`）与非正式 `pyqsw/testing/` 套件、`<switp>` 实测证据；G1–G8、
L24/L32/L48 生产矩阵、19 表 44 图最终实测工作簿与双语七页 RTD（每侧 15 文件：4 配置 +
七节页面 + `guide/*.py` 4 脚本）已收口；本地完整套件当前 115 tests OK（2 skipped），
文档示例门 `python -m pyqsw.testing.docs_examples` 通过。根 `AGENTS.md` 托管块同步
12 维本地规则与已登记例外；对外发布 PyPI/RTD 需用户明确授权。本地 `form-audit.sh`
包装器精确豁免已登记的 RTD 源文件、实测工作簿与本地回归测试位置，通用审计器保持未修改。
