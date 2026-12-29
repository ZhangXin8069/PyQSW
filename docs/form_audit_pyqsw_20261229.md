# PyQSW 形式治理审计（2026-12-29）

## 目标与范围

按 `skills/form/SKILL.md` 与根 `AGENTS.md` 对 PyQSW 全库执行只读形式审计、本地规则同步
和功能复现，并完成 `~form~push~tag` 交付。仓库类型：complex（库名含大写字母）；主导
语言 Python，辅助语言 C++、Bash、Markdown。版本/代码/工作簿/远程 C 库保持不变。

## 审计结论与冲突/例外表

| 对象 | 证据 | 结论 | 处理 |
|---|---|---|---|
| 顶层目录与根入口 | `git ls-files` 仅含白名单顶层目录（`cpp/ data/ docs/ logs/ pyqsw/ refer/ skills/`）和 9 个根入口文件 | 合规 | 保留 |
| 文件与 Agent 规则命名 | 无小写违规、无 `AGENT.md`；所有 agent 规则均为 `AGENTS.md` | 合规 | 保留 |
| 标签边界 | `git grep` 未发现 `stabN/devN/bugN/testN` 进入路径、对象、函数、变量、字段或配置键；仅历史日志/文档/提交/tag 引用 | 合规 | 保留 |
| docs/logs/data | `docs/` 仅正式文档、双语 RTD 源文与已登记工作簿例外；`logs/` 命名全部为 `AGENTS.md` 或 `vYYYYMMDD[HH[MM[SS]]].txt`；`data/` 仅跟踪 `.gitignore`、`AGENTS.md`、`README.md` | 合规 | 保留 |
| 参考子库 | `refer/git-rep/PyQCU`=404fc2d9…、`PyQCD`=69aa7d9e… 均为 `160000` gitlink；`.gitmodules` path/url 与 `refer/git-rep/README.md` 来源/用途/致谢一致；分析文档在 `refer/git-rep/docs/` | 合规 | 保留；子库工作树只读 |
| 本地例外 | RTD 源文 `docs/en|zh` 8 文件、最终工作簿 `docs/PyQSW_final_measurements_20261228.xlsx`、`skills/form/scripts/form-audit.test.sh` | 已在根 AGENTS 与本地包装器逐路径登记 | 包装器审计 PASS（2 个已登记 finding 豁免） |
| 根 AGENTS 托管块 | 用 `form-agents-sync.sh --content data/tmp/form-section.md --check` 校验 | 合规（已是最新） | 更新测试入口后同步 |
| 技能索引 | `skills/AGENTS.md` 计数 2/2，`form` 与 `pyqsw-env-switp` frontmatter/目录一致；env 技能行原“当前为骨架”已过时 | 已整改 | 更新描述 |
| 本地 form 技能状态/验证入口 | `skills/form/SKILL.md` 仍写“其余 PyQCU/PyQCD 入口待扩展”且测试入口缺 `test_pyqcu_compat` | 已整改 | 更新为 0.4.1 实际状态与完整验证入口 |
| 历史标签消息 | 当前 stab61/stab62 已按规范修正（stab63 记录）；更早 `stab0/stab7/8/9/55/60` 存在历史标点/起始格式差异 | 历史证据，未改写已推送旧标签 | 保留；如需统一须另行授权 |

## 改动清单

| 路径 | 改动 |
|---|---|
| `AGENTS.md` | 快速验证改用本地 `skills/form/scripts/form-audit.sh` 包装器并加入 `form-audit.test.sh`；测试入口补 `test_pyqcu_compat` 与 115 tests 状态（托管块内容经 `data/tmp/form-section.md` 同步） |
| `skills/AGENTS.md` | 更新 `pyqsw-env-switp` 索引描述，移除过时的“当前为骨架，待首次实测填充” |
| `skills/form/SKILL.md` | 更新验证入口加入兼容测试，更新当前 `pyqsw 0.4.1` 状态段落（einsum/qsw/兼容层/115 tests/工作簿/RTD） |
| `docs/form_audit_pyqsw_20261229.md` | 本形式审计任务文档（审计表、改动、验证证据、恢复方式） |
| `logs/v20261229130200.txt`、`logs/AGENTS.md`、`logs/v20261228.txt` | 记录本次 `~form` 审计、验证证据与交付状态 |

未修改任何 Python/C++ 代码、公共接口、版本号、工作簿内容或 `cpp/qsw` 生产库；无新增 SW 作业。

## 验证证据

| 检查 | 结果 |
|---|---|
| `bash skills/form/scripts/form-audit.sh --root . --strict` | PASS（2 个技能目录一致，豁免 2 个已登记例外） |
| `bash skills/form/scripts/form-audit.test.sh` | PASS（form-audit wrapper regression） |
| `form-data-tracking-check.sh --quiet` | exit 0 |
| `form-agents-sync.sh --content data/tmp/form-section.md --check` | 状态：已是最新 |
| `form-snapshot-verify.sh --quiet`（configure 通用脚本） | exit 0 |
| `git diff --check` | exit 0 |
| `git submodule status` / `ls-files -s` | PyQCU 404fc2d9…、PyQCD 69aa7d9e…，模式 `160000`，README/docs 合规 |
| `python3 -m unittest ...`（4 模块） | 115 tests OK（2 skipped） |
| `python3 -m pyqsw --json` | version 0.4.1，字段完整 |
| `python3 -m build --sdist` + `twine check dist/pyqsw-*.tar.gz` | 构建成功，各版本 PASSED；0.4.1 sdist 无 docs/logs/refer/skills/testing/workbook/二进制条目（forbidden=0） |
| `sphinx -W` EN/ZH（`data/release_check`） | 双语构建成功 |
| 暂存后 `form-large-files-check.sh` | 通过（限制 10,000,000 字节） |

## 未决项与恢复

- 无未处理的当前格式违规；旧标签消息差异（`stab0/stab7/8/9/55/60`）仅作历史证据保留，
  不擅自改写已推送对象。
- 恢复方式：本次仅文档/日志/技能同步，可用 `git revert <本任务提交>` 恢复；工作簿
  sha256 仍为 `132c39cc980b4043bfdc4d43c8cd105e03c2cd25da54f92762ca5b59325cb1fc`。

## 2026-12-29 补审（~form~push~tag 复跑）

- 通用审计新增 `DOC_INDEX_MISSING` 规则后发现 `docs/form_audit_pyqsw_20261229.md`、
  `docs/form_pyqsw_20261223.md`、`docs/placeholder_framework_pyqsw_20261223.md` 未在
  `docs/AGENTS.md` 索引。
- 整改：`docs/AGENTS.md` 新增“文档索引”表，列出全部已跟踪非 RTD 文档与最终工作簿；
  同步将“docs/AGENTS.md 必须逐项索引 docs 下已跟踪非 RTD 文档”写入根 AGENTS 托管块
  （经 `form-agents-sync.sh --content data/tmp/form-section.md --check` 校验）和本地
  `skills/form/SKILL.md`。
- 复跑结果：`bash skills/form/scripts/form-audit.sh --strict` PASS（2 个技能目录一致，
  豁免 2 个已登记例外）；`form-audit.test.sh` PASS；`form-data-tracking-check.sh --quiet`
  exit 0；`form-agents-sync.sh --check` 最新；`git diff --check` exit 0；本地
  115 tests OK（2 skipped）；`python3 -m pyqsw --json` 0.4.1；其余代码/工作簿/C 库不变。
