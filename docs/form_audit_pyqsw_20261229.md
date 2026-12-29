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

## 2026-12-29 新版 form 12 维覆盖审计与整改（~form[新版]~push~tag）

按更新后的 `configure/skills/form/SKILL.md`（含 `references/scope-coverage.md`）执行
Step 2 强制 12 维覆盖表；本轮完成 12/12 覆盖并整改下列新发现：

### 12 维覆盖表

| 维度 | 适用（simple/complex） | 证据（命令输出或 文件:行号） | 结论（通过/整改/不适用） | 处理 |
|---|---|---|---|---|
| 1 目录与根文件 | simple+complex | `git ls-files` 顶层仅白名单目录（cpp/data/docs/logs/pyqsw/refer/skills）与 9 根文件；`.gitignore` 删除广域 `!*.yaml`，`LICENSE/README*/pyproject/MANIFEST/setup.py/docs/*/.readthedocs.yaml` 逐条显式 `!`；`git check-ignore -v --no-index` 命中对应显式放行行 | 整改后通过 | 精确发布白名单 |
| 2 命名与标签边界 | simple+complex | `form-audit.sh --strict` PASS（2 技能目录，2 豁免）；`git grep` 未发现标签形路径/对象/字段；`tag-chain.sh --check` PASS（67 managed tags）；C ABI 符号核对 `cpp/qsw/include/qsw_abi.h` 65/65 与 `pyqsw/qsw/qsw.py` 同步、`cpp/einsum/include/einsum_define.h` 7/7 与 `pyqsw/einsum/kupl/einsum.py` 同步（0 missing） | 通过 | 保留；历史 tag 标点差异仅记录 |
| 3 代码注释与 docstring | simple+complex | 抽样 `pyqsw/__init__.py:1-31`、`pyqsw/qsw/mrhs.py:1-54` 为英文契约 docstring；新增 `pyqsw/test/*.py`、`docs/*/guide/*.py` 全英文注释；历史 `pyqsw/einsum` 等 49 文件 15,700 行中文注释登记为只读例外（生成物/上游移植，未批量重写） | 整改（历史例外已登记） | 新改代码英文；历史不动 |
| 4 README | simple+complex | `README.md` 173 行 / `README.zh-CN.md` 160 行，章节顺序对应：定位、平台/后端表、致谢、安装、检查（PASS/SKIP/FAIL 语义）、快速 API/布局与最小断言、退出状态/排错、文档、实测、仓库、许可证、文末 For developers；文档/仓库链接存在 | 整改后通过 | 补全用户契约首屏与双表 |
| 5 docs 与 RTD | simple+complex | `docs/en`/`docs/zh` 各 15 跟踪文件（4 配置 + 7 页 + `guide/` 4 脚本）；`index.rst` 七 caption 顺序一致；`conf.py` 字面量不 import 包；`requirements.txt` 两侧一致；`docs/.gitignore` 仅 `_build/`；双语 Python 围栏字节一致；`python3 -m pyqsw.testing.docs_examples` → `ok=10 skipped=12 failed=0`（12 个 SW 原生依赖块标 `# docs-skip`）；`sphinx -W` EN/ZH 成功；`docs/AGENTS.md` 索引齐全 | 整改后通过 | 新增 8 个 guide 脚本、补 assert、同步围栏、文档示例门 |
| 6 skills | simple+complex | `skills/AGENTS.md` 2/2；`form` SKILL 73 行、`pyqsw-env-switp` SKILL 240 行（原 1261 行，已按 <500 行约定拆分 `references/measurement-history.md` 1042 行）；2 技能 frontmatter `name` 匹配、均含 `AGENTS.md`；references/scripts 文件指针覆盖审计 0 missing | 整改后通过 | 拆分 env SKILL 并更新 AGENTS 指针 |
| 7 各类接口 | simple+complex | `python3 -m pyqsw --help`/`--version`/`--json` 退出 0，version 0.4.1；`__all__` 103 lazy exports、6 根门面；`python3 -m pyqsw.test --list/--check/--quick --json` 退出 0（6 cases: 5 PASS/1 SKIP）；C ABI 65/65 与 7/7 同步；`--selftest` 状态/退出码 0/2 语义写入 README | 通过 | 保留并补正式端口 |
| 8 logs 与报告生命周期 | simple+complex | `logs/` 全部命名符合 `vYYYYMMDD[HH[MM[SS]]].txt`/`AGENTS.md`；无 `logs/<tag>/**` 目录；`git show stab65:logs/v20261229133700.txt` 可读；本地沿用时间戳历史台账保留约定，已在根 AGENTS 本地例外登记（历史只读；新日志仍按索引归档） | 通过（本地约定例外已登记） | 不删除历史日志 |
| 9 data 与缓存/凭据 | simple+complex | `git ls-files data` 仅 `.gitignore`/`AGENTS.md`/`README.md`；`form-data-tracking-check.sh --quiet` exit 0；`data/cache/**` 双层忽略；`form-audit` 无凭据/`INLINE_URL_CREDENTIALS` finding | 通过 | 保留 |
| 10 测试 | simple+complex | 新增随 sdist 正式端口 `pyqsw/test/`（stdlib runner，无 pytest、无 `test_*.py`、不 import `pyqsw.testing`；`--check` PASS；`--quick` PASS=5/SKIP=1/FAIL=0/ERROR=0）；非正式 `pyqsw/testing` 4 模块 115 tests OK（2 skipped）；sdist 含 4 个 test 文件且 `pyqsw/testing/` excluded；文档示例门 ok10/skipped12/failed0 | 整改后通过 | 新增正式端口与 docs_examples 门 |
| 11 打包/发布 | simple+complex | `.gitignore` 逐条 release `!` 已核；`python3 -m build --sdist` 0.4.1 tar 233 members；`twine check dist/pyqsw-0.4.1.tar.gz` PASSED；sdist 无 docs/logs/refer/skills/testing/workbook/二进制（forbidden=0）；`SOURCES.txt` 201 行无 `/home/`；0.4.1 发布台账/RTD 记录保留 | 整改后通过 | 修正 wide YAML 白名单并作正/负向 sdist 核验 |
| 12 refer 与 Git 交付 | simple+complex | `git ls-files -s refer/git-rep`：PyQCU/PyQCD 均 `160000` 固定 404fc2d9…/69aa7d9e…；`.gitmodules` path/url 与 `refer/git-rep/README.md` 来源/致谢一致；`submodule status` 正常；`tag-chain.sh --check` PASS 67；`git diff --check` exit0；暂存后 `form-large-files-check.sh` 通过；提交+标签 `stab66` 推送 origin/gitlab 并核验 | 通过 | 保留；基子库只读 |

### 本轮整改与验证摘要

- 整改：`.gitignore` 去除广域 `!*.yaml` 并补逐文件 release 显式白名单；新增双语
  `docs/{en,zh}/guide/{production,mrhs,native_mg,root_facades}.py`（每侧 15 文件）；
  文档 Python 围栏统一字节并修复无 assert 块/标注 SW-only 块；新增
  `pyqsw/testing/docs_examples.py`；新增随包正式测试端口 `pyqsw/test/`；拆分
  `skills/pyqsw-env-switp/SKILL.md` 到 `references/measurement-history.md`（240 行）；
  扩充双语 README 用户契约；`.gitignore` 末尾补充 `**/__pycache__/`、`**/*.py[cod]`、
  `**/.cache/`、`.DS_Store` 最终忽略覆盖；更新根 AGENTS 托管块（docs 索引、正式/非正式
  测试入口、历史注释与 logs 归档本地例外）与 `pyqsw/__init__.py` docstring。
- 验证：`form-audit.sh --strict` PASS；`form-audit.test.sh` PASS；data-tracking/
  form-agents-sync/diff 通过；本地 115 tests OK（2 skipped）；`pyqsw.test` 5 PASS/
  1 SKIP；文档示例门 ok10/skipped12/failed0；Sphinx `-W` EN/ZH 成功；`twine check`
  0.4.1 PASSED、sdist forbidden=0；`tag-chain.sh --check` PASS 67；大文件闸门通过。
- 未决项：历史 `pyqsw/einsum` 中文注释与旧标签标点差异按只读历史例外保留；SW-only
  文档围栏在本机 skip 12 块（需 SW 原生库环境执行）；RTD 线上重建属于外部步骤，
  本地 Sphinx 已通过。
