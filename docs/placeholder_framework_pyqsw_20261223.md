# PyQSW 占位框架、占位 PyPI 包与 Read the Docs 准备（2026-12-23）

## 目标

按 PyQCU 的仓库形式与打包约定，在本库搭起可验证的占位框架，并准备发布占位
PyPI 包 `pyqsw` 与占位 Read the Docs 双语站点。本任务只做本地准备与验证；
对外上传/发布属于需用户明确授权的操作，未执行。

## 产物

| 路径 | 内容 |
|---|---|
| `pyproject.toml` | PEP 621 元数据：分发名/导入名 `pyqsw`，版本 `0.0.1`，MIT，Python >=3.9，无第三方运行时依赖，console script `pyqsw`，项目链接（RTD、GitHub、Gitee） |
| `setup.py`、`MANIFEST.in` | setuptools 包发现（排除 `pyqsw/testing`）与 sdist 清单；排除 testing/docs/logs/refer/skills/AGENTS.md 与二进制产物 |
| `LICENSE`、`README.md`、`README.zh-CN.md` | MIT 许可与中英双语项目说明（占位状态、致谢、安装、文档链接、代码托管） |
| `pyqsw/__init__.py`、`pyqsw/__main__.py` | 占位包与 CLI（`--version`、`--json`）；仅暴露 `__version__` |
| `pyqsw/testing/test_placeholder.py` | 不随 sdist 发布的 unittest 骨架（版本同步、CLI） |
| `docs/.gitignore` | 仅忽略 `_build/`，保留 `en/`、`zh/` 站点源文 |
| `docs/en/`、`docs/zh/` | 双语 Sphinx 源：`.readthedocs.yaml`、`conf.py`、`requirements.txt`、`index.rst` 与七节页面（acknowledgements/overview/quickstart/core/auxiliary/install/supplement） |
| `skills/form/scripts/form-audit.sh` | 本地 form 审计包装器：调用通用审计并精确豁免 RTD 站点源文件等已登记例外，校验技能索引 |
| `docs/AGENTS.md`、`AGENTS.md`、`skills/form/SKILL.md` | 文档与打包/发布占位规则同步 |

## 版本同步点

版本号 `0.0.1` 的权威落点为：

- `pyproject.toml` `[project].version`
- `pyqsw/__init__.py` `__version__`
- `docs/en/conf.py`、`docs/zh/conf.py` 的 `release`
- `docs/{en,zh}/overview.md`、`docs/{en,zh}/install.md` 中的版本引用

`README.md` 与 `README.zh-CN.md` 不写死版本号。

## 发布准备状态（外部事实）

- PyPI 名称探测：`https://pypi.org/pypi/pyqsw/json` 返回 HTTP 404，名称 `pyqsw`
  当前未被占用；未上传任何文件。
- Read the Docs 项目 `pyqsw` 已存在（API v3 返回 HTTP 200）；项目名 `PyQSW`，默认
  分支 `main`，仓库 `https://github.com/ZhangXin8069/PyQSW.git`，按语言配置路径
  `docs/en/.readthedocs.yaml`，版本 `latest` 当前 `built=false`。
- 中文翻译 `zh-cn` 需在 Read the Docs 网页侧添加并指定 `docs/zh/.readthedocs.yaml`；
  仓库内无法自证，尚未执行。
- 远端 RTD 构建与 PyPI 上传均未执行，需用户明确授权后进行。

## 验证证据

| 检查 | 命令 | 结果 |
|---|---|---|
| 单元测试 | `python3 -m unittest -v pyqsw.testing.test_placeholder` | 3 tests OK，exit 0 |
| CLI | `python3 -m pyqsw --json` / `--version` | 输出占位信息与 `0.0.1`，exit 0 |
| sdist 构建 | `python3 -m build --sdist` | 成功，`dist/pyqsw-0.0.1.tar.gz` 6087 bytes、19 个 tar 成员 |
| sdist 内容 | `tar tzf dist/pyqsw-0.0.1.tar.gz` 过滤 testing/docs/AGENTS.md/.so/logs/refer/skills；`SOURCES.txt` 查 `/home/` | 无禁止成员，无 `/home/` 路径 |
| twine | `python3 -m twine check dist/pyqsw-0.0.1.tar.gz` | `PASSED` |
| 安装复验 | `python3 -m pip install --no-deps --target data/tmp/pyqsw-install-check dist/pyqsw-0.0.1.tar.gz` 后导入 | 导入成功，版本 `0.0.1` |
| 英文站点 | `python3 -m sphinx -E -b html -d data/release_check/doctrees-en-final -W docs/en data/release_check/sphinx-en-final` | exit 0，生成 `index.html` |
| 中文站点 | `python3 -m sphinx -E -b html -d data/release_check/doctrees-zh-final -W docs/zh data/release_check/sphinx-zh-final` | exit 0，生成 `index.html` |
| 本地 form 审计 | `bash skills/form/scripts/form-audit.sh`；`bash skills/form/scripts/form-audit.test.sh` | PASS，豁免 9 个已登记例外；包装器回归 PASS |
| 交付闸门 | `form-data-tracking-check.sh --root . --quiet`；`git diff --cached --check` | exit 0 |

## 限制与后续

- 当前仅占位包：无任何物理算子、求解器或端口实现；`0.0.1` 仅为占位版本。
- 尚未执行 `git commit`/`git push`；对外发布（PyPI 上传、RTD 远程构建、`zh-cn`
  翻译配置）需用户明确授权，且凭据只从环境变量读取、不写入仓库。
- 发布版本变更时需同步上述版本落点并重跑 sdist/twine/双站 Sphinx/form 审计。
