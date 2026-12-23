# 补充

## 仓库布局

- `pyqsw/` — 包与命令行入口（含 `einsum/`、`qsw/` 模块）。
- `cpp/` — 神威 SW64 原生后端 C 源码（`cpp/einsum`、`cpp/qsw`）。
- `pyqsw/testing/` — 不随源发行包发布的测试。
- `docs/en/`、`docs/zh/` — Read the Docs 双语 Sphinx 源文。
- `skills/` — 项目技能（`form`、`pyqsw-env-switp`）。
- `refer/git-rep/` — 固定的公开参考 submodule。
- `logs/` — 任务日志与阶段报告。

## 发行与文档配置

发行配置由 `pyproject.toml`、`setup.py` 与 `MANIFEST.in` 组成。两个文档站点通过
`docs/en/.readthedocs.yaml` 与 `docs/zh/.readthedocs.yaml` 按语言分别配置；仓库根
刻意不设 `.readthedocs.yaml`。Read the Docs 项目 slug 为 `pyqsw`，中文翻译在
Read the Docs 网页界面添加。

## 版本同步

发布版本变更时，同步更新 `pyproject.toml`、`pyqsw/__init__.py`、
`docs/en/conf.py` 与 `docs/zh/conf.py`，以及 `overview.md` 与 `install.md` 中的
版本引用。

## 许可证

MIT。
