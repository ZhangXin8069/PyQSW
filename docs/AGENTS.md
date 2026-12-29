# AGENTS.md — docs

PyQSW 正式文档与 Read the Docs 双语站点源文目录。`docs/en/` 与 `docs/zh/` 各含
`.readthedocs.yaml`、`conf.py`、`requirements.txt`、`index.rst`、七节页面
（acknowledgements / overview / quickstart / core / auxiliary / install / supplement）
与 `guide/` 下 4 个源码检出脚本（`production.py`、`mrhs.py`、`native_mg.py`、
`root_facades.py`），每侧共 15 个跟踪文件；双语 Python 围栏逐字节一致并通过
`python -m pyqsw.testing.docs_examples`（示例门）。

- RTD 项目 slug 为 `pyqsw`（repo `https://github.com/ZhangXin8069/PyQSW.git`，默认分支 `main`）；
  英文配置路径 `docs/en/.readthedocs.yaml`，中文配置 `docs/zh/.readthedocs.yaml` 在 RTD
  网页按语言指定并添加 `zh-cn` 翻译。仓库根不设 `.readthedocs.yaml`。
- `docs/.gitignore` 只忽略 `_build/`，必须保留 `en/`、`zh/` 源文。
- 站点内容与 PyQCU Read the Docs 七页结构完全对齐：实用完整脚本内联在
  quickstart/core/auxiliary，不再保留日志堆积式的 `synchronization.md`（已删除）；
  每页的 backend/参数/LDM/排错说明以 PyQSW 实际接口为准（`qsw`/`torch` 生产与参考，
  CUDA/KUPL/strict-MG 等明确 N/A）。
- 最终实测汇总工作簿存放在 `docs/PyQSW_final_measurements_20261228.xlsx`（含性能图表与
  LIME gauge 产生信息），不进 sdist；临时探针与构建输出只能写 `data/tmp/`。
- 文件名使用内容或目的领域名称，不使用 Git 标签名；不放入运行日志、临时产物或 `refer/`
  下的保密资料。参考子库分析文档保存到 `refer/git-rep/docs/`，不放在本目录。

## 文档索引

`docs/` 下全部已跟踪的非 RTD 文档在此索引；新增/删除文档时同步维护本表。

| 文件 | 说明 |
|---|---|
| `docs/form_pyqsw_20261223.md` | PyQSW 形式继承与参考子库初始化记录（2026-12-23） |
| `docs/placeholder_framework_pyqsw_20261223.md` | 占位框架、占位包与双语 RTD 配置记录（2026-12-23） |
| `docs/form_audit_pyqsw_20261229.md` | 形式治理审计、整改与验证证据（2026-12-29） |
| `docs/PyQSW_final_measurements_20261228.xlsx` | 最终实测工作簿（19 表 44 图 + LIME gauge 产生信息；受登记例外保护，不进 sdist） |

## 构建检查

```bash
sphinx-build -W -b html docs/en docs/en/_build/html
sphinx-build -W -b html docs/zh docs/zh/_build/html
```

文档源文只用 `docs/en/`、`docs/zh/`；修改后需同步检查版本同步点与 form/data/large-file
审计，对外 RTD 发布仍按用户明确授权执行。
