# AGENTS.md — docs

PyQSW 正式文档与 Read the Docs 双语站点源文目录。`docs/en/` 与 `docs/zh/` 各含
`.readthedocs.yaml`、`conf.py`、`requirements.txt`、`index.rst` 及七节页面
（acknowledgements / overview / quickstart / core / auxiliary / install / supplement）。

- RTD 项目 slug 为 `pyqsw`（repo `https://github.com/ZhangXin8069/PyQSW.git`，默认分支 `main`）；
  英文配置路径 `docs/en/.readthedocs.yaml`，中文配置 `docs/zh/.readthedocs.yaml` 在 RTD
  网页按语言指定并添加 `zh-cn` 翻译。仓库根不设 `.readthedocs.yaml`。
- `docs/.gitignore` 只忽略 `_build/`，必须保留 `en/`、`zh/` 源文。
- 文件名使用内容或目的领域名称，不使用 Git 标签名；不放入运行日志、临时产物或 `refer/`
  下的保密资料。参考子库分析文档保存到 `refer/git-rep/docs/`，不放在本目录。
