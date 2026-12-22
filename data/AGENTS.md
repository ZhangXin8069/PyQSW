# AGENTS.md — data

本目录是本地运行时数据与临时工作区（例如 `data/tmp/`）。仓库只跟踪 `.gitignore`、
本文件与 `README.md`；其余内容由根 `.gitignore` 与 `data/.gitignore` 双重忽略，
禁止使用 `git add -f` 强制加入，`data/cache/**` 零例外。

- 临时脚本、下载、运行缓存与会话产物写到 `data/tmp/`，不要写入 `logs/`、`docs/` 或仓库其他位置。
- 提交前运行数据边界检查：

```bash
"$HOME/configure/skills/form/scripts/form-data-tracking-check.sh" \
  --root "$(git rev-parse --show-toplevel)" --quiet
```
