# AGENTS.md — skills/form/scripts

本地 form 审计包装脚本。

- `form-audit.sh`：调用 configure 通用审计器，仅过滤根 `AGENTS.md` 已登记的本地例外
  （`docs/{en,zh}` 的 RTD 站点源文件），并校验 `skills/` 的索引计数与 frontmatter。
- `form-audit.test.sh`：调用 `form-audit.sh` 并断言输出 `PASS:`；与实现同目录保留。
- 修改任一脚本后运行 `bash -n` 与 `bash skills/form/scripts/form-audit.test.sh`。
