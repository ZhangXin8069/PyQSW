# AGENTS.md — refer

参考实现与本地保密资料目录。

## 组成与边界

- `refer/git-rep/`：公开参考 Git 子库（submodule），当前包含 `PyQCU` 与 `PyQCD`。
  来源、固定提交、用途与致谢见 `refer/git-rep/README.md`。子库工作树只读，不修改
  上游文件；本库对子库的分析文档统一放在 `refer/git-rep/docs/`。
- **保密边界（硬性）**：`refer/` 下除 `refer/git-rep/` 与 `AGENTS.md` 外的全部子目录和
  文件均为保密本地资料（包含本地参考实现 `refer/BlendingSystem` 与 SW 计算环境开发指南
  `refer/sw-docs` 等），只保留在工作区，禁止入库、上传、推送，也禁止在 `docs/`、`logs/`、
  `skills/` 或提交说明中写入其文档内容或数据。根 `.gitignore` 的第 7 节已将其屏蔽，
  不得修改该规则或用 `git add -f` 绕过；允许在项目文档中作为本地路径引用。

## 检查

```bash
git status --short -- refer
git check-ignore -v refer/<local-secret-path>   # 非 git-rep 路径应命中忽略规则
git submodule status -- refer/git-rep
```
