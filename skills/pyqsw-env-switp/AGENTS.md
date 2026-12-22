# AGENTS.md — pyqsw-env-switp

switp（SW 神威计算环境）环境配置、约定与实测经验技能。

- 规范全文：`SKILL.md`（frontmatter `description` 为触发依据）。
- **硬边界 1**：只写实测；未运行项标“待实测”，不编造命令、路径、模块名或版本号。
- **硬边界 2**：SW 环境开发指南位于本地保密目录 `refer/sw-docs`，`refer/BlendingSystem`
  等 `refer/` 非 `git-rep` 目录为本地保密资料；只本地查阅，禁止把其内容、文件清单或数据
  复制进本技能或其他入库文件。
- **硬边界 3**：首次配置先做最小只读探针，把命令、退出码、输出写入
  `references/environment-facts.md` 后再更新 `SKILL.md` 硬约束。
- 文件：`references/environment-facts.md`（当前为待实测模板，禁止填入推测值）。
