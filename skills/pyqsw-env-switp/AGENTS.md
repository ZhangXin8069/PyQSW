# AGENTS.md — pyqsw-env-switp

switp（SW 神威计算环境）环境配置、约定与实测经验技能。

- 规范全文：`SKILL.md`（frontmatter `description` 为触发依据）。
- **硬边界 1**：只写实测；未运行项标“待实测”，不编造命令、路径、模块名或版本号。
- **硬边界 2**：SW 环境开发指南位于本地保密目录 `refer/sw-docs`，`refer/BlendingSystem`
  等 `refer/` 非 `git-rep` 目录为本地保密资料；只本地查阅，禁止把其内容、文件清单或数据
  复制进本技能或其他入库文件。
- **硬边界 3**：首次配置先做最小只读探针，把命令、退出码、输出写入
  `references/environment-facts.md` 后再更新 `SKILL.md` 硬约束。
- **硬边界 4（凭据脱敏）**：SSH 登录 id、host/IP、password 只用占位符
  `<switp-login-id>`、`<switp-host>`、`<switp-password>` 指代；禁止明文写入任何入库文件、
  日志或输出。
- **硬边界 5（会话边界）**：只复用已有 screen 会话，不新建 SSH 通道、不传文件/密钥、
  不改远端 `authorized_keys` 等安全配置；目标机 authorized_keys 不能绕过 JumpServer
  网关认证。
- 文件：`references/environment-facts.md`（已记录 2026-12-23 登录节点实测事实、
  JumpServer 登录尝试、`bsub` 文档接入方式与本机队列状态；计算节点环境待实测）。
