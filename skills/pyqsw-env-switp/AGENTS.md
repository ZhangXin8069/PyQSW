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
  `<switp-login-id>`、`<switp-host>`、`<switp-password>`、`<switp-second-password>`
  指代；禁止明文写入任何入库文件、日志或输出。
- **硬边界 5（默认接入与 screen 保活）**：默认接入方式为 `~screen接管:[1997.sw,75946.sw]`；
  始终运行 screen 后台保活（`screen-keepalive.sh`，间隔 <30s，闸门通过后注入 `ls`），
  避免 600s 空闲超时导致 SSH 断联；不新建 SSH 通道、不传文件/密钥、不改远端
  `authorized_keys` 等安全配置；仅在用户明确要求/授权时可按用户给出的方式做直连 SSH
  登录尝试（只做认证/只读验证）。目标机 authorized_keys 不能绕过 JumpServer 网关认证。
- 文件：`references/measurement-history.md`（登录节点摘要、工作流程与逐日实测归档，
  由 SKILL.md 按 <500 行约定拆分）；`references/environment-facts.md`（已记录 2026-12-23 登录节点实测事实、
  2026-12-24 计算节点架构实测 `sw_64`/`sw39000` 与无 `lscpu`、SWPython/SWPyTorch
  环境配置与验证、计算节点作业实测、JumpServer 登录重试、默认 screen 接入与保活、
  `bsub` 文档接入方式与队列状态、SWPyTorch 主机算子 blacklist 配置与 `pyqsw.qsw`
  SW 原生 dslash/求解器实测、SW MPI 多 rank 启动规则与 dlopen 绑定经验）。
