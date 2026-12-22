---
name: pyqsw-env-switp
description: |
  当在 switp（神威 SW 计算环境）上配置、构建、运行、调试或移植 PyQSW、PyQCU、
  PyQCD（主要为 pyqcd.einsum）或 `refer/` 本地参考实现，或需要记录、复用 SW
  环境约定与实测经验时使用。
metadata:
  openclaw:
    emoji: 🖥️
---

# pyqsw-env-switp — 神威 SW（switp）环境配置与经验

## 状态

- **首次登录尝试（2026-12-23）**：通过本地保密登录方式连接 JumpServer SSH 网关
  （`<switp-login-id>@<switp-host>`，密码以 `<switp-password>` 指代）。网关可达，
  服务端软件版本为 `JumpServer`，可用认证方法为 `password,publickey`；使用所给
  密码认证被拒（`Permission denied (password,publickey)`），未进入 switp 主机。
  尚未在 switp 主机内执行任何命令，无主机内实测数据；所有环境项仍为“待实测”。
  待核实登录凭据/认证方式后继续；细节见
  [`references/environment-facts.md`](references/environment-facts.md)。
- 已知定位：PyQSW 将 `PyQCU`（多 rank）、`PyQCD`（主要为 `pyqcd.einsum`，单 rank）
  与 `refer/BlendingSystem`（本地参考实现）移植到 `switp`（神威 SW 计算环境）。
  SW 计算环境开发指南为本地保密目录 `refer/sw-docs`，只能本地查阅；不得复制其内容、
  页面或目录清单到入库文件。

## 硬约束

1. **只记录实测**：每条环境事实必须来自在当前 switp 环境实际运行的命令，写明
   日期/节点、命令、退出码、关键输出与结论；未运行项一律标记“待实测”，禁止猜测
   编译器、MPI、数学库、调度器、模块名、路径或版本号。
2. **保密资料与凭据不入库**：本地 `refer/sw-docs` 开发指南与 `refer/BlendingSystem` 等
   本地保密资料只在本地查阅或使用；不把其原文、页面截图、目录清单或数据写入 `skills/`、
   `docs/`、`logs/` 或其他入库文件。SSH 登录 id、host/IP、password 一律只使用占位符
   `<switp-login-id>`、`<switp-host>`、`<switp-password>` 指代，禁止明文写入仓库、
   日志、命令示例或报告中。
3. **验证先于结论**：环境配置改动后运行最小构建/冒烟命令并保留退出码；跳过或未运行项
   须注明 SKIP 与原因，不得把未验证项写成通过。
4. **经验可复用**：首次实测得到的环境事实与陷阱写入
   [`references/environment-facts.md`](references/environment-facts.md)，可复用脚本或作业
   模板放 `references/` 或 `scripts/`，并在本文件顶部补充硬约束摘要。
5. **先读后做**：任何涉及 switp 的构建、运行或移植任务，先阅读本技能与该任务的
   参考子库/本地开发指南，再动手。

## 待首次实测清单

| 项目 | 状态 |
|---|---|
| 计算环境/节点与分区 | 待实测 |
| 作业调度器与资源申请约定 | 待实测 |
| CPU/加速器架构与编程模型 | 待实测 |
| 编译器、MPI、数学库 | 待实测 |
| Python 解释器与依赖包 | 待实测 |
| 环境变量与模块加载约定 | 待实测 |
| 构建入口与作业模板 | 待实测 |
| 冒烟与回归验证命令 | 待实测 |

## 工作流程

1. 阅读本技能与本地 SW 环境开发指南（仅本地），确认本次目标与验收标准。
2. 在 switp 上运行最小只读探针（版本、设备、环境变量），保存完整命令、退出码与输出。
3. 将结果按模板写入 `references/environment-facts.md`；需要脚本时放入 `scripts/` 并在
   `SKILL.md` 或 `AGENTS.md` 中声明。
4. 用实测结果更新“硬约束”和“待首次实测清单”，附证据位置；未验证项保持“待实测”。
5. 跨任务复用前重新核实环境；不把旧结论直接套用到不同节点或配置。
