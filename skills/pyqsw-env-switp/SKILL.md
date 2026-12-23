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

- **已通过本地 `screen` 会话 `75946.sw` 进入 switp 登录节点 `sw_hpc_186`**（2026-12-23
  只读实测；会话内已有一条到 JumpServer 的已登录 SSH，未新建 SSH 通道）。登录节点实测
  事实与未初始化的队列状态见 [`references/environment-facts.md`](references/environment-facts.md)。
- **登录方式**：本地直连 JumpServer SSH 网关（`<switp-login-id>@<switp-host>`，密码以
  `<switp-password>` 指代）的密码认证曾返回 `Permission denied (password,publickey)`；
  当前可用路径是已登录的 screen 会话 `75946.sw`。不得在仓库/日志/命令示例中写明登录
  id、host/IP、password，只用占位符指代。
- **计算节点**：当前所在 `sw_hpc_186` 是 KVM 虚拟机登录节点（4 vCPU x86_64，CentOS 7）；
  `qload -w` 输出 `These nodes are not inition.`、`bqueues` 输出 `No match record found!`，
  尚无可见队列/未提交过作业。计算节点接入方式据本地 `refer/sw-docs` 为 `bsub -I`
  交互式提交（详见 references，标记“文档记载，待实测”）。
- 已知定位：PyQSW 将 `PyQCU`（多 rank）、`PyQCD`（主要为 `pyqcd.einsum`，单 rank）
  与 `refer/BlendingSystem`（本地参考实现）移植到 `switp`（神威 SW 计算环境）。
  SW 计算环境开发指南为本地保密目录 `refer/sw-docs`，只能本地查阅；不得复制其内容、
  页面或目录清单到入库文件。

## 登录节点实测摘要（2026-12-23，只读）

- 主机：`sw_hpc_186.qd.sw`；OS：CentOS Linux 7.7.1908 (Core)；
  内核：`Linux 3.10.0-862.14.4.el7.sw.x86_64 x86_64`；KVM 虚拟机。
- CPU：4 vCPU（Intel Xeon Skylake，2200 MHz），约 7.5 GiB 内存；工作目录
  `/home/export/base/shisuan/switp`（GPFS/NFS）。
- Python：`/usr/bin/python` 2.7.5；`python3` 不在默认 PATH（`/usr/sw/swpython*` 存在，
  文档记载需先 source `use-swpython`）。
- 编译/MPI：`gcc/g++/gfortran` 4.8.5；`mpicc/mpicxx` 位于 `/usr/sw/mpi/mpi_current/bin`
  （`mpicc -show` 指向 `swgcc`）；`cmake` 3.23.0-rc3；`mpirun`、`python3`、`module`、
  `sbatch/squeue/srun/nvcc/swcc` 不在默认 PATH。
- SW 编译器：`swgcc/swg++/swgfortran/sw9gcc` 位于
  `/usr/sw/swgcc/swgcc710-tools-SEA-1307/usr/bin/`；`swgcc -dumpversion` = `7.1.0`，
  `-dumpmachine` = `sw_64sw6a-sunway-linux-gnu`；`swacc/swaCC/swafort` 版本 `2.7.0`，
  `swacc/swafort` 位于 `/usr/sw/SACA/bin_for_SACA/`，`swaCC` 位于 `/usr/bin/swaCC`；
  `ccc` 位于 `/usr/sw/ccc/ccc-install-9A/bin/ccc`（`-dumpversion` 返回 `no input file!`，
  版本未取得）。`sw7gcc` 仅在 `/usr/sw/swgcc/swgcc710-tools-599/usr/bin/sw7gcc`，
  非默认 PATH。
- 作业命令：`bsub`、`qload`、`bjobs`、`bkill`、`bqueues` 存在；`bsub -V` 为
  `COMMAND-1.0(release1 build1301 for sw cluster)`。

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
6. **会话边界**：只复用已登录的 screen 会话（如 `75946.sw`）；不新建 SSH/SCP/SFTP/nc
   通道、不传输文件/密钥、不修改远端 `authorized_keys` 或其他安全配置。JumpServer
   网关认证在网关侧，目标机 `authorized_keys` 不能绕过网关密码认证。

## 待首次实测清单

| 项目 | 状态 |
|---|---|
| 登录节点环境（OS/CPU/工具链） | 已实测（2026-12-23，见 references） |
| 计算环境/计算节点与分区 | 待实测（当前登录节点无可见队列） |
| 作业调度器与资源申请约定 | 命令已确认存在（bsub/qload）；提交待实测 |
| CPU/加速器架构与编程模型 | 计算节点待实测；登录节点为 x86_64 KVM |
| 编译器、MPI、数学库 | 登录节点已实测（gcc 4.8.5、swgcc 7.1.0、swacc 2.7.0、mpicc/mpicxx）；计算节点待实测 |
| Python 解释器与依赖包 | 默认 `/usr/bin/python` 2.7.5；swpython 环境待实测 |
| 环境变量与模块加载约定 | 登录节点 PATH/LD_LIBRARY_PATH 已记录；无 module 命令 |
| 构建入口与作业模板 | 待实测（文档记载 bsub -I 示例） |
| 冒烟与回归验证命令 | 待实测 |

## 工作流程

1. 阅读本技能与本地 SW 环境开发指南（仅本地），确认本次目标与验收标准。
2. 在 switp 上运行最小只读探针（版本、设备、环境变量），保存完整命令、退出码与输出。
3. 将结果按模板写入 `references/environment-facts.md`；需要脚本时放入 `scripts/` 并在
   `SKILL.md` 或 `AGENTS.md` 中声明。
4. 用实测结果更新“硬约束”和“待首次实测清单”，附证据位置；未验证项保持“待实测”。
5. 跨任务复用前重新核实环境；不把旧结论直接套用到不同节点或配置。
