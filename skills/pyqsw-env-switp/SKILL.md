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

- **默认接入方式（2026-12-24 用户指定）**：`~screen接管:[1997.sw,75946.sw]`。
  `screen -ls` 显示两个本地会话均 `Attached`，窗口前台为远端登录节点 `sw_hpc_186`
  的 shell 提示符 `[switp@sw_hpc_186 ~]$`（2026-12-24 实测）；通过 screen 技能逐行
  注入并回读，不新建 SSH 通道。登录节点实测事实见
  [`references/environment-facts.md`](references/environment-facts.md)。
- **保活硬性要求**：始终保活 `1997.sw` 与 `75946.sw`，使用
  `~/configure/skills/screen/scripts/screen-keepalive.sh` 以 20s 间隔（<30s）在
  Attached + 静态 + 提示符闸门通过时注入 `ls`，避免 600s 空闲超时导致 SSH 断联；
  当前状态文件与日志位于 `data/tmp/screen-keepalive/`。若前台被 `top` 等全屏程序
  占用，先按 screen 技能发送 `q` 恢复提示符，再确认保活注入。
- **直接 SSH 状态**：本地直连 JumpServer SSH 网关（`<switp-login-id>@<switp-host>`，
  密码以 `<switp-password>` / `<switp-second-password>` 指代）在 2026-12-23 旧凭据与
  2026-12-24 多组新凭据两次口令测试中均返回 `Permission denied`，当前不作为默认接入。
  不得在仓库/日志/命令示例中写明登录 id、host/IP、password，只用占位符指代。
- **SW 原生后端经验（2026-12-24 实测）**：`swgcc` 7.1.0 的主从混合共享库应分别用
  `-mhost`/`-mslave` 编译再用 `-mdynamic -shared` 链接（`-mhybrid -shared` 会报
  `gp-relative relocation against dynamic symbol __pagesize`，`-mhybrid_dynamic`
  不被 swgcc 7.1.0 识别）；Python 3.10 的 SWPyTorch 进程可通过 ctypes 加载并调用
  `athread_spawn` 驱动 64 个从核。`pyqsw.einsum` 的 slave 内核改用 LDM + CRTS DMA
  分块 GEMM 后，计算节点实测 f64 256³/512³ 分别为 opt_einsum 的约 45×/1141×，
  c128 128³/256³ 约 4×/209×；`cpp/qsw` Wilson dslash 在 8³×16 c128 上约 8.8ms，
  对比同环境可由 torch host 路径运行的 torch-qsw 约 1.05s，约 119×；4⁴ c128 奇偶
  Schur BiCGStab 22 迭代约 42ms。`pyqsw.qsw` 现已支持 MPI 多 rank（2/4 rank 计算节点
  实测 dslash rel≤2e-16、求解器真残差≤2e-10）：Python 必须由 `bsub` 直接作为
  `-n N` MPE 任务启动（不能经 shell 包装脚本，否则 `MPI_Init` SIGSEGV）；共享库内
  应通过 `dlopen("libmpi.so.0")` 绑定 MPI，直接链接 libmpi 会破坏 slave section
  导致 CPE 异常（详见 `references/environment-facts.md`）。
- **计算节点架构（2026-12-24 实测）**：计算节点 Job `11781009`（`mn065`，`hostname`
  `vn021505`）输出 `uname -m=sw_64`，`/proc/cpuinfo` 显示 `cpu arch : sw_64`、
  `cpu revision : sw39000`、`cpus active : 6`、`mpe frequency 2100 MHz` /
  `spe frequency 2250 MHz`；计算节点无 `lscpu`（`/usr/bin/lscpu` 不存在）。登录节点
  `sw_hpc_186` 的 x86_64 仅作前端，计算节点是 **SW39000 神威众核架构**。
- **Python/AI 环境（2026-12-24 实测，用户决策统一用 SWPyTorch）**：SW 编译器需先
  `source /usr/sw/SACA/setenv-All-SACA`；放弃独立基础 SWPython（Python 3.6.8），
  统一使用 SWPyTorch 1.13 自带的 SWPython 3.10 环境：
  `source /home/export/online1/share/swpytorch1.13/setenv-swpython` 与
  `source /home/export/online1/share/swpytorch1.13/setenv-swpytorch`。计算节点实测
  Python 3.10.0、numpy 1.23.4、scipy 1.9.3、h5py 3.11.0、torch 1.13.0a0+gitef93c4b、
  opt_einsum 3.3.0、Cython 0.29.32。当前环境下同时设置
  `STASK_MALLOC_CROSS=1`/`BA_SIZE_GB=50` 与 `-cross_size 60000` 会导致
  `athread_init` 分配 stask data 12000MB 失败；不设置该组跨段变量、用
  `bsub -q q_sw_expr -shared -akernel -n 1 -cgsp 64 -share_size 2048 ...` 可启动
  Python 3.10 并完成 numpy 运算。**torch 张量算子可用配置（2026-12-24 实测）**：
  导入 torch 本身约需数十秒；默认 SWTensor 从核算子直接运行会卡住，设置
  `SWDNN=OFF` 并把全部 `SWTensor` 算子写入 `SWT_BLACKLIST`（含 `add/sub/mul/...
  batched_mm` 等）后，torch 主机算子（`from_numpy`、`+`、`transpose`、`roll`、
  `einsum`、`@`、complex64 构造）均可在计算节点完成；`SWTensor` 黑名单和
  `PYTHONPATH` 前插（不能覆盖 torch 的 site-packages）是关键。详见
  `references/environment-facts.md`。
- **计算节点/作业队列（2026-12-23 14:12 起）**：`qload -w`/`bqueues` 显示 `q_sw_expr`
  `Open:Active`（CONFIG 98 / IDLE 77 等）；已成功用 `bsub` 提交并完成 3 个实机作业
  （11749330 SIMD PASS、11750569 并行 C PASS、11751009 OpenACC PASS，均 DONE）。
  `bsub` 的当前目录与 `-o` 输出路径必须在 `$HOME/online`
  （`/home/export/online1/mdt00/shisuan/switp`）等在线文件系统，不能在 GPFS 基座家目录；
  `-np 64` 被调度器判为非法值。`swacc` 需补 `-I <swgcc internal include>` 才能编译，
  OpenACC 运行需 `bsub -b`。详见 `references/environment-facts.md`。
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
- 作业系统实测（14:12 起）：`q_sw_expr` 可提交；需 `cd "$HOME/online/..."` 且 `-o`
  位于该在线文件系统；输出日志在作业 DONE 后数秒才生成。实测作业：
  11749330 `simd_vector_add` PASS、11750569 `ccc_shared_sum` PASS、
  11751009 `openacc_vector_add` PASS。

## 硬约束

1. **只记录实测**：每条环境事实必须来自在当前 switp 环境实际运行的命令，写明
   日期/节点、命令、退出码、关键输出与结论；未运行项一律标记“待实测”，禁止猜测
   编译器、MPI、数学库、调度器、模块名、路径或版本号。
2. **保密资料与凭据不入库**：本地 `refer/sw-docs` 开发指南与 `refer/BlendingSystem` 等
   本地保密资料只在本地查阅或使用；不把其原文、页面截图、目录清单或数据写入 `skills/`、
   `docs/`、`logs/` 或其他入库文件。SSH 登录 id、host/IP、password 一律只使用占位符
   `<switp-login-id>`、`<switp-host>`、`<switp-password>`、`<switp-second-password>`
   指代，禁止明文写入仓库、日志、命令示例或报告中。
3. **验证先于结论**：环境配置改动后运行最小构建/冒烟命令并保留退出码；跳过或未运行项
   须注明 SKIP 与原因，不得把未验证项写成通过。
4. **经验可复用**：首次实测得到的环境事实与陷阱写入
   [`references/environment-facts.md`](references/environment-facts.md)，可复用脚本或作业
   模板放 `references/` 或 `scripts/`，并在本文件顶部补充硬约束摘要。
5. **先读后做**：任何涉及 switp 的构建、运行或移植任务，先阅读本技能与该任务的
   参考子库/本地开发指南，再动手。
6. **默认接入与 screen 保活**：默认接入方式固定为 `~screen接管:[1997.sw,75946.sw]`；
   始终保活这两个 screen 会话（后台 `screen-keepalive.sh`，间隔 <30s，先过 Attached/
   静态/提示符闸门再注入 `ls`），避免 600s 空闲超时导致 SSH 断联；全屏阻塞（如 `top`）
   先按 screen 技能恢复提示符；会话名/PID 变化时重新 `screen -ls` 解析并恢复保活。
   不新建 SSH/SCP/SFTP/nc 通道、不传输文件/密钥、不修改远端 `authorized_keys` 或其他
   安全配置。仅在用户明确要求/授权时可按用户给出的方式尝试直连 SSH 登录（只做认证/
   只读验证，仍不传输保密内容、不修改安全配置）。JumpServer 网关认证在网关侧，目标机
   `authorized_keys` 不能绕过网关密码认证。

## 待首次实测清单

| 项目 | 状态 |
|---|---|
| 登录节点环境（OS/CPU/工具链） | 已实测（2026-12-23，见 references） |
| 计算环境/节点与分区 | 登录节点 `sw_hpc_186` 已实测；计算节点作业已提交成功 |
| 作业调度器与资源申请约定 | 已实测：`q_sw_expr` Open:Active；cwd/`-o` 用 `$HOME/online`；`-np 64` 非法 |
| CPU/加速器架构与编程模型 | 登录节点 x86_64 KVM；计算节点实测 `sw_64` / `sw39000`（`cpus active=6`，无 `lscpu`）；`-cgsp 64` 作业已验证 3 个实例 PASS |
| 编译器、MPI、数学库 | 已实测：`swgcc 7.1.0` 编译、`swacc` 需 include 路径、`ccc` 编译；MPI 应用待实测 |
| Python 解释器与依赖包 | 默认 `/usr/bin/python` 2.7.5；swpython 环境待实测 |
| 环境变量与模块加载约定 | 登录节点 PATH/LD_LIBRARY_PATH 已记录；需 `source /usr/sw/SACA/setenv-All-SACA` 补工具链环境 |
| 构建入口与作业模板 | 已实测 SIMD/OpenACC/并行C 三个实例；主从核/对象存储实例待实测 |
| 冒烟与回归验证命令 | 已实测：`bsub -o ... -q q_sw_expr ...` 三个实例 PASS |

## 工作流程

1. 阅读本技能与本地 SW 环境开发指南（仅本地），确认本次目标与验收标准。
2. 默认通过 `~screen接管:[1997.sw,75946.sw]` 接入：核实两个会话 `Attached` 且末行为
   提示符，确认/启动 20s 后台保活后，再在 switp 上运行最小只读探针（版本、设备、
   环境变量），保存完整命令、退出码与输出。
3. 将结果按模板写入 `references/environment-facts.md`；需要脚本时放入 `scripts/` 并在
   `SKILL.md` 或 `AGENTS.md` 中声明。
4. 用实测结果更新“硬约束”和“待首次实测清单”，附证据位置；未验证项保持“待实测”。
5. 跨任务复用前重新核实环境；不把旧结论直接套用到不同节点或配置。
