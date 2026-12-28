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
  导致 CPE 异常（详见 `references/environment-facts.md`）。从核使用
  `sin/cos/acos/sqrt/pow/log` 需链接 `-lm -lm_slave`（`make.sh` 自动检测），实测该
  链接不会破坏 slave section；`pyqsw.qsw` 已补充 3D Laplacian、Stout、Gauss
  （单/多 rank）与单 rank Clover 构造/求逆/Dslash/Dirac/BiCGStab 入口，计算节点实测
  4⁴ c128 Stout ~1.68ms/step、Clover make+inv ~2.3ms、Clover BiCGStab 7 it ~18.5ms
  （真残差 6.7e-9），Gauss 2 rank 与全局单 rank 场逐位一致。**LDM/DMA 高带宽内核**
  （2026-12-24 08:10 起）：从核私有 96KiB LDM 池 + `CRTS_dma_get/put_stride` 分块搬运，
  Wilson dslash（含 SU(3) 6-complex gauge 还原）、向量更新/点积、Clover apply（6×6
  block-diag 快路径）已 LDM 化，8³×16 c128 dslash 8.84ms→1.65ms（约 5.35×）；多 rank
  phase2 dslash 也走 LDM（2 rank x/t rel≈2e-16、BiCG rel≈7e-11）。单 rank Stout 也已
  LDM/DMA 化（`qsw_stout_ldm.h`，中心 gauge 72 行 + staple/邻块矩阵驻留 LDM）：
  8³×16 c128 75.87ms→32.90ms（2.31×）、16³×32 c128 1365.27ms→525.34ms（2.60×，同节点
  Job `11803140`/`11803177`）。Clover 构造也已 LDM/DMA 化（`qsw_clover_make_ldm.h`）：
  16³×32 c128 785.8ms→223.4ms（3.52×，Job `11803697`/`11803814`）。Gauss 规范场生成也
  已 LDM/DMA 输出化（`qsw_gauss_ldm.h`）：16³×32 c128 440.58ms→248.33ms（1.77×，
  Job `11804225`/`11804332`），2 rank 与全局单 rank 场 maxdiff=0（Job `11804380`）。
  MG coarse dslash 也已 LDM/DMA 化（`qsw_mg_coarse_dslash_ldm.h`）：E=8 8³×8 c128
  35.10→7.71ms（4.55×）、E=24 4³×16 c128 66.38→8.20ms（8.10×，Job
  `11804993`/`11805079`）。新增 `applyMultigridCoarseDslashWideQsw`（33-point coarse
  MG 算子，sitting+8 nn+24 diag；`qsw_mg_coarse_wide_ldm.h`）：SW Job `11811291` rel
  c128=4.822e-16/c64=1.064e-7。新增 `applyMultigridACoarseSolveQsw`（coarse A BiCGStab，
  返回迭代数，hop_diag 可空）：SW Job `11811913` c128 20 it rel=5.543e-9、c64 21 it
  rel=4.058e-7。新增 `applyMultigridPhysicalProlongQsw/RestrictQsw`（物理坐标 A-MG
  传递，null blocked/fine physical 布局，互伴随；现复用 Strict-MG parity LDM/DMA
  kernel）：SW Job `11817465` c128 adj=2.084e-15 / c64 6.981e-6，8³×8→4³×4
  c128 prolong 2.050ms/restrict 4.663ms、c64 1.792/4.474ms（旧 scalar Job
  `11812710` c128 adj=1.713e-16 / c64 2.056e-7）。新增 `applyMultigridBuildNullVectorsQsw`
  （随机列 + Clover BiCGStab + local CGS2 多轮逆迭代）：SW Job `11813343` c128
  Gram=6.661e-16 / c64 6.148e-9。新增 `applyMultigridStrictRestrictQsw`/
  `applyMultigridStrictProLongQsw`（Strict-MG 单 parity 传递，LDM/DMA）：SW Job
  `11814566` c128 prolong 3.972e-15/restrict 4.278e-14/adj 1.331e-14、c64
  prolong 2.861e-6/restrict 1.919e-5，8³×8→4³×4 E=8 e=12 c128 双 parity
  prolong 2.388ms/restrict 5.015ms。新增 `applyMultigridStrictCoarseQsw`（Strict 粗
  网格 hopping，LDM/DMA）：SW Job `11815078` c128 err≤2.842e-14、c64 err≤7.689e-6，
  E=8 4³×4 c128 0.811ms、c64 0.739ms（非 MPI 单 rank）。新增
  `applyMultigridStrictPrepareQsw`/`ReconstructQsw`/`MatPCQsw`（Strict 奇偶
  onsite/join/hopping LDM/DMA）：SW Job `11815963` c128 err≤1.146e-13、c64
  err≤2.158e-5，E=8 4³×4 matpc/prep/rec c128 1.016/0.955/0.949ms、c64
  0.935/0.850/0.879ms。新增 Clover MG 生命周期入口（`applyCloverMultigridQsw`/
  `verifyCloverMultigridQsw`/`PreconditionerInitQsw`/`PreconditionerQsw`/
  `GroupSolveQsw`/`MultiRhsQsw`/`PreconditionerEndQsw`，当前委托 Clover
  BiCGStab，未做粗层加速）：SW Job `11818042` c128/c64 solve/verify/precond/
  group/multirhs 全部一致（maxdiff=0、verify=0），c128 4⁴ 17.869ms、c64
  14.783ms。补齐上游剩余 6 个 ABI 的 fail-closed stub（BuildTransition/
  BuildStencilLocal/StrictInit/StrictVCycle/StrictFgmres=4，StrictEnd=0），
  ABI 符号表面 51/51；随后逐个替换为真实实现：`applyMultigridBuildStencilLocalQsw`
  本地 33-point Galerkin builder（SW Job `11821419`，8^3×8→4^3×4 E=2 Galerkin
  误差 5.4e-16）；`applyMultigridBuildTransitionStencilQsw`（SW Job `11822043`，
  4^4→2^4 E=2,e=2 随机 parent 算子 Galerkin 误差 3.9e-16）；最后 4 个 Strict
  层级入口 Init/End/多层递归 VCycle/FGMRES（SW Job `11823351`：VCycle c64
  rel=1.123e-4/c128=3.455e-12，FGMRES c64 res=0/c128=3.596e-12 its=1 converged=1
  warm diff=0，End dtype 校验）；VCycle 进一步扩展为任意合法 start_level 的完整
  多层递归（SW Job `11826225`，3-level fine (4,2,2,4)→(2,2,2,2) 对照同递推
  NumPy 稠密最粗层解：c64 diff=1.052e-8/c128=1.516e-15）；实现真正右预条件
  FGMRES（fine prepare/reconstruct/MatPC/smooth + 递归粗层 V-cycle 预条件 +
  warm start/`params[57]`）：SW Job `11826847` 真实 Gauss gauge/Clover
  c64 cold_its=26 full_rel=7.304e-5、c128 cold_its=59 full_rel=6.560e-10、
  warm its=0 diff=0；3 层真实 probe `probe_strict_fgmres_deep.py` 本地与 SW Job
  `11827030` 一致：c128 158 it full_rel=7.302e-9、warm its=0 diff=0；Strict
  hierarchy Init 分配持久 V-cycle ctx 工作区（alloc=4096+ctx bytes），SW 复验
  Job `11827263`/`11827314`/`11827356` 数值一致；新增 multilevel VCycle 与
  真实 Clover FGMRES 回归测试，本地 34 tests OK；Strict hierarchy/FGMRES 大向量
  （n>=32768）经 64 从核 `qsw_dot_slave`/`qsw_vec_slave` LDM/DMA 卸载（新增
  vec mode5 scale copy），SW Job `11828603`/`11828709` 通过（VCycle n=32768
  rel=2.291e-7；FGMRES n=49152 c128 full_rel=1.104e-16）；verifyCloverMultigridQsw
  增加 coarse transition 槽 `set_ptrs[30+4t+0..3]` 非空检查/level 上界（SW Job
  `11830178` DONE，c64/c128 levels1 verify=2/levels2 verify=0）；verify 进一步
  实现真实 legacy transfer/Galerkin 校验（c64 2e-3/5e-2，c128 1e-8/1e-6；
  bad-sitting 返回1），SW Job `11832154`/`11832201` DONE。  Clover MG `verify` 单层返回2、levels=2 返回0，已按 upstream identity state
  契约本地与 SW Job `11820039` 复验（err=0、warm=0、source unchanged）。
  新增 `applyMultigridStrictFineMatPCQsw`（复用 LDM
  dslash + Clover apply 的 fine parity MATPC）：SW Job `11816561` c128
  err=1.776e-15/c64=1.198e-6，8³×16 c128 3.512ms/c64 2.719ms。新增
  `applyMultigridLocalOrthogonalizeQsw`（MG null-vector 块局部两遍 MGS/LDM，
  `qsw_mg_ortho_ldm.h`）：SW Job `11810672` Gram 误差 c128=1.554e-15、c64=1.148e-8。
  MG restrict/prolong 也已 LDM/DMA 化（`qsw_mg_transfer_ldm.h`）：
  8³×8→4³×4 E=4 c128 restrict 3.12→0.92ms（3.4×）/prolong 6.98→1.24ms（5.6×），
  8³×16→4³×8 E=24 c128 restrict 33.53→2.49ms（13.5×）/prolong 39.58→3.42ms（11.6×，
  Job `11805608`/`11805740`）。**SW-MPI 两级 rank**：
  `MPI_Get_processor_name`+`MPI_Comm_split`/`Allgather` 建立 node-local communicator，
  同节点 halo 走 local comm/local rank、跨节点走 COMM_WORLD/global rank，
  `mpi_global_rank/size` 与 `mpi_local_rank/size` 分别暴露；`bsub -N 2 -np 1 -cgsp 64`
  可跨节点运行 2 个 MPE task。**多 rank Stout/Clover**：host `build_halo_gauge` 构造
  全4D一格 ghost 扩展 compact 场（x→y→z→t 四遍 sweep，同节点走 local comm/local rank、
  跨节点走 COMM_WORLD/global rank），复用单 rank LDM 内核后抽取 interior；2 rank x/t
  实测 Stout maxdiff=0、Clover make maxdiff=0、Dirac rel≤9e-9、solver true_rel
  5.5e-9(c128)/1.6e-7(c64)，L24 真实 gauge 6 rank grid `(3,1,1,2)` 初始 Stout
  4.50s冷/3.67s热、Clover make+inv p0≈6.24s/p1≈5.53s；interior box + 内联/连续 t2
  转换优化后 Stout 2.98s冷/2.14s热、Clover p0≈3.62s/p1≈2.92s（inv≈4–8e-16，
  unit≈3–5e-14），Job `11806269`/`11806416`/`11806537`/`11806662`/`11806741`/
  `11806828`/`11807344`/`11807549`。跨节点 `bsub -N 2 -np 1 -cgsp 64`（Job
  `11807755`/`11807835`，local=0/1、global=0/1）Stout/Clover 全链路 maxdiff=0、
  solver true_rel 5.5e-9/1.6e-7 同样通过；`-N 2 -np 3 -cgsp 64`（Job `11809929`，
  6 rank/2 节点，local=0..2/3、global=0..5/6）Stout 与 Clover make p0/p1
  c128/c64 全部 maxdiff=0，验证同节点 local comm 与跨节点 global comm 混合路由。
  L24 真实 gauge 2 节点 × 6 rank（Job `11816844` Stout / `11816942` Clover，
  grid `(6,1,1,2)`、local `(4,24,24,32)`、12 rank）Stout 热步 1.13–1.24s/rank、
  unit≈3–5e-14，Clover make+inv p0≈2.10–2.14s/p1≈1.40–1.42s、inv≈5.5–7.8e-16，
  local=0..5/6、global=0..11/12，较 6 rank 单节点约 1.7–2.1×。L32 真实 gauge
  2 节点 × 4 rank（Job `11818255`，grid `(4,1,1,2)`、local `(8,32,32,32)`、
  8 rank）LIME load 16.47–17.13s/rank、Stout 冷 4.47–5.12s/热 3.96–3.97s、
  unit≤6.55e-14，local=0..3/4、global=0..7/8。 L24 真实 gauge 12 rank/2 节点 Clover
  分布式求解（Job `11818679`）：每 rank make+inv p0≈1.65–2.21s/p1≈1.38–1.90s，
  随机 full compact RHS 11 it、1.46–1.68s/rank、全局真残差 rel=9.666e-8
  （atol=1e-6）。
  base MG 对齐上游 `test_multigrid.py`：`resolve_mg_state` 解禁 MPI（restrict/
  prolong rank-local；coarse dslash/wide 经 `build_mg_full_halo` 4 遍 ghost +
  boundary 修正多 rank；null-vector builder 多 rank）；`applyCloverBistabCgDslash`
  改回上游 Schur `S_p`（非 M_sym）；stencil builder C ABI 改为 KUPL 23 参数
  （CUDA left-pointer 由扩展 `qswBuildStencilLocalWithLeft` 承载），window
  夹取 `min(fine,3*block+2)`；本地 1/2/4-rank `test_multigrid` PASS，SW Job
  `11842538`（1-rank，short_time_stencil=92.7）与 `11842392`（2-rank，coarse
  6.147e-8/coarse_wide=1.296e-7/null_gram=4.768e-7）DONE；本地 37 tests OK。
  6-complex gauge 还原在 `gauge_recon_ldm_*` 中逐时间片检查前两行正交归一
  （c64 tol 1e-4/c128 1e-10）：真实 SU(3) 走 6/9 快速路径；非酉/通用 3×3
  gauge 由 `QSW_GAUGE_RECON_OR_GENERAL` 自动重载 9 行（9/9），保证上游
  Strict FineMatPC 随机非酉 gauge 线性测试。新增 `applyCloverBistabCgQsw`
  `params[57]` odd 块 warm start（初值已收敛 0 迭代；SW Job `11837623` c128/c64
  cold=1/warm=0/warm_err=0）、普通 Init/End 越界/保留槽 upstream 兼容 stderr
  诊断（SW Job `11838331`）；Strict coarse/matpc/prepare/reconstruct 与
  VCycle/FGMRES 支持 MPI 多 rank（face halo exchange + global allreduce），
  上游 `test_strict.py` Qsw 适配版本地 1/2/4 rank 全通过、SW 2-rank Job
  `11840638` DONE（c64_max=9.614e-8、c128_max=3.247e-16、fine_c64=2.614e-9、
  fgmres c64=1/1.198e-6 c128=1/6.246e-14、vcycle c64=6.376e-8 c128=9.125e-14），
  本地全量 35 tests OK。**真实 L24 生产实测**（Job
  `11801421`，6 rank 单节点全 6 核组，grid `(3,1,1,2)`）：读取远端 `~/data` LIME
  24×24×24×64 gauge（登录 base 家目录计算节点不可见，需复制到在线目录），本地
  Wilson dslash 46.78ms、Wilson BiCGStab mass=0.05 15 it 3194ms、全局真残差
  2.156e-11，全部 DONE；L24/L32/L48 LIME 生产配置已登记。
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

- **真实生产 L24 实测与 z-tile/span/halo phase1/compact Clover（2026-12-24 22:00–23:36）**：
  SW 端 `~/data` 的 L24/L32/L48 LIME 已复制到在线 `lime_data/`；按 stab88 AC9R T7/T8
  协议（c128、Stout1×0.125 dir_ignore=4、mass=-0.277、csw=1.160920226、atol=5e-9、
  12 源 point/wall）用 `data/tmp/probe_qsw_prod_bench.py` 实测。L24 单节点 6 rank
  初始 solver 约 0.203 s/iter（300 it 60.94s、真残差 3.48e-5 未收敛）；新增
  z-tile LDM dslash、特化 span hop、多 rank tiled MR 与 LDM halo phase1 后
  dslash 33.56→8.99ms、Dirac 96.89→48.10ms；Clover block-diag 72 行紧凑路径 + dense
  行向量化修复后每 iter 约 0.087s（约 2.33×），10 it 真残差与 baseline 逐位一致
  1.953134e-2；x/time-split 2 rank ABI PASS（Laplacian time-grid 既有不支持）。
  仍远慢于 AC9R L24 best mixed total 47.492s，下一步为 L24 300it/12源 full 实测、
  L32/L48 实测与 Clover-MG/混合精度/多 RHS 算法加速（详见
  `references/environment-facts.md` 与 `logs/v20261224233600.txt`）。

- **生产实测结果与 SW DMA 峰值（2026-12-24 23:57）**：L24 单节点 6 rank 全量 12 point
  源 solve 597.454s（49.788 s/源，650-731 it，total 615.295s，max_rel_res 2.551e-9），
  相对 AC9R stab88 QCU mixed batch4 total47.492s（3.231 s/源）total12.96×/单源15.41×，
  仍显著落后；L32 单节点最多 4 个等分 rank，单源 solve 226.005s/877 it（load26.411s、
  Stout8.358s、Clover20.664s，total289.635s）；单核组 DMA 微基准：contiguous 读写
  28.54 GB/s、只读43.61 GB/s、strided 23.89 GB/s、double 116.85 GFLOPS（当前内核
  已达 strided 带宽 70-80%，下一步须 multi-RHS/Clover-MG/混合精度）。L48 单节点初测
  grid(3,1,1,2) 在 applyCloversQsw 报 status2 OOM（multi-rank clover extended halo
  临时 clover_ext~2.59GB），已改试 grid(1,1,1,6) 时间切分（局部 Ht8 走 LDM Clover
  路径），必要时转跨节点 12 rank grid(1,1,1,12)/share_size≥8192。详见
  `logs/v20261224235700.txt` 与 `references/environment-facts.md`。L48 单节点两种切分均因 multi-rank Clover make 临时 clover_ext（~2.59GB）OOM，跨节点 12 rank grid(1,1,1,12) Job `11856199` 测试中。

- **L48 跨节点结果与 Clover direct_out（2026-12-25 00:38）**：L48 跨节点 12 rank Job
  `11856199` 单源 solve 679.419s（895 it，total792.001s；load44.203/Stout15.246/Clover40.081s），
  相对 AC9R per-source：QCU mixed 25.836s→26.3×、QUDA mixed 21.879s→31.0×；multi-rank
  Clover make 新增 direct_out（extended-gauge 核直接按本地 compact 布局写回，消除 ~2.59GB
  clover_ext）；L48 单节点 grid(1,1,1,6) Job `11857538` load/Stout/Clover 成功（Clover p0/p1
  各~20.2s/rank），solver 运行中；solver 对 half_sites>600000 跳过 compact 打包以保内存。
  详见 `logs/v20261225003400.txt`。

- **L48 单节点完成与 fused dot（2026-12-25 01:05）**：L48 单节点 grid(1,1,1,6) Job
  `11857538` 完成：load93.156/Stout25.298/Clover40.748/solve1456.591s（977 it）/total1641.820s
  （direct_out LDM Clover 各~20.2s/rank 无 OOM）；相对 AC9R per-source QCU mixed 56.4×、
  QUDA mixed 66.6×、best_mg 55.6×。新增融合内核 `qsw_vec2_dot_slave/qsw_dot2_slave`
  （out=a+alpha*b 同时 ||out||²；单读 tv/sv 同时 ts/tt）接入 Clover/Wilson BiCGStab：
  单 rank Clover BiCG 16.732→14.651ms（12.4%）；n1/2-rank ABI PASS；生产库已原子切换
  fused 构建。L24 单源 solve 51.233→49.365s（同699 it、-3.7%、真残差2.434e-9）。
  注意远端 shell `mv` 有 `mv -i` 别名，脚本覆盖需 `\mv -f`；详见
  `logs/v20261225010500.txt` 与 `references/environment-facts.md`。

- **新任务书与优化方案（2026-12-25 01:14）**：新任务书 `logs/v20261225.txt` 汇总当前
  sw-qsw 与 AC9R 差距（L24 15×、L32 35–61×、L48 单节点56×/跨节点26–31× per-source）、
  单核组 roofline（DMA 28.54/43.61/23.89 GB/s、double 116.85 GFLOPS）与 A1–A4/B1–B10
  优化方案（真实 Clover-MG、c64/c128 混合精度、多 RHS 批量共享、deflation；多 RHS LDM、
  site-major/大段 DMA、双缓冲、显式 SIMD、workspace 缩减、L48 Ht 分块、L32 非均匀6核组、
  跨节点 (3,1,1,4)/通信重叠、I/O 与资产缓存）。200s 永久监控器 `bznblqryc`（任务书
  logs/v20261225.txt）已派发，历史 100s 监控器 `bzpa1b90h`（logs/v20261224.txt）保留；
  L48 跨节点 (3,1,1,4) 单源 Job `11859599` 运行中。详见 `logs/v20261225011400.txt`。
- **新增缺口记录（2026-12-25 01:20 用户补充）**：`logs/v20261225.txt` §3.5/§3.6/§4D 新增：
  上游同步率低（cuda-qcu→sw-qsw 仅 ABI 表面、Clover MG fallback/多 RHS 顺序/缺混合精度等；
  torch-qcu→torch-qsw 仅基础算子子集）；SW 计算潜力利用率低（有效带宽 15–19GB/s vs
  strided 23.89/contig 28.54、GFLOPS 利用低、核组 4/6、无异步重叠、setup big）与本地保密
  `skills/sw-docs` 吸收率低（需在保密技能内建特性→代码→测试→KPI 矩阵，公开产物不复制保密
  正文）。KPI：活跃核组/从核、有效带宽/峰值、GFLOPS、LDM 占用、DMA calls/tile、spawn/join、
  halo/setup 占比、异步重叠；监控器历史 100s 已由用户停止，200s `bznblqryc` 运行中。

- **阶段交付约定（2026-12-25 用户补充）**：较大阶段性目标完成后需执行 commit + tag + push
  （push~tag）；push 前完成本地测试、Sphinx -W、form audit、数据边界、大文件闸门与
  submodule 检查；不冒充未完成阶段；PyPI/RTD 对外发布仍需单独明确授权。详见
  `logs/v20261225.txt` §2/§5。
- **L24 快速迭代硬性门禁（2026-12-25 01:28 用户指令）**：在 L24 达到 cuda-qcu 性能前只用
  L24 做快速迭代（grid (3,1,1,2)，6 rank，stab88 协议；单源/小迭代 A/B，关键点跑 12 源）；
  L32/L48 生产作业冻结（已 bkill L48 (3,1,1,4) Job 11859599）。门禁：L24 12 源 total
  ≤47.492s / per-source solve ≤3.231s（AC9R QCU mixed batch4 参考；最终目标显著超越八卡
  2.109–3.231s/源），达标并留存 SW 证据后才恢复 L32/L48 生产实测。详见
  `logs/v20261225.txt` 与 `logs/v20261225011400.txt` S5。
- **算力节约（2026-12-25 01:30 用户指令）**：L48 Job `11859599` 已停/EXIT；L24 门禁期间
  不提交 L32/L48 或长时生产作业；L24 快速迭代用单源/小迭代短作业（如 max_iter=10–50 测
  斜率，必要时单源收敛），提交前后 `bjobs -a` 检查并及时 `bkill`，避免残留/重复长跑。
- **L24 快速迭代实测（2026-12-25 01:36）**：workspace 13→9 + in-place Clover mode2 通过
  n1 ABI/probe 与 L24 10it（真残差逐位一致1.953134e-02，source1.095-1.105s，Job `11860806`）；
  混合精度原型 Job `11860655`：c64 527it/21.977s（41.7ms/it≈1.69× c128）、c128 correction
  561it/23.4s、总1088it/45.378s + cast1.16s、final rel2.005e-11；朴素两轮仅~5%收益，
  需迭代内 reliable residual update 或 c64 预条件 c128 FGMRES。队列无运行作业/L32/L48。
- **混合精度 L24 调优实测（2026-12-25 01:40）**：`MIXED_FIRST_ATOL=1e-4 MIXED_CORR_ATOL=1e-5`
  Job `11861104`：c64首轮240it/10.112s(rel4.96e-5)+修正518it/21.663s→total758it/31.775s、
  final c128 rel2.7569e-9；含cast1.16s+残差约33.2s vs c128单源49.365s（约1.49×）；另
  Job `11860963` 792it/33.131s/rel5.69e-10。队列清空，仅 L24 迭代。
- **C 混合精度驱动（2026-12-25 01:54）**：`PYQSW_CLOVER_MIXED=1` opt-in（`qsw_host.c`），
  缓存 c64 gauge/Clover（half_sites<=300000），首轮 c64 atol=1e-4 + c128 真残差修正
  corr_atol=1e-5（最多4轮、可 env 调），c128 输出/fail-closed 不变；L24 6 rank 单源
  Job `11861904` solve34.724s（source34.14s/777it，rel2.606e-9）vs c128 49.365s ≈1.42×；
  n1 probe 无/有 env Jobs `11861784`/`11861785` PASS；未跑 L32/L48。
- **C 混合精度容差细化（2026-12-25 01:59）**：L24 Job `11862211`
  `PYQSW_CLOVER_MIXED_CORR_ATOL=2e-5`：solve33.131s（source32.56s/739it）、rel2.672e-9，
  相对 c128 49.365s ≈1.49–1.50×；默认仍 corr1e-5（Job11861904 solve34.724s/777it/rel2.606e-9）。
- **c64 Clover apply 原生精度（2026-12-25 02:13）**：`qsw_slave.c` Clover apply LDM 内循环
  改用 `T`（c64 float/c128 double）；n1 ABI Job `11862952` PASS；L24 混合驱动 Job
  `11862953`（CORR_ATOL=2e-5）solve32.527s/source32.0s/729it/rel2.785e-9，较 c128
  49.365s ≈1.52×；队列清空，仅 L24。
- **独立永久监控进程（2026-12-25 02:54 用户指令）**：`data/tmp/self_monitor_20261225.sh`
  以 `nohup` 脱离会话运行（PPID 1，PID 文件 `data/tmp/self_monitor_20261225.pid`），每 200s
  追加心跳到 `data/tmp/self_monitor_20261225.log`（内容 `继续推进.任务书为[logs/20261225.txt]`）；
  当前会话 Monitor `b0cot57c1`（200s，30m 到期重派）。screen 75946 曾因缓冲无效字节导致
  keepalive gate rc4，已 clear 修复；两屏 Attached 且 keepalive 恢复 inject ls。

- **监控改为 100s 轮询（2026-12-25 02:57 用户最新指令）**：独立守护进程
  `data/tmp/self_monitor_20261225.sh` 已改 `sleep 100` 并重启（PID35685, PPID1，PID文件
  `data/tmp/self_monitor_20261225.pid`），每100s写心跳到
  `data/tmp/self_monitor_20261225.log`；会话级 Monitor 新 Task `bjifxjkum`（100s，
  `logs/v20261225.txt`），旧 `b0cot57c1` 已停止。30m 到期/被杀后立即重派。
- **c64 Clover site-major compact（2026-12-25 03:06）**：mixed cache `mixed_pack_inverse_sm`
  + 从核 `clover_apply_compact_sm_c64`（compact=2，单次连续 DMA 读 A）；L24 Job `11866162`
  solve29.926s/source29.31s/729it/rel2.692e-9，较 `11862953` 再快8.0%，相对 c128
  49.365s ≈1.65×；队列清空，仅 L24。
- **真 Clover MG 原型（2026-12-25 04:09）**：`applyMultigridBuildStencilTaggedQsw`
  （分布式 tagged 33-run builder；fill/contract slave + Cholesky demux）与
  `applyCloverWideMgFgmresQsw`（两层宽33点 MG FGMRES+MPI粗解）；单/2 rank 验证
  c128 与旧 builder 6e-16/8.8e-16、MG 13it rel6.6e-11/7.36e-11；L24 E=2 正确但慢
  （50it rel7.84e-4，stencil13.27s/rank），下一步 E12/null/contraction 优化；仅 L24。

- **LDM 最大容量硬性要求（2026-12-25 用户指令）**：单从核硬件 LDM **256 KiB**
  （默认 `-cache_size 0` 全软件管理；可配 0/32/128 KiB Cache）。库默认 pool 必须用
  硬件最大可用容量（当前 `256 KiB - 64B` 工具链头部，`ldmreport` 验证），禁止默认
  缩在旧 96 KiB；各 kernel 按全池做动态布局/更大 tile/DMA 段/双缓冲/批量收缩；
  改动 LDM 后必须 `ldmreport build/qsw_slave.o` 检查 total private ≤256 KiB 并记录
  实际 payload 占用。
- **SW 工具链约束与 LDM 最大化（2026-12-25 05:42）**：单从核 LDM 256KiB，最大运行
  安全池225024B（ldmreport225088B/swld251656B，动态余量10488B）；swgcc 7.1 从核
  标识符约27字符上限（短名 qsw_hsp128/qsw_hsp64 + qsw_hop_span.c）；CRTS 单次 DMA
  ~32KiB 上限（QSW_DMA_MAX_BYTES=32768 分块封装）；L24 E2 stencil 13.27→5.06s/rank、
  Clover setup5.23→3.46s；默认池与规则须保持并写注释/docs/skills。

- **两层 MG 内核优化与 profiling（2026-12-25 08:45–09:03）**：收缩内核改为 LDM 复用
  schur + double 累加、demux 移到从核 LDM `qsw_mg_tagged_demux_slave`（E≤16）、coarse
  halo 修正移到 `qsw_mg_wide_fix_slave`；L24 E2 stencil 5.06→**2.47s/rank**（tag0.27/
  fill0.32/apply1.07/contract0.53/demux0.11），E8 **10.06–10.13s/rank**（fill1.29/
  apply4.25/contract3.55/demux0.53，旧31.36s）；Clover setup stout2.80+clover3.52s。
  `applyCloverWideMgFgmresQsw` `nu_post==0` 跳过冗余残差 matvec（solve E8 20it
  5.65→4.98s，rel1.167e-2逐位同）；新增 `PYQSW_MG_FGMRES_PROF=1` 分阶段计时：
  `pre0.50 restrict0.11 coarse3.09 prolong0.28 post0 mat0.44 ortho0.24`（coarse≈63%）。
  `qsw_mg_coarse_wide_ldm.h` 改整 z-line 流式（DMA调用降约12×，LDM需求
  `(10E+1)ZT*elem+2ZT*8+128`），小格点 c128 4.666e-16/c64 1.005e-7 PASS，但 L24 E8
  coarse 仅3.274→3.085s（-5.8%）：**从核内层 `qsw_acc` scalar double 计算极慢才是
  瓶颈**，后续宽核/批量内核必须用模板原生类型（c64 float）与显式 SIMD，而不能只优化
  DMA 调用数；非偶数/大组合超池回退旧 block 内核。
- **多 RHS/混合精度加速专项（2026-12-25 09:03 用户指出进度太慢）**：现状
  `applyCloverBistabCgMultiRhsQsw` 逐 RHS 串行、`rhs_tile` 未用、无 gauge/Clover
  复用；混合驱动仅单源 c64+c128（L24 1.65×）。任务书 §4.E M1–M8 要求立即落地：
  fused batch dslash/Clover LDM（矩阵一次装载多 RHS，c64 native float/SIMD）、lockstep
  multi-RHS BiCGStab（active mask+批量 vec/dot/MPI）、mixed multi-RHS（c64 sloppy batch
  + per-RHS c128 精化/缓存跨源）、MG batch（wide stencil 多 RHS、restrict/prolong/
  ortho/coarse 批量）、rhs_tile 动态用满225024B LDM池与复用工作区；验收仍仅 L24 2/4/12
  源短作业、真残差≤5e-9、门禁≤47.492s/≤3.231s per source；同步 docs/logs/AGENTS/
  代码注释；监控会话重派 `bzn1d2ryj`（100s），独立守护 PID35685 存活。

- **空间-SoA floatv8 SIMD 与 null smoothing 实测（2026-12-25 11:10）**：`qsw_hsp64_soa`
  + SoA dslash/Clover/vec-dot + mixed SIMD 路径小格点8³×16 SU3 Job11891180 数值正确
  （dslash rel1.97e-9、clover/dot逐位一致、mixed true_rel3.415e-10）；L24 Job11891797
  rel2.841e-9 但 solve **40.888s 慢于旧29.420s**：dslash5.62s≈旧5.72s、clover2.19s≈旧
  2.12s（**strided DMA 带宽受限，9行SoA gauge增流量抵消SIMD计算收益**），SoA标量vec/dot
  19.3ms/it（旧4.98，4×慢）。结论：单源 mixed dslash/Clover 已贴近带宽屋顶，SIMD只降计算
  无收益；已改 `PYQSW_CLOVER_SIMD=1` opt-in、默认恢复旧路径。关键坑：SW `simd_load/store`
  需32B对齐，非对齐地址触发CPE UNALIGN；时间边界 `off+1` hop 必须走标量或 unaligned 路径。
  `PYQSW_MG_NULL_SMOOTH=10` MR平滑耗1.86s但 L24 E8 mg_res仍1.286e-2无改善（S近恒等）。
  后续重点：RHS-lane qsw_v8 共享 gauge/Clover 流量、减少迭代(MG低模)、或6行gauge重构。

- **更多核组 / L24 12核组（2026-12-25 11:15 用户指令与实测）**：单计算节点硬件
  `cpus active:6`（6核组/节点，每核组1 MPE+64 CPE，节点内最多6核组，无法单节点12）；
  12核组用两节点 `bsub -N 2 -np 6 -cgsp 64 -share_size 8192`，L24 grid `(6,1,1,2)`、
  local `(4,24,24,32)`（每节点6 rank）。Job11892578（mixed old path）实测 solve
  **18.303s** vs 单节点6核组29.420s（1.61×），total30.693s、rel3.105e-9、it771；
  load5.385、stout3.619（跨节点x-halo增加）、clover2.191；c64 round1 245it/5.478s
  (dslash3.727/clover1.118/other0.636)、round2 526it/11.709s(dslash8.00/clover2.40/
  other1.30)。后续 L24 生产/短 A/B 优先用12核组，同时保留6核组对照。

- **RHS-lane qsw_v8 多 RHS 实验（2026-12-25 11:55）**：8 RHS打包floatv8车道，Clover apply
  site-major矩阵共享每RHS约3×加速；小格点 Job11893470 PASS（rel~1e-10，maxdiff7.46e-10）。
  L24 12核组(2节点×6 grid(6,1,1,2)) 短profiling（PB max_iter2）：batch调用2it总1.081s
  (prep0.137/recon0.123/dslash0.287/clover0.024/vecdot0.510)；dslash源/MPI halo流量
  随RHS线性×8（且vecdot是标量double慢循环），batch8总耗时远慢于单源12核组mixed
  solve18.303s → v8保持 `PYQSW_MRHS_V8=1` opt-in。教训：SW单节点6核组、跨节点halo
  （尤其非时间切分）是multi-RHS主要瓶颈；提升需减少halo/流量（节点按time切分）、
  vec/dot融合SIMD或真低模MG。

- **L24 24核组扩展（2026-12-25 12:05，Job11895282）**：4节点×6 MPE
  `bsub -N 4 -np 6 -cgsp 64 -share_size 8192`，grid `(3,1,1,8)` local `(8,24,24,8)`
  Ht4（时间维8切，单rank空间面/halo更小且满足Clover/dslash LDM cap）。mixed单源：
  load4.206s、Stout1.365s、Clover1.046s、solve **12.372s**、total **19.602s**、
  rel2.525e-9、it767。相对6核组29.420s 2.38×、12核组18.303s 1.48×；继续加核组需
  权衡算力预算（如48核组 grid(3,1,1,16) 需8节点，Ht2）。

- **L24 24核组拓扑（2026-12-25 12:15）**：`(6,1,1,4)`（local(4,24,24,16)）
  Job11895721 solve **10.886s**/total **18.884s**/rel2.816e-9/it758，比(3,1,1,8)
  快12%（x6同节点、t4跨节点且跨节点t面2304 sites为(3,1,1,8)的一半；Stout2.191/
  Clover1.333因Ht8 x面加倍略慢）。`(3,2,1,4)` Job11895616 solve34.710s：Gy>1不满足
  快速phase1条件`grid[1]==grid[2]==1`→回退全量`dslash_c64`（慢路径）；用y/z切分
  前需给phase1补y/z面halo打包与高面backward-hop。

- **dslash phase 分项 profiling（2026-12-25 12:30，Job11896528）**：L24 24核组
  `(6,1,1,4)` round1 243it：`dslash_spawns=974`、p1=0.444s、mpi=0.311s、
  p2=1.547s（msym_clover0.547/other0.385）→ per spawn p1 0.456ms/mpi0.319ms/
  p2 1.588ms（67%）。p2≈21MB gauge/source+1.8MB输出/spawn/rank→≈13.4GB/s
  （strided峰值23.89GB/s的56%）→DMA带宽受限；SIMD无收益吻合。tiling span192
  Ht8=96 tiles/64 slaves存在2×负载不均（32 slaves做2 tiles）。完整solve10.970s/
  rel2.816e-9/it758。新增env `PYQSW_CLOVER_PROF` 输出 `dslash_spawns/p1/mpi/p2`。

- **dslash DMA均衡切分负结果（2026-12-25 12:40，Job11897214）**：phase1 x面
  span768(仅6 slaves大DMA)→span72(64 slaves小DMA)使p1 per spawn 0.456→1.20ms；
  phase2 tz12 span96均衡(192 tiles)→p2 1.588→1.644ms；整体solve10.886→13.417s
  （慢23%）。SW上小DMA多slave并发争用/调用开销大于负载均衡收益，已回退；优化应
  减少总DMA字节/源重读或降低迭代数，而非增加DMA调用次数。

- **上传与screen gate稳定性（2026-12-25 12:52）**：大文件上传应gzip压缩后base64
  （`sw_upload_gz.py`，qsw_host.c 459KB→gz71KB→b64 185 chunks），并使用较小chunk
  （256）+0.25s间隔；0.12s/512在远端NFS偶发丢字符，导致shell进入单引号续行
  （`>` secondary prompt），后续命令被拼接。gate判据必须只接受`$`/`#`/`%`，不可把
  单独`>`当prompt；若误入续行需发送Ctrl-C两次+回车恢复。

- **tiled_mr own-source复用（2026-12-25 13:00，Job11898648）**：第四LDM缓冲
  ldm_own保存tile自身source，z/time方向复用；Job11898648 `(6,1,1,4)` solve
  **10.263s**/total **18.123s**/rel2.816e-9/it758（hybrid10.571→-2.9%），
  p2/spawn1.470→1.378ms(-6.3%)。24CG最佳序列12.372→10.886→10.571→10.263s。

- **L24 48核组扩展（2026-12-25 13:05，Job11898802）**：8节点×6 MPE grid(6,1,1,8)
  local(4,24,24,8) Ht4：solve **7.484s**/total **14.406s**/rel2.855e-9/it766
  （24CG 10.263s→1.37×）。round2 p1=0.900s(0.429ms/spawn，因x面span768
  单slave固定不随rank降)、mpi=0.468s(0.223ms)、p2=1.938s(0.923ms)、clover0.602s。
  p2/clover随rank减半下降，p1是扩展瓶颈；下一步cap x-span并注意算力预算。

- **phase1异步DMA批量gather负结果（2026-12-25 13:20，Job11899647）**：
  12/18通道CRTS_dma_iget_stride+单wait p1=0.647s对同步0.643s无改善；小
  strided gather不受等待延迟限制，已回退；且新增64B静态LDM（251720B）。

- **L24当前最佳与门禁差距（2026-12-25 13:20）**：48核组(6,1,1,8) 8节点默认corr
  solve **7.081s**/total14.45s（Job11899120，cap256+hybrid+own-source）；
  24核组(6,1,1,4)默认corr pre-cap256 10.263s、CORR_ATOL=5e-5 9.116s/rel3.504e-9。
  门禁~3.23s solve仍差2.2×；根因是~700次BiCGStab迭代+p2/clover DMA带宽。
  负结果：小分块均衡、phase1异步iget批量gather均无收益已回退。

- **L24当前最佳48核组+CORR_ATOL=5e-5（2026-12-25 13:25，Job11900138）**：
  8节点 grid(6,1,1,8) solve **6.450s**/total **11.879s**/rel **3.589e-9**
  (<5e-9)/it **693**；round2 451it/3.662s：dslash2.629(p1.550/mpi.413/
  p2 1.663)/clover0.518/other0.515。比默认corr7.081s快8.9%，比6核组单节点
  29.420s快4.56×；距门禁3.23s仍差~2×，下一步需低模/多级MG降迭代。

- **Clover apply寄存器分块（2026-12-25 13:35，Job11900710）**：site-major c64
  apply改6x6 block列扫描（source每列一次、累加6行，求和顺序不变）：48CG+corr5
  round2 msym_clover0.518→0.468s(-9.7%)、total3.662→3.600s；solve6.486s，
  残差3.589e-9/it693与Job11900138逐位一致。

- **CORR_ATOL=7e-5边界（2026-12-25 13:40，Job11900975）**：48CG solve6.402s/it685/
  rel4.018e-9（<5e-9余量1.24×），比5e-5仅省8it；推荐保持5e-5。setup clover_s
  在0.54–2.73s间波动，total计时需多次重复。

- **hop unroll2（2026-12-25 13:50，Job11901510）**：`qsw_hop_ldm_span.h` k循环
  加GCC unroll2，48CG+corr5 solve6.430s、p2 1.660 vs1.662，残差/迭代逐位一致；
  收益在噪声内（<0.5%），保留。

- **corr5两源鲁棒性（2026-12-25 13:55，Job11901861）**：48CG nsrc2 solve12.912s
  （6.456s/源）/it670–693/rel3.589e-9/total19.433s，两源PASS；12源外推total≈83s
  vs门禁47.492s（~1.75×，未跑整作业节约算力）。

- **L24 96核组饱和（2026-12-25 14:00，Job11902071）**：16节点×6 MPE
  grid(6,1,1,16) Ht2：solve5.995s/total10.070s/it683/rel3.351e-9，仅比48CG
  6.450s快7.6%。round2：p1=0.549(与48CG0.550持平)、mpi0.288、p2=1.214(仅-27%)、
  clover0.267、other0.484(与48CG0.515持平)。p1/vec/collective固定延迟主导，
  48CG(8节点)为最佳性价比，不再扩核组。

- **vec2dot norm Allreduce周期化（2026-12-25 14:05，Job11902581）**：新增
  `PYQSW_NORM_CHECK`（默认1）；NCHK8 48CG+corr5 other0.489 vs0.515(-5%)、
  round2 total3.553 vs3.600、solve6.410s/it696/rel3.129e-9；收益1-2%，默认保持1。

- **L24 E8 MG 80it收敛评估（2026-12-25 14:15，Job11902970）**：单节点6 ranks
  grid(3,1,1,2)，stencil11.8s，solve18.88s/80it，dirac_rel2.42e-3（20it1.17e-2），
  coarse占64%；随机null粗空间太弱，到1e-9需~400it不可行；需真实低模null与
  coarse加速，暂停更多MG大作业。

- **dslash+Clover融合（2026-12-25 14:25，Job11903742）**：compact2 mixed路径
  clover_msym_apply将Clover mode0/2并入dslash phase2 tile末尾（LDM存inverse与
  mode2源向量），消除4 Clover spawn/iter；48CG+corr5 solve6.248s(-3.7%)、
  round2 3.484s、msym_clover0.464→0、p2 1.662→2.015；rel3.589e-9/it693逐位一致。

- **融合路径24CG验证（2026-12-25 14:30，Job11903946）**：span_cap192时LDM
  占用198144B≤225024B；solve8.511s vs9.116s(-6.6%)、rel3.504e-9/it690逐位一致。

- **融合+NCHK8组合（2026-12-25 14:35，Job11904121）**：48CG+corr5融合+
  PYQSW_NORM_CHECK=8 solve **6.208s**/total12.220/rel3.129e-9/it696；默认NCHK1
  融合6.248s，NCHK8 opt-in。

- **vec2dot+x融合负结果（2026-12-25 14:50，Job11905274）**：合并BiCGStab r更新与
  x更新为单spawn，other0.512 vs0.520、solve6.301 vs6.248无实质收益；spawn开销不是
  other主因，已回退。

- **phase1 time高面gauge缓存（2026-12-25 15:15，Job11906597）**：mixed cache
  预计算[2][9][Ft] c64（两source parity），phase1高面单次rows9 DMA替代6次
  strided gather+recon；48CG+corr5+fusion solve **6.095s**(-2.4%)、p1
  0.548→0.484s、round2 3.368s，残差/迭代逐位一致。

- **TGC+fusion+NCHK8组合（2026-12-25 15:20，Job11906806）**：48CG+corr5
  solve **6.014s**/total12.677s/rel3.129e-9/it696；round2 3.317s。比TGC默认
  6.095s再快1.3%，比fusion基线6.248s快3.7%。

- **TGC 24CG验证（2026-12-25 15:25，Job11906976）**：24CG solve8.375s vs
  8.511s(-1.6%)、rel3.504e-9/it690逐位一致。

- **v8 vec/dot floatv8 SIMD化（2026-12-25 15:40，Job11907761/11907907）**：小格点
  3RHS PASS（diff6.66e-12/time0.0184 vs0.0195）；L24 24CG 2it profile vecdot
  0.133s/2it、dslash0.072、clover0.011；仍以vecdot为主且每RHS慢于单源融合
  路径，v8保持opt-in。

- **v8 vec_run低寄存器重写（2026-12-25 15:50，Job11908613/11908680）**：mode外提
  +mode4 gamma预计算；小格点PASS diff6.20e-12；L24 24CG 2it vecdot0.133→0.126s
  (-5%)、total0.340s；收益小，v8仍opt-in。

- **L24 48CG 12源生产门禁实测（2026-12-25 16:00，Job11909032）**：
  PROD_NSRC=12+CORR_ATOL=5e-5+融合+TGC：solve78.533s（6.544s/源）、
  total84.990s、max_rel_res4.461e-9（12源全部通过）、iter638–1073；
  对门禁47.492s为1.79×。

- **容差互换负结果（2026-12-25 16:05，Job11909380）**：first5e-5/corr1e-4
  solve6.719s/it724，比first1e-4/corr5e-5(6.095s/693it)慢10%，保持原设置。

- **slave -funroll-loops（2026-12-25 16:15，Job11909852）**：slave编译加
  -funroll-loops，48CG+TGC融合+corr5 solve6.088s、round2 3.355s、other
  0.482 vs0.513；数值逐位一致，保留。

- **逐功能移植与L8数值比对硬规则（2026-12-25 19:00 用户指令）**：目标是把
  `PyQCU`（cuda-qcu，kupl-qcu/torch-qcu可作L8平替参考）与`PyQCD`（尤其
  pyqcd.einsum）逐一API移植；每个功能必须在相同L8几何上逐项比对输入/输出
  layout、dtype、phase、单/多rank、max/rel diff、真残差、迭代数并留Job/日志，
  再做SW性能优化。不得用随机null(`nv_iters=0`)或未对齐配置否定MG：本次
  `probe_qsw_mg_l24_v2.py`用`applyMultigridBuildNullVectorsQsw` E4/nv1
  Job11918797 20it dirac_rel1.737e-2仍无加速，但需按L8逐组件（null builder/
  CGS2/restrict/prolong/tagged33点stencil/wide coarse/coarse Krylov/fine MATPC/
  smoother/V-cycle/FGMRES）对照torch/kupl参考定位差异；本地已安装
  `pyqcu.torch`（/Users/zhangxin/PyQCU/pyqcu）可做参考。

- **L8逐功能数值比对首项（2026-12-25 18:55，Job11919377）**：pyqsw
  `applyMultigridLocalOrthogonalizeQsw`/`RestrictQsw`/`ProLongQsw`(c64,L8
  8^3×16,E4,e12,coarse4^4) vs 本地`pyqcu.torch.tools._multigrid`参考：norm/
  投影一致到c64舍入（~1e-7相对），Gram7.153e-7 vs8.345e-7 PASS；确定性
  整数生成输入无需上传大数组；脚本 `data/tmp/l8_mg_diff_ref.py` 与
  `probe_l8_mg_diff.py`。下一步继续MG其余组件/c128/PyQCD einsum比对。

- **环境变量清理硬规则（2026-12-25 19:20）**：screen shell 的 export 会跨任务残留；
  `PYQSW_MG_NULL_SMOOTH=10` 曾静默改变 tagged builder 的 null 基并造成 12% 假差异。
  每次 SW 运行前 `env | grep -E "^(PYQSW|PYQCU|MG_|KUPL_|PROD_)"`，unset 所有无关
  变量；详见 `references/environment-facts.md`。
- **L8 逐功能比对进展（2026-12-25 19:35）**：c64/c128 local_ortho/restrict/prolong、
  基础/宽粗 dslash、粗 BiCGStab、null builder + tagged stencil（精确 Galerkin
  3.93e-7）、全链路 wide FGMRES（5it true_rel7.55e-7）均已 L8 PASS；下一项 c128
  构建器/链路、Strict-MG 组件与 PyQCD/einsum 逐 API 比对。
- **2026-12-26 00:48 批量 MG/v8 经验**：
  * 48CG 单源 L24 MG 剖析 phase2(p2) 占 dslash 63%，`swgcc` 不自动向量化
    hop；显式 v8 8-RHS（`applyCloverWideMgFgmresBatchQsw`）把 per-RHS S 从
    ~3.9ms 降到 ~1.25ms，B8 最佳 solve29.709s/per_src3.714s（Job11943579，
    未融合+hybrid+批量粗层）。
  * v8 缓冲64B对齐；phase2 hybrid均衡；`PYQSW_V8_FUSE=1`融合实测更慢默认关；
    `PYQSW_MG_NO_V8=1`可回退标量批量。批量粗层用复制全局字段+锁步BiCGStab；
    批量驱动每RHS必须独立coarse RHS槽位；host转换r外层流式对cast/unpack快，
    w64→v8 pack ii外层快。
  * L8批量验证与单源 maxdiff~8e-8；本地37 tests通过。
- **2026-12-26 01:06 v8 post 分解与融合MR**：B8 62outer post15.88s =
  v8p2 5.74s(35%)+v8mpi4.36s(27%)+v8clov1.72s+v8p1 1.72s+dotvec2.34s；
  v8 MR更新融合只省~0.2s；下一步优先降 v8 MPI halo 体积/通信重叠与12源双组。
- **2026-12-26 02:35 v8 halo 半旋量压缩**：P=gamma(dir,sign) 满足 P²=2P，像仅
  2旋量(6复分量/站点)，x/t fwd raw与bwd预计算四类 face 缓冲 `[12]→[6]`；p1
  投影打包、p2展开并在fwd做color-only hop（勿再乘gamma，否则多一个P因子）。
  多rank必须用 Gx>1,Gt>1 小格点对照验证（4-rank grid(2,1,1,2) local(4,4,4,8)
  旧库参考 reldiff3.16e-10）。48CG B8 solve25.564s/per_src3.195s(达门禁)/
  total38.607s；v8mpi4.37→2.21s，v8p11.67→1.31s，v8p25.21→4.89s。
- **2026-12-26 02:25 融合dot**：Clover mode1 内核内累加<out,src>/<out,out>，
  去掉每MR步v8_dot2_op spawn；同二进制 A/B 净省0.54s solve；`PYQSW_V8_DOT=0`
  可回退；`PYQSW_MG_FINE64=1` 必须设置。probe耗时：LIME load约3s、Stout1.1s、
  Clover1.25s、npz缓存0.79s、8次c128真残差检查6.48s（检查不可算入solve）。
  12源门禁仍需12-lane/双组+null/stencil setup压缩（fresh E4 null~16.3s）。
- **2026-12-26 02:58 v8批量restrict/prolong**：`qsw_mg_transfer_v8_slave` 让
  8 RHS lane共享 scalar null；restrict每粗空间块任务（LDM整块fine约196KB+null），
  prolong按(粗块,comp)任务；host小coarse批解包/打包，v8w直接进出，消除每outer
  host transpose(7MB×8≈1.5s+)与16个scalar spawn。48CG B8 solve22.137s/
  per_src2.767s；txr0.285/coarse1.859/prolong0.140；LDM容量需校验否则回退。
  注意 coarse_max_iter=4虽省0.9s但outer+6使solve变慢；保持8。fresh null必须
  nv3/nv_tol=1e-2（nv1/2或tol0.1均使outer增至70+）。
- **2026-12-26 03:25 host转换从核化**：MPE host内存带宽约1GB/s，c128↔v8
  transpose/double-f64转换在host上pre~1.3s/mat含unpack~1s；改 `qsw_v8_conv_slave`
  （每从核连续≤2048 sites，LDM 163840B，DMA contig分块）后pre0.232/mat2.769，
  48CG B8 Job11951941 solve19.365s/per_src2.421s（3.10×/RHS vs单源）。
  coarse batch BiCGStab把rho_next并入ts/tt allreduce省1次allreduce但txc不变
  (1.85s)->主耗时是2次allgather复制9KB×48场；后续应做邻居halo或减少iter。
  post细分计时 v8p2~4.93/v8mpi2.21/v8p11.31/v8clov0.72/v8dot1.02/v8mr1.32s。
- **2026-12-26 03:33 v8 null builder**：QswV8ConvArgs mode2/3 c64<->qsw_v8；
  null_schur_solve_round_v8_c64 E<=8/Gy=Gz=1 启用（PYQSW_NULL_NO_V8=1回退）。
  active掩码必须仅由全局allreduce dot决定否则多rank死锁；收敛lane冻结更新
  并zero r lane；9个v8向量L24约64MB。fresh 48CG null16.17→11.96s(-26%)，
  迭代/真残差同scalar；batch4 solve16.016s；12源8+4 solve≈35.4s但total
  ≈54.7s>47.492，需继续压coarse(allgather)/v8p2/mr等。
- **2026-12-26 03:45-03:55**：coarse batch（X=T=1,Gy=Gz=1）用8邻居 Isend/Irecv
  替代全局allgather（tag=4300+rank*nranks+peer；gather偏移不变，逐位一致），
  txc1.85→1.34s；coarse_rep_matvec_c64 改 slot→(j,e)→c→rr 系数流式循环
  txc1.34→1.22s。half-z tile 一次V8_SRC own源+ldm_ext边界片+time复用ldm_src
  （逐位一致，v8p2 4.89→4.82s，收益小因p2近DMA roofline）。nu_pre=1 最优：
  outer 62→59，solve18.38s/per_src2.30s；nu_pre=2 outer57但solve略慢。
  单机host-only重编可只编qsw_host.c并复用build/qsw_slave.o链接，节省~1.5min。
- **2026-12-26 04:05**：nu_pre=1 最佳（outer 59）；fresh 8源全协议 Job11953875
  null11.712s/stencil0.770s/solve18.743s/per_src2.343s/total46.184s（含检查
  6.48s与probe缓存save1.17s；生产式≈38.54s）。12源按8+4估算≈53.0s>47.492s
  缺口5.5s。验证:4-rank Job11953806 reldiff3.455e-10；L8 Job11953841
  maxdiff8.606e-8。当前远程库03:51:37/1496369B(host-only重链)。
- **2026-12-26 04:35 L24门禁达标**：time-face棋盘子集（Z偶,Gt>1）把
  send_fwd[3]限b==1/send_bwd[3]限b==0，p1按(x,y)行stride2*Ht、p2 cidx，
  48CG v8p1-0.45s/v8mpi-0.52s/solve-1.18s，4-rank Gt=2逐位指纹一致。
  SW最优参数：nu_pre=1, nu_post=28, nv_tol=0.1（fresh null4.34s vs
  tol1e-2 11.7s；outer 50-51），E4/block4优于E8（E8 coarse E²×4）。
  门禁Job11955629（fresh,no-save,MG_BATCH_SIZES=8,4）：null4.337/stencil0.778/
  solve34.667s/per_src2.889s/check10.145/prod_total46.433s≤47.492s（raw含校验
  56.577s）；12/12收敛true_rel1.493e-9..4.960e-9。注意probe缓存save约0.68s
  不计入生产，用MG_CACHE_SAVE=0获取干净口径。
- **2026-12-26 04:45 门禁后调参**：MG_RESTART=20（默认10）在 tol0.1/pre1/post28
  下 outer 51→48，batch8 solve18.099s（ortho+0.34但post/mat/coarse降更多），
  batch4 solve15.598s；12源solve≈33.7s/per2.81s/fresh总耗≈45.5s（余量2s）。
  推荐参数：restart20, nu_pre1, nu_post28, nv_tol0.1, E4/block4。
- **2026-12-26 04:50 L32 64CG实测**：通用探针 probe_qsw_mg_batch.py（L24/L32/L48，
  缓存名含lat/E/block）。L32 grid(8,1,1,8)=64 ranks 需 bsub -N 16 -np 4 -cgsp 64
  -share_size 8192（16节点×4 rank；每节点非满6核组；节点内存足够，batch8
  restart20约1.1GB/rank）。Job11956595: null7.808/stencil1.216/load5.168；
  12源收敛 its66(batch8)/69(batch4), true_rel1.359e-9..5.241e-9；solve_total
  76.860s/per_src6.405s/prod_total96.594s（check12.144另计）。表明L32大体积
  64rank全优化路径正确；outer66与setup null/stencil是主要差距；单节点6CG需B7
  非均匀网格；L48需B6大Ht Clover make/direct_out（B6已于06:45 Job11959654验证通过）。
- **2026-12-26 05:00 coarse邻居泛化**：coarse_nb_exchange 改为扫描 nb_off 表
  推导对端rank集合（不限X=T=1/Gy=Gz=1），支持任意局部coarse维度（L32 Xc2/Tc2，
  L48 Xc2/Tc1）；4-rank local coarse Xc2,Tc2 Job11957161 逐位验证通过，
  L24缓存 Job11957235逐位一致。L48 grid(6,1,1,12)=72 ranks(12节点×6满核组)
  v8 transfer fine_b98KB/LDM/time-face Z48/泛化neighbor均适配，batch8 restart20
  估计~5.1GB/rank需share_size>=12000，72CG重作业待配额确认。


### 2026-12-26 06:30 — B6 L48 single-node Clover make capacity update
- `spawn_clover_make` multi-rank uses Xe=X+2..Te=T+2, Hte=Te/2.  For L48
  single-node grid(3,1,1,2) local (16,48,48,48): Hte=25, Htl=24.
- With `QSW_LDM_POOL_BYTES=225024`: LDM rows 333*25*csize aligned=133248 B +
  direct_out Aout 144*24*16=55296 B = 188544 B <= 225024 B (c64 94272 B).
  The existing direct_out path can avoid allocating clover_ext (~2.59 GB/rank
  previously causing OOM); verify with an SW single-node 6-core-group job when
  compute quota allows.


### 2026-12-26 06:45 — B6 L48 single-node Clover make validated (Job11959654)
- Probe `probe_l48_b6_clover.py`, single-node 6CG grid(3,1,1,2), local
  (16,48,48,48), c128, `-share_size 14000`, real L48x96 LIME.
- Results (6 ranks): load 116.58–119.05 s; Stout (rho=0.125,nstep=1,
  dir_ignore=4, quda) 23.92–26.38 s; Clover make/inverse parity0
  20.43–20.46 s, parity1 20.25–20.44 s; sampled max |M M^-1 - I| 5.55e-16–7.77e-16
  (p0) / 4.44e-16–6.66e-16 (p1); all finite; total 249.8–250.0 s; job DONE.
- With `QSW_LDM_POOL_BYTES=225024`, direct_out fits 188544 B (Hte=25,Htl=24)
  without allocating clover_ext (~2.59 GB/rank).  B6 is validated; full L48
  single-node MG/solve and B7 nonuniform dims remain.


### 2026-12-26 — 新任务书 logs/v20261226.txt 与 L8/L16 对齐流程
- 活动任务书切换为 `logs/v20261226.txt`（历史任务书 `logs/v20261225.txt` 归档，含 L24
  门禁 Job11955629、L32 64CG Job11956595、L48 B6 Job11959654 与 torch-qsw 增量记录）。
- 未对齐项按 **L8 逐 API/内核差分 → L16 集成/多 rank 差分 → L24 回归 → 配额允许的
  L32/L48 生产** 快速迭代；每项记录 layout/dtype/phase/ranks/max-rel diff/真残差/
  Job ID/日志；不得以单点测试或自洽测试替代上游参考差分。
- **弃用项不再移植**（2026-12-26 用户补充）：例如 strict-MG（strict Galerkin/
  StrictMultigrid/local windowed strict builder 等）不再移植/对齐，同步矩阵标
  N/A（deprecated）；历史源码保留冻结。
- SW 硬性约定保持：LDM 最大运行安全 `QSW_LDM_POOL_BYTES=225024 B`；SW screen
  `1997.sw`/`75946.sw` 保持 Attached 与 <30 s keepalive；作业前清空 `PYQSW_*`/`MG_*`/
  `KUPL_*`/`PROD_*` 等残留环境；登录节点只提交 bsub，不在 x86 登录节点运行 SW python；
  算力额度有限，优先 L8/L16 短作业、避免并发长作业。
- 监控更新：100 s 会话级 Monitor `bu865h3tn` + 独立 OS 守护脚本
  `data/tmp/self_monitor_20261226.sh`（PID 文件 `data/tmp/self_monitor_20261226.pid`，
  心跳日志 `data/tmp/self_monitor_20261226.log`），输出
  `继续推进.任务书为[logs/20261226.txt]`；旧任务书守护 PID35685 已退出。


### 2026-12-26 — torch-qsw 上游直接差分首轮（L8/L16）
- 本地 `data/tmp/align_l8_torch_diff.py` 对 `refer/git-rep/PyQCU` 的 `pyqcu.torch`
  做同输入差分：L8 76/76 PASS、L16 9/9 PASS（L16 identity-gauge Wilson 相对差
  6.22e-8；L8 c64 Wilson/Clover 绝对差约 1e-7–9e-7，其余多为 0/≤1e-10）。
- 涵盖 solver、linalg、tools、gamma/规范场/源、dslash 公共 API 与 Hopping/Sitting/
  Operator 类、Stout/Wuppertal；结果见 `data/tmp/align_l8_l16_torch_diff.out`。
- 未覆盖直接差分项（待补）：mixed_bistabcg_batch、give_null_vecs_mt、Krylov 驱动、
  TorchLinearOperator 适配器、Laplacian eigenpairs、build_stencil_mt；strict-MG
  为上游弃用项，不纳入移植/对齐。


### 2026-12-26 — torch-qsw 扩展 L8/L16 直接差分（总计 L8 96/96 + L16 9/9）
- L8 新增 extra 20/20 PASS：mixed_bistabcg_batch、block_norm_many、build_stencil_mt、
  give_null_vecs_mt（顺序+批量，良态算子上 1e-15）、TorchBiCGStabDriver/TorchCGDriver、
  TorchLinearOperator（full/adjoint/diagonal/schur）、laplacian_eigenpairs。
- 发现并修正：`torch_backend` 复数内积改用与上游 `pyqcu.cann.vdot` 一致的显式
  `sum(conj(a)*b)`（`_vdot_compat`），避免 `torch.vdot` 求和顺序差异在长 BiCGStab
  递推中放大；ill-conditioned 随机算子不作为 null_mt 差分用例（改用良态算子）。
- 结果文件 data/tmp/align_l8_l16_torch_diff.out；本地 71 tests 通过。


### 2026-12-26 — SW L8 A1 首轮与 torch-qsw parity 字段断言
- Job11975654（单 rank L8 8^3×16，c128/c64，普通 Clover BiCGStab multi-RHS
  B=4，rhs_tile=1/2）：与逐源单解 out maxdiff=0.0，finite=True；
  c128 its [10,9,10,9]、max_true_rel 3.085e-9（tile 184-198ms）；
  c64 its [8,7,7,7]、max_true_rel 2.116e-7（116ms）。
- torch-qsw OperatorTorch parity 方法（eo/oe/ee/oo/ee_inv/oo_inv/parity/
  give_b_parity/give_x_e/matvec_all）与上游差0；TorchLinearOperator geometry/
  capability_report字段一致。
- 剩余 A1：L16 多 rank 2/4 与共享 LDS/Clover、mixed 组合与迭代/真残差比对。


### 2026-12-26 — SW L8 mixed precision A1 首轮
- Job11976037（单 rank L8 8^3×16，c128 API）：plain c128 its=9/58.9ms/true_rel
  3.728e-9；`PYQSW_CLOVER_MIXED=1` its=11/119.2ms/true_rel 1.228e-10，与 plain c128
  解 maxdiff 5.385e-8 / reldiff 4.857e-9，finite=True。小体积下 mixed cast/cache 固定
  开销使其慢于 plain，属预期；L16 多 rank/多配置对齐待续。


### 2026-12-26 — SW L16 A1 单 rank 多 RHS 对齐
- Job11976258（单 rank L16 16^3×32，B=2，rhs_tile=1/2）：c128 与逐源单解
  maxdiff=0.0，its [10,10]，max_true_rel 4.041e-9，1.53s，finite；c64 maxdiff=0.0，
  its [7,7]，max_true_rel 2.809e-7，0.806s，finite。Clover make c128 0.47/0.28s，
  c64 0.24/0.24s。剩余 L16 多 rank/mixed。


### 2026-12-26 — SW L16 A1 多 rank（2/4 rank）多 RHS 对齐
- Job11976544（2-rank grid(2,1,1,1) local(8,16,16,32)）与 Job11976640（4-rank
  grid(2,1,2,1) local(8,16,8,32)）：B=2 c128/c64，rhs_tile=1/2 与逐源单解全局
  maxdiff=0.0；2-rank c128 its[9,9]/true_rel5.451e-9/0.79-0.81s，c64 [7,7]/
  2.736e-7/0.33-0.35s；4-rank c128 [10,10]/2.406e-9/0.81-0.86s，c64 [7,7]/
  2.801e-7/0.52s；finite=True。剩余 mixed 多配置与共享批处理性能。


### 2026-12-26 — SW L16 多 rank 齐聚（x/2D xz/time-split + antiperiodic t）
- Job11976544 2-rank x-split、Job11976640 4-rank xz-split、Job11977938 2-rank
  time-split(1,1,1,2)+phase(1,1,1,-1)：普通 Clover BiCGStab multi-RHS B=2 c128/c64
  rhs_tile=1/2 与逐源单解全局 maxdiff=0.0；true_rel c128 2.406e-9..7.098e-9、
  c64 2.736e-7..2.801e-7，finite。Dirac 真残差经全 rank MPI allreduce。


### 2026-12-26 — SW L16 mixed 单 rank 对齐
- Job11978566（单 rank L16 16^3×32）：plain c128 its10/848.8ms/true_rel
  2.514e-9；`PYQSW_CLOVER_MIXED=1` its11/1705.8ms/true_rel 3.164e-10，vs plain
  maxdiff 3.442e-8/reldiff 3.390e-9，finite=True。L16 单源 cast/cache 开销使其慢于
  plain；L8/L16 mixed 单 rank 数值对齐已完成，多 rank/多配置待续。

### 2026-12-26 — A2 旧 Clover MG 入口真 Legacy-MG 路由与 L8/L16 对齐
- `cpp/qsw/src/qsw_host.c`：`applyCloverMultigridQsw`、persistent
  `PreconditionerInit/Preconditioner/GroupSolve/MultiRhs/End` levels=2 改走 native
  wide 33-point MG 内核（compact odd Schur `S_p`、`_MG_LEVEL1_*`、set_ptrs[30..33]）；
  `PreconditionerQsw` 为真正一 V-cycle；`MultiRhsQsw` 使用旧 planar
  `[parity][n_rhs]` 打包/解包（c64 返回 3）；`verifyCloverMultigridQsw` 优先 compact
  odd-Schur 验证（支持 MPI halo），compact 投影不匹配再回落历史 full-time 布局；
  c64 主循环容差下限 `4*FLT_EPSILON`；levels=1 保留 fine-only 参考，levels>2、
  不支持 outer mode 与 mixed persistent V-cycle 显式 fail-closed。
- SW 证据（最终库）：L8/L16 单 rank 与 2-rank grid(2,1,1,1) c128/c64 全部 PASS
  （Job11981339/11981425/11981489/11980811/11980894/11980982/11981117）：精确
  Galerkin rel 9.2e-13–5.6e-7，旧 MG vs direct wide MG diff=0，Dirac 全局真残差
  3.3e-16–1.6e-7，vs 独立 Clover BiCGStab rel 3.3e-11–5.1e-7，preconditioner vs
  独立 Python V-cycle rel 1.7e-16–1.4e-7，warm0，compact verify=0；回归
  Job11980705（levels1/2 verify2/0）与 Job11981359（旧 full-time lifecycle）通过。
- 运维经验：在 screen shell 中 `source /usr/sw/SACA/setenv-All-SACA` 会改写
  PATH/PYTHONPATH，随后直接 `bsub ... python3` 会落到缺 libpython3.6m 的 python；
  relink 后必须重新 `source setenv-swpython; source setenv-swpytorch; export
  PYTHONPATH=.../pyqsw_sw` 再提交。只改 host 时可用已编译 slave.o 快速 host-only
  重编+重链，避免整编 qsw_slave；长命令/后台编译后若 screen gate 不回到提示符，
  在该 screen 发 Ctrl+C/回车即可恢复。


### 2026-12-26 — A5 mixed fine64/coarse_c64 旧 MG V-cycle 对齐
- `legacy_mg_vcycle_odd` 补 mixed 分支（c64 site-major Clover/逆缓存、gauge 镜像、
  time-gauge 缓存，c64 mirror smoothing/restrict/coarse/prolong/post 后回写 c128）；
  L8 Job11982447 / L16 Job11982492 全部 PASS：Galerkin 4.34e-7/5.83e-7，旧 MG
  true_rel1.68e-14 vs direct diff=0，V-cycle vs 独立 c128 参考 rel1.35e-7，Group/
  MultiRhs 1.7e-14，old-vs-BiCG5.48e-11/5.68e-11；warm0；L8 c128 同质回归 Job11982563。
- 远程 host-only patch 上传后须用子 shell source SACA 编译器环境，避免污染 screen 登录
  shell 的 SWPython/PYTHONPATH；本次用 `(source ...; cd cpp/qsw && swgcc ... )` 保持
  bsub 环境正常。


### 2026-12-27 — 新任务书 logs/v20261227.txt 与下一阶段优化方案
- 活动任务书切换为 `logs/v20261227.txt`；`logs/v20261226.txt` 归档并保留 2026-12-26
  完整历史。新任务书写入下一阶段优化方案：
  * A1 M1–M3 真正共享 LDM/DMA 批 dslash/Clover/vecdot 内核（保持 full z-tile）、
    lockstep multi-RHS BiCGStab 与 mixed 复用；
  * A5/A6 非均匀 batch wide-MG/coarse 的 fused allgatherv 与通信耗时记录；
  * A2 levels>2 多层级旧 Legacy-MG、A4 local builder 性能/去重；
  * A10 配额门禁的 L32 outer/post 调优与 L48 生产/跨节点；
  * B1/B3/B5 真实进程 L16 规模 torch-qsw 对比、B6 新函数持续上游差分；
  * C4 `PYQCD_EINSUM_PROFILE=0` 278/278 回归与 SW 利用率/skills 吸收 KPI。
- B2 弃用项（`BatchedLocalSchur`/`BatchedLocalWilsonClover`/`build_stencil_local`）
  保持 N/A 不移植；旧任务书会话 Monitor `bnjguuse5` 已停止，新会话 Monitor
  `bocg9x1v6`（100 s，旧 `bozzp9tak` 到期重派）指向 `logs/v20261227.txt`；新独立 OS 守护
  `data/tmp/self_monitor_20261227.sh`（PID 18585，PPID 1）运行，旧守护 PID 2070
  已退出；旧日志保留。
- 代码注释/AGENTS（`pyqsw/qsw/torch_backend.py`、`cpp/qsw/src/qsw_host.c`、
  strict 头注释、`cpp/qsw/AGENTS.md`、`pyqsw/qsw/AGENTS.md`）与双语 docs/core/
  synchronization 已同步指向新任务书。

### 2026-12-27 — A1 M1 单 rank c64 plain 共享批默认启用与 alpha 半步修正

- c64 row-major batch compact Clover kernel（`compact=3`）与 lockstep 路径已
  默认启用（eligible 单 rank c64 plain multi-RHS：n_rhs 2..16、无 warm start、
  block-diag 可打包）；`PYQSW_MRHS_C64_BATCH=0` 回退 generic，c128/多 rank 自动
  回退。单源 `clover_prepare`/初始 `A_oo^{-1}` 的 dense 匹配实验无效，保持
  compact prepare 与 planar 直接 I/O。
- L8 maxdiff 1.192e-6 的根因是单源 BiCGStab 在 `||r-alpha v||<=tol` 时立即
  `x_o += alpha*pvec` 并跳过 omega 步；batch loop 补齐 per-RHS half-step 后
  L8 maxdiff0（RHS0 rel/its 与单源一致），L16 维持 maxdiff0。修改 `qsw_host.c`
  后仅需 host-only 重链（复用 slave.o）。
- 实测（生产库 1528881B sha256 `9d4c5ed7…94de0`、qsw_host.c `070f6dbb…00c3d`）：
  L8 B=4 c64 81.20/72.79ms（generic97.33/97.40ms，solve-only1.361/1.521）、
  L16 B=4 968.51/835.43ms（solve-only1.535/1.777）、L8 B=2/B=8 maxdiff0
  （Jobs12018405/12018105/12018166/12018258）；c128 未受影响。
- 任务书/双语文档/AGENTS/注释已同步；会话 Monitor `bhls45ru6` 到期重派
  `b3li7pv7d`，独立守护 PID18585 存活。

### 2026-12-27 — A1 多 rank plain c64 batch（x/t-split）与源码逐字节校验

- eligible 条件扩展为 geometry gate：单 rank 与 x/t-split 多 rank
  （`grid[1]=grid[2]=1`、偶 T）默认走 c64 plain batch lockstep；
  xz-split（`grid[2]>1`）仍回退 generic；`PYQSW_MRHS_C64_BATCH=0` 回退。
- L16 2-rank x-split c64 278.60/243.54ms（旧 generic 315.89/314.82ms）、
  2-rank t-split 342.52/308.60ms、4-rank x-split 132.91/131.51ms；
  c64/c128 maxdiff0、真残差/its/finite（Jobs12018867/12018944/12019045）。
- 运维教训：远端源若只缺注释也会生成不同库 hash；重建后必须核对远端
  `qsw_host.c` sha256 与本地一致（本轮 `a4b6a6b5…6c5c`，库 1528881B
  sha256 `8d5e2dae…3be9`），并清理 `.bak_*`/patch/log；L8 默认复核
  Job12019154 c64 81.086/72.501ms、maxdiff0。

### 2026-12-27 — A1 M1 c128 共享批与 c64/c128 默认启用

- c128 共享批：`qsw_dslash_batch_ldm_c128.h` 按 LDM 预算分组 RHS（tile 选择
  用最小 33 行保留 full z-tile），新增 c128 batch Clover 内核；host 新增
  c128 lockstep（`clover_mrhs_c128_solve`/helper），c64 与 c128 的 eligible
  plain（单 rank 或 x/t-split 多 rank，grid[1]=grid[2]=1、偶 T）均默认启用，
  `PYQSW_MRHS_C64_BATCH=0`/`PYQSW_MRHS_C128_BATCH=0` 回退 generic。
- c128 工作区 8 batch vectors（初始化 b__o=v、rhs_sym=pvec，iter0 pvec 直接
  copy rv，持久 static ≤512MB）；8-vec 初版误别名 sv/tv 导致 Job12019903
  真残差 1.32e3 fail-closed，改别名后通过。最终生产库 1562805B sha256
  `75ec81e9…c69a`；L8 默认 c128 134.87/114.90ms、L16 2019.84/1763.52ms
  (vs generic2064.87/2058.11)、2-rank x 560.21/499.69ms、4-rank x
  316.59/263.90ms，均 maxdiff0（Jobs12019541/12019650/12019977/12020012/
  12020091/12020291/12020579）；日志 v20261227023842.txt。
- 运维：远端源码必须与本地逐字节一致（本轮用 compressed slow upload 直接
  覆盖 host 后重编，避免 patch offset 留下 2 行差异）；Monitor 重派
  `bs43nu2vo`；独立守护 PID18585 存活。

### 2026-12-27 — A1 M1 xz-split batch 与单 RHS z 路径统一

- phase1 halo 头新增 Gz>1 支持（低/高面 pack、高面 backward-hop compact
  scalar hop），c64/c128 batch dslash 头支持 Gz>1；geometry gate 放宽为
  `grid[1]=1`（单 rank 与 x/t/xz-split 多 rank），env=0 回退 generic。
  单 RHS Gz>1 也切到 tiled phase1/p2，否则 batch vs scalar fallback 有 c64
  maxdiff7.177e-7 且更慢；统一后 maxdiff0。
- 最终生产库 1579249B sha256 `22174f6b…8f35`；L16 4-rank xz-split 默认
  c128 344.58/283.96ms vs generic367.45/333.89ms、c64 159.61/138.96ms vs
  generic164.87/163.43ms，maxdiff0；L8 默认回归 maxdiff0（Jobs12022558/
  12022045/12022150）；日志 v20261227032700.txt。Monitor 重派 `b50bd8xce`。

### 2026-12-27 — A1 M1 Gy-split 与任意 4D 多 rank batch 收束

- phase1 halo 新增 Gy>1 低/高 y 面 pack 与 backward-hop，batch 头去 Gy=1
  限制并修正 y 面索引，host/slave geometry gate/dispatch 泛化为任意 4D grid；
  single RHS Gy>1 同走 phase1/tiled_mr。最终生产库 1571820B sha256
  `52c36dad…e24c`；L16 4-rank xy grid(2,2,1,1) 默认 c128 306.27/248.59ms vs
  generic334.13/305.80ms、c64 156.24/138.40ms vs generic162.83/161.17ms，
  yz grid(1,2,2,1) c128 339.55/284.54ms、c64 160.52/141.69ms，maxdiff0
  （Jobs12022965/12023009/12023036/12023338）；日志 v20261227034600.txt。

### 2026-12-27 — A1 M3 mixed multi-RHS 复用

- c64 solver persistent workspace 覆盖所有 compact_mode；mixed B>=2 走
  row-major compact4（16-site 分块转置缓存 cei_rm/coi_rm、float scale 匹配
  单源），B=1 保持 site-major compact2；`rhs_tile=1` 不建 cache；误用 Clover
  矩阵 pack 导致真残差14.37 被 fail-closed 拦截后修正。
- 最终生产库 1579821B sha256 `8cf622d2…557d`；L16 mixed
  3529.50/2803.27→3283.44/2473.15ms（-7.0%/-11.8%），L8 mixed
  256.65/198.31→252.34/186.71ms，均 maxdiff0；plain L8 回归 maxdiff0
  （Jobs12023613/12023706/12024749/12024815/12024910）。

- 2026-12-27 续：mixed multi-RHS 外层 mws_* workspace 缓存（QswMixedCache，
  按 chunk 容量惰性分配/复用），L16 tile1 3281.73→3214.97ms（tile2
  2462.29ms），L8 253.47/185.99ms，maxdiff0；生产库 1579869B sha
  `cc44aa57…d74d`（host `7bf0905e…782c`）。

- **2026-12-27 非均匀 wide-MG fused batch / batch coarse 经验**（详见
  `logs/v20261227060900.txt` 与 `references/environment-facts.md`）：
  * axis-separable 非均匀 wide-MG fused batch 已默认启用（L16 6-rank
    grid(2,1,1,3) B2 0.698s vs 顺序0.771s=1.10×、B8 1.898s vs 3.086s=1.626×，
    true_rel3.541e-14/3.552e-14）。非均匀 coarse 默认逐 RHS 原生
    `applyMultigridACoarseSolveQsw`；host replicated scalar matvec 对该小 coarse
    块较慢（B2 0.222s vs 原生0.147s），host 变步长路径仅
    `PYQSW_MG_COARSE_HOST_NONUNIFORM=1` opt-in。
  * 排查发现 uniform batch coarse 原无 tol 早停，跑至 breakdown 约22 iters；
    加每 RHS 相对残差全 reduce 早停后 coarse_its 44→6（单次求解 coarse
    0.223s→0.147? 原生通道；host 通道 1.652→0.223s），注意 batch coarse 的
    `tol` 与单源 solver 契约一致。
  * 非均匀 B<=2 禁用 v8：8-lane 只填2 lane，B2 v8 fused 0.918s vs scalar
    batch 0.775s；B8 v8 满 lane 优于 scalar（B8 fused 1.898s）。`use_v8` 同时
    要求 Gy=Gz=1（非 v8 batch 已支持任意 4D）。
  * SW 构建经验：本轮仅改 host `qsw_host.c`，采用“备份原 source+so → patch →
    `swgcc -O3 -mhost -fPIC -DQSW_WITH_MPI ... -c qsw_host.c` → `-mdynamic -shared`
    复用 `build/qsw_slave.o`/`build/qsw_hop_span.o` 重链”，产物 1579946B sha
    `a83f4577…94a0`（host `3ab4439c…3e30`）；临时 patch/backup/probe/log 已清理。
  * 回归命令：`probe_a5_mixed_mg_mpi_nonuniform.py`（6 rank 非均匀 mixed MG）/
    `probe_legacy_mg_mixed_align.py --lat l8`（uniform 单 rank MRHS）/
    `probe_a5_mixed_mg_mpi_mrhs.py --lat l8 --grid 2,1,1,1`（uniform 2-rank
    MRHS）；所有优化迁移仍以 L8/L16 maxdiff/真残差 fail-closed 为准。

- **2026-12-27 A4 tagged builder 融合负经验**：不要把 builder 的 S 四步
  （H0→C_even_inv→H1→C_odd）在 c64 multi-rank 上直接换成
  `spawn_dslash_clover` mode1/3+site-major pack；数值虽与参考一致
  （L8 Galerkin3.805e-7/L16非均匀4.7485e-7），但 L8 2-rank stencil 0.247 vs
  0.212、L16 6-rank 1.216-1.224 vs 0.932-0.939 明显变慢（fused kernel
  固定成本在33×E小粒度下不划算）。已回退；详见
  `references/environment-facts.md` 与 `logs/v20261227062800.txt`。

- **2026-12-27 A4 tagged builder 批量 S 应用（正结果）**：
  compact Clover 可用时把 builder 的 33×E 个 run/probe S 应用按
  `apply_chunk`（默认4，`PYQSW_MG_TAGGED_APPLY_BATCH` 1..16，1禁用）合并为
  batch dslash+compact3 Clover，共享 gauge/Clover LDM/DMA；额外工作缓冲
  `3*chunk*vbytes`（chunk8 性能中性、内存翻倍，保持默认4）。L16 6-rank
  非均匀 stencil 0.932-0.939→0.800-0.807s（-14.5%）、L8 2-rank 0.212→
  0.151s（-28.8%）、L8 c128 0.323→0.271s（-16.1%，apply0.182→0.124），
  Galerkin/true_rel 与旧库逐位相同；生产库1579946B sha `541070f9…c50e`。
  与前一负结果（`spawn_dslash_clover` mode1/3 融合 builder）区别：批量共享
  多个 run 的 gauge/Clover 流量而非单 run 内融合，后者在小粒度下更慢。

- **2026-12-27 SWPyTorch 8GB cross malloc 与 B3 build_stencil 实机 PASS 经验**：
  ① `torch_backend.py` 中 `LegacyMultigrid.__init__(..., kappa=torch.Tensor([0.1]),
  u_0=torch.Tensor([1.0]))` 的默认张量在模块导入期即构造，SWPyTorch 2-MPE
  下会直接报 `malloc error ... 8589934592`；已修复源码默认参数为 None +
  函数内构造。
  ② 直接继承交互 screen shell 环境提交 SWPyTorch 作业会在 torch.zeros/einsum
  等 ops 报同一 8GB malloc error；改用 wrapper 在作业内 `source
  setenv-swpython; source setenv-swpytorch` 并 export PYTHONPATH/SWDNN/
  SWT_BLACKLIST 后 ops 正常（B1/B5/B3 成功作业一致）。
  ③ `apply_stencil_torch`/`_stencil_matvec_batch_torch` 的 `out += torch.einsum`
  在 SWPyTorch complex Tensor 上触发 `__iadd__` 派发错误，已改函数式
  `out = out + ...`；修复后 B3 真实 2-MPE build_stencil_mt MT_FAST/SLOW/BATCH
  maxdiff0、Galerkin rel2.436953e-7、两 rank SHA 相同，PASS（Job12032626）。
  详见 `references/environment-facts.md` 与 `logs/v20261227074200.txt`。

- **2026-12-27 L16 SWPyTorch 实机预算教训**：B5 compact parity 标准 L16
  16^3×32 真实 2-MPE（wrapper 内 source 环境、`-cgsp 64 -share_size 8192`）
  中 torch 导入 14.5s、x-split local dist 8 方法 238.78/238.81s finite，
  但 rank0 全格点单 rank `OperatorTorch` 参考 >8min 未完成，整作业预计
  25–35min，已按配额 bkill（Job12033419，v20261227081500.txt）。教训：
  SWPyTorch 实机 L16 成本由全格点单 rank 参考主导；提交前先按 case/方法
  预算，优先改用分块/NumPy/缩减方法子集参考，避免盲目长作业。

- **2026-12-27 A4 builder contract 批量 33**：`PYQSW_MG_CONTRACT_BATCH`
  默认12→33，33 shifts 一次收缩、null 重读3→1；L16 6-rank 非均匀 contract
  0.208→0.179-0.180s（-13.6%）、stencil0.800-0.806→0.780-0.790s；L8 2-rank
  stencil0.151→0.146s；c128 contract0.068→0.057s；内存 schur_batch
  33*vbytes（L24 6-rank E8 约+149MB/rank，可用 env 回退）。生产库1579946B
  sha `57025ba4…29dcc`（stab19），Job12034992/12035083/12035159。

### 2026-12-28 — 新任务书 logs/v20261228.txt 与缺口【必须全部完成】

- 活动任务书切换为 `logs/v20261228.txt`；`logs/v20261227.txt` 归档并保留完整历史。
- 新任务书 §4 将全部未闭合项/缺口标为【必须全部完成】：本地参考
  `refer/BlendingSystem` 工作流；native Legacy-MG levels>2 / CA-GCR/Chebyshev /
  coarse_assets；非均匀 coarse 全 RHS fused、混合/非均匀大规模 batch、L32 null
  setup；L48 全矩阵；真实 SWPyTorch L16 B1/B3/B5；`pyqsw.einsum` C 性能边界；
  私有模块与上游测试 harness 收口；LDM/KPI 审计。§5 仅保留明确 N/A/弃用项
  （strict-MG、CUDA/KUPL 等）。
- 监控重新派发：会话级 100s Monitor `bg9s1n9iz`（任务书
  `logs/v20261228.txt`，30m 到期立即重派）+ 独立 OS 守护
  `data/tmp/self_monitor_20261228.sh`（PID 文件
  `data/tmp/self_monitor_20261228.pid`，当前 PID 43006、PPID 1，心跳日志
  `data/tmp/self_monitor_20261228.log`，每 100s 输出
  `继续推进.任务书为[logs/20261228.txt]`）；旧 20261227 守护 PID 18585 已停止。
- SW screen `1997.sw`、`75946.sw` 保持 Attached 与 20s keepalive。

- **2026-12-28 G7 本地接口/测试 harness 收口（无 SW 配额）**：PyQCU 非 strict
  私有 solver/dslash 模块路径（`pyqsw/torch/{solver,dslash}/_*.py`）已补齐并委托
  本地 Torch 参考实现，公共入口对象身份一致；`_laplacian_eigen_mpi` 为真实域分解
  Lanczos（周期 halo + 全局归约，单/2-rank 4^3 收敛）。strict 模块
  `_multigrid_core`/`_strict_galerkin` 仅保持可导入并 fail-closed。本地测试 fixture
  放在非发行的 `pyqsw/testing/simple/`（独立 NumPy 真残差、MPI worker 原子发布/
  集体失败传播、LIME 读取）；DCU/NPU TileLang 入口仅作为可选 skip 驱动保留，
  SW 后端仍使用 `pyqsw.einsum`/`pyqsw.qsw`。本地完整套件 107 tests OK（1 skipped）；
  详见 `logs/v20261227233500.txt`。

- **2026-12-28 G2 原生 Legacy-MG 扩展与 SWPyTorch 大数组归约坑**：
  - `cpp/qsw` 已支持 levels 2..5（动态 transfer `e`、通用多级上下文、递归 V-cycle、
    通用 coarse apply/BiCGStab、CA-GCR/FGMRES outer、MR/Chebyshev smoother、CA-GCR
    block_dim bits24..31、`applyMultigridBuildTransitionNullVectorsQsw` ABI）；
    `mrhs` 支持全局/ranked/mapping `coarse_assets` 与 transition 缓存校验
    （`legacy_mg_cache_shapes(..., transition=k)`；transition=0 identity 哈希不变）。
  - **SWPyTorch 1.13 大数组归约坑（必须记住）**：SW64 计算节点 `torch.sum` complex128
    在 32768 元素精确，但 49152 元素返回 ~1e40 垃圾（实部/虚部 sum 返回 NaN；
    `torch.linalg.vector_norm` 返回 0.0）；`torch.linalg.inv` 因无 LAPACK 抛
    RuntimeError，且 `_faddeev_leverrier_inverse` 在 batch>=256 也因大 sum 返回非有限。
    解决：`pyqsw.cann.sum_chunked`（<=8192 分块，支持 dim）用于 `vdot`/batch 归约；
    `torch_backend._safe_sum_flat` 用于 `_vdot_compat`/norm；`inverse()` 用 64 矩阵
    分块 Faddeev 并校验有限性。L8 奇偶场 12*8^4=49152 恰好踩中，Torch Legacy-MG 曾因
    此 NaN，修复后 Torch cached L3 vs native relnorm 1.743e-15（Job12079537）；L16 Torch
    cached L3（原生 assets）vs native maxdiff1.472e-14（relnorm7.052e-18）。
  - 大文件从 SW 下载本地可用 paced screen-log 分块：64KB 子块 base64、每块 sleep
    0.05、按 `__C${i}__` 标记解析并逐块解码，最后校验全文件 sha（2MB 原始→约19s；
    1.6MB lib 与25MB L16 解均验证精确）。注意 screen `log off` 复位，同一 screen
    同时只保留一个 logfile。
  - G2 证据详见 `logs/v20261228022300.txt`、`docs/{en,zh}/core.md` 与
    `docs/{en,zh}/supplement.md`；本地 111 tests OK（1 skipped）。

- **2026-12-28 G3.1 非均匀 coarse 全 RHS fused allgatherv（负结果）**：在
  `applyMultigridACoarseSolveBatchQsw` 实现 opt-in 变长 `MPI_Allgatherv` 全 RHS 路径；
  L16 6-rank（Job12081114）、L24 6-rank（Job12081538）、L32 12-rank/2节点（Job12081610）
  B8 A/B：allgatherv 与 hostfused 逐位一致 diff0，vs native maxdiff≤1.1e-12、its/true_rel/
  finite 一致；耗时 native 1.936/11.547/14.448s vs allgatherv 2.221/23.101/36.888s
  （慢+14.7%/2.00×/2.55×），保留默认逐 RHS 原生并回退补丁；恢复 G2 源码库 1,614,911B
  sha `8ab0377d…`；详见 `logs/v20261228024200.txt`。

- **2026-12-28 G3 收口（G3.2 tiling 正结果 / G3.3 batch null 负结果）**：
  - G3.2：`applyCloverWideMgFgmresBatchQsw` 对 `n_rhs<=8` 保持直通单 tile；
    `n_rhs>8` 走统一分块循环，`n_rhs<=16` 默认 `tile=8`（`>16` 默认4；
    `PYQSW_MG_MRHS_TILE` 1..16 覆盖）。B=12 拆 8+4，8-RHS 块命中 v8/fused Schur。
    SW 实测（B12 c64 coarse E4 fine64）：L16 6-rank Job12090394→12090627
    4.019→3.162s（1.271×，最终库 Job12093850 3.293s），L24 6-rank Job12092238→
    12092045 26.484→19.315s（1.371×），L32 48-rank grid(4,2,2,3) Job12093200→
    12093291 9.940→6.734s（1.476×），compare Job12092359/12093400 maxdiff
    5.47e-12/2.47e-11 rel4.21e-14/3.69e-14；its/conv/true_rel/finite 保持。
    注意：L32 12-rank grid(4,1,1,3) B12（本地体积大）两次 share_size8192/4096
    均在 setup 后 SWCH `DST_RQ_INVALID` 挂起并 bkill；48-rank 生产网格正常，
    大 batch 探针优先用生产网格避免单 rank 本地大体积/通信异常。
  - G3.3：batch c64 null 内层求解（`PYQSW_NULL_BATCH=1` 复用
    `wide_mg_schur_batch_raw`+batch vec/dot/MPI）逐位 maxdiff0，但 L32 真实 LIME
    Job12091553 null14.9144–14.9146 vs14.9023–14.9030s（-0.08%）；`nv_iters=0`
    Job12091682 仅0.273s 表明14.6s 主导在 E 列 BiCGStab 逐列 S matvec；E=8
    Job12093488 base13.93–14.08s/batch16.25–16.40s 比 E4 base9.2s 更慢；
    batch c64 只摊薄 gauge/MPI、不减少逐 RHS 算术，E8/4-lane 无收益；负结果
    回退 G3.3/debug，最终源码仅含 G3.2 sha `9a6dd30c…`，远程库1,614,911B sha
    `3eca94ab…`；详见 `logs/v20261228100600.txt`。
  - screen 断联恢复经验：用户恢复后两屏前台可能是远端 `top`，发送单个 `q` 即回
    `[switp@...]` 提示符并让 keepalive 闸门恢复；日常命令可用 `stty -echo` +
    screen logfile + marker 捕获（`sw_screen_cmd.py`），上传用 `sw_upload_gz.py`
    （chunk256、paced，避免长行/过快导致 shell 进入 `>` 续行）。

- **2026-12-28 G5 真实 SWPyTorch L16 2-MPE 收口（B5/B1/B3）**：
  - **Torch inverse 性能坑**：`torch_backend.inverse()` 曾无条件按 64 矩阵分块，
    L16 c64 奇偶场 32768 个 12×12 inverse 需 512 次分块，SWPyTorch 上 B5 x-split
    构建 >10min 未完成；改为整批 `torch.linalg.inv`/整批 Faddeev 有限优先，
    仅非有限（SWPyTorch complex128 大 sum bug）才 chunk64，B5 x total 236.2s。
  - B5 Job12095591（L16 2-MPE x/t-split parity_only=True）：8/8 方法 maxdiff0/
    rel0/finite PASS；x total236.2s/op58.6s、t total233.7s/op58.7s。
  - B1 Job12099065（L16 2-MPE x-split support_parity=True，dof[12,4]，
    min_size2/max_level2/tol1e-4/max_iter6）：用 G2 全局 L16 parity 33-tensor
    assets（84,942,848B）按 x-split 切片（lonv x-block/coarse x 轴，本地 coarse
    4×8×8×8）经 mapping `coarse_assets` 传入；CONSTRUCT59.1s、INIT0.04–0.23s、
    SOLVE371.64s、it2、rel3.818823e-5 双 rank 相同、PASS。未缓存 init 在
    SWPyTorch 上 >30min，配额受限时优先用此缓存初始化优化；探针勿调用
    `tb.norm_torch` 做跨 rank norm（会走 `_mpi_compat` 文件归约而非测试
    FileComm），应用局部 numpy norm + FileComm.Allreduce，并复用
    `mg.op_list[0]` 避免重复构造 OperatorTorch。
  - B3 Job12099543（L16 coarse8^4 256-probe 子集：fine16^4/E2/128选点×2）：
    MT_FAST27.56–27.70s、MT_SLOW46.27–46.42s、MT_BATCH20.03–20.14s；
    maxdiff0/Galerkin0/SHA751a9192…/双 rank PASS。全8192 probes 参考单线程
    >20min 按配额 bkill；任务书 256 probes 口径已完成；中规模 fine8^4/coarse4^4
    512 probes 参考 Job12096110 maxdiff0/Galerkin1.96e-7。
  - screen 上传注意：目标文件若残留旧内容，`sw_upload_gz.py` 在某些情况下可能
    出现旧/新内容拼接（本次 runner 2006B=old+new），验证 wc/c 与行数，必要时
    先 `rm -f` 再上传；`stty -echo`+logfile+marker 探针命令稳定。
  - 证据/日志：`logs/v20261228115500.txt`；docs/{en,zh}/core.md、
    supplement.md 同步；本地 112 tests OK（2 skipped）；C 库不变
    sha `3eca94ab…`。

- **2026-12-28 G4 L48 全矩阵 / LIME provenance / 文档与工作簿收口**：
  - L48 12 源全矩阵 PASS（`logs/v20261228150100.txt`）：按用户要求生产使用
    48CG/96CG/192CG；192CG（32 节点×6CG）提交被配额拒绝（ret=-40 Exceed user
    avail resource quota），48CG mixed 尝试 Job12102982 >27min bkill，单节点
    6CG Job11959654 仅作 setup/内存边界（direct_out188544B≤225024B）。
  - Legacy-MG 48CG（8 节点×6CG，grid(6,1,1,8)，local(8,48,48,12)，Ht6，
    coarse factors 4,4,4,2 → lcoarse(2,12,12,3)）：point Job12100462
    load35.785/compact3.386/stout5.950/clover13.210/null82.791/stencil8.783s、
    solve822.774s/per68.564s/prod986.213s/max rel2.730e-9；wall Job12106389
    load46.410/compact3.387/stout7.133/clover6.110/null82.478/stencil8.770s、
    solve789.627s/per65.802s/prod958.146s/max3.972e-9；laplace Job12107120
    load42.405/compact3.392/stout4.036/clover5.558/null82.854/stencil8.783s、
    solve855.915s/per71.326s/prod1016.424s/max5.718e-9（its 67×12 /
    64×8+65×4 / 76×8+62×4，全部 conv1/st0/finite）。
  - mixed BiCGStab 96CG（16 节点×6CG，grid(4,2,1,12)，local(12,24,48,8)，
    Ht4，lcoarse(3,6,12,2)）：point Job12104020 load14.192/compact1.693/
    stout6.543/clover2.848s、solve1061.472s/per88.456s/total1114.349s、
    max rel4.561e-9；wall Job12105003 load17.533/compact1.695/stout2.534/
    clover2.858s、solve1053.733s/per87.811s/total1107.887s、max4.989e-9；
    laplace Job12105806 load15.729/compact1.696/stout2.592/clover2.852s、
    solve1128.003s/per94.000s/total1179.552s、max4.968e-9（all finite）。
  - 注意 total 语义：Legacy-MG `prod_total_s` 不含独立 check，mixed probe
    `total_s` 包含 check（工作簿保留 solve/check/raw 列与注释）。
  - L48 eigen assets：Job12102790 Stout boxes（grid(3,1,1,4) 12 ranks，
    ldims(16,48,48,24)，load64.637/stout129.841/boxes3/unitarity1.869e-10/
    total198.561s）+ Job12102908 Lanczos（1 rank，λ0=6.665573843532e-02，
    res5.146e-6，400it/401mv，total167.383s，eigen npy 5,308,544B）。
  - LIME provenance：基础头 Job12105727；完整 Chroma XML+8GB SHA-256
    Job12106248（1 node 作业排队至 16 节点作业后；总耗时约5min）；
    `lime_meta_full.json` 565,760B/gzip 21,184B；L24/L32/L48 sha256 前缀
    a49773fa/daa59a53/e3b27a2e，SciDAC suma/sumb 78701b4c/e66a379a / 3d0aeffd/d77be5d2 / 798198ce/6768db7f、Chroma 3.43.0/3.43.0/3.44.1；HMC 信息含 SEOPREC_CLOVER、
    clovCoeff 1.160920225783、stout n_smear1 rho0.125、beta6.2、boundary
    1 1 1 -1、LCM_STS_FORCE_GRAD n_steps 8/10/15、RNG seeds、StartUpdateNum=
    cfg。写入 `docs/PyQSW_final_measurements_20261228.xlsx`（21 runs、
    G1/G2/G3/G5/G6/G8 证据、9 图表、stab88 外部参考、LIME 两表）。
  - 文档/发布：Read the Docs 英/中重写为 PyQCU 七页结构（acks/overview/
    quickstart/core/auxiliary/install/supplement；删除 synchronization.md；
    quickstart/auxiliary 可运行脚本本地验证 PASS；sphinx -W 双语通过）；
    版本 0.2.0→0.3.0；生产库保持 sha3eca94ab…；本地 112 tests OK（2 skipped）。

- **2026-12-28 0.3.0 发布（`logs/v20261228151200.txt`）**：release commit
  `ade47b1` + 附注 tag `stab49` 推送 origin/gitlab 并同步 GitHub 镜像；PyPI
  0.3.0 上传（auto-mode 首次拦截，用户通过 AskUserQuestion 明确授权
  “Publish 0.3.0 to PyPI” 后成功）；sdist `pyqsw-0.3.0.tar.gz` 1,598,254 B
  sha256 `53a99e6bbd2d14f60265a5b3e93c2ab96d83ee264cd46ebbd3d04b7a4b4fb0b3`；
  PyPI JSON 与干净安装 0.3.0 通过。RTD en build 37002175 / zh build 37002176
  finished success at ade47b1，线上中英文七页 14 页 HTTP 200、标题 0.3.0、
  synchronization.html 404。最终工作簿
  `docs/PyQSW_final_measurements_20261228.xlsx`；Gitignore 按 PyQCU 风格显式
  白名单 `!docs/PyQSW_final_measurements_20261228.xlsx`（`.xlsx` 不在默认扩展
  白名单，必须逐文件加白）；收尾日志提交再打 `stab50`（follow stab49）推送。

- **2026-12-28 sw-qsw Legacy-MG 扩展实测（SW-tuned best_mg 更正）与新 `default_mg`
  预设（`logs/v20261228212000.txt`）**：按用户更正，`best_mg` 指 pyqsw 在 SW
  环境 tune 得到的 qsw-mg 自身 best_mg：`E=4/dof(12,4)/block4^4/FGMRES+MR/
  mu_pre=1/mu_post=28/restart=20/max_iter=80/tol=5e-9/coarse_max_iter=8/
  coarse_tol=1e-16/nv_iters=3/nv_tol=0.1/seed=42/PYQSW_MG_FINE64=1`。18 个真实
  SW 原生 run：{default_mg,best_mg} × {L24,L32,L48} × {24CG,48CG,96CG}；
  default_mg 为 PyQCU 风格 E20/block4^4/mu_pre0/mu_post20/restart5/max_iter500；
  L24/L32 12 源 B8+4；L48 4 源 B4 临时折中（L48 24CG best_mg 用 B2+2 适配
  restart20 内存，B4 会 status2 host memory）。全部 rank st=0/conv1/finite，
  总体 max true_rel2.799e-9（best 臂2.609e-9）。SW-tuned best_mg 在所有格点/CG
  获胜：default/best solve L24 1.349/1.357/1.247×、L32 1.720/1.878/1.950×、
  L48 1.010/1.632/1.251×（24/48/96CG；L48 24CG prod1.306×）。其通用参数组已设为
  `pyqsw.mrhs`/`pyqsw.qsw.mrhs`（qsw/torch）新 `default_mg` 预设：`dof=(12,4),
  mg_grid=(4,4,4,4), nv_tol=0.1, coarse_max_iter=8, coarse_tol=1e-16,
  coarse_tol_factor=1e9, outer="fgmres", smoother="mr", mu_pre=1, mu_post=28,
  min_size=4, restart=20`。注意：SW wide MG 必须 `PYQSW_MG_FINE64=1`；SW 网格/CG
  不同于 PyQCU；工作簿 13_Extended_MG_Scaling 18 行原始表，并整合进 02_Summary_Matrix（36 当前 cell）/03-06/09 明细与 44 图 dashboard（19 表 44 图）；10_Baseline_stab88 全 54 行参考（含 default_mg），10b 72 行全部 36 当前 QSW 行 × qcu/quda 对照（含 CG/role/源数，NOT config-matched），10d_QSW_Coverage 27 家族显式 CG 缺口，14_Chart_Annotations 44 行详细图注/配置目录；全簿批次统一 B8+4/B4/B2+2/B12 (tile=8)（无裸 8+4 等歧义变体）。commit `46ecc89…` + 附注标签 `stab61`（tag 对象 `9e604832…`，follow stab60）已推送 origin/gitlab；GitHub 镜像 main=46ecc89；RTD en 37010655 / zh 37010656 finished at 46ecc89；push 验证同步提交+附注标签 `stab62`（follow stab61）。

- **2026-12-28 pyqsw tune 功能检验与修复（`logs/v20261228212000.txt`）**：
  - `pyqsw.tools.tune` 命名/schema 修复：`pyqsw.tune.v1`、
    `pyqsw.solver.profile.csv`/`pyqsw.solver.record.csv`、默认
    `$PYQCU_ROOT/data/tune/pyqsw-tune.json` 或 `~/.cache/pyqsw/tune.json`、
    `pyqsw_version` 列；`solver_tune` schema 同步；env 保持 `PYQCU_TUNE*`/
    `PYQCU_ROOT`；适配契约测试 31 passed。
  - `mrhs.tune_solver`：改用 `_qsw_legacy_mg_outer_words` 编码（修 raw 手写造成
    bicgstab-mu0 变成 FGMRES/post20 重复臂）；前置 `fgmres-mu28-pre1`（SW
    best_mg）共12臂；多 rank Barrier + MPI-MAX 计时 + MPI-MIN 集体验收 + 仅
    rank0 写缓存。`pyqsw._mpi_compat` SW fallback `_Comm.Allreduce` 死锁修复
    （rank0 分支内多余 barrier 移除；新增本地回归）。
  - SW 实机：单 rank Job12121349 L8 新默认 preset init1.544s、samples12/
    total6.135s、best=fgmres-mu35（10 ok、mu0/bicgstab 未收敛 status1 记
    error）、cache pyqsw.tune.v1/profile+record 12行、二次 cached=True/
    dt0.0063s、应用后 run its1/rel4.533e-5 finite；2 rank Job12122425
    L8 grid(2,1,1,1) 两 rank 同 best=fgmres-mu20/seconds0.2672、samples12、
    cache/profile/record 一致、二次 cached=True/dt~0.007s、应用后两 rank run
    its2/rel1.500032e-5 finite 一致；修复前 2-rank Allreduce 挂起 Jobs
    12121785/12122311 bkill，直接 solve 对照 Job12122160 PASS（its2/rel
    1.231e-6）。
  - 本地完整套件 115 tests OK（2 skipped）；远程库/源码未改 sha3eca94ab…/
    9a6dd30c…。

- **2026-12-28 PyQSW 0.4.1 发布（`logs/v20261228212500.txt`）**：版本
  0.4.0→0.4.1（pyproject/__init__/Sphinx conf/overview/install/README/docs）；
  supplement 0.4.1 发行说明、core/overview/quickstart/auxiliary 自动调优章节
  与 `_mrhs.py`/`tune_solver` docstring 同步 SW-tuned 默认预设与 tune 修复；
  工作簿 00_README package=0.4.1、13_Extended_MG_Scaling 更新。Release commit
  `c9334c6e74f398715a16731f44efc28c3c6be5bf` + 附注 tag `stab58`（tag 对象
  `40a679e1682c0dc2e8a394076323972d16e56103`，follow stab57）推送
  origin/gitlab；GitHub 镜像 main=c9334c6 HTTP200；tag-chain PASS 60 tags。
  PyPI 0.4.1 上传成功（auto-mode 经 AskUserQuestion 用户选择 “Publish 0.4.1 to
  PyPI (Recommended)”）；sdist `dist/pyqsw-0.4.1.tar.gz` 1,600,224B sha256
  `7d3d385d0ae135bc567eaf540a55146dac6c2cabf91e60a00da226ee20ef2707`、228
  members、twine check PASSED；PyPI JSON size/sha 匹配；干净安装 0.4.1 成功
  （首次 simple 索引等待重试一次），`--version`/`--json` 0.4.1，
  `inspect.signature(pyqsw.mrhs.give)` 新默认预设与 tune 命名常量验证通过。
  RTD en build 37009305 / zh build 37009306 finished/success at c9334c6；线上
  en/zh latest 标题 0.4.1，七页共14页 HTTP200、synchronization 404。本地 115
  tests OK（2 skipped）、Sphinx -W 双语、form/data/diff/large-file 审计通过；
  收尾日志/状态提交另打附注标签 `stab59`（follow stab58）推送。0.4.0 已被
  0.4.1 修正（其错误的 default_mg 预设不应再使用）。

- **2026-12-28 标签消息格式修正（`logs/v20261228223700.txt`）**：stab61/stab62
  附注消息改为 `follow <prev>, 1. ...; 2. ...; 3. ...; [claude code].`；
  stab61 新 tag 对象 `9e604832…`（commit 46ecc89…）、stab62 新 tag 对象
  `6405af4d…`（commit 5ab50f9…）；用户授权后 force-with-lease 更新
  origin/gitlab；工作簿 sha256 132c39cc…、代码 0.4.1、C 库不变；sync 提交+
  附注标签 stab63（follow stab62）。
