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


## 历史实测与工作流程

登录节点只读摘要、待首次实测清单、工作流程与逐日实测记录已移至
[`references/measurement-history.md`](references/measurement-history.md)；
环境变量与可复用命令事实保存在
[`references/environment-facts.md`](references/environment-facts.md)。
执行 switp 任务时先读本文件“状态/硬约束”，再按需查阅上述两个 references；
新实测按“硬约束”追加到对应 reference 并同步本文件顶部摘要。
