# 核心功能

PyQSW `0.2.0` 是面向 `switp`（神威 SW 计算环境）的格点 QCD 移植，包含
PyQCU 兼容公共层（`api`、`cann`、`dslash`、`lattice`、`smear`、`solver`、
`tools`、`production`、`torch`、`qsw.mrhs`）以及以下组件：

- **`pyqsw.einsum`** — 与 `pyqcd.einsum` 公共 API 兼容的单 rank 规划与收缩接口
  （`contract`、`contract_path`、`contract_expression`、`PathInfo`、
  `shared_intermediates` 及 paths/backends/helpers/parser），并包含 `cpp/einsum`
  神威 SW64 从核原生后端（LDM/DMA 分块 GEMM 与通用从核内核）；
- **`pyqsw.qsw`** — `pyqcu.qcu` 风格移植，提供扁平 ABI 辅助、NumPy/torch 参考布局，
  以及 `cpp/qsw` 神威从核内核，支持 compact-parity Wilson hopping/dslash、奇偶 Schur
  Wilson BiCGStab/CG、3D Laplacian、确定性高斯 SU(3) 规范场（单/多 rank）、Stout
  涂抹，以及 Clover 构造/求逆/Dslash/Dirac/BiCGStab 入口；Wilson dslash/
  求解器、Laplacian、Gauss、Stout 与 Clover 均支持单 rank 与四维 MPI 进程网格多 rank
  （rank-local compact 场与 halo 交换；Stout/Clover 由 host 扩展一格 ghost 后复用
  LDM 内核）；
- **`torch_qsw` 参考基线** — `pyqsw.qsw.torch_backend`，用于正确性与同环境性能对照，
  覆盖 torch Wilson/Clover 求解器、Clover 构造/求逆/Dslash 与 Stout 涂抹；无 LAPACK
  的 SWPyTorch 构建下 `inverse` 自动回落纯 torch Faddeev-LeVerrier 实现。

`cpp/qsw` 核心算子使用从核私有 LDM（每从核 96 KiB）与 CRTS DMA 分块搬运 Wilson
dslash（单/多 rank）、向量更新、共轭点积、Clover 矩阵乘/构造/求逆、Laplacian、
Stout 涂抹与 Gauss 规范场生成；dslash 采用 cuda-qcu 的 6-complex SU(3) gauge 还原
以减少 1/3 规范场带宽（逐时间片检查前两行正交归一，非酉/通用 3×3 输入自动重载 9 行），Stout 将中心 gauge、staple 与邻块 link 矩阵驻留 LDM 完成
投影/指数更新，Clover 构造将 plaquette 邻块 link 与 144 行输出矩阵驻留 LDM，Gauss
生成按空间块在 LDM 内生成 72 行 link 后一次 strided DMA 写回，MG coarse dslash 将
spinor/hopping/sitting 行驻留 LDM 计算，MG restrict/prolong 与 Strict-MG 单 parity
restrict/prolong 将 fine/null/coarse 行分块 DMA 到 LDM 收缩，Strict 粗网格
hopping 将 center/邻居 spinor 与 link 行驻留 LDM 并共轭转置 backward link，Strict
prepare/reconstruct 的 onsite/compact join/hop 走 LDM/DMA 路径，fine MATPC 复用
LDM dslash 与 Clover apply 内核完成奇偶 Schur 预条件序列；Strict hierarchy/FGMRES
的大向量点积与更新在元素数达到阈值（`QSW_STRICT_OFFLOAD_MIN=32768`）时经 64 从核
LDM/DMA 卸载执行（含 `qsw_vec_slave` mode 5 缩放复制）。
多 rank 通信区分节点内 SW-MPI local rank 与全局 `MPI_COMM_WORLD` global rank。已提供
MG restrict/prolong/coarse dslash（coarse/wide 带 MPI halo；33-point coarse wide dslash）、coarse A BiCGStab、物理坐标 A-MG restrict/prolong（复用 Strict parity LDM/DMA）、Clover MG 生命周期入口（当前 fine-grid Clover BiCGStab 求解回退；verify 已支持单/多 rank 的 coarse level 几何/dtype、短向量 transfer 投影与 Galerkin 误差校验）、Strict-MG 单 parity restrict/prolong、粗网格 hopping、prepare/reconstruct/matpc 与 fine MATPC、null-vector 逆迭代构建与块局部 CGS2 正交归一化基础入口与
Clover 多 RHS 求解；Clover BiCGStab 解后以全场 `M x-b` 真残差 fail-closed 验收，
并支持 `params[57]` odd 块 warm start；单 rank 算子均已
LDM/DMA 化，多 rank Stout/Clover 亦通过扩展 ghost halo 支持，并在 L24 真实 gauge 上完成
12 rank/2 节点生产实测（Stout 热步约 1.13–1.24s/rank、Clover make+inv p0≈2.10s/p1≈1.40s）及
L32 真实 gauge 8 rank/2 节点 Stout 实测（热步约 3.96s/rank，unit≤6.55e-14），
以及 L24 12 rank/2 节点 Clover 求解实测（11 it、真残差≈9.67e-8）。
上游 `pyqcu.qcu` ABI 符号表面已全部导出（51/51；local/transition stencil builder 与
Strict 层级 Init/End/多层递归 VCycle/FGMRES 入口均已实现，VCycle 支持任意合法
start_level 的完整递归层级，FGMRES 实现真正右预条件 Krylov、warm start 与
递归粗层 V-cycle 预条件；Strict-MG coarse/matpc/prepare/reconstruct/VCycle/FGMRES
支持 MPI 多 rank（host boundary halo exchange + 全局规约），上游 1/2/4 rank
Strict 测试与 SW 2-rank Job `11840638` 通过；Clover BiCGStab 支持 warm start
与全场真残差 fail-closed 验收，LDM dslash 对非酉通用 3×3 gauge 自动回退 9 行加载；
`applyCloverBistabCgDslashQsw` 按上游 ABI 计算 Schur complement `S_p`，MG 基础
coarse dslash/wide 与 null-vector builder 支持多 rank，local stencil builder
采用 KUPL 23 参数 ABI 并支持短时间压缩轴）。
Clover MG 粗层真加速、更大规模多节点生产及本地参考工作流仍在开发中。原生后端在 SW 环境
使用随包 `make.sh` 在源码树外构建。

## 真实生产场景 L24/LIME 实测与 SW 内核调优

生产基准协议对齐 `stab88` AC9R T7/T8 工作簿（c128、QUDA 约定 Stout 1×0.125
dir_ignore=4、mass=-0.277、csw=1.160920226、atol=5e-9、t_boundary=-1、t=0 处
12 个 spin-color point/wall 源），并从 SW 在线 `lime_data/` 读取真实 LIME 规范场。
LDM dslash 采用 z 方向分块（`qsw_dslash_ldm_tiled.h`、`qsw_dslash_ldm_tiled_mr.h`）
与编译期特化 span hop（`qsw_hop_ldm_span.h`），x/time 切分布局的 phase1 halo 也经
LDM DMA 卸载（`qsw_dslash_halo_phase1.h`）。L24 6 rank 上 dslash 由 33.6ms 降至
9.0ms、Clover Dirac 由 96.9ms 降至 48.1ms；Clover 矩阵乘在所有站点均为 2×6×6
块对角时走 72 行紧凑路径，否则回退 144 行稠密存储，优化后 BiCGStab 每迭代约
0.087s。相对 AC9R 八卡基线的 L24/L32/L48 完整生产对比与算法级加速仍在推进。

真实生产实测（单节点 SW，当前优化内核）：L24 6 rank 12 point 源 solve 597.5s
（49.8 s/源、650-731 次 BiCGStab、真残差 2.55e-9；setup LIME 7.4s + Stout 2.8s +
Clover 5.3s，total 615.3s）。单核组 DMA 微基准：contiguous 读写 28.5 GB/s、
strided 23.9 GB/s、double 116.9 GFLOPS，dslash/Clover 已达 strided 带宽约 70-80%。
L32 4 rank（单节点最大等分）单源收敛 226.0s（877 it、setup 55.4s）。相对 AC9R
stab88 单源仍慢 13-61×；下一步需 multi-RHS 共享与 Clover 多重网格/混合精度等算法加速。
单节点 L48 在 multi-rank Clover 扩展 halo 路径（`clover_ext` 约 2.6GB/rank）超过单 rank 共享内存（x/time 两种 6 rank 切分均 OOM）；跨节点 12 rank（grid `(1,1,1,12)`）Clover p0/p1 各约 20s 成功，求解测量仍在进行。
多 rank Clover 构造新增 direct_out 模式：当扩展 gauge 的 LDM 内核容量满足时，在 LDM 内直接按本地 compact parity 布局映射写回调用者 Clover 缓冲，消除整扩展格点临时 Clover 分配（L48 约 2.6GB）；L48 单节点 6 rank grid `(1,1,1,6)` 因此可完成 Clover 构造（每 parity 约 20s）而不 OOM；L48 跨节点 12 rank grid `(1,1,1,12)` 单源 895 次迭代、solve 679.4s、total 792.0s 收敛。
direct_out 内存修复后，L48 单节点 6 rank grid `(1,1,1,6)` 单源完成：load 93.2s、Stout 25.3s、Clover setup 40.7s、solve 1456.6s（977 it）、total 1641.8s。融合 BiCGStab 内核（`qsw_vec2_dot_slave` 同时完成 out=a+alpha*b 与 ||out||²；`qsw_dot2_slave` 单遍算 <tv,sv> 与 <tv,tv>）使单 rank Clover BiCGStab 由 16.73ms 降至 14.65ms，并使 L24 生产单源 solve 由 51.23s 降至 49.37s，收敛与残差不变。

## 性能优化路线（2026-12-25）

当前 SW qsw 实测：L24 单源 49.365s（699 次 BiCGStab）、L32 226.005s（877 次）、L48 单节点 1456.591s（977 次）、L48 两节点 12 rank 679.419s（895 次），相对 AC9R stab88 单源仍慢 15–66×。单核组实测 contiguous 读写 DMA 28.54GB/s、strided 23.89GB/s、double 计算 116.85GFLOPS，当前 dslash/Clover 内核有效带宽 15–19GB/s，已接近 strided 上限。任务书 `logs/v20261225.txt` 的优化方案优先级为：真实 Clover 多重网格（slave 端 windowed stencil builder、coarse c64 资产、递归 V-cycle/FGMRES）、c64 Krylov+c128 残差精化混合精度、多 RHS 批量 dslash/Clover/向量内核共享 gauge/Clover 矩阵、低模 deflation、workspace 13→9 向量缩减、显式 doublev8/floatv8 SIMD、site-major/大段 DMA 合并与 DMA-计算双缓冲重叠、LDM Clover make 大 Ht 分块、L32 6 核组非均匀网格、跨节点更小 halo 切分（如 L48 `(3,1,1,4)`）以及 Setup/I/O 与资产缓存。每阶段须经 SW 计算节点 A/B 实测、真残差 fail-closed 验收，并同步日志/文档/技能。

### 上游同步率、SW 利用率与阶段交付约定（2026-12-25）

任务书 `logs/v20261225.txt` 另记录两类缺口。其一，上游同步率低：sw-qsw 虽然导出了
51/51 cuda-qcu ABI 符号，但行为/算法同步不足——Clover MG 生命周期入口仍回退 fine-grid
BiCGStab，stencil builder 为单 rank/full-grid spawn + host 收缩，多 RHS 为顺序调用而非
融合批处理，缺 mixed precision/coarse-c64 资产与调优行为，Laplacian time-grid 等路径仍
不支持；torch-qsw（`pyqsw/qsw/torch_backend.py`）仅覆盖上游 torch-qcu 的基础算子，缺
分布式 rollout/context、multigrid/Strict-Galerkin、混合/块 Krylov、GMRES/CA-GCR/CACG/
two-stage/Lanczos、Wuppertal/matul 等模块。需建立逐 API 的同步矩阵（实现状态、数值测试、
性能数据）。

2026-12-26 状态更新（torch-qsw，B1/B3/B4/B5）：torch 参考后端现已包含分布式 roll
上下文（`_mpi_roll` 移植）与全局边界 phase 限定、vdot/vdot_many/norm/norm_many/
block_vdot/batch_vdot/batch_norm2 的分布式全局 reduction、OperatorTorch
parity_only/粗 Galerkin 与批量 parity hop、可选 TileLang matmul 面，以及
LegacyMultigrid 核心层级（init/cycle：BiCGStab+周期粗网格校正、CA-GCR、FGMRES(10)、
MR V-cycle 预条件、warm start、parity 回填、coarse_assets 缓存与 solve_batch 批
驱动）。标准 L8（c64 8^3×16 dof[12,24]）与 3-level 小格点上与上游 torch-qcu 直接
差分均为 0.0；Strict-MG 仍为 N/A（已弃用）。逐 API 同步矩阵维护在
`synchronization.md`。SWPyTorch 单 rank LegacyMultigrid full/parity 已在计算节点
验证（c64 4^4，Jobs11993737/11993890）；真实多 rank torch 随后用独立 MPE
进程 + 文件 Sendrecv/Allreduce/Barrier 通信器 + `RMS_RANK`/`SJOB_STASK_NUM`
验证通过（2 rank c64 8×4×4×4 grid (2,1,1,1)：full-field/parity/full-batch/
parity-batch 全 PASS，全局残差1.87e-5/3.79e-5/1.87e-5/3.79e-5，
Jobs11998906/11999292；parity-batch 需将原地 `dest +=` 改为函数式加法以规避
SWPyTorch 1.13 complex tensor 派发问题）。真实两 MPE 进程 compact parity
OperatorTorch（x/t-split 8 方法）与全局单 rank 参考 maxdiff=0
（Job12008580）。SWPyTorch 下 Python 线程/fork
fake-MPI 仍不可靠，真实 L16 规模进程对比待续。

2026-12-26 晚间状态（SW qsw 对齐）：全偶 6CG grid (2,1,1,3)（B7）已通过
L8/L16 独立参考与 L24/L32 真实 gauge 验证（Jobs11997653/11997441/11997974/
11998298/11999757；L32 Clover+BiCGStab solve2.24–2.47s、rel3.879e-7 finite）。
axis-separable 非均匀 local dims 已贯通 Legacy-MG 栈（tagged builder/demux
MPI allgather 全局原点、batch wide-MG fused 路径；Jobs12002157/12004371/
12028892/12028950/12028988），
native Gauss/Stout 在非均匀 6-rank 上与单 rank 全局参考逐位 maxdiff0
（Jobs12002840/12004909）。plain/mixed multi-RHS 复用已算真残差去除重复
Dirac，使 L16 mixed 单源 solve 提升约4.4%、L16 plain c128 solve-only
0.988× 串行（L8 c64 1.018×）；L16 mixed multi-RHS 已在 2/4-rank 对齐。
plain multi-RHS 增加 per-call compact Clover 逆打包缓存 + 9-vec 工作区
复用（Jobs12011625/12011728/12012163/12012209）去除逐 RHS 重复打包与
工作区分配，solve-only 提升至 1.12–1.35× 串行（L16 c128 1.349/1.352×、
L8 c64 1.154×、all-in 2.36–2.80×，maxdiff0），生产库 1520252B
sha256 b16ccc4f…b813ff；2026-12-27 新增 c64/c128 row-major batch compact
Clover 内核（`compact=3`）与默认启用的 eligible plain lockstep 路径
（单 rank 或 `grid[1]=grid[2]=1` 且偶 T 的 x/t-split 多 rank；
`PYQSW_MRHS_C64_BATCH=0` / `PYQSW_MRHS_C128_BATCH=0` 可回退 generic），并补齐
与单源一致的 alpha 半步提前收敛判定，消除 L8 maxdiff（1.192e-6→0）。c128
新增 `qsw_dslash_batch_ldm_c128.h`（保持 full z-tile 的 RHS 分块）、c128
batch Clover 内核与 8-vec 持久工作区（≤512MB）。生产库 **1579869B** sha256
`ccef3c1b…64d5`：L8 默认 c128 multi134.87/114.90ms（solve-only1.421/1.578，
all-in2.830/3.234，its[10,9,10,9]，max_true3.085e-9，maxdiff0）、c64
80.14/71.63ms（maxdiff0）；L16 c128 2019.84/1763.52ms（vs generic2064.87/
2058.11ms，cold -2.2%/warm -14.3%，solve-only1.393/1.594、all-in2.737/3.084，
its[9,9,10,9]，max_true7.256e-9，maxdiff0）；L16 2-rank x-split c128
560.21/499.69ms（vs generic619.01/606.29ms）、4-rank x-split 316.59/263.90ms
（vs generic337.25/307.51ms）、4-rank xz-split c128 **344.58/283.96ms**
（当前 generic367.45/333.89ms）、c64 **159.61/138.96ms**（generic164.87/
163.43ms），maxdiff0；c64 L8/L16/2-rank/4-rank/xz 均 maxdiff0
（Jobs12018052/12018105/12018166/12018258/12018405/12018867/12018944/
12019045/12020091/12020291/12020579/12022558）；任意 4D 多 rank 分片
（Gy>1）已完成：4-rank xy-split grid(2,2,1,1) 默认 c128 **306.27/248.59ms**
（vs generic334.13/305.80ms）、c64 **156.24/138.40ms**（vs generic162.83/
161.17ms），yz-split grid(1,2,2,1) c128 339.55/284.54ms、c64 160.52/141.69ms，
均 maxdiff0（Jobs12022965/12023009/12023036/12023338）。mixed multi-RHS 也已优化：
c64 solver persistent workspace 覆盖 compact2/4，mixed B>=2 走 row-major
compact4（16-site 分块转置缓存 `cei_rm/coi_rm`、float scale 匹配单源）、
B=1 走 site-major compact2；L16 mixed 3529.50/2803.27→**3283.44/2473.15ms**
（-7.0%/-11.8%，solve-only0.771/1.005，its[11,11,11,11]，maxdiff0），
L8 mixed 256.65/198.31→**252.34/186.71ms**（maxdiff0）；后续 mixed 残差
matvec 复用 rfull scratch 去每 RHS 分配（中性，L16 3281.73/2477.40ms、
L8 252.70/186.04ms，maxdiff0）；外层 mws_* workspace 复用后 L16 tile1
进一步降至 3214.97ms（tile2 2462.29ms）、L8 253.47/185.99ms，仍 maxdiff0。真实 SWPyTorch 2-MPE compact parity maxdiff0（Job12008580）、
多 rank Legacy-MG 反周期相位 L16 2/4-rank PASS（Jobs12010478/12010554）。
剩余主要缺口：c128 batch dslash/Clover/vecdot 共享内核与多 rank plain 批路径、
真实进程 L16 规模 torch 对比、配额受限的 L32/L48 生产调优。

其二，SW 计算潜力利用率与本地保密文档技能吸收率低：单核组实测 strided DMA
23.89 GB/s、contiguous 读写 28.54 GB/s、只读 43.61 GB/s、double 计算 116.85 GFLOPS，
而当前内核有效带宽 15–19 GB/s、无显式 SIMD、无 DMA/计算异步双缓冲、无通信-计算重叠、
L32 单节点仅用 4/6 核组、L48 LIME 读入 93s 等；每个 benchmark 需记录活跃核组/从核、
有效带宽/峰值、GFLOPS、LDM 占用、DMA 调用/tile、spawn/join、halo/setup 占比、异步重叠
等 KPI；本地保密文档技能需建立结构化吸收矩阵（特性→代码→测试→KPI，不向公开文档复制
保密正文）。阶段交付方面，任务书记录用户约定：较大阶段性目标完成后需执行 commit+tag+push
（push~tag），push 前完成本地测试、Sphinx、form/数据边界/diff 与大文件检查；PyPI/RTD
发布仍需单独明确授权。

### L24 优先迭代门禁（2026-12-25 用户硬性要求）

按用户硬性要求：在 L24 达到 cuda-qcu 性能之前，仅使用 L24 进行快速迭代；L32/L48 生产实测
冻结（已按此中止运行中的 L48 跨节点 `(3,1,1,4)` 作业）。任务书 `logs/v20261225.txt` 的
门禁为：L24 在 stab88 协议下至少达到 12 源 total ≤47.492s、per-source solve ≤3.231s
（以 AC9R QCU mixed batch4 为参考；最终目标仍是显著超越 AC9R 八卡 2.109–3.231s/源），
记录 SW 实测证据后才恢复 L32/L48 生产实测。
按 2026-12-25 算力节约指令，已停止 L48 跨节点作业；L24 门禁期间不提交 L32/L48 或长时
生产作业，L24 快速迭代使用单源/小迭代短作业（如 10–50 it 测每迭代斜率），提交前后检查
`bjobs -a`，及时 `bkill` 不需要任务，避免残留/重复长跑。

最近 L24 快速迭代结果（2026-12-25 01:36）：Clover BiCGStab solver workspace 由 13 降为
9 向量并采用 in-place mode-2 Clover apply；1 rank ABI/probe 与 L24 6 rank 10 it 检查通过，
真残差逐位一致 `1.953134e-02`（source 1.095–1.105s）。混合精度原型：c64 单迭代约
41.7ms（较 c128 约1.69×），527 次达 rel=6.38e-7；但两轮独立 c64 解共1088 it/45.38s，
相较 c128 单解49.37s 仅约5%收益，因此 A2 下一步改为迭代内 c128 reliable residual update
或 c64 预条件 c128 FGMRES，而非两次完整求解。
L24 混合精度容差调度实测：首轮 c64 atol=1e-4（240it/10.11s，残差4.96e-5），随后 c64
c128残差修正 atol=1e-5（518it/21.66s），最终 c128 真残差2.76e-9，solve 31.78s（含首次
c64 cast 约33.2s），相对 c128 单源49.37s 约1.49× 加速。
混合精度 c64 Krylov / c128 残差驱动已接入 C host（`PYQSW_CLOVER_MIXED=1` opt-in）：按
gauge/Clover 指针缓存 c64 cast（half_sites<=300000，L24/L32；L48 自动回退 c128），首轮
c64 解默认 atol=1e-4，随后以 c128 真残差做 c64 修正（默认 atol=1e-5），保持 c128 ABI
输出与 fail-closed 真残差验收。L24 6 rank 单源实测 solve 34.724s（source34.14s、总迭代
777、真残差2.606e-9），相对 c128 单源49.365s 约1.42× 加速。
L24 混合精度将修正容差调至 2e-5（Job `11862211`）得 solve 33.131s（source 32.56s、739 it）、
final c128 真残差2.672e-9，相对 c128 49.365s 约1.49–1.50×；默认仍保留 corr_atol=1e-5 以留余量。
Clover apply LDM 内循环改为原生标量类型 `T` 计算（c128 保持 double，c64 使用原生 float），
L24 混合驱动（corr_atol=2e-5）实测 solve 32.527s（source 32.0s、729 it、真残差2.785e-9），
相对 c128 单源49.365s 约1.52×。
混合精度缓存将 c64 Clover 逆矩阵打包为 site-major `[half_sites][72]`，由
`clover_apply_compact_sm_c64` 每块一次连续 DMA 取矩阵；L24 混合驱动（corr_atol=2e-5）
实测 solve 29.926s（source 29.31s、729 it、真残差2.692e-9），相对 c128 49.365s 约1.65×。
SW 已完成真两层 Clover MG 原型：分布式 tagged 33-run Galerkin stencil builder
（`applyMultigridBuildStencilTaggedQsw`）在小格点与旧精确 builder 相对误差
c128 6.2e-16/c64 3.0e-8，2 rank 为 8.8e-16/4.3e-8；宽 33 点两层 MG FGMRES
（`applyCloverWideMgFgmresQsw`）c128 13 it、真 Dirac 残差 6.6e-11（2 rank 7.36e-11）。
L24 6 rank E=2 原型可正确运行但收敛慢（50 it rel7.84e-4），builder E=2 13.27s/rank，
下一步优化 E=12 null/contraction 与 setup。

LDM 容量利用是硬性性能要求：SW 单从核在默认 `-cache_size 0` 下有 256 KiB 软件可管理
LDM；库默认 LDM pool 改为硬件最大可用容量（实测最大运行安全池为 225024 B / 219.75 KiB：256 KiB 扣除 64 B 工具链头部、
约 26.5 KiB 运行时/库保留私有 LDM 与约 10.5 KiB 动态余量，`ldmreport`/swld
静态 LDM 251656 B），不再默认缩在旧 96 KiB 子集；各内核须按全池布局以支持更大
tile/DMA 段长、双缓冲与批量收缩。任何 LDM 布局改动必须保证私有 LDM 总量 ≤ 256 KiB
并记录实测占用。通信方面，同节点 peer 走 SW-MPI local communicator，跨节点走
`MPI_COMM_WORLD`，halo 采用两阶段非阻塞交换；独立 halo/Allreduce 延迟与重叠 KPI
仍需后续插桩。
最大化 LDM 过程中确认的 SW 工具链约束：swgcc 7.1 从核符号约 27 字符上限（改短名
qsw_hsp128/qsw_hsp64 并拆分 qsw_hop_span.c）、CRTS 单次 DMA >~32KiB 在大 tile 失败
（所有 DMA 改走 ≤32KiB 分块封装）。225024B LDM 池下 L24 E=2 tagged stencil 由
13.27s 降到 5.06s/rank（fill0.32/apply1.04/contract0.97/demux2.54s），Clover setup
5.23→3.46s。

在 L24 6 rank 真实生产格点、225024 B LDM 池下，分布式 tagged 33-run Galerkin
builder 在 E=2 时耗时 2.47s/rank（tag0.27/fill0.32/apply1.07/contract0.53/从核demux
0.11s；旧 13.27s），E=8 时 10.06–10.13s/rank（fill1.29/apply4.25/contract3.55/
demux0.53s；旧 31.36s）。宽 33 点两层 MG FGMRES 的 stage profiler
（`PYQSW_MG_FGMRES_PROF=1`）在 L24 E=8、nu_post=0 下 20 次外层迭代实测：
pre-smooth0.50s、restrict0.11s、coarse BiCGStab3.09s、prolong0.28s、Arnoldi
matvec0.44s、ortho0.24s（coarse 约占 solve 63%；跳过冗余残差 matvec 后 solve
从5.65s降到4.98s，残差1.167e-2逐位一致）。宽粗算子内核改为整 z-line 流式：
每个 stencil slot 一次 strided DMA 行搬运（DMA 调用约降12×；小格点正确性 c128
4.7e-16/c64 1.0e-7），但 L24 E=8 coarse 仅从3.27s降到3.09s：内层 33 点矩阵向量乘
仍提升为从核标量 double（`qsw_acc`）计算，因此下一步核心是原生类型/显式 SIMD
计算而非继续减少 DMA 调用数。多 RHS 与混合精度仍是优先项：
`applyCloverBistabCgMultiRhsQsw` 当前逐 RHS 串行且不共享 gauge/Clover 读取；
任务书已记录 M1–M8：fused batch LDM dslash/Clover、lockstep/block multi-RHS
BiCGStab 驱动、混合多 RHS c64/c128 精化与批量 MG 内核。

L24 混合精度单源 profiling（Job11889067，6 rank，c64 共754it，solve29.42s，真残差
2.613e-9）：c64 BiCGStab 时间中 Wilson dslash 占63–64%（约23.4ms/it），compact Clover
apply 占23–24%（约8.7ms/it），vec/dot/spawn 等约占13%。hop-span 内核汇编仅含 scalar
fmuls/fmuld，即使显式 `-ftree-vectorize` 仍无 SIMD 向量指令；SW 从核 `floatv8` 与
`shared_include/simd.h` 的 `simd_load/store/set_floatv8` 经小样可编译。已实现并验证多 RHS
batch Clover apply、batch vec/dot、lockstep c64 BiCGStab、mixed multi-RHS 与 batch c64
phase1/phase2 dslash（含批量 MPI halo 交换）：小格点3源9it rel~1e-10 PASS，L24 2源
true_rel2.68e-9/1.16e-9，但 solve68.61s（34.3s/源）仅较串行dslash快3.8%，仍慢于单源
mixed29.93s，因逐 RHS 标量计算/DMA 主导。下一步为显式 floatv8 SoA 多 RHS SIMD 内核
（8 RHS 车道）覆盖 dslash/Clover apply/vec-dot。

已实现并 A/B 验证显式空间-SoA floatv8 混合精度路径：向量拆为 re/im 平面，
gauge/compact Clover inverse 使用 SoA 平面，`qsw_hsp64_soa` 每个 floatv8 处理8个空间
站点（汇编含 vlds/vsts/vmuls/vadds/vsubs）。数值正确：小格点8³×16 SU(3) mixed_simd
真残差3.415e-10、dslash1.97e-9 vs 旧内核、Clover/dot逐位一致；L24 6 rank 755 it
真残差2.841e-9。但 L24 solve 40.888s 慢于旧 c64 混合路径29.420s：每轮 dslash
（5.62s vs 5.72s）与 Clover（2.19s vs 2.12s）基本不变，因 strided DMA 带宽受限
（9行 SoA gauge 增加流量抵消 SIMD 计算收益），且标量 SoA vec/dot 慢约4×（19.3 vs
4.98ms/it）。因此 SoA SIMD 路径改为 opt-in（`PYQSW_CLOVER_SIMD=1`），默认恢复旧路径。
另测试 MG null 向量 MR 平滑（`PYQSW_MG_NULL_SMOOTH`，10步1.86s），L24 E8 20it
mg_res仍为1.286e-2无改善，保留opt-in。下一步聚焦减少内存流量（RHS-lane v8 多源共享
gauge/Clover 矩阵）和/或降低迭代数。

已支持并验证 L24 生产使用更多核组：单 SW 计算节点硬件为 6 核组（`/proc/cpuinfo
cpus active=6`），因此 12 核组通过两节点各 6 MPE（`bsub -N 2 -np 6 -cgsp 64`，
grid `(6,1,1,2)`，local `(4,24,24,32)`）实现。L24 生产 mixed 单源 Job11892578
12核组实测：solve **18.303s**（单节点6核组29.420s，1.61×），total30.693s，
真残差3.105e-9，771 it；load5.385s、Stout3.619s（跨节点 x-halo 开销上升）、
Clover2.191s。c64 round1 245it/5.478s（dslash3.727/clover1.118/other0.636），
round2 526it/11.709s（dslash8.00/clover2.40/other1.30）。后续 L24 基准同时记录
6核组与12核组结果。

已实现 RHS-lane `qsw_v8` 多 RHS 内核（opt-in `PYQSW_MRHS_V8=1`）：8 个 RHS 打包在
floatv8 车道中共享 gauge/Clover 装载，含 site-major Clover apply、dslash phase1/phase2、
vec/dot 内核。小格点3源测试通过（rel7.6e-11/3.8e-11/1.2e-10，maxdiff7.46e-10）。
L24 12核组（2节点×6，grid(6,1,1,2)）2it profiling：batch调用total1.081s（prep0.137/
recon0.123/dslash0.287/clover0.024/vecdot0.510）。Clover apply 因矩阵共享约3×/RHS 加速，
但 dslash 源旋子与 MPI halo流量随8 RHS线性放大，且 vec/dot 标量double循环极慢，batch8
总耗时远慢于12核组单源mixed solve（18.303s）。因此 v8 保持 opt-in，默认继续12核组
单源混合路径；后续需减少halo/源流量（如节点按t切分）、vec/dot融合/SIMD化，或用真正
低模/多级MG降低迭代数。

进一步扩展至24核组（4节点×6 MPE，`bsub -N 4 -np 6 -cgsp 64`，L24 grid
`(3,1,1,8)`、local `(8,24,24,8)`、Ht4）实测（Job11895282）：solve **12.372s**、
total **19.602s**、真残差2.525e-9、767 it；load4.206s、Stout1.365s、Clover1.046s。
相对单节点6核组solve29.420s为2.38×，相对12核组18.303s为1.48×。时间维切8 rank降低
单rank空间面与halo体积且满足LDM Clover/dslash容量；更高核组可作为L24生产/迭代候选，
但需权衡算力预算。

24核组拓扑敏感：`(6,1,1,4)`（local `(4,24,24,16)`）solve **10.886s**/total
**18.884s**（Job11895721，残差2.816e-9，758it），比`(3,1,1,8)`快12%，因为x邻居
留同节点且跨节点t面减半。`(3,2,1,4)`（Job11895616）solve34.710s偏慢，原因是
`Gy>1`破坏phase1快速分派条件（`grid[1]==grid[2]==1`），回退到全量标量
`dslash_c64`；要采用该类网格需先给phase1补y/z面halo支持。

L24 24核组 `(6,1,1,4)` 的 `spawn_dslash` 分项 profiling（Job11896528，round1
243it/974 spawns）：phase1 0.444s、MPI halo 0.311s、phase2 1.547s（每spawn
0.456ms/0.319ms/1.588ms，phase2占67%）。phase2 每spawn 每rank搬运约21MB
gauge/source +1.8MB输出（≈13.4GB/s，为单核组strided DMA峰值23.89GB/s的56%），
是DMA带宽受限而非算力受限；这也解释了此前空间-SoA floatv8 hop未获加速。

在 `(6,1,1,4)` 上做负载均衡A/B（Job11897214）：phase1 x面切64个span72小块、
phase2改为span96（192 tiles，3/slave），solve退化到13.417s（比10.886慢23%）。
per spawn：p1 0.456→1.20ms、mpi0.32ms持平、p2 1.588→1.644ms。SW上大量小DMA
并发调用/争用开销大于均衡收益，两项已回退，`(6,1,1,4)`原样保持最佳10.886s solve。

针对96行/64从核不均，hybrid tiling让每从核仍做2个tile：1个full-z row(192 sites)+
1个half-row(96 sites)，负载均衡为288 sites。Job11897948 `(6,1,1,4)` solve由
10.886s降至**10.571s**（total18.726s，rel2.816e-9，758it）；p2/spawn
1.588→1.470ms，p1/MPI保持0.45/0.32ms。

第四LDM缓冲`ldm_own`每个spawn仅一次DMA载入tile自身source，并在z/time方向复用
（仅边界Ht slice仍从global读取）；Job11898648 `(6,1,1,4)` solve **10.263s**
（total18.123s，rel2.816e-9，758it），p2/spawn 1.470→1.378ms。24核组最佳序列：
12.372(`(3,1,1,8)`)→10.886(`(6,1,1,4)`)→10.571(hybrid)→10.263s(own-source)。

扩展至48核组（8节点×6 MPE，grid `(6,1,1,8)`，local `(4,24,24,8)`，Ht4，
Job11898802）solve **7.484s**/total **14.406s**/rel2.855e-9/it766；相对24核组
10.263s提升1.37×而非2×：p2/spawn降至0.923ms、Clover0.29ms，但p1仍0.429ms
（x面tile固定span768，单slave hop工作量不随rank数下降），MPI每spawn0.223ms。

phase1 x面span上限设为256（单次strided DMA 24.6KB）：48核组Job11899120 p1
0.900→0.643s，solve 7.484→**7.081s**（rel2.855e-9/it766）。

mixed容差调优（24CG `(6,1,1,4)`+phase1 cap256）：`CORR_ATOL=1.5e-5` solve
9.627s/738it/rel2.831e-9（Job11899222）；`CORR_ATOL=5e-5` solve9.116s/690it/
rel3.504e-9（Job11899329，仍<5e-9）。默认保留1e-5以留fail-closed余量，生产可
经env选3e-5~5e-5。

phase1 time面异步DMA批量gather（12/18个CRTS_dma_iget_stride+单wait）实测
p1=0.647s对同步0.643s（Job11899647）基本持平，说明小strided gather并非等待
延迟受限；已回退。

当前L24生产mixed单源最佳（5e-9 fail-closed）：24核组(6,1,1,4)默认corr_atol
solve10.263s / CORR_ATOL=5e-5 solve9.116s；48核组(6,1,1,8)（8节点）solve
**7.081s**（total14.45s，Job11899120，默认corr_atol，含cap256 phase1、hybrid
tiling、own-source LDM复用）。L24门禁（约3.23s solve）仍开放；下一步需要真实
低模/多级MG降~700次迭代、继续削减p2流量，若无算力预算不建议超过8节点。

当前L24生产mixed最佳：48核组(6,1,1,8)+`CORR_ATOL=5e-5`（Job11900138）
solve **6.450s**/total **11.879s**/rel **3.589e-9**(<5e-9)/it **693**；round2
451it/3.662s：dslash2.629(p1 0.550/mpi 0.413/p2 1.663)、clover0.518、other0.515。
比默认corr 7.081s快8.9%，比单节点6核组29.420s快4.56×；距~3.23s门禁仍差约2×。

c64 site-major Clover apply增加寄存器分块列扫描（每个6x6 block的source分量
只载入一次并累加6个输出行，保持求和顺序）：48核组+CORR_ATOL=5e-5 Job11900710
round2 msym_clover 0.518→0.468s（-9.7%），round2 total3.662→3.600s；solve6.486s、
残差3.589e-9、693it与Job11900138逐位一致。

48核组+CORR_ATOL=5e-5两源鲁棒性（Job11901861）：solve12.912s（每源6.456s）、
迭代670–693、残差3.589e-9、total19.433s；两源均PASS。按每源外推12源total≈83s，
约为门禁47.492s的1.75×（为节约算力未跑12源整作业）。

继续扩展至96核组（16节点×6 MPE，grid `(6,1,1,16)`，Ht2，Job11902071）已饱和：
solve **5.995s**/total **10.070s**/rel3.351e-9/it683，仅比48核组6.450s快7.6%。
round2 439it/2.806s：dslash2.054(p1=0.549,mpi=0.288,p2=1.214)、clover0.267、
other0.484；p1与vec/collective固定延迟不随核组下降，p2仅降27%。48核组(8节点)
为最佳性价比；剩余门禁需算法级MG/降迭代与同步延迟优化，不再向上扩核组。

BiCGStab每iter两次`vec2_dot`的norm全局reduce可用`PYQSW_NORM_CHECK=8`周期化
（Job11902581）：other 0.515→0.489s、round2 3.600→3.553s、solve6.410s/it696/
rel3.129e-9；收益仅1–2%且改变停止迭代，默认保持1，env opt-in。

E=8随机block-orthonormal null的两层Clover MG收敛检查（Job11902970，单节点6 ranks）
80迭代后dirac_rel仅2.42e-3（solve18.88s；stencil11.8s；coarse占12.14s=64%），
20迭代为1.17e-2。外推到1e-9需~400it，当前随机null MG不可行；需真实低模null
向量（inverse iteration/更大E/多级）与更快coarse算子。

将c64 site-major Clover apply融合进dslash phase2 tile内核（消除每iter 4个
Clover spawn及中间向量写读，保持求和顺序）：48核组+corr5 Job11903742 solve
6.486→**6.248s**(-3.7%)，残差3.589e-9/693it逐位一致；round2 3.600→3.484s，
msym_clover0.464→0，p2 1.662→2.015（含融合乘）。

融合路径在24核组（span_cap192，LDM占用198144B/225024B）验证（Job11903946）：
solve8.511s vs融合前9.116s（-6.6%），rel3.504e-9/it690逐位一致。

融合dslash+Clover叠加opt-in `PYQSW_NORM_CHECK=8`：Job11904121 solve **6.208s**/
total12.220s/rel3.129e-9/it696（round2 448it/3.424s），略优于默认check融合6.248s；
默认保持check_every=1。

在mixed cache中预计算phase1 time高面9行gauge切片`[2][9][Ft]` c64，以单次
rows=9 DMA替代每时间chunk的6次strided gather+recon：Job11906597 solve
**6.095s**(-2.4%)、round2 3.368s、p1 0.548→0.484s、p2 2.015→1.970s，残差
3.589e-9/693it逐位一致。

TGC+融合dslash/Clover+opt-in `PYQSW_NORM_CHECK=8`组合（Job11906806）：solve
**6.014s**/total12.677s/rel3.129e-9/it696；round2 3.317s（p1 0.487/mpi0.390/
p2 1.958/other0.480）。

TGC在24核组（Ht8、Ft2304、span192）验证（Job11906976）：solve8.375s vs
8.511s（-1.6%），rel3.504e-9/it690逐位一致。

opt-in `PYQSW_MRHS_V8` 多RHS vec/dot 内核改为 floatv8（8 RHS lane、32元素float块
转double）：小格点SU3 Job11907761 与legacy差6.66e-12；L24 24核组2it profile
Job11907907 total0.348s/2it（dslash0.072/clover0.011/vecdot0.133），vecdot仍主导，
batch8每RHS仍慢于融合单源路径，保持opt-in。

L24 48核组12源真实生产实测（Job11909032，PROD_NSRC=12，融合+TGC，
CORR_ATOL=5e-5）：solve **78.533s**（每源6.544s）、total **84.990s**
（load3.270/stout1.187/clover1.697）、max_rel_res **4.461e-9**（12源全部<5e-9
fail-closed通过）、迭代638–1073；对门禁47.492s为 **1.79×**。

从核编译加 `-funroll-loops`（Job11909852）：solve6.088s、round23.355s、
other0.513→0.482s，残差3.589e-9/693it逐位一致；保留该选项。

**移植与验证总纲（2026-12-25 19:00 用户最新指令）**：本库是对 `PyQCU`
（`cuda-qcu`，可用 `kupl-qcu`/`torch-qcu` 做 L8 数值平替参考）与 `PyQCD`
（尤其 `pyqcd.einsum`）的**逐功能移植**；每个 API/内核必须先在与参考相同的
L8 格点上做数值比对（布局、dtype、boundary phase、单/多rank、max/相对误差、
真残差、迭代数），再判断算法与性能。此前 L24 MG 使用随机 block-orthonormal
null（nv_iters=0），以及首次 inverse-iteration E4/nv_iters=1 测试（Job11918797：
20it dirac_rel1.737e-2），都不等价于 CUDA-qcu MG 算法/配置；MG 现按组件清单
（null builder、CGS2、restrict/prolong、tagged 33点 stencil、wide coarse
dslash、coarse Krylov、fine MATPC、MR smoother、V-cycle/FGMRES）对照
torch/kupl 在 L8 逐项审计、修正后再做 SW 性能优化。已验证保留的 SW 优化
（融合 dslash+Clover、TGC、corr5；12源 total 84.990s）不受影响。

**L8 逐功能审计结果与 MG 修复（2026-12-25 19:00–20:45）**：c64/c128
`local_orthogonalize`/`restrict`/`prolong`（Job11919377/11919927）、基础/宽
33点粗 dslash（11920090/11919622）、粗 BiCGStab（11920312）、null builder +
tagged 33点 stencil 对精确 Galerkin `P^H S P`（单 rank 与 4-rank X+T MPI：
11920835/11924346；c64 ~4e-7、c128 1.05e-12）、c64/c128 全链路 wide FGMRES
（11921320/11921498）、物理 prolong/restrict（11922699）、L8 生产参数收敛
（11921577：BiCG 8it、MG 4it）均 PASS；本地 PyQCD/PyQSW einsum 278/278 项
一致。审计中定位并修复：残留环境变量 `PYQSW_MG_NULL_SMOOTH=10` 等污染；
null builder 内部 atol=nv_tol 语义；wide MG FGMRES 原 MATPC 算子与 S 粗 stencil
错配（现对齐 CUDA `fine_dslash_op`/`setup_b__o` 的 S 与 prepared RHS）；局部
CGS2 改为单列 LDM 流式（对齐 CUDA shared 单列策略，解除 (E+1)*K LDM 限制）；
tagged contract/demux 扩展到 E>16（demux RHS 逐列求解，LDM ~35KB），支持
CUDA best_mg E20/4⁴ block 配置。本地 C harness 验证流式 CGS2（c128 Gram
误差 1.332e-15，in-place 逐位一致）。SW 两 screen SSH 于 20:12 被重置，远端
E20 与 L24 复测需重新登录后进行。

**核心算子 L8 对拍与 null-builder 残差语义（2026-12-25 21:20）**：在 L8 4³×8
（解析 SU(3) 规范场，c64/c128）上，SW 的 Wilson hopping（反周期时间边界）、
3D Laplacian、Stout（dir_ignore=4/3，QUDA staple 约定）、Clover make/inverse
均与 `pyqcu.torch` 参考一致（Job 11929648；c64 相对差≤~1e-8，c128 打印精度一致）。
null-vector builder 现对齐 CUDA 的内层求解未达 tol 行为：仅
`applyMultigridBuildNullVectorsQsw` 内部置 `g_mg_null_relax`，使用 max_iter
后的近似迭代向量而不中止；独立 Clover BiCGStab 仍保持 fail-closed。

**Wide-MG S-matvec 优化与 mixed fine64/c128 路径（2026-12-25 22:00–22:20）**：
c64 wide-MG 将块对角 Clover 稠密矩阵打包为 site-major compact2
（`pack_clover_sm_c64`/`mixed_pack_inverse_sm`），连同 TGC time-gauge 切片缓存
到 `QswWideMgCache`，并在 LDM 容量允许时走 fused dslash+Clover mode1/mode2
（否则 compact2 分开 apply）。L24 6CG 缓存复用后 S matvec 约 22.9→17.1ms
（-21.5%；mu0_20 10 外层 solve 5.925→4.653s；首次打包约4.1s 由缓存摊还）。
opt-in `PYQSW_MG_FINE64=1` 混合路径：外层 FGMRES/Arnoldi/restart 用 c128 S，
V-cycle 在缓存 c64 mirror 上（cast gauge、compact2 Clover/TGC、c64 MR 平滑、
transfer、via 局部 `p64` 参数副本的 coarse BiCGStab，再 cast 回 c128）；调用者
需传 c128 gauge/Clover 与 c64 null/stencil 资产。L8 验证 PASS（Job11934314，
1 次迭代真残差 1.244e-7）。L24 6CG E4/4^4-block 混合 MG 10 外层 rel6.006e-4
（6.716s 含首次打包）、25 外层 rel1.787e-5（13.075s）；c64 post-smoothing 占
主要成本，收敛与 homogeneous c64 相近（外推约 58 外层到 5e-9）。

**多 RHS floatv8 wide MG 与批量粗层求解（2026-12-25 23:00–2026-12-26 00:48）**：
新增 `applyCloverWideMgFgmresBatchQsw`（Python
`pyqsw.qsw.applyCloverWideMgFgmresBatchQsw`）：`full_out_batch`/`full_rhs_batch`
布局 `[n_rhs][2][e*half_sites]` complex128，返回每 RHS 的
`iterations`/`converged`/`final_true_residual` 数组。`n_rhs<=8` 时 fine64
mirror 使用 8-RHS `qsw_v8` floatv8 车道（`PYQSW_MG_NO_V8` 禁用）：两次 v8
dslash phase1/2、site-major Clover mode0/mode1、`v8_dot2_op`/`v8_vec_op` 做
MR 平滑；`qsw_simd_v8_ldm.h` phase2 增加 hybrid 行分块（X*Y=96 时 64 全z行+
64 半z段，1.5 行/从核）。`PYQSW_V8_FUSE=1` 可选把 Clover 融合进 v8 phase2
（mode1 `C*dslash`，mode3 `C*src - kappa^2*dslash`）；A/B 表明独立均衡 v8
Clover kernel 更快，默认关闭。粗层 33-point 求解由
`applyMultigridACoarseSolveBatchQsw` 批处理：每个 matvec 一次 `MPI_Allgather`
汇总 B 个本地 coarse 向量，各 rank 在 host 用本地 Galerkin 系数对复制全局
邻居场计算本地行，系数跨 RHS 共享；锁步 BiCGStab 每次迭代 3 次批量 allreduce，
固定 `max_iter` 步（CUDA min_iters=8 语义）。L24 48CG（grid 6,1,1,8，真实
LIME gauge，E4/block4/nv3/post20，缓存 `_g6118`）8 源 60-62 外层全部收敛，
真残差 2.783e-9..5.321e-9，solve 29.709s，单源均摊 3.714s（相对单源 7.493s
的 2.02×）；profile: pre1.574 / restrict+coarse+prolong5.007 / pack+add0.990 /
post16.076 / mat3.899 / ortho1.042s。L8 验证与单源最大差 8.1e-8（float 运算序）。
负结果：v8 转换循环 ii 外层对 cast/unpack 退化；融合 Clover 即使加 hybrid
仍慢于独立 Clover；null builder 未预处理奇Schur 融合 helper 正确但略慢。
门禁缺口：单源 3.714s 对 3.231s；12 源 total 47.492s 仍需 12 源 v8 双组
与 setup/null 压缩。

**v8 阶段剖析与融合 MR 更新（2026-12-26 01:06）**：48CG B=8 的62外层（2604 次 v8 dslash/Clover 调用）中，post 15.880s 分解为 v8p1 1.716s(11%)、v8mpi 4.364s(27%)、v8p2 5.738s(35%)、v8clov 1.723s(11%)、dot/vec/other 2.339s(15%)。新增 `qsw_v8_mr_update_slave` 单 spawn 同时更新 x、r，仅省约0.2s，说明 v8 post 主要受 MPI halo 交换与 phase2 访存/计算支配而非 spawn。最佳 B=8：solve29.676s，per_src3.709s，total44.437s；L8 maxdiff8.121e-8。

**v8 全 z 自身源复用（2026-12-26 01:18）**：`dslash_v8_p2_c64` 对 full-z tile 只加载一次 own source 到 LDM，并在 z 前/后向、时间前/后向4个方向复用（半z tile保留原路径），省去2次全tile源读取（约-17% v8源流量）。48CG B=8 Job11945263：v8p2 5.738→5.139s(-10.4%)，post15.880→15.287s，solve29.106s，per_src3.638s，total41.785s（相对单源7.493s为2.06×）；L8逐位一致（maxdiff8.121e-8）。剩余v8分解：v8p1 1.759/v8mpi 4.377/v8p2 5.139/v8clov 1.724/dotvec2.288s；门禁per_source3.231s还差12.6%，12源total47.492s需双v8组与null/setup压缩。

**粗层邻居偏移缓存（2026-12-26 01:27）**：`coarse_rep_matvec_c64` 按几何/grid/coord/n_rhs/nranks 缓存 vol*33 neighbor offsets，消除每个粗层 matvec 每 site/slot 的坐标分解、取模与 rank 计算。48CG B=8 Job11945802：restrict+coarse+prolong 4.991→4.418s，solve29.106→28.576s，per_src3.572s，total42.282s（相对单源7.493s为2.10×）；L8逐位一致（maxdiff8.121e-8）。剩余v8分解：v8p1 1.756/v8mpi 4.378/v8p2 5.140/v8clov 1.731/dotvec2.276s；门禁per-source3.231s差10.6%。

**v8 Clover 输出融合 dot2 与 A/B（2026-12-26 02:25）**：v8 Clover mode1 内核在
每 MR 步末次 Clover 应用时同步累加各 lane 的 `<out,src>` 与 `<out,out>` 部分和
（`QswCloverApplyArgs` dot_mode/dot_ab/dot_aa、`clover_v8_apply_dot_c64`、
`wide_mg_schur_v8_dot_raw`），移除单独的 `v8_dot2_op` spawn；L8 逐位一致。
48CG B8 Job11947522/11947867 迭代与真残差逐位一致；同二进制 A/B
（`PYQSW_V8_DOT=0` Job11948409 solve29.429s）显示融合路径 solve 净省0.543s
（post15.366→14.877s）；restrict+coarse+prolong 跨重编4.40→5.40s但与运行时
dot 开关无关。probe 分段耗时：LIME load2.955+compact0.281+Stout1.118+
Clover1.248+cast0.121+npz缓存0.790+rhs0.109=6.62s；8次c128 Dirac检查6.482s。

**v8 halo 半旋量压缩（2026-12-26 02:35）**：利用 `P=gamma(dir,sign)` 的
`P²=2P`，其像仅由 spinor0/1 两旋量（6复分量/站点）张成，spinor2/3 按四方向
解析关系展开（`qsw_v8c_expand_pair`）；相位1投影写6行（`v8_project_compact`），
相位2读6行展开12行（`v8_expand_compact`），前向用 `v8_color_hop` 只做颜色矩阵
而不再做第二次投影。x/t 的前向往返与后向预计算四类 halo 缓冲均由
`[12][face_sites]` 缩为 `[6][face_sites]`，MPI 载荷与 p1/p2 face 流量减半。
验证：4-rank grid(2,1,1,2) local(4,4,4,8) 对新旧库 Job11948704/11948998
global_reldiff=3.160e-10、迭代与残差一致；L8 逐位一致（maxdiff8.607e-8，
Job11949054）。48CG B8 Job11949209：solve29.429→25.564s（较同二进制dot-off
-11.5%），per_src3.195s（达到3.231s门禁），total38.607s（含检查6.48s；不含
检查且用缓存MG资产约32.1s）。profile：pre1.576/restrict+coarse+prolong4.576/
pack+add0.965/post11.908/mat3.918/ortho1.071s；v8p1=1.311/v8mpi=2.211（减半）/
v8p2=4.888/v8clov=0.715s。12源门禁剩余：12-lane/双组并行求解、fresh
null/stencil setup压缩（E4未缓存时null~16.3s+stencil0.78s）及post/mat/
restrict/pre进一步优化。

**v8 批量 MG restrict/prolong 与 host 分项计时（2026-12-26 02:58）**：新增
`QswMgTransferV8Args`/`qsw_mg_transfer_v8_slave`，coarse transfer 跨8个 v8 RHS
lane 批处理。restrict 每粗空间块一个任务（L24 48CG共36），整块 12*nsp*Tf
qsw_v8（196608B）与逐comp null（8192B）驻留 LDM，逐comp floatv8 累加后转
per-lane double 累加；prolong 按(粗块,comp) 432任务均衡到64从核。
`applyCloverWideMgFgmresBatchQsw` 直接以 v8w 做 restrict、仅解包/打包小
coarse 批、prolong 直接写回 v8w，消除每outer host unpack/pack 与16个顺序
scalar transfer spawn；LDM 不满足时回退 scalar。验证：4-rank grid(2,1,1,2)
Job11950420 相对旧参考 global_reldiff=3.455e-10、its/fres一致；L8 Job11950703
（块大回退scalar）逐位一致 maxdiff8.607e-8；48CG B8 Job11950515 迭代/真残差
不变，solve25.564→**22.137s**(-13.4%)，per_src3.195→**2.767s**，total34.912s
（含6.48s检查）。profile pre1.556/unpack+restrict0.285(txr)/coarse1.859(txc)/
prolong+add0.140/post12.128/mat3.874/ortho1.049s。coarse solve 现为 transfer
主项(1984+ MPI collectives)；coarse_max_iter=4 使其减半0.949s但outer62→68、
solve22.928s，保持8。fresh null A/B：nv1 null1.56s但outer80未收敛；nv2
null7.73s→outer70-71；nv3 tol0.1 null5.64s→outer70-71；保持nv3/1e-2。

**host 转换卸载从核与 coarse rho 融合（2026-12-26 03:25）**：每列 c128↔qsw_v8
host 转置（pack v8in、unpack v8z）改由 64 从核 `qsw_v8_conv_slave`
（QswV8ConvArgs mode0/1 c128、mode2/3 c64）以每线程≤2048 site、LDM 163840B
分块 + DMA 自动分块完成。L8 Job11951881 通过（maxdiff8.601e-8）；48CG B8
Job11951941 pre1.266→0.232s、mat(含unpack)3.770→2.769s，solve=19.365s、
per_src=2.421s、total=33.338s（含检查6.48s；不含≈26.9s），相对最初单源
7.493s为3.10×/RHS。profile restrict0.288/coarse1.846/prolong0.138/
post11.900/mat2.769/ortho1.049s；新增计时 v8dot1.020/v8mr1.316/v8vec0.080s。
coarse BiCGStab 把下一轮 rho 融入 ts/tt allreduce（rs/rt）后 txc仍1.854s，
证明 coarse 主耗时是每迭代两次复制全局coarse场的 allgather 而非 allreduce
延迟；保留该融合（无退化）。host 1024-site 分块转置单独只省0.53s，说明
MPE转换已受host内存带宽(~1GB/s)限制。

**v8 批量 null builder（2026-12-26 03:33）**：`null_schur_solve_round_v8_c64`
在 E≤8、Gy=Gz=1 时用 qsw_v8 8 lane 并行解 E 列 null 向量（锁步 BiCGStab；
QswV8ConvArgs mode2/3 做 c64 打包/解包；共享 S apply 与 dot；active 掩码只由
全局 allreduce dot 决定保证 collective 锁步；收敛 lane 冻结更新并清零 r）。
`PYQSW_NULL_NO_V8=1` 回退 scalar。48CG B8 fresh(seed42/nv3/tol1e-2)：
scalar Job11952314 null16.168s/stencil0.761s/solve19.260s/per2.407s/
total49.500s（含检查6.48与缓存保存~0.75；不含检查≈43.0s）；v8 null
Job11952454 null=11.955s(-26.1%)/stencil0.762s/迭代完全同标量
[62,60,60,62,62,62,60,62]/true_rel2.850e-9..5.057e-9/solve19.387s/
per2.423s/total46.021s（不含检查≈39.5s）；L8 Job11952229通过
maxdiff8.606e-8。batch4 对照 Job11952570 solve16.016s/per4.004s；12源按
8+4估算 solve≈35.4s（2.95s/源，达per-source门禁）但全协议total≈54.7s
仍高于47.492s；下一步 coarse 邻居交换/ null代数rnorm / v8p2与time-face流量。

**coarse 邻居交换/half-z 源复用/系数流式 matvec/nu_pre=1（2026-12-26 03:45-03:55）**：
当局部 coarse X=1,T=1 且 Gy=Gz=1（48CG门禁几何）时，`coarse_nb_exchange`
以8邻居点对点交换替代复制全局 coarse 场 allgather，填入相同 gather 偏移；
Job11952959 迭代/残差逐位一致，coarse1.846→1.342s（solve19.022s/per2.378s）。
`coarse_rep_matvec_c64` 改为 slot→(j,e)→c→rr 系数流式循环并把紧凑输出累加器
驻留 cache：txc1.336→1.222s（Job11953553，结果逐位一致）。v8 phase2 half-z tile
改为一次加载 own source，内部 z 前后向复用 shifted 切片，边界切片用独立
`ldm_ext`（12*Ht qsw_v8），time 前后向复用同一 `ldm_src`；Job11953232 逐位一致，
v8p2 4.893→4.815s（小于按字节roofline估算的~0.4s，被v8p1噪声抵消部分）。
nu_pre=1 A/B（Job11953643）使8源outer全部降至59，当前最佳：
solve18.382s/per_src2.298s/total31.588s（含检查6.48s；不含≈25.1s）；
profile pre0.768(含1步pre-smooth)/restrict0.270/coarse1.202/prolong0.137/
post11.270/mat2.755/ortho0.957s。nu_pre=2（Job11953723）outer57但solve18.469s
略慢，保持nu_pre=1。最终4-rank MPI Job11953806 reldiff3.455e-10、L8
Job11953841通过maxdiff8.606e-8。

**最终验证与 fresh 全协议8源基准（2026-12-26 04:05）**：4-rank Job11953806
reldiff3.455e-10；L8 Job11953841通过maxdiff8.606e-8。nu_pre=2（Job11953723）
outer57但solve18.469s略慢于nu_pre=1（Job11953643 18.382s缓存最佳）；保持1。
fresh全协议8源 Job11953875（无缓存,nu_pre=1,seed42,nv3,tol1e-2）：null11.712s
（代数rnorm省0.243s）/stencil0.770s/probe缓存保存~1.17s/solve18.743s/
per_src2.343s/total46.184s（含检查6.48s与保存1.17s；生产式fresh8源≈38.535s）。
per-source门禁2.298–2.343s≤3.231s（余量27–29%）；12源8+4估算全协议总耗
≈53.0s>47.492s（缺口约5.5s，主因8-lane需两批与null setup）。

**time-face 棋盘子集打包与 L24 12源门禁达标（2026-12-26 04:35）**：Z偶数时
v8 时间 halo 缓冲仅携带各方向所需的棋盘子集：send_fwd[3] 只存 b==1 站点
（t2=0 源码供接收方前向 hop），send_bwd[3] 只存 b==0 站点（预计算后向贡献），
time-face 缓冲字节与MPI载荷减半；p1 按 (x,y) 行以步长 2*Ht 用
v8_project_compact 打包，p2 用紧凑索引 `((x*Y+y)*Z/2)+((z-par)/2)` 读取；
奇数Z保留全量路径。验证：4-rank grid(2,1,1,2) Gt=2 Job11955123 与旧参考
reldiff3.455e-10、迭代/残差逐位一致；48CG缓存 Job11955185 逐位一致，
solve19.839→18.656s（v8p1 1.666→1.218、v8mpi 2.576→2.059、post13.491→
12.491）；batch4 Job11955271 17.473→16.324s。调参：nu_pre=1/nu_post=28
最佳（缓存Job11954272 solve17.572s/45outer）；fresh null nv_tol=0.1
为4.589s（vs11.712s）；E8（Job11954668）outer降至40-41但coarse3.247s
（E²×4 host matvec），总生产式略差于E4。
**L24 12源 fresh 全协议门禁作业 Job11955629**（无缓存,MG_CACHE_SAVE=0,
MG_BATCH_SIZES=8,4,E4/block4/nv3/nv_tol=0.1,nu_pre=1/nu_post=28,seed42,
48CG）：null4.337s、stencil0.778s、12/12收敛
its=[50,50,50,51,50,50,50,51,50,50,50,50]，true_rel1.493e-9..4.960e-9；
solve_total=34.667s，per_src=2.889s≤3.231s；12次c128 Dirac校验单独
10.145s，含校验raw total56.577s；prod_total_s=46.433s≤47.492s（余量1.06s）。
带probe缓存保存的 Job11955445 prod47.807s（含保存0.678s≈47.13s）一致。
per-source 与 12源 total 门禁均达标，可解除 L32/L48 冻结并恢复生产/跨节点实测。

**门禁后调参 FGMRES restart=20（2026-12-26 04:45）**：tol0.1缓存与
nu_pre=1/post28下将MG_RESTART=20，所有源outer降至48（batch8 Job11956154
solve18.099s/per2.262s；ortho0.972→1.309s但post12.741→11.734s、
mat2.296→2.148s）；batch4 Job11956237 16.324→15.598s。12源8+4 solve估算
33.697s（2.808s/源），fresh全协议≈45.46s，对47.492门禁余量约2.0s。
推荐SW参数：MG_RESTART=20, nu_pre=1, nu_post=28, nv_tol=0.1, E4/block4,
48CG 8+4两阶段。stab2后无源码改动；下一阶段恢复L32满核组/L48单节点与
跨节点验证（需先准备L32/大block v8 transfer与coarse适配及探针）。

**门禁后 L32 64核组验证（2026-12-26 04:50）**：首次L32生产规模两阶段批量MG
Job11956595（真实L32x64 LIME，grid(8,1,1,8)=64 ranks/16节点×4 rank每节点，
local(4,32,32,8)，E4/block4/nv3/tol0.1，pre1/post28/restart20，8+4，无缓存保存）：
setup load5.168/compact0.493/Stout1.821/Clover1.214/null7.808/stencil1.216/rhs0.252s；
12/12源收敛（batch8 its=66，batch4 its=69，true_rel1.359e-9..5.241e-9）；
batch8 profile pre1.362/restrict0.467/coarse2.541/prolong0.264/post26.377/
mat5.008/ortho2.739，v8p1 2.463/v8mpi3.553/v8p2 11.784/v8clov2.115/v8dot2.824/
v8mr3.909s；solve_total76.860s，per_source6.405s，check12.144s，
prod_total96.594s（含校验raw108.734s）。对照AC9R L32 QCU mixed batch4
（4r grid(1,1,1,4)：solve77.501s/per6.458s/total88.033s），本结果solve/per-source
数值略优但使用64核组/16节点（每节点4/6核组），prod total高8.56s（MG setup
null7.8+stencil1.2及outer66>CUDA45-49）；L32单节点6核组非均匀网格(B7)仍待办；
L48单节点大Ht Clover make/direct_out(B6)已验证（Job11959654：双parity
Clover约20.4s、抽样逆误差≤7.77e-16、direct_out 188544B）。

**coarse 邻居交换泛化（2026-12-26 05:00）**：`coarse_nb_exchange` 不再假设固定
8个(dx,dt)方向或X=T=1/Gy=Gz=1，而是扫描缓存 `nb_off[vol*33]` 表推导本rank实际
需要的对端rank集合（去重≤64），仅与self+对端交换完整本地coarse块到相同的
`gather[peer]`槽位，`coarse_rep_matvec_c64` 不变。覆盖L32局部coarse Xc=2/Tc=2
与L48 Xc=2/Tc=1，无需全量allgather。验证：4-rank grid(2,1,1,2)（局部coarse
Xc=2,Tc=2，此前allgather）Job11957161现实际走泛化交换，reldiff3.455e-10与
迭代/残差完全一致；L24 48CG缓存 Job11957235 逐位一致（its全48，solve18.133s）。
L48 grid(6,1,1,12)=72 ranks（12节点×6满核组，local(8,48,48,8)，
coarse(2,12,12,1)，nsp32/Tf4使v8 transfer fine_b98KB满足LDM，Z48偶数time-face
子集，泛化邻居交换）结构上已支持；batch8 restart20估计~5.1GB/rank需
share_size≥12000，本轮因算力额度未提交72CG作业。


**任务书更新（2026-12-27）：** 当前活动任务书迁移至 `logs/v20261227.txt`
（2026-12-26 历史归档在 `logs/v20261226.txt`），载入下一阶段优化方案：A1 M1–M3
共享批内核、A5/A6 非均匀 fused allgatherv、A2 levels>2、A4 builder 性能/去重、
配额门禁的 L32/L48 生产、B1/B3/B5 真实进程 L16 规模对比、B6 持续上游直接差分、
C4 einsum 回归与 SW 利用率 KPI。上游已弃用路径（strict-MG/local-windowed strict
builder/BatchedLocalSchur/build_stencil_local）仍标 N/A 不移植。L24 门禁已过，
L32 64CG 与 L48 单节点 B6 setup 已验证；L48 完整 MG 生产实测待配额。

**旧 Clover MG 入口真 Legacy-MG 对齐（2026-12-26，A2）：** 旧
`applyCloverMultigridQsw`/persistent preconditioner/group/multiRhs 生命周期入口的
levels=2 已改走 native wide 33-point MG 引擎与真实 odd-Schur V-cycle，不再转发 fine
Clover BiCGStab。L8/L16 单 rank 与 2-rank x-split c128/c64 与精确 Galerkin stencil、
direct wide MG 解、独立 Clover BiCGStab 参考及全局 Dirac 真残差对齐（旧 MG vs direct
diff=0；Dirac 真残差 3.3e-16–1.6e-7；V-cycle vs 独立参考 1.7e-16–1.4e-7）。
`verifyCloverMultigridQsw` 优先校验 compact odd-Schur 资产（支持 MPI），保留历史
full-time 布局回落；levels=1 保留 fine-only 参考，levels>2 与 mixed persistent
V-cycle 显式 fail-closed。

**非均匀 batch wide-MG 与 batch coarse 收敛修复（2026-12-27，A5/A6）：**
`applyCloverWideMgFgmresBatchQsw` 对 axis-separable 非均匀 fine/coarse 块走
fused 路径（删除顺序单源回退）：fine halo 只依赖非法向三轴（axis-neighbors
共享尺寸）、fine/coarse 每 rank 局部整除块、coarse 默认逐 RHS 原生
`applyMultigridACoarseSolveQsw`（tol 早停）；uniform coarse 仍走 host
replicated lockstep batch，并增加每 RHS 相对残差全 reduce 早停（coarse_its 44→6）。
`QswCoarseNbCache` 泛化为 axis-separable 变步长 gather 偏移/peer 表与变长
P2P exchange，host 变步长 replicated 路径保留 `PYQSW_MG_COARSE_HOST_NONUNIFORM=1`
opt-in。非均匀 B<=2 禁用 v8（lane padding 负收益）。L16 6-rank grid(2,1,1,3)
B2 fused **0.698s vs 顺序0.771s（1.10×）**、B8 fused **1.898s vs 顺序3.086s
（1.626×）**，true_rel 3.541e-14/3.552e-14 finite；uniform L8 单 rank/2-rank
MRHS 回归 PASS（Jobs12028670/12028790）。详见 `logs/v20261227060900.txt`。

**Tagged builder 批量 S 应用（2026-12-27，A4）：** `applyMultigridBuildStencilTaggedQsw`
在 compact block-diagonal Clover 逆（row-major [72][HS]）可用时，将 33×E 个
run/probe 的 S 应用按 `apply_chunk`（默认4，`PYQSW_MG_TAGGED_APPLY_BATCH=1..16`
覆盖，1 禁用）批量调用 c64/c128 batch dslash 与 compact3 batch Clover，共享
gauge/Clover 的 LDM/DMA 装载并直接写入 `schur_batch`；dense Clover、null
smoothing 或 chunk<=1 自动回落原四步路径。额外缓冲 `3*chunk*vbytes`；内存峰值
约 `(3+batch+3*chunk)*vbytes + 33*lvol*csize + 33*E*E*lvol*csize +
33*gvol*csize + 2*72*half_sites*csize`（packed compact，dense 不额外分配）。
实测 L16 6-rank 非均匀 E4 stencil **0.932-0.939→0.800-0.807s（-14.5%）**、
uniform L8 2-rank **0.212→0.151s（-28.8%）**、L8 c128 单 rank **0.323→0.271s
（-16.1%）**，Galerkin/true_rel 与基线逐位相同；chunk8 基本中性（额外缓冲翻倍）
故默认4。详见 `logs/v20261227064200.txt`。

**SWPyTorch 兼容修复与 B3 实机 build_stencil PASS（2026-12-27）：**
`pyqsw/qsw/torch_backend.py` 的 `LegacyMultigrid` 默认 `kappa/u_0` 张量改为
`__init__` 内构造，避免模块导入期在 SWPyTorch 触发 8GB cross malloc error；
`apply_stencil_torch`/`_stencil_matvec_batch_torch` 的 `out += torch.einsum`
改为函数式 `out = out + ...`（规避 SWPyTorch complex `__iadd__` 派发错误）。
真实 2-MPE SWPyTorch（wrapper 作业内 source setenv 环境）`build_stencil_torch`/
`build_stencil_mt_torch`：MT_FAST/MT_SLOW/MT_BATCH maxdiff0、Galerkin
rel2.436953e-7、两 rank stencil SHA 相同，PASS（Job12032626）。详见
`logs/v20261227074200.txt`。

**Builder contract 批量 33（2026-12-27，A4）：** `PYQSW_MG_CONTRACT_BATCH`
默认 12→33（slave runs 上限同步33），一次 contract 覆盖全部 33 shifts，null
向量每 probe 重读 3→1 次；`schur_batch` 内存增至 33*vbytes（L24 6-rank E8
约 +149MB/rank，可用 env 回退）。L16 6-rank 非均匀 contract 0.208→0.179-0.180s
（-13.6%）、stencil 0.800-0.806→0.780-0.790s；L8 2-rank stencil 0.151→0.146s；
c128 contract 0.068→0.057s；数值逐位同基线；生产库 1579946B sha
`57025ba4…29dcc`。详见 `logs/v20261227084700.txt`。

**Multi-RHS 任意 n_rhs 与 rhs_tile 分块（2026-12-27，§4.E-2）：**
`applyCloverBistabCgMultiRhsQsw` 的 c64/c128 plain 共享批路径支持任意 `n_rhs`：
按 `rhs_tile`（正且小于 `n_rhs` 时生效，否则取 `n_rhs`，统一上限 16）分块
lockstep；block-diagonal 逆矩阵每次调用只打包一次、持久 workspace 分块复用；
`clover_mrhs_c64_solve`/`clover_mrhs_c128_solve` 新增全局 planar stride 参数，
直接读写 `[2][n_rhs]` 输入输出而无需额外 chunk 拷贝；逐块沿用 fail-closed 全场
真残差验收并按全局 RHS 写回 `iterations_out`/`relative_out`。mixed c128
（`PYQSW_CLOVER_MIXED=1`）取消 `n_rhs<=16` 限制，继续按 `rhs_tile`（默认 4、
上限 8）分块并复用 `mws_*` workspace。L8 单 rank B=20、L8 2-rank grid(2,1,1,1)
与 4-rank grid(2,2,1,1) B=18、L16 单 rank B=20 对照 generic 全部 maxdiff0、
迭代计数相同、真残差通过（Jobs12037444/12037572/12037616/12037651）；生产库
1579956 B sha `62cb57ab…`。详见 `logs/v20261227095353.txt`。

**Legacy-MG / wide-MG 多 RHS 任意 n_rhs 与 rhs_tile 分块（2026-12-27，§4.E-2 续）：**
`applyCloverMultigridMultiRhsQsw` 的 `mixed_coarse` 路径现支持任意 `n_rhs`：
按 `rhs_tile`（上限 16）分块将 planar `[2][B]` 打包为 `[B][2]` 调用
`applyCloverWideMgFgmresBatchQsw`，逐块做 FGMRES 收敛/真残差验证并写回全局
`iterations`/`relative`；scratch 仅按当前 tile 分配。直接
`applyCloverWideMgFgmresBatchQsw` 对 `n_rhs<=16` 保持原单块内核，对
`n_rhs>16` 增加公开分块 wrapper（默认 tile 4、`PYQSW_MG_MRHS_TILE` 可调、
上限 16，报告每 tile 峰值 `allocated_bytes`）。L8 单 rank E4 mixed B=18
（Legacy tile0/8/1 =1.72/1.08/2.93s，直接 batch default/env8=1.30/1.05s，
vs_single≈2.1e-14、true_rel≈1.7e-14、maxdiff0）与 L16 单 rank B=17
（Legacy tile8/4=41.74/39.41s，直接 batch default/env8=38.87/37.68s，
vs_single≈2.1e-14、true_rel≈1.7e-14、maxdiff0）全部通过；L16 单 rank batch
较逐源单源参考 21.16s 慢约 1.8–2×，作为后续性能优化记录。生产库 1588202 B
sha `367ce02d…`。详见 `logs/v20261227101700.txt`。

**高层多 RHS 门面 `pyqsw.qsw.mrhs`（2026-12-27，§4.E-1/§4.E-4）：**
新增 `pyqsw/qsw/mrhs.py` 并从 `pyqsw.qsw` 导出可调用类 `mrhs`/`MRHS`/
`dirac_mrhs`（`from pyqsw.qsw import mrhs` 或 `from pyqsw.qsw.mrhs import MRHS`），
提供 give/init/run/end 四阶段：give 严格校验 rank-local 输出/输入列表、gauge
`[3,3,4,X,Y,Z,T]`、whole_lattice/grid、`mrhs_batch`、dtype/连续性、solver/levels/
dof/mg_grid/阈值/边界相位，并只保存调用者张量列表引用（不复制）；run 每次重新
读取列表属性并原地写回 output（不改输入）；end 释放内部资源而不清空调用者对象。
`mrhs_batch=1` 走 `single_source_fallback`，`mrhs_batch>1` 走
`mrhs_shared_setup` 共享 setup 分组（组内一次批量调用、允许短语尾组）。
`backend="qsw"`（默认）映射 SW 原生 standalone c64/c128（含 `mixed_precision=True`
临时开启 `PYQSW_CLOVER_MIXED`）及 levels=2 Legacy-MG（c128 同精度或 c128+c64
混合，自动构建 null/stencil 并管理 persistent preconditioner，`mrhs_batch`
批量经 `applyCloverMultigridMultiRhsQsw`）；`backend="torch"` 映射
`torch_backend` 的 `mixed_bistabcg[_batch]_torch` 与 `LegacyMultigrid`；
CUDA/KUPL backend 显式 fail-closed（N/A）。`last_report` 提供 backend/mode/
batch_count/sizes/batch_grouping/fused_multi_rhs_kernel/native_multi_rhs_kernel/
batch_kernel_granularity/fused_multi_rhs_scope/native_multi_rhs_scope/
native_rhs_tile/native_group_solver/stop_reasons/seconds/sources 与逐源行
（iterations/relative_residual/converged/stop_reason 等）；CUDA 专用 QcuSession/
Krylov GPU 运行时类标 N/A，由 facade 持久 adapter/session 状态对应。
SW 实测：L8 单 rank standalone B=4 run0.43s true_rel5.47e-9、替换列表单源
0.23s、mixed B=2 rel3.88e-10、MG mixed B=2 its2 rel1.22e-14；L16 单 rank
standalone B=4 run6.73s true_rel6.66e-9；L8 2/4-rank batch 与单源 maxdiff0
（Jobs12039348/12039398/12039448/12039502）。本地 88 tests OK。详见
`logs/v20261227104000.txt`。

**multi-RHS warm start 批量化与上游环境变量别名（2026-12-27，§4.E-2/§4.E-3）：**
`applyCloverBistabCgMultiRhsQsw` 的 plain c64/c128 共享批路径支持
`_USE_INITIAL_GUESS_` warm start：从 planar 输出缓冲 odd 块读取每个 RHS 初值，
用共享批 msym apply 计算 `r = rhs_sym - M_sym x_o`，逐 RHS 复现单源初始收敛
判据（初始残差已满足容差时直接 0 迭代冻结，`bnorm2==0` 清空初值）；随后沿用
lockstep BiCGStab、重构与 fail-closed 全场真残差验收，按 `rhs_tile` 分块。
generic serial 回退补齐初值 odd 块拷贝；mixed c128 仍保持 cold-start 路由，
warm 请求走 plain c128 批处理；Legacy-MG fused 保持 cold-start fail-closed
（与 cuda-qcu fused 语义一致，plain warm 批量为功能超集）。新增上游兼容
env 别名：`PYQCU_CLOVER_BISTABCG_MIXED` ≡ `PYQSW_CLOVER_MIXED`；
`PYQCU_MG_FINE64`/`PYQCU_MG_COARSE_C64` ≡ `PYQSW_MG_FINE64`（Legacy-MG level1
dtype 未设时可由混合 env 推断 c64 coarse）。L8/L16 单 rank n_rhs=18：
warm vs generic maxdiff0、its 相同，c64 cold8→warm5/c128 9→7（L8）与
7→5/10→7（L16），零迭代初值全 0 迭代，env alias 与 PYQSW 输出 maxdiff0；
生产库 1588533 B sha `43568ff3…`。详见 `logs/v20261227105500.txt`。

**ABI 行为面审计（2026-12-27，§4.E-5）：** 补齐 `qsw_abi.h` 中 3 个已导出扩展
入口声明（`applyCloverWideMgFgmresQsw`、`applyCloverWideMgFgmresBatchQsw`、
`applyMultigridBuildStencilTaggedQsw`）后，header QSW_API 与 `qsw.py`
`_SIGNATURES` 均为 64 项且双向无差集；51/51 上游 ABI 符号导出并由 Python bridge
加载时校验。逐组核对 Init/End 参数协议、Wilson/Clover（含 multi-RHS
arbitrary n_rhs/rhs_tile/warm/mixed 别名）、MG 基础/wide/transfer/null/ortho/
ACoarseSolve、Legacy-MG levels=2/outer mode fail-closed/混合精度/分块、Strict
（N/A deprecated）、Laplacian/Stout/Gauss/wideMG/tagged builder/MPI helpers 及
CUDA 专用运行时（N/A）。保留未闭合项：非均匀 coarse 默认逐 RHS 原生（全 RHS
fused host 路径 opt-in）、Legacy-MG levels>2/CA-GCR/Chebyshev 等未支持组合未实现（fail-closed，
上游 KUPL 亦拒绝 levels>2；`outer='fgmres'` 已实现，Job12053656）、facade coarse_assets/torch 部分组合 fail-closed、
L16 单 rank MG batch 性能待优化。无生产库二进制变更（1588533 B sha
`43568ff3…`）。详见 `logs/v20261227110000.txt`。

**L16 单 rank MG batch 粗层优化（2026-12-27）：** profile 显示 L16 单 rank E4
mixed B=8 batch 19.27s 中 host replicated coarse 占 11.93s（62%）；将 RHS 提到
coarse matvec 外层的重排导致 16.76s 退化并已回退。最终在
`applyMultigridACoarseSolveBatchQsw` 增加 `nranks==1` 分支：单 rank uniform
coarse 逐 RHS 调用原生 64 从核 LDM/DMA 宽粗层 BiCGStab（多 rank 路径不变）。
L16 单 rank B=8 coarse 11.93→**0.148s（80.6×）**、batch 19.27→**7.51s
（2.57×）**、per-RHS 0.94s 优于单源 1.24s；L8 B=18 Legacy tile0/8/1=
1.55/0.89/2.59s、batch default/env8=1.11/0.86s，true_rel≈1.7e-14、maxdiff0。
生产库 1588537 B sha `61159d35…`。详见 `logs/v20261227112500.txt`。

**torch facade 多级 Legacy-MG（2026-12-27）：** facade `_TorchAdapter` 取消
levels>2 拒绝并透传 `max_level`/`dof` 给 `torch_backend.LegacyMultigrid`；
batch=1 逐源 MG 路径补齐 `relative_residual`/`converged` 报告字段。新增
levels=3 tiny 单测，本地 89 tests OK（1 skipped）；SW 生产库不变
（1588537 B sha `61159d35…`）。详见 `logs/v20261227113500.txt`。

**facade 上游差分校验测试（2026-12-27）：** 新增本地测试直接加载只读上游
`pyqcu/_mrhs.py`，对有效 give 的别名/属性/列表引用与 15 类非法输入（缺失/
空/不等长列表、mrhs_batch 类型与范围、grid 不匹配、gauge/fermion 形状/dtype/
非连续、solver/levels 冲突、非法 backend、边界相位）逐项比较 pyqsw 与上游
facade：有效属性一致、非法输入均抛同类异常。本地 90 tests OK（1 skipped）；
无 SW 生产库改动。详见 `logs/v20261227114000.txt`。

**torch facade levels=1 `support_parity`（2026-12-27）：** non-mixed 且
`support_parity=True`（含 levels=1）现路由到 `LegacyMultigrid`（透传
max_level/dof/support_parity，与上游 torch mrhs 一致）；`mixed_precision=True`
组合按上游要求校验 `solver='bicgstab'`/`levels=1`/`support_parity=False` 否则
ValueError fail-closed。新增测试；本地 91 tests OK（1 skipped）；SW 生产库不变
（1588537 B sha `61159d35…`）。详见 `logs/v20261227114500.txt`。

**L24-stab88 生产实测（2026-12-27，Job12043262，生产库 stab25）：** 48 核组
grid(6,1,1,8)、local(4,24,24,8)、真实 L24x64 LIME，fresh MG 资产（E4/block4/
nv3/nv_tol0.1/restart20/batch8+4，新 `MG_CACHE_DIR`），nu_pre1/nu_post28，
12 point 源。load2.836/compact0.281、Stout1.921、Clover0.884、null4.372、
stencil0.666s；12 源全部收敛 its=48×8+47×4、true_rel=1.327e-9..5.578e-9；
solve_total=**33.577s**、per_source=**2.798s**、check=10.345s、
prod_total=**45.683s**（≤AC9R stab88 47.492s，余量1.809s，快约1.040×；
per_source ≤3.231s）；48/48 rank st0/finite。历史门禁 Job11955629 46.433s/
34.667s/2.889s → 本次 -0.75s/-1.09s/-0.091s。注意旧 `mg_cache` 即使
`MG_CACHE_SAVE=0` 也会自动加载，fresh 测量须使用新/空 `MG_CACHE_DIR`。生产库
不变 1588537B sha `61159d35…`；详见 `logs/v20261227114253.txt`。

**L24-stab88 完整测试矩阵生产实测（2026-12-27）：** 按 `refer/git-rep/PyQCU/refer/runs/`
矩阵对齐 `{point, wall, laplace-eigen} x {multigrid, mixed bistabcg}` 共 6 个场景，
统一 48 核组 `bsub -N 8 -np 6 -cgsp 64 -share_size 8192`、grid `(6,1,1,8)`、
local `(4,24,24,8)`、真实 L24x64 LIME、mass=-0.277/csw=1.160920226、Stout
1x0.125 dir_ignore4；MG fresh E4/block4/nv3/nv_tol0.1/restart20/batch8+4/
nu_pre1/nu_post28/iter80/tol1e-8/coarse8/1e-16；mixed `PYQSW_CLOVER_MIXED=1`
n_rhs=12/rhs_tile=8/iter2000/atol5e-9；12 个源（laplace-eigen 由 10x0.12 Stout
提 t=0 空间规范 + native 3D Laplacian Lanczos 得最低本征向量，按 t_list=[0,16,32]
x4 spins 构造）。全部 48/48 rank st=0、conv=1、finite=True、独立真残差通过：
* point/MG：solve 33.577s、per_src 2.798s、prod_total **45.683s**（≤47.492s
  AC9R 基线，~1.040×），its=48x8+47x4，true_rel≤5.578e-9；
* wall/MG：solve 33.787s、per_src 2.816s、prod_total **46.986s**，
  its=49x8+48x4，true_rel≤8.007e-9；
* laplace-eigen/MG：solve 37.100s、per_src 3.092s、prod_total **48.498s**，
  its=58x8+48x4，true_rel≤9.955e-9；
* point/mixed：solve 83.754s、per_src 6.980s、total **98.452s**，
  its max 1132，true_rel≤4.020e-9；
* wall/mixed：solve 96.254s、per_src 8.021s、total **113.639s**，
  its max 1185，true_rel≤4.932e-9；
* laplace-eigen/mixed：solve 103.414s、per_src 8.618s、total **119.957s**，
  its max 1359，true_rel≤4.489e-9。
同场景 MG 总时长相对 mixed 加速约 2.15–2.47×、单源约 2.49–2.79×。生产库不变
（1588537 B sha `61159d35…`）；详见 `logs/v20261227122100.txt`。

**L32 48 核组非均匀实测（2026-12-27，MG 与 laplace-eigen 源）：** 48 核组无法用
均匀 4D 网格整除 32^3x64（48 含因子3），采用轴可分非均匀 grid `(4,2,2,3)`、
空间 local `(8,16,16)`、T parts `[24,24,16]`（Ht 12/12/8，coarse Xc2/Yc4/Zc4/
Tc3/3/2，global coarse 8^4）；Stout/Clover/Dslash 扩展 ghost halo 对轴可分
非均匀块成立（切片除 normal 轴外邻居共享同坐标，message 尺寸一致）。laplace-eigen
按 L24 同约定：Job12045620（48 rank）10x0.12 Stout 提 t=0 空间 link，16 个
ct=0 rank 写 (8,16,16) 盒，load8.366/stout10.406s、unitarity2.890e-10；
Job12045731（单 rank `-share_size 8192`）native `applyLaplacianQsw` plain
Lanczos（32^3 向量，400 it/401 mv）λ0=7.155126440142e-02、true_res=8.950e-6、
total56.592s。MG 结果（48/48 rank st0/finite、conv 全1）：point/MG Job12045361
load7.643+compact0.741/stout2.914/clover1.241/null15.075/stencil1.315s，
its 60–67，true_rel≤5.426e-9，solve217.645s、per_src18.137s、prod_total
**249.540s**；wall/MG Job12045802 solve208.052s、per_src17.338s、prod_total
**242.198s**，true_rel≤7.898e-9；laplace/MG Job12046109 solve236.709s、
per_src19.726s、prod_total **269.178s**，its 76x8+63x4，true_rel max
1.214e-8（solver conv=1；另以 MG_TOL=5e-9 重跑 Job12047196：its=[80x8,
66x4]，true_rel max5.289e-9 全部<1e-8，solve249.853s、per20.821s、
prod281.746s，48/48 st0 finite，确认通过）。混合 BiCGStab（n12/tile8/atol5e-9，全部 finite 且
独立真残差通过）：point Job12046282 solve226.216s/per18.851s/total254.183s、
max_true_rel4.748e-9；wall Job12046489 solve220.841s/per18.403s/total246.625s、
max_true_rel4.934e-9；laplace Job12046764 solve247.384s/per20.615s/total272.145s、
max_true_rel4.900e-9。L32 MG 总时长242.2–269.2s 与 mixed 246.6–272.1s 基本
持平（约1.01–1.02×），与 L24 的 MG 2.15–2.47×优势不同；详见
`logs/v20261227125900.txt`。

**§4.F 顶层 PyQCU 全接口/全数值兼容层（2026-12-27）：** 新增 `pyqsw/cann`、
`api`、`lattice`、`tools`（上游纯 Python 工具集）、`production.py`（87 个布局/
源/LIME/HDF5/传播子/perambulator 辅助，HDF5 format/schema 保持上游兼容）、
`smear`、`solver`、`torch` 公共 shim，`pyqsw/__init__.py` 对齐上游 103 个懒导出；
五大四阶段门面 `gauss_gauge`/`stout_smear`/`matvec`/`laplace_matvec`/
`laplace_eigen` 增加 SW 原生 `backend='qsw'`（sw/qcu 别名），torch 后端保持
上游数值。本地随机 4^4/L8 torch 门面差分与 production 辅助 diff=0；`mrhs`
Torch 非 mixed（LegacyMultigrid）与 mixed（mixed_bistabcg chunk70，按 dtype
独立 make_clover）四组合对照上游输出 maxdiff=0、迭代与 report key 一致；新增
`pyqsw/testing/test_pyqcu_compat.py`，本地 95 tests OK（1 skipped），C4
`pyqcd.einsum` 278/278 保持。SW 随机 L8：matvec diff4.227e-14、lap
3.972e-15、eigen eval3.886e-16/vec3.092e-15、production diff0；随机 L16：
lap7.161e-15、eigen eval1.943e-16/vec2.075e-15、qsw eigen 32.25s vs torch
42.25s、mrhs mixed(mass0.1) 49it rel2.364e-10 finite；物理 L24 Job12050807
（48 核组真实 LIME，顶层 production+qsw stout+matvec+mrhs Legacy-MG 12 源）：
load11.114+stout3.606、matvec0.266、MG init4.880/solve51.743、total72.870s，
fused=True，its 50/51，rel1.708e-9..5.163e-9，全部 finite。SWPyTorch torch 参考 Stout 已用纯 NumPy fallback 修复（L8 qsw-vs-torch maxdiff8.892e-16）；`applyPlanQcd` C ABI 已补齐（C++ greedy 规划器由 `swg++ -std=c++17` 编译，SW Job12053064 固定/随机/`_native.plan`/数值回归全 PASS）；qsw Legacy-MG facade 支持 `outer='fgmres'`（SW Job12053656 L8 同参 bicgstab/fgmres maxdiff0/its2/rel5.629e-6，CA-GCR fail-closed）；仅余既有 C 性能边界；详见 `logs/v20261227144300.txt`/`v20261227145700.txt`/`v20261227151000.txt`/`v20261227152500.txt`。

**L32 nonuniform MG 批量 fused Schur 优化（2026-12-27）：** L32 48 核组
grid(4,2,2,3)/Tparts[24,24,16] 的 MG `post` 平滑原被 `dslash_fuse_ok` 的
Gy=Gz=1 限制挡住而退回逐 RHS 标量路径（2-iter profile post3.171s/solve6.033s）。
新增 `dslash_batch_fuse_ok` 按 batch LDM 布局（rows=12*B+21+72）启用任意
Gy/Gz 的 batch fused Schur 两遍路径，并为 `spawn_dslash_batch_c64` 补
`gauge_time_cache`；单 RHS/旧 fused 条件保持。2-iter profile post3.171→2.491s
（-21.4%）、solve6.033→5.327s，true_rel 逐项一致；L32 point/MG 全 12 源生产
Job12054519 its 不变、true_rel 不变（≤5.426e-9）、solve217.645→180.158s
（-17.2%）、prod249.540→211.077s（-15.4%，1.182×），48/48 st0/finite；
同场景 mixed point prod254.183s，MG 反超 1.204×。最终库 1588580B sha
`b60743fd…` 2-iter smoke Job12054965 solve5.345s 同残差；备选
grid(16,1,1,3)/factors(2,4,4,4) Job12054767 2-iter solve4.462s（-16.2%）待
全收敛验证。详见 `logs/v20261227155400.txt`。

**L32 batch fused Schur 多 rank 回归（2026-12-27）：** L8 8^3×16 4-rank
grid(2,2,1,1) qsw Legacy-MG mrhs facade（mixed c64 fine, mg_grid(2,2,2,2),
2 随机源）Job12055290：batch B=2（新 fused batch 路径）vs 单源 B=1
maxdiff=0.000e+00、its[1,1]、rel1.02e-7/1.01e-7、finite=True、ok=True，
最终库 sha `b60743fd…`；详见 `logs/v20261227160000.txt`。

**L32 v8 Gy/Gz 扩展与 MG 生产优化（2026-12-27）：** `cpp/qsw/src/qsw_simd_v8_ldm.h`
为 `dslash_v8_p1_c64`/`dslash_v8_p2_c64` 补齐 Gy/Gz compact halo（y face
[x][z][t2]、z face [x][y][t2]，Gz>1 full-z/half-z 边界 recv compact
expand+color_hop/add，Gz=1 原路径保留），host `spawn_dslash_v8_c64` / wide-MG
`use_v8` 与 slave 分发解除 `Gy=Gz=1` 限制（保留 n_rhs<=8、非均匀 B<=2 scalar）。
L8 4-rank Gy=2 Job12055964、Gz=2 Job12056009 均 batch B=2 vs single B=1
maxdiff=0/its[1,1]/rel1.01e-7/finite；L32 grid(4,2,2,3) 2-iter profile
Job12056033 post2.474→1.155s（-53.3%）、solve5.345→4.000s；L32 point/MG
全 12 源 Job12056115 its/true_rel 与基线逐项一致（≤5.426e-9）、solve133.706s
（较无 v8 180.158s -25.8%，较初版217.645s -38.6%）、per11.142s、
prod166.186s（较无 v8 211.077s -21.3%，较初版249.540s -33.4%），48/48
st0 finite；对 mixed point（prod254.183s/solve226.216s）优势 1.529×/1.692×；
远端库 1588636B sha `a5a3c1a8…`。备选网格 grid(16,1,1,3)/Tparts[24,16,24]/
factors(2,4,4,4) 全生产 Job12055593：solve156.634s、prod193.671s、
its/conv/true_rel（≤5.745e-9）通过、48/48 st0 finite；v8 后
grid(4,2,2,3) 更快，备选保留。详见 `logs/v20261227162500.txt`。

**L32 wall/MG v8 生产验证（2026-12-27）：** Job12056638（48 核组，
grid(4,2,2,3)，Tparts[24,24,16]，真实 L32 LIME，wall 12 源）：setup
load7.730+compact0.746/stout3.562/clover1.253/null14.803/stencil1.346s；
its=[63,63,60,60,60,63,63,63,62,60,62,62] 与基线 Job12045802 一致、conv全1、
true_rel 逐项一致（max7.898e-9）；solve126.298s（基线208.052s，-39.3%，
1.647×）、per10.525s、check10.932s、prod158.790s（基线242.198s，-34.4%，
1.525×）、raw169.722s，48/48 st0 finite；对 mixed wall 基线
（prod246.625s/solve220.841s）1.553×/1.748×。L32 laplace/MG v8 全 12 源
复测见下段（Job12061681）；详见 `logs/v20261227164100.txt`。

**PyQCU CLI 与安装自检补齐（2026-12-27）：** 新增 `pyqsw/_selftest.py`：
`torch` 层（CPU 4^4 独立全算子残差）与 `qsw` 层（SW 原生 c64 Gauss/Clover/
BiCGStab，独立全场残差，缺库/多 rank 报 SKIP，`/proc/self/maps` 路径校验），
`run_all` 支持 lattice 校验与 layer 选择；`pyqsw/__main__.py` 对齐上游
`--selftest [--json] [--lattice]`、`collect()`（依赖/MPI/qsw/einsum backend
状态）并保留既有 `--version`/`--json` 预览字段。SWPyTorch 无 LAPACK 时
`torch.linalg.det` 报错，已在 `lattice.check_su3` 与
`torch_backend.check_su3_torch` 改为显式 3×3 余子式。本地 99 tests OK
（1 skip）；SW Job12057405（修复前 torch FAIL/qsw PASS）→ Job12057891
（torch PASS its87 rel1.234e-6 5.301s；qsw PASS its14 rel3.816e-7 0.269s；
overall PASS）。详见 `logs/v20261227171200.txt`。

**pyqsw.dslash 兼容门面（2026-12-27）：** 新增 `pyqsw/dslash/__init__.py`，
与上游 `pyqcu.dslash` 一致从 `pyqsw.torch.dslash` 导出 17 个函数
（`give_clover*`、`add_I`、`cut_I`、`give_hopping_*`、`give_wilson*`、
`hopping`、`inverse`、`make_clover`、`operator`、`sitting`），并在
`test_pyqcu_compat` 公共模块表面测试中加入 `.dslash`。

**上游 mrhs batch 后端契约测试移植（2026-12-27）：** 在
`test_pyqcu_compat.py` 移植上游 `test_mrhs_batch_backends.py` 的 torch 契约
（(4,4,4,8), mass0.05/csw1, standalone levels1 outer=fgmres 与 levels2 MG
outer=fgmres/smoother=mr/mu_pre0/mu_post20/dof(12,12)/coarse_max_iter8/
coarse_tol_factor1e5），校验 batch vs single 独立 Clover 残差≤5e-6、
相对差≤2e-4(MG)/2e-5(standalone)、报告 fused/native/mode 与逐源收敛字段；
两个模式均 PASS；本地完整套件 99 tests OK（1 skipped）。
**PyQCU 全接口/数值契约收尾（2026-12-27）：** `pyqsw.qsw.torch_backend` 删除本地
API 镜像类并改用 `pyqsw.api`（`ResidualScope`/`LatticeGeometry`/`BackendCapabilities`/
`SolveStatus`/`CGOperator`/`SolverControl`/`BiCGStabControl`/`CGControl`/
`FGMRESControl`/`MRHSControl`/`SolveResult`/`CoarsenConfig`/`MRConfig`/
`CycleConfig`/`StrictMultigridConfig`/`LegacyMultigridConfig`），修复
`TorchBiCGStabDriver`/`TorchCGDriver` 对 API 控制对象的 isinstance 校验及
`SolveResult` 契约；`pyqsw.torch.dslash.TorchLinearOperator` 修正为实际
`(operator, *, mode='full')` 适配器（原误指 `OperatorTorch`）。`pyqsw.torch.solver`
恢复上游位置参数与 `verbose=True` 默认签名（bistabcg/history/fgmres/mr/cacg），
`fgmres` Arnoldi 内积经 `pyqsw.tools.vdot` 钩子；新增私有模块兼容 shim
`_gmres.py`/`_laplacian_eigen.py`/`_legacy_multigrid.py`/`multigrid/legacy_multigrid.py`
（`qcu`/`define` 惰性占位 `_module=None`，导入不触发 CUDA），`LegacyMultigrid`
上下文管理对齐上游（`__enter__` 调 setup、`__exit__` 调 close）；`pyqsw.qsw.mrhs`
torch 路径保留原始 torch gauge/输入对象身份、动态解析
`pyqsw.torch.solver.LegacyMultigrid`、init 固定 `PYQCU_PROCESS_GRID` 并在 run
检测变化、end 兼容 close/end；修复 `production.get_gamma_matrix_in_SS_from_gamma_index`
与 `torch/tools/_multigrid.py` 的残留 pyqcu 导入，`_selftest._loaded_libqcu_paths`
增加兼容别名。公共模块 `__all__`/调用签名与上游审计无差异（strict 类按要求
fail-closed N/A）；适配运行上游公开契约测试：namespace 5/5、krylov torch 5/5、
fgmres 4/4、mixed_bistabcg 3/3、mixed_mg 4/4、two_stage 4/4、solver_tune 19/19、
kappa 3/3、production_helpers_extended 8/8、io 3/3、convert 3/3、
depth_warning 6/6、nullvec_device 3/3、mrhs_shared 3/3、distributed_stencil 1/1、
parity_mg 4/4、production_mrhs 7/9（2 项仅因测试适配把期望改成 pyqsw 而实现保留
上游 `pyqcu.perambulator.v1`/`pyqcu.propagator.v1` 格式串）、tune 12/12（上游
字面量）；其余差异为 CUDA/KUPL/strict-MG/测试专用 fixture（N/A）。本地完整套件
101 tests OK（1 skipped）。

**SW mpi4py 导入兼容修复（2026-12-27）：** SWPyTorch 环境下在 torch 导入后执行
`from mpi4py import MPI` 会在原生扩展加载阶段段错误（Job12059664/12059854
faulthandler 定位 `_mpi_compat.py:16`，日志仅剩 SWTensor blacklist）。修复
`pyqsw/_mpi_compat.py`：新增 `_allow_real_mpi4py()`，`platform.machine()=="sw_64"`
时默认使用纯 Python/共享文件 fallback `_Comm/_MPI`（rank/size/env、Barrier、
Allreduce、Sendrecv、allgather），本机仍用真实 mpi4py，可用
`PYQSW_USE_MPI4PY=1` 覆盖；新增 `test_mpi_compat_sw_fallback_without_mpi4py`。
重传后 SW Job12060208（4x4x4x4）selftest：torch PASS its87 true_res1.234304e-6
5.294s，qsw PASS its14 true_res3.816238e-7 0.316611s，overall PASS/EXIT_CODE=0；
本地完整套件 102 tests OK（1 skipped）。

**PyQCU torch MPI 分布式契约收尾（2026-12-27）：** `torch_backend` 复用
`pyqsw.torch.tools._mpi_roll` 共享上下文（删除重复实现），新增
`_auto_roll_context` 在无显式上下文且 MPI size>1 时按 `PYQCU_PROCESS_GRID`/
`give_grid_size()` 自动激活 halo 上下文，并包装 `HoppingTorch`/`OperatorTorch`
构造与 matvec 方法；`LegacyMultigrid` 无活动上下文时使用 MPI COMM_WORLD 与
`give_grid_size()`；`_distributed_reduction_comm_torch` 在无活动上下文且多 rank
时回退 MPI COMM_WORLD；`TorchBiCGStabDriver`/`TorchCGDriver` 改用 shared
`torch_tools.norm_many/vdot/vdot_many/norm`（批量归约 1 iter 恰 6 次 collective，
scalar fallback 10 次，已加本地回归 `test_torch_krylov_driver_collective_counts`）。
上游 `test_torch_mpi_optimizations` 非 strict 6 项在本地 1/2/4 rank 全部 PASS；
本地完整套件 103 tests OK（1 skipped）；SW Job12061329 selftest 仍 PASS
（torch its87 rel1.234304e-6 5.956s；qsw its14 rel3.816238e-7 0.2566s；
overall PASS/EXIT_CODE=0）。详见 `logs/v20261227183200.txt`。

**L32 laplace/MG v8 全 12 源生产验证（2026-12-27）：** 重新生成 L32 eigen 资产：
Job12061561（48 rank，grid(4,2,2,3)/Tparts[24,24,16]，真实 L32 LIME，10x0.12
Stout）load8.274+stout10.459s、boxes=16、unitarity=2.890e-10、total19.072s；
Job12061617（单 rank Lanczos，32^3）load0.308s、400 it/401 mv、
λ0=7.155126440142e-02、true_res=8.950e-6、total56.296s，
`eigen_l32_t0_n0.npy` 1,572,992B（与基线 λ 逐位一致）。随后 Job12061681
（48 核组，fresh cache，MG_TOL=5e-9，PYQSW_MG_FINE64=1，MG v8）：setup
load6.381–8.382（rank0 7.076）+compact0.744/stout2.711/clover1.260/
null14.852（3 it）/stencil1.343s；12 源 `its=[80×8,66×4]`、conv全1、
true_rel 与 tol5e-9 基线逐项一致（max5.289e-9），rank0 solve_total=148.932s、
per_src12.411s、check11.214s、prod_total=179.981s、raw191.195s，48/48
rank st=0 finite=True；较基线 Job12047196（solve249.853s/prod281.746s）
-40.4%/-36.1%（1.677×/1.565×），对 mixed laplace 基线（247.384/272.145s）
1.661×/1.512×。L32 48 核组 point/wall/laplace 全矩阵与 v8 MG 复测闭合；
`laplace_boxes_l32` 已清理、保留 eigen 资产；详见 `logs/v20261227185000.txt`。

**负结果：v8 null-builder Gy/Gz 门禁解除（2026-12-27）：** 尝试解除
`null_schur_solve_round_v8_c64` 的 `grid[1]==1 && grid[2]==1` 门禁以加速
L32 非均匀 grid(4,2,2,3) null 构建（E=4）。L8 4-rank Gy=2 Job12062307 与
Gz=2 Job12062408 均 ok=True/maxdiff0/its[1,1]/finite；L32 laplace/MG 全 12 源
Job12062490：48/48 st=0/finite、its 不变 `[80×8,66×4]`，但 `null` 15.064s
慢于基线 14.852s，prod_total 181.671s 慢于基线 179.981s（+0.94%），且
true_rel 因 8-lane 求和顺序略变（max5.183e-9 vs 5.289e-9）。原因为 E=4 时
8-lane v8 有一半空闲、向量带宽翻倍抵消收益。已恢复生产库 sha
`a5a3c1a8…` 与原门禁，不纳入代码；详见 `logs/v20261227191500.txt`。
**任务书更新（2026-12-28）：** 当前活动任务书迁移至 `logs/v20261228.txt`；§4 全部未闭合项/
缺口标记【必须全部完成】，§5 仅保留明确 N/A/弃用项；监控已按新任务书重新派发
（100s 会话级 + 独立守护 PID 43006）。

**G7 私有模块/CLI/测试 harness 收口（2026-12-27）：** 上游私有路径已可导入并委托
本地 Torch 参考实现：`pyqsw.torch.solver` 的 shim（`_bistabcg`、`_ca_gcr`、
`_cacg`、`_krylov_drivers`、`_lanczos`、`_laplacian_eigen_mpi`、`_legacy_batch`、
`_mixed_bistabcg`、`_mixed_mg`、`_mr`、`_multishift_cg`、`_two_stage`），以及
`pyqsw.torch.dslash` 私有模块（`_wilson`、`_clover`、`_operator`、`_adapter`），
公共入口保持对象身份；`_laplacian_eigen_mpi` 实现域分解 Lanczos（周期 halo 交换+
全局归约，单 rank 与 2-rank 4^3 验证收敛、残差约 1e-15）；strict-MG 私有路径
（`_multigrid_core.py`、`_strict_galerkin.py`）可导入但统一 fail-closed 抛
NotImplementedError（明确 N/A）。`LegacyMultigrid.init` 动态解析
`pyqsw.tools`/`pyqsw.torch.dslash` hook，兼容上游 monkeypatch。CLI `--version`
已对齐上游（`pyqsw <version>`），`collect()` 保留 legacy preview 字段并增加显式
fail-closed N/A `backends['kupl']`/`backends['cuda']`。`pyqsw/testing/simple/`
最小非发行 fixture（布局/独立真残差/MPI worker 原子发布与集体失败传播）使适配的
上游 `test_lime_slab`、`test_torch_mpi_worker`、`test_torch_mpi_failure`、
`test_multigrid_api`（非 strict）、`test_cli_selftest`、`test_api_contract`、
`test_mg_cache_reuse`（legacy）与 `test_tilelang_optional` 通过，strict/CUDA/KUPL
显式 skip；本地套件 107 tests OK（1 skipped）；详见 `logs/v20261227233500.txt`。

## 2026-12-28 G2 原生 Legacy-MG 收口（levels>2、CA-GCR、Chebyshev、coarse_assets）

原生 SW Legacy-MG 引擎（`cpp/qsw/src/qsw_host.c`、`qsw_slave.c`、
`qsw_mg_transfer_ldm.h`、`qsw_abi.h`）现支持动态 transfer `e`、通用齐次多级上下文
（levels 2..5：递归 V-cycle、通用 33-point coarse apply/BiCGStab、FGMRES 与 CA-GCR
outer、MR 与 Chebyshev smoother）以及新 ABI
`applyMultigridBuildTransitionNullVectorsQsw`。outer mode 字位编码
`FGMRES=1`、`MR=2`、`CHEBYSHEV=4`、`CA_GCR=8`、`mu_post` bits16..23、SW CA-GCR
`block_dim` bits24..31（0=>默认4）；非法组合与 levels>2 mixed precision fail-closed；
多 rank levels>2 in-run 构造要求每个 transition 均有 cached assets（或使用 levels=2）。
随机 L8（Job12079537）与 L16（Job12079909）单 rank levels=3/cached 验证：原生
FGMRES/MR、CA-GCR、Chebyshev 全部有限真残差收敛（L8 L3 vs L2 diff3.872e-14、
CA-GCR diff3.765e-10、Chebyshev diff1.568e-8；L16 CA-GCR diff7.731e-10、
Chebyshev diff2.669e-8）；全局 H5/内存 mapping 缓存复现 uncached 解 diff0。

`pyqsw.qsw.mrhs` 现消费全局 HDF5、ranked slab HDF5 与映射式 `coarse_assets`，
逐 transition 校验形状/dtype/identity（`legacy_mg_cache_shapes(..., transition=k)`；
可选 transition identity 字段保持 transition-0 hash 兼容），支持多 rank 全局缓存
切片，并对篡改/错 transition/畸形资产 fail-closed。Torch 参考差分：L8 Torch
cached parity levels=3（原生 assets）vs 原生解 maxdiff9.130e-13（relnorm1.743e-15，
its1，true rel1.454e-9）；L16 Torch uncached parity levels=3 vs 原生 maxdiff
8.803e-9（relnorm4.217e-12），Torch CA-GCR vs 原生 maxdiff8.191e-9
（relnorm3.923e-12），Torch cached parity levels=3（原生 assets）vs 原生
maxdiff1.472e-14（relnorm7.052e-18）；L8 Torch cached vs uncached（Torch-built assets）diff7.510e-9
（relnorm1.434e-11）。SWPyTorch 大数组兼容修复：SW64 `torch.sum` complex128 在
32768 元素精确但 49152 元素返回 ~1e40（实部 NaN、`vector_norm`=0），且无 LAPACK 时
`torch.linalg.inv` 不可用；`pyqsw.cann.sum_chunked`（<=8192 分块、支持 dim）、
`torch_backend._safe_sum_flat` 与分块64+有限性校验 Faddeev `inverse()` 修复
L8/L16 的 vdot/norm 与 Clover inverse。本地完整套件 111 tests OK（1 skipped）。
远程 SW 生产库 1,614,911 B sha
`8ab0377d52cc40e46382c24ad95dcfbb9964c247b6c39448d0fa21e8286430a0`；详见
`logs/v20261228022300.txt`。

## 2026-12-28 G3.1 非均匀全 RHS fused allgatherv A/B（负结果回退）

在 `applyMultigridACoarseSolveBatchQsw` 实现 opt-in 全 RHS 变长 `MPI_Allgatherv`
（`q_mpi_allgatherv`/`coarse_allgatherv_rhs`，复用 `QswCoarseNbCache` 的 rank 偏移/
长度）。随机非均匀 B=8（c128 API+c64 coarse，`PYQSW_MG_FINE64=1`）：L16 6-rank
grid(2,1,1,3) Job12081114、L24 6-rank Job12081538、L32 12-rank/2节点 Job12081610。
三路径均收敛一致（its=[2×8]、conv=1、finite；true_rel max 3.564e-14/1.024e-13/
7.181e-14）；`hostallgatherv` 与 `hostfused` 逐位一致 diff0，vs native maxdiff
3.769e-13/1.099e-12/5.452e-13。耗时：native 逐 RHS **1.936/11.547/14.448s**，
hostfused 2.215/23.071/36.851s，allgatherv 2.221/23.101/36.888s（比 native 慢
+14.7%/2.00×/2.55×），故默认保持逐 RHS 原生并回退实验补丁（恢复 G2 源码
sha4da3ed3d…；当前生产库 1,614,911 B sha
`8ab0377d52cc40e46382c24ad95dcfbb9964c247b6c39448d0fa21e8286430a0`）；详见
`logs/v20261228024200.txt`。

## 2026-12-28 G6 pyqsw.einsum SW A/B 与 C 性能边界核对

单 rank SW 计算节点 Job12082004：固定 seed=20261228、f64/c128、opt_einsum v3.3.0
dp、交错中位数（3/5 rounds）覆盖 13 类代表性通用收缩；全部数值正确（maxdiff
≤2.05e-12）且比值>1。目标 GEMM/链式/批量/外积/逐元素/归约 2.30–178.25×
（f64 256³ 178.25×、c128 128³ 14.42×、chain3 15.53×、bmm 8×64×64 16.14×）；
trace/diag/transpose 等 512² 小算子 1.15–1.27×（<1ms Python/调度开销边界已记录）。
历史生产尺寸 GEMM 基线（Job11783943 f64 45.57×/1140.61×、c128 208.78×、bmm
3.67×）保持；C4 278/278 PASS；本轮无 C 代码改动，生产库不变
（sha `8ab0377d...`）；详见 `logs/v20261228030200.txt`。

## 2026-12-28 G8 SW LDM/资源利用 KPI 审计

远程 `ldmreport build/qsw_slave.o` 验证：`qsw_ldm_pool` size225024B，private total
225088B≤262144B，shared0B；`swld` 静态251656B。逐项审计 active LDM 内核：z-tiled/
multi-rank/halo dslash 与 c64/c128 batch dslash 动态填满225024B 池（tiled 3×75008B；
batch `(12B+12+9)*span*elem`/c128 `(12*b_chunk+21)` 选最大 z-tile/chunk）；Clover
make/Stout/Gauss 按每 site 固定行数（333*Ht、144*Ht、72*Ht complex）受池上限并
按 outHt 分块/回退；MG transfer/ortho 按 block/单列流式（`K*elem<=POOL`），coarse
dslash `(5E+1)*T`，coarse-wide 线流式 `(10E+1)*Z*T*elem+2*Z*T*8`、回退 `(29E+1)*T`；
v8/SoA 实验路径动态检查 `POOL_SAFE`；Clover apply 动态满池 site 分块。既有 KPI：
单核组 DMA contiguous RW28.54GB/s、read43.61GB/s、strided23.89GB/s、64从核 double
116.85GFLOPS；L24 dslash 有效13.4GB/s/rank（strided56%），Job11896528 spawns974/
243it、p1/mpi/p2=0.456/0.319/1.588ms；dslash/Clover 有效15–19GB/s（63–80%）；
L32 48CG grid(4,2,2,3) prod_total158.790s、48/48核组 active。固定 footprint 内核
受阵列几何与 strided 带宽限制而非剩余 LDM 容量；无 C 代码改动，生产库 sha
`8ab0377d...`；详见 `logs/v20261228030800.txt`。

## 2026-12-28 G1 本地参考工作流端口与去敏测试入口

本地私有 adapter（位于保密本地参考边界内、git 忽略不入库）完成配置默认值加载、
dry-run 规划执行、单进程 CPU smoke 流程，并用 `pyqsw.einsum.contract` 独立校验
扩展基 Gram 正交归一、perambulator contraction 与 save/load 往返误差；详细本地
记录仅保存在忽略 `data/tmp/`。公开仓库不含保密内容：`pyqsw/testing/test_pyqcu_compat.py`
新增 `test_local_reference_workflow_optional_contract`，通过环境变量
`PYQSW_LOCAL_WORKFLOW_PLUGIN` 加载可选本地插件；未配置/缺失时 fail-closed SKIP
并说明（公开树不带保密输入），配置时断言 `smoke()` PASS/finite/误差阈值。本地
112 tests OK（2 skipped）；无 C 改动，生产库 sha `8ab0377d...` 不变；详见
`logs/v20261228031100.txt`。

## 2026-12-28 G3 收口：大规模 batch tiling（G3.2）与 L32 null setup 评估（G3.3）

- G3.2：`applyCloverWideMgFgmresBatchQsw` 对 `n_rhs <= 8` 保持直接单 tile；
  `n_rhs > 8` 经统一分块循环，`n_rhs <= 16` 默认 `tile=8`（`n_rhs > 16` 仍
  `tile=4`；`PYQSW_MG_MRHS_TILE` 仍可覆盖 1..16）。B=12 变为 8+4 两个 tile，
  8-RHS 块命中 v8/fused Schur。SW A/B（B=12、c64 coarse E=4、
  `PYQSW_MG_FINE64=1`，全部 finite/its=[2]×12/conv 全1）：L16 6-rank
  Job12090394 vs Job12090627 4.019→3.162s（1.271×），最终库 Job12093850
  3.293s；L24 6-rank Job12092238 vs Job12092045 26.484→19.315s（1.371×，
  compare Job12092359 maxdiff5.466942e-12 rel4.210767e-14）；L32 48-rank 生产网格
  grid(4,2,2,3) Job12093200 vs Job12093291 9.940→6.734s（1.476×，compare
  Job12093400 maxdiff2.469821e-11 rel3.691782e-14）。L32 12-rank grid(4,1,1,3)
  B12 两种 share_size 尝试 Job12092438/12092745 在 setup 后 SWCH
  DST_RQ_INVALID 挂起并 bkill；改用 48-rank 生产网格完成验证。
- G3.3：批量 c64 null 内层求解候选（`PYQSW_NULL_BATCH=1`，复用 batch fused
  Schur+批量 vec/dot/MPI）L16/L32 逐位 maxdiff0，但 L32 真实 LIME Job12091553
  null 14.9144–14.9146s vs 14.9023–14.9030s（-0.08%，噪声）；nv_iters=0
  Job12091682 仅 0.273s，证明 14.6s 主要在 E 列 BiCGStab 内层 S matvec；
  E=8 Job12093488 base13.93–14.08s/batch16.25–16.40s 对比 E4 base9.2s 更慢。
  batch c64 只摊薄 gauge/MPI 而不减少每 RHS 算术；E=8/4-lane 不采用，G3.3 与
  debug 补丁回退；最终源码仅含 G3.2 sha `9a6dd30c…`，远程库 1,614,911 B sha
  `3eca94ab0c143c648b0359e20593f608e0504d5a8387be9609643aa1c6f9b47d`；本地
  112 tests OK（2 skipped）；详见 `logs/v20261228100600.txt`。

## 2026-12-28 G5 真实 SWPyTorch L16 标准规模 2-MPE 对比

- Torch `inverse()` 快速路径：优先整批 `torch.linalg.inv(batched)`，有限则返回；
  无 LAPACK 时先整批 Faddeev-LeVerrier（c64 有限），仅结果非有限（如 SWPyTorch
  complex128 大 sum bug）才回落 chunk64 并逐块校验。B5/B1 L16 构建从 >10min
  卡顿恢复到配额可控；本地完整套件 112 tests OK（2 skipped）。
- G5.1 B5 compact parity L16 Job12095591（2-MPE，全局 16×16×16×32，x/t 两
  分布式 `OperatorTorch parity_only=True`，phase(-1,1,1,-1)）：x total
  236.1968/236.2998s（op_s58.6079/58.9223s），t total233.6802/233.7230s
  （op_s58.7043/58.8845s）；8 个 compact parity 方法 full/eo/oe/ee/oo/par/
  give_b/give_x 全部 maxdiff0 rel0 finite ok=True，双 rank `B5_DIST2_SUMMARY
  PASS`。
- G5.2 B1 LegacyMultigrid L16 Job12099065（2-MPE x-split，support_parity=True，
  dof_list=[12,4]，min_size2/max_level2/tol1e-4/max_iter6/num_restart2/seed123）：
  将 G2 原生全局 L16 parity 33-tensor assets（`g2_l16_assets_t0.h5`，84,942,848B）
  按 x-split rank 切片为本地 coarse(4,8,8,8) 通过 mapping `coarse_assets` 传入；
  CONSTRUCT59.118/59.310s、INIT0.230/0.037s、SOLVE371.635/371.637s、it2、
  xnorm628.3593/627.7244、独立残差 rel=3.818823e-5（双 rank 相同）、finite、
  PASS。
- G5.3 B3 build_stencil/build_stencil_mt L16 coarse8^4 256-probe 子集
  Job12099543（2-MPE，fine16^4/coarse8^4/E2/e2，128 选点×2=256 probes）：
  MT_FAST27.562/27.695s、MT_SLOW46.271/46.416s、MT_BATCH20.027/20.138s；
  MT_SLOW/MT_BATCH 对 MT_FAST maxdiff0、Galerkin 采样 maxdiff0、两 rank 局部
  3-tensor SHA 相同 `751a9192d804befd65a8ad384aa57a5a0a2a3d1e1b5580e2ccbf5c158d82376b`、
  PASS。中规模 fine8^4/coarse4^4 512-probe 参考 Job12096110 亦 maxdiff0/
  Galerkin1.96e-7；全 8192-probe 尝试 Job12096214 在单线程参考 >7min 后按配额
  终止；按任务书 256 probes 口径完成。
- C 代码未改；生产库保持 G3.2 1,614,911 B sha `3eca94ab…`；详见
  `logs/v20261228115500.txt`。
