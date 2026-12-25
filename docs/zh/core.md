# 核心功能

PyQSW `0.1.0` 是面向 `switp`（神威 SW 计算环境）的格点 QCD 移植首个预览版本，
当前包含：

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
性能数据）。其二，SW 计算潜力利用率与本地保密文档技能吸收率低：单核组实测 strided DMA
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
