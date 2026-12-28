# 上游同步矩阵（2026-12-25 初始版）

本页跟踪公开 PyQCU 后端与 PyQSW SW 实现之间的同步缺口，随关闭项更新；详细日志见
`logs/`，任务书见 `logs/v20261225.txt`。

## cuda-qcu → sw-qsw

状态：**OK**=已实现且经 SW 数值/ABI 验证；**PARTIAL**=入口存在但回退或缺少生产特性；
**IMPL**=核心实现存在但 setup/规模验证未完成；**N/A**=不支持（已记录）。

| 领域/入口 | cuda-qcu 能力 | sw-qsw 状态 | 说明/证据 |
|---|---|---|---|
| ABI 符号表面 | 51 符号 | OK | 51/51 导出；上游 ABI 测试及 SW 1/2/4-rank 检查通过 |
| Wilson dslash/test | c64/c128、parity、phase、dagger | OK | LDM/DMA z-tile+span hop；SW 8³×16 c128 0.874ms；L24 6-rank 9.0ms；通用3×3 gauge回退 |
| Wilson BiCGStab/CG+Schur | c128/c64、MPI | OK | SW 2/4-rank、L24 生产单源真残差通过；融合 dot 内核 |
| Laplacian | 3D、MPI | grid[3]!=1 标 N/A（与上游一致） | 3D plan -2 Laplacian 物理 T=1，上游 CUDA/DCU 仅用 x/y/z 三方向 face 通信，时间进程轴对 3D 场无物理 slab 意义；SW 支持 grid[3]=1 单/多 rank，grid[3]!=1 显式返回 UNSUPPORTED。 |
| Stout/Gauss | 单/多 rank | OK | LDM内核；多rank ghost halo；L24/L32/L48生产Stout验证；native Gauss/Stout 非均匀6-rank grid(2,1,1,3) 与单rank全局参考逐位一致（Jobs12002840/12004909 maxdiff0） |
| Clover make/inverse/apply | c64/c128、单/多rank | OK | block-diag compact；multi-rank direct_out 消除 clover_ext；L48 setup验证；非均匀全偶 6CG grid(2,1,1,3) L24/L32 真实 gauge 验证（Jobs11998298/11999757，inv~1e-16 finite） |
| Clover dslash/Dirac/reconstruct | S_p 契约 | OK | Schur 契约对齐、warm start params[57]、真残差 fail-closed |
| Clover BiCGStab/multi-RHS | fused mrhs、混合精度、批处理 | PARTIAL（功能多RHS/混合已对齐；c64/c128 plain 单 rank 与任意 4D 多 rank 分片已批处理并默认启用；mixed multi-RHS 已用 workspace+compact4 复用优化，其余待补） | 单RHS c64 混合 c128 残差修正 + site-major compact Clover（L24 ≈1.65×，Job11866162）；multi-RHS `rhs_tile=1/2` 与逐源单解 maxdiff=0（L8/L16 单/2/4-rank 与 time-split c128/c64；Jobs11975654/11976258/11976544/11976640/11977938）；mixed c64/c128 reliable update 已验证 L8/L16 1/2/4-rank/time-split（Jobs11976037/11978566/11982563/11983605/11983756/11983820/11985409/11985526/11985700，reldiff约2–8e-9）；B=4 all-in（含逐源 init/end/残差检查）1.85–2.34×，但隔离 solve-only 仅 0.881–0.966×：plain generic 驱动忽略 rhs_tile 逐 RHS 串行，仅 mixed 用 tiled c64 batch 内核；plain 共享批内核（M1–M3）待做（SW Jobs11991668/11990717/11990771，maxdiff0）；L16 单 rank mixed B=4 Job12000692：tile1 solve-only0.725/all-in1.463、tile2 0.888/1.799，its[11,11,11,11]，rel3.301e-10，maxdiff0.0；L16 单 rank plain c128 B=4 Job12000792：tile1 solve-only0.939/all-in1.858、tile2 0.941/1.837，its[9,9,10,9]，rel7.256e-9，maxdiff0.0；复用单源求解器已算真残差（去除每 RHS 重复 Dirac）后：Job12005300 L16 c128 tile1/2 solve-only0.988/0.988 all-in1.953/1.928；Job12005351 L8 c128 solve-only0.968/0.973 all-in1.963/2.023、c64 solve-only1.018/1.014 all-in2.457/2.438（its/rel/maxdiff0 不变）；mixed multi-RHS 同样复用已收敛轮次残差（Job12005808 L16 B=4 tile1/2 solve-only0.755/0.928 all-in1.524/1.880，its[11,11,11,11]，rel3.301e-10，maxdiff0.0）；单源 mixed 同样复用已收敛轮次残差（Job12006156 L16 B=4 逐源 mixed solve_total2642.7→2527.1ms、2597.0→2482.8ms，约-4.4%，multi绝对耗时不变）；L16 2/4-rank mixed multi-RHS B=2 Jobs12006606/12006744：2-rank x-split c128 tile1/2 1105.0/720.2ms its[11,11] rel3.401e-10 maxdiff0.0、c64 plain 315.9/314.8ms its[7,7] rel2.736e-7 maxdiff0.0；4-rank xz-split c128 tile1/2 1118.0/931.4ms its[11,11] rel3.999e-10 maxdiff0.0、c64 plain 508.9/509.4ms its[7,7] rel2.801e-7 maxdiff0.0；plain multi-RHS 增加 per-call compact Clover 逆打包缓存 + 9-vec 工作区复用（Jobs12011625/12011728/12012163/12012209，库1520252B sha256 b16ccc4f…b813ff）：L8 c128 solve-only1.117/1.131、c64 1.154/1.152，L16 c128 1.349/1.352（multi2064.9/2058.1ms vs 单源 solve_total2784.6/2781.6ms；仅打包缓存1.219/1.223），all-in2.356–2.803，maxdiff0.0/its/rel 不变；2026-12-27 M1 第一步：c64 row-major batch compact Clover 内核（compact=3）+ opt-in `PYQSW_MRHS_C64_BATCH=1` lockstep plain 路径，库1528881B sha256 9709b465…81de（直接 planar I/O+工作区缓存）：L8 c64 multi81.56/73.18ms vs generic97.33/97.40ms（cold -16%/warm -24.8%，solve-only1.372/1.516，maxdiff1.192e-6）、L16 c64 967.08/830.90ms vs generic1047.18/1028.81ms（cold -5.6–7.7%/warm -15–19%，solve-only1.536/1.788，maxdiff0）默认仍 generic（maxdiff0门禁）；L16 mixed 回归未变（Job12015611，its11 rel3.301e-10 maxdiff0）；mixed multi-RHS 复用已优化（workspace cache + row-major compact4/B=1 site-major），剩余 A5/A6 等；2026-12-27 续：补齐单源 alpha 半步提前收敛判定后 L8 maxdiff0（1.192e-6→0），默认启用单 rank plain c64 lockstep（`PYQSW_MRHS_C64_BATCH=0` 回退 generic），生产库1528881B sha256 9d4c5ed7…94de0，L8 B=4 c64 81.20/72.79ms（solve-only1.361/1.521）、L16 968.51/835.43ms（solve-only1.535/1.777）、L8 B=2/B=8 maxdiff0（Jobs12018052/12018105/12018166/12018258/12018405）；c128 未受影响 |
| base MG transfer/coarse/wide/A-coarse solve | LDM+MPI halo | IMPL | 核心内核实现并通过小格点/2/4-rank 验证（L16 4-rank time-split Jobs11990917/11990983：Galerkin1.595e-11/4.829e-7、direct diff0、V-cycle2.343e-16/1.171e-7）；非均匀 6-rank L16 grid(2,1,1,3) tagged stencil/demux 改用 MPI-allgather 轴 origins/global extents（Job12002157 Galerkin c64 rel4.870e-7、mixed solve rel3.541e-14、V-cycle deterministic；均匀回归 Job12002238 rel3.721e-7/2.153e-14）；非均匀 batch wide-MG 自 2026-12-27 起默认 fused（axis-separable fine/coarse 块；coarse 逐 RHS 原生 tol 早停；B2 0.698s vs 顺序0.771s、B8 1.898s vs 3.086s，true_rel3.541e-14/3.552e-14，Jobs12028892/12028950/12028988）；`QswCoarseNbCache` 泛化变步长 gather/peer 表与变长 P2P exchange，host 变步长 replicated 路径 opt-in `PYQSW_MG_COARSE_HOST_NONUNIFORM=1`；batch coarse 增加每 RHS 相对残差早停（coarse_its 44→6）；非均匀 B<=2 禁用 v8；uniform L8 单 rank/2-rank MRHS 回归 PASS（Jobs12028670/12028790）；tagged builder 批量 S 应用（apply_chunk=4，batch dslash/compact3 Clover）L16非均匀 stencil0.932-0.939→0.800-0.807s（-14.5%）、L8 2-rank0.212→0.151s（-28.8%）、L8 c128 0.323→0.271s（-16.1%），数值逐位同基线（Jobs12030160/12030225/12030291/12030337）；wider halo/邻块缓存优化待验证 |
| Strict-MG restrict/prolong/coarse/onsite/join/prepare/reconstruct/fine MATPC | MPI、递归 | N/A（已弃用） | 按2026-12-26用户指令已弃用的 strict-MG 不再移植/对齐（历史内核保留冻结） |
| Strict Init/End/VCycle/FGMRES | 递归、FGMRES | N/A（已弃用） | 按2026-12-26用户指令已弃用的 strict-MG 不再移植/对齐 |
| Clover MG lifecycle / preconditioner / multi-RHS | 真实 coarse MG、fine64/coarse_c64、MR/FGMRES 平滑 | PARTIAL（两层真 MG 路由完成） | 旧 lifecycle/preconditioner/group/multiRhs 入口 levels=2 改走 native wide-MG/真 V-cycle（L8/L16 单/2/4-rank c128/c64 PASS，精确 Galerkin/direct wide-MG/BiCGStab/Dirac 真残差对齐；levels=1 保留 fine-only 参考；mixed fine64/coarse_c64 V-cycle L8/L16 单 rank 对齐；levels>2 显式 fail-closed；verify 支持 compact+full-time 双布局）；两层宽 FGMRES+tagged builder 已有 L24/L32/L48 setup 验证；mixed fine c128+coarse c64 的 2-rank x-split/4-rank xz-split 已验证 L16（Jobs11991131/11991253：Galerkin5.44e-7/6.17e-7、old its2 true_rel3.45e-14/3.53e-14、deterministic V-cycle）；混合 6-rank 非均匀 L16 grid(2,1,1,3) 在 tagged-builder/demux origin 修复后通过（Job12002157：Galerkin4.870e-7、old its2 true_rel3.541e-14、V-cycle deterministic；Job12002238 均匀 L8 回归）；非均匀 batch wide-MG fused 默认启用后 B2/B8 对顺序回退 1.10×/1.626×（Jobs12028892/12028950/12028988）；uniform L8 2-rank mixed MRHS 回归 Job12028790 PASS；fine c64/coarse c128 反向按 host dtype 检查 fail-closed |
| local/transition stencil builder | GPU windowed/colored、多rank | IMPL（构建器已对齐；性能待优化） | 分布式 tagged 33-run Galerkin builder（确定性全局tag+Cholesky demux，单/2-rank 与旧精确 builder rel~1e-15 c128）；local/windowed vs tagged 2-rank x-split 一致（c64/c128，Job11985812）；block4/退化 extent/local/transition 探针一致；剩余退化奇数局部 extent 与上游 PyQCU parity 偶 local 要求一致保持 fail-closed（A9 已重定位为全偶 6CG grid）；去重/内存/性能量化待续 |
| null-vector builder/block CGS2 | 逆迭代/正交化 | OK/IMPL | 已实现并接入生产 MG setup；L8/L16/L24/L32/L48 构建器运行验证（E2/E4/E8+block 变体）；退化奇数 local extent 与上游偶 local 要求一致 fail-closed；A4 进一步性能优化待续 |
| 混合精度/coarse c64/fine64 | c64 Krylov+c128 reliable residual、coarse c64 | PARTIAL | C opt-in 混合驱动（c64解+c128残差修正）L24≈1.65×（Job11866162）；Clover BiCGStab mixed 已验证 L8/L16 单/2/4-rank/time-split（reldiff约2–8e-9）；Legacy-MG fine64/coarse_c64 mixed V-cycle L8/L16 单 rank 对齐（Jobs11982447/11982492）；mixed Legacy-MG 2/4-rank 已验证（Jobs11991131/11991253）；fine c64/coarse c128 反向 fail-closed |
| tuning/cache/runtime knobs | solver/MG tuning cache | N/A（CUDA调优）/ SW env+缓存已审计 | 上游 tools.tune/QcuSession/block-size 调优属 CUDA 宿主机（A8 审计）；SW 内部 wide-MG/mixed 缓存与 env 开关已审计并在清空环境后跑生产 |
| 多rank Stout/Clover halo | kernel内GPU halo | PARTIAL | host扩展ghost（direct_out消除clover_ext）；L8/L16/L24/L32/L48 多 rank Stout/Clover/Gauss 已验证；非均匀偶数 T 切分 6CG grid(2,1,1,3) 已在 L24/L32 真实 gauge 与 L8/L16 独立参考验证（Jobs11997653/11997974/11998298/11999757）；核内通信重叠/异步未实现 |
| L24/L32/L48 性能同步 | AC9R stab88参考 | GAP | L24混合仍远慢于AC9R；L32/L48按L24门禁冻结 |

## torch-qcu → torch-qsw

`pyqsw/qsw/torch_backend.py` 为 torch 参考后端（基础算子、Wuppertal/Stout 涂抹、Eexyzt 收缩、SU(3) 规范场生成/检查、格点源、本地 linalg/stencil/传递/null-vector 构建器、Wilson/Clover 公共API 与 Hopping/Sitting/Operator/LinearOperator 类、本地API控制驱动、HDF5/分层缓存；MR、FGMRES、CACG、多shift CG、通用/块 BiCGStab、two-stage、TR-Lanczos/CA-GCR/Laplacian 本征对、单源/批量混合精度 BiCGStab 与混合MG V-cycle 类；分布式 roll 上下文与全局 reduction、LegacyMultigrid 层级/缓存资产/批驱动；可选 TileLang matmul 面）。Strict-MG/strict builder 保持冻结 N/A（已弃用）。

| 上游 torch-qcu 模块 | torch-qsw 状态 | 缺口 |
|---|---|---|
| Wilson dslash/Schur/BiCGStab/CG | OK（基础+分布式 parity/batch） | eager参考之外已补 give_wilson/give_wilson_eo/oe、give_hopping_plus/minus、give_wilson_plus/minus、HoppingTorch/OperatorTorch；parity_only 释放与粗 Galerkin P^H D P 分支与上游对齐（44/44 diff=0）；分布式 roll 上下文接入 Hopping/Operator/apply_stencil 并限定全局边界 phase，批量 parity hop 对齐上游 `_parity_batch_hop`；伪 2-rank x/t-split compact parity 与 Hopping/Operator diff=0；真实 SWPyTorch 两进程 parity/batch 与 compact parity x/t-split 8 方法 maxdiff=0 PASS（Jobs11998906/11999292/12008580）；L16 规模待补 |
| Laplacian | OK（基础） | 参考算子、gamma/gamma5/gamma_gamma常量；单rank laplacian_eigenpairs参考 |
| Clover make/inverse/apply/split | OK（基础） | Faddeev–Leverrier inverse、宇称拆分、宇称t/2布局辅助、SittingTorch、上游参数顺序兼容与give_clover_ee/oo |
| Stout smear | OK（基础） | Stout 投影/指数与单rank Wuppertal 高斯涂抹 |
| 分布式 rollout/MPI context/linalg helpers | OK（伪/2-rank + 真实 SWPyTorch 两进程 full/parity/batch；L16 待补） | 移植上游 `_mpi_roll`（RollContext/activate/deactivate/distributed_roll/global_shape/local_coordinate/face_tag/roll）；vdot/vdot_many/norm/norm_many/block_vdot/batch_vdot/batch_norm2 经活动上下文 communicator Allreduce（单次打包 collective，缺 mpi4py fail-closed）；伪 2-rank 与全局参考误差<1e-12、与上游 tools diff=0；真实 SWPyTorch 独立两 MPE 进程 LegacyMultigrid 4^4 full-field/parity/full-batch/parity-batch 全 PASS（Jobs11998906/11999292：文件 Sendrecv/Allreduce/Barrier + RMS_RANK/SJOB_STASK_NUM；全局残差1.87e-5/3.79e-5/1.87e-5/3.79e-5 finite；函数式加法规避 SWPyTorch complex `+=` 派发失败）及 L8 规模 8^3×8 2-rank full-field PASS（Job12000507：local(4,8,8,8)，init37.7s/solve8.4s/it3，全局残差2.01e-7 finite）；2-rank fgmres outer 在 max_iter6 有界有限且与本地 CPU 非收敛行为一致（Job12006326 rel7.13e-1/5.05e-1 vs CPU7.13e-1/5.10e-1）；真实进程 L16 规模待补；build_stencil 与上游同为单 rank 口径 |
| multigrid/Strict-Galerkin/hierarchical tools | PARTIAL（Legacy 核心/缓存/批驱动已对齐；ranked/slab HDF5 cache 工具已移植；真实两进程 full/parity/batch PASS；8x4x4x8（1024 sites）compact parity 2-MPE 16/16 maxdiff0 PASS（Job12026434）；标准 L8 8x8x8x16（8192 sites）2-MPE 16/16 maxdiff0 PASS（Job12027130）；L16 待补） | local_orthogonalize/restrict/prolong（单源+批量）、apply_stencil、build_stencil、give_null_vecs、混合MG V-cycle/cycle预条件；LegacyMultigrid 核心（init/cycle BiCGStab+粗校正/CA-GCR/FGMRES/V-cycle/warm/parity）、cached/lazy 粗算子、Mapping/全局 HDF5 coarse assets、solve_batch 批驱动、absolute-tolerance oracle、3-level 与标准 L8 8^3×16 dof[12,24] 上游直接差分 0.0；伪 2-rank full/parity/batch 通过全局残差；真实 SWPyTorch 独立两 MPE 进程 4^4 full-field/parity/full-batch/parity-batch 全 PASS（Jobs11998906/11999292 残差1.87e-5/3.79e-5/1.87e-5/3.79e-5 finite）及 L8 规模 8^3×8 2-rank full-field PASS（Job12000507 残差2.01e-7 finite）；标准 L8 8^3×16（8192 sites）2-rank PASS（Job12027333 init71.64s/solve10.98s/its2/rel1.93e-5 finite）；真实 L16 标准格点待补；`pyqsw.tools._legacy_mg_cache` 已移植（全局/ranked-slab HDF5 写入/读取/manifest/patch/validate，roundtrip 及与上游 assemble diff0，本地 84 tests）；真实 L16 标准格点待补；strict-MG/local windowed strict builder N/A（已弃用） |
| mixed/block Krylov、GMRES、CA-GCR、CACG、two-stage、Lanczos、multishift、eigen | PARTIAL | 已实现 MR/FGMRES/CACG/multishift/通用BiCGStab/块BiCGStab/two-stage/TR-Lanczos/CA-GCR/mixed_bistabcg单源+批量/Laplacian本征对；TorchBiCGStabDriver/TorchCGDriver 控制面驱动；LegacyMultigrid 批驱动（solve_batch_tensors/solve_batch_sources，BiCGStab/FGMRES）与分布式全局 reduction 已对齐（c64 L8/batch/伪 MPI diff 0）；剩余 SW-MPI 真实 torch 与 L16 标准格点对比 |
| matul/einsum/tuning/session utilities | PARTIAL（matul 面已有；CUDA tuning/session N/A） | Eexyzt_exyzt2Exyzt 收缩辅助、SU(3)规范场生成/检查、格点源生成器、HDF5张量存取与RAM/磁盘分层缓存；可选 TileLang 面 TileLangUnavailable/matmul_gpu/matmul_cpu/Eexyzt alias（PrimFunc 工厂或 fail-closed）；pyqcu.tools.tune/QcuSession 属 CUDA 宿主机调优/会话，按 A8 审计记 N/A |

## 关闭要求

1. 每项维护状态并关联 SW Job ID/日志；OK/IMPL 必须可复验。
2. 优先关闭高影响 fallback/缺失：真实 Clover-MG、混合精度与稀疏/粗层资产、multi-RHS
   共享内核、torch 参考覆盖。
3. SW 利用率 KPI 与本地保密 SW 文档吸收进度记录到 `logs/v20261225.txt`；公开文档不复制
   保密正文。
4. 按 2026-12-25 硬性门禁，L24 达到 cuda-qcu 性能前仅在 L24 迭代；L32/L48 生产实测冻结。

> 最近更新（2026-12-25）：LDM pool 提升到最大运行安全 225024B，DMA 分块≤32KiB，swgcc 从核符号长度/cache 约束已记录；L24 MG 两层原型和 builder 已跑通，性能门禁未达，L32/L48 仍冻结。

> 最新更新（2026-12-25 09:03）：L24 MG profiling 显示 coarse 约占 solve 63%，且宽内核主瓶颈为内层标量 double 计算（line-streaming DMA 将调用数降约12×但 coarse 仅3.27→3.09s）；`nu_post=0` 跳冗余 matvec 使 solve 5.65→4.98s。多 RHS/混合精度加速专项 M1–M8（fused batch dslash/Clover LDM、lockstep/block BiCGStab、mixed multi-RHS、batch MG、native c64/SIMD）已写入任务书 §4.E。

> 2026-12-25 11:15 update: L24 12-core-group (2 nodes x 6 MPE, grid (6,1,1,2)) production mixed single-source Job 11892578 reaches solve 18.303 s / total 30.693 s / true residual 3.105e-9 (6-core-group single node 29.420 s solve; 1.61x speedup). A single compute node exposes 6 core groups; 12 core groups require 2 nodes.
> 2026-12-25 11:55 更新：RHS-lane qsw_v8（8 RHS floatv8 车道）已实现并通过小格点验证（Job11893470）；L24 12核组 batch8 2it profiling（dslash0.287s/Clover0.024s/vecdot0.510s/prep0.137s/recon0.123s）显示 Clover 约3×/RHS 加速，但 dslash halo/源流量随RHS线性放大及标量 vec/dot 主导，v8 保持 opt-in（`PYQSW_MRHS_V8=1`），默认仍为12核组单源路径。
> 2026-12-25 12:05 更新：L24 24核组（4节点×6 MPE，grid (3,1,1,8)，local (8,24,24,8)）生产mixed单源 Job11895282：solve 12.372s、total 19.602s、真残差2.525e-9、767 it（相对单节点6核组2.38×，相对12核组1.48×）；时间维切分降低单rank halo且满足LDM容量。
> 2026-12-25 13:50 更新：L24生产mixed单源当前最佳为48核组（8节点×6 MPE，grid (6,1,1,8)），含hybrid tiling、own-source LDM复用、phase1 x-span cap256与Clover apply寄存器分块：Job11900138在CORR_ATOL=5e-5下 solve **6.450s**/total **11.879s**/真残差 **3.589e-9**/693it（相对单节点6核组4.56×；距~3.23s门禁仍差~2×）。负结果已回退：小分块DMA均衡、phase1异步iget gather。剩余差距需真实低模/多级MG降低~700次BiCGStab迭代并继续削减DMA流量。
> 2026-12-25 16:00 更新：L24 48核组（8节点×6 MPE，grid (6,1,1,8)，融合dslash+Clover+TGC，CORR_ATOL=5e-5）12源真实生产实测（Job11909032）：solve 78.533s（每源6.544s）、total 84.990s、max真残差4.461e-9（12源全部<5e-9 fail-closed通过）、迭代638–1073。对门禁47.492s为1.79×；剩余差距需低模/MG降迭代或内存流量/同步突破。

> 2026-12-25 19:00 更新：验证口径收紧为对 PyQCU/PyQCD 的逐功能移植，并在 L8 上与 kupl-qcu/torch-qcu（及 PyQCD 参考）做逐项数值差分比对。此前基于随机 null（nv_iters=0）和首次 E4/nv_iters=1 的 MG 结论不代表 CUDA-qcu Legacy-MG；已将 MG 组件（null inverse iteration、CGS2、restrict/prolong、tagged 33点 stencil、wide coarse、coarse Krylov、fine MATPC、smoothing/V-cycle/FGMRES）列入逐组件 L8 对齐清单，数值 parity 完成后再评估性能。

> 2026-12-25 18:55 L8逐功能比对首项通过：MG `local_orthogonalize`/`restrict`/`prolong`（c64，L8 8^3×16，E4，e12，coarse4^4，Job11919377）与`pyqcu.torch.tools._multigrid`参考在c64舍入级一致（ortho norm 32.0000000007 vs32.0000001272，投影差~4e-7；coarse/prolong~1e-7相对；Gram maxerr7.153e-7 vs8.345e-7）。待继续null builder、tagged 33点stencil、wide coarse、coarse Krylov、fine MATPC、smoother/V-cycle/FGMRES及c128与PyQCD/einsum逐项比对。

> 2026-12-25 19:05 L8 逐功能比对：宽 33-point 粗算子 `applyMultigridCoarseDslashWideQsw` 与 `pyqcu.torch.tools._multigrid.apply_stencil` 一致（L8，c64，E4，粗4^4，种子301-305；Job 11919622）：范数 2.397334099641e+02 vs 2.397334094296e+02（相对差 2.2e-9），投影差 ~1.7e-7。

> 2026-12-25 19:20 L8 逐功能比对（续）：c128 `local_orthogonalize`/`restrict`/`prolong` 与 torch 参考在打印精度一致（Gram maxerr 1.554e-15，Job 11919927）；基础粗 dslash 与 torch `apply_stencil(hop_nn, diag=0, sit, v)` 一致（范数相对差 1.8e-9，Job 11920090）；粗层 BiCGStab 与同算法 numpy 参考一致（均 4 次迭代，解范数相对差 1.6e-8，A*x 相对差 1.9e-8，Job 11920312）。

> 2026-12-25 19:30 L8 逐功能比对（构建器）：清理干净环境后（发现残留 `PYQSW_MG_NULL_SMOOTH=10` 等实验变量曾造成 12% 假差异），L8 c64 E4 Gauss+Clover probe（Job 11920835）中 `applyMultigridBuildNullVectorsQsw`（nv_iters=2）块 Gram 误差 7.153e-7，||Sv||/||v|| 从随机 1.034 降至 0.863–0.866；`applyMultigridBuildStencilTaggedQsw` 与精确 Galerkin P^H S P 在 4 个随机粗向量上相对差 3.58e-7..3.93e-7，PASS。null builder 已补充内部临时用 nv_tol 覆盖 solver atol 并恢复，与 CUDA 一致。

> 2026-12-25 19:40 L8 逐功能比对：c128 MG 全链路（null builder nv_iters=2 + tagged 33点 stencil + 宽粗 BiCGStab + 二层 FGMRES）在 L8 c128 E4 通过（Job 11921498）：块 Gram 误差 1.998e-15，精确 Galerkin P^H S P 相对差 1.048e-12，FGMRES 7 次迭代真 Dirac 残差 2.973e-9。

> 2026-12-25 19:45 L8 生产参数 MG 收敛（mass=-0.277，csw=1.160920226，反周期时间；Job 11921577）：普通 Clover BiCGStab 8 次迭代（真相对残差 1.55e-7）；两层宽 FGMRES（E4/E8，nu_pre=nu_post=2，coarse tol=1e-3）4 次迭代收敛（真相对残差 1.40e-7）。此前 L24 MG 差结果归因于残留环境变量污染（`PYQSW_MG_NULL_SMOOTH` 等），正在干净环境重测。

> 2026-12-25 19:50 L8 逐功能比对：物理 `applyMultigridPhysicalProlongQsw`/`RestrictQsw` 与 CUDA `apply_multigrid_a.cu` 公式参考一致（L8 E2,e3,4^4,coarse 2^3x1；Job 11922699）：c64 范数相对差≤8.3e-8，c128 打印精度一致，伴随误差 c64 1.4e-6、c128 1.776e-15。

> 2026-12-25 20:40 本地 PyQCD/PyQSW einsum 逐 API 比对：278/278 通过（15 方程 × 4 dtype × 4 optimize，及 contract_path/contract_expression/shared_intermediates/shape_only/format_const/query_specialization；PyQSW 有意默认 specialize_enabled=False，其余字段一致）。SW 两 screen SSH 会话被重置，远端验证暂受阻，需重新登录。

> 2026-12-25 20:05 实现修复（待 screen 恢复后 SW 复验）：wide 两层 MG FGMRES 现使用与 CUDA Legacy-MG (`fine_dslash_op`/`setup_b__o`) 一致的无预条件 odd Schur 算子 S 及 prepared RHS，修复了与 S 基 tagged Galerkin stencil 的算子错配；局部 CGS2 重写为单列 LDM 流式核（对齐 CUDA shared 单列策略），tagged contract/demux 扩展到 E>16（demux RHS 逐列求解，LDM 约 35KB），支持 CUDA best_mg 的 E=20/4^4 block 配置。本地 C harness 已验证流式 ortho（c128 Gram 误差 1.33e-15，in-place 逐位一致）。SW 远端 L8/L24 复测待 20:12 断联的两 screen SSH 恢复后进行（旧凭据已被拒）。

> 2026-12-25 21:10 SW screen 恢复；Job 11926114 验证 L8 c64 E=20/4^4 block 的 S-basis 全链路：null 2.284s、tagged stencil 3.130s、Gram 2.325e-6、精确 Galerkin 4.783e-8；CUDA 配置 (mu_pre=0/mu_post=20/coarse 8it) FGMRES 1 次迭代收敛，真残差 1.660e-7。

> 2026-12-25 21:20 L8 核心算子比对：Wilson hopping（反周期时间边界）、Laplacian、Stout（dir_ignore 4/3, quda）、Clover make/inverse 均与 torch-qcu L8 参考一致（Job 11929648；c64 相对差≤~1e-8，c128 打印精度一致）。null builder 现按 CUDA 仅在内部放宽内层求解器残差门（`g_mg_null_relax`），独立求解仍 fail-closed。

> 2026-12-25 21:30 L24 干净环境 S-basis MG（E4/4^4-block，nv3，mu_pre=0/mu_post=20，coarse 8it；Job 11931007）：null builder 74.37s、stencil 4.05s、FGMRES 20it（真残差 5.95e-5，tol1e-5 未收敛）solve 11.69s；profile coarse=0.955s/post=9.626s；4^4 粗化使 coarse 成本从约 60s 降至 0.955s，c64 底噪限制达到 5e-9，后续需 mixed fine64/c128 MG。

**多 RHS MG / v8 / 批量粗层同步状态（2026-12-26 00:48）**：
- L8 批量验证（Job11943578，n_rhs=2，v8+hybrid+批量粗层）：iterations=[1,1]，
  converged=[1,1]，true_rel=1.315e-7/1.311e-7，与单源 maxdiff=8.121e-8，
  finite。
- L24 48CG B=8 当前最佳（Job11943579，缓存 `_g6118`，E4/block4/nv3/post20，
  tol1e-8）：8/8 源 60-62 外层收敛，true_rel 2.783e-9..5.321e-9，
  solve29.709s，per_src3.714s，total43.131s。
- 48CG 融合+hybrid A/B（Job11943771，`PYQSW_V8_FUSE=1`）：solve31.638s，
  per_src3.955s（更慢，默认关闭融合）。
- 单源参考：solve7.493s（61it，rel4.723e-9）；4源 mixed multi-RHS BiCGStab
  对照（Job11939066）：per_src6.014s（批处理无显著收益）。
- 新环境/API：`applyCloverWideMgFgmresBatchQsw`；`PYQSW_MG_NO_V8=1` 禁用 v8；
  `PYQSW_V8_FUSE=1` 启用可选融合 v8 Clover；粗层批量由
  `applyMultigridACoarseSolveBatchQsw` 提供（host复制Galerkin matvec + 批量
  MPI allreduce/allgather）。

## 2026-12-26 02:25-02:35 — v8 融合 dot2 与 halo 半旋量压缩

- v8 Clover mode1 融合 dot2（`QswCloverApplyArgs.dot_mode`；
  `PYQSW_V8_DOT=0` 运行期回退）：L8 逐位一致；48CG B8 Job11947522/11947867
  迭代与真残差与之前逐位一致；同二进制 A/B Job11948409 显示 solve -0.543s
  （post15.366→14.877s）。probe 分段：LIME2.955/Stout1.118/Clover1.248/
  缓存0.790/8次残差检查6.482s。
- v8 halo 半旋量压缩（v8_project_compact/v8_expand_compact/v8_color_hop，
  face 缓冲 12→6 分量/站点）：4-rank grid(2,1,1,2) Job11948998 对旧库参考
  Job11948704 global_reldiff=3.160e-10 且迭代/残差一致；L8 Job11949054
  逐位一致；48CG B8 Job11949209 solve25.564s、per_src3.195s（达3.231s门禁）、
  total38.607s；profile pre1.576/restrict4.576/post11.908/mat3.918/ortho1.071s，
  v8mpi 4.372→2.211s（减半）、v8p1 1.674→1.311s、v8p2 5.208→4.888s。
- 12源门禁剩余：12-lane/双组并行求解、fresh null/stencil setup压缩（E4未缓存
  null~16.3s）及 post/mat/restrict/pre 进一步压缩；保持 `PYQSW_MG_FINE64=1`、
  `PYQSW_V8_FUSE` 关闭。

## 2026-12-26 02:58-03:05 — v8 MG transfer 与 coarse A/B

- v8 批量 restrict/prolong（qsw_mg_transfer_v8_slave，8 RHS lane 共享 scalar
  null，消除 host unpack/pack 与16 scalar spawn）：4-rank Job11950420 相对旧
  参考 reldiff3.455e-10；L8 Job11950703逐位一致（回退scalar路径）；48CG B8
  Job11950515 solve22.137s/per_src2.767s/total34.912s；profile txr0.285/
  txc1.859/prolong+add0.140/post12.128/mat3.874/pre1.556/ortho1.049s。
- coarse 迭代 A/B：MG_COARSE_MAX_ITER=4（Job11950755）coarse1.859→0.949s
  但outer62→68、solve22.137→22.928s；保持8。
- fresh null：nv1 1.56s但outer80未收敛；nv2 7.73s/stencil0.76s outer70-71；
  nv3 tol0.1 5.64s outer70-71；保持nv3 tol1e-2。

## 2026-12-26 03:25 — 转换卸载从核与 coarse A/B

- host转置卸载到 qsw_v8_conv_slave（mode0/1 c128，后续2/3 c64）：L8 Job11951881
  通过maxdiff8.601e-8；48CG B8 Job11951941 solve19.365s/per_src2.421s/
  total33.338s；pre0.232/mat2.769(含unpack)/post11.900/coarse1.846/restrict0.288/
  prolong0.138/ortho1.049s；v8dot1.020/v8mr1.316/v8vec0.080s。
- coarse rho融合（rs/rt并入ts/tt allreduce）：txc1.859→1.854s，说明全局
  allgather复制是主耗时；保留融合无退化。
- host分块转置单独仅省0.53s（MPE约1GB/s带宽受限）。

## 2026-12-26 03:33 — v8 批量 null builder fresh 对照

- L8 Job11952229通过(maxdiff8.606e-8)；48CG fresh scalar Job11952314:
  null16.168s/stencil0.761s/solve19.260s/per2.407s/total49.500s；v8 null
  Job11952454: null11.955s(-26.1%)/stencil0.762s/迭代完全一致/
  true_rel2.850e-9..5.057e-9/solve19.387s/per2.423s/total46.021s
  （含检查与保存；不含≈39.5s）。
- batch4 对照 Job11952570：solve16.016s/per4.004s；12源8+4估算solve≈35.4s
  （2.95s/源达per-source门禁），但全协议total≈54.7s仍高于47.492s，需
  coarse邻居交换/null代数rnorm/v8p2与time-face流量压缩。

## 2026-12-26 03:45-03:55 — coarse交换/流式matvec、half-z、nu_pre=1

- coarse_nb_exchange Job11952959 迭代/残差逐位一致；coarse1.846→1.342s，
  solve19.022s/per2.378s。
- coarse_rep_matvec_c64 系数流式 Job11953553 txc1.336→1.222s，
  solve18.864s/per2.358s（逐位一致）。
- half-z own-source复用+ldm_ext Job11953232 逐位一致，v8p2 4.893→4.815s，
  solve19.026s。
- nu_pre=1 最佳 Job11953643：outer全59，solve18.382s/per2.298s/total31.588s
  （含检查；不含≈25.1s）。nu_pre=2 Job11953723 outer57但solve18.469s略慢，
  保持nu_pre=1。
- 最终验证：4-rank Job11953806 reldiff3.455e-10；L8 Job11953841
  maxdiff8.606e-8。

## 2026-12-26 04:35 — L24 12源门禁达标（Job11955629）

- time-face 棋盘子集（Z偶,Gt>1）：4-rank Gt=2 Job11955123 reldiff3.455e-10
  指纹一致；48CG Job11955185 逐位一致，batch8 solve18.656s（v8p1 -0.448、
  v8mpi -0.517），batch4 Job11955271 solve16.324s。
- 调参：nu_pre=1/nu_post=28最优（Job11954272缓存17.572s/45outer）；fresh
  null nv_tol=0.1 4.589s；E8 Job11954668 outer40-41但coarse3.247s，总生产式
  略差于E4。
- **门禁 Job11955629**（fresh,无缓存保存,MG_BATCH_SIZES=8,4,E4/block4/nv3/
  tol0.1,pre1/post28,48CG）：null4.337s、stencil0.778s、12/12收敛，
  true_rel1.493e-9..4.960e-9，solve_total34.667s，per_src2.889s≤3.231s；
  校验单独10.145s，raw total56.577s；prod_total_s46.433s≤47.492s（余量1.06s）。
  Job11955445带保存确认（去保存≈47.13s）。
- L24两门禁均达标，可解除L32/L48冻结。

## 2026-12-26 04:45 — 门禁后 restart=20 调参

- MG_RESTART=20 + tol0.1缓存 + nu_pre=1/nu_post=28：batch8 Job11956154 its全48、
  solve18.099s/per2.262s；batch4 Job11956237 solve15.598s；12源估算solve33.697s/
  per2.808s、fresh全协议≈45.46s（余量~2.0s）。stab2后无源码改动；下一步准备
  L32/L48生产与跨节点验证。

## 2026-12-26 04:50 — L32 64核组门禁后实测（Job11956595）

- grid(8,1,1,8) 64 ranks/16节点×4 rank，local(4,32,32,8)；E4/block4/nv3/
  tol0.1, pre1/post28/restart20, 两阶段8+4, 无缓存保存。12/12收敛
  （its66/69，true_rel1.359e-9..5.241e-9）；solve_total76.860s，per_source
  6.405s，check12.144s，prod_total96.594s，raw108.734s。setup load5.168/
  Stout1.821/Clover1.214/null7.808/stencil1.216s。对照AC9R L32 mixed
  batch4（solve77.501s/per6.458s/total88.033s）：solve/per-source略优但
  使用64核组/16节点且MG setup使prod total高8.56s；B7单节点6核组与B6 L48
  大Ht Clover make仍待办。

## 2026-12-26 05:00 — coarse 邻居交换泛化

- `coarse_nb_exchange` 由缓存 `nb_off[vol*33]` 推导任意局部coarse维度的对端
  rank集合；4-rank grid(2,1,1,2) local coarse Xc=2,Tc=2 Job11957161
  reldiff3.455e-10完全一致；L24缓存 Job11957235逐位一致(its48,solve18.133s)。
  L48 grid(6,1,1,12) 72CG结构支持就绪（v8 transfer 98KB满足LDM；batch8
  restart20约5.1GB/rank需share_size≥12000）；因算力额度本轮未提交。

> 2026-12-26 05:05 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> （613→680行）新增 `mr_torch`，对齐上游 `pyqcu.torch.solver.mr` 最小残差
> 平滑/迭代（p=A^dag r, Ap=A p, alpha=omega*<p,p>/<Ap,Ap>；支持x0/matvec_dag/
> omega/if_rtol/history；非Hermitian需显式dagger）。本地torch良态复算子
> 冒烟测试真残差相对8.79e-13。仍缺分布式/multi-rank上下文、multigrid/Strict
> 工具、混合/块Krylov/GMRES/CA-GCR/CACG/two-stage/Lanczos/multishift/eigen、
> matul/einsum/tuning辅助。

> 2026-12-26 05:10 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> （680→806行）新增 `fgmres_torch`，对齐上游 `pyqcu.torch.solver.fgmres`
> （右预条件 flexible GMRES(m)、复数Givens旋转、restart、x0/precond/if_rtol/
> history/stats；本地torch 32维复算子无预条件真残差7.42e-12/预条件5.92e-12；
> 新增 test_fgmres_torch_reference）。

> 2026-12-26 05:15 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> （806→967行）新增 `cacg_torch`（s-step/MGS CA-CG，c128 Gram求解+真残差可靠更新）
> 与 `multishift_cg_torch`/`multishift_cg_true_residuals_torch`（Jegerlehner
> 多shift CG），对齐上游 pyqcu.torch.solver.{cacg,multishift_cg}。本地torch
> 32维HPD算子CACG rel3.13e-15；multishift真残差相对2.45e-11/6.99e-11/7.86e-11；
> 新增 test_cacg_and_multishift_torch_reference（40 tests）。

> 2026-12-26 05:20 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `bistabcg_torch`/`bistabcg_history_torch`/`solve_two_stage_torch`，对齐
> 上游 pyqcu.torch.solver.{bistabcg,bistabcg_history,solve_two_stage}（通用
> 非Hermitian BiCGStab、零初值残差历史、c64预解+升温c128修正two-stage与
> build_operator工厂/report字段）。本地torch冒烟：BiCGStab rel2.29e-12、
> history len13 rel8.05e-10、two-stage final rel8.78e-11；新增
> test_bistabcg_and_two_stage_torch_reference（41 tests）。


> 2026-12-26 05:25 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `tr_lanczos_torch`，对齐上游 `pyqcu.torch.solver.tr_lanczos`
> （thick-restart Hermitian Lanczos、完全再正交化、Wu-Simon arrowhead 重启、
> 估计/真残差双门限、可选 `atol` 零模下界与 breakdown 随机方向注入）。本地
> torch 冒烟：24维Hermitian算子最低3本征值与 `eigvalsh` 差3.7e-15、真残差
> ≤1.0e-10；周期4³ Laplacian 在 `atol=1e-8` 下零模1.3e-15、第一激发态2.0、
> 残差≤5.4e-15；新增 `test_tr_lanczos_torch_reference`（42 tests）。


> 2026-12-26 05:30 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `ca_gcr_torch`，对齐上游 `pyqcu.torch.solver.ca_gcr`（通信避免块
> GCR+右预条件、幂基、两次 MGS 保持变预条件不变量、复数 Gram 求解及降秩
> 重试、每块真残差验证、breakdown/发散 fail-closed 统计）。本地 torch 冒烟：
> 24维复算子 block_dim=4 近似预条件，真残差相对 9.44e-13，6块/24计数方向；
> 新增 `test_ca_gcr_torch_reference`（43 tests）。


> 2026-12-26 05:35 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `DEFAULT_MIXED_CHUNK = 70` 与 `mixed_bistabcg_torch`，对齐上游
> `pyqcu.torch.solver.mixed_bistabcg`（低精度 sloppy BiCGStab 分块递推 +
> 高精度解累积、真残差刷新、低精度地板/停滞时切换高精度求解、breakdown
> 回退高精度、report 字段一致）。本地 torch 冒烟：24维复算子 chunk=8、c64
> sloppy+c128 high，独立真残差相对 1.41e-11，12次迭代/2次刷新；新增
> `test_mixed_bistabcg_torch_reference`（44 tests）。


> 2026-12-26 05:40 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增本地 `block_vdot_torch` 与 `block_bicgstab_torch`，对齐上游
> `pyqcu.torch.solver.block_bicgstab`（块Krylov `[a,a]` 系数与保守diagonal
> 变体、SVD降秩小系统求解、真残差确认的收敛锁定、残差替换、trace返回）。
> 初始已收敛（零RHS）时活跃系数状态按初始active维分配，避免批次维形状错配。
> 本地torch冒烟：4 RHS 24维HPD算子，block变体41-43块迭代真残差相对
> ≤9.8e-11，diagonal变体13迭代≤4.7e-11；零RHS锁定验证通过；新增
> `test_block_bicgstab_torch_reference`（45 tests）。


> 2026-12-26 05:45 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增本地归约辅助 `batch_vdot_torch`/`batch_norm2_torch`、逐RHS独立
> `_batched_bicgstab_torch` 与 `mixed_bistabcg_batch_torch`，对齐上游
> `pyqcu.torch.solver.mixed_bistabcg_batch`（活跃块 matvec_batch、分块 sloppy
> 递推、逐列锁定/handover/高精度回退、report 字段）。修正初始已收敛列的
> `stop_reasons[i]="zero_or_initial"` 索引，并稳健拒绝不可调用 matvec_batch。
> 本地torch冒烟：4 RHS 24维复算子12迭代/1次刷新/1次高精度回退，独立真残差
> 相对≤7.9e-11；零RHS列0迭代且原因zero_or_initial；新增
> `test_mixed_bistabcg_batch_torch_reference`（46 tests）。


> 2026-12-26 05:50 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增MG工具参考 `local_orthogonalize_torch`（块局部CGS2，10维blocked布局）、
> `restrict_torch`/`prolong_torch`、`restrict_batch_torch`/`prolong_batch_torch`、
> `block_norm_many_torch` 及duck-typed `MixedPrecisionVCycle_torch`/
> `LegacyCyclePreconditioner_torch`，对齐上游mixed-MG类。本地torch冒烟：
> 块正交误差2.2e-16；c64 restrict/prolong 对直接einsum误差≤9.3e-8/4.8e-8；
> 批量与单源完全一致；混合V-cycle返回c128修正且恒等算子误差0；
> LegacyCyclePreconditioner参数与状态重置契约验证通过；新增
> `test_mg_tools_and_mixed_vcycle_torch_reference`（47 tests）。


> 2026-12-26 05:55 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `laplacian_eigenpairs_torch` 及 plain-Lanczos 辅助，对齐上游
> `pyqcu.torch.solver.laplacian_eigenpairs` 的单rank reference 后端（lowest/
> highest及别名、边界相位、默认 `atol=1e-8`、幂迭代deflation sigma、显式
> 多重度deflation、Gram-Schmidt再正交、真残差/正交误差info与CamelCase别名；
> LI/SI退化选择器拒绝）。本地torch冒烟：周期4³色Laplacian最低4对
> `[0,0,0,2]`（零模多重度3）收敛，真残差≤5.6e-15、正交误差3.8e-15；最高
> 12.0；plain Lanczos 0.0；x反周期最低0.5857864376269精确；
> `test_laplacian_eigenpairs_torch_reference`（48 tests）。


> 2026-12-26 06:00 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `Eexyzt_exyzt2Exyzt_torch`（dtype检查的格点局域收缩）与单rank
> `wuppertal_smear_torch`，对齐上游 Wuppertal 高斯涂抹约定（空间3D、
> sigma=rho²/(4*nstep)、反向U† roll；`support_parallel`为API兼容接受但
> 单rank不做MPI halo）。本地torch冒烟：收缩与einsum精确一致且dtype不匹配
> 抛TypeError；U=I常量场5步保持误差7.8e-15；非均匀相位规范与显式逐步参考
> 差0；形状断言验证；`test_wuppertal_and_onsite_einsum_torch_reference`
> （49 tests）。


> 2026-12-26 06:05 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增本地标量 linalg 参考 `vdot_torch`、`vdot_many_torch`、`norm_torch`、
> `norm_many_torch`、常量 `PAIRS`/`SIGN` 及33点粗算子 `apply_stencil_torch`
> （单源与批量周期roll路径）。本地torch冒烟：vdot/norm与torch直接一致；
> 33点stencil单源与直接einsum参考误差0，批量与单源差2.9e-6；新增
> `test_linalg_and_stencil_torch_reference`（50 tests）。


> 2026-12-26 06:10 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `build_stencil_torch` 与切片式 `_probe_point_fast_torch`，对齐上游
> 33张量 Galerkin stencil 构建器（`sit`、`hop_nn`、`hop_diag`；Legacy
> 半分裂约定要求粗网格各维≥2）。本地torch冒烟（2色、粗2⁴、细4⁴）：
> stencil算子作用与 `restrict(matvec(prolong(x)))` 相对误差4.9e-16；
> extent=1拒绝验证通过；新增 `test_build_stencil_torch_reference`（51 tests）。


> 2026-12-26 06:15 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `give_null_vecs_torch`，对齐上游逐列近零空间构造（相对BiCGStab截断
> 求解 `v <- v - A^{-1} A v`、可选 ortho_r/ortho_null_vecs 逐列Gram-Schmidt、
> 归一化与verbose Gram/||Av/v||诊断；模板只提供shape/dtype）。本地torch冒烟：
> 2列c64场输出有限且归一位，Gram对角1.0、非对角≤5.6e-9；自定义BiCGStab
> 回调每列调用一次且tol透传；新增 `test_give_null_vecs_torch_reference`
> （52 tests）。


> 2026-12-26 06:20 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `_gell_mann_torch`、`generate_gauge_field_torch`（私有generator可复现
> SU(3) 链接 exp(i*sigma*H)）与 `check_su3_torch`（幺正/行列式/余子式检查），
> 对齐上游 `pyqcu.lattice` 辅助。本地torch冒烟：Gell-Mann 厄米/无迹误差≤1e-12；
> c64/c128 种子均通过 check_su3_torch（tol 1e-4/1e-10）；同种子逐位可复现，
> 不同种子差0.59；扰动链接被拒绝；新增
> `test_gauge_field_generator_torch_reference`（53 tests）。


> 2026-12-26 06:25 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增源生成器 `point_source_torch`、`wall_source_torch`、`volume_source_torch`、
> `z2_source_torch`、`momentum_source_torch` 与统一入口 `fermion_source_torch`，
> 对齐上游 `pyqcu.lattice` 源语义（spin/color选择、Z2可复现seed、平面波相位）。
> 本地torch冒烟：point/wall/volume范数精确；Z2值±1且虚部0、同seed逐位重复；
> momentum相位与cos/sin差≤1e-12；所有dispatch类型与直接调用一致；新增
> `test_lattice_sources_torch_reference`（54 tests）。


> 2026-12-26 06:30 B6 容量复核：L48 单节点 grid(3,1,1,2)、local dims
> (16,48,48,48) 时 Hte=25/Htl=24。按当前运行安全最大 LDM pool 225024 B，
> Clover make 需 133248 B（333*25*16 对齐）+ direct_out 的 Aout 55296 B =
> 188544 B ≤ 225024 B（c64 94272 B），满足现有 `direct_ok` 条件，可完全避开
> 此前约2.59GB/rank 的 `clover_ext` 分配。B6 现仅需在算力配额允许时提交 SW
> 单节点6核组作业验证；B7 非均匀 local dims 仍需代码实现。


> 2026-12-26 06:35 torch-qsw 同步更正：`_gell_mann_torch` 改为先在 complex64
> 构造8个Gell-Mann常量（含 float32 舍入的 λ8 元素）再转换目标 dtype，与上游
> `pyqcu.lattice.gell_mann` 在 c64/c128 规范场生成上完全一致；厄米/无迹误差
> 仍为0，54 tests通过。


> 2026-12-26 06:45 B6 验证通过（Job11959654）：L48单节点6核组
> grid(3,1,1,2)、local(16,48,48,48)、c128、真实L48x96 LIME。6 rank全部完成
> Stout与双parity `applyCloversQsw` direct_out（无OOM）：load 116.6–119.0s、
> Stout 23.9–26.4s、parity0 20.43–20.46s、parity1 20.25–20.44s，抽样
> M*M^-1-I最大误差parity0 5.55e-16–7.77e-16、parity1 4.44e-16–6.66e-16，
> finite=True，总耗时249.8–250.0s。B6关闭；L48单节点完整MG/生产solve待配额
> 允许时安排，B7非均匀local dims仍需代码实现。


> 2026-12-26 06:55 torch-qsw 同步矩阵增量：`make_clover` 现在接受上游可选
> 默认值与参数顺序（`kappa=0.1`、`u_0=1.0`、`support_parallel=False`、
> `verbose=False`、`csw=1.0`）；`add_I`/`cut_I`/`inverse`/`give_clover` 接受
> `verbose`；新增 `give_clover_ee_torch`/`give_clover_oo_torch` 与
> `stout_smear_full_torch`（上游全规范场 Stout 位置参数签名，单rank接受
> `support_parallel` 以保持 API 兼容）。本地冒烟覆盖默认值、逆往返、宇称收缩
> 与全 Stout 等价（55 tests）。


> 2026-12-26 07:00 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `build_stencil_mt_torch`，作为上游 `build_stencil_mt` 的单rank顺序参考
> （接受算子列表或callable，委托切片probe构建器；`nthreads/fast/batch` 兼容
> 接受）。本地冒烟验证与 `build_stencil_torch` 逐位一致（55 tests）。


> 2026-12-26 07:15 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `_bistabcg_batch_torch` 与 `give_null_vecs_mt_torch`，对齐上游
> `give_null_vecs_mt` 逆迭代近零空间构造（逐列种子generator、相对容差
> BiCGStab、breakdown重采样/随机回退、可选分块 `batch_matvec` 路径）。本地
> torch冒烟：顺序与批量(chunk=1) c64场均shape [2,2,2,2,2,2]、有限且列范数1.0；
> 新增 `test_give_null_vecs_mt_torch_reference`（56 tests）。


> 2026-12-26 07:20 torch-qsw 同步矩阵增量：新增 `gamma_torch`、`gamma5_torch`、
> `gamma_gamma_torch`，暴露上游 `pyqcu.lattice` gamma 常量（[4,4,4]、[4,4]、
> [6,4,4]，xy/xz/xt/yz/yt/zt顺序）。本地冒烟验证 gamma5²=I、厄米及六个
> gamma_gamma 乘积；57 tests。


> 2026-12-26 07:30 torch-qsw 同步矩阵增量：`pyqsw/qsw/torch_backend.py`
> 新增 `normalize_boundary_phase_torch`、`give_wilson_torch`、
> `give_wilson_eo_torch`、`give_wilson_oe_torch`，对齐上游
> `pyqcu.torch.dslash` Wilson hopping API（全格点 with_I/hopping、
> 紧凑奇偶 eo/oe hopping、kappa/u_0 因子、boundary_phase 与 t_boundary
> 一致性检查）。本地冒烟验证周期与反周期t相位下eo/oe与全格点投影逐位一致
> （max diff 0.0）及with_I/hopping关系；58 tests。


> 2026-12-26 07:40 torch-qsw 同步矩阵增量：新增 `give_hopping_plus_torch` 与
> `give_hopping_minus_torch` 构造方向Wilson hopping矩阵 `[12,12,X,Y,Z,T]`
> （kappa/u_0因子、gamma投影、边界相位、可选U_head面halo）。本地冒烟：四方向
> 矩阵与roll自旋子收缩求和与 `give_wilson_torch(with_I=False)` 周期/反周期
> 相位差≤2.4e-7；U_head面与周期roll逐位一致；59 tests。


> 2026-12-26 07:50 torch-qsw 同步矩阵增量：新增 `give_wilson_plus_torch`、
> `give_wilson_minus_torch` 与 `_eo_mask_torch`，对扁平 `[12,X,Y,Z,T]` 自旋子
> 应用方向hopping矩阵（周期roll、可选 `src_tail`/`src_head` 面替换、空间宇称
> mask，对齐上游 `give_wilson_plus/minus`）。本地冒烟：四方向求和等于完整
> Wilson hopping（最大差2.4e-7），面halo替换与周期roll逐位一致，宇称mask与
> 显式参考一致；59 tests。


> 2026-12-26 08:00 torch-qsw 同步矩阵增量：`SittingTorch` 实现上游
> `dslash.sitting` 在位块（`I + Clover`，完整与批量 matvec；纯Wilson恒等；
> `support_parity` 的 `M_e/M_o` 及其逆；`parity_only` 释放）。本地冒烟验证
> matvec/batch对显式12x12收缩一致、宇称扇区形状与逆残差≤3.6e-7；
> 60 tests。


> 2026-12-26 08:15 torch-qsw 同步矩阵增量：新增 `oooxyzt2poooxyzt_torch`、
> `poooxyzt2oooxyzt_torch`（及 `_parity_even_mask_torch`）实现标准宇称/t半轴
> 布局拆分/恢复，支持可选校验过的 `out=` 缓冲。本地冒烟验证精确往返、缓冲复用、
> 宇称掩码内容与奇数时间/形状报错；61 tests。


> 2026-12-26 08:30 torch-qsw 同步矩阵增量：`HoppingTorch` 实现上游
> `dslash.hopping` 单rank参考，含方向 `M_plus_list`/`M_minus_list`、可选宇称
> 扇区 `M_e/M_o_*_list`、`matvec`、融合 `matvec_batch`、经全格点展开/抽取的
> 紧凑 `matvec_eo`/`matvec_oe` 及 `parity_only`释放。本地冒烟验证完整matvec
> 对Wilson hopping差2.4e-7、batch对单源差2.7e-7、宇称扇区形状与parity_only
> 报错；62 tests。


> 2026-12-26 08:45 torch-qsw 同步矩阵增量：`OperatorTorch` 实现上游
> `dslash.operator` 单rank细格点参考（规范/扁平 `matvec`、`matvec_batch`、
> 紧凑 `eo/oe/ee/oo` 与逆块、Schur `matvec_parity`/`give_b_parity`/`give_x_e`/
> `matvec_all` 及fermion布局包装；粗Galerkin/parity_only路径抛
> NotImplementedError）。本地冒烟验证规范/扁平一致、宇称块求和等于完整
> matvec（差0）、Schur重建与batch一致≤5e-7；63 tests。


> 2026-12-26 09:00 torch-qsw 覆盖快照：`pyqsw/qsw/torch_backend.py`
> （约4205行，本地63 tests）已覆盖上游求解器导出 MR/FGMRES/CACG/multishift/
> 通用+块+批量混合BiCGStab/two-stage/TR-Lanczos/CA-GCR/laplacian_eigenpairs与
> 混合MG预条件；工具层归约/传递/stencil/近零空间构建器、宇称布局辅助、gamma
> 与源/规范场工具；以及dslash Wilson/Clover辅助与 HoppingTorch/SittingTorch/
> OperatorTorch 单rank类。剩余缺口：分布式MPI
> roll上下文、Legacy MG层级与MG驱动、tilelang matul与tuning/session工具；strict-MG已弃用/N/A。


> 2026-12-26 09:30 torch-qsw 同步矩阵增量：新增本地镜像模型
> `ResidualScope`/`LatticeGeometry`/`BackendCapabilities` 与
> `TorchLinearOperator` 适配器（full/Schur/parity模式、apply、经gamma5的
> apply_adjoint、diagonal、apply_normal、capability_report；apply_matpc拒绝）。
> 本地冒烟验证full apply、gamma5伴随定义、对角恒等/Clover形状、Schur紧凑与
> 规范布局apply、几何/scope与能力字段；64 tests。


> 2026-12-26 09:45 torch-qsw 同步矩阵增量：新增HDF5辅助
> `save_tensor_h5_torch`/`load_tensor_h5_torch`、
> `HierarchicalTensorTorch`/`HierarchicalCacheTorch` 及
> `offload_to_ram_torch`/`offload_to_disk_torch`/`reload_to_vram_torch`
> （三层VRAM/RAM/磁盘缓存，CPU安全VRAM检查）。本地冒烟验证HDF5往返、
> VRAM→RAM/DISK→VRAM层级切换、缓存状态与重载一致；65 tests。


> 2026-12-26 10:00 torch-qsw 同步矩阵增量：新增 strict Galerkin 辅助
> `apply_strict_links_torch`、`strict_galerkin_memory_model_torch`、
> `strict_galerkin_colored_memory_model_torch` 及目标/着色几何辅助，对齐上游
> 公式。本地冒烟验证 apply_strict_links 对显式roll/einsum差0，以及内存模型
> 字段（support points5、canonical blocks5、packed bytes18432、colored calls8）；
> 66 tests。


> 2026-12-26 10:15 torch-qsw 同步矩阵增量：新增 `StrictGalerkinResultTorch`
> dataclass（`coarse_dof`/`X`/`X_inv`、`assets`、`apply_raw`、
> `apply_preconditioned_hopping`、`apply_matpc` 周期棋盘裁剪、`cache_payload`）。
> 本地冒烟验证raw/preconditioned应用与MATPC显式组合、奇数粗shape/raw缺失报错
> 与payload schema；67 tests。


> 2026-12-26 10:30 torch-qsw 同步矩阵增量：`build_strict_galerkin_torch`
> 实现单rank site-batch strict Galerkin probe构建器（X/Y/Yhat打包资产、fine
> support泄漏检查、workspace上限、retain blocks）。本地冒烟（2色粗2⁴/细4⁴）：
> `apply_raw(x)` 与 `restrict(lonv, matvec(prolong(lonv,x)))` 相对误差4.0e-16，
> support leakage 0，MATPC形状与错误路径通过；68 tests。


> 2026-12-26 10:45 torch-qsw 同步矩阵增量：
> `build_strict_galerkin_colored_torch` 实现单rank非重叠着色源probe、列/投影
> 分批、workspace预算选择与offload钩子。本地冒烟验证与site-batch构建器
> blocks/apply_raw逐位一致（2.6e-16），source_colors/calls=8，保留blocks一致及
> 预算/参数错误；69 tests。


> 2026-12-26 11:00 torch-qsw 同步矩阵增量：新增本地求解控制镜像类
> `SolveStatus`/`CGOperator`/`SolverControl`/`BiCGStabControl`/`CGControl`/
> `SolveResult` 与 `TorchBiCGStabDriver`/`TorchCGDriver`（breakdown重启、真残差
> 监控、x0检查、结果诊断字段）。本地冒烟验证BiCGStab/CG收敛、热启动零迭代、
> 能力与类型错误；70 tests。


> 2026-12-26 12:30 torch-qsw 同步矩阵增量：新增 `FGMRESControl` 本地镜像
> API 模型（restart 取值校验 1<=restart<=max_iter）并补充测试；70 tests。


> 2026-12-26 13:15 torch-qsw 同步矩阵增量：新增 `MRHSControl` 本地镜像 API
> 模型（`block_size`/`convergence_policy` joint|per_rhs/
> `parity_preconditioned`/`locks_per_rhs`）及校验测试；70 tests。


> 2026-12-26 13:30 torch-qsw 同步矩阵增量：新增剩余 API 配置镜像
> `CoarsenConfig`、`MRConfig`、`CycleConfig`、`StrictMultigridConfig`、
> `LegacyMultigridConfig`（含校验与上游一致默认工厂）；71 tests。


> 2026-12-26：用户补充——已弃用部分（例如 strict-MG）不再移植到 pyqsw；同步矩阵
> 中 strict-MG 项标 N/A（已弃用）并移出活跃对齐范围。新任务书为
> `logs/v20261226.txt`，未对齐项按 L8/L16 快速迭代计划推进。


> 2026-12-26 新任务书：`logs/v20261226.txt` 将全部未对齐项按 L8/L16 快速迭代
> 对齐流程组织（L8 逐 API 差分 → L16 集成/多 rank → L24 回归 → 配额允许后
> L32/L48 生产验证）。已弃用组件（如 strict-MG）标 N/A 并移出移植/对齐范围；
> 监控器已更新指向新任务书（会话级 100 s Monitor 与独立 OS 守护）。


> 2026-12-26 L8/L16 torch-qsw 上游直接差分首轮：本地 harness
> `data/tmp/align_l8_torch_diff.py` 对 `refer/git-rep/PyQCU` 的 `pyqcu.torch`
> 同输入比对，L8 76/76 PASS（solver/linalg/tools/gamma/规范场/源/dslash类/Stout+
> Wuppertal），L16 9/9 PASS（Laplacian/源/传递/单位规范场Wilson相对差6.2e-8）。
> 尚待直接差分：mixed_bistabcg_batch、give_null_vecs_mt、Krylov驱动、
> TorchLinearOperator适配器、Laplacian eigenpairs、build_stencil_mt；strict-MG
> 已弃用不纳入。


> 2026-12-26 torch-qsw 扩展直接差分：L8 extra 20/20 PASS，覆盖
> mixed_bistabcg_batch、block_norm_many、build_stencil_mt、give_null_vecs_mt
> （顺序+批量）、TorchBiCGStabDriver/TorchCGDriver、TorchLinearOperator
> （full/adjoint/diagonal/schur）与 laplacian_eigenpairs；总计 L8 96/96 +
> L16 9/9 PASS。`_vdot_compat` 对齐上游 `pyqcu.cann.vdot` 复数显式求和语义；
> 本地 71 tests 通过。


> 2026-12-26 SW L8 对齐（A1 首轮）：Job11975654 单 rank L8 8^3×16 普通 Clover
> BiCGStab multi-RHS B=4，rhs_tile=1/2 与逐源单解 maxdiff=0：c128 its
> [10,9,10,9]、max true_rel 3.085e-9；c64 its [8,7,7,7]、max true_rel
> 2.116e-7；finite。L16/多 rank/混合精度组合待续。torch-qsw OperatorTorch
> parity 方法与 TorchLinearOperator geometry/capability 字段也与上游一致。


> 2026-12-26 SW L8 混合精度对齐（A1）：Job11976037 单 rank L8 8^3×16，plain c128
> Clover BiCGStab its=9/58.9ms/true_rel 3.728e-9；`PYQSW_CLOVER_MIXED=1` its=11/
> 119.2ms（小体积cast/cache开销），true_rel 1.228e-10，与plain解maxdiff 5.385e-8/
> reldiff 4.857e-9，finite=True。L16 多rank/混合多配置待续。


> 2026-12-26 SW L16 A1 单 rank（Job11976258）：L16 16^3×32 普通 Clover BiCGStab
> multi-RHS B=2，rhs_tile=1/2 与逐源单解 maxdiff=0：c128 its [10,10]、
> max true_rel 4.041e-9、1.53s；c64 its [7,7]、2.809e-7、0.806s；finite。
> L16 多 rank 与 mixed 多配置待续。


> 2026-12-26 SW L16 A1 多 rank：Job11976544（2-rank grid(2,1,1,1)，local
> (8,16,16,32)）与 Job11976640（4-rank grid(2,1,2,1)，local (8,16,8,32)），
> B=2 c128/c64，rhs_tile=1/2，均与逐源单解全局 maxdiff=0.0：2-rank c128
> its [9,9]/true_rel 5.451e-9/0.79–0.81s，c64 [7,7]/2.736e-7/0.33–0.35s；
> 4-rank c128 [10,10]/2.406e-9/0.81–0.86s，c64 [7,7]/2.801e-7/0.52s；finite。
> mixed 多配置与共享批处理性能待续。


> 2026-12-26 SW L16 时间切分多 RHS（Job11977938）：2-rank grid(1,1,1,2)，
> local(16,16,16,16)，边界相位(1,1,1,-1)，B=2 rhs_tile=1/2 与逐源单解
> maxdiff=0.0：c128 its[9,9]/max_true_rel 7.098e-9/0.87–0.89s；c64 [7,7]/
> 2.787e-7/0.39–0.41s；finite。连同 Job11976544/11976640 覆盖 x切/2D xz切/
> 时间切 2/4 rank Clover multi-RHS 与 Dirac 全局真残差。


> 2026-12-26 SW L16 混合精度（Job11978566）：单 rank L16 16^3×32 plain c128
> its=10/848.8ms/true_rel 2.514e-9；`PYQSW_CLOVER_MIXED=1` its=11/1705.8ms
> （单源下 cast/cache 固定开销主导），true_rel 3.164e-10，与 plain 解
> maxdiff 3.442e-8/reldiff 3.390e-9，finite。L8/L16 mixed 单 rank 已通过，
> 多 rank/多配置待续。


> 2026-12-26 A2 旧 Clover MG 生命周期入口切到真 Legacy-MG：
> `applyCloverMultigridQsw`、`applyCloverMultigridPreconditionerQsw`、
> `GroupSolveQsw`、`MultiRhsQsw` 不再转发 fine Clover BiCGStab。levels=2 使用
> native wide 33 点 MG 引擎（`_MG_LEVEL1_*` 参数、set_ptrs[30..33] compact odd
> 资产）与真实一 V-cycle 预条件；MultiRhs 保持旧 planar `[parity][n_rhs]` 布局
> （c128 mixed 走 fused batch 或逐 RHS wide MG；c64 返回 3）。
> `verifyCloverMultigridQsw` 优先校验 compact odd-Schur 资产（支持 MPI halo），
> 再回落历史 full-time 布局。L8/L16 单 rank 与 2-rank x-split c128/c64 证据
> （Job11981339/11981425/11981489/11981545/11980894/11980982/11981117）：
> 精确 Galerkin rel 9.2e-13–5.6e-7；旧 MG vs direct wide MG diff=0；Dirac 全局
> 真残差 3.3e-16–1.6e-7；vs 独立 Clover BiCGStab rel 3.3e-11–5.1e-7；
> preconditioner vs 独立 Python V-cycle rel 1.7e-16–1.4e-7；Group/MultiRhs 真残差
> 对齐；warm start 0 iter；compact verify=0。回归：上游 legacy contract Job
> 11980705（levels=1/2 verify 2/0、warm 0）与旧 full-time lifecycle Job
> 11981359（verify=0、precond_diff=0、c128/c64 maxdiff 4.7e-15/2.4e-7、mrhs
> ok/3）通过。剩余边界显式 fail-closed：levels>2、不支持 outer mode、mixed
> persistent V-cycle（A5）。


> 2026-12-26 B5 OperatorTorch parity_only / 粗 Galerkin 对齐：
> `OperatorTorch` 将 `parity_only` 传给 HoppingTorch/SittingTorch（构造 compact
> sector 后释放 full stencils），直接实现 compact `matvec_eo`/`matvec_oe`/
> `matvec_ee`/`matvec_oo`/`matvec_ee_inv`/`matvec_oo_inv`/`matvec_parity` 路径，
> 并在提供 fine hopping/sitting 与 null vectors 时物化 blocked 粗 Galerkin 算子
> `P^H D_fine P`（factor-2，Wilson/Clover 均支持）。对上游 torch 参考直接差分：
> 44/44 PASS，c64/c128、periodic/(1,1,1,-1) 边界、单/批、coarse matvec/sitting/
> hopping 块比较 maxdiff=0。HoppingTorch 多 rank MPI halo 仍待补（当前单 rank
> torch 路径）。


> 2026-12-26 A5 mixed fine64/coarse_c64 Legacy-MG 单 rank 完成：
> `legacy_mg_vcycle_odd` 通过 c64 镜像资产缓存（site-major Clover/逆、gauge 镜像与
> time-gauge 缓存）支持 c128 fine/c64 coarse persistent V-cycle；旧 MG 全解/Group/
> MultiRhs 已走 wide MG 拆分路径。L8（Job11982447）：c64 Galerkin rel4.343e-7，
> 旧 MG its2 true_rel1.684e-14 vs direct diff=0，V-cycle 与独立 c128 参考
> rel1.354e-7，Group rel1.684e-14，MultiRhs trel1.687e-14，old-vs-BiCG5.476e-11。
> L16（Job11982492）：Galerkin rel5.830e-7，旧 MG rel1.675e-14，direct diff=0，
> V-cycle ref_rel1.359e-7，Group rel1.675e-14，MultiRhs trel1.680e-14/1.681e-14，
> old-vs-BiCG5.675e-11。剩余：mixed 多 rank/MG 组合及 c64-fine/c128-coarse 反向组合
> （不支持则 fail-closed 记录）。


> 2026-12-26 B4 部分完成（TileLang matmul 面）：`torch_backend` 新增
> `TileLangUnavailable`、`matmul_gpu`/`matmul_cpu`（可选导入 TileLang；本地有
> TileLang 时返回 PrimFunc，缺失时首用抛 `TileLangUnavailable("TileLang is unavailable")`）
> 及 `Eexyzt_exyzt2Exyzt` alias（c64/c128 直接差分 diff=0）。tuning cache/session
> 参考工具待补或按 SW 运行标 N/A。


> 2026-12-26 A7 Laplacian time-split：按上游 3D plan -2 语义标 N/A。上游
> CUDA/DCU `LatticeLaplacian` 物理 `T=1`，仅使用 `_GRID_X_/Y/Z_` 的 x/y/z face
> 通信；时间切分进程网格对 3D 场无 slab 意义。SW 支持 grid[3]=1 单/多 rank，
> grid[3]!=1 显式返回 UNSUPPORTED，不产生未定义静默结果。


> 2026-12-26 A8 tuning/cache/runtime 审计：上游 CUDA 专用 `QcuRuntime/QcuSession`、
> `PYQCU_CUDA_BLOCK_SIZE` tuning 与宿主机 autotune cache 无 SW ABI 对应项，同步矩阵
> 标 N/A 并记录理由；SW 内部 wide-MG/mixed Clover 缓存及 env 开关
> （`PYQSW_CLOVER_MIXED*`、`PYQSW_CLOVER_SIMD`、`PYQSW_MRHS_V8`、
> `PYQSW_NULL_NO_V8`、`PYQSW_MG_FINE64`、`PYQSW_MG_NO_V8`、`PYQSW_V8_FUSE`、
> `PYQSW_V8_DOT`、profiling/contract 标志、`KUPL_REQUIRE_MG_CORRECTION`、
> `PYQCU_MG_MU_POST`）完成默认值/fail-closed 审计，生产/对齐作业显式清空。


> 2026-12-26 B3 部分完成（分布式 roll 上下文）：`torch_backend.py` 移植上游
> `_mpi_roll` 核心（`RollContext`、`activate/deactivate`、`set_local_extents`、
> `distributed_roll`、`global_shape`、`local_coordinate`、`is_distributed`、
> `face_tag`、`roll`）。本地 2-rank 假 communicator 测试四轴 roll 与 `torch.roll`/
> 上游完全一致（diff=0），`face_tag`/`global_shape`/`local_coordinate` 一致，
> 新增单元测试。剩余：HoppingTorch/MG 工具通过上下文接入及 L8/L16 多 rank 与 SW-MPI
> 结果对比。


> 2026-12-26 SW L16 mixed 多 rank（Job11983605）：2-rank grid(2,1,1,1)，
> local(8,16,16,32)，边界相位(1,1,1,-1)，c128 API `PYQSW_CLOVER_MIXED=1`：
> plain its=10/427.577ms/true_rel 2.413e-9；mixed its=11/872.653ms/
> true_rel 5.324e-10，vs plain reldiff 2.967e-9，finite=True；小体积 cast/cache
> 固定开销使 mixed 较慢，性能以 L24 生产为目标。


> 2026-12-26 SW L16 mixed 多 rank 覆盖（Job11983605/11983756/11983820）：
> 2-rank x-split (2,1,1,1) plain its10/427.577ms/true_rel2.413e-9，mixed
> its11/872.653ms/true_rel5.324e-10/reldiff2.967e-9；4-rank xz-split (2,1,2,1)
> plain its9/426.424ms/5.810e-9，mixed its11/721.638ms/2.369e-10/reldiff7.771e-9；
> 2-rank time-split (1,1,1,2) + phase(1,1,1,-1) plain its9/455.718ms/5.549e-9，
> mixed its11/920.883ms/4.202e-10/reldiff7.941e-9；全部 finite=True。小体积 mixed
> cast/cache 开销仍慢于 plain；性能目标为 L24 生产。


> 2026-12-26 A4 tagged builder block4 变体（L8/L16）：L8 Job11983972（fine
> 8^3×8 compact→coarse 2^4，E=4）c128 gram6.661e-15/gal2.278e-15，c64
> gram1.669e-6/gal4.757e-8；L16 Job11984034（fine 16^3×16 compact→coarse 4^4，
> E=4）c128 gram7.772e-15/gal1.354e-12，c64 gram2.623e-6/gal3.524e-7；全部
> rc=0。剩余 coarse extent=1/奇数退化行为与 local/windowed/transition builder
> exact/torch 比对。


> 2026-12-26 A4 tagged builder 退化 extent（Job11984182/11984307）：coarse
> extent=1 在 fine 4^3×4 compact→1^4 E2 支持（rc=0，Galerkin rel1.909e-15）；
> 较大 fine 8^3×8→1^4 因 null-vector LDM 容量 `K*elem > QSW_LDM_POOL_BYTES`
> 返回 status 2 fail-closed；奇数粗化 block3（fine 6^3×6 compact→coarse
> (2,2,2,3) E2）支持（rc=0，Galerkin rel1.281e-15）。local/windowed/transition
> builder 同算子 exact/torch 比对待续。


> 2026-12-26 A4 local/windowed vs tagged 与 transition builder（最终库）：
> Job11984435 同一 4^3×4 compact→coarse (2,2,2,1) E2 算子，local/windowed
> builder vs tagged builder：c64 rel sit7.983e-9/hnn9.328e-9/hdg6.608e-7，
> c128 rel sit6.220e-16/hnn6.305e-16/hdg1.570e-14（status0，finite）；
> Job11984512 随机 parent 33-point 4^4→2^4（e=2,E=2）transition builder
> 对精确 `R A_parent P` Galerkin err4.210e-16（status0，finite）。剩余：
> local/windowed builder 多 rank 局部窗口/退化局部块与去重/内存/性能回归量化。


> 2026-12-26 A2/A6 多 rank Legacy-MG 扩展：L16 4-rank xz-split Job11984648
> （grid(2,1,2,1)，local(8,16,8,32)）Galerkin rel2.915e-11，旧 MG its2
> true_rel2.596e-14 vs direct diff=0，V-cycle ref2.234e-16，Group/MultiRhs
> 2.596e-14，old-vs-BiCG1.127e-10；L16 2-rank time-split Job11984724
> （grid(1,1,1,2)，local(16,16,16,16)）Galerkin2.231e-11，old MG its2
> true_rel2.576e-14 vs direct diff=0，V-cycle ref2.355e-16，old-vs-BiCG
> 7.711e-11；全部 warm0、finite。


> 2026-12-26 A2/A6 L16 4-rank xz-split c64（Job11984838）：grid(2,1,2,1)，
> local(8,16,8,32)，Galerkin rel5.642e-7，旧 MG its1 true_rel1.622e-7 vs
> direct diff=0，V-cycle ref1.229e-7，Group1.622e-7，old-vs-BiCG6.051e-7；
> warm0、finite。


> 2026-12-26 A2/A6 L16 2-rank time-split c64（Job11985055）：grid(1,1,1,2)，
> local(16,16,16,16)，Galerkin rel5.950e-7，旧 MG its1 true_rel1.620e-7 vs
> direct diff=0，V-cycle ref1.310e-7，Group1.620e-7，old-vs-BiCG5.154e-7；
> warm0、finite。


> 2026-12-26 B3/B5 torch 分布式 Hopping/Operator 接入 roll 上下文：
> `give_hopping_minus_torch`、`give_wilson_plus/minus_torch` 与
> `HoppingTorch.matvec_batch` 已改用分布式 roll 上下文（无上下文回落 torch.roll）。
> 伪 2-rank communicator 线程测试中 full-field `HoppingTorch`/`OperatorTorch`
> matvec 与全局单 rank 算子 diff=0（c128；新增单元测试
> `test_distributed_hopping_operator_fake_mpi`；本地 75 tests）；上游直接差分保持
> L8 96/96 + L16 9/9。剩余：build_stencil 等接入、compact parity 多 rank 与真实
> MPI/SW-MPI 对比。


> 2026-12-26 SW L8 2-rank mixed Clover BiCGStab（Job11985409）：grid(2,1,1,1)，
> local(4,8,8,16)，phase(1,1,1,-1)：plain c128 its9/39.535ms/true_rel2.968e-9；
> mixed its11/68.519ms/true_rel3.151e-10，reldiff4.244e-9，finite=True。


> 2026-12-26 SW L8 4-rank xz-split mixed Clover BiCGStab（Job11985526）：
> grid(2,1,2,1)，local(4,8,4,16)，c128 API `PYQSW_CLOVER_MIXED=1`：plain its9/
> 48.667ms/true_rel4.127e-9；mixed its11/71.539ms/true_rel2.237e-10，
> reldiff5.950e-9，finite=True。


> 2026-12-26 SW L8 2-rank time-split mixed Clover BiCGStab（Job11985700）：
> grid(1,1,1,2)，local(8,8,8,8)，phase(1,1,1,-1)：plain its9/39.377ms/
> true_rel2.688e-9；mixed its11/68.765ms/true_rel3.416e-10，reldiff3.556e-9，
> finite=True。

> 2026-12-26 A4 local/windowed builder 与 tagged builder 2-rank x-split（最终库，
> Job11985812）：grid(2,1,1,1)，fine compact 4×4×4×2→coarse (2,2,2,1)，每 rank
> local compact (2,4,4,2)/local coarse (1,2,2,1)：local/windowed builder 与
> tagged builder 一致，c64 rel sit1.129e-8/hnn1.319e-8/hdg9.345e-7
> （max 1.788e-6/1.788e-6/8.172e-7），c128 rel sit8.796e-16/hnn8.917e-16/
> hdg2.221e-14（max 1.990e-13/1.990e-13/3.147e-14）；两 rank status0、finite。
> 剩余：退化局部块（局部 extent=1/奇数）与去重/内存/性能回归量化。


> 2026-12-26 B3/B5 torch compact parity 多 rank（伪 2-rank MPI）：
> 新增 `wrap_slice_is_global_torch` 对齐上游 `wrap_slice_is_global` 语义；
> `give_hopping_plus/minus_torch` 与 `wilson_hopping_full` 仅在拥有全局边界的
> rank 施加 boundary phase 符号（修复 x/t-split antiperiodic 在内部 rank 边界
> 误翻符号；修复前 t-split 差最高 0.44，修复后 0.0）。新增
> `test_distributed_compact_parity_operator_fake_mpi` 覆盖 x-split grid(2,1,1,1)
> phase(-1,1,1,-1)+parity_only=True 与 t-split grid(1,1,1,2) phase(1,1,1,-1)：
> OperatorTorch full/eo/oe/ee/oo/matvec_parity/give_b_parity/give_x_e 与全局
> 单 rank maxdiff=0（c128）；本地 76 tests；上游直接差分 L8 96/96 + L16 9/9
> 全部 PASS。剩余：真实 MPI/SW-MPI 实机对比与 build_stencil 等接入。


> 2026-12-26 B5 真实 SWPyTorch 2-MPE compact parity（Job12008580）：
> 两个独立 MPE 进程（RMS_RANK/SJOB_STASK_NUM + 文件 Sendrecv/Allreduce/
> Barrier 通信器）下，`OperatorTorch` 分布式 compact parity（x-split
> grid(2,1,1,1) local(2,2,2,4) phase(-1,1,1,-1)+parity_only=True；t-split
> grid(1,1,1,2) local(4,2,2,2) phase(1,1,1,-1)）的 full/eo/oe/ee/oo/
> matvec_parity/give_b_parity/give_x_e 拼接结果与全局单 rank 参考
> maxdiff=0/rel=0，finite；两 case 全 PASS；complex64 4×2×2×4，torch
> 导入14.79s。剩余：build_stencil 等接入与更大规模真实进程对比。


> 2026-12-26 B6 torch-qsw 上游直接差分测试套件入库：
> `pyqsw/testing/torch_upstream_diff.py`（动态仓库根路径定位上游）与
> `pyqsw/testing/test_qsw.py` 新增 `test_torch_upstream_direct_diff_harness`，
> 在 unittest 中运行对 `refer/git-rep/PyQCU/pyqcu.torch` 的 L8 基础76+
> 扩展20 与 L16 9 项同输入差分（子库缺失时跳过）。最新：本地 83 tests
> PASS（1 skipped）；L8 76/76 + 扩展20/20 + L16 9/9 PASS。剩余 B6：每个
> 新移植函数继续追加同输入差分并在同步矩阵记录逐项证据。


> 2026-12-26 A6 多 rank Legacy-MG 反周期相位组合（Jobs12010478/12010554）：
> L16 2-rank x-split grid(2,1,1,1) local(8,16,16,32) phase(-1,1,1,-1)：
> setup null3.004/3.008s、stencil1.787/1.789s、Galerkin5.092642e-7、
> MG solve its2 rel3.452335e-14 s1.187 finite、V-cycle st0 s0.240
> norm5.529e2 finite；4-rank xz-split grid(2,1,2,1) local(8,16,8,32)
> phase(-1,1,-1,-1)：null1.892–1.896s、stencil2.339s、Galerkin5.404230e-7、
> solve its2 rel3.496567e-14 s1.180 finite、V-cycle st0 s0.389 norm3.915e2
> finite；与既有 phase(1,1,1,-1)/time-split 一致；剩余 A6 非均匀 fused
> allgatherv。


> 2026-12-26 B2 范围澄清：上游 `pyqcu.torch.tools._multigrid` 的
> `BatchedLocalSchur`、`BatchedLocalWilsonClover`、`build_stencil_local` 属
> 已弃用 local windowed strict builder（B2 N/A deprecated），不移植/不对齐；
> B3/B5 剩余“build_stencil rollout”仅指已移植 `build_stencil`/
> `build_stencil_mt` 工具的实机多进程对比，不包含该弃用本地严格构建器。
> 实验性本地移植已回退未提交（工作树干净；本地 83 tests）。


> 2026-12-26 A1 plain multi-RHS 复用 compact Clover 逆打包缓存
> （Jobs12011625/12011728）：generic multi-RHS 循环对同一对 Clover 逆
> 原先每 RHS 重复 `pack_clover_blockdiag`（L16 c128 每次数百 MB 主机
> 扫描/拷贝）。新增 per-call `QswPlainPackCache` 仅在同步 multi-RHS
> 循环激活：首 RHS 打包后后续复用 compact 指针（block-diag 不满足保持
> dense 回退），单源 API 不缓存，循环结束释放；Jobs12012163/12012209 进一步
> 复用单源 9-vec 求解工作区（避免每 RHS malloc/mmap/页故障；单源/mixed 路径
> 不变）。当前生产库 1520252 B sha256 b16ccc4f…b813ff：L8 B=4 c128
> tile1/2 solve-only1.117/1.131（前0.968/0.973）、c64 1.154/1.152
> （前1.018/1.014），all-in2.290–2.803；L16 c128 tile1/2
> multi2064.867/2058.112ms vs 单源 solve_total2784.619/2781.626ms，
> solve-only1.349/1.352（前0.988/0.988；仅打包缓存 Jobs12011625/12011728
> 为1.219/1.223，库9070ba2d…caaa），all-in2.666/2.637；
> its[9,9,10,9]/[8,7,7,7]、max_true_rel 不变、maxdiff0.0、finite。共享
> M1–M3 批内核仍待做。


> 2026-12-26 B1 LegacyMultigrid 首批辅助类：移植 `_CachedLegacyCoarseOperator`
> （33-tensor coarse `apply_stencil` 包装，接入 distributed roll 上下文）与
> `_LazyGalerkinOperator`（prolong→fine matvec→restrict，支持批处理）。对上游
> `_legacy_multigrid` 同名类同输入 c64 E=2 小格点 stencil/null-vector 直接差分：
> matvec/matvec_batch maxdiff=0.0（新增单测
> `test_legacy_mg_coarse_operator_helpers_torch_reference`；本地 77 tests）。
> 剩余 B1：LegacyMultigrid 层级 __init__/init/setup/levels_back/cycle/V-cycle
> preconditioner/CA-GCR/FGMRES/solve/solve_batch/end 与资产缓存。


> 2026-12-26 B1 LegacyMultigrid 核心（部分完成）：torch_backend 移植上游
> `LegacyMultigrid` 控制面：__init__/init/setup/levels_back/adaptive/cycle
> （BiCGStab+周期/去膨胀粗网格校正、CA-GCR、FGMRES(10)）、MR V-cycle 预条件、
> warm start、parity 奇数 Schur 回填、solve/报告/plot；全字段 Galerkin 与
> parity 懒惰层级经 give_null_vecs_torch/local CGS2/_LazyGalerkinOperator/
> OperatorTorch 构建。对齐 bistabcg_torch 标量（同 dtype tensor）与
> fgmres_torch/ca_gcr_torch norm 口径（norm_torch=上游 tools.norm）。c64 4^4
> （min_size=2, levels=2, dof[12,24]）support_parity False/True ×
> bicgstab/fgmres/ca-gcr 全部 diff=0.0 且 stop/迭代一致；强制校正配置
> （tol1e-12/num_restart=1/adaptive_correction=False）full bicgstab vcycles=1
> 且 diff=0.0；本地 78 tests；上游直接差分保持 L8 96/96 + L16 9/9。剩余：
> coarse_assets HDF5、solve_batch/_legacy_batch、_cycle_absolute_tolerance_reference、
> 真实多 rank 与 L8/L16 较大格点对比（4^4 小格点对齐尚不等同 L8/L16 数值等价声明）。


> 2026-12-26 B1 LegacyMultigrid 批驱动（部分完成）：移植上游 _legacy_batch
> （`solve_batch_tensors_torch`/`solve_batch_sources_torch`：批量 BiCGStab+周期粗
> 网格校正、批量 FGMRES(10)、per-RHS 锁定/breakdown、MR V-cycle、parity 批量
> RHS/Schur 与报告行）；LegacyMultigrid.fused_batch_available 对非 CUDA 的
> bicgstab/fgmres 返回 True 并接入 solve_batch（CA-GCR 批路径按上游抛
> NotImplementedError）。OperatorTorch matvec_eo_batch/oe_batch 按上游
> `_parity_batch_hop` 批量 einsum 口径重写并保留 distributed roll 上下文支持。
> 上游直接差分 c64 4^4 B=2 support_parity False/True × bicgstab/fgmres：
> solve_batch_tensors 解 maxdiff=0.0 且 iterations/vcycles/stop_reasons/相对与
> 绝对残差完全一致；solve_batch_sources 输出 diff=0.0、报告键一致；本地 78 tests；
> 上游差分 L8 96/96 + L16 9/9 保持。剩余：coarse_assets HDF5、
> _cycle_absolute_tolerance_reference、真实多 rank 与 L8/L16 较大格点对比。


> 2026-12-26 B1 LegacyMultigrid cached coarse assets：新增
> `load_legacy_mg_assets_torch`（Mapping 或全局 HDF5 读取 lonv/hnn/hdg/sit，
> 形状校验、dtype/device 转换、与上游一致的 file/dataset sha256 身份），并接入
> LegacyMultigrid 全字段/parity init 的 `coarse_assets`（transitions 数量、
> coarse_shape/dof/blocked fine 校验、`_CachedLegacyCoarseOperator`、
> asset_identities、level0 parity_only）。上游直接差分 c64 4^3×8 L=4^4×8
> dof[12,4]：parity cached asset（build_stencil_torch）与 HDF5 roundtrip
> bicgstab/fgmres 解 diff=0.0 且 stop/迭代/全残差/identities 一致；cached batch
> diff=0.0；全字段 cached asset bicgstab/fgmres diff=0.0。新增单测
> `test_legacy_multigrid_cached_assets_torch_reference`；本地 79 tests；上游
> 差分 L8 96/96 + L16 9/9 保持。剩余 B1：ranked/slab 多 rank HDF5 缓存 manifest、
> _cycle_absolute_tolerance_reference、真实多 rank 与 L8/L16 较大格点对比。


> 2026-12-26 B1 LegacyMultigrid absolute-tolerance 回归 oracle：移植
> `_cycle_absolute_tolerance_reference(level=0)`（pre-parity 控制路径、BiCGStab
> breakdown restart、周期粗校正、adaptive、history、parity 回填）。上游直接差分
> c64 4^4 tol1e-5 max_iter8：full-field 解 diff=0.0 且 convergence_history 长度
> 一致；parity 路径复现上游 oracle 自身 shape RuntimeError（full-field 残差用
> compact lonv restrict），保持 fail-closed、不作门禁。本地 79 tests；上游差分
> L8 96/96 + L16 9/9。剩余 B1：ranked/slab 多 rank HDF5 manifest、torch 多 rank
> 全局 reduction（vdot/norm/batch_vdot 目前单 rank）、真实多 rank 与 L8/L16 较大
> 格点对比。


> 2026-12-26 B3/B1 torch 分布式全局 reduction（伪 MPI）：新增
> `_distributed_reduction_comm_torch`/`_allreduce_tensor_torch`；分布式 roll
> 上下文激活时 `vdot_torch`、`vdot_many_torch`（打包一次 Allreduce）、
> `norm_torch`/`norm_many_torch`、`batch_vdot_torch`、`batch_norm2_torch`、
> `block_vdot_torch` 经 communicator 返回全局和（无上下文保持本地快路径；缺
> mpi4py fail-closed）。伪 2-rank x-split 线程测试（c128）与全局单 rank 参考
> 误差 <1e-12（新增 `test_distributed_reductions_fake_mpi`）；同一伪上下文与上游
> `pyqcu.torch.tools` 直接差分 vdot/vdot_many/norm/norm_many/batch_vdot/
> batch_norm2 均 diff=0.0（上游未从 tools 导出 block_vdot，按全局 Gram 参考验证）。
> 本地 80 tests；上游差分 L8 96/96 + L16 9/9 保持。剩余 B3：build_stencil 接入与
> 真实 MPI/SW-MPI 对比；剩余 B1：ranked/slab HDF5 manifest 与真实多 rank/L8/L16
> 大格点对比。


> 2026-12-26 B1 LegacyMultigrid 伪 2-rank MPI：新增
> `test_legacy_multigrid_fake_mpi`（伪 2-rank x-split 线程 communicator 同时支持
> Sendrecv + Allreduce；local X=4,Y=4,Z=4,T=4，global X=8，min_size=2，levels=2，
> dof[12,2]，c64，tol1e-4，max_iter=6）。full-field 单源、parity 单源（compact odd
> Schur + 懒惰 Galerkin）与 full-field batch solve 全部收敛/finite；拼回全局场后
> 用全局单 rank OperatorTorch 计算全局真残差约 2.2e-5 / 3.6e-7 / 2.2e-5（<1e-3
> 门限）。覆盖 roll 上下文 halo、分布式 Allreduce 与 parity 批量 hop 协同。
> 本地 81 tests；上游差分 L8 96/96 + L16 9/9 保持。剩余 B1：ranked/slab 多 rank
> HDF5 manifest、SW 真实 MPI torch 对比与 L8/L16 较大格点对比。


> 2026-12-26 B1 LegacyMultigrid 标准 L8 直接差分（c64 8^3×16，min_size=4，levels=2，
> dof[12,24]，tol1e-8，max_iter=8）：full-field bicgstab 解 diff=0.0（it4/
> native_tolerance，init 约12.9s，solve 0.26s）；parity bicgstab diff=0.0（it4/
> full_rel1.4114e-7，init约4.6s，solve 0.6s）；parity batch B=2 diff=0.0
> （it[8,8]，rel1.4358e-7）。8^3×8 dof[12,8] full/parity × bicgstab/fgmres 及
> batch、以及 dof[12,24] bicgstab 亦全 diff=0.0。本地 81 tests；上游差分
> L8 96/96 + L16 9/9。剩余 B1：ranked/slab HDF5 manifest、SW 真实 MPI torch
> 多 rank 与 L16 标准格点差分。


> 2026-12-26 B1 LegacyMultigrid 3-level 直接差分（c64 8^3×8，min_size=2，
> max_level=3，dof[12,4,4]，levels 8^4/4^4/2^4，num_restart=1）：full/parity ×
> bicgstab/fgmres 四组解 diff=0.0，stop/iterations/全残差一致（full fgmres
> 2.056e-8，parity fgmres 3.724e-7）。本地 81 tests；上游差分 L8 96/96 + L16 9/9。
> 剩余 B1：ranked/slab HDF5 manifest、SW 真实 MPI torch 多 rank 与 L16 标准格点
> 差分。


> 2026-12-26 B1 LegacyMultigrid warm start/deflate/adaptive 行为：c64 4^4
> dof[12,4] 上游直接差分：full/parity warm start 解/迭代 0.0/一致（1 vs 2）；
> deflate=True 解 diff=0.0，deflation record 完全一致（full pre78.507/post77.807，
> parity pre55.500/post54.892，accepted True），vcycles 1；adaptive_correction=True
> full bicgstab/fgmres 解 diff=0.0，it/stop/校准状态一致。本地 81 tests；上游差分
> L8 96/96 + L16 9/9。剩余 B1：ranked/slab HDF5 manifest、SW 真实 MPI 与 L16
> 标准格点差分。


> 2026-12-26 B1 LegacyMultigrid batch FGMRES/warm 与伪 2-rank parity batch：
> c64 4^4 dof[12,4] B=2 solve_batch_tensors outer=fgmres full/parity 及 warm
> x0_batch 上游直接差分解/it/stop/相对残差全部 diff=0.0。
> test_legacy_multigrid_fake_mpi 新增伪 2-rank parity batch solve 用例（全局真
> 残差约 3.63e-7）。上游 load_legacy_mg_assets 对 ranked/slab 根文件（仅 manifest
> 无 tensor datasets）以 ValueError fail-closed，本地保持一致。本地 81 tests；
> 上游差分 L8 96/96 + L16 9/9。剩余 B1：SW 真实 MPI torch 多 rank 与 L16 标准格点
> 差分。


> 2026-12-26 B3 build_stencil_mt probe 路径：新增 `_probe_point_torch`
> （prolong/restrict 慢路径）、`_probe_point_batch_torch`（批量 E-probe）、
> `_stencil_matvec_batch_torch`（批量 33-tensor 粗算子，支持 roll 上下文）；
> build_stencil_mt_torch 支持 fast=True/False、batch=True/False、多线程 sharding
> 与 matvec_ops 列表。上游直接差分 c64 E2e2 coarse2^4：fast/slow/batch 三路径
> maxdiff=0.0，本地三路径互差 <1e-12。本地 81 tests；上游差分 L8 96/96 + L16 9/9。
> 剩余 B3：真实 SW-MPI torch 多 rank 对比（上游 build_stencil 本身为单 rank 口径）。


> 2026-12-26 B1 LegacyMultigrid antiperiodic-t boundary_phase：c64 4^4
> dof[12,4] B=2 boundary_phase=(1,1,1,-1) 上游直接差分：full/parity ×
> bicgstab/fgmres 及 parity batch fgmres 解均 diff=0.0，it/stop/全残差一致
> （full fgmres 1.5771e-7，parity fgmres 3.4112e-7，batch rel 2.7238e-7）。
> 本地 81 tests；上游差分 L8 96/96 + L16 9/9。剩余 B1：SW 真实 MPI torch 与
> L16 标准格点差分。


> 2026-12-26 A6 L8 多方向 antiperiodic phase（SW Jobs 11989203/11989306/
> 11989371/11989403）：L8 8^3×16 B=2 plain c128 + PYQSW_CLOVER_MIXED=1：
> x-split grid(2,1,1,1) phase(-1,1,1,-1) plain its9/40.348ms/rel4.127e-9，
> mixed its11/68.460ms/6.212e-10/reldiff5.576e-9；
> y-split grid(1,2,1,1) phase(1,-1,1,-1) plain 59.252ms/2.652e-9，mixed
> 102.030ms/1.716e-10/reldiff3.567e-9；
> z-split grid(1,1,2,1) phase(1,1,-1,-1) plain 57.334ms/3.416e-9，mixed
> 92.807ms/3.300e-10/reldiff4.862e-9；
> 4-rank xz-split grid(2,1,2,1) phase(-1,1,-1,-1) plain 48.300ms/3.477e-9，
> mixed its12/78.598ms/1.604e-11/reldiff4.571e-9；全部 finite=True。


> 2026-12-26 B1 LegacyMultigrid L16 几何（c64 16^3×32，dof[12,4] E4 代理，
> min_size=8，levels 16^4/8^4）：full bicgstab 解 diff=0.0（it3/native_tolerance，
> init 27.0s vs 26.9s，solve 4.09s vs 6.06s）；parity bicgstab diff=0.0
> （it2/full_residual，full_rel 3.2858e-7，init 15.9s vs 20.7s）。默认 dof[12,24]
> 全量 L16 与真实 SW-MPI 仍待。A9 前置 SW 探针 Job11989681：手动 odd local
> (8,8,7,16) 被 native validate_geometry 以 status1 invalid 拒绝，even control
> 通过（fail-closed 确认；奇数/非均匀 local dims 需 C 几何/奇偶/halo 重构）。


> 2026-12-26 A4 性能/内存基线：L8 block4 E4 null/stencil c128 0.259/0.394s、
> c64 0.371/0.343s；L16 c128 4.396/4.222s、c64 6.789/3.229s；tiny 4^3×4
> local/tagged c128 8.1ms vs 31.3ms（Job11984435）。工作区模型：local/windowed
> 4*vbytes + 33-tensor 输出；tagged 3*vbytes + tags_local(33*lvol*csize) +
> gtags(33*gvol*csize) + q(33*E*E*lvol*csize) + schur_batch(batch*vbytes)；
> degenerate 重复 shift 由 mult[33] 模坐标合并。退化局部块（奇数/extent=1）受
> A9 validate_geometry 偶数约束（Job11989681 status1 fail-closed）联动处理。


> 2026-12-26 B1 LegacyMultigrid L16 默认 dof[12,24] 全量直接差分：c64
> 16^3×32 min_size=8 levels 16^4/8^4：full bicgstab 解 diff=0.0（it3/
> native_tolerance，init 247.1s vs 269.4s，solve 4.65s vs 4.56s）；parity
> bicgstab diff=0.0（it2/full_residual，full_rel 3.2858e-7，init 90.4s vs
> 90.2s，solve 4.85s vs 5.54s）。本地 81 tests；上游差分 L8 96/96 + L16 9/9。
> 剩余 B1：SW 计算节点真实 MPI torch 多 rank 对比（CPU 单 rank 数值面已覆盖
> L8/L16 E4/E24、3-level、缓存、批驱动与边界相位）。


> 2026-12-26 A1 multi-RHS 共享批处理性能（SW Jobs11990717/11990771，单 rank B=4）：
> L8 c128 tile1 196.853ms vs 逐源374.426ms（speedup1.902），tile2 182.522ms vs
> 373.022ms（2.044），maxdiff0/rel3.085e-9；c64 tile1 116.189ms vs 265.945ms
> （2.289），tile2 116.322ms vs 265.812ms（2.285），maxdiff0/rel2.116e-7；
> L16 c128 tile1 2960.208ms vs 5495.893ms（1.857），tile2 2946.969ms vs
> 5418.083ms（1.839），maxdiff0/rel7.256e-9；全部 finite、its 一致。


> 2026-12-26 A2/A6 L16 4-rank time-split Legacy-MG（Jobs11990917/11990983，
> grid(1,1,1,4)，local(16,16,16,8)，coarse(8,8,8,2)）：c128 Galerkin1.595e-11，
> old MG its2 true_rel2.530e-14，direct diff=0，warm0，V-cycle ref2.343e-16，
> Group/MultiRhs2.530e-14，old-vs-BiCG8.217e-11；c64 Galerkin4.829e-7，old MG
> its1 true_rel1.617e-7，direct diff=0，warm0，V-cycle ref1.171e-7，Group1.617e-7，
> old-vs-BiCG4.206e-7。


> 2026-12-26 A5 mixed Legacy-MG 多 rank（SW Jobs11991131/11991253，c128 API +
> c64 coarse assets，L16 E4）：2-rank x-split grid(2,1,1,1) c64 Galerkin5.442e-7，
> old mixed MG its2 true_rel3.447e-14，V-cycle st0 deterministic finite
> （norm5.529e+02）；4-rank xz-split grid(2,1,2,1) c64 Galerkin6.168e-7，
> old mixed MG its2 true_rel3.531e-14，V-cycle st0 finite（norm3.913e+02）。
> 反向 c64-fine/c128-coarse 被 host 代码拒绝（PYQSW_MG_FINE64 要求 coarse c64）
> fail-closed。


> 2026-12-26 A1 multi-RHS B=8（SW Job11991445，L8）：c128 tile1 364.651ms vs
> 逐源716.393ms（1.965），tile2 359.879ms vs 710.586ms（1.975），maxdiff0/
> rel6.785e-9；c64 tile1 228.698ms vs 524.700ms（2.294），tile2 229.897ms vs
> 523.554ms（2.277），maxdiff0/rel2.800e-7；finite。B=4→B=8 收益基本持平，
> 共享批处理瓶颈仍待 profiling/优化。



> 2026-12-26 A1 性能口径修正（SW Job11991668）：此前 "1.8–2.3× speedup"
> 把逐源 applyInit/End 与外部真残差检查计入 single_total，而 multi-RHS 只计
> native 调用。隔离 L8 B=4 solve-only：c128 tile1 multi196.611ms vs
> single173.269ms（0.881），tile2 182.735ms vs 173.243ms（0.948）；c64 tile1
> 115.772ms vs 111.868ms（0.966），tile2 116.449ms vs 111.876ms（0.961）；
> all-in 为 1.85–2.34×。generic applyCloverBistabCgMultiRhsQsw 忽略 rhs_tile
> 串行循环，仅 mixed clover_mrhs_mixed_impl 使用 tiled c64 batch solver；
> plain 共享批内核 M1–M3 仍为真实缺口。


> 2026-12-26 A5 缺 env fail-closed（SW Job11992213）：c128 API + c64 coarse assets
> 未设 PYQSW_MG_FINE64=1 时 setup/Galerkin 完成（4.343e-7），但
> applyCloverMultigridQsw 输出 mixed coarse c64 requires...并抛 status 4
> fail-closed。


> 2026-12-26 A1 c64 plain multi-RHS 复用现有 batch solver 负结果（SW Job11992648，
> 临时 PYQSW_QSW_LIB 库未安装）：单 rank c64 multi-RHS 路由到
> `clover_mrhs_c64_solve` 后 L8 B=4 solve-only 约200.6ms vs 串行111.8ms
> （0.557/0.548×），慢于 generic 路径，maxdiff1.390e-6；已回退并删除临时源/
> 对象/库，生产 libpyqsw_qsw.so 未改。


> 2026-12-26 SWPyTorch 兼容修复与多 rank 探测：修正 torch_backend.py 中 6 处
> PEP 646 starred subscript 以兼容 Python 3.10（SWPython 语法错误 Job11993030）；
> 本地 Python3.9 py_compile、81 tests 与上游差分通过。Job11993343 在 SWPyTorch
> 1.13 成功 import torch_backend，但 2-rank fake-MPI Python 线程 LegacyMultigrid
> 测试运行 >3min 无进展，已 kill；真实多 rank torch 对比需多进程/MPI 方案（待续）。


> 2026-12-26 B1 SWPyTorch 单 rank LegacyMultigrid（SW Job11993737）：c64 4^4
> full-field dof[12,4] min_size=2 levels=2，SWPyTorch 1.13（SWDNN=OFF+黑名单）：
> init1.34s，solve0.20s，it3，独立 Dirac 真残差1.9414e-7，finite=True PASS。
> 先前 fake-MPI Python 线程挂起属线程场景问题；真实多 rank torch 需多进程/MPI。


> 2026-12-26 B1 SWPyTorch 单 rank parity LegacyMultigrid（SW Job11993890）：c64
> 4^4 parity dof[12,4]，SWPyTorch 1.13：init1.81s，solve0.63s，it4，Dirac 真残差
> 3.8596e-5，finite=True PASS（<1e-4；高于本地 CPU 3.2858e-7，符合既有
> SWPyTorch 4^4 c64 Clover inverse/复杂算子约2e-4 精度记录）。full-field
> Job11993737 亦通过；SWPyTorch 单进程 full/parity 可运行，Python 线程 fake-MPI
> 仍不可靠。


> 2026-12-26 A9 奇数 extent 内核探索（临时库 SW Jobs11994210/11994333，未安装）：
> 仅放开 validate_geometry 奇数 X/Y/Z（T 偶数），单 rank (8,8,7,16) c64：
> Gauss finite；Stout finite 且幺正误差2.387e-7；Clover make/inverse finite 且
> A*inv 误差2.980e-7；Wilson dslash 与 NumPy reference 失败 rel0.194。根因：
> compact parity 布局 t=2*t2+(((x+y+z)&1)^p) 在奇数 Z wrap（z=0↔Z-1 不翻转
> 空间奇偶而 target parity 翻转）时需偏移 t2，dslash wrap 路径未处理。后续需修
> 全部 dslash/hopping 变体的奇数 wrap 时间折叠及多 rank 变尺寸 halo/全局奇偶
> 原点；临时库已清理，生产库未改。


> 2026-12-26 A9 奇数 extent 根因修正：单 rank 奇数全局空间 extent 的最近邻 wrap
> 连接同一 4D 棋盘奇偶（非二分），compact parity dslash 无法闭合：reference
> 包含同奇偶 wrap hop 而 native 块算子遗漏（~2/Z 误差）。A9 L32 6CG 目标全局
> dims 为偶数（32^3×64）、仅 local extent 11/11/10 奇数，全局二分保持；需要全局
> 奇偶原点元数据、变尺寸 halo 交换与跨 rank 奇偶一致的 compact 布局（Gauss/
> Stout/Clover 已在奇数 extent 验证可用）。


> 2026-12-26 A1/A6 L16 4-rank time-split mixed Clover BiCGStab（SW Job11994515）：
> grid(1,1,1,4)，local(16,16,16,8)，phase(1,1,1,-1)，B=2：plain its9/
> 265.362ms/true_rel4.354e-9；mixed its11/485.850ms/3.972e-10/
> reldiff6.626e-9，finite=True。


> 2026-12-26 A1 L8 B=4 mixed multi-RHS（SW Job11994659，PYQSW_CLOVER_MIXED=1）：
> c128 its[11,11,11,11]，max_true_rel1.021e-10，maxdiff vs单解 mixed5.634e-9，
> finite；solve-only speedup0.768/0.949，all-in1.55/1.91。c64 路径不变（mixed
> env 仅 c128 API）：maxdiff0，solve-only0.960，all-in2.22。mixed multi-RHS
> 数值正确但共享批 solve 仍无加速。


> 2026-12-26 B1 多进程 fake-MPI（SW Job11994818）：本地 CPU fork+Queue 2-rank
> LegacyMultigrid 通过（rel2.0966e-5 finite），但 SWPyTorch 1.13 下 fork 的
> torch 子进程无结果，主进程 Queue.get(180s) 抛 Empty（exit1，无子进程
> traceback）。SWPyTorch 上线程与 fork 多进程 fake-MPI 均不可靠；真实多 rank
> torch 需要独立进程+真实 MPI 启动/通信。


> 2026-12-26 A1 PYQSW_MRHS_V8=1 mixed multi-RHS 负性能结果（SW Job11994997，
> L8 B=4）：c128 tile1/2 497.866/268.684ms（慢于非 v8 mixed 263.580/208.636ms），
> solve-only speedup0.399/0.739；数值正确（rel1.021e-10/maxdiff5.621e-9）。
> v8 batch 路径保持 opt-in。


> 2026-12-26 A9 非均匀偶数 z 切分 3-rank（SW Job11995320）：L16 16^3×32
> grid(1,1,3,1)，local Z=(6,6,4)，origin 均偶：局部 gauge/Clover make+inverse 与
> Clover BiCGStab its9/524.536ms/true_rel5.7065e-9 finite PASS。奇数切分
> (6,5,5) Job11995383 在 make_params 提前因 local extent=5 奇数失败（未进
> native）；奇数 local extent 仍需放开校验 + 全局奇偶原点/变尺寸 halo/compact
> 布局支持。


> 2026-12-26 A9 非均匀偶数 x 切分 3-rank（SW Job11995535）：L16 16^3×32
> grid(3,1,1,1)，local X=(6,6,4)，origin 偶：Clover make/inverse + Clover
> BiCGStab its9/319.544ms/true_rel5.1276e-9 finite PASS；结合 Job11995320，
> 偶数 origin 的非均匀 x/z 切分当前实现已可直接支持；奇数 local extent 仍需
> 校验/奇偶原点/变尺寸 halo 支持。


> 2026-12-26 A9 非均匀偶数 z 切分 Stout（SW Job11995654）：grid(1,1,3,1)
> local Z=(6,6,4)，Stout finite 幺正误差1.075e-9；Clover solve 复现
> its9/529.622ms/true_rel5.7065e-9。


> 2026-12-26 A9 奇数切分内部一致性探索（SW Job11995959，临时库未安装）：
> 仅放开 validate_geometry 奇数 X/Y/Z（T 偶）+ monkeypatch make_params，3-rank
> z 切分 (6,5,5) origins (0,6,11)：Stout unit_err1.075e-9；Clover BiCGStab
> its9/529.032ms/内部 true_rel5.8283e-9 finite。该真残差由同一多 rank 算子计算，
> 仍需与全局单 rank 独立算子/解比对（rank2 origin z=11 为奇）；临时库已清理，
> 生产库未改。

> 2026-12-26 A9 独立全局参考探针尝试（SW Job11996305/11996414，失败/挂起）：
> 3-rank L8 z 切分 (3,3,2) `probe_a9_odd_ref_332.py`（临时 odd 库）首次因探针
> helper 错误 `NameError: make_gauge` EXIT1，已修正为
> `make_gauge_local(..., origin=(0,0,0,0))`；重提 Job11996414 >2min 无进展
> （rank0 在 MPI 作业内串行做全局参考 solve 疑似挂起）已 bkill，未取得独立
> 参考解，不能作为 Job11995959 内部自洽结果的正确性证据。后续改为独立单 rank
> bsub 作业预计算并落盘全局参考，再由多 rank 逐点对比。临时源/库已清理，生产库
> 未改；本地 82 tests（1 skipped）通过。

> 2026-12-26 A9 独立全局参考判定（SW Jobs11996929/11997277/11997124）：
> 独立单 rank 生产库参考（L8 8^3×16，phase(1,1,1,-1)，c128）全局 Clover
> BiCGStab its11/65.263ms/true_rel4.5216e-11 并落盘；偶数对照 3-rank z 切分
> (4,2,2)（origin 0/4/6，生产库）与全局参考 vs_global_rel=2.1268e-16 PASS，
> 验证对比探针正确；奇数切分 (3,3,2)（origin 0/3/6，临时 odd 库仅放开
> validate_geometry 奇数 X/Y/Z、T 偶）内部自洽 its11/内部真残差3.6245e-11，
> 但与全局参考 vs_global_rel=2.0979e-1（各 rank 0.174..0.240）FAIL。
> 结论：仅放开 validate_geometry 的奇数 local extent 实现不具全局正确性，
> Job11995959 的 6,5,5 内部真残差不能代表正确；A9 仍需全局奇偶原点/紧凑
> 布局/变尺寸 halo 支持后再放开校验，当前 Python/C 拒绝奇数 local extent 是
> 正确 fail-closed。把全局参考拆到独立单 rank 作业可避免上次 MPI 内串行参考
> solve 挂起。临时 odd 源/库已清理，生产库未改；本地 82 tests（1 skipped）
> 通过。

> 2026-12-26 A9 重定位 / B7 全偶 6CG grid（SW Jobs11997441/11997653）：
> 上游 PyQCU torch `_operator.py` 对 domain-decomposed parity 奇数 local
> extent 抛 ValueError，KUPL/production 文档同样要求 even local extents，
> 故 odd-local parity 支持不属于上游对齐范围，当前 qsw 拒绝奇数 local
> extent 的 fail-closed 与上游一致。B7 L32 6CG 改为全偶 grid `(2,1,1,3)`：
> X 切2（16）、T 切3（64→22/22/20 全偶）、Y/Z 不切。
> * Job11997441：L8 8^3×16，3-rank grid(1,1,1,3)，local T=(6,6,4)
>   origins 0/6/12，生产库，phase(1,1,1,-1)，c128；各 rank Clover
>   BiCGStab its11/内部真残差4.5216e-11 finite，与独立全局参考
>   vs_global_rel1.6638e-16 PASS。
> * Job11997653：L8，6-rank grid(2,1,1,3)，local X=4 origins 0/4，T 按
>   coord_t=(6,6,4) origins 0/6/12（2D 非均匀偶数 x/T）；各 rank its11/
>   内部4.5216e-11 finite，vs_global_rel1.6336e-16 PASS。
> 现存 qsw host halo/compact 已支持变尺寸偶数 2D x/T 切分，无需改 C；
> 下一步 L16 6-rank grid(2,1,1,3)（local X8，T 12/12/8），再按配额提交
> 单个 L32 6CG grid(2,1,1,3) 正确性/性能作业。

> 2026-12-26 B7 L16 6-rank grid(2,1,1,3) 独立参考验证（SW Jobs11997893/
> 11997974）：单 rank 生产库 L16 16^3×32 phase(1,1,1,-1) c128 全局 Clover
> BiCGStab its12/908.883ms/true_rel3.0820e-11 finite（norm2.0873e+03，已
> 保存）；6-rank grid(2,1,1,3)，X origins 0/8、T origins 0/12/24，local dims
> t coord0/1=(8,16,16,12)、coord2=(8,16,16,8)（均偶）；各 rank its12/
> 202.2..264.1ms/内部真残差3.0820e-11 finite，与全局参考
> vs_global_rel1.8357e-16（各 rank 1.8298e-16..1.8415e-16）PASS。结合 L8
> Job11997653，B7 全偶 6CG grid(2,1,1,3) 的 L8/L16 独立参考验证全部通过；
> 下一步 L24 6CG grid(2,1,1,3)（local X12,Y24,Z24,T22/22/20）基线/性能，
> 再按配额提交单个 L32 6CG grid(2,1,1,3) 作业。

> 2026-12-26 B7 L24 真实 gauge 6CG grid(2,1,1,3)（SW Job11998298）：
> 几何修正：真实 L24 LIME 为 24^3×64（不是 ×48），grid(2,1,1,3) local
> X12,Y24,Z24，T 切分 (22,22,20) origins0/22/44（均偶；此前 T16/16/16
> 已改正）。6-rank 单节点生产库，-share_size 8192，c128，phase(1,1,1,-1)：
> t-coord0/1 local (12,24,24,22)、t-coord2 (12,24,24,20)；LIME load
> 8.756..9.254s；gauge unitarity4.4e-16..6.7e-16；Clover p0
> 2095.5..2716.9ms、p1 1348.7..1448.6ms，inverse 4.4e-16..7.77e-16
> finite；Clover BiCGStab mass0.1/atol1e-6 its10，solve 949.3..1005.1ms，
> 分布式 Dirac 真残差 rel5.589e-7 finite；全部 DONE。此前 L32 内存预估
> ~12.3GiB 曾暂缓；改用抽样 inverse 检查的内存优化探针后实机完成：
>
> 2026-12-26 B7 L32 真实 gauge 6CG grid(2,1,1,3)（SW Job11999757，PASS）：
> 6 rank，-share_size 15000，c128，phase(1,1,1,-1)，在线 L32x64 LIME；
> X origins0/16（local X16），T origins0/22/44（local T22/22/20），Y/Z=32。
> LIME load 20.507..21.439s；gauge unitarity4.4e-16..8.9e-16；Clover p0
> 5078.8..6203.6ms、p1 4321.1..4538.1ms，inv5.55e-16..6.66e-16 finite；
> Clover BiCGStab mass0.1/atol1e-6 its10，solve2236.0..2471.9ms，分布式
> Dirac 真残差 rel3.879e-7 finite=True；峰值 RSS2.74..3.00GB/rank
> （6 rank 合计约17GB RSS，含 solver 工作区）；全部 DONE。结合
> Jobs11997653/11997974/11998298，B7 全偶 6CG grid(2,1,1,3) 的 L8/L16
> 独立参考与 L24/L32 真实 gauge 验证全部完成；剩余 A10 L32 outer/post
> 调优与 L48/跨节点按配额推进。


> 2026-12-27 新任务书：当前活动任务书迁移至 `logs/v20261227.txt`
> （2026-12-26 历史归档在 `logs/v20261226.txt`）。载入下一波优化方案：
> A1 M1–M3 不缩小 full z-tile 的共享批 LDM/DMA 内核、A5/A6 非均匀
> fused allgatherv、A2 levels>2、A4 local builder 性能/去重、配额门禁的
> L32/L48 生产、B1/B3/B5 真实进程 L16 规模对比、B6 持续上游直接差分、
> C4 PyQCD/einsum 278/278 回归（`PYQCD_EINSUM_PROFILE=0`）与 SW 利用率/
> skills 吸收 KPI。B2 已弃用 local strict-windowed builder 组件保持 N/A。
> 监控器已切换至新任务书（会话级 100 s Monitor `bocg9x1v6`，`bozzp9tak` 到期后重派；独立 OS 守护
> PID 18585）。


> 2026-12-27 A1 M1 第一步（Jobs12015291/12015381/12015535/12015611）：
> 新增 c64 row-major batch compact Clover 内核 `compact=3`
> （`clover_apply_compact_ldm_batch_c64`，每 site tile 只装载一次 72 行
> row-major Clover 逆，按 RHS 流式装入固定 LDM 源/减数/输出缓冲，求和顺序
> 与单源一致）及 opt-in 单 rank plain c64 lockstep 路径
> （`PYQSW_MRHS_C64_BATCH=1`：一次打包、planar↔RHS-major 转换、fail-closed
> 真残差检查、iterations/relative_out）。生产 SW 库 1523173 B sha256
> e4ab6297…7bed。L8 c64 multi84.13/86.85ms vs generic97.33/97.40ms
> （solve-only1.338/1.275，maxdiff1.192e-6）；L16 c64 multi1064.79/1063.99ms
> （solve-only1.397/1.399，maxdiff0.0）；但 L16 generic 基线
> 1047.18/1028.81ms 略快，故保持 opt-in 默认关闭；L16 mixed multi-RHS 回归
> 未变（its[11,11,11,11]、rel3.301e-10、maxdiff0）。调试修复：batch 路径在
> resolve_solver 后补设 `b.gauge = gauge`（修复前 Job12014927 触发 CPE DMA
> 对齐异常）。

> 2026-12-27 A1 M1 收束（Jobs12018052/12018105/12018166/12018258/12018405）：
> L8 maxdiff 1.192e-6 根因是单源 BiCGStab 在 `||r-alpha v||<=tol` 时立即
> `x_o += alpha*pvec` 并提前结束（不执行 omega 步），而 batch lockstep 仅检查
> 完整步第二段残差；补齐 per-RHS alpha 半步判定/更新/冻结后，L8 maxdiff 降为
> **0.000e+00**（RHS0 rel 1.170e-7→1.576e-7 与单源一致，its[8,7,7,7]，
> max_true2.116e-7）。同时将 eligible 单 rank c64 plain multi-RHS 的 row-major
> batch compact Clover lockstep 路径设为默认启用（`PYQSW_MRHS_C64_BATCH=0`
> 回退 generic；非 block-diag/mpi/多 RHS>16/warm-start/c128 保持原回退）。
> 新生产库 1528881 B sha256
> `9d4c5ed7cdbb6e29bf9c91ad71643cf72c1f530503810e501c7e7db2c2d94de0`
> （qsw_host.c sha256 `070f6dbbe7cc51000bf9c684d63625f46b104f016631ff2bf6a0e33017400c3d`，
> slave 保持 `3e3fa035…3aa`）。实测（单 rank，B=4）：
> - L8 c64 默认（Job12018405）multi **81.20/72.79ms** vs generic97.33/97.40ms，
>   solve-only1.361/1.521、all-in3.326/3.706，maxdiff0；c128 未受影响
>   （161.55/155.60ms，maxdiff0）；
> - L16 c64（Job12018105）multi **968.51/835.43ms**，its[7,7,7,7]，
>   max_true2.768e-7，maxdiff0，solve-only1.535/1.777、all-in3.758/4.214；
> - L8 B=2（Job12018166）40.32/40.50ms、its[7,7]、maxdiff0；B=8
>   （Job12018258）138.12/121.70ms、its全7、solve-only1.601/1.827、maxdiff0；
> - negative：dense prepare/initial rhs_sym 匹配实验（Job12017485）不改变 L8
>   差异且略增开销，已回退（日志 v20261227012651.txt）。

> 2026-12-27 A1 多 rank plain c64 扩展（Jobs12018867/12018944/12019045）：
> 将 batch lockstep 条件从 `!b.mpi_mode` 改为几何门禁 `grid[1]=grid[2]=1`
> 且 dims/偶 T 合法（单 rank 及 x/t-split 多 rank；xz-split 仍回退 generic）。
> L16 多 rank 验证（B=2，`probe_l16_mrhs_mpi_align.py`，c128 未受影响）：
> - 2-rank x-split grid(2,1,1,1) local(8,16,16,32)（Job12018867）：c64
>   tile1/2 **278.599/243.536ms**（此前 generic Job12006606 315.885/314.817ms，
>   约 -12%/-23%），its[7,7]，max_true2.736e-7，**maxdiff0.0** finite；
> - 2-rank t-split grid(1,1,1,2) local(16,16,16,16)（Job12018944）：c64
>   **342.518/308.603ms**，max_true2.787e-7，maxdiff0.0；
> - 4-rank x-split grid(4,1,1,1) local(4,16,16,32)（Job12019045）：c64
>   **132.907/131.513ms**，max_true2.833e-7，maxdiff0.0；c128 maxdiff0。
> 生产库最终与提交源码逐字节同步重建：`libpyqsw_qsw.so` 1528881 B sha256
> `8d5e2dae3386856c80405b6c27ecb5c86dd2799801fce90d3489b3bd27de3be9`，
> `qsw_host.c` sha256
> `a4b6a6b5bf5d5e5c6642bdf8e7f9e8ff4ed2e36f78cf0e6fc99acc1209506c5c`；
> Job12019154 默认 L8 复核 c64 81.086/72.501ms、maxdiff0。

> 2026-12-27 A1 M1 c128 共享批内核与默认启用（Jobs12019541/12019650/
> 12019903/12019977/12020012/12020091/12020291/12020579）：
> 新增 `qsw_dslash_batch_ldm_c128.h`（按 LDM 预算把 RHS 分成 b_chunk 组、
> 保留 full z-tile；halo 缓冲 [n_rhs][12][face] 支持 x/t-split 多 rank）、
> c128 row-major batch compact Clover 内核与 c128 lockstep BiCGStab；
> c128 工作区缩为 8 batch vectors（x_o/rv/r_tilde/pvec/v/sv/tv/tmp，
> 初始化复用 v/pvec；持久 static ≤512MB），并通过默认启用门禁
> （几何门禁与 c64 相同，`PYQSW_MRHS_C128_BATCH=0` 回退 generic）。
> 曾出现 8-vec 别名错误（b__o/rhs_sym 误别名 prepare 临时 sv/tv，
> Job12019903 true residual 1.32e3 被 fail-closed 拦截；改为别名 v/pvec
> 后通过）。最终生产库 **1562805 B** sha256
> `75ec81e995cb53f949c05276e2bd95dd17ef7ccb8285ecb6a5320544d76ec69a`
> （qsw_host.c `41b5f546…ace60`、qsw_slave.c `0ef60461…f109`、新头文件
> `330b4cd8…4d0d`）。实测：
> - L8 最终库默认（Job12020579）：c128 multi **134.865/114.902ms**
>   （its[10,9,10,9]、rel max3.085e-9、max_true3.085e-9、maxdiff0、
>   solve-only1.421/1.578、all-in2.830/3.234），c64 80.14/71.63ms maxdiff0；
> - L16 c128 8-vec（Job12020012）：**2019.843/1763.524ms** vs generic
>   2064.867/2058.112ms（cold -2.2%/warm -14.3%），solve-only1.393/1.594、
>   all-in2.737/3.084、its[9,9,10,9]、max_true7.256e-9、maxdiff0；9-vec
>   首版 Job12019650 为 2074.06/1784.16ms；
> - 多 rank L16 B=2：2-rank x-split c128 Job12020091 **560.206/499.688ms**
>   vs 旧 generic 619.005/606.287ms（-9.5%/-17.6%）；4-rank x-split 默认
>   Job12020291 c128 **316.589/263.895ms** vs generic 337.253/307.512ms
>   （-6.1%/-14.2%）、c64 148.016/134.811ms；均 maxdiff0/真残差 pass。

> 2026-12-27 A1 M1 xz-split 批路径（Jobs12021482/12021661/12021826/12022003/
> 12022045/12022150/12022558）：phase1 halo 头新增 Gz>1 低/高 z 面 pack 与
> 高面 backward-hop（compact scalar hop `hop_compact_c64/c128`）；c64/c128
> batch dslash 头支持 Gz>1（forward 末片用 recv_fwd[2] + 本地 gauge，
> backward 首片累加 recv_bwd[2]）；geometry gate 放宽为 `grid[1]=1`（含
> xz-split），单 RHS Gz>1 同样走 tiled phase1/p2 路径。最终生产库
> **1579249 B** sha256
> `22174f6b94da63d78f7a14390381c61a09d864e5539bcc5eac594d05e3238f35`
> （host `a706611a…929d2`、slave `0f910e6c…49eab`、batch 头
> `dd0131e6…ad95e`/`ebaa2dd0…3e64d`、phase1 头 `0bd31283…e011f`）。
> L16 4-rank xz-split grid(2,1,2,1) B=2：最终默认 c128
> **344.575/283.955ms**（its[10,10]、rel[2.078e-9,2.406e-9]、max_true2.406e-9、
> maxdiff0）、c64 **159.609/138.957ms**（its[7,7]、max_true2.802e-7、
> maxdiff0）；当前 generic（env=0）c128 367.450/333.885ms、c64
> 164.871/163.432ms，batch 相对 generic 约 -3～-15%；L8 默认单 rank 回归
> Job12022150 通过（c128 134.587/115.133ms、c64 79.657/71.348ms，maxdiff0）。

> 2026-12-27 A1 M1 Gy-split / 任意 4D 多 rank 分片（Jobs12022965/12023009/
> 12023036/12023338）：phase1 halo 头新增 Gy>1 低/高 y 面 pack 与高面
> backward-hop；c64/c128 batch 头移除 Gy=1 限制并修正 y 面 halo 索引；batch
> geometry gate/dispatch 泛化为任意 grid（仅 dims>0、偶 T），single RHS
> Gy>1 同走 phase1/tiled_mr。最终生产库 **1571820 B** sha256
> `52c36dadd4155284bd4fd8be867f1f95097bc61941a65ccd0559544c5170e24c`
> （host `defe7ee2…b066a`、slave `778cc087…6eee97`、c64 头 `a455e9a2…fbcf19`、
> c128 头 `3c17ba3c…6231`、phase1 头 `e91e11b5…6b8f`）。
> L16 4-rank xy-split grid(2,2,1,1) B=2：默认 c128 **306.269/248.589ms**
> （its[9,9]、rel[5.413e-9,5.752e-9]、max_true5.752e-9、maxdiff0）、c64
> **156.242/138.403ms**（its[7,7]、max_true2.782e-7、maxdiff0）；当前 generic
> （env=0）c128 334.127/305.804ms、c64 162.826/161.173ms，batch 约
> -4～-19%；组合 yz-split grid(1,2,2,1) c128 339.551/284.540ms、c64
> 160.520/141.685ms，maxdiff0。

> 2026-12-27 A1 M3 mixed multi-RHS 复用（Jobs12023613/12023706/12024749/
> 12024815/12024910）：c64 solver persistent workspace 放宽到 compact2/4；
> mixed B>=2 改用 row-major compact4（`QswMixedCache` 新增 `cei_rm/coi_rm`，
> 16-site 分块转置自 site-major 缓存，float scale 匹配单源；`rhs_tile=1`
> 不创建），B=1 保持 site-major compact2；`PYQSW_MRHS_V8=1` 路径不变。
> 首次误从 Clover 矩阵 pack 逆被 fail-closed 真残差 14.37 拦截（Job12023805），
> 改转置后正确。最终生产库 **1579821 B** sha256
> `8cf622d2ed7c46ab6b8b5443db770fd93e968394a6c9f9594d9ab9afef71557d`
> （host `286c36f8…166c`、slave `96637023…de82`）。L16 mixed
> 3529.495/2803.266→**3283.438/2473.146ms**（-7.0%/-11.8%，
> solve-only0.771/1.005，maxdiff0），L8 mixed 256.652/198.311→
> **252.344/186.712ms**（maxdiff0）；plain L8 默认回归 Job12024910
> c128 140.25/120.54ms、c64 80.92/72.38ms，maxdiff0。

> 2026-12-27 续（Jobs12025864/12025902/12025214/12026075/12026163）：mixed
> 外层 mws_* workspace 复用后 L16 tile1 3281.73→3214.97ms（tile2
> 2462.29ms）、L8 253.47/185.99ms，maxdiff0；当前生产库 1579869B sha
> `cc44aa57…d74d`（host `7bf0905e…782c`）。L24 6CG 回归 Job12025214
> rel5.589e-7/its10 一致；非均匀 batch MG 顺序回退 Job12026075
> Galerkin4.870039e-7、batch its[2,2] true_rel3.541e-14；mixed 2-rank
> Job12026163 c128 1084.39/721.04ms maxdiff0、c64 plain 245.07/245.06ms。

> 2026-12-27 A5/A6 非均匀 fused batch 与 batch coarse 收敛修复（Jobs12028192/
> 12028370/12028438/12028600/12028641/12028892/12028950/12028988/12028670/
> 12028790）：`QswCoarseNbCache` 支持 axis-separable 变步长 gather 偏移/
> per-peer vol stride 与变长 P2P exchange（host 路径 opt-in），batch coarse
> 增加每 RHS 相对残差全 reduce 早停（L16 6-rank coarse_its 44→6）；非均匀
> coarse 默认逐 RHS 原生 `applyMultigridACoarseSolveQsw`，非均匀 B<=2 禁用
> v8 改 scalar batch；删除非均匀 sequential fallback。L16 6-rank
> grid(2,1,1,3) B2 0.698s vs 顺序0.771s（1.10×，true_rel3.541e-14）、B8
> 1.898s vs 顺序3.086s（1.626×，true_rel3.552e-14）；uniform L8 单 rank/
> 2-rank MRHS 回归 PASS（REL1.68e-14/2.1e-14）。最终生产库 1579946B sha
> `a83f4577…94a0`（host `3ab4439c…3e30`）；详见 `logs/v20261227060900.txt`。

> 2026-12-27 A4 tagged builder 批量 S 应用（Jobs12030160/12030225/12030291/
> 12030337/12030395/12030493）：`PYQSW_MG_TAGGED_APPLY_BATCH` 默认4 批量调用
> c64/c128 batch dslash+compact3 Clover；额外缓冲 3*chunk*vbytes；dense/smooth
> 回落原路径。L16 6-rank非均匀 stencil 0.932-0.939→0.800-0.807（-14.5%）、
> L8 2-rank 0.212→0.151（-28.8%）、L8 c128 0.323→0.271（-16.1%），
> Galerkin/true_rel 逐位同基线；chunk8 中性；最终生产库 1579946B sha
> `541070f9…c50e`（host `b3544e40…79b1`）；详见 `logs/v20261227064200.txt`。

> 2026-12-27 B3 真实 SWPyTorch 2-MPE `build_stencil` 尝试（无生产改动）：
> 模块默认参数 `torch.Tensor(...)` 导入期触发 8GB cross malloc error（临时改
> None 绕过）；numpy 生成输入/matvec 后 `build_stencil_torch` 在
> `_probe_point_fast_torch` 仍触发同一 malloc error，扩展 SWT_BLACKLIST 无效
> （Jobs12031813/12031921/12032052）。本地/CPU 上游差分已通过；后续查明直接继承
> 交互 shell 环境导致 8GB malloc error，改用作业内 source 的 wrapper 并修复
> apply_stencil `+=` 为函数式加法后 Job12032626 通过（见下条）。

> 2026-12-27 B3 真实 SWPyTorch 2-MPE `build_stencil`/`build_stencil_mt` PASS
> （Job12032626，wrapper 作业内 source 环境）：`apply_stencil_torch`/
> `_stencil_matvec_batch_torch` 的 `out += torch.einsum` 改为函数式加法
> （规避 SWPyTorch complex `__iadd__` 派发错误），并修复 LegacyMultigrid
> 默认张量导入期构造；MT_FAST/MT_SLOW/MT_BATCH maxdiff0（两 rank）、
> Galerkin rel2.436953e-7、两 rank stencil SHA 相同
> `dfd1b254…`、PASS=True；本地 84 tests OK；详见 logs/v20261227074200.txt。

> 2026-12-27 A4 builder contract 批量 12→33（Jobs12034992/12035083/12035159）：
> L16 6-rank 非均匀 contract0.208→0.179-0.180s（-13.6%）、stencil0.800-0.806
> →0.780-0.790s；uniform L8 2-rank stencil0.151→0.146s；c128 contract0.068→
> 0.057s；数值逐位同基线；生产库1579946B sha `57025ba4…29dcc`（host
> `456d376d…0b06`、slave `c577b882…5346`）；详见 logs/v20261227084700.txt。

> 2026-12-27 A2 levels>2 契约结论：上游 `test_pyqcu_test_mg_levels.py` 明确
> KUPL 无 coarse-to-coarser operator builder，mg_levels>2 被命名 ValueError
> 拒绝（只验证 ABI wiring）；pyqsw C Legacy-MG levels>2 保持显式 fail-closed
> 与上游 KUPL 一致；torch LegacyMultigrid 多级保留为 Python 参考。

> 2026-12-27 §4.E-2 plain/mixed multi-RHS 任意 n_rhs 与 rhs_tile 分块
> （Jobs12037444/12037572/12037616/12037651）：plain c64/c128 支持任意 n_rhs，
> 按 `rhs_tile`（上限16）分块 lockstep，block-diagonal 逆一次打包 + 持久
> workspace，全局 planar stride 直读写（无 chunk 拷贝），逐块真残差 fail-closed；
> mixed c128 取消 `n_rhs<=16`（默认 tile4/上限8）沿用 `mws_*`。L8 单 rank
> B=20、2-rank grid(2,1,1,1) 与 4-rank grid(2,2,1,1) B=18、L16 单 rank B=20
> 对 generic 全部 maxdiff0/its 相同/真残差通过。生产库 1579956 B sha
> `62cb57ab…`（host `87e15591…`、qsw.py `3d9971e0…`）；详见
> `logs/v20261227095353.txt`。

> 2026-12-27 §4.E-2 续：Legacy-MG MultiRhs 与 wide-MG batch 支持任意 n_rhs +
> rhs_tile 分块（Jobs12038278/12038576）：`applyCloverMultigridMultiRhsQsw`
> mixed_coarse 逐 tile 打包调用 wide batch 并写回全局 iters/残差；直接
> `applyCloverWideMgFgmresBatchQsw` n_rhs>16 新增分块 wrapper（默认 tile4，
> `PYQSW_MG_MRHS_TILE`，allocated_bytes 为每 tile 峰值）。L8 单 rank B=18 与
> L16 单 rank B=17 对单源参考 vs_single≈2e-14、true_rel≈1.7e-14、maxdiff0、
> conv 全 1，全部通过；L16 batch 较单源参考慢约 1.8–2×（性能待续）。生产库
> 1588202 B sha `367ce02d…`（host `2e552537…`、qsw.py `51ad0db9…`）；详见
> `logs/v20261227101700.txt`。

> 2026-12-27 §4.E-1/§4.E-4：新增 `pyqsw.qsw.mrhs`/`MRHS`/`dirac_mrhs` 高层门面
> （`pyqsw/qsw/mrhs.py`）：give/init/run/end、严格校验与引用保留、列表替换、
> `mrhs_batch` 分组、qsw 原生 standalone/mixed/MG 与 torch backend 路由、
> report scope/tile/granularity/stop_reasons 完整字段；CUDA/KUPL backend 及
> qsw `coarse_assets` 显式 fail-closed。SW：L8 单 rank standalone/mixed/MG
> 全 PASS（Jobs12039348）、L16 单 rank standalone PASS（Job12039398）、L8
> 2-rank grid(2,1,1,1)/4-rank grid(2,2,1,1) batch vs single maxdiff0
> （Jobs12039448/12039502）；本地 88 tests OK。详见
> `logs/v20261227104000.txt`。

> 2026-12-27 §4.E-2/3 warm start 批量化 + env 别名（Jobs12040100/12040412）：
> plain c64/c128 multi-RHS 支持初值 odd 块/初始收敛 0 迭代冻结/generic serial
> 初值拷贝修复，按 rhs_tile 分块 warm（mixed 仍 cold，MG fused cold
> fail-closed）；`PYQCU_CLOVER_BISTABCG_MIXED`/`PYQCU_MG_FINE64`/
> `PYQCU_MG_COARSE_C64` 兼容别名。L8/L16 单 rank B=18 maxdiff0、its 降低、
> 零迭代全0、alias maxdiff0 全 PASS；生产库 1588533B sha `43568ff3…`（host
> `afe8c283…`、qsw.py `fca23e08…`、mrhs.py `ae023a43…`）；详见
> `logs/v20261227105500.txt`。

> 2026-12-27 §4.E-5 ABI 行为审计：补齐 `qsw_abi.h` 3 个缺失声明后 header 64 ==
> ctypes _SIGNATURES 64；逐组审计 Init/End、Wilson、Clover/multi-RHS
> (n_rhs/rhs_tile/warm/mixed)、MG、Legacy-MG(levels2/outer fail-closed/mixed)、
> Strict(N/A)/扩展/CUDA(N/A) 行为与 fail-closed 口径；明确保留未闭合项（非均匀
> 默认逐 RHS 原生、levels>2/非FGMRES outer、facade coarse_assets/上游差分、
> L16 batch 性能）。无二进制变更（1588533B sha `43568ff3…`）；详见
> `logs/v20261227110000.txt`。

> 2026-12-27 L16 单 rank MG batch 粗层闭合（Jobs12041388/12041636/12041956/
> 12042268/12042345）：单 rank uniform coarse 改原生逐 RHS BiCGStab（多 rank
> 不变），coarse 11.93→0.148s（80.6×）、batch 19.27→7.51s（2.57×，per-RHS
> 0.94s 优于单源1.24s）；L8 B=18 全 PASS；循环重排负结果16.76s已回退。生产库
> 1588537B sha `61159d35…`（host `fe777641…`）；详见
> `logs/v20261227112500.txt`。

> 2026-12-27 §4.E 未闭合项审计收束（无库变更）：逐路径确认 plain `done[r]`、
> mixed `active[r]`、wide-MG `conv[r]/est_done[r]` 与 coarse batch tol
> allreduce 的 per-RHS 冻结/收敛契约；facade `coarse_assets` 与上游 native
> 不消费语义一致（qsw fail-closed，torch 透传）；详见
> `logs/v20261227113000.txt`。

> 2026-12-27 L24-stab88 完整矩阵生产实测（48 核组，grid(6,1,1,8)，真实 L24
> LIME）：point/wall/laplace-eigen × MG/mixed 共 6 场景全部通过（48/48 rank
> st=0、conv=1、finite=True、真残差 fail-closed）；MG prod_total 45.683/46.986/
> 48.498s（solve 33.577/33.787/37.100s、per_src 2.798/2.816/3.092s；point/MG
> ≤47.492s AC9R 基线）；mixed solve 83.754/96.254/103.414s、total 98.452/
> 113.639/119.957s；laplace-eigen 由 48-rank 10×0.12 Stout 提 t=0 空间规范 +
> 单 rank native Laplacian plain Lanczos 求最低本征对（λ=7.657117468309e-02，
> true_res=6.608e-7，310 it）。生产库不变 1588537B sha `61159d35…`；详见
> `logs/v20261227122100.txt`。

> 2026-12-27 L32 48 核组非均匀实测（grid(4,2,2,3)，T parts[24,24,16]）：
> laplace-eigen 源由 48-rank 10×0.12 Stout 提 t=0 空间规范（Job12045620
> load8.366/stout10.406/boxes16/unitarity2.890e-10）+ 单 rank native
> Laplacian plain Lanczos（Job12045731 λ=7.155126440142e-02、true_res
> 8.950e-6、400 it/401 mv、total56.592s）；MG point Job12045361 solve217.645s
> per18.137s prod249.540s、wall Job12045802 solve208.052s per17.338s
> prod242.198s、laplace Job12046109 solve236.709s per19.726s prod269.178s
> （48/48 rank st0 finite conv1；laplace true_rel max1.214e-8 略高于1e-8）。
> mixed：point Job12046282 solve226.216s per18.851s total254.183s
> max_true_rel4.748e-9；wall Job12046489 solve220.841s per18.403s total246.625s
> max_true_rel4.934e-9；laplace Job12046764 solve247.384s per20.615s
> total272.145s max_true_rel4.900e-9；laplace/MG 以 MG_TOL=5e-9 重跑
> Job12047196 true_rel max5.289e-9、solve249.853s、prod281.746s、its80x8+
> 66x4 全部通过；L32 MG 与 mixed 总时长基本持平（1.01-1.02×）；详见
> logs/v20261227125900.txt。

> 2026-12-27 §4.F 顶层 PyQCU 全接口/全数值兼容层（`logs/v20261227144300.txt`）：
> 新增 `pyqsw/{cann,api,lattice,tools,smear,solver,torch}` 与 `production.py`
> （87 辅助、HDF5 schema 保持上游），顶层 103 lazy exports 全解析；五大四阶段
> 门面增 SW `backend='qsw'`；torch 4^4/L8 差分 exact、mrhs Torch 四组合 diff0/
> report 一致；本地 95 tests OK（1 skip）、C4 278/278；SW 随机 L8/L16
> matvec/lap/eigen diff ~1e-14/1e-15；L16 mrhs mixed mass0.1 PASS；物理 L24
> Job12050807 顶层 production+stout+matvec+mrhs MG 12 源 total72.870s solve51.743s
> rel≤5.163e-9 all finite；SWPyTorch torch 参考 Stout 已由 NumPy fallback 修复，
> `applyPlanQcd` C ABI 已补齐（`swg++ -std=c++17` 编译 C++ greedy 规划器，SW
> Job12053064 固定 12 例/`_native.plan` 3/3/随机 120/120/数值 44/44 PASS），
> 仅余既有 C 性能边界。

> 2026-12-27 §4.F `applyPlanQcd` C ABI 闭合（`logs/v20261227151000.txt`）：
> 将上游 `plan_core.cpp`/`apply_plan.cpp` 移植为
> `cpp/einsum/src/{plan_core.cpp,sw_plan.cpp}` + `include/einsum_plan.h`；
> `make.sh` 用 `swg++ -std=c++17` 编译主核 C++ 规划器；greedy path/cost/largest
> 与 Python `contract_path(optimize='greedy')` 一致；非 greedy/内存受限请求
> 返回非 0 回落 Python；本地临时 dylib 500 随机差分 PASS；SW 计算节点
> Job12053064 固定 12 例 + `_native.plan` 3/3 + 随机 120 例 + 数值 44 例全 PASS；
> 本地 C4 278/278 保持。

> 2026-12-27 qsw Legacy-MG facade `outer='fgmres'` 闭合（`logs/v20261227152500.txt`）：
> `pyqsw.qsw.mrhs._qsw_legacy_mg_outer_words` 编码 SW C 外层字；`bicgstab` 保留
> 历史默认（raw0/pre2/post20），`fgmres` 写 `FGMRES|MR|encode_mu_post` 位布局，
> CA-GCR/Chebyshev/levels>2 继续 fail-closed；新增本地单测。SW L8 Job12053656：
> 同参 bicgstab vs fgmres maxdiff0、its2/2、rel5.629e-6、finite；fgmres 默认
> pre0/post20 its2 rel1.102e-5；CA-GCR 触发 NotImplementedError；总12.284s PASS。

> 2026-12-27 L32 nonuniform MG batch fused Schur 优化（`logs/v20261227155400.txt`）：
> 根因 `dslash_fuse_ok` 的 Gy=Gz=1 限制使 L32 grid(4,2,2,3) 的 post-smoothing
> 退回逐 RHS 标量 `wide_mg_schur_raw`；`dslash_batch_p2_c64`/
> `dslash_halo_phase1_c64` 已支持任意 4D 分块与 fused Clover。
> `cpp/qsw/src/qsw_host.c` 新增 `dslash_batch_fuse_ok`（batch LDM
> rows=12*B+21+72、tz 容量判定）并入 `wide_mg_schur_batch_raw`（旧 fuse 条件
> 保留），`spawn_dslash_batch_c64` 补 `gauge_time_cache`。2-iter profile
> Job12054043→12054393：post3.171→2.491s、solve6.033→5.327s、true_rel 逐项
> 一致；L32 point/MG 12 源生产 Job12054519：its 不变、true_rel 不变
> （≤5.426e-9）、solve217.645→180.158s（-17.2%）、prod249.540→211.077s
> （-15.4%，1.182×）、48/48 st0 finite，MG 相对 mixed point（254.183s）
> 1.204×；最终库 1588580B sha `b60743fd…` smoke Job12054965 post2.474s/
> solve5.345s 同残差；备选 grid(16,1,1,3)/factors(2,4,4,4) Job12054767
> 2-iter solve4.462s（-16.2%）待全收敛验证。

> 2026-12-27 16:00 L32 batch fused Schur 优化 L8 多 rank 回归
> （`logs/v20261227160000.txt`）：L8 4-rank grid(2,2,1,1) qsw Legacy-MG
> mrhs facade（mixed c64 fine, mg_grid(2,2,2,2)，2 随机源）Job12055290：
> batch B=2（新 fused batch 路径）vs 单源 B=1 maxdiff=0.000e+00、
> its[1,1]、rel1.02e-7/1.01e-7、finite=True、ok=True，最终库 sha
> `b60743fd…`。

> 2026-12-27 16:25 L32 v8 Gy/Gz 扩展 + 备选网格全验证
> （`logs/v20261227162500.txt`）：`dslash_v8_p1/p2_c64` 补齐 Gy/Gz compact
> halo，host/slave 解除 Gy=Gz=1 限制；L8 4-rank Gy=2 Job12055964、Gz=2
> Job12056009 batch vs single maxdiff0/its[1,1]/rel1.01e-7/finite；L32
> grid(4,2,2,3) 2-iter profile Job12056033 post2.474→1.155s、solve
> 5.345→4.000s；全生产 point/MG 12 源 Job12056115 its/true_rel 逐项一致
> （≤5.426e-9）、solve133.706s（-25.8% vs 无 v8 180.158s）、prod166.186s
> （-21.3% vs 211.077s）、per11.142s、48/48 st0 finite，对 mixed point
> 1.529×（prod）/1.692×（solve）；库 1588636B sha `a5a3c1a8…`。
> 备选 grid(16,1,1,3)/Tparts[24,16,24]/factors(2,4,4,4) 全生产
> Job12055593 solve156.634s/prod193.671s/48 rank st0 finite/true_rel
> ≤5.745e-9，v8 后 slower，保留备选。

> 2026-12-27 16:41 L32 wall/MG v8 全 12 源生产验证 Job12056638
> （`logs/v20261227164100.txt`）：its 与基线一致 [63,63,60,...]、conv全1、
> true_rel 逐项一致（max7.898e-9）；solve126.298s（基线208.052s，-39.3%）、
> per10.525s、check10.932s、prod158.790s（基线242.198s，-34.4%）、
> raw169.722s，48/48 st0 finite；对 mixed wall 1.553×/1.748×；库 sha
> `a5a3c1a8…`；L32 laplace/MG v8 复测见后续 Job12061681。

> 2026-12-27 17:12 PyQCU CLI/self-test 接口补齐（`logs/v20261227171200.txt`）：
> 新增 `pyqsw/_selftest.py`（torch/qsw 层独立残差、lattice/MPI/rank 契约、
> native 库路径校验），重写 `pyqsw/__main__.py`（`--selftest [--json]
> [--lattice]`、`collect()` 依赖/backend 状态、兼容旧 `--version/--json`）；
> 修复 SWPyTorch 无 LAPACK 时 `torch.linalg.det` 报错（lattice/torch_backend
> 显式 3×3 余子式）。本地 99 tests OK（1 skip）；SW Job12057405 修复前
> torch FAIL/qsw PASS；Job12057891 复测 torch PASS（its87/rel1.234e-6/
> 5.301s）与 qsw PASS（its14/rel3.816e-7/0.269s），overall PASS。

> 2026-12-27 17:23 上游 mrhs batch 后端契约测试移植
> （`logs/v20261227172300.txt`）：`test_pyqcu_compat` 新增 torch batch vs
> single 契约（outer=fgmres、smoother=mr、mu_pre0/mu_post20、standalone/
> levels2 MG），独立残差/相对差/报告字段全部 PASS；本地 99 tests OK
> （1 skip）。
> 2026-12-27 PyQCU 公共接口/数值契约收尾（`logs/v20261227180000.txt`）：
> torch_backend 改用 `pyqsw.api` 类型消除镜像类，修复 `TorchLinearOperator`
> 门面指向、torch solver 上游签名与 `tools.vdot` 钩子，新增 `_gmres`/
> `_laplacian_eigen`/`_legacy_multigrid` 兼容 shim 与 LegacyMultigrid `with`
> 生命周期；mrhs torch 路径保留对象身份/动态查找/`PYQCU_PROCESS_GRID` 固定并
> 兼容 close/end；修复 production/multigrid 残留 pyqcu 导入。公共 `__all__`
> 与签名审计与上游一致；上游公开契约测试适配运行绝大多数 PASS（其余仅
> CUDA/KUPL/strict-MG/fixture N/A 或测试字符串改写）；本地 101 tests OK
> （1 skipped）。
> 同日 SW mpi4py 兼容修复：SWPyTorch 下 torch 后导入 mpi4py 原生扩展段错误
> （faulthandler 定位 `_mpi_compat.py:16`），`_mpi_compat.py` 在 sw_64 默认跳过
> 真 mpi4py 改用纯 Python/共享文件 fallback（`PYQSW_USE_MPI4PY=1` 可覆盖，
> 本机仍用真实 mpi4py）；新增 fallback 回归。重传后 SW Job12060208 selftest
> PASS（torch its87 rel1.234304e-6 5.294s；qsw its14 rel3.816238e-7 0.316611s；
> overall PASS/EXIT_CODE=0）；本地 102 tests OK（1 skipped）。
> 2026-12-27 torch MPI 分布式契约收尾（`logs/v20261227183200.txt`）：
> `torch_backend` 复用 shared `_mpi_roll` 上下文并自动在 MPI 多 rank 下激活
> halo 上下文，包装 Hopping/Operator 构造与 matvec；LegacyMultigrid 使用
> MPI COMM_WORLD/give_grid_size；归约回退 MPI COMM_WORLD；BiCGStab/CG driver
> 改用 shared `norm_many`/`vdot`/`vdot_many`/`norm`（批量 6 次/scalar 10 次
> collective 回归）。上游 torch MPI 测试本地 1/2/4 rank 非 strict 6 项全 PASS；
> 本地 103 tests OK（1 skipped）；SW Job12061329 selftest PASS（overall PASS/
> EXIT_CODE=0）。
> 2026-12-27 L32 laplace/MG v8 全 12 源生产复测（`logs/v20261227185000.txt`）：
> 重生成 eigen 资产（Job12061561 48-rank Stout boxes load8.274+stout10.459s、
> boxes16/unitarity2.890e-10；Job12061617 Lanczos 400 it λ=7.155126440142e-2、
> res8.950e-6、56.296s）；Job12061681 48 核组 v8 MG_TOL=5e-9 fresh cache：
> 12 源 its=[80×8,66×4]、conv全1、true_rel max5.289e-9 与基线逐项一致、
> 48/48 st=0 finite，solve148.932s/prod179.981s（基线249.853/281.746s，
> -40.4%/-36.1%，1.677×/1.565×；对 mixed laplace 1.661×/1.512×）；L32 48 核组
> point/wall/laplace 矩阵与 v8 复测闭合。
> 2026-12-27 负结果（`logs/v20261227191500.txt`）：解除
> `null_schur_solve_round_v8_c64` Gy=Gz=1 门禁对 L32 E4 无收益（null15.064s
> vs 基线14.852s；prod181.671s vs179.981s +0.94%；8 lanes 空闲一半/带宽翻倍），
> 已恢复生产库 sha `a5a3c1a8…` 与原门禁，不纳入代码。
> 2026-12-28 新任务书：当前活动任务书迁移至 `logs/v20261228.txt`（`logs/v20261227.txt`
> 归档）；§4 未闭合项/缺口全部标记【必须全部完成】（本地参考工作流、native
> Legacy-MG levels>2/CA-GCR/Chebyshev/coarse_assets、非均匀 coarse fused/混合性能/
> L32 null、L48 全矩阵、真实 SWPyTorch L16 B1/B3/B5、einsum C 性能边界、私有模块
> 与测试 harness、LDM KPI 审计）；§5 仅保留已明确 N/A/弃用项（strict-MG、CUDA/KUPL
> 等）。监控已按新任务书重新派发（100s 会话级 + 独立守护 PID 43006）。

> 2026-12-27 G7 私有模块/CLI/测试 harness 收口（`logs/v20261227233500.txt`）：
> 上游非 strict 私有 solver/dslash 模块路径全部可导入并委托实现（公共入口
> 保持对象身份；`_laplacian_eigen_mpi` 真实域分解 Lanczos 通过单/2-rank 4^3
> 验证）；strict `_multigrid_core`/`_strict_galerkin` 可导入但 fail-closed 抛
> NotImplementedError（N/A）；LegacyMultigrid hook monkeypatch 契约验证通过；
> CLI `--version` 统一为 `pyqsw <version>`，collect 显式输出 N/A kupl/cuda 字段；
> 新增 `pyqsw/testing/simple` 最小 fixture 与 worker 原子发布/集体失败辅助。
> 适配上游测试：multigrid_api 4P/4S、cli_selftest 25P/2S、api_contract 6P/1S、
> lime_slab 3P、mpi_worker 3P、mpi_failure 2 rank 各 3P、tilelang 6P、
> mg_cache_reuse2 11P/5S。本地套件 107 tests OK（1 skipped）。

> **2026-12-28 G2 原生 Legacy-MG 扩展收口**（`logs/v20261228022300.txt`）：
> `cpp/qsw` 实现 levels 2..5 递归多级 transfer/V-cycle（动态 `e`）、通用 coarse
> apply/BiCGStab、FGMRES/CA-GCR outer、MR/Chebyshev smoother、outer mode 位编码与
> 新 ABI `applyMultigridBuildTransitionNullVectorsQsw`；非法组合与 levels>2 mixed
> precision fail-closed，多 rank levels>2 in-run 构造要求 cached transitions。
> `mrhs`/`_legacy_mg_cache` 消费全局/ranked-slab/mapping cached assets 并逐 transition
> 校验形状/identity（`legacy_mg_cache_shapes(..., transition=k)`；transition-0 hash
> 兼容）。SW 证据：L8 Job12079537 原生 L3 FGMRES/CA-GCR/Chebyshev/cache（diff0）及
> Torch cached L3 vs 原生 diff9.130e-13 relnorm1.743e-15；L16 Job12079909 原生 L3
> FGMRES/CA-GCR diff7.731e-10/Chebyshev diff2.669e-8/cache diff0，本地 Torch
> uncached vs 原生 maxdiff8.803e-9 relnorm4.217e-12，Torch CA-GCR vs 原生 maxdiff
> 8.191e-9 relnorm3.923e-12，Torch cached parity（原生 assets）vs 原生 maxdiff
> 1.472e-14 relnorm7.052e-18，L8 Torch cached vs uncached diff7.510e-9 relnorm1.434e-11。
> SWPyTorch 大 complex128 `torch.sum` >32k bug（49152 -> ~1e40/NaN、vector_norm
> 0）与无 LAPACK inverse 已用分块归约（`cann.sum_chunked`/`_safe_sum_flat`）与
> 分块64 Faddeev inverse+有限性校验修复。本地套件 111 tests OK（1 skipped）；远程
> 生产库 sha `8ab0377d...`。

> **2026-12-28 G3.1 非均匀全 RHS fused allgatherv 收口（负结果回退）**：
> `applyMultigridACoarseSolveBatchQsw` 实现 opt-in `MPI_Allgatherv` 变长全 RHS 路径；
> L16 6-rank Job12081114 / L24 6-rank Job12081538 / L32 12-rank 2节点 Job12081610
> A/B：hostallgatherv 与 hostfused 逐位一致 diff0，vs native maxdiff 3.769e-13/
> 1.099e-12/5.452e-13，its[2×8]/conv全1/finite 一致；耗时 native 1.936/11.547/
> 14.448s vs hostfused 2.215/23.071/36.851s vs allgatherv 2.221/23.101/36.888s
> （比 native 慢+14.7%/2.00×/2.55×），保留默认逐 RHS 原生并回退补丁；恢复生产库
> 1,614,911 B sha `8ab0377d...`；详见 `logs/v20261228024200.txt`。

> **2026-12-28 G6 pyqsw.einsum A/B 收口**：Job12082004 单 rank SW 13 类代表性
> A/B（固定 seed/dtype/dp/交错中位数）全部正确（diff≤2.05e-12）且快于
> opt_einsum：目标 GEMM/链式/批量/外积/逐元素/归约 2.30–178.25×；trace/diag/
> transpose 512² 小算子 1.15–1.27×（<1ms Python/规划开销边界记录）；历史生产
> GEMM 45–1141× 保持；C4 278/278 PASS；无 C 代码改动；生产库 sha `8ab0377d...`；
> 详见 `logs/v20261228030200.txt`。

> **2026-12-28 G8 LDM/资源利用 KPI 审计收口**：远程 ldmreport 验证
> qsw_ldm_pool225024B/private225088B≤256KiB（swld251656B）；逐项审计 active LDM
> 内核（tiled/mr/halo/batch dslash、Clover make/apply、Stout、Gauss、MG
> transfer/ortho/coarse/coarse-wide/tagged/v8/SoA）池使用/动态 tile/回退/几何约束；
> 汇总既有 KPI（DMA28.54/43.61/23.89GB/s、116.85GFLOPS、L24 Job11896528
> spawns974/p1-p2/MPI、L24/L32 生产）；无 C 代码改动，生产库 sha `8ab0377d...`；
> 详见 `logs/v20261228030800.txt`。

> **2026-12-28 G1 本地参考工作流收口**：本地保密 adapter（忽略、不入库/不上传）
> 完成配置默认加载、dry-run 规划、CPU smoke 流程并用 `pyqsw.einsum` 校验 Gram/
> contraction/往返误差；公开树新增可选去敏测试
> `test_local_reference_workflow_optional_contract`（env
> `PYQSW_LOCAL_WORKFLOW_PLUGIN`，缺失时 fail-closed skip）；公开文件无保密内容；
> 本地 112 tests OK（2 skipped）；生产库 sha `8ab0377d...` 不变；详见
> `logs/v20261228031100.txt`。

> **2026-12-28 G3 收口（G3.2 正结果 / G3.3 负结果回退）**：G3.2
> `applyCloverWideMgFgmresBatchQsw` 默认分块（n_rhs<=8 直通；9..16 tile=8；
> >16 tile=4；env 可覆盖）L16 6-rank 4.019→3.162s（Job12090394/12090627，
> 最终 Job12093850 3.293s，1.271×），L24 6-rank 26.484→19.315s（Job12092238/
> 12092045，1.371×；compare Job12092359 maxdiff5.466942e-12 rel4.210767e-14），
> L32 48-rank grid(4,2,2,3) 9.940→6.734s（Job12093200/12093291，1.476×；
> compare Job12093400 maxdiff2.469821e-11 rel3.691782e-14），its/conv/true_rel/
> finite 保持。G3.3 批量 c64 null 求解逐位 maxdiff0，但 L32 真实 LIME
> null14.9144–14.9146→14.9023–14.9030s（-0.08%），E=8 更慢（base13.93–14.08s/
> batch16.25–16.40s vs E4 9.2s），nv_iters=0 Job12091682 0.273s 证明内层 S
> matvec 主导；G3.3/debug 回退。最终源码 sha `9a6dd30c…`，远程库 1,614,911 B
> sha `3eca94ab…`；本地 112 tests OK（2 skipped）；详见 `logs/v20261228100600.txt`。

> **2026-12-28 G5 真实 SWPyTorch L16 2-MPE 收口**：Torch `inverse()` 快速路径修复
> （整批 linalg.inv/整批 Faddeev 有限优先，仅非有限回落 chunk64）使 B5/B1 构建
> 配额可控。B5 Job12095591 x/t-split 8/8 方法 maxdiff0/rel0/finite（x total236.2s、
> t total233.7s）；B1 Job12099065 用 G2 L16 parity assets 按 x-split 切片
> （CONSTRUCT59.1s/INIT0.04–0.23s/SOLVE371.64s、it2、双 rank rel3.818823e-5、
> finite/PASS）；B3 Job12099543 L16 coarse8^4 256-probe 子集 MT_FAST27.56–27.70/
> MT_SLOW46.27–46.42/MT_BATCH20.03–20.14s，maxdiff0/Galerkin0/SHA751a9192…/
> 双 rank PASS。C 代码未改；本地 112 tests OK（2 skipped）；生产库 sha
> `3eca94ab…`；详见 `logs/v20261228115500.txt`。
