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
| Laplacian | 3D、MPI | PARTIAL | grid[3]=1 支持；time-split grid 返回 unsupported（test_new_abi time grid laplacian=1.0） |
| Stout/Gauss | 单/多 rank | OK | LDM内核；多rank ghost halo；L24/L32/L48生产Stout验证 |
| Clover make/inverse/apply | c64/c128、单/多rank | OK | block-diag compact；multi-rank direct_out 消除 clover_ext；L48 setup验证 |
| Clover dslash/Dirac/reconstruct | S_p 契约 | OK | Schur 契约对齐、warm start params[57]、真残差 fail-closed |
| Clover BiCGStab/multi-RHS | fused mrhs、混合精度、批处理 | PARTIAL | 单RHS c64 混合 c128 残差修正 + site-major compact Clover（L24 solve 29.926s，相对 c128 49.365s ≈1.65×）；multi-RHS 顺序调用未共享批处理 |
| base MG transfer/coarse/wide/A-coarse solve | LDM+MPI halo | IMPL | 核心内核实现并通过小格点/2-rank 验证；已接入新两层 Clover MG FGMRES；wider halo/邻块缓存优化待重连验证 |
| Strict-MG restrict/prolong/coarse/onsite/join/prepare/reconstruct/fine MATPC | MPI、递归 | IMPL | 内核+多rank halo实现；上游 strict 1/2/4-rank 通过；缺生产级资产 |
| Strict Init/End/VCycle/FGMRES | 递归、FGMRES | IMPL | 已实现并小格点验证；尚未驱动 Clover 生产 |
| Clover MG lifecycle/preconditioner/multi-RHS | 真 coarse MG、fine64/coarse_c64、MR/FGMRES | PARTIAL | 新增真两层宽33点 MG FGMRES（小格点 c128 13it/rel6.6e-11、2-rank13it/7.36e-11）；L24 E2/E8 原型正确但 setup/迭代开销大；lifecycle 旧入口仍回退 BiCGStab |
| local/transition stencil builder | GPU windowed/colored、多rank | IMPL | 新增分布式 tagged 33-run Galerkin builder（确定性全局tag+Cholesky demux，单/2-rank 与旧精确 builder rel~1e-15 c128）；L24 E2 实测匹配旧 builder，去重/性能优化待验证 |
| null-vector builder/block CGS2 | 逆迭代/正交化 | PARTIAL | 小测试通过；新 MG 原型用随机 block-orthonormal，生产级逆迭代/批处理 null 加速待完成 |
| 混合精度/coarse c64/fine64 | c64 Krylov+c128 reliable residual、coarse c64 | PARTIAL | C opt-in 混合驱动（c64解+c128残差修正）L24验证≈1.65×；MG 尚无 fine64/coarse_c64 生产资产 |
| tuning/cache/runtime knobs | solver/MG tuning cache | PARTIAL | 无 tuning cache；仅混合驱动 env 容差旋钮 |
| 多rank Stout/Clover halo | kernel内GPU halo | PARTIAL | host扩展ghost（direct_out消除clover_ext），无通信重叠 |
| L24/L32/L48 性能同步 | AC9R stab88参考 | GAP | L24混合仍远慢于AC9R；L32/L48按L24门禁冻结 |

## torch-qcu → torch-qsw

`pyqsw/qsw/torch_backend.py` 目前是精简参考子集（约613行）。

| 上游 torch-qcu 模块 | torch-qsw 状态 | 缺口 |
|---|---|---|
| Wilson dslash/Schur/BiCGStab/CG | OK（基础） | SWDNN=OFF/SWT_BLACKLIST 下 eager参考 |
| Laplacian | OK（基础） | 参考算子 |
| Clover make/inverse/apply/split | OK（基础） | Faddeev–Leverrier inverse、parity split |
| Stout smear | OK（基础） | 缺 Wuppertal smear |
| 分布式 rollout/MPI context/linalg helpers | MISSING | 无多rank torch上下文/块批点积 |
| multigrid/Strict-Galerkin/hierarchical tools | MISSING | 无 build_strict_galerkin、层级/MG模块 |
| mixed/block Krylov、GMRES、CA-GCR、CACG、two-stage、Lanczos、multishift、eigen | MISSING | 仅基础单源 BiCGStab/CG |
| matul/einsum/tuning/session utilities | MISSING | 无矩阵乘/tuning辅助 |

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
