# AGENTS.md — pyqsw.qsw

`pyqcu.qcu` 的 SW 移植（参考 `refer/git-rep/PyQCU/cpp/cuda/qcu`）。当前实现：

- 单 rank 与 MPI 四维进程网格多 rank：compact-parity Wilson hopping/dslash、
  奇偶 Schur Wilson BiCGStab/CG、3D Laplacian（plan -2）、确定性高斯 SU(3) 规范场
  （plan -1）、Stout 涂抹、Clover 构造/求逆/Dslash/Dirac/BiCGStab/prepare/reconstruct/
  multi-RHS；
- 多 rank Stout/Clover 由 host extended ghost halo 支持；Strict-MG 全部 parity
  hopping/prepare/reconstruct/matpc 与 VCycle/FGMRES 支持多 rank（host boundary
  halo exchange + 全局点积）；MG restrict/prolong rank-local，coarse dslash/wide
  与 null-vector builder 也支持多 rank（host extended ghost/boundary 修正）；
- `cpp/qsw` 为对应 SW64 从核后端（LDM/DMA 高带宽内核 + SW-MPI 多 rank）；`torch_backend.py`
  提供相同算子的 torch 参考基线（含 Wilson/Clover 求解器、Clover 构造/求逆/Dslash、
  Stout）。

## 文件

| 文件 | 说明 |
|---|---|
| `define.py` | 扁平 ABI 常量与 `make_params` / `make_argv` / 边界相位编解码（plan -2 Laplacian 允许 `T=1`；`make_argv` 含 `sigma`、`csw`） |
| `qsw.py` | ctypes 桥：加载 `cpp/qsw/libpyqsw_qsw.so`（`PYQSW_QSW_LIB` 可覆盖），暴露全部 `*Qsw` 与 `*Qcu` 兼容别名；支持 NumPy 与 CPU torch 张量地址 |
| `reference.py` | 纯 NumPy 布局转换、Wilson hopping、Laplacian 参考 |
| `torch_backend.py` | 同环境 `torch-qsw` 参考/性能基线：Wilson dslash + Schur 求解器、Clover make/add_I/cut_I/inverse/give/split/qcu_clover_dslash_reference、Stout smear（full/compact）；注意 SWPyTorch 需 `SWDNN=OFF` + 全量 `SWT_BLACKLIST` |
| `AGENTS.md` | 本文件 |

## ABI 与布局

- `params int32[58]`、`argv real[8]`（c64→float32，c128→float64）、
  `set_ptrs int64[101]`（槽 100 边界相位位掩码；普通状态槽 `_SET_INDEX_` 仅 0..29，
  30+ 保留给 MG 资产；applyInitQsw/applyEndQsw 越界或空指针返回 invalid，并在
  stderr 打印 upstream 兼容诊断（reserved for multigrid assets/outside set_ptrs/
  pointer is null）；Strict Init/VCycle 的 allocated_bytes 指针必须非空）。
- 规范场 `[2,3,3,4,X,Y,Z,T/2]`；单奇偶费米子 `[4,3,X,Y,Z,T/2]`；求解器整体费米子
  `[2,4,3,X,Y,Z,T/2]`（偶/奇 parity 块）；单 parity Clover `[4,3,4,3,X,Y,Z,T/2]`；
  Laplacian 场 `[3,X,Y,Z]`、规范场 `[3,3,3,X,Y,Z]`（plan -2，`T=1`）。
- 裸 hopping：`H psi(x)=Σ_μ[(1-γ_μ)U_μ(x)psi(x+μ)+(1+γ_μ)U_μ(x-μ)^†psi(x-μ)]`；
  `_PARITY_` 为目标 parity，输入块为互补 parity。
- Wilson 求解器：`M=I-κH`，奇偶 Schur `S=I-κ²H_oe H_eo`、
  `b__o=b_o+κH_oe b_e`、`x_e=b_e+κH_eo x_o`。
- Laplacian：`6ψ-Σ_d[U_d(x)ψ(x+d)+U_d(x-d)^†ψ(x-d)]`。
- Stout：`applyStoutSmearQsw(gauge_out,gauge_in,set_ptrs,params,nstep=1,rho=0.12,dir_ignore=4,staple_convention="quda")`，
  compact 规范场输入/输出；QUDA 或 legacy staple convention；`dir_ignore` 0..3 保持该
  方向链接不变；`staple_convention` 支持字符串或 0/1。
- Gauss：`applyGaussGaugeQsw(gauge,set_ptrs,params)`，使用 `argv[2]=sigma`、
  `params[52]=seed`，写 compact 规范场；`sigma>=0`，`sigma=0` 精确单位阵；多 rank
  按全局坐标确定性生成。
- Clover：
  - `applyCloverQsw(clover,gauge,...)` 输出 `A=I+T`（不含单独返回 T）；
  - `applyCloversQsw(clover,clover_inv,gauge,...)` 输出 A 与 A^{-1}；
  - `applyCloverDslashQsw(out,src,gauge,...)` 输出 `A^{-1} H src`；
  - `applyDslashQsw(out,src,gauge,clover,...)` 输出裸 hopping 后再乘给定矩阵；
  - `applyCloverDiracQsw(out,in,gauge,Aee,Aoo,Aee_inv,Aoo_inv,...)` 整体场
    `[2,4,3,...]`，实现 `out_e=A_ee in_e-κH_eo in_o`、`out_o=A_oo in_o-κH_oe in_e`；
  - `applyCloverBistabCgQsw` 解全 Clover 系统（默认对称奇 Schur
    `M_sym=I-κ²A_oo^{-1}H_oe A_ee^{-1}H_eo`，右端 `A_oo^{-1}b__o`，重构
    `x_e=A_ee^{-1}(b_e+κH_oe x_o)`；解后全场 `||Mx-b||` 真残差验收，
    阈值 `max(atol,2048ε_f32/128ε_f64)*max(||b||,1)`，失败打印 true residual
    并返回 internal）；`params[57]` 非零用 `fermion_out` 的 odd 块作 warm start
    初值（`r=rhs_sym-M_sym x_o`，初值已收敛则 0 迭代）；`getCloverBistabCgIterationsQsw`
    返回迭代数；
  - `applyCloverBistabCgDslashQsw` 应用目标 parity `p` 的 Schur complement
    `S_p = A_p in - κ² H_{p,1-p} A_{1-p}^{-1} H_{1-p,p} in`（读 `clover[p]` 与
    `clover_inv[1-p]`；与上游 KUPL/torch `matvec_parity` 一致），内部求解器
    仍用 `M_sym=A_oo^{-1}S_o`；
  - `applyCloverBistabCgPrepareQsw(compact_rhs,full_rhs,...)` 计算
    `b__o=b_o+κH_oe A_ee^{-1}b_e`；
  - `applyCloverBistabCgReconstructQsw(full_out,full_rhs,target_odd,...)` 重构整体解。
  - 所有 Clover/Stout 入口要求当前 `_SET_INDEX_` 槽已 `applyInitQsw`；native 多 rank
    暂返回 UNSUPPORTED。

## 多 rank 协议

- 每个 Python 进程 = 一个 MPI rank；`_LAT_*` 为 rank-local 格点尺寸（偶数），
  `_GRID_*` 为四维进程网格（乘积 = `MPI_COMM_WORLD` size），`_NODE_RANK_/_NODE_SIZE_`
  为 MPI rank/size；rank 线性化 x 最慢、t 最快。
- rank-local 场是全局 compact 场切片 `(cx*lx,cy*ly,cz*lz,ct*(lt/2))`；dslash/Laplacian
  halo 交换；求解器点积 `MPI_Allreduce`；Gauss 每个 rank 按全局坐标独立生成，无通信。
- SW 上 Python 必须由 `bsub` 直接作为 MPE 任务启动（不要经 shell wrapper）：
  `bsub -o log -q q_sw_expr -shared -akernel -n 4 -cgsp 64 -share_size 2048 python3 script.py`；
  提交 shell 先 source SWPyTorch 两个环境脚本并前插 `PYTHONPATH`。
- `cpp/qsw` 用 `dlopen("libmpi.so.0")` 动态绑定 MPI，不链接 libmpi；从核数学函数链接
  `-lm -lm_slave`（make.sh 自动检测）。

## 测试与基准

- 本地：`python3 -m unittest -q pyqsw.testing.test_qsw`（18 tests；无 SW 库时原生
  smoke 自动跳过；本地 stub 库 18/18 OK）。覆盖布局、Wilson 参考、Laplacian、
  Stout/Clover/Gauss 原生 smoke、torch backend Clover/Stout/solver 与
  Faddeev-LeVerrier 逆矩阵回落。
- 计算节点（SWPyTorch Python 3.10）：
  - Wilson 单 rank Job `11788198`/`11789573`/`11789937`：c128 dslash rel≈1.7e-16、
    c64≈9e-8；4⁴ c128 BiCGStab 22 it 41.7ms vs torch 2668ms（约 64×）；8³×16 dslash
    8.84ms vs torch 1052ms（约 119×）。
  - 多 rank Job `11794086`（2 rank）/`11794187`（4 rank）：dslash c128 rel≈1.7e-16、
    c64≈9.2e-8；BiCG/CG 真残差 rel≈2.5e-11–1.8e-10。
  - Laplacian Job `11795765`（1 rank）/`11795574`（2 rank）：c128 rel≈1.1e-16、c64≈7e-8。
  - Stout/Clover/Clover solver Job `11796968`（1 rank 4⁴）：2³×2 参考 rel≤3e-16；
    c128 Stout ~1.68ms/step、Clover make+inv ~2.3ms、Clover dslash ~2.45ms、
    Clover BiCGStab 7 it rel 6.7e-9 ~18.5ms。
  - Gauss Job `11797197`（1 rank）/`11797374`（2 rank）：幺正误差 c128 6e-14/c64 1.2e-7；
    2 rank 与全局单 rank maxdiff=0。
- 新增 API（2026-12-24 08:35）：`applyCloverBistabCgMultiRhsQsw/Qcu`（planar compact
  批量 Clover 求解，逐 RHS 写 iterations/relative_out）、`applyMultigridRestrictQsw/Qcu`、
  `applyMultigridProLongQsw/Qcu`、`applyMultigridCoarseDslashQsw/Qcu`；本地测试 18 项通过。
- MPI 两级 rank 接口：`mpi_rank()/mpi_size()`/`getMpi*Qsw` 仍为 global
  `MPI_COMM_WORLD` rank/size（PyQCU `_NODE_RANK_/_NODE_SIZE_` 约定）；新增
  `mpi_global_rank()/mpi_global_size()/mpi_local_rank()/mpi_local_size()` 与
  `getMpiGlobalRankQsw/getMpiGlobalSizeQsw/getMpiLocalRankQsw/getMpiLocalSizeQsw`。
  多 rank halo 在 SW-MPI 上按 peer 所在节点自动选择 node-local communicator/local rank
  （核组间）或 COMM_WORLD/global rank（跨节点）。远程验证：4/6 rank 单节点（Job
  11799764/11800720）与 2 rank 跨节点（Job 11800593/11800657，`-N 2 -np 1`）全部通过；
  2 节点上 global=0/1 而 local=0/1（local_size=1），跨节点 dslash c128 rel≈2.1e-16、
  BiCG/CG rel≈7e-11–2.2e-10。
- LDM/DMA 高带宽内核：`cpp/qsw` 使用 96 KiB LDM 池 + CRTS strided DMA 实现 Wilson
  dslash（含单/多 rank phase2、SU(3) 6-complex gauge 还原）、向量更新、共轭点积、
  Clover apply（6×6 block-diagonal 快速路径）、单 rank Laplacian（z-line）、Clover
  inverse（tile Gauss-Jordan）、单 rank Stout（`qsw_stout_ldm.h`：中心 gauge 一次
  72 行 DMA 入 LDM，邻块 9-row 矩阵 DMA 与 staple 缓冲全部驻留 LDM）与单 rank Clover
  构造（`qsw_clover_make_ldm.h`：中心 gauge + plaquette 邻块去重预载 + F-F†/sigma⊗F
  累加及 144 行输出驻留 LDM）；8³×16 c128 dslash 从 ~8.84ms 降至 ~1.65ms（5.35×）；
  Stout 8³×16 c128 75.87ms→32.90ms（2.31×）、16³×32 c128 1365.27ms→525.34ms
  （2.60×，Job 11803140/11803177）；Clover make 16³×32 c128 785.8ms→223.4ms（3.52×，
  Job 11803697/11803814）；Gauss 生成 16³×32 c128 440.58ms→248.33ms（1.77×，
  8³×16 c128/c64 1.70×，Job 11804225/11804332，2 rank 与全局单 rank maxdiff=0）；
  MG coarse dslash 16³/24 等规模 4.55–8.10×、c64 5.41×（Job 11804993/11805079）；
  MG restrict/prolong 3.4–13.5×（Job 11805608/11805740）。至此现有单 rank 算子都已
  LDM/DMA 化。多 rank Stout/Clover 也已支持（host `build_halo_gauge` 扩展 ghost）：
  2 rank x/t Stout maxdiff=0、Clover make maxdiff=0/Dirac rel≤9e-9/solver true_rel
  ≈5.5e-9(c128)、1.6e-7(c64)；L24 6 rank grid `(3,1,1,2)` 初始 Stout 4.50s冷/3.67s热、
  Clover make+inv p0 6.24s/p1 5.53s；优化 interior box 与转换拷贝后（Job
  11807344/11807549）Stout 2.98s冷/2.14s热、Clover p0 3.62s/p1 2.92s（inv≈4-8e-16）；
  Job 11806269/11806416/11806537/11806828/11806662/11806741/11807344/11807549；
  跨节点 2 节点 `-N 2 -np 1`（Job 11807755/11807835）Stout/Clover 全链路同样通过
  （local=0/1、maxdiff=0、solver true_rel 5.5e-9/1.6e-7）；`-N 2 -np 3`（Job
  11809929）6 rank 跨 2 节点 local=0..2/3、global=0..5/6，Stout/Clover make
  c128/c64 maxdiff=0。完整 multigrid、torch-qsw 新算子 SW 基线与 BlendingSystem 待续。
- 未完成：torch-backend 新算子（Stout/Clover/solver）在 SWPyTorch 计算节点的同环境
  基线实测（本地 x86 已验证与 native 逐元素一致；SW 上一次性 torch 探针在创建新
  算子路径时触发过 `malloc error ... -cross size`，需按 blacklist 逐步定位）；完整
  multigrid（build/stencil/solve）；更大规模多节点生产实测；其余 cuTensor/QUDA
  扩展入口与 `refer/BlendingSystem` 本地复现。
- 新增 `applyMultigridCoarseDslashWideQsw`/`applyMultigridCoarseDslashWideQcu`
  （参数 `(out, src, sitting, hop_nn, hop_diag, set_ptrs, params)`；布局 sitting
  `[E,E,X,Y,Z,T]`、hop_nn `[2,4,E,E,X,Y,Z,T]`、hop_diag `[2,2,6,E,E,X,Y,Z,T]`，
  对应 33-point `A_c = sitting + nn + diag`；SW 节点 Job `11811291` rel c128=4.822e-16、
  c64=1.064e-7；本地 23 tests OK、qsw 15 tests）。
- 新增 `applyMultigridACoarseSolveQsw`/`applyMultigridACoarseSolveQcu`
  （`(x_out, b_in, sitting, hop_nn, hop_diag, set_ptrs, params, max_iter=100, tol=1e-6)`
  返回迭代次数；hop_diag=None 表示零对角；SW 节点 Job `11811913`：c128 diag/nodiag
  20 it rel=5.543e-9/1.680e-9，c64 21 it rel=4.058e-7/1.991e-7；本地 24 tests OK、
  qsw 16 tests）。
- 新增 `applyMultigridBuildNullVectorsQsw`/`applyMultigridBuildNullVectorsQcu`
  （`(blocked_out, gauge, clover_even, clover_odd, clover_even_inv,
  clover_odd_inv, set_ptrs, params, E,e, Xf,Yf,Zf,Tf, Xc,Yc,Zc,Tc, nv_iters=1,
  seed=42, nv_tol=1e-2)`；随机列 + Clover BiCGStab + local CGS2 多轮逆迭代；
  SW 节点 Job `11813343` c128 Gram=`6.661e-16`、c64=`6.148e-9`；本地 26 tests OK、
  qsw 18 tests）。
- 新增 `applyMultigridPhysicalProlongQsw`/`applyMultigridPhysicalRestrictQsw`
  （及 `Qcu` 别名；参数指针+`(E,e,Xf,Yf,Zf,Tf,Xc,Yc,Zc,Tc)`；物理坐标 A-MG 传递，
  null blocked 布局/fine 物理布局/shift slot=eo^(tprime&1)；现已复用 Strict-MG
  两 parity LDM/DMA kernel（restrict 用 vec_add_scaled 合并），本地 NumPy 参考与
  伴随性测试通过；SW 计算节点 Job `11817465`：LDM 版 adjoint c128=2.084e-15、
  c64=6.981e-6，finite=True；8³×8→4³×4 E=8 e=12 c128 prolong 2.050ms/restrict
  4.663ms、c64 1.792/4.474ms；旧 Job `11812710` scalar 版 adjoint c128=1.713e-16、
  c64=2.056e-7）。
- 新增 `applyMultigridStrictRestrictQsw`/`applyMultigridStrictRestrictQcu` 与
  `applyMultigridStrictProLongQsw`/`applyMultigridStrictProLongQcu`
  （参数 `(out, in, null_vectors, set_ptrs, params, E,e, Xf,Yf,Zf,Tf,
  Xc,Yc,Zc,Tc, parity)`；Strict-MG 单 parity 传递，fine compact half-site
  `[e,Xf,Yf,Zf,Tf/2]`，null `[E,e,Xf,Yf,Zf,Tf]`，coarse `[E,Xc,Yc,Zc,Tc]`；
  LDM/DMA 从核 kernel 与 scalar 超限回落；本地 `test_native_mg_strict_transfer`
  对照 NumPy 参考与互伴随，全量 27 tests OK、qsw 19 tests；SW 节点 Job `11814566`
  c128 prolong=3.972e-15/restrict=4.278e-14/adj=1.331e-14，c64
  prolong≤2.861e-6/restrict≤1.919e-5/adj≤4.031e-6，finite=True）。
- 新增 `applyMultigridStrictCoarseQsw`/`applyMultigridStrictCoarseQcu`
  （参数 `(fermion_out, fermion_in, links, onsite_pair, set_ptrs, params,
  E, X, Y, Z, T, onsite_index)`；布局 `[E,X,Y,Z,T]` / `[2,4,E,E,X,Y,Z,T]` /
  `[idx,E,E,X,Y,Z,T]`，action 含可选 onsite 与 4 维 forward/backward hopping，
  backward link 在 `q-mu` 转置索引并共轭；`qsw_mg_strict_coarse_ldm.h` LDM/DMA +
  scalar 回落；多 rank 由 host boundary halo exchange 支持（不再 fail-closed）；本地
  `test_native_mg_strict_coarse` 对照 NumPy，全量 28 tests OK、qsw 20 tests；SW Job
  `11815078` c128 err≤2.842e-14、c64 err≤7.689e-6 finite=True，E=8 4³×4
  c128 0.811ms/c64 0.739ms）。
- 新增 `applyMultigridStrictMatPCQsw`/`applyMultigridStrictMatPCQcu`、
  `applyMultigridStrictPrepareQsw`/`applyMultigridStrictPrepareQcu` 与
  `applyMultigridStrictReconstructQsw`/`applyMultigridStrictReconstructQcu`
  （参数沿用上游指针+`(E,X,Y,Z,T,parity)`；Prepare=onsite[1] full→compact 两 parity
  + target 上 base−hop，Reconstruct=opposite onsite + base−hop + join parities，
  MatPC=opposite hop + base−hop；新增 three LDM/DMA templates + scalar fallback；
  多 rank 通过 Strict hop halo exchange 支持；本地 `test_native_mg_strict_prepare_reconstruct_matpc`
  对照 NumPy，全量 29 tests OK、qsw 21 tests；SW Job `11815963` c128 err≤1.146e-13、
  c64 err≤2.158e-5 finite=True，E=8 4³×4 matpc/prep/rec c128 1.016/0.955/0.949ms、
  c64 0.935/0.850/0.879ms）。
- 新增 `applyMultigridStrictFineMatPCQsw`/`applyMultigridStrictFineMatPCQcu`
  （参数 `(fermion_out, fermion_in, gauge, clover_ee, clover_oo,
  clover_ee_inv, clover_oo_inv, set_ptrs, params, parity)`；复用现有 LDM
  dslash + Clover apply：parity 0 依次 `H_{1,0}, A_odd^{-1}, H_{0,1},
  A_even^{-1}`，parity 1 对称奇偶序列，最后 `out = in - κ² vec1`；要求非平凡
  边界相位 fail-closed；本地 `test_native_mg_strict_fine_matpc`，全量 30 tests OK、
  qsw 22 tests；SW Job `11816561` c128 err=1.776e-15/c64=1.198e-6 finite=True，
  8³×16 c128 3.512ms/c64 2.719ms；2-rank grid `(2,1,1,1)` 多 rank 探针
  `probe_qsw_strict_finempi.py`（Job `11834072`）c128 err≤1.831e-15/
  c64 err≤9.541e-7 finite=True，验证 spawn_dslash MPI halo 路径）。
- Clover MG 生命周期与求解入口（2026-12-26 A2 真 Legacy-MG 路由）：
  `applyCloverMultigridQsw`/`...Qcu`、`applyCloverMultigridPreconditionerInitQsw`/
  `...PreconditionerQsw`/`GroupSolveQsw`/`MultiRhsQsw`/`PreconditionerEndQsw`
  （及 Qcu 别名）：levels=2 走 native wide-MG 33-point 引擎与真实 V-cycle
  （复用 `applyCloverWideMgFgmresQsw`/Batch、compact odd Schur、`_MG_LEVEL1_*`、
  set_ptrs[30..33]）；levels=1 保留上游 fine-only reference solve；levels=2 mixed fine64/coarse_c64
  persistent V-cycle 已支持（Job11982447/11982492 L8/L16 ref_rel1.35e-7）；历史 A2 阶段 levels>2/
  CA-GCR/Chebyshev 曾显式 fail-closed（2026-12-28 G2 已解除，见文末 G2 节）；mrhs facade qsw
  Legacy-MG 现支持 `outer='bicgstab'`（历史默认字）与 `outer='fgmres'`（显式
  `FGMRES|MR|encode_mu_post` 位布局，mu_pre 默认 -1/0），L8 等价实测
  Job12053656 PASS（同参 bicgstab/fgmres maxdiff0/its2/rel5.629e-6），
  CA-GCR 当时保持 fail-closed（2026-12-28 G2 已实现，见文末）；`MultiRhsQsw` 按旧 planar `[parity][n_rhs]` 打包/解包，c64 返回 3，
  End 后再调 Preconditioner 返回 2；c64 容差下限 `4*FLT_EPSILON`；
  `verifyCloverMultigridQsw` 先校验 accepted mode bits/levels/资产指针/几何/dtype
  与 fine preconditioned Clover 一致性，再优先校验 compact odd-Schur 资产（支持
  MPI halo），compact 投影不匹配时回落历史 full-time 布局（兼容旧 identity
  contract）；`KUPL_REQUIRE_MG_CORRECTION=1` levels<=1 仍 fail-closed、levels>1
  真 MG 放行。L8/L16 单 rank/2 rank c128/c64 证据（Job11981339/11981425/11981489/
  11981545/11980894/11980982/11981117）：Galerkin rel 9.2e-13–5.6e-7，旧 MG vs
  direct wide MG diff=0，Dirac 真残差 3.3e-16–1.6e-7，vs 独立 BiCGStab 3.3e-11–
  5.1e-7，preconditioner vs 独立 V-cycle 1.7e-16–1.4e-7，Group/MultiRhs PASS，
  warm 0 iter；回归 Job11980705（levels1/2 verify2/0）与 Job11981359（旧 full-time
  lifecycle verify0/precond_diff0/mrhs ok）通过；本地 71 tests OK。
- 新增 `applyMultigridBuildStencilLocalQsw` 真实实现（本地 33-point Galerkin
  stencil builder）：复用 LDM dslash/Clover apply 计算每输入块局部 S·V，收缩循环
  按 c128/c64 特化 typed 直访（一次 dtype 分支）后按 33 shift 写
  sitting/hop_nn/hop_diag；方向映射对齐 coarse wide Dslash；8^3×8→4^3×4
  E=2 单位 gauge/clover Galerkin 误差≤5.4e-16（本地与 SW Job `11821419`）。
- 新增 `applyMultigridBuildTransitionStencilQsw` 真实实现：localized parent 源 +
  `qsw_mg_coarse_wide_slave` LDM 应用 parent wide 算子 + 33-shift Galerkin 收缩
  （c128/c64 typed 直访收缩循环），校验 coarsen factor≥2（否则7）；本地与 SW Job
  `11822043`（4^4→2^4, E=2,e=2 随机 parent 算子）Galerkin 误差 3.9e-16。
- 实现最后 4 个上游 Strict-MG 层级入口（`applyMultigridStrictInitQsw`/
  `EndQsw`/`VCycleQsw`/`FgmresQsw`，含 Qcu 别名；ABI 51/51 全部可用）：
  Init 校验 `_MG_NUM_LEVEL_` 2..5、start_level、parity、各层偶正几何/dtype 及
  assets（links/onsite，非最粗层 null）并在 `set_ptrs[80]` 建 hierarchy 状态 +
  持久 V-cycle 工作区（`allocated_bytes=4096+ctx->bytes`）；End 校验 dtype 后
  释放 ctx/hierarchy 清槽；VCycle 复用持久 ctx（无每次分配）支持任意合法
  start_level
  的多层递归（Prepare → `params[56]` 指定或默认 2 步 Richardson/MatPC 平滑 →
  StrictRestrict → 递归子层 → StrictProlong → MatPC 残差再平滑 → StrictReconstruct；
  最粗层 StrictPrepare + host BiCGStab(MatPC，最粗层 atol 来自 argv 对应槽且必须
  有限正，否则 Init/临时 VCycle 返回 invalid) + StrictReconstruct）；Fgmres 已实现真正右预条件 FGMRES（fine
  prepare/reconstruct/MatPC/smooth 复用 LDM dslash/Clover apply；`params[57]`
  warm start；预条件为 fine smooth(nu_pre)→restrict→递归 StrictVCycle(start)→
  prolong→MatPC 残差→fine smooth(nu_post)；Givens+back solve；final_true_residual
  为 compact 系统绝对残差）。同步修复 Clover BiCGStab 短步精确收敛时未执行
  `x_o+=alpha*pvec` 与迭代计数的问题。本地探针 `probe_strict_hierarchy.py` 与 SW
  Job `11823351` 通过（2-level VCycle c64 rel=1.123e-4/c128=3.455e-12；原委托
  Fgmres c64 res=0 its=1/c128 res=3.596e-12 its=1，warm diff=0、converged=1、
  finite=True；End dtype 不匹配返回 invalid 并保留槽位）；3-level 递归探针
  `probe_strict_hierarchy_deep.py` 对照 same-recursion NumPy 稠密最粗层求解：本地
  c64 diff=1.267e-8/c128=1.514e-15，SW Job `11826225` c64=1.052e-8/c128=1.516e-15，
  deterministic finite=True；真实 Gauss gauge/Clover 探针
  `probe_strict_fgmres_real.py`（fine (4,2,2,4) E=12、coarse (2,2,2,2) E=2、
  restart16/tol c64=1e-4 c128=1e-9）本地与 SW Job `11826847` 一致：c64
  cold_its=26 full_rel=7.304e-5、c128 cold_its=59 full_rel=6.560e-10，warm its=0
  diff=0、converged=1 finite=True；3 层 Fgmres 探针 `probe_strict_fgmres_deep.py`
  （fine (4,4,2,4) E=12、level1 (4,2,2,4) E=4、level2 (2,2,2,2) E=2，restart12/
  max_iter250/tol1e-8）本地与 SW Job `11827030` 一致：c128 158 it
  res=4.130e-7 full_rel=7.302e-9 warm its=0 diff=0；持久 ctx 化后 SW 复验
  Job `11827263`/`11827314`/`11827356` 保持数值一致（real c128 162.7ms、
  deep c128 658.8ms）；新增回归
  `test_native_mg_strict_hierarchy_multilevel_vcycle`（3-level VCycle 对照
  NumPy 同递推稠密最粗层解；同时断言 End 后 `set_ptrs[80]==0` 时 VCycle 临时
  ctx 路径输出逐位一致）与 `test_native_mg_strict_fgmres_realistic`
  （真实 Gauss/Clover c64 true-FGMRES 全场残差+热启动），本地全量 34 tests OK、
  qsw 26 tests（`test_native_fail_closed_remaining_abi` 按已实现行为更新期望）。
- Strict hierarchy/FGMRES 大向量从核卸载（`QSW_STRICT_OFFLOAD_MIN=32768`）：
  `strict_vdot` 及 vector helpers 在 `n>=32768` 且 c64/c128 时经
  `dot_op`/`vec_op`（`qsw_dot_slave`/`qsw_vec_slave`，64 从核 LDM/DMA），否则
  回落 host 标量；`qsw_vec_slave` 新增 mode 5 `out=alpha*a`（scale copy）。
  SW Job `11828603`（3 层 VCycle ncompact=32768 rel=2.291e-7 deterministic
  finite）与 Job `11828709`（large FGMRES fine_n=49152 c64 full_rel=1.979e-8/
  c128=1.104e-16 its=1 conv=1 finite）通过；本地 `probe_strict_offload.py`/
  `probe_strict_offload_fgmres.py` 数值与 SW 一致。
- 新增 `applyMultigridLocalOrthogonalizeQsw`/`applyMultigridLocalOrthogonalizeQcu`
  （参数 `(flat_in, blocked_out, E,e, Xf,Yf,Zf,Tf, Xc,Yc,Zc,Tc, data_type)`；对每个
  coarse site 的 E 列 block 子空间做 two-pass MGS/CGS2 并归一化，输入/输出为
  plain `[E,e,Xf,Yf,Zf,Tf]` 与 blocked `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]` 的同一线性
  布局；SW 计算节点 Job `11810672` Gram 误差 c128=`1.554e-15`、c64=`1.148e-8`；
  本地 22 tests OK、qsw 14 tests）。
- `torch_backend.inverse()` 在 SWPyTorch 无 LAPACK 构建（`torch.linalg.inv` 报
  RuntimeError）时自动回落 `_faddeev_leverrier_inverse`（matmul + 迹递推，无 pivot/
  索引原语）；SW 计算节点验证 12×12 批量随机矩阵 `maxerr=3.37e-11`。4⁴ torch
  baseline（Job `11808856`/`11809020`/`11809354`）：c128 Stout 180.9ms vs native
  1.035ms（约175×）、c64 163–284ms vs 0.859ms、make_clover 201ms vs native
  make+inv 2.3ms（~87×）；大 batch complex128 inverse/8³×16 Stout 在 SWPyTorch
  返回 NaN/非有限（2026-12-28 已定位为 torch.sum 大数组 bug 并通过 chunked 归约/
  分块 inverse 修复，见文末 G2 节）。SWPyTorch 基线需在提交 shell/wrapper 中先
  `source setenv-swpython; source setenv-swpytorch`、`export SWDNN=OFF` 与完整
  `SWT_BLACKLIST`（在 Python 内 `os.environ` 设置太晚，会触发 malloc error），
  `PYTHONPATH` 必须保留 `.../swpytorch1.13/lib/python3.10/site-packages/`；native
  `athread_spawn` 与已使用 torch 从核运行时的进程不能混跑（会报 busy PEs），基线需
  与 native 作业分开提交。
- base MG 多 rank / ABI 对齐：`resolve_mg_state` 允许 MPI 几何（restrict/prolong
  rank-local；coarse dslash/wide 经 host `[E,X,Y,Z,T]` 扩展 ghost + boundary
  修正，33-point 映射对齐；null-vector builder 多 rank 全局求解 + 局部 CGS2）；
  上游 `test_multigrid.py` Qsw 适配版本地 1/2/4 rank 全通过，SW Job
  `11842538`（1-rank，short_time_stencil=92.7、null_gram=4.17e-7）、
  `11842392`（2-rank，restrict=1.257e-8、coarse=6.147e-8、coarse_wide=1.296e-7、
  null_gram=4.768e-7）与 `11844656`（4-rank，coarse=6.125e-8、null_gram=4.172e-7）
  均 PASS；分布式 verify Galerkin 由 SW 2-rank legacy MG Job `11843482` 验证。`applyMultigridBuildStencilLocalQsw` ABI 改为
  KUPL 23 参数（CUDA trailing `null_vectors_left` 由扩展
  `qswBuildStencilLocalWithLeft` 承载，Python wrapper 自动选择），window 下限
  按 `min(fine,3*block+2)` 夹取并允许短时间轴；`applyCloverBistabCgDslashQsw`
  修正为 `S_p`（非 `M_sym`），新增 `test_native_clover_schur_dslash_general`，
  本地全量 37 tests OK（qsw 29）。
- Strict-MG 多 rank 与通用 gauge：Strict coarse/matpc/prepare/reconstruct 通过
  host 边界 face exchange + 周期性回绕修正支持 MPI 分布（`strict_vdot` 对
  `mpi_multi()` 做 `MPI_Allreduce`），Strict Init/VCycle/FGMRS 可在多 rank 运行；
  上游 `pyqcu/testing/kupl/test_strict.py` Qsw 适配版本地 1/2/4 rank 全通过，
  SW 2-rank Job `11840638`（`-n 2 -cgsp 64`）DONE（PASS ranks=2 c64_max=9.614e-8、
  c128_max=3.247e-16、fine_c64=2.614e-9、fgmres c64 1/1.198e-6 c128 1/6.246e-14、
  vcycle c64=6.376e-8 c128=9.125e-14）。Wilson/Clover dslash LDM 的 6/9 SU(3)
  gauge 重建增加前两行正交归一检查（c64 1e-4/c128 1e-10），非酉输入自动重载
  9 行（9/9 带宽），覆盖上游 Strict FineMatPC 随机非酉 gauge；新增
  `test_native_wilson_dslash_general_gauge`，本地全量 35 tests OK（qsw 27）。
- 不修改 `refer/git-rep/PyQCU` 子库；扩展遵循同一 ABI、fail-closed 与数值回归。

- L24 真实物理 gauge 生产场景（Job `11801421`，6 rank 单节点全 6 核组，grid
  `(3,1,1,2)`，local `(8,24,24,32)`，c128，mass=0.05，phase `(1,1,1,-1)`）：
  LIME 509,748,592 B（24×24×24×64）本地 rank slab 读取+compact 7.47–7.56s、幺正误差
  ~4.5e-16–8.9e-16；Wilson dslash 46.78ms/step；BiCGStab 15 it 3194ms、全局真残差
  2.156e-11；探针 `data/tmp/probe_qsw_l24.py`（未入库），配置为后续生产基准之一。
- L24 真实 gauge 2 节点 × 6 rank（12 rank，grid `(6,1,1,2)`，local `(4,24,24,32)`，
  c128）生产实测（Job `11816844` Stout、`11816942` Clover）：local=0..5/6、
  global=0..11/12，Stout unit≈3.0–5.2e-14、热步 1.13–1.24s/rank；Clover
  make+inv p0≈2.10–2.14s/p1≈1.40–1.42s、inv 5.5–7.8e-16；跨节点混合 SW-MPI
  通信与扩展 ghost halo 正常，较 6 rank 单节点约 1.7–2.1×。
- L32 真实 gauge 2 节点 × 4 rank（8 rank，grid `(4,1,1,2)`，local `(8,32,32,32)`，
  c128）生产实测（Job `11818255`）：local=0..3/4、global=0..7/8，LIME 加载
  16.47–17.13s/rank，Stout 冷 4.47–5.12s/热 3.96–3.97s 每步，unit≤6.55e-14，
  finite=True；验证更大体积跨节点生产与扩展 halo。
- L24 真实 gauge 2 节点 × 6 rank（12 rank）Clover 分布式求解（Job `11818679`）：
  每 rank Clover make+inv p0≈1.65–2.21s、p1≈1.38–1.90s；`applyCloverBistabCgQsw`
  随机 full compact RHS 11 次迭代、1.46–1.68s/rank，finite=True；全局真残差
  rel=9.666e-8（atol=1e-6）。

- 真实生产场景性能对标（2026-12-24 22:00–23:36，详见 `logs/v20261224233600.txt`）：
  固定 stab88 AC9R T7/T8 协议（c128、Stout1×0.125 dir_ignore=4 quda、mass=-0.277、
  csw=1.160920226、atol=5e-9、t_boundary=-1、12 源 point/wall）。L24 单节点 6 rank
  （grid `(3,1,1,2)`，local `(8,24,24,32)`）初始 solver ~0.203 s/iter（300 it 60.94s，
  真残差 3.480274e-5 未达 5e-9），远慢于 AC9R QCU mixed batch4 total 47.492s
  （3.231 s/源）与 QUDA mixed total 88.03s；经 z-tile/span hop/halo phase1/compact
  Clover 优化后 dslash 33.56→8.99ms、Dirac 96.89→48.10ms、每 iter 约 0.087s
  （约 2.33×），10 it 真残差逐位一致 1.953134e-2；x-split/time-split 2 rank ABI 验证
  通过（Laplacian time-grid 为既有 ABI 限制）；L24 300 it/12 源 full 与 L32/L48 实测、
  算法级加速（Clover-MG/混合精度/多 RHS）仍待推进。

- **性能优化新阶段（2026-12-25，任务书 `logs/v20261225.txt`）**：当前生产库为 fused dot +
  direct_out + z-tile/span/LDM phase1 + compact Clover（L48 half_sites>600000 跳过）。
  L24 单源 solve 49.365s/699 it、L32 单源 226.005s/877 it、L48 单节点 1456.591s/977 it、
  L48 跨节点 12 rank 679.419s/895 it；相对 AC9R 仍慢 15–66×。后续方案：A1 真实 Clover-MG
  （windowed slave builder + coarse c64 + 真 V-cycle/FGMRES）、A2 c64/c128 混合精度、
  A3 多 RHS 批处理共享 gauge/Clover A、A4 deflation、B1–B10 SW 特性优化（多 RHS LDM、
  site-major/大段 DMA、双缓冲、显式 SIMD、workspace 13→9、L48 Ht 分块、L32 6 核组、
  跨节点 `(3,1,1,4)`/通信重叠、I/O/资产缓存）。200s 监控器 `bznblqryc` 运行中。
- **同步率与 SW 利用率缺口（2026-12-25 补充，任务书 `logs/v20261225.txt` §3.5/3.6）**：
  cuda-qcu→sw-qsw 仅 ABI 51/51 表面同步，Clover MG fallback、builder 单 rank、多 RHS 顺序、
  无混合精度/coarse c64/tuning 等；torch-qcu→torch-qsw 仅 `torch_backend.py` 基础算子
  （613 行），缺分布式/MG/Strict Galerkin/混合与块 Krylov/GMRES/CA-GCR/CACG/Lanczos/
  Wuppertal/matul 等；需逐 API 同步矩阵、数值测试与性能状态。SW 利用率 KPI（核组/从核、
  DMA/峰值带宽、GFLOPS、LDM 占用、DMA calls/tile、spawn/join、halo/setup 占比、异步重叠）
  与本地保密 `skills/sw-docs` 吸收矩阵同步纳入阶段验收；历史 100s 监控器已由用户停止，
  新 200s 监控器 `bznblqryc` 运行中。
- **L24 优先门禁（2026-12-25 01:28 用户硬性要求）**：L24 达到 cuda-qcu 性能前只做 L24 快速
  迭代（6 rank grid (3,1,1,2)，c128，stab88 协议；单源/小迭代 A/B + 关键节点 12 源），冻结
  L32/L48 生产作业（L48 (3,1,1,4) Job 11859599 已 bkill）；门禁 target：L24 12 源 total
  ≤47.492s / per-source solve ≤3.231s（最终显著超越 AC9R 八卡 2.109–3.231s/源）；达标后
  再恢复 L32/L48 生产实测。
- **L24 快速迭代进展（2026-12-25 01:36）**：workspace 13→9 + in-place Clover mode2
  已落地（n1 ABI `11860452`/probe `11860450` PASS；L24 10it `11860806` 真残差逐位一致
  1.953134e-02、source 1.095-1.105s）；c64/c128 混合精度原型 `11860655` c64 首轮527it/
  21.98s（41.7ms/it，1.69×）、c128修正561it/23.4s、总1088it/45.38s、rel2.005e-11，
  朴素两轮仅~5%收益；A2 转向迭代内 c128 reliable residual update / c64 预条件 FGMRES。
  队列表无 L32/L48 作业，L24 门禁与算力节约执行中。
- **混合精度容差调度（2026-12-25 01:40，L24 原型）**：Job `11861104` 首轮 c64 atol=1e-4
  （240it/10.11s）→ c64 c128残差修正 atol=1e-5（518it/21.66s），final c128 rel2.7569e-9，
  total758it/31.775s（含cast约33.2s）vs c128 49.365s 约1.49×；Job `11860963` 792it/
  33.131s/final5.69e-10。待接入 `pyqsw.qsw` API 并缓存 c64数组跨源。
- **C 混合精度驱动（2026-12-25 01:54）**：`applyCloverBistabCgQsw` 支持 opt-in
  `PYQSW_CLOVER_MIXED=1`：缓存 c64 gauge/Clover（half_sites<=300000），首轮 c64 atol=1e-4
  + c128 真残差修正 c64 atol=1e-5（最多4轮），c128 ABI/真残差 fail-closed 保持。L24 6 rank
  单源 Job `11861904` solve34.724s（source34.14s/777it，rel2.606e-9）vs c128 49.365s 约
  1.42×；未跑 L32/L48；队列清空。
- **c64 Clover apply 原生精度（2026-12-25 02:13）**：Clover apply LDM 内循环按 `T` 原生
  float/double 计算；n1 ABI `11862952` PASS；L24 混合驱动 Job `11862953` solve32.527s
  （source32.0s/729it/rel2.785e-9），较 c128 49.365s ≈1.52×；未跑 L32/L48。
- **c64 Clover site-major compact（2026-12-25 03:06）**：mixed cache site-major `[hs][72]`
  打包 + 新从核 `clover_apply_compact_sm_c64` 连续 DMA；L24 混合 Job `11866162`
  solve29.926s（source29.31s/729it/rel2.692e-9），相对 c128 49.365s ≈1.65×；未跑 L32/L48。
- **真两层 Clover MG 原型（2026-12-25 04:09）**：新增 `applyMultigridBuildStencilTaggedQsw`
  与 `applyCloverWideMgFgmresQsw` 并导出；小格点 c128 vs 旧 builder rel6.2e-16、
  2 rank8.8e-16；MG FGMRES c128 13it/真残差6.6e-11、2rank13it/7.36e-11；L24 E2
  Jobs11870053/11870218 正确运行但 50it rel7.84e-4、stencil13.27s/rank，待 E12/优化。
- **LDM 最大化与工具链修复（2026-12-25 05:42）**：默认 LDM pool225024B（256KiB 硬件，
  runtime/header余量）；swgcc 符号长度 bug 用短名 qsw_hsp128/qsw_hsp64+独立 TU 修复；
  DMA 分块≤32KiB；L24 E2 builder 13.27→5.06s/rank，Clover setup5.23→3.46s；
  small/2rank/L24 实测通过；仅 L24。

## 2026-12-25 09:03 更新（mrhs/混合精度优先项与 MG profiling）

- `applyCloverWideMgFgmresQsw` 新增 `PYQSW_MG_FGMRES_PROF=1` profiler；`nu_post=0` 跳过
  中间残差 matvec/重复 post-smooth（L24 E8 20it solve 5.65→4.98s，数值一致）；coarse
  阶段约63%，wide coarse 内层标量 double 为瓶颈，line-streaming DMA 改写已通过小格点
  正确性（c128 4.666e-16/c64 1.005e-7）但性能仅-5.8%，待改 native c64 float/SIMD。
- 用户指出 multi-RHS 与混合精度进度过慢：`applyCloverBistabCgMultiRhsQsw` 目前逐 RHS
  串行（`rhs_tile` 未使用、无 gauge/Clover 复用），混合驱动仅单源 c64+c128（L24 1.65×）。
  已写入任务书 §4.E M1–M8：fused batch dslash/Clover LDM、lockstep/block multi-RHS
  BiCGStab、mixed multi-RHS c64/c128 精化、batch MG、layout/rhs_tile 调度、仅 L24
  2/4/12 源验收；代码注释同步标明。

## 2026-12-25 11:10 更新（SoA SIMD opt-in 与 null smoothing 试验）

- 空间-SoA floatv8 混合路径已实现但 L24 A/B 慢于旧路径（Job11891797 40.888s vs
  旧29.420s）：dslash/Clover受strided DMA带宽限制持平、SoA标量vec/dot慢4×；默认已恢复
  旧 mixed 路径，`PYQSW_CLOVER_SIMD=1` 才启用 SIMD（小格点SU3 Job11891180数值正确）。
- tagged builder 支持 `PYQSW_MG_NULL_SMOOTH=steps` MR 平滑（10步1.86s但E8 20it
  mg_res仍1.286e-2无改善），opt-in。多RHS批处理内核仍为旧标量共享矩阵路径。

## 2026-12-25 11:15 L24 12 核组实测

- 单节点6核组；通过2节点 `bsub -N 2 -np 6 -cgsp 64` 使用12核组（grid(6,1,1,2)）：
  Job11892578 mixed单源 solve18.303s（vs 6核组29.420s，1.61×）、rel3.105e-9、
  total30.693s；后续L24基准同时记录6/12核组结果。

## 2026-12-25 11:55 RHS-lane qsw_v8 实验

- 新增 `PYQSW_MRHS_V8=1` opt-in 的8-RHS floatv8内核与solver；小格点Job11893470 PASS；
  L24 12核组batch8短profiling显示dslash源/halo流量×8与vecdot标量循环瓶颈，远慢于
  单源12核组mixed solve18.303s；默认不启用。

## 2026-12-25 12:05 L24 24核组扩展

- Job11895282（-N4 -np6 grid(3,1,1,8) local(8,24,24,8)）：solve12.372s、
  total19.602s、rel2.525e-9、it767（6核组29.420s的2.38×，12核组18.303s的1.48×）。

## 2026-12-25 13:25 L24 48核组+CORR_ATOL=5e-5 当前最佳

- Job11900138 grid(6,1,1,8)（8节点）：solve6.450s/total11.879s/rel3.589e-9/it693
  （<5e-9）；比默认corr 7.081s快8.9%；env `PYQSW_CLOVER_MIXED_CORR_ATOL=5e-5`。

## 2026-12-25 20:05 — wide MG S 算子对齐与 E20 支持

- `applyCloverWideMgFgmresQsw` 文档与实现对齐 CUDA Legacy-MG：fine 算子为 odd
  Schur S，RHS 为 `b_p + kappa H A_{1-p}^{-1} b_{1-p}`（无末尾 A_p^{-1}），与
  tagged Galerkin stencil `P^H S P` 一致；修复了此前 MATPC 算子与 S 粗算子错配。
- 局部 CGS2 正交归一化改为单列 LDM 流式（支持 E20/4^4 block）；tagged
  contract/demux 支持 E>16（demux RHS 逐列求解，LDM 35.4KB）。
- 相关 L8 逐功能比对已记录于 `logs/v20261225.txt` 与 logs/v20261225*.txt；
  20:12 两 screen SSH 被重置，远端验证待用户恢复 screen 登录。

## 2026-12-26 00:48 — applyCloverWideMgFgmresBatchQsw

- 新增 `pyqsw.qsw.applyCloverWideMgFgmresBatchQsw`（ctypes 桥接
  `applyCloverWideMgFgmresBatchQsw`）：参数与单源相同再加 `n_rhs=2`；
  `full_out_batch`/`full_rhs_batch` 布局 `[n_rhs][2][e*half_sites]`
  complex128；`iterations/converged/final_true_residual` 为长度 n_rhs 数组，
  `allocated_bytes` 仍1元素。
- 需在调用前设置 `PYQSW_MG_FINE64=1`（同单源）；`n_rhs<=8` 默认启用 v8
  floatv8 fine64 路径（`PYQSW_MG_NO_V8=1` 关闭，回退标量批量路径）；
  `PYQSW_V8_FUSE=1` 可选 v8 Clover 融合（默认关闭，实测更慢）。
- 每 RHS 独立 FGMRES 迭代/残差，共享 v8 S/MR 与批量粗层；L8 验证
  maxdiff 8.1e-8；L24 48CG B8 Job11943579 solve29.709s/per_src3.714s。
- 注意 ctypes argtypes 已在 `qsw.py` 注册；`pyqsw/qsw/__init__.py` 已导出。

## 2026-12-26 补充 — v8 融合 dot2 与 halo 半旋量压缩

- 内部实现（无新增 Python ABI）：`QswCloverApplyArgs` 增加 dot_mode/dot_ab/
  dot_aa（v8 Clover mode1 融合 dot2）；v8 dslash halo 四点缓冲由 12 旋量分量
  压缩为 6 分量（`v8_project_compact/v8_expand_compact/v8_color_hop`），
  spawn_dslash_v8_c64 缓冲相应减半；`PYQSW_V8_DOT=0` 运行期关闭融合dot。
- 验证：4-rank grid(2,1,1,2) 新库对旧库 reldiff3.16e-10；L8 逐位一致；48CG B8
  Job11949209 solve25.564s/per_src3.195s/total38.607s（profile post11.908,
  v8mpi2.211/v8p11.311/v8p24.888）。

- 2026-12-26 02:58：内部新增 v8 批量 restrict/prolong（qsw_mg_transfer_v8_slave，
  LDM容量不足自动回退 scalar；无Python ABI变化）；48CG B8 Job11950515
  solve22.137s/per_src2.767s/total34.912s；MG_BATCH_PROF 增加 txr/txc/txp。

- 2026-12-26 03:25：内部新增 QswV8ConvArgs/qsw_v8_conv_slave（c128/c64 host
  转置卸载），batch驱动 pack/unpack 从核化；48CG B8 Job11951941
  solve19.365s/per_src2.421s/total33.338s；coarse rho融合无退化。

- 2026-12-26 03:33：内部新增 v8 null builder（null_schur_solve_round_v8_c64 +
  QswV8ConvArgs mode2/3；E<=8且Gy=Gz=1启用，PYQSW_NULL_NO_V8=1回退scalar）；
  fresh 48CG null16.17→11.96s，迭代与残差质量一致；batch4 solve16.016s。

- 2026-12-26 03:55：coarse邻居交换/系数流式matvec/half-z源复用落地（逐位一致），
  nu_pre=1 SW 最优：batch8 Job11953643 solve18.382s/per_src2.298s/total31.588s；
  nu_pre默认值仍由调用方传入（probe 默认0，A/B用1）。

- 2026-12-26 04:35：time-face棋盘子集打包（内部qsw_simd_v8_ldm.h + host窗口，
  4-rank/L24逐位一致）与SW最优参数nu_pre=1/nu_post=28/nv_tol=0.1；
  L24 12源fresh全协议门禁 Job11955629：solve34.667s/per_src2.889s/prod_total46.433s
  （门禁47.492s），12源全收敛。


## 2026-12-26 任务书与弃用说明
- 当前活动任务书为 `logs/v20261228.txt`（历史 `logs/v20261227.txt`/`logs/v20261226.txt` 归档）；§4 未闭合项与缺口均标记【必须全部完成】，按 L8/L16 快速迭代差分对齐。
- 用户指令：已弃用部分（例如 strict-MG）不再移植到 pyqsw；`torch_backend.py` 中历史
  strict Galerkin 参考保留冻结，不再扩大对齐/移植范围，同步矩阵标 N/A（deprecated）。
- 当前 torch-qsw 参考约 5958 行、71 tests 通过；新任务书与日志同步更新。

- 2026-12-26 B5：`torch_backend.OperatorTorch` 补全 `parity_only` 释放与粗
  Galerkin `P^H D_fine P`（factor-2 blocked stencil，Wilson/Clover）分支；
  `matvec_eo/oe/ee/oo/ee_inv/oo_inv/parity` 改直接 compact stencil 路径；
  `data/tmp/align_b5_op_torch.py` 对上游 `pyqcu.torch` 直接差分 44/44 PASS
  （c64/c128 × periodic/(1,1,1,-1) × Wilson/Clover，diff=0）；本地 72 tests OK。
  HoppingTorch 多 rank MPI halo 仍待 MPI 环境注入验证。

- 2026-12-26 B4（部分）：`torch_backend` 增加 `TileLangUnavailable`/`matmul_gpu`/
  `matmul_cpu`/`Eexyzt_exyzt2Exyzt` 别名（TileLang 缺失 fail-closed；本地有
  TileLang 时返回 PrimFunc；Eexyzt c64/c128 diff=0）；本地 73 tests（含新增
  `test_tilelang_matul_surface_torch_reference`）。tuning/session 参考待续。

- 2026-12-26 B3（部分）：`torch_backend` 移植上游 `_mpi_roll` 分布式 roll 上下文
  （RollContext/activate/deactivate/distributed_roll/global_shape/local_coordinate/
  is_distributed/face_tag/roll）；本地 2-rank 假 communicator 四轴 roll 与 torch.roll/
  上游 diff=0（新增 `test_distributed_roll_context_torch_reference`）；HoppingTorch/MG
  工具接入与 SW-MPI 多 rank 对比待续。

- 2026-12-26 B3/B5 扩展：`HoppingTorch`/`OperatorTorch` full-field roll 接入分布式
  上下文（`give_hopping_minus_torch`/`give_wilson_plus/minus_torch`/`matvec_batch`）；
  伪 2-rank communicator 线程测试 `HoppingTorch`/`OperatorTorch` matvec 对全局单 rank
  diff=0（新增 `test_distributed_hopping_operator_fake_mpi`，本地 75 tests）；上游
  直接差分保持 L8 96/96 + L16 9/9。

## 2026-12-27 更新（c64 plain multi-RHS 默认批 lockstep）

- `applyCloverBistabCgMultiRhsQsw` native 路径：eligible 单 rank c64 plain
  multi-RHS（n_rhs 2..16、无 warm start、block-diag 逆可打包）默认启用共享
  row-major batch compact Clover lockstep；`PYQSW_MRHS_C64_BATCH=0` 回退 generic，
  c128/多 rank/非 block-diag 自动回退 generic。`qsw.py` docstring 已同步。
- 数值：补齐与单源一致的 alpha 半步提前收敛（`||r-alpha v||<=tol` 时
  `x_o += alpha*pvec` 并提前结束），L8 maxdiff 1.192e-6→0；L8/L16 B=4 与
  L8 B=2/B=8 均 maxdiff0、真残差 fail-closed、finite；L8 B=4 c64
  81.20/72.79ms（generic 97.33/97.40ms）、L16 968.51/835.43ms（generic
  1047.18/1028.81ms），c128 未受影响（Jobs12018052/12018105/12018166/
  12018258/12018405）。生产库 1528881 B sha256 `9d4c5ed7…94de0`。

## 2026-12-27 更新（多 rank x/t-split plain c64 batch）

- c64 plain lockstep 默认启用条件扩展为 `grid[1]=grid[2]=1` 且偶 T 的
  geometry gate（单 rank 与 x/t-split 多 rank；xz-split/其他几何与 c128 仍
  generic）；`PYQSW_MRHS_C64_BATCH=0` 回退。L16 2-rank x/t-split 与 4-rank
  x-split 均 maxdiff0/真残差/its/finite（Jobs12018867/12018944/12019045；
  2-rank x c64 278.60/243.54ms vs 旧 generic315.89/314.82ms）；最终生产库
  1528881B sha256 `8d5e2dae…3be9`。详见日志 v20261227020505.txt。

## 2026-12-27 更新（c128 plain 共享批与 c64/c128 默认启用）

- `applyCloverBistabCgMultiRhsQsw`：eligible c64/c128 plain（单 rank 或
  x/t-split 多 rank，grid[1]=grid[2]=1、偶 T）默认走共享批 lockstep；
  `PYQSW_MRHS_C64_BATCH=0`/`PYQSW_MRHS_C128_BATCH=0` 回退 generic；
  xz-split 仍 generic。c128 共享批含 full-z-tile RHS 分块 dslash、batch
  Clover 与 8-vec 工作区（≤512MB），c64 逻辑不变；`qsw.py` docstring 已同步。
- 数值/性能：L8 默认 c128 134.87/114.90ms、L16 2019.84/1763.52ms（generic
  2064.87/2058.11ms）、2-rank x 560.21/499.69ms、4-rank x 316.59/263.90ms，
  maxdiff0/真残差 pass；最终生产库 1562805B sha256 `75ec81e9…c69a`。
  详见日志 v20261227023842.txt。

## 2026-12-27 更新（xz-split plain batch）

- eligible c64/c128 plain batch lockstep 现支持 Gy=1 多 rank 的 x/t/xz-split
  （单 rank 不变）；单 RHS Gz>1 同走 tiled phase1/p2。L16 4-rank xz-split
  grid(2,1,2,1) B=2 默认 c128 344.58/283.96ms（generic 367.45/333.89ms）、
  c64 159.61/138.96ms（generic 164.87/163.43ms），maxdiff0；生产库 1579249B
  sha256 `22174f6b…8f35`。详见日志 v20261227032700.txt。

## 2026-12-27 更新（Gy-split / 任意 4D 多 rank batch）

- eligible c64/c128 plain batch lockstep 现支持任意 4D 多 rank 分片（单 rank
  不变）；L16 4-rank xy grid(2,2,1,1) 默认 c128 306.27/248.59ms（generic
  334.13/305.80ms）、c64 156.24/138.40ms（generic 162.83/161.17ms），yz
  grid(1,2,2,1) maxdiff0；生产库 1571820B sha256 `52c36dad…e24c`。详见日志
  v20261227034600.txt。

## 2026-12-27 更新（mixed multi-RHS 复用）

- mixed multi-RHS（`PYQSW_CLOVER_MIXED=1`）：c64 solver persistent workspace
  覆盖 compact2/4；B>=2 用 row-major compact4（转置缓存 cei_rm/coi_rm、float
  scale），B=1 保持 site-major compact2；L16 mixed 3529.50/2803.27→
  3283.44/2473.15ms（-7.0%/-11.8%，maxdiff0），L8 mixed 256.65/198.31→
  252.34/186.71ms（maxdiff0）；生产库 1579821B sha256 `8cf622d2…557d`。

## 2026-12-27 更新（非均匀 wide-MG fused batch / batch coarse tol 早停）

- `applyCloverWideMgFgmresBatchQsw`（c128+c64 mirror）默认支持 axis-separable
  非均匀 fine/coarse 块，删除顺序单源 fallback；非均匀 coarse 默认逐 RHS 原生
  `applyMultigridACoarseSolveQsw`，uniform coarse 保留 host replicated lockstep
  batch 并增加每 RHS 相对残差早停（`coarse_its` 44→6）；host 变步长 replicated
  非均匀路径 opt-in `PYQSW_MG_COARSE_HOST_NONUNIFORM=1`。
- `QswCoarseNbCache` 泛化为变步长 gather 偏移/peer 表与变长 P2P exchange；
  非均匀 B<=2 禁用 v8 改 scalar batch；`pyqsw/qsw/qsw.py` docstring 已同步。
- 实测：L16 6-rank 非均匀 grid(2,1,1,3) B2 **0.698s vs 顺序0.771s**（1.10×）、
  B8 **1.898s vs 顺序3.086s**（1.626×），true_rel3.541e-14/3.552e-14 finite；
  uniform L8 单 rank/2-rank MRHS 回归 PASS（Jobs12028670/12028790）；最终生产库
  1579946B sha256 `a83f4577…94a0`。详见日志 v20261227060900.txt。

## 2026-12-27 更新（A4 tagged builder 批量 S 应用）

- `applyMultigridBuildStencilTaggedQsw`：compact block-diagonal Clover 可用时
  按 `apply_chunk`（默认4，`PYQSW_MG_TAGGED_APPLY_BATCH=1..16`，1禁用）批量
  走 c64/c128 batch dslash + compact3 batch Clover，输出写 `schur_batch`；
  dense/smoothing 回落原四步；额外缓冲 3*chunk*vbytes；`qsw.py` docstring 已同步。
- 实测：L16 6-rank非均匀 stencil 0.932-0.939→0.800-0.807s（-14.5%）、
  uniform L8 2-rank 0.212→0.151s（-28.8%）、L8 c128 0.323→0.271s（-16.1%），
  Galerkin/true_rel 与基线逐位相同；chunk8 中性；最终生产库1579946B sha
  `541070f9…c50e`；负面融合试验记录见 v20261227062800.txt。详见
  v20261227064200.txt。

## 2026-12-27 更新（SWPyTorch 兼容修复 + B3 实机 build_stencil PASS）

- `LegacyMultigrid.__init__` 默认 `kappa/u_0` 张量从签名默认参数移入函数体
  （避免模块导入期在 SWPyTorch 构造张量触发 8GB cross malloc error）。
- `apply_stencil_torch` 与 `_stencil_matvec_batch_torch` 的
  `out += torch.einsum(...)` 改为函数式 `out = out + torch.einsum(...)`
  （SWPyTorch complex `__iadd__` 派发错误）；本地 84 tests OK。
- B3 真实 SWPyTorch 2-MPE（Job12032626，wrapper 内 source 环境）：
  MT_FAST/MT_SLOW/MT_BATCH maxdiff0、Galerkin rel2.436953e-7、两 rank SHA
  相同 `dfd1b254…`，PASS；详见 logs/v20261227074200.txt。

- 2026-12-27 A4 contract 批量：tagged builder 默认 `PYQSW_MG_CONTRACT_BATCH`
  12→33（slave runs 上限33），每 probe 一次 contract 覆盖 33 shifts，null 重读
  3→1；L16 6-rank 非均匀 contract 0.208→0.179-0.180s、stencil0.800-0.806
  →0.780-0.790s；L8 2-rank stencil0.151→0.146s；c128 contract0.068→0.057s；
  数值逐位同基线；生产库 1579946B sha `57025ba4…29dcc`（stab19）。

## 2026-12-27 更新（§4.E-2 multi-RHS 任意 n_rhs 与 rhs_tile 分块）

- `applyCloverBistabCgMultiRhsQsw`：plain c64/c128 支持任意 `n_rhs`，按
  `rhs_tile`（上限16）分块 lockstep，单次 block-diagonal 逆打包 + 持久
  workspace；全局 planar stride 直读写避免 chunk 拷贝；mixed c128（opt-in
  `PYQSW_CLOVER_MIXED=1`）取消 `n_rhs<=16`（默认 tile4/上限8）。
- `qsw.py` docstring 已更新 `n_rhs`/`rhs_tile` 契约与回退路径。
- L8 单 rank B=20、2-rank grid(2,1,1,1) / 4-rank grid(2,2,1,1) B=18、L16
  单 rank B=20 对 generic 全部 maxdiff0/its 相同/真残差通过（Jobs12037444/
  12037572/12037616/12037651）；生产库 1579956B sha `62cb57ab…`；详见
  `logs/v20261227095353.txt`。

## 2026-12-27 更新（§4.E-2 续：MG MultiRhs / wide-MG batch 分块）

- `applyCloverMultigridMultiRhsQsw` mixed_coarse 支持任意 n_rhs/rhs_tile
  分块；`applyCloverWideMgFgmresBatchQsw` n_rhs>16 新增 wrapper（默认 tile4、
  env `PYQSW_MG_MRHS_TILE`、allocated_bytes 每 tile 峰值）；qsw.py docstring
  已同步。
- L8 单 rank B=18 与 L16 单 rank B=17 对单源参考 vs_single≈2e-14、true_rel≈
  1.7e-14、maxdiff0 全部通过（Jobs12038278/12038576）；L16 batch 单 rank 慢
  约1.8–2×记录待优化。生产库 1588202B sha `367ce02d…`；详见
  logs/v20261227101700.txt。

## 2026-12-27 更新（§4.E-1 `pyqsw.qsw.mrhs` 高层门面与报告面）

- 新增 `pyqsw/qsw/mrhs.py`；`pyqsw/qsw/__init__.py` 导出 callable class
  `mrhs`/`MRHS`/`dirac_mrhs`（`from pyqsw.qsw import mrhs` 或
  `from pyqsw.qsw.mrhs import MRHS`）。
- give/init/run/end：严格校验、仅存列表引用、run 重读属性并原地写 output、
  end 不清 caller 数据；`mrhs_batch` 1→single_source_fallback，>1→
  mrhs_shared_setup 分组；backend qsw（默认）映射 standalone c64/c128、
  mixed_precision（临时 `PYQSW_CLOVER_MIXED=1`）、Legacy-MG levels=2（自动
  null/stencil/persistent preconditioner）；backend torch 映射
  mixed_bistabcg[_batch]_torch / LegacyMultigrid；CUDA/KUPL 与 coarse_assets
  fail-closed。
- `last_report` 含 mode/batch/sizes/grouping/fused/native/scope/tile/
  granularity/native_group_solver/stop_reasons/seconds/sources；CUDA
  QcuSession/Krylov 标 N/A。
- 测试：本地新增 4 tests（88 tests OK）；SW L8 单 rank standalone/mixed/MG、
  L16 单 rank standalone、L8 2/4-rank batch vs single maxdiff0 全 PASS
  （Jobs12039348/12039398/12039448/12039502）；详见 logs/v20261227104000.txt。

## 2026-12-27 更新（§4.E-2/3 warm start + env 别名同步）

- `applyCloverBistabCgMultiRhsQsw` plain c64/c128 支持 warm-start 批量与
  零迭代冻结，generic serial 初值拷贝修复；`PYQCU_CLOVER_BISTABCG_MIXED` 等
  上游 env 别名支持；facade standalone 也识别 PYQCU mixed 别名；qsw.py
  docstring 已同步。
- L8/L16 单 rank B=18 warm generic vs batch maxdiff0/its 降低/零迭代/alias
  全部 PASS（Jobs12040100/12040412）；生产库 1588533B sha `43568ff3…`。

## 2026-12-27 更新（L24-stab88 完整矩阵与 L32 48 核组非均匀实测）

- 按 `PyQCU/refer/runs` 对齐 6 场景（point/wall/laplace-eigen × MG/mixed）在
  48 核组 L24 真实 LIME 实测全部通过：MG prod_total 45.683/46.986/48.498s、
  solve 33.577/33.787/37.100s、per_src 2.798/2.816/3.092s；mixed solve
  83.754/96.254/103.414s、total 98.452/113.639/119.957s；48/48 rank st0
  conv1 finite。laplace-eigen 源由 10×0.12 Stout 提 t=0 空间规范 + native
  Laplacian plain Lanczos（λ=7.657117468309e-2，true_res=6.608e-7）构造。
- L32 48 核组采用轴可分非均匀 grid(4,2,2,3)、T parts[24,24,16]；探针/runner
  已支持 PROD_TPARTS 与 laplace 源；L32 point/MG Job12045361 solve217.645s
  per18.137s prod249.540s，wall/MG Job12045802 solve208.052s per17.338s
  prod242.198s；L32 eigen Job12045620/12045731 λ=7.155126440142e-2、
  true_res=8.950e-6、400 it；生产库不变 1588537B sha `61159d35…`；详见
  `logs/v20261227122100.txt` 与后续 L32 实测日志。
- L32 48 核组 6 场景完整实测：MG prod 249.540/242.198/269.178s（point/wall/
  laplace），mixed total 254.183/246.625/272.145s（max_true_rel≤4.934e-9）；
  L32 MG 与 mixed 总时长基本持平（1.01–1.02×）；laplace/MG true_rel max
  1.214e-8 略高于1e-8；MG_TOL=5e-9 重跑 Job12047196 得 true_rel max
  5.289e-9、solve249.853s、prod281.746s、its80x8+66x4 全部通过；详见
  `logs/v20261227125900.txt`。

## 2026-12-27 §4.F PyQCU 顶层兼容层与 SW 门面

- 顶层 `pyqsw` 现导出 103 个 PyQCU 兼容 lazy exports；新增 `pyqsw/cann`、
  `api`、`lattice`、`tools`、`production.py`、`smear`、`solver`、`torch` shim；
  五大四阶段门面（gauss_gauge/stout_smear/matvec/laplace_matvec/laplace_eigen）
  支持 SW native `backend='qsw'` 与 torch 参考后端，新增 `pyqsw.qsw.facade_helpers`。
- `pyqsw.qsw.mrhs` Torch 非 mixed 走 LegacyMultigrid、mixed 走 mixed_bistabcg
  (chunk70) 与上游数值/报告对齐（4^4 四组合 maxdiff0）；新增 SW qsw
  Legacy-MG `tune_solver` 11-arm 候选 sweep（待实机验证）；qsw native row
  增加 native_relative_residual 字段。
- 随机 L8/L16 与物理 L24 顶层 API 生产实测见 `logs/v20261227144300.txt`
  （L24 Job12050807：total72.870s/solve51.743s/12源 rel≤5.163e-9）；本地
  新增 `pyqsw/testing/test_pyqcu_compat.py`，全套 95 tests OK（1 skipped）。

## 2026-12-27 — L32 nonuniform MG batch fused Schur 优化

- `cpp/qsw/src/qsw_host.c` 新增 `dslash_batch_fuse_ok` 并让
  `wide_mg_schur_batch_raw` 在 `Gy/Gz>1` 的任意 4D MPI 分块下使用 batch
  fused Schur 两遍路径（`spawn_dslash_clover_batch_c64`），同时
  `spawn_dslash_batch_c64` 补 time-gauge cache；旧单 RHS/原 fused 判定保留。
- L32 48 核组 grid(4,2,2,3) Tparts[24,24,16] 生产 point/MG 12 源 Job12054519：
  its/true_rel 与基线逐项一致，solve 217.645→180.158s、prod 249.540→
  211.077s（1.182×），48/48 st0/finite；最终库 sha `b60743fd…` smoke
  Job12054965 同残差；详见 `logs/v20261227155400.txt`。

- 2026-12-27 16:00 多 rank 门禁：L8 4-rank grid(2,2,1,1) qsw Legacy-MG
  facade（mixed c64 fine, mg_grid(2,2,2,2), 2 随机源）Job12055290 batch B=2
  vs 单源 B=1 maxdiff=0、its[1,1]、rel1.02e-7/1.01e-7、finite/ok=True
  （logs/v20261227160000.txt）。

## 2026-12-27 — v8 Gy/Gz 扩展与 L32 MG 生产验证

- `cpp/qsw/src/qsw_simd_v8_ldm.h` 支持任意 Gy/Gz 的 compact phase1/p2 halo，
  host/slave 解除 Gy=Gz=1 限制；L8 4-rank Gy=2/Gz=2 Job12055964/12056009
  batch vs single maxdiff0/its[1,1]/rel1e-7；L32 grid(4,2,2,3) post
  2.474→1.155s、2-iter solve5.345→4.000s；全生产 point/MG 12 源
  Job12056115 its/true_rel 与基线一致、solve133.706s/per11.142s/
  prod166.186s（较无 v8 211.077s 1.270×；对 mixed point 1.529×），
  48/48 st0 finite；库 sha `a5a3c1a8…`。备选 grid(16,1,1,3) 全验证
  Job12055593 prod193.671s/solve156.634s，保留备选。详见
  `logs/v20261227162500.txt`。

- 2026-12-27 16:41 L32 wall/MG v8 全 12 源 Job12056638：setup load7.730+
  0.746/stout3.562/clover1.253/null14.803/stencil1.346s；its 与基线一致
  [63,63,60,...]、conv全1、true_rel 逐项一致（max7.898e-9）；solve126.298s
  （-39.3%）、per10.525s、check10.932s、prod158.790s（-34.4%）、48/48 st0
  finite，对 mixed wall 1.553×/1.748×；库 sha a5a3c1a8…（logs/v20261227164100.txt）。

## 2026-12-28 G2 原生 Legacy-MG 扩展（levels>2 / CA-GCR / Chebyshev / coarse_assets）

- C 原生 `cpp/qsw`：`QswMgTransferArgs` 增加动态 `e`，restrict/prolong LDM+slave
  不再硬编码 12；新增通用多级上下文 `QswMgMlCtx` 与 `ml_*` 函数（levels 2..5 递归
  V-cycle、通用 coarse 33-point apply/BiCGStab、FGMRES 与 CA-GCR outer、MR 与
  Chebyshev smoother）；新增 ABI `applyMultigridBuildTransitionNullVectorsQsw`；
  outer 模式位 `FGMRES=1/MR=2/CHEBYSHEV=4/CA_GCR=8`、mu_post bits16..23、SW CA-GCR
  block_dim bits24..31（0=>4），非法位/组合 fail-closed；旧零字保留历史默认；
  mixed precision 与多 rank levels>2 in-run 构造保持 fail-closed（后者要求 cached
  transitions 或 levels=2）。历史 A2 段落中“levels>2/CA-GCR/Chebyshev fail-closed”
  已被本节取代（Tier 2 旧 lifecycle 入口走通用路径）。
- 缓存：`pyqsw/tools/_legacy_mg_cache.py` 的 `legacy_mg_cache_shapes(...,
  transition=k)` 支持更高 transition 几何；identity 可选 `transition`（0 省略保持
  旧 hash 兼容，>0 纳入 manifest/hash 与 `_check_identity`）。`mrhs.py`
  `_load_qsw_coarse_asset` 支持全局 HDF5、ranked slab HDF5、mapping、多 rank 全局
  切片、blocked/flat lonv、shape/dtype/identity（含 transition/gauge sha/mass/csw/dof/
  mg_grid/nv/seed/builder/phase）与 dataset/file sha 校验；篡改/错 transition/错
  shape fail-closed。
- Torch backend / SWPyTorch：`cann.sum_chunked`（<=8192 元素分块，dim 支持）用于
  `cann.vdot`、`batch_vdot`/`batch_norm2`；`torch_backend._safe_sum_flat` 用于
  `_vdot_compat`/`_vdot`/norm；`inverse()` 分块 64 做 Faddeev-LeVerrier 并校验
  `torch.linalg.inv` 结果有限性（SWPyTorch 无 LAPACK 抛 RuntimeError，且大
  complex sum 在 32768 精确、49152 -> ~1e40/实部 NaN、vector_norm=0）。本地新增
  `test_inverse_chunked_batch_and_nonfinite_linalg_fallback`、
  `test_chunked_complex_reduction_sw_contract`、
  `test_qsw_coarse_asset_level3_transition_cache_contract`。
- 验证（`logs/v20261228022300.txt`）：L8 Job12079537（L3 fgmres/CA-GCR/Cheb/cache
  diff0；Torch cached L3 vs native diff9.130e-13 relnorm1.743e-15）；L16 Job12079909
  （L3 fgmres/CA-GCR diff7.731e-10/Cheb diff2.669e-8/cache diff0；本地 Torch
  uncached vs native maxdiff8.803e-9 relnorm4.217e-12；Torch CA-GCR vs native maxdiff
  8.191e-9 relnorm3.923e-12；Torch cached parity L16（原生 assets）vs native
  maxdiff1.472e-14 relnorm7.052e-18）；本地完整套件 111 tests OK（1 skipped）；远程生产库
  1,614,911 B sha `63dc2bbe2d89803a46cdf2ba8c4c96940ace6ede61b96923a8e34b1886855b66`。

## 2026-12-28 G3 收口（G3.2 tiling 正结果 / G3.3 null 负结果回退）

- `cpp/qsw/src/qsw_host.c` `applyCloverWideMgFgmresBatchQsw`：`n_rhs <= 8` 直接
  `clover_wide_mg_fgmres_batch_tile`；`n_rhs > 8` 经统一分块循环，`n_rhs <= 16`
  默认 `tile=8`（此前默认 tile4 且 9..16 不 chunk），`n_rhs > 16` 仍默认 tile4；
  `PYQSW_MG_MRHS_TILE` 1..16 覆盖；B=12 变为 8+4 两个 tile，8-RHS 命中 v8/fused
  Schur，接口/累积迭代与真残差语义不变。
- SW A/B（`logs/v20261228100600.txt`）：L16 6-rank Job12090394/12090627
  base4.019→cand3.162s（1.271×），最终库 Job12093850 3.293s；L24 6-rank
  Job12092238/12092045 26.484→19.315s（1.371×，compare Job12092359
  maxdiff5.466942e-12 rel4.210767e-14）；L32 48-rank grid(4,2,2,3) Job12093200/
  12093291 9.940→6.734s（1.476×，compare Job12093400 maxdiff2.469821e-11
  rel3.691782e-14）；its/conv/true_rel/finite 保持。L32 12-rank grid(4,1,1,3)
  B12 两种 share_size 尝试 Job12092438/12092745 均 setup 后 SWCH DST_RQ_INVALID
  挂起并 bkill，改用 48-rank 生产网格完成验证。
- G3.3 候选 `null_schur_solve_round_batch_c64`（`PYQSW_NULL_BATCH=1`，batch
  fused Schur+批量 vec/dot/MPI）L16/L32 逐位 maxdiff0，但 L32 真实 LIME Job12091553
  base14.9144-14.9146s vs batch14.9023-14.9030s（-0.08%，噪声），E=8 Job12093488
  base13.93-14.08s/batch16.25-16.40s 对比 E4 base9.2s 更慢，nv_iters=0 Job12091682
  0.273s 证明 14.6s 在 E 列 BiCGStab 内层 S matvec；批次 c64 只摊薄 gauge/MPI，
  不减少逐 RHS 算术；E=8/4-lane 不收益，负结果回退 G3.3 与 debug，最终仅保留
  G3.2。源码 sha `9a6dd30c…`，远程库 1,614,911 B sha `3eca94ab…`；本地完整
  套件 112 tests OK（2 skipped）。

## 2026-12-28 G5 SWPyTorch L16 2-MPE 对比与 inverse 快速路径

- `pyqsw/qsw/torch_backend.py` `inverse()`：先整批 `torch.linalg.inv(batched)`，
  有限返回；无 LAPACK 时先整批 Faddeev-LeVerrier（c64 有限），仅当结果非有限
  （如 SWPyTorch complex128 大 sum bug）回落 chunk64 + 逐块有限校验。修复后
  B5/B1 L16 构建由 >10min 未完成恢复到可控耗时；本地 `test_inverse_chunked_batch
  _and_nonfinite_linalg_fallback` 与完整套件 112 tests OK（2 skipped）。
- G5 SW 证据（`logs/v20261228115500.txt`）：B5 Job12095591 x/t split 各 8 方法
  maxdiff0/rel0/finite（x total236.2s op58.6s、t total233.7s op58.7s）；
  B1 Job12099065 2-MPE x-split support_parity=True，G2 全局 L16 parity assets
  按 x-split 切片（lonv x-block/coarse x 轴切片，local coarse 4×8×8×8），
  CONSTRUCT59.1s、INIT0.04–0.23s、SOLVE371.64s、it2、xnorm~628、
  rel3.818823e-5 双 rank 一致、finite/PASS；B3 Job12099543 L16 coarse8^4
  256 probes（fine16^4、E2、128 selected×2）：MT_FAST27.56–27.70s、
  MT_SLOW46.27–46.42s、MT_BATCH20.03–20.14s、maxdiff0/Galerkin0/
  SHA751a9192d804befd65a8ad384aa57a5a0a2a3d1e1b5580e2ccbf5c158d82376b、
  双 rank PASS。

## 2026-12-28 G4 L48 全矩阵生产验证

- 真实 SW L48 LIME 12 源全矩阵（`logs/v20261228150100.txt`）：
  - Legacy-MG 48CG（8 节点×6CG，grid(6,1,1,8)，local(8,48,48,12)，Ht6，
    coarse factors 4,4,4,2 → lcoarse(2,12,12,3)）：point Job12100462
    setup load35.785/compact3.386/stout5.950/clover13.210/null82.791/
    stencil8.783s、solve822.774s/per68.564s/check17.525s/prod986.213s、
    its67×12、max true_rel2.730e-9；wall Job12106389 load46.410/compact3.387/
    stout7.133/clover6.110/null82.478/stencil8.770s、solve789.627s/per65.802s/
    check17.970s/prod958.146s、its[64×8,65×4]、max3.972e-9；laplace
    Job12107120 load42.405/compact3.392/stout4.036/clover5.558/null82.854/
    stencil8.783s、solve855.915s/per71.326s/check18.207s/prod1016.424s、
    its[76×8,62×4]、max5.718e-9。全部 48/48 rank st=0 finite conv全1。
  - 混合精度 Clover BiCGStab 96CG（16 节点×6CG，grid(4,2,1,12)，
    local(12,24,48,8)，Ht4，coarse factors 4,4,4,2 → lcoarse(3,6,12,2)）：
    point Job12104020 load14.192/compact1.693/stout6.543/clover2.848s、
    solve1061.472s/per88.456s/total1114.349s、its max1695、max rel4.561e-9；
    wall Job12105003 load17.533/compact1.695/stout2.534/clover2.858s、
    solve1053.733s/per87.811s/total1107.887s、its max1732、max rel4.989e-9；
    laplace Job12105806 load15.729/compact1.696/stout2.592/clover2.852s、
    solve1128.003s/per94.000s/total1179.552s、its max1822、max rel4.968e-9。
  - L48 eigen assets：Job12102790 Stout boxes（grid(3,1,1,4) 12 ranks，
    load64.637/stout129.841s，boxes3，unitarity1.869e-10，total198.561s）；
    Job12102908 Lanczos（1 rank，load0.508s，shape(3,3,3,48,48,48)，
    λ0=6.665573843532e-02，res5.146e-6，400it/401mv，total167.383s，
    `eigen_l48_t0_n0.npy` 5,308,544B）。
  - 配额/边界：L48 生产按用户要求 48/96/192CG；192CG（32 节点×6CG）提交
    返回 ret=-40 `Exceed user avail resource quota`；48CG point/mixed
    Job12102982 >27min bkill；单节点 6CG Job11959654 grid(3,1,1,2)
    local(16,48,48,48) Hte25 direct_out188544B≤225024B 仅 setup 边界
    （load116.6-119.0/stout23.9-26.4/clover20.2-20.5/total249.8-250.0s）。
  - C 库未改，保持 G3.2 源码 sha `9a6dd30c…`、库 1,614,911B sha `3eca94ab…`。
- 相邻同步：LIME 完整 Chroma XML/HMC 元数据 Job12106248 写入工作簿；
  docs/en|zh 重写为 PyQCU 七页 RTD 结构（删除 synchronization.md）；版本
  0.3.0；最终工作簿 `docs/PyQSW_final_measurements_20261228.xlsx`。

## 2026-12-28 sw-qsw Legacy-MG 扩展实测与 default_mg 预设（SW-tuned best_mg 更正）

- 按用户更正，`best_mg` 指 SW tune 得到的 qsw-mg 自身 best_mg：E=4/dof(12,4)、
  mg_grid=(4,4,4,4)、outer=fgmres、smoother=mr、mu_pre=1、mu_post=28、
  nv_iters=3、nv_tol=0.1、restart=20、max_iter=80、tol=5e-9、
  coarse_max_iter=8、coarse_tol=1e-16、seed=42、PYQSW_MG_FINE64=1。
- 18 个真实 SW 扩展 run：{default_mg, best_mg} × {L24,L32,L48} ×
  {24CG,48CG,96CG}；default_mg 为 PyQCU 风格 E=20/block4^4/mu_pre0/mu_post20/
  restart5/max_iter500 基线；L24/L32 12 源 B8+4；L48 4 源 B4 临时折中（L48
  24CG best_mg 以同配置 B2+2 适配 restart20 主机内存）。全部 rank st=0/conv1/
  finite，总体 max true_rel2.799e-9（best 臂2.609e-9）；详见
  `logs/v20261228212000.txt` 与工作簿 `13_Extended_MG_Scaling`（18 行）；扩展
  18 行已整合进 02_Summary_Matrix（36 当前 cell）、03/04/05/06/09 明细与 44 图
  dashboard（19 表 44 图）；10_Baseline_stab88 全 54 行参考（含 default_mg），
  10b 72 行全部 36 当前 QSW 行 × qcu/quda 对照（含 CG/role/源数，NOT
  config-matched），10d_QSW_Coverage 27 家族显式 CG 缺口，14_Chart_Annotations
  44 行详细图注/配置目录；全簿批次统一 B8+4/B4/B2+2/B12 (tile=8)（无裸 8+4
  等歧义变体；G3.2 用 12-RHS batch 表述）；详见 `logs/v20261228222000.txt`。
  commit `46ecc89…` + 附注标签 `stab61`（tag 对象 `9e604832…`，follow stab60）
  已推送 origin/gitlab；GitHub 镜像 main=46ecc89；RTD en 37010655 / zh
  37010656 finished at 46ecc89；push 验证同步提交+附注标签 `stab62`
  （follow stab61）。
- 结果（default/best solve）：L24 24/48/96CG 1.349/1.357/1.247×；L32
  1.720/1.878/1.950×；L48 1.010/1.632/1.251×（24CG prod1.306×）。SW-tuned
  best_mg 全部胜出。
- 新 `default_mg` 预设已应用到 `pyqsw/qsw/mrhs.py` 与 `pyqsw/_mrhs.py`：
  `dof=(12,4), mg_grid=(4,4,4,4), nv_iters=3, nv_tol=0.1, restart=20,
  coarse_max_iter=8, coarse_tol=1e-16, coarse_tol_factor=1e9, min_size=4,
  outer="fgmres", smoother="mr", mu_pre=1, mu_post=28`。Torch mixed 路径保持
  上游兼容；兼容回归测试更新。tune 修复：`tune_solver` 使用
  `_qsw_legacy_mg_outer_words`、前置 `fgmres-mu28-pre1` 共12臂、多 rank
  MPI-MAX/集体验收/rank0 缓存；`_mpi_compat` fallback Allreduce 死锁修复。
  SW 单 rank/2 rank tune 实机 PASS；本地 115 tests OK（2 skipped）；远程
  源码/库未改 sha `9a6dd30c…`/`1,614,911B 3eca94ab…`；0.4.1 已发布 PyPI/RTD
  （`logs/v20261228212500.txt`）。
- 标签消息修正（2026-12-28，`logs/v20261228223700.txt`）：stab61/stab62 附注消息
  改为规范 `follow <prev>, 1. ...; 2. ...; 3. ...; [claude code].`；stab61 新
  tag 对象 `9e604832…`（commit 46ecc89…），stab62 新 tag 对象 `6405af4d…`
  （commit 5ab50f9…）；用户授权后 force-with-lease 更新 origin/gitlab；工作簿/
  代码/C 库不变；sync 提交+附注标签 stab63（follow stab62）。

- 新版 form 收口（2026-12-29，`logs/v20261229143600.txt`）：新增随 sdist 的正式快速测试
  端口 `pyqsw/test/`（`python -m pyqsw.test --quick`）；`pyqsw/testing/` 保持非正式/
  文档示例门；docs 每侧补齐 4 个 `guide/*.py` 共 15 文件；C ABI 65/65 与
  `pyqsw/qsw/qsw.py` 同步；代码 0.4.1/工作簿/C 库不变；提交+标签 stab66 推送。
