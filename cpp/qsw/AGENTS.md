# AGENTS.md — cpp/qsw

Sunway SW64 原生 `pyqsw.qsw` 后端（PyQCU `qcu` 的 SW 移植）。当前实现：

- 单 rank 与 MPI 四维进程网格多 rank、c64/c128：
  - compact-parity Wilson hopping/dslash（含 dagger、四方向边界相位、halo 交换）；
  - 奇偶 Schur Wilson BiCGStab/CG 求解器及 Schur 伴随入口、迭代计数 getter；
  - 3D 色空间 Laplacian（plan -2，`T=1`）；
  - 确定性高斯 SU(3) 规范场生成（plan -1，按全局坐标生成，多 rank 无需通信）；
  - Stout 规范场涂抹（QUDA/legacy staple convention、`dir_ignore`、多步 ping-pong，
    多 rank 由 host 构造扩展 ghost 场后复用单 rank LDM 内核）；
  - Clover 场内禀项 `A = I + T` 及其逆、Clover dslash、Clover Dirac、
    Clover BiCGStab（对称奇 Schur）、prepare/reconstruct、multi-RHS；多 rank 用同一
    扩展 ghost halo 生成局部 Clover 场，其后场局部逆/应用/Dirac/求解器经 SW-MPI halo
    与全局点积运行。
- 已补充入口：`applyCloverBistabCgMultiRhsQsw`（planar compact 批量 Clover 求解）、
  `applyMultigridRestrictQsw`/`applyMultigridProLongQsw`/`applyMultigridCoarseDslashQsw`
  （MG 基础传递为 rank-local；粗网格算子经 host 4 遍 extended ghost halo
  + boundary 修正支持 MPI 多 rank）、`applyMultigridCoarseDslashWideQsw`
  （33-point coarse MG 算子：sitting + 8 nn + 24 diag；`qsw_mg_coarse_wide_ldm.h`，
  LDM 布局 center/neigh/mat/outrow，cap `(3*E+1)*T*elem<=96KiB`）、
  `applyMultigridACoarseSolveQsw`（coarse A BiCGStab 求解，返回迭代数；host double
  向量运算 + 复用 wide Dslash 作 matvec，支持 hop_diag=NULL=零对角）、
  `applyMultigridPhysicalProlongQsw`/`applyMultigridPhysicalRestrictQsw`（物理坐标
  A-MG 传递；null blocked `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]`、fine
  `[2,e,Xf,Yf,Zf,Tf/2]`、coarse `[E,Xc,Yc,Zc,Tc]`；现已复用 Strict-MG parity
  LDM/DMA kernel（两 parity 各一次 spawn，restrict 用向量相加合并），互伴随）、
  `applyMultigridBuildNullVectorsQsw`（block-subspace inverse iteration：随机列
  -> Clover BiCGStab 奇 Schur 求解 -> local CGS2；`nv_iters=0` 直接随机正交；
  host 实现复用 `applyCloverBistabCgQsw` 与 local-ortho，支持单 rank 与 MPI
  多 rank（全局求解 + 局部正交））、
  `applyMultigridStrictRestrictQsw`/`applyMultigridStrictProLongQsw`
  （deprecated Strict-MG 奇偶传递：fine 单 parity compact half-site `[e,Xf,Yf,Zf,Tf/2]`、
  null `[E,e,Xf,Yf,Zf,Tf]`（blocked 轴展平等价）、coarse `[E,Xc,Yc,Zc,Tc]`；
  `qsw_mg_strict_transfer_ldm.h` LDM/DMA 路径，cap 检查超限时 scalar 从核回落）、
  `applyMultigridStrictCoarseQsw`（Strict 粗网格 hopping 算子：fermion
  `[E,X,Y,Z,T]`、links `[2,4,E,E,X,Y,Z,T]`、可选 onsite `[idx,E,E,X,Y,Z,T]`；
  backward link 在 `q-mu` 以转置索引存储并共轭；`qsw_mg_strict_coarse_ldm.h`
  LDM/DMA 路径 + scalar 回落；多 rank 由 host boundary halo exchange/周期性
  回绕修正支持，保留 LDM 内核）、
  `applyMultigridStrictPrepareQsw`/`applyMultigridStrictReconstructQsw`/
  `applyMultigridStrictMatPCQsw`（Strict 奇偶预条件准备/重构/奇偶保持 hopping：
  compact half-site `[E,X,Y,Z,T/2]` 与 full `[E,X,Y,Z,T]` 转换，onsite
  `[idx,E,E,X,Y,Z,T]` 索引 1；`qsw_mg_strict_onsite_ldm.h`/`join_ldm.h`/
  `hop_ldm.h` LDM/DMA 路径 + scalar 回落；多 rank 通过 Strict hop/coarse
  boundary halo exchange 支持，MPI 全局点积使 VCycle/FGMRES 多 rank 可运行）、
  `applyMultigridStrictFineMatPCQsw`（Strict fine parity MATPC：
  `H_{1,0}`/`A_odd^{-1}`/`H_{0,1}`/`A_even^{-1}` 或奇偶对称序列后
  `out = in - κ² vec1`，复用 `spawn_dslash` 与 `spawn_clover_apply` 的 LDM 内核，
  校验正偶数几何/非平凡边界相位 fail-closed；复用 `spawn_dslash` MPI halo，
  支持多 rank（1/2/4-rank 上游 `test_strict.py` 契约与 2-rank SW Job `11840638`
  均通过）、
  Clover MG 生命周期入口（`applyCloverMultigridQsw`、`verifyCloverMultigridQsw`
  （先校验 `_MG_USE_OUTER_MODE_` accepted bits 0x00FF00FF/互斥组合，非法返回2；
  `_MG_NUM_LEVEL_<2` 或 `>18`（`1+(101-30)/4`）返回2；逐 transition 校验
  `set_ptrs[30+4t+0..3]` 非空（缺失返回1）；再对 `>5` 返回2（对齐上游 clamp/
  构造器顺序）；各 coarse level 参数 `E/X/Y/Z/T` 正且整除 parent、dtype 一致
  （不合法返回2），最后检查 fine preconditioned Clover 一致性；随后优先按 compact
  odd-Schur 资产布局校验（fine dims `[X,Y,Z,T/2]`、null `[E,12,X,Y,Z,T/2]`、
  parent=0 用 `S_1 = A_oo - kappa^2 H_oe A_ee^{-1} H_eo`、parent>0 用 coarse wide，
  逐 transition 投影误差 c64≤2e-3/c128≤1e-8、Galerkin c64≤5e-2/c128≤1e-6，
  支持 MPI halo）；若 compact 投影不匹配则回落历史 full-time 布局校验，兼容旧
  identity-state 契约。失败返回 1）、
  `applyCloverMultigridQsw` 还按上游拒绝 unsupported mode bits（打印
  `_MG_USE_OUTER_MODE_ mode bits=...` 返回 invalid）、`KUPL_REQUIRE_MG_CORRECTION=1`
  在 levels<=1 无粗层修正时 fail-closed（stderr 含 `requires levels>1`/
  `without an accepted coarse correction`），levels>1 真 MG 放行；
  null 指针打印 `null pointer`；其余入口同样校验 mode bits）、
  `applyCloverMultigridPreconditionerInitQsw`/`PreconditionerQsw`/
  `GroupSolveQsw`/`MultiRhsQsw`/`PreconditionerEndQsw`：levels=2 走真 Legacy-MG
  （复用 `applyCloverWideMgFgmresQsw`/Batch 内核与缓存，参数 `_MG_LEVEL1_*`、资产
  set_ptrs[30..33]；`PreconditionerQsw` 为 odd 半空间真 V-cycle：
  pre-smooth→restrict→coarse BiCGStab→prolong→残差→post-smooth；`GroupSolveQsw`
  真全解；`MultiRhsQsw` 按旧 planar `[parity][n_rhs]` 打包/解包，c128 非 mixed
  逐 RHS true MG，mixed c64-coarse `PYQSW_MG_FINE64=1` 走 fused batch wide MG）；
  levels=1 保留上游 fine-only reference solve；levels=2 mixed c128-fine/c64-coarse
  persistent V-cycle 已支持（c64 mirror assets/cache，Job11982447/11982492）；levels>2/
  不支持 outer mode 显式 fail-closed（不静默回退 fine BiCGStab）；c64 主循环
  容差下限 `4*FLT_EPSILON`；L8/L16 单 rank/2 rank 与 exact Galerkin、direct wide MG、
  独立 Clover BiCGStab、Dirac 全局真残差与独立 V-cycle 参考对齐通过（Job11981339/
  11981425/11981489/11981545/11980894/11980982/11981117））与
  `applyMultigridLocalOrthogonalizeQsw`
  （MG null-vector 块局部 CGS2 正交归一化，上游 `applyMultigridLocalOrthogonalizeQcu`
  对应项；`qsw_mg_ortho_ldm.h`，64 从核 LDM 块并行，`(E+1)*local_dim*elem<=96KiB`，
  块内 E 列两遍 MGS，输出与输入共享 plain/blocked 线性布局别名）；
- LDM/DMA 高带宽内核：现有单 rank 算子（Wilson dslash、Laplacian、向量/点积、Stout、
  Gauss、Clover make/inverse/apply、MG restrict/prolong/coarse dslash/ortho、
  Strict-MG parity restrict/prolong、粗网格 hopping、onsite/join/hop prepare/
  reconstruct/matpc）均已 LDM/DMA 化，
  详见下文 LDM 章节；多 rank 路径复用单 rank 内核并通过 extended ghost halo / SW-MPI 通信。
- `applyMultigridBuildStencilLocalQsw` 已实现本地 33-point coarse stencil 构建：
  按 (E,12,Xf,Yf,Zf,Tf)/(Xc,Yc,Zc,Tc) 布局，遍历 E 个 probe 与每个 coarse 输入
  块，将 block-local null vector 源定位到该块后复用 `spawn_dslash`/
  `spawn_clover_apply`（LDM 内核）计算 Schur S=V，再对 33 shifts 与输出块做
  Galerkin 收缩、重数归一并写 sitting/hop_nn/hop_diag；收缩循环按 c128/c64
  做一次性 dtype 分支的 typed 直访模板（避免逐元素 `wide_vecc_get/set` 调度）；
  方向映射与本库
  `applyMultigridCoarseDslashWideQsw` 对齐。C ABI 采用 KUPL 23 参数签名
  （CUDA 的 trailing `null_vectors_left` 仅保留在扩展符号
  `qswBuildStencilLocalWithLeft`，Python wrapper 传非 None 时使用该扩展）；
  window 下限按上游 `max_dim min(fine[dim], 3*block[dim]+2)` 计算，允许短时间
  压缩轴（如 Tf=3）。仍仅支持单进程 grid；实测 8^3×8→4^3×4 E=2 单位
  gauge/clover identity Galerkin 误差 ≤5.4e-16（本地与 SW Job `11821419`）。
- `applyMultigridBuildTransitionStencilQsw` 已实现 Galerkin transition stencil
  构建：输入 parent 33-point wide 算子（e 分量、parent 网格 Xf..Tf）与 child
  null vectors `[E,e,Xc,bx,...]`（E>0,e>0）；校验 coarsen factor 每轴 >=2（否则返回7），
  逐 child probe/input block 构造 localized parent 源并复用 `qsw_mg_coarse_wide_slave`
  LDM 内核应用 parent wide 算子，再按 33 shifts 收缩（同样用 c128/c64 typed
  直访收缩循环）、重数归一并写 child sitting/hop_nn/hop_diag；方向映射对齐
  coarse wide。实测 4^4→2^4 E=2,e=2 随机 parent 算子 Galerkin 误差 3.9e-16
  （Job `11822043`）。
- ABI 表面与上游对齐（51/51），最后 4 个 Strict 层级入口已实现：
  `applyMultigridStrictInitQsw` 校验 `_MG_NUM_LEVEL_`（2..5）、start_level、
  parity、各层 `E/X/Y/Z/T/max_iter/dtype`（偶正几何、dtype 一致）以及每层
  set_ptrs 资产（`60+4*(level-1)+2/+3` links/onsite，非最粗层还需 `+0` null
  vectors），在 `set_ptrs[80]` 建 `QswStrictHierarchy` 状态并由
  `strict_vcycle_ctx_build` 一次性分配持久 V-cycle 工作区（每层 9 个 compact
  向量及子层 full_rhs/correction 缓冲；`allocated_bytes=4096+ctx->bytes`，重复
  Init 返回 invalid）；`applyMultigridStrictEndQsw` 校验 magic/dtype 后释放
  ctx 工作区与 hierarchy 并清 `set_ptrs[80]`（dtype 不匹配返回 invalid 且保留
  槽位，空槽返回 0）。`applyMultigridStrictVCycleQsw` 复用持久 ctx（无 per-call
  分配，校验 hierarchy/start_level/parity；当 `set_ptrs[80]==0` 时按上游行为
  临时构建 ctx、运行后释放且不写槽位）支持任意合法 start_level 的多层递归
  V-cycle：非最粗层执行 StrictPrepare → 2 步（或 `params[56]>0` 指定步数）
  Richardson/MatPC 平滑 → 用该层 null vectors 的 StrictRestrict → 递归求解子层 →
  StrictProlong → 修正后 MatPC 残差再平滑 → StrictReconstruct；最粗层以
  StrictPrepare + host BiCGStab（StrictMatPC，容差取最粗层 `applyInitQsw` 记录的
  `argv[3+(level-1)]` 层 atol，要求有限正否则 StrictInit/临时 VCycle 返回
  invalid，max_iter 取层参数）+ StrictReconstruct 精确求解。`applyMultigridStrictFgmresQsw` 已实现真正
  右预条件 FGMRES：校验 hierarchy `start_level==1`、fine 几何/E=12/phase、
  coarse 参数匹配 level1 及工作区预算
  `((2*restart+5)*E_f*Xf*Yf*Zf*(Tf/2)+2*E_c*Xc*Yc*Zc*Tc)*element_bytes`
  （不足返回 memory）；在预算内划分 V(restart+1)、Z(restart)、r/w/x/
  smooth_image、coarse_rhs/out，并维护 H/cs/sn/g/y；新增
  `strict_fine_matpc_raw`/`strict_fine_prepare_raw`/`strict_fine_reconstruct_raw`/
  `strict_fine_smooth_raw`（复用 LDM dslash 与 Clover apply）；支持 warm start
  （`params[57]!=0` 用 full_out parity 半空间作初值）；每次预条件执行 fine
  smooth(nu_pre) → StrictRestrict → 递归 `StrictVCycle(start_level)` →
  StrictProlong → MatPC 残差 → fine smooth(nu_post)；Givens 旋转与 back solve
  更新 x，按上游约定 `final_true_residual` 为 compact 系统绝对残差并
  reconstruct full_out、写 iterations/converged/allocated_bytes。真实
  Gauss gauge/Clover + 3 层 hierarchy 探针 `probe_strict_fgmres_deep.py`
  （fine (4,4,2,4) E=12、level1 (4,2,2,4) E=4、level2 (2,2,2,2) E=2）本地与
  SW Job `11827030` 通过：c128 158 it、res=4.130e-7、全场 Clover Dirac
  rel=7.302e-9、warm its=0 diff=0；持久 ctx 化后 SW 复验 Job `11827263`/
  `11827314`/`11827356` 数值一致（c128 C_real 162.7ms、C_deep 658.8ms）。
- Strict hierarchy/FGMRES 大向量 LDM/DMA 从核卸载：新增 `QSW_STRICT_OFFLOAD_MIN=32768`，
  `strict_vdot`/`strict_vzero`/`strict_vcopy`/`strict_vaxpy`/`strict_vadd_scaled`/
  `strict_vscale_copy`/`strict_vsubmul`/`strict_vadd3`/`strict_vp_update` 在
  `n>=32768` 且 dtype 为 c64/c128 时调用 `dot_op`/`vec_op`（`qsw_dot_slave`/
  `qsw_vec_slave`，64 从核 LDM/DMA），否则回落 host 标量循环；`qsw_vec_slave`
  新增 mode 5 `out = alpha * a`（`qsw_internal.h` 同步注释）。SW Job `11828603`
  （3 层 VCycle ncompact=32768 rel=2.291e-7 deterministic finite）与 Job `11828709`
  （FGMRES fine_n=49152 c64 full_rel=1.979e-8/c128=1.104e-16 its=1 conv=1 finite）
  通过，验证卸载路径与 mode5。
- 修复 `applyCloverBistabCgQsw` 短步精确收敛分支：在 `sv=r-alpha*v` 后计算
  `norm2(sv)`，若有限且 `<=tol2` 立即执行 `x_o += alpha*pvec`、`iterations=iter+1`
  并退出，避免 c64 mass=1e6 在迭代前达到定点导致返回零解。
- 剩余边界：Clover MG 旧入口 levels=2 真路由（含 mixed fine64/coarse_c64 V-cycle）
  已实现并有 L8/L16 单/2 rank/mixed 证据；levels>2 递归层次与不支持 outer mode 显式 fail-closed；
  其余 cuTensor/QUDA 扩展入口待续。

## 文件

| 文件 | 说明 |
|---|---|
| `include/qsw_abi.h` | `Qsw` C ABI、状态码与全部导出入口 |
| `src/qsw_internal.h` | host→slave 参数结构：`QswDslashArgs`、`QswVecArgs`、`QswDotArgs`、`QswLaplacianArgs`、`QswStoutArgs`、`QswCloverMakeArgs`、`QswCloverInvArgs`、`QswCloverApplyArgs`、`QswGaussArgs` |
| `src/qsw_host.c` | 参数协议/边界相位校验、applyInit 状态表（mass/atol/csw/sigma）、applyEnd、分布/halo 交换、Krylov 宿主递推与全部 ABI 入口 |
| `src/qsw_slave.c` | 64 从核内核：Wilson hopping、向量更新、共轭点积部分和、Laplacian、Stout 投影/指数、Clover 构造/求逆/矩阵向量乘、Gauss 规范场生成 |
| `src/qsw_stout_ldm.h` | Stout LDM/DMA 从核内核模板（c128/c64 各 include 一次；中心 gauge/stapling/投影在 LDM 内完成） |
| `src/qsw_clover_make_ldm.h` | Clover 构造 LDM/DMA 从核内核模板（c128/c64；中心 gauge 72 行 + 6 对 plaquette 邻块矩阵 + 144 行输出驻留 LDM） |
| `src/qsw_gauss_ldm.h` | Gauss SU(3) 规范场 LDM/DMA 输出模板（c128/c64；空间块 72 行 link 生成后一次 strided DMA 写回） |
| `src/qsw_mg_coarse_dslash_ldm.h` | MG coarse dslash LDM/DMA 模板（c128/c64；空间块中心/邻块 spinor 与 sitting/hopping 行驻留 LDM） |
| `src/qsw_mg_transfer_ldm.h` | MG restrict/prolong transfer LDM/DMA 模板（c128/c64；fine/null/coarse 行分块 DMA 与 LDM double 累加） |
| `src/qsw_mg_ortho_ldm.h` | MG 局部 CGS2 正交归一化模板（c128/c64；每 coarse 块 E 列 local_dim 向量驻留 LDM，两遍 MGS） |
| `src/qsw_mg_coarse_wide_ldm.h` | MG 33-point coarse Dslash LDM/DMA 模板（c128/c64；center/neigh/mat/outrow，含 8 nearest + 24 diagonal hops） |
| `src/qsw_mg_strict_transfer_ldm.h` | Strict-MG 单 parity restrict/prolong LDM/DMA 模板（c128/c64；fine/null/coarse 分块 DMA，double 累加） |
| `src/qsw_mg_strict_coarse_ldm.h` | Strict-MG 粗网格 hopping LDM/DMA 模板（c128/c64；center/neighbor/link/outrow 驻留 LDM，backward 转置共轭） |
| `src/qsw_mg_strict_onsite_ldm.h` | Strict-MG full→compact parity onsite 变换 LDM/DMA 模板（c128/c64） |
| `src/qsw_mg_strict_join_ldm.h` | Strict-MG compact parity→full join LDM/DMA 模板（c128/c64） |
| `src/qsw_mg_strict_hop_ldm.h` | Strict-MG compact parity hopping LDM/DMA 模板（c128/c64；可选 base-minus-hop） |
| `make.sh` | `swgcc` 构建脚本，产物 `libpyqsw_qsw.so`（不入库） |

## 数据协议

- `params int32[58]`：格点/网格、`_PARITY_`（目标 parity）、`_DATA_TYPE_`
  （c64=2 / c128=3）、`_DAGGER_`（12）、`_MAX_ITER_`、`_SET_INDEX_`（状态槽）、
  `_SET_PLAN_`（-2 Laplacian、-1 Gauss/Stout、0/1/2 Wilson/Clover/solver）、
  `_SEED_`（52，Gauss 种子）。
- `argv real[8]`：`mass`、`atol`、`sigma`、…、`csw`；实类型由 dtype 决定。
- `set_ptrs int64[101]`：槽 100 为四方向边界相位位掩码（bit d set => p_d=-1）。
  普通状态槽 `params[_SET_INDEX_]` 仅允许 0..29（30+ 为 MG 资产保留），
  `applyInitQsw`/`applyEndQsw` 越界或 set_ptrs/params 空指针 fail-closed 返回 invalid；
  越界/保留槽在 stderr 打印 upstream 兼容诊断（`params[_SET_INDEX_] is outside set_ptrs`
  或 `reserved for multigrid assets, ordinary transactions are limited to
  [0, _SET_PTRS_COARSE_BASE_)`），空指针打印 `set_ptrs/params pointer is null`；
  Strict Init/VCycle 的 `allocated_bytes` 结果指针必须非空（否则 invalid）。
- 布局：规范场 `[2,3,3,4,X,Y,Z,T/2]`；compact 费米子 `[4,3,X,Y,Z,T/2]`；
  整体求解费米子 `[2,4,3,X,Y,Z,T/2]`；单 parity Clover 场 `[4,3,4,3,X,Y,Z,T/2]`
  （组件主序，矩阵元 `row*12+col`，`row=spin_out*3+color_out`、`col=spin_in*3+color_in`）。
  `site=((x*Y+y)*Z+z)*(T/2)+t2`，`t=2*t2+(((x+y+z)&1)^parity)`。
- `applyInitQsw` 记录当前 `_SET_INDEX_` 槽的 mass/atol/csw/sigma 与边界相位；
  `applyEndQsw` 使槽失效但保留迭代计数供 getter 读取。所有需要质量/耦合的操作
  （Clover/Stout/solver）要求先对当前槽调用 `applyInitQsw`。

## 构建

```bash
source /usr/sw/SACA/setenv-All-SACA
bash cpp/qsw/make.sh          # 生成 cpp/qsw/libpyqsw_qsw.so
```

host/slave 分别 `-mhost`/`-mslave` 编译后用 `swgcc -mdynamic -shared` 链接；
Python 侧 `pyqsw/qsw/qsw.py` 通过 ctypes 加载（`PYQSW_QSW_LIB` 可覆盖路径）。
从核 Stout/Gauss 使用 `sin/cos/acos/sqrt/pow/log`，`make.sh` 自动检测并链接
`-lm -lm_slave`（SW 工具链下实测可用且不破坏 slave section）。

多 rank 支持在 host 端用 `dlopen("libmpi.so.0")` 动态绑定 MPI（`-DQSW_WITH_MPI`
仅用于编译期 MPI 头文件类型/常量；不要链接 `libmpi`，SW 工具链下会破坏 slave
section 布局导致从核 CPE 异常）。`make.sh` 在存在
`/usr/sw/mpi/mpi_current/include` 时启用该绑定；单 rank（grid 全 1、node_size=1）不
初始化 MPI、不加载 libmpi。

## 多 rank 协议

- rank-local 场是全局 compact 场切片：gauge 起点 `(cx*lx, cy*ly, cz*lz, ct*(lt/2))`；
  rank 线性化 `rank = ct + Gt*(cz + Gz*(cy + Gy*cx))`（x 慢、t 快）。
- Wilson dslash 方向 `d` 且 `grid[d] > 1`：低面原始源旋子发给 rank-minus（供对方
  高面前向 hop），高面预计算后向 hop 贡献发给 rank-plus（供对方低面后向 hop）；本地
  kernel 跳过跨 rank 边界 hop，只在全局 wrap 乘 `phase[d]`。求解器点积本地部分和经
  `MPI_Allreduce` 求和。
- Laplacian（`T=1`）使用 3 方向面 halo（`send_fwd` 原始低面、`send_bwd` 高面
  `U_d^dag psi` 贡献），host 以 2 次 slave spawn 完成（打包 + 计算）。
- Gauss 规范场每 rank 独立生成局部 links，RNG 使用全局格点坐标
  `(cx*lx+x, cy*ly+y, cz*lz+z, ct*lt+t_local)`，因此多 rank 结果与单 rank 全局场切片
  逐位一致（2 rank x/t 切分实测 maxdiff=0）。
- 多 rank Stout/Clover：host 在 `mpi_mode` 下调用 `build_halo_gauge()` 构造
  `(X+2,Y+2,Z+2,T+2)` 的全4D一格 ghost 扩展 compact gauge：先由本地 compact 场展开到
  扩展 full 场 `[Xe,Ye,Ze,Te,36]`，按 x→y→z→t 顺序做 4 遍 halo sweep（每遍只交换
  已扩展维的切片；节点内 peer 走 node-local comm/local rank，跨节点走 COMM_WORLD/
  global rank；grid[d]==1 时本地周期拷贝），转换为扩展 compact gauge，调用单 rank
  Stout/Clover make 内核，再抽取 interior 回本地 compact 场。一格 ghost 对 Stout 与
  Clover plaquette 的 Chebyshev≤1 邻域足够。Clover 的 inverse/apply/Dirac/solver/
  multiRhs 全部支持多 rank（局部操作 + SW-MPI dslash halo + 全局点积 Allreduce）。
  2 rank x/t 切分验证 Stout maxdiff=0、Clover make maxdiff=0、Dirac rel≈3e-17
  (c128)/9e-9(c64)、solver true_rel≈5.5e-9/1.6e-7；L24 真实 gauge 6 rank grid
  `(3,1,1,2)` 实测（初始 Job `11806662`/`11806741`）：Stout 4.50s 冷/3.67s 热每步、
  Clover make+inv p0≈6.24s/p1≈5.53s；优化后（Job `11807344`/`11807549`）：
  Stout 2.98s 冷/2.14s 热每步、Clover p0≈3.62s/p1≈2.92s，inv 误差仍≈4-8e-16、
  unit≈3-5e-14。跨节点 2 节点 `-N 2 -np 1 -cgsp 64`（Job `11807755` Stout、
  `11807835` Clover）local=0/1、global=0/1，Stout 全组合 maxdiff=0、Clover make
  maxdiff=0 / Dirac rel 3.3e-17/9.1e-9 / solver true_rel 5.5e-9/1.6e-7，与单节点
  一致，确认 cross-node root 走 COMM_WORLD/global rank。进一步 `-N 2 -np 3 -cgsp 64`
  （Job `11809929`，grid `(3,1,1,2)`，local `(4,4,4,4)`）两节点各 3 rank：
  local=0..2/3、global=0..5/6（同节点 peers 走 node-local comm/local rank，跨节点
  peers 走 COMM_WORLD/global rank），Stout 与 Clover make p0/p1（c128/c64）全部
  maxdiff=0，验证同一作业混合节点内/跨节点通信正确。
- L24 真实 gauge 12 rank/2 节点生产（`bsub -N 2 -np 6 -cgsp 64 -share_size 8192`，
  grid `(6,1,1,2)`，local `(4,24,24,32)`，c128，Job `11816844` Stout /
  `11816942` Clover）：每节点 6 rank（local=0..5/6、global=0..11/12），全部 finite；
  Stout 热步 1.13–1.24s/rank、unit≈3.0–5.2e-14；Clover make+inv p0≈2.10–2.14s、
  p1≈1.40–1.42s、inv 5.5–7.8e-16。较 6 rank 单节点（Stout 2.14s、Clover
  p0 3.62s/p1 2.92s）约 1.7–2.1×，验证真实生产跨节点 SW-MPI 路由与扩展 halo。
- L32 真实 gauge 8 rank/2 节点 Stout 生产（Job `11818255`，`-N 2 -np 4 -cgsp 64
  -share_size 8192`，grid `(4,1,1,2)`，local `(8,32,32,32)`，c128）：LIME 加载
  16.47–17.13s/rank，Stout 冷 4.47–5.12s、热 3.96–3.97s/rank，输入/输出 unitarity
  ≤6.55e-14，finite=True；8 rank 跨两节点（每节点 local 0..3、global 0..7），验证
  更大体积真实生产扩展 halo 与 SW-MPI 路由。
- L24 真实 gauge 12 rank/2 节点 Clover 求解生产（Job `11818679`，grid
  `(6,1,1,2)`，local `(4,24,24,32)`，c128，mass=0.1/csw=1.0/atol=1e-6）：每 rank
  先建 p0/p1 Clover+inv（p0≈1.65–2.21s、p1≈1.38–1.90s），随后分布式
  `applyCloverBistabCgQsw` 解随机 full compact RHS：11 次迭代、1.46–1.68s/rank，
  finite=True；全局真残差 rel=9.666e-08（与 atol=1e-6 一致），验证跨节点
  Clover 求解器与全局点积/halo 通信。
- **extended halo 优化**：`QswStoutArgs`/`QswCloverMakeArgs` 增加 `box_lo[3]`/
  `box_ext[3]`，由 host 多 rank 分支设为 interior `lo=(1,1,1), ext=(X,Y,Z)`；
  `qsw_stout_ldm.h`/`qsw_clover_make_ldm.h` 只遍历 interior 空间块（跳过 ghost 区
  计算），全维 dims 仍用于邻居/索引/stride；host 转换用内联 `halo_copy_cplx`
  （c128 两次 8B、c64 一次 8B，避免逐元素 libc memcpy 调用），`extract_halo_gauge`/
  `extract_halo_clover` 改为按 `(x,y,z)` 连续 t2 内循环（利用 `t2e=t2+bit`
  的关系），L24 Stout 热步 3.67s→2.14s（1.71×）、Clover p1 5.53s→2.92s（1.89×）。

## 数值口径与内核

- Wilson：裸 hopping `H psi(x)=Σ_μ[(1-γ_μ)U_μ(x)psi(x+μ)
  +(1+γ_μ)U_μ(x-μ)^†psi(x-μ)]`；`M=I-κH`，`κ=1/(2m+8)`；奇偶 Schur 求解器与
  CG 正规方程同前。
- Laplacian：`Lψ=6ψ-Σ_d[U_d(x)ψ(x+d)+U_d(x-d)^†ψ(x-d)]`，周期边界。
- Stout：`S=Σ_{μ≠ν,ν≠dir_ignore}(U_ν(x)U_μ(x+ν)U_ν(x+μ)^†
  + U_ν(x-ν)^†U_μ(x-ν)U_ν(x-ν+μ))`（legacy 将两处 `U_ν^†` 换成逐元素 `conj(U_ν)`）；
  `Q=ρ(S U^†-U S^†)/2` 去迹后 `exp(iQ)U`；使用 Cayley–Hamilton SU(3) 指数闭式与小
  `|Q|` Taylor 极限；`dir_ignore` 方向逐位复制原链接；内部 double 运算后按 dtype 回写。
- Gauss：与 PyQCU KUPL 相同的 mix64 + Box–Muller 确定性正态分布与 Gell-Mann 生成元，
  `H=Σ_a x_a T^a`，`U=exp(i σ H)`（无迹 Hermitian，走 `st_su3_exponential`）；
  `σ=0` 精确输出单位阵；`σ<0`/非有限值拒绝。
- Clover：`A=I+T`，`T=-(κ csw/8)Σ_{μ<ν}σ_{μν}F_{μν}`，`F=Σ四 plaquette - h.c.`
  （anti-Hermitian 约定），`σ_{μν}=γ_μγ_ν`，布局 `[4,3,4,3,X,Y,Z,T/2]`（单 parity）。
  `applyCloversQsw` 输出 A 与 A^{-1}（12×12 部分主元 Gauss–Jordan，double 内部）；
  `mode 0/1/2` 矩阵向量核分别实现 `A x`、`A x-s y`、`x-s A y`。
  `applyCloverDslashQsw` 对裸 hopping 输出乘 `A^{-1}`；`applyDslashQsw` 乘调用方给定
  Clover 矩阵；`applyCloverDiracQsw` 实现
  `out_e=A_ee in_e-κH_eo in_o`、`out_o=A_oo in_o-κH_oe in_e`。
  `applyCloverBistabCgQsw` 采用默认对称奇 Schur 预条件
  `M_sym=I-κ² A_oo^{-1}H_oe A_ee^{-1}H_eo`，右端
  `b__o=b_o+κH_oe A_ee^{-1}b_e` 再乘 `A_oo^{-1}`；收敛阈值
  `rtol=max(atol,4ε)`（相对 `A_oo^{-1}b__o`），解后重构
  `x_e=A_ee^{-1}(b_e+κH_oe x_o)`；解后必须用全场 `M x` 独立重算真残差
  `||M x-b||`，验收阈值 `max(atol,2048ε_f32/128ε_f64)*max(||b||,1)`，非有限或
  超限打印 `PYQSW::CLOVER_BISTABCG: true residual ... exceeds tolerance ...`
  并返回 internal（fail-closed）；`params[57]`（`_USE_INITIAL_GUESS_`）非零时
  从 `fermion_out` odd 块读取初值 `x_o`，计算 `r=rhs_sym-M_sym x_o`，若初值残差
  已满足容差则 0 迭代直接重构（warm start）；`applyCloverBistabCgDslashQsw`
  按上游 KUPL/torch ABI 计算 Schur complement
  `S_p = A_p in - κ² H_{p,1-p} A_{1-p}^{-1} H_{1-p,p} in`（读取 `clover[p]` 与
  `clover_inv[1-p]`，不乘 `A_p^{-1}`；内部 BiCGStab 的 `clover_msym_apply` 仍用
  `M_sym=A_oo^{-1}S_o`）；`PrepareQsw`/`ReconstructQsw` 对应 CUDA 同名入口语义。

## 实测记录（2026-12-24，SW 计算节点）

- Laplacian（Job `11795765` 单 rank / `11795574` 2 rank）：c128 rel≈`1.1e-16`，
  c64 rel≈`7.0–7.1e-8`。
- Stout/Clover/Clover solver（Job `11796968` 单 rank 4⁴）：
  - 2³×2 对照本地 torch 参考：Stout quda/legacy c128 rel ~`2e-16`；Clover A rel ~`3e-17`、
    inverse rel ~`2e-16`、Clover dslash rel ~`3e-16`；
  - 4⁴ c128 Stout 单步约 `1.68 ms`（c64 约 `1.97 ms`），幺正误差 c128 `1e-13`、
    c64 `2.4e-7`，in-place utility 与 dir_ignore 方向保持逐位一致；
  - 4⁴ Clover make+inverse 每 parity 约 `2.3 ms`，inverse 误差 `6.7e-16`；
    Clover dslash 约 `2.45 ms`；
  - 4⁴ c128 Clover BiCGStab 7 迭代真残差 `6.7e-9`，约 `18.5 ms`；prepare/reconstruct
    与 solver 解重构误差 0；
- Gauss 规范场（Job `11797197` 单 rank / `11797374` 2 rank）：c128 幺正误差
  `6e-14`、c64 `1.2e-7`、同 seed 逐位确定、σ=0 精确单位阵；2 rank x/t 切分与全局
  单 rank 场 maxdiff=0。
- 注：并发提交两个 MPI 作业时曾出现 `SWCH ... Create rq failed: Cannot allocate
  memory`；等待前一个作业结束或串行提交后恢复，非代码问题。

## 约定

- 不修改 `refer/git-rep/PyQCU` 子库；新增代码与注释遵循仓库 form 约定，`.so/.o/build`
  不入库。
- 扩展必须保持同一 ABI，并补数值回归与 SW 计算节点实测；多 rank 未实现路径必须
  fail-closed。


## LDM/DMA 高带宽内核与 SW-MPI 多级 rank（2026-12-24 08:43 追加）

### LDM 布局与搬运
- 从核私有 LDM 池：`QSW_LDM_POOL_BYTES = 3 * 32768 = 96 KiB`，三个 32 KiB 对齐缓冲
  （`qsw_ldm_pool`），由 `__thread_local` 声明；每个从核独立使用。
- DMA 封装：`qsw_dma_rows_get/put(dst, host, row_stride_elems, nrows, len, elem)` 将
  分量主序 host 张量的 `nrows` 个连续长度 `len` 的 site 段经
  `CRTS_dma_get_stride`/`CRTS_dma_put_stride` 搬入/搬出 LDM；小块 contiguous 走
  `CRTS_dma_get/put`。所有长度/步长做 `INT_MAX` 边界检查并设置 `args.error` fail-closed。
- 对齐/布局：LDM 内始终为 `[component][site]` 行主序；host `field[comp][HS]` 与
  gauge `[parity][row][col][dir][HS]` 通过 stride 参数直接 gather，不需要 host 重排。

### 已 LDM 化内核（已对齐 CUDA-qcu 实现经验）
- **Wilson dslash**：按空间 `(x,y,z)` 块（每块含全部 `Ht = T/2` 个 t2 站点）分配给
  64 从核；输出块 `12*Ht`、源块 `12*Ht`、gauge 块 `6*Ht` 全部驻留 LDM。
  - 借用 CUDA-qcu `get_u` 的 6-complex 压缩：SU(3) link 仅 DMA 前 6 个矩阵元（row-major
    前两行），在 LDM 内用 `U[6]=conj(U1*U5-U2*U4)` 等恢复第三行，gauge 带宽降为 2/3；
    要求输入 gauge 为真实 SU(3)（det=1），物理格点 gauge/LIME 配置满足此前提。
  - 空间前向/后向和 y/z 邻块通过 DMA 搬入 LDM；时间方向利用 compact parity 的 t2 折叠
    在 LDM 块内循环移位（前向 `tf=t2+b`，后向 `tb=t2-(1-b)`），并处理多 rank 跨 rank
    `recv_fwd/recv_bwd`（phase2 LDM MR 内核）；phase1 send 打包仍沿用直接核。
  - 8³×16 c128 单步 dslash：旧直接主存内核 ~8.84 ms → LDM ~1.72 ms（不压缩）→
    压缩 gauge 后 ~1.65 ms（约 5.35× 加速，Job `11798901`/`11799274`）。
- **向量更新 `qsw_vec_slave`**：每个从核按连续 chunk（32 KiB/LDM 缓冲）用 DMA 搬入
  a/b/c，在 LDM 内完成 mode 0–4 运算，再 DMA 写回；支持 out 与输入 alias。
- **共轭点积 `qsw_dot_slave`**：a/b chunk 经 DMA 入 LDM，double 累加部分和。
- **Clover apply `qsw_clover_apply_slave`**：按 site tile 将 144 个矩阵 slot 和 12 个
  向量分量用 strided DMA 搬入 LDM，在 LDM 完成 mode 0/1/2；对 tile 内矩阵扫描
  6×6 off-diagonal block，若全零自动走块对角快速路径（每个 spin block 6×6），
  通用稠密输入自动回落 12×12，保持对外部任意 Clover 矩阵的正确性。
- **追加 LDM 化（Job `11801903`/`11803140`）**：单 rank Laplacian 改用 z-line LDM 块
  （per-core (x,y) line 的 3*Z 源/输出与 9*Z gauge line，z 循环移位，x/y 邻线 DMA
  gather）；Clover inverse 改为 LDM tile 分块 Gauss-Jordan（double 内部，DMA 写回）；
  Stout 涂抹新增 LDM/DMA 内核（`qsw_stout_ldm.h`）：每个空间 (x,y,z) 块一次 strided
  DMA 搬入全部 72 行 gauge（两 parity × 4 方向 × 9 矩阵元 × Ht），输出方向 μ 使用
  私有 staple 缓冲（18 行）与邻块矩阵工作区（最多 6 个 9×Ht 矩阵，总 144 行 ≤ 96KiB，
  c128 Ht≤42 / c64 Ht≤85），邻块 link 以一次 9-row strided DMA 搬入并在两个 parity
  间复用；投影/SU(3) 指数/复乘全部留在 LDM，最后按 parity 两次 DMA 写回。8³×16 c128
  单步 Stout：直接核 75.865ms → LDM 32.901ms（2.31×）；16³×32 c128 1365.265ms →
  525.338ms（2.60×）；c64 8³×16 65.500ms → 27.601ms（2.37×，Job `11803177` 同节点
  直接核对照 / `11803140` LDM）；c128 相对纯 NumPy Stout 参考 rel≈1.2e-14、c64
  rel≈8.6e-8，in-place/多步与幺正误差通过。
- **Clover 构造 LDM 化（Job `11803697`/`11803814`）**：新增模板 `src/qsw_clover_make_ldm.h`
  （c128/c64），每个空间 `(x,y,z)` 块一次 DMA 搬入 72 行中心 gauge，6 对 `(mu,nu)`
  各将 4 个 plaquette 项所需邻块 link 以 9-row strided DMA 去重预载到最多 12 个 LDM
  slot（空间中心/时间折叠仍读中心 C），4 项连乘、F-F† 与 sigma⊗F 累加在 LDM 内完成，
  输出 144 行（`[row12][Ht]`）最后乘 factor+I 并一次 DMA 写回；总 333 行，cap 为
  c128 Ht≤18（T≤36）、c64 Ht≤36（T≤72），超限回退直接核。实测同节点直接核对比如下
  （16³×32 c128：直接 785.804/786.779ms → LDM 223.382/222.902ms，约 3.52×；
  8³×16 c128 p1：45.078ms → 15.743ms，2.86×；8³×16 c64 p1：40.960ms → 13.357ms，
  3.07×；inv 误差 c128≈6.7e-16/c64≈3e-7；LDM 与直接核 norm/sum 一致）。
- **Gauss 生成 LDM 化（Job `11804225`/`11804332`/`11804380`）**：新增模板
  `src/qsw_gauss_ldm.h`（c128/c64），每空间 `(x,y,z)` 块在 LDM 内生成两 parity ×
  4 方向 × 9 元 × Ht 的全部 link（72 行），一次 strided DMA 写回；保持 gg_make_su3
  的 gsite/parity/direction 完全一致，支持单/多 rank（按 coord 计算 gsite）。cap 为
  `72*Ht*elem <= 96KiB`（c128 Ht≤85、c64 Ht≤170），超限回退直接核。实测同节点对照：
  8³×16 c128 27.703ms→16.261ms（1.70×）、c64 27.321ms→16.030ms（1.70×）、
  16³×32 c128 440.578ms→248.329ms（1.77×）；LDM 与直接核 norm/first/last 打印位
  一致，2 rank x2/t2 与全局单 rank 场 maxdiff=0。
- **MG coarse dslash LDM 化（Job `11804993`/`11805079`）**：新增模板
  `src/qsw_mg_coarse_dslash_ldm.h`（c128/c64）：每空间 `(x,y,z)` 块中心 spinor 全 E 行×T
  一次 strided DMA 入 LDM；每 E_out 将 sitting 行与各方向 hopping 两矩阵按 E 行×T
  搬入 LDM，空间 ±x/±y/±z 邻块 spinor 同样搬入，时间 ±1 在 LDM 中心行内折叠，结果
  按 E_out 行 T 连续 DMA 写回；总 `(5*E+1)*T` 行，cap `(5*E+1)*T*elem<=96KiB`（例如
  E=24,T=32 c128 约 62KiB），超限回退直接核。实测同节点对照：E=8 8³×8 c128
  35.097→7.714ms（4.55×）、c64 33.225→6.146ms（5.41×）；E=24 4³×16 c128
  66.383→8.195ms（8.10×）；E=16 8³×8 c128 126.484→19.869ms（6.37×）；正确性相对
  NumPy 参考 rel c128≈2.5e-16、c64≈9.8e-8，norm/first/last 与直接核一致。
- **MG restrict/prolong transfer LDM 化（Job `11805608`/`11805740`）**：新增模板
  `src/qsw_mg_transfer_ldm.h`（c128/c64）：
  - restrict：每从核负责 coarse 空间块 `(xc,yc,zc)`；先将该块内 `bx*by*bz` 个 fine
    空间位置各 12 分量×Tf 用 strided DMA gather 到 LDM（12*Nsp*Tf），再对每个输出分量
    eo 流式搬入每个 fine 空间位置的 null 块（12*Tf），在 double Qsw_acc 累加器中做
    `sum conj(null)*fine` 收缩（按 tc 分块），最后每个 eo 的 Tc 输出连续 DMA 写回。
  - prolong：每从核负责 fine 空间块 `(xf,yf,zf)`；一次搬入对应 coarse 空间块 E×Tc，
    对每个 fine 分量 e_idx 搬入 null 的 E 行×Tf（行跨 12*fvol），在 LDM 内与 coarse
    合并后 Tf 输出连续 DMA 写回。
  - cap：prolong `(E*(Tc+Tf)+Tf)*elem<=96KiB`；restrict `(24*Nsp*Tf*elem +
    Tc*16 + Tc*elem + 16)<=96KiB`，超限回退直接核。实测同节点对照（LDM/直接）：
    fine 8³×8→coarse 4³×4 E=4 c128 restrict 3.120→0.917ms（3.40×）、prolong
    6.976→1.237ms（5.64×）；c64 restrict 3.097→0.876ms（3.54×）、prolong
    6.883→1.142ms（6.03×）；fine 16³×4→4³×2 E=8 c128 restrict 23.682→3.842ms
    （6.16×）、prolong 37.244→6.028ms（6.18×）；fine 8³×16→4³×8 E=24 c128
    restrict 33.531→2.488ms（13.48×）、prolong 39.584→3.422ms（11.57×）；参考
    rel c128 restrict≈5.8e-16/prolong≈8.9e-17，c64≈1.6e-7/5.7e-8；csum/fsum 打印位
    与直接核一致。至此现有 `cpp/qsw` 单 rank 算子（Wilson/Laplacian/Stout/Gauss/
    Clover/Clover 求解器/MG 基础）全部具备 LDM/DMA 路径。
- **仍有优化空间（下一步）**：Clover apply 的 DMA 仍搬 144 slot（可进一步按
  6×6/36-complex 压缩打包降带宽）；Clover make 在输出 parity 循环内按 site 块重复预载
  邻块；Stout 邻块矩阵仍按输出方向流式 fetch（可进一步做空间块缓存/结果复用，并向量化
  SU(3) exp）；Gauss 计算仍以标量 SU(3) exp 为主（可进一步 SIMD/单精度分支）；多 rank
  Stout/Clover 计划按 face/corner halo 扩展同一 LDM 内核。

- **base MG 多 rank 与 ABI 对齐**：`resolve_mg_state` 不再拒绝 MPI 几何；
  restrict/prolong 保持 rank-local（上游 `test_multigrid.py` 语义），
  `applyMultigridCoarseDslashQsw` 与 `applyMultigridCoarseDslashWideQsw`
  通过 `build_mg_full_halo`（component-major `[E,X,Y,Z,T]` 扩展 (X+2,Y+2,Z+2,T+2)
  四维 ghost，x→y→z→t sweep）与边界 delta 修正跨 rank 邻居（宽核 33 shifts
  与 24 diag 映射），`applyMultigridBuildNullVectorsQsw` 支持多 rank（全局
  Clover 求解 + 局部 CGS2）。上游 `test_multigrid.py` Qsw 适配版本地
  1/2/4 rank 全 PASS；SW 单 rank Job `11842538` DONE（含短时间 stencil：
  `short_time_stencil=9.271e+01`、null_gram=4.172e-7）与 2-rank Job
  `11842392` DONE（restrict=1.257e-8、coarse=6.147e-8、coarse_wide=1.296e-7、
  null_gram=4.768e-7）以及 4-rank Job `11844656` DONE（restrict=1.257e-8、
  coarse=6.125e-8、coarse_wide=1.283e-7、null_gram=4.172e-7）。分布式
  verify Galerkin 由 `verify_spawn_coarse_wide` 复用同一 halo 修正执行，SW
  2-rank legacy MG Job `11843482` DONE（levels=2 verify=0、levels=1 verify=2）。
  另 `applyCloverBistabCgDslashQsw` 修正为上游
  `S_p = A_p - κ² H A_{1-p}^{-1} H`（此前误实现为 `M_sym=A_oo^{-1}S_o`，
  导致短时间 stencil Galerkin 误差 6.5e-3），新增
  `test_native_clover_schur_dslash_general` 与
  `test_native_mg_short_time_stencil`（Tf=3/bt=1 builder Galerkin +
  `null_vectors_left` 扩展；本地 37 tests OK、qsw 29）；local builder 与
  transition builder 改为 `source` 初始 calloc + 每次只清理当前 block（不再
  memset 全格点），并把 33 shift multiplicity 预计算到 `mult[33]`（循环外），
  降低 host 侧开销且输出与 SW Job `11845747` 一致；C ABI 拆分 23 参数主入口 +
  `qswBuildStencilLocalWithLeft` 扩展，修复 KUPL 直接 ctypes 调用读取
  未传第 24 参数的段错误。

- **Strict-MG 多 rank 与通用 gauge**：`applyMultigridStrictCoarseQsw`/
  `StrictMatPCQsw`/`StrictPrepareQsw`/`StrictReconstructQsw` 不再拒绝 MPI 几何；
  多 rank 时 host 对 rank 边界 face 交换源场/backward-link 并用 `(-wrong+true)`
  修正单 rank 周期性回绕项（Strict hop 含 base-minus-hop 符号、compact parity
  时间折叠与各维度 1-cell face 布局；`qsw_comm_for_rank` 走 local/global rank），
  `strict_vdot` 在 `mpi_multi()` 时对 double 实部/虚部做 `MPI_Allreduce(SUM)`，
  因此 `StrictInit/VCycle/Fgmres` 在 MPI 多 rank 下也可运行。上游
  `pyqcu/testing/kupl/test_strict.py`（本地临时 Qsw 适配版）在 1/2/4 rank 全通过
  （2-rank c64_max=1.69e-7、c128_max=3.06e-16，fine_c64=2.35e-9、vc c128=9.13e-14、
  fgmres c128=1/6.25e-14）；SW 计算节点 2-rank Job `11840638`（`-n 2 -cgsp 64`）
  DONE：PASS ranks=2 c64_max=9.614e-8/c128_max=3.247e-16、fine_c64=2.614e-9、
  transfer c64=4.834e-8、fgmres c64=1/1.198e-6、c128=1/6.246e-14、vcycle
  c64=6.376e-8、c128=9.125e-14。
  Wilson/Clover LDM dslash 的 6/9 SU(3) gauge 压缩保留快速路径：`gauge_recon_ldm_*`
  逐时间片检查前两行正交归一（c64 tol 1e-4、c128 tol 1e-10），满足时才用叉积
  重建第三行；否则通过 `QSW_GAUGE_RECON_OR_GENERAL` 重新 DMA 全部 9 行（9/9
  gauge 带宽），使非酉随机 gauge（上游 Strict FineMatPC 线性测试）与通用 3×3
  link 也正确。新增 `test_native_wilson_dslash_general_gauge`（35 tests OK）覆盖
  c64/c128 非酉 gauge dslash 与 Python 参考一致。

### SW-MPI 本地 rank / 全局 rank 划分
- `dlopen("libmpi.so.0")` 额外绑定 `MPI_Comm_split`/`MPI_Comm_split_type`/
  `MPI_Comm_free`/`MPI_Get_processor_name`/`MPI_Allgather`（可选，缺失时退化）。
- 启动 MPI 后建立 node-local communicator：优先用 `MPI_Get_processor_name` 节点名
  hash + `MPI_Comm_split(MPI_COMM_WORLD, color, global_rank)` 得到同节点 rank 组
  （local rank 按 global rank 排序；若名称不可用则回退 `MPI_COMM_TYPE_SHARED`）。
  `MPI_Allgather` 得到 `global_rank -> local_rank` 映射表 `g_rank_local_map`。
- 语义清晰区分：
  - **global rank/size**：`MPI_COMM_WORLD` rank/size，用于四维进程网格
    `grid=(Gx,Gy,Gz,Gt)` 分解、rank 线性化与 `params[_NODE_RANK_]/[_NODE_SIZE_]`
    （沿用 PyQCU 约定，虽名为 NODE 但实际传全局 MPI rank/size）。
  - **local rank/size**：同节点共享域内的 SW-MPI rank/size，通过
    `getMpiLocalRankQsw()/getMpiLocalSizeQsw()`（Python `mpi_local_rank()/mpi_local_size()`）
    及 `getMpiGlobalRankQsw()/getMpiGlobalSizeQsw()` 暴露。
- halo 通信路由 `qsw_comm_for_rank(global_peer, &peer_rank, &comm)`：
  - 若 peer 在同一 node 的 local communicator 映射内：使用 `g_mpi_local_comm` +
    **local rank**（核组间/节点内通信）；
  - 否则使用 `MPI_COMM_WORLD` + **global rank**（跨节点通信）。
  - Wilson dslash 4 方向面 halo 与 Laplacian 3 方向 halo 均走该路由；全局点积
    `MPI_Allreduce`、barrier 和进程栅格坐标仍用 `MPI_COMM_WORLD` 全局 rank。
- 实测：Job `11799764`（4 rank 单节点）`global=0..3/4`、`local=0..3/4`，Gauss 各 rank
  幺正误差 ~5e-14–1.9e-13；Job `11800593`/`11800657`（2 节点 `-N 2 -np 1`）
  `global=0/1`、`local=0/1` 且 local_size=1，跨节点 dslash c128 rel≈2.1e-16、c64≈9.6e-8，
  BiCG/CG rel≈7e-11–2.2e-10 全部通过；Job `11800720`（6 rank 单节点全 6 核组）
  `global=local=0..5/6`，dslash rel≈2.1e-16、BiCG 33 it rel≈5.2e-11、CG 55 it
  rel≈9.6e-11 全部 DONE。
- 资源利用目标：单进程单核组用 64 从核（`-cgsp 64`）；同节点多 rank 通过本地
  communicator/局部 rank 完成核组间通信；跨节点通过 SW-MPI `COMM_WORLD` 全局 rank
  交换 halo；多节点/large-shared 模式实测待补。

### 真实物理 L24 gauge 生产基准（2026-12-24 08:54，Job `11801421`）
- 6 rank 单节点全 6 核组（grid `(3,1,1,2)`，local `(8,24,24,32)`，c128，phase
  `(1,1,1,-1)`，mass=0.05）读取用户提供的 LIME 配置
  `beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`（509,748,592 bytes；LIME
  dims 24×24×24×64；计算节点需先将 base 家目录文件复制到在线目录）：
  gauge 加载+compact 转换 7.47–7.56s、unitary_err≈4.5–8.9e-16；LDM 多 rank Wilson
  dslash 46.78ms/step；Wilson BiCGStab 15 it 3194ms，6 rank 全局真残差 2.156e-11。
  探针见本地 `data/tmp/probe_qsw_l24.py`（未入库）。

## 真实生产场景 L24 LIME 实测与 SW 特性内核优化（2026-12-24 22:00–23:36 追加）

- 真实 L24 生产协议与 AC9R stab88 基线记录见 `logs/v20261224233600.txt`；生产探针
  `data/tmp/probe_qsw_prod_bench.py`（未入库）从在线 `lime_data/` 读 LIME slab，按
  c128/Stout1×0.125/staple quda/mass=-0.277/csw=1.160920226/atol=5e-9 逐源求解并做全场真残差验收。
- 新增/优化内核（`src/`）：
  - `qsw_dslash_ldm_tiled.h`：单 rank z-tile LDM/DMA dslash，一次处理 TZ 连续 z 站点
    （span=TZ*Ht ≤ max_span=32768/(12*elem)），x/y/z/t 方向均大段 strided DMA 并把
    gauge 重建/通用 9 行回退保留在 tile 内；`qsw_dslash_slave` 单 rank 在 tz≥2 时启用。
  - `qsw_hop_ldm_span.h`：4 方向 × dagger 编译期特化 span hop，完全展开 3×3 复乘/gamma，
    hoist gauge/source 加载；`gamma_c128/c64` 改为 `always_inline`；SW 8³×16 c128 dslash
    1.651→1.418（z-tile）→0.874 ms（span 特化，约 1.89×）。
  - `qsw_dslash_ldm_tiled_mr.h`：多 rank z-tile phase2，复用既有 phase1 halo 协议
    （`recv_fwd` 原始源面、`recv_bwd` 预计算反向贡献，时间 compact parity 折叠 +
    Gt 边界处理），支持 z rank 边界/世界 wrap 与 general gauge 回退。
  - `qsw_dslash_halo_phase1.h` + `dslash_halo_phase1_c128/c64`：Gy=Gz=1（x/time 切分）
    生产布局的 LDM phase1，替换旧标量全网格扫描（x 低面 raw pack、x 高面反向 hop、
    时间低 t2=0 gather、时间高 t2=Ht-1 反向 hop）；Gy/Gz>1 保持旧标量 fallback。
  - Clover apply：`QswCloverApplyArgs.compact` + `pack_clover_blockdiag`（全站点
    off-diag 6×6 为零才打包 72 行，否则回退 dense 144 行）；新增 compact slave 内核；
    dense/compact 行循环重排、mode1/2 在所有行乘积完成后统一写回（修复 mode1 lV 别名）
    且 lOut 偏移 +8192 避开 lV（dense max_sites=14、compact=28）。
- SW 实测（计算节点）：
  - L24 6 rank 组件 profile：旧 dslash 33.562ms/Dirac 96.885ms/dslash+clover 48.156ms →
    MR tiled 28.913ms → phase1 LDM 后 dslash 8.989ms、Dirac 48.102ms、
    dslash+clover 23.477ms（dslash 3.73×、Dirac 2.01×）。
  - L24 6 rank 10 it 诊断真残差与优化前逐位一致 `1.953134e-02`；1 it source 0.519s、
    10 it 1.299s → 约 0.087 s/iter（初始 0.203 s/iter 约 2.33×）；
  - x-split 2 rank ABI Job `11852841`/`11853724` PASS；time-split 2 rank Job `11852975`
    dslash/schur/normal/bistab/cg/reconstruct 全 PASS（Laplacian=1.0 为既有 grid[3]>1 ABI 限制）。
- 仍待完成：L24 300 it/12 源 full 生产实测与 L32/L48 实测；真实 Clover-MG/低成本粗层、
  混合精度、多 RHS 共享与 pack 缓存以显著缩小与 AC9R 47.5s 的差距。

## sw-qsw 性能差距优化方案（2026-12-25，任务书 `logs/v20261225.txt`）

- 当前实测（生产 fused+direct_out 库）：L24 6 rank 单源 solve 49.365s（699 it）、12 源
  total615.295s；L32 4 rank 单源 solve226.005s（877 it）；L48 单节点 6 rank grid
  `(1,1,1,6)` solve1456.591s（977 it）、跨节点12 rank grid `(1,1,1,12)` solve679.419s
  （895 it）；相对 AC9R stab88 per-source 仍慢 15–66×。SW 单核组 DMA：contiguous 读写
  28.54GB/s、只读43.61GB/s、strided23.89GB/s、double116.85GFLOPS；当前 dslash/Clover
  有效15–19GB/s 已达 strided 70–80%。
- 后续路线（详见任务书 §4）：A1 真实 Clover-MG（slave windowed stencil/transition
  builder、coarse c64/null 内存优化、真递归 V-cycle+FGMRES，目标 40–60 it）；A2 混合精度
  c64 Krylov+c128 可靠残差/精化；A3 多 RHS batch dslash/Clover/vec-dot + lockstep
  12 源（共享 gauge/Clover A）；A4 deflation；B1 多 RHS LDM 常驻；B2 site-major/大段
  DMA 合并；B3 DMA-计算双缓冲重叠；B4 显式 doublev8/floatv8 SIMD；B5 workspace 13→9
  向量与 L48 compact 重启用；B6 LDM Clover make 大 Ht 分块 direct_out 支持 L48
  grid `(3,1,1,2)`（Job11959654已验证）；B7 L32 非均匀 6 核组；B8 跨节点 `(3,1,1,4)`/通信重叠（Job
  `11859599`）；B9 Setup/I/O/资产缓存；B10 核组利用与 roofline。
- 每次改动同步：本地 37 tests、Sphinx -W、form audit、data boundary、diff check；SW 作业
  记录 Job/数值；新建日志并更新 `logs/AGENTS.md`、任务书、docs/AGENTS/skills/代码注释。
- 上游同步率与 SW 利用率缺口（2026-12-25 用户补充，已入任务书 `logs/v20261225.txt` §3.5/3.6/§4D）：
  - cuda-qcu→sw-qsw ABI 51/51 已导出但行为/算法同步低：Clover-MG 仍 fallback fine-grid
    BiCGStab，stencil builder 单 rank/full-grid spawn+host 收缩，多 RHS 顺序非融合，
    缺 mixed precision/coarse c64/tuning；Laplacian time-grid 等不支持。
  - torch-qcu→torch-qsw 同步低：`pyqsw/qsw/torch_backend.py` 仅基础算子子集，缺分布式/
    MG/Strict Galerkin/混合与块 Krylov/GMRES/CA-GCR/CACG/Lanczos/Wuppertal/matul 等。
  - SW 计算潜力利用率 KPI：活跃核组/从核、有效带宽/峰值、GFLOPS、LDM占用、DMA calls/
    tile、spawn/join、halo/setup占比、异步重叠；本地保密 `skills/sw-docs` 需在保密技能内
    建立吸收矩阵（不向公开 docs/logs 复制正文），每阶段记录覆盖率/落地数/实测收益。
- L24 快速迭代硬性门禁（2026-12-25 01:28 用户指令，已写入 `logs/v20261225.txt`）：在 L24 达到
  cuda-qcu 性能前仅用 L24（6 rank grid (3,1,1,2)，stab88 协议）做快速迭代/A/B，冻结 L32/L48
  生产作业（已 bkill L48 跨节点 (3,1,1,4) Job 11859599）；门禁：L24 12 源 total ≤47.492s、
  per-source solve ≤3.231s（AC9R QCU mixed batch4），达标并记录证据后才恢复 L32/L48 生产实测。
- 算力节约（2026-12-25 01:30 用户指令）：L48 Job 11859599 已停；L24 门禁期间禁止提交 L32/L48
  长作业；L24 快速迭代用单源/小迭代短作业（10–50 it 斜率 + 单源收敛），提交前后检查 bjobs、
  及时 bkill、避免残留与并发超发。
- L24 快速迭代进展（2026-12-25 01:36）：workspace 13→9 + in-place Clover mode2 已落地并
  验证（n1 ABI/probe PASS；L24 10it Job `11860806` 真残差逐位一致1.953134e-02、source
  1.095-1.105s）；混合精度原型 Job `11860655` c64 527it/21.98s（41.7ms/it，1.69×）+
  c128 修正561it/23.4s，总1088it/45.38s、rel2.005e-11；朴素两轮仅约5%收益，A2 改为
  迭代内 reliable residual update/c64 预条件 FGMRES。当前队列无 L32/L48 作业。
- 混合精度容差调度 L24 原型（2026-12-25 01:40）：Job `11860963`（首轮5e-9/修正1e-3）
  792it/33.131s、final rel5.6876e-10；Job `11861104`（首轮1e-4/修正1e-5）240it/10.112s
  +518it/21.663s=758it/31.775s、final c128 rel2.7569e-9，含 cast+残差约33.2s vs c128
  49.365s（约1.49×）。下一步接入 `pyqsw.qsw` 并缓存 c64 cast（12 源摊销）。
- C 混合精度驱动（2026-12-25 01:54）：`qsw_host.c` 新增 opt-in `PYQSW_CLOVER_MIXED=1`
  （`QswMixedCache` + `clover_bistabcg_mixed_impl`）：缓存 c64 gauge/Clover（half_sites<=300000），
  first_atol=1e-4 + c128 真残差修正 corr_atol=1e-5（最多4轮，env 可调），临时槽27/28快照
  恢复，c128 ABI 输出/fail-closed 真残差不变；未设 env/热启动/分配失败回退 c128。SW 重建
  01:49 后 n1 probe Jobs11861784/11861785 PASS；L24 6 rank 单源 Job11861904 solve34.724s
  （source34.14s/777it，max_rel_res2.606e-9）vs c128 49.365s 约1.42×；未跑 L32/L48。
- C 混合精度容差细化（2026-12-25 01:59）：L24 Job `11862211` CORR_ATOL=2e-5 →
  solve33.131s/source32.56s/739it/rel2.672e-9（vs c128 49.365s 约1.49–1.50×）；默认保持
  corr1e-5（Job11861904 solve34.724s/777it/rel2.606e-9）留安全余量，env 可调。
- c64 Clover apply 原生精度（2026-12-25 02:13）：dense/compact LDM 内循环用 `T` 原生乘加
  （c64 float/c128 double）；n1 ABI Job `11862952` 全 PASS；L24 混合驱动 Job `11862953`
  solve32.527s（source31.968-32.023s/729it）/rel2.785e-9，较 `11862211` 1.8%、较 c128
  49.365s ≈1.52×；队列清空。
- vec/vec2_dot 原生 float 试验（2026-12-25 02:24）：c64 改 float 后 ABI 精度退化、L24 混合
  Job `11863382` 更慢（solve32.753s/735it/rel3.517e-9 vs `11862953` 32.527s/729it/rel2.785e-9），
  已回退 typedef 为 double 并重建；Job `11863597` ABI 恢复旧数值。仅保留 Clover 原生 float。
- c64 Clover site-major compact（2026-12-25 03:06）：mixed cache `mixed_pack_inverse_sm`
  将两份 c64 逆矩阵打包 `[hs][72]`；新从核 `clover_apply_compact_sm_c64` 单次连续 DMA
  读 A（compact=2 派发），solver 直接使用缓存跳过每轮重打包；L24 Job `11866162`
  solve29.926s/source29.31s/729it/rel2.692e-9，较 `11862953` 32.527s 再快8.0%，相对
  c128 49.365s ≈1.65×；队列清空。
- 2026-12-25 04:09 真 Clover MG 原型（A1）：新增分布式 tagged builder
  `applyMultigridBuildStencilTaggedQsw`（qsw_slave.c: `qsw_mg_tagged_fill_slave`/
  `qsw_mg_tagged_contract_slave`；host：33 runs × E probes + 确定性全局 tag +
  Cholesky demux）与两层宽 33 点 MG FGMRES `applyCloverWideMgFgmresQsw`；
  Jobs 11868788/11868917（builder c128 rel~1e-15/c64~4e-8 PASS）、
  11869635/11869920（MG FGMRES c128 13it rel6.6e-11/2rank7.36e-11 PASS）；
  修复 RHS 未清零 FPE、wide coarse MPI halo 临时 dims、wide_dot MPI Allreduce；
  L24 E=2 Jobs 11870053/11870218 正确但收敛慢（50it rel7.84e-4，stencil13.27s/rank），
  下一步 E=12/contraction/null 优化；队列清空仅 L24。
- 2026-12-25 05:42 LDM 最大化与工具链修复：`QSW_LDM_POOL_BYTES=225024`、
  `QSW_LDM_BUF_BYTES=75008`、`QSW_LDM_POOL_SAFE_BYTES=224768`；`qsw_hop_span.c`
  短名 `qsw_hsp128/qsw_hsp64` 规避 swgcc 7.1 约27字符从核符号 bug；`qsw_slave.c`
  `QSW_DMA_MAX_BYTES=32768` 分块 DMA 封装与动态缓冲对齐margin；L24 E2 Job11874812
  stencil5.06s/rank、Clover setup3.46s；小/2rank MG PASS。

## 2026-12-25 09:03 — 两层 MG profiling、wide line kernel 与 mrhs/mixed 加速专项

- `applyCloverWideMgFgmresQsw`：`nu_post==0` 时跳过中间残差 matvec 与重复 post-smooth，
  仅保留一次 Arnoldi matvec；新增 `PYQSW_MG_FGMRES_PROF=1` 分阶段计时（pre/restrict/
  coarse/prolong/post/mat/ortho/coarse_its）。
- L24 E8 实测（Job11884877/11885381）：FGMRES prof `pre0.500 restrict0.113 coarse3.085
  prolong0.279 post0 mat0.439 ortho0.240`（20 it）；solve 4.976s、`dirac_rel=1.167e-2`
  （与 Job11884438 同值；旧 solve5.647s）。coarse 占约63%，每次 wide coarse dslash
  约77ms，不是 DMA 调用数主导，而是内层 `qsw_acc`（double complex）标量计算极慢；
  下一步 wide coarse 内层改模板原生类型/float 并显式 SIMD。
- `qsw_mg_coarse_wide_ldm.h` 主路径改为整 z-line 流式：9 条 (x±1,y±1) 邻域 line
  常驻 LDM，每 stencil slot 对全部 Z 站点一次 strided DMA 行读（E 行×Z*T 连续，
  DMA 调用约降12×）；LDM 需求 `(10E+1)ZT*elem+2ZT*8+128`，L24 E8 c64 约64KB、
  E12 c128 约186KB，超限回退旧 block 内核。小格点 `probe_qsw_mg_wide.py` Job11885258
  PASS（c128 4.666e-16 / c64 1.005e-7）；L24 E8 stencil 10.06s/rank 不变，但 coarse
  仅 3.274→3.085s（-5.8%），确认需 native 计算优化。
- 多 RHS/混合精度专项（任务书 §4.E M1–M8）：当前 `applyCloverBistabCgMultiRhsQsw`
  逐 RHS 串行且 `rhs_tile` 未用、无 gauge/Clover 复用；混合驱动仅单源 opt-in
  c64+c128（L24 1.65×，Job11866162 solve29.926s/729it/rel2.692e-9）。优先实现
  M1 fused batch dslash/Clover apply LDM（gauge/compact A 一次装载多 RHS、c64 native
  float/SIMD）、M2 lockstep multi-RHS BiCGStab（active mask、批量 vec/dot/MPI）、
  M3 mixed multi-RHS（c64 sloppy batch + c128 per-RHS 精化/缓存复用）、M4 MG batch
  （wide stencil 多 RHS 复用、restrict/prolong/ortho/coarse 批量）、M5 layout/scheduler
  （rhs_tile 动态用满 225024B LDM 池）、M6 仅 L24 2/4/12 源门禁验收与 KPI。

## 2026-12-25 11:10 — 空间-SoA SIMD、opt-in 回退与 null smoothing

- 新增 `qsw_simd_v8.h`（floatv8 complex helpers + qsw_v8 RHS-lane 类型）、
  `qsw_simd_soa.h`（`qsw_hsp64_soa` 8站点 SIMD hop，带 `(sstride|gstride|ostride|
  sbases|...)&7` 对齐闸门，非对齐/尾部走标量）、`qsw_simd_soa_ldm.h`（SoA c64
  Clover apply/dslash phase1/phase2/vec-dot 内核）。mixed cache 新增 `g64_soa/
  cei_soa/coi_soa`（re/im 平面 [72][HS]，与 interleaved 缓存同字节数）与
  `simd_ready`；host 新增 `spawn_dslash_soa_c64`/`spawn_clover_apply_soa_c64`/
  SoA vec-dot wrappers 与 `clover_bistabcg_soa_c64_impl`。mixed_impl 默认旧路径，
  `PYQSW_CLOVER_SIMD=1` 才启用 SoA SIMD。
- 验证与结论：SU3 小格点 Job11891180 PASS（clover/dot 逐位一致、dslash rel1.97e-9、
  mixed true_rel3.415e-10、simd_vs_old1.164e-10；曾因时间边界 obase+1 非32B对齐触发
  CPE UNALIGN，修复为对齐闸门）。L24 Job11891797 rel2.841e-9/755it 但 solve40.888s
  慢于旧29.420s：dslash5.62s≈旧5.72s、clover2.19s≈旧2.12s（带宽受限，9行gauge
  增流量）、SoA vec/dot标量19.3ms/it（旧4.98ms/it）。因此默认回退旧 mixed 路径。
- `applyMultigridBuildStencilTaggedQsw` 新增 `PYQSW_MG_NULL_SMOOTH=steps`：对 E 个 null
  列做 MR 迭代（x+=alpha r,r-=alpha S r，1次S apply/step）后 local ortho；L24 E8 10步
  耗1.86s，但 20it mg_res 仍1.286e-2（S近恒等/步数不足），保留 opt-in。
- 仍待优化：RHS-lane qsw_v8 多 RHS 共享 gauge/Clover 矩阵流量、6行 gauge SoA 重构、
  优化 SoA vec/dot（需回到/超越旧双精度标量速度）、或更强 MG 低模构建。

## 2026-12-25 11:15 — L24 12 核组生产验证

- 单节点硬件 6 核组（`/proc/cpuinfo cpus active=6`）；12 核组用 2 节点 `bsub -N 2 -np 6
  -cgsp 64 -share_size 8192`，L24 grid `(6,1,1,2)` local `(4,24,24,32)`。
- Job11892578（mixed old path）：solve 18.303s（6核组29.420s，1.61×）、total30.693s、
  rel3.105e-9、it771；load5.385s、Stout3.619s、Clover2.191s；c64 round1 245it/5.478s
  (dslash3.727/clover1.118/other0.636)、round2 526it/11.709s(dslash8.00/clover2.40/
  other1.30)。后续 L24 生产/短作业优先12核组并保留6核组对照。

## 2026-12-25 11:55 — RHS-lane qsw_v8 多 RHS 实验与 12 核组

- 新增 `qsw_simd_v8.h`（include guard）、`qsw_simd_v8_ldm.h`：8-RHS floatv8 车道
  `qsw_v8`（64B/entry）；`clover_apply_compact_sm_v8_c64`（site-major mixed cache 布局，
  每RHS约3×加速）、`dslash_v8_p1/p2_c64`（qsw_vh64 + 6-row gauge recon）、
  `qsw_v8_vec/dot/vec2_dot/dot2_run`（标量double per lane）；host
  `spawn_dslash_v8_c64`（halo buffer 64B对齐，修复CPE UNALIGN）、
  `spawn_clover_apply_v8_c64`、v8 vec/dot wrappers 与 `clover_mrhs_c64_solve_v8`，
  mixed multi-RHS wrapper 用 `PYQSW_MRHS_V8=1` opt-in。
- 小格点 Job11893470 PASS（its9，rel7.6e-11/3.8e-11/1.2e-10，maxdiff7.46e-10）。
  L24 12核组 batch8 profiling（short2it）：total1.081s（prep0.137/recon0.123/dslash0.287/
  clover0.024/vecdot0.510/2it）；dslash源+MPI halo流量随8RHS线性×8、vecdot标量慢，
  整体远慢于12核组单源mixed solve18.303s。v8 仅 opt-in，默认保持12核组单源路径。

## 2026-12-25 12:05 — L24 24 核组扩展实测

- 4节点×6 MPE（`bsub -N 4 -np 6 -cgsp 64 -share_size 8192`），grid `(3,1,1,8)`，
  local `(8,24,24,8)`，Ht4；Job11895282 mixed单源：load4.206、Stout1.365、
  Clover1.046、solve **12.372s**、total **19.602s**、rel2.525e-9、it767；
  相对12核组18.303s 1.48×、6核组29.420s 2.38×。时间维8切分减少halo面且满足
  Clover/dslash LDM cap；后续可评估48核组 grid(3,1,1,16) 的预算/收益。

## 2026-12-25 12:15 — L24 24核组拓扑

- `grid(6,1,1,4)`（local (4,24,24,16)，Ht8）Job11895721：solve **10.886s** /
  total **18.884s** / rel2.816e-9 / it758（比 (3,1,1,8) 12.372s 快12%；跨节点t面
  减半；Stout2.191/Clover1.333较慢）。
- `grid(3,2,1,4)` Job11895616：solve34.710s，因 Gy>1 导致 phase1 快速分派
  (`grid[1]==grid[2]==1`) 失败并回退全量 `dslash_c64`；phase2 已支持 y 面，phase1
  需补 y/z 面打包/高面hop。
- host `spawn_dslash` 增加 `PYQSW_CLOVER_PROF` phase1/MPI/phase2 分项计时待测。

## 2026-12-25 12:30 — dslash phase profiling

- Job11896528 grid(6,1,1,4) round1 243it: `dslash_spawns=974`，msym_dslash=2.296s
  （p1=0.444 / mpi=0.311 / p2=1.547），msym_clover=0.547，other=0.385；per spawn
  p1 0.456ms / mpi 0.319ms / p2 1.588ms（67%）。
- p2 每spawn 搬运约21MB gauge/source+1.8MB输出，≈13.4GB/s/rank（strided峰值
  23.89GB/s的56%）→ DMA带宽受限；tiling(6,1,1,4) span192、96 tiles/64 slaves有
  2×负载不均（32 slaves 2 tiles、32 slaves 1 tile），可测试均衡切分。

## 2026-12-25 12:40 — DMA均衡切分负结果（已回退）

- Job11897214 phase1 span72/36(64 slaves)+phase2 tz12(span96,192 tiles)：
  solve13.417s（比10.886s慢23%）；round2 p1=2.475s(1.20ms/spawn vs 0.456ms)、
  mpi0.321ms持平、p2=3.394s(1.644ms vs 1.588ms)。SW小DMA多slave争用/调用开销大；
  已恢复原逻辑，不要盲目增加DMA调用数。

## 2026-12-25 13:00 — tiled_mr own-source LDM复用

- 新增第四LDM缓冲ldm_own（3*b12+b9≤225024时紧凑布局）；tile开始载入own
  source，z/time方向复用；z边界仅Ht slice从global读取，Gz>1走原路径。
- Job11898648 (6,1,1,4)：solve10.263s/total18.123s/rel2.816e-9/it758；
  round2 p2=2.845s/spawn1.378ms（前1.470ms）；p1=0.929s mpi=0.661s。

## 2026-12-25 13:05 — L24 48核组扩展

- 8节点×6 MPE grid(6,1,1,8) local(4,24,24,8) Ht4，Job11898802：solve7.484s/
  total14.406s/rel2.855e-9/it766（24CG solve10.263s→1.37×）。round2 p1=0.900s
  （0.429ms/spawn几乎不降）、mpi0.468s、p2=1.938s（0.923ms）、clover0.602s、
  other0.628s。p1瓶颈为x面span768单slave固定工作量，下一步cap256测试。

## 2026-12-25 13:25 — L24 48核组当前最佳（CORR_ATOL=5e-5）

- Job11900138 8节点 grid(6,1,1,8)：solve **6.450s**/total **11.879s**/
  rel **3.589e-9**(<5e-9)/it **693**（默认corr1e-5 Job11899120 7.081s→-8.9%）。
  round2 451it/3.662s：dslash2.629(p1=0.550,mpi=0.413,p2=1.663)、clover0.518、
  other0.515。当前代码=cap256 phase1+hybrid tiling+own-source LDM，异步已回退。

## 2026-12-25 13:35 — Clover apply寄存器分块

- `clover_apply_compact_sm_c64`改为2个6x6 block列扫描、source每列仅载入一次
  并累加6行（保持每行col0..5顺序）；Job11900710 48CG+corr5 round2
  msym_clover0.518→0.468s(-9.7%)，total3.662→3.600s，solve6.486s，残差/迭代
  与Job11900138逐位一致。

## 2026-12-25 14:25 — dslash phase2 + Clover apply融合

- `QswDslashArgs`新增clover_fuse(1=out=A*x,2=out=src-scale*A*x)/clover/
  src_vec/clover_scale；host `dslash_fuse_ok`/`spawn_dslash_clover`；
  `clover_msym_apply` compact2+fuse_ok融合两处Clover调用（4 spawn/iter消除）。
- tiled_mr c64 phase2 tile末尾执行Clover 6x6列扫描乘（同独立Clover算术顺序）；
  Job11903742 48CG+corr5 solve6.248s(-3.7%)、round2 3.484s、msym_clover0.464→0、
  p2 1.662→2.015、rel3.589e-9/it693逐位一致；LDM需inverse+mode2源向量容量检查。

## 2026-12-25 15:40 — v8 vec/dot floatv8 SIMD

- `qsw_simd_v8_ldm.h` 四个 vec/dot内核改 floatv8 (8 RHS lanes) + 32元素块累加
  转double；小格点SU3 Job11907761 PASS (diff6.66e-12)；L24 24CG 2it Job11907907
  vecdot0.133s/2it仍主导，batch8每RHS未超过单源融合路径，保持`PYQSW_MRHS_V8` opt-in。

## 2026-12-25 20:05 — wide MG S-basis 对齐 + ortho 单列 LDM 流式 + E20 tagged 扩展

- `applyCloverWideMgFgmresQsw` 改用 CUDA Legacy-MG 一致的 unpreconditioned Schur
  `S_p=A_p-kappa^2 H A_{1-p}^{-1} H` 与 `b_prep=b_p+kappa H A_{1-p}^{-1} b_{1-p}`
  （新增 `wide_mg_schur_raw/wide_mg_prepare_raw/wide_mg_smooth_raw`）；Strict-MG
  的 MATPC 路径保留不变。修复了此前 fine 算子/粗 stencil 不一致。
- `qsw_mg_ortho_ldm.h` 重写为单列 LDM 流式两遍 MGS（历史列读 output 全局内存，
  与 CUDA shared 单列策略一致），LDM 需求从 (E+1)*K 降为 K；host ortho/null
  builder 容量检查同步改为单列，支持 E=20+4^4 block（K=3072 c64 24KiB/c128 48KiB）。
- `qsw_slave.c` tagged contract 去掉 E<=16 并按 E 动态 LDM 偏移；demux 保留
  33×33 normal/ntags 在 LDM，逐 out/in 列构造 33 元 RHS 求解 Cholesky，
  LDM 需求降到 ~35.4KB，支持任意 E（包括 CUDA best_mg E20/block4）。
- 本地 C harness 验证流式 ortho：c128 8 块 Gram maxerr 1.33e-15，in-place 与
  out-of-place 逐位一致。远端 20:11 已重编；screen SSH 20:12 中断待恢复后复测。

## 2026-12-26 00:48 — multi-RHS v8 wide MG, batch coarse, hybrid tiling

- `applyCloverWideMgFgmresBatchQsw`（c128 outer + c64 fine mirror，n_rhs<=16）:
  c128 每 RHS 独立 FGMRES(restart/max_iter/tol 语义同单源)；n_rhs<=8 默认走
  floatv8 8-lane c64 mirror（`PYQSW_MG_NO_V8=1` 禁用）：
  `wide_mg_schur_v8_raw`（2× `spawn_dslash_v8_c64` + `spawn_clover_apply_v8_c64`
  mode0/mode1）与 `wide_mg_smooth_v8_raw`（`v8_dot2_op` + 两 `v8_vec_op`
  mode2）。v8 缓冲必须 64B 对齐（malloc+64 手工对齐）；布局为 `[12][HS]`
  的 `qsw_v8`（每元素8 RHS复数 lanes），与 scalar compact 线性顺序一致。
- `qsw_simd_v8_ldm.h` phase2 支持 hybrid 行均衡：X*Y=96 时64全z行+64半z段
  （span按task重算，LDM 指针须在task内重算）。`PYQSW_V8_FUSE=1` opt-in
  phase2 融合 Clover（mode1=C*dslash，mode3=C*src-kappa²*dslash，LDM
  `(1608+576)*span+512<=225024`）；实测融合比独立v8 Clover慢~2s/62outer，
  默认关闭。
- 批量粗层 `applyMultigridACoarseSolveBatchQsw`（c64 host）：
  `coarse_rep_matvec_c64` 每次 matvec 用 `q_mpi_allgather` 汇总 `[rank][r][E][vol]`
  复制全局coarse场，按本地33-point系数（sit/hop_nn/hop_diag 索引
  `(j*E+e)*vol+c` 等）与全局wrap邻居计算本地行；锁步BiCGStab固定max_iter步，
  每 iter 3 次批量 allreduce(2B/2B/4B)。调用方须为每个RHS提供连续
  `[E][vol]` c64 coarse 缓冲（crhs_b/cout_b），并保证所有rank同序参与collective。
  注意：首版 batch 驱动曾把所有RHS restrict 写入同一 crhs 缓冲导致错误收敛，
  必须每RHS单独 crhs_b 槽位再统一 coarse solve。
- 批量 driver 每列流程：Vcol→v8 lanes（有效lane填充，padding零）→pre→
  v8_smooth→unpack到w64→逐RHS restrict→batch coarse→逐RHS prolong→
  pack回v8+add→post residual/S_v8/MR→unpack z_v8到c128 Zcol。host转换
  r外层流式对 cast/unpack 较快（ii外层多流退化）；w64→v8 pack的新ii外层
  保留（prolong 1.43→0.99s）。
- 最佳实测（48CG B8 Job11943579，缓存 `_g6118`，E4/block4/nv3/post20）：
  solve29.709s，per_src3.714s，total43.131s，8源全收敛 rel2.78e-9..5.32e-9；
  profile pre1.574/restrict+coarse+prolong5.007/pack+add0.990/post16.076/
  mat3.899/ortho1.042。单源7.493s。v8独立Clover kernel 比融合快。
- 单源 S 阶段剖析（48CG Job11941374, 10 outer）：post0.868中 dslash阶段
  p1=0.123, mpi=0.105, p2=0.545，dot/vec/other仅0.095；p2是标量计算/DMA主瓶颈。
  `swgcc -S src/qsw_hop_span.c` 全标量 fmuls/fadds（即使加-ftree-vectorize），
  说明需显式 floatv8 等 SIMD；v8 8-RHS 路径把每RHS S从~3.9ms降至~1.25ms。
- 负结果：标量 batch fusion mode3 在24CG/48CG 约5%改善（6CG tz12仅6%）；
  v8 dslash融合Clover退化；`-ftree-vectorize`不自动向量化hop；转换循环
  ii外层退化；未预处理S null builder比M_sym慢~8%但更贴CUDA语义。
- 测试: L8 `probe_l8_mg_mixed_batch.py` maxdiff8.121e-8；本地37 unittest通过。
  监控: 100s 会话 b9br74ryu + 独立守护 PID35685。
- **2026-12-26 01:06 v8 阶段剖析/融合MR**：62outer B8 的 post15.880s 分解
  v8p1 1.716/v8mpi 4.364/v8p2 5.738/v8clov 1.723/dotvec2.339s；
  `qsw_v8_mr_update_slave`+`v8_mr_update_op` 单spawn同时更新 x+=alpha*r、
  r-=alpha*v（LDM三缓冲DMA），L8逐位一致、48CG仅省~0.2s（post16.076→15.880）；
  最佳 Job11944765 solve29.676s/per_src3.709s/total44.437s。v8 MPI 消息
  8RHS大体积(~1.7ms/dslash)是下一主攻方向。

## 2026-12-26 02:25–02:35 — v8 融合 dot2、半旋量 halo 压缩与 per-source 门禁

- **v8 Clover-输出融合 dot2**：`QswCloverApplyArgs` 新增 `dot_mode/dot_ab/dot_aa`；
  `clover_apply_compact_sm_v8_c64` 在 mode1 输出后同步累加 `<out,src>`、`<out,out>`
  各8 lane double部分和；host 新增 `clover_v8_apply_dot_c64` 与
  `wide_mg_schur_v8_dot_raw`，`wide_mg_smooth_v8_raw` 默认用融合dot
  （`PYQSW_V8_DOT=0` 回退旧 `wide_mg_schur_v8_raw`+`v8_dot2_op`；
  `PYQSW_V8_FUSE=1` 仍走旧融合Clover）。同二进制 A/B 48CG Job11948409 证明
  solve 净省0.543s（post15.366→14.877s）；L8/48CG 数值逐位一致。
- **v8 halo 半旋量压缩**：`qsw_simd_v8.h` 新增 `qsw_v8c_neg/qsw_v8c_mul_is/
  qsw_v8c_scale_s/qsw_v8c_expand_pair`（P=gamma(dir,sign) 满足 P²=2P，像由
  spinor0/1 两旋量张成，四方向 h2/h3 关系解析）；`qsw_simd_v8_ldm.h` 新增
  `v8_project_compact/v8_expand_compact/v8_color_hop` 并改写 `dslash_v8_p1_c64`/
  `dslash_v8_p2_c64` 的 x/t 前向raw与后向预计算四类缓冲为 `[6][face_sites]`
  （原 `[12][face_sites]`）；`spawn_dslash_v8_c64` 缓冲 `6*64 B/site`，MPI 消息
  与 p1/p2 face 流量减半。多 rank 验证：4-rank grid(2,1,1,2) local(4,4,4,8)
  对新旧库输出 global_reldiff=3.160e-10、its/fres一致（Jobs11948704/11948998）；
  L8 逐位一致 maxdiff8.607e-8（Job11949054）。48CG B8 Job11949209：
  solve25.564s/per_src3.195s（达3.231s门禁）/total38.607s（含检查6.48s）；
  profile pre1.576/restrict+coarse+prolong4.576/pack+add0.965/post11.908/
  mat3.918/ortho1.071s；v8p1=1.311/v8mpi=2.211/v8p2=4.888/v8clov=0.715s。
- 12源门禁仍需：12-lane/双组并行求解、fresh null/stencil setup压缩（E4未缓存
  null~16.3s+stencil0.78s）、post/mat/restrict/pre继续压缩。远程库
  02:26:54/1476845B；监控 b133spkiu（100s）+PID35685。

## 2026-12-26 02:58 — v8 批量 restrict/prolong 与 host 分项

- 新增 `QswMgTransferV8Args`（qsw_internal.h）与 `qsw_mg_transfer_v8_slave`
  （qsw_simd_v8_ldm.h）：restrict 每粗空间块一个任务（L24 48CG 36任务），
  LDM 存整块 fine `12*nsp*Tf` qsw_v8（196608B）+ 逐comp null（8192B），
  每comp floatv8 累加后转 per-lane double；prolong 以(粗块,comp) 432任务
  均衡；`mg_transfer_v8_supported`/`spawn_mg_transfer_v8` 容量检查，不满足
  回退 scalar。`applyCloverWideMgFgmresBatchQsw` use_v8_tx 直接 v8w→v8coarse
  →小coarse批→v8w→z+=w，移除 host unpack/pack 与16顺序spawn。
- MG_BATCH_PROF 新增 txr/txc/txp（coarse字段现为coarse solve计时）。
- 验证/性能：4-rank MPI Job11950420 reldiff3.455e-10；L8 Job11950703逐位
  一致maxdiff8.607e-8；48CG B8 Job11950515 its62/60.. true_rel同前，
  solve22.137s/per_src2.767s/total34.912s；profile txr0.285 txc1.859
  prolong0.140 post12.128 mat3.874 pre1.556 ortho1.049；v8p1=1.308 v8mpi=2.186
  v8p2=5.170 v8clov=0.719。
- coarse_max_iter=4 Job11950755 coarse0.949s但outer68 solve22.928s -> 保持8。
- fresh null：nv1 null1.56s但outer80未达tol；nv2 null7.73s/stencil0.76s
  outer70-71；nv3 tol0.1 null5.64s outer70-71；保持nv3/tol1e-2。

## 2026-12-26 03:25 — host 转换从核化、coarse rho 融合与 post 细分计时

- `QswV8ConvArgs` + `qsw_v8_conv_slave`（qsw_simd_v8_ldm.h）：mode0/1 c128
  <->qsw_v8、mode2/3 c64<->qsw_v8，每线程连续块≤2048 sites、LDM≤163840B、
  DMA contig 自动分块；host `spawn_v8_conv`，batch驱动 pack/unpack 各1次spawn。
- 验证/性能：L8 Job11951881通过(maxdiff8.601e-8)；48CG B8 Job11951941
  solve19.365s/per_src2.421s/total33.338s；pre0.232(vs1.266)/
  mat2.769(vs3.770含unpack)/post11.900/restrict0.288/coarse1.846/prolong0.138/
  ortho1.049s；新计时 v8dot=1.020/v8mr=1.316/v8vec=0.080s。
- coarse batch BiCGStab 融合下一轮 rho（rs/rt并入ts/tt allreduce，rho_cache）：
  txc1.859→1.854s 无变化，说明2次allgather复制全局coarse场是主耗时；
  保留无退化。
- host blocked 1024转换单独 Job11951153 solve21.612s/per2.702s（仅-0.53s，
  MPE~1GB/s带宽受限），随后被从核conv取代。

## 2026-12-26 03:33 — v8 null builder 与 12 源估算

- QswV8ConvArgs 新增 mode2/3 c64<->qsw_v8；null_schur_solve_round_v8_c64
  （E<=8,Gy=Gz=1；PYQSW_NULL_NO_V8=1回退scalar）8 lane锁步BiCGStab，
  active/sv_done仅依赖全局dot，收敛lane冻结+zero r lane；9个v8向量。
- L8 Job11952229通过(maxdiff8.606e-8)。fresh 48CG B8：scalar Job11952314
  null16.168s/stencil0.761/solve19.260/per2.407/total49.500s；v8 null
  Job11952454 null11.955(-26%)/stencil0.762/同迭代/solve19.387/per2.423/
  total46.021s。batch4 Job11952570 solve16.016s；12源8+4 solve≈35.4s
  (per2.95达per-source门禁)，full total≈54.7s>47.492s。

## 2026-12-26 03:45-03:55 — coarse 交换/流式 matvec、half-z、nu_pre=1

- coarse_nb_exchange（X=T=1,Gy=Gz=1）：8邻居点对点替代全局allgather；Job11952959
  逐位一致，coarse1.846→1.342s，solve19.022s/per2.378s。
- coarse_rep_matvec_c64 系数流式循环：Job11953553 txc1.336→1.222s，
  solve18.864s/per2.358s（逐位一致）。
- qsw_simd_v8_ldm.h half-z own-source复用+ldm_ext（容量检查+12*Ht*64）：
  Job11953232逐位一致，v8p2 4.893→4.815s，solve19.026s。
- nu_pre=1 最佳 Job11953643：its全59，solve18.382s/per_src2.298s/total31.588s
  （含检查6.48s）；nu_pre=2 Job11953723 outer57 solve18.469s略慢，保持1。
- 验证：4-rank Job11953806 reldiff3.455e-10；L8 Job11953841 maxdiff8.606e-8。
- 12源(8+4)估算 solve~33.7s/per-source2.81，全协议total~52.9s仍>47.492s。

## 2026-12-26 04:05 — 最终验证与 fresh 全协议基准
- 4-rank Job11953806 reldiff3.455e-10；L8 Job11953841 maxdiff8.606e-8。
- nu_pre=1 缓存最佳 Job11953643 solve18.382s/per2.298s；nu_pre=2 Job11953723
  solve18.469s略慢。
- fresh 8源 Job11953875（幂等）：null11.712s/stencil0.770/save1.17(probe)/
  solve18.743s/per2.343s/total46.184s（生产式≈38.535s）；its全60
  true_rel1.629e-9..4.473e-9；profile pre0.780/restrict0.274/coarse1.224/
  prolong0.139/post11.481/mat2.808/ortho1.056。
- 12源8+4全协议估算≈53.0s>47.492s（缺口5.5s）。

## 2026-12-26 04:35 — time-face 子集打包与 L24 门禁达标

- time-face 棋盘子集（Z偶）：send_fwd[3]仅b==1、send_bwd[3]仅b==0；host
  face_sites3减半；p1按(x,y)行步长2*Ht选z投影/预计算；p2紧凑cidx；奇数Z全量。
- 验证/性能：4-rank Gt=2 Job11955123 reldiff3.455e-10；48CG缓存 Job11955185
  逐位一致 solve18.656s（v8p1 1.666→1.218/v8mpi2.576→2.059/post-1.0）；
  batch4 Job11955271 solve16.324s。
- 调参：pre1/post28最优（缓存Job11954272 solve17.572/45it）；fresh null
  nv_tol0.1 4.589s；E8 Job11954668 outer40-41但coarse3.247s总略差。
- **门禁 Job11955629**（fresh,no-save,MG_BATCH_SIZES=8,4,tol0.1,pre1/post28）：
  null4.337/stencil0.778/solve_total34.667s/per_src2.889s≤3.231/check10.145/
  raw56.577/prod_total_s46.433s≤47.492s（余量1.06s）；12源全收敛
  true_rel1.493e-9..4.960e-9。达标，可解除L32/L48冻结。

## 2026-12-26 04:45 — 门禁后 restart=20 调参
- MG_RESTART=20 + 缓存_t1p28(tol0.1,pre1/post28)：batch8 Job11956154 its全48
  solve18.099/per2.262（restart10 18.656）；batch4 Job11956237 solve15.598
  （16.324）；12源8+4 solve≈33.697/per2.808，fresh总耗≈45.46s（余量2.0s）。

## 2026-12-26 04:50 — 门禁后 L32 64核组验证
- Job11956595（L32 grid(8,1,1,8) 64 ranks/16节点×4，local(4,32,32,8)，
  E4/block4/nv3/tol0.1,pre1/post28/restart20,8+4,no-save）：
  null7.808/stencil1.216/load5.168/stout1.821/clover1.214；
  12/12收敛 its66/69 true_rel1.359e-9..5.241e-9；solve_total76.860s/
  per_src6.405s/check12.144s/prod_total96.594s（raw108.734s）；
  batch8 post26.377/v8p2 11.784/v8mpi3.553/v8mr3.909。
  验证v8全部优化在L32 64rank规模可用；B7/B6/L48待续。

## 2026-12-26 05:00 — coarse 邻居交换泛化
- coarse_nb_exchange 扫描 nb_off[vol*33] 推导对端rank（去重≤64，reqs128），
  所有 mpi_multi nranks>1 启用；4-rank Job11957161 local coarse Xc2/Tc2
  reldiff3.455e-10逐位一致；L24 Job11957235逐位一致solve18.133s。
  L48 grid(6,1,1,12) 72CG结构就绪（transfer 98KB/CDM/neighbor），未提交。


## 2026-12-26 任务书更新与弃用说明
- 当前活动任务书为 `logs/v20261227.txt`（历史 `logs/v20261226.txt` 归档；未对齐项与性能深化按 L8/L16 快速迭代对齐）。
- 上游已弃用部分（例如 strict-MG）不再移植到 pyqsw；相关历史源码保留冻结，同步矩阵
  中 strict-MG 项标 N/A（deprecated）。

## 2026-12-27 — A1 M1 单 rank c64 plain 共享批 lockstep 默认启用

- `qsw_slave.c` 提供 row-major batch compact Clover 内核
  `clover_apply_compact_ldm_batch_c64`（`compact=3`）：每 site tile 只装载一次
  72 行 row-major 逆矩阵，B 个 RHS 逐个流式复用固定 lV/lS/lOut 缓冲，行求和顺序
  与单源 row-major kernel 一致；LDM 预算 `QSW_LDM_POOL_SAFE_BYTES`（默认
  `QSW_LDM_POOL_BYTES=225024`）保持，单源 c64/c128 内核不变。
- `qsw_host.c`：eligible 单 rank c64 plain multi-RHS（单 rank、c64、n_rhs 2..16、
  无 warm start、block-diag 可打包）默认走 lockstep 路径；`PYQSW_MRHS_C64_BATCH=0`
  回退 generic（其他 dtype/多 rank/超限/非 block-diag 自动回退）。`clover_mrhs_c64_solve`
  在第一次 `vec2_dot_batch_op` 后镜像单源的 alpha 半步提前收敛判定（`||r-alpha v||<=tol`
  时 `x_o += alpha*pvec`、迭代计数+1、冻结该 RHS，不执行 omega 步），消除 L8
  maxdiff 1.192e-6；`clover_mrhs_c64_plain_batch_impl` 保持直接 planar I/O、
  persistent 9-vec 工作区（≤300MB，仅 compact_mode3）、复用残差缓冲与
  fail-closed 真残差检查。
- 实测（单 rank，生产库 1528881 B sha256
  `9d4c5ed7cdbb6e29bf9c91ad71643cf72c1f530503810e501c7e7db2c2d94de0`，
  qsw_host.c sha256 `070f6dbb…00c3d`）：L8 B=4 c64 multi81.20/72.79ms（generic
  97.33/97.40ms，solve-only1.361/1.521、all-in3.326/3.706，maxdiff0）、L16 B=4
  968.51/835.43ms（generic1047.18/1028.81ms，solve-only1.535/1.777、
  all-in3.758/4.214，maxdiff0）；L8 B=2/B=8 maxdiff0；c128 未受影响
  （Jobs12018052/12018105/12018166/12018258/12018405）。
- 待续：c128 batch dslash/Clover/vecdot 共享内核与多 rank plain 批路径；mixed
  multi-RHS 复用；保持 maxdiff0/真残差与 LDM z-tile。详见
  `logs/v20261227014809.txt` 与 `logs/v20261227.txt` A1。

## 2026-12-27 — A1 M1 多 rank plain c64 batch 扩展

- `applyCloverBistabCgMultiRhsQsw` 的 c64 plain lockstep 启用条件由
  `!b.mpi_mode` 改为几何门禁 `grid[1]==1 && grid[2]==1 && dims>0 && dims[3]%2==0`
  （单 rank 与 x/t-split 多 rank；xz-split 仍回退 generic；`PYQSW_MRHS_C64_BATCH=0`
  回退 generic）。
- 最终生产库 1528881 B sha256 `8d5e2dae…3be9`（qsw_host.c `a4b6a6b5…6c5c`，
  slave `3e3fa035…3aa`）；L16 2-rank x/t-split、4-rank x-split c64 均 maxdiff0、
  真残差 fail-closed（Jobs12018867/12018944/12019045），2-rank x 278.60/243.54ms
  vs generic 315.89/314.82ms；L8 默认复核 Job12019154 maxdiff0。
- 日志 `v20261227020505.txt`；待续 c128 batch dslash/Clover 与 xz-split。

## 2026-12-27 — A1 M1 c128 共享批内核与 c64/c128 默认启用

- 新增 `qsw_dslash_batch_ldm_c128.h`：`dslash_batch_p2_c128` 按
  `b_chunk=(QSW_LDM_POOL_BYTES/(span*elem)-21)/12` 分组处理 RHS，tile 选择
  以最小 33 行保留 full z-tile；halo 缓冲 `[n_rhs][12][face_sites]` 支持
  x/t-split 多 rank。`qsw_slave.c` 新增 `clover_apply_compact_ldm_batch_c128`
  并派发 dtype=3/compact=3；dtype3 phase0/2 派发 batch dslash，phase1 复用
  通用 `dslash_halo_phase1_c128`（支持 batch RHS）。
- `qsw_host.c`：`spawn_dslash_batch_c128`、`spawn_clover_apply_batch` 支持
  c128；`clover_mrhs_msym_apply_c128`/`clover_mrhs_c128_solve`/
  `clover_mrhs_c128_plain_batch_impl` 实现 c128 lockstep；8-vec 工作区
  （x_o/rv/r_tilde/pvec/v/sv/tv/tmp；初始化 b__o=v、rhs_sym=pvec；iter0
  pvec copy rv；持久 static ≤512MB）。c64/c128 eligible plain 均默认启用
  （`PYQSW_MRHS_C64_BATCH=0`/`PYQSW_MRHS_C128_BATCH=0` 回退），几何门禁
  `grid[1]=grid[2]=1` 且偶 T。
- 最终生产库 **1562805 B** sha256 `75ec81e9…c69a`（host `41b5f546…ace60`、
  slave `0ef60461…f109`、新头 `330b4cd8…4d0d`）；L8 c128 默认
  134.87/114.90ms、L16 2019.84/1763.52ms（vs generic2064.87/2058.11ms）、
  2-rank x 560.21/499.69ms、4-rank x 316.59/263.90ms，均 maxdiff0/真残差
  pass（Jobs12019541/12019650/12019903/12019977/12020012/12020091/12020291/
  12020579）。详见日志 v20261227023842.txt。

## 2026-12-27 — A1 M1 xz-split（Gz>1）多 rank plain batch

- `qsw_dslash_halo_phase1.h` 新增 Gz>1 低/高 z 面 pack 与高面 backward-hop
  预计算（`hop_compact_c64/c128`，与 scalar hop 同 col 顺序）；c64/c128
  batch dslash 头支持 Gz>1：forward 末片用 recv_fwd[2]+本地 gauge，backward
  首片累加 recv_bwd[2]；host/slave 条件放宽为 `grid[1]=1`（含 x/t/xz-split），
  单 RHS Gz>1 也走 tiled phase1/p2（与 batch 同 kernel，maxdiff0）。
- 最终生产库 **1579249 B** sha256 `22174f6b…8f35`（host `a706611a…929d2`、
  slave `0f910e6c…49eab`、batch 头 `dd0131e6…ad95e`/`ebaa2dd0…3e64d`、
  phase1 头 `0bd31283…e011f`）。L16 4-rank xz-split grid(2,1,2,1) B=2：
  c128 **344.58/283.96ms** vs generic 367.45/333.89ms、c64 **159.61/138.96ms**
  vs generic164.87/163.43ms，maxdiff0/真残差 pass；L8 默认回归 maxdiff0
  （Jobs12022558/12022045/12022150）。详见日志 v20261227032700.txt。

## 2026-12-27 — A1 M1 Gy-split / 任意 4D 多 rank batch

- `qsw_dslash_halo_phase1.h` 新增 Gy>1 低/高 y 面 pack 与 backward-hop；c64/
  c128 batch 头移除 Gy=1 限制并修正 y 面 halo 索引；host/slave geometry
  gate/dispatch 泛化为任意 4D grid（仅 dims>0、偶 T），single RHS Gy>1 同走
  phase1/tiled_mr 路径。最终生产库 **1571820 B** sha256 `52c36dad…e24c`
  （host `defe7ee2…b066a`、slave `778cc087…6eee97`、c64/c128/phase1 头
  `a455e9a2`/`3c17ba3c`/`e91e11b5`）。
- L16 4-rank xy grid(2,2,1,1) 默认 c128 306.27/248.59ms（vs generic334.13/
  305.80ms）、c64 156.24/138.40ms（vs generic162.83/161.17ms）；yz
  grid(1,2,2,1) c128 339.55/284.54ms、c64 160.52/141.69ms，均 maxdiff0
  （Jobs12022965/12023009/12023036/12023338）。详见 v20261227034600.txt。

## 2026-12-27 — A1 M3 mixed multi-RHS 复用（workspace + compact4）

- `clover_mrhs_c64_solve` persistent workspace 放宽到所有 compact_mode；
  `QswMixedCache` 新增 `cei_rm/coi_rm`（从 site-major 缓存 16-site 分块
  转置，`rhs_tile=1` 不创建），mixed B>=2 走 row-major compact4（float scale
  匹配单源），B=1 保持 site-major compact2；`PYQSW_MRHS_V8=1` 不变。
- 最终生产库 **1579821 B** sha256 `8cf622d2…557d`（host `286c36f8…166c`、
  slave `96637023…de82`）；L16 mixed 3529.50/2803.27→**3283.44/2473.15ms**
  （-7.0%/-11.8%，solve-only0.771/1.005，maxdiff0），L8 mixed
  256.65/198.31→**252.34/186.71ms**（maxdiff0），plain L8 回归 maxdiff0
  （Jobs12023613/12023706/12023805/12024749/12024815/12024910）。详见日志
  v20261227042504.txt。

## 2026-12-27 续 — mixed 外层 workspace 与回归

- `QswMixedCache` 新增 `mws_*` 外层缓冲（按 `mws_Bcap` 惰性分配/扩容，
  cache_clear 释放），消除每 chunk 88–237MB malloc/calloc/free；L16 mixed
  tile1 3281.73→**3214.97ms**（tile2 2462.29ms），L8 **253.47/185.99ms**，
  maxdiff0；生产库 1579869B sha `cc44aa57…d74d`（host `7bf0905e…782c`）。
- 回归：L24 6CG Job12025214 rel5.589e-7/its10 与 Job12012476 一致；非均匀
  6-rank batch MG Job12026075（Galerkin4.870039e-7、solve its2
  true_rel3.540994e-14、batch st0 its[2,2] true_rel3.541e-14 s0.771）；
  mixed 2-rank x-split Job12026163 c128 mixed 1084.39/721.04ms maxdiff0、
  c64 plain 245.07/245.06ms maxdiff0。

## 2026-12-27 — A5/A6 非均匀 wide-MG fused batch 与 batch coarse 收敛

- `applyCloverWideMgFgmresBatchQsw` 支持 axis-separable 非均匀 fine/coarse 块并
  删除此前 sequential single-RHS 回退：fine halo 尺寸仅依赖非法向三轴（axis
  neighbors 共享），每 rank 局部 fine/coarse 整除块由 `mg_transfer_v8_supported`
  与局部 transfer 处理；校验 fine/coarse axis 表（`mg_axis_tables`）。
- `QswCoarseNbCache` 泛化为 axis-separable 变步长 gather 布局：`rank_off/
  rank_elems/rank_vol` 与每 `(site,slot)` 的 `nb_off/nb_vol/nb_peer`；
  `coarse_nb_exchange` 使用变长 per-peer 点对点（sender 本地块字节数，receiver
  按 peer 块大小与专属 gather 偏移）；`coarse_rep_matvec_c64` 用 neighbor
  vol stride；host 变步长 replicated 非均匀路径保留
  `PYQSW_MG_COARSE_HOST_NONUNIFORM=1` opt-in（默认非均匀改走逐 RHS 原生
  `applyMultigridACoarseSolveQsw`，因 host scalar replicated matvec 对 B2
  慢于原生；L16 6-rank B2 host0.222 vs 原生0.147s）。
- `applyMultigridACoarseSolveBatchQsw` 增加每 RHS 相对残差收敛早停：更新后
  本地 ||r||² 经 MPI_Allreduce，全部 RHS `||r||/||b|| < tol` 才结束（此前
  uniform batch coarse 无 tol 检查跑到 breakdown；L16 6-rank coarse_its 44→6）。
- `use_v8` 要求 `grid[1]==grid[2]==1`（非 v8 标量 batch 支持任意 4D）；非均匀
  `n_rhs<=2` 禁用 v8（8-lane padding 负收益，B2 0.918→0.775s）；`use_v8_tx`
  依赖 `use_v8`。
- 实测（6 rank grid(2,1,1,3)，L16 非均匀，mixed c128/c64 fine64）：
  B2 最终 **0.698s vs 顺序0.771s（1.10×）**、true_rel3.541e-14；
  B8 最终 **1.898s vs 顺序3.086s（1.626×）**、true_rel3.552e-14；
  uniform L8 单 rank `probe_legacy_mg_mixed_align` 与 2-rank x-split
  `probe_a5_mixed_mg_mpi_mrhs` 回归 PASS（Jobs12028670/12028790）。
- 最终生产库 **1579946 B** sha256
  `a83f457772a65e4ade0d63781239276f24d7d603c8fc3db8f99a183a8e0d94a0`
  （host `3ab4439cb75633d33bebccf14ca459a4d3118f9659c9ecd1117683a758263e30`，
  slave/头文件不变）；详见日志 `logs/v20261227060900.txt`。

## 2026-12-27 — A4 tagged builder 批量 S 应用（batch dslash/compact3 Clover）

- 负结果先记：c64 multi-rank x/t split 用 `spawn_dslash_clover` mode1/3 +
  site-major pack 融合 builder 四步数值通过但退化（L16 1.216-1.224 vs
  0.932-0.939），已回退（日志 v20261227062800.txt）。
- 正结果（已提交）：`applyMultigridBuildStencilTaggedQsw` 在
  `use_compact_ee && use_compact_odd`（`pack_clover_blockdiag` row-major
  `[72][HS]` 可用）且 `smooth_steps==0`、`batch>1` 时，将 runner 的 S 应用
  改为按 `apply_chunk`（默认4，`PYQSW_MG_TAGGED_APPLY_BATCH=1..16` 覆盖，
  1禁用）批量：`spawn_dslash_batch_c64/c128`(parity0) →
  `spawn_clover_apply_batch(compact_mode=3, mode0)` →
  batch dslash(parity1) → `spawn_clover_apply_batch(compact_mode=3, mode1,
  scale=kappa²)`；输出直接写入 `schur_batch` 对应 slot；dense Clover、
  null smoothing、chunk<=1 回落原逐 run 四步。
- 额外缓冲 `src_w/tmp_a_w/tmp_b_w` 共 `3*apply_chunk*vbytes`；每 rank 峰值
  近似 `(3+batch+3*apply_chunk)*vbytes + 33*lvol*csize +
  33*E*E*lvol*csize + 33*gvol*csize + 2*72*half_sites*csize`（packed
  compact；dense 不额外分配）。profile 行末 `abatch=%d`（0=未启用）。
- 实测：L16 6-rank 非均匀 E4 stencil 0.932-0.939→**0.800-0.807s（-14.5%）**；
  uniform L8 2-rank 0.212→**0.151s（-28.8%）**；L8 c128 单 rank 0.323→
  **0.271s（-16.1%，apply0.182→0.124）**；Galerkin/true_rel 与同 probe 旧库
  基线逐位相同；chunk8 基本中性（0.802-0.808，apply0.375/0.493）默认保持4。
- 最终生产库 **1579946 B** sha256
  `541070f9feb7158e3fd00a8049f1083f7b5f92147a701d40511bc023aa99c50e`
  （host `b3544e40410a06b15e03dd22af688a8f3a071c2c414e8bb8ba367d6af03579b1`，
  slave/头文件不变）；Jobs12030160/12030225/12030291/12030337/12030395/
  12030493；详见日志 `logs/v20261227064200.txt`。

## 2026-12-27 — A4 builder contract 批量 33

- tagged builder 默认 `PYQSW_MG_CONTRACT_BATCH` 12→33（host 上限33；slave
  `mgt_contract_c64/c128` runs 上限16→33），每 probe 三组 contract 合并为一次，
  null 向量重读 3→1 次；额外 `schur_batch` 12→33*vbytes（L16 E4 +~25MB/rank、
  L24 E8 6-rank +~149MB/rank；env 可回退）。
- 实测：L16 6-rank 非均匀 contract 0.208→0.179-0.180s（-13.6%）、stencil
  0.800-0.806→0.780-0.790s；uniform L8 2-rank stencil 0.151→0.146s；L8 c128
  contract 0.068→0.057s；Galerkin/true_rel 与基线逐位相同。
- 最终生产库 **1579946 B** sha256
  `57025ba4aad714220020f1e78fd0987c5bd1a4b28390d34fba2024778329dcc`
  （host `456d376dea8962abbee3f1623730c8997a6ac32b9de300c9415848905ab20b06`、
  slave `c577b882f86aa8aaa4af71c5145dbd116345a0bec35e63b327d3c3ad4b445346`）；
  详见 logs/v20261227084700.txt。

## 2026-12-27 — 补齐 cuda-qcu 缺口 §4.E-2：multi-RHS 任意 n_rhs 与 rhs_tile 分块

- `applyCloverBistabCgMultiRhsQsw`：
  * plain c64/c128 共享批路径取消 `n_rhs <= 16` 限制；按
    `tile = (rhs_tile > 0 && rhs_tile < n_rhs) ? rhs_tile : n_rhs`（上限 16）
    分块，block-diagonal Clover 逆每次调用只打包一次，各块复用同一 workspace；
  * `clover_mrhs_c64_solve`/`clover_mrhs_c128_solve` 新增 `planar_stride` 参数：
    chunk 传全局 n_rhs 作为 even→odd 平面跨度，直接读写全局 `[2][n_rhs]`，
    不分配 chunk 拷贝缓冲；`iters_out`/真残差验收逐块完成并按全局 RHS 写回，
    `g_iterations` 取块最大值，`g_true_rel` 保持最后一个 RHS；
  * mixed c128（`PYQSW_CLOVER_MIXED=1`）取消 `n_rhs <= 16`，沿用 `rhs_tile`
    （默认 4、上限 8）tile 循环和 `mws_*` 复用。warm start/dense Clover/
    其他几何仍 fail-closed 逐 RHS 串行回退。
- 实测：L8 单 rank B=20、2-rank grid(2,1,1,1) / 4-rank grid(2,2,1,1) B=18、
  L16 单 rank B=20 对照 generic（env=0）maxdiff0、its 相同、真残差通过；
  Jobs12037444/12037572/12037616/12037651；生产库 1579956B sha
  `62cb57ab…`（host `87e15591…`、qsw.py `3d9971e0…`）；详见
  `logs/v20261227095353.txt`。

## 2026-12-27 — §4.E-2 续：MG MultiRhs / wide-MG batch 任意 n_rhs 与 rhs_tile

- `applyCloverMultigridMultiRhsQsw`：`mixed_coarse` 路径取消 n_rhs<=16，按
  rhs_tile（上限16）分块，当前块 planar `[2][B]` 打包 `[B][2]` 调
  `applyCloverWideMgFgmresBatchQsw`，逐块检查 conv/fres 与
  `legacy_mg_full_true_residual` 并写全局 iters/rel；scratch 仅 min(n_rhs,tile)
  份 full_bytes。
- `applyCloverWideMgFgmresBatchQsw` 原实现更名内部
  `clover_wide_mg_fgmres_batch_tile`；公开 wrapper：n_rhs<=16 保持原单块内核；
  n_rhs>16 按 `PYQSW_MG_MRHS_TILE`（默认4、上限16）连续 `[n_rhs][2][vec]` tile
  搬运，allocated_bytes 返回每 tile 峰值。
- 实测：L8 单 rank B=18 Legacy tile0/8/1=1.72/1.08/2.93s、直接 batch
  default/env8=1.30/1.05s（alloc 78.8/157.5MB）vs_single2.1e-14/diff0；
  L16 单 rank B=17 Legacy tile8/4=41.74/39.41s、batch default/env8=
  38.87/37.68s（alloc1.26/2.52GB）同数值通过；L16 batch 慢于单源参考21.16s
  约1.8–2×（记录待优化）。Jobs12038278/12038576；生产库1588202B sha
  `367ce02d…`（host `2e552537…`、qsw.py `51ad0db9…`）；详见
  `logs/v20261227101700.txt`。

## 2026-12-27 — §4.E-2/3 plain multi-RHS warm start 批量化 + 上游 env 别名

- `clover_mrhs_c64_solve`/`clover_mrhs_c128_solve` 新增 `use_initial_guess`：
  从 planar 输出 odd 块取初值、共享批 msym 计算 `r=rhs_sym-M_sym x_o`、逐 RHS
  初始收敛 0 迭代冻结/`bnorm2==0` 清 x_o，按 rhs_tile 分块；plain 快速分支
  不再排除 warm（mixed c128 仍 cold，warm 走 plain c128 批）；generic serial
  回退修复为调用前拷贝 planar 输出 odd 块到临时输出。
- env 别名 `PYQCU_CLOVER_BISTABCG_MIXED`、`PYQCU_MG_FINE64`、
  `PYQCU_MG_COARSE_C64`（`env_flag_on`/`mixed_env_on`/`mg_fine64_env_on`，
  level1 dtype 未设时混合 env 推断 c64 coarse）。
- 实测：L8/L16 单 rank B=18 generic vs batch warm maxdiff0、its 相同；
  L8 c64 8→5/c1289→7，L16 c64 7→5/c12810→7，零迭代初值 its 全0，alias
  maxdiff0（Jobs12040100/12040412）；生产库 1588533B sha `43568ff3…`
  （host `afe8c283…`）；详见 `logs/v20261227105500.txt`。

## 2026-12-27 — L16 单 rank MG batch 粗层改用原生逐 RHS

- 诊断：L16 E4 mixed B=8 batch19.27s 中 host replicated coarse=11.93s；
  RHS 外层重排 `coarse_rep_matvec_c64` 退化到16.76s，已回退。
- `applyMultigridACoarseSolveBatchQsw` 增 `nranks==1` 分支：单 rank uniform
  coarse 逐 RHS 调用原生 `applyMultigridACoarseSolveQsw`（64 从核 LDM/DMA），
  多 rank 路径不变。L16 B8 coarse 11.93→0.148s、batch19.27→7.51s；
  L8 B18 Legacy tile0/8/1=1.55/0.89/2.59s、batch1.11/0.86s 全 PASS。
  生产库 1588537B sha `61159d35…`（host `fe777641…`）；详见
  `logs/v20261227112500.txt`。

## 2026-12-27 — L24 完整矩阵与 L32 48 核组非均匀网格实测

- L24 48 核组真实 LIME 的 point/wall/laplace-eigen × MG/mixed 6 场景全部
  通过，MG prod_total 45.683/46.986/48.498s，mixed total 98.452/113.639/
  119.957s；48/48 rank st0 conv1 finite；生产库不改（1588537B sha
  `61159d35…`，host `fe777641…`）。
- L32 48 核组采用非均匀 grid(4,2,2,3)、T parts [24,24,16]：轴可分非均匀
  块在 Stout/Clover halo 与 MG coarse 路径可用（Stout unitarity 2.890e-10、
  point/wall MG 真残差≤7.898e-9）；L32 point/MG solve217.645s prod249.540s、
  wall/MG solve208.052s prod242.198s；10×0.12 Stout + 单 rank native
  Laplacian Lanczos 生成 laplace-eigen 源（λ=7.155126440142e-2，
  true_res=8.950e-6，400 it）。详见 logs/v20261227122100.txt 及后续 L32 日志。
- L32 48 核组完整矩阵（point/wall/laplace × MG/mixed）实测：MG prod_total
  249.540/242.198/269.178s，mixed total 254.183/246.625/272.145s
  （max_true_rel≤4.934e-9）；MG 与 mixed 总时长基本持平；laplace/MG
  true_rel max 1.214e-8 略高于1e-8；MG_TOL=5e-9 重跑 Job12047196 得
  max5.289e-9、solve249.853s、prod281.746s 全部通过；详见
  `logs/v20261227125900.txt`。

## 2026-12-27 — L32 nonuniform MG batch fused Schur 优化

- 根因：`wide_mg_schur_batch_raw` 的 fused batch 分支被 `dslash_fuse_ok` 的
  `grid[1]==1 && grid[2]==1` 限制挡住；实际 `dslash_batch_p2_c64`/
  `dslash_halo_phase1_c64` 已支持任意 4D 分块与 fused Clover。
- 新增 `dslash_batch_fuse_ok`（batch LDM `rows=12*B+21+72` + Z tile 容量判定
  `rows*tz*Ht*8 <= QSW_LDM_POOL_BYTES`），`wide_mg_schur_batch_raw` 对
  `n_rhs>1` 合并旧/新条件（单 RHS/原路径保持）；`spawn_dslash_batch_c64` 补
  `gauge_time_cache`（匹配 `g_time_gauge_owner` 时 phase1 time 面复用）。
- SW L32 grid(4,2,2,3)/Tparts[24,24,16]：2-iter profile（Job12054043→
  12054393）post3.171→2.491s、solve6.033→5.327s，true_rel 逐项一致；全生产
  point/MG 12 源 Job12054519（B=8+4，fresh）its 不变、true_rel 不变、solve
  217.645→180.158s（-17.2%，1.208×）、prod249.540→211.077s（-15.4%，
  1.182×）、48/48 st0/finite；最终库 1588580B sha `b60743fd…` 2-iter smoke
  Job12054965 post2.474s/solve5.345s 同残差。备选 grid(16,1,1,3)/
  factors(2,4,4,4) Job12054767 2-iter solve4.462s（再 -16.2%），待全收敛验证。
  详见 `logs/v20261227155400.txt`。

## 2026-12-27 — v8 Gy/Gz 任意 4D halo 扩展与 L32 v8 生产验证

- `cpp/qsw/src/qsw_simd_v8_ldm.h`：`dslash_v8_p1_c64` 增 Gy/Gz compact 6-row
  低面 pack/高面 backward hop；`dslash_v8_p2_c64` 解除 `Gy=Gz=1` 限制，
  d 循环 `gdim=Gx/Gy`，z full-z/half-z tile 在 Gz>1 实现 recv compact
  expand+color_hop/add（Gz=1 原路径保留）；`qsw_host.c` 取消
  `spawn_dslash_v8_c64` 与 wide-MG batch `use_v8` 的 Gy/Gz=1 条件
  （保留 `n_rhs<=8`、`PYQSW_MG_NO_V8`、非均匀 B<=2 scalar 策略）；
  `qsw_slave.c` simd_v8 分发仅检查 c64。
- 验证（库 1588636B sha `a5a3c1a8…`）：L8 4-rank Gy=2 Job12055964 与
  Gz=2 Job12056009 均 batch B=2 vs 单源 B=1 maxdiff0/its[1,1]/
  rel~1.01e-7/finite；L32 grid(4,2,2,3) 2-iter profile Job12056033
  post2.474→1.155s（-53.3%）、solve5.345→4.000s；L32 point/MG 12 源
  Job12056115 setup load7.189+0.745/stout4.184/clover1.295/null14.749/
  stencil1.343s；its/true_rel 与基线逐项一致（≤5.426e-9）、solve
  133.706s（较无 v8 180.158s -25.8%，较初版217.645s -38.6%）、
  per11.142s、prod166.186s（较无 v8 211.077s -21.3%，较初版249.540s
  -33.4%）、48/48 st0 finite；对 mixed point（prod254.183s）1.529×。
- 备选 grid(16,1,1,3)/Tparts[24,16,24]/factors(2,4,4,4) 全生产
  Job12055593：its/conv/true_rel（≤5.745e-9）通过、solve156.634s、
  prod193.671s、48/48 st0 finite；v8 后 grid(4,2,2,3) 更快，保留备选。
  详见 `logs/v20261227162500.txt`。
