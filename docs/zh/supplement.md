# 补充

## 规范布局与约定

- 规范场：`[3, 3, 4, x, y, z, t]`（规范 `CCDxyzt`）；费米子：
  `[4, 3, x, y, z, t]`（`SCxyzt`）；时空轴始终为最后四轴。
- 根辅助函数在名称中编码布局（`CCDXYZT`、`SCXYZT`、`CCDxyzt`、`SCxyzt`、
  `Cxyz`、`ECxyz` 等）。全球点阵数组为 `XYZT`，rank 本地数组为 `xyzt`；
  大小写区分全局与本地尺寸，不得混用。
- HDF5/LIME 数据集以 `t` 最快（LIME 载荷顺序 `z,y,x`）；请使用根
  `get_*`/`save_*` 辅助函数在 LIME/QDP、HDF5、NPY 与规范布局之间转换，不要
  手工 reshape。
- 边界相位为四个 ±1 符号（`boundary_phase`）或时间方向符号（`t_boundary`）；
  `get_boundary_phase_word_from_boundary_phase` 生成诊断用 4-bit ABI 字。
  奇偶拆分场将时间轴压缩为 `T/2`；不要手工将完整场 reshape 为奇偶布局。
- 一个 Python 进程对应一个 MPI rank。`grid_size` 定义四维进程网格，每个 rank
  拥有大小 `whole_lat_size / grid_size` 的本地块，仅加载/生成自己的本地场。
  奇偶布局要求本地各向长度为偶数。

## 原生后端与 ABI 对等性

| 属性 | `sw-qsw`（`backend="qsw"`） | `torch-qsw`（`backend="torch"`） |
|---|---|---|
| 目标 | 神威 SW64 计算节点 | CPU（便携） |
| 实现 | C/SW64 从核 LDM/DMA 内核 + SW-MPI 桥（`cpp/qsw`） | PyTorch（`pyqsw.qsw.torch_backend`、`pyqsw.torch`） |
| 定位 | 生产 | 参考、兼容与同环境性能对照 |
| 原生 C ABI 符号 | 冻结 C ABI 封装（`apply*Qsw`、`get*Qsw`、`verify*Qsw`；ctypes 桥） | 不适用（Python/Torch） |
| Legacy MG | levels 2..5 递归 V-cycle；in-run setup 与 `coarse_assets` 缓存；FGMRES/CA-GCR 外层；MR/Chebyshev 平滑 | levels >= 2 参考 LegacyMultigrid；默认/MR 平滑 |
| 融合多右端 | Legacy-MG 与独立 Clover BiCGStab；批量 tile（12-RHS 默认 B8+4 分批） | Torch 批量 Krylov / 参考多右端 |
| 混合粗层/fine64 | c128 细层/c64 粗层混合 Legacy-MG（`levels=2`）与独立 c128/c64 混合 BiCGStab | c128/c64 混合独立 BiCGStab（`levels=1`） |
| 多 rank | SW-MPI local/global rank，Stout/Clover 扩展 ghost halo | 分布式奇偶检查的 MPI halo 上下文 |

`sw-einsum`（`cpp/einsum/libpyqswdeinsum_sw.so`）是单 rank `pyqsw.einsum`
原生后端，含 C++ greedy 规划器（`applyPlanQcd`）与从核 LDM/DMA 分块收缩
内核；无原生库时回落 NumPy。`python -m pyqsw --json` 报告 `qsw`、`einsum`、
`kupl` 与 `cuda`；后两者在 PyQSW 中显式 `N/A`（fail-closed）。

内部 C ABI 入口属于实现细节；用户程序使用前面页面记录的根门面与根辅助函数。

## LDM 容量策略

SW64 从核硬件每核私有 LDM 256 KiB。PyQSW 的从核 LDM 池按最大运行安全容量
`QSW_LDM_POOL_BYTES=225024 B` 编译（219.75 KiB；静态 LDM `251656 B`，动态
余量约 10 KiB，三缓冲按 192 B 对齐为每个 75008 B）。该默认值为硬性要求：禁止
缩回旧 96 KiB 子集。各内核必须按全池动态布局最大安全 tile、DMA 段长、双缓冲
与批量收缩；任何 LDM 布局改动后须对从核目标文件运行 `ldmreport`，确认私有
LDM 总量 <= 256 KiB 并记录实际占用/有效载荷。几何放不下时内核必须 fail-closed
返回非零状态，不得静默截断池。

## 输入 LIME 规范场产生信息

生产运行使用神威侧提供的单文件 USQCD/QIO LIME 规范场。文件名编码系综参数
（`beta6.20_mu-0.2770_ms-<ms>_L<X>x<T>_cfg_<cfg>.lime`），完整记录保存在
实测工作簿中：

| 格点 | LIME 文件 | 大小 (bytes) | SHA-256（前缀） | SciDAC suma/sumb | Chroma |
|---|---|---:|---|---|---|
| L24 | `beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime` | 509,748,592 | `a49773fa...` | `78701b4c` / `e66a379a` | 3.43.0 |
| L32 | `beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime` | 1,208,077,112 | `daa59a53...` | `3d0aeffd` / `d77be5d2` | 3.43.0 |
| L48 | `beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime` | 6,115,435,952 | `e3b27a2e...` | `798198ce` / `6768db7f` | 3.44.1 |

完整 LIME 记录包含 QIO/SciDAC 文件/记录 XML（尺寸、precision D/64-bit、
`QDP_D3_ColorMatrix`、colors 3、spins 4、typesize 144、创建日期）以及
Chroma `ProgramInfo`、`HMCTrj` 与 `MCControl` XML：`SEOPREC_CLOVER` 费米子
作用量与包含 `-0.277`、`-0.240`/`-0.231` 的 HMC mass，`clovCoeff=1.160920225783`
（12 位精度），Stout `n_smear=1, rho=0.125`，边界 `1 1 1 -1`，规范
`beta=6.2/6.20`，`LCM_STS_FORCE_GRAD` 积分器（外层 `n_steps` 8/10/15），
RNG seed、`StartUpdateNum`（等于配置号）、保存间隔/前缀与运行日期。完整
记录见实测工作簿 `docs/PyQSW_final_measurements_20261228.xlsx` 的
`08_LIME_Gauge_Provenance` 与 `08b_LIME_XML_Records` 表；比较运行前必须核对
文件 SHA-256 或 SciDAC 校验和身份。

## 生产验证门禁

- **独立残差**：必须用不同算子路径（如根 `pyqsw.matvec` 或独立探针算符）
  重新计算 `||A x - b|| / ||b||`，不得只看求解器递推残差。
- **MG 门**：有效 MG 运行要求逐源报告满足 `preconditioner_gate_events == 0`
  且 `preconditioner_gate_disabled == False`。
- **配置身份**：比较性能前必须记录格点、本地形状、MPI 网格、dtype、
  mass/kappa、csw、边界相位、solver/levels、`dof`、`mg_grid`、
  `mu_pre`/`mu_post`、容差、源类型与坐标（使用 laplace 本征源时记录本征文件）、
  规范场身份/SHA-256 与 LIME 文件元数据（文件名、大小、校验和、XML gauge
  产生信息如 `cfg`、`beta`、`mu`、`ms`、尺寸与精度）、硬件（SW64 节点/核组/
  内存）、编译器/工具链版本、远端库路径与 SHA-256。缺少身份信息的墙钟数字
  不可比较。
- **快速门**：`python -m pyqsw --selftest` 运行 Torch 与（可用时）原生 `qsw`
  小规模独立残差求解；缺失原生库为 `SKIP`，不算 `PASS`；
  `python -m pyqsw --selftest --lattice 4 4 4 8` 指定显式偶数格点。它只做
  正确性检查，不代表性能。
- **多 rank 门**：`prod(grid_size)` 必须等于 MPI communicator 大小；检查全部
  rank 状态 0、输出 finite、迭代数/真残差一致与全局归约（至少 2-rank / 4-rank
  网格），并记录 `bsub` 资源分配。
- **L48 生产门**：按用户要求生产测量使用 48CG/96CG（8/16 节点×6CG）；192CG
  （32 节点×6）依赖调度配额，配额拒绝时记录拒绝证据。L48 单节点 6CG setup
  作为内存/LDM 边界验证（direct_out Clover make），不作为完整生产计时行。

## 发行说明

- 版本 `0.4.1`（修正 0.4.0 的默认预设尝试）：18 个真实 SW `sw-qsw`
  Legacy-MG 扩展标度 run（`default_mg`/`best_mg` × L24/L32/L48 ×
  24/48/96CG；L24/L32 12 源 point B8+4；L48 4 源 B4 临时折中，L48 24CG
  `best_mg` 为适配 `restart=20` 主机内存改用 B2+2）对比 PyQCU 风格
  `default_mg` 臂（E=20、`dof=(12,20)`、block `4^4`、`mu_pre=0`、
  `mu_post=20`、`restart=5`、`max_iter=500`）与 SW tune 得到的 qsw-mg
  生产 `best_mg` 臂（E=4、`dof=(12,4)`、block `4^4`、`mu_pre=1`、
  `mu_post=28`、`restart=20`、`max_iter=80`），均为 FGMRES+MR、
  `tol=5e-9`、`coarse_max_iter=8`、`coarse_tol=1e-16`、`nv_iters=3`、
  `nv_tol=0.1`、`seed=42`、`PYQSW_MG_FINE64=1`。全部 rank 状态 0、收敛、
  finite；独立真残差 max `<= 2.799e-9`（`best_mg` 臂 `<= 2.609e-9`）。
  SW-tuned `best_mg` 在所有格点/CG 获胜（default/best solve 1.247–1.950×；
  L48 24CG solve 1.010×，E=4 setup 使 total 1.306×），其通用设置成为
  `qsw`/`torch` 共用新默认 `mrhs` MG 预设：`levels=2`、`dof=(12,4)`、
  `mg_grid=(4,4,4,4)`、`outer="fgmres"`、`smoother="mr"`、`mu_pre=1`、
  `mu_post=28`、`nv_iters=3`、`nv_tol=0.1`、`restart=20`、
  `coarse_max_iter=8`、`coarse_tol=1e-16`、`coarse_tol_factor=1e9`、
  `min_size=4`（SW 生产另用 `tol=5e-9`、`max_iter=80`、
  `PYQSW_MG_FINE64=1`）。工作簿 `13_Extended_MG_Scaling` 表记录全部 18 行
  （`13_Extended_MG_Scaling` 保留 18 行原始扩展数据，并与 18 行当前生产 `best_mg`/`mixed_bicgstab` 整合进 `02_Summary_Matrix` 共 36 个当前汇总 cell、03/04/05/06/09 明细表及 44 个 dashboard 图表：default_mg(旧, pre-stab58) vs SW-tuned best_mg 的 24/48/96CG solve/per-source/total 对比，以及当前 best_mg vs mixed BiCGStab 生产对比；工作簿 19 表 44 图）。`10_Baseline_stab88` 复制完整 54 行 PyQCU stab88 参考（含 default_mg）；`10b_Comparison_vs_stab88` 将全部 36 行当前 QSW 实测对 qcu/quda 双参考展开为 72 行对照（含 `our_cg`/`our_role` 列）；`10d_QSW_Coverage` 将已测/缺失 CG 组列为显式缺口；`14_Chart_Annotations` 为每图提供详细图注/配置行（臂参数、源数、硬件/库、边界与数据引用）；全部表统一 B8+4/B4/B2+2/B12 (tile=8) 规范批次记号。同版本 tune 修复：`pyqsw.tools.tune` 使用 schema
  `pyqsw.tune.v1`、边车 `pyqsw.solver.{profile,record}.csv`、默认缓存
  `$PYQCU_ROOT/data/tune/pyqsw-tune.json`（否则 `~/.cache/pyqsw/tune.json`）
  与 `pyqsw_version`；`mrhs.tune_solver` 使用 SW Legacy-MG mode-word 编码、
  前置 SW `fgmres-mu28-pre1` 臂（共 12 臂）、以 MPI-MAX 汇总计时、验收集体
  一致且仅 rank 0 写缓存；修复 `_mpi_compat` SW fallback `Allreduce` 集体
  死锁。边界：SW wide Legacy-MG 必须 `PYQSW_MG_FINE64=1`（PyQCU L48
  `fine64=0` 当前路径无法复现），且 SW 网格/CG 数不同于 PyQCU 基线。
- 版本 `0.3.0` 收束预览版后的缺口集：完整 L24/L32/L48 生产矩阵（L48
  48CG Legacy-MG 与 96CG mixed BiCGStab，point/wall/laplace 每场景 12 源；
  192CG 请求被调度器用户配额拒绝；单节点 6CG setup 边界 Job11959654）；原生 Legacy-MG `levels>2`、
  CA-GCR/Chebyshev、缓存 `coarse_assets` 传递与 Torch 对等；G3.2 多右端批量
  tile（B=12 默认 8+4，L16/L24/L32 A/B 最高 1.476×）以及 G3.3 batch-null
  负结果回退；真实 SWPyTorch L16 2-MPE 对比（B5 compact parity、B1
  LegacyMultigrid、B3 build_stencil）；`pyqsw.einsum` SW 原生相对
  `opt_einsum` 的性能边界；LDM/资源 KPI 审计；本地参考工作流契约（可选、
  fail-closed）；完整 L24/L32/L48 生产矩阵（含 L48 point/wall/laplace、MG/
  mixed 与本征资产）；以及与 PyQCU 文档结构完全对齐的本七页双语 Read the Docs
  站点。
- `docs/PyQSW_final_measurements_20261228.xlsx` 最终实测工作簿汇总全部生产与
  差分证据（19 表、36 个当前汇总 cell、完整 54 行 PyQCU stab88 参考、72 行当前
  全部 arm 对比、显式 CG 组覆盖缺口、4 组 44 个图表及 44 行图表图注/配置目录）
  和 LIME 规范场产生信息（文件名系综参数、SHA-256、SciDAC 校验和及 Chroma
  ProgramInfo/HMCTrj/MCControl XML 记录）。历史日志与临时探针保留在源码仓库 `logs/` 与 `data/`（临时
  探针被忽略），不进入本文档站点。
- Strict-MG、CUDA/KUPL 与 DCU/NPU 路径在 PyQSW 中为 N/A/已弃用，按
  fail-closed 拒绝或在诊断中报告 `N/A`。
- 源发行包只包含 `pyqsw/`、`cpp/` 与打包文件；测试（`pyqsw/testing/`）、
  文档、日志、skills 与 `refer/` 仅存在于源码仓库。PyPI 与 Read the Docs
  发布仅在用户明确授权后执行。
