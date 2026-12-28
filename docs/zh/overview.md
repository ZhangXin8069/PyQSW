# 概括

本文档描述 PyQSW `0.4.1`。PyQSW 在神威 `switp`（SW64）计算环境中提供四维格点
上的格点 QCD Dirac 算子、多重网格求解器与单 rank `pyqcd.einsum` 移植。对外
公开的 Python 用户端口只有直接导出在 `pyqsw` 根上的快捷入口：

- 六个四段式生产门面：`pyqsw.mrhs`（`dirac_mrhs`）、`pyqsw.matvec`
  （`dirac_matvec`）、`pyqsw.laplace_matvec`、`pyqsw.laplace_eigen`、
  `pyqsw.stout_smear`、`pyqsw.gauss_gauge`（`GaussGauge`）；
- 根生产辅助函数：`pyqsw.get_*` 与 `pyqsw.save_*`，覆盖布局转换、
  LIME/HDF5/NPY 读写、源构造、边界相位、自旋基、本征列表、perambulator 与
  propagator；
- `pyqsw.einsum` 命名空间：实现单 rank `pyqcd.einsum` 契约。

内部子模块、ctypes/原生绑定与兼容 shim 属于实现细节，不作为用户端口。

## 生产后端

| 后端 | 目标硬件 | 实现 | 定位 |
|---|---|---|---|
| `sw-qsw`（`backend="qsw"`） | 神威 SW64 计算节点 | C/SW64 从核 LDM/DMA 内核 + SW-MPI 桥（`cpp/qsw/libpyqsw_qsw.so`） | **生产主体** |
| `torch-qsw`（`backend="torch"`） | CPU（便携） | PyTorch（`pyqsw.qsw.torch_backend`、`pyqsw.torch`） | 参考对照、兼容性与同环境性能基线 |
| `sw-einsum` | 神威 SW64 | `cpp/einsum/libpyqswdeinsum_sw.so`，C++ greedy 规划器 + 从核 LDM/DMA 分块 | **`pyqsw.einsum` 生产后端**；缺失时回落 NumPy |

`sw-qsw` 使用一个 Python 进程对应一个 MPI rank、四维进程网格 `grid_size` 与
rank-local 紧凑场；原生内核使用 SW64 从核 LDM，默认采用最大运行安全池
`QSW_LDM_POOL_BYTES=225024 B`（256 KiB 硬件 LDM 扣除静态/工具链头部）。多 rank
通信区分节点内 local rank 与 global rank，通过 SW-MPI 实现。Strict-MG、
CUDA/KUPL 与 DCU/NPU 后端为 **N/A**，按 fail-closed 处理。

## 根 API 契约

六个门面共享同一生命周期：

1. `give(...)` 按引用保存调用方拥有的输入/输出张量与参数（不复制张量）；
2. `init()` 打开原生层级/会话（或构建参考算符）；
3. `run()` 按当前输入/输出列表执行并原地写入输出张量；
4. `end()` 释放中间资源与原生资源，不释放调用方张量。

输入输出张量均为**按 rank 切分后的本地张量**：规范场 `[3,3,4,x,y,z,t]`，
费米子 `[4,3,x,y,z,t]`；`whole_lat_size` 为全局 `[X,Y,Z,T]`，`grid_size` 为
进程网格 `[Gx,Gy,Gz,Gt]`，其乘积必须等于 MPI communicator 大小。批量选项
（`mrhs_batch`、`matvec_batch`、`stout_smear_batch` 等）必须整除列表长度；
列表可在 `init()` 与 `end()` 之间替换。奇偶布局要求本地各向长度为偶数。

## 生产范围

- `pyqsw.mrhs`：真实 Legacy 多重网格（`solver="multigrid"`、`levels>=2`，
  默认 FGMRES+MR；原生还支持 CA-GCR 外层、Chebyshev 平滑与多级缓存传递）与
  独立 Clover BiCGStab（`solver="bicgstab"`、`levels=1`），支持共享 setup
  多右端、c128/c64 混合精度（`mixed_precision=True` 或
  `PYQSW_MG_FINE64=1`；原生 Legacy-MG 要求 complex128 输入且混合 MG 为
  `levels=2`）以及融合多右端批量/tile。默认 MG 预设（`default_mg`，
  `qsw` 与 `torch` 后端共同使用）采用 SW tune 得到的 qsw-mg 自身
  `best_mg` 设置：`levels=2, dof=(12, 4)`（E=4, e=12）、
  `mg_grid=(4, 4, 4, 4), outer="fgmres", smoother="mr", mu_pre=1, mu_post=28,
  nv_iters=3, nv_tol=0.1, restart=20, coarse_max_iter=8, coarse_tol=1e-16,
  coarse_tol_factor=1e9`，来自 SW `best_mg` 调参与真实 `default_mg`/`best_mg`
  × 24CG/48CG/96CG 实测。
- `pyqsw.matvec`：完整 Wilson-Clover dslash；`pyqsw.laplace_matvec`：三维
  规范协变 Laplacian；`pyqsw.laplace_eigen`：多批 Laplacian 本征对；
  `pyqsw.stout_smear`：多规范场 stout smearing；`pyqsw.gauss_gauge`：原生与
  Torch 后端的确定性多场 Gaussian SU(3) 规范场生成（规范 `[3,3,4,x,y,z,t]`
  完整布局输出）。
- 根生产辅助函数负责 rank 分块、格式转换、源构造、收缩计算、
  perambulator/propagator 以及 HDF5/LIME/NPY 输出。
- `pyqsw.einsum`：单 rank `contract`、`contract_path`、`contract_expression`、
  路径规划与 NumPy/SW 原生后端。

## 生产基线

以下数据均在神威 `switp` 计算节点以原生 `sw-qsw` 后端实测：LIME 规范场输入，
mass `-0.277`，csw `1.160920226`，边界相位 `(1,1,1,-1)`，complex128 场，
无 MG cache，独立真残差验收门 `1e-8`/`5e-9`（全部 rank finite、求解状态 0）：

| 场景 | 资源/网格 | 源数 | solve 时间 (s) | 生产总耗时 (s)* | 独立真残差 |
|---|---|---:|---:|---:|---|
| L48 point，Legacy-MG（`fgmres`+MR，E=4） | 48CG，8 节点×6，grid `(6,1,1,8)` | 12 | 822.774 | 986.213 | max 2.730e-9 |
| L48 wall，Legacy-MG（`fgmres`+MR，E=4） | 48CG，8 节点×6，grid `(6,1,1,8)` | 12 | 789.627 | 958.146 | max 3.972e-9 |
| L48 laplace，Legacy-MG（`fgmres`+MR，E=4） | 48CG，8 节点×6，grid `(6,1,1,8)` | 12 | 855.915 | 1016.424 | max 5.718e-9 |
| L48 point，混合精度 BiCGStab | 96CG，16 节点×6，grid `(4,2,1,12)` | 12 | 1061.472 | 1114.349 | max 4.561e-9 |
| L48 wall，混合精度 BiCGStab | 96CG，16 节点×6，grid `(4,2,1,12)` | 12 | 1053.733 | 1107.887 | max 4.989e-9 |
| L48 laplace，混合精度 BiCGStab | 96CG，16 节点×6，grid `(4,2,1,12)` | 12 | 1128.003 | 1179.552 | max 4.968e-9 |
| L32 point，Legacy-MG v8 | 48CG，8 节点×6，grid `(4,2,2,3)` | 12 | 180.158 | 211.077 | max 5.426e-9 |
| L32 wall，Legacy-MG v8 | 48CG，8 节点×6，grid `(4,2,2,3)` | 12 | 126.298 | 158.790 | max 7.898e-9 |
| L32 laplace，Legacy-MG v8 | 48CG，8 节点×6，grid `(4,2,2,3)` | 12 | 148.932 | 179.981 | max 5.289e-9 |
| L32 point，混合精度 BiCGStab | 48CG，8 节点×6，grid `(4,2,2,3)` | 12 | 226.216 | 254.183 | max 4.748e-9 |
| L32 wall，混合精度 BiCGStab | 48CG，8 节点×6，grid `(4,2,2,3)` | 12 | 220.841 | 246.625 | max 4.934e-9 |
| L32 laplace，混合精度 BiCGStab | 48CG，8 节点×6，grid `(4,2,2,3)` | 12 | 247.384 | 272.145 | max 4.900e-9 |

*Legacy-MG 生产总耗时为 `prod_total_s`（不含独立检查时间）；混合 BiCGStab 总耗时
为探针 `total_s`（含独立检查）。分离的 solve/check/raw 列与完整 L24/L32/L48
12 源矩阵见实测工作簿。*

L48 生产使用 48CG/96CG 网格（8/16 节点×6CG）；192CG 请求（32 节点×6）被
调度器按用户资源配额拒绝（`Exceed user avail resource quota`）。L48 单节点
（6CG）setup 在 `direct_out` 下满足内存/LDM 边界，但完整生产求解按实际耗时
要求采用跨节点 48CG/96CG。全部作业记录、point/wall/laplace × MG/mixed 全矩阵
条目与 LIME 规范场元数据归档在源码仓库 `logs/` 与
`docs/PyQSW_final_measurements_20261228.xlsx` 最终实测工作簿中；比较运行以
前者与工作簿为准。

### 扩展 Legacy-MG 标度实测（`default_mg` / `best_mg` × 24CG/48CG/96CG）

真实 SW 原生 `sw-qsw` 点源实测（`L24`/`L32` 12 源，batch B8+4；`L48` 4 源，
B4 临时折中；`L48` 24CG `best_mg` 为适配 `restart=20` 主机内存改用 B2+2），
`FGMRES+MR`、`tol=5e-9`、`coarse_max_iter=8`、`coarse_tol=1e-16`、
`nv_iters=3`、`nv_tol=0.1`、`seed=42`、`PYQSW_MG_FINE64=1`。`default_mg`
臂为 PyQCU 风格基线（`E=20`、`dof=(12,20)`、block `4^4`、`mu_pre=0`、
`mu_post=20`、`restart=5`、`max_iter=500`）；`best_mg` 臂为 SW tune 得到的
qsw-mg 生产 `best_mg`（`E=4`、`dof=(12,4)`、block `4^4`、`mu_pre=1`、
`mu_post=28`、`restart=20`、`max_iter=80`）。全部收敛、状态 0、输出 finite，
独立真残差 max `<= 2.799e-9`（`best_mg` 臂 max `2.609e-9`）：

| 格点 | CG | default_mg（PyQCU 风格）solve / total (s) | best_mg（SW tune）solve / total (s) | default / best solve |
|---|---:|---:|---:|---:|
| L24 | 24 | 94.603 / 149.557 | 70.140 / 90.874 | 1.349× |
| L24 | 48 | 48.291 / 83.539 | 35.584 / 47.669 | 1.357× |
| L24 | 96 | 27.294 / 51.570 | 21.881 / 32.199 | 1.247× |
| L32 | 24 | 440.934 / 576.710 | 256.398 / 306.632 | 1.720× |
| L32 | 48 | 262.460 / 339.700 | 139.743 / 173.083 | 1.878× |
| L32 | 96 | 159.726 / 204.330 | 81.909 / 100.807 | 1.950× |
| L48 | 24 | 1056.753 / 1642.127 | 1046.365 / 1256.913 | 1.010× |
| L48 | 48 | 385.932 / 722.626 | 236.548 / 361.062 | 1.632× |
| L48 | 96 | 153.523 / 363.716 | 122.726 / 192.354 | 1.251× |

SW tune 得到的 qsw-mg 自身 `best_mg` 设置在所有格点/CG 组合获胜（L48 24CG
solve 基本持平，E=4 setup 使 total 快 1.31×），已成为 `qsw`/`torch` 两个
`mrhs` 后端共用的新 `default_mg` 预设。SW wide Legacy-MG 路径要求
`PYQSW_MG_FINE64=1`（PyQCU L48 `fine64=0` 组合当前路径无法复现）；网格/CG 数
亦不同于 PyQCU 基线。逐 run 阶段、迭代与残差见工作簿
`13_Extended_MG_Scaling` 表与 `logs/v20261228192500.txt` /
`logs/v20261228212000.txt`。

墙钟数字依赖补页记录的硬件、输入与环境身份；比较前必须逐项核对配置与 LIME
输入身份。

## 文档结构

- 快速开始 — 安装与一次 `pyqsw.mrhs` 生产求解（集中预设、`gauss_gauge` 或
  LIME/HDF5 导入并统一经过 `stout_smear`）。
- 核心功能 — `qsw` 与 `torch` 门面和配置配方。
- 辅助功能 — 根生产辅助函数、`pyqsw.einsum`、可移植验证与诊断命令。
- 安装与排错 — 原生 SW 构建、SWPyTorch 运行环境、环境变量与常见故障。
- 补充 — 布局约定、ABI/对等性说明、LDM 策略、验证门与发行说明。
