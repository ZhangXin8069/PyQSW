# AGENTS.md — pyqsw.qsw

`pyqcu.qcu` 的 SW 移植（参考 `refer/git-rep/PyQCU/cpp/cuda/qcu`）。
当前里程碑实现单 rank 与 MPI 多 rank 的 compact-parity Wilson hopping/dslash、
奇偶 Schur Wilson BiCGStab/CG 求解器；`cpp/qsw` 为对应神威 SW64 从核后端。

## 文件

| 文件 | 说明 |
|---|---|
| `define.py` | 扁平 ABI 常量与 `make_params` / `make_argv` / 边界相位编解码 |
| `qsw.py` | ctypes 桥：加载 `cpp/qsw/libpyqsw_qsw.so`（`PYQSW_QSW_LIB` 可覆盖），暴露 `*Qsw` 与 `*Qcu` 兼容别名；支持 NumPy 与 CPU torch 张量地址 |
| `reference.py` | 纯 NumPy 布局转换与 Wilson hopping 参考（与 PyQCU torch 参考一致） |
| `torch_backend.py` | 同环境 `torch-qsw` 参考/性能基线（eager torch 实现） |

## ABI 与布局

- `params int32[58]`、`argv real[8]`（c64→float32，c128→float64）、
  `set_ptrs int64[101]`（槽 100 为边界相位位掩码）。
- 规范场 `[2,3,3,4,X,Y,Z,T/2]`；单奇偶费米子 `[4,3,X,Y,Z,T/2]`；求解器整体
  费米子 `[2,4,3,X,Y,Z,T/2]`（偶/奇 parity 块）。
- 裸 hopping 语义：`H psi(x) = Σ_μ [(1-γ_μ) U_μ(x) psi(x+μ)
  + (1+γ_μ) U_μ(x-μ)^† psi(x-μ)]`；参数 `_PARITY_` 是目标 parity，输入块为
  互补 parity。
- 求解器：`M = I - κ H`，`κ = 1/(2 m + 8)`；奇偶 Schur
  `S = I - κ² H_oe H_eo`，`b__o = b_o + κ H_oe b_e`，
  `S x_o = b__o`，`x_e = b_e + κ H_eo x_o`；BiCGStab/CG 均按 cuda-qcu 线性代数
  语义在 64 从核执行 dslash 与向量核，host 主核只做标量递推与 spawn/join。
- `applyWilsonBistabCgDslashQsw` 应用 `S`；`applyWilsonCgDslashQsw` 应用
  正规方程算子 `S† S`。`getCloverBistabCgIterationsQsw` 返回本槽最近一次求解迭代数。

## 多 rank 协议

- 每个 Python 进程 = 一个 MPI rank；`params` 的 `_LAT_*` 为 rank-local 格点尺寸（均为偶数），
  `_GRID_*` 为四维进程网格（乘积 = `MPI_COMM_WORLD` size），`_NODE_RANK_`/`_NODE_SIZE_`
  为 MPI rank/size；rank 线性化顺序为 `x` 最慢、`t` 最快。
- rank-local 场是全局 compact 场按 `(cx*lx, cy*ly, cz*lz, ct*(lt/2))` 的切片；
  各 rank 需提供本地规范场与本地费米子块。dslash 的 4 个方向按 `grid[d] > 1`
  交换 halo：低面原始源旋量与高面后向 hop 贡献；四方向边界相位只在全局 wrap
  （`grid[d]==1` 的本地 wrap 或 `coord[d]==grid[d]-1` 的 rank wrap）生效。
- 求解器的共轭点积在 host 做本地 64 从核部分和后再 `MPI_Allreduce`，保证各 rank
  标量递推与停机一致；`applyWilsonBistabCgDslashQsw`/`applyWilsonCgDslashQsw`
  在多 rank 下需所有 rank 集合调用。
- SW 上 Python 进程必须由 `bsub` 直接作为 MPE 任务启动（不要经 shell wrapper），
  例如在已 source SWPyTorch 环境的提交 shell 中：
  `bsub -o log -q q_sw_expr -shared -akernel -n 4 -cgsp 64 -share_size 2048 python3 script.py`；
  脚本用 `qsw.mpi_rank()/qsw.mpi_size()` 设置 `NODE_RANK/NODE_SIZE`。
  `cpp/qsw` 以 `dlopen("libmpi.so.0")` 动态绑定 MPI，不链接 libmpi（链接 libmpi 会
  破坏 SW 混合共享库的 slave section 布局导致从核异常）。

## 测试与基准

- 本地：`python3 -m unittest -q pyqsw.testing.test_qsw`（无 SW 库时原生 smoke 自动跳过）。
- 多 rank 计算节点：作业 `11794086`（2 rank，x/t 切分）与 `11794187`（4 rank，
  xy/xt 切分）验证 dslash 相对误差 c128≈1.7e-16、c64≈9.2e-8（parity×periodic/antiperiodic），
  BiCGStab/CG 全局真残差 rel≈2.5e-11–1.8e-10。
- 单 rank 计算节点：作业 `11788198`/`11789573` 验证 c64/c128 dslash、BiCG/CG 残差
  （c128 BiCG rel≈3.8e-10、CG rel≈1.4e-9；c64 rel≈1.8e-7）与 Schur 伴随；
  8³×16 c128 dslash 8.84ms，对比同环境 torch 基线 1052ms（约 119×）；4⁴ c128
  BiCG 22 迭代约 42ms。
- 不修改 `refer/git-rep/PyQCU` 子库；Clover/stout/Laplacian/multigrid 等入口
  后续按同一 ABI 扩展，仍保持 fail-closed 与数值回归。
