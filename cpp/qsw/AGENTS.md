# AGENTS.md — cpp/qsw

Sunway SW64 原生 `pyqsw.qsw` 后端（PyQCU `qcu` 的 SW 移植）。已实现单 rank 与
MPI 多 rank、c64/c128 的 compact-parity Wilson hopping/dslash 与奇偶 Schur Wilson
BiCGStab/CG 求解器；Clover/stout/Laplacian/multigrid 等入口暂未实现。

## 文件

| 文件 | 说明 |
|---|---|
| `include/qsw_abi.h` | `Qsw` C ABI 与状态码 |
| `src/qsw_internal.h` | host→slave 参数结构：`QswDslashArgs`（含 dagger）、`QswVecArgs`、`QswDotArgs` |
| `src/qsw_host.c` | 参数协议/边界相位校验、applyInit 状态表、spawn/join、Schur 与 BiCGStab/CG 宿主递推、迭代 getter |
| `src/qsw_slave.c` | 64 从核 Wilson hopping 内核（gamma 变换 + 3×3 SU(3) 链接乘 + 奇偶时间折叠 + dagger + 四方向 halo send/recv）、向量更新核、共轭点积部分和核 |
| `make.sh` | `swgcc` 构建脚本，产物 `libpyqsw_qsw.so`（不入库） |

## 数据协议

- `params int32[58]`：格点/网格、`_PARITY_`（目标 parity）、`_DATA_TYPE_`
  （c64=2 / c128=3）、`_DAGGER_`（12，0=H，1=γ5Hγ5）、`_MAX_ITER_`、`_SET_PLAN_`
  （Wilson 可用 0/1）、`_SET_INDEX_`（applyInit 状态槽）。
- `argv real[8]`：`mass`、`atol`、`sigma`、…、`csw`；实类型由 dtype 决定。
- `set_ptrs int64[101]`：槽 100 为四方向边界相位位掩码（bit d set => p_d=-1）。
- 布局：规范场 `[2,3,3,4,X,Y,Z,T/2]`；compact 费米子 `[4,3,X,Y,Z,T/2]`；
  整体求解费米子 `[2,4,3,X,Y,Z,T/2]`；`site=((x*Y+y)*Z+z)*(T/2)+t2`，
  `t=2*t2+(((x+y+z)&1)^parity)`；组件按 `spin*3+color` 优先。
- `applyInitQsw` 记录当前 `_SET_INDEX_` 槽的 mass/atol/csw 与相位；`applyEndQsw`
  使槽失效但保留迭代计数供 getter 读取。

## 构建

```bash
source /usr/sw/SACA/setenv-All-SACA
bash cpp/qsw/make.sh          # 生成 cpp/qsw/libpyqsw_qsw.so
```

host/slave 分别 `-mhost`/`-mslave` 编译后用 `swgcc -mdynamic -shared` 链接；
Python 侧 `pyqsw/qsw/qsw.py` 通过 ctypes 加载（`PYQSW_QSW_LIB` 可覆盖路径）。
多 rank 支持在 host 端用 `dlopen("libmpi.so.0")` 动态绑定 MPI（`-DQSW_WITH_MPI`
仅用于编译期 MPI 头文件类型/常量；不要把 `libmpi` 直接链进本共享库，SW 工具链下会
破坏 slave section 布局并导致从核 CPE 异常）。`make.sh` 在存在
`/usr/sw/mpi/mpi_current/include` 时启用该绑定；单 rank（grid 全 1、node_size=1）不
初始化 MPI、不加载 libmpi。

## 多 rank halo 与边界相位

- `QswDslashArgs` 增加 `grid[4]`、`coord[4]`、`halo_phase`（0 单 rank 完整核、
  1 只打包/计算 send halo、2 用 recv halo 执行 stencil）与四方向 `send/recv_fwd/bwd`
  面缓冲（`[12][face_sites]` compact 分量主序）。
- 方向 `d` 且 `grid[d] > 1`：低面打包原始源旋子发给 rank-minus（供对方高面前向 hop），
  高面预计算后向 hop 贡献发给 rank-plus（供对方低面后向 hop）；本地 kernel 跳过跨 rank
  边界 hop，只在 `coord[d]==grid[d]-1` 的全局 wrap 上乘 `phase[d]`（`grid[d]==1` 时
  本地 wrap 仍乘 `phase[d]`）。时间方向按 compact `t2` 折叠并用 `b=eo^parity` 判断
  边界（前向 `t2==Ht-1 && b==1`，后向 `t2==0 && b==0`）。
- host 在 MPI 交换后再次 spawn 从核完成 stencil；求解器点积本地 64 从核部分和经
  `MPI_Allreduce` 求和；分散/重建与单 rank 相同。

## 数值口径与内核

- 裸 hopping：`H psi(x) = Σ_μ [(1-γ_μ) U_μ(x) psi(x+μ)
  + (1+γ_μ) U_μ(x-μ)^† psi(x-μ)]`（无 I、无 kappa 因子）；dagger 交换 gamma
  符号（`H† = γ5 H γ5`）。
- 全 Wilson 算子：`M = I - kappa H`，`kappa=1/(2*mass+8)`。
- 求解器：`S = I - κ² H_oe H_eo`（奇 Schur），`b__o = b_o + κ H_oe b_e`，
  解 `S x_o = b__o`，`x_e = b_e + κ H_eo x_o`；BiCGStab 用共轭点积
  `<a,b>=Σ conj(a)b`；CG 解正规方程 `S† S x = S† b__o`。
- 向量更新 `QswVecArgs.mode`：0 清零、1 拷贝、2 `a+αb`、3 `a+αb+ωc`、
  4 `a+β(b-ωc)`；点积核输出 64 份部分和由 host 汇总（支持 c64/c128）。
- 转换参考实现见 `pyqsw/qsw/reference.py`，torch 基线见
  `pyqsw/qsw/torch_backend.py`。

## 约定

- 不修改 `refer/git-rep/PyQCU` 子库；新增代码与注释遵循仓库 form 约定，`.so/.o/build`
  不入库。
- 扩展求解器/Clover/stout 时必须保持同一 ABI，并同时补数值回归与 SW 计算节点实测。
