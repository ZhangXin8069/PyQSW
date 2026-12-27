# AGENTS.md — cpp/einsum

Sunway SW64 原生 `pyqsw.einsum` 后端。线程目标是把 version-2 收缩计划
交给计算节点的 64 个从核执行；规划同时提供 Python `_plan_py.py` 与移植自
PyQCD 的 C++ `applyPlanQcd` greedy 规划器（无内存限制；其它规划器/限制请求
返回非 0，由 Python 回落）。

## 文件

| 文件 | 说明 |
|---|---|
| `include/einsum_define.h` | 冻结 C ABI（与 Python ctypes 绑定共享，7 个入口与状态码） |
| `include/einsum_plan.h` | C++ 规划器接口（`PlanSpec`/`PlanOutcome`/`plan_contract`） |
| `src/sw_internal.h` | host→slave 参数结构（形状、标签、步长、GEMM 布局标志） |
| `src/sw_host.c` | version-2 计划解析、执行状态机、从核 spawn/join、GEMM 布局分析 |
| `src/sw_slave.c` | 从核入口与内核：通用 unary/pair + LDM/CRTS DMA 分块 GEMM |
| `src/plan_core.cpp` | 上游 greedy SSA 规划器核心（位集/key table/replay cost） |
| `src/sw_plan.cpp` | `applyPlanQcd` C ABI 校验与 `PlanSpec` 编组 |
| `make.sh` | `swgcc` + `swg++` 构建脚本，产物 `libpyqswdeinsum_sw.so`（不入库） |

## 构建与调用

```bash
source /usr/sw/SACA/setenv-All-SACA   # 登录节点/计算环境
bash cpp/einsum/make.sh               # 需要在 SW 工具链环境执行
```

- host 与 slave 分别用 `swgcc -mhost -fPIC -c` / `swgcc -mslave -fPIC -c` 编译；
  C++ 规划器用 `swg++ -O3 -mhost -fPIC -std=c++17 -c` 编译（仅主核 C++）；
- 链接使用 `swg++ -mdynamic -shared -fPIC`（`-mhybrid -shared` 在 swgcc 7.1.0 会报
  `gp-relative relocation against dynamic symbol __pagesize`，`-mhybrid_dynamic`
  不被识别）；
- Python 侧由 `pyqsw/einsum/kupl/einsum.py`（ctypes 桥）加载 `libpyqswdeinsum_sw.so`，
  `PYQSW_EINSUM_SW_LIB` 可覆盖库路径。
- `applyPlanQcd` 已实现（`sw_plan.cpp` + `plan_core.cpp`，移植自上游
  `apply_plan.cpp`/`plan_core.cpp`）：greedy、无内存限制时输出与 Python greedy
  一致的 `(path, opt_cost, largest_intermediate)`；内存受限或非 greedy 请求返回非 0，
  由 Python 回落；预算/分配失败返回 `QCD_STATUS_MEMORY`。规划调用后仍通过
  `applyCompileQcd`/`applyCompiledQcd` 或 `applyContractQcd` 在从核执行。
- SW 实测（2026-12-27 Job12053064，`swg++ 7.1.0 -std=c++17` 构建）：12 个固定
  方程 path/cost/largest 全匹配 Python `contract_path(greedy)`，`_native.plan()`
  3/3 匹配，120/120 随机整数标签差分匹配；memory-limited/optimal 回落 `None`；
  重新链接后的数值回归 44/44 通过。

## 从核内核与性能

- 通用 unary/pair 内核：按输出扁平下标在 64 从核上切分，直接从 host 缓冲读写，覆盖
  任意行列重排/归约/外积，作为数值正确性兜底。
- 快速内核模式（`SwKernelArgs.gemm_mode` / `unary_mode`）：
  - `1` GEMM：可规范化为 `[B,M,K]×[B,K,N]→[B,M,N]` 的 pair 步，支持 A/B/输出转置
    （`a_trans`/`b_trans`/`c_trans`）；`TM=32, TN=32, TK=64`，阻塞 `CRTS_dma_get*`/
    `CRTS_dma_put*` 分块；`sw_ldm_tmp` 做转置，complex128 约 112 KiB LDM/从核。
  - `2` elementwise：连续同形数组乘，LDM 32KiB 分块 DMA（覆盖 Hadamard/同索引）。
  - `3` split-K dot：`i,i->`，64 从核各自规约 K 切片，host 汇总 64 个部分和。
  - `4` outer/broadcast：`i,j->ij` 及带 batch 广播，`TM=16,TN=128` LDM 块 DMA。
  - unary reduction `unary_mode=1`：输入按 `[outer, reduce, inner]` 视图做
    DMA/LDM 向量累加（如 `ijk->ik`、`ij->i`）。
- slave 编译选项 `-O3 -mieee -msimd`，host/slave 分编后 `-mdynamic -shared` 链接。
- 计算节点实测（2026-12-24，SWPyTorch Python 3.10，对比同环境 `opt_einsum 3.3.0`；
  Python 侧默认关闭 profile 并启用编译程序快速缓存后）：f64 GEMM 256³ 188×、512³
  1141×；c128 128³ 10×、256³ 209×；转置布局 f64 256³ 45–69×；c128 多步链 96³ 8.9×；
  outer 512 6.2×、sum 12.8×、hadamard 8.9×、mv 5.3×、dot 1.4×。详见
  `skills/pyqsw-env-switp/references/environment-facts.md`。

## 约定

- 不修改 `refer/git-rep/*` 子库；源码与注释用简明中英文均可，保持接口/状态码契约。
- 编译产物 `*.so`、`*.o`、`build/` 不入库；提交前运行仓库 form 审计与大文件闸门。
- 新增布局优化必须同时补数值回归（对比 `numpy.einsum`）与性能对比证据，避免只
  主核或未实测的声明。
