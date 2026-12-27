# AGENTS.md — pyqsw.einsum

单 rank `pyqcd.einsum` 到神威 SW 环境（`switp`）的移植实现。上游参考来自只读子库
`refer/git-rep/PyQCD/pyqcd/einsum`（固定提交见 `refer/git-rep/README.md`），本目录
保留公共 API 与纯 Python 规划/执行语义，并把数值执行接入 `cpp/einsum` 的 SW 从核库。

## 移植约定

- 包名由 `pyqcd` 改为 `pyqsw`；公共接口保持 `contract` / `contract_path` /
  `contract_expression` / `PathInfo` / `shared_intermediates` / `paths` /
  `backends` / `helpers` / `parser` 等同名行为。
- `kupl/einsum.py` 的 ctypes 桥保留原 ABI，但原生库默认路径指向
  `cpp/einsum/libpyqswdeinsum_sw.so`（可用 `PYQSW_EINSUM_SW_LIB` 覆盖）；
  `PYQCD_EINSUM_KUPL_PLAN` 默认开启，使兼容的 NumPy 收缩走 SW 原生计划执行。
- SW 移植默认关闭上游 `mixed` 降精度默认路由（`_api.py` 中 `default_mixed=False`）：
  保持输入精度并优先进入 SW 原生快速路径；默认关闭配置表查询（`_profile_cache`
  开关缺省 0）与特化路径（`_specialize.enabled` 缺省关闭；需显式
  `PYQCD_EINSUM_PROFILE=1` / `PYQCD_EINSUM_SPECIALIZE=1` 或参数开启）；新增
  `_api.contract` 编译程序快速缓存（按方程/形状/dtype/optimize 复用原生程序），
  `contract()` 成功走原生时 `last_kernel()` 报告 `ran='sw_native'`。
- 远端计算节点实测环境见 `skills/pyqsw-env-switp/references/environment-facts.md`；
  原生 C 源码、ABI 与构建/性能说明见 `cpp/einsum/AGENTS.md`。

## 测试与验证

- 本地（无 SW 库时自动回落纯 Python 执行）：
  `python3 -m unittest -v pyqsw.testing.test_einsum`
- SW 计算节点：在 SWPyTorch 1.13 Python 3.10 环境通过 `bsub` 运行探针，
  使用 `cpp/einsum/make.sh` 构建；正确性对照 `numpy.einsum`，性能对照同环境
  `opt_einsum`（例如 `ij,jk->ik` 512³ f64 约 1141×、c128 256³ 约 209×；
  转置布局与 3-step 链同样走分块从核快速路径）。
- 仍在进行/未移植的上游可选资产：`cuda/` 后端、`test.py`/`bench_*.py` 命令行与基准
  脚本；本地保留了核心 48 个模块（含特化表，远端最小测试包暂时排除大表；SW 移植默认
  关闭特化，因此核心默认入口已无需环境变量即可在计算节点走原生快速路径）。

## 2026-12-27 §4.F 接口补齐

- 补齐上游 `pyqcd/einsum` 缺失脚本：`test.py`、`bench_generic.py`、
  `bench_mixed.py`、`bench_specialized.py`（导入/模块名改为 pyqsw）；
  `python -m pyqsw.einsum.test --help` 与 `bench_generic --list` 可运行；
  C4 278/278 保持。
- 仍未移植：`cuda/` 可选 GPU 后端（SW N/A）。`applyPlanQcd` C ABI 已补齐：
  `cpp/einsum/src/{plan_core.cpp,sw_plan.cpp}` 移植上游 greedy C++ 规划器（SW
  `swg++ -std=c++17` 主核编译），固定/随机差分与 Python greedy 的
  path/cost/largest 完全一致；SW 实测见 `logs/v20261227151000.txt`。
