# AGENTS.md — PyQSW

**PyQSW By ZhangXin**：格点 QCD 项目。本库定位为将以下对象移植到 `switp`
（神威 SW 计算环境）：

- `PyQCU`（多 rank）；
- `PyQCD`（主要为 `pyqcd.einsum`，单 rank）；
- `refer/BlendingSystem`（本地参考实现，仅本地保留、不入库）。

SW 计算环境开发指南为 `refer/sw-docs`（本地保密目录，仅本地查阅、不入库）。
整体仓库形式继承 `refer/git-rep/PyQCU`（并套用 `~/PyQCU/skills` 的工程约定）；
公开参考子库 `PyQCU`、`PyQCD` 以 submodule 固定在 `refer/git-rep/`。

## 目录结构

| 路径 | 内容 |
|---|---|
| `refer/git-rep/` | 公开参考 Git 子库（submodule）：`PyQCU`、`PyQCD`；来源、固定提交与致谢见 `refer/git-rep/README.md` |
| `refer/` 其余内容 | **保密本地资料**，仅保留在工作区，不入库、不上传；由根 `.gitignore` 第 7 节隔绝 |
| `skills/` | 项目技能库；契约继承 `refer/git-rep/PyQCU/skills/AGENTS.md`，含 `form` 特化与 `pyqsw-env-switp`（SW 环境配置与实测经验） |
| `docs/` | 正式任务文档；`docs/en/`、`docs/zh/` 为 Read the Docs 双语 Sphinx 站点源文（每侧 15 文件：4 配置 + 七节页面 + `guide/*.py` 4 脚本），`docs/.gitignore` 仅忽略 `_build/` |
| `logs/` | agent 三态时间戳日志与 `logs/AGENTS.md` 索引 |
| `data/` | 本地运行时数据与临时工作区；仅契约文件入库 |
| `pyqsw/` | Python 包：`__init__.py`（`__version__`）、`__main__.py`（CLI 诊断）、`einsum/`（单 rank `pyqcd.einsum` 移植与 SW 原生后端绑定）、`qsw/`（`pyqcu.qcu` 移植：单/多 rank Wilson dslash 与奇偶 Schur BiCGStab/CG、Laplacian、Gauss 规范场、Stout 涂抹与 Clover 构造/求逆/Dslash/Dirac/BiCGStab、Clover 多 RHS、MG restrict/prolong/coarse dslash、33-point coarse wide dslash、coarse A BiCGStab、物理 A-MG 传递、null-vector 构建/块局部 CGS2、Strict-MG parity 传递/粗网格 hopping/prepare/reconstruct/matpc/fine MATPC；LDM/DMA 高带宽内核与 SW-MPI local/global rank 通信、torch 参考基线与原生绑定）、`tools/`（`pyqcu.tools` 共享工具移植，当前含 `_legacy_mg_cache.py`：Legacy-MG 33-tensor 全局/ranked-slab HDF5 缓存读写、manifest 与校验工具）、`test/`（随 sdist 发布的正式快速测试端口 `python -m pyqsw.test --quick`）、`testing/`（不随 sdist 发布的非正式测试/文档示例门） |
| `cpp/` | 原生后端源码：`cpp/einsum/`（Sunway SW64 主从混合收缩后端）、`cpp/qsw/`（SW64 从核 LDM/DMA Wilson dslash、奇偶求解器、Laplacian、Stout、Gauss、Clover、MG 基础/33-point/物理/Strict 内核，host 端 extended ghost halo 多 rank Stout/Clover 与 SW-MPI local/global communicator；均含冻结 C ABI 与 `make.sh`；编译产物 `.so/.o` 不入库） |

## 打包与发布

- 根入口：`pyproject.toml`（分发名/导入名 `pyqsw`，PEP 621 元数据）、`setup.py`、`MANIFEST.in`、`LICENSE`、`README.md`、`README.zh-CN.md`。
- 版本同步点：`pyproject.toml`、`pyqsw/__init__.py`、`docs/en/conf.py`、`docs/zh/conf.py`、`docs/{en,zh}/overview.md`、`docs/{en,zh}/install.md`。
- 发布形态：参考 PyQCU，只发 sdist（`python3 -m build --sdist`）；`pyqsw/testing/`、`docs/`、`logs/`、`refer/`、`skills/` 不进 sdist。
- 文档站点：Read the Docs 项目 slug `pyqsw`（repo `https://github.com/ZhangXin8069/PyQSW.git`，默认分支 `main`）；英文配置路径 `docs/en/.readthedocs.yaml`，中文配置 `docs/zh/.readthedocs.yaml` 在 RTD 网页按语言指定并添加 `zh-cn` 翻译。
- 当前状态：`0.4.1` 已发布（PyPI + 双语 Read the Docs）；包含 `pyqsw.einsum` + `cpp/einsum`、`pyqsw.qsw` Legacy-MG v8 + `cpp/qsw` SW 原生内核、PyQCU 兼容公共层与 Torch 参考后端；G1–G8 全部缺口与 L24/L32/L48 生产矩阵闭合；Strict-MG/CUDA/KUPL 为 N/A；LDM 默认最大安全池 `QSW_LDM_POOL_BYTES=225024 B`；双语文档与 PyQCU 七页 RTD 结构对齐；最终实测工作簿 `docs/PyQSW_final_measurements_20261228.xlsx`（19 表 44 图，整合 36 行当前 cell：18 生产 best_mg/mixed + 18 扩展 default_mg(旧,pre-stab58)/best_mg 臂；10 完整 54 行 PyQCU-stab88 参考含 default_mg，10b 72 行当前全部 arm 对比含 CG 组与 qcu/quda，10d 27 家族显式 CG 覆盖缺口，14 图表 44 行详细图注/配置目录，批次统一 B8+4/B4/B2+2/B12 (tile=8)；03 明细含 3 行 pre-v8 历史基线；含图表与 LIME gauge 产生信息）；`pyqsw.mrhs`/`pyqsw.qsw.mrhs`（qsw/torch）默认 MG 预设为 SW tune 得到的 qsw-mg 自身 `best_mg`（dof=(12,4)、mg_grid=(4,4,4,4)、FGMRES+MR、mu_pre=1、mu_post=28、nv_tol=0.1、restart=20、coarse_max_iter=8、coarse_tol=1e-16、coarse_tol_factor=1e9、min_size=4；SW 生产另用 tol=5e-9/max_iter=80/PYQSW_MG_FINE64=1）；`pyqsw.tools.tune` 使用 pyqsw.tune.v1/schema 与 pyqsw.solver.{profile,record}.csv；对外发布/上传必须获得用户明确授权（0.4.1 在本轮用户确认授权下发布，证据 `logs/v20261228212500.txt`）。

## 关键约定

- **参考子库只读**：`refer/git-rep/PyQCU`、`refer/git-rep/PyQCD` 保持上游固定提交；不修改、
  不提交子库工作树内容。需要实验补丁或裁剪构建时，在 `data/` 下的独立工作树进行。
- **保密边界（硬性）**：`refer/` 下除 `refer/git-rep/` 与 `refer/AGENTS.md` 外的全部内容为
  保密本地资料，禁止入库、上传、推送，也禁止写入 `docs/`、`logs/`、`skills/` 等公开产物；
  禁止 `git add -f` 或修改忽略规则绕过。
- **技能**：默认遵循 `~/configure/skills` 与 `~/PyQCU/skills` 的工程约定；本库本地治理技能
  见 `skills/form/SKILL.md`；日志默认按 `log` 技能归档到 `logs/`。
- **日志命名**：`logs/` 使用紧凑时间戳 `vYYYYMMDD[HH[MM[SS]]].txt`，同名冲突追加 `-2`、`-3`；
  `logs/AGENTS.md` 为唯一索引。
- **数据与临时产物**：运行时临时产物写入 `data/tmp/`，不得写入 `logs/`、`docs/` 或仓库其他
  位置，也不得提交到 Git。

## 快速验证

```bash
git diff --check
bash skills/form/scripts/form-audit.sh
bash skills/form/scripts/form-audit.test.sh
"$HOME/configure/skills/form/scripts/form-data-tracking-check.sh" --root "$(git rev-parse --show-toplevel)" --quiet
git submodule status -- refer/git-rep
git ls-files -s -- refer/git-rep
```

<!-- form-skill:start -->
## form 格式约定

> 目标库原有明确约定与本节通用规则冲突时，以原有约定为准；用户明确指令优先于二者。

- 库类型：complex（库名含大写字母）。主导语言：Python，辅助语言：Bash、LaTeX/Markdown。
- 文件命名：Python 模块与 Bash 脚本使用小写下划线，私有模块前缀 `_`；LaTeX/Markdown 使用内容或领域名称；上游参考库与外部资产保留原名。
- Agent 指令唯一名称：`AGENTS.md`；`AGENT.md` 是历史输入错误，不是兼容别名。
- 函数命名：Python 公共接口与内部函数使用 `snake_case`，私有函数前缀 `_`。
- 变量命名：普通变量 `snake_case`；模块级不可变常量使用全大写下划线。
- 对象命名：Python 类型使用大驼峰；领域缩写（QCD、MPI、HDF5、CUDA 等）保留为完整词。
- 名称质量与标签边界：名称清晰简短且语义完整；Git 标签名只作版本引用，禁止进入路径、对象或标识符。
- 顶层目录白名单：`cpp/`、`data/`、`docs/`、`logs/`、`pyqsw/`、`refer/`、`skills/`。
- 根入口文件白名单：`AGENTS.md`、`.gitignore`、`.gitmodules`、`LICENSE`、`README.md`、`README.zh-CN.md`、`pyproject.toml`、`setup.py`、`MANIFEST.in`。
- 参考 Git 库：统一以 submodule 放在 `refer/git-rep/<name>`；`refer/git-rep/README.md` 记录来源、固定提交、用途与致谢；本库分析文档放 `refer/git-rep/docs/`；子库工作树只读。
- 保密边界：`refer/` 下除 `refer/git-rep/` 与 `refer/AGENTS.md` 外的全部内容为保密本地资料，只保留在工作区，禁止入库、上传或复制其内容写入公开报告或日志；根 `.gitignore` 第 7 节以 `/refer/*` 加白名单隔绝，禁止 `git add -f` 或修改规则绕过。
- 文档/日志/数据：正式文档放 `docs/`（md/tex/pdf/图片及 `docs/.gitignore`）；`docs/en/` 与 `docs/zh/` 为 Read the Docs 双语站点源文，每侧 15 个跟踪文件（4 配置 + 七节页面 + `guide/*.py` 4 文件），per-language 配置为 `docs/{en,zh}/.readthedocs.yaml`，仓库根不设 `.readthedocs.yaml`；`docs/AGENTS.md` 必须逐项索引 `docs/` 下全部已跟踪非 RTD 文档；`logs/` 使用 `vYYYYMMDD[HH[MM[SS]]].txt` 紧凑时间戳，索引为 `logs/AGENTS.md`；`data/` 仅跟踪 `.gitignore`、`AGENTS.md`、`README.md`，`data/cache/**` 零例外。
- docs 索引：`docs/AGENTS.md` 必须逐项索引 `docs/` 下全部已跟踪的非 RTD 文档（文件名或 stem 出现），新增/删除文档时同步维护索引；RTD 源文（`docs/en|zh`）按站点结构管理。
- 测试入口：正式随包端口 `python3 -m pyqsw.test --quick`（`pyqsw/test/` 随 sdist 发布，stdlib runner，不 import pytest/`pyqsw.testing`）；非正式源码套件 `python3 -m unittest pyqsw.testing.test_placeholder pyqsw.testing.test_einsum pyqsw.testing.test_qsw pyqsw.testing.test_pyqcu_compat`（`pyqsw/testing/` 不随 sdist 发布；`test_qsw` 无 SW 库时自动跳过；当前 115 tests OK，2 skipped）；文档示例门 `python3 -m pyqsw.testing.docs_examples`。
- 功能复现：`python3 -m pyqsw --json`；打包 `python3 -m build --sdist && python3 -m twine check dist/pyqsw-*.tar.gz`；文档在 `docs/en`、`docs/zh` 上以 `sphinx -W` 构建；形式审计入口 `bash skills/form/scripts/form-audit.sh`（包装通用审计并精确豁免下列已登记例外），提交前运行数据边界与大文件闸门。
- Git 交付：只暂存本任务文件，禁止 `git add -A` / `git add .`；不自动提交或推送；禁止 force push 与改写已推送标签；对外发布 PyPI/RTD 需用户明确授权。
- Git 大文件：除用户明确要求外，禁止提交单个大于 `10,000,000` 字节的文件；每批暂存后运行 `scripts/form-large-files-check.sh`，命中时停止提交并提醒。
- 本地例外：`docs/en|zh` 的 Read the Docs 站点源文件（`.readthedocs.yaml`、`conf.py`、`index.rst`、`requirements.txt`）以及用户要求的最终实测工作簿 `docs/PyQSW_final_measurements_20261228.xlsx` 在通用 `DOC_EXTENSION` 规则下逐路径豁免；`skills/form/scripts/form-audit.test.sh` 的 `TEST_LOCATION` 逐路径豁免；历史第一方代码既有中文注释/docstring（含 `pyqsw/einsum` 生成/移植文件）登记为只读例外，不在格式批次批量重写，新改代码注释保持英文；`logs/` 沿用本地约定保留 `vYYYYMMDD*.txt` 只读历史台账与 `logs/AGENTS.md` 索引，不保留 `logs/<tag>/**` 目录，历史报告用 `git show <tag>:<path>` 回溯；理由与包装器见 `skills/form/scripts/form-audit.sh`。
<!-- form-skill:end -->

## 2026-12-27 §4.F 顶层 PyQCU 兼容层补充

- `pyqsw/` 顶层现为 PyQCU 兼容 103 lazy exports，并含 `production.py` 与
  `cann/`、`api/`、`lattice/`、`smear/`、`solver/`、`torch/`、`tools/`、`qsw/`；
  五大四阶段门面支持 `backend='qsw'` SW 原生后端与 `torch` 参考后端。
- 测试入口补充 `pyqsw.testing.test_pyqcu_compat`（随机 torch 差分/公共导出/
  production/mrhs 兼容测试）；完整本地套件当前 95 tests OK（1 skipped）。
- `pyqsw.einsum` C ABI `applyPlanQcd` 已补齐（`cpp/einsum/src/plan_core.cpp`、
  `sw_plan.cpp`，`swg++ -std=c++17` 主核编译），SW 计算节点 Job12053064 验证
  path/cost/largest 与 Python greedy 一致（固定 12/随机 120/`_native.plan` 3/
  数值回归 44 全 PASS），仅余既有 C 性能边界；详见 `logs/v20261227151000.txt`。
- `pyqsw.qsw.mrhs` Legacy-MG qsw facade 支持 `outer='fgmres'`（SW Job12053656
  L8 同参 bicgstab/fgmres maxdiff0/its2/rel5.629e-6 finite；CA-GCR/Chebyshev
  保持 fail-closed），详见 `logs/v20261227152500.txt`；本地 96 tests OK
  （skipped=1）。

- L32 非均匀 MG 批量 fused Schur 优化（`cpp/qsw/src/qsw_host.c`）：
  `dslash_batch_fuse_ok` 使 Gy/Gz>1 任意 4D 分块启用 batch fused Schur，
  L32 point/MG 12 源 Job12054519 prod249.540→211.077s（1.182×，solve180.158s，
  its/true_rel 不变，48/48 st0 finite）；最终库 sha `b60743fd…`；详见
  `logs/v20261227155400.txt`。

- 多 rank 门禁：L8 4-rank grid(2,2,1,1) qsw Legacy-MG `mrhs` batch B=2 vs
  单源 B=1 maxdiff0/its[1,1]/rel1.0e-7/finite（Job12055290，最终库
  `b60743fd…`）；详见 `logs/v20261227160000.txt`。

- v8 Gy/Gz 任意 4D halo 扩展已完成（`cpp/qsw/src/qsw_simd_v8_ldm.h`,
  `qsw_host.c`, `qsw_slave.c`）：L8 4-rank Gy=2/Gz=2 Job12055964/12056009
  batch vs single maxdiff0；L32 point/MG 12 源 Job12056115 solve133.706s/
  prod166.186s（较无 v8 -25.8%/-21.3%，对 mixed 1.529×）、48/48 st0 finite；
  库 1588636B sha `a5a3c1a8…`；备选 grid(16,1,1,3) Job12055593
  solve156.634s/prod193.671s 全通过但较慢；详见 `logs/v20261227162500.txt`。

- L32 wall/MG v8 全 12 源 Job12056638：its/true_rel 与基线一致
  （max7.898e-9），solve126.298s/prod158.790s（较无 v8 +基线分别 -39.3%/
  -34.4%，对 mixed wall 1.553×/1.748×），48/48 st0 finite；L32 laplace/MG
  v8 复测待配额；详见 `logs/v20261227164100.txt`。

- CLI/self-test 接口补齐：`pyqsw/_selftest.py`（torch/qsw 层独立残差）与
  `pyqsw/__main__.py --selftest [--json] [--lattice]` 对齐 PyQCU，并保留
  既有 `--version/--json` 字段；修复 SWPyTorch 无 LAPACK 时 `check_su3` 的
  `torch.linalg.det`（显式 3×3 余子式）；本地 99 tests OK（1 skipped）；
  SW Job12057891 两层 PASS（torch its87 rel1.234e-6；qsw its14
  rel3.816e-7）；详见 `logs/v20261227171200.txt`。

- 新增 `pyqsw/dslash` 兼容门面（与上游 `pyqcu.dslash` 一致从
  `pyqsw.torch.dslash` 导出 17 个函数），并加入兼容层公共模块测试。

- 移植上游 `test_mrhs_batch_backends` torch 契约测试
  （`test_mrhs_batch_backends_matches_upstream_contract`：outer=fgmres/
  smoother=mr/mu_pre0/mu_post20，batch vs single 独立残差与报告字段）；
  完整本地套件 99 tests OK（1 skipped）。

- PyQCU 公共接口/数值契约收尾（2026-12-27）：`pyqsw/qsw/torch_backend.py`
  去除本地 API 镜像类并改用 `pyqsw.api`（ResidualScope/LatticeGeometry/
  BackendCapabilities/SolveStatus/CGOperator/SolverControl/BiCGStabControl/
  CGControl/FGMRESControl/MRHSControl/SolveResult/CoarsenConfig/MRConfig/
  CycleConfig/StrictMultigridConfig/LegacyMultigridConfig）；修复
  `pyqsw/torch/dslash/__init__.py` 的 `TorchLinearOperator` 指向本地真实适配器；
  `pyqsw/torch/solver/__init__.py` 恢复上游位置参数/`verbose=True` 签名并让
  `fgmres` 经 `pyqsw.tools.vdot` 钩子；新增 `_gmres.py`/`_laplacian_eigen.py`/
  `_legacy_multigrid.py`/`multigrid/legacy_multigrid.py` 兼容 shim（CUDA 惰性
  占位 `_module=None`），LegacyMultigrid `with` 生命周期对齐；`qsw/mrhs.py`
  torch 路径保留原始 torch 对象身份、动态解析 `pyqsw.torch.solver.LegacyMultigrid`、
  init 固定 `PYQCU_PROCESS_GRID` 并在 run 检测变化、end 兼容 close/end；修复
  production/torch tools 残留 pyqcu 导入；`_selftest` 增加
  `_loaded_libqcu_paths` 别名。公共 `__all__`/签名审计与上游无差异；适配运行
  上游公开契约测试大多 PASS（其余 CUDA/KUPL/strict-MG/fixture N/A 或测试字符串
  改写）；新增兼容回归测试；本地完整套件 101 tests OK（1 skipped）。

- SW mpi4py 导入兼容修复（2026-12-27）：SWPyTorch 下 torch 导入后
  `from mpi4py import MPI` 会在原生扩展加载阶段段错误（Job12059664/12059854
  faulthandler 定位 `pyqsw/_mpi_compat.py:16`；日志仅剩 SWTensor blacklist）。
  `_mpi_compat.py` 新增 `_allow_real_mpi4py()`：`platform.machine()=="sw_64"`
  时默认不导入真实 mpi4py，使用已有纯 Python/共享文件 fallback `_Comm/_MPI`；
  非 SW 主机保持真实 mpi4py，可用 `PYQSW_USE_MPI4PY=1` 覆盖；新增
  `test_mpi_compat_sw_fallback_without_mpi4py`。重传 `_mpi_compat.py` 后 SW
  Job12060208（4x4x4x4 selftest）：torch PASS its87 true_res1.234304e-6
  5.294s、qsw PASS its14 true_res3.816238e-7 0.316611s、overall PASS/
  EXIT_CODE=0；本地完整套件 102 tests OK（1 skipped）。

- PyQCU torch MPI 分布式契约收尾（2026-12-27）：`pyqsw/qsw/torch_backend.py`
  删除重复 roll 实现并复用 `pyqsw.torch.tools._mpi_roll` 共享上下文；新增
  `_auto_roll_context`/`_auto_roll_method` 在无显式上下文且 MPI size>1 时按
  `PYQCU_PROCESS_GRID`/`give_grid_size()` 自动激活 halo 上下文并包装
  `HoppingTorch`/`OperatorTorch` 构造与 matvec；`LegacyMultigrid` 无活动上下文
  时用 MPI COMM_WORLD + `give_grid_size()`；`_distributed_reduction_comm_torch`
  多 rank 回退 MPI COMM_WORLD；`TorchBiCGStabDriver`/`TorchCGDriver` 改用 shared
  `torch_tools.norm_many/vdot/vdot_many/norm`；新增
  `test_torch_krylov_driver_collective_counts`。上游
  `test_torch_mpi_optimizations` 非 strict 6 项在本地 1/2/4 rank 全 PASS（strict
  N/A）；本地完整套件 103 tests OK（1 skipped）；SW Job12061329 selftest
  PASS（torch/qsw/overall PASS，EXIT_CODE=0）；详见
  `logs/v20261227183200.txt`。

- PyQCU torch MPI 分布式契约收尾（2026-12-27，`2cd5c1d`/`stab41`）：
  `torch_backend` 复用 shared `_mpi_roll` 上下文、自动 MPI halo 上下文包装
  Hopping/Operator、LegacyMultigrid MPI COMM_WORLD+give_grid_size、归约回退
  MPI COMM_WORLD、BiCGStab/CG driver 用 shared `norm_many`/`vdot`/`vdot_many`/
  `norm`；上游 torch MPI 测试本地 1/2/4 rank 非 strict 6 项全 PASS；本地
  103 tests OK（1 skipped）；SW Job12061329 selftest PASS（overall PASS/
  EXIT_CODE=0）；详见 `logs/v20261227183200.txt`。

- L32 laplace/MG v8 全 12 源生产复测（2026-12-27，`logs/v20261227185000.txt`）：
  Job12061561 重生成 48-rank Stout boxes（load8.274+stout10.459s、boxes16、
  unitarity2.890e-10）；Job12061617 Lanczos（400 it、λ=7.155126440142e-2、
  res8.950e-6、56.296s）；Job12061681 48 核组 MG_TOL=5e-9 fresh cache v8：
  12 源 its=[80×8,66×4]、conv全1、true_rel max5.289e-9 与基线逐项一致、
  48/48 st=0 finite，solve148.932s/prod179.981s（基线249.853/281.746s，
  -40.4%/-36.1%，1.677×/1.565×；对 mixed laplace 1.661×/1.512×）；L32 48
  核组 point/wall/laplace 全矩阵与 v8 复测闭合；boxes 已清理、保留 1.6MB
  eigen 资产；队列无活跃作业。

- 负结果（2026-12-27）：解除 `null_schur_solve_round_v8_c64` Gy=Gz=1 门禁
  在 L32 E=4 上无收益（L8 Gy/Gz 4-rank 数值通过；Job12062490 null15.064s
  vs 基线14.852s、prod_total181.671s vs179.981s +0.94%、true_rel略变），已
  恢复生产库 sha `a5a3c1a8…` 与原门禁，不纳入代码；详见
  `logs/v20261227191500.txt`。

- 2026-12-28 新任务书：活动任务书迁移至 `logs/v20261228.txt`（`logs/v20261227.txt`
  归档）；§4 未闭合项/缺口全部标记【必须全部完成】（本地参考工作流、native
  Legacy-MG levels>2/CA-GCR/Chebyshev/coarse_assets、非均匀 coarse fused/混合性能/
  L32 null、L48 全矩阵、真实 SWPyTorch L16 B1/B3/B5、einsum C 性能边界、私有模块
  与测试 harness、LDM KPI 审计）；§5 仅保留明确 N/A/弃用项。监控重新派发：
  会话级 100s Monitor `bg9s1n9iz` + 独立守护 `data/tmp/self_monitor_20261228.sh`
  （PID 43006，PPID 1，日志 `data/tmp/self_monitor_20261228.log`，输出
  `继续推进.任务书为[logs/20261228.txt]`）；旧 20261227 监控已按用户指令暂停。

- G7 收口（2026-12-27，`logs/v20261227233500.txt`）：补齐 PyQCU 非 strict 私有
  solver/dslash 模块路径 shim（`pyqsw/torch/{solver,dslash}/_*.py`，公共入口身份
  一致；`_laplacian_eigen_mpi` 真实域分解 Lanczos 单/2-rank 4^3 通过）；strict
  `_multigrid_core`/`_strict_galerkin` 可导入但 fail-closed（N/A）；LegacyMultigrid
  `tools.give_null_vecs`/`local_orthogonalize`/`dslash.operator` hook 契约修复并加
  本地测试；CLI `--version` 对齐上游 `pyqsw <version>`，collect/backend 增加显式
  N/A `kupl`/`cuda` 字段；新增非发行最小 fixture `pyqsw/testing/simple/`、DCU/NPU
  TileLang 入口与 `test_matmul`，适配上游 test_lime_slab/worker/failure/multigrid_api/
  cli_selftest/api_contract/mg_cache_reuse/tilelang 全部通过并显式记录 N/A skip；
  本地完整套件 107 tests OK（1 skipped）；队列下一项 G2。

- G2 原生 qsw Legacy-MG 扩展收口（2026-12-28，`logs/v20261228022300.txt`）：
  `cpp/qsw` 支持动态 transfer `e` 与通用多级上下文（levels 2..5 递归 V-cycle、通用
  coarse 33-point apply/BiCGStab、FGMRES/CA-GCR outer、MR/Chebyshev smoother、mode
  位含 CA-GCR block_dim bits24..31），新增 `applyMultigridBuildTransitionNullVectorsQsw`
  ABI；`mrhs` 支持全局/ranked/mapping `coarse_assets`、transition 形状/identity/
  manifest 校验与多 rank 全局切片；`_legacy_mg_cache` 增
  `legacy_mg_cache_shapes(..., transition=k)` 与 transition 身份校验；Torch backend
  修复 SWPyTorch 大 complex `torch.sum` bug（32768 精确/49152 ~1e40，实部 sum NaN，
  `vector_norm=0`）及无 LAPACK 下 chunked Faddeev inverse（`cann.sum_chunked`/
  `_safe_sum_flat`/inverse finite 校验）。证据：L8 Job12079537（levels=3
  fgmres/CA-GCR/Chebyshev/cache H5/map 全 finite，cache diff0；Torch cached L3 vs
  native diff9.130e-13 relnorm1.743e-15）；L16 Job12079909（L3 fgmres/CA-GCR/Cheb/
  cache 全 finite，CA-GCR diff7.731e-10/Cheb diff2.669e-8/cache diff0；本地 Torch
  uncached vs native maxdiff8.803e-9 relnorm4.217e-12，Torch CA-GCR vs native maxdiff
  8.191e-9 relnorm3.923e-12，Torch cached parity L16（原生 assets）vs native
  maxdiff1.472e-14 relnorm7.052e-18）；本地完整套件 111 tests OK（1 skipped）；生产库
  1,614,911 B sha `8ab0377d52cc40e46382c24ad95dcfbb9964c247b6c39448d0fa21e8286430a0`；
  队列下一项 G3。

- G3 收口（2026-12-28，`logs/v20261228100600.txt`）：G3.2 在
  `applyCloverWideMgFgmresBatchQsw` 实现 n_rhs 9..16 默认 tile=8 分块（n_rhs<=8
  直通；>16 tile=4，`PYQSW_MG_MRHS_TILE` 仍可覆盖），使 B=12 走 8+4 两个 v8/fused
  tile。SW A/B：L16 6-rank Job12090394/12090627 base4.019→cand3.162s（1.271×），
  L24 6-rank Job12092238/12092045 26.484→19.315s（1.371×，compare Job12092359
  maxdiff5.466942e-12 rel4.210767e-14），L32 48-rank grid(4,2,2,3) Job12093200/
  12093291 9.940→6.734s（1.476×，compare Job12093400 maxdiff2.469821e-11
  rel3.691782e-14）；its/conv/true_rel/finite 保持。G3.3 批量 c64 null 候选
  （`PYQSW_NULL_BATCH=1`）L16/L32 逐位 maxdiff0，但 L32 真实 LIME Job12091553
  null14.9144→14.9023s（-0.08%），E=8 Job12093488 13.93→16.25s 更慢（对比 E4
  9.2s），nv_iters=0 Job12091682 0.273s 表明内层 S matvec 主导；4-lane/其他
  setup 无收益，判定负结果并回退 G3.3/debug。最终源码仅含 G3.2 sha
  `9a6dd30ca5c191037d9648995276a4b682da7e6dea7cb9b4c165a87423e0a0b2`；远程库
  1,614,911 B sha `3eca94ab0c143c648b0359e20593f608e0504d5a8387be9609643aa1c6f9b47d`；
  本地完整套件 112 tests OK（2 skipped）。队列下一项 G5/G4。

- G5 收口（2026-12-28，`logs/v20261228115500.txt`）：真实 SWPyTorch 2-MPE
  L16 标准规模三项 PASS：B5 compact parity Job12095591（x/t 两分布式路径 8/8
  方法 maxdiff0/rel0/finite；x total236.2s/total t233.7s）、B1 LegacyMultigrid
  Job12099065（G2 原生全局 L16 parity assets 按 x-split 切片；construct59.1s、
  init0.04–0.23s、solve371.64s、it2、rel3.818823e-5 双 rank 一致、finite）、
  B3 build_stencil/mt L16 coarse8^4 256 probes Job12099543（MT_FAST27.56–27.70/
  MT_SLOW46.27–46.42/MT_BATCH20.03–20.14s，maxdiff0/Galerkin0/SHA751a9192…/双
  rank PASS）。附带修复 Torch `inverse()` 快速路径（整批 `torch.linalg.inv`/
  整批 Faddeev 有限优先，非有限才 chunk64），B5/B1 构建耗时恢复到可控配额；
  本地 112 tests OK（2 skipped）；C 库保持 G3.2 sha `3eca94ab…`；SW 队列空；
  剩余队列 G4 L48。

- G4 L48 全矩阵与文档/工作簿收口（2026-12-28，`logs/v20261228150100.txt`）：
  L48 12 源全矩阵 PASS——Legacy-MG 48CG（8 节点×6CG，grid(6,1,1,8)）point
  Job12100462 solve822.774s/per68.564s/prod986.213s、wall Job12106389
  solve789.627s/per65.802s/prod958.146s、laplace Job12107120 solve855.915s/
  per71.326s/prod1016.424s（its 67×12/64×8+65×4/76×8+62×4，max true_rel
  2.730e-9/3.972e-9/5.718e-9）；mixed BiCGStab 96CG（16 节点×6CG，
  grid(4,2,1,12)）point Job12104020 solve1061.472s/per88.456s/total1114.349s
  （max rel4.561e-9）、wall Job12105003 solve1053.733s/per87.811s/total
  1107.887s（4.989e-9）、laplace Job12105806 solve1128.003s/per94.000s/
  total1179.552s（4.968e-9）；全部 st=0/finite；L48 eigen Stout boxes
  Job12102790 + Lanczos Job12102908（λ0=6.665573843532e-02/res5.146e-6/
  400it/401mv/total167.383s）；192CG（32 节点）提交被用户配额拒绝
  （ret=-40 Exceed user avail resource quota）；48CG mixed Job12102982
  >27min bkill；单节点 6CG Job11959654 仅 setup 边界证据（direct_out188544B≤
  225024B）。LIME 完整 Chroma ProgramInfo/HMCTrj/MCControl XML/SHA-256/
  SciDAC 校验和通过 Job12105727/12106248 提取并写入
  `docs/PyQSW_final_measurements_20261228.xlsx`（16 表、9 图表、21 行运行 +
  G1/G2/G3/G5/G6/G8 证据 + stab88 外部参考 + LIME 完整记录）。Read the Docs
  英/中重写为 PyQCU 七页结构（删除 synchronization.md，实用完整脚本内联），
  `sphinx-build -W` 双语通过；版本同步 0.2.0→0.3.0；本地 112 tests OK
  （2 skipped）；生产库 sha3eca94ab… 不变。
- 0.3.0 最终发布（2026-12-28，`logs/v20261228151200.txt`）：release commit
  `ade47b173714d5ba0e85614331e0fb2580ce2cc0` + 附注 tag `stab49` 已推送
  origin/gitlab 且 GitHub 镜像 main=ade47b1；PyPI 0.3.0 上传成功（用户明确授权
  “Publish 0.3.0 to PyPI”），JSON sdist 1,598,254B sha
  `53a99e6bbd2d14f60265a5b3e93c2ab96d83ee264cd46ebbd3d04b7a4b4fb0b3`，干净
  安装 0.3.0 通过；RTD en build37002175/zh build37002176 success at ade47b1，
  中英文七页共 14 页 HTTP 200、synchronization 404；本地 112 tests OK
  （2 skipped）、Sphinx -W、form/data/diff、sdist/twine check 全通过；本收尾
  提交+附注标签 `stab50`（follow stab49）推送。

- sw-qsw Legacy-MG 扩展实测与新的 `default_mg` 预设（2026-12-28，
  `logs/v20261228192500.txt` / `logs/v20261228212000.txt`）：按用户更正，
  `best_mg` 指 pyqsw 在 SW 环境 tune 得到的 qsw-mg 自身 best_mg
  （E=4/dof(12,4)/block4^4/FGMRES+MR/mu_pre1/mu_post28/restart20/max_iter80/
  tol5e-9/coarse8/tol1e-16/nv3/nv_tol0.1/seed42/PYQSW_MG_FINE64=1）。18 个真实
  SW 原生 run = {default_mg,best_mg} × {L24,L32,L48} × {24CG,48CG,96CG}
  （default_mg 为 PyQCU 风格 E20/block4^4/mu_pre0/mu_post20/restart5/max_iter500
  基线；L24/L32 12 源 B8+4；L48 4 源 B4 临时折中，L48 24CG best B2+2 适配
  restart20 内存）；全部 rank st=0/conv=1/finite，总体 max true_rel2.799e-9
  （best 臂2.609e-9）。SW-tuned best_mg 在所有格点/CG 获胜：default/best solve
  L24 1.247–1.357×、L32 1.720–1.950×、L48 1.010/1.632/1.251×（24/48/96CG；
  L48 24CG prod1.306×）。已将通用 best_mg 参数组设为 `pyqsw.mrhs`/
  `pyqsw.qsw.mrhs`（qsw/torch）新 `default_mg` 预设：`dof=(12,4),
  mg_grid=(4,4,4,4), nv_tol=0.1, restart=20, coarse_max_iter=8,
  coarse_tol=1e-16, coarse_tol_factor=1e9, outer="fgmres", smoother="mr",
  mu_pre=1, mu_post=28, min_size=4`；工作簿 13_Extended_MG_Scaling 18 行更新；
  `pyqsw.tools.tune` 命名/schema 修复为 `pyqsw.tune.v1`/`pyqsw.solver.*.csv`/
  `pyqsw-tune.json`/`pyqsw_version`；`mrhs.tune_solver` 改用 SW 编码、前置
  `fgmres-mu28-pre1`（12 臂）、多 rank MPI-MAX/集体验收/rank0 缓存；
  `_mpi_compat` SW fallback Allreduce 死锁修复；本地 115 tests OK（2 skipped），
  tune 契约 31 passed；远程库/源码未改 sha `3eca94ab…`/`9a6dd30c…`。

- 0.4.0 发布（2026-12-28，`logs/v20261228195500.txt`）：曾以 PyQCU 风格
  default_mg 作为默认预设发布；该默认预设已被 0.4.1 修正（见
  `logs/v20261228212500.txt`），0.4.0 保留为历史发布记录。

- 0.4.1 发布验证（2026-12-28，`logs/v20261228212500.txt`）：修正默认预设为
  SW-tuned best_mg，扩展重测与 tune 修复同步；release commit
  `c9334c6e74f398715a16731f44efc28c3c6be5bf` + 附注 tag `stab58` 推送
  origin/gitlab，GitHub 镜像 main=c9334c6 HTTP 200；PyPI 0.4.1 上传成功
  （auto-mode 经 AskUserQuestion 用户明确选择 “Publish 0.4.1 to PyPI
  (Recommended)”），sdist 1,600,224 B sha256
  `7d3d385d0ae135bc567eaf540a55146dac6c2cabf91e60a00da226ee20ef2707`、
  228 members、twine check PASSED，PyPI JSON size/sha 一致；干净安装 0.4.1
  与签名/默认预设/tune 命名验证通过；RTD en build 37009305 / zh build 37009306
  finished success at c9334c6，中英文七页共 14 页 HTTP 200、标题 0.4.1、
  synchronization 404；本地 115 tests OK（2 skipped）、Sphinx -W 双语、
  form/data/diff/large-file 全通过；收尾日志及状态同步提交另打附注标签
  `stab59`（follow stab58）推送。


- 实测工作簿去歧义与补全对比/图组/图注（2026-12-28，`logs/v20261228222000.txt`）：
  按用户反馈“xlsx中不应出现类似上述的歧义!而且与pyqcu-stab88的对比中qsw的
  实测数据不全[例如CG组],性能展示图中图注信息太少[各种详细的配置信息]且图组
  不全[例如CG组,与pyqcu-stab88的对比组]”重建工作簿（262,971 B，sha256
  `132c39cc980b4043bfdc4d43c8cd105e03c2cd25da54f92762ca5b59325cb1fc`，
  19 表 44 图）：全簿批次统一规范 B8+4/B4/B2+2/B12 (tile=8)，10_Baseline
  保留 PyQCU raw batch 并新增 reference_batch_semantics，无裸歧义变体；
  10_Baseline_stab88 扩为完整 54 行（qcu/quda × default_mg/best_mg/mixed ×
  L24/L32/L48 × point/wall/laplace-eigen），10b_Comparison_vs_stab88 扩为
  72 行（全部 36 当前 QSW 行 × qcu/quda，含 our_cg/our_role/our_batch 与
  aligned-only ratio，全标 NOT config-matched），新增 10d_QSW_Coverage（27
  家族 measured/missing CG 显式缺口），修复 10c 第 6 列重复并补全 old
  default_mg；图表 29→44（Production 9 + CG group 15 含 6 speedup +
  PyQCU-stab88 对比 9 含所有当前 QSW CG 组 vs qcu/quda + evidence 11），
  每图标题含臂配置/批/源数/网格，新增 14_Chart_Annotations 44 行详细图注/
  配置/数据引用目录与 01_Dashboard 可见配置图例；0 bad refs；docs/README/
  AGENTS/skills/任务书同步；代码/0.4.1/C 库源码不变；提交+附注标签 stab61
  （commit `46ecc89fe2ab80f445a8babad08f357f67c2dfb4`，tag 对象
  `9e6048325038f8fc6bbb5fdaa2aead7151e019d6`，follow stab60）推送
  origin/gitlab，远端 main/tag 一致、GitHub 镜像 main=46ecc89、RTD en build
  37010655 / zh build 37010656 finished at 46ecc89；push 验证日志/状态同步
  提交+附注标签 stab62（follow stab61）推送。


- 修正 stab61/stab62 附注标签消息格式（2026-12-28，`logs/v20261228223700.txt`）：
  按用户反馈将两标签消息修正为规范格式 `follow <prev>, 1. ...; 2. ...; 3. ...;
  [claude code].`（去掉 tag 名前缀并补 `[claude code].`）。经用户明确授权
  （AskUserQuestion）force-with-lease 更新 origin/gitlab；stab61 新 tag 对象
  `9e6048325038f8fc6bbb5fdaa2aead7151e019d6`（commit 46ecc89…），stab62 新 tag
  对象 `6405af4d314afa72a5899d8e6256b9adb307438d`（commit 5ab50f9…）；远端
  peeled commit、工作簿 sha256 132c39cc…、代码/0.4.1/C 库不变；同步
  AGENTS/logs/AGENTS/任务书/pyqsw.qsw AGENTS/SKILL 的 tag 对象散列；本地
  115 tests OK（2 skipped）、form/data/diff/large-file 审计通过；sync 提交+
  附注标签 stab63（follow stab62）推送。
