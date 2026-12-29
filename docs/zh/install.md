# 安装与排错

## 环境要求

- Python 3.9 或更高版本。
- SW 原生后端需要 Linux 神威 `sw64` 计算节点；Torch/NumPy 参考路径也可在
  x86_64/aarch64（含本地开发主机）运行。
- `numpy>=1.20`（运行时依赖）；`torch`、`h5py`、`mpi4py` 用于 Torch 参考、
  LIME/HDF5 读写与 MPI 路径。
- SW 原生构建工具链：`swgcc`/`swg++`（SWCC/SWCXX 7.1），`cpp/qsw` 需要
  `QSW_MPI_ROOT`（默认 `/usr/sw/mpi/mpi_current`）下 SW-MPI 头文件；
  `cpp/einsum` 仅需 `swgcc`/`swg++`。sdist 随包携带 C 源码与 `make.sh`，原生
  `.so` 在目标环境构建。

```bash
pip install pyqsw
```

PyQSW 以源码包发行。`pip install` 安装 Python 包，不构建 SW64 `.so`；无原生
库时纯 Python/NumPy 路径与 Torch 参考仍可用。macOS 仅支持 Torch/NumPy
参考路径。

## 构建 SW 原生库

在神威 SW64 登录/计算节点（源码检出或解包的 sdist）：

```bash
git clone https://github.com/ZhangXin8069/PyQSW.git
cd PyQSW

bash cpp/qsw/make.sh       # -> cpp/qsw/libpyqsw_qsw.so
bash cpp/einsum/make.sh    # -> cpp/einsum/libpyqswdeinsum_sw.so

export PYQSW_QSW_LIB="$PWD/cpp/qsw/libpyqsw_qsw.so"
export PYQSW_EINSUM_SW_LIB="$PWD/cpp/einsum/libpyqswdeinsum_sw.so"
```

`qsw` 桥还会查找 ``<package>/qsw/libpyqsw_qsw.so`` 与源码树
`cpp/qsw/libpyqsw_qsw.so`；`einsum` 桥默认查找
`cpp/einsum/libpyqswdeinsum_sw.so`。`make.sh` 分别编译 host 与 SW64 从核
翻译单元，并以 `swgcc -mdynamic -shared` 链接。从核 LDM 池按硬件最大运行安全
容量 `QSW_LDM_POOL_BYTES=225024 B` 编译（256 KiB 硬件 LDM 扣除工具链/静态
头部；静态 LDM `251656 B`），禁止将默认值缩回旧 96 KiB 子集；任何 LDM 改动
后必须用 `ldmreport` 检查目标文件。

## SWPyTorch 运行环境与多 rank 作业

计算节点作业内必须重新 source SWPython/SWPyTorch 环境并导出包路径（不要依赖
交互 screen shell 跨作业继承的环境）：

```bash
source /home/export/online1/share/swpytorch1.13/setenv-swpython
source /home/export/online1/share/swpytorch1.13/setenv-swpytorch
export PYTHONPATH=/path/to/pyqsw_sw:$PYTHONPATH
export SWDNN=OFF
export SWT_BLACKLIST=<swt-blacklist-path>
```

原生多 rank 作业通过 `bsub` MPE 任务启动，一个进程对应一个 rank（例如
`-N 4 -np 6` 为 4 个 6CG 节点、共 24 rank）：

```bash
bsub -q q_sw_expr -shared -akernel -N 4 -np 6 -cgsp 64 -share_size 8192 \
  -o run.log python3 my_production_script.py
```

设置 `grid_size` 满足 `prod(grid_size) == MPI size`，本地尺寸为
`whole_lat_size // grid_size`。在 `sw_64` 上，`pyqsw._mpi_compat` 默认使用
纯 Python/共享文件 MPI fallback，避免 SWPyTorch 在 `torch` 之后导入
`mpi4py` 发生崩溃；设置 `PYQSW_USE_MPI4PY=1` 可强制启用真实 `mpi4py`。比较
测量前记录 Job ID、节点/核组分配、墙钟时间以及调度器配额拒绝记录。

## 验证

```bash
pyqsw                          # 命令行：版本与后端摘要
python -m pyqsw --json         # 机器可读后端报告
python -m pyqsw --selftest     # Torch/QSW 小规模真实残差自检
python -m pyqsw --selftest --lattice 4 4 4 8
pyqsw --version
python -m pyqsw.test --list --json
python -m pyqsw.test --quick --json
```

`--selftest` 将缺失原生库报告为 `SKIP`，不视为安装失败；Torch 参考层仍运行
并输出 `PASS`。自检使用独立重算残差，不代表性能结论。`--lattice` 必须给出
四个偶数整数（>=4），裸 `--lattice` 会被拒绝。随发行包交付的正式测试端口
`python -m pyqsw.test`（`pyqsw/test/`）在安装后运行标准库 runner 的快速检查，
与仅源码 checkout 可用的 `pyqsw/testing/` 套件分离。

```python
import json
import subprocess
import sys

report = json.loads(subprocess.run(
    [sys.executable, "-m", "pyqsw", "--json"],
    check=True, capture_output=True, text=True).stdout)
assert report["package"] == "pyqsw"
assert report["version"] == "0.4.1"
print("diagnostics OK", report["version"],
      {k: v.get("available") for k, v in report["backends"].items()})
```

## 运行时变量

- `PYQSW_QSW_LIB`：SW 原生 `libpyqsw_qsw.so` 路径（覆盖包内/源码树默认查找）。
- `PYQSW_EINSUM_SW_LIB`：SW 原生 `libpyqswdeinsum_sw.so` 路径。
- `QSW_LDM_POOL_BYTES`：从核 LDM 池编译默认值 `225024 B`；硬件 LDM 256 KiB，
  这是最大运行安全池，禁止默认缩回 96 KiB。
- `PYQSW_MG_FINE64=1`：c128 细层/c64 粗层 Legacy-MG 混合层级（`levels=2`）
  并启用 c64 细层平滑镜像；`mixed_precision=True` 在 `solver="bicgstab",
  levels=1` 时选择 c128/c64 混合精度 Clover BiCGStab，在 `levels=2` 时也启用
  混合 Legacy-MG 路径。
- `PYQSW_MRHS_TILE` / `PYQSW_MG_MRHS_TILE`：覆盖多右端批量 tile（默认按内核：
  standalone `mrhs` 8，Legacy-MG 4/8 分块；G3.2 对 `n_rhs <= 16` 采用
  `tile=8`，更大 batch 采用 `tile=4`）。
- `PYQSW_MG_CACHE_VERIFY_FILE_SHA=1`：加载 HDF5 coarse-asset 缓存时校验证书/文件
  SHA-256 身份。
- `PYQSW_USE_MPI4PY=1`：在 `sw_64` 上显式选择真实 `mpi4py`，替代纯 Python/
  共享文件 fallback。
- `OMP_NUM_THREADS`：控制 Torch CPU 参考的 host OpenMP 线程；在神威节点避免
  超出可用核组超订。
- 生产运行不得关闭 MG 预条件门；有效 MG 运行应在 `last_report` 中满足
  `preconditioner_gate_events == 0` 且 `preconditioner_gate_disabled == False`。

## 常见故障

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `python -m pyqsw --json` 中 `qsw.available=false` | `libpyqsw_qsw.so` 未构建或不在查找路径 | 在 SW64 上执行 `bash cpp/qsw/make.sh`，或设置 `PYQSW_QSW_LIB` |
| `einsum.available=false` | `libpyqswdeinsum_sw.so` 缺失 | 执行 `bash cpp/einsum/make.sh` 或设置 `PYQSW_EINSUM_SW_LIB`；NumPy 回落仍可用 |
| `pyqsw --selftest` 显示 `qsw: SKIP`、`torch: PASS` | 当前主机无 SW 原生库 | 非神威主机的正常现象；在存在原生库的 SW 计算节点运行 |
| `qsw native library unavailable ...` | 选择 `backend="qsw"` 但无法加载原生库 | 构建库、设置 `PYQSW_QSW_LIB`，或使用 `backend="torch"` 做参考检查 |
| `... requires complex128 gauge/fermion inputs` | 原生 qsw Legacy-MG 输入为 complex64 | 将规范场/源/输出转为 `complex128`（混合模式内部派生 c64） |
| `... requires CPU tensors` | 原生 qsw 后端收到非 CPU 张量 | 使用 CPU 张量；SW 原生不接受 CUDA/DCU/NPU 设备 |
| `... requires even local lattice extents` | 奇偶布局本地尺寸为奇数 | `gauss_gauge`、`stout_smear`、`matvec`、`laplace_*`、`mrhs` 使用偶数本地尺寸 |
| `grid_size ... contains N ranks but MPI communicator has M ranks` | `prod(grid_size) != MPI size` | 修正 `grid_size` 或 MPE rank 数 |
| `whole_lat_size ... is not divisible by grid_size` | 进程网格不能整除格点 | 选择可整除 `[X,Y,Z,T]` 的网格；L48 生产网格如 `(6,1,1,8)`/`(4,2,1,12)` |
| `job submit failed ... Exceed user avail resource quota`（bsub） | 请求节点数超过用户配额（如 192CG/32 节点） | 在配额内提交（如 48CG/96CG）；记录拒绝原因，不循环重试 |
| `sw_64` 上 `torch` 后导入 `mpi4py` 报 `ImportError`/SIGSEGV | SWPyTorch 原生扩展冲突 | 使用默认 `_mpi_compat` fallback；仅在确认需要且验证通过时设置 `PYQSW_USE_MPI4PY=1` |
| 计算作业报 `ModuleNotFoundError: torch` | 作业内未 source SWPyTorch 环境 | 在作业脚本内 source `setenv-swpython` 与 `setenv-swpytorch`，导出 `PYTHONPATH`/`SWDNN=OFF`/`SWT_BLACKLIST` |
| `coarse_assets ... does not match` | 缓存身份、形状或精度不匹配 | 用同一格点/block/精度重建缓存或使用 in-run assets；校验 SHA-256 身份 |
| 残差高于验收门 | 口径/精度不对或未收敛 | 检查 `last_report`（`converged`、`relative_residual`），用 `pyqsw.matvec` 重算；c64 下限 `max(atol, 2048*eps32) ≈ 2.4414e-4` |
| `Sphinx` 警告被视为错误 | 文档引用断开或 MyST 语法错误 | 用 `sphinx-build -W docs/en docs/en/_build/html`（及 `docs/zh`）构建检查 |
| 构建时报 `No space left on device` | `/tmp` 空间小 | 构建前将 `TMPDIR` 指向更大磁盘 |

其他已知边界：一个进程对应一个 MPI rank；奇偶布局要求本地各向长度为偶数；
范数请使用根辅助函数或张量范数；原生 SW 后端在目标机器构建，基准测试须记录
库路径与 SHA-256；对外发布 PyPI/Read the Docs 必须获得用户明确授权。
