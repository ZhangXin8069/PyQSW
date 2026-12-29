# 辅助功能

## 根生产辅助函数

PyQSW 将生产数据与布局辅助函数直接导出在 `pyqsw` 根上（`pyqsw.get_*` /
`pyqsw.save_*`，87 个 lazy root 快捷名）。它们与六个根门面配套，无需导入原生
绑定：

| 类别 | 代表根辅助函数 |
|---|---|
| 规范场生成与涂抹（根门面） | `pyqsw.gauss_gauge`、`pyqsw.stout_smear` |
| rank 网格与本地/全局切分 | `get_rank_coord_in_xyzt_from_rank`、`get_rank_from_grid_coord_in_xyzt`、`get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size`、`get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT`、`get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt`、`get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT` |
| LIME / HDF5 / NPY / 奇偶布局读写 | `get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC`、`save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT`、`get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT`、`get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT`、`save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT`、`get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt` |
| 源、窗口与本征矢量 | `get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color`、`get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color`、`get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype`、`get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t`、`get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t`、`get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz` |
| 自旋基、动量、γ 矩阵与相位 | `get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V`、`get_momentum_modes_in_pxyz_from_Q2`、`get_momentum_phase_in_zyx_from_pxyz_and_lat_size`、`get_gamma_matrix_in_SS_from_gamma_index`、`get_boundary_phase_word_from_boundary_phase` |
| 收缩与 propagator | `get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt`、`get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN`、`save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN`、`get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt`、`save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT` |
| 范数、误差与摘要 | `get_norm2_in_SCXYZT_from_fermion_in_SCXYZT`、`get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT`、`get_sha256_from_file` |

示例：规范 HDF5/LIME/NPY 往返读写。完整脚本开头预设参数，先用
`pyqsw.gauss_gauge` 生成规范场并经过 `pyqsw.stout_smear` 涂抹后再保存/使用；
当 `backend="torch"` 时可在无原生库的 CPU 上运行：

```python
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import pyqsw
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "torch"             # "torch" is enough for I/O; "qsw" also works
device = "cpu"
dtype = "complex128"          # "complex128" or "complex64"
lat_size = (4, 4, 4, 8)
grid_size = (1, 1, 1, 1)
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
csw = 1.160920226
reference_mass = -0.277

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
np_dtype = np.complex64 if dtype in ("complex64", "c64") else np.complex128
device_obj = torch.device(device)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

# Generate gauge with gauss_gauge and smear it before using/saving it.
raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqsw.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqsw.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0].detach().cpu().numpy()
source = pyqsw.get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
    lat_size, seed + 1, dtype=np_dtype)

with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    pyqsw.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
        gauge, directory / "gauge.h5")
    pyqsw.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        gauge, directory / "gauge.lime", csw=csw,
        reference_mass=reference_mass)
    pyqsw.save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT(
        source, directory / "source.h5")
    pyqsw.save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT(
        source, directory / "source.npy")
    gauge_h5 = pyqsw.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "gauge.h5")
    gauge_lime = pyqsw.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "gauge.lime")
    source_h5 = pyqsw.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        directory / "source.h5")
    source_npy = pyqsw.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
        directory / "source.npy")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert np.array_equal(source_h5, source)
    assert np.array_equal(source_npy, source)
print("I/O round-trip OK", gauge.shape, source.shape)
```

对于由 LIME 或 HDF5 导入的生产规范场，先通过根 `get_*` 辅助函数读取，再经过
`pyqsw.stout_smear` 后方可作为 `gauge` 使用；“快速开始”脚本给出了完整的
`gauge_source="lime"/"hdf5"` 路径。

## 可移植辅助功能检查

同一根门面（`pyqsw.gauss_gauge`、`pyqsw.stout_smear`、
`pyqsw.laplace_matvec`）也可在无原生库时用 CPU 参考后端验证。下面完整脚本
使用按 rank 切分的本地张量与开头集中预设：

```python
import math

import torch
import pyqsw
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "torch"             # portable reference; use "qsw" on SW for production
device = "cpu"
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # T must be 1 on the grid for the 3D Laplacian
grid_size = (1, 1, 1, 1)
local_t = 0
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)
matvec_batch = 1

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
assert grid_size[3] == 1
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
lat3 = tuple(lat_size[:3])
local3 = tuple(local_shape[:3])

# Generate the gauge with gauss_gauge and smear it with stout_smear.
raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqsw.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqsw.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0]
assert bool(torch.isfinite(gauge.real).all()) and bool(torch.isfinite(gauge.imag).all())

gauge3 = pyqsw.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
    gauge, local_t)
gauge3 = torch.as_tensor(gauge3, device=device_obj).to(torch_dtype).contiguous()
gen = torch.Generator().manual_seed(seed + 100)
color_field = (torch.randn((3, *local3), dtype=torch.float32, generator=gen)
               + 1j * torch.randn((3, *local3), dtype=torch.float32, generator=gen))
color_field = color_field.to(dtype=torch_dtype, device=device_obj).contiguous()
lap_out = [torch.zeros_like(color_field)]
lap = pyqsw.laplace_matvec().give(
    local_fermion_out_list_in_Cxyz=lap_out,
    local_fermion_in_list_in_Cxyz=[color_field],
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=grid_size,
    matvec_batch=matvec_batch, backend=backend,
    boundary_phase=boundary_phase, dtype=dtype, device=device)
lap.init()
lap.run()
lap.end()
assert bool(torch.isfinite(lap_out[0]).all())
print("portable laplace_matvec maxabs =", float(torch.abs(lap_out[0]).max()))
```

## 诊断命令

以下运维命令检查已安装包并运行内置自检；它们不代表性能结论：

```bash
python -m pyqsw --json                 # package path, version, native status
python -m pyqsw --selftest             # small solve per available backend
python -m pyqsw --selftest --lattice 4 4 4 8   # explicit even >=4 lattice
pyqsw --version
```

缺失原生库报告为 `SKIP`，Torch 参考层仍须运行并达到 `PASS`；自检残差为
独立重算，不使用求解器递推残差。

## 自动调优（`pyqsw.tools.tune` 与 `mrhs.tune_solver`）

`pyqsw.tools.tune` 提供后端无关的 `TuneKey`、`TuneCache`、`search`、
预算/超时/剪枝控制及 CLI（`python -m pyqsw.tools.tune --list/--show/--clear`）。
缓存 JSON schema 为 `pyqsw.tune.v1`；与 JSON 同目录的 profile/record 边车为
`pyqsw.solver.profile.csv` 与 `pyqsw.solver.record.csv`；默认缓存路径为
`$PYQCU_ROOT/data/tune/pyqsw-tune.json`（否则 `~/.cache/pyqsw/tune.json`）。
环境变量保持 PyQCU 兼容名 `PYQCU_TUNE`、`PYQCU_TUNE_CACHE`、
`PYQCU_TUNE_BUDGET_MS`、`PYQCU_TUNE_TIMEOUT_S`。

在已初始化的原生 `qsw` Legacy-MG `pyqsw.mrhs` 上调用
`m.tune_solver(source, repeat=1, budget=600.0, cache=None,
use_cache=True, log=None)` 会扫描 12 个 outer/mu 候选（第一臂
`fgmres-mu28-pre1` 为 SW tune 得到的 qsw-mg 生产 `best_mg` 预设，其后为
上游 11 臂）。候选编码使用 SW Legacy-MG mode word；计时在各 rank 间以
MPI-MAX 汇总，验收 fail-closed 且集体一致，rank 0 写缓存，获胜配置会应用
到后续求解。返回 payload 包含 `best_label`、`best_config`、`best_seconds`、
逐候选 samples 与 `cache_path`。

`pyqsw.tools.solver_tune` 为移植的生产规划/运行 CLI（`--backend
cuda|kupl|torch`、`--dry-run`、`--dump-candidates` 等），复用同一调优缓存与
边车。

## Torch 回退

所有根门面保留 `backend="torch"`，用于纯 CPU、无原生库、参考对照与兼容性
检查。它不是大格点的生产目标；生产运行在神威计算节点使用原生
`backend="qsw"`。PyQSW 中 N/A 的宿主接口（strict-MG、CUDA/KUPL、DCU/NPU）
按 fail-closed 拒绝或在 `python -m pyqsw --json` 中显式报告 `N/A`。

## 单 rank einsum 移植

`pyqsw.einsum` 是单 rank `pyqcd.einsum` 移植（`contract`、`contract_path`、
`contract_expression`、`PathInfo`、`shared_intermediates`、`paths`、
`backends`、`helpers`、`parser`）。在神威计算节点由 ctypes 桥加载
`cpp/einsum/libpyqswdeinsum_sw.so`（可用 `PYQSW_EINSUM_SW_LIB` 覆盖）；无
原生库时回落 NumPy 执行。原生后端使用 C++ greedy 规划器与从核 LDM/DMA
分块收缩内核：

```python
import pyqsw.einsum as qe
import numpy as np

a = np.ones((8, 8), dtype=np.complex128)
b = np.ones((8, 8), dtype=np.complex128)
out = qe.contract("ij,jk->ik", a, b)
assert out.shape == (8, 8)
assert np.allclose(out, 8.0)
print(out.shape, qe.__name__)
```
