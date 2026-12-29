# Core Features

The production body of PyQSW is the native `qsw` (Sunway SW64 slave-core
LDM/DMA and SW-MPI) implementation behind the root shortcuts. The `torch`
backend is the portable reference and same-environment comparison baseline. All examples use rank-local tensors and the uniform
`give -> init -> run -> end` lifecycle. Every complete script starts with a
preset block (`backend`, `device`, `dtype`, `lat_size`, `grid_size`, `seed`,
`sigma`, `stout_*`, operator/solver options, ...); every gauge is generated
with `pyqsw.gauss_gauge` (or imported from LIME/HDF5) and always passes
through `pyqsw.stout_smear` before it is used as `gauge`.

## `pyqsw.mrhs` — production solver

`pyqsw.mrhs` (alias `pyqsw.dirac_mrhs`) solves Clover Dirac systems on a
4D lattice. Required inputs:

- `local_fermion_out_list_in_SCxyzt`, `local_fermion_in_list_in_SCxyzt`:
  non-empty lists of rank-local `[4,3,x,y,z,t]` tensors (complex64 or
  complex128, matching the backend device);
- `local_gauge_in_CCDxyzt`: rank-local gauge `[3,3,4,x,y,z,t]` (use the
  `pyqsw.stout_smear` output);
- `whole_lat_size`, `grid_size`: global extent and MPI process grid.

Key production options:

| Option | Meaning |
|---|---|
| `backend` | `"qsw"` (alias `"sw"`/`"qcu"`; SW native production) or `"torch"` (portable reference) |
| `solver` / `levels` | `"multigrid"` with `levels=2` real Legacy-MG; `"bicgstab"` with `levels=1` standalone Clover BiCGStab |
| `mass` / `kappa`, `csw`, `u_0` | Dirac operator parameters (`kappa = 1/(2 mass + 8)` when `kappa` is omitted) |
| `boundary_phase` or `t_boundary` | four-direction ±1 phases or temporal boundary sign |
| `atol`, `acceptance_atol`, `max_iter` | solver target and independent acceptance gate |
| `mrhs_batch` | list length divisor; `>1` opens one shared setup per group and enables native fused multi-RHS when supported |
| `dof`, `mg_grid`, `min_size`, `nv_iters`, `nv_tol`, `seed` | Legacy-MG null space and hierarchy geometry |
| `outer`, `smoother`, `mu_pre`, `mu_post`, `restart`, `coarse_max_iter`, `coarse_tol`, `coarse_tol_factor` | outer Krylov and smoothing/coarse controls |
| `mixed_precision` | standalone c128/c64 mixed BiCGStab when `levels=1` |

Production MG configurations:

- **new default_mg preset (both `qsw` and `torch` backends)**: when `solver` /
  `levels` are left at their defaults, `pyqsw.mrhs` now uses the SW-tuned
  qsw-mg `best_mg` configuration: `levels=2, dof=(12, 4)` (E=4, e=12),
  `mg_grid=(4, 4, 4, 4), outer="fgmres", smoother="mr", mu_pre=1, mu_post=28,
  nv_iters=3, nv_tol=0.1, restart=20, coarse_max_iter=8, coarse_tol=1e-16,
  coarse_tol_factor=1e9, min_size=4` (SW production runs additionally use
  `tol=5e-9`, `max_iter=80`, `PYQSW_MG_FINE64=1`; see the extended
  `default_mg` / `best_mg` × `24CG/48CG/96CG` measurements in the workbook);
- explicit Legacy-MG overrides: e.g. `solver="multigrid", levels=2,
  dof=(12, 4), mg_grid=(4, 4, 4, 4), outer="fgmres", smoother="mr",
  mu_pre=1, mu_post=28, restart=20, coarse_max_iter=8,
  coarse_tol=1e-16`;
- mixed coarse hierarchy: set `mixed_precision=True` or `PYQSW_MG_FINE64=1`
  for c128-fine/c64-coarse Legacy-MG (`levels=2`) with the c64 fine smoother
  mirror; `PYQSW_MG_MRHS_TILE`/`PYQSW_MRHS_TILE` override batch tiling;
- shared-setup multi-RHS: pass `mrhs_batch=B` and `B` rank-local source/output
  pairs; `last_report` records `native_multi_rhs_kernel`,
  `fused_multi_rhs_kernel`, `native_multi_rhs_scope`, per-source `iterations`,
  `relative_residual` and `converged`;
- multi-rank: run one process per MPI rank with
  `prod(grid_size) == MPI size` (on SW launch the MPE tasks with `bsub`, for
  example `-N 4 -np 6` for four 6CG nodes); native qsw supports fused
  multi-RHS on multi-rank grids, and the Torch reference supports multi-rank
  MPI for parity/compatibility checks.

The Quick Start page contains the complete single-source production script.
Below is a complete shared-setup multi-RHS script (`mrhs_batch=2`) that also
generates its gauge with `pyqsw.gauss_gauge` and smears it with
`pyqsw.stout_smear`:

```python
# docs-skip: requires native SW libpyqsw_qsw.so (Sunway SW64 compute node)
import math

import torch
import pyqsw
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "qsw"               # "qsw" (SW native) or "torch" (reference)
device = "cpu"                # qsw/torch use CPU tensors
dtype = "complex128"          # native qsw Legacy-MG requires complex128
lat_size = (4, 4, 4, 8)       # production L32 example: (32, 32, 32, 64)
grid_size = (1, 1, 1, 1)      # e.g. (1, 1, 1, 4) with 4 MPI ranks
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
source_site = (0, 0, 0, 0)
source_spin_colors = ((0, 0), (1, 1))   # two point sources, shared setup
mrhs_batch = 2
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
solver = "multigrid"          # "multigrid" (levels=2) or "bicgstab" (levels=1)
levels = 2 if solver == "multigrid" else 1
# default_mg preset (production): dof=(12,4), mg_grid=(4,4,4,4),
# outer="fgmres", smoother="mr", mu_pre=1, mu_post=28, restart=20,
# coarse_max_iter=8, coarse_tol=1e-16, coarse_tol_factor=1e9;
# this tiny 4x4x4x8 demo keeps the same MG preset for portability.
dof = (12, 4)
mg_grid = (4, 4, 4, 4)
outer = "fgmres"
smoother = "mr"
mu_pre = 1
mu_post = 28
restart = 20
coarse_max_iter = 8
coarse_tol_factor = 1e9
atol = 1e-5
acceptance_atol = 1e-4
max_iter = 500

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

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

sources = []
for spin, color in source_spin_colors:
    whole = pyqsw.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        lat_size, source_site, spin=spin, color=color, dtype=dtype)
    local = pyqsw.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
        whole, whole_lat_size=lat_size, grid_size=grid_size, comm=comm)
    sources.append(
        torch.as_tensor(local, device=device_obj).to(torch_dtype).contiguous())
outputs = [torch.zeros_like(source) for source in sources]

problem = pyqsw.mrhs().give(
    local_fermion_out_list_in_SCxyzt=outputs,
    local_fermion_in_list_in_SCxyzt=sources,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    mrhs_batch=mrhs_batch, backend=backend,
    solver=solver, levels=levels, dof=dof, mg_grid=mg_grid,
    outer=outer, smoother=smoother, mu_pre=mu_pre, mu_post=mu_post,
    restart=restart, coarse_max_iter=coarse_max_iter,
    coarse_tol_factor=coarse_tol_factor,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    atol=atol, max_iter=max_iter, seed=seed,
    dtype=dtype, device=device)
problem.init()
problem.run()
report = dict(problem.last_report)
problem.end()
assert len(report["sources"]) == len(sources)
for row in report["sources"]:
    if backend != "torch":
        assert row["converged"] is True, row
    if solver == "multigrid" and row.get("preconditioner_gate_events") is not None:
        assert row["preconditioner_gate_events"] == 0, row

images = [torch.zeros_like(output) for output in outputs]
operator = pyqsw.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=outputs,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=mrhs_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
for index, source in enumerate(sources):
    num = comm.allreduce(float(((images[index] - source).abs() ** 2).sum().item()))
    den = comm.allreduce(float((source.abs() ** 2).sum().item()))
    relative = math.sqrt(num / max(den, 1e-300))
    assert relative <= acceptance_atol, (index, relative)
print(backend, "sources=", len(sources),
      "iterations=", [row["iterations"] for row in report["sources"]])
```

`pyqsw.mrhs` never uses a hidden MG cache in production: level-2 assets are
built in-run unless explicitly passed via `coarse_assets`/`coarse_cache`.
Check `report["sources"][i]["converged"]` and recompute the true residual with
`pyqsw.matvec` before publishing a solution; the script above performs both
checks for every source.

## Gauge preparation: `pyqsw.gauss_gauge` and `pyqsw.stout_smear`

`pyqsw.gauss_gauge` (alias `pyqsw.GaussGauge`) generates deterministic
Gaussian SU(3) gauge fields through the same four-stage lifecycle. Output
tensors are canonical rank-local `[3,3,4,x,y,z,t]`; `gauss_gauge_batch` divides
the output list length, field `i` uses `seed + i`, and `sigma` sets the
Lie-algebra Gaussian width. Backends are `"torch"` and `"qsw"`
(aliases `"sw"`/`"qcu"`). Native `qsw` internally uses the parity-compressed
layout and restores the canonical full layout before returning; it requires
even local lattice extents. The same seed gives the same field per backend,
while the native qsw and Torch reference implementations use different
RNG/rounding paths; always validate and use one backend consistently per
production workflow.

`pyqsw.stout_smear` smears a list of rank-local `[3,3,4,x,y,z,t]` gauge
fields with `nstep`, `rho`, `dir_ignore` (4 = four-dimensional, 0..3 = ignore
one direction) and `staple_convention` (`"quda"` default or `"legacy"`).
`stout_smear_batch` divides the list length. The smeared tensor is the actual
`gauge` passed to all other facades. Complete two-field generation and
smearing recipe:

```python
# docs-skip: requires native SW libpyqsw_qsw.so (Sunway SW64 compute node)
import math

import torch
import pyqsw
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "qsw"               # "qsw" (SW native) or "torch" (reference)
device = "cpu"                # qsw/torch use CPU tensors
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]
grid_size = (1, 1, 1, 1)      # must satisfy prod(grid_size) == MPI size
n_fields = 2                  # number of gauge fields generated and smeared
seed = 42
sigma = 0.12
gauss_gauge_batch = 2
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
stout_smear_batch = 2

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
assert n_fields % gauss_gauge_batch == 0 and n_fields % stout_smear_batch == 0
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
gauge_shape = (3, 3, 4, *local_shape)

raw = [torch.zeros(gauge_shape, dtype=torch_dtype, device=device_obj)
       for _ in range(n_fields)]
generator = pyqsw.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=gauss_gauge_batch, backend=backend,
    seed=seed, sigma=sigma, dtype=dtype, device=device)
generator.init()
generator.run()
gauss_report = dict(generator.last_report)
generator.end()
assert gauss_report["operator"] == "gauss_gauge"
assert gauss_report["source_count"] == n_fields
assert all(bool(torch.isfinite(field.real).all()) and
           bool(torch.isfinite(field.imag).all()) for field in raw)

smeared = [torch.zeros_like(field) for field in raw]
smear = pyqsw.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=stout_smear_batch, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear_report = dict(smear.last_report)
smear.end()
gauge = smeared[0]
assert smear_report["operator"] == "stout_smear"
assert all(bool(torch.isfinite(field.real).all()) and
           bool(torch.isfinite(field.imag).all()) for field in smeared)
print(backend, "fields=", n_fields,
      "gauss_seconds=", gauss_report["seconds"],
      "stout_seconds=", smear_report["seconds"])
```

## `pyqsw.matvec` — full Wilson-Clover dslash

`pyqsw.matvec` applies the complete Clover Dirac operator
`(I + T) - (kappa / u_0) D` to a list of rank-local `[4,3,x,y,z,t]` fields.
Use `backend="qsw"` on CPU tensors on SW compute nodes or `backend="torch"`
for the portable reference and tests; `matvec_batch` divides the list length. `mass`/`kappa`, `csw`, `u_0`,
`boundary_phase`/`t_boundary`, `whole_lat_size` and `grid_size` define the
operator identity:

```python
# docs-skip: requires native SW libpyqsw_qsw.so (Sunway SW64 compute node)
import math

import torch
import pyqsw
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "qsw"               # "qsw" (SW native) or "torch" (reference)
device = "cpu"                # qsw/torch use CPU tensors
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)
grid_size = (1, 1, 1, 1)
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
matvec_batch = 1

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

# Generate the gauge with gauss_gauge, then smear it with stout_smear.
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

# A rank-local fermion field [4, 3, x, y, z, t].
gen = torch.Generator().manual_seed(seed + 100)
field = (torch.randn((4, 3, *local_shape), dtype=torch.float32, generator=gen)
         + 1j * torch.randn((4, 3, *local_shape), dtype=torch.float32, generator=gen))
field = field.to(dtype=torch_dtype, device=device_obj).contiguous()
images = [torch.zeros_like(field)]

operator = pyqsw.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=[field],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=matvec_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
assert bool(torch.isfinite(images[0]).all())
assert float(torch.abs(images[0]).max()) > 0.0
print(backend, "matvec maxabs=", float(torch.abs(images[0]).max()))
```

## `pyqsw.laplace_matvec` — 3D covariant Laplacian

`pyqsw.laplace_matvec` applies the 3D gauge-covariant Laplacian to rank-local
`[3,x,y,z]` color fields with spatial gauge `[3,3,3,x,y,z]`.
`whole_lat_size` is 3D (or 4D with `grid_size[3] == 1`). The same
`boundary_phase`/`t_boundary` convention applies (four boundary entries are
accepted; the spatial three are used):

```python
# docs-skip: requires native SW libpyqsw_qsw.so (Sunway SW64 compute node)
import math

import torch
import pyqsw
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "qsw"               # "qsw" (SW native) or "torch" (reference)
device = "cpu"                # qsw/torch use CPU tensors
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]; T must be 1 on the grid
grid_size = (1, 1, 1, 1)      # grid_size[3] must be 1 for the 3D Laplacian
local_t = 0                   # local time slice used for the spatial gauge
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)  # four boundary phases; spatial three used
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

# Extract the local 3D spatial gauge [3, 3, 3, x, y, z] at local_t.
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
assert float(torch.abs(lap_out[0]).max()) > 0.0
print(backend, "laplace maxabs=", float(torch.abs(lap_out[0]).max()))
```

## `pyqsw.laplace_eigen` — Laplacian eigenpairs

`pyqsw.laplace_eigen` computes the lowest (or configured spectrum)
eigenpairs of the same 3D covariant Laplacian. Outputs are preallocated
rank-local `[n_conv,3,x,y,z]` (or `[3,x,y,z]`) tensors in
`local_laplace_eigen_out_list_in_ECxyz`; optional initial vectors go in
`local_laplace_eigen_in_list_in_Cxyz`. Controls include `n_conv`, `ncv`,
`tol`, `atol`, `spectrum`, `max_iter`, `deflation_shift`, `seed` and
`boundary_phase`. `last_report` contains per-batch eigenvalues, true residuals
and `converged`. `ncv` is the Lanczos subspace depth (and caps the number of
steps); tiny lattices with c64 need a relaxed tolerance (`tol` above follows
`dtype`) and larger lattices need a larger `ncv`:

```python
# docs-skip: requires native SW libpyqsw_qsw.so (Sunway SW64 compute node)
import math

import torch
import pyqsw
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "qsw"               # "qsw" (SW native) or "torch" (reference)
device = "cpu"                # qsw/torch use CPU tensors
dtype = "complex128"          # complex128 for tight tol; complex64 needs tol ~1e-4
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]; T must be 1 on the grid
grid_size = (1, 1, 1, 1)      # grid_size[3] must be 1 for the 3D Laplacian
local_t = 0                   # local time slice used for the spatial gauge
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)
n_conv = 2                    # eigenpairs per batch
ncv = 64                      # Lanczos subspace depth; too small may not converge
tol = 1e-8 if dtype == "complex128" else 1e-4
atol = tol
spectrum = "lowest"
max_iter = 300
laplace_eigen_batch = 1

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

gauge3 = pyqsw.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
    gauge, local_t)
gauge3 = torch.as_tensor(gauge3, device=device_obj).to(torch_dtype).contiguous()

eigen_out = [torch.zeros((n_conv, 3, *local3),
                         dtype=torch_dtype, device=device_obj)]
eigen = pyqsw.laplace_eigen().give(
    local_laplace_eigen_out_list_in_ECxyz=eigen_out,
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=grid_size,
    laplace_eigen_batch=laplace_eigen_batch, backend=backend,
    n_conv=n_conv, ncv=ncv, tol=tol, atol=atol,
    spectrum=spectrum, max_iter=max_iter, seed=seed,
    boundary_phase=boundary_phase, dtype=dtype, device=device)
eigen.init()
eigen.run()
report = dict(eigen.last_report)
eigen.end()
assert report["converged"] is True, report
assert bool(torch.isfinite(eigen_out[0]).all())
print(backend, "eigenvalues=", report["results"][0]["evals"])
```

## Production topology and mixed precision

- **One process, one MPI rank.** Distributed runs use MPI with
  `prod(grid_size) == MPI size`; on Sunway nodes there are six core groups
  (6CG) per node, so full utilization uses MPE task counts that are multiples
  of six (for example 48CG = 8 nodes x 6 ranks, 96CG = 16 nodes x 6 ranks).
- **qsw** runs on SW64 compute nodes through the C/SW64 slave-core LDM/DMA
  library `cpp/qsw/libpyqsw_qsw.so` and SW-MPI; each process owns its local
  block `whole_lat_size // grid_size`. The slave LDM uses the default maximum
  runtime-safe pool `QSW_LDM_POOL_BYTES=225024 B` (256 KiB hardware LDM minus
  toolchain/static headroom; do not shrink it to 96 KiB). Avoid oversubscribing
  ranks beyond the available core groups per node.
- **torch-qsw** runs through PyTorch (`pyqsw.qsw.torch_backend` and
  `pyqsw.torch`) on CPU as the portable reference and same-environment
  comparison baseline; it is not the production target for large lattices.
- **Mixed precision** is opt-in: `mixed_precision=True` with
  `solver="bicgstab", levels=1` selects standalone c128/c64 mixed BiCGStab;
  `PYQSW_MG_FINE64=1` (or `mixed_precision=True` for `solver="multigrid"`)
  selects the c128-fine/c64-coarse Legacy-MG hierarchy with c64 fine smoother
  mirror (`levels=2`). Native qsw supports fused multi-RHS paths on multi-rank
  mixed/fine64 MG.
- **Fail closed:** wrong dtype/device, odd local extents for parity layouts
  (including `gauss_gauge` and all native operators), `*_batch` not dividing
  the list, or `prod(grid_size) != MPI size` raise instead of silently falling
  back to another precision or device. Native qsw Legacy-MG requires
  complex128 gauge/fermion inputs; c64 residual floor is
  `max(atol, 2048*eps32) -> 2.4414e-4`.
