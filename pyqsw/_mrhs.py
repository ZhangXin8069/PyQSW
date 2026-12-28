"""Top-level PyQCU-compatible mrhs facade (default backend torch like upstream).

SW production calls should pass ``backend='qsw'`` for native kernels.  The
default Legacy-MG preset (``default_mg``) is shared with ``pyqsw.qsw.mrhs``
for both ``qsw`` and ``torch`` backends and follows the SW-tuned qsw-mg
``best_mg`` configuration: ``levels=2``, ``dof=(12, 4)`` (E=4, e=12),
``mg_grid=(4, 4, 4, 4)``, ``outer="fgmres"``, ``smoother="mr"``,
``mu_pre=1``, ``mu_post=28``, ``nv_iters=3``, ``nv_tol=0.1``, ``restart=20``,
``coarse_max_iter=8``, ``coarse_tol=1e-16``, ``coarse_tol_factor=1e9`` and
``min_size=4``.
"""
from __future__ import annotations
from typing import Any, Sequence
from .qsw.mrhs import MRHS as _BaseMRHS, dirac_mrhs as _base_dirac_mrhs


class mrhs(_BaseMRHS):
    def give(
            self,
            local_fermion_out_list_in_SCxyzt: Any = None,
            local_gauge_in_CCDxyzt: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            mrhs_verbose: Any = False,
            *,
            local_fermion_in_list_in_SCxyzt: Any = None,
            mrhs_batch: int = 4,
            backend: str = "torch",
            mass: float | None = 0.05,
            csw: float = 1.0,
            kappa: float | None = None,
            atol: float | None = 1.0e-6,
            acceptance_atol: float | None = None,
            max_iter: int = 1000,
            solver: str | None = None,
            levels: int | None = None,
            dof: Sequence[int] | int = (12, 4),
            mg_grid: Sequence[int] = (4, 4, 4, 4),
            nv_iters: int = 3,
            nv_tol: float = 1.0e-1,
            restart: int = 20,
            coarse_max_iter: int = 8,
            coarse_tol: float = 1.0e-16,
            coarse_tol_factor: float = 1.0e9,
            min_size: int = 4,
            outer: str = "fgmres",
            smoother: str = "mr",
            mu_pre: int | None = 1,
            mu_post: int | None = 28,
            ca_gcr_block_dim: int = 4,
            support_parity: bool = False,
            mixed_precision: bool = False,
            boundary_phase: Sequence[int] | None = None,
            t_boundary: int | None = None,
            seed: int = 42,
            u_0: Any = 1.0,
            coarse_assets: Any = None,
            coarse_cache: Any = None,
            dtype: Any = None,
            device: Any = None,
            **extra: Any):
        return super().give(
            local_fermion_out_list_in_SCxyzt=local_fermion_out_list_in_SCxyzt,
            local_fermion_in_list_in_SCxyzt=local_fermion_in_list_in_SCxyzt,
            local_gauge_in_CCDxyzt=local_gauge_in_CCDxyzt,
            whole_lat_size=whole_lat_size, grid_size=grid_size,
            qcu_verbose=qcu_verbose, mrhs_verbose=mrhs_verbose,
            mrhs_batch=mrhs_batch, backend=backend, mass=mass, csw=csw,
            kappa=kappa, atol=atol, acceptance_atol=acceptance_atol,
            max_iter=max_iter, solver=solver, levels=levels, dof=dof,
            mg_grid=mg_grid, nv_iters=nv_iters, nv_tol=nv_tol,
            restart=restart, coarse_max_iter=coarse_max_iter,
            coarse_tol=coarse_tol, coarse_tol_factor=coarse_tol_factor,
            min_size=min_size, outer=outer, smoother=smoother,
            mu_pre=mu_pre, mu_post=mu_post,
            ca_gcr_block_dim=ca_gcr_block_dim,
            support_parity=support_parity,
            mixed_precision=mixed_precision,
            boundary_phase=boundary_phase, t_boundary=t_boundary,
            seed=seed, u_0=u_0, coarse_assets=coarse_assets,
            coarse_cache=coarse_cache, dtype=dtype, device=device, **extra)

    def tune_solver(self, source: Any, *, repeat: int = 1,
                    budget: float = 600.0, cache: Any = None,
                    use_cache: bool = True, log: Any = None):
        return super().tune_solver(
            source, repeat=repeat, budget=budget, cache=cache,
            use_cache=use_cache, log=log)


MRHS = mrhs
dirac_mrhs = mrhs
__all__ = ["MRHS", "mrhs", "dirac_mrhs"]
