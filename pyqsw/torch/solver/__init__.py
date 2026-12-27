"""Torch backend solver compatibility exports.

The Krylov entry points keep the upstream positional-call signatures (default
``verbose=True``) and delegate to the Sunway Torch reference implementations in
``pyqsw.qsw.torch_backend``.
"""
from ...qsw import torch_backend as _tb
from ...qsw.torch_backend import (
    multishift_cg_torch as multishift_cg,
    multishift_cg_true_residuals_torch as multishift_cg_true_residuals,
    tr_lanczos_torch as tr_lanczos,
    ca_gcr_torch as ca_gcr,
    block_bicgstab_torch as block_bicgstab,
    mixed_bistabcg_torch as mixed_bistabcg,
    laplacian_eigenpairs_torch as laplacian_eigenpairs,
    solve_two_stage_torch as solve_two_stage,
    LegacyCyclePreconditioner_torch as LegacyCyclePreconditioner,
    MixedPrecisionVCycle_torch as MixedPrecisionVCycle,
    TorchBiCGStabDriver as TorchBiCGStabDriver,
    TorchCGDriver as TorchCGDriver,
    LegacyMultigrid as LegacyMultigrid,
)
from ._block_krylov import block_bicgstab as block_bicgstab


def bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False,
             verbose=True, history=None):
    return _tb.bistabcg_torch(
        b, matvec, tol=tol, max_iter=max_iter, x0=x0, if_rtol=if_rtol,
        verbose=verbose, history=history)


def bistabcg_history(b, matvec, tol=1e-6, max_iter=2000, if_rtol=False):
    return _tb.bistabcg_history_torch(
        b, matvec, tol=tol, max_iter=max_iter, if_rtol=if_rtol)


def fgmres(b, matvec, tol=1e-6, max_iter=1000, restart=30, x0=None,
           precond=None, if_rtol=False, verbose=True, history=None,
           stats=None):
    return _tb.fgmres_torch(
        b, matvec, tol=tol, max_iter=max_iter, restart=restart, x0=x0,
        precond=precond, if_rtol=if_rtol, verbose=verbose, history=history,
        stats=stats)


def mr(b, matvec, tol=1e-6, max_iter=1000, x0=None, matvec_dag=None,
       omega=1.0, if_rtol=False, verbose=True, history=None):
    return _tb.mr_torch(
        b, matvec, tol=tol, max_iter=max_iter, x0=x0,
        matvec_dag=matvec_dag, omega=omega, if_rtol=if_rtol,
        verbose=verbose, history=history)


def cacg(b, matvec, tol=1e-6, max_iter=1000, x0=None, n_krylov=8,
         if_rtol=False, verbose=True, history=None):
    return _tb.cacg_torch(
        b, matvec, tol=tol, max_iter=max_iter, x0=x0, n_krylov=n_krylov,
        if_rtol=if_rtol, verbose=verbose, history=history)


__all__=["bistabcg","bistabcg_history","fgmres","mr","cacg",
         "multishift_cg","multishift_cg_true_residuals","tr_lanczos",
         "ca_gcr","block_bicgstab","mixed_bistabcg","laplacian_eigenpairs",
         "solve_two_stage","LegacyCyclePreconditioner","MixedPrecisionVCycle",
         "TorchBiCGStabDriver","TorchCGDriver","LegacyMultigrid"]

class _DeprecatedStrict:
    """Strict-MG is deprecated/N/A in pyqsw (kept as explicit fail-closed name)."""
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "strict-MG/strict Galerkin path is deprecated and N/A in pyqsw")
    @classmethod
    def __class_getitem__(cls, item):
        return cls

Checkerboard = _DeprecatedStrict
CompactParityLayout = _DeprecatedStrict
CompactParityOperator = _DeprecatedStrict
ParitySchurOperator = _DeprecatedStrict
QcuStrictAssetBinding = _DeprecatedStrict
StrictCoarseOperator = _DeprecatedStrict
StrictMatPCOperator = _DeprecatedStrict
StrictTransfer = _DeprecatedStrict
StrictMultigrid = _DeprecatedStrict
__all__ += ["Checkerboard","CompactParityLayout","CompactParityOperator",
            "ParitySchurOperator","QcuStrictAssetBinding","StrictCoarseOperator",
            "StrictMatPCOperator","StrictTransfer","StrictMultigrid",
            "MultiGpuMultigrid","verify_multi_gpu_mg"]


def __getattr__(name):
    if name == "MultiGpuMultigrid":
        return _DeprecatedStrict
    if name == "verify_multi_gpu_mg":
        def _v(*a,**k):
            raise NotImplementedError("CUDA multi-GPU is N/A on SW backend")
        return _v
    raise AttributeError(f"module 'pyqsw.torch.solver' has no attribute {name!r}")
