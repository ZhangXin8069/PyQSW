"""Torch backend solver compatibility exports."""
from ...qsw import torch_backend as _tb
from ...qsw.torch_backend import (
    bistabcg_torch as bistabcg,
    bistabcg_history_torch as bistabcg_history,
    fgmres_torch as fgmres,
    mr_torch as mr,
    cacg_torch as cacg,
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
            "StrictMatPCOperator","StrictTransfer","StrictMultigrid"]


def __getattr__(name):
    if name == "MultiGpuMultigrid":
        return _DeprecatedStrict
    if name == "verify_multi_gpu_mg":
        def _v(*a,**k):
            raise NotImplementedError("CUDA multi-GPU is N/A on SW backend")
        return _v
    raise AttributeError(f"module 'pyqsw.torch.solver' has no attribute {name!r}")
