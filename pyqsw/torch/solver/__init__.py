"""Torch backend solver compatibility exports.

The private modules mirror upstream ``pyqcu.torch.solver`` layout
(``_bistabcg``, ``_ca_gcr``, ``_cacg``, ``_gmres``, ``_krylov_drivers``,
``_lanczos``, ``_mr``, ``_multishift_cg``, ``_mixed_bistabcg``, ``_mixed_mg``,
``_two_stage``, ...), while the numerical implementations are the Sunway
Torch reference routines in :mod:`pyqsw.qsw.torch_backend`.
"""
from ...qsw import torch_backend as _tb
from ...qsw.torch_backend import (
    block_bicgstab_torch as block_bicgstab,
    LegacyMultigrid as LegacyMultigrid,
)
from ._bistabcg import (
    bistabcg as bistabcg,
    bistabcg_history as bistabcg_history,
)
from ._cacg import cacg as cacg
from ._ca_gcr import ca_gcr as ca_gcr
from ._gmres import fgmres as fgmres
from ._krylov_drivers import (
    TorchBiCGStabDriver as TorchBiCGStabDriver,
    TorchCGDriver as TorchCGDriver,
)
from ._lanczos import tr_lanczos as tr_lanczos
from ._laplacian_eigen import laplacian_eigenpairs as laplacian_eigenpairs
from ._legacy_batch import (
    solve_batch_sources as _internal_solve_batch_sources,
    solve_batch_tensors as _internal_solve_batch_tensors,
)
from ._mixed_bistabcg import mixed_bistabcg as mixed_bistabcg
from ._mixed_mg import (
    LegacyCyclePreconditioner as LegacyCyclePreconditioner,
    MixedPrecisionVCycle as MixedPrecisionVCycle,
)
from ._mr import mr as mr
from ._multishift_cg import (
    multishift_cg as multishift_cg,
    multishift_cg_true_residuals as multishift_cg_true_residuals,
)
from ._two_stage import solve_two_stage as solve_two_stage
from ._block_krylov import block_bicgstab as block_bicgstab


__all__ = [
    "bistabcg", "bistabcg_history", "fgmres", "mr", "cacg",
    "multishift_cg", "multishift_cg_true_residuals", "tr_lanczos",
    "ca_gcr", "block_bicgstab", "mixed_bistabcg", "laplacian_eigenpairs",
    "solve_two_stage", "LegacyCyclePreconditioner", "MixedPrecisionVCycle",
    "TorchBiCGStabDriver", "TorchCGDriver", "LegacyMultigrid",
]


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
__all__ += ["Checkerboard", "CompactParityLayout", "CompactParityOperator",
            "ParitySchurOperator", "QcuStrictAssetBinding", "StrictCoarseOperator",
            "StrictMatPCOperator", "StrictTransfer", "StrictMultigrid",
            "MultiGpuMultigrid", "verify_multi_gpu_mg"]


def __getattr__(name):
    if name == "MultiGpuMultigrid":
        return _DeprecatedStrict
    if name == "verify_multi_gpu_mg":
        def _v(*a, **k):
            raise NotImplementedError("CUDA multi-GPU is N/A on SW backend")
        return _v
    raise AttributeError(f"module 'pyqsw.torch.solver' has no attribute {name!r}")
