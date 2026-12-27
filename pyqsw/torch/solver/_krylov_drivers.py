"""Compatibility module for upstream ``pyqcu.torch.solver._krylov_drivers``."""
from __future__ import annotations

from ...qsw import torch_backend as _tb
from ...api import BackendCapabilities, ResidualScope, SolverControl

TorchBiCGStabDriver = _tb.TorchBiCGStabDriver
TorchCGDriver = _tb.TorchCGDriver

_bicgstab = _tb._driver_bicgstab_torch
_cg = _tb._driver_cg_torch
_initial_guess = _tb._driver_initial_guess_torch
_true_residual = _tb._driver_true_residual_torch
_monitor_due = _tb._driver_monitor_due_torch
_breakdown = _tb._driver_breakdown_torch
_driver_capabilities = _tb._driver_capabilities_torch


def _field_norm(value) -> float:
    from ...torch import tools as torch_tools

    return float(torch_tools.norm(value))


def _norm_from_squared(value) -> float:
    return float(_tb.torch.sqrt(_tb.torch.abs(value)).item())


def _near_zero(value) -> bool:
    return abs(value) <= 1e-30


def _require_operator(operator) -> None:
    if not callable(getattr(operator, "apply", None)):
        raise TypeError("operator must provide apply()")


def _require_scope_match(operator, control: SolverControl) -> None:
    scope = getattr(operator, "residual_scope", None)
    if scope is not None and control.residual_scope is not scope:
        raise ValueError(
            "control.residual_scope must match operator.residual_scope")


__all__ = ["TorchBiCGStabDriver", "TorchCGDriver"]
