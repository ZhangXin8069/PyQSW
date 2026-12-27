"""Wilson hopping and dslash kernels for the Torch backend.

Compatibility module for upstream ``pyqcu.torch.dslash._wilson``.  The
Sunway Torch reference implementation lives in
:mod:`pyqsw.qsw.torch_backend`; this module keeps the private helper names
(``normalize_boundary_phase``, ``apply_wrap_sign``, ``wrap_slice_is_global``,
``_kappa_over_u0``, ``_compact_parity_wilson`` and ``_gamma_tensors``) and the
public Wilson entry points importable at the upstream private path.
"""
from __future__ import annotations

from ...qsw import torch_backend as _tb

_GAMMA_TENSORS: dict[tuple[str, str], tuple] = {}
force_use_npu = False
tools_Eexyzt_exyzt2Exyzt = False


def _norm_ward(ward):
    try:
        w = int(ward) % 4
    except Exception:
        w = 0
    return w


def _gamma_tensors(device, dtype):
    """Return ``(I, gamma_dev)`` cached per device/dtype."""
    key = (str(device), str(dtype))
    cached = _GAMMA_TENSORS.get(key)
    if cached is not None:
        return cached
    torch = _tb.torch
    identity = torch.eye(4, dtype=dtype, device=device)
    gamma = _tb._gamma(device, dtype)
    gamma_dev = {
        "x": gamma[0], "y": gamma[1], "z": gamma[2], "t": gamma[3],
        "t_p": gamma[3],
    }
    value = (identity, gamma_dev)
    _GAMMA_TENSORS[key] = value
    return value


def normalize_boundary_phase(boundary_phase, t_boundary=None) -> tuple:
    return _tb.normalize_boundary_phase_torch(boundary_phase, t_boundary)


def apply_wrap_sign(field, axis: int, *, at_start: bool):
    """Multiply the global-boundary slice of ``axis`` by ``-1``."""
    index = 0 if at_start else -1
    selector = [slice(None)] * field.ndim
    selector[axis] = index
    result = field.clone()
    result[tuple(selector)] = -result[tuple(selector)]
    return result


def wrap_slice_is_global(ward: int, *, at_start: bool) -> bool:
    return _tb.wrap_slice_is_global_torch(ward, at_start=at_start)


def _kappa_over_u0(kappa, u_0) -> float:
    if kappa is None or u_0 is None:
        return 1.0
    return float(kappa) / float(u_0)


def give_wilson(src, U, kappa=0.1, u_0=1.0, with_I=True,
                verbose=False, boundary_phase=None, t_boundary=None):
    return _tb.give_wilson_torch(src, U, kappa=kappa, u_0=u_0,
                                 with_I=with_I, verbose=verbose,
                                 boundary_phase=boundary_phase,
                                 t_boundary=t_boundary)


def _compact_parity_wilson(src, U_eo, kappa, u_0, target: int, phase):
    """Full-lattice fallback for eo/oe with a non-trivial boundary phase."""
    torch = _tb.torch
    compact_src = torch.zeros(
        (2, *src.shape), dtype=src.dtype, device=src.device)
    compact_src[1 - target] = src
    full_src = _tb.poooxyzt2oooxyzt_torch(compact_src)
    full_gauge = _tb.poooxyzt2oooxyzt_torch(U_eo)
    full_out = give_wilson(
        full_src, full_gauge, kappa=kappa, u_0=u_0, with_I=False,
        boundary_phase=phase)
    compact_out = _tb.oooxyzt2poooxyzt_torch(full_out)
    return compact_out[target].contiguous()


def give_wilson_eo(src_o, U_eo, kappa=0.1, u_0=1.0,
                   verbose=False, boundary_phase=None, t_boundary=None):
    return _tb.give_wilson_eo_torch(src_o, U_eo, kappa=kappa, u_0=u_0,
                                    verbose=verbose,
                                    boundary_phase=boundary_phase,
                                    t_boundary=t_boundary)


def give_wilson_oe(src_e, U_eo, kappa=0.1, u_0=1.0,
                   verbose=False, boundary_phase=None, t_boundary=None):
    return _tb.give_wilson_oe_torch(src_e, U_eo, kappa=kappa, u_0=u_0,
                                    verbose=verbose,
                                    boundary_phase=boundary_phase,
                                    t_boundary=t_boundary)


def give_hopping_plus(ward, U, kappa=0.1, u_0=1.0,
                      verbose=False, boundary_phase=None, t_boundary=None):
    return _tb.give_hopping_plus_torch(
        _norm_ward(ward), U, kappa=kappa, u_0=u_0, verbose=verbose,
        boundary_phase=boundary_phase, t_boundary=t_boundary)


def give_hopping_minus(ward, U, U_head=None, kappa=0.1, u_0=1.0,
                       verbose=False, boundary_phase=None, t_boundary=None):
    return _tb.give_hopping_minus_torch(
        _norm_ward(ward), U, U_head=U_head, kappa=kappa, u_0=u_0,
        verbose=verbose, boundary_phase=boundary_phase,
        t_boundary=t_boundary)


def give_wilson_plus(ward, src, hopping, src_tail=None, parity=None,
                     verbose=False):
    return _tb.give_wilson_plus_torch(
        _norm_ward(ward), src, hopping, src_tail=src_tail, parity=parity,
        verbose=verbose)


def give_wilson_minus(ward, src, hopping, src_head=None, parity=None,
                      verbose=False):
    return _tb.give_wilson_minus_torch(
        _norm_ward(ward), src, hopping, src_head=src_head, parity=parity,
        verbose=verbose)


__all__ = [
    "give_wilson",
    "give_wilson_eo",
    "give_wilson_oe",
    "give_hopping_plus",
    "give_wilson_plus",
    "give_hopping_minus",
    "give_wilson_minus",
    "normalize_boundary_phase",
    "apply_wrap_sign",
    "wrap_slice_is_global",
]
