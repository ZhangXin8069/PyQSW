"""Torch reference backend for parity-compressed Wilson hopping.

Used as the ``torch-qsw`` baseline in the same SWPyTorch environment.  The
operator is mathematically identical to ``cpp/qsw``; only the execution engine
differs (torch eager ops vs the SW slave-core kernel).

On Sunway SWPyTorch 1.13 the default SWTensor slave operators can hang for
small host tensors.  Run torch baselines with ``SWDNN=OFF`` and the documented
full ``SWT_BLACKLIST`` (see ``skills/pyqsw-env-switp``) to execute these eager
ops on the host cores; importing torch takes tens of seconds on compute nodes.
"""
from __future__ import annotations

import torch

GAMMA = None


def _gamma(device=None, dtype=torch.complex64):
    global GAMMA
    if GAMMA is None:
        g = torch.zeros((4, 4, 4), dtype=torch.complex128)
        g[0] = torch.tensor([[0, 0, 0, 1j], [0, 0, 1j, 0],
                             [0, -1j, 0, 0], [-1j, 0, 0, 0]],
                            dtype=torch.complex128)
        g[1] = torch.tensor([[0, 0, 0, -1], [0, 0, 1, 0],
                             [0, 1, 0, 0], [-1, 0, 0, 0]],
                            dtype=torch.complex128)
        g[2] = torch.tensor([[0, 0, 1j, 0], [0, 0, 0, -1j],
                             [-1j, 0, 0, 0], [0, 1j, 0, 0]],
                            dtype=torch.complex128)
        g[3] = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 1],
                             [1, 0, 0, 0], [0, 1, 0, 0]],
                            dtype=torch.complex128)
        GAMMA = g
    return GAMMA.to(device=device, dtype=dtype)


def _full_indices(X, Y, Z, T, parity, device=None):
    ht = T // 2
    xs = torch.arange(X, device=device, dtype=torch.long)[:, None, None, None]
    ys = torch.arange(Y, device=device, dtype=torch.long)[None, :, None, None]
    zs = torch.arange(Z, device=device, dtype=torch.long)[None, None, :, None]
    t2 = torch.arange(ht, device=device, dtype=torch.long)[None, None, None, :]
    tf = 2 * t2 + (((xs + ys + zs) & 1) ^ int(parity))
    return (((xs * Y + ys) * Z + zs) * T + tf)


def compact_gauge_to_full(gauge_eo: torch.Tensor) -> torch.Tensor:
    if gauge_eo.ndim != 8 or gauge_eo.shape[0] != 2:
        raise ValueError(f"expected [2,3,3,4,X,Y,Z,T/2], got {tuple(gauge_eo.shape)}")
    _, c0, c1, d, X, Y, Z, ht = gauge_eo.shape
    full = torch.zeros((c0, c1, d, X, Y, Z, ht * 2),
                       dtype=gauge_eo.dtype, device=gauge_eo.device)
    full_flat = full.reshape(c0, c1, d, -1)
    for p in (0, 1):
        idx = _full_indices(X, Y, Z, ht * 2, p, gauge_eo.device).reshape(-1)
        full_flat[..., idx] = gauge_eo[p].reshape(c0, c1, d, -1)
    return full


def compact_fermion_to_full(field: torch.Tensor, parity: int) -> torch.Tensor:
    if field.ndim != 6 or field.shape[0] != 4 or field.shape[1] != 3:
        raise ValueError(f"expected [4,3,X,Y,Z,T/2], got {tuple(field.shape)}")
    spin, color, X, Y, Z, ht = field.shape
    full = torch.zeros((spin, color, X, Y, Z, ht * 2),
                       dtype=field.dtype, device=field.device)
    idx = _full_indices(X, Y, Z, ht * 2, parity, field.device).reshape(-1)
    full.reshape(spin, color, -1)[..., idx] = field.reshape(spin, color, -1)
    return full


def full_fermion_to_compact(full: torch.Tensor, parity: int) -> torch.Tensor:
    spin, color, X, Y, Z, T = full.shape
    ht = T // 2
    idx = _full_indices(X, Y, Z, T, parity, full.device).reshape(-1)
    compact = torch.empty((spin, color, X, Y, Z, ht),
                          dtype=full.dtype, device=full.device)
    compact.reshape(spin, color, -1)[:] = full.reshape(spin, color, -1)[..., idx]
    return compact


def wilson_hopping_full(src: torch.Tensor, gauge_full: torch.Tensor,
                        phase=(1, 1, 1, 1)) -> torch.Tensor:
    dtype = torch.promote_types(src.dtype, gauge_full.dtype)
    src = src.to(dtype)
    gauge = gauge_full.to(dtype)
    out = torch.zeros_like(src)
    u_dag = torch.conj(gauge.transpose(0, 1))
    eye = torch.eye(4, dtype=dtype, device=src.device)
    gamma = _gamma(src.device, dtype)
    for d in range(4):
        ward = -4 + d
        u_mu = gauge[:, :, d, ...]
        u_dag_mu = u_dag[:, :, d, ...]
        i_minus = eye - gamma[d]
        i_plus = eye + gamma[d]
        if phase[d] < 0:
            u_mu = u_mu.clone()
            sel = [slice(None)] * u_mu.ndim
            sel[ward] = -1
            u_mu[tuple(sel)] = -u_mu[tuple(sel)]
        src_plus = torch.roll(src, shifts=-1, dims=ward)
        trans = torch.einsum("rc...,sc...->sr...", u_mu, src_plus)
        term1 = torch.einsum("Ss,sr...->Sr...", i_minus, trans)

        u_dag_minus = torch.roll(u_dag_mu, shifts=1, dims=ward)
        if phase[d] < 0:
            u_dag_minus = u_dag_minus.clone()
            sel = [slice(None)] * u_dag_minus.ndim
            sel[ward] = 0
            u_dag_minus[tuple(sel)] = -u_dag_minus[tuple(sel)]
        src_minus = torch.roll(src, shifts=1, dims=ward)
        trans2 = torch.einsum("rc...,sc...->sr...", u_dag_minus, src_minus)
        term2 = torch.einsum("Ss,sr...->Sr...", i_plus, trans2)
        out = out + term1 + term2
    return out


def qcu_wilson_dslash_torch(field_compact: torch.Tensor, gauge_eo: torch.Tensor,
                            parity: int, boundary_phase=(1, 1, 1, 1)) -> torch.Tensor:
    target = int(parity)
    if target not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    source = 1 - target
    src_full = compact_fermion_to_full(field_compact, source)
    gauge_full = compact_gauge_to_full(gauge_eo)
    hop_full = wilson_hopping_full(src_full, gauge_full, boundary_phase)
    return full_fermion_to_compact(hop_full, target)
