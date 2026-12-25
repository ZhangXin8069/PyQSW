"""NumPy reference for single-rank parity-compressed Wilson hopping.

This module mirrors the mathematics of ``cpp/qsw``'s Wilson dslash kernel and
is used for local tests and as a small-size correctness oracle.  The canonical
layouts match PyQCU/cuda-qcu: gauge ``[2,3,3,4,X,Y,Z,T/2]``, compact fermion
``[4,3,X,Y,Z,T/2]``, with t = 2*t2 + (((x+y+z)&1) ^ parity).
"""
from __future__ import annotations

import numpy as np

from . import define

# Dirac gamma matrices in the PyQCU basis, indexed x,y,z,t.
GAMMA = np.zeros((4, 4, 4), dtype=np.complex128)
GAMMA[0] = np.array([[0, 0, 0, 1j], [0, 0, 1j, 0],
                     [0, -1j, 0, 0], [-1j, 0, 0, 0]], dtype=np.complex128)
GAMMA[1] = np.array([[0, 0, 0, -1], [0, 0, 1, 0],
                     [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.complex128)
GAMMA[2] = np.array([[0, 0, 1j, 0], [0, 0, 0, -1j],
                     [-1j, 0, 0, 0], [0, 1j, 0, 0]], dtype=np.complex128)
GAMMA[3] = np.array([[0, 0, 1, 0], [0, 0, 0, 1],
                     [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.complex128)


def _parity_full_indices(x: int, y: int, z: int, t_half: int, parity: int):
    """Return a flat x,y,z,t2 index array scattering compact parity -> full."""
    t = int(t_half) * 2
    xs = np.arange(x)[:, None, None, None]
    ys = np.arange(y)[None, :, None, None]
    zs = np.arange(z)[None, None, :, None]
    t2 = np.arange(t_half)[None, None, None, :]
    tf = 2 * t2 + (((xs + ys + zs) & 1) ^ int(parity))
    return ((xs * y + ys) * z + zs) * t + tf


def compact_gauge_to_full(gauge_eo: np.ndarray) -> np.ndarray:
    """Convert ``[2,3,3,4,X,Y,Z,T/2]`` gauge to ``[3,3,4,X,Y,Z,T]``."""
    arr = np.asarray(gauge_eo)
    if arr.ndim != 8 or arr.shape[0] != 2:
        raise ValueError(f"expected [2,3,3,4,X,Y,Z,T/2], got {arr.shape}")
    _, c0, c1, d, x, y, z, ht = arr.shape
    full = np.zeros((c0, c1, d, x, y, z, ht * 2), dtype=arr.dtype)
    full_flat = full.reshape(c0, c1, d, -1)
    for parity in (0, 1):
        idx = _parity_full_indices(x, y, z, ht, parity).reshape(-1)
        full_flat[..., idx] = arr[parity].reshape(c0, c1, d, -1)
    return full


def compact_fermion_to_full(field: np.ndarray, parity: int) -> np.ndarray:
    """Embed a single compact parity ``[4,3,X,Y,Z,T/2]`` into a full field."""
    arr = np.asarray(field)
    if arr.ndim != 6 or arr.shape[0] != 4 or arr.shape[1] != 3:
        raise ValueError(f"expected [4,3,X,Y,Z,T/2], got {arr.shape}")
    spin, color, x, y, z, ht = arr.shape
    full = np.zeros((spin, color, x, y, z, ht * 2), dtype=arr.dtype)
    full_flat = full.reshape(spin, color, -1)
    idx = _parity_full_indices(x, y, z, ht, parity).reshape(-1)
    full_flat[..., idx] = arr.reshape(spin, color, -1)
    return full


def full_fermion_to_compact(full: np.ndarray, parity: int) -> np.ndarray:
    """Extract one compact parity ``[4,3,X,Y,Z,T/2]`` from a full field."""
    arr = np.asarray(full)
    spin, color, x, y, z, t = arr.shape
    ht = t // 2
    idx = _parity_full_indices(x, y, z, ht, parity).reshape(-1)
    compact = np.empty((spin, color, x, y, z, ht), dtype=arr.dtype)
    compact.reshape(spin, color, -1)[:] = arr.reshape(spin, color, -1)[..., idx]
    return compact


def wilson_hopping_full(src: np.ndarray, gauge_full: np.ndarray,
                        phase=(1, 1, 1, 1)) -> np.ndarray:
    """Apply the unnormalised Wilson hopping sum on full-lattice fields."""
    src = np.asarray(src)
    gauge = np.asarray(gauge_full)
    phase = tuple(int(v) for v in phase)
    if len(phase) != 4:
        raise ValueError("phase must have four entries")
    dtype = np.result_type(src.dtype, gauge.dtype)
    src = src.astype(dtype, copy=False)
    gauge = gauge.astype(dtype, copy=False)
    out = np.zeros_like(src)
    u_dag = np.conj(np.swapaxes(gauge, 0, 1))
    eye = np.eye(4, dtype=dtype)
    for d in range(4):
        ward = -4 + d  # relative axis in both 7D gauge and 6D fermion
        u_mu = gauge[:, :, d, ...]
        u_dag_mu = u_dag[:, :, d, ...]
        gamma_mu = GAMMA[d].astype(dtype, copy=False)
        i_minus = eye - gamma_mu
        i_plus = eye + gamma_mu
        if phase[d] < 0:
            u_mu = u_mu.copy()
            sel = [slice(None)] * u_mu.ndim
            sel[ward] = -1
            u_mu[tuple(sel)] *= -1
        src_plus = np.roll(src, -1, axis=ward)
        trans = np.einsum("rc...,sc...->sr...", u_mu, src_plus, optimize=False)
        term1 = np.einsum("Ss,sr...->Sr...", i_minus, trans, optimize=False)

        u_dag_minus = np.roll(u_dag_mu, 1, axis=ward)
        if phase[d] < 0:
            u_dag_minus = u_dag_minus.copy()
            sel = [slice(None)] * u_dag_minus.ndim
            sel[ward] = 0
            u_dag_minus[tuple(sel)] *= -1
        src_minus = np.roll(src, 1, axis=ward)
        trans2 = np.einsum("rc...,sc...->sr...", u_dag_minus, src_minus,
                           optimize=False)
        term2 = np.einsum("Ss,sr...->Sr...", i_plus, trans2, optimize=False)
        out += term1 + term2
    return out


def qcu_wilson_dslash_reference(field_compact: np.ndarray,
                                gauge_eo: np.ndarray, parity: int,
                                boundary_phase=(1, 1, 1, 1)) -> np.ndarray:
    """Reference for the compact-parity bare Wilson dslash ABI entry."""
    if int(parity) not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    target = int(parity)
    source = 1 - target
    src_full = compact_fermion_to_full(field_compact, source)
    gauge_full = compact_gauge_to_full(gauge_eo)
    hop_full = wilson_hopping_full(src_full, gauge_full, boundary_phase)
    return full_fermion_to_compact(hop_full, target)

def laplacian_reference(field: np.ndarray, gauge: np.ndarray | None = None,
                        boundary_phase=(1, 1, 1, 1)) -> np.ndarray:
    """3D colour Laplacian matvec on ``[3,X,Y,Z]`` with gauge ``[3,3,3,X,Y,Z]``.

    The operator is ``6*psi - sum_mu (U_mu(x) psi(x+mu)
    + U_mu(x-mu)^dag psi(x-mu))``.  ``gauge=None`` uses the unit gauge.
    ``boundary_phase`` is supported for reference comparisons (the SW native
    Laplacian is periodic).
    """
    arr = np.asarray(field)
    if arr.ndim != 4 or arr.shape[0] != 3:
        raise ValueError(f"expected [3,X,Y,Z] field, got {arr.shape}")
    dtype = np.complex64 if arr.dtype in (np.complex64, np.float32) else np.complex128
    arr = arr.astype(dtype, copy=False)
    _, x, y, z = arr.shape
    phase = tuple(int(v) for v in boundary_phase)
    if len(phase) != 4 or any(v not in (-1, 1) for v in phase):
        raise ValueError("boundary_phase must contain four +/-1 entries")
    eye = np.eye(3, dtype=dtype)
    out = 6.0 * arr
    for d in range(3):
        axis = 1 + d
        if gauge is None:
            u_mu = np.broadcast_to(eye.reshape(3, 3, 1, 1, 1), (3, 3, x, y, z))
        else:
            g = np.asarray(gauge)
            if g.shape != (3, 3, 3, x, y, z):
                raise ValueError(f"expected gauge [3,3,3,{x},{y},{z}], got {g.shape}")
            g = g.astype(dtype, copy=False)
            u_mu = g[:, :, d, ...]
        u_dag = np.conj(np.swapaxes(u_mu, 0, 1))
        g_axis = axis + 1
        f_plus = np.roll(arr, -1, axis=axis)
        if phase[d] < 0:
            idx = [slice(None)] * 4
            idx[axis] = -1
            f_plus = f_plus.copy()
            f_plus[tuple(idx)] *= -1
        # forward: out_c -= sum_c' U[c,c'] psi_plus[c']
        term_f = np.einsum("rc...,c...->r...", u_mu, f_plus, optimize=False)
        u_dag_minus = np.roll(u_dag, 1, axis=g_axis)
        f_minus = np.roll(arr, 1, axis=axis)
        if phase[d] < 0:
            idx = [slice(None)] * 4
            idx[axis] = 0
            f_minus = f_minus.copy()
            f_minus[tuple(idx)] *= -1
        term_b = np.einsum("rc...,c...->r...", u_dag_minus, f_minus, optimize=False)
        out = out - term_f - term_b
    return out
