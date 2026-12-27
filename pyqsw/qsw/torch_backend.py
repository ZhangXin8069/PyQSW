"""Torch reference backend for parity-compressed Wilson hopping.

Synchronization status (updated 2026-12-27, see logs/v20261227.txt for the
active taskbook, plus logs/v20261226.txt/logs/v20261225.txt and
docs/{en,zh}/synchronization.md): this module provides both basic operators
(Wilson dslash/Schur/BiCGStab/CG, Laplacian, Clover make/inverse/apply, Stout,
Wuppertal smear, SU(3) gauge generation/checking, lattice sources) and the
single-rank torch references ported from upstream torch-qcu: MR, FGMRES,
CACG, multi-shift CG, generic/block/batched mixed-precision BiCGStab,
two-stage refinement, TR-Lanczos, CA-GCR, Laplacian eigenpairs, local linalg
helpers, block_vdot/batch_vdot/batch_norm2, local_orthogonalize/restrict/
prolong (single+batch), apply_stencil/build_stencil (including
build_stencil_mt fast/slow/batch probe paths), give_null_vecs, the
mixed MG V-cycle/cycle preconditioner classes, OperatorTorch parity_only
release plus coarse-Galerkin P^H D_fine P materialization (aligned with
upstream, 44/44 direct differential), and the optional TileLang matmul
surface (TileLangUnavailable/matmul_gpu/matmul_cpu; Eexyzt alias), the
distributed roll context (`_mpi_roll` port) wired into Hopping/Operator/
apply_stencil with global-boundary phase gating, the Legacy MG cached/lazy
coarse operator helpers, and the LegacyMultigrid hierarchy core
(__init__/init/setup/levels_back/cycle with BiCGStab+coarse correction,
CA-GCR and FGMRES(10) outers, MR V-cycle preconditioner, warm start and
parity finalization; aligned with upstream on small-lattice direct
differentials), the batched LegacyMG driver (`solve_batch_tensors_torch`/
`solve_batch_sources_torch` for BiCGStab/FGMRES, with upstream-matching
batched parity hops; `OperatorTorch.matvec_*_batch`), and cached coarse
assets (`load_legacy_mg_assets_torch` for mappings/global HDF5 caches,
wired into full-field and parity hierarchies via coarse_assets) and the
legacy absolute-tolerance regression oracle (`_cycle_absolute_tolerance_reference`,
full-field aligned with upstream; upstream parity path raises the same shape
RuntimeError), and distributed global reductions for vdot/vdot_many/norm/
norm_many/block_vdot/batch_vdot/batch_norm2 using the active roll context
communicator Allreduce (fake 2-rank LegacyMultigrid full/parity/batch solves
match global true residuals; standard L8 8^3x16 c64 dof[12,24]
LegacyMultigrid full/parity/batch direct upstream differentials are 0.0;
3-level 8^3x8 dof[12,4,4] full/parity x bicgstab/fgmres also 0.0).  Still
missing for B1: ranked/slab multi-rank HDF5 cache manifests, real SW-MPI
torch runs and L16-scale comparisons; CUDA host tuning/session
utilities remain N/A for the SW runtime (see A8 audit).  Upstream deprecated
components (e.g. strict-MG / strict Galerkin builders below) are no longer
ported or expanded; their historical reference code is kept frozen and marked
N/A (deprecated) in the synchronization matrix.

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


def _distributed_reduction_comm_torch():
    """Return the active distributed communicator when global reductions are
    needed (mirrors upstream `tools._linalg._communicator` context rule)."""
    context = current_context()
    if context is None or not context.distributed:
        return None
    comm = getattr(context, "comm", None)
    if comm is None or not hasattr(comm, "Allreduce"):
        return None
    return comm


def _allreduce_tensor_torch(values):
    """One blocking global sum for a local scalar/vector tensor.

    Mirrors upstream `_allreduce_flat`: complex buffers pass through mpi4py
    numpy complex types, dtype/device are preserved on return.  Without an
    active distributed reduction communicator the local tensor is returned.
    """
    comm = _distributed_reduction_comm_torch()
    if comm is None:
        return values
    try:
        from pyqsw._mpi_compat import MPI
    except Exception as exc:
        raise RuntimeError(
            "distributed torch reductions require mpi4py") from exc
    import numpy as np
    device = values.device
    dtype = values.dtype
    sendbuf = values.detach().cpu().contiguous().numpy()
    recvbuf = np.empty_like(sendbuf)
    comm.Allreduce(sendbuf, recvbuf, op=MPI.SUM)
    return torch.as_tensor(recvbuf, dtype=dtype, device=device)


def _vdot_compat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Conjugated inner product matching upstream ``pyqcu.cann.vdot``:
    complex tensors use the explicit sum ``sum(conj(a)*b)`` instead of
    ``torch.vdot`` (different summation order and historical complex-vdot
    behavior); real tensors use ``torch.vdot``."""
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    if torch.is_complex(a_flat):
        return torch.sum(torch.conj(a_flat) * b_flat)
    return torch.vdot(a_flat, b_flat)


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


def gamma_torch(device=None, dtype=torch.complex64):
    """Four Euclidean gamma matrices [4,4,4] (upstream ``lattice.gamma``)."""
    return _gamma(device, dtype)


def gamma5_torch(device=None, dtype=torch.complex64):
    """gamma_5 = gamma_x gamma_y gamma_z gamma_t [4,4]."""
    g = _gamma(device, dtype)
    return torch.matmul(g[0], torch.matmul(g[1], torch.matmul(g[2], g[3])))


def gamma_gamma_torch(device=None, dtype=torch.complex64):
    """Six antisymmetric products gamma_mu gamma_nu ordered xy,xz,xt,yz,yt,zt
    (upstream ``lattice.gamma_gamma``)."""
    g = _gamma(device, dtype)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    out = torch.zeros(6, 4, 4, dtype=dtype, device=g.device)
    for idx, (a, b) in enumerate(pairs):
        out[idx] = torch.matmul(g[a], g[b])
    return out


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
                        phase=(1, 1, 1, 1), dagger: bool = False) -> torch.Tensor:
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
        if dagger:
            i_minus = eye + gamma[d]
            i_plus = eye - gamma[d]
        else:
            i_minus = eye - gamma[d]
            i_plus = eye + gamma[d]
        if phase[d] < 0 and wrap_slice_is_global_torch(d, at_start=False):
            u_mu = u_mu.clone()
            sel = [slice(None)] * u_mu.ndim
            sel[ward] = -1
            u_mu[tuple(sel)] = -u_mu[tuple(sel)]
        src_plus = torch.roll(src, shifts=-1, dims=ward)
        trans = torch.einsum("rc...,sc...->sr...", u_mu, src_plus)
        term1 = torch.einsum("Ss,sr...->Sr...", i_minus, trans)

        u_dag_minus = torch.roll(u_dag_mu, shifts=1, dims=ward)
        if phase[d] < 0 and wrap_slice_is_global_torch(d, at_start=True):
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

def laplacian_torch(field: torch.Tensor, gauge: torch.Tensor | None = None,
                    boundary_phase=(1, 1, 1, 1)) -> torch.Tensor:
    """Torch reference for the 3D colour Laplacian on ``[3,X,Y,Z]``."""
    if field.ndim != 4 or field.shape[0] != 3:
        raise ValueError(f"expected [3,X,Y,Z] field, got {tuple(field.shape)}")
    dtype = field.dtype
    phase = tuple(int(v) for v in boundary_phase)
    if len(phase) != 4 or any(v not in (-1, 1) for v in phase):
        raise ValueError("boundary_phase must contain four +/-1 entries")
    _, x, y, z = field.shape
    eye = torch.eye(3, dtype=dtype, device=field.device)
    out = 6.0 * field
    for d in range(3):
        axis = 1 + d
        if gauge is None:
            u_mu = eye.reshape(3, 3, 1, 1, 1).expand(3, 3, x, y, z).to(dtype)
        else:
            if tuple(gauge.shape) != (3, 3, 3, x, y, z):
                raise ValueError(
                    f"expected gauge [3,3,3,{x},{y},{z}], got {tuple(gauge.shape)}")
            u_mu = gauge[:, :, d, ...].to(dtype)
        u_dag = torch.conj(u_mu.transpose(0, 1))
        g_axis = axis + 1
        f_plus = torch.roll(field, shifts=-1, dims=axis)
        if phase[d] < 0:
            idx = [slice(None)] * 4
            idx[axis] = -1
            f_plus = f_plus.clone()
            f_plus[tuple(idx)] = -f_plus[tuple(idx)]
        term_f = torch.einsum("rc...,c...->r...", u_mu, f_plus)
        u_dag_minus = torch.roll(u_dag, shifts=1, dims=g_axis)
        f_minus = torch.roll(field, shifts=1, dims=axis)
        if phase[d] < 0:
            idx = [slice(None)] * 4
            idx[axis] = 0
            f_minus = f_minus.clone()
            f_minus[tuple(idx)] = -f_minus[tuple(idx)]
        term_b = torch.einsum("rc...,c...->r...", u_dag_minus, f_minus)
        out = out - term_f - term_b
    return out

# ---------------------------------------------------------------------------
# Compact-parity Wilson helpers and torch solvers
# ---------------------------------------------------------------------------


def _full_gauge_to_compact(gauge_full: torch.Tensor) -> torch.Tensor:
    if gauge_full.ndim != 7 or gauge_full.shape[:3] != (3, 3, 4):
        raise ValueError(f"expected [3,3,4,X,Y,Z,T] gauge, got {tuple(gauge_full.shape)}")
    c0, c1, d, x, y, z, t = gauge_full.shape
    if t % 2:
        raise ValueError(f"time extent must be even, got {t}")
    ht = t // 2
    out = torch.empty((2, 3, 3, 4, x, y, z, ht), dtype=gauge_full.dtype,
                      device=gauge_full.device)
    flat = gauge_full.reshape(3, 3, 4, -1)
    for p in (0, 1):
        idx = _full_indices(x, y, z, t, p, gauge_full.device).reshape(-1)
        out[p] = flat[:, :, :, idx].reshape(3, 3, 4, x, y, z, ht)
    return out


def _compact_gauge_full(gauge_eo: torch.Tensor) -> torch.Tensor:
    g = gauge_eo
    if g.ndim != 8 or g.shape[0] != 2 or tuple(g.shape[1:4]) != (3, 3, 4):
        raise ValueError(
            "expected [2,3,3,4,X,Y,Z,T/2] gauge, got " + str(tuple(g.shape)))
    return compact_gauge_to_full(g)


def _dslash_pre_compact(field: torch.Tensor, gauge_full: torch.Tensor,
                        target: int, phase=(1, 1, 1, 1),
                        dagger: bool = False) -> torch.Tensor:
    src_full = compact_fermion_to_full(field, 1 - target)
    hop = wilson_hopping_full(src_full, gauge_full, phase, dagger=dagger)
    return full_fermion_to_compact(hop, target)


def wilson_schur_apply_torch(field_o: torch.Tensor, gauge_eo: torch.Tensor,
                             mass: float, *, dagger: bool = False,
                             phase=(1, 1, 1, 1),
                             gauge_full: torch.Tensor | None = None) -> torch.Tensor:
    """Apply the odd parity Schur operator S or S^dagger to a compact field."""
    g = _compact_gauge_full(gauge_eo) if gauge_full is None else gauge_full
    kappa = 1.0 / (2.0 * float(mass) + 8.0)
    if dagger:
        # S^dag = I - kappa^2 * A^dag B^dag (applied to odd flat field)
        bd = _dslash_pre_compact(field_o, g, 0, phase, dagger=True)
        ad = _dslash_pre_compact(bd, g, 1, phase, dagger=True)
        return field_o - (kappa * kappa) * ad
    a = _dslash_pre_compact(field_o, g, 0, phase, dagger=False)
    b = _dslash_pre_compact(a, g, 1, phase, dagger=False)
    return field_o - (kappa * kappa) * b


def _vdot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sum(torch.conj(a) * b)


def _solve_wilson_torch(field_out, field_in, gauge_eo, mass, *,
                        atol=1e-6, max_iter=200, phase=(1, 1, 1, 1),
                        mode="bicgstab"):
    if field_in.ndim != 7 or field_in.shape[0] != 2 or field_in.shape[1:3] != (4, 3):
        raise ValueError(
            "expected [2,4,3,X,Y,Z,T/2] whole-field compact input, got "
            + str(tuple(field_in.shape)))
    if tuple(field_out.shape) != tuple(field_in.shape):
        raise ValueError("field_out shape must match field_in")
    gfull = _compact_gauge_full(gauge_eo)
    mass = float(mass)
    kappa = 1.0 / (2.0 * mass + 8.0)
    phase = tuple(int(v) for v in phase)
    if max_iter <= 0 or atol <= 0:
        raise ValueError("max_iter and atol must be positive")
    b_e = field_in[0].contiguous()
    b_o = field_in[1].contiguous()
    b__o = b_o + kappa * _dslash_pre_compact(b_e, gfull, 1, phase)
    zero = torch.zeros_like(b_o)

    def schur(v):
        return wilson_schur_apply_torch(v, gauge_eo, mass, dagger=False,
                                         phase=phase, gauge_full=gfull)

    def schur_dag(v):
        return wilson_schur_apply_torch(v, gauge_eo, mass, dagger=True,
                                         phase=phase, gauge_full=gfull)

    iterations = 0
    atol2 = atol * atol
    if mode == "bicgstab":
        x = zero.clone()
        r = b__o.clone()
        rt = r.clone()
        p = zero.clone()
        v = zero.clone()
        s = zero.clone()
        t = zero.clone()
        rho_prev = 1.0 + 0j
        alpha = 1.0 + 0j
        omega = 1.0 + 0j
        for it in range(max_iter):
            rho = complex(_vdot(rt, r).item())
            if it == 0:
                beta = 0.0 + 0j
            else:
                beta = (rho / rho_prev) * (alpha / omega)
            rho_prev = rho
            p = r + beta * (p - omega * v)
            v = schur(p)
            den = complex(_vdot(rt, v).item())
            if den == 0:
                break
            alpha = rho / den
            s = r - alpha * v
            t = schur(s)
            ts = complex(_vdot(t, s).item())
            tt = complex(_vdot(t, t).item())
            if tt == 0:
                break
            omega = ts / tt
            r = s - omega * t
            x = x + alpha * p + omega * s
            iterations = it + 1
            if float(torch.real(_vdot(r, r)).item()) <= atol2:
                break
    elif mode == "cg":
        b_cg = schur_dag(b__o)
        x = zero.clone()
        r = b_cg.clone()
        p = r.clone()
        v = zero.clone()
        sp = zero.clone()
        rho = complex(_vdot(r, r).item())
        for it in range(max_iter):
            rho_prev = rho
            sp = schur(p)
            v = schur_dag(sp)
            pv = complex(_vdot(p, v).item())
            if pv == 0:
                break
            alpha = rho / pv
            r = r - alpha * v
            x = x + alpha * p
            norm2 = complex(_vdot(r, r).item())
            iterations = it + 1
            if float(norm2.real) <= atol2:
                rho = norm2
                break
            if rho_prev == 0:
                break
            beta = norm2 / rho_prev
            p = r + beta * p
            rho = norm2
    else:
        raise ValueError(f"unknown solver mode {mode!r}")

    field_out[0] = b_e + kappa * _dslash_pre_compact(x, gfull, 0, phase)
    field_out[1] = x
    return iterations


def solve_wilson_bistabcg_torch(field_out: torch.Tensor, field_in: torch.Tensor,
                                gauge_eo: torch.Tensor, mass: float, *,
                                atol=1e-6, max_iter=200,
                                phase=(1, 1, 1, 1)) -> int:
    """Torch reference for the odd-Schur Wilson BiCGStab solver."""
    return _solve_wilson_torch(field_out, field_in, gauge_eo, mass, atol=atol,
                               max_iter=max_iter, phase=phase, mode="bicgstab")


def solve_wilson_cg_torch(field_out: torch.Tensor, field_in: torch.Tensor,
                          gauge_eo: torch.Tensor, mass: float, *,
                          atol=1e-6, max_iter=200,
                          phase=(1, 1, 1, 1)) -> int:
    """Torch reference for the odd-Schur normal-equation Wilson CG solver."""
    return _solve_wilson_torch(field_out, field_in, gauge_eo, mass, atol=atol,
                               max_iter=max_iter, phase=phase, mode="cg")


# ---------------------------------------------------------------------------
# Clover term (full-lattice reference matching pyqcu.torch.dslash)
# ---------------------------------------------------------------------------


def _sigma_torch(mu: int, nu: int, dtype, device) -> torch.Tensor:
    g = _gamma(device, dtype)
    return torch.einsum("ab,bc->ac", g[mu], g[nu])


def make_clover(U: torch.Tensor, kappa=0.1, u_0=1.0,
                support_parallel: bool = False, verbose: bool = False,
                csw: float = 1.0) -> torch.Tensor:
    """Full-lattice Clover term T (without I) for gauge [3,3,4,X,Y,Z,T].
    Signature follows upstream ``pyqcu.torch.dslash.make_clover``;
    ``support_parallel`` is accepted for API parity (single-rank periodic)."""
    if U.ndim != 7 or tuple(U.shape[:3]) != (3, 3, 4):
        raise ValueError(
            "expected [3,3,4,X,Y,Z,T] full gauge, got " + str(tuple(U.shape)))
    if float(u_0) == 0.0:
        raise ValueError("u_0 must be nonzero")
    dtype = U.dtype
    device = U.device
    U_dag = U.permute(1, 0, 2, 3, 4, 5, 6).conj()
    shape = (4, 3, 4, 3, U.shape[3], U.shape[4], U.shape[5], U.shape[6])
    clover = torch.zeros(shape, dtype=dtype, device=device)
    factor = -0.125 * (float(kappa) / float(u_0)) * float(csw)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for mu, nu in pairs:
        U_mu = U[:, :, mu, ...]
        U_nu = U[:, :, nu, ...]
        U_dag_mu = U_dag[:, :, mu, ...]
        U_dag_nu = U_dag[:, :, nu, ...]
        w_mu = mu - 4
        w_nu = nu - 4
        # U1 = U_mu(x) U_nu(x+mu) U_mu^dag(x+nu) U_nu^dag(x)
        t1 = torch.einsum("ab...,bc...->ac...", U_mu, torch.roll(U_nu, -1, w_mu))
        t2 = torch.einsum("ab...,bc...->ac...", t1, torch.roll(U_dag_mu, -1, w_nu))
        F = torch.einsum("ab...,bc...->ac...", t2, U_dag_nu)
        # U2 = U_nu(x) U_mu^dag(x-mu+nu) U_nu^dag(x-mu) U_mu(x-mu)
        t1 = torch.einsum(
            "ab...,bc...->ac...", U_nu,
            torch.roll(torch.roll(U_dag_mu, 1, w_mu), -1, w_nu))
        t2 = torch.einsum("ab...,bc...->ac...", t1, torch.roll(U_dag_nu, 1, w_mu))
        F = F + torch.einsum("ab...,bc...->ac...", t2, torch.roll(U_mu, 1, w_mu))
        # U3 = U_mu^dag(x-mu) U_nu^dag(x-mu-nu) U_mu(x-mu-nu) U_nu(x-nu)
        t1 = torch.einsum(
            "ab...,bc...->ac...", torch.roll(U_dag_mu, 1, w_mu),
            torch.roll(torch.roll(U_dag_nu, 1, w_mu), 1, w_nu))
        t2 = torch.einsum(
            "ab...,bc...->ac...", t1,
            torch.roll(torch.roll(U_mu, 1, w_mu), 1, w_nu))
        F = F + torch.einsum("ab...,bc...->ac...", t2, torch.roll(U_nu, 1, w_nu))
        # U4 = U_nu^dag(x-nu) U_mu(x-nu) U_nu(x-nu+mu) U_mu^dag(x)
        t1 = torch.einsum(
            "ab...,bc...->ac...", torch.roll(U_dag_nu, 1, w_nu),
            torch.roll(U_mu, 1, w_nu))
        t2 = torch.einsum(
            "ab...,bc...->ac...", t1,
            torch.roll(torch.roll(U_nu, -1, w_mu), 1, w_nu))
        F = F + torch.einsum("ab...,bc...->ac...", t2, U_dag_mu)
        F = F - F.permute(1, 0, 2, 3, 4, 5).conj()
        sigma = _sigma_torch(mu, nu, dtype, device)
        clover = clover + factor * torch.einsum("Ss,Ccxyzt->SCscxyzt", sigma, F)
    return clover


def add_I(clover_term: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    shape = clover_term.shape
    flat = clover_term.reshape(12, 12, -1)
    eye = torch.eye(12, dtype=flat.dtype, device=flat.device).unsqueeze(-1)
    return (flat + eye).reshape(shape)


def cut_I(clover_term: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    shape = clover_term.shape
    flat = clover_term.reshape(12, 12, -1)
    eye = torch.eye(12, dtype=flat.dtype, device=flat.device).unsqueeze(-1)
    return (flat - eye).reshape(shape).contiguous()


def _faddeev_leverrier_inverse(mats: torch.Tensor) -> torch.Tensor:
    """Fallback 12x12 batched inverse using Faddeev-LeVerrier + matmul.

    Some SWPyTorch builds are compiled without LAPACK, so ``torch.linalg.inv``
    raises at runtime.  This Cayley-Hamilton/Faddeev-LeVerrier recurrence uses
    only matrix multiplication, elementwise ops and reductions, avoiding
    pivoting/indexing primitives that are fragile on SWPyTorch host fallback.
    """
    n = mats.shape[0]
    dim = mats.shape[1]
    eye = torch.eye(dim, dtype=mats.dtype, device=mats.device).unsqueeze(0)
    B = eye.expand(n, dim, dim).clone()
    ck = None
    for k in range(1, dim + 1):
        AB = torch.matmul(mats, B)
        tr = torch.sum(AB * eye, dim=(1, 2))
        ck = -tr / float(k)
        if k < dim:
            B = AB + ck.view(n, 1, 1) * eye
    return -B / ck.view(n, 1, 1)


def inverse(clover_term: torch.Tensor, verbose: bool = False) -> torch.Tensor:
    shape = clover_term.shape
    flat = clover_term.reshape(12, 12, -1)
    batched = flat.permute(2, 0, 1).contiguous()
    try:
        inv = torch.linalg.inv(batched).permute(1, 2, 0)
    except RuntimeError:
        inv = _faddeev_leverrier_inverse(batched).permute(1, 2, 0)
    return inv.reshape(shape).contiguous()


def give_clover(src: torch.Tensor, clover_term: torch.Tensor,
                verbose: bool = False) -> torch.Tensor:
    return torch.einsum("SCscxyzt,scxyzt->SCxyzt", clover_term, src)


def give_clover_ee_torch(src_e: torch.Tensor, clover_e: torch.Tensor):
    """Even-parity Clover contraction (upstream ``give_clover_ee``)."""
    return give_clover(src_e, clover_e)


def give_clover_oo_torch(src_o: torch.Tensor, clover_o: torch.Tensor):
    """Odd-parity Clover contraction (upstream ``give_clover_oo``)."""
    return give_clover(src_o, clover_o)


def split_clover_parity(clover_full: torch.Tensor):
    """Split full [4,3,4,3,X,Y,Z,T] Clover into two compact parity blocks."""
    c = clover_full
    if c.ndim != 8 or tuple(c.shape[:4]) != (4, 3, 4, 3):
        raise ValueError(
            "expected [4,3,4,3,X,Y,Z,T] Clover, got " + str(tuple(c.shape)))
    _, _, _, _, x, y, z, t = c.shape
    ht = t // 2
    parts = []
    flat = c.reshape(4, 3, 4, 3, -1)
    for p in (0, 1):
        idx = _full_indices(x, y, z, t, p, c.device).reshape(-1)
        parts.append(
            flat[..., idx].reshape(4, 3, 4, 3, x, y, z, ht).contiguous())
    return parts[0], parts[1]


def qcu_clover_dslash_reference_torch(field_compact: torch.Tensor,
                                      gauge_eo: torch.Tensor, mass: float,
                                      parity: int = 0, csw: float = 1.0,
                                      phase=(1, 1, 1, 1)) -> torch.Tensor:
    """Torch Clover-dslash reference: A_parity^{-1} H psi_compact."""
    gfull = _compact_gauge_full(gauge_eo)
    hopping = qcu_wilson_dslash_torch(field_compact, gauge_eo, parity, phase)
    kappa = 1.0 / (2.0 * float(mass) + 8.0)
    clover_full = make_clover(gfull, kappa, csw=csw)
    cl_over_0, cl_over_1 = split_clover_parity(clover_full)
    cl_over = cl_over_0 if int(parity) == 0 else cl_over_1
    onsite_inv = inverse(add_I(cl_over))
    return give_clover(hopping, onsite_inv)


# ---------------------------------------------------------------------------
# Stout smearing (torch reference, single rank; full-lattice and compact APIs)
# ---------------------------------------------------------------------------


def _stout_su3_project_exp(Q: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(3, dtype=U.dtype, device=U.device)
    rhoQ = Q
    M = torch.einsum("abDxyzt,cbDxyzt->acDxyzt", rhoQ, U.conj())
    H = 0.5j * (torch.einsum("abDxyzt->baDxyzt", M.conj()) - M)
    H = H - (1.0 / 3.0) * torch.einsum(
        "aaDxyzt,bc->bcDxyzt", H, eye)
    c0 = torch.einsum("abDxyzt,bcDxyzt,caDxyzt->Dxyzt", H, H, H).real / 3.0
    c1 = torch.einsum("abDxyzt,baDxyzt->Dxyzt", H, H).real / 2.0
    small_q = c1 < torch.tensor(1e-12, dtype=c1.dtype, device=c1.device)
    c1 = torch.clamp(c1, min=1e-15)
    parity = c0 < 0
    c0 = torch.abs(c0)
    c0_max = 2.0 * (c1 / 3.0) ** 1.5
    ratio = torch.clamp(c0 / c0_max, -1.0 + 1e-15, 1.0 - 1e-15)
    theta = torch.arccos(ratio)
    u = (c1 / 3.0) ** 0.5 * torch.cos(theta / 3.0)
    w = c1 ** 0.5 * torch.sin(theta / 3.0)
    u_sq = u * u
    w_sq = w * w
    e_iu = torch.exp(-1j * u)
    e_2iu = torch.exp(2j * u)
    cos_w = torch.cos(w)
    sinc_w = 1.0 - w_sq / 6.0 * (
        1.0 - w_sq / 20.0 * (1.0 - w_sq / 42.0 * (1.0 - w_sq / 72.0)))
    large = torch.abs(w) > 0.05
    if bool(large.any()):
        w_large = w[large]
        sinc_w[large] = torch.sin(w_large) / w_large
    denom = 1.0 / (9.0 * u_sq - w_sq + 1e-15)
    f0 = ((u_sq - w_sq) * e_2iu +
          e_iu * (8.0 * u_sq * cos_w + 2j * u * (3.0 * u_sq + w_sq) * sinc_w)) * denom
    f1 = (2.0 * u * e_2iu -
          e_iu * (2.0 * u * cos_w - 1j * (3.0 * u_sq - w_sq) * sinc_w)) * denom
    f2 = (e_2iu - e_iu * (cos_w + 3j * u * sinc_w)) * denom
    if bool(small_q.any()):
        zero_c = torch.zeros_like(f0)
        f0 = torch.where(small_q, zero_c + 1.0, f0)
        f1 = torch.where(small_q, zero_c + (0.0 + 1j), f1)
        f2 = torch.where(small_q, zero_c - 0.5, f2)
        parity = parity & ~small_q
    if parity.any():
        f0 = torch.where(parity, f0.conj(), f0)
        f1 = torch.where(parity, -f1.conj(), f1)
        f2 = torch.where(parity, f2.conj(), f2)
    f0m = torch.einsum("Dxyzt,ab->abDxyzt", f0, eye)
    f1m = torch.einsum("Dxyzt,abDxyzt->abDxyzt", f1, H)
    f2m = torch.einsum("Dxyzt,abDxyzt,bcDxyzt->acDxyzt", f2, H, H)
    return torch.einsum("abDxyzt,bcDxyzt->acDxyzt", f0m + f1m + f2m, U)


def stout_smear_full(U: torch.Tensor, nstep: int = 1, rho: float = 0.12,
                     dir_ignore: int = 4,
                     staple_convention: str = "quda") -> torch.Tensor:
    """Torch reference for stout smearing on full [3,3,4,X,Y,Z,T] gauge."""
    if staple_convention not in ("quda", "legacy"):
        raise ValueError("staple_convention must be 'quda' or 'legacy'")
    if dir_ignore < 0 or dir_ignore > 3:
        dir_ignore = 4
    legacy = staple_convention == "legacy"
    mu_list = list(range(4)) if dir_ignore == 4 else [m for m in range(4) if m != dir_ignore]
    U = U.clone()
    for _ in range(int(nstep)):
        U_keep = None if dir_ignore == 4 else U.clone()
        Q = torch.zeros_like(U)
        for mu in mu_list:
            Q_mu = torch.zeros_like(Q[:, :, mu, ...])
            for nu in range(4):
                if mu == nu or nu == dir_ignore:
                    continue
                U_mu = U[:, :, mu, ...]
                U_nu = U[:, :, nu, ...]
                if legacy:
                    U_nu_conj = U[:, :, nu, ...].transpose(0, 1).conj()
                else:
                    U_nu_conj = U[:, :, nu, ...].conj()
                w_mu = mu - 4
                w_nu = nu - 4
                Q_mu = Q_mu + torch.einsum(
                    "ab...,bc...,dc...->ad...",
                    U_nu,
                    torch.roll(U_mu, -1, w_nu),
                    torch.roll(U_nu_conj, -1, w_mu),
                )
                Q_mu = Q_mu + torch.einsum(
                    "ba...,bc...,cd...->ad...",
                    torch.roll(U_nu_conj, 1, w_nu),
                    torch.roll(U_mu, 1, w_nu),
                    torch.roll(torch.roll(U_nu, 1, w_nu), -1, w_mu),
                )
            Q[:, :, mu, ...] = Q_mu
        Q = float(rho) * Q
        U = _stout_su3_project_exp(Q, U)
        if U_keep is not None:
            U = U.clone()
            U[:, :, dir_ignore, ...] = U_keep[:, :, dir_ignore, ...]
    return U


def stout_smear_full_torch(U: torch.Tensor, nstep: int = 1, rho: float = 0.12,
                           support_parallel: bool = False,
                           dir_ignore: int = 4,
                           staple_convention: str = "quda") -> torch.Tensor:
    """Full-lattice Stout API with upstream ``stout_smear`` positional order
    (``support_parallel`` accepted for single-rank API parity)."""
    return stout_smear_full(U, nstep=nstep, rho=rho, dir_ignore=dir_ignore,
                            staple_convention=staple_convention)


def stout_smear_torch(gauge_eo: torch.Tensor, nstep: int = 1, rho: float = 0.12,
                      dir_ignore: int = 4,
                      staple_convention: str = "quda") -> torch.Tensor:
    """Torch reference for stout smearing on compact [2,3,3,4,X,Y,Z,T/2] gauge."""
    full = _compact_gauge_full(gauge_eo)
    out = stout_smear_full(full, nstep=nstep, rho=rho,
                           dir_ignore=dir_ignore,
                           staple_convention=staple_convention)
    return _full_gauge_to_compact(out)


# ---------------------------------------------------------------------------
# Reference Krylov/smoother parity with upstream pyqcu.torch.solver
# ---------------------------------------------------------------------------


def mr_torch(b: torch.Tensor, matvec, *, tol: float = 1e-6,
             max_iter: int = 1000, x0: torch.Tensor | None = None,
             matvec_dag=None, omega: float = 1.0, if_rtol: bool = False,
             verbose: bool = False,
             history: list | None = None) -> torch.Tensor:
    """Torch reference for ``pyqcu.torch.solver.mr`` minimal-residual smoothing.

    Each iteration applies ``A^dag`` and ``A`` once (normal-equation direction
    ``p = A^dag r`` weighted by ``omega * <p,p>/<Ap,Ap>``), matching the
    upstream torch-qcu reference used as an MG smoother and standalone
    iteration.  ``matvec_dag=None`` assumes a self-adjoint operator; pass an
    explicit dagger matvec for non-Hermitian Wilson/Clover operators.
    """
    dag = matvec if matvec_dag is None else matvec_dag
    x = x0.clone() if x0 is not None else torch.zeros_like(b)
    r = b - matvec(x)
    r_norm = float(torch.linalg.vector_norm(r).item())
    b_norm = float(torch.linalg.vector_norm(b).item())
    if history is not None:
        history.append(r_norm)
    _tol = b_norm * tol if if_rtol else tol
    if verbose:
        print(f"PYQSW::SOLVER::MR:\n Norm of b:{b_norm}")
        print(f"PYQSW::SOLVER::MR:\n Norm of r:{r_norm}")
    if r_norm < _tol:
        return x
    converged = False
    for i in range(int(max_iter)):
        p = dag(r)
        pp = _vdot_compat(p.reshape(-1), p.reshape(-1))
        if abs(float(pp.real)) < 1e-30:
            raise RuntimeError(
                f"MR breakdown at iter {i}: <p,p> ~ 0 (residual already zero).")
        Ap = matvec(p)
        ApAp = _vdot_compat(Ap.reshape(-1), Ap.reshape(-1))
        if abs(float(ApAp.real)) < 1e-30:
            raise RuntimeError(
                f"MR breakdown at iter {i}: <Ap,Ap> ~ 0 (A*p is zero).")
        alpha = float(omega) * float((pp / ApAp).real)
        x = x + alpha * p
        r = r - alpha * Ap
        r_norm = float(torch.linalg.vector_norm(r).item())
        if history is not None:
            history.append(r_norm)
        if verbose:
            print(f"PYQSW::SOLVER::MR:\n Iteration {i}: Residual = {r_norm:.6e}")
        if r_norm < _tol:
            converged = True
            break
    if verbose and not converged:
        print("PYQSW::SOLVER::MR:\n Warning: Maximum iterations reached, may not have converged")
    return x


def _givens_rotation_torch(H, g, cs, sn, j):
    for i in range(j):
        temp = cs[i].conjugate() * H[i][j] + sn[i].conjugate() * H[i + 1][j]
        H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j]
        H[i][j] = temp
    den = (abs(H[j][j]) ** 2 + abs(H[j + 1][j]) ** 2) ** 0.5
    if den == 0.0:
        sn_j, cs_j = 0.0 + 0.0j, 1.0 + 0.0j
        H[j + 1][j] = 0.0
    else:
        sn_j = H[j + 1][j] / den
        cs_j = H[j][j] / den
        H[j][j] = cs_j.conjugate() * H[j][j] + sn_j.conjugate() * H[j + 1][j]
        H[j + 1][j] = 0.0
    sn[j] = sn_j
    cs[j] = cs_j
    g[j + 1] = -sn_j * g[j]
    g[j] = cs_j.conjugate() * g[j]


def _solve_upper_triangular_torch(H, g, n):
    eta = [0.0 + 0.0j] * n
    for i in range(n - 1, -1, -1):
        s = g[i]
        for jj in range(i + 1, n):
            s -= H[i][jj] * eta[jj]
        eta[i] = 0.0 + 0.0j if abs(H[i][i]) == 0.0 else s / H[i][i]
    return eta


def fgmres_torch(b: torch.Tensor, matvec, *, tol: float = 1e-6,
                 max_iter: int = 1000, restart: int = 30,
                 x0: torch.Tensor | None = None, precond=None,
                 if_rtol: bool = False, verbose: bool = False,
                 history: list | None = None,
                 stats: dict | None = None) -> torch.Tensor:
    """Torch reference for ``pyqcu.torch.solver.fgmres`` right-preconditioned
    flexible GMRES with complex Givens rotations and restart cycles."""
    shp = b.shape
    x = x0.clone() if x0 is not None else torch.zeros_like(b)
    r = (b - matvec(x)).reshape(-1)
    b_norm = norm_torch(b.reshape(-1))
    _tol = b_norm * tol if if_rtol else tol
    err = norm_torch(r)
    initial_err = err
    estimated = []
    true_res = [initial_err]
    if b_norm == 0.0 or err == 0.0 or err < _tol:
        if stats is not None:
            stats.update({
                "iterations": 0, "restart_cycles": 0,
                "initial_residual": initial_err, "final_residual": err,
                "tolerance_absolute": float(_tol),
                "stop_reason": "zero_residual" if err == 0.0 else "initial_residual",
                "estimated_residual_samples": estimated,
                "true_residual_samples": true_res,
            })
        return x
    m = max(1, int(restart))
    V = [torch.zeros_like(r) for _ in range(m + 1)]
    Z = [torch.zeros_like(r) for _ in range(m)]
    n_iter = 0
    converged = False
    cycles = 0
    stop_reason = "iteration_limit"
    while n_iter < max_iter and not converged:
        cycles += 1
        beta = err
        V[0] = r / beta
        H = [[0.0 + 0.0j] * m for _ in range(m + 1)]
        g = [0.0 + 0.0j] * (m + 1)
        g[0] = complex(beta)
        sn = [0.0 + 0.0j] * m
        cs = [0.0 + 0.0j] * m
        n_inner = min(m, max_iter - n_iter)
        max_inner = 0
        for j in range(n_inner):
            v_j = V[j]
            z_j = (precond(v_j.reshape(shp)).reshape(-1) if precond is not None
                   else v_j)
            Z[j] = z_j
            w = matvec(z_j.reshape(shp)).reshape(-1)
            for i in range(j + 1):
                h_ij = complex(_vdot_compat(V[i].reshape(-1),
                                          w.reshape(-1)).item())
                H[i][j] = h_ij
                w = w - h_ij * V[i]
            h_jp1 = norm_torch(w)
            H[j + 1][j] = h_jp1
            if h_jp1 > 0.0:
                V[j + 1] = w / h_jp1
            _givens_rotation_torch(H, g, cs, sn, j)
            n_iter += 1
            max_inner = j + 1
            res_est = abs(g[j + 1])
            estimated.append(float(res_est))
            if history is not None:
                history.append(float(res_est))
            if verbose:
                print(f"PYQSW::SOLVER::FGMRES:\n Iteration {n_iter}: Residual(est) = {res_est:.6e}")
            if res_est < _tol:
                break
        eta = _solve_upper_triangular_torch(H, g, max_inner)
        for jj in range(max_inner):
            x = x + eta[jj] * Z[jj].reshape(shp)
        r = (b - matvec(x)).reshape(-1)
        err = norm_torch(r)
        true_res.append(err)
        if history is not None:
            history.append(err)
        if verbose:
            print(f"PYQSW::SOLVER::FGMRES:\n Restart cycle: Residual(true) = {err:.6e}")
        if err < _tol:
            converged = True
            stop_reason = "native_tolerance"
    if stats is not None:
        stats.update({
            "iterations": int(n_iter), "restart_cycles": int(cycles),
            "initial_residual": initial_err, "final_residual": err,
            "tolerance_absolute": float(_tol), "stop_reason": stop_reason,
            "estimated_residual_samples": estimated,
            "true_residual_samples": true_res,
        })
    return x


def cacg_torch(b: torch.Tensor, matvec, *, tol: float = 1e-6,
               max_iter: int = 1000, x0: torch.Tensor | None = None,
               n_krylov: int = 8, if_rtol: bool = False,
               verbose: bool = False, history: list | None = None) -> torch.Tensor:
    """Torch reference for ``pyqcu.torch.solver.cacg`` (s-step/MGS CA-CG)
    on a Hermitian positive-definite operator."""
    x = x0.clone() if x0 is not None else torch.zeros_like(b)
    r = b - matvec(x)
    r_norm = float(torch.linalg.vector_norm(r).item())
    b_norm = float(torch.linalg.vector_norm(b).item())
    if history is not None:
        history.append(r_norm)
    _tol = float(b_norm * tol if if_rtol else tol)
    if r_norm < _tol:
        return x
    m = max(1, int(n_krylov))
    total_outer = 0
    converged = False
    while not converged and total_outer * m < max_iter:
        raw = [r.clone()]
        im = []
        for _ in range(m):
            nxt = matvec(raw[-1])
            im.append(nxt)
            raw.append(nxt)
        raw = raw[:m]
        W, AW = [], []
        for i in range(len(raw)):
            w = raw[i].clone()
            aw = im[i].clone()
            for u, uw in zip(W, AW):
                c = _vdot_compat(u.reshape(-1), w.reshape(-1)).to(w.dtype)
                w = w - c * u
                aw = aw - c * uw
            nrm = float(torch.linalg.vector_norm(w).item())
            if nrm < 1e-13:
                break
            w = w / nrm
            aw = aw / nrm
            for u, uw in zip(W, AW):
                c = _vdot_compat(u.reshape(-1), w.reshape(-1)).to(w.dtype)
                w = w - c * u
                aw = aw - c * uw
            W.append(w)
            AW.append(aw)
        k = len(W)
        if k == 0:
            break
        Wm = torch.stack([w.reshape(-1) for w in W])
        AWm = torch.stack([a.reshape(-1) for a in AW])
        r_flat = r.reshape(-1)
        Gm = torch.matmul(AWm.conj(), AWm.T)
        gm = torch.matmul(AWm.conj(), r_flat)
        try:
            gamma = torch.linalg.solve(Gm.to(torch.complex128),
                                       gm.to(torch.complex128))
        except Exception as exc:
            raise RuntimeError(
                f"CA-CG breakdown at outer iter {total_outer}: Gram system "
                f"singular (basis collapse, m={m}).") from exc
        x = (x + torch.matmul(gamma.to(W[0].dtype).unsqueeze(0),
                              Wm).reshape(x.shape).to(x.dtype))
        r = b - matvec(x)
        r_norm = float(torch.linalg.vector_norm(r).item())
        total_outer += 1
        if history is not None:
            history.append(r_norm)
        if verbose and total_outer % 10 == 0:
            print(f"PYQSW::SOLVER::CACG:\n Iteration ~{total_outer * m}: Residual = {r_norm:.6e}")
        if r_norm < _tol:
            converged = True
    return x


def multishift_cg_torch(b: torch.Tensor, matvec, shifts,
                        tol: float = 1e-6, max_iter: int = 1000,
                        x0=None, if_rtol: bool = False,
                        verbose: bool = False):
    """Torch reference for ``pyqcu.torch.solver.multishift_cg`` for
    ``(A + sigma_i I) x_i = b`` sharing one HPD Krylov space."""
    import math
    n = len(shifts)
    if n == 0:
        raise ValueError("PYQSW::SOLVER::MULTISHIFTCG:\n shifts must be non-empty")
    order = sorted(range(n), key=lambda i: shifts[i])
    sig = [float(shifts[i]) for i in order]
    if any(sig[j + 1] - sig[j] < 1e-14 for j in range(n - 1)):
        raise ValueError("PYQSW::SOLVER::MULTISHIFTCG:\n duplicated shifts")
    xs = [torch.zeros_like(b) for _ in range(n)]
    r = b.clone()
    ps = [b.clone() for _ in range(n)]
    b_norm = float(torch.linalg.vector_norm(b).item())
    _tol = b_norm * tol if if_rtol else tol
    stop = float(_tol) ** 2
    zeta = [1.0] * n
    zeta_old = [1.0] * n
    beta = [0.0] * n
    alpha = [1.0] * n
    r2 = float(_vdot_compat(r.reshape(-1), r.reshape(-1)).real.item())
    converged_count = sum(1 for i in range(n) if zeta[i] * zeta[i] * r2 < stop)
    active = [zeta[i] * zeta[i] * r2 >= stop for i in range(n)]
    k = 0
    while k < max_iter and converged_count < n:
        Ap = matvec(ps[0])
        if sig[0] != 0.0:
            Ap = Ap + sig[0] * ps[0]
        p0 = ps[0]
        pAp = float(_vdot_compat(p0.reshape(-1), Ap.reshape(-1)).real.item())
        if abs(pAp) < 1e-30:
            raise RuntimeError(
                f"MultiShiftCG breakdown at iter {k}: <p,(A+sigma)p> ~ 0.")
        alpha_old = list(alpha)
        alpha[0] = r2 / pAp
        for j in range(1, n):
            if not active[j]:
                continue
            c0 = zeta[j] * zeta_old[j] * alpha_old[0]
            c1 = alpha[0] * beta[0] * (zeta_old[j] - zeta[j])
            c2 = zeta_old[j] * alpha_old[0] * (1.0 + (sig[j] - sig[0]) * alpha[0])
            zeta_old[j] = zeta[j]
            denom = c1 + c2
            zeta_new = c0 / denom if denom != 0.0 else 0.0
            if not math.isfinite(zeta_new) or abs(zeta_new) > 1e15:
                zeta[j] = 0.0
                alpha[j] = 0.0
                continue
            zeta[j] = zeta_new
            alpha[j] = alpha[0] * zeta[j] / zeta_old[j] if zeta[j] != 0.0 else 0.0
        r2_old = r2
        r = r - alpha[0] * Ap
        r2 = float(_vdot_compat(r.reshape(-1), r.reshape(-1)).real.item())
        beta[0] = r2 / r2_old
        xs[0] = xs[0] + alpha[0] * p0
        ps[0] = r + beta[0] * p0
        for j in range(1, n):
            if not active[j]:
                continue
            beta[j] = beta[0] * zeta[j] * alpha[j] / (zeta_old[j] * alpha[0])
            xs[j] = xs[j] + alpha[j] * ps[j]
            ps[j] = zeta[j] * r + beta[j] * ps[j]
            est = zeta[j] * zeta[j] * r2
            if zeta[j] == 0.0 or est < stop:
                active[j] = False
                converged_count += 1
        if active[0] and r2 < stop and converged_count >= n - 1:
            active[0] = False
            converged_count += 1
        k += 1
    return xs


def multishift_cg_true_residuals_torch(b: torch.Tensor, shifted_matvec,
                                       shifts, xs):
    """Per-shift true residual norm for ``multishift_cg_torch`` outputs."""
    res = []
    for shift, x in zip(shifts, xs):
        r = b - shifted_matvec(shift, x)
        res.append(float(torch.linalg.vector_norm(r).item()))
    return res


def bistabcg_torch(b: torch.Tensor, matvec, *, tol: float = 1e-6,
                   max_iter: int = 1000, x0: torch.Tensor | None = None,
                   if_rtol: bool = False, verbose: bool = False,
                   history: list | None = None) -> torch.Tensor:
    """Torch reference for ``pyqcu.torch.solver.bistabcg`` generic non-Hermitian
    BiCGStab.  Like upstream, ``x0=None`` starts from ``torch.randn_like(b)``
    (pass explicit zeros for a deterministic cold start)."""
    x = x0.clone() if x0 is not None else torch.randn_like(b)
    r = b - matvec(x)
    r_norm = norm_torch(r)
    b_norm = norm_torch(b)
    if history is not None:
        history.append(r_norm)
    _tol = b_norm * tol if if_rtol else tol
    if r_norm < _tol:
        return x
    r_tilde = r.clone()
    p = torch.zeros_like(b)
    v = torch.zeros_like(b)
    s = torch.zeros_like(b)
    t = torch.zeros_like(b)
    rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    for i in range(int(max_iter)):
        rho = _vdot_compat(r_tilde.reshape(-1), r.reshape(-1))
        if abs(rho) < 1e-30:
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: rho ~ 0.")
        beta = (rho / rho_prev) * (alpha / omega)
        rho_prev = rho
        p = r + beta * (p - omega * v)
        v = matvec(p)
        rtv = _vdot_compat(r_tilde.reshape(-1), v.reshape(-1))
        if abs(rtv) < 1e-30:
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: <r_tilde,v> ~ 0.")
        alpha = rho / rtv
        s = r - alpha * v
        t = matvec(s)
        tts = _vdot_compat(t.reshape(-1), t.reshape(-1))
        ts = _vdot_compat(t.reshape(-1), s.reshape(-1))
        if abs(tts) < 1e-30:
            s_norm = norm_torch(s)
            if s_norm < _tol:
                x = x + alpha * p
                r = s
                r_norm = s_norm
                if history is not None:
                    history.append(r_norm)
                break
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: <t,t> ~ 0.")
        omega = ts / tts
        x = x + alpha * p + omega * s
        r = s - omega * t
        r_norm = norm_torch(r)
        if history is not None:
            history.append(r_norm)
        if r_norm < _tol:
            break
    return x


def bistabcg_history_torch(b: torch.Tensor, matvec, *, tol: float = 1e-6,
                           max_iter: int = 2000, if_rtol: bool = False):
    """Per-iteration BiCGStab residual history from a deterministic zero x0."""
    hist = []
    try:
        bistabcg_torch(b, matvec, tol=tol, max_iter=max_iter,
                       x0=torch.zeros_like(b), if_rtol=if_rtol,
                       verbose=False, history=hist)
    except RuntimeError:
        pass
    return hist


def solve_two_stage_torch(build_operator, b: torch.Tensor, *,
                          stage_dtype=None, final_dtype=None,
                          stage_atol: float = 1e-6,
                          atol: float = 5e-10, if_rtol: bool = False,
                          max_iter: int = 4000, stage_max_iter: int = 4000,
                          stage_solve=None, verbose: bool = False):
    """Torch reference for upstream ``pyqcu.torch.solver.solve_two_stage``:
    c64 pre-solve/BiCGStab followed by a warm-started c128 correction; returns
    ``(x, report)`` with the same per-stage accounting fields."""
    import time
    if stage_dtype is None:
        stage_dtype = torch.complex64
    if final_dtype is None:
        final_dtype = torch.complex128
    if stage_dtype == final_dtype:
        raise ValueError("two-stage refinement needs two different dtypes")
    b = b.to(final_dtype)
    if if_rtol:
        b_norm = float(torch.linalg.vector_norm(b.reshape(-1)).item())
        stage_tol = float(stage_atol) * b_norm
        final_tol = float(atol) * b_norm
    else:
        stage_tol = float(stage_atol)
        final_tol = float(atol)
    op_stage = build_operator(stage_dtype)
    stage_history = []
    stage_started = time.perf_counter()
    if stage_solve is not None:
        x_stage = stage_solve(b.to(stage_dtype), op_stage)
    else:
        x_stage = bistabcg_torch(b.to(stage_dtype), op_stage.matvec,
                                 tol=stage_tol, max_iter=stage_max_iter,
                                 x0=torch.zeros_like(b.to(stage_dtype)),
                                 verbose=verbose, history=stage_history)
    stage_seconds = time.perf_counter() - stage_started
    x0 = x_stage.to(final_dtype)
    op_final = build_operator(final_dtype)
    start_residual = float(torch.linalg.vector_norm(
        (op_final.matvec(x0) - b).reshape(-1)).item())
    final_history = []
    correction_started = time.perf_counter()
    x = bistabcg_torch(b, op_final.matvec, tol=final_tol, max_iter=max_iter,
                       x0=x0, verbose=verbose, history=final_history)
    correction_seconds = time.perf_counter() - correction_started
    final_residual = float(torch.linalg.vector_norm(
        (op_final.matvec(x) - b).reshape(-1)).item())
    report = {
        "stage_dtype": str(stage_dtype),
        "final_dtype": str(final_dtype),
        "stage_atol": float(stage_atol),
        "atol": float(atol),
        "if_rtol": bool(if_rtol),
        "stage_solver": ("custom" if stage_solve is not None else "bicgstab"),
        "stage_iterations": len(stage_history),
        "stage_seconds": stage_seconds,
        "correction_seconds": correction_seconds,
        "stage_residual_in_final_precision": start_residual,
        "correction_iterations": len(final_history),
        "final_true_residual": final_residual,
    }
    return x, report


def tr_lanczos_torch(matvec, v0: torch.Tensor, ncv: int = 32, k: int = 6,
                     tol: float = 1e-8, max_iter: int = 400,
                     verbose: bool = True, atol: float | None = None):
    """Torch reference for upstream ``pyqcu.torch.solver.tr_lanczos``:
    thick-restart Hermitian Lanczos (Wu & Simon) with full reorthogonalization,
    Ritz residual estimate ``|beta*S[-1,i]|`` and true-residual verification.
    Returns ``(evals, evecs)`` for the algebraically smallest k pairs.

    ``atol=None`` preserves the pure relative legacy gates; passing ``atol``
    adds an absolute residual floor suitable for zero-mode operators (e.g. the
    periodic 3D Laplacian).  Breakdown injects a random orthogonal direction.
    """
    import time
    if v0 is None:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::TR_LANCZOS:\n v0 is required")
    if ncv < 2 * k + 2:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::TR_LANCZOS:\n ncv must be >= 2*k+2")
    if atol is not None and float(atol) < 0.0:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::TR_LANCZOS:\n atol must be >= 0")
    start_time = time.perf_counter()
    v0_normed = v0 / torch.linalg.vector_norm(v0.reshape(-1))
    V = [v0_normed]
    Vm = v0_normed.reshape(1, -1)
    H = [[float(_vdot_compat(v0_normed.reshape(-1),
                           matvec(v0_normed).reshape(-1)).real.item())]]
    n_mv = 1
    pending = False

    def _ritz():
        T = torch.tensor(H, dtype=torch.float64, device=v0.device)
        theta, S = torch.linalg.eigh(T)
        return theta.tolist(), S

    def _form_ritz(S: torch.Tensor, idx: int) -> torch.Tensor:
        coef = S[:len(V), idx].to(V[0].dtype).to(V[0].device).reshape(1, -1)
        return torch.matmul(coef, Vm).reshape(V[0].shape)

    if atol is None:
        def _est_tol(lam: float) -> float:
            return tol * max(abs(lam), 1e-30)

        def _true_tol(lam: float) -> float:
            return 100.0 * tol * max(abs(lam), 1e-30)
    else:
        _atol = float(atol)

        def _est_tol(lam: float) -> float:
            return max(tol * max(abs(lam), 1e-30), _atol)

        def _true_tol(lam: float) -> float:
            return max(100.0 * tol * max(abs(lam), 1e-30), _atol)

    while n_mv < max_iter:
        j = len(V) - 1
        Av = matvec(V[j])
        n_mv += 1
        col_all = torch.matmul(Vm, Av.reshape(-1).conj())
        col = [float(col_all[l].real) for l in range(j + 1)]
        w = Av - torch.matmul(
            col_all[:j + 1].real.to(Vm.dtype),
            Vm[:j + 1]).reshape(Av.shape)
        for _ in range(2):
            c = torch.matmul(Vm, w.reshape(-1).conj()).conj()
            w = w - torch.matmul(c, Vm).reshape(w.shape)
        beta = float(torch.linalg.vector_norm(w.reshape(-1)).item())
        for l in range(j):
            H[l][j] = col[l]
            H[j][l] = col[l]
        H[j][j] = col[j]
        pending = False
        if len(V) >= k + 2:
            theta, S = _ritz()
            res = [abs(beta * float(S[-1, i])) for i in range(k)]
            if verbose and n_mv % 50 < 3:
                print(f"PYQSW::TORCH_BACKEND::TR_LANCZOS:\n mv={n_mv} "
                      f"theta[:k]={theta[:k]} max_rel_res="
                      f"{max(res[i] / max(abs(theta[i]), 1e-30) for i in range(k)):.3e}")
            if all(r < _est_tol(theta[i]) for i, r in enumerate(res)):
                evals = [theta[i] for i in range(k)]
                evecs = [_form_ritz(S, i) for i in range(k)]
                verified = True
                for lam, y in zip(evals, evecs):
                    rv = float(torch.linalg.vector_norm(
                        (matvec(y) - lam * y).reshape(-1)).item())
                    n_mv += 1
                    if not (rv <= _true_tol(lam)):
                        verified = False
                        break
                if verified:
                    if verbose:
                        total_time = time.perf_counter() - start_time
                        print(f"PYQSW::TORCH_BACKEND::TR_LANCZOS:\n "
                              f"Converged {k} pairs, matvecs={n_mv}, "
                              f"time={total_time:.3f}s")
                    return evals, evecs
        if len(V) == ncv:
            theta, S = _ritz()
            kept = [_form_ritz(S, i) for i in range(k)]
            V = kept + [w / beta]
            Vm = torch.stack([v.reshape(-1) for v in V])
            H = [[0.0] * (k + 1) for _ in range(k + 1)]
            for i in range(k):
                H[i][i] = theta[i]
                H[i][k] = beta * float(S[-1, i])
                H[k][i] = H[i][k]
            pending = True
        elif beta < 1e-14:
            w = torch.randn_like(V[0])
            for _ in range(2):
                c = torch.matmul(Vm, w.reshape(-1).conj()).conj()
                w = w - torch.matmul(c, Vm).reshape(w.shape)
            V.append(w / torch.linalg.vector_norm(w.reshape(-1)))
            Vm = torch.cat([Vm, V[-1].reshape(1, -1)], 0)
            for row in H:
                row.append(0.0)
            H.append([0.0] * len(V))
            pending = True
        else:
            V.append(w / beta)
            Vm = torch.cat([Vm, V[-1].reshape(1, -1)], 0)
            for row in H:
                row.append(0.0)
            H.append([0.0] * len(V))
            pending = True
    if pending:
        j = len(V) - 1
        Av = matvec(V[j])
        n_mv += 1
        col_all = torch.matmul(Vm, Av.reshape(-1).conj()).real
        col = [float(col_all[l]) for l in range(j + 1)]
        for l in range(j):
            H[l][j] = col[l]
            H[j][l] = col[l]
        H[j][j] = col[j]
    theta, S = _ritz()
    n_out = min(k, len(V))
    evals = [theta[i] for i in range(n_out)]
    evecs = [_form_ritz(S, i) for i in range(n_out)]
    if verbose:
        print("PYQSW::TORCH_BACKEND::TR_LANCZOS:\n Warning: Maximum iterations"
              " reached, may not have converged")
        print(f"PYQSW::TORCH_BACKEND::TR_LANCZOS:\n Total time: "
              f"{time.perf_counter() - start_time:.6f} seconds")
    return evals, evecs


def _ca_gcr_gram_solve(gram, rhs, n):
    """Dense complex Gram solve with rank-decreasing retry (CA-GCR port)."""
    while n > 0:
        matrix = [[gram[i][j] for j in range(n)] for i in range(n)]
        values = list(rhs[:n])
        scale = max((abs(value) for row in matrix for value in row),
                    default=0.0)
        singular = False
        for column in range(n):
            pivot = max(range(column, n),
                        key=lambda r: abs(matrix[r][column]))
            if abs(matrix[pivot][column]) <= 1e-30 * max(scale, 1e-30):
                singular = True
                break
            if pivot != column:
                matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
                values[column], values[pivot] = values[pivot], values[column]
            inv = 1.0 / matrix[column][column]
            for row in range(column + 1, n):
                factor = matrix[row][column] * inv
                if factor == 0:
                    continue
                for k in range(column, n):
                    matrix[row][k] -= factor * matrix[column][k]
                values[row] -= factor * values[column]
        if singular:
            n -= 1
            continue
        solution = [0.0 + 0.0j] * n
        for row in range(n - 1, -1, -1):
            total = values[row]
            for k in range(row + 1, n):
                total -= matrix[row][k] * solution[k]
            diagonal = matrix[row][row]
            solution[row] = 0.0 + 0.0j if diagonal == 0 else total / diagonal
        return solution
    return None


def ca_gcr_torch(b: torch.Tensor, matvec, tol: float = 1e-6,
                 max_iter: int = 1000, block_dim: int = 4, x0=None,
                 precond=None, if_rtol: bool = False, verbose: bool = True,
                 history=None, stats=None):
    """Torch reference for upstream ``pyqcu.torch.solver.ca_gcr``:
    communication-avoiding block GCR with right preconditioner.  Each block
    builds a power basis, orthogonalizes twice in residual/image space (so a
    variable preconditioner remains valid), solves the small Gram system with
    rank-decreasing retry, and verifies one true residual per block.

    ``max_iter`` bounds total fine matvec directions; each block of ``m``
    directions costs ``2m`` matvecs plus ``m`` preconditioner applications.
    """
    from time import perf_counter
    if block_dim < 1:
        raise ValueError("block_dim must be >= 1")
    shp = tuple(b.shape)
    x = x0.clone() if x0 is not None else torch.zeros_like(b)
    r = (b - matvec(x)).reshape(-1)
    b_norm = norm_torch(b.reshape(-1))
    threshold = b_norm * tol if if_rtol else float(tol)
    initial = norm_torch(r)
    true_residuals = [initial]
    block_residuals = []
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::CA_GCR:\n Norm of b:{b_norm}")
        print(f"PYQSW::TORCH_BACKEND::CA_GCR:\n Norm of r:{initial}")
    if b_norm == 0.0 or initial == 0.0:
        if stats is not None:
            stats.update({
                "iterations": 0,
                "blocks": 0,
                "initial_residual": initial,
                "final_residual": initial,
                "tolerance_absolute": threshold,
                "stop_reason": "zero_residual",
                "true_residual_samples": true_residuals,
                "block_residual_samples": block_residuals,
            })
        if verbose:
            print("PYQSW::TORCH_BACKEND::CA_GCR:\n zero right-hand side/residual")
        return x
    if initial < threshold:
        if stats is not None:
            stats.update({
                "iterations": 0,
                "blocks": 0,
                "initial_residual": initial,
                "final_residual": initial,
                "tolerance_absolute": threshold,
                "stop_reason": "initial_residual",
                "true_residual_samples": true_residuals,
                "block_residual_samples": block_residuals,
            })
        if verbose:
            print("PYQSW::TORCH_BACKEND::CA_GCR:\n x0 is just right!")
        return x

    start = perf_counter()
    total = 0
    blocks = 0
    fallback = False
    stop_reason = "iteration_limit"
    apply_precond = precond if precond is not None else (lambda v: v)
    floor = 1e-12 * max(b_norm, 1e-30)

    def _finite(value) -> bool:
        return abs(value) == abs(value) and abs(value) != float("inf")

    while total < max_iter and not fallback:
        m = min(block_dim, max_iter - total)
        blocks += 1
        raw = [r] + [torch.zeros_like(r) for _ in range(m - 1)]
        image = []
        for j in range(m):
            image.append(matvec(raw[j].reshape(shp)).reshape(-1))
            if j + 1 < m:
                raw[j + 1] = image[j]
        k = 0
        for j in range(m):
            for i in range(k):
                coefficient = complex(_vdot_compat(raw[i], raw[j]).item())
                if not _finite(coefficient):
                    fallback = True
                    break
                raw[j] = raw[j] - coefficient * raw[i]
            if fallback:
                break
            qnorm = norm_torch(raw[j])
            if not _finite(qnorm) or qnorm <= floor:
                break
            raw[j] = raw[j] / qnorm
            image[j] = image[j] / qnorm
            for i in range(k):
                coefficient = complex(_vdot_compat(raw[i], raw[j]).item())
                if not _finite(coefficient):
                    fallback = True
                    break
                raw[j] = raw[j] - coefficient * raw[i]
                image[j] = image[j] - coefficient * image[i]
            if fallback:
                break
            k += 1
        if fallback:
            break
        if k == 0:
            fallback = True
            break
        raw = raw[:k]
        image = image[:k]
        correction = [torch.zeros_like(r) for _ in range(k)]
        for j in range(k):
            correction[j] = apply_precond(raw[j].reshape(shp)).reshape(-1)
            image[j] = matvec(correction[j].reshape(shp)).reshape(-1)
        q = 0
        for j in range(k):
            for i in range(q):
                coefficient = complex(_vdot_compat(image[i], image[j]).item())
                if not _finite(coefficient):
                    fallback = True
                    break
                image[j] = image[j] - coefficient * image[i]
                correction[j] = correction[j] - coefficient * correction[i]
            if fallback:
                break
            qnorm = norm_torch(image[j])
            if not _finite(qnorm):
                fallback = True
                break
            if qnorm <= floor:
                break
            image[j] = image[j] / qnorm
            correction[j] = correction[j] / qnorm
            q += 1
        if fallback:
            break
        if q == 0:
            fallback = True
            break
        image = image[:q]
        correction = correction[:q]
        rhs = [complex(_vdot_compat(image[i], r).item()) for i in range(q)]
        gram = [[complex(_vdot_compat(image[i], image[j]).item())
                 for j in range(q)] for i in range(q)]
        alpha = _ca_gcr_gram_solve(gram, rhs, q)
        if alpha is None:
            fallback = True
            break
        for i, coefficient in enumerate(alpha):
            x = x + coefficient * correction[i].reshape(shp)
        r = (b - matvec(x)).reshape(-1)
        rn = norm_torch(r)
        true_residuals.append(rn)
        block_residuals.append(rn)
        if history is not None:
            history.append(rn)
        total += m
        if verbose:
            print(f"PYQSW::TORCH_BACKEND::CA_GCR:\n block {blocks} "
                  f"(dirs {total}) residual={rn:.6e}")
        if not _finite(rn):
            fallback = True
            break
        if rn < threshold:
            stop_reason = "native_tolerance"
            break
        if rn > true_residuals[-2] and blocks >= 3:
            fallback = True
            break

    elapsed = perf_counter() - start
    if fallback:
        stop_reason = "breakdown"
    final = norm_torch((b - matvec(x)).reshape(-1))
    if verbose:
        status = ("Converged" if stop_reason == "native_tolerance"
                  else f"stopped: {stop_reason}")
        print(f"PYQSW::TORCH_BACKEND::CA_GCR:\n {status}")
        print(f"PYQSW::TORCH_BACKEND::CA_GCR:\n Total directions: {total}")
        print(f"PYQSW::TORCH_BACKEND::CA_GCR:\n Total time: {elapsed:.6f} seconds")
        print(f"PYQSW::TORCH_BACKEND::CA_GCR:\n Final residual: {final:.2e}")
    if stats is not None:
        stats.update({
            "iterations": int(total),
            "blocks": int(blocks),
            "block_dim": int(block_dim),
            "initial_residual": initial,
            "final_residual": final,
            "tolerance_absolute": threshold,
            "stop_reason": stop_reason,
            "breakdown": bool(fallback),
            "true_residual_samples": true_residuals,
            "block_residual_samples": block_residuals,
        })
    return x


DEFAULT_MIXED_CHUNK = 70


def mixed_bistabcg_torch(b: torch.Tensor, build_operator, *,
                         low_dtype=None, high_dtype=None, tol: float = 1e-8,
                         if_rtol: bool = True, max_iter: int = 2000,
                         chunk: int = DEFAULT_MIXED_CHUNK, x0=None,
                         verbose: bool = False):
    """Torch reference for upstream ``pyqcu.torch.solver.mixed_bistabcg``:
    reliable-update mixed-precision BiCGStab (sloppy low-precision Krylov
    recurrence + high-precision solution accumulation and true-residual
    refresh/finalization).  Returns ``(x_high, report)`` with the same
    iteration/refresh/residual history fields as upstream."""
    from time import perf_counter
    high = high_dtype if high_dtype is not None else b.dtype
    low = low_dtype if low_dtype is not None else torch.complex64
    if int(chunk) < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    if int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    def _norm(value):
        return float(torch.linalg.vector_norm(value.reshape(-1)).item())

    op_low = build_operator(low)
    op_high = build_operator(high)
    b_high = b.to(high)
    b_low = b.to(low)
    x_high = (x0.to(high).clone() if x0 is not None
              else torch.zeros_like(b_high))
    b_norm = _norm(b_high)
    target = (tol * b_norm) if if_rtol else float(tol)

    refresh_start = perf_counter()
    residual = b_high - op_high.matvec(x_high)
    refresh_seconds = perf_counter() - refresh_start
    r_norm = _norm(residual)
    history = [r_norm]
    sloppy_seconds = 0.0
    iterations = 0
    refreshes = 1
    breakdown = None

    if verbose:
        print(f"PYQSW::TORCH_BACKEND::MIXED_BISTABCG:\n ||b||={b_norm:.6e} "
              f"target={target:.3e} chunk={chunk}")

    while r_norm > target and iterations < int(max_iter):
        x_low_start = x_high.to(low)
        run = min(int(chunk), int(max_iter) - iterations)
        sloppy_history = []
        sloppy_start = perf_counter()
        try:
            x_low_new = bistabcg_torch(
                b_low, op_low.matvec, tol=0.0, max_iter=run,
                x0=x_low_start, if_rtol=False, verbose=False,
                history=sloppy_history)
        except RuntimeError as error:
            breakdown = str(error)
            x_low_new = x_low_start
            run = 0
        sloppy_seconds += perf_counter() - sloppy_start
        if run and sloppy_history:
            iterations += len(sloppy_history) - 1
        x_high = x_high + (x_low_new - x_low_start).to(high)

        refresh_start = perf_counter()
        residual = b_high - op_high.matvec(x_high)
        refresh_seconds += perf_counter() - refresh_start
        refreshes += 1
        r_norm = _norm(residual)
        history.append(r_norm)
        if verbose:
            print(f"PYQSW::TORCH_BACKEND::MIXED_BISTABCG:\n refresh "
                  f"{refreshes}: iters={iterations} residual={r_norm:.6e}")
        if breakdown is not None:
            break
        previous = history[-2] if len(history) > 1 else r_norm
        improvement = previous / max(r_norm, 1.0e-300)
        if r_norm > target and (r_norm <= 1.0e-6 * b_norm or improvement < 1.1):
            remaining_history = []
            start = perf_counter()
            x_high = bistabcg_torch(
                b_high, op_high.matvec, tol=target,
                max_iter=max(int(max_iter) - iterations, 1), x0=x_high,
                if_rtol=False, verbose=False, history=remaining_history)
            refresh_seconds += perf_counter() - start
            if remaining_history:
                iterations += len(remaining_history) - 1
            residual = b_high - op_high.matvec(x_high)
            r_norm = _norm(residual)
            history.append(r_norm)
            break

    if breakdown is not None:
        remaining = int(max_iter) - iterations
        remaining_history = []
        start = perf_counter()
        x_high = bistabcg_torch(
            b_high, op_high.matvec, tol=target, max_iter=max(remaining, 1),
            x0=x_high, if_rtol=False, verbose=False,
            history=remaining_history)
        refresh_seconds += perf_counter() - start
        if remaining_history:
            iterations += len(remaining_history) - 1
        residual = b_high - op_high.matvec(x_high)
        r_norm = _norm(residual)
        history.append(r_norm)

    report = {
        "solver": "mixed_bistabcg",
        "low_dtype": str(low),
        "high_dtype": str(high),
        "chunk": int(chunk),
        "iterations": int(iterations),
        "refreshes": int(refreshes),
        "residual_history": history,
        "true_residual": r_norm,
        "relative_true_residual": (0.0 if b_norm == 0.0 else r_norm / b_norm),
        "converged": bool(r_norm <= target),
        "sloppy_seconds": sloppy_seconds,
        "refresh_seconds": refresh_seconds,
        "breakdown": breakdown,
    }
    return x_high, report


def block_vdot_torch(a: torch.Tensor, b: torch.Tensor | None = None):
    """Local single-rank block Gram matrix ``G[i,j] = <a_i, b_j>`` with
    leading batch axis ``[B, ...]`` (torch reference for upstream
    ``pyqcu.torch.tools.block_vdot``)."""
    if b is None:
        b = a
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("block_vdot_torch expects [B, ...] blocks")
    a_flat = a.reshape(int(a.shape[0]), -1)
    b_flat = b.reshape(int(b.shape[0]), -1)
    if a_flat.shape[1] != b_flat.shape[1]:
        raise ValueError("block_vdot_torch trailing dimensions must match")
    if a_flat.shape[0] == 0 or b_flat.shape[0] == 0:
        return torch.zeros(a_flat.shape[0], b_flat.shape[0],
                           dtype=a_flat.dtype, device=a.device)
    local = torch.matmul(a_flat.conj(), b_flat.transpose(0, 1))
    if _distributed_reduction_comm_torch() is None:
        return local
    reduced = _allreduce_tensor_torch(local.reshape(-1))
    return reduced.reshape(a_flat.shape[0], b_flat.shape[0])


def _block_inner_size(shape):
    size = 1
    for extent in shape:
        size *= int(extent)
    return size


def _block_apply(coeff, flat):
    """Row-form block-vector times column-convention coefficients."""
    return torch.matmul(coeff.transpose(0, 1), flat)


def _block_sqrt_diag(gram):
    diagonal = torch.diagonal(gram).real.contiguous()
    return torch.sqrt(diagonal.clamp(min=0.0))


def _block_finite(value):
    if torch.is_complex(value):
        return bool((torch.isfinite(value.real) &
                     torch.isfinite(value.imag)).all().item())
    return bool(torch.isfinite(value).all().item())


def _block_eye_like(matrix):
    return torch.eye(int(matrix.shape[0]), dtype=matrix.dtype,
                     device=matrix.device)


def _block_diag_matrix(values):
    return torch.diag(values)


def _block_diagonal_of(matrix):
    return torch.diagonal(matrix).contiguous()


def _block_rank_cut(matrix, rcond):
    try:
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError:
        return -1, None, None, None
    if s.numel() == 0:
        return 0, u, s, vh
    cutoff = max(float(rcond) * float(s.reshape(-1)[0].real), 0.0)
    rank = int((s.real > cutoff).sum().item())
    return rank, u, s, vh


def _block_pinv_apply(u, s, vh, rhs, rcond):
    if s is None or s.numel() == 0:
        return torch.zeros_like(rhs)
    cutoff = max(float(rcond) * float(s.reshape(-1)[0].real), 0.0)
    keep = s.real > cutoff
    if not bool(keep.any().item()):
        return torch.zeros_like(rhs)
    inv_s = torch.where(keep, torch.reciprocal(s),
                        torch.zeros_like(s.real))
    pinv = torch.matmul(
        vh.transpose(0, 1).conj() * inv_s.reshape(1, -1),
        u.transpose(0, 1).conj())
    return torch.matmul(pinv, rhs)


def _block_solve_small(matrix, rhs, *, rcond: float = 1e-12,
                       hermitian: bool = False):
    size = int(matrix.shape[0])
    if size == 0:
        return torch.zeros_like(rhs)
    if not (_block_finite(matrix) and _block_finite(rhs)):
        return torch.zeros_like(rhs)
    rank, u, s, vh = _block_rank_cut(matrix, rcond)
    if rank == 0:
        return torch.zeros_like(rhs)
    if rank < size:
        return _block_pinv_apply(u, s, vh, rhs, rcond)
    if hermitian:
        try:
            chol = torch.linalg.cholesky(matrix)
            forward = torch.linalg.solve_triangular(chol, rhs, upper=False)
            solved = torch.linalg.solve_triangular(
                chol.transpose(0, 1).conj(), forward, upper=True)
            if _block_finite(solved):
                return solved
        except RuntimeError:
            pass
    try:
        solved = torch.linalg.solve(matrix, rhs)
        if _block_finite(solved):
            return solved
    except RuntimeError:
        pass
    if u is not None:
        return _block_pinv_apply(u, s, vh, rhs, rcond)
    try:
        return torch.linalg.solve(matrix + _block_eye_like(matrix) * float(rcond),
                                  rhs)
    except RuntimeError:
        return torch.zeros_like(rhs)


def _block_beta(rho, rho_prev, alpha_prev, omega_prev, first, rcond):
    if first:
        return rho
    return torch.matmul(
        torch.matmul(
            torch.matmul(_block_solve_small(
                rho_prev, _block_eye_like(rho_prev), rcond=rcond), rho),
            alpha_prev),
        _block_solve_small(omega_prev, _block_eye_like(omega_prev),
                           rcond=rcond))


def _block_alpha(gram_rv, rho, rcond):
    return _block_solve_small(gram_rv, rho, rcond=rcond)


def _block_omega(gram_tt, gram_ts, rcond):
    return _block_solve_small(gram_tt, gram_ts, rcond=rcond, hermitian=True)


def _block_safe_div(numerator, denominator, eps: float = 1e-30):
    magnitude = torch.abs(denominator)
    safe = torch.where(magnitude < eps, torch.ones_like(denominator),
                       denominator)
    return torch.where(magnitude < eps, torch.zeros_like(numerator),
                       numerator / safe)


def _diagonal_beta(rho, rho_prev, alpha_prev, omega_prev, first,
                   _rcond: float = 1e-12):
    rho_d = _block_diagonal_of(rho)
    if first:
        return _block_diag_matrix(rho_d)
    beta = (_block_safe_div(rho_d, _block_diagonal_of(rho_prev)) *
            _block_safe_div(_block_diagonal_of(alpha_prev),
                            _block_diagonal_of(omega_prev)))
    return _block_diag_matrix(beta)


def _diagonal_alpha(gram_rv, rho, _rcond: float = 1e-12):
    return _block_diag_matrix(_block_safe_div(
        _block_diagonal_of(rho), _block_diagonal_of(gram_rv)))


def _diagonal_omega(gram_tt, gram_ts, _rcond: float = 1e-12):
    return _block_diag_matrix(_block_safe_div(
        _block_diagonal_of(gram_ts), _block_diagonal_of(gram_tt)))


def _block_flat_copy(block, batch: int, inner: int):
    return block.reshape(batch, inner).clone()


def _block_flat_result(block, batch: int, inner: int):
    return block.reshape(batch, inner)


def block_bicgstab_torch(b: torch.Tensor, matvec_batch, tol: float = 1e-6,
                         max_iter: int = 1000, atol: float = 0.0, *,
                         if_rtol: bool = True, lock: bool = True,
                         variant: str = "block", rcond: float = 1e-12,
                         reliable_update=None, comm=None,
                         verbose: bool = False, trace=None):
    """Torch reference for upstream ``pyqcu.torch.solver.block_bicgstab``:
    block BiCGStab over leading batch axis ``[B, ...]`` with true block-Krylov
    coefficients (``variant="block"``) or conservative diagonal coefficients
    (``variant="diagonal"``), convergence locking, true-residual confirmation,
    SVD-deflated small-system solves and residual replacement.  Returns
    ``(x, iterations_per_rhs, converged_mask)``; single-rank local
    ``block_vdot_torch`` reductions (``comm`` accepted for API parity)."""
    if b.ndim < 1:
        raise ValueError("block_bicgstab_torch expects [B, ...] fields")
    if variant not in ("block", "diagonal"):
        raise ValueError(f"unknown variant={variant!r}; use 'block'/'diagonal'")
    batch = int(b.shape[0])
    shape = tuple(int(extent) for extent in b.shape)
    inner = _block_inner_size(shape[1:])
    dtype = b.dtype
    device = b.device
    iterations = [0] * batch
    if batch == 0:
        return (torch.zeros(shape, dtype=dtype, device=device),
                iterations, [])

    block = variant == "block"
    replace_every = (20 if block else 0) if reliable_update is None \
        else max(0, int(reliable_update))

    x = torch.zeros([batch, inner], dtype=dtype, device=device)
    r = _block_flat_copy(b, batch, inner)
    r_tilde = _block_flat_copy(b, batch, inner)
    p = torch.zeros([batch, inner], dtype=dtype, device=device)
    v = torch.zeros([batch, inner], dtype=dtype, device=device)
    s = torch.zeros([batch, inner], dtype=dtype, device=device)
    t = torch.zeros([batch, inner], dtype=dtype, device=device)
    gram_rr = block_vdot_torch(r, r)
    b_norm = [float(value) for value in _block_sqrt_diag(gram_rr).reshape(-1)]
    if trace is not None:
        trace.append({"iteration": -1, "initial_gram": gram_rr.detach().clone(),
                      "res_norm": list(b_norm)})
    if if_rtol:
        thresholds = [max(float(tol) * value, float(atol)) for value in b_norm]
    else:
        thresholds = [max(float(tol), float(atol)) for _ in range(batch)]
    converged_flags = [b_norm[i] <= thresholds[i] for i in range(batch)]
    active = [i for i in range(batch) if not converged_flags[i]]
    # Coefficient state lives in the active-RHS space; size it to the initial
    # active set so already-converged (e.g. zero) right-hand sides are excluded
    # from the first block product as well.
    state_size = len(active)
    rho_prev = torch.eye(state_size, dtype=dtype, device=device)
    alpha_prev = torch.eye(state_size, dtype=dtype, device=device)
    omega_prev = torch.eye(state_size, dtype=dtype, device=device)
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::BLOCK_BICGSTAB:\n batch={batch} "
              f"n={inner} dtype={dtype} variant={variant} lock={lock} "
              f"tol={tol} atol={atol} if_rtol={if_rtol} max_iter={max_iter}")

    if block:
        make_beta, make_alpha, make_omega = (
            _block_beta, _block_alpha, _block_omega)
    else:
        make_beta, make_alpha, make_omega = (
            _diagonal_beta, _diagonal_alpha, _diagonal_omega)

    first = True
    performed = 0
    for it in range(int(max_iter)):
        if not active:
            break
        a = len(active)
        active_index = torch.as_tensor(active, dtype=torch.long,
                                       device=device)
        r_tilde_act = r_tilde.index_select(0, active_index)
        r_act = r.index_select(0, active_index)
        packed = block_vdot_torch(torch.cat([r_tilde_act, r_act], 0),
                                  torch.cat([r_act, r_act], 0))
        rho = packed[:a, :a]
        norm_active = _block_sqrt_diag(packed[a:, a:])
        keep = []
        dropped = []
        norm_list = [float(value) for value in norm_active.reshape(-1)]
        if not lock and a and all(
                norm_list[position] <= thresholds[active[position]]
                for position in range(a)):
            x_all = x.reshape(shape)
            true_block = _block_flat_copy(b, batch, inner) - _block_flat_result(
                matvec_batch(x_all), batch, inner)
            true_norm_all = [
                float(value) for value in
                _block_sqrt_diag(block_vdot_torch(true_block, true_block)).reshape(-1)]
            if all(true_norm_all[rhs] <= thresholds[rhs] for rhs in active):
                for rhs in active:
                    converged_flags[rhs] = True
                active = []
                break
        suspect = [position for position in range(a)
                   if norm_list[position] <= thresholds[active[position]]]
        if suspect:
            x_all = x.reshape(shape)
            true_block = _block_flat_copy(b, batch, inner) - _block_flat_result(
                matvec_batch(x_all), batch, inner)
            true_norm_all = [
                float(value) for value in
                _block_sqrt_diag(block_vdot_torch(true_block, true_block)).reshape(-1)]
            confirmed = {active[position] for position in suspect
                         if true_norm_all[active[position]] <= thresholds[active[position]]}
        else:
            confirmed = set()
        for position in range(a):
            rhs = active[position]
            if lock and rhs in confirmed:
                converged_flags[rhs] = True
                dropped.append(rhs)
            else:
                keep.append(position)
        if dropped:
            if verbose:
                print(f"PYQSW::TORCH_BACKEND::BLOCK_BICGSTAB:\n iter {it}: "
                      f"lock {dropped} (residual within tolerance)")
            keep_index = torch.as_tensor(keep, dtype=torch.long, device=device)
            rho = rho.index_select(0, keep_index).index_select(1, keep_index)
            rho_prev = rho_prev.index_select(0, keep_index).index_select(
                1, keep_index)
            alpha_prev = alpha_prev.index_select(0, keep_index).index_select(
                1, keep_index)
            omega_prev = omega_prev.index_select(0, keep_index).index_select(
                1, keep_index)
            active = [active[position] for position in keep]
            a = len(active)
            if a == 0:
                break
            active_index = torch.as_tensor(active, dtype=torch.long,
                                           device=device)
            r_tilde_act = r_tilde.index_select(0, active_index)
            r_act = r.index_select(0, active_index)

        beta = make_beta(rho, rho_prev, alpha_prev, omega_prev, first, rcond)
        p_act = p.index_select(0, active_index)
        v_act = v.index_select(0, active_index)
        p_new = r_act + _block_apply(beta, p_act - _block_apply(omega_prev, v_act))
        p[active_index] = p_new
        v_new = _block_flat_result(
            matvec_batch(p_new.reshape([a] + list(shape[1:]))), a, inner)
        v[active_index] = v_new
        gram_rv = block_vdot_torch(r_tilde_act, v_new)
        alpha = make_alpha(gram_rv, rho, rcond)
        s_new = r_act - _block_apply(alpha, v_new)
        s[active_index] = s_new
        t_new = _block_flat_result(
            matvec_batch(s_new.reshape([a] + list(shape[1:]))), a, inner)
        t[active_index] = t_new
        packed_ts = block_vdot_torch(torch.cat([t_new, t_new], 0),
                                     torch.cat([s_new, t_new], 0))
        gram_ts = packed_ts[:a, :a]
        gram_tt = packed_ts[:a, a:]
        omega = make_omega(gram_tt, gram_ts, rcond)
        x[active_index] = (x[active_index] + _block_apply(alpha, p_new) +
                           _block_apply(omega, s_new))
        r_new = s_new - _block_apply(omega, t_new)
        r[active_index] = r_new

        if replace_every and (it + 1) % replace_every == 0:
            r_true_block = _block_flat_copy(b, batch, inner) - _block_flat_result(
                matvec_batch(x.reshape(shape)), batch, inner)
            r[active_index] = r_true_block[active_index]
            r_tilde[active_index] = r_true_block[active_index]
            p[active_index] = 0
            v[active_index] = 0
            s[active_index] = 0
            t[active_index] = 0
            size = len(active)
            rho_prev = torch.eye(size, dtype=dtype, device=device)
            alpha_prev = torch.eye(size, dtype=dtype, device=device)
            omega_prev = torch.eye(size, dtype=dtype, device=device)
            first = True
        if not (replace_every and (it + 1) % replace_every == 0):
            rho_prev = rho
            alpha_prev = alpha
            omega_prev = omega
            first = False
        performed = it + 1
        for rhs in active:
            iterations[rhs] += 1
        if not (_block_finite(x.index_select(0, active_index)) and
                _block_finite(r_new)):
            if verbose:
                print(f"PYQSW::TORCH_BACKEND::BLOCK_BICGSTAB:\n iter {it}: "
                      f"non-finite block update, freeze {active}")
            for rhs in active:
                converged_flags[rhs] = False
            break
        if trace is not None:
            trace.append({
                "iteration": it,
                "active": list(active),
                "rho": rho.detach().clone(),
                "alpha": alpha.detach().clone(),
                "omega": omega.detach().clone(),
                "res_norm": norm_list,
                "r": r_act.detach().clone(),
                "r_tilde": r_tilde_act.detach().clone(),
                "s": s_new.detach().clone(),
                "t": t_new.detach().clone(),
            })
        if verbose:
            print(f"PYQSW::TORCH_BACKEND::BLOCK_BICGSTAB:\n iter {it}: "
                  f"active={active} res={['%.3e' % value for value in norm_list]}")

    r_true = _block_flat_copy(b, batch, inner) - _block_flat_result(
        matvec_batch(x.reshape(shape)), batch, inner)
    true_gram = block_vdot_torch(r_true, r_true)
    true_norm = [float(value) for value in _block_sqrt_diag(true_gram).reshape(-1)]
    converged_mask = [bool(true_norm[i] <= thresholds[i])
                      for i in range(batch)]
    if trace is not None:
        trace.append({"final": True, "true_residual": true_norm,
                      "true_converged": list(converged_mask),
                      "block_iterations": performed})
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::BLOCK_BICGSTAB:\n done: "
              f"block_iterations={performed} iterations_per_rhs={iterations} "
              f"true_residual={true_norm}")
    return (x.reshape(shape), iterations, converged_mask)


def batch_vdot_torch(a: torch.Tensor, b: torch.Tensor):
    """Local per-RHS inner products ``<a[i], b[i]>`` for ``[B, ...]`` blocks."""
    if a.ndim < 1 or b.ndim < 1:
        raise ValueError("batch_vdot_torch requires leading batch dimensions")
    batch = int(a.shape[0])
    if int(b.shape[0]) != batch:
        raise ValueError("batch_vdot_torch batch dimensions differ")
    a_flat = a.reshape(batch, -1)
    b_flat = b.reshape(batch, -1)
    if a_flat.shape[1] != b_flat.shape[1]:
        raise ValueError("batch_vdot_torch trailing dimensions must match")
    local = torch.sum(a_flat.conj() * b_flat, dim=1)
    return _allreduce_tensor_torch(local)


def batch_norm2_torch(a: torch.Tensor):
    """Per-RHS squared 2-norms as float64 for ``[B, ...]`` blocks (global
    Allreduce when a distributed reduction communicator is active)."""
    if a.ndim < 1:
        raise ValueError("batch_norm2_torch requires a leading batch dimension")
    batch = int(a.shape[0])
    a_flat = a.reshape(batch, -1)
    local = torch.sum((a_flat.conj() * a_flat).real, dim=1).to(torch.float64)
    return _allreduce_tensor_torch(local)


def _batched_bicgstab_torch(matvec, b, tolerance, max_iter, *, x0=None):
    """Independent per-RHS BiCGStab reference (upstream ``_batched_bicgstab``):
    returns ``(x, iterations, breakdown_count)`` with per-RHS locking and
    breakdown reset to the single-source restart state."""
    batch = int(b.shape[0])
    device = b.device
    dtype = b.dtype
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    breakdowns = torch.zeros(batch, dtype=torch.int64, device=device)
    x_full = (x0.clone() if x0 is not None else torch.zeros_like(b))
    if batch == 0 or max_iter <= 0:
        return x_full, iterations, breakdowns

    def _norms(value):
        return torch.sqrt(torch.clamp(batch_norm2_torch(value), min=0.0))

    def _safe_ratio(numer, denom, bad):
        one = torch.ones_like(denom)
        safe_denom = torch.where(bad, one, denom)
        return torch.where(bad, torch.zeros_like(numer), numer / safe_denom)

    def _broadcast(scalar, like):
        return scalar.reshape([int(scalar.shape[0])] + [1] * (like.ndim - 1))

    def _mask(mask, like):
        return mask.reshape([int(mask.shape[0])] + [1] * (like.ndim - 1))

    def _finite_complex(value):
        return torch.isfinite(value.real) & torch.isfinite(value.imag)

    r = b - matvec(x_full)
    r_norm = _norms(r)
    active0 = r_norm > tolerance
    if not bool(active0.any().item()):
        return x_full, iterations, breakdowns
    index = torch.arange(batch, device=device)[active0]
    b_act = b[active0]
    tol_act = tolerance[active0]
    x = x_full[active0]
    r = r[active0]
    r_tilde = r.clone()
    p = torch.zeros_like(r)
    v = torch.zeros_like(r)
    s = torch.zeros_like(r)
    t = torch.zeros_like(r)
    a = int(index.numel())
    one = torch.ones(a, dtype=dtype, device=device)
    rho_prev = one
    alpha = one
    omega = one
    floor = 1e-20
    for _ in range(int(max_iter)):
        if int(index.numel()) == 0:
            break
        a = int(index.numel())
        rho = batch_vdot_torch(r_tilde, r)
        bad = (~_finite_complex(rho) | (rho.abs() <= floor) |
               (rho_prev.abs() <= 1e-30) | (omega.abs() <= 1e-30))
        beta = _safe_ratio(rho * alpha, rho_prev * omega, bad)
        bad = bad | (~_finite_complex(beta))
        skip = bad.clone()
        skip_m = _mask(skip, r)
        p = torch.where(skip_m, torch.zeros_like(p),
                        r + _broadcast(beta, r) * (p - _broadcast(omega, r) * v))
        v = matvec(p)
        rtv = batch_vdot_torch(r_tilde, v)
        bad_rtv = (~_finite_complex(rtv) | (rtv.abs() <= floor))
        skip = skip | bad_rtv
        skip_m = _mask(skip, r)
        alpha_new = _safe_ratio(rho, rtv, skip)
        s_new = r - _broadcast(alpha_new, r) * v
        s = torch.where(skip_m, torch.zeros_like(s), s_new)
        t = matvec(s)
        tts = batch_vdot_torch(t, t)
        ts = batch_vdot_torch(t, s)
        bad_omega = (~_finite_complex(tts) | ~_finite_complex(ts) |
                     (tts.abs() <= floor))
        skip = skip | bad_omega
        skip_m = _mask(skip, r)
        omega_new = _safe_ratio(ts, tts, skip)
        r_old = r
        x = x + _broadcast(alpha_new, x) * p + _broadcast(omega_new, x) * s
        r = torch.where(skip_m, r_old,
                        s - _broadcast(omega_new, r) * t)
        r_tilde = torch.where(skip_m, r, r_tilde)
        p = torch.where(skip_m, torch.zeros_like(p), p)
        v = torch.where(skip_m, torch.zeros_like(v), v)
        s = torch.where(skip_m, torch.zeros_like(s), s)
        t = torch.where(skip_m, torch.zeros_like(t), t)
        rho_prev = torch.where(skip, one, rho)
        alpha = torch.where(skip, one, alpha_new)
        omega = torch.where(skip, one, omega_new)
        iterations[index] += 1
        breakdowns[index] += skip.to(torch.int64)
        r_norm = _norms(r)
        done = r_norm <= tol_act
        if bool(done.any().item()):
            done_idx = index[done]
            x_full[done_idx] = x[done]
            keep = ~done
            if not bool(keep.any().item()):
                index = index[:0]
                break
            index = index[keep]
            b_act = b_act[keep]
            tol_act = tol_act[keep]
            x = x[keep]
            r = r[keep]
            r_tilde = r_tilde[keep]
            p = p[keep]
            v = v[keep]
            s = s[keep]
            t = t[keep]
            rho_prev = rho_prev[keep]
            alpha = alpha[keep]
            omega = omega[keep]
            one = torch.ones(int(index.numel()), dtype=dtype, device=device)
    if int(index.numel()) > 0:
        x_full[index] = x
    return x_full, iterations, breakdowns


def mixed_bistabcg_batch_torch(b: torch.Tensor, build_operator, *,
                               low_dtype=None, high_dtype=None,
                               tol: float = 1e-8, if_rtol: bool = True,
                               max_iter: int = 2000,
                               chunk: int = DEFAULT_MIXED_CHUNK, x0=None,
                               verbose: bool = False):
    """Torch reference for upstream ``pyqcu.torch.solver.mixed_bistabcg_batch``:
    batched mixed-precision BiCGStab over leading ``[B, ...]`` axis with
    per-column sloppy/high state, active-block matvec_batch calls and the same
    report fields.  Local single-rank reductions replace the one-allreduce
    collectives.  Initial already-converged columns record
    ``stop_reasons[i] = "zero_or_initial"`` by index."""
    high = high_dtype if high_dtype is not None else b.dtype
    low = low_dtype if low_dtype is not None else torch.complex64
    if int(chunk) < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    if int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if b.ndim < 2:
        raise ValueError("mixed_bistabcg_batch_torch expects [B, ...] fields")
    batch = int(b.shape[0])
    op_low = build_operator(low)
    op_high = build_operator(high)
    if (not callable(getattr(op_low, "matvec_batch", None)) or
            not callable(getattr(op_high, "matvec_batch", None))):
        raise RuntimeError(
            "mixed_bistabcg_batch_torch requires operators with matvec_batch")
    b_high = b.to(high)
    b_low = b.to(low)
    x_high = (x0.to(high).clone() if x0 is not None
              else torch.zeros_like(b_high))
    b_norm = torch.sqrt(torch.clamp(batch_norm2_torch(b_high), min=0.0))
    target = (b_norm * float(tol)) if if_rtol else torch.full_like(
        b_norm, float(tol))
    device = b.device
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    refreshes = torch.zeros(batch, dtype=torch.int64, device=device)
    sloppy_iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    high_fallbacks = torch.zeros(batch, dtype=torch.int64, device=device)
    converged = torch.zeros(batch, dtype=torch.bool, device=device)
    stop_reasons = ["iteration_limit"] * batch
    r_high = b_high - op_high.matvec_batch(x_high)
    r_norm = torch.sqrt(torch.clamp(batch_norm2_torch(r_high), min=0.0))
    initial_norm = r_norm.clone()
    prev_norm = r_norm.clone()
    done0 = r_norm <= target
    converged = done0.clone()
    for i, flag in enumerate(done0.tolist()):
        if flag:
            stop_reasons[i] = "zero_or_initial"
    active = ~done0
    while bool(active.any().item()) and int(iterations.max().item()) < int(max_iter):
        index = torch.arange(batch, device=device)[active]
        remaining = int(max_iter) - iterations[index]
        keep_budget = remaining > 0
        if not bool(keep_budget.any().item()):
            break
        drop_index = index[~keep_budget]
        if int(drop_index.numel()) > 0:
            active[drop_index] = False
            for value in drop_index.tolist():
                stop_reasons[int(value)] = "iteration_limit"
        index = index[keep_budget]
        if int(index.numel()) == 0:
            break
        a = int(index.numel())
        run = min(int(chunk), int((int(max_iter) - iterations[index]).min().item()))
        if run <= 0:
            active[index] = False
            continue
        b_high_a = b_high[index]
        b_low_a = b_low[index]
        x_high_a = x_high[index]
        target_a = target[index]
        x_low_start = x_high_a.to(low)
        x_low_new, low_iters, low_break = _batched_bicgstab_torch(
            op_low.matvec_batch, b_low_a, torch.zeros_like(target_a),
            run, x0=x_low_start)
        delta = (x_low_new - x_low_start).to(high)
        x_high_a = x_high_a + delta
        iterations[index] += low_iters
        sloppy_iterations[index] += low_iters
        r_high_a = b_high_a - op_high.matvec_batch(x_high_a)
        r_norm_a = torch.sqrt(torch.clamp(batch_norm2_torch(r_high_a), min=0.0))
        refreshes[index] += 1
        done = r_norm_a <= target_a
        improvement = prev_norm[index] / torch.clamp(r_norm_a, min=1e-300)
        handover = (~done) & (
            (r_norm_a <= 1e-6 * b_norm[index]) |
            (improvement < 1.1) |
            (low_break > 0))
        if bool(handover.any().item()):
            hidx = torch.arange(a, device=device)[handover]
            high_fallbacks[index[hidx]] += 1
            remaining_a = int(max_iter) - iterations[index[hidx]]
            positive = remaining_a > 0
            hidx = hidx[positive]
            remaining_a = remaining_a[positive]
            if int(hidx.numel()) > 0:
                x_high_h, hi_iters, _hi_break = _batched_bicgstab_torch(
                    op_high.matvec_batch, b_high_a[hidx],
                    target_a[hidx], int(remaining_a.max().item()),
                    x0=x_high_a[hidx])
                x_high_a[hidx] = x_high_h
                iterations[index[hidx]] += hi_iters
                r_high_a = b_high_a - op_high.matvec_batch(x_high_a)
                r_norm_a = torch.sqrt(torch.clamp(
                    batch_norm2_torch(r_high_a), min=0.0))
                done = r_norm_a <= target_a
        x_high[index] = x_high_a
        for local_i, global_i in enumerate(index.tolist()):
            if bool(done[local_i].item()):
                converged[int(global_i)] = True
                active[int(global_i)] = False
                stop_reasons[int(global_i)] = "native_tolerance"
            elif int(iterations[int(global_i)].item()) >= int(max_iter):
                active[int(global_i)] = False
                stop_reasons[int(global_i)] = "iteration_limit"
        prev_norm[index] = r_norm_a
        if verbose:
            print(f"PYQSW::TORCH_BACKEND::MIXED_BISTABCG_BATCH:\n active={a} "
                  f"chunk={run} max_residual="
                  f"{float(r_norm_a.max().item()):.6e}")
    r_final = b_high - op_high.matvec_batch(x_high)
    final_norm = torch.sqrt(torch.clamp(batch_norm2_torch(r_final), min=0.0))
    relative = torch.where(
        b_norm > 0.0, final_norm / torch.clamp(b_norm, min=1e-300),
        torch.where(final_norm == 0.0, torch.zeros_like(final_norm),
                    torch.full_like(final_norm, float("inf"))))
    report = {
        "solver": "mixed_bistabcg_batch",
        "low_dtype": str(low),
        "high_dtype": str(high),
        "chunk": int(chunk),
        "iterations": [int(v) for v in iterations.tolist()],
        "sloppy_iterations": [int(v) for v in sloppy_iterations.tolist()],
        "refreshes": [int(v) for v in refreshes.tolist()],
        "high_fallbacks": [int(v) for v in high_fallbacks.tolist()],
        "converged": [bool(v) for v in converged.tolist()],
        "stop_reasons": stop_reasons,
        "true_residuals": [float(v) for v in final_norm.tolist()],
        "relative_true_residuals": [float(v) for v in relative.tolist()],
        "initial_residuals": [float(v) for v in initial_norm.tolist()],
    }
    return x_high, report


def local_orthogonalize_torch(null_vecs: torch.Tensor,
                              coarse_lat_size=(2, 2, 2, 2),
                              normalize: bool = True,
                              verbose: bool = False) -> torch.Tensor:
    """Torch reference for upstream ``pyqcu.torch.tools.local_orthogonalize``:
    block-local CGS2 orthonormalization of null vectors shaped
    ``[E, e, X*x, Y*y, Z*z, T*t]`` into the blocked ``[E, e, ...]`` layout."""
    assert null_vecs.ndim == 6, \
        "PYQSW::TORCH_BACKEND::ORTHO:\n Expected [E,e,X*x,Y*y,Z*z,T*t]"
    E, e, Xx, Yy, Zz, Tt = null_vecs.shape
    X, Y, Z, T = [int(v) for v in coarse_lat_size]
    assert Xx % X == 0 and Yy % Y == 0 and Zz % Z == 0 and Tt % T == 0, \
        "PYQSW::TORCH_BACKEND::ORTHO:\n extents must be divisible by coarse factors"
    x, y, z, t = Xx // X, Yy // Y, Zz // Z, Tt // T
    local_dim = e * x * y * z * t
    if E > local_dim:
        raise ValueError(
            f"PYQSW::TORCH_BACKEND::ORTHO:\n E={E} exceeds local_dim={local_dim}")
    v = null_vecs.reshape(E, e, X, x, Y, y, Z, z, T, t).clone()
    v = v.permute(2, 4, 6, 8, 0, 1, 3, 5, 7, 9).contiguous()
    n_blocks = X * Y * Z * T
    v = v.view(n_blocks, E, local_dim)
    A = v.transpose(-2, -1)
    Q = torch.zeros_like(A)
    for column in range(int(E)):
        vector = A[..., column]
        if column:
            previous = Q[..., :column]
            for _ in range(2):
                coefficients = torch.matmul(
                    previous.conj().transpose(-2, -1),
                    vector.unsqueeze(-1)).squeeze(-1)
                vector = vector - torch.matmul(
                    previous, coefficients.unsqueeze(-1)).squeeze(-1)
        column_norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
        real_dtype = vector.real.dtype
        threshold = torch.finfo(real_dtype).eps * max(1, local_dim)
        if bool((column_norm <= threshold).any()) or not bool(
                torch.isfinite(column_norm).all()):
            raise ValueError(
                "PYQSW::TORCH_BACKEND::ORTHO:\n linearly dependent or "
                "non-finite null-vector block")
        if normalize:
            Q[..., column] = vector / column_norm
        else:
            Q[..., column] = vector
    Q = Q.view(X, Y, Z, T, e, x, y, z, t, E)
    Q = Q.permute(9, 4, 0, 5, 1, 6, 2, 7, 3, 8).contiguous()
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::ORTHO:\n [local_orthogonalize] "
              f"in={tuple(null_vecs.shape)}, coarse_lat_size="
              f"(X,Y,Z,T)={(X, Y, Z, T)}, (x,y,z,t)={(x, y, z, t)}, "
              f"local_dim={local_dim}, n_blocks={n_blocks}, method=CGS2")
    return Q


def restrict_torch(local_ortho_null_vecs: torch.Tensor,
                   fine_vec: torch.Tensor) -> torch.Tensor:
    """Galerkin restriction ``R = P^H`` from fine ``[e, Xx, Yy, Zz, Tt]`` to
    coarse ``[E, X, Y, Z, T]`` (upstream ``pyqcu.torch.tools.restrict``)."""
    dtype = fine_vec.dtype
    device = fine_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    if dtype != _dtype or device != _device:
        fine_vec = fine_vec.to(dtype=_dtype, device=_device)
    shape = local_ortho_null_vecs.shape
    _fine_vec = fine_vec.reshape(shape[1:])
    return torch.einsum(
        "EeXxYyZzTt,eXxYyZzTt->EXYZT",
        local_ortho_null_vecs.conj(), _fine_vec).to(dtype=dtype, device=device)


def prolong_torch(local_ortho_null_vecs: torch.Tensor,
                  coarse_vec: torch.Tensor) -> torch.Tensor:
    """Galerkin prolongation ``P`` back to the flattened fine ``[e, ...]``
    layout (upstream ``pyqcu.torch.tools.prolong``)."""
    dtype = coarse_vec.dtype
    device = coarse_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    if dtype != _dtype or device != _device:
        coarse_vec = coarse_vec.to(dtype=_dtype, device=_device)
    shape = local_ortho_null_vecs.shape
    _coarse_vec = coarse_vec.reshape(shape[0:1] + shape[-8:][::2])
    return torch.einsum(
        "EeXxYyZzTt,EXYZT->eXxYyZzTt",
        local_ortho_null_vecs, _coarse_vec).reshape(
            [shape[1], shape[-8] * shape[-7], shape[-6] * shape[-5],
             shape[-4] * shape[-3], shape[-2] * shape[-1]]).to(
                 dtype=dtype, device=device)


def restrict_batch_torch(local_ortho_null_vecs: torch.Tensor,
                         fine_vec: torch.Tensor) -> torch.Tensor:
    """Batched Galerkin restriction on ``[B, e, Xf, Yf, Zf, Tf]`` fields."""
    shape = local_ortho_null_vecs.shape
    expected_fine = (
        int(shape[1]), int(shape[2]) * int(shape[3]),
        int(shape[4]) * int(shape[5]), int(shape[6]) * int(shape[7]),
        int(shape[8]) * int(shape[9]))
    if (fine_vec.ndim != 6 or
            tuple(int(v) for v in fine_vec.shape[1:]) != expected_fine):
        raise ValueError(
            f"restrict_batch_torch expects fine_vec [B, e, Xf, Yf, Zf, Tf]="
            f"{expected_fine}, got {tuple(fine_vec.shape)}")
    dtype = fine_vec.dtype
    device = fine_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    work = fine_vec
    if dtype != _dtype or device != _device:
        work = work.to(dtype=_dtype, device=_device)
    batch = int(work.shape[0])
    flat = work.reshape(batch, *shape[1:])
    out = torch.einsum("EeXxYyZzTt,beXxYyZzTt->bEXYZT",
                       local_ortho_null_vecs.conj(), flat)
    return out.to(dtype=dtype, device=device)


def prolong_batch_torch(local_ortho_null_vecs: torch.Tensor,
                        coarse_vec: torch.Tensor) -> torch.Tensor:
    """Batched Galerkin prolongation on ``[B, E, Xc, Yc, Zc, Tc]`` fields."""
    shape = local_ortho_null_vecs.shape
    batch = int(coarse_vec.shape[0])
    E = int(shape[0])
    expected = (batch, E, int(shape[2]), int(shape[4]),
                int(shape[6]), int(shape[8]))
    if tuple(int(v) for v in coarse_vec.shape) != expected:
        raise ValueError(
            f"prolong_batch_torch coarse shape {tuple(coarse_vec.shape)} != "
            f"{expected}")
    dtype = coarse_vec.dtype
    device = coarse_vec.device
    _dtype = local_ortho_null_vecs.dtype
    _device = local_ortho_null_vecs.device
    work = coarse_vec
    if dtype != _dtype or device != _device:
        work = work.to(dtype=_dtype, device=_device)
    out = torch.einsum("EeXxYyZzTt,bEXYZT->beXxYyZzTt",
                       local_ortho_null_vecs, work)
    return out.reshape(batch, int(shape[1]),
                       int(shape[2] * shape[3]),
                       int(shape[4] * shape[5]),
                       int(shape[6] * shape[7]),
                       int(shape[8] * shape[9])).to(dtype=dtype, device=device)


def block_norm_many_torch(a: torch.Tensor):
    """Per-block 2-norms from the diagonal of the Gram matrix."""
    diagonal = torch.diagonal(block_vdot_torch(a, a)).real.clamp(min=0.0)
    return tuple(float(torch.sqrt(value).item()) for value in diagonal.reshape(-1))


def _mixed_mg_mr_smooth(operator, x, b, steps, residual=None):
    count = max(0, int(steps))
    if count == 0:
        return x
    current = b if residual is None else residual
    for _ in range(count):
        image = operator.matvec(current)
        denominator = _vdot_compat(image.reshape(-1), image.reshape(-1))
        magnitude = float(torch.abs(denominator).item())
        if magnitude < 1e-30:
            break
        alpha = _vdot_compat(current.reshape(-1),
                           image.reshape(-1)) / denominator
        x = x + alpha * current
        current = current - alpha * image
    return x


def _mixed_mg_coarse_mr_solve(operator, b, steps):
    x = torch.zeros_like(b)
    residual = b.clone()
    for _ in range(max(0, int(steps))):
        image = operator.matvec(residual)
        denominator = _vdot_compat(image.reshape(-1), image.reshape(-1))
        magnitude = float(torch.abs(denominator).item())
        if magnitude < 1e-30:
            break
        alpha = _vdot_compat(residual.reshape(-1),
                           image.reshape(-1)) / denominator
        x = x + alpha * residual
        residual = residual - alpha * image
    return x


class MixedPrecisionVCycle_torch:
    """Torch reference for upstream ``pyqcu.torch.solver.MixedPrecisionVCycle``:
    fixed-cost MR pre/post V-cycle on a Legacy-like hierarchy with
    ``num_level/op_list/lonv_list/dtype_list/device_list`` duck-typed
    attributes.  Casts the outer residual into the hierarchy precision and
    returns the correction in the caller precision."""

    def __init__(self, multigrid, *, nu_pre: int = 2, nu_post: int = 2,
                 coarse_iters: int = 8, verbose: bool = False):
        if int(getattr(multigrid, "num_level", 0)) < 2:
            raise ValueError(
                "MixedPrecisionVCycle_torch needs a hierarchy with at least "
                "two levels; build with levels>=2 and call init()")
        if bool(getattr(multigrid, "support_parity", False)):
            raise ValueError(
                "MixedPrecisionVCycle_torch requires support_parity=False: the "
                "Torch parity hierarchy is broken for levels>=2")
        self.multigrid = multigrid
        self.nu_pre = int(nu_pre)
        self.nu_post = int(nu_post)
        self.coarse_iters = int(coarse_iters)
        self.verbose = bool(verbose)
        self.dtype = multigrid.dtype_list[0]
        self.device = multigrid.device_list[0]
        self.fine_operator = multigrid.op_list[0]
        self.coarse_operator = multigrid.op_list[1]
        self.null_vectors = multigrid.lonv_list[0]
        self.applications = 0
        self.seconds = 0.0

    def apply(self, residual):
        from time import perf_counter
        started = perf_counter()
        outer_dtype = residual.dtype
        b = residual.to(dtype=self.dtype, device=self.device)
        x = torch.zeros_like(b)
        x = _mixed_mg_mr_smooth(self.fine_operator, x, b, self.nu_pre,
                                residual=b)
        coarse_rhs = restrict_torch(
            self.null_vectors,
            (b - self.fine_operator.matvec(x)).to(dtype=self.dtype))
        coarse_error = _mixed_mg_coarse_mr_solve(
            self.coarse_operator, coarse_rhs, self.coarse_iters)
        correct = prolong_torch(self.null_vectors, coarse_error).to(
            dtype=self.dtype)
        x = x + correct.reshape(x.shape)
        if self.nu_post > 0:
            post_residual = b - self.fine_operator.matvec(x)
            x = _mixed_mg_mr_smooth(self.fine_operator, x, b, self.nu_post,
                                    residual=post_residual)
        self.applications += 1
        self.seconds += perf_counter() - started
        return x.to(dtype=outer_dtype, device=residual.device)


class LegacyCyclePreconditioner_torch:
    """Torch reference for upstream ``LegacyCyclePreconditioner``: adaptive
    Legacy cycle used as a flexible preconditioner over a duck-typed hierarchy
    exposing ``cycle()``/``levels_back()``/``b_list``/``tol``/``max_iter``."""

    def __init__(self, multigrid, *, inner_tol: float = 0.6,
                 inner_iter: int = 4):
        if int(getattr(multigrid, "num_level", 0)) < 2:
            raise ValueError(
                "LegacyCyclePreconditioner_torch needs a hierarchy with at "
                "least two levels; build with levels>=2 and call init()")
        if bool(getattr(multigrid, "support_parity", False)):
            raise ValueError(
                "LegacyCyclePreconditioner_torch requires support_parity=False")
        self.multigrid = multigrid
        self.inner_tol = float(inner_tol)
        self.inner_iter = int(inner_iter)
        self.dtype = multigrid.dtype_list[0]
        self.device = multigrid.device_list[0]
        self.applications = 0
        self.seconds = 0.0

    def apply(self, residual):
        from time import perf_counter
        started = perf_counter()
        outer_dtype = residual.dtype
        field = residual.to(dtype=self.dtype, device=self.device)
        flat = (field.reshape([12] + list(field.shape)[2:])
                if field.ndim == 6 and field.shape[0] == 4
                and field.shape[1] == 3 else field)
        self.multigrid.tol = self.inner_tol
        self.multigrid.max_iter = self.inner_iter
        self.multigrid.b_list[0] = flat.contiguous().clone()
        self.multigrid._warm_x0 = None
        self.multigrid.levels_back()
        self.multigrid.convergence_history.clear()
        self.multigrid.convergence_tol = 0
        correction = self.multigrid.cycle()
        self.applications += 1
        self.seconds += perf_counter() - started
        return correction.reshape(residual.shape).to(dtype=outer_dtype)


_LAPLACIAN_LOWEST_ALIASES = (
    "lowest", "smallest", "sr", "smallest_real", "quda_spectrum_sr_eig",
    "sm", "smallest_magnitude", "quda_spectrum_sm_eig")
_LAPLACIAN_HIGHEST_ALIASES = (
    "highest", "largest", "lr", "largest_real", "quda_spectrum_lr_eig",
    "lm", "largest_magnitude", "quda_spectrum_lm_eig")
_LAPLACIAN_IMAGINARY_ALIASES = (
    "li", "si", "largest_imaginary", "smallest_imaginary",
    "quda_spectrum_li_eig", "quda_spectrum_si_eig")


def _normalize_spectrum_torch(spectrum: str) -> str:
    token = str(spectrum).strip().lower().replace("-", "_").replace(" ", "_")
    if token in _LAPLACIAN_LOWEST_ALIASES:
        return "lowest"
    if token in _LAPLACIAN_HIGHEST_ALIASES:
        return "highest"
    if token in _LAPLACIAN_IMAGINARY_ALIASES:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n spectrum="
            f"{spectrum!r} (LI/SI) is degenerate for the real Hermitian "
            "gauge-Laplacian spectrum; use 'lowest'/'highest'")
    raise ValueError(
        "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n spectrum="
        f"{spectrum!r} unsupported; use 'lowest'/'highest' (SR/LR/SM/LM)")


def _resolve_lanczos_field_torch(lattice, dtype, device, seed):
    if lattice is None:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n lattice or v0 required")
    if isinstance(lattice, int):
        extents = (3, int(lattice), int(lattice), int(lattice))
    else:
        extents = tuple(int(item) for item in lattice)
        if len(extents) == 3:
            extents = (3,) + extents
        elif len(extents) != 4:
            raise ValueError(
                "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n lattice must be "
                "int / [Lx,Ly,Lz] / [3,Lx,Ly,Lz]")
    if extents[0] != 3:
        raise ValueError(
            f"PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n color extent must be 3, "
            f"got {extents[0]}")
    out_dtype = torch.complex128 if dtype is None else dtype
    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
    field = torch.randn(tuple(extents), dtype=out_dtype, generator=generator)
    if device is not None:
        field = field.to(device)
    return field


def _plain_lanczos_lowest_torch(matvec, v0, *, max_iter: int, tol: float,
                                atol=None, verbose: bool = False):
    """Single-vector three-term-recurrence Lanczos (lowest pair only), with
    final independent true-residual verification (upstream helper)."""
    if v0 is None:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::PLAINLANCZOS:\n v0 is required")
    v = v0 / torch.linalg.vector_norm(v0.reshape(-1))
    basis = [v]
    alphas = []
    betas = []
    n_mv = 1

    def _ritz():
        m = len(alphas)
        matrix = torch.zeros((m, m), dtype=torch.float64)
        for i in range(m):
            matrix[i, i] = float(alphas[i])
            if i + 1 < m:
                matrix[i, i + 1] = float(betas[i])
                matrix[i + 1, i] = float(betas[i])
        theta, vectors = torch.linalg.eigh(matrix)
        return float(theta[0]), vectors[:, :1].cpu().numpy()

    def _combine(vectors):
        coeff = vectors[:, 0]
        out = basis[0] * float(coeff[0])
        for i in range(1, len(alphas)):
            out = out + float(coeff[i]) * basis[i]
        return out

    def _threshold(lam: float, factor: float) -> float:
        rel = factor * tol * max(abs(lam), 1e-30)
        return rel if atol is None else max(rel, float(atol))

    for j in range(int(max_iter)):
        w = matvec(basis[-1])
        n_mv += 1
        alpha = float(_vdot_compat(basis[-1].reshape(-1),
                                 w.reshape(-1)).real.item())
        alphas.append(alpha)
        w = w - alpha * basis[-1]
        if j > 0:
            w = w - betas[-1] * basis[-2]
        beta = float(torch.linalg.vector_norm(w.reshape(-1)).item())
        betas.append(beta)
        if beta < 1e-14:
            break
        basis.append(w / beta)
        if (j + 1) % 10 == 0 and len(alphas) >= 5:
            lam, vectors = _ritz()
            estimate = abs(beta * float(vectors[-1, 0]))
            if verbose and ((j + 1) % 50 == 0 or
                            estimate <= _threshold(lam, 1.0)):
                print(f"PYQSW::TORCH_BACKEND::PLAINLANCZOS:\n mv={n_mv} "
                      f"lambda={lam:.12e} est_res={estimate:.3e}")
            if estimate <= _threshold(lam, 1.0):
                vec = _combine(vectors)
                true_res = float(torch.linalg.vector_norm(
                    (matvec(vec) - lam * vec).reshape(-1)).item())
                n_mv += 1
                if true_res <= _threshold(lam, 100.0):
                    return ([lam], [vec],
                            {"matvecs": n_mv, "iterations": j + 2})
    if not alphas:
        raise RuntimeError(
            "PYQSW::TORCH_BACKEND::PLAINLANCZOS:\n no Lanczos steps ran")
    lam, vectors = _ritz()
    vec = _combine(vectors)
    return ([lam], [vec],
            {"matvecs": n_mv + 1, "iterations": len(alphas)})


def laplacian_eigenpairs_torch(*, n_conv: int = 1, ncv: int = 32,
                               tol: float = 1e-8, atol: float | None = 1e-8,
                               spectrum: str = "lowest",
                               boundary_phase=None, backend: str = "reference",
                               gauge=None, device=None, dtype=None,
                               lattice=None, v0=None, seed=None,
                               max_iter: int = 400, deflation_shift=None,
                               mpi_mode: str = "auto", verbose: bool = True,
                               method: str = "tr_lanczos"):
    """Torch reference for upstream ``pyqcu.torch.solver.laplacian_eigenpairs``
    on the single-rank reference backend: lowest/highest eigenpairs of the
    periodic/antiperiodic 3D color Laplacian via thick-restart Lanczos or the
    three-term plain Lanczos (``n_conv == 1``), with explicit deflation for
    multiplicity and Gram-Schmidt reorthonormalization.  Returns
    ``(evals, evecs, info)`` with the same snake_case/CamelCase info keys."""
    import warnings
    if int(n_conv) < 1:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n n_conv must be >= 1")
    n_conv = int(n_conv)
    if int(ncv) < 4:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n ncv must be >= 4")
    if v0 is None and lattice is None:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n lattice or v0 required")
    if atol is None:
        warnings.warn(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN: atol=None restores the pure "
            "relative criterion; the periodic Laplacian zero mode may stall or "
            "carry O(eps) sign noise unless atol is passed.",
            RuntimeWarning, stacklevel=2)
    method_token = str(method).strip().lower()
    if method_token not in ("tr_lanczos", "plain"):
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n method must be "
            "'tr_lanczos' or 'plain'")
    if method_token == "plain" and int(n_conv) != 1:
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n method='plain' supports "
            "only n_conv == 1")
    if str(backend) != "reference":
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n single-rank torch "
            "reference supports backend='reference' only")
    mpi_mode_token = str(mpi_mode).strip().lower()
    if mpi_mode_token not in ("auto", "replicated", "strict"):
        raise ValueError(
            "PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n mpi_mode must be "
            "auto/replicated/strict")
    if mpi_mode_token == "auto":
        mpi_mode_token = "strict"
    spectrum_token = _normalize_spectrum_torch(spectrum)
    sign = 1.0 if spectrum_token == "lowest" else -1.0
    start = v0 if v0 is not None else _resolve_lanczos_field_torch(
        lattice, dtype, device, seed)
    if dtype is not None and start.dtype != dtype:
        start = start.to(dtype)
    if device is not None and getattr(start, "device", None) != device:
        start = start.to(device)

    def _raw_matvec(x):
        return laplacian_torch(x, boundary_phase=(
            (1, 1, 1, 1) if boundary_phase is None else tuple(boundary_phase)))

    counters = {"matvecs": 0, "lanczos": 0}

    def base_matvec(x):
        counters["matvecs"] += 1
        out = _raw_matvec(x)
        return out if sign > 0.0 else -out

    if n_conv > 1:
        if deflation_shift is not None:
            sigma = float(deflation_shift)
        else:
            v = start / torch.linalg.vector_norm(start.reshape(-1))
            estimate = 0.0
            for _ in range(24):
                w = base_matvec(v)
                norm_w = float(torch.linalg.vector_norm(w.reshape(-1)).item())
                if norm_w == 0.0:
                    break
                v = w / norm_w
                estimate = norm_w
            sigma = 4.0 * abs(estimate) + 1.0
    else:
        sigma = 0.0
    kept = []
    evals = []

    def deflated_matvec(x):
        out = base_matvec(x)
        if kept:
            for u in kept:
                out = out + sigma * _vdot_compat(
                    u.reshape(-1), x.reshape(-1)) * u
        return out

    def orthonormalize(x):
        y = x
        for _ in range(2):
            for u in kept:
                y = y - _vdot_compat(u.reshape(-1), y.reshape(-1)) * u
        return y / torch.linalg.vector_norm(y.reshape(-1))

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed) + 977)
    for index in range(n_conv):
        if index == 0:
            start_i = start
        else:
            start_i = torch.randn(tuple(start.shape), dtype=start.dtype,
                                  generator=generator)
            if start.device.type != "cpu":
                start_i = start_i.to(start.device)
            start_i = orthonormalize(start_i)
        counters["lanczos"] += 1
        if method_token == "plain":
            theta, ritz, _plain_info = _plain_lanczos_lowest_torch(
                deflated_matvec, start_i, max_iter=int(max_iter),
                tol=float(tol), atol=atol, verbose=verbose)
        else:
            theta, ritz = tr_lanczos_torch(
                matvec=deflated_matvec, v0=start_i, ncv=int(ncv), k=1,
                tol=float(tol), max_iter=int(max_iter),
                verbose=verbose, atol=atol)
        lam = float(theta[0])
        vec = orthonormalize(ritz[0])
        kept.append(vec)
        evals.append(-lam if sign < 0.0 else lam)
        if verbose:
            print(f"PYQSW::TORCH_BACKEND::LAPLACIENEIGEN:\n pair "
                  f"{index + 1}/{n_conv} lambda={evals[-1]:.12e} "
                  f"matvecs={counters['matvecs']}")
    order = sorted(range(len(evals)), key=lambda i: evals[i],
                   reverse=(spectrum_token == "highest"))
    evals = [evals[i] for i in order]
    evecs = [kept[i] for i in order]
    true_residuals = []
    for lam, vec in zip(evals, evecs):
        residual = _raw_matvec(vec) - lam * vec
        counters["matvecs"] += 1
        true_residuals.append(float(
            torch.linalg.vector_norm(residual.reshape(-1)).item()))
    ortho_error = 0.0
    for i in range(len(evecs)):
        for j in range(len(evecs)):
            overlap = abs(complex(_vdot_compat(
                evecs[i].reshape(-1), evecs[j].reshape(-1)).item()))
            target = 1.0 if i == j else 0.0
            ortho_error = max(ortho_error, abs(overlap - target))

    def gate(lam):
        relative = float(tol) * max(abs(lam), 1e-30)
        return relative if atol is None else max(relative, float(atol))

    converged = all(res <= gate(lam)
                    for res, lam in zip(true_residuals, evals))
    reduction_mpi_mode = ("strict" if mpi_mode_token == "strict" else "single")
    info = {
        "converged": bool(converged),
        "iterations": int(counters["matvecs"]),
        "true_residuals": true_residuals,
        "status": "converged" if converged else "not_converged",
        "orthonormality_error": float(ortho_error),
        "spectrum": spectrum_token,
        "backend": str(backend),
        "n_conv": n_conv,
        "ncv": int(ncv),
        "tol": float(tol),
        "atol": None if atol is None else float(atol),
        "deflation_shift": float(sigma),
        "matvecs_lanczos": int(counters["matvecs"]),
        "max_iter": int(max_iter),
        "mpi_mode": reduction_mpi_mode,
        "mpi_size": 1,
        "mpi_local_reductions": False,
    }
    info["Converged"] = info["converged"]
    info["Iterations"] = info["iterations"]
    info["TrueResiduals"] = list(info["true_residuals"])
    return evals, evecs, info


def Eexyzt_exyzt2Exyzt_torch(Eexyzt: torch.Tensor,
                             exyzt: torch.Tensor) -> torch.Tensor:
    """Torch reference for upstream ``pyqcu.torch.tools.Eexyzt_exyzt2Exyzt``:
    on-site contraction ``Eexyzt@exyzt -> Exyzt`` with matching-dtype check."""
    if Eexyzt.dtype != exyzt.dtype:
        raise TypeError(
            f"Operand dtypes must match: got {Eexyzt.dtype} and {exyzt.dtype}.")
    return torch.einsum("Eexyzt,exyzt->Exyzt", Eexyzt, exyzt)


def wuppertal_smear_torch(src: torch.Tensor, U: torch.Tensor,
                          rho: float = 4.0, nstep: int = 40,
                          support_parallel: bool = False,
                          verbose: bool = False) -> torch.Tensor:
    """Torch reference for upstream ``pyqcu.torch.smear.wuppertal_smear`` on
    a single rank: spatial 3D Wuppertal Gaussian smearing on fermion fields
    ``src [4,3,Lx,Ly,Lz,Lt]`` with fixed gauge ``U [3,3,4,Lx,Ly,Lt]``
    (``sigma = rho^2/(4*nstep)``, Chroma/QUDA convention).  The gauge/field
    halos stay periodic rolls; ``support_parallel`` is accepted for API parity
    but MPI halo exchange is not implemented in this single-rank reference."""
    assert src.ndim == 6 and src.shape[0] == 4 and src.shape[1] == 3, \
        "PYQSW::SMEAR::WUPPERTAL:\n src must be [4,3,Lx,Ly,Lz,Lt]"
    assert nstep >= 1, \
        "PYQSW::SMEAR::WUPPERTAL:\n nstep must be >= 1"
    sigma = rho * rho / (4.0 * nstep)
    wards = (-4, -3, -2)
    x = src.clone()
    for step in range(int(nstep)):
        acc = torch.zeros_like(x)
        for mu in range(3):
            w = wards[mu]
            U_mu = U[:, :, mu]
            x_plus = torch.roll(x, -1, w)
            V = U_mu.conj().permute(1, 0, *range(2, U_mu.ndim))
            V_roll = torch.roll(V, 1, w)
            x_minus = torch.roll(x, 1, w)
            acc = acc + torch.einsum("abxyzt,mbxyzt->maxyzt", U_mu, x_plus)
            acc = acc + torch.einsum("abxyzt,mbxyzt->maxyzt", V_roll, x_minus)
        x = (1.0 - 6.0 * sigma) * x + sigma * acc
        if verbose:
            print(f"PYQSW::SMEAR::WUPPERTAL:\n step {step}: "
                  f"norm={float(torch.linalg.vector_norm(x).item())}")
    return x


PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
SIGN = [1, -1]


def vdot_torch(a: torch.Tensor, b: torch.Tensor):
    """Reference for upstream ``pyqcu.torch.tools.vdot``: conjugated inner
    product, globally Allreduced when a distributed roll context is active."""
    assert a.device == b.device, "a and b must be on the same device"
    local = _vdot_compat(a.reshape(-1), b.reshape(-1))
    if _distributed_reduction_comm_torch() is None:
        return local
    return _allreduce_tensor_torch(local.reshape(1))[0]


def vdot_many_torch(pairs):
    """Independent inner products as a tuple of scalar tensors; one stacked
    Allreduce for all pairs when a distributed context is active (upstream
    ``vdot_many`` batched-reduction path)."""
    items = tuple(pairs)
    if not items:
        return ()
    out = []
    for pair in items:
        try:
            left, right = pair
        except (TypeError, ValueError) as exc:
            raise TypeError("vdot_many_torch entries must be (a, b) pairs") from exc
        if left.device != right.device:
            raise ValueError("vdot_many a/b must be on the same device")
        out.append(_vdot_compat(left.reshape(-1), right.reshape(-1)))
    if _distributed_reduction_comm_torch() is None:
        return tuple(out)
    if any(v.device != out[0].device or v.dtype != out[0].dtype
           for v in out[1:]):
        raise ValueError(
            "batched reduction scalars must share device/dtype")
    reduced = _allreduce_tensor_torch(torch.stack(out))
    return tuple(reduced[index] for index in range(len(out)))


def norm_torch(a: torch.Tensor) -> float:
    """Local reference for upstream ``pyqcu.torch.tools.norm``."""
    return float(torch.sqrt(vdot_torch(a, a).real).item())


def norm_many_torch(values):
    """Local reference for ``norm_many``: independent norms as a float tuple."""
    items = tuple(values)
    if not items:
        return ()
    squared = vdot_many_torch(tuple((value, value) for value in items))
    return tuple(float(torch.sqrt(value.real).item()) for value in squared)


def apply_stencil_torch(hop_nn, hop_diag, sit, v_c):
    """Local single-rank reference for upstream ``pyqcu.torch.tools.apply_stencil``:
    apply the 33-tensor coarse-grid operator A_c = P^H S P to an unbatched
    ``[e, X, Y, Z, T]`` or batched ``[B, e, X, Y, Z, T]`` field (periodic
    rolls replace distributed halo exchange on one rank)."""
    batched = v_c.ndim == 6
    space_offset = 2 if batched else 1
    if batched:
        out = torch.einsum("EeXYZT,beXYZT->bEXYZT", sit, v_c).clone()
    else:
        out = torch.einsum("EeXYZT,eXYZT->EXYZT", sit, v_c).clone()
    dims = tuple(space_offset + axis for axis in range(4))
    for d in range(4):
        fwd = roll(v_c, shifts=-1, dims=space_offset + d)
        bwd = roll(v_c, shifts=1, dims=space_offset + d)
        if batched:
            out = out + torch.einsum("EeXYZT,beXYZT->bEXYZT",
                                     hop_nn[0, d], fwd)
            out = out + torch.einsum("EeXYZT,beXYZT->bEXYZT",
                                     hop_nn[1, d], bwd)
        else:
            out = out + torch.einsum("EeXYZT,eXYZT->EXYZT",
                                     hop_nn[0, d], fwd)
            out = out + torch.einsum("EeXYZT,eXYZT->EXYZT",
                                     hop_nn[1, d], bwd)
    for pi, (d1, d2) in enumerate(PAIRS):
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                shift = [0, 0, 0, 0]
                shift[d1] = -s1
                shift[d2] = -s2
                v_shift = roll(v_c, shifts=tuple(shift), dims=dims)
                if batched:
                    out = out + torch.einsum(
                        "EeXYZT,beXYZT->bEXYZT", hop_diag[s1i, s2i, pi],
                        v_shift)
                else:
                    out = out + torch.einsum(
                        "EeXYZT,eXYZT->EXYZT", hop_diag[s1i, s2i, pi],
                        v_shift)
    return out


class _CachedLegacyCoarseOperator:
    """Torch action of a cached 33-tensor Legacy coarse operator.

    Port of upstream ``pyqcu.torch.solver._legacy_multigrid`` helper: wraps
    cached ``hop_nn``/``hop_diag``/``sit`` tensors and applies
    ``apply_stencil_torch`` inside a distributed roll context so multi-rank
    coarse exchanges use the same halo machinery as the fine operator.
    """

    def __init__(self, hop_nn: torch.Tensor, hop_diag: torch.Tensor,
                 sitting: torch.Tensor, *, comm, process_grid,
                 local_extents):
        from types import SimpleNamespace
        self.hop_nn = hop_nn
        self.hop_diag = hop_diag
        self.sitting = SimpleNamespace(M=sitting)
        self.comm = comm
        self.process_grid = tuple(int(value) for value in process_grid)
        self.local_extents = tuple(int(value) for value in local_extents)
        self.hopping = SimpleNamespace(
            M_plus_list=[hop_nn[0, direction] for direction in range(4)],
            M_minus_list=[hop_nn[1, direction] for direction in range(4)],
        )

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        if self.comm is None:
            return apply_stencil_torch(
                self.hop_nn, self.hop_diag, self.sitting.M, src)
        with distributed_roll(
                self.comm, self.process_grid, self.local_extents):
            return apply_stencil_torch(
                self.hop_nn, self.hop_diag, self.sitting.M, src)

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        if self.comm is None:
            return apply_stencil_torch(
                self.hop_nn, self.hop_diag, self.sitting.M, src)
        with distributed_roll(
                self.comm, self.process_grid, self.local_extents):
            return apply_stencil_torch(
                self.hop_nn, self.hop_diag, self.sitting.M, src)


class _LazyGalerkinOperator:
    """Lazy coarse operator ``A_c = R A_fine P`` for a parity hierarchy.

    Port of upstream ``pyqcu.torch.solver._legacy_multigrid`` helper: level-1
    applies the odd Schur complement through prolong/compact fine matvec/
    restrict; deeper levels compose the previous lazy operator.  It is the
    correctness-first reference form before cached 33-stencil assets.
    """

    def __init__(self, fine_matvec, null_vectors, *, fine_dtype,
                 fine_device, fine_matvec_batch=None):
        self.fine_matvec = fine_matvec
        self.fine_matvec_batch = (
            fine_matvec_batch if fine_matvec_batch is not None
            else fine_matvec)
        self.null_vectors = null_vectors
        self.fine_dtype = fine_dtype
        self.fine_device = fine_device

    def matvec(self, coarse_vec):
        fine = prolong_torch(
            self.null_vectors, coarse_vec).to(
                dtype=self.fine_dtype, device=self.fine_device)
        image = self.fine_matvec(fine)
        return restrict_torch(
            self.null_vectors,
            image.to(dtype=self.null_vectors.dtype))

    def matvec_batch(self, coarse_vec):
        fine = prolong_batch_torch(
            self.null_vectors, coarse_vec).to(
                dtype=self.fine_dtype, device=self.fine_device)
        image = self.fine_matvec_batch(fine)
        return restrict_batch_torch(
            self.null_vectors,
            image.to(dtype=self.null_vectors.dtype))


def _require_coarse_extents_torch(lat_coarse_odd) -> None:
    extents = [int(value) for value in lat_coarse_odd]
    if any(value < 2 for value in extents):
        raise ValueError(
            "Legacy 33-tensor stencil requires every coarse extent >= 2; "
            f"got {extents}. An extent-1 axis is handled by the Strict builder.")


def _probe_point_fast_torch(matvec, lonv, E, ee, c_idx, sit, hop_nn,
                            hop_diag, dims):
    """Slice-based unit-vector probe for one ``(c_idx, ee)`` coupling
    (upstream ``_probe_point_fast``): local prolong fill + batch restrict over
    the at-most-33 coarse neighborhood.  Coefficient conventions match
    ``apply_stencil_torch``."""
    mv = matvec.matvec if hasattr(matvec, "matvec") else matvec
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y
    rem = c_idx % str_Y
    cy = rem // str_Z
    rem %= str_Z
    cz = rem // Tc
    ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    f = torch.zeros([e, X * x, Y * y, Z * z, T * t],
                    dtype=lonv.dtype, device=lonv.device)
    f[:, cx * x:(cx + 1) * x, cy * y:(cy + 1) * y,
      cz * z:(cz + 1) * z, ct * t:(ct + 1) * t] = \
        lonv[ee, :, cx, :, cy, :, cz, :, ct, :].reshape(e, x, y, z, t)
    dc_full = mv(f)
    pts = [(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]
        b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]
        fwd[d] = (fwd[d] + 1) % dims[d]
        pts.append(tuple(b))
        pts.append(tuple(fwd))
    for (d1, d2) in PAIRS:
        for s1 in SIGN:
            for s2 in SIGN:
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                pts.append(tuple(n))
    seen, uniq = set(), []
    for p in pts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    lonv_p = torch.stack([lonv[:, :, p[0], :, p[1], :, p[2], :, p[3], :]
                          for p in uniq])
    dc_p = torch.stack([
        dc_full[:, p[0] * x:(p[0] + 1) * x, p[1] * y:(p[1] + 1) * y,
                p[2] * z:(p[2] + 1) * z, p[3] * t:(p[3] + 1) * t]
        for p in uniq])
    dc_vals = torch.einsum("PEexyzt,Pexyzt->PE", lonv_p.conj(), dc_p)
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    sit[:, ee, cx, cy, cz, ct] = dc_by_pt[(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]
        b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]
        fwd[d] = (fwd[d] + 1) % dims[d]
        if dims[d] == 1:
            continue
        if b[d] == fwd[d]:
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = \
                0.5 * dc_by_pt[tuple(b)]
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = \
                0.5 * dc_by_pt[tuple(fwd)]
        else:
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = dc_by_pt[tuple(b)]
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = \
                dc_by_pt[tuple(fwd)]
    for pi, (d1, d2) in enumerate(PAIRS):
        targets = {}
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                key = (n[0], n[1], n[2], n[3])
                targets.setdefault(key, []).append((s1i, s2i))
        for key, combos in targets.items():
            w = 1.0 / len(combos)
            for (s1i, s2i) in combos:
                hop_diag[s1i, s2i, pi, :, ee,
                        key[0], key[1], key[2], key[3]] = w * dc_by_pt[key]


def build_stencil_torch(matvec, lonv, E, e, lat_fine_odd, lat_coarse_odd,
                        dt, device, verbose: bool = True):
    """Torch reference for upstream ``pyqcu.torch.tools.build_stencil``:
    single-threaded 33-tensor coarse-grid Galerkin stencil builder using
    slice-based unit-vector probes; returns ``(hop_nn, hop_diag, sit)``.
    Coarse extents must all be >= 2 (Legacy half-split convention)."""
    _require_coarse_extents_torch(lat_coarse_odd)
    import time
    Xc, Yc, Zc, Tc = [int(v) for v in lat_coarse_odd]
    Nc = Xc * Yc * Zc * Tc
    dims = [Xc, Yc, Zc, Tc]
    sit = torch.zeros([E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_nn = torch.zeros([2, 4, E, E, Xc, Yc, Zc, Tc], dtype=dt,
                         device=device)
    hop_diag = torch.zeros([2, 2, 6, E, E, Xc, Yc, Zc, Tc], dtype=dt,
                           device=device)
    t0 = time.perf_counter()
    for c_idx in range(Nc):
        for ee in range(E):
            _probe_point_fast_torch(matvec, lonv, E, ee, c_idx, sit,
                                    hop_nn, hop_diag, dims)
        if verbose and (c_idx + 1) % 64 == 0:
            print(f"PYQSW::TORCH_BACKEND::MULTIGRID:\n probing {c_idx+1}/{Nc} "
                  f"({time.perf_counter()-t0:.1f}s)")
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::MULTIGRID:\n stencil build (1 thread): "
              f"{time.perf_counter()-t0:.1f}s for {E*Nc} probes")
    return hop_nn, hop_diag, sit


def _probe_point_torch(matvec, lonv, E, ee, c_idx, sit, hop_nn,
                       hop_diag, dims, src_c=None):
    """Single-point probe via prolong/restrict (upstream ``_probe_point``)."""
    mv = matvec.matvec if hasattr(matvec, "matvec") else matvec
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y
    rem = c_idx % str_Y
    cy = rem // str_Z
    rem %= str_Z
    cz = rem // Tc
    ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    if src_c is None:
        src_c = torch.zeros([E, Xc, Yc, Zc, Tc], dtype=sit.dtype,
                            device=sit.device)
    else:
        src_c.zero_()
    src_c[ee, cx, cy, cz, ct] = 1.0
    f = prolong_torch(local_ortho_null_vecs=lonv, coarse_vec=src_c)
    dc = restrict_torch(local_ortho_null_vecs=lonv, fine_vec=mv(f))
    sit[:, ee, cx, cy, cz, ct] = dc[:, cx, cy, cz, ct]
    for d in range(4):
        b = ccoords[:]
        b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]
        fwd[d] = (fwd[d] + 1) % dims[d]
        if dims[d] == 1:
            continue
        if b[d] == fwd[d]:
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = (
                0.5 * dc[:, b[0], b[1], b[2], b[3]])
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = (
                0.5 * dc[:, fwd[0], fwd[1], fwd[2], fwd[3]])
        else:
            hop_nn[0, d, :, ee, b[0], b[1], b[2], b[3]] = (
                dc[:, b[0], b[1], b[2], b[3]])
            hop_nn[1, d, :, ee, fwd[0], fwd[1], fwd[2], fwd[3]] = (
                dc[:, fwd[0], fwd[1], fwd[2], fwd[3]])
    for pi, (d1, d2) in enumerate(PAIRS):
        targets = {}
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                key = (n[0], n[1], n[2], n[3])
                targets.setdefault(key, []).append((s1i, s2i))
        for key, combos in targets.items():
            w = 1.0 / len(combos)
            for (s1i, s2i) in combos:
                hop_diag[s1i, s2i, pi, :, ee,
                         key[0], key[1], key[2], key[3]] = (
                    w * dc[:, key[0], key[1], key[2], key[3]])


def _probe_point_batch_torch(matvec_batch, lonv, E, c_idx, sit, hop_nn,
                             hop_diag, dims, Nc=None):
    """Batched single-point probe for all E probes at fixed c_idx
    (upstream ``_probe_point_batch``); matvec_batch may be a callable or an
    operator exposing ``matvec_batch``."""
    mb = (matvec_batch.matvec_batch
          if hasattr(matvec_batch, "matvec_batch") else matvec_batch)
    Xc, Yc, Zc, Tc = dims
    str_Y, str_Z = Yc * Zc * Tc, Zc * Tc
    cx = c_idx // str_Y
    rem = c_idx % str_Y
    cy = rem // str_Z
    rem %= str_Z
    cz = rem // Tc
    ct = rem % Tc
    ccoords = [cx, cy, cz, ct]
    E_l, e, X, x, Y, y, Z, z, T, t = lonv.shape
    f_b = torch.zeros([E, e, X * x, Y * y, Z * z, T * t],
                      dtype=lonv.dtype, device=lonv.device)
    f_b[:, :, cx * x:(cx + 1) * x, cy * y:(cy + 1) * y,
        cz * z:(cz + 1) * z, ct * t:(ct + 1) * t] = lonv[
            :, :, cx, :, cy, :, cz, :, ct, :].reshape(E, e, x, y, z, t)
    dc_full = mb(f_b)
    pts = [(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]
        b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]
        fwd[d] = (fwd[d] + 1) % dims[d]
        pts.append(tuple(b))
        pts.append(tuple(fwd))
    for (d1, d2) in PAIRS:
        for s1 in SIGN:
            for s2 in SIGN:
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                pts.append(tuple(n))
    seen, uniq = set(), []
    for p in pts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    lonv_p = torch.stack([lonv[:, :, p[0], :, p[1], :, p[2], :, p[3], :]
                          for p in uniq])
    dc_p = torch.stack([
        dc_full[:, :, p[0] * x:(p[0] + 1) * x, p[1] * y:(p[1] + 1) * y,
                p[2] * z:(p[2] + 1) * z, p[3] * t:(p[3] + 1) * t]
        for p in uniq])
    dc_vals = torch.einsum("Paexyzt,Pbexyzt->Pab",
                           lonv_p.conj(), dc_p)
    dc_by_pt = {p: dc_vals[i] for i, p in enumerate(uniq)}
    sit[:, :, cx, cy, cz, ct] = dc_by_pt[(cx, cy, cz, ct)]
    for d in range(4):
        b = ccoords[:]
        b[d] = (b[d] - 1 + dims[d]) % dims[d]
        fwd = ccoords[:]
        fwd[d] = (fwd[d] + 1) % dims[d]
        if dims[d] == 1:
            continue
        if b[d] == fwd[d]:
            hop_nn[0, d, :, :, b[0], b[1], b[2], b[3]] = (
                0.5 * dc_by_pt[tuple(b)])
            hop_nn[1, d, :, :, fwd[0], fwd[1], fwd[2], fwd[3]] = (
                0.5 * dc_by_pt[tuple(fwd)])
        else:
            hop_nn[0, d, :, :, b[0], b[1], b[2], b[3]] = (
                dc_by_pt[tuple(b)])
            hop_nn[1, d, :, :, fwd[0], fwd[1], fwd[2], fwd[3]] = (
                dc_by_pt[tuple(fwd)])
    for pi, (d1, d2) in enumerate(PAIRS):
        targets = {}
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                n = ccoords[:]
                n[d1] = (n[d1] - s1 + dims[d1]) % dims[d1]
                n[d2] = (n[d2] - s2 + dims[d2]) % dims[d2]
                key = (n[0], n[1], n[2], n[3])
                targets.setdefault(key, []).append((s1i, s2i))
        for key, combos in targets.items():
            w = 1.0 / len(combos)
            for (s1i, s2i) in combos:
                hop_diag[s1i, s2i, pi, :, :,
                         key[0], key[1], key[2], key[3]] = (
                    w * dc_by_pt[key])


def _stencil_matvec_batch_torch(stencil, x_b):
    """Batched 33-tensor coarse matvec (upstream ``_stencil_matvec_batch``)
    used by batched stencil probing on coarse levels; distributed rolls use
    the active roll context."""
    sit, hop_nn, hop_diag = stencil
    out = torch.einsum("EeXYZT,BeXYZT->BEXYZT", sit, x_b)
    for d in range(4):
        fwd = roll(x_b, shifts=-1, dims=d + 2)
        bwd = roll(x_b, shifts=1, dims=d + 2)
        out = out + torch.einsum("EeXYZT,BeXYZT->BEXYZT", hop_nn[0, d], fwd)
        out = out + torch.einsum("EeXYZT,BeXYZT->BEXYZT", hop_nn[1, d], bwd)
    for pi, (d1, d2) in enumerate(PAIRS):
        for s1i, s1 in enumerate(SIGN):
            for s2i, s2 in enumerate(SIGN):
                shift = [0, 0, 0, 0]
                shift[d1] = -s1
                shift[d2] = -s2
                v_shift = roll(x_b, shifts=tuple(shift),
                               dims=(2, 3, 4, 5))
                out = out + torch.einsum("EeXYZT,BeXYZT->BEXYZT",
                                         hop_diag[s1i, s2i, pi], v_shift)
    return out


def build_stencil_mt_torch(matvec_ops, lonv, E, e, lat_fine_odd,
                           lat_coarse_odd, dt, device, nthreads: int = 4,
                           verbose: bool = True, fast: bool = True,
                           batch: bool = False):
    """Torch reference for upstream ``build_stencil_mt``: operator list and
    ``nthreads``/``fast``/``batch`` semantics mirror the upstream builder
    (fast slice probe, slow prolong/restrict probe, batched E-probe path)."""
    _require_coarse_extents_torch(lat_coarse_odd)
    from concurrent.futures import ThreadPoolExecutor
    import time
    Xc, Yc, Zc, Tc = [int(v) for v in lat_coarse_odd]
    Nc = Xc * Yc * Zc * Tc
    dims = [Xc, Yc, Zc, Tc]
    sit = torch.zeros([E, E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
    hop_nn = torch.zeros([2, 4, E, E, Xc, Yc, Zc, Tc], dtype=dt,
                         device=device)
    hop_diag = torch.zeros([2, 2, 6, E, E, Xc, Yc, Zc, Tc], dtype=dt,
                           device=device)
    t0 = time.perf_counter()
    chunk = (Nc + max(1, int(nthreads)) - 1) // max(1, int(nthreads))

    def worker(tid):
        c0 = tid * chunk
        c1 = min(Nc, c0 + chunk)
        if batch:
            mv = (matvec_ops[0] if isinstance(matvec_ops, (list, tuple))
                  else matvec_ops)
            for c_idx in range(c0, c1):
                _probe_point_batch_torch(
                    mv, lonv, E, c_idx, sit, hop_nn, hop_diag, dims, Nc)
            return
        if isinstance(matvec_ops, (list, tuple)):
            if not matvec_ops:
                raise ValueError("build_stencil_mt_torch requires an operator")
            op = matvec_ops[tid % len(matvec_ops)]
        else:
            op = matvec_ops
        src_c = torch.zeros([E, Xc, Yc, Zc, Tc], dtype=dt, device=device)
        if fast:
            for c_idx in range(c0, c1):
                for ee in range(E):
                    _probe_point_fast_torch(
                        op, lonv, E, ee, c_idx, sit, hop_nn, hop_diag, dims)
        else:
            for c_idx in range(c0, c1):
                for ee in range(E):
                    _probe_point_torch(
                        op, lonv, E, ee, c_idx, sit, hop_nn, hop_diag, dims,
                        src_c=src_c)

    if int(nthreads) <= 1:
        worker(0)
    else:
        with ThreadPoolExecutor(max_workers=int(nthreads)) as ex:
            list(ex.map(worker, range(int(nthreads))))
    dt_build = time.perf_counter() - t0
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::MULTIGRID:\n stencil build "
              f"({nthreads} threads{' batch' if batch else ''}): "
              f"{dt_build:.1f}s for {E*Nc} probes "
              f"({E*Nc/max(dt_build,1e-9):.0f} probes/s)")
    return hop_nn, hop_diag, sit


def give_null_vecs_torch(null_vecs: torch.Tensor, matvec,
                         bistabcg=None, normalize: bool = True,
                         ortho_r: bool = False,
                         ortho_null_vecs: bool = False,
                         verbose: bool = True, tol: float = 5e-5):
    """Torch reference for upstream ``pyqcu.torch.tools.give_null_vecs``:
    column-by-column near-null-space construction via truncated relative
    BiCGStab solves ``v <- v - A^{-1} A v``, with optional per-column
    Gram-Schmidt against previous columns, normalization, and verbose
    near-null diagnostics.  The input tensor supplies only shape/dtype/device;
    fresh random columns are generated as upstream does."""
    dof = null_vecs.shape[0]
    null_vecs = torch.randn_like(null_vecs)
    for i in range(dof):
        if ortho_r:
            for j in range(0, i):
                proj = vdot_torch(null_vecs[j], null_vecs[i])
                norm_sq = (1.0 if normalize
                           else vdot_torch(null_vecs[j], null_vecs[j]))
                null_vecs[i] = null_vecs[i] - (proj / norm_sq) * null_vecs[j]
        if bistabcg is not None:
            print("using custom bistabcg to give null vec......")
            null_vecs[i] = null_vecs[i] - bistabcg(
                b=matvec(null_vecs[i]), tol=tol, verbose=verbose)
        else:
            null_vecs[i] = null_vecs[i] - bistabcg_torch(
                b=matvec(null_vecs[i]), matvec=matvec, tol=tol,
                if_rtol=True, verbose=verbose)
        if ortho_null_vecs:
            for j in range(0, i):
                proj = vdot_torch(null_vecs[j], null_vecs[i])
                norm_sq = (1.0 if normalize
                           else vdot_torch(null_vecs[j], null_vecs[j]))
                null_vecs[i] = null_vecs[i] - (proj / norm_sq) * null_vecs[j]
        if normalize:
            null_vecs[i] = null_vecs[i] / norm_torch(null_vecs[i])
    if verbose:
        print("PYQSW::TORCH_BACKEND::MATRIX:\n Near-null space check:")
        flat = null_vecs.reshape(dof, -1)
        gram = (flat @ flat.conj().T).abs()
        off = gram.clone()
        off.fill_diagonal_(0)
        off_diag = off.max().item()
        for i in range(dof):
            Av = matvec(null_vecs[i])
            print(f"PYQSW::TORCH_BACKEND::MATRIX:\n Vector {i}: "
                  f"||A*v/v|| = {norm_torch(Av / null_vecs[i]):.6e}")
            print(f"PYQSW::TORCH_BACKEND::MATRIX:\n "
                  f"norm(null_vecs[{i}]): {norm_torch(null_vecs[i]):.6e}")
        print(f"PYQSW::TORCH_BACKEND::MATRIX:\n Orthogonality: "
              f"max|<v_i,v_j>| (i!=j) = {off_diag:.3e}")
    return null_vecs


def _gell_mann_torch(dtype, device):
    """Eight Gell-Mann matrices built in complex64 (matching upstream
    ``pyqcu.lattice.gell_mann`` constants) then cast to the requested dtype."""
    import math
    gm = torch.zeros(8, 3, 3, dtype=torch.complex64)
    gm[0] = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    gm[1] = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 0]]) * 1j
    gm[2] = torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, 0]])
    gm[3] = torch.tensor([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    gm[4] = torch.tensor([[0, 0, -1], [0, 0, 0], [1, 0, 0]]) * 1j
    gm[5] = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
    gm[6] = torch.tensor([[0, 0, 0], [0, 0, -1], [0, 1, 0]]) * 1j
    gm[7] = torch.tensor(
        [[1 / math.sqrt(3), 0, 0],
         [0, 1 / math.sqrt(3), 0],
         [0, 0, -2 / math.sqrt(3)]])
    return gm.to(dtype=dtype, device=device)

def generate_gauge_field_torch(U: torch.Tensor, sigma: float = 0.1,
                               seed=None, verbose: bool = False):
    """Torch reference for upstream ``pyqcu.lattice.generate_gauge_field``:
    SU(3) links from random Gell-Mann Hermitian coefficients via
    ``U = exp(i*sigma*H)``, written in place into ``U [3,3,4,Lx,Ly,Lz,Lt]``.
    Uses a private CPU/device generator seeded with ``seed`` for reproducible
    ``torch.normal`` draws."""
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::LATTICE:\n Generating gauge field with "
              f"sigma={sigma}")
    generator = None
    if seed is not None:
        if verbose:
            print(f"PYQSW::TORCH_BACKEND::LATTICE:\n Setting random seed: {seed}")
        torch.manual_seed(int(seed))
        generator = torch.Generator(device=U.device).manual_seed(int(seed))
    real_dtype = (torch.float32 if U.dtype == torch.complex64 else
                  torch.float64 if U.dtype == torch.complex128 else U.dtype)
    a = torch.normal(
        0.0, 1.0,
        size=(4, U.shape[-4], U.shape[-3], U.shape[-2], U.shape[-1], 8),
        dtype=real_dtype, device=U.device, generator=generator)
    gell_mann = _gell_mann_torch(U.dtype, U.device)
    gell_mann = gell_mann.view(1, 1, 1, 1, 1, 8, 3, 3)
    H = torch.einsum("...i,...ijk->...jk", a.to(U.dtype), gell_mann)
    U_all = torch.matrix_exp(1j * float(sigma) * H)
    U[:] = U_all.permute(5, 6, 0, 1, 2, 3, 4).contiguous()
    if verbose:
        print("PYQSW::TORCH_BACKEND::LATTICE:\n Gauge field generation complete")
        print(f"PYQSW::TORCH_BACKEND::LATTICE:\n Gauge field norm: "
              f"{float(torch.linalg.vector_norm(U).item())}")
    return U


def check_su3_torch(U: torch.Tensor, tol: float = 1e-3,
                    verbose: bool = True) -> bool:
    """Torch reference for upstream ``pyqcu.lattice.check_su3``: verifies
    unitarity, det=1 and cofactor identities of links ``[3,3,...]``."""
    U_mat = U.permute(*range(2, U.ndim), 0, 1).reshape(-1, 3, 3)
    N = U_mat.shape[0]
    eye = torch.eye(3, dtype=U_mat.dtype, device=U_mat.device).expand(N, -1, -1)
    UH_U = torch.matmul(U_mat.conj().transpose(-1, -2), U_mat)
    unitary_ok = bool(torch.allclose(UH_U, eye, rtol=tol, atol=tol))
    Uf = U_mat.reshape(N, 9)
    # Explicit 3x3 determinant avoids torch.linalg.det (LAPACK) on SWPyTorch
    # builds that are compiled without LAPACK support.
    det_U = (Uf[:, 0] * (Uf[:, 4] * Uf[:, 8] - Uf[:, 5] * Uf[:, 7])
             - Uf[:, 1] * (Uf[:, 3] * Uf[:, 8] - Uf[:, 5] * Uf[:, 6])
             + Uf[:, 2] * (Uf[:, 3] * Uf[:, 7] - Uf[:, 4] * Uf[:, 6]))
    det_ok = bool(torch.allclose(det_U, torch.ones_like(det_U),
                                 rtol=tol, atol=tol))
    c6 = (Uf[:, 1] * Uf[:, 5] - Uf[:, 2] * Uf[:, 4]).conj()
    c7 = (Uf[:, 2] * Uf[:, 3] - Uf[:, 0] * Uf[:, 5]).conj()
    c8 = (Uf[:, 0] * Uf[:, 4] - Uf[:, 1] * Uf[:, 3]).conj()
    minors_ok = (bool(torch.allclose(Uf[:, 6], c6, rtol=tol, atol=tol)) and
                 bool(torch.allclose(Uf[:, 7], c7, rtol=tol, atol=tol)) and
                 bool(torch.allclose(Uf[:, 8], c8, rtol=tol, atol=tol)))
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::LATTICE:\n [check_su3] Total matrices "
              f"checked: {N}")
        print(f"PYQSW::TORCH_BACKEND::LATTICE:\n Unitary check   : {unitary_ok}")
        print(f"PYQSW::TORCH_BACKEND::LATTICE:\n Determinant=1   : {det_ok}")
        print(f"PYQSW::TORCH_BACKEND::LATTICE:\n Minor identities: {minors_ok}")
        if not unitary_ok:
            print("PYQSW::TORCH_BACKEND::LATTICE:\n Max unitary deviation: "
                  f"{(UH_U - eye).abs().max().item():e}")
        if not det_ok:
            print("PYQSW::TORCH_BACKEND::LATTICE:\n Max det deviation: "
                  f"{(det_U - 1).abs().max().item():e}")
    return unitary_ok and det_ok and minors_ok


def _give_latt_torch(latt_size, dtype, device):
    return torch.zeros([4, 3, *[int(v) for v in latt_size]],
                       dtype=dtype, device=device)


def point_source_torch(latt_size, t_srce, spin=None, color=None,
                       dtype=torch.complex128, device=torch.device("cpu")):
    """Point source delta(x - x_src) (upstream ``pyqcu.lattice.point_source``)."""
    b = _give_latt_torch(latt_size, dtype, device)
    if spin is None:
        b[:, :, t_srce[0], t_srce[1], t_srce[2], t_srce[3]] = 1.0
    elif color is None:
        b[spin, :, t_srce[0], t_srce[1], t_srce[2], t_srce[3]] = 1.0
    else:
        b[spin, color, t_srce[0], t_srce[1], t_srce[2], t_srce[3]] = 1.0
    return b


def wall_source_torch(latt_size, t_srce, spin=None, color=None,
                      dtype=torch.complex128, device=torch.device("cpu")):
    """Wall source filling the spatial volume at fixed time slice."""
    b = _give_latt_torch(latt_size, dtype, device)
    if spin is None:
        b[:, :, :, :, :, t_srce] = 1.0
    elif color is None:
        b[spin, :, :, :, :, t_srce] = 1.0
    else:
        b[spin, color, :, :, :, t_srce] = 1.0
    return b


def volume_source_torch(latt_size, spin=None, color=None,
                        dtype=torch.complex128, device=torch.device("cpu")):
    """Volume source filling all spacetime (optional spin/color selection)."""
    b = _give_latt_torch(latt_size, dtype, device)
    if spin is None:
        b[:, :] = 1.0
    elif color is None:
        b[spin, :] = 1.0
    else:
        b[spin, color] = 1.0
    return b


def z2_source_torch(latt_size, seed=None, dtype=torch.complex128,
                    device=torch.device("cpu"), verbose: bool = False):
    """Z2 random-noise source: independent +/-1 per degree of freedom."""
    if seed is not None:
        torch.manual_seed(int(seed))
        if isinstance(device, torch.device) and device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
    sign = (torch.randint(0, 2, [4, 3, *[int(v) for v in latt_size]],
                          device=device) * 2.0 - 1.0)
    b = sign.to(dtype)
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::SOURCE:\n Z2 source generated with "
              f"seed={seed}, norm={torch.linalg.vector_norm(b)}")
    return b


def momentum_source_torch(latt_size, mode, t_srce=None, spin=None, color=None,
                          dtype=torch.complex128,
                          device=torch.device("cpu")):
    """Plane-wave momentum source exp(i*2*pi*(n.x)/L)."""
    import math
    Lx, Ly, Lz, Lt = [int(v) for v in latt_size]
    nx, ny, nz, nt = mode
    x = torch.arange(Lx, device=device).view(-1, 1, 1, 1).to(torch.float64)
    y = torch.arange(Ly, device=device).view(1, -1, 1, 1).to(torch.float64)
    z = torch.arange(Lz, device=device).view(1, 1, -1, 1).to(torch.float64)
    t = torch.arange(Lt, device=device).view(1, 1, 1, -1).to(torch.float64)
    two_pi_over_l = [2.0 * math.pi / float(L) for L in (Lx, Ly, Lz, Lt)]
    phase = torch.exp(1j * (
        nx * x * two_pi_over_l[0] + ny * y * two_pi_over_l[1] +
        nz * z * two_pi_over_l[2] + nt * t * two_pi_over_l[3])).to(dtype)
    if t_srce is not None:
        b = wall_source_torch(latt_size, t_srce, spin, color, dtype, device)
    else:
        b = volume_source_torch(latt_size, spin, color, dtype, device)
    if spin is None:
        b[:, :] *= phase.unsqueeze(0).unsqueeze(0)
    elif color is None:
        b[spin, :] *= phase.unsqueeze(0)
    else:
        b[spin, color] *= phase
    return b


def fermion_source_torch(latt_size, kind: str, t_srce=None, spin=None,
                         color=None, mode=None, seed=None,
                         dtype=torch.complex128,
                         device=torch.device("cpu")):
    """Unified source dispatch (``point``/``wall``/``volume``/``momentum``/
    ``z2``), matching upstream ``pyqcu.lattice.fermion_source`` semantics."""
    kind = str(kind).lower()
    if kind == "point":
        assert isinstance(t_srce, list), "point source requires t_srce=[x,y,z,t]"
        return point_source_torch(latt_size, t_srce, spin, color, dtype, device)
    if kind == "wall":
        assert isinstance(t_srce, int), "wall source requires t_srce=int"
        return wall_source_torch(latt_size, t_srce, spin, color, dtype, device)
    if kind == "volume":
        return volume_source_torch(latt_size, spin, color, dtype, device)
    if kind == "momentum":
        assert mode is not None, "momentum source requires mode=[nx,ny,nz,nt]"
        assert t_srce is None or isinstance(t_srce, int), \
            "momentum source requires t_srce=None or int"
        return momentum_source_torch(latt_size, mode, t_srce, spin, color,
                                     dtype, device)
    if kind == "z2":
        return z2_source_torch(latt_size, seed, dtype, device)
    raise ValueError(f"PYQSW::TORCH_BACKEND::SOURCE:\n unknown source kind '{kind}'")


def _bistabcg_batch_torch(b_batch, matvec_batch, tol: float = 1e-2,
                          max_iter: int = 2000, if_rtol: bool = False):
    """Batched independent per-RHS BiCGStab (upstream ``_bistabcg_batch``):
    per-batch scalar coefficients with eps-protected complex division;
    batch entries that break down are left to the caller's fallback."""
    B = int(b_batch.shape[0])
    device = b_batch.device
    dtype = b_batch.dtype
    x = torch.zeros_like(b_batch)
    r = b_batch.clone()
    r_norm = torch.linalg.vector_norm(r.reshape(B, -1), dim=1)
    b_norm = r_norm.clone()
    if if_rtol:
        conv_tol = tol * torch.clamp(b_norm, min=1e-30)
        conv_tol = torch.where(b_norm < 1e-30, torch.zeros_like(conv_tol),
                               conv_tol)
    else:
        conv_tol = torch.full_like(r_norm, tol)
    if bool((r_norm < conv_tol).all()):
        return x
    r_tilde = r.clone()
    p = torch.zeros_like(b_batch)
    v = torch.zeros_like(b_batch)
    s = torch.zeros_like(b_batch)
    t = torch.zeros_like(b_batch)
    rho_prev = torch.ones([B], dtype=dtype, device=device)
    alpha = torch.ones([B], dtype=dtype, device=device)
    omega = torch.ones([B], dtype=dtype, device=device)
    eps = 1e-30

    def _safe_div(a, b):
        b_abs = torch.abs(b)
        b_safe = torch.where(b_abs < eps, torch.ones_like(b), b)
        return a / b_safe

    bc = [B] + [1] * (b_batch.ndim - 1)
    for _ in range(int(max_iter)):
        rho = batch_vdot_torch(r_tilde, r)
        beta = _safe_div(rho, rho_prev) * _safe_div(alpha, omega)
        rho_prev = rho
        p = r + beta.view(bc) * (p - omega.view(bc) * v)
        v = matvec_batch(p)
        rtv = batch_vdot_torch(r_tilde, v)
        alpha = _safe_div(rho, rtv)
        s = r - alpha.view(bc) * v
        t = matvec_batch(s)
        tts = batch_vdot_torch(t, t)
        omega = _safe_div(batch_vdot_torch(t, s), tts)
        x = x + alpha.view(bc) * p + omega.view(bc) * s
        r = s - omega.view(bc) * t
        r_norm = torch.linalg.vector_norm(r.reshape(B, -1), dim=1)
        if bool((r_norm < conv_tol).all()):
            break
    return x


def give_null_vecs_mt_torch(matvec_ops, dof: int, e: int, lat_fine_odd,
                            dtype, device, nv_iters: int = 1,
                            nthreads=None, seed: int = 42,
                            verbose: bool = True, nv_tol: float = 1e-2,
                            batch_matvec=None, batch_chunk: int = 6):
    """Single-rank sequential reference for upstream ``give_null_vecs_mt``:
    inverse-iteration near-null vectors ``v <- v - A^{-1} A v`` normalized
    per column; optional ``batch_matvec`` runs all columns through batched
    BiCGStab in chunks.  ``matvec_ops`` may be a callable or a list."""
    device = torch.device(device)
    dims = [int(v) for v in lat_fine_odd]
    if batch_matvec is not None:
        chunk = max(1, min(int(dof), int(batch_chunk or 6)))
        v_all = torch.zeros([int(dof), int(e)] + dims, dtype=dtype,
                            device=device)
        for c0 in range(0, int(dof), chunk):
            c1 = min(int(dof), c0 + chunk)
            if verbose:
                print(f"PYQSW::TORCH_BACKEND::MULTIGRID:\n null_vecs batch "
                      f"{c0}:{c1} start")
            vb = torch.randn([c1 - c0, int(e)] + dims, dtype=dtype,
                             device=device)
            for _ in range(int(nv_iters)):
                xb = _bistabcg_batch_torch(
                    batch_matvec(vb), batch_matvec, tol=nv_tol, if_rtol=True)
                vb = vb - xb
            nrm = torch.linalg.vector_norm(vb.reshape(c1 - c0, -1), dim=1)
            nrm = torch.clamp(nrm, min=1e-30)
            bc = [c1 - c0] + [1] * (vb.ndim - 1)
            v_all[c0:c1] = vb / nrm.view(bc)
            if verbose:
                print(f"PYQSW::TORCH_BACKEND::MULTIGRID:\n null_vecs batch "
                      f"{c0}:{c1} done")
        return v_all
    if isinstance(matvec_ops, (list, tuple)):
        ops = list(matvec_ops)
    else:
        ops = [matvec_ops]
    if nthreads is None:
        nthreads = len(ops)
    null = torch.zeros([int(dof), int(e)] + dims, dtype=dtype, device=device)
    for i in range(int(dof)):
        mv = ops[0]
        mv = mv.matvec if hasattr(mv, "matvec") else mv
        gen = torch.Generator(device=device).manual_seed(
            (int(seed) + i * 10007) % (2 ** 31 - 1))
        v = None
        for _try in range(5):
            v = torch.randn([int(e)] + dims, dtype=dtype, device=device,
                            generator=gen)
            try:
                for _ in range(int(nv_iters)):
                    v = v - bistabcg_torch(
                        b=mv(v), matvec=mv, tol=nv_tol, if_rtol=True,
                        verbose=False)
                nrm = torch.linalg.vector_norm(v)
                if (not bool(torch.isfinite(v).all()) or
                        float(nrm) == 0.0):
                    continue
                v = v / nrm
                if bool(torch.isfinite(v).all()):
                    break
            except RuntimeError:
                continue
        if (v is None or not bool(torch.isfinite(v).all()) or
                float(torch.linalg.vector_norm(v)) == 0.0):
            v = torch.randn([int(e)] + dims, dtype=dtype, device=device,
                            generator=gen)
            v = v / torch.linalg.vector_norm(v)
        null[i] = v
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::MULTIGRID:\n null_vecs build "
              f"({int(nthreads)} threads): {int(dof)} vectors, "
              f"nv_iters={int(nv_iters)}")
    return null


def normalize_boundary_phase_torch(boundary_phase, t_boundary=None):
    """Resolve QUDA/MILC boundary phase to a 4-tuple of +/-1 (upstream helper)."""
    if boundary_phase is None:
        phase = [1.0, 1.0, 1.0, 1.0]
    else:
        phase = [float(value) for value in boundary_phase]
        if len(phase) != 4:
            raise ValueError(
                "boundary_phase must have four entries (x,y,z,t), "
                f"got {len(phase)}")
        for value in phase:
            if value not in (-1.0, 1.0):
                raise ValueError(
                    f"boundary_phase entries must be +1 or -1, got {value}")
    if t_boundary is not None:
        value = float(t_boundary)
        if value not in (-1.0, 1.0):
            raise ValueError(f"t_boundary must be +1 or -1, got {t_boundary}")
        if boundary_phase is not None and phase[3] != value:
            raise ValueError(
                f"t_boundary={t_boundary} contradicts boundary_phase[3]="
                f"{phase[3]}")
        phase[3] = value
    return tuple(phase)


def wrap_slice_is_global_torch(ward: int, *, at_start: bool) -> bool:
    """Whether this rank's local boundary slice is the global boundary.

    Mirrors upstream ``pyqcu.torch.dslash._wilson.wrap_slice_is_global`` for
    the distributed roll context: in a multi-rank process grid only the rank
    at the bottom owns the global first slice and only the rank at the top
    owns the global last slice.  Without an active distributed context (or on
    a grid with extent 1 on ``ward``) both slices are global.
    """
    context = current_context()
    if context is None:
        return True
    axis = int(ward)
    if int(context.process_grid[axis]) == 1:
        return True
    if at_start:
        return int(context.rank_coordinate[axis]) == 0
    return (int(context.rank_coordinate[axis]) ==
            int(context.process_grid[axis]) - 1)


def give_wilson_torch(src: torch.Tensor, U: torch.Tensor, kappa=0.1,
                      u_0=1.0, with_I: bool = True,
                      verbose: bool = False, boundary_phase=None,
                      t_boundary=None) -> torch.Tensor:
    """Torch reference for upstream ``pyqcu.torch.dslash.give_wilson``:
    ``dest = (with_I ? src : 0) - (kappa/u_0) * hopping`` on full-lattice
    fields ``src [4,3,X,Y,Z,T]``, ``U [3,3,4,X,Y,Z,T]``."""
    phase = normalize_boundary_phase_torch(boundary_phase, t_boundary)
    factor = float(kappa) / float(u_0)
    dest = src.clone() if with_I else torch.zeros_like(src)
    hopping = wilson_hopping_full(src, U, phase=phase)
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::WILSON:\n src={tuple(src.shape)} "
              f"gauge={tuple(U.shape)} factor={factor} "
              f"hopping_norm={float(torch.linalg.vector_norm(hopping)):.6e}")
    dest = dest - factor * hopping
    return dest


def give_wilson_eo_torch(src_o: torch.Tensor, U_eo: torch.Tensor, kappa=0.1,
                         u_0=1.0, verbose: bool = False,
                         boundary_phase=None, t_boundary=None) -> torch.Tensor:
    """Torch reference for upstream ``give_wilson_eo``: odd->even compact
    Wilson hopping (single-rank periodic/antiperiodic full-expansion path)."""
    phase = normalize_boundary_phase_torch(boundary_phase, t_boundary)
    factor = float(kappa) / float(u_0)
    hop = qcu_wilson_dslash_torch(src_o, U_eo, parity=0,
                                  boundary_phase=phase)
    return -factor * hop


def give_wilson_oe_torch(src_e: torch.Tensor, U_eo: torch.Tensor, kappa=0.1,
                         u_0=1.0, verbose: bool = False,
                         boundary_phase=None, t_boundary=None) -> torch.Tensor:
    """Torch reference for upstream ``give_wilson_oe``: even->odd compact
    Wilson hopping (single-rank periodic/antiperiodic full-expansion path)."""
    phase = normalize_boundary_phase_torch(boundary_phase, t_boundary)
    factor = float(kappa) / float(u_0)
    hop = qcu_wilson_dslash_torch(src_e, U_eo, parity=1,
                                  boundary_phase=phase)
    return -factor * hop


def give_hopping_plus_torch(ward: int, U: torch.Tensor, kappa=0.1,
                            u_0=1.0, verbose: bool = False,
                            boundary_phase=None, t_boundary=None):
    """Directional Wilson hopping matrix ``M_mu^+ = -(kappa/u_0) (I-gamma_mu)
    (x) U_mu`` in layout ``[12,12,X,Y,Z,T]`` (upstream ``give_hopping_plus``)."""
    d = int(ward)
    phase = normalize_boundary_phase_torch(boundary_phase, t_boundary)
    g = _gamma(U.device, U.dtype)
    eye = torch.eye(4, dtype=U.dtype, device=U.device)
    i_minus = eye - g[d]
    u_mu = U[:, :, d, ...]
    if phase[d] < 0 and wrap_slice_is_global_torch(d, at_start=False):
        u_mu = u_mu.clone()
        sel = [slice(None)] * u_mu.ndim
        sel[2 + d] = -1
        u_mu[tuple(sel)] = -u_mu[tuple(sel)]
    factor = float(kappa) / float(u_0)
    out = torch.einsum("Ss,Ccxyzt->SCscxyzt", i_minus, u_mu)
    return (-factor * out.reshape([12, 12] + list(U.shape[-4:])))


def give_hopping_minus_torch(ward: int, U: torch.Tensor, U_head=None,
                             kappa=0.1, u_0=1.0, verbose: bool = False,
                             boundary_phase=None, t_boundary=None):
    """Directional Wilson hopping matrix ``M_mu^- = -(kappa/u_0) (I+gamma_mu)
    (x) U_mu^dag(x-mu)`` in layout ``[12,12,X,Y,Z,T]`` (upstream
    ``give_hopping_minus``; optional ``U_head`` face supplies the local head
    halo along direction ``ward``)."""
    d = int(ward)
    phase = normalize_boundary_phase_torch(boundary_phase, t_boundary)
    g = _gamma(U.device, U.dtype)
    eye = torch.eye(4, dtype=U.dtype, device=U.device)
    i_plus = eye + g[d]
    u_dag = U.permute(1, 0, 2, 3, 4, 5, 6).conj()
    u_dag_mu = u_dag[:, :, d, ...]
    u_dag_minus = roll(u_dag_mu, shifts=1, dims=2 + d)
    if U_head is not None:
        u_head_dag = U_head.permute(1, 0, 2, 3, 4, 5).conj()
        u_head_dag_mu = u_head_dag[:, :, d, ...]
        sel = [slice(None)] * u_dag_minus.ndim
        sel[2 + d] = 0
        u_dag_minus[tuple(sel)] = u_head_dag_mu.clone()
    if phase[d] < 0 and wrap_slice_is_global_torch(d, at_start=True):
        u_dag_minus = u_dag_minus.clone()
        sel = [slice(None)] * u_dag_minus.ndim
        sel[2 + d] = 0
        u_dag_minus[tuple(sel)] = -u_dag_minus[tuple(sel)]
    factor = float(kappa) / float(u_0)
    out = torch.einsum("Ss,Ccxyzt->SCscxyzt", i_plus, u_dag_minus)
    return (-factor * out.reshape([12, 12] + list(U.shape[-4:])))


def _eo_mask_torch(like: torch.Tensor, eo):
    """Spatial checkerboard mask ``(x+y+z)%2 == eo`` over the last four axes,
    matching upstream ``pyqcu.tools.give_eo_mask`` (time axis excluded)."""
    if eo is None:
        return None
    x, y, z = [int(v) for v in like.shape[-4:-1]]
    xs = torch.arange(x, device=like.device)[:, None, None, None]
    ys = torch.arange(y, device=like.device)[None, :, None, None]
    zs = torch.arange(z, device=like.device)[None, None, :, None]
    return ((xs + ys + zs) % 2 == int(eo)).expand(x, y, z, like.shape[-1])


def give_wilson_plus_torch(ward: int, src: torch.Tensor, hopping: torch.Tensor,
                           src_tail=None, parity=None,
                           verbose: bool = False) -> torch.Tensor:
    """Apply directional ``+mu`` hopping to a flattened spinor
    ``[12,X,Y,Z,T]`` (upstream ``give_wilson_plus``): roll ``src(x+mu)``,
    optional ``src_tail`` face replacement and spatial parity mask."""
    d = int(ward)
    axis = 1 + d
    src_plus = roll(src, -1, axis)
    if src_tail is not None:
        sel = [slice(None)] * src_plus.ndim
        sel[axis] = -1
        src_plus[tuple(sel)] = src_tail.clone()
    if parity == 0:
        mask = _eo_mask_torch(src, 1)
        src_plus[..., mask] = src[..., mask]
    elif parity == 1:
        mask = _eo_mask_torch(src, 0)
        src_plus[..., mask] = src[..., mask]
    return torch.einsum("Eexyzt,exyzt->Exyzt", hopping, src_plus)


def give_wilson_minus_torch(ward: int, src: torch.Tensor, hopping: torch.Tensor,
                            src_head=None, parity=None,
                            verbose: bool = False) -> torch.Tensor:
    """Apply directional ``-mu`` hopping to a flattened spinor
    ``[12,X,Y,Z,T]`` (upstream ``give_wilson_minus``): roll ``src(x-mu)``,
    optional ``src_head`` face replacement and spatial parity mask."""
    d = int(ward)
    axis = 1 + d
    src_minus = roll(src, 1, axis)
    if src_head is not None:
        sel = [slice(None)] * src_minus.ndim
        sel[axis] = 0
        src_minus[tuple(sel)] = src_head.clone()
    if parity == 0:
        mask = _eo_mask_torch(src, 0)
        src_minus[..., mask] = src[..., mask]
    elif parity == 1:
        mask = _eo_mask_torch(src, 1)
        src_minus[..., mask] = src[..., mask]
    return torch.einsum("Eexyzt,exyzt->Exyzt", hopping, src_minus)


class SittingTorch:
    """Torch reference for upstream ``pyqcu.torch.dslash.sitting``: on-site
    Wilson/Clover block ``D_sit = I + T``.  ``clover_term`` is
    ``[4,3,4,3,X,Y,Z,T]``; ``matvec`` takes ``[12,X,Y,Z,T]`` fields, batch
    takes ``[B,12,X,Y,Z,T]``.  With ``support_parity=True`` parity sectors
    ``M_e/M_o`` and inverses are built via ``split_clover_parity``."""

    def __init__(self, clover_term=None, clover_ee_inv=None,
                 clover_oo_inv=None, support_parity: bool = False,
                 parity_only: bool = False):
        self.M = torch.zeros([])
        self.clover_term = clover_term
        self.has_clover = clover_term is not None
        self.parity_only = bool(parity_only and support_parity)
        if self.has_clover:
            self.M = add_I(clover_term).reshape(
                [12, 12] + list(clover_term.shape[-4:]))
            if support_parity:
                me_flat, mo_flat = split_clover_parity(self.M.reshape(
                    [4, 3, 4, 3] + list(self.M.shape[-4:])))
                self.M_e = me_flat.reshape(
                    [12, 12] + list(me_flat.shape[4:]))
                self.M_o = mo_flat.reshape(
                    [12, 12] + list(mo_flat.shape[4:]))
                if clover_ee_inv is None and clover_oo_inv is None:
                    self.M_e_inv = inverse(self.M_e)
                    self.M_o_inv = inverse(self.M_o)
                else:
                    self.M_e_inv = clover_ee_inv
                    self.M_o_inv = clover_oo_inv
                if self.parity_only:
                    self.M = None
                    self.clover_term = None

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        if not self.has_clover:
            return src
        dtype = src.dtype
        device = src.device
        if dtype != self.M.dtype or device != self.M.device:
            src = src.to(dtype=self.M.dtype, device=self.M.device)
        return torch.einsum("EeXYZT,eXYZT->EXYZT", self.M, src).to(
            dtype=dtype, device=device)

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        if src.ndim != 6:
            raise ValueError(
                "batch sitting source must be [B,E,X,Y,Z,T], got "
                f"{tuple(src.shape)}")
        if not self.has_clover:
            return src
        dtype = src.dtype
        device = src.device
        work = src
        if work.dtype != self.M.dtype or work.device != self.M.device:
            work = work.to(dtype=self.M.dtype, device=self.M.device)
        return torch.einsum("EeXYZT,beXYZT->bEXYZT", self.M, work).to(
            dtype=dtype, device=device)


def _parity_even_mask_torch(x: int, y: int, z: int, t: int, device):
    coords = torch.meshgrid(
        torch.arange(x, device=device), torch.arange(y, device=device),
        torch.arange(z, device=device), torch.arange(t, device=device),
        indexing="ij")
    return (coords[0] + coords[1] + coords[2] + coords[3]) % 2 == 0


def oooxyzt2poooxyzt_torch(input_array: torch.Tensor, verbose: bool = False,
                           *, out=None):
    """Split full field ``[...,X,Y,Z,T]`` into parity blocks
    ``[2,...,X,Y,Z,T/2]`` with global checkerboard parity (upstream
    ``pyqcu.tools.oooxyzt2poooxyzt``)."""
    shape = input_array.shape
    prefix_shape = shape[:-4]
    x, y, z, t = [int(v) for v in shape[-4:]]
    if t % 2:
        raise ValueError(
            "oooxyzt2poooxyzt_torch requires an even compressed time extent, "
            f"got shape {tuple(shape)}")
    even_mask = _parity_even_mask_torch(x, y, z, t, input_array.device)
    odd_mask = ~even_mask
    expected_shape = (2, *prefix_shape, x, y, z, t // 2)
    if out is not None:
        if tuple(out.shape) != tuple(expected_shape):
            raise ValueError(
                f"out shape {tuple(out.shape)} != expected {expected_shape}")
        if out.dtype != input_array.dtype or out.device != input_array.device:
            raise TypeError("out must match input dtype/device")
        splited = out
    else:
        splited = torch.empty(expected_shape, dtype=input_array.dtype,
                              device=input_array.device)
    splited[0].copy_(input_array[..., even_mask].reshape(
        *prefix_shape, x, y, z, t // 2))
    splited[1].copy_(input_array[..., odd_mask].reshape(
        *prefix_shape, x, y, z, t // 2))
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::DEFINE:\n Splited Array Shape: "
              f"{tuple(splited.shape)}")
    return splited


def poooxyzt2oooxyzt_torch(input_array: torch.Tensor, verbose: bool = False,
                           *, out=None):
    """Restore ``[2,...,X,Y,Z,T/2]`` parity blocks to full
    ``[...,X,Y,Z,T]`` layout (upstream inverse helper)."""
    shape = input_array.shape
    prefix_shape = shape[1:-4]
    x, y, z, t_half = [int(v) for v in shape[-4:]]
    t = t_half * 2
    even_mask = _parity_even_mask_torch(x, y, z, t, input_array.device)
    odd_mask = ~even_mask
    expected_shape = (*prefix_shape, x, y, z, t)
    if out is not None:
        if tuple(out.shape) != tuple(expected_shape):
            raise ValueError(
                f"out shape {tuple(out.shape)} != expected {expected_shape}")
        if out.dtype != input_array.dtype or out.device != input_array.device:
            raise TypeError("out must match input dtype/device")
        restored = out
    else:
        restored = torch.empty(expected_shape, dtype=input_array.dtype,
                               device=input_array.device)
    restored[..., even_mask] = input_array[0].reshape(*prefix_shape, -1)
    restored[..., odd_mask] = input_array[1].reshape(*prefix_shape, -1)
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::DEFINE:\n Restored Array Shape: "
              f"{tuple(restored.shape)}")
    return restored


class HoppingTorch:
    """Single-rank torch reference for upstream ``pyqcu.torch.dslash.hopping``:
    builds directional full hopping matrices ``M_plus_list``/``M_minus_list``
    (``[12,12,X,Y,Z,T]``) and optional parity sectors
    ``M_e_plus_list``/``M_o_plus_list`` etc (``[12,12,X,Y,Z,T/2]``).
    ``matvec``/``matvec_batch`` act on flattened ``[12,X,Y,Z,T]`` /
    ``[B,12,X,Y,Z,T]`` fields; ``matvec_eo``/``matvec_oe`` act on compact
    ``[12,X,Y,Z,T/2]`` fields via single-rank full expansion."""

    def __init__(self, U=None, kappa=0.1, u_0=1.0,
                 support_parity: bool = False, parity_only: bool = False,
                 boundary_phase=None, t_boundary=None):
        self.rank = 0
        self.comm = None
        self.support_parity = bool(support_parity)
        self.parity_only = bool(parity_only and support_parity)
        self.boundary_phase = normalize_boundary_phase_torch(
            boundary_phase, t_boundary)
        self.kappa = float(kappa)
        self.u_0 = float(u_0)
        self.grid_size = (1, 1, 1, 1)
        self.grid_index = (0, 0, 0, 0)
        self.rank_plus_list = [0, 0, 0, 0]
        self.rank_minus_list = [0, 0, 0, 0]
        self.U = U
        self.M_plus_list = [None, None, None, None]
        self.M_minus_list = [None, None, None, None]
        if self.support_parity:
            self.M_e_plus_list = [None, None, None, None]
            self.M_e_minus_list = [None, None, None, None]
            self.M_o_plus_list = [None, None, None, None]
            self.M_o_minus_list = [None, None, None, None]
        if U is not None:
            for ward in range(4):
                mp = give_hopping_plus_torch(
                    ward, U, kappa=kappa, u_0=u_0,
                    boundary_phase=self.boundary_phase)
                mm = give_hopping_minus_torch(
                    ward, U, kappa=kappa, u_0=u_0,
                    boundary_phase=self.boundary_phase)
                if self.support_parity:
                    pe = oooxyzt2poooxyzt_torch(mp)
                    pm = oooxyzt2poooxyzt_torch(mm)
                    self.M_e_plus_list[ward] = pe[0]
                    self.M_o_plus_list[ward] = pe[1]
                    self.M_e_minus_list[ward] = pm[0]
                    self.M_o_minus_list[ward] = pm[1]
                if not self.parity_only:
                    self.M_plus_list[ward] = mp
                    self.M_minus_list[ward] = mm

    def matvec_plus(self, ward: int, src: torch.Tensor) -> torch.Tensor:
        if self.parity_only or self.M_plus_list[ward] is None:
            if self.parity_only:
                raise RuntimeError(
                    "full hopping stencils were released by parity_only=True")
        return give_wilson_plus_torch(ward, src, self.M_plus_list[ward])

    def matvec_minus(self, ward: int, src: torch.Tensor) -> torch.Tensor:
        if self.parity_only or self.M_minus_list[ward] is None:
            if self.parity_only:
                raise RuntimeError(
                    "full hopping stencils were released by parity_only=True")
        return give_wilson_minus_torch(ward, src, self.M_minus_list[ward])

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        dest = torch.zeros_like(src)
        for ward in range(4):
            dest = dest + self.matvec_plus(ward, src)
            dest = dest + self.matvec_minus(ward, src)
        return dest

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        if src.ndim != 6:
            raise ValueError(
                "batch hopping source must be [B,E,X,Y,Z,T], got "
                f"{tuple(src.shape)}")
        dtype = src.dtype
        device = src.device
        work = src
        if self.M_plus_list[0] is not None:
            mat = self.M_plus_list[0]
            if work.dtype != mat.dtype or work.device != mat.device:
                work = work.to(dtype=mat.dtype, device=mat.device)
        dest = torch.zeros_like(work)
        for ward in range(4):
            dim = ward - 4
            sp = roll(work, -1, dim)
            dest = dest + torch.einsum(
                "Eexyzt,bexyzt->bExyzt", self.M_plus_list[ward], sp)
            sm = roll(work, 1, dim)
            dest = dest + torch.einsum(
                "Eexyzt,bexyzt->bExyzt", self.M_minus_list[ward], sm)
        return dest.to(dtype=dtype, device=device)

    batch_apply = matvec_batch

    def _expand_parity(self, src: torch.Tensor, parity: int):
        shape = src.shape
        x, y, z, ht = [int(v) for v in shape[-4:]]
        blocks = torch.zeros([2, shape[0], x, y, z, ht],
                             dtype=src.dtype, device=src.device)
        blocks[parity] = src
        return poooxyzt2oooxyzt_torch(blocks)

    def matvec_eo(self, src_o: torch.Tensor) -> torch.Tensor:
        full = self._expand_parity(src_o, 1)
        image = self.matvec(full)
        return oooxyzt2poooxyzt_torch(image)[0]

    def matvec_oe(self, src_e: torch.Tensor) -> torch.Tensor:
        full = self._expand_parity(src_e, 0)
        image = self.matvec(full)
        return oooxyzt2poooxyzt_torch(image)[1]


def _slice_dim_torch(dims_num: int = 4, ward: int = 0,
                     start=None, stop=None, step: int = 2,
                     point=None) -> tuple:
    """Upstream ``pyqcu.tools.slice_dim``: slice a lattice ward axis
    (positive ward indices map to the trailing XYZT axes)."""
    slices = [slice(None)] * dims_num
    index = ward - 4 if ward >= 0 else ward
    if point is None:
        slices[index] = slice(start, stop, step)
    else:
        slices[index] = point
    return tuple(slices)


class OperatorTorch:
    """Single-rank torch reference for upstream ``pyqcu.torch.dslash.operator``:
    ``D = hopping + sitting`` with canonical ``[4,3,X,Y,Z,T]`` or flattened
    ``[12,X,Y,Z,T]`` fields, batched ``matvec_batch``, compact parity blocks
    ``eo/oe/ee/oo`` and Schur helpers ``matvec_parity``/``give_b_parity``/
    ``give_x_e``/``matvec_all``.  ``parity_only=True`` releases full hopping
    stencils after compact block construction.  When ``fine_hopping``,
    ``fine_sitting`` and ``local_ortho_null_vecs`` are all supplied, construction
    materializes the blocked Galerkin coarse operator ``P^H D_fine P`` on
    ``[E,X,Y,Z,T]`` (coarsening factor 2)."""

    def __init__(self, U=None, clover_term=None, clover_ee_inv=None,
                 clover_oo_inv=None, fine_hopping=None, fine_sitting=None,
                 local_ortho_null_vecs=None, kappa=0.1, u_0=1.0,
                 support_parity: bool = False, parity_only: bool = False,
                 verbose: bool = True, boundary_phase=None, t_boundary=None):
        self.hopping = HoppingTorch(
            U=U, kappa=kappa, u_0=u_0, support_parity=support_parity,
            parity_only=parity_only, boundary_phase=boundary_phase,
            t_boundary=t_boundary)
        self.sitting = SittingTorch(
            clover_term=clover_term, clover_ee_inv=clover_ee_inv,
            clover_oo_inv=clover_oo_inv, support_parity=support_parity,
            parity_only=parity_only)
        self.boundary_phase = self.hopping.boundary_phase
        self.parity_only = self.hopping.parity_only
        self.verbose = bool(verbose)
        if (fine_hopping is not None and fine_sitting is not None and
                local_ortho_null_vecs is not None):
            # Port of upstream torch coarse-Galerkin probe (coarsening factor
            # 2 on every axis).  P^H D P is stored in the same sitting plus
            # directional hopping representation as the fine operator.
            shape = local_ortho_null_vecs.shape  # EeXxYyZzTt
            coarse_shape = [int(shape[-8]), int(shape[-6]),
                            int(shape[-4]), int(shape[-2])]
            coarse_dof = int(shape[0])
            zero = torch.zeros(
                size=[coarse_dof, coarse_dof] + coarse_shape,
                dtype=local_ortho_null_vecs.dtype,
                device=local_ortho_null_vecs.device)
            self.sitting.M = zero.clone()
            for ward in range(4):
                self.hopping.M_plus_list[ward] = torch.zeros_like(
                    self.sitting.M)
                self.hopping.M_minus_list[ward] = torch.zeros_like(
                    self.sitting.M)
            for e in range(coarse_dof):
                for ward in range(4):
                    for parity in (0, 1):
                        _src_c = torch.zeros_like(self.sitting.M[0])
                        _src_c[e][_slice_dim_torch(
                            ward=ward, start=parity)] = 1.0
                        _src_f = prolong_torch(local_ortho_null_vecs, _src_c)
                        _dest_plus = restrict_torch(
                            local_ortho_null_vecs,
                            fine_hopping.matvec_plus(ward=ward, src=_src_f))
                        _dest_minus = restrict_torch(
                            local_ortho_null_vecs,
                            fine_hopping.matvec_minus(ward=ward, src=_src_f))
                        sel_same = _slice_dim_torch(
                            dims_num=5, ward=ward, start=parity)
                        sel_other = _slice_dim_torch(
                            dims_num=5, ward=ward, start=1 - parity)
                        self.sitting.M[:, e][sel_same] += (
                            _dest_plus[sel_same].clone())
                        self.sitting.M[:, e][sel_same] += (
                            _dest_minus[sel_same].clone())
                        self.hopping.M_plus_list[ward][:, e][sel_other] = (
                            _dest_plus[sel_other].clone())
                        self.hopping.M_minus_list[ward][:, e][sel_other] = (
                            _dest_minus[sel_other].clone())
                _src_c = torch.zeros_like(self.sitting.M[0])
                _src_c[e] = 1.0
                _src_f = prolong_torch(local_ortho_null_vecs, _src_c)
                _dest = restrict_torch(
                    local_ortho_null_vecs, fine_sitting.matvec(_src_f))
                self.sitting.M[:, e] += _dest.clone()
            # Materialized coarse sitting must not be skipped by SittingTorch's
            # pure-Wilson identity short-circuit (same as upstream).
            self.sitting.has_clover = True

    def matvec(self, src: torch.Tensor) -> torch.Tensor:
        canonical = (src.ndim == 6 and src.shape[0] == 4
                     and src.shape[1] == 3)
        flat = (src.reshape([12] + list(src.shape)[2:]) if canonical else src)
        if self.parity_only:
            dest = self.matvec_all(flat)
            return (dest.reshape([4, 3] + list(src.shape)[2:])
                    if canonical else dest)
        dest = self.hopping.matvec(flat) + self.sitting.matvec(flat)
        return (dest.reshape([4, 3] + list(src.shape)[2:])
                if canonical else dest)

    def matvec_batch(self, src: torch.Tensor) -> torch.Tensor:
        if self.parity_only:
            return torch.stack([self.matvec(item) for item in src], dim=0)
        if src.ndim == 7 and src.shape[1] == 4 and src.shape[2] == 3:
            flat = src.reshape([src.shape[0], 12] + list(src.shape)[3:])
            dest = (self.hopping.matvec_batch(flat) +
                    self.sitting.matvec_batch(flat))
            return dest.reshape([src.shape[0], 4, 3] + list(src.shape)[3:])
        if src.ndim != 6:
            raise ValueError(
                "batch dslash source must be [B,E,X,Y,Z,T] or "
                f"[B,4,3,X,Y,Z,T], got {tuple(src.shape)}")
        return self.hopping.matvec_batch(src) + self.sitting.matvec_batch(src)

    batch_apply = matvec_batch

    def matvec_eo(self, src_o: torch.Tensor) -> torch.Tensor:
        dtype = src_o.dtype
        device = src_o.device
        dest = torch.zeros_like(src_o)
        for ward in range(4):
            hop_p = self.hopping.M_e_plus_list[ward]
            hop_m = self.hopping.M_e_minus_list[ward]
            work = src_o
            if (work.dtype != hop_p.dtype or
                    work.device != hop_p.device):
                work = work.to(dtype=hop_p.dtype, device=hop_p.device)
            dest = dest + give_wilson_plus_torch(
                ward, work, hop_p, parity=1 if ward == 3 else None)
            dest = dest + give_wilson_minus_torch(
                ward, work, hop_m, parity=1 if ward == 3 else None)
        return dest.to(dtype=dtype, device=device)

    def matvec_oe(self, src_e: torch.Tensor) -> torch.Tensor:
        dtype = src_e.dtype
        device = src_e.device
        dest = torch.zeros_like(src_e)
        for ward in range(4):
            hop_p = self.hopping.M_o_plus_list[ward]
            hop_m = self.hopping.M_o_minus_list[ward]
            work = src_e
            if (work.dtype != hop_p.dtype or
                    work.device != hop_p.device):
                work = work.to(dtype=hop_p.dtype, device=hop_p.device)
            dest = dest + give_wilson_plus_torch(
                ward, work, hop_p, parity=0 if ward == 3 else None)
            dest = dest + give_wilson_minus_torch(
                ward, work, hop_m, parity=0 if ward == 3 else None)
        return dest.to(dtype=dtype, device=device)

    def _sitting_apply(self, matrix, src):
        if not self.sitting.has_clover:
            return src
        return torch.einsum("EeXYZT,eXYZT->EXYZT", matrix, src)

    def _sitting_apply_batch(self, matrix, src):
        if not self.sitting.has_clover:
            return src
        return torch.einsum("EeXYZT,beXYZT->bEXYZT", matrix, src)

    def matvec_ee(self, src_e: torch.Tensor) -> torch.Tensor:
        if not self.sitting.has_clover:
            return src_e
        return self._sitting_apply(self.sitting.M_e, src_e)

    def matvec_oo(self, src_o: torch.Tensor) -> torch.Tensor:
        if not self.sitting.has_clover:
            return src_o
        return self._sitting_apply(self.sitting.M_o, src_o)

    def matvec_ee_inv(self, src_e: torch.Tensor) -> torch.Tensor:
        if not self.sitting.has_clover:
            return src_e
        return self._sitting_apply(self.sitting.M_e_inv, src_e)

    def matvec_oo_inv(self, src_o: torch.Tensor) -> torch.Tensor:
        if not self.sitting.has_clover:
            return src_o
        return self._sitting_apply(self.sitting.M_o_inv, src_o)

    def matvec_parity(self, src_o: torch.Tensor) -> torch.Tensor:
        return self.matvec_oo(src_o) - self.matvec_oe(
            self.matvec_ee_inv(self.matvec_eo(src_o)))

    def _parity_batch_hop(self, src, ward, stencil, plus, parity):
        dim = int(ward) - 4
        shifted = roll(src, shifts=-1 if plus else 1, dims=dim)
        if parity is not None:
            # The time-hop mask is direction-dependent (upstream convention):
            # give_wilson_plus keeps even sites for parity=1 (odd for 0), while
            # give_wilson_minus keeps the opposite.
            if plus:
                mask_eo = 0 if parity == 1 else 1
            else:
                mask_eo = 1 if parity == 1 else 0
            mask = _eo_mask_torch(src, mask_eo)
            shifted[..., mask] = src[..., mask]
        return torch.einsum("Eexyzt,bexyzt->bExyzt", stencil, shifted)

    def matvec_eo_batch(self, src_o):
        dest = torch.zeros_like(src_o)
        for ward in range(4):
            # Functional adds (not in-place) avoid a SWPyTorch 1.13
            # complex-Tensor __iadd__ dispatch failure on this batch path;
            # same ward order gives identical arithmetic to upstream +=.
            dest = dest + self._parity_batch_hop(
                src_o, ward, self.hopping.M_e_plus_list[ward], True,
                1 if ward == 3 else None)
            dest = dest + self._parity_batch_hop(
                src_o, ward, self.hopping.M_e_minus_list[ward], False,
                1 if ward == 3 else None)
        return dest

    def matvec_oe_batch(self, src_e):
        dest = torch.zeros_like(src_e)
        for ward in range(4):
            dest = dest + self._parity_batch_hop(
                src_e, ward, self.hopping.M_o_plus_list[ward], True,
                0 if ward == 3 else None)
            dest = dest + self._parity_batch_hop(
                src_e, ward, self.hopping.M_o_minus_list[ward], False,
                0 if ward == 3 else None)
        return dest

    def matvec_ee_batch(self, src_e):
        return self._sitting_apply_batch(self.sitting.M_e, src_e)

    def matvec_oo_batch(self, src_o):
        return self._sitting_apply_batch(self.sitting.M_o, src_o)

    def matvec_ee_inv_batch(self, src_e):
        return self._sitting_apply_batch(self.sitting.M_e_inv, src_e)

    def matvec_oo_inv_batch(self, src_o):
        return self._sitting_apply_batch(self.sitting.M_o_inv, src_o)

    def matvec_parity_batch(self, src_o):
        return self.matvec_oo_batch(src_o) - self.matvec_oe_batch(
            self.matvec_ee_inv_batch(self.matvec_eo_batch(src_o)))

    def give_b_parity(self, b_e: torch.Tensor, b_o: torch.Tensor):
        return -self.matvec_oe(self.matvec_ee_inv(b_e)) + b_o

    def give_x_e(self, b_e: torch.Tensor, x_o: torch.Tensor):
        return self.matvec_ee_inv(b_e - self.matvec_eo(x_o))

    def give_b_parity_batch(self, b_e, b_o):
        return -self.matvec_oe_batch(self.matvec_ee_inv_batch(b_e)) + b_o

    def give_x_e_batch(self, b_e, x_o):
        return self.matvec_ee_inv_batch(b_e - self.matvec_eo_batch(x_o))

    def matvec_eeo(self, src_e: torch.Tensor, src_o: torch.Tensor):
        return self.matvec_eo(src_o) + self.matvec_ee(src_e)

    def matvec_oeo(self, src_e: torch.Tensor, src_o: torch.Tensor):
        return self.matvec_oe(src_e) + self.matvec_oo(src_o)

    def matvec_all(self, src: torch.Tensor) -> torch.Tensor:
        src_eo = oooxyzt2poooxyzt_torch(src)
        dest_e = self.matvec_eeo(src_eo[0], src_eo[1])
        dest_o = self.matvec_oeo(src_eo[0], src_eo[1])
        return poooxyzt2oooxyzt_torch(torch.stack([dest_e, dest_o], dim=0))

    def matvec_parity4fermion(self, fermion_in_o):
        return self.matvec_parity(
            fermion_in_o.reshape([12] + list(fermion_in_o.shape)[2:])
        ).reshape(fermion_in_o.shape)

    def give_b_parity4fermion(self, fermion_in_e, fermion_in_o):
        return self.give_b_parity(
            fermion_in_e.reshape([12] + list(fermion_in_e.shape)[2:]),
            fermion_in_o.reshape([12] + list(fermion_in_o.shape)[2:])
        ).reshape(fermion_in_e.shape)

    def give_x_e4fermion(self, fermion_in_e, fermion_out_o):
        return self.give_x_e(
            fermion_in_e.reshape([12] + list(fermion_in_e.shape)[2:]),
            fermion_out_o.reshape([12] + list(fermion_out_o.shape)[2:])
        ).reshape(fermion_in_e.shape)


from dataclasses import dataclass as _dataclass
from enum import Enum as _Enum
from types import MappingProxyType as _MappingProxyType


class ResidualScope(str, _Enum):
    """Equation whose residual is reported by a solver result (local mirror of
    upstream ``pyqcu.api.ResidualScope``)."""

    FULL = "full"
    MATPC = "matpc"
    SCHUR = "schur"
    NORMAL = "normal"
    PRECONDITIONED = "preconditioned"
    UNKNOWN = "unknown"


@_dataclass(frozen=True)
class LatticeGeometry:
    """Local lattice geometry (lightweight mirror of upstream API model)."""

    local_shape: tuple
    dtype: str
    process_grid: tuple = (1, 1, 1, 1)
    parity: int | None = None
    layout: str = "xyzt"

    def __post_init__(self):
        shape = tuple(int(v) for v in self.local_shape)
        grid = tuple(int(v) for v in self.process_grid)
        if len(shape) != 4 or any(v <= 0 for v in shape):
            raise ValueError("local_shape must contain four positive integers")
        if len(grid) != 4 or any(v <= 0 for v in grid):
            raise ValueError("process_grid must contain four positive integers")
        parity = None if self.parity is None else int(self.parity)
        if parity not in (None, 0, 1):
            raise ValueError("parity must be None, 0, or 1")
        if parity is not None and shape[3] % 2:
            raise ValueError("parity geometry requires an even local T extent")
        dtype = str(self.dtype).strip().lower().replace("-", "_")
        layout = str(self.layout).strip().lower().replace("-", "_")
        if not dtype or not layout:
            raise ValueError("dtype/layout must not be empty")
        object.__setattr__(self, "local_shape", shape)
        object.__setattr__(self, "process_grid", grid)
        object.__setattr__(self, "parity", parity)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "layout", layout)

    @property
    def full_shape(self):
        return tuple(self.local_shape)

    @property
    def volume(self):
        result = 1
        for extent in self.local_shape:
            result *= extent
        return result

    @property
    def local_sites(self):
        return self.volume if self.parity is None else self.volume // 2


@_dataclass(frozen=True)
class BackendCapabilities:
    """Capability declaration (lightweight mirror of upstream API model)."""

    backend: str
    variant: str | None = None
    full_coarse: bool = False
    compact_coarse: bool = False
    parity: bool = False
    matpc: bool = False
    adjoint: bool = False
    persistent_hierarchy: bool = False
    persistent_workspace: bool = False
    overlap_halo: bool = False
    mixed_precision: bool = False
    warm_start: bool = False
    cuda_graph: bool = False
    nvshmem: bool = False
    hpd_cg: bool = False
    normal_cg: bool = False
    schur_cg: bool = False
    native_krylov: bool = False
    python_krylov: bool = False
    block_krylov: bool = False
    supported_precisions: tuple = ()
    max_levels: int | None = None
    cache_schema: str | None = None

    def __post_init__(self):
        backend = str(self.backend).strip().lower().replace("-", "_")
        if not backend:
            raise ValueError("backend must not be empty")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "supported_precisions",
                           tuple(str(v).strip().lower().replace("-", "_")
                                 for v in self.supported_precisions))


def _dtype_name_torch(dtype):
    if dtype == torch.complex64:
        return "c64"
    if dtype == torch.complex128:
        return "c128"
    raise TypeError("operator supports complex64 or complex128 only")


def _gamma5_apply_torch(value: torch.Tensor) -> torch.Tensor:
    original_shape = tuple(value.shape)
    if len(original_shape) < 2:
        raise ValueError("fermion field must have spin/color dimensions")
    if int(original_shape[0]) == 12:
        structured = value.reshape(4, 3, *original_shape[1:])
        flattened = True
    elif int(original_shape[0]) == 4 and int(original_shape[1]) == 3:
        structured = value
        flattened = False
    else:
        raise ValueError("fermion field must be [12,...] or [4,3,...]")
    matrix = gamma5_torch(value.device, value.dtype)
    result = torch.einsum("ab,bcxyzt->acxyzt", matrix, structured)
    return result.reshape(original_shape) if flattened else result


class TorchLinearOperator:
    """Lightweight local mirror of upstream ``TorchLinearOperator`` adapter:
    exposes an ``OperatorTorch``-like object through ``apply``/``apply_adjoint``/
    ``diagonal``/``apply_normal``/``capability_report`` in full or Schur mode."""

    backend = "torch"

    def __init__(self, operator, *, mode: str = "full"):
        mode_name = str(mode).strip().lower().replace("-", "_")
        aliases = {"full": "full", "schur": "schur", "parity": "schur"}
        if mode_name not in aliases:
            raise ValueError("mode must be full, schur, or parity")
        self._mode = aliases[mode_name]
        self.operator = operator
        gauge = getattr(getattr(operator, "hopping", None), "U", None)
        if gauge is None:
            raise ValueError(
                "TorchLinearOperator requires a physical gauge field")
        self._shape = tuple(int(value) for value in gauge.shape[-4:])
        self._dtype = _dtype_name_torch(gauge.dtype)
        self.geometry = LatticeGeometry(
            local_shape=self._shape, dtype=self._dtype,
            process_grid=(1, 1, 1, 1),
            parity=(1 if self._mode == "schur" else None), layout="xyzt")
        self.residual_scope = (
            ResidualScope.FULL if self._mode == "full"
            else ResidualScope.SCHUR)
        self.capabilities = _MappingProxyType({
            "adjoint": True,
            "parity": bool(getattr(operator, "hopping", None) is not None),
            "matpc": False,
            "python_krylov": True,
            "native_krylov": False,
            "hpd_cg": False,
        })

    def apply(self, x, *, parity=None, adjoint: bool = False):
        if adjoint:
            return self.apply_adjoint(x, parity=parity)
        if self._mode == "full":
            if parity is not None:
                raise ValueError(
                    "full TorchLinearOperator does not accept parity")
            return self.operator.matvec(x)
        if parity not in (None, 1):
            raise ValueError("Torch Schur adapter acts on parity=1")
        if x.ndim >= 2 and int(x.shape[0]) == 4 and int(x.shape[1]) == 3:
            return self.operator.matvec_parity4fermion(x)
        return self.operator.matvec_parity(x)

    def apply_adjoint(self, x, *, parity=None):
        return _gamma5_apply_torch(
            self.apply(_gamma5_apply_torch(x), parity=parity))

    def diagonal(self, parity=None):
        if self._mode != "full" or parity is not None:
            raise NotImplementedError(
                "Schur adapter does not provide a diagonal")
        gauge = self.operator.hopping.U
        if getattr(self.operator.sitting, "clover_term", None) is None:
            return torch.eye(12, dtype=gauge.dtype, device=gauge.device).reshape(
                12, 12, 1, 1, 1, 1).expand(12, 12, *self._shape).clone()
        M = self.operator.sitting.M
        diagonal = torch.einsum("iixyzt->ixyzt", M)
        identity = torch.eye(12, dtype=diagonal.dtype, device=diagonal.device)
        return identity.reshape(12, 12, 1, 1, 1, 1) * diagonal[None, ...]

    def apply_normal(self, x, *, parity=None):
        return self.apply_adjoint(self.apply(x, parity=parity),
                                  parity=parity)

    def apply_matpc(self, x, *, parity=None):
        raise NotImplementedError(
            "TorchLinearOperator does not expose a normalized MATPC view")

    def capability_report(self):
        return BackendCapabilities(
            backend="torch", parity=bool(self.capabilities["parity"]),
            adjoint=True, python_krylov=True,
            supported_precisions=("c64", "c128"))


def save_tensor_h5_torch(tensor: torch.Tensor, file_name: str,
                         dataset: str = "data", verbose: bool = False):
    """Save one tensor to HDF5 (upstream ``pyqcu.tools.save_tensor_h5``)."""
    import h5py
    arr = tensor.detach().cpu().contiguous().numpy()
    with h5py.File(file_name, "w") as f:
        f.create_dataset(dataset, data=arr)
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::IO:\n Tensor {tuple(tensor.shape)} saved "
              f"to {file_name} (dataset='{dataset}')")


def load_tensor_h5_torch(file_name: str, dataset: str = "data",
                         device=torch.device("cpu"),
                         verbose: bool = False) -> torch.Tensor:
    """Load one tensor from HDF5 (upstream ``pyqcu.tools.load_tensor_h5``)."""
    import h5py
    with h5py.File(file_name, "r") as f:
        arr = f[dataset][...]
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::IO:\n Tensor {arr.shape} loaded from "
              f"{file_name} (dataset='{dataset}')")
    return torch.from_numpy(arr).to(device=device)


def _norm_device_torch(device) -> torch.device:
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def _ram_available_bytes_torch() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        for line in open("/proc/meminfo", encoding="ascii").read().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 4 * 1024 ** 3


def _vram_available_bytes_torch(device) -> int:
    d = _norm_device_torch(device)
    if d.type != "cuda":
        return 1 << 62
    try:
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(d)
            return int(free)
    except Exception:
        pass
    try:
        props = torch.cuda.get_device_properties(d)
        return max(0, int(props.total_memory) -
                   int(torch.cuda.memory_allocated(d)))
    except Exception:
        return 0


class HierarchicalTensorTorch:
    """Three-tier VRAM/RAM/disk storage for one tensor (single-host torch
    reference of upstream ``HierarchicalTensor``)."""

    def __init__(self, tensor: torch.Tensor, name: str, cache_dir,
                 keep_ram: bool = True):
        from pathlib import Path
        import threading
        import time
        self.name = name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.disk_path = self.cache_dir / f"hier_{name}.h5"
        self.shape = tuple(tensor.shape)
        self.dtype = tensor.dtype
        self.keep_ram = keep_ram
        self.vram = tensor
        self.ram = None
        self.on_disk = False
        self.lock = threading.RLock()
        self.last_access = time.time()

    def offload_to_ram(self) -> bool:
        with self.lock:
            if self.vram is None:
                return False
            try:
                needed = self.vram.numel() * self.vram.element_size()
                if _ram_available_bytes_torch() < needed * 1.2:
                    return self.offload_to_disk()
                self.ram = self.vram.detach().cpu()
                del self.vram
                self.vram = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.last_access = __import__("time").time()
                return True
            except Exception:
                return self.offload_to_disk()

    def offload_to_disk(self) -> bool:
        with self.lock:
            src = self.vram if self.vram is not None else self.ram
            if src is None and not self.on_disk:
                return False
            try:
                if src is not None:
                    save_tensor_h5_torch(src, str(self.disk_path))
                    self.on_disk = True
                    if self.vram is not None:
                        self.vram = None
                    if self.ram is not None:
                        self.ram = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                self.last_access = __import__("time").time()
                return True
            except Exception as exc:
                print(f"[Hierarchical] offload_to_disk {self.name} failed {exc}")
                return False

    def to_device(self, device) -> torch.Tensor:
        import time
        with self.lock:
            device = _norm_device_torch(device)
            if self.vram is not None and self.vram.device == device:
                self.last_access = time.time()
                return self.vram
            if self.on_disk:
                t = load_tensor_h5_torch(str(self.disk_path), device=device)
                self.vram = t
                self.last_access = time.time()
                return self.vram
            if self.ram is not None:
                needed = self.ram.numel() * self.ram.element_size()
                if _vram_available_bytes_torch(device) < needed * 1.2:
                    raise RuntimeError(
                        f"VRAM insufficient for {self.name} "
                        f"{needed / 1e9:.2f}GB")
                self.vram = self.ram.to(device, non_blocking=True)
                if not self.keep_ram:
                    self.ram = None
                self.last_access = time.time()
                return self.vram
            raise RuntimeError(
                f"[Hierarchical] {self.name} has no data in any tier")

    def is_on_vram(self) -> bool:
        return self.vram is not None

    def memory_tier(self) -> str:
        if self.vram is not None:
            return "VRAM"
        if self.ram is not None:
            return "RAM"
        if self.on_disk:
            return "DISK"
        return "NONE"


class HierarchicalCacheTorch:
    """Multi-tensor LRU hierarchical cache (reference of upstream
    ``HierarchicalCache``)."""

    def __init__(self, cache_dir):
        from pathlib import Path
        import threading
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tensors = {}
        self.lock = threading.Lock()

    def register(self, name: str, tensor: torch.Tensor,
                 keep_ram: bool = True):
        with self.lock:
            ht = HierarchicalTensorTorch(
                tensor, name, cache_dir=self.cache_dir, keep_ram=keep_ram)
            self.tensors[name] = ht
            return ht

    def get(self, name: str, device):
        ht = self.tensors.get(name)
        if ht is None:
            raise KeyError(f"[HierarchicalCache] {name} not found")
        return ht.to_device(device)

    def offload_lru(self, device, needed_bytes: int):
        with self.lock:
            device = _norm_device_torch(device)
            candidates = sorted(self.tensors.values(),
                                key=lambda x: x.last_access)
            for ht in candidates:
                if _vram_available_bytes_torch(device) >= needed_bytes * 1.2:
                    break
                if ht.is_on_vram() and ht.vram.device == device:
                    if ht.name == getattr(ht, "_exclude", None):
                        continue
                    if (_ram_available_bytes_torch() >
                            ht.vram.numel() * ht.vram.element_size() * 1.2):
                        ht.offload_to_ram()
                    else:
                        ht.offload_to_disk()

    def status(self):
        return {k: v.memory_tier() for k, v in self.tensors.items()}


def offload_to_ram_torch(tensor: torch.Tensor) -> torch.Tensor:
    cpu = tensor.detach().cpu()
    del tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cpu


def offload_to_disk_torch(tensor: torch.Tensor, path: str,
                          dataset: str = "data") -> None:
    save_tensor_h5_torch(tensor, path, dataset=dataset)
    del tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reload_to_vram_torch(path: str, dataset: str, device) -> torch.Tensor:
    return load_tensor_h5_torch(path, dataset=dataset, device=device)


# ---------------------------------------------------------------------------
# DEPRECATED upstream (2026-12-26): strict-MG / strict Galerkin reference
# helpers were ported earlier; per user instruction deprecated paths are no
# longer ported/expanded.  Keep these historical helpers frozen for existing
# callers/tests; new alignment work uses logs/v20261227.txt (taskbook) and the
# supported Legacy-MG path only.
# ---------------------------------------------------------------------------


def _strict_shape4_torch(value, name):
    if len(value) != 4:
        raise ValueError(f"{name} must have four dimensions, got {tuple(value)}")
    result = tuple(int(x) for x in value)
    if any(x <= 0 for x in result):
        raise ValueError(f"{name} extents must be positive, got {result}")
    return result


def _strict_signed_displacement_torch(value, extent):
    if extent == 1:
        return 0
    value %= extent
    if value > extent // 2:
        value -= extent
    return value


def _strict_displacement_torch(source, target, shape):
    return tuple(_strict_signed_displacement_torch(
        source[d] - target[d], shape[d]) for d in range(4))


def _strict_target_entries_torch(source, shape):
    from itertools import product
    ordered = {}

    def add(target):
        key = _strict_displacement_torch(source, target, shape)
        if target in ordered and ordered[target] != key:
            raise RuntimeError(
                f"periodic fold displacement conflict: source={source}, "
                f"target={target}, {ordered[target]} != {key}")
        ordered[target] = key

    add(source)
    for dim in range(4):
        for step in (-1, 1):
            target = list(source)
            target[dim] = (target[dim] + step) % shape[dim]
            add(tuple(target))
    return tuple(ordered.items())


def _strict_source_color_groups_torch(shape):
    from itertools import product
    groups = []
    occupied_targets = []
    for parity in product((0, 1), repeat=4):
        for source in product(*(range(parity[d], shape[d], 2)
                                for d in range(4))):
            targets = {t for t, _ in _strict_target_entries_torch(source, shape)}
            for color, occupied in enumerate(occupied_targets):
                if targets.isdisjoint(occupied):
                    groups[color].append(source)
                    occupied.update(targets)
                    break
            else:
                occupied_targets.append(set(targets))
                groups.append([source])
    return tuple(tuple(group) for group in groups)


def strict_galerkin_memory_model_torch(
        *, coarse_dof: int, fine_dof: int, fine_shape, coarse_shape,
        block_size, site_batch_size: int, element_size: int,
        include_raw_links: bool = True, retain_blocks: bool = False):
    """Memory model for upstream ``strict_galerkin_memory_model`` (local
    single-rank geometry; returns the same accounting dictionary keys)."""
    from math import prod
    fine = _strict_shape4_torch(fine_shape, "fine_shape")
    coarse = _strict_shape4_torch(coarse_shape, "coarse_shape")
    block = _strict_shape4_torch(block_size, "block_size")
    probe = coarse
    E, e, K, s = int(coarse_dof), int(fine_dof), int(site_batch_size), int(element_size)
    if min(E, e, K, s) <= 0:
        raise ValueError("dof, site_batch_size, element_size must be positive")
    Vf, Vc, vb = prod(fine), prod(coarse), prod(block)
    Vp = prod(probe)
    entries = _strict_target_entries_torch((0, 0, 0, 0), probe)
    points = len(entries)
    nblocks = len({key for _, key in entries})
    packed_units = 10 + (8 if include_raw_links else 0)
    packed_elements = packed_units * E * E * Vc
    retained = nblocks * E * E * Vc if retain_blocks else 0
    transfer_elements = E * e * Vf
    batch_field_elements = 4 * K * E * e * Vf
    local_complex_elements = 2 * K * points * E * e * vb + K * points * E * E
    support_mask_bytes = K * Vf * max(1, s // 2)
    workspace_bytes = ((batch_field_elements + local_complex_elements) * s +
                       support_mask_bytes)
    return {
        "fine_volume": Vf, "coarse_volume": Vc,
        "aggregate_volume": vb, "support_points": points,
        "canonical_blocks": nblocks, "site_batch_size": K,
        "operator_calls": (Vp + K - 1) // K,
        "packed_asset_elements": packed_elements,
        "packed_asset_bytes": packed_elements * s,
        "retained_block_elements": retained,
        "retained_block_bytes": retained * s,
        "transfer_elements": transfer_elements,
        "transfer_bytes": transfer_elements * s,
        "workspace_upper_bytes": workspace_bytes,
        "cache_bytes": (packed_elements + transfer_elements) * s,
    }


def strict_galerkin_colored_memory_model_torch(
        *, coarse_dof: int, fine_dof: int, fine_shape, coarse_shape,
        block_size, column_batch_size: int,
        projection_site_batch_size: int, element_size: int,
        include_raw_links: bool = True, retain_blocks: bool = False):
    """Memory model for upstream ``strict_galerkin_colored_memory_model``."""
    from math import prod
    fine = _strict_shape4_torch(fine_shape, "fine_shape")
    coarse = _strict_shape4_torch(coarse_shape, "coarse_shape")
    block = _strict_shape4_torch(block_size, "block_size")
    probe = coarse
    E, e = int(coarse_dof), int(fine_dof)
    C, K, s = int(column_batch_size), int(projection_site_batch_size), int(element_size)
    if min(E, e, C, K, s) <= 0:
        raise ValueError("dof, batch size, element_size must be positive")
    C = min(C, E)
    Vf, Vc, vb = prod(fine), prod(coarse), prod(block)
    entries = _strict_target_entries_torch((0, 0, 0, 0), probe)
    points = len(entries)
    nblocks = len({key for _, key in entries})
    colors = len(_strict_source_color_groups_torch(probe))
    packed_units = 10 + (8 if include_raw_links else 0)
    packed_elements = packed_units * E * E * Vc
    retained = nblocks * E * E * Vc if retain_blocks else 0
    transfer_elements = E * e * Vf
    batch_field_elements = 4 * C * e * Vf
    local_complex_elements = (
        K * points * (E + C) * e * vb + K * points * E * C)
    support_mask_bytes = Vf * max(1, s // 2)
    workspace_bytes = (
        (batch_field_elements + local_complex_elements) * s +
        support_mask_bytes)
    return {
        "fine_volume": Vf, "coarse_volume": Vc,
        "aggregate_volume": vb, "support_points": points,
        "canonical_blocks": nblocks, "source_colors": colors,
        "column_batch_size": C, "projection_site_batch_size": K,
        "operator_calls": colors * ((E + C - 1) // C),
        "packed_asset_elements": packed_elements,
        "packed_asset_bytes": packed_elements * s,
        "retained_block_elements": retained,
        "retained_block_bytes": retained * s,
        "transfer_elements": transfer_elements,
        "transfer_bytes": transfer_elements * s,
        "workspace_upper_bytes": workspace_bytes,
        "cache_bytes": (packed_elements + transfer_elements) * s,
    }


def apply_strict_links_torch(links: torch.Tensor, value: torch.Tensor,
                             onsite=None) -> torch.Tensor:
    """Apply QUDA-stored forward/backward coarse links (upstream
    ``apply_strict_links``): links ``[2,4,E,E,X,Y,Z,T]``, value
    ``[E,X,Y,Z,T]``, optional onsite block."""
    if links.ndim != 8 or tuple(int(x) for x in links.shape[:2]) != (2, 4):
        raise ValueError("links must be [2,4,E,E,X,Y,Z,T]")
    E = int(links.shape[2])
    shape = tuple(int(x) for x in links.shape[-4:])
    if tuple(int(x) for x in value.shape) != (E, *shape):
        raise ValueError(f"value must be [{E},*{shape}], got {tuple(value.shape)}")
    result = (torch.zeros_like(value) if onsite is None else
              torch.einsum("ijxyzt,jxyzt->ixyzt", onsite, value))
    for dim in range(4):
        result = result + torch.einsum(
            "ijxyzt,jxyzt->ixyzt", links[0, dim],
            torch.roll(value, -1, 1 + dim))
        stored_at_source = torch.roll(links[1, dim], 1, 2 + dim)
        result = result + torch.einsum(
            "ijxyzt,jxyzt->ixyzt",
            stored_at_source.transpose(0, 1).conj(),
            torch.roll(value, 1, 1 + dim))
    return result


@_dataclass
class StrictGalerkinResultTorch:
    """Packed strict Galerkin assets (reference of upstream
    ``StrictGalerkinResult``): assets/apply_raw/apply_preconditioned_hopping/
    apply_matpc/cache_payload (``install`` into a StrictCoarseOperator is not
    provided here)."""

    fine_shape: tuple
    coarse_shape: tuple
    block_size: tuple
    coarse_spin: int
    nvec: int
    fine_dof: int
    raw_links: object
    preconditioned_links: object
    onsite_pair: object
    blocks: object
    stats: object

    @property
    def coarse_dof(self):
        return int(self.coarse_spin * self.nvec)

    @property
    def X(self):
        return self.onsite_pair[0]

    @property
    def X_inv(self):
        return self.onsite_pair[1]

    def assets(self, include_raw_links: bool = True):
        if include_raw_links and self.raw_links is None:
            raise RuntimeError("raw_links unavailable (built with "
                               "include_raw_links=False)")
        return {
            "raw_links": self.raw_links if include_raw_links else None,
            "preconditioned_links": self.preconditioned_links,
            "onsite_pair": self.onsite_pair,
        }

    def apply_raw(self, value):
        if self.raw_links is None:
            raise RuntimeError("raw Y was not retained")
        return apply_strict_links_torch(self.raw_links, value, self.X)

    def apply_preconditioned_hopping(self, value):
        return apply_strict_links_torch(self.preconditioned_links, value)

    def apply_matpc(self, compact, parity: int = 0):
        from itertools import product
        parity = int(parity)
        if parity not in (0, 1):
            raise ValueError("parity must be 0 or 1")
        if any(extent > 1 and extent % 2 for extent in self.coarse_shape):
            raise ValueError(
                "periodic checkerboard requires every nontrivial coarse "
                "extent to be even")
        coords = list(product(*(range(int(e)) for e in self.coarse_shape)))
        target = [i for i, c in enumerate(coords) if (sum(c) & 1) == parity]
        other = [i for i, c in enumerate(coords) if (sum(c) & 1) != parity]
        E = self.coarse_dof
        if tuple(int(x) for x in compact.shape) != (E, len(target)):
            raise ValueError(
                f"MATPC field must be [{E},{len(target)}], got "
                f"{tuple(compact.shape)}")
        full = torch.zeros([E, *self.coarse_shape], dtype=compact.dtype,
                           device=compact.device)
        full.reshape(E, -1)[:, target] = compact
        first_full = self.apply_preconditioned_hopping(full)
        first = first_full.reshape(E, -1)[:, other]
        other_full = torch.zeros_like(full)
        other_full.reshape(E, -1)[:, other] = first
        second = self.apply_preconditioned_hopping(other_full)
        return compact - second.reshape(E, -1)[:, target]

    def cache_payload(self, null_vectors):
        expected = (self.coarse_dof, self.fine_dof,
                    self.coarse_shape[0], self.block_size[0],
                    self.coarse_shape[1], self.block_size[1],
                    self.coarse_shape[2], self.block_size[2],
                    self.coarse_shape[3], self.block_size[3])
        if tuple(int(x) for x in null_vectors.shape) != expected:
            raise ValueError(
                f"null_vectors must have blocked shape {expected}, got "
                f"{tuple(null_vectors.shape)}")
        return {
            "schema": {
                "name": "pyqsw.strict_galerkin_torch",
                "version": 1,
                "layout": "C-order; matrix,row-col,...xyzt",
                "parity_scope": "R/P views and MATPC only; assets full lattice",
                "backward_storage": "link at q-mu; dagger on gather",
                "coarse_spin": int(self.coarse_spin),
                "nvec": int(self.nvec),
                "coarse_dof": int(self.coarse_dof),
                "fine_dof": int(self.fine_dof),
                "dtype": str(self.onsite_pair.dtype),
                "raw_links_present": self.raw_links is not None,
                "fine_shape": self.fine_shape,
                "coarse_shape": self.coarse_shape,
                "block_size": self.block_size,
            },
            "null_vectors": null_vectors,
            "raw_links": self.raw_links,
            "preconditioned_links": self.preconditioned_links,
            "onsite_pair": self.onsite_pair,
        }


def _strict_call_batch_torch(operator, value, dtype, device):
    if hasattr(operator, "batch_apply"):
        out = operator.batch_apply(value)
    elif hasattr(operator, "matvec_batch"):
        out = operator.matvec_batch(value)
    elif callable(operator):
        out = operator(value)
    else:
        raise TypeError(
            "batch_matvec must be callable or provide batch_apply/matvec_batch")
    if out.dtype != dtype or out.device != device:
        raise ValueError("batch_matvec must preserve blocked dtype/device")
    return out


def _strict_blocked_site_torch(blocked, coord):
    return blocked[:, :, coord[0], :, coord[1], :, coord[2], :, coord[3], :]


def _strict_roll_site_torch(matrix, shift):
    result = matrix
    for dim, amount in enumerate(shift):
        if amount:
            result = torch.roll(result, shifts=amount, dims=2 + dim)
    return result


def _strict_action_links_torch(blocks, shape, template):
    forward, backward = [], []
    zero = torch.zeros_like(template)
    for dim, extent in enumerate(shape):
        if extent == 1:
            forward.append(zero)
            backward.append(zero)
            continue
        plus_key = tuple(1 if axis == dim else 0 for axis in range(4))
        minus_key = tuple(-1 if axis == dim else 0 for axis in range(4))
        plus = blocks.get(plus_key, zero)
        if extent == 2:
            forward.append(0.5 * plus)
            backward.append(0.5 * plus)
            continue
        forward.append(plus)
        backward.append(blocks.get(minus_key, zero))
    return forward, backward


def _finish_strict_galerkin_torch(
        *, blocks, fine_shape, coarse_shape, block_size, blocked, E, e,
        nvec, include_raw_links, retain_blocks, stats, started_at,
        verbose=False, output_dtype=None, output_device=None):
    from time import perf_counter
    zero_key = (0, 0, 0, 0)
    output_dtype = blocked.dtype if output_dtype is None else output_dtype
    output_device = blocked.device if output_device is None else output_device
    X = blocks[zero_key].to(device=output_device)
    site_matrix = X.permute(2, 3, 4, 5, 0, 1).reshape(-1, E, E)
    inverse = torch.linalg.inv(site_matrix)
    X_inv = inverse.reshape(*coarse_shape, E, E).permute(
        4, 5, 0, 1, 2, 3).contiguous()
    forward_links, backward_links = _strict_action_links_torch(
        blocks, coarse_shape, X)
    raw_links = (torch.zeros([2, 4, E, E, *coarse_shape],
                             dtype=output_dtype, device=output_device)
                 if include_raw_links else None)
    preconditioned = torch.zeros([2, 4, E, E, *coarse_shape],
                                 dtype=output_dtype, device=output_device)
    for dim in range(4):
        forward = forward_links[dim]
        backward = backward_links[dim]
        shift = tuple(-1 if axis == dim else 0 for axis in range(4))
        backward_storage = _strict_roll_site_torch(
            backward.conj().transpose(0, 1), shift)
        source_xinv = _strict_roll_site_torch(X_inv, shift)
        if raw_links is not None:
            raw_links[0, dim] = forward
            raw_links[1, dim] = backward_storage
        preconditioned[0, dim] = torch.einsum(
            "ijxyzt,jkxyzt->ikxyzt", X_inv, forward)
        preconditioned[1, dim] = torch.einsum(
            "ijxyzt,jkxyzt->ikxyzt", backward_storage,
            source_xinv.conj().transpose(0, 1))
    onsite_pair = torch.stack([X, X_inv], dim=0).to(
        dtype=output_dtype).contiguous()
    if raw_links is not None:
        raw_links = raw_links.contiguous()
    preconditioned = preconditioned.contiguous()
    elapsed = perf_counter() - started_at
    stats["elapsed_seconds"] = elapsed
    if verbose:
        print(f"PYQSW::TORCH_BACKEND::STRICT_GALERKIN:\n "
              f"{stats['scalar_columns']} columns in "
              f"{stats['operator_calls']} operator calls "
              f"({stats['probe_mode']}), {elapsed:.3f}s")
    return StrictGalerkinResultTorch(
        fine_shape=fine_shape, coarse_shape=coarse_shape,
        block_size=block_size, coarse_spin=2, nvec=nvec, fine_dof=e,
        raw_links=raw_links, preconditioned_links=preconditioned,
        onsite_pair=onsite_pair,
        blocks=blocks if retain_blocks else None, stats=stats)


def build_strict_galerkin_torch(
        transfer, batch_matvec, *, site_batch_size: int = 4,
        support_rtol: float = 1e-6, support_atol: float = 1e-12,
        check_fine_support: bool = True, include_raw_links: bool = True,
        retain_blocks: bool = False, max_workspace_bytes=None,
        verbose: bool = False, block_dtype=None, block_device=None):
    """Single-rank torch reference for upstream ``build_strict_galerkin``:
    probes batched fine fields over aggregate sources and builds packed
    ``X/Y/Yhat`` coarse assets.  ``transfer`` must expose ``fine_shape``,
    ``coarse_shape``, ``block_size``, ``coarse_spin``, ``nvec``,
    ``spin_block_size``, ``coarse_dof``, ``fine_dof`` and
    ``to_qcu_blocked()`` returning blocked ``[E,e,X,x,Y,y,Z,z,T,t]``."""
    from itertools import product
    from time import perf_counter
    fine_shape = _strict_shape4_torch(transfer.fine_shape,
                                      "transfer.fine_shape")
    coarse_shape = _strict_shape4_torch(transfer.coarse_shape,
                                        "transfer.coarse_shape")
    block_size = _strict_shape4_torch(transfer.block_size,
                                      "transfer.block_size")
    if any(coarse_shape[d] * block_size[d] != fine_shape[d]
           for d in range(4)):
        raise ValueError("fine_shape != coarse_shape * block_size")
    if int(transfer.coarse_spin) != 2:
        raise ValueError(
            "strict full-coarse prototype requires coarse_spin=2")
    if int(getattr(transfer, "spin_block_size", 0)) == 0:
        raise ValueError("staggered spin/parity mapping is unsupported")
    blocked = transfer.to_qcu_blocked()
    E = int(transfer.coarse_dof)
    e = int(transfer.fine_dof)
    nvec = int(transfer.nvec)
    if tuple(int(x) for x in blocked.shape[:2]) != (E, e):
        raise ValueError("blocked V E/e dimensions disagree with transfer")
    if E != 2 * nvec:
        raise ValueError(f"coarse_spin=2 requires E=2*nvec, got E={E}, nvec={nvec}")
    block_dtype = blocked.dtype if block_dtype is None else block_dtype
    block_device = blocked.device if block_device is None else block_device
    requested_batch = int(site_batch_size)
    if requested_batch <= 0:
        raise ValueError("site_batch_size must be positive")
    entries0 = _strict_target_entries_torch((0, 0, 0, 0), coarse_shape)
    support_points = len(entries0)
    element_size = int(blocked.element_size())
    if max_workspace_bytes is not None:
        one_site = strict_galerkin_memory_model_torch(
            coarse_dof=E, fine_dof=e, fine_shape=fine_shape,
            coarse_shape=coarse_shape, block_size=block_size,
            site_batch_size=1, element_size=element_size,
            include_raw_links=include_raw_links,
            retain_blocks=retain_blocks)["workspace_upper_bytes"]
        allowed = int(max_workspace_bytes) // max(1, one_site)
        if allowed < 1:
            raise MemoryError(
                f"max_workspace_bytes={max_workspace_bytes} smaller than "
                f"single-site estimate {one_site}")
        requested_batch = min(requested_batch, allowed)
    coords = list(product(*(range(extent) for extent in coarse_shape)))
    Kmax = min(requested_batch, len(coords))
    zero_key = (0, 0, 0, 0)
    keys = {key for _, key in entries0}
    blocks = {key: torch.zeros([E, E, *coarse_shape], dtype=block_dtype,
                               device=block_device) for key in keys}
    if zero_key not in blocks:
        raise RuntimeError("strict stencil missing canonical zero block")
    t0 = perf_counter()
    calls = 0
    worst_leakage = 0.0
    worst_scale = 0.0
    for start in range(0, len(coords), Kmax):
        sources = coords[start:start + Kmax]
        K = len(sources)
        fine = torch.zeros([K, E, e, *fine_shape], dtype=blocked.dtype,
                           device=blocked.device)
        entries_by_source = []
        for k, source in enumerate(sources):
            slices = tuple(
                slice(source[d] * block_size[d],
                      (source[d] + 1) * block_size[d]) for d in range(4))
            fine[(k, slice(None), slice(None)) + tuple(slices)] = (
                _strict_blocked_site_torch(blocked, source))
            entries_by_source.append(
                _strict_target_entries_torch(source, coarse_shape))
        flat_fine = fine.reshape(K * E, e, *fine_shape)
        image = _strict_call_batch_torch(
            batch_matvec, flat_fine, blocked.dtype, blocked.device)
        calls += 1
        expected_shape = (K * E, e, *fine_shape)
        if tuple(int(x) for x in image.shape) != expected_shape:
            raise ValueError(
                f"batch_matvec output must be {expected_shape}, got "
                f"{tuple(image.shape)}")
        image = image.reshape(K, E, e, *fine_shape)
        if check_fine_support:
            coarse_mask = torch.zeros([K, *coarse_shape],
                                      dtype=blocked.real.dtype,
                                      device=blocked.device)
            for k, entries in enumerate(entries_by_source):
                for target, _ in entries:
                    coarse_mask[(k,) + tuple(target)] = 1.0
            fine_mask = coarse_mask
            for dim, extent in enumerate(block_size):
                fine_mask = fine_mask.repeat_interleave(extent, dim=1 + dim)
            magnitude = torch.abs(image)
            scale = float(magnitude.max().item()) if image.numel() else 0.0
            leakage = float((magnitude * (1.0 - fine_mask[:, None, None])).max().item())
            worst_leakage = max(worst_leakage, leakage)
            worst_scale = max(worst_scale, scale)
            threshold = float(support_atol) + float(support_rtol) * scale
            if leakage > threshold:
                raise ValueError(
                    "batch_matvec violates full nearest-neighbour support: "
                    f"outside={leakage:.3e} > {threshold:.3e}")
        zero_support = torch.zeros([E, e, *block_size],
                                   dtype=blocked.dtype,
                                   device=blocked.device)
        v_rows, image_rows = [], []
        for k, entries in enumerate(entries_by_source):
            v_rows.append(torch.stack([
                _strict_blocked_site_torch(blocked, target)
                for target, _ in entries], dim=0))
            image_rows.append(torch.stack([
                image[(k, slice(None), slice(None),
                       *tuple(slice(target[d] * block_size[d],
                                    (target[d] + 1) * block_size[d])
                              for d in range(4)))]
                for target, _ in entries], dim=0))
        v_local = torch.stack(v_rows, dim=0)
        image_local = torch.stack(image_rows, dim=0)
        projected = torch.einsum(
            "kpae...,kpbe...->kpab", v_local.conj(), image_local)
        projected_cpu = (projected.detach().cpu()
                         if str(block_device) != str(blocked.device)
                         else projected)
        for k, entries in enumerate(entries_by_source):
            for point, (target, key) in enumerate(entries):
                blocks[key][(slice(None), slice(None)) + tuple(target)] = (
                    projected_cpu[k, point])
    memory = strict_galerkin_memory_model_torch(
        coarse_dof=E, fine_dof=e, fine_shape=fine_shape,
        coarse_shape=coarse_shape, block_size=block_size,
        site_batch_size=Kmax, element_size=element_size,
        include_raw_links=include_raw_links, retain_blocks=retain_blocks)
    stats = {
        "scalar_columns": len(coords) * E, "operator_calls": calls,
        "site_batch_size": Kmax, "coarse_sites": len(coords),
        "coarse_dof": E, "fine_dof": e, "support_points": support_points,
        "probe_mode": "site-batch", "support_checked": bool(check_fine_support),
        "worst_fine_support_leakage": worst_leakage,
        "worst_image_scale": worst_scale,
        "block_dtype": str(blocks[zero_key].dtype), "memory": memory,
    }
    return _finish_strict_galerkin_torch(
        blocks=blocks, fine_shape=fine_shape, coarse_shape=coarse_shape,
        block_size=block_size, blocked=blocked, E=E, e=e, nvec=nvec,
        include_raw_links=include_raw_links, retain_blocks=retain_blocks,
        stats=stats, started_at=t0, verbose=verbose,
        output_dtype=blocked.dtype)


def build_strict_galerkin_colored_torch(
        transfer, batch_matvec, *, column_batch_size: int = 4,
        projection_site_batch_size: int = 4,
        support_rtol: float = 1e-6, support_atol: float = 1e-12,
        check_fine_support: bool = True, include_raw_links: bool = True,
        retain_blocks: bool = False, max_workspace_bytes=None,
        verbose: bool = False, block_dtype=None, block_device=None,
        offload_blocked: bool = False):
    """Single-rank torch reference for upstream
    ``build_strict_galerkin_colored``: non-overlapping colored source probes,
    chunked projection-site batching and workspace budget selection."""
    import math
    from time import perf_counter
    fine_shape = _strict_shape4_torch(transfer.fine_shape,
                                      "transfer.fine_shape")
    coarse_shape = _strict_shape4_torch(transfer.coarse_shape,
                                        "transfer.coarse_shape")
    block_size = _strict_shape4_torch(transfer.block_size,
                                      "transfer.block_size")
    if any(coarse_shape[d] * block_size[d] != fine_shape[d]
           for d in range(4)):
        raise ValueError("fine_shape != coarse_shape * block_size")
    if int(transfer.coarse_spin) != 2:
        raise ValueError("strict full-coarse prototype requires coarse_spin=2")
    if int(getattr(transfer, "spin_block_size", 0)) == 0:
        raise ValueError("staggered spin/parity mapping is unsupported")
    blocked = transfer.to_qcu_blocked()
    E = int(transfer.coarse_dof)
    e = int(transfer.fine_dof)
    nvec = int(transfer.nvec)
    if tuple(int(x) for x in blocked.shape[:2]) != (E, e):
        raise ValueError("blocked V E/e dimensions disagree with transfer")
    if E != 2 * nvec:
        raise ValueError(f"coarse_spin=2 requires E=2*nvec, got E={E}, nvec={nvec}")
    block_dtype = blocked.dtype if block_dtype is None else block_dtype
    block_device = blocked.device if block_device is None else block_device
    requested_columns = min(E, int(column_batch_size))
    requested_projection = int(projection_site_batch_size)
    if requested_columns <= 0 or requested_projection <= 0:
        raise ValueError("column/projection batch size must be positive")
    groups = _strict_source_color_groups_torch(coarse_shape)
    max_group_size = max(len(group) for group in groups)
    requested_projection = min(requested_projection, max_group_size)
    element_size = int(blocked.element_size())
    budget = None if max_workspace_bytes is None else int(max_workspace_bytes)
    if budget is not None and budget <= 0:
        raise ValueError("max_workspace_bytes must be positive or None")
    selected = None
    for columns in range(requested_columns, 0, -1):
        for projection_sites in range(requested_projection, 0, -1):
            model = strict_galerkin_colored_memory_model_torch(
                coarse_dof=E, fine_dof=e, fine_shape=fine_shape,
                coarse_shape=coarse_shape, block_size=block_size,
                column_batch_size=columns,
                projection_site_batch_size=projection_sites,
                element_size=element_size,
                include_raw_links=include_raw_links,
                retain_blocks=retain_blocks)
            if budget is None or model["workspace_upper_bytes"] <= budget:
                selected = (columns, projection_sites, model)
                break
        if selected is not None:
            break
    if selected is None:
        minimum = strict_galerkin_colored_memory_model_torch(
            coarse_dof=E, fine_dof=e, fine_shape=fine_shape,
            coarse_shape=coarse_shape, block_size=block_size,
            column_batch_size=1, projection_site_batch_size=1,
            element_size=element_size, include_raw_links=include_raw_links,
            retain_blocks=retain_blocks)["workspace_upper_bytes"]
        raise MemoryError(
            f"max_workspace_bytes={budget} smaller than colored single "
            f"column/site estimate {minimum}")
    Cmax, Kmax, memory = selected
    zero_key = (0, 0, 0, 0)
    keys = {key for _, key in _strict_target_entries_torch(
        (0, 0, 0, 0), coarse_shape)}
    blocks = {key: torch.zeros([E, E, *coarse_shape], dtype=block_dtype,
                               device=block_device) for key in keys}
    if zero_key not in blocks:
        raise RuntimeError("strict stencil missing canonical zero block")
    t0 = perf_counter()
    calls = 0
    worst_leakage = 0.0
    worst_scale = 0.0
    target_info = {}
    for source in [c for group in groups for c in group]:
        target_info[source] = _strict_target_entries_torch(
            source, coarse_shape)
    for sources in groups:
        if check_fine_support:
            coarse_mask = torch.zeros(list(coarse_shape),
                                      dtype=blocked.real.dtype,
                                      device=blocked.device)
            for source in sources:
                for target, _ in target_info[source]:
                    coarse_mask[target] = 1.0
            fine_mask = coarse_mask
            for dim, extent in enumerate(block_size):
                fine_mask = fine_mask.repeat_interleave(extent, dim=dim)
        for column_start in range(0, E, Cmax):
            column_stop = min(E, column_start + Cmax)
            columns = column_stop - column_start
            fine = torch.zeros([columns, e, *fine_shape],
                               dtype=blocked.dtype, device=blocked.device)
            for source in sources:
                slices = tuple(
                    slice(source[d] * block_size[d],
                          (source[d] + 1) * block_size[d]) for d in range(4))
                fine[(slice(None), slice(None)) + tuple(slices)] = blocked[
                    slice(column_start, column_stop), :,
                    source[0], :, source[1], :,
                    source[2], :, source[3], :]
            image = _strict_call_batch_torch(
                batch_matvec, fine, blocked.dtype, blocked.device)
            calls += 1
            expected_shape = (columns, e, *fine_shape)
            if tuple(int(x) for x in image.shape) != expected_shape:
                raise ValueError(
                    f"batch_matvec output must be {expected_shape}, got "
                    f"{tuple(image.shape)}")
            image = image.reshape(columns, e, *fine_shape)
            if check_fine_support:
                magnitude = torch.abs(image)
                scale = float(magnitude.max().item()) if image.numel() else 0.0
                leakage = float(
                    (magnitude * (1.0 - fine_mask[None, None])).max().item())
                worst_leakage = max(worst_leakage, leakage)
                worst_scale = max(worst_scale, scale)
                threshold = float(support_atol) + float(support_rtol) * scale
                if leakage > threshold:
                    raise ValueError(
                        "batch_matvec violates full nearest-neighbour support: "
                        f"outside={leakage:.3e} > {threshold:.3e}")
            for source in sources:
                entries = target_info[source]
                for target, key in entries:
                    slices = tuple(
                        slice(target[d] * block_size[d],
                              (target[d] + 1) * block_size[d])
                        for d in range(4))
                    v_local = _strict_blocked_site_torch(blocked, target)
                    image_local = image[(slice(None), slice(None)) + tuple(slices)]
                    v_flat = v_local.reshape(E, -1)
                    i_flat = image_local.reshape(columns, -1)
                    projected = torch.einsum(
                        "Ev,cv->cE", v_flat.conj(), i_flat)
                    blocks[key][(slice(None), slice(column_start,
                                                   column_stop)) +
                               tuple(target)] = projected.permute(1, 0)
    stats = {
        "scalar_columns": math.prod(coarse_shape) * E,
        "operator_calls": calls, "probe_mode": "colored",
        "support_checked": bool(check_fine_support),
        "source_colors": len(groups),
        "color_sizes": tuple(len(group) for group in groups),
        "column_batch_size": Cmax,
        "projection_site_batch_size": Kmax,
        "coarse_sites": math.prod(coarse_shape),
        "coarse_dof": E, "fine_dof": e,
        "support_points": len(_strict_target_entries_torch(
            (0, 0, 0, 0), coarse_shape)),
        "worst_fine_support_leakage": worst_leakage,
        "worst_image_scale": worst_scale,
        "block_dtype": str(blocks[zero_key].dtype),
        "memory": memory,
    }
    if calls != memory["operator_calls"]:
        raise RuntimeError(
            f"colored call accounting mismatch: actual={calls}, "
            f"planned={memory['operator_calls']}")
    output_dtype = blocked.dtype
    output_device = blocked.device
    if offload_blocked:
        offload = getattr(transfer, "offload_qcu_blocked", None)
        if offload is None:
            raise TypeError(
                "offload_blocked=True requires transfer.offload_qcu_blocked()")
        offload()
        blocked = transfer.to_qcu_blocked()
    return _finish_strict_galerkin_torch(
        blocks=blocks, fine_shape=fine_shape, coarse_shape=coarse_shape,
        block_size=block_size, blocked=blocked, E=E, e=e, nvec=nvec,
        include_raw_links=include_raw_links, retain_blocks=retain_blocks,
        stats=stats, started_at=t0, verbose=verbose,
        output_dtype=output_dtype, output_device=output_device)


class SolveStatus(str, _Enum):
    """Terminal solve status (local mirror of upstream ``pyqcu.api.SolveStatus``)."""

    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"
    BREAKDOWN = "breakdown"
    NOT_CONVERGED = "not_converged"
    FAILED = "failed"
    UNKNOWN = "unknown"


class CGOperator(str, _Enum):
    """Operator contract selected for CG (mirror of upstream API enum)."""

    HPD = "hpd"
    NORMAL = "normal"
    SCHUR = "schur"


@_dataclass(frozen=True)
class SolverControl:
    rtol: float = 1e-8
    atol: float = 0.0
    max_iter: int = 1000
    min_iter: int = 0
    true_residual_every: int | None = None
    require_true_residual: bool = False
    residual_scope: ResidualScope = ResidualScope.FULL

    def __post_init__(self):
        import math
        rtol, atol = float(self.rtol), float(self.atol)
        if not math.isfinite(rtol) or rtol < 0:
            raise ValueError("rtol must be finite and non-negative")
        if not math.isfinite(atol) or atol < 0:
            raise ValueError("atol must be finite and non-negative")
        if rtol == 0 and atol == 0:
            raise ValueError("rtol and atol must not both be zero")
        max_iter, min_iter = int(self.max_iter), int(self.min_iter)
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if min_iter < 0 or min_iter > max_iter:
            raise ValueError("min_iter must be between 0 and max_iter")
        check_every = self.true_residual_every
        if check_every is not None:
            check_every = int(check_every)
            if check_every <= 0:
                raise ValueError("true_residual_every must be positive or None")
        scope = self.residual_scope
        if not isinstance(scope, ResidualScope):
            scope = ResidualScope(str(scope).strip().lower())
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        object.__setattr__(self, "max_iter", max_iter)
        object.__setattr__(self, "min_iter", min_iter)
        object.__setattr__(self, "true_residual_every", check_every)
        object.__setattr__(self, "residual_scope", scope)

    def convergence_threshold(self, rhs_norm: float) -> float:
        import math
        norm = float(rhs_norm)
        if not math.isfinite(norm) or norm < 0:
            raise ValueError("rhs_norm must be finite and non-negative")
        return max(self.rtol * norm, self.atol)


@_dataclass(frozen=True)
class BiCGStabControl(SolverControl):
    breakdown_restarts: int = 0

    def __post_init__(self):
        super().__post_init__()
        if int(self.breakdown_restarts) < 0:
            raise ValueError("breakdown_restarts must be non-negative")
        object.__setattr__(self, "breakdown_restarts", int(self.breakdown_restarts))


@_dataclass(frozen=True)
class CGControl(SolverControl):
    operator_kind: CGOperator = CGOperator.HPD

    def __post_init__(self):
        super().__post_init__()
        kind = self.operator_kind
        if not isinstance(kind, CGOperator):
            kind = CGOperator(str(kind).strip().lower())
        object.__setattr__(self, "operator_kind", kind)


@_dataclass(frozen=True)
class FGMRESControl(SolverControl):
    """Right-preconditioned FGMRES controls (local mirror API model)."""

    restart: int = 20

    def __post_init__(self):
        super().__post_init__()
        restart = int(self.restart)
        if restart <= 0 or restart > self.max_iter:
            raise ValueError("restart must satisfy 1 <= restart <= max_iter")
        object.__setattr__(self, "restart", restart)


@_dataclass(frozen=True)
class MRHSControl(SolverControl):
    """Multi-RHS block solve controls (local mirror API model)."""

    block_size: int | None = None
    convergence_policy: str = "joint"
    parity_preconditioned: bool = False

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "parity_preconditioned",
                           bool(self.parity_preconditioned))
        block_size = self.block_size
        if block_size is not None:
            block_size = int(block_size)
            if block_size <= 0:
                raise ValueError("block_size must be positive or None")
        policy = str(self.convergence_policy).strip().lower().replace(
            "-", "_").replace(" ", "_")
        if not policy:
            raise ValueError("convergence_policy must not be empty")
        if policy not in ("joint", "per_rhs"):
            raise ValueError(
                "convergence_policy must be 'joint' or 'per_rhs', got "
                f"{self.convergence_policy!r}")
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "convergence_policy", policy)

    @property
    def locks_per_rhs(self):
        return self.convergence_policy == "per_rhs"


@_dataclass(frozen=True)
class SolveResult:
    x: object
    backend: str
    variant: str
    method: str
    status: SolveStatus = SolveStatus.UNKNOWN
    converged: bool | None = None
    krylov_iterations: int | None = None
    restart_count: int | None = None
    final_residual: float | None = None
    residual_scope: ResidualScope | None = None
    relative_true_residual: float | None = None
    setup_seconds: float | None = None
    solve_seconds: float | None = None
    diagnostics: dict = None
    correction_count: int | None = None
    proposed_correction_count: int | None = None
    rejected_correction_count: int | None = None
    cycle_count: int | None = None
    coarse_iterations: int | None = None
    matpc_true_residual: float | None = None
    full_true_residual: float | None = None
    workspace_bytes: int | None = None
    cache_status: str | None = None

    def __post_init__(self):
        status = self.status if isinstance(self.status, SolveStatus) else SolveStatus(
            str(self.status).strip().lower())
        if self.converged is None:
            if status is SolveStatus.CONVERGED:
                converged = True
            elif status in (SolveStatus.MAX_ITERATIONS, SolveStatus.BREAKDOWN,
                            SolveStatus.NOT_CONVERGED, SolveStatus.FAILED):
                converged = False
            else:
                converged = None
        else:
            converged = bool(self.converged)
            if status is SolveStatus.CONVERGED and not converged:
                raise ValueError("status and converged disagree")
            if status in (SolveStatus.MAX_ITERATIONS, SolveStatus.BREAKDOWN,
                          SolveStatus.NOT_CONVERGED, SolveStatus.FAILED) and converged:
                raise ValueError("status and converged disagree")
        scope = self.residual_scope
        if scope is not None and not isinstance(scope, ResidualScope):
            scope = ResidualScope(str(scope).strip().lower())
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "converged", converged)
        object.__setattr__(self, "residual_scope", scope)
        if self.diagnostics is None:
            object.__setattr__(self, "diagnostics", {})


def _driver_initial_guess_torch(rhs, x0):
    if x0 is None:
        return torch.zeros_like(rhs)
    if tuple(x0.shape) != tuple(rhs.shape):
        raise ValueError("x0 and rhs shapes must match")
    if x0.dtype != rhs.dtype or x0.device != rhs.device:
        raise ValueError("x0 and rhs dtype/device must match")
    return x0.clone()


def _driver_breakdown_torch(value, scale, reference):
    eps = float(torch.finfo(reference.real.dtype).eps)
    if isinstance(value, torch.Tensor):
        finite = bool(torch.isfinite(value).item())
        mag = float(torch.abs(value).item())
    else:
        finite = bool(torch.isfinite(torch.tensor(value)).item())
        mag = abs(complex(value))
    return (not finite or scale == 0 or mag <= eps * scale)


def _driver_monitor_due_torch(control, iteration):
    return bool(control.require_true_residual or
                (control.true_residual_every is not None and
                 iteration % control.true_residual_every == 0))


def _driver_true_residual_torch(operator, rhs, x, scope=None):
    residual = rhs - operator.apply(x)
    absolute = norm_torch(residual)
    rhs_norm = norm_torch(rhs)
    relative = 0.0 if rhs_norm == 0 else absolute / rhs_norm
    return absolute, relative, rhs_norm


def _driver_bicgstab_torch(operator, rhs, x0, control):
    x = _driver_initial_guess_torch(rhs, x0)
    r = rhs - operator.apply(x)
    r_norm = norm_torch(r)
    rhs_norm = norm_torch(rhs)
    threshold = control.convergence_threshold(rhs_norm)
    history = [r_norm]
    if r_norm <= threshold:
        return x, 0, SolveStatus.CONVERGED, history, 0
    shadow = r.clone()
    shadow_norm = r_norm
    p = torch.zeros_like(rhs)
    v = torch.zeros_like(rhs)
    s = torch.zeros_like(rhs)
    t = torch.zeros_like(rhs)
    rho_prev = torch.tensor(1.0, dtype=rhs.dtype, device=rhs.device)
    alpha = torch.tensor(1.0, dtype=rhs.dtype, device=rhs.device)
    omega = torch.tensor(1.0, dtype=rhs.dtype, device=rhs.device)
    restart_count = 0
    status = SolveStatus.MAX_ITERATIONS
    iterations = 0

    def restart():
        nonlocal shadow, shadow_norm, p, v, s, t, rho_prev, alpha, omega, restart_count
        if restart_count >= control.breakdown_restarts:
            return False
        shadow = r.clone()
        shadow_norm = r_norm
        p = torch.zeros_like(rhs)
        v = torch.zeros_like(rhs)
        s = torch.zeros_like(rhs)
        t = torch.zeros_like(rhs)
        rho_prev = torch.tensor(1.0, dtype=rhs.dtype, device=rhs.device)
        alpha = torch.tensor(1.0, dtype=rhs.dtype, device=rhs.device)
        omega = torch.tensor(1.0, dtype=rhs.dtype, device=rhs.device)
        restart_count += 1
        return True

    for iteration in range(control.max_iter):
        iterations = iteration + 1
        rho = _vdot_compat(shadow.reshape(-1), r.reshape(-1))
        if _driver_breakdown_torch(rho, shadow_norm * r_norm, r):
            if not restart():
                status = SolveStatus.BREAKDOWN
                break
            continue
        beta = (rho / rho_prev) * (alpha / omega)
        rho_prev = rho
        p = r + beta * (p - omega * v)
        v = operator.apply(p)
        denominator = _vdot_compat(shadow.reshape(-1), v.reshape(-1))
        v_norm_sq = _vdot_compat(v.reshape(-1), v.reshape(-1))
        v_norm = float(torch.sqrt(torch.abs(v_norm_sq)).item())
        if _driver_breakdown_torch(denominator, shadow_norm * v_norm, v):
            if not restart():
                status = SolveStatus.BREAKDOWN
                break
            continue
        alpha = rho / denominator
        if abs(complex(alpha)) <= 1e-30:
            if not restart():
                status = SolveStatus.BREAKDOWN
                break
            continue
        s = r - alpha * v
        t = operator.apply(s)
        t_dot_s = _vdot_compat(t.reshape(-1), s.reshape(-1))
        t_norm_sq = _vdot_compat(t.reshape(-1), t.reshape(-1))
        if abs(complex(t_norm_sq)) <= 1e-30:
            if not restart():
                status = SolveStatus.BREAKDOWN
                break
            continue
        omega = t_dot_s / t_norm_sq
        if (not bool(torch.isfinite(alpha).item()) or
                not bool(torch.isfinite(omega).item()) or
                abs(complex(omega)) <= 1e-30):
            if not restart():
                status = SolveStatus.BREAKDOWN
                break
            continue
        x = x + alpha * p + omega * s
        r = s - omega * t
        r_norm = norm_torch(r)
        history.append(r_norm)
        if iterations >= control.min_iter and r_norm <= threshold:
            status = SolveStatus.CONVERGED
            break
        if _driver_monitor_due_torch(control, iterations):
            monitored, _, _ = _driver_true_residual_torch(operator, rhs, x)
            if iterations >= control.min_iter and monitored <= threshold:
                status = SolveStatus.CONVERGED
                break
    return x, iterations, status, history, restart_count


def _driver_cg_torch(operator, rhs, x0, control):
    x = _driver_initial_guess_torch(rhs, x0)
    r = rhs - operator.apply(x)
    p = r.clone()
    rs_old_t = _vdot_compat(r.reshape(-1), r.reshape(-1))
    rhs_norm_sq = _vdot_compat(rhs.reshape(-1), rhs.reshape(-1))
    rs_old = float(torch.sqrt(torch.abs(rs_old_t)).item())
    rhs_norm = float(torch.sqrt(torch.abs(rhs_norm_sq)).item())
    threshold = control.convergence_threshold(rhs_norm)
    history = [rs_old]
    if rs_old <= threshold:
        return x, 0, SolveStatus.CONVERGED, history
    status = SolveStatus.MAX_ITERATIONS
    iterations = 0
    for iteration in range(control.max_iter):
        iterations = iteration + 1
        image = operator.apply(p)
        denominator = _vdot_compat(p.reshape(-1), image.reshape(-1))
        p_norm_sq = _vdot_compat(p.reshape(-1), p.reshape(-1))
        image_norm_sq = _vdot_compat(image.reshape(-1), image.reshape(-1))
        pnorm = float(torch.sqrt(torch.abs(p_norm_sq)).item())
        inorm = float(torch.sqrt(torch.abs(image_norm_sq)).item())
        if _driver_breakdown_torch(denominator, pnorm * inorm, image):
            status = SolveStatus.BREAKDOWN
            break
        alpha = rs_old_t / denominator
        x = x + alpha * p
        r = r - alpha * image
        rs_new_t = _vdot_compat(r.reshape(-1), r.reshape(-1))
        r_norm = float(torch.sqrt(torch.abs(rs_new_t)).item())
        history.append(r_norm)
        if iterations >= control.min_iter and r_norm <= threshold:
            status = SolveStatus.CONVERGED
            break
        if _driver_monitor_due_torch(control, iterations):
            monitored, _, _ = _driver_true_residual_torch(operator, rhs, x)
            if iterations >= control.min_iter and monitored <= threshold:
                status = SolveStatus.CONVERGED
                break
        if abs(complex(rs_old_t)) <= 1e-30:
            status = SolveStatus.BREAKDOWN
            break
        p = r + (rs_new_t / rs_old_t) * p
        rs_old_t = rs_new_t
    return x, iterations, status, history


def _driver_capabilities_torch(operator):
    source = dict(getattr(operator, "capabilities", {}))
    return BackendCapabilities(
        backend="torch", parity=bool(source.get("parity", False)),
        matpc=bool(source.get("matpc", False)),
        adjoint=bool(source.get("adjoint", False)),
        hpd_cg=bool(source.get("hpd_cg", False)),
        normal_cg=bool(source.get("normal_cg", False)),
        schur_cg=bool(source.get("schur_cg", False)),
        python_krylov=True, supported_precisions=("c64", "c128"))


class TorchBiCGStabDriver:
    """Torch control-plane BiCGStab driver (mirror of upstream driver)."""

    backend = "torch"
    method = "bicgstab"

    def __init__(self, operator, control):
        if not isinstance(control, BiCGStabControl):
            raise TypeError("TorchBiCGStabDriver requires BiCGStabControl")
        if not callable(getattr(operator, "apply", None)):
            raise TypeError("operator must provide apply()")
        scope = getattr(operator, "residual_scope", None)
        if scope is not None and control.residual_scope is not scope:
            raise ValueError(
                "control.residual_scope must match operator.residual_scope")
        self.operator = operator
        self._control = control
        self.capabilities = _driver_capabilities_torch(operator)

    @property
    def control(self):
        return self._control

    def solve_result(self, rhs, x0=None):
        from time import perf_counter
        start = perf_counter()
        solution, iterations, status, history, restarts = _driver_bicgstab_torch(
            self.operator, rhs, x0, self._control)
        residual, relative, rhs_norm = _driver_true_residual_torch(
            self.operator, rhs, solution, self._control.residual_scope)
        converged = residual <= self._control.convergence_threshold(rhs_norm)
        if converged:
            status = SolveStatus.CONVERGED
        elif status is SolveStatus.CONVERGED:
            status = SolveStatus.NOT_CONVERGED
        scope = getattr(self.operator, "residual_scope", None) or self.control.residual_scope
        return SolveResult(
            x=solution, backend=self.backend, variant="krylov",
            method=self.method, status=status, converged=converged,
            krylov_iterations=iterations, restart_count=restarts,
            final_residual=residual, residual_scope=scope,
            relative_true_residual=relative, setup_seconds=0.0,
            solve_seconds=perf_counter() - start,
            diagnostics={"recurrence_history": tuple(history),
                         "rhs_norm": rhs_norm})

    def solve(self, rhs, x0=None):
        return self.solve_result(rhs, x0=x0).x


class TorchCGDriver:
    """Torch control-plane CG driver (mirror of upstream HPD/NORMAL/SCHUR driver)."""

    backend = "torch"
    method = "cg"

    def __init__(self, operator, control):
        if not isinstance(control, CGControl):
            raise TypeError("TorchCGDriver requires CGControl")
        if not callable(getattr(operator, "apply", None)):
            raise TypeError("operator must provide apply()")
        scope = getattr(operator, "residual_scope", None)
        if scope is not None and control.residual_scope is not scope:
            raise ValueError(
                "control.residual_scope must match operator.residual_scope")
        required = {CGOperator.HPD: "hpd_cg", CGOperator.NORMAL: "normal_cg",
                    CGOperator.SCHUR: "schur_cg"}[control.operator_kind]
        capabilities = dict(getattr(operator, "capabilities", {}))
        if not bool(capabilities.get(required, False)):
            raise ValueError(f"CG operator must declare {required}=True")
        self.operator = operator
        self._control = control
        self.capabilities = _driver_capabilities_torch(operator)

    @property
    def control(self):
        return self._control

    def solve_result(self, rhs, x0=None):
        from time import perf_counter
        start = perf_counter()
        solution, iterations, status, history = _driver_cg_torch(
            self.operator, rhs, x0, self._control)
        residual, relative, rhs_norm = _driver_true_residual_torch(
            self.operator, rhs, solution, self._control.residual_scope)
        converged = residual <= self._control.convergence_threshold(rhs_norm)
        if converged:
            status = SolveStatus.CONVERGED
        elif status is SolveStatus.CONVERGED:
            status = SolveStatus.NOT_CONVERGED
        scope = getattr(self.operator, "residual_scope", None) or self.control.residual_scope
        return SolveResult(
            x=solution, backend=self.backend, variant="krylov",
            method=self.method, status=status, converged=converged,
            krylov_iterations=iterations, final_residual=residual,
            residual_scope=scope, relative_true_residual=relative,
            setup_seconds=0.0, solve_seconds=perf_counter() - start,
            diagnostics={"recurrence_history": tuple(history),
                         "rhs_norm": rhs_norm,
                         "operator_kind": self.control.operator_kind.value})

    def solve(self, rhs, x0=None):
        return self.solve_result(rhs, x0=x0).x


@_dataclass(frozen=True)
class CoarsenConfig:
    """Shared block-coarsening geometry (local mirror API model)."""

    nvec: int
    block_size: tuple
    levels: int

    def __post_init__(self):
        nvec = int(self.nvec)
        block_size = tuple(int(v) for v in self.block_size)
        levels = int(self.levels)
        if len(block_size) != 4 or any(v <= 0 for v in block_size):
            raise ValueError("block_size must contain four positive integers")
        if nvec <= 0:
            raise ValueError("nvec must be positive")
        if levels < 2:
            raise ValueError("levels must be at least 2")
        object.__setattr__(self, "nvec", nvec)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "levels", levels)


@_dataclass(frozen=True)
class MRConfig:
    """Fixed-step MR smoother configuration (local mirror API model)."""

    steps: int = 2

    def __post_init__(self):
        steps = int(self.steps)
        if steps < 0:
            raise ValueError("steps must be non-negative")
        object.__setattr__(self, "steps", steps)


@_dataclass(frozen=True)
class CycleConfig:
    """Recursive cycle shape and smoothing counts (local mirror API model)."""

    kind: str = "V"
    pre: int = 2
    post: int = 2

    def __post_init__(self):
        kind = str(self.kind).strip().upper()
        if kind not in {"V", "W", "F", "K"}:
            raise ValueError("kind must be one of V, W, F, K")
        pre, post = int(self.pre), int(self.post)
        if pre < 0 or post < 0:
            raise ValueError("pre/post smoother counts must be non-negative")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "pre", pre)
        object.__setattr__(self, "post", post)


@_dataclass(frozen=True)
class StrictMultigridConfig:
    """Strict multigrid configuration (local mirror API model)."""

    coarsen: CoarsenConfig
    smoother: MRConfig = None
    cycle: CycleConfig = None
    outer: FGMRESControl = None

    def __post_init__(self):
        if self.smoother is None:
            object.__setattr__(self, "smoother", MRConfig())
        if self.cycle is None:
            object.__setattr__(self, "cycle", CycleConfig())
        if self.outer is None:
            object.__setattr__(self, "outer", FGMRESControl())


@_dataclass(frozen=True)
class LegacyMultigridConfig:
    """Legacy multigrid configuration (local mirror API model)."""

    coarsen: CoarsenConfig
    outer: SolverControl = None

    def __post_init__(self):
        if self.outer is None:
            object.__setattr__(self, "outer", FGMRESControl(restart=10))


class _LegacySerialComm:
    """Minimal serial communicator for single-rank LegacyMultigrid."""

    @staticmethod
    def Get_size():
        return 1

    @staticmethod
    def Get_rank():
        return 0

    @staticmethod
    def Barrier():
        return None


LEGACY_MG_ASSET_NAMES_TORCH = ("lonv", "hnn", "hdg", "sit")


def _legacy_mg_logical_array_sha256(array):
    import hashlib
    import json
    import numpy as np
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    metadata = {"shape": tuple(int(v) for v in value.shape),
                "dtype": str(np.dtype(value.dtype))}
    digest.update(json.dumps(metadata, sort_keys=True,
                             separators=(",", ":")).encode("utf-8"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def _legacy_mg_file_sha256(path):
    import hashlib
    from pathlib import Path as _Path
    digest = hashlib.sha256()
    with _Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_legacy_mg_assets_torch(source, dtype=None, device=None):
    """Load/validate the backend-neutral Legacy MG 33-tensor assets.

    Port of upstream `pyqcu.torch.tools._multigrid.load_legacy_mg_assets`:
    accepts a mapping with `lonv`/`hnn`/`hdg`/`sit` or a global HDF5 cache
    path (ranked slab caches are not yet handled here; fail closed via shape
    validation).  Tensors are converted to the requested dtype/device and
    shape-checked against the blocked lonv layout.
    """
    import numpy as np
    from pathlib import Path as _Path
    if isinstance(source, dict):
        missing = sorted(set(LEGACY_MG_ASSET_NAMES_TORCH) - set(source))
        if missing:
            raise ValueError(f"Legacy MG asset mapping is missing {missing}")
        values = {name: source[name] for name in LEGACY_MG_ASSET_NAMES_TORCH}
        identities = dict(source.get("identities", {}))
        path = source.get("path")
        file_sha = source.get("file_sha256")
    else:
        import h5py
        path_value = _Path(source).expanduser().resolve()
        if not path_value.is_file():
            raise FileNotFoundError(
                f"Legacy MG asset cache not found: {path_value}")
        values = {}
        identities = {}
        with h5py.File(path_value, "r") as handle:
            missing = sorted(set(LEGACY_MG_ASSET_NAMES_TORCH) - set(handle))
            if missing:
                raise ValueError(
                    f"Legacy MG cache {path_value} is missing datasets "
                    f"{missing}")
            for name in LEGACY_MG_ASSET_NAMES_TORCH:
                dataset = handle[name]
                identities[name] = _legacy_mg_logical_array_sha256(
                    dataset[...])
                values[name] = np.ascontiguousarray(dataset[...])
        file_sha = _legacy_mg_file_sha256(path_value)
        path = str(path_value)
    converted = {}
    for name, value in values.items():
        tensor = value if hasattr(value, "to") else torch.as_tensor(value)
        kwargs = {}
        if device is not None:
            kwargs["device"] = device
        if dtype is not None:
            kwargs["dtype"] = dtype
        converted[name] = tensor.to(**kwargs).contiguous()
    lonv = converted["lonv"]
    hnn = converted["hnn"]
    hdg = converted["hdg"]
    sit = converted["sit"]
    if lonv.ndim != 10:
        raise ValueError(
            f"Legacy MG lonv must be 10-D blocked layout, got "
            f"{tuple(lonv.shape)}")
    dof, local_dof = int(lonv.shape[0]), int(lonv.shape[1])
    coarse_shape = tuple(int(lonv.shape[index]) for index in (2, 4, 6, 8))
    if hnn.shape != (2, 4, dof, dof, *coarse_shape):
        raise ValueError(
            f"Legacy MG hnn shape {tuple(hnn.shape)} is inconsistent with "
            f"lonv {tuple(lonv.shape)}")
    if hdg.shape != (2, 2, 6, dof, dof, *coarse_shape):
        raise ValueError(
            f"Legacy MG hdg shape {tuple(hdg.shape)} is inconsistent with "
            f"lonv {tuple(lonv.shape)}")
    if sit.shape != (dof, dof, *coarse_shape):
        raise ValueError(
            f"Legacy MG sit shape {tuple(sit.shape)} is inconsistent with "
            f"lonv {tuple(lonv.shape)}")
    return {
        **converted,
        "path": path,
        "file_sha256": file_sha,
        "dataset_sha256": identities,
        "coarse_shape": coarse_shape,
    }


class LegacyMultigrid:
    """Torch reference for upstream ``pyqcu.torch.solver.LegacyMultigrid``.

    Port of the upstream Legacy hierarchy control plane (single-rank/current
    distributed roll context): hierarchy construction from OperatorTorch,
    per-column inverse-iteration null vectors, local CGS2 blocked basis,
    lazy full-field Galerkin / parity odd-Schur levels, BiCGStab + periodic
    additive coarse correction outer (default), CA-GCR and right-preconditioned
    FGMRES(10) outers, MR-smoothed V-cycle right preconditioner, warm start and
    parity solution finalization.

    Not yet ported (fail-closed): ``coarse_assets`` HDF5 loading,
    ``solve_batch``/``_legacy_batch`` batched drivers and the CUDA
    ``with_cuda_qcu`` kernel shortcuts (SW has no CUDA runtime; the torch
    path is used even if clover inverses are supplied).
    """

    variant = "legacy"

    # Default kappa/u_0 tensors are created inside __init__ rather than as
    # signature defaults: signature defaults evaluate at module import time,
    # which triggers SWPyTorch tensor allocation/cross-memory failures even
    # when LegacyMultigrid is never instantiated.
    def __init__(self, dtype_list, device_list, U, clover_term,
                 kappa=None, u_0=None,
                 clover_ee_inv=None, clover_oo_inv=None, min_size=4,
                 max_level=4, mg_grid_size=(2, 2, 2, 2),
                 num_convergence_sample=50, dof_list=None, tol=1e-6,
                 max_iter=1000, num_restart=5, root=0, support_parity=False,
                 verbose=True, seed=None, coarse_assets=None,
                 coarse_tol=1e-4, coarse_max_iter=200, deflate=False,
                 adaptive_correction=True, correction_calibration=30,
                 correction_window=12, process_grid=None,
                 outer_solver="bicgstab", ca_gcr_block_dim=4,
                 boundary_phase=None, t_boundary=None, mu_pre=None,
                 mu_post=None):
        if dof_list is None:
            dof_list = [12] + [24] * 10
        context = current_context()
        self.comm = (context.comm if context is not None and
                     context.distributed else _LegacySerialComm())
        self.rank = self.comm.Get_rank()
        outer_name = str(outer_solver).strip().lower().replace("_", "-")
        if outer_name in {"bicgstab", "bistabcg", "bicgstab-default"}:
            outer_name = "bicgstab"
        elif outer_name in {"ca-gcr", "cagcr", "gcr"}:
            outer_name = "ca-gcr"
        elif outer_name in {"fgmres", "gmres"}:
            outer_name = "fgmres"
        else:
            raise ValueError(
                "outer_solver must be 'bicgstab', 'ca-gcr' or 'fgmres', got "
                f"{outer_solver!r}.  CG is not an option: the Clover Schur "
                "complement is gamma5-Hermitian but indefinite, so CG "
                "diverges.")
        self.outer_solver = outer_name
        self.ca_gcr_block_dim = int(ca_gcr_block_dim)
        if mu_pre is None:
            mu_pre = 0
        if mu_post is None:
            mu_post = 20 if self.outer_solver == "fgmres" else 0
        self.mu_pre = max(0, int(mu_pre))
        self.mu_post = max(0, int(mu_post))
        self.boundary_phase = boundary_phase
        self.t_boundary = t_boundary
        if self.ca_gcr_block_dim < 1:
            raise ValueError("ca_gcr_block_dim must be >= 1")
        if process_grid is None:
            self.process_grid = (tuple(int(v) for v in context.process_grid)
                                 if context is not None and context.distributed
                                 else (1, 1, 1, 1))
        else:
            self.process_grid = tuple(int(value) for value in process_grid)
        if len(self.process_grid) != 4 or any(
                value <= 0 for value in self.process_grid):
            raise ValueError("process_grid must contain four positive integers")
        if int(prod(self.process_grid)) != int(self.comm.Get_size()):
            raise ValueError(
                f"process_grid {self.process_grid} does not match MPI size "
                f"{self.comm.Get_size()}")
        self.lat_size = list(U.shape[-4:])
        self.min_size = min_size
        self.max_level = max_level
        self.kappa = kappa if kappa is not None else torch.Tensor([0.1])
        if u_0 is None:
            u_0 = torch.Tensor([1.0])
        self.clover_ee_inv = clover_ee_inv
        self.clover_oo_inv = clover_oo_inv
        self.mass = (1 / self.kappa - 8) / 2
        self.u_0 = u_0
        self.tol = tol
        self.max_iter = max_iter
        self.num_restart = num_restart
        self.coarse_tol = float(coarse_tol)
        self.coarse_max_iter = int(coarse_max_iter)
        self.deflate = bool(deflate)
        self.adaptive_correction = bool(adaptive_correction)
        self.correction_calibration = max(0, int(correction_calibration))
        self.correction_window = max(1, int(correction_window))
        self.coarse_assets = (
            list(coarse_assets) if coarse_assets is not None else [])
        self.root = root
        # SW torch reference: never dispatch native CUDA kernels.
        self.with_cuda_qcu = False
        self.support_parity = support_parity
        self.verbose = verbose
        self.lat_size_list = []
        self.mg_grid_size = list(mg_grid_size)
        _lat_size = list(self.lat_size)
        while (all(v >= self.min_size for v in _lat_size) and
               len(self.lat_size_list) < self.max_level):
            self.lat_size_list.append(list(_lat_size))
            _lat_size = [max(1, _lat_size[d] // self.mg_grid_size[d])
                         for d in range(4)]
        self.num_level = len(self.lat_size_list)
        if self.num_level == 0:
            raise ValueError(
                f"local lattice {tuple(self.lat_size)} has no Legacy levels "
                f"at min_size={self.min_size}; lower min_size to at most "
                f"{min(self.lat_size)}")
        self.dof_list = list(dof_list[:self.num_level])
        self.dtype_list = list(dtype_list[:self.num_level])
        self.device_list = list(device_list[:self.num_level])
        if self.rank == self.root and self.verbose:
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"self.dof_list:{self.dof_list}")
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"self.dtype_list:{self.dtype_list}")
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"self.device_list:{self.device_list}")
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"self.lat_size_list:{self.lat_size_list}")
        self.op_list = [OperatorTorch(
            U=U, clover_term=clover_term, verbose=self.verbose,
            kappa=self.kappa, u_0=self.u_0,
            support_parity=self.support_parity,
            parity_only=bool(self.coarse_assets),
            clover_ee_inv=self.clover_ee_inv,
            clover_oo_inv=self.clover_oo_inv,
            boundary_phase=self.boundary_phase, t_boundary=self.t_boundary)]
        if seed is not None:
            g_b = torch.Generator(device=self.device_list[0]).manual_seed(seed)
            self.b = torch.randn(
                size=[12] + self.lat_size, dtype=self.dtype_list[0],
                device=self.device_list[0], generator=g_b)
            g_x = torch.Generator(device=self.device_list[0]).manual_seed(
                seed + 1_000_000)
            self.x0 = torch.randn(
                size=[12] + self.lat_size, dtype=self.dtype_list[0],
                device=self.device_list[0], generator=g_x)
        else:
            self.b = torch.randn(
                size=[12] + self.lat_size, dtype=self.dtype_list[0],
                device=self.device_list[0])
            self.x0 = torch.randn(
                size=[12] + self.lat_size, dtype=self.dtype_list[0],
                device=self.device_list[0])
        self._warm_x0 = None
        self.b_list = [self.b.clone()]
        self.nv_list = []
        self.lonv_list = []
        self.num_convergence_sample = num_convergence_sample
        self.convergence_history = []
        self.convergence_tol = 0
        self._setup_done = False
        self.asset_identities = []
        self.last_solve_report = {}
        self._cycle_stats = {}
        self._coarse_r0_ref = {}

    def init(self):
        if self._setup_done:
            return self
        if hasattr(self.comm, "Barrier"):
            self.comm.Barrier()
        transitions = len(self.lat_size_list) - 1
        if self.coarse_assets and len(self.coarse_assets) < transitions:
            raise ValueError(
                f"coarse_assets provides {len(self.coarse_assets)} transitions, "
                f"but the hierarchy requires {transitions}")
        self._use_cached_assets = bool(self.coarse_assets)
        parity_fine = None
        for i in range(1, len(self.lat_size_list)):
            if self.support_parity:
                fine = ([self.lat_size[0], self.lat_size[1],
                         self.lat_size[2], self.lat_size[3] // 2]
                        if i == 1 else parity_fine)
                coarse = [fine[axis] // self.mg_grid_size[axis]
                          for axis in range(4)]
                if self.coarse_assets:
                    expected_shape = tuple(int(v) for v in coarse)
                    asset = load_legacy_mg_assets_torch(
                        self.coarse_assets[i - 1],
                        dtype=self.dtype_list[i],
                        device=self.device_list[i])
                    lonv_shape = tuple(int(v) for v in asset["lonv"].shape)
                    if len(lonv_shape) != 10:
                        raise ValueError(
                            f"Legacy parity cache level {i} lonv must be "
                            f"10-D blocked layout, got {lonv_shape}")
                    if (lonv_shape[0] != int(self.dof_list[i]) or
                            lonv_shape[1] != int(self.dof_list[i - 1])):
                        raise ValueError(
                            f"Legacy parity cache level {i} dofs "
                            f"({lonv_shape[0]}, {lonv_shape[1]}) != expected "
                            f"({self.dof_list[i]}, {self.dof_list[i - 1]})")
                    if tuple(asset["coarse_shape"]) != expected_shape:
                        raise ValueError(
                            f"Legacy parity cache level {i} coarse shape "
                            f"{asset['coarse_shape']} != expected "
                            f"{expected_shape}")
                    blocked_fine = (
                        lonv_shape[2] * lonv_shape[3],
                        lonv_shape[4] * lonv_shape[5],
                        lonv_shape[6] * lonv_shape[7],
                        lonv_shape[8] * lonv_shape[9],
                    )
                    if blocked_fine != tuple(int(v) for v in fine):
                        raise ValueError(
                            f"Legacy parity cache level {i} blocked fine "
                            f"shape {blocked_fine} != expected "
                            f"{tuple(fine)}")
                    self.nv_list.append(None)
                    self.lonv_list.append(asset["lonv"])
                    self.b_list.append(torch.zeros(
                        size=[int(self.dof_list[i]), *expected_shape],
                        dtype=self.dtype_list[i],
                        device=self.device_list[i]))
                    self.op_list.append(_CachedLegacyCoarseOperator(
                        asset["hnn"], asset["hdg"], asset["sit"],
                        comm=self.comm, process_grid=self.process_grid,
                        local_extents=expected_shape))
                    self.asset_identities.append({
                        key: asset[key]
                        for key in ("path", "file_sha256",
                                    "dataset_sha256", "coarse_shape")})
                    parity_fine = coarse
                    continue
                _null_vecs = torch.randn(
                    size=[self.dof_list[i], self.dof_list[i - 1]] + fine,
                    dtype=self.dtype_list[i - 1],
                    device=self.device_list[i - 1])
                fine_matvec = (self.op_list[0].matvec_parity if i == 1
                               else self.op_list[i - 1].matvec)
                _null_vecs = give_null_vecs_torch(
                    null_vecs=_null_vecs, matvec=fine_matvec,
                    verbose=self.verbose).to(
                        dtype=self.dtype_list[i],
                        device=self.device_list[i])
                self.nv_list.append(_null_vecs)
                _local_ortho_null_vecs = local_orthogonalize_torch(
                    null_vecs=_null_vecs, coarse_lat_size=coarse,
                    verbose=self.verbose)
                self.lonv_list.append(_local_ortho_null_vecs)
                self.b_list.append(torch.zeros(
                    size=[self.dof_list[i]] + coarse,
                    dtype=self.dtype_list[i],
                    device=self.device_list[i]))
                fine_matvec_batch = (
                    self.op_list[0].matvec_parity_batch if i == 1
                    else self.op_list[i - 1].matvec_batch)
                self.op_list.append(_LazyGalerkinOperator(
                    fine_matvec, _local_ortho_null_vecs,
                    fine_dtype=self.dtype_list[i - 1],
                    fine_device=self.device_list[i - 1],
                    fine_matvec_batch=fine_matvec_batch))
                parity_fine = coarse
                continue
            if self.coarse_assets:
                asset = load_legacy_mg_assets_torch(
                    self.coarse_assets[i - 1],
                    dtype=self.dtype_list[i],
                    device=self.device_list[i])
                expected_shape = tuple(
                    self.lat_size_list[i - 1][axis] //
                    self.mg_grid_size[axis] for axis in range(4))
                expected_shape = (*expected_shape[:3],
                                  expected_shape[3] // 2)
                if tuple(asset["coarse_shape"]) != expected_shape:
                    raise ValueError(
                        f"Legacy cache level {i} coarse shape "
                        f"{asset['coarse_shape']} != expected "
                        f"{expected_shape}")
                if int(asset["lonv"].shape[1]) != int(self.dof_list[i - 1]):
                    raise ValueError(
                        f"Legacy cache level {i} input dof "
                        f"{asset['lonv'].shape[1]} != {self.dof_list[i - 1]}")
                self.nv_list.append(None)
                self.lonv_list.append(asset["lonv"])
                self.b_list.append(torch.zeros(
                    size=[asset["lonv"].shape[0], *expected_shape],
                    dtype=self.dtype_list[i],
                    device=self.device_list[i]))
                self.op_list.append(_CachedLegacyCoarseOperator(
                    asset["hnn"], asset["hdg"], asset["sit"],
                    comm=self.comm, process_grid=self.process_grid,
                    local_extents=expected_shape))
                self.asset_identities.append({
                    key: asset[key]
                    for key in ("path", "file_sha256",
                                "dataset_sha256", "coarse_shape")})
                continue
            _null_vecs = torch.randn(
                size=[self.dof_list[i], self.dof_list[i - 1]] +
                self.lat_size_list[i - 1],
                dtype=self.dtype_list[i - 1],
                device=self.device_list[i - 1])
            _null_vecs = give_null_vecs_torch(
                null_vecs=_null_vecs, matvec=self.op_list[i - 1].matvec,
                verbose=self.verbose).to(
                    dtype=self.dtype_list[i],
                    device=self.device_list[i])
            self.nv_list.append(_null_vecs)
            _local_ortho_null_vecs = local_orthogonalize_torch(
                null_vecs=_null_vecs,
                coarse_lat_size=self.lat_size_list[i],
                verbose=self.verbose)
            self.lonv_list.append(_local_ortho_null_vecs)
            self.b_list.append(torch.zeros(
                size=[self.dof_list[i]] + self.lat_size_list[i],
                dtype=self.dtype_list[i],
                device=self.device_list[i]))
            self.op_list.append(OperatorTorch(
                fine_hopping=self.op_list[i - 1].hopping,
                fine_sitting=self.op_list[i - 1].sitting,
                local_ortho_null_vecs=_local_ortho_null_vecs,
                verbose=self.verbose))
        if not self.coarse_assets:
            self._use_cached_assets = False
        if hasattr(self.comm, "Barrier"):
            self.comm.Barrier()
        self._setup_done = True
        return self

    def end(self):
        self._setup_done = False

    def setup(self):
        return self.init()

    def close(self):
        self.end()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.end()
        return False

    def __del__(self):
        try:
            self.end()
        except Exception:
            pass

    def levels_back(self):
        self.convergence_tol = 0
        self.num_level = (len(self.op_list)
                          if len(self.op_list) <= self.max_level
                          else self.max_level)

    def adaptive(self, iter=0):
        if self.convergence_tol > 3:
            self.num_level = 1
        if (iter + 1) * 2 < self.num_convergence_sample + 1:
            return
        convergence_now = self.convergence_history[-1]
        convergence_sample = self.convergence_history[-(
            self.num_convergence_sample + 1):-1]
        count = sum(1 for c in convergence_sample if c < convergence_now)
        if count >= self.num_convergence_sample // 2:
            self.convergence_tol += 1

    def _level0_warm_start(self, b):
        warm = self._warm_x0.to(b.device).clone()
        if self.support_parity:
            warm = oooxyzt2poooxyzt_torch(warm)[1]
        return warm

    def _finalize_parity_solution(self, x, b_e, b_origin):
        x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
        x_origin = poooxyzt2oooxyzt_torch(torch.stack([x_e, x], dim=0))
        r_origin = b_origin - self.op_list[0].matvec(src=x_origin)
        r_origin_norm, b_origin_norm = norm_many_torch((r_origin, b_origin))
        self._cycle_stats["full_residual_norm"] = r_origin_norm
        self._cycle_stats["full_relative_residual"] = (
            r_origin_norm / max(b_origin_norm, 1e-30))
        return x_origin.clone()

    def cycle(self, level=0):
        from time import perf_counter
        matvec = self.op_list[level].matvec
        b = self.b_list[level].clone()
        b_origin = None
        b_e = None
        if level == 0 and self.support_parity:
            b_origin = b.clone()
            b_eo = oooxyzt2poooxyzt_torch(b)
            b_e = b_eo[0]
            b = self.op_list[0].give_b_parity(b_e=b_e, b_o=b_eo[1])
            matvec = self.op_list[0].matvec_parity
        if level == 0:
            self._cycle_stats = {
                "iterations": 0,
                "vcycles": 0,
                "corrections": [],
                "deflation": None,
                "iteration_samples": [],
                "stop_reason": None,
            }
            self._coarse_r0_ref = {}
        if level == 0 and self.outer_solver == "ca-gcr":
            return self._ca_gcr_cycle(b=b, matvec=matvec,
                                      b_origin=b_origin, b_e=b_e)
        if level == 0 and self.outer_solver == "fgmres":
            return self._fgmres_cycle(b=b, matvec=matvec,
                                      b_origin=b_origin, b_e=b_e)
        if level == 0 and self._warm_x0 is not None:
            x = self._level0_warm_start(b)
        else:
            x = torch.zeros_like(b)
        r = b - matvec(x)
        b_norm, r_norm = norm_many_torch((b, r))
        if level == 0:
            tolerance = self.tol * max(float(b_norm), 1e-30)
            iteration_limit = self.max_iter
            self.convergence_history.append(r_norm)
        else:
            self._coarse_r0_ref.setdefault(level, float(r_norm))
            tolerance = self.coarse_tol * max(
                float(self._coarse_r0_ref[level]), 1e-30)
            iteration_limit = self.coarse_max_iter
            if r_norm < 1e-4:
                return x
        if self.verbose:
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of b:{b_norm}")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of r:{r_norm}")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of x0:{norm_torch(x)}")
        if r_norm < tolerance:
            if level == 0:
                self._cycle_stats["stop_reason"] = "initial_residual"
                if self.support_parity:
                    return self._finalize_parity_solution(x, b_e, b_origin)
            return x

        def coarse_correct(current_x, current_r, reason):
            pre_correction = float(norm_torch(current_r))
            self._cycle_stats["vcycles"] += 1
            restricted = restrict_torch(
                local_ortho_null_vecs=self.lonv_list[level],
                fine_vec=current_r)
            self.b_list[level + 1] = restricted.to(
                dtype=self.dtype_list[level + 1],
                device=self.device_list[level + 1])
            coarse_error = self.cycle(level=level + 1).to(
                dtype=self.dtype_list[level],
                device=self.device_list[level])
            fine_error = prolong_torch(
                local_ortho_null_vecs=self.lonv_list[level],
                coarse_vec=coarse_error)
            updated_x = current_x + fine_error
            updated_r = b - matvec(updated_x)
            post_correction = float(norm_torch(updated_r))
            record = {
                "reason": reason,
                "pre_residual": pre_correction,
                "post_residual": post_correction,
                "accepted": post_correction < pre_correction,
                "applied": False,
                "acceptance_policy": "post_residual_must_improve",
            }
            self._cycle_stats["corrections"].append(record)
            return updated_x, updated_r

        def full_residual_relative():
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = poooxyzt2oooxyzt_torch(
                torch.stack([x_e, x], dim=0))
            residual = b_origin - self.op_list[0].matvec(src=x_origin)
            absolute, b_origin_norm = norm_many_torch(
                (residual, b_origin))
            relative = absolute / max(b_origin_norm, 1e-30)
            return absolute, relative

        corrections_enabled = (
            level < self.num_level - 1 and self.num_restart > 0)
        if (level == 0 and self.deflate and corrections_enabled and
                r_norm > tolerance):
            previous_x, previous_r = x, r
            candidate_x, candidate_r = coarse_correct(x, r, "deflation")
            record = self._cycle_stats["corrections"][-1]
            if record["accepted"]:
                x, r = candidate_x, candidate_r
                record["applied"] = True
            else:
                corrections_enabled = False
                x, r = previous_x, previous_r
            r_norm = norm_torch(r)
            self._cycle_stats["deflation"] = dict(
                self._cycle_stats["corrections"][-1])
        r_tilde = r.clone()
        p = torch.zeros_like(b)
        v = torch.zeros_like(b)
        s = torch.zeros_like(b)
        t = torch.zeros_like(b)
        rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        start_time = perf_counter()
        iter_times = []
        since_correction = 0
        calibration_done = not (level == 0 and self.adaptive_correction)
        check_stride = 4
        stopped_by_tolerance = False
        full_gate_checks = 0
        full_gate_passed = False
        near_tolerance = False
        breakdown_restarts = 0
        if self.verbose:
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Starting Iterations")
        for i in range(iteration_limit):
            iter_start_time = perf_counter()
            try:
                rho = vdot_torch(r_tilde, r)
                if abs(rho) < 1e-20:
                    raise RuntimeError("rho")
                beta = (rho / rho_prev) * (alpha / omega)
                rho_prev = rho
                p = r + beta * (p - omega * v)
                v = matvec(p)
                rtv = vdot_torch(r_tilde, v)
                if abs(rtv) < 1e-20:
                    raise RuntimeError("rtv")
                alpha = rho / rtv
                if not bool(torch.isfinite(alpha)):
                    raise RuntimeError("alpha non-finite")
                s = r - alpha * v
                t = matvec(s)
                tts, ts = vdot_many_torch(((t, t), (t, s)))
                if abs(tts) < 1e-20:
                    raise RuntimeError("tts")
                omega = ts / tts
                if not bool(torch.isfinite(omega)):
                    raise RuntimeError("omega non-finite")
            except RuntimeError:
                breakdown_restarts += 1
                if self.verbose:
                    print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:"
                          f"BiCGStab breakdown at iter {i}, restarting...")
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                continue
            x = x + alpha * p + omega * s
            r = s - omega * t
            r_norm = norm_torch(r)
            since_correction += 1
            total = i + 1
            if level == 0:
                self.convergence_history.append(r_norm)
                self._cycle_stats["iterations"] = total
                self._cycle_stats["iteration_samples"].append({
                    "iteration": total,
                    "residual": float(r_norm),
                    "relative_residual": float(
                        r_norm / max(float(b_norm), 1e-30)),
                    "since_correction": since_correction,
                })
            if self.verbose:
                print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                      f"B-{level}-bistabcg-Iteration {i}: Residual = {r_norm:.6e}")
            if (level == 0 and total % 48 == 0 and
                    self.comm.Get_size() == 1):
                r = b - matvec(x)
                r_norm = norm_torch(r)
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                since_correction = 0
                self.convergence_history[-1] = r_norm
                sample = self._cycle_stats["iteration_samples"][-1]
                sample["residual"] = float(r_norm)
                sample["relative_residual"] = float(
                    r_norm / max(float(b_norm), 1e-30))
                sample["reliable_refresh"] = True
            near_tolerance = near_tolerance or r_norm <= 4.0 * tolerance
            do_check = near_tolerance or total % check_stride == 0
            if level == 0 and corrections_enabled and not calibration_done:
                if total >= self.correction_calibration:
                    calibration_done = True
            if do_check and r_norm <= tolerance:
                if level == 0 and self.support_parity:
                    full_absolute, full_relative = full_residual_relative()
                    full_gate_checks += 1
                    self._cycle_stats["last_full_gate"] = {
                        "iteration": total,
                        "absolute_residual": full_absolute,
                        "relative_residual": full_relative,
                    }
                    if full_relative <= self.tol:
                        full_gate_passed = True
                        stopped_by_tolerance = True
                        self._cycle_stats["stop_reason"] = "full_residual"
                        break
                else:
                    stopped_by_tolerance = True
                    self._cycle_stats["stop_reason"] = "native_tolerance"
                    break
            correction_due = (
                corrections_enabled and do_check and
                since_correction >= self.num_restart and
                r_norm > 100.0 * tolerance)
            if level == 0 and self.adaptive_correction:
                correction_due = correction_due and calibration_done
            if correction_due:
                previous_x, previous_r = x, r
                candidate_x, candidate_r = coarse_correct(
                    x, r, "periodic")
                record = self._cycle_stats["corrections"][-1]
                if record["accepted"]:
                    x, r = candidate_x, candidate_r
                    record["applied"] = True
                    r_tilde = r.clone()
                    p = torch.zeros_like(b)
                    v = torch.zeros_like(b)
                    s = torch.zeros_like(b)
                    t = torch.zeros_like(b)
                    rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                    rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                    alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                    omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                else:
                    corrections_enabled = False
                    x, r = previous_x, previous_r
                r_norm = norm_torch(r)
                since_correction = 0
                if level == 0:
                    self.convergence_history.append(r_norm)
                    self._cycle_stats["iteration_samples"][-1][
                        "post_correction_residual"] = float(r_norm)
            iter_times.append(perf_counter() - iter_start_time)
            if self.verbose:
                print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                      f"F-{level}-bistabcg-Iteration {i}: Residual = "
                      f"{r_norm:.6e}, Time = {iter_times[-1]:.6f} s")
        if level == 0:
            if self._cycle_stats["stop_reason"] is None:
                self._cycle_stats["stop_reason"] = (
                    "full_residual" if stopped_by_tolerance else
                    "iteration_limit")
            corrections = self._cycle_stats["corrections"]
            self._cycle_stats["correction_gate_disabled"] = not corrections_enabled
            self._cycle_stats["calibration_done"] = calibration_done
            self._cycle_stats["full_gate_checks"] = full_gate_checks
            self._cycle_stats["full_gate_passed"] = full_gate_passed
            self._cycle_stats["corrections_accepted"] = sum(
                bool(item.get("accepted")) for item in corrections)
            self._cycle_stats["corrections_rejected"] = sum(
                not bool(item.get("accepted")) for item in corrections)
            self._cycle_stats["breakdown_restarts"] = breakdown_restarts
            self._cycle_stats["native_residual"] = float(r_norm)
            self._cycle_stats["native_relative_residual"] = float(
                r_norm / max(float(b_norm), 1e-30))
        total_time = perf_counter() - start_time
        if self.verbose:
            avg_iter_time = (sum(iter_times) / len(iter_times)
                             if iter_times else 0.0)
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n Performance Statistics:")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"Total iterations: {len(iter_times)}")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"Total time: {total_time:.6f} seconds")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"Average time per iteration: {avg_iter_time:.6f} s")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"Final residual: {r_norm:.2e}")
        if level == 0 and self.support_parity:
            x = self._finalize_parity_solution(x, b_e, b_origin)
            if self.verbose:
                print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                      f"Final residual(origin): "
                      f"{self._cycle_stats['full_residual_norm']:.2e}")
        return x

    def _vcycle_preconditioner(self, level=0, matvec=None, mu_pre=None,
                               mu_post=None):
        if mu_pre is None:
            mu_pre = self.mu_pre
        if mu_post is None:
            mu_post = self.mu_post
        if matvec is None:
            matvec = self.op_list[level].matvec

        def mr_steps(rhs, start, steps):
            x = start
            residual = rhs - matvec(x)
            for _ in range(max(0, int(steps))):
                image = matvec(residual)
                denominator = vdot_torch(image, image)
                if (not bool(torch.isfinite(denominator)) or
                        abs(denominator) < 1e-30):
                    break
                alpha = vdot_torch(image, residual) / denominator
                if not bool(torch.isfinite(alpha)):
                    break
                x = x + alpha * residual
                residual = residual - alpha * image
            return x

        def apply(residual):
            x = mr_steps(residual, torch.zeros_like(residual), mu_pre)
            residual_for_coarse = (residual - matvec(x) if mu_pre
                                   else residual)
            restricted = restrict_torch(
                local_ortho_null_vecs=self.lonv_list[level],
                fine_vec=residual_for_coarse)
            self.b_list[level + 1] = restricted.to(
                dtype=self.dtype_list[level + 1],
                device=self.device_list[level + 1])
            coarse_error = self.cycle(level=level + 1).to(
                dtype=self.dtype_list[level],
                device=self.device_list[level])
            x = x + prolong_torch(
                local_ortho_null_vecs=self.lonv_list[level],
                coarse_vec=coarse_error)
            if mu_post:
                x = mr_steps(residual, x, mu_post)
            return x
        return apply

    def _ca_gcr_cycle(self, b, matvec, b_origin, b_e):
        history = []
        stats = {}
        tolerance = self.tol * max(float(norm_torch(b)), 1e-30)
        self.convergence_history.append(
            float(norm_torch(b - matvec(b * 0))))
        precond = (self._vcycle_preconditioner(
            level=0, matvec=matvec, mu_pre=self.mu_pre,
            mu_post=self.mu_post) if self.num_level > 1 else None)
        x = ca_gcr_torch(
            b, matvec, tol=tolerance, max_iter=self.max_iter,
            block_dim=self.ca_gcr_block_dim,
            x0=(self._level0_warm_start(b) if self._warm_x0 is not None
                else None),
            precond=precond, if_rtol=False, verbose=self.verbose,
            history=history, stats=stats)
        self._cycle_stats.update(stats)
        self._cycle_stats["outer_solver"] = "ca-gcr"
        self._cycle_stats["block_dim"] = int(self.ca_gcr_block_dim)
        self._cycle_stats["preconditioner"] = (
            "v-cycle" if precond is not None else "none")
        self._cycle_stats["iteration_samples"] = [
            {"block": index + 1, "residual": float(value)}
            for index, value in enumerate(
                stats.get("block_residual_samples", []))]
        self.convergence_history.extend(float(v) for v in history)
        if self.support_parity:
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = poooxyzt2oooxyzt_torch(
                torch.stack([x_e, x], dim=0))
            r_origin = b_origin - self.op_list[0].matvec(src=x_origin)
            r_origin_norm, b_origin_norm = norm_many_torch(
                (r_origin, b_origin))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
            x = x_origin.clone()
        else:
            r_origin = b - matvec(x)
            r_origin_norm, b_origin_norm = norm_many_torch((r_origin, b))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
        return x

    def _fgmres_cycle(self, b, matvec, b_origin, b_e):
        history = []
        stats = {}
        self.convergence_history.append(
            float(norm_torch(b - matvec(b * 0))))
        precond = (self._vcycle_preconditioner(
            level=0, matvec=matvec, mu_pre=self.mu_pre,
            mu_post=self.mu_post) if self.num_level > 1 else None)
        x = fgmres_torch(
            b, matvec, tol=self.tol, max_iter=self.max_iter, restart=10,
            x0=(self._level0_warm_start(b) if self._warm_x0 is not None
                else None),
            precond=precond, if_rtol=True, verbose=self.verbose,
            history=history, stats=stats)
        self._cycle_stats.update(stats)
        self._cycle_stats["outer_solver"] = "fgmres"
        self._cycle_stats["restart"] = 10
        self._cycle_stats["restart_cycles"] = int(
            stats.get("restart_cycles", 0))
        self._cycle_stats["preconditioner"] = (
            "v-cycle" if precond is not None else "none")
        self._cycle_stats["iteration_samples"] = [
            {"iteration": index + 1, "residual": float(value)}
            for index, value in enumerate(
                stats.get("estimated_residual_samples", []))]
        self.convergence_history.extend(float(v) for v in history)
        if self.support_parity:
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = poooxyzt2oooxyzt_torch(
                torch.stack([x_e, x], dim=0))
            r_origin = b_origin - self.op_list[0].matvec(src=x_origin)
            r_origin_norm, b_origin_norm = norm_many_torch(
                (r_origin, b_origin))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
            x = x_origin.clone()
        else:
            r_origin = b - matvec(x)
            r_origin_norm, b_origin_norm = norm_many_torch((r_origin, b))
            self._cycle_stats["full_residual_norm"] = r_origin_norm
            self._cycle_stats["full_relative_residual"] = (
                r_origin_norm / max(b_origin_norm, 1e-30))
        return x

    def _cycle_absolute_tolerance_reference(self, level=0):
        """Regression oracle for the pre-parity absolute-tolerance control path."""
        matvec = self.op_list[level].matvec
        b = self.b_list[level].clone()
        if level == 0 and self.support_parity:
            b_origin = b.clone()
            b_eo = oooxyzt2poooxyzt_torch(b)
            b_e = b_eo[0]
            b_o = b_eo[1]
            b = self.op_list[0].give_b_parity(b_e=b_e, b_o=b_o)
            matvec = self.op_list[0].matvec_parity
        x = torch.zeros_like(b)
        r = b - matvec(x)
        r_norm = norm_torch(r)
        _tol = (r_norm * 0.5 if level != self.num_level - 1
                else r_norm * 0.1)
        if self.verbose:
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of b:{norm_torch(b)}")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of r:{r_norm}")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Norm of x0:{norm_torch(x)}")
        if level == 0:
            self.convergence_history.append(r_norm)
            _tol = self.tol
        if r_norm < _tol:
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n x0 is just right!")
            return x
        r_tilde = r.clone()
        p = torch.zeros_like(b)
        v = torch.zeros_like(b)
        s = torch.zeros_like(b)
        t = torch.zeros_like(b)
        rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
        from time import perf_counter
        start_time = perf_counter()
        iter_times = []
        count_restart = 0
        print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:Starting Iterations")
        for i in range(self.max_iter):
            iter_start_time = perf_counter()
            try:
                rho = vdot_torch(r_tilde, r)
                if abs(rho) < 1e-20:
                    raise RuntimeError("rho")
                beta = (rho / rho_prev) * (alpha / omega)
                rho_prev = rho
                p = r + beta * (p - omega * v)
                v = matvec(p)
                rtv = vdot_torch(r_tilde, v)
                if abs(rtv) < 1e-20:
                    raise RuntimeError("rtv")
                alpha = rho / rtv
                if not bool(torch.isfinite(alpha)):
                    raise RuntimeError("alpha non-finite")
                s = r - alpha * v
                t = matvec(s)
                tts, ts = vdot_many_torch(((t, t), (t, s)))
                if abs(tts) < 1e-20:
                    raise RuntimeError("tts")
                omega = ts / tts
                if not bool(torch.isfinite(omega)):
                    raise RuntimeError("omega non-finite")
            except RuntimeError:
                if self.verbose:
                    print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n {level}:"
                          f"BiCGStab breakdown at iter {i}, restarting...")
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                r_norm = norm_torch(r)
                if level == 0:
                    self.convergence_history.append(r_norm)
                continue
            x = x + alpha * p + omega * s
            r = s - omega * t
            r_norm = norm_torch(r)
            if level == 0:
                self.convergence_history.append(r_norm)
            if self.verbose:
                print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                      f"B-{level}-bistabcg-Iteration {i}: Residual = {r_norm:.6e}")
            count_restart += 1
            if level < self.num_level - 1 and count_restart > self.num_restart:
                if level == 0 and self.support_parity:
                    x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
                    x_origin = poooxyzt2oooxyzt_torch(
                        torch.stack([x_e, x], dim=0))
                    r = b_origin - self.op_list[0].matvec(src=x_origin)
                r_coarse = restrict_torch(
                    local_ortho_null_vecs=self.lonv_list[level], fine_vec=r)
                self.b_list[level + 1] = r_coarse.to(
                    dtype=self.dtype_list[level + 1],
                    device=self.device_list[level + 1])
                e_coarse = self.cycle(level=level + 1).to(
                    dtype=self.dtype_list[level],
                    device=self.device_list[level])
                e_fine = prolong_torch(
                    local_ortho_null_vecs=self.lonv_list[level],
                    coarse_vec=e_coarse)
                if level == 0 and self.support_parity:
                    e_fine_eo = oooxyzt2poooxyzt_torch(e_fine)
                    e_fine = e_fine_eo[1]
                x = x + e_fine
                r = b - matvec(x)
                count_restart = 0
                r_tilde = r.clone()
                p = torch.zeros_like(b)
                v = torch.zeros_like(b)
                s = torch.zeros_like(b)
                t = torch.zeros_like(b)
                rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
                omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
            r_norm = norm_torch(r)
            if level == 0:
                self.convergence_history.append(r_norm)
                self.adaptive(iter=i)
            iter_time = perf_counter() - iter_start_time
            iter_times.append(iter_time)
            if self.verbose:
                print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                      f"F-{level}-bistabcg-Iteration {i}: Residual = "
                      f"{r_norm:.6e}, Time = {iter_time:.6f} s")
            if r_norm < _tol:
                if self.verbose:
                    print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n Converged at "
                          f"iteration {i} with residual {r_norm:.6e}")
                break
        else:
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n Warning: Maximum "
                  "iterations reached, may not have converged")
        total_time = perf_counter() - start_time
        avg_iter_time = sum(iter_times) / len(iter_times)
        print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n Performance Statistics:")
        print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n Total iterations: {len(iter_times)}")
        print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n Total time: {total_time:.6f} seconds")
        print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n Average time per iteration: {avg_iter_time:.6f} s")
        print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n Final residual: {r_norm:.2e}")
        if level == 0 and self.support_parity:
            x_e = self.op_list[0].give_x_e(b_e=b_e, x_o=x)
            x_origin = poooxyzt2oooxyzt_torch(
                torch.stack([x_e, x], dim=0))
            r_origin = b_origin - self.op_list[0].matvec(src=x_origin)
            r_norm_origin, _ = norm_many_torch((r_origin, b_origin))
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"Final residual(origin): {r_norm_origin:.2e}")
            x = x_origin.clone()
        return x

    def fused_batch_available(self):
        if self.with_cuda_qcu:
            return False
        if self.outer_solver not in ("bicgstab", "fgmres"):
            return False
        return True

    def solve_batch(self, sources, outputs, *, source_indices, batch_index,
                    tolerance):
        return solve_batch_sources_torch(
            self, sources, outputs, source_indices=source_indices,
            batch_index=batch_index, tolerance=tolerance)

    def solve(self, b=None, x0=None):
        from time import perf_counter
        if b is not None:
            self.b = b.reshape([12] + list(b.shape)[2:]).contiguous().clone()
            self.b_list[0] = self.b.clone()
        if x0 is not None:
            self._warm_x0 = x0.reshape(
                [12] + list(x0.shape)[2:]).contiguous().clone()
        else:
            self._warm_x0 = None
        self.levels_back()
        start_time = perf_counter()
        x = self.cycle()
        total_time = perf_counter() - start_time
        self.last_solve_report = {
            **self._cycle_stats,
            "backend": "torch",
            "variant": "legacy",
            "device": str(self.device_list[0]),
            "outer_solver": (
                "CA-GCR" if self.outer_solver == "ca-gcr" else
                "FGMRES(10)" if self.outer_solver == "fgmres" else
                "BiCGStab"),
            "outer_solver_selection": self.outer_solver,
            "residual_scope": "schur",
            "stop_criterion": (
                "native_absolute_residual"
                if self.outer_solver == "ca-gcr"
                else "relative_true_residual"
                if self.outer_solver == "fgmres"
                else "relative_schur_residual"),
            "outer_solver_note": (
                "Selected outer solver is recorded verbatim. The Torch "
                "Legacy hierarchy has not been shown to reproduce the CUDA "
                "MG-only iteration gains."),
            "tolerance": float(self.tol),
            "restart": int(self.num_restart),
            "coarse_max_iter": int(self.coarse_max_iter),
            "coarse_tolerance": float(self.coarse_tol),
            "initial_guess": "zero",
            "trace": False,
            "asset_identities": list(self.asset_identities),
            "solve_seconds": total_time,
        }
        if self.verbose and self.convergence_history:
            print("PYQSW::SOLVER::LEGACY_MULTIGRID:\n Performance Statistics:")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"Total time: {total_time:.6f} seconds")
            print(f"PYQSW::SOLVER::LEGACY_MULTIGRID:\n "
                  f"Final residual: {self.convergence_history[-1]:.2e}")
        return x.reshape([4, 3] + list(x.shape[-4:]))

    def plot(self, save_path=None):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.semilogy(range(1, len(self.convergence_history) + 1),
                     self.convergence_history, "b-o", markersize=4,
                     linewidth=2)
        if save_path is not None:
            plt.savefig(save_path)
        return plt.gcf()


def _batch_ones_complex(batch, dtype, device):
    return torch.ones(int(batch), dtype=dtype, device=device)


def _batch_broadcast(scalar, like):
    return scalar.reshape([int(scalar.shape[0])] + [1] * (like.ndim - 1))


def _batch_mask(mask, like):
    return mask.reshape([int(mask.shape[0])] + [1] * (like.ndim - 1))


def _batch_finite_complex(value):
    return torch.isfinite(value.real) & torch.isfinite(value.imag)


def _batch_norms(value):
    return torch.sqrt(torch.clamp(batch_norm2_torch(value), min=0.0))


def _batch_safe_ratio(numer, denom, bad):
    one = torch.ones_like(denom)
    safe_denom = torch.where(bad, one, denom)
    return torch.where(bad, torch.zeros_like(numer), numer / safe_denom)


def _batched_mr_steps_torch(matvec, rhs, start, steps):
    x = start
    if int(steps) <= 0:
        return x
    residual = rhs - matvec(x)
    for _ in range(int(steps)):
        image = matvec(residual)
        denominator = batch_vdot_torch(image, image).real
        numerator = batch_vdot_torch(image, residual)
        bad = (~torch.isfinite(denominator) |
               (denominator.abs() <= 1e-30) |
               ~_batch_finite_complex(numerator))
        alpha = _batch_safe_ratio(
            numerator, denominator.to(numerator.dtype), bad)
        bad = bad | (~_batch_finite_complex(alpha))
        alpha = torch.where(bad, torch.zeros_like(alpha), alpha)
        x = x + _batch_broadcast(alpha, x) * residual
        residual = residual - _batch_broadcast(alpha, residual) * image
    return x


class _LegacyBatchContext:
    def __init__(self, mg, b_origin_flat, b_e, b_o):
        self.mg = mg
        self.b_origin_flat = b_origin_flat
        self.b_e = b_e
        self.b_o = b_o
        self.op0 = mg.op_list[0]
        if mg.support_parity:
            self.matvec0 = self.op0.matvec_parity_batch
        else:
            self.matvec0 = self.op0.matvec_batch
        self.level_matvecs = {0: self.matvec0}
        self.corrections_total = 0

    def matvec_level(self, level):
        cached = self.level_matvecs.get(level)
        if cached is not None:
            return cached
        op = self.mg.op_list[level]
        method = getattr(op, "matvec_batch", None)
        if method is None:
            raise RuntimeError(
                f"Torch LegacyMG level {level} operator has no matvec_batch")
        self.level_matvecs[level] = method
        return method


def _split_parity_batch_torch(flat):
    eo = oooxyzt2poooxyzt_torch(flat)
    return eo[0], eo[1]


def _merge_parity_batch_torch(x_e, x_o):
    return poooxyzt2oooxyzt_torch(torch.stack([x_e, x_o], dim=0))


def _full_apply_batch_torch(ctx, x_flat, x_e=None, x_o=None):
    mg = ctx.mg
    if mg.support_parity:
        if x_e is None or x_o is None:
            x_e, x_o = _split_parity_batch_torch(x_flat)
        op = ctx.op0
        y_e = op.matvec_ee_batch(x_e) + op.matvec_eo_batch(x_o)
        y_o = op.matvec_oe_batch(x_e) + op.matvec_oo_batch(x_o)
        return _merge_parity_batch_torch(y_e, y_o)
    return ctx.op0.matvec_batch(x_flat)


def _full_relative_residual_batch_torch(ctx, x_rhs, rhs_parity=None):
    mg = ctx.mg
    if mg.support_parity:
        b_e = ctx.b_e if rhs_parity is None else rhs_parity[0]
        b_o = ctx.b_o if rhs_parity is None else rhs_parity[1]
        x_o = x_rhs
        x_e = ctx.op0.give_x_e_batch(b_e=b_e, x_o=x_o)
        y_e = ctx.op0.matvec_ee_batch(x_e) + ctx.op0.matvec_eo_batch(x_o)
        y_o = ctx.op0.matvec_oe_batch(x_e) + ctx.op0.matvec_oo_batch(x_o)
        res2 = batch_norm2_torch(b_e - y_e) + batch_norm2_torch(b_o - y_o)
        b2 = batch_norm2_torch(b_e) + batch_norm2_torch(b_o)
    else:
        x_full = x_rhs
        r = ctx.b_origin_flat - ctx.op0.matvec_batch(x_full)
        res2 = batch_norm2_torch(r)
        b2 = batch_norm2_torch(ctx.b_origin_flat)
    absolute = torch.sqrt(torch.clamp(res2, min=0.0))
    denominator = torch.sqrt(torch.clamp(b2, min=0.0))
    relative = torch.where(
        denominator > 0.0, absolute / torch.clamp(denominator, min=1e-300),
        torch.where(absolute == 0.0, torch.zeros_like(absolute),
                    torch.full_like(absolute, float("inf"))))
    return relative, absolute


def _coarse_correct_batch_torch(ctx, level, b, current_x, current_r):
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    pre_norm = _batch_norms(current_r)
    ctx.corrections_total += 1
    restricted = restrict_batch_torch(
        local_ortho_null_vecs=mg.lonv_list[level], fine_vec=current_r)
    restricted = restricted.to(
        dtype=mg.dtype_list[level + 1], device=mg.device_list[level + 1])
    coarse_error, _stats = _cycle_batch_torch(
        ctx, level + 1, restricted, None)
    coarse_error = coarse_error.to(
        dtype=mg.dtype_list[level], device=mg.device_list[level])
    fine_error = prolong_batch_torch(
        local_ortho_null_vecs=mg.lonv_list[level], coarse_vec=coarse_error)
    candidate_x = current_x + fine_error
    updated_r = b - matvec(candidate_x)
    post_norm = _batch_norms(updated_r)
    accepted = post_norm < pre_norm
    return candidate_x, updated_r, accepted, int(accepted.sum().item())


def _vcycle_preconditioner_batch_torch(ctx, level, residual):
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    x = torch.zeros_like(residual)
    x = _batched_mr_steps_torch(matvec, residual, x, mg.mu_pre)
    residual_for_coarse = (residual - matvec(x) if mg.mu_pre else residual)
    restricted = restrict_batch_torch(
        local_ortho_null_vecs=mg.lonv_list[level],
        fine_vec=residual_for_coarse)
    restricted = restricted.to(
        dtype=mg.dtype_list[level + 1], device=mg.device_list[level + 1])
    coarse_error, _ = _cycle_batch_torch(ctx, level + 1, restricted, None)
    coarse_error = coarse_error.to(
        dtype=mg.dtype_list[level], device=mg.device_list[level])
    x = x + prolong_batch_torch(
        local_ortho_null_vecs=mg.lonv_list[level],
        coarse_vec=coarse_error)
    x = _batched_mr_steps_torch(matvec, residual, x, mg.mu_post)
    return x


def _cycle_batch_fgmres_torch(ctx, level, b, max_iter, x0):
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    b_norm = _batch_norms(b)
    target = mg.tol * torch.clamp(b_norm, min=1e-30)
    batch = int(b.shape[0])
    device = b.device
    dtype = b.dtype
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    stop_reasons = ["iteration_limit"] * batch
    x_full = (x0.clone() if x0 is not None else torch.zeros_like(b))
    r = b - matvec(x_full)
    r_norm = _batch_norms(r)
    active = r_norm > target
    if not bool(active.any().item()):
        for i in range(batch):
            stop_reasons[i] = ("zero_residual" if float(b_norm[i]) == 0.0
                               else "initial_residual")
        return x_full, {
            "iterations": iterations,
            "vcycles": torch.zeros_like(iterations),
            "stop_reasons": stop_reasons, "statistics": {}}
    if mg.num_level <= 1:
        def precond(value):
            return value
    else:
        def precond(value):
            return _vcycle_preconditioner_batch_torch(ctx, 0, value)
    restart = 10
    while int(active.sum().item()) > 0:
        index = torch.arange(batch, device=device)[active]
        a = int(index.numel())
        b_act = b[index]
        tol_act = target[index]
        x = x_full[index]
        budget = int(max_iter) - iterations[index]
        if not bool((budget > 0).any().item()):
            break
        max_budget = int(budget.max().item())
        n_inner = min(restart, max_budget)
        r_act = b_act - matvec(x)
        beta = _batch_norms(r_act)
        zero_beta = beta <= 0.0
        safe_beta = torch.where(zero_beta, torch.ones_like(beta), beta)
        V = [torch.zeros_like(r_act) for _ in range(n_inner + 1)]
        Z = [torch.zeros_like(r_act) for _ in range(n_inner)]
        V[0] = r_act / _batch_broadcast(safe_beta.to(dtype), r_act)
        cdtype = dtype
        H = torch.zeros((a, n_inner + 1, n_inner), dtype=cdtype,
                        device=device)
        g = torch.zeros((a, n_inner + 1), dtype=cdtype, device=device)
        cs = torch.zeros((a, n_inner), dtype=cdtype, device=device)
        sn = torch.zeros((a, n_inner), dtype=cdtype, device=device)
        g[:, 0] = beta.to(cdtype)
        max_inner = 0
        for j in range(n_inner):
            z_j = precond(V[j])
            Z[j] = z_j
            w = matvec(z_j)
            for i in range(j + 1):
                h_ij = batch_vdot_torch(V[i], w)
                H[:, i, j] = h_ij
                w = w - _batch_broadcast(h_ij, w) * V[i]
            h_next = torch.sqrt(torch.clamp(batch_norm2_torch(w), min=0.0))
            H[:, j + 1, j] = h_next.to(cdtype)
            safe_next = torch.where(h_next > 0.0, h_next,
                                    torch.ones_like(h_next))
            V[j + 1] = torch.where(
                _batch_mask(h_next > 0.0, w),
                w / _batch_broadcast(safe_next.to(dtype), w),
                torch.zeros_like(w))
            for i in range(j):
                temp = (cs[:, i].conj() * H[:, i, j] +
                        sn[:, i].conj() * H[:, i + 1, j])
                H[:, i + 1, j] = (-sn[:, i] * H[:, i, j] +
                                  cs[:, i] * H[:, i + 1, j])
                H[:, i, j] = temp
            a_diag = H[:, j, j]
            b_diag = H[:, j + 1, j]
            den = torch.sqrt(torch.clamp(
                a_diag.abs() ** 2 + b_diag.abs() ** 2, min=0.0))
            safe_den = torch.where(den > 0.0, den, torch.ones_like(den))
            sn_j = torch.where(den > 0.0, b_diag / safe_den,
                               torch.zeros_like(b_diag))
            cs_j = torch.where(den > 0.0, a_diag / safe_den,
                               torch.ones_like(a_diag))
            H[:, j, j] = (cs_j.conj() * a_diag + sn_j.conj() * b_diag)
            H[:, j + 1, j] = 0.0
            g_old = g[:, j]
            g[:, j + 1] = -sn_j * g_old
            g[:, j] = cs_j.conj() * g_old
            cs[:, j] = cs_j
            sn[:, j] = sn_j
            max_inner = j + 1
            est = g[:, j + 1].abs()
            if bool((est <= tol_act).all().item()):
                break
        if max_inner == 0:
            max_inner = n_inner
        eta = torch.zeros((a, max_inner), dtype=cdtype, device=device)
        for i in range(max_inner - 1, -1, -1):
            rhs_i = g[:, i].clone()
            for jj in range(i + 1, max_inner):
                rhs_i = rhs_i - H[:, i, jj] * eta[:, jj]
            diag = H[:, i, i]
            safe_diag = torch.where(diag.abs() > 0.0, diag,
                                    torch.ones_like(diag))
            eta[:, i] = torch.where(diag.abs() > 0.0, rhs_i / safe_diag,
                                    torch.zeros_like(rhs_i))
        dx = torch.zeros_like(x)
        for j in range(max_inner):
            dx = dx + _batch_broadcast(eta[:, j], dx) * Z[j]
        x = x + dx
        x_full[index] = x
        iterations[index] += max_inner
        r_act = b_act - matvec(x)
        r_norm_act = _batch_norms(r_act)
        done = r_norm_act <= tol_act
        budget_left = iterations[index] < int(max_iter)
        still = ~done & budget_left
        done_idx = index[done]
        for idx_value in done_idx.tolist():
            stop_reasons[int(idx_value)] = "native_tolerance"
        active[index[done]] = False
        active[index[~still & ~done]] = False
        for idx_value in index[~still & ~done].tolist():
            stop_reasons[int(idx_value)] = "iteration_limit"
    return x_full, {
        "iterations": iterations,
        "vcycles": torch.zeros_like(iterations),
        "stop_reasons": stop_reasons,
        "statistics": {},
    }


def _cycle_batch_bicgstab_torch(ctx, level, b, tol_vec, max_iter, x0):
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    corrections_enabled = (level < mg.num_level - 1 and
                           mg.num_restart > 0 and level == 0)
    x = (x0.clone() if x0 is not None else torch.zeros_like(b))
    batch = int(b.shape[0])
    device = b.device
    dtype = b.dtype
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    vcycles = torch.zeros(batch, dtype=torch.int64, device=device)
    stop_reasons = ["iteration_limit"] * batch
    breakdowns = torch.zeros(batch, dtype=torch.int64, device=device)
    r = b - matvec(x)
    r_norm = _batch_norms(r)
    active = r_norm > tol_vec
    if not bool(active.any().item()):
        for i in range(batch):
            stop_reasons[i] = "initial_residual"
        return x, {
            "iterations": iterations, "vcycles": vcycles,
            "stop_reasons": stop_reasons, "breakdown_restarts": breakdowns}
    if level > 0 and bool((r_norm < 1e-4).all().item()):
        for i in range(batch):
            stop_reasons[i] = "initial_residual"
        return x, {
            "iterations": iterations, "vcycles": vcycles,
            "stop_reasons": stop_reasons, "breakdown_restarts": breakdowns}
    one = _batch_ones_complex(batch, dtype, device)
    r_tilde = r.clone()
    p = torch.zeros_like(r)
    v = torch.zeros_like(r)
    s = torch.zeros_like(r)
    t = torch.zeros_like(r)
    rho_prev = one.clone()
    alpha = one.clone()
    omega = one.clone()
    since_correction = torch.zeros(batch, dtype=torch.int64, device=device)
    corr_enabled_col = torch.ones(batch, dtype=torch.bool, device=device)
    calibration_done = not (level == 0 and mg.adaptive_correction)
    floor = 1e-20
    for it in range(int(max_iter)):
        if not bool(active.any().item()):
            break
        active_m = _batch_mask(active, r)
        rho = batch_vdot_torch(r_tilde, r)
        bad = (~_batch_finite_complex(rho) | (rho.abs() <= floor) |
               (rho_prev.abs() <= 1e-30) | (omega.abs() <= 1e-30))
        beta = _batch_safe_ratio(rho * alpha, rho_prev * omega, bad)
        bad = bad | (~_batch_finite_complex(beta))
        skip = (~active) | bad
        skip_m = _batch_mask(skip, r)
        p_candidate = (r + _batch_broadcast(beta, r) *
                       (p - _batch_broadcast(omega, r) * v))
        p = torch.where(skip_m, torch.zeros_like(p), p_candidate)
        v = matvec(p)
        rtv = batch_vdot_torch(r_tilde, v)
        bad_rtv = (~_batch_finite_complex(rtv) | (rtv.abs() <= floor))
        skip = skip | bad_rtv
        skip_m = _batch_mask(skip, r)
        alpha_new = _batch_safe_ratio(rho, rtv, skip)
        s_new = r - _batch_broadcast(alpha_new, r) * v
        s = torch.where(skip_m, torch.zeros_like(s), s_new)
        t = matvec(s)
        tts = batch_vdot_torch(t, t)
        ts = batch_vdot_torch(t, s)
        bad_omega = (~_batch_finite_complex(tts) | ~_batch_finite_complex(ts) |
                     (tts.abs() <= floor))
        skip = skip | bad_omega
        skip_m = _batch_mask(skip, r)
        omega_new = _batch_safe_ratio(ts, tts, skip)
        r_old = r
        x = x + _batch_broadcast(alpha_new, x) * p + _batch_broadcast(omega_new, x) * s
        r = torch.where(skip_m, r_old,
                        s - _batch_broadcast(omega_new, r) * t)
        r_tilde = torch.where(skip_m, r, r_tilde)
        p = torch.where(skip_m, torch.zeros_like(p), p)
        v = torch.where(skip_m, torch.zeros_like(v), v)
        s = torch.where(skip_m, torch.zeros_like(s), s)
        t = torch.where(skip_m, torch.zeros_like(t), t)
        rho_prev = torch.where(skip, one, rho)
        alpha = torch.where(skip, one, alpha_new)
        omega = torch.where(skip, one, omega_new)
        iterations[active] += 1
        breakdowns += (bad & active).to(torch.int64)
        r_norm = _batch_norms(r)
        if (level == 0 and (it + 1) % 48 == 0 and
                int(mg.comm.Get_size()) == 1):
            r = b - matvec(x)
            r_tilde = torch.where(active_m, r, r_tilde)
            p = torch.where(active_m, torch.zeros_like(p), p)
            v = torch.where(active_m, torch.zeros_like(v), v)
            s = torch.where(active_m, torch.zeros_like(s), s)
            t = torch.where(active_m, torch.zeros_like(t), t)
            rho_prev = torch.where(active, one, rho_prev)
            alpha = torch.where(active, one, alpha)
            omega = torch.where(active, one, omega)
            since_correction[active] = 0
            r_norm = _batch_norms(r)
        near = r_norm <= 4.0 * tol_vec
        do_check = bool(near.any().item()) or ((it + 1) % 4 == 0)
        if corrections_enabled and level == 0 and mg.adaptive_correction:
            if (not calibration_done and
                    (it + 1) >= mg.correction_calibration):
                calibration_done = True
        if do_check:
            candidate_done = active & (r_norm <= tol_vec)
            if bool(candidate_done.any().item()):
                if level == 0 and mg.support_parity:
                    rel, _ = _full_relative_residual_batch_torch(ctx, x)
                    gate = candidate_done & (rel <= mg.tol)
                    done_idx = torch.arange(batch, device=device)[gate]
                    for value in done_idx.tolist():
                        stop_reasons[int(value)] = "full_residual"
                    active[done_idx] = False
                else:
                    done_idx = (torch.arange(batch, device=device)
                                [candidate_done])
                    for value in done_idx.tolist():
                        stop_reasons[int(value)] = "native_tolerance"
                    active[done_idx] = False
        if corrections_enabled and level == 0:
            due = (active & corr_enabled_col & calibration_done &
                   (since_correction >= mg.num_restart) &
                   (r_norm > 100.0 * tol_vec))
            if bool(due.any().item()):
                idx = torch.arange(batch, device=device)[due]
                b_sub = b[idx]
                x_sub = x[idx]
                r_sub = r[idx]
                cand_x, cand_r, accepted, _ = _coarse_correct_batch_torch(
                    ctx, level, b_sub, x_sub, r_sub)
                accepted_idx = idx[accepted]
                rejected_idx = idx[~accepted]
                if int(accepted_idx.numel()) > 0:
                    x[accepted_idx] = cand_x[accepted]
                    r[accepted_idx] = cand_r[accepted]
                    r_tilde[accepted_idx] = r[accepted_idx]
                    p[accepted_idx] = 0
                    v[accepted_idx] = 0
                    s[accepted_idx] = 0
                    t[accepted_idx] = 0
                    rho_prev[accepted_idx] = one[accepted_idx]
                    alpha[accepted_idx] = one[accepted_idx]
                    omega[accepted_idx] = one[accepted_idx]
                    vcycles[accepted_idx] += 1
                if int(rejected_idx.numel()) > 0:
                    corr_enabled_col[rejected_idx] = False
                    vcycles[rejected_idx] += 1
                since_correction[idx] = 0
                r_norm[idx] = _batch_norms(r[idx])
                active_m = _batch_mask(active, r)
        since_correction[active] += 1
    remaining = active & (iterations >= int(max_iter))
    for value in torch.arange(batch, device=device)[remaining].tolist():
        stop_reasons[int(value)] = "iteration_limit"
    return x, {
        "iterations": iterations, "vcycles": vcycles,
        "stop_reasons": stop_reasons, "breakdown_restarts": breakdowns}


def _cycle_batch_torch(ctx, level, b, x0):
    mg = ctx.mg
    if level == 0 and mg.outer_solver == "fgmres":
        return _cycle_batch_fgmres_torch(ctx, 0, b, mg.max_iter, x0)
    if level == 0 and mg.outer_solver == "ca-gcr":
        raise NotImplementedError(
            "Torch batched LegacyMG does not implement outer='ca-gcr'; "
            "fall back to per-source solves for this outer")
    if level == 0:
        b_norm = _batch_norms(b)
        tol_vec = mg.tol * torch.clamp(b_norm, min=1e-30)
        max_iter = int(mg.max_iter)
    else:
        b_norm = _batch_norms(b)
        tol_vec = mg.coarse_tol * torch.clamp(b_norm, min=1e-30)
        max_iter = int(mg.coarse_max_iter)
    return _cycle_batch_bicgstab_torch(ctx, level, b, tol_vec, max_iter, x0)


def solve_batch_tensors_torch(mg, b_batch, x0_batch=None):
    if b_batch.ndim != 7 or tuple(int(v) for v in b_batch.shape[1:3]) != (4, 3):
        raise ValueError(
            "Torch LegacyMG solve_batch expects [B,4,3,X,Y,Z,T], got "
            f"{tuple(b_batch.shape)}")
    batch = int(b_batch.shape[0])
    lat = tuple(int(v) for v in b_batch.shape[3:])
    if lat != tuple(int(v) for v in mg.lat_size):
        raise ValueError(
            f"batched source lattice {lat} != hierarchy lattice {mg.lat_size}")
    b_flat = b_batch.reshape(batch, 12, *lat)
    x0_flat = (x0_batch.reshape(batch, 12, *lat)
               if x0_batch is not None else None)
    if mg.support_parity:
        b_e, b_o = _split_parity_batch_torch(b_flat)
        b_rhs = mg.op_list[0].give_b_parity_batch(b_e=b_e, b_o=b_o)
        ctx = _LegacyBatchContext(mg, b_flat, b_e, b_o)
        x0_rhs = None
        if x0_flat is not None:
            _, x0_o = _split_parity_batch_torch(x0_flat)
            x0_rhs = x0_o
    else:
        b_rhs = b_flat
        ctx = _LegacyBatchContext(mg, b_flat, None, None)
        x0_rhs = x0_flat
    x_rhs, stats = _cycle_batch_torch(ctx, 0, b_rhs, x0_rhs)
    if mg.support_parity:
        x_e = mg.op_list[0].give_x_e_batch(b_e=b_e, x_o=x_rhs)
        x_flat = _merge_parity_batch_torch(x_e, x_rhs)
    else:
        x_flat = x_rhs
    x_batch = x_flat.reshape(batch, 4, 3, *lat)
    rel, absolute = _full_relative_residual_batch_torch(
        ctx, x_rhs, (b_e, b_o) if mg.support_parity else None)
    stats = dict(stats)
    stats["relative_residuals"] = [float(v) for v in rel.tolist()]
    stats["absolute_residuals"] = [float(v) for v in absolute.tolist()]
    stats["iterations_list"] = [int(v) for v in
                                stats["iterations"].tolist()]
    stats["vcycles_list"] = [int(v) for v in
                             stats.get("vcycles", torch.zeros_like(
                                 stats["iterations"])).tolist()]
    stats["stop_reasons_list"] = list(stats.get(
        "stop_reasons", ["iteration_limit"] * batch))
    return x_batch, stats


def solve_batch_sources_torch(mg, sources, outputs, *, source_indices,
                              batch_index, tolerance):
    from time import perf_counter
    count = len(sources)
    if len(outputs) != count or len(source_indices) != count:
        raise RuntimeError("solve_batch input/output/index length mismatch")
    if count == 0:
        return []
    b_batch = torch.stack(
        [source.reshape([4, 3, *mg.lat_size]) for source in sources], dim=0)
    started = perf_counter()
    x_batch, stats = solve_batch_tensors_torch(mg, b_batch)
    elapsed = perf_counter() - started
    per_source = elapsed / float(count)
    rel_values = stats["relative_residuals"]
    iterations = stats["iterations_list"]
    vcycles = stats["vcycles_list"]
    stop_reasons = stats["stop_reasons_list"]
    rows = []
    for offset in range(count):
        output = outputs[offset]
        expected = tuple(int(v) for v in output.shape)
        if expected != tuple(int(v) for v in sources[offset].shape):
            raise RuntimeError("solve_batch output shape mismatch")
        output.copy_(x_batch[offset].reshape(expected))
        relative = float(rel_values[offset])
        row = {
            "source_index": int(source_indices[offset]),
            "batch_index": int(batch_index),
            "seconds": float(per_source),
            "batch_seconds": float(elapsed),
            "iterations": int(iterations[offset]),
            "vcycles": int(vcycles[offset]),
            "relative_residual": relative,
            "full_relative_residual": relative,
            "independent_relative_residual": relative,
            "native_full_relative_residual": None,
            "native_relative_residual": None,
            "residual_source": "torch_batched_full_operator_residual",
            "preconditioner_gate_events": 0,
            "stop_reason": str(stop_reasons[offset]),
            "native_residual": None,
            "converged": bool(relative <= float(tolerance)),
            "fused_multi_rhs_kernel": True,
            "native_multi_rhs_kernel": False,
            "batch_kernel_granularity": "batched_torch_operator_krylov",
            "fused_rhs_width": int(count),
            "fused_rhs_total": int(count),
            "fused_multi_rhs_scope": (
                "torch_batched_operator_matvec_parity_batch_krylov_"
                "vector_ops;restrict_prolong_batched;mpi_halo_single_"
                "sendrecv_per_face"),
            "native_group_solver": "torch_LegacyMultigrid_batched",
        }
        rows.append(row)
    mg._cycle_stats = dict(stats)
    mg.convergence_history = []
    mg.last_solve_report = {
        "backend": "torch",
        "variant": "legacy_batched",
        "outer_solver": ("FGMRES(10)" if mg.outer_solver == "fgmres"
                         else "BiCGStab"),
        "iterations": max(iterations) if iterations else 0,
        "relative_residual": max(rel_values) if rel_values else 0.0,
        "fused_multi_rhs_kernel": True,
        "native_multi_rhs_kernel": False,
        "batch_kernel_granularity": "batched_torch_operator_krylov",
        "fused_multi_rhs_scope": (
            "torch_batched_operator_matvec_parity_batch_krylov_"
            "vector_ops;restrict_prolong_batched;mpi_halo_single_"
            "sendrecv_per_face"),
        "source_reports": rows,
    }
    return rows


# ---------------------------------------------------------------------------
# TileLang optional surface (B4): mirror upstream pyqcu.torch.tools._matul /
# _einsum behavior.  TileLang is optional; importing this module stays clean
# when it is absent and the program factories raise TileLangUnavailable on
# first use.  This backend is used on CPU/SWPyTorch where TileLang is absent,
# so matmul_gpu/matmul_cpu have the same fail-closed surface as upstream.
# ---------------------------------------------------------------------------
try:
    import tilelang as _tilelang_mod  # type: ignore
except Exception:
    _tilelang_mod = None


class TileLangUnavailable(RuntimeError):
    """Raised when a TileLang-only program factory is called without TileLang
    (same exception name and base class as upstream pyqcu._tilelang)."""


if _tilelang_mod is not None:
    try:
        import tilelang.language as _tilelang_language  # type: ignore
    except Exception:
        _tilelang_language = None
else:
    _tilelang_language = None


def _require_tilelang():
    if _tilelang_mod is None or _tilelang_language is None:
        raise TileLangUnavailable("TileLang is unavailable")
    return _tilelang_language


def _patch_tilelang_mma_legalize():
    """Port of upstream 0.1.7.post3 MMA legalize hotfix (applied only when
    TileLang is installed; idempotent)."""
    import importlib
    try:
        from tilelang.intrinsics import mfma_macro_generator as _mfma
        _src = getattr(_mfma.MatrixCoreIntrinEmitter,
                       "_legalize_to_buffer_region", None)
        if _src is None:
            return
        _fn = getattr(_src, "__func__", _src)
        for _mod_name in ("tilelang.intrinsics.mma_macro_generator",
                          "tilelang.intrinsics.wgemma_macro_generator",
                          "tilelang.intrinsics.wgmma_macro_generator",
                          "tilelang.intrinsics.tcgen05_macro_generator",
                          "tilelang.intrinsics.mma_sm70_macro_generator",
                          "tilelang.intrinsics.mfma_macro_generator"):
            try:
                _mod = importlib.import_module(_mod_name)
            except Exception:
                continue
            for _cls_name in ("TensorCoreIntrinEmitter", "MMAIntrinEmitter"):
                _cls = getattr(_mod, _cls_name, None)
                if (_cls is not None and
                        not hasattr(_cls, "_legalize_to_buffer_region")):
                    setattr(_cls, "_legalize_to_buffer_region",
                            staticmethod(_fn))
    except Exception:
        pass


if _tilelang_mod is not None:
    _patch_tilelang_mma_legalize()


def matmul_gpu(M, N, K, block_M=128, block_N=128, block_K=32,
               dtype=None, accum_dtype=None):
    """Upstream TileLang GPU matmul factory; raises TileLangUnavailable when
    TileLang is not installed (port of pyqcu.torch.tools.matmul_gpu)."""
    T = _require_tilelang()
    if dtype is None:
        dtype = T.float16
    if accum_dtype is None:
        accum_dtype = T.float32

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype),
             B: T.Tensor((N, K), dtype),
             C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M),
                      threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_N, block_K), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[bx * block_N, ko * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C[by * block_M, bx * block_N])
    return main


def matmul_cpu(M, N, K, block_M=32, block_N=32, block_K=32,
               dtype="float16", accum_dtype="float32"):
    """Upstream TileLang CPU matmul factory; raises TileLangUnavailable when
    TileLang is not installed (port of pyqcu.torch.tools.matmul_cpu)."""
    T = _require_tilelang()

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype),
             B: T.Tensor((N, K), dtype),
             C: T.Tensor((M, N), dtype)):
        for bx, by in T.grid(T.ceildiv(N, block_N), T.ceildiv(M, block_M)):
            acc = T.alloc_buffer((block_M, block_N), accum_dtype,
                                 scope="local")
            for i, j in T.grid(block_M, block_N):
                acc[i, j] = T.cast(0.0, accum_dtype)
            for ko in range(T.ceildiv(K, block_K)):
                k_start = ko * block_K
                k_end = T.min(k_start + block_K, K)
                for i in range(block_M):
                    row = by * block_M + i
                    for k in range(k_start, k_end):
                        val_a = T.cast(A[row, k], accum_dtype)
                        for j in range(block_N):
                            col = bx * block_N + j
                            acc[i, j] += val_a * T.cast(B[col, k],
                                                        accum_dtype)
            for i, j in T.grid(block_M, block_N):
                C[by * block_M + i, bx * block_N + j] = T.cast(
                    acc[i, j], dtype)
    return main


Eexyzt_exyzt2Exyzt = Eexyzt_exyzt2Exyzt_torch


# ---------------------------------------------------------------------------
# B3 distributed roll context (port of upstream pyqcu.torch.tools._mpi_roll)
# ---------------------------------------------------------------------------

from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from numbers import Integral
import os
from threading import local
from typing import Any, Iterator, Optional, Sequence, Tuple

import numpy as np

import torch as _torch


Shape4 = Tuple[int, int, int, int]
_SPACE_DIMS = 4
_LOW_FACE_TAG = 0x2100
_HIGH_FACE_TAG = 0x2200
_SINGLE_FACE_STAGING_ENV = "PYQCU_TORCH_HALO_SINGLE_FACE"
_STATE = local()


class _SerialCommunicator:
    """Minimal mpi4py-like communicator used when no MPI binding is needed."""

    @staticmethod
    def Get_size() -> int:
        return 1

    @staticmethod
    def Get_rank() -> int:
        return 0


@dataclass
class RollContext:
    """Thread-local geometry shared by all distributed roll calls."""

    comm: Any
    process_grid: Shape4
    rank_coordinate: Shape4
    local_extents: Optional[Shape4]
    size: int
    rank: int

    @property
    def distributed(self) -> bool:
        return self.size > 1 and any(value > 1 for value in self.process_grid)

    def global_shape(self, local_shape: Sequence[int]) -> Shape4:
        shape = _shape4(local_shape, "local_shape")
        return tuple(
            int(shape[axis]) * int(self.process_grid[axis])
            for axis in range(4)
        )  # type: ignore[return-value]

    def rank_origin(self, local_shape: Sequence[int]) -> Shape4:
        shape = _shape4(local_shape, "local_shape")
        return tuple(
            int(self.rank_coordinate[axis]) * int(shape[axis])
            for axis in range(4)
        )  # type: ignore[return-value]

    def local_coordinate(self, global_coordinate: Sequence[int],
                         local_shape: Sequence[int]) -> Optional[Shape4]:
        shape = _shape4(local_shape, "local_shape")
        coordinate = _coordinate4(global_coordinate, "global_coordinate")
        origin = self.rank_origin(shape)
        local = tuple(
            int(coordinate[axis]) - int(origin[axis]) for axis in range(4)
        )
        if any(local[axis] < 0 or local[axis] >= shape[axis]
               for axis in range(4)):
            return None
        return local  # type: ignore[return-value]


def _shape4(value: Sequence[int], name: str) -> Shape4:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} 必须包含四个正整数")
    try:
        result = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} 必须包含四个正整数") from exc
    if len(result) != 4:
        raise ValueError(f"{name} 必须包含四个正整数，得到 {result}")
    if any(item <= 0 for item in result):
        raise ValueError(f"{name} 的每一项必须为正数，得到 {result}")
    return result  # type: ignore[return-value]


def _coordinate4(value: Sequence[int], name: str) -> Shape4:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} 必须包含四个非负整数")
    try:
        result = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} 必须包含四个非负整数") from exc
    if len(result) != 4:
        raise ValueError(f"{name} 必须包含四个非负整数，得到 {result}")
    if any(item < 0 for item in result):
        raise ValueError(f"{name} 的每一项必须为非负数，得到 {result}")
    return result  # type: ignore[return-value]


def _rank_coordinate(rank: int, grid: Shape4) -> Shape4:
    remainder = int(rank)
    coordinate = []
    for axis in range(4):
        stride = prod(grid[axis + 1:])
        coordinate.append(remainder // stride)
        remainder %= stride
    return tuple(coordinate)  # type: ignore[return-value]


def _linear_rank(coordinate: Shape4, grid: Shape4) -> int:
    rank = 0
    for axis in range(4):
        value = int(coordinate[axis])
        if value < 0 or value >= grid[axis]:
            raise ValueError(
                f"rank_coordinate={coordinate} 超出 process_grid={grid}")
        rank = rank * grid[axis] + value
    return rank


def _context_stack() -> list[RollContext]:
    stack = getattr(_STATE, "stack", None)
    if stack is None:
        stack = []
        _STATE.stack = stack
    return stack


def current_context() -> Optional[RollContext]:
    """Return the innermost active context, or ``None``."""
    stack = _context_stack()
    return stack[-1] if stack else None


def activate(comm: Any = None, process_grid: Sequence[int] = (1, 1, 1, 1),
             local_extents: Optional[Sequence[int]] = None) -> RollContext:
    """Push a distributed roll context onto the current thread's stack."""
    communicator = _SerialCommunicator() if comm is None else comm
    if not hasattr(communicator, "Get_size"):
        raise TypeError("comm 必须提供 mpi4py 风格的 Get_size/Get_rank")
    if not hasattr(communicator, "Get_rank"):
        raise TypeError("comm 必须提供 mpi4py 风格的 Get_size/Get_rank")
    grid = _shape4(process_grid, "process_grid")
    size = int(communicator.Get_size())
    rank = int(communicator.Get_rank())
    if int(prod(grid)) != size:
        raise ValueError(
            f"process_grid={grid} 的乘积 {prod(grid)} != comm size {size}")
    if rank < 0 or rank >= size:
        raise ValueError(f"rank={rank} 超出 communicator size={size}")
    extents = (
        None if local_extents is None
        else _shape4(local_extents, "local_extents")
    )
    context = RollContext(
        comm=communicator,
        process_grid=grid,
        rank_coordinate=_rank_coordinate(rank, grid),
        local_extents=extents,
        size=size,
        rank=rank,
    )
    _context_stack().append(context)
    return context


def deactivate(context: Optional[RollContext] = None) -> None:
    """Pop the innermost context, optionally checking the exact token."""
    stack = _context_stack()
    if not stack:
        raise RuntimeError("没有活动的分布式 roll 上下文")
    if context is not None and stack[-1] is not context:
        raise RuntimeError("分布式 roll 上下文退出顺序不一致")
    stack.pop()


def set_local_extents(local_extents: Sequence[int]) -> None:
    """Update the active context for the current hierarchy level."""
    context = current_context()
    if context is None:
        raise RuntimeError("设置 local_extents 需要活动的分布式 roll 上下文")
    context.local_extents = _shape4(local_extents, "local_extents")


@contextmanager
def distributed_roll(
        comm: Any = None, process_grid: Sequence[int] = (1, 1, 1, 1),
        local_extents: Optional[Sequence[int]] = None
) -> Iterator[RollContext]:
    """Context-manager wrapper around :func:`activate`/:func:`deactivate`."""
    context = activate(comm, process_grid, local_extents)
    try:
        yield context
    finally:
        deactivate(context)


def global_shape(local_shape: Sequence[int]) -> Shape4:
    """Return the global shape for the active context, otherwise local shape."""
    shape = _shape4(local_shape, "local_shape")
    context = current_context()
    return shape if context is None else context.global_shape(shape)


def local_coordinate(global_coordinate: Sequence[int],
                     local_shape: Sequence[int]) -> Optional[Shape4]:
    """Map a global coordinate to the current rank, or return ``None``."""
    context = current_context()
    if context is None:
        coordinate = _coordinate4(global_coordinate, "global_coordinate")
        shape = _shape4(local_shape, "local_shape")
        if any(coordinate[axis] >= shape[axis] for axis in range(4)):
            return None
        return coordinate
    return context.local_coordinate(global_coordinate, local_shape)


def is_distributed() -> bool:
    context = current_context()
    return bool(context is not None and context.distributed)


def _face_tag(axis: int, face: str) -> int:
    if face == "low":
        return _LOW_FACE_TAG + int(axis)
    if face == "high":
        return _HIGH_FACE_TAG + int(axis)
    raise ValueError(f"未知 face={face!r}")


def face_tag(axis: int, face: str) -> int:
    """Return the stable tag used for one axis face exchange."""
    return _face_tag(axis, face)


def _neighbor_rank(context: RollContext, axis: int, delta: int) -> int:
    coordinate = list(context.rank_coordinate)
    coordinate[axis] = (
        int(coordinate[axis]) + int(delta)) % int(context.process_grid[axis])
    return _linear_rank(tuple(coordinate), context.process_grid)


def _face_slice(
        ndim: int, axis: int, index: int | slice) -> tuple[slice, ...]:
    dim = ndim - _SPACE_DIMS + int(axis)
    result = [slice(None)] * ndim
    result[dim] = index
    return tuple(result)


def _face_buffer(tensor: Any, axis: int, index: int) -> np.ndarray:
    value = tensor[_face_slice(tensor.ndim, axis, index)]
    value = value.detach()
    if hasattr(value, "resolve_conj"):
        value = value.resolve_conj()
    if hasattr(value, "resolve_neg"):
        value = value.resolve_neg()
    return np.ascontiguousarray(value.cpu().numpy())


def _tensor_from_buffer(buffer: np.ndarray, tensor: Any) -> Any:
    return _torch.as_tensor(
        buffer, dtype=tensor.dtype, device=tensor.device)


def _roll_axis_once(tensor: Any, axis: int, direction: int) -> Any:
    """Roll one position by ``direction`` on one distributed axis."""
    context = current_context()
    assert context is not None
    direction = 1 if direction >= 0 else -1
    local_extent = int(tensor.shape[tensor.ndim - _SPACE_DIMS + axis])
    if local_extent <= 0:
        raise ValueError("分布式 roll 的 local extent 必须为正数")
    result = tensor.clone()
    if direction > 0:
        if local_extent > 1:
            source = _face_slice(result.ndim, axis, slice(0, local_extent - 1))
            target = _face_slice(result.ndim, axis, slice(1, local_extent))
            result[target] = tensor[source]
    else:
        if local_extent > 1:
            source = _face_slice(result.ndim, axis, slice(1, local_extent))
            target = _face_slice(result.ndim, axis, slice(0, local_extent - 1))
            result[target] = tensor[source]
    previous = _neighbor_rank(context, axis, -1)
    following = _neighbor_rank(context, axis, +1)
    single_face = os.environ.get(
        _SINGLE_FACE_STAGING_ENV, "1").strip() != "0"

    if direction > 0:
        high = _face_buffer(tensor, axis, local_extent - 1)
        if not single_face:
            # Compatibility A/B path: retain the historical extra low-face
            # staging while still exchanging the same selected slab.
            _face_buffer(tensor, axis, 0)
        recv_low = np.empty_like(high)
        # Rank r sends its original high face to r+1 and receives r-1's
        # original high face into its low ghost.
        context.comm.Sendrecv(
            sendbuf=high,
            dest=following,
            sendtag=face_tag(axis, "high"),
            recvbuf=recv_low,
            source=previous,
            recvtag=face_tag(axis, "high"),
        )
        result[_face_slice(result.ndim, axis, 0)] = _tensor_from_buffer(
            recv_low, result)
    else:
        low = _face_buffer(tensor, axis, 0)
        if not single_face:
            # See compatibility note above; only the low face participates
            # when rolling toward the negative direction.
            _face_buffer(tensor, axis, local_extent - 1)
        recv_high = np.empty_like(low)
        # Rank r sends its original low face to r-1 and receives r+1's
        # original low face into its high ghost.
        context.comm.Sendrecv(
            sendbuf=low,
            dest=previous,
            sendtag=face_tag(axis, "low"),
            recvbuf=recv_high,
            source=following,
            recvtag=face_tag(axis, "low"),
        )
        result[
            _face_slice(result.ndim, axis, local_extent - 1)
        ] = _tensor_from_buffer(recv_high, result)
    return result


def roll(tensor: Any, shifts: int | Sequence[int],
         dims: int | Sequence[int]) -> Any:
    """Global periodic roll with ``torch.roll``-equivalent semantics.

    The final four axes are interpreted as ``x,y,z,t``.  Calls with no active
    context, with a single rank, or on an axis whose process-grid extent is
    one fall back exactly to :func:`pyqcu.cann.roll`.
    """
    if not hasattr(tensor, "ndim"):
        raise TypeError("roll 需要 torch-like tensor")
    shift_values = (shifts,) if isinstance(shifts, Integral) else tuple(shifts)
    dim_values = (dims,) if isinstance(dims, Integral) else tuple(dims)
    if len(shift_values) != len(dim_values):
        raise ValueError("shifts 与 dims 长度必须一致")
    if not shift_values:
        return tensor

    context = current_context()
    result = tensor
    for raw_dim, raw_shift in zip(dim_values, shift_values):
        ndim = int(result.ndim)
        dim = int(raw_dim)
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            raise IndexError(f"roll dim={raw_dim} 超出 ndim={ndim}")
        shift = int(raw_shift)
        axis = dim - (ndim - _SPACE_DIMS)
        if (context is None or not context.distributed or
                axis < 0 or axis >= _SPACE_DIMS or
                int(context.process_grid[axis]) == 1):
            result = _torch.roll(result, shifts=shift, dims=dim)
            continue

        local_extent = int(result.shape[dim])
        global_extent = local_extent * int(context.process_grid[axis])
        count = abs(shift) % global_extent
        direction = 1 if shift >= 0 else -1
        for _ in range(count):
            result = _roll_axis_once(result, axis, direction)
    return result


__all__ = [
    "RollContext",
    "activate",
    "current_context",
    "deactivate",
    "distributed_roll",
    "face_tag",
    "global_shape",
    "is_distributed",
    "local_coordinate",
    "roll",
    "set_local_extents",
]
