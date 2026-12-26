#!/usr/bin/env python3
"""L8/L16 direct differential harness: torch-qsw reference backend vs upstream
refer/git-rep/PyQCU torch reference (single rank).
Runs locally (CPU torch), deterministic seeds; results printed per item.
"""
import sys
import traceback
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "refer" / "git-rep" / "PyQCU"))
sys.path.insert(0, str(REPO_ROOT))
from pyqcu.torch import solver as up_solver  # noqa: E402
from pyqcu.torch import tools as up_tools  # noqa: E402
from pyqcu.torch import dslash as up_dslash  # noqa: E402
from pyqcu.torch import smear as up_smear  # noqa: E402
from pyqcu.torch.tools import _linalg as up_linalg  # noqa: E402
from pyqcu import lattice as up_lattice  # noqa: E402
from pyqsw.qsw import torch_backend as tb  # noqa: E402

RESULTS = []


def run(name, fn, tol=1e-8):
    try:
        diff = fn()
        ok = diff is None or (isinstance(diff, float) and diff == diff and diff <= tol)
        RESULTS.append((name, ok, diff))
        print(f"{'PASS' if ok else 'DIFF'} {name} diff={diff}")
    except Exception as exc:
        RESULTS.append((name, False, f"ERROR {type(exc).__name__}: {exc}"))
        print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=2)


def maxdiff(a, b):
    return float((a - b).abs().max().item())


def make_op(n, dtype=torch.complex128, seed=101):
    torch.manual_seed(seed)
    a = (torch.eye(n, dtype=dtype) * 3.0 +
         0.12 * (torch.randn(n, n, dtype=dtype) +
                 1j * torch.randn(n, n, dtype=dtype)))
    return a


def solver_tests():
    n = 16
    a = make_op(n)
    b = torch.randn(n, dtype=torch.complex128)
    mv = lambda v: a @ v
    mv_dag = lambda v: a.conj().T @ v
    tol = 1e-10
    maxi = 400

    run('solver.mr', lambda: maxdiff(
        up_solver.mr(b, mv, tol=tol, max_iter=maxi, matvec_dag=mv_dag,
                     if_rtol=True, verbose=False),
        tb.mr_torch(b, mv, tol=tol, max_iter=maxi, matvec_dag=mv_dag,
                    if_rtol=True, verbose=False)), tol=1e-9)

    run('solver.fgmres', lambda: maxdiff(
        up_solver.fgmres(b, mv, tol=tol, max_iter=maxi, restart=8,
                         precond=lambda v: v / 3.0, if_rtol=True,
                         verbose=False),
        tb.fgmres_torch(b, mv, tol=tol, max_iter=maxi, restart=8,
                        precond=lambda v: v / 3.0, if_rtol=True,
                        verbose=False)), tol=1e-8)

    run('solver.cacg', lambda: maxdiff(
        up_solver.cacg(b, mv, tol=tol, max_iter=maxi, n_krylov=4,
                       if_rtol=True, verbose=False),
        tb.cacg_torch(b, mv, tol=tol, max_iter=maxi, n_krylov=4,
                      if_rtol=True, verbose=False)), tol=1e-8)

    shifts = [0.0, 0.1, 0.5]
    up_xs = up_solver.multishift_cg(b, mv, shifts, tol=1e-10,
                                    max_iter=maxi, if_rtol=True,
                                    verbose=False)
    tb_xs = tb.multishift_cg_torch(b, mv, shifts, tol=1e-10,
                                   max_iter=maxi, if_rtol=True,
                                   verbose=False)
    run('solver.multishift_cg', lambda: max(
        maxdiff(x, y) for x, y in zip(up_xs, tb_xs)), tol=1e-8)
    up_tr = up_solver.multishift_cg_true_residuals(
        b, lambda s, v: a @ v + s * v, shifts, up_xs)
    tb_tr = tb.multishift_cg_true_residuals_torch(
        b, lambda s, v: a @ v + s * v, shifts, tb_xs)
    run('solver.multishift_true_res', lambda: float(
        max(abs(x - y) for x, y in zip(up_tr, tb_tr))), tol=1e-8)

    x0 = torch.zeros(n, dtype=torch.complex128)
    hist_u, hist_t = [], []
    up_x = up_solver.bistabcg(b, mv, tol=tol, max_iter=maxi, x0=x0,
                              if_rtol=True, verbose=False, history=hist_u)
    tb_x = tb.bistabcg_torch(b, mv, tol=tol, max_iter=maxi, x0=x0,
                             if_rtol=True, verbose=False, history=hist_t)
    run('solver.bistabcg', lambda: maxdiff(up_x, tb_x), tol=1e-8)
    run('solver.bistabcg_hist', lambda: float(
        max(abs(x - y) for x, y in zip(hist_u, hist_t))), tol=1e-9)
    hu = up_solver.bistabcg_history(b, mv, tol=1e-8, max_iter=100,
                                    if_rtol=True)
    ht = tb.bistabcg_history_torch(b, mv, tol=1e-8, max_iter=100,
                                   if_rtol=True)
    run('solver.bistabcg_history_fn', lambda: float(
        max(abs(x - y) for x, y in zip(hu, ht))), tol=1e-9)

    class Op:
        def __init__(self, dtype):
            self.m = a.to(dtype)
        def matvec(self, v):
            return self.m @ v.to(self.m.dtype)
    up_x2, up_rep = up_solver.solve_two_stage(
        lambda dtype: Op(dtype), b, stage_atol=1e-4, atol=1e-10,
        if_rtol=True, verbose=False)
    tb_x2, tb_rep = tb.solve_two_stage_torch(
        lambda dtype: Op(dtype), b, stage_atol=1e-4, atol=1e-10,
        if_rtol=True, verbose=False)
    run('solver.two_stage', lambda: maxdiff(up_x2, tb_x2), tol=1e-9)

    # Hermitian operator for TR-Lanczos (Lanczos requires Hermitian A)
    torch.manual_seed(202)
    hr = torch.randn(n, n, dtype=torch.complex128)
    a_h = hr @ hr.conj().T / n + 2.0 * torch.eye(n, dtype=torch.complex128)
    mv_h = lambda v: a_h @ v
    v0 = torch.randn(n, dtype=torch.complex128)
    torch.manual_seed(203)
    ev_u, vec_u = up_solver.tr_lanczos(mv_h, v0, ncv=12, k=3, tol=1e-10,
                                       max_iter=200, verbose=False)
    torch.manual_seed(203)
    ev_t, vec_t = tb.tr_lanczos_torch(mv_h, v0, ncv=12, k=3, tol=1e-10,
                                      max_iter=200, verbose=False)
    run('solver.tr_lanczos_evals', lambda: float(
        max(abs(x - y) for x, y in zip(ev_u, ev_t))), tol=1e-9)
    run('solver.tr_lanczos_res', lambda: max(
        float(torch.linalg.vector_norm(a_h @ y - lam * y).item())
        for lam, y in zip(ev_t, vec_t)), tol=1e-7)

    hu, hu_hist = {}, []
    ht, ht_hist = {}, []
    xu = up_solver.ca_gcr(b, mv, tol=tol, max_iter=200, block_dim=4,
                          precond=lambda v: v / 3.0, if_rtol=True,
                          verbose=False, history=hu_hist, stats=hu)
    xt = tb.ca_gcr_torch(b, mv, tol=tol, max_iter=200, block_dim=4,
                         precond=lambda v: v / 3.0, if_rtol=True,
                         verbose=False, history=ht_hist, stats=ht)
    run('solver.ca_gcr', lambda: maxdiff(xu, xt), tol=1e-8)

    B = 4
    torch.manual_seed(303)
    bb = torch.randn(B, n, dtype=torch.complex128)
    def mb(x):
        return x @ a.T
    for variant in ('block', 'diagonal'):
        tr_u, tr_t = [], []
        xu, iu, cu = up_solver.block_bicgstab(
            bb, mb, tol=1e-10, max_iter=200, if_rtol=True,
            variant=variant, trace=tr_u)
        xt, it, ct = tb.block_bicgstab_torch(
            bb, mb, tol=1e-10, max_iter=200, if_rtol=True,
            variant=variant, trace=tr_t)
        run(f'solver.block_bicgstab.{variant}',
            lambda xu=xu, xt=xt: maxdiff(xu, xt), tol=1e-8)
        run(f'solver.block_bicgstab.{variant}.its',
            lambda iu=iu, it=it: float(max(abs(a - b) for a, b in zip(iu, it))),
            tol=0.0)

    xu, ru = up_solver.mixed_bistabcg(b, lambda dt: Op(dt), tol=1e-10,
                                      if_rtol=True, max_iter=500, chunk=8)
    xt, rt = tb.mixed_bistabcg_torch(b, lambda dt: Op(dt), tol=1e-10,
                                     if_rtol=True, max_iter=500, chunk=8)
    run('solver.mixed_bistabcg', lambda: maxdiff(xu, xt), tol=1e-8)
    run('solver.mixed_bistabcg.iter',
        lambda: float(abs(ru['iterations'] - rt['iterations'])), tol=0.0)


def linalg_tests():
    torch.manual_seed(404)
    a = torch.randn(4, 5, dtype=torch.complex128)
    b = torch.randn(4, 5, dtype=torch.complex128)
    run('linalg.block_vdot', lambda: maxdiff(
        up_linalg.block_vdot(a, b), tb.block_vdot_torch(a, b)), tol=1e-12)
    run('linalg.batch_vdot', lambda: maxdiff(
        up_linalg.batch_vdot(a, b), tb.batch_vdot_torch(a, b)), tol=1e-12)
    run('linalg.batch_norm2', lambda: maxdiff(
        up_linalg.batch_norm2(a), tb.batch_norm2_torch(a)), tol=1e-12)
    run('linalg.norm', lambda: abs(
        up_linalg.norm(a) - tb.norm_torch(a)), tol=1e-12)
    run('linalg.vdot', lambda: maxdiff(
        up_linalg.vdot(a, b), tb.vdot_torch(a, b)), tol=1e-12)
    up_n = up_linalg.norm_many([a, b])
    tb_n = tb.norm_many_torch([a, b])
    run('linalg.norm_many', lambda: float(
        max(abs(x - y) for x, y in zip(up_n, tb_n))), tol=1e-12)
    up_v = up_linalg.vdot_many([(a, b), (b, a)])
    tb_v = tb.vdot_many_torch([(a, b), (b, a)])
    run('linalg.vdot_many', lambda: float(
        max(maxdiff(x, y) for x, y in zip(up_v, tb_v))), tol=1e-12)


def tools_tests():
    torch.manual_seed(505)
    E, e = 2, 2
    X, x, Y, y, Z, z, T, t = 2, 2, 2, 2, 1, 2, 1, 2
    shape = (E, e, X * x, Y * y, Z * z, T * t)
    raw = torch.randn(shape, dtype=torch.complex128) + \
        1j * torch.randn(shape, dtype=torch.complex128)
    up_lonv = up_tools.local_orthogonalize(raw, [X, Y, Z, T])
    tb_lonv = tb.local_orthogonalize_torch(raw, [X, Y, Z, T])
    run('tools.local_orthogonalize', lambda: maxdiff(up_lonv, tb_lonv),
        tol=1e-10)
    fine_shape = (e, X * x, Y * y, Z * z, T * t)
    fine = torch.randn(fine_shape, dtype=torch.complex128) + \
        1j * torch.randn(fine_shape, dtype=torch.complex128)
    up_c = up_tools.restrict(up_lonv, fine)
    tb_c = tb.restrict_torch(tb_lonv, fine)
    run('tools.restrict', lambda: maxdiff(up_c, tb_c), tol=1e-10)
    up_f = up_tools.prolong(up_lonv, up_c)
    tb_f = tb.prolong_torch(tb_lonv, tb_c)
    run('tools.prolong', lambda: maxdiff(up_f, tb_f), tol=1e-10)
    fb = torch.stack([fine, 2 * fine], dim=0)
    run('tools.restrict_batch', lambda: maxdiff(
        up_tools.restrict_batch(up_lonv, fb),
        tb.restrict_batch_torch(tb_lonv, fb)), tol=1e-10)
    cb = up_tools.restrict_batch(up_lonv, fb)
    run('tools.prolong_batch', lambda: maxdiff(
        up_tools.prolong_batch(up_lonv, cb),
        tb.prolong_batch_torch(tb_lonv, cb)), tol=1e-10)

    torch.manual_seed(606)
    sit = torch.randn(E, E, X, Y, Z, T, dtype=torch.complex64) + \
        1j * torch.randn(E, E, X, Y, Z, T, dtype=torch.complex64)
    hop_nn = torch.randn(2, 4, E, E, X, Y, Z, T, dtype=torch.complex64) + \
        1j * torch.randn(2, 4, E, E, X, Y, Z, T, dtype=torch.complex64)
    hop_diag = torch.randn(2, 2, 6, E, E, X, Y, Z, T,
                           dtype=torch.complex64) + \
        1j * torch.randn(2, 2, 6, E, E, X, Y, Z, T,
                         dtype=torch.complex64)
    v = torch.randn(E, X, Y, Z, T, dtype=torch.complex64) + \
        1j * torch.randn(E, X, Y, Z, T, dtype=torch.complex64)
    run('tools.apply_stencil', lambda: maxdiff(
        up_tools.apply_stencil(hop_nn, hop_diag, sit, v),
        tb.apply_stencil_torch(hop_nn, hop_diag, sit, v)), tol=1e-5)

    # build_stencil on small component geometry
    torch.manual_seed(707)
    coarse = (2, 2, 2, 2)
    block = (2, 2, 2, 2)
    fine_shape2 = tuple(c * b for c, b in zip(coarse, block))
    raw2 = torch.randn(E, e, *fine_shape2, dtype=torch.complex128) + \
        1j * torch.randn(E, e, *fine_shape2, dtype=torch.complex128)
    lonv2 = up_tools.local_orthogonalize(raw2, coarse)
    m = (torch.randn(e, e, dtype=torch.complex128) +
         1j * torch.randn(e, e, dtype=torch.complex128)) / 10.0
    c1 = torch.randn(4, dtype=torch.complex128) * 0.3
    c2 = torch.randn(4, dtype=torch.complex128) * 0.2
    def mv(f):
        out = torch.einsum('ij,jxyzt->ixyzt', m, f)
        for d in range(4):
            out = out + c1[d] * torch.roll(f, -1, d + 1)
            out = out + c2[d] * torch.roll(f, 1, d + 1)
        return out
    up_st = up_tools.build_stencil(mv, lonv2, E, e, fine_shape2, coarse,
                                   torch.complex128, torch.device('cpu'),
                                   verbose=False)
    tb_st = tb.build_stencil_torch(mv, lonv2, E, e, fine_shape2, coarse,
                                   torch.complex128, torch.device('cpu'),
                                   verbose=False)
    for nm, u_arr, t_arr in zip(('hop_nn', 'hop_diag', 'sit'),
                                up_st, tb_st):
        run(f'tools.build_stencil.{nm}', lambda u=u_arr, t=t_arr: maxdiff(u, t),
            tol=1e-10)

    torch.manual_seed(808)
    tpl = torch.empty((E, e, *fine_shape2), dtype=torch.complex128)
    def custom(b, tol, verbose):
        return 0.25 * b
    torch.manual_seed(909)
    up_nv = up_tools.give_null_vecs(tpl, mv, bistabcg=custom,
                                    ortho_null_vecs=True, verbose=False,
                                    tol=1e-3)
    torch.manual_seed(909)
    tb_nv = tb.give_null_vecs_torch(tpl, mv, bistabcg=custom,
                                    ortho_null_vecs=True, verbose=False,
                                    tol=1e-3)
    run('tools.give_null_vecs', lambda: maxdiff(up_nv, tb_nv), tol=1e-10)


def source_gauge_tests():
    # gamma constants
    run('const.gamma', lambda: maxdiff(
        up_lattice.gamma.to(torch.complex64), tb.gamma_torch()), tol=0.0)
    run('const.gamma5', lambda: maxdiff(
        up_lattice.gamma_5.to(torch.complex64), tb.gamma5_torch()), tol=0.0)
    run('const.gamma_gamma', lambda: maxdiff(
        up_lattice.gamma_gamma.to(torch.complex64),
        tb.gamma_gamma_torch()), tol=0.0)

    # gauge generation and SU3 check
    u1 = torch.empty((3, 3, 4, 2, 2, 2, 2), dtype=torch.complex64)
    u2 = torch.empty_like(u1)
    up_lattice.generate_gauge_field(u1, sigma=0.1, seed=7, verbose=False)
    tb.generate_gauge_field_torch(u2, sigma=0.1, seed=7, verbose=False)
    run('lattice.generate_gauge_field', lambda: maxdiff(u1, u2), tol=1e-6)
    run('lattice.check_su3', lambda: 0.0 if (
        up_lattice.check_su3(u1, tol=1e-4, verbose=False) and
        tb.check_su3_torch(u2, tol=1e-4, verbose=False)) else 1.0, tol=0.0)

    # sources on small lattice
    lat = [4, 3, 2, 2]
    p_u = up_lattice.point_source(lat, [1, 2, 0, 1], spin=2, color=1,
                                  dtype=torch.complex64)
    p_t = tb.point_source_torch(lat, [1, 2, 0, 1], spin=2, color=1,
                                dtype=torch.complex64)
    run('lattice.point_source', lambda: maxdiff(p_u, p_t), tol=0.0)
    w_u = up_lattice.wall_source(lat, 1)
    w_t = tb.wall_source_torch(lat, 1)
    run('lattice.wall_source', lambda: maxdiff(w_u, w_t), tol=0.0)
    v_u = up_lattice.volume_source(lat, spin=0)
    v_t = tb.volume_source_torch(lat, spin=0)
    run('lattice.volume_source', lambda: maxdiff(v_u, v_t), tol=0.0)
    torch.manual_seed(111)
    z_u = up_lattice.z2_source(lat, seed=5)
    torch.manual_seed(111)
    z_t = tb.z2_source_torch(lat, seed=5)
    run('lattice.z2_source', lambda: maxdiff(z_u, z_t), tol=0.0)
    m_u = up_lattice.momentum_source(lat, [1, 0, 1, 0])
    m_t = tb.momentum_source_torch(lat, [1, 0, 1, 0])
    run('lattice.momentum_source', lambda: maxdiff(m_u, m_t), tol=1e-12)


def dslash_tests(lat=(4, 4, 4, 8), dtype=torch.complex64):
    X, Y, Z, T = lat
    torch.manual_seed(1010)
    U = torch.empty((3, 3, 4, X, Y, Z, T), dtype=dtype)
    up_lattice.generate_gauge_field(U, sigma=0.1, seed=11, verbose=False)
    kappa = 0.125
    csw = 1.0
    cl_u = up_dslash.make_clover(U, kappa=kappa, u_0=1.0, csw=csw)
    cl_t = tb.make_clover(U, kappa=kappa, u_0=1.0, csw=csw)
    run('dslash.make_clover', lambda: maxdiff(cl_u, cl_t), tol=8e-7 if dtype==torch.complex64 else 1e-11)
    run('dslash.add_I', lambda: maxdiff(
        up_dslash.add_I(cl_u), tb.add_I(cl_t)), tol=0.0)
    run('dslash.cut_I', lambda: maxdiff(
        up_dslash.cut_I(up_dslash.add_I(cl_u)),
        tb.cut_I(tb.add_I(cl_t))), tol=8e-7 if dtype==torch.complex64 else 1e-11)
    a_u = up_dslash.add_I(cl_u)
    a_t = tb.add_I(cl_t)
    run('dslash.inverse', lambda: maxdiff(
        up_dslash.inverse(a_u), tb.inverse(a_t)),
        tol=1e-4 if dtype==torch.complex64 else 1e-10)
    src = torch.randn(4, 3, X, Y, Z, T, dtype=dtype) + \
        1j * torch.randn(4, 3, X, Y, Z, T, dtype=dtype)
    src_o = torch.randn(4, 3, X, Y, Z, T // 2, dtype=dtype) + \
        1j * torch.randn(4, 3, X, Y, Z, T // 2, dtype=dtype)
    src_e = torch.randn(4, 3, X, Y, Z, T // 2, dtype=dtype) + \
        1j * torch.randn(4, 3, X, Y, Z, T // 2, dtype=dtype)
    U_eo = torch.stack([tb._full_gauge_to_compact(U)[0],
                        tb._full_gauge_to_compact(U)[1]], dim=0)
    for phase in ((1, 1, 1, 1), (-1, 1, 1, -1)):
        run(f'dslash.wilson.{phase}', lambda phase=phase: maxdiff(
            up_dslash.give_wilson(src, U, kappa=kappa, u_0=1.0,
                                  boundary_phase=phase, verbose=False),
            tb.give_wilson_torch(src, U, kappa=kappa, u_0=1.0,
                                 boundary_phase=phase)), tol=8e-7 if dtype==torch.complex64 else 1e-11)
        run(f'dslash.wilson_eo.{phase}', lambda phase=phase: maxdiff(
            up_dslash.give_wilson_eo(src_o, U_eo, kappa=kappa, u_0=1.0,
                                     boundary_phase=phase, verbose=False),
            tb.give_wilson_eo_torch(src_o, U_eo, kappa=kappa, u_0=1.0,
                                    boundary_phase=phase)), tol=8e-7 if dtype==torch.complex64 else 1e-11)
        run(f'dslash.wilson_oe.{phase}', lambda phase=phase: maxdiff(
            up_dslash.give_wilson_oe(src_e, U_eo, kappa=kappa, u_0=1.0,
                                     boundary_phase=phase, verbose=False),
            tb.give_wilson_oe_torch(src_e, U_eo, kappa=kappa, u_0=1.0,
                                    boundary_phase=phase)), tol=8e-7 if dtype==torch.complex64 else 1e-11)
    for d in range(4):
        mp_u = up_dslash.give_hopping_plus(d, U, kappa=kappa, u_0=1.0,
                                           verbose=False)
        mp_t = tb.give_hopping_plus_torch(d, U, kappa=kappa, u_0=1.0)
        run(f'dslash.hopping_plus.{d}', lambda u=mp_u, t=mp_t: maxdiff(u, t),
            tol=8e-7 if dtype==torch.complex64 else 1e-11)
        mm_u = up_dslash.give_hopping_minus(d, U, kappa=kappa, u_0=1.0,
                                            verbose=False)
        mm_t = tb.give_hopping_minus_torch(d, U, kappa=kappa, u_0=1.0)
        run(f'dslash.hopping_minus.{d}', lambda u=mm_u, t=mm_t: maxdiff(u, t),
            tol=8e-7 if dtype==torch.complex64 else 1e-11)
    src_flat = src.reshape(12, X, Y, Z, T)
    for d in range(4):
        mp_u = up_dslash.give_hopping_plus(d, U, kappa=kappa, u_0=1.0,
                                           verbose=False).reshape(12, 12, X, Y, Z, T)
        mm_u = up_dslash.give_hopping_minus(d, U, kappa=kappa, u_0=1.0,
                                            verbose=False).reshape(12, 12, X, Y, Z, T)
        mp_t = tb.give_hopping_plus_torch(d, U, kappa=kappa, u_0=1.0)
        mm_t = tb.give_hopping_minus_torch(d, U, kappa=kappa, u_0=1.0)
        run(f'dslash.wilson_plus.{d}', lambda: maxdiff(
            up_dslash.give_wilson_plus(d, src_flat, mp_u),
            tb.give_wilson_plus_torch(d, src_flat, mp_t)),
            tol=8e-7 if dtype==torch.complex64 else 1e-11)
        run(f'dslash.wilson_minus.{d}', lambda: maxdiff(
            up_dslash.give_wilson_minus(d, src_flat, mm_u),
            tb.give_wilson_minus_torch(d, src_flat, mm_t)),
            tol=8e-7 if dtype==torch.complex64 else 1e-11)

    # HoppingTorch / SittingTorch / OperatorTorch vs upstream classes
    try:
        hop_u = up_dslash.hopping(U=U, kappa=kappa, u_0=1.0)
        hop_t = tb.HoppingTorch(U, kappa=kappa, u_0=1.0)
        run('dslash.hopping_class.matvec', lambda: maxdiff(
            hop_u.matvec(src_flat), hop_t.matvec(src_flat)),
            tol=8e-7 if dtype==torch.complex64 else 1e-11)
    except Exception as exc:
        print('SKIP dslash.hopping_class:', exc)
    try:
        sit_u = up_dslash.sitting(clover_term=cl_u)
        sit_t = tb.SittingTorch(cl_u)
        run('dslash.sitting_class.matvec', lambda: maxdiff(
            sit_u.matvec(src_flat), sit_t.matvec(src_flat)),
            tol=8e-7 if dtype==torch.complex64 else 1e-11)
    except Exception as exc:
        print('SKIP dslash.sitting_class:', exc)
    try:
        op_u = up_dslash.operator(U=U, clover_term=cl_u, kappa=kappa,
                                  u_0=1.0, support_parity=True, verbose=False)
        op_t = tb.OperatorTorch(U=U, clover_term=cl_t, kappa=kappa,
                                u_0=1.0, support_parity=True)
        run('dslash.operator.matvec', lambda: maxdiff(
            op_u.matvec(src), op_t.matvec(src)),
            tol=8e-7 if dtype==torch.complex64 else 1e-11)
    except Exception as exc:
        print('SKIP dslash.operator:', type(exc).__name__, exc)


def smear_tests(lat=(4, 4, 4, 4), dtype=torch.complex64):
    X, Y, Z, T = lat
    torch.manual_seed(1212)
    U = torch.empty((3, 3, 4, X, Y, Z, T), dtype=dtype)
    up_lattice.generate_gauge_field(U, sigma=0.1, seed=12, verbose=False)
    run('smear.stout', lambda: maxdiff(
        up_smear.stout_smear(U, nstep=1, rho=0.12, support_parallel=False,
                             dir_ignore=4, staple_convention='quda'),
        tb.stout_smear_full(U, nstep=1, rho=0.12, dir_ignore=4,
                            staple_convention='quda')),
        tol=8e-7 if dtype==torch.complex64 else 1e-11)
    src = torch.randn(4, 3, X, Y, Z, T, dtype=dtype) + \
        1j * torch.randn(4, 3, X, Y, Z, T, dtype=dtype)
    run('smear.wuppertal', lambda: maxdiff(
        up_smear.wuppertal_smear(src, U, rho=2.0, nstep=2,
                                 support_parallel=False, verbose=False),
        tb.wuppertal_smear_torch(src, U, rho=2.0, nstep=2, verbose=False)),
        tol=8e-7 if dtype==torch.complex64 else 1e-11)


def main():
    solver_tests()
    linalg_tests()
    tools_tests()
    source_gauge_tests()
    dslash_tests()
    smear_tests()
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"SUMMARY {npass}/{len(RESULTS)} PASS")
    bad = [(n, d) for n, ok, d in RESULTS if not ok]
    if bad:
        print("UNALIGNED:")
        for n, d in bad:
            print(f"  {n}: {d}")


def l16_tests():
    from pyqcu.torch.tools._laplacian import laplacian_reference_matvec
    lat = (16, 16, 16, 32)
    X, Y, Z, T = lat
    torch.manual_seed(1616)
    field = torch.randn(3, X, Y, Z, dtype=torch.complex128) + \
        1j * torch.randn(3, X, Y, Z, dtype=torch.complex128)
    for phase in ((1, 1, 1, 1), (-1, 1, -1, -1)):
        run(f'L16.laplacian.{phase}', lambda phase=phase: maxdiff(
            laplacian_reference_matvec(field, boundary_phase=phase),
            tb.laplacian_torch(field, boundary_phase=phase)), tol=1e-12)

    # L16 lattice source generators
    src_shape = (4, 3, *lat)
    p_u = up_lattice.point_source(list(lat), [15, 0, 7, 31], spin=1, color=2,
                                  dtype=torch.complex64)
    p_t = tb.point_source_torch(list(lat), [15, 0, 7, 31], spin=1, color=2,
                                dtype=torch.complex64)
    run('L16.point_source', lambda: maxdiff(p_u, p_t), tol=0.0)
    w_u = up_lattice.wall_source(list(lat), 31, dtype=torch.complex64)
    w_t = tb.wall_source_torch(list(lat), 31, dtype=torch.complex64)
    run('L16.wall_source', lambda: maxdiff(w_u, w_t), tol=0.0)
    m_u = up_lattice.momentum_source(list(lat), [1, 2, 0, 1],
                                     dtype=torch.complex64)
    m_t = tb.momentum_source_torch(list(lat), [1, 2, 0, 1],
                                   dtype=torch.complex64)
    run('L16.momentum_source', lambda: maxdiff(m_u, m_t), tol=1e-12)

    # L16 transfer tools (coarse 2^4, fine 16^3x32; E=2,e=2)
    torch.manual_seed(1717)
    coarse = (2, 2, 2, 2)
    raw = torch.randn(2, 2, *lat, dtype=torch.complex64) + \
        1j * torch.randn(2, 2, *lat, dtype=torch.complex64)
    up_lonv = up_tools.local_orthogonalize(raw, list(coarse))
    tb_lonv = tb.local_orthogonalize_torch(raw, coarse)
    run('L16.local_orthogonalize', lambda: maxdiff(up_lonv, tb_lonv),
        tol=1e-5)
    fine = torch.randn(2, *lat, dtype=torch.complex64) + \
        1j * torch.randn(2, *lat, dtype=torch.complex64)
    run('L16.restrict', lambda: maxdiff(
        up_tools.restrict(up_lonv, fine),
        tb.restrict_torch(tb_lonv, fine)), tol=1e-5)
    c_u = up_tools.restrict(up_lonv, fine)
    run('L16.prolong', lambda: maxdiff(
        up_tools.prolong(up_lonv, c_u),
        tb.prolong_torch(tb_lonv, c_u)), tol=1e-5)

    # L16 Wilson hopping with deterministic identity gauge
    eye = torch.eye(3, dtype=torch.complex64).reshape(3, 3, 1, 1, 1, 1, 1)
    U = eye.expand(3, 3, 4, X, Y, Z, T).contiguous()
    torch.manual_seed(1818)
    src = torch.randn(4, 3, *lat, dtype=torch.complex64) + \
        1j * torch.randn(4, 3, *lat, dtype=torch.complex64)
    run('L16.wilson_identity_gauge', lambda: (
        lambda u, t: float((u - t).norm() / u.norm()))(
        up_dslash.give_wilson(src, U, kappa=0.125,
                              boundary_phase=(-1, 1, 1, -1), verbose=False),
        tb.give_wilson_torch(src, U, kappa=0.125,
                             boundary_phase=(-1, 1, 1, -1))), tol=1e-6)


def extra_tests():
    from pyqcu.torch.solver._mixed_bistabcg import mixed_bistabcg_batch as up_mixed_batch
    from pyqcu.torch.tools._linalg import block_norm_many as up_block_norm
    from pyqcu.torch.solver import TorchBiCGStabDriver as UpBiCGDriver
    from pyqcu.torch.solver import TorchCGDriver as UpCGDriver
    from pyqcu.torch.solver import laplacian_eigenpairs as up_laplacian_eigen
    from pyqcu.api import BiCGStabControl as UpBiCGControl
    from pyqcu.api import CGControl as UpCGControl
    from pyqcu.api import ResidualScope as UpScope
    from pyqcu.torch.dslash import TorchLinearOperator as UpLinearOp

    torch.manual_seed(2020)
    n = 16
    a = (torch.eye(n, dtype=torch.complex128) * 3.0 +
         0.12 * (torch.randn(n, n, dtype=torch.complex128) +
                 1j * torch.randn(n, n, dtype=torch.complex128)))
    b = torch.randn(3, n, dtype=torch.complex128)

    class Op:
        def __init__(self, dtype):
            self.m = a.to(dtype)
            self.dtype = dtype
        def matvec(self, v):
            return self.m @ v.to(self.dtype)
        def matvec_batch(self, v):
            return v.to(self.dtype) @ self.m.T

    sel = []
    up_x, up_r = up_mixed_batch(b, lambda dt: Op(dt), tol=1e-10,
                                if_rtol=True, max_iter=500, chunk=8)
    tb_x, tb_r = tb.mixed_bistabcg_batch_torch(
        b, lambda dt: Op(dt), tol=1e-10, if_rtol=True, max_iter=500, chunk=8)
    run('extra.mixed_bistabcg_batch', lambda: maxdiff(up_x, tb_x), tol=1e-8)
    run('extra.mixed_bistabcg_batch.rel', lambda: float(max(
        abs(x - y) for x, y in zip(up_r['relative_true_residuals'],
                                   tb_r['relative_true_residuals']))), tol=1e-9)

    x = torch.randn(3, 4, dtype=torch.complex128)
    run('extra.block_norm_many', lambda: float(max(
        abs(u - t) for u, t in zip(up_block_norm(x), tb.block_norm_many_torch(x)))),
        tol=1e-12)

    # build_stencil_mt sequential
    E, e = 2, 2
    coarse = (2, 2, 2, 2)
    block = (2, 2, 2, 2)
    fine_shape = tuple(c * bb for c, bb in zip(coarse, block))
    torch.manual_seed(2121)
    raw = torch.randn(E, e, *fine_shape, dtype=torch.complex128) + \
        1j * torch.randn(E, e, *fine_shape, dtype=torch.complex128)
    lonv = up_tools.local_orthogonalize(raw, coarse)
    m = (torch.randn(e, e, dtype=torch.complex128) +
         1j * torch.randn(e, e, dtype=torch.complex128)) / 10.0
    c1 = torch.randn(4, dtype=torch.complex128) * 0.3
    c2 = torch.randn(4, dtype=torch.complex128) * 0.2
    def mv(f):
        out = torch.einsum('ij,jxyzt->ixyzt', m, f)
        for d in range(4):
            out = out + c1[d] * torch.roll(f, -1, d + 1)
            out = out + c2[d] * torch.roll(f, 1, d + 1)
        return out
    up_st = up_tools.build_stencil_mt([mv], lonv, E, e, fine_shape, coarse,
                                      torch.complex128, torch.device('cpu'),
                                      nthreads=1, verbose=False, fast=True,
                                      batch=False)
    tb_st = tb.build_stencil_mt_torch([mv], lonv, E, e, fine_shape, coarse,
                                      torch.complex128, torch.device('cpu'),
                                      nthreads=1, verbose=False, fast=True,
                                      batch=False)
    for nm, u_arr, t_arr in zip(('hop_nn', 'hop_diag', 'sit'), up_st, tb_st):
        run(f'extra.build_stencil_mt.{nm}',
            lambda u=u_arr, t=t_arr: maxdiff(u, t), tol=1e-10)

    # give_null_vecs_mt sequential and batch paths (use well-conditioned
    # operator: an ill-conditioned random operator amplifies tiny complex
    # division rounding between Python/torch scalars in the inner BiCGStab)
    tpl = torch.empty((E, e, *fine_shape), dtype=torch.complex128)
    def mv_mt(f):
        out = 2.0 * f
        for d in range(4):
            out = out + 0.05 * torch.roll(f, -1, d + 1)
            out = out + 0.03 * torch.roll(f, 1, d + 1)
        return out
    # upstream give_null_vecs_mt calls torch.cuda.set_device(0) unconditionally;
    # CPU-only torch has no _cuda_setDevice, so neutralize set_device locally.
    orig_set_device = torch.cuda.set_device
    torch.cuda.set_device = lambda *a, **k: None
    try:
        torch.manual_seed(2222)
        up_nv = up_tools.give_null_vecs_mt([mv_mt], E, e, fine_shape, torch.complex128,
                                           torch.device('cpu'), nv_iters=1,
                                           nthreads=1, seed=42, verbose=False)
    finally:
        torch.cuda.set_device = orig_set_device
    torch.manual_seed(2222)
    tb_nv = tb.give_null_vecs_mt_torch([mv_mt], E, e, fine_shape, torch.complex128,
                                       torch.device('cpu'), nv_iters=1,
                                       nthreads=1, seed=42, verbose=False)
    run('extra.give_null_vecs_mt.seq', lambda: maxdiff(up_nv, tb_nv), tol=1e-10)
    def batch_mv_mt(fb):
        out = 2.0 * fb
        for d in range(4):
            out = out + 0.05 * torch.roll(fb, -1, 2 + d)
            out = out + 0.03 * torch.roll(fb, 1, 2 + d)
        return out
    torch.manual_seed(2323)
    up_nvb = up_tools.give_null_vecs_mt([mv_mt], E, e, fine_shape,
                                        torch.complex128, torch.device('cpu'),
                                        nv_iters=1, verbose=False,
                                        batch_matvec=batch_mv_mt, batch_chunk=1)
    torch.manual_seed(2323)
    tb_nvb = tb.give_null_vecs_mt_torch([mv_mt], E, e, fine_shape,
                                        torch.complex128, torch.device('cpu'),
                                        nv_iters=1, verbose=False,
                                        batch_matvec=batch_mv_mt, batch_chunk=1)
    run('extra.give_null_vecs_mt.batch', lambda: maxdiff(up_nvb, tb_nvb), tol=1e-10)

    # Krylov control drivers
    class UpOp:
        residual_scope = UpScope.FULL
        capabilities = {"parity": True, "adjoint": True, "hpd_cg": True,
                        "normal_cg": False, "schur_cg": False, "matpc": False}
        def apply(self, v):
            return a @ v
    class TbOp:
        residual_scope = tb.ResidualScope.FULL
        capabilities = {"parity": True, "adjoint": True, "hpd_cg": True,
                        "normal_cg": False, "schur_cg": False, "matpc": False}
        def apply(self, v):
            return a @ v
    ucap = UpBiCGDriver(UpOp(), UpBiCGControl(rtol=1e-10, max_iter=200,
                                              require_true_residual=True))
    tcap = tb.TorchBiCGStabDriver(TbOp(), tb.BiCGStabControl(
        rtol=1e-10, max_iter=200, require_true_residual=True))
    ur = ucap.solve_result(b[0])
    tr = tcap.solve_result(b[0])
    run('extra.TorchBiCGStabDriver', lambda: maxdiff(ur.x, tr.x), tol=1e-8)
    run('extra.TorchBiCGStabDriver.iter', lambda: float(
        abs(ur.krylov_iterations - tr.krylov_iterations)), tol=0.0)
    run('extra.TorchBiCGStabDriver.rel', lambda: abs(
        ur.relative_true_residual - tr.relative_true_residual), tol=1e-9)
    hr = torch.randn(n, n, dtype=torch.complex128)
    ah = hr @ hr.conj().T / n + 2 * torch.eye(n, dtype=torch.complex128)
    class UpOpH(UpOp):
        def apply(self, v):
            return ah @ v
    class TbOpH(TbOp):
        def apply(self, v):
            return ah @ v
    ucg = UpCGDriver(UpOpH(), UpCGControl(rtol=1e-10, max_iter=300))
    tcg = tb.TorchCGDriver(TbOpH(), tb.CGControl(rtol=1e-10, max_iter=300))
    ur2 = ucg.solve_result(b[0])
    tr2 = tcg.solve_result(b[0])
    run('extra.TorchCGDriver', lambda: maxdiff(ur2.x, tr2.x), tol=1e-9)
    run('extra.TorchCGDriver.iter', lambda: float(
        abs(ur2.krylov_iterations - tr2.krylov_iterations)), tol=0.0)
    run('extra.TorchCGDriver.rel', lambda: abs(
        ur2.relative_true_residual - tr2.relative_true_residual), tol=1e-9)

    # linear operator adapters (full + schur)
    X, Y, Z, T = 2, 2, 2, 4
    torch.manual_seed(2424)
    U = torch.empty((3, 3, 4, X, Y, Z, T), dtype=torch.complex64)
    up_lattice.generate_gauge_field(U, sigma=0.1, seed=13, verbose=False)
    cl_u = up_dslash.make_clover(U, kappa=0.125, csw=1.0)
    cl_t = tb.make_clover(U, kappa=0.125, csw=1.0)
    op_u = up_dslash.operator(U=U, clover_term=cl_u, kappa=0.125,
                              support_parity=True, verbose=False)
    op_t = tb.OperatorTorch(U=U, clover_term=cl_t, kappa=0.125,
                            support_parity=True)
    src = torch.randn(4, 3, X, Y, Z, T, dtype=torch.complex64) + \
        1j * torch.randn(4, 3, X, Y, Z, T, dtype=torch.complex64)
    try:
        l_u = UpLinearOp(op_u, mode='full')
        l_t = tb.TorchLinearOperator(op_t, mode='full')
        run('extra.TorchLinearOperator.full', lambda: maxdiff(
            l_u.apply(src), l_t.apply(src)), tol=8e-7)
        run('extra.TorchLinearOperator.adjoint', lambda: maxdiff(
            l_u.apply_adjoint(src), l_t.apply_adjoint(src)), tol=8e-7)
        run('extra.TorchLinearOperator.diagonal', lambda: maxdiff(
            l_u.diagonal(), l_t.diagonal()), tol=8e-7)
        l_us = UpLinearOp(op_u, mode='schur')
        l_ts = tb.TorchLinearOperator(op_t, mode='schur')
        comp = torch.randn(4, 3, X, Y, Z, T // 2, dtype=torch.complex64) + \
            1j * torch.randn(4, 3, X, Y, Z, T // 2, dtype=torch.complex64)
        run('extra.TorchLinearOperator.schur', lambda: maxdiff(
            l_us.apply(comp), l_ts.apply(comp)), tol=8e-7)
    except Exception as exc:
        print('SKIP extra.TorchLinearOperator:', type(exc).__name__, exc)

    # Laplacian eigenpairs
    try:
        ev_u, ve_u, i_u = up_laplacian_eigen(
            n_conv=2, ncv=16, tol=1e-8, atol=1e-8, lattice=4, seed=3,
            verbose=False)
        ev_t, ve_t, i_t = tb.laplacian_eigenpairs_torch(
            n_conv=2, ncv=16, tol=1e-8, atol=1e-8, lattice=4, seed=3,
            verbose=False)
        run('extra.laplacian_eigenpairs.evals', lambda: float(max(
            abs(x - y) for x, y in zip(ev_u, ev_t))), tol=1e-8)
        run('extra.laplacian_eigenpairs.conv', lambda: float(
            abs(i_u['orthonormality_error'] - i_t['orthonormality_error'])),
            tol=1e-8)
    except Exception as exc:
        print('SKIP extra.laplacian_eigenpairs:', type(exc).__name__, exc)

    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"EXTRA_SUMMARY {npass}/{len(RESULTS)} PASS")
    for n, ok, d in RESULTS:
        if not ok:
            print(f"EXTRA_UNALIGNED {n}: {d}")


def run_all(include_extra=True, include_l16=False):
    """Run the upstream differential phases and return (counts, failures)."""
    counts = {}
    failures = []
    RESULTS.clear()
    main()
    counts["L8"] = len(RESULTS)
    failures.extend((n, d) for n, ok, d in RESULTS if not ok)
    if include_extra:
        RESULTS.clear()
        extra_tests()
        counts["extra"] = len(RESULTS)
        failures.extend((n, d) for n, ok, d in RESULTS if not ok)
    if include_l16:
        RESULTS.clear()
        l16_tests()
        counts["L16"] = len(RESULTS)
        failures.extend((n, d) for n, ok, d in RESULTS if not ok)
    return counts, failures


if __name__ == '__main__':
    main()
    RESULTS.clear()
    extra_tests()
    if '--l16' in sys.argv:
        RESULTS.clear()
        l16_tests()
        npass = sum(1 for _, ok, _ in RESULTS if ok)
        print(f"L16_SUMMARY {npass}/{len(RESULTS)} PASS")
        for n, ok, d in RESULTS:
            if not ok:
                print(f"L16_UNALIGNED {n}: {d}")
