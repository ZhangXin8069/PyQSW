"""Torch backend dslash compatibility exports (upstream public names)."""
from ...qsw import torch_backend as _tb

def _norm_ward(ward):
    try:
        w=int(ward)%4
    except Exception:
        w=0
    return w

def make_clover(U, kappa=0.1, u_0=1.0, support_parallel=False,
                verbose=False, csw=1.0):
    return _tb.make_clover(U, kappa=kappa, u_0=u_0,
                           support_parallel=support_parallel,
                           verbose=verbose, csw=csw)

def add_I(clover_term, verbose=False):
    return _tb.add_I(clover_term, verbose=verbose)

def cut_I(clover_term, verbose=False):
    return _tb.cut_I(clover_term, verbose=verbose)

def inverse(clover_term, verbose=False):
    return _tb.inverse(clover_term, verbose=verbose)

def give_clover(src, clover_term, verbose=False):
    return _tb.give_clover(src, clover_term, verbose=verbose)

def give_clover_ee(src_e, clover_e):
    return _tb.give_clover_ee_torch(src_e, clover_e)

def give_clover_oo(src_o, clover_o):
    return _tb.give_clover_oo_torch(src_o, clover_o)

def give_wilson(src, U, kappa=0.1, u_0=1.0, with_I=True,
                verbose=False, boundary_phase=None, t_boundary=None):
    return _tb.give_wilson_torch(src, U, kappa=kappa, u_0=u_0,
                                 with_I=with_I, verbose=verbose,
                                 boundary_phase=boundary_phase,
                                 t_boundary=t_boundary)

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

def hopping(U=None, kappa=0.1, u_0=1.0, support_parity=False,
            parity_only=False, boundary_phase=None, t_boundary=None):
    return _tb.HoppingTorch(U=U, kappa=kappa, u_0=u_0,
                            support_parity=support_parity,
                            parity_only=parity_only,
                            boundary_phase=boundary_phase,
                            t_boundary=t_boundary)

def sitting(clover_term=None, clover_ee_inv=None, clover_oo_inv=None,
            support_parity=False, parity_only=False):
    return _tb.SittingTorch(clover_term=clover_term,
                            clover_ee_inv=clover_ee_inv,
                            clover_oo_inv=clover_oo_inv,
                            support_parity=support_parity,
                            parity_only=parity_only)

def operator(U=None, clover_term=None, clover_ee_inv=None,
             clover_oo_inv=None, fine_hopping=None, fine_sitting=None,
             local_ortho_null_vecs=None, kappa=0.1, u_0=1.0,
             support_parity=False, parity_only=False, verbose=True,
             boundary_phase=None, t_boundary=None):
    return _tb.OperatorTorch(
        U=U, clover_term=clover_term, clover_ee_inv=clover_ee_inv,
        clover_oo_inv=clover_oo_inv, fine_hopping=fine_hopping,
        fine_sitting=fine_sitting,
        local_ortho_null_vecs=local_ortho_null_vecs,
        kappa=kappa, u_0=u_0, support_parity=support_parity,
        parity_only=parity_only, verbose=verbose,
        boundary_phase=boundary_phase, t_boundary=t_boundary)

TorchLinearOperator = _tb.TorchLinearOperator
__all__ = [
    "give_wilson","give_wilson_eo","give_wilson_oe","give_hopping_plus",
    "give_wilson_plus","give_hopping_minus","give_wilson_minus","make_clover",
    "add_I","cut_I","inverse","give_clover","give_clover_ee","give_clover_oo",
    "hopping","sitting","operator","TorchLinearOperator",
]
