"""Torch backend dslash compatibility exports (upstream public names).

The private modules below mirror upstream ``pyqcu.torch.dslash`` layout:
``_wilson`` (Wilson hopping/kernels), ``_clover`` (Clover term),
``_operator`` (operator classes) and ``_adapter`` (LinearOperator adapter).
"""
from ._wilson import (
    give_wilson as give_wilson,
    give_wilson_eo as give_wilson_eo,
    give_wilson_oe as give_wilson_oe,
    give_hopping_plus as give_hopping_plus,
    give_wilson_plus as give_wilson_plus,
    give_hopping_minus as give_hopping_minus,
    give_wilson_minus as give_wilson_minus,
)
from ._clover import (
    make_clover as make_clover,
    add_I as add_I,
    cut_I as cut_I,
    inverse as inverse,
    give_clover as give_clover,
    give_clover_ee as give_clover_ee,
    give_clover_oo as give_clover_oo,
)
from ._operator import (
    hopping as hopping,
    sitting as sitting,
    operator as operator,
)
from ._adapter import TorchLinearOperator as TorchLinearOperator

__all__ = [
    "give_wilson", "give_wilson_eo", "give_wilson_oe", "give_hopping_plus",
    "give_wilson_plus", "give_hopping_minus", "give_wilson_minus", "make_clover",
    "add_I", "cut_I", "inverse", "give_clover", "give_clover_ee", "give_clover_oo",
    "hopping", "sitting", "operator", "TorchLinearOperator",
]
