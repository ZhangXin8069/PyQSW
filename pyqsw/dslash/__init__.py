"""Compatibility facade for the canonical :mod:`pyqsw.torch.dslash`."""

from pyqsw.torch.dslash import give_clover as give_clover
from pyqsw.torch.dslash import give_clover_ee as give_clover_ee
from pyqsw.torch.dslash import give_clover_oo as give_clover_oo
from pyqsw.torch.dslash import add_I as add_I
from pyqsw.torch.dslash import cut_I as cut_I
from pyqsw.torch.dslash import give_hopping_minus as give_hopping_minus
from pyqsw.torch.dslash import give_hopping_plus as give_hopping_plus
from pyqsw.torch.dslash import give_wilson as give_wilson
from pyqsw.torch.dslash import give_wilson_eo as give_wilson_eo
from pyqsw.torch.dslash import give_wilson_minus as give_wilson_minus
from pyqsw.torch.dslash import give_wilson_oe as give_wilson_oe
from pyqsw.torch.dslash import give_wilson_plus as give_wilson_plus
from pyqsw.torch.dslash import hopping as hopping
from pyqsw.torch.dslash import inverse as inverse
from pyqsw.torch.dslash import make_clover as make_clover
from pyqsw.torch.dslash import operator as operator
from pyqsw.torch.dslash import sitting as sitting


__all__ = [
    "give_clover",
    "add_I",
    "cut_I",
    "give_clover_ee",
    "give_clover_oo",
    "give_hopping_minus",
    "give_hopping_plus",
    "give_wilson",
    "give_wilson_eo",
    "give_wilson_minus",
    "give_wilson_oe",
    "give_wilson_plus",
    "hopping",
    "inverse",
    "make_clover",
    "operator",
    "sitting",
]
