"""Compatibility facade for the canonical :mod:`pyqsw.torch.smear`."""

from pyqsw.torch.smear import stout_smear as stout_smear
from pyqsw.torch.smear import wuppertal_smear as wuppertal_smear


__all__ = ["stout_smear", "wuppertal_smear"]
