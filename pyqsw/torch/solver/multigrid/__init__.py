"""Torch multigrid compatibility exports (Legacy; Strict deprecated N/A)."""
from ....qsw.torch_backend import LegacyMultigrid as LegacyMultigrid
class StrictMultigrid:
    def __init__(self,*a,**k):
        raise NotImplementedError("strict-MG is deprecated/N/A in pyqsw")
__all__=["LegacyMultigrid","StrictMultigrid"]
