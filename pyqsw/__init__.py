"""PyQSW: lattice-QCD port to switp (Sunway).

PyQSW ports PyQCU (multi-rank), PyQCD (primarily ``pyqcd.einsum``,
single-rank), and the local reference implementation to the ``switp``
(Sunway) computing environment.  Version 0.1.0 is the first preview release:
it provides the ``pyqsw.einsum`` port with its Sunway SW native backend and
the initial ``pyqsw.qsw`` Wilson dslash / parity-Schur solver port (single- and
multi-rank) with its ``cpp/qsw`` backend.  Remaining PyQCU/PyQCD entry points
and the local reference workflow are still under development.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
