"""Minimal local fixtures/helpers for upstream PyQCU simple-worker tests.

This subpackage is local to ``pyqsw/testing`` (never shipped in sdists).  It
ports only the small NumPy layout/LIME/HDF5/MPI-worker helpers needed by the
adapted upstream regression tests (``test_lime_slab``,
``test_torch_mpi_worker``, ``test_torch_mpi_failure``); it is not a
production API.
"""
