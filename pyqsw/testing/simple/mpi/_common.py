"""Minimal MPI geometry/layout helpers for the local simple-worker fixtures."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .._common import (
    kupl_fermion_to_qcu,
    kupl_gauge_to_qcu,
    qcu_fermion_to_kupl,
    qcu_gauge_to_kupl,
    qdp_gauge_to_qcu,
    read_gauge as _read_gauge,
    read_h5,
    read_h5_metadata,
    read_source as _read_source,
    resolve_path,
    slice_last4,
    write_h5,
)


def canonical_gauge(gauge_full: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(qcu_gauge_to_kupl(gauge_full))


def canonical_fermion(fermion_full: np.ndarray) -> np.ndarray:
    compact = qcu_fermion_to_kupl(fermion_full)
    return np.ascontiguousarray(
        compact.reshape((2, 4, 3, *compact.shape[2:])))


def read_gauge(path_value: str | Path, lattice: Sequence[int],
               dtype: np.dtype):
    return _read_gauge(path_value, lattice, dtype)


def read_source(path_value: str | Path, lattice: Sequence[int],
                dtype: np.dtype):
    return _read_source(path_value, lattice, dtype)


__all__ = [
    "canonical_fermion",
    "canonical_gauge",
    "kupl_fermion_to_qcu",
    "kupl_gauge_to_qcu",
    "qdp_gauge_to_qcu",
    "read_gauge",
    "read_h5",
    "read_h5_metadata",
    "read_source",
    "resolve_path",
    "slice_last4",
    "write_h5",
]
