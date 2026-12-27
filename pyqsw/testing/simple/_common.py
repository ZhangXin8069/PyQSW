"""Minimal shared I/O and layout helpers for the local simple-worker fixtures."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np

from pyqsw.tools._lime import lime_metadata, read_lime_gauge

from ._layouts import (
    kupl_fermion_to_qcu,
    kupl_gauge_to_qcu,
    qcu_fermion_to_kupl,
    qcu_gauge_to_kupl,
    qdp_gauge_to_qcu,
)

DEFAULT_MASS = 0.05
DEFAULT_CSW = 1.160920226
DEFAULT_ATOL = 1.0e-6
DEFAULT_MAX_ITER = 1000
DEFAULT_NVEC = 24
DEFAULT_BLOCK = (2, 2, 2, 2)
REPO = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("PYQCU_DATA_DIR", str(REPO / "data"))).expanduser()


def resolve_path(value: str | os.PathLike[str] | None, default: Path) -> Path:
    path = Path(value).expanduser() if value is not None else Path(default)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "data":
        return (REPO / path).resolve()
    if path.exists():
        return path.resolve()
    return DATA_DIR / path


def _attrs(path: Path) -> dict[str, Any]:
    return {"format": "pyqcu.simple.v1", "source_path": str(path)}


def read_h5(path: str | os.PathLike[str], dataset: str = "data") -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.asarray(handle[dataset][...])


def read_h5_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    with h5py.File(path, "r") as handle:
        for key, value in handle.attrs.items():
            array = np.asarray(value)
            metadata[key] = (array.tolist() if array.ndim and array.size > 1
                             else array.item())
    return metadata


def write_h5(
    path: str | os.PathLike[str],
    array: np.ndarray,
    *,
    dataset: str = "data",
    metadata: Mapping[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    attributes = _attrs(path)
    if metadata:
        attributes.update(metadata)
    with h5py.File(path, "w") as handle:
        handle.create_dataset(dataset, data=np.asarray(array))
        for key, value in attributes.items():
            if value is not None:
                handle.attrs[key] = value


def slice_last4(array: np.ndarray, starts: Sequence[int],
                local_shape: Sequence[int]) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim < 4:
        raise ValueError(f"expected at least four lattice axes: {values.shape}")
    selection = [slice(None)] * (values.ndim - 4)
    selection.extend(
        slice(int(starts[axis]), int(starts[axis] + local_shape[axis]))
        for axis in range(4))
    return np.ascontiguousarray(values[tuple(selection)])


def is_lime_file(path: str | Path) -> bool:
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        return False
    try:
        with candidate.open("rb") as handle:
            return handle.read(4) == b"\x45\x67\x89\xab"
    except OSError:
        return False


def _validate_lattice(values: Sequence[int]) -> tuple[int, int, int, int]:
    target = tuple(int(value) for value in values)
    if len(target) != 4 or any(value <= 0 for value in target):
        raise ValueError(f"lattice must contain four positive integers: {values}")
    if target[3] % 2:
        raise ValueError(f"time extent must be even: {target}")
    return target  # type: ignore[return-value]


def read_gauge(path_value: str | Path, lattice: Sequence[int],
               dtype: np.dtype) -> tuple[np.ndarray, dict[str, Any], str]:
    """Read a QCU/QDP HDF5 or LIME gauge and slice a prefix block."""
    path = resolve_path(path_value, Path(path_value).expanduser())
    target = _validate_lattice(lattice)
    if is_lime_file(path):
        metadata = lime_metadata(path)
        full = tuple(int(value) for value in metadata["lattice_xyzt"])
        if any(target[axis] > full[axis] for axis in range(4)):
            raise ValueError(
                f"requested lattice {target} exceeds LIME lattice {full}")
        gauge = qdp_gauge_to_qcu(read_lime_gauge(path))
        input_format = "LIME/SciDAC"
    elif path.suffix.lower() in (".h5", ".hdf5"):
        metadata = read_h5_metadata(path)
        raw = np.asarray(read_h5(path))
        if raw.ndim == 7 and raw.shape[:3] == (3, 3, 4):
            gauge = raw
            input_format = "QCU HDF5"
        elif raw.ndim == 7 and raw.shape[0] == 4 and raw.shape[-2:] == (3, 3):
            gauge = qdp_gauge_to_qcu(raw)
            input_format = "QDP HDF5"
        else:
            raise ValueError(f"unsupported gauge HDF5 shape: {raw.shape}")
    else:
        raise ValueError(f"gauge input must be LIME or HDF5: {path}")
    if gauge.ndim != 7 or gauge.shape[:3] != (3, 3, 4):
        raise ValueError(f"gauge must be [3,3,4,x,y,z,t], got {gauge.shape}")
    full = tuple(int(value) for value in gauge.shape[-4:])
    if any(target[axis] > full[axis] for axis in range(4)):
        raise ValueError(f"requested lattice {target} exceeds gauge {full}")
    gauge = slice_last4(gauge, (0, 0, 0, 0), target)
    return np.ascontiguousarray(gauge.astype(dtype, copy=False)), metadata, input_format


def read_source(path_value: str | Path, lattice: Sequence[int],
                dtype: np.dtype) -> tuple[np.ndarray, dict[str, Any], str]:
    path = resolve_path(path_value, Path(path_value).expanduser())
    target = _validate_lattice(lattice)
    if path.suffix.lower() in (".h5", ".hdf5"):
        source = np.asarray(read_h5(path))
        metadata = read_h5_metadata(path)
        input_format = "HDF5"
    elif path.suffix.lower() == ".npy":
        source = np.load(path, allow_pickle=False)
        metadata = {}
        input_format = "NumPy"
    else:
        raise ValueError(f"source input must be HDF5 or .npy: {path}")
    if source.ndim != 6 or source.shape[:2] != (4, 3):
        raise ValueError(
            f"source must be [spin,color,x,y,z,t], got {source.shape}")
    full = tuple(int(value) for value in source.shape[-4:])
    if any(target[axis] > full[axis] for axis in range(4)):
        raise ValueError(f"requested lattice {target} exceeds source {full}")
    source = slice_last4(source, (0, 0, 0, 0), target)
    return np.ascontiguousarray(source.astype(dtype, copy=False)), metadata, input_format


__all__ = [
    "DEFAULT_ATOL",
    "DEFAULT_BLOCK",
    "DEFAULT_CSW",
    "DEFAULT_MASS",
    "DEFAULT_MAX_ITER",
    "DEFAULT_NVEC",
    "is_lime_file",
    "kupl_fermion_to_qcu",
    "kupl_gauge_to_qcu",
    "qcu_fermion_to_kupl",
    "qcu_gauge_to_kupl",
    "qdp_gauge_to_qcu",
    "read_gauge",
    "read_h5",
    "read_h5_metadata",
    "read_source",
    "resolve_path",
    "slice_last4",
    "write_h5",
]
