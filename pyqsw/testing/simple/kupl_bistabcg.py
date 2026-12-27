"""Minimal NumPy gamma helpers used by the independent residual fixture."""
from __future__ import annotations

import numpy as np


def gamma_matrix(direction: int) -> np.ndarray:
    i = 1j
    if direction == 0:
        return np.array([[0, 0, 0, i], [0, 0, i, 0],
                         [0, -i, 0, 0], [-i, 0, 0, 0]], dtype=np.complex128)
    if direction == 1:
        return np.array([[0, 0, 0, -1], [0, 0, 1, 0],
                         [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.complex128)
    if direction == 2:
        return np.array([[0, 0, i, 0], [0, 0, 0, -i],
                         [-i, 0, 0, 0], [0, i, 0, 0]], dtype=np.complex128)
    if direction == 3:
        return np.array([[0, 0, 1, 0], [0, 0, 0, 1],
                         [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.complex128)
    raise ValueError(f"direction must be 0..3, got {direction}")


def hop_gamma(direction: int, sign: int) -> np.ndarray:
    return np.eye(4, dtype=np.complex128) - sign * gamma_matrix(direction)
