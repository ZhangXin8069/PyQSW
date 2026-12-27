"""Flat QCU/QSW ABI constants and helpers (pure NumPy/Python, no torch).

The canonical parameter protocol is inherited from PyQCU/cuda-qcu:
``params`` is int32[58], ``argv`` is real[8] (float32 for complex64,
float64 for complex128), and ``set_ptrs`` is int64[101].  Slot 100 of
``set_ptrs`` is the shared four-direction boundary-phase bitmask.
"""
from __future__ import annotations

import numpy as np

_PARAMS_SIZE_ = 58
_ARGV_SIZE_ = 8
_SET_PTRS_SIZE_ = 101
_SET_PTRS_BOUNDARY_PHASE_ = 100

# Lattice/process geometry (mirrors PyQCU cpp/cuda/qcu/include/define.h).
_LAT_X_ = 0
_LAT_Y_ = 1
_LAT_Z_ = 2
_LAT_T_ = 3
_LAT_XYZT_ = 4
_GRID_X_ = 5
_GRID_Y_ = 6
_GRID_Z_ = 7
_GRID_T_ = 8
_PARITY_ = 9
_NODE_RANK_ = 10
_NODE_SIZE_ = 11
_DAGGER_ = 12
_MAX_ITER_ = 13
_DATA_TYPE_ = 14
_LAT_C64_ = 2
_LAT_C128_ = 3
_SET_INDEX_ = 15
_SET_PLAN_ = 16
_SET_PLAN_N_2_ = -2  # 3D Laplacian
_SET_PLAN_N_1_ = -1  # Gauss gauge / stout
_SET_PLAN0_ = 0      # Wilson dslash
_SET_PLAN1_ = 1      # BiStabCG / CG solve
_SET_PLAN2_ = 2      # Clover / multigrid
_MG_NUM_LEVEL_ = 17
_MG_LEVEL_INDEX_ = 18
_MG_LEVEL1_E_ = 19
_MG_LEVEL1_X_ = 20
_MG_LEVEL1_Y_ = 21
_MG_LEVEL1_Z_ = 22
_MG_LEVEL1_T_ = 23
_MG_LEVEL1_MAX_ITER_ = 24
_MG_LEVEL1_DATA_TYPE_ = 25
_MG_LEVEL1_NUM_RESTART_ = 26
_MG_LEVEL2_E_ = 27
_MG_LEVEL2_X_ = 28
_MG_LEVEL2_Y_ = 29
_MG_LEVEL2_Z_ = 30
_MG_LEVEL2_T_ = 31
_MG_LEVEL3_E_ = 35
_MG_LEVEL3_X_ = 36
_MG_LEVEL3_Y_ = 37
_MG_LEVEL3_Z_ = 38
_MG_LEVEL3_T_ = 39
_MG_LEVEL4_E_ = 43
_MG_LEVEL4_X_ = 44
_MG_LEVEL4_Y_ = 45
_MG_LEVEL4_Z_ = 46
_MG_LEVEL4_T_ = 47
_VERBOSE_ = 51
_SEED_ = 52
_TEST_IN_CPU_ = 53
_MG_USE_OUTER_MODE_ = 54
_MG_USE_DEFLATE_ = 55
_MG_MU_PRE_ = 56
_USE_INITIAL_GUESS_ = 57
_MG_USE_INIT_GUESS_ = 57

# Legacy-MG outer-mode word bits (mirrors PyQCU/cuda-qcu + kupl define).
_MG_MODE_FGMRES_ = 1
_MG_MODE_MR_SMOOTHER_ = 2
_MG_MODE_CHEBYSHEV_ = 4
_MG_MODE_CA_GCR_ = 8
_MG_MODE_CA_GCR_BLOCK_SHIFT_ = 24
_MG_MODE_MU_POST_SHIFT_ = 16
_MG_MODE_MU_POST_MASK_ = 0xFF
_MG_MAX_LEVELS_ = 5

# argv slots
_MASS_ = 0
_ATOL_ = 1
_SIGMA_ = 2
_MG_LEVEL1_ATOL_ = 3
_MG_LEVEL2_ATOL_ = 4
_MG_LEVEL3_ATOL_ = 5
_MG_LEVEL4_ATOL_ = 6
_CSW_ = 7

# Backwards-compatible names matching PyQCU's define module.
PARAMS_SIZE = _PARAMS_SIZE_
ARGV_SIZE = _ARGV_SIZE_
SET_PTRS_SIZE = _SET_PTRS_SIZE_


def real_dtype(data_type: int) -> str:
    value = int(data_type)
    if value == _LAT_C64_:
        return "float32"
    if value == _LAT_C128_:
        return "float64"
    raise ValueError(f"QSW only supports c64/c128 data types, got {value}")


def complex_dtype(data_type: int) -> str:
    value = int(data_type)
    if value == _LAT_C64_:
        return "complex64"
    if value == _LAT_C128_:
        return "complex128"
    raise ValueError(f"QSW only supports c64/c128 data types, got {value}")


def make_params(lattice, *, parity: int = 0, data_type: int = _LAT_C64_,
                plan: int = 0, max_iter: int = 1000,
                grid=(1, 1, 1, 1), set_index: int = 0,
                node_rank: int = 0, node_size: int = 1,
                verbose: int = 0, seed: int = 42) -> np.ndarray:
    """Build a canonical int32[58] params table for single-rank operations."""
    lat = tuple(int(v) for v in lattice)
    if len(lat) != 4:
        raise ValueError(f"lattice must have 4 extents, got {lat}")
    if int(plan) == _SET_PLAN_N_2_:
        if lat[3] != 1 or any(v <= 0 for v in lat[:3]):
            raise ValueError(
                f"Laplacian (plan -2) requires X,Y,Z>0 and T=1, got {lat}")
    elif any(v <= 0 or (v & 1) for v in lat):
        raise ValueError(f"lattice must be 4 positive even extents, got {lat}")
    if parity not in (0, 1):
        raise ValueError(f"parity must be 0 or 1, got {parity}")
    if int(data_type) not in (_LAT_C64_, _LAT_C128_):
        raise ValueError(f"unsupported data_type {data_type}")
    g = tuple(int(v) for v in grid)
    if len(g) != 4 or any(v <= 0 for v in g):
        raise ValueError("grid must have 4 positive entries")
    p = np.zeros(_PARAMS_SIZE_, dtype=np.int32)
    p[_LAT_X_], p[_LAT_Y_], p[_LAT_Z_], p[_LAT_T_] = lat
    p[_LAT_XYZT_] = int(np.prod(lat, dtype=np.int64))
    p[_GRID_X_], p[_GRID_Y_], p[_GRID_Z_], p[_GRID_T_] = g
    p[_PARITY_] = int(parity)
    p[_NODE_RANK_] = int(node_rank)
    p[_NODE_SIZE_] = int(node_size)
    p[_MAX_ITER_] = int(max_iter)
    p[_DATA_TYPE_] = int(data_type)
    p[_SET_INDEX_] = int(set_index)
    p[_SET_PLAN_] = int(plan)
    p[_VERBOSE_] = int(verbose)
    p[_SEED_] = int(seed)
    p[_TEST_IN_CPU_] = 0
    return p


def make_argv(mass: float, *, atol: float = 1.0e-6, sigma: float = 0.1,
              csw: float = 1.0, data_type: int = _LAT_C64_) -> np.ndarray:
    """Build argv[8] with the real dtype matching the complex field type."""
    values = [float(mass), float(atol), float(sigma), 0.0, 0.0, 0.0, 0.0,
              float(csw)]
    return np.asarray(values, dtype=np.dtype(real_dtype(data_type)))


def encode_boundary_phase(phases=(1, 1, 1, 1)) -> int:
    """Pack four ±1 direction phases into the set_ptrs[100] sign word."""
    values = tuple(int(v) for v in phases)
    if len(values) != 4 or any(v not in (-1, 1) for v in values):
        raise ValueError("boundary phases must be four values in {-1, +1}")
    word = 0
    for d, value in enumerate(values):
        if value == -1:
            word |= 1 << d
    return word


def decode_boundary_phase(word: int) -> tuple[int, int, int, int]:
    value = int(word)
    if value < 0 or value & ~0xF:
        raise ValueError(f"invalid boundary phase word {word}")
    return tuple(-1 if (value >> d) & 1 else 1 for d in range(4))
