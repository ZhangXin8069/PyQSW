"""``kernel_force="low"``：单精度 dedicated 内核。

语义（2026-12-15 用户指定）：

* 输入单精度（``complex64`` / ``float32``）→ 自动退化为 ``dedicated``，不改变精度；
* 输入双精度（``complex128`` / ``float64``）→ 自动把收缩改为单精度 ``dedicated``
  （``complex64`` / ``float32``）执行，结果再转回输入的双精度 dtype。

与 :mod:`pyqsw.einsum._mixed` 共享底层 ``_low_contract``：优先走原生 pack 期转换
（numpy → KUPL、torch/cupy-CUDA → CUDA），不适用时退回显式 ``astype`` 后调用
``dedicated``；大中间体仍可走分块。强制标签语义：dedicated 跑不成即抛
``KernelUnavailableError``，绝不静默回落通用路径。
"""
from __future__ import annotations

from typing import Any, Sequence

from . import _kernel_force

__all__ = ["LOW_LABEL", "LAST_LOW", "contract_low", "last_low", "low_target_dtype"]

LOW_LABEL = _kernel_force.LOW_LABEL

#: 支持的输入 dtype → 计算 dtype 名（同数域降一档）。
_LOW_TARGET = {
    "complex128": "complex64",
    "float64": "float32",
    "complex64": "complex64",
    "float32": "float32",
}

#: 最近一次 ``low`` 调用的记账（只读快照由 :func:`last_low` 给出）。
LAST_LOW: dict[str, Any] = {}


def last_low() -> dict[str, Any] | None:
    """最近一次 ``low`` 调用的记账快照（未跑过时 ``None``）。"""
    return dict(LAST_LOW) if LAST_LOW else None


def low_target_dtype(dtype: Any) -> Any:
    """输入 dtype 对应的单精度计算 dtype；不支持的 dtype 抛 ``ValueError``。"""
    from . import _mixed
    import numpy as np

    name = _mixed._dtype_name(dtype)
    if name not in _LOW_TARGET:
        raise ValueError(
            f"low 内核只接受 complex128/float64/complex64/float32，收到 {name!r}")
    target = _LOW_TARGET[name]
    if _mixed._is_torch_dtype(dtype):
        import torch
        return getattr(torch, target)
    return np.dtype(target)


def contract_low(subscripts: Any, operands: Sequence[Any], *,
                 optimize: Any = "auto", cache: bool | None = None) -> Any:
    """执行 ``low``：单精度 dedicated（双精度输入降档后回转原 dtype）。"""
    from . import _api, _mixed
    import numpy as np

    if not isinstance(subscripts, str):
        raise ValueError("low 只支持字符串方程")
    operands = list(operands)
    if not operands:
        raise ValueError("low 至少需要一个操作数")
    high_dtype = _mixed._dtype_of(operands[0])
    high_name = _mixed._dtype_name(high_dtype)
    if high_name not in _LOW_TARGET:
        record = {
            "kernel": LOW_LABEL,
            "high_dtype": high_name,
            "low_dtype": None,
            "downgraded": False,
            "precision_loss": False,
            "mode": "unsupported",
        }
        LAST_LOW.clear(); LAST_LOW.update(record)
        raise _kernel_force.KernelUnavailableError(
            LOW_LABEL, subscripts,
            {LOW_LABEL: f"low kernel supports complex128/float64/complex64/float32, "
                        f"got {high_name}"},
            attempted=(), resolved={})
    if any(_mixed._dtype_name(_mixed._dtype_of(op)) != high_name
           for op in operands[1:]):
        record = {
            "kernel": LOW_LABEL, "high_dtype": high_name, "low_dtype": None,
            "downgraded": False, "precision_loss": False, "mode": "mismatch",
        }
        LAST_LOW.clear(); LAST_LOW.update(record)
        raise ValueError("low 需要全部操作数同 dtype")

    low_dtype = low_target_dtype(high_dtype)
    low_name = _mixed._dtype_name(low_dtype)
    downgraded = low_name != high_name
    record: dict[str, Any] = {
        "kernel": LOW_LABEL,
        "high_dtype": high_name,
        "low_dtype": low_name,
        "downgraded": bool(downgraded),
        "precision_loss": bool(downgraded),
        "mode": "downgrade" if downgraded else "passthrough",
    }
    if not downgraded:
        # 单精度输入：自动退化为 dedicated（保持 dtype）。
        result = _api.contract(
            subscripts, *operands, optimize=optimize, kernel_force="dedicated",
            profile=False, cache=cache, as_equivalence=False)
        LAST_LOW.clear(); LAST_LOW.update(record)
        return result

    # 双精度输入：整式按单精度 dedicated 执行，结果转回输入双精度 dtype。
    native = _mixed._native_convert_backend(operands, low_dtype) is not None
    result = _mixed._low_contract(
        subscripts, operands, low_dtype, high_dtype, engine="dedicated",
        optimize=optimize, cache=cache)
    result = _mixed._cast(result, high_dtype)
    record["native_convert"] = bool(native and _mixed._LAST_BLOCK is None)
    record["block"] = (dict(_mixed._LAST_BLOCK)
                       if _mixed._LAST_BLOCK is not None else None)
    LAST_LOW.clear(); LAST_LOW.update(record)
    return result
