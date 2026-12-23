"""CUDA 原生 kernel 的绑定与形态判定（拓扑 / 固定步表入口）。

两条路径的契约都按 dtype / 形状 / 连续性 / 设备严格校验，任一不满足即返回
``None`` 回落，绝不猜测或放宽：

* ``try_topology_apply``：多操作数拓扑入口，dtype 契约是 ``TOPOLOGY_DTYPES`` 与
  ``TOPOLOGY_DTYPES`` 的四类 dtype，**完全平权**（没有主精度）：每一类都必须由
  原生 2x2 实测通过后才启用。未启用的 dtype 返回
  ``None`` 回落且**绝不降级**，"探测没过"与"契约外 dtype"必须给出可区分的原因；
  成功下发时把 plan 字节数、操作数个数、``out`` 模式与复制下标记进 ``LAST_INFO``。
* ``try_dedicated``：与 KUPL 侧共用同一份 GEMM 步表字节流。

模块级 ``LAST_PROBE``（dict）记录**最近一次** :func:`_probe_dtype` 的实测事实，供
``--gpu-probe`` 与 :func:`_topology_dtype_reason` 回答"到底卡在哪一步"：

* ``dtype`` —— dtype 名字符串（``complex64`` 等）；
* ``ok`` —— 这次探测是否通过；
* ``stage`` —— ``import`` / ``build`` / ``plan`` / ``native`` / ``shape`` / ``dtype``
  / ``tolerance`` / ``ok`` 之一（探测器最后一次推进到的阶段；:func:`probe_dtypes`
  在**没有事实可引用**时会写 ``unrecorded``——"没记录"不许伪装成某个阶段）；
* ``detail`` —— 可核对的真实文本：失败的异常 ``TypeError: ...``，或
  ``max|diff|=1.2e-03 > tol=1e-04`` 这类实测数字；
* ``max_abs_diff`` / ``tolerance``（本次实际使用的绝对阈值）/ ``reference_max``
  （参考解的 ``max|·|``）；另带 ``tolerance_relative`` 与 ``equation`` 两项上下文。

逐 dtype 的那一份另有缓存（``_TOPOLOGY_DTYPE_PROBE``，由 :func:`probe_dtypes`
汇总）：探测按 dtype 只跑一次，"最近一次"无法回答"另一个 dtype 当初为什么没过"。
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from collections import OrderedDict
from typing import Any, Sequence

import numpy as np

_DISABLE_ENV = 'PYQCD_EINSUM_KERNEL_CUDA'


# 最近一次"该跑 kernel 却没跑"的原因，供上层给出可行动的告警。
LAST_FAILURE: dict[str, object] = {"reason": "", "status": None}


def _fail(reason: str, status=None):
    LAST_FAILURE["reason"] = reason
    LAST_FAILURE["status"] = status
    return None


def enabled() -> bool:
    return os.environ.get(_DISABLE_ENV, '1').strip().lower() not in (
        '0', 'false', 'off', 'no')


def bypass_plan_gate():
    """上下文内忽略**预算门槛**（arena / 单步 GEMM / pack 流量）。

    CUDA 侧没有自己的门槛旁路计数器，与 :func:`bypass_negative_cache` 同样转发
    ``_kernel_kupl`` 的那一个（``_api._attempt_kernel`` 与本模块的
    ``_plan_fallback_reason`` 都查同一个标志）。

    为什么必须存在：``_api._attempt_kernel`` 按 ``getattr(module,
    "bypass_plan_gate", None)`` 取，**模块没有就静默不旁路**。2026-11-19 用户实测
    的后果是：``--device gpu --tune`` 的 ``dedicated`` 组被
    ``plan arena exceeds the measured CUDA dedicated budget (4219857152 >= 3221225472
    bytes)`` 判死、整组记 ``error``（59.5 s 才返回），而"tune 时每一格都要真跑"这条
    规则在 CPU 上已经生效——同一个遗漏在 GPU 上等于没修。
    """
    from . import _kernel_kupl

    return _kernel_kupl.bypass_plan_gate()


def plan_gate_bypassed() -> bool:
    """当前是否处于"忽略预算门槛"的上下文（与 ``_kernel_kupl`` 共用同一标志）。"""
    from . import _kernel_kupl

    return bool(_kernel_kupl.plan_gate_bypassed())


def bypass_negative_cache():
    """上下文内忽略负缓存；用于强制内核时"强制即真试一次"。

    本模块**没有自己的**负缓存，因此这里不新造第二套机制：``try_topology_apply``
    与 ``try_dedicated`` 的 status=4 拒绝都读写 ``_kernel_kupl`` 的
    ``_NEGATIVE_CACHE``（键里的 backend 是 ``cuda_topology`` / ``cuda_dedicated``，
    与 KUPL 侧分开记，见本文件对 ``_cached_unsupported`` /
    ``_negative_cache_store`` 的调用点）。所以只把 KUPL 侧的同名上下文管理器转
    出去 —— 否则强制 ``cuda_*`` 时仍会被
    ``negative-cache hit: ... qcd_cuda_topology_apply ... status 4`` 挡住，与
    "强制即真试一次"矛盾。

    返回的是同一个生成器上下文管理器，语义（嵌套计数的进入/退出、不碰环境变量、
    旁路期间不读也不写缓存）与 ``_kernel_kupl.bypass_negative_cache`` 完全一致；
    未进入旁路时本模块行为与改动前逐字相同。
    """
    from . import _kernel_kupl

    return _kernel_kupl.bypass_negative_cache()


# 多操作数拓扑入口：一次原生调用跑完整条计划。下发的是**拓扑描述符**（只带
# 结构：每个操作数的标签与形状、输出标签、签名摘要），收缩顺序来自原生库里的
# 预编译步表 `cpp/cuda/einsum/src/topology_steps.h` —— 这里不再做 path 搜索，
# 也不再逐步骤调度。描述符按 (方程, 各操作数形状, dtype) 缓存，重复调用零规划。
# 与 KUPL 侧同口径：真 LRU + 字节预算。32 项 FIFO 会让语料扫描每轮全 miss。
_TOPOLOGY_CACHE_LIMIT = 16_384
_TOPOLOGY_CACHE_BUDGET = 64 << 20
_TOPOLOGY_PLAN_CACHE: "OrderedDict[tuple[Any, ...], bytes]" = OrderedDict()
_TOPOLOGY_CACHE_BYTES = 0
_TOPOLOGY_LOCK = threading.Lock()

# 描述符字节流的魔数与版本，必须与 `cpp/cuda/einsum/src/apply_contract.cu` 同步。
_DESCRIPTOR_MAGIC = 0x51435444
_DESCRIPTOR_VERSION = 1
_DESCRIPTOR_HEADER_WORDS = 8
_DESCRIPTOR_MAX_EXTENT = 2 ** 31 - 1

# ── dtype 契约 ──────────────────────────────────────────────────────────────
# 四类 dtype **完全平权**：没有"默认精度"或"主精度"。每一类都必须由同一个 2x2
# 实测（``_probe_dtype``）自证可用才允许下发；没通过的那一类只回落它自己，不影响
# 其它三类，更不会降级成另一类精度。顺序与 ``QCD_DTYPE_*`` 同值。
TOPOLOGY_DTYPES: tuple[np.dtype, ...] = (
    np.dtype(np.complex128), np.dtype(np.complex64),
    np.dtype(np.float64), np.dtype(np.float32))
_TOPOLOGY_DTYPE_SUPPORT: dict[np.dtype, bool] = {}
_TOPOLOGY_PROBE_LOCK = threading.Lock()
_PROBE_EQUATION = "ij,jk->ik"
_REBUILD_HINT = "bash cpp/cuda/einsum/make-nv.sh"
# 与 KUPL 侧同口径：单精度按 1e-4，双精度 1e-9（见 _kernel_kupl._PROBE_TOLERANCE）。
_PROBE_TOLERANCE = {"complex128": 1e-9, "float64": 1e-9,
                    "complex64": 1e-4, "float32": 1e-4}

# 最近一次成功下发时实际交给原生的参数（见 `_kernel_kupl.LAST_INFO`）。
LAST_INFO: dict[str, object] = {}

# 最近一次 ``_probe_dtype`` 的**实测事实**（字段见模块 docstring）。诊断只用它，
# 不做任何推断：``stage`` 是探测器最后推进到的阶段，``detail`` 是可核对的文本。
# 名字与 KUPL 侧的 ``LAST_*`` 同风格，但**不共用**——两侧探测的是不同入口。
LAST_PROBE: dict[str, object] = {}

# 逐 dtype 的探测事实（``probe_dtypes`` 的汇总来源）。``_TOPOLOGY_DTYPE_SUPPORT``
# 只存 bool，"四类各自为什么没过"必须在这里留全量。两表可能被外部单独清空/改写
# （测试的 ``_reset_dtype_support`` 只动 bool 表），所以引用前一律过
# ``_cached_probe_record`` 的一致性检查：宁可说"没记录"，也不写出自相矛盾的原因。
_TOPOLOGY_DTYPE_PROBE: dict[np.dtype, dict[str, object]] = {}

#: 真实探测器允许推进到的阶段名（诊断文案直接引用，避免各处自由发挥）。
PROBE_STAGES: tuple[str, ...] = (
    "import", "build", "plan", "native", "shape", "dtype", "tolerance", "ok")

#: ``probe_dtypes()`` 在**没有事实可引用**时用的标记（例如探测函数被测试替换、
#: 或缓存是人手填的）。它不是真实阶段，因此不在 ``PROBE_STAGES`` 里——把"没记录"
#: 冒充成某个阶段就等于又编造一次原因。
_UNRECORDED_STAGE = "unrecorded"


def _probe_record(dtype: np.dtype, stage: str, detail: str,
                  **fields: object) -> dict[str, object]:
    """组装一条探测事实：``stage`` + 真实 ``detail`` + 可核对的数字。"""
    record: dict[str, object] = {
        "dtype": dtype.name,
        "ok": stage == "ok",
        "stage": stage,
        "detail": detail,
        "max_abs_diff": None,
        "tolerance": None,
        "reference_max": None,
    }
    record.update(fields)
    return record


def _probe_dtype(dtype: np.dtype) -> bool:
    """实测设备侧拓扑入口能否**正确**执行 ``dtype``（四类 dtype 同一把尺子）。

    与 KUPL 侧同一口径：探测本身必须 fail closed。``import cupy``、构建设备侧
    操作数、规划、原生下发与参考比较全部在 ``try`` 里 —— 历史上 ``cupy.arange``
    在 ``try`` 之外，NVRTC 架构不匹配时会把 ``CompileException`` 抛给调用方，
    于是 complex128 的 dtype 决策变成硬崩溃，而且失败结果无法缓存、每次调用都
    重探。任何异常只等价于"该 dtype 不可用"，**返回值契约仍是 ``bool``、绝不抛**。

    但"不可用"不是一个原因而是一族：缺符号、cupy 版本不匹配、形状不符、dtype
    不符、数值超差、NVRTC 编译失败。旧的 ``except Exception: return False`` 把这
    六种一起吞掉，上层只能写死一句"2x2 与 numpy 不一致"——那句话在缺符号时是
    **假的**（真正的异常是 ``NativeUnavailable`` / ``TypeError``）。因此这里按阶段
    推进，每次都把 ``stage`` 与真实 ``detail``（异常文本或实测数字）写进
    ``LAST_PROBE`` 与 ``_TOPOLOGY_DTYPE_PROBE``，判断逻辑本身不变。
    """
    dtype = np.dtype(dtype)
    stage = "import"
    detail = ""
    fields: dict[str, object] = {
        "equation": _PROBE_EQUATION,
        "tolerance_relative": _PROBE_TOLERANCE.get(dtype.name),
    }
    try:
        import cupy

        stage = "build"
        base = cupy.arange(4, dtype=cupy.float64).reshape(2, 2) + 1.0
        if dtype.kind == "c":
            left = (base * (1.0 + 1.0j)).astype(dtype)
            right = ((base - 2.0) * (1.0 - 0.5j)).astype(dtype)
        else:
            left = base.astype(dtype)
            right = (base - 2.0).astype(dtype)

        stage = "plan"
        from ._api import contract_path
        from ._native_plan import encode_execution_plan

        _, path_info = contract_path(_PROBE_EQUATION, left, right)
        plan = encode_execution_plan(path_info.contraction_list, (left, right))

        # 原生入口的导入归 "native" 阶段：它失败就是"归档里没有这个入口"，
        # 归到 "plan" 会让用户去查规划而不是查归档。
        stage = "native"
        from .cuda._program import topology_apply as native_topology_apply

        actual = cupy.asnumpy(native_topology_apply(plan, (left, right)))
        expected = np.einsum(
            _PROBE_EQUATION, cupy.asnumpy(left), cupy.asnumpy(right))

        stage = "shape"
        if actual.shape != expected.shape:
            detail = (f"native shape {tuple(actual.shape)} != reference shape "
                      f"{tuple(expected.shape)}")
            return _finish_probe(dtype, stage, detail, fields)
        stage = "dtype"
        if actual.dtype != dtype:
            detail = (f"native dtype {actual.dtype} != requested dtype {dtype}; "
                      f"no implicit downcast is accepted")
            return _finish_probe(dtype, stage, detail, fields)

        stage = "tolerance"
        reference_max = float(np.max(np.abs(expected))) or 1.0
        max_abs_diff = float(np.max(np.abs(actual - expected)))
        tolerance = _PROBE_TOLERANCE[dtype.name] * reference_max
        fields.update(max_abs_diff=max_abs_diff, tolerance=tolerance,
                      reference_max=reference_max)
        if max_abs_diff <= tolerance:
            detail = (f"max|diff|={max_abs_diff:.3e} <= tol={tolerance:.3e} "
                      f"(relative {_PROBE_TOLERANCE[dtype.name]:g} x "
                      f"max|ref|={reference_max:.3e})")
            return _finish_probe(dtype, "ok", detail, fields)
        detail = (f"max|diff|={max_abs_diff:.3e} > tol={tolerance:.3e} "
                  f"(relative {_PROBE_TOLERANCE[dtype.name]:g} x "
                  f"max|ref|={reference_max:.3e})")
        return _finish_probe(dtype, stage, detail, fields)
    except Exception as error:  # noqa: BLE001 - 探测失败 = 该 dtype 不可用，一律回落
        detail = f"{type(error).__name__}: {error}" if str(error) else \
            type(error).__name__
        return _finish_probe(dtype, stage, detail, fields)


def _finish_probe(dtype: np.dtype, stage: str, detail: str,
                  fields: dict[str, object]) -> bool:
    """落盘一条探测事实并给出 ``bool``（探测器的唯一返回值形状）。"""
    record = _probe_record(dtype, stage, detail, **fields)
    LAST_PROBE.clear()
    LAST_PROBE.update(record)
    _TOPOLOGY_DTYPE_PROBE[dtype] = dict(record)
    return bool(record["ok"])


def topology_dtypes() -> tuple[np.dtype, ...]:
    """契约内的 dtype（四类平权；只读，不触发探测）。"""
    return TOPOLOGY_DTYPES


def topology_enabled_dtypes() -> tuple[np.dtype, ...]:
    """本进程**已实测通过**的 dtype（会按需探测，每 dtype 一次）。"""
    return tuple(dtype for dtype in TOPOLOGY_DTYPES
                 if _topology_dtype_enabled(dtype))


def _topology_dtype_enabled(dtype: np.dtype) -> bool:
    if dtype not in TOPOLOGY_DTYPES:
        return False
    support = _TOPOLOGY_DTYPE_SUPPORT.get(dtype)
    if support is None:
        with _TOPOLOGY_PROBE_LOCK:
            support = _TOPOLOGY_DTYPE_SUPPORT.get(dtype)
            if support is None:
                try:
                    support = _probe_dtype(dtype)
                except Exception as error:  # noqa: BLE001 - 探测器契约是不抛异常，这里再兜一层
                    support = False
                    # 连兜底都触发了：仍然要留下真实原因，否则又是一句无信息文案。
                    # 这一层看不到探测器推进到哪一步，所以如实记"没有阶段"。
                    _TOPOLOGY_DTYPE_PROBE[dtype] = _probe_record(
                        dtype, _UNRECORDED_STAGE,
                        f"{type(error).__name__}: {error}")
                _TOPOLOGY_DTYPE_SUPPORT[dtype] = support
    return support


def probe_dtypes() -> dict[str, dict[str, object]]:
    """对 ``TOPOLOGY_DTYPES`` 四类各取一次实测事实，键是 dtype 名字符串。

    复用 :func:`_topology_dtype_enabled` 的缓存：已探测过的 dtype **不会**重探，
    返回的是当初那次记录下来的 ``stage`` / ``detail`` / 数字。返回值形状::

        {"complex128": {"dtype": "complex128", "ok": True, "stage": "ok",
                        "detail": "max|diff|=0.000e+00 <= tol=...", ...}, ...}

    顺序与 ``TOPOLOGY_DTYPES`` 一致（complex128 / complex64 / float64 / float32），
    ``--gpu-probe`` 因此能直接回答"四类 dtype 各自可用性"。
    """
    report: dict[str, dict[str, object]] = {}
    for dtype in TOPOLOGY_DTYPES:
        try:
            enabled = _topology_dtype_enabled(dtype)
        except Exception as error:  # noqa: BLE001 - 汇总绝不抛，契约同探测
            enabled = False
            record = _probe_record(dtype, _UNRECORDED_STAGE,
                                   f"{type(error).__name__}: {error}")
            _TOPOLOGY_DTYPE_SUPPORT[dtype] = False
            _TOPOLOGY_DTYPE_PROBE[dtype] = record
        record = _cached_probe_record(dtype)
        if record is None:
            # ``_probe_dtype`` 被替换成别的实现（或 bool 缓存被人手清过）时没有
            # 事实可引用：如实说"没有记录"，不编造 stage，也不把结论说成数值不一致。
            record = _probe_record(
                dtype, "ok" if enabled else _UNRECORDED_STAGE,
                "probe passed (no consistent stage/detail was recorded)"
                if enabled else
                "no consistent stage/detail was recorded for this dtype (the "
                "probe was replaced, or its cached verdict changed after it ran)")
        report[dtype.name] = dict(record)
    return report


def _cached_probe_record(dtype: np.dtype) -> dict[str, object] | None:
    """取该 dtype 的探测事实；只在与当前 bool 缓存**一致**时才可信。

    ``_TOPOLOGY_DTYPE_SUPPORT`` 是生效判据、``_TOPOLOGY_DTYPE_PROBE`` 是诊断证据。
    外部把前者清空/改写（测试的 ``_reset_dtype_support``、被迫探针）时后者就是
    陈旧证据：此刻引用它会写出"探测失败但 stage=ok、max|diff|=0"这种自相矛盾的
    文案。宁可说"没有记录"，也不给出误导性诊断。
    """
    record = _TOPOLOGY_DTYPE_PROBE.get(dtype)
    support = _TOPOLOGY_DTYPE_SUPPORT.get(dtype)
    if record is None or support is None:
        return None
    if bool(record.get("ok")) != bool(support):
        return None
    return record


def _probe_failure_clause(dtype: np.dtype) -> str:
    """把逐 dtype 的探测事实渲染成一句可核对的原因。"""
    record = _cached_probe_record(dtype)
    if not record:
        # 没有事实：如实说不知道，绝不假装知道原因，也不把"没记录"伪装成一个阶段。
        return ("with no recorded stage/detail (the probe was replaced, or its "
                "cached verdict changed after it ran)")
    stage = str(record.get("stage") or "unknown")
    detail = str(record.get("detail") or "no detail recorded")
    return f"at stage={stage}: {detail}"


def _topology_dtype_reason(dtype: np.dtype) -> str | None:
    """``None`` 表示该 dtype 可以下发；否则给出**真实**的拒绝原因。

    两种拒绝必须能分辨（与 KUPL 侧同一口径）：契约外 dtype 只能改代码；契约内
    但探测没过的 dtype 重建原生归档即可恢复。

    第二种拒绝**不再复述一句固定文案**：``stage`` 与 ``detail`` 取自
    :data:`LAST_PROBE` 同源的逐 dtype 事实（见 :func:`probe_dtypes`），因此
    "缺符号""cupy 版本不符""形状/dtype 不符""数值超差""NVRTC 编译失败"会给出
    五种不同的、可核对的文本。
    """
    if dtype not in TOPOLOGY_DTYPES:
        declared = ", ".join(str(item) for item in TOPOLOGY_DTYPES)
        return (f"dtype {dtype} is outside the topology dtype contract "
                f"(declared: {declared}); no implicit downcast is performed")
    if _topology_dtype_enabled(dtype):
        return None
    return (f"dtype {dtype} is inside the topology dtype contract but its native "
            f"probe failed {_probe_failure_clause(dtype)}; falling back to the "
            f"generic path with no implicit downcast. Rebuild the native archive "
            f"({_REBUILD_HINT}) to re-enable it")


def _topology_key(subscripts: str, operands: Sequence[Any]) -> tuple[Any, ...]:
    return (
        ''.join(subscripts.split()),
        tuple(tuple(int(extent) for extent in operand.shape) for operand in operands),
        operands[0].dtype.str,
    )


def _descriptor_words(
        signature: tuple, shapes: Sequence[Sequence[int]], dtype: Any) -> list[int]:
    """把规范签名 + 各操作数形状编码成描述符的 int32 字序列。

    签名的编号口径由 ``_specialize.canonical_signature`` 保证（全式首次出现顺序，
    与字母无关），因此描述符里没有任何方程字符串，只有整数标签。
    """
    from ._native_plan import dtype_id as native_dtype_id

    *terms, output = signature
    labels_seen = {label for term in terms for label in term} | set(output)
    if any(label < 0 for label in labels_seen):
        raise ValueError("broadcast (ellipsis) labels are not supported by the "
                         "topology descriptor")
    num_labels = max(labels_seen) + 1 if labels_seen else 0
    if len(terms) != len(shapes):
        raise ValueError(
            f"equation has {len(terms)} operands but {len(shapes)} shapes were given")
    words = [
        _DESCRIPTOR_MAGIC,
        _DESCRIPTOR_VERSION,
        0,                                  # total_bytes，最后回填
        int(native_dtype_id(dtype)),
        len(terms),
        num_labels,
        len(output),
        0,                                  # reserved
    ]
    # 描述符里的摘要必须与 `topology_steps.h` 的建表口径**逐位相同**：那张表的
    # key 是 blake2b-**128** 的前 8 字节（生成端 `blake2b(payload, digest_size=16)`）。
    # `_specialize._signature_digest` 是 96 位（索引侧为省源码体积而截断），
    # 它**不能**用零填充冒充 128 位：前 12 字节相同、后 4 字节不同，会把
    # `topology_key_from_digest` 算成另一个 key，于是步表恒 miss，语料拓扑
    # （元数 7..16）全部退化成 status=4。这里按 128 位原地重算，payload 口径
    # 与 `_signature_digest` 完全一致。
    payload = "|".join(",".join(map(str, term)) for term in signature)
    digest = hashlib.blake2b(payload.encode(), digest_size=16).digest()
    if len(digest) != 16:
        raise ValueError("topology digest must be 128 bits")
    words.extend(int(value) for value in np.frombuffer(digest, dtype='<i4'))
    for labels, shape in zip(terms, shapes):
        extents = [int(extent) for extent in shape]
        if len(extents) != len(labels):
            raise ValueError(
                f"operand rank {len(extents)} does not match term {labels}")
        if any(extent <= 0 or extent > _DESCRIPTOR_MAX_EXTENT for extent in extents):
            raise ValueError(f"operand shape {tuple(extents)} is out of range")
        words.append(len(labels))
        words.extend(int(label) for label in labels)
        words.extend(extents)
    words.extend(int(label) for label in output)
    words[2] = 4 * len(words)
    return words


def _topology_descriptor(subscripts: str, shapes: Sequence[Sequence[int]],
                         dtype: Any) -> bytes:
    """拓扑描述符字节流：结构 + 签名摘要，不含收缩顺序（顺序在原生步表里）。"""
    from . import _specialize

    signature = _specialize.canonical_signature(subscripts)
    if signature is None:
        raise ValueError(f"equation has no canonical topology signature: {subscripts!r}")
    words = _descriptor_words(signature, shapes, dtype)
    return np.asarray(words, dtype='<i4').tobytes()


def _topology_plan(key: tuple[Any, ...], subscripts: str,
                   operands: Sequence[Any]) -> bytes:
    """返回描述符字节流；首次遇到 (方程, 形状, dtype) 时构造，之后直接复用。"""
    global _TOPOLOGY_CACHE_BYTES
    with _TOPOLOGY_LOCK:
        plan = _TOPOLOGY_PLAN_CACHE.get(key)
        if plan is not None:
            _TOPOLOGY_PLAN_CACHE.move_to_end(key)      # 真 LRU：命中即刷新
            return plan
    plan = _topology_descriptor(
        subscripts, [tuple(int(extent) for extent in operand.shape)
                     for operand in operands], operands[0].dtype)
    with _TOPOLOGY_LOCK:
        previous = _TOPOLOGY_PLAN_CACHE.pop(key, None)
        if previous is not None:
            _TOPOLOGY_CACHE_BYTES -= len(previous)
        _TOPOLOGY_PLAN_CACHE[key] = plan
        _TOPOLOGY_CACHE_BYTES += len(plan)
        while (len(_TOPOLOGY_PLAN_CACHE) > _TOPOLOGY_CACHE_LIMIT
               or _TOPOLOGY_CACHE_BYTES > _TOPOLOGY_CACHE_BUDGET):
            _, dropped = _TOPOLOGY_PLAN_CACHE.popitem(last=False)
            _TOPOLOGY_CACHE_BYTES -= len(dropped)
            if not _TOPOLOGY_PLAN_CACHE:
                break
    return plan


def try_topology_apply(subscripts: Any, operands: Sequence[Any],
                       out: Any = None,
                       offsets: Sequence[int] | None = None,
                       *,
                       optimize: str = "greedy") -> Any:
    """把整条收缩计划一次性交给 CUDA 拓扑入口；不满足条件即返回 ``None`` 回落。

    与 ``try_dedicated`` 同一契约：命中且执行成功才返回
    ``cupy`` 数组，否则记录一次 ``LAST_FAILURE`` 并让上层走通用路径。

    dtype 契约（见 ``TOPOLOGY_DTYPES`` / ``topology_dtypes``）：只下发契约内
    （四类、平权）且原生 2x2 实测通过的 dtype。未启用的 dtype 直接返回
    ``None``，**绝不把 float64/complex128 转成单精度**，也绝不抛异常。

    ``offsets`` 只能是 ``None``：``cupy`` 视图的 ``data.ptr`` 已经带着字节偏移，
    再叠加 offsets 会双重偏移、静默读到错位数据，因此非 None 一律 fail closed。

    ``optimize`` 与 KUPL 侧同名同默认值，**但本入口用不到它**：CUDA 下发的是
    **拓扑描述符**（结构 + 签名摘要，见 :func:`_topology_descriptor`），里面根本
    没有收缩顺序——顺序由原生 ``topology_steps.h`` 的编译期步表决定，也没有
    "v2 通用执行器回落"这条路线可参数化。参数只为让 ``_api`` 对两个后端用同一个
    调用形状（否则 ``*_topology`` 会出现"一个吃、一个不吃"的签名分叉）。收下而
    不用，比假装它改变了什么更诚实；真要在 CUDA 上选次序，改的是步表生成端。
    """
    LAST_INFO.clear()
    if not enabled() or not isinstance(subscripts, str):
        return _fail("kernel disabled (PYQCD_EINSUM_KERNEL_CUDA = 0, or library missing)")
    operands = list(operands)
    if not operands:
        return _fail("no operands")
    torch_ops = [_is_torch_like(operand) for operand in operands]
    if any(torch_ops) and not all(torch_ops):
        return _fail("mixed cupy/torch operands are not supported")
    use_torch = bool(torch_ops) and all(torch_ops)
    if not use_torch:
        try:
            import cupy
        except ImportError:
            return _fail("cupy is not installed")
        if any(not isinstance(operand, cupy.ndarray) for operand in operands):
            return _fail("operands must be cupy arrays")
    dtype = operands[0].dtype
    if any(operand.dtype != dtype for operand in operands[1:]):
        return _fail("mixed operand dtypes are not supported by the native path")
    # 先判库、再判 dtype：库缺失/缺符号的原因是"没有原生入口"，不该报成 dtype 问题。
    from .cuda import _program

    binding, archive = _program.topology_binding_snapshot()
    if binding is None:
        return _fail(archive["detail"])
    dtype_reason = _topology_dtype_reason(np.dtype(dtype))
    if dtype_reason is not None:
        return _fail(dtype_reason)
    if out is not None:
        if not isinstance(out, cupy.ndarray):
            return _fail("out must be a cupy array")
        if out.dtype != dtype:
            return _fail(f"out dtype {out.dtype} does not match operand dtype {dtype}")
        if not out.flags['C_CONTIGUOUS']:
            return _fail("out buffer must be C-contiguous")
        if int(out.device.id) != int(operands[0].device.id):
            return _fail("out must live on the same CUDA device as the operands")
    if offsets is not None:
        return _fail(
            "operand_offsets must stay unused: a cupy view's data pointer already "
            "carries the byte offset, so a non-zero offset would double it")
    from . import _kernel_kupl

    shapes = tuple(tuple(int(extent) for extent in operand.shape)
                   for operand in operands)
    negative_key = _kernel_kupl._negative_cache_key(
        subscripts, shapes, np.dtype(dtype), "topology", "cuda_topology")
    cached_unsupported = _kernel_kupl._cached_unsupported(negative_key)
    if cached_unsupported is not None:
        return _fail(*cached_unsupported)
    try:
        plan = _topology_plan(_topology_key(subscripts, operands), subscripts, operands)
        result = _program.topology_apply(plan, operands, out=out, info=LAST_INFO)
    except Exception as error:  # noqa: BLE001 - 失败即回落，绝不抛给调用方
        LAST_INFO.clear()
        status = getattr(error, "status", None)
        reason = f"topology execution unavailable: {type(error).__name__}: {error}"
        if status == 4:
            _kernel_kupl._negative_cache_store(negative_key, reason, 4)
        return _fail(reason, status)
    LAST_INFO["path"] = "cuda_topology"
    return result


# ── 固定步表专用入口（cuda_dedicated） ───────────────────────────────────────
#
# 与拓扑入口（``try_topology_apply``）的区别：拓扑入口把整条 version-2 计划 /
# 拓扑描述符交给原生、由原生按 label 还原轴序；这里把一次 greedy 收缩**展开成
# GEMM 步表**（槽位 + 轴序 + batch/M/N/K），原生只做 pack → cuBLAS GEMM →
# unpack，运行期没有符号解析、没有 path 搜索、也没有逐步骤的 Python 调度。
#
# 步表格式（v1）与生成端都**复用 KUPL 侧**：格式由
# ``cpp/kupl/einsum/include/dedicated_apply.h`` 固定，编码只在
# ``_kernel_kupl._dedicated_plan`` 实现一次（纯 Python，不需要 KUPL 原生库）。
# 两个后端吃同一份字节，因此槽位/轴序/可行性判定逐位一致。
#
# 精度契约：接受 ``float32`` / ``float64`` / ``complex64`` / ``complex128``（原生分别
# 走 cublasSgemm / Dgemm / Cgemm / Zgemm；复数元素按 cupy 的交错实虚布局直传）。
# 白名单由原生 ``qcd_cuda_dedicated_dtypes`` 的运行期能力掩码裁剪（见
# ``dedicated_dtypes``）：本机缺某个 cuBLAS 符号时该 dtype 直接不进白名单。
# 其它 dtype / 未启用的 dtype 一律返回 ``None`` 并记录原因 —— **绝不隐式降精度**，
# 也绝不抛异常。

_DEDICATED_DECLARED_DTYPES: tuple[np.dtype, ...] = (
    np.dtype(np.complex128), np.dtype(np.complex64),
    np.dtype(np.float64), np.dtype(np.float32))
# 与 _kernel_kupl._DEDICATED_DTYPE_IDS 逐项相同（两个后端吃同一份步表字节）：
# complex128=0, complex64=1, float64=2, float32=3。
_DEDICATED_DTYPE_IDS = {
    np.dtype(np.complex128): 0, np.dtype(np.complex64): 1,
    np.dtype(np.float64): 2, np.dtype(np.float32): 3,
}
#: 源 dtype → 计算 dtype 的**原生转换** id（与 ``einsum_define.h`` 的
#: ``QCD_DTYPE_COMPLEX128_TO_COMPLEX64`` / ``QCD_DTYPE_FLOAT64_TO_FLOAT32`` 同值）。
#: ``mixed`` 用它让原生在 pack 时逐元素窄化，Python 侧不再付一整份 ``astype``。
_CONVERT_DTYPE_IDS = {
    (np.dtype(np.complex128), np.dtype(np.complex64)): 4,
    (np.dtype(np.float64), np.dtype(np.float32)): 5,
}

#: 线程局部的转换开关：``_mixed`` 在调 dedicated 前后进出 :func:`convert_to`。
_LOCAL = threading.local()


class convert_to:
    """上下文管理器：本次 ``try_dedicated`` 用 ``low`` 作**计算** dtype，
    操作数仍是调用方的高精度张量，原生在 pack 时逐元素转换。

    与 ``_kernel_kupl.convert_to`` 同一语义；两个后端各有一份是因为"计算 dtype"
    这一状态属于各自模块（CPU 走 cblas、GPU 走 cuBLAS，白名单也不同）。
    """

    def __init__(self, low):
        self.low = np.dtype(low)
        self._previous = None

    def __enter__(self):
        self._previous = getattr(_LOCAL, "convert_low", None)
        _LOCAL.convert_low = self.low
        return self

    def __exit__(self, *exc):
        _LOCAL.convert_low = self._previous
        return False


_CUDA_PLAN_ARENA_LIMIT = 3 << 30
_CUDA_PLAN_MAX_STEP_MACS_LIMIT = 40_000_000_000
_CUDA_HEAVY_PACK_MIN_BYTES = 1 << 30
_CUDA_HEAVY_PACK_MAX_FLOPS = 1_000_000_000
# pack_bytes / flops：每做 1 次浮点运算要搬多少字节的布局流量（读+写各计一次）。
# 与 CPU 侧 ``_HEAVY_PACK_RATIO_LIMIT`` **同形不同值**：绝对判据（≥1 GiB 且 ≤1e9
# FLOPs）漏掉"活干得也多"的病态计划，seq=856（`ambn,cgdh,ekfl,oipj,ce,mo,gi,bdf,
# np,hjl->ak`，形状 `[400,4,1,1],[4,4,9,1],[4,400,400,400],...`）的 CUDA 计划
# pack 8.28 GB、FLOPs 2.10e9、比值 3.95，绝对判据因 `flops > 1e9` 放行。
# 阈值按 CUDA 口径重新标定，**不照搬 CPU 的 1.0**（GPU 的 FLOP/字节比 CPU 高得多，
# 同样一份布局流量相对代价更低）：complex128、语料 arity 6..16、`distill` /
# `distill_curr` 各 8638 条，在"旧三条门放行且 pack >= 1 GiB"的 1734 条里，
# `distill` 最高 0.617，`distill_curr` 中位 1.728 / p90 1.813 / p99 2.101 / 最高
# 2.388；靶子 3.950。3.0 落在空档 (2.388, 3.950) 内：对语料最高值留 1.26×、
# 对靶子留 1.32×。作为对照，CPU 的 1.0 会新拒 `distill_curr` 500 条生产计划
# （pack 2.1–3.1 GB），2.0 仍新拒 30 条；这两族里被实测过的两格在 GPU 上都是
# **好计划**（seq=8513 比值 2.388 → `cuda_dedicated` 1.249 ms vs opt_einsum
# 531.2 ms；seq=7900 比值 2.101 → 1.133 ms vs 338.0 ms），所以阈值必须高于 2.388。
_CUDA_HEAVY_PACK_RATIO_LIMIT = 3.0
_entry_dedicated: Any = None
_failed_dedicated = False
_dedicated_dtypes: tuple[np.dtype, ...] | None = None
_dedicated_dtypes_lock = threading.Lock()


def dedicated_dtypes() -> tuple[np.dtype, ...]:
    """本入口在**本机**可执行的 dtype（首次调用时向原生查一次能力掩码）。

    白名单不是写死的常量：原生 ``qcd_cuda_dedicated_dtypes`` 按运行期 cuBLAS 符号
    是否齐备返回 bit 掩码，这里据此裁剪。缺符号的 dtype 不进白名单，
    ``try_dedicated`` 对它返回 ``None`` 并说明原因（fail open，回落通用路径）。
    库缺失或查询入口缺失时返回空元组 —— 此时本入口本来就不可用。
    """
    global _dedicated_dtypes
    if _dedicated_dtypes is not None:
        return _dedicated_dtypes
    with _dedicated_dtypes_lock:
        if _dedicated_dtypes is None:
            _dedicated_dtypes = _query_dedicated_dtypes()
    return _dedicated_dtypes


def _plan_fallback_reason(dtype: Any, stats: dict[str, int]) -> str | None:
    """Fail open for plans outside the measured A100 dedicated budget.

    Four independent criteria. The two pack ones exist because an absolute byte
    budget alone lets through plans that move gigabytes *and* do the arithmetic
    to hide it:

    * absolute: ``pack_bytes >= 1 GiB`` while ``flops <= 1e9`` — the layout
      traffic dwarfs the work regardless of scale;
    * ratio: ``pack_bytes / flops >= _CUDA_HEAVY_PACK_RATIO_LIMIT`` — the plan
      spends several bytes of layout traffic per FLOP, so it is bandwidth-bound
      even when the absolute FLOPs look large (see the constant for the
      calibration that keeps the two populations apart).

    ``flops == 0`` makes the ratio meaningless (zero-work plan), so only the
    absolute criterion applies there.
    """
    arena_bytes = int(stats.get("plan_arena_bytes", 0))
    max_step_macs = int(stats.get("plan_max_step_macs", 0))
    flops = int(stats.get("plan_flops", 0))
    pack_bytes = int(stats.get("plan_pack_bytes", 0))
    if arena_bytes >= _CUDA_PLAN_ARENA_LIMIT:
        return (
            "plan arena exceeds the measured CUDA dedicated budget "
            f"({arena_bytes} >= {_CUDA_PLAN_ARENA_LIMIT} bytes)")
    if max_step_macs >= _CUDA_PLAN_MAX_STEP_MACS_LIMIT:
        return (
            "single GEMM exceeds the measured CUDA dedicated budget "
            f"({max_step_macs} >= {_CUDA_PLAN_MAX_STEP_MACS_LIMIT} MACs)")
    if pack_bytes >= _CUDA_HEAVY_PACK_MIN_BYTES and flops <= _CUDA_HEAVY_PACK_MAX_FLOPS:
        return (
            "plan is pack-bound on CUDA "
            f"({pack_bytes} pack bytes, {flops} FLOPs)")
    # 比值判据**与绝对底并列**，不是独立生效：单看比值会把极小计划全判死
    # （极小/全 1 张量的 pack/flops 恒在 8–26 且与规模无关，纯调阈值排除不掉）。
    if (flops > 0
            and pack_bytes >= _CUDA_HEAVY_PACK_MIN_BYTES
            and pack_bytes >= _CUDA_HEAVY_PACK_RATIO_LIMIT * flops):
        return (
            "plan pack traffic per FLOP exceeds the CUDA dedicated budget "
            f"(pack/flops = {pack_bytes / flops:.3f} >= "
            f"{_CUDA_HEAVY_PACK_RATIO_LIMIT} bytes per FLOP: "
            f"{pack_bytes} pack bytes, {flops} FLOPs)")
    return None


def _query_dedicated_dtypes() -> tuple[np.dtype, ...]:
    try:
        from ._native import _cuda_library_path
        from .cuda._program import _bind_host_cublas

        # 先绑宿主自己的 libcublas，避免归档的绝对 RUNPATH 拉进第二份（见
        # ``cuda._program._bind_host_cublas`` 的完整说明）。
        _bind_host_cublas()
        library = ctypes.CDLL(str(_cuda_library_path()))
        query = library.qcd_cuda_dedicated_dtypes
    except Exception:  # noqa: BLE001 - 缺库/缺符号即视为入口不可用
        return ()
    query.argtypes = []
    query.restype = ctypes.c_int
    try:
        mask = int(query())
    except Exception:  # noqa: BLE001
        return ()
    return tuple(dtype for dtype in _DEDICATED_DECLARED_DTYPES
                 if mask & (1 << _DEDICATED_DTYPE_IDS[dtype]))


# 与 KUPL 侧同因：dlopen + argtypes 必须是幂等单次的（见 _kernel_kupl._ENTRY_LOCK）。
_ENTRY_LOCK = threading.Lock()


def _function_dedicated():
    global _entry_dedicated, _failed_dedicated
    if _entry_dedicated is not None or _failed_dedicated:
        return _entry_dedicated
    with _ENTRY_LOCK:
        return _function_dedicated_locked()


def _function_dedicated_locked():
    global _entry_dedicated, _failed_dedicated
    if _entry_dedicated is not None or _failed_dedicated:
        return _entry_dedicated
    try:
        from ._native import _cuda_library_path
        from .cuda._program import _bind_host_cublas

        _bind_host_cublas()
        library = ctypes.CDLL(str(_cuda_library_path()))
        entry = library.qcd_cuda_dedicated_apply
    except Exception:  # noqa: BLE001 - 缺库/缺符号时静默回退
        _failed_dedicated = True
        return None
    entry.argtypes = [ctypes.c_void_p, ctypes.c_longlong,
                      ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                      ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    entry.restype = ctypes.c_int
    _entry_dedicated = entry
    return _entry_dedicated


_entry_fused = None
_failed_fused = False


def _function_fused_convert():
    """可选的融合 c128→c64 小 M GEMM 入口（旧归档没有时返回 None）。"""
    global _entry_fused, _failed_fused
    if _entry_fused is not None or _failed_fused:
        return _entry_fused
    with _ENTRY_LOCK:
        if _entry_fused is not None or _failed_fused:
            return _entry_fused
        try:
            from ._native import _cuda_library_path
            from .cuda._program import _bind_host_cublas

            _bind_host_cublas()
            library = ctypes.CDLL(str(_cuda_library_path()))
            entry = getattr(library, "qcd_cuda_fused_c128_gemm", None)
        except Exception:  # noqa: BLE001 - 缺库/缺符号即回落通用路径
            _failed_fused = True
            return None
        if entry is None:
            _failed_fused = True
            return None
        entry.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
                          ctypes.c_void_p]
        entry.restype = ctypes.c_int
        _entry_fused = entry
        return _entry_fused


def fused_c128_to_c64_gemm(a: Any, b: Any, c: Any, m: int, n: int, k: int) -> bool:
    """C[M,N] c64 = A[M,K] c128 @ B[N,K]^T c128；成功返回 True，不支持 False。"""
    entry = _function_fused_convert()
    if entry is None:
        return False
    try:
        status = int(entry(_device_ptr(a), _device_ptr(b), _device_ptr(c),
                           int(m), int(n), int(k), None))
    except Exception:  # noqa: BLE001
        return False
    return status == 0


_entry_basis = None
_failed_basis = False


def _function_batched_basis():
    """可选的 c128 批处理色基收缩入口（旧归档没有时返回 None）。"""
    global _entry_basis, _failed_basis
    if _entry_basis is not None or _failed_basis:
        return _entry_basis
    with _ENTRY_LOCK:
        if _entry_basis is not None or _failed_basis:
            return _entry_basis
        try:
            from ._native import _cuda_library_path
            from .cuda._program import _bind_host_cublas

            _bind_host_cublas()
            library = ctypes.CDLL(str(_cuda_library_path()))
            entry = getattr(library, "qcd_cuda_batched_basis_c128", None)
        except Exception:  # noqa: BLE001 - 缺库/缺符号即回落通用路径
            _failed_basis = True
            return None
        if entry is None:
            _failed_basis = True
            return None
        entry.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_longlong, ctypes.c_longlong,
                          ctypes.c_longlong, ctypes.c_longlong, ctypes.c_void_p]
        entry.restype = ctypes.c_int
        _entry_basis = entry
        return _entry_basis


def batched_basis_c128_contract(a: Any, b: Any, c: Any, batch: int, m: int,
                                n: int, k: int) -> bool:
    """C[n,batch,m] = A[batch,m,k] @ B[n,batch,k]^T（均 c128）；成功 True。"""
    entry = _function_batched_basis()
    if entry is None:
        return False
    try:
        status = int(entry(_device_ptr(a), _device_ptr(b), _device_ptr(c),
                           int(batch), int(m), int(n), int(k), None))
    except Exception:  # noqa: BLE001
        return False
    return status == 0


_entry_inner = None
_failed_inner = False


def _function_inner_contract():
    """可选 c128 重叠内积入口（旧归档没有时返回 None）。"""
    global _entry_inner, _failed_inner
    if _entry_inner is not None or _failed_inner:
        return _entry_inner
    with _ENTRY_LOCK:
        if _entry_inner is not None or _failed_inner:
            return _entry_inner
        try:
            from ._native import _cuda_library_path
            from .cuda._program import _bind_host_cublas

            _bind_host_cublas()
            library = ctypes.CDLL(str(_cuda_library_path()))
            entry = getattr(library, "qcd_cuda_inner_contract_c128", None)
        except Exception:  # noqa: BLE001
            _failed_inner = True
            return None
        if entry is None:
            _failed_inner = True
            return None
        entry.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
                          ctypes.c_void_p]
        entry.restype = ctypes.c_int
        _entry_inner = entry
        return _entry_inner


def inner_c128_contract(a: Any, b: Any, c: Any, rows_a: int, rows_b: int,
                        k: int) -> bool:
    """C[rows_a,rows_b] = A[rows_a,k] @ B[rows_b,k]^T（c128 row-major）；成功 True。"""
    entry = _function_inner_contract()
    if entry is None:
        return False
    try:
        status = int(entry(_device_ptr(a), _device_ptr(b), _device_ptr(c),
                           int(rows_a), int(rows_b), int(k), None))
    except Exception:  # noqa: BLE001
        return False
    return status == 0


def _is_torch_like(operand: Any) -> bool:
    """torch.Tensor（DTK 的 CUDA 兼容层下 `torch.cuda` 就是 DCU）。"""
    return hasattr(operand, "data_ptr") and not hasattr(operand, "ctypes")


def _device_ptr(operand: Any) -> int:
    """设备指针：cupy 走 `.data.ptr`，torch 走 `.data_ptr()`。"""
    if _is_torch_like(operand):
        return int(operand.data_ptr())
    return int(operand.data.ptr)


def _torch_dtype(value: Any) -> Any:
    """numpy dtype → 同名 torch dtype（``complex64`` / ``float32`` 这两个转换档）。"""
    import torch
    return getattr(torch, str(np.dtype(value)))


def try_dedicated(subscripts: Any, operands: Sequence[Any], out: Any = None,
                  *, optimize: str = "auto") -> Any:
    """把一次多算子收缩按下发前的固定步表交给 CUDA 原生执行；否则返回 ``None``。

    与 ``try_topology_apply`` 同一契约（fail-open、失败记录 ``LAST_FAILURE``、
    绝不抛异常），区别只在原生吃的是**已展开的 GEMM 步表**：Python 只付一次
    规划 + 编码成本（与 KUPL 侧共用 ``_kernel_kupl`` 的缓存），执行期没有逐步骤
    的 Python 调度。

    ``optimize`` 默认 ``"auto"``，与 ``_kernel_kupl.try_dedicated`` 及
    ``_dedicated_plan`` 的文档口径一致：在 auto / greedy 两条计划里按步表 FLOPs
    择优。默认值曾是 ``"greedy"``，实测语料 8%（dim=8 抽 100 条）的式子因此多做
    1.05–4.48× 乘加（全表 1.86×），且与 KUPL 侧缓存键错开、规划要跑两遍。

    dtype 契约：``float32`` / ``float64`` / ``complex64`` / ``complex128``（原生分别
    走 cublasSgemm / Dgemm / Cgemm / Zgemm）。其余 dtype 直接返回 ``None`` 并记录
    原因 —— **不做隐式降精度**。

    在 :func:`convert_to` 上下文里（``mixed`` 的低精度段）：操作数仍是双精度，原生
    按 ``plan_dtype``（c64/f32）规划与执行，并在 pack 时逐元素窄化；返回值写回源
    dtype。见 ``_CONVERT_DTYPE_IDS``。
    """
    LAST_INFO.clear()
    if not enabled() or not isinstance(subscripts, str):
        return _fail("kernel disabled (PYQCD_EINSUM_KERNEL_CUDA = 0, or library missing)")
    operands = list(operands)
    if not operands:
        return _fail("no operands")
    torch_ops = [_is_torch_like(operand) for operand in operands]
    if any(torch_ops) and not all(torch_ops):
        return _fail("mixed cupy/torch operands are not supported")
    use_torch = bool(torch_ops) and all(torch_ops)
    if not use_torch:
        try:
            import cupy
        except ImportError:
            return _fail("cupy is not installed")
        if any(not isinstance(operand, cupy.ndarray) for operand in operands):
            return _fail("operands must be cupy arrays")
    def _np_dtype(value: Any) -> np.dtype:
        """torch dtype → numpy dtype（`np.dtype(torch.complex128)` 会抛 TypeError）。"""
        if use_torch:
            return np.dtype(str(value).replace("torch.", ""))
        return np.dtype(value)

    dtype = _np_dtype(operands[0].dtype)
    if any(_np_dtype(operand.dtype) != dtype for operand in operands[1:]):
        return _fail("mixed operand dtypes are not supported by the native path")
    convert_low = getattr(_LOCAL, "convert_low", None)
    if convert_low is not None:
        plan_dtype = np.dtype(convert_low)
        call_dtype_id = _CONVERT_DTYPE_IDS.get((dtype, plan_dtype))
        if call_dtype_id is None:
            return _fail(f"no native conversion path for {dtype} -> {plan_dtype}")
    else:
        plan_dtype = dtype
        call_dtype_id = _DEDICATED_DTYPE_IDS.get(dtype)
    from . import _kernel_kupl

    optimize = _kernel_kupl._effective_dedicated_optimizer(optimize)
    shapes = tuple(tuple(int(extent) for extent in operand.shape) for operand in operands)
    if use_torch:
        if any(not operand.is_contiguous() for operand in operands):
            return _fail("dedicated kernel requires C-contiguous operands")
    elif any(not operand.flags['C_CONTIGUOUS'] for operand in operands):
        return _fail("dedicated kernel requires C-contiguous operands")
    negative_key = _kernel_kupl._negative_cache_key(
        subscripts, shapes, dtype, optimize, "cuda_dedicated")
    cached_unsupported = _kernel_kupl._cached_unsupported(negative_key)
    if cached_unsupported is not None:
        return _fail(*cached_unsupported)
    # 转换模式下**执行**的是低精度那份计划，白名单要按 plan_dtype 查（cuBLAS 缺
    # Cgemm 时 c128->c64 照样跑不了，尽管 c128 自己可用）。
    supported_dtypes = dedicated_dtypes()
    if plan_dtype not in supported_dtypes:
        supported = ", ".join(str(item) for item in supported_dtypes) or "none"
        reason = (
            f"dtype {plan_dtype} has no dedicated step-table path on this machine "
            f"(supported: {supported}); no implicit downcast is performed")
        _kernel_kupl._negative_cache_store(negative_key, reason, 4)
        return _fail(reason, 4)
    entry = _function_dedicated()
    if entry is None:
        return _fail("qcd_cuda_dedicated_apply is not exported by the archive")

    # 步表生成端只有一份（KUPL 侧纯 Python 编码器），这里直接复用它的缓存。
    try:
        cached = _kernel_kupl._dedicated_cached(
            subscripts, shapes, plan_dtype, optimize, "cuda")
    except Exception as error:  # noqa: BLE001 - 规划失败也一律回落，绝不抛给调用方
        return _fail(f"step-table planning failed: {type(error).__name__}: {error}")
    if cached is None:
        return _fail("the contraction path is not expressible as a fixed step table")
    # KUPL 侧缓存返回 4 元组 (plan, output_shape, plan_buffer, plan_flops)；
    # 按 3 元组解包会抛 ValueError（在 try 之外，不会被吞成回落）。
    plan, output_shape, plan_buffer, plan_flops = cached
    from . import _kernel_kupl

    stats = _kernel_kupl._plan_statistics(plan)
    plan_gate = _plan_fallback_reason(plan_dtype, stats)
    if plan_gate is not None and not _kernel_kupl.plan_gate_bypassed():
        _kernel_kupl._negative_cache_store(negative_key, plan_gate, 4)
        return _fail(plan_gate, 4)

    if convert_low is not None:
        # 转换模式：原生写的是**计算** dtype 的元素，拿高精度 out 直接接会按窄宽度
        # 写入（越界/脏数据）。先校验调用方的 out，再接进低精度缓冲，返回前写回。
        if out is not None:
            if use_torch:
                if not _is_torch_like(out):
                    return _fail("out must be a torch tensor when operands are")
                if str(out.dtype) != str(operands[0].dtype):
                    return _fail(
                        f"out dtype {out.dtype} does not match operand dtype {dtype}")
                if tuple(output_shape) != tuple(out.shape) or not out.is_contiguous():
                    return _fail("out shape/buffer does not match the plan")
                if out.device != operands[0].device:
                    return _fail("out must live on the same CUDA device as the operands")
            else:
                if not isinstance(out, cupy.ndarray):
                    return _fail("out must be a cupy array")
                if np.dtype(out.dtype) != dtype:
                    return _fail(
                        f"out dtype {out.dtype} does not match operand dtype {dtype}")
                if tuple(output_shape) != tuple(out.shape):
                    return _fail(
                        f"out shape {out.shape} does not match plan shape {output_shape}")
                if not out.flags['C_CONTIGUOUS']:
                    return _fail("out buffer must be C-contiguous")
                if int(out.device.id) != int(operands[0].device.id):
                    return _fail("out must live on the same CUDA device as the operands")
        if use_torch:
            import torch
            output = torch.empty(output_shape, dtype=_torch_dtype(plan_dtype),
                                 device=operands[0].device)
        else:
            output = cupy.empty(output_shape, dtype=plan_dtype)
    elif out is None:
        if use_torch:
            import torch
            output = torch.empty(output_shape, dtype=operands[0].dtype,
                                 device=operands[0].device)
        else:
            output = cupy.empty(output_shape, dtype=dtype)
    elif use_torch:
        if not _is_torch_like(out):
            return _fail("out must be a torch tensor when operands are")
        if str(out.dtype) != str(operands[0].dtype):
            return _fail(f"out dtype {out.dtype} does not match operand dtype {dtype}")
        if tuple(output_shape) != tuple(out.shape) or not out.is_contiguous():
            return _fail("out shape/buffer does not match the plan")
        if out.device != operands[0].device:
            return _fail("out must live on the same CUDA device as the operands")
        output = out
    else:
        if not isinstance(out, cupy.ndarray):
            return _fail("out must be a cupy array")
        if np.dtype(out.dtype) != dtype:
            return _fail(f"out dtype {out.dtype} does not match operand dtype {dtype}")
        if tuple(output_shape) != tuple(out.shape):
            return _fail(f"out shape {out.shape} does not match plan shape {output_shape}")
        if not out.flags['C_CONTIGUOUS']:
            return _fail("out buffer must be C-contiguous")
        if int(out.device.id) != int(operands[0].device.id):
            return _fail("out must live on the same CUDA device as the operands")
        output = out

    pointers = (ctypes.c_void_p * len(operands))(
        *[_device_ptr(operand) for operand in operands])
    try:
        status = int(entry(ctypes.addressof(plan_buffer), len(plan), pointers,
                           len(operands), _device_ptr(output),
                           int(call_dtype_id), None))
    except Exception as error:  # noqa: BLE001 - 失败即回落，绝不抛给调用方
        status = getattr(error, "status", None)
        reason = f"dedicated execution unavailable: {type(error).__name__}: {error}"
        if status == 4:
            _kernel_kupl._negative_cache_store(negative_key, reason, 4)
        return _fail(reason, status)
    if status != 0:
        reason = ("the step table or this machine's cuBLAS capability is outside "
                  "the CUDA executor's range" if status == 4
                  else "invalid arguments or an internal error")
        full_reason = f"dedicated kernel returned status {status} ({reason})"
        if status == 4:
            _kernel_kupl._negative_cache_store(negative_key, full_reason, 4)
        return _fail(full_reason, status)
    LAST_INFO.update(
        path="cuda_dedicated",
        equation=''.join(subscripts.split()),
        dtype=str(dtype),
        dtype_id=int(call_dtype_id),
        n_operands=len(operands),
        plan_bytes=len(plan),
        plan_flops=plan_flops,
        plan_max_intermediate=stats["plan_max_intermediate"],
        plan_pack_bytes=stats["plan_pack_bytes"],
        plan_arena_bytes=stats["plan_arena_bytes"],
        plan_max_step_macs=stats["plan_max_step_macs"],
        optimize=optimize,
        output_shape=tuple(output_shape),
        out="allocated" if out is None else "provided",
    )
    if plan_gate is not None:
        # 门槛被旁路（强制内核 / --tune）：跑是跑了，但事实要留下。
        LAST_INFO["budget_gate"] = plan_gate
        LAST_INFO["budget_gate_bypassed"] = True
    if convert_low is not None:
        if use_torch:
            converted = output.to(operands[0].dtype)
        else:
            converted = output.astype(dtype)
        del output
        if out is not None:
            out[...] = converted
            return out
        return converted
    return output
