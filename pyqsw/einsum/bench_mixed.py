"""``mixed`` 内核与 ``opt_einsum`` 的对照基准（CPU / DCU 通用）。

用法::

    python -m pyqsw.einsum.bench_mixed --case production --rounds 5
    python -m pyqsw.einsum.bench_mixed --case user13 --rounds 5 --json out.json
    python -m pyqsw.einsum.bench_mixed --memory            # 每配置一个子进程量峰值

为什么单独一个模块
------------------
``python -m pyqsw.einsum.test`` 是**单方程验证**的唯一入口，但它按固定网格 tune，
不专门回答"``mixed`` 对 ``opt_einsum`` 在同一实例上快多少、省多少内存"。本模块只做
这一件事，并且两个口径都按仓库的测量纪律执行：

* **计时**：同一进程内**交错**执行各配置（A/B/A/B…），预热后取**每格最小值**；
  不做"先测完 A 再测 B"的分段计时——那会把机器漂移直接变成倍率；
* **峰值内存**：每个配置**单独子进程**（父进程负责起进程与汇总），进程内先建好
  操作数再 ``reset_peak_memory()``，因此读数只包含"开始收缩之后"的增长。

前四个是仓库里已有的生产/趋势口径（`distill6s` 仅趋势探针）；最后五个是
**缩尺**格点 QCD 结构套件（非生产性能口径）：

=============  =========================================================
``production``  ``ambn,cgdh,ekfl,oipj,ce,mo,gi,bdf,np,hjl->ak``，形状即
                ``docs/einsum_production_optimization_20261112.md`` 的
                10 算子生产方程（2.56e8 元素 / 4.1 GiB c128）：**输入主导**
``user13``      ``agbh,cmdn,eqfr,ospt,ikjl,ce,mo,gi,kq,bdf,np,hj,lrt->as``，
                形状取 ``--scene distill`` 的角色反推（``shapes_from_corpus``）
``distill6``    16 算子、形状逐字取自 ``distill_tensor_shapes("6peram")``
                （即 ``refer/sush/sush-einsum.py:377-401``）：输入 199 MB、
                最大中间体 768 MB，**中间体主导**
``distill6s``   同结构的 Nev=50 档，仅作中间体主导区间的**趋势探针**，
                不得当生产结论（生产档是 ``distill6``）
``spin2_c2`` / ``spin2_c3`` / ``flowed_seq`` / ``basis_vertex`` / ``corr_overlap``
                格点 QCD 常用方程结构套件（**缩尺**形状，见 §13.17）：
                spin2 收缩、flowed sequential perambulator、Wilson basis 变换、
                两点关联内积；仅作结构与趋势验证
=============  =========================================================
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

__all__ = ["CASES", "main", "run_case"]

#: 两个基准实例：方程 + 形状（与 ``_bench_scene``/语料同源，不在这里另造尺寸）。
CASES: dict[str, tuple[str, list[tuple[int, int]] | list[tuple]]] = {}

_Production = (
    "ambn,cgdh,ekfl,oipj,ce,mo,gi,bdf,np,hjl->ak",
    [(400, 4, 1, 1), (4, 4, 9, 1), (4, 400, 400, 400), (4, 4, 9, 9),
     (4, 4), (4, 4), (4, 4), (1, 9, 400), (1, 9), (1, 9, 400)],
)
_User13 = (
    "agbh,cmdn,eqfr,ospt,ikjl,ce,mo,gi,kq,bdf,np,hj,lrt->as",
    [(50, 4, 40, 40), (4, 4, 5, 40), (4, 4, 50, 5), (4, 50, 5, 50),
     (4, 4, 5, 40), (4, 4), (4, 4), (4, 4), (4, 4), (40, 5, 50),
     (40, 5), (40, 5), (40, 5, 50)],
)
#: 6 传播子蒸馏结构的**中间体主导**实例：6 peram + 4 gamma + 4 VVV + 2 VDV
#: （形状逐字取自 ``_bench_scene.distill_tensor_shapes("6peram")``）。
#: 输入 1.30e7 元素（199 MB c128），dp 下最大中间体 **4.80e7 元素（768 MB）**
#: —— 中间体是输入的 3.9 倍，正是 `mixed` 该赢的那一类。
_Distill6 = (
    "st ab,st cd,st ef,st gh,st ij,st kl,st,st,st,st,"
    "maci,mbdj,megk,mfhl,mij,mkl->st".replace(" ", ""),
    [(4, 4, 100, 100)] * 6 + [(4, 4)] * 4 + [(3, 100, 100, 100)] * 4
    + [(3, 100, 100)] * 2,
)
CASES["distill6"] = _Distill6           # type: ignore[assignment]
#: 同结构的 **0.5 倍规模**探针（Nev=50）：只用于"中间体主导区间"的趋势判断，
#: 按仓库性能口径**不得**当生产结论（生产档是 ``distill6``）。
_Distill6S = (
    "st ab,st cd,st ef,st gh,st ij,st kl,st,st,st,st,"
    "maci,mbdj,megk,mfhl,mij,mkl->st".replace(" ", ""),
    [(4, 4, 50, 50)] * 6 + [(4, 4)] * 4 + [(3, 50, 50, 50)] * 4
    + [(3, 50, 50)] * 2,
)
CASES["distill6s"] = _Distill6S
#: 格点 QCD 常用方程结构套件（**缩尺**形状，用于结构/正确性与趋势验证；不是生产性能口径）。
#: 来自 refer/donghx Gradient_Flow_GluonPDF 的 spin2 C2/C3、flowed sequential peram、
#: Wilson basis transform 与两点关联内积；完整结果见 logs/v20261215.txt §13.17。
_SPIN2_C2 = (
    "eofp,ambn,cgdh,ce,mo,Mbdf,Mnph,Pga->PM",
    [(4, 4, 32, 32), (4, 4, 32, 32), (4, 4, 32, 32), (4, 4), (4, 4),
     (9, 32, 32, 32), (9, 32, 32, 32), (2, 4, 4)],
)
_SPIN2_C3 = (
    "eifj,rgbh,uospl,ce,gi,Mbdf,Mhjl,Psr->McdPuop",
    [(4, 4, 32, 32), (2, 4, 32, 32), (1, 4, 2, 2, 32), (4, 4), (4, 4),
     (9, 32, 32, 32), (9, 32, 32, 32), (2, 2, 2)],
)
_FLOWED_SEQ = ("tSLnp,tambn->SLpamb",
               [(6, 2, 21, 64, 64), (6, 4, 4, 32, 64)])
_BASIS_VERTEX = ("zyxcd,nzyxd->nzyxc",
                 [(16, 16, 16, 3, 3), (400, 16, 16, 16, 3)])
_CORR_OVERLAP = ("nzyxc,mzyxc->nm",
                 [(64, 16, 8, 8, 3), (64, 16, 8, 8, 3)])

CASES["production"] = _Production       # type: ignore[assignment]
CASES["user13"] = _User13               # type: ignore[assignment]
CASES["spin2_c2"] = _SPIN2_C2           # type: ignore[assignment]
CASES["spin2_c3"] = _SPIN2_C3           # type: ignore[assignment]
CASES["flowed_seq"] = _FLOWED_SEQ       # type: ignore[assignment]
CASES["basis_vertex"] = _BASIS_VERTEX   # type: ignore[assignment]
CASES["corr_overlap"] = _CORR_OVERLAP   # type: ignore[assignment]

#: 参与对照的配置：(标签, 调用)。只允许 ``pyqsw`` 的强制值与 ``opt_einsum`` 的优化器名。
_PYQCD_CONFIGS = (
    ("pyqsw:generic:dp", dict(kernel_force="generic", optimize="dp")),
    ("pyqsw:dedicated:dp", dict(kernel_force="dedicated", optimize="dp")),
    ("mixed:auto:dp", dict(kernel_force="mixed", optimize="dp")),
    ("mixed:auto:greedy", dict(kernel_force="mixed", optimize="greedy")),
    ("mixed:auto:branch_1", dict(kernel_force="mixed", optimize="branch_1")),
    ("mixed:auto:branch_2", dict(kernel_force="mixed", optimize="branch_2")),
)
#: ``optimal`` 对 13 算子方程是 4^n 级穷举（分钟量级），不作为缺省对照；
#: 需要时用 ``--opt-orders optimal`` 显式打开。
_OPT_EINSUM_ORDERS = ("greedy", "dp")


def _build(case: str, dtype: str = "complex128", seed: int = 20261214,
           backend: str = "numpy"):
    import numpy as np

    equation, shapes = CASES[case]
    rng = np.random.default_rng(seed)
    complex_dtype = "complex" in dtype
    operands = []
    for shape in shapes:
        shape = tuple(int(x) for x in shape)
        data = rng.standard_normal(shape)
        if complex_dtype:
            data = data + 1j * rng.standard_normal(shape)
        operands.append(np.asarray(data, dtype=dtype))
    if backend == "torch":
        import torch
        operands = [torch.as_tensor(op, device="cuda") for op in operands]
    elif backend == "cupy":
        import cupy as cp
        operands = [cp.asarray(op) for op in operands]
    return equation, operands


def _sync(backend: str) -> None:
    """GPU 后端必须同步再读时钟：torch/hipBLAS 是异步下发，不同步的耗时是**下发时间**。"""
    if backend == "torch":
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elif backend == "cupy":
        import cupy as cp
        cp.cuda.Device().synchronize()


def _timed(call, rounds: int) -> list[float]:
    call()                                  # 预热：首调含规划与原生库绑定
    samples = []
    for _ in range(rounds):
        started = time.perf_counter()
        call()
        samples.append(time.perf_counter() - started)
    return samples


def run_case(case: str, rounds: int = 5, dtype: str = "complex128",
             skip_opt_einsum: bool = False, backend: str = "numpy",
             skip_dedicated: bool = False,
             pyqsw_orders: Sequence[str] = (),
             opt_orders: Sequence[str] = _OPT_EINSUM_ORDERS) -> dict[str, Any]:
    """交错计时一个实例：返回每配置的最小/中位耗时与相对倍率。"""
    import pyqsw.einsum as pe

    equation, operands = _build(case, dtype, backend=backend)
    calls: list[tuple[str, Any]] = []
    for label, kwargs in _PYQCD_CONFIGS:
        if skip_dedicated and label.startswith("pyqsw:dedicated"):
            continue        # 16 算子上 KUPL dedicated 会拖到分钟级，且与本对照无关
        if pyqsw_orders and label.rsplit(":", 1)[-1] not in pyqsw_orders:
            continue        # 只保留指定 optimization 叶子（高元数上 dp/optimal 是分钟级）
        calls.append((label, lambda kw=kwargs: pe.contract(equation, *operands, **kw)))
    if not skip_opt_einsum:
        import opt_einsum as oe
        for order in opt_orders:
            calls.append((f"opt_einsum:{order}",
                          lambda order=order: oe.contract(equation, *operands,
                                                          optimize=order)))
        # opt_einsum 的"最佳配置"还包括预编译表达式（规划只做一次）。它的规划对
        # 13 算子方程是分钟级，拿逐次重规划的耗时当参照会把计划开销算成执行差距。
        expression = oe.contract_expression(equation, *[op.shape for op in operands],
                                            optimize=opt_orders[-1])
        calls.append(("opt_einsum:expression",
                      lambda: expression(*operands)))
    # 预热全部配置（含参照），避免把首调规划算进任何一格；跑不成的配置如实剔除
    # （例如 torch 后端下 pyqsw 的 KUPL dedicated 只收 numpy 数组）。
    unavailable: dict[str, str] = {}
    usable: list[tuple[str, Any]] = []
    for label, call in calls:
        try:
            call()
        except Exception as error:                      # noqa: BLE001
            unavailable[label] = f"{type(error).__name__}: {error}".splitlines()[0]
        else:
            usable.append((label, call))
    calls = usable

    samples: dict[str, list[float]] = {label: [] for label, _ in calls}
    for _ in range(rounds):
        for label, call in calls:
            _sync(backend)                       # 上一格留在队列里的核先跑完
            started = time.perf_counter()
            call()
            _sync(backend)                       # 只计"真算完"的时间
            samples[label].append(time.perf_counter() - started)

    best = {label: min(values) for label, values in samples.items()}
    median = {label: statistics.median(values) for label, values in samples.items()}
    reference = min((value for label, value in best.items()
                     if label.startswith("opt_einsum:")), default=None)
    mixed = min((value for label, value in best.items() if label.startswith("mixed:")),
                default=None)
    return {
        "case": case,
        "backend": backend,
        "unavailable": unavailable,
        "equation": equation,
        "shapes": [list(op.shape) for op in operands],
        "dtype": dtype,
        "rounds": rounds,
        "best_s": best,
        "median_s": median,
        "opt_einsum_best_s": reference,
        "mixed_best_s": mixed,
        "speedup_vs_opt_einsum": (reference / mixed) if reference and mixed else None,
    }


def _memory_one(case: str, label: str, dtype: str, backend: str = "numpy") -> dict[str, Any]:
    """子进程入口：建操作数 → 立基线 → 跑一次 → 读峰值增量。"""
    import pyqsw.einsum as pe
    from . import _memory

    equation, operands = _build(case, dtype, backend=backend)
    call = dict(_PYQCD_CONFIGS).get(label)
    if call is None:
        if not label.startswith("opt_einsum:"):
            raise SystemExit(f"unknown config {label!r}")
        import opt_einsum as oe
        order = label.split(":", 1)[1]
        fn = lambda: oe.contract(equation, *operands, optimize=order)  # noqa: E731
    else:
        fn = lambda: pe.contract(equation, *operands, **call)          # noqa: E731
    _memory.memory_probe_available()
    _memory.reset_peak_memory()
    fn()
    _sync(backend)
    peak = _memory.peak_memory_mb()
    _memory.release_memory()
    return {"label": label, "peak_mb": float(peak)}


def run_memory(case: str, dtype: str, labels: Sequence[str],
               backend: str = "numpy") -> dict[str, Any]:
    """逐配置起子进程量峰值内存，返回 ``{label: MiB}`` 与相对 ``opt_einsum`` 的比例。"""
    results: dict[str, Any] = {}
    for label in labels:
        completed = subprocess.run(
            [sys.executable, "-m", "pyqsw.einsum.bench_mixed", "--memory-child",
             case, label, dtype, backend],
            capture_output=True, text=True, timeout=3600)
        if completed.returncode != 0:
            results[label] = {"error": (completed.stderr or "").strip().splitlines()[-1:]
                              }
            continue
        results[label] = json.loads(completed.stdout.strip().splitlines()[-1])
    reference = min((entry["peak_mb"] for label, entry in results.items()
                     if label.startswith("opt_einsum:") and "peak_mb" in entry),
                    default=None)
    for entry in results.values():
        if reference and "peak_mb" in entry:
            entry["ratio_vs_opt_einsum"] = entry["peak_mb"] / reference
    return {"case": case, "dtype": dtype, "configs": results,
            "opt_einsum_reference_mb": reference}


def _print_timing(report: dict[str, Any], args: Any) -> None:
    """打印计时表（内存阶段之前调用，避免长时间静默）。"""
    print(f"case={args.case}  dtype={args.dtype}  backend={args.backend}"
          f"  rounds={args.rounds}", flush=True)
    print(f"  equation: {report['equation']}", flush=True)
    for label in sorted(report["best_s"]):
        print(f"  {label:<24s} best={report['best_s'][label]:9.3f} s"
              f"  median={report['median_s'][label]:9.3f} s", flush=True)
    for label, reason in report.get("unavailable", {}).items():
        print(f"  {label:<24s} SKIPPED ({reason})", flush=True)
    ratio = report["speedup_vs_opt_einsum"]
    if ratio:
        print(f"  mixed vs opt_einsum: {ratio:.2f}x", flush=True)


def main(argv: list[str] | None = None) -> int:
    # 基准自身不开画像与自动 tune：否则每个配置首次 contract() 会先跑一整轮 tune
    # （production 上就是 36 组 × 4.1 GiB 操作数，基准变成 tune 演练）。调用方
    # 显式设了这些环境变量时 setdefault 不覆盖。
    os.environ.setdefault("PYQCD_EINSUM_PROFILE", "0")
    os.environ.setdefault("PYQCD_EINSUM_AUTOTUNE", "0")
    os.environ.setdefault("PYQCD_EINSUM_NOTICE", "0")
    parser = argparse.ArgumentParser(
        prog="python -m pyqsw.einsum.bench_mixed",
        description="mixed 内核 vs opt_einsum：交错计时 + 子进程峰值内存。")
    parser.add_argument("--case", default="production", choices=sorted(CASES))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--dtype", default="complex128",
                        choices=("complex128", "float64"))
    parser.add_argument("--backend", default="numpy",
                        choices=("numpy", "torch", "cupy"),
                        help="操作数后端；DCU 用 torch（venv-torch）或 cupy")
    parser.add_argument("--json", default=None, help="结果落盘路径")
    parser.add_argument("--skip-opt-einsum", action="store_true")
    parser.add_argument("--pyqsw-orders", nargs="+", default=[],
                        help="只跑这些 optimize 叶子的 pyqsw 配置（缺省全跑）")
    parser.add_argument("--skip-dedicated", action="store_true",
                        help="跳过 pyqsw:dedicated（高元数通用链上会慢到分钟级）")
    parser.add_argument("--memory", action="store_true", help="额外跑峰值内存对照")
    parser.add_argument("--opt-orders", nargs="+", default=list(_OPT_EINSUM_ORDERS),
                        help="opt_einsum 对照的优化器（缺省 greedy dp）")
    parser.add_argument("--memory-child", nargs=4, metavar=("CASE", "LABEL", "DTYPE", "BACKEND"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.memory_child:
        case, label, dtype, backend = args.memory_child
        print(json.dumps(_memory_one(case, label, dtype, backend)))
        return 0

    report = run_case(args.case, rounds=args.rounds, dtype=args.dtype,
                      skip_opt_einsum=args.skip_opt_einsum,
                      opt_orders=tuple(args.opt_orders), backend=args.backend,
                      skip_dedicated=args.skip_dedicated,
                      pyqsw_orders=tuple(args.pyqsw_orders))
    # 先打计时表再跑内存对照：内存阶段是"每个配置一个新进程"，各自重建 4.1 GB
    # 操作数并 H2D（production 实例实测数分钟），把它放在打印之前会让整段静默。
    _print_timing(report, args)
    if args.memory:
        labels = [label for label, _ in _PYQCD_CONFIGS]
        if not args.skip_opt_einsum:
            labels.extend(f"opt_einsum:{order}" for order in args.opt_orders)
        report["memory"] = run_memory(args.case, args.dtype, labels,
                                      backend=args.backend)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print(f"  json -> {os.path.abspath(args.json)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
