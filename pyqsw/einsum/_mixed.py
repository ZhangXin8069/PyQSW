"""``mixed`` 内核：双精度调用的「单拎外层 + 降精度主体」分段收缩。

为什么需要
----------
双精度（``complex128`` / ``float64``）的收缩里，**绝大部分 FLOPs 与中间体**都发生在
与最终输出无关的那一大段上：把这段降一档精度（``complex64`` / ``float32``）跑，
BLAS 吞吐约翻倍、中间体字节减半；真正与输出相关的最后一步仍然留在双精度。
本模块实现这条路线，并把它做成 :data:`pyqsw.einsum._kernel_force.KERNEL_LABELS`
里的强制内核 ``mixed``。

分段定义
--------
给定 ``T0,...,Tn-1 -> O``，选被单拎出来的操作数集合 ``S``，其余为 ``R``：

.. code-block:: text

    B = labels(S) ∩ labels(R)            # 边界标签
    L = B ∪ (O ∩ labels(R))              # 中间输出
    rest  : R        -> L                # 低精度
    final : S , L    -> O                # 双精度

``mid = cast(contract(rest, cast(R, low)), high)``，再 ``contract(final, S…, mid)``。
题面示例 ``agbh,cmdn,eqfr,ospt,ikjl,ce,mo,gi,kq,bdf,np,hj,lrt->as`` 在
``S = {agbh}`` 上给出 ``L = gbhs``，即 ``["cmdn,…,lrt->gbhs", "agbh,gbhs->as"]``。

两种执行模式（互为镜像）
------------------------
``outsider``（把 ``S`` 留到最后）与 ``prefix``（先算 ``S``）。``prefix`` 的要点是
**``S`` 里的大输入完全不 cast**：它先在双精度跑出中间体 ``T``，再让 ``T`` 与其余
小算子一起降到低精度。代价模型
``estimate = cost_double + ratio·cost_single + cast_flops + FLOP_PER_BYTE × 转置拷贝流量``
（``cast_flops = 元素数 × 24 B × FLOP_PER_BYTE``，按本机带宽/算力标定；流量项来自
:func:`_plan_copy_traffic`）在两者间择优；时间估计落在最优值 10% 邻域内时改取
**内存更小**的切分。两者都没有收益时 ``mode="declined"``——**按双精度直跑、一个元素
不降精度**（早期"整式低精度"的退化是纯亏）。

怎么挑 ``S``（智能匹配）
------------------------
1. 逐候选（单算子 + 两两组合，受 :data:`MAX_PAIR_CANDIDATES` 限制）先做**零规划**的
   中间体估计：``|L|`` 由标签尺寸直接乘出来，超过 ``max_input_elements`` 的直接淘汰
   ——中间体比输入还大的切分不可能省内存。
2. 剩下的按 ``|L|`` 升序取前 :data:`PLAN_CANDIDATES` 个，才真正调
   :func:`pyqsw.einsum.contract_path` 拿 ``opt_cost`` / ``largest_intermediate``。
3. 估计 ``cost ≈ ratio·cost(rest) + cost(final) + cast_flops + 拷贝流量项``（``ratio``
   是低/双精度实测比，默认 0.5；流量项计输入进入 ``tensordot`` 及中间结果所需的
   整块转置拷贝，单位字节折算成 flops），取最小者；只有当它 **严格低于**整式双精度
   代价（``< (1 - MIN_GAIN)·full_proxy``）时才采用，否则**弃权**
   （``mode="declined"``，按双精度直跑、与 ``generic`` 逐位一致）。
4. 选择结果按 ``(方程, 形状, optimize)`` 缓存（:func:`plan_mixed`），热路径不做重复规划；
5. 候选先做**零规划预筛**（两种模式的中间体大小都能由标签尺寸直接乘出），只对前
   ``PLAN_CANDIDATES`` 个真调 ``contract_path``——16 算子时把分钟级规划压到 0.1 s；
   小元数（≤12）方程额外保留**全部单算子候选**（预筛按中间体排序会漏掉"中间体稍大
   但让主体避开大张量拷贝"的切分，如 `production` 的 prefix `pick=(7)`）。

精度
----
中间量是单精度，其舍入是 ``eps32 ≈ 6e-8`` 量级；最终相对 diff-norm 的**物理下限**
由它决定（随机误差按 √N 增长），实测在 1e-7~1e-6 量级。要 1e-9 需要 hi/lo 补偿
（2–3 次单精度 GEMM），会把本条路线的 2× 加速全部吃掉——因此本模块**不**做补偿，
精度如实由 :data:`LAST_MIXED` 记录，不声称 1e-9。需要机器精度时设
``PYQCD_EINSUM_MIXED_PRECISION=double``（低精度段不降档，仅保留切分/分块/快速执行器：
distill6 rel 2.15e-15、仍 ~22–24× / 峰值 ~0.23–0.25×，production 3.15× / 0.026×；`LAST_MIXED['precision']='double'`）。

分块低精度段（内存）
--------------------
中间体主导的收缩里低精度段的**最大中间体**可以远大于输入（`distill6` c64 下 384 MB
vs 输入 99 MB），于是峰值内存反而不如 opt_einsum（其执行器复用缓冲）。当低精度段
计划的最大中间体超过 :data:`BLOCK_TRIGGER_BYTES` 时，:func:`block_plan` 挑出一组
标签把它们**固定成标量**（对每个取值跑一遍剩余方程，写进输出切片）：把
那 4 个 366 MiB 级中间体按标签切成小块逐个算——求和是精确的划分，只改变舍入顺序。
实测 `distill6`：峰值 2292 → 301 MB（dedicated 低精度段）/ 1632 → 246 MB（generic），
时间基本不变（`BLOCK_TARGET_CHUNKS=16`：`('s','t')` 16 块）。开关：
``PYQCD_EINSUM_MIXED_BLOCK``（``auto`` 缺省 / ``off`` / ``on``），支持 numpy / torch /
cupy；GPU 家族用 ``BLOCK_GPU_TARGET_CHUNKS=4``，`plan_score` 按拷贝流量选标签
（DCU `distill6` 终稿 auto 2.43×/0.433×、off 2.38×/0.873×）。

GPU 输入主导融合首步（2026-12-15，§13.19）
----------------------------------------
当低精度段在 GPU 上含唯一巨大操作数（≥ ``FUSED_GPU_MIN_ELEMENTS=1<<26``，且收缩路径
首步满足 ``Out=free(A)+free(B)``、缩并轴为两侧末尾连续轴、free(A) 元素数 M≤16
（如 `production` 的 `hjl,ekfl->hjekf`，M=9,N=640000,K=400）时，
:func:`_fused_gpu_first_step` 调用 CUDA 导出符号 ``qcd_cuda_fused_c128_gemm``（c128→c64
小 M 转置 B GEMM：直接读 4.1 GB 大张量一次、shared 内边读边窄化，无整份 c64 cast
副本）。首步输出超过 ``FUSED_SPLIT_TARGET_ELEMENTS=2_000_000`` 时沿 huge 操作数最外
自由轴分块（production 的 `e` 轴 4 块），逐块剩余小方程求和；峰值从单块 0.5003×
降到 0.4976×、时间 0.010 s = 2.36×（opt best 0.024 s）、rel 6.45e-7。触发信息记在
``LAST_MIXED['fused_convert_gemm']``（含 `plan_optimize`；请求的 optimize 首步不含
huge 操作数时回退 greedy fused 首步/余式，兼容默认 mixed+dp）；不匹配/无原生符号/CPU
时静默回落原路径。
CPU（numpy）输入主导实例走 :func:`_chunked_low_fallback`：巨大操作数按非输出自由轴
分块（`e` 4 块），两路线程池并行 `astype` + 逐块低精度 generic 求和，峰值
`production` 0.510×→0.254×、mixed dp 2.17× vs opt best expression（§13.20）。

GPU declined 批处理色基收缩（2026-12-15，§13.22）
-----------------------------------------------
没有可行切分（``mode='declined'``）的双精度方程在 GPU 上先尝试
:func:`_fused_batched_basis_contract`：识别
``A[batch, freeA, k] * B[freeB, batch, k] -> C[freeB, batch, freeA]``
（典型如格点 QCD 色基顶点收缩 ``zyxcd,nzyxd->nzyxc``，batch=4096 格点、
M=Nc=3、N=400、K=3），用 CUDA 导出符号 ``qcd_cuda_batched_basis_c128``
每线程先把 A 的 ``M×K`` 小块载入寄存器，再循环 8 个 N 行（A 跨 N 复用，§13.25）。
DCU 实测 basis_vertex mixed **0.555 ms vs opt best 6.535 ms = 11.78×**、rel 1.2e-16
（单行初版 1.09 ms/5.90×），
``LAST_MIXED['declined_engine']='cuda_fused_batch_c128'``；
不匹配/无符号/非连续/CPU 回落原 generic/backend 路径。GPU 小输出重叠内积
``A[freeA,batch]*B[freeB,batch]->C[freeA,freeB]``（如 ``nzyxc,mzyxc->nm``）走
:func:`_fused_inner_contract` → ``qcd_cuda_inner_contract_c128``（8×8 tile、K_TILE=64、
4 路 K 分组；DCU 0.518 ms vs opt 2.002 ms = 3.86×），记账
``declined_engine='cuda_fused_inner_c128'``。

GPU generic 低精度段 opt_einsum 表达式快路径（2026-12-15，§13.23）
-----------------------------------------------------------------
GPU（torch-CUDA/cupy）的 ``generic`` 低精度段在 cast 后优先用缓存的
``opt_einsum.contract_expression`` 执行（:func:`_opt_expression_contract`，
键 ``(方程, 形状, dtype, 设备, optimize)``、不持有张量）：省去 pyqsw generic
逐步 ``_api``/``_execute`` 调度（DCU spin2_c3 低精度段 1.261→0.848 ms）。
缺 opt_einsum / 非 GPU / 表达式异常时静默回落原 generic 路径；
``LAST_MIXED['low_engine_impl']`` 记 ``'opt_expression'``/``'generic'``。
``_best_stage_planner`` 的选择结果缓存进 ``_STAGE_PLANNER_CACHE``（按方程/形状/itemsize），
避免 ``optimize='auto'`` 每次重算 greedy/branch_2/dp 规划（DCU 小形状 ~0.7 ms）。
prefix 第一段若是单操作数纯转置（如 ``flowed_seq`` 的 ``tambn->abmnt``），
:func:`_prefix_permutation_low_equation` 跳过双精度转置并把原操作数直接纳入低精度段
（DCU ``flowed_seq`` 1.108→1.012 ms、``flowed_seq_large`` 4.252→4.058 ms）。

后端
----
CPU（numpy → KUPL dedicated）与 DCU（cupy/torch → CUDA dedicated）走同一段代码。
低精度段优先走**原生 pack 期转换**（``_native_convert_backend`` 按操作数所在设备选
KUPL/CUDA 的 ``convert_to``：读双精度、写单精度，不产生整份低精度副本）；该路径不适用
（原生库缺失、dtype 探测未过、非连续等）时退回"先 ``astype`` 再通用路径"。低精度引擎
``auto``：低精度段**内存主导**（``flops < FLOP_PER_BYTE × 输入字节数``）时选
``generic``（避免 dedicated 的整块 pack，`production` 实测 1.07 s vs 1.84 s），算力
主导时选 ``dedicated``（题面缺省）。dedicated 不可用时**降为同后端的通用单精度路径**
并记进 :data:`LAST_MIXED` —— ``mixed`` 本身确实跑了，只是低精度引擎换了实现；这与
``mixed`` 的强制语义不冲突。
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Mapping, Sequence

import contextlib

from . import _kernel_force

__all__ = [
    "DEFAULT_RATIO",
    "LAST_MIXED",
    "MIN_GAIN",
    "MIXED_LABEL",
    "PLAN_CANDIDATES",
    "choose_split",
    "contract_mixed",
    "low_dtype_for",
    "plan_mixed",
    "split_equation",
]

#: ``kernel_force`` 里的逻辑名（与 :data:`._kernel_force.KERNEL_LABELS` 同一个字面）。
MIXED_LABEL = "mixed"

#: 低精度相对双精度的实测代价比（BLAS 吞吐约 2×）。只用于选切分，不影响数值。
DEFAULT_RATIO = 0.5

#: 采用切分所需的最小收益：``cost_mixed < (1 - MIN_GAIN) · cost_full``。
MIN_GAIN = 0.05

#: 时间估计落在最优值的这个相对邻域内时，改取**内存更小**的切分。
MEMORY_NEIGHBOURHOOD = 0.10

#: 把"cast 一次操作数"折算成多少 FLOP 当量：``bytes * FLOP_PER_BYTE``。
#: 本机标定（8 线程）：持续带宽约 10 GB/s、持续算力约 40 GFLOP/s → 1 字节 ≈ 4 flop。
#: 只用于**在两种切分模式之间择优**，不参与任何数值计算；可用环境变量覆盖。
FLOP_PER_BYTE = 4.0

#: 真正调 ``contract_path`` 的候选上限（零规划预筛之后）。
PLAN_CANDIDATES = 12

#: 选切分时用的**估计**收缩序。只用于给候选排序，不决定真正执行的顺序（那是
#: 调用方 ``optimize`` 的事）。用 ``dp`` 实测 0.33 s/次（12 候选），会把一次
#: 0.45 s 的收缩整个吃掉；``greedy`` 是 0.019 s 且给出同一个切分。
PLAN_ORDER = "greedy"

#: ``(方程, 形状, optimize)`` → 计划的"转置拷贝"流量（元素·次，见
#: :func:`_plan_copy_traffic`）。代价模型的内存主导项，单独缓存避免重复重放步序列。
_TRAFFIC_CACHE: dict[tuple[Any, ...], int] = {}
_TRAFFIC_CACHE_LIMIT = 512

#: 代价模型里的数据类型宽度假设（与 :data:`FLOP_PER_BYTE` / ``cast_flops`` 的 24 B
#: 标定一致：双精度 16 B、低精度 8 B）。只用于代价估计，不影响数值。
_HIGH_ITEMSIZE = 16.0
_LOW_ITEMSIZE = 8.0

#: 两两组合候选的上限：超过这个算子数只枚举单算子，避免 O(n²) 规划。
MAX_PAIR_CANDIDATES = 24

#: 最近一次 ``mixed`` 调用的记账（只读快照由 :func:`last_mixed` 给出）。
LAST_MIXED: dict[str, Any] = {}

#: ``(方程, 形状, optimize)`` → 选中的切分（规划结果缓存，N 很小）。
_PLAN_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_PLAN_CACHE_LIMIT = 256

#: 低精度段「分块收缩」的开关：``auto``（缺省，按下面的启发性判据）/
#: ``off`` / ``on``（强制，只要找得到可分的标签）。环境变量
#: ``PYQCD_EINSUM_MIXED_BLOCK`` 覆盖。
BLOCK_ENV = "PYQCD_EINSUM_MIXED_BLOCK"

#: 低精度段的精度模式：``single``（缺省，降一档到 complex64/float32）或 ``double``
#: （不降精度，只保留切分 + 分块 + 快速执行器；实测 distill6 rel 2.15e-15、
#: 23.5× / 峰值 0.360×）。环境变量 ``PYQCD_EINSUM_MIXED_PRECISION`` 切换。
PRECISION_ENV = "PYQCD_EINSUM_MIXED_PRECISION"

#: 只对**大中间体**的低精度段考虑分块：最大中间体达到这个字节数才值得分
#: （小方程分块只增加 Python 调度开销）。用低精度元素宽度换算，见
#: :func:`_block_trigger_elements`。
BLOCK_TRIGGER_BYTES = 64 << 20

#: 分块后总块数上限：每块一次 ``contract`` 调用，块太多会把省下的内存换成调度开销。
BLOCK_MAX_CHUNKS = 64

#: auto 触发还要求最大中间体 ≥ 输入总元素数的这个比例：输入本身占内存大头时
#: 切小中间体省不下来，反而可能触发更慢的块计划（high-precision production：
#: 中间体 92 MB vs 输入 4.1 GB，曾因此慢到 11.8 s）。distill6 为 384/768 MB ** 199 MB
#: → 远高于该比例，照常分块。
BLOCK_MIN_INPUT_FRACTION = 0.25

#: 分块达到这个块数就停止继续细分。实测（kshctest 8 线程，`distill6` rest）：
#: 4 块 3.32 s/736 MB、16 块 4.02 s/298 MB、48 块 5.66 s/175 MB（dedicated 低精度段）——
#: 块越多，每个中间体虽更小，但各块重新 pack 的流量随块数上升（总 pack 字节 4 块 35 GB
#: → 16 块 49 GB），时间换内存的斜率变差。16 块是"峰值已远低于输入/opt_einsum"且
#: 时间代价可控的折中。
BLOCK_TARGET_CHUNKS = 16

#: GPU（torch/cupy）上的分块目标：**4 块**。实测 DCU `distill6` rest：
#: 不分块 69.6 ms；4 块（`('s',)`）58.2 ms（每块更大、SKINNY GEMM 流量减半后反而更快）；
#: 16 块 103 ms（每块 flops 只有 3.6e9，效率从 0.99 掉到 0.66 TFLOP/s），
#: 且峰值与 4 块同量级。块数按家族选而不是全局一个值。
BLOCK_GPU_TARGET_CHUNKS = 4

#: 分块必须把（按块规划的）最大中间体缩小至少这个倍数，否则不认为值得。
BLOCK_MIN_REDUCTION = 2.0

#: 分块后「每块代价 × 块数」相对整段代价的放宽上限。
BLOCK_MAX_COST_INFLATION = 1.10

#: ``(方程, 形状, low dtype, optimize)`` → 分块计划（或 ``None``）。
_BLOCK_CACHE: dict[tuple[Any, ...], dict[str, Any] | None] = {}

#: 最近一次低精度段是否走了分块（由 :func:`_low_contract` 维护，供调用者记账）。
_LAST_BLOCK: dict[str, Any] | None = None

#: 最近一次低精度段是否走了融合 c128→c64 首步 GEMM（GPU 输入主导实例优化）。
_LAST_FUSION: dict[str, Any] | None = None

#: 融合首步统计阈值：只有存在 ≥ 该元素数（c128 下 1 GiB）的单个操作数才尝试。
FUSED_GPU_MIN_ELEMENTS = 1 << 26
#: 融合首步输出大中间体的分块目标元素数：超过时沿 huge 操作数的最外自由轴分块，
#: 降低峰值显存（production 5.76M 单块 46 MB → 4 块各 11 MB）。
FUSED_SPLIT_TARGET_ELEMENTS = 2_000_000

#: GPU prefix 模式低精度段引擎 auto 判据（2026-12-15 晚更新）：默认 generic
#: （缓存 opt_einsum 表达式 / torch.einsum 省去 CUDA dedicated 小步调度），但若低精度段
#: 会触发分块（最大中间体 ≥ BLOCK_TRIGGER_BYTES 且 ≥ BLOCK_MIN_INPUT_FRACTION×输入，
#: 如 spin2_c2_mid），分块路径下 dedicated 更快（DCU 10.0 vs 11.7 ms）→ 保留 dedicated。

#: CPU（numpy）低精度段巨大输入分块 cast+收缩的目标每块低精度元素数；控制峰值内存
#: （production ekfl c64 整份 1953 MiB → 4 块各 512 MiB，时间基本不变）。
CHUNKED_LOW_TARGET_ELEMENTS = 64_000_000
#: CPU 分块 cast 并行线程数：生产 4 块时最多 3 块同时存活（峰值约 +1.5 GiB，仍
#: 远低于 opt_einsum 的 50%；每释放一块立即提交下一块，后一块 cast 与前面计算
#: 重叠）；4 路会突破 50% 上限。
CHUNKED_LOW_WORKERS = 3

#: 最近一次 CPU 分块 cast+收缩的记账信息（供 record 诊断）。
_LAST_CHUNKED: dict[str, Any] | None = None

#: 双精度 → 低精度。只覆盖双精度入口；其余 dtype 由 :func:`low_dtype_for` 抛错。
_LOW_DTYPE = {
    "float64": "float32",
    "complex128": "complex64",
}


def low_dtype_for(dtype: Any) -> Any:
    """双精度 dtype 对应的低精度 dtype；不在 ``{float64, complex128}`` 时抛错。

    返回的是**同族**的 numpy dtype（cupy/torch 的 ``astype`` 接受它）。故意不做
    "float64 → complex64" 这类跨族映射：``mixed`` 只在双精度上调，语义是"降一档"，
    不是"换数域"。
    """
    import numpy as np

    name = str(np.dtype(dtype)) if not _is_torch_dtype(dtype) else _torch_dtype_name(dtype)
    if name not in _LOW_DTYPE:
        raise ValueError(
            f"mixed 内核只接受双精度（complex128 / float64）操作数，收到 {name!r}："
            "单精度调用本来就已经是低精度，再降一档没有收益，请直接用 "
            "kernel_force='dedicated' 或 'generic'。")
    return np.dtype(_LOW_DTYPE[name])


def _is_torch_dtype(dtype: Any) -> bool:
    # 只按类型判断，不看 ``is_floating_point``：``torch.complex128`` 的该属性是 False，
    # 用它会把这个 dtype 误送进 ``np.dtype(...)`` 并抛错。
    return type(dtype).__module__.startswith("torch") and "torch" in str(type(dtype))


def mixed_precision_mode() -> str:
    """``PYQCD_EINSUM_MIXED_PRECISION``：``single``（缺省）/ ``double``。

    ``double`` = 低精度段**不降精度**（``low_dtype`` 取输入的高精度）：数值与双精度
    ``generic`` 一致（distill6 实测 rel 2.15e-15），仍享受切分的快速执行器与分块的
    低峰值内存（实测 distill6 6.21–6.82 s ≈ 22–24× / 346–382 MB ≈ 0.23–0.25×，
    production 0.597 s = 3.15× / 105 MB = 0.026× / rel 1.19e-15）。只影响双精度输入；
    单精度输入本来就是同精度直跑。大小写不敏感；``double/high/fp64/machine`` → double，
    其余 → single。
    """
    import os
    text = os.environ.get(PRECISION_ENV, "").strip().lower()
    if text in ("double", "high", "fp64", "machine"):
        return "double"
    return "single"


def _torch_dtype_name(dtype: Any) -> str:
    # ``str(torch.complex64)`` → ``"torch.complex64"``；去掉前缀得到与 numpy 同名的
    # ``"complex64"``（``_HIGH_FOR_LOW`` / ``np.dtype(...)`` 都按这个名字查）。
    return str(dtype).replace("torch.", "")


def _dtype_name(dtype: Any) -> str:
    """dtype（numpy 或 torch）→ 同名的 numpy 字符串（``"complex64"`` 等）。"""
    if _is_torch_dtype(dtype):
        return _torch_dtype_name(dtype)
    import numpy as np
    return str(np.dtype(dtype))


def split_equation(subscripts: str, shapes: Sequence[Sequence[int]],
                   pick: Sequence[int]) -> dict[str, Any]:
    """把一条方程按 ``pick`` 拆成 ``rest`` 与 ``final`` 两段（纯字符串/形状，无数组）。

    返回 ``{"rest_eq", "final_eq", "mid", "rest_index", "pick_terms", "mid_shape"}``。
    ``pick`` 必须非空且不含重复下标；``section`` 非法时抛 :class:`ValueError`。
    """
    terms, out = _parse_equation(subscripts)
    n = len(terms)
    pick = tuple(int(i) for i in pick)
    if not pick:
        raise ValueError("pick 不能为空：至少要单拎一个操作数")
    if len(set(pick)) != len(pick) or any(i < 0 or i >= n for i in pick):
        raise ValueError(f"pick={pick!r} 越界或重复（共 {n} 个操作数）")
    rest = tuple(i for i in range(n) if i not in pick)

    pick_terms = [terms[i] for i in pick]
    rest_terms = [terms[i] for i in rest]
    rest_labels = set("".join(rest_terms))
    pick_labels = set("".join(pick_terms))
    boundary = rest_labels & pick_labels
    mid = "".join(sorted(boundary | (set(out) & rest_labels)))

    size = _label_sizes(terms, shapes)
    mid_shape = tuple(size[c] for c in mid)
    return {
        "rest_eq": ",".join(rest_terms) + "->" + mid,
        "final_eq": ",".join(pick_terms + [mid]) + "->" + out,
        "mid": mid,
        "mid_shape": mid_shape,
        "mid_elements": _prod(mid_shape),
        "rest_index": rest,
        "pick_terms": pick_terms,
    }


def split_prefix(subscripts: str, shapes: Sequence[Sequence[int]],
                 pick: Sequence[int]) -> dict[str, Any]:
    """``pick`` 先跑的模式：``F -> T`` 在双精度，``R + T -> O`` 在低精度。

    与 :func:`split_equation` 对称：那边 ``pick`` 留到最后与中间体收尾，这边
    ``pick`` 先吃掉大头。**关键收益**：``pick`` 里的双精度输入**不需要 cast**，
    只有中间体 ``T`` 和其余操作数要降精度——输入主导的实例因此不再付那份流量。
    """
    terms, out = _parse_equation(subscripts)
    n = len(terms)
    pick = tuple(int(i) for i in pick)
    rest = tuple(i for i in range(n) if i not in pick)
    if not pick or not rest:
        raise ValueError("prefix 模式要求 pick 与 rest 都非空")
    pick_terms = [terms[i] for i in pick]
    rest_terms = [terms[i] for i in rest]

    # T 必须能被第二段消费：取两段标签的交集 ∪ 输出里属于 pick 的标签。
    pick_labels = set("".join(pick_terms))
    rest_labels = set("".join(rest_terms))
    boundary = pick_labels & rest_labels
    mid = "".join(sorted(boundary | (set(out) & pick_labels)))
    if not mid:
        raise ValueError("prefix 模式需要非空中间体")
    size = _label_sizes(terms, shapes)
    mid_shape = tuple(size[c] for c in mid)
    return {
        "first_eq": ",".join(pick_terms) + "->" + mid,
        "second_eq": ",".join(rest_terms + [mid]) + "->" + out,
        "mid": mid,
        "mid_shape": mid_shape,
        "mid_elements": _prod(mid_shape),
        "pick_index": pick,
        "rest_index": rest,
    }


def choose_split(subscripts: str, shapes: Sequence[Sequence[int]], *,
                 optimize: Any = "auto", ratio: float = DEFAULT_RATIO,
                 cache: bool | None = None) -> dict[str, Any]:
    """在候选 ``S`` 上选收益最大的切分，并同时比较**两种模式**。

    两种模式互为镜像：

    * ``outsider``（把 ``S`` 留到最后）：``R`` 降精度 → ``mid`` → 与 ``S`` 双精度收尾。
      ``S`` 里的输入要 cast，但 ``mid`` 小的时候内存最省。
    * ``prefix``（先算 ``S``）：``S`` 双精度先跑出 ``T`` → 其余（含 ``T``）降精度。
      **``S`` 里的大输入完全不 cast**，只有 ``T`` 与其余小算子要降精度。

    代价模型：``estimate = cost_double_part + ratio·cost_single_part + cast_flops
    + FLOP_PER_BYTE × 转置拷贝流量``，
    其中 ``cast_flops = 元素数 × (16+8 字节) × FLOP_PER_BYTE``——把"多读一遍大张量"
    折算成算力当量；流量项来自 :func:`_plan_copy_traffic`，用来识别内存主导的
    实例上"多花 flops 但避开大张量整块转置拷贝"的切分（production：双精度全长
    计划要拷 4.1 GB ×2，避开它的切分实测快 ~1.8×）。不建这个模型时，FLOP-only
    会永远选 outsider，从而在输入主导的实例上白付一份 cast（实测 4.1 GB 输入上
    约占总时的 40%）。
    """
    from . import _api

    terms, out = _parse_equation(subscripts)
    n = len(terms)
    full_cost = _planned_cost(subscripts, shapes, optimize=PLAN_ORDER, cache=cache)
    try:
        full_traffic = _plan_copy_traffic(subscripts, shapes, optimize=PLAN_ORDER,
                                          cache=cache)
    except Exception:                           # noqa: BLE001 - 估不出就不加流量项
        full_traffic = 0
    full_proxy = full_cost + FLOP_PER_BYTE * float(full_traffic) * _HIGH_ITEMSIZE
    max_input = max((_prod(s) for s in shapes), default=1)

    candidates: list[tuple[int, ...]] = [(i,) for i in range(n)]
    if n <= MAX_PAIR_CANDIDATES:
        candidates.extend(itertools.combinations(range(n), 2))

    # 零规划预筛：每个候选的两种模式中间体大小都能由标签尺寸直接乘出来，
    # 先按它排序、只对前 PLAN_CANDIDATES 个真做 contract_path。16 算子时这条
    # 把"136 候选 × 2 模式 × 3-4 次规划"压到 12 个候选（实测分钟级 → 秒级）。
    screened: list[tuple[int, tuple[int, ...]]] = []
    for pick in candidates:
        if len(pick) >= n:
            continue
        sizes = []
        for builder in (split_equation, split_prefix):
            try:
                sizes.append(builder(subscripts, shapes, pick)["mid_elements"])
            except ValueError:
                pass
        if sizes:
            screened.append((min(sizes), pick))
    screened.sort()
    candidates = [pick for _size, pick in screened[:PLAN_CANDIDATES]]
    if n <= 12:
        # 小元数方程把**全部单算子候选**保留下来：预筛只看中间体大小，会把"中间体
        # 稍大、但主体计划能避开大张量转置拷贝"的切分（如 production 的
        # prefix pick=(7)）挤出前 12。小元数下多规划几个候选的代价可忽略。
        for single in ((i,) for i in range(n)):
            if single not in candidates:
                candidates.append(single)

    def cast_flops(elements: int) -> float:
        return float(elements) * (16 + 8) * FLOP_PER_BYTE

    records: list[dict[str, Any]] = []
    for pick in candidates:
        if len(pick) >= n:
            continue
        # ---- outsider：pick 留到最后 ----
        try:
            outsider = split_equation(subscripts, shapes, pick)
        except ValueError:
            outsider = None
        if outsider is not None and outsider["mid_elements"] <= max_input:
            rest_ops = [shapes[i] for i in outsider["rest_index"]]
            pick_shapes = [shapes[i] for i in range(n) if i in pick]
            try:
                rest_cost, rest_mem = _planned_info(outsider["rest_eq"], rest_ops,
                                                    optimize=PLAN_ORDER, cache=cache)
                final_cost = _planned_cost(
                    outsider["final_eq"], pick_shapes + [outsider["mid_shape"]],
                    optimize=PLAN_ORDER, cache=cache)
            except Exception:                   # noqa: BLE001 - 规划失败只淘汰该候选
                rest_cost = final_cost = None
            if rest_cost is not None and final_cost < rest_cost:
                cast_elements = sum(_prod(shapes[i]) for i in outsider["rest_index"])
                try:
                    traffic_rest = _plan_copy_traffic(
                        outsider["rest_eq"], rest_ops, optimize=PLAN_ORDER, cache=cache)
                    traffic_final = _plan_copy_traffic(
                        outsider["final_eq"], pick_shapes + [outsider["mid_shape"]],
                        optimize=PLAN_ORDER, cache=cache)
                except Exception:               # noqa: BLE001 - 流量估不出就不加该项
                    traffic_rest = traffic_final = 0
                estimate = (rest_cost * ratio + final_cost
                            + cast_flops(cast_elements)
                            + FLOP_PER_BYTE * (float(traffic_rest) * _LOW_ITEMSIZE
                                               + float(traffic_final) * _HIGH_ITEMSIZE))
                record = dict(outsider)
                record.update({"mode": "outsider", "split": list(pick),
                               "rest_cost": rest_cost, "final_cost": final_cost,
                               "traffic_rest": traffic_rest,
                               "traffic_final": traffic_final,
                               "estimate": estimate, "full_cost": full_cost,
                               "full_proxy": full_proxy,
                               "memory_proxy": max(rest_mem, outsider["mid_elements"])})
                records.append(record)
        # ---- prefix：pick 先跑 ----
        try:
            prefix = split_prefix(subscripts, shapes, pick)
        except ValueError:
            continue
        if prefix["mid_elements"] > max_input:
            continue
        rest_ops = [shapes[i] for i in prefix["rest_index"]]
        pick_shapes = [shapes[i] for i in prefix["pick_index"]]
        try:
            first_cost = _planned_cost(prefix["first_eq"], pick_shapes,
                                       optimize=PLAN_ORDER, cache=cache)
            second_cost, second_mem = _planned_info(
                prefix["second_eq"], rest_ops + [prefix["mid_shape"]],
                optimize=PLAN_ORDER, cache=cache)
        except Exception:                       # noqa: BLE001
            continue
        if second_cost <= 0 or first_cost <= 0:
            continue
        cast_elements = (sum(_prod(shapes[i]) for i in prefix["rest_index"])
                         + prefix["mid_elements"])
        try:
            traffic_first = _plan_copy_traffic(
                prefix["first_eq"], pick_shapes, optimize=PLAN_ORDER, cache=cache)
            traffic_second = _plan_copy_traffic(
                prefix["second_eq"], rest_ops + [prefix["mid_shape"]],
                optimize=PLAN_ORDER, cache=cache)
        except Exception:                       # noqa: BLE001
            traffic_first = traffic_second = 0
        estimate = (first_cost + second_cost * ratio + cast_flops(cast_elements)
                    + FLOP_PER_BYTE * (float(traffic_second) * _LOW_ITEMSIZE
                                       + float(traffic_first) * _HIGH_ITEMSIZE))
        record = dict(prefix)
        record.update({"mode": "prefix", "split": list(pick),
                       "rest_cost": second_cost, "final_cost": first_cost,
                       "traffic_rest": traffic_second,
                       "traffic_final": traffic_first,
                       "estimate": estimate, "full_cost": full_cost,
                       "full_proxy": full_proxy,
                       "memory_proxy": max(second_mem, prefix["mid_elements"])})
        records.append(record)

    if not records:
        return {"split": None, "full_cost": full_cost, "full_proxy": full_proxy,
                "reason": "no-beneficial-split"}
    # 先按时间估计取最优；再把"估计落在 10% 邻域内"的候选按内存代理重排——
    # 同一档速度下选最省内存的那一刀（这一步把旧的 0.65× 内存档找了回来）。
    best_estimate = min(record["estimate"] for record in records)
    near = [record for record in records
            if record["estimate"] <= best_estimate * (1.0 + MEMORY_NEIGHBOURHOOD)]
    best = min(near, key=lambda item: (item.get("memory_proxy", 0.0), item["estimate"]))
    best["gain"] = (1.0 - best["estimate"] / full_proxy) if full_proxy > 0 else 0.0
    if best["gain"] < MIN_GAIN:
        return {"split": None, "full_cost": full_cost, "full_proxy": full_proxy,
                "reason": "gain-below-threshold", "best_estimate": best["estimate"]}
    return best


def plan_mixed(subscripts: str, shapes: Sequence[Sequence[int]], *,
               optimize: Any = "auto", ratio: float = DEFAULT_RATIO,
               cache: bool | None = None) -> dict[str, Any]:
    """带缓存的 :func:`choose_split`：同一方程/形状/优化器只规划一次。"""
    key = (str(subscripts), tuple(tuple(int(x) for x in s) for s in shapes),
           str(optimize), round(float(ratio), 6))
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        return dict(hit)
    plan = choose_split(subscripts, shapes, optimize=optimize, ratio=ratio,
                        cache=cache)
    if len(_PLAN_CACHE) >= _PLAN_CACHE_LIMIT:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[key] = dict(plan)
    return dict(plan)


def _prefix_permutation_low_equation(plan: dict[str, Any]) -> str | None:
    """prefix 的第一段若只是单操作数纯转置（label 集合不变），返回跳过转置后的低精度方程。

    ``flowed_seq`` 的 ``split=[1]`` 给出 ``first_eq='tambn->abmnt'``：第一段没有算术，
    只是把操作数 1 转置。按原路径会先做一遍双精度整块转置再 cast 到 c64；转置与
    cast 可交换且纯转置不改变数值，因此可跳过双精度段，直接把原操作数纳入第二段：
    ``tSLnp,tambn->SLpamb``。不是"单操作数且输入/输出 label 集合相同"时返回 None。
    """
    try:
        pick = tuple(plan["pick_index"])
        if len(pick) != 1:
            return None
        first_terms, first_out = _parse_equation(plan["first_eq"])
        second_terms, out = _parse_equation(plan["second_eq"])
        if len(first_terms) != 1:
            return None
        src = first_terms[0]
        if len(first_out) != len(src) or set(first_out) != set(src):
            return None
        if len(second_terms) != len(plan["rest_index"]) + 1:
            return None
        if second_terms[-1] != plan["mid"]:
            return None
        return ",".join(second_terms[:-1] + [src]) + "->" + out
    except Exception:  # noqa: BLE001 - 形态不识别按原路径
        return None


def contract_mixed(subscripts: Any, operands: Sequence[Any], *,
                   optimize: Any = "auto", ratio: float = DEFAULT_RATIO,
                   cache: bool | None = None, low_kernel: str = "auto",
                   low_dtype: Any | None = None) -> Any:
    """执行 ``mixed``：低精度跑主体，双精度收尾。

    参数
    ----
    subscripts / operands
        与 :func:`pyqsw.einsum.contract` 相同；必须全部是双精度且同一 dtype。
    optimize
        两段各自的收缩序（交给同一套规划器）。``"none"`` 等合法取值原样透传。
    ratio
        选切分用的低/双精度代价比，默认 :data:`DEFAULT_RATIO`。
    low_kernel
        低精度引擎：``"auto"``（缺省，见 :func:`resolve_low_kernel`）、``"dedicated"``
        或 ``"generic"``。环境变量 ``PYQCD_EINSUM_MIXED_LOW`` 在 ``"auto"`` 时生效。
    low_dtype
        覆盖低精度 dtype（默认由 :func:`low_dtype_for` 给出）；主要用于 A/B 复现。

    返回
    ----
    双精度结果。记账写入 :data:`LAST_MIXED`（只读快照见 :func:`last_mixed`）。
    """
    from . import _api

    if not isinstance(subscripts, str):
        raise ValueError("mixed 只支持字符串方程（交错/字典形式没有可拆的项）")
    if len(operands) < 2:
        raise ValueError("mixed 至少需要两个操作数（单算子方程没有可单拎的子项）")

    high_dtype = _dtype_of(operands[0])
    high_precision = (low_dtype is None and mixed_precision_mode() == "double"
                      and _dtype_name(high_dtype) in ("complex128", "float64"))
    try:
        if high_precision:
            # 保留切分/分块/快速执行器，但不降精度（§13.14）。
            low = high_dtype
        else:
            low = low_dtype if low_dtype is not None else low_dtype_for(high_dtype)
            if _is_torch_dtype(high_dtype):
                import torch
                low = getattr(torch, str(low).replace("dtype('", "").replace("')", ""))
        applicable = True
    except ValueError:
        # 单精度调用再降一档没有意义：``mixed`` 退化为"同精度直跑"，照常执行并
        # 在记账里写明 ``applicable=False``。tune 的四个 dtype 因此共用同一张网格，
        # 不会出现"这一格必然报错"的噪音组。
        low, applicable = high_dtype, False

    shapes = [tuple(int(x) for x in getattr(o, "shape", ())) for o in operands]
    plan = plan_mixed(subscripts, shapes, optimize=optimize, ratio=ratio,
                      cache=cache) if applicable else {"split": None}

    mode = plan.get("mode") if plan.get("split") is not None else None
    if mode == "prefix":
        perm_eq = _prefix_permutation_low_equation(plan)
        if perm_eq is not None:
            plan = dict(plan)
            plan["_skip_prefix_permutation"] = True
            plan["_permutation_low_eq"] = perm_eq
            engine_eq = perm_eq
            engine_shapes = ([shapes[i] for i in plan["rest_index"]]
                             + [shapes[plan["pick_index"][0]]])
        else:
            engine_eq = plan["second_eq"]
            engine_shapes = ([shapes[i] for i in plan["rest_index"]]
                             + [tuple(plan["mid_shape"])])
    elif mode == "outsider":
        engine_eq = plan["rest_eq"]
        engine_shapes = [shapes[i] for i in plan["rest_index"]]
    else:
        engine_eq = subscripts
        engine_shapes = list(shapes)
    import numpy as np
    try:
        low_itemsize = float(np.dtype(_dtype_name(low)).itemsize)
    except TypeError:
        low_itemsize = _LOW_ITEMSIZE
    engine = resolve_low_kernel(engine_eq, operands, low_kernel, shapes=engine_shapes,
                                itemsize=low_itemsize, prefix=(mode == "prefix"),
                                cache=cache)
    if mode is None:
        result, record = _declined(subscripts, operands, high_dtype,
                                   optimize=optimize, cache=cache)
    elif mode == "prefix":
        result, record = _prefix_run(plan, operands, low, high_dtype,
                                     optimize=optimize, cache=cache,
                                     low_kernel=engine)
    else:
        result, record = _split_run(plan, operands, low, high_dtype,
                                    optimize=optimize, cache=cache,
                                    low_kernel=engine)
    record["applicable"] = applicable
    if mode is None:
        # declined 完全按输入精度直跑，未降精度：complex128/float64 记 double。
        record["precision"] = ("double"
                               if _dtype_name(high_dtype) in ("complex128", "float64")
                               else "single")
    else:
        record["precision"] = ("double"
                               if applicable and _dtype_name(low) == _dtype_name(high_dtype)
                               else "single")

    LAST_MIXED.clear()
    LAST_MIXED.update(record)
    return result


#: 低精度引擎选择缓存：``(方程, 形状, itemsize, prefix, gpu)`` → (引擎, 原因)。
_ENGINE_CACHE: dict[tuple[Any, ...], tuple[str, str | None]] = {}

#: 最近一次 ``resolve_low_kernel`` 在 ``auto`` 下给出 ``generic`` 的原因（记进
#: ``LAST_MIXED['low_kernel_note']``，让报告里看得出不是调用方关掉的）。
_LAST_ENGINE_NOTE: str | None = None


def _planned_stats(equation: str, shapes: Sequence[Sequence[int]],
                   cache: bool | None = None,
                   ) -> tuple[float, int, int] | None:
    """低精度段的 ``(opt_cost, largest_intermediate, 输入总元素数)``；估不出给 None。"""
    try:
        cost, max_inter = _planned_info(equation, shapes, optimize=PLAN_ORDER,
                                        cache=cache)
        elements = sum(_prod(s) for s in shapes)
    except Exception:                           # noqa: BLE001
        return None
    if elements <= 0:
        return None
    return float(cost), int(max_inter), int(elements)


def _memory_bound(equation: str, shapes: Sequence[Sequence[int]],
                  itemsize: float = _LOW_ITEMSIZE,
                  *, cache: bool | None = None) -> bool:
    """低精度段是否内存主导：``flops < FLOP_PER_BYTE × 输入字节数``（低精度 8 B/元素）。

    ``FLOP_PER_BYTE`` 已是"带宽 10 GB/s ÷ 算力 40 GFLOP/s"的标定（同一常数用在
    cast 折算）；低于机器平衡点意味着这一步的耗时由搬运主导。实测：``production``
    的 prefix 第二段 4.7e9 flops / 2.05 GB（强度 2.3 flop/B < 4）→ generic 1.07 s
    vs dedicated 1.84 s；``distill6`` rest 段 5.76e10 flops / 0.1 GB（强度 ~500）→
    dedicated。估不出来时返回 False（沿用 dedicated）。
    """
    stats = _planned_stats(equation, shapes, cache=cache)
    if stats is None:
        return False
    flops, _max_inter, elements = stats
    if flops <= 0 or elements <= 0:
        return False
    return flops < FLOP_PER_BYTE * float(elements) * float(itemsize)


def _gpu_operands(operands: Sequence[Any]) -> bool:
    """操作数是否在 GPU 上（torch-CUDA 或 cupy）。"""
    if not operands:
        return False
    family = _array_family(operands)
    if family == "cupy":
        return True
    if family == "torch":
        try:
            return bool(getattr(operands[0], "is_cuda", False))
        except Exception:  # noqa: BLE001
            return False
    return False


def _gpu_prefix_prefers_generic(equation: str, shapes: Sequence[Sequence[int]],
                                operands: Sequence[Any], itemsize: float,
                                *, stats: tuple[float, int, int] | None = None,
                                cache: bool | None = None) -> bool:
    """GPU prefix 的 ``auto`` 是否选 generic：除会触发分块的形状外均选 generic。

    2026-12-15 DCU 实测（``low_kernel=generic`` 走缓存 opt_einsum 表达式）：
    ``spin2_c3`` 1.554 ms（dedicated 2.029）、``spin2_c2`` 3.063（3.334）、
    ``flowed_seq`` 1.084（1.436）、``spin2_c3_large`` 7.188（11.911）、
    ``flowed_seq_large`` 4.212（5.280）。唯一例外是触发分块的 ``spin2_c2_mid``
    （最大中间体 121.5 MiB、占输入 7.6 倍），分块 generic 11.70 ms 慢于 dedicated
    10.00 ms → 该形状保留 dedicated。
    """
    if not _gpu_operands(operands):
        return False
    if stats is None:
        stats = _planned_stats(equation, shapes, cache=cache)
    if stats is None:
        return False
    _flops, max_inter, elements = stats
    if max_inter <= 0 or elements <= 0:
        return False
    blocked = (float(max_inter) * float(itemsize) >= float(BLOCK_TRIGGER_BYTES)
               and float(max_inter) >= BLOCK_MIN_INPUT_FRACTION * float(elements))
    return not blocked


def resolve_low_kernel(equation: str, operands: Sequence[Any],
                       requested: Any = "auto",
                       *, shapes: Sequence[Sequence[int]] | None = None,
                       itemsize: float = _LOW_ITEMSIZE,
                       prefix: bool = False,
                       cache: bool | None = None) -> str:
    """确定低精度引擎：``"dedicated"``（缺省）或 ``"generic"``。

    ``"auto"`` 的判据（2026-12-15 晚起）：

    * 低精度段是**内存主导**（``flops < FLOP_PER_BYTE × 输入字节数``）→ ``generic``
      （后端自带的 einsum / tensordot 常能直接复用视图，dedicated 对普通布局也要
      pack；``production`` 的 prefix 段实测 generic 1.066 s vs dedicated 1.839 s）；
    * GPU prefix（torch-CUDA/cupy）默认 ``generic``（DCU 上缓存 opt_einsum 表达式
      0.848 ms vs generic 1.261 / dedicated 1.656 ms；小至 spin2_c3、大至
      spin2_c3_large 都更快），但低精度段会触发分块时保留 ``dedicated``
      （``spin2_c2_mid`` 分块 generic 11.70 vs dedicated 10.00 ms）；
    * 其余（算力主导、非 GPU prefix）→ **``dedicated``**（题面要求的缺省低精度内核；
      ``distill6`` rest 段 dedicated 3.71 s vs generic 3.44 s）。

    ``PYQCD_EINSUM_MIXED_LOW``（``dedicated`` / ``generic``）始终覆盖 ``auto``。dedicated
    不可用（原生库缺失 / dtype 探测未过）时由 :func:`_split_run` / :func:`_prefix_run`
    降为 ``"generic"`` 并记账，不静默换语义。
    """
    global _LAST_ENGINE_NOTE
    import os
    _LAST_ENGINE_NOTE = None
    text = str(requested or "auto").strip().lower()
    if text in ("dedicated", "generic"):
        return text
    env = os.environ.get("PYQCD_EINSUM_MIXED_LOW", "").strip().lower()
    if env in ("dedicated", "generic"):
        return env
    if text != "auto":
        raise ValueError(
            f"mixed 的低精度引擎 {requested!r} 不可识别：用 'auto' / 'dedicated' / 'generic'")
    if shapes is None:
        shapes = tuple(tuple(int(x) for x in getattr(op, "shape", ())) for op in operands)
    gpu_active = bool(prefix) and _gpu_operands(operands)
    key = (equation, tuple(tuple(int(d) for d in s) for s in shapes), float(itemsize),
           bool(prefix), gpu_active)
    hit = _ENGINE_CACHE.get(key)
    if hit is None:
        stats = _planned_stats(equation, shapes, cache=cache)
        mem_bound = False
        if stats is not None:
            flops, _max_inter, elements = stats
            mem_bound = (flops > 0 and elements > 0 and
                         flops < FLOP_PER_BYTE * float(elements) * float(itemsize))
        gpu_generic = bool(gpu_active and _gpu_prefix_prefers_generic(
            equation, shapes, operands, itemsize, stats=stats, cache=cache))
        if mem_bound:
            decision, reason = "generic", (
                "auto: low stage is memory-bound "
                "(flops < FLOP_PER_BYTE * input bytes); generic avoids pack")
        elif gpu_generic:
            decision, reason = "generic", (
                "auto: GPU prefix low stage uses cached opt_einsum expression / "
                "torch einsum (avoids CUDA dedicated small-step overhead)")
        else:
            decision, reason = "dedicated", None
        if len(_ENGINE_CACHE) >= _PLAN_CACHE_LIMIT:
            _ENGINE_CACHE.clear()
        _ENGINE_CACHE[key] = (decision, reason)
    else:
        decision, reason = hit
    if decision == "generic":
        _LAST_ENGINE_NOTE = reason
    return decision


def last_mixed() -> dict[str, Any] | None:
    """最近一次 ``mixed`` 调用的记账快照（未跑过时 ``None``）。"""
    return dict(LAST_MIXED) if LAST_MIXED else None


_HIGH_FOR_LOW = {"float32": "float64", "complex64": "complex128"}


def _stage_optimize(equation: str, shapes: Sequence[Sequence[int]], optimize: Any,
                    cache: bool | None, *, itemsize: float = _LOW_ITEMSIZE) -> Any:
    """``optimize="auto"`` 时按代价为该段挑规划器；显式取值原样尊重（tune 需要）。"""
    text = str(optimize).strip().lower() if isinstance(optimize, str) else optimize
    if text != "auto":
        return optimize
    name, _cost = _best_stage_planner(equation, shapes, cache=cache, itemsize=itemsize)
    return name


def _native_convert_backend(operands: Sequence[Any], low_dtype: Any) -> Any:
    """本批操作数走哪个后端的「原生 pack 期转换」；都不适用时返回 ``None``。

    三条判据必须同时成立：① dtype 全是该低精度对应的双精度；② 全部住在同一个
    设备族（numpy / cupy / torch-CUDA，不混用）；③ 该后端模块导出了
    ``convert_to``（KUPL 只服务 numpy，CUDA 服务 cupy 与 torch-CUDA）。
    """
    import numpy as np

    high = _HIGH_FOR_LOW.get(_dtype_name(low_dtype))
    if high is None or not operands:
        return None
    target = np.dtype(high)
    if all(isinstance(op, np.ndarray) and op.dtype == target for op in operands):
        from . import _kernel_kupl as kupl
        return kupl if hasattr(kupl, "convert_to") else None
    from . import _kernel_cuda as cuda

    def _torch_op(op: Any) -> bool:
        return hasattr(op, "data_ptr") and not hasattr(op, "ctypes")

    torch_ops = [_torch_op(op) for op in operands]
    if any(torch_ops) and not all(torch_ops):
        return None
    if all(torch_ops):
        for op in operands:
            # `str(torch.complex128)` 是 "torch.complex128"，与 numpy 的 "complex128"
            # 不可直接比较：去掉前缀再比，否则这条判据恒假、torch 永远走不上原生转换。
            if (str(op.dtype).replace("torch.", "") != str(np.dtype(high)) or
                    not op.is_contiguous()):
                return None
        return cuda if hasattr(cuda, "convert_to") else None
    try:
        import cupy
    except ImportError:
        return None
    if all(isinstance(op, cupy.ndarray) and op.dtype == target and
           bool(op.flags["C_CONTIGUOUS"]) for op in operands):
        return cuda if hasattr(cuda, "convert_to") else None
    return None


def block_mode() -> str:
    """``PYQCD_EINSUM_MIXED_BLOCK``：``auto``（缺省）/ ``off`` / ``on``。

    大小写不敏感、去空白；``0/false/off/no`` → ``off``，``1/true/on/yes`` → ``on``，
    其余（含未设）→ ``auto``。与库内其它开关一样"调用时读"，不写环境变量。
    """
    import os
    text = os.environ.get(BLOCK_ENV, "").strip().lower()
    if text in ("0", "false", "off", "no"):
        return "off"
    if text in ("1", "true", "on", "yes"):
        return "on"
    return "auto"


def _block_trigger_elements(low_dtype: Any) -> int:
    """触发分块的最大中间体元素数（``BLOCK_TRIGGER_BYTES / itemsize``）。"""
    import numpy as np
    try:
        size = int(np.dtype(_dtype_name(low_dtype)).itemsize)
    except TypeError:
        size = 8
    return max(1, BLOCK_TRIGGER_BYTES // max(1, size))


def _chunk_form(terms: Sequence[str], shapes: Sequence[Sequence[int]],
                out: str, fixed: Sequence[str],
                sizes: Mapping[str, int]) -> tuple[str, list[tuple[int, ...]], int] | None:
    """把 ``fixed`` 标签固定成标量后的（方程、形状、块数）。空输出或非法形状返回 None。"""
    fixed_set = set(fixed)
    sub_terms: list[str] = []
    sub_shapes: list[tuple[int, ...]] = []
    for term, shape in zip(terms, shapes):
        if len(term) != len(shape):
            return None
        remain = "".join(lab for lab in term if lab not in fixed_set)
        if not remain:
            continue                      # 标量操作数：只贡献系数，不影响规划
        sub_terms.append(remain)
        sub_shapes.append(tuple(int(dim) for lab, dim in zip(term, shape)
                                if lab not in fixed_set))
    sub_out = "".join(lab for lab in out if lab not in fixed_set)
    if not sub_terms or not sub_out:
        return None
    chunks = 1
    for lab in fixed:
        chunks *= int(sizes.get(lab, 0))
    if chunks <= 0:
        return None
    return ",".join(sub_terms) + "->" + sub_out, sub_shapes, chunks


def _record_block_cache(key: tuple[Any, ...], value: dict[str, Any] | None) -> None:
    if len(_BLOCK_CACHE) >= _PLAN_CACHE_LIMIT:
        _BLOCK_CACHE.clear()
    _BLOCK_CACHE[key] = value


def _block_itemsize(low_dtype: Any) -> float:
    import numpy as np
    try:
        return float(np.dtype(_dtype_name(low_dtype)).itemsize)
    except TypeError:
        return _LOW_ITEMSIZE


def block_plan(equation: str, shapes: Sequence[Sequence[int]], low_dtype: Any, *,
               optimize: Any = "auto", cache: bool | None = None,
               target_chunks: int | None = None,
               plan_score: bool = False) -> dict[str, Any] | None:
    """挑出把低精度段"分块"的标签集合；不值得分块时返回 ``None``。

    做法：逐个尝试把某个标签固定成标量（它从方程里消失、输出变成剩下标签的部分
    结果），看「按块规划」的最大中间体是否显著变小、总代价是否基本不变；可以再加
    第二个标签直到块数上限。分块是**精确**的（对固定标签的求和外加分块求和），
    只改变舍入顺序。

    判据：① 整段最大中间体 ≥ :data:`BLOCK_TRIGGER_BYTES` **且** ≥ 输入总元素数的
    :data:`BLOCK_MIN_INPUT_FRACTION`（``auto`` 下；``on`` 跳过这两条）；② 分块后最大
    中间体 ≤ 原来的 1/:data:`BLOCK_MIN_REDUCTION`；③ 块数 ≤ :data:`BLOCK_MAX_CHUNKS`，
    达到 :data:`BLOCK_TARGET_CHUNKS` 即停止细分；④ 每块代价 × 块数 ≤ 整段代价 ×
    :data:`BLOCK_MAX_COST_INFLATION`。
    """
    from . import _api

    mode = block_mode()
    if mode == "off":
        return None
    terms, out = _parse_equation(equation)
    if len(terms) != len(shapes):
        return None
    sizes: dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        if len(term) != len(shape):
            return None
        for lab, dim in zip(term, shape):
            dim = int(dim)
            if lab in sizes and sizes[lab] != dim:
                return None
            sizes[lab] = dim
    if any(lab not in sizes for lab in out):
        return None
    stop_at = min(int(target_chunks or BLOCK_TARGET_CHUNKS), BLOCK_MAX_CHUNKS)
    # 缓存键含 mode、块数目标与评分方式。
    key = (equation, tuple(tuple(int(d) for d in shape) for shape in shapes),
           str(low_dtype), str(optimize), mode, stop_at, bool(plan_score))
    if cache is not False and key in _BLOCK_CACHE:
        return _BLOCK_CACHE[key]

    result: dict[str, Any] | None = None
    try:
        _, full_info = _api.contract_path(equation, *shapes, shapes=True,
                                          optimize=optimize, cache=cache)
        full_cost = float(full_info.opt_cost)
        full_max = int(full_info.largest_intermediate)
    except Exception:  # noqa: BLE001 - 规划不了就不分块
        full_cost, full_max = 0.0, 0
    if mode == "auto":
        input_elements = sum(_prod(s) for s in shapes) if shapes else 0
        if (full_max < _block_trigger_elements(low_dtype)
                or float(full_max) < BLOCK_MIN_INPUT_FRACTION * float(input_elements)):
            _record_block_cache(key, None)
            return None
    if full_max <= 0:
        _record_block_cache(key, None)
        return None

    candidates = [lab for lab in dict.fromkeys("".join(terms) + out)
                  if sizes.get(lab, 1) > 1]
    chosen: list[str] = []
    chunks = 1
    best_max = full_max
    itemsize = _block_itemsize(low_dtype)
    # GPU（plan_score=True）：候选块数不得超过 target（避免为多缩一点中间体拆成
    # 16 块——GPU 上每块固定开销大、且 pack 流量随块数上升），并按
    # "flops×块数 + FLOP_PER_BYTE×transpose流量×itemsize" 选标签：distill6 上
    # 固定 `m`（3 块）比固定 `s`（4 块）总流量更低（实测 rest 44.9 ms vs 49.7 ms）。
    trial_limit = stop_at if plan_score else BLOCK_MAX_CHUNKS
    while True:
        best: tuple[str, int, int, float] | None = None
        for lab in candidates:
            if lab in chosen or chunks * sizes[lab] > trial_limit:
                continue
            trial = chosen + [lab]
            form = _chunk_form(terms, shapes, out, trial, sizes)
            if form is None:
                continue
            sub_eq, sub_shapes, trial_chunks = form
            try:
                _, info = _api.contract_path(sub_eq, *sub_shapes, shapes=True,
                                             optimize=optimize, cache=cache)
            except Exception:  # noqa: BLE001
                continue
            if full_cost > 0 and float(info.opt_cost) * trial_chunks > \
                    full_cost * BLOCK_MAX_COST_INFLATION:
                continue
            chunk_max = int(info.largest_intermediate)
            if chunk_max * BLOCK_MIN_REDUCTION <= best_max:
                if plan_score:
                    # GPU 分块标签对优化器敏感（dp 下 'g' 的估计流量更低但实测
                    # spin2_c2_mid 12.4 vs 'm' 10.1 ms）：用所请求 optimize 与
                    # 规范 PLAN_ORDER(greedy) 两者中较大的拷贝流量做保守评分，
                    # 避免标签选择押注单一规划器的流量估计。
                    traffic_opts = (optimize,)
                    if str(optimize).strip().lower() != PLAN_ORDER:
                        traffic_opts = (optimize, PLAN_ORDER)
                    traffic = max(
                        _plan_copy_traffic(sub_eq, sub_shapes, optimize=opt,
                                           cache=cache)
                        for opt in traffic_opts)
                    score = (float(info.opt_cost) * trial_chunks
                             + FLOP_PER_BYTE * float(traffic) * itemsize)
                    if best is None or score < best[3]:
                        best = (lab, chunk_max, trial_chunks, score)
                elif best is None or chunk_max < best[1]:
                    best = (lab, chunk_max, trial_chunks, 0.0)
        if best is None:
            break
        chosen.append(best[0])
        best_max = best[1]
        chunks = best[2]
        if chunks >= stop_at:
            break
    if chosen:
        result = {
            "labels": tuple(chosen),
            "chunks": int(chunks),
            "max_inter_before": int(full_max),
            "max_inter_after": int(best_max),
        }
    _record_block_cache(key, result)
    return result


def _array_family(operands: Sequence[Any]) -> str | None:
    """操作数都在同一数组族时返回 ``"numpy"`` / ``"torch"`` / ``"cupy"``，否则 None。

    分块用基本切片视图与标量折叠，对三个族是同一种语义；混用数组族的输入本来就
    不在 ``mixed`` 支持面内，直接不分块。
    """
    import numpy as np
    if not operands:
        return None
    if all(isinstance(op, np.ndarray) for op in operands):
        return "numpy"
    if all(hasattr(op, "data_ptr") and not hasattr(op, "ctypes") for op in operands):
        return "torch"
    try:
        import cupy
    except ImportError:
        return None
    if all(isinstance(op, cupy.ndarray) for op in operands):
        return "cupy"
    return None


def _blocking_operands(operands: Sequence[Any]) -> bool:
    """分块对 numpy / torch / cupy 都启用（同族操作数）；混用族不分块。"""
    return _array_family(operands) is not None


def _zeros_family(family: str, out_shape: tuple[int, ...], low_dtype: Any, sample: Any) -> Any:
    """按操作数所在的数组族分配一个低精度累加器。"""
    import numpy as np
    name = _dtype_name(low_dtype)
    if family == "numpy":
        return np.zeros(out_shape, dtype=np.dtype(name))
    if family == "torch":
        import torch
        return torch.zeros(out_shape, dtype=getattr(torch, name), device=sample.device)
    import cupy
    return cupy.zeros(out_shape, dtype=np.dtype(name))


def _contiguous_chunk(op: Any) -> Any:
    """给 ``dedicated`` 的连续门用的切片定型：非 C 连续才复制。"""
    import numpy as np
    if isinstance(op, np.ndarray):
        return op if op.flags["C_CONTIGUOUS"] else np.ascontiguousarray(op)
    flags = getattr(op, "flags", None)
    if flags is not None:
        try:
            if flags["C_CONTIGUOUS"]:
                return op
        except Exception:  # noqa: BLE001 - 没有 flags 语义就往下走
            pass
        try:
            import cupy
            if isinstance(op, cupy.ndarray):
                return cupy.ascontiguousarray(op)
        except Exception:  # noqa: BLE001
            return op
    is_contiguous = getattr(op, "is_contiguous", None)
    if callable(is_contiguous):
        return op if is_contiguous() else op.contiguous()
    return op


def _blocked_contract(equation: str, operands: Sequence[Any], low_dtype: Any, *,
                      engine: str, optimize: Any, cache: bool | None,
                      plan: dict[str, Any]) -> Any:
    """按 :func:`block_plan` 选出标签做**分块**低精度收缩。

    实现要点：
    * 操作数**先整体 cast 一次**到低精度（比逐块 cast 省 ``chunks`` 倍流量——实测
      逐块 cast 会让分块由"不慢"变慢 ~30%，因为 4 个 VVV 每块都要重转）；
    * 每块对低精度数组做**基本切片视图**（必要时才 ``ascontiguousarray``）；
    * 只剩固定标签的标量操作数折进第一个非标量操作数（避免出现 0 秩 einsum 项，
      那会让原生路径回落 Python）；
    * 结果写进低精度输出数组的对应切片。
    """
    from . import _api

    family = _array_family(operands) or "numpy"
    terms, out = _parse_equation(equation)
    fixed = tuple(plan["labels"])
    sizes: dict[str, int] = {}
    for term, op in zip(terms, operands):
        for lab, dim in zip(term, op.shape):
            sizes[lab] = int(dim)
    out_shape = tuple(sizes[lab] for lab in out)
    low_ops = [_cast(op, low_dtype) for op in operands]
    acc = _zeros_family(family, out_shape, low_dtype, operands[0])
    ranges = [range(sizes[lab]) for lab in fixed]
    for values in itertools.product(*ranges):
        vmap = dict(zip(fixed, values))
        scalar = None
        sub_terms: list[str] = []
        sub_ops: list[Any] = []
        for term, op in zip(terms, low_ops):
            index = tuple(vmap[lab] if lab in vmap else slice(None) for lab in term)
            piece = op[index]
            remain = "".join(lab for lab in term if lab not in vmap)
            if not remain:
                scalar = piece if scalar is None else scalar * piece
            else:
                sub_terms.append(remain)
                sub_ops.append(piece)
        if scalar is not None:
            sub_ops[0] = sub_ops[0] * scalar
        sub_out = "".join(lab for lab in out if lab not in vmap)
        sub_eq = ",".join(sub_terms) + "->" + sub_out
        chunk_ops = [_contiguous_chunk(op) for op in sub_ops]
        part = _api.contract(sub_eq, *chunk_ops, optimize=optimize,
                             kernel_force=engine, profile=False, cache=cache,
                             as_equivalence=False)
        selector = tuple(vmap[lab] if lab in vmap else slice(None) for lab in out)
        # 固定标签可能**不在输出里**（如 spin2_c2 的 f）：所有块都映射到同一个
        # 输出切片，必须累加；固定标签全在输出里时各块切片互不相交，`+=` 等价于赋值
        # （acc 初始化为 0）。旧实现用 `=` 覆盖，非输出标签分块会只保留最后一块。
        acc[selector] += part
    return acc


def _fused_gpu_first_step(equation: str, operands: Sequence[Any],
                          low_dtype: Any, high_dtype: Any, *,
                          optimize: Any, cache: bool | None) -> Any | None:
    """GPU 输入主导首步融合：读 c128 大张量一次，直接产出 c64 首步结果。

    输出超过 :data:`FUSED_SPLIT_TARGET_ELEMENTS` 时按 huge 操作数最外自由轴分块，
    逐块融合并求和走完剩余方程（控制峰值显存）。

    仅识别 ``A_term,B_term->Out`` 的首个二元收缩且满足：
    ``Out = free(A_term) + free(B_term)``，两侧缩并标签是各自末尾连续轴、
    两侧顺序一致；B 是唯一巨大操作数、free(A) 行数 M≤16（c128→c64 小 M GEMM）。
    成功返回低精度段的最终结果（已继续算完剩余方程）；不匹配/无原生入口返回 None
    并让调用方走原有 cast+contract 路径。若请求的 optimize（如默认 mixed+dp 的 dp）
    规划首步不含 huge 操作数，则回退 PLAN_ORDER(greedy) 的 fused 首步与同序余式
    （production dp 序会先收缩小算子、否则将退回整份 4.1GB cast）。
    """
    from . import _api, _kernel_cuda
    import numpy as np

    try:
        if _dtype_name(low_dtype) != "complex64" or _dtype_name(high_dtype) != "complex128":
            return None
    except Exception:  # noqa: BLE001
        return None
    family = _array_family(operands)
    if family not in ("torch", "cupy") or not operands:
        return None
    if any(_dtype_name(_dtype_of(op)) != "complex128" for op in operands):
        return None
    if family == "torch":
        import torch
        if not all(bool(getattr(op, "is_cuda", False)) and op.is_contiguous()
                   for op in operands):
            return None
    else:
        import cupy as cp
        if not all(isinstance(op, cp.ndarray) and bool(op.flags["C_CONTIGUOUS"])
                   for op in operands):
            return None
    shapes = [tuple(int(x) for x in getattr(op, "shape", ())) for op in operands]
    huge = [i for i, shape in enumerate(shapes) if _prod(shape) >= FUSED_GPU_MIN_ELEMENTS]
    if len(huge) != 1:
        return None
    huge_idx = huge[0]
    terms, out = _parse_equation(equation)
    if len(terms) != len(operands):
        return None
    # 输入主导的 fused 首步只接受"与 huge 操作数直接收缩"的步；请求的
    # optimize（默认 mixed+dp 时为 dp）可能先收缩小算子（如 production dp 序
    # 首步 np,oipj->noij，若照 dp 会退回整份 4.1GB cast）。缺省/非 greedy 规划
    # 若首步不含 huge，回退 PLAN_ORDER（greedy）的零拷贝首步与同序余式。
    fused_optimize = optimize
    steps = None
    tried: list[Any] = []
    for candidate in (optimize, PLAN_ORDER):
        if any(candidate == seen for seen in tried):
            continue
        tried.append(candidate)
        try:
            _path, info = _api.contract_path(
                equation, *shapes, shapes=True, optimize=candidate, cache=cache)
            candidate_steps = list(info.contraction_list)
        except Exception:  # noqa: BLE001
            continue
        if not candidate_steps:
            continue
        first_inds = candidate_steps[0][0]
        if len(first_inds) == 2 and huge_idx in first_inds:
            steps = candidate_steps
            fused_optimize = candidate
            break
    if steps is None:
        return None
    inds, _removed, einsum_str, _remaining, _blas = steps[0]
    lhs, rhs = einsum_str.split("->")
    pair = lhs.split(",")
    if [terms[i] for i in inds] != pair:
        return None
    if _prod(shapes[huge_idx]) < FUSED_GPU_MIN_ELEMENTS:
        return None
    small_idx = inds[1] if inds[0] == huge_idx else inds[0]
    a_idx, b_idx = small_idx, huge_idx
    ta, tb = terms[small_idx], terms[huge_idx]
    contracted = (set(ta) | set(tb)) - set(rhs)
    if not contracted:
        return None
    n_contract = len(contracted)
    if n_contract == 0:
        return None
    # 缩并标签必须是两侧的末尾连续轴，且顺序一致
    if ta[-n_contract:] != tb[-n_contract:] or set(ta[-n_contract:]) != contracted:
        return None
    contract_seq = ta[-n_contract:]
    free_a = ta[:-n_contract]
    free_b = tb[:-n_contract]
    if set(free_a) & contracted or set(free_b) & contracted:
        return None
    if rhs != free_a + free_b:
        return None
    sizes: dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        if len(term) != len(shape):
            return None
        for lab, dim in zip(term, shape):
            if lab in sizes and sizes[lab] != int(dim):
                return None
            sizes[lab] = int(dim)
    if any(lab not in sizes for lab in rhs):
        return None
    m_dim = _prod(sizes[lab] for lab in free_a)
    n_dim = _prod(sizes[lab] for lab in free_b)
    k_dim = _prod(sizes[lab] for lab in contract_seq)
    if not (0 < m_dim <= 16 and n_dim > 0 and k_dim > 0):
        return None
    out_shape = tuple(sizes[lab] for lab in rhs)
    full_out_elements = _prod(out_shape)
    # 大首步输出按巨大操作数的最外自由轴分块（要求该标签不在最终输出里、是 B 的
    # 第 0 轴），每块单独融合 + 剩余小方程求和，峰值显存降到块大小。
    split_lab = None
    chunk_ranges: list[tuple[int, int]] = [(0, sizes[tb[0]])]
    if (full_out_elements > FUSED_SPLIT_TARGET_ELEMENTS and free_b
            and free_b[0] == tb[0] and free_b[0] not in out):
        lab = free_b[0]
        extent = sizes[lab]
        per = max(1, full_out_elements // max(1, extent))
        chunks = max(2, (full_out_elements + FUSED_SPLIT_TARGET_ELEMENTS - 1)
                     // FUSED_SPLIT_TARGET_ELEMENTS)
        while chunks < extent and ((extent + chunks - 1) // chunks) * per > \
                FUSED_SPLIT_TARGET_ELEMENTS:
            chunks += 1
        if 1 < chunks <= extent:
            split_lab = lab
            chunk_ranges = [((i * extent) // chunks, ((i + 1) * extent) // chunks)
                            for i in range(chunks)]
            chunk_ranges = [(a, b) for a, b in chunk_ranges if b > a]
    picked = set(inds)
    base_terms: list[str] = []
    base_ops: list[Any] = []
    for idx, (term, op) in enumerate(zip(terms, operands)):
        if idx in picked:
            continue
        base_terms.append(term)
        base_ops.append(op)
    total: Any = None
    first_out_shape: tuple[int, ...] | None = None
    for start, end in chunk_ranges:
        chunk_len = end - start
        if split_lab is None:
            chunk_shape = out_shape
            big_chunk = operands[b_idx]
            chunk_n = n_dim
        else:
            chunk_shape = tuple(chunk_len if lab == split_lab else sizes[lab]
                                for lab in rhs)
            # split_lab 是 huge 操作数第 0 轴（free_b[0] == tb[0]）
            big_chunk = operands[b_idx][start:end]
            chunk_n = n_dim // sizes[split_lab] * chunk_len
        if family == "torch":
            import torch
            fused_out = torch.empty(chunk_shape, dtype=torch.complex64,
                                    device=operands[0].device)
        else:
            import cupy as cp
            fused_out = cp.empty(chunk_shape, dtype=np.dtype("complex64"))
        if not _kernel_cuda.fused_c128_to_c64_gemm(
                operands[a_idx], big_chunk, fused_out,
                m_dim, chunk_n, k_dim):
            return None
        if first_out_shape is None:
            first_out_shape = chunk_shape
        rem_terms: list[str] = []
        rem_ops: list[Any] = []
        for term, op in zip(base_terms, base_ops):
            rem_terms.append(term)
            if split_lab is not None and split_lab in term:
                axis = term.index(split_lab)
                selector = [slice(None)] * len(term)
                selector[axis] = slice(start, end)
                op = op[tuple(selector)]
            rem_ops.append(_cast(op, low_dtype))
        rem_terms.append(rhs)
        rem_ops.append(fused_out)
        rem_eq = ",".join(rem_terms) + "->" + out
        result = _api.contract(rem_eq, *rem_ops, optimize=fused_optimize,
                               kernel_force="generic", profile=False, cache=cache,
                               as_equivalence=False)
        total = result if total is None else total + result
        del fused_out
    global _LAST_FUSION
    _LAST_FUSION = {
        "equation": equation,
        "step": einsum_str,
        "m": int(m_dim), "n": int(n_dim), "k": int(k_dim),
        "huge_elements": int(_prod(shapes[b_idx])),
        "huge_operand": int(b_idx),
        "split_label": split_lab,
        "chunks": len(chunk_ranges),
        "chunk_shape": list(first_out_shape or out_shape),
        "plan_optimize": str(fused_optimize),
    }
    return total


def _chunked_low_fallback(equation: str, operands: Sequence[Any], low_dtype: Any,
                         *, optimize: Any, cache: bool | None) -> Any | None:
    """CPU（numpy）低精度段的巨大输入分块 cast+收缩（内存优化）。

    当存在唯一巨大操作数（≥ :data:`FUSED_GPU_MIN_ELEMENTS`）且其某个轴标签不在最终
    输出里时，沿该轴把巨大操作数（以及含同一标签的其余操作数）切片，逐块 cast 到
    低精度并计算剩余方程，最后累加各块结果（线性）。避免一次 cast 整份巨大张量：
    `production` 的 4.1 GB c128 `ekfl` → c64 副本 1953 MiB，分 4 块后流水线
    cast+计算峰值 ~1.5 GiB（3 块并存）；不匹配/小张量/非 numpy 时返回 None 走原路径。
    """
    from . import _api
    import numpy as np

    if _array_family(operands) != "numpy" or not operands:
        return None
    try:
        low_name = _dtype_name(low_dtype)
    except Exception:  # noqa: BLE001
        return None
    terms, out = _parse_equation(equation)
    if len(terms) != len(operands):
        return None
    shapes = [tuple(int(x) for x in getattr(op, "shape", ())) for op in operands]
    huge = [i for i, shape in enumerate(shapes)
            if _prod(shape) >= FUSED_GPU_MIN_ELEMENTS]
    if len(huge) != 1:
        return None
    huge_idx = huge[0]
    if any(len(term) != len(shape) for term, shape in zip(terms, shapes)):
        return None
    huge_term = terms[huge_idx]
    # 选巨大操作数的一个不在最终输出里的轴；优先第 0 轴（切片连续）
    split_axis = None
    for axis, lab in enumerate(huge_term):
        if lab not in out:
            split_axis = axis
            if axis == 0:
                break
    if split_axis is None:
        return None
    split_lab = huge_term[split_axis]
    if any(term.count(split_lab) != (1 if split_lab in term else 0)
           for term in terms):
        return None
    extent = shapes[huge_idx][split_axis]
    if extent < 2:
        return None
    low_elements = _prod(shapes[huge_idx])
    chunks = (low_elements + CHUNKED_LOW_TARGET_ELEMENTS - 1) // CHUNKED_LOW_TARGET_ELEMENTS
    if chunks < 2:
        # 元素数本身已低于目标但仍是巨大输入：至少拆成使内存减半的块
        chunks = 2
    if chunks > extent:
        chunks = extent
    ranges = [((i * extent) // chunks, ((i + 1) * extent) // chunks)
              for i in range(chunks)]
    ranges = [(a, b) for a, b in ranges if b > a]
    if len(ranges) < 2:
        return None
    pre: list[Any] = [None] * len(operands)
    split_specs: list[tuple[int, int]] = []
    for idx, (term, op) in enumerate(zip(terms, operands)):
        if split_lab in term:
            split_specs.append((idx, term.index(split_lab)))
        else:
            pre[idx] = _cast(op, low_dtype)

    def _build_sub_ops(start: int, end: int) -> list[Any]:
        sub_ops: list[Any] = list(pre)
        for idx, axis in split_specs:
            selector = [slice(None)] * len(terms[idx])
            selector[axis] = slice(start, end)
            sub_ops[idx] = _cast(operands[idx][tuple(selector)], low_dtype)
        return sub_ops

    # 最多 CHUNKED_LOW_WORKERS 路并行 cast + 流水线收缩（numpy astype 释放 GIL；
    # production 4 块各 512 MiB：任何时刻最多 3 块低精度中间体同时存活，约
    # +1.5 GiB，仍低于 opt_einsum 的一半）。原先按批 3+1：最后一块要等前 3 块
    # 全部算完才单独 cast；现在每释放一块就立即提交下一块，第四块 cast 与前 3 块
    # 的计算重叠，同时仍保持 3 块内存上限。线程池异常退回逐块串行。
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    total: Any = None
    pending: deque = deque()
    sub_ops = None
    try:
        pool = ThreadPoolExecutor(max_workers=CHUNKED_LOW_WORKERS)
        try:
            next_chunk = 0
            while next_chunk < len(ranges) and len(pending) < CHUNKED_LOW_WORKERS:
                start, end = ranges[next_chunk]
                pending.append(pool.submit(_build_sub_ops, start, end))
                next_chunk += 1
            while pending:
                future = pending.popleft()
                sub_ops = future.result()
                del future  # 释放 Future 对已完成子操作数列表的引用
                part = _api.contract(equation, *sub_ops, optimize=optimize,
                                     kernel_force="generic", profile=False,
                                     cache=cache, as_equivalence=False)
                total = part if total is None else total + part
                del part, sub_ops
                sub_ops = None
                if next_chunk < len(ranges):
                    start, end = ranges[next_chunk]
                    pending.append(pool.submit(_build_sub_ops, start, end))
                    next_chunk += 1
        finally:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True)
    except Exception:  # noqa: BLE001 - 线程失败时退回串行，不改变数值
        pending.clear()
        sub_ops = None
        total = None
        for start, end in ranges:
            sub_ops = _build_sub_ops(start, end)
            part = _api.contract(equation, *sub_ops, optimize=optimize,
                                 kernel_force="generic", profile=False, cache=cache,
                                 as_equivalence=False)
            total = part if total is None else total + part
            del part, sub_ops
            sub_ops = None
    global _LAST_CHUNKED
    _LAST_CHUNKED = {
        "equation": equation,
        "split_label": split_lab,
        "split_axis": int(split_axis),
        "chunks": len(ranges),
        "huge_elements": int(low_elements),
        "low_dtype": low_name,
    }
    return total


_LOW_EXPR_CACHE: dict[tuple[Any, ...], Any] = {}
_LOW_EXPR_CACHE_LIMIT = 64
_LAST_LOW_IMPL: str | None = None


def _opt_expression_contract(equation: str, low_ops: Sequence[Any], *,
                             optimize: Any) -> Any | None:
    """GPU 低精度段（generic 引擎）的缓存 ``opt_einsum.contract_expression`` 快路径。

    实测 DCU spin2_c3 低精度段（7 算子、complex64、274M flops）：
    ``opt_einsum`` 预编译表达式 0.848 ms vs pyqsw generic 1.261 ms（省去每步
    ``_api``/``_execute`` Python 调度）；表达式按 ``(方程, 形状, dtype, 设备,
    optimize)`` 缓存，不持有张量。仅 torch-CUDA / cupy 生效；缺 opt_einsum、
    非 GPU 或任何异常返回 None，调用方回落原 generic 路径。
    """
    family = _array_family(low_ops)
    if family == "torch":
        try:
            if not all(bool(getattr(op, "is_cuda", False)) for op in low_ops):
                return None
            devices = {str(getattr(op, "device", "")) for op in low_ops}
            if len(devices) != 1:
                return None
            device = devices.pop()
        except Exception:  # noqa: BLE001
            return None
    elif family == "cupy":
        device = str(getattr(low_ops[0], "device", "cupy")) if low_ops else "cupy"
    else:
        return None
    if not low_ops:
        return None
    try:
        import opt_einsum as oe
        from ._kernel_force import opt_einsum_path_name
    except Exception:  # noqa: BLE001
        return None
    path_name = opt_einsum_path_name(optimize)
    if path_name is None:
        return None
    try:
        shapes = tuple(tuple(int(x) for x in op.shape) for op in low_ops)
        dtype = _dtype_name(low_ops[0].dtype)
    except Exception:  # noqa: BLE001
        return None
    key = (str(equation), shapes, dtype, device, family, str(path_name))
    expression = _LOW_EXPR_CACHE.get(key)
    if expression is None:
        try:
            expression = oe.contract_expression(equation, *shapes,
                                                optimize=path_name)
        except Exception:  # noqa: BLE001
            return None
        if len(_LOW_EXPR_CACHE) >= _LOW_EXPR_CACHE_LIMIT:
            _LOW_EXPR_CACHE.clear()
        _LOW_EXPR_CACHE[key] = expression
    try:
        return expression(*low_ops)
    except Exception:  # noqa: BLE001 - 表达式不能处理该布局时回落 generic
        _LOW_EXPR_CACHE.pop(key, None)
        return None


def _low_contract(equation: str, operands: Sequence[Any], low_dtype: Any,
                  high_dtype: Any, *, engine: str, optimize: Any,
                  cache: bool | None) -> Any:
    """低精度段的一次收缩。

    能走原生转换时**不复制输入**：``convert_to`` 让 dedicated 在 pack 时逐元素转换
    （读双精度、写单精度），省掉 Python 侧整份 ``astype`` 副本；否则退回"先 cast
    再通用路径"。后端按操作数所在设备选（numpy→KUPL，cupy/torch-CUDA→CUDA）。

    **分块优先**：若 :func:`block_plan` 认为这段该分块（大中间体），则按标签分块、
    逐块低精度收缩并拼进输出（内存降数倍，时间基本不变，见 :data:`BLOCK_ENV`）。
    分块与原生转换互斥：分块自己 cast 一次，不再走 ``convert_to``。
    """
    global _LAST_BLOCK, _LAST_FUSION, _LAST_CHUNKED, _LAST_LOW_IMPL
    _LAST_BLOCK = None
    _LAST_FUSION = None
    _LAST_CHUNKED = None
    _LAST_LOW_IMPL = None
    from . import _api

    if _blocking_operands(operands):
        shapes = tuple(tuple(int(d) for d in op.shape) for op in operands)
        family = _array_family(operands)
        target = (BLOCK_GPU_TARGET_CHUNKS if family in ("torch", "cupy")
                  else BLOCK_TARGET_CHUNKS)
        plan = block_plan(equation, shapes, low_dtype, optimize=optimize, cache=cache,
                          target_chunks=target, plan_score=family in ("torch", "cupy"))
        if plan is not None:
            _LAST_BLOCK = plan
            return _blocked_contract(equation, operands, low_dtype, engine=engine,
                                     optimize=optimize, cache=cache, plan=plan)

    fused = _fused_gpu_first_step(
        equation, operands, low_dtype, high_dtype, optimize=optimize, cache=cache)
    if fused is not None:
        return fused
    chunked = _chunked_low_fallback(
        equation, operands, low_dtype, optimize=optimize, cache=cache)
    if chunked is not None:
        return chunked
    native = _native_convert_backend(operands, low_dtype) if engine == "dedicated" else None
    if native is not None:
        # 后端的 ``convert_to`` 记的是**numpy dtype**（torch 张量的 dtype 不能喂给
        # ``np.dtype``）；两个后端都按它查 ``_CONVERT_DTYPE_IDS``。
        import numpy as np
        with native.convert_to(np.dtype(_dtype_name(low_dtype))):
            return _api.contract(equation, *operands, optimize=optimize,
                                 kernel_force="dedicated", profile=False,
                                 cache=cache, as_equivalence=False)
    low_ops = [_cast(op, low_dtype) for op in operands]
    if engine == "generic":
        fast = _opt_expression_contract(equation, low_ops, optimize=optimize)
        if fast is not None:
            _LAST_LOW_IMPL = "opt_expression"
            return fast
        _LAST_LOW_IMPL = "generic"
    return _api.contract(equation, *low_ops, optimize=optimize,
                         kernel_force=engine, profile=False, cache=cache,
                         as_equivalence=False)


def _try_outer_product(equation: str, operands: Sequence[Any]) -> Any | None:
    """双精度段 2 操作数纯外积（无共享 label）走广播乘法，省 torch.einsum 调度。

    如 spin2_c3 的 ``gi,Psr->Pgirs``：两操作数 label 不相交、输出包含全部 label，
    即纯外积（无求和/无乘法累加）。返回 ``None`` 表示不匹配或异常，调用方回落
    backend einsum。
    """
    try:
        if len(operands) != 2:
            return None
        terms, out = _parse_equation(equation)
        if len(terms) != 2 or len(out) != len(set(out)):
            return None
        t0, t1 = terms
        if len(t0) != len(set(t0)) or len(t1) != len(set(t1)):
            return None
        if set(t0) & set(t1):
            return None
        if len(out) != len(t0) + len(t1) or set(out) != set(t0) | set(t1):
            return None
        shapes = [tuple(int(x) for x in getattr(op, "shape", ())) for op in operands]
        sizes: dict[str, int] = {}
        for term, shape in zip(terms, shapes):
            if len(term) != len(shape):
                return None
            for lab, dim in zip(term, shape):
                sizes[lab] = dim
        pos = {lab: i for i, lab in enumerate(out)}
        views: list[Any] = []
        for term, op in zip(terms, operands):
            order = sorted(term, key=lambda lab: pos[lab])
            perm = [term.index(lab) for lab in order]
            if perm != list(range(len(term))):
                permute = getattr(op, "permute", None)
                view = permute(perm) if callable(permute) else op.transpose(perm)
            else:
                view = op
            new_shape = [1] * len(out)
            for lab in order:
                new_shape[pos[lab]] = sizes[lab]
            views.append(view.reshape(tuple(new_shape)))
        return views[0] * views[1]
    except Exception:  # noqa: BLE001 - 非纯外积/布局异常回落 backend einsum
        return None


def _double_stage_contract(equation: str, operands: Sequence[Any], *,
                           optimize: Any, cache: bool | None) -> Any:
    """双精度段（``final_eq`` / ``prefix`` 的 ``first_eq``）的一次收缩。

    引擎按家族取实测最快者，失败一律回落 ``generic``（与历史行为一致）：

    * numpy → ``dedicated``（``mij,ijmst->st`` 实测 1.26 ms vs generic 2.47 ms）；
    * torch/cupy → ``backend``（后端自己的 einsum；DCU 实测 3.4 ms vs generic
      18.6 ms——后者在这个 2 算子方程上走原生 v2 计划，每次付重编译开销）。
    """
    from . import _api

    def _generic() -> Any:
        return _api.contract(equation, *operands, optimize=optimize,
                             kernel_force="generic", profile=False,
                             cache=cache, as_equivalence=False)

    family = _array_family(operands)
    if family == "numpy":
        try:
            return _api.contract(equation, *operands, optimize=optimize,
                                 kernel_force="dedicated", profile=False,
                                 cache=cache, as_equivalence=False)
        except _kernel_force.KernelUnavailableError:
            return _generic()
    if family in ("torch", "cupy"):
        outer = _try_outer_product(equation, operands)
        if outer is not None:
            return outer
        try:
            # 直接调后端 einsum（与 kernel_force="backend" 同路，省内层
            # _api.contract 的画像/强制/等价检查；外层 mixed 会写回 ran='mixed'）。
            return _api._backend_einsum(_api.parse_backend(operands),
                                        equation, operands)
        except Exception:  # noqa: BLE001 - 后端 einsum 失败时退回通用路径
            return _generic()
    return _generic()


def _small_output_reduction(subscripts: str, operands: Sequence[Any]) -> bool:
    """方程输出元素数 ≤ 输入总元素数的 25%（纯归约型小输出，如 corr_overlap）。"""
    try:
        terms, out = _parse_equation(subscripts)
        if len(terms) != len(operands):
            return False
        sizes: dict[str, int] = {}
        total_in = 0
        for term, op in zip(terms, operands):
            shape = tuple(int(x) for x in getattr(op, "shape", ()))
            if len(term) != len(shape):
                return False
            for lab, dim in zip(term, shape):
                if lab in sizes and sizes[lab] != dim:
                    return False
                sizes[lab] = dim
            total_in += _prod(shape)
        out_elems = _prod(sizes[lab] for lab in out)
        return total_in > 0 and out_elems <= total_in * 0.25
    except Exception:  # noqa: BLE001
        return False


def default_route_supported(subscripts: Any,
                            operands: Sequence[Any]) -> bool:
    """未指定 ``kernel_force`` 且 tune 关闭时，本式是否可用默认 ``mixed+auto`` 路由。

    只接受两操作数以上、字符串方程、同一种 float/complex dtype（float32/64、
    complex64/128）、无省略号/重复标签且每个 term 长度匹配形状的表达式；其余
    （单算子、``out=``、非字符串、``specialize=False`` 等）由调用方回落旧 generic。
    """
    if not isinstance(subscripts, str) or len(operands) < 2:
        return False
    if "..." in subscripts:
        return False
    try:
        terms, out = _parse_equation(subscripts)
    except Exception:  # noqa: BLE001
        return False
    if len(terms) != len(operands):
        return False
    try:
        names = []
        for term, op in zip(terms, operands):
            shape = getattr(op, "shape", None)
            if shape is None or len(term) != len(shape):
                return False
            names.append(_dtype_name(op.dtype))
    except Exception:  # noqa: BLE001
        return False
    if not names or any(name != names[0] for name in names):
        return False
    if names[0] not in ("complex128", "float64", "complex64", "float32"):
        return False
    # 必须存在真正的缩并标签（出现在 >=2 个 term 且不在输出里）；纯外积/逐元素
    # 没有可降精度的“主体收缩”，保持旧 generic 路径。
    seen_counts: dict[str, int] = {}
    for term in terms:
        for lab in set(term):
            seen_counts[lab] = seen_counts.get(lab, 0) + 1
    if not any(count >= 2 and lab not in out for lab, count in seen_counts.items()):
        return False
    return True


def _batched_basis_contract_plan(subscripts: str,
                                 operands: Sequence[Any]) -> dict[str, Any] | None:
    """识别 ``A[batch, freeA, k] * B[freeB, batch, k] -> C[freeB, batch, freeA]``。

    格点 QCD 色基顶点收缩（如 ``zyxcd,nzyxd->nzyxc``：batch 是格点，``freeA`` 是
    色基、``freeB`` 是传播子端点）在双精度下是批处理的 ``M×N×K`` 小矩阵乘；CUDA
    融合核按批内线程并行一次读完/写完，避免 torch/generic 的逐批调度。不匹配或
    ``M/K`` 超出 4×4 融合核覆盖范围时返回 ``None``，调用方保持原路径。
    """
    try:
        if not isinstance(subscripts, str) or len(operands) != 2:
            return None
        terms, out = _parse_equation(subscripts)
        if len(terms) != 2 or len(out) != len(set(out)):
            return None
        shapes = [tuple(int(x) for x in getattr(op, "shape", ())) for op in operands]
        if any(len(term) != len(shape) for term, shape in zip(terms, shapes)):
            return None
        sizes: dict[str, int] = {}
        for term, shape in zip(terms, shapes):
            if len(term) != len(set(term)):
                return None
            for lab, dim in zip(term, shape):
                if dim <= 0:
                    return None
                if lab in sizes and sizes[lab] != dim:
                    return None
                sizes[lab] = dim
        if any(lab not in sizes for lab in out):
            return None
        shared = set(terms[0]) & set(terms[1])
        batch = shared & set(out)
        contracted = shared - set(out)
        if not batch or not contracted:
            return None

        def orient(ta: str, tb: str) -> tuple[str, str, str, str] | None:
            bseq = "".join(lab for lab in ta if lab in batch)
            if "".join(lab for lab in tb if lab in batch) != bseq:
                return None
            f_a = "".join(lab for lab in ta if lab not in shared)
            f_b = "".join(lab for lab in tb if lab not in shared)
            gseq = "".join(lab for lab in ta if lab in contracted)
            if gseq != "".join(lab for lab in tb if lab in contracted):
                return None
            if not f_a or not f_b:
                return None
            if (ta != bseq + f_a + gseq or tb != f_b + bseq + gseq
                    or out != f_b + bseq + f_a):
                return None
            return bseq, f_a, f_b, gseq

        a_idx, b_idx = 0, 1
        verdict = orient(terms[0], terms[1])
        if verdict is None:
            verdict = orient(terms[1], terms[0])
            if verdict is None:
                return None
            a_idx, b_idx = 1, 0
        bseq, f_a, f_b, gseq = verdict
        m_dim = _prod(sizes[lab] for lab in f_a)
        n_dim = _prod(sizes[lab] for lab in f_b)
        k_dim = _prod(sizes[lab] for lab in gseq)
        b_dim = _prod(sizes[lab] for lab in bseq)
        if not (1 <= m_dim <= 4 and 1 <= k_dim <= 4 and n_dim > 0
                and b_dim > 0 and n_dim <= 65535):
            return None
        return {
            "a_index": a_idx,
            "b_index": b_idx,
            "batch": b_dim,
            "m": m_dim,
            "n": n_dim,
            "k": k_dim,
            "out_shape": tuple(sizes[lab] for lab in out),
        }
    except Exception:  # noqa: BLE001 - 形态识别失败按不支持处理
        return None


def _inner_contract_plan(subscripts: str,
                         operands: Sequence[Any]) -> dict[str, Any] | None:
    """识别 ``A[freeA, batch] * B[freeB, batch] -> C[freeA, freeB]`` 形态。"""
    try:
        if not isinstance(subscripts, str) or len(operands) != 2:
            return None
        terms, out = _parse_equation(subscripts)
        if len(terms) != 2 or len(out) != len(set(out)):
            return None
        shapes = [tuple(int(x) for x in getattr(op, "shape", ())) for op in operands]
        if any(len(term) != len(shape) for term, shape in zip(terms, shapes)):
            return None
        sizes: dict[str, int] = {}
        for term, shape in zip(terms, shapes):
            if len(term) != len(set(term)):
                return None
            for lab, dim in zip(term, shape):
                if dim <= 0:
                    return None
                if lab in sizes and sizes[lab] != dim:
                    return None
                sizes[lab] = dim
        if any(lab not in sizes for lab in out):
            return None
        for a_idx, b_idx in ((0, 1), (1, 0)):
            ta, tb = terms[a_idx], terms[b_idx]
            shared = set(ta) & set(tb)
            if not shared or shared & set(out):
                continue
            free_a = "".join(lab for lab in ta if lab not in shared)
            free_b = "".join(lab for lab in tb if lab not in shared)
            batch = "".join(lab for lab in ta if lab in shared)
            if not free_a or not free_b:
                continue
            if (ta != free_a + batch
                    or tb != free_b + "".join(lab for lab in tb if lab in shared)
                    or "".join(lab for lab in tb if lab in shared) != batch
                    or out != free_a + free_b):
                continue
            rows_a = _prod(sizes[lab] for lab in free_a)
            rows_b = _prod(sizes[lab] for lab in free_b)
            k_dim = _prod(sizes[lab] for lab in batch)
            limit = 2 ** 31 - 1
            if not (0 < rows_a <= limit and 0 < rows_b <= limit
                    and 0 < k_dim <= limit):
                continue
            return {
                "a_index": a_idx,
                "b_index": b_idx,
                "rows_a": rows_a,
                "rows_b": rows_b,
                "k": k_dim,
                "out_shape": tuple(sizes[lab] for lab in out),
            }
        return None
    except Exception:  # noqa: BLE001
        return None


def _fused_inner_contract(subscripts: str, operands: Sequence[Any],
                          high_dtype: Any) -> Any | None:
    """GPU c128 重叠内积 ``A[freeA,batch] @ B[freeB,batch]^T`` 融合核；失败返回 None。"""
    from . import _kernel_cuda
    import numpy as np

    if _dtype_name(high_dtype) != "complex128":
        return None
    family = _array_family(operands)
    if family not in ("torch", "cupy"):
        return None
    plan = _inner_contract_plan(subscripts, operands)
    if plan is None:
        return None
    if family == "torch":
        try:
            import torch
            if not all(bool(getattr(op, "is_cuda", False)) and op.is_contiguous()
                       for op in operands):
                return None
            out = torch.empty(plan["out_shape"], dtype=torch.complex128,
                              device=operands[0].device)
        except Exception:  # noqa: BLE001
            return None
    else:
        try:
            import cupy as cp
            if not all(bool(op.flags["C_CONTIGUOUS"]) for op in operands):
                return None
            out = cp.empty(plan["out_shape"], dtype=np.dtype("complex128"))
        except Exception:  # noqa: BLE001
            return None
    if not _kernel_cuda.inner_c128_contract(
            operands[plan["a_index"]], operands[plan["b_index"]], out,
            plan["rows_a"], plan["rows_b"], plan["k"]):
        return None
    return out


def _fused_batched_basis_contract(subscripts: str, operands: Sequence[Any],
                                  high_dtype: Any) -> Any | None:
    """GPU c128 批处理色基收缩融合核；不匹配/无原生符号/非连续时返回 ``None``。"""
    from . import _kernel_cuda
    import numpy as np

    if _dtype_name(high_dtype) != "complex128":
        return None
    family = _array_family(operands)
    if family not in ("torch", "cupy"):
        return None
    plan = _batched_basis_contract_plan(subscripts, operands)
    if plan is None:
        return None
    if family == "torch":
        try:
            import torch
            if not all(bool(getattr(op, "is_cuda", False)) and op.is_contiguous()
                       for op in operands):
                return None
            out = torch.empty(plan["out_shape"], dtype=torch.complex128,
                              device=operands[0].device)
        except Exception:  # noqa: BLE001
            return None
    else:
        try:
            import cupy as cp
            if not all(bool(op.flags["C_CONTIGUOUS"]) for op in operands):
                return None
            out = cp.empty(plan["out_shape"], dtype=np.dtype("complex128"))
        except Exception:  # noqa: BLE001
            return None
    if not _kernel_cuda.batched_basis_c128_contract(
            operands[plan["a_index"]], operands[plan["b_index"]], out,
            plan["batch"], plan["m"], plan["n"], plan["k"]):
        return None
    return out


def _declined(subscripts: str, operands: Sequence[Any], high_dtype: Any, *,
              optimize: Any, cache: bool | None) -> tuple[Any, dict[str, Any]]:
    """没有可行切分时的正确退化：**按双精度直跑**，一个元素都不降精度。

    早期实现会退回"整式低精度"（``whole_low``），但那在输入主导的实例上是纯亏：
    既没省下算力，又白付一份 cast。代价模型判定"切分无收益"时，正确动作是**不做
    mixed**——``LAST_MIXED['mode']='declined'`` 把这件事如实记账。

    GPU 上另有两条可选双精度加速：批处理色基收缩（``zyxcd,nzyxd->nzyxc``）走
    CUDA 融合核（``declined_engine='cuda_fused_batch_c128'``）；纯归约小输出走
    backend。都不匹配时回落 generic。
    """
    from . import _api
    if isinstance(subscripts, str):
        fused = _fused_batched_basis_contract(subscripts, operands, high_dtype)
        engine_name = "cuda_fused_batch_c128"
        if fused is None:
            fused = _fused_inner_contract(subscripts, operands, high_dtype)
            engine_name = "cuda_fused_inner_c128"
        if fused is not None:
            return fused, {
                "mode": "declined",
                "split": None,
                "low_dtype": str(high_dtype),
                "high_dtype": str(high_dtype),
                "low_kernel": "none",
                "low_kernel_note": "no beneficial split (cost model)",
                "declined_engine": engine_name,
                "native_convert": False,
                "whole_low": False,
            }
    # GPU（torch-CUDA/cupy）上纯归约型小输出方程（如 corr_overlap 的
    # ``nzyxc,mzyxc->nm``，输出元素 ≪ 输入元素）走 backend 的 torch.einsum 比
    # pyqsw generic 快（DCU 0.855 vs 2.215 ms）；大输出收缩（basis_vertex 约 1:1）
    # 保持 generic（6.61 vs backend 7.08 ms）。CPU numpy 一律 generic。
    use_backend = False
    if isinstance(subscripts, str):
        family = _array_family(operands)
        if family == "cupy":
            use_backend = True
        elif family == "torch":
            try:
                use_backend = bool(getattr(operands[0], "is_cuda", False))
            except Exception:  # noqa: BLE001
                use_backend = False
    if use_backend and not _small_output_reduction(subscripts, operands):
        use_backend = False
    if use_backend:
        try:
            # 直接后端 einsum：绕过内层 _api.contract 的画像/强制标签/等价检查
            # （外层 mixed 已记 _LAST_KERNEL='mixed'；小输出归约省 ~0.05–0.25 ms）。
            result = _api._backend_einsum(_api.parse_backend(operands),
                                          subscripts, operands)
            engine_note = "backend (torch.einsum, small-output reduction)"
        except Exception:  # noqa: BLE001 - backend 失败按 generic 正确退化
            result = _api.contract(subscripts, *operands, optimize=optimize,
                                   kernel_force="generic", profile=False, cache=cache,
                                   as_equivalence=False)
            engine_note = "generic (backend unavailable)"
    else:
        result = _api.contract(subscripts, *operands, optimize=optimize,
                               kernel_force="generic", profile=False, cache=cache,
                               as_equivalence=False)
        engine_note = "generic"
    return result, {
        "mode": "declined",
        "split": None,
        "low_dtype": str(high_dtype),
        "high_dtype": str(high_dtype),
        "low_kernel": "none",
        "low_kernel_note": "no beneficial split (cost model)",
        "declined_engine": engine_note,
        "native_convert": False,
        "whole_low": False,
    }


def _prefix_run(plan: dict[str, Any], operands: Sequence[Any], low_dtype: Any,
                high_dtype: Any, *, optimize: Any, cache: bool | None,
                low_kernel: str) -> tuple[Any, dict[str, Any]]:
    """``prefix`` 模式：先双精度吃下 ``pick``（大算子在这里，**不 cast**），
    再把它产出的中间体与其余操作数一起降到低精度收尾。若 ``pick`` 是单操作数
    纯转置，跳过双精度转置并把原操作数直接纳入低精度段（见
    :func:`_prefix_permutation_low_equation`）。"""
    from . import _api

    pick = tuple(plan["pick_index"])
    rest = tuple(plan["rest_index"])
    pick_ops = [operands[i] for i in pick]
    rest_ops = [operands[i] for i in rest]
    skip_permutation = bool(plan.get("_skip_prefix_permutation"))

    import numpy as np
    high_itemsize = float(np.dtype(_dtype_name(high_dtype)).itemsize)
    low_itemsize = float(np.dtype(_dtype_name(low_dtype)).itemsize)
    if skip_permutation:
        # 第一段是单操作数纯转置：跳过双精度转置与中间体 cast，直接把原操作数
        # 纳入低精度段（转置与降精度可交换且无算术损失）。
        low_eq = plan["_permutation_low_eq"]
        low_operands = list(rest_ops) + pick_ops
    else:
        opt_first = _stage_optimize(
            plan["first_eq"], [tuple(o.shape) for o in pick_ops], optimize, cache,
            itemsize=high_itemsize)
        mid_high = _double_stage_contract(plan["first_eq"], pick_ops, optimize=opt_first,
                                          cache=cache)
        # torch.einsum/cupy 的轻量外积/转置结果可能是非连续视图；低精度 dedicated 要求
        # C-contiguous，提前定型（小中间体，复制可忽略）避免自动引擎每次尝试失败回退
        # （spin2_c3 DCU：0.68 ms 开销）。generic 走缓存 opt_einsum 表达式可直接吃
        # 非连续视图（cast 保留 stride），省掉这次拷贝；numpy 保持原样。
        if low_kernel == "dedicated" and _array_family([mid_high]) in ("torch", "cupy"):
            mid_high = _contiguous_chunk(mid_high)
        low_eq = plan["second_eq"]
        low_operands = list(rest_ops) + [mid_high]

    native_convert = (low_kernel == "dedicated" and
                      _native_convert_backend(low_operands, low_dtype)
                      is not None)
    name, engine_reason = "generic", "disabled-by-caller"
    if low_kernel == "dedicated":
        name, engine_reason = "dedicated", None
    elif low_kernel == "generic" and _LAST_ENGINE_NOTE:
        engine_reason = _LAST_ENGINE_NOTE
    opt_second = _stage_optimize(
        low_eq, [tuple(o.shape) for o in low_operands],
        optimize, cache, itemsize=low_itemsize)
    try:
        out_low = _low_contract(low_eq, low_operands,
                                low_dtype, high_dtype, engine=name,
                                optimize=opt_second, cache=cache)
    except _kernel_force.KernelUnavailableError as exc:
        if name != "dedicated":
            raise
        name, engine_reason = "generic", f"dedicated unavailable: {exc}".splitlines()[0]
        native_convert = False
        out_low = _low_contract(low_eq, low_operands,
                                low_dtype, high_dtype, engine="generic",
                                optimize=opt_second, cache=cache)
    block = _LAST_BLOCK
    if block is not None:
        native_convert = False
    record = {
        "mode": "prefix",
        "split": list(pick),
        "first_eq": plan["first_eq"],
        "second_eq": plan["second_eq"],
        "first_permutation_skipped": skip_permutation,
        "low_eq": plan.get("_permutation_low_eq", plan["second_eq"]),
        "mid": plan["mid"],
        "mid_shape": list(plan["mid_shape"]),
        "low_dtype": str(low_dtype),
        "high_dtype": str(high_dtype),
        "low_kernel": name,
        "low_kernel_note": engine_reason,
        "native_convert": native_convert,
        "low_engine_impl": _LAST_LOW_IMPL,
        "block": dict(block) if block is not None else None,
        "fused_convert_gemm": dict(_LAST_FUSION) if _LAST_FUSION is not None else None,
        "chunked_cast": dict(_LAST_CHUNKED) if _LAST_CHUNKED is not None else None,
        "estimate": plan.get("estimate"),
        "full_cost": plan.get("full_cost"),
        "gain": plan.get("gain"),
        "whole_low": False,
    }
    return _cast(out_low, high_dtype), record


def _split_run(plan: dict[str, Any], operands: Sequence[Any], low_dtype: Any,
               high_dtype: Any, *, optimize: Any, cache: bool | None,
               low_kernel: str) -> tuple[Any, dict[str, Any]]:
    from . import _api

    pick = tuple(plan["split"])
    rest_index = tuple(plan["rest_index"])
    pick_ops = [operands[i] for i in pick]
    rest_ops = [operands[i] for i in rest_index]

    native_convert = (low_kernel == "dedicated" and
                      _native_convert_backend(rest_ops, low_dtype) is not None)
    name, engine_reason = "generic", "disabled-by-caller"
    if low_kernel == "dedicated":
        name, engine_reason = "dedicated", None
    elif low_kernel == "generic" and _LAST_ENGINE_NOTE:
        engine_reason = _LAST_ENGINE_NOTE
    import numpy as np
    high_itemsize = float(np.dtype(_dtype_name(high_dtype)).itemsize)
    low_itemsize = float(np.dtype(_dtype_name(low_dtype)).itemsize)
    opt_rest = _stage_optimize(
        plan["rest_eq"], [tuple(o.shape) for o in rest_ops], optimize, cache,
        itemsize=low_itemsize)
    try:
        mid_low = _low_contract(plan["rest_eq"], rest_ops, low_dtype, high_dtype,
                                engine=name, optimize=opt_rest, cache=cache)
    except _kernel_force.KernelUnavailableError as exc:
        if name != "dedicated":
            raise
        name, engine_reason = "generic", f"dedicated unavailable: {exc}".splitlines()[0]
        native_convert = False
        mid_low = _low_contract(plan["rest_eq"], rest_ops, low_dtype, high_dtype,
                                engine="generic", optimize=opt_rest, cache=cache)
    block = _LAST_BLOCK
    if block is not None:
        native_convert = False
    mid = _cast(mid_low, high_dtype)
    opt_final = _stage_optimize(
        plan["final_eq"], [tuple(o.shape) for o in pick_ops] + [tuple(mid.shape)],
        optimize, cache, itemsize=high_itemsize)
    result = _double_stage_contract(plan["final_eq"], list(pick_ops) + [mid],
                                    optimize=opt_final, cache=cache)
    record = {
        "mode": "outsider",
        "split": list(pick),
        "rest_eq": plan["rest_eq"],
        "final_eq": plan["final_eq"],
        "mid": plan["mid"],
        "mid_shape": list(plan["mid_shape"]),
        "low_dtype": str(low_dtype),
        "high_dtype": str(high_dtype),
        "low_kernel": name,
        "low_kernel_note": engine_reason,
        "native_convert": native_convert,
        "low_engine_impl": _LAST_LOW_IMPL,
        "block": dict(block) if block is not None else None,
        "estimate": plan.get("estimate"),
        "full_cost": plan.get("full_cost"),
        "gain": plan.get("gain"),
        "whole_low": False,
    }
    return result, record


# ── 纯工具 ───────────────────────────────────────────────────────────────────


def _parse_equation(subscripts: str) -> tuple[list[str], str]:
    """``"a,b->c"`` → ``(["a", "b"], "c")``；隐式输出按 numpy 口径（出现一次的标签，字典序）。

    ``mixed`` 拒绝 ``...``、空白外的特殊字符与操作数内重复标签（对角/迹）：这些形态要么
    没有可拆的项，要么拆开后语义不再等价，交给通用路径处理才是对的。
    """
    text = "".join(str(subscripts).split())
    if not text:
        raise ValueError("mixed 需要非空方程")
    if "..." in text:
        raise ValueError("mixed 不支持省略号（...）方程")
    lhs, arrow, rhs = text.partition("->")
    terms = lhs.split(",")
    if any(not term for term in terms):
        raise ValueError(f"mixed：方程 {subscripts!r} 有空操作数项")
    for term in terms:
        if len(set(term)) != len(term):
            raise ValueError(f"mixed：操作数 {term!r} 内有重复标签（对角/迹）")
    if arrow:
        out = rhs
        if len(set(out)) != len(out):
            raise ValueError(f"mixed：输出 {out!r} 内有重复标签")
    else:
        counts: dict[str, int] = {}
        for term in terms:
            for char in term:
                counts[char] = counts.get(char, 0) + 1
        out = "".join(sorted(char for char, n in counts.items() if n == 1))
    known = set("".join(terms))
    if not set(out) <= known:
        raise ValueError(f"mixed：输出标签 {out!r} 不在任何操作数里")
    return terms, out


def _label_sizes(terms: Sequence[str], shapes: Sequence[Sequence[int]]) -> dict[str, int]:
    if len(terms) != len(shapes):
        raise ValueError(f"操作数项数 {len(terms)} 与形状数 {len(shapes)} 不一致")
    size: dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        if len(term) != len(shape):
            raise ValueError(f"操作数 {term!r} 的秩 {len(term)} 与形状 {tuple(shape)} 不符")
        for char, extent in zip(term, shape):
            extent = int(extent)
            old = size.get(char)
            if old is not None and old != extent:
                raise ValueError(f"标签 {char!r} 的尺寸不一致：{old} vs {extent}")
            size[char] = extent
    return size


#: 子方程可用的规划器：`mixed` 在 ``optimize="auto"`` 时逐段择优。
#: 高元数上 dp/branch_2 的规划本身是分钟级，所以按元数设上限——超了只用 greedy。
STAGE_PLANNERS = ("greedy", "branch_2", "dp")
#: 分段规划器选择缓存：``(方程, 形状, itemsize)`` → ``(planner, score)``。``auto``
#: 每次调用都对 greedy/branch_2/dp 各算一遍 contract_path + 流量，DCU 小形状上约
#: 0.6–0.7 ms 固定开销（spin2_c3 auto 3.08 vs greedy 2.39 ms）；候选与结果只依赖
#: 方程/形状/itemsize，缓存后 auto 与贪心同速。
_STAGE_PLANNER_CACHE: dict[tuple[Any, ...], tuple[Any, float]] = {}
STAGE_PLANNER_MAX_OPERANDS = {"greedy": 99, "branch_2": 14, "dp": 12}


def _best_stage_planner(equation: str, shapes: Sequence[Sequence[int]], *,
                        cache: bool | None,
                        itemsize: float = _LOW_ITEMSIZE) -> tuple[Any, float]:
    """为一段子方程选规划器：返回 ``(optimizer, score)``，按
    ``opt_cost + FLOP_PER_BYTE × 拷贝流量`` 取最小。

    为什么值得：仓库自己的记录里 greedy 在个别式子上比最优序多做几百倍 FLOPs。
    `mixed` 把方程切成两段后，每段的元数都比整式低，正好是"多试两个规划器"
    成本可以接受、收益可能很大的区间。元数超过 :data:`STAGE_PLANNER_MAX_OPERANDS`
    的规划器直接跳过（它的规划耗时本身会吃掉收益）。

    为什么还要加流量项：内存主导的实例上，少做 flops 的序可能把大操作数整块转置
    拷贝（production 的 dp 序 2.06e9 flops 但要拷 3.9 GiB，greedy 序 4.71e9 flops
    零拷贝——实测后者快 ~1.8×）。纯 flops 会把这种计划挑错。
    """
    count = len(shapes)
    key = (str(equation),
           tuple(tuple(int(d) for d in s) for s in shapes),
           float(itemsize))
    if cache is not False:
        hit = _STAGE_PLANNER_CACHE.get(key)
        if hit is not None:
            return hit
    best: tuple[Any, float] | None = None
    for name in STAGE_PLANNERS:
        if count > STAGE_PLANNER_MAX_OPERANDS[name]:
            continue
        try:
            cost = _planned_cost(equation, shapes, optimize=name, cache=cache)
            traffic = _plan_copy_traffic(equation, shapes, optimize=name, cache=cache)
        except Exception:                       # noqa: BLE001 - 规划失败就跳过该规划器
            continue
        score = cost + FLOP_PER_BYTE * float(traffic) * float(itemsize)
        if best is None or score < best[1]:
            best = (name, score)
    result = best if best is not None else ("greedy", float("inf"))
    if cache is not False:
        if len(_STAGE_PLANNER_CACHE) >= _PLAN_CACHE_LIMIT:
            _STAGE_PLANNER_CACHE.clear()
        _STAGE_PLANNER_CACHE[key] = result
    return result


def _planned_cost(equation: str, shapes: Iterable[Sequence[int]], *,
                  optimize: Any, cache: bool | None) -> float:
    """一段方程的规划代价（``opt_cost``，Decimal → float）。"""
    return _planned_info(equation, shapes, optimize=optimize, cache=cache)[0]


def _planned_info(equation: str, shapes: Iterable[Sequence[int]], *,
                  optimize: Any, cache: bool | None) -> tuple[float, float]:
    """``(opt_cost, largest_intermediate)``：前者定时间，后者当内存代理。"""
    from . import _api

    _path, info = _api.contract_path(equation, *[tuple(int(x) for x in s) for s in shapes],
                                     shapes=True, optimize=optimize, cache=cache)
    return float(info.opt_cost), float(info.largest_intermediate)


def _plan_copy_traffic(equation: str, shapes: Sequence[Sequence[int]], *,
                       optimize: Any, cache: bool | None) -> int:
    """估计该收缩计划的**转置拷贝**流量（单位：元素·次；乘 itemsize 得字节）。

    逐步重放 ``contract_path`` 的 ``contraction_list``：

    * 每一步的输入张量若"非缩并轴在前、缩并轴在后"的排列不是恒等，
      ``tensordot`` 的 transpose+reshape 会整块拷贝一次 → 计 ``2×元素数``（读+写）；
    * 若两输入的自然缩并顺序与 einsum 输出串不一致，结果的 ``transpose`` 再拷一次。

    只用于代价建模（识别内存主导实例上"避开大张量拷贝"的序），不参与数值。
    """
    key = (equation, tuple(tuple(int(d) for d in s) for s in shapes), str(optimize))
    if cache is not False and key in _TRAFFIC_CACHE:
        return _TRAFFIC_CACHE[key]
    from . import _api

    terms, _out = _parse_equation(equation)
    if len(terms) != len(shapes):
        return 0
    sizes: dict[str, int] = {}
    for term, shape in zip(terms, shapes):
        if len(term) != len(shape):
            return 0
        for lab, dim in zip(term, shape):
            sizes[lab] = int(dim)
    _path, info = _api.contract_path(
        equation, *[tuple(int(d) for d in s) for s in shapes],
        shapes=True, optimize=optimize, cache=cache)
    work = [(term, tuple(int(d) for d in shape))
            for term, shape in zip(terms, shapes)]
    total = 0
    for inds, _idx_rm, einsum_str, _remaining, _blas in info.contraction_list:
        if len(inds) not in (1, 2) or any(idx < 0 or idx >= len(work) for idx in inds):
            # 只估二元（``greedy``/``dp`` 的计划都是）与一元步骤；其它形状不臆测。
            return 0
        picked = [work.pop(idx) for idx in inds]
        ins, out_sub = einsum_str.split("->")
        contracted = (set(ins) - {","}) - set(out_sub)
        for labels, shape in picked:
            perm = ([i for i, lab in enumerate(labels) if lab not in contracted] +
                    [i for i, lab in enumerate(labels) if lab in contracted])
            if perm != list(range(len(labels))):
                total += 2 * _prod(shape)
        if len(picked) == 2:
            natural = ("".join(lab for lab in picked[0][0] if lab not in contracted) +
                       "".join(lab for lab in picked[1][0] if lab not in contracted))
            if natural != out_sub:
                total += 2 * _prod(sizes[lab] for lab in out_sub)
        work.append((out_sub, tuple(sizes[lab] for lab in out_sub)))
    if cache is not False:
        if len(_TRAFFIC_CACHE) >= _TRAFFIC_CACHE_LIMIT:
            _TRAFFIC_CACHE.clear()
        _TRAFFIC_CACHE[key] = total
    return total


def _prod(values: Iterable[int]) -> int:
    total = 1
    for value in values:
        total *= int(value)
    return total


def _cast(array: Any, dtype: Any) -> Any:
    """把数组降到/升到 ``dtype``：numpy/cupy 用 ``astype``，torch 用 ``.to``。

    不依赖 ``pyqsw.tools.set_backend("torch")`` 打过的 ``Tensor.astype`` 补丁——
    ``mixed`` 可能在没切过后端的进程里被调用（例如 tune 的 worker 或测试）。
    已是目标 dtype 时直接返回原数组（高精度模式 ``low_dtype == high_dtype`` 因此
    不产生整份副本）。
    """
    current = getattr(array, "dtype", None)
    if current is not None:
        try:
            if _dtype_name(current) == _dtype_name(dtype):
                return array
        except TypeError:
            pass
    astype = getattr(array, "astype", None)
    if callable(astype):
        try:
            return astype(dtype)
        except (TypeError, ValueError, RuntimeError):
            pass
    to = getattr(array, "to", None)
    if callable(to):
        return to(dtype)
    import numpy as np
    return np.asarray(array).astype(dtype)


def _dtype_of(array: Any) -> Any:
    dtype = getattr(array, "dtype", None)
    if dtype is None:
        import numpy as np

        return np.asarray(array).dtype
    return dtype
