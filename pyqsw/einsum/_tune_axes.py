"""``--tune`` 的**有序组合清单**与 ``min_wall_ms`` 剪枝记账（纯数据，无计时、无后端）。

为什么不是笛卡尔积
------------------
``kernel_force × as_equivalence × optimize`` 的笛卡尔积里绝大多数格子对某一条具体方程
根本不存在（``topology`` 在内核不可用、``branch_*`` 在方程本身不在语料里时连计划都
建不出来），而且笛卡尔积的**顺序**会把最慢的档排在前面——一次遍历有一半时间花在
永远不会有结果的格子上。这里改成一条**按实测价值排序的清单**：

1. 共同前缀（``as_equivalence=false``，``low`` → ``mixed`` → ``high`` → ``original`` →
   ``dedicated`` → ``generic``，每个内核内按 ``greedy/branch_1/branch_2/dp/branch_all/
   optimal/none``）：2026-12-15 用户裁定 ``low`` 第一、``mixed`` 第二、``high`` 第三、
   ``original`` 第四；``low`` / ``mixed`` 有精度损失，标注且不参与压低
   :class:`MinWall` 上界（见 :data:`LOSSY_KERNELS`）。
2. 分支专属的一条（只有 ``as_equivalence=false`` 时原方程能特化 → 试 ``topology``；
   原方程不能特化但等价写法能 → 那条必须带 ``as_equivalence=true``；两者都不行 → 不试）；
3. 尾部 ``backend``（后端自带的 einsum，永远可跑，作为兜底基准）。

组数是**冻结口径**：``B1``/``B2`` = 50，``B3`` = 49（八个强制值各 7 组 + 分支
``topology``）。顺序逐项固定，改顺序就是改规范——``--tune`` 的剪枝结论与 ``best``
都建立在"先跑哪些格子"上。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

__all__ = [
    "TUNE_BRANCHES", "TUNE_BRANCH_RAW", "TUNE_BRANCH_EQUIVALENT",
    "TUNE_BRANCH_NONE", "TUNE_BRANCH_LABELS", "TUNE_KERNEL_FORCE",
    "TUNE_AS_EQUIVALENCE", "TUNE_OPTIMIZERS", "TUNE_PREFIX", "TUNE_TAIL",
    "TUNE_BRANCH_EXTRA", "TUNE_PLAN_SIZES", "TUNE_LOSSY_KERNELS",
    "TUNE_MODE_ALL", "TUNE_MODE_PASS", "TUNE_MODE_K4O4", "TUNE_MODE_K2O4",
    "TUNE_MODE_K4O4_K1O1", "TUNE_MODE_K2O2_K1O1", "TUNE_MODE_K7O7",
    "TUNE_MODE_K7O7_K1O1", "TUNE_MODES", "TUNE_MODE_DEFAULT",
    "TUNE_KERNEL4", "TUNE_KERNEL2", "TUNE_OPTIMIZERS4",
    "is_lossy_kernel", "tune_plan", "tune_plan_size", "tune_plan_for_mode",
    "plan_without", "trimmed_plan_size", "TERMINATION_MESSAGE", "MIN_WALL_FACTOR",
    "prune_reason", "MinWall",
]

#: 三个分支的稳定名（**机器可读**，不翻译）：原方程能特化 / 只有等价写法能特化 /
#: 两者都不能特化。
TUNE_BRANCH_RAW = "B1"
TUNE_BRANCH_EQUIVALENT = "B2"
TUNE_BRANCH_NONE = "B3"
TUNE_BRANCHES = (TUNE_BRANCH_RAW, TUNE_BRANCH_EQUIVALENT, TUNE_BRANCH_NONE)
#: 分支的人话说明（只进报告，不参与判定）。
TUNE_BRANCH_LABELS = {
    TUNE_BRANCH_RAW: "原方程可特化",
    TUNE_BRANCH_EQUIVALENT: "等价写法可特化",
    TUNE_BRANCH_NONE: "都无法特化",
}

#: 三个轴各自出现过的取值；``kernel_force`` 的顺序**就是**清单顺序，``optimize`` 的
#: 顺序是「先跑最可能命中的、``none`` 放最后」的冻结次序。
#:
#: 2026-12-15 用户裁定：``low`` 第一、``mixed`` 第二、``high`` 第三、``original``
#: 第四，随后 ``dedicated`` → ``generic`` → ``topology`` → ``backend``。``low`` 与
#: ``mixed`` 有精度损失：标注且不记录为 ``min_wall_ms``（见 :data:`LOSSY_KERNELS`），
#: 避免有损档的耗时压低上界误剪精确档。
TUNE_KERNEL_FORCE = ("low", "mixed", "high", "original", "dedicated", "generic",
                     "topology", "backend")

#: 有精度损失的强制内核：tune 报告标注「精度损失=是」，且其耗时**不更新**
#: ``min_wall_ms`` 剪枝上界。
TUNE_LOSSY_KERNELS = frozenset({"low", "mixed"})


def is_lossy_kernel(name: Any) -> bool:
    """该 ``kernel_force`` 是否带精度损失（tune 标注/剪枝口径）。"""
    return str(name or "").strip().lower() in TUNE_LOSSY_KERNELS

TUNE_AS_EQUIVALENCE = ("false", "true")
TUNE_OPTIMIZERS = ("greedy", "branch_1", "branch_2", "dp", "branch_all",
                   "optimal", "none")

#: 清单项是 ``(kernel_force, as_equivalence, optimize)``；``as_equivalence`` 用配置表
#: 的字符串口径（``"true"`` / ``"false"``），``optimize`` 用清单标签（``none`` 在调用
#: ``contract()`` 时换成 ``False``，写表时仍写 ``none``）。
#:
#: ``low`` → ``mixed`` → ``high`` → ``original`` → ``dedicated`` → ``generic``
#: （见 :data:`TUNE_KERNEL_FORCE`）；``low`` / ``mixed`` 为有损档，不更新剪枝上界。
TUNE_PREFIX: tuple[tuple[str, str, str], ...] = tuple(
    (kernel, "false", optimize)
    for kernel in ("low", "mixed", "high", "original", "dedicated", "generic")
    for optimize in TUNE_OPTIMIZERS)

#: 分支专属的那一条：``B1`` 试 ``topology`` 但**不**改写方程；``B2`` 必须让等价改写
#: 真正生效（``as_equivalence=true``）才有意义；``B3`` 没有可试的 topology 组。
TUNE_BRANCH_EXTRA: dict[str, tuple[tuple[str, str, str], ...]] = {
    TUNE_BRANCH_RAW: (("topology", "false", "none"),),
    TUNE_BRANCH_EQUIVALENT: (("topology", "true", "none"),),
    TUNE_BRANCH_NONE: (),
}

TUNE_TAIL: tuple[tuple[str, str, str], ...] = tuple(
    ("backend", "false", optimize) for optimize in TUNE_OPTIMIZERS)

#: 每个分支的组数（冻结口径：B1/B2 = 50，B3 = 49；每个强制内核占 7 组）。
TUNE_PLAN_SIZES = {
    branch: len(TUNE_PREFIX) + len(TUNE_BRANCH_EXTRA[branch]) + len(TUNE_TAIL)
    for branch in TUNE_BRANCHES}


def tune_plan(branch: str) -> list[tuple[str, str, str]]:
    """该分支的**有序**组合清单（共同前缀 → 分支专属 → 尾部）。

    未知分支名抛 ``ValueError``（不是静默返回空清单：空清单会让 ``--tune`` 报
    "没有任何可用组合"，把一次拼写错误说成物理结论）。
    """
    key = str(branch).strip()
    if key not in TUNE_BRANCH_EXTRA:
        raise ValueError(
            f"unknown tune branch {branch!r} (have {', '.join(TUNE_BRANCHES)})")
    return list(TUNE_PREFIX) + list(TUNE_BRANCH_EXTRA[key]) + list(TUNE_TAIL)



# ---------------------------------------------------------------------------
# 调的“模式”与它们的组合清单（2026-12-16 新增）
# ---------------------------------------------------------------------------
#: ``--tune`` 的模式名（与 ``test.parse_tune_mode`` 的稳定名一致）。
TUNE_MODE_ALL = "all"
TUNE_MODE_PASS = "pass"
TUNE_MODE_K4O4 = "k4o4"
TUNE_MODE_K2O4 = "k2o4"
TUNE_MODE_K4O4_K1O1 = "k4o4_k1o1"
TUNE_MODE_K2O2_K1O1 = "k2o2_k1o1"
TUNE_MODE_K7O7 = "k7o7"
TUNE_MODE_K7O7_K1O1 = "k7o7_k1o1"
#: 用户可写的模式（解析入口还会把 ``k7o7`` / ``k7o7_k1o1`` 直接别名到
#: ``pass`` / ``all``；这里列出两者以便文档与错误提示完整）。
TUNE_MODES = (TUNE_MODE_K4O4, TUNE_MODE_K2O4, TUNE_MODE_K4O4_K1O1,
              TUNE_MODE_K2O2_K1O1, TUNE_MODE_K7O7, TUNE_MODE_K7O7_K1O1,
              TUNE_MODE_ALL, TUNE_MODE_PASS)
#: 未指定模式时的默认值（用户 2026-12-16 指定：``k4o4``）。
TUNE_MODE_DEFAULT = TUNE_MODE_K4O4
#: 四个主要内核与四个优化器（新速测模式的固定轴）。
TUNE_KERNEL4 = ("low", "mixed", "high", "original")
TUNE_KERNEL2 = ("high", "original")
TUNE_OPTIMIZERS4 = ("greedy", "branch_1", "branch_2", "dp")


def _mode_plan(mode: str, branch: str) -> list[tuple[str, str, str]]:
    """新调参模式的原始组合清单（不含 dtype 跳过/准入裁剪）。

    - ``k4o4``：``[low,mixed,high,original] × [greedy,branch_1,branch_2,dp]``
      （继承 ``pass``：``as_equivalence=false``，无 topology，无参照）；
    - ``k2o4``：``[high,original] × [greedy,branch_1,branch_2,dp]``（继承 ``pass``）；
    - ``k4o4_k1o1``：``k4o4`` 的 16 组 + ``topology × none`` 一组（继承 ``all``）；
      ``topology`` 在 B2 用 ``as_equivalence=true``，B1/B3 用 ``false``，B3 或原生不
      支持时由准入阶段跳过；
    - ``k2o2_k1o1``：按用户给出的清单
      ``[high,original] × [greedy,branch_1,branch_2,dp]`` + ``topology × none``
      （继承 ``all``；名字保留用户命名，组列表以显式公式为准）；
    - ``k7o7`` / ``pass`` 与 ``k7o7_k1o1`` / ``all`` 直接复用旧清单。

    返回**原始**清单；``k4o4`` / ``k4o4_k1o1`` 在单精度输入上对 ``low`` / ``mixed``
    的跳过以及双精度下的“仅参考”语义由 ``test.run_tune`` 按 dtype 处理（本模块只做
    纯数据清单）。
    """
    key = str(mode).strip().lower()
    if key == TUNE_MODE_K7O7_K1O1:
        key = TUNE_MODE_ALL
    elif key == TUNE_MODE_K7O7:
        key = TUNE_MODE_PASS
    if key == TUNE_MODE_ALL:
        return tune_plan(branch)
    if key == TUNE_MODE_PASS:
        return tune_plan(TUNE_BRANCH_NONE)
    if key == TUNE_MODE_K4O4:
        return [(kernel, "false", opt) for kernel in TUNE_KERNEL4
                for opt in TUNE_OPTIMIZERS4]
    if key == TUNE_MODE_K2O4:
        return [(kernel, "false", opt) for kernel in TUNE_KERNEL2
                for opt in TUNE_OPTIMIZERS4]
    if key in (TUNE_MODE_K4O4_K1O1, TUNE_MODE_K2O2_K1O1):
        kernels = (TUNE_KERNEL4 if key == TUNE_MODE_K4O4_K1O1
                   else TUNE_KERNEL2)
        combos = [(kernel, "false", opt) for kernel in kernels
                  for opt in TUNE_OPTIMIZERS4]
        equiv = "true" if branch == TUNE_BRANCH_EQUIVALENT else "false"
        combos.append(("topology", equiv, "none"))
        return combos
    raise ValueError(
        f"unknown tune mode {mode!r} (have {', '.join(TUNE_MODES)})")


def tune_plan_for_mode(mode: str, branch: str = TUNE_BRANCH_NONE
                       ) -> list[tuple[str, str, str]]:
    """按模式返回原始有序清单（供 CLI/测试直接查询；跳过规则由调用方按 dtype 处理）。"""
    return _mode_plan(mode, str(branch).strip())


def tune_plan_size(branch: str) -> int:
    """:func:`tune_plan` 的组数（不做分配，供报告/契约直接问）。"""
    return TUNE_PLAN_SIZES.get(str(branch).strip(), 0)


def plan_without(combos: Sequence[tuple[str, str, str]],
                 unavailable: Iterable[str] | None = None
                 ) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    """去掉**环境性不可用**的内核所对应的组，返回 ``(保留, 每个内核被去掉的组数)``。

    只有"这台机器根本给不了这条路线"才该走到这里：原生库缺失/被开关关掉、dtype 没有
    步表路径、torch 后端给不了 numpy/cupy 数组。那种情况下逐组跑一遍只会得到同一句
    错误的 N 份副本（2026-11-18 当轮清单里 8 组是这种噪音；现行清单已扩到 50/49 组，
    含 mixed 的 7 组）。

    **收益/预算判据不在这里**（2026-11-19 用户裁定）：arena、单步 GEMM、pack 流量
    这些门是**自动分派**的选路策略，不是能力上限——``--tune`` 的语义是"把这张网格上
    每一格都测出来"。那一档照旧逐组真跑（内核侧由
    ``_kernel_kupl.bypass_plan_gate()`` 穿过门槛），组数不因此减少。

    纯函数：不探测、不计时、不写表。``unavailable`` 只按 ``kernel_force``（三元组的
    第一项）匹配，未知内核名不猜。
    """
    blocked = {str(name) for name in (unavailable or ())}
    kept: list[tuple[str, str, str]] = []
    dropped: dict[str, int] = {}
    for combo in combos:
        if combo[0] in blocked:
            dropped[combo[0]] = dropped.get(combo[0], 0) + 1
        else:
            kept.append(combo)
    return kept, dropped


def trimmed_plan_size(branch: str, unavailable: Iterable[str] | None = None) -> int:
    """:func:`plan_without` 之后的组数（裁剪后**实际**会被遍历的组数）。"""
    kept, _dropped = plan_without(tune_plan(branch), unavailable)
    return len(kept)


#: 剪枝时的**固定原文**（用户口径，逐字不可改写；``--language`` 也不翻译它——它是
#: 用户给的规则原文，报告里要能 grep 到同一串字）。
TERMINATION_MESSAGE = "耗时大于min_wall_ms,此组被终止"

#: 剪枝截止 = 这个倍数 × 当前 ``min_wall_ms``。**1.0 = 直接用最快那一组的最小值**
#: （2026-11-21 用户裁定"单测试项时间限制改回原 min_wall_ms"）。
#:
#: 历史：2026-11-19 曾改成 2× 以避免抖动误杀（同一配置连续两组的抖动实测有 10–20%），
#: 但那一档让每轮至少多付一倍时间——而 ``--tune`` 的目的是**快速扫完整张网格**，
#: 不是给每一格做精密测量。回到 1× 后 ``ms`` 与截止是同一个数，``cutoff_ms`` 这个
#: 字段仍然保留（``factor`` 只是现在等于 1），报告格式不变。
MIN_WALL_FACTOR = 1.0


def prune_reason(wall_ms: float, min_wall_ms: float | None,
                 factor: float = MIN_WALL_FACTOR) -> str:
    """被剪枝那一组的 ``原因=``：固定原文 + ``wall_ms`` / ``min_wall_ms`` 两个数值。

    ``cutoff_ms`` 只在 ``factor != 1`` 时才追加：1× 下它与 ``min_wall_ms`` 是同一个
    数，写两遍只会让每行变长（当前 ``MIN_WALL_FACTOR = 1.0``，所以常规输出不带它）。
    """
    bound = "-" if min_wall_ms is None else f"{float(min_wall_ms):.6f}"
    text = (f"{TERMINATION_MESSAGE}  wall_ms={float(wall_ms):.6f}  "
            f"min_wall_ms={bound}")
    if min_wall_ms is not None and float(factor) != 1.0:
        text += f"  cutoff_ms={float(min_wall_ms) * float(factor):.6f}"
    return text


@dataclass
class MinWall:
    """``min_wall_ms`` 的当前上界与"把它压低的那一组"。

    ``ms`` 是**单次** ``contract()`` 调用的毫秒上界：初值来自 ``--tune-timeout``，
    之后每测到更小的一次调用就立刻改成那个值（后续所有组都用新上界剪枝）。
    ``config`` 是压低它那一组的 ``(kernel_force, as_equivalence, optimize)``。

    真正的**截止**是 :attr:`cutoff_ms` = ``factor × ms``（:data:`MIN_WALL_FACTOR`
    = 1.0）。``ms`` 本身仍是记录下来的样本最小值，报告与配置表里的那个数
    ——两件事必须分开，否则"最终 best 是 A、截止却按 B 算"。

    ``ms is None`` 有两个来源，语义相同——**不设上界、一组都不剪**：
    ``--tune-timeout 0`` 是用户明确关掉了上限。此时 :meth:`observe` 也不许把上界
    从 ``None`` 拉起来：那会把"不限"悄悄变成"按第一个实测值剪枝"。
    """

    ms: float | None
    config: tuple[str, str, str] | None = None
    source: str = "--tune-timeout"
    factor: float = MIN_WALL_FACTOR

    @property
    def cutoff_ms(self) -> float | None:
        """真正比较用的毫秒截止（``factor × ms``）；``ms is None`` 时是 ``None``。"""
        return None if self.ms is None else float(self.ms) * float(self.factor)

    def exceeds(self, wall_ms: float) -> bool:
        """这一次调用是否超过**截止**（``ms is None`` = 不设上界，永不超界）。"""
        cutoff = self.cutoff_ms
        return cutoff is not None and float(wall_ms) > cutoff

    def observe(self, wall_ms: float, config: Iterable[str]) -> bool:
        """记录一次实测：更小就立刻更新上界与对应配置，返回是否更新。

        不设上界时（``ms is None``）**只记配置不降上界**，返回值仍是 ``False``：
        "谁最快"由 :func:`tune_best` 从报表里选，本对象只负责剪枝上界。
        """
        if self.ms is None:
            return False
        value = float(wall_ms)
        if value >= float(self.ms):
            return False
        self.ms = value
        self.config = tuple(str(item) for item in config)       # type: ignore[assignment]
        return True


    def config_text(self) -> str:
        """对应配置的一行文本（报告/表尾用）；还没有任何实测时给 ``-``。"""
        if self.config is None:
            return "-"
        kernel, as_equiv, optimize = self.config
        return (f"kernel_force={kernel}  as_equivalence={as_equiv}  "
                f"optimize={optimize}")
