"""核心对象。**这个文件定义了「蒸馏」在本项目里的意思。**

## 一句话

蒸馏 = 学生从**老师产生的信号**里学，而不是从**真值标签**里学。

这句话决定了三个东西：

1. **学生看不到 `y`。** 它只看得到 `TeacherSignal`（`output` / `logit` / `hidden`）。
   于是「学生 vs 真值」的误差 = 「老师 vs 真值」的误差 ⊕ 「学生 vs 老师」的误差。
   前一项**学生无能为力**（它学的是老师），后一项才是 Gap 的定义。
   把这两项混在一起报，就会得出「蒸馏没用」这种错误结论 —— 见 `metrics.py`。
2. **老师必须是冻结的。** 老师一动，「Gap 变小」就分不清是学生进步还是老师退步。
   全项目只有一处能改老师：`world.build_teacher()`，跑完就锁。
3. **三层信号的「带宽」不同。** `output` 是 C 个比特（其实更少，是 one-hot），
   `logit` 是 C 个实数，`hidden` 是 m 个实数且**维度与学生不同**。
   维度不同这一条逼出了本项目的第一个设计判断：hidden 层只能**关系式**匹配
   （比 Gram 矩阵），不能逐坐标匹配 —— 见 `distill.py` 的模块文档。

## 命名

- `Region` 是**失败类型的载体**：一个 region 就是一种「这类题学生容易错」的题面族。
  诊断就是「按 region 数错题」，课程就是「往错得最多的 region 里补题」。
  把 region 叫做「失败类型」而不是「难度档」是刻意的 —— 难度是连续的，
  而**能针对性地补的东西必须是离散的**。
- `Example.id` 形如 `r{region}#{序号}`，**区域写在 id 里**，这样任何一行产物
  都能被反查回它的失败类型，不需要再查表。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from operator import mul
from typing import Any, Mapping, Sequence

from .model import log_softmax_and_probs

__all__ = [
    "REGION_FIELDS",
    "SIGNAL_KINDS",
    "LOSS_KINDS",
    "DIAGNOSIS_MODES",
    "Region",
    "Example",
    "World",
    "TeacherSignal",
    "Dataset",
    "TrainBudget",
    "DistillSpec",
    "StepRecord",
    "TrainTrace",
    "ProbeRow",
    "GapMetrics",
    "StudentResult",
    "DiagnosisRow",
    "RoundRecord",
    "LoopResult",
    "MethodRow",
    "BenchmarkResult",
    "MarginalRow",
    "PipelineResult",
]


#: 一个 region 的全部可调旋钮。**课程生成器只会动这里的值** ——
#: 如果生成器能改别的东西（比如直接改标签），「按需造题」就变成了「按需作弊」。
REGION_FIELDS: tuple[str, ...] = ("noise", "margin", "sparsity", "distractor")

#: 三层信号。
SIGNAL_KINDS: tuple[str, ...] = ("output", "logit", "hidden")

#: 三个蒸馏目标。
LOSS_KINDS: tuple[str, ...] = ("ce_hard", "kl_soft", "kl_soft_relational")

#: 诊断模式。`failure` 是主动闭环，`round_robin` / `random` 是对照组。
DIAGNOSIS_MODES: tuple[str, ...] = ("failure", "round_robin", "random")


def _f(v: Any) -> float:
    return float(v)


# ------------------------------------------------------------------ 世界


@dataclass(frozen=True)
class Region:
    """一类题面（= 一种失败类型）。课程生成器**只**能拧这四个旋钮。

    `noise` 越高越糊，`margin` 越小越靠近类边界，`sparsity` 越小特征越少，
    `distractor` 是「有强干扰维度」的强度。四个旋钮互不重叠 ——
    这很重要：如果两个旋钮在效果上等价，「针对哪个失败类型补题」就没有区分度。
    """

    id: str
    label: str
    note: str
    noise: float
    margin: float
    sparsity: float
    distractor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "note": self.note,
            **{k: getattr(self, k) for k in REGION_FIELDS},
        }

    def knobs(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in REGION_FIELDS}


@dataclass(frozen=True)
class Example:
    id: str
    region: str
    x: tuple[float, ...]
    y: int
    #: 生成时的难度刻度。1.0 = 基准题；>1 = 老师针对失败区域刻意加难。
    difficulty: float = 1.0
    #: `init`（初始课程）/ `active`（闭环按需生成）/ `static`（对照：等量随机扩充）
    origin: str = "init"

    @property
    def region_of(self) -> str:
        return self.region

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "region": self.region,
            "y": self.y,
            "difficulty": round(self.difficulty, 6),
            "origin": self.origin,
            "x": [round(v, 8) for v in self.x],
        }


@dataclass(frozen=True)
class World:
    """合成世界：**每个 region 一套自己的类原型** + 一批题面。

    ## 为什么原型要按 region 分开

    第一版让五个 region 共用一套原型，只让噪声 / 边界 / 稀疏 / 陷阱四个旋钮不同。
    结果是 `trap` 在初始课程里只占 5%（8 条样本）却已经达到 0.85 准确率 ——
    因为「把邻类原型方向的那一坨减掉」这个修正是**跨 region 通用的**，
    从别的 region 的样本里就学会了。

    于是闭环的归因断掉了：往 `boundary` 里补题，`trap` 也跟着涨。
    原型按 region 分开之后，每个 region 是一个**独立的题面族**，
    补 `boundary` 的题就真的只帮 `boundary` —— 归因这才成立。
    （`clean` 与 `noisy` 共用一套原型是刻意的：它们是同一个任务的不同噪声档，
    两者之间有**部分迁移**，这正好用来检验归因判据不会被迁移误伤。）

    **只依赖 seed 与 shape**：加一个 region、改一轮课程，都不会改动它。
    """

    dim: int
    n_classes: int
    #: region id → 该类原型表 `(n_classes, dim)`
    prototypes: Mapping[str, tuple[tuple[float, ...], ...]]
    regions: tuple[Region, ...]
    examples: tuple[Example, ...]
    probe: tuple[Example, ...]
    digest: str

    def protos(self, region: str) -> tuple[tuple[float, ...], ...]:
        return self.prototypes[region]

    @cached_property
    def region_index(self) -> dict[str, int]:
        """region id → 在 one-hot 里的下标。缓存：同一份世界会被多处反复查。"""
        return {r.id: i for i, r in enumerate(self.regions)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "n_classes": self.n_classes,
            "regions": [r.to_dict() for r in self.regions],
            "prototype_groups": {
                r.id: [v[0] for v in self.prototypes[r.id]] for r in self.regions
            },
            "n_examples": len(self.examples),
            "n_probe": len(self.probe),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class TeacherSignal:
    """老师对**一道题**给出的全部信号。三层是同一次前向的三个截面。

    `hidden` 的维度是**老师**的隐藏宽度（`m_t`），学生的是 `m_s` —— 两者通常不等，
    所以 `hidden` 层的损失不能是逐坐标 MSE。见 `distill.py`。
    """

    example_id: str
    region: str
    x: tuple[float, ...]
    output: int
    logits: tuple[float, ...]
    hidden: tuple[float, ...]
    #: 老师这一题答对了吗（相对真值）。**学生看不到它** —— 它只进评测与诊断。
    teacher_correct: bool
    y: int

    @property
    def confidence(self) -> float:
        m = max(self.logits)
        ex = [math.exp(v - m) for v in self.logits]
        s = math.fsum(ex)
        return max(ex) / s

    @cached_property
    def hidden_unit(self) -> tuple[float, ...]:
        """老师隐藏表征的单位化版本，**每个 signal 只算一次**。

        关系式匹配与投影匹配每一步都要用到它，而同一批信号在整轮训练里被反复
        采样；早先 `compute_loss` 每一步都重算 `_unit(s.hidden)`。`cached_property`
        直接写实例的 `__dict__`，对 frozen dataclass 同样有效。数值与
        `_unit(s.hidden)[0]` 逐位相同。
        """
        n = math.sqrt(math.fsum(map(mul, self.hidden, self.hidden)))
        if n <= 1e-12:
            return tuple(self.hidden)
        return tuple(v / n for v in self.hidden)

    def soft_targets(
        self, temperature: float
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """带温度的 `(log_softmax(z/T), softmax(z/T))`，**每个 signal 只算一次**。

        `soft_kl` 每一步都要老师的这套软标签，而同一批 signal 在整轮训练里
        被反复采样。缓存挂在实例的 `__dict__` 上（frozen dataclass 的
        `__setattr__` 不走，与 `cached_property` 同一手法），按温度分别缓存。
        数值与每步现算逐位相同。
        """
        cache = self.__dict__.get("_soft_targets")
        if cache is None:
            cache = {}
            self.__dict__["_soft_targets"] = cache
        hit = cache.get(temperature)
        if hit is None:
            scaled = [v / temperature for v in self.logits]
            lp, pt = log_softmax_and_probs(scaled)
            hit = (tuple(lp), tuple(pt))
            cache[temperature] = hit
        return hit

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "region": self.region,
            "output": self.output,
            "y": self.y,
            "teacher_correct": self.teacher_correct,
            "confidence": round(self.confidence, 6),
        }


@dataclass(frozen=True)
class Dataset:
    """学生看到的东西：**只有 `x` 与老师的信号，没有 `y`**。"""

    signals: tuple[TeacherSignal, ...]
    digest: str

    def __len__(self) -> int:
        return len(self.signals)

    def by_region(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.signals:
            out[s.region] = out.get(s.region, 0) + 1
        return dict(sorted(out.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": len(self.signals),
            "by_region": self.by_region(),
            "digest": self.digest,
        }


# ------------------------------------------------------------------ 声明


@dataclass(frozen=True)
class TrainBudget:
    steps: int
    lr: float
    batch: int
    grad_clip: float
    init_scale: float
    warmup: int = 0
    momentum: float = 0.0
    #: L2 衰减。**不是可有可无的**：老师有 96×19≈1824 个参数、只有 2500 条样本，
    #: 不衰减时它会直接记住训练集（实测 loss 掉到 0.0008），而在探针集上
    #: 只有 0.17~0.78 —— 「老师」比学生还不如。见 train.py。
    weight_decay: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "lr": self.lr,
            "batch": self.batch,
            "grad_clip": self.grad_clip,
            "init_scale": self.init_scale,
            "warmup": self.warmup,
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
        }


@dataclass(frozen=True)
class DistillSpec:
    """一个蒸馏层次 = 一条声明。**三层共享同一份训练循环**（`train.py`）。

    这里沿用第十种形状的做法（声明 → 编译 → 唯一一份循环），但**验收标准不是结构性的** ——
    本项目的验收是数值性的（Gap 要收敛、三层要有对比）。声明式在这里只是工程手段，
    不是命题本身。把手段当命题，报告里就会出现「我们实现了声明式」这种没人想看的句子。
    """

    id: str
    label: str
    signal: str
    loss: str
    temperature: float
    weight_hidden: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "signal": self.signal,
            "loss": self.loss,
            "temperature": self.temperature,
            "weight_hidden": self.weight_hidden,
            "note": self.note,
        }


# ------------------------------------------------------------------ 训练产物


@dataclass(frozen=True)
class StepRecord:
    step: int
    loss: float
    grad_norm: float
    #: 三个损失分量的**实际贡献占比**（对账用：声明了什么 vs 实际在优化什么）。
    share: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "loss": round(self.loss, 8),
            "grad_norm": round(self.grad_norm, 8),
            "share": {k: round(v, 6) for k, v in self.share.items()},
        }


@dataclass(frozen=True)
class TrainTrace:
    spec_id: str
    round_index: int
    records: tuple[StepRecord, ...]
    loss_start: float
    loss_end: float
    max_grad_norm: float
    clip_hits: int
    #: **训练开始前**那份初始化的指纹。两条待比的损失若声称「从同一份初始化出发」，
    #: 这个字段就是可断言的事实 —— 否则那句话只是注释里的一句声明。
    init_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "round": self.round_index,
            "init_digest": self.init_digest,
            "n_steps": len(self.records),
            "loss_start": round(self.loss_start, 8),
            "loss_end": round(self.loss_end, 8),
            "max_grad_norm": round(self.max_grad_norm, 8),
            "clip_hits": self.clip_hits,
        }


@dataclass(frozen=True)
class ProbeRow:
    """探针集上的一行。**探针集是固定的、与课程无关的** —— 否则「Gap 下降」可能只是
    因为题变了。这条是 Gap 可比性的前提。"""

    example_id: str
    region: str
    y: int
    teacher_correct: bool
    student_correct: bool
    teacher_kl_student: float
    hidden_distance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "region": self.region,
            "y": self.y,
            "teacher_correct": self.teacher_correct,
            "student_correct": self.student_correct,
            "teacher_kl_student": round(self.teacher_kl_student, 8),
            "hidden_distance": round(self.hidden_distance, 8),
        }


@dataclass(frozen=True)
class GapMetrics:
    """Gap 的**三层读数**。三个都报，因为它们不总是同向 —— 那是报告里最值钱的一栏。

    - `acc_gap`：老师答对而学生答错的比例（output 层）
    - `kl_gap`：老师分布与学生的平均 KL（logit 层）
    - `hid_gap`：隐藏表征的关系式距离（hidden 层）
    - `student_vs_truth` / `teacher_vs_truth`：把「学老师」与「学真值」分开
    """

    acc_gap: float
    kl_gap: float
    hid_gap: float
    student_acc: float
    teacher_acc: float
    student_vs_truth: float
    teacher_vs_truth: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "acc_gap": round(self.acc_gap, 8),
            "kl_gap": round(self.kl_gap, 8),
            "hid_gap": round(self.hid_gap, 8),
            "student_acc": round(self.student_acc, 8),
            "teacher_acc": round(self.teacher_acc, 8),
            "student_vs_truth": round(self.student_vs_truth, 8),
            "teacher_vs_truth": round(self.teacher_vs_truth, 8),
        }


@dataclass(frozen=True)
class StudentResult:
    spec_id: str
    round_index: int
    gap: GapMetrics
    params_digest: str
    probe: tuple[ProbeRow, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "round": self.round_index,
            "gap": self.gap.to_dict(),
            "params_digest": self.params_digest,
        }


# ------------------------------------------------------------------ 闭环


@dataclass(frozen=True)
class DiagnosisRow:
    """一个 region 一行诊断。**只读学生的错题**，一行真值都不读。

    这条是「主动」两个字的全部内容：如果诊断读了老师的分数，它测的就是老师哪里弱，
    而闭环会去补老师的短板 —— 学生的 Gap 可能反而变大。

    **两类诊断，缺一不可**（这条是从进化闭环抄来的，理由一样）：

    - `n_reject`：学生**答错**了（`reject.*`）。
    - `n_weak`：学生答对了，但 `KL(老师 ‖ 学生)` 超过 aspiration —— **做得不够**（`weak.*`）。
      只统计 reject，闭环会在「错误率归零」时提前停滞：那时学生的准确率已经到顶，
      但它学到的分布离老师还很远，而 logit / hidden 两层的 Gap 恰恰只由这件事决定。

    `priority` 来自配置里的**显式优先级表**，不是 `n_reject` 的排序 ——
    计数天然会让「便宜且常见的错」挤掉「贵且要命的错」，那是让数字替人做价值判断。
    """

    region: str
    label: str
    n_probe: int
    n_reject: int
    n_weak: int
    priority: float
    score: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "region": self.region,
            "label": self.label,
            "n_probe": self.n_probe,
            "n_reject": self.n_reject,
            "n_weak": self.n_weak,
            "priority": round(self.priority, 6),
            "score": round(self.score, 6),
            "note": self.note,
        }


@dataclass(frozen=True)
class RoundRecord:
    """一轮闭环。**每轮只补一个 region** —— 一轮补五个，Gap 降了也不知道是哪个起作用。"""

    index: int
    target: str
    target_label: str
    diagnosis: tuple[DiagnosisRow, ...]
    n_added: int
    n_dataset: int
    gap_before: GapMetrics
    gap_after: GapMetrics
    #: 被针对区域的准确率变化 vs 其它区域的平均变化。**归因判据**。
    delta_target_acc: float
    delta_other_acc: float
    difficulty: float
    note: str = ""

    @property
    def gap_reduction(self) -> float:
        return self.gap_before.acc_gap - self.gap_after.acc_gap

    @property
    def attributable(self) -> bool:
        """被针对区域的改善**必须**超过其它区域 —— 否则这一轮不能被归因到目标上。"""
        return self.delta_target_acc > self.delta_other_acc

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "target": self.target,
            "target_label": self.target_label,
            "n_added": self.n_added,
            "n_dataset": self.n_dataset,
            "difficulty": round(self.difficulty, 6),
            "gap_before": self.gap_before.to_dict(),
            "gap_after": self.gap_after.to_dict(),
            "gap_reduction": round(self.gap_reduction, 8),
            "delta_target_acc": round(self.delta_target_acc, 8),
            "delta_other_acc": round(self.delta_other_acc, 8),
            "attributable": self.attributable,
            "diagnosis": [d.to_dict() for d in self.diagnosis],
            "note": self.note,
        }


@dataclass(frozen=True)
class LoopResult:
    spec_id: str
    mode: str
    rounds: tuple[RoundRecord, ...]
    #: 第 0 轮（只吃初始课程）的 Gap，与末轮的 Gap。
    gap_initial: GapMetrics
    gap_final: GapMetrics
    #: 「把老师的全量数据都给学生」能达到的 Gap —— **容量下界**，不是 0。
    gap_floor: GapMetrics
    n_dataset_final: int
    teacher_digest_before: str
    teacher_digest_after: str
    #: 首末两轮的**完整**探针明细（含 per-region 拆解）。报告里那张
    #: 「闭环前后各 region 的学生准确率」表靠它，`gap_initial/gap_final` 只有全局数。
    initial_result: "StudentResult | None" = None
    final_result: "StudentResult | None" = None

    @property
    def reduction(self) -> float:
        return self.gap_initial.acc_gap - self.gap_final.acc_gap

    @property
    def reduction_share(self) -> float:
        """闭环关掉了「初始 Gap → 容量下界」这段里的多少。**这才是闭环的得分。"""
        span = self.gap_initial.acc_gap - self.gap_floor.acc_gap
        return self.reduction / span if span > 1e-12 else 0.0

    @property
    def teacher_frozen(self) -> bool:
        return self.teacher_digest_before == self.teacher_digest_after

    @property
    def n_attributable(self) -> int:
        return sum(1 for r in self.rounds if r.attributable)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "mode": self.mode,
            "n_rounds": len(self.rounds),
            "n_attributable": self.n_attributable,
            "n_dataset_final": self.n_dataset_final,
            "gap_initial": self.gap_initial.to_dict(),
            "gap_final": self.gap_final.to_dict(),
            "gap_floor": self.gap_floor.to_dict(),
            "reduction": round(self.reduction, 8),
            "reduction_share": round(self.reduction_share, 8),
            "teacher_frozen": self.teacher_frozen,
            "teacher_digest_before": self.teacher_digest_before,
            "teacher_digest_after": self.teacher_digest_after,
            "rounds": [r.to_dict() for r in self.rounds],
        }


# ------------------------------------------------------------------ 对比


@dataclass(frozen=True)
class MethodRow:
    spec_id: str
    label: str
    signal: str
    loss: str
    mode: str
    n_rounds: int
    gap_initial: float
    gap_final: float
    gap_floor: float
    reduction: float
    reduction_share: float
    kl_gap_final: float
    hid_gap_final: float
    student_vs_truth: float
    teacher_vs_truth: float
    n_attributable: int
    teacher_frozen: bool
    n_dataset_final: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "label": self.label,
            "signal": self.signal,
            "loss": self.loss,
            "mode": self.mode,
            "n_rounds": self.n_rounds,
            "gap_initial": round(self.gap_initial, 8),
            "gap_final": round(self.gap_final, 8),
            "gap_floor": round(self.gap_floor, 8),
            "reduction": round(self.reduction, 8),
            "reduction_share": round(self.reduction_share, 8),
            "kl_gap_final": round(self.kl_gap_final, 8),
            "hid_gap_final": round(self.hid_gap_final, 8),
            "student_vs_truth": round(self.student_vs_truth, 8),
            "teacher_vs_truth": round(self.teacher_vs_truth, 8),
            "n_attributable": self.n_attributable,
            "teacher_frozen": self.teacher_frozen,
            "n_dataset_final": self.n_dataset_final,
        }


@dataclass(frozen=True)
class BenchmarkResult:
    rows: tuple[MethodRow, ...]
    best: str
    worst: str
    ceiling: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": [r.to_dict() for r in self.rows],
            "best": self.best,
            "worst": self.worst,
            "ceiling": dict(self.ceiling),
        }


# ------------------------------------------------------------------ 边际价值


@dataclass(frozen=True)
class MarginalRow:
    """**边际价值表**：从同一份初始课程出发，只补 60 道某 region 的题，看 Gap 掉多少。

    ## 为什么必须有这张表

    它是「诊断该不该被信任」的**独立判据**。诊断用的是「学生哪里错得多」，
    而闭环真正要的是「补哪里最值钱」—— 这是两个不同的量。

    实测里它们**不一致**：错误率最高的是 `boundary`，但边际价值最高的是 `sparse`
    （初始课程只给了它 8%）。于是 `failure` 模式输给了 `random`。
    没有这张表，这个结果只能被读成「诊断坏了」；有了它，
    才能读成「**最难 ≠ 最可补**」—— 一条比「闭环有效」更值钱的结论。
    """

    region: str
    label: str
    gap_delta: float
    own_acc_delta: float
    other_acc_delta: float
    n_added: int
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "region": self.region,
            "label": self.label,
            "gap_delta": round(self.gap_delta, 8),
            "own_acc_delta": round(self.own_acc_delta, 8),
            "other_acc_delta": round(self.other_acc_delta, 8),
            "n_added": self.n_added,
            "note": self.note,
        }


@dataclass(frozen=True)
class PipelineResult:
    """一次 `run` 的全部结论。`report.py` 只读它，不再自己算数。"""

    world_check: Mapping[str, Any]
    teacher: Mapping[str, Any]
    floors: Mapping[str, Any]
    loops: tuple[LoopResult, ...]
    benchmark: BenchmarkResult
    marginal: tuple[MarginalRow, ...]
    diagnostics: Mapping[str, Any]
    protocol_digest: str
    version_digest: str

    def loop_of(self, spec_id: str, mode: str) -> LoopResult | None:
        for r in self.loops:
            if r.spec_id == spec_id and r.mode == mode:
                return r
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_check": dict(self.world_check),
            "teacher": dict(self.teacher),
            "floors": dict(self.floors),
            "benchmark": self.benchmark.to_dict(),
            "marginal": [m.to_dict() for m in self.marginal],
            "diagnostics": dict(self.diagnostics),
            "protocol_digest": self.protocol_digest,
            "version_digest": self.version_digest,
            "loops": [r.to_dict() for r in self.loops],
        }
