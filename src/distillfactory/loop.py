"""主动蒸馏闭环。**每一轮只做五件事，而且每件都能被单独检查。**

```
诊断（只读学生的错题）→ 定位（优先级加权挑一个 region）
  → 生成（老师在该 region 造更难的题）→ 重训（从同一份初始化）→ 量 Gap
```

## 四条让「可归因」成立的实现决定

1. **每轮重训都从同一份初始化开始**（不是续训）。续训会让第 r 轮的 Gap
   包含前 r−1 轮的路径依赖，而闭环要归因的是**课程**，不是训练的路径。
   实现上靠 `train_student` 里那份由 `(spec, init_scale, rng)` 派生的 `init_rng`。
2. **探针集固定且与课程无关。** 否则「Gap 下降」可能只是题变了。
3. **一轮只补一个 region**，并记录 `delta_target_acc` / `delta_other_acc`。
   `attributable = delta_target > delta_other` 是**每轮一条**的断言，
   不是「整体看起来还行」。
4. **对照组加同样多的题、用同一个难度上限。** 否则比的是数据量或难度，不是策略。

## 老师的冻结怎么保证

`run_loop` 在开头与结尾各取一次老师参数指纹，写进 `LoopResult`。
断言在 `acceptance.py` 里，**不是**在代码里 —— 一条从不触发的保险丝
与没有保险丝无法区分，所以它必须是一条会红的门槛。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .curriculum import diagnose, difficulty_for, generate_hard_cases, pick_target, targeted_improvement
from .metrics import measure_gap, per_region_accuracy, teacher_probe_prep
from .model import MLP
from .rng import Rng, digest_of
from .schema import (
    DistillSpec,
    LoopResult,
    RoundRecord,
    StudentResult,
    TeacherSignal,
    TrainBudget,
    World,
)
from .train import train_student
from .world import generate_examples, region_indices, signals_of

__all__ = ["run_loop", "budget_of", "matched_floor", "oracle_floor"]


def budget_of(cfg: Mapping[str, Any]) -> TrainBudget:
    b = cfg["student"]["budget"]
    return TrainBudget(
        steps=int(b["steps"]),
        lr=float(b["lr"]),
        batch=int(b["batch"]),
        grad_clip=float(b["grad_clip"]),
        init_scale=float(b["init_scale"]),
        warmup=int(b.get("warmup", 0)),
        momentum=float(b.get("momentum", 0.0)),
        weight_decay=float(b.get("weight_decay", 0.0)),
    )


def _fit(
    *,
    cfg: Mapping[str, Any],
    world: World,
    spec: DistillSpec,
    signals: Sequence[TeacherSignal],
    round_index: int,
    proj: Sequence[Sequence[float]] | None,
) -> tuple[MLP, Any]:
    """从同一份初始化训练一个学生。`round_index` 只进 RNG 派生与轨迹，不进损失。"""
    return train_student(
        spec=spec,
        signals=signals,
        budget=budget_of(cfg),
        rng=Rng(digest_of({"kind": "student", "seed": cfg["seed"], "spec": spec.id})),
        round_index=round_index,
        proj=proj,
        d_in=world.dim,
        d_hid=int(cfg["world"]["student_hidden"]),
        d_out=world.n_classes,
    )


def run_loop(
    *,
    cfg: Mapping[str, Any],
    world: World,
    teacher: MLP,
    spec: DistillSpec,
    mode: str,
    proj: Sequence[Sequence[float]] | None,
    tag: str,
    floor: Any = None,
    initial_result: StudentResult | None = None,
    teacher_prep: Any = None,
    base_signals: Sequence[TeacherSignal] | None = None,
) -> LoopResult:
    """跑一条闭环（或对照组）。`mode` 决定「补哪里」，`spec` 决定「学什么」。

    `initial_result` 允许外部传入第 0 轮的结果。同一 `spec` 的初始拟合只依赖
    `(seed, spec, 初始课程)`，与 `mode` 无关 —— `run_pipeline` 里三个模式共享
    同一份初始拟合，不必各训一遍。传进来的对象必须是**同一条**路径算出来的
    （见 `pipeline._initial_of`），否则「同一格在两个表里是两个东西」。

    `floor` 可以外部传进来：`matched_floor` 只与 `(spec, 数据量)` 有关，
    与 `mode` 无关。三种模式各算一遍会让 `run` 多花两倍时间，
    而且更糟 —— **三次算出来的应当是同一个数，一旦不是就说明它其实依赖了 mode**。
    传进来的那份由 `pipeline.py` 统一算，并在报告里断言三者相同。
    """
    loop = cfg["loop"]
    n_rounds = int(loop["rounds"])
    n_new = int(loop["n_new"])
    ctrl_rng = Rng(
        digest_of(
            {"kind": "loop", "seed": cfg["seed"], "spec": spec.id, "mode": mode}
        )
    )

    teacher_before = teacher.digest()

    # 老师冻结、探针固定 ⇒ CKA 的教学侧 Gram 在整条闭环里不变，算一次即可
    # （不传则退回 `measure_gap` 逐调用重算，结果逐位相同）。
    if teacher_prep is None:
        teacher_prep = teacher_probe_prep(teacher, world.probe)

    # ---- 初始课程：所有闭环共用同一份初始信号（数据集不可变，后续是 `+` 生成新列表）
    dataset: list[TeacherSignal] = (
        list(base_signals) if base_signals is not None
        else signals_of(teacher, world, world.examples)
    )
    if initial_result is None:
        model, _ = _fit(
            cfg=cfg, world=world, spec=spec, signals=dataset, round_index=0, proj=proj
        )
        current = measure_gap(
            spec_id=spec.id, round_index=0, teacher=teacher, student=model,
            world=world, probe=world.probe, proj=proj, teacher_prep=teacher_prep,
        )
    else:
        # 同一 spec 的初始拟合与 mode 无关；由 `pipeline` 统一算一次后共享。
        current = initial_result
    first_result = current
    gap_initial = current.gap
    n_dataset_initial = len(dataset)

    target_counts: dict[str, int] = {r.id: 0 for r in world.regions}
    rounds: list[RoundRecord] = []
    n_weak_before: list[int] = []

    for r in range(1, n_rounds + 1):
        rows = diagnose(current, world, cfg, round_index=r)
        n_weak_before.append(sum(d.n_weak for d in rows))
        target = pick_target(rows, mode=mode, round_index=r - 1, rng=ctrl_rng)
        diff = difficulty_for(target_counts[target], cfg)
        target_counts[target] += 1

        new_examples = generate_hard_cases(
            world=world,
            cfg=cfg,
            region_id=target,
            n=n_new,
            difficulty=diff,
            rng=Rng(digest_of({"kind": "gen", "seed": cfg["seed"], "spec": spec.id,
                               "mode": mode, "round": r, "target": target})),
            tag=tag,
        )
        dataset = dataset + signals_of(teacher, world, new_examples)

        model, _ = _fit(
            cfg=cfg, world=world, spec=spec, signals=dataset, round_index=r, proj=proj
        )
        nxt = measure_gap(
            spec_id=spec.id, round_index=r, teacher=teacher, student=model,
            world=world, probe=world.probe, proj=proj, teacher_prep=teacher_prep,
        )
        d_t, d_o = targeted_improvement(current, nxt, world, target)
        label = next(x.label for x in world.regions if x.id == target)

        rounds.append(
            RoundRecord(
                index=r,
                target=target,
                target_label=label,
                diagnosis=rows,
                n_added=len(new_examples),
                n_dataset=len(dataset),
                gap_before=current.gap,
                gap_after=nxt.gap,
                delta_target_acc=d_t,
                delta_other_acc=d_o,
                difficulty=diff,
                note=(
                    f"第 {target_counts[target]} 次补 `{target}`，难度 {diff:.2f}"
                    + ("" if d_t > d_o else " —— **这一轮不能被归因到目标上**")
                ),
            )
        )
        current = nxt

    if floor is None:
        floor = matched_floor(
            cfg=cfg, world=world, teacher=teacher, spec=spec, n=len(dataset), proj=proj
        )
    # 下界只取 `.gap`；`floor` 本身是个 `StudentResult`（留了逐 region 明细，
    # 供 `weighted_gap` 用同一个口径比较）。
    floor_gap = floor.gap if hasattr(floor, "gap") else floor

    return LoopResult(
        spec_id=spec.id,
        mode=mode,
        rounds=tuple(rounds),
        gap_initial=gap_initial,
        gap_final=current.gap,
        gap_floor=floor_gap,
        n_dataset_final=len(dataset),
        teacher_digest_before=teacher_before,
        teacher_digest_after=teacher.digest(),
        initial_result=first_result,
        final_result=current,
    )


def matched_floor(
    *,
    cfg: Mapping[str, Any],
    world: World,
    teacher: MLP,
    spec: DistillSpec,
    n: int,
    proj: Sequence[Sequence[float]] | None,
    teacher_prep: Any = None,
) -> Any:
    """**同规模均衡**的下界：把 `n` 道题**均匀**分给各 region，一次性训练一个学生。

    这是闭环最公平的对照组 —— 数据量一样、难度一样（都用 1.0），
    唯一不同的是「这些题是怎么挑出来的」。
    与 `oracle_floor` 的区别：那个给的是老师的全量数据，量差一个数量级，
    拿它当分母会让闭环的得分看起来无端地低。
    """
    rng = Rng(digest_of({"kind": "floor", "seed": cfg["seed"], "spec": spec.id, "n": n}))
    per = max(1, n // len(world.regions))
    ridx = region_indices(world)
    pool = []
    for r in world.regions:
        pool += generate_examples(
            region=r, region_index=ridx[r.id], n_regions=len(world.regions), n=per,
            prototypes=world.protos(r.id),
            rng=rng.fork("floor_data", r.id), id_prefix=f"floor:{r.id}#",
            indicator_scale=float(cfg["world"]["indicator_scale"]),
        )
    sig = signals_of(teacher, world, pool)
    model, _ = _fit(cfg=cfg, world=world, spec=spec, signals=sig, round_index=-2, proj=proj)
    return measure_gap(
        spec_id=spec.id, round_index=-2, teacher=teacher, student=model,
        world=world, probe=world.probe, proj=proj, teacher_prep=teacher_prep,
    )


def oracle_floor(
    *,
    cfg: Mapping[str, Any],
    world: World,
    teacher: MLP,
    spec: DistillSpec,
    proj: Sequence[Sequence[float]] | None,
    teacher_prep: Any = None,
) -> Any:
    """**容量下界**：把老师的全量数据都给学生。

    这个数不是 0，而且**闭环永远打不破它**（学生比老师窄）。
    报告里要显式写出「Gap 收敛到一个正的下界」，否则读者会把
    「Gap 没到 0」读成「闭环没做完」。
    """
    rng = Rng(digest_of({"kind": "oracle", "seed": cfg["seed"], "spec": spec.id}))
    n = int(cfg["world"]["n_teacher_train"])
    per = max(1, n // len(world.regions))
    ridx = region_indices(world)
    pool = []
    for r in world.regions:
        pool += generate_examples(
            region=r, region_index=ridx[r.id], n_regions=len(world.regions), n=per,
            prototypes=world.protos(r.id),
            rng=rng.fork("oracle_data", r.id), id_prefix=f"oracle:{r.id}#",
            indicator_scale=float(cfg["world"]["indicator_scale"]),
        )
    sig = signals_of(teacher, world, pool)
    model, _ = _fit(cfg=cfg, world=world, spec=spec, signals=sig, round_index=-3, proj=proj)
    return measure_gap(
        spec_id=spec.id, round_index=-3, teacher=teacher, student=model,
        world=world, probe=world.probe, proj=proj, teacher_prep=teacher_prep,
    )
