"""诊断与课程生成。**「主动」两个字的全部实现。**

## 数据流（注意它有多短）

```
学生错题（探针集）  →  按 region 计数  →  优先级加权  →  挑一个 region
                                                          ↓
                                        老师在这个 region 里造 n_new 道**更难的**题
```

**这条链上一个真值都没有。** 诊断读的是「学生答对没有」与「学生离老师多远」，
生成读的是 region 的四个旋钮。老师不知道正确答案之外的东西，也不允许知道 ——
它只是「被要求在某个 region 里多出题」。

## 三条纪律

1. **一轮只补一个 region。** 一轮补五个，Gap 降了也不知道是哪个起作用，
   可追溯链路就断了。（这条照抄进化闭环。）
2. **优先级表来自配置，不按 `n_reject` 排序。** 计数天然会让「便宜且常见的错」
   挤掉「贵且要命的错」。价值判断要写在配置里，不能让数字替人做。
3. **两类诊断都要。** 只看 `reject.*`（答错），闭环会在错误率归零时提前停滞 ——
   那时 `acc_gap` 已经很小，但 `kl_gap` / `hid_gap` 还很大，而后者才是
   「学到了没有」的判据。`weak.*`（答对了但离老师还远）就是为了让闭环
   在准确率到顶之后**继续有事可做**。

## 为什么加难只动两个旋钮

`difficulty` 只放大 `noise` 与 `margin`（见 `world.generate_examples`）。
动 `sparsity` / `distractor` 会让题**在另一种意义上**变难，
于是「老师针对失败区域加难」悄悄变成了「换一类题」，
而这一轮的归因（「改善集中在被针对的 region」）就不再成立。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .metrics import per_region_accuracy
from .rng import Rng
from .schema import DiagnosisRow, Example, StudentResult, World

__all__ = ["diagnose", "pick_target", "generate_hard_cases", "difficulty_for"]


def diagnose(
    result: StudentResult,
    world: World,
    cfg: Mapping[str, Any],
    *,
    round_index: int = 0,
) -> tuple[DiagnosisRow, ...]:
    """按 region 数错题。**不读 `y`、不读 `teacher_correct`。**

    `score = priority · (reject率 + weak_weight · weak率)`。
    用**率**不用**计数**：各 region 的探针数可能不等（配额取整），
    用计数会让探针多的 region 天然占优。
    """
    loop = cfg["loop"]
    prio = {k: float(v) for k, v in loop["priority"].items()}
    weak_w = float(loop["weak_weight"])
    asp = float(loop["kl_aspiration"])
    per = per_region_accuracy(result, world)

    # 单遍分组：每个 region 都扫一遍整份探针是 O(R·P)，P=300 时很浪费。
    grouped: dict[str, list[Any]] = {r.id: [] for r in world.regions}
    for p in result.probe:
        cell = grouped.get(p.region)
        if cell is not None:
            cell.append(p)

    rows: list[DiagnosisRow] = []
    for r in world.regions:
        cells = grouped[r.id]
        n = len(cells)
        n_reject = sum(1 for p in cells if not p.student_correct)
        n_weak = sum(1 for p in cells if p.student_correct and p.teacher_kl_student > asp)
        if n == 0:
            rows.append(
                DiagnosisRow(
                    region=r.id, label=r.label, n_probe=0, n_reject=0, n_weak=0,
                    priority=prio.get(r.id, 1.0), score=0.0,
                    note="探针集里没有这个 region —— 不适用，不是「很干净」",
                )
            )
            continue
        rate = n_reject / n + weak_w * n_weak / n
        rows.append(
            DiagnosisRow(
                region=r.id,
                label=r.label,
                n_probe=n,
                n_reject=n_reject,
                n_weak=n_weak,
                priority=prio.get(r.id, 1.0),
                score=prio.get(r.id, 1.0) * rate,
                note=f"学生准确率 {per[r.id]['student_acc']:.4f} / 老师 {per[r.id]['teacher_acc']:.4f}",
            )
        )
    # 排序确定：先按 score 降序，再按 region id 升序（不依赖 dict 顺序）
    return tuple(sorted(rows, key=lambda d: (-d.score, d.region)))


def pick_target(
    rows: Sequence[DiagnosisRow],
    *,
    mode: str,
    round_index: int,
    rng: Rng,
) -> str:
    """挑本轮要补的 region。三种模式 —— `failure` 是本项目的策略，另两个是对照。

    `round_robin` 与 `random` **必须存在**：没有它们，「按失败补题有效」
    与「随便补点什么都有用」是分不开的。它们加**同样多**的题，
    所以差异只可能来自「补哪里」。
    """
    usable = [d for d in rows if d.n_probe > 0]
    if not usable:
        raise ValueError("没有可用的诊断行 —— 探针集为空？")
    if mode == "failure":
        return usable[0].region
    if mode == "round_robin":
        return usable[round_index % len(usable)].region
    if mode == "random":
        return rng.pick([d.region for d in usable])
    raise ValueError(f"未知的诊断模式：{mode}")


def difficulty_for(count: int, cfg: Mapping[str, Any]) -> float:
    """同一个 region 被补第 `count` 次时的难度刻度。

    **同一个 region 反复被补时难度要涨**：一直补同一难度的题，学生很快就全会了，
    再补也没用 —— 闭环会退化成「把同一个 region 的数据量堆大」。
    上限由 `max_difficulty` 兜住，且对照组用**同一个上限**（否则比的是难度不是策略）。
    """
    loop = cfg["loop"]
    step = float(loop["difficulty_step"])
    cap = float(loop["max_difficulty"])
    return min(cap, 1.0 + step * count)


def generate_hard_cases(
    *,
    world: World,
    cfg: Mapping[str, Any],
    region_id: str,
    n: int,
    difficulty: float,
    rng: Rng,
    tag: str,
) -> list[Example]:
    """老师按需造题。**它只知道「在哪个 region 造多难的题」，不知道学生错在哪。**"""
    from .world import generate_examples, region_indices

    ridx = region_indices(world)  # 缓存在 World 上，O(1)
    idx = ridx.get(region_id)
    if idx is None:
        raise ValueError(f"未知 region：{region_id}")
    region = world.regions[idx]

    return generate_examples(
        region=region,
        region_index=idx,
        n_regions=len(world.regions),
        n=n,
        prototypes=world.protos(region_id),
        rng=rng,
        id_prefix=f"{region_id}@{tag}#",
        indicator_scale=float(cfg["world"]["indicator_scale"]),
        difficulty=difficulty,
        origin="active" if tag == "active" else "static",
    )


def targeted_improvement(
    before: StudentResult, after: StudentResult, world: World, target: str
) -> tuple[float, float]:
    """被针对 region 的准确率变化 vs 其它 region 的平均变化。

    **这是归因判据**，不是描述。`delta_target > delta_other` 才说明
    「这一轮的改善真的来自补对了地方」，而不是「多加了题就都会涨」。
    """
    b = per_region_accuracy(before, world)
    a = per_region_accuracy(after, world)
    d_target = a[target]["student_acc"] - b[target]["student_acc"]
    others = [r.id for r in world.regions if r.id != target and a[r.id]["n"] > 0]
    d_other = (
        math.fsum(a[r]["student_acc"] - b[r]["student_acc"] for r in others) / len(others)
        if others
        else 0.0
    )
    return d_target, d_other
