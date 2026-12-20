"""Gap 的度量。**三层读数，三个口径，都报。**

## 为什么必须报三个

它们**不总是同向**，而不同向的时候正是报告里最值钱的一栏：

- `acc_gap` = 老师答对而学生答错的比例。**只看答案**。
- `kl_gap` = `E[KL(老师 ‖ 学生)]`。看**分布**。一个学生可以全答对而 KL 很高
  （答案对，但信心与老师完全不是一回事）。
- `hid_gap` = `1 − CKA(H_学生, H_老师)`。看**内部几何**。
  一个学生可以在准确率与 KL 上都不错，但内部表征的**结构**与老师无关。

只报 `acc_gap` 的项目会把「答案对了」当成「学到了」，而蒸馏的全部意义恰恰是
「答案之外的那些东西」。

## 两个刻意的口径选择

1. **`hid_gap` 用 CKA，不用投影。** 学生的隐藏宽度是 6，老师是 24 ——
   逐坐标比不了。CKA（Centered Kernel Alignment）
   `‖XᵀY‖_F² / (‖XᵀX‖_F·‖YᵀY‖_F)` 是维度无关的，而且**不需要任何投影矩阵**。
   用投影就得先决定「投到哪」，那个决定会污染结论。
2. **`ProbeRow.hidden_distance` 用的是另一个口径**（固定随机投影下的逐样本距离），
   因为逐样本的 CKA 没有定义。**两个口径必须分开列** —— 把逐样本的投影距离
   平均一下当成 `hid_gap`，得到的数与 CKA 差得远，而且没人能解释为什么。
   报告里这张表的名字叫「同一件事的两种口径」。

## `student_vs_truth` 与 `teacher_vs_truth` 必须分开

学生学的是**老师**，不是真值。所以：

```
学生 vs 真值  =  老师 vs 真值  ⊕  学生 vs 老师
                 ↑ 学生无能为力      ↑ 这才是 Gap
```

把两项合成一个数报出去，就会得出「蒸馏没用」这种错误结论 ——
当老师本身只有 85% 准确率时，学生的上界就是 85%。
"""

from __future__ import annotations

import math
from itertools import chain
from operator import itemgetter, mul, sub
from typing import Any, Mapping, Sequence

from .model import MLP, argmax, log_softmax
from .rng import Rng, digest_of
from .schema import Example, GapMetrics, ProbeRow, StudentResult, World

__all__ = [
    "measure_gap",
    "cka",
    "per_region_accuracy",
    "gap_delta",
    "region_gap",
    "weighted_gap",
]


def _center(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    """按列中心化。用 `itemgetter` 取列：map 在 C 层迭代，fsum 精确求和。"""
    n = len(rows)
    p = len(rows[0])
    mean = [math.fsum(map(itemgetter(k), rows)) / n for k in range(p)]
    return [[row[k] - mean[k] for k in range(p)] for row in rows]


def _cols(rows: Sequence[Sequence[float]]) -> list[tuple[float, ...]]:
    """按列中心化后的列向量。CKA 在特征空间里算，正好需要 `X` 的列。"""
    return list(zip(*_center(rows)))


def _fro_sq(mat: Sequence[Sequence[float]]) -> float:
    # `chain` + `map(mul, ...)` 在 C 层迭代；`fsum` 是精确求和、与迭代顺序无关。
    flat = chain.from_iterable(mat)
    return math.fsum(map(mul, flat, chain.from_iterable(mat)))


def _cols_gram_fro(cols: Sequence[Sequence[float]]) -> float:
    """`‖XᵀX‖_F`（`X` 的列是 `cols`）。

    只算上三角：对角项计一次，非对角项计两次 —— 与对整个 `XᵀX` 求和是同一组
    平方数，`fsum` 精确求和，所以与「先建矩阵再展平」逐位相同。
    """
    d = len(cols)
    terms: list[float] = []
    sumprod = math.sumprod
    for i in range(d):
        ci = cols[i]
        v = sumprod(ci, ci)
        terms.append(v * v)
        for j in range(i + 1, d):
            vij = sumprod(ci, cols[j])
            sq = vij * vij
            terms.append(sq)
            terms.append(sq)
    return math.sqrt(math.fsum(terms))


#: `teacher_probe_prep` 的返回值：逐探针的 (单位化隐藏, logits)、老师侧中心化列矩阵、`‖YᵀY‖_F`。
TeacherPrep = tuple[
    Sequence[tuple[Sequence[float], Sequence[float]]],
    Sequence[Sequence[float]],
    float,
]


def teacher_probe_prep(teacher: Any, probe: Sequence[Any]) -> TeacherPrep:
    """老师侧**只算一次**的全部预处理：探针前向、单位化隐藏、CKA 的列矩阵。

    老师是冻结的、探针集是固定的，于是同一份探针上每一名学生都要重算的
    老师前向、`_unit(h_t)`、`YᵀY` 的范数其实都不变。`run_pipeline` 算一次后沿
    调用链传下去，省掉几十次重复计算。
    """
    outs = [teacher.forward(e.x) for e in probe]
    rows = [(_unit(h), z) for h, z in outs]
    if len(outs) < 2:
        return rows, [], 0.0
    ycols = _cols([h for h, _ in outs])
    return rows, ycols, _cols_gram_fro(ycols)


def _cka_from_cols(
    xs: Sequence[Sequence[float]], ycols: Sequence[Sequence[float]], ny: float
) -> float:
    """已知老师侧中心化列矩阵时的 CKA。与 `cka(xs, ys)` 逐位相同。"""
    n = len(xs)
    if n < 2 or not ycols or ny <= 1e-15:
        return 0.0
    xcols = _cols(xs)
    nx = _cols_gram_fro(xcols)
    if nx <= 1e-15:
        return 0.0
    # ‖XᵀY‖_F² = Σ_ij (Σ_s xc_si·yc_sj)²
    sumprod = math.sumprod
    cross = [
        [sumprod(ca, cb) for cb in ycols] for ca in xcols
    ]
    num = _fro_sq(cross)
    return max(0.0, min(1.0, num / (nx * ny)))


def cka(xs: Sequence[Sequence[float]], ys: Sequence[Sequence[float]]) -> float:
    """Centered Kernel Alignment。**维度无关，不需要投影。**

    对 n 个样本、两套宽度不同的表征 `X (n×p)` / `Y (n×q)`：
    先各自按列中心化，然后 `‖XᵀY‖_F² / (‖XᵀX‖_F·‖YᵀY‖_F)`。
    取值 [0, 1]，1 表示两套表征的**样本间相似度结构**完全一致。

    ## 为什么在特征空间（p×p / p×q）算，而不是 n×n 的 Gram

    探针集 n=300，而学生/老师隐藏宽度只有 p=28 / q=32。`‖XᵀY‖_F²` 既等于
    `<X Xᵀ, Y Yᵀ>_F`（n×n Gram 写法，O(n²(p+q))），也等于 `‖XᵀY‖_F²`
    （特征空间写法，O(pq·n)）。后者在这里少一个数量级，实测快约 6 倍；
    代价是求和结合方式不同、末位可能差 1 ulp —— 这是同一个量的两种算法。
    """
    if len(xs) < 2:
        return 0.0
    ycols = _cols(ys)
    return _cka_from_cols(xs, ycols, _cols_gram_fro(ycols))


def _unit(v: Sequence[float]) -> list[float]:
    # 与 distill._row_norm 同一手法：同一组乘积 + 精确求和，逐位相同。
    n = math.sqrt(math.fsum(map(mul, v, v)))
    return list(v) if n <= 1e-12 else [x / n for x in v]


def measure_gap(
    *,
    spec_id: str,
    round_index: int,
    teacher: MLP,
    student: MLP,
    world: World,
    probe: Sequence[Example],
    proj: Sequence[Sequence[float]] | None = None,
    teacher_prep: TeacherPrep | None = None,
) -> StudentResult:
    """在**固定的探针集**上量 Gap。探针集与课程无关 —— 否则「Gap 下降」可能只是题变了。

    `proj` 只用于 `ProbeRow.hidden_distance` 那一列（逐样本口径，见模块文档第 2 条）。
    三种蒸馏**都要**报这一列，所以它不能依赖「这个 spec 恰好用了投影损失」：
    不传就按 `(spec_id, 老师隐藏宽度)` 派生一个**固定**投影。
    早先这里把 `proj` 写成必填，于是 output / logit 两个 spec 根本跑不起来 ——
    而那正是「三层对比」表里的两行。

    `teacher_prep` 是 `teacher_probe_prep(teacher, probe)` 的结果。老师冻结、
    探针固定，这部分在几十次 `measure_gap` 之间完全相同；调用方算一次传进来，
    连老师前向、单位化、O(n²·m_t) 的 Gram 一起省掉。不传则退回逐调用重算，
    结果逐位相同。
    """
    hts: list[list[float]] = []
    rows: list[ProbeRow] = []
    kl_sum = 0.0
    t_acc = 0
    s_acc = 0
    t_truth = 0
    s_truth = 0
    gap_hits = 0

    prep_rows = teacher_prep[0] if teacher_prep is not None else None

    # 学生侧在探针上的前向一次算完：省掉逐探针的 forward 分派与 append，
    # 得到的 `hs` 正好直接交给 CKA。
    hs, zs_all = student.forward_batch([e.x for e in probe])

    if proj is None:
        from .distill import projection_matrix

        # 学生宽度直接取 `d_hid`，不必为拿维度多跑一次前向。
        d_t = (
            len(prep_rows[0][0])
            if prep_rows is not None
            else len(teacher.forward(probe[0].x)[0])
        )
        proj = projection_matrix(
            student.d_hid, d_t,
            rng=Rng(digest_of({"kind": "probe_proj", "spec": spec_id})),
        )

    d_to = len(proj)
    # 逐探针循环里反复调用的 math 函数与 append 取成局部名。
    fsum = math.fsum
    exp = math.exp
    sqrt = math.sqrt
    sumprod = math.sumprod
    append = rows.append

    for idx, e in enumerate(probe):
        if prep_rows is not None:
            # 老师侧的输出与单位化隐藏已在 `teacher_probe_prep` 里算好
            ut, zt = prep_rows[idx]
        else:
            ht, zt = teacher.forward(e.x)
            hts.append(ht)
            ut = _unit(ht)
        hs_i = hs[idx]
        zs = zs_all[idx]

        t_pred = argmax(zt)
        s_pred = argmax(zs)
        t_ok = t_pred == e.y
        s_ok = s_pred == e.y
        t_acc += int(t_ok)
        s_acc += int(s_ok)
        t_truth += int(t_ok)
        s_truth += int(s_ok)
        if t_ok and not s_ok:
            gap_hits += 1

        lp = log_softmax(zt)
        lq = log_softmax(zs)
        kl = fsum(map(mul, map(exp, lp), map(sub, lp, lq)))
        kl_sum += kl

        us = _unit(hs_i)
        diff = [sumprod(proj[j], us) - ut[j] for j in range(d_to)]
        append(
            ProbeRow(
                example_id=e.id,
                region=e.region,
                y=e.y,
                teacher_correct=t_ok,
                student_correct=s_ok,
                teacher_kl_student=kl,
                hidden_distance=sqrt(fsum(map(mul, diff, diff))),
            )
        )

    n = len(probe)
    cka_val = (
        _cka_from_cols(hs, teacher_prep[1], teacher_prep[2])
        if teacher_prep is not None
        else cka(hs, hts)
    )
    gap = GapMetrics(
        acc_gap=gap_hits / n,
        kl_gap=kl_sum / n,
        hid_gap=1.0 - cka_val,
        student_acc=s_acc / n,
        teacher_acc=t_acc / n,
        student_vs_truth=(n - s_truth) / n,
        teacher_vs_truth=(n - t_truth) / n,
    )
    return StudentResult(
        spec_id=spec_id,
        round_index=round_index,
        gap=gap,
        params_digest=student.digest(),
        probe=tuple(rows),
    )


def per_region_accuracy(
    result: StudentResult, world: World
) -> dict[str, dict[str, float]]:
    """按 region 拆开。诊断、归因、报告三处都要用同一个函数 —— 口径只能有一份。

    先单遍分组再逐 region 统计：结果与「每个 region 扫一遍探针」完全相同
    （组内顺序不变，fsum 精确求和），但少扫 `len(regions) − 1` 遍。
    """
    grouped: dict[str, list[ProbeRow]] = {r.id: [] for r in world.regions}
    for p in result.probe:
        cell = grouped.get(p.region)
        if cell is not None:
            cell.append(p)
    out: dict[str, dict[str, float]] = {}
    for r in world.regions:
        rows = grouped[r.id]
        if not rows:
            out[r.id] = {"n": 0.0, "student_acc": 0.0, "teacher_acc": 0.0, "kl": 0.0}
            continue
        out[r.id] = {
            "n": float(len(rows)),
            "student_acc": math.fsum(1.0 for p in rows if p.student_correct) / len(rows),
            "teacher_acc": math.fsum(1.0 for p in rows if p.teacher_correct) / len(rows),
            "kl": math.fsum(p.teacher_kl_student for p in rows) / len(rows),
            "acc_gap": math.fsum(
                1.0 for p in rows if p.teacher_correct and not p.student_correct
            )
            / len(rows),
        }
    return out


def region_gap(result: StudentResult, world: World) -> dict[str, float]:
    """`acc_gap` 的逐 region 拆解。**这是「谁在贡献 Gap」的唯一口径。**"""
    return {k: v["acc_gap"] for k, v in per_region_accuracy(result, world).items()}


def weighted_gap(
    result: StudentResult, world: World, weights: Mapping[str, float]
) -> float:
    """**按优先级加权的 Gap**：`Σ w_r·gap_r / Σ w_r`。

    ## 为什么除了无权平均还要报这一个

    无权平均隐含「五个 region 一样重要」。但 `loop.priority` 里写着的不就是这个
    价值判断吗？如果优先级表说了算，那评价闭环好坏的口径也必须用它 ——
    否则会出现「闭环按价值判断把预算花在最要命的失败类型上，而无权指标说它变差了」
    这种自相矛盾的读数。

    实测里这件事真的发生了：`random` 补题在**无权**口径下赢过 `failure`（1.20 vs 0.51），
    因为随机恰好抽中「好补」的 region。两个口径都报，读者才能看见
    「优先级表在为什么买单」。见 README 附录 B。
    """
    per = per_region_accuracy(result, world)
    num = 0.0
    den = 0.0
    for rid, w in weights.items():
        if rid not in per:
            continue
        num += float(w) * per[rid]["acc_gap"]
        den += float(w)
    return num / den if den > 1e-12 else 0.0


def gap_delta(before: GapMetrics, after: GapMetrics) -> dict[str, float]:
    return {
        "acc_gap": before.acc_gap - after.acc_gap,
        "kl_gap": before.kl_gap - after.kl_gap,
        "hid_gap": before.hid_gap - after.hid_gap,
        "student_acc": after.student_acc - before.student_acc,
    }
