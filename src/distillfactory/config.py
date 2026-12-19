"""配置：世界形状、三层蒸馏声明、闭环参数、门槛。

## 为什么校验比别处重

三层蒸馏（`output` / `logit` / `hidden`）之间的差别**只在信号带宽上**，
所以「声明了 hidden 损失却没有 hidden 信号」这种组合在语法上完全合法、
跑起来也不报错 —— 它只会静默地退化成 logit 蒸馏，然后报告里出现
「hidden 蒸馏和 logit 蒸馏打平」这种结论。**打平是真的，但原因是声明没生效。**

所以这里对每一类「语义上不可能」的声明组合报错，报错文案写成
「**为什么这是错的**」而不只是「不允许」：

- `ce_hard` 只吃 `output`：硬标签是 one-hot，喂给它 logits 会被当成「第 0.3 类的概率」。
- `kl_soft` 需要分布：`output` 是离散类号，没有分布可算。
- `weight_hidden > 0` 必须有 `hidden` 信号：否则 hidden 损失拿不到老师表征，
  它会把「学生自己与自己的距离」优化到 0 —— **损失在降，什么都没学到**。

最后一条是最危险的一类：它让训练曲线看起来完全正常。
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from .schema import (
    DIAGNOSIS_MODES,
    LOSS_KINDS,
    REGION_FIELDS,
    SIGNAL_KINDS,
)

__all__ = [
    "DEFAULTS",
    "ConfigError",
    "THREE_LEVEL_RULES",
    "EXPECTATION_CLAIMS",
    "load_config",
    "validate_config",
    "deep_merge",
    "protocol_digest",
    "version_digest",
    "expectations_of",
]


class ConfigError(ValueError):
    """配置错误。**必须在跑之前抛出** —— 跑了一半才发现的配置问题会污染产物。"""


#: 三层声明之间的一致性规则表。**这张表就是「三层是契约」的实现。**
#: 每条都会在 `acceptance.py` 里被逐条构造反例验证它真的会抛。
THREE_LEVEL_RULES: tuple[str, ...] = (
    "signal_is_known",
    "loss_is_known",
    "ce_hard_needs_output_signal",
    "kl_soft_needs_distribution",
    "relational_loss_needs_hidden_signal",
    "hidden_weight_needs_hidden_signal",
    "temperature_is_positive",
    "levels_have_distinct_signals",
    "levels_are_not_empty",
)


# ------------------------------------------------------------------ 默认值


DEFAULTS: dict[str, Any] = {
    "seed": 20261001,
    "world": {
        "dim": 14,
        "n_classes": 4,
        # 老师宽、学生窄 —— **容量差是 Gap 的下界**，这个下界不是 0，
        # 而且闭环永远打不破它。把这一点当成前提而不是缺陷。
        "teacher_hidden": 32,
        "student_hidden": 28,
        "n_teacher_train": 2500,
        "n_init": 160,
        "n_probe": 300,
        # 类原型的分离度：v_c = normalize(mu + gap·z_c)。越大越分得开。
        # region one-hot 的幅值。**这是「路由好不好学」的旋钮**：取 1.0 时
        # 联合老师只能到 0.687，拆开各自单独训能到 0.92，差距全在路由上。见 world.py。
        "indicator_scale": 2.0,
        "prototype_gap": 0.75,
        # 五个 region = 五种失败类型 = **五个独立的题面族**（`prototype_group` 决定谁和谁共用原型）。
        # 四个旋钮互不重叠，否则「针对哪个失败类型补题」就没有区分度。
        "regions": [
            {
                "id": "clean",
                "label": "干净题",
                "note": "低噪声、离边界远。初始课程里占大头，应当一开始就会。",
                "prototype_group": "base",
                "noise": 0.15,
                "margin": 1.00,
                "sparsity": 1.00,
                "distractor": 0.00,
            },
            {
                "id": "noisy",
                "label": "高噪题",
                "note": "与 clean **共用原型**（同一任务的高噪声档）⇒ 两者之间有部分迁移。",
                "prototype_group": "base",
                "noise": 0.75,
                "margin": 1.00,
                "sparsity": 1.00,
                "distractor": 0.00,
            },
            {
                "id": "boundary",
                "label": "边界题",
                "note": "贴着决策边界。**结构性难**，靠加同区域的题才补得回来。",
                "prototype_group": "boundary",
                "noise": 0.20,
                "margin": 0.35,
                "sparsity": 1.00,
                "distractor": 0.00,
            },
            {
                "id": "sparse",
                "label": "稀疏题",
                "note": "只有 30% 的特征非零。少量样本下学生抓不住线索。",
                "prototype_group": "sparse",
                "noise": 0.25,
                "margin": 1.00,
                "sparsity": 0.30,
                "distractor": 0.00,
            },
            {
                "id": "trap",
                "label": "陷阱题",
                "note": "标签算完之后再往**相邻类**的原型方向拉 —— 系统性陷阱，不是噪声。",
                "prototype_group": "trap",
                "noise": 0.20,
                "margin": 1.00,
                "sparsity": 1.00,
                "distractor": 1.10,
            },
        ],
        # 初始课程是**刻意偏斜的**：trap 只有 5%。闭环要发现的就是这块。
        # 如果初始课程已经均衡，闭环没什么可补的，整个 demo 什么也演示不了。
        "init_mix": {
            "clean": 0.58,
            "noisy": 0.20,
            "boundary": 0.09,
            "sparse": 0.08,
            "trap": 0.05,
        },
    },
    "teacher": {
        "budget": {
            "steps": 250,
            "lr": 0.15,
            "batch": 48,
            "grad_clip": 5.0,
            "init_scale": 0.70,
            "warmup": 0,
            "momentum": 0.9,
            "weight_decay": 0.0,
        }
    },
    "student": {
        "budget": {
            "steps": 220,
            "lr": 0.10,
            "batch": 40,
            "grad_clip": 5.0,
            "init_scale": 0.70,
            "warmup": 0,
            "momentum": 0.9,
            "weight_decay": 0.0002,
        }
    },
    # ---- 三层蒸馏：唯一的「设计空间」，一次枚举，不是搜出来的
    "levels": [
        {
            "id": "output",
            "label": "Output 蒸馏（硬标签）",
            "signal": "output",
            "loss": "ce_hard",
            "temperature": 1.0,
            "weight_hidden": 0.0,
            "note": "只要老师的最终答案。信息量最小，也最便宜（真实系统里只存一段文本）。",
        },
        {
            "id": "logit",
            "label": "Logit 蒸馏（软标签）",
            "signal": "logit",
            "loss": "kl_soft",
            "temperature": 2.0,
            "weight_hidden": 0.0,
            "note": "要老师的整个分布。多出来的是**类间相似度**这种暗知识。",
        },
        {
            "id": "hidden",
            "label": "Hidden 蒸馏（关系式）",
            "signal": "hidden",
            "loss": "kl_soft_relational",
            "temperature": 2.0,
            # 隐藏项在损失里的权重。**这个数是被扫出来的**（见 README 附录 B）：
            # 学生的隐藏宽度比老师窄，`G = ŝŝᵀ` 的秩不够，关系式匹配存在不可约的
            # 失配下限 —— 权重调大只会把表征拧向「迁就 Gram」而伤准确率。
            # 扫过 0.05 / 0.15 / 0.30 / 0.60 / 1.20，闭环收益在 0.05 最好。
            "weight_hidden": 0.05,
            "note": "再加一层表征约束。学生的隐藏宽度与老师不同，只能比 Gram 矩阵（见 distill.py）。",
        },
    ],
    "loop": {
        "rounds": 5,
        "n_new": 90,
        "#": "每轮加多少题。对照组（static / round_robin）加**同样多**，否则比的是数据量不是策略。",
        # 一轮只补一个 region：一轮补五个，Gap 降了也不知道是哪个起作用。
        "difficulty_step": 0.20,
        "max_difficulty": 1.8,
        # 显式优先级表。**不按 n_reject 排序** —— 那是让计数替人做价值判断。
        # 这里写的是「哪类失败更值得补」：陷阱题 > 边界题 > 稀疏题 > 高噪题 > 干净题。
        "priority": {
            "trap": 3.0,
            "boundary": 2.5,
            "sparse": 2.0,
            "noisy": 1.5,
            "clean": 1.0,
        },
        # 「做得不够」的判据：学生答对了，但 KL(老师 ‖ 学生) 还高于这个值。
        "kl_aspiration": 0.35,
        "weak_weight": 0.35,
        # 主动闭环允许的最高难度刻度（对照组也用同一个上限，否则不公平）。
        "n_probe_min": 8,
    },
    # 对照组。`failure` 是本项目主张的那个；另两个是**必须存在**的对照。
    "control": {
        "modes": ["failure", "round_robin", "random"],
        # 对照跑在哪几个层次上。**这里放 `output` 不是凑数** ——
        # 实测（见 README 附录 B）策略差异在最弱的信号上最大：output 层
        # failure 退化、random 收敛。只跑 logit 会把这条线索藏起来。
        "levels": ["output", "logit"],
        "random_seed_offset": 7717,
    },
    "acceptance": {
        # 闭环必须真的把 Gap 压下去这么多（**绝对量**）。
        # 门槛用绝对量而不是 `reduction_share`：share 的分母是各层自己的
        # `gap_initial − gap_floor`，三层从 0.06 到 0.16 不等 ——
        # 跨层比 share 就是拿三个不同口径的数放一张表里比，
        # 而 `benchmark.py` 的文档里已经写明「share 不能跨层直接比」。
        # share 照常报，但不做门槛。
        "min_gap_reduction": 0.020,
        # 弱信号上「随机补题」必须比「按失败补题」好这么多（末轮 Gap 之差）。
        "min_random_over_failure_on_weak_signal": 0.050,
        # 末轮 Gap 相对「同规模均衡数据」的下界，不能差太远。
        "max_gap_over_matched_floor": 1.45,
        # 主动 vs 静态：同样多的题，按失败补必须明显更好。
        "min_active_over_static": 0.012,
        # 三层信号的排序：越丰富信号，Gap 越小（这是**设计期望**，会被实测检验）。
        "min_signal_ordering_margin": 0.0005,
        # 每轮都必须能归因。
        "min_attributable_rounds": 6,
        # 老师必须逐位冻结。**这里没有容差** —— 判据是参数指纹（哈希）逐位相等，
        # 而哈希是二值的，写一个数值容差只会让人以为「允许漂移一点」。
        # 早先配置里有一条 `max_teacher_drift: 0.0` 从来没被读过，
        # 已删 —— 一条没人读的阈值就是一道没人守的门。
        # Gap 单调性允许的违例数。
        "max_gap_monotone_violations": 1,
        # 探针集必须覆盖全部 region，每格至少这么多题。
        "min_probe_per_region": 8,
        # 被针对区域的改善占比。
        "min_targeted_improvement_share": 0.40,
        # 「学生 vs 真值」与**同规模均衡数据**的学生比，而不是拿老师当分母。
        # 老师的 `teacher_vs_truth` 只有 0.11，拿它当分母等于在量「学生比老师弱多少」——
        # 那是容量问题，不是闭环的问题。同口径比较才回答得了
        # 「闭环有没有把学生变得比一份同样大的均衡数据更差」。
        "max_student_truth_over_floor": 1.60,
    },
    # 设计期望。**允许被推翻** —— 被推翻的那几条是报告里最值钱的部分。
    "expectations": {
        "richer_signal_closes_more_gap": True,
        "active_loop_beats_static_expansion": True,
        "gap_converges_monotonically": True,
        "diagnosis_drives_the_loop": True,
        "teacher_stays_frozen": True,
        "targeted_region_improves_most": True,
        "gap_has_a_capacity_floor": True,
        "richer_signal_helps_more_when_data_is_scarce": True,
        "loop_approaches_the_matched_floor": True,
        "output_distill_is_enough_for_clean_regions": True,
        "hardest_region_never_closes": True,
        "hidden_distill_needs_relational_matching": True,
        "student_inherits_teacher_errors": True,
        "noisy_region_gap_is_irreducible": True,
        "logit_beats_output_at_equal_data": True,
        "more_rounds_always_help": True,
        "failure_driven_curriculum_hurts_the_weakest_signal": True,
    },
    "report": {
        "top_n": 12,
    },
}


#: 期望的人话声明。报告里逐条打印「声明 vs 实测」。
EXPECTATION_CLAIMS: dict[str, str] = {
    "richer_signal_closes_more_gap": "信号越丰富（output < logit < hidden），Gap 收得越多",
    "active_loop_beats_static_expansion": "按失败补题（主动）优于同样多的随机补题（静态）",
    "gap_converges_monotonically": "Gap 逐轮单调下降，不会中途反弹",
    "diagnosis_drives_the_loop": "关掉诊断（轮询 / 随机选区域）后闭环明显变差",
    "teacher_stays_frozen": "老师全程逐位冻结，Gap 的变化只能来自学生",
    "targeted_region_improves_most": "每轮的改善集中在被针对的那个 region",
    "gap_has_a_capacity_floor": "Gap 收敛到一个**正的**下界，不是 0（学生比老师窄）",
    "richer_signal_helps_more_when_data_is_scarce": "数据越少，丰富信号的优势越大",
    "loop_approaches_the_matched_floor": "闭环末轮能逼近「同规模均衡数据」的下界",
    "output_distill_is_enough_for_clean_regions": "简单 region 上 output 蒸馏就够了，加信号没用",
    "hardest_region_never_closes": "最难的那个 region 到末轮仍然关不上",
    "hidden_distill_needs_relational_matching": "hidden 层用关系式匹配优于用随机投影",
    "student_inherits_teacher_errors": "学生 vs 真值 的误差不低于 老师 vs 真值（蒸馏会继承老师的错）",
    "noisy_region_gap_is_irreducible": "高噪 region 的 Gap 靠加数据压不下去（容量下界的主要来源）",
    "logit_beats_output_at_equal_data": "同等数据量下 logit 蒸馏优于 output 蒸馏",
    "more_rounds_always_help": "轮数越多越好，不会出现收益递减到零之后反弹",
    "failure_driven_curriculum_hurts_the_weakest_signal": "只有硬标签时，「按失败补难题」把 Gap 推高而不是压低（换成随机补题则能压低）",
}


# ------------------------------------------------------------------ 深合并


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """递归合并。**列表整体替换**（不逐项合并）—— `levels` / `regions` 是列表，
    逐项合并会让「删掉一个 region」变成「删不掉」。

    这条踩过一次：改了 `DEFAULTS` 里的列表却忘了重跑 `dump-config`，
    磁盘上的旧列表整体盖住了新声明，跑出来的数字一个字都没变，而且不报错。
    见 README 附录 C。
    """
    out = dict(base)
    for k, v in over.items():
        if k in out and isinstance(out[k], Mapping) and isinstance(v, Mapping):
            out[k] = deep_merge(out[k], v)
        elif isinstance(v, (str, int, float, bool, type(None))):
            # 不可变标量不需要 deepcopy（配置里绝大多数叶子是标量）。
            out[k] = v
        else:
            out[k] = copy.deepcopy(v)
    return out


# ------------------------------------------------------------------ 校验


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ConfigError(msg)


def _validate_level(spec: Mapping[str, Any], idx: int, seen: dict[str, str]) -> None:
    where = f"levels[{idx}]"
    sid = str(spec.get("id", "")).strip()
    _need(bool(sid), f"{where} 缺少 id")
    _need(sid not in seen, f"{where} 的 id `{sid}` 与 levels[{seen.get(sid, '?')}] 重复")

    signal = str(spec.get("signal", ""))
    loss = str(spec.get("loss", ""))
    _need(
        signal in SIGNAL_KINDS,
        f"{where}（{sid}）的 signal `{signal}` 不在 {SIGNAL_KINDS} 里",
    )
    _need(loss in LOSS_KINDS, f"{where}（{sid}）的 loss `{loss}` 不在 {LOSS_KINDS} 里")

    temp = float(spec.get("temperature", 0.0))
    _need(
        temp > 0.0,
        f"{where}（{sid}）的 temperature 必须为正，得到 {temp} —— "
        f"温度是 0 时 KL 会退化成 argmax 上的硬标签，logit 蒸馏与 output 蒸馏变成同一件事",
    )

    wh = float(spec.get("weight_hidden", 0.0))
    _need(wh >= 0.0, f"{where}（{sid}）的 weight_hidden 不能为负")

    if loss == "ce_hard":
        _need(
            signal == "output",
            f"{where}（{sid}）声明了 ce_hard 却把 signal 设成 `{signal}` —— "
            f"硬标签交叉熵吃的是类号；喂给它 logits 会被当成「第 0.3 类的概率」，"
            f"损失照样下降，但学到的目标与老师的分布无关",
        )
    if loss == "kl_soft":
        _need(
            signal in ("logit", "hidden"),
            f"{where}（{sid}）声明了 kl_soft 却把 signal 设成 `{signal}` —— "
            f"KL 需要一条分布；`output` 是离散类号，没有分布可算",
        )
    if loss == "kl_soft_relational":
        _need(
            signal == "hidden",
            f"{where}（{sid}）声明了 kl_soft_relational 却把 signal 设成 `{signal}` —— "
            f"关系式匹配比的是**隐藏表征**的 Gram 矩阵；没有 hidden 信号时它只能拿"
            f"学生的输出当表征，那是另一件事",
        )
        _need(
            wh > 0.0,
            f"{where}（{sid}）的 loss 是 kl_soft_relational 但 weight_hidden 为 0 —— "
            f"那么 hidden 那一项永远不会进损失，这一层静默退化成 logit 蒸馏",
        )
    if wh > 0.0:
        _need(
            signal == "hidden",
            f"{where}（{sid}）的 weight_hidden={wh} > 0 却没有 hidden 信号 —— "
            f"hidden 损失拿不到老师表征，会把「学生自己与自己的距离」优化到 0："
            f"**损失在降，什么都没学到**。这是本文件里最危险的一类错配，"
            f"因为它让训练曲线看起来完全正常",
        )

    seen[sid] = str(idx)


def _validate_regions(cfg: Mapping[str, Any]) -> None:
    regions = cfg["world"]["regions"]
    _need(len(regions) >= 2, "world.regions 至少要两个 —— 只有一个 region 就没有「失败类型」可言")
    ids = [str(r.get("id", "")) for r in regions]
    _need(len(set(ids)) == len(ids), f"world.regions 的 id 有重复：{ids}")
    for i, r in enumerate(regions):
        for k in REGION_FIELDS:
            _need(k in r, f"world.regions[{i}]（{r.get('id')}）缺少旋钮 `{k}`")
            v = float(r[k])
            _need(v >= 0.0, f"world.regions[{i}].{k} 不能为负，得到 {v}")
        _need(
            float(r["margin"]) > 0.0,
            f"world.regions[{i}]（{r.get('id')}）的 margin 必须为正 —— "
            f"margin=0 表示把题**推到边界上**，标签会变成抛硬币，那不是难，是没答案",
        )

    mix = cfg["world"]["init_mix"]
    missing = [i for i in ids if i not in mix]
    _need(not missing, f"world.init_mix 缺少 region：{missing}")
    tot = float(sum(float(v) for v in mix.values()))
    _need(abs(tot - 1.0) < 1e-9, f"world.init_mix 必须和为 1，得到 {tot}")

    prio = cfg["loop"]["priority"]
    missing_p = [i for i in ids if i not in prio]
    _need(
        not missing_p,
        f"loop.priority 缺少 region：{missing_p} —— 优先级表必须**显式覆盖每一个 region**，"
        f"缺的那个会悄悄退化成「按计数排」，而按计数排正是这张表要避免的事",
    )
    _need(
        len(set(float(v) for v in prio.values())) == len(prio),
        "loop.priority 的取值必须两两不同 —— 有并列时排序会退化成「按字典序」，"
        "而字典序与「哪类失败更值得补」无关",
    )


def validate_config(cfg: Mapping[str, Any]) -> None:
    for key in ("world", "teacher", "student", "levels", "loop", "control", "acceptance"):
        _need(key in cfg, f"配置缺少 `{key}` 段")

    w = cfg["world"]
    _need(int(w["dim"]) >= 2, "world.dim 至少为 2")
    _need(int(w["n_classes"]) >= 2, "world.n_classes 至少为 2")
    _need(
        int(w["student_hidden"]) < int(w["teacher_hidden"]),
        f"student_hidden({w['student_hidden']}) 必须**小于** teacher_hidden"
        f"({w['teacher_hidden']}) —— 学生不比老师窄的话，容量下界是 0，"
        f"而「Gap 收敛到一个正的下界」这条结论就没法演示了",
    )
    _need(int(w["n_probe"]) >= 8, "world.n_probe 太小")
    _need(float(w["prototype_gap"]) > 0.0, "world.prototype_gap 必须为正")

    seen: dict[str, str] = {}
    levels = cfg["levels"]
    _need(len(levels) > 0, "levels 不能为空（THREE_LEVEL_RULES: levels_are_not_empty）")
    for i, spec in enumerate(levels):
        _validate_level(spec, i, seen)
    signals = [str(s["signal"]) for s in levels]
    _need(
        len(set(signals)) == len(signals),
        f"三层蒸馏的 signal 必须两两不同，得到 {signals} —— "
        f"两层用同一个 signal 时它们只在超参上不同，那不是「三层对比」",
    )

    _validate_regions(cfg)

    loop = cfg["loop"]
    _need(int(loop["rounds"]) >= 1, "loop.rounds 至少为 1")
    _need(int(loop["n_new"]) >= 1, "loop.n_new 至少为 1")
    _need(
        float(loop["kl_aspiration"]) > 0.0,
        "loop.kl_aspiration 必须为正 —— 为 0 时 weak.* 诊断恒为空，"
        "闭环会在错误率归零时提前停滞",
    )

    modes = list(cfg["control"]["modes"])
    _need(len(modes) > 0, "control.modes 不能为空")
    _need("failure" in modes, "control.modes 必须包含 `failure`（本项目的策略）")
    bad = [m for m in modes if m not in DIAGNOSIS_MODES]
    _need(not bad, f"control.modes 里有未知模式：{bad}（可选 {DIAGNOSIS_MODES}）")

    # 对照表跑在哪几层。**必须在 levels 里** —— 否则对照表会静默变空，
    # 而「表里少了一行」比「报错」难发现得多。
    ctrl_levels = list(cfg["control"].get("levels", []))
    _need(len(ctrl_levels) > 0, "control.levels 不能为空（对照表总得跑在某一层上）")
    declared = [str(l["id"]) for l in cfg["levels"]]
    unknown = [x for x in ctrl_levels if str(x) not in declared]
    _need(not unknown, f"control.levels 里有未声明的层次：{unknown}（已声明 {declared}）")
    # 弱信号那条门槛要求 output/failure 与 output/random 都存在。
    # 这条门槛是**有意的耦合**：它把「对照表必须包含 output 层」写进了配置校验。
    _need(
        "output" in [str(x) for x in ctrl_levels] and "random" in [str(m) for m in modes],
        "control 必须覆盖 output 层且包含 random —— 否则「弱信号上 failure 退化、"
        "random 恢复」这条门槛没有数据可判（见 acceptance.weak_signal_*）",
    )

    acc = cfg["acceptance"]
    for k, v in acc.items():
        _need(float(v) >= 0.0, f"acceptance.{k} 不能为负")


def expectations_of(cfg: Mapping[str, Any]) -> dict[str, bool]:
    return dict(cfg.get("expectations", {}))


# ------------------------------------------------------------------ 摘要


def protocol_digest(cfg: Mapping[str, Any]) -> str:
    """**协议摘要**：只含口径与门槛，不含 seed、不含规模。

    改一个门槛（协议变了）与换一个种子（同一协议的另一批数据）是两件不同的事，
    混成一个摘要就没法区分「结论变了」与「数据换了」。
    """
    from .rng import digest_of

    return digest_of(
        {
            "world": {
                k: v for k, v in cfg["world"].items() if k not in ("n_init", "n_probe")
            },
            "levels": [dict(s) for s in cfg["levels"]],
            "loop": {k: v for k, v in cfg["loop"].items() if not str(k).startswith("#")},
            "control": cfg["control"],
            "acceptance": cfg["acceptance"],
        },
        length=12,
    )


def version_digest(cfg: Mapping[str, Any]) -> str:
    """**版本摘要**：协议 + 种子 + 规模。产物用这个做内容寻址。"""
    from .rng import digest_of

    return digest_of(
        {
            "protocol": protocol_digest(cfg),
            "seed": cfg["seed"],
            "n_init": cfg["world"]["n_init"],
            "n_probe": cfg["world"]["n_probe"],
            "n_teacher_train": cfg["world"]["n_teacher_train"],
            "budgets": {"teacher": cfg["teacher"]["budget"], "student": cfg["student"]["budget"]},
        },
        length=12,
    )


# ------------------------------------------------------------------ 入口


def load_config(path: str | None = None) -> dict[str, Any]:
    """读配置并深合并到 `DEFAULTS` 上，然后校验。"""
    import json
    from pathlib import Path

    cfg = copy.deepcopy(DEFAULTS)
    if path:
        p = Path(path)
        _need(p.exists(), f"配置文件不存在：{p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        _need(isinstance(raw, dict), "配置文件顶层必须是对象")
        cfg = deep_merge(cfg, raw)
    validate_config(cfg)
    return cfg
