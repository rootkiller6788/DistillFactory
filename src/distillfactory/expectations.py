"""17 条设计期望 vs 实测。**允许被推翻，而且被推翻的那几条最值钱。**

## 为什么期望表与验收门槛是两回事

- **验收门槛**（`acceptance.py`）问的是「这份产物可不可信」：老师冻没冻、探针覆没覆盖、
  三层的声明是不是真的生效了、产物齐不齐。它**必须全绿**，红一条就说明产物不能用。
- **期望表**（本模块）问的是「我原来的想法对不对」。它**应当有红**。
  一个全绿的期望表通常说明期望写得太保守，或者验的是同义反复。

这条分界是本项目最重要的结构决定：把「我信什么」和「什么是真的」放在两个文件里，
就不可能出现「为了让门槛全绿而偷偷改期望」这种事。

## 每条期望都要写清三样

`claim`（人话声明）/ `expected`（拿什么判）/ `observed`（实测是什么）。
少了 `expected`，`holds=False` 就只是一句「不符」；有了它，
读者能自己判断这条是不是「期望本身写得不合理」。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .benchmark import ceiling_table, mode_table, signal_table
from .metrics import region_gap

__all__ = ["evaluate_expectations"]


def _item(
    key: str,
    claim: str,
    expected: Any,
    observed: Any,
    *,
    note: str = "",
) -> dict[str, Any]:
    """一条「声明 vs 实测」。

    `holds` 只看 `observed`：调用点一律把判据算成**布尔**再传进来。
    早先这里写的是「拿 expected 和 observed 比」—— 那等于让两条人话字符串
    决定结论，`holds` 会随措辞变化。判据必须是算出来的，不是描述出来的。
    """
    return {
        "id": key,
        "claim": claim,
        "expected": expected,
        "observed": observed,
        "holds": bool(observed),
        "note": note,
    }


def _num(x: Any) -> float:
    return float(x) if isinstance(x, (int, float)) else 0.0


def evaluate_expectations(
    result: Any,
    claims: Mapping[str, str],
    ablations: Mapping[str, Any] | None = None,
    acc: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """把 `PipelineResult` 与一组独立消融折算成 17 条「声明 vs 实测」。

    `acc` 是 `cfg["acceptance"]`。它进来是因为**几条期望的判据带余量**
    （排序余量、主动优于静态的余量、单调性允许的违例数）——
    余量写在配置里却没人读，就是「声明了却没接线」，
    与「一条从不触发的保险丝」是同一类问题。
    """
    abl = dict(ablations or {})
    a = dict(acc or {})
    margin_sig = float(a.get("min_signal_ordering_margin", 0.0))
    margin_active = float(a.get("min_active_over_static", 0.0))
    max_mono = int(a.get("max_gap_monotone_violations", 0))
    rows = [r.to_dict() for r in result.benchmark.rows]
    sig = signal_table(rows)
    modes = mode_table(rows, "logit")
    floors = ceiling_table(result.floors)
    by_id = {r["spec_id"]: r for r in sig}
    by_mode = {r["mode"]: r for r in modes}

    # 闭环的逐轮 Gap 轨迹（用主表里最丰富的那一层）
    rich = result.loop_of("hidden", "failure") or result.loop_of("logit", "failure")
    traj = [r.gap_after.acc_gap for r in rich.rounds]
    drops = [r.gap_reduction for r in rich.rounds]
    targets = [r.target for r in rich.rounds]
    rr_targets = [r.target for r in (result.loop_of("logit", "round_robin").rounds)]
    attrib_all = all(r.attributable for r in rich.rounds)

    # 逐 region 的末轮学生准确率（用主表三层各自的结果）
    per_region = result.diagnostics["per_region_final"]
    clean = {sid: per_region[f"{sid}/failure"].get("clean", 0.0) for sid in by_id}
    # World shim 只构造一次：`region_gap` 只读 `world.regions` 的 id 列表。
    world_shim = _world_of(result)
    region_gaps = {
        sid: region_gap(loop.final_result, world_shim)
        for sid, loop in ((s, result.loop_of(s, "failure")) for s in by_id)
    }
    hardest = max(
        result.world_check["per_region"],
        key=lambda k: -result.world_check["per_region"][k]["teacher_acc"],
    )
    truth_gap_ok = all(
        _num(r["student_vs_truth"]) >= _num(r["teacher_vs_truth"]) - 1e-9 for r in rows
    )

    items: list[dict[str, Any]] = []
    items.append(
        _item(
            "richer_signal_closes_more_gap",
            claims["richer_signal_closes_more_gap"],
            "share(hidden) > share(logit) > share(output)（余量 "
            f"{margin_sig}）",
            (
                by_id["hidden"]["reduction_share"]
                > by_id["logit"]["reduction_share"] + margin_sig
                and by_id["logit"]["reduction_share"]
                > by_id["output"]["reduction_share"] + margin_sig
            ),
            note=(
                f"实测 {by_id['output']['reduction_share']:.3f} / "
                f"{by_id['logit']['reduction_share']:.3f} / "
                f"{by_id['hidden']['reduction_share']:.3f}"
            ),
        )
    )
    items.append(
        _item(
            "active_loop_beats_static_expansion",
            claims["active_loop_beats_static_expansion"],
            "failure 的 reduction 严格大于 round_robin 与 random（余量 "
            f"{margin_active}）",
            by_mode["failure"]["reduction"] > by_mode["round_robin"]["reduction"] + margin_active
            and by_mode["failure"]["reduction"] > by_mode["random"]["reduction"] + margin_active,
            note=(
                f"实测 failure {by_mode['failure']['reduction']:+.4f} / "
                f"round_robin {by_mode['round_robin']['reduction']:+.4f} / "
                f"random {by_mode['random']['reduction']:+.4f} —— "
                "被推翻的那条，见 README 附录 B 的边际价值表"
            ),
        )
    )
    viol = [i for i in range(1, len(traj)) if traj[i] > traj[i - 1] + 1e-12]
    mono = len(viol) <= max_mono
    items.append(
        _item(
            "gap_converges_monotonically",
            claims["gap_converges_monotonically"],
            f"逐轮 Gap 反弹次数 ≤ {max_mono}",
            mono,
            note=(
                f"违例 {len(viol)} 次；轨迹 " + " → ".join(f"{v:.4f}" for v in traj)
            ),
        )
    )
    # 诊断是否真的在驱动闭环：目标序列不是固定循环，且每轮都能被**独立重算**出来
    indep_ok = True
    for rd in rich.rounds:
        scored = sorted(
            rd.diagnosis, key=lambda d: (-d.score, d.region)
        )
        if scored and scored[0].region != rd.target:
            indep_ok = False
    items.append(
        _item(
            "diagnosis_drives_the_loop",
            claims["diagnosis_drives_the_loop"],
            "目标序列不是固定循环，且每轮目标 == 独立重排后的最高分 region",
            (targets != rr_targets) and len(set(targets)) > 1 and indep_ok,
            note=f"failure 目标序列 {targets}；round_robin {rr_targets}",
        )
    )
    frozen = all(r.teacher_frozen for r in result.loops)
    items.append(
        _item(
            "teacher_stays_frozen",
            claims["teacher_stays_frozen"],
            "所有闭环的首末老师指纹逐位相等",
            frozen,
            note=f"{len(result.loops)} 条闭环全部 teacher_frozen=True"
            if frozen
            else "有闭环的老师动了",
        )
    )
    items.append(
        _item(
            "targeted_region_improves_most",
            claims["targeted_region_improves_most"],
            "每一轮 delta_target_acc > delta_other_acc",
            attrib_all,
            note=f"可归因 {sum(1 for r in rich.rounds if r.attributable)}/{len(rich.rounds)} 轮",
        )
    )
    pos_floor = all(f["oracle_is_positive"] for f in floors)
    items.append(
        _item(
            "gap_has_a_capacity_floor",
            claims["gap_has_a_capacity_floor"],
            "oracle 下界严格大于 0",
            pos_floor,
            note="；".join(f"{f['spec_id']}={f['oracle']:.4f}" for f in floors),
        )
    )
    spread_init = max(r["gap_initial"] for r in sig) - min(r["gap_initial"] for r in sig)
    spread_floor = max(f["matched"] for f in floors) - min(f["matched"] for f in floors)
    items.append(
        _item(
            "richer_signal_helps_more_when_data_is_scarce",
            claims["richer_signal_helps_more_when_data_is_scarce"],
            "初始课程（160 条）上三层的 Gap 离散度 > matched 下界（520 条）上的离散度",
            spread_init > spread_floor,
            note=f"稀疏 {spread_init:.4f} vs 充裕 {spread_floor:.4f}",
        )
    )
    near = all(
        by_id[s]["gap_final"] <= by_id[s]["gap_floor"] * 1.25 + 1e-9 for s in by_id
    )
    items.append(
        _item(
            "loop_approaches_the_matched_floor",
            claims["loop_approaches_the_matched_floor"],
            "三层末轮 Gap 都不高于 matched 下界的 1.25 倍",
            near,
            note="；".join(
                f"{s}: {by_id[s]['gap_final']:.4f} vs {by_id[s]['gap_floor']:.4f}" for s in by_id
            ),
        )
    )
    clean_spread = max(clean.values()) - min(clean.values())
    items.append(
        _item(
            "output_distill_is_enough_for_clean_regions",
            claims["output_distill_is_enough_for_clean_regions"],
            "clean 上三层末轮学生准确率的极差 ≤ 0.05",
            clean_spread <= 0.05,
            note="；".join(f"{s}={clean[s]:.3f}" for s in clean),
        )
    )
    hardest_gap = {s: region_gaps[s].get(hardest, 0.0) for s in region_gaps}
    others = {
        s: max((v for k, v in region_gaps[s].items() if k != hardest), default=0.0)
        for s in region_gaps
    }
    items.append(
        _item(
            "hardest_region_never_closes",
            claims["hardest_region_never_closes"],
            f"老师最弱的 region（{hardest}）在末轮仍是 Gap 最大的那个",
            all(hardest_gap[s] >= others[s] - 1e-9 for s in hardest_gap),
            note="；".join(
                f"{s}: {hardest}={hardest_gap[s]:.4f} vs 次大 {others[s]:.4f}" for s in hardest_gap
            ),
        )
    )
    rel = abl.get("hidden_relational", {})
    proj = abl.get("hidden_projected", {})
    rel_ok = bool(rel) and bool(proj) and (
        _num(rel.get("acc_gap")) <= _num(proj.get("acc_gap"))
        and _num(rel.get("hid_gap")) <= _num(proj.get("hid_gap"))
    )
    items.append(
        _item(
            "hidden_distill_needs_relational_matching",
            claims["hidden_distill_needs_relational_matching"],
            "同一次初始拟合里，关系式匹配的 acc_gap 与 hid_gap 都不高于随机投影",
            rel_ok,
            note=(
                f"关系式 acc={_num(rel.get('acc_gap')):.4f} hid={_num(rel.get('hid_gap')):.4f}；"
                f"随机投影 acc={_num(proj.get('acc_gap')):.4f} hid={_num(proj.get('hid_gap')):.4f}"
            ),
        )
    )
    items.append(
        _item(
            "student_inherits_teacher_errors",
            claims["student_inherits_teacher_errors"],
            "每条闭环的 student_vs_truth ≥ teacher_vs_truth",
            truth_gap_ok,
            note="；".join(
                f"{r['spec_id']}/{r['mode']} {r['student_vs_truth']:.4f} vs "
                f"{r['teacher_vs_truth']:.4f}"
                for r in rows[:3]
            ),
        )
    )
    noisy_gap = {s: region_gaps[s].get("noisy", 0.0) for s in region_gaps}
    items.append(
        _item(
            "noisy_region_gap_is_irreducible",
            claims["noisy_region_gap_is_irreducible"],
            "noisy 在末轮仍是 Gap 前二（加数据压不下去）",
            all(
                noisy_gap[s] >= sorted(region_gaps[s].values(), reverse=True)[1] - 1e-9
                for s in noisy_gap
            ),
            note="；".join(
                f"{s}={noisy_gap[s]:.4f} 全表 "
                + ",".join(f"{k}:{v:.3f}" for k, v in sorted(region_gaps[s].items()))
                for s in list(noisy_gap)[:1]
            ),
        )
    )
    items.append(
        _item(
            "logit_beats_output_at_equal_data",
            claims["logit_beats_output_at_equal_data"],
            "同数据量下 gap_final(logit) < gap_final(output)",
            by_id["logit"]["gap_final"] < by_id["output"]["gap_final"],
            note=f"{by_id['logit']['gap_final']:.4f} vs {by_id['output']['gap_final']:.4f}",
        )
    )
    items.append(
        _item(
            "more_rounds_always_help",
            claims["more_rounds_always_help"],
            "每一轮的 gap_reduction 都严格大于 0",
            all(d > 0.0 for d in drops),
            note="逐轮下降 " + ", ".join(f"{d:+.4f}" for d in drops),
        )
    )
    # 这条是「最难 ≠ 最可补」在最弱信号上的形态：failure 把题全压在难题上，
    # 而硬标签在难题上携带的信息不足以支撑学习 —— 补题变成了灌噪声。
    # 判据要**两半都成立**才叫结论：failure 退化，且同一层换成 random 就恢复。
    weak = {m: next((r for r in rows if r["spec_id"] == "output" and r["mode"] == m), None)
            for m in ("failure", "random", "round_robin")}
    both = weak["failure"] is not None and weak["random"] is not None
    items.append(
        _item(
            "failure_driven_curriculum_hurts_the_weakest_signal",
            claims["failure_driven_curriculum_hurts_the_weakest_signal"],
            "output 层 failure 的 gap_final ≥ gap_initial，且 random 的 gap_final < failure 的",
            bool(both)
            and weak["failure"]["gap_final"] >= weak["failure"]["gap_initial"]
            and weak["random"]["gap_final"] < weak["failure"]["gap_final"],
            note=(
                "；".join(
                    f"{m}: {weak[m]['gap_initial']:.4f}->{weak[m]['gap_final']:.4f}"
                    for m in ("failure", "round_robin", "random") if weak[m] is not None
                )
                if both
                else "产物里缺 output/failure 或 output/random"
            ),
        )
    )
    return items


def _world_of(result: Any) -> Any:
    """`region_gap` 需要一个 `World`，而 `PipelineResult` 里只留了它的描述。

    这里**不重建世界**（重建会得到不同的随机流），而是用一个最小的 shim：
    `region_gap` 只用到 `world.regions` 的 id 列表。
    """
    from .schema import Region, World

    regions = tuple(
        Region(
            id=str(r["id"]), label=str(r["label"]), note="",
            noise=float(r["noise"]), margin=float(r["margin"]),
            sparsity=float(r["sparsity"]), distractor=float(r["distractor"]),
        )
        for r in result.diagnostics["regions"]
    )
    return World(
        dim=0, n_classes=0, prototypes={}, regions=regions,
        examples=(), probe=(), digest=str(result.world_check["world_digest"]),
    )


def summarize(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    holds = [i for i in items if i["holds"]]
    return {
        "n": len(items),
        "n_holds": len(holds),
        "n_overturned": len(items) - len(holds),
        "overturned": [i["id"] for i in items if not i["holds"]],
        "items": list(items),
    }
