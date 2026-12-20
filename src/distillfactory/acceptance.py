"""验收：**门槛** + **对抗用例**。`run` 每次都跑，红了就是产物不能用。

## 为什么门槛与对抗用例必须分开写

- **门槛**问「这份产物可不可信」。它读的是**产物本身**（Gap、归因、冻结、覆盖），
  一条不过就说明这次运行的结果不能用。
- **对抗用例**问「这个检查器本身灵不灵」。每条都**构造一个应当被抓住的反例**，
  再断言它真的被抓住了。

只写门槛不写对抗，是「一条从不触发的保险丝与没有保险丝无法区分」的另一种形态：
`teacher_frozen` 这条门槛在老师**根本没被改过**的代码里永远是绿的，
你无法分辨是「冻结生效」还是「这段代码根本没检查」。

## 门槛里没有「期望」

「按失败补题应当好于随机」是**期望**，不是门槛 —— 实测它被推翻了。
把它写成门槛，结果只有两个：要么门槛常年红着没人看，要么有人去改期望把它糊绿。
两者都比「承认它被推翻」糟。见 `expectations.py` 的模块文档。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .config import ConfigError, deep_merge, validate_config
from .curriculum import diagnose, difficulty_for, generate_hard_cases, pick_target
from .distill import compute_loss
from .metrics import measure_gap
from .model import GradBuffers, MLP
from .rng import Rng
from .schema import DistillSpec, ProbeRow, StudentResult, TeacherSignal, TrainBudget
from .train import train_student
from .world import build_world, generate_examples, region_indices

__all__ = ["run_acceptance"]


def _gate(gid: str, claim: str, ok: bool, detail: str = "") -> dict[str, Any]:
    return {"id": gid, "claim": claim, "ok": bool(ok), "detail": detail}


def _case(cid: str, claim: str, ok: bool, detail: str = "") -> dict[str, Any]:
    return {"id": cid, "claim": claim, "ok": bool(ok), "detail": detail}


def _raises(fn: Any) -> str:
    """跑 `fn`，返回 'ok' 或它抛出的异常类型名。"""
    try:
        fn()
    except ConfigError:
        return "ConfigError"
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__
    return "ok"


# ------------------------------------------------------------------ 三层规则的反例


def _three_level_counterexamples(cfg: Mapping[str, Any]) -> list[tuple[str, str, Any]]:
    """给 `THREE_LEVEL_RULES` 的 9 条各造一个反例。**每条都必须抛。**

    做法是「改一个字段再校验」：把声明改坏，看 `validate_config` 认不认。
    这是「三层是契约」这句话唯一可执行的证据 —— 否则那 9 条规则只是注释。
    """
    # validate_config 只读配置；反例只需要替换被改的键（这里都是 levels），
    # 不必为 9 条规则各 deepcopy 一遍整份配置。dict(cfg) 是浅拷贝，足够隔离顶层键。
    base = dict(cfg)
    out: list[tuple[str, str, Any]] = []

    def bad(rule: str, claim: str, patch: dict[str, Any]) -> None:
        out.append((rule, claim, {**base, **patch}))

    levels = list(base["levels"])
    L = lambda i, **kw: [  # noqa: E731
        {**levels[j], **kw} if j == i else levels[j] for j in range(len(levels))
    ]

    bad("signal_is_known", "未知 signal 被拒", {"levels": L(0, signal="telepathy")})
    bad("loss_is_known", "未知 loss 被拒", {"levels": L(0, loss="mse")})
    bad("ce_hard_needs_output_signal", "ce_hard 配 logit 信号被拒",
        {"levels": L(0, loss="ce_hard", signal="logit")})
    bad("kl_soft_needs_distribution", "kl_soft 配 output 信号被拒",
        {"levels": L(1, loss="kl_soft", signal="output")})
    bad("relational_loss_needs_hidden_signal",
        "relational 配 logit 信号被拒",
        {"levels": L(2, loss="kl_soft_relational", signal="logit")})
    bad("hidden_weight_needs_hidden_signal",
        "weight_hidden>0 却无 hidden 信号被拒",
        {"levels": L(1, weight_hidden=0.5)})
    bad("temperature_is_positive", "温度 0 被拒", {"levels": L(0, temperature=0.0)})
    bad("levels_have_distinct_signals",
        "两层用同一个 signal 被拒",
        {"levels": L(1, signal="output", loss="ce_hard", temperature=1.0, weight_hidden=0.0)})
    bad("levels_are_not_empty", "levels 为空被拒", {"levels": []})
    return out


# ------------------------------------------------------------------ 主入口


def run_acceptance(
    cfg: Mapping[str, Any],
    result: Any,
    *,
    world: Any = None,
    teacher: Any = None,
    products: Mapping[str, Any] | None = None,
    lineage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """跑全部门槛与对抗用例。**不写盘。**"""
    acc_cfg = cfg["acceptance"]
    rows = [r.to_dict() for r in result.benchmark.rows]
    main_rows = [r for r in rows if r["mode"] == "failure"]
    floors = result.floors
    gates: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []

    # ---------------- 门槛：世界与老师
    wc = result.world_check
    gates.append(
        _gate(
            "teacher_above_chance",
            "每个 region 的老师都显著高于均匀猜测",
            bool(wc["teacher_above_chance"]),
            f"最低 {wc['teacher_min_acc']:.4f} / chance {wc['chance']:.4f}",
        )
    )
    gates.append(
        _gate(
            "regions_distinguishable",
            "各 region 的难度确实不同（不然「按失败类型补题」没有区分度）",
            bool(wc["regions_are_distinguishable"]),
            f"老师准确率极差 {wc['teacher_acc_spread']:.4f}",
        )
    )
    per = wc["per_region"]
    worst = min(per, key=lambda k: per[k]["teacher_acc"])
    gates.append(
        _gate(
            "hardest_region_is_structural",
            "最难的那个 region 是结构性难（boundary / sparse / trap），不是 clean",
            worst != "clean",
            f"最弱 region = {worst}（{per[worst]['teacher_acc']:.4f}）",
        )
    )

    # ---------------- 门槛：探针集
    min_probe = int(acc_cfg["min_probe_per_region"])
    thin = [k for k, v in per.items() if int(v["n"]) < min_probe]
    gates.append(
        _gate("probe_covers_regions", f"每个 region 的探针不少于 {min_probe} 条",
              not thin, f"薄格子 {thin}" if thin else f"{len(per)} 个 region 全覆盖")
    )
    probe_ids = [tuple(p.example_id for p in result.loops[0].final_result.probe)]
    same = all(
        tuple(p.example_id for p in r.final_result.probe) == probe_ids[0]
        for r in result.loops
    )
    gates.append(
        _gate(
            "probe_fixed_across_loops",
            "探针集在全部闭环之间逐条相同（否则「Gap 下降」可能只是题变了）",
            same and len(probe_ids[0]) == len(world.probe) if world is not None else same,
            f"{len(probe_ids[0])} 条探针 × {len(result.loops)} 条闭环",
        )
    )

    # ---------------- 门槛：三层声明
    levels = cfg["levels"]
    signals = [str(x["signal"]) for x in levels]
    gates.append(
        _gate(
            "levels_declared_and_distinct",
            "三个层次都声明了，且 signal 两两不同",
            len(levels) == 3 and len(set(signals)) == 3,
            f"{[x['id'] for x in levels]} / {signals}",
        )
    )
    for rule, claim, bad_cfg in _three_level_counterexamples(cfg):
        cases.append(
            _case(
                f"three_level_rule::{rule}",
                f"{claim}（THREE_LEVEL_RULES: {rule}）",
                _raises(lambda c=bad_cfg: validate_config(c)) == "ConfigError",
                "反例被 validate_config 抓住",
            )
        )

    # ---------------- 门槛：老师冻结 / 闭环有效
    gates.append(
        _gate(
            "teacher_frozen_all_loops",
            "全部闭环首末老师指纹**逐位相等**（哈希判据，没有容差）",
            all(r.teacher_frozen for r in result.loops),
            f"{sum(1 for r in result.loops if r.teacher_frozen)}/{len(result.loops)}",
        )
    )
    # 信号带宽：只有硬标签的层次（`signal == "output"`）在难题上无梯度可用。
    # 下面的门槛按它分两层 —— 但**不是把弱信号放走**，而是把它单独钉住。
    sig_of = {str(l["id"]): str(l["signal"]) for l in cfg["levels"]}
    # 「信号带分布」的全部闭环（主表 + 对照）—— 下界那条门槛用这个集合。
    dist_rows = [r for r in rows if sig_of.get(r["spec_id"], "output") != "output"]
    main_dist = [
        r for r in rows
        if r["mode"] == "failure" and sig_of.get(r["spec_id"], "output") != "output"
    ]
    min_red = float(acc_cfg["min_gap_reduction"])
    weak_dist = [
        f"{r['spec_id']}/{r['mode']}"
        for r in main_dist
        if r["gap_final"] >= r["gap_initial"] or r["reduction"] < min_red
    ]
    gates.append(
        _gate(
            "main_distribution_loops_reduce_gap",
            f"主表里信号带分布的闭环（{[r['spec_id'] for r in main_dist]}）"
            f"末轮 Gap 都低于初始且 reduction ≥ {min_red}",
            not weak_dist,
            f"没做到：{weak_dist}" if weak_dist else
            "；".join(f"{r['spec_id']} {r['reduction']:+.4f}" for r in main_dist),
        )
    )

    # ---- 否定性结论也要有保险丝：弱信号退化，且换成随机补题就恢复。
    #      只断言「退化了」是半个结论；两半都断言，才能把「退化来自策略而非信号」
    #      这句话钉在门槛里 —— 哪天它翻了，这条会红，而不是静静地从报告里消失。
    idx = {(r["spec_id"], r["mode"]): r for r in rows}
    wf, wr = idx.get(("output", "failure")), idx.get(("output", "random"))
    margin = float(acc_cfg["min_random_over_failure_on_weak_signal"])
    if wf is None or wr is None:
        gates.append(
            _gate(
                "weak_signal_degrades_under_failure_but_recovers_under_random",
                "弱信号（output）上 failure 退化、random 恢复",
                False,
                "产物里没有 output/failure 或 output/random —— "
                "`control.levels` 必须含 `output`、`control.modes` 必须含 `random`",
            )
        )
    else:
        degrades = wf["gap_final"] >= wf["gap_initial"]
        recovers = wr["gap_final"] <= wf["gap_final"] - margin
        gates.append(
            _gate(
                "weak_signal_degrades_under_failure_but_recovers_under_random",
                f"弱信号（output）上 failure 退化、random 至少好 {margin}",
                degrades and recovers,
                f"failure {wf['gap_initial']:.4f}->{wf['gap_final']:.4f}｜"
                f"random ->{wr['gap_final']:.4f}（差 {wf['gap_final'] - wr['gap_final']:+.4f}）",
            )
        )
    over = [
        f"{r['spec_id']}/{r['mode']}"
        for r in dist_rows
        if r["gap_final"] > r["gap_floor"] * float(acc_cfg["max_gap_over_matched_floor"]) + 1e-9
    ]
    gates.append(
        _gate(
            "max_gap_over_matched_floor",
            f"带分布的闭环末轮 Gap 不超过 matched 下界的 "
            f"{acc_cfg['max_gap_over_matched_floor']} 倍"
            "（弱信号不在此列 —— 它比下界差是本项目要报告的结论，由 weak_signal_* 单独钉住）",
            not over, f"超出：{over}" if over else "全部在界内",
        )
    )
    gates.append(
        _gate(
            "oracle_floor_positive",
            "容量下界严格大于 0（闭环永远打不破它，那不是缺陷）",
            all(float(f["oracle"]["acc_gap"]) > 0.0 for f in floors.values()),
            "；".join(f"{k}={float(v['oracle']['acc_gap']):.4f}" for k, v in floors.items()),
        )
    )

    # ---------------- 门槛：归因
    attrib = sum(r["n_attributable"] for r in main_rows)
    total_rounds = sum(r["n_rounds"] for r in main_rows)
    need = int(acc_cfg["min_attributable_rounds"])
    gates.append(
        _gate("min_attributable_rounds", f"主表至少 {need} 轮可归因",
              attrib >= need, f"{attrib}/{total_rounds} 轮")
    )
    num = sum(abs(r.delta_target_acc) for r in _rounds_of(result, "failure"))
    den = num + sum(abs(r.delta_other_acc) for r in _rounds_of(result, "failure"))
    share = num / den if den > 1e-12 else 0.0
    gates.append(
        _gate(
            "min_targeted_improvement_share",
            f"被针对区域的改善占总变化的比例 ≥ {acc_cfg['min_targeted_improvement_share']}",
            share >= float(acc_cfg["min_targeted_improvement_share"]),
            f"{share:.4f}",
        )
    )

    # ---------------- 门槛：对照组必须公平
    ctrl_levels = [str(x) for x in cfg["control"]["levels"]]
    mode_rows = [r for r in rows if r["spec_id"] in ctrl_levels]
    sizes = {
        lv: sorted({r["n_dataset_final"] for r in mode_rows if r["spec_id"] == lv})
        for lv in ctrl_levels
    }
    gates.append(
        _gate(
            "control_modes_equal_data",
            "每一层里，各模式加同样多的题（否则比的是数据量不是策略）",
            all(len(v) <= 1 for v in sizes.values()) and bool(sizes),
            str({k: (v[0] if len(v) == 1 else v) for k, v in sizes.items()}),
        )
    )
    diff_ok, diff_detail = _difficulty_schedule_ok(result, cfg)
    gates.append(
        _gate("control_modes_same_difficulty_rule",
              "每轮难度 == difficulty_for(该 region 已被补的次数)，三种模式同一条规则",
              diff_ok, diff_detail)
    )
    # 下界只与 (spec, 数据量) 有关，与 mode 无关 ⇒ **同一层的各模式必须共用同一个下界**。
    # 早先这条写的是「三个下界两两不同」—— 那是个错误的代理判据：
    # output 与 hidden 的下界恰好都是 0.3033 时会误报，而它本来要查的
    # 「同一层的两个模式用了不同的下界」它一点也查不出来。
    by_level: dict[str, set[float]] = {}
    for r in rows:
        by_level.setdefault(r["spec_id"], set()).add(round(float(r["gap_floor"]), 12))
    mixed = {k: sorted(v) for k, v in by_level.items() if len(v) > 1}
    gates.append(
        _gate(
            "floors_shared_across_modes",
            "同一层的各模式共用同一个下界（下界只与 spec 和数据量有关，与 mode 无关）",
            not mixed,
            f"同层多值：{mixed}" if mixed else
            str({k: sorted(v)[0] for k, v in sorted(by_level.items())}),
        )
    )

    # ---------------- 门槛：Gap 是双边度量
    # ① 方向必须对：学生相对真值不会优于老师（口径没被算反）。
    # ② **同口径**比较：闭环末轮的学生不能比「同规模均衡数据」训出来的学生差太多。
    #    早先这里是拿 `teacher_vs_truth`（0.11）当分母，比值天然是 4~5 倍 ——
    #    那量的是「学生比老师弱多少」，是容量问题，不是闭环的问题。
    dir_ok = all(
        r["student_vs_truth"] >= r["teacher_vs_truth"] - 1e-9 for r in rows
    )
    max_ratio = float(acc_cfg["max_student_truth_over_floor"])
    bad_ratio = [
        f"{r['spec_id']}/{r['mode']}"
        for r in rows
        if r["student_vs_truth"]
        > float(floors[r["spec_id"]]["matched"]["student_vs_truth"]) * max_ratio + 1e-9
    ]
    worst_ratio = max(
        (r["student_vs_truth"] / float(floors[r["spec_id"]]["matched"]["student_vs_truth"]),
         f"{r['spec_id']}/{r['mode']}")
        for r in rows
    )
    gates.append(
        _gate(
            "gap_is_two_sided",
            "student_vs_truth 与 teacher_vs_truth 分开报、方向正确，"
            f"且末轮学生相对真值不超过同规模均衡学生的 {max_ratio} 倍",
            dir_ok and not bad_ratio,
            (f"超标 {bad_ratio}｜" if bad_ratio else "")
            + f"最差比值 {worst_ratio[0]:.3f}（{worst_ratio[1]}）；"
            f"老师 vs 真值 {rows[0]['teacher_vs_truth']:.4f}，"
            f"学生 vs 真值 {rows[0]['student_vs_truth']:.4f}",
        )
    )

    # ---------------- 门槛：产物
    if products is not None:
        missing = [k for k in products if not str(k).endswith((".json", ".csv", ".md", ".html", ".dot"))]
        gates.append(
            _gate("products_are_serialisable", "全部产物的扩展名都是已知的文本格式",
                  not missing, f"可疑：{missing}" if missing else f"{len(products)} 个产物")
        )
        gates.append(
            _gate(
                "products_include_report",
                "产物里有 report.md 与 report.html",
                "report.md" in products and "report.html" in products,
                f"{len(products)} 个文件",
            )
        )

    # ---------------- 门槛：血缘
    # 「血缘 ok」曾经只出现在 `version.json` 里 —— 一个报告里看得见、却没人在守的数。
    # 三条不变量（不多 / 不少 / 无环可达）都要真的红得起来。
    if result is not None:
        from .lineage import build_lineage, check_lineage

        # 调用方（build_products）可能已经算好血缘图，直接复用。
        lin = lineage if lineage is not None else build_lineage(cfg, result)
        lc = check_lineage(lin)
        gates.append(
            _gate(
                "lineage_is_sound",
                "血缘图满足「不多 / 不少 / 无环可达」三条不变量",
                bool(lc["ok"]),
                f"{lc['n_nodes']} 节点 / {lc['n_edges']} 边"
                + ("；".join([""] + lc["problems"]) if lc["problems"] else "，无问题"),
            )
        )

    # ---------------- 对抗用例
    cases.extend(_adversarial_cases(cfg, result, world, teacher))

    n_failed = sum(1 for g in gates if not g["ok"]) + sum(1 for c in cases if not c["ok"])
    return {
        "n_gates": len(gates),
        "n_cases": len(cases),
        "n_failed": n_failed,
        "gates": gates,
        "cases": cases,
        "failed": [g["id"] for g in gates if not g["ok"]] + [c["id"] for c in cases if not c["ok"]],
    }


def _rounds_of(result: Any, mode: str) -> list[Any]:
    out: list[Any] = []
    for r in result.loops:
        if r.mode == mode:
            out.extend(r.rounds)
    return out


def _difficulty_schedule_ok(result: Any, cfg: Mapping[str, Any]) -> tuple[bool, str]:
    """每轮的难度必须等于 `difficulty_for(该 region 已被补的次数)` —— 三种模式同一条规则。"""
    for loop in result.loops:
        counts: dict[str, int] = {}
        for rd in loop.rounds:
            want = difficulty_for(counts.get(rd.target, 0), cfg)
            if abs(want - rd.difficulty) > 1e-12:
                return False, f"{loop.mode} 第 {rd.index} 轮：期望 {want} 得到 {rd.difficulty}"
            counts[rd.target] = counts.get(rd.target, 0) + 1
    return True, "全部相符"


# ------------------------------------------------------------------ 对抗用例


def _adversarial_cases(
    cfg: Mapping[str, Any], result: Any, world: Any, teacher: Any
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # ---- ① 诊断必须对「老师的信息」完全盲
    if result.loops and result.loops[0].rounds:
        src = result.loops[0].initial_result
        rows_a = diagnose(src, world, cfg, round_index=1)

        def blind(**patch: Any) -> Any:
            probe = tuple(
                ProbeRow(
                    example_id=p.example_id, region=p.region, y=p.y,
                    teacher_correct=patch.get("teacher_correct", p.teacher_correct),
                    student_correct=p.student_correct,
                    teacher_kl_student=patch.get("kl", p.teacher_kl_student),
                    hidden_distance=p.hidden_distance,
                )
                for p in src.probe
            )
            fake = StudentResult(
                spec_id=src.spec_id, round_index=src.round_index, gap=src.gap,
                params_digest=src.params_digest, probe=probe,
            )
            return diagnose(fake, world, cfg, round_index=1)

        flipped = blind(teacher_correct=not src.probe[0].teacher_correct)
        cases.append(
            _case(
                "diagnosis_blind_to_teacher",
                "把探针里的 teacher_correct 全部翻转，诊断结果一字不变",
                [(d.region, d.n_reject, d.n_weak) for d in flipped]
                == [(d.region, d.n_reject, d.n_weak) for d in rows_a],
                "诊断只读学生",
            )
        )
        zeroed = blind(kl=0.0)
        cases.append(
            _case(
                "diagnosis_reads_kl_not_truth",
                "把 KL 全部置 0 后 weak 计数归零（说明它读的确实是 KL，不是别的）",
                sum(d.n_weak for d in zeroed) == 0,
                f"weak 从 {sum(d.n_weak for d in rows_a)} 变成 0",
            )
        )

    # ---- ② 生成器：目标 region 与难度旋钮
    if world is not None:
        ridx = region_indices(world)
        target = world.regions[-1].id
        gen = generate_hard_cases(
            world=world, cfg=cfg, region_id=target, n=25, difficulty=1.0,
            rng=Rng("adv-gen"), tag="active",
        )
        cases.append(
            _case(
                "hard_cases_stay_in_the_target_region",
                "按需生成的题全部落在被针对的 region 里",
                all(e.region == target for e in gen) and len(gen) == 25,
                f"{len(gen)} 条，region 集合 {sorted({e.region for e in gen})}",
            )
        )
        cases.append(
            _case(
                "hard_cases_ids_are_traceable",
                "每条生成题 id 里带 region 前缀（任何产物都能反查失败类型）",
                all(e.id.startswith(target) for e in gen),
                f"样例 id {gen[0].id}",
            )
        )
        r = world.regions[-1]
        easy = generate_examples(
            region=r, region_index=ridx[r.id], n_regions=len(world.regions), n=200,
            prototypes=world.protos(r.id), rng=Rng("adv-easy"), id_prefix="e#",
            indicator_scale=float(cfg["world"]["indicator_scale"]), difficulty=1.0,
        )
        hard = generate_examples(
            region=r, region_index=ridx[r.id], n_regions=len(world.regions), n=200,
            prototypes=world.protos(r.id), rng=Rng("adv-hard"), id_prefix="h#",
            indicator_scale=float(cfg["world"]["indicator_scale"]), difficulty=2.4,
        )
        d = len(world.regions)
        var_e = math.fsum(_var(e.x[: len(e.x) - d]) for e in easy) / len(easy)
        var_h = math.fsum(_var(e.x[: len(e.x) - d]) for e in hard) / len(hard)
        cases.append(
            _case(
                "difficulty_only_raises_noise",
                "难度刻度只放大噪声（信息维方差随难度单调上升）",
                var_h > var_e,
                f"方差 {var_e:.4f} → {var_h:.4f}",
            )
        )
        cases.append(
            _case(
                "generator_is_deterministic",
                "同一组参数生成两次，逐位相同",
                [e.x for e in gen]
                == [
                    e.x
                    for e in generate_hard_cases(
                        world=world, cfg=cfg, region_id=target, n=25, difficulty=1.0,
                        rng=Rng("adv-gen"), tag="active",
                    )
                ],
                "同种子同参数",
            )
        )

    # ---- ③ 抽样：这一条是回归闸门，它守着一个真实踩过的坑
    rng = Rng("adv-sample")
    n, k, trials = 400, 32, 800
    counts = [0] * n
    means = []
    for _ in range(trials):
        idx = rng.sample_indices(n, k)
        means.append(math.fsum(idx) / k)
        for i in idx:
            counts[i] += 1
    exp = trials * k / n
    mean_idx = math.fsum(means) / len(means)
    cases.append(
        _case(
            "sample_indices_is_uniform",
            "抽 batch 的边际分布均匀：每个下标被抽中的次数都在期望的 ±60% 内",
            min(counts) > exp * 0.4 and max(counts) < exp * 1.6,
            f"期望 {exp:.0f}，实际 [{min(counts)}, {max(counts)}]",
        )
    )
    cases.append(
        _case(
            "sample_indices_covers_the_whole_range",
            "一个 batch 的平均下标 ≈ n/2（第一版 bug 时它是 k/2 ≈ 16）",
            abs(mean_idx - n / 2) < n * 0.05,
            f"平均下标 {mean_idx:.1f}，应为 {n / 2:.1f}",
        )
    )

    # ---- ④ 梯度：三项非平凡损失都过有限差分。
    #     **`kl_soft` 只验得到 W2 那条路**（它的 dhidden 恒为 0），
    #     所以 W1 那条路只能靠 relational / projected 验 ——
    #     而这正是「上游梯度口径」那个 bug 藏了整轮标定的地方。
    cases.append(_case("kl_soft_gradient", "带温度 KL 的解析梯度 == 有限差分",
                       *_grad_case("kl_soft")))
    cases.append(_case("relational_gradient", "关系式表征匹配的解析梯度 == 有限差分",
                       *_grad_case("kl_soft_relational")))
    cases.append(_case("projected_gradient", "随机投影匹配（消融）的解析梯度 == 有限差分",
                       *_grad_case("kl_soft_projected")))
    # 保险丝：`kl_soft` 的隐藏通路必须是**恰好 0** —— 它没有 hidden 信号。
    # 若哪天有人把 dhidden 接错成「总有一项非零」，这条会红。
    cases.append(
        _case(
            "kl_soft_has_no_hidden_gradient",
            "kl_soft 对隐藏层零梯度（没有 hidden 信号就不该碰 W1）",
            _hidden_grad_is_zero("kl_soft"),
            "W1 梯度全为 0",
        )
    )

    # ---- ⑤ 双边度量：零学生的预测恒为类 0，所以 student_vs_truth 必须**恰好**
    #         等于「真值不是类 0 的探针占比」。早先这里断言 `== 1.0`，
    #         那是把「零学生全错」当成了前提 —— 而探针里本来就有一部分真值是类 0。
    if world is not None and teacher is not None:
        probe = world.probe[:60]
        zero = MLP.init(world.dim, int(cfg["world"]["student_hidden"]), world.n_classes,
                        scale=0.0, rng=Rng("adv-zero"))
        res = measure_gap(spec_id="adv", round_index=0, teacher=teacher, student=zero,
                          world=world, probe=probe, proj=None)
        share0 = sum(1 for e in probe if int(e.y) == 0) / len(probe)
        expect_svt = 1.0 - share0
        cases.append(
            _case(
                "zero_student_matches_class_zero_share",
                "零学生（argmax 恒为类 0）的 student_vs_truth 恰好等于 1 − 类 0 占比"
                "（口径没被算反）",
                abs(res.gap.student_vs_truth - expect_svt) < 1e-9,
                f"{res.gap.student_vs_truth:.6f} vs 期望 {expect_svt:.6f}"
                f"（类 0 占比 {share0:.4f}）",
            )
        )
        cases.append(
            _case(
                "measure_gap_works_without_explicit_projection",
                "不显式传投影时 measure_gap 仍可算（三种层次都要能报 hidden_distance）",
                len(res.probe) == len(probe) and all(p.hidden_distance >= 0 for p in res.probe),
                f"{len(res.probe)} 行",
            )
        )

    # ---- ⑥ 老师指纹对扰动敏感（不然「冻结」这条门槛可能永远绿）
    if teacher is not None:
        before = teacher.digest()
        victim = next(iter(teacher.experts.values()))
        victim.W1[0][0] += 1e-6
        after = teacher.digest()
        victim.W1[0][0] -= 1e-6
        cases.append(
            _case(
                "teacher_digest_is_sensitive",
                "老师参数动 1e-6，指纹就变（否则「冻结」的检查是假的）",
                before != after,
                f"{before[:12]} → {after[:12]}",
            )
        )

    # ---- ⑦ 保险丝：动量与权重衰减必须真的接进了更新
    cases.append(_case("momentum_is_wired", "momentum 0 vs 0.9 得到不同参数",
                       *_fuse_case(cfg, "momentum")))
    cases.append(_case("weight_decay_is_wired", "weight_decay 0 vs 0.01 得到不同参数",
                       *_fuse_case(cfg, "weight_decay")))

    # ---- ⑧ 从同一份初始化重训（「每轮可归因」的前提）
    cases.append(_case("student_retrains_from_same_init",
                       "同一 spec + 同一信号，两次训练参数逐位相同",
                       *_determinism_case(cfg)))

    # ---- ⑨ 世界确定性
    if world is not None:
        cases.append(
            _case(
                "world_is_deterministic",
                "同一份配置造两次世界，指纹相同",
                build_world(cfg).digest == world.digest,
                world.digest,
            )
        )

    # ---- ⑩ 配置守卫
    cases.append(
        _case("duplicate_priority_rejected", "优先级表有并列取值时被拒",
              _raises(lambda: validate_config(
                  deep_merge(cfg, {"loop": {"priority": {k: 1.0 for k in cfg["loop"]["priority"]}}})
              )) == "ConfigError", "")
    )
    cases.append(
        _case("init_mix_must_sum_to_one", "init_mix 不为 1 时被拒",
              _raises(lambda: validate_config(
                  deep_merge(cfg, {"world": {"init_mix": {k: 0.1 for k in cfg["world"]["init_mix"]}}})
              )) == "ConfigError", "")
    )
    cases.append(
        _case("student_must_be_narrower", "学生不比老师窄时被拒",
              _raises(lambda: validate_config(
                  deep_merge(cfg, {"world": {"student_hidden": 999}})
              )) == "ConfigError", "")
    )
    cases.append(
        _case("unknown_mode_rejected", "未知诊断模式被拒",
              _raises(lambda: validate_config(
                  deep_merge(cfg, {"control": {"modes": ["failure", "crystal_ball"]}})
              )) == "ConfigError", "")
    )
    cases.append(
        _case("picking_unknown_mode_raises", "pick_target 遇到未知模式抛错",
              _raises(lambda: pick_target(
                  diagnose(result.loops[0].initial_result, world, cfg), mode="crystal_ball",
                  round_index=0, rng=Rng("x"),
              )) == "ValueError", "")
    )
    # ---- ⑪ 配置漂移守卫：改了声明却没同步别处，这两条会红
    declared = {str(l["id"]) for l in cfg["levels"]}
    ctrl = [str(x) for x in cfg["control"]["levels"]]
    cases.append(
        _case(
            "control_levels_exist",
            "对照组声明的层次都在 levels 里（改了 id 而没改对照表，对照表会静默变空）",
            bool(ctrl) and set(ctrl) <= declared,
            f"control={ctrl} 声明的 levels={sorted(declared)}",
        )
    )
    from .config import EXPECTATION_CLAIMS

    missing_claims = sorted(set(cfg["expectations"]) - set(EXPECTATION_CLAIMS))
    cases.append(
        _case(
            "every_expectation_has_a_claim",
            "每条期望都有人话声明（加了期望忘了写声明，报告里会出现无题的一行）",
            not missing_claims,
            f"缺声明的：{missing_claims}" if missing_claims else f"{len(cfg['expectations'])} 条齐全",
        )
    )
    wired_ok, wired_detail = _every_threshold_is_wired(cfg)
    cases.append(
        _case(
            "every_threshold_is_wired",
            "每条 acceptance 阈值都被某处代码真的读过"
            "（写进配置却没人读，等于一道没人守的门）",
            wired_ok,
            wired_detail,
        )
    )
    stale = _stale_config_keys(cfg)
    cases.append(
        _case(
            "no_stale_config_keys",
            "配置里没有 DEFAULTS 之外的键（`deep_merge` 对字典是**递归合并**，"
            "从 DEFAULTS 删掉的键会从已落盘的配置里活下来）",
            not stale,
            f"残留键：{stale}（跑一次 `dump-config`）" if stale else "无残留",
        )
    )
    # 消融的两条路必须从**同一份初始化**出发。`train_student` 的初始化种子
    # 默认由 `spec.id` 派生，而两条路的 id 不同（`hidden` / `hidden_projected`）——
    # 不显式传 `init_key` 的话，比的其实是两个不同的起点。
    # 判据是 `TrainTrace.init_digest`：一句话要能被断言，才不只是一句注释。
    ab = dict(result.diagnostics.get("ablation_init_digests") or {})
    if len(ab) >= 2:
        vals = sorted(set(ab.values()))
        cases.append(
            _case(
                "ablation_shares_one_init",
                "hidden 消融的两条路从同一份初始化出发（init_digest 逐位相等）",
                len(vals) == 1,
                f"{ {k: v[:12] for k, v in ab.items()} }",
            )
        )
    return cases


def _stale_config_keys(cfg: Mapping[str, Any]) -> list[str]:
    """`cfg` 里相对 `DEFAULTS` 多出来的键（递归）。

    这是一条**会红的**保险丝：`load_config` 把 `DEFAULTS` 深合并到落盘的配置上，
    而 `deep_merge` 对字典是递归合并 —— 于是「从 DEFAULTS 删掉一个键」
    对**已经落盘的配置**没有任何效果，那个键会一直活着并被读进 `cfg`。
    本轮就撞上了：`min_reduction_share` 与 `max_truth_gap_over_teacher`
    从 DEFAULTS 删掉之后仍在生效，直到 `dump-config` 重写才消失。
    """
    from .config import DEFAULTS

    out: list[str] = []

    def walk(a: Mapping[str, Any], b: Mapping[str, Any], prefix: str) -> None:
        for k in a:
            if k not in b:
                out.append(f"{prefix}{k}")
            elif isinstance(a[k], Mapping) and isinstance(b[k], Mapping):
                walk(a[k], b[k], f"{prefix}{k}.")

    walk(cfg, DEFAULTS, "")
    return sorted(out)


def _every_threshold_is_wired(cfg: Mapping[str, Any]) -> tuple[bool, str]:
    """扫全包的源码，确认每个 `acceptance.<k>` 的键名以**字符串字面量**出现过。

    排除 `config.py`（那里本来就是声明处）与**文档字符串**（设计意图就写在文档里，
    而意图不等于接线）。这是「一条从不触发的保险丝与没有保险丝无法区分」
    在配置层面的形态：`min_signal_ordering_margin` 曾经写在配置里、
    报告里也被引用，但没有任何代码读它 —— 不会报错，只是那道门不存在。
    """
    import ast
    from pathlib import Path

    keys = {str(k) for k in cfg["acceptance"]}
    here = Path(__file__).resolve().parent
    seen: set[str] = set()
    for path in sorted(here.glob("*.py")):
        if path.name == "config.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                d = ast.get_docstring(node, clean=False)
                if d is not None:
                    docs.add(d)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value not in docs:
                    seen.add(node.value)
    missing = sorted(keys - seen)
    return (
        not missing,
        f"没有任何代码读取：{missing}" if missing else f"{len(keys)} 条阈值都接线了",
    )


def _var(xs: Sequence[float]) -> float:
    m = math.fsum(xs) / len(xs)
    return math.fsum((x - m) ** 2 for x in xs) / len(xs)


def _grad_case(loss: str) -> tuple[bool, str]:
    """对 `compute_loss` 的某一项做有限差分。返回 (是否通过, 说明)。

    判据是 `acc / n == ∂total/∂θ` —— **这条约定必须与 `train.py` 的
    `acc.scale(1/m)` 一致**。早先 hidden 那条路少乘了一个 n，
    于是声明的 `weight_hidden` 静默变成 `weight_hidden / batch`；
    抓住它的就是这里（`kl_soft` 的 dhidden 恒为 0，W1 那条路只有本函数验得到）。
    """
    rng = Rng("grad-" + loss)
    d_in, d_hid, d_out, n = 5, 4, 3, 6
    model = MLP.init(d_in, d_hid, d_out, scale=0.8, rng=rng)
    signal = "hidden" if loss.startswith("kl_soft_rel") or loss.startswith("kl_soft_proj") else "logit"
    spec = DistillSpec(id="g", label="g", signal=signal, loss=loss,
                       temperature=2.0, weight_hidden=0.6 if loss != "kl_soft" else 0.0)
    proj = None
    if loss == "kl_soft_projected":
        from .distill import projection_matrix

        proj = projection_matrix(d_hid, d_hid + 1, rng=Rng("grad-proj"))
    xs = [[rng.normal(0, 1) for _ in range(d_in)] for _ in range(n)]
    sig = [
        TeacherSignal(
            example_id=f"e{i}", region="r", x=tuple(xs[i]), output=i % d_out,
            logits=tuple(rng.normal(0, 1) for _ in range(d_out)),
            hidden=tuple(rng.normal(0, 1) for _ in range(d_hid + 1)),
            teacher_correct=True, y=i % d_out,
        )
        for i in range(n)
    ]
    hs, zs = model.forward_batch(xs)
    out = compute_loss(spec, sig, hs, zs, proj=proj)
    acc = GradBuffers.like(model)
    acc.zero()
    for i in range(n):
        model.accumulate_into(xs[i], hs[i], out.dlogits[i], out.dhidden[i], acc)

    eps = 1e-6
    worst = 0.0
    for tensor, grad in ((model.W1, acc.W1), (model.W2, acc.W2)):
        for i in range(len(tensor)):
            for j in range(len(tensor[i])):
                old = tensor[i][j]
                tensor[i][j] = old + eps
                lp = compute_loss(spec, sig, *model.forward_batch(xs), proj=proj).total
                tensor[i][j] = old - eps
                lm = compute_loss(spec, sig, *model.forward_batch(xs), proj=proj).total
                tensor[i][j] = old
                num = (lp - lm) / (2 * eps)
                ana = grad[i][j] / n
                worst = max(worst, abs(num - ana) / max(1.0, abs(num) + abs(ana)))
    return worst < 1e-5, f"最大相对误差 {worst:.2e}"


def _hidden_grad_is_zero(loss: str) -> bool:
    """`loss` 声明里没有 hidden 信号时，`dhidden` 必须**恰好**是 0。"""
    rng = Rng("zerograd-" + loss)
    model = MLP.init(4, 3, 3, scale=0.8, rng=rng)
    spec = DistillSpec(id="z", label="z", signal="logit", loss=loss,
                       temperature=2.0, weight_hidden=0.0)
    xs = [[rng.normal(0, 1) for _ in range(4)] for _ in range(5)]
    sig = [
        TeacherSignal(example_id=f"e{i}", region="r", x=tuple(xs[i]), output=i % 3,
                      logits=tuple(rng.normal(0, 1) for _ in range(3)),
                      hidden=tuple(rng.normal(0, 1) for _ in range(4)),
                      teacher_correct=True, y=i % 3)
        for i in range(5)
    ]
    out = compute_loss(spec, sig, *model.forward_batch(xs))
    return all(abs(v) == 0.0 for row in out.dhidden for v in row)


def _fuse_case(cfg: Mapping[str, Any], knob: str) -> tuple[bool, str]:
    """**保险丝检查**：把一个超参从 0 改成非 0，参数必须真的变。

    一个接不上的超参不会报错、不会让 loss 变怪，只会**静默地不起作用** ——
    而报告里会写着「我们用了动量」。这条用例是唯一能发现它的东西。
    """
    rng = Rng("fuse-" + knob)
    d_in, d_hid, d_out = 4, 3, 3
    sig = [
        TeacherSignal(
            example_id=f"e{i}", region="r",
            x=tuple(rng.normal(0, 1) for _ in range(d_in)),
            output=i % d_out, logits=tuple([0.0] * d_out), hidden=tuple(),
            teacher_correct=True, y=i % d_out,
        )
        for i in range(24)
    ]
    spec = DistillSpec(id="f", label="f", signal="output", loss="ce_hard",
                       temperature=1.0, weight_hidden=0.0)

    def run(value: float) -> str:
        kw = dict(steps=40, lr=0.2, batch=8, grad_clip=5.0, init_scale=0.7,
                  warmup=0, momentum=0.0, weight_decay=0.0)
        kw[knob] = value
        m, _ = train_student(spec=spec, signals=sig, budget=TrainBudget(**kw),
                             rng=Rng("fuse"), round_index=0, d_in=d_in, d_hid=d_hid,
                             d_out=d_out)
        return m.digest()

    a, b = run(0.0), run(0.9 if knob == "momentum" else 0.01)
    return a != b, f"{knob}: {a[:10]} vs {b[:10]}"


def _determinism_case(cfg: Mapping[str, Any]) -> tuple[bool, str]:
    rng = Rng("det")
    d_in, d_hid, d_out = 4, 3, 3
    sig = [
        TeacherSignal(
            example_id=f"e{i}", region="r",
            x=tuple(rng.normal(0, 1) for _ in range(d_in)),
            output=i % d_out, logits=tuple([0.0] * d_out), hidden=tuple(),
            teacher_correct=True, y=i % d_out,
        )
        for i in range(24)
    ]
    spec = DistillSpec(id="d", label="d", signal="output", loss="ce_hard",
                       temperature=1.0, weight_hidden=0.0)
    budget = TrainBudget(steps=30, lr=0.2, batch=8, grad_clip=5.0, init_scale=0.7,
                         warmup=0, momentum=0.9, weight_decay=0.0)
    digests = [
        train_student(spec=spec, signals=sig, budget=budget, rng=Rng("det"),
                      round_index=3, d_in=d_in, d_hid=d_hid, d_out=d_out)[0].digest()
        for _ in range(2)
    ]
    return digests[0] == digests[1], digests[0][:12]
