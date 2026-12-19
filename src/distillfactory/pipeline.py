"""**一次 `run` 的全部编排。** 它只做三件事：造世界、跑矩阵、把结论收成一个对象。

## 矩阵（为什么是这两张表）

```
主表   3 个层次 × failure 模式      → 「信号越丰富，Gap 收得越多」
对照表 3 种模式 × logit 层          → 「按失败补题 vs 轮询 vs 随机」
```

不是 3×3 全跑。理由有两条，第二条更重要：

1. **算力**：全跑是 9 条闭环，`hidden` 层因为关系式损失是 O(batch²)，单条就要 26 秒。
2. **全跑会掩盖设计**：主表问的是「层次」，对照表问的是「策略」。
   把两个维度乘在一起，读者要自己在 9 行里找那两条对比 —— 而这两条对比
   各自只需要一个变量在动。

## 三条下界只算一次

`matched_floor` / `oracle_floor` 只与 `(spec, 数据量)` 有关，与 `mode` 无关。
三种模式各算一遍不只是浪费时间：**它会把「其实依赖了 mode」这个 bug 藏起来**
（三次算出来一样，就没人会去问它该不该一样）。这里算一次、把同一个对象
传给三条闭环，并在验收里断言它们拿到的是同一个 Gap。
"""

from __future__ import annotations

import math
import time
from typing import Any, Mapping

from .config import protocol_digest, version_digest
from .distill import compile_spec, projection_matrix
from .loop import budget_of, matched_floor, oracle_floor, run_loop
from .metrics import measure_gap, per_region_accuracy, teacher_probe_prep, weighted_gap
from .rng import Rng, digest_of
from .schema import (
    BenchmarkResult,
    LoopResult,
    MarginalRow,
    MethodRow,
    PipelineResult,
    StudentResult,
)
from .train import train_student
from .world import (
    build_teacher,
    build_world,
    generate_examples,
    region_indices,
    signals_of,
    world_check,
)

__all__ = [
    "run_pipeline",
    "marginal_value_table",
    "MAIN_LEVELS",
    "MARGINAL_LEVEL",
    "OUT_FILES",
    "build_products",
    "write_products",
    "read_products",
    "dump_default_config",
    "hidden_ablation",
]

#: 主表跑哪几个层次（全部三个）。
MAIN_LEVELS: tuple[str, ...] = ("output", "logit", "hidden")
#: 边际价值表跑在哪一层。取中间那层：`output` 层噪声太大（见 `weak_signal` 门槛），
#: `hidden` 层一次拟合最贵，而「补哪个 region 最值」这个问题在 `logit` 上已经能看清。
MARGINAL_LEVEL = "logit"


def _fit(
    *,
    cfg: Mapping[str, Any],
    world: Any,
    teacher: Any,
    spec: Any,
    signals: Any,
    proj: Any,
    round_index: int,
    init_key: str | None = None,
    teacher_prep: Any = None,
) -> tuple[StudentResult, Any]:
    """从同一份初始化训练一个学生并量 Gap。`pipeline` 里所有学生都走这一个函数。

    返回 `(StudentResult, TrainTrace)` —— 轨迹带出来是为了 `init_digest`：
    「两条待比的损失从同一份初始化出发」这句话必须能被断言，不能只是注释。

    `init_key` 只有消融会用：两条待比的损失必须从**同一份初始化**出发，
    否则比的是两个起点，不是两种损失（见 `train_student` 的文档）。
    """
    model, trace = train_student(
        spec=spec,
        signals=signals,
        budget=budget_of(cfg),
        # 外层 rng 也按 `init_key` 派生：它是 `train_student` 里 `init_rng` 的上游，
        # 只改 `train_student` 不改这里，两条消融路照样会拿到不同的初始化。
        rng=Rng(digest_of({"kind": "student", "seed": cfg["seed"],
                           "spec": init_key or spec.id})),
        round_index=round_index,
        proj=proj,
        d_in=world.dim,
        d_hid=int(cfg["world"]["student_hidden"]),
        d_out=world.n_classes,
        init_key=init_key,
    )
    return (
        measure_gap(
            spec_id=spec.id, round_index=round_index, teacher=teacher, student=model,
            world=world, probe=world.probe, proj=proj, teacher_prep=teacher_prep,
        ),
        trace,
    )


def marginal_value_table(
    *,
    cfg: Mapping[str, Any],
    world: Any,
    teacher: Any,
    spec: Any,
    proj: Any,
    teacher_prep: Any = None,
    base_signals: Any = None,
) -> tuple[MarginalRow, ...]:
    """**每个 region 的边际价值**：从同一份初始课程出发，只补 `n_new` 道某族的题。

    这是「诊断该不该被信任」的独立判据。诊断回答「学生哪里错得多」，
    闭环要的是「补哪里最值钱」—— 两个量，实测里它们不一致（见 `MarginalRow`）。
    """
    ridx = region_indices(world)
    base = (
        list(base_signals) if base_signals is not None
        else signals_of(teacher, world, world.examples)
    )
    r0, _ = _fit(cfg=cfg, world=world, teacher=teacher, spec=spec,
                 signals=base, proj=proj, round_index=-10, teacher_prep=teacher_prep)
    acc0 = per_region_accuracy(r0, world)
    n_new = int(cfg["loop"]["n_new"])

    rows: list[MarginalRow] = []
    for r in world.regions:
        extra = generate_examples(
            region=r, region_index=ridx[r.id], n_regions=len(world.regions), n=n_new,
            prototypes=world.protos(r.id),
            rng=Rng(digest_of({"kind": "marginal", "seed": cfg["seed"], "region": r.id})),
            id_prefix=f"marginal:{r.id}#",
            indicator_scale=float(cfg["world"]["indicator_scale"]),
        )
        r1, _ = _fit(cfg=cfg, world=world, teacher=teacher, spec=spec,
                     signals=base + signals_of(teacher, world, extra), proj=proj,
                     round_index=-11, teacher_prep=teacher_prep)
        acc1 = per_region_accuracy(r1, world)
        others = [x.id for x in world.regions if x.id != r.id]
        d_other = (
            math.fsum(acc1[k]["student_acc"] - acc0[k]["student_acc"] for k in others)
            / len(others)
        )
        own = acc1[r.id]["student_acc"] - acc0[r.id]["student_acc"]
        rows.append(
            MarginalRow(
                region=r.id,
                label=r.label,
                gap_delta=r0.gap.acc_gap - r1.gap.acc_gap,
                own_acc_delta=own,
                other_acc_delta=d_other,
                n_added=n_new,
                note=(
                    f"初始课程里占 {float(cfg['world']['init_mix'][r.id]):.0%}；"
                    f"补完之后自己 {own:+.4f}、其它族平均 {d_other:+.4f}"
                ),
            )
        )
    return tuple(rows)


def _method_row(res: LoopResult, spec: Any, world: Any, prio: Mapping[str, float]) -> MethodRow:
    return MethodRow(
        spec_id=spec.id,
        label=spec.label,
        signal=spec.signal,
        loss=spec.loss,
        mode=res.mode,
        n_rounds=len(res.rounds),
        gap_initial=res.gap_initial.acc_gap,
        gap_final=res.gap_final.acc_gap,
        gap_floor=res.gap_floor.acc_gap,
        reduction=res.reduction,
        reduction_share=res.reduction_share,
        kl_gap_final=res.gap_final.kl_gap,
        hid_gap_final=res.gap_final.hid_gap,
        student_vs_truth=res.gap_final.student_vs_truth,
        teacher_vs_truth=res.gap_final.teacher_vs_truth,
        n_attributable=res.n_attributable,
        teacher_frozen=res.teacher_frozen,
        n_dataset_final=res.n_dataset_final,
    )


def run_pipeline(
    cfg: Mapping[str, Any],
    *,
    verbose: bool = False,
    world: Any = None,
    teacher: Any = None,
    traces: Mapping[str, Any] | None = None,
    proj: Any = None,
) -> PipelineResult:
    """端到端跑一遍。**所有结论都在这里产生，`report.py` 只负责排版。**

    `world` / `teacher` 可以由外部传进来复用 —— 它们只依赖 `(seed, shape)`，
    造两次不但浪费时间，还会**掩盖「有人偷偷改了世界」这类 bug**
    （两次造出来一样，就没人会去问它该不该一样）。

    `proj` 同理：`build_products` 还要用它跑消融，与其各造一份（同种子同结果
    但没人能保证不会分叉），不如造一次传进来。
    """
    t0 = time.time()

    def log(msg: str) -> None:
        if verbose:
            print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)

    if world is None:
        world = build_world(cfg)
    log(f"world {world.digest} | {len(world.examples)} 条初始课程 / {len(world.probe)} 条探针")

    if teacher is None:
        teacher, traces = build_teacher(world, cfg)
    elif traces is None:
        raise ValueError("传了 teacher 就必须同时传 traces —— 老师训练轨迹只由 build_teacher 产出，"
                         "重跑一遍会得到同一份结果，但那说明它其实与 teacher 无关")
    log(f"teacher {teacher.digest()}")
    check = world_check(world, teacher, cfg)

    specs = {l["id"]: compile_spec(l) for l in cfg["levels"]}
    if proj is None:
        proj = projection_matrix(
            int(cfg["world"]["student_hidden"]),
            int(cfg["world"]["teacher_hidden"]),
            rng=Rng(digest_of({"kind": "proj", "seed": cfg["seed"]})),
        )
    prio = {k: float(v) for k, v in cfg["loop"]["priority"].items()}
    n_final = int(cfg["world"]["n_init"]) + int(cfg["loop"]["rounds"]) * int(cfg["loop"]["n_new"])

    # 老师冻结、探针固定 ⇒ 老师侧前向 / 单位化 / CKA Gram 全流程只算一次。
    teacher_prep = teacher_probe_prep(teacher, world.probe)

    # ---- 第 0 轮的拟合只依赖 `(seed, spec, 初始课程)`，与 `mode` 无关。
    #      主表与对照表共用同一份结果，否则同一份训练会被重复跑 3 次 ——
    #      这不仅是浪费：三次跑出来**必须**一样，不一样就说明初始拟合偷偷读了 mode。
    base_signals = signals_of(teacher, world, world.examples)
    initial_cache: dict[tuple[str, bool], StudentResult] = {}

    def initial_of(spec: Any, use_proj: bool) -> StudentResult:
        key = (spec.id, use_proj)
        cached = initial_cache.get(key)
        if cached is None:
            cached, _ = _fit(
                cfg=cfg, world=world, teacher=teacher, spec=spec,
                signals=base_signals, proj=proj if use_proj else None, round_index=0,
                teacher_prep=teacher_prep,
            )
            initial_cache[key] = cached
        return cached

    # ---- 下界：每个层次只算一次，三种模式共享同一个对象
    floors: dict[str, Any] = {}
    floor_results: dict[str, StudentResult] = {}
    for sid in specs:
        mf = matched_floor(cfg=cfg, world=world, teacher=teacher, spec=specs[sid],
                           n=n_final, proj=proj, teacher_prep=teacher_prep)
        of = oracle_floor(cfg=cfg, world=world, teacher=teacher, spec=specs[sid], proj=proj,
                          teacher_prep=teacher_prep)
        floor_results[sid] = mf
        floors[sid] = {
            "matched": mf.gap.to_dict(),
            "oracle": of.gap.to_dict(),
            "matched_weighted": weighted_gap(mf, world, prio),
            "oracle_weighted": weighted_gap(of, world, prio),
            "n": n_final,
        }
        log(f"floor[{sid}] matched={mf.gap.acc_gap:.4f} oracle={of.gap.acc_gap:.4f}")

    # ---- 主表：三层 × failure
    loops: list[LoopResult] = []
    for sid in MAIN_LEVELS:
        spec = specs[sid]
        use_proj = spec.loss in ("kl_soft_relational", "kl_soft_projected")
        res = run_loop(
            cfg=cfg, world=world, teacher=teacher, spec=spec, mode="failure",
            proj=proj if use_proj else None,
            tag="active", floor=floor_results[sid],
            initial_result=initial_of(spec, use_proj), teacher_prep=teacher_prep,
            base_signals=base_signals,
        )
        loops.append(res)
        log(f"main {sid}/failure gap {res.gap_initial.acc_gap:.4f} -> {res.gap_final.acc_gap:.4f} "
            f"share={res.reduction_share:.3f} attrib={res.n_attributable}/{len(res.rounds)}")

    # ---- 对照表：层次 × 模式。`failure` 复用主表那一条，**必须是同一个对象**
    #      （否则「同一格在两个表里是两个东西」，这是本项目踩过的坑之一）。
    for level in cfg["control"]["levels"]:
        for mode in cfg["control"]["modes"]:
            if mode == "failure":
                continue
            spec = specs[str(level)]
            res = run_loop(cfg=cfg, world=world, teacher=teacher, spec=spec, mode=mode,
                           proj=None, tag="static", floor=floor_results[spec.id],
                           initial_result=initial_of(spec, False),
                           teacher_prep=teacher_prep, base_signals=base_signals)
            loops.append(res)
            log(f"ctrl {spec.id}/{mode} gap {res.gap_initial.acc_gap:.4f} -> "
                f"{res.gap_final.acc_gap:.4f} share={res.reduction_share:.3f}")

    marginal = marginal_value_table(cfg=cfg, world=world, teacher=teacher,
                                    spec=specs[MARGINAL_LEVEL], proj=None,
                                    teacher_prep=teacher_prep,
                                    base_signals=base_signals)
    log("marginal: " + " ".join(f"{m.region}={m.gap_delta:+.4f}" for m in marginal))

    rows = tuple(_method_row(r, specs[r.spec_id], world, prio) for r in loops)
    main_rows = [r for r in rows if r.spec_id in MAIN_LEVELS and r.mode == "failure"]
    best = max(main_rows, key=lambda r: (r.reduction, -r.gap_final))
    worst = min(main_rows, key=lambda r: (r.reduction, -r.gap_final))

    diagnostics = {
        "teacher_traces": {k: v.to_dict() for k, v in sorted(traces.items())},
        "n_initial": len(world.examples),
        "n_probe": len(world.probe),
        "n_final": n_final,
        "regions": [r.to_dict() for r in world.regions],
        "init_mix": {r.id: int(round(float(cfg["world"]["init_mix"][r.id]) * len(world.examples)))
                     for r in world.regions},
        "priority": dict(prio),
        "weighted": {
            f"{res.spec_id}/{res.mode}": {
                "initial": weighted_gap(res.initial_result, world, prio),
                "final": weighted_gap(res.final_result, world, prio),
            }
            for res in loops
        },
        "per_region_final": {
            f"{res.spec_id}/{res.mode}": {
                k: round(v["student_acc"], 6)
                for k, v in per_region_accuracy(res.final_result, world).items()
            }
            for res in loops
        },
    }

    return PipelineResult(
        world_check=check,
        teacher=teacher.to_dict(),
        floors=floors,
        loops=tuple(loops),
        benchmark=BenchmarkResult(rows=rows, best=f"{best.spec_id}/{best.mode}",
                                  worst=f"{worst.spec_id}/{worst.mode}", ceiling=floors),
        marginal=marginal,
        diagnostics=diagnostics,
        protocol_digest=protocol_digest(cfg),
        version_digest=version_digest(cfg),
    )


# ------------------------------------------------------------------ 消融


def hidden_ablation(
    *,
    cfg: Mapping[str, Any],
    world: Any,
    teacher: Any,
    proj: Any,
    teacher_prep: Any = None,
) -> dict[str, Any]:
    """`hidden` 层的两条路：**关系式匹配** vs **固定随机投影**。

    只在**初始课程**上各拟合一次就够（各 1.2 秒）。理由：这个消融问的是
    「两条对齐隐藏层的方式哪条更好」，而它发生在**每一次拟合里** ——
    把它挂到整条闭环上（26 秒 × 2）只会让结论被课程的变化搅浑。
    """
    raw_rel = dict(next(l for l in cfg["levels"] if l["loss"] == "kl_soft_relational"))
    raw_proj = {**raw_rel, "id": "hidden_projected", "loss": "kl_soft_projected",
                "label": "Hidden 蒸馏（随机投影消融）"}
    base = signals_of(teacher, world, world.examples)
    if teacher_prep is None:
        teacher_prep = teacher_probe_prep(teacher, world.probe)
    out: dict[str, Any] = {}
    for tag, raw in (("hidden_relational", raw_rel), ("hidden_projected", raw_proj)):
        spec = compile_spec(raw)
        r, trace = _fit(cfg=cfg, world=world, teacher=teacher, spec=spec, signals=base,
                        proj=proj, round_index=-20, init_key="hidden_ablation",
                        teacher_prep=teacher_prep)
        out[tag] = {
            "spec_id": spec.id,
            "loss": spec.loss,
            "init_digest": trace.init_digest,
            "acc_gap": r.gap.acc_gap,
            "kl_gap": r.gap.kl_gap,
            "hid_gap": r.gap.hid_gap,
            "student_acc": r.gap.student_acc,
        }
    return out


# ------------------------------------------------------------------ 产物


#: 产物清单。**顺序即 `out/` 里的呈现顺序**（`write_outputs` 会再排一次序）。
OUT_FILES: tuple[str, ...] = (
    "world.json",
    "world_check.json",
    "teacher.json",
    "floors.json",
    "loops.json",
    "ablations.json",
    "methods.json",
    "methods.csv",
    "marginal.json",
    "marginal.csv",
    "rounds.csv",
    "diagnosis.csv",
    "probe.csv",
    "benchmark.json",
    "diagnostics.json",
    "expectations.json",
    "acceptance.json",
    "lineage.json",
    "lineage.dot",
    "report.md",
    "report.html",
    "version.json",
)


def _csv_rounds(loops: Sequence[LoopResult]) -> str:
    from .emit import csv_text

    head = ["spec", "mode", "round", "target", "difficulty", "n_added", "n_dataset",
            "gap_before", "gap_after", "gap_reduction", "delta_target_acc",
            "delta_other_acc", "attributable"]
    rows = []
    for lp in loops:
        for rd in lp.rounds:
            rows.append([
                lp.spec_id, lp.mode, rd.index, rd.target, rd.difficulty, rd.n_added,
                rd.n_dataset, rd.gap_before.acc_gap, rd.gap_after.acc_gap,
                rd.gap_reduction, rd.delta_target_acc, rd.delta_other_acc, rd.attributable,
            ])
    return csv_text(head, rows)


def _csv_diagnosis(loops: Sequence[LoopResult]) -> str:
    from .emit import csv_text

    head = ["spec", "mode", "round", "rank", "region", "n_probe", "n_reject", "n_weak",
            "priority", "score", "student_acc", "teacher_acc", "chosen"]
    rows = []
    for lp in loops:
        for rd in lp.rounds:
            for rank, d in enumerate(rd.diagnosis):
                rows.append([
                    lp.spec_id, lp.mode, rd.index, rank, d.region, d.n_probe, d.n_reject,
                    d.n_weak, d.priority, d.score, d.note.split(" ")[1] if d.note else None,
                    None, d.region == rd.target,
                ])
    return csv_text(head, rows)


def _csv_probe(loops: Sequence[LoopResult]) -> str:
    from .emit import csv_text

    head = ["spec", "mode", "example_id", "region", "y", "teacher_correct",
            "student_correct", "kl", "hidden_distance"]
    rows = []
    for lp in loops:
        for p in lp.final_result.probe:
            rows.append([lp.spec_id, lp.mode, p.example_id, p.region, p.y,
                         p.teacher_correct, p.student_correct,
                         p.teacher_kl_student, p.hidden_distance])
    return csv_text(head, rows)


def _csv_methods(rows: Sequence[Any]) -> str:
    from .emit import csv_text

    head = ["spec", "label", "signal", "loss", "mode", "n_rounds", "gap_initial",
            "gap_final", "gap_floor", "reduction", "reduction_share", "kl_gap_final",
            "hid_gap_final", "student_vs_truth", "teacher_vs_truth", "n_attributable",
            "teacher_frozen", "n_dataset_final"]
    return csv_text(head, [[getattr(r, k) for k in (
        "spec_id", "label", "signal", "loss", "mode", "n_rounds", "gap_initial",
        "gap_final", "gap_floor", "reduction", "reduction_share", "kl_gap_final",
        "hid_gap_final", "student_vs_truth", "teacher_vs_truth", "n_attributable",
        "teacher_frozen", "n_dataset_final")] for r in rows])


def _csv_marginal(marginal: Sequence[Any]) -> str:
    from .emit import csv_text

    head = ["region", "label", "gap_delta", "own_acc_delta", "other_acc_delta",
            "n_added", "note"]
    return csv_text(head, [[m.region, m.label, m.gap_delta, m.own_acc_delta,
                            m.other_acc_delta, m.n_added, m.note] for m in marginal])


def build_products(
    cfg: Mapping[str, Any], *, verbose: bool = False
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """跑一遍并组装全部产物。返回 `(products, result, live)`。

    `live` 里是 `acceptance` 需要但产物里装不下的活对象（世界、老师、投影）。
    """
    from datetime import datetime, timezone

    from .acceptance import run_acceptance
    from .benchmark import ceiling_table, mode_table, signal_table, summary_of
    from .emit import csv_text, dump_json
    from .expectations import evaluate_expectations, summarize
    from .lineage import build_lineage, check_lineage, to_dot
    from .report import render_markdown
    from .visualize import render_html

    world = build_world(cfg)
    teacher, traces = build_teacher(world, cfg)
    # 投影只造一次：`run_pipeline` 与 hidden 消融共用同一个对象。
    proj = projection_matrix(
        int(cfg["world"]["student_hidden"]), int(cfg["world"]["teacher_hidden"]),
        rng=Rng(digest_of({"kind": "proj", "seed": cfg["seed"]})),
    )
    result = run_pipeline(cfg, verbose=verbose, world=world, teacher=teacher,
                          traces=traces, proj=proj)
    ablations = hidden_ablation(cfg=cfg, world=world, teacher=teacher, proj=proj)
    # 把消融的**初始化指纹**挂进诊断：`acceptance.ablation_shares_one_init`
    # 要断言两条路真的从同一份初始化出发（见 `train_student` 的 `init_key`）。
    result.diagnostics["ablation_init_digests"] = {
        str(k): str(v.get("init_digest", "")) for k, v in ablations.items()
    }

    exp = summarize(
        evaluate_expectations(result, cfg["expectations"], ablations, cfg["acceptance"])
    )
    products: dict[str, Any] = {}
    products["expectations.json"] = {k: v for k, v in exp.items() if k != "items"}
    products["expectations.json"]["items"] = exp["items"]

    # 血缘图只构造一次：验收要检查它，产物里也要写它。
    lin = build_lineage(cfg, result)
    acc = run_acceptance(cfg, result, world=world, teacher=teacher,
                         products=OUT_FILES_PROBE, lineage=lin)
    products["acceptance.json"] = acc

    products["world.json"] = {
        "digest": world.digest,
        "dim": world.dim,
        "dim_informative": int(cfg["world"]["dim"]),
        "n_classes": world.n_classes,
        "indicator_scale": float(cfg["world"]["indicator_scale"]),
        "prototype_gap": float(cfg["world"]["prototype_gap"]),
        "n_regions": len(world.regions),
        "n_examples": len(world.examples),
        "n_probe": len(world.probe),
        "regions": [r.to_dict() for r in world.regions],
        "init_mix": result.diagnostics["init_mix"],
        "prototype_groups": sorted({str(r.id) for r in world.regions}),
    }
    products["world_check.json"] = result.world_check
    products["teacher.json"] = {
        "digest": result.teacher["digest"],
        "kind": result.teacher["kind"],
        "n_experts": result.teacher["n_experts"],
        "experts": result.teacher["experts"],
        "per_region_probe_acc": {
            k: v["teacher_acc"] for k, v in result.world_check["per_region"].items()
        },
        "traces": result.diagnostics["teacher_traces"],
    }
    products["floors.json"] = result.floors
    products["loops.json"] = [lp.to_dict() for lp in result.loops]
    products["ablations.json"] = ablations
    products["methods.json"] = [r.to_dict() for r in result.benchmark.rows]
    products["methods.csv"] = _csv_methods(result.benchmark.rows)
    products["marginal.json"] = [m.to_dict() for m in result.marginal]
    products["marginal.csv"] = _csv_marginal(result.marginal)
    products["rounds.csv"] = _csv_rounds(result.loops)
    products["diagnosis.csv"] = _csv_diagnosis(result.loops)
    products["probe.csv"] = _csv_probe(result.loops)
    products["benchmark.json"] = {
        "rows": [r.to_dict() for r in result.benchmark.rows],
        "best": result.benchmark.best,
        "worst": result.benchmark.worst,
        "signal_table": signal_table([r.to_dict() for r in result.benchmark.rows]),
        "mode_table": mode_table([r.to_dict() for r in result.benchmark.rows],
                                 list(cfg["control"]["levels"])),
        "ceiling_table": ceiling_table(result.floors),
        "summary": summary_of([r.to_dict() for r in result.benchmark.rows]),
    }
    products["diagnostics.json"] = result.diagnostics
    products["lineage.json"] = lin
    products["lineage.dot"] = to_dot(lin)

    products["version.json"] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": result.protocol_digest,
        "version": result.version_digest,
        "seed": int(cfg["seed"]),
        "world_digest": world.digest,
        "teacher_digest": result.teacher["digest"],
        "n_loops": len(result.loops),
        "n_rounds": int(cfg["loop"]["rounds"]),
        "n_levels": len(cfg["levels"]),
        "n_regions": len(world.regions),
        "n_examples": len(world.examples),
        "n_probe": len(world.probe),
        "n_gates": acc["n_gates"],
        "n_cases": acc["n_cases"],
        "n_failed": acc["n_failed"],
        "n_expectations": exp["n"],
        "n_overturned": exp["n_overturned"],
        "lineage_ok": check_lineage(lin),
    }
    # 报告放最后渲染：它读的是**全部**产物，包括 version.json 与 lineage.json
    products["report.md"] = render_markdown(products)
    products["report.html"] = render_html(products)
    live = {"world": world, "teacher": teacher, "result": result, "proj": proj,
            "ablations": ablations}
    return products, result, live


#: `acceptance` 在写盘前需要知道「产物清单」，用一个哨兵代替真实字典。
OUT_FILES_PROBE: dict[str, str] = {k: "" for k in OUT_FILES}


def write_products(out_dir: Any, products: Mapping[str, Any]) -> list[str]:
    from .emit import write_outputs

    return write_outputs(out_dir, products)


def read_products(
    out_dir: Any, names: Sequence[str] | None = None
) -> dict[str, Any]:
    """从 `out/` 重建。**只读，绝不重跑流水线。**

    `names` 只给读命令用：`summary` 不需要解析 1MB 的 `probe.csv` 或
    `report.html`。为 `None` 时读全部 `OUT_FILES`（`visualize` 与完整加载）。
    传入的名字按 `OUT_FILES` 的顺序取，未知名字忽略。
    """
    import json
    from pathlib import Path

    wanted = OUT_FILES if names is None else tuple(n for n in OUT_FILES if n in set(names))
    root = Path(out_dir)
    out: dict[str, Any] = {}
    for name in wanted:
        p = root / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        out[name] = json.loads(text) if name.endswith(".json") else text
    if not out:
        raise FileNotFoundError(
            f"{root} 里没有任何产物 —— 先跑 `python main.py run`"
        )
    return out


def dump_default_config(path: Any) -> str:
    """把代码里的 `DEFAULTS` 落盘成 `configs/default.json`。

    单独成一条命令是刻意的：`levels` / `regions` 是**列表**，深合并时整体替换。
    改了 `DEFAULTS` 忘了落盘，跑出来的仍是磁盘上的旧列表，而且**不报任何错**。
    """
    import os
    from pathlib import Path

    from .config import DEFAULTS
    from .emit import dump_json

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dump_json(DEFAULTS), encoding="utf-8", newline="\n")
    return str(p).replace("\\", "/") if os.name == "nt" else str(p)
