"""命令行。**读命令不写盘**，写命令只有 `run` / `visualize` / `dump-config`。

这不是洁癖：`out/` 里那份结果可能对应另一份配置，用户看一眼报告就会拿它下结论。
如果「看一眼」会顺手改写产物，结论与配置的对应关系就断了。所以：

- 读命令**从产物重建**（`pipeline.read_products`），绝不重跑流水线；
- `acceptance` / `expectations` / `check` 这三条**重跑**（它们与产物里的数字无关，
  只与配置、源码、代码行为有关）—— 但**仍然不落盘**。

`dump-config` 单独成一条命令，是为了让「改了 `DEFAULTS` 却忘了落盘」这个坑
有一个显式的动作可以对应。`configs/default.json` 是**深合并的覆盖层**，
而 `levels` / `regions` 是列表、深合并时整体替换 —— 忘了落盘，跑出来的仍是旧配置，
而且不会报任何错。
"""

from __future__ import annotations

import argparse
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import load_config
from .emit import dump_json
from .lineage import check_lineage
from .pipeline import (
    build_products,
    dump_default_config,
    read_products,
    run_pipeline,
    write_products,
)
from .visualize import render_html

__all__ = ["main", "build_parser", "READ_ONLY", "WRITE"]

ROOT = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_CONFIG = os.path.join("configs", "default.json")

READ_ONLY = (
    "summary",
    "methods",
    "rounds",
    "regions",
    "marginal",
    "levels",
    "world",
    "teacher",
    "expectations",
    "acceptance",
    "check",
    "lineage",
)
WRITE = ("run", "visualize", "dump-config")

_REAL_STDOUT = sys.stdout


def _emit_json(payload: Any) -> None:
    _REAL_STDOUT.write(dump_json(payload))
    _REAL_STDOUT.flush()


class _quiet_prose:
    """把命令里的 `print` 吞掉。**`--json` 时 stdout 上只许有一段 JSON。**

    没有这个上下文，`print` 会与 JSON 混在 stdout 上，于是 `| jq` 直接失败。
    上一轮踩过：先打印说明再追加 JSON，管道读到的不是合法 JSON。
    """

    def __enter__(self) -> "_quiet_prose":
        import io

        self._saved = sys.stdout
        sys.stdout = io.StringIO()
        return self

    def __exit__(self, *exc: Any) -> bool:
        sys.stdout = self._saved
        return False


def _w(s: Any) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def _pad(s: Any, width: int, *, right: bool = False) -> str:
    gap = " " * max(0, width - _w(s))
    return (gap + str(s)) if right else (str(s) + gap)


def _row(cells: Sequence[tuple[str, int]], *, right: Sequence[int] = ()) -> str:
    return "  " + " ".join(
        _pad(v, w, right=i in right) for i, (v, w) in enumerate(cells)
    ).rstrip()


def _header(cells: Sequence[tuple[str, int]], *, right: Sequence[int] = ()) -> str:
    line = _row(cells, right=right)
    return line + "\n  " + "-" * (len(line) - 2)


def _out_dir(args: argparse.Namespace) -> Path:
    p = Path(args.out)
    return p if p.is_absolute() else ROOT / p


def _cfg_path(args: argparse.Namespace) -> Path:
    """`--config` 的锚定 —— **与 `_out_dir` 同一个约定**。

    ## 为什么必须有这个函数

    `DEFAULT_CONFIG` 是 cwd 相对的 `"configs/default.json"`，而 `--out` 走 `_out_dir`
    被锚定到 `ROOT` —— 同一个 CLI 上两个路径参数用了**两套语义**。

    从项目目录里跑时两者等价，所以这个缺陷**长期隐形**（所有文档写的都是
    `cd <project> && python main.py run`）。一旦从别处调用（例如跨项目的批量核对
    `python L5-xxx/main.py check`），`configs/default.json` 就指向了 cwd 下的一个
    不存在的文件 —— 而本项目的 `load_config` 是**严格**的（`_need(p.exists(), ...)`），
    于是直接崩。

    > 相邻项目（`L5-modeloptimizationfactory` 等）的 `load_config` 是**宽松**的
    > （文件不存在就静默回退 `DEFAULTS`）。**那个更糟**：它不崩，只是悄悄换了一套
    > 配置、再花二十几秒内存重跑一遍。**崩溃会告诉你哪里错了，静默回退不会。**

    ## 语义

    相对路径一律相对**项目根**（`ROOT`），不是相对 cwd —— 与 `_out_dir` 一致，
    也与 `pytest` 的 rootdir / `cargo` / `npm --prefix` 一致。绝对路径原样使用。
    """
    p = Path(args.config)
    return p if p.is_absolute() else ROOT / p


def _load(
    args: argparse.Namespace, names: Sequence[str] | None = None
) -> dict[str, Any]:
    return read_products(_out_dir(args), names)


# ------------------------------------------------------------------ 写命令


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(str(_cfg_path(args)))
    products, _result, _live = build_products(cfg, verbose=not args.json)
    written = write_products(_out_dir(args), products)
    acc = products["acceptance.json"]
    exp = products["expectations.json"]
    ver = products["version.json"]
    if args.json:
        _emit_json({"written": written, "n": len(written), "n_failed": acc["n_failed"]})
        return 0 if acc["n_failed"] == 0 else 1
    print(f"产物目录 {_out_dir(args)}")
    print(f"  写下 {len(written)} 个文件")
    print(f"  门槛 {acc['n_gates']} 条、对抗用例 {acc['n_cases']} 条，失败 {acc['n_failed']} 条")
    print(f"  {exp['n']} 条期望：{exp['n_holds']} 条成立、{exp['n_overturned']} 条被推翻")
    print(f"  协议 {ver['protocol']} ｜ 版本 {ver['version']}")
    return 0 if acc["n_failed"] == 0 else 1


def cmd_visualize(args: argparse.Namespace) -> int:
    products = _load(args)
    html = render_html(products)
    p = _out_dir(args) / "report.html"
    p.write_text(html, encoding="utf-8", newline="\n")
    if args.json:
        _emit_json({"path": str(p), "bytes": len(html.encode("utf-8"))})
        return 0
    print(f"已重渲染 {p}（{len(html.encode('utf-8'))} 字节，零外部资源）")
    return 0


def cmd_dump_config(args: argparse.Namespace) -> int:
    path = dump_default_config(_cfg_path(args))
    if args.json:
        _emit_json({"path": path})
        return 0
    print(f"已从代码里的 DEFAULTS 落盘到 {path}")
    print("注意：`levels` / `regions` 是列表，深合并时**整体替换** —— 改了 DEFAULTS 必须重跑这条命令")
    return 0


# ------------------------------------------------------------------ 读命令


def _methods_table(rows: Sequence[Mapping[str, Any]]) -> str:
    cols = (("spec", 8), ("mode", 12), ("init", 8), ("final", 8), ("floor", 8),
            ("reduction", 10), ("share", 8), ("attrib", 8), ("frozen", 7),
            ("KL", 8), ("1−CKA", 8))
    out = [_header(cols, right=tuple(range(2, len(cols))))]
    for r in rows:
        out.append(
            _row(
                [
                    (r["spec_id"], 8), (r["mode"], 12),
                    (f"{float(r['gap_initial']):.4f}", 8),
                    (f"{float(r['gap_final']):.4f}", 8),
                    (f"{float(r['gap_floor']):.4f}", 8),
                    (f"{float(r['reduction']):+.4f}", 10),
                    (f"{float(r['reduction_share']):+.3f}", 8),
                    (f"{r['n_attributable']}/{r['n_rounds']}", 8),
                    ("是" if r["teacher_frozen"] else "否", 7),
                    (f"{float(r['kl_gap_final']):.4f}", 8),
                    (f"{float(r['hid_gap_final']):.4f}", 8),
                ],
                right=tuple(range(2, len(cols))),
            )
        )
    return "\n".join(out)


def cmd_summary(args: argparse.Namespace) -> int:
    products = _load(args, ("version.json", "benchmark.json", "acceptance.json",
                            "expectations.json"))
    b = products["benchmark.json"]
    v = products["version.json"]
    acc = products["acceptance.json"]
    exp = products["expectations.json"]
    if args.json:
        _emit_json(
            {
                "version": v,
                "summary": b["summary"],
                "signal_table": b["signal_table"],
                "mode_table": b["mode_table"],
                "ceiling_table": b["ceiling_table"],
                "acceptance": {"n_gates": acc["n_gates"], "n_cases": acc["n_cases"],
                               "n_failed": acc["n_failed"]},
                "expectations": {"n": exp["n"], "n_holds": exp["n_holds"],
                                 "n_overturned": exp["n_overturned"],
                                 "overturned": exp["overturned"]},
            }
        )
        return 0
    print(f"DistillFactory ｜ 协议 {v['protocol']} ｜ 版本 {v['version']}")
    print(
        f"  {v['n_levels']} 个层次 × {v['n_regions']} 个失败类型 ｜ {v['n_loops']} 条闭环 × "
        f"{v['n_rounds']} 轮 ｜ 初始课程 {v['n_examples']} 条 / 探针 {v['n_probe']} 条"
    )
    print()
    print("主表（层次）：")
    print(_methods_table(b["signal_table"]))
    print()
    print("对照表（策略 × 层次）：")
    print(_methods_table(b["mode_table"]))
    print()
    print(f"{exp['n']} 条期望：{exp['n_holds']} 条成立、{exp['n_overturned']} 条被推翻")
    if exp["overturned"]:
        print(f"  被推翻：{', '.join(exp['overturned'])}")
    print(f"验收：门槛 {acc['n_gates']}、对抗用例 {acc['n_cases']}，失败 {acc['n_failed']}")
    print(f"血缘：{v['lineage_ok']}")
    return 0


def cmd_methods(args: argparse.Namespace) -> int:
    products = _load(args, ("methods.json",))
    rows = products["methods.json"]
    if args.json:
        _emit_json(rows)
        return 0
    print(_methods_table(rows))
    print()
    print("reduction_share = reduction / (gap_initial − gap_floor)：关掉了「初始 Gap → 容量下界」的多少")
    return 0


def cmd_rounds(args: argparse.Namespace) -> int:
    products = _load(args, ("loops.json",))
    loops = products["loops.json"]
    if args.json:
        _emit_json(loops)
        return 0
    for lp in loops:
        print(f"{lp['spec_id']}/{lp['mode']}  gap {lp['gap_initial']['acc_gap']:.4f} → "
              f"{lp['gap_final']['acc_gap']:.4f}  可归因 {lp['n_attributable']}/{len(lp['rounds'])}  "
              f"老师冻结 {'是' if lp['teacher_frozen'] else '否'}")
        cols = (("轮", 4), ("补哪里", 10), ("难度", 6), ("数据集", 8), ("Gap前", 8),
                ("Gap后", 8), ("Δ目标", 9), ("Δ其它", 9), ("可归因", 7), ("诊断第一", 22))
        print(_header(cols, right=tuple(range(2, 9))))
        for rd in lp["rounds"]:
            top = rd["diagnosis"][0]
            print(
                _row(
                    [
                        (str(rd["index"]), 4), (rd["target"], 10),
                        (f"{float(rd['difficulty']):.2f}", 6), (str(rd["n_dataset"]), 8),
                        (f"{float(rd['gap_before']['acc_gap']):.4f}", 8),
                        (f"{float(rd['gap_after']['acc_gap']):.4f}", 8),
                        (f"{float(rd['delta_target_acc']):+.4f}", 9),
                        (f"{float(rd['delta_other_acc']):+.4f}", 9),
                        ("是" if rd["attributable"] else "否", 7),
                        (f"{top['region']}(错{top['n_reject']}/弱{top['n_weak']})", 22),
                    ],
                    right=tuple(range(2, 9)),
                )
            )
        print()
    return 0


def cmd_regions(args: argparse.Namespace) -> int:
    products = _load(args, ("world.json", "world_check.json", "diagnostics.json"))
    w = products["world.json"]
    wc = products["world_check.json"]
    diag = products["diagnostics.json"]
    if args.json:
        _emit_json({"world": w, "check": wc, "per_region_final": diag["per_region_final"]})
        return 0
    cols = (("region", 10), ("标签", 10), ("noise", 6), ("margin", 7), ("稀疏", 6),
            ("陷阱", 6), ("初始条数", 9), ("老师acc", 8))
    print(_header(cols, right=(2, 3, 4, 5, 6, 7)))
    for r in w["regions"]:
        print(
            _row(
                [
                    (r["id"], 10), (r["label"], 10),
                    (f"{float(r['noise']):.2f}", 6), (f"{float(r['margin']):.2f}", 7),
                    (f"{float(r['sparsity']):.2f}", 6), (f"{float(r['distractor']):.2f}", 6),
                    (str(w["init_mix"].get(r["id"], 0)), 9),
                    (f"{float(wc['per_region'][r['id']]['teacher_acc']):.4f}", 8),
                ],
                right=(2, 3, 4, 5, 6, 7),
            )
        )
    print()
    print("各闭环末轮的学生准确率：")
    for k, v in sorted(diag["per_region_final"].items()):
        print(f"  {k:20s} " + "  ".join(f"{kk}={vv:.3f}" for kk, vv in sorted(v.items())))
    return 0


def cmd_marginal(args: argparse.Namespace) -> int:
    products = _load(args, ("marginal.json",))
    marg = products["marginal.json"]
    if args.json:
        _emit_json(marg)
        return 0
    cols = (("region", 10), ("ΔGap", 9), ("自己涨", 9), ("其它族", 9), ("说明", 52))
    print(_header(cols, right=(1, 2, 3)))
    for m in sorted(marg, key=lambda x: -float(x["gap_delta"])):
        print(
            _row(
                [
                    (m["region"], 10), (f"{float(m['gap_delta']):+.4f}", 9),
                    (f"{float(m['own_acc_delta']):+.4f}", 9),
                    (f"{float(m['other_acc_delta']):+.4f}", 9), (m["note"], 52),
                ],
                right=(1, 2, 3),
            )
        )
    print()
    print("边际价值 ≠ 错误率。诊断看的是「哪里错得多」，闭环要的是「补哪里最值钱」。")
    return 0


def cmd_levels(args: argparse.Namespace) -> int:
    products = _load(args, ("methods.json", "ablations.json"))
    abl = products["ablations.json"]
    methods = {r["spec_id"]: r for r in products["methods.json"] if r["mode"] == "failure"}
    if args.json:
        _emit_json({"methods": methods, "ablations": abl})
        return 0
    cols = (("层次", 8), ("signal", 7), ("loss", 22), ("温度", 5), ("w_hidden", 9),
            ("Gap末轮", 8), ("share", 8))
    print(_header(cols, right=(3, 4, 5, 6)))
    for sid in ("output", "logit", "hidden"):
        r = methods.get(sid)
        if r is None:
            continue
        print(
            _row(
                [
                    (sid, 8), (r["signal"], 7), (r["loss"], 22),
                    ("—", 5), ("—", 9),
                    (f"{float(r['gap_final']):.4f}", 8),
                    (f"{float(r['reduction_share']):.3f}", 8),
                ],
                right=(3, 4, 5, 6),
            )
        )
    print()
    print("hidden 层两条对齐方式的消融（初始课程，各拟合一次）：")
    for k, v in sorted(abl.items()):
        print(f"  {k:20s} loss={v['loss']:22s} acc_gap={float(v['acc_gap']):.4f} "
              f"kl={float(v['kl_gap']):.4f} 1−CKA={float(v['hid_gap']):.4f}")
    return 0


def cmd_world(args: argparse.Namespace) -> int:
    return cmd_regions(args)


def cmd_teacher(args: argparse.Namespace) -> int:
    products = _load(args, ("teacher.json", "world_check.json"))
    t = products["teacher.json"]
    wc = products["world_check.json"]
    if args.json:
        _emit_json({"teacher": t, "check": wc})
        return 0
    print(f"形态：{t['kind']} ｜ {t['n_experts']} 个专家 ｜ 指纹 {t['digest']}")
    print("各专家的探针准确率：")
    for k, v in sorted(t["per_region_probe_acc"].items()):
        tr = t["traces"].get(k, {})
        print(f"  {k:10s} acc={float(v):.4f}  loss {float(tr.get('loss_start', 0)):.4f} → "
              f"{float(tr.get('loss_end', 0)):.4f}  clips={tr.get('clip_hits', '?')}")
    print()
    print(f"均匀猜测 {float(wc['chance']):.4f} ｜ 最低 {float(wc['teacher_min_acc']):.4f} "
          f"｜ 最高 {float(wc['teacher_max_acc']):.4f}")
    print("老师是每族一个专家的集合 —— hidden 层比的是专家自己的隐藏层")
    return 0


def cmd_expectations(args: argparse.Namespace) -> int:
    products = _load(args, ("expectations.json",))
    exp = products["expectations.json"]
    if args.json:
        _emit_json(exp)
        return 0
    for i in exp["items"]:
        mark = "成立  " if i["holds"] else "**被推翻**"
        print(f"[{mark}] {i['id']}")
        print(f"          声明 {i['claim']}")
        print(f"          判据 {i['expected']}")
        if i["note"]:
            print(f"          实测 {i['note']}")
    print()
    print(f"{exp['n']} 条：成立 {exp['n_holds']}、被推翻 {exp['n_overturned']}")
    return 0


def cmd_acceptance(args: argparse.Namespace) -> int:
    cfg = load_config(str(_cfg_path(args)))
    with _quiet_prose():
        products, _result, live = build_products(cfg)
    acc = products["acceptance.json"]
    if args.json:
        _emit_json(acc)
        return 0 if acc["n_failed"] == 0 else 1
    del live
    print(f"门槛 {acc['n_gates']} 条：")
    for g in acc["gates"]:
        print(f"  [{'通过' if g['ok'] else '失败'}] {g['id']:34s} {g['detail']}")
    print(f"对抗用例 {acc['n_cases']} 条：")
    for c in acc["cases"]:
        print(f"  [{'通过' if c['ok'] else '失败'}] {c['id']:34s} {c['detail']}")
    print()
    print(f"失败 {acc['n_failed']} 条 ｜ 本次是重跑，**未写盘**")
    return 0 if acc["n_failed"] == 0 else 1


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(str(_cfg_path(args)))
    with _quiet_prose():
        products, _result, _live = build_products(cfg)
    # `build_products` 已经把 acceptance / expectations 跑过并放进产物里；
    # 早先这里又各重算了一遍（同一份 result、同一份 ablations），纯属重复。
    acc = products["acceptance.json"]
    exp = products["expectations.json"]
    if args.json:
        _emit_json({
            "n_gates": acc["n_gates"], "n_cases": acc["n_cases"],
            "n_failed": acc["n_failed"], "failed": acc["failed"],
            "n_expectations": exp["n"], "n_holds": exp["n_holds"],
            "n_overturned": exp["n_overturned"], "overturned": exp["overturned"],
            "lineage_ok": products["version.json"]["lineage_ok"],
            "wrote_nothing": True,
        })
        return 0 if acc["n_failed"] == 0 else 1
    print(f"门槛 {acc['n_gates']} + 对抗用例 {acc['n_cases']}，失败 {acc['n_failed']} 条")
    if acc["failed"]:
        print(f"  失败项：{', '.join(acc['failed'])}")
    print(f"期望 {exp['n']} 条：成立 {exp['n_holds']}、被推翻 {exp['n_overturned']}")
    if exp["overturned"]:
        print(f"  被推翻：{', '.join(exp['overturned'])}")
    print(f"血缘不变量：{'通过' if products['version.json']['lineage_ok'] else '有违反'}")
    print("本次是重跑，**未写盘**")
    return 0 if acc["n_failed"] == 0 else 1


def cmd_lineage(args: argparse.Namespace) -> int:
    products = _load(args, ("lineage.json",))
    lin = products["lineage.json"]
    chk = check_lineage(lin)
    if args.json:
        _emit_json({"lineage": lin, "check": chk})
        return 0
    print(f"{lin['n_nodes']} 个节点、{lin['n_edges']} 条边")
    for n in lin["nodes"]:
        extra = " ".join(f"{k}={v}" for k, v in n.items()
                         if k not in ("id", "kind") and not isinstance(v, dict))
        print(f"  [{n['kind']:8s}] {n['id']:32s} {extra}")
    print()
    print(f"三条不变量：{'全过' if chk['ok'] else '有违反'}")
    for p in chk["problems"]:
        print(f"  ⚠ {p}")
    return 0


# ------------------------------------------------------------------ 解析


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="distillfactory",
        description="L5 DistillFactory —— 主动蒸馏闭环（零第三方依赖）",
    )
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="配置路径（默认 <项目根>/configs/default.json；相对路径按项目根解析）")
    p.add_argument("--out", default="out", help="产物目录（相对路径按项目根解析）")
    p.add_argument("--json", action="store_true", help="stdout 上只输出一段 JSON")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Any, help_: str, *, takes_config: bool = False) -> None:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--out", default=argparse.SUPPRESS)
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        if takes_config:
            sp.add_argument("--config", default=argparse.SUPPRESS)
        sp.set_defaults(func=fn)

    for name, help_ in (
        ("summary", "总览（从产物读，不重跑）"),
        ("methods", "全部闭环的对比表"),
        ("rounds", "逐轮记录"),
        ("regions", "各失败类型与老师/学生准确率"),
        ("marginal", "边际价值表：补哪个 region 最值钱"),
        ("levels", "三个蒸馏层次 + hidden 消融"),
        ("world", "世界与 region 旋钮"),
        ("teacher", "老师（专家集合）"),
        ("lineage", "血缘 DAG 与三条不变量"),
    ):
        add(name, globals()[f"cmd_{name}"], help_)
    for name, help_ in (
        ("expectations", "17 条设计期望 vs 实测（重跑，不写盘）"),
        ("acceptance", "门槛 + 对抗用例（重跑，不写盘）"),
        ("check", "验收摘要（重跑，不写盘）"),
    ):
        add(name, globals()[f"cmd_{name}"], help_, takes_config=True)
    for name, help_ in (
        ("run", "端到端跑一遍并落盘"),
        ("visualize", "从产物重渲染 report.html"),
        ("dump-config", "把代码里的 DEFAULTS 落盘到 --config"),
    ):
        add(name, globals()[f"cmd_{name.replace('-', '_')}"], help_, takes_config=True)
    return p


def _ensure_utf8_stdout() -> None:
    """重定向（管道 / 文件 / subprocess）时把 stdout 切到 UTF-8。

    Windows 上重定向后 Python 会回落到 locale 编码（如 cp936），产物里的
    `⇒`、中文会让 `--json` 直接抛 UnicodeEncodeError，`| jq` 也读到坏字节。
    交互式控制台本身就是 UTF-8（PEP 528），不受影响；被替换成 StringIO 等
    不支持 reconfigure 的对象时静默跳过。
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
