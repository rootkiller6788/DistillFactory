"""HTML 报告：**零外部资源**（无 CDN、无字体、无图片），全部图形是内联 SVG。

## 为什么不用 Chart.js

前几个项目用的是内联 `<script>` 引 Chart.js —— 那会引入一个外部依赖，
而本项目的底线是「核心链路零第三方依赖」。SVG 是纯文本、可 diff、可 grep，
而且渲染出来的字节数比引一个图表库小两个数量级。

## 为什么每张图都配一句「怎么读」

一张柱状图能同时被读成三件不同的事。把「哪根柱子高代表什么」写进标题下面，
是让读者不至于把「Gap 小」读成「学生强」—— 这两件事在有老师误差时会分叉。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["render_html"]

_W, _H = 680, 260
_PAD_L, _PAD_R, _PAD_T, _PAD_B = 56, 24, 34, 46

_PALETTE = ("#2f6fb5", "#3f9c6d", "#c9722a", "#8a5cc4", "#b8434b", "#5c6b7a")


def _esc(s: Any) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _bar_chart(
    title: str, hint: str, labels: Sequence[str], series: Sequence[tuple[str, Sequence[float]]],
    *, fmt: str = "{:.3f}",
) -> str:
    n = len(labels)
    if n == 0:
        return ""
    lo = min(0.0, min(min(s) for _, s in series))
    hi = max(max(s) for _, s in series) * 1.18 + 1e-9
    plot_w = _W - _PAD_L - _PAD_R
    plot_h = _H - _PAD_T - _PAD_B
    group_w = plot_w / n
    k = max(1, len(series))
    bar_w = group_w * 0.68 / k

    def y(v: float) -> float:
        return _PAD_T + plot_h * (1.0 - (v - lo) / (hi - lo))

    parts = [
        f'<svg viewBox="0 0 {_W} {_H}" width="100%" role="img" '
        f'style="background:var(--panel);border-radius:10px">',
        f'<text x="{_PAD_L}" y="20" font-size="14" font-weight="600" '
        f'fill="var(--ink)">{_esc(title)}</text>',
        f'<line x1="{_PAD_L}" y1="{y(lo):.1f}" x2="{_W - _PAD_R}" y2="{y(lo):.1f}" '
        f'stroke="var(--line)" stroke-width="1"/>',
    ]
    for t in (0.0, 0.5, 1.0):
        gv = lo + (hi - lo) * t
        yy = y(gv)
        parts.append(
            f'<line x1="{_PAD_L}" y1="{yy:.1f}" x2="{_W - _PAD_R}" y2="{yy:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_PAD_L - 8}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" '
            f'fill="var(--muted)">{fmt.format(gv)}</text>'
        )
    for i, lab in enumerate(labels):
        cx = _PAD_L + group_w * (i + 0.5)
        for j, (sname, vals) in enumerate(series):
            v = vals[i]
            bx = cx - bar_w * k / 2 + bar_w * j
            by = y(v)
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w * 0.92:.1f}" '
                f'height="{y(lo) - by:.1f}" rx="3" fill="{_PALETTE[j % len(_PALETTE)]}" '
                f'opacity="0.88"><title>{_esc(sname)} {_esc(lab)}: {fmt.format(v)}</title></rect>'
            )
            parts.append(
                f'<text x="{bx + bar_w * 0.46:.1f}" y="{by - 4:.1f}" font-size="9.5" '
                f'text-anchor="middle" fill="var(--ink)">{fmt.format(v)}</text>'
            )
        parts.append(
            f'<text x="{cx:.1f}" y="{_H - _PAD_B + 18:.1f}" font-size="11" '
            f'text-anchor="middle" fill="var(--ink)">{_esc(lab)}</text>'
        )
    lx = _PAD_L
    for j, (sname, _) in enumerate(series):
        parts.append(
            f'<rect x="{lx}" y="{_H - 18}" width="10" height="10" rx="2" '
            f'fill="{_PALETTE[j % len(_PALETTE)]}"/>'
        )
        parts.append(
            f'<text x="{lx + 15}" y="{_H - 9}" font-size="10.5" '
            f'fill="var(--ink)">{_esc(sname)}</text>'
        )
        lx += 24 + len(str(sname)) * 7
    parts.append(
        f'<text x="{_W - _PAD_R}" y="{_H - 9}" font-size="10" text-anchor="end" '
        f'fill="var(--muted)">{_esc(hint)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _line_chart(title: str, hint: str, rounds: Sequence[int],
                series: Sequence[tuple[str, Sequence[float]]]) -> str:
    if not rounds:
        return ""
    lo = min(0.0, min(min(s) for _, s in series))
    hi = max(max(s) for _, s in series) * 1.15 + 1e-9
    plot_w = _W - _PAD_L - _PAD_R
    plot_h = _H - _PAD_T - _PAD_B
    n = max(1, len(rounds) - 1)

    def x(i: int) -> float:
        return _PAD_L + plot_w * i / n

    def y(v: float) -> float:
        return _PAD_T + plot_h * (1.0 - (v - lo) / (hi - lo))

    parts = [
        f'<svg viewBox="0 0 {_W} {_H}" width="100%" role="img" '
        f'style="background:var(--panel);border-radius:10px">',
        f'<text x="{_PAD_L}" y="20" font-size="14" font-weight="600" '
        f'fill="var(--ink)">{_esc(title)}</text>',
    ]
    for t in (0.0, 0.5, 1.0):
        gv = lo + (hi - lo) * t
        yy = y(gv)
        parts.append(
            f'<line x1="{_PAD_L}" y1="{yy:.1f}" x2="{_W - _PAD_R}" y2="{yy:.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_PAD_L - 8}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" '
            f'fill="var(--muted)">{gv:.3f}</text>'
        )
    for i, r in enumerate(rounds):
        parts.append(
            f'<text x="{x(i):.1f}" y="{_H - _PAD_B + 18:.1f}" font-size="11" '
            f'text-anchor="middle" fill="var(--ink)">r{r}</text>'
        )
    for j, (sname, vals) in enumerate(series):
        col = _PALETTE[j % len(_PALETTE)]
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>'
        )
        for i, v in enumerate(vals):
            parts.append(
                f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.2" fill="{col}">'
                f'<title>{_esc(sname)} r{rounds[i]}: {v:.4f}</title></circle>'
            )
        parts.append(
            f'<text x="{x(len(vals) - 1) + 8:.1f}" y="{y(vals[-1]) + 4:.1f}" '
            f'font-size="10" fill="{col}">{_esc(sname)}</text>'
        )
    parts.append(
        f'<text x="{_W - _PAD_R}" y="{_H - 9}" font-size="10" text-anchor="end" '
        f'fill="var(--muted)">{_esc(hint)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _hbar(title: str, hint: str, labels: Sequence[str], vals: Sequence[float],
          note: Sequence[str] | None = None) -> str:
    n = len(labels)
    if n == 0:
        return ""
    row_h = 34
    h = _PAD_T + row_h * n + 30
    hi = max(max(vals), 1e-9) * 1.25
    lo = min(0.0, min(vals))
    zero_x = _PAD_L + (max(0.0, -lo) / (hi - lo)) * (_W - _PAD_L - _PAD_R)

    def x(v: float) -> float:
        return _PAD_L + (v - lo) / (hi - lo) * (_W - _PAD_L - _PAD_R)

    parts = [
        f'<svg viewBox="0 0 {_W} {h}" width="100%" role="img" '
        f'style="background:var(--panel);border-radius:10px">',
        f'<text x="{_PAD_L}" y="20" font-size="14" font-weight="600" '
        f'fill="var(--ink)">{_esc(title)}</text>',
    ]
    for i, lab in enumerate(labels):
        yy = _PAD_T + row_h * i + 8
        v = vals[i]
        col = _PALETTE[1] if v > 0 else _PALETTE[4]
        x0, x1 = (zero_x, x(v)) if v >= 0 else (x(v), zero_x)
        parts.append(
            f'<text x="{_PAD_L - 8}" y="{yy + 14}" font-size="11.5" text-anchor="end" '
            f'fill="var(--ink)">{_esc(lab)}</text>'
        )
        parts.append(
            f'<rect x="{x0:.1f}" y="{yy:.1f}" width="{max(1.0, x1 - x0):.1f}" height="20" '
            f'rx="3" fill="{col}" opacity="0.85">'
            f'<title>{_esc(lab)}: {v:+.4f}</title></rect>'
        )
        parts.append(
            f'<text x="{(x1 + 6) if v >= 0 else (x0 - 6):.1f}" y="{yy + 14}" '
            f'font-size="10.5" text-anchor="{"start" if v >= 0 else "end"}" '
            f'fill="var(--ink)">{v:+.4f}</text>'
        )
        if note is not None:
            parts.append(
                f'<text x="{_PAD_L}" y="{yy + 32}" font-size="9.5" '
                f'fill="var(--muted)">{_esc(note[i])}</text>'
            )
    parts.append(
        f'<text x="{_W - _PAD_R}" y="{h - 9}" font-size="10" text-anchor="end" '
        f'fill="var(--muted)">{_esc(hint)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]], *, cls: str = "") -> str:
    out = [f'<table class="{cls}"><thead><tr>']
    out += [f"<th>{_esc(h)}</th>" for h in head]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def render_html(products: Mapping[str, Any]) -> str:
    v = products["version.json"]
    b = products["benchmark.json"]
    exp = products["expectations.json"]
    acc = products["acceptance.json"]
    w = products["world.json"]
    wc = products["world_check.json"]
    marg = products["marginal.json"]
    abl = products["ablations.json"]
    diag = products["diagnostics.json"]
    loops = products["loops.json"]

    sig = b["signal_table"]
    modes = b["mode_table"]

    blocks: list[str] = []
    blocks.append(
        f'<h1>L5 DistillFactory ｜ 主动蒸馏闭环</h1>'
        f'<p class="meta">协议 <code>{v["protocol"]}</code> ｜ 版本 '
        f'<code>{v["version"]}</code> ｜ 种子 {v["seed"]} ｜ 世界 '
        f'<code>{v["world_digest"]}</code></p>'
    )
    blocks.append(
        f'<div class="kpis">'
        f'<div class="kpi"><b>{v["n_levels"]}</b><span>蒸馏层次</span></div>'
        f'<div class="kpi"><b>{v["n_regions"]}</b><span>失败类型</span></div>'
        f'<div class="kpi"><b>{v["n_loops"]}</b><span>闭环</span></div>'
        f'<div class="kpi"><b>{v["n_probe"]}</b><span>探针</span></div>'
        f'<div class="kpi"><b class="{"ok" if acc["n_failed"] == 0 else "bad"}">'
        f'{acc["n_gates"] + acc["n_cases"]}</b><span>验收项（失败 {acc["n_failed"]}）</span></div>'
        f'<div class="kpi"><b class="bad">{exp["n_overturned"]}</b>'
        f'<span>被推翻的期望 / {exp["n"]}</span></div>'
        f"</div>"
    )

    # 1 三层
    blocks.append("<h2>1 ｜ 三个蒸馏层次</h2>")
    blocks.append(
        "<p class=\"hint\">同一份初始课程、同一条闭环，唯一变量是信号丰富度。"
        "柱子上标的是 <b>Gap 末轮</b>：<b>越低越好</b>（它量的是「老师答对而学生答错」的比例）。</p>"
    )
    blocks.append(
        _bar_chart(
            "Gap：初始 / 末轮 / 同规模均衡下界",
            "越低越好",
            [r["spec_id"] for r in sig],
            [
                ("初始", [float(r["gap_initial"]) for r in sig]),
                ("末轮", [float(r["gap_final"]) for r in sig]),
                ("matched 下界", [float(r["gap_floor"]) for r in sig]),
            ],
        )
    )
    blocks.append(
        _bar_chart(
            "reduction_share：关掉了「初始 → 下界」这段的多少",
            "越高越好",
            [r["spec_id"] for r in sig],
            [("share", [float(r["reduction_share"]) for r in sig])],
        )
    )
    blocks.append(
        _table(
            ["层次", "信号", "损失", "Gap 初始", "Gap 末轮", "matched", "oracle",
             "reduction", "share", "可归因"],
            [[r["spec_id"], r["signal"], r["loss"], f"{float(r['gap_initial']):.4f}",
              f"{float(r['gap_final']):.4f}", f"{float(r['gap_floor']):.4f}",
              f"{float(products['floors.json'][r['spec_id']]['oracle']['acc_gap']):.4f}",
              f"{float(r['reduction']):+.4f}", f"{float(r['reduction_share']):.3f}",
              f"{r['n_attributable']}/{r['n_rounds']}"] for r in sig],
        )
    )

    # 2 模式
    blocks.append("<h2>2 ｜ 诊断到底有没有用</h2>")
    blocks.append(
        "<p class=\"hint\">三种模式加同样多的题、用同一个难度上限，唯一变量是「补哪里」。"
        "跑在 <b>output 与 logit 两层</b>上 —— 策略的差异不是每一层都看得见。"
        "左边是无权 Gap（五个失败类型一样重要），右边是<b>按 <code>loop.priority</code> 加权</b>的 Gap。"
        "两个口径都报，是因为它们回答不同的问题。</p>"
    )
    blocks.append(
        _bar_chart(
            "Gap 末轮：三种策略（无权）",
            "越低越好",
            [f"{r['spec_id']}/{r['mode']}" for r in modes],
            [("无权", [float(r["gap_final"]) for r in modes]),
             ("加权", [float(diag["weighted"][f"{r['spec_id']}/{r['mode']}"]["final"])
                       for r in modes])],
        )
    )
    mode_rows = []
    for r in modes:
        key = f"{r['spec_id']}/{r['mode']}"
        seq = next(
            ", ".join(rd["target"] for rd in lp["rounds"])
            for lp in loops
            if lp["spec_id"] == r["spec_id"] and lp["mode"] == r["mode"]
        )
        mode_rows.append([
            r["spec_id"], r["mode"], f"{float(r['gap_initial']):.4f}", f"{float(r['gap_final']):.4f}",
            f"{float(r['reduction']):+.4f}", f"{float(r['reduction_share']):.3f}",
            f"{float(diag['weighted'][key]['final']):.4f}", seq,
        ])
    blocks.append(
        _table(
            ["层次", "模式", "Gap 初始", "Gap 末轮", "reduction", "share", "加权末轮", "目标序列"],
            mode_rows,
        )
    )

    # 3 边际价值
    blocks.append("<h2>3 ｜ 边际价值：最难 ≠ 最可补</h2>")
    blocks.append(
        "<p class=\"hint\">从<b>同一份初始课程</b>出发，只补同样多的题到某一个 region，重训，"
        "看 Gap 掉多少。<b>这张表是判断「诊断该不该被信任」的独立判据</b> —— "
        "诊断用的是「哪里错得多」，闭环要的是「补哪里最值钱」。</p>"
    )
    ordered = sorted(marg, key=lambda m: -float(m["gap_delta"]))
    blocks.append(
        _hbar("补 60 道某 region 的题之后，Gap 掉了多少（正 = 有用）",
              "正数才有用",
              [m["region"] for m in ordered],
              [float(m["gap_delta"]) for m in ordered],
              note=[m["note"] for m in ordered])
    )
    blocks.append(
        _bar_chart(
            "补完之后「自己涨多少」vs「其它族平均动了多少」",
            "自己涨得多、别的掉得少才好",
            [m["region"] for m in ordered],
            [("自己", [float(m["own_acc_delta"]) for m in ordered]),
             ("其它族", [float(m["other_acc_delta"]) for m in ordered])],
            fmt="{:+.3f}",
        )
    )

    # 4 轨迹
    main = next((lp for lp in loops if lp["spec_id"] == "hidden" and lp["mode"] == "failure"),
                loops[0])
    blocks.append(f"<h2>4 ｜ 闭环逐轮轨迹（{main['spec_id']}/{main['mode']}）</h2>")
    blocks.append(
        "<p class=\"hint\">Gap 越低越好。<b>它不是单调的</b> —— "
        "每一轮都从同一份初始化重训，所以曲线上的抖动是「换了课程」而不是「训练路径」。</p>"
    )
    blocks.append(
        _line_chart(
            "逐轮 Gap（含初始轮 0）",
            "r0 是只吃初始课程的那一轮",
            [0] + [int(rd["index"]) for rd in main["rounds"]],
            [("acc_gap", [float(main["gap_initial"]["acc_gap"])]
              + [float(rd["gap_after"]["acc_gap"]) for rd in main["rounds"]]),
             ("kl_gap", [float(main["gap_initial"]["kl_gap"])]
              + [float(rd["gap_after"]["kl_gap"]) for rd in main["rounds"]]),
             ("1−CKA", [float(main["gap_initial"]["hid_gap"])]
              + [float(rd["gap_after"]["hid_gap"]) for rd in main["rounds"]])],
        )
    )
    blocks.append(
        _bar_chart(
            "逐轮难度刻度（只放大噪声与贴边界）",
            "上限由 max_difficulty 兜住",
            [f"r{rd['index']}" for rd in main["rounds"]],
            [("难度", [float(rd["difficulty"]) for rd in main["rounds"]])],
            fmt="{:.2f}",
        )
    )
    blocks.append(
        _table(
            ["轮", "补哪里", "难度", "数据集", "Gap 前", "Gap 后", "Δ目标", "Δ其它",
             "可归因", "诊断前三（错/弱）"],
            [[rd["index"], rd["target"], f"{float(rd['difficulty']):.2f}", rd["n_dataset"],
              f"{float(rd['gap_before']['acc_gap']):.4f}",
              f"{float(rd['gap_after']['acc_gap']):.4f}",
              f"{float(rd['delta_target_acc']):+.4f}",
              f"{float(rd['delta_other_acc']):+.4f}",
              '<span class="ok">是</span>' if rd["attributable"] else '<span class="bad">否</span>',
              " / ".join(f"{d['region']}({d['n_reject']}/{d['n_weak']})"
                         for d in rd["diagnosis"][:3])]
             for rd in main["rounds"]],
        )
    )

    # 5 每 region
    blocks.append("<h2>5 ｜ 各失败类型的 Gap 明细（末轮）</h2>")
    blocks.append(
        "<p class=\"hint\">探针在每个 region 上等量。"
        "<code>老师</code> 是这一族的老师准确率，<code>学生</code> 是蒸馏后的，"
        "<code>Gap</code> 是「老师对而学生错」的比例 —— 三者不总是同向。</p>"
    )
    labels = {r["id"]: r["label"] for r in w["regions"]}
    key = f"{main['spec_id']}/{main['mode']}"
    rows = []
    for rid in labels:
        cell = wc["per_region"][rid]
        rows.append([
            rid, labels[rid],
            f"{float(cell['n']):.0f}", f"{float(cell['teacher_acc']):.4f}",
            f"{float(diag['per_region_final'][key][rid]):.4f}",
            f"{float(w['init_mix'].get(rid, 0))}",
        ])
    blocks.append(_table(["region", "标签", "探针数", "老师准确率", "学生准确率（末轮）",
                          "初始课程条数"], rows))

    # 6 消融
    blocks.append("<h2>6 ｜ hidden 层的两条对齐方式</h2>")
    blocks.append(
        "<p class=\"hint\">学生与老师的隐藏宽度不同，逐坐标比不了。"
        "关系式匹配比 Gram 矩阵（维度无关）；随机投影先把维度对齐再逐坐标比。</p>"
    )
    blocks.append(
        _bar_chart(
            "acc_gap / kl_gap / 1−CKA（初始课程，各拟合一次）",
            "越低越好",
            sorted(abl),
            [("acc_gap", [float(abl[k]["acc_gap"]) for k in sorted(abl)]),
             ("kl_gap", [float(abl[k]["kl_gap"]) for k in sorted(abl)]),
             ("1−CKA", [float(abl[k]["hid_gap"]) for k in sorted(abl)])],
        )
    )

    # 7 期望
    blocks.append("<h2>7 ｜ 设计期望 vs 实测</h2>")
    blocks.append(
        "<p class=\"hint\"><b>期望允许被推翻</b>，被推翻的那几条是这份报告里最值钱的部分。"
        "一个全绿的期望表通常说明期望写得太保守。</p>"
    )
    blocks.append(
        _table(
            ["期望", "声明", "判据", "结论", "实测"],
            [[i["id"], _esc(i["claim"]), _esc(i["expected"]),
              '<span class="ok">成立</span>' if i["holds"]
              else '<span class="bad">被推翻</span>', _esc(i["note"])]
             for i in exp["items"]],
            cls="wide",
        )
    )

    # 8 验收
    blocks.append("<h2>8 ｜ 验收：门槛与对抗用例</h2>")
    blocks.append(
        f'<p class="hint"><b>门槛 {acc["n_gates"]} 条</b>问「这份产物可不可信」；'
        f'<b>对抗用例 {acc["n_cases"]} 条</b>问「这个检查器本身灵不灵」——'
        "每条都构造一个应当被抓住的反例，再断言它真的被抓住了。</p>"
    )
    blocks.append(
        _table(["门槛", "内容", "结论", "实测"],
                [[g["id"], _esc(g["claim"]),
                  '<span class="ok">通过</span>' if g["ok"] else '<span class="bad">失败</span>',
                  _esc(g["detail"])] for g in acc["gates"]], cls="wide")
    )
    blocks.append(
        _table(["对抗用例", "内容", "结论", "实测"],
                [[c["id"], _esc(c["claim"]),
                  '<span class="ok">通过</span>' if c["ok"] else '<span class="bad">失败</span>',
                  _esc(c["detail"])] for c in acc["cases"]], cls="wide")
    )

    # 9 失效边界
    blocks.append("<h2>9 ｜ 这些结论在哪里失效</h2>")
    blocks.append(
        '<ul class="limits">'
        f"<li><b>规模</b>：{w['dim_informative']} 维信息维、{w['n_classes']} 类、"
        f"{w['n_regions']} 个 region、学生 {w['n_examples']} 条起。"
        "换到上百个 region 或上千维，容量与数据的相对关系会完全改变。</li>"
        "<li><b>合成世界</b>：标签规则是 <code>y = argmax(v·x)</code> 加四个受控扰动。"
        "真实任务的失败模式不会这么干净地分成五族。</li>"
        "<li><b>老师的形态</b>：老师是每族一个专家的集合，不是一个可微模型。</li>"
        "<li><b>难度旋钮</b>：加难只放大噪声与贴边界，不动稀疏度与陷阱强度 —— "
        "这是为了让归因成立，代价是作用范围比现实窄。</li>"
        "<li><b>单种子</b>：所有数字来自一次运行。"
        "<code>reduction_share</code> 在相邻超参下会动，不该被引用到小数点后两位 —— "
        "实测 <code>output</code> 层连<b>符号</b>都会翻（<code>-0.333</code> vs "
        "<code>student_hidden=24</code> 的 <code>+0.304</code>）。</li>"
        "<li><b>标定历史</b>：本轮全部超参都是在<b>两个静默 bug 修好之后</b>重扫的。"
        "① 抽样函数写错，训练永远只看数据集的前 48 条（症状伪装成「batch 太小」）；"
        "② 隐藏通路的梯度少乘一个 batch 大小，声明的 <code>weight_hidden</code> "
        "静默缩水 40 倍。两个都不报错、都不改变 loss 的形状。"
        "<b>在这两个 bug 存在期间做出的「结论」，一条都不能信</b> —— "
        "这正是为什么期望表必须允许被推翻，而门槛必须全绿。</li>"
        "</ul>"
    )
    blocks.append(
        f'<footer>血缘 {v["lineage_ok"] and "通过" or "有违反"} ｜ '
        f'节点/边见 <code>lineage.json</code> ｜ 本页零外部资源，'
        f'全部图形为内联 SVG ｜ 由 <code>python main.py visualize</code> 重渲染</footer>'
    )

    body = "\n".join(blocks)
    return _SHELL.replace("<!--BODY-->", body)


_SHELL = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>L5 DistillFactory ｜ 主动蒸馏闭环</title>
<style>
:root{
  --bg:#f6f7f9; --panel:#ffffff; --ink:#1c2430; --muted:#66707d;
  --line:#d8dde4; --grid:#eaeef3; --ok:#2f7d4f; --bad:#b8434b; --code:#f1f3f6;
}
*{box-sizing:border-box}
body{margin:0;padding:28px 20px 60px;background:var(--bg);color:var(--ink);
  font:14px/1.62 -apple-system,"Segoe UI","Microsoft YaHei",system-ui,sans-serif}
h1{font-size:22px;margin:0 0 6px}
h2{font-size:16.5px;margin:34px 0 8px;padding-bottom:6px;border-bottom:2px solid var(--line)}
p{margin:8px 0}
p.meta{color:var(--muted);font-size:12.5px;margin-bottom:18px}
p.hint{color:var(--muted);font-size:12.8px;background:var(--panel);border-left:3px solid var(--line);
  padding:9px 12px;border-radius:0 6px 6px 0}
code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:12.5px}
.kpis{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0 6px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:9px;
  padding:10px 14px;min-width:104px}
.kpi b{display:block;font-size:19px}
.kpi span{color:var(--muted);font-size:11.5px}
.ok{color:var(--ok);font-weight:600}
.bad{color:var(--bad);font-weight:600}
svg{display:block;margin:12px 0 4px;border:1px solid var(--line)}
table{border-collapse:collapse;width:100%;margin:12px 0;background:var(--panel);
  border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:12.6px}
th,td{padding:6px 9px;text-align:left;border-bottom:1px solid var(--grid);vertical-align:top}
th{background:#eef1f5;font-weight:600;white-space:nowrap}
tr:last-child td{border-bottom:none}
table.wide td{font-size:12px}
ul.limits{background:var(--panel);border:1px solid var(--line);border-radius:9px;
  padding:14px 18px 14px 34px;margin:12px 0}
ul.limits li{margin:6px 0}
footer{margin-top:36px;padding-top:14px;border-top:1px solid var(--line);
  color:var(--muted);font-size:12px}
</style>
</head>
<body>
<!--BODY-->
</body>
</html>
"""
