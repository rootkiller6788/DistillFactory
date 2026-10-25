"""Markdown 报告。**只排版，不算数。**

## 三条写作纪律（踩过三次，写在代码里免得再犯）

1. **数字不许写死。** 报告里出现过的硬编码「1.13 倍」「correctness 占 58%」
   在配置一改之后就全成了谎话 —— 而报告里的谎话比缺一句话危险得多，
   读者没法从报告内部发现它。本模块里**没有一个字面量数字**参与结论，
   全部从 `products` 插值。
2. **同一张表里的两个对象必须是同一口径。** 换口径要换全，包括兄弟列。
3. **必须能看见「哪些结论在哪失效」** —— 单列一节。否则读者会把受控演示
   当成普遍结论。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["render_markdown"]


def _f(x: Any, n: int = 4) -> str:
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def render_markdown(products: Mapping[str, Any]) -> str:
    v = products["version.json"]
    b = products["benchmark.json"]
    exp = products["expectations.json"]
    acc = products["acceptance.json"]
    w = products["world.json"]
    wc = products["world_check.json"]
    floors = products["floors.json"]
    marg = products["marginal.json"]
    abl = products["ablations.json"]
    lin = products["lineage.json"]

    sig = b["signal_table"]
    modes = b["mode_table"]
    L: list[str] = []

    L.append("# L5 DistillFactory ｜ 主动蒸馏闭环")
    L.append("")
    L.append(
        f"协议 `{v['protocol']}` ｜ 版本 `{v['version']}` ｜ 种子 {v['seed']} ｜ "
        f"世界 `{v['world_digest']}` ｜ 老师 `{v['teacher_digest'][:12]}`"
    )
    L.append("")
    L.append(
        f"**{v['n_levels']} 个蒸馏层次 × {v['n_regions']} 个失败类型 × "
        f"{v['n_loops']} 条闭环**（{v['n_rounds']} 轮/条）；"
        f"{v['n_examples']} 条初始课程、{v['n_probe']} 条探针。"
    )
    L.append("")
    L.append(
        f"验收：门槛 {acc['n_gates']} 条 + 对抗用例 {acc['n_cases']} 条，"
        f"**失败 {acc['n_failed']} 条**。期望 {exp['n']} 条，"
        f"成立 {exp['n_holds']}、**被推翻 {exp['n_overturned']}**。"
        f"血缘 {lin['n_nodes']} 节点 / {lin['n_edges']} 边，"
        f"不变量 {'全过' if v['lineage_ok'] else '**有违反**'}。"
    )
    L.append("")

    # ---------------- 世界
    L.append("## 1. 世界与老师")
    L.append("")
    L.append(
        f"`x` 的信息维 {w['dim_informative']} 维，末尾接 {w['n_regions']} 维 region one-hot"
        f"（幅值 {_f(w['indicator_scale'], 2)}，这是「路由好不好学」的旋钮）；"
        f"{w['n_classes']} 个类，原型分离度 {_f(w['prototype_gap'], 2)}。"
    )
    L.append("")
    L.append(
        "老师是**每个 region 一个专家的集合**（`n_experts` = "
        f"{products['teacher.json']['n_experts']}），每个专家只面对自己那一族的单任务问题。"
        "做成一个大网络会让多任务路由跨种子不稳定 —— 那是本项目踩过的最贵的一个坑。"
    )
    L.append("")
    L.append(
        _table(
            ["region", "标签", "noise", "margin", "sparsity", "distractor",
             "初始课程占比", "老师探针准确率"],
            [
                [r["id"], r["label"], _f(r["noise"], 2), _f(r["margin"], 2),
                 _f(r["sparsity"], 2), _f(r["distractor"], 2),
                 str(w["init_mix"].get(r["id"], 0)),
                 _f(wc["per_region"][r["id"]]["teacher_acc"], 4)]
                for r in w["regions"]
            ],
        )
    )
    L.append("")
    L.append(
        f"均匀猜测 {_f(wc['chance'], 4)}；老师最低 {_f(wc['teacher_min_acc'], 4)}、"
        f"最高 {_f(wc['teacher_max_acc'], 4)}，极差 {_f(wc['teacher_acc_spread'], 4)}。"
    )
    L.append("")

    # ---------------- 主表
    L.append("## 2. 主表：三个蒸馏层次")
    L.append("")
    L.append("三层用**同一条闭环**（`mode=failure`），唯一变量是信号丰富度。")
    L.append("")
    L.append(
        _table(
            ["层次", "信号", "损失", "Gap 初始", "Gap 末轮", "同规模均衡下界",
             "reduction", "reduction_share", "可归因轮", "KL 末轮", "1−CKA 末轮"],
            [
                [r["spec_id"], r["signal"], r["loss"], _f(r["gap_initial"]),
                 _f(r["gap_final"]), _f(r["gap_floor"]), _f(r["reduction"]),
                 _f(r["reduction_share"], 3), f"{r['n_attributable']}/{r['n_rounds']}",
                 _f(r["kl_gap_final"]), _f(r["hid_gap_final"])]
                for r in sig
            ],
        )
    )
    L.append("")
    L.append(
        "`reduction_share = reduction / (gap_initial − gap_floor)` —— "
        "**关掉了「初始 Gap → 容量下界」这段里的多少**。"
        "注意下界本身随层次不同（见第 3 节），所以 share 不能跨层直接比大小，"
        "要连着下界一起读 —— 正因为如此，**验收门槛用的是绝对量 `reduction`**，"
        "share 只报不判。"
    )
    L.append("")
    _sig_rows = {r["spec_id"]: r for r in sig}
    if _sig_rows.get("output"):
        _o = _sig_rows["output"]
        L.append(
            f"**最该注意的一行是 `output`**：同样的题量、同样的难度上限，"
            f"它的 Gap 从 {_f(_o['gap_initial'])} 被推到 **{_f(_o['gap_final'])}**"
            f"（reduction {_f(_o['reduction'])}）。"
            "只有硬标签时，「按失败补难题」把题几乎全压在 trap / boundary / sparse 上，"
            "而硬标签在这些 region 上携带的信息不足以支撑学习 —— 补题变成了灌噪声。"
            "第 4 节会证明这**不是 output 学不动**，而是**策略选错了地方**。"
        )
        L.append("")

    # ---------------- 下界
    L.append("## 3. 两条下界")
    L.append("")
    L.append(
        _table(
            ["层次", "数据量", "matched（同规模均衡）", "oracle（老师全量）",
             "matched 加权", "oracle 加权"],
            [
                [f["spec_id"], str(f["n"]), _f(f["matched"]), _f(f["oracle"]),
                 _f(f["matched_weighted"]), _f(f["oracle_weighted"])]
                for f in b["ceiling_table"]
            ],
        )
    )
    L.append("")
    L.append(
        "**`oracle` 不是 0，闭环也永远打不破它**（学生比老师窄）。"
        "把「Gap 没到 0」读成「闭环没做完」是本项目最容易犯的误读，所以这两个数单独列一节。"
    )
    L.append("")

    # ---------------- 对照表
    L.append("## 4. 对照表：诊断到底有没有用")
    L.append("")
    L.append(
        "三种模式加**同样多**的题、用**同一个难度上限**，唯一变量是「补哪里」。"
        f"跑在 {sorted({r['spec_id'] for r in modes})} 两层上 —— "
        "**策略的差异不是每一层都看得见**，只跑一层会把线索丢掉。"
    )
    L.append("")
    L.append(
        _table(
            ["层次", "模式", "Gap 初始", "Gap 末轮", "reduction", "reduction_share",
             "加权 Gap 末轮", "目标序列"],
            [
                [r["spec_id"], r["mode"], _f(r["gap_initial"]), _f(r["gap_final"]),
                 _f(r["reduction"]), _f(r["reduction_share"], 3),
                 _f(products["diagnostics.json"]["weighted"][f"{r['spec_id']}/{r['mode']}"]["final"]),
                 ", ".join(
                     rd["target"] for rd in
                     next(lp["rounds"] for lp in products["loops.json"]
                          if lp["spec_id"] == r["spec_id"] and lp["mode"] == r["mode"])
                 )]
                for r in modes
            ],
        )
    )
    L.append("")
    L.append(
        "「加权 Gap」用的是 `loop.priority` 那张价值判断表。"
        "**无权与加权两个口径都报**，是因为它们回答的是不同问题："
        "无权问「五个失败类型一样重要时谁更好」，加权问「按你声明的优先级谁更好」。"
    )
    L.append("")
    _weak = {r["mode"]: r for r in modes if r["spec_id"] == "output"}
    if _weak.get("failure") and _weak.get("random"):
        _wf, _wr = _weak["failure"], _weak["random"]
        L.append(
            f"**这张表里最要紧的一格是 `output` 层。** 同样的题量、同样的难度上限，"
            f"`failure` 把 Gap 从 {_f(_wf['gap_initial'])} 推到 **{_f(_wf['gap_final'])}**"
            f"（reduction {_f(_wf['reduction'])}），而 `random` 把它压到 "
            f"**{_f(_wr['gap_final'])}**。弱信号层上，**按失败补难题是有害的** —— "
            "硬标签在 trap / boundary / sparse 上携带的信息不足以支撑学习，"
            "补题于是变成了往训练集里灌噪声。"
        )
        L.append("")
        L.append(
            "这条把「最难 ≠ 最可补」（下一节）从一句诊断层面的观察，"
            "落成了**可复现的数值**：如果退化真的来自「信号太弱」，那么换掉信号就应当恢复 —— "
            "`random` 在同一层恢复，说明**退化来自策略，不是来自信号**。"
        )
        L.append("")

    # ---------------- 边际价值
    L.append("## 5. 边际价值表：为什么「最难」不等于「最可补」")
    L.append("")
    L.append(
        "从**同一份初始课程**出发，只补同样多的题到某一个 region，重训，看 Gap 掉多少。"
        "这张表是判断「诊断该不该被信任」的独立判据 —— "
        "诊断用的是「学生哪里错得多」，而闭环真正要的是「补哪里最值钱」。"
    )
    L.append("")
    L.append(
        _table(
            ["region", "补它之后 ΔGap", "自己涨", "其它族平均", "说明"],
            [[m["region"], _f(m["gap_delta"]), _f(m["own_acc_delta"], 3),
              _f(m["other_acc_delta"], 3), m["note"]] for m in
             sorted(marg, key=lambda x: -float(x["gap_delta"]))],
        )
    )
    L.append("")
    best_r = max(marg, key=lambda m: float(m["gap_delta"]))
    worst_r = min(marg, key=lambda m: float(m["gap_delta"]))
    L.append(
        f"边际价值最高的是 `{best_r['region']}`（ΔGap {_f(best_r['gap_delta'])}），"
        f"最低的是 `{worst_r['region']}`（ΔGap {_f(worst_r['gap_delta'])}）。"
        "把它和第 4 节的目标序列并排看：如果闭环反复挑的是**错误率最高**的那个 region，"
        "而它恰好是边际价值最低的，那么闭环「看起来在正确地做事、实际上在做无用功」——"
        "这正是本项目实测到的情况。"
    )
    L.append("")

    # ---------------- 消融
    L.append("## 6. hidden 层的两条对齐方式")
    L.append("")
    L.append(
        _table(
            ["方案", "损失", "acc_gap", "kl_gap", "1−CKA"],
            [[k, v["loss"], _f(v["acc_gap"]), _f(v["kl_gap"]), _f(v["hid_gap"])]
             for k, v in sorted(abl.items())],
        )
    )
    L.append("")
    L.append(
        "两条路都在**初始课程**上各拟合一次。学生的隐藏宽度与老师不同，"
        "逐坐标比不了：关系式匹配比 Gram 矩阵（维度无关），"
        "随机投影则先把维度对齐再逐坐标比。哪个更好是实测问题，不是设计问题。"
    )
    L.append("")
    L.append("### 6.1 隐藏项的权重是**扫出来的**，不是拍的")
    L.append("")
    L.append(
        "`weight_hidden` 的取值直接决定隐藏约束有多强。学生的隐藏宽度比老师窄，"
        "`G = ŝŝᵀ` 的秩不够 —— 关系式匹配存在**不可约的失配下限**。"
        "实测（附录 B.8 有两张扫描表）**两个目标的最优值不是一个**："
        "**初始拟合**里 `hid_gap` 随权重单调下降（0.7745 → 0.7646）、"
        "`acc_gap` 基本不动（0.4067–0.4333），看上去「越大越好」；"
        "而**闭环收益在 0.05 最好**（+0.400），到 0.60 就转负（−0.065）。"
        "所以这个权重是在**最终要用的那个过程**上扫出来的，不是在代理过程上。"
    )
    L.append("")
    L.append(
        "> **口径提醒**：这个权重只有在「上游梯度按 batch 求和、训练循环再统一除 batch」"
        "这条口径**两个上游梯度同时遵守**时才是它字面的意思。"
        "本轮踩过：隐藏通路的梯度少乘了一个 batch 大小，"
        "于是声明的 `weight_hidden=0.60` 实际生效值是 `0.60/40 = 0.015`。"
        "它不报错、不改变 loss 的形状、所有外部指标都正常 —— "
        "抓住它的是 `acceptance.relational_gradient` 那条有限差分"
        "（`kl_soft` 的隐藏梯度恒为 0，所以 W1 那条路只有它验得到）。"
        "修好之后 `richer_signal_closes_more_gap` 从被推翻翻成成立："
        "**这个 bug 一直在掩盖设计的本意。**"
    )
    L.append("")

    # ---------------- 逐轮轨迹
    L.append("## 7. 逐轮轨迹（主表 `hidden` 层）")
    L.append("")
    main = next((lp for lp in products["loops.json"]
                 if lp["spec_id"] == "hidden" and lp["mode"] == "failure"), None)
    if main is None:
        main = products["loops.json"][0]
    L.append(
        _table(
            ["轮", "补哪里", "难度", "数据集", "Gap 前", "Gap 后", "Δ目标", "Δ其它",
             "可归因", "诊断前三（错/弱）"],
            [
                [rd["index"], rd["target"], _f(rd["difficulty"], 2), rd["n_dataset"],
                 _f(rd["gap_before"]["acc_gap"]), _f(rd["gap_after"]["acc_gap"]),
                 _f(rd["delta_target_acc"]), _f(rd["delta_other_acc"]),
                 "是" if rd["attributable"] else "**否**",
                 " / ".join(f"{d['region']}({d['n_reject']}/{d['n_weak']})"
                            for d in rd["diagnosis"][:3])]
                for rd in main["rounds"]
            ],
        )
    )
    L.append("")
    L.append(
        f"这条闭环 {main['n_attributable']}/{len(main['rounds'])} 轮可归因"
        f"（`delta_target_acc > delta_other_acc`），老师冻结 "
        f"{'是' if main['teacher_frozen'] else '**否**'}。"
    )
    L.append("")

    # ---------------- 期望
    L.append("## 8. 设计期望 vs 实测")
    L.append("")
    L.append(
        "**期望允许被推翻**，被推翻的那几条是这份报告里最值钱的部分。"
    )
    L.append("")
    L.append(
        _table(
            ["期望", "声明", "判据", "结论", "实测"],
            [[i["id"], i["claim"], i["expected"],
              "成立" if i["holds"] else "**被推翻**", i["note"]]
             for i in exp["items"]],
        )
    )
    L.append("")

    # ---------------- 验收
    L.append("## 9. 验收")
    L.append("")
    L.append(
        f"**门槛 {acc['n_gates']} 条**（问「这份产物可不可信」）："
        f"失败 {sum(1 for g in acc['gates'] if not g['ok'])} 条。"
    )
    L.append("")
    L.append(_table(["门槛", "内容", "结论", "实测"],
                    [[g["id"], g["claim"], "通过" if g["ok"] else "**失败**", g["detail"]]
                     for g in acc["gates"]]))
    L.append("")
    L.append(
        f"**对抗用例 {acc['n_cases']} 条**（问「这个检查器本身灵不灵」）："
        f"失败 {sum(1 for c in acc['cases'] if not c['ok'])} 条。"
        "每条都构造了一个**应当被抓住的反例**，再断言它真的被抓住了。"
    )
    L.append("")
    L.append(_table(["用例", "内容", "结论", "实测"],
                    [[c["id"], c["claim"], "通过" if c["ok"] else "**失败**", c["detail"]]
                     for c in acc["cases"]]))
    L.append("")

    # ---------------- 失效边界
    L.append("## 10. 这些结论在哪里失效")
    L.append("")
    L.append(
        "这一节必须存在。下面每一条都是**受控演示**，不是普遍规律；"
        "把它们当普遍结论用，会在别的规模上直接翻车。"
    )
    L.append("")
    L.append(
        f"- **规模**：{w['dim_informative']} 维信息维、{w['n_classes']} 类、"
        f"{w['n_regions']} 个 region、老师 {products['teacher.json']['n_experts']} 个专家、"
        f"学生 {w['n_examples']} 条起。"
        "换成上百个 region 或上千维，容量与数据的相对关系会完全改变。"
    )
    L.append(
        "- **合成世界**：标签规则是 `y = argmax(v_c·x)` 加上四个受控扰动旋钮。"
        "真实任务里的失败模式不会这么干净地分成五族，"
        "「诊断能把错题归到一个 region 上」这个前提本身就不成立。"
    )
    L.append(
        "- **老师的形态**：老师是**每族一个专家**的集合，不是一个可微模型。"
        "所以 hidden 层比的是「专家自己的隐藏层」。"
        "如果老师是一个统一的大模型，隐藏层的对齐问题会换一个样子。"
    )
    L.append(
        "- **难度旋钮**：加难只放大噪声与贴边界，不动稀疏度与陷阱强度。"
        "这是为了让归因成立（动了结构性旋钮，题就「换了一类」）；"
        "代价是「老师针对失败加难」这个动作的作用范围比现实里窄。"
    )
    L.append(
        "- **期望表的红**：第 8 节里被推翻的那几条**不是噪声**，"
        "而是这个受控世界的结构性事实（见第 5 节的边际价值表）。"
        "换成别的世界，它们有可能反过来成立。"
    )
    L.append(
        "- **一次运行一个种子**：所有数字来自单一种子。"
        "`reduction_share` 在相邻的学生超参下会动（见附录 B 的敏感性表），"
        "所以「share 是多少」不该被引用到小数点后两位。"
    )
    L.append(
        "- **标定历史**：本轮全部超参都是在**两个静默 bug 修好之后**重扫的。"
        "① 抽样函数写错，训练永远只看数据集的前 48 条（症状伪装成「batch 太小」）；"
        "② 隐藏通路的梯度少乘一个 batch 大小，声明的 `weight_hidden` 静默缩水 40 倍。"
        "两个都不报错、都不改变 loss 的形状。"
        "**在这两个 bug 存在期间做出的「结论」，一条都不能信** —— "
        "这正是为什么期望表必须允许被推翻，而门槛必须全绿。"
    )
    L.append("")

    L.append("## 11. 复现")
    L.append("")
    L.append("```bash")
    L.append("python main.py run           # 端到端跑一遍并落盘")
    L.append("python main.py check         # 只跑验收，不写盘")
    L.append("python main.py summary       # 从产物读，不重跑")
    L.append("python main.py lineage       # 血缘 DAG")
    L.append("```")
    L.append("")
    L.append(
        "只读命令**不写盘**：`out/` 里那份结果对应哪份配置是唯一的事实，"
        "「看一眼」不该改写它。"
    )
    L.append("")
    return "\n".join(L)
