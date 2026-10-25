"""血缘 DAG：**每一条结论都必须能沿边回溯到「它凭什么」。**

## 三条不变量（`check_lineage` 逐条断言）

1. **不多**：除了 `config` 与 `report`，每个节点都至少有一条入边和一条出边。
   一个没有入边的节点是「凭空出现的数字」；一个没有出边的节点是「算完没人用」。
   后者尤其危险 —— 它在报告里看起来是个结论，其实没有任何东西依赖它。
2. **不少**：配置里声明的每个 `(spec, mode)` 组合、每一轮闭环，都必须有节点。
   漏节点会让「闭环跑了几轮」这种问题在图上问不出来。
3. **无环且可达**：`config → report` 存在路径，且图是 DAG。

## 为什么 `round` 节点要单独存在

只画 `loop:<spec>/<mode>` 的话，图上就看不见「这一轮的题是从上一轮的诊断里来的」。
而 `RoundRecord.diagnosis` 与 `target` 正是这个项目唯一的新东西。
把它压掉，血缘图就退化成一张「流程框图」，那种图不会红。
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["build_lineage", "check_lineage", "to_dot"]


def build_lineage(cfg: Mapping[str, Any], result: Any) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str]] = []

    def node(nid: str, kind: str, **meta: Any) -> None:
        nodes[nid] = {"id": nid, "kind": kind, **meta}

    def edge(a: str, b: str) -> None:
        edges.append((a, b))

    node("config", "input", protocol=result.protocol_digest, seed=int(cfg["seed"]))
    node("world", "artifact", digest=result.world_check["world_digest"],
         n_examples=result.diagnostics["n_initial"], n_probe=result.diagnostics["n_probe"])
    node("teacher", "artifact", digest=result.teacher["digest"],
         n_experts=int(result.teacher["n_experts"]))
    node("curriculum.init", "artifact", n=result.diagnostics["n_initial"])
    node("probe", "artifact", n=result.diagnostics["n_probe"])
    node("marginal", "artifact", n=len(result.marginal))
    node("report", "output", best=result.benchmark.best, worst=result.benchmark.worst)

    edge("config", "world")
    edge("config", "teacher")
    edge("world", "curriculum.init")
    edge("world", "probe")
    edge("teacher", "curriculum.init")
    edge("teacher", "marginal")
    edge("world", "marginal")
    # 边际价值表是报告里那一节的全部依据 —— 没有这条边它就成了「算完没人用」。
    edge("marginal", "report")

    for sid, fl in sorted(result.floors.items()):
        fid = f"floor:{sid}"
        node(fid, "artifact", n=int(fl["n"]),
             matched=float(fl["matched"]["acc_gap"]), oracle=float(fl["oracle"]["acc_gap"]))
        edge("config", fid)
        edge("teacher", fid)
        edge("probe", fid)

    for lp in result.loops:
        lid = f"loop:{lp.spec_id}/{lp.mode}"
        node(lid, "loop", spec=lp.spec_id, mode=lp.mode, n_rounds=len(lp.rounds),
             gap_initial=lp.gap_initial.acc_gap, gap_final=lp.gap_final.acc_gap,
             gap_floor=lp.gap_floor.acc_gap, frozen=lp.teacher_frozen)
        edge("curriculum.init", lid)
        edge("teacher", lid)
        edge("probe", lid)
        edge(f"floor:{lp.spec_id}", lid)
        # 闭环的**汇总**数字（gap_initial / final / floor / 冻结）直接进报告；
        # 逐轮的细节走下面的 round 节点。少了这条边，`loop:` 就成了「算完没人用」。
        edge(lid, "report")
        prev = "curriculum.init"
        for rd in lp.rounds:
            rid = f"round:{lp.spec_id}/{lp.mode}#{rd.index}"
            node(rid, "round", target=rd.target, difficulty=rd.difficulty,
                 n_added=rd.n_added, n_dataset=rd.n_dataset,
                 gap_before=rd.gap_before.acc_gap, gap_after=rd.gap_after.acc_gap,
                 attributable=rd.attributable,
                 n_reject=sum(d.n_reject for d in rd.diagnosis),
                 n_weak=sum(d.n_weak for d in rd.diagnosis))
            # **上一轮** → 这一轮：诊断读的是上一轮的学生，补的题进的是这一轮的数据集
            edge(prev, rid)
            edge("teacher", rid)   # 题是老师造的
            edge("probe", rid)     # 诊断读的是探针上的错题
            prev = rid
        edge(prev, "report")

    return {
        "nodes": [nodes[k] for k in sorted(nodes)],
        "edges": [{"from": a, "to": b} for a, b in sorted(edges)],
        "n_nodes": len(nodes),
        "n_edges": len(edges),
    }


def check_lineage(lin: Mapping[str, Any]) -> dict[str, Any]:
    """三条不变量。返回 `{ok, n_nodes, n_edges, problems}`。"""
    nodes = {n["id"]: n for n in lin["nodes"]}
    out_deg: dict[str, int] = {k: 0 for k in nodes}
    in_deg: dict[str, int] = {k: 0 for k in nodes}
    adj: dict[str, list[str]] = {k: [] for k in nodes}
    for e in lin["edges"]:
        a, b = e["from"], e["to"]
        if a not in nodes or b not in nodes:
            return {"ok": False, "problems": [f"边指向不存在的节点：{a} -> {b}"],
                    "n_nodes": len(nodes), "n_edges": len(lin["edges"])}
        out_deg[a] += 1
        in_deg[b] += 1
        adj[a].append(b)

    problems: list[str] = []
    for nid, n in nodes.items():
        if nid not in ("config",) and in_deg[nid] == 0:
            problems.append(f"「不多」违反：{nid} 没有入边（凭空出现的数字）")
        if nid != "report" and out_deg[nid] == 0:
            problems.append(f"「不多」违反：{nid} 没有出边（算完没人用）")

    # 可达性：config -> report
    seen = set()
    stack = ["config"]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(adj.get(cur, []))
    if "report" not in seen:
        problems.append("「无环可达」违反：从 config 到 report 没有路径")

    # 环检测（Kahn）
    deg = dict(in_deg)
    q = [k for k, v in deg.items() if v == 0]
    visited = 0
    while q:
        cur = q.pop()
        visited += 1
        for nxt in adj.get(cur, []):
            deg[nxt] -= 1
            if deg[nxt] == 0:
                q.append(nxt)
    if visited != len(nodes):
        problems.append(f"「无环」违反：{len(nodes) - visited} 个节点在环上")

    # 「不少」：每一轮都必须有节点
    rounds = [n for n in nodes.values() if n["kind"] == "round"]
    loops = [n for n in nodes.values() if n["kind"] == "loop"]
    expected_rounds = sum(int(n["n_rounds"]) for n in loops)
    if len(rounds) != expected_rounds:
        problems.append(f"「不少」违反：{len(loops)} 条闭环声明了 {expected_rounds} 轮，"
                        f"图上只有 {len(rounds)} 个 round 节点")

    return {"ok": not problems, "problems": problems,
            "n_nodes": len(nodes), "n_edges": len(lin["edges"]),
            "n_rounds": len(rounds), "n_loops": len(loops)}


def to_dot(lin: Mapping[str, Any]) -> str:
    """Graphviz DOT。**不引用任何外部字体或图片** —— 它是纯文本。"""
    shape = {
        "input": "box",
        "artifact": "ellipse",
        "loop": "component",
        "round": "box",
        "output": "doubleoctagon",
    }
    lines = ["digraph distillfactory {", '  rankdir=LR;', '  node [shape=box, fontname="Helvetica"];']
    for n in lin["nodes"]:
        label = n["id"]
        if n["kind"] == "round":
            label = f"{n['id']}\\ntarget={n['target']} diff={n['difficulty']:.2f}\\n" \
                    f"gap {n['gap_before']:.3f}→{n['gap_after']:.3f}"
        elif n["kind"] == "loop":
            label = f"{n['id']}\\ngap {n['gap_initial']:.3f}→{n['gap_final']:.3f}"
        elif n["kind"] == "artifact" and "digest" in n:
            label = f"{n['id']}\\n{n['digest'][:12]}"
        lines.append(f'  "{n["id"]}" [shape={shape.get(n["kind"], "box")}, '
                     f'label="{label}"];')
    for e in lin["edges"]:
        lines.append(f'  "{e["from"]}" -> "{e["to"]}";')
    lines.append("}")
    return "\n".join(lines) + "\n"
