"""派生对比表。**它只做一件事：把 `MethodRow` 摆成「只有一个变量在动」的两张表。**

```
signal_table : 三个层次，全部 mode=failure   → 「信号越丰富，Gap 收得越多」
mode_table   : 三种模式 × 若干层次          → 「按失败补题 vs 轮询 vs 随机」
```

## 为什么这两张表要分开、而不能合成一张 3×3

3×3 的表里每一行同时动了两个变量，读者要自己在 9 行里找那两条对比。
更糟的是，一旦某个格子的数字反直觉，你**无法判断是层次的问题还是策略的问题**。
拆成两张之后，每张表里只有一个变量在动 —— 这正是「可归因」在表格层面的含义。

## `ceiling_share` 是什么

`reduction_share = reduction / (gap_initial − gap_floor)` 里的分母。
这里额外报一个**跨层次的对照**：`gap_floor` 越低（学生容量越被榨干），
同样的 reduction 越难拿到。三层各自的 `gap_floor` 不同，
所以「share」不能跨层直接比 —— 这张表就是为了让这件事看得见。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["signal_table", "mode_table", "ceiling_table", "summary_of"]


def _row(r: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "spec_id": r["spec_id"],
        "label": r["label"],
        "signal": r["signal"],
        "loss": r["loss"],
        "mode": r["mode"],
        "gap_initial": float(r["gap_initial"]),
        "gap_final": float(r["gap_final"]),
        "gap_floor": float(r["gap_floor"]),
        "reduction": float(r["reduction"]),
        "reduction_share": float(r["reduction_share"]),
        "kl_gap_final": float(r["kl_gap_final"]),
        "hid_gap_final": float(r["hid_gap_final"]),
        "student_vs_truth": float(r["student_vs_truth"]),
        "teacher_vs_truth": float(r["teacher_vs_truth"]),
        "n_dataset_final": int(r["n_dataset_final"]),
        "n_attributable": int(r["n_attributable"]),
        "n_rounds": int(r["n_rounds"]),
        "teacher_frozen": bool(r["teacher_frozen"]),
    }


def signal_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """三个层次、`mode == "failure"`。顺序按 `signal` 的**信息量**排（output < logit < hidden）。"""
    order = {"output": 0, "logit": 1, "hidden": 2}
    picked = [_row(r) for r in rows if r["mode"] == "failure"]
    return sorted(picked, key=lambda r: order.get(r["spec_id"], 99))


def mode_table(rows: Sequence[Mapping[str, Any]], levels: str | Sequence[str]) -> list[dict[str, Any]]:
    """三种模式、指定层次（可以给多个）。顺序：先按 `levels` 给的次序，再按策略的声明顺序。

    给多个层次是必须的：策略的差异**不是每一层都看得见** —— 实测里
    `output` 层的策略差异（failure 退化 vs random 收敛）比 `logit` 层大得多，
    只跑一层会把「这条线索在哪个信号上才显形」这个信息丢掉。
    """
    if isinstance(levels, str):
        levels = [levels]
    lv_order = {lv: i for i, lv in enumerate(levels)}
    m_order = {"failure": 0, "round_robin": 1, "random": 2}
    picked = [_row(r) for r in rows if r["spec_id"] in lv_order]
    return sorted(picked, key=lambda r: (lv_order[r["spec_id"]], m_order.get(r["mode"], 99)))


def ceiling_table(floors: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sid in sorted(floors):
        f = floors[sid]
        out.append(
            {
                "spec_id": sid,
                "n": f["n"],
                "matched": float(f["matched"]["acc_gap"]),
                "oracle": float(f["oracle"]["acc_gap"]),
                "matched_weighted": float(f["matched_weighted"]),
                "oracle_weighted": float(f["oracle_weighted"]),
                "matched_kl": float(f["matched"]["kl_gap"]),
                "oracle_kl": float(f["oracle"]["kl_gap"]),
                "oracle_is_positive": float(f["oracle"]["acc_gap"]) > 0.0,
            }
        )
    return out


def summary_of(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """给 `summary` 命令用的一行摘要。"""
    sig = signal_table(rows)
    modes = mode_table(rows, "logit")
    return {
        "n_loops": len(rows),
        "signal_order": [r["spec_id"] for r in sig],
        "signal_shares": [round(r["reduction_share"], 6) for r in sig],
        "mode_order": [r["mode"] for r in modes],
        "mode_final": [round(r["gap_final"], 6) for r in modes],
        "all_frozen": all(r["teacher_frozen"] for r in rows),
        "min_reduction": min((r["reduction"] for r in rows), default=0.0),
    }
