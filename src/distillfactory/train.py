"""**唯一的一份学生训练循环。** 它不认识任何层次的 `id`。

这个文件里没有 `if spec.id == "hidden"`，也没有 `if spec.id == "output"` ——
只有 `if spec.loss == ...` 这种**按字段分派**。判据是「加一层蒸馏要不要改这个文件」：
按字段分派不用改，按名字分派要改。

## 四条纪律

1. **batch loss 取平均，绝不取和。** 取和会让梯度范数正比于 batch 大小，
   于是 `grad_clip` 几乎总是把梯度整体裁掉 —— 症状极隐蔽：loss 在降、数值「合理」，
   但参数几乎没更新。而且「改 batch 大小」会等效于「改学习率」。
2. **一步 = 一个 batch 的一次更新。** 不攒 epoch。攒 epoch 做 `n/batch` 倍的
   重复前向反向，只换来同样多的参数更新 —— 纯浪费。
3. **同一个模型对象在多轮之间是「重训」而不是「续训」。** 每轮都从同一份初始化
   重新开始（`init_digest` 记在轨迹里）。续训会让「第 3 轮的 Gap」包含前两轮的路径依赖，
   而闭环要归因的是**课程**，不是训练的路径。这条是「每轮可归因」能成立的前提。
4. **记录 `max_grad_norm` 与 `clip_hits`。** 一条从不触发的保险丝与没有保险丝无法区分 ——
   如果 `grad_clip` 一次都没触发，报告里就不能写「我们靠裁剪稳住了训练」。
"""

from __future__ import annotations

import math
from typing import Sequence

from .distill import LossOut, compute_loss
from .model import GradBuffers, MLP
from .rng import Rng, digest_of
from .schema import DistillSpec, StepRecord, TeacherSignal, TrainBudget, TrainTrace

__all__ = ["train_student", "clip_buffers"]


def clip_buffers(acc: GradBuffers, clip: float) -> float:
    """全局 L2 范数裁剪。返回**裁剪前**的总范数（用于诊断，不是裁剪后的）。

    返回裁剪前的值是刻意的：报告要回答的是「上界有没有用上」，
    而裁剪后的范数永远 ≤ clip，那个数回答不了这个问题。
    """
    total = 0.0
    for row in acc.W1:
        total += math.sumprod(row, row)
    total += math.sumprod(acc.b1, acc.b1)
    for row in acc.W2:
        total += math.sumprod(row, row)
    total += math.sumprod(acc.b2, acc.b2)
    norm = math.sqrt(total)
    if clip > 0.0 and norm > clip:
        acc.scale(clip / norm)
    return norm


def train_student(
    *,
    spec: DistillSpec,
    signals: Sequence[TeacherSignal],
    budget: TrainBudget,
    rng: Rng,
    round_index: int,
    proj: Sequence[Sequence[float]] | None = None,
    d_in: int,
    d_hid: int,
    d_out: int,
    init_key: str | None = None,
) -> tuple[MLP, TrainTrace]:
    """从**同一份初始化**出发训练一个学生。返回 `(模型, 轨迹)`。

    `init_key` 默认取 `spec.id`，它决定**两件事**：初始化，以及每步抽哪个 batch。
    **消融实验必须显式传一个共享的 key** —— 否则「关系式匹配 vs 随机投影」
    两条路会因为 `spec.id` 不同而拿到不同的初始化**和不同的 batch 顺序**，
    那比的就是两个不同的起点，不是两种损失。
    共享 key 之后，两条路之间**唯一在动的是损失函数**。
    这一处踩过：不共享时差距缩到 0.003 / 0.007，噪声盖过结论。
    """
    key = init_key or spec.id
    init_rng = Rng(digest_of({"spec": key, "init": budget.init_scale, "seed": rng.random()}))
    model = MLP.init(d_in, d_hid, d_out, scale=budget.init_scale, rng=init_rng)
    init_digest = model.digest()  # 训练**开始前**的指纹

    # 预分配的梯度缓冲：每步复用，不做任何分配
    acc = GradBuffers.like(model)

    # 动量缓存
    vel_w1 = [[0.0] * model.d_in for _ in range(model.d_hid)]
    vel_b1 = [0.0] * model.d_hid
    vel_w2 = [[0.0] * model.d_hid for _ in range(model.d_out)]
    vel_b2 = [0.0] * model.d_out

    n = len(signals)
    if n == 0:
        raise ValueError("训练集为空 —— 没有信号可学")
    # 数据集在一次 fit 里不变：batch 大小与每个信号的 x 都提到循环外。
    k_batch = min(budget.batch, n)
    signal_xs = [s.x for s in signals]
    records: list[StepRecord] = []
    max_norm = 0.0
    clip_hits = 0

    for step in range(budget.steps):
        # 每个 step 抽一个 batch。用 fork 出来的子源，保证「同一轮同一 step」可复现。
        step_rng = rng.fork("train", key, round_index, step)
        idx = step_rng.sample_indices(n, k_batch)
        batch = [signals[i] for i in idx]

        # **一次前向，两处用**：`compute_loss` 要 logits，`batch_grads_into` 要 hidden。
        # 分开算会让每一步多做一次全量前向（实测这一步吃掉整个训练 40% 的时间）。
        xs = [signal_xs[i] for i in idx]
        hs, logits = model.forward_batch(xs)
        out: LossOut = compute_loss(spec, batch, hs, logits, proj=proj)

        # ---- 梯度：整批按列算，直接覆盖缓冲并乘 1/m（batch loss 取平均，绝不取和）
        m = float(len(batch))
        model.batch_grads_into(xs, hs, out.dlogits, out.dhidden, acc, scale=1.0 / m)

        norm = clip_buffers(acc, budget.grad_clip)
        max_norm = max(max_norm, norm)
        if budget.grad_clip > 0.0 and norm > budget.grad_clip:
            clip_hits += 1

        lr = budget.lr
        if budget.warmup > 0 and step < budget.warmup:
            lr *= (step + 1) / budget.warmup
        mu = budget.momentum
        wd = budget.weight_decay

        # 参数指针取成局部名：下面每个元素一次，`model.W1[r][k]` 的双层下标
        # 解析会重复三遍（读、读、写）。行指针只解析一次，运算顺序完全不变。
        W1, W2 = model.W1, model.W2
        G1, G2 = acc.W1, acc.W2
        b1, b2 = model.b1, model.b2
        gb1, gb2 = acc.b1, acc.b2
        d_in, d_hid, d_out = model.d_in, model.d_hid, model.d_out
        for r in range(d_hid):
            row_v = vel_w1[r]
            row_g = G1[r]
            row_w = W1[r]
            for k in range(d_in):
                v = mu * row_v[k] - lr * (row_g[k] + wd * row_w[k])
                row_v[k] = v
                row_w[k] += v
            vel_b1[r] = mu * vel_b1[r] - lr * gb1[r]
            b1[r] += vel_b1[r]
        for r in range(d_out):
            row_v = vel_w2[r]
            row_g = G2[r]
            row_w = W2[r]
            for k in range(d_hid):
                v = mu * row_v[k] - lr * (row_g[k] + wd * row_w[k])
                row_v[k] = v
                row_w[k] += v
            vel_b2[r] = mu * vel_b2[r] - lr * gb2[r]
            b2[r] += vel_b2[r]

        if step % max(1, budget.steps // 20) == 0 or step == budget.steps - 1:
            records.append(
                StepRecord(
                    step=step,
                    loss=out.total,
                    grad_norm=norm,
                    share=out.share,
                )
            )

    trace = TrainTrace(
        spec_id=spec.id,
        round_index=round_index,
        records=tuple(records),
        loss_start=records[0].loss if records else 0.0,
        loss_end=records[-1].loss if records else 0.0,
        max_grad_norm=max_norm,
        clip_hits=clip_hits,
        init_digest=init_digest,
    )
    return model, trace
