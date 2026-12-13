"""三个蒸馏目标。**声明 → 可执行** 的那一步在这里。

## 三层到底差在哪

| 层 | 老师给的信号 | 损失 | 学生要多学的东西 |
| --- | --- | --- | --- |
| `output` | 最终类号（one-hot） | 硬标签交叉熵 | 只有「答案对不对」 |
| `logit` | 整个分布 | 带温度的 KL | **类间相似度**（暗知识） |
| `hidden` | 分布 + 隐藏表征 | KL + 关系式表征匹配 | 内部几何 |

## 两个非平凡的数学决定

### 1. 带温度的 KL，梯度是 `T·(p_s − p_t)`

`loss = T² · KL(p_t ‖ p_s)`，其中 `p = softmax(z/T)`。链式法则走一遍：

```
∂/∂z_s [ T² · Σ_k p_t_k · (log p_t_k − log p_s_k) ]
  = −T² · Σ_k p_t_k · ∂log p_s_k/∂z_s
  = −T² · Σ_k p_t_k · (1/T)·(δ_kj − p_s_j)
  = T · (p_s_j − p_t_j)
```

`T²` 是 Hinton 的约定，为了让「温度改大」不改变梯度的量级 —— 少了它，
换温度就等价于换学习率，于是「温度有没有用」这个消融测的是别的东西。

### 2. hidden 层**不能**逐坐标匹配 —— 维度就不一样

学生的隐藏宽度是 6，老师是 24。`MSE(h_s, h_t)` 根本写不出来。
本项目给两条路，而**哪条更好是一个实测问题**（见 README 附录 B）：

- `kl_soft_relational`（默认）：比**关系**，不比坐标。
  把两边各自按行归一化成单位向量，算 Gram 矩阵 `G = ŝ ŝᵀ`，再比 `‖G_s − G_t‖²`。
  它问的是「这 n 个样本在这两套表征里的**相对位置**像不像」。
  维度无关，也不需要任何投影矩阵。
- `kl_soft_projected`（消融）：固定一个**随机**投影 `P: m_s → m_t`，比 `‖P ŝ − t̂‖²`。
  这是「随手找一条路把维度对齐」的做法，用来验证关系式匹配**不是随便就能赢**。

两条路的梯度都穿过**行归一化**，所以 `∂/∂h` 里都带着
`(I − ŝŝᵀ)/‖h‖` 这一项 —— 漏掉它，梯度会把隐藏向量推向无穷大方向
（损失照样在降，因为方向已经无关了）。

## 3. 上游梯度的口径：**按 batch 求和，不按 batch 平均**

`parts[k]` 是 batch 平均意义下的分量，而 `dlogits` / `dhidden` 是**未平均**的
（`train.py` 累加之后统一 `acc.scale(1/m)`）。

这条口径必须两个上游梯度**同时**遵守，否则声明的权重会静默失真：
`soft_kl` 每条样本只贡献自己那一项，天然满足；`parts["relational"]` 是 Gram 上的
平均，它的 `∂/∂h_i` 已经是 batch 级导数，**必须再乘 `n`** 才回到同一条口径。
漏掉它，`weight_hidden` 会静默地变成 `weight_hidden / batch`。
详见 `compute_loss` 结尾那段注释与 `acceptance.relational_gradient`。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from operator import mul, sub
from typing import Any, Mapping, Sequence

from .model import MLP, log_softmax
from .rng import Rng
from .schema import DistillSpec, TeacherSignal

__all__ = [
    "LossOut",
    "compile_spec",
    "compute_loss",
    "loss_kinds_of",
    "projection_matrix",
    "batch_loss",
]


@dataclass(frozen=True)
class LossOut:
    """一个 batch 的损失，**含每个分量的贡献**。

    `parts` 不是装饰：报告里那张「声明了什么 vs 实际在优化什么」的对账表就是它。
    没有它，`weight_hidden=0.6` 到底占了多少梯度是说不出来的。
    """

    total: float
    parts: Mapping[str, float]
    #: 每个分支都会逐条填满；声明成 Sequence 是因为初始化时是空元组。
    dlogits: list[Sequence[float]]
    #: 无 hidden 项时是同一份不可变零行的 n 个引用（见 `compute_loss`）。
    dhidden: list[Sequence[float]]

    @property
    def share(self) -> dict[str, float]:
        tot = math.fsum(abs(v) for v in self.parts.values())
        if tot <= 1e-15:
            return {k: 0.0 for k in self.parts}
        return {k: abs(v) / tot for k, v in self.parts.items()}


def compile_spec(raw: Mapping[str, Any]) -> DistillSpec:
    """声明 → 可执行。**只按字段取值，不看 `id`。**"""
    return DistillSpec(
        id=str(raw["id"]),
        label=str(raw.get("label", raw["id"])),
        signal=str(raw["signal"]),
        loss=str(raw["loss"]),
        temperature=float(raw.get("temperature", 1.0)),
        weight_hidden=float(raw.get("weight_hidden", 0.0)),
        note=str(raw.get("note", "")),
    )


def loss_kinds_of(spec: DistillSpec) -> tuple[str, ...]:
    """这个声明实际会打开哪几项损失。"""
    if spec.loss == "ce_hard":
        return ("hard_ce",)
    if spec.loss == "kl_soft":
        return ("soft_kl",)
    if spec.loss == "kl_soft_relational":
        return ("soft_kl", "relational")
    if spec.loss == "kl_soft_projected":
        return ("soft_kl", "projected")
    raise ValueError(f"未知的 loss：{spec.loss}")


def projection_matrix(
    d_from: int, d_to: int, *, rng: Rng, scale: float = 1.0
) -> list[list[float]]:
    """固定随机投影 `(d_to, d_from)`，缩放到 `1/sqrt(d_from)`。

    随机而不是学出来的：学一个投影就等于往学生里塞参数，
    「hidden 蒸馏比 logit 蒸馏多了什么」就说不清了。固定投影的代价是
    它把大部分方向随机化掉了 —— 这正是这个消融要证明的事。
    """
    g = scale / math.sqrt(d_from)
    return [[rng.normal(0.0, g) for _ in range(d_from)] for _ in range(d_to)]


# ------------------------------------------------------------------ 各项损失


def _log_softmax_and_probs(z: Sequence[float]) -> tuple[list[float], list[float]]:
    """一次 max / exp / fsum 同时给出 `log_softmax(z)` 与 `softmax(z)`。

    `soft_kl` 既要 log 概率（算 KL）又要概率（算 ∂/∂logits）。分开调
    `log_softmax` 与 `softmax` 会把 max、exp 列表、fsum 各做两遍。
    这里的两次输出与两个原函数**逐位相同**：二者用的是同一个 `max(z)` 与
    同一个 `fsum(exp(v−m))`，只是一个取 `v−m−log(s)`、一个取 `e/s`。
    """
    m = max(z)
    ex = [math.exp(v - m) for v in z]
    s = math.fsum(ex)
    log_s = math.log(s)
    return [v - m - log_s for v in z], [v / s for v in ex]


def _row_norm(v: Sequence[float]) -> float:
    # `map(mul, v, v)` 与 `x*x for x in v` 是同一组乘积；fsum 精确求和，
    # 所以逐位相同，但迭代在 C 层完成。
    return math.sqrt(math.fsum(map(mul, v, v)))


def _unit(v: Sequence[float]) -> tuple[list[float], float]:
    n = _row_norm(v)
    if n <= 1e-12:
        return list(v), 1e-12
    return [x / n for x in v], n


def _gram(us: Sequence[Sequence[float]]) -> list[list[float]]:
    """`G = u·uᵀ`。Gram 对称，只算上三角再镜像 —— 与逐项重算**逐位相同**
    （`sumprod(us[j], us[i])` 与镜像位置的原式是同一个浮点数），省掉一半内积。"""
    n = len(us)
    g = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ui = us[i]
        gi = g[i]
        for j in range(i, n):
            v = math.sumprod(ui, us[j])
            gi[j] = v
            g[j][i] = v
    return g


def _through_norm(u: Sequence[float], du: Sequence[float], n: float) -> list[float]:
    """把「对单位向量 `u` 的梯度」变回「对原始向量 `h` 的梯度」。

    `u = h/‖h‖` ⇒ `∂h = (∂u − u·(u·∂u)) / ‖h‖`。第二项不能省 ——
    省掉它，梯度会把 `h` 沿着自身方向越推越长，而损失**照样在降**（因为方向已经无关）。
    """
    proj = math.fsum(map(mul, u, du))
    return [(du[i] - u[i] * proj) / n for i in range(len(u))]


# ------------------------------------------------------------------ 主入口


def compute_loss(
    spec: DistillSpec,
    signals: Sequence[TeacherSignal],
    hs: Sequence[Sequence[float]],
    logits: Sequence[Sequence[float]],
    *,
    proj: Sequence[Sequence[float]] | None = None,
) -> LossOut:
    """给定一个 batch 的（老师信号，学生的 h / logits），算出损失与两个上游梯度。"""
    n = len(signals)
    if n == 0:
        raise ValueError("空 batch 没有损失可言")
    d_hid = len(hs[0])
    d_out = len(logits[0])

    kinds = loss_kinds_of(spec)
    has_hidden = "relational" in kinds or "projected" in kinds

    parts: dict[str, float] = {}
    # 每一种 loss 都必然含 hard_ce 或 soft_kl（见 `loss_kinds_of`），两条分支
    # 都会逐条填满 dlogits —— 先分配 n 个空元组即可，不必先写 n×d_out 个 0.0。
    dlogits: list[Sequence[float]] = [()] * n
    # 没有 hidden 项时，整批 hidden 梯度恒为 0：所有样本共享**同一个不可变零行**。
    # 早先每个 batch 都分配 n×d_hid 个 0.0，最后再逐项乘 weight_hidden·n
    # （此时恒为 0）—— 对 output / logit 两层这两步都是纯浪费。
    dhidden: list[Sequence[float]] = (
        [[0.0] * d_hid for _ in range(n)]
        if has_hidden
        else [(0.0,) * d_hid] * n
    )
    T = spec.temperature

    # ---- 硬标签交叉熵（output 层）
    if "hard_ce" in kinds:
        tot = 0.0
        for i, s in enumerate(signals):
            z = logits[i]
            ls = log_softmax(z)
            tot += -ls[s.output]
            p = [math.exp(v) for v in ls]
            p[s.output] -= 1.0
            dlogits[i] = p
        parts["hard_ce"] = tot / n

    # ---- 带温度的软标签 KL（logit / hidden 层共用）
    if "soft_kl" in kinds:
        tot = 0.0
        for i, s in enumerate(signals):
            zt = [v / T for v in s.logits]
            zs = [v / T for v in logits[i]]
            lp, pt = _log_softmax_and_probs(zt)
            lq, ps = _log_softmax_and_probs(zs)
            # map 链在 C 层迭代：先并行算 exp(lp) 与 (lp−lq)，再逐项相乘。
            # 乘积集合与 fsum 的精确求和都不变，逐位相同。
            tot += math.fsum(map(mul, map(math.exp, lp), map(sub, lp, lq)))
            dlogits[i] = [(a - b) * T for a, b in zip(ps, pt)]
        parts["soft_kl"] = T * T * tot / n

    # ---- 关系式表征匹配（hidden 层）
    if "relational" in kinds:
        us: list[list[float]] = []
        ns: list[float] = []
        ut: list[list[float]] = []
        for i, s in enumerate(signals):
            u, nn = _unit(hs[i])
            us.append(u)
            ns.append(nn)
            ut.append(s.hidden_unit)
        gs = _gram(us)
        gt = _gram(ut)
        scale = 1.0 / (n * n)
        e = [[2.0 * scale * (gs[i][j] - gt[i][j]) for j in range(n)] for i in range(n)]
        # 物化成列表再交给 fsum：fsum 不必逐项驱动生成器，n² 项时约快一成。
        # 表达式保持 `**2` 而不是 `x*x` —— 大值时 libm 的 pow 与乘法可能差
        # 1 ulp，这一行要的是逐位不变（见 `_gram` 的对称性同理）。
        parts["relational"] = math.fsum(
            [(gs[i][j] - gt[i][j]) ** 2 for i in range(n) for j in range(n)]
        ) * scale
        # dL/du = (E + Eᵀ) u
        #
        # `gs` / `gt` 都是 Gram 矩阵（对称），因此 `e` 也对称，
        # `e[i][j] + e[j][i]` 恒等于 `2.0 * e[i][j]` —— IEEE 下 x+x 与 2·x
        # 都是精确运算，这不是近似。于是 (E + Eᵀ)u 退化成 2·E·u：
        # 先按列转置 `us`，每行只做 d_hid 次 C 层的 `sumprod`，
        # 而不是 n·d_hid 次 Python 层生成器求和。`fsum` 精确且与顺序无关，
        # 乘积集合与原式完全相同，所以结果逐位相同。
        us_t = list(zip(*us))
        for i in range(n):
            row = [2.0 * e[i][j] for j in range(n)]
            du = [math.fsum(map(mul, row, us_t[k])) for k in range(d_hid)]
            dhidden[i] = _through_norm(us[i], du, ns[i])

    # ---- 固定随机投影匹配（消融）
    if "projected" in kinds:
        if proj is None:
            raise ValueError("kl_soft_projected 需要一个投影矩阵，但没有传进来")
        d_to = len(proj)
        # 投影矩阵按列读：`proj_t[k]` 是第 k 个输入维在所有输出维上的权重。
        # 转置一次，内层就能走 `map(mul, 列, diff)` —— C 层迭代，替掉
        # d_hid 次 Python 层生成器求和。fsum 精确且与顺序无关，乘积集合相同，
        # 所以结果逐位相同。
        proj_t = list(zip(*proj))
        tot = 0.0
        for i, s in enumerate(signals):
            u, nn = _unit(hs[i])
            t = s.hidden_unit
            ph = [math.sumprod(proj[j], u) for j in range(d_to)]
            diff = [ph[j] - t[j] for j in range(d_to)]
            tot += math.fsum(map(mul, diff, diff))
            # dL/du = (2/n) Pᵀ(Pu − t)
            du = [
                (2.0 / n) * math.fsum(map(mul, proj_t[k], diff))
                for k in range(d_hid)
            ]
            dhidden[i] = _through_norm(u, du, nn)
        parts["projected"] = tot / n

    # ---- 合成：hidden 项的权重来自声明
    #
    # 口径（**全模块唯一一条，两个上游梯度都必须遵守**）：
    #   `parts[k]` 是 **batch 平均**意义下的损失分量；
    #   而 `dlogits` / `dhidden` 是 **未平均**的、按 batch 求和口径的梯度 ——
    #   因为 `train.py` 在累加完之后做 `acc.scale(1/m)`。
    #
    # soft_kl / hard_ce 天然满足这条：每条样本只贡献自己那一项，Σ_i 之后
    # 正好是 `m × ∂(平均损失)/∂θ`。
    #
    # **hidden 项不满足。** `parts["relational"]` 是 Gram 矩阵上的平均，
    # 它的 `∂/∂h_i` 已经是 **batch 级**的导数（`dhidden[i]` 里含对全部 j 的求和），
    # 再让 `train.py` 除一次 m 就**多除了一个 batch 大小**。
    #
    # 漏掉这个 m 的后果：不报错、不改变 loss 的形状、不改变收敛的样子，
    # 只是让声明的 `weight_hidden` **静默地**变成 `weight_hidden / batch`
    # （batch=40 时差 40 倍）。抓出它的是 `acceptance.relational_gradient`
    # 那条有限差分 —— `kl_soft` 的 `dhidden` 恒为 0，W1 那条路只有它验得到。
    # 这与「`sample_indices` 写错让训练永远只看前 k 条」是同一类 bug：
    # **设计好的机制静默失效，而所有外部指标都还正常。**
    total = 0.0
    for k, v in parts.items():
        if k in ("relational", "projected"):
            total += spec.weight_hidden * v
        else:
            total += v
    if has_hidden:
        factor = spec.weight_hidden * n
        for i in range(n):
            row = dhidden[i]
            for k in range(d_hid):
                row[k] *= factor
    return LossOut(total=total, parts=parts, dlogits=dlogits, dhidden=dhidden)


def batch_loss(
    model: MLP,
    spec: DistillSpec,
    signals: Sequence[TeacherSignal],
    *,
    proj: Sequence[Sequence[float]] | None = None,
) -> LossOut:
    xs = [s.x for s in signals]
    hs, logits = model.forward_batch(xs)
    return compute_loss(spec, signals, hs, logits, proj=proj)
