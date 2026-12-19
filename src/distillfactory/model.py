"""两层 MLP + 手写前向反向。**唯一的一份数值引擎。**

零第三方依赖不等于只能写三重循环。本模块的两条性能纪律（照抄 `ArchitectureFactory`
实测出来的结论）：

1. **内积一律走 `math.sumprod`**（CPython 3.12 起的 C 实现）。实测比手写 `for` 循环
   快 2.6×（前向）/ 2.3×（反向）。这是本项目能在一秒内跑完几十次学生训练的原因。
   代价：`requires-python >= 3.12` 变成硬要求，写进了 `pyproject.toml`。
2. **反向一起改**。只优化前向，反向会立刻变成新瓶颈（反向通常是前向的 2 倍工作量）。
   本模块的 `dW1` 用「行优先 + `sumprod`」写，没有 `g[i][j]` 这种跨行索引。

## 为什么是 `tanh` 而不是 `relu`

`tanh` 在 0 附近**处处可导**，于是「hidden 蒸馏的梯度能不能穿过隐藏层」这件事
不会因为某个隐藏单元恰好落在 kink 上而随机变化。学生只有 6 个隐藏单元，
一个单元卡在 0 上就会让那一轮的结论抖一下 —— 这种抖动会被误读成「这一轮课程没用」。
代价是梯度消失，但我们的网络只有两层、宽度 6~24，用不着担心。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .rng import Rng

__all__ = [
    "MLP",
    "GradBuffers",
    "softmax",
    "argmax",
    "log_softmax",
    "log_softmax_and_probs",
    "cross_entropy_from_logits",
    "kl_from_logits",
]


@dataclass
class GradBuffers:
    """预分配的梯度缓冲。**每步复用同一个对象**，不做任何分配。

    这四个列表的形状与 `MLP` 的参数一一对应；`zero()` 用切片整体赋值清空
    （`row[:] = [0.0] * len(row)` 在 C 层整块拷贝，比逐项赋值快得多）。
    """

    W1: list[list[float]]
    b1: list[float]
    W2: list[list[float]]
    b2: list[float]

    @staticmethod
    def like(model: "MLP") -> "GradBuffers":
        return GradBuffers(
            W1=[[0.0] * model.d_in for _ in range(model.d_hid)],
            b1=[0.0] * model.d_hid,
            W2=[[0.0] * model.d_hid for _ in range(model.d_out)],
            b2=[0.0] * model.d_out,
        )

    def zero(self) -> None:
        """每个训练 step 开头调用一次。**切片赋值**在 C 层整块拷贝，
        比逐元素 `row[i] = 0.0` 快约一倍（实测 0.0105ms → 0.0052ms）。"""
        for row in self.W1:
            row[:] = [0.0] * len(row)
        self.b1[:] = [0.0] * len(self.b1)
        for row in self.W2:
            row[:] = [0.0] * len(row)
        self.b2[:] = [0.0] * len(self.b2)

    def scale(self, s: float) -> None:
        """按 `s` 缩放全部梯度（每个 step 用于 batch 平均 / 裁剪）。

        列表推导 + 切片写回在 C 层整块完成，比逐项 `row[i] *= s` 快约 20%；
        每个元素执行的乘法完全相同，结果逐位不变。
        """
        for row in self.W1:
            row[:] = [v * s for v in row]
        self.b1[:] = [v * s for v in self.b1]
        for row in self.W2:
            row[:] = [v * s for v in row]
        self.b2[:] = [v * s for v in self.b2]


# ------------------------------------------------------------------ 数值原语


def softmax(z: Sequence[float]) -> list[float]:
    """数值稳定的 softmax。**减最大值**这一步不能省 —— 否则 logits 到 40 就会溢出。"""
    m = max(z)
    ex = [math.exp(v - m) for v in z]
    s = math.fsum(ex)
    return [v / s for v in ex]


def log_softmax(z: Sequence[float]) -> list[float]:
    m = max(z)
    s = math.log(math.fsum(math.exp(v - m) for v in z))
    return [v - m - s for v in z]


def log_softmax_and_probs(
    z: Sequence[float],
) -> tuple[list[float], list[float]]:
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


def argmax(xs: Sequence[float]) -> int:
    """最大值下标（并列取最小下标，与 `>` 比较的语义一致）。

    预测、世界生成、探针评估三处原先各写了一份同样的循环 —— 这是唯一一份。
    """
    best = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[best]:
            best = i
    return best


def cross_entropy_from_logits(logits: Sequence[float], target: int) -> float:
    ls = log_softmax(logits)
    return -ls[target]


def kl_from_logits(p_logits: Sequence[float], q_logits: Sequence[float]) -> float:
    """`KL(softmax(p) ‖ softmax(q))`，单位是 nat。"""
    lp = log_softmax(p_logits)
    lq = log_softmax(q_logits)
    p = [math.exp(v) for v in lp]
    return math.fsum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, lp, lq))


# ------------------------------------------------------------------ MLP


@dataclass
class MLP:
    """`x → tanh(W1 x + b1) → W2 h + b2`。

    参数是**行主序的 list of list**：`W1[i]` 是第 `i` 个隐藏单元的权重向量。
    这样 `sumprod(W1[i], x)` 是连续内存访问，不用转置。
    """

    d_in: int
    d_hid: int
    d_out: int
    W1: list[list[float]]
    b1: list[float]
    W2: list[list[float]]
    b2: list[float]

    # ---- 构造

    @staticmethod
    def init(
        d_in: int, d_hid: int, d_out: int, *, scale: float, rng: Rng
    ) -> "MLP":
        """He 式的缩放（`1/sqrt(fan_in)`）再乘 `scale`。

        `scale` 进配置是刻意的：初始化尺度会直接改变「学生能不能学得动」，
        把它硬编码进代码，就没有任何地方能说清「这一轮的数字是在什么初始化下得到的」。
        """
        g1 = scale / math.sqrt(d_in)
        g2 = scale / math.sqrt(d_hid)
        return MLP(
            d_in=d_in,
            d_hid=d_hid,
            d_out=d_out,
            W1=[[rng.normal(0.0, g1) for _ in range(d_in)] for _ in range(d_hid)],
            b1=[0.0] * d_hid,
            W2=[[rng.normal(0.0, g2) for _ in range(d_hid)] for _ in range(d_out)],
            b2=[0.0] * d_out,
        )

    # ---- 前向

    def hidden(self, x: Sequence[float]) -> list[float]:
        # 把 math 的函数取成局部名：这是全项目调用最密的一行（每个 batch
        # 每个样本每个隐藏单元一次），逐元素的全局属性查找会实打实地叠上去。
        sumprod = math.sumprod
        tanh = math.tanh
        return [tanh(sumprod(row, x) + b) for row, b in zip(self.W1, self.b1)]

    def logits_of_hidden(self, h: Sequence[float]) -> list[float]:
        sumprod = math.sumprod
        return [sumprod(row, h) + b for row, b in zip(self.W2, self.b2)]

    def forward(self, x: Sequence[float]) -> tuple[list[float], list[float]]:
        h = self.hidden(x)
        return h, self.logits_of_hidden(h)

    def forward_batch(
        self, xs: Sequence[Sequence[float]]
    ) -> tuple[list[list[float]], list[list[float]]]:
        hs = [self.hidden(x) for x in xs]
        return hs, [self.logits_of_hidden(h) for h in hs]

    def predict(self, x: Sequence[float]) -> int:
        _, z = self.forward(x)
        return argmax(z)

    # ---- 反向：给定 dL/dlogits 与 dL/dhidden，**累加进**预分配的梯度缓冲

    def accumulate_into(
        self,
        x: Sequence[float],
        h: Sequence[float],
        dlogits: Sequence[float],
        dhidden: Sequence[float],
        acc: "GradBuffers",
    ) -> None:
        """把一条样本的梯度**原地累加**进 `acc`。

        ## 为什么是 `into` 而不是「返回四个新列表」

        第一版每条样本都新分配 `gW1`（`d_hid × d_in` = 96×18 = **1728 个 float**）
        再让调用方逐项相加。实测这一处的分配就吃掉了整个训练 **70% 的时间** ——
        500 步的老师训练要 12 秒，其中 9 秒花在分配上。

        改成原地累加 + **列表推导式**（`zip` 在 C 层跑）之后，同样的训练降到 3 秒以内。
        零依赖不等于只能写 `for i in range(...): for j in range(...)`。

        另一个反直觉的点：`gW1[i][j] = dz[i]*x[j]` 写成双重循环**比推导式慢 4 倍**，
        因为双重循环里每次 `acc[i][j] += ...` 都要走两次下标解析 + 边界检查。
        """
        d_out = self.d_out
        d_hid = self.d_hid
        aW1, ab1, aW2, ab2 = acc.W1, acc.b1, acc.W2, acc.b2

        # dL/dh = W2^T · dlogits + dhidden
        dh = list(dhidden)
        for j in range(d_out):
            dj = dlogits[j]
            if dj == 0.0:
                continue
            row = self.W2[j]
            for k in range(d_hid):
                dh[k] += row[k] * dj

        # tanh 的导数：1 − h²（用已经算出来的 h，省一次前向）
        dz = [dh[k] * (1.0 - h[k] * h[k]) for k in range(d_hid)]

        for i in range(d_hid):
            d = dz[i]
            aW1[i] = [a + d * xj for a, xj in zip(aW1[i], x)]
            ab1[i] += d
        for j in range(d_out):
            dj = dlogits[j]
            aW2[j] = [a + dj * hk for a, hk in zip(aW2[j], h)]
            ab2[j] += dj

    def batch_grads_into(
        self,
        xs: Sequence[Sequence[float]],
        hs: Sequence[Sequence[float]],
        dlogits: Sequence[Sequence[float]],
        dhidden: Sequence[Sequence[float]],
        acc: "GradBuffers",
        *,
        scale: float = 1.0,
    ) -> None:
        """用**整个 batch** 的梯度**覆盖** `acc`（不是累加），并乘上 `scale`。

        ## 为什么按列做

        逐样本累加时，每个样本都要为 `W1` 的每一行新建一个 `d_in` 长的列表
        （`aW1[i] = [a + d*xj ...]`），而紧接着这份新列表就被丢掉。batch=40、
        `d_hid=28` 时，一个 step 光这里就是 40×28 次列表分配 —— 这是学生训练里
        最大的一块开销。

        批量版先把 batch 转置成列，再用 `math.sumprod` 一次算出一个 `(i, j)`
        的梯度：每个元素只做一次 C 层内积，**不分配中间列表**。实测同一个 batch
        的梯度累加快约 1.6 倍。

        这里每个分量都直接**写入**而不是 `+=`：调用方（`train_student`）每步
        都要一份全新的梯度，覆盖写让它连 `acc.zero()` 都省了。`scale`（训练里
        是 `1/m` 的 batch 平均）直接乘在写入值上，于是连单独的 `acc.scale(1/m)`
        遍历也省了 —— 乘法次数相同（每个元素一次），只是不再多走一遍缓冲。
        保留 `accumulate_into` 供有限差分等需要「单样本、累加对照」的调用点。

        求和顺序与逐样本累加不同（`sumprod` 用扩展精度累积），所以这是数值等价、
        不是逐位等价；确定性不受影响 —— 同样的输入仍然得到逐位相同的输出。
        """
        n = len(xs)
        d_in = self.d_in
        d_hid = self.d_hid
        d_out = self.d_out
        sumprod = math.sumprod
        fsum = math.fsum

        # dh = dhidden + W2ᵀ·dlogits；dz = dh·(1 − h²)
        w2t = list(zip(*self.W2))
        dz: list[list[float]] = []
        for b in range(n):
            dl = dlogits[b]
            dh = dhidden[b]
            dhb = [dh[k] + sumprod(w2t[k], dl) for k in range(d_hid)]
            hb = hs[b]
            dz.append([dhb[k] * (1.0 - hb[k] * hb[k]) for k in range(d_hid)])

        xcols = list(zip(*xs))
        dzcols = list(zip(*dz))
        dcols = list(zip(*dlogits))
        hcols = list(zip(*hs))

        aW1, ab1, aW2, ab2 = acc.W1, acc.b1, acc.W2, acc.b2
        for i in range(d_hid):
            row = aW1[i]
            dcol = dzcols[i]
            for j in range(d_in):
                row[j] = sumprod(dcol, xcols[j]) * scale
            ab1[i] = fsum(dcol) * scale
        for j in range(d_out):
            row = aW2[j]
            dcol = dcols[j]
            for k in range(d_hid):
                row[k] = sumprod(dcol, hcols[k]) * scale
            ab2[j] = fsum(dcol) * scale

    # ---- 参数工具

    def params(self) -> list[float]:
        """展平全部参数（进指纹用）。**顺序固定**，否则同一组权重会有两个指纹。"""
        out: list[float] = []
        for row in self.W1:
            out.extend(row)
        out.extend(self.b1)
        for row in self.W2:
            out.extend(row)
        out.extend(self.b2)
        return out

    def copy(self) -> "MLP":
        return MLP(
            d_in=self.d_in,
            d_hid=self.d_hid,
            d_out=self.d_out,
            W1=[list(r) for r in self.W1],
            b1=list(self.b1),
            W2=[list(r) for r in self.W2],
            b2=list(self.b2),
        )

    def to_dict(self) -> dict[str, Any]:
        from .rng import digest_of

        return {
            "d_in": self.d_in,
            "d_hid": self.d_hid,
            "d_out": self.d_out,
            "n_params": len(self.params()),
            "digest": digest_of([round(v, 12) for v in self.params()], length=12),
        }

    def digest(self) -> str:
        from .rng import digest_of

        return digest_of([round(v, 12) for v in self.params()], length=16)
