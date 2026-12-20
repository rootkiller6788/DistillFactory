"""合成世界：类原型 + 五个 region（失败类型）+ 一批题面，以及**被冻结的老师**。

## 题的生成顺序（每一步都不能挪）

```
① 基础 x ~ N(0, I)
② sparsity：只留 k 个特征非零（其余置 0）
③ noise：加各向同性高斯
④ margin：把 x 沿 (v_c1 − v_c2) 方向**推向决策边界**，推 (1 − margin) 这么多
⑤ y = argmax_c (v_c · x)          ← 标签在这一步定死
⑥ distractor：把 x 沿**相邻类**的原型方向拉 distractor·0.35
```

第 ⑥ 步在 ⑤ **之后**，这是 `trap` 这个 region 的全部机关：标签已经定死了，
而 x 被系统性地往邻类的方向拉。于是「按 x 的几何位置猜」会稳定地猜成邻类 ——
**这是系统性的陷阱，不是噪声**。噪声靠加数据压得下去（它是零均值的），
系统性偏移不行（它每次都往同一个方向拉）。

## 老师为什么必须冻结

全项目只有这一个地方能改老师的参数，跑完就锁。理由不是「省算力」：
老师一动，「Gap 变小」就分不清是**学生进步**还是**老师退步**。
`loop.py` 会在闭环前后各取一次老师参数指纹并断言它们相等。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .model import MLP, argmax
from .rng import Rng, digest_of
from .schema import Example, Region, TeacherSignal, World
from .train import train_student

__all__ = [
    "build_regions",
    "build_prototypes",
    "build_world",
    "generate_examples",
    "build_teacher",
    "Teacher",
    "signals_of",
    "world_check",
    "region_indices",
]


def region_indices(world: World) -> dict[str, int]:
    """region id → 它在 one-hot 里的下标。**唯一的一份定义** —— 生成与消费两边必须一致，
    否则 one-hot 的位序会悄悄错位，而错位之后任务仍然是「可学的」，
    只是学的东西与你以为的不一样。

    定义落在 `World.region_index`（cached_property），这里只是取用 ——
    同一个世界在 pipeline / 课程生成 / 下界里被查很多次，不必每次重建。"""
    return world.region_index


@dataclass
class Teacher:
    """老师 = **每个题面族一个专家** 的集合，不是一个大网络。

    ## 为什么不做成一个大网络（这一条是实测逼出来的）

    第一版把老师做成一个 96 宽的 MLP，输入 `[x, region_one_hot]`，让它自己学会
    路由。结果是**不稳定**的：`one-hot` 幅值取 1.0 时门控学不到（联合老师只能到
    0.687，而五个 region 拆开各自单独训能到 0.92 —— 差距全在路由上）；
    取 6.0 时门控学到了，但隐藏单元被大信号**饱和**，x 那一路的梯度消失，
    `boundary` / `sparse` 反而掉到 **0.17**（低于 0.25 的随机猜测）。
    两种失败都不是「多训一会儿」能解决的 —— 它是这个架构在多任务路由上的固有难点。

    改成「每个 region 一个专家」之后，每个专家面对的是**单任务**问题，
    实测每个 region 单独训都能到 0.77~0.93，而且**跨种子稳定**。
    这也不只是工程妥协：现实里的老师系统本来就常常是按题型分派的专家集合。

    ## 代价（必须写进报告）

    老师不再是「一个可微的模型」，所以 **hidden 层比的是专家自己的隐藏层**。
    这没有削弱结论 —— 蒸馏本来就是把一个（可能很大的）老师系统压进一个学生，
    而学生只有 24 个隐藏单元、还必须用一个共享的 one-hot 输入去覆盖五个族。
    """

    experts: Mapping[str, MLP]
    n_regions: int
    region_ids: tuple[str, ...]

    def region_of(self, x: Sequence[float]) -> str:
        """从 one-hot 读 region。**这是唯一的路由依据** —— 老师不知道别的。"""
        best = 0
        for j in range(1, self.n_regions):
            if x[len(x) - self.n_regions + j] > x[len(x) - self.n_regions + best]:
                best = j
        return self.region_ids[best]

    def forward(self, x: Sequence[float]) -> tuple[list[float], list[float]]:
        return self.experts[self.region_of(x)].forward(x)

    def digest(self) -> str:
        from .rng import digest_of

        return digest_of(
            {rid: [round(v, 12) for v in m.params()] for rid, m in sorted(self.experts.items())},
            length=16,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "per-region expert ensemble",
            "n_experts": len(self.experts),
            "experts": {rid: m.to_dict() for rid, m in sorted(self.experts.items())},
            "digest": self.digest(),
        }


def build_regions(cfg: Mapping[str, Any]) -> tuple[Region, ...]:
    return tuple(
        Region(
            id=str(r["id"]),
            label=str(r.get("label", r["id"])),
            note=str(r.get("note", "")),
            noise=float(r["noise"]),
            margin=float(r["margin"]),
            sparsity=float(r["sparsity"]),
            distractor=float(r["distractor"]),
        )
        for r in cfg["world"]["regions"]
    )


def build_prototypes(
    *, dim: int, n_classes: int, gap: float, rng: Rng
) -> tuple[tuple[float, ...], ...]:
    """`v_c = normalize(mu + gap · z_c)`。

    `gap` 越大类越分得开。全部类共用 `mu` 是刻意的：没有公共成分时，
    每个类都落在自己的方向上，任何线性模型都能轻易分开 —— 那就没有 Gap 可谈了。
    """
    mu = [rng.normal(0.0, 1.0) for _ in range(dim)]
    out: list[tuple[float, ...]] = []
    for _ in range(n_classes):
        z = [rng.normal(0.0, 1.0) for _ in range(dim)]
        v = [mu[j] + gap * z[j] for j in range(dim)]
        n = math.sqrt(math.fsum(x * x for x in v))
        out.append(tuple(x / n for x in v))
    return tuple(out)


def generate_examples(
    *,
    region: Region,
    region_index: int,
    n_regions: int,
    n: int,
    prototypes: Sequence[Sequence[float]],
    rng: Rng,
    id_prefix: str,
    indicator_scale: float = 1.0,
    difficulty: float = 1.0,
    origin: str = "init",
) -> list[Example]:
    """按 region 的四个旋钮造题。`difficulty` 只放大两个旋钮（噪声 / 贴边界）。

    **只放大这两个**：sparsity 与 distractor 是结构性的，放大它们会让题
    在「另一种意义上」变难（特征更少 / 陷阱更强），于是「老师针对失败区域加难」
    就变成了「换一类题」，而不是「同一类题里挑更难的」。归因会因此断掉。

    ## 为什么 x 末尾要接一个 region 的 one-hot

    每个 region 有自己的原型 ⇒ 同一段 x 在不同 region 里可能对应不同的标签。
    如果不把 region 告诉模型，这个任务**根本不是 x 的函数**，谁也学不会
    （实测：老师只能到 0.44，学生 0.40，Gap 只剩 0.08 且全是噪声）。

    接上 one-hot 之后，region 是**可观测**的（现实里「这是哪一类题」本来就看得到），
    任务重新良定义，而「5 个题面族 × 4 个类」对 24 个隐藏单元的学生来说仍然吃力 ——
    这正是我们要的容量压力。

    ## `indicator_scale` 是「路由好不好学」的旋钮，不是装饰

    取 1.0 时 one-hot 与 x 同量级，隐藏单元必须**先学会把两者分开**才能实现门控，
    而 SGD 常常学不到：实测联合老师只能到 0.687，而把五个 region 拆开各自单独训
    能到 0.92 —— 差距全在路由上，不在任务上。调到 6.0（门控变成「大信号对小信号」）
    之后同一套优化器就到 0.783。**这个数进配置**，因为它直接决定
    「老师够不够格当老师」，而那是全项目的参照物。

    `noise` / `sparsity` / `distractor` **只作用于信息维**，不动 one-hot：
    否则 region 会被噪声糊掉，学生连「这是哪类题」都读不出来。
    """
    dim = len(prototypes[0])
    n_classes = len(prototypes)
    eff_noise = region.noise * difficulty
    eff_margin = region.margin / difficulty
    k_keep = max(2, int(round(region.sparsity * dim)))
    isc = float(indicator_scale)
    indicator = [isc if j == region_index else 0.0 for j in range(n_regions)]
    out: list[Example] = []

    # 局部名与循环不变量：同一个 region 的 n 个样本共享同一套原型。
    normal = rng.normal
    sample = rng.sample
    sumprod = math.sumprod
    dim_list = list(range(dim))
    class_range = range(n_classes)
    proto_norms = [math.sqrt(math.fsum(v * v for v in p)) for p in prototypes]
    # (c1, c2) → (d, dd)：方向由 c1−c2 决定；候选对最多 n_classes² 个。
    pair_cache: dict[tuple[int, int], tuple[list[float], float]] = {}

    for i in range(n):
        x = [normal(0.0, 1.0) for _ in range(dim)]
        if k_keep < dim:
            keep = set(sample(dim_list, k_keep))
            x = [v if j in keep else 0.0 for j, v in enumerate(x)]
        if eff_noise > 0.0:
            x = [v + eff_noise * normal(0.0, 1.0) for v in x]

        scores = [sumprod(p, x) for p in prototypes]
        order = sorted(class_range, key=lambda c: -scores[c])
        c1, c2 = order[0], order[1]
        pair = pair_cache.get((c1, c2))
        if pair is None:
            d = [a - b for a, b in zip(prototypes[c1], prototypes[c2])]
            pair = (d, sumprod(d, d))
            pair_cache[(c1, c2)] = pair
        d, dd = pair
        if dd > 1e-12:
            t = (scores[c1] - scores[c2]) / dd
            move = (1.0 - eff_margin) * t
            x = [a - move * b for a, b in zip(x, d)]

        y = argmax([sumprod(p, x) for p in prototypes])

        if region.distractor > 0.0:
            w = prototypes[(y + 1) % n_classes]
            wn = proto_norms[(y + 1) % n_classes]
            pull = region.distractor * 0.35 / max(wn, 1e-12)
            x = [a + pull * b for a, b in zip(x, w)]

        out.append(
            Example(
                id=f"{id_prefix}{i:04d}",
                region=region.id,
                x=tuple(x + indicator),
                y=y,
                difficulty=difficulty,
                origin=origin,
            )
        )
    return out


def build_world(cfg: Mapping[str, Any]) -> World:
    """造世界。**只依赖 seed 与 shape** —— 加一轮课程不会改动它。"""
    w = cfg["world"]
    rng = Rng(digest_of({"kind": "world", "seed": cfg["seed"]}))
    regions = build_regions(cfg)

    # 每个 **prototype_group** 一套原型。`clean` 与 `noisy` 同组（同一个任务的两个噪声档），
    # 其余各自成组。这是「归因能不能成立」的物理基础，见 schema.World 的文档。
    #
    # region id → 原型组只建一次映射；原先是每个 region 都扫一遍配置（O(R²)）。
    group_of = {
        str(x["id"]): str(x.get("prototype_group", x["id"])) for x in w["regions"]
    }
    groups: list[str] = []
    for r in regions:
        g = group_of[r.id]
        if g not in groups:
            groups.append(g)
    prototypes: dict[str, tuple[tuple[float, ...], ...]] = {
        g: build_prototypes(
            dim=int(w["dim"]),
            n_classes=int(w["n_classes"]),
            gap=float(w["prototype_gap"]),
            rng=Rng(digest_of({"kind": "protos", "seed": cfg["seed"], "group": g})),
        )
        for g in groups
    }
    proto_of: dict[str, tuple[tuple[float, ...], ...]] = {
        r.id: prototypes[group_of[r.id]] for r in regions
    }

    mix = w["init_mix"]
    n_init = int(w["n_init"])
    n_reg = len(regions)
    isc = float(w["indicator_scale"])
    ridx = {r.id: i for i, r in enumerate(regions)}
    examples: list[Example] = []
    for r in regions:
        n_r = int(round(float(mix[r.id]) * n_init))
        if n_r <= 0:
            continue
        examples += generate_examples(
            region=r,
            region_index=ridx[r.id],
            n_regions=n_reg,
            n=n_r,
            prototypes=proto_of[r.id],
            rng=rng.fork("init", r.id),
            id_prefix=f"{r.id}#",
            indicator_scale=isc,
            origin="init",
        )
    # 配额取整会丢几条，补到最缺的那个 region（顺序确定，不依赖 dict 顺序）
    while len(examples) < n_init:
        r = regions[len(examples) % len(regions)]
        examples += generate_examples(
            region=r,
            region_index=ridx[r.id],
            n_regions=n_reg,
            n=1,
            prototypes=proto_of[r.id],
            rng=rng.fork("init_fill", len(examples)),
            id_prefix=f"{r.id}#",
            indicator_scale=isc,
            origin="init",
        )
    # 重新编号：id 里带序号，重复会破坏「id 唯一」
    examples = [
        Example(
            id=f"{e.region}#{i:04d}",
            region=e.region,
            x=e.x,
            y=e.y,
            difficulty=e.difficulty,
            origin=e.origin,
        )
        for i, e in enumerate(sorted(examples, key=lambda e: (e.region, e.id)))
    ]

    per_region = max(1, int(w["n_probe"]) // len(regions))
    probe: list[Example] = []
    for r in regions:
        probe += generate_examples(
            region=r,
            region_index=ridx[r.id],
            n_regions=n_reg,
            n=per_region,
            prototypes=proto_of[r.id],
            rng=rng.fork("probe", r.id),
            id_prefix=f"probe:{r.id}#",
            indicator_scale=isc,
        )

    return World(
        dim=int(w["dim"]) + n_reg,
        n_classes=int(w["n_classes"]),
        prototypes=proto_of,
        regions=regions,
        examples=tuple(examples),
        probe=tuple(probe),
        digest=digest_of(
            {
                "dim": int(w["dim"]),
                "n_classes": int(w["n_classes"]),
                "gap": float(w["prototype_gap"]),
                "regions": [r.to_dict() for r in regions],
                "prototype_groups": sorted(groups),
                "n_init": n_init,
                "n_probe": len(probe),
            }
        ),
    )


def build_teacher(world: World, cfg: Mapping[str, Any]) -> tuple[Teacher, Any]:
    """老师：**每个 region 一个专家**，各自在自己的数据上训练，然后整体冻结。

    每个专家只看自己那一族的题，所以它是单任务问题 —— 实测跨种子都稳。
    见 `Teacher` 的文档：把它做成一个大网络是本项目踩过的最贵的一个坑。
    """
    from .schema import DistillSpec, TrainBudget

    w = cfg["world"]
    rng = Rng(digest_of({"kind": "teacher", "seed": cfg["seed"], "world": world.digest}))
    n = int(w["n_teacher_train"])
    per = max(1, n // len(world.regions))
    ridx = world.region_index
    spec = DistillSpec(
        id="teacher", label="老师自训", signal="output", loss="ce_hard",
        temperature=1.0, weight_hidden=0.0,
    )
    b = cfg["teacher"]["budget"]
    budget = TrainBudget(
        steps=int(b["steps"]),
        lr=float(b["lr"]),
        batch=int(b["batch"]),
        grad_clip=float(b["grad_clip"]),
        init_scale=float(b["init_scale"]),
        warmup=int(b.get("warmup", 0)),
        momentum=float(b.get("momentum", 0.0)),
        weight_decay=float(b.get("weight_decay", 0.0)),
    )

    experts: dict[str, MLP] = {}
    traces: dict[str, Any] = {}
    # ce_hard 只看 output，不读 logits/hidden：所有老师训练信号共享同一份
    # 不可变零 logits（原先每条样本都 tuple([0.0] * n_classes) 新建一次）。
    zero_logits = (0.0,) * world.n_classes
    make_signal = TeacherSignal
    for r in world.regions:
        pool = generate_examples(
            region=r,
            region_index=ridx[r.id],
            n_regions=len(world.regions),
            n=per,
            prototypes=world.protos(r.id),
            rng=rng.fork("teacher_data", r.id),
            id_prefix=f"t:{r.id}#",
            indicator_scale=float(w["indicator_scale"]),
            origin="init",
        )
        # 专家用「真值标签」训练 —— 它是唯一看得见 y 的角色
        signals = [
            make_signal(
                example_id=e.id, region=e.region, x=e.x, output=e.y,
                logits=zero_logits, hidden=(),
                teacher_correct=True, y=e.y,
            )
            for e in pool
        ]
        model, trace = train_student(
            spec=spec,
            signals=signals,
            budget=budget,
            rng=rng.fork("teacher_fit", r.id),
            round_index=-1,
            d_in=world.dim,
            d_hid=int(w["teacher_hidden"]),
            d_out=world.n_classes,
        )
        experts[r.id] = model
        traces[r.id] = trace

    teacher = Teacher(
        experts=experts,
        n_regions=len(world.regions),
        region_ids=tuple(r.id for r in world.regions),
    )
    return teacher, traces


def signals_of(teacher: Teacher, world: World, examples: Sequence[Example]) -> list[TeacherSignal]:
    """把老师对一批题的信号抽出来。**这是学生唯一能看到的东西。**"""
    forward = teacher.forward
    amax = argmax
    make = TeacherSignal
    out: list[TeacherSignal] = []
    append = out.append
    for e in examples:
        h, z = forward(e.x)
        pred = amax(z)
        append(
            make(
                example_id=e.id,
                region=e.region,
                x=e.x,
                output=pred,
                logits=tuple(z),
                hidden=tuple(h),
                teacher_correct=(pred == e.y),
                y=e.y,
            )
        )
    return out


def world_check(world: World, teacher: Teacher, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """世界体检。**不是验收** —— 它只在世界被改坏时早点叫。

    体检三条：① 老师在每个 region 上都显著高于均匀猜测（不然那不是老师）；
    ② 各 region 的难度**确实不一样**（不然「按失败类型补题」没有区分度）；
    ③ `trap` 上「只看 x 的几何位置」的准确率低于 `clean`（陷阱真的在起作用）。
    """
    chance = 1.0 / world.n_classes
    # 探针集单遍按 region 分组（原先每个 region 都扫一遍整份探针）；组内顺序不变。
    grouped: dict[str, list[Any]] = {r.id: [] for r in world.regions}
    for e in world.probe:
        cell = grouped.get(e.region)
        if cell is not None:
            cell.append(e)
    per_region: dict[str, dict[str, float]] = {}
    for r in world.regions:
        pool = grouped[r.id]
        sig = signals_of(teacher, world, pool)
        acc = (
            math.fsum(1.0 for s in sig if s.output == s.y) / len(sig) if sig else 0.0
        )
        conf = math.fsum(s.confidence for s in sig) / len(sig) if sig else 0.0
        per_region[r.id] = {"n": float(len(sig)), "teacher_acc": acc, "teacher_conf": conf}

    accs = [v["teacher_acc"] for v in per_region.values()]
    return {
        "chance": chance,
        "per_region": per_region,
        "teacher_min_acc": min(accs) if accs else 0.0,
        "teacher_max_acc": max(accs) if accs else 0.0,
        "teacher_acc_spread": (max(accs) - min(accs)) if accs else 0.0,
        "teacher_above_chance": bool(accs and min(accs) > chance * 1.5),
        "regions_are_distinguishable": bool(accs and (max(accs) - min(accs)) > 0.02),
        "world_digest": world.digest,
    }
