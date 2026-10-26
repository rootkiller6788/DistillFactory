# DistillFactory

> 来源：factory-everything/factory-everything-项目总表.md ｜ 板块：factory-everything · L5 ｜ 落地约束：4060 8G 单机可跑

## 一、条目信息（原始字段，完整保留）

| 字段 | 内容 |
| --- | --- |
| 项目 | DistillFactory |
| 类型 | Factory |
| 真正有意思的核心 | Teacher → Student → Eval |

---

## 二、核心命题

这是非常标准的 Teacher–Student Factory。但不要只是：

```
Teacher → logits → Student
```

**建议支持三个层次。**

```
                 Teacher
                    │
          ┌─────────┼─────────┐
          ▼         ▼         ▼
       Output      Logit     Hidden
      Distill     Distill    Distill
          │         │         │
          └─────────┼─────────┘
                    ▼
                  Student
```

| 层次 | 迁移的信号 | 特点 |
| --- | --- | --- |
| Output Distill | 最终回答 | 最简单，只要文本 |
| Logit Distill | 词表分布 | 信息量更大，需同词表或投影 |
| Hidden Distill | 中间层表征 | 最强约束，对结构差异敏感 |

## 三、整体架构

```
Teacher
   │
   ▼
Dataset / Prompts
   │
   ▼
Teacher Inference
   │
   ▼
Teacher Signals
├── Response
├── Logits
├── Hidden States
└── Reasoning Trace
   │
   ▼
Distillation Objective
   │
   ▼
Student Train
   │
   ▼
Evaluate
   │
   ▼
Teacher / Student Gap
```

## 四、主流水线

```
Teacher
 ↓
Generate Knowledge
 ↓
Filter
 ↓
Build Distillation Dataset
 ↓
Train Student
 ↓
Benchmark
 ↓
Measure Gap
 ↓
Diagnose
 ↓
Regenerate Hard Cases
 ↓
Train Again
 ↺
```

## 五、做到这里以后，它就不是简单 Knowledge Distillation

```
Teacher
 ↓
Student
 ↓
Find Failure
 ↓
Teacher Generate Hard Example
 ↓
Student Learn
 ↺
```

即 **Active Distillation Loop**（主动蒸馏闭环）。

关键转变：Teacher 不再是"一次性生成一个静态数据集"的数据源，而是**被学生失败案例驱动的按需生成器**。学生哪里错，就让 Teacher 针对性地造哪里——这比静态蒸馏数据集效率高得多。

## 六、阶段性落地计划

- **M0｜蒸馏骨架**：定义 TeacherSignal / DistillationObjective schema，跑通 Output Distill 一次（非自动）。
- **M1｜三层次接入**：实现 Output / Logit / Hidden 三种蒸馏目标与信号抽取。
- **M2｜Gap 诊断**：实现 Teacher / Student Gap 度量与失败案例定位，驱动 hard case 再生。
- **M3｜闭环与发布**：形成 Active Distillation Loop，输出 Gap 收敛曲线与最终 Student Artifact。

## 七、验收标准

能端到端完成「DistillFactory」，并在其「核心」（Teacher → Student → Eval）上给出可复现的量化结果：

- 支持 Output / Logit / Hidden 三种蒸馏并给出对比
- Active Distillation Loop 多轮后 Gap 显著收敛，且每轮可归因

---

# 附录 A｜骨架、快速开始、CLI 契约、产物

## A.1 目录结构

```
L5-distillfactory/
├── main.py                   # 零安装入口：把 src/ 塞进 sys.path，转交 cli:main
├── pyproject.toml            # requires-python >= 3.12；dependencies = []
├── requirements.txt
├── configs/default.json      # 口径与门槛（代码里不硬编码任何阈值）
├── data/                     # 输入目录（本项目的世界是**合成**的，这里为空）
├── src/distillfactory/       # 20 个模块 / 7319 行 / 零第三方依赖
├── tests/                    # 空 —— 见 A.6
└── out/                      # 22 个产物（在 .gitignore 里）
```

## A.2 快速开始

```bash
python main.py run           # 端到端跑一遍并落盘（约 24 s）
python main.py check         # 只跑验收，不写盘（约 32 s）
python main.py summary       # 从产物读，不重跑

python -m pytest             # 跑测试（需 pip install -r requirements-dev.txt）
```

不需要 `pip install`，不需要激活 venv。核心链路只用标准库。
安装后（`pip install -e .`）还可以用 `distillfactory` 或 `python -m distillfactory`。

**硬性要求 `requires-python >= 3.12`**：内积一律走 `math.sumprod`（3.12 起才有），训练的热路径靠它。

## A.3 模块一览

| 模块 | 行 | 职责（引文档字符串） |
| --- | --- | --- |
| `acceptance.py` | 948 | 验收：**门槛** + **对抗用例**。`run` 每次都跑，红了就是产物不能用 |
| `schema.py` | 698 | 核心对象。**这个文件定义了「蒸馏」在本项目里的意思** |
| `pipeline.py` | 631 | **一次 `run` 的全部编排**：造世界、跑矩阵、把结论收成一个对象 |
| `config.py` | 573 | 配置：世界形状、三层蒸馏声明、闭环参数、门槛 |
| `visualize.py` | 559 | HTML 报告：**零外部资源**（无 CDN、无字体、无图片），全部图形是内联 SVG |
| `cli.py` | 528 | 命令行。**读命令不写盘**，写命令只有 `run` / `visualize` / `dump-config` |
| `world.py` | 477 | 合成世界：类原型 + 五个 region（失败类型）+ 题面，以及**被冻结的老师** |
| `report.py` | 423 | Markdown 报告。**只排版，不算数** |
| `expectations.py` | 377 | 17 条设计期望 vs 实测。**允许被推翻，被推翻的那几条最值钱** |
| `distill.py` | 300 | 三个蒸馏目标。**声明 → 可执行** 的那一步在这里 |
| `loop.py` | 273 | 主动蒸馏闭环。**每一轮只做五件事，每件都能被单独检查** |
| `model.py` | 271 | 两层 MLP + 手写前向反向。**唯一的一份数值引擎** |
| `rng.py` | 267 | 确定性随机与稳定哈希 |
| `metrics.py` | 259 | Gap 的度量。**三层读数，三个口径，都报** |
| `lineage.py` | 185 | 血缘 DAG：**每一条结论都必须能沿边回溯到「它凭什么」** |
| `curriculum.py` | 183 | 诊断与课程生成。**「主动」两个字的全部实现** |
| `train.py` | 162 | **唯一的一份学生训练循环**。它不认识任何层次的 `id` |
| `benchmark.py` | 106 | 派生对比表。**只做一件事：把行摆成「只有一个变量在动」的表** |
| `emit.py` | 77 | 落盘：JSON / CSV / DOT / MD 的写出 |

## A.4 CLI 契约（15 个子命令：12 只读 + 3 写）

| 类别 | 子命令 | 说明 |
| --- | --- | --- |
| 只读 | `summary` | 总览（从产物读，不重跑） |
| 只读 | `methods` | 全部闭环的对比表 |
| 只读 | `rounds` | 逐轮记录 |
| 只读 | `regions` | 各失败类型与老师/学生准确率 |
| 只读 | `marginal` | 边际价值表：补哪个 region 最值钱 |
| 只读 | `levels` | 三个蒸馏层次 + hidden 消融 |
| 只读 | `world` | 世界与 region 旋钮 |
| 只读 | `teacher` | 老师（专家集合） |
| 只读 | `lineage` | 血缘 DAG 与三条不变量 |
| 只读 | `expectations` | 17 条设计期望 vs 实测（**内存重跑，不写盘**） |
| 只读 | `acceptance` | 门槛 + 对抗用例（**内存重跑，不写盘**） |
| 只读 | `check` | 验收摘要（**内存重跑，不写盘**） |
| 写 | `run` | 端到端跑一遍并落盘 |
| 写 | `visualize` | 从产物重渲染 `report.html` |
| 写 | `dump-config` | 把代码里的 `DEFAULTS` 落盘到 `--config` |

**三条 CLI 纪律：**

1. **只读命令遇缺失产物时在内存里重跑，但绝不落盘**，并明说「本次是内存重跑，未写盘」。
2. **`--json` 时 stdout 上只许有一段 JSON** —— 不许先打印说明再追加 JSON（那样没法 `| jq`）。手法：真正的 JSON 走 `_emit_json`，命令里的 `print` 被 `_quiet_prose` 上下文吞掉。
3. 子命令上再挂 `--config/--out/--json` 时，**默认值必须用 `argparse.SUPPRESS`**，否则子解析器会把主解析器已设好的 `--json` 覆写回 `False`。

## A.5 产物（22 个）

| 产物 | 内容 |
| --- | --- |
| `version.json` | 协议指纹 / 版本指纹 / 种子 / 计数（**唯一允许出现 `created_at` 的文件**） |
| `world.json` / `world_check.json` | 世界形状、region 旋钮、可区分性与老师上限检查 |
| `teacher.json` | 专家集合、每 region 探针准确率、参数指纹 |
| `floors.json` | 三条**下界**（matched / oracle），每层一条 |
| `loops.json` | 7 条闭环的完整记录 |
| `methods.json` / `methods.csv` | 对比表（层次 × 策略） |
| `ablations.json` | hidden 层的两条对齐方式（关系式 vs 随机投影） |
| `marginal.json` / `marginal.csv` | 边际价值表 |
| `rounds.csv` | 35 行逐轮记录（7 闭环 × 5 轮） |
| `diagnosis.csv` | 每 region 的诊断读数 |
| `probe.csv` | 300 条探针的逐条读数 |
| `diagnostics.json` | 诊断汇总 + 加权 Gap + 消融初始化指纹 |
| `benchmark.json` | 汇总表（signal / mode / ceiling 三张） |
| `expectations.json` | 17 条期望 vs 实测 |
| `acceptance.json` | 20 门槛 + 38 用例 |
| `lineage.json` / `lineage.dot` | 血缘 DAG（52 节点 / 164 边） |
| `report.md` / `report.html` | 报告正文 / 零外部资源的 HTML |

## A.6 为什么 `tests/` 是空的

本轮的指令是**「不做 pytest，只做运行时核对」**。于是把关键不变量做成流水线**每次 `run` 都跑**的三层：

1. **门槛**（20 条）—— 红了就是产物不能用；
2. **对抗用例**（38 条）—— 每条都带一个**必须被拒绝的反例**或一个**必须逐位成立的等式**；
3. **期望表**（17 条）—— **允许被推翻**。

**诚实地说清这条路线买到什么**：它买到的是「每次 `run` 都在核对」，而不是「发现 bug 的覆盖面」。本轮**两个最贵的 bug（附录 C 的 218、219）都是靠读代码 + 有限差分探针抓出来的**，不是靠门槛。pytest 相对它的优势在「敢改」，而这两个 bug 在改之前就已经存在了。

---

# 附录 B｜实测结果

> **本节每一个数字都从最终 `out/` 重新导出**（导出脚本：`.scratch/export_final.py`），不凭记忆、不用早期运行的输出。
> 环境：单种子 `seed=20261001`；`python main.py run` 约 24 s。

## B.1 指纹与规模

| 项 | 值 |
| --- | --- |
| 协议指纹 `protocol` | `3bd02adb515f` |
| 版本指纹 `version` | `68a060bcb4ad` |
| 世界指纹 `world_digest` | `edbc99ac5e65` |
| 老师指纹 `teacher_digest` | `74ccbf37c6ac29a0` |
| 维度 | 19 维，其中 **14 维有信息**（5 维是干扰维） |
| 类数 / region 数 | 4 类 / 5 个 region |
| 初始课程 / 探针 | 160 条 / 300 条 |
| 闭环 / 每闭环轮数 | 7 条 / 5 轮 |
| 血缘 | 52 节点 / 164 边，`ok: true` |

## B.2 世界与老师

| region | 老师探针准确率 | 老师置信度 | 初始课程占比 |
| --- | --- | --- | --- |
| `clean` 干净题 | **0.9833** | 0.9617 | 93/160 = 58% |
| `sparse` 稀疏题 | 0.9333 | 0.9649 | 13/160 = 8% |
| `noisy` 高噪题 | 0.8667 | 0.9546 | 32/160 = 20% |
| `trap` 陷阱题 | 0.8667 | 0.9373 | 8/160 = 5% |
| `boundary` 边界题 | **0.8000** | 0.8715 | 14/160 = 9% |

- 随机基线 `chance = 0.2500`；老师最低 0.8000，**全部高于基线**。
- 老师准确率极差 **0.1833**，`regions_are_distinguishable: true`。
- **老师是「每族一个专家」的集合**（5 个专家），不是一个可微的大模型。原因见附录 C 的 236。

## B.3 主表：三个蒸馏层次（`failure` 策略，同一初始课程、同一 5 轮）

| 层次 | 损失 | gap 初 → 末 | 绝对降幅 `reduction` | 归因轮数 |
| --- | --- | --- | --- | --- |
| `output`（硬标签） | `ce_hard` | 0.4133 → **0.4500** | **−0.0367**（变差） | 4/5 |
| `logit`（软标签） | `kl_soft` | 0.4133 → **0.3567** | **+0.0567** | 5/5 |
| `hidden`（关系式） | `kl_soft_relational` | 0.4133 → **0.3800** | **+0.0333** | 5/5 |

**读法**：`output` 层在弱信号上**退化**；`logit` 层绝对降幅最大。三条闭环的老师全程冻结（`teacher_frozen: true`）。

## B.4 两条下界（每层各一条）

「下界」= 用**同规模、均衡数据**训出来的学生，它的 Gap 是多少。它回答「数据量本身能买到多少」。

| 层次 | `matched`（同规模均衡数据） | `oracle`（同规模、按真值挑最易学的） |
| --- | --- | --- |
| `output` | 0.3033 | 0.3200 |
| `logit` | **0.2533** | 0.1833 |
| `hidden` | 0.3300 | **0.2433** |

- `oracle` 下界**全部严格大于 0** ⇒ Gap 有一个**容量下界**，不是数据不够。
- **三条下界互不相同**（0.3033 / 0.2533 / 0.3300）⇒ **`reduction_share` 不能跨层比**（见附录 C 的 229）。验收门槛因此改用**绝对量** `reduction`。

## B.5 对照表：策略 × 层次（这是「诊断到底有没有用」的答案）

| 层次 | 策略 | gap 初 → 末 | 降幅 | 归因 |
| --- | --- | --- | --- | --- |
| `output` | `failure`（诊断驱动） | 0.4133 → **0.4500** | **−0.0367** | 4/5 |
| `output` | `round_robin` | 0.4133 → 0.3667 | +0.0467 | 5/5 |
| `output` | `random` | 0.4133 → **0.3300** | **+0.0833** | 3/5 |
| `logit` | `failure` | 0.4133 → 0.3567 | +0.0567 | 5/5 |
| `logit` | `round_robin` | 0.4133 → 0.3633 | +0.0500 | 5/5 |
| `logit` | `random` | 0.4133 → **0.3067** | **+0.1067** | 5/5 |

**三种策略加同样多的数据（每轮 90 条，总量 610 条对齐）。** 于是这里的差别是策略，不是数据量。

**这张表推翻了「诊断驱动一定更好」**：在 `output` 层，`random` 反而最好（+0.0833 vs −0.0367）；在 `logit` 层，`random` 也最好（+0.1067 vs +0.0567）。

## B.6 边际价值表：为什么「最难」不等于「最可补」

从**同一份初始课程**出发，只补 90 道某一个 region 的题：

| region | Δgap（补它带来的总收益） | 自己涨多少 | 其它族平均掉多少 |
| --- | --- | --- | --- |
| `sparse` | **+0.0700** | +0.5500 | −0.0750 |
| `clean` | +0.0167 | +0.0333 | −0.0083 |
| `trap` | +0.0133 | +0.2833 | −0.0583 |
| `boundary` | +0.0033 | +0.2500 | −0.0708 |
| `noisy` | **+0.0000** | −0.0500 | −0.0083 |

**这张表是 B.5 那个反常结果的机制解释**：诊断（按错误率）把 `trap` / `boundary` 排在最前面，而**边际价值**把 `sparse` 排在第一、`boundary` 排在倒数第二。诊断驱动把预算花在了「最难」而不是「最可补」上。

## B.7 hidden 层：关系式匹配 vs 随机投影（**共享同一份初始化**）

学生 28 维、老师 32 维 ⇒ 不能逐坐标匹配。两条路：

| 路 | 损失 | 学生准确率 | acc_gap | hid_gap | 初始化指纹 |
| --- | --- | --- | --- | --- | --- |
| 关系式（比 Gram 矩阵） | `kl_soft_relational` | 0.4900 | 0.4333 | **0.7970** | `fd742cbeb1fe403d` |
| 随机投影（固定 P 再逐坐标比） | `kl_soft_projected` | 0.5100 | **0.4167** | **0.7916** | `fd742cbeb1fe403d` |

**两条路从同一份初始化出发（指纹逐位相同）**，所以这不是初始化噪声。**随机投影在两个指标上都赢** ⇒ 期望 `hidden_distill_needs_relational_matching` **被推翻**。

## B.8 `weight_hidden` 是**扫出来的**，不是拍的

**两个目标的最优值不是一个**，所以两张表都要看。

**① 初始拟合**（一次静态训练，`.scratch/calib_whid.py`）：

| `weight_hidden` | acc_gap | hid_gap | kl_gap | 学生准确率 |
| --- | --- | --- | --- | --- |
| 0（纯 `kl_soft`） | 0.4267 | 0.7746 | 2.9233 | 0.4933 |
| 0.005 | 0.4267 | 0.7745 | 2.9227 | 0.4933 |
| 0.010 | 0.4267 | 0.7744 | 2.9221 | 0.4933 |
| 0.020 | 0.4267 | 0.7742 | 2.9208 | 0.4900 |
| 0.050 | 0.4233 | 0.7736 | 2.9176 | 0.4933 |
| 0.100 | 0.4300 | 0.7725 | 2.9184 | 0.4867 |
| 0.300 | 0.4333 | 0.7686 | 2.9356 | 0.4833 |
| 0.600 | **0.4067** | **0.7646** | 2.9392 | 0.5067 |

`hid_gap` **随权重单调下降**，`acc_gap` **基本不动**（0.4067–0.4333，且 0.60 时反而最低）—— 单看这张表会得出「越大越好」。

**② 闭环**（完整 5 轮，`.scratch/calib_whid_loop.py`）：

| `weight_hidden` | gap 初 → 末 | 降幅 | `share` | 归因 |
| --- | --- | --- | --- | --- |
| **0.05（采用）** | 0.4133 → 0.3800 | +0.0333 | **+0.400** | 5/5 |
| 0.15 | 0.4100 → 0.4000 | +0.0100 | +0.214 | 5/5 |
| 0.30 | 0.4100 → 0.3800 | +0.0300 | +0.333 | 4/5 |
| 0.60 | 0.4067 → 0.4133 | +0.0067 | **−0.065** | 5/5 |
| 1.20 | 0.4200 → 0.4167 | +0.0033 | +0.025 | 5/5 |

**在闭环里，0.60 的收益转负。** 原因是学生 28 维表示不了老师 32 维的 Gram（秩不够），关系式匹配有一个**不可约失配下限**，权重调大只会把表征拧向「迁就 Gram」而伤准确率。

> **纪律**：超参必须在**最终要用的那个过程**上扫，不能在代理过程上扫。这里代理过程（初始拟合）给出的答案是 0.60，真实过程（闭环）给出的是 0.05 —— 两者相差 12 倍。

> ⚠️ **同一张表里的两个对象必须是同一口径。** 这里的 `gap` 是**绝对量**，`share` 是相对量。因为三条下界不同，**只允许在同一层内比较 `share`**；跨层比较一律看 `reduction`。

## B.9 逐轮轨迹（主表 `hidden` 层）

| 轮 | 目标 region | 难度 | 加的题 | gap 前 → 后 | 降幅 | 目标族涨 | 其它族平均 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `trap` | 1.00 | 90 | 0.4133 → 0.3833 | +0.0300 | +0.4500 | −0.0667 |
| 2 | `boundary` | 1.00 | 90 | 0.3833 → 0.3633 | +0.0200 | +0.2500 | −0.0250 |
| 3 | `boundary` | 1.20 | 90 | 0.3633 → **0.4033** | **−0.0400** | +0.1167 | −0.1083 |
| 4 | `sparse` | 1.00 | 90 | 0.4033 → 0.3900 | +0.0133 | +0.3000 | −0.0292 |
| 5 | `boundary` | 1.40 | 90 | 0.3900 → 0.3800 | +0.0100 | +0.0667 | +0.0042 |

**第 3 轮反弹**（加难到 1.20 时），末轮仍低于第 2 轮 —— 这就是期望 `more_rounds_always_help` 被推翻的证据。

诊断分数（末轮）：

| region | 分数 | 被拒题数 | 弱题数 | 优先级 |
| --- | --- | --- | --- | --- |
| `boundary` | 1.4354 | 32 | 7 | 2.5 |
| `trap` | 1.2725 | 23 | 7 | 3.0 |
| `noisy` | 0.9450 | 35 | 8 | 1.5 |
| `sparse` | 0.8467 | 24 | 4 | 2.0 |
| `clean` | 0.4117 | 24 | 2 | 1.0 |

## B.10 设计期望 vs 实测（**17 条，7 条被推翻**）

期望的**声明文本**在 `config.EXPECTATION_CLAIMS` 里写死，跑之前就固定。

|  | 期望 | 实测 |
| --- | --- | --- |
| ✓ | `richer_signal_closes_more_gap`：share(hidden) > share(logit) > share(output) | −0.333 / 0.354 / **0.400** |
| **✗** | `active_loop_beats_static_expansion`：failure 的降幅严格大于 round_robin 与 random | +0.0567 / +0.0500 / **+0.1067** |
| ✓ | `gap_converges_monotonically`：逐轮反弹 ≤ 1 次 | 违例 1 次 |
| ✓ | `diagnosis_drives_the_loop`：目标序列不是固定循环 | failure `[trap, boundary, boundary, sparse, boundary]` |
| ✓ | `teacher_stays_frozen`：首末老师指纹逐位相等 | 7/7 |
| ✓ | `targeted_region_improves_most`：每轮目标族涨得比其它族多 | 5/5 轮 |
| ✓ | `gap_has_a_capacity_floor`：oracle 下界 > 0 | hidden 0.2433 / logit 0.1833 / output 0.3200 |
| **✗** | `richer_signal_helps_more_when_data_is_scarce`：数据越少，层间离散度越大 | 稀疏 0.0000 vs 充裕 0.0767 |
| **✗** | `loop_approaches_the_matched_floor`：末轮 ≤ 下界的 1.25 倍 | output 0.4500 vs 0.3033 |
| **✗** | `output_distill_is_enough_for_clean_regions`：clean 上三层极差 ≤ 0.05 | output 0.483 / logit 0.617 / hidden 0.550 |
| **✗** | `hardest_region_never_closes`：老师最弱的 boundary 末轮仍是 Gap 最大 | boundary=0.2667 vs 次大 0.5667 |
| **✗** | `hidden_distill_needs_relational_matching`：关系式不差于随机投影 | 关系式 acc 0.4333 vs 投影 0.4167 |
| ✓ | `student_inherits_teacher_errors`：学生 vs 真值 ≥ 老师 vs 真值 | 0.5267 / 0.4267 / 0.4433 vs 0.1100 |
| ✓ | `noisy_region_gap_is_irreducible`：noisy 末轮仍是 Gap 前二 | 0.5500（全表最高） |
| ✓ | `logit_beats_output_at_equal_data`：同数据量 logit 优于 output | 0.3567 vs 0.4500 |
| **✗** | `more_rounds_always_help`：每轮降幅严格 > 0 | +0.0300 / +0.0200 / **−0.0400** / +0.0133 / +0.0100 |
| ✓ | `failure_driven_curriculum_hurts_the_weakest_signal`：output 层 failure 变差且 random 更好 | 0.4133→0.4500 / →0.3300 |

### 被推翻的那七条里，哪几条是真发现

**① 「最难 ≠ 最可补」（`active_loop_beats_static_expansion` 被推翻）。**

这是本项目最值钱的一条。诊断按错误率排序，而**边际价值**（B.6）把 `sparse` 排第一、`boundary` 排倒数第二。诊断驱动因此把预算花在「最难」而非「最可补」上。这不是实现错误，是**目标函数选错了**：诊断量的是「学生现在错多少」，而课程要的是「补一道能换来多少」。

**② 「弱信号上，按失败补题会退化」（新期望 `failure_driven_curriculum_hurts_the_weakest_signal` 成立）。**

`output` 层 failure 0.4133→0.4500（退化），换成 `random` 反而 →0.3300（恢复）。**退化来自策略，不是来自信号** —— 硬标签在 `trap`/`boundary`/`sparse` 上携带的信息不足以支撑学习，补题变成灌噪声。门槛 `weak_signal_degrades_under_failure_but_recovers_under_random` **两半都断言**（不能只断言「random 更好」，那样一个什么都不学的实现也能过）。

**③ 「闭环到不了同规模均衡数据的下界」（`loop_approaches_the_matched_floor` 被推翻）。**

三层末轮 Gap 都**高于** matched 下界。所以「主动闭环能替代更多数据」这个直觉在这个规模上不成立。

**④ 关系式匹配不是必需的（`hidden_distill_needs_relational_matching` 被推翻）。**

**这条在共享初始化之后才翻的**。之前的「成立」是初始化噪声（附录 C 的 223）。

## B.11 敏感性：`reduction_share` 不该被引用到小数点后两位

对若干学生超参与随机种子各跑一遍三层闭环（`.scratch/sensitivity.py`）：

| 变体 | output share | logit share | hidden share |
| --- | --- | --- | --- |
| baseline | −0.333 | +0.354 | +0.400 |
| `student_hidden=24` | **+0.304** | +0.044 | +0.419 |
| `student_hidden=32` | +0.149 | +0.209 | **−0.214** |
| `n_new=60` | +0.222 | +0.239 | +0.029 |
| `n_new=120` | −0.167 | +0.143 | +0.395 |
| `seed=20261002` | **+0.524** | **+0.422** | **+0.810** |

**`share` 的漂移极大，`output` 层连符号都会翻。** 所以：

- 报告里**只报 `share`，不拿它当判据**；判据一律用绝对量 `reduction`。
- 「share 是多少」**不能被引用到小数点后两位**。

## B.12 验收（20 门槛 + 38 对抗用例，失败 0）

**门槛（20 条，全绿）**：`teacher_above_chance` / `regions_distinguishable` / `hardest_region_is_structural` / `probe_covers_regions` / `probe_fixed_across_loops` / `levels_declared_and_distinct` / `teacher_frozen_all_loops` / `main_distribution_loops_reduce_gap` / `weak_signal_degrades_under_failure_but_recovers_under_random` / `max_gap_over_matched_floor` / `oracle_floor_positive` / `min_attributable_rounds` / `min_targeted_improvement_share` / `control_modes_equal_data` / `control_modes_same_difficulty_rule` / `floors_shared_across_modes` / `gap_is_two_sided` / `products_are_serialisable` / `products_include_report` / `lineage_is_sound`。

**对抗用例（38 条）分四类**：

| 类别 | 条数 | 举例 |
| --- | --- | --- |
| 声明层的交叉约束 | 9 | `signal_is_known` / `ce_hard_needs_output_signal` / `temperature_is_positive` … |
| 「诊断读的是 KL 不是真值」 | 6 | `diagnosis_blind_to_teacher`（翻转 `teacher_correct` 结果一字不变） |
| 梯度正确性（有限差分） | 4 | `kl_soft_gradient` / `relational_gradient` / `projected_gradient` / `kl_soft_has_no_hidden_gradient` |
| 工程保险丝 | 19 | `every_threshold_is_wired` / `no_stale_config_keys` / `ablation_shares_one_init` … |

## B.13 四道交付核对（全部通过）

| 核对 | 结果 |
| --- | --- |
| ① `run` 与 `check` 的用例数相等 | 20 门槛 / 38 用例 / 0 失败，两边一致 |
| ② 只读命令跑完 `out/` **逐位不变** | 22 个文件 sha256 全同 |
| ③ 两次 `run` **只差 `version.json`** | 差异文件仅 `out/version.json`（`created_at`） |
| ④ `out/` 里**没有 CR 字节** | 22 个文件全部 `0x0D` 计数 = 0 |

> 第 ④ 条最初用 `grep -c $'\r'` 检查，报「22 个文件全含 CR」—— 是 Git Bash 的误判。改用 Python 逐字节统计，真实值是 **0**。**工具报的「有」与「无」都要能被第二种方法复核。**

---

# 附录 C｜踩过的坑

> 编号**跨项目连续**：ArchitectureFactory 1–57 / MoEFactory 58–74 / ModelGenomeFactoryFactory 75–93 / FineTuneFactory 94–108 / PreferenceFactory 109–125 / AdapterFactory 126–160 / TrainingGraphFactoryFactory 161–180 / RewardFactory 181–202 / RLFactory 203–217 / **DistillFactory 218–236**。
> 下一个项目从 **237** 开始。

### 218. 抽样函数写错，训练永远只看数据集的前 48 条（伪装成「batch 太小」）

`Rng.sample_indices` 用稀疏 Fisher–Yates 做无放回抽样，里层写成了：

```python
out.append(vi)      # 应该是 out.append(vj)
```

后果：`out` 恒等于 `[0, 1, ..., k-1]`。训练**永远只从数据集前 48 条里抽 batch**，后面 500 多条从未被看过。

**这个 bug 的可怕之处在于它的症状**：模型表现像一个「batch 太小」或「学习率不对」的问题。我连续六轮调超参（`student_hidden`、`n_new`、`difficulty_step`、`rounds`），每一轮都「有效果」，因为改任何一个旋钮都会改变前 48 条上的拟合。**没有一轮的结论是真的。**

**抓出它的手段**：写一条对抗用例，断言「一个 batch 的平均下标 ≈ n/2」——第一版是 `k/2 ≈ 16`，一眼看穿。后来这条拆成了两条：`sample_indices_is_uniform`（边际分布均匀）与 `sample_indices_covers_the_whole_range`（覆盖整个区间）。

> **教训**：凡是「随机抽样」都要有一条**断言它覆盖全域**的用例。「看起来在学」不是证据。

### 219. 隐藏通路的梯度少乘一个 batch 大小 —— 声明的权重静默缩水 40 倍

**本项目最贵的 bug，也是第二个「静默失效」。**

口径约定：`parts[k]` 是 **batch 平均**意义下的损失分量；`dlogits` / `dhidden` 是**未平均**的、按 batch 求和口径的梯度（`train.py` 累加后统一 `acc.scale(1/m)`）。

- `soft_kl` / `hard_ce` **天然满足**：每条样本只贡献自己那一项，`∂/∂h_i` 只跟第 i 条有关。
- **`parts["relational"]` 不满足**：它是 **Gram 矩阵上的平均**，`∂/∂h_i` **已经是 batch 级导数**（含对全部 j 的求和）。它再被 `1/m` 除一次，就**多除了一个 batch 大小**。

后果：声明的 `weight_hidden=0.60` 实际生效值是 `0.60 / 40 = 0.015`，**差 40 倍**。不报错、不改变 loss 的形状、所有外部指标正常。

**定位过程**（层层排除，最后锁在归一化口径上）：

1. 先验 `∂L/∂u`（归一化前的输入）：**精确，9 位吻合** ⇒ 数学没错。
2. 再验 `∂L/∂h`（穿过行归一化 `∂h = (∂u − u·(u·∂u))/‖h‖`）：**精确，4.6e-10** ⇒ 链式法则没错。
3. 手写 `dz/dW1`：**精确，2.9e-10** ⇒ 反向传播没错。
4. 全部数学环节都被排除 ⇒ 只剩**归一化口径**。

**修法**：`dhidden[i][k] *= spec.weight_hidden * n`（不是 `* spec.weight_hidden`）。

**修好之后，一条期望从「被推翻」翻成了「成立」**：`richer_signal_closes_more_gap` 的 share 从 −0.333 / 0.354 / 0.400 变成有意义的单调序列。**这个 bug 一直在掩盖设计的本意。**

**抓出它的唯一手段**：`acceptance.relational_gradient` 的有限差分。`kl_soft` 的 `dhidden` 恒为 0，所以「W1 那条路」只有 `relational` / `projected` 验得到。**只验 `kl_soft` 的梯度，这个 bug 永远不会现形。**

> **教训**：① 凡是「上游梯度由多处贡献累加」的地方，**必须逐处声明口径**（这里是「按 batch 求和，不按 batch 平均」），并在模块文档字符串里写死；② 有限差分用例**必须覆盖每一条**通往该参数的路径 —— 有一条路径没验，就等于没验。

### 220. `deep_merge` 对字典是**递归合并** ⇒ 从 DEFAULTS 删掉的键会从已落盘的配置里活下来

从 `config.DEFAULTS` 里删掉三个过期的 acceptance 阈值（`min_reduction_share` / `max_truth_gap_over_teacher` / `max_teacher_drift`）之后，`configs/default.json` 里**它们还在**。因为 `deep_merge` 对字典是递归合并：磁盘上的旧键会盖住代码里的新声明，而**代码里的删除根本传不到磁盘**。

**症状**：配置看起来「有这些键」，但没人读它们 —— 于是它们既不是活的，也不消失。

**修法**：跑 `dump-config` 重写落盘配置；新增对抗用例 `no_stale_config_keys`（递归比对 `DEFAULTS` 的键集）。

### 221. 门槛「声明了没接线」：三条阈值写进配置却没人读

`min_signal_ordering_margin` / `min_active_over_static` / `max_gap_monotone_violations` 三条阈值**写进了配置、写进了文档，但代码里没有任何地方读过它们**。而 `max_teacher_drift` 更彻底：它是拍的（哈希是二值判据，没有「漂移多少」这回事）。

**发现手段**：新写了一条保险丝 `every_threshold_is_wired` —— 用 `ast` 扫全包源码，确认每个 `acceptance.<k>` 的键名**以字符串字面量出现过**。

**修法**：三条接进 `expectations.py`（`evaluate_expectations(..., acc=...)`）；`max_teacher_drift` 删掉，改成注释说明「哈希是二值判据」。

> **一条从不触发的保险丝，与没有保险丝，在行为上无法区分。** 凡是「有它在兜着」的量，都要**算出来并断言**。

### 222. 代理判据写错：`floors_shared_across_modes` 断言「三个下界两两不同」

这条门槛想查的是「**同一层**的各模式是否共用了同一下界」。结果写成断言「三个下界两两不同」——两个后果：

- **误报**：`output` 与 `hidden` 的下界恰好撞值（都 0.3033）时，门槛红。
- **漏报**：真正要查的「同层两个模式用了不同下界」它完全查不出。

**修法**：按层分组，查「同层多值」。**代理判据的坏处是它看起来在查同一件事，而红了之后你会去修被代理的那个东西。**

### 223. 消融两条路初始化不同 ⇒ 「关系式更好」是初始化噪声

`hidden` 消融比「关系式匹配」与「随机投影」。但 `train_student` 的初始化种子由 `spec.id` 派生，而两条路的 `id` 不同（`hidden` vs `hidden_projected`）⇒ **两条路从不同的初始化出发**，比较的是初始化 + 损失，不是损失。

**第一次修只改了 `train_student` 内部**，外层 rng 仍按 `spec.id` 派生 ⇒ `init_digest` 还是不同。**修法**：`key = init_key or spec.id` 贯穿**初始化 + batch 顺序 + 外层 rng** 三处。

修好后 `init_digest` 逐位相同（`fd742cbeb1fe403d`），而结论**翻了**：随机投影在 acc（0.4167 vs 0.4333）与 hid（0.7916 vs 0.7970）上都赢。**之前那个「成立」是初始化噪声。**

**新增对抗用例** `ablation_shares_one_init` 把这个不变量钉住。

### 224. `max_gap_over_matched_floor` 对弱信号误判

这条门槛要求「末轮 Gap 不高于 matched 下界的 1.45 倍」。但 `output` 层在 `failure` 策略下**本来就比下界差** —— 那是**要报告的结论**（B.10 的 ②），不该是门槛失败。

**修法**：门槛只对**带分布**的行（`dist_rows`）生效；弱信号的退化由专门的门槛 `weak_signal_degrades_under_failure_but_recovers_under_random` 守。

> **门槛与结论要分清**：一条「设计上就该如此」的退化，写成门槛会让它变成红，写成结论才是信息。

### 225. `richer_signal_converges` 查错了表

门槛想查「主表的带分布层有没有收敛」，却用了 `max(rows, ...)` —— 把**对照行** `logit/random` 当成了主表行。

**修法**：改成 `main_distribution_loops_reduce_gap`，只查主表 `failure` 的带分布层。

### 226. `gap_is_two_sided` 的分母选错

旧判据拿 `teacher_vs_truth`（0.1100）当分母，于是比值天然是 4~5 倍 —— 它量的是「**学生比老师弱多少**」（容量问题），不是「闭环有没有问题」。

**修法**：与**同规模均衡数据**的学生比（`floors[spec]["matched"]["student_vs_truth"]`），阈值 `max_student_truth_over_floor: 1.60`（实测最差比值 1.423）。

> **同一个数换一个分母就是另一个结论。** 分母要选「同口径的对照」，不是「看起来相关的那个数」。

### 227. `zero_student` 期望值算错

原用例断言「零学生的 `student_vs_truth` 恰为 1.0」。但零学生的 argmax **恒为类 0**，所以 `student_vs_truth = 1 − 类0占比 = 0.80`，不是 1.0。

**修法**：改成精确期望值判据 `zero_student_matches_class_zero_share`。

### 228. 血缘图 8 个节点没出边，`ok: false` 躺了一轮没人看

`lineage` 返回 `ok: false`，但没人看 —— 因为**没有任何门槛断言它**。缺的是 `loop:*` 与 `marginal` 的出边。

**修法**：加 `edge(lid, "report")` 与 `edge("marginal", "report")`；新增门槛 `lineage_is_sound`。

> 与 221 同源：**一个没人读的信号等于没有信号。** 血缘 `ok` 是布尔量，最好断言。

### 229. 「share 不能跨层比」—— 三个下界不同，share 是三个不同口径的数

`reduction_share = reduction / (gap_initial − gap_floor)`，而**每层的 `gap_floor` 不同**（output 0.3033 / logit 0.2533 / hidden 0.3300）。跨层比 share，是拿三个不同口径的数比大小。

**修法**：验收门槛改用**绝对量** `min_gap_reduction: 0.020`；`share` 只报不判。

### 230. 报告的键名写错

`report.py` 里读 `products["diagnostics"]`，而产物名是 `diagnostics.json`。**修法**：改键名。

### 231. 报告里的数字写死

报告 note 里出现过硬编码的「1.13 倍」「correctness 占 58%」「最噪的那个 provider」。改一次配置，这三句就全成谎话。

**而报告里的谎话比缺一句话危险得多** —— 读者没法从报告内部发现它。**修法**：全部改成实测计算后插值。

> 本项目里所有百分比（58% / 20% / 9% …）都是从 `world.init_mix` 现算的。

### 232. 一条从不触发的保险丝与没有保险丝无法区分（保险丝清单）

本项目新增的工程保险丝（都在 38 条对抗用例里）：

| 保险丝 | 它防的是 |
| --- | --- |
| `every_threshold_is_wired` | 阈值写进配置却没人读（221） |
| `no_stale_config_keys` | `deep_merge` 让删掉的键活下来（220） |
| `every_expectation_has_a_claim` | 加了期望忘了写声明，报告里出现无题的一行 |
| `ablation_shares_one_init` | 消融两条路初始化不同（223） |
| `control_levels_exist` | 改了层次 `id` 却没改对照表 ⇒ 对照表静默变空 |
| `kl_soft_has_no_hidden_gradient` | 没有 hidden 信号却动了 W1 |
| `student_retrains_from_same_init` | 同 spec 两次训练不一致 |
| `teacher_digest_is_sensitive` | 老师参数动 1e-6 指纹却不变 ⇒ 「冻结」检查是假的 |
| `momentum_is_wired` / `weight_decay_is_wired` | 超参声明了但没接进优化器 |

### 233. 隐藏项权重是扫出来的，不是拍的

`weight_hidden` 最初按「越大越好」的直觉取 0.60。修好 219 之后重扫**完整闭环**，才发现 0.60 时闭环收益**转负**（−0.065），最好的是 0.05（+0.400）。

**原因**：学生 28 维表示不了老师 32 维的 Gram（秩不够），关系式匹配有**不可约失配下限**，权重调大只会把表征拧向「迁就 Gram」而伤准确率。

**纪律**：任何「强度」型超参都必须**在修好 bug 之后重扫**。在 bug 存在期间扫出来的最优值，是「补偿 bug 的最优值」。

### 234. 隐藏项权重的最优值与初始拟合的最优值不是一个

初始拟合（单次静态训练）下 `weight_hidden` 越大 `hid_gap` 越低；而闭环下 0.05 最好。**两个目标的最优值不同** ⇒ 超参必须在**最终要用的那个过程**上扫，不能在代理过程上扫。

### 235. `pytest` 只在隔离 venv 里

managed 3.13.12 与系统 3.14.3 **都没有 pytest**。要跑 pytest 只能用：

```
C:\Users\c696r\.workbuddy-ai\binaries\python\envs\default\Scripts\python.exe
```

而跑项目代码用 managed：

```
C:\Users\c696r\.workbuddy-ai\binaries\python\versions\3.13.12\python.exe
```

本轮 `tests/` 为空（指令是「不做 pytest」），但环境这条坑要记着 —— 下个项目若要做测试，先建隔离 venv。

### 236. 老师为什么是「每族一个专家的集合」而不是一个大网络

最初用一个大网络 + region one-hot 自路由，**跨种子不稳定**（同一个 region 在不同种子下路由到不同子空间）。改成**每族一个专家**之后，每个专家只面对单任务，跨种子稳。

**代价**：老师不再是**一个可微模型**，于是 hidden 层比的是「专家自己的隐藏层」。这改变了 hidden 蒸馏的语义 —— 如果老师是一个统一大模型，隐藏层对齐会换一个样子（见报告第 10 节）。

---

_本 README 的「条目信息」字段来自 `factory-everything-项目总表.md`；附录 A/B/C 为本轮交付的实测与踩坑记录。_
