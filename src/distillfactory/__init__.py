"""L5 DistillFactory —— 主动蒸馏闭环（Active Distillation Loop）。

零第三方依赖。核心链路：`Teacher → 生成 → 过滤 → 建蒸馏集 → 训学生 →
量 Gap → 诊断 → 按失败重造难题 → 再训 ↺`。

唯一的新东西是**最后两步**：老师从「一次性生成静态数据集的数据源」
变成「被学生失败案例驱动的按需生成器」。

快速开始：

```bash
python main.py run          # 端到端跑一遍并落盘
python main.py check        # 只跑验收，不写盘
python main.py summary      # 从产物读
```
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
