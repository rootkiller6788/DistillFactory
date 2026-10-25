# Changelog

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [1.0.0] - 2026-10-25

### 新增

- 主动蒸馏闭环：Teacher → 生成 → 过滤 → 建蒸馏集 → Student → Gap 诊断 → 按失败重造难题。
- 三层信号（Output / Logit / Hidden）蒸馏接入点。
- 零第三方依赖的核心链路，支持 `python main.py {run,check,summary}`。
