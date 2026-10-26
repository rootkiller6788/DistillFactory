# 贡献指南

## 环境

- Python **>= 3.12**（内积使用 `math.sumprod`）。
- 核心链路**零第三方依赖**：本地跑通不需要 `pip install`。
- 跑测试需要 pytest：`pip install -r requirements-dev.txt`。

## 本地验证

```bash
python main.py check      # 只跑验收，不写盘
python -m pytest          # 导入、CLI 契约、版本与模块入口
```

## 约定

- 核心链路不要 import 第三方库；重型接入点写成抛 `NotImplementedError` 的扩展点。
- CLI 的读命令不写盘；写命令只有 `run` / `visualize` / `dump-config`。
- 改配置默认值后，确认 `DEFAULTS` 与 `configs/default.json` 的合并语义仍然正确。
- 新增行为时，优先在 `tests/` 补一条自包含的测试（不依赖 `conftest` 夹具）。
- 提交信息使用 `chore:` / `feat:` / `fix:` / `test:` / `docs:` / `ci:` 前缀。
