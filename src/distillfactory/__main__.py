"""``python -m distillfactory`` 入口：等价于 ``python main.py``。"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
