"""模块入口契约：`python -m distillfactory` 与 `python main.py` 输出一致。

⚠️ 自包含：不依赖 conftest 夹具。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def run(*args: str, module: bool) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", "distillfactory", *args] if module else \
          [sys.executable, str(ROOT / "main.py"), *args]
    return subprocess.run(
        cmd, cwd=ROOT, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )


def test_module_entry_matches_main() -> None:
    via_module = run("--help", module=True)
    via_main = run("--help", module=False)
    assert via_module.returncode == 0, via_module.stderr
    assert via_main.returncode == 0, via_main.stderr
    assert via_module.stdout == via_main.stdout
