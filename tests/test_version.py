"""版本一致性：包内 ``__version__`` 必须与 ``pyproject.toml`` 保持一致。

⚠️ 自包含：不依赖 conftest 夹具。
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import distillfactory  # noqa: E402


def test_version_matches_pyproject() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert distillfactory.__version__ == data["project"]["version"]
