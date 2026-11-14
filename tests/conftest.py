"""让测试直接导入 src/factors/factor_tools.py（不通过 src 包导入，避免和成员 B 的 src/ 冲突）。"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for sub in ("src/factors", "tests"):
    p = str(PROJECT_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)
