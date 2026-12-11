"""
测试配置：确保 from src.xxx 导入的是项目根目录的正式代码。

背景：若 tests/ 下存在同名 src/ 目录（如手动移动过的副本），
pytest 可能优先导入它。这里显式把项目根目录插到 sys.path 最前面。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
