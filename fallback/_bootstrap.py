"""Put the repo root on sys.path.

Scripts in fallback/ are run as `python fallback/<script>.py` and import top-level packages
(`data`, `evaluation`, `baselines`), so import this first in each of them.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
