"""Locate the course toolkit and the raw data without any absolute path.

Search order: $W8_DIR, then this folder, then each parent, then
<parent>/week8/assignments. The first folder that holds both edalib.py and
data/screening_panel.csv wins. Raw files are only ever READ.
"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _candidates():
    env = os.environ.get("W8_DIR")
    if env:
        yield Path(env)
    p = HERE
    for _ in range(5):
        yield p
        yield p / "assignments"
        yield p / "week8" / "assignments"
        p = p.parent


def find_root() -> Path:
    for c in _candidates():
        if (c / "edalib.py").exists() and (c / "data" / "screening_panel.csv").exists():
            return c
    raise SystemExit("Cannot find edalib.py + data/. Put this folder inside "
                     "week8/assignments/ or set W8_DIR to that folder.")


ROOT = find_root()
DATA = ROOT / "data"
CLEAN = HERE / "clean"
sys.path.insert(0, str(ROOT))      # edalib, vizlib, geolib, dashlib
SEED = 20260                       # one stated seed for everything random
