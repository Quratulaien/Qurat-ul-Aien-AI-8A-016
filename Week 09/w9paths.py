"""Locate the course toolkit and the raw data without any absolute path.

Search order: $W9_DIR, then this folder, then each parent, then
<parent>/week9/assignments. The first folder that holds both reglib.py and
data/clinic_costs.csv wins. Raw files are only ever READ.
"""
import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _candidates():
    env = os.environ.get("W9_DIR")
    if env:
        yield Path(env)
    p = HERE
    for _ in range(5):
        yield p
        yield p / "assignments"
        yield p / "week9" / "assignments"
        p = p.parent


def find_root() -> Path:
    for c in _candidates():
        if (c / "reglib.py").exists() and (c / "data" / "clinic_costs.csv").exists():
            return c
    raise SystemExit("Cannot find reglib.py + data/. Put this folder inside "
                     "week9/assignments/ or set W9_DIR to that folder.")


ROOT = find_root()
DATA = ROOT / "data"
OUT = HERE
sys.path.insert(0, str(ROOT))      # edalib, vizlib, geolib, dashlib
SEED = 9                         # the brief's published seed


class Tee:
    """Print to the screen and to a text file at once (used for the *_audit.txt files)."""
    def __init__(self, path):
        import sys
        self.f = open(path, "w")
        self.out = sys.stdout
        sys.stdout = self

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()

    def close(self):
        import sys
        sys.stdout = self.out
        self.f.close()
