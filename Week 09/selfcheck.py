"""
Week 9 self-check — run this first, once, and read nothing into the output.

It proves the toolkits import, the five data files are readable, and that
matplotlib can draw on this machine. It deliberately reports **nothing
about the contents** of the two big files beyond their shape: finding what
is in them is Tasks A–E, and this week that is all of the marks.

What it does check, loudly, is the two hand-arithmetic files, because if
`ols_six.csv` does not give X'X = diag(6, 4, 6) on your machine then
something is wrong with this checkout and nothing later will work.

    python3 selfcheck.py

`python3 reglib.py` self-tests this week's toolkit on made-up numbers.
`vizlib.py` is Week 3's and `edalib.py` is Week 8's, both unchanged.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import edalib
import reglib
import vizlib

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
FILES = ["clinic_costs.csv", "screening_outcomes.csv",
         "ols_five.csv", "ols_six.csv", "logit_four.csv", "regions.geojson"]

print(__doc__.strip().splitlines()[0])
print("-" * 72)
print(f"python {sys.version.split()[0]}  pandas {pd.__version__}  "
      f"numpy {np.__version__}  matplotlib {matplotlib.__version__}")
print(f"scikit-learn installed: {reglib.has_sklearn()}   "
      f"(oracle only -- nothing you submit may be fitted by it)")

# ---- the toolkits ------------------------------------------------------
print(f"vizlib   Week 3's      palette {vizlib.PALETTE['series']}")
print(f"edalib   Week 8's      {len(edalib.__all__)} functions")
print(f"reglib   new this week {len(reglib.__all__)} functions, "
      f"0 solvers -- that is the assignment")

# ---- the files are readable -------------------------------------------
print("-" * 72)
for name in FILES:
    path = os.path.join(D, name)
    if not os.path.exists(path):
        raise SystemExit(f"missing: data/{name}")
    if name.endswith(".csv"):
        head = pd.read_csv(path, nrows=5)
        n = sum(1 for _ in open(path)) - 1
        cols = list(head.columns)
        shown = ", ".join(cols[:5]) + (f", ... (+{len(cols) - 5} more)"
                                       if len(cols) > 5 else "")
        print(f"{name:<24} readable, {n:>5,} rows, {len(cols):>2} cols: {shown}")
    else:
        feats = json.load(open(path))["features"]
        print(f"{name:<24} readable, {len(feats):>5,} features")

# ---- the hand files must be exactly right ------------------------------
print("-" * 72)
cs = reglib.CheckSet("the two hand-arithmetic files")

six = pd.read_csv(os.path.join(D, "ols_six.csv"))
X6 = np.column_stack([np.ones(6),
                      six["x1_staff_delta"].to_numpy(float),
                      six["x2_shift_delta"].to_numpy(float)])
y6 = six["y_throughput"].to_numpy(float)
cs.check("ols_six   X'X is diagonal", X6.T @ X6, np.diag([6.0, 4.0, 6.0]))
cs.check("ols_six   X'y", X6.T @ y6, [300.0, 32.0, 18.0])

five = pd.read_csv(os.path.join(D, "ols_five.csv"))
x5 = five["hours_studied"].to_numpy(float)
y5 = five["exam_score"].to_numpy(float)
cs.check("ols_five  Sxx", ((x5 - x5.mean()) ** 2).sum(), 10.0)
cs.check("ols_five  Sxy", ((x5 - x5.mean()) * (y5 - y5.mean())).sum(), 100.0)

four = pd.read_csv(os.path.join(D, "logit_four.csv"))
cs.check("logit_four  loss at w = b = 0", -np.log(0.5), np.log(2))

ok = cs.report()

# ---- the design matrix builder, and the trap it will hand you ----------
print("-" * 72)
cc = pd.read_csv(os.path.join(D, "clinic_costs.csv"))
print("condition_report on the design matrix with ALL FOUR region dummies")
print("(this is the matrix the brief warns you about -- look at the rank)")
Xt, nmt = reglib.design_matrix(cc, ["age_years", "bmi"], ["region"],
                               intercept=True, drop_first=False)
reglib.condition_report(Xt, nmt)

# ---- matplotlib can draw -----------------------------------------------
print("-" * 72)
fig, ax = plt.subplots(figsize=(5.4, 3.1))
beta6 = np.linalg.solve(X6.T @ X6, X6.T @ y6)
reglib.convergence_plot(
    ax, {"a made-up run": list(np.exp(-np.linspace(0, 6, 40)) * 100 + 2)},
    target=2.0)
ax.set_title("selfcheck -- matplotlib works", fontsize=10, loc="left")
out = vizlib.save_fig(fig, "_selfcheck.png",
                      note="Week 9 self-check -- not a submission figure")
plt.close(fig)
print(f"matplotlib drew and wrote {out} at 300 dpi")
print(f"ols_six beta = {beta6} -- if that is not [50 8 3], stop and ask")

print("-" * 72)
print("Toolkits import, data loads, figures export. Nothing above is a "
      "finding.\nStart with Task A: look at your design matrix before you "
      "solve anything.")
raise SystemExit(0 if ok else 1)
