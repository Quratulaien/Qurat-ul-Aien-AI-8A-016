"""Part F5 (bonus) - bootstrap the sign flip: 2,000 resamples of clinic_costs.csv, beta(visits_year) in the
simple and the multiple model. Writes partF_bootstrap.png, partF_bootstrap.csv; the discussion is partF_note.md."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from w9paths import DATA, HERE, SEED
import vizlib
from vizlib import PALETTE
import mylib as M

vizlib.style_defaults()
df = pd.read_csv(DATA / "clinic_costs.csv")
y = df.annual_cost_pkr.values.astype(float)
v = df.visits_year.values.astype(float)
sev = df.severity_index.values.astype(float)
n, B = len(df), 2000
rng = np.random.default_rng(SEED)
xs = np.c_[np.ones(n), v]
xm = np.c_[np.ones(n), v, sev]
b_s, b_m = M.ols_qr(xs, y)[1], M.ols_qr(xm, y)[1]
print(f"full sample: simple {b_s:+.2f}, multiple {b_m:+.2f}")
simple = np.empty(B); multiple = np.empty(B); sev_c = np.empty(B)
for i in range(B):
    idx = rng.integers(0, n, n)                     # rows resampled with replacement
    simple[i] = M.ols_qr(xs[idx], y[idx])[1]
    bm = M.ols_qr(xm[idx], y[idx])
    multiple[i], sev_c[i] = bm[1], bm[2]
ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
cs, cm = ci(simple), ci(multiple)
print(f"{B} resamples (default_rng({SEED}), rows drawn with replacement)")
print(f"simple   beta(visits): mean {simple.mean():+.2f} sd {simple.std(ddof=1):.2f}  95% percentile interval [{cs[0]:+.2f}, {cs[1]:+.2f}]")
print(f"multiple beta(visits): mean {multiple.mean():+.2f} sd {multiple.std(ddof=1):.2f}  95% percentile interval [{cm[0]:+.2f}, {cm[1]:+.2f}]")
print(f"gap between the intervals: {cs[0]-cm[1]:,.1f} PKR/visit; resamples with simple > 0: {np.mean(simple>0):.4f}, multiple < 0: {np.mean(multiple<0):.4f}, "
      f"both at once: {np.mean((simple>0)&(multiple<0)):.4f}")
print(f"simple minus multiple, per resample: mean {np.mean(simple-multiple):,.1f}, min {np.min(simple-multiple):,.1f}")
print(f"beta(severity) in multiple: mean {sev_c.mean():+.2f}, interval [{np.percentile(sev_c,2.5):+.2f}, {np.percentile(sev_c,97.5):+.2f}]")
pd.DataFrame({"simple_beta_visits": simple, "multiple_beta_visits": multiple, "multiple_beta_severity": sev_c}).to_csv(HERE / "partF_bootstrap.csv", index_label="resample")

fig, ax = plt.subplots(figsize=(9.5, 4.6))
bins = np.linspace(min(multiple.min(), simple.min()) - 20, max(multiple.max(), simple.max()) + 20, 70)
ax.hist(simple, bins=bins, color="#d55e00", alpha=0.85, label=f"simple model: cost ~ visits\n95 % interval [{cs[0]:+,.0f}, {cs[1]:+,.0f}]")
ax.hist(multiple, bins=bins, color="#0072b2", alpha=0.85, label=f"multiple model: + severity\n95 % interval [{cm[0]:+,.0f}, {cm[1]:+,.0f}]")
ax.axvline(0, color="#222222", lw=1.3, ls="--")
ax.set_xlabel("coefficient on visits_year (PKR per visit)")
ax.set_ylabel("number of resamples (of 2,000)")
ax.set_title("Two sampling distributions with a PKR 2,100 gap between their 95 % intervals", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper center")
ax.spines[["top", "right"]].set_visible(False)
vizlib.save_fig(fig, HERE / "partF_bootstrap.png", "Source: clinic_costs.csv (1,400 patient-years), 2,000 bootstrap resamples of whole rows, seed 9; synthetic data, CDB601220 Week 9.")
plt.close(fig)
