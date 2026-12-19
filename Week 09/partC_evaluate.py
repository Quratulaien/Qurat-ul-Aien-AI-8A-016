"""Part C - is it any good: metrics from scratch, the memo's R^2, the sign flip, the residual panel.
Writes partC_metrics.csv, partC_residuals.png, partC_signflip.png; prints everything quoted in partC_note.md."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from w9paths import DATA, HERE, SEED
import vizlib
from vizlib import PALETTE
import reglib as R
import mylib as M

vizlib.style_defaults()
INK = PALETTE["ink"]
df = pd.read_csv(DATA / "clinic_costs.csv")
y = df.annual_cost_pkr.values.astype(float)
MEAS = ["age_years", "bmi", "severity_index", "chronic_conditions", "visits_year", "days_inpatient",
        "distance_km", "insured", "income_household_pkr"]
Xh, nh = R.design_matrix(df, MEAS, ["region"], True, True)
Xm = np.c_[Xh, df.cost_outpatient_pkr.values.astype(float)]
tr, te = M.published_split(len(df))                 # SEED = 9, 979 / 421, learned from train only
print(f"split: seed {SEED}, train {len(tr)}, test {len(te)}")
rows = []

# ------------------------------------------------------------------ C1
print("\n=== C1 metrics on ols_five ===")
five = pd.read_csv(DATA / "ols_five.csv")
Xf = np.c_[np.ones(5), five.hours_studied]
yf = five.exam_score.values.astype(float)
bf = M.ols_qr(Xf, yf)
pf = Xf @ bf
print(f"R2 {M.r2(yf, pf):.10f}  adjR2 {M.adj_r2(yf, pf, 2):.6f}  RMSE {M.rmse(yf, pf):.6f}  MAE {M.mae(yf, pf):.6f}  "
      f"MAPE {M.mape(yf, pf):.4f}%  RSE {M.rse(yf, pf, 2):.6f}  (SSE 100, SST 1100, n-p = 3 -> RSE = sqrt(100/3) = {np.sqrt(100/3):.6f})")

# ------------------------------------------------------------------ C2
print("\n=== C2 memo's R2 vs honest ===")
for nm, X in (("Memo's (with cost_outpatient_pkr)", Xm), ("Honest (nine measured columns)", Xh)):
    b = M.ols_qr(X[tr], y[tr])
    row = dict(model=nm, train_R2=M.r2(y[tr], X[tr] @ b), test_R2=M.r2(y[te], X[te] @ b),
               adj_R2=M.adj_r2(y[tr], X[tr] @ b, X.shape[1]), test_RMSE=M.rmse(y[te], X[te] @ b),
               test_MAE=M.mae(y[te], X[te] @ b), test_MAPE_pct=M.mape(y[te], X[te] @ b))
    rows.append(row)
    print({k: (round(v, 6) if not isinstance(v, str) else v) for k, v in row.items()})
print(f"sd(annual_cost_pkr) = {y.std(ddof=1):,.2f}")
rng = np.random.default_rng(SEED)
noise = rng.standard_normal((len(df), 5))
print("noise columns (default_rng(9).standard_normal), fitted on all 1,400 rows as in the brief's table:")
nr = []
for k in range(6):
    X = np.c_[Xh, noise[:, :k]]
    b = M.ols_qr(X, y)
    nr.append((k, M.r2(y, X @ b), M.adj_r2(y, X @ b, X.shape[1])))
print("  k       :", [r[0] for r in nr])
print("  R2      :", [round(r[1], 6) for r in nr])
print("  adj R2  :", [round(r[2], 6) for r in nr])
print("  R2 rose every time:", all(nr[i + 1][1] > nr[i][1] for i in range(5)),
      "| adj R2 rose", sum(nr[i + 1][2] > nr[i][2] for i in range(5)), "of 5 times")
for r in nr:
    rows.append(dict(model=f"honest + {r[0]} noise columns (all rows)", train_R2=r[1], adj_R2=r[2]))
C2b = M.r2(y, Xm @ M.ols_qr(Xm, y))

# ------------------------------------------------------------------ C3
print("\n=== C3 the sign flip ===")
sev = df.severity_index.values
v = df.visits_year.values.astype(float)
x1 = np.c_[np.ones(len(df)), v]
x2 = np.c_[np.ones(len(df)), v, sev]
b1, b2 = M.ols_qr(x1, y), M.ols_qr(x2, y)
rvs = float(np.corrcoef(v, sev)[0, 1])
print(f"cost ~ visits: beta {b1[1]:+.2f}  R2 {M.r2(y, x1 @ b1):.6f}")
print(f"cost ~ visits + severity: beta(visits) {b2[1]:+.2f} beta(severity) {b2[2]:+.2f}  R2 {M.r2(y, x2 @ b2):.6f}; r(visits, severity) = {rvs:+.6f}")
print(f"severity range {sev.min():.2f} .. {sev.max():.2f}")
band_rows = []
edges = np.arange(1, 11)
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (sev >= lo) & (sev < hi) if hi < 10 else (sev >= lo) & (sev <= hi)
    if m.sum() < 5:
        continue
    bb = M.ols_qr(np.c_[np.ones(m.sum()), v[m]], y[m])
    band_rows.append((f"{lo}-{hi}", int(m.sum()), float(bb[1]), lo, hi))
print("equal-width bands (severity in [lo, hi), last closed):")
print("  band :", [b[0] for b in band_rows])
print("  n    :", [b[1] for b in band_rows], "sum", sum(b[1] for b in band_rows), "of", len(df))
print("  beta :", [round(b[2]) for b in band_rows], "| negative in", sum(b[2] < 0 for b in band_rows), "of", len(band_rows))
order = np.argsort(sev, kind="stable")
dec = np.array_split(order, 10)
dec_b = [float(M.ols_qr(np.c_[np.ones(len(i)), v[i]], y[i])[1]) for i in dec]
print("equal-count deciles of severity: beta(visits) =", [round(b) for b in dec_b], "| negative in", sum(b < 0 for b in dec_b), "of 10")
within = sum(len(i) * b for i, b in zip(dec, dec_b)) / len(df)
print(f"n-weighted within-decile slope = {within:+.1f}; pooled slope = {b1[1]:+.1f}")
rows.append(dict(model="cost ~ visits", train_R2=M.r2(y, x1 @ b1), beta_visits=b1[1]))
rows.append(dict(model="cost ~ visits + severity", train_R2=M.r2(y, x2 @ b2), beta_visits=b2[1], beta_severity=b2[2]))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
rs = np.random.default_rng(SEED)
idx = rs.permutation(len(df))[:700]                      # 700 of 1,400 drawn, seed 9, fits use all rows
a1.scatter(v[idx], y[idx], s=9, alpha=0.35, color=PALETTE["muted"], linewidths=0)
xs = np.array([v.min(), v.max()])
a1.plot(xs, b1[0] + b1[1] * xs, color=INK, lw=2.6)
a1.text(xs[1], b1[0] + b1[1] * xs[1] + 600, f"pooled slope {b1[1]:+,.0f} PKR/visit", ha="right", fontsize=10, fontweight="bold", color=INK)
a1.set_title("Pooled: each extra visit goes with +PKR 1,712", loc="left", fontsize=11, color=INK)
a1.set_xlabel("outpatient visits per year")
a1.set_ylabel("annual cost (PKR)")
cmap = plt.get_cmap("Blues")
k = len(band_rows)
for i, (lab, n_, bb, lo, hi) in enumerate(band_rows):
    m = (sev >= lo) & ((sev < hi) if hi < 10 else (sev <= hi))
    col = cmap(0.3 + 0.7 * i / max(k - 1, 1))
    mi = np.where(m)[0]
    sub = mi[np.isin(mi, idx)]
    a2.scatter(v[sub], y[sub], s=9, alpha=0.55, color=col, marker=["o", "s", "^", "D"][i % 4], linewidths=0)
    bq_ = M.ols_qr(np.c_[np.ones(len(mi)), v[mi]], y[mi])
    xs_ = np.array([v[mi].min(), v[mi].max()])
    a2.plot(xs_, bq_[0] + bq_[1] * xs_, color=col, lw=2.0)
    a2.text(xs_[1] + 0.15, bq_[0] + bq_[1] * xs_[1], lab, fontsize=7.5, color=col, va="center")
a2.set_title("Within each severity band: every slope is negative (9 of 9)", loc="left", fontsize=11, color=INK)
a2.set_xlabel("outpatient visits per year (darker = higher severity band, labelled at line end)")
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.subplots_adjust(bottom=0.24)
fig.text(0.01, 0.07, "Caption: the same reversal as Week 7's rates and Week 8's pooled-vs-within correlation, now as a regression coefficient: severity moves visits and cost together between "
         "patients, so the pooled slope measures severity.\nSeverity bands are 1 point wide (1-2 ... 9-10; %d of 1,400 patients have severity < 1 and are not drawn on the right). 700 random points drawn (seed 9); all lines use every row." % (len(df) - sum(b[1] for b in band_rows)),
         fontsize=8, color=PALETTE["ink_soft"], ha="left", va="bottom")
vizlib.save_fig(fig, HERE / "partC_signflip.png", "Source: clinic_costs.csv (1,400 patient-years); synthetic data, CDB601220 Week 9.")
plt.close(fig)

# ------------------------------------------------------------------ C4
print("\n=== C4 coefficient table (honest model, 979 training rows) ===")
bt = M.ols_qr(Xh[tr], y[tr])
se = M.ols_se(Xh[tr], y[tr], bt)
ct = R.coef_table(nh, bt, se)
print(ct.round(4).to_string())
for nm, X in (("all rows (B2)", Xh),):
    print("  (B2's intercept, fitted on all 1,400 rows:", round(float(M.ols_qr(X, y)[0]), 4), "; the table above is the 979-row fit)")
ct.to_csv(HERE / "partC_coef_table.csv")
for nm, r in ct.iterrows():
    rows.append(dict(model=f"coef: {nm}", beta=r.coefficient, se=r.std_error, t=r.t))
yh_te = Xh[te] @ bt
e_te = y[te] - yh_te
print(f"test residuals: mean {e_te.mean():.1f}, sd {e_te.std(ddof=1):,.1f}, skew {np.mean(((e_te-e_te.mean())/e_te.std())**3):+.3f}; "
      f"corr(|e|, fitted) = {np.corrcoef(np.abs(e_te), yh_te)[0,1]:+.3f}")
lo_half = yh_te < np.median(yh_te)
print(f"  residual sd for lower-half fitted {e_te[lo_half].std(ddof=1):,.0f} vs upper-half {e_te[~lo_half].std(ddof=1):,.0f}")
rr = M.rse(y[tr], Xh[tr] @ bt, Xh.shape[1])
print(f"residual standard error (train, n-p = {979-13}) = {rr:,.2f}")
lev = R.leverage_report(Xh[tr], y[tr], Xh[tr] @ bt, top=3)
print("top leverage / Cook rows (reglib.leverage_report, diagnostic only):\n", lev.to_string() if hasattr(lev, "to_string") else lev)
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
R.residual_panel(axes.ravel(), y[te], yh_te)
fig.suptitle("Honest model, 421 test rows: residuals centre on zero with roughly constant spread\nand no curve against the fitted cost, so the straight-line form is adequate",
             x=0.01, ha="left", fontsize=11.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
vizlib.save_fig(fig, HERE / "partC_residuals.png", "Source: clinic_costs.csv; model fitted on the 979 training rows (seed 9), residuals drawn for the 421 test rows; synthetic data.")
plt.close(fig)
pd.DataFrame(rows).to_csv(HERE / "partC_metrics.csv", index=False)
print("wrote partC_metrics.csv partC_coef_table.csv partC_signflip.png partC_residuals.png")
