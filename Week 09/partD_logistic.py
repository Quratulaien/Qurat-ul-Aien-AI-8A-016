"""Part D - logistic regression built twice (gradient descent and Newton/IRLS).
Writes partD_convergence.png, partD_coefficients.csv; prints every number quoted in partD_byhand.md."""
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
np.set_printoptions(precision=8, suppress=True, linewidth=140)

# ------------------------------------------------------------------ D1
print("=== D1 hand step on logit_four.csv ===")
d4 = pd.read_csv(DATA / "logit_four.csv")
x = d4.hours_studied.values.astype(float)
t = d4.passed.values.astype(float)
X4 = np.c_[np.ones(4), x]
b = np.zeros(2)
p = M.sigmoid(X4 @ b)
print("1  p at w=b=0:", p)
print(f"2  J = {M.logloss(X4, t, b):.10f}   (ln 2 = {np.log(2):.10f})")
g = X4.T @ (p - t) / 4
print(f"3  dJ/db = {g[0]!r}   4  dJ/dw = {g[1]!r}")
b1 = b - 1.0 * g
print(f"5  after one step at eta=1: b = {b1[0]!r}, w = {b1[1]!r}")
p1 = M.sigmoid(X4 @ b1)
print("6  p:", np.round(p1, 6))
print(f"7  J = {M.logloss(X4, t, b1):.10f}")
print("\nseparability: IRLS on the same data, run for exactly k iterations (no early stop)")
rows = []
for k in (10, 20, 28, 40, 100, 1000):
    try:
        bk, hk, _ = M.irls(X4, t, max_iter=k, tol=0.0)
        print(f"  IRLS {k:5d} iterations: beta = ({bk[0]:+.4f}, {bk[1]:+.4f})  log-loss = {M.logloss(X4, t, bk):.3e}  boundary -b0/b1 = {-bk[0]/bk[1]:.7f}")
    except np.linalg.LinAlgError:
        print(f"  IRLS {k:5d} iterations: the Newton step cannot be computed, X'WX is singular in float64 (every weight p(1-p) has collapsed); the last good iterate is the one before")
for k in (10, 100, 1000):
    bk, _, _, _ = M.gd_logistic(X4, t, 1.0, max_iter=k, gtol=0.0)
    print(f"  GD eta=1 {k:5d} steps:      beta = ({bk[0]:+.4f}, {bk[1]:+.4f})  log-loss = {M.logloss(X4, t, bk):.3e}  boundary = {-bk[0]/bk[1]:.7f}")

# ------------------------------------------------------------------ D2 / D3 data
df = pd.read_csv(DATA / "screening_outcomes.csv")
FEATS = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg", "family_history", "smoker", "activity_hrs_week"]
Xd = np.c_[np.ones(len(df)), df[FEATS].values.astype(float), (df.sex == "M").astype(float).values]
names = ["intercept"] + FEATS + ["sex=M"]
y = df.diagnosis.values.astype(float)
tr, te = M.published_split(len(df))
print(f"\nsplit: seed {SEED}, train {len(tr)}, test {len(te)}; prevalence train {y[tr].mean():.4f}")
Xtr, ytr = Xd[tr], y[tr]
print("design audit (train):", {k: v for k, v in M.audit_design(Xtr, names).items() if k in ("n", "p", "rank", "cond_X")})

# ------------------------------------------------------------------ D3 first (the reference)
bI, hI, itI = M.irls(Xtr, ytr, max_iter=100, tol=1e-12)
print(f"\n=== D3 IRLS on RAW columns: {itI} iterations (tol 1e-12 on max|step|); log-loss {M.logloss(Xtr, ytr, bI):.8f}")
print(pd.Series(bI, index=names).round(6).to_string())
print("log-loss by iteration:", [f"{h:.6f}" for h in hI[:itI+1]])
J_irls = M.logloss(Xtr, ytr, bI)

# ------------------------------------------------------------------ D2
print("\n=== D2 gradient descent (30,000 steps max) ===")
raw = {}
for eta in (1e-1, 1e-4, 1e-6):
    bg, hg, ng, v = M.gd_logistic(Xtr, ytr, eta, max_iter=30000, gtol=1e-10)
    raw[eta] = (bg, hg, ng, v)
    print(f"  raw eta={eta:g}: {v} after {ng} steps; log-loss {M.logloss(Xtr, ytr, bg):.8f}; max|b-b_IRLS| = {np.abs(bg-bI).max():.2f}")
print(f"  (predict 0.5 for everyone scores {np.log(2):.6f}; predicting the training prevalence scores "
      f"{M.logloss_p(ytr, np.full(len(ytr), ytr.mean())):.6f})")
Xs, mu, sd = M.standardise(Xtr)                      # mu, sd from TRAIN only
bs, hs, ns, vs = M.gd_logistic(Xs, ytr, 0.5, max_iter=30000, gtol=1e-10)
bb = M.back_transform(bs, mu, sd)
print(f"  standardised eta=0.5: {vs} in {ns} steps; log-loss {M.logloss(Xs, ytr, bs):.8f}; "
      f"max|b_back - b_IRLS| = {np.abs(bb-bI).max():.2e}")
# stricter rule for reference
_, _, ns2, _ = M.gd_logistic(Xs, ytr, 0.5, max_iter=30000, gtol=1e-8)
_, _, ns3, _ = M.gd_logistic(Xs, ytr, 0.5, max_iter=30000, gtol=1e-12)
print(f"  steps needed by stopping rule max|grad|<=1e-8: {ns2}; <=1e-10: {ns}; <=1e-12: {ns3}")

# ------------------------------------------------------------------ D4
print("\n=== D4 odds ratios ===")
OR = M.odds_ratio(bI)
unit = {"age_years": "per year", "bmi": "per kg/m2", "glucose_mgdl": "per mg/dL", "sbp_mmhg": "per mmHg",
        "family_history": "vs none", "smoker": "vs non-smoker", "activity_hrs_week": "per extra hour/week", "sex=M": "male vs female", "intercept": "baseline odds"}
tab = pd.DataFrame({"beta": bI, "odds_ratio": OR, "unit": [unit[n] for n in names]}, index=names)
print(tab.round(6).to_string())
tab.to_csv(HERE / "partD_coefficients.csv", index_label="term")
for p0 in (0.05, 0.40):
    p_new = M.prob_after_or(p0, OR[names.index("family_history")])
    print(f"  family_history OR {OR[names.index('family_history')]:.5f}: p {p0:.2f} -> {p_new:.4f} ({100*(p_new-p0):+.2f} percentage points; odds {p0/(1-p0):.4f} -> {p_new/(1-p_new):.4f})")

# ------------------------------------------------------------------ D5
print("\n=== D5 oracle (comparison only) ===")
if R.has_sklearn():
    from sklearn.linear_model import LogisticRegression
    for C in (1e12, 1.0):
        sk = LogisticRegression(fit_intercept=False, C=C, max_iter=5000, tol=1e-10).fit(Xtr, ytr).coef_.ravel()
        print(f"  sklearn C={C:g}: max|sklearn - my IRLS| = {np.abs(sk-bI).max():.3e}")
else:
    print("  scikit-learn not installed: skipped")

# ------------------------------------------------------------------ figure
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
hist_plot = {f"standardised, eta = 0.5 ({ns:,} steps)": hs}
R.convergence_plot(a1, {"raw, eta = 1e-4 (stalled, 30,000 steps)": raw[1e-4][1],
                        "raw, eta = 1e-6 (stalled, 30,000 steps)": raw[1e-6][1],
                        "standardised, eta = 0.5 (converged)": hs,
                        f"IRLS on raw columns ({itI} iterations)": hI}, target=J_irls, ylabel="train log-loss")
a1.set_xscale("log")
a1.set_xlim(0.9, 4e4)
a1.legend(frameon=False, fontsize=8.5, loc="upper right")
a1.set_xlabel("iteration (log scale)")
a1.set_title(f"Newton needs {itI} steps on raw columns; gradient descent needs\nstandardising and ~{ns:,} steps, and stalls without", loc="left", fontsize=11)
bk_hist = []
for k in range(1, 29):
    bk, _, _ = M.irls(X4, t, max_iter=k, tol=0.0)
    bk_hist.append((k, bk[1], -bk[0] / bk[1]))
a2.plot([h[0] for h in bk_hist], [h[1] for h in bk_hist], "o-", color="#d55e00", lw=2, ms=4, label="weight w (grows by 2 every step)")
a2.set_xlabel("Newton (IRLS) iteration, logit_four.csv")
a2.set_ylabel("weight w on hours studied")
a3 = a2.twinx()
a3.plot([h[0] for h in bk_hist], [h[2] for h in bk_hist], "s--", color="#0072b2", lw=2, ms=4, label="boundary -b0/w (stays at 2.5)")
a3.set_ylim(2.0, 3.0)
a3.set_ylabel("decision boundary (hours)")
h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
a2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.02, 0.85))
a2.set_title("Separable data: the weight has no maximum,\nthe boundary sits at 2.5 from the first step on", loc="left", fontsize=11)
for a in (a1, a2, a3):
    a.spines["top"].set_visible(False)
fig.tight_layout()
vizlib.save_fig(fig, HERE / "partD_convergence.png", "Source: screening_outcomes.csv (1,680 training rows, seed 9) and logit_four.csv; synthetic data, CDB601220 Week 9.")
plt.close(fig)
print("wrote partD_convergence.png partD_coefficients.csv")
