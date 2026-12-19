"""Part B - linear regression written by hand: B1 by-hand check, B2 five solvers, B3 singular matrix,
B4 gradient descent (raw vs standardised), B5 descent path, B6 sklearn oracle (comparison only).
Writes partB_solvers.csv, partB_convergence.png, partB_path.png; prints everything quoted in the notes."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from w9paths import DATA, HERE, SEED
import vizlib
import reglib as R
import mylib as M

vizlib.style_defaults()
df = pd.read_csv(DATA / "clinic_costs.csv")
y = df.annual_cost_pkr.values.astype(float)
MEAS = ["age_years", "bmi", "severity_index", "chronic_conditions", "visits_year", "days_inpatient",
        "distance_km", "insured", "income_household_pkr"]
X1, n1 = R.design_matrix(df, MEAS, ["region"], True, True)
X2, n2 = R.design_matrix(df, MEAS, ["region"], True, False)
SRC = "Source: clinic_costs.csv (1,400 patient-years), Matrix 1 = 9 measured columns + intercept + 3 region dummies; synthetic data, CDB601220 Week 9."

# ------------------------------------------------------------------ B1
print("=== B1 by hand (ols_six) ===")
six = pd.read_csv(DATA / "ols_six.csv")
X6 = np.c_[np.ones(6), six.x1_staff_delta, six.x2_shift_delta]
y6 = six.y_throughput.values.astype(float)
XtX, Xty = X6.T @ X6, X6.T @ y6
b6 = np.linalg.solve(XtX, Xty)
e6 = y6 - X6 @ b6
print("X'X =\n", XtX, "\nX'y =", Xty, "\nbeta =", b6, "\ne =", e6, "\nsums Σe, Σx1e, Σx2e =", X6.T @ e6)
SSE, SST = e6 @ e6, ((y6 - y6.mean()) ** 2).sum()
print(f"SSE={SSE:g} SST={SST:g} SSR={SST-SSE:g} R2={M.r2(y6, X6 @ b6):.10f} sigma2={SSE/3:g} se={M.ols_se(X6, y6, b6)} t(b1)={b6[1]/M.ols_se(X6, y6, b6)[1]:.6f}")
x1only = np.c_[np.ones(6), six.x1_staff_delta]
print("regress y on x1 ALONE:", M.ols_qr(x1only, y6), "(beta1 = 8 again: orthogonal predictors)")
five = pd.read_csv(DATA / "ols_five.csv")
Xf = np.c_[np.ones(5), five.hours_studied]
yf = five.exam_score.values.astype(float)
bf = M.ols_qr(Xf, yf)
print(f"ols_five: beta={bf}, R2={M.r2(yf, Xf@bf):.10f} (10/11={10/11:.10f}), RMSE={M.rmse(yf, Xf@bf):.6f}, MAE={M.mae(yf, Xf@bf):.6f}")

# ------------------------------------------------------------------ B2
print("\n=== B2 five solvers on Matrix 1 ===")
sols, times = {}, {}
for k, f in M.SOLVERS.items():
    times[k], sols[k] = M.time_solver(f, X1, y, reps=20)
tab = R.solver_table(sols, n1)
print(tab.to_string() if hasattr(tab, "to_string") else tab)
am = R.agreement_matrix(sols)
print("agreement matrix (max abs difference):\n", am.to_string() if hasattr(am, "to_string") else am)
bq = sols["qr"]
worst = max(np.abs(sols[a] - sols[b]).max() for a in sols for b in sols)
print(f"worst disagreement between any two solvers: {worst:.3e}")
print("timing (ms, best of 20):", {k: round(v, 3) for k, v in times.items()})
for nm in ("severity_index", "visits_year", "insured"):
    print(f"beta({nm}) = {bq[n1.index(nm)]:+.2f}")
out = pd.DataFrame(sols, index=n1)
out.loc["time_ms"] = pd.Series(times)
out.loc["max_abs_diff_vs_qr"] = pd.Series({k: float(np.abs(v - bq).max()) for k, v in sols.items()})
out.to_csv(HERE / "partB_solvers.csv")

# ------------------------------------------------------------------ B3
print("\n=== B3 the same five on the singular Matrix 2 (no exception is caught) ===")
rows3 = []
for k, f in M.SOLVERS.items():
    try:
        with np.errstate(all="ignore"):
            b = f(X2, y)
        rows3.append((k, float(np.abs(b).max()), M.r2(y, X2 @ b)))
    except Exception as e:
        rows3.append((k, "raised " + type(e).__name__, ""))
for r in rows3:
    print("  ", r)
print("  Cholesky is the one that can refuse: np.linalg.cholesky raises LinAlgError only if a pivot is <= 0 in floating point.")
ba = M.ols_svd(X2, y)
print("  pinv: intercept and the four region dummies:", dict(zip(["intercept"] + n2[-4:], np.round(np.r_[ba[0], ba[-4:]], 1))))
print("  pinv returns the MINIMUM-NORM solution among all solutions that fit equally well; the 4 dummies and the intercept are only "
      "identified up to adding c to the intercept and subtracting c from every dummy, so the individual numbers are not identified.")
print("  identified quantities, which every solver that fits agrees on: dummy differences e.g. North-East =", round(ba[-3] - ba[-4], 2),
      "and the fitted values / R^2 =", round(M.r2(y, X2 @ ba), 6))

# ------------------------------------------------------------------ B4
print("\n=== B4 gradient descent ===")
Jopt = M.cost_linear(X1, y, bq)
print(f"optimum J (QR) = {Jopt:,.6f}")
raw = {}
for eta in (1e-1, 1e-6, 1e-12, 1e-14):
    b, h, k, v = M.gd_linear(X1, y, eta, max_iter=20000)
    raw[eta] = (b, h, k, v)
    verdict = f"{v} after {k} steps" if v == "DIVERGED" else f"{v} at {k:,} steps"
    print(f"  raw eta={eta:g}: {verdict}; final J = {h[-1]:.4e}; max|b - bQR| = {np.abs(b - bq).max():.4e}")
Xs, mu, sd = M.standardise(X1)
bs, hs, ks, vs = M.gd_linear(Xs, y, 0.5, max_iter=20000)
bb = M.back_transform(bs, mu, sd)
print(f"  standardised eta=0.5 ({vs}): {ks} iterations (stop rule max|grad|<=1e-11); final J = {hs[-1]:,.8f}; exact J = {Jopt:,.8f}; "
      f"max|b_back - bQR| = {np.abs(bb - bq).max():.3e}")
print("  mu/sd come from the training matrix itself here (whole file: this is a solver test, not a prediction).")
print("  hist: standardised J at steps 0/1/10/100/500:", [round(hs[i], 2) for i in (0, 1, 10, 100, 500)])

fig, ax = plt.subplots(figsize=(8.4, 5))
R.convergence_plot(ax, {"raw columns, eta = 1e-12 (stalled at 20,000 steps)": raw[1e-12][1],
                        "standardised, eta = 0.5 (converged)": hs}, target=Jopt)
ax.set_xscale("log")
ax.set_xlabel("iteration (log scale)")
ax.set_title(f"Same code, same data: raw columns are still ~50x above the optimum after 20,000 steps;\nstandardised reaches the exact J in {ks} steps",
             loc="left", fontsize=11, color=vizlib.PALETTE["ink"])
vizlib.save_fig(fig, HERE / "partB_convergence.png", SRC + " Diverged runs (eta 0.1, 1e-6) stop after 2-3 steps and are not drawn.")
plt.close(fig)

# ------------------------------------------------------------------ B5
x2 = np.c_[np.ones(len(df)), df.visits_year.values.astype(float)]
bq2 = M.ols_qr(x2, y)
b = np.zeros(2)
path = [tuple(b)]
ETA5, STEPS5 = 0.01, 300
for _ in range(STEPS5):
    g = -(x2.T @ (y - x2 @ b)) / len(y)
    b = b - ETA5 * g
    path.append(tuple(b))
print(f"\n=== B5 two-parameter path: exact solution {bq2}; after {STEPS5} steps at eta={ETA5} raw: {np.round(path[-1], 1)}")
fig, ax = plt.subplots(figsize=(7.4, 5.6))
R.descent_path_plot(ax, path, lambda a, c: M.cost_linear(x2, y, np.array([a, c])), (-2000, 16000), (-200, 3500), optimum=bq2)
ax.set_xlabel("intercept b0 (PKR)")
ax.set_ylabel("slope on visits_year b1 (PKR per visit)")
ax.set_title("The path leaps to the valley wall in a few steps (b1 overshoots to ~3,200), then\ncrawls along the floor: after 300 steps b0 is still ~7,500 rupees short",
             loc="left", fontsize=11, color=vizlib.PALETTE["ink"])
vizlib.save_fig(fig, HERE / "partB_path.png", "Source: clinic_costs.csv; cost ~ intercept + visits_year; raw columns, eta = 0.01, 300 steps from (0, 0).")
plt.close(fig)

# ------------------------------------------------------------------ B6
print("\n=== B6 oracle (comparison only) ===")
if R.has_sklearn():
    from sklearn.linear_model import LinearRegression
    bsk = LinearRegression(fit_intercept=False).fit(X1, y).coef_
    print(f"default sklearn (its tol=1e-6 is used as lstsq's cond, which truncates singular values below 1e-6*s_max; cond(X)=2.5e6 so one is dropped):")
    print(f"  max |sklearn - my QR| = {np.abs(bsk - bq).max():.3e}   J(sklearn) = {M.cost_linear(X1, y, bsk):,.1f} vs exact {Jopt:,.1f}")
    bsk2 = LinearRegression(fit_intercept=False, tol=1e-12).fit(X1, y).coef_
    print(f"sklearn with tol=1e-12 (nothing truncated): max |sklearn - my QR| = {np.abs(bsk2 - bq).max():.3e}   (brief: about 3.8e-9)")
else:
    print("scikit-learn not installed: oracle skipped")
