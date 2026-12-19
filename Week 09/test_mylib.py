"""test_mylib - every published checkpoint I can reach with mylib alone (no sklearn).

    python3 test_mylib.py          # prints PASS/FAIL per checkpoint, exit 1 if any FAIL
Notes on deliberate differences from the brief are printed as NOTE lines (platform-dependent
numerical noise on the singular matrix; iteration counts depend on the stopping rule).
"""
import sys
import numpy as np
import pandas as pd

from w9paths import DATA
import mylib as M
import reglib as R

cs_all = []


def S(title):
    cs = R.CheckSet(title)
    cs_all.append(cs)
    return cs


df = pd.read_csv(DATA / "clinic_costs.csv")
MEAS = ["age_years", "bmi", "severity_index", "chronic_conditions", "visits_year", "days_inpatient",
        "distance_km", "insured", "income_household_pkr"]
y = df.annual_cost_pkr.values.astype(float)
X1, n1 = R.design_matrix(df, MEAS, ["region"], True, True)
X2, n2 = R.design_matrix(df, MEAS, ["region"], True, False)

c = S("Task A")
a1, a2 = M.audit_design(X1, n1), M.audit_design(X2, n2)
c.check("matrix 1 shape", [a1["n"], a1["p"]], [1400, 13])
c.check("matrix 1 rank", a1["rank"], 13)
c.check("matrix 1 cond(X) 2.5180e6", a1["cond_X"] / 1e6, 2.5180, tol=1e-3)
c.check("matrix 2 rank", a2["rank"], 13)
c.check("matrix 2 cond(X) > 1e20 (brief 2.45e21; platform noise)", float(a2["cond_X"] > 1e20), 1)
sd_inc, sd_bmi = df.income_household_pkr.std(), df.bmi.std()
c.check("sd(income)", sd_inc, 248695.00, tol=0.01)
c.check("sd(bmi)", sd_bmi, 4.6900, tol=1e-4)
c.check("scale ratio 53,027x", sd_inc / sd_bmi, 53027, tol=1)
c.report()

c = S("Task B")
six = pd.read_csv(DATA / "ols_six.csv")
Xs6 = np.c_[np.ones(6), six.x1_staff_delta, six.x2_shift_delta]
y6 = six.y_throughput.values.astype(float)
b6 = M.ols_solve(Xs6, y6)
c.check("X'X = diag(6,4,6)", np.diag(Xs6.T @ Xs6), [6, 4, 6])
c.check("X'y", Xs6.T @ y6, [300, 32, 18])
c.check("beta", b6, [50, 8, 3])
c.check("residuals", y6 - Xs6 @ b6, [1, -1, -2, 2, 1, -1])
c.check("R2 = 155/161", M.r2(y6, Xs6 @ b6), 155 / 161)
c.check("se(beta)", M.ols_se(Xs6, y6, b6), [0.816497, 1.0, 0.816497])
five = pd.read_csv(DATA / "ols_five.csv")
Xf = np.c_[np.ones(5), five.hours_studied]
yf = five.exam_score.values.astype(float)
bf = M.ols_qr(Xf, yf)
c.check("ols_five beta", bf, [20, 10])
c.check("ols_five R2", M.r2(yf, Xf @ bf), 10 / 11)
c.check("ols_five RMSE", M.rmse(yf, Xf @ bf), 4.472136)
c.check("ols_five MAE", M.mae(yf, Xf @ bf), 4.0)
sols = {k: f(X1, y) for k, f in M.SOLVERS.items()}
worst = max(np.abs(sols[a] - sols[b]).max() for a in sols for b in sols)
c.check("worst solver disagreement < 4e-9", float(worst < 4e-9), 1)
ix = {k: n1.index(k) for k in ("severity_index", "visits_year", "insured")}
c.check("beta severity / visits / insured", [sols["qr"][ix[k]] for k in ix], [2817.22, -591.49, -1353.04], tol=0.01)
bq = sols["qr"]
c.check("J optimum", M.cost_linear(X1, y, bq), 3148538.297439, tol=1e-3)
for eta, v in ((1e-1, "DIVERGED"), (1e-6, "DIVERGED"), (1e-12, "stalled"), (1e-14, "stalled")):
    _, h, k, verdict = M.gd_linear(X1, y, eta)
    c.check(f"raw GD eta={eta:g} verdict {v}", float(verdict == v), 1)
b_, h_, k_, v_ = M.gd_linear(X1, y, 1e-12)
c.check("raw GD 1e-12 max|b-bQR| = 8374.56", np.abs(b_ - bq).max(), 8374.56, tol=0.01)
Xs, mu, sd = M.standardise(X1)
bs, hs, ks, vs = M.gd_linear(Xs, y, 0.5)
c.check("standardised GD converged", float(vs == "converged"), 1)
c.check("standardised GD J = exact J", hs[-1], M.cost_linear(X1, y, bq), tol=1e-6)
c.check("back-transformed |b - bQR| < 1e-9", float(np.abs(M.back_transform(bs, mu, sd) - bq).max() < 1e-9), 1)
c.report()

c = S("Task C")
tr, te = M.published_split(len(df))
c.check("split 979/421", [len(tr), len(te)], [979, 421])
Xh = X1
Xm = np.c_[X1, df.cost_outpatient_pkr.values]
for nm, X, exp in (("memo", Xm, (0.930530, 0.938909, 0.929594, 1547.41)), ("honest", Xh, (0.827416, 0.835934, 0.825272, 2535.87))):
    b = M.ols_qr(X[tr], y[tr])
    c.check(f"{nm}: train R2", M.r2(y[tr], X[tr] @ b), exp[0])
    c.check(f"{nm}: test R2", M.r2(y[te], X[te] @ b), exp[1])
    c.check(f"{nm}: adj R2", M.adj_r2(y[tr], X[tr] @ b, X.shape[1]), exp[2])
    c.check(f"{nm}: test RMSE", M.rmse(y[te], X[te] @ b), exp[3], tol=0.01)
b = M.ols_qr(Xh[tr], y[tr])
c.check("honest test MAE", M.mae(y[te], Xh[te] @ b), 2018.15, tol=0.01)
c.check("sd(annual_cost)", y.std(ddof=1), 6100.60, tol=0.01)
x1 = np.c_[np.ones(len(df)), df.visits_year]
x2 = np.c_[x1, df.severity_index]
bs1, bs2 = M.ols_qr(x1, y), M.ols_qr(x2, y)
c.check("simple beta(visits)", bs1[1], 1711.87, tol=0.01)
c.check("multiple beta(visits), beta(severity)", [bs2[1], bs2[2]], [-572.65, 2837.24], tol=0.01)
c.check("R2 simple / multiple", [M.r2(y, x1 @ bs1), M.r2(y, x2 @ bs2)], [0.484902, 0.803884])
bt = M.ols_qr(Xh[tr], y[tr])
se = M.ols_se(Xh[tr], y[tr], bt)
c.check("coef table intercept / severity beta", [bt[0], bt[n1.index("severity_index")]], [8196.6588, 2756.1647], tol=1e-3)
c.check("t(severity)", bt[n1.index("severity_index")] / se[n1.index("severity_index")], 31.2329, tol=1e-3)
c.report()

c = S("Task D")
lg = pd.read_csv(DATA / "logit_four.csv")
Xl = np.c_[np.ones(4), lg.hours_studied]
yl = lg.passed.values.astype(float)
z0 = np.zeros(2)
c.check("p at 0", M.sigmoid(Xl @ z0), [0.5] * 4)
c.check("J at 0 = ln2", M.logloss(Xl, yl, z0), np.log(2), tol=1e-10)
g0 = Xl.T @ (M.sigmoid(Xl @ z0) - yl) / 4
c.check("grad (db, dw)", g0, [0.0, -0.5])
b1 = z0 - 1.0 * g0
c.check("after one step (b, w)", b1, [0.0, 0.5])
c.check("p after step", M.sigmoid(Xl @ b1), [0.622459, 0.731059, 0.817574, 0.880797])
c.check("J after step", M.logloss(Xl, yl, b1), 0.6539199902, tol=1e-9)
so = pd.read_csv(DATA / "screening_outcomes.csv")
NUM = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg", "family_history", "smoker", "activity_hrs_week"]
Xo, no = R.design_matrix(so, NUM, ["sex"], True, True)
yo = so.diagnosis.values.astype(float)
tro, teo = M.published_split(len(so))
c.check("split 1680/720", [len(tro), len(teo)], [1680, 720])
bi, hi, ki = M.irls(Xo[tro], yo[tro])
c.check("IRLS log-loss", hi[-1], 0.28036271, tol=1e-8)
c.check("IRLS intercept / glucose / family / activity", [bi[0], bi[no.index("glucose_mgdl")], bi[no.index("family_history")],
                                                       bi[no.index("activity_hrs_week")]], [-10.861764, 0.031866, 0.769996, -0.173354], tol=1e-6)
c.check("odds ratio family_history", np.exp(bi[no.index("family_history")]), 2.15976, tol=1e-5)
c.report()

c = S("Task E")
pt = M.sigmoid(Xo[teo] @ bi)
yt = yo[teo]
cm = M.confusion(yt, (pt >= 0.5).astype(int))
c.check("prevalence", yt.mean(), 0.076389, tol=1e-6)
c.check("confusion TP FN FP TN", cm, [1, 54, 5, 660])
c.check("accuracy / precision / recall / F1 / spec",
        [M.accuracy(*cm), M.precision(*cm), M.recall(*cm), M.f1(*cm), M.specificity(*cm)],
        [0.918056, 0.166667, 0.018182, 0.032787, 0.992481], tol=1e-6)
ts, fpr, tpr, *_ = M.roc_sweep(yt, pt)
c.check("thresholds in sweep (720 + the t=inf start = 721)", len(ts), 721)
c.check("AUC trapezoid = pairs", [M.auc_trapezoid(fpr, tpr), M.auc_pairs(yt, pt)], [0.73834586, 0.73834586], tol=1e-8)
Xl2 = np.c_[Xo, so.meds_dispensed.values]
bl, hl, kl = M.irls(Xl2[tro], yo[tro])
pl = M.sigmoid(Xl2[teo] @ bl)
cml = M.confusion(yt, (pl >= 0.5).astype(int))
c.check("leaked: accuracy / F1 / AUC / beta(meds)", [M.accuracy(*cml), M.f1(*cml), M.auc_pairs(yt, pl), bl[-1]],
        [0.966667, 0.796610, 0.968530, 6.42007], tol=1e-5)
cs_all[-1].report()
ok = all(all(r for _, r in cs.results) for cs in cs_all)
sys.exit(0 if ok else 1)
