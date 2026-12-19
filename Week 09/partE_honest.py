"""Part E - the honest number: metrics, ROC/AUC, a cost-based threshold, and the price of the leaked column.
Writes partE_confusion/roc/pr/calibration/threshold.png and partE_threshold_table.csv; prints the numbers quoted in partE_note.md."""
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
SRC = "Source: screening_outcomes.csv; model fitted on 1,680 training rows (seed 9), evaluated on the 720 test rows; synthetic data."
df = pd.read_csv(DATA / "screening_outcomes.csv")
FEATS = ["age_years", "bmi", "glucose_mgdl", "sbp_mmhg", "family_history", "smoker", "activity_hrs_week"]
X = np.c_[np.ones(len(df)), df[FEATS].values.astype(float), (df.sex == "M").astype(float).values]
y = df.diagnosis.values.astype(float)
tr, te = M.published_split(len(df))
b, _, it = M.irls(X[tr], y[tr], max_iter=100, tol=1e-12)
ptr, pte = M.sigmoid(X[tr] @ b), M.sigmoid(X[te] @ b)
yte = y[te]
print(f"split {len(tr)}/{len(te)}; IRLS {it} iterations, train log-loss {M.logloss(X[tr], y[tr], b):.8f}")

# ------------------------------------------------------------------ E1
print("\n=== E1 ===")
prev = yte.mean()
print(f"test prevalence {prev:.6f}; accuracy of predicting 'clear' for everybody {1-prev:.6f}")
tp, fn, fp, tn = M.confusion(yte, (pte >= 0.5).astype(int))
print(f"t=0.50 TP/FN/FP/TN = {tp}/{fn}/{fp}/{tn}")
print(f"accuracy {M.accuracy(tp,fn,fp,tn):.6f} precision {M.precision(tp,fn,fp,tn):.6f} recall {M.recall(tp,fn,fp,tn):.6f} "
      f"F1 {M.f1(tp,fn,fp,tn):.6f} specificity {M.specificity(tp,fn,fp,tn):.6f}")
print(f"model accuracy minus do-nothing accuracy = {M.accuracy(tp,fn,fp,tn)-(1-prev):+.6f}")
fig, ax = plt.subplots(figsize=(5.6, 4.6))
R.confusion_plot(ax, tp, fn, fp, tn)
ax.set_title(f"At t = 0.50 the model finds {tp} of {tp+fn} diagnosed patients;\naccuracy {M.accuracy(tp,fn,fp,tn):.3f} vs {1-prev:.3f} for 'clear' for everybody", loc="left", fontsize=10.5)
fig.text(0.01, 0.015, "Rows = actual class, columns = predicted class, actual-positive on top (textbook orientation); sklearn.metrics.confusion_matrix is the opposite: negative first.",
         fontsize=7, wrap=True, color="#555555")
fig.subplots_adjust(bottom=0.2)
vizlib.save_fig(fig, HERE / "partE_confusion.png", SRC)
plt.close(fig)

# ------------------------------------------------------------------ E2
print("\n=== E2 ===")
ten = ["Q00005", "Q01578", "Q00204", "Q00841", "Q00444", "Q00678", "Q00484", "Q00250", "Q00641", "Q01644"]
pid = df.patient_id.values[te]
look = {k: (yte[i], pte[i]) for i, k in enumerate(pid)}
print("the ten patients (y, my p):", [(k, int(look[k][0]), round(look[k][1], 6)) for k in ten])
yy = np.array([look[k][0] for k in ten]); pp = np.array([look[k][1] for k in ten])
c, tot = M.concordant(yy, pp)
print(f"concordant pairs {c} of {tot}; AUC = {c/tot:.2f}")
ts, fpr, tpr, TP, FN, FP, TN = M.roc_sweep(yte, pte)
print(f"thresholds in the sweep (incl. one above the maximum): {len(ts)}")
a_tr, a_pair = M.auc_trapezoid(fpr, tpr), M.auc_pairs(yte, pte)
print(f"AUC trapezoid {a_tr:.8f}  concordant pairs {a_pair:.8f}")
if R.has_sklearn():
    from sklearn.metrics import roc_auc_score
    print(f"AUC sklearn (oracle, comparison only) {roc_auc_score(yte, pte):.8f}")
fig, ax = plt.subplots(figsize=(5.4, 5.2))
R.roc_plot(ax, fpr, tpr, auc=a_tr, label="honest model, 720 test rows", points=False)
ax.set_title("ROC: ranks a diagnosed patient above a clear one\n73.8 % of the time (chance is 50 %)", loc="left", fontsize=10.5)
vizlib.save_fig(fig, HERE / "partE_roc.png", SRC); plt.close(fig)
ts_pr, rec, prec = M.pr_sweep(yte, pte)
ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
fig, ax = plt.subplots(figsize=(5.4, 5.2))
R.pr_plot(ax, rec, prec, baseline=prev, ap=ap, label="honest model")
ax.set_title(f"Precision-recall: precision stays within a few times the {prev:.3f}\nprevalence baseline everywhere along the curve", loc="left", fontsize=10.5)
vizlib.save_fig(fig, HERE / "partE_pr.png", SRC); plt.close(fig)
print(f"average precision (step-wise) {ap:.4f} vs baseline {prev:.4f}")
fig, ax = plt.subplots(figsize=(5.4, 5.2))
cal = R.calibration_plot(ax, pte, yte, bins=10)
ax.set_title("Calibration: predicted probabilities track what happened\n(10 equal-count bins of 72 patients)", loc="left", fontsize=10.5)
vizlib.save_fig(fig, HERE / "partE_calibration.png", SRC); plt.close(fig)
print(cal.round(4).to_string())

# ------------------------------------------------------------------ E3
print("\n=== E3 threshold table (test rows) ===")
C_FP, C_FN = 4000, 180000
rows = []
for t in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90):
    c4 = M.confusion(yte, (pte >= t).astype(int))
    rows.append(dict(t=t, TP=c4[0], FN=c4[1], FP=c4[2], TN=c4[3], precision=M.precision(*c4), recall=M.recall(*c4),
                     F1=M.f1(*c4), accuracy=M.accuracy(*c4), cost_PKR=C_FP * c4[2] + C_FN * c4[1]))
tab = pd.DataFrame(rows)
print(tab.round(4).to_string(index=False))
tab.to_csv(HERE / "partE_threshold_table.csv", index=False)
grid = np.round(np.arange(0.01, 0.91, 0.01), 2)
def cost_at(yv, pv, t):
    c4 = M.confusion(yv, (pv >= t).astype(int)); return C_FP * c4[2] + C_FN * c4[1]
ctr = np.array([cost_at(y[tr], ptr, t) for t in grid])
cte = np.array([cost_at(yte, pte, t) for t in grid])
t_star = float(grid[ctr.argmin()])
print(f"break-even probability C_FP/(C_FP+C_FN) = {C_FP/(C_FP+C_FN):.4f}")
print(f"threshold with the lowest cost on the TRAIN rows (the one that may be chosen): t = {t_star:.2f}, train cost {ctr.min():,.0f} "
      f"-> per patient {ctr.min()/len(tr):,.0f}")
print(f"  at that t on the test rows: cost PKR {cost_at(yte, pte, t_star):,.0f} (per patient {cost_at(yte, pte, t_star)/len(te):,.0f}); "
      f"best possible on test, for reference, is t={grid[cte.argmin()]:.2f} at PKR {cte.min():,.0f}")
for t in (0.05, 0.10, 0.50):
    print(f"  t={t}: test cost PKR {cost_at(yte, pte, t):,.0f}")
print(f"  'treat nobody' (t=1.0): PKR {C_FN*int(yte.sum()):,.0f};   'refer everybody': PKR {C_FP*int((1-yte).sum()):,.0f}")
tg = np.round(np.arange(0.02, 0.91, 0.01), 2)
curves = {"precision": [], "recall": [], "F1": [], "accuracy": []}
for t in tg:
    c4 = M.confusion(yte, (pte >= t).astype(int))
    curves["precision"].append(M.precision(*c4)); curves["recall"].append(M.recall(*c4))
    curves["F1"].append(M.f1(*c4)); curves["accuracy"].append(M.accuracy(*c4))
fig, ax = plt.subplots(figsize=(7.2, 5.0))
R.threshold_plot(ax, tg, curves, chosen=t_star)
ax.set_title("Accuracy is highest where the model does nothing (t >= 0.5);\nthe cost-based threshold sits where recall is high", loc="left", fontsize=10.5)
vizlib.save_fig(fig, HERE / "partE_threshold.png", SRC + f" Chosen t = {t_star:g} minimises cost on the training rows."); plt.close(fig)

print("\n=== the leak ===")
Xl = np.c_[X, df.meds_dispensed.values.astype(float)]
bl, _, itl = M.irls(Xl[tr], y[tr], max_iter=100, tol=1e-12)
pl = M.sigmoid(Xl[te] @ bl)
c4 = M.confusion(yte, (pl >= 0.5).astype(int))
_, f2, t2, *_ = M.roc_sweep(yte, pl)
print(f"IRLS {itl} iterations; accuracy {M.accuracy(*c4):.6f} F1 {M.f1(*c4):.6f} AUC {M.auc_trapezoid(f2, t2):.6f}; "
      f"beta(meds_dispensed) {bl[-1]:+.5f}, odds ratio {np.exp(bl[-1]):.2f}")
print(f"  TP/FN/FP/TN = {c4}; cost at t=0.5 PKR {C_FP*c4[2]+C_FN*c4[1]:,.0f}; at chosen t={t_star}: PKR {cost_at(yte, pl, t_star):,.0f}")
print("  how it shows up without the dictionary: association of each column with the target")
m = df.meds_dispensed.values
print(f"    P(diagnosis=1 | meds=1) = {y[m==1].mean():.4f};  P(diagnosis=1 | meds=0) = {y[m==0].mean():.4f};  P(meds=1 | diagnosis=1) = {m[y==1].mean():.4f}")
for f in FEATS:
    print(f"    corr({f}, diagnosis) = {np.corrcoef(df[f].values, y)[0,1]:+.3f}")
print(f"    corr(meds_dispensed, diagnosis) = {np.corrcoef(m, y)[0,1]:+.3f}")
print("wrote partE_*.png partE_threshold_table.csv")
