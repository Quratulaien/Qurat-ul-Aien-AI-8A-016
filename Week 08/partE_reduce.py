"""Part E - reduce, select, and report an honest number.

E1 the 'after' column; E2 selection vs extraction (all inside pipelines, 5-fold stratified CV);
E3 the memo's 66% refuted with honest_vs_leaked(). Prints every number quoted in partE_note.md.
"""
import warnings
import numpy as np
import pandas as pd

from w8paths import CLEAN, SEED
import edalib as E

warnings.filterwarnings("ignore")
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier

np.random.seed(SEED)
df = pd.read_csv(CLEAN / "screening_clean.csv")
derived = ["glucose_mmol", "ldl_calc_mgdl", "egfr"]
nuis = ["plate_well_noise", "machine_drift_units", "assay_counts_raw", "income_household_pkr"]
flags = ["consent_flag", "questionnaire_arm", "meds_dispensed", "diagnosis"]
num31 = [c for c in df.select_dtypes("number").columns if c not in flags]
core = [c for c in num31 if c not in derived + nuis]
y = df.diagnosis.values
CV = StratifiedKFold(5, shuffle=True, random_state=0)      # same folds for every model


def score(model, X, y=y):
    r = cross_validate(model, X, y, cv=CV, scoring=["accuracy", "roc_auc"])
    return r["test_accuracy"].mean(), r["test_roc_auc"].mean()


def pipe(*steps, model=None):
    # imputer and scaler are INSIDE the pipeline: learned from training folds only
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), *steps,
                     ("model", model or LogisticRegression(max_iter=5000))])


# ================================================================== E1 =======
print("=== E1: the column that must not be there ===")
print(f"majority-class baseline: {max(y.mean(), 1 - y.mean()):.4f}")
a, _ = score(LogisticRegression(max_iter=1000), df[["meds_dispensed"]].values)
print(f"meds_dispensed alone, 5-fold accuracy: {a:.4f}")
a24, u24 = score(pipe(), df[core].values)
print(f"24 core columns, logistic: accuracy {a24:.4f}  AUC {u24:.4f}")
am, um = score(pipe(), df[core + ["meds_dispensed"]].values)
print(f"24 core + meds_dispensed : accuracy {am:.4f}  AUC {um:.4f}")
print(f"r(diagnosis, meds_dispensed) = {df.diagnosis.corr(df.meds_dispensed):+.4f}")

# ================================================================== E2 =======
print("\n=== E2: selection against extraction (24 core columns) ===")
Xc = df[core]
Z = (Xc.fillna(Xc.median()) - Xc.fillna(Xc.median()).mean()) / Xc.fillna(Xc.median()).std()
Xall31 = df[num31].fillna(df[num31].median())
vt_std = VarianceThreshold(0.01).fit((Xall31 - Xall31.mean()) / Xall31.std())
vt_raw = VarianceThreshold(0.01).fit(Xall31)
print("VarianceThreshold(0.01), standardised 31 cols: dropped", int((~vt_std.get_support()).sum()))
print("VarianceThreshold(0.01), raw 31 cols: dropped", [c for c, k in zip(num31, vt_raw.get_support()) if not k],
      "variance", [round(float(Xall31[c].var()), 6) for c, k in zip(num31, vt_raw.get_support()) if not k], "(consent_flag is in this 31-col view only if numeric, see below)")
print("  (the 31 columns above exclude the 0/1 flags; with consent_flag included:)")
rawf = df[num31 + ["consent_flag"]].fillna(df[num31 + ["consent_flag"]].median())
vt2 = VarianceThreshold(0.01).fit(rawf)
print("  dropped:", [(c, round(float(rawf[c].var()), 6)) for c, k in zip(rawf.columns, vt2.get_support()) if not k])
print("constant_columns (scale-free):")
print(E.constant_columns(df, num31 + ["consent_flag"]).head(3).to_string(index=False))
cm = df[num31].corr().abs()
partners = sorted({c for c in num31 for d in num31 if c != d and cm.loc[c, d] > 0.95})
print("columns with a |r|>0.95 partner:", partners)
skb = SelectKBest(f_classif, k=10).fit(Z.values, y)
keep10 = [c for c, k in zip(core, skb.get_support()) if k]
print("SelectKBest(f_classif, k=10) on the 24 core columns keeps:", keep10)
skb31 = SelectKBest(f_classif, k=10).fit((Xall31 - Xall31.mean()) / Xall31.std(), y)
print("  ... on all 31 columns it keeps:", [c for c, k in zip(num31, skb31.get_support()) if k],
      "<- both glucose columns: a filter cannot see redundancy")

rows = [("All 24 columns", *score(pipe(), Xc.values))]
rows.append(("SelectKBest(k=10), inside the pipeline", *score(pipe(("select", SelectKBest(f_classif, k=10))), Xc.values)))
rows.append(("LDA, 1 component", *score(pipe(("lda", LinearDiscriminantAnalysis(n_components=1)), model=LogisticRegression()), Xc.values)))
for k in (2, 4, 6, 10, 19, 24):
    tag = {4: " (elbow)", 19: " (95% rule)"}.get(k, "")
    rows.append((f"PCA, k = {k}{tag}", *score(pipe(("pca", PCA(k, random_state=SEED))), Xc.values)))
tab = pd.DataFrame(rows, columns=["Model", "Accuracy", "AUC"]).round(4)
print(tab.to_string(index=False))
tab.to_csv("partE_scores.csv", index=False)

print("\nvariance is not importance (variance_vs_signal, raw variance on 24 core columns):")
vs = E.variance_vs_signal(df[core].fillna(df[core].median()), core, "diagnosis") if False else None
d_ = df[core].fillna(df[core].median()).assign(diagnosis=df.diagnosis)
Zs = (d_[core] - d_[core].mean()) / d_[core].std()
Zs["diagnosis"] = d_.diagnosis
vs = E.variance_vs_signal(Zs, core, "diagnosis")
print("standardised: every column share = 1/24; association with diagnosis |r| ranges "
      f"{vs.abs_r_with_target.min():.3f} .. {vs.abs_r_with_target.max():.3f}; top by |r|:",
      vs.abs_r_with_target.sort_values(ascending=False).head(4).round(3).to_dict())

# t-SNE / distance fidelity (numbers only, no t-SNE figure is submitted)
from sklearn.manifold import TSNE
rs = np.random.default_rng(SEED)
sub = rs.choice(len(Z), 1500, replace=False)
Xs = Z.values[sub]
pcs = PCA(2, random_state=SEED).fit_transform(Xs)
print("\ndistance_fidelity (Spearman), 1,500 patients, 24-D:")
print("  PCA 2-D:", E.distance_fidelity(Xs, pcs)["spearman_r"])
emb = {}
for perp in (5, 30, 50):
    emb[perp] = TSNE(2, perplexity=perp, random_state=SEED, init="pca").fit_transform(Xs)
    print(f"  t-SNE perplexity {perp}:", E.distance_fidelity(Xs, emb[perp])["spearman_r"])
e2 = TSNE(2, perplexity=30, random_state=SEED + 1, init="random").fit_transform(Xs)
print("  two t-SNE runs (p=30, different seed), between embeddings:", E.distance_fidelity(emb[30], e2)["spearman_r"])
noise = rs.standard_normal((1200, 24))
print("  t-SNE of 1,200 x 24 pure Gaussian noise vs the noise:",
      E.distance_fidelity(noise, TSNE(2, perplexity=30, random_state=SEED, init="pca").fit_transform(noise))["spearman_r"])

# a place where duplicates DO matter: a memorising model
print("\nduplicates: where they matter (1-NN memorises a re-submitted patient)")
base = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
Xb = SimpleImputer(strategy="median").fit_transform(base[core])
Xb = StandardScaler().fit_transform(Xb)
yb = base.diagnosis.values
clean_acc = cross_validate(KNeighborsClassifier(1), Xb, yb, cv=CV)["test_score"].mean()
dups = base.sample(300, random_state=SEED)                      # 300 surplus re-submissions, as in the raw file
Xd = np.vstack([Xb, Xb[dups.index]])
yd = np.r_[yb, yb[dups.index]]
dup_acc = cross_validate(KNeighborsClassifier(1), Xd, yd, cv=CV)["test_score"].mean()
print(f"  1-NN accuracy: de-duplicated {clean_acc:.4f}  vs with 300 re-submissions left in {dup_acc:.4f}  "
      "(prevalence moved only 0.06 pp, but a copy in the training fold answers its twin in the test fold)")

# ================================================================== E3 =======
print("\n=== E3: the memo's fourth claim ===")
pilot = df[df.cohort == "pilot"].copy()
Xp = pilot[num31].fillna(pilot[num31].median()).values
yp = pilot.questionnaire_arm.values
print(f"pilot rows {len(pilot)}, arm balance {int((yp==0).sum())}/{int((yp==1).sum())}  (arm 0 / arm 1), chance = {max(yp.mean(),1-yp.mean()):.4f}")
print(f"r(diagnosis, questionnaire_arm) = {df.diagnosis.corr(df.questionnaire_arm):+.4f}")
res = E.honest_vs_leaked(Xp, yp, k=10, seeds=range(10), interactions=True)
print("with 496 pairwise products, k=10:", {k: v for k, v in res.items() if k != "note"})
res2 = E.honest_vs_leaked(Xp, yp, k=8, seeds=range(10), interactions=False)
print("no interactions, k=8        :", {k: v for k, v in res2.items() if k != "note"})
Xf = df[num31].fillna(df[num31].median()).values
resf = E.honest_vs_leaked(Xf, df.questionnaire_arm.values, k=10, seeds=range(3), interactions=True)
print("all 9,000 rows (3 seeds)    :", {k: v for k, v in resf.items() if k != "note"})
print(f"gap at 200 = {res['gap']:+.4f}; gap at 9,000 = {resf['gap']:+.4f}; ratio {resf['gap']/res['gap']:.2f}")
print("done")
