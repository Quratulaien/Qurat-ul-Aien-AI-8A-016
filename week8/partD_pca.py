"""Part D - PCA. D1 checks the hand derivation, D2 reproduces the memo's claim, D3 does it properly.

Writes partD_scree.png, partD_scores.png, partD_loadings.md. Median-fill below is descriptive only
(fitted on all 9,000 rows) - see partE_note.md for what would move inside a pipeline.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from w8paths import CLEAN, DATA, HERE, SEED
import vizlib
from vizlib import PALETTE, MARKERS
import edalib as E

vizlib.style_defaults()
INK, SOFT = PALETTE["ink"], PALETTE["ink_soft"]
SRC = "Source: screening_clean.csv (9,000 patients; blanks median-filled for PCA, descriptive use only). Synthetic data, CDB601220 Week 8."

# ================================================================ D1 =========
print("=== D1: five-patient check (all three routes) ===")
five = pd.read_csv(DATA / "pca_five.csv")
X = five[["bmi", "sbp_mmhg"]].values.astype(float)
mu, sd = X.mean(0), X.std(0, ddof=1)
print("mean", mu, "sd(ddof=1)", sd.round(6))
Z = (X - mu) / sd
print("z =\n", Z.round(5))
S = np.cov(Z, rowvar=False)
print("S =\n", S)
vals, vecs = np.linalg.eigh(S)
o = np.argsort(-vals)
vals, vecs = vals[o], vecs[:, o]
print("eigenvalues", vals.round(10))
print("eigenvectors (columns)", vecs.round(6).tolist())
print("w1 . w2 =", float(vecs[:, 0] @ vecs[:, 1]))
scores_hand = Z @ vecs
print("scores (hand route, up to sign)\n", scores_hand.round(5))
print("var of scores (ddof=1)", scores_hand.var(0, ddof=1).round(10))
print("evr", (vals / vals.sum()).round(10))
sc, comp, evr, _, _ = E.pca_fit(X, True)
print("edalib.pca_fit  eigenvalue-evr", evr.round(10), " |scores| match hand:", np.allclose(np.abs(sc), np.abs(scores_hand)))
try:
    from sklearn.decomposition import PCA
    p = PCA().fit(Z)
    print("sklearn evr", p.explained_variance_ratio_.round(10),
          " |scores| match hand:", np.allclose(np.abs(p.transform(Z)), np.abs(scores_hand)))
    print("sklearn explained_variance_", p.explained_variance_.round(10))
except ImportError:
    print("scikit-learn missing; Part D1 still agrees across hand and edalib")

# ================================================================ D2 =========
print("\n=== D2: the memo's claim ===")
df = pd.read_csv(CLEAN / "screening_clean.csv")
derived = ["glucose_mmol", "ldl_calc_mgdl", "egfr"]
nuis = ["plate_well_noise", "machine_drift_units", "assay_counts_raw", "income_household_pkr"]
flags = ["consent_flag", "questionnaire_arm", "meds_dispensed", "diagnosis"]
num31 = [c for c in df.select_dtypes("number").columns if c not in flags]
print("numeric panel columns:", len(num31))
filled = df.copy()
filled[num31] = filled[num31].fillna(filled[num31].median())
ss = E.scale_sensitivity(filled, num31, target=0.95)
for k in ("raw", "standardised"):
    print(k, ss[k])
print("raw PC1 column:", ss["raw_pc1_column"], "| largest raw variance:", ss["largest_raw_variance"],
      f"| max/min variance ratio {ss['variance_ratio_max_min']:.2e}")
v = filled[num31].var(ddof=1)
print(f"income share of raw total variance: {v['income_household_pkr']/v.sum():.6%}")
print(f"sd income {filled.income_household_pkr.std():,.0f}; sd creatinine {filled.creatinine_mgdl.std():.2f}")
_, comp31, evr31, _, _ = E.pca_fit(filled[num31].values, True)
cum31 = np.cumsum(evr31)
print("standardised: PC1/2/3 %", (evr31[:3] * 100).round(2), "k for 80/90/95:",
      [int(np.searchsorted(cum31, t) + 1) for t in (.8, .9, .95)])
print("PC1 top-3 loadings:", [(num31[j], round(float(comp31[0][j]), 3)) for j in np.argsort(-np.abs(comp31[0]))[:3]])
cc = df[num31].dropna()
_, _, e_cc, _, _ = E.pca_fit(cc.values, True)
print(f"complete rows only: n={len(cc):,}; standardised PC1 {e_cc[0]*100:.2f}%")

# ================================================================ D3 =========
print("\n=== D3: PCA done properly ===")
core = [c for c in num31 if c not in derived + nuis]
print(f"{len(num31)} -> {len(core)} columns; dropped derived {derived} and nuisance {nuis}")
Xc = df[core].fillna(df[core].median())
scores, comp, evr, centre, scale = E.pca_fit(Xc.values, True)
# sign convention: the largest-magnitude loading of each component is made positive (signs are arbitrary)
sgn = np.sign(comp[np.arange(comp.shape[0]), np.abs(comp).argmax(1)])
comp = comp * sgn[:, None]
scores = scores * sgn[None, :]
cum = np.cumsum(evr)
print("scree % PC1..PC10:", (evr[:10] * 100).round(1))
print("cumulative % PC1..PC5:", (cum[:5] * 100).round(1))
ks = {t: int(np.searchsorted(cum, t) + 1) for t in (.8, .9, .95)}
print("k for 80/90/95%:", ks)
print("first differences of first six:", (-np.diff(evr[:7]) * 100).round(1))

fig, ax = plt.subplots(figsize=(8.4, 5.2))
k_e, k_t = E.scree(ax, evr, target=0.95)
print("scree(): elbow k =", k_e, " 95% k =", k_t)
K = 4                                     # chosen
ax.axvline(K, color=PALETTE["series"][2], lw=2.2)
ax.annotate(f"CHOSEN k = {K}\nrule: elbow - the drops stop being large after PC4\n(keeps {cum[K-1]*100:.0f}% of variance)",
            (K, evr[K-1] * 100 + 1), xytext=(5.3, 26), textcoords="data", fontsize=8.5, color=PALETTE["series"][2],
            arrowprops=dict(arrowstyle="-", color=PALETTE["series"][2]))
ax.text(ks[.95] - 0.3, 40, f"95% rule would need k = {ks[.95]}\nof 24 columns: not a reduction", fontsize=8.5, color=PALETTE["series"][1], ha="right")
ax.legend(frameon=False, loc="center right", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"Four components hold {cum[3]*100:.0f}% of the variance in 24 measured columns;\n"
             f"the 95% rule would need {ks[.95]}, so I keep k = {K} (elbow)", loc="left", fontsize=11.5, color=INK)
vizlib.save_fig(fig, HERE / "partD_scree.png", SRC + " Bars: % per component; line: cumulative.")
plt.close(fig)

lt = E.loading_table(comp, core, k=4, top=5)
print(lt.to_string())

names = {
    "PC1": "Metabolic load: weight, glucose, lipids",
    "PC2": "Blood count and nutrition status",
    "PC3": "Kidney and liver enzyme level",
    "PC4": "Blood pressure and pulse",
}
md = ["# Part D3 - loadings (24 measured columns, standardised, k = 4 chosen by the elbow)", "",
      "Median-filled blanks (descriptive PCA; fitted on all 9,000 rows). Signs of a component are arbitrary; read the pattern.", "",
      "| Component | % var | Five largest loadings | A five-word name |", "|---|---|---|---|"]
for i in range(4):
    top = np.argsort(-np.abs(comp[i]))[:5]
    md.append(f"| PC{i+1} | {evr[i]*100:.1f} | " + ", ".join(f"`{core[j]}` {comp[i][j]:+.2f}" for j in top) + f" | {names['PC%d' % (i+1)]} |")
md += ["", "Cumulative % PC1-PC5: " + ", ".join(f"{x:.1f}" for x in cum[:5] * 100),
       f"k for 80% / 90% / 95%: {ks[.8]} / {ks[.9]} / {ks[.95]} of 24.", "",
       "## Why k = 4, and what the other rule would have said", "",
       f"I used the **elbow** (largest bend in the scree; first differences of the first six components are "
       + ", ".join(f"{x:.1f}" for x in (-np.diff(evr[:7]) * 100)[:6]) + f" points - the drops stay large through PC4 and fall to about 0.6 afterwards). "
       f"The **95% rule** would have given k = {ks[.95]}, keeping nineteen of twenty-four axes, which is not a reduction and yields axes nobody can name. "
       f"k = 4 keeps {cum[3]*100:.0f}% of the variance, with four components each of which is clinically coherent. The price is the other {100-cum[3]*100:.0f}%: "
       "Task E measures what that costs a model (it is small: 0.854 vs 0.871 accuracy).", "",
       "## Reading PC1 honestly", "",
       "PC1 is not simply 'the metabolic component': `hdl_mgdl` loads at **-0.35** against +0.35 to +0.41 for glucose, BMI, triglycerides and HbA1c. "
       "A negative loading is not a small loading - HDL falls as the others rise, so PC1 is a *contrast*: high PC1 = heavy, high-glucose, high-triglyceride, low-HDL. "
       "PCA was never told these columns were related; the four components are clinically coherent groups it found by itself, which is the point.", "",
       "## Variance is not importance", "",
       "PC1 is the direction of greatest spread, not greatest relevance to `diagnosis`. See `edalib.variance_vs_signal` in `partE_reduce.py`."]
(HERE / "partD_loadings.md").write_text("\n".join(md) + "\n")

fig, ax = plt.subplots(figsize=(7.6, 6.2))
rng = np.random.default_rng(SEED)
idx = rng.permutation(len(scores))[:3000]                     # declared: 3,000 of 9,000 points drawn
pos = df.diagnosis.values[idx] == 1
ax.scatter(scores[idx][~pos, 0], scores[idx][~pos, 1], s=7, alpha=0.30, color=PALETTE["series"][0], marker="o", linewidths=0, label="screen negative")
ax.scatter(scores[idx][pos, 0], scores[idx][pos, 1], s=9, alpha=0.45, color=PALETTE["series"][1], marker="^", linewidths=0, label="screen positive")
ax.set_xlabel(f"PC1 - metabolic load ({evr[0]*100:.1f}% of variance)")
ax.set_ylabel(f"PC2 - blood count and nutrition ({evr[1]*100:.1f}%)")
ax.axhline(0, color=PALETTE["grid"], lw=0.8)
ax.axvline(0, color=PALETTE["grid"], lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("Positive screens drift towards high PC1 (the metabolic axis)\nbut overlap the negatives almost everywhere", loc="left", fontsize=11.5, color=INK)
fig.text(0.01, -0.01, "Caption: two components keep only %.0f%% of the variance, so this is a shadow of 24-D data, not a map of it. Overlap here is not evidence of no structure\n"
         "and separation here would not prove groups. 3,000 of 9,000 patients drawn (seed %d); colour is shown only after the fact - PCA never saw `diagnosis`." % ((evr[0]+evr[1])*100, SEED),
         fontsize=7.6, color=SOFT, ha="left", va="top")
vizlib.save_fig(fig, HERE / "partD_scores.png", SRC)
plt.close(fig)
print("mean PC1 score, positive vs negative screen:", scores[df.diagnosis == 1, 0].mean().round(2), scores[df.diagnosis == 0, 0].mean().round(2))
print("wrote partD_scree.png, partD_scores.png, partD_loadings.md")
