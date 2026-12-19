"""Task F2 - break my own Part D3 PCA, one decision at a time.

Baseline = partD_pca.py: 24 measured columns, blanks median-filled, standardised.
Each variant changes exactly ONE thing. Reported per variant: PC1 share, k for 80/95%, elbow k,
PC1's top three loadings, and how far the first four axes moved from the baseline's
(subspace overlap: 1 = same four axes, 0 = unrelated; and |cos| between the two PC1s).
Writes partF_variants.csv and partF_variants.png.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from w8paths import CLEAN, HERE, SEED
import vizlib
from vizlib import PALETTE
import edalib as E

vizlib.style_defaults()
df = pd.read_csv(CLEAN / "screening_clean.csv")
derived = ["glucose_mmol", "ldl_calc_mgdl", "egfr"]
nuis = ["plate_well_noise", "machine_drift_units", "assay_counts_raw", "income_household_pkr"]
flags = ["consent_flag", "questionnaire_arm", "meds_dispensed", "diagnosis"]
num31 = [c for c in df.select_dtypes("number").columns if c not in flags]
core = [c for c in num31 if c not in derived + nuis]


def elbow_k(evr):                      # same rule as edalib.scree()
    d = -np.diff(evr)
    return int(np.argmax(d[:-1] - d[1:])) + 1


def run(X, cols, standardise=True):
    sc, comp, evr, _, _ = E.pca_fit(X, standardise)
    cum = np.cumsum(evr)
    top = np.argsort(-np.abs(comp[0]))[:3]
    return dict(cols=list(cols), comp=comp, evr=evr, scores=sc,
                pc1=evr[0] * 100, k80=int(np.searchsorted(cum, .8) + 1), k95=int(np.searchsorted(cum, .95) + 1),
                elbow=elbow_k(evr), top3=", ".join(f"{cols[j]} {comp[0][j]:+.2f}" for j in top))


def overlap(a, b, k=4):
    """Share of the baseline's first-k subspace recovered by the variant (shared columns only)."""
    sh = [c for c in a["cols"] if c in b["cols"]]
    ia = [a["cols"].index(c) for c in sh]
    ib = [b["cols"].index(c) for c in sh]
    A = a["comp"][:k][:, ia].T
    B = b["comp"][:k][:, ib].T
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    sub = float(np.linalg.norm(qa.T @ qb) ** 2 / k)
    c1 = float(abs(a["comp"][0][ia] @ b["comp"][0][ib]) /
               (np.linalg.norm(a["comp"][0][ia]) * np.linalg.norm(b["comp"][0][ib])))
    return sub, c1


med = df[core].fillna(df[core].median())
base = run(med.values, core)
rows = [("0 baseline: median fill, standardised, 24 cols, all rows", base)]

# (a) imputation strategy -----------------------------------------------------
mean_f = df[core].fillna(df[core].mean())
rows.append(("a1 mean fill instead of median", run(mean_f.values, core)))
cc = df[core].dropna()
rows.append((f"a2 complete cases only (n={len(cc):,} of 9,000)", run(cc.values, core)))
reg = med.copy()
ok = df.hba1c_pct.notna()
b = np.polyfit(df.glucose_mgdl[ok], df.hba1c_pct[ok], 1)
reg["hba1c_pct"] = df.hba1c_pct.where(ok, np.polyval(b, df.glucose_mgdl))
rows.append(("a3 hba1c regression-filled on glucose (others median)", run(reg.values, core)))
zero = df[core].fillna(0.0)
rows.append(("a4 blanks filled with 0 (a deliberately bad fill)", run(zero.values, core)))

# (b) standardising ------------------------------------------------------------
rows.append(("b1 NOT standardised (same 24 columns)", run(med.values, core, standardise=False)))
full31 = df[num31].fillna(df[num31].median())
rows.append(("b2 NOT standardised, all 31 cols (memo setup)", run(full31.values, num31, standardise=False)))

# (c) derived twins --------------------------------------------------------------
c27 = core + derived
rows.append(("c1 keep the 3 derived twins (27 cols)", run(df[c27].fillna(df[c27].median()).values, c27)))

# (d) drop the 5% most extreme rows on PC1 ----------------------------------------
cut = np.quantile(np.abs(base["scores"][:, 0]), 0.95)
keep = np.abs(base["scores"][:, 0]) <= cut
rows.append((f"d1 drop the 5% most extreme rows on PC1 (n={int(keep.sum()):,})", run(med.values[keep], core)))
rnd = np.random.default_rng(SEED).random(len(med)) > 0.05
rows.append(("d2 control: drop a RANDOM 5% of rows", run(med.values[rnd], core)))

out = []
for name, r in rows:
    sub, c1 = overlap(base, r)
    out.append({"variant": name, "pc1_pct": round(r["pc1"], 2), "k80": r["k80"], "k95": r["k95"], "elbow_k": r["elbow"],
                "pc1_top3_loadings": r["top3"], "first4_subspace_overlap": round(sub, 3), "pc1_cosine": round(c1, 3)})
T = pd.DataFrame(out)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(T.drop(columns="pc1_top3_loadings").to_string(index=False))
for _, r in T.iterrows():
    print(f"  {r.variant[:48]:50s} PC1 top 3: {r.pc1_top3_loadings}")
T.to_csv(HERE / "partF_variants.csv", index=False)

# sensitivity of the *label-free* number people quote most: PC1 share, and k95
print("\nrange of PC1 share across the standardised variants a1-a3, c1, d1, d2:",
      T.loc[T.variant.str[:2].isin(["a1", "a2", "a3", "c1", "d1", "d2"]), "pc1_pct"].agg(["min", "max"]).tolist())

# figure ---------------------------------------------------------------------------
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
lab = [v.split(" ")[0] for v in T.variant]
colr = [PALETTE["muted"] if l in ("0", "d2") else PALETTE["series"][0] for l in lab]
colr = [PALETTE["highlight"] if l in ("b1", "b2") else c for l, c in zip(lab, colr)]
y = np.arange(len(T))[::-1]
ax.barh(y, T.first4_subspace_overlap, color=colr)
ax.set_yticks(y)
ax.set_yticklabels([v[:64] for v in T.variant], fontsize=7.6)
for yi, v in zip(y, T.first4_subspace_overlap):
    ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlim(0, 1.12)
ax.set_xlabel("overlap of the first four axes with the baseline's (1 = identical)")
ax.set_title("Only skipping standardisation breaks the axes", loc="left", fontsize=11, color=PALETTE["ink"])
ax.spines[["top", "right"]].set_visible(False)
ax2.bar(np.arange(len(T)), T.pc1_pct, color=colr)
ax2.set_xticks(np.arange(len(T)))
ax2.set_xticklabels(lab, fontsize=8)
for i, v in enumerate(T.pc1_pct):
    ax2.text(i, v + 1.5, f"{v:.0f}" if v > 30 else f"{v:.1f}", ha="center", fontsize=7.6)
ax2.set_ylim(0, 112)
ax2.set_ylabel("PC1 share of variance (%)")
ax2.set_title("...and PC1 share goes from 18% to 38-100%", loc="left", fontsize=11, color=PALETTE["ink"])
ax2.spines[["top", "right"]].set_visible(False)
vizlib.save_fig(fig, HERE / "partF_variants.png",
                "Source: screening_clean.csv, 9,000 patients; one decision varied at a time from the Part D3 baseline. Orange = not standardised; grey = baseline and random-drop control. Synthetic data.")
plt.close(fig)
print("wrote partF_variants.csv, partF_variants.png")
