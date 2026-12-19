"""Part C - four EDA figures (distribution, relationship/reversal, correlation, map).

Reads clean/*.csv. Writes partC_1.png .. partC_4.png (300 dpi) and prints every
number quoted in a title or caption, so each claim can be checked against the run.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from w8paths import CLEAN, HERE, DATA
import vizlib
from vizlib import PALETTE, MARKERS
import edalib as E
import geolib

vizlib.style_defaults()
df = pd.read_csv(CLEAN / "screening_clean.csv")
reg = pd.read_csv(CLEAN / "district_health_clean.csv")
SRC = "Source: screening_panel.csv, cleaned by partA_process.py (9,000 patients, one row each); synthetic data, CDB601220 Week 8."

C0, C1, C2 = PALETTE["series"]
INK, SOFT = PALETTE["ink"], PALETTE["ink_soft"]

# ---- palette check (declared, not trusted) --------------------------------
print("palette CVD check (deuteranopia):")
vizlib.cvd_report(PALETTE["series"])
print("  worst pair dE (OKLab), deutan:", vizlib.worst_pair(PALETTE["series"], "deutan"))
print("  identity is also carried by marker shape and direct labels, never colour alone\n")


def caption(fig, text):
    fig.text(0.01, 0.005, text, fontsize=8.5, color=INK, ha="left", va="bottom", style="italic")


# =========================================================== 1. DISTRIBUTION ==
crp = df.crp_mgl.dropna()
fe = E.outlier_fences(crp)
print("FIG 1 crp_mgl:", fe, f"mean {crp.mean():.2f} median {crp.median():.2f} skew {crp.skew():.2f}")
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                              gridspec_kw={"height_ratios": [4, 1.2], "hspace": 0.06})
bw = 0.5
bins = np.arange(0, crp.max() + bw, bw)
ax.hist(crp, bins=bins, color=C0, edgecolor="white", linewidth=0.4)
ax.axvline(crp.median(), color=C1, lw=1.6)
ax.axvline(crp.mean(), color=C2, lw=1.6, ls="--")
ax.axvline(fe["iqr_fence"][1], color=SOFT, lw=1, ls=":")
ax.axvline(fe["z_fence"][1], color=SOFT, lw=1, ls=":")
ymax = ax.get_ylim()[1]
ax.text(crp.median() + 0.15, ymax * 0.92, f"median {crp.median():.2f}", color=C1, fontsize=9, va="top")
ax.text(crp.mean() + 0.15, ymax * 0.78, f"mean {crp.mean():.2f}", color=C2, fontsize=9, va="top")
ax.text(fe["iqr_fence"][1] + 0.15, ymax * 0.55, f"IQR fence {fe['iqr_fence'][1]:.1f}\nflags {fe['iqr_flagged']}", fontsize=8, color=SOFT)
ax.text(fe["z_fence"][1] + 0.15, ymax * 0.35, f"z>3 fence {fe['z_fence'][1]:.1f}\nflags {fe['z_flagged']}", fontsize=8, color=SOFT)
ax.set_ylabel("patients per 0.5 mg/L bin")
ax.set_title("CRP is right-skewed (skew 3.36): the mean 3.08 sits above the median 2.28,\n"
             "and the IQR rule flags 520 patients where the z rule flags 161", loc="left", fontsize=11.5, color=INK)
ax.text(0.99, 0.97, f"histogram hides its bin width (0.5 mg/L, declared);\nbox below hides everything except quartiles and fences\nn = {len(crp):,}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=SOFT)
# box strip: shows the fences the histogram bins cannot
ax2.boxplot(crp, orientation='horizontal', widths=0.6, whis=1.5, patch_artist=True, showfliers=True,
            boxprops=dict(facecolor="#CFE3F1", edgecolor=C0), medianprops=dict(color=C1, lw=1.6),
            flierprops=dict(marker="o", ms=2.2, mfc="none", mec=SOFT, alpha=0.6), whiskerprops=dict(color=C0),
            capprops=dict(color=C0))
ax2.set_yticks([])
ax2.set_xlabel("C-reactive protein (mg/L)")
ax2.set_xlim(0, crp.max() * 1.02)
for a in (ax, ax2):
    a.spines[["top", "right"]].set_visible(False)
caption(fig, f"Decision: report CRP as median 2.28 (IQR {crp.quantile(.25):.1f}-{crp.quantile(.75):.1f}), not the mean; and choose the outlier rule before dropping anyone (359 of 520 flags are IQR-only).")
vizlib.save_fig(fig, HERE / "partC_1.png", SRC)
plt.close(fig)

# ===================================================== 2. THE REVERSAL =======
pw = E.pooled_vs_within(df, "activity_score", "chol_total_mgdl", "urban_rural")
print("\nFIG 2 pooled vs within:", {k: v for k, v in pw.items() if k != "groups"})
print(pw["groups"].to_string(index=False))
d = df[["activity_score", "chol_total_mgdl", "urban_rural"]].dropna()
order = ["Urban", "Peri-urban", "Rural"]
cols = {"Urban": C0, "Peri-urban": C1, "Rural": C2}
mk = dict(zip(order, MARKERS))
fig, ax = plt.subplots(figsize=(8.2, 6))
rng = np.random.default_rng(20260)
for g in order:
    s = d[d.urban_rural == g]
    samp = s.sample(min(len(s), 900), random_state=20260)          # declared: 900 plotted per group
    ax.scatter(samp.activity_score, samp.chol_total_mgdl, s=9, alpha=0.35, color=cols[g], marker=mk[g], linewidths=0)
    b = np.polyfit(s.activity_score, s.chol_total_mgdl, 1)
    xs = np.array([s.activity_score.min(), s.activity_score.max()])
    ax.plot(xs, np.polyval(b, xs), color=cols[g], lw=2.6)
    r = float(pw["groups"].set_index("urban_rural").loc[g, "r"])
    ax.text(xs[1] + 1, np.polyval(b, xs[1]), f"{g}\nr = {r:+.2f}", color=cols[g], fontsize=9, ha="left", va="center",
            fontweight="bold")
b = np.polyfit(d.activity_score, d.chol_total_mgdl, 1)
xs = np.array([0, 100])
ax.plot(xs, np.polyval(b, xs), color=INK, lw=2.4, ls="--")
ax.text(100, np.polyval(b, 100) + 6, f"pooled  r = {pw['pooled_r']:+.2f}", color=INK, fontsize=10, ha="right", fontweight="bold")
ax.set_xlim(-2, 118)
ax.set_xlabel("activity score (0-100, self-reported)")
ax.set_ylabel("total cholesterol (mg/dL)")
ax.set_title("Inside every group more activity means LOWER cholesterol (r = -0.73 to -0.75);\n"
             "pooled across groups the sign flips to +0.25 because place moves both", loc="left", fontsize=11.5, color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(handles=[Line2D([], [], color=cols[g], marker=mk[g], ls="-", lw=2, ms=5, label=g) for g in order] +
          [Line2D([], [], color=INK, ls="--", lw=2, label="pooled fit (misleading)")], loc="upper right", frameon=False, fontsize=8.5)
ax.text(0.01, 0.01, f"n = {pw['n']:,} (9,000 patients minus 430 with no activity_score);\n900 random points per group drawn (seed 20260), fits use all rows\n"
        f"n-weighted within-group r = {pw['within_r_weighted']:+.2f}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=SOFT)
caption(fig, "Decision: do NOT revise the leaflet's exercise advice on the pooled +0.25; the within-group evidence points the other way.")
vizlib.save_fig(fig, HERE / "partC_2.png", SRC)
plt.close(fig)

# ===================================================== 3. HEATMAP ============
# Decision: drop the three DERIVED columns (glucose_mmol, ldl_calc_mgdl, egfr) and the 3 instrument columns and
# income/age_band: a derived column vs its parent is not an agreement of two measurements. 31 -> 21 columns.
derived = ["glucose_mmol", "ldl_calc_mgdl", "egfr"]
inst = ["plate_well_noise", "machine_drift_units", "assay_counts_raw", "income_household_pkr"]
flags = ["consent_flag", "questionnaire_arm", "meds_dispensed", "diagnosis"]
num_all = [c for c in df.select_dtypes("number").columns if c not in flags]
heat_cols = [c for c in num_all if c not in derived + inst]
cm_all = df[num_all].corr()                         # pairwise complete, hba1c NOT imputed
cm = df[heat_cols].corr()
print(f"\nFIG 3 heatmap: {len(heat_cols)} columns -> {len(heat_cols)**2} cells (31 numeric columns minus 3 derived minus 4 nuisance)")
pairs95 = E.twin_columns(df, cols=num_all)["pairs"]
print("  pairs |r|>0.95 (cleaned, un-imputed):", pairs95)
for a, b_ in [("glucose_mgdl", "glucose_mmol"), ("chol_total_mgdl", "ldl_calc_mgdl"), ("sbp_mmhg", "dbp_mmhg"),
              ("glucose_mgdl", "hba1c_pct"), ("creatinine_mgdl", "egfr")]:
    print(f"  r({a}, {b_}) = {cm_all.loc[a, b_]:.4f}")
iu = np.triu_indices(len(num_all), 1)
print("  pairs |r|>0.80 among all numeric:", int((cm_all.values[iu].__abs__() > 0.8).sum()))
# order by hierarchical clustering on 1-|r| so related columns sit together
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
Dm = 1 - cm.abs().values
np.fill_diagonal(Dm, 0)
ordr = leaves_list(linkage(squareform(Dm, checks=False), "average"))
cmo = cm.iloc[ordr, ordr]
fig, ax = plt.subplots(figsize=(9.2, 8.2))
mask = np.triu(np.ones_like(cmo, bool), 1)
im = ax.imshow(np.ma.array(cmo.values, mask=mask), cmap=PALETTE["diverging"], vmin=-1, vmax=1)
ax.set_xticks(range(len(cmo)))
ax.set_yticks(range(len(cmo)))
ax.set_xticklabels(cmo.columns, rotation=60, ha="right", fontsize=7.5)
ax.set_yticklabels(cmo.index, fontsize=7.5)
ax.set_xticks(np.arange(-.5, len(cmo)), minor=True)
ax.set_yticks(np.arange(-.5, len(cmo)), minor=True)
ax.grid(which="minor", color="white", lw=0.6)
ax.tick_params(which="minor", length=0)
ax.grid(False, which="major")
for i in range(len(cmo)):
    for j in range(i):
        v = cmo.values[i, j]
        if abs(v) >= 0.30:                                # selective labels: only |r| >= 0.30
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6, color="white" if abs(v) > 0.65 else INK)
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.02)
cb.set_label("Pearson r (pairwise-complete)", fontsize=8)
big = [(a, b_, cmo.loc[a, b_]) for a in cmo.index for b_ in cmo.columns if list(cmo.index).index(a) > list(cmo.columns).index(b_) and abs(cmo.loc[a, b_]) > 0.8]
print("  pairs |r|>0.80 on the heatmap columns:", [(a, b_, round(v, 3)) for a, b_, v in big])
ax.set_title("Three blocks carry the structure: a metabolic one (glucose-HbA1c 0.91, BMI, triglycerides,\n"
             "HDL), the two blood pressures (0.92) and a blood-count/iron one; the rest sits near zero", loc="left", fontsize=11.5, color=INK, pad=14)
note3 = (f"Drawn on cleaned but UN-imputed data (hba1c_pct 6,445 usable rows, pairwise complete). Median-filling hba1c would show r(glucose, hba1c) = 0.755, not 0.909.\n"
         f"Left out as DERIVED or nuisance: glucose_mmol (= glucose_mgdl / 18.0182, r = 0.999999), ldl_calc_mgdl (= chol - hdl - trig/5, r = 0.966), egfr (from creatinine, age, sex, r = -0.768),\n"
         f"plus the 3 analyser columns and income. 24 columns = 576 cells; only the lower triangle (276 cells) is drawn and only |r| >= 0.30 is labelled.\n" + SRC)
vizlib.save_fig(fig, HERE / "partC_3.png", note3)
plt.close(fig)

# ===================================================== 4. THE MAP ============
r = reg.copy()
r["rate"] = r.diagnosed / r.screened * 100
pooled = r.diagnosed.sum() / r.screened.sum() * 100
print(f"\nFIG 4 map: screened {r.screened.sum():,} diagnosed {r.diagnosed.sum():,}; pooled rate {pooled:.2f}%; "
      f"district range {r.rate.min():.2f}-{r.rate.max():.2f}; mean of 24 rates {r.rate.mean():.2f} (NOT the pooled rate)")
print(f"  r(diagnosed, population) = {r.diagnosed.corr(r.population):+.4f}; r(rate, population) = {r.rate.corr(r.population):+.4f}")
top_cnt = r.nlargest(3, "diagnosed").code.tolist()
top_rate = r.nlargest(3, "rate").code.tolist()
print("  top 3 by count:", top_cnt, " top 3 by rate:", top_rate, " on both:", sorted(set(top_cnt) & set(top_rate)))
nm = dict(zip(r.code, r.district))
feats = geolib.read_geojson(DATA / "regions.geojson")
fig, ax = plt.subplots(figsize=(9, 7.4))
edges = geolib.choropleth(ax, feats, dict(zip(r.code, r.rate)), scheme="natural", k=5, cmap=PALETTE["sequential"],
                          legend_title="Positive screens per 100 screened\n(natural breaks, k = 5)", fmt="{:.1f}", legend_loc="upper left",
                          legend_anchor=(1.0, 1.0))
print("  class breaks (Jenks):", [round(float(e), 2) for e in edges])
# selective labels: only the top 3 by rate (ringed) and top 3 by count (diamond), and nothing else
from geolib import equal_area_xy
lat_ts = geolib._collection_lat_ts(feats)
by_code = {f["code"]: f for f in feats}
cent = {}
for code, f in by_code.items():
    px, py = geolib.representative_point(f["ring"])
    xx, yy = geolib.equal_area_xy(np.array([px]), np.array([py]), lat_ts)
    cent[code] = (float(xx[0]), float(yy[0]))
for code in top_rate:
    ax.scatter(*cent[code], s=130, facecolor="none", edgecolor=PALETTE["highlight"], linewidths=2.2, zorder=5)
    ax.annotate(f"{code} {nm[code]}\n{r.set_index('code').loc[code,'rate']:.1f}%", cent[code], xytext=(10, 10), textcoords="offset points",
                fontsize=8, color=PALETTE["highlight"], fontweight="bold")
for code in top_cnt:
    ax.scatter(*cent[code], s=90, marker="D", facecolor="none", edgecolor=INK, linewidths=1.6, zorder=5)
    ax.annotate(f"{code} {nm[code]}", cent[code], xytext=(10, -14), textcoords="offset points", fontsize=8, color=INK)
ax.add_artist(ax.get_legend())
ax.legend(handles=[Line2D([], [], marker="o", mfc="none", mec=PALETTE["highlight"], mew=2, ls="", ms=9, label="top 3 by RATE (D04, D07, D01)"),
                   Line2D([], [], marker="D", mfc="none", mec=INK, mew=1.6, ls="", ms=7, label="top 3 by COUNT (D17, D09, D24)")],
          loc="lower left", bbox_to_anchor=(1.0, 0.0), frameon=False, fontsize=8.5)
ax.set_title("Positive-screen rates run from 18.4% to 35.2% (pooled 25.9%); the three highest-rate\n"
             "districts are not the three biggest ones: the lists share no district", loc="left", fontsize=11.5, color=INK)
rr = r.set_index("code").rate
note4 = (f"Denominator in words: positive screens divided by people screened in that district over the whole drive (district_health.csv programme totals, {int(r.screened.sum()):,} screened).\n"
         f"The pooled rate is total diagnosed / total screened = {pooled:.2f}%; the mean of the 24 district rates ({r.rate.mean():.2f}%) is NOT the pooled rate.\n"
         f"Counterfactual: a map of raw COUNTS would send the six new clinics to D17 Qilabad, D09 Ilyaspur, D24 Zhobara - the three most populous districts (r(count, population) = +0.977),\n"
         f"whose rates are {rr['D17']:.1f}%, {rr['D09']:.1f}%, {rr['D24']:.1f}%. The rate map points to D04 Dirgah ({rr['D04']:.1f}%), D07 Gulrez ({rr['D07']:.1f}%), D01 Ashkan ({rr['D01']:.1f}%); r(rate, population) = -0.059."
         "\nSource: district_health.csv (24 districts, programme totals), regions.geojson; equal-area projection. Synthetic data.")
vizlib.save_fig(fig, HERE / "partC_4.png", note4)
plt.close(fig)

# --- prevalence by band, for the record (not a fifth figure)
print("\nprevalence by age_band (re-derived):")
print(df.groupby("age_band").diagnosis.agg(["size", "mean"]).round(4).to_string())
print("prevalence by FILED age_band:")
print(df.groupby("age_band_filed").diagnosis.agg(["size", "mean"]).round(4).to_string())
print(f"r(diagnosis, meds_dispensed) = {df.diagnosis.corr(df.meds_dispensed):+.4f}; r(diagnosis, questionnaire_arm) = {df.diagnosis.corr(df.questionnaire_arm):+.4f}; "
      f"disagree on {int((df.diagnosis != df.meds_dispensed).sum())} rows")
print("wrote partC_1..4.png")
