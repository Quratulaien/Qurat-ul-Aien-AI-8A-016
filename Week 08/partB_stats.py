"""Part B - statistics table, missingness mechanism, imputation priced.

Reads clean/screening_clean.csv (written by partA_process.py).
Writes partB_stats.csv and partB_imputation.md.
"""
import numpy as np
import pandas as pd

from w8paths import CLEAN, HERE
import edalib as E

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

df = pd.read_csv(CLEAN / "screening_clean.csv")

# usable numeric columns: measured / derived panel columns, not flags, not admin
FLAGS = ["consent_flag", "questionnaire_arm", "meds_dispensed", "diagnosis"]
NUM = [c for c in df.select_dtypes("number").columns if c not in FLAGS]
st = E.stat_table(df, NUM)
st.to_csv(HERE / "partB_stats.csv")
print("=== statistics table (partB_stats.csv) ===")
print(st.to_string())

print("\n=== most right-skewed ===")
print(st.skew.sort_values(ascending=False).head(5).round(2).to_dict() if hasattr(st, "skew") and False else
      st["skew"].sort_values(ascending=False).head(5).round(2).to_dict())
inc = df.income_household_pkr
print(f"income mean/median = {inc.mean():,.0f} / {inc.median():,.0f} = {inc.mean()/inc.median():.2f}x")
print(f"crp mean/median/skew = {df.crp_mgl.mean():.2f} / {df.crp_mgl.median():.2f} / {df.crp_mgl.skew():.2f}")
core25 = [c for c in NUM if c in st.index]
print("columns marked median+IQR under |skew|>1:", list(st.index[st["quote"] == "median + IQR"]))

# -------- one line per column: which average to quote -----------------------
lines = []
for c in st.index:
    lines.append("- " + E.centre_advice(df[c], c))

# where the rule and judgement disagree ---------------------------------------
judgement = []
# explicit, argued exceptions
judgement += [
    "- `age_years`, `platelets_k`, `pulse_bpm`: |skew| < 1, mean + sd is the rule and it is fine.",
    "- `trig_mgdl` (skew %.2f) and `ast_u` (%.2f): just past the +-1 line. The mean-median gap is under 0.4 sd, so either average would "
    "serve a reader; I follow the stated rule (median + IQR) and quote the mean in brackets, because a hard threshold applied blindly "
    "flips on a 0.05 change in skew." % (st.loc["trig_mgdl", "skew"], st.loc["ast_u", "skew"]),
    "- `income_household_pkr` (skew %.2f, mean = %.2fx the median) and `crp_mgl` (skew %.2f): the rule and the judgement agree. "
    "Quoting the mean income would tell the Ministry the typical household earns PKR 828,022 when half earn under 622,250." %
    (st.loc["income_household_pkr", "skew"], inc.mean() / inc.median(), st.loc["crp_mgl", "skew"]),
    "- `hba1c_pct`: skew is small, so the rule says mean + sd, **but the mean is the wrong thing to quote for a different reason** - "
    "28.5% of the column is missing not-at-random, so its mean is biased (+0.17) whatever its skew. The rule is about shape; the bias is about selection.",
    "- `vitd_ngml`, `ferritin_ngml`, `hdl_mgdl`: contain a handful of physically impossible negatives (flagged in Part A). Their means move by "
    "< 0.1% but their *minimums* are not data. Quote percentiles, not the min.",
    "- `activity_score`, `bmi`, `albumin_gdl`: blanks that look MCAR (|d| < 0.2); the complete-case mean is acceptable.",
]

# =========================== missingness ====================================
print("\n=== missingness mechanism (edalib.missingness_report) ===")
mr = E.missingness_report(df, cols=["hba1c_pct", "activity_score", "insurance", "bmi", "albumin_gdl"])
print(mr.to_string(index=False))

hb_missing = df.hba1c_pct.isna()
print(f"\nhba1c_pct blank rows: {int(hb_missing.sum()):,} ({hb_missing.mean():.1%})")
bins = pd.cut(df.glucose_mgdl, [-np.inf, 100, 126, np.inf], right=False,
              labels=["under 100", "100 - 125", "126 and over"])
tab = pd.DataFrame({"rows": df.groupby(bins, observed=True).size(),
                    "blank_hba1c": hb_missing.groupby(bins, observed=True).sum()})
tab["blank_pct"] = (tab.blank_hba1c / tab.rows * 100).round(1)
print(tab.to_string())
g_pres, g_blank = df.glucose_mgdl[~hb_missing].mean(), df.glucose_mgdl[hb_missing].mean()
print(f"mean glucose where hba1c present / blank: {g_pres:.1f} / {g_blank:.1f}")

# the other four, with a plain logistic-free check: blank-rate by tercile of the most dependent column
others = []
for _, r in mr.iterrows():
    others.append(f"| `{r.column}` | {r.missing:,} | {r.missing_pct:.1f}% | `{r.depends_most_on}` | {r.d:+.2f} | {r.mechanism} |")

# =========================== imputation ====================================
print("\n=== imputation priced for hba1c_pct, against glucose_mgdl ===")
eff = E.imputation_effect(df, "hba1c_pct", on="glucose_mgdl")
print(eff.to_string())
print(f"filled rows: {eff.attrs['filled']}")

# extra: regression with noise (stochastic) so the spread is kept honestly
rng = np.random.default_rng(20260)
ok = df.hba1c_pct.notna() & df.glucose_mgdl.notna()
beta = np.polyfit(df.glucose_mgdl[ok], df.hba1c_pct[ok], 1)
resid_sd = float(np.std(df.hba1c_pct[ok] - np.polyval(beta, df.glucose_mgdl[ok]), ddof=2))
filled = df.hba1c_pct.copy()
m = filled.isna() & df.glucose_mgdl.notna()
filled[m] = np.polyval(beta, df.glucose_mgdl[m]) + rng.normal(0, resid_sd, int(m.sum()))
stoch = {"mean": filled.mean(), "sd": filled.std(), "r": filled.corr(df.glucose_mgdl)}
print(f"\nregression + residual noise (seed 20260): mean {stoch['mean']:.3f} sd {stoch['sd']:.3f} r {stoch['r']:+.4f}")
print(f"regression slope {beta[0]:.4f} per mg/dL, intercept {beta[1]:.3f}, residual sd {resid_sd:.3f}")

cc, mn, md, rg = (eff.loc[k] for k in ["complete-case", "mean", "median", "regression"])
AUD_M, AUD_S = 6.48, 0.81
md_txt = f"""# Part B - imputation decision for `hba1c_pct`

All numbers from `partB_stats.py` on `clean/screening_clean.csv` (9,000 rows).

## The mechanism (not MCAR)

`hba1c_pct` is unusable in 2,646 rows (2,381 blank + 265 coded -1) = 28.5%. The clinic ordered HbA1c when fasting glucose gave a reason to:

| `glucose_mgdl` | Rows | Blank `hba1c_pct` | Blank % |
|---|---|---|---|
""" + "\n".join(f"| {i} | {int(r.rows):,} | {int(r.blank_hba1c):,} | {r.blank_pct}% |" for i, r in tab.iterrows()) + f"""

Mean glucose where HbA1c is present / blank: **{g_pres:.1f} / {g_blank:.1f}** mg/dL. `missingness_report()` verdict: **not MCAR**, standardised difference d = {mr.loc[mr.column=='hba1c_pct','d'].iloc[0]:+.2f} on a glucose column (by far the strongest dependence: the next largest is |d| = {mr.d.abs().iloc[1:].max():.2f}).
This is MNAR-by-design given an observed variable (technically MAR given glucose): the missing patients are the *healthy* ones, so the mean over the rows that have a value is biased upward.

Other columns with blanks:

| Column | Blank | % | Depends most on | d | Verdict |
|---|---|---|---|---|---|
""" + "\n".join(others) + f"""

`bmi` (d = {mr.loc[mr.column=='bmi','d'].iloc[0]:+.2f}, against HDL) and `albumin_gdl` (d = {mr.loc[mr.column=='albumin_gdl','d'].iloc[0]:+.2f}, against creatinine) just cross the 0.20 line. Both are small (2.8% and 1.7% of rows) and the dependence is weak, so the bias from a complete-case mean is a small fraction of an sd; I flag them as *weakly* not-MCAR rather than ignore it, and would regress-impute them the same way if a complete matrix were needed. `bmi`'s count includes the implausible values (outside 12-70) blanked in Part A. `activity_score` and `insurance` are consistent with MCAR.

*Base rows:* these counts are on the 9,000 de-duplicated rows. The brief's published figures (e.g. 2,381 hba1c blanks, 4,108 / 3,375 / 1,817 glucose bins) are on the 9,300 filed rows, so my bin counts differ (3,959 / 3,269 / 1,772) while the pattern is the same and slightly stronger here.

## Three strategies, priced (and one more)

| Strategy | n used | mean | sd | `r` with `glucose_mgdl` |
|---|---|---|---|---|
| complete-case | {int(cc.n_used):,} | {cc['mean']:.3f} | {cc.sd:.3f} | {cc.r:+.4f} |
| fill with the mean | {int(mn.n_used):,} | {mn['mean']:.3f} | {mn.sd:.3f} | {mn.r:+.4f} |
| fill with the median | {int(md.n_used):,} | {md['mean']:.3f} | {md.sd:.3f} | {md.r:+.4f} |
| regress on `glucose_mgdl` | {int(rg.n_used):,} | {rg['mean']:.3f} | {rg.sd:.3f} | {rg.r:+.4f} |
| regression + random residual (seed 20260) | {len(df):,} | {stoch['mean']:.3f} | {stoch['sd']:.3f} | {stoch['r']:+.4f} |
| **the Ministry's audit** | - | **{AUD_M}** | **{AUD_S}** | - |

* **Mean-imputation does not fix the bias.** It fills {eff.attrs['filled']:,} rows with the biased mean, so the mean comes out exactly where it started ({mn['mean']:.3f}); it is still {mn['mean']-AUD_M:+.2f} above the audit.
* **It destroys the spread.** sd falls {cc.sd:.3f} -> {mn.sd:.3f} ({(1-mn.sd/cc.sd):.0%} cut) because {eff.attrs['filled']/len(df):.0%} of the column is now one repeated number, and the correlation with glucose falls {cc.r:+.3f} -> {mn.r:+.3f}, a sixth of the relationship deleted by a one-line convenience. The median fill is the same story.
* **Regression on glucose uses the column the blanks depend on** and lands on {rg['mean']:.3f} / {rg.sd:.3f} against an audited {AUD_M} / {AUD_S}: the mean error drops from {mn['mean']-AUD_M:+.3f} to {rg['mean']-AUD_M:+.3f}.

## Decision

**Use regression imputation on `glucose_mgdl` for any analysis that needs a complete HbA1c column; use complete-case with the stated caveat for anything descriptive; never mean-fill.**

What I assumed, and what it costs:

1. *Assumption:* given glucose, the blank is unrelated to HbA1c itself (MAR). The Ministry's audit is consistent with that (6.485 vs 6.48) but cannot prove it.
2. *Artefact:* the filled points lie exactly on the fit, so the imputed column's `r` with glucose ({rg.r:+.3f}) is **inflated** above the true {cc.r:+.3f}. Any correlation or regression that uses a regression-filled HbA1c and glucose together is circular. The residual-noise version ({stoch['r']:+.3f}, sd {stoch['sd']:.3f}) keeps the spread and the correlation honest, at the cost of being random (seeded).
3. *The filled rows are not data.* No claim about an individual patient's HbA1c may rest on them, and the clean file keeps the blanks (Task A). The fill is applied inside an analysis, not to the stored file.
4. *Not leakage-safe as run here:* the regression was fitted on all 9,000 rows; for a predictive model it would have to be re-fitted inside each training fold (Task E).

**Answer to the memo:** the file's own mean (6.650) is 0.17 too high because the 28.5% of patients without an HbA1c are the low-glucose, healthy ones. The honest statement is "among patients who had the test the mean is 6.65; the drive-wide figure, adjusting for who was tested, is about 6.49 (audited 6.48) - the population is **not** pre-diabetic on average (threshold 5.7-6.4)".

## Per-column advice (`edalib.centre_advice`, rule |skew| > 1 -> median + IQR)

""" + "\n".join(lines) + """

### Where the rule and my judgement disagree

""" + "\n".join(judgement) + "\n"
(HERE / "partB_imputation.md").write_text(md_txt)
print("\nwrote partB_stats.csv, partB_imputation.md")
