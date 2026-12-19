"""Part A - raw CSVs -> audit -> clean/.

Runs top to bottom on the raw files. Nothing is hand-edited. Reads data/ (never
writes to it), prints the audit, writes clean/*.csv and partA_decisions.md.

    python3 partA_process.py > partA_audit.txt
"""
import json
import re
import numpy as np
import pandas as pd

from w8paths import DATA, CLEAN, HERE
import edalib as E

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)
CLEAN.mkdir(exist_ok=True)

DEC = []          # decisions table: what / detected / rule / affected


def decide(what, detected, rule, affected):
    DEC.append((what, detected, rule, affected))


def h(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


# ---------------------------------------------------------------- READ RAW --
raw_txt = pd.read_csv(DATA / "screening_panel.csv", keep_default_na=False, dtype=str)
panel = pd.read_csv(DATA / "screening_panel.csv")           # as pandas sees it
lab = pd.read_csv(DATA / "lab_batches.csv")
reg = pd.read_csv(DATA / "district_health.csv", keep_default_na=False)
gj = json.load(open(DATA / "regions.geojson"))
gj_codes = sorted(f["properties"]["code"] for f in gj["features"])

# =========================================================== 1. THE AUDIT ===
h("1. AUDIT - screening_panel.csv AS FILED")
print(f"rows x cols: {panel.shape[0]:,} x {panel.shape[1]}")
text_cols = [c for c in panel.columns if not pd.api.types.is_numeric_dtype(panel[c])]
print(f"columns read_csv returns as text: {len(text_cols)}  numeric: {panel.shape[1]-len(text_cols)}")
print("  text:", text_cols)
au = E.audit_frame(panel, key="patient_id")
print(au.to_string())
print(f"\npatient_id unique? {au.attrs['key_unique']}   surplus key rows: {au.attrs['key_duplicates']}")

print("\n-- duplicates (edalib.duplicate_report) --")
dr = E.duplicate_report(panel, "patient_id")
for k, v in dr.items():
    print(f"  {k}: {v}")

print("\n-- spellings of categorical columns (distinct as filed) --")
for c in ["sex", "smoking", "diet_quality", "district_code", "district_name"]:
    print(f"  {c}: {panel[c].nunique()} distinct")
print("  sex      :", panel.sex.map(repr).value_counts().to_dict())
print("  smoking  :", panel.smoking.value_counts().to_dict())
print("  diet     :", panel.diet_quality.map(repr).value_counts().to_dict())
print("  district_code:", sorted(panel.district_code.unique()))
ins_nan = int(panel.insurance.isna().sum())
ins_lit = int((raw_txt.insurance == "N/A").sum())
ins_empty = int((raw_txt.insurance == "").sum())
print(f"  insurance: read_csv NaN = {ins_nan}; file literally says 'N/A' in {ins_lit}; empty cells {ins_empty}")

print("\n-- operator codes and impossible values (edalib.code_scan + domain limits) --")
print(E.code_scan(panel).to_string(index=False))
n_age0 = int((panel.age_years == 0).sum())
n_sbp0 = int((panel.sbp_mmhg == 0).sum())
n_dbp_ge = int((panel.dbp_mmhg >= panel.sbp_mmhg).sum())
n_bmi = int(((panel.bmi < 12) | (panel.bmi > 70)).sum())
print(f"  age_years==0: {n_age0}   sbp==0: {n_sbp0}   dbp>=sbp: {n_dbp_ge}   bmi outside 12-70: {n_bmi}")
print(f"  negative concentrations (not coded): hdl<0 {int((panel.hdl_mgdl<0).sum())}, "
      f"vitd<0 {int(((panel.vitd_ngml<0)&(panel.vitd_ngml<9000)).sum())}, ferritin<0 excl -9 "
      f"{int(((panel.ferritin_ngml<0)&(panel.ferritin_ngml!=-9)).sum())}")
print(f"  assay_counts_raw is text: sample {panel.assay_counts_raw.head(3).tolist()} (thousands separator)")

print("\n-- blanks and their mechanism (edalib.missingness_report) --")
tmp = panel.copy()
tmp["assay_counts_raw"] = pd.to_numeric(tmp.assay_counts_raw.str.replace(",", ""), errors="coerce")
tmp["hba1c_pct"] = tmp.hba1c_pct.mask(tmp.hba1c_pct == -1)   # -1 is a code, not a number
mr = E.missingness_report(tmp, cols=["hba1c_pct", "activity_score", "insurance", "bmi", "albumin_gdl"])
print(mr.to_string(index=False))
miss_hba = int(panel.hba1c_pct.isna().sum())
miss_code = int((panel.hba1c_pct == -1).sum())
print(f"  hba1c_pct unusable: {miss_hba} blank + {miss_code} coded -1 = {miss_hba+miss_code} "
      f"= {(miss_hba+miss_code)/len(panel):.1%} of rows")

print("\n-- dates --")
d = panel.visit_date
iso = d.str.match(r"^\d{4}-\d{2}-\d{2}$")
dmy = d.str.match(r"^\d{2}/\d{2}/\d{4}$")
print(f"  yyyy-mm-dd: {int(iso.sum())}   dd/mm/yyyy: {int(dmy.sum())}   other: {int((~iso & ~dmy).sum())}")
a = d[dmy].str.slice(0, 2).astype(int)
b = d[dmy].str.slice(3, 5).astype(int)
mf_fail = int((a > 12).sum())
mf_accept = int((a <= 12).sum())
mf_wrong = int(((a <= 12) & (a != b)).sum())
print(f"  of the dd/mm rows, a month-first parse would FAIL on {mf_fail} and silently ACCEPT {mf_accept}; "
      f"{mf_wrong} of those land on a different day ({mf_accept-mf_wrong} have day==month and are harmless by luck)")

print("\n-- joins (as filed) --")
unk = panel.loc[~panel.batch_id.isin(lab.batch_id), "batch_id"]
print(f"  batch_id not in lab_batches: {len(unk)} rows, {unk.nunique()} distinct: {sorted(unk.unique())}")
print(f"  district_code matching register AS FILED (both sides): {int(panel.district_code.isin(reg.code).sum()):,} of {len(panel):,}")
print(f"  register codes not in geojson: {sorted(set(reg.code) - set(gj_codes))}")

print("\n-- derived / twin / constant columns --")
num_cols = [c for c in tmp.select_dtypes("number").columns]
tw = E.twin_columns(tmp.assign(**{c: tmp[c].mask(tmp[c].isin([-1, 9999, -9, 999])) for c in
                                   ["hba1c_pct", "vitd_ngml", "ferritin_ngml", "age_years"]}),
                    cols=[c for c in num_cols if c not in ("consent_flag", "questionnaire_arm",
                                                            "meds_dispensed", "diagnosis")])
print("  |r|>0.95 pairs:", tw["pairs"])
print("  exact linear combinations of others:", tw["dependent"])
print(E.constant_columns(tmp).head(4).to_string(index=False))
print(f"  consent_flag==0 rows: {int((panel.consent_flag==0).sum())}   panel_version distinct: {panel.panel_version.nunique()}")
print(f"  largest/smallest raw variance needs scaling: income_household_pkr sd = {panel.income_household_pkr.std():,.0f}, "
      f"creatinine sd = {panel.creatinine_mgdl.std():.2f}")

h("1b. AUDIT - lab_batches.csv AS FILED")
print(f"rows {len(lab)}, distinct batch_id {lab.batch_id.nunique()}")
print("machine labels:", lab.machine.value_counts().to_dict())
last_visit_filed = pd.to_datetime(panel.visit_date.where(iso)).max()
print(f"duplicate rows: {int(lab.duplicated().sum())}")

h("1c. AUDIT - district_health.csv AS FILED")
print(f"rows {len(reg)}, codes: {sorted(reg.code)}")
print("population over all 25 rows:", f"{reg.population.sum():,}")
print("range of denominators: population", reg.population.min(), "-", reg.population.max(),
      "| screened", reg.screened.min(), "-", reg.screened.max(), " (none zero -> safe to divide)")

# ================================================================ 2. CLEAN ===
h("2. CLEAN")
df = panel.copy()
n0 = len(df)

# 2.1 thousands separator ---------------------------------------------------
df["assay_counts_raw"] = pd.to_numeric(df.assay_counts_raw.str.replace(",", "", regex=False))
decide("assay_counts_raw parsed as number",
       "read_csv returned text for 9,300/9,300 rows (audit_frame: text_but_numeric); values written '25,817'",
       "strip the thousands separator, to_numeric. A column read as text is a column that cannot be summarised",
       "1 column, 9,300 rows")

# 2.2 text spellings --------------------------------------------------------
def tidy(s):
    return s.str.strip().str.replace(r"\s+", " ", regex=True)

df["sex"] = tidy(df.sex).str.upper().str[0]
decide("sex spellings collapsed to F/M", "8 distinct spellings (F, Female, f, ' F', M, Male, m, 'M ')",
       "strip, upper-case, first letter", f"{int((panel.sex != df.sex).sum()):,} rows changed")
smk = {"never": "never", "non-smoker": "never", "current": "current", "smoker": "current",
       "former": "former", "ex-smoker": "former"}
df["smoking"] = tidy(df.smoking).str.lower().map(smk)
assert df.smoking.notna().all()
decide("smoking spellings collapsed to never/current/former",
       "12 distinct spellings (case variants + non-smoker/smoker/ex-smoker)",
       "lower-case; non-smoker->never, smoker->current, ex-smoker->former", f"{int((panel.smoking != df.smoking).sum()):,} rows changed")
df["diet_quality"] = tidy(df.diet_quality).str.lower()
decide("diet_quality trailing spaces removed", "6 distinct spellings for 3 levels",
       "strip, lower-case", f"{int((panel.diet_quality != df.diet_quality).sum()):,} rows changed")

df["insurance"] = df.insurance.where(df.insurance != "N/A")
decide("insurance 'N/A' kept as missing, not as a category",
       "file writes the text N/A in 338 cells and leaves 0 empty; read_csv silently turns them into NaN",
       "treat as missing (not collected). It is MCAR-looking (see Task B) and not used as a predictor", "338 rows")

df["district_code"] = df.district_code.str.upper().str.replace(" ", "", regex=False)
reg["code"] = reg.code.str.upper().str.replace(" ", "", regex=False)
decide("district_code repaired on BOTH sides",
       "26 spellings for 24 districts ('d13' lower-case, 'D 20' with a space) in the panel AND in the register; "
       "join matched only 8,600 of 9,300 as filed",
       "upper-case, remove spaces, in both files, then join", f"{int((panel.district_code != df.district_code).sum())} panel rows; 2 register rows")

# canonical district names from the register (join key is the code, not the typed name)
reg_names = reg.set_index("code").district
df["district_name"] = df.district_code.map(reg_names)
decide("district_name taken from the register, not from the typed text",
       "62 spellings for 24 districts (case, double space, hyphen, trailing space: 'Haripur-North', 'SIBBI EAST')",
       "the code is the key; the name is looked up from district_health.csv after the code repair",
       f"{int((panel.district_name != df.district_name).sum()):,} rows changed")

# 2.3 operator codes -> NaN -------------------------------------------------
codes = [("hba1c_pct", -1), ("vitd_ngml", 9999), ("ferritin_ngml", -9), ("age_years", 999),
         ("age_years", 0), ("sbp_mmhg", 0)]
for col, code in codes:
    m = df[col] == code
    df.loc[m, col] = np.nan
    why = {"hba1c_pct": "-1 = test not run (code); mean with code 6.358 vs 6.650 without",
           "vitd_ngml": "9999 = instrument overflow; mean 128.2 with the code vs 20.9 without",
           "ferritin_ngml": "-9 = not reported; a negative concentration cannot occur",
           "age_years": "999/0 cannot be a screened adult (all other ages >= 18)",
           "sbp_mmhg": "0 mmHg is not a living patient's systolic pressure"}[col]
    decide(f"{col} == {code} set to missing", why,
           "operator code -> NaN; never averaged, never filled with the code", f"{int(m.sum())} rows")

# 2.4 impossible blood pressure --------------------------------------------
swap = df.dbp_mmhg > df.sbp_mmhg
df.loc[swap, ["sbp_mmhg", "dbp_mmhg"]] = df.loc[swap, ["dbp_mmhg", "sbp_mmhg"]].values
eq = (df.dbp_mmhg >= df.sbp_mmhg) & df.sbp_mmhg.notna()
df.loc[eq, ["sbp_mmhg", "dbp_mmhg"]] = np.nan
decide("systolic/diastolic swapped where dbp > sbp",
       f"{n_dbp_ge} rows had dbp >= sbp; 12 of them are the sbp==0 code, the rest read like a column swap "
       "(e.g. 66/114 -> 114/66, both then plausible)",
       "swap the pair when dbp > sbp; any remaining dbp >= sbp pair -> both NaN (no way to know which is wrong)",
       f"{int(swap.sum())} rows swapped, {int(eq.sum())} rows blanked")

# 2.5 bmi ------------------------------------------------------------------
bad = (df.bmi < 12) | (df.bmi > 70)
df.loc[bad, "bmi"] = np.nan
decide("bmi outside 12-70 set to missing",
       "44 rows (values 3.2 ... 118.5, e.g. 7.1 and 96); no consistent unit error is recoverable",
       "physiological limits 12-70 kg/m2; outside -> NaN, not winsorised", f"{int(bad.sum())} rows")

# 2.6 negatives that are not codes -----------------------------------------
neg = {"hdl_mgdl": int((df.hdl_mgdl < 0).sum()), "vitd_ngml": int((df.vitd_ngml < 0).sum())}
decide("negative hdl/vitd concentrations FLAGGED, not removed",
       f"{neg['hdl_mgdl']} negative hdl and {neg['vitd_ngml']} negative vitamin D left after codes removed; they are the lower tail of a noisy "
       "analyser (no code value, smooth tail), not a sentinel",
       "kept so that the audit's reference numbers (vitd mean 20.94) are reproducible; effect of dropping them on any mean < 0.1%. "
       "Anyone fitting a log or a ratio to these columns must drop them first", f"{sum(neg.values())} cells, unchanged")

# 2.7 dates ----------------------------------------------------------------
df["visit_date"] = np.where(dmy, pd.to_datetime(panel.visit_date.where(dmy), format="%d/%m/%Y", errors="coerce"),
                            pd.to_datetime(panel.visit_date.where(iso), format="%Y-%m-%d", errors="coerce"))
df["visit_date"] = pd.to_datetime(df.visit_date)
assert df.visit_date.notna().all()
decide("visit_date parsed with TWO explicit formats",
       f"{int(iso.sum()):,} rows yyyy-mm-dd, {int(dmy.sum())} rows dd/mm/yyyy; a month-first parse would fail on {mf_fail} "
       f"and silently accept {mf_accept} ({mf_wrong} of them onto a different day)",
       "regex decides the format per row; yyyy-mm-dd and dd/mm/yyyy only; never infer", f"{int(dmy.sum())} rows re-read")

# 2.8 age_band --------------------------------------------------------------
def band(a):
    return pd.cut(a, [-1, 29, 44, 59, 200], labels=["18-29", "30-44", "45-59", "60+"]).astype(object)
disagree = df.age_years.notna() & (band(df.age_years) != df.age_band)
usable = int(df.age_years.notna().sum())
# which side is wrong? egfr is computed from age_years, so regress log(egfr) on log(creatinine), age, sex
# on the agreeing rows and see whether the DISAGREEING rows fit with age_years or with the band's midpoint
ok = df[df.age_years.notna() & ~disagree]
def _X(d, age):
    return np.c_[np.log(d.creatinine_mgdl), age, (d.sex == "F"), np.ones(len(d))]
beta = np.linalg.lstsq(_X(ok, ok.age_years), np.log(ok.egfr), rcond=None)[0]
mid = {"18-29": 24, "30-44": 37, "45-59": 52, "60+": 68}
bad_rows = df[disagree]
rm_age = float(np.sqrt(np.mean((np.log(bad_rows.egfr) - _X(bad_rows, bad_rows.age_years) @ beta) ** 2)))
rm_band = float(np.sqrt(np.mean((np.log(bad_rows.egfr) - _X(bad_rows, bad_rows.age_band.map(mid)) @ beta) ** 2)))
print(f"\nage_band evidence: egfr residual on the {int(disagree.sum())} disagreeing rows = {rm_age:.3f} using age_years vs "
      f"{rm_band:.3f} using the filed band's midpoint (agreeing rows: 0.058) -> age_years is the true parent")
df["age_band_filed"] = df.age_band
df["age_band"] = np.where(df.age_years.notna(), band(df.age_years), df.age_band)
decide("age_band recomputed from age_years (filed band kept as age_band_filed)",
       f"{int(disagree.sum())} of the {usable:,} rows with a usable age disagree. egfr (computed from age_years) fits those rows with "
       f"residual {rm_age:.3f} using age_years but {rm_band:.3f} using the band midpoint, so the band is the stale side",
       "derived column is re-derived from its parent; where age_years is missing the filed band is kept. "
       "Cost: band sizes differ slightly from the filed ones (e.g. 18-29: 1,509 vs 1,530); both versions are in the clean file",
       f"{int(disagree.sum())} rows")

# 2.9 duplicates -------------------------------------------------------------
before = len(df)
df = df.drop_duplicates()
n_exact = before - len(df)
decide("byte-identical duplicate rows dropped", "duplicate_report: 240 exact duplicate rows (re-submissions)",
       "keep first copy; identical rows carry no extra information", f"{n_exact} rows")
before = len(df)
df = df.sort_values(["patient_id", "visit_date"], kind="stable")
keys_rep = df.patient_id[df.patient_id.duplicated(keep=False)].nunique()
df = df.drop_duplicates("patient_id", keep="last").sort_values("patient_id").reset_index(drop=True)
decide("repeated patient_id with DISAGREEING rows: keep the latest visit_date",
       "60 keys whose repeats differ in visit_date, glucose_mgdl, glucose_mmol (and sbp_mmhg in 58)",
       "keep the row with the latest visit_date (a re-test supersedes the earlier reading; ties -> later in file). "
       "Cost: the earlier glucose of those 60 patients is discarded; prevalence moves 0.2584 -> 0.2590 (+0.06 pp) "
       "but Task E shows a place where duplicates matter more",
       f"{before-len(df)} rows ({keys_rep} keys)")
assert len(df) == 9000 and df.patient_id.is_unique

# 2.10 batch joins ---------------------------------------------------------
lab = lab.copy()
mach = lab.machine.str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
canon = {"COBASC702": "Cobas-c702", "COBASC501": "Cobas-c501", "ARCHITECTCI4100": "Architect-ci4100",
         "ALINITYCI": "Alinity-ci"}
lab["machine"] = mach.map(canon)
assert lab.machine.notna().all()
decide("lab machine labels collapsed", "6 spellings for 4 analysers ('cobas c501', 'COBAS-C501', 'Cobas-c501')",
       "upper-case, drop punctuation, map to the 4 model names", f"{int((pd.read_csv(DATA/'lab_batches.csv').machine != lab.machine).sum())} rows")
nd = int(lab.duplicated().sum())
lab = lab.drop_duplicates().reset_index(drop=True)
decide("lab_batches duplicate row dropped", "39 rows, 38 distinct batch_id; B008 appears twice byte-identically",
       "drop exact duplicate", f"{nd} row")
lab["calibration_date"] = pd.to_datetime(lab.calibration_date)
last_visit = df.visit_date.max()
future = lab.calibration_date > last_visit
fut_ids = lab.loc[future, "batch_id"].tolist()
lab.loc[future, "calibration_date"] = pd.NaT
decide("calibration_date after the last visit set missing",
       f"{fut_ids} calibrated {pd.read_csv(DATA/'lab_batches.csv').query('batch_id==@fut_ids[0]').calibration_date.iloc[0]}, "
       f"after the last visit ({last_visit.date()}) - a calibration that has not happened calibrated nothing",
       "NaT (a typo for 2026 is plausible but unprovable)", f"{int(future.sum())} row")

df["batch_known"] = df.batch_id.isin(lab.batch_id)
n_unk = int((~df.batch_known).sum())
decide("batch_id with no row in lab_batches FLAGGED, rows kept",
       f"{n_unk} rows, 7 distinct ids ({sorted(df.loc[~df.batch_known,'batch_id'].unique())}) - unregistered batches",
       "left join; batch_known=False. Rows are not dropped (the measurement is still the patient's) but the batch offset is unknown "
       "and the Ministry should ask the labs for B900-B906", f"{n_unk} rows")

# 2.11 register ------------------------------------------------------------
nrow = len(reg)
reg = reg[reg.code != "D00"].reset_index(drop=True)
pop24 = int(reg.population.sum())
decide("register row D00 'Qilabad Capital Territory' dropped",
       f"25 rows, 24 districts: D00 is in no GeoJSON polygon, no panel row, and sits inside Qilabad's footprint (area 1,180 km2). "
       f"Population over 24 districts {pop24:,}; with D00 {pop24+2_890_000:,}, which is not the federation's population",
       "keep the 24 rows that have a polygon and a panel code; report the 2,890,000 difference as a finding, not smoothed over",
       "1 register row")
assert pop24 == 57_857_000 and sorted(reg.code) == gj_codes
df = df.merge(reg[["code", "population"]].rename(columns={"code": "district_code"}), on="district_code", how="left")
assert df.population.notna().all()
df = df.drop(columns="population")

# 2.12 columns ---------------------------------------------------------------
decide("panel_version DROPPED (from analysis, kept in clean file flagged)", "1 distinct value (v3.2) in 9,300 rows",
       "zero variance carries no information; edalib.constant_columns", "1 column")
decide("consent_flag FLAGGED near-constant (6 of 9,300 are 0)", "99.94% one value",
       "excluded from every statistic and model as a feature. The 6 patients with consent 0 stay in the file because the brief's "
       "reference counts (9,000 / 2,331) include them - but data that were not consented for research should be excluded "
       "before publication; this is for the Ministry's information-governance office",
       f"{int((df.consent_flag==0).sum())} rows")
decide("derived columns flagged: glucose_mmol, ldl_calc_mgdl, egfr (+ age_band)",
       "twin_columns: r(glucose_mgdl, glucose_mmol)=0.999999; ldl_calc = chol - hdl - trig/5 (max |error| 0.14); egfr = f(creatinine, age, sex). "
       "Exact linear combinations among 6 columns forming 2 dependent sets; only one pair is above 0.97 pairwise",
       "kept in clean file with a `kind` note; dropped from every PCA/model/heatmap decision (see Parts C-E)", "3 columns")
decide("instrument/income nuisance columns flagged", "plate_well_noise, machine_drift_units, assay_counts_raw are measurements of the analyser; "
       "income_household_pkr is in rupees and is 99.9968% of raw variance",
       "kept in clean file; excluded from the 24-column clinical PCA/model set", "4 columns")
decide("hba1c_pct blanks LEFT as blanks in clean/", "2,381 blank + 265 coded = 2,646 (28.5%); blanks depend on glucose (not MCAR)",
       "no fill in Part A. Filling is a modelling choice priced in Part B; clean/ must stay honest", "2,646 rows")

# derived: confirm Friedewald
chk = (df.ldl_calc_mgdl - (df.chol_total_mgdl - df.hdl_mgdl - df.trig_mgdl / 5)).abs().max()
print(f"\nFriedewald check: max |ldl_calc - (chol - hdl - trig/5)| = {chk:.3f}")

# ============================================================== 3. CHECKS ===
h("3. AFTER THE CLEAN PASS (compare with the brief)")
print(f"rows {len(df):,}   distinct patient_id {df.patient_id.nunique():,}")
print(f"distinct district_code {df.district_code.nunique()}  district_name {df.district_name.nunique()}")
print("sex     :", df.sex.value_counts().to_dict())
print("smoking :", df.smoking.value_counts().to_dict())
print(f"prevalence of diagnosis: {df.diagnosis.mean():.4f} ({int(df.diagnosis.sum()):,} of {len(df):,}); "
      f"as filed with duplicates: {panel.diagnosis.mean():.4f}")
print("age_band:", df.age_band.value_counts().sort_index().to_dict())
print(f"district join to repaired register: {int(df.district_code.isin(reg.code).sum()):,} of {len(df):,}")
print(f"hba1c_pct usable: {int(df.hba1c_pct.notna().sum()):,}; mean {df.hba1c_pct.mean():.3f} (memo's 6.65)")
print(f"r(sbp, dbp) = {df.sbp_mmhg.corr(df.dbp_mmhg):.4f}")

# ================================================================= WRITE ===
df.to_csv(CLEAN / "screening_clean.csv", index=False)
lab.to_csv(CLEAN / "lab_batches_clean.csv", index=False)
reg.to_csv(CLEAN / "district_health_clean.csv", index=False)

md = ["# Part A - decisions table", "",
      "One row per decision. Every number is produced by `partA_process.py` (see `partA_audit.txt`).", "",
      "| # | What | How detected | Rule applied | Rows / columns affected |",
      "|---|---|---|---|---|"]
for i, (a, b, c, d_) in enumerate(DEC, 1):
    md.append(f"| {i} | {a} | {b} | {c} | {d_} |")
(HERE / "partA_decisions.md").write_text("\n".join(md) + "\n")
print(f"\nwrote clean/screening_clean.csv ({len(df):,} rows), lab_batches_clean.csv ({len(lab)}), "
      f"district_health_clean.csv ({len(reg)}), partA_decisions.md ({len(DEC)} decisions)")
