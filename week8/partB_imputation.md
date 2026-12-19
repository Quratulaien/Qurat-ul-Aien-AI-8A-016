# Part B - imputation decision for `hba1c_pct`

All numbers from `partB_stats.py` on `clean/screening_clean.csv` (9,000 rows).

## The mechanism (not MCAR)

`hba1c_pct` is unusable in 2,646 rows (2,381 blank + 265 coded -1) = 28.5%. The clinic ordered HbA1c when fasting glucose gave a reason to:

| `glucose_mgdl` | Rows | Blank `hba1c_pct` | Blank % |
|---|---|---|---|
| under 100 | 3,959 | 1,951 | 49.3% |
| 100 - 125 | 3,269 | 496 | 15.2% |
| 126 and over | 1,772 | 108 | 6.1% |

Mean glucose where HbA1c is present / blank: **110.1 / 90.3** mg/dL. `missingness_report()` verdict: **not MCAR**, standardised difference d = -0.88 on a glucose column (by far the strongest dependence: the next largest is |d| = 0.24).
This is MNAR-by-design given an observed variable (technically MAR given glucose): the missing patients are the *healthy* ones, so the mean over the rows that have a value is biased upward.

Other columns with blanks:

| Column | Blank | % | Depends most on | d | Verdict |
|---|---|---|---|---|---|
| `hba1c_pct` | 2,555 | 28.4% | `glucose_mgdl` | -0.88 | not MCAR |
| `activity_score` | 430 | 4.8% | `crp_mgl` | +0.12 | consistent with MCAR |
| `insurance` | 320 | 3.6% | `platelets_k` | +0.16 | consistent with MCAR |
| `bmi` | 253 | 2.8% | `hdl_mgdl` | +0.24 | not MCAR |
| `albumin_gdl` | 150 | 1.7% | `creatinine_mgdl` | -0.22 | not MCAR |

`bmi` (d = +0.24, against HDL) and `albumin_gdl` (d = -0.22, against creatinine) just cross the 0.20 line. Both are small (2.8% and 1.7% of rows) and the dependence is weak, so the bias from a complete-case mean is a small fraction of an sd; I flag them as *weakly* not-MCAR rather than ignore it, and would regress-impute them the same way if a complete matrix were needed. `bmi`'s count includes the implausible values (outside 12-70) blanked in Part A. `activity_score` and `insurance` are consistent with MCAR.

*Base rows:* these counts are on the 9,000 de-duplicated rows. The brief's published figures (e.g. 2,381 hba1c blanks, 4,108 / 3,375 / 1,817 glucose bins) are on the 9,300 filed rows, so my bin counts differ (3,959 / 3,269 / 1,772) while the pattern is the same and slightly stronger here.

## Three strategies, priced (and one more)

| Strategy | n used | mean | sd | `r` with `glucose_mgdl` |
|---|---|---|---|---|
| complete-case | 6,445 | 6.650 | 0.796 | +0.9085 |
| fill with the mean | 9,000 | 6.650 | 0.674 | +0.7576 |
| fill with the median | 9,000 | 6.653 | 0.674 | +0.7552 |
| regress on `glucose_mgdl` | 9,000 | 6.485 | 0.786 | +0.9337 |
| regression + random residual (seed 20260) | 9,000 | 6.487 | 0.806 | +0.9104 |
| **the Ministry's audit** | - | **6.48** | **0.81** | - |

* **Mean-imputation does not fix the bias.** It fills 2,555 rows with the biased mean, so the mean comes out exactly where it started (6.650); it is still +0.17 above the audit.
* **It destroys the spread.** sd falls 0.796 -> 0.674 (15% cut) because 28% of the column is now one repeated number, and the correlation with glucose falls +0.908 -> +0.758, a sixth of the relationship deleted by a one-line convenience. The median fill is the same story.
* **Regression on glucose uses the column the blanks depend on** and lands on 6.485 / 0.786 against an audited 6.48 / 0.81: the mean error drops from +0.170 to +0.005.

## Decision

**Use regression imputation on `glucose_mgdl` for any analysis that needs a complete HbA1c column; use complete-case with the stated caveat for anything descriptive; never mean-fill.**

What I assumed, and what it costs:

1. *Assumption:* given glucose, the blank is unrelated to HbA1c itself (MAR). The Ministry's audit is consistent with that (6.485 vs 6.48) but cannot prove it.
2. *Artefact:* the filled points lie exactly on the fit, so the imputed column's `r` with glucose (+0.934) is **inflated** above the true +0.908. Any correlation or regression that uses a regression-filled HbA1c and glucose together is circular. The residual-noise version (+0.910, sd 0.806) keeps the spread and the correlation honest, at the cost of being random (seeded).
3. *The filled rows are not data.* No claim about an individual patient's HbA1c may rest on them, and the clean file keeps the blanks (Task A). The fill is applied inside an analysis, not to the stored file.
4. *Not leakage-safe as run here:* the regression was fitted on all 9,000 rows; for a predictive model it would have to be re-fitted inside each training fold (Task E).

**Answer to the memo:** the file's own mean (6.650) is 0.17 too high because the 28.5% of patients without an HbA1c are the low-glucose, healthy ones. The honest statement is "among patients who had the test the mean is 6.65; the drive-wide figure, adjusting for who was tested, is about 6.49 (audited 6.48) - the population is **not** pre-diabetic on average (threshold 5.7-6.4)".

## Per-column advice (`edalib.centre_advice`, rule |skew| > 1 -> median + IQR)

- age_years: skew +0.20, so the mean (44.2) and the median (44) agree — quote the mean with its sd (14.5).
- activity_score: skew +0.00, so the mean (50) and the median (50.1) agree — quote the mean with its sd (19.6).
- bmi: skew +0.01, so the mean (27.1) and the median (27.1) agree — quote the mean with its sd (5.13).
- sbp_mmhg: skew +0.01, so the mean (126) and the median (126) agree — quote the mean with its sd (18.2).
- dbp_mmhg: skew -0.01, so the mean (79.2) and the median (79) agree — quote the mean with its sd (15.2).
- pulse_bpm: skew +0.03, so the mean (75.9) and the median (76) agree — quote the mean with its sd (11.2).
- glucose_mgdl: skew +0.18, so the mean (104) and the median (104) agree — quote the mean with its sd (25.1).
- glucose_mmol: skew +0.18, so the mean (5.8) and the median (5.77) agree — quote the mean with its sd (1.39).
- hba1c_pct: skew -0.02, so the mean (6.65) and the median (6.66) agree — quote the mean with its sd (0.796).
- chol_total_mgdl: skew -0.01, so the mean (193) and the median (193) agree — quote the mean with its sd (41.1).
- hdl_mgdl: skew +0.00, so the mean (45.9) and the median (45.8) agree — quote the mean with its sd (12).
- trig_mgdl: skew +1.38 (right-skewed), so the mean (142) sits 0.19 sd from the median (131) — quote the median with its IQR (75).
- ldl_calc_mgdl: skew -0.00, so the mean (118) and the median (118) agree — quote the mean with its sd (42.4).
- creatinine_mgdl: skew +0.63, so the mean (0.994) and the median (0.97) agree — quote the mean with its sd (0.217).
- egfr: skew +0.04, so the mean (85.9) and the median (85.4) agree — quote the mean with its sd (20.6).
- hb_gdl: skew +0.02, so the mean (14.2) and the median (14.2) agree — quote the mean with its sd (1.58).
- wbc_k: skew +0.79, so the mean (7.32) and the median (7.1) agree — quote the mean with its sd (1.87).
- platelets_k: skew -0.03, so the mean (257) and the median (257) agree — quote the mean with its sd (62.2).
- alt_u: skew +1.56 (right-skewed), so the mean (28.2) sits 0.20 sd from the median (25.5) — quote the median with its IQR (16.4).
- ast_u: skew +1.21 (right-skewed), so the mean (26.2) sits 0.17 sd from the median (24.4) — quote the median with its IQR (12.3).
- tsh_miu: skew +1.55 (right-skewed), so the mean (2.32) sits 0.19 sd from the median (2.11) — quote the median with its IQR (1.3).
- crp_mgl: skew +3.36 (right-skewed), so the mean (3.08) sits 0.28 sd from the median (2.28) — quote the median with its IQR (2.58).
- vitd_ngml: skew +0.00, so the mean (20.9) and the median (20.9) agree — quote the mean with its sd (7.37).
- ferritin_ngml: skew +2.23 (right-skewed), so the mean (93.7) sits 0.25 sd from the median (77.4) — quote the median with its IQR (66.3).
- albumin_gdl: skew -0.02, so the mean (4.24) and the median (4.24) agree — quote the mean with its sd (0.36).
- sodium_mmol: skew -0.02, so the mean (140) and the median (140) agree — quote the mean with its sd (2.61).
- potassium_mmol: skew -0.02, so the mean (4.15) and the median (4.15) agree — quote the mean with its sd (0.38).
- plate_well_noise: skew -0.06, so the mean (0.055) and the median (0.539) agree — quote the mean with its sd (41).
- machine_drift_units: skew -0.02, so the mean (500) and the median (500) agree — quote the mean with its sd (63.3).
- assay_counts_raw: skew -0.02, so the mean (2.4e+04) and the median (2.41e+04) agree — quote the mean with its sd (4.08e+03).
- income_household_pkr: skew +2.83 (right-skewed), so the mean (8.28e+05) sits 0.29 sd from the median (6.22e+05) — quote the median with its IQR (6.48e+05).

### Where the rule and my judgement disagree

- `age_years`, `platelets_k`, `pulse_bpm`: |skew| < 1, mean + sd is the rule and it is fine.
- `trig_mgdl` (skew 1.38) and `ast_u` (1.21): just past the +-1 line. The mean-median gap is under 0.4 sd, so either average would serve a reader; I follow the stated rule (median + IQR) and quote the mean in brackets, because a hard threshold applied blindly flips on a 0.05 change in skew.
- `income_household_pkr` (skew 2.83, mean = 1.33x the median) and `crp_mgl` (skew 3.36): the rule and the judgement agree. Quoting the mean income would tell the Ministry the typical household earns PKR 828,022 when half earn under 622,250.
- `hba1c_pct`: skew is small, so the rule says mean + sd, **but the mean is the wrong thing to quote for a different reason** - 28.5% of the column is missing not-at-random, so its mean is biased (+0.17) whatever its skew. The rule is about shape; the bias is about selection.
- `vitd_ngml`, `ferritin_ngml`, `hdl_mgdl`: contain a handful of physically impossible negatives (flagged in Part A). Their means move by < 0.1% but their *minimums* are not data. Quote percentiles, not the min.
- `activity_score`, `bmi`, `albumin_gdl`: blanks that look MCAR (|d| < 0.2); the complete-case mean is acceptable.
