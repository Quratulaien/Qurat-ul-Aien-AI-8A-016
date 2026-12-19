# Part D3 - loadings (24 measured columns, standardised, k = 4 chosen by the elbow)

Median-filled blanks (descriptive PCA; fitted on all 9,000 rows). Signs of a component are arbitrary; read the pattern.

| Component | % var | Five largest loadings | A five-word name |
|---|---|---|---|
| PC1 | 18.0 | `glucose_mgdl` +0.41, `bmi` +0.38, `trig_mgdl` +0.36, `hdl_mgdl` -0.35, `hba1c_pct` +0.35 | Metabolic load: weight, glucose, lipids |
| PC2 | 14.0 | `vitd_ngml` +0.44, `hb_gdl` +0.43, `platelets_k` +0.42, `ferritin_ngml` +0.42, `albumin_gdl` +0.37 | Blood count and nutrition status |
| PC3 | 12.2 | `creatinine_mgdl` +0.47, `ast_u` +0.46, `alt_u` +0.38, `potassium_mmol` +0.27, `wbc_k` +0.27 | Kidney and liver enzyme level |
| PC4 | 8.6 | `dbp_mmhg` +0.58, `sbp_mmhg` +0.56, `pulse_bpm` +0.40, `age_years` +0.24, `trig_mgdl` -0.15 | Blood pressure and pulse |

Cumulative % PC1-PC5: 18.0, 32.0, 44.1, 52.8, 57.7
k for 80% / 90% / 95%: 12 / 17 / 19 of 24.

## Why k = 4, and what the other rule would have said

I used the **elbow** (largest bend in the scree; first differences of the first six components are 4.0, 1.8, 3.6, 3.7, 0.6, 0.6 points - the drops stay large through PC4 and fall to about 0.6 afterwards). The **95% rule** would have given k = 19, keeping nineteen of twenty-four axes, which is not a reduction and yields axes nobody can name. k = 4 keeps 53% of the variance, with four components each of which is clinically coherent. The price is the other 47%: Task E measures what that costs a model (it is small: 0.854 vs 0.871 accuracy).

## Reading PC1 honestly

PC1 is not simply 'the metabolic component': `hdl_mgdl` loads at **-0.35** against +0.35 to +0.41 for glucose, BMI, triglycerides and HbA1c. A negative loading is not a small loading - HDL falls as the others rise, so PC1 is a *contrast*: high PC1 = heavy, high-glucose, high-triglyceride, low-HDL. PCA was never told these columns were related; the four components are clinically coherent groups it found by itself, which is the point.

## Variance is not importance

PC1 is the direction of greatest spread, not greatest relevance to `diagnosis`. See `edalib.variance_vs_signal` in `partE_reduce.py`.
