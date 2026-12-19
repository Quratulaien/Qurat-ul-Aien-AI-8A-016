# Part C - is it any good? (note; all numbers from `partC_run.txt`)

Split: `default_rng(9).permutation(1400)`, first 979 rows train, last 421 test. Every coefficient below is learned on the training rows only.

## C1 - metrics from scratch (`mylib.py`)
On `ols_five.csv`: R^2 = 0.9090909091 (10/11), adjusted R^2 = 0.878788, RMSE = 4.472136, MAE = 4.000000, MAPE = 9.2991 %, residual standard error = 5.773503 (divides by n - p = 3, RMSE divides by n = 5: that is why they differ).

## C2 - the memo's R^2

| model | train R^2 | test R^2 | test RMSE (PKR) | test MAE (PKR) | test MAPE |
|---|---|---|---|---|---|
| Memo's (adds `cost_outpatient_pkr`) | 0.9305 | 0.9389 | 1,547 | 1,227 | 5.6 % |
| Honest (nine measured columns, region dummies) | 0.8274 | 0.8359 | 2,536 | 2,018 | 9.9 % |

For scale: the standard deviation of annual cost is PKR 6,101, so the honest model's typical error is about 0.4 sd.

**What is wrong with the memo's 0.94.** The extra column is the outpatient part of the annual bill: it is a component of the thing being predicted (Matrix 3's rank-4 identity showed the components add to the target exactly). At the time a patient is quoted a yearly cost it is not known, so the memo's model answers a question nobody asks. It is not an over-fit: the test R^2 is as high as the train R^2, because the leak is present in the test rows too. A held-out split does not catch leakage, only a column-by-column "would I know this at prediction time?" does. The honest number is 0.836 on the test rows.

**Noise columns** (`default_rng(9).standard_normal`, added one at a time to the honest model, fitted on all rows as in the brief):

| noise columns | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| R^2 | 0.830681 | 0.830718 | 0.830731 | 0.830758 | 0.831013 | 0.831272 |
| adjusted R^2 | 0.829217 | 0.829130 | 0.829020 | 0.828924 | 0.829058 | 0.829197 |

R^2 rose every time (5 of 5), even for columns that are pure noise, because adding a column can never raise SSE: least squares can always set the new coefficient to 0. Adjusted R^2 fell on 3 of the 5 additions (it rose at 4 and 5 by chance, by less than 0.0002). So raw R^2 cannot be used to decide whether a column belongs; it only goes up. (Exact noise values differ a little from the brief's table, which used another draw; the behaviour is the same.)

## C3 - the sign flip
Cost on visits alone: slope **+1,711.87** PKR per visit, R^2 = 0.4849. Add severity: slope on visits becomes **-572.65**, on severity +2,837.24, R^2 = 0.8039. The correlation of visits with severity is +0.855.
**Resolution.** Severity moves both visits and cost: sicker patients come in more often and are more expensive. In the simple model visits is the only column available to carry that, so its slope is mostly severity speaking. Holding severity fixed, the slope is negative **in all nine one-point severity bands** (-190 to -745) and in all ten equal-count deciles (-14 to -806); the within-decile n-weighted average is -455. This is Week 7's rates reversal and Week 8's pooled-versus-within correlation once more, now inside a coefficient. `partC_signflip.png` shows it.
**What the table does not say.** "Visits goes with lower cost at the same severity" is an association in these records. I do not read it as "more visits lower cost": the data cannot separate that from patients with better-managed care being both frequent attenders and cheaper. The negative sign is also not an instruction to send people to the clinic more.

## C4 - the honest model, coefficient table (979 training rows)

| term | coefficient | std. error | t |
|---|---|---|---|
| intercept | 8,196.66 | 612.50 | 13.38 |
| age_years | 29.57 | 5.48 | 5.39 |
| bmi | 99.12 | 17.50 | 5.66 |
| severity_index | 2,756.16 | 88.25 | 31.23 |
| chronic_conditions | 46.61 | 84.06 | 0.55 |
| visits_year | -564.37 | 62.25 | -9.07 |
| days_inpatient | 135.61 | 94.03 | 1.44 |
| distance_km | 29.72 | 9.28 | 3.20 |
| insured | -1,323.36 | 168.68 | -7.85 |
| income_household_pkr | 0.0005 | 0.0003 | 1.44 |
| region=North | -167.47 | 220.20 | -0.76 |
| region=South | 54.76 | 227.53 | 0.24 |
| region=West | -165.47 | 245.90 | -0.67 |

(East is the reference region. The 979-row intercept is 8,196.66; B2's 8,374.56 is the 1,400-row fit.) Residual standard error 2,520.70 on 966 degrees of freedom.

**Columns whose coefficient is smaller than its own standard error (|t| < 1): `chronic_conditions` and all three region dummies.** A coefficient that is below one standard error of zero is one the data cannot tell from zero once severity, age, bmi etc. are in the model. That says little about whether the column matters in the world: `chronic_conditions` probably carries the same information as `severity_index` (that is what the model says: once severity is there, it adds nothing), and the region effect is small next to PKR 2,500 of unexplained spread. `days_inpatient` and `income` (|t| about 1.4) are borderline. I report t only as a size relative to the standard error; I give no p-values because I do not know the process that made these data (no distributional claim is checkable here).
**Reading a coefficient.** Per row: one more year of age goes with PKR 29.57 higher annual cost, holding the other columns fixed; being insured goes with PKR 1,323 lower. "Holding fixed" means comparing patients who match on the other columns; it does not mean we changed anything for anyone.

**Residuals** (`partC_residuals.png`, 421 test rows): mean 18.5, sd 2,539, skew +0.07, spread 2,637 (lower half of fitted values) vs 2,442 (upper half), correlation of |residual| with fitted -0.03; Q-Q points sit on the line. No curve, no fan: a straight line in these columns is adequate and the standard errors above are a fair guide. The three most influential rows (leverage / Cook's d) are all below 0.02 Cook's d, so no single row decides anything.
