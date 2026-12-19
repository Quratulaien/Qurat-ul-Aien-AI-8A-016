# Part D - logistic regression, built twice (numbers from `partD_run.txt`)

Cost minimised throughout: J(b) = -(1/n) sum [ y log p + (1-y) log(1-p) ], p = sigmoid(x'b). Split: seed 9, 1,680 train / 720 test; prevalence in train 0.1000. Standardising constants (mean, sd) are learned on the 1,680 training rows only.

## D1 - by hand on `logit_four.csv` (hours 1,2,3,4; passed 0,0,1,1)

| step | quantity | value |
|---|---|---|
| 1 | p at w = b = 0 | (0.5, 0.5, 0.5, 0.5) since sigmoid(0) = 1/2 |
| 2 | J | ln 2 = 0.6931471806 (each row costs -ln 0.5) |
| 3 | dJ/db = mean(p - y) | **0 exactly**: (0.5-0)+(0.5-0)+(0.5-1)+(0.5-1) = 0; two failures and two passes cancel exactly, because the intercept gradient is the average miss and half the labels are 1 |
| 4 | dJ/dw = mean(x (p - y)) | (1*0.5 + 2*0.5 - 3*0.5 - 4*0.5)/4 = -2/4 = **-0.5** |
| 5 | one step, eta = 1 | w = 0 - 1*(-0.5) = **0.5**, b = 0 |
| 6 | p = sigmoid(0.5 x) | (0.622459, 0.731059, 0.817574, 0.880797) |
| 7 | J | **0.6539199902** (down from 0.6931) |

### Separability
The two failing students sit at 1, 2 and the passing ones at 3, 4, so a line at x = 2.5 puts every point on the correct side. Running Newton on it (exactly k iterations, no early stop): beta = (-46.68, +18.67) at 10 iterations, (-96.68, +38.67) at 20, (-136.68, +54.67) at 28; **the weight grows by 2.000 per iteration, the log-loss falls 4.4e-5, 2.0e-9, 6.7e-13 and the boundary -b0/b1 stays at 2.5000000 each time.** The 40-iteration checkpoint in the brief (-118.29, +47.32, log-loss 2.86e-11) is on the same ray (ratio exactly 2.5) but my pure Newton step does not stop at that point: from iteration 39 the weights p(1-p) have collapsed to a size where X'WX is singular in float64 and `solve` raises, so I report iterates up to 38 (beta1 = 74.67) and the failure. (Gradient descent at eta = 1 shows the same thing more slowly: w = 0.69, 2.40, 5.80 after 10, 100, 1,000 steps while the boundary drifts 1.79, 2.39, 2.47 towards 2.5.)
**Why the MLE does not exist:** when one line separates the classes, scaling (b0, b1) up by any factor still classifies everything correctly and makes every p closer to 0 or 1, so the log-loss can always be pushed lower; its infimum, 0, is reached only at infinity. **Why -b0/b1 is what you report:** it is the same number at every scale, so it is the only part of the fit the data actually determine: "the model switches from fail to pass at 2.5 hours", not "the weight is 47".

## D2 - gradient descent on `screening_outcomes.csv`

Gradient: (1/n) X'(p - y). Stopping: max|grad| <= 1e-10 (converged) or 30,000 steps (stalled).

| eta | verdict | train log-loss | max abs(b - b_IRLS) |
|---|---|---|---|
| 0.1 (raw) | stalled, oscillating | 13.316 | 30.75 |
| 1e-4 (raw) | stalled | 0.32231559 | 10.84 |
| 1e-6 (raw) | stalled | 0.33158305 | 10.86 |
| 0.5 (standardised) | **converged, 1,084 steps** | **0.28036271** | **2.1e-8** (after back-transform) |

At eta = 0.1 the loss ends far *above* 0.6931, the score of saying "50 %" to everybody: the step is too big for the glucose and sbp columns (values around 100-150), each step overshoots, and the weights bounce between the saturated ends of the sigmoid. The exact value at 30,000 steps is path-dependent (the brief reports 2.763; mine 13.3), the point stands either way: it is worse than guessing. For scale: always predicting the training prevalence 0.10 scores 0.3251, so the two small-eta runs at 0.322 and 0.332 are "stalled near the baseline", not near the optimum (0.2804). The 1,084 steps is rule-dependent (827 at tolerance 1e-8, 1,341 at 1e-12; the brief's 1,055 used another rule).
Back-transform as in Task B (b_j = b~_j / sd_j; b0 = b~0 - sum b~_j mu_j / sd_j).

## D3 - Newton / IRLS (raw columns, no standardising)

b <- b + solve(X'WX, X'(y - p)), W = diag(p(1-p)); a solve is used, never an inverse. It stops when the largest step is < 1e-12: **8 iterations** (the brief counts 9; the log-loss has the same eight digits from iteration 4). Train log-loss **0.28036271**; coefficients intercept -10.861764, glucose +0.031866, family_history +0.769996, activity -0.173354, and all nine agree with the standardised gradient-descent solution to 2e-8.

**Why Newton ignores the scale of the columns.** Newton's step is the inverse curvature times the slope. Rescaling a column by c multiplies its slope by c and its curvature by c^2 and so its step by 1/c, which is exactly the factor by which its coefficient must change: the iteration in the rescaled problem is the same iteration, rewritten in other units (it is affine invariant). Gradient descent uses one number, eta, for every direction, and the largest curvature (glucose, around 100^2) caps how big it may be, which makes it crawl in the flat directions (the intercept, activity). **What IRLS costs:** forming X'WX is O(n p^2) and solving it O(p^3) every iteration, and it needs all of X in memory; with p in the tens of thousands, or streaming/mini-batch data, that is too much, and gradient descent (cheap O(n p) step, works with mini-batches) is the choice, preferably after standardising. Newton also fails where W collapses, as the separable example showed.

## D4 - odds ratios (`partD_coefficients.csv`)

| column | beta | odds ratio | plain English |
|---|---|---|---|
| age_years | +0.036499 | 1.0372 | each extra year multiplies the odds of a positive diagnosis by 1.037 |
| bmi | +0.069677 | 1.0722 | each extra kg/m2 multiplies the odds by 1.072 |
| glucose_mgdl | +0.031866 | 1.0324 | each extra mg/dL multiplies the odds by 1.032 (10 mg/dL: 1.0324^10 = 1.38) |
| sbp_mmhg | +0.014166 | 1.0143 | each extra mmHg multiplies the odds by 1.014 |
| family_history | +0.769996 | 2.1598 | the odds are 2.16 times as large as for a patient with no family history, other columns equal |
| smoker | +0.451873 | 1.5713 | smokers' odds are 1.57 times non-smokers' |
| activity_hrs_week | -0.173354 | 0.8408 | each extra weekly hour multiplies the odds by 0.841, a 16 % reduction **in the odds** |
| sex=M | +0.238005 | 1.2687 | men's odds are 1.27 times women's |
| intercept | -10.861764 | 1.9e-5 | odds for a woman with every column at zero: an extrapolation, not a patient |

These are associations in this sample, not effects of changing anyone's habits.
**2.16 is not "116 % more likely".** Family history multiplies the *odds* by 2.1598, which moves the *probability* by different amounts at different starting points:
- baseline p = 0.05 (odds 0.0526) -> odds 0.1137 -> **p = 0.1021**: a rise of 5.2 percentage points (about 2x).
- baseline p = 0.40 (odds 0.6667) -> odds 1.4398 -> **p = 0.5901**: a rise of 19.0 percentage points (about 1.5x).
The same odds ratio, a 3.6 times larger absolute change at the second starting point. Only for rare outcomes (p near 0) does the odds ratio approximate a ratio of probabilities.

## D5 - the oracle (comparison only)

`LogisticRegression(fit_intercept=False, C=1e12, max_iter=5000, tol=1e-10)` on the same 1,680 x 9 matrix: **max abs(sklearn - my IRLS) = 2.8e-6** (brief: about 8.2e-6). `C` must be that large because scikit-learn always minimises (1/2)||b||^2 + C * (summed log-loss): `C` is the inverse of the ridge penalty strength. With the default C = 1 the penalty shrinks every coefficient and the two solvers minimise different functions; I measured a gap of 5.5 with C = 1. Setting C = 1e12 makes the penalty vanishingly small, so the comparison is of two solvers of the *same* un-penalised problem.
