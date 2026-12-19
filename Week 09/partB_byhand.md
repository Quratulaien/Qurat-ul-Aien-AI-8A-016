# Part B - by hand, and the written answers

Everything numeric is printed by `partB_linear.py` (`partB_run.txt`); every solver is in `mylib.py`.

## B1 - `ols_six.csv` by hand

Rows (x1, x2, y): (-1,-1,40) (-1,+1,44) (0,-1,45) (0,+1,55) (+1,-1,56) (+1,+1,60).

1. **X** is 6 x 3: a column of ones, x1 = (-1,-1,0,0,1,1), x2 = (-1,1,-1,1,-1,1).
2. **X'X**: ones.ones = 6; ones.x1 = -1-1+0+0+1+1 = 0; ones.x2 = -1+1-1+1-1+1 = 0; x1.x1 = 1+1+0+0+1+1 = 4; x1.x2 = (-1)(-1)+(-1)(1)+0+0+(1)(-1)+(1)(1) = 1-1-1+1 = 0; x2.x2 = 6. So **X'X = diag(6, 4, 6)**.
3. **X'y**: sum y = 40+44+45+55+56+60 = **300**; x1.y = -40-44+0+0+56+60 = **32**; x2.y = -40+44-45+55-56+60 = **18**.
4. **(X'X)^-1 = diag(1/6, 1/4, 1/6)** (invert each diagonal entry).
5. **beta = (300/6, 32/4, 18/6) = (50, 8, 3)**.
6. **Fitted** = 50 + 8 x1 + 3 x2 = 39, 45, 47, 53, 55, 61, so **e = y - fitted = (+1, -1, -2, +2, +1, -1)**.
7. **Sums:** sum e = 1-1-2+2+1-1 = 0; sum x1 e = -1+1+0+0+1-1 = 0; sum x2 e = -1-1+2+2-1-1 = 0. All three had to be zero because they are the normal equations X'e = X'(y - X beta) = X'y - X'X beta = 0: the residual vector is orthogonal to every column of X (the intercept column gives sum e = 0).
8. **SSE** = 1+1+4+4+1+1 = **12**; mean y = 50, deviations -10,-6,-5,5,6,10, **SST** = 100+36+25+25+36+100 = **322**; **SSR** = 322 - 12 = **310**.
9. **R^2** = 310/322 = 155/161 = **0.9627329193**.
10. **sigma^2** = SSE/(n-p) = 12/(6-3) = **4**, sigma = **2**.
11. **se(beta)** = sigma sqrt(diag (X'X)^-1) = 2 x sqrt(1/6, 1/4, 1/6) = **(0.816497, 1.000000, 0.816497)**.
12. **t(beta1)** = 8 / 1 = **8.000000**.

*X'X came out diagonal.* So x1 and x2 are orthogonal (and both orthogonal to the intercept): each column carries information the others do not, and the coefficient on one cannot be changed by whether the other is in the model. Confirmed: regressing y on x1 alone gives **8** again (code prints `[50. 8.]`). On `clinic_costs.csv` the predictors are *not* orthogonal (r(visits, severity) = +0.85), so I predict the multiple-regression coefficient will differ from the simple one, and by a lot: it does, and it changes sign (Task C3).
*se(beta1) = 1 exactly* because se = sigma sqrt((X'X)^-1_11) = 2 x sqrt(1/4) = 2 x 1/2 = 1.

**`ols_five.csv`:** Sxx = 10, Sxy = 100, beta1 = 10, beta0 = 20; residuals -5,+5,0,+5,-5; SSE = 100, SST = 1100, **R^2 = 10/11 = 0.9090909091**, **RMSE = sqrt(100/5) = 4.472136**, **MAE = 20/5 = 4.000000**; the code reproduces all of them.

## B2 - five solvers, and why I would still prefer QR

All five agree on Matrix 1 to **1.4e-9** (worst pair, SVD vs inv); beta(severity) = +2817.22, beta(visits) = -591.49, beta(insured) = -1353.04. Timings (ms, best of 20): inv 0.04, solve 0.04, Cholesky 0.06, QR 0.23, SVD 0.27.
**Why QR anyway:** the normal equations work with X'X, whose condition number is the *square* of X's (cond(X) = 2.5e6 here, cond(X'X) = 6.3e12, i.e. 12.8 of float64's ~16 digits are consumed), so agreement here is luck of a moderately conditioned matrix; QR works on X itself, loses only about 6.4 digits, and costs a fraction of a millisecond more.

## B3 - the same five on the singular Matrix 2 (nothing raised)

| Solver | max abs beta (this machine) | R^2 of its own fit | brief |
|---|---|---|---|
| inv(X'X) | 8.19e4 | -144.07 | 2.13e5 / -111.02 |
| solve(X'X) | 3.71e4 | 0.830681 | 2.105e5 / 0.830681 |
| Cholesky | 8.37e3 | 0.830681 | (not in the brief) |
| QR | 1.65e17 | 0.830606 | 4.375e16 / 0.830681 |
| SVD / pinv | 6.606e3 | 0.830681 | 6.606e3 / 0.830681 |

The *magnitudes* of the three noisy rows depend on the BLAS/LAPACK build (rounding noise is not reproducible across machines); the pattern and pinv's 6.606e3 do reproduce.

1. **Three of the four fit identically** because the *fitted values* X beta are unique even when beta is not: the column space of X is the same 13-dimensional space whichever way the dependent column is handled, and the fit is the projection of y onto that space. Adding c to the intercept and subtracting c from all four dummies changes beta by a vector in the null space and changes X beta by exactly zero, so R^2 is a property of the space, not of the coefficients.
2. **One does not even fit.** R^2 < 0 means the model's squared error is larger than that of predicting the mean of y for everybody. Only `inv(X'X)` produced it because it is the only route that *forms the inverse of a numerically singular matrix*: the inverse's entries are ~1e12 and the product `inv @ (X'y)` subtracts huge nearly equal numbers, so the beta it returns does not even satisfy the normal equations. `solve`, Cholesky and SVD solve the equations directly and land on *a* solution of the (consistent) system.
3. **Only pinv gives coefficients you could show anyone.** QR's reach 1e17 (a zero in R's diagonal divided into). When the solution is not unique, the pseudo-inverse returns the **minimum-norm** solution (the one with the smallest sum of squared coefficients, the one with no gratuitous cancellation between huge numbers). It is the defensible choice because it is unique, stable, and the unique solution orthogonal to the null space; but the individual intercept/dummy values still carry no meaning (only differences between regions do, e.g. North - East = -310.35).

**The fix I chose:** drop a dummy (`region=East` becomes the reference level), i.e. Matrix 1, rank 13/13, so every coefficient means something ("compared with East"). The alternatives: drop the intercept (then each dummy is that region's mean level, fine but unfamiliar), or pinv and say plainly that the individual coefficients are not identified.

## B4 - gradient descent

Stopping rule: **max |gradient| <= 1e-11** ('converged'); cost > 1e30 or non-finite -> 'DIVERGED'; 20,000 steps -> 'stalled'. Optimum J (QR) = 3,148,538.297439.

| eta (raw columns) | verdict | final J | max abs(beta - beta_QR) |
|---|---|---|---|
| 1e-1 | DIVERGED after 2 steps | 1.665e48 | 5.49e18 |
| 1e-6 | DIVERGED after 3 steps | 2.025e38 | 6.06e13 |
| 1e-12 | stalled at 20,000 steps | 1.5916e8 | 8,374.56 |
| 1e-14 | stalled at 20,000 steps | 1.5917e8 | 8,374.56 |

Standardised (mu, sd from the same matrix; eta = 0.5): **converged in 591 iterations** (the brief's 617 used a different stopping rule; with a looser or tighter gradient tolerance I get 450-624), final J = **3,148,538.29743937** = exact J, max abs(beta_back - beta_QR) = **4.0e-11** (brief: ~1.05e-11).

**Back-transform.** Fit on x~_j = (x_j - mu_j)/sd_j gives yhat = b~0 + sum_j b~_j (x_j - mu_j)/sd_j = [b~0 - sum_j b~_j mu_j / sd_j] + sum_j (b~_j / sd_j) x_j, so **b_j = b~_j / sd_j** and **b0 = b~0 - sum_j b~_j mu_j / sd_j**. Implemented as `mylib.back_transform` and confirmed numerically against QR above (4e-11).

**The sentence that earns the mark:** what was unsuitable was not the data but the *units*: income in rupees (sd 248,695) and `insured` (sd 0.48) put a factor of ~10^5 between the axes of the same bowl, so no single learning rate is stable for one and fast for the other; standardising makes the bowl round. It is exactly Week 8's PCA lesson (variance has units; scale before anything that uses it), now for the gradient: the memo concluded "unsuitable data" from a failure of its own preprocessing.

## B5 - the two-parameter picture

`partB_path.png`: visits_year + intercept, raw, eta = 0.01, 300 steps. The path shoots up to b1 about 3,200 (overshooting the exact 1,712) in ~10 steps, then crawls along the valley floor towards the star with b0 still thousands of rupees short. The loss curve only shows "falling then flat"; the path shows it is flat *because* the walk is on a nearly flat valley floor in the b0 direction while bouncing off the steep b1 wall: an ill-conditioned bowl, which a loss curve cannot tell apart from convergence.

## B6 - the oracle (comparison only)

`LinearRegression(fit_intercept=False)` on Matrix 1: default settings disagree with my QR by **8.4e3** (and give J = 3.80e6 against the exact 3.149e6). Cause, found by reading scikit-learn 1.9.1's source: it calls `scipy.linalg.lstsq(X, y, cond=tol)` with `tol = 1e-6`, which *discards singular values below 1e-6 x the largest*; Matrix 1 has cond(X) = 2.5e6, so one is thrown away. With `tol=1e-12` nothing is truncated and **max abs(sklearn - my QR) = 2.4e-9** (brief: ~3.8e-9). The library's default silently solves a slightly different problem on a matrix this ill-scaled; that is what the "oracle" comparison is for.
