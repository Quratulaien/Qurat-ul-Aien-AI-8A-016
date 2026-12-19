# Part A - what may enter X

## Rule (written before any model is fitted)

1. **Part of the target:** a column that is a piece of, or sums with others to, the target (`cost_*_pkr` components: outpatient + inpatient + pharmacy = `annual_cost_pkr` to the rupee on all 1,400 rows) never enters `X`. A model containing one is not a model, it is the answer: R^2 on the three components is 1.0000000000, and with `cost_outpatient_pkr` alone R^2 rises from 0.83 to 0.93 without learning anything about patients.
2. **Derived from other columns of X:** a column that is an arithmetic function of columns already in `X` (a unit conversion, a sum, an indicator set that adds to the intercept) is not new evidence and makes `X` rank-deficient. It enters only *instead of* its parents, never beside them; a k-level factor enters as k-1 dummies with an intercept, or k dummies with no intercept.
3. **Recorded after the target:** a column timestamped after, or caused by, the outcome (here `meds_dispensed` for `diagnosis`) never enters a predictive model, because at the moment a prediction is wanted the column does not exist.
4. **When `kind` is not written down** (the normal case) I test rather than trust: (a) ask who records it and *when* relative to the target; (b) regress the target on it alone: an R^2 or AUC far above every legitimate predictor is a flag, not a prize; (c) run `audit_design` and the SVD null space on the matrix: any column with a nonzero coefficient in a null vector is derived from the others; (d) check whether adding it to a model of the others lifts the fit to ~1.0. A column that fails any of these is out until someone with domain knowledge says why.

## Numbers behind it (from `partA_audit.txt`)

| Matrix | shape | rank | cond(X) |
|---|---|---|---|
| 1: 9 measured + intercept + 3 region dummies | 1400 x 13 | 13 | 2.5180e+06 |
| 2: same with all 4 region dummies | 1400 x 14 | 13 (deficient by 1) | 3.42e+21 (brief: 2.45e21; anything above ~1e16 means "singular", the exact digits are LAPACK noise) |
| 3: intercept + 3 cost components | 1400 x 4 | 4 | 7.6847e+04; R^2 = 1.0000000000 |

**Dummy trap.** Dependent set found by the SVD null space: `intercept - region=East - region=North - region=South - region=West = 0`. `edalib.twin_columns()` finds nothing (pairs above 0.95: 0), because each dummy correlates only about -0.33 with the others: a pairwise check cannot see a four-way dependency.

**What `np.linalg.inv(X.T @ X)` does on it:** nothing visible. It does not raise: floating-point rounding means the exactly singular X'X reaches the factorisation as *almost* singular (a tiny rounding-sized pivot, not an exact 0), so LAPACK completes the factorisation and returns a matrix with enormous entries (here up to 8.80e+12, and X'X @ inverse is nowhere near the identity: error 7.3e+05). Nothing stops you because the routine only checks for an *exactly* zero pivot. The coefficients built from it are arithmetic noise that still look like numbers (R^2 -78.9 on training data on this machine; the brief's machine got -111.02).

**Scale spread.** sd(`income_household_pkr`) = 248,695.00; sd(`bmi`) = 4.6900; ratio income/bmi = 53,027x. (`insured` has an even smaller sd, 0.480, so the true widest/narrowest ratio is 518,382x; the brief's 53,027x is income against bmi.) This is the number Task B's gradient descent will trip over.
