"""Part A - the design matrix, before anything is solved. Writes partA_audit.txt and partA_rules.md."""
import numpy as np
import pandas as pd

from w9paths import DATA, HERE, Tee
import mylib as M
import reglib as R
import edalib as E

tee = Tee(HERE / "partA_audit.txt")
df = pd.read_csv(DATA / "clinic_costs.csv")
y = df.annual_cost_pkr.values.astype(float)
MEAS = ["age_years", "bmi", "severity_index", "chronic_conditions", "visits_year", "days_inpatient",
        "distance_km", "insured", "income_household_pkr"]
COMP = ["cost_outpatient_pkr", "cost_inpatient_pkr", "cost_pharmacy_pkr"]


def show(title, a):
    print(f"\n--- {title}")
    for k in ("n", "p", "rank", "rank_deficiency", "cond_X", "cond_XtX", "digits_lost", "constant_columns", "nan_columns", "safe_to_invert"):
        v = a[k]
        print(f"  {k:18s} {v:.4e}" if isinstance(v, float) else f"  {k:18s} {v}")


X1, n1 = R.design_matrix(df, MEAS, ["region"], True, True)
X2, n2 = R.design_matrix(df, MEAS, ["region"], True, False)
X3 = np.c_[np.ones(len(df)), df[COMP].values.astype(float)]
n3 = ["intercept"] + COMP

print("A1  audit_design() on three matrices built from clinic_costs.csv (1,400 rows)")
a1, a2, a3 = M.audit_design(X1, n1), M.audit_design(X2, n2), M.audit_design(X3, n3)
show("Matrix 1: 9 measured + intercept + region (drop_first=True)", a1)
show("Matrix 2: same, ALL FOUR region dummies", a2)
show("Matrix 3: intercept + the three cost_*_pkr components", a3)
print("\ncross-check against reglib.condition_report (comparison only):")
for nm, X, names in (("matrix 1", X1, n1), ("matrix 2", X2, n2)):
    r = R.condition_report(X, names)
    print(f"  {nm}: reglib says", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("rank", "cond_X", "cond_XtX")} if isinstance(r, dict) else r)
b3 = M.ols_qr(X3, y)
r2_3 = M.r2(y, X3 @ b3)
print(f"\nMatrix 3: R^2 of annual_cost_pkr on the three components = {r2_3:.10f}")
print(f"  max |sum of components - annual_cost_pkr| over 1,400 rows = {np.abs(df[COMP].sum(axis=1) - df.annual_cost_pkr).max():.0f} rupees")

print("\nA2  the dummy trap")
for s in M.dependent_set(X2, n2):
    print("  null-space vector (SVD):", s)
print("  intercept - region=East - region=North - region=South - region=West = 0   (all four dummies sum to the intercept column)")
rr = E.twin_columns(pd.DataFrame(X2[:, 1:], columns=n2[1:]), thresh=0.95)
dm = pd.DataFrame(X2[:, -4:], columns=n2[-4:]).corr().values
print(f"  pairwise |r| among the four dummies: {np.abs(dm[np.triu_indices(4, 1)]).min():.2f} .. {np.abs(dm[np.triu_indices(4, 1)]).max():.2f} "
      f"-> edalib.twin_columns() pairs above 0.95: {rr['n_pairs']}")
XtX = X2.T @ X2
with np.errstate(all="ignore"):
    inv = np.linalg.inv(XtX)          # does NOT raise
print(f"  np.linalg.inv(X'X) on matrix 2: no exception. cond(X'X) = {np.linalg.cond(XtX):.3e}; max |entry of inverse| = {np.abs(inv).max():.3e}; "
      f"X'X @ inv - I has max |entry| {np.abs(XtX @ inv - np.eye(14)).max():.3e}")
print(f"  the beta built from it has max|beta| = {np.abs(inv @ X2.T @ y).max():.4e} and R^2 = {M.r2(y, X2 @ (inv @ X2.T @ y)):.4f}  (platform-dependent noise)")
print(f"  fix chosen: drop one dummy (region=East becomes the reference level) -> matrix 1, rank {a1['rank']} of {a1['p']}, cond {a1['cond_X']:.4e}")

print("\nA3  scale spread (Task B needs it)")
sd = df[MEAS].std()
print(f"  sd(income_household_pkr) = {sd['income_household_pkr']:,.2f}")
print(f"  sd(bmi)                  = {sd['bmi']:.4f}")
print(f"  ratio widest/narrowest   = {sd.max() / sd.min():,.0f}x   (narrowest sd column: {sd.idxmin()} = {sd.min():.4f}; "
      f"the brief's 53,027 compares income with bmi: {sd['income_household_pkr']/sd['bmi']:,.0f})")
print("  all other columns' sd:", {k: round(float(v), 3) for k, v in sd.items() if k != 'income_household_pkr'})
tee.close()

rules = f"""# Part A - what may enter X

## Rule (written before any model is fitted)

1. **Part of the target:** a column that is a piece of, or sums with others to, the target (`cost_*_pkr` components: outpatient + inpatient + pharmacy = `annual_cost_pkr` to the rupee on all 1,400 rows) never enters `X`. A model containing one is not a model, it is the answer: R^2 on the three components is {r2_3:.10f}, and with `cost_outpatient_pkr` alone R^2 rises from 0.83 to 0.93 without learning anything about patients.
2. **Derived from other columns of X:** a column that is an arithmetic function of columns already in `X` (a unit conversion, a sum, an indicator set that adds to the intercept) is not new evidence and makes `X` rank-deficient. It enters only *instead of* its parents, never beside them; a k-level factor enters as k-1 dummies with an intercept, or k dummies with no intercept.
3. **Recorded after the target:** a column timestamped after, or caused by, the outcome (here `meds_dispensed` for `diagnosis`) never enters a predictive model, because at the moment a prediction is wanted the column does not exist.
4. **When `kind` is not written down** (the normal case) I test rather than trust: (a) ask who records it and *when* relative to the target; (b) regress the target on it alone: an R^2 or AUC far above every legitimate predictor is a flag, not a prize; (c) run `audit_design` and the SVD null space on the matrix: any column with a nonzero coefficient in a null vector is derived from the others; (d) check whether adding it to a model of the others lifts the fit to ~1.0. A column that fails any of these is out until someone with domain knowledge says why.

## Numbers behind it (from `partA_audit.txt`)

| Matrix | shape | rank | cond(X) |
|---|---|---|---|
| 1: 9 measured + intercept + 3 region dummies | 1400 x 13 | {a1['rank']} | {a1['cond_X']:.4e} |
| 2: same with all 4 region dummies | 1400 x 14 | {a2['rank']} (deficient by 1) | {a2['cond_X']:.2e} (brief: 2.45e21; anything above ~1e16 means "singular", the exact digits are LAPACK noise) |
| 3: intercept + 3 cost components | 1400 x 4 | {a3['rank']} | {a3['cond_X']:.4e}; R^2 = {r2_3:.10f} |

**Dummy trap.** Dependent set found by the SVD null space: `intercept - region=East - region=North - region=South - region=West = 0`. `edalib.twin_columns()` finds nothing (pairs above 0.95: {rr['n_pairs']}), because each dummy correlates only about -0.33 with the others: a pairwise check cannot see a four-way dependency.

**What `np.linalg.inv(X.T @ X)` does on it:** nothing visible. It does not raise: floating-point rounding means the exactly singular X'X reaches the factorisation as *almost* singular (a tiny rounding-sized pivot, not an exact 0), so LAPACK completes the factorisation and returns a matrix with enormous entries (here up to {np.abs(inv).max():.2e}, and X'X @ inverse is nowhere near the identity: error {np.abs(XtX @ inv - np.eye(14)).max():.1e}). Nothing stops you because the routine only checks for an *exactly* zero pivot. The coefficients built from it are arithmetic noise that still look like numbers (R^2 {M.r2(y, X2 @ (inv @ X2.T @ y)):.1f} on training data on this machine; the brief's machine got -111.02).

**Scale spread.** sd(`income_household_pkr`) = {sd['income_household_pkr']:,.2f}; sd(`bmi`) = {sd['bmi']:.4f}; ratio income/bmi = {sd['income_household_pkr']/sd['bmi']:,.0f}x. (`insured` has an even smaller sd, {sd.min():.3f}, so the true widest/narrowest ratio is {sd.max()/sd.min():,.0f}x; the brief's 53,027x is income against bmi.) This is the number Task B's gradient descent will trip over.
"""
(HERE / "partA_rules.md").write_text(rules)
print("wrote partA_audit.txt, partA_rules.md")
