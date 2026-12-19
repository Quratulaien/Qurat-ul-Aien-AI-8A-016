"""mylib - my own solvers and metrics for Week 9 (numpy only; no scikit-learn, scipy or statsmodels).

Everything here is written from the cost functions
    linear    J(b) = (1/2n) sum (y_i - x_i'b)^2
    logistic  J(b) = -(1/n) sum [y log p + (1-y) log(1-p)],  p = sigmoid(x'b)
Conventions: X is (n, p) float64 and carries its own intercept column if one is wanted.
"""
from __future__ import annotations

import time
import numpy as np

# ----------------------------------------------------------------------------- split

def published_split(n: int, seed: int = 9, frac: float = 0.70):
    """The brief's split: permutation from default_rng(seed); first int(frac*n) rows train.

    Assumes nothing about the data; returns (train_idx, test_idx).
    """
    perm = np.random.default_rng(seed).permutation(n)
    k = int(frac * n)
    return perm[:k], perm[k:]


# ----------------------------------------------------------------------------- design matrix

def audit_design(X, names=None) -> dict:
    """Audit a design matrix BEFORE solving: n, p, rank, deficiency, cond(X), cond(X'X),
    digits of a float64 (~16) consumed by cond(X'X), constant columns, NaN columns.

    Rank is counted from the singular values with the usual tolerance
    s_max * max(n, p) * eps. cond is s_max / s_min (inf when s_min is 0 to that tolerance
    is NOT applied: the raw ratio is reported, so a rank-deficient matrix shows ~1e16-1e21).
    """
    X = np.asarray(X, float)
    n, p = X.shape
    names = list(names) if names is not None else [f"x{j}" for j in range(p)]
    nan_cols = [names[j] for j in range(p) if np.isnan(X[:, j]).any()]
    out = {"n": n, "p": p, "nan_columns": nan_cols,
           "constant_columns": [names[j] for j in range(p) if np.nanstd(X[:, j]) == 0 and names[j] != "intercept"]}
    if nan_cols:
        out.update(rank=None, rank_deficiency=None, cond_X=np.nan, cond_XtX=np.nan, digits_lost=np.nan,
                   safe_to_invert=False)
        return out
    s = np.linalg.svd(X, compute_uv=False)
    tol = s.max() * max(n, p) * np.finfo(float).eps
    rank = int((s > tol).sum())
    cond = float(s.max() / s.min()) if s.min() > 0 else float("inf")
    out.update(rank=rank, rank_deficiency=p - rank, cond_X=cond, cond_XtX=cond ** 2,
               digits_lost=float(np.log10(cond ** 2)) if np.isfinite(cond) else float("inf"),
               safe_to_invert=bool(rank == p and np.log10(cond ** 2) < 12))
    return out


def dependent_set(X, names, tol_rel: float = 1e-8) -> list[str]:
    """Columns involved in an exact linear dependency, from the SVD null space.

    Takes right-singular vectors whose singular value is below tol_rel * s_max and reports
    the combination, normalised so that the largest coefficient is +-1, as 'a*col1 + b*col2 = 0'.
    A pairwise correlation check cannot see a 4-way dependency; the null space can.
    """
    X = np.asarray(X, float)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    out = []
    for k in np.where(s < tol_rel * s.max())[0]:
        v = Vt[k]
        v = v / v[np.argmax(np.abs(v))]
        terms = [f"{c:+.3g}*{nm}" for c, nm in zip(v, names) if abs(c) > 1e-6]
        out.append(" ".join(terms) + " = 0")
    return out


def standardise(X, mu=None, sd=None):
    """Centre and scale columns (population sd, ddof=0). A constant column (the intercept)
    is left unchanged. If mu/sd are supplied they are applied as given (fit on train, apply
    to test). Returns (Xs, mu, sd)."""
    X = np.asarray(X, float)
    if mu is None:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        const = sd == 0
        mu = np.where(const, 0.0, mu)
        sd = np.where(const, 1.0, sd)
    return (X - mu) / sd, mu, sd


def back_transform(beta_s, mu, sd):
    """Convert coefficients fitted on standardised columns back to original units.

    With x~_j = (x_j - mu_j)/sd_j the fit b~0 + sum b~_j x~_j equals
        b0 + sum b_j x_j  with  b_j = b~_j / sd_j   and   b0 = b~0 - sum_j b~_j mu_j / sd_j.
    (The intercept column has mu = 0, sd = 1, so it contributes b~0 only.)
    """
    beta_s = np.asarray(beta_s, float)
    b = beta_s / sd
    # intercept column: index where sd == 1 and mu == 0 and it is the constant column
    # general form: b0 = b~0 - sum_{j != intercept} b~_j mu_j / sd_j ; mu_j = 0 for the intercept term itself
    icpt = int(np.where((mu == 0) & (sd == 1))[0][0]) if ((mu == 0) & (sd == 1)).any() else None
    b[icpt] = beta_s[icpt] - np.sum(beta_s * mu / sd)
    return b


# ----------------------------------------------------------------------------- five OLS solvers

def ols_inv(X, y):
    """Normal equations with an explicit inverse: inv(X'X) @ X'y. Squares the condition number
    AND forms an inverse; kept only to show what it does on a singular matrix."""
    return np.linalg.inv(X.T @ X) @ (X.T @ y)


def ols_solve(X, y):
    """Normal equations, solved: solve(X'X, X'y). No inverse is formed; still squares cond(X)."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def _forward(L, b):
    """Solve L z = b for lower-triangular L by forward substitution."""
    z = np.zeros_like(b, dtype=float)
    for i in range(len(b)):
        z[i] = (b[i] - L[i, :i] @ z[:i]) / L[i, i]
    return z


def _backward(U, b):
    """Solve U x = b for upper-triangular U by back substitution."""
    x = np.zeros_like(b, dtype=float)
    for i in range(len(b) - 1, -1, -1):
        x[i] = (b[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def ols_cholesky(X, y):
    """Cholesky: X'X = L L', then L z = X'y and L' b = z (two triangular solves)."""
    L = np.linalg.cholesky(X.T @ X)
    return _backward(L.T, _forward(L, X.T @ y))


def ols_qr(X, y):
    """QR: X = QR (Householder, via numpy), then back-substitute R b = Q'y.
    Works on X itself, so the error scales with cond(X), not cond(X)^2."""
    Q, R = np.linalg.qr(X)
    return _backward(R, Q.T @ y)


def ols_svd(X, y, rcond: float = 1e-12):
    """SVD / pseudo-inverse: X = U S V', b = V S^+ U' y, discarding singular values below
    rcond * s_max. When the solution is not unique this is the minimum-norm one."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > rcond * s.max()
    return Vt.T[:, keep] @ ((U.T @ y)[keep] / s[keep])


SOLVERS = {"inv": ols_inv, "solve": ols_solve, "cholesky": ols_cholesky, "qr": ols_qr, "svd": ols_svd}


def time_solver(f, X, y, reps: int = 5):
    """Best-of-reps wall time in milliseconds, and the result."""
    best, res = np.inf, None
    for _ in range(reps):
        t = time.perf_counter()
        try:
            res = f(X, y)
        except Exception as e:  # a failure is a result, not a crash
            res = e
        best = min(best, time.perf_counter() - t)
    return best * 1e3, res


# ----------------------------------------------------------------------------- gradient descent (linear)

def cost_linear(X, y, b):
    """J(b) = (1 / 2n) * sum (y - Xb)^2."""
    r = y - X @ b
    return float(r @ r / (2 * len(y)))


def gd_linear(X, y, eta, max_iter=20000, gtol=1e-11, b0=None, diverge_at=1e30):
    """Batch gradient descent on J(b) = (1/2n)||y - Xb||^2, grad = -(1/n) X'(y - Xb).

    Stopping rule (stated): stop when the largest gradient component max|g| <= gtol -> 'converged';
    or when J is not finite / exceeds `diverge_at` -> 'DIVERGED'; or at max_iter -> 'stalled'.
    (A loss-change rule would call the raw-column runs 'converged' at step 1 because the loss barely moves.)
    Returns (beta, history_of_J, n_iter, verdict).
    """
    n, p = X.shape
    b = np.zeros(p) if b0 is None else np.array(b0, float)
    hist = [cost_linear(X, y, b)]
    verdict = "stalled"
    with np.errstate(all="ignore"):
        for k in range(1, max_iter + 1):
            g = -(X.T @ (y - X @ b)) / n
            if np.max(np.abs(g)) <= gtol:
                return b, hist, k - 1, "converged"
            b = b - eta * g
            J = cost_linear(X, y, b)
            hist.append(J)
            if not np.isfinite(J) or J > diverge_at:
                verdict = "DIVERGED"
                return b, hist, k, verdict
    return b, hist, max_iter, verdict


# ----------------------------------------------------------------------------- regression metrics

def sse(y, yhat):
    """Sum of squared errors."""
    e = np.asarray(y, float) - np.asarray(yhat, float)
    return float(e @ e)


def r2(y, yhat):
    """R^2 = 1 - SSE/SST, SST about the mean of y (the y supplied: for a test set this is the
    TEST mean, so R^2 is negative whenever the model is worse than predicting that mean)."""
    y = np.asarray(y, float)
    return 1.0 - sse(y, yhat) / float(((y - y.mean()) ** 2).sum())


def adj_r2(y, yhat, p):
    """Adjusted R^2 = 1 - (1 - R^2)(n - 1)/(n - p), p = number of columns INCLUDING the intercept."""
    n = len(y)
    return 1.0 - (1.0 - r2(y, yhat)) * (n - 1) / (n - p)


def rmse(y, yhat):
    """Root mean squared error."""
    return float(np.sqrt(sse(y, yhat) / len(y)))


def mae(y, yhat):
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def mape(y, yhat):
    """Mean absolute percentage error (in %). Undefined where y == 0 (those rows raise)."""
    y = np.asarray(y, float)
    if (y == 0).any():
        raise ValueError("MAPE undefined for y == 0")
    return float(np.mean(np.abs((y - np.asarray(yhat, float)) / y)) * 100)


def rse(y, yhat, p):
    """Residual standard error sqrt(SSE / (n - p)), p includes the intercept."""
    return float(np.sqrt(sse(y, yhat) / (len(y) - p)))


def ols_se(X, y, beta):
    """Standard errors sqrt(diag(sigma^2 (X'X)^-1)), sigma^2 = SSE/(n-p). (X'X)^-1 is formed
    here because the diagonal of the inverse is the thing wanted."""
    n, p = X.shape
    s2 = sse(y, X @ beta) / (n - p)
    return np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))


# ----------------------------------------------------------------------------- logistic

def sigmoid(z):
    """Numerically stable logistic function 1/(1+exp(-z))."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def logloss(X, y, b, eps=1e-15):
    """J(b) = -(1/n) sum [y log p + (1-y) log(1-p)] via the stable form
    mean( log(1+exp(z)) - y z ), which does not overflow for large |z|."""
    z = X @ b
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def logloss_p(y, p, eps=1e-15):
    """Log-loss from probabilities, clipped to [eps, 1-eps]."""
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def gd_logistic(X, y, eta, max_iter=30000, gtol=1e-10, b0=None):
    """Batch gradient descent for logistic regression, grad = (1/n) X'(p - y).
    Stops when max|grad| <= gtol ('converged') or at max_iter ('stalled').
    Returns (beta, history_of_J, n_iter, verdict)."""
    n, p_ = X.shape
    b = np.zeros(p_) if b0 is None else np.array(b0, float)
    hist = [logloss(X, y, b)]
    with np.errstate(all="ignore"):
        for k in range(1, max_iter + 1):
            g = X.T @ (sigmoid(X @ b) - y) / n
            if np.max(np.abs(g)) <= gtol:
                return b, hist, k - 1, "converged"
            b = b - eta * g
            hist.append(logloss(X, y, b))
    return b, hist, max_iter, "stalled"


def irls(X, y, max_iter=100, tol=1e-10, b0=None):
    """Newton-Raphson / IRLS: b <- b + solve(X'WX, X'(y - p)), W = diag(p(1-p)).
    Uses solve (never an inverse). Stops when the Newton decrement is below tol, or when
    max|step| < tol. Returns (beta, history_of_J, n_iter)."""
    n, p_ = X.shape
    b = np.zeros(p_) if b0 is None else np.array(b0, float)
    hist = [logloss(X, y, b)]
    for k in range(1, max_iter + 1):
        pr = sigmoid(X @ b)
        w = pr * (1 - pr)
        H = X.T @ (X * w[:, None])
        step = np.linalg.solve(H, X.T @ (y - pr))
        b = b + step
        hist.append(logloss(X, y, b))
        if np.max(np.abs(step)) < tol:
            return b, hist, k
    return b, hist, max_iter


def odds_ratio(beta):
    """exp(beta): multiplicative change in the ODDS p/(1-p) per unit of the column."""
    return np.exp(beta)


def prob_after_or(p0, OR):
    """Probability after applying an odds ratio to a baseline probability p0:
    odds1 = OR * p0/(1-p0); p1 = odds1/(1+odds1)."""
    o = OR * p0 / (1 - p0)
    return o / (1 + o)


# ----------------------------------------------------------------------------- classification metrics

def confusion(y, pred):
    """Returns (tp, fn, fp, tn). Orientation: actual-positive first (textbook), i.e. the
    OPPOSITE order of sklearn.metrics.confusion_matrix [[tn, fp], [fn, tp]]."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    return (int(((y == 1) & (pred == 1)).sum()), int(((y == 1) & (pred == 0)).sum()),
            int(((y == 0) & (pred == 1)).sum()), int(((y == 0) & (pred == 0)).sum()))


def accuracy(tp, fn, fp, tn):
    """(TP+TN)/N. Meaningless without the prevalence beside it."""
    return (tp + tn) / (tp + fn + fp + tn)


def precision(tp, fn, fp, tn):
    """TP/(TP+FP): of those flagged, how many were diagnosed. 0 if nobody was flagged."""
    return tp / (tp + fp) if tp + fp else 0.0


def recall(tp, fn, fp, tn):
    """TP/(TP+FN): of those diagnosed, how many were found."""
    return tp / (tp + fn) if tp + fn else 0.0


def specificity(tp, fn, fp, tn):
    """TN/(TN+FP): of those clear, how many were left alone."""
    return tn / (tn + fp) if tn + fp else 0.0


def f1(tp, fn, fp, tn):
    """Harmonic mean of precision and recall; 0 if both are 0."""
    p, r = precision(tp, fn, fp, tn), recall(tp, fn, fp, tn)
    return 2 * p * r / (p + r) if p + r else 0.0


def roc_sweep(y, p):
    """Threshold sweep over every distinct predicted probability (plus one above the max
    so that the curve starts at (0,0)). Predict positive when p >= t.
    Returns thresholds (descending), fpr, tpr, and the raw (tp, fn, fp, tn) arrays."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    ts = np.concatenate([[np.inf], np.unique(p)[::-1]])
    tp = np.array([((p >= t) & (y == 1)).sum() for t in ts])
    fp = np.array([((p >= t) & (y == 0)).sum() for t in ts])
    P, N = (y == 1).sum(), (y == 0).sum()
    return ts, fp / N, tp / P, tp, P - tp, fp, N - fp


def auc_trapezoid(fpr, tpr):
    """Area under the ROC polyline by the trapezoid rule (fpr ascending)."""
    o = np.lexsort((tpr, fpr))
    f, t = np.asarray(fpr)[o], np.asarray(tpr)[o]
    return float(np.sum((f[1:] - f[:-1]) * (t[1:] + t[:-1]) / 2))


def auc_pairs(y, p):
    """AUC as the probability a random positive is scored above a random negative
    (ties count 1/2): the Mann-Whitney U statistic / (P*N). Counts all P*N pairs."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pos, neg = p[y == 1], p[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def concordant(y, p):
    """(concordant pairs, total pairs) - ties not counted as concordant."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pos, neg = p[y == 1], p[y == 0]
    return int((pos[:, None] > neg[None, :]).sum()), len(pos) * len(neg)


def pr_sweep(y, p):
    """Precision-recall points over the same thresholds as roc_sweep (precision 1 at t=inf by
    convention is skipped: the first point is the highest real threshold)."""
    ts, fpr, tpr, tp, fn, fp, tn = roc_sweep(y, p)
    k = slice(1, None)
    prec = tp[k] / np.maximum(tp[k] + fp[k], 1)
    return ts[k], tpr[k], prec
