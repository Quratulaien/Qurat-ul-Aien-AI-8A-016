"""
reglib — Week 9's toolkit: the model you wrote yourself.

Built on Week 3's `vizlib` the same way `tslib` (W4), `geolib` (W5),
`dashlib` (W7) and `edalib` (W8) are, so anything drawn here inherits the
course palette and the export rules by construction.

**This file contains no solver and no metric.**  That is deliberate and it
is the whole point of the week.  There is no `fit()` here, no `r_squared()`,
no `roc_auc()`.  Every one of those is yours to write, and the marks are for
writing them.  What `reglib` gives you is the apparatus *around* a model:

* a **design matrix** builder that will happily hand you a singular X,
  because being handed one and not noticing is this week's first failure;
* **diagnostics** that describe a matrix or a fit without producing one --
  condition numbers, rank, dependent sets, residual panels, calibration;
* **plots** that take numbers *you* computed -- `roc_plot` wants your FPR
  and TPR arrays, it does not compute them;
* a **check harness**, so that every published checkpoint in `TASKS.md` can
  be confirmed by you before a marker ever sees it.

Four failures define the week, and none is about writing the algebra down
wrongly.  All four happen to code that runs and returns a confident number:

1.  **The matrix was singular and nothing told you.**  `np.linalg.inv()`
    does not raise on a rank-deficient `X'X`; it returns entries around
    1e+16 and the coefficients built from them are noise.  `lstsq`, `pinv`
    and a QR solve all survive the same matrix.  `condition_report()` is
    how you find out *before* you divide.

2.  **Gradient descent did not fail -- your units did.**  One column in
    rupees and one in BMI points puts a factor of 5e4 between two axes of
    the same bowl, and no single learning rate works on both.  The fix is
    one line and it is not a smaller learning rate.

3.  **The coefficient changed sign when you added a column.**  Not a bug.
    A simple regression slope answers a different question from a multiple
    regression slope, and on this file the two answers point opposite ways.
    Only one of them is about the patient.

4.  **The score was about the base rate.**  At a prevalence near 0.09,
    predicting "no" for everybody scores 0.907.  Accuracy cannot tell you
    whether a classifier works; it can barely tell you whether it is on.

    python3 reglib.py        # self-tests on made-up numbers
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import vizlib
from vizlib import PALETTE

# PALETTE["series"] is three Okabe-Ito colours; the fourth is kept separate
# so that a three-series figure never reaches for it by accident.  Every
# plot here cycles, so a five-run convergence plot still has distinct lines.
_CYCLE = list(PALETTE["series"]) + [PALETTE["series_4th"], PALETTE["muted"]]

__all__ = [
    # --- the design matrix -------------------------------------------
    "design_matrix",
    "condition_report",
    "dependent_sets",
    "standardise",
    # --- comparing the solvers you wrote ------------------------------
    "solver_table",
    "agreement_matrix",
    # --- watching a fit converge --------------------------------------
    "convergence_plot",
    "descent_path_plot",
    # --- linear diagnostics -------------------------------------------
    "residual_panel",
    "coef_table",
    "leverage_report",
    # --- classification diagnostics (you supply the numbers) ----------
    "confusion_plot",
    "roc_plot",
    "pr_plot",
    "calibration_plot",
    "threshold_plot",
    # --- the harness ---------------------------------------------------
    "check",
    "CheckSet",
    "has_sklearn",
]


# =====================================================================
# the design matrix
# =====================================================================
def design_matrix(df: pd.DataFrame,
                  numeric: list[str] | None = None,
                  categorical: list[str] | None = None,
                  intercept: bool = True,
                  drop_first: bool = False) -> tuple[np.ndarray, list[str]]:
    """Build X and its column names from a dataframe.

    `drop_first=False` is the default **on purpose**.  One-hot encoding a
    k-level factor into k columns and keeping an intercept makes X rank
    deficient -- the dummy variable trap -- and this function will build
    that matrix for you without a word of warning, exactly as pandas and
    every spreadsheet will.  Pass the result to `condition_report()`.

    Returns (X, names).  Rows with a blank in any used column are *kept*
    and will come through as NaN; dropping them is your decision to state.
    """
    numeric = list(numeric or [])
    categorical = list(categorical or [])
    cols, names = [], []

    if intercept:
        cols.append(np.ones(len(df)))
        names.append("intercept")

    for c in numeric:
        cols.append(pd.to_numeric(df[c], errors="coerce").to_numpy(float))
        names.append(c)

    for c in categorical:
        levels = sorted(df[c].dropna().unique())
        use = levels[1:] if drop_first else levels
        for lv in use:
            cols.append((df[c] == lv).to_numpy(float))
            names.append(f"{c}={lv}")

    return np.column_stack(cols), names


def condition_report(X: np.ndarray, names: list[str] | None = None,
                     verbose: bool = True) -> dict:
    """Is this matrix safe to invert?  Rank, condition number, and why not.

    The condition number of X is the ratio of its largest to its smallest
    singular value.  Read it as: **how many decimal digits you lose**.
    A cond of 1e+8 costs you eight of the roughly sixteen digits a float64
    carries; a cond above 1e+15 has spent all of them, and `inv(X.T @ X)`
    is then returning arithmetic noise with complete confidence.

    cond(X'X) is cond(X) *squared*, which is the single best argument
    against ever forming the normal equations when you could use QR.

    Returns a dict with n, p, rank, deficiency, cond_X, cond_XtX,
    digits_lost and `safe_to_invert`.
    """
    X = np.asarray(X, float)
    n, p = X.shape
    sv = np.linalg.svd(X, compute_uv=False)
    rank = int(np.linalg.matrix_rank(X))
    cond_X = float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf
    cond_XtX = cond_X ** 2 if np.isfinite(cond_X) else np.inf
    out = {
        "n": n, "p": p, "rank": rank, "deficiency": p - rank,
        "singular_values": sv,
        "cond_X": cond_X, "cond_XtX": cond_XtX,
        "digits_lost": float(np.log10(cond_X)) if np.isfinite(cond_X) else np.inf,
        "safe_to_invert": bool(rank == p and cond_X < 1e8),
    }
    if verbose:
        print(f"  shape         {n} x {p}")
        print(f"  rank          {rank}"
              + ("" if rank == p else f"   RANK DEFICIENT by {p - rank}"))
        print(f"  cond(X)       {cond_X:.4e}")
        print(f"  cond(X'X)     {cond_XtX:.4e}   (the square -- this is what "
              f"inv() sees)")
        print(f"  digits lost   {out['digits_lost']:.1f} of ~16")
        print(f"  safe to form (X'X)^-1 ?   "
              f"{'yes' if out['safe_to_invert'] else 'NO'}")
        if rank < p and names:
            for s in dependent_sets(X, names):
                print(f"  dependent:    {s}")
    return out


def dependent_sets(X: np.ndarray, names: list[str],
                   tol: float = 1e-9) -> list[str]:
    """Which columns are an exact linear combination of the others.

    Reads the right singular vectors belonging to (near-)zero singular
    values: each one is a recipe for a combination of columns that sums to
    zero.  A pairwise correlation check will not find these -- four dummy
    columns summing to an intercept are each only correlated about -0.33
    with the others.
    """
    X = np.asarray(X, float)
    _, sv, Vt = np.linalg.svd(X, full_matrices=False)
    cut = sv.max() * tol if sv.size else 0.0
    out = []
    for v in Vt[sv <= cut]:
        v = v / np.abs(v).max()
        terms = [f"{c:+.3f}*{n}" for c, n in zip(v, names) if abs(c) > 1e-6]
        out.append(" ".join(terms) + "  =  0")
    return out


def standardise(X: np.ndarray, skip_intercept: bool = True
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre and scale each column: returns (Xs, mu, sd).

    An intercept column has sd 0 and is left alone (mu 0, sd 1) so that it
    survives division.  Converting the coefficients you fit on `Xs` back to
    the original units is **not** in this file; it is three lines of algebra
    and Task B asks you for it.
    """
    X = np.asarray(X, float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    const = sd == 0
    if skip_intercept:
        mu = np.where(const, 0.0, mu)
    sd = np.where(const, 1.0, sd)
    return (X - mu) / sd, mu, sd


# =====================================================================
# comparing the solvers you wrote
# =====================================================================
def solver_table(solutions: dict[str, np.ndarray],
                 names: list[str] | None = None,
                 reference: str | None = None) -> pd.DataFrame:
    """Your solvers' coefficients side by side, plus the worst disagreement.

    `solutions` maps a solver name to its coefficient vector.  On a
    well-conditioned problem every column should agree to about 1e-10 and
    the point of the table is that it is boring.  On a singular one it is
    not boring at all, and which solvers stayed sane is the finding.
    """
    keys = list(solutions)
    ref = reference or keys[0]
    idx = names or [f"b{i}" for i in range(len(solutions[ref]))]
    tab = pd.DataFrame({k: np.asarray(v, float) for k, v in solutions.items()},
                       index=idx)
    tab["max_abs_dev"] = (tab[keys].sub(tab[ref], axis=0)
                          .abs().max(axis=1))
    return tab


def agreement_matrix(solutions: dict[str, np.ndarray]) -> pd.DataFrame:
    """Pairwise max |difference| between every pair of solvers."""
    keys = list(solutions)
    M = pd.DataFrame(np.zeros((len(keys), len(keys))), index=keys, columns=keys)
    for a in keys:
        for b in keys:
            M.loc[a, b] = float(np.max(np.abs(np.asarray(solutions[a], float)
                                              - np.asarray(solutions[b], float))))
    return M


# =====================================================================
# watching a fit converge
# =====================================================================
def convergence_plot(ax, histories: dict[str, list[float]],
                     logy: bool = True, target: float | None = None,
                     xlabel: str = "iteration", ylabel: str = "cost J"):
    """Loss against iteration for one or more runs, on a log y-axis.

    Log y is the default because on a linear axis every run looks like it
    converged after three steps.  `target` draws the known optimum, so
    "it converged" becomes "it converged *to the right answer*" -- which
    are different claims and only one of them is worth a mark.
    """
    cols = _CYCLE
    for i, (lab, h) in enumerate(histories.items()):
        h = np.asarray(h, float)
        ax.plot(np.arange(len(h)), h, lw=2.0,
                color=cols[i % len(cols)], label=lab, zorder=3)
    if target is not None:
        ax.axhline(target, ls="--", lw=1.4, color="#444444", zorder=2,
                   label=f"optimum J = {target:,.6g}")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel + ("  (log scale)" if logy else ""))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, alpha=0.25, zorder=0)
    return ax


def descent_path_plot(ax, path, cost_fn, b0_range, b1_range,
                      optimum=None, levels: int = 22):
    """The descent path over the cost surface, for a two-parameter fit.

    `path` is an iterable of (b0, b1); `cost_fn(b0, b1)` returns J.  Use it
    on a two-column problem to show *where* the walk went, not just that
    the loss fell -- a run that crawls along a valley floor and a run that
    zig-zags across it can have identical loss curves.
    """
    g0 = np.linspace(*b0_range, 140)
    g1 = np.linspace(*b1_range, 140)
    G0, G1 = np.meshgrid(g0, g1)
    Z = np.vectorize(cost_fn)(G0, G1)
    ax.contourf(G0, G1, Z, levels=levels, cmap="Blues_r", alpha=0.9, zorder=0)
    p = np.asarray(list(path), float)
    ax.plot(p[:, 0], p[:, 1], "-o", ms=3.4, lw=1.6,
            color=_CYCLE[1], zorder=3, label="descent path")
    ax.scatter([p[0, 0]], [p[0, 1]], s=70, marker="o", zorder=4,
               facecolor="white", edgecolor="#222222", lw=1.6, label="start")
    if optimum is not None:
        ax.scatter([optimum[0]], [optimum[1]], s=190, marker="*", zorder=5,
                   color=PALETTE["highlight"], edgecolor="#222222", lw=0.8,
                   label="exact solution")
    ax.legend(frameon=False, fontsize=9, loc="best")
    return ax


# =====================================================================
# linear diagnostics
# =====================================================================
def residual_panel(axes, y, yhat, labels: list[str] | None = None):
    """The four residual plots, drawn from your fitted values.

    Takes an array of four axes.  Draws, in order:
      (a) residuals against fitted  -- structure here means the model is
          wrong, however high R-squared is;
      (b) a normal QQ plot          -- for the inference, not the fit;
      (c) scale-location            -- a funnel here is heteroscedasticity,
          which breaks the standard errors and not the coefficients;
      (d) a residual histogram.

    Computes nothing you are asked to report.  R-squared, RMSE and MAE are
    yours to write.
    """
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    e = y - yhat
    c = _CYCLE
    ax = axes[0]
    ax.scatter(yhat, e, s=14, alpha=0.55, color=c[0], edgecolor="none")
    ax.axhline(0, color="#333333", lw=1.2)
    ax.set_xlabel("fitted  $\\hat{y}$")
    ax.set_ylabel("residual  $e = y - \\hat{y}$")
    ax.set_title("(a) residuals vs fitted", fontsize=10, loc="left")

    ax = axes[1]
    n = len(e)
    q_theory = np.sort(_norm_ppf((np.arange(1, n + 1) - 0.5) / n))
    s = e.std(ddof=1)
    ax.scatter(q_theory, np.sort((e - e.mean()) / (s if s else 1.0)),
               s=12, alpha=0.55, color=c[1], edgecolor="none")
    lim = [q_theory.min(), q_theory.max()]
    ax.plot(lim, lim, "--", color="#333333", lw=1.2)
    ax.set_xlabel("theoretical quantile")
    ax.set_ylabel("standardised residual")
    ax.set_title("(b) normal QQ", fontsize=10, loc="left")

    ax = axes[2]
    ax.scatter(yhat, np.sqrt(np.abs((e - e.mean()) / (s if s else 1.0))),
               s=14, alpha=0.55, color=c[2], edgecolor="none")
    ax.set_xlabel("fitted  $\\hat{y}$")
    ax.set_ylabel("$\\sqrt{|standardised\\ e|}$")
    ax.set_title("(c) scale-location", fontsize=10, loc="left")

    ax = axes[3]
    ax.hist(e, bins=34, color=c[3], edgecolor="white", lw=0.5)
    ax.axvline(0, color="#333333", lw=1.2)
    ax.set_xlabel("residual")
    ax.set_ylabel("count")
    ax.set_title("(d) residual distribution", fontsize=10, loc="left")
    return axes


def _norm_ppf(p):
    """Inverse normal CDF (Acklam), so the QQ plot needs no scipy."""
    p = np.asarray(p, float)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    out = np.zeros_like(p)
    lo, hi = p < plow, p > phigh
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(np.where(lo, p, plow)))
    out = np.where(lo, (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])
                   / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1), out)
    q = np.sqrt(-2 * np.log(np.where(hi, 1 - p, plow)))
    out = np.where(hi, -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])
                   / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1), out)
    q = np.where(mid, p, 0.5) - 0.5
    r = q * q
    out = np.where(mid, (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q
                   / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1), out)
    return out


def coef_table(names: list[str], beta, se=None, ddof: int | None = None
               ) -> pd.DataFrame:
    """Format a coefficient vector, with standard errors if you have them.

    Adds t = beta/se when `se` is supplied.  It does **not** add a p-value:
    a p-value needs a distribution and a claim about how the data arose, and
    this week's data arose from a generator you have not seen.
    """
    tab = pd.DataFrame({"coefficient": np.asarray(beta, float)}, index=names)
    if se is not None:
        tab["std_error"] = np.asarray(se, float)
        tab["t"] = tab["coefficient"] / tab["std_error"]
    return tab


def leverage_report(X: np.ndarray, y=None, yhat=None, top: int = 10
                    ) -> pd.DataFrame:
    """Hat-matrix leverage per row, and Cook's distance if you pass a fit.

    Leverage is about X alone -- how unusual a row's *predictors* are.  A
    high-leverage row with a small residual is harmless; one with a large
    residual moved your line on its own.  `2p/n` is the usual flag.
    """
    X = np.asarray(X, float)
    n, p = X.shape
    Q, _ = np.linalg.qr(X)
    h = np.einsum("ij,ij->i", Q, Q)
    out = pd.DataFrame({"row": np.arange(n), "leverage": h})
    out["flag_2p_over_n"] = h > 2 * p / n
    if y is not None and yhat is not None:
        e = np.asarray(y, float) - np.asarray(yhat, float)
        s2 = (e ** 2).sum() / (n - p)
        out["residual"] = e
        out["cooks_d"] = (e ** 2 / (p * s2)) * (h / (1 - h) ** 2)
        return out.sort_values("cooks_d", ascending=False).head(top)
    return out.sort_values("leverage", ascending=False).head(top)


# =====================================================================
# classification diagnostics -- you supply every number
# =====================================================================
def confusion_plot(ax, tp: int, fn: int, fp: int, tn: int,
                   pos: str = "diagnosed", neg: str = "clear"):
    """Draw a 2x2 confusion matrix you computed.

    Laid out with actual-positive on the top row, which is the textbook
    orientation and the *opposite* of `sklearn.metrics.confusion_matrix`.
    Label your axes; a confusion matrix with no stated orientation is a
    quiz, not a figure.
    """
    cells = [[tp, fn], [fp, tn]]
    tone = [["#D7F0E4", "#FBE3DA"], ["#FBE3DA", "#EDEFF2"]]
    for i in range(2):
        for j in range(2):
            ax.add_patch(__import__("matplotlib").patches.Rectangle(
                (j, 1 - i), 1, 1, facecolor=tone[i][j],
                edgecolor="#6C757D", lw=1.1))
            ax.text(j + 0.5, 1.72 - i, f"{cells[i][j]:,}",
                    ha="center", va="center", fontsize=17, fontweight="bold")
            ax.text(j + 0.5, 1.34 - i,
                    [["true positive", "false negative"],
                     ["false positive", "true negative"]][i][j],
                    ha="center", va="center", fontsize=8.5, color="#333333")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels([f"predicted {pos}", f"predicted {neg}"])
    ax.set_yticks([1.5, 0.5])
    ax.set_yticklabels([f"actually {pos}", f"actually {neg}"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return ax


def roc_plot(ax, fpr, tpr, auc: float | None = None, label: str = "model",
             points: bool = True):
    """Plot an ROC curve from **your** FPR and TPR arrays.

    This function does not compute a threshold sweep and does not compute
    AUC.  Both are Task E.  It draws the chance diagonal, because an ROC
    without it invites the reader to admire a curve that is on it.
    """
    fpr, tpr = np.asarray(fpr, float), np.asarray(tpr, float)
    o = np.argsort(fpr, kind="stable")
    ax.plot([0, 1], [0, 1], "--", color="#6C757D", lw=1.3,
            label="chance", zorder=2)
    lab = label + (f"   AUC = {auc:.4f}" if auc is not None else "")
    ax.plot(fpr[o], tpr[o], lw=2.2, color=PALETTE["series"][0],
            label=lab, zorder=3)
    if points:
        ax.scatter(fpr, tpr, s=18, color=PALETTE["series"][0], zorder=4)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("false positive rate  --  clear people wrongly flagged")
    ax.set_ylabel("true positive rate (recall)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.25)
    return ax


def pr_plot(ax, recall, precision, baseline: float | None = None,
            ap: float | None = None, label: str = "model"):
    """Precision-recall curve from your arrays, with the prevalence line.

    The PR baseline is the positive rate, not 0.5, and it moves with the
    data -- which is exactly why PR is the honest curve when positives are
    rare.  Pass `baseline` or the figure is unreadable.
    """
    lab = label + (f"   AP = {ap:.4f}" if ap is not None else "")
    ax.plot(np.asarray(recall, float), np.asarray(precision, float),
            lw=2.2, color=PALETTE["series"][2], label=lab, zorder=3)
    if baseline is not None:
        ax.axhline(baseline, ls="--", lw=1.3, color="#6C757D", zorder=2,
                   label=f"baseline = positive rate {baseline:.4f}")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.grid(True, alpha=0.25)
    return ax


def calibration_plot(ax, p, y, bins: int = 10):
    """Predicted probability against observed frequency, in equal-count bins.

    A model can rank perfectly (AUC 1.0) and still be badly calibrated, so
    that "p = 0.8" happens 30% of the time.  If you are going to report a
    probability to a clinician rather than a label, this is the figure that
    says whether the number means anything.  Returns the binned table.
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    xs = np.array([p[c].mean() for c in chunks if len(c)])
    ys = np.array([y[c].mean() for c in chunks if len(c)])
    ns = np.array([len(c) for c in chunks if len(c)])
    ax.plot([0, 1], [0, 1], "--", color="#6C757D", lw=1.3,
            label="perfect calibration")
    ax.plot(xs, ys, "-o", lw=2.0, ms=6, color=PALETTE["series"][1],
            label="observed")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.grid(True, alpha=0.25)
    return pd.DataFrame({"mean_p": xs, "observed": ys, "n": ns})


def threshold_plot(ax, thresholds, curves: dict[str, list[float]],
                   chosen: float | None = None):
    """Precision, recall, F1 and accuracy against the threshold.

    Pass whichever you computed.  `chosen` marks the threshold you are
    actually shipping, which must be a decision about costs and not the
    0.50 that came free with the library.
    """
    t = np.asarray(thresholds, float)
    cols = _CYCLE
    for i, (lab, v) in enumerate(curves.items()):
        ax.plot(t, np.asarray(v, float), lw=2.0,
                color=cols[i % len(cols)], label=lab)
    if chosen is not None:
        ax.axvline(chosen, ls="--", lw=1.5, color="#222222",
                   label=f"chosen t = {chosen:g}")
    ax.set_xlabel("threshold  t")
    ax.set_ylabel("metric")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.grid(True, alpha=0.25)
    return ax


# =====================================================================
# the harness
# =====================================================================
def check(label: str, got, expected, tol: float = 1e-6,
          verbose: bool = True) -> bool:
    """Compare one of your numbers against a published checkpoint.

    Every expected value in `TASKS.md` is reproducible from the committed
    data with the seed stated there, so a failure here is your error and
    you can find it without a marker.
    """
    g = np.asarray(got, float)
    e = np.asarray(expected, float)
    ok = g.shape == e.shape and bool(np.all(np.abs(g - e) <= tol))
    if verbose:
        mark = "PASS" if ok else "FAIL"
        gs = np.array2string(g, precision=6, suppress_small=True)
        es = np.array2string(e, precision=6, suppress_small=True)
        print(f"  [{mark}] {label:<46} got {gs}"
              + ("" if ok else f"   expected {es}"))
    return ok


class CheckSet:
    """Collect checks and report once.  Use it at the end of each part.

        cs = reglib.CheckSet("Task B")
        cs.check("beta via QR", beta_qr, [50, 8, 3])
        cs.report()                      # non-zero exit if anything failed
    """

    def __init__(self, title: str = "checks"):
        self.title = title
        self.results: list[tuple[str, bool]] = []
        print(f"\n{title}\n{'-' * len(title)}")

    def check(self, label, got, expected, tol: float = 1e-6) -> bool:
        ok = check(label, got, expected, tol)
        self.results.append((label, ok))
        return ok

    def report(self, strict: bool = False) -> bool:
        n = len(self.results)
        bad = [l for l, ok in self.results if not ok]
        print(f"  {n - len(bad)}/{n} passed"
              + ("" if not bad else f"   FAILED: {', '.join(bad)}"))
        if bad and strict:
            raise SystemExit(1)
        return not bad


def has_sklearn() -> bool:
    """Whether scikit-learn is importable.

    Nothing you hand in may be fitted by it.  It appears in exactly one
    place this week -- Task B5 and Task D4, where you check your own
    solver against it and report the agreement to the decimal place.
    """
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:
        return False


# =====================================================================
# self-test
# =====================================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(__doc__.strip().splitlines()[0])
    print("=" * 72)

    df = pd.DataFrame({
        "y": [40, 44, 45, 55, 56, 60],
        "x1": [-1, -1, 0, 0, 1, 1],
        "x2": [-1, 1, -1, 1, -1, 1],
        "grp": list("ABCDAB"),
    })

    print("\ndesign_matrix, drop_first=True  (safe)")
    X, nm = design_matrix(df, ["x1", "x2"], intercept=True)
    rep = condition_report(X, nm)
    assert rep["safe_to_invert"]

    print("\ndesign_matrix with ALL dummies + intercept  (the trap)")
    Xt, nmt = design_matrix(df, ["x1"], ["grp"], intercept=True, drop_first=False)
    rept = condition_report(Xt, nmt)
    assert rept["deficiency"] == 1

    print("\nsolver_table on three ways of solving the safe one")
    y = df["y"].to_numpy(float)
    sols = {
        "normal_eq": np.linalg.solve(X.T @ X, X.T @ y),
        "lstsq": np.linalg.lstsq(X, y, rcond=None)[0],
        "pinv": np.linalg.pinv(X) @ y,
    }
    tab = solver_table(sols, nm)
    print(tab.to_string(float_format=lambda v: f"{v:12.8f}"))
    assert tab["max_abs_dev"].max() < 1e-9
    assert np.allclose(sols["lstsq"], [50, 8, 3])

    print("\nagreement_matrix")
    print(agreement_matrix(sols).to_string(float_format=lambda v: f"{v:.2e}"))

    cs = CheckSet("self-test checks")
    cs.check("beta on ols_six", sols["lstsq"], [50.0, 8.0, 3.0])
    cs.check("rank of the trap matrix", rept["rank"], 5)
    cs.check("deficiency of the trap matrix", rept["deficiency"], 1)
    ok = cs.report()

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    yhat = X @ sols["lstsq"]
    residual_panel(axes.ravel(), y, yhat)
    fig.tight_layout()
    vizlib.save_fig(fig, "_reglib_selfcheck.png",
                    note="reglib self-test -- not a submission figure")
    plt.close(fig)

    print(f"\nscikit-learn importable: {has_sklearn()}  "
          f"(oracle only -- never the thing you submit)")
    print(f"\n{len(__all__)} public names.  "
          f"Solvers in this file: 0.  That is the assignment.")
    raise SystemExit(0 if ok else 1)
