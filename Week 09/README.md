# CDB601220 Week 9 - linear and logistic regression, written from scratch

1. Put this folder inside `week9/assignments/` (next to `reglib.py`, `vizlib.py`, `data/`), or set `W9_DIR` to that folder. `w9paths.py` finds the toolkit and data; the raw files are only read.
2. `pip install -r requirements.txt`. numpy does all the modelling; scikit-learn is imported in exactly two places, both comparisons only: B6 (`LinearRegression`) in `partB_linear.py` and D5 (`LogisticRegression`) in `partD_logistic.py`, plus `roc_auc_score` as the E2 oracle in `partE_honest.py`. `mylib.py` has no sklearn/scipy/statsmodels import.
3. `python test_mylib.py` - every published checkpoint (A 8, B 21, C 16, D 10, E 6); all pass.
4. Run in order, each writes its own files here: `partA_design.py`, `partB_linear.py`, `partC_evaluate.py`, `partD_logistic.py`, `partE_honest.py`, then the bonus `partF_bootstrap.py` (option F5). Each script's printed output is saved as `partX_run.txt`.
5. Read the written answers in `partA_rules.md`, `partB_byhand.md`, `partC_note.md`, `partD_byhand.md`, `partE_note.md`, `partF_note.md`.
6. Split everywhere: `default_rng(9).permutation(n)`, first 70 % train (979/421 on `clinic_costs`, 1,680/720 on `screening_outcomes`); every mean, sd and threshold is learned on train only.
7. Where my numbers differ from the brief, the cause is stated next to them: iteration counts depend on the stopping rule (B4: 591 vs 617; D2: 1,084 vs 1,055; D3: 8 vs 9); the three noisy B3 rows on the singular matrix depend on the LAPACK build; sklearn's `LinearRegression` default `tol` truncates a singular value on Matrix 1 (B6); the raw eta = 0.1 logistic run oscillates and ends at a path-dependent loss; pure Newton on the separable four points stops being computable at iteration 39 (D1).
8. Data is synthetic (CDB601220); coefficients are associations, never effects; no p-values (the generator is unseen).
