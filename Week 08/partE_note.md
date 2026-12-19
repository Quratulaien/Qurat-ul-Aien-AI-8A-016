# Part E - reduce, select, and report an honest number

All numbers are printed by `partE_reduce.py` (`partE_run.txt`). Every model is 5-fold stratified CV, `random_state=0`, with the median imputer and scaler **inside** the pipeline. Rows: 9,000 cleaned patients; 24 core clinical columns (31 numeric minus 3 derived minus 4 nuisance).

## E1 - the column that must not be there

`meds_dispensed` (kind = **after** in the dictionary) alone scores **0.9686** accuracy against a majority-class baseline of **0.7410**. The 24 lab/clinical columns score 0.8706 (AUC 0.9260); adding the one 0/1 column lifts that to **0.9753 / AUC 0.9938**. r(diagnosis, meds_dispensed) = +0.920; the two disagree on only 283 of 9,000 rows. A single 0/1 column beating the whole lab panel is the signature of something recorded *after* the outcome: the pharmacy dispensed because the clinician had already recorded a positive screen. **A screening model exists to say who to test or review before that decision; with `meds_dispensed` in it, it only restates the decision** and the Ministry already knew who got medicine. That is why an AUC of 0.994 makes it the most dangerous column in the file, not the best: it would make every model look excellent in validation and be useless (the column does not exist at the time of the prediction) or actively harmful (people would believe the 0.99). It is removed from every model and every PCA. Rule: any column whose value is caused by the label, or timestamped after it, goes.

## E2 - selection against extraction

| Model (24 core columns) | Accuracy | AUC |
|---|---|---|
| All 24 columns | 0.8706 | 0.9260 |
| `SelectKBest(f_classif, k=10)` | 0.8707 | 0.9264 |
| LDA, 1 component | 0.8702 | 0.9242 |
| PCA k = 2 | 0.8364 | 0.8856 |
| PCA k = 4 (elbow) | 0.8542 | 0.9054 |
| PCA k = 6 | 0.8620 | 0.9179 |
| PCA k = 10 | 0.8656 | 0.9184 |
| PCA k = 19 (95% rule) | 0.8683 | 0.9226 |
| PCA k = 24 | 0.8706 | 0.9260 |

Other checks: `VarianceThreshold(0.01)` on **standardised** data drops **0** columns (every variance is 1); on **raw** data (with `consent_flag` included) it drops only `consent_flag` (variance 0.000666). It is a unit trap, so I used `edalib.constant_columns()` (scale-free: `consent_flag` top-value share 99.93%). The |r| > 0.95 filter finds `glucose_mgdl`/`glucose_mmol` and `chol_total_mgdl`/`ldl_calc_mgdl`. `SelectKBest(k=10)` on all 31 columns keeps **both** glucose columns (it scores each column alone, and identical columns score identically): a filter cannot see redundancy.

**Recommendation for the Ministry:** use **ten real columns picked by `SelectKBest` (on the full 24 columns: age, BMI, both blood pressures, glucose, HbA1c, HDL, triglycerides, ALT and CRP) inside a pipeline, or equivalently the 24-column model**, and report the number honestly as about **0.87 accuracy / 0.93 AUC against a 0.74 baseline**. Reasons, from the table: (i) the 95% rule (k = 19, 0.8683) is *worse* than ten real columns while throwing away interpretability for nineteen unnamed axes, so it is not a free reduction; (ii) the elbow (k = 4) gets 98% of the full accuracy (0.854 vs 0.871) from four numbers that Part D named (metabolic, blood count, kidney-liver, blood pressure) which is attractive if the Ministry wants a compact summary; (iii) LDA reaches 0.8702 in one component (two classes can only give one), because it asks where the classes separate, not where the data is widest; but a discriminant is a weighted mix of 24 columns, which a clinician cannot act on. **Selection won here, and that is not general.** Extraction would win if the columns were many (hundreds), noisy and strongly collinear (so no handful of them is clean), if the signal lived in directions that no single column carries (e.g. a few correlated sensor channels), or if interpretability of individual columns did not matter. Here there are 24 interpretable columns, the structure is nearly linear and the signal sits in a few columns (glucose, BMI, triglycerides, HDL: |r| with the label up to 0.60).

**Variance is not importance.** Standardised, every column has an equal 1/24 share of the variance, yet association with the label runs from 0.001 to 0.599 (`glucose_mgdl`, `bmi`, `trig_mgdl`, `hdl_mgdl`). PCA's PC2 (blood count / nutrition, 14% of variance) is mostly irrelevant to the label; PCA ranked by spread, the model needed association.

**t-SNE (numbers only; no t-SNE figure is submitted).** `distance_fidelity` on 1,500 patients: PCA 2-D **+0.71**; t-SNE perplexity 5 / 30 / 50: **+0.49 / +0.53 / +0.58**; two t-SNE seeds against each other **+0.80**; t-SNE of 1,200 x 24 pure Gaussian noise **+0.26**, and it still draws tidy blobs, so "the picture shows groups" is not evidence of groups. If a t-SNE plot were included it would need: not a map of distances, cluster size means nothing, the axes mean nothing, results depend on perplexity/seed.

**Duplicates, measured.** The brief says prevalence moves 0.06 pp and the duplicates do not matter *there*. For a memorising model they leak across folds: 1-NN accuracy rises from 0.7964 to 0.8037 when 300 re-submitted rows are left in. That effect is small here (under one point), but it is in the direction of a flattering number and it grows with model capacity.

## E3 - the memo's fourth claim: 66% was the selection measuring itself

Specified configuration: pilot cohort, 200 rows, arms 105 / 95 (chance **0.5250**), 31 columns -> 496 pairwise products, `SelectKBest(k=10)`, logistic regression, 5-fold x 10 seeds.

| | Mean accuracy |
|---|---|
| **Honest** (everything in the pipeline) | **0.5285** (sd 0.0359) |
| **Leaked** (scaled and selected on all 200 rows first) | **0.6595** (sd 0.0189) |
| **Gap** | **+0.131** |
| No interaction expansion, k = 8: honest / leaked / gap | 0.4855 / 0.5565 / +0.071 |
| Same configuration on all 9,000 rows (3 seeds): honest / leaked / gap | 0.4972 / 0.5165 / +0.019 |

(The published figures are 0.5275 / 0.6610 / +0.1335; mine differ by 0.001-0.004 because the cleaning rules differ slightly, e.g. keep-latest and a re-derived age band.) The honest number, **0.5285 against chance 0.5250**, is chance: `questionnaire_arm` is randomised, r(diagnosis, arm) = -0.0008.

1. **Where the 13 points came from.** Nothing in those patients predicts the arm. `SelectKBest` was shown all 200 labels and scored 496 noise columns by how well each one separates the two arms *in those 200 rows*; with 496 columns, chance alone makes the best ten look separating (the maximum of 496 noise F-statistics is far above a typical one). The model was then cross-validated on those ten, so each test fold was part of the data that chose them: the answer key had already been read. Picking the best 10 of 496 noise columns guarantees an above-chance number on the rows it picked them from, and zero on any new patient.
2. **Why the gap shrinks as the data grows.** With n = 9,000 rows the sampling noise in each column's association with the label falls like 1/sqrt(n), so the best of 496 noise columns looks much less special; the gap falls to +0.019, about **a seventh** of +0.131 here (the brief says roughly a fifth) and still does not reach zero. The uncomfortable part: leakage is largest exactly when the sample is smallest, which is exactly when you most want to believe your number: a pilot of 200 patients, a rare disease, a small study.
3. **What it would take to catch this by reading the code.** The leaked version is three lines shorter and reads *better*. In a colleague's script I would look for any `fit` or `fit_transform` (scaler, imputer, `SelectKBest`, PCA, target encoding) that is called on the full `X` **before** a `train_test_split` or `cross_val_score`, and for `y` appearing anywhere upstream of the split. The structural habit that makes it impossible rather than unlikely: **put every learned step inside one `sklearn.pipeline.Pipeline` and pass only the pipeline to `cross_val_score`** - so nothing can be fitted on a test fold, because the fold boundary is applied before any step runs.

## My own Tasks A-D, and what would move inside a pipeline

Every fill, scale, drop, selection and PCA fit in Tasks A-D was fitted on all 9,000 rows. That is a different problem from E3 depending on what it is for.

* **Fine as they are (descriptive, never scored on a held-out label):** the Task A cleaning rules (operator codes, spellings, dates, de-duplication by keep-latest, joins: all deterministic rules written before looking at any label); the Task B statistics table, mechanism test and the *comparison* of imputation strategies (a description of this cohort); the Task C figures (they describe, they do not claim to generalise); the Task D PCA (a description of the structure of this file, and the 24 columns were chosen on the data dictionary and variance/units, not on the label). Using `diagnosis` in a loading plot's *colour* is after the fact.
* **Would have to move inside a pipeline if the Ministry asked me to predict `diagnosis` tomorrow:** the median fill of the blanks (the median is learned), the regression imputation of `hba1c_pct` (its slope is learned, and it uses the glucose column), the standardisation, `SelectKBest` and PCA's axes (this is what Part E did). Cross-validation then re-learns each one per fold. The few Part A choices that were made *by looking at the label*: none. I did not use `diagnosis` to decide any drop or correction (the age-band check used egfr, the keep-latest rule used dates), which is why the code removal, bmi limits and band correction can stay outside the pipeline.
* **Also worth saying:** the duplicates must be removed (or grouped by `patient_id` in `GroupKFold`) *before* cross-validation, not inside it - the group structure is a property of the data, not something learned.
