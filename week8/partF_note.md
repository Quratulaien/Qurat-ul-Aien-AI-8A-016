# Task F2 - breaking my own PCA

Baseline = Part D3: 24 measured columns, blanks median-filled, standardised: PC1 = 18.0%, k(80%) = 12, k(95%) = 19, elbow k = 4, PC1 top three = `glucose_mgdl`, `bmi`, `trig_mgdl` (signs are arbitrary). One decision varied at a time; everything is in `partF_variants.csv` and `partF_variants.png`, produced by `partF_break_pca.py`. "Overlap" = how much of the baseline's first-four-axis subspace the variant recovers (1 = identical); "PC1 cosine" = |cos| between the two PC1 loading vectors.

| Variant | PC1 % | k80 / k95 / elbow | PC1 top three | Overlap of first 4 axes | PC1 cosine |
|---|---|---|---|---|---|
| **baseline** | 17.96 | 12 / 19 / 4 | glucose, bmi, trig | 1.000 | 1.000 |
| a1 mean fill instead of median | 17.97 | 12 / 19 / 4 | same | 1.000 | 1.000 |
| a2 complete cases only (5,707 rows) | 18.53 | 12 / 19 / 4 | glucose, **hba1c**, bmi | 0.999 | 0.999 |
| a3 hba1c regression-filled on glucose | 18.77 | 12 / 19 / 4 | glucose, hba1c, bmi | 0.999 | 0.998 |
| a4 blanks = 0 (deliberately bad) | 16.20 | 13 / 20 / 4 | glucose, trig, hdl | 0.991 | 0.985 |
| **b1 not standardised, same 24 columns** | **37.71** | **4 / 7 / 2** | **ferritin, platelets, vitd** | **0.209** | **0.012** |
| **b2 not standardised, all 31 (the memo)** | **100.00** | **1 / 1 / 1** | **income_household_pkr +1.00** | 0.285 | 0.436 |
| c1 keep the 3 derived twins (27 cols) | 19.69 | 12 / 20 / **1** | glucose, **glucose_mmol**, bmi | 0.995 | 0.999 |
| d1 drop 5% most extreme rows on PC1 | 15.61 | 12 / 20 / 4 | glucose, bmi, trig (loadings larger) | 1.000 | 0.977 |
| d2 control: drop a random 5% | 17.88 | 12 / 19 / 4 | same | 1.000 | 1.000 |

**Which single decision moved the answer most: standardising (b).** Skipping it is the only change that destroys the axes (overlap 0.21 on the same 24 columns; PC1's loading vector is essentially orthogonal to the baseline's, cosine 0.01) and it does so by letting units decide: on 24 columns PC1 becomes "ferritin and platelets" (the two columns written in the biggest numbers once income and the analyser columns are gone); on the memo's 31 columns it becomes income alone, at 100%. Nothing else moved the first four axes by more than 1%: the imputation choice (a) shifts PC1's share by about 1 point (16.2-18.8%) and, with a fair fill, leaves k and the loadings alone (the one visible effect is that complete cases and regression-fill lift `hba1c_pct` into PC1's top three beside glucose, which is the real glucose-HbA1c correlation (0.91) no longer being diluted by 2,555 median values). A deliberately bad fill (zeros) still only moves overlap to 0.99, because with 24 standardised columns the structure is carried by the many strongly correlated blocks.

Smaller but real findings, which matter for how a PCA is *reported*:

* **The headline "k" is not as stable as the axes are.** Keeping the three derived twins left the axes almost unchanged (overlap 0.995) but sent the **elbow k from 4 to 1**: the elbow rule is a second difference, and a duplicated glucose column enlarged PC1 enough to move the largest bend. The 80% and 95% rules moved by at most 1. A twin also gets a loading of its own (glucose_mmol +0.38 next to glucose +0.38): the same measurement voting twice.
* **Dropping the 5% most extreme rows on PC1 changed the share and the weights but not the direction:** PC1 falls from 18.0% to 15.6% and the three top loadings grow (0.41 to 0.45 for glucose) because the removed rows were exactly the ones that stretched the axis; the cosine to the baseline PC1 is 0.977. A random 5% (control) moves nothing (17.88%), so the effect is about *which* rows, not about having fewer.
* **PC1's share is the least stable thing and the most quoted.** Across all the *standardised* variants it ranges 15.6-19.7%; across the unstandardised ones it ranges 38-100%.

## What this means for how a PCA result should be reported

1. State whether the columns were standardised, and give the variance of each column if they were not. An unstandardised result is a statement about units, not patients.
2. Report the share of variance with the imputation and the row set that produced it, and never quote a share to a decimal place: 18.0% and 18.8% are the same finding, and 17% vs 100% is a different kind of change.
3. Report the loading *pattern* (which columns, and which sign disagrees), not the sign or a single k; say which k rule was used and give the other. Derived twins should be removed before the fit, and the removal stated, because they change the rule-based k without changing the axes.
4. A robustness table like the one above is the right appendix: when only one row of it (here, standardisation) changes the story, the reader knows where to look.
