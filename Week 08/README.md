# Week 8 submission - the wide file (CDB601220)

Place this folder inside `week8/assignments/` (it finds `edalib.py` and `data/` in the parent), or set `W8_DIR` to that folder. Raw data is only read, never modified or copied.

1. `pip install -r requirements.txt`  (Python 3.9+; scikit-learn is needed for Part E only)
2. `python3 partA_process.py > partA_audit.txt` - audit, cleaning, writes `clean/` and `partA_decisions.md`
3. `python3 partB_stats.py` - `partB_stats.csv`, `partB_imputation.md`
4. `python3 partC_figures.py` - `partC_1.png` .. `partC_4.png` (300 dpi)
5. `python3 partD_pca.py` - `partD_scree.png`, `partD_scores.png`, `partD_loadings.md`; the hand derivation is `partD_pca_byhand.md`
6. `python3 partE_reduce.py` - prints every number quoted in `partE_note.md`, writes `partE_scores.csv` (about 30 s)

Random seed: 20260 (`w8paths.SEED`) for every sample, t-SNE and PCA; CV folds use `random_state=0`; E3 averages seeds 0-9. All figures carry a source note. No CSV is hand-edited. Task F (bonus) not attempted.
