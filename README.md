# Early identification of students at risk of dropping out

Supervised machine-learning coursework (BSc Computer Science, Birmingham City University) by **MD Shadman Labib**.

**Question:** at the end of a student's **first semester**, can a model flag the students who will eventually
**drop out**, early enough for a university **student-support / retention team** to intervene?

| | |
|---|---|
| Task | Binary classification - `Dropout` (1) vs `Graduate` or still `Enrolled` (0) |
| Data | UCI *Predict Students' Dropout and Academic Success*, 4,424 students × 37 columns |
| Models | Dummy baseline, Logistic Regression, Random Forest, HistGradientBoosting |
| Protocol | Stratified 80/20 split; model selection and threshold tuning by repeated stratified 5×3 CV on the training set only; held-out test set for final evaluation, then post-hoc analysis |
| Primary metric | Average precision (PR-AUC); F2 for the operating threshold |
| Final model | Tuned HistGradientBoosting, threshold tuned for F2 (0.166) |
| Unseen test result | AP 0.814 (95 % CI 0.771–0.850), ROC-AUC 0.882, recall 0.930, precision 0.492 |

## Repository structure

```
student-dropout-ml/
├── data/
│   ├── README.md                       # provenance, licence and fingerprint of the raw file
│   ├── raw/data.csv                    # raw dataset (CC BY 4.0, redistributed with attribution)
│   └── processed/
│       ├── train_split.csv             # 3,539 students (80 %, stratified, seed 42)
│       └── test_split.csv              # 885 students (20 %) - held out: final evaluation, then post-hoc analysis
├── notebooks/
│   └── student_dropout_analysis.ipynb  # annotated walkthrough: every result, what it means, what it changed
├── outputs/
│   ├── figures/                        # every figure in the report (fig1…fig10 core, S1…S20 supplementary)
│   ├── tables/                         # every results table (T1, E1…E9, S*) as CSV
│   ├── model_comparison.csv            # all models: CV mean ± SD of every metric + test scores
│   ├── results.json                    # headline numbers quoted in the report
│   └── full_summary.json               # every experiment table, best settings and library versions
├── src/
│   ├── __init__.py
│   ├── config.py                       # seed, paths, constants, plot style, save helpers
│   ├── data_utils.py                   # download / load / quality checks / renaming / target / split
│   ├── features.py                     # feature engineering + leakage-safe pipelines (incl. SMOTE-NC)
│   ├── eda.py                          # exploratory analysis (training set only)
│   ├── modelling.py                    # evaluation protocol and experiments E1–E9 (+ supplementary)
│   └── run_all.py                      # runs everything end to end
├── tests/
│   └── test_pipeline.py                # fast checks: data fingerprint, split, grade-0 fix, no leakage
├── pyproject.toml
├── requirements.txt                    # exact library versions used for the reported results
└── README.md
```

### Where each experiment lives

| Experiment | What it tests | Code | Output |
|---|---|---|---|
| E1 | Default models, seen vs CV scores (over-fitting check) | `Study.e1_default_models` | `tables/E1_default_cv.csv` |
| E2 | Hyper-parameter search (grid / 40 random settings) | `Study.e2_tune` | `tables/E2_search_*.csv`, `figures/fig5_tuning.png` |
| E3 | Default vs tuned on identical folds + corrected t-tests | `Study.e3_compare` | `tables/E3_*.csv`, `figures/fig6_cv_comparison.png` |
| E4 | Class imbalance: none vs class weights vs SMOTE-NC | `Study.e4_imbalance` | `tables/E4_imbalance.csv` |
| E5 | Feature-timing ablation (RQ2) | `Study.e5_ablation` | `tables/E5_ablation.csv`, `figures/fig7_ablation.png` |
| E6 | Leave-cohort-out robustness | `Study.e6_cohorts` | `tables/E6_cohort_cv.csv` |
| E7 | Model selection + F2 threshold tuning | `Study.e7_threshold` | `tables/E7_threshold.csv` |
| E8 | One-time test evaluation with bootstrap CIs | `Study.e8_test` | `tables/E8_test_results.csv`, `figures/fig8_test_results.png` |
| E9 | Error analysis, subgroup recall, permutation importance (RQ3) | `Study.e9_errors` | `tables/E9_*.csv`, `figures/fig9…fig10` |

## How to run

### Option A - Google Colab (recommended, nothing to install)
1. Open <https://colab.research.google.com> → **File → Open notebook → GitHub**, paste
   `https://github.com/MdShadmanLabib/student-dropout-ml` and open `notebooks/student_dropout_analysis.ipynb`.
2. **Runtime → Run all.** The first cell clones this repository (so the `src/` package is available),
   and installs the two pinned libraries that determine the results (`scikit-learn==1.9.1`,
   `imbalanced-learn==0.14.2`) if the runtime has other versions.
3. Runtime is about 10–15 minutes on the free CPU runtime. Figures and tables are written to
   `student-dropout-ml/outputs/` (see the Colab file browser).

### Option B - local machine (Python ≥ 3.12)
```bash
git clone https://github.com/MdShadmanLabib/student-dropout-ml.git
cd student-dropout-ml
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest                      # fast checks (< 1 minute)
python -m src.run_all       # the whole investigation -> regenerates everything in outputs/
jupyter notebook notebooks/student_dropout_analysis.ipynb   # or the annotated walkthrough
```
All paths are resolved from the repository root, so the commands work from any folder inside it.

## Reproducibility
* **Random seed 42** everywhere (`train_test_split`, CV splitters, models, searches, SMOTE-NC, bootstrap) - set once in `src/config.py`.
* All preprocessing (imputation, scaling, encoding, rare-category grouping, SMOTE-NC) is fitted **inside
  scikit-learn / imbalanced-learn pipelines**, so it only ever learns from the training folds
  (checked by `tests/test_pipeline.py`).
* Model selection and threshold tuning used training data only. The held-out test set (20 %, 885 students,
  `data/processed/test_split.csv`) was first used for final evaluation (E8), then for post-hoc analysis
  (comparison of all tuned models, error analysis, permutation importance, calibration and bootstrap intervals)
  without changing the selected model or threshold.
* Verified: `python -m src.run_all` and the notebook both reproduce `outputs/results.json` exactly with the
  versions in `requirements.txt`, and also with Python 3.12 + numpy 2.0.2 + pandas 2.2.2 as long as
  scikit-learn 1.9.1 / imbalanced-learn 0.14.2 are used. With scikit-learn 1.6.1 the tree models differ by
  at most 0.004 AP and every conclusion is unchanged.

## Dataset and licence
Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021) *Predict Students' Dropout and
Academic Success* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5MC89>.
Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**, which permits academic use and
redistribution with attribution. See `data/README.md` for the file fingerprint.

## Code sources and credits
* Corrected repeated-CV t-test: adapted from the scikit-learn example *Statistical comparison of models using
  grid search* (functions `corrected_std` / `compute_corrected_ttest`), implementing Nadeau and Bengio (2003).
* Threshold tuning: `TunedThresholdClassifierCV`, following the scikit-learn user guide *Tuning the decision
  threshold for class prediction*.
* SMOTE-NC: `imbalanced-learn` (Lemaître, Nogueira and Aridas, 2017); method by Chawla *et al.* (2002).
* Everything else was written for this project. Full references are in the report.
