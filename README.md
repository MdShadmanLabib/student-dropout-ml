# Early identification of students at risk of dropping out

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB)
![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E)
![pytest: 23 passed](https://img.shields.io/badge/pytest-23%20passed-2EA043)
![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-1F6FEB)

Supervised machine-learning coursework (CMP6202, BSc Computer Science, Birmingham City University) by **MD Shadman Labib**.

**Question:** at the end of a student's **first semester**, can a model flag the students who will eventually
**drop out**, early enough for a university **student-support / retention team** to intervene?

**On this page:** [Headline results](#headline-results) · [Running it](#running-it) ·
[Repository structure](#repository-structure) · [Finding each part of the report](#finding-each-part-of-the-report) ·
[How leakage is prevented](#how-leakage-is-prevented) · [Reproducibility](#reproducibility) ·
[Dataset and licence](#dataset-and-licence)

## Headline results

| | |
|---|---|
| Task | Binary classification - `Dropout` (1) vs `Graduate` or still `Enrolled` (0) |
| Data | UCI *Predict Students' Dropout and Academic Success*, 4,424 students × 37 columns, 32.1 % dropouts |
| Models | Dummy baseline, Logistic Regression, Random Forest, HistGradientBoosting |
| Protocol | Stratified 80/20 split; model selection and threshold tuning by repeated stratified 5×3 CV on the training set only; held-out test set for final evaluation, then post-hoc analysis |
| Primary metric | Average precision (AP, PR-AUC); F2 for the operating threshold |
| Final model | Tuned HistGradientBoosting, threshold tuned for F2 (0.166), frozen in `outputs/final_model_settings.json` before testing |
| Cross-validated AP | 0.829 ± 0.021 (no-skill 0.321); the three tuned algorithms are statistically indistinguishable |
| Unseen test result | AP 0.814 (95 % CI 0.771–0.850), ROC-AUC 0.882, recall 0.930, precision 0.492, F2 0.789 |
| What drives it | Semester-1 units passed (shuffling it costs 0.37 AP); enrolment data alone reach only AP 0.626 |

<table>
<tr>
<td width="55%"><img src="outputs/figures/fig8_test_results.png" alt="Test-set confusion matrix of the final model and precision-recall curves of the three tuned models"><br>
<sub><b>Final model on the 885 test students:</b> confusion matrix and precision-recall curves (report Figure 14)</sub></td>
<td width="45%"><img src="outputs/figures/fig7_ablation.png" alt="Cross-validated AP for five feature sets: enrolment only, plus semester 1, without grade fix, plus fees, plus semester 2"><br>
<sub><b>What information the model may use:</b> feature-timing ablation, E5 (report Figure 13)</sub></td>
</tr>
</table>

## Running it

### Option A - Google Colab (recommended, nothing to install)
1. Open <https://colab.research.google.com> → **File → Open notebook → GitHub**, paste
   `https://github.com/MdShadmanLabib/student-dropout-ml` and open `notebooks/student_dropout_analysis.ipynb`.
2. **Runtime → Run all.** The first cell clones this repository (so the `src/` package is available) and installs
   the two pinned libraries that determine the results (`scikit-learn==1.9.1`, `imbalanced-learn==0.14.2`) if the
   runtime has other versions.
3. Figures and tables are written to `student-dropout-ml/outputs/` (see the Colab file browser).

### Option B - local machine (Python 3.12 or newer)
```bash
git clone https://github.com/MdShadmanLabib/student-dropout-ml.git
cd student-dropout-ml
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                    # runtime libraries + pytest + jupyter
```
NumPy 2.5.3 and SciPy 1.18.1 in `requirements.txt` need Python ≥ 3.12; on Python 3.11 the install stops at
dependency resolution. `requirements.txt` alone is enough to run the pipeline.

| Command | What it does | Time (2 CPU cores) |
|---|---|---|
| `pytest` | 23 fast checks of the data, the pipelines and the test-set lock | under 10 s |
| `python -m src.run_all` | The whole investigation; regenerates everything in `outputs/` and writes `outputs/logs/pipeline_run.log` | about 8 min |
| `python scripts/verify_results.py` | Rebuilds the key numbers from scratch and compares them with the saved results | about 10 s |
| `jupyter notebook notebooks/student_dropout_analysis.ipynb` | The annotated walkthrough (same code, section by section) | about the same as `run_all` |

All paths are resolved from the repository root, so the commands work from any folder inside it.
Saved output of the last runs: `outputs/logs/pytest_output.txt`, `outputs/logs/pipeline_run.log`
(every stage with its run time) and `outputs/logs/verify_results_output.txt`.

## Repository structure

```
student-dropout-ml/
├── data/
│   ├── README.md                       # provenance, licence and fingerprint of the raw file
│   ├── raw/data.csv                    # raw dataset (CC BY 4.0, redistributed with attribution)
│   └── processed/
│       ├── train_split.csv             # 3,539 students (80 %, stratified, seed 42)
│       └── test_split.csv              # 885 students (20 %) - held out: final evaluation, then post-hoc analysis
├── docs/
│   ├── data_dictionary.md              # all 37 columns: meaning, when known, used by the main model or not
│   ├── model_card.md                   # one-page card for the student-support team (report Appendix I)
│   └── certificates/                   # the five course certificates (report §6.2) and where each was applied
├── notebooks/
│   └── student_dropout_analysis.ipynb  # annotated walkthrough: every result, what it means, what it changed
├── outputs/
│   ├── figures/                        # every figure in the report (fig1…fig10 core, S1…S20 supplementary)
│   ├── tables/                         # every results table (T1, E1…E9, S*) as CSV
│   ├── logs/                           # pipeline run log, test-set access log, pytest and verification output
│   ├── final_model_settings.json       # model, settings and threshold frozen at the end of E7 (+ .sha256)
│   ├── model_comparison.csv            # all models: CV mean ± SD of every metric + test scores
│   ├── results.json                    # headline numbers quoted in the report
│   └── full_summary.json               # every experiment table, best settings and library versions
├── scripts/
│   └── verify_results.py               # independent re-computation of the key results
├── src/
│   ├── __init__.py
│   ├── config.py                       # seed, paths, constants, plot style, save helpers
│   ├── data_utils.py                   # download / load / quality checks / renaming / target / split
│   ├── features.py                     # feature engineering + leakage-safe pipelines (incl. SMOTE-NC)
│   ├── eda.py                          # exploratory analysis (training set only)
│   ├── modelling.py                    # evaluation protocol, test-set lock and experiments E1–E9 (+ supplementary)
│   └── run_all.py                      # runs everything end to end and logs each stage
├── tests/
│   ├── test_pipeline.py                # data fingerprint, split, grade-0 fix, feature timing, pipelines
│   └── test_evaluation_and_safeguards.py  # metrics, t-test, bootstrap, SMOTE-NC, reproducibility, test-set lock
├── pyproject.toml
├── requirements.txt                    # pinned libraries used for the reported results
├── requirements-dev.txt                # + pytest and jupyter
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
| E7 | Model selection + F2 threshold tuning; settings frozen | `Study.e7_threshold`, `Study.freeze_final_settings` | `tables/E7_threshold.csv`, `final_model_settings.json` |
| E8 | Final test evaluation with bootstrap CIs (first use of the test set) | `Study.e8_test`, `Study.open_test_set` | `tables/E8_test_results.csv`, `figures/fig8_test_results.png` |
| E9 | Error analysis, subgroup recall, permutation importance (RQ3, post-hoc) | `Study.e9_errors` | `tables/E9_*.csv`, `figures/fig9…fig10` |

## Finding each part of the report

The report is submitted separately; this table shows where the code and evidence behind each section are.
`[NB §n]` in the report's captions refers to section *n* of the notebook.

| Report section | Code | Evidence in this repository |
|---|---|---|
| 1.1–1.3 Audience, dataset, task | `src/data_utils.py` (`load_raw_data`, `add_target`) | `docs/data_dictionary.md`, `data/README.md`, notebook §1, §3 |
| 2.1 Questions and hypotheses | `src/eda.py` (`run_core_eda`) | `tables/eda_statistics.csv`, notebook §4 |
| 2.2 Splitting the dataset | `src/data_utils.py` (`split_data`) | `data/processed/`, `tables/split_summary.csv` |
| 2.3–2.4 EDA and conclusions | `src/eda.py`, `src/data_utils.py` (`profile_quality`) | `figures/fig1…fig4`, `figures/S7…S10`, `tables/T1_quality_checks.csv` |
| 3.1 Algorithms | `src/features.py` (`MODEL_FACTORY`) | notebook §5, `tables/E1_default_cv.csv` |
| 3.2 Evaluation techniques | `src/modelling.py` (`SCORING`, `CV`, `corrected_resampled_ttest`) | `figures/S2_equations.png`, notebook §6 |
| 3.3 Pre-processing, tuning and CV | `src/features.py`, `Study.e2_tune` | `tables/E2_search_*.csv`, `tables/E2_best_params.json` |
| 3.4 Limitations and options | `Study.e6_cohorts`, `Study.learning_curves` | `tables/E6_cohort_cv.csv`, `tables/S12_learning_curves.csv` |
| 4.1–4.2 Modelling and "seen" data | `Study.e1_default_models`, `Study.e7_threshold` | `tables/seen_final_model.csv`, `figures/S6_seen_cv_test.png` |
| 5 Evaluation and improvements | `Study.e3_compare` … `Study.e8_test` | `model_comparison.csv`, `tables/E3…E8_*.csv`, `logs/test_set_access.log` |
| 6.1 Summary of results (RQ1–RQ3) | `Study.e9_errors`, `Study.write_summaries` | `results.json`, `full_summary.json` |
| 6.2 Reflection and certificates | `rename_columns`, `smote_pipeline`, notebook set-up cell | `docs/certificates/` |
| 7 GitHub link | - | this repository |
| Appendices A–K | as above | Appendix H of the report maps every table and figure to its file |

## How leakage is prevented

| Safeguard | Where in the code | Evidence |
|---|---|---|
| The split comes first; all EDA uses the training set only | `split_data`, `run_core_eda(train_df)` | `tables/split_summary.csv`; test `test_split_is_stratified_reproducible_and_disjoint` |
| Imputation, scaling, encoding and rare-category grouping are fitted inside the pipeline, on training folds only | `src/features.py` (`make_pipeline`) | test `test_preprocessing_is_fitted_on_training_data_only` |
| SMOTE-NC sits inside an `imblearn` pipeline, so synthetic students never reach a validation fold | `smote_pipeline` | test `test_smote_creates_synthetic_students_only_when_fitting` |
| Only information known at the end of semester 1 enters the main model; semester-2 and fee columns are tested separately | `FEATURE_SETS` in `src/features.py`, E5 | `tables/E5_ablation.csv`; tests `test_main_feature_set_excludes_leaky_columns`, `test_enrolment_feature_set_contains_no_later_information` |
| The decision threshold is tuned by inner CV on training data only | `Study.e7_threshold` (`TunedThresholdClassifierCV`) | `tables/E7_threshold.csv` |
| The final model, settings and threshold are written and fingerprinted (SHA-256) **before** the test set can be opened; every later use is logged | `Study.freeze_final_settings`, `Study.open_test_set`, `Study.log_test_use` | `final_model_settings.json` + `.sha256`, `logs/test_set_access.log`; three lock tests |
| Robustness to a new intake: whole cohorts held out | `Study.e6_cohorts` | `tables/E6_cohort_cv.csv` (AP 0.822 ± 0.034) |

The lock is a safeguard in the code, not a physical barrier: it makes an accidental early look at the test set fail
loudly and leaves a timestamped record of every deliberate use.

## Reproducibility
* **Random seed 42** everywhere (`train_test_split`, CV splitters, models, searches, SMOTE-NC, bootstrap) - set once in `src/config.py`.
* Model selection and threshold tuning used training data only. The held-out test set (20 %, 885 students,
  `data/processed/test_split.csv`) was first used for final evaluation (E8), then for post-hoc analysis
  (comparison of all tuned models, error analysis, permutation importance, calibration and bootstrap intervals)
  without changing the selected model or threshold.
* `scripts/verify_results.py` re-derives the data fingerprint, the split, one cross-validation result and every
  test metric without reading the saved tables, and compares them with `outputs/results.json`.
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
