"""Run the whole investigation end to end and regenerate every file in outputs/.

Usage (from the repository root):
    python -m src.run_all

Runtime: about 8-15 minutes on a 2-core machine such as the free Google Colab runtime (the hyper-parameter searches and
the 5x3 repeated cross-validation of every experiment dominate).
"""
from __future__ import annotations

import time
from importlib.metadata import version

from . import config
from .data_utils import prepare_data, quality_evidence
from .eda import run_core_eda, run_extended_eda
from .modelling import Study, design_figures


def check_versions() -> None:
    """Warn (do not fail) if the two result-critical libraries differ from the pinned versions."""
    for pkg, wanted in config.PINNED.items():
        got = version(pkg)
        flag = "OK" if got == wanted else f"WARNING - results were produced with {wanted}"
        print(f"{pkg:18s} {got:8s} {flag}")


def main() -> dict:
    t0 = time.time()
    config.ensure_dirs()
    check_versions()

    print("\n[1/4] Data: load, quality checks, stratified split")
    df, train_df, test_df, _ = prepare_data()
    quality_evidence(df)

    print("\n[2/4] Exploratory data analysis (training set only)")
    run_core_eda(train_df)
    run_extended_eda(train_df)
    design_figures()

    print("\n[3/4] Experiments E1-E9")
    study = Study(train_df, test_df)
    study.e1_default_models()
    study.e2_tune()
    study.e3_compare()
    study.e4_imbalance()
    study.e5_ablation()
    study.e6_cohorts()
    study.e7_threshold()
    study.e8_test()          # first use of the test set: final evaluation (later steps are post-hoc only)
    study.e9_errors()

    print("\n[4/4] Supplementary analyses and summaries")
    study.metric_comparison()
    study.threshold_tradeoff()
    study.seen_evidence()
    study.imbalance_cohort_chart()
    study.learning_curves()
    study.posthoc_all_models()
    study.roc_calibration()
    study.coefficients_and_subgroups()
    study.fold_scores_and_flags()
    study.cv_pr_curves()
    study.bootstrap_distributions()
    study.missed_dropouts()
    summary = study.write_summaries(len(df))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs written to {config.OUTPUT_DIR}")
    return summary


if __name__ == "__main__":
    main()
