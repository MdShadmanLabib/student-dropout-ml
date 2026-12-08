"""Run the whole investigation end to end and regenerate every file in outputs/.

Usage (from the repository root):
    python -m src.run_all

Runtime: about 8-15 minutes on a 2-core machine such as the free Google Colab runtime.
Everything printed is also written to outputs/logs/pipeline_run.log, with the time taken by each stage.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

from . import config
from .data_utils import prepare_data, quality_evidence
from .eda import run_core_eda, run_extended_eda
from .modelling import Study, design_figures


class _Tee:
    """Send everything printed to the console and to the run log at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def check_versions() -> None:
    """Warn (do not fail) if the two result-critical libraries differ from the pinned versions."""
    print(f"Python {sys.version.split()[0]}")
    for pkg, wanted in config.PINNED.items():
        got = version(pkg)
        flag = "OK" if got == wanted else f"WARNING - results were produced with {wanted}"
        print(f"{pkg:18s} {got:8s} {flag}")


def stage(label: str, func, *args):
    """Run one stage, printing its name and how long it took."""
    print(f"\n=== {label} ===")
    t0 = time.time()
    out = func(*args)
    print(f"--- {label}: done in {time.time() - t0:.1f} s")
    return out


def main() -> dict:
    t0 = time.time()
    config.ensure_dirs()
    log = open(config.LOG_DIR / "pipeline_run.log", "w")
    console = sys.stdout
    sys.stdout = _Tee(console, log)
    try:
        print(f"Pipeline run started {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC")
        check_versions()

        df, train_df, test_df, _ = stage("Data: load, quality checks, stratified split", prepare_data)
        stage("Data-quality evidence", quality_evidence, df)
        stage("EDA: Figures 1-4 and statistics (training set only)", run_core_eda, train_df)
        stage("EDA: extended figures (training set only)", run_extended_eda, train_df)
        stage("Design figures", design_figures)

        study = Study(train_df, test_df)
        stage("E1 default models", study.e1_default_models)
        stage("E2 hyper-parameter search", study.e2_tune)
        stage("E3 default vs tuned + significance tests", study.e3_compare)
        stage("E4 class-imbalance strategies", study.e4_imbalance)
        stage("E5 feature-timing ablation", study.e5_ablation)
        stage("E6 leave-cohort-out CV", study.e6_cohorts)
        stage("E7 model selection + F2 threshold (settings frozen)", study.e7_threshold)
        print(f"Frozen settings: {config.SETTINGS_FILE.name}, SHA-256 {study.settings_hash}")
        stage("E8 final evaluation on the test set (first use)", study.e8_test)
        stage("E9 error analysis and permutation importance (post-hoc)", study.e9_errors)

        for label, func in [("S3 metric comparison", study.metric_comparison),
                            ("S4 threshold trade-off", study.threshold_tradeoff),
                            ("S5-S6 seen vs CV vs test", study.seen_evidence),
                            ("S11 imbalance and cohort chart", study.imbalance_cohort_chart),
                            ("S12 learning curves", study.learning_curves),
                            ("S13 all models at own threshold (post-hoc)", study.posthoc_all_models),
                            ("S14 ROC and calibration (post-hoc)", study.roc_calibration),
                            ("S15 coefficients and subgroup recall", study.coefficients_and_subgroups),
                            ("S16-S17 fold scores and flags", study.fold_scores_and_flags),
                            ("S19 out-of-fold PR curves", study.cv_pr_curves),
                            ("S20 bootstrap distributions (post-hoc)", study.bootstrap_distributions),
                            ("S21 missed dropouts (post-hoc)", study.missed_dropouts)]:
            stage(label, func)
        summary = stage("Summaries: results.json, full_summary.json, model_comparison.csv",
                        study.write_summaries, len(df))
        print(f"\nTest-set uses recorded in {config.TEST_LOG_FILE.relative_to(config.ROOT)}:")
        print(config.TEST_LOG_FILE.read_text().rstrip())
        print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs written to {config.OUTPUT_DIR.relative_to(config.ROOT)}/")
        return summary
    finally:
        sys.stdout = console
        log.close()


if __name__ == "__main__":
    main()
