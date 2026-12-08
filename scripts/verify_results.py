"""Independent check that the saved results can be reproduced (about 1 minute).

Run from the repository root after `python -m src.run_all`:
    python scripts/verify_results.py

It rebuilds the key numbers from scratch - without reading any saved table - and compares them with
outputs/results.json and outputs/model_comparison.csv:
  1. the raw data file is the one used for the report (SHA-256);
  2. the stratified split recreates data/processed/train_split.csv and test_split.csv exactly;
  3. the frozen settings file is unchanged since E7 (SHA-256);
  4. the tuned HistGradientBoosting model gives the same 15-fold repeated-CV average precision;
  5. refitting the frozen model and applying the frozen threshold gives the same test metrics and
     confusion matrix (this use of the test set is recorded in outputs/logs/test_set_access.log).
Exits with code 1 if any check fails.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make `src` importable

from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score, precision_score,  # noqa: E402
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score  # noqa: E402

from src import config  # noqa: E402
from src.data_utils import add_target, features_and_target, load_raw_data, rename_columns, split_data  # noqa: E402
from src.features import tuned_pipeline  # noqa: E402
from src.modelling import CV, Study  # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def main() -> int:
    summary = json.loads((config.OUTPUT_DIR / "results.json").read_text())
    comparison = pd.read_csv(config.OUTPUT_DIR / "model_comparison.csv", index_col=0)

    # 1. raw data
    digest = hashlib.sha256(config.RAW_FILE.read_bytes()).hexdigest()
    check("raw data file matches the report", digest == config.REPORT_SHA256, digest[:16] + "...")

    # 2. split
    df = add_target(rename_columns(load_raw_data(verbose=False)))
    train_df, test_df = split_data(df, save=False)
    saved_train = pd.read_csv(config.PROCESSED_DIR / "train_split.csv")
    saved_test = pd.read_csv(config.PROCESSED_DIR / "test_split.csv")
    same_split = (np.allclose(saved_train.select_dtypes("number"), train_df.select_dtypes("number"))
                  and np.allclose(saved_test.select_dtypes("number"), test_df.select_dtypes("number")))
    check("stratified split recreates the saved train/test files", same_split,
          f"{len(train_df):,} / {len(test_df):,} students")

    # 3. frozen settings
    recorded = config.SETTINGS_HASH_FILE.read_text().split()[0]
    actual = hashlib.sha256(config.SETTINGS_FILE.read_bytes()).hexdigest()
    check("frozen settings file unchanged since E7", recorded == actual, actual[:16] + "...")
    frozen = json.loads(config.SETTINGS_FILE.read_text())
    name, params, thr = frozen["selected_model"], frozen["hyper_parameters"], frozen["decision_threshold"]

    # 4. one cross-validation result, recomputed on the same 15 folds
    X_train, y_train = features_and_target(train_df)
    cv_ap = cross_val_score(tuned_pipeline(name, {name: params}), X_train, y_train, cv=CV,
                            scoring="average_precision", n_jobs=config.N_JOBS).mean()
    saved_ap = comparison.loc[f"{name} (tuned)", "AP_mean"]
    check(f"{name} (tuned) repeated-CV AP", abs(cv_ap - saved_ap) < 5e-5, f"recomputed {cv_ap:.4f}, saved {saved_ap:.4f}")

    # 5. test metrics of the frozen model (opened through the same lock as the pipeline)
    study = Study(train_df, test_df, new_log=False)
    study.final_model_name, study.threshold = name, thr
    study.open_test_set("scripts/verify_results.py reproducibility check (no model or threshold changed)")
    model = tuned_pipeline(name, {name: params}).fit(X_train, y_train)
    proba = model.predict_proba(study.X_test)[:, 1]
    pred = (proba >= thr).astype(int)
    y_test = study.y_test
    recomputed = {"AP": average_precision_score(y_test, proba), "ROC_AUC": roc_auc_score(y_test, proba),
                  "recall": recall_score(y_test, pred), "precision": precision_score(y_test, pred),
                  "F2": fbeta_score(y_test, pred, beta=2)}
    for metric, value in recomputed.items():
        saved = summary["test"][metric]
        check(f"test {metric}", abs(value - saved) < 5e-5, f"recomputed {value:.4f}, saved {saved:.4f}")
    cm = confusion_matrix(y_test, pred)
    cm_saved = summary["test_confusion_matrix"]
    check("test confusion matrix", [cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]] ==
          [cm_saved["TN"], cm_saved["FP"], cm_saved["FN"], cm_saved["TP"]],
          f"TN {cm[0, 0]}, FP {cm[0, 1]}, FN {cm[1, 0]}, TP {cm[1, 1]}")

    print(f"\n{sum(results)}/{len(results)} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
