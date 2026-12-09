"""Checks of the evaluation helpers and of the safeguards that keep the test set honest (pytest -q).

All tests are quick: no hyper-parameter search and no repeated cross-validation.
"""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src import config
from src.config import NOMINAL_COLS, SEED, SEM1_COLS, SEM2_COLS
from src.data_utils import add_target, features_and_target, load_raw_data, rename_columns, split_data
from src.eda import cohort_ids
from src.features import (ENROLMENT_FEATURES, FEATURE_SETS, MAIN_SET, Semester1Features, make_pipeline,
                          smote_categorical_index, smote_pipeline)
from src.modelling import Study, bootstrap_ci, corrected_resampled_ttest, readable, threshold_metrics


@pytest.fixture(scope="module")
def data():
    df = add_target(rename_columns(load_raw_data(verbose=False)))
    return split_data(df, save=False)


@pytest.fixture
def temp_outputs(monkeypatch, tmp_path):
    """Point the settings file and the test-access log at a temporary folder, so tests never touch outputs/."""
    monkeypatch.setattr(config, "SETTINGS_FILE", tmp_path / "final_model_settings.json")
    monkeypatch.setattr(config, "SETTINGS_HASH_FILE", tmp_path / "final_model_settings.sha256")
    monkeypatch.setattr(config, "TEST_LOG_FILE", tmp_path / "test_set_access.log")
    return tmp_path


# ------------------------------------------------------------------ evaluation helpers
def test_threshold_metrics_on_a_hand_worked_example():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.2, 0.6, 0.1])
    m = threshold_metrics(y, proba, 0.5)       # flags students 1 and 3 -> 1 TP, 1 FP, 1 FN
    assert m["flagged_share"] == 0.5
    assert m["recall"] == 0.5 and m["precision"] == 0.5
    assert m["F2"] == pytest.approx(0.5)


def test_corrected_ttest_is_more_cautious_than_the_naive_test():
    rng = np.random.default_rng(SEED)
    a = 0.80 + rng.normal(0, 0.01, 15)
    b = a - 0.005 + rng.normal(0, 0.002, 15)
    diff, t, p = corrected_resampled_ttest(a, b, n_train=2832, n_test=707)
    naive_t = diff / (np.std(a - b, ddof=1) / np.sqrt(15))
    assert diff == pytest.approx(np.mean(a - b))
    assert abs(t) < abs(naive_t)               # the variance correction shrinks t
    assert 0 <= p <= 1


def test_models_that_differ_only_by_noise_are_not_significantly_different():
    scores = np.linspace(0.8, 0.85, 15)
    noise = np.array([0.004, -0.004] * 7 + [0.0])        # mean difference exactly zero
    diff, t, p = corrected_resampled_ttest(scores + noise, scores, 2832, 707)
    assert abs(diff) < 1e-12 and abs(t) < 1e-9 and p == pytest.approx(1.0)


def test_bootstrap_interval_is_reproducible_and_contains_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    proba = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 300), 0, 1)
    ci1 = bootstrap_ci(y, proba, 0.5, n_boot=200)
    ci2 = bootstrap_ci(y, proba, 0.5, n_boot=200)
    assert ci1.equals(ci2)                      # same seed -> same interval
    ap = average_precision_score(y, proba)
    assert ci1.loc[0.025, "AP"] <= ap <= ci1.loc[0.975, "AP"]


def test_readable_feature_names():
    assert readable("course_9853") == "course: Basic Education (9853)"
    assert "rare levels" in readable("course_infrequent_sklearn")


# ------------------------------------------------------------------ leakage safeguards
def test_enrolment_feature_set_contains_no_later_information():
    for col in SEM1_COLS + SEM2_COLS + ["debtor", "tuition_up_to_date", "target", "dropout"]:
        assert col not in ENROLMENT_FEATURES
    assert set(FEATURE_SETS["sem1"]) - set(ENROLMENT_FEATURES) == set(SEM1_COLS)


def test_smote_categorical_columns_are_the_nominal_and_binary_ones(data):
    train_df, _ = data
    X_train, _ = features_and_target(train_df)
    idx = smote_categorical_index(X_train)
    assert idx[:len(NOMINAL_COLS)] == list(range(len(NOMINAL_COLS)))
    engineered = Semester1Features().transform(X_train[FEATURE_SETS[MAIN_SET]])
    assert "age_at_enrollment" not in [c for c in engineered.columns if set(engineered[c].dropna().unique()) <= {0, 1}]
    assert len(idx) == len(set(idx))


def test_smote_creates_synthetic_students_only_when_fitting(data):
    """The imblearn pipeline oversamples the training rows; predictions are made for the real rows only."""
    train_df, _ = data
    X, y = features_and_target(train_df)
    X_fit, y_fit, X_val = X.iloc[:2000], y.iloc[:2000], X.iloc[2000:2600]
    pipe = smote_pipeline("HistGB", {"HistGB": {}}, X_fit)
    pipe.fit(X_fit, y_fit)
    resampled_X, resampled_y = pipe[:-1].fit_resample(X_fit, y_fit)
    assert len(resampled_y) > len(y_fit)                     # synthetic minority rows were added
    assert resampled_y.mean() == pytest.approx(0.5)          # classes balanced inside training only
    assert pipe.predict_proba(X_val).shape == (len(X_val), 2)   # validation rows are never resampled


def test_cross_validation_is_reproducible(data):
    train_df, _ = data
    X, y = features_and_target(train_df)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    run1 = cross_val_score(make_pipeline("LogReg"), X, y, cv=cv, scoring="average_precision")
    run2 = cross_val_score(make_pipeline("LogReg"), X, y, cv=cv, scoring="average_precision")
    assert np.array_equal(run1, run2)


def test_macro_economic_columns_identify_ten_intake_cohorts(data):
    train_df, _ = data
    assert cohort_ids(train_df).nunique() == 10


# ------------------------------------------------------------------ test-set lock
def _study_with_a_chosen_model(data):
    train_df, test_df = data
    study = Study(train_df, test_df)
    study.final_model_name, study.threshold = "HistGB", 0.166
    study.best_params = {"HistGB": {"model__learning_rate": 0.1}}
    return study


def test_test_set_is_locked_until_settings_are_frozen(data, temp_outputs):
    study = _study_with_a_chosen_model(data)
    assert study.X_test is None and study.y_test is None
    with pytest.raises(RuntimeError, match="locked"):
        study.open_test_set("should fail")
    with pytest.raises(RuntimeError, match="locked"):
        study.log_test_use("should fail")


def test_test_set_opens_after_freezing_and_every_use_is_logged(data, temp_outputs):
    study = _study_with_a_chosen_model(data)
    digest = study.freeze_final_settings()
    frozen = json.loads(config.SETTINGS_FILE.read_text())
    assert frozen["selected_model"] == "HistGB" and frozen["decision_threshold"] == 0.166
    assert config.SETTINGS_HASH_FILE.read_text().startswith(digest)
    study.open_test_set("final evaluation")
    study.log_test_use("post-hoc analysis")
    assert len(study.X_test) == 885
    log = config.TEST_LOG_FILE.read_text()
    assert "final evaluation" in log and "post-hoc analysis" in log


def test_editing_the_frozen_settings_keeps_the_test_set_locked(data, temp_outputs):
    study = _study_with_a_chosen_model(data)
    study.freeze_final_settings()
    edited = json.loads(config.SETTINGS_FILE.read_text())
    edited["decision_threshold"] = 0.5
    config.SETTINGS_FILE.write_text(json.dumps(edited))
    with pytest.raises(RuntimeError, match="changed after it was frozen"):
        study.open_test_set("should fail")


def test_a_different_model_in_memory_keeps_the_test_set_locked(data, temp_outputs):
    study = _study_with_a_chosen_model(data)
    study.freeze_final_settings()
    study.threshold = 0.3                       # e.g. someone re-tunes the threshold after freezing
    with pytest.raises(RuntimeError, match="differs from the frozen settings"):
        study.open_test_set("should fail")
