"""Fast checks of the data stage and the leakage-safe pipelines (run with:  pytest -q).

They take well under a minute: no hyper-parameter search, no repeated cross-validation.
"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_utils import add_target, features_and_target, load_raw_data, rename_columns, split_data
from src.features import FEATURE_SETS, MAIN_SET, MODEL_FACTORY, Semester1Features, make_pipeline, numeric_columns


@pytest.fixture(scope="module")
def data():
    df = add_target(rename_columns(load_raw_data(verbose=False)))
    train_df, test_df = split_data(df, save=False)
    return df, train_df, test_df


def test_raw_data_matches_published_version(data):
    df, _, _ = data
    assert df.shape == (4424, 38)                       # 37 published columns + binary target
    assert df.target.value_counts().to_dict() == config.EXPECTED["classes"]
    assert not df.columns.str.contains("\t").any()      # the hidden tab in one header is removed


def test_split_is_stratified_reproducible_and_disjoint(data):
    df, train_df, test_df = data
    assert (len(train_df), len(test_df)) == (3539, 885)
    # together the two splits contain every student exactly once
    both = pd.concat([train_df, test_df]).sort_values(list(df.columns)).reset_index(drop=True)
    assert both.equals(df.sort_values(list(df.columns)).reset_index(drop=True))
    # stratified on the three-class outcome: class shares within 1 percentage point
    shares = pd.concat([train_df.target.value_counts(normalize=True),
                        test_df.target.value_counts(normalize=True)], axis=1)
    assert (shares.iloc[:, 0] - shares.iloc[:, 1]).abs().max() < 0.01
    again, _ = split_data(df, save=False)
    assert again.equals(train_df)                       # same seed -> same split


def test_grade_zero_placeholder_is_fixed():
    X = pd.DataFrame({"sem1_enrolled": [6, 0], "sem1_evaluations": [6, 0],
                      "sem1_approved": [0, 0], "sem1_grade": [0.0, 0.0], "sem1_no_eval": [0, 0]})
    out = Semester1Features().transform(X)
    assert out.sem1_grade.isna().all()
    assert out.sem1_no_pass.tolist() == [1, 1]
    assert out.sem1_no_enrolment.tolist() == [0, 1]
    assert out.sem1_approval_rate.tolist() == [0.0, 0.0]   # no division by zero


def test_main_feature_set_excludes_leaky_columns():
    main = FEATURE_SETS[MAIN_SET]
    for col in config.SEM2_COLS + ["debtor", "tuition_up_to_date", "target", "dropout"]:
        assert col not in main


@pytest.mark.parametrize("model_name", list(MODEL_FACTORY))
def test_every_pipeline_fits_and_predicts_probabilities(data, model_name):
    _, train_df, test_df = data
    X_train, y_train = features_and_target(train_df)
    X_test, _ = features_and_target(test_df)
    pipe = make_pipeline(model_name).fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    assert proba.shape == (len(X_test),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_preprocessing_is_fitted_on_training_data_only(data):
    """Scaler statistics must come from the training rows, never from the test rows."""
    _, train_df, _ = data
    X_train, y_train = features_and_target(train_df)
    pipe = make_pipeline("LogReg").fit(X_train, y_train)
    scaler = pipe.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    engineered = Semester1Features().transform(X_train[FEATURE_SETS[MAIN_SET]])
    numeric = numeric_columns(engineered)           # column order seen by the scaler
    assert np.isclose(scaler.mean_[numeric.index("age_at_enrollment")], engineered.age_at_enrollment.mean())
