"""Feature engineering, preprocessing and leakage-safe model pipelines.

Every transformation is a scikit-learn component inside one Pipeline, so during cross-validation
each imputer, scaler, encoder and resampler is fitted on the training folds only (Kaufman et al., 2012).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from packaging.version import Version
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import DATA_DICTIONARY, N_JOBS, NOMINAL_COLS, SEED, SEM1_COLS, SEM2_COLS


class Semester1Features(BaseEstimator, TransformerMixin):
    """Engineer first-semester features and fix the grade-0 placeholder.

    * sem1_grade = 0 means "no unit passed" (see the quality checks), so it is set to NaN and a
      binary indicator `sem1_no_pass` is added. Linear models then receive an imputed grade
      plus the indicator, instead of a misleading 'very low' grade.
    * sem1_approval_rate = passed / enrolled. Students taking fewer units are not penalised.
    * sem1_eval_rate = assessments attempted / enrolled (engagement proxy).
    * sem1_no_enrolment flags the 180 students with 0 units enrolled (division by zero -> 0).

    The transformer is stateless (it learns nothing from data), so it cannot leak information.
    """

    def __init__(self, fix_grade=True, add_ratios=True):
        self.fix_grade = fix_grade
        self.add_ratios = add_ratios

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "sem1_enrolled" not in X:          # enrolment-only feature set: nothing to do
            return X
        if self.add_ratios:
            enrolled = X["sem1_enrolled"].replace(0, np.nan)
            X["sem1_approval_rate"] = (X["sem1_approved"] / enrolled).fillna(0.0)
            X["sem1_eval_rate"] = (X["sem1_evaluations"] / enrolled).fillna(0.0)
            X["sem1_no_enrolment"] = (X["sem1_enrolled"] == 0).astype(int)
        if self.fix_grade:
            X["sem1_no_pass"] = (X["sem1_approved"] == 0).astype(int)
            X["sem1_grade"] = X["sem1_grade"].where(X["sem1_approved"] > 0, np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return None


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Keep only the columns of the requested feature set (makes the ablation a one-line change)."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.columns)]


# Feature sets for the RQ2 ablation. Fee/debtor status is excluded from the main set because its
# recording time is undocumented (possible target leakage); semester-2 results are not yet known
# when the support team must act.
_ALL_NAMES = [name for _, name, *_ in DATA_DICTIONARY]
ENROLMENT_FEATURES = [c for c in _ALL_NAMES if c not in SEM1_COLS + SEM2_COLS + ["target", "debtor", "tuition_up_to_date"]]
FEATURE_SETS = {
    "enrolment": ENROLMENT_FEATURES,
    "sem1": ENROLMENT_FEATURES + SEM1_COLS,
    "sem1_plus_fees": ENROLMENT_FEATURES + SEM1_COLS + ["debtor", "tuition_up_to_date"],
    "sem1_plus_sem2": ENROLMENT_FEATURES + SEM1_COLS + SEM2_COLS,
}
MAIN_SET = "sem1"


def numeric_columns(X: pd.DataFrame) -> list:
    """Every column that is not a nominal code (numeric, counts, binary flags, engineered ratios)."""
    return [c for c in X.columns if c not in NOMINAL_COLS]


def build_preprocessor(kind: str) -> ColumnTransformer:
    """Column-wise preprocessing chosen to suit each algorithm family.

    kind='onehot'  : nominal -> one-hot (rare levels grouped); numeric -> median impute + standardise.
                     Used by Logistic Regression (needs scaled inputs) and Random Forest.
    kind='ordinal' : nominal -> integer codes (rare levels grouped) for HistGradientBoosting's
                     native categorical splits; numeric passed through (HGB handles NaN natively).
    """
    if kind == "onehot":
        nominal = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
        numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=False)),
                            ("scale", StandardScaler())])
    else:
        nominal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                 encoded_missing_value=np.nan, min_frequency=20)
        numeric = "passthrough"
    return ColumnTransformer([("nominal", nominal, NOMINAL_COLS), ("numeric", numeric, numeric_columns)],
                             verbose_feature_names_out=False)


MODEL_FACTORY = {
    # strategy='prior' predicts the base rate for everyone: the 'no-skill' reference.
    "Dummy": (lambda: DummyClassifier(strategy="prior"), "onehot"),
    "LogReg": (lambda: LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED), "onehot"),
    "RandomForest": (lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    n_jobs=N_JOBS, random_state=SEED), "onehot"),
    "HistGB": (lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED), "ordinal"),
}


def make_pipeline(model_name: str, feature_set: str = MAIN_SET, fix_grade=True, add_ratios=True,
                  model=None) -> Pipeline:
    """Build the full leakage-safe pipeline: select columns -> engineer -> preprocess -> model."""
    factory, kind = MODEL_FACTORY[model_name]
    estimator = model if model is not None else factory()
    if model_name == "HistGB":
        # The first len(NOMINAL_COLS) output columns of the ordinal preprocessor are categorical.
        estimator.set_params(categorical_features=list(range(len(NOMINAL_COLS))))
    return Pipeline([
        ("select", ColumnSelector(FEATURE_SETS[feature_set])),
        ("engineer", Semester1Features(fix_grade=fix_grade, add_ratios=add_ratios)),
        ("preprocess", build_preprocessor(kind)),
        ("model", estimator),
    ])


def searchable_logreg() -> LogisticRegression:
    """Logistic Regression that can switch between L2 (l1_ratio=0) and L1 (l1_ratio=1).

    scikit-learn 1.8 deprecated the `penalty` argument in favour of `l1_ratio`; older versions
    (e.g. a Colab image with 1.6) need penalty='elasticnet' for l1_ratio to take effect. This
    helper picks the right form so the code runs on both.
    """
    kw = dict(solver="saga", max_iter=5000, class_weight="balanced", random_state=SEED)
    if Version(sklearn.__version__) < Version("1.8"):
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def tuned_pipeline(model_name: str, best_params: dict, feature_set: str = MAIN_SET, **kw) -> Pipeline:
    """Fresh, unfitted copy of the tuned pipeline for a model (optionally on another feature set)."""
    pipe = make_pipeline(model_name, feature_set=feature_set, **kw)
    if model_name == "LogReg":
        pipe.set_params(model=searchable_logreg())
    return pipe.set_params(**best_params[model_name])


def smote_categorical_index(X_train: pd.DataFrame) -> list:
    """Positions of nominal and binary columns after encoding, so SMOTE-NC never invents 'half a course'."""
    engineered = Semester1Features().transform(X_train[FEATURE_SETS[MAIN_SET]])
    numeric_after = numeric_columns(engineered)
    binary_cols = [c for c in numeric_after if set(engineered[c].dropna().unique()) <= {0, 1}]
    return list(range(len(NOMINAL_COLS))) + [len(NOMINAL_COLS) + numeric_after.index(c) for c in binary_cols]


def smote_pipeline(model_name: str, best_params: dict, X_train: pd.DataFrame) -> ImbPipeline:
    """Tuned model with SMOTE-NC applied to the training folds only (class weights switched off).

    Order: select -> engineer -> ordinal-encode nominal + median-impute numeric -> SMOTE-NC
    (nominal and binary columns are treated as categorical) -> for LogReg/RF: one-hot + scale -> model.
    Oversampling inside an imblearn pipeline means synthetic students never reach a validation fold.
    """
    model = clone(tuned_pipeline(model_name, best_params).named_steps["model"]).set_params(class_weight=None)
    encode = ColumnTransformer([
        ("nominal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, min_frequency=20), NOMINAL_COLS),
        ("numeric", SimpleImputer(strategy="median"), numeric_columns)], verbose_feature_names_out=False)
    steps = [("select", ColumnSelector(FEATURE_SETS[MAIN_SET])), ("engineer", Semester1Features()),
             ("encode", encode), ("smote", SMOTENC(categorical_features=smote_categorical_index(X_train), random_state=SEED))]
    n_nom = len(NOMINAL_COLS)
    if model_name == "HistGB":
        model.set_params(categorical_features=list(range(n_nom)))
    else:
        steps.append(("post", ColumnTransformer([
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(range(n_nom))),
            ("scale", StandardScaler(), slice(n_nom, None))])))
    steps.append(("model", model))
    return ImbPipeline(steps)
