"""Model development and evaluation: experiments E1-E9 and the supplementary analyses.

All experiments share one protocol, fixed before any model is compared:
* primary metric - average precision (AP / PR-AUC), informative under class imbalance
  (Saito and Rehmsmeier, 2015); decision metric - F2 (recall weighted x2);
* identical RepeatedStratifiedKFold(5 x 3, seed 42) folds for every model -> 15 paired scores;
* model selection and threshold tuning use training data only; the held-out test set is first used for
  final evaluation in E8, then for post-hoc analysis that never changes the selected model or threshold.

The `Study` class keeps the state that the experiments share (data, fold scores, tuned settings),
so the notebook and `run_all.py` call exactly the same code.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, fbeta_score, make_scorer, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, GroupKFold, RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, TunedThresholdClassifierCV, cross_val_predict,
                                     cross_validate, learning_curve)

from . import config
from .config import COLORS, COURSE_NAMES, MODEL_COLORS, N_JOBS, N_REPEATS, N_SPLITS, SEED, save_fig, save_table
from .data_utils import features_and_target
from .eda import cohort_ids
from .features import FEATURE_SETS, MAIN_SET, MODEL_FACTORY, make_pipeline, searchable_logreg, smote_pipeline, tuned_pipeline

# ---------------------------------------------------------------------------------------------
# Evaluation protocol
# ---------------------------------------------------------------------------------------------
f2_scorer = make_scorer(fbeta_score, beta=2)
SCORING = {"AP": "average_precision", "ROC_AUC": "roc_auc", "F2": f2_scorer,
           "Recall": "recall", "Precision": make_scorer(precision_score, zero_division=0),
           "BalAcc": "balanced_accuracy"}  # zero_division=0: the dummy model never predicts dropout
CV = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
INNER_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)  # used for tuning / thresholds
TUNED_MODELS = ["LogReg", "RandomForest", "HistGB"]

SEARCH_SPACES = {
    "LogReg": ("grid", {
        "model__C": [0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10],
        "model__l1_ratio": [0.0, 1.0],  # 0 = L2 (ridge), 1 = L1 (lasso)
    }),
    "RandomForest": ("random", {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 6, 10, 14, 20],
        "model__min_samples_leaf": [1, 2, 5, 10, 20],
        "model__max_features": ["sqrt", 0.2, 0.33, 0.5],
        "model__class_weight": ["balanced", "balanced_subsample", None],
    }),
    "HistGB": ("random", {
        "model__learning_rate": [0.02, 0.05, 0.1, 0.2],
        "model__max_iter": [100, 200, 400],
        "model__max_leaf_nodes": [7, 15, 31, 63],
        "model__min_samples_leaf": [10, 20, 40, 80],
        "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
        "model__class_weight": ["balanced", None],
    }),
}

ABLATIONS = [
    ("A. Enrolment data only", dict(feature_set="enrolment")),
    ("B. + Semester-1 results (MAIN)", dict(feature_set="sem1")),
    ("C. B without grade-0 fix / engineered ratios", dict(feature_set="sem1", fix_grade=False, add_ratios=False)),
    ("D. B + fee status & debtor (timing undocumented)", dict(feature_set="sem1_plus_fees")),
    ("E. B + Semester-2 results (not yet known)", dict(feature_set="sem1_plus_sem2")),
]


def corrected_resampled_ttest(a, b, n_train, n_test):
    """Nadeau and Bengio's (2003) corrected repeated-k-fold t-test for two models' paired scores.

    Ordinary paired t-tests on CV folds are over-confident because training folds overlap; the
    correction inflates the variance by (1/k + n_test/n_train).
    Adapted from the scikit-learn example "Statistical comparison of models using grid search"
    (https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html),
    functions `corrected_std` and `compute_corrected_ttest`.
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p


def fmt(mean, sd, digits=3):
    """'mean ± sd' with a fixed number of decimals."""
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def threshold_metrics(y_true, proba, thr):
    """Share flagged, recall, precision, F2 and balanced accuracy at one decision threshold."""
    pred = (proba >= thr).astype(int)
    return {"threshold": round(thr, 3), "flagged_share": pred.mean(), "recall": recall_score(y_true, pred),
            "precision": precision_score(y_true, pred), "F2": fbeta_score(y_true, pred, beta=2),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred)}


def bootstrap_ci(y_true, proba, thr, n_boot=2000, seed=SEED):
    """Percentile bootstrap 95% CI for each test metric (resampling students with replacement).

    Standard non-parametric percentile bootstrap (Efron and Tibshirani, 1993); written for this project.
    """
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, pp = y_true[idx], proba[idx]
        pred = (pp >= thr).astype(int)
        rows.append({"AP": average_precision_score(yt, pp), "ROC_AUC": roc_auc_score(yt, pp),
                     "recall": recall_score(yt, pred), "precision": precision_score(yt, pred, zero_division=0),
                     "F2": fbeta_score(yt, pred, beta=2)})
    return pd.DataFrame(rows).quantile([0.025, 0.975])


def recall_by_group(frame: pd.DataFrame, masks: dict) -> pd.DataFrame:
    """Recall (share of actual dropouts flagged) inside each student group."""
    rows = []
    for label, mask in masks.items():
        group = frame[mask & (frame.dropout == 1)]
        rows.append({"group": label, "dropouts_in_test": len(group), "recall": round(group.pred.mean(), 3)})
    return pd.DataFrame(rows)


def readable(name: str) -> str:
    """Turn one-hot names such as 'course_9853' into 'course: Basic Education (9853)'."""
    name = name.replace("infrequent_sklearn", "(rare levels)")
    if name.startswith("course_") and name[7:].isdigit():
        return f"course: {COURSE_NAMES.get(int(name[7:]), name[7:])} ({name[7:]})"
    return name


def _confusion_panel(ax, cm, title=None, labels=("Not dropout", "Dropout"), fontsize=11):
    ax.imshow(cm, cmap="Blues", vmin=0); ax.grid(False)
    for i in range(2):
        for j in range(2):
            tag = [["TN", "FP"], ["FN", "TP"]][i][j]
            ax.text(j, i, f"{tag}\n{cm[i, j]}", ha="center", va="center", fontsize=fontsize,
                    color="white" if cm[i, j] > cm.max() / 2 else COLORS["text"])
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=list(labels), yticklabels=list(labels),
           xlabel="Predicted", ylabel="Actual")
    if title:
        ax.set_title(title)


def design_figures() -> None:
    """S1 workflow diagram and S2 metric equations (report §3)."""
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_axis_off(); ax.set_xlim(0, 11); ax.set_ylim(0, 3.4)
    boxes = [
        (0.1, 1.2, "Raw data\n4,424 students\n37 columns", COLORS["grey"]),
        (2.0, 1.2, "Quality checks\n+ renaming\n(§2)", COLORS["grey"]),
        (3.9, 2.2, "Training set 80%\n3,539 students", COLORS["blue"]),
        (3.9, 0.2, "Test set 20%\n885 students\n(locked)", COLORS["orange"]),
        (5.9, 2.2, "Pipeline: select ->\nengineer -> encode\n-> model", COLORS["blue"]),
        (7.8, 2.2, "Repeated stratified\n5x3 CV + tuning\n(E1-E7)", COLORS["blue"]),
        (7.8, 0.2, "Final model +\nthreshold, tested\nonce (E8-E9)", COLORS["orange"]),
    ]
    for x, y, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 1.7, 1.0, boxstyle="round,pad=0.05,rounding_size=0.12",
                                    fc=color, ec="none", alpha=0.18))
        ax.text(x + 0.85, y + 0.5, text, ha="center", va="center", fontsize=9, color=COLORS["text"])
    arrows = [((1.8, 1.7), (2.0, 1.7)), ((3.7, 1.9), (3.9, 2.6)), ((3.7, 1.5), (3.9, 0.7)),
              ((5.6, 2.7), (5.9, 2.7)), ((7.6, 2.7), (7.8, 2.7)), ((8.65, 2.2), (8.65, 1.2)),
              ((5.6, 0.7), (7.8, 0.7))]
    for (x0, y0), (x1, y1) in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3, color=COLORS["muted"]))
    ax.text(9.75, 1.7, "Decision for the\nsupport team:\nwho to contact\nafter semester 1", ha="left", va="center",
            fontsize=9, color=COLORS["text"], fontweight="bold")
    ax.annotate("", xy=(9.7, 1.7), xytext=(9.5, 0.9), arrowprops=dict(arrowstyle="->", lw=1.3, color=COLORS["muted"]))
    save_fig(fig, "S1_workflow")

    fig, ax = plt.subplots(figsize=(9, 2.3))
    ax.set_axis_off()
    eqs = [r"$\mathrm{Precision}=\frac{TP}{TP+FP}\qquad \mathrm{Recall}=\frac{TP}{TP+FN}$",
           r"$F_{\beta}=(1+\beta^{2})\,\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\beta^{2}\,\mathrm{Precision}+\mathrm{Recall}},\quad \beta=2$",
           r"$\mathrm{AP}=\sum_{n}(R_{n}-R_{n-1})\,P_{n}\qquad$ (precision $P_n$ and recall $R_n$ at the $n$-th threshold)"]
    for i, e in enumerate(eqs):
        ax.text(0.01, 0.85 - i * 0.38, f"({i + 1})   " + e, fontsize=13, va="center", transform=ax.transAxes)
    save_fig(fig, "S2_equations")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class Study:
    """Holds the shared state of the investigation and runs experiments E1-E9 in order."""

    def __init__(self, train_df: pd.DataFrame, test_df: pd.DataFrame, new_log: bool = True):
        self.train_df, self.test_df = train_df, test_df
        self.X_train, self.y_train = features_and_target(train_df)
        # The test features and labels stay closed until open_test_set() is called in E8, and that
        # only works once the final model and threshold have been written to disk (end of E7).
        self.X_test = self.y_test = None
        self.test_opened = False
        config.ensure_dirs()
        if new_log or not config.TEST_LOG_FILE.exists():   # a full run starts a fresh log
            config.TEST_LOG_FILE.write_text(
                f"# Test-set access log, run started {_now()}\n"
                "# Every use of the 885 held-out test students is recorded below.\n")
        self.cv_store: dict = {}          # the 15 fold AP scores of every evaluated pipeline
        self.n_val = len(self.X_train) // N_SPLITS
        self.n_tr = len(self.X_train) - self.n_val
        self.best_params: dict = {}

    # ----------------------------------------------------------------------------- helpers
    def evaluate_cv(self, name: str, pipeline, cv=CV, groups=None) -> dict:
        """Cross-validate a pipeline with the shared protocol; return mean and SD of every metric.

        Also returns the in-fold *training* scores ("seen" data), so over-fitting is visible.
        """
        t0 = time.time()
        res = cross_validate(pipeline, self.X_train, self.y_train, cv=cv, groups=groups, scoring=SCORING,
                             return_train_score=True, n_jobs=N_JOBS)
        self.cv_store[name] = res["test_AP"]
        row = {"experiment": name}
        for m in SCORING:
            row[f"{m}_mean"] = res[f"test_{m}"].mean()
            row[f"{m}_sd"] = res[f"test_{m}"].std(ddof=1)
        row["seen_AP_mean"] = res["train_AP"].mean()
        row["fit_seconds"] = round(time.time() - t0, 1)
        return row

    def tuned(self, model_name: str, **kw):
        """Fresh copy of a tuned pipeline (requires E2)."""
        return tuned_pipeline(model_name, self.best_params, **kw)

    # ----------------------------------------------------------------------------- test-set lock
    def freeze_final_settings(self) -> str:
        """Write the selected model, its settings and the threshold to disk, with a SHA-256 fingerprint.

        Called at the end of E7, i.e. before the test set is opened, so the file shows what was decided
        using training data only. Returns the fingerprint.
        """
        settings = {
            "written_at": _now(),
            "selection_rule": "tuned model with the highest mean repeated-CV average precision (E3)",
            "selected_model": self.final_model_name,
            "feature_set": MAIN_SET,
            "hyper_parameters": {k: (v.item() if hasattr(v, "item") else v)
                                 for k, v in self.best_params[self.final_model_name].items()},
            "decision_threshold": round(self.threshold, 6),
            "threshold_rule": "TunedThresholdClassifierCV maximising F2 on inner 5-fold CV (training data only)",
            "seed": SEED,
        }
        config.SETTINGS_FILE.write_text(json.dumps(settings, indent=2, default=str) + "\n")
        digest = _sha256(config.SETTINGS_FILE)
        config.SETTINGS_HASH_FILE.write_text(f"{digest}  {config.SETTINGS_FILE.name}\n")
        self.settings_hash = digest
        return digest

    def open_test_set(self, purpose: str) -> None:
        """Release the test features and labels - only if the frozen settings file exists and is unchanged."""
        if not (config.SETTINGS_FILE.exists() and config.SETTINGS_HASH_FILE.exists()):
            raise RuntimeError("Test set is locked: run E7 first so the final settings are frozen.")
        recorded = config.SETTINGS_HASH_FILE.read_text().split()[0]
        if _sha256(config.SETTINGS_FILE) != recorded:
            raise RuntimeError("Test set is locked: final_model_settings.json was changed after it was frozen.")
        frozen = json.loads(config.SETTINGS_FILE.read_text())
        if frozen["selected_model"] != getattr(self, "final_model_name", None) or \
                abs(frozen["decision_threshold"] - getattr(self, "threshold", -1)) > 1e-6:
            raise RuntimeError("Test set is locked: the model in memory differs from the frozen settings.")
        self.X_test, self.y_test = features_and_target(self.test_df)
        self.test_opened = True
        self.log_test_use(f"{purpose} | frozen settings SHA-256 {recorded[:16]}...")

    def log_test_use(self, purpose: str) -> None:
        """Append one line to outputs/logs/test_set_access.log for every use of the test set."""
        if not self.test_opened:
            raise RuntimeError("Test set is locked: open_test_set() has not been called.")
        with open(config.TEST_LOG_FILE, "a") as fh:
            fh.write(f"{_now()} | {purpose}\n")

    def ttest(self, a: str, b: str):
        return corrected_resampled_ttest(self.cv_store[a], self.cv_store[b], self.n_tr, self.n_val)

    # ----------------------------------------------------------------------------- E1
    def e1_default_models(self) -> pd.DataFrame:
        """E1 - every algorithm with library defaults: seen (training folds) vs CV scores."""
        self.e1_rows = [self.evaluate_cv(name, make_pipeline(name)) for name in MODEL_FACTORY]
        e1 = pd.DataFrame(self.e1_rows)
        save_table(e1.round(4), "E1_default_cv")
        return pd.DataFrame({
            "Model": e1.experiment,
            "Seen AP (train folds)": e1.seen_AP_mean.round(3),
            "CV AP": [fmt(m, s) for m, s in zip(e1.AP_mean, e1.AP_sd)],
            "CV ROC-AUC": [fmt(m, s) for m, s in zip(e1.ROC_AUC_mean, e1.ROC_AUC_sd)],
            "CV F2 @0.5": [fmt(m, s) for m, s in zip(e1.F2_mean, e1.F2_sd)],
            "CV Recall @0.5": e1.Recall_mean.round(3),
            "seconds": e1.fit_seconds,
        })

    # ----------------------------------------------------------------------------- E2
    def _tune(self, model_name: str):
        """Run the search for one model; save every tried setting; return the fitted search object."""
        kind, space = SEARCH_SPACES[model_name]
        pipe = make_pipeline(model_name)
        if model_name == "LogReg":
            pipe.set_params(model=searchable_logreg())
        if kind == "grid":
            search = GridSearchCV(pipe, space, scoring="average_precision", cv=INNER_CV, n_jobs=N_JOBS)
        else:
            search = RandomizedSearchCV(pipe, space, n_iter=40, scoring="average_precision", cv=INNER_CV,
                                        random_state=SEED, n_jobs=N_JOBS)
        t0 = time.time()
        search.fit(self.X_train, self.y_train)
        tried = pd.DataFrame(search.cv_results_)
        keep = [c for c in tried.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
        save_table(tried[keep].sort_values("rank_test_score"), f"E2_search_{model_name}")
        print(f"{model_name}: {len(tried)} settings in {time.time() - t0:.0f}s | best inner-CV AP "
              f"{search.best_score_:.3f} | {search.best_params_}")
        return search

    def e2_tune(self) -> dict:
        """E2 - grid search for Logistic Regression, 40 random settings for each ensemble."""
        self.searches = {name: self._tune(name) for name in TUNED_MODELS}
        self.best_params = {name: s.best_params_ for name, s in self.searches.items()}
        with open(config.TAB_DIR / "E2_best_params.json", "w") as fh:
            json.dump(self.best_params, fh, indent=2, default=str)
        self._plot_tuning()
        return self.best_params

    def _plot_tuning(self) -> None:
        """Figure 5 (report Figure 7) - evidence that several settings were tested and how much they matter."""
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        lr = pd.DataFrame(self.searches["LogReg"].cv_results_)
        for l1, color, label in [(0.0, COLORS["blue"], "L2"), (1.0, COLORS["orange"], "L1")]:
            sub = lr[lr.param_model__l1_ratio == l1].sort_values("param_model__C")
            axes[0].errorbar(sub.param_model__C.astype(float), sub.mean_test_score, yerr=sub.std_test_score,
                             marker="o", ms=4, lw=1.5, capsize=2, color=color, label=label)
        axes[0].set(xscale="log", title="Logistic Regression (grid, 16 settings)", xlabel="C (inverse regularisation)",
                    ylabel="Inner-CV AP")
        axes[0].minorticks_off()
        axes[0].legend(frameon=False)
        rf = pd.DataFrame(self.searches["RandomForest"].cv_results_)
        axes[1].scatter(rf.param_model__min_samples_leaf.astype(float), rf.mean_test_score, s=22,
                        color=COLORS["orange"], alpha=0.8)
        axes[1].set(title="Random Forest (40 random settings)", xlabel="min_samples_leaf", ylabel="Inner-CV AP")
        hgb = pd.DataFrame(self.searches["HistGB"].cv_results_)
        sc = axes[2].scatter(hgb.param_model__learning_rate.astype(float), hgb.mean_test_score, s=22,
                             c=hgb.param_model__max_leaf_nodes.astype(float), cmap="Blues", vmin=0, edgecolors="#555", linewidths=0.4)
        axes[2].set(xscale="log", title="HistGradientBoosting (40 random settings)", xlabel="learning_rate",
                    ylabel="Inner-CV AP")
        axes[2].set_xticks([0.02, 0.05, 0.1, 0.2], ["0.02", "0.05", "0.1", "0.2"])
        axes[2].minorticks_off()
        fig.colorbar(sc, ax=axes[2], label="max_leaf_nodes")
        fig.tight_layout()
        save_fig(fig, "fig5_tuning")

    # ----------------------------------------------------------------------------- E3
    def e3_compare(self):
        """E3 - default vs tuned on identical folds, plus corrected paired significance tests."""
        e3_rows = [self.evaluate_cv(f"{name} (tuned)", self.tuned(name)) for name in TUNED_MODELS]
        self.e3 = pd.DataFrame(self.e1_rows + e3_rows)
        save_table(self.e3.round(4), "E3_default_vs_tuned")
        view = pd.DataFrame({
            "Model": self.e3.experiment,
            "Seen AP": self.e3.seen_AP_mean.round(3),
            "CV AP": [fmt(m, s) for m, s in zip(self.e3.AP_mean, self.e3.AP_sd)],
            "CV ROC-AUC": [fmt(m, s) for m, s in zip(self.e3.ROC_AUC_mean, self.e3.ROC_AUC_sd)],
            "CV F2 @0.5": [fmt(m, s) for m, s in zip(self.e3.F2_mean, self.e3.F2_sd)],
        })
        ranking = self.e3.iloc[len(self.e1_rows):].sort_values("AP_mean", ascending=False).experiment.tolist()
        self.best_name = ranking[0]
        pairs = [(self.best_name, other) for other in ranking[1:]] + [(f"{m} (tuned)", m) for m in TUNED_MODELS]
        sig = []
        for a, b in pairs:
            diff, t, p = self.ttest(a, b)
            sig.append((a, b, round(diff, 4), round(t, 2), round(p, 4)))
        self.significance = save_table(pd.DataFrame(sig, columns=["model_A", "model_B", "mean_AP_diff", "t", "p_value"]),
                                       "E3_significance")
        self._plot_cv_spread()
        return view, self.significance

    def _plot_cv_spread(self) -> None:
        """Figure 6 (report Figure 10) - distribution of the 15 fold scores for every model."""
        labels = ["LogReg", "LogReg (tuned)", "RandomForest", "RandomForest (tuned)", "HistGB", "HistGB (tuned)"]
        fig, ax = plt.subplots(figsize=(10, 3.6))
        bp = ax.boxplot([self.cv_store[l] for l in labels], patch_artist=True, widths=0.55,
                        medianprops=dict(color=COLORS["text"]))
        for patch, l in zip(bp["boxes"], labels):
            patch.set_facecolor(MODEL_COLORS[l.split(" ")[0]])
            patch.set_alpha(0.45 if "tuned" not in l else 0.9)
        ax.set_xticks(range(1, len(labels) + 1), [l.replace(" (tuned)", "\n(tuned)") for l in labels])
        ax.set(ylabel="Average precision (PR-AUC)")
        ax.set_xlabel(f"Dummy (no-skill) baseline: AP = {self.cv_store['Dummy'].mean():.3f}, far below this axis range",
                      fontsize=8.5, color=COLORS["muted"])
        fig.tight_layout()
        save_fig(fig, "fig6_cv_comparison")

    # ----------------------------------------------------------------------------- E4
    def e4_imbalance(self) -> pd.DataFrame:
        """E4 - no adjustment vs class weighting vs SMOTE-NC (inside the training folds only)."""
        rows = []
        for name in TUNED_MODELS:
            no_w = self.tuned(name).set_params(model__class_weight=None)
            w = self.tuned(name).set_params(model__class_weight="balanced")
            rows.append({**self.evaluate_cv(f"{name} | none", no_w), "model": name, "strategy": "none"})
            rows.append({**self.evaluate_cv(f"{name} | class weight", w), "model": name, "strategy": "class weight"})
            rows.append({**self.evaluate_cv(f"{name} | SMOTE-NC", smote_pipeline(name, self.best_params, self.X_train)),
                         "model": name, "strategy": "SMOTE-NC"})
        self.e4 = pd.DataFrame(rows)
        save_table(self.e4.round(4), "E4_imbalance")
        return self.e4.pivot(index="model", columns="strategy", values="AP_mean").round(3).join(
            self.e4.pivot(index="model", columns="strategy", values="Recall_mean").round(3), rsuffix=" (recall@0.5)")

    # ----------------------------------------------------------------------------- E5
    def e5_ablation(self) -> pd.DataFrame:
        """E5 - same tuned settings and folds; only the input columns change (RQ2)."""
        self.ablation_models = list(dict.fromkeys([self.best_name.replace(" (tuned)", ""), "LogReg"]))
        rows = []
        for model_name in self.ablation_models:
            for label, kw in ABLATIONS:
                row = self.evaluate_cv(f"{model_name} | {label}", self.tuned(model_name, **kw))
                rows.append({**row, "model": model_name, "variant": label})
        e5 = pd.DataFrame(rows)
        for model_name in self.ablation_models:
            main_key = f"{model_name} | B. + Semester-1 results (MAIN)"
            for idx in e5.index[e5.model == model_name]:
                key = e5.at[idx, "experiment"]
                if key == main_key:
                    continue
                diff, t, p = self.ttest(key, main_key)
                e5.at[idx, "AP_diff_vs_main"], e5.at[idx, "p_value"] = diff, p
        self.e5 = e5
        save_table(e5.round(4), "E5_ablation")
        self._plot_ablation()
        return e5[["model", "variant", "AP_mean", "AP_sd", "ROC_AUC_mean", "AP_diff_vs_main", "p_value"]].round(4)

    def _plot_ablation(self) -> None:
        """Figure 7 (report Figure 13) - ablation results (mean ± SD over the 15 folds)."""
        fig, ax = plt.subplots(figsize=(10, 3.8))
        variants = [v for v, _ in ABLATIONS]
        width = 0.38
        for j, model_name in enumerate(self.ablation_models):
            sub = self.e5[self.e5.model == model_name].set_index("variant").reindex(variants)
            xs = np.arange(len(variants)) + (j - (len(self.ablation_models) - 1) / 2) * width
            ax.bar(xs, sub.AP_mean, width=width * 0.92, yerr=sub.AP_sd, capsize=3,
                   color=MODEL_COLORS[model_name], label=model_name, error_kw=dict(lw=1))
            for x_, v in zip(xs, sub.AP_mean):
                ax.text(x_, v + 0.03, f"{v:.3f}", ha="center", fontsize=7.5)
        ax.axhline(self.y_train.mean(), ls="--", lw=1, color=COLORS["muted"])
        short = ["A. Enrolment\ndata only", "B. + Semester-1\nresults (MAIN)", "C. B without grade\nfix / ratios",
                 "D. B + fee status\n& debtor", "E. B + Semester-2\n(not yet known)"]
        ax.set_xticks(np.arange(len(variants)), short, fontsize=8.5)
        ax.set(ylim=(0, 1.05), ylabel="CV average precision")
        ax.legend(frameon=False, loc="upper left", ncols=2)
        fig.tight_layout()
        save_fig(fig, "fig7_ablation")

    # ----------------------------------------------------------------------------- E6
    def e6_cohorts(self) -> pd.DataFrame:
        """E6 - leave-cohort-out CV: whole intake cohorts are held out, mimicking a new intake."""
        self.cohort_id = cohort_ids(self.train_df)
        print("Distinct cohorts in training set:", self.cohort_id.nunique())
        group_cv = GroupKFold(n_splits=5)
        rows = []
        for model_name in self.ablation_models:
            strat = self.e3.set_index("experiment").loc[f"{model_name} (tuned)"]
            grp = self.evaluate_cv(f"{model_name} | leave-cohort-out", self.tuned(model_name), cv=group_cv,
                                   groups=self.cohort_id)
            rows.append({"model": model_name,
                         "stratified CV AP": fmt(strat.AP_mean, strat.AP_sd),
                         "leave-cohort-out AP": fmt(grp["AP_mean"], grp["AP_sd"]),
                         "stratified CV ROC-AUC": fmt(strat.ROC_AUC_mean, strat.ROC_AUC_sd),
                         "leave-cohort-out ROC-AUC": fmt(grp["ROC_AUC_mean"], grp["ROC_AUC_sd"])})
        self.e6 = save_table(pd.DataFrame(rows), "E6_cohort_cv")
        return self.e6

    # ----------------------------------------------------------------------------- E7
    def e7_threshold(self):
        """E7 - select the highest-CV-AP tuned model (rule fixed in advance) and tune its threshold for F2.

        Usage of TunedThresholdClassifierCV follows the scikit-learn user guide, "Tuning the decision
        threshold for class prediction" (https://scikit-learn.org/stable/modules/classification_threshold.html).
        """
        self.final_model_name = self.best_name.replace(" (tuned)", "")
        self.final_base = self.tuned(self.final_model_name)
        self.final_model = TunedThresholdClassifierCV(self.final_base, scoring=f2_scorer, cv=INNER_CV, thresholds=200,
                                                      random_state=SEED, n_jobs=N_JOBS)
        self.final_model.fit(self.X_train, self.y_train)
        self.threshold = float(self.final_model.best_threshold_)
        # Out-of-fold (CV) probabilities for the training students.
        self.oof = cross_val_predict(self.final_base, self.X_train, self.y_train, cv=INNER_CV,
                                     method="predict_proba", n_jobs=N_JOBS)[:, 1]
        e7 = save_table(pd.DataFrame([
            {"setting": "default 0.5", **threshold_metrics(self.y_train, self.oof, 0.5)},
            {"setting": "tuned for F2", **threshold_metrics(self.y_train, self.oof, self.threshold)}]).round(3),
            "E7_threshold")
        print(f"Selected model: {self.final_model_name} | tuned threshold = {self.threshold:.3f}")
        # Seen-data scores of the final pipeline (expected to be optimistic).
        self.train_proba = self.final_model.estimator_.predict_proba(self.X_train)[:, 1]
        seen = save_table(pd.DataFrame([{
            "data": "training set (seen)", "AP": average_precision_score(self.y_train, self.train_proba),
            "ROC_AUC": roc_auc_score(self.y_train, self.train_proba),
            **threshold_metrics(self.y_train, self.train_proba, self.threshold)}]).round(3), "seen_final_model")
        self.freeze_final_settings()   # written before the test set can be opened
        return e7, seen

    # ----------------------------------------------------------------------------- E8
    def e8_test(self):
        """E8 - the single evaluation on the unseen test set, with bootstrap 95% CIs."""
        self.open_test_set("E8 final evaluation of the frozen model (first use)")
        y_test = self.y_test
        self.test_proba = self.final_model.predict_proba(self.X_test)[:, 1]
        self.test_pred = (self.test_proba >= self.threshold).astype(int)
        self.point = {"AP": average_precision_score(y_test, self.test_proba), "ROC_AUC": roc_auc_score(y_test, self.test_proba),
                      "recall": recall_score(y_test, self.test_pred), "precision": precision_score(y_test, self.test_pred),
                      "F2": fbeta_score(y_test, self.test_pred, beta=2)}
        ci = bootstrap_ci(y_test, self.test_proba, self.threshold)
        self.ci = ci
        e8 = pd.DataFrame({"metric": list(self.point), "test_value": [round(v, 3) for v in self.point.values()],
                           "ci_low": [round(ci.loc[0.025, m], 3) for m in self.point],
                           "ci_high": [round(ci.loc[0.975, m], 3) for m in self.point]})
        self.dummy_ap = y_test.mean()
        save_table(e8, "E8_test_results")
        print(f"Test set: {len(y_test)} students, {y_test.sum()} dropouts | no-skill AP = {self.dummy_ap:.3f}")
        self.e8 = e8
        # For transparency only (NOT used for selection): every tuned model on the test set.
        self.log_test_use("E8 post-hoc: all tuned models scored for comparison (selection unchanged)")
        post_hoc, self.test_curves = [], {}
        for name in TUNED_MODELS:
            m = self.tuned(name).fit(self.X_train, self.y_train)
            p = m.predict_proba(self.X_test)[:, 1]
            self.test_curves[name] = p
            post_hoc.append({"model": name, "test_AP": average_precision_score(y_test, p),
                             "test_ROC_AUC": roc_auc_score(y_test, p),
                             "CV_AP": self.e3.set_index("experiment").loc[f"{name} (tuned)", "AP_mean"]})
        self.post_hoc = save_table(pd.DataFrame(post_hoc).round(3), "E8_all_models_test_posthoc")
        self._plot_test()
        return e8, self.post_hoc

    def _plot_test(self) -> None:
        """Figure 8 (report Figure 14) - confusion matrix and precision-recall curves on the test set."""
        self.cm = confusion_matrix(self.y_test, self.test_pred)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
        _confusion_panel(axes[0], self.cm, title=f"{self.final_model_name}, threshold = {self.threshold:.2f}")
        for name, p in self.test_curves.items():
            prec, rec, _ = precision_recall_curve(self.y_test, p)
            axes[1].plot(rec, prec, lw=2 if name == self.final_model_name else 1.3, color=MODEL_COLORS[name],
                         label=f"{name} (AP {average_precision_score(self.y_test, p):.3f})")
        axes[1].axhline(self.dummy_ap, ls="--", lw=1, color=COLORS["grey"], label=f"No-skill (AP {self.dummy_ap:.3f})")
        axes[1].scatter([self.point["recall"]], [self.point["precision"]], s=60, zorder=5, color=COLORS["text"],
                        label="Chosen operating point")
        axes[1].set(xlabel="Recall (share of dropouts flagged)", ylabel="Precision (flagged who drop out)",
                    title="Precision-recall curves", xlim=(0, 1.01), ylim=(0, 1.02))
        axes[1].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
        save_fig(fig, "fig8_test_results")

    # ----------------------------------------------------------------------------- E9
    def e9_errors(self):
        """E9 - who is misclassified, recall by student group, and permutation importance (RQ3)."""
        self.log_test_use("E9 post-hoc: error analysis, subgroup recall and permutation importance")
        a = self.test_df.assign(proba=self.test_proba, pred=self.test_pred)
        a["outcome"] = np.select(
            [(a.dropout == 1) & (a.pred == 1), (a.dropout == 1) & (a.pred == 0), (a.dropout == 0) & (a.pred == 1)],
            ["TP", "FN", "FP"], "TN")
        a["sem1_approval_rate"] = (a.sem1_approved / a.sem1_enrolled.replace(0, np.nan)).fillna(0)
        self.analysis = a
        fp_breakdown = save_table(a[a.outcome == "FP"].target.value_counts().rename_axis("original_class")
                                  .reset_index(name="false_positives"), "E9_fp_breakdown")
        profile = (a.groupby("outcome")
                   .agg(n=("proba", "size"), median_proba=("proba", "median"),
                        sem1_approval_rate=("sem1_approval_rate", "median"), sem1_grade=("sem1_grade", "median"),
                        age=("age_at_enrollment", "median"), scholarship=("scholarship", "mean"))
                   .reindex(["TP", "FN", "FP", "TN"]).round(2))
        save_table(profile, "E9_error_profile", index=True)
        subgroups = recall_by_group(a, {
            "Female": a.gender == 0, "Male": a.gender == 1,
            "No scholarship": a.scholarship == 0, "Scholarship": a.scholarship == 1,
            "Age < 21": a.age_at_enrollment < 21, "Age 21+": a.age_at_enrollment >= 21,
        })
        self.subgroups = save_table(subgroups, "E9_subgroup_recall")
        self._plot_risk_by_class()
        imp = self._permutation_importance()
        return fp_breakdown, profile, self.subgroups, imp

    def _plot_risk_by_class(self) -> None:
        """Figure 9 (report Figure 15) - predicted risk by original outcome."""
        a = self.analysis
        fig, ax = plt.subplots(figsize=(9, 3.4))
        bins = np.linspace(0, 1, 26)
        for cls, color in [("Graduate", COLORS["blue"]), ("Enrolled", COLORS["grey"]), ("Dropout", COLORS["orange"])]:
            ax.hist(a.loc[a.target == cls, "proba"], bins=bins, histtype="step", lw=2, color=color,
                    label=f"{cls} (n={int((a.target == cls).sum())})")
        ax.axvline(self.threshold, color=COLORS["text"], lw=1.2, ls="--")
        ax.text(self.threshold + 0.01, ax.get_ylim()[1] * 0.9, f"threshold {self.threshold:.2f}", fontsize=8)
        ax.set(xlabel="Predicted probability of dropout", ylabel="Test students")
        ax.legend(frameon=False)
        fig.tight_layout()
        save_fig(fig, "fig9_risk_by_class")

    def _permutation_importance(self) -> pd.DataFrame:
        """Figure 10 (report Figure 16) - drop in test AP when each raw input column is shuffled."""
        perm = permutation_importance(self.final_model.estimator_, self.X_test[FEATURE_SETS[MAIN_SET]], self.y_test,
                                      scoring="average_precision", n_repeats=30, random_state=SEED, n_jobs=N_JOBS)
        imp = (pd.DataFrame({"feature": FEATURE_SETS[MAIN_SET], "mean_drop_in_AP": perm.importances_mean,
                             "sd": perm.importances_std}).sort_values("mean_drop_in_AP", ascending=False))
        save_table(imp.round(4), "E9_permutation_importance")
        top = imp.head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.barh(top.feature, top.mean_drop_in_AP, xerr=top.sd, color=COLORS["aqua"], height=0.6, error_kw=dict(lw=1))
        ax.set(xlabel="Mean drop in test AP when the column is shuffled (30 repeats)")
        fig.tight_layout()
        save_fig(fig, "fig10_importance")
        return imp

    # ----------------------------------------------------------------------------- supplementary
    def metric_comparison(self) -> pd.DataFrame:
        """S3 - all tuned models on the SAME metrics (CV mean ± SD)."""
        metric_labels = {"AP": "AP", "ROC_AUC": "ROC-AUC", "F2": "F2 @0.5", "Recall": "Recall @0.5",
                         "Precision": "Precision @0.5", "BalAcc": "Balanced acc. @0.5"}
        tuned = self.e3.set_index("experiment").loc[[f"{m} (tuned)" for m in TUNED_MODELS]]
        fig, ax = plt.subplots(figsize=(11, 3.8))
        x = np.arange(len(metric_labels)); w = 0.26
        for j, m in enumerate(TUNED_MODELS):
            row = tuned.loc[f"{m} (tuned)"]
            means = [row[f"{k}_mean"] for k in metric_labels]; sds = [row[f"{k}_sd"] for k in metric_labels]
            bars = ax.bar(x + (j - 1) * w, means, width=w * 0.92, yerr=sds, capsize=2, color=MODEL_COLORS[m],
                          label=m, error_kw=dict(lw=0.8))
            for b, v, sd in zip(bars, means, sds):
                ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x, list(metric_labels.values()))
        ax.set(ylim=(0, 1.15), ylabel="Cross-validated score (mean ± SD)")
        ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
        save_fig(fig, "S3_metric_comparison")
        return save_table(tuned[[f"{k}_mean" for k in metric_labels]].round(3).rename(
            columns={f"{k}_mean": v for k, v in metric_labels.items()}), "S3_metric_comparison", index=True)

    def threshold_tradeoff(self) -> pd.DataFrame:
        """S4 - what each threshold means for the team (out-of-fold training predictions)."""
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
        trade = pd.DataFrame([threshold_metrics(self.y_train, self.oof, t) for t in grid])
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for col, color, label in [("recall", COLORS["orange"], "Recall (dropouts caught)"),
                                  ("precision", COLORS["blue"], "Precision (flagged who drop out)"),
                                  ("flagged_share", COLORS["grey"], "Share of students flagged"),
                                  ("F2", COLORS["aqua"], "F2 score")]:
            ax.plot(trade.threshold, trade[col], lw=2, color=color, label=label)
        for t, lab in [(self.threshold, f"tuned {self.threshold:.2f}"), (0.5, "default 0.50")]:
            ax.axvline(t, ls="--", lw=1, color=COLORS["text"]); ax.text(t + 0.01, 0.04, lab, fontsize=8)
        ax.set(xlabel="Decision threshold on predicted dropout probability", ylabel="Out-of-fold value", ylim=(0, 1.02))
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=4)
        save_fig(fig, "S4_threshold_tradeoff")
        return save_table(trade.round(3), "S4_threshold_tradeoff")

    def seen_evidence(self) -> pd.DataFrame:
        """S5 seen-data confusion matrix + classification report; S6 seen vs CV vs test scores."""
        train_pred = (self.train_proba >= self.threshold).astype(int)
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        _confusion_panel(ax, confusion_matrix(self.y_train, train_pred))
        save_fig(fig, "S5_seen_confusion")
        print("Final model on SEEN training data (threshold %.3f)" % self.threshold)
        print(classification_report(self.y_train, train_pred, target_names=["Not dropout", "Dropout"], digits=3))
        oof_pred = (self.oof >= self.threshold).astype(int)
        evidence = pd.DataFrame({
            "Seen (training)": [average_precision_score(self.y_train, self.train_proba), roc_auc_score(self.y_train, self.train_proba),
                                recall_score(self.y_train, train_pred), precision_score(self.y_train, train_pred)],
            "Cross-validated": [average_precision_score(self.y_train, self.oof), roc_auc_score(self.y_train, self.oof),
                                recall_score(self.y_train, oof_pred), precision_score(self.y_train, oof_pred)],
            "Unseen test": [self.point["AP"], self.point["ROC_AUC"], self.point["recall"], self.point["precision"]],
        }, index=["AP", "ROC-AUC", "Recall", "Precision"]).round(3)
        save_table(evidence, "S6_seen_cv_test", index=True)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for j, (col, color) in enumerate(zip(evidence.columns, [COLORS["grey"], COLORS["blue"], COLORS["orange"]])):
            bars = ax.bar(np.arange(4) + (j - 1) * 0.26, evidence[col], width=0.24, color=color, label=col)
            for b, v in zip(bars, evidence[col]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(np.arange(4), evidence.index); ax.set(ylim=(0, 1.12), ylabel="Score")
        ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
        save_fig(fig, "S6_seen_cv_test")
        return evidence

    def imbalance_cohort_chart(self) -> None:
        """S11 - E4 and E6 as charts."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
        strategies = ["none", "class weight", "SMOTE-NC"]
        for j, (st, color) in enumerate(zip(strategies, [COLORS["grey"], COLORS["blue"], COLORS["orange"]])):
            sub = self.e4[self.e4.strategy == st].set_index("model").reindex(TUNED_MODELS)
            xs = np.arange(3) + (j - 1) * 0.26
            axes[0].bar(xs, sub.AP_mean, width=0.24, yerr=sub.AP_sd, capsize=2, color=color, label=f"{st} (AP)")
            axes[0].scatter(xs, sub.Recall_mean, marker="D", s=28, color=COLORS["text"], zorder=5,
                            label="recall @0.5" if j == 0 else None)
        axes[0].set_xticks(np.arange(3), TUNED_MODELS)
        axes[0].set(ylim=(0.5, 0.95), ylabel="CV score", title="E4 - class-imbalance strategies")
        axes[0].legend(frameon=False, fontsize=8, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        for j, m in enumerate(self.ablation_models):
            strat_scores = self.cv_store[f"{m} (tuned)"]; grp_scores = self.cv_store[f"{m} | leave-cohort-out"]
            axes[1].errorbar([j - 0.1], [strat_scores.mean()], yerr=[strat_scores.std(ddof=1)], fmt="o", color=COLORS["blue"],
                             capsize=4, label="stratified 5x3 CV" if j == 0 else None)
            axes[1].errorbar([j + 0.1], [grp_scores.mean()], yerr=[grp_scores.std(ddof=1)], fmt="s", color=COLORS["orange"],
                             capsize=4, label="leave-cohort-out" if j == 0 else None)
        axes[1].set_xticks(range(len(self.ablation_models)), self.ablation_models)
        axes[1].set(xlim=(-0.6, len(self.ablation_models) - 0.4), ylim=(0.7, 0.9), ylabel="CV AP",
                    title="E6 - new-intake robustness")
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        save_fig(fig, "S11_imbalance_cohort")

    def learning_curves(self) -> pd.DataFrame:
        """S12 - does more data help, and how big is the over-fitting gap?"""
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
        lc_rows = []
        for ax, m in zip(axes, ["LogReg", "HistGB"]):
            sizes, tr, va = learning_curve(self.tuned(m), self.X_train, self.y_train, cv=INNER_CV, scoring="average_precision",
                                           train_sizes=np.linspace(0.15, 1.0, 6), n_jobs=N_JOBS, shuffle=True, random_state=SEED)
            for scores, color, lab in [(tr, COLORS["grey"], "Seen (training folds)"), (va, MODEL_COLORS[m], "Cross-validated")]:
                ax.plot(sizes, scores.mean(1), marker="o", lw=2, color=color, label=lab)
                ax.fill_between(sizes, scores.mean(1) - scores.std(1), scores.mean(1) + scores.std(1), color=color, alpha=0.15)
            lc_rows += [{"model": m, "train_size": int(s), "seen_AP": t.mean(), "cv_AP": v.mean()} for s, t, v in zip(sizes, tr, va)]
            ax.set(title=m, xlabel="Training students", ylim=(0.6, 1.02))
        axes[0].set_ylabel("AP"); axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        save_fig(fig, "S12_learning_curves")
        return save_table(pd.DataFrame(lc_rows).round(3), "S12_learning_curves")

    def posthoc_all_models(self) -> pd.DataFrame:
        """S13 - every tuned model at its own F2-tuned threshold on the test set (NOT used for selection)."""
        self.log_test_use("S13 post-hoc: every tuned model at its own F2 threshold (selection unchanged)")
        rows, cms = [], {}
        for m in TUNED_MODELS:
            tt = TunedThresholdClassifierCV(self.tuned(m), scoring=f2_scorer, cv=INNER_CV, thresholds=200,
                                            random_state=SEED, n_jobs=N_JOBS).fit(self.X_train, self.y_train)
            p = tt.predict_proba(self.X_test)[:, 1]; pred = (p >= tt.best_threshold_).astype(int)
            cms[m] = confusion_matrix(self.y_test, pred)
            rows.append({"model": m, "threshold": tt.best_threshold_, "AP": average_precision_score(self.y_test, p),
                         "ROC_AUC": roc_auc_score(self.y_test, p), "recall": recall_score(self.y_test, pred),
                         "precision": precision_score(self.y_test, pred), "F2": fbeta_score(self.y_test, pred, beta=2),
                         "accuracy": (pred == self.y_test).mean()})
        posthoc = save_table(pd.DataFrame(rows).round(3), "S13_test_all_models_tuned_threshold")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, (m, cmx) in zip(axes, cms.items()):
            thr = posthoc.set_index("model").loc[m, "threshold"]
            _confusion_panel(ax, cmx, title=f"{m} (threshold {thr:.2f})", labels=("Not", "Dropout"), fontsize=10)
        fig.tight_layout()
        save_fig(fig, "S13_test_confusions")
        self.posthoc_all = posthoc
        return posthoc

    def roc_calibration(self) -> pd.DataFrame:
        """S14 - ROC curves of all models and calibration of the final model on the test set."""
        self.log_test_use("S14 post-hoc: ROC curves and calibration")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for m, p in self.test_curves.items():
            fpr, tpr, _ = roc_curve(self.y_test, p)
            axes[0].plot(fpr, tpr, lw=2 if m == self.final_model_name else 1.3, color=MODEL_COLORS[m],
                         label=f"{m} (AUC {roc_auc_score(self.y_test, p):.3f})")
        axes[0].plot([0, 1], [0, 1], ls="--", color=COLORS["grey"], lw=1, label="No skill (AUC 0.5)")
        axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate (recall)", title="ROC curves (test)")
        axes[0].legend(frameon=False, fontsize=8)
        frac_pos, mean_pred = calibration_curve(self.y_test, self.test_proba, n_bins=10, strategy="quantile")
        calib = save_table(pd.DataFrame({"mean_predicted": mean_pred, "observed_rate": frac_pos}).round(3), "S14_calibration")
        axes[1].plot(mean_pred, frac_pos, marker="o", lw=2, color=MODEL_COLORS[self.final_model_name], label=self.final_model_name)
        axes[1].plot([0, 1], [0, 1], ls="--", color=COLORS["grey"], lw=1, label="Perfect calibration")
        axes[1].set(xlabel="Mean predicted probability (decile)", ylabel="Observed dropout rate", title="Calibration (test)")
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        save_fig(fig, "S14_roc_calibration")
        return calib

    def coefficients_and_subgroups(self) -> pd.Series:
        """S15 - Logistic Regression coefficients (direction of effects) and recall by student group."""
        lr_fit = self.tuned("LogReg").fit(self.X_train, self.y_train)
        names = lr_fit.named_steps["preprocess"].get_feature_names_out()
        coefs = pd.Series(lr_fit.named_steps["model"].coef_[0], index=[readable(n) for n in names])
        top_coef = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(14).iloc[::-1]
        save_table(coefs.sort_values().round(4).rename("coefficient").to_frame(), "S15_logreg_coefficients", index=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.4, 1]})
        axes[0].barh(top_coef.index, top_coef.values, height=0.6,
                     color=[COLORS["orange"] if v > 0 else COLORS["blue"] for v in top_coef.values])
        axes[0].axvline(0, color=COLORS["text"], lw=0.8)
        axes[0].set(xlabel="Standardised coefficient (orange raises, blue lowers dropout risk)",
                    title="Logistic Regression: 14 largest effects")
        axes[0].tick_params(axis="y", labelsize=8)
        sg = self.subgroups.copy()
        bars = axes[1].barh(sg.group[::-1], sg.recall[::-1] * 100, color=COLORS["aqua"], height=0.6)
        for b, n in zip(bars, sg.dropouts_in_test[::-1]):
            axes[1].text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"n={n}", va="center", fontsize=8)
        axes[1].axvline(self.point["recall"] * 100, ls="--", lw=1, color=COLORS["text"])
        axes[1].set(xlim=(0, 110), xlabel="Recall on test dropouts (%)", title=f"{self.final_model_name}: recall by group")
        fig.tight_layout()
        save_fig(fig, "S15_coefficients_subgroups")
        return coefs

    def fold_scores_and_flags(self):
        """S16 fold-by-fold AP on the shared 15 folds; S17 who is flagged, by three-class outcome."""
        self.log_test_use("S17 post-hoc: flagged students by original outcome")
        fold_scores = pd.DataFrame({k: v for k, v in self.cv_store.items() if len(v) == N_SPLITS * N_REPEATS})
        fold_scores.index = [f"repeat {i // N_SPLITS + 1}, fold {i % N_SPLITS + 1}" for i in range(len(fold_scores))]
        save_table(fold_scores.round(4), "S16_fold_scores", index=True)
        outcome_by_flag = pd.crosstab(self.analysis.target, self.analysis.pred.map({0: "not flagged", 1: "flagged"}))
        save_table(outcome_by_flag, "S17_outcome_by_flag", index=True)
        return fold_scores, outcome_by_flag

    def cv_pr_curves(self) -> None:
        """S19 - out-of-fold precision-recall curves of all tuned models (training set only)."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for m in TUNED_MODELS:
            p_oof = cross_val_predict(self.tuned(m), self.X_train, self.y_train, cv=INNER_CV, method="predict_proba",
                                      n_jobs=N_JOBS)[:, 1]
            prec, rec, _ = precision_recall_curve(self.y_train, p_oof)
            ax.plot(rec, prec, lw=2, color=MODEL_COLORS[m],
                    label=f"{m} (out-of-fold AP {average_precision_score(self.y_train, p_oof):.3f})")
        ax.axhline(self.y_train.mean(), ls="--", lw=1, color=COLORS["grey"], label=f"No skill ({self.y_train.mean():.3f})")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.02))
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        save_fig(fig, "S19_cv_pr_curves")

    def bootstrap_distributions(self) -> pd.DataFrame:
        """S20 - bootstrap distributions behind the test confidence intervals."""
        self.log_test_use("S20 post-hoc: bootstrap distributions of the test metrics")
        rng = np.random.default_rng(SEED)
        yt_arr, pp_arr = np.asarray(self.y_test), np.asarray(self.test_proba)
        boot = []
        for _ in range(2000):
            idx = rng.integers(0, len(yt_arr), len(yt_arr))
            pred_b = (pp_arr[idx] >= self.threshold).astype(int)
            boot.append({"AP": average_precision_score(yt_arr[idx], pp_arr[idx]), "Recall": recall_score(yt_arr[idx], pred_b),
                         "Precision": precision_score(yt_arr[idx], pred_b, zero_division=0),
                         "F2": fbeta_score(yt_arr[idx], pred_b, beta=2)})
        boot = pd.DataFrame(boot)
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        for ax, col in zip(axes, boot.columns):
            ax.hist(boot[col], bins=35, color=COLORS["blue"], alpha=0.75)
            lo, hi = boot[col].quantile([0.025, 0.975])
            for v in (lo, hi):
                ax.axvline(v, ls="--", lw=1, color=COLORS["text"])
            ax.set(title=f"{col}: 95% range {lo:.3f}-{hi:.3f}", xlabel=col)
        axes[0].set_ylabel("Bootstrap samples")
        fig.tight_layout()
        save_fig(fig, "S20_bootstrap")
        return boot

    def missed_dropouts(self) -> pd.DataFrame:
        """S21 - the five missed dropouts with the highest semester-1 approval rate."""
        self.log_test_use("S21 post-hoc: profile of missed dropouts")
        fn = (self.analysis[self.analysis.outcome == "FN"]
              .sort_values(["sem1_approval_rate", "sem1_grade"], ascending=False)
              [["proba", "sem1_enrolled", "sem1_approved", "sem1_approval_rate", "sem1_grade", "age_at_enrollment",
                "scholarship", "tuition_up_to_date", "course"]].head(5).round(2))
        fn["course"] = fn.course.map(lambda c: COURSE_NAMES.get(c, c))
        save_table(fn.reset_index(drop=True), "S21_missed_dropouts")
        return fn

    # ----------------------------------------------------------------------------- summaries
    def write_summaries(self, n_rows: int) -> dict:
        """results.json (headline numbers), full_summary.json (everything) and model_comparison.csv."""
        import imblearn
        import matplotlib
        import scipy
        import sklearn
        cm = self.cm
        summary = {
            "dataset": {"rows": int(n_rows), "train": int(len(self.train_df)), "test": int(len(self.test_df)),
                        "dropout_rate": round(float(pd.concat([self.train_df, self.test_df]).dropout.mean()), 4)},
            "selected_model": self.final_model_name, "best_params": self.best_params[self.final_model_name],
            "threshold": round(self.threshold, 4),
            "cv_AP_tuned": {r.experiment: round(r.AP_mean, 4) for r in self.e3.itertuples()},
            "test": {k: round(float(v), 4) for k, v in self.point.items()},
            "test_confusion_matrix": {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])},
        }
        with open(config.OUTPUT_DIR / "results.json", "w") as fh:
            json.dump(summary, fh, indent=2, default=str)
        versions = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                    "scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__,
                    "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
        comparison = self.e3.set_index("experiment")[[c for c in self.e3.columns if c.endswith(("_mean", "_sd"))]].round(4)
        for m in TUNED_MODELS:
            row = self.posthoc_all.set_index("model").loc[m]
            for k in ["threshold", "AP", "ROC_AUC", "recall", "precision", "F2"]:
                comparison.loc[f"{m} (tuned)", f"test_{k}"] = row[k]
        comparison.to_csv(config.OUTPUT_DIR / "model_comparison.csv")
        full = {
            "headline": summary,
            "versions": versions,
            "protocol": {"seed": SEED, "test_size": config.TEST_SIZE, "cv": f"RepeatedStratifiedKFold({N_SPLITS}x{N_REPEATS})",
                         "primary_metric": "average_precision", "decision_metric": "F2"},
            "best_params": self.best_params,
            "frozen_settings_sha256": getattr(self, "settings_hash", None),
            "e3_cv": self.e3.round(4).to_dict(orient="records"),
            "significance": self.significance.to_dict(orient="records"),
            "e4_imbalance": self.e4[["model", "strategy", "AP_mean", "AP_sd", "Recall_mean"]].round(4).to_dict(orient="records"),
            "e5_ablation": self.e5[["model", "variant", "AP_mean", "AP_sd", "AP_diff_vs_main", "p_value"]].round(4)
                           .astype(object).where(self.e5[["model", "variant", "AP_mean", "AP_sd", "AP_diff_vs_main", "p_value"]].notna(), None)
                           .to_dict(orient="records"),
            "e6_cohort": self.e6.to_dict(orient="records"),
            "e8_test_with_ci": self.e8.to_dict(orient="records"),
            "posthoc_all_models": self.posthoc_all.to_dict(orient="records"),
            "subgroup_recall": self.subgroups.to_dict(orient="records"),
        }
        with open(config.OUTPUT_DIR / "full_summary.json", "w") as fh:
            json.dump(full, fh, indent=2, default=str)
        print(json.dumps(summary, indent=2, default=str))
        print(versions)
        return summary
