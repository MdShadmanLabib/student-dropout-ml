"""Exploratory data analysis on the TRAINING set only (no test information can leak into choices).

Each function draws one figure used in the report and saves it to outputs/figures.
Hypotheses: H1 (Figure 2) - no unit passed -> far more dropout; H2 (Figure 3) - fees not up to
date -> more dropout; H3 (Figure 4) - dropout differs between programmes.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import COLORS, COURSE_NAMES, save_fig, save_table


def cohort_ids(frame: pd.DataFrame) -> pd.Series:
    """Intake cohort = one of the 10 distinct macro-economic combinations at enrolment."""
    return frame.groupby(["unemployment_rate", "inflation_rate", "gdp"]).ngroup()


def plot_class_balance(train_df: pd.DataFrame) -> None:
    """Figure 1 - class balance (RQ1): decides stratification and the choice of metric."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [3, 2]})
    order = ["Dropout", "Enrolled", "Graduate"]
    counts = train_df.target.value_counts().reindex(order)
    axes[0].bar(order, counts.values, color=[COLORS["orange"], COLORS["grey"], COLORS["blue"]], width=0.6)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 25, f"{v:,}\n({v / len(train_df):.0%})", ha="center", va="bottom", fontsize=9)
    axes[0].set(title="Original three-class outcome", ylabel="Students (training set)", ylim=(0, counts.max() * 1.25))
    binary = train_df.dropout.value_counts().reindex([1, 0])
    axes[1].bar(["Dropout (1)", "Not dropout (0)"], binary.values, color=[COLORS["orange"], COLORS["blue"]], width=0.6)
    for i, v in enumerate(binary.values):
        axes[1].text(i, v + 25, f"{v:,}\n({v / len(train_df):.0%})", ha="center", va="bottom", fontsize=9)
    axes[1].set(title="Binary target used for modelling", ylim=(0, binary.max() * 1.25))
    fig.tight_layout()
    save_fig(fig, "fig1_class_balance")


def plot_semester1(train_df: pd.DataFrame) -> None:
    """Figure 2 - first-semester performance (H1 -> RQ2): drives the ablation and the grade-0 fix."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    rate_tbl = (train_df.assign(passed=train_df.sem1_approved.clip(upper=8))
                .groupby("passed").agg(rate=("dropout", "mean"), n=("dropout", "size")))
    axes[0].bar(rate_tbl.index, rate_tbl.rate * 100, color=COLORS["orange"], width=0.7)
    for x, (r, n) in rate_tbl.iterrows():
        axes[0].text(x, r * 100 + 2, f"n={int(n)}", ha="center", fontsize=7.5, color=COLORS["muted"])
    axes[0].axhline(train_df.dropout.mean() * 100, ls="--", lw=1, color=COLORS["text"])
    axes[0].text(8.4, train_df.dropout.mean() * 100 + 2, "overall 32%", ha="right", fontsize=8)
    axes[0].set(title="Dropout rate by units passed in semester 1", xlabel="Units passed in semester 1 (8 = 8 or more)",
                ylabel="Dropout rate (%)", ylim=(0, 100), xticks=range(9))
    bins = np.arange(0, 19.5, 0.5)
    for label, color, mask in [("Not dropout", COLORS["blue"], train_df.dropout == 0),
                               ("Dropout", COLORS["orange"], train_df.dropout == 1)]:
        axes[1].hist(train_df.loc[mask, "sem1_grade"], bins=bins, alpha=0.75, color=color, label=label)
    axes[1].annotate("grade recorded as 0 when\nno unit was passed (n=%d)" % (train_df.sem1_grade == 0).sum(),
                     xy=(0.3, 420), xytext=(2.5, 380), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    axes[1].set(title="Semester-1 average grade (0-20 scale)", xlabel="Average grade of passed units",
                ylabel="Students")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig2_semester1")


def plot_financial(train_df: pd.DataFrame) -> None:
    """Figure 3 - financial status (H2 -> RQ2): identifies a feature with undocumented timing."""
    fin = []
    for col, label in [("tuition_up_to_date", "Tuition fees up to date"), ("debtor", "Debtor"),
                       ("scholarship", "Scholarship holder")]:
        g = train_df.groupby(col).dropout.agg(["mean", "size"])
        for val, row in g.iterrows():
            fin.append((label, "Yes" if val == 1 else "No", row["mean"] * 100, int(row["size"])))
    fin = pd.DataFrame(fin, columns=["feature", "value", "rate", "n"])
    fig, ax = plt.subplots(figsize=(8, 3.3))
    x = np.arange(fin.feature.nunique())
    for j, (val, color) in enumerate([("No", COLORS["grey"]), ("Yes", COLORS["blue"])]):
        sub = fin[fin.value == val].set_index("feature").reindex(fin.feature.unique())
        bars = ax.bar(x + (j - 0.5) * 0.36, sub.rate, width=0.34, color=color, label=val)
        for b, (r, n) in zip(bars, zip(sub.rate, sub.n)):
            ax.text(b.get_x() + b.get_width() / 2, r + 2, f"{r:.0f}%\nn={n}", ha="center", fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.axhline(train_df.dropout.mean() * 100, ls="--", lw=1, color=COLORS["text"])
    ax.set(xticks=x, xticklabels=fin.feature.unique(), ylabel="Dropout rate (%)", ylim=(0, 110))
    ax.legend(title="Value", frameon=False, loc="upper center", ncols=2)
    fig.tight_layout()
    save_fig(fig, "fig3_financial")


def plot_course(train_df: pd.DataFrame) -> None:
    """Figure 4 - degree programme (H3 -> RQ3): nominal integer codes with very different risk."""
    course = (train_df.groupby("course").dropout.agg(["mean", "size"]).sort_values("mean"))
    labels = [f"{COURSE_NAMES.get(c, c)} ({c})" for c in course.index]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    bars = ax.barh(labels, course["mean"] * 100, color=COLORS["blue"], height=0.7)
    for b, n in zip(bars, course["size"]):
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"n={n}", va="center", fontsize=10,
                color=COLORS["muted"])
    ax.axvline(train_df.dropout.mean() * 100, ls="--", lw=1, color=COLORS["text"])
    ax.text(train_df.dropout.mean() * 100 + 1, -0.9, "overall 32%", fontsize=9.5)
    ax.tick_params(axis="both", labelsize=10.5)
    ax.set_xlabel("Dropout rate (%)", fontsize=11)
    ax.set(ylabel="", xlim=(0, 85), ylim=(-1.2, len(course) - 0.4))
    fig.tight_layout()
    save_fig(fig, "fig4_course")


def eda_statistics(train_df: pd.DataFrame) -> pd.DataFrame:
    """Point-biserial correlations (numeric) and Cramer's V from chi-square tests (categorical)."""
    tests = []
    for col in ["sem1_approved", "admission_grade", "age_at_enrollment", "prev_qualification_grade"]:
        r, p = stats.pointbiserialr(train_df.dropout, train_df[col])
        tests.append((col, "point-biserial r", round(r, 3), p))
    for col in ["tuition_up_to_date", "scholarship", "course", "gender"]:
        chi2, p, dof, _ = stats.chi2_contingency(pd.crosstab(train_df[col], train_df.dropout))
        n = len(train_df)
        cramers_v = np.sqrt(chi2 / (n * (min(pd.crosstab(train_df[col], train_df.dropout).shape) - 1)))
        tests.append((col, "Cramer's V", round(cramers_v, 3), p))
    eda_stats = pd.DataFrame(tests, columns=["feature", "statistic", "value", "p_value"])
    eda_stats["p_value"] = eda_stats.p_value.map(lambda p: f"{p:.1e}")
    return save_table(eda_stats, "eda_statistics")


def plot_univariate(train_df: pd.DataFrame) -> None:
    """S7 - numeric feature distributions by outcome."""
    num_cols = [("age_at_enrollment", "Age at enrolment (years)"), ("admission_grade", "Admission grade (0-200)"),
                ("prev_qualification_grade", "Previous qualification grade (0-200)"),
                ("sem1_enrolled", "Semester-1 units enrolled"), ("sem1_evaluations", "Semester-1 assessments attempted"),
                ("unemployment_rate", "Unemployment rate at enrolment (%)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (col, label) in zip(axes.ravel(), num_cols):
        bins = np.histogram_bin_edges(train_df[col], bins=25)
        for val, color, lab in [(0, COLORS["blue"], "Not dropout"), (1, COLORS["orange"], "Dropout")]:
            ax.hist(train_df.loc[train_df.dropout == val, col], bins=bins, alpha=0.6, color=color, label=lab)
        ax.set(xlabel=label, ylabel="Students")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "S7_univariate")


def plot_bivariate(train_df: pd.DataFrame) -> None:
    """S8 - dropout rate for every binary feature."""
    cat_specs = [("gender", {0: "Female", 1: "Male"}), ("scholarship", {0: "No", 1: "Yes"}),
                 ("displaced", {0: "No", 1: "Yes"}), ("daytime_attendance", {0: "Evening", 1: "Daytime"}),
                 ("international", {0: "No", 1: "Yes"}), ("special_needs", {0: "No", 1: "Yes"}),
                 ("debtor", {0: "No", 1: "Yes"}), ("tuition_up_to_date", {0: "No", 1: "Yes"})]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4), sharey=True)
    for ax, (col, names) in zip(axes.ravel(), cat_specs):
        g = train_df.groupby(col).dropout.agg(["mean", "size"])
        bars = ax.bar([names[k] for k in g.index], g["mean"] * 100, color=[COLORS["grey"], COLORS["blue"]][:len(g)], width=0.6)
        for b, n in zip(bars, g["size"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"n={n}", ha="center", fontsize=8)
        ax.axhline(train_df.dropout.mean() * 100, ls="--", lw=1, color=COLORS["text"])
        ax.set(title=col, ylim=(0, 100))
    for ax in axes[:, 0]:
        ax.set_ylabel("Dropout rate (%)")
    fig.tight_layout()
    save_fig(fig, "S8_bivariate")


def plot_correlation(train_df: pd.DataFrame) -> pd.DataFrame:
    """S9 - Spearman correlation of numeric features with each other and with dropout."""
    corr_cols = ["dropout", "age_at_enrollment", "admission_grade", "prev_qualification_grade", "application_order",
                 "scholarship", "debtor", "tuition_up_to_date", "gender", "displaced",
                 "sem1_enrolled", "sem1_evaluations", "sem1_approved", "sem1_grade", "sem1_no_eval",
                 "unemployment_rate", "inflation_rate", "gdp"]
    corr = train_df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
    ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=90, fontsize=8.5)
    ax.set_yticks(range(len(corr_cols)), corr_cols, fontsize=8.5)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else COLORS["text"])
    fig.colorbar(im, ax=ax, fraction=0.04, label="Spearman rho")
    save_fig(fig, "S9_correlation")
    return save_table(corr.round(3), "S9_spearman_correlation", index=True)


def plot_age_cohort(train_df: pd.DataFrame) -> None:
    """S10 - age bands and intake cohorts (supports the outlier decision and the E6 cohort check)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    bands = pd.cut(train_df.age_at_enrollment, [16, 19, 22, 25, 30, 40, 75], right=True,
                   labels=["17-19", "20-22", "23-25", "26-30", "31-40", "41+"])
    g = train_df.groupby(bands, observed=True).dropout.agg(["mean", "size"])
    bars = axes[0].bar(g.index.astype(str), g["mean"] * 100, color=COLORS["orange"], width=0.65)
    for b, n in zip(bars, g["size"]):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"n={n}", ha="center", fontsize=8)
    axes[0].set(xlabel="Age at enrolment (years)", ylabel="Dropout rate (%)", ylim=(0, 80), title="By age band")
    g2 = train_df.assign(cohort=cohort_ids(train_df)).groupby("cohort").dropout.agg(["mean", "size"])
    bars = axes[1].bar(g2.index.astype(str), g2["mean"] * 100, color=COLORS["blue"], width=0.65)
    for b, n in zip(bars, g2["size"]):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{n}", ha="center", fontsize=8)
    axes[1].set(xlabel="Intake cohort (macro-economic group id; n above bars)", ylim=(0, 80), title="By intake cohort")
    fig.tight_layout()
    save_fig(fig, "S10_age_cohort")


def plot_three_class(train_df: pd.DataFrame) -> pd.DataFrame:
    """S18 - semester-1 approval rate, grade and age by the ORIGINAL three-class outcome."""
    three = train_df.assign(sem1_approval_rate=(train_df.sem1_approved / train_df.sem1_enrolled.replace(0, np.nan)).fillna(0),
                            sem1_grade_passed=train_df.sem1_grade.where(train_df.sem1_approved > 0))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    order3 = ["Dropout", "Enrolled", "Graduate"]
    for ax, (col, label) in zip(axes, [("sem1_approval_rate", "Semester-1 approval rate"),
                                       ("sem1_grade_passed", "Semester-1 grade (passed units only)"),
                                       ("age_at_enrollment", "Age at enrolment")]):
        data = [three.loc[three.target == c, col].dropna() for c in order3]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color=COLORS["text"]), showfliers=False)
        for patch, color in zip(bp["boxes"], [COLORS["orange"], COLORS["grey"], COLORS["blue"]]):
            patch.set_facecolor(color); patch.set_alpha(0.6)
        ax.set_xticks([1, 2, 3], order3); ax.set(title=label)
    fig.tight_layout()
    save_fig(fig, "S18_three_class")
    return save_table(three.groupby("target")[["sem1_approval_rate", "sem1_grade_passed", "age_at_enrollment"]].median().round(2),
                      "S18_three_class_medians", index=True)


def run_core_eda(train_df: pd.DataFrame) -> pd.DataFrame:
    """Figures 1-4 and the statistical tests used in the report's EDA section."""
    plot_class_balance(train_df)
    plot_semester1(train_df)
    plot_financial(train_df)
    plot_course(train_df)
    return eda_statistics(train_df)


def run_extended_eda(train_df: pd.DataFrame) -> None:
    """Appendix-B figures: univariate, bivariate, correlation, age/cohort and three-class views."""
    plot_univariate(train_df)
    plot_bivariate(train_df)
    plot_correlation(train_df)
    plot_age_cohort(train_df)
    plot_three_class(train_df)
