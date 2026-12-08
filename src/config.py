"""Project-wide configuration: seeds, paths, constants and the shared plotting style.

Every random process in the project reads SEED from here, and every file is written relative to
the repository root, so the results repeat exactly on any machine (local or Google Colab).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20             # 80/20 split, as recommended by the dataset creators (UCI page)
N_SPLITS, N_REPEATS = 5, 3   # repeated stratified 5-fold CV -> 15 paired scores per model
N_JOBS = -1                  # use every available core (Colab free tier has 2)
np.random.seed(SEED)

# The two libraries whose versions change the modelling results (verified: other NumPy/pandas
# versions give identical outputs once these two are pinned). The full requirements.txt (NumPy 2.5.3,
# SciPy 1.18.1) requires Python >= 3.12.
PINNED = {"scikit-learn": "1.9.1", "imbalanced-learn": "0.14.2"}

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------------------------
# Paths - always relative to the repository root, wherever the code is run from
# ---------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TAB_DIR = OUTPUT_DIR / "tables"
LOG_DIR = OUTPUT_DIR / "logs"
RAW_FILE = RAW_DIR / "data.csv"
# Written at the end of E7, before the test set can be opened (see Study.open_test_set)
SETTINGS_FILE = OUTPUT_DIR / "final_model_settings.json"
SETTINGS_HASH_FILE = OUTPUT_DIR / "final_model_settings.sha256"
TEST_LOG_FILE = LOG_DIR / "test_set_access.log"


def ensure_dirs() -> None:
    """Create the output folders if they do not exist yet."""
    for d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, TAB_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------------------------
# Dataset provenance (UCI dataset 697, DOI 10.24432/C5MC89, licence CC BY 4.0)
# ---------------------------------------------------------------------------------------------
UCI_ZIP_URL = ("https://archive.ics.uci.edu/static/public/697/"
               "predict+students+dropout+and+academic+success.zip")
EXPECTED = {"shape": (4424, 37), "classes": {"Graduate": 2209, "Dropout": 1421, "Enrolled": 794}}
REPORT_SHA256 = "3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"

# (original name, new name, measurement type, time point, meaning) - doubles as the data dictionary.
# Meanings from the UCI variable table and Realinho et al. (2022).
DATA_DICTIONARY = [
    ("Marital status", "marital_status", "nominal (6 codes)", "enrolment", "Marital status"),
    ("Application mode", "application_mode", "nominal (18 codes)", "enrolment", "Route of application/admission"),
    ("Application order", "application_order", "ordinal 0-9", "enrolment", "Preference rank of this course (0 = first choice)"),
    ("Course", "course", "nominal (17 codes)", "enrolment", "Degree programme"),
    ("Daytime/evening attendance\t", "daytime_attendance", "binary", "enrolment", "1 = daytime, 0 = evening"),
    ("Previous qualification", "prev_qualification", "nominal (17 codes)", "enrolment", "Highest qualification before enrolling"),
    ("Previous qualification (grade)", "prev_qualification_grade", "numeric 0-200", "enrolment", "Grade of previous qualification"),
    ("Nacionality", "nationality", "nominal (21 codes)", "enrolment", "Nationality"),
    ("Mother's qualification", "mother_qualification", "nominal (29 codes)", "enrolment", "Mother's education level"),
    ("Father's qualification", "father_qualification", "nominal (34 codes)", "enrolment", "Father's education level"),
    ("Mother's occupation", "mother_occupation", "nominal (32 codes)", "enrolment", "Mother's occupation group"),
    ("Father's occupation", "father_occupation", "nominal (46 codes)", "enrolment", "Father's occupation group"),
    ("Admission grade", "admission_grade", "numeric 0-200", "enrolment", "Admission score"),
    ("Displaced", "displaced", "binary", "enrolment", "Studies away from home area"),
    ("Educational special needs", "special_needs", "binary", "enrolment", "Has special educational needs"),
    ("Debtor", "debtor", "binary", "undocumented", "Owes money to the institution"),
    ("Tuition fees up to date", "tuition_up_to_date", "binary", "undocumented", "Tuition payments up to date"),
    ("Gender", "gender", "binary", "enrolment", "1 = male, 0 = female"),
    ("Scholarship holder", "scholarship", "binary", "enrolment", "Holds a scholarship"),
    ("Age at enrollment", "age_at_enrollment", "numeric (years)", "enrolment", "Age when enrolling"),
    ("International", "international", "binary", "enrolment", "International student"),
    ("Curricular units 1st sem (credited)", "sem1_credited", "count", "end of semester 1", "Units credited from prior study"),
    ("Curricular units 1st sem (enrolled)", "sem1_enrolled", "count", "end of semester 1", "Units enrolled"),
    ("Curricular units 1st sem (evaluations)", "sem1_evaluations", "count", "end of semester 1", "Assessments attempted"),
    ("Curricular units 1st sem (approved)", "sem1_approved", "count", "end of semester 1", "Units passed"),
    ("Curricular units 1st sem (grade)", "sem1_grade", "numeric 0-20", "end of semester 1", "Average grade of passed units"),
    ("Curricular units 1st sem (without evaluations)", "sem1_no_eval", "count", "end of semester 1", "Units with no assessment"),
    ("Curricular units 2nd sem (credited)", "sem2_credited", "count", "end of semester 2", "Units credited"),
    ("Curricular units 2nd sem (enrolled)", "sem2_enrolled", "count", "end of semester 2", "Units enrolled"),
    ("Curricular units 2nd sem (evaluations)", "sem2_evaluations", "count", "end of semester 2", "Assessments attempted"),
    ("Curricular units 2nd sem (approved)", "sem2_approved", "count", "end of semester 2", "Units passed"),
    ("Curricular units 2nd sem (grade)", "sem2_grade", "numeric 0-20", "end of semester 2", "Average grade of passed units"),
    ("Curricular units 2nd sem (without evaluations)", "sem2_no_eval", "count", "end of semester 2", "Units with no assessment"),
    ("Unemployment rate", "unemployment_rate", "numeric (%)", "enrolment year", "National unemployment rate"),
    ("Inflation rate", "inflation_rate", "numeric (%)", "enrolment year", "National inflation rate"),
    ("GDP", "gdp", "numeric (growth %)", "enrolment year", "National GDP growth"),
    ("Target", "target", "nominal (3 classes)", "end of normal course length", "Dropout / Enrolled / Graduate"),
]

SEM1_COLS = ["sem1_credited", "sem1_enrolled", "sem1_evaluations", "sem1_approved", "sem1_grade", "sem1_no_eval"]
SEM2_COLS = [c.replace("sem1", "sem2") for c in SEM1_COLS]
NOMINAL_COLS = ["marital_status", "application_mode", "course", "prev_qualification", "nationality",
                "mother_qualification", "father_qualification", "mother_occupation", "father_occupation"]

# Programme names for the course codes (UCI variable table) - used for labels only, never as features.
COURSE_NAMES = {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
                8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
                9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
                9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
                9556: "Oral Hygiene", 9670: "Advertising and Marketing Mgmt", 9773: "Journalism and Communication",
                9853: "Basic Education", 9991: "Management (evening)"}

# ---------------------------------------------------------------------------------------------
# Plot style: one consistent, print-friendly look for every figure in the report
# ---------------------------------------------------------------------------------------------
COLORS = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "grey": "#9a9a9a",
          "text": "#191919", "muted": "#666666"}
MODEL_COLORS = {"Dummy": COLORS["grey"], "LogReg": COLORS["blue"],
                "RandomForest": COLORS["orange"], "HistGB": COLORS["aqua"]}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": COLORS["text"],
    "xtick.color": COLORS["muted"], "ytick.color": COLORS["muted"],
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def save_fig(fig, name: str) -> None:
    """Save a figure to outputs/figures (the report uses these exact files) and show it in notebooks."""
    ensure_dirs()
    fig.savefig(FIG_DIR / f"{name}.png")
    if "inline" in matplotlib.get_backend().lower():
        plt.show()          # display inside Jupyter / Colab
    plt.close(fig)          # free memory when running as a script


def save_table(df, name: str, index: bool = False):
    """Save a results table to outputs/tables as CSV and return it unchanged (for display)."""
    ensure_dirs()
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    return df
