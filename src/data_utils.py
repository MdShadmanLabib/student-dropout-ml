"""Loading, renaming, quality profiling and splitting of the UCI student-dropout dataset."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .config import EXPECTED, NOMINAL_COLS, REPORT_SHA256, SEED, TEST_SIZE, save_table


def download_from_uci(dest: Path) -> None:
    """Download the official ZIP from the UCI repository and extract data.csv to `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(config.UCI_ZIP_URL, timeout=60) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    csv_name = next(n for n in archive.namelist() if n.endswith(".csv"))
    dest.write_bytes(archive.read(csv_name))


def load_raw_data(path: Path = config.RAW_FILE, verbose: bool = True) -> pd.DataFrame:
    """Load the raw semicolon-separated file, downloading it first if it is not present.

    A fingerprint check (shape and class counts) stops the run if the file is not the documented
    version, and the SHA-256 is compared with the file used for the report.
    """
    if not path.exists():
        print("data/raw/data.csv not found - downloading the official file from UCI ...")
        download_from_uci(path)
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")  # utf-8-sig strips the byte-order mark
    assert df.shape == EXPECTED["shape"], f"Unexpected shape {df.shape}"
    assert df["Target"].value_counts().to_dict() == EXPECTED["classes"], "Unexpected class counts"
    if verbose:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"Loaded {path.name}: {df.shape[0]:,} rows x {df.shape[1]} columns | SHA-256 {digest[:16]}...")
        print("Byte-identical to the file used in the report:", digest == REPORT_SHA256)
    return df


def data_dictionary() -> pd.DataFrame:
    """The data dictionary as a table (original name, notebook name, type, time point, meaning)."""
    return pd.DataFrame(config.DATA_DICTIONARY, columns=["original_name", "name", "type", "time_point", "meaning"])


def rename_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename every column to snake_case.

    The raw header has a hidden tab ("Daytime/evening attendance\\t") and a misspelling
    ("Nacionality"); an explicit mapping plus an assertion makes any future mismatch fail loudly.
    """
    dd = data_dictionary()
    df = raw.rename(columns=dict(zip(dd["original_name"], dd["name"])))
    assert list(df.columns) == dd["name"].tolist(), "Every column must be renamed exactly once"
    return df


def iqr_outlier_count(s: pd.Series) -> int:
    """Number of values outside Tukey's fences (Q1 - 1.5*IQR, Q3 + 1.5*IQR)."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def profile_quality(data: pd.DataFrame) -> pd.DataFrame:
    """Return one row per data-quality check with the number of affected rows and the action taken.

    Uses the whole file because it only counts problems; it learns nothing from the target.
    """
    rare_levels = sum(int((data[c].value_counts() < 20).sum()) for c in NOMINAL_COLS)
    checks = [
        ("Missing values (all cells)", int(data.isna().sum().sum()), "None - no imputation needed for raw columns"),
        ("Exact duplicate rows", int(data.duplicated().sum()), "None found"),
        ("Duplicate feature rows with different targets", int(data.drop(columns="target").duplicated().sum()), "None found"),
        ("Hidden tab / misspelt column names", 2, "Renamed (section 1.1)"),
        ("Grades outside 0-20 or approved > enrolled",
         int(((data[["sem1_grade", "sem2_grade"]] > 20).any(axis=1) | (data.sem1_approved > data.sem1_enrolled)).sum()),
         "None found"),
        ("Sem-1 grade = 0 (always when 0 units passed)", int((data.sem1_grade == 0).sum()),
         "Recoded to missing + indicator (grade undefined, not zero)"),
        ("Sem-1 grade > 0 but < 10 (below pass mark)", int(((data.sem1_grade > 0) & (data.sem1_grade < 10)).sum()),
         "Kept - single plausible value"),
        ("Sem-1 enrolled units = 0", int((data.sem1_enrolled == 0).sum()), "Kept + flagged; approval rate set to 0"),
        ("Age at enrolment outliers (IQR rule)", iqr_outlier_count(data.age_at_enrollment),
         "Kept - mature students are genuine"),
        ("Admission grade outliers (IQR rule)", iqr_outlier_count(data.admission_grade), "Kept - within 0-200 scale"),
        ("Nominal codes stored as integers", len(NOMINAL_COLS), "One-hot / native categorical encoding"),
        ("Rare category levels (< 20 students)", rare_levels, "Grouped as 'infrequent' inside the pipeline"),
    ]
    return pd.DataFrame(checks, columns=["check", "rows_or_items_affected", "action"])


def quality_evidence(df: pd.DataFrame) -> None:
    """Print the evidence behind two decisions in the quality table (grade-0 placeholder; real mature students)."""
    print("sem1_grade == 0  <=>  sem1_approved == 0 :",
          ((df.sem1_grade == 0) == (df.sem1_approved == 0)).all())
    print("Smallest non-zero sem-1 grade:", df.loc[df.sem1_grade > 0, "sem1_grade"].min())
    print(df.age_at_enrollment.describe()[["min", "50%", "max"]].to_dict())


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Binary target: 1 = Dropout, 0 = Graduate or still Enrolled (they have not left)."""
    df = df.copy()
    df["dropout"] = (df["target"] == "Dropout").astype(int)
    return df


def split_data(df: pd.DataFrame, save: bool = True):
    """Stratified 80/20 split on the original three-class target (seed 42).

    Rows are independent students with no ID or enrolment-year column, so a group split is not
    needed and a chronological split is not possible. The processed splits are written to
    data/processed/ so they can be inspected without re-running the code.
    """
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE, stratify=df["target"], random_state=SEED)
    train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)
    if save:
        config.ensure_dirs()
        train_df.to_csv(config.PROCESSED_DIR / "train_split.csv", index=False)
        test_df.to_csv(config.PROCESSED_DIR / "test_split.csv", index=False)
    return train_df, test_df


def split_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Rows, dropout rate and Enrolled share in each split (they should match)."""
    return pd.DataFrame({
        "set": ["train", "test"],
        "rows": [len(train_df), len(test_df)],
        "dropout_rate": [train_df.dropout.mean().round(3), test_df.dropout.mean().round(3)],
        "enrolled_share": [(train_df.target == "Enrolled").mean().round(3), (test_df.target == "Enrolled").mean().round(3)],
    })


def features_and_target(frame: pd.DataFrame):
    """Split a frame into the feature matrix X and the binary target y."""
    return frame.drop(columns=["target", "dropout"]), frame["dropout"]


def prepare_data(verbose: bool = True):
    """Run the full data stage: load, rename, profile, add target, split. Saves its tables."""
    raw = load_raw_data(verbose=verbose)
    df = add_target(rename_columns(raw))
    save_table(data_dictionary(), "data_dictionary")
    quality = save_table(profile_quality(df.drop(columns="dropout")), "T1_quality_checks")
    train_df, test_df = split_data(df)
    save_table(split_summary(train_df, test_df), "split_summary")
    return df, train_df, test_df, quality
