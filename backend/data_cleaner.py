"""Data loading, validation, cleaning, and feature enrichment."""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import IO, Union
import pandas as pd


REQUIRED_COLUMNS = [
    "USN",
    "Name",
    "Department",
    "CGPA",
    "Technical_Skills",
    "Internship",
    "Company",
    "Package_LPA",
    "Placement_Status",
    "Batch",
]

CGPA_CATEGORY_ORDER = [
    "Excellent",
    "Very Good",
    "Good",
    "Average",
    "Below Average",
]


@dataclass
class CleaningReport:
    """Summary of data cleaning operations performed on the dataset."""

    initial_rows: int
    duplicates_removed: int
    invalid_rows_dropped: int
    missing_values_filled: int
    final_rows: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def categorize_cgpa(cgpa: float) -> str:
    """Categorize CGPA into performance bands."""
    if cgpa >= 9.0:
        return "Excellent"
    if cgpa >= 8.0:
        return "Very Good"
    if cgpa >= 7.0:
        return "Good"
    if cgpa >= 6.0:
        return "Average"
    return "Below Average"


def count_skills(skills_str: str) -> int:
    """Count comma-separated technical skills, ignoring empty or 'None' placeholders."""
    if not isinstance(skills_str, str):
        return 0
    cleaned = [s.strip() for s in skills_str.split(",") if s.strip() and s.strip().lower() != "none"]
    return len(cleaned)


def _normalize_yes_no(value: object) -> str:
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "1", "completed"}:
        return "Yes"
    if text in {"no", "n", "false", "0", "none", "nan", ""}:
        return "No"
    return str(value).strip().title()


def _normalize_status(value: object) -> str:
    text = str(value).strip().lower()
    if text in {"placed", "yes", "1", "hired"}:
        return "Placed"
    if text in {"unplaced", "not placed", "no", "0"}:
        return "Unplaced"
    return str(value).strip().title()


def clean_placement_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate, clean, and enrich a raw college placement DataFrame."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    df = raw_df.copy()
    initial_rows = len(df)
    missing_filled = 0

    # Strip whitespace on object/string columns
    for col in ["USN", "Name", "Department", "Technical_Skills", "Internship", "Company", "Placement_Status"]:
        df[col] = df[col].where(df[col].notna(), None)
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    # Standardize key categorical fields
    df["USN"] = df["USN"].astype(str).str.upper()
    df["Department"] = df["Department"].fillna("UNKNOWN").str.upper()
    df["Placement_Status"] = df["Placement_Status"].apply(_normalize_status)
    df["Internship"] = df["Internship"].apply(_normalize_yes_no)

    # Convert numeric types safely
    df["CGPA"] = pd.to_numeric(df["CGPA"], errors="coerce")
    df["Package_LPA"] = pd.to_numeric(df["Package_LPA"], errors="coerce")
    df["Batch"] = pd.to_numeric(df["Batch"], errors="coerce")

    # Drop rows with missing/invalid essential fields or invalid placement status
    valid_mask = (
        df["USN"].notna()
        & (df["USN"] != "")
        & (df["USN"] != "NAN")
        & df["CGPA"].between(0.0, 10.0)
        & df["Batch"].notna()
        & df["Placement_Status"].isin(["Placed", "Unplaced"])
    )
    invalid_rows_dropped = int((~valid_mask).sum())
    df = df[valid_mask].copy()
    df["Batch"] = df["Batch"].astype(int)

    # Remove duplicate USNs
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["USN"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    # Handle missing non-critical fields
    name_na = df["Name"].isna() | (df["Name"] == "")
    missing_filled += int(name_na.sum())
    df.loc[name_na, "Name"] = "Unknown"

    skills_na = df["Technical_Skills"].isna() | (df["Technical_Skills"] == "")
    missing_filled += int(skills_na.sum())
    df.loc[skills_na, "Technical_Skills"] = "None"

    # Normalize Company and Package_LPA consistently with Placement_Status
    unplaced_mask = df["Placement_Status"] == "Unplaced"
    df.loc[unplaced_mask, "Company"] = "None"
    df.loc[unplaced_mask, "Package_LPA"] = 0.0

    placed_mask = df["Placement_Status"] == "Placed"
    comp_na = placed_mask & (df["Company"].isna() | (df["Company"] == "") | (df["Company"].str.lower() == "none"))
    missing_filled += int(comp_na.sum())
    df.loc[comp_na, "Company"] = "Undisclosed"

    pkg_na = placed_mask & (df["Package_LPA"].isna() | (df["Package_LPA"] <= 0))
    if pkg_na.any():
        missing_filled += int(pkg_na.sum())
        placed_median = df.loc[placed_mask & (df["Package_LPA"] > 0), "Package_LPA"].median()
        fallback_pkg = float(placed_median) if pd.notna(placed_median) else 4.0
        df.loc[pkg_na, "Package_LPA"] = round(fallback_pkg, 2)

    df["CGPA"] = df["CGPA"].round(2)
    df["Package_LPA"] = df["Package_LPA"].round(2)

    # Enrich dataset with derived analytical columns
    df["CGPA_Category"] = pd.Categorical(
        df["CGPA"].apply(categorize_cgpa),
        categories=CGPA_CATEGORY_ORDER,
        ordered=True,
    )
    df["Skill_Count"] = df["Technical_Skills"].apply(count_skills)
    df = df.reset_index(drop=True)

    report = CleaningReport(
        initial_rows=initial_rows,
        duplicates_removed=duplicates_removed,
        invalid_rows_dropped=invalid_rows_dropped,
        missing_values_filled=missing_filled,
        final_rows=len(df),
    )
    return df, report


def load_and_clean_csv(source: Union[str, Path, IO[bytes], IO[str]]) -> tuple[pd.DataFrame, CleaningReport]:
    """Load a CSV file path or file-like object and return cleaned DataFrame and report."""
    raw_df = pd.read_csv(source)
    return clean_placement_data(raw_df)


def save_placement_csv(df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """Save the dataset's canonical columns to a CSV file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols_to_save = [col for col in REQUIRED_COLUMNS if col in df.columns]
    df[cols_to_save].to_csv(out, index=False)
    return out


def delete_students_by_usn(df: pd.DataFrame, usns: list[str]) -> tuple[pd.DataFrame, int]:
    """Remove student records matching the given USNs and return (updated_df, deleted_count)."""
    if not usns or df.empty:
        return df.copy(), 0
    target_usns = {str(u).strip().upper() for u in usns if str(u).strip()}
    mask = ~df["USN"].astype(str).str.strip().str.upper().isin(target_usns)
    deleted_count = int((~mask).sum())
    updated_df = df[mask].reset_index(drop=True)
    return updated_df, deleted_count


def merge_placement_data(
    base_df: pd.DataFrame,
    new_raw_df: pd.DataFrame,
    mode: str = "append",
) -> tuple[pd.DataFrame, CleaningReport]:
    """Replace or append/merge an uploaded DataFrame with the existing cleaned dataset."""
    normalized_mode = mode.strip().lower()
    if normalized_mode == "replace":
        return clean_placement_data(new_raw_df)
    if normalized_mode != "append":
        raise ValueError(f"Unsupported merge mode '{mode}'. Expected 'append' or 'replace'.")

    new_clean_df, _ = clean_placement_data(new_raw_df)
    base_raw = base_df[[col for col in REQUIRED_COLUMNS if col in base_df.columns]].copy()
    new_raw = new_clean_df[[col for col in REQUIRED_COLUMNS if col in new_clean_df.columns]].copy()

    combined = pd.concat([base_raw, new_raw], ignore_index=True)
    # Keep latest uploaded record if the same USN appears in both base and uploaded data
    combined = combined.drop_duplicates(subset=["USN"], keep="last").reset_index(drop=True)
    return clean_placement_data(combined)
