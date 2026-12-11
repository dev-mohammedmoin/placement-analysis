"""Core Pandas and NumPy placement analysis engine."""

from typing import Optional
import numpy as np
import pandas as pd

from backend.data_cleaner import CGPA_CATEGORY_ORDER


class PlacementAnalyzer:
    """Performs all 8 placement analyses, Boolean filtering, and correlations."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()

    def overall_summary(self) -> dict[str, float | int]:
        """Return headline KPIs (salary computed strictly on placed students)."""
        total = int(len(self.df))
        placed_df = self.placed_students()
        unplaced_df = self.unplaced_students()
        placed_count = int(len(placed_df))
        unplaced_count = int(len(unplaced_df))
        placement_pct = round((placed_count / total) * 100, 2) if total > 0 else 0.0

        salary = self.salary_analysis()
        return {
            "total_students": total,
            "placed_students": placed_count,
            "unplaced_students": unplaced_count,
            "placement_percentage": placement_pct,
            "average_package_lpa": salary["average_lpa"],
            "highest_package_lpa": salary["highest_lpa"],
            "lowest_package_lpa": salary["lowest_lpa"],
            "median_package_lpa": salary["median_lpa"],
            "unique_companies": int(placed_df["Company"].nunique()) if placed_count > 0 else 0,
        }

    # Feature 3: Boolean indexing helpers
    def placed_students(self) -> pd.DataFrame:
        """Boolean index: students with Placement_Status == 'Placed'."""
        return self.df[self.df["Placement_Status"] == "Placed"].copy()

    def unplaced_students(self) -> pd.DataFrame:
        """Boolean index: students with Placement_Status == 'Unplaced'."""
        return self.df[self.df["Placement_Status"] == "Unplaced"].copy()

    def high_cgpa_students(self, threshold: float = 8.0) -> pd.DataFrame:
        """Boolean index: students with CGPA >= threshold."""
        return self.df[self.df["CGPA"] >= threshold].copy()

    def internship_students(self, completed: bool = True) -> pd.DataFrame:
        """Boolean index: students filtered by internship status."""
        target = "Yes" if completed else "No"
        return self.df[self.df["Internship"] == target].copy()

    def filter_students(
        self,
        departments: Optional[list[str]] = None,
        batches: Optional[list[int]] = None,
        min_cgpa: float = 0.0,
        max_cgpa: float = 10.0,
        internship: Optional[str] = None,
        placement_status: Optional[str] = None,
        search_query: str = "",
    ) -> pd.DataFrame:
        """Apply combined Boolean indexing filters and optional USN/Name search."""
        mask = self.df["CGPA"].between(min_cgpa, max_cgpa)
        if departments:
            mask &= self.df["Department"].isin(departments)
        if batches:
            mask &= self.df["Batch"].isin(batches)
        if internship in {"Yes", "No"}:
            mask &= self.df["Internship"] == internship
        if placement_status in {"Placed", "Unplaced"}:
            mask &= self.df["Placement_Status"] == placement_status
        if search_query and search_query.strip():
            q = search_query.strip().lower()
            mask &= (
                self.df["USN"].str.lower().str.contains(q, na=False)
                | self.df["Name"].str.lower().str.contains(q, na=False)
                | self.df["Company"].str.lower().str.contains(q, na=False)
                | self.df["Technical_Skills"].str.lower().str.contains(q, na=False)
            )
        return self.df[mask].copy()

    # Feature 1: Department-wise placement percentage
    def department_analysis(self) -> pd.DataFrame:
        """Compare total, placed, unplaced, placement %, and placed salary stats by department."""
        if self.df.empty:
            return pd.DataFrame(
                columns=[
                    "Department", "Total_Students", "Placed_Students",
                    "Unplaced_Students", "Placement_Percentage",
                    "Avg_Package_LPA", "Max_Package_LPA",
                ]
            )

        grouped = self.df.groupby("Department", observed=False).agg(
            Total_Students=("USN", "count"),
            Placed_Students=("Placement_Status", lambda s: int((s == "Placed").sum())),
        )
        grouped["Unplaced_Students"] = grouped["Total_Students"] - grouped["Placed_Students"]
        grouped["Placement_Percentage"] = (
            grouped["Placed_Students"] / grouped["Total_Students"] * 100
        ).round(2)

        placed_pkg = (
            self.placed_students()
            .groupby("Department", observed=False)["Package_LPA"]
            .agg(Avg_Package_LPA="mean", Max_Package_LPA="max")
        )
        result = grouped.join(placed_pkg, how="left").fillna(0.0)
        result["Avg_Package_LPA"] = result["Avg_Package_LPA"].round(2)
        result["Max_Package_LPA"] = result["Max_Package_LPA"].round(2)
        return result.sort_values("Placement_Percentage", ascending=False).reset_index()

    # Feature 2: Salary package analysis (placed students ONLY)
    def salary_analysis(self) -> dict[str, float]:
        """Compute NumPy salary statistics strictly on placed students."""
        placed_df = self.placed_students()
        if placed_df.empty:
            return {
                "count": 0,
                "highest_lpa": 0.0,
                "lowest_lpa": 0.0,
                "average_lpa": 0.0,
                "median_lpa": 0.0,
                "std_lpa": 0.0,
            }
        packages = placed_df["Package_LPA"].to_numpy(dtype=float)
        return {
            "count": int(len(packages)),
            "highest_lpa": round(float(np.max(packages)), 2),
            "lowest_lpa": round(float(np.min(packages)), 2),
            "average_lpa": round(float(np.mean(packages)), 2),
            "median_lpa": round(float(np.median(packages)), 2),
            "std_lpa": round(float(np.std(packages)), 2),
        }

    # Feature 4: CGPA versus placement analysis
    def cgpa_analysis(self) -> pd.DataFrame:
        """Analyze placement percentage and average package across CGPA categories."""
        if self.df.empty:
            return pd.DataFrame(
                columns=[
                    "CGPA_Category", "Total_Students", "Placed_Students",
                    "Placement_Percentage", "Avg_Package_LPA",
                ]
            )

        grouped = self.df.groupby("CGPA_Category", observed=False).agg(
            Total_Students=("USN", "count"),
            Placed_Students=("Placement_Status", lambda s: int((s == "Placed").sum())),
        )
        grouped["Placement_Percentage"] = np.where(
            grouped["Total_Students"] > 0,
            (grouped["Placed_Students"] / grouped["Total_Students"] * 100),
            0.0,
        ).round(2)

        placed_pkg = (
            self.placed_students()
            .groupby("CGPA_Category", observed=False)["Package_LPA"]
            .mean()
            .rename("Avg_Package_LPA")
        )
        result = grouped.join(placed_pkg, how="left").fillna(0.0)
        result["Avg_Package_LPA"] = result["Avg_Package_LPA"].round(2)
        result = result.reindex(CGPA_CATEGORY_ORDER).reset_index()
        return result

    # Feature 5: Technical skills analysis (both frequency and success rate)
    def skills_analysis(self) -> pd.DataFrame:
        """Compute total student count, placed count, placement rate, and avg package per skill."""
        if self.df.empty:
            return pd.DataFrame(
                columns=[
                    "Skill", "Total_Students", "Placed_Students",
                    "Placement_Rate", "Avg_Package_LPA",
                ]
            )

        exploded = self.df[["USN", "Technical_Skills", "Placement_Status", "Package_LPA"]].copy()
        exploded["Skill"] = exploded["Technical_Skills"].astype(str).str.split(",")
        exploded = exploded.explode("Skill")
        exploded["Skill"] = exploded["Skill"].str.strip()
        exploded = exploded[(exploded["Skill"] != "") & (exploded["Skill"].str.lower() != "none")]

        if exploded.empty:
            return pd.DataFrame(
                columns=[
                    "Skill", "Total_Students", "Placed_Students",
                    "Placement_Rate", "Avg_Package_LPA",
                ]
            )

        # Deduplicate per student-skill pair just in case a student lists a skill twice
        exploded = exploded.drop_duplicates(subset=["USN", "Skill"])

        summary = exploded.groupby("Skill").agg(
            Total_Students=("USN", "count"),
            Placed_Students=("Placement_Status", lambda s: int((s == "Placed").sum())),
        )
        summary["Placement_Rate"] = (
            summary["Placed_Students"] / summary["Total_Students"] * 100
        ).round(2)

        placed_pkg = (
            exploded[exploded["Placement_Status"] == "Placed"]
            .groupby("Skill")["Package_LPA"]
            .mean()
            .rename("Avg_Package_LPA")
        )
        summary = summary.join(placed_pkg, how="left").fillna(0.0)
        summary["Avg_Package_LPA"] = summary["Avg_Package_LPA"].round(2)
        return summary.sort_values(
            ["Placed_Students", "Placement_Rate"], ascending=[False, False]
        ).reset_index()

    def recommend_skills_for_student(self, current_skills: list[str], top_n: int = 3) -> pd.DataFrame:
        """Recommend missing high-placement-rate technical skills."""
        skills_df = self.skills_analysis()
        if skills_df.empty:
            return skills_df
        normalized = {s.strip().lower() for s in current_skills if s.strip()}
        candidates = skills_df[~skills_df["Skill"].str.lower().isin(normalized)]
        return candidates.sort_values(
            ["Placement_Rate", "Avg_Package_LPA"], ascending=[False, False]
        ).head(top_n).reset_index(drop=True)

    # Feature 6: Internship versus placement analysis
    def internship_analysis(self) -> pd.DataFrame:
        """Compare placement outcomes between students with and without internships."""
        if self.df.empty:
            return pd.DataFrame(
                columns=[
                    "Internship", "Total_Students", "Placed_Students",
                    "Placement_Percentage", "Avg_Package_LPA",
                ]
            )

        grouped = self.df.groupby("Internship", observed=False).agg(
            Total_Students=("USN", "count"),
            Placed_Students=("Placement_Status", lambda s: int((s == "Placed").sum())),
        )
        grouped["Placement_Percentage"] = (
            grouped["Placed_Students"] / grouped["Total_Students"] * 100
        ).round(2)

        placed_pkg = (
            self.placed_students()
            .groupby("Internship", observed=False)["Package_LPA"]
            .mean()
            .rename("Avg_Package_LPA")
        )
        result = grouped.join(placed_pkg, how="left").fillna(0.0)
        result["Avg_Package_LPA"] = result["Avg_Package_LPA"].round(2)
        return result.sort_values("Placement_Percentage", ascending=False).reset_index()

    # Feature 7: Company-wise placement summary
    def company_analysis(self) -> pd.DataFrame:
        """Summarize recruiting companies by hire count and package stats (placed only)."""
        placed_df = self.placed_students()
        if placed_df.empty:
            return pd.DataFrame(
                columns=[
                    "Company", "Students_Hired", "Avg_Package_LPA",
                    "Highest_Package_LPA", "Lowest_Package_LPA",
                ]
            )

        summary = placed_df.groupby("Company").agg(
            Students_Hired=("USN", "count"),
            Avg_Package_LPA=("Package_LPA", "mean"),
            Highest_Package_LPA=("Package_LPA", "max"),
            Lowest_Package_LPA=("Package_LPA", "min"),
        )
        summary["Avg_Package_LPA"] = summary["Avg_Package_LPA"].round(2)
        summary["Highest_Package_LPA"] = summary["Highest_Package_LPA"].round(2)
        summary["Lowest_Package_LPA"] = summary["Lowest_Package_LPA"].round(2)
        return summary.sort_values(
            ["Students_Hired", "Avg_Package_LPA"], ascending=[False, False]
        ).reset_index()

    # Feature 8: Batch-wise placement summary
    def batch_analysis(self) -> pd.DataFrame:
        """Compare placement counts, percentage, and average packages across batches."""
        if self.df.empty:
            return pd.DataFrame(
                columns=[
                    "Batch", "Total_Students", "Placed_Students",
                    "Unplaced_Students", "Placement_Percentage", "Avg_Package_LPA",
                ]
            )

        grouped = self.df.groupby("Batch", observed=False).agg(
            Total_Students=("USN", "count"),
            Placed_Students=("Placement_Status", lambda s: int((s == "Placed").sum())),
        )
        grouped["Unplaced_Students"] = grouped["Total_Students"] - grouped["Placed_Students"]
        grouped["Placement_Percentage"] = (
            grouped["Placed_Students"] / grouped["Total_Students"] * 100
        ).round(2)

        placed_pkg = (
            self.placed_students()
            .groupby("Batch", observed=False)["Package_LPA"]
            .mean()
            .rename("Avg_Package_LPA")
        )
        result = grouped.join(placed_pkg, how="left").fillna(0.0)
        result["Avg_Package_LPA"] = result["Avg_Package_LPA"].round(2)
        return result.sort_index().reset_index()

    # Advanced: Correlation matrix & Department vs Batch pivot
    def correlation_matrix(self) -> pd.DataFrame:
        """Compute Pearson correlation across numerical and binary placement features."""
        if self.df.empty:
            return pd.DataFrame()
        numeric_df = pd.DataFrame(
            {
                "CGPA": self.df["CGPA"],
                "Internship_Completed": (self.df["Internship"] == "Yes").astype(int),
                "Skill_Count": self.df["Skill_Count"],
                "Placed": (self.df["Placement_Status"] == "Placed").astype(int),
                "Batch": self.df["Batch"],
            }
        )
        return numeric_df.corr().round(3)

    def department_batch_heatmap_data(self) -> pd.DataFrame:
        """Pivot table of placement percentage by Department (rows) and Batch (columns)."""
        if self.df.empty:
            return pd.DataFrame()
        pivot = (
            self.df.assign(Placed_Flag=(self.df["Placement_Status"] == "Placed").astype(int))
            .pivot_table(
                index="Department",
                columns="Batch",
                values="Placed_Flag",
                aggfunc="mean",
            )
            * 100
        )
        return pivot.round(1)
