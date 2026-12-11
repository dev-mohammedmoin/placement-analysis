"""Report export utilities for CSV summaries and Markdown placement insights."""

from pathlib import Path
import pandas as pd

from backend.analyzer import PlacementAnalyzer
from backend.data_cleaner import CleaningReport
from backend.ml_predictor import PlacementPredictor


def build_markdown_report(
    analyzer: PlacementAnalyzer,
    cleaning_report: CleaningReport | None = None,
    predictor: PlacementPredictor | None = None,
) -> str:
    """Render a comprehensive Markdown summary report from placement analyses."""
    summary = analyzer.overall_summary()
    dept_df = analyzer.department_analysis()
    cgpa_df = analyzer.cgpa_analysis()
    skills_df = analyzer.skills_analysis()
    intern_df = analyzer.internship_analysis()
    comp_df = analyzer.company_analysis()
    batch_df = analyzer.batch_analysis()

    lines = [
        "# College Placement Data Analysis Report",
        "",
        "## 1. Overall Placement & Salary Summary",
        f"- **Total Students:** {summary['total_students']}",
        f"- **Placed Students:** {summary['placed_students']}",
        f"- **Unplaced Students:** {summary['unplaced_students']}",
        f"- **Overall Placement Rate:** {summary['placement_percentage']}%",
        f"- **Average Package (Placed Only):** {summary['average_package_lpa']} LPA",
        f"- **Median Package (Placed Only):** {summary['median_package_lpa']} LPA",
        f"- **Highest Package (Placed Only):** {summary['highest_package_lpa']} LPA",
        f"- **Lowest Package (Placed Only):** {summary['lowest_package_lpa']} LPA",
        f"- **Unique Recruiting Companies:** {summary['unique_companies']}",
        "",
    ]

    if cleaning_report is not None:
        lines.extend(
            [
                "## 2. Data Cleaning Audit",
                f"- Initial rows loaded: {cleaning_report.initial_rows}",
                f"- Duplicates removed: {cleaning_report.duplicates_removed}",
                f"- Invalid rows dropped: {cleaning_report.invalid_rows_dropped}",
                f"- Missing fields normalized/filled: {cleaning_report.missing_values_filled}",
                f"- Final clean rows: {cleaning_report.final_rows}",
                "",
            ]
        )

    def _df_to_markdown(frame: pd.DataFrame) -> str:
        headers = [str(col) for col in frame.columns]
        header_row = "| " + " | ".join(headers) + " |"
        sep_row = "| " + " | ".join(["---"] * len(headers)) + " |"
        body_rows = [
            "| " + " | ".join(str(val) for val in row) + " |"
            for row in frame.itertuples(index=False, name=None)
        ]
        return "\n".join([header_row, sep_row, *body_rows])

    def _add_table(title: str, frame: pd.DataFrame, max_rows: int = 15) -> None:
        lines.append(f"## {title}")
        if frame.empty:
            lines.append("_No records available._")
        else:
            lines.append(_df_to_markdown(frame.head(max_rows)))
        lines.append("")

    _add_table("3. Department-wise Placement Summary", dept_df)
    _add_table("4. CGPA Category Analysis", cgpa_df)
    _add_table("5. Internship vs Placement Analysis", intern_df)
    _add_table("6. Top Technical Skills Analysis", skills_df, max_rows=10)
    _add_table("7. Top Recruiting Companies", comp_df, max_rows=10)
    _add_table("8. Batch-wise Placement Summary", batch_df)

    if predictor is not None and predictor.is_trained:
        _add_table("9. Machine Learning Model Comparison (Pre-Placement Features Only)", predictor.comparison_table())

    return "\n".join(lines)


def generate_all_reports(
    analyzer: PlacementAnalyzer,
    output_dir: str | Path,
    cleaning_report: CleaningReport | None = None,
    predictor: PlacementPredictor | None = None,
) -> list[Path]:
    """Export cleaned dataset, summary CSVs, and Markdown report to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    exports: dict[str, pd.DataFrame] = {
        "cleaned_placement_data.csv": analyzer.df,
        "department_summary.csv": analyzer.department_analysis(),
        "cgpa_summary.csv": analyzer.cgpa_analysis(),
        "skills_summary.csv": analyzer.skills_analysis(),
        "internship_summary.csv": analyzer.internship_analysis(),
        "company_summary.csv": analyzer.company_analysis(),
        "batch_summary.csv": analyzer.batch_analysis(),
    }

    written: list[Path] = []
    for filename, frame in exports.items():
        target = out / filename
        frame.to_csv(target, index=False)
        written.append(target)

    report_md = build_markdown_report(analyzer, cleaning_report=cleaning_report, predictor=predictor)
    md_path = out / "placement_analysis_report.md"
    md_path.write_text(report_md, encoding="utf-8")
    written.append(md_path)
    return written
