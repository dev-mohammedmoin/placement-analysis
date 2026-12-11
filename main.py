"""Console application and batch pipeline for College Placement Data Analysis."""

import argparse
from pathlib import Path
import pandas as pd

from backend.analyzer import PlacementAnalyzer
from backend.data_cleaner import (
    delete_students_by_usn,
    load_and_clean_csv,
    merge_placement_data,
    save_placement_csv,
)
from backend.data_generator import generate_placement_dataset
from backend.ml_predictor import PlacementPredictor
from backend.report_generator import generate_all_reports
from backend.roadmap_generator import RoadmapGenerator
from backend.visualizer import PlacementVisualizer


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "college_placement_data.csv"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "visualizations"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def ensure_dataset(csv_path: Path, num_records: int = 500, regenerate: bool = False) -> Path:
    """Create the synthetic dataset if missing or when regeneration is requested."""
    if regenerate or not csv_path.exists():
        generate_placement_dataset(num_records=num_records, seed=42, output_path=csv_path)
        print(f"[Dataset] Generated {num_records} synthetic records at: {csv_path}")
    return csv_path


def run_full_pipeline(
    csv_path: Path = DEFAULT_DATASET,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    verbose: bool = True,
) -> tuple[PlacementAnalyzer, PlacementPredictor]:
    """Run cleaning, all 8 analyses, ML training, chart export, and report export."""
    ensure_dataset(csv_path)
    df, cleaning_report = load_and_clean_csv(csv_path)
    analyzer = PlacementAnalyzer(df)

    predictor = PlacementPredictor(random_state=42)
    predictor.train(df)

    visualizer = PlacementVisualizer(analyzer)
    chart_paths = visualizer.save_all_charts(charts_dir)
    report_paths = generate_all_reports(
        analyzer,
        output_dir=reports_dir,
        cleaning_report=cleaning_report,
        predictor=predictor,
    )

    if verbose:
        summary = analyzer.overall_summary()
        print("\n" + "=" * 70)
        print("COLLEGE PLACEMENT DATA ANALYSIS - FULL REPORT")
        print("=" * 70)
        print(
            f"Cleaning Audit -> Loaded: {cleaning_report.initial_rows}, "
            f"Duplicates Removed: {cleaning_report.duplicates_removed}, "
            f"Invalid Dropped: {cleaning_report.invalid_rows_dropped}, "
            f"Final Rows: {cleaning_report.final_rows}"
        )
        print(
            f"\nOverall KPIs -> Total: {summary['total_students']} | "
            f"Placed: {summary['placed_students']} ({summary['placement_percentage']}%) | "
            f"Unplaced: {summary['unplaced_students']}"
        )
        print(
            f"Salary (Placed Only) -> Avg: {summary['average_package_lpa']} LPA | "
            f"Median: {summary['median_package_lpa']} LPA | "
            f"Highest: {summary['highest_package_lpa']} LPA | "
            f"Lowest: {summary['lowest_package_lpa']} LPA"
        )

        print("\n--- 1. Department-wise Placement Summary ---")
        print(analyzer.department_analysis().to_string(index=False))

        print("\n--- 2. Boolean Indexing Quick Counts ---")
        print(f"Placed Students: {len(analyzer.placed_students())}")
        print(f"Unplaced Students: {len(analyzer.unplaced_students())}")
        print(f"High CGPA (>= 8.0) Students: {len(analyzer.high_cgpa_students(8.0))}")
        print(f"Internship Completed Students: {len(analyzer.internship_students(True))}")

        print("\n--- 3. CGPA Category Analysis ---")
        print(analyzer.cgpa_analysis().to_string(index=False))

        print("\n--- 4. Top 10 Technical Skills Analysis ---")
        print(analyzer.skills_analysis().head(10).to_string(index=False))

        print("\n--- 5. Internship vs Placement ---")
        print(analyzer.internship_analysis().to_string(index=False))

        print("\n--- 6. Top 10 Recruiting Companies ---")
        print(analyzer.company_analysis().head(10).to_string(index=False))

        print("\n--- 7. Batch-wise Placement Summary ---")
        print(analyzer.batch_analysis().to_string(index=False))

        print("\n--- 8. ML Model Comparison (Pre-Placement Features Only) ---")
        print(predictor.comparison_table().to_string(index=False))

        print(f"\nSaved {len(chart_paths)} charts to: {charts_dir}")
        print(f"Saved {len(report_paths)} reports to: {reports_dir}")
        print("=" * 70)

    return analyzer, predictor


def interactive_cli(csv_path: Path = DEFAULT_DATASET) -> None:
    """Interactive menu for exploring placement data and running ML predictions."""
    ensure_dataset(csv_path)
    df, cleaning_report = load_and_clean_csv(csv_path)
    analyzer = PlacementAnalyzer(df)
    predictor = PlacementPredictor(random_state=42)
    predictor.train(df)

    menu = """
College Placement Analysis - Interactive Console
----------------------------------------------
1. View Overall Summary & Salary Stats (Placed Only)
2. Department-wise Placement Analysis
3. CGPA Category Analysis
4. Technical Skills Analysis
5. Internship vs Placement Analysis
6. Company-wise Hiring Summary
7. Batch-wise Placement Summary
8. Search / Filter Students (Boolean Indexing)
9. Predict Student Placement (ML)
10. Generate All Charts & Reports
11. Import / Upload Custom CSV File
12. Delete Student Records by USN
13. Generate Personalized Placement Roadmap
0. Exit
"""
    while True:
        print(menu)
        choice = input("Enter option (0-13): ").strip()
        if choice == "0":
            print("Goodbye!")
            break
        if choice == "1":
            print(analyzer.overall_summary())
            print("Cleaning report:", cleaning_report.to_dict())
        elif choice == "2":
            print(analyzer.department_analysis().to_string(index=False))
        elif choice == "3":
            print(analyzer.cgpa_analysis().to_string(index=False))
        elif choice == "4":
            print(analyzer.skills_analysis().to_string(index=False))
        elif choice == "5":
            print(analyzer.internship_analysis().to_string(index=False))
        elif choice == "6":
            print(analyzer.company_analysis().to_string(index=False))
        elif choice == "7":
            print(analyzer.batch_analysis().to_string(index=False))
        elif choice == "8":
            dept = input("Department (leave blank for all): ").strip().upper()
            min_cgpa_raw = input("Minimum CGPA (default 0): ").strip()
            min_cgpa = float(min_cgpa_raw) if min_cgpa_raw else 0.0
            status = input("Placement Status [Placed/Unplaced/blank]: ").strip().title()
            query = input("Search USN/Name/Skill (optional): ").strip()
            filtered = analyzer.filter_students(
                departments=[dept] if dept else None,
                min_cgpa=min_cgpa,
                placement_status=status if status in {"Placed", "Unplaced"} else None,
                search_query=query,
            )
            print(f"\nFound {len(filtered)} matching students:")
            print(filtered.head(20).to_string(index=False))
        elif choice == "9":
            dept = input("Department (CSE/AIML/ISE/ECE/ME): ").strip().upper()
            cgpa = float(input("CGPA (0-10): ").strip())
            intern = input("Internship completed? (Yes/No): ").strip().title()
            skills = input("Technical skills (comma-separated, e.g. Python, SQL): ").strip()
            model = input("Model [Logistic Regression / Decision Tree] (default Logistic Regression): ").strip()
            if not model:
                model = "Logistic Regression"
            pred = predictor.predict_student(dept, cgpa, intern, skills, model_name=model)
            print("\nPrediction Result:", pred)
            recs = analyzer.recommend_skills_for_student([s.strip() for s in skills.split(",")])
            if not recs.empty:
                print("\nRecommended Skills to Boost Placement:")
                print(recs.to_string(index=False))
        elif choice == "10":
            run_full_pipeline(csv_path=csv_path, verbose=True)
        elif choice == "11":
            import_path = Path(input("Path to CSV file to import: ").strip().strip('"'))
            if not import_path.exists():
                print(f"File not found: {import_path}")
                continue
            mode = input("Mode [replace/append] (default append): ").strip().lower() or "append"
            new_raw = pd.read_csv(import_path)
            df, cleaning_report = merge_placement_data(df, new_raw, mode=mode)
            save_placement_csv(df, csv_path)
            analyzer = PlacementAnalyzer(df)
            if len(df) >= 20 and df["Placement_Status"].nunique() >= 2:
                predictor.train(df)
            print(f"Imported '{import_path.name}' ({mode} mode). Active records: {len(df)}")
        elif choice == "12":
            usn_input = input("Enter USN(s) to delete (comma-separated): ").strip()
            usns = [u.strip() for u in usn_input.split(",") if u.strip()]
            df, deleted_count = delete_students_by_usn(df, usns)
            if deleted_count > 0:
                save_placement_csv(df, csv_path)
                analyzer = PlacementAnalyzer(df)
                if len(df) >= 20 and df["Placement_Status"].nunique() >= 2:
                    predictor.train(df)
            print(f"Deleted {deleted_count} record(s). Remaining records: {len(df)}")
        elif choice == "13":
            target_usn = input("Enter student USN: ").strip().upper()
            matched = df[df["USN"] == target_usn]
            if matched.empty:
                print(f"No student found with USN '{target_usn}'.")
            else:
                roadmap = RoadmapGenerator(analyzer, predictor).generate_for_student_row(matched.iloc[0])
                print("\n" + roadmap.to_markdown())
        else:
            print("Invalid option. Please choose 0-13.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="College Placement Data Analysis CLI")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to placement CSV dataset")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate synthetic 500-student CSV dataset")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive CLI menu")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensure_dataset(args.data, regenerate=args.regenerate)
    if args.interactive:
        interactive_cli(args.data)
    else:
        run_full_pipeline(csv_path=args.data, verbose=True)
