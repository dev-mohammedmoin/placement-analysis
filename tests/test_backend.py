"""Automated tests for the College Placement Data Analysis backend."""

from pathlib import Path
import pandas as pd
import pytest

from backend.analyzer import PlacementAnalyzer
from backend.data_cleaner import (
    REQUIRED_COLUMNS,
    clean_placement_data,
    delete_students_by_usn,
    load_and_clean_csv,
    merge_placement_data,
    save_placement_csv,
)
from backend.data_generator import generate_placement_dataset
from backend.ml_predictor import PlacementPredictor
from backend.report_generator import generate_all_reports
from backend.roadmap_generator import RoadmapGenerator, load_progress_store, save_progress_store
from backend.visualizer import PlacementVisualizer


def test_generate_dataset_schema_and_size(tmp_path: Path) -> None:
    out_csv = tmp_path / "sample.csv"
    df = generate_placement_dataset(num_records=500, seed=42, output_path=out_csv)
    assert out_csv.exists()
    assert len(df) == 500
    assert list(df.columns) == REQUIRED_COLUMNS
    assert df["USN"].is_unique
    assert set(df["Placement_Status"].unique()) == {"Placed", "Unplaced"}


def test_clean_placement_data_handles_duplicates_missing_and_normalization() -> None:
    raw = pd.DataFrame(
        [
            {
                "USN": " 1tj23ai001 ",
                "Name": " Rahul ",
                "Department": "aiml",
                "CGPA": 8.5,
                "Technical_Skills": "Python, SQL",
                "Internship": "yes",
                "Company": "Infosys",
                "Package_LPA": 8.0,
                "Placement_Status": "placed",
                "Batch": 2027,
            },
            {
                # Duplicate USN should be dropped
                "USN": "1TJ23AI001",
                "Name": "Rahul Duplicate",
                "Department": "AIML",
                "CGPA": 8.5,
                "Technical_Skills": "Python",
                "Internship": "Yes",
                "Company": "TCS",
                "Package_LPA": 5.0,
                "Placement_Status": "Placed",
                "Batch": 2027,
            },
            {
                # Unplaced student with non-zero package should be normalized to 0.0 and None
                "USN": "1TJ23EC002",
                "Name": None,
                "Department": "ece",
                "CGPA": 6.5,
                "Technical_Skills": "",
                "Internship": "no",
                "Company": "SomeCompany",
                "Package_LPA": 99.0,
                "Placement_Status": "unplaced",
                "Batch": 2027,
            },
            {
                # Invalid CGPA (>10) should be dropped
                "USN": "1TJ23CS003",
                "Name": "Invalid",
                "Department": "CSE",
                "CGPA": 12.4,
                "Technical_Skills": "Java",
                "Internship": "Yes",
                "Company": "Wipro",
                "Package_LPA": 4.0,
                "Placement_Status": "Placed",
                "Batch": 2027,
            },
        ]
    )

    clean_df, report = clean_placement_data(raw)
    assert report.initial_rows == 4
    assert report.invalid_rows_dropped == 1
    assert report.duplicates_removed == 1
    assert report.final_rows == 2

    row0 = clean_df.iloc[0]
    assert row0["USN"] == "1TJ23AI001"
    assert row0["Department"] == "AIML"
    assert row0["Placement_Status"] == "Placed"
    assert row0["CGPA_Category"] == "Very Good"
    assert row0["Skill_Count"] == 2

    row1 = clean_df.iloc[1]
    assert row1["Name"] == "Unknown"
    assert row1["Technical_Skills"] == "None"
    assert row1["Skill_Count"] == 0
    assert row1["Company"] == "None"
    assert row1["Package_LPA"] == 0.0


def test_salary_excludes_unplaced_students_and_boolean_indexing() -> None:
    raw = pd.DataFrame(
        [
            {
                "USN": "001", "Name": "A", "Department": "AIML", "CGPA": 9.1,
                "Technical_Skills": "Python, ML", "Internship": "Yes",
                "Company": "Amazon", "Package_LPA": 12.0, "Placement_Status": "Placed", "Batch": 2026,
            },
            {
                "USN": "002", "Name": "B", "Department": "CSE", "CGPA": 7.5,
                "Technical_Skills": "Python, SQL", "Internship": "No",
                "Company": "Infosys", "Package_LPA": 6.0, "Placement_Status": "Placed", "Batch": 2026,
            },
            {
                "USN": "003", "Name": "C", "Department": "ECE", "CGPA": 6.2,
                "Technical_Skills": "C++", "Internship": "No",
                "Company": "None", "Package_LPA": 0.0, "Placement_Status": "Unplaced", "Batch": 2026,
            },
        ]
    )
    clean_df, _ = clean_placement_data(raw)
    analyzer = PlacementAnalyzer(clean_df)

    salary = analyzer.salary_analysis()
    assert salary["count"] == 2
    assert salary["highest_lpa"] == 12.0
    assert salary["lowest_lpa"] == 6.0
    assert salary["average_lpa"] == 9.0  # (12 + 6) / 2, NOT / 3

    assert len(analyzer.placed_students()) == 2
    assert len(analyzer.unplaced_students()) == 1
    assert len(analyzer.high_cgpa_students(8.0)) == 1
    assert len(analyzer.internship_students(True)) == 1

    skills_df = analyzer.skills_analysis()
    python_row = skills_df[skills_df["Skill"] == "Python"].iloc[0]
    assert python_row["Total_Students"] == 2
    assert python_row["Placed_Students"] == 2
    assert python_row["Placement_Rate"] == 100.0


def test_ml_predictor_and_exports_end_to_end(tmp_path: Path) -> None:
    raw_df = generate_placement_dataset(num_records=120, seed=7)
    clean_df, clean_report = clean_placement_data(raw_df)
    analyzer = PlacementAnalyzer(clean_df)

    predictor = PlacementPredictor(random_state=7)
    evals = predictor.train(clean_df)
    assert set(evals.keys()) == {"Logistic Regression", "Decision Tree"}
    assert 0.0 <= evals["Logistic Regression"].accuracy <= 100.0

    pred = predictor.predict_student(
        department="AIML",
        cgpa=8.9,
        internship="Yes",
        technical_skills=["Python", "Machine Learning", "SQL"],
    )
    assert pred["predicted_status"] in {"Placed", "Unplaced"}
    assert 0.0 <= pred["placement_probability"] <= 100.0

    charts = PlacementVisualizer(analyzer).save_all_charts(tmp_path / "charts")
    assert len(charts) == 9
    assert all(p.exists() and p.stat().st_size > 0 for p in charts)

    reports = generate_all_reports(
        analyzer,
        output_dir=tmp_path / "reports",
        cleaning_report=clean_report,
        predictor=predictor,
    )
    assert len(reports) == 8
    assert all(p.exists() and p.stat().st_size > 0 for p in reports)


def test_upload_merge_delete_and_persist_csv(tmp_path: Path) -> None:
    base_raw = pd.DataFrame(
        [
            {
                "USN": "1TJ23AI001", "Name": "Rahul", "Department": "AIML", "CGPA": 8.5,
                "Technical_Skills": "Python, SQL", "Internship": "Yes",
                "Company": "Infosys", "Package_LPA": 6.5, "Placement_Status": "Placed", "Batch": 2028,
            },
            {
                "USN": "1TJ23CS002", "Name": "Aman", "Department": "CSE", "CGPA": 7.1,
                "Technical_Skills": "Java, SQL", "Internship": "No",
                "Company": "None", "Package_LPA": 0.0, "Placement_Status": "Unplaced", "Batch": 2028,
            },
        ]
    )
    base_clean, _ = clean_placement_data(base_raw)

    uploaded_raw = pd.DataFrame(
        [
            {
                "USN": "1TJ23IS003", "Name": "Priya", "Department": "ISE", "CGPA": 9.0,
                "Technical_Skills": "Python, ML", "Internship": "Yes",
                "Company": "Amazon", "Package_LPA": 18.0, "Placement_Status": "Placed", "Batch": 2028,
            }
        ]
    )
    appended_df, _ = merge_placement_data(base_clean, uploaded_raw, mode="append")
    assert len(appended_df) == 3

    replaced_df, _ = merge_placement_data(base_clean, uploaded_raw, mode="replace")
    assert len(replaced_df) == 1
    assert replaced_df.iloc[0]["USN"] == "1TJ23IS003"

    after_del_df, deleted_count = delete_students_by_usn(appended_df, ["1tj23cs002"])
    assert deleted_count == 1
    assert len(after_del_df) == 2
    assert "1TJ23CS002" not in set(after_del_df["USN"])

    saved_path = save_placement_csv(after_del_df, tmp_path / "saved.csv")
    reloaded_df, _ = load_and_clean_csv(saved_path)
    assert len(reloaded_df) == 2
    assert list(pd.read_csv(saved_path).columns) == REQUIRED_COLUMNS


def test_personalized_roadmap_generator_and_progress_store(tmp_path: Path) -> None:
    raw_df = generate_placement_dataset(num_records=120, seed=11)
    clean_df, _ = clean_placement_data(raw_df)
    analyzer = PlacementAnalyzer(clean_df)
    predictor = PlacementPredictor(random_state=11)
    predictor.train(clean_df)

    generator = RoadmapGenerator(analyzer, predictor)
    roadmap = generator.generate_for_profile(
        usn="1TJ24AI099",
        name="Test Student",
        department="AIML",
        batch=2028,
        cgpa=6.4,
        internship="No",
        technical_skills="HTML, CSS",
        completed_task_ids={"W1", "W2"},
    )

    assert roadmap.usn == "1TJ24AI099"
    assert 0.0 <= roadmap.current_probability <= 100.0
    assert roadmap.projected_probability >= roadmap.current_probability
    assert len(roadmap.suggested_skills) > 0
    assert any("Internship experience" in item for item in roadmap.suggested_improvements)
    assert len(roadmap.weekly_roadmap) == 6
    assert sum(1 for t in roadmap.weekly_roadmap if t.completed) == 2
    assert roadmap.llm_used is False
    assert "Personalized Placement Roadmap" in roadmap.to_markdown()

    progress_file = tmp_path / "roadmap_progress.json"
    save_progress_store(progress_file, {"1TJ24AI099": ["W1", "W2", "W3"]})
    loaded = load_progress_store(progress_file)
    assert loaded == {"1TJ24AI099": ["W1", "W2", "W3"]}
