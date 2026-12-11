# College Placement Data Analysis Using Python

An end-to-end Python analytics and machine learning application that inspects college placement records across departments, academic performance (CGPA), technical skills, internships, recruiting companies, and graduation batches.

## Project Structure

```text
project/
├── backend/
│   ├── __init__.py
│   ├── data_generator.py     # Generates synthetic 500-student CSV dataset
│   ├── data_cleaner.py       # Data validation, cleaning, normalization, and enrichment
│   ├── analyzer.py           # All 8 analytical modules, Boolean indexing, correlations
│   ├── visualizer.py         # Matplotlib & Seaborn chart suite
│   ├── ml_predictor.py       # Leakage-free Logistic Regression & Decision Tree models
│   └── report_generator.py   # Exports summary CSVs and Markdown insights report
├── tests/
│   └── test_backend.py       # Automated pytest suite
├── visualizations/           # Generated PNG charts (created on run)
├── reports/                  # Generated CSV summaries & Markdown report (created on run)
├── college_placement_data.csv# 500-student placement dataset (created/used automatically)
├── main.py                   # Console application & batch report pipeline
├── app.py                    # Interactive Streamlit web dashboard
├── requirements.txt          # Python dependencies
└── README.md
```

## Implemented Features

1. **Data Cleaning & Preprocessing**: Removes duplicate USNs, normalizes categorical labels (`Department`, `Internship`, `Placement_Status`), validates numeric bounds, handles missing values, and enriches records with `CGPA_Category` and `Skill_Count`.
2. **Department-wise Placement %**: Compares total, placed, unplaced, placement percentage, and salary packages across `CSE`, `AIML`, `ISE`, `ECE`, and `ME`.
3. **Salary Package Analysis (Placed Only)**: Computes highest, lowest, average, median, and standard deviation strictly on placed students (excluding unplaced records).
4. **Boolean Indexing & Filtering**: Filters placed/unplaced students, high CGPA (`>= 8.0`), internship status, and free-text USN/Name/Skill search.
5. **CGPA vs Placement Analysis**: Evaluates placement percentages across `Excellent`, `Very Good`, `Good`, `Average`, and `Below Average` bands.
6. **Technical Skills Analysis**: Measures both skill frequency among placed students and placement success rate per skill, plus skill recommendations.
7. **Internship Impact Analysis**: Compares placement outcomes for students with and without internships.
8. **Company & Batch Summaries**: Ranks top recruiting companies with package stats and compares placement trends across graduation batches (`2025`–`2028`).
9. **ML Placement Predictor**: Compares Logistic Regression and Decision Tree classifiers using strictly pre-placement features (`CGPA`, `Internship`, `Skill_Count`, `Department`).

## Setup & Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full console analysis pipeline (generates dataset, charts, and reports):

```bash
.\.venv\Scripts\python.exe main.py
```

Run the interactive console menu:

```bash
.\.venv\Scripts\python.exe main.py --interactive
```

Launch the Streamlit web dashboard:

```bash
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Run automated tests:

```bash
.\.venv\Scripts\python.exe -m pytest -v
```
