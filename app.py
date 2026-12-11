"""Streamlit interactive dashboard for College Placement Data Analysis."""

from pathlib import Path
import html
import pandas as pd
import streamlit as st

from backend.analyzer import PlacementAnalyzer
from backend.data_cleaner import (
    REQUIRED_COLUMNS,
    clean_placement_data,
    delete_students_by_usn,
    load_and_clean_csv,
    merge_placement_data,
    save_placement_csv,
)
from backend.data_generator import DEPARTMENTS, generate_placement_dataset
from backend.ml_predictor import PlacementPredictor
from backend.report_generator import build_markdown_report, generate_all_reports
from backend.roadmap_generator import (
    RoadmapGenerator,
    load_progress_store,
    save_progress_store,
)
from backend.visualizer import PlacementVisualizer


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = PROJECT_ROOT / "college_placement_data.csv"
CHARTS_DIR = PROJECT_ROOT / "visualizations"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROGRESS_JSON = REPORTS_DIR / "roadmap_progress.json"


st.set_page_config(
    page_title="College Placement Analytics & Roadmap Studio",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
/* Global canvas & typography */
.stApp {
    background: linear-gradient(180deg, #F8FAFC 0%, #EFF6FF 100%);
    color: #0F172A;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E1B4B 0%, #1E293B 100%);
    color: #F8FAFC;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] .stMarkdown {
    color: #E2E8F0 !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] input {
    color: #0F172A !important;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #1E1B4B 0%, #4338CA 52%, #0D9488 100%);
    padding: 1.5rem 1.85rem;
    border-radius: 16px;
    color: #FFFFFF;
    box-shadow: 0 10px 28px rgba(30, 27, 75, 0.18);
    margin-bottom: 1.2rem;
    border: 1px solid rgba(255, 255, 255, 0.15);
}
.hero-banner h1 {
    margin: 0;
    font-size: 1.95rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF;
}
.hero-banner p {
    margin: 0.45rem 0 0.8rem 0;
    font-size: 0.98rem;
    color: #E0E7FF;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #FFFFFF;
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}

/* Metric KPI cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #4F46E5;
    border-radius: 14px;
    padding: 0.9rem 1rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}
div[data-testid="stMetric"] label {
    color: #475569 !important;
    font-weight: 600 !important;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #1E1B4B !important;
    font-weight: 800 !important;
}

/* Tab bar styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: #FFFFFF;
    padding: 0.4rem;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 0.45rem 0.9rem;
    font-weight: 600;
    color: #475569;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #4F46E5 0%, #0D9488 100%) !important;
    color: #FFFFFF !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid #C7D2FE;
    transition: all 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #4F46E5;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.18);
}

/* Roadmap cards & skill pills */
.roadmap-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #4F46E5;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.85rem;
}
.skill-chip {
    display: inline-block;
    background: #EEF2FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 700;
    margin: 0.2rem 0.35rem 0.2rem 0;
}
.skill-chip-teal {
    background: #CCFBF1;
    color: #115E59;
    border-color: #99F6E4;
}
.tier-badge {
    display: inline-block;
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
}
.tier-high { background: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
.tier-mid { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.tier-low { background: #FFE4E6; color: #9F1239; border: 1px solid #FDA4AF; }
</style>
"""


def _read_uploaded_dataframe(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.lower().endswith(".xlsx"):
        return pd.read_excel(uploaded_file)
    return pd.read_csv(uploaded_file)


def _init_session_state() -> None:
    if "active_df" not in st.session_state:
        if not DEFAULT_CSV.exists():
            generate_placement_dataset(num_records=500, seed=42, output_path=DEFAULT_CSV)
        clean_df, cleaning_report = load_and_clean_csv(DEFAULT_CSV)
        st.session_state["active_df"] = clean_df
        st.session_state["cleaning_report"] = cleaning_report
    if "roadmap_progress" not in st.session_state:
        st.session_state["roadmap_progress"] = load_progress_store(PROGRESS_JSON)
    if "data_notice" not in st.session_state:
        st.session_state["data_notice"] = None


def _apply_uploaded_file(uploaded_file, mode: str, auto_save: bool, token_key: str) -> None:
    if uploaded_file is None:
        st.session_state[token_key] = None
        return

    file_token = (uploaded_file.name, uploaded_file.size, mode)
    if st.session_state.get(token_key) == file_token:
        return

    raw_df = _read_uploaded_dataframe(uploaded_file)
    merge_mode = "replace" if mode.startswith("Replace") else "append"
    updated_df, report = merge_placement_data(
        st.session_state["active_df"],
        raw_df,
        mode=merge_mode,
    )
    st.session_state["active_df"] = updated_df
    st.session_state["cleaning_report"] = report
    st.session_state[token_key] = file_token

    if auto_save:
        save_placement_csv(updated_df, DEFAULT_CSV)
        st.session_state["data_notice"] = (
            f"Loaded '{uploaded_file.name}' ({merge_mode} mode) -> {len(updated_df)} active records "
            f"and saved to {DEFAULT_CSV.name}."
        )
    else:
        st.session_state["data_notice"] = (
            f"Loaded '{uploaded_file.name}' ({merge_mode} mode) -> {len(updated_df)} active records (unsaved)."
        )
    st.rerun()


def _delete_students(usns_to_delete: list[str], auto_save: bool) -> None:
    if not usns_to_delete:
        return
    updated_df, deleted_count = delete_students_by_usn(st.session_state["active_df"], usns_to_delete)
    if deleted_count == 0:
        return

    cleaned_df, report = clean_placement_data(
        updated_df[[col for col in REQUIRED_COLUMNS if col in updated_df.columns]]
    )
    st.session_state["active_df"] = cleaned_df
    st.session_state["cleaning_report"] = report

    if auto_save:
        save_placement_csv(cleaned_df, DEFAULT_CSV)
        st.session_state["data_notice"] = (
            f"Deleted {deleted_count} student record(s) and updated {DEFAULT_CSV.name}. "
            f"Remaining records: {len(cleaned_df)}."
        )
    else:
        st.session_state["data_notice"] = (
            f"Deleted {deleted_count} student record(s) from session. Remaining records: {len(cleaned_df)}."
        )
    st.rerun()


@st.cache_resource
def train_predictor(df: pd.DataFrame) -> PlacementPredictor:
    predictor = PlacementPredictor(random_state=42)
    predictor.train(df)
    return predictor


def main() -> None:
    _init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎓 College Placement Analytics &amp; Personalized Roadmap Studio</h1>
            <p>
                End-to-end campus placement intelligence combining Pandas &amp; NumPy EDA,
                Seaborn visual analytics, ML placement forecasting, and individualized student roadmaps.
            </p>
            <div class="hero-badges">
                <span class="hero-badge">📊 8 Core Placement Analyses</span>
                <span class="hero-badge">🤖 Logistic Regression &amp; Decision Tree</span>
                <span class="hero-badge">🧭 Personalized Weekly Roadmap</span>
                <span class="hero-badge">🗂️ CSV Upload &amp; Record Management</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("data_notice"):
        st.success(st.session_state["data_notice"])
        st.session_state["data_notice"] = None

    # Sidebar: Dataset source, auto-save, reset, and interactive filters
    st.sidebar.header("1. Dataset & CSV Upload")
    auto_save = st.sidebar.checkbox(
        "Save uploads & deletions to college_placement_data.csv",
        value=True,
        help="When checked, uploading a CSV or deleting records updates college_placement_data.csv on disk.",
    )
    sidebar_upload_mode = st.sidebar.radio(
        "Upload mode",
        options=["Replace current dataset", "Append / merge by USN"],
        key="sidebar_upload_mode",
    )
    sidebar_file = st.sidebar.file_uploader(
        "Upload your own CSV or Excel file",
        type=["csv", "xlsx"],
        key="sidebar_uploader",
        help="Upload a custom placement file matching the required columns.",
    )

    try:
        _apply_uploaded_file(sidebar_file, sidebar_upload_mode, auto_save, "last_token_sidebar")
    except Exception as exc:
        st.sidebar.error(f"Upload failed: {exc}")

    if st.sidebar.button("🔄 Reset to 500 Default Records", key="sidebar_reset_btn"):
        generate_placement_dataset(num_records=500, seed=42, output_path=DEFAULT_CSV)
        clean_df, report = load_and_clean_csv(DEFAULT_CSV)
        st.session_state["active_df"] = clean_df
        st.session_state["cleaning_report"] = report
        st.session_state["last_token_sidebar"] = None
        st.session_state["last_token_tab"] = None
        st.session_state["data_notice"] = "Reset dataset to 500 default synthetic student records."
        st.rerun()

    clean_df: pd.DataFrame = st.session_state["active_df"]
    cleaning_report = st.session_state["cleaning_report"]

    with st.sidebar.expander("Data Cleaning Audit", expanded=False):
        st.write(f"Initial rows: **{cleaning_report.initial_rows}**")
        st.write(f"Duplicates removed: **{cleaning_report.duplicates_removed}**")
        st.write(f"Invalid rows dropped: **{cleaning_report.invalid_rows_dropped}**")
        st.write(f"Missing fields filled: **{cleaning_report.missing_values_filled}**")
        st.write(f"Clean rows active: **{cleaning_report.final_rows}**")

    st.sidebar.header("2. Filter Records")
    all_depts = sorted(clean_df["Department"].unique().tolist()) if not clean_df.empty else []
    all_batches = sorted(clean_df["Batch"].unique().tolist()) if not clean_df.empty else []

    selected_depts = st.sidebar.multiselect("Department", options=all_depts, default=all_depts)
    selected_batches = st.sidebar.multiselect("Graduation Batch", options=all_batches, default=all_batches)
    cgpa_range = st.sidebar.slider("CGPA Range", min_value=0.0, max_value=10.0, value=(0.0, 10.0), step=0.1)
    intern_filter = st.sidebar.selectbox("Internship Status", options=["All", "Yes", "No"])
    status_filter = st.sidebar.selectbox("Placement Status", options=["All", "Placed", "Unplaced"])
    search_query = st.sidebar.text_input("Search (USN, Name, Company, Skill)", placeholder="e.g. Rahul or Python")

    base_analyzer = PlacementAnalyzer(clean_df)
    filtered_df = base_analyzer.filter_students(
        departments=selected_depts,
        batches=selected_batches,
        min_cgpa=cgpa_range[0],
        max_cgpa=cgpa_range[1],
        internship=None if intern_filter == "All" else intern_filter,
        placement_status=None if status_filter == "All" else status_filter,
        search_query=search_query,
    )

    analyzer = PlacementAnalyzer(filtered_df)
    visualizer = PlacementVisualizer(analyzer)
    summary = analyzer.overall_summary()

    # Headline KPI metrics
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("Total Students", f"{summary['total_students']}")
    kpi2.metric("Placed Students", f"{summary['placed_students']}", f"{summary['placement_percentage']}%")
    kpi3.metric("Unplaced Students", f"{summary['unplaced_students']}")
    kpi4.metric("Avg Package (Placed Only)", f"{summary['average_package_lpa']} LPA")
    kpi5.metric("Highest Package", f"{summary['highest_package_lpa']} LPA")

    st.divider()

    (
        tab_overview,
        tab_roadmap,
        tab_salary,
        tab_cgpa,
        tab_skills,
        tab_students,
        tab_manage,
        tab_ml,
        tab_reports,
    ) = st.tabs(
        [
            "📊 Overview & Departments",
            "🧭 Personalized Roadmap",
            "💰 Salary & Companies",
            "📈 CGPA & Internships",
            "🛠️ Technical Skills",
            "🔍 Student Explorer",
            "🗂️ Upload & Delete Records",
            "🤖 ML Placement Predictor",
            "📥 Export Reports",
        ]
    )

    with tab_overview:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.pyplot(visualizer.plot_department_placement(), width="stretch")
        with col2:
            st.pyplot(visualizer.plot_placement_pie(), width="stretch")

        st.subheader("Department-wise Placement Summary")
        st.dataframe(analyzer.department_analysis(), width="stretch", hide_index=True)

        st.subheader("Batch-wise Placement Trend")
        b_col1, b_col2 = st.columns([3, 2])
        with b_col1:
            st.pyplot(visualizer.plot_batch_trend(), width="stretch")
        with b_col2:
            st.dataframe(analyzer.batch_analysis(), width="stretch", hide_index=True)

    with tab_roadmap:
        st.subheader("Personalized Placement Roadmap Generator")
        st.caption(
            "Combines ML placement probability forecasting, cohort rule-engine diagnostics, "
            "a structured 6-week learning roadmap, interactive progress tracking, and optional LLM mentor coaching."
        )

        if len(clean_df) < 20 or clean_df["Placement_Status"].nunique() < 2:
            st.warning("Need at least 20 records with both Placed and Unplaced students to generate ML roadmaps.")
        else:
            rm_predictor = train_predictor(clean_df)
            rm_generator = RoadmapGenerator(base_analyzer, rm_predictor)

            cfg_col1, cfg_col2, cfg_col3 = st.columns([1.4, 1.2, 1.4])
            profile_mode = cfg_col1.radio(
                "Select Target Student",
                options=["Choose Existing Student", "Custom Student Profile"],
                horizontal=True,
                key="roadmap_profile_mode",
            )
            rm_model = cfg_col2.selectbox(
                "ML Scoring Model",
                options=["Logistic Regression", "Decision Tree"],
                key="roadmap_model_select",
            )
            with cfg_col3.expander("Optional LLM Coaching (OpenAI)", expanded=False):
                llm_key = st.text_input(
                    "OpenAI API Key (optional)",
                    type="password",
                    placeholder="Leave blank for offline ML + Rule Engine summary",
                    key="roadmap_llm_key",
                )

            if profile_mode == "Choose Existing Student":
                # Show unplaced students first so evaluators immediately see actionable improvement plans
                sorted_students = clean_df.sort_values(
                    by=["Placement_Status", "CGPA"], ascending=[False, True]
                )
                student_options = {
                    f"{r.USN} — {r.Name} ({r.Department}, CGPA {r.CGPA}, {r.Placement_Status})": r.USN
                    for r in sorted_students.itertuples(index=False)
                }
                chosen_label = st.selectbox(
                    "Pick a student to inspect & track",
                    options=list(student_options.keys()),
                    key="roadmap_student_select",
                )
                chosen_usn = student_options[chosen_label]
                student_row = clean_df[clean_df["USN"] == chosen_usn].iloc[0]
                completed_ids = set(st.session_state["roadmap_progress"].get(chosen_usn, []))
                roadmap = rm_generator.generate_for_student_row(
                    student_row,
                    model_name=rm_model,
                    completed_task_ids=completed_ids,
                    llm_api_key=llm_key,
                )
            else:
                available_skills = base_analyzer.skills_analysis()["Skill"].tolist() or [
                    "Python", "SQL", "Java", "C++", "Machine Learning", "Data Science", "HTML", "CSS", "JavaScript"
                ]
                with st.form("custom_roadmap_form"):
                    c_a, c_b, c_c, c_d = st.columns(4)
                    c_name = c_a.text_input("Student Name", value="Ananya Sharma")
                    c_dept = c_b.selectbox("Department", options=sorted(set(all_depts + DEPARTMENTS)))
                    c_batch = c_c.selectbox("Batch", options=sorted(set(all_batches + [2025, 2026, 2027, 2028])))
                    c_cgpa = c_d.number_input("CGPA", min_value=0.0, max_value=10.0, value=6.8, step=0.1)
                    c_e, c_f = st.columns([1, 2])
                    c_intern = c_e.selectbox("Internship Completed?", options=["No", "Yes"])
                    c_skills = c_f.multiselect(
                        "Current Technical Skills",
                        options=available_skills,
                        default=[s for s in ["HTML", "CSS"] if s in available_skills],
                    )
                    st.form_submit_button("Generate Custom Roadmap")

                custom_usn = f"CUSTOM_{c_name.strip().upper().replace(' ', '_') or 'STUDENT'}"
                completed_ids = set(st.session_state["roadmap_progress"].get(custom_usn, []))
                roadmap = rm_generator.generate_for_profile(
                    usn=custom_usn,
                    name=c_name.strip() or "Student",
                    department=c_dept,
                    batch=int(c_batch),
                    cgpa=float(c_cgpa),
                    internship=c_intern,
                    technical_skills=c_skills,
                    placement_status="Target Profile",
                    model_name=rm_model,
                    completed_task_ids=completed_ids,
                    llm_api_key=llm_key,
                )

            # Tier badge & executive snapshot
            tier_class = (
                "tier-high"
                if roadmap.current_probability >= 75
                else ("tier-mid" if roadmap.current_probability >= 50 else "tier-low")
            )
            owned_skills_html = "".join(
                f'<span class="skill-chip">{html.escape(s)}</span>'
                for s in (roadmap.current_skills or ["None recorded"])
            )
            suggested_skills_html = "".join(
                f'<span class="skill-chip skill-chip-teal">+ {html.escape(s["Skill"])} ({s["Placement_Rate"]:.1f}%)</span>'
                for s in roadmap.suggested_skills
            )

            st.markdown(
                f"""
                <div class="roadmap-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div>
                            <h3 style="margin:0; color:#1E1B4B;">{html.escape(roadmap.name)} ({html.escape(roadmap.usn)})</h3>
                            <span style="color:#475569; font-size:0.92rem;">
                                {html.escape(roadmap.department)} • Batch {roadmap.batch} • CGPA {roadmap.cgpa} • Internship: {html.escape(roadmap.internship)}
                            </span>
                        </div>
                        <span class="tier-badge {tier_class}">{html.escape(roadmap.readiness_tier)}</span>
                    </div>
                    <div style="margin-top:0.75rem;">
                        <strong style="color:#334155;">Current Skills:</strong> {owned_skills_html}<br/>
                        <strong style="color:#0F766E;">Suggested Skills:</strong> {suggested_skills_html or '<span class="skill-chip skill-chip-teal">Core coverage complete</span>'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            completed_count = sum(1 for t in roadmap.weekly_roadmap if t.completed)
            total_tasks = len(roadmap.weekly_roadmap)
            progress_ratio = completed_count / total_tasks if total_tasks else 0.0

            rm_m1, rm_m2, rm_m3, rm_m4 = st.columns(4)
            rm_m1.metric("Current Placement Probability", f"{roadmap.current_probability:.1f}%")
            rm_m2.metric(
                "Projected After Roadmap",
                f"{roadmap.projected_probability:.1f}%",
                f"+{roadmap.probability_gain:.1f}%",
            )
            rm_m3.metric("Milestones Completed", f"{completed_count} / {total_tasks}")
            rm_m4.metric("Roadmap Progress", f"{round(progress_ratio * 100)}%")

            st.progress(progress_ratio, text=f"Completion Progress: {completed_count}/{total_tasks} weekly milestones")

            imp_col, coach_col = st.columns([1.2, 1.3])
            with imp_col:
                st.markdown("#### Actionable Improvement Plan")
                for imp in roadmap.suggested_improvements:
                    st.markdown(f"- {imp}")
            with coach_col:
                mode_tag = "LLM-Enhanced Coach" if roadmap.llm_used else "ML + Rule Engine Coach"
                st.markdown(f"#### Mentor Summary ({mode_tag})")
                st.info(roadmap.mentor_summary)

            st.markdown("#### Weekly Learning Roadmap & Progress Tracker")
            roadmap_df = pd.DataFrame([t.to_dict() for t in roadmap.weekly_roadmap])
            roadmap_df = roadmap_df.rename(
                columns={
                    "task_id": "ID",
                    "week": "Week",
                    "focus_area": "Focus Area",
                    "action_item": "Action Plan",
                    "target_outcome": "Target Outcome",
                    "priority": "Priority",
                    "completed": "Completed",
                }
            )
            edited_roadmap = st.data_editor(
                roadmap_df,
                width="stretch",
                hide_index=True,
                disabled=["ID", "Week", "Focus Area", "Action Plan", "Target Outcome", "Priority"],
                column_config={
                    "Completed": st.column_config.CheckboxColumn(
                        "Completed",
                        help="Check off milestones as the student completes them.",
                    )
                },
                key=f"roadmap_editor_{roadmap.usn}",
            )

            btn_save_col, btn_dl_col = st.columns(2)
            if btn_save_col.button("💾 Save Student Roadmap Progress", key=f"save_rm_{roadmap.usn}"):
                done_ids_updated = edited_roadmap.loc[edited_roadmap["Completed"], "ID"].tolist()
                st.session_state["roadmap_progress"][roadmap.usn] = done_ids_updated
                save_progress_store(PROGRESS_JSON, st.session_state["roadmap_progress"])
                st.success(
                    f"Saved progress for {roadmap.usn}: {len(done_ids_updated)}/{total_tasks} milestones completed."
                )
                st.rerun()

            btn_dl_col.download_button(
                label="📄 Download Personalized Roadmap (.md)",
                data=roadmap.to_markdown().encode("utf-8"),
                file_name=f"roadmap_{roadmap.usn}.md",
                mime="text/markdown",
            )

    with tab_salary:
        st.info("Note: Salary statistics are calculated strictly for **Placed** students only (unplaced records are excluded).")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Average Package", f"{summary['average_package_lpa']} LPA")
        s2.metric("Median Package", f"{summary['median_package_lpa']} LPA")
        s3.metric("Highest Package", f"{summary['highest_package_lpa']} LPA")
        s4.metric("Lowest Package", f"{summary['lowest_package_lpa']} LPA")

        st.pyplot(visualizer.plot_salary_distribution(), width="stretch")

        st.subheader("Company-wise Recruitment Summary")
        st.pyplot(visualizer.plot_company_summary(), width="stretch")
        st.dataframe(analyzer.company_analysis(), width="stretch", hide_index=True)

    with tab_cgpa:
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(visualizer.plot_cgpa_vs_placement(), width="stretch")
            st.dataframe(analyzer.cgpa_analysis(), width="stretch", hide_index=True)
        with c2:
            st.pyplot(visualizer.plot_internship_vs_placement(), width="stretch")
            st.dataframe(analyzer.internship_analysis(), width="stretch", hide_index=True)

        st.subheader("Correlation & Department-Batch Heatmaps")
        st.pyplot(visualizer.plot_correlation_heatmap(), width="stretch")

    with tab_skills:
        st.markdown(
            "Comparing **placed student frequency** alongside **placement success rate** "
            "(Placed with skill / Total with skill) gives an accurate view of skill demand."
        )
        st.pyplot(visualizer.plot_skills_analysis(top_n=10), width="stretch")
        st.dataframe(analyzer.skills_analysis(), width="stretch", hide_index=True)

    with tab_students:
        st.subheader("Boolean Indexing & Student Records")
        quick_view = st.radio(
            "Quick Boolean Filter",
            options=[
                "Current Filtered Records",
                "Placed Students Only",
                "Unplaced Students Only",
                "High CGPA (>= 8.0)",
                "Completed Internship",
            ],
            horizontal=True,
        )
        if quick_view == "Placed Students Only":
            view_df = analyzer.placed_students()
        elif quick_view == "Unplaced Students Only":
            view_df = analyzer.unplaced_students()
        elif quick_view == "High CGPA (>= 8.0)":
            view_df = analyzer.high_cgpa_students(8.0)
        elif quick_view == "Completed Internship":
            view_df = analyzer.internship_students(True)
        else:
            view_df = filtered_df

        st.write(f"Showing **{len(view_df)}** student records")

        if not view_df.empty:
            editable_view = view_df.copy()
            editable_view.insert(0, "Delete", False)
            edited_view = st.data_editor(
                editable_view,
                width="stretch",
                hide_index=True,
                disabled=[col for col in editable_view.columns if col != "Delete"],
                column_config={
                    "Delete": st.column_config.CheckboxColumn(
                        "Delete",
                        help="Check rows you want to delete from the dataset.",
                        default=False,
                    )
                },
                key="explorer_delete_editor",
            )
            checked_usns = edited_view.loc[edited_view["Delete"], "USN"].tolist()
            if st.button(
                f"🗑️ Delete Checked Students ({len(checked_usns)})",
                disabled=len(checked_usns) == 0,
                key="explorer_delete_btn",
            ):
                _delete_students(checked_usns, auto_save)
        else:
            st.info("No student records match the current filters.")

    with tab_manage:
        st.subheader("Upload Your Own CSV / Excel File")
        st.markdown(
            "Upload your own placement file containing these columns: "
            "`USN`, `Name`, `Department`, `CGPA`, `Technical_Skills`, `Internship`, "
            "`Company`, `Package_LPA`, `Placement_Status`, `Batch`."
        )

        template_df = pd.DataFrame(
            [
                {
                    "USN": "1TJ23AI001",
                    "Name": "Rahul",
                    "Department": "AIML",
                    "CGPA": 8.5,
                    "Technical_Skills": "Python, SQL",
                    "Internship": "Yes",
                    "Company": "Infosys",
                    "Package_LPA": 6.5,
                    "Placement_Status": "Placed",
                    "Batch": 2028,
                },
                {
                    "USN": "1TJ23EC002",
                    "Name": "Aman",
                    "Department": "ECE",
                    "CGPA": 6.5,
                    "Technical_Skills": "HTML, CSS",
                    "Internship": "No",
                    "Company": "None",
                    "Package_LPA": 0.0,
                    "Placement_Status": "Unplaced",
                    "Batch": 2028,
                },
            ]
        )
        st.download_button(
            label="📄 Download Sample CSV Template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_placement_template.csv",
            mime="text/csv",
        )

        up_col1, up_col2 = st.columns([2, 1])
        with up_col2:
            tab_upload_mode = st.radio(
                "How should the uploaded file be applied?",
                options=["Replace current dataset", "Append / merge by USN"],
                key="tab_upload_mode",
            )
        with up_col1:
            tab_file = st.file_uploader(
                "Choose a CSV or Excel file to load",
                type=["csv", "xlsx"],
                key="tab_uploader",
            )

        try:
            _apply_uploaded_file(tab_file, tab_upload_mode, auto_save, "last_token_tab")
        except Exception as exc:
            st.error(f"Could not process uploaded file: {exc}")

        st.divider()
        st.subheader("Delete Student Records")

        if clean_df.empty:
            st.info("The active dataset has no student records to delete.")
        else:
            del_col1, del_col2 = st.columns([3, 1])
            student_labels = {
                f"{row.USN} — {row.Name} ({row.Department}, {row.Placement_Status})": row.USN
                for row in clean_df.itertuples(index=False)
            }
            selected_labels = del_col1.multiselect(
                "Search and select students to delete (by USN or Name)",
                options=list(student_labels.keys()),
                key="manage_delete_multiselect",
            )
            selected_usns = [student_labels[lbl] for lbl in selected_labels]
            del_col2.write("")
            del_col2.write("")
            if del_col2.button(
                f"🗑️ Delete Selected ({len(selected_usns)})",
                disabled=len(selected_usns) == 0,
                key="manage_delete_btn",
            ):
                _delete_students(selected_usns, auto_save)

            st.caption("Or check rows directly in the table below (respects sidebar filters):")
            if not filtered_df.empty:
                manage_table = filtered_df.copy()
                manage_table.insert(0, "Delete", False)
                edited_manage = st.data_editor(
                    manage_table,
                    width="stretch",
                    hide_index=True,
                    disabled=[col for col in manage_table.columns if col != "Delete"],
                    column_config={
                        "Delete": st.column_config.CheckboxColumn(
                            "Delete",
                            help="Check rows to delete",
                            default=False,
                        )
                    },
                    key="manage_delete_editor",
                )
                manage_checked = edited_manage.loc[edited_manage["Delete"], "USN"].tolist()
                if st.button(
                    f"🗑️ Delete Checked Rows ({len(manage_checked)})",
                    disabled=len(manage_checked) == 0,
                    key="manage_delete_table_btn",
                ):
                    _delete_students(manage_checked, auto_save)

        st.divider()
        act1, act2 = st.columns(2)
        if act1.button("💾 Save Active Dataset to college_placement_data.csv", key="manual_save_btn"):
            save_placement_csv(clean_df, DEFAULT_CSV)
            st.success(f"Saved {len(clean_df)} records to {DEFAULT_CSV.name}.")
        if act2.button("🔄 Reset to 500 Default Synthetic Records", key="manage_reset_btn"):
            generate_placement_dataset(num_records=500, seed=42, output_path=DEFAULT_CSV)
            reset_df, reset_report = load_and_clean_csv(DEFAULT_CSV)
            st.session_state["active_df"] = reset_df
            st.session_state["cleaning_report"] = reset_report
            st.session_state["last_token_sidebar"] = None
            st.session_state["last_token_tab"] = None
            st.session_state["data_notice"] = "Reset dataset to 500 default synthetic student records."
            st.rerun()

    with tab_ml:
        st.subheader("Machine Learning Placement Prediction")
        st.caption(
            "Models use only pre-placement attributes (CGPA, Internship, Skill Count, Department). "
            "Company and Package_LPA are excluded to prevent target leakage."
        )

        if len(clean_df) < 20 or clean_df["Placement_Status"].nunique() < 2:
            st.warning("Need at least 20 records with both Placed and Unplaced students to train ML models.")
        else:
            predictor = train_predictor(clean_df)
            st.markdown(
                f"**Dataset Split:** {predictor.train_size} training records / {predictor.test_size} testing records (stratified 80/20)"
            )
            st.dataframe(predictor.comparison_table(), width="stretch", hide_index=True)

            st.divider()
            st.subheader("Predict Placement Outcome for a Student")
            available_skills = base_analyzer.skills_analysis()["Skill"].tolist() or [
                "Python", "SQL", "Java", "C++", "Machine Learning", "Data Science", "HTML", "CSS", "JavaScript"
            ]
            with st.form("prediction_form"):
                f_col1, f_col2, f_col3 = st.columns(3)
                pred_dept = f_col1.selectbox("Department", options=sorted(set(all_depts + DEPARTMENTS)))
                pred_cgpa = f_col2.number_input("CGPA", min_value=0.0, max_value=10.0, value=8.2, step=0.1)
                pred_intern = f_col3.selectbox("Internship Completed?", options=["Yes", "No"])
                pred_skills = st.multiselect(
                    "Technical Skills",
                    options=available_skills,
                    default=[s for s in ["Python", "SQL"] if s in available_skills],
                )
                pred_model = st.selectbox("Model", options=["Logistic Regression", "Decision Tree"])
                submitted = st.form_submit_button("Predict Placement Likelihood")

            if submitted:
                result = predictor.predict_student(
                    department=pred_dept,
                    cgpa=pred_cgpa,
                    internship=pred_intern,
                    technical_skills=pred_skills,
                    model_name=pred_model,
                )
                r1, r2 = st.columns(2)
                r1.metric("Predicted Outcome", result["predicted_status"])
                r2.metric("Placement Probability", f"{result['placement_probability']}%")

                recs = base_analyzer.recommend_skills_for_student(pred_skills, top_n=3)
                if not recs.empty:
                    st.write("**Recommended Additional Skills (based on placement success rate):**")
                    st.dataframe(recs, width="stretch", hide_index=True)

    with tab_reports:
        st.subheader("Download & Save Reports")
        predictor_for_report = (
            train_predictor(clean_df)
            if len(clean_df) >= 20 and clean_df["Placement_Status"].nunique() >= 2
            else None
        )
        md_content = build_markdown_report(
            analyzer,
            cleaning_report=cleaning_report,
            predictor=predictor_for_report,
        )

        dl_col1, dl_col2 = st.columns(2)
        dl_col1.download_button(
            label="📄 Download Markdown Summary Report",
            data=md_content.encode("utf-8"),
            file_name="placement_analysis_report.md",
            mime="text/markdown",
        )
        dl_col2.download_button(
            label="📊 Download Filtered Dataset (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_placement_data.csv",
            mime="text/csv",
        )

        if st.button("Save All Charts & CSV Reports to Project Folders"):
            saved_charts = visualizer.save_all_charts(CHARTS_DIR)
            saved_reports = generate_all_reports(
                analyzer,
                output_dir=REPORTS_DIR,
                cleaning_report=cleaning_report,
                predictor=predictor_for_report,
            )
            st.success(
                f"Saved {len(saved_charts)} charts to `{CHARTS_DIR.name}/` "
                f"and {len(saved_reports)} reports to `{REPORTS_DIR.name}/`."
            )

        with st.expander("Preview Markdown Report", expanded=True):
            st.markdown(md_content)


if __name__ == "__main__":
    main()
