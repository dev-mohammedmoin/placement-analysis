"""Personalized Placement Roadmap Generator combining ML, rule engine, and optional LLM."""

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request
import pandas as pd

from backend.analyzer import PlacementAnalyzer
from backend.data_cleaner import count_skills
from backend.ml_predictor import PlacementPredictor


DEPT_PRIORITY_SKILLS = {
    "AIML": ["Python", "Machine Learning", "Data Science", "SQL"],
    "CSE": ["Python", "Java", "SQL", "C++", "JavaScript"],
    "ISE": ["Python", "Java", "SQL", "JavaScript", "Data Science"],
    "ECE": ["Python", "C++", "SQL", "Java"],
    "ME": ["Python", "SQL", "C++", "Data Science"],
}

SKILL_RESOURCES = {
    "Python": "Core syntax, data structures, OOP, NumPy & Pandas problem solving",
    "SQL": "SELECT/JOIN/GROUP BY queries, window functions, and database normalization",
    "Machine Learning": "Supervised/unsupervised models, feature engineering, scikit-learn pipelines",
    "Data Science": "Exploratory data analysis, visualization (Matplotlib/Seaborn), statistical testing",
    "Java": "Core Java, Collections framework, OOP design, and coding interview patterns",
    "C++": "STL containers, pointers/references, and algorithmic complexity optimization",
    "JavaScript": "ES6+, async/await, DOM manipulation, and REST API integration",
    "HTML": "Semantic HTML5, forms, accessibility, and responsive layout structure",
    "CSS": "Flexbox, Grid, responsive breakpoints, and clean component styling",
}


@dataclass
class RoadmapTask:
    """Single actionable milestone in a student's weekly roadmap."""

    task_id: str
    week: str
    focus_area: str
    action_item: str
    target_outcome: str
    priority: str
    completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PlacementRoadmap:
    """Complete personalized improvement plan for a student."""

    usn: str
    name: str
    department: str
    batch: int
    cgpa: float
    internship: str
    current_skills: list[str]
    placement_status: str
    current_probability: float
    projected_probability: float
    probability_gain: float
    readiness_tier: str
    suggested_skills: list[dict[str, Any]]
    suggested_improvements: list[str]
    weekly_roadmap: list[RoadmapTask]
    mentor_summary: str
    llm_used: bool = False

    def to_markdown(self) -> str:
        lines = [
            f"# Personalized Placement Roadmap: {self.name} ({self.usn})",
            "",
            f"- **Department / Batch:** {self.department} | {self.batch}",
            f"- **CGPA:** {self.cgpa} | **Internship:** {self.internship}",
            f"- **Current Skills:** {', '.join(self.current_skills) if self.current_skills else 'None'}",
            f"- **Readiness Tier:** {self.readiness_tier}",
            f"- **Current Placement Probability:** {self.current_probability}%",
            f"- **Projected Probability (after roadmap):** {self.projected_probability}% (+{self.probability_gain}%)",
            "",
            "## Priority Suggested Skills",
        ]
        if self.suggested_skills:
            for item in self.suggested_skills:
                lines.append(
                    f"- **{item['Skill']}** (Cohort Placement Rate: {item['Placement_Rate']}%, "
                    f"Avg Package: {item['Avg_Package_LPA']} LPA)"
                )
        else:
            lines.append("- Strong core skill coverage; focus on depth and system/project design.")

        lines.extend(["", "## Key Improvement Actions"])
        for imp in self.suggested_improvements:
            lines.append(f"- {imp}")

        lines.extend(["", "## Weekly Learning Roadmap"])
        for task in self.weekly_roadmap:
            mark = "x" if task.completed else " "
            lines.append(
                f"- [{mark}] **{task.week} — {task.focus_area} ({task.priority})**: "
                f"{task.action_item} | _Target: {task.target_outcome}_"
            )

        lines.extend(["", "## Mentor Coaching Summary", self.mentor_summary, ""])
        return "\n".join(lines)


class RoadmapGenerator:
    """Generates ML + rule-engine personalized placement roadmaps with progress tracking."""

    def __init__(self, analyzer: PlacementAnalyzer, predictor: PlacementPredictor) -> None:
        self.analyzer = analyzer
        self.predictor = predictor

    @staticmethod
    def _parse_skills(skills_raw: str) -> list[str]:
        if not isinstance(skills_raw, str):
            return []
        return [
            s.strip()
            for s in skills_raw.split(",")
            if s.strip() and s.strip().lower() != "none"
        ]

    @staticmethod
    def _readiness_tier(prob: float) -> str:
        if prob >= 75.0:
            return "Placement Ready (High)"
        if prob >= 50.0:
            return "Competitive (Moderate)"
        return "Needs Action Plan (At-Risk)"

    def _select_suggested_skills(
        self,
        department: str,
        current_skills: list[str],
        top_n: int = 3,
    ) -> list[dict[str, Any]]:
        skills_df = self.analyzer.skills_analysis()
        if skills_df.empty:
            return []

        owned_lower = {s.lower() for s in current_skills}
        dept_prefs = DEPT_PRIORITY_SKILLS.get(department.upper(), ["Python", "SQL"])

        missing = skills_df[~skills_df["Skill"].str.lower().isin(owned_lower)].copy()
        if missing.empty:
            return []

        missing["Dept_Priority"] = missing["Skill"].apply(
            lambda s: 1 if s in dept_prefs else 0
        )
        ranked = missing.sort_values(
            ["Dept_Priority", "Placement_Rate", "Avg_Package_LPA"],
            ascending=[False, False, False],
        ).head(top_n)

        return [
            {
                "Skill": str(row["Skill"]),
                "Placement_Rate": float(row["Placement_Rate"]),
                "Avg_Package_LPA": float(row["Avg_Package_LPA"]),
            }
            for _, row in ranked.iterrows()
        ]

    def _build_improvements_and_weeks(
        self,
        department: str,
        cgpa: float,
        internship: str,
        current_skills: list[str],
        suggested_skills: list[dict[str, Any]],
    ) -> tuple[list[str], list[RoadmapTask]]:
        improvements: list[str] = []
        tasks: list[RoadmapTask] = []

        # Rule 1: Internship gap check using actual cohort rates
        intern_df = self.analyzer.internship_analysis()
        yes_rate = float(
            intern_df.loc[intern_df["Internship"] == "Yes", "Placement_Percentage"].iloc[0]
        ) if not intern_df.empty and (intern_df["Internship"] == "Yes").any() else 75.0
        no_rate = float(
            intern_df.loc[intern_df["Internship"] == "No", "Placement_Percentage"].iloc[0]
        ) if not intern_df.empty and (intern_df["Internship"] == "No").any() else 40.0

        if internship != "Yes":
            improvements.append(
                f"Internship experience (students with internships achieve {yes_rate:.1f}% placement vs {no_rate:.1f}% without)."
            )

        # Rule 2: Technical skill recommendations
        for item in suggested_skills:
            improvements.append(
                f"Suggested skill: {item['Skill']} ({item['Placement_Rate']:.1f}% cohort placement rate)."
            )

        # Rule 3: CGPA eligibility & competitiveness rule
        if cgpa < 6.5:
            improvements.append(
                f"Raise CGPA from {cgpa:.2f} toward 7.0+ to clear baseline company shortlisting cutoffs."
            )
        elif cgpa < 7.5:
            improvements.append(
                f"Improve CGPA from {cgpa:.2f} toward 7.5–8.0 to unlock Tier-1 and product-based drives."
            )
        elif cgpa < 8.5:
            improvements.append(
                f"Maintain strong CGPA ({cgpa:.2f}) while converting knowledge into deployed projects."
            )
        else:
            improvements.append(
                f"Leverage top academic standing (CGPA {cgpa:.2f}) for high-package product interviews."
            )

        # Build structured 6-week roadmap
        skill_names = [s["Skill"] for s in suggested_skills]
        primary_skill = skill_names[0] if len(skill_names) >= 1 else (current_skills[0] if current_skills else "Python")
        secondary_skill = skill_names[1] if len(skill_names) >= 2 else (
            "SQL" if primary_skill != "SQL" else "Data Science"
        )

        tasks.append(
            RoadmapTask(
                task_id="W1",
                week="Week 1",
                focus_area=f"Core Skill: {primary_skill}",
                action_item=SKILL_RESOURCES.get(
                    primary_skill, f"Master {primary_skill} fundamentals and solve 15 practice exercises."
                ),
                target_outcome=f"Complete {primary_skill} mini-assessment & 15 hands-on problems",
                priority="High",
            )
        )
        tasks.append(
            RoadmapTask(
                task_id="W2",
                week="Week 2",
                focus_area=f"Secondary Skill: {secondary_skill}",
                action_item=SKILL_RESOURCES.get(
                    secondary_skill, f"Build practical fluency in {secondary_skill} with real datasets."
                ),
                target_outcome=f"Publish {secondary_skill} practice repository on GitHub",
                priority="High",
            )
        )
        tasks.append(
            RoadmapTask(
                task_id="W3",
                week="Week 3",
                focus_area=f"{department} Capstone Mini-Project",
                action_item=(
                    f"Build an end-to-end {department} project combining "
                    f"{primary_skill} and {secondary_skill} with clean README documentation."
                ),
                target_outcome="1 deployed or reproducible GitHub project with metrics",
                priority="High",
            )
        )
        tasks.append(
            RoadmapTask(
                task_id="W4",
                week="Week 4",
                focus_area="Internship & Industry Experience" if internship != "Yes" else "Internship Impact Framing",
                action_item=(
                    "Apply to 10+ virtual/onsite internships, hackathons, or industry micro-projects."
                    if internship != "Yes"
                    else "Document measurable deliverables and architecture decisions from your completed internship."
                ),
                target_outcome="Active internship application tracker / STAR-format case study",
                priority="High" if internship != "Yes" else "Medium",
            )
        )
        tasks.append(
            RoadmapTask(
                task_id="W5",
                week="Week 5",
                focus_area="Aptitude, DSA & Core CS",
                action_item="Practice timed quantitative aptitude and 20 DSA/SQL interview problems.",
                target_outcome="Score >= 75% in 2 timed mock aptitude & coding tests",
                priority="Medium",
            )
        )
        tasks.append(
            RoadmapTask(
                task_id="W6",
                week="Week 6",
                focus_area="Resume Polish & Mock Interviews",
                action_item="Tailor ATS-friendly 1-page resume and complete 2 technical + HR mock interviews.",
                target_outcome="Final placement-ready resume & interview feedback log",
                priority="Medium",
            )
        )

        return improvements, tasks

    @staticmethod
    def _optional_llm_summary(
        name: str,
        department: str,
        cgpa: float,
        internship: str,
        current_prob: float,
        projected_prob: float,
        suggested_skills: list[dict[str, Any]],
        improvements: list[str],
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
    ) -> tuple[str, bool]:
        key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        skill_list = ", ".join(s["Skill"] for s in suggested_skills) or "system design & portfolio depth"

        if key:
            prompt = (
                f"You are a college placement mentor. Write a concise, motivating 3-sentence action summary "
                f"for {name} ({department}, CGPA {cgpa}, Internship: {internship}). "
                f"Current ML placement probability is {current_prob}%, projected probability is {projected_prob}% "
                f"after adding {skill_list} and addressing: {'; '.join(improvements)}."
            )
            payload = json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 180,
                    "temperature": 0.4,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=12) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    content = body["choices"][0]["message"]["content"].strip()
                    if content:
                        return content, True
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError):
                pass

        # Deterministic rule-based mentor narrative fallback
        gap_focus = "completing an internship and " if internship != "Yes" else ""
        fallback = (
            f"{name} ({department}) currently has a {current_prob:.1f}% predicted placement likelihood. "
            f"Prioritizing {gap_focus}building hands-on skills in {skill_list} alongside a {department} capstone "
            f"project is projected to raise readiness to {projected_prob:.1f}%. "
            f"Follow the 6-week roadmap sequentially and log each completed milestone to stay placement-ready."
        )
        return fallback, False

    def generate_for_profile(
        self,
        usn: str,
        name: str,
        department: str,
        batch: int,
        cgpa: float,
        internship: str,
        technical_skills: str | list[str],
        placement_status: str = "Unplaced",
        model_name: str = "Logistic Regression",
        completed_task_ids: set[str] | None = None,
        llm_api_key: str | None = None,
    ) -> PlacementRoadmap:
        """Generate a full ML + rule-engine personalized placement roadmap."""
        skills_text = (
            ", ".join(technical_skills)
            if isinstance(technical_skills, list)
            else str(technical_skills)
        )
        current_skills = self._parse_skills(skills_text)

        current_pred = self.predictor.predict_student(
            department=department,
            cgpa=cgpa,
            internship=internship,
            technical_skills=current_skills,
            model_name=model_name,
        )
        current_prob = float(current_pred["placement_probability"])

        suggested_skills = self._select_suggested_skills(department, current_skills, top_n=3)
        improvements, tasks = self._build_improvements_and_weeks(
            department=department,
            cgpa=cgpa,
            internship=internship,
            current_skills=current_skills,
            suggested_skills=suggested_skills,
        )

        # Simulate projected placement probability after applying roadmap improvements
        projected_skills = current_skills + [s["Skill"] for s in suggested_skills[:2]]
        projected_cgpa = min(10.0, cgpa + (0.4 if cgpa < 7.5 else 0.1))
        projected_pred = self.predictor.predict_student(
            department=department,
            cgpa=projected_cgpa,
            internship="Yes",
            technical_skills=projected_skills,
            model_name=model_name,
        )
        projected_prob = max(current_prob, float(projected_pred["placement_probability"]))
        prob_gain = round(projected_prob - current_prob, 2)

        done_ids = completed_task_ids or set()
        for task in tasks:
            task.completed = task.task_id in done_ids

        mentor_summary, llm_used = self._optional_llm_summary(
            name=name,
            department=department,
            cgpa=cgpa,
            internship=internship,
            current_prob=current_prob,
            projected_prob=projected_prob,
            suggested_skills=suggested_skills,
            improvements=improvements,
            api_key=llm_api_key,
        )

        return PlacementRoadmap(
            usn=usn,
            name=name,
            department=department,
            batch=int(batch),
            cgpa=round(float(cgpa), 2),
            internship=internship,
            current_skills=current_skills,
            placement_status=placement_status,
            current_probability=current_prob,
            projected_probability=projected_prob,
            probability_gain=prob_gain,
            readiness_tier=self._readiness_tier(current_prob),
            suggested_skills=suggested_skills,
            suggested_improvements=improvements,
            weekly_roadmap=tasks,
            mentor_summary=mentor_summary,
            llm_used=llm_used,
        )

    def generate_for_student_row(
        self,
        row: pd.Series,
        model_name: str = "Logistic Regression",
        completed_task_ids: set[str] | None = None,
        llm_api_key: str | None = None,
    ) -> PlacementRoadmap:
        """Generate a personalized roadmap directly from a student DataFrame row."""
        return self.generate_for_profile(
            usn=str(row["USN"]),
            name=str(row["Name"]),
            department=str(row["Department"]),
            batch=int(row["Batch"]),
            cgpa=float(row["CGPA"]),
            internship=str(row["Internship"]),
            technical_skills=str(row["Technical_Skills"]),
            placement_status=str(row["Placement_Status"]),
            model_name=model_name,
            completed_task_ids=completed_task_ids,
            llm_api_key=llm_api_key,
        )


def load_progress_store(progress_path: str | Path) -> dict[str, list[str]]:
    """Load persisted roadmap task completion map {USN: [task_ids]}."""
    path = Path(progress_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): list(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_progress_store(progress_path: str | Path, store: dict[str, list[str]]) -> Path:
    """Persist roadmap task completion map {USN: [task_ids]} to disk."""
    path = Path(progress_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return path
