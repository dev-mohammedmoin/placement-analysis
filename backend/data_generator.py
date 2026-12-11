"""Synthetic college placement dataset generator."""

from pathlib import Path
import numpy as np
import pandas as pd


DEPARTMENTS = ["CSE", "AIML", "ISE", "ECE", "ME"]
DEPT_CODES = {
    "CSE": "CS",
    "AIML": "AI",
    "ISE": "IS",
    "ECE": "EC",
    "ME": "ME",
}
DEPT_WEIGHTS = [0.26, 0.22, 0.20, 0.18, 0.14]
BATCHES = [2025, 2026, 2027, 2028]
BATCH_WEIGHTS = [0.22, 0.26, 0.28, 0.24]

FIRST_NAMES = [
    "Aarav", "Aditi", "Aditya", "Akash", "Ali", "Aman", "Ananya", "Anirudh",
    "Anjali", "Arjun", "Aryan", "Bhavna", "Chaitanya", "Darshan", "Deepak",
    "Devika", "Divya", "Farhan", "Gaurav", "Harish", "Harshita", "Ishaan",
    "Jhanvi", "John", "Kabir", "Karthik", "Kavya", "Kiran", "Kriti", "Lakshmi",
    "Manish", "Meera", "Mohan", "Nandini", "Nikhil", "Nisha", "Omkar",
    "Pallavi", "Pooja", "Pranav", "Priya", "Rahul", "Rajesh", "Rakesh",
    "Rashmi", "Riya", "Rohan", "Rohit", "Sagar", "Sahana", "Sameer",
    "Sandeep", "Sanjana", "Shreya", "Siddharth", "Sneha", "Suresh",
    "Tanvi", "Varun", "Vidya", "Vikram", "Vivek", "Yash", "Zoya",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Reddy", "Nair", "Rao", "Kulkarni", "Joshi",
    "Iyer", "Menon", "Gupta", "Singh", "Kumar", "Desai", "Bhat", "Hegde",
    "Shetty", "Gowda", "Mishra", "Agarwal", "Khan", "Das", "Naik", "Prasad",
]

SKILL_POOL_BY_DEPT = {
    "CSE": ["Python", "Java", "C++", "SQL", "JavaScript", "HTML", "CSS", "Machine Learning", "Data Science"],
    "AIML": ["Python", "Machine Learning", "Data Science", "SQL", "C++", "Java", "JavaScript", "HTML"],
    "ISE": ["Python", "Java", "SQL", "JavaScript", "HTML", "CSS", "Data Science", "C++", "Machine Learning"],
    "ECE": ["C++", "Python", "SQL", "Java", "HTML", "CSS", "Machine Learning"],
    "ME": ["Python", "C++", "SQL", "HTML", "CSS", "Data Science"],
}

COMPANIES = [
    ("Infosys", (3.6, 6.5), 0.20),
    ("TCS", (3.5, 7.0), 0.18),
    ("Accenture", (4.5, 8.5), 0.15),
    ("Wipro", (3.6, 6.2), 0.12),
    ("Capgemini", (4.0, 7.5), 0.10),
    ("Cognizant", (4.0, 7.2), 0.09),
    ("Deloitte", (6.5, 10.5), 0.06),
    ("Bosch", (5.5, 9.5), 0.04),
    ("Amazon", (12.0, 22.0), 0.03),
    ("Microsoft", (14.0, 24.0), 0.03),
]

HIGH_DEMAND_SKILLS = {"Python", "SQL", "Machine Learning", "Data Science", "Java", "JavaScript"}


def _choose_skills(rng: np.random.Generator, department: str, cgpa: float) -> list[str]:
    pool = SKILL_POOL_BY_DEPT[department]
    base_count = 3 if cgpa >= 7.5 else 2
    max_count = min(len(pool), 5)
    n_skills = int(rng.integers(base_count, max_count + 1))
    # Bias toward higher-value skills when CGPA is higher
    weights = np.array([1.4 if s in HIGH_DEMAND_SKILLS else 0.9 for s in pool], dtype=float)
    weights /= weights.sum()
    chosen = rng.choice(pool, size=n_skills, replace=False, p=weights)
    return list(chosen)


def _placement_probability(
    department: str,
    cgpa: float,
    internship: str,
    skills: list[str],
    batch: int,
) -> float:
    score = -2.2
    score += (cgpa - 6.8) * 1.15
    if internship == "Yes":
        score += 1.25
    dept_boost = {"AIML": 0.45, "CSE": 0.40, "ISE": 0.25, "ECE": -0.10, "ME": -0.35}
    score += dept_boost.get(department, 0.0)
    high_skill_hits = sum(1 for s in skills if s in HIGH_DEMAND_SKILLS)
    score += high_skill_hits * 0.28
    batch_boost = {2025: 0.05, 2026: 0.25, 2027: 0.30, 2028: -0.05}
    score += batch_boost.get(batch, 0.0)
    prob = 1.0 / (1.0 + np.exp(-score))
    return float(np.clip(prob, 0.06, 0.97))


def _choose_company_and_package(
    rng: np.random.Generator,
    department: str,
    cgpa: float,
    internship: str,
    skills: list[str],
) -> tuple[str, float]:
    names = [c[0] for c in COMPANIES]
    probs = np.array([c[2] for c in COMPANIES], dtype=float)

    # Higher CGPA + internship + tech branch increases odds of higher-tier companies
    if cgpa >= 8.5 and internship == "Yes" and department in {"CSE", "AIML", "ISE"}:
        probs = probs * np.array([0.8, 0.8, 1.0, 0.7, 0.9, 0.9, 1.8, 1.2, 2.6, 2.6])
    elif cgpa < 7.0:
        probs = probs * np.array([1.3, 1.3, 1.1, 1.3, 1.1, 1.1, 0.4, 0.6, 0.1, 0.1])

    if department == "ME":
        probs = probs * np.array([1.0, 1.1, 0.9, 1.1, 1.0, 0.9, 0.5, 2.8, 0.2, 0.2])

    probs /= probs.sum()
    idx = int(rng.choice(len(names), p=probs))
    company, (low_pkg, high_pkg), _ = COMPANIES[idx]

    skill_bonus = min(1.0, sum(1 for s in skills if s in HIGH_DEMAND_SKILLS) * 0.15)
    cgpa_ratio = np.clip((cgpa - 6.0) / 4.0, 0.0, 1.0)
    intern_ratio = 0.15 if internship == "Yes" else 0.0
    factor = np.clip(0.35 * cgpa_ratio + 0.25 * skill_bonus + intern_ratio + rng.uniform(0.0, 0.35), 0.0, 1.0)
    package = round(low_pkg + factor * (high_pkg - low_pkg), 2)
    return company, float(package)


def generate_placement_dataset(
    num_records: int = 500,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate a synthetic college placement dataset with realistic patterns."""
    rng = np.random.default_rng(seed)
    records = []
    dept_counters: dict[tuple[int, str], int] = {}

    for _ in range(num_records):
        department = str(rng.choice(DEPARTMENTS, p=DEPT_WEIGHTS))
        batch = int(rng.choice(BATCHES, p=BATCH_WEIGHTS))
        key = (batch, department)
        dept_counters[key] = dept_counters.get(key, 0) + 1
        seq = dept_counters[key]

        batch_short = str(batch - 4)[-2:]  # e.g., 2028 batch -> 24 admission year
        usn = f"1TJ{batch_short}{DEPT_CODES[department]}{seq:03d}"
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"

        raw_cgpa = rng.normal(loc=7.65 if department in {"CSE", "AIML", "ISE"} else 7.35, scale=0.95)
        cgpa = round(float(np.clip(raw_cgpa, 5.1, 9.95)), 2)

        intern_prob = 0.68 if cgpa >= 7.5 else 0.42
        if department in {"AIML", "CSE", "ISE"}:
            intern_prob += 0.08
        internship = "Yes" if rng.random() < min(intern_prob, 0.90) else "No"

        skills = _choose_skills(rng, department, cgpa)
        place_prob = _placement_probability(department, cgpa, internship, skills, batch)
        placed = rng.random() < place_prob

        if placed:
            status = "Placed"
            company, package = _choose_company_and_package(rng, department, cgpa, internship, skills)
        else:
            status = "Unplaced"
            company = "None"
            package = 0.0

        records.append(
            {
                "USN": usn,
                "Name": name,
                "Department": department,
                "CGPA": cgpa,
                "Technical_Skills": ", ".join(skills),
                "Internship": internship,
                "Company": company,
                "Package_LPA": package,
                "Placement_Status": status,
                "Batch": batch,
            }
        )

    df = pd.DataFrame(records)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent.parent / "college_placement_data.csv"
    generated = generate_placement_dataset(num_records=500, seed=42, output_path=default_out)
    print(f"Generated {len(generated)} records at {default_out}")
