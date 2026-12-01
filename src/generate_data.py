"""Generate a realistic synthetic dataset for a multi-campus Kenyan university.

The data mimics three source systems a university MIS team typically pulls from:
  * Admissions/registry  -> students.csv
  * Academic records     -> grades.csv
  * Finance              -> fees.csv

Known data-quality problems are injected on purpose (duplicates, inconsistent
labels, missing values, out-of-range marks) so the cleaning pipeline has real
work to do. No real student data is used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(2026)
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"

CAMPUSES = ["Thika", "Nairobi", "Mombasa", "Nakuru", "Eldoret", "Meru"]
CAMPUS_WEIGHTS = [0.30, 0.25, 0.12, 0.12, 0.11, 0.10]
PROGRAMMES = {
    "BSc Computer Science": "Computing",
    "BSc Information Technology": "Computing",
    "BCom": "Business",
    "BBA": "Business",
    "BSc Nursing": "Health Sciences",
    "BPharm": "Health Sciences",
    "BEd Arts": "Education",
    "BSc Statistics": "Pure & Applied Sciences",
}
MODES = ["Full-time", "Part-time", "ODEL"]
N_STUDENTS = 6000


def make_students() -> pd.DataFrame:
    n = N_STUDENTS
    programmes = RNG.choice(list(PROGRAMMES), n)
    df = pd.DataFrame({
        "student_id": [f"MKU{2021 + i % 4}{i:05d}" for i in range(n)],
        "cohort_year": 2021 + np.arange(n) % 4,
        "campus": RNG.choice(CAMPUSES, n, p=CAMPUS_WEIGHTS),
        "programme": programmes,
        "school": [PROGRAMMES[p] for p in programmes],
        "study_mode": RNG.choice(MODES, n, p=[0.6, 0.25, 0.15]),
        "gender": RNG.choice(["F", "M"], n, p=[0.52, 0.48]),
        "age_at_entry": np.clip(RNG.normal(21, 4, n).round(), 17, 50).astype(int),
        "kcse_points": np.clip(RNG.normal(58, 9, n).round(), 30, 84).astype(int),
        "sponsorship": RNG.choice(["Government (KUCCPS)", "Self-sponsored"], n, p=[0.45, 0.55]),
    })
    return df


def make_grades(students: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in students.itertuples(index=False):
        ability = (s.kcse_points - 58) / 9 + RNG.normal(0, 0.8)
        n_sem = (2025 - s.cohort_year) * 2  # semesters completed by end of 2025
        for sem in range(1, n_sem + 1):
            mark = 60 + 8 * ability + RNG.normal(0, 7)
            if s.study_mode == "ODEL":
                mark -= 3
            rows.append((s.student_id, sem, round(float(np.clip(mark, 0, 100)), 1)))
    return pd.DataFrame(rows, columns=["student_id", "semester", "mean_mark"])


def make_fees(students: pd.DataFrame) -> pd.DataFrame:
    base = np.where(students["sponsorship"].str.startswith("Gov"), 0.9, 0.75)
    paid_ratio = np.clip(base + RNG.normal(0, 0.18, len(students)), 0, 1)
    return pd.DataFrame({
        "student_id": students["student_id"],
        "fees_billed_kes": np.where(students["school"] == "Health Sciences", 180000, 120000),
        "fees_paid_kes": 0,
        "_paid_ratio": paid_ratio,
    })


def assign_dropout(students, grades, fees):
    gpa = grades.groupby("student_id")["mean_mark"].mean().rename("avg_mark")
    df = students.join(gpa, on="student_id").merge(fees[["student_id", "_paid_ratio"]], on="student_id")
    logit = (-1.6 - 0.07 * (df["avg_mark"] - 60) - 3.0 * (df["_paid_ratio"] - 0.8)
             + 0.6 * (df["study_mode"] == "ODEL") + 0.3 * (df["study_mode"] == "Part-time")
             + 0.02 * (df["age_at_entry"] - 21))
    p = 1 / (1 + np.exp(-logit))
    status = np.where(RNG.random(len(df)) < p, "Withdrawn", "Active")
    graduated = (df["cohort_year"] == 2021) & (status == "Active")
    status = np.where(graduated, "Graduated", status)
    return status


def inject_quality_issues(students, grades, fees):
    s = students.copy()
    # inconsistent campus labels from manual entry
    idx = RNG.choice(s.index, 180, replace=False)
    s.loc[idx[:60], "campus"] = s.loc[idx[:60], "campus"].str.upper()
    s.loc[idx[60:120], "campus"] = s.loc[idx[60:120], "campus"] + " Campus"
    s.loc[idx[120:], "campus"] = " " + s.loc[idx[120:], "campus"] + " "
    # missing values
    s.loc[RNG.choice(s.index, 90, replace=False), "gender"] = np.nan
    s.loc[RNG.choice(s.index, 70, replace=False), "kcse_points"] = np.nan
    # duplicate registrations
    s = pd.concat([s, s.sample(45, random_state=1)], ignore_index=True)

    g = grades.copy()
    bad = RNG.choice(g.index, 40, replace=False)
    g.loc[bad[:25], "mean_mark"] = RNG.choice([105, 120, -5, 999], 25)
    g.loc[bad[25:], "mean_mark"] = np.nan
    g = pd.concat([g, g.sample(120, random_state=2)], ignore_index=True)

    f = fees.copy()
    f.loc[RNG.choice(f.index, 30, replace=False), "fees_paid_kes"] = -1  # system error code
    # orphan records: fee rows for students not in registry
    orphans = pd.DataFrame({
        "student_id": [f"MKU2099{i:05d}" for i in range(15)],
        "fees_billed_kes": 120000, "fees_paid_kes": 50000,
    })
    f = pd.concat([f, orphans], ignore_index=True)
    return s, g, f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    students = make_students()
    grades = make_grades(students)
    fees = make_fees(students)
    students["status"] = assign_dropout(students, grades, fees)
    fees["fees_paid_kes"] = (fees["fees_billed_kes"] * fees["_paid_ratio"]).round(-2).astype(int)
    fees = fees.drop(columns="_paid_ratio")
    students, grades, fees = inject_quality_issues(students, grades, fees)
    students.to_csv(OUT / "students.csv", index=False)
    grades.to_csv(OUT / "grades.csv", index=False)
    fees.to_csv(OUT / "fees.csv", index=False)
    print(f"students={len(students):,} grades={len(grades):,} fees={len(fees):,}")


if __name__ == "__main__":
    main()
