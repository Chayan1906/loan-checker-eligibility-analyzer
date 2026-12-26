"""SQLite database storage for Loan Checker assessments (zero sensitive PII stored)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from modules.config import DATABASE_PATH


def generate_reference_id() -> str:
    """Create a unique, human-readable application reference ID."""
    date_part = datetime.now().strftime("%Y%m%d")
    short_code = uuid.uuid4().hex[:6].upper()
    return f"LC-{date_part}-{short_code}"


@contextmanager
def _get_connection(db_path: Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DATABASE_PATH) -> None:
    """Create the applications table if it does not already exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                reference_id TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                age INTEGER NOT NULL,
                employment_status TEXT NOT NULL,
                employment_type TEXT NOT NULL,
                education TEXT NOT NULL,
                marital_status TEXT NOT NULL,
                dependents INTEGER NOT NULL,
                employment_years REAL NOT NULL,
                property_ownership TEXT NOT NULL,
                monthly_income REAL NOT NULL,
                additional_income REAL NOT NULL,
                gross_monthly_income REAL NOT NULL,
                existing_debt REAL NOT NULL,
                loan_amount REAL NOT NULL,
                loan_tenure_months INTEGER NOT NULL,
                credit_score INTEGER NOT NULL,
                annual_rate_pct REAL NOT NULL,
                estimated_emi REAL NOT NULL,
                total_interest REAL NOT NULL,
                total_repayment REAL NOT NULL,
                current_dti REAL NOT NULL,
                post_loan_dti REAL NOT NULL,
                repayment_capacity REAL NOT NULL,
                rule_score INTEGER NOT NULL,
                assessment_category TEXT NOT NULL,
                ml_model_name TEXT,
                ml_probability_pct REAL,
                ml_band TEXT,
                assessment_json TEXT NOT NULL
            )
            """
        )


def save_application(
    assessment: dict[str, Any],
    ml_result: dict[str, Any] | None = None,
    reference_id: str | None = None,
    created_at: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> str:
    """Persist a completed eligibility assessment and return its unique reference ID."""
    init_db(db_path)
    ref_id = reference_id or generate_reference_id()
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    snap = assessment["applicant_snapshot"]
    ml = ml_result or {}

    full_payload = {
        "reference_id": ref_id,
        "created_at": timestamp,
        "assessment": assessment,
        "ml_result": ml,
    }

    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO applications (
                reference_id, created_at, age, employment_status, employment_type,
                education, marital_status, dependents, employment_years, property_ownership,
                monthly_income, additional_income, gross_monthly_income, existing_debt,
                loan_amount, loan_tenure_months, credit_score, annual_rate_pct,
                estimated_emi, total_interest, total_repayment, current_dti, post_loan_dti,
                repayment_capacity, rule_score, assessment_category,
                ml_model_name, ml_probability_pct, ml_band, assessment_json
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                ref_id,
                timestamp,
                int(snap["age"]),
                str(snap["employment_status"]),
                str(snap["employment_type"]),
                str(snap["education"]),
                str(snap["marital_status"]),
                int(snap["dependents"]),
                float(snap["employment_years"]),
                str(snap["property_ownership"]),
                float(snap["monthly_income"]),
                float(snap["additional_income"]),
                float(assessment["gross_monthly_income"]),
                float(assessment["existing_monthly_debt"]),
                float(assessment["loan_amount"]),
                int(assessment["loan_tenure_months"]),
                int(snap["credit_score"]),
                float(assessment["annual_rate_pct"]),
                float(assessment["estimated_emi"]),
                float(assessment["total_interest"]),
                float(assessment["total_repayment"]),
                float(assessment["current_dti"]),
                float(assessment["post_loan_dti"]),
                float(assessment["monthly_repayment_capacity"]),
                int(assessment["score"]),
                str(assessment["category"]),
                ml.get("model_name") if ml.get("available") else None,
                float(ml["probability_pct"]) if ml.get("available") and ml.get("probability_pct") is not None else None,
                ml.get("ml_band") if ml.get("available") else None,
                json.dumps(full_payload),
            ),
        )
    return ref_id


def list_applications(
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> pd.DataFrame:
    """Retrieve saved applications as a DataFrame with optional category and date filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if category and category != "All Categories":
        clauses.append("assessment_category = ?")
        params.append(category)
    if start_date:
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(end_date)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            reference_id, created_at, age, employment_status, employment_type,
            education, marital_status, dependents, employment_years, property_ownership,
            monthly_income, additional_income, gross_monthly_income, existing_debt,
            loan_amount, loan_tenure_months, credit_score, annual_rate_pct,
            estimated_emi, total_interest, total_repayment, current_dti, post_loan_dti,
            repayment_capacity, rule_score, assessment_category,
            ml_model_name, ml_probability_pct, ml_band
        FROM applications
        {where_sql}
        ORDER BY created_at DESC, id DESC
    """
    with _get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_application_by_ref(reference_id: str, db_path: Path = DATABASE_PATH) -> dict[str, Any] | None:
    """Fetch a single saved application record with its full assessment JSON payload."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT assessment_json FROM applications WHERE reference_id = ?",
            (reference_id,),
        ).fetchone()
    if row is None:
        return None
    return json.loads(row["assessment_json"])


def delete_applications(reference_ids: list[str], db_path: Path = DATABASE_PATH) -> int:
    """Delete one or more saved applications by reference ID and return row count deleted."""
    if not reference_ids:
        return 0
    init_db(db_path)
    placeholders = ",".join("?" for _ in reference_ids)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            f"DELETE FROM applications WHERE reference_id IN ({placeholders})",
            reference_ids,
        )
        return int(cursor.rowcount)


def get_dashboard_stats(db_path: Path = DATABASE_PATH) -> dict[str, Any]:
    """Compute real aggregate dashboard metrics directly from SQLite records."""
    df = list_applications(db_path=db_path)
    if df.empty:
        return {
            "total": 0,
            "higher": 0,
            "moderate": 0,
            "lower": 0,
            "avg_dti": 0.0,
            "avg_post_dti": 0.0,
            "avg_loan": 0.0,
            "avg_income": 0.0,
            "df": df,
        }

    counts = df["assessment_category"].value_counts().to_dict()
    return {
        "total": int(len(df)),
        "higher": int(counts.get("Higher Estimated Eligibility", 0)),
        "moderate": int(counts.get("Moderate Estimated Eligibility", 0)),
        "lower": int(counts.get("Lower Estimated Eligibility", 0)),
        "avg_dti": round(float(df["current_dti"].mean()), 1),
        "avg_post_dti": round(float(df["post_loan_dti"].mean()), 1),
        "avg_loan": round(float(df["loan_amount"].mean()), 0),
        "avg_income": round(float(df["gross_monthly_income"].mean()), 0),
        "df": df,
    }


def export_records_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize application records DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def seed_demo_records(db_path: Path = DATABASE_PATH) -> int:
    """Insert 6 clearly illustrative demo assessments when a user opts in."""
    from modules.eligibility import assess_eligibility

    demo_profiles = [
        ("LC-DEMO-1001", "2026-12-18 10:15:00", {
            "age": 32, "employment_status": "Employed Full-Time", "employment_type": "Salaried",
            "education": "Post-Graduate", "marital_status": "Married", "dependents": 1,
            "monthly_income": 115000, "additional_income": 15000, "existing_debt": 18000,
            "loan_amount": 1800000, "loan_tenure_months": 120, "credit_score": 785,
            "employment_years": 6.5, "property_ownership": "Owned", "annual_interest_rate": 9.8,
        }),
        ("LC-DEMO-1002", "2026-12-19 14:40:00", {
            "age": 27, "employment_status": "Employed Full-Time", "employment_type": "Salaried",
            "education": "Graduate", "marital_status": "Single", "dependents": 0,
            "monthly_income": 68000, "additional_income": 0, "existing_debt": 14000,
            "loan_amount": 950000, "loan_tenure_months": 60, "credit_score": 710,
            "employment_years": 2.5, "property_ownership": "Rented", "annual_interest_rate": 10.75,
        }),
        ("LC-DEMO-1003", "2026-12-20 09:20:00", {
            "age": 41, "employment_status": "Self-Employed / Business", "employment_type": "Self-Employed",
            "education": "Graduate", "marital_status": "Married", "dependents": 3,
            "monthly_income": 85000, "additional_income": 12000, "existing_debt": 44000,
            "loan_amount": 2500000, "loan_tenure_months": 84, "credit_score": 605,
            "employment_years": 5.0, "property_ownership": "Mortgaged", "annual_interest_rate": 12.0,
        }),
        ("LC-DEMO-1004", "2026-12-21 16:05:00", {
            "age": 35, "employment_status": "Employed Full-Time", "employment_type": "Salaried",
            "education": "Doctorate", "marital_status": "Married", "dependents": 1,
            "monthly_income": 160000, "additional_income": 25000, "existing_debt": 22000,
            "loan_amount": 3200000, "loan_tenure_months": 180, "credit_score": 810,
            "employment_years": 8.0, "property_ownership": "Owned", "annual_interest_rate": 9.2,
        }),
        ("LC-DEMO-1005", "2026-12-23 11:30:00", {
            "age": 29, "employment_status": "Freelancer", "employment_type": "Self-Employed",
            "education": "Graduate", "marital_status": "Single", "dependents": 0,
            "monthly_income": 58000, "additional_income": 10000, "existing_debt": 16500,
            "loan_amount": 700000, "loan_tenure_months": 48, "credit_score": 672,
            "employment_years": 2.0, "property_ownership": "Living with Family", "annual_interest_rate": 11.2,
        }),
        ("LC-DEMO-1006", "2026-12-25 18:10:00", {
            "age": 48, "employment_status": "Part-Time / Contract", "employment_type": "Salaried",
            "education": "Diploma", "marital_status": "Married", "dependents": 2,
            "monthly_income": 42000, "additional_income": 5000, "existing_debt": 21000,
            "loan_amount": 1200000, "loan_tenure_months": 60, "credit_score": 575,
            "employment_years": 1.0, "property_ownership": "Rented", "annual_interest_rate": 13.0,
        }),
    ]

    inserted = 0
    init_db(db_path)
    for ref_id, created_at, profile in demo_profiles:
        if get_application_by_ref(ref_id, db_path=db_path) is not None:
            continue
        assessment = assess_eligibility(profile, annual_rate_pct=profile["annual_interest_rate"])
        save_application(
            assessment=assessment,
            ml_result={"available": False},
            reference_id=ref_id,
            created_at=created_at,
            db_path=db_path,
        )
        inserted += 1
    return inserted
