"""Unit tests for SQLite persistence, filtering, deletion, stats, and CSV export."""

from pathlib import Path

from modules.database import (
    delete_applications,
    export_records_to_csv_bytes,
    get_application_by_ref,
    get_dashboard_stats,
    init_db,
    list_applications,
    save_application,
    seed_demo_records,
)
from modules.eligibility import assess_eligibility


def _sample_assessment() -> dict:
    return assess_eligibility(
        {
            "age": 31,
            "employment_status": "Employed Full-Time",
            "employment_type": "Salaried",
            "education": "Graduate",
            "marital_status": "Single",
            "dependents": 0,
            "monthly_income": 90_000,
            "additional_income": 10_000,
            "existing_debt": 12_000,
            "loan_amount": 1_000_000,
            "loan_tenure_months": 60,
            "credit_score": 760,
            "employment_years": 4.0,
            "property_ownership": "Owned",
        },
        annual_rate_pct=10.5,
    )


def test_database_crud_and_stats(tmp_path: Path):
    db_file = tmp_path / "test_loans.db"
    init_db(db_file)

    empty_stats = get_dashboard_stats(db_file)
    assert empty_stats["total"] == 0

    assessment = _sample_assessment()
    ref_id = save_application(
        assessment=assessment,
        ml_result={"available": True, "model_name": "Random Forest", "probability_pct": 82.4, "ml_band": "Higher Estimated Eligibility"},
        created_at="2026-12-20 12:00:00",
        db_path=db_file,
    )
    assert ref_id.startswith("LC-")

    fetched = get_application_by_ref(ref_id, db_path=db_file)
    assert fetched is not None
    assert fetched["assessment"]["category"] == assessment["category"]
    assert fetched["ml_result"]["model_name"] == "Random Forest"

    df = list_applications(db_path=db_file)
    assert len(df) == 1

    filtered_none = list_applications(category="Lower Estimated Eligibility", db_path=db_file)
    assert filtered_none.empty

    filtered_date = list_applications(start_date="2026-12-19", end_date="2026-12-21", db_path=db_file)
    assert len(filtered_date) == 1

    stats = get_dashboard_stats(db_file)
    assert stats["total"] == 1
    assert stats["avg_dti"] == 12.0

    csv_bytes = export_records_to_csv_bytes(df)
    assert b"reference_id" in csv_bytes
    assert ref_id.encode("utf-8") in csv_bytes

    deleted = delete_applications([ref_id], db_path=db_file)
    assert deleted == 1
    assert list_applications(db_path=db_file).empty


def test_seed_demo_records_idempotent(tmp_path: Path):
    db_file = tmp_path / "demo.db"
    first = seed_demo_records(db_file)
    second = seed_demo_records(db_file)
    assert first == 6
    assert second == 0
    assert get_dashboard_stats(db_file)["total"] == 6
