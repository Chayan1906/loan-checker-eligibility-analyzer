"""Unit tests for ML training/loading/prediction and PDF report generation."""

from pathlib import Path

from modules.eligibility import assess_eligibility
from modules.model_training import load_trained_model, predict_ml_eligibility, train_and_save_models
from modules.preprocessing import generate_synthetic_dataset
from modules.report_generator import generate_pdf_report


def test_ml_training_persistence_and_prediction(tmp_path: Path):
    csv_path = tmp_path / "synthetic.csv"
    model_path = tmp_path / "model.joblib"
    meta_path = tmp_path / "meta.json"

    df = generate_synthetic_dataset(n_samples=300, random_state=7, save_path=csv_path)
    assert len(df) == 300
    assert df.isna().sum().sum() > 0  # ensures imputation pipeline is tested

    meta = train_and_save_models(
        data_path=csv_path,
        model_path=model_path,
        metadata_path=meta_path,
        random_state=7,
    )
    assert set(meta["models"].keys()) == {"Logistic Regression", "Decision Tree", "Random Forest"}
    assert model_path.exists()
    assert meta_path.exists()

    for m_metrics in meta["models"].values():
        assert 0.0 <= m_metrics["accuracy"] <= 1.0
        assert 0.0 <= m_metrics["f1_score"] <= 1.0
        assert len(m_metrics["confusion_matrix"]) == 2

    artifact, loaded_meta = load_trained_model(model_path=model_path, metadata_path=meta_path)
    assert artifact is not None
    assert loaded_meta is not None

    sample_app = {
        "age": 34,
        "employment_status": "Employed Full-Time",
        "employment_type": "Salaried",
        "education": "Post-Graduate",
        "marital_status": "Married",
        "dependents": 1,
        "monthly_income": 120_000,
        "additional_income": 15_000,
        "existing_debt": 15_000,
        "loan_amount": 1_200_000,
        "loan_tenure_months": 120,
        "credit_score": 780,
        "employment_years": 6.0,
        "property_ownership": "Owned",
    }
    pred = predict_ml_eligibility(sample_app, artifact)
    assert pred["available"] is True
    assert 0.0 <= pred["probability_pct"] <= 100.0

    # Missing model degrades gracefully
    fallback = predict_ml_eligibility(sample_app, None)
    assert fallback["available"] is False


def test_pdf_report_generation():
    assessment = assess_eligibility(
        {
            "age": 32,
            "employment_status": "Employed Full-Time",
            "employment_type": "Salaried",
            "education": "Graduate",
            "marital_status": "Single",
            "dependents": 0,
            "monthly_income": 85_000,
            "additional_income": 5_000,
            "existing_debt": 10_000,
            "loan_amount": 900_000,
            "loan_tenure_months": 60,
            "credit_score": 745,
            "employment_years": 3.5,
            "property_ownership": "Rented",
        }
    )
    pdf_bytes = generate_pdf_report(
        assessment=assessment,
        reference_id="LC-TEST-0001",
        created_at="2026-12-26 20:00:00",
        ml_result={"available": True, "model_name": "Logistic Regression", "probability_pct": 76.2, "ml_band": "Higher Estimated Eligibility"},
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
