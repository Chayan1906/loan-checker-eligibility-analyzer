"""Unit tests for the transparent rule-based loan eligibility engine."""

import pytest

from modules.eligibility import EligibilityThresholds, assess_eligibility, validate_application


def _strong_profile() -> dict:
    return {
        "age": 33,
        "employment_status": "Employed Full-Time",
        "employment_type": "Salaried",
        "education": "Post-Graduate",
        "marital_status": "Married",
        "dependents": 1,
        "monthly_income": 150_000,
        "additional_income": 20_000,
        "existing_debt": 12_000,
        "loan_amount": 1_500_000,
        "loan_tenure_months": 120,
        "credit_score": 800,
        "employment_years": 7.0,
        "property_ownership": "Owned",
    }


def _weak_profile() -> dict:
    return {
        "age": 24,
        "employment_status": "Part-Time / Contract",
        "employment_type": "Self-Employed",
        "education": "High School",
        "marital_status": "Single",
        "dependents": 3,
        "monthly_income": 28_000,
        "additional_income": 0,
        "existing_debt": 18_000,
        "loan_amount": 1_800_000,
        "loan_tenure_months": 36,
        "credit_score": 520,
        "employment_years": 0.4,
        "property_ownership": "Rented",
    }


def test_higher_estimated_eligibility():
    result = assess_eligibility(_strong_profile(), annual_rate_pct=9.5)
    assert result["category"] == "Higher Estimated Eligibility"
    assert result["score"] >= 72
    assert len(result["factor_breakdown"]) == 6
    assert result["post_loan_dti"] < 35.0


def test_lower_estimated_eligibility():
    result = assess_eligibility(_weak_profile(), annual_rate_pct=12.5)
    assert result["category"] == "Lower Estimated Eligibility"
    assert result["score"] < 48
    assert result["post_loan_dti"] > 100.0
    assert len(result["risk_factors"]) >= 2


def test_moderate_estimated_eligibility():
    profile = {
        "age": 30,
        "employment_status": "Employed Full-Time",
        "employment_type": "Salaried",
        "education": "Graduate",
        "marital_status": "Single",
        "dependents": 1,
        "monthly_income": 62_000,
        "additional_income": 0,
        "existing_debt": 17_000,
        "loan_amount": 900_000,
        "loan_tenure_months": 60,
        "credit_score": 660,
        "employment_years": 1.8,
        "property_ownership": "Rented",
    }
    result = assess_eligibility(profile, annual_rate_pct=10.5)
    assert result["category"] == "Moderate Estimated Eligibility"
    assert 48 <= result["score"] < 72


def test_validation_catches_invalid_and_missing_inputs():
    bad = _strong_profile()
    bad["monthly_income"] = 0
    bad["credit_score"] = 999
    bad["loan_tenure_months"] = 2
    bad["age"] = 15
    errors = validate_application(bad)
    assert len(errors) >= 4

    with pytest.raises(ValueError):
        assess_eligibility(bad)


def test_configurable_thresholds():
    strict = EligibilityThresholds(higher_eligibility_score=99)
    result = assess_eligibility(_strong_profile(), thresholds=strict)
    assert result["category"] in {"Moderate Estimated Eligibility", "Higher Estimated Eligibility"}
