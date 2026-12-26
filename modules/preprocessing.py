"""Synthetic educational dataset generation and Scikit-learn preprocessing utilities.

NOTE: The generated dataset is 100% synthetic educational data created solely for
demonstrating a machine learning classification pipeline. It does NOT represent real
bank applicants or real lender underwriting decisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modules.config import (
    DEFAULT_ANNUAL_INTEREST_RATE,
    EDUCATION_LEVELS,
    EMPLOYMENT_STATUSES,
    EMPLOYMENT_TYPES,
    MARITAL_STATUSES,
    PROPERTY_OWNERSHIP_OPTIONS,
    SAMPLE_DATA_PATH,
)
from modules.loan_calculator import calculate_emi

NUMERICAL_FEATURES = [
    "age",
    "dependents",
    "monthly_income",
    "additional_income",
    "existing_debt",
    "loan_amount",
    "loan_tenure_months",
    "credit_score",
    "employment_years",
    "gross_monthly_income",
    "current_dti",
    "estimated_emi",
    "post_loan_dti",
    "loan_to_income_ratio",
]

CATEGORICAL_FEATURES = [
    "employment_status",
    "employment_type",
    "education",
    "marital_status",
    "property_ownership",
]

TARGET_COLUMN = "eligibility_label"
LABEL_DISPLAY = {
    0: "Lower Estimated Eligibility",
    1: "Moderate / Higher Estimated Eligibility",
}

DATASET_SOURCE_LABEL = (
    "Synthetic Educational Dataset (Generated programmatically — NOT real bank applicant data)"
)


def engineer_features(df: pd.DataFrame, annual_rate_pct: float = DEFAULT_ANNUAL_INTEREST_RATE) -> pd.DataFrame:
    """Compute derived financial ratio features used by the ML pipeline."""
    out = df.copy()
    monthly_inc = pd.to_numeric(out["monthly_income"], errors="coerce").fillna(0.0).clip(lower=0.0)
    add_inc = pd.to_numeric(out["additional_income"], errors="coerce").fillna(0.0).clip(lower=0.0)
    existing = pd.to_numeric(out["existing_debt"], errors="coerce").fillna(0.0).clip(lower=0.0)
    loan_amt = pd.to_numeric(out["loan_amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
    tenure = pd.to_numeric(out["loan_tenure_months"], errors="coerce").fillna(60).clip(lower=6)

    gross = (monthly_inc + add_inc).replace(0.0, np.nan)
    out["gross_monthly_income"] = gross
    out["current_dti"] = ((existing / gross) * 100.0).clip(lower=0.0, upper=250.0)

    emis = []
    for amt, t in zip(loan_amt.to_numpy(), tenure.to_numpy()):
        try:
            emis.append(calculate_emi(float(amt), float(annual_rate_pct), int(round(float(t)))))
        except ValueError:
            emis.append(np.nan)
    out["estimated_emi"] = emis
    out["post_loan_dti"] = (((existing + out["estimated_emi"]) / gross) * 100.0).clip(lower=0.0, upper=300.0)
    out["loan_to_income_ratio"] = (loan_amt / (gross * 12.0)).clip(lower=0.0, upper=40.0)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Construct a Scikit-learn ColumnTransformer for numeric & categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def generate_synthetic_dataset(
    n_samples: int = 1800,
    random_state: int = 42,
    save_path: Path | None = SAMPLE_DATA_PATH,
) -> pd.DataFrame:
    """Generate a realistic yet explicitly synthetic educational loan dataset.

    Includes a small controlled rate of missing values (~2%) in non-target fields so the
    preprocessing imputation pipeline is genuinely exercised during training.
    """
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 63, size=n_samples)
    education = rng.choice(
        EDUCATION_LEVELS,
        size=n_samples,
        p=[0.08, 0.12, 0.45, 0.28, 0.07],
    )
    employment_type = rng.choice(EMPLOYMENT_TYPES, size=n_samples, p=[0.72, 0.28])
    employment_status = np.where(
        employment_type == "Salaried",
        rng.choice(["Employed Full-Time", "Part-Time / Contract"], size=n_samples, p=[0.90, 0.10]),
        rng.choice(["Self-Employed / Business", "Freelancer"], size=n_samples, p=[0.78, 0.22]),
    )
    marital_status = rng.choice(MARITAL_STATUSES, size=n_samples, p=[0.42, 0.54, 0.04])
    dependents = np.clip(
        np.where(marital_status == "Married", rng.poisson(1.5, size=n_samples), rng.poisson(0.4, size=n_samples)),
        0,
        5,
    )
    property_ownership = rng.choice(PROPERTY_OWNERSHIP_OPTIONS, size=n_samples, p=[0.30, 0.18, 0.36, 0.16])

    max_emp_years = np.maximum(0.5, age - 20)
    employment_years = np.round(np.clip(rng.gamma(2.2, 2.5, size=n_samples), 0.2, max_emp_years), 1)

    edu_boost = pd.Series(education).map(
        {"High School": 0.72, "Diploma": 0.85, "Graduate": 1.0, "Post-Graduate": 1.28, "Doctorate": 1.48}
    ).to_numpy()
    exp_boost = 1.0 + np.clip(employment_years * 0.04, 0.0, 0.55)
    base_income = rng.lognormal(mean=10.85, sigma=0.52, size=n_samples) * edu_boost * exp_boost
    monthly_income = np.round(np.clip(base_income, 18_000, 450_000), -2)

    has_extra = rng.random(size=n_samples) < 0.34
    additional_income = np.where(
        has_extra,
        np.round(monthly_income * rng.uniform(0.08, 0.35, size=n_samples), -2),
        0.0,
    )

    gross_income = monthly_income + additional_income
    existing_dti_draw = np.clip(rng.beta(1.8, 4.2, size=n_samples) * 0.78, 0.0, 0.72)
    existing_debt = np.round(gross_income * existing_dti_draw, -2)

    loan_multiple = np.clip(rng.lognormal(mean=0.95, sigma=0.58, size=n_samples), 0.4, 9.0)
    loan_amount = np.round(np.clip(gross_income * 12.0 * loan_multiple * 0.55, 50_000, 12_000_000), -3)

    loan_tenure_months = rng.choice([12, 24, 36, 48, 60, 84, 120, 180, 240], size=n_samples, p=[0.05, 0.08, 0.14, 0.12, 0.22, 0.12, 0.13, 0.08, 0.06])
    credit_score = np.round(np.clip(rng.normal(loc=705, scale=78, size=n_samples), 380, 890)).astype(int)

    df = pd.DataFrame(
        {
            "applicant_id": [f"SYN-{i:04d}" for i in range(1, n_samples + 1)],
            "age": age,
            "employment_status": employment_status,
            "employment_type": employment_type,
            "education": education,
            "marital_status": marital_status,
            "dependents": dependents,
            "employment_years": employment_years,
            "property_ownership": property_ownership,
            "monthly_income": monthly_income,
            "additional_income": additional_income,
            "existing_debt": existing_debt,
            "loan_amount": loan_amount,
            "loan_tenure_months": loan_tenure_months,
            "credit_score": credit_score,
            "data_origin": "synthetic_educational",
        }
    )

    df_feat = engineer_features(df)

    # Generate synthetic target using a probabilistic latent score + logistic noise
    # so models must learn realistic trade-offs rather than a trivial hard step.
    z = (
        0.0175 * (df_feat["credit_score"] - 675)
        - 0.068 * (df_feat["post_loan_dti"] - 46)
        - 0.032 * (df_feat["current_dti"] - 26)
        + 0.22 * (np.log1p(df_feat["gross_monthly_income"] / 1000.0) - 4.0)
        + 0.14 * (np.clip(df_feat["employment_years"], 0, 12) - 2.5)
        - 0.22 * (df_feat["loan_to_income_ratio"] - 3.0)
        + np.where(df_feat["property_ownership"] == "Owned", 0.35, 0.0)
        + np.where(df_feat["employment_type"] == "Salaried", 0.20, -0.05)
        - 0.09 * df_feat["dependents"]
        + rng.normal(0.0, 0.65, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-z))
    df[TARGET_COLUMN] = (prob >= 0.50).astype(int)

    # Inject mild missingness (~2%) in select columns to demonstrate imputation
    for col in ["additional_income", "credit_score", "employment_years", "education"]:
        miss_idx = rng.choice(n_samples, size=max(1, int(0.02 * n_samples)), replace=False)
        df.loc[miss_idx, col] = np.nan

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def load_or_create_dataset(path: Path = SAMPLE_DATA_PATH) -> pd.DataFrame:
    """Load the synthetic sample dataset from disk, generating it if absent."""
    if not path.exists():
        return generate_synthetic_dataset(save_path=path)
    return pd.read_csv(path)


def prepare_training_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return engineered feature matrix X and integer target vector y."""
    df_feat = engineer_features(df)
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    x = df_feat[feature_cols].copy()
    y = df_feat[TARGET_COLUMN].astype(int)
    return x, y
