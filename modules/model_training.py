"""Machine learning training, comparison, persistence, and inference module.

All models are trained exclusively on the clearly labelled synthetic educational dataset
(`data/sample_loan_data.csv`). User-submitted applications are NEVER added to training data.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from modules.config import (
    DEFAULT_ANNUAL_INTEREST_RATE,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    SAMPLE_DATA_PATH,
)
from modules.preprocessing import (
    CATEGORICAL_FEATURES,
    DATASET_SOURCE_LABEL,
    LABEL_DISPLAY,
    NUMERICAL_FEATURES,
    build_preprocessor,
    engineer_features,
    load_or_create_dataset,
    prepare_training_data,
)


def _build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=12, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=10,
            min_samples_leaf=6,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def _evaluate_pipeline(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    y_pred = pipeline.predict(x_test)
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(x_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob))
    else:
        roc_auc = None

    cm = confusion_matrix(y_test, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm,
    }


def train_and_save_models(
    data_path: Path = SAMPLE_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Logistic Regression, Decision Tree, and Random Forest models and save the best one."""
    df = load_or_create_dataset(data_path)
    x, y = prepare_training_data(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )

    missing_counts = {
        col: int(count) for col, count in df.isna().sum().to_dict().items() if count > 0
    }

    candidates = _build_candidate_models(random_state=random_state)
    results: dict[str, dict[str, Any]] = {}
    pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(x_train, y_train)
        metrics = _evaluate_pipeline(pipe, x_test, y_test)
        results[name] = metrics
        pipelines[name] = pipe

    # Select best model primarily by F1-score, tie-breaking by ROC-AUC then accuracy
    best_model_name = max(
        results.keys(),
        key=lambda m: (
            results[m]["f1_score"],
            results[m]["roc_auc"] or 0.0,
            results[m]["accuracy"],
        ),
    )
    best_pipeline = pipelines[best_model_name]

    # Extract top feature importances if available
    feature_importance: list[dict[str, Any]] = []
    try:
        preprocessor = best_pipeline.named_steps["preprocessor"]
        feature_names = list(preprocessor.get_feature_names_out())
        clf = best_pipeline.named_steps["classifier"]
        if hasattr(clf, "feature_importances_"):
            raw_imp = clf.feature_importances_
        elif hasattr(clf, "coef_"):
            raw_imp = abs(clf.coef_[0])
        else:
            raw_imp = None

        if raw_imp is not None and len(raw_imp) == len(feature_names):
            paired = sorted(
                zip(feature_names, raw_imp), key=lambda pair: float(pair[1]), reverse=True
            )[:12]
            feature_importance = [
                {
                    "feature": fname.replace("num__", "").replace("cat__", "").replace("_", " ").title(),
                    "importance": round(float(val), 4),
                }
                for fname, val in paired
            ]
    except Exception:
        feature_importance = []

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "dataset_source": DATASET_SOURCE_LABEL,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    joblib.dump(artifact, model_path)

    metadata = {
        "best_model_name": best_model_name,
        "dataset_source": DATASET_SOURCE_LABEL,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "positive_class_rate": round(float(y.mean()), 4),
        "missing_values_imputed": missing_counts,
        "trained_at": artifact["trained_at"],
        "models": results,
        "feature_importance": feature_importance,
        "label_mapping": {str(k): v for k, v in LABEL_DISPLAY.items()},
        "warning": (
            "Model trained solely on synthetic educational data. User applications are "
            "never fed back into training. Predictions are illustrative only."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_trained_model(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load the saved Joblib model artifact and JSON metadata, if available."""
    if not model_path.exists():
        return None, None

    try:
        artifact = joblib.load(model_path)
    except Exception:
        return None, None

    metadata = None
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = None

    return artifact, metadata


def predict_ml_eligibility(
    application: dict[str, Any],
    model_artifact: dict[str, Any] | None,
    annual_rate_pct: float = DEFAULT_ANNUAL_INTEREST_RATE,
) -> dict[str, Any]:
    """Predict educational eligibility probability using the saved ML pipeline."""
    if model_artifact is None or "pipeline" not in model_artifact:
        return {
            "available": False,
            "message": (
                "No trained machine learning model is currently loaded. "
                "Showing the transparent rule-based assessment only."
            ),
        }

    row_df = pd.DataFrame(
        [
            {
                "age": application.get("age"),
                "dependents": application.get("dependents", 0),
                "monthly_income": application.get("monthly_income"),
                "additional_income": application.get("additional_income", 0.0),
                "existing_debt": application.get("existing_debt", 0.0),
                "loan_amount": application.get("loan_amount"),
                "loan_tenure_months": application.get("loan_tenure_months"),
                "credit_score": application.get("credit_score"),
                "employment_years": application.get("employment_years", 0.0),
                "employment_status": application.get("employment_status", "Employed Full-Time"),
                "employment_type": application.get("employment_type", "Salaried"),
                "education": application.get("education", "Graduate"),
                "marital_status": application.get("marital_status", "Single"),
                "property_ownership": application.get("property_ownership", "Rented"),
            }
        ]
    )

    row_feat = engineer_features(row_df, annual_rate_pct=annual_rate_pct)
    feature_cols = model_artifact["numerical_features"] + model_artifact["categorical_features"]
    x_input = row_feat[feature_cols]

    pipeline: Pipeline = model_artifact["pipeline"]
    pred_class = int(pipeline.predict(x_input)[0])
    prob_positive = float(pipeline.predict_proba(x_input)[0][1])

    if prob_positive >= 0.72:
        ml_band = "Higher Estimated Eligibility"
    elif prob_positive >= 0.45:
        ml_band = "Moderate Estimated Eligibility"
    else:
        ml_band = "Lower Estimated Eligibility"

    return {
        "available": True,
        "model_name": model_artifact.get("model_name", "Classifier"),
        "predicted_class": pred_class,
        "predicted_label": LABEL_DISPLAY.get(pred_class, "Estimated"),
        "ml_band": ml_band,
        "probability_pct": round(prob_positive * 100.0, 1),
        "dataset_source": model_artifact.get("dataset_source", DATASET_SOURCE_LABEL),
        "trained_at": model_artifact.get("trained_at", "Unknown"),
    }


if __name__ == "__main__":
    meta = train_and_save_models()
    print(f"Best model: {meta['best_model_name']}")
    for name, scores in meta["models"].items():
        print(f"  {name}: acc={scores['accuracy']} f1={scores['f1_score']} auc={scores['roc_auc']}")
