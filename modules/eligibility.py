"""Transparent rule-based loan eligibility assessment engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modules.config import DEFAULT_ANNUAL_INTEREST_RATE
from modules.loan_calculator import (
    calculate_dti,
    calculate_emi,
    calculate_post_loan_dti,
    calculate_repayment_capacity,
    calculate_total_interest,
    calculate_total_repayment,
    estimate_max_affordable_loan,
    format_inr,
)


@dataclass(frozen=True)
class EligibilityThresholds:
    """Configurable illustrative thresholds for educational loan eligibility scoring."""

    min_age: int = 21
    max_age: int = 65
    max_comfortable_dti_pct: float = 35.0
    max_acceptable_dti_pct: float = 45.0
    excellent_credit_score: int = 750
    good_credit_score: int = 680
    fair_credit_score: int = 620
    comfortable_post_dti_pct: float = 40.0
    moderate_post_dti_pct: float = 55.0
    min_salaried_monthly_income: float = 25000.0
    min_self_employed_monthly_income: float = 35000.0
    stable_employment_years: float = 3.0
    moderate_employment_years: float = 1.0
    comfortable_lti_multiple: float = 3.5
    moderate_lti_multiple: float = 5.5
    higher_eligibility_score: int = 72
    moderate_eligibility_score: int = 48


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def validate_application(data: dict[str, Any], thresholds: EligibilityThresholds | None = None) -> list[str]:
    """Validate loan application inputs and return a list of clear error messages."""
    cfg = thresholds or EligibilityThresholds()
    errors: list[str] = []

    age = _to_float(data.get("age"), -1)
    if age < 18 or age > 80 or int(age) != age:
        errors.append("Applicant age must be a whole number between 18 and 80 years.")

    dependents = _to_float(data.get("dependents"), -1)
    if dependents < 0 or dependents > 15 or int(dependents) != dependents:
        errors.append("Number of dependents must be a whole number between 0 and 15.")

    monthly_income = _to_float(data.get("monthly_income"), -1)
    if monthly_income <= 0:
        errors.append("Monthly income must be greater than ₹0.")
    elif monthly_income > 50_000_000:
        errors.append("Monthly income exceeds the supported educational estimator range (₹5 Cr/month).")

    additional_income = _to_float(data.get("additional_income"), 0)
    if additional_income < 0:
        errors.append("Additional monthly income cannot be negative.")

    existing_debt = _to_float(data.get("existing_debt"), -1)
    if existing_debt < 0:
        errors.append("Existing monthly loan repayments cannot be negative.")

    loan_amount = _to_float(data.get("loan_amount"), -1)
    if loan_amount < 10_000:
        errors.append("Requested loan amount must be at least ₹10,000.")
    elif loan_amount > 500_000_000:
        errors.append("Requested loan amount exceeds the supported estimator range (₹50 Cr).")

    loan_tenure = _to_float(data.get("loan_tenure_months"), -1)
    if loan_tenure < 6 or loan_tenure > 360 or int(loan_tenure) != loan_tenure:
        errors.append("Loan tenure must be a whole number between 6 and 360 months.")

    credit_score = _to_float(data.get("credit_score"), -1)
    if credit_score < 300 or credit_score > 900 or int(credit_score) != credit_score:
        errors.append("Credit score must be a whole number between 300 and 900.")

    employment_years = _to_float(data.get("employment_years"), -1)
    if employment_years < 0 or employment_years > 55:
        errors.append("Years of employment must be between 0 and 55.")

    interest_rate = _to_float(data.get("annual_interest_rate", DEFAULT_ANNUAL_INTEREST_RATE), -1)
    if interest_rate < 0 or interest_rate > 36:
        errors.append("Annual interest rate must be between 0% and 36%.")

    if not data.get("employment_type"):
        errors.append("Please select an employment type.")

    return errors


def assess_eligibility(
    data: dict[str, Any],
    annual_rate_pct: float | None = None,
    thresholds: EligibilityThresholds | None = None,
) -> dict[str, Any]:
    """Run the transparent rule-based loan eligibility assessment.

    Returns a comprehensive dictionary containing financial ratios, factor scores,
    estimated category, explanations, and educational suggestions.
    """
    cfg = thresholds or EligibilityThresholds()
    rate = float(
        annual_rate_pct
        if annual_rate_pct is not None
        else data.get("annual_interest_rate", DEFAULT_ANNUAL_INTEREST_RATE)
    )

    payload = dict(data)
    payload["annual_interest_rate"] = rate
    errors = validate_application(payload, cfg)
    if errors:
        raise ValueError("Invalid application data: " + "; ".join(errors))

    age = int(data["age"])
    dependents = int(data.get("dependents", 0))
    monthly_income = float(data["monthly_income"])
    additional_income = float(data.get("additional_income", 0.0))
    existing_debt = float(data.get("existing_debt", 0.0))
    loan_amount = float(data["loan_amount"])
    tenure_months = int(data["loan_tenure_months"])
    credit_score = int(data["credit_score"])
    employment_years = float(data.get("employment_years", 0.0))
    employment_type = str(data.get("employment_type", "Salaried"))
    employment_status = str(data.get("employment_status", "Employed Full-Time"))
    education = str(data.get("education", "Graduate"))
    marital_status = str(data.get("marital_status", "Single"))
    property_ownership = str(data.get("property_ownership", "Rented"))

    gross_monthly_income = monthly_income + additional_income
    annual_income = gross_monthly_income * 12.0

    # Core financial metrics
    estimated_emi = calculate_emi(loan_amount, rate, tenure_months)
    total_repayment = calculate_total_repayment(estimated_emi, tenure_months)
    total_interest = calculate_total_interest(loan_amount, total_repayment)
    current_dti = calculate_dti(existing_debt, gross_monthly_income)
    post_loan_dti = calculate_post_loan_dti(existing_debt, estimated_emi, gross_monthly_income)
    repayment_capacity = calculate_repayment_capacity(
        gross_monthly_income, existing_debt, max_dti_pct=cfg.max_acceptable_dti_pct
    )
    surplus_after_emi = round(gross_monthly_income - existing_debt - estimated_emi, 2)
    loan_to_income_ratio = round(loan_amount / annual_income, 2)
    estimated_max_loan = estimate_max_affordable_loan(repayment_capacity, rate, tenure_months)

    factor_breakdown: list[dict[str, Any]] = []
    positive_factors: list[str] = []
    risk_factors: list[str] = []
    suggestions: list[str] = []

    # 1. Credit Score (25 points)
    if credit_score >= cfg.excellent_credit_score:
        credit_pts, credit_status = 25, "Strong"
        credit_detail = f"Credit score ({credit_score}) is in the strong illustrative band (≥ {cfg.excellent_credit_score})."
        positive_factors.append(
            f"Strong credit score ({credit_score}/900) typically supports favorable lender evaluations."
        )
    elif credit_score >= cfg.good_credit_score:
        credit_pts, credit_status = 19, "Good"
        credit_detail = f"Credit score ({credit_score}) is healthy ({cfg.good_credit_score}–{cfg.excellent_credit_score - 1})."
        positive_factors.append(f"Solid credit score ({credit_score}/900) indicates generally consistent repayment history.")
    elif credit_score >= cfg.fair_credit_score:
        credit_pts, credit_status = 11, "Moderate"
        credit_detail = f"Credit score ({credit_score}) is moderate and may affect terms or rates."
        risk_factors.append(f"Your credit score ({credit_score}) may influence lender assessment and offered interest rates.")
        suggestions.append("Continue making on-time repayments and keep credit utilization low to build a stronger credit profile.")
    else:
        credit_pts, credit_status = 4, "Weak"
        credit_detail = f"Credit score ({credit_score}) is below the illustrative threshold ({cfg.fair_credit_score})."
        risk_factors.append(f"Lower credit score ({credit_score}/900) could reduce estimated eligibility across most lenders.")
        suggestions.append("Review your credit history for errors, reduce revolving balances, and pay all dues on time before applying.")

    factor_breakdown.append(
        {"factor": "Credit Score", "score": credit_pts, "max_score": 25, "status": credit_status, "detail": credit_detail}
    )

    # 2. Post-Loan Debt-to-Income Ratio (25 points)
    if post_loan_dti <= cfg.comfortable_post_dti_pct:
        post_dti_pts, post_dti_status = 25, "Strong"
        post_dti_detail = f"Estimated post-loan DTI ({post_loan_dti:.1f}%) stays within the comfortable ≤ {cfg.comfortable_post_dti_pct:.0f}% zone."
        positive_factors.append(
            f"Your income appears sufficient for the estimated repayment (post-loan DTI {post_loan_dti:.1f}%)."
        )
    elif post_loan_dti <= cfg.moderate_post_dti_pct:
        post_dti_pts, post_dti_status = 15, "Moderate"
        post_dti_detail = f"Estimated post-loan DTI ({post_loan_dti:.1f}%) is manageable but tight ({cfg.comfortable_post_dti_pct:.0f}%–{cfg.moderate_post_dti_pct:.0f}%)."
        risk_factors.append(f"Post-loan DTI of {post_loan_dti:.1f}% leaves a smaller monthly safety margin.")
        suggestions.append("A longer tenure or slightly smaller loan amount may reduce monthly EMI, though longer tenures increase total interest.")
    elif post_loan_dti <= 70.0:
        post_dti_pts, post_dti_status = 6, "Stretched"
        post_dti_detail = f"Estimated post-loan DTI ({post_loan_dti:.1f}%) consumes most of your gross monthly income."
        risk_factors.append(f"Combined monthly debt payments ({post_loan_dti:.1f}% of income) are relatively high.")
        suggestions.append(
            f"Consider bringing the loan closer to {format_inr(estimated_max_loan)} to keep total DTI near {cfg.max_acceptable_dti_pct:.0f}%."
        )
    else:
        post_dti_pts, post_dti_status = 0, "High Risk"
        post_dti_detail = f"Estimated post-loan DTI ({post_loan_dti:.1f}%) exceeds 70% of gross monthly income."
        risk_factors.append(f"Projected EMI plus existing repayments ({post_loan_dti:.1f}% DTI) heavily strains monthly cash flow.")
        suggestions.append("Pay down existing obligations or significantly reduce the requested amount before taking new credit.")

    factor_breakdown.append(
        {
            "factor": "Post-Loan DTI Ratio",
            "score": post_dti_pts,
            "max_score": 25,
            "status": post_dti_status,
            "detail": post_dti_detail,
        }
    )

    # 3. Current Existing Debt Burden (15 points)
    if current_dti <= 20.0:
        cur_dti_pts, cur_dti_status = 15, "Strong"
        cur_dti_detail = f"Current DTI ({current_dti:.1f}%) indicates low existing repayment obligations."
        positive_factors.append(f"Low existing financial obligations ({current_dti:.1f}% current DTI).")
    elif current_dti <= cfg.max_comfortable_dti_pct:
        cur_dti_pts, cur_dti_status = 11, "Good"
        cur_dti_detail = f"Current DTI ({current_dti:.1f}%) is within typical comfort limits (≤ {cfg.max_comfortable_dti_pct:.0f}%)."
    elif current_dti <= cfg.max_acceptable_dti_pct:
        cur_dti_pts, cur_dti_status = 6, "Moderate"
        cur_dti_detail = f"Current DTI ({current_dti:.1f}%) already uses a notable share of income."
        risk_factors.append(f"Your existing monthly financial obligations ({current_dti:.1f}% DTI) are relatively high.")
        suggestions.append("Clearing or consolidating smaller existing EMIs can free up monthly repayment capacity.")
    else:
        cur_dti_pts, cur_dti_status = 2, "High Burden"
        cur_dti_detail = f"Current DTI ({current_dti:.1f}%) already exceeds {cfg.max_acceptable_dti_pct:.0f}% before this loan."
        risk_factors.append(f"Existing debt repayments ({format_inr(existing_debt)}/month) already exceed {cfg.max_acceptable_dti_pct:.0f}% of income.")
        suggestions.append("Prioritize reducing existing debt obligations to improve future borrowing flexibility.")

    factor_breakdown.append(
        {
            "factor": "Existing Debt Burden",
            "score": cur_dti_pts,
            "max_score": 15,
            "status": cur_dti_status,
            "detail": cur_dti_detail,
        }
    )

    # 4. Income Adequacy & Dependents Buffer (15 points)
    min_income = (
        cfg.min_salaried_monthly_income
        if employment_type == "Salaried"
        else cfg.min_self_employed_monthly_income
    )
    dependent_burden = dependents * 3500.0
    adjusted_surplus = surplus_after_emi - dependent_burden

    if gross_monthly_income >= min_income * 2.0 and adjusted_surplus >= 15000:
        inc_pts, inc_status = 15, "Strong"
        inc_detail = f"Gross income ({format_inr(gross_monthly_income)}/mo) comfortably covers obligations and household buffer."
        positive_factors.append(f"Healthy net surplus after proposed EMI ({format_inr(surplus_after_emi)}/month).")
    elif gross_monthly_income >= min_income and surplus_after_emi >= 8000:
        inc_pts, inc_status = 11, "Good"
        inc_detail = f"Gross income ({format_inr(gross_monthly_income)}/mo) meets the illustrative baseline for {employment_type.lower()} applicants."
    elif gross_monthly_income >= min_income * 0.75 and surplus_after_emi >= 0:
        inc_pts, inc_status = 6, "Moderate"
        inc_detail = f"Gross income ({format_inr(gross_monthly_income)}/mo) leaves a limited cushion after EMI and {dependents} dependent(s)."
        risk_factors.append("Monthly cash-flow buffer after the estimated EMI is relatively narrow.")
        suggestions.append("Maintain an emergency fund covering 3–6 months of EMIs and essential household expenses.")
    else:
        inc_pts, inc_status = 2, "Low"
        inc_detail = f"Gross income ({format_inr(gross_monthly_income)}/mo) may be insufficient relative to obligations and estimated EMI."
        risk_factors.append("Monthly income may not provide an adequate buffer for household expenses and loan repayments.")
        suggestions.append("Consider applying with a co-applicant or increasing down payment to reduce the loan principal.")

    factor_breakdown.append(
        {
            "factor": "Income & Household Buffer",
            "score": inc_pts,
            "max_score": 15,
            "status": inc_status,
            "detail": inc_detail,
        }
    )

    # 5. Loan-to-Annual-Income Ratio (10 points)
    if loan_to_income_ratio <= cfg.comfortable_lti_multiple:
        lti_pts, lti_status = 10, "Strong"
        lti_detail = f"Requested loan is {loan_to_income_ratio:.2f}× annual gross income (conservative range)."
        positive_factors.append(f"Requested loan size ({loan_to_income_ratio:.1f}× annual income) is proportionate to earnings.")
    elif loan_to_income_ratio <= cfg.moderate_lti_multiple:
        lti_pts, lti_status = 6, "Moderate"
        lti_detail = f"Requested loan is {loan_to_income_ratio:.2f}× annual gross income (moderate leverage)."
    else:
        lti_pts, lti_status = 2, "High"
        lti_detail = f"Requested loan is {loan_to_income_ratio:.2f}× annual gross income (above {cfg.moderate_lti_multiple:.1f}× illustrative limit)."
        risk_factors.append(f"Loan amount ({format_inr(loan_amount)}) is high relative to your annual income ({lti_detail}).")
        suggestions.append("Consider saving a larger upfront down payment to lower the borrowed principal and total interest cost.")

    factor_breakdown.append(
        {
            "factor": "Loan-to-Income Ratio",
            "score": lti_pts,
            "max_score": 10,
            "status": lti_status,
            "detail": lti_detail,
        }
    )

    # 6. Employment Stability, Age & Asset Profile (10 points)
    emp_pts = 0
    if employment_years >= cfg.stable_employment_years:
        emp_pts += 5
        positive_factors.append(f"Strong employment continuity ({employment_years:.1f} years).")
    elif employment_years >= cfg.moderate_employment_years:
        emp_pts += 3
    else:
        emp_pts += 1
        risk_factors.append(f"Short employment tenure ({employment_years:.1f} years) may limit stability scoring.")
        suggestions.append("Lenders often favor 1–3+ years of continuous employment or documented business track record.")

    if employment_type == "Salaried" and employment_status == "Employed Full-Time":
        emp_pts += 2
    elif employment_status in {"Self-Employed / Business", "Freelancer", "Part-Time / Contract"}:
        emp_pts += 1

    if property_ownership == "Owned":
        emp_pts += 2
        positive_factors.append("Owned property adds positive asset-profile context.")
    elif property_ownership == "Mortgaged":
        emp_pts += 1

    age_at_maturity = age + (tenure_months / 12.0)
    if cfg.min_age <= age <= cfg.max_age and age_at_maturity <= 70:
        emp_pts += 1
    else:
        risk_factors.append(
            f"Loan matures around age {age_at_maturity:.0f}, which may exceed typical lender retirement-age norms."
        )
        suggestions.append("A shorter tenure could keep loan maturity within typical earning-age ranges.")

    emp_pts = min(10, emp_pts)
    emp_status = "Strong" if emp_pts >= 8 else ("Moderate" if emp_pts >= 5 else "Developing")
    factor_breakdown.append(
        {
            "factor": "Stability & Profile",
            "score": emp_pts,
            "max_score": 10,
            "status": emp_status,
            "detail": f"{employment_type} ({employment_years:.1f} yrs), {property_ownership}, matures at ~age {age_at_maturity:.0f}.",
        }
    )

    total_score = sum(item["score"] for item in factor_breakdown)

    if total_score >= cfg.higher_eligibility_score:
        category = "Higher Estimated Eligibility"
        summary = (
            "Based on the provided figures and illustrative rules, this profile shows stronger "
            "repayment capacity and balanced financial indicators. Final terms remain subject to lender verification."
        )
    elif total_score >= cfg.moderate_eligibility_score:
        category = "Moderate Estimated Eligibility"
        summary = (
            "This profile meets several illustrative benchmarks but has one or more factors that "
            "may affect loan amount, tenure, or offered interest rates. Optimizing debt or tenure could help."
        )
    else:
        category = "Lower Estimated Eligibility"
        summary = (
            "Several financial indicators currently fall outside comfortable illustrative ranges. "
            "Strengthening credit score, reducing existing EMIs, or adjusting the loan amount may improve affordability."
        )

    if not suggestions:
        suggestions.append(
            "Compare total interest across different tenures using the Loan Simulator before finalizing your borrowing plan."
        )

    if not positive_factors:
        positive_factors.append("Completing this assessment gives you a clear baseline for improving future loan readiness.")

    if not risk_factors:
        risk_factors.append("No major red flags triggered under these illustrative rules; lenders still verify documents and policy criteria.")

    return {
        "category": category,
        "score": int(total_score),
        "max_score": 100,
        "summary": summary,
        "annual_rate_pct": round(rate, 2),
        "gross_monthly_income": round(gross_monthly_income, 2),
        "existing_monthly_debt": round(existing_debt, 2),
        "loan_amount": round(loan_amount, 2),
        "loan_tenure_months": tenure_months,
        "estimated_emi": estimated_emi,
        "total_repayment": total_repayment,
        "total_interest": total_interest,
        "current_dti": current_dti,
        "post_loan_dti": post_loan_dti,
        "monthly_repayment_capacity": repayment_capacity,
        "surplus_after_emi": surplus_after_emi,
        "loan_to_income_ratio": loan_to_income_ratio,
        "estimated_max_loan": estimated_max_loan,
        "age_at_maturity": round(age_at_maturity, 1),
        "factor_breakdown": factor_breakdown,
        "positive_factors": positive_factors,
        "risk_factors": risk_factors,
        "suggestions": suggestions,
        "applicant_snapshot": {
            "age": age,
            "employment_status": employment_status,
            "employment_type": employment_type,
            "education": education,
            "marital_status": marital_status,
            "dependents": dependents,
            "employment_years": employment_years,
            "property_ownership": property_ownership,
            "credit_score": credit_score,
            "monthly_income": monthly_income,
            "additional_income": additional_income,
        },
    }
