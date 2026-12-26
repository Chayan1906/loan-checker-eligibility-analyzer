"""Financial calculation utilities for EMI, DTI, repayment schedules, and formatting."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a numeric value using Indian Rupee numbering (e.g., ₹12,50,000)."""
    if amount is None or not math.isfinite(float(amount)):
        return "₹0"

    value = float(amount)
    sign = "-" if value < 0 else ""
    value = abs(value)

    if decimals > 0:
        formatted = f"{value:.{decimals}f}"
        int_part, dec_part = formatted.split(".")
        dec_suffix = f".{dec_part}"
    else:
        int_part = f"{round(value):.0f}"
        dec_suffix = ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        grouped = ",".join(groups) + "," + last_three

    return f"{sign}₹{grouped}{dec_suffix}"


def _validate_positive_number(value: float, name: str, allow_zero: bool = False) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid number.") from exc

    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number.")
    if allow_zero and num < 0:
        raise ValueError(f"{name} cannot be negative.")
    if not allow_zero and num <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return num


def calculate_emi(principal: float, annual_rate_pct: float, tenure_months: int) -> float:
    """Calculate Equated Monthly Installment (EMI).

    Formula (for annual_rate_pct > 0):
        EMI = P * R * (1 + R)^N / ((1 + R)^N - 1)
    Where:
        P = Loan principal
        R = Monthly interest rate (annual_rate_pct / 12 / 100)
        N = Number of monthly payments

    For zero-interest loans (annual_rate_pct == 0):
        EMI = P / N
    """
    p = _validate_positive_number(principal, "Loan principal", allow_zero=True)
    annual_rate = _validate_positive_number(annual_rate_pct, "Annual interest rate", allow_zero=True)

    try:
        n = int(tenure_months)
    except (TypeError, ValueError) as exc:
        raise ValueError("Loan tenure must be a whole number of months.") from exc
    if float(tenure_months) != n or n <= 0:
        raise ValueError("Loan tenure must be a positive whole number of months.")

    if p == 0:
        return 0.0

    if annual_rate == 0:
        return round(p / n, 2)

    monthly_rate = (annual_rate / 100.0) / 12.0
    factor = (1.0 + monthly_rate) ** n
    emi = p * monthly_rate * factor / (factor - 1.0)
    return round(float(emi), 2)


def calculate_total_repayment(emi: float, tenure_months: int) -> float:
    """Return total amount repaid over the full loan tenure."""
    m_emi = _validate_positive_number(emi, "Monthly EMI", allow_zero=True)
    n = int(tenure_months)
    if n <= 0:
        raise ValueError("Loan tenure must be greater than zero.")
    return round(m_emi * n, 2)


def calculate_total_interest(principal: float, total_repayment: float) -> float:
    """Return total interest paid over the loan tenure (clamped to >= 0)."""
    p = _validate_positive_number(principal, "Loan principal", allow_zero=True)
    total = _validate_positive_number(total_repayment, "Total repayment", allow_zero=True)
    return round(max(0.0, total - p), 2)


def calculate_dti(monthly_debt_payments: float, gross_monthly_income: float) -> float:
    """Calculate Debt-to-Income ratio (%) = (Monthly Debt / Gross Monthly Income) * 100."""
    debt = _validate_positive_number(monthly_debt_payments, "Monthly debt payments", allow_zero=True)
    income = _validate_positive_number(gross_monthly_income, "Gross monthly income", allow_zero=False)
    return round((debt / income) * 100.0, 2)


def calculate_post_loan_dti(
    existing_monthly_debt: float,
    proposed_emi: float,
    gross_monthly_income: float,
) -> float:
    """Calculate estimated post-loan DTI (%) including existing obligations and proposed EMI."""
    existing = _validate_positive_number(existing_monthly_debt, "Existing monthly debt", allow_zero=True)
    proposed = _validate_positive_number(proposed_emi, "Proposed EMI", allow_zero=True)
    return calculate_dti(existing + proposed, gross_monthly_income)


def calculate_repayment_capacity(
    gross_monthly_income: float,
    existing_monthly_debt: float,
    max_dti_pct: float = 45.0,
) -> float:
    """Estimate monthly repayment capacity left for a new EMI under an illustrative DTI cap."""
    income = _validate_positive_number(gross_monthly_income, "Gross monthly income", allow_zero=False)
    existing = _validate_positive_number(existing_monthly_debt, "Existing monthly debt", allow_zero=True)
    cap_pct = _validate_positive_number(max_dti_pct, "Max DTI percentage", allow_zero=False)
    if cap_pct > 100:
        raise ValueError("Max DTI percentage cannot exceed 100%.")
    allowed_total = income * (cap_pct / 100.0)
    return round(max(0.0, allowed_total - existing), 2)


def estimate_max_affordable_loan(
    available_monthly_emi: float,
    annual_rate_pct: float,
    tenure_months: int,
) -> float:
    """Inverse EMI calculation: estimate max loan principal supported by a monthly EMI budget."""
    emi_budget = _validate_positive_number(available_monthly_emi, "Available monthly EMI", allow_zero=True)
    annual_rate = _validate_positive_number(annual_rate_pct, "Annual interest rate", allow_zero=True)
    n = int(tenure_months)
    if n <= 0:
        raise ValueError("Loan tenure must be greater than zero.")

    if emi_budget == 0:
        return 0.0

    if annual_rate == 0:
        return round(emi_budget * n, 2)

    monthly_rate = (annual_rate / 100.0) / 12.0
    factor = (1.0 + monthly_rate) ** n
    principal = emi_budget * (factor - 1.0) / (monthly_rate * factor)
    return round(float(principal), 2)


def calculate_loan_summary(principal: float, annual_rate_pct: float, tenure_months: int) -> dict[str, float]:
    """Return a compact dictionary with EMI, total repayment, total interest, and principal share."""
    emi = calculate_emi(principal, annual_rate_pct, tenure_months)
    total_repayment = calculate_total_repayment(emi, tenure_months)
    total_interest = calculate_total_interest(principal, total_repayment)
    interest_share = (total_interest / total_repayment * 100.0) if total_repayment > 0 else 0.0
    return {
        "principal": round(float(principal), 2),
        "annual_rate_pct": round(float(annual_rate_pct), 2),
        "tenure_months": int(tenure_months),
        "monthly_emi": emi,
        "total_interest": total_interest,
        "total_repayment": total_repayment,
        "interest_share_pct": round(interest_share, 2),
    }


def build_amortization_schedule(
    principal: float,
    annual_rate_pct: float,
    tenure_months: int,
) -> pd.DataFrame:
    """Generate a month-by-month amortization schedule DataFrame."""
    p = _validate_positive_number(principal, "Loan principal", allow_zero=True)
    annual_rate = _validate_positive_number(annual_rate_pct, "Annual interest rate", allow_zero=True)
    n = int(tenure_months)
    if n <= 0:
        raise ValueError("Loan tenure must be greater than zero.")

    emi = calculate_emi(p, annual_rate, n)
    monthly_rate = (annual_rate / 100.0) / 12.0
    balance = p
    rows: list[dict[str, float | int]] = []

    for month in range(1, n + 1):
        interest_component = balance * monthly_rate if monthly_rate > 0 else 0.0
        if month == n:
            principal_component = balance
            payment = principal_component + interest_component
            closing_balance = 0.0
        else:
            principal_component = max(0.0, emi - interest_component)
            if principal_component > balance:
                principal_component = balance
                payment = principal_component + interest_component
            else:
                payment = emi
            closing_balance = max(0.0, balance - principal_component)

        rows.append(
            {
                "month": month,
                "year": int(math.ceil(month / 12)),
                "opening_balance": round(balance, 2),
                "emi": round(payment, 2),
                "principal_paid": round(principal_component, 2),
                "interest_paid": round(interest_component, 2),
                "closing_balance": round(closing_balance, 2),
            }
        )
        balance = closing_balance

    df = pd.DataFrame(rows)
    if not df.empty:
        df["cumulative_principal"] = np.round(df["principal_paid"].cumsum(), 2)
        df["cumulative_interest"] = np.round(df["interest_paid"].cumsum(), 2)
    return df


def compare_tenures(
    principal: float,
    annual_rate_pct: float,
    tenures: Iterable[int],
) -> pd.DataFrame:
    """Compare EMI, total interest, and total repayment across multiple tenure options."""
    rows = []
    for tenure in tenures:
        if tenure <= 0:
            continue
        summary = calculate_loan_summary(principal, annual_rate_pct, int(tenure))
        summary["tenure_label"] = f"{int(tenure)} mo ({tenure / 12:.1f} yr)" if tenure >= 12 else f"{int(tenure)} mo"
        rows.append(summary)
    return pd.DataFrame(rows)
