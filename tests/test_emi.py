"""Unit tests for EMI, zero-interest, DTI, and repayment calculations."""

import pytest

from modules.loan_calculator import (
    build_amortization_schedule,
    calculate_dti,
    calculate_emi,
    calculate_loan_summary,
    calculate_post_loan_dti,
    calculate_repayment_capacity,
    calculate_total_interest,
    calculate_total_repayment,
    compare_tenures,
    estimate_max_affordable_loan,
    format_inr,
)


def test_standard_emi_calculation():
    # ₹10,00,000 at 10% p.a. for 120 months ≈ ₹13,215.07
    emi = calculate_emi(1_000_000, 10.0, 120)
    assert abs(emi - 13_215.07) < 0.05


def test_zero_interest_emi():
    emi = calculate_emi(120_000, 0.0, 12)
    assert emi == 10_000.0
    summary = calculate_loan_summary(120_000, 0.0, 12)
    assert summary["total_interest"] == 0.0
    assert summary["total_repayment"] == 120_000.0


def test_zero_principal_emi():
    assert calculate_emi(0.0, 10.5, 60) == 0.0


def test_invalid_emi_inputs():
    with pytest.raises(ValueError):
        calculate_emi(-50_000, 10.0, 24)
    with pytest.raises(ValueError):
        calculate_emi(50_000, -5.0, 24)
    with pytest.raises(ValueError):
        calculate_emi(50_000, 10.0, 0)
    with pytest.raises(ValueError):
        calculate_emi(50_000, 10.0, 12.5)  # type: ignore[arg-type]


def test_dti_and_post_loan_dti():
    assert calculate_dti(20_000, 100_000) == 20.0
    assert calculate_post_loan_dti(20_000, 15_000, 100_000) == 35.0


def test_invalid_dti_inputs():
    with pytest.raises(ValueError):
        calculate_dti(10_000, 0)
    with pytest.raises(ValueError):
        calculate_dti(-1_000, 50_000)


def test_repayment_capacity_and_max_loan():
    cap = calculate_repayment_capacity(100_000, 15_000, max_dti_pct=45.0)
    assert cap == 30_000.0
    assert calculate_repayment_capacity(50_000, 30_000, max_dti_pct=45.0) == 0.0

    # Round-trip inverse EMI
    principal = estimate_max_affordable_loan(13_215.07, 10.0, 120)
    assert abs(principal - 1_000_000) < 10.0
    assert estimate_max_affordable_loan(10_000, 0.0, 12) == 120_000.0


def test_total_repayment_and_interest():
    total = calculate_total_repayment(10_000, 12)
    assert total == 120_000.0
    assert calculate_total_interest(100_000, total) == 20_000.0


def test_amortization_schedule_balances_to_zero():
    df = build_amortization_schedule(500_000, 9.5, 36)
    assert len(df) == 36
    assert df.iloc[-1]["closing_balance"] == 0.0
    assert abs(df["principal_paid"].sum() - 500_000.0) < 0.05


def test_compare_tenures_monotonic_interest():
    df = compare_tenures(1_000_000, 10.5, [24, 60, 120])
    assert len(df) == 3
    assert df.iloc[0]["monthly_emi"] > df.iloc[2]["monthly_emi"]
    assert df.iloc[0]["total_interest"] < df.iloc[2]["total_interest"]


def test_format_inr():
    assert format_inr(1_250_000) == "₹12,50,000"
    assert format_inr(950) == "₹950"
    assert format_inr(-25_000) == "-₹25,000"
