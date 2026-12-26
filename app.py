"""Loan Checker — Python-Based Loan Eligibility Analysis System.

Educational fintech platform demonstrating Python financial calculations,
transparent rule-based eligibility analysis, Scikit-learn machine learning,
SQLite persistence, Plotly visualizations, and ReportLab PDF reports.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from modules.charts import (
    amortization_balance_chart,
    assessment_distribution_chart,
    confusion_matrix_chart,
    dti_gauge_chart,
    dti_scatter_chart,
    emi_affordability_chart,
    factor_score_chart,
    feature_importance_chart,
    income_distribution_chart,
    income_vs_debt_chart,
    loan_amount_distribution_chart,
    principal_vs_interest_donut,
    tenure_emi_comparison_chart,
)
from modules.config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_TAGLINE,
    APP_VERSION,
    ASSESSMENT_CATEGORIES,
    CATEGORY_BG_COLORS,
    CATEGORY_COLORS,
    COLORS,
    DEFAULT_ANNUAL_INTEREST_RATE,
    DISCLAIMER_TEXT,
    EDUCATION_LEVELS,
    EMPLOYMENT_STATUSES,
    EMPLOYMENT_TYPES,
    GITHUB_REPO_URL,
    MARITAL_STATUSES,
    PROPERTY_OWNERSHIP_OPTIONS,
    SAMPLE_DATA_PATH,
    SHORT_DISCLAIMER,
)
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
from modules.eligibility import assess_eligibility, validate_application
from modules.loan_calculator import (
    build_amortization_schedule,
    calculate_loan_summary,
    compare_tenures,
    format_inr,
)
from modules.model_training import (
    load_trained_model,
    predict_ml_eligibility,
    train_and_save_models,
)
from modules.report_generator import generate_pdf_report
from modules.styles import get_custom_css

PAGES = [
    "Dashboard",
    "New Loan Assessment",
    "Eligibility Results",
    "Loan Simulator",
    "Application History",
    "Model Performance",
    "About Loan Checker",
]

DEFAULT_FORM_VALUES: dict[str, Any] = {
    "form_age": 30,
    "form_employment_status": "Employed Full-Time",
    "form_education": "Graduate",
    "form_marital_status": "Single",
    "form_dependents": 0,
    "form_monthly_income": 75000,
    "form_additional_income": 5000,
    "form_existing_debt": 12000,
    "form_loan_amount": 1000000,
    "form_loan_tenure_months": 60,
    "form_credit_score": 730,
    "form_annual_interest_rate": DEFAULT_ANNUAL_INTEREST_RATE,
    "form_employment_type": "Salaried",
    "form_employment_years": 3.0,
    "form_property_ownership": "Rented",
}


# ---------------------------------------------------------------------------
# App Setup & Cached Resources
# ---------------------------------------------------------------------------


def _configure_page() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} — {APP_SUBTITLE}",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(get_custom_css(), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def _cached_model_bundle() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    return load_trained_model()


def _init_session_state() -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"
    if "latest_result" not in st.session_state:
        st.session_state["latest_result"] = None
    if "form_nonce" not in st.session_state:
        st.session_state["form_nonce"] = 0
    for key, val in DEFAULT_FORM_VALUES.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _request_navigation(page: str) -> None:
    st.session_state["pending_page"] = page


def _navigate_to(page: str) -> None:
    st.session_state["active_page"] = page
    st.session_state["nav_radio"] = page


def _reset_form_fields() -> None:
    for key, val in DEFAULT_FORM_VALUES.items():
        st.session_state[key] = val
    st.session_state["form_nonce"] += 1


# ---------------------------------------------------------------------------
# Reusable UI Helpers
# ---------------------------------------------------------------------------


def _render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="lc-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi(label: str, value: str, sub: str = "", accent: str = "") -> None:
    accent_cls = f" {accent}" if accent else ""
    sub_html = f'<div class="lc-kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="lc-kpi-card{accent_cls}">
            <div class="lc-kpi-label">{label}</div>
            <div class="lc-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_disclaimer() -> None:
    st.markdown(
        f"""
        <div class="lc-disclaimer">
            <strong>Educational Disclaimer:</strong> {DISCLAIMER_TEXT}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_history_table(df: pd.DataFrame) -> pd.DataFrame:
    display = df[
        [
            "reference_id",
            "created_at",
            "loan_amount",
            "gross_monthly_income",
            "estimated_emi",
            "post_loan_dti",
            "credit_score",
            "rule_score",
            "assessment_category",
        ]
    ].copy()
    display["created_at"] = display["created_at"].str.slice(0, 16)
    display["loan_amount"] = display["loan_amount"].apply(format_inr)
    display["gross_monthly_income"] = display["gross_monthly_income"].apply(format_inr)
    display["estimated_emi"] = display["estimated_emi"].apply(format_inr)
    display["post_loan_dti"] = display["post_loan_dti"].apply(lambda v: f"{float(v):.1f}%")
    display.columns = [
        "Reference ID",
        "Date",
        "Requested Loan",
        "Gross Income/mo",
        "Est. EMI/mo",
        "Post-Loan DTI",
        "Credit Score",
        "Rule Score",
        "Assessment Category",
    ]
    return display


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------


def _render_sidebar(model_meta: dict[str, Any] | None) -> str:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="lc-brand-box">
                <div class="lc-brand-title">Loan Checker</div>
                <div class="lc-brand-tag">{APP_TAGLINE}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "pending_page" in st.session_state:
            pending = st.session_state.pop("pending_page")
            st.session_state["active_page"] = pending
            st.session_state["nav_radio"] = pending
        elif "nav_radio" not in st.session_state:
            st.session_state["nav_radio"] = st.session_state["active_page"]

        selected = st.radio(
            "Navigation",
            PAGES,
            key="nav_radio",
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = selected

        st.markdown("---")
        stats = get_dashboard_stats()
        st.markdown(
            f"""
            <div style="font-size:0.78rem; line-height:1.6; opacity:0.9;">
                <strong>Saved Assessments:</strong> {stats['total']}<br/>
                <strong>ML Module:</strong> {"Loaded (" + model_meta['best_model_name'] + ")" if model_meta else "Rule-based only"}<br/>
                <strong>Version:</strong> v{APP_VERSION}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.caption(SHORT_DISCLAIMER)
    return selected


# ---------------------------------------------------------------------------
# Section 1: Dashboard
# ---------------------------------------------------------------------------


def _page_dashboard() -> None:
    _render_hero(
        "Overview Dashboard",
        "Real-time portfolio summary calculated directly from saved SQLite assessment records.",
    )

    stats = get_dashboard_stats()
    df = stats["df"]

    action_col1, action_col2, action_spacer = st.columns([1.4, 1.8, 3.8])
    with action_col1:
        st.button("New Loan Assessment", type="primary", width="stretch", on_click=_navigate_to, args=("New Loan Assessment",))
    with action_col2:
        if stats["total"] == 0:
            if st.button("Load Illustrative Demo Records", width="stretch"):
                inserted = seed_demo_records()
                st.success(f"Added {inserted} clearly labelled demo assessment records (IDs starting with LC-DEMO-).")
                st.rerun()

    st.write("")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        _render_kpi("Total Analyzed", str(stats["total"]), "Saved SQLite records")
    with c2:
        _render_kpi("Higher Est.", str(stats["higher"]), "Stronger profile band", "forest")
    with c3:
        _render_kpi("Moderate Est.", str(stats["moderate"]), "Balanced / review band", "gold")
    with c4:
        _render_kpi("Lower Est.", str(stats["lower"]), "Higher strain band", "danger")
    with c5:
        _render_kpi("Avg Current DTI", f"{stats['avg_dti']:.1f}%", f"Avg post-loan: {stats['avg_post_dti']:.1f}%")

    if df.empty:
        st.write("")
        st.markdown(
            """
            <div class="lc-card">
                <h3>No saved loan assessments yet</h3>
                <p style="color:#59645F; margin-bottom:0.2rem;">
                    All dashboard metrics and visualizations are computed strictly from real records in the local SQLite database.
                    Start a <strong>New Loan Assessment</strong> above, or click <strong>Load Illustrative Demo Records</strong>
                    to explore the dashboard with 6 clearly labelled sample profiles.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_disclaimer()
        return

    st.write("")
    if df["reference_id"].str.startswith("LC-DEMO-").any():
        st.info(
            "Some displayed records are **clearly labelled illustrative demo profiles** (`LC-DEMO-*`). "
            "You can inspect or delete them anytime in **Application History**."
        )

    chart_r1_c1, chart_r1_c2 = st.columns(2)
    with chart_r1_c1:
        st.plotly_chart(assessment_distribution_chart(df), width="stretch")
    with chart_r1_c2:
        st.plotly_chart(loan_amount_distribution_chart(df), width="stretch")

    chart_r2_c1, chart_r2_c2 = st.columns(2)
    with chart_r2_c1:
        st.plotly_chart(income_distribution_chart(df), width="stretch")
    with chart_r2_c2:
        st.plotly_chart(dti_scatter_chart(df), width="stretch")

    st.markdown("### Recent Application History")
    recent_df = _format_history_table(df.head(6))
    st.dataframe(recent_df, width="stretch", hide_index=True)

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Section 2: New Loan Assessment
# ---------------------------------------------------------------------------


def _page_new_assessment(model_artifact: dict[str, Any] | None) -> None:
    _render_hero(
        "New Loan Assessment",
        "Enter non-sensitive financial details to receive a transparent rule-based estimate and optional synthetic ML insight.",
    )

    st.caption(
        "Privacy Notice: Loan Checker does not ask for bank passwords, account numbers, "
        "PAN/Aadhaar/government IDs, or personal contact details."
    )

    nonce = st.session_state["form_nonce"]
    with st.form(key=f"loan_application_form_{nonce}"):
        st.markdown("#### 1. Personal Information")
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            age = st.number_input(
                "Applicant Age (yrs)",
                min_value=18,
                max_value=80,
                value=int(st.session_state["form_age"]),
                step=1,
                help="Typical lender eligibility ages range between 21 and 65 years.",
            )
        with p2:
            employment_status = st.selectbox(
                "Employment Status",
                EMPLOYMENT_STATUSES,
                index=EMPLOYMENT_STATUSES.index(st.session_state["form_employment_status"]),
            )
        with p3:
            education = st.selectbox(
                "Education Level",
                EDUCATION_LEVELS,
                index=EDUCATION_LEVELS.index(st.session_state["form_education"]),
            )
        with p4:
            marital_status = st.selectbox(
                "Marital Status",
                MARITAL_STATUSES,
                index=MARITAL_STATUSES.index(st.session_state["form_marital_status"]),
            )
        with p5:
            dependents = st.number_input(
                "Dependents",
                min_value=0,
                max_value=15,
                value=int(st.session_state["form_dependents"]),
                step=1,
                help="Number of financially dependent household members.",
            )

        st.markdown("---")
        st.markdown("#### 2. Financial Information")
        f1, f2, f3 = st.columns(3)
        with f1:
            monthly_income = st.number_input(
                "Monthly Income (₹)",
                min_value=0,
                max_value=50_000_000,
                value=int(st.session_state["form_monthly_income"]),
                step=2500,
                help="Primary monthly income before taxes / EMI deductions.",
            )
            requested_loan = st.number_input(
                "Requested Loan Amount (₹)",
                min_value=0,
                max_value=500_000_000,
                value=int(st.session_state["form_loan_amount"]),
                step=25000,
                help="Principal amount you plan to borrow.",
            )
        with f2:
            additional_income = st.number_input(
                "Additional Monthly Income (₹)",
                min_value=0,
                max_value=50_000_000,
                value=int(st.session_state["form_additional_income"]),
                step=1000,
                help="Consistent secondary income such as rental or consulting earnings.",
            )
            tenure_months = st.number_input(
                "Loan Tenure (months)",
                min_value=6,
                max_value=360,
                value=int(st.session_state["form_loan_tenure_months"]),
                step=6,
                help="Repayment duration (e.g., 60 months = 5 years, 120 months = 10 years).",
            )
        with f3:
            existing_debt = st.number_input(
                "Existing Monthly Loan Repayments (₹)",
                min_value=0,
                max_value=50_000_000,
                value=int(st.session_state["form_existing_debt"]),
                step=1000,
                help="Total monthly EMIs across existing loans or fixed debt obligations.",
            )
            credit_score = st.slider(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=int(st.session_state["form_credit_score"]),
                step=5,
                help="Illustrative credit score band (300–900). Many lenders view ≥ 750 favorably.",
            )

        st.markdown("---")
        st.markdown("#### 3. Additional Information & Rate Assumption")
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            employment_type = st.selectbox(
                "Employment Type",
                EMPLOYMENT_TYPES,
                index=EMPLOYMENT_TYPES.index(st.session_state["form_employment_type"]),
            )
        with a2:
            employment_years = st.number_input(
                "Years of Employment",
                min_value=0.0,
                max_value=55.0,
                value=float(st.session_state["form_employment_years"]),
                step=0.5,
                help="Total continuous years in your current job or business.",
            )
        with a3:
            property_ownership = st.selectbox(
                "Property Ownership Status",
                PROPERTY_OWNERSHIP_OPTIONS,
                index=PROPERTY_OWNERSHIP_OPTIONS.index(st.session_state["form_property_ownership"]),
            )
        with a4:
            annual_rate = st.number_input(
                "Illustrative Interest Rate (% p.a.)",
                min_value=0.0,
                max_value=36.0,
                value=float(st.session_state["form_annual_interest_rate"]),
                step=0.25,
                help="Supports 0% for interest-free loan calculations.",
            )

        st.write("")
        btn_col1, btn_col2, btn_spacer = st.columns([1.4, 1.1, 4.0])
        with btn_col1:
            submitted = st.form_submit_button("Analyze Eligibility", type="primary", width="stretch")
        with btn_col2:
            reset_clicked = st.form_submit_button("Reset Form", width="stretch")

    if reset_clicked:
        _reset_form_fields()
        st.rerun()

    if submitted:
        application = {
            "age": int(age),
            "employment_status": employment_status,
            "education": education,
            "marital_status": marital_status,
            "dependents": int(dependents),
            "monthly_income": float(monthly_income),
            "additional_income": float(additional_income),
            "existing_debt": float(existing_debt),
            "loan_amount": float(requested_loan),
            "loan_tenure_months": int(tenure_months),
            "credit_score": int(credit_score),
            "employment_type": employment_type,
            "employment_years": float(employment_years),
            "property_ownership": property_ownership,
            "annual_interest_rate": float(annual_rate),
        }

        # Persist current form values for seamless editing
        st.session_state["form_age"] = age
        st.session_state["form_employment_status"] = employment_status
        st.session_state["form_education"] = education
        st.session_state["form_marital_status"] = marital_status
        st.session_state["form_dependents"] = dependents
        st.session_state["form_monthly_income"] = monthly_income
        st.session_state["form_additional_income"] = additional_income
        st.session_state["form_existing_debt"] = existing_debt
        st.session_state["form_loan_amount"] = requested_loan
        st.session_state["form_loan_tenure_months"] = tenure_months
        st.session_state["form_credit_score"] = credit_score
        st.session_state["form_employment_type"] = employment_type
        st.session_state["form_employment_years"] = employment_years
        st.session_state["form_property_ownership"] = property_ownership
        st.session_state["form_annual_interest_rate"] = annual_rate

        errors = validate_application(application)
        if errors:
            for err in errors:
                st.error(err)
            return

        assessment = assess_eligibility(application, annual_rate_pct=annual_rate)
        ml_result = predict_ml_eligibility(application, model_artifact, annual_rate_pct=annual_rate)
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ref_id = save_application(assessment=assessment, ml_result=ml_result, created_at=created_at)

        st.session_state["latest_result"] = {
            "reference_id": ref_id,
            "created_at": created_at,
            "assessment": assessment,
            "ml_result": ml_result,
        }
        _request_navigation("Eligibility Results")
        st.rerun()

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Section 3: Eligibility Results
# ---------------------------------------------------------------------------


def _page_eligibility_results() -> None:
    _render_hero(
        "Eligibility Results",
        "Detailed rule-based assessment breakdown, affordability charts, companion synthetic ML estimate, and downloadable PDF report.",
    )

    records_df = list_applications()
    result_bundle = st.session_state.get("latest_result")

    if not records_df.empty:
        options = list(records_df["reference_id"])
        default_idx = 0
        if result_bundle and result_bundle.get("reference_id") in options:
            default_idx = options.index(result_bundle["reference_id"])

        sel_col, btn_col = st.columns([3.5, 1.5])
        with sel_col:
            chosen_ref = st.selectbox(
                "View Assessment Record",
                options=options,
                index=default_idx,
                format_func=lambda r: (
                    f"{r} — {records_df.loc[records_df['reference_id'] == r, 'assessment_category'].iloc[0]} "
                    f"({format_inr(records_df.loc[records_df['reference_id'] == r, 'loan_amount'].iloc[0])})"
                ),
            )
        with btn_col:
            st.write("")
            st.write("")
            st.button("Start New Assessment", width="stretch", on_click=_navigate_to, args=("New Loan Assessment",))

        loaded = get_application_by_ref(chosen_ref)
        if loaded is not None:
            result_bundle = loaded
            st.session_state["latest_result"] = loaded

    if not result_bundle:
        st.info("No assessment available yet. Complete **New Loan Assessment** to generate your first eligibility report.")
        st.button("Go to New Loan Assessment", type="primary", on_click=_navigate_to, args=("New Loan Assessment",))
        _render_disclaimer()
        return

    assessment = result_bundle["assessment"]
    ml_result = result_bundle.get("ml_result", {})
    ref_id = result_bundle["reference_id"]
    created_at = result_bundle["created_at"]
    category = assessment["category"]
    cat_color = CATEGORY_COLORS.get(category, COLORS["navy"])
    cat_bg = CATEGORY_BG_COLORS.get(category, COLORS["mint"])

    # Prominent Assessment Banner
    st.markdown(
        f"""
        <div class="lc-result-banner" style="background:{cat_bg}; border-left:6px solid {cat_color};">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
                <div style="flex:1; min-width:260px;">
                    <span class="lc-badge" style="background:{cat_color}; color:white;">Rule-Based Estimate</span>
                    <h2 style="margin:0.15rem 0 0.35rem 0; color:{COLORS['navy']}; font-size:1.45rem;">{category}</h2>
                    <p style="margin:0; color:{COLORS['charcoal']}; font-size:0.93rem;">{assessment['summary']}</p>
                    <p style="margin:0.4rem 0 0 0; font-size:0.78rem; color:{COLORS['muted_text']};">
                        Reference ID: <strong>{ref_id}</strong> &nbsp;|&nbsp; Assessed: {created_at} &nbsp;|&nbsp;
                        Assumed Rate: {assessment['annual_rate_pct']:.2f}% p.a.
                    </p>
                </div>
                <div style="text-align:center; background:white; border:1px solid {COLORS['border']}; border-radius:10px; padding:0.7rem 1.2rem; min-width:128px;">
                    <div style="font-size:0.7rem; font-weight:700; color:{COLORS['muted_text']}; text-transform:uppercase;">Illustrative Score</div>
                    <div style="font-size:2rem; font-weight:800; color:{COLORS['navy']}; line-height:1.1;">{assessment['score']}<span style="font-size:1rem; color:{COLORS['muted_text']};">/100</span></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # PDF Download Action Bar
    dl_col1, dl_col2, dl_spacer = st.columns([1.8, 1.8, 3.4])
    pdf_bytes = generate_pdf_report(assessment, ref_id, created_at, ml_result=ml_result)
    with dl_col1:
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=f"LoanChecker_Report_{ref_id}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with dl_col2:
        single_row = pd.DataFrame(
            [
                {
                    "reference_id": ref_id,
                    "created_at": created_at,
                    "assessment_category": category,
                    "rule_score": assessment["score"],
                    "loan_amount": assessment["loan_amount"],
                    "loan_tenure_months": assessment["loan_tenure_months"],
                    "annual_rate_pct": assessment["annual_rate_pct"],
                    "estimated_emi": assessment["estimated_emi"],
                    "current_dti": assessment["current_dti"],
                    "post_loan_dti": assessment["post_loan_dti"],
                    "total_interest": assessment["total_interest"],
                    "total_repayment": assessment["total_repayment"],
                }
            ]
        )
        st.download_button(
            label="Export Summary CSV",
            data=export_records_to_csv_bytes(single_row),
            file_name=f"LoanChecker_Summary_{ref_id}.csv",
            mime="text/csv",
            width="stretch",
        )

    st.write("")

    # Primary Financial Metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        _render_kpi("Estimated Monthly EMI", format_inr(assessment["estimated_emi"]), f"{assessment['loan_tenure_months']} months tenure", "forest")
    with m2:
        _render_kpi("Current DTI Ratio", f"{assessment['current_dti']:.1f}%", f"Existing debt: {format_inr(assessment['existing_monthly_debt'])}/mo")
    with m3:
        dti_accent = "forest" if assessment["post_loan_dti"] <= 40 else ("gold" if assessment["post_loan_dti"] <= 55 else "danger")
        _render_kpi("Post-Loan DTI Ratio", f"{assessment['post_loan_dti']:.1f}%", "Existing + proposed EMI", dti_accent)
    with m4:
        _render_kpi("Repayment Capacity", format_inr(assessment["monthly_repayment_capacity"]), "Illustrative 45% DTI headroom")

    st.write("")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        _render_kpi("Requested Loan", format_inr(assessment["loan_amount"]), f"{assessment['loan_to_income_ratio']:.2f}× annual income")
    with s2:
        _render_kpi("Total Repayment", format_inr(assessment["total_repayment"]), "Principal + interest")
    with s3:
        _render_kpi("Estimated Total Interest", format_inr(assessment["total_interest"]), f"At {assessment['annual_rate_pct']:.2f}% p.a.", "gold")
    with s4:
        _render_kpi("Est. Affordable Loan", format_inr(assessment["estimated_max_loan"]), "At 45% total DTI ceiling")

    st.write("")

    # Clearly Distinguished Companion ML Prediction
    if ml_result and ml_result.get("available"):
        st.markdown(
            f"""
            <div class="lc-card" style="border-left:4px solid {COLORS['gold_dark']}; background:{COLORS['gold_soft']};">
                <h3>Companion Machine Learning Prediction (Separate from Rule-Based Score)</h3>
                <p style="margin:0; font-size:0.9rem; color:{COLORS['charcoal']};">
                    <strong>Model:</strong> {ml_result.get('model_name')} &nbsp;|&nbsp;
                    <strong>Estimated Band:</strong> {ml_result.get('ml_band')} &nbsp;|&nbsp;
                    <strong>Synthetic Model Probability:</strong> {ml_result.get('probability_pct', 0):.1f}%
                </p>
                <p style="margin:0.35rem 0 0 0; font-size:0.78rem; color:{COLORS['muted_text']};">
                    Trained strictly on clearly labelled synthetic educational data — NOT real bank underwriting records.
                    Always compare against the transparent rule-based factors below.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(
            "Companion machine learning prediction is not attached to this record. "
            "Showing the transparent rule-based assessment only."
        )

    # Interactive Charts
    vc1, vc2 = st.columns(2)
    with vc1:
        st.plotly_chart(dti_gauge_chart(assessment["current_dti"], assessment["post_loan_dti"]), width="stretch")
    with vc2:
        st.plotly_chart(factor_score_chart(assessment["factor_breakdown"]), width="stretch")

    vc3, vc4 = st.columns(2)
    with vc3:
        st.plotly_chart(
            income_vs_debt_chart(
                assessment["gross_monthly_income"],
                assessment["existing_monthly_debt"],
                assessment["estimated_emi"],
            ),
            width="stretch",
        )
    with vc4:
        st.plotly_chart(
            emi_affordability_chart(
                assessment["estimated_emi"],
                assessment["monthly_repayment_capacity"],
                assessment["existing_monthly_debt"],
                assessment["gross_monthly_income"],
            ),
            width="stretch",
        )

    # Qualitative Insights
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown("#### Positive Financial Factors")
        for item in assessment["positive_factors"]:
            st.markdown(f'<div class="lc-list-item positive">{item}</div>', unsafe_allow_html=True)
    with ic2:
        st.markdown("#### Factors That May Reduce Eligibility")
        for item in assessment["risk_factors"]:
            st.markdown(f'<div class="lc-list-item risk">{item}</div>', unsafe_allow_html=True)
    with ic3:
        st.markdown("#### Suggestions to Improve Affordability")
        for item in assessment["suggestions"]:
            st.markdown(f'<div class="lc-list-item tip">{item}</div>', unsafe_allow_html=True)

    with st.expander("View Detailed Rule-Based Factor Table"):
        fb_df = pd.DataFrame(assessment["factor_breakdown"])
        fb_df.columns = ["Factor", "Points Earned", "Max Points", "Status", "Explanation"]
        st.dataframe(fb_df, width="stretch", hide_index=True)

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Section 4: Loan Repayment Simulator
# ---------------------------------------------------------------------------


def _page_loan_simulator() -> None:
    _render_hero(
        "Loan Repayment Simulator",
        "Adjust principal, interest rate (including 0%), and tenure to explore monthly EMI and long-term interest trade-offs in real time.",
    )

    ctrl_col, res_col = st.columns([1.2, 2.0])
    with ctrl_col:
        st.markdown('<div class="lc-card"><h3>Simulation Parameters</h3></div>', unsafe_allow_html=True)
        sim_amount = st.slider(
            "Loan Amount (₹)",
            min_value=50_000,
            max_value=15_000_000,
            value=1_500_000,
            step=50_000,
            format="₹%d",
        )
        sim_rate = st.slider(
            "Annual Interest Rate (% p.a.)",
            min_value=0.0,
            max_value=24.0,
            value=10.5,
            step=0.25,
            help="Set to 0.0% to test interest-free repayment.",
        )
        sim_tenure = st.slider(
            "Repayment Duration (months)",
            min_value=6,
            max_value=360,
            value=120,
            step=6,
        )
        st.caption(f"Selected duration: **{sim_tenure} months ({sim_tenure / 12:.1f} years)**")

    summary = calculate_loan_summary(sim_amount, sim_rate, sim_tenure)
    schedule_df = build_amortization_schedule(sim_amount, sim_rate, sim_tenure)

    with res_col:
        k1, k2, k3 = st.columns(3)
        with k1:
            _render_kpi("Monthly EMI", format_inr(summary["monthly_emi"]), f"{sim_tenure} monthly payments", "forest")
        with k2:
            _render_kpi("Total Interest", format_inr(summary["total_interest"]), f"{summary['interest_share_pct']:.1f}% of total outflow", "gold")
        with k3:
            _render_kpi("Total Repayment", format_inr(summary["total_repayment"]), "Principal + total interest")

        st.write("")
        st.plotly_chart(principal_vs_interest_donut(sim_amount, summary["total_interest"]), width="stretch")

    tenure_options = sorted({12, 24, 36, 60, 84, 120, 180, 240, int(sim_tenure)})
    compare_df = compare_tenures(sim_amount, sim_rate, tenure_options)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(tenure_emi_comparison_chart(compare_df), width="stretch")
    with c_right:
        st.plotly_chart(amortization_balance_chart(schedule_df), width="stretch")

    st.markdown("### Repayment Summary Across Tenures")
    comp_display = compare_df[["tenure_label", "monthly_emi", "total_interest", "total_repayment", "interest_share_pct"]].copy()
    comp_display["monthly_emi"] = comp_display["monthly_emi"].apply(format_inr)
    comp_display["total_interest"] = comp_display["total_interest"].apply(format_inr)
    comp_display["total_repayment"] = comp_display["total_repayment"].apply(format_inr)
    comp_display["interest_share_pct"] = comp_display["interest_share_pct"].apply(lambda v: f"{v:.1f}%")
    comp_display.columns = ["Tenure", "Monthly EMI", "Total Interest", "Total Repayment", "Interest Share"]
    st.dataframe(comp_display, width="stretch", hide_index=True)

    with st.expander("View Full Monthly Amortization Schedule"):
        st.dataframe(schedule_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Amortization CSV",
            data=export_records_to_csv_bytes(schedule_df),
            file_name=f"LoanChecker_Schedule_{sim_amount}_{sim_tenure}m.csv",
            mime="text/csv",
        )

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Section 5: Application History
# ---------------------------------------------------------------------------


def _page_application_history() -> None:
    _render_hero(
        "Application History",
        "Search, filter, inspect, export, or delete previously saved SQLite eligibility assessments.",
    )

    all_df = list_applications()
    if all_df.empty:
        st.info("No saved application records found yet.")
        col1, col2 = st.columns([1.4, 1.8])
        with col1:
            st.button("Create First Assessment", type="primary", on_click=_navigate_to, args=("New Loan Assessment",))
        with col2:
            if st.button("Load Illustrative Demo Records"):
                seed_demo_records()
                st.rerun()
        _render_disclaimer()
        return

    f1, f2, f3 = st.columns([1.6, 1.2, 1.2])
    with f1:
        cat_filter = st.selectbox("Filter by Assessment Category", ["All Categories"] + ASSESSMENT_CATEGORIES)
    with f2:
        default_start = date.today() - timedelta(days=90)
        min_record_date = pd.to_datetime(all_df["created_at"]).dt.date.min()
        start_d = st.date_input("From Date", value=min(default_start, min_record_date))
    with f3:
        max_record_date = pd.to_datetime(all_df["created_at"]).dt.date.max()
        end_d = st.date_input("To Date", value=max(date.today(), max_record_date))

    filtered_df = list_applications(
        category=cat_filter,
        start_date=start_d.strftime("%Y-%m-%d") if start_d else None,
        end_date=end_d.strftime("%Y-%m-%d") if end_d else None,
    )

    st.caption(f"Showing **{len(filtered_df)}** of **{len(all_df)}** total saved record(s).")

    if filtered_df.empty:
        st.warning("No records match the selected date range and category filters.")
        _render_disclaimer()
        return

    st.dataframe(_format_history_table(filtered_df), width="stretch", hide_index=True)

    # Export & Record Management Actions
    act_col1, act_col2 = st.columns(2)
    with act_col1:
        st.download_button(
            "Export Filtered Records to CSV",
            data=export_records_to_csv_bytes(filtered_df),
            file_name=f"LoanChecker_History_{date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown("---")
    st.markdown("### Inspect or Delete Records")
    ins_col, del_col = st.columns(2)
    ref_list = list(filtered_df["reference_id"])

    with ins_col:
        selected_view_ref = st.selectbox("Select Record to Inspect", options=ref_list)
        if st.button("Open Full Assessment Report", type="primary", width="stretch"):
            loaded = get_application_by_ref(selected_view_ref)
            if loaded is not None:
                st.session_state["latest_result"] = loaded
                _request_navigation("Eligibility Results")
                st.rerun()

    with del_col:
        refs_to_delete = st.multiselect("Select Record(s) to Delete", options=ref_list)
        if st.button("Delete Selected Records", width="stretch", disabled=len(refs_to_delete) == 0):
            removed = delete_applications(refs_to_delete)
            if (
                st.session_state.get("latest_result")
                and st.session_state["latest_result"].get("reference_id") in refs_to_delete
            ):
                st.session_state["latest_result"] = None
            st.success(f"Deleted {removed} record(s) from SQLite history.")
            st.rerun()

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Section 6: Model Performance
# ---------------------------------------------------------------------------


def _page_model_performance(model_artifact: dict[str, Any] | None, model_meta: dict[str, Any] | None) -> None:
    _render_hero(
        "Machine Learning Model Performance",
        "Evaluation metrics comparing Logistic Regression, Decision Tree, and Random Forest trained strictly on synthetic educational data.",
    )

    st.warning(
        "**Synthetic Data Disclosure:** Machine learning models in Loan Checker are trained exclusively on "
        "a programmatically generated synthetic dataset (`data/sample_loan_data.csv`). They do **not** represent "
        "real bank applicant records or underwriting decisions, and user-submitted applications are **never** fed "
        "back into model training."
    )

    if model_meta is None:
        st.info("No saved ML model metadata was found. You can train the educational pipeline below.")
        if st.button("Train Synthetic ML Models", type="primary"):
            with st.spinner("Generating synthetic dataset and training classifiers..."):
                train_and_save_models()
                st.cache_resource.clear()
            st.success("Training complete! Model saved with Joblib.")
            st.rerun()
        _render_disclaimer()
        return

    k1, k2, k3, k4 = st.columns(4)
    best_name = model_meta["best_model_name"]
    best_metrics = model_meta["models"][best_name]
    with k1:
        _render_kpi("Active Saved Model", best_name, f"Saved: {model_meta['trained_at']}", "forest")
    with k2:
        _render_kpi("Test Accuracy", f"{best_metrics['accuracy'] * 100:.1f}%", f"{model_meta['test_rows']} held-out rows")
    with k3:
        _render_kpi("F1-Score", f"{best_metrics['f1_score'] * 100:.1f}%", f"Precision: {best_metrics['precision']*100:.1f}% | Recall: {best_metrics['recall']*100:.1f}%")
    with k4:
        auc_txt = f"{best_metrics['roc_auc']:.3f}" if best_metrics.get("roc_auc") is not None else "N/A"
        _render_kpi("ROC-AUC", auc_txt, f"Dataset rows: {model_meta['dataset_rows']}", "gold")

    st.write("")
    st.markdown("### Algorithm Comparison (Held-Out Test Set)")
    comp_rows = []
    for name, metrics in model_meta["models"].items():
        comp_rows.append(
            {
                "Algorithm": f"{name} (Selected)" if name == best_name else name,
                "Accuracy": f"{metrics['accuracy'] * 100:.2f}%",
                "Precision": f"{metrics['precision'] * 100:.2f}%",
                "Recall": f"{metrics['recall'] * 100:.2f}%",
                "F1-Score": f"{metrics['f1_score'] * 100:.2f}%",
                "ROC-AUC": f"{metrics['roc_auc']:.4f}" if metrics.get("roc_auc") is not None else "N/A",
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        selected_algo = st.selectbox("Inspect Confusion Matrix For", list(model_meta["models"].keys()), index=list(model_meta["models"].keys()).index(best_name))
        cm = model_meta["models"][selected_algo]["confusion_matrix"]
        st.plotly_chart(confusion_matrix_chart(cm, selected_algo), width="stretch")
    with c2:
        if model_meta.get("feature_importance"):
            st.plotly_chart(
                feature_importance_chart(model_meta["feature_importance"], best_name),
                width="stretch",
            )

    with st.expander("Dataset & Preprocessing Pipeline Details"):
        st.markdown(f"- **Dataset Source:** {model_meta['dataset_source']}")
        st.markdown(f"- **Train / Test Split:** {model_meta['train_rows']} training rows / {model_meta['test_rows']} testing rows (stratified 80/20)")
        st.markdown(f"- **Positive Class Rate:** {model_meta['positive_class_rate'] * 100:.1f}%")
        st.markdown("- **Numerical Pipeline:** Median imputation (`SimpleImputer`) + `StandardScaler`")
        st.markdown("- **Categorical Pipeline:** Most-frequent imputation + `OneHotEncoder(handle_unknown='ignore')`")
        if model_meta.get("missing_values_imputed"):
            st.markdown(f"- **Injected Missing Values Handled:** `{model_meta['missing_values_imputed']}`")
        if SAMPLE_DATA_PATH.exists():
            sample_preview = pd.read_csv(SAMPLE_DATA_PATH).head(8)
            st.dataframe(sample_preview, width="stretch", hide_index=True)

    st.write("")
    if st.button("Retrain Models on Synthetic Dataset"):
        with st.spinner("Retraining Logistic Regression, Decision Tree, and Random Forest..."):
            train_and_save_models()
            st.cache_resource.clear()
        st.success("Models retrained and Joblib artifact updated.")
        st.rerun()

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Section 7: About Loan Checker
# ---------------------------------------------------------------------------


def _page_about() -> None:
    _render_hero(
        f"About {APP_NAME}",
        APP_TAGLINE,
    )

    col1, col2 = st.columns([1.4, 1.0])
    with col1:
        st.markdown(
            """
            <div class="lc-card">
                <h3>What Loan Checker Demonstrates</h3>
                <p style="font-size:0.92rem; line-height:1.55;">
                    <strong>Loan Checker</strong> is an educational Python fintech platform built for exploring
                    personal borrowing affordability. It combines deterministic financial mathematics, a transparent
                    rule-based assessment engine, a Scikit-learn classification pipeline trained on clearly labelled
                    synthetic data, interactive Plotly analytics, SQLite history storage, and downloadable ReportLab PDFs.
                </p>
                <p style="font-size:0.92rem; line-height:1.55; margin-bottom:0;">
                    Every assessment clearly distinguishes <strong>transparent rule-based scoring</strong> from
                    the optional <strong>synthetic machine learning estimate</strong>. No sensitive banking credentials
                    or government identity numbers are ever collected.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Core Financial Formulas")
        st.markdown("**1. Equated Monthly Installment (EMI)**")
        st.markdown('<div class="lc-formula">EMI = P × R × (1 + R)^N / ((1 + R)^N − 1)</div>', unsafe_allow_html=True)
        st.caption("Where P = Loan principal, R = Monthly interest rate (annual rate / 12 / 100), N = Number of monthly payments. When R = 0%, EMI = P / N.")

        st.markdown("**2. Debt-to-Income Ratio (DTI)**")
        st.markdown('<div class="lc-formula">DTI (%) = (Existing Monthly Debt Payments / Gross Monthly Income) × 100</div>', unsafe_allow_html=True)

        st.markdown("**3. Estimated Post-Loan DTI**")
        st.markdown('<div class="lc-formula">Post-Loan DTI (%) = ((Existing Monthly Debt + Proposed EMI) / Gross Monthly Income) × 100</div>', unsafe_allow_html=True)

    with col2:
        st.markdown(
            f"""
            <div class="lc-card">
                <h3>Technology Stack</h3>
                <ul style="font-size:0.9rem; line-height:1.7; padding-left:1.2rem; margin:0;">
                    <li><strong>UI Framework:</strong> Streamlit</li>
                    <li><strong>Data & Math:</strong> Pandas & NumPy</li>
                    <li><strong>Machine Learning:</strong> Scikit-learn & Joblib</li>
                    <li><strong>Visualizations:</strong> Plotly</li>
                    <li><strong>Database:</strong> SQLite (standard library)</li>
                    <li><strong>PDF Reports:</strong> ReportLab</li>
                    <li><strong>Testing:</strong> pytest</li>
                </ul>
                <p style="margin-top:0.85rem; font-size:0.85rem;">
                    Source Code: <a href="{GITHUB_REPO_URL}" target="_blank">GitHub Repository</a>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="lc-card">
                <h3>Visual Identity Palette</h3>
                <div style="display:grid; grid-template-columns:repeat(2,1fr); gap:0.5rem; font-size:0.8rem;">
                    <div style="background:{COLORS['navy']}; color:white; padding:0.5rem; border-radius:6px;">Deep Navy<br/><code>{COLORS['navy']}</code></div>
                    <div style="background:{COLORS['forest']}; color:white; padding:0.5rem; border-radius:6px;">Forest Green<br/><code>{COLORS['forest']}</code></div>
                    <div style="background:{COLORS['mint']}; color:{COLORS['charcoal']}; padding:0.5rem; border-radius:6px; border:1px solid {COLORS['border']};">Soft Mint<br/><code>{COLORS['mint']}</code></div>
                    <div style="background:{COLORS['warm_white']}; color:{COLORS['charcoal']}; padding:0.5rem; border-radius:6px; border:1px solid {COLORS['border']};">Warm White<br/><code>{COLORS['warm_white']}</code></div>
                    <div style="background:{COLORS['gold']}; color:{COLORS['charcoal']}; padding:0.5rem; border-radius:6px;">Muted Gold<br/><code>{COLORS['gold']}</code></div>
                    <div style="background:{COLORS['charcoal']}; color:white; padding:0.5rem; border-radius:6px;">Charcoal<br/><code>{COLORS['charcoal']}</code></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    _render_disclaimer()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    _configure_page()
    init_db()
    _init_session_state()

    model_artifact, model_meta = _cached_model_bundle()
    active_page = _render_sidebar(model_meta)

    if active_page == "Dashboard":
        _page_dashboard()
    elif active_page == "New Loan Assessment":
        _page_new_assessment(model_artifact)
    elif active_page == "Eligibility Results":
        _page_eligibility_results()
    elif active_page == "Loan Simulator":
        _page_loan_simulator()
    elif active_page == "Application History":
        _page_application_history()
    elif active_page == "Model Performance":
        _page_model_performance(model_artifact, model_meta)
    elif active_page == "About Loan Checker":
        _page_about()


if __name__ == "__main__":
    main()
