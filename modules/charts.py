"""Branded interactive Plotly chart builders for Loan Checker."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.config import ASSESSMENT_CATEGORIES, CATEGORY_COLORS, COLORS

_BASE_FONT = dict(family="Inter, Segoe UI, system-ui, sans-serif", color=COLORS["charcoal"], size=12)


def _apply_theme(fig: go.Figure, title: str = "", height: int = 330) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["navy"], family="Inter, Segoe UI, sans-serif"), x=0.01, xanchor="left"),
        height=height,
        margin=dict(l=16, r=16, t=44 if title else 18, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=_BASE_FONT,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.24,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        hoverlabel=dict(bgcolor=COLORS["navy"], font_color="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["border"], tickfont=dict(size=11, color=COLORS["muted_text"]))
    fig.update_yaxes(gridcolor="#E8EEEA", zerolinecolor=COLORS["border"], tickfont=dict(size=11, color=COLORS["muted_text"]))
    return fig


def assessment_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Donut chart showing saved application counts across estimated eligibility categories."""
    counts = df["assessment_category"].value_counts() if not df.empty else pd.Series(dtype=int)
    labels = [cat for cat in ASSESSMENT_CATEGORIES if counts.get(cat, 0) > 0]
    values = [int(counts.get(cat, 0)) for cat in labels]
    colors = [CATEGORY_COLORS[cat] for cat in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color=COLORS["card_white"], width=2)),
                textinfo="value+percent",
                textfont=dict(size=12, color="white"),
                hovertemplate="<b>%{label}</b><br>Applications: %{value}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{sum(values)}</b><br><span style='font-size:11px;color:#59645F'>Total</span>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color=COLORS["navy"]),
        showarrow=False,
    )
    return _apply_theme(fig, "Assessment Distribution", height=320)


def loan_amount_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Histogram of requested loan amounts colored by assessment category."""
    fig = px.histogram(
        df,
        x="loan_amount",
        color="assessment_category",
        nbins=min(12, max(5, len(df))),
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"assessment_category": ASSESSMENT_CATEGORIES},
        labels={"loan_amount": "Requested Loan Amount (₹)", "assessment_category": "Category"},
    )
    fig.update_layout(barmode="stack", bargap=0.14)
    fig.update_traces(hovertemplate="Loan Range: ₹%{x:,.0f}<br>Count: %{y}<extra></extra>")
    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_yaxes(title="Applications", dtick=1)
    return _apply_theme(fig, "Loan Amount Distribution", height=320)


def income_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Bar/histogram comparing gross monthly income distribution across applications."""
    fig = px.histogram(
        df,
        x="gross_monthly_income",
        nbins=min(10, max(5, len(df))),
        color_discrete_sequence=[COLORS["navy"]],
        labels={"gross_monthly_income": "Gross Monthly Income (₹)"},
    )
    fig.update_layout(bargap=0.16, showlegend=False)
    fig.update_traces(
        marker_line_color=COLORS["card_white"],
        marker_line_width=1,
        hovertemplate="Income: ₹%{x:,.0f}<br>Applicants: %{y}<extra></extra>",
    )
    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
    fig.update_yaxes(title="Applications", dtick=1)
    return _apply_theme(fig, "Gross Monthly Income Distribution", height=310)


def income_vs_debt_chart(
    gross_monthly_income: float,
    existing_debt: float,
    estimated_emi: float,
) -> go.Figure:
    """Grouped bar/stacked visual comparing income against existing debt and proposed EMI."""
    surplus = max(0.0, gross_monthly_income - existing_debt - estimated_emi)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Gross Monthly Income",
            x=["Monthly Cash Flow"],
            y=[gross_monthly_income],
            marker_color=COLORS["navy"],
            text=[f"₹{gross_monthly_income:,.0f}"],
            textposition="auto",
            width=0.32,
            hovertemplate="Gross Income: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Existing Debt",
            x=["Monthly Obligations"],
            y=[existing_debt],
            marker_color=COLORS["gold"],
            text=[f"₹{existing_debt:,.0f}"] if existing_debt > 0 else [""],
            textposition="inside",
            width=0.32,
            hovertemplate="Existing Debt: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Proposed EMI",
            x=["Monthly Obligations"],
            y=[estimated_emi],
            marker_color=COLORS["forest"],
            text=[f"₹{estimated_emi:,.0f}"],
            textposition="inside",
            width=0.32,
            hovertemplate="Proposed EMI: ₹%{y:,.0f}<extra></extra>",
        )
    )
    if surplus > 0:
        fig.add_trace(
            go.Bar(
                name="Remaining Surplus",
                x=["Monthly Obligations"],
                y=[surplus],
                marker_color=COLORS["mint"],
                marker_line=dict(color=COLORS["forest"], width=1),
                text=[f"₹{surplus:,.0f}"],
                textposition="inside",
                textfont=dict(color=COLORS["charcoal"]),
                width=0.32,
                hovertemplate="Remaining Surplus: ₹%{y:,.0f}<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f", title="Amount (₹ / month)")
    return _apply_theme(fig, "Income vs. Monthly Obligations", height=330)


def emi_affordability_chart(
    estimated_emi: float,
    repayment_capacity: float,
    existing_debt: float,
    gross_monthly_income: float,
) -> go.Figure:
    """Horizontal bar comparison of proposed EMI against illustrative repayment capacity."""
    max_total_45 = gross_monthly_income * 0.45
    fig = go.Figure(
        data=[
            go.Bar(
                y=["Proposed EMI", "Available Capacity<br>(at 45% DTI Cap)", "Existing + Proposed", "45% DTI Limit"],
                x=[estimated_emi, repayment_capacity, existing_debt + estimated_emi, max_total_45],
                orientation="h",
                marker_color=[
                    COLORS["forest"] if estimated_emi <= repayment_capacity else COLORS["danger"],
                    COLORS["mint"],
                    COLORS["navy"] if (existing_debt + estimated_emi) <= max_total_45 else COLORS["gold_dark"],
                    COLORS["gold"],
                ],
                marker_line=dict(color=COLORS["border"], width=1),
                text=[f"₹{v:,.0f}" for v in [estimated_emi, repayment_capacity, existing_debt + estimated_emi, max_total_45]],
                textposition="outside",
                hovertemplate="%{y}: ₹%{x:,.0f}/month<extra></extra>",
            )
        ]
    )
    max_val = max(estimated_emi, repayment_capacity, existing_debt + estimated_emi, max_total_45, 1)
    fig.update_xaxes(tickprefix="₹", tickformat=",.0f", range=[0, max_val * 1.25])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(showlegend=False)
    return _apply_theme(fig, "EMI Affordability Benchmark", height=310)


def dti_gauge_chart(current_dti: float, post_loan_dti: float) -> go.Figure:
    """Clean dual-indicator gauge displaying post-loan DTI ratio vs. reference bands."""
    bar_color = (
        COLORS["forest"]
        if post_loan_dti <= 40
        else (COLORS["gold_dark"] if post_loan_dti <= 55 else COLORS["danger"])
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=post_loan_dti,
            number={"suffix": "%", "font": {"size": 30, "color": COLORS["navy"]}},
            delta={
                "reference": current_dti,
                "increasing": {"color": COLORS["danger"]},
                "decreasing": {"color": COLORS["forest"]},
                "suffix": " pp vs current",
                "font": {"size": 12},
            },
            title={"text": "Estimated Post-Loan DTI Ratio", "font": {"size": 13, "color": COLORS["navy"]}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickfont": {"size": 10}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": COLORS["border"],
                "steps": [
                    {"range": [0, 40], "color": COLORS["mint"]},
                    {"range": [40, 55], "color": COLORS["gold_soft"]},
                    {"range": [55, 100], "color": COLORS["danger_soft"]},
                ],
                "threshold": {
                    "line": {"color": COLORS["navy"], "width": 3},
                    "thickness": 0.8,
                    "value": 45,
                },
            },
        )
    )
    return _apply_theme(fig, "", height=275)


def factor_score_chart(factor_breakdown: list[dict[str, Any]]) -> go.Figure:
    """Normalized bar chart displaying rule-based factor scores."""
    df_f = pd.DataFrame(factor_breakdown)
    df_f["pct"] = (df_f["score"] / df_f["max_score"]) * 100.0
    bar_colors = [
        COLORS["forest"] if p >= 75 else (COLORS["gold_dark"] if p >= 45 else COLORS["danger"])
        for p in df_f["pct"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                y=df_f["factor"],
                x=df_f["pct"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{s}/{m}" for s, m in zip(df_f["score"], df_f["max_score"])],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Achieved: %{x:.0f}%<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(range=[0, 118], ticksuffix="%", title="Factor Score (%)")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(showlegend=False)
    return _apply_theme(fig, "Rule-Based Factor Breakdown", height=310)


def principal_vs_interest_donut(principal: float, total_interest: float) -> go.Figure:
    """Doughnut chart splitting total repayment into principal vs. interest."""
    total = principal + total_interest
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Principal Amount", "Total Interest"],
                values=[max(0.0, principal), max(0.0, total_interest)],
                hole=0.62,
                marker=dict(
                    colors=[COLORS["navy"], COLORS["gold"]],
                    line=dict(color=COLORS["card_white"], width=2),
                ),
                textinfo="percent",
                textfont=dict(size=12, color="white"),
                hovertemplate="<b>%{label}</b><br>₹%{value:,.0f} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>₹{total / 100_000:.2f}L</b><br><span style='font-size:10px;color:#59645F'>Total</span>"
        if total >= 100_000
        else f"<b>₹{total:,.0f}</b><br><span style='font-size:10px;color:#59645F'>Total</span>",
        x=0.5,
        y=0.5,
        font=dict(size=15, color=COLORS["navy"]),
        showarrow=False,
    )
    return _apply_theme(fig, "Principal vs. Total Interest", height=320)


def tenure_emi_comparison_chart(compare_df: pd.DataFrame) -> go.Figure:
    """Dual visual comparing monthly EMI and total interest across tenures."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Monthly EMI (₹)",
            x=compare_df["tenure_label"],
            y=compare_df["monthly_emi"],
            marker_color=COLORS["forest"],
            yaxis="y1",
            hovertemplate="Tenure: %{x}<br>EMI: ₹%{y:,.0f}/mo<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Total Interest (₹)",
            x=compare_df["tenure_label"],
            y=compare_df["total_interest"],
            mode="lines+markers",
            line=dict(color=COLORS["navy"], width=2.5),
            marker=dict(size=8, color=COLORS["gold"], line=dict(color=COLORS["navy"], width=1.5)),
            yaxis="y2",
            hovertemplate="Tenure: %{x}<br>Total Interest: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis=dict(
            title=dict(text="Monthly EMI (₹)", font=dict(color=COLORS["forest"])),
            tickprefix="₹",
            tickformat=",.0f",
            gridcolor="#E8EEEA",
        ),
        yaxis2=dict(
            title=dict(text="Total Interest (₹)", font=dict(color=COLORS["navy"])),
            tickprefix="₹",
            tickformat=",.0f",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
    )
    return _apply_theme(fig, "EMI vs. Total Interest by Tenure", height=340)


def amortization_balance_chart(schedule_df: pd.DataFrame) -> go.Figure:
    """Stacked yearly principal vs. interest chart from the amortization schedule."""
    yearly = (
        schedule_df.groupby("year", as_index=False)[["principal_paid", "interest_paid", "closing_balance"]]
        .agg({"principal_paid": "sum", "interest_paid": "sum", "closing_balance": "last"})
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Principal Paid",
            x=[f"Yr {int(y)}" for y in yearly["year"]],
            y=yearly["principal_paid"],
            marker_color=COLORS["navy"],
            hovertemplate="%{x} Principal: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Interest Paid",
            x=[f"Yr {int(y)}" for y in yearly["year"]],
            y=yearly["interest_paid"],
            marker_color=COLORS["gold"],
            hovertemplate="%{x} Interest: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f", title="Annual Repayment (₹)")
    return _apply_theme(fig, "Yearly Principal vs. Interest Repayment", height=320)


def confusion_matrix_chart(cm: list[list[int]], model_name: str) -> go.Figure:
    """Interactive heatmap displaying a Scikit-learn confusion matrix."""
    z = np.array(cm)
    labels = ["Lower Est.", "Moderate / Higher"]
    text = [[f"<b>{val}</b>" for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Pred: {lbl}" for lbl in labels],
            y=[f"Actual: {lbl}" for lbl in labels],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale=[[0, COLORS["mint_soft"]], [0.5, "#6AA692"], [1, COLORS["navy"]]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_theme(fig, f"Confusion Matrix — {model_name}", height=310)


def feature_importance_chart(feature_importance: list[dict[str, Any]], model_name: str) -> go.Figure:
    """Horizontal bar chart displaying top ML feature importances or coefficient magnitudes."""
    df_imp = pd.DataFrame(feature_importance).iloc[:10]
    fig = go.Figure(
        data=[
            go.Bar(
                y=df_imp["feature"],
                x=df_imp["importance"],
                orientation="h",
                marker_color=COLORS["forest"],
                hovertemplate="<b>%{y}</b><br>Weight / Importance: %{x:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Relative Importance / |Coefficient|")
    fig.update_layout(showlegend=False)
    return _apply_theme(fig, f"Top Model Drivers — {model_name}", height=330)


def dti_scatter_chart(df: pd.DataFrame) -> go.Figure:
    """Interactive scatter plot of Current vs. Post-Loan DTI across saved assessments."""
    fig = px.scatter(
        df,
        x="current_dti",
        y="post_loan_dti",
        color="assessment_category",
        size="loan_amount",
        hover_data=["reference_id", "credit_score", "estimated_emi"],
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"assessment_category": ASSESSMENT_CATEGORIES},
        labels={
            "current_dti": "Current DTI (%)",
            "post_loan_dti": "Post-Loan DTI (%)",
            "assessment_category": "Category",
        },
    )
    fig.add_hline(y=45, line_dash="dash", line_color=COLORS["navy"], annotation_text="45% DTI Benchmark")
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(ticksuffix="%")
    return _apply_theme(fig, "Debt-to-Income Shift Across Applications", height=320)
