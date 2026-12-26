"""PDF assessment report generator using ReportLab with Loan Checker branding."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.config import APP_NAME, APP_TAGLINE, COLORS, DISCLAIMER_TEXT


def _pdf_inr(value: float) -> str:
    """Use 'INR ' prefix for guaranteed font compatibility in standard PDF Helvetica."""
    amount = round(float(value))
    sign = "-" if amount < 0 else ""
    digits = str(abs(amount))
    if len(digits) <= 3:
        grouped = digits
    else:
        last_three = digits[-3:]
        rest = digits[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.insert(0, rest)
        grouped = ",".join(parts) + "," + last_three
    return f"{sign}INR {grouped}"


def generate_pdf_report(
    assessment: dict[str, Any],
    reference_id: str,
    created_at: str,
    ml_result: dict[str, Any] | None = None,
) -> bytes:
    """Generate a professionally formatted Loan Checker assessment PDF report."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=16 * mm,
        title=f"{APP_NAME} Assessment Report - {reference_id}",
        author=APP_NAME,
    )

    navy = colors.HexColor(COLORS["navy"])
    forest = colors.HexColor(COLORS["forest"])
    mint = colors.HexColor(COLORS["mint"])
    warm_white = colors.HexColor(COLORS["warm_white"])
    gold = colors.HexColor(COLORS["gold"])
    charcoal = colors.HexColor(COLORS["charcoal"])
    muted = colors.HexColor(COLORS["muted_text"])
    border = colors.HexColor(COLORS["border"])

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "LCTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=colors.white,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "LCSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=mint,
    )
    section_style = ParagraphStyle(
        "LCSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=navy,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "LCBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=charcoal,
    )
    small_style = ParagraphStyle(
        "LCSmall",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=11,
        textColor=muted,
    )
    bullet_style = ParagraphStyle(
        "LCBullet",
        parent=body_style,
        leftIndent=10,
        spaceAfter=2.5,
    )

    story: list[Any] = []

    # Header Banner
    header_table = Table(
        [
            [
                Paragraph(f"{APP_NAME}", title_style),
                Paragraph(
                    f"<b>Reference ID:</b> {reference_id}<br/><b>Date:</b> {created_at}",
                    ParagraphStyle(
                        "MetaRight",
                        parent=subtitle_style,
                        alignment=2,
                        fontSize=8.5,
                        leading=12,
                        textColor=colors.white,
                    ),
                ),
            ],
            [Paragraph(APP_TAGLINE, subtitle_style), Paragraph("Educational Eligibility Report", ParagraphStyle("RightTag", parent=subtitle_style, alignment=2, textColor=gold))],
        ],
        colWidths=[108 * mm, 70 * mm],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, 0), 11),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, -1), (-1, -1), 2.5, gold),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 8))

    # Assessment Summary Box
    cat = assessment["category"]
    score = assessment["score"]
    badge_color = (
        forest
        if "Higher" in cat
        else (colors.HexColor(COLORS["gold_dark"]) if "Moderate" in cat else colors.HexColor(COLORS["danger"]))
    )

    summary_table = Table(
        [
            [
                Paragraph(
                    f"<font size='8' color='#59645F'>RULE-BASED ESTIMATED CATEGORY</font><br/>"
                    f"<font size='13' color='{badge_color.hexval()}'><b>{cat}</b></font><br/>"
                    f"<font size='8.5' color='#252B28'>{assessment['summary']}</font>",
                    body_style,
                ),
                Paragraph(
                    f"<font size='8' color='#59645F'>ILLUSTRATIVE SCORE</font><br/>"
                    f"<font size='22' color='#20354A'><b>{score}/100</b></font>",
                    ParagraphStyle("ScoreCenter", parent=body_style, alignment=1),
                ),
            ]
        ],
        colWidths=[133 * mm, 45 * mm],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), mint),
                ("BOX", (0, 0), (-1, -1), 0.75, border),
                ("LINEBEFORE", (1, 0), (1, 0), 0.75, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(summary_table)

    # Key Financial Metrics
    story.append(Paragraph("Key Financial & Repayment Summary", section_style))
    metrics_data = [
        ["Metric", "Value", "Metric", "Value"],
        ["Requested Loan Amount", _pdf_inr(assessment["loan_amount"]), "Estimated Monthly EMI", _pdf_inr(assessment["estimated_emi"])],
        ["Loan Tenure", f"{assessment['loan_tenure_months']} months", "Assumed Interest Rate", f"{assessment['annual_rate_pct']:.2f}% p.a."],
        ["Gross Monthly Income", _pdf_inr(assessment["gross_monthly_income"]), "Existing Monthly Debt", _pdf_inr(assessment["existing_monthly_debt"])],
        ["Current DTI Ratio", f"{assessment['current_dti']:.1f}%", "Post-Loan DTI Ratio", f"{assessment['post_loan_dti']:.1f}%"],
        ["Repayment Capacity (45%)", _pdf_inr(assessment["monthly_repayment_capacity"]), "Net Monthly Surplus", _pdf_inr(assessment["surplus_after_emi"])],
        ["Estimated Total Interest", _pdf_inr(assessment["total_interest"]), "Total Repayment", _pdf_inr(assessment["total_repayment"])],
    ]
    metrics_table = Table(metrics_data, colWidths=[48 * mm, 41 * mm, 48 * mm, 41 * mm])
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, warm_white]),
                ("GRID", (0, 0), (-1, -1), 0.4, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(metrics_table)

    # Applicant Profile Used (no sensitive info)
    snap = assessment["applicant_snapshot"]
    story.append(Paragraph("Profile Information Used (Non-Sensitive)", section_style))
    profile_data = [
        ["Applicant Age", f"{snap['age']} yrs", "Employment Type", snap["employment_type"]],
        ["Employment Status", snap["employment_status"], "Years of Employment", f"{snap['employment_years']:.1f} yrs"],
        ["Education Level", snap["education"], "Property Ownership", snap["property_ownership"]],
        ["Marital Status", snap["marital_status"], "Dependents", str(snap["dependents"])],
        ["Credit Score", f"{snap['credit_score']} / 900", "Loan-to-Income Ratio", f"{assessment['loan_to_income_ratio']:.2f}x annual"],
    ]
    profile_table = Table(profile_data, colWidths=[44 * mm, 45 * mm, 44 * mm, 45 * mm])
    profile_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 8.1),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, warm_white]),
                ("GRID", (0, 0), (-1, -1), 0.4, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(profile_table)

    # Factor Breakdown Table
    story.append(Paragraph("Rule-Based Factor Breakdown", section_style))
    factor_rows = [["Factor", "Score", "Status", "Explanation"]]
    for item in assessment["factor_breakdown"]:
        factor_rows.append(
            [
                item["factor"],
                f"{item['score']} / {item['max_score']}",
                item["status"],
                Paragraph(item["detail"], ParagraphStyle("CellText", parent=body_style, fontSize=7.8, leading=10)),
            ]
        )
    factor_table = Table(factor_rows, colWidths=[40 * mm, 19 * mm, 24 * mm, 95 * mm])
    factor_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), forest),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, warm_white]),
                ("GRID", (0, 0), (-1, -1), 0.4, border),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(factor_table)

    # Optional ML Companion Section (clearly distinguished)
    if ml_result and ml_result.get("available"):
        story.append(Paragraph("Companion Machine Learning Estimate (Synthetic Data)", section_style))
        ml_text = (
            f"<b>Model:</b> {ml_result.get('model_name', 'Classifier')} | "
            f"<b>Estimated Band:</b> {ml_result.get('ml_band', 'N/A')} | "
            f"<b>Estimated Probability:</b> {ml_result.get('probability_pct', 0):.1f}%<br/>"
            f"<font color='#59645F'><i>Note: Separate from the rule-based score above. "
            f"Trained strictly on synthetic educational data, not real bank underwriting records.</i></font>"
        )
        ml_box = Table([[Paragraph(ml_text, body_style)]], colWidths=[178 * mm])
        ml_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(COLORS["gold_soft"])),
                    ("BOX", (0, 0), (-1, -1), 0.6, gold),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(ml_box)

    # Insights & Suggestions
    story.append(Paragraph("Supporting Factors & Considerations", section_style))
    story.append(Paragraph("<b>Positive Financial Factors:</b>", body_style))
    for item in assessment["positive_factors"]:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Spacer(1, 3))
    story.append(Paragraph("<b>Factors That May Reduce Eligibility:</b>", body_style))
    for item in assessment["risk_factors"]:
        story.append(Paragraph(f"• {item}", bullet_style))

    story.append(Spacer(1, 3))
    story.append(Paragraph("<b>Suggestions for Improving Affordability:</b>", body_style))
    for item in assessment["suggestions"]:
        story.append(Paragraph(f"• {item}", bullet_style))

    # Disclaimer Footer
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=border, spaceAfter=6))
    story.append(Paragraph(f"<b>IMPORTANT DISCLAIMER:</b> {DISCLAIMER_TEXT}", small_style))

    doc.build(story)
    return buffer.getvalue()
