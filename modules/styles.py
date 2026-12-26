"""Distinctive fintech CSS styling for Loan Checker (Streamlit)."""

from modules.config import COLORS


def get_custom_css() -> str:
    return f"""
    <style>
        /* Global Canvas & Typography */
        .stApp {{
            background-color: {COLORS["warm_white"]};
            color: {COLORS["charcoal"]};
            font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }}

        /* Main content padding */
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1220px;
        }}

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {{
            background-color: {COLORS["navy"]};
            border-right: 1px solid {COLORS["navy_dark"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: #EEF3F0 !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: rgba(255, 255, 255, 0.14);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 0.48rem 0.72rem;
            border-radius: 8px;
            margin-bottom: 0.22rem;
            transition: background-color 0.15s ease;
            border: 1px solid transparent;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: {COLORS["navy_light"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {COLORS["forest"]};
            border: 1px solid rgba(214, 182, 106, 0.45);
        }}

        /* Brand Header Strip */
        .lc-brand-box {{
            padding: 0.4rem 0.2rem 0.9rem 0.2rem;
            border-bottom: 2px solid {COLORS["gold"]};
            margin-bottom: 1rem;
        }}
        .lc-brand-title {{
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF !important;
            margin: 0;
        }}
        .lc-brand-tag {{
            font-size: 0.78rem;
            color: {COLORS["mint"]} !important;
            margin-top: 0.2rem;
            line-height: 1.35;
        }}

        /* Page Hero Header */
        .lc-hero {{
            background: {COLORS["card_white"]};
            border: 1px solid {COLORS["border"]};
            border-left: 5px solid {COLORS["forest"]};
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 2px 8px rgba(32, 53, 74, 0.04);
        }}
        .lc-hero h1 {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {COLORS["navy"]};
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }}
        .lc-hero p {{
            font-size: 0.92rem;
            color: {COLORS["muted_text"]};
            margin: 0;
        }}

        /* KPI Metric Cards */
        .lc-kpi-card {{
            background: {COLORS["card_white"]};
            border: 1px solid {COLORS["border"]};
            border-top: 3px solid {COLORS["navy"]};
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 2px 6px rgba(32, 53, 74, 0.04);
            height: 100%;
        }}
        .lc-kpi-card.forest {{ border-top-color: {COLORS["forest"]}; }}
        .lc-kpi-card.gold {{ border-top-color: {COLORS["gold"]}; }}
        .lc-kpi-card.danger {{ border-top-color: {COLORS["danger"]}; }}
        .lc-kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {COLORS["muted_text"]};
            margin-bottom: 0.35rem;
        }}
        .lc-kpi-value {{
            font-size: 1.6rem;
            font-weight: 700;
            color: {COLORS["navy"]};
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .lc-kpi-sub {{
            font-size: 0.78rem;
            color: {COLORS["muted_text"]};
            margin-top: 0.28rem;
        }}

        /* White Card Container */
        .lc-card {{
            background: {COLORS["card_white"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 2px 6px rgba(32, 53, 74, 0.035);
            margin-bottom: 0.9rem;
        }}
        .lc-card h3 {{
            font-size: 1.02rem;
            font-weight: 700;
            color: {COLORS["navy"]};
            margin: 0 0 0.55rem 0;
        }}

        /* Result Banner */
        .lc-result-banner {{
            border-radius: 10px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            border: 1px solid {COLORS["border"]};
            box-shadow: 0 3px 10px rgba(32, 53, 74, 0.05);
        }}
        .lc-badge {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
        }}

        /* Disclaimer Box */
        .lc-disclaimer {{
            background: {COLORS["gold_soft"]};
            border: 1px solid {COLORS["gold"]};
            border-left: 4px solid {COLORS["gold_dark"]};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.81rem;
            color: {COLORS["charcoal"]};
            line-height: 1.45;
            margin-top: 1rem;
        }}

        /* Primary Button */
        div.stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {{
            background-color: {COLORS["forest"]};
            border: 1px solid {COLORS["forest_dark"]};
            color: white;
            font-weight: 600;
            border-radius: 8px;
            padding: 0.48rem 1.15rem;
            transition: background-color 0.15s ease, transform 0.1s ease;
        }}
        div.stButton > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {{
            background-color: {COLORS["forest_dark"]};
            border-color: {COLORS["forest_dark"]};
        }}

        /* Secondary Buttons */
        div.stButton > button,
        div.stDownloadButton > button {{
            border-radius: 8px;
            border: 1px solid {COLORS["border"]};
            font-weight: 600;
        }}

        /* Formula Card */
        .lc-formula {{
            background: {COLORS["mint_soft"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 8px;
            padding: 0.8rem 1rem;
            font-family: 'Cascadia Code', 'Consolas', monospace;
            font-size: 0.9rem;
            color: {COLORS["navy"]};
            margin: 0.4rem 0 0.75rem 0;
        }}

        /* Factor List Styling */
        .lc-list-item {{
            padding: 0.45rem 0.7rem;
            border-radius: 6px;
            margin-bottom: 0.35rem;
            font-size: 0.88rem;
            line-height: 1.4;
        }}
        .lc-list-item.positive {{ background: {COLORS["mint_soft"]}; border-left: 3px solid {COLORS["forest"]}; }}
        .lc-list-item.risk {{ background: {COLORS["danger_soft"]}; border-left: 3px solid {COLORS["danger"]}; }}
        .lc-list-item.tip {{ background: {COLORS["gold_soft"]}; border-left: 3px solid {COLORS["gold_dark"]}; }}
    </style>
    """
