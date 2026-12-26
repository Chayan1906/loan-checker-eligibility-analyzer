"""Central configuration, branding palette, paths, and disclaimers for Loan Checker."""

from pathlib import Path

APP_NAME = "Loan Checker"
APP_TAGLINE = "Check your eligibility. Plan your finances. Borrow smarter."
APP_SUBTITLE = "Educational Loan Eligibility Analysis System"
APP_VERSION = "1.0.0"

# Repository & Deployment Info
GITHUB_REPO_NAME = "loan-checker-eligibility-analyzer"
GITHUB_REPO_URL = "https://github.com/Chayan1906/loan-checker-eligibility-analyzer"

# Brand Color Palette
COLORS = {
    "navy": "#20354A",
    "navy_light": "#2C4863",
    "navy_dark": "#162636",
    "forest": "#246B55",
    "forest_light": "#2E866B",
    "forest_dark": "#1B5241",
    "mint": "#E5F1EA",
    "mint_soft": "#EFF6F2",
    "warm_white": "#F8F9F6",
    "card_white": "#FFFFFF",
    "gold": "#D6B66A",
    "gold_soft": "#FBF6E9",
    "gold_dark": "#9E7E32",
    "charcoal": "#252B28",
    "muted_text": "#59645F",
    "border": "#D9E2DC",
    "danger": "#A63D40",
    "danger_soft": "#FBECEC",
}

# Filesystem Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

SAMPLE_DATA_PATH = DATA_DIR / "sample_loan_data.csv"
DATABASE_PATH = DATA_DIR / "loan_checker.db"
MODEL_PATH = MODELS_DIR / "loan_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Default illustrative financial assumption
DEFAULT_ANNUAL_INTEREST_RATE = 10.5

# Standard Categorical Options (no sensitive PII)
EMPLOYMENT_STATUSES = ["Employed Full-Time", "Self-Employed / Business", "Part-Time / Contract", "Freelancer"]
EMPLOYMENT_TYPES = ["Salaried", "Self-Employed"]
EDUCATION_LEVELS = ["High School", "Diploma", "Graduate", "Post-Graduate", "Doctorate"]
MARITAL_STATUSES = ["Single", "Married", "Other"]
PROPERTY_OWNERSHIP_OPTIONS = ["Owned", "Mortgaged", "Rented", "Living with Family"]

ASSESSMENT_CATEGORIES = [
    "Higher Estimated Eligibility",
    "Moderate Estimated Eligibility",
    "Lower Estimated Eligibility",
]

CATEGORY_COLORS = {
    "Higher Estimated Eligibility": COLORS["forest"],
    "Moderate Estimated Eligibility": COLORS["gold_dark"],
    "Lower Estimated Eligibility": COLORS["danger"],
}

CATEGORY_BG_COLORS = {
    "Higher Estimated Eligibility": COLORS["mint"],
    "Moderate Estimated Eligibility": COLORS["gold_soft"],
    "Lower Estimated Eligibility": COLORS["danger_soft"],
}

DISCLAIMER_TEXT = (
    "Loan Checker is an educational financial analysis project. Its assessments are "
    "estimates based on user-provided information and illustrative rules or sample "
    "machine learning data. It is not affiliated with any bank or financial institution "
    "and does not guarantee loan approval. Actual loan eligibility depends on the "
    "lender's policies, verification process, and other factors."
)

SHORT_DISCLAIMER = (
    "Educational estimate only — not a bank decision or guarantee of loan approval."
)
