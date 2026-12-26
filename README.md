# Loan Checker

> **"Check your eligibility. Plan your finances. Borrow smarter."**

**Loan Checker** is a Python-based educational fintech web application that analyzes estimated loan eligibility using transparent rule-based financial logic, a companion Scikit-learn machine learning pipeline trained strictly on synthetic data, interactive Plotly visualizations, SQLite application history, and downloadable ReportLab PDF reports.

> **Important Disclaimer:** Loan Checker is an educational financial analysis project. Its assessments are estimates based on user-provided information and illustrative rules or sample machine learning data. It is not affiliated with any bank or financial institution and does not guarantee loan approval. Actual loan eligibility depends on the lender's policies, verification process, and other factors.

---

## Live Demo & Deployment

- **GitHub Pages (Interactive Browser Estimator):** `https://chayan1906.github.io/loan-checker-eligibility-analyzer/`
- **Full Python Streamlit App:** Run locally using the steps below, or connect this repository to [Streamlit Community Cloud](https://share.streamlit.io/) with `app.py` as the main file for full SQLite persistence, Scikit-learn predictions, and PDF report exports.

---

## Features

1. **Overview Dashboard** — Real-time metrics aggregated strictly from saved SQLite assessments (total analyzed, higher/moderate/lower bands, average current & post-loan DTI), interactive Plotly distributions, recent assessments, and an optional one-click loader for clearly labelled demo records (`LC-DEMO-*`).
2. **New Loan Assessment Form** — Organized Personal, Financial, and Additional Information sections with input validation, sensible ranges, Reset Form action, and zero collection of sensitive banking credentials or government IDs.
3. **Transparent Rule-Based Eligibility Engine** — Scores 6 financial dimensions (Credit Score, Post-Loan DTI, Existing Debt Burden, Income & Household Buffer, Loan-to-Income Ratio, and Stability & Profile) out of 100 using configurable illustrative thresholds.
4. **Companion Machine Learning Pipeline** — Trains and compares **Logistic Regression**, **Decision Tree Classifier**, and **Random Forest Classifier** on a clearly labelled synthetic educational dataset, persists the best model with Joblib, and displays accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and top drivers. Clearly separated from rule-based scoring.
5. **Detailed Eligibility Results** — Assessment banner, EMI/DTI/repayment capacity KPIs, DTI gauge, income-vs-debt stacked chart, EMI affordability benchmark, positive/risk/improvement insights, and downloadable PDF & CSV reports.
6. **Interactive Loan Repayment Simulator** — Real-time sliders for loan amount, annual interest rate (including 0% interest-free loans), and tenure; Principal vs. Interest doughnut chart, EMI vs. Total Interest tenure comparison, yearly amortization chart, and downloadable monthly amortization schedule.
7. **Application History (SQLite)** — Unique reference IDs (`LC-YYYYMMDD-XXXXXX`), filtering by date range and category, inspect full assessment details, delete selected records, and export filtered CSVs.
8. **Downloadable PDF Reports** — Branded ReportLab PDF containing reference ID, date, inputs used, EMI, DTI ratios, category, rule-based factor table, optional synthetic ML estimate, suggestions, and disclaimer.

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Web Interface | Streamlit |
| Data Processing | Pandas |
| Numerical Calculations | NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Interactive Charts | Plotly |
| Database | SQLite (`sqlite3`) |
| PDF Generation | ReportLab |
| Testing | pytest |

All dependencies are free and open-source; no paid APIs or external financial services are required.

---

## Screenshots

Application screenshots can be stored in the [`screenshots/`](screenshots/) directory after launching locally.

*Planned views to capture:* Dashboard Overview, New Loan Assessment Form, Eligibility Results & DTI Gauge, Loan Repayment Simulator, and ML Model Performance Comparison.

---

## Visual Design Palette

- **Deep Navy:** `#20354A`
- **Forest Green:** `#246B55`
- **Soft Mint:** `#E5F1EA`
- **Warm White:** `#F8F9F6`
- **Muted Gold:** `#D6B66A`
- **Charcoal:** `#252B28`

---

## Financial Formulas

### Equated Monthly Installment (EMI)

For positive interest rates (`R > 0`):

```text
EMI = P × R × (1 + R)^N / ((1 + R)^N − 1)
```

Where:
- `P` = Loan principal
- `R` = Monthly interest rate (`annual_interest_rate / 12 / 100`)
- `N` = Number of monthly payments

For zero-interest loans (`R = 0`):

```text
EMI = P / N
```

### Debt-to-Income Ratio (DTI)

```text
Current DTI (%)   = (Existing Monthly Debt Payments / Gross Monthly Income) × 100
Post-Loan DTI (%) = ((Existing Monthly Debt Payments + Proposed EMI) / Gross Monthly Income) × 100
```

### Monthly Repayment Capacity

```text
Repayment Capacity = max(0, Gross Monthly Income × Max DTI Cap − Existing Monthly Debt)
```

*(Default illustrative DTI cap: 45%)*

---

## Machine Learning Methodology & Dataset

- **Dataset (`data/sample_loan_data.csv`):** 1,800 programmatically generated **synthetic educational records** (`data_origin = "synthetic_educational"`). Controlled missingness (~2%) is injected in select columns so the preprocessing imputation pipeline is genuinely exercised.
- **Data Integrity Policy:** Synthetic data is **never** presented as real bank applicant data. User-submitted applications are **never** fed back into model training.
- **Preprocessing (`modules/preprocessing.py`):**
  - Engineered ratios: `gross_monthly_income`, `current_dti`, `estimated_emi`, `post_loan_dti`, `loan_to_income_ratio`.
  - Numerical pipeline: `SimpleImputer(strategy="median")` → `StandardScaler()`.
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
- **Models Compared (`modules/model_training.py`):**
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier
- **Evaluation:** Stratified 80/20 train/test split reporting Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix. The top-performing model by F1-score is saved to `models/loan_model.joblib` alongside `models/model_metadata.json`.
- **Dataset Licensing:** The synthetic dataset is generated programmatically by this repository's script (`modules/preprocessing.py`) solely for educational demonstration.

---

## Installation & Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/Chayan1906/loan-checker-eligibility-analyzer.git
cd loan-checker-eligibility-analyzer
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate synthetic data & train the ML model

```bash
python -m modules.model_training
```

### 5. Launch Loan Checker

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

### 6. Run the unit tests

```bash
pytest -v
```

---

## Project Structure

```text
loan-checker-eligibility-analyzer/
├── app.py                        # Main Streamlit multi-section application
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── .gitignore
├── .streamlit/
│   └── config.toml               # Brand theme & Streamlit configuration
├── .github/
│   └── workflows/
│       ├── ci.yml                # Automated syntax & pytest CI
│       └── pages.yml             # GitHub Pages deployment workflow
├── data/
│   └── sample_loan_data.csv      # Synthetic educational dataset (generated)
├── models/
│   ├── loan_model.joblib         # Saved best Scikit-learn pipeline
│   └── model_metadata.json       # Metrics, confusion matrices & metadata
├── modules/
│   ├── __init__.py
│   ├── config.py                 # Brand palette, paths, options & disclaimers
│   ├── loan_calculator.py        # EMI, zero-interest, DTI, amortization & INR formatting
│   ├── eligibility.py            # Transparent rule-based assessment engine
│   ├── preprocessing.py          # Synthetic dataset generator & Sklearn ColumnTransformer
│   ├── model_training.py         # Model training, evaluation, Joblib persistence & inference
│   ├── database.py               # SQLite CRUD, filters, stats, demo seeding & CSV export
│   ├── report_generator.py       # ReportLab branded PDF report builder
│   ├── charts.py                 # Reusable Plotly visualization builders
│   └── styles.py                 # Fintech CSS styling for Streamlit
├── docs/
│   └── index.html                # Static GitHub Pages interactive estimator & showcase
├── assets/
├── screenshots/
└── tests/
    ├── test_emi.py               # EMI, zero-interest, DTI & amortization tests
    ├── test_eligibility.py       # Rule-based engine & validation tests
    ├── test_database.py          # SQLite CRUD, filtering, CSV & seeding tests
    └── test_ml_and_reports.py    # ML train/load/predict & PDF generation tests
```

---

## Limitations

- All eligibility rules, thresholds, and interest-rate assumptions are **illustrative** and do not reflect any specific lender's underwriting policy.
- The machine learning model is trained on **synthetic educational data**, not real-world lending outcomes.
- No live credit bureau integration, bank statement verification, tax/KYC checks, or interest-rate feeds are performed.
- GitHub Pages hosts a static interactive browser estimator; the full Python application (SQLite history, Scikit-learn inference, ReportLab PDFs) requires running Streamlit locally or on a Python host such as Streamlit Community Cloud.

---

## Future Improvements

- Add prepayment / extra-EMI savings modeling inside the Loan Repayment Simulator.
- Support side-by-side comparison of two loan offers (e.g., bank A rate vs. processing fee vs. bank B).
- Add optional user-uploaded CSV batch analysis (using non-sensitive synthetic/anonymized columns).
- Support multi-currency formatting and configurable regional tax/buffer rules.
- Add automated Playwright screenshot generation for CI documentation previews.
