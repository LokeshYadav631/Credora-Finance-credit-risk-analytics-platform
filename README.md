# Credora Finance - Credit Risk & Loan Approval Analytics Platform

[![CI](https://github.com/LokeshYadav631/Credora-Finance-credit-risk-analytics-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/LokeshYadav631/Credora-Finance-credit-risk-analytics-platform/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credora-risk-platform.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.12%2B-blue) ![XGBoost](https://img.shields.io/badge/model-XGBoost%20%7C%20LogReg-orange) ![Power BI](https://img.shields.io/badge/dashboard-Power%20BI%20%2B%20Streamlit-yellow)

**Live App:** [https://credora-risk-platform.streamlit.app/](https://credora-risk-platform.streamlit.app/) (deployed on Streamlit Community Cloud from `dashboard/app.py`)

**Problem statement.** Credora Finance approves loans from four disconnected sources: customer profiles, credit-bureau history, loan applications and bank transactions. Underwriters have no single view of risk and no consistent way to rank applicants. This project joins those sources into one relational database, engineers 26 affordability and behaviour features, and trains and compares Logistic Regression, Decision Tree, Random Forest and XGBoost under leakage-free customer-grouped and out-of-time validation. Calibrated default probabilities are converted into a **0-100 risk score** with **Low / Medium / High** bands. The results are served through a **5-page Power BI report**, a **Streamlit app** (portfolio view plus "score a new applicant"), and a **FastAPI `/score` endpoint**. Scores support underwriters and never auto-reject.

## Architecture

```mermaid
flowchart LR
    A["4 raw CSVs<br/>customers, bureau,<br/>applications, transactions"] --> B["SQLite / PostgreSQL<br/>schema + load-time validation"]
    B --> C["Feature engineering<br/>26 features, no leakage"]
    C --> D["Models: LR, DT, RF, XGBoost<br/>grouped + out-of-time CV<br/>MLflow tracking"]
    D --> E["Platt calibration<br/>0-100 score, Low/Med/High"]
    E --> F["Power BI star schema<br/>5-page report"]
    E --> G["Streamlit app<br/>+ FastAPI /score"]
    E --> H["SHAP, fairness audit,<br/>profit cut-off, PSI"]
```

## Live interactive app (Streamlit Community Cloud)

Try the deployed dashboard directly at **[https://credora-risk-platform.streamlit.app/](https://credora-risk-platform.streamlit.app/)** (`dashboard/app.py`):

* **Portfolio Overview:** 6 portfolio KPIs, 8 interactive charts (approval trend, default rate by loan type, risk distribution, bureau score trend, geography, monthly applications, approval vs rejection), sidebar filters (loan type, state, risk category, month), and downloadable high-risk watchlist CSV (no PII).
* **Score a New Applicant:** Enter applicant income, bureau score, credit utilisation, late payments, loan type, requested amount, and term to compute DTI and derived ratios, score against `models/default_model.pkl`, and view the **0–100 risk score**, **Low / Medium / High** band, top 3 risk drivers, and plain-language underwriter recommendation (decision support only; never auto-rejects).
* **Monitoring Design (PSI):** Simulated Population Stability Index drift check comparing the training window (`2022-07`–`2023-12`) against the newest 6 months (`2024-01`–`2024-06`).

![Streamlit portfolio preview](outputs/figures/dashboard_static.png)

## Power BI dashboard (business view)

| Executive Overview | Risk Analysis |
|---|---|
| ![Executive overview](outputs/figures/powerbi/pbi_1_executive_overview.png) | ![Risk analysis](outputs/figures/powerbi/pbi_2_risk_analysis.png) |
| **High-Risk Watchlist** (drill-through source) | **Customer Drivers** (drill-through target) |
| ![Watchlist](outputs/figures/powerbi/pbi_3_watchlist.png) | ![Customer drivers](outputs/figures/powerbi/pbi_4_customer_drivers.png) |

![Model and governance](outputs/figures/powerbi/pbi_5_model_governance.png)

The report is in `powerbi/Credora_Risk_Dashboard.pbix`, with the source-controlled Power BI project (`.pbip`) alongside it. A PDF export is at `outputs/figures/powerbi/Credora_PowerBI_Dashboard.pdf`. The data model, DAX measures and refresh steps are in [documentation/POWERBI_GUIDE.md](documentation/POWERBI_GUIDE.md).

## Results

**Portfolio:** 7,500 applications (Jul 2022 - Jun 2024) | 3,403 disbursed loans, Rs 441 Cr | 23.4% default rate | Rs 131 Cr (29.7% of value) defaulted.

### 1. Customer-grouped split (2,721 train / 682 test loans, zero shared customers)
| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression (champion)** | **0.739** | **0.723** | 0.422 | 0.372 | 0.663 | 0.476 |
| Decision Tree | 0.722 | 0.713 | 0.406 | 0.337 | 0.700 | 0.455 |
| Random Forest | 0.736 | 0.719 | 0.415 | 0.373 | 0.663 | 0.478 |
| XGBoost (`XGBClassifier`) | 0.736 | 0.723 | 0.417 | 0.389 | 0.669 | 0.492 |

### 2. Out-of-time validation (train Jul 2022 - Dec 2023: 2,629 loans | test Jan - Jun 2024: 774 loans)
| Model | Train CV ROC-AUC | OOT ROC-AUC | OOT PR-AUC | Recall | Precision |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.723 | 0.412 | 0.680 | 0.375 |
| Decision Tree | 0.706 | 0.715 | 0.386 | 0.737 | 0.355 |
| Random Forest | 0.725 | 0.726 | 0.410 | 0.703 | 0.377 |
| XGBoost | 0.723 | 0.731 | 0.417 | 0.714 | 0.371 |

Precision, recall and F1 use a threshold chosen on out-of-fold **training** predictions to target recall of at least 0.70. The test set was never used to tune. The champion's 95% bootstrap CI for test ROC-AUC is 0.68-0.77.

### 3. Risk score bands (out-of-fold, disbursed loans)
| Band | Score | Share of loans | Default rate | Lift vs portfolio |
|---|---|---|---|---|
| Low | 0-20 | 53% | 11.3% | 0.48x |
| Medium | 21-30 | 23% | 27.2% | 1.16x |
| High | 31-100 | 24% | 47.0% | 2.01x (holds 48% of all defaults) |

### Explainability (SHAP)
![SHAP summary](outputs/figures/15_shap_summary.png)

The top drivers are debt-to-income, credit score x DTI, bureau score, 30-day late payments and income. Each scored applicant also carries their three largest risk drivers (reason codes).

**Why the ROC-AUC is 0.72, not 0.80:** debt-to-income and credit score alone already reach about 0.73 CV ROC-AUC. Four different algorithm families all converge to 0.72-0.74 on both splits, which points to a signal ceiling in the data rather than a tuning gap.

## Decision threshold, profit and monitoring
* **Profit-based cut-off (illustrative assumptions, not facts):** the data has no interest margin or loss-given-default. Using `expected profit = margin x good loans kept - LGD x defaults accepted` with an **assumed** 12% margin and 60% LGD, profit peaks at a score cut-off of **<= 15** (Rs 7.50 Cr). Across a 3x3 sensitivity grid (margin 8/12/16%, LGD 45/60/75%) the best cut-off moves between 15 and 25 (`outputs/reports/profit_sensitivity.csv`). Finance must supply real unit economics before a production cut-off is fixed.
* **Monitoring design (simulated):** Population Stability Index between Jul 2022-Dec 2023 and Jan-Jun 2024 is below 0.011 for every monitored input and for the score itself (stable is < 0.10). This is a monitoring design, not production monitoring.

## Governance and responsible lending
* **Decision support, not automation:** scores, bands and reason codes advise underwriters and **never auto-reject** an application.
* **No PII in models or dashboards:** names, e-mail, phone and date of birth are excluded. Gender, marital status and KYC status are not model inputs.
* **Age removed (v2):** an ablation on identical folds showed age adds nothing (CV ROC-AUC 0.7373 with age vs 0.7372 without), so `age` is excluded (`config.EXCLUDE_AGE_FROM_MODEL`). The audit honestly shows that applicants aged 25 or under are still flagged High Risk more often (27.2% vs 17.8% for 56+) through correlated features such as income and credit-file length, so this gap is tracked each release.
* **Reject inference:** only the 3,403 disbursed loans have outcomes, so scores for the 4,097 rejected or pending applications are extrapolations. A future version would use parceling or fuzzy augmentation.
* Full details: [models/model_card.md](models/model_card.md) and [documentation/PROJECT_REPORT.md](documentation/PROJECT_REPORT.md).

## Quick start

```bash
python -m venv venv && venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements-dev.txt                    # runtime + pytest, ruff, black, mlflow
python run_pipeline.py                                 # CSV -> DB -> EDA -> models -> scores -> insights -> Power BI tables (~2-3 min)
streamlit run dashboard/app.py                         # Portfolio | Score a new applicant | PSI monitoring
uvicorn src.api:app --port 8000                        # POST /score  ->  {score, band, drivers, ...}
pytest -q                                              # 11 tests
mlflow ui --backend-store-uri sqlite:///mlflow.db      # experiment runs (after a training run)
```

Windows shortcuts: `tasks.bat run | skip-train | test | lint | dashboard | api | monitor | powerbi | mlflow` (a `Makefile` has the same targets). Use `python run_pipeline.py --skip-train` to re-score with the saved models. `requirements-lock.txt` pins exact versions.

**Power BI refresh:** after `run_pipeline.py`, open `powerbi/Credora_Risk_Dashboard.pbip` (or the `.pbix`) and click **Refresh**. If the project folder moves, change the `DataFolder` parameter (Transform data > Edit parameters) or regenerate with `python tools/build_powerbi.py --data-folder "<path>\outputs\powerbi\\"`.

**Docker:** `docker build -t credora . && docker run -p 8501:8501 credora`

## Engineering quality
* **Tests (pytest, 11):** join row counts (7,500 in and out), no leakage or PII columns in model inputs, no customer in both train and test, temporal split ordering, scores within 0-100, monotone bands, load-time data validation, scoring function and API, PSI, age exclusion, Power BI export keys and PII.
* **Data validation at load:** unique IDs, credit score between 300 and 900, utilisation between 0 and 1, valid age and amounts, and no orphan foreign keys.
* **Lint, format and CI:** `ruff` + `black`; GitHub Actions runs lint, the format check and the tests on every push.
* **Experiment tracking:** each model's parameters and metrics are logged to MLflow when it is installed. Training skips this cleanly when it is not.

## Folder structure
```
credora-platform/
├── .github/workflows/ci.yml   CI: ruff + black --check + pytest
├── .streamlit/config.toml     Streamlit theme (Streamlit Community Cloud ready)
├── dashboard/                 app.py (Portfolio, Score New Applicant, PSI), charts.py
├── datasets/                  raw CSVs
├── documentation/             PRD, PROJECT_REPORT, data_dictionary, POWERBI_GUIDE, INTERVIEW_PREP, PRESENTATION_KIT
├── models/                    default_model.pkl, all_models.pkl, model_card.md
├── notebooks/                 01_eda ... 04_risk_scoring
├── outputs/                   figures/ (incl. powerbi/), reports/, sql_results/, dashboard_data/, powerbi/ (star schema), credora_risk.db
├── powerbi/                   Credora_Risk_Dashboard.pbix + .pbip project (TMDL model, PBIR report)
├── sql/                       SQLite + PostgreSQL DDL and 10 analytical queries
├── src/                       config, data_load, features, train, calibration, risk_score, evaluate, eda,
│                              insights, monitoring, powerbi_export, api
├── tests/                     pytest suite
├── tools/                     build_notebooks.py, build_powerbi.py (regenerates the Power BI project)
├── Dockerfile, Makefile, tasks.bat
├── requirements.txt / requirements-dev.txt / requirements-lock.txt
└── run_pipeline.py            one-command pipeline
```

## Limitations
Selection bias (only disbursed loans are labelled), a small test set (160 defaulters, roughly ±3-4 points of noise), bureau and transaction snapshots that post-date most applications, a PRD ROC-AUC target of 0.80 that this data cannot reach, profit cut-offs that rest on assumed economics, and simulated monitoring.
