# Credora Finance - Credit Risk & Loan Approval Analytics Platform

[![CI](https://github.com/LokeshYadav631/Credora-Finance-credit-risk-analytics-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/LokeshYadav631/Credora-Finance-credit-risk-analytics-platform/actions/workflows/ci.yml)

**Problem statement.** Credora Finance needs an auditable, data-driven underwriting support system to predict loan default before disbursal and monitor portfolio risk across products and geographies. This project unifies customer profiles, credit bureau history, loan applications, and account transactions into a relational database, engineers 26 behavioural and affordability features, trains and calibrates four candidate classifiers under leakage-free splits, converts calibrated default probabilities into a **0–100 risk score** (`Low` / `Medium` / `High`), and surfaces portfolio insights alongside an interactive applicant-scoring dashboard and REST API.

## Architecture

```mermaid
flowchart LR
    A["Raw CSVs (datasets/)"] --> B["SQLite / Postgres Schema + Validation"]
    B --> C["Feature Engineering (26 features, customer grain)"]
    C --> D["Grouped & Temporal CV (LR, DT, RF, XGBoost)"]
    D --> E["Platt Calibration -> 0-100 Score & Bands"]
    E --> F["Streamlit Dashboard & FastAPI /score"]
    E --> G["Reports, SHAP, PSI & Fairness Audit"]
```

![Dashboard Preview](outputs/figures/dashboard_static.png)

## Quick Start

```bash
python -m venv .venv && .venv\Scripts\activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py            # raw CSV -> DB -> EDA -> models -> scores -> insights
streamlit run dashboard/app.py    # Portfolio Overview + Score New Applicant + PSI Monitoring Design
uvicorn src.api:app --port 8000   # REST endpoint: POST /score
pytest -q                         # Run test suite
```
Shortcut scripts are provided in `tasks.bat` (Windows) and `Makefile`. `python run_pipeline.py --skip-train` re-scores using saved models, and `requirements-lock.txt` pins exact package versions.

## Model Results (Real XGBoost + SHAP Enabled)

### 1. Customer-grouped split (80/20: 2,721 train / 682 test loans; zero shared customers)
| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision (tuned) | Recall (tuned) | F1 (tuned) |
|---|---|---|---|---|---|---|
| **Logistic Regression (Champion)** | **0.739** | **0.722** | 0.421 | 0.371 | 0.650 | 0.473 |
| Decision Tree | 0.723 | 0.714 | 0.407 | 0.337 | 0.700 | 0.455 |
| Random Forest | 0.736 | 0.721 | 0.422 | 0.377 | 0.669 | 0.482 |
| XGBoost (`XGBClassifier`) | 0.736 | 0.721 | 0.409 | 0.380 | 0.675 | 0.487 |

### 2. Time-based out-of-time validation (Train Jul 2022–Dec 2023: 2,629 loans | Test Jan–Jun 2024: 774 loans)
| Model | Train CV ROC-AUC | OOT Test ROC-AUC | OOT PR-AUC | Recall (tuned) | Precision (tuned) |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.723 | 0.411 | 0.669 | 0.371 |
| Decision Tree | 0.706 | 0.721 | 0.388 | 0.737 | 0.355 |
| Random Forest | 0.725 | 0.727 | 0.406 | 0.720 | 0.380 |
| XGBoost (`XGBClassifier`) | 0.729 | 0.735 | 0.416 | 0.703 | 0.387 |

### Explainability (SHAP Summary)
![SHAP Summary Plot](outputs/figures/15_shap_summary.png)

## Portfolio, Policy & Profit Sensitivity
* **Portfolio:** **3,403 disbursed loans, ₹441 crore, 23.4% default rate** (₹131 crore, 29.7% of disbursed value, defaulted).
* **Score bands (out-of-fold):** Low (`<= 20`) defaults **11.3%**, Medium (`21–30`) **27.2%**, High (`> 30`) **47.1%** (`2.0x` portfolio rate; 24% of loans, 48% of defaults).
* **Profit-based threshold (illustrative assumptions only):** The dataset contains no interest margin or loss-given-default (LGD). Under illustrative assumptions (`expected_profit = margin × good_loans_kept - LGD × defaults_accepted` with 12% margin and 60% LGD), expected profit peaks at score cut-off **<= 15** (`74.8` units / `₹7.52 Cr`), shifting between `<= 15` and `<= 25` across a `8%–16%` margin / `45%–75%` LGD sensitivity grid (`outputs/reports/profit_sensitivity.csv`). Finance must supply observed unit economics before fixing production cut-offs.
* **Simulated monitoring design (PSI):** Comparing `2022-07..2023-12` against `2024-01..2024-06` (`python -m src.monitoring`) shows all monitored inputs and scores below `0.011` PSI (`Stable < 0.10`).

## Governance, Limitations & Responsible Lending
* **Decision support, not automation:** Risk scores and bands advise underwriters and **never auto-reject** applications. Contact PII is excluded from models and dashboards.
* **Reject inference (selection bias):** Only the 3,403 approved-and-disbursed loans have observed `loan_default` outcomes; scores for the 4,097 rejected or non-disbursed applications are extrapolations. Future iterations should incorporate **reject inference** (e.g., parceling or fuzzy augmentation).
* **Fairness audit & `age` decision:** Gender shows balanced approval (`45.9%` F vs `46.9%` M) and error rates (`16.5%` vs `16.1%` FPR). Younger applicants (`<=25`) are flagged High Risk more often (`26.9%` vs `17.8%` for `56+`) despite nearly flat default rates (`23.5%` vs `22.9%`); dropping `age` changes champion CV ROC-AUC by only `-0.0018`, so v2 recommends removing `age`.
* **ROC-AUC ceiling:** Two features (`debt_to_income_ratio` + `credit_score`) alone yield CV AUC `~0.73`, and all four model families land at `0.72–0.74` across both grouped and temporal splits — the `0.80` PRD target is limited by dataset signal rather than tuning.
* **Snapshot timing:** Bureau (`2024-06-30`) and transaction (`Jan–Jun 2024`) snapshots post-date earlier loan applications and act as proxies in this historical dataset.

## Folder Structure
```
credora-platform/
├── .github/workflows/ci.yml   CI pipeline (ruff + pytest)
├── dashboard/                 app.py (Portfolio, New Applicant Scoring, PSI Demo), charts.py
├── datasets/                  raw CSVs (customers, credit_history, loan_applications, transactions)
├── documentation/             PRD.docx, PROJECT_REPORT.md, data_dictionary.md
├── models/                    default_model.pkl, all_models.pkl, model_card.md
├── notebooks/                 01_eda ... 04_risk_scoring
├── outputs/                   figures/, reports/, sql_results/, dashboard_data/
├── powerbi/                   Credora_Risk_Dashboard.pbix / .pbip Power BI dashboard
├── sql/                       SQLite + PostgreSQL DDLs and 10 analytical queries
├── src/                       config, data_load, features, train, risk_score, evaluate, eda, insights, monitoring, api
├── tests/                     pytest suite (integrity, leakage, splits, bounds, scoring API, PSI)
├── Dockerfile                 Containerized Streamlit app
├── Makefile / tasks.bat       run, skip-train, test, lint, dashboard, api, monitor
├── requirements.txt           Runtime dependencies
└── requirements-lock.txt      Pinned environment freeze
```
