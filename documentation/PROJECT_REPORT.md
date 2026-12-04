# Credora Finance - Credit Risk & Loan Approval Analytics Platform
### Project report (structured by the nine requirements)

**Scope.** 5,000 customers, 5,000 bureau records, 7,500 loan applications (Jul 2022 - Jun 2024), 40,079 transactions (Jan - Jun 2024). Outcome observed for the 3,403 disbursed loans (23.4% defaulted).

---
## 1. Data collection
Four CSVs (`datasets/`) joined on `customer_id`: customer profile (demographics, income, employment, location), bureau snapshot (score, utilisation, late payments, prior defaults, limits), loan applications (type, amount, term, rate, DTI, decision, outcome) and account transactions (type, category, channel, amount, balance). Repayment behaviour is captured by the bureau late-payment / prior-default fields and the `loan_default` outcome; there is no instalment-level repayment table in the data.

## 2. Data integration & preprocessing
* Loaded into a relational schema with PK, FK (`ON DELETE CASCADE`), CHECK and index definitions (`sql/schema_sqlite.sql`; PostgreSQL DDL provided). **Integrity report: 0 orphan keys, 0 duplicate IDs, 0 constraint violations.**
* Missing values: only *structural* NULLs - `loan_default` (4,097 non-disbursed applications, no outcome yet), `decision_date` (173 Under Review). After joining, 5 customers have no outflows -> 2 ratio features NaN -> median-imputed. Rows with missing target are excluded from training.
* Encoding: one-hot (`loan_type`, `employment_type`, `education`, `residence_type`); scaling for Logistic Regression only.
* Excluded: PII and free text; post-decision fields (leakage); gender, marital status, KYC and (since v2) age (fair-lending hygiene).
* Granularity: transactions aggregated to one row per customer **before** joining, so the 7,500-row application table is never duplicated (asserted in code).

## 3. Exploratory data analysis (SQL + Python)
Ten SQL analyses (`outputs/sql_results/`) and ten figures (`outputs/figures/01-10`). Main findings (disbursed loans):
| Dimension | Finding |
|---|---|
| Bureau score | Default 50% at score <= 500 -> 38.5% (500-580) -> 35% (580-650) -> 24% (650-700) -> 17% (700-750) -> **11% at 750+** |
| Debt-to-income | 9.5% at DTI <= 0.25 -> 13% -> 20% -> 32% -> **51% at DTI 2-3** |
| Income | **44%** default below ₹3L, 27% (3-6L), 21%, 14%, **8% above ₹15L** |
| Employment | Unemployed 45.8% (only 24 loans), Self-employed / Retired 28.8%, Business owner 23.7%, **Salaried 20.8%** |
| Loan type | **Home 31.6%**, Business 29.7%, Education 27.4%, Gold 23.3%, Auto 21.3%, **Personal 20.3%** |
| Rule of thumb (SQL Q10) | bureau score < 600 -> 40% default; utilisation > 80% -> 33% (n = 36); any prior default -> 33% |
| Time | Approval rate stable (~46%); monthly default rate flat (23.5% first 12 months vs 23.0% last 12) - no deterioration trend |
| Transactions | Higher average balances and larger outflows go with *lower* default (correlation -0.15 / -0.14); weaker than bureau and DTI |
| Geography | State default rates range 18% (Telangana) to 28% (Madhya Pradesh) on 144-508 loans each - directionally interesting, but within sampling noise for several states |

## 4. Feature engineering
14 credit/application features (`emi_to_income`, `loan_to_income`, `total_obligation_ratio`, `debt_to_limit`, `debt_to_annual_income`, `repayment_history_score`, `has_prior_default`, `has_bankruptcy`, `high_utilization_flag`, `thin_credit_file_flag`, `income_stability`, `customer_tenure_years`, `credit_score_x_dti`, helper `new_emi_est`) plus 12 transaction aggregates. The joint stress term `credit_score_x_dti` is the single strongest correlate of default (+0.31).

## 5. Model development
Logistic Regression, Decision Tree, Random Forest, and XGBoost (`XGBClassifier`). Evaluated under two complementary validation designs:
1. **Customer-grouped 80/20 split** (2,721 train / 682 test loans, zero shared customers) with `RandomizedSearchCV` (14 candidates each) on 5-fold stratified-group CV, ROC-AUC objective.
2. **Time-based (out-of-time) validation**: train on the oldest 18 months (`2022-07` to `2023-12`, 2,629 loans) and test on the newest 6 months (`2024-01` to `2024-06`, 774 loans) to mimic live deployment (`outputs/reports/temporal_validation.csv`).
Class imbalance is handled with balanced class weights / `scale_pos_weight`.

## 6. Credit-risk scoring
`risk_score = round(100 x calibrated P(default))`. Bands set by rule: **Low <= 20** (default 11.3%), **Medium 21-30** (27.2%), **High > 30** (47.1%). Disbursed loans use out-of-fold scores; every one of the 5,000 customers receives a score (latest application, or a standard reference personal loan for the 1,096 who never applied). Output: `scored_customers`, `scored_applications` (CSV + database tables).

## 7. Model evaluation
### Customer-grouped held-out test set (682 loans, 160 defaulters)
| Model | CV AUC | Test AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.739** | **0.723** | 0.658 | 0.372 | 0.663 | 0.476 |
| Decision Tree | 0.722 | 0.713 | 0.607 | 0.337 | 0.700 | 0.455 |
| Random Forest | 0.736 | 0.719 | 0.660 | 0.373 | 0.663 | 0.478 |
| XGBoost | 0.736 | 0.723 | 0.676 | 0.389 | 0.669 | 0.492 |

### Time-based out-of-time test set (Jan–Jun 2024: 774 loans)
| Model | Train CV AUC | OOT Test AUC | OOT PR-AUC | Recall (tuned) | Precision (tuned) |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.723 | 0.412 | 0.680 | 0.375 |
| Decision Tree | 0.706 | 0.715 | 0.386 | 0.737 | 0.355 |
| Random Forest | 0.725 | 0.726 | 0.410 | 0.703 | 0.377 |
| XGBoost | 0.723 | 0.731 | 0.417 | 0.714 | 0.371 |

Champion confusion matrix (customer-grouped test, threshold 0.476): TN 343, FP 179, FN 54, TP 106. Champion ROC-AUC 95% bootstrap CI 0.68-0.77. Global feature drivers are confirmed by both permutation importance (`14_feature_importance.png`) and SHAP (`15_shap_summary.png`).
Threshold trade-off (champion): at 0.45 recall 0.73 / precision 0.36 / 47% of loans flagged; at 0.35 recall 0.91 / precision 0.31 / 69% flagged; at 0.55 recall 0.50 / precision 0.44 / 26% flagged.
**Verdict:** the models are statistically indistinguishable across both splits, so the simplest and most explainable (Logistic Regression) wins. **ROC-AUC 0.80 is not reachable on this dataset** - two features already give 0.73. Top drivers: debt-to-income, credit_score x DTI, bureau score, 30-day late payments, income.

## 8. Interactive dashboard
`streamlit run dashboard/app.py`: KPI strip + (1) approval-rate trend, (2) default rate by loan type, (3) risk-distribution donut, (4) credit-score trend, (5) geographic distribution (state), (6) monthly applications, (7) approval vs rejection area, (8) filterable high-risk watchlist (CSV download). Filters: loan type, state, risk category, application month. Score New Applicant tab (inputs -> derived features -> 0-100 score, band, top-3 drivers, plain-language recommendation) and a PSI monitoring-design tab. No names / e-mails / phone numbers are displayed.

**Power BI (business view)** - `powerbi/Credora_Risk_Dashboard.pbix` (also kept as a source-controlled Power BI project, `.pbip`). Star schema built by `src/powerbi_export.py` (fact_applications, dim_customer, dim_date, dim_risk_band, customer_drivers + model/governance tables), 25 DAX measures, five pages: (1) Executive Overview - KPI cards, approval and default trend, default rate by loan type and credit band; (2) Risk Analysis - score distribution coloured by band, band performance table, risk band by state, slicers for loan type, month, credit band and risk band; (3) High-Risk Watchlist - ranked High-band customers with drill-through; (4) Customer Drivers - drill-through page with the customer's score, PD, top reason codes and application history; (5) Model & Governance - model comparison, fairness audit, profit sensitivity and PSI. Consistent green / amber / red band colours. Full guide: `documentation/POWERBI_GUIDE.md`.

## 9. Business insights & recommendations
**Portfolio quality.** ₹441 crore disbursed; ₹131 crore (29.7%) sits in defaulted loans - higher than the 23.4% count rate because bigger loans (Home, Business) default more.

**Does the score work?** Yes. Low / Medium / High = 11.3% / 27.2% / 47.0% default. The High band is 24% of loans but holds 48% of defaults.

**Policy what-if (disbursed loans, out-of-fold scores):**
| Decline if score > | Book declined | Defaults avoided | Good loans lost | Default rate after | Defaulted principal avoided |
|---|---|---|---|---|---|
| 45 | 9% | 160 (20%) | 152 | 20.6% | ₹44 Cr |
| 40 | 12% | 216 (27%) | 204 | 19.5% | ₹57 Cr |
| **30** | **24%** | **379 (48%)** | **428** | **16.1%** | **₹83 Cr** |
| 20 | 47% | 593 (74%) | 1,000 | 11.3% | ₹111 Cr |
Each step trades revenue from good borrowers for avoided losses. The right cut-off depends on interest margin and loss-given-default, which are not in the data - the table gives the curve; finance picks the point.

**Profit-based threshold sensitivity (illustrative assumptions — NOT observed in the dataset):**
The raw tables contain no loan pricing/funding-cost margin or loss-given-default (LGD). Using `expected_profit = (interest_margin x good_loans_kept) - (LGD x defaults_accepted)` on out-of-fold disbursed loans (`outputs/reports/profit_threshold_curve.csv` & `profit_sensitivity.csv`):
* At baseline illustrative assumptions (`12%` interest margin, `60%` LGD), expected profit peaks at score cut-off **<= 15** (`74.3` loan-units / `₹7.50 Cr`), whereas approving the entire book (`<= 100`) yields `-165.5` units (`-₹41.29 Cr`) under those same assumptions.
* Across a 3x3 sensitivity grid (margins `8%`, `12%`, `16%`; LGDs `45%`, `60%`, `75%`), the profit-maximising cut-off shifts between **<= 15** and **<= 25** (value basis `<= 15` to `<= 20`). Finance must supply real net interest margin and recovery-adjusted LGD before setting a production threshold.

**Recommendations**
1. **Triage the 173 Under-Review applications with the score:** 103 are High Risk (₹33 Cr requested) -> senior underwriter review / decline unless mitigated (collateral, co-applicant, lower amount); 43 are Low Risk (₹6.5 Cr) -> fast-track; 27 Medium -> standard review.
2. **Tighten affordability rules before adding complexity.** DTI > 2 defaults at 51% and DTI is the strongest driver; a hard or pricing-linked DTI ceiling captures most of the model's value.
3. **Add a score gate to the approval flow:** require a documented override for approvals with score > 30 - 24% of approved loans fell in that band.
4. **Watch Home and Business lending** (31.6% / 29.7% default, the largest tickets): tighter loan-to-income caps or higher collateral requirements.
5. **Collections / monitoring:** work the High-Risk watchlist (`insight_high_risk_watchlist_top25.csv` has the top 25 with their top-3 drivers); thin-file, high-utilisation, recent-late-payment customers first.
6. **Unemployed / no-stable-income applicants** default at 46% - keep them behind collateral or guarantor requirements.
7. **Data to add next:** instalment-level repayment history, application-time bureau pulls (time-correct features), loan pricing / loss-given-default for a profit-based cut-off, and reject inference to address selection bias.

**Extended fairness check (descriptive — `outputs/reports/insight_fairness_audit.csv`).**
* **Gender** (not a model input): Female vs Male approval rate `45.9%` vs `46.9%`, actual default `22.6%` vs `24.0%`, average score `23.6` vs `23.3`, FPR `16.5%` vs `16.3%`, FNR `51.3%` vs `53.2%` — no material gap.
* **Age band (v2 decision implemented):** actual default is nearly flat across age bands (`23.5%` for `<=25` vs `22.9%` for `56+`), yet `<=25` applicants had lower historical approval (`37.6%` vs `59.0%`). An ablation on identical CV folds showed `age` adds nothing (champion CV ROC-AUC `0.7373` with age vs `0.7372` without, `outputs/reports/age_ablation.csv`), so **`age` is now excluded from model inputs** (`config.EXCLUDE_AGE_FROM_MODEL = True`). Honest finding: the gap in High-Risk flags (`27.2%` for `<=25` vs `17.8%` for `56+`; FPR `18.3%` vs `9.9%`) **persists after removal**, because younger applicants have lower incomes, shorter credit files and shorter tenure. Removing a protected attribute is not enough on its own; next steps are monitoring this gap each release and reviewing whether thin-file and tenure features act as age proxies.

## Governance: Decision Support, Not Automation & Reject Inference
* **Decision support, not automation:** Risk scores, bands, and top drivers advise human underwriters and **must never auto-reject** an application. PII (`first_name`, `last_name`, `email`, `phone`) is excluded from models and dashboards.
* **Reject inference (selection bias):** Only the 3,403 approved-and-disbursed loans have observed `loan_default` labels; the 4,097 rejected or non-disbursed applications have no outcome. Scores for rejected/under-review applicants are extrapolations from the approved book. A future version should incorporate reject inference such as **parceling** (imputing default weights by score band) or **fuzzy augmentation**, or external bureau performance on declined applicants.

## Limitations
Selection bias (only disbursed loans labelled; no reject inference applied yet); small test set (160 defaulters, +-3-4 pt noise); bureau/transaction snapshots post-date most applications; the AUC target in the PRD is not met; state-level differences are partly noise; profit cut-offs rely on illustrative margin/LGD assumptions rather than observed unit economics.
