# Data Dictionary

All four tables join on `customer_id` (5,000 customers; 0 orphan keys). Source: `datasets/*.csv`, PRD section 11.

## customers (5,000 rows, PK `customer_id`)
| Column | Type | Description | Used in model? |
|---|---|---|---|
| customer_id | text | Unique id (CUST100001...) | key |
| first_name, last_name, email, phone | text | Contact / identity fields | **No** (PII) |
| gender, marital_status | text | Demographics | **No** (fair-lending; gender used only in bias audit) |
| date_of_birth, age | date, int | Age 21-74 in data | age yes |
| dependents | int | 0-6 | yes |
| education, employment_type, residence_type | text | Categorical | yes (one-hot) |
| occupation, city, state | text | Free text / location | No (state used in dashboard only) |
| annual_income | numeric | INR per year | yes |
| years_at_residence | int | | yes |
| kyc_status | text | Verified / Pending / Rejected | No |
| customer_since | date | Relationship start | only via the derived `customer_tenure_years` (years from `customer_since` to application date) - yes |

## credit_history (5,000 rows, PK `credit_id`, FK `customer_id` 1:1)
credit_score (300-900), num_open_accounts, num_credit_inquiries_6m, credit_utilization_ratio (0-1), num_late_payments_30d, num_late_payments_90d, num_defaults_prior, bankruptcies, total_credit_limit, total_outstanding_debt, oldest_account_age_months, as_of_date (2024-06-30 snapshot). All numeric columns are model inputs.

## loan_applications (7,500 rows, PK `application_id`, FK `customer_id` 1:N)
| Column | Description | Model input? |
|---|---|---|
| application_date | Jul 2022 - Jun 2024 | No (dashboard time axis) |
| loan_type, loan_purpose | 6 types / free text | loan_type yes |
| requested_amount, loan_term_months, interest_rate | Application terms | yes |
| applicant_monthly_income, existing_emi, debt_to_income_ratio, collateral_flag | Affordability | yes |
| approval_status, approved_amount, decision_date, disbursed_flag | **Decision outputs - leakage** | **No** |
| loan_default | **Target**: 1 default / 0 repaid / NULL not disbursed (4,097 NULL) | target |

## transactions (40,079 rows, PK `transaction_id`, FK `customer_id` 1:N, Jan-Jun 2024)
transaction_type (Credit/Debit), category (12 values), channel (6), amount, balance_after. Aggregated to one row per customer (see `src/features.py::aggregate_transactions`).

## Engineered features (src/features.py)
`new_emi_est` (amortised EMI of requested loan - helper only), `loan_to_income`, `emi_to_income`, `total_obligation_ratio`, `debt_to_limit`, `debt_to_annual_income`, `repayment_history_score` (= late30 + 3 x late90), `has_prior_default`, `has_bankruptcy`, `high_utilization_flag` (> 0.8), `thin_credit_file_flag` (oldest account < 36 months), `income_stability` (ordinal by employment type), `credit_score_x_dti`, and transaction aggregates `txn_count`, `txn_total_inflow`, `txn_total_outflow`, `txn_net_cashflow`, `txn_emi_outflow`, `txn_emi_share_outflow`, `txn_inflow_outflow_ratio`, `txn_salary_credits`, `txn_avg_balance`, `txn_min_balance`, `txn_balance_std`, `txn_cash_withdrawal`.

## Output tables
* **scored_applications** (7,500) - every application with calibrated `p_default`, `risk_score` (0-100), `risk_category`, `top_risk_drivers`. Disbursed loans carry *out-of-fold* scores (no loan is scored by a model that trained on it).
* **scored_customers** (5,000) - one row per customer: score of their latest application; customers with no application (1,096) are scored on a standard reference personal loan (`score_basis` says which).
