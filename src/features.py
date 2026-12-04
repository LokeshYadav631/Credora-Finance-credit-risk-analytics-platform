"""Step 2 + 4: Preprocessing and feature engineering.

Grain of the modelling table = one row per loan application (customer-level credit and transaction
features are joined on customer_id AFTER transactions are aggregated to one row per customer, which avoids
the duplication/leakage trap flagged in the PRD).
"""

import numpy as np
import pandas as pd

from src.data_load import read_csvs

TARGET = "loan_default"
ID_COLS = ["application_id", "customer_id"]

# Known only AFTER the underwriting decision -> would leak the outcome, never used as inputs.
LEAKAGE_COLS = ["approval_status", "approved_amount", "decision_date", "disbursed_flag"]
# PII / free-text: excluded from modelling (PRD non-functional requirement).
PII_COLS = [
    "first_name",
    "last_name",
    "email",
    "phone",
    "date_of_birth",
    "occupation",
    "city",
    "state",
    "loan_purpose",
    "application_date",
    "customer_since",
    "as_of_date",
    "credit_id",
]
# gender / marital_status / kyc_status are deliberately NOT model inputs (fair-lending hygiene); gender is kept only for the bias audit.
CATEGORICAL = ["loan_type", "employment_type", "education", "residence_type"]


def aggregate_transactions(txn: pd.DataFrame) -> pd.DataFrame:
    """6-month behavioural profile, one row per customer."""
    t = txn.copy()
    t["transaction_date"] = pd.to_datetime(t["transaction_date"])
    is_cr, is_db = t.transaction_type == "Credit", t.transaction_type == "Debit"
    g = t.groupby("customer_id")
    out = pd.DataFrame(
        {
            "txn_count": g.size(),
            "txn_total_inflow": t.amount.where(is_cr, 0).groupby(t.customer_id).sum(),
            "txn_total_outflow": t.amount.where(is_db, 0).groupby(t.customer_id).sum(),
            "txn_emi_outflow": t.amount.where(t.category == "EMI", 0).groupby(t.customer_id).sum(),
            "txn_salary_credits": (t.category == "Salary").groupby(t.customer_id).sum(),
            "txn_avg_balance": g.balance_after.mean(),
            "txn_min_balance": g.balance_after.min(),
            "txn_balance_std": g.balance_after.std().fillna(0),
            "txn_cash_withdrawal": t.amount.where(t.category == "ATM Withdrawal", 0).groupby(t.customer_id).sum(),
        }
    )
    out["txn_net_cashflow"] = out.txn_total_inflow - out.txn_total_outflow
    out["txn_inflow_outflow_ratio"] = out.txn_total_inflow / out.txn_total_outflow.replace(0, np.nan)
    out["txn_emi_share_outflow"] = out.txn_emi_outflow / out.txn_total_outflow.replace(0, np.nan)
    return out.reset_index()


def estimated_new_emi(amount, annual_rate_pct, months):
    """Standard amortisation EMI for the requested loan."""
    r = annual_rate_pct / 1200.0
    return amount * r * (1 + r) ** months / ((1 + r) ** months - 1)


def build_master(raw: dict | None = None) -> pd.DataFrame:
    """Join customers + bureau + applications + aggregated transactions; add engineered features.
    Returns ALL 7,500 applications (target is NaN for the 4,097 non-disbursed ones)."""
    raw = raw or read_csvs()
    cust, hist, loan, txn = raw["customers"], raw["credit_history"], raw["loan_applications"], raw["transactions"]

    df = (
        loan.merge(cust.drop(columns=["age"]).assign(age=cust["age"]), on="customer_id", how="left", validate="m:1")
        .merge(hist, on="customer_id", how="left", validate="m:1")
        .merge(aggregate_transactions(txn), on="customer_id", how="left", validate="m:1")
    )
    assert len(df) == len(loan), "join duplicated or dropped applications"

    # ---- Engineered credit-risk features (PRD step 4) ----
    df["new_emi_est"] = estimated_new_emi(df.requested_amount, df.interest_rate, df.loan_term_months)
    df["loan_to_income"] = df.requested_amount / df.annual_income  # loan size vs yearly income
    df["emi_to_income"] = df.new_emi_est / df.applicant_monthly_income.replace(0, np.nan)
    df["total_obligation_ratio"] = (df.existing_emi + df.new_emi_est) / df.applicant_monthly_income.replace(0, np.nan)
    df["debt_to_limit"] = df.total_outstanding_debt / df.total_credit_limit.replace(0, np.nan)
    df["debt_to_annual_income"] = df.total_outstanding_debt / df.annual_income
    df["repayment_history_score"] = df.num_late_payments_30d + 3 * df.num_late_payments_90d  # severity-weighted lates
    df["has_prior_default"] = (df.num_defaults_prior > 0).astype(int)
    df["has_bankruptcy"] = (df.bankruptcies > 0).astype(int)
    df["high_utilization_flag"] = (df.credit_utilization_ratio > 0.8).astype(int)
    df["thin_credit_file_flag"] = (df.oldest_account_age_months < 36).astype(int)
    df["income_stability"] = df.employment_type.map(
        {"Salaried": 3, "Business Owner": 2, "Self-Employed": 2, "Retired": 1, "Unemployed": 0}
    ).fillna(1)
    df["customer_tenure_years"] = (pd.to_datetime(df.application_date) - pd.to_datetime(df.customer_since)).dt.days / 365.25
    df["credit_score_x_dti"] = (900 - df.credit_score) / 600 * df.debt_to_income_ratio  # joint stress indicator
    df["application_month"] = pd.to_datetime(df.application_date).dt.to_period("M").astype(str)
    return df.replace([np.inf, -np.inf], np.nan)


def model_columns(df: pd.DataFrame, exclude_age: bool | None = None) -> tuple[list, list]:
    """Return (numeric_features, categorical_features) after dropping IDs, PII, target and leakage.
    `age` is dropped too unless exclude_age=False (see config.EXCLUDE_AGE_FROM_MODEL)."""
    from src import config as C

    exclude_age = C.EXCLUDE_AGE_FROM_MODEL if exclude_age is None else exclude_age
    drop = set(ID_COLS + LEAKAGE_COLS + PII_COLS + [TARGET, "application_month", "new_emi_est"])
    if exclude_age:
        drop.add("age")
    cats = [c for c in CATEGORICAL if c in df.columns]
    nums = [c for c in df.select_dtypes("number").columns if c not in drop]
    return nums, cats


def disbursed_only(df: pd.DataFrame) -> pd.DataFrame:
    """Training population: loans whose outcome is observed. Rows with a missing target are dropped."""
    return df[df[TARGET].notna()].reset_index(drop=True).assign(**{TARGET: lambda d: d[TARGET].astype(int)})
