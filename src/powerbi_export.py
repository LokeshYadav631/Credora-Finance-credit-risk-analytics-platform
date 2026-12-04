"""Phase 4: Power BI-ready star schema (outputs/powerbi/).

Builds clean, typed CSVs that the Power BI report (powerbi/Credora_Risk_Dashboard.pbip) imports:

  fact_applications   one row per application (7,500) - scores, outcome, approval, amounts, affordability
  dim_customer        one row per customer (5,000)   - latest score, band, drivers (no contact PII)
  customer_drivers    long table (customer x driver) - powers the Watchlist drill-through
  dim_date            calendar Jul 2022 - Jun 2024
  dim_risk_band       Low / Medium / High with sort order, score range and colour
  model_comparison, temporal_validation, profit_sensitivity, fairness_audit, psi_monitoring, feature_importance

    python -m src.powerbi_export      (after run_pipeline.py)
"""

import json

import numpy as np
import pandas as pd

from src import config as C
from src.data_load import read_csvs

BAND_ORDER = {"Low Risk": 1, "Medium Risk": 2, "High Risk": 3}
BAND_COLOR = {"Low Risk": "#2E9E5B", "Medium Risk": "#F2A93B", "High Risk": "#D64545"}


def credit_band(score: pd.Series) -> pd.Series:
    return pd.cut(
        score,
        [0, 579, 669, 739, 799, 900],
        labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Very Good (740-799)", "Excellent (800+)"],
    ).astype(str)


def income_band(inc: pd.Series) -> pd.Series:
    return pd.cut(
        inc, [-1, 300_000, 600_000, 1_000_000, 1_500_000, np.inf], labels=["<3L", "3-6L", "6-10L", "10-15L", "15L+"]
    ).astype(str)


CREDIT_BAND_ORDER = {
    "Poor (<580)": 1,
    "Fair (580-669)": 2,
    "Good (670-739)": 3,
    "Very Good (740-799)": 4,
    "Excellent (800+)": 5,
}
INCOME_BAND_ORDER = {"<3L": 1, "3-6L": 2, "6-10L": 3, "10-15L": 4, "15L+": 5}
AGE_BAND_ORDER = {"<=25": 1, "26-35": 2, "36-45": 3, "46-55": 4, "56+": 5}


def export_powerbi(verbose=True) -> dict:
    out = C.POWERBI_DIR
    raw = read_csvs()
    bands = json.load(open(C.REPORT_DIR / "risk_bands.json"))["bands"]
    lo, hi = bands["low_max"], bands["medium_max"]

    # ---------------------------------------------------------------- fact_applications
    sa = pd.read_csv(C.DASH_DIR / "scored_applications.csv")
    loan = raw["loan_applications"][
        [
            "application_id",
            "interest_rate",
            "loan_term_months",
            "applicant_monthly_income",
            "existing_emi",
            "collateral_flag",
            "loan_purpose",
            "decision_date",
        ]
    ]
    hist = raw["credit_history"][["customer_id", "credit_utilization_ratio", "num_late_payments_30d", "num_defaults_prior"]]
    cust = raw["customers"][["customer_id", "annual_income"]]
    fa = (
        sa.merge(loan, on="application_id", how="left")
        .merge(hist, on="customer_id", how="left")
        .merge(cust, on="customer_id", how="left")
    )
    assert len(fa) == len(sa) == 7500
    fa["application_date"] = pd.to_datetime(fa.application_date).dt.date
    fa["decision_date"] = pd.to_datetime(fa.decision_date).dt.date
    fa["credit_band"] = credit_band(fa.credit_score)
    fa["income_band"] = income_band(fa.annual_income)
    fa["score_bucket"] = (
        (fa.risk_score // 10 * 10).clip(upper=90).astype(int).astype(str)
        + "-"
        + ((fa.risk_score // 10 * 10).clip(upper=90) + 9).astype(int).astype(str)
    )
    fa["is_approved"] = (fa.approval_status == "Approved").astype(int)
    fa["is_decided"] = (fa.approval_status != "Under Review").astype(int)
    fa["disbursed_amount"] = np.where(fa.disbursed_flag == 1, fa.approved_amount, 0)
    fa["defaulted_amount"] = np.where(fa.loan_default == 1, fa.approved_amount, 0)
    fa["expected_loss_proxy"] = (fa.p_default * fa.disbursed_amount * 0.60).round(0)  # illustrative 60% LGD
    fa["band_order"] = fa.risk_category.map(BAND_ORDER)
    fa["credit_band_order"] = fa.credit_band.map(CREDIT_BAND_ORDER)
    fa["income_band_order"] = fa.income_band.map(INCOME_BAND_ORDER)
    fa["score_bucket_start"] = (fa.risk_score // 10 * 10).clip(upper=90).astype(int)
    fa = fa.drop(columns=["top_risk_drivers"])

    # ---------------------------------------------------------------- dim_customer (no names/email/phone/DOB)
    sc = pd.read_csv(C.DASH_DIR / "scored_customers.csv")
    sc["age_band"] = pd.cut(sc.age, [17, 25, 35, 45, 55, 100], labels=["<=25", "26-35", "36-45", "46-55", "56+"]).astype(str)
    sc["credit_band"] = credit_band(sc.credit_score)
    sc["income_band"] = income_band(sc.annual_income)
    sc["band_order"] = sc.risk_category.map(BAND_ORDER)
    sc["credit_band_order"] = sc.credit_band.map(CREDIT_BAND_ORDER)
    sc["income_band_order"] = sc.income_band.map(INCOME_BAND_ORDER)
    sc["age_band_order"] = sc.age_band.map(AGE_BAND_ORDER)
    sc["risk_rank"] = sc.risk_score.rank(method="first", ascending=False).astype(int)
    n_apps = sa.groupby("customer_id").size()
    n_def = sa.groupby("customer_id").loan_default.sum(min_count=1)
    sc["num_applications"] = sc.customer_id.map(n_apps).fillna(0).astype(int)
    sc["num_defaults_observed"] = sc.customer_id.map(n_def)
    sc["recommended_action"] = sc.risk_category.map(
        {
            "Low Risk": "Standard / fast-track review",
            "Medium Risk": "Standard manual underwriting",
            "High Risk": "Refer to senior underwriter",
        }
    )
    dim_customer = sc.drop(columns=["age"])

    # ---------------------------------------------------------------- customer_drivers (drill-through)
    drv = (
        sc[["customer_id", "risk_score", "top_risk_drivers"]]
        .assign(driver=lambda x: x.top_risk_drivers.fillna("").str.split(";"))
        .explode("driver")
        .assign(driver=lambda x: x.driver.str.strip())
    )
    drv = drv[drv.driver != ""].copy()
    drv["driver_rank"] = drv.groupby("customer_id").cumcount() + 1
    drv["driver_label"] = drv.driver.str.replace("txn ", "transactions: ").str.capitalize()
    customer_drivers = drv[["customer_id", "driver_rank", "driver_label"]]

    # ---------------------------------------------------------------- dim_date
    dates = pd.date_range("2022-07-01", "2024-06-30", freq="D")
    dim_date = pd.DataFrame(
        {
            "date": dates.date,
            "year": dates.year,
            "quarter": "Q" + dates.quarter.astype(str),
            "month_num": dates.month,
            "month_name": dates.strftime("%b"),
            "year_month": dates.strftime("%Y-%m"),
            "month_label": dates.strftime("%b %Y"),
            "month_start": dates.to_period("M").to_timestamp().date,
        }
    )

    # ---------------------------------------------------------------- dim_risk_band
    dim_band = pd.DataFrame(
        {
            "risk_category": list(BAND_ORDER),
            "band_order": list(BAND_ORDER.values()),
            "score_range": [f"0-{lo}", f"{lo + 1}-{hi}", f"{hi + 1}-100"],
            "band_color": [BAND_COLOR[b] for b in BAND_ORDER],
            "underwriting_action": [
                "Standard / fast-track review",
                "Standard manual underwriting",
                "Refer to senior underwriter",
            ],
        }
    )

    # ---------------------------------------------------------------- model + governance tables
    mc = pd.read_csv(C.REPORT_DIR / "model_comparison.csv")
    tv = pd.read_csv(C.REPORT_DIR / "temporal_validation.csv")
    models = mc[
        [
            "model",
            "cv_roc_auc",
            "test_roc_auc",
            "test_pr_auc",
            "accuracy@tuned",
            "precision@tuned",
            "recall@tuned",
            "f1@tuned",
            "champion",
        ]
    ].merge(tv[["model", "temporal_test_roc_auc", "temporal_test_pr_auc"]], on="model", how="left")
    models.columns = [c.replace("@", "_") for c in models.columns]
    models["champion"] = models.champion.astype(str).str.lower().eq("true").astype(int)
    fair = pd.read_csv(C.REPORT_DIR / "insight_fairness_audit.csv").rename(columns={"Unnamed: 0": "group"})
    fair.insert(0, "dimension", np.where(fair.group.isin(["Female", "Male"]), "Gender", "Age band"))
    fair["group_order"] = range(1, len(fair) + 1)
    tables = {
        "fact_applications": fa,
        "dim_customer": dim_customer,
        "customer_drivers": customer_drivers,
        "dim_date": dim_date,
        "dim_risk_band": dim_band,
        "model_comparison": models,
        "profit_sensitivity": pd.read_csv(C.REPORT_DIR / "profit_sensitivity.csv"),
        "fairness_audit": fair,
        "psi_monitoring": pd.read_csv(C.REPORT_DIR / "monitoring_psi_demo.csv"),
        "feature_importance": pd.read_csv(C.REPORT_DIR / "feature_importance_permutation.csv").head(15),
    }
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    if verbose:
        print("Power BI tables ->", out)
        for name, df in tables.items():
            print(f"  {name:20s} {len(df):>6,} rows x {df.shape[1]} cols")
    return tables


if __name__ == "__main__":
    export_powerbi()
