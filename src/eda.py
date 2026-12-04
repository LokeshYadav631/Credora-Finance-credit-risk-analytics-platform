"""Step 3: Exploratory data analysis (Python half; the SQL half is src/data_load.py + sql/analysis_sqlite.sql)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config as C
from src.features import TARGET, build_master, disbursed_only, model_columns

sns.set_theme(style="whitegrid", context="notebook")
PAL = {"No default": "#2a9d8f", "Default": "#e76f51"}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"{name}.png", dpi=130)
    plt.close(fig)


def run_eda(df=None, verbose=True):
    df = build_master() if df is None else df
    d = disbursed_only(df)
    d["outcome"] = d[TARGET].map({0: "No default", 1: "Default"})
    base = d[TARGET].mean()
    notes = {}

    # 1 - applicant demographics
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(df.drop_duplicates("customer_id").age, bins=25, ax=ax[0], color="#264653")
    ax[0].set_title("Applicant age")
    emp = df.drop_duplicates("customer_id").employment_type.value_counts()
    sns.barplot(x=emp.values, y=emp.index, ax=ax[1], color="#2a9d8f")
    ax[1].set_title("Employment type (customers)")
    inc = df.drop_duplicates("customer_id").annual_income / 1e5
    sns.histplot(inc[inc < inc.quantile(0.99)], bins=40, ax=ax[2], color="#e9c46a")
    ax[2].set_title("Annual income (₹ lakh, <99th pct)")
    _save(fig, "01_demographics")

    # 2 - income patterns vs default
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    d["income_band"] = pd.cut(
        d.annual_income, [0, 3e5, 6e5, 1e6, 1.5e6, 1e8], labels=["<3L", "3-6L", "6-10L", "10-15L", "15L+"]
    )
    r = d.groupby("income_band", observed=True)[TARGET].mean() * 100
    notes["default_by_income_band"] = {str(k): round(v, 1) for k, v in r.items()}
    sns.barplot(x=r.index.astype(str), y=r.values, ax=ax[0], color="#e76f51")
    ax[0].axhline(base * 100, ls="--", c="k", lw=1)
    ax[0].set_title("Default rate by income band (%) - dashed = portfolio")
    ax[0].set_ylabel("%")
    r = d.groupby("employment_type")[TARGET].mean().sort_values() * 100
    sns.barplot(x=r.values, y=r.index, ax=ax[1], color="#e76f51")
    ax[1].axvline(base * 100, ls="--", c="k", lw=1)
    ax[1].set_title("Default rate by employment type (%)")
    notes["default_by_employment"] = r.round(1).to_dict()
    _save(fig, "02_income_employment_default")

    # 3 - credit history
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for k, c in PAL.items():
        sns.kdeplot(d[d.outcome == k].credit_score, ax=ax[0], fill=True, alpha=0.35, color=c, label=k)
        sns.kdeplot(d[d.outcome == k].credit_utilization_ratio, ax=ax[1], fill=True, alpha=0.35, color=c, label=k)
    ax[0].set_title("Credit score by outcome")
    ax[1].set_title("Credit utilisation by outcome")
    ax[0].legend()
    d["score_band"] = pd.cut(d.credit_score, [299, 500, 580, 650, 700, 750, 900])
    r = d.groupby("score_band", observed=True)[TARGET].mean() * 100
    sns.barplot(x=r.index.astype(str), y=r.values, ax=ax[2], color="#264653")
    ax[2].set_title("Default rate by bureau score band (%)")
    plt.setp(ax[2].get_xticklabels(), rotation=25)
    _save(fig, "03_credit_history")
    notes["default_by_score_band"] = {str(k): round(v, 1) for k, v in r.items()}

    # 4 - repayment behaviour
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, col, t in zip(
        ax,
        ["num_late_payments_30d", "num_late_payments_90d", "num_defaults_prior"],
        ["30-day late payments", "90-day late payments", "Prior defaults"],
    ):
        r = d.assign(v=d[col].clip(upper=5)).groupby("v")[TARGET].agg(["mean", "size"])
        r = r[r["size"] >= 15]
        sns.barplot(x=r.index.astype(int), y=r["mean"] * 100, ax=a, color="#e76f51")
        a.set_title(f"Default rate vs {t} (%)")
    _save(fig, "04_repayment_behaviour")

    # 5 - loan distribution & default trends
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    lt = df.groupby("loan_type").requested_amount.median().sort_values() / 1e5
    sns.barplot(x=lt.values, y=lt.index, ax=ax[0], color="#2a9d8f")
    ax[0].set_title("Median requested amount (₹ lakh)")
    r = d.groupby("loan_type")[TARGET].mean().sort_values() * 100
    sns.barplot(x=r.values, y=r.index, ax=ax[1], color="#e76f51")
    ax[1].axvline(base * 100, ls="--", c="k", lw=1)
    ax[1].set_title("Default rate by loan type (%)")
    d["dti_band"] = pd.cut(d.debt_to_income_ratio, [0, 0.25, 0.5, 1, 2, 3.01])
    r = d.groupby("dti_band", observed=True)[TARGET].mean() * 100
    sns.barplot(x=r.index.astype(str), y=r.values, ax=ax[2], color="#264653")
    ax[2].set_title("Default rate by DTI band (%)")
    _save(fig, "05_loan_distribution_default")
    notes["default_by_dti_band"] = {str(k): round(v, 1) for k, v in r.items()}

    # 6 - time trends
    m = df.groupby("application_month").agg(
        applications=("application_id", "size"), approved=("approval_status", lambda s: (s == "Approved").mean() * 100)
    )
    dm = d.groupby("application_month")[TARGET].mean() * 100
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].bar(m.index, m.applications, color="#2a9d8f")
    ax[0].set_title("Monthly applications")
    plt.setp(ax[0].get_xticklabels(), rotation=90, fontsize=7)
    ax[1].plot(m.index, m.approved, marker="o", label="Approval rate %")
    ax[1].plot(dm.index, dm.values, marker="s", c="#e76f51", label="Default rate % (disbursed that month)")
    ax[1].legend()
    ax[1].set_title("Approval and default rate by application month")
    plt.setp(ax[1].get_xticklabels(), rotation=90, fontsize=7)
    _save(fig, "06_monthly_trends")

    # 7 - transactions
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    sns.boxplot(
        data=d, x="outcome", y=np.log10(d.txn_avg_balance.clip(lower=1)), ax=ax[0], palette=PAL, hue="outcome", legend=False
    )
    ax[0].set_title("log10 average balance (6 months)")
    sns.boxplot(
        data=d, x="outcome", y=d.txn_emi_share_outflow.clip(upper=1), ax=ax[1], palette=PAL, hue="outcome", legend=False
    )
    ax[1].set_title("EMI share of outflows")
    sns.boxplot(
        data=d, x="outcome", y=d.txn_inflow_outflow_ratio.clip(upper=3), ax=ax[2], palette=PAL, hue="outcome", legend=False
    )
    ax[2].set_title("Inflow / outflow ratio")
    _save(fig, "07_transaction_behaviour")

    # 8 - geography
    st = df.groupby("state").agg(
        applications=("application_id", "size"), approved_value_cr=("approved_amount", lambda s: s.sum() / 1e7)
    )
    st["default_rate"] = d.groupby("state")[TARGET].mean() * 100
    st = st.sort_values("approved_value_cr")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(x=st.approved_value_cr, y=st.index, ax=ax[0], color="#2a9d8f")
    ax[0].set_title("Approved loan value by state (₹ crore)")
    sns.barplot(x=st.default_rate, y=st.index, ax=ax[1], color="#e76f51")
    ax[1].axvline(base * 100, ls="--", c="k", lw=1)
    ax[1].set_title("Default rate by state (%)")
    _save(fig, "08_geography")

    # 9 - correlation with target
    nums, _ = model_columns(df)
    corr = d[nums].corrwith(d[TARGET]).sort_values()
    sel = pd.concat([corr.head(10), corr.tail(10)])
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.barplot(x=sel.values, y=sel.index, ax=ax, color="#264653")
    ax.set_title("Top correlations with default (disbursed loans)")
    _save(fig, "09_correlation_with_default")
    notes["top_corr"] = corr.round(3).tail(5).to_dict()
    h = d[
        [
            "credit_score",
            "debt_to_income_ratio",
            "credit_utilization_ratio",
            "num_late_payments_30d",
            "loan_to_income",
            "emi_to_income",
            "txn_avg_balance",
            "annual_income",
            TARGET,
        ]
    ].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(h, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation matrix - key features")
    _save(fig, "10_correlation_heatmap")

    # missing / duplicate profile
    prof = pd.DataFrame({"missing": df.isna().sum(), "missing_pct": (df.isna().mean() * 100).round(2)}).query("missing > 0")
    prof.to_csv(C.REPORT_DIR / "missing_values_after_join.csv")
    notes["duplicates"] = int(df.application_id.duplicated().sum())
    notes["base_default_rate"] = float(round(base * 100, 2))
    if verbose:
        print("EDA figures saved to", C.FIG_DIR)
        print(prof)
    return notes


if __name__ == "__main__":
    print(run_eda())
