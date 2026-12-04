"""Chart builders for the 8 required dashboard components. Used by app.py (Streamlit) and the static PNG export,
so what you see in the app is exactly what is tested in the pipeline."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RISK_COLORS = {"Low Risk": "#2a9d8f", "Medium Risk": "#e9c46a", "High Risk": "#e76f51"}
RISK_ORDER = ["Low Risk", "Medium Risk", "High Risk"]
TARGET = "loan_default"


def kpis(apps: pd.DataFrame) -> dict:
    decided = apps[apps.approval_status.isin(["Approved", "Rejected"])]
    disb = apps[apps[TARGET].notna()]
    return {
        "applications": len(apps),
        "approval_rate": (decided.approval_status == "Approved").mean() * 100 if len(decided) else np.nan,
        "default_rate": disb[TARGET].mean() * 100 if len(disb) else np.nan,
        "disbursed_value_cr": disb.approved_amount.sum() / 1e7,
        "avg_risk_score": apps.risk_score.mean() if len(apps) else np.nan,
        "high_risk_share": (apps.risk_category == "High Risk").mean() * 100 if len(apps) else np.nan,
    }


def _empty(ax, title):
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    ax.text(0.5, 0.5, "No data for current filters", ha="center", va="center", transform=ax.transAxes)


def approval_rate_trend(apps, ax):  # 1
    decided = apps[apps.approval_status.isin(["Approved", "Rejected"])]
    t = "1  Loan approval rate by month (%)"
    if decided.empty:
        return _empty(ax, t)
    m = decided.groupby("application_month").approval_status.apply(lambda s: (s == "Approved").mean() * 100)
    ax.plot(m.index, m.values, marker="o", color="#264653")
    ax.axhline(m.mean(), ls="--", c="grey", lw=1)
    ax.set_title(t, fontsize=11, loc="left", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=90, labelsize=7)


def default_by_loan_type(apps, ax):  # 2
    d = apps[apps[TARGET].notna()]
    t = "2  Default rate by loan type (%)"
    if d.empty:
        return _empty(ax, t)
    r = d.groupby("loan_type")[TARGET].mean().sort_values() * 100
    ax.barh(r.index, r.values, color="#e76f51")
    ax.axvline(d[TARGET].mean() * 100, ls="--", c="k", lw=1)
    for i, v in enumerate(r.values):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=8)
    ax.set_title(t, fontsize=11, loc="left", fontweight="bold")


def risk_distribution(cust, ax):  # 3
    t = "3  Customer risk distribution"
    if cust.empty:
        return _empty(ax, t)
    c = cust.risk_category.value_counts().reindex(RISK_ORDER).fillna(0)
    ax.pie(
        c.values,
        labels=[f"{k}\n{int(v):,}" for k, v in c.items()],
        colors=[RISK_COLORS[k] for k in c.index],
        startangle=90,
        wedgeprops=dict(width=0.42, edgecolor="white"),
        textprops={"fontsize": 8},
        autopct=lambda p: f"{p:.0f}%",
        pctdistance=0.79,
    )
    ax.set_title(t, fontsize=11, loc="left", fontweight="bold")


def credit_score_trend(apps, ax):  # 4
    t = "4  Applicant credit score by application month"
    if apps.empty:
        return _empty(ax, t)
    g = apps.groupby("application_month").credit_score.agg(["mean", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
    g.columns = ["mean", "q25", "q75"]
    ax.fill_between(g.index, g.q25, g.q75, alpha=0.25, color="#2a9d8f")
    ax.plot(g.index, g["mean"], color="#264653", marker="o", ms=3)
    ax.set_title(t, fontsize=11, loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=90, labelsize=7)


def geography(apps, ax):  # 5
    t = "5  Approved loan value by state (₹ crore)"
    a = apps[apps.approval_status == "Approved"]
    if a.empty:
        return _empty(ax, t)
    r = a.groupby("state").approved_amount.sum().sort_values().tail(13) / 1e7
    ax.barh(r.index, r.values, color="#2a9d8f")
    ax.set_title(t, fontsize=11, loc="left", fontweight="bold")
    ax.tick_params(axis="y", labelsize=8)


def monthly_applications(apps, ax):  # 6
    t = "6  Monthly loan applications"
    if apps.empty:
        return _empty(ax, t)
    m = apps.groupby("application_month").size()
    ax.bar(m.index, m.values, color="#264653")
    ax.set_title(t, fontsize=11, loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=90, labelsize=7)


def approval_vs_rejection(apps, ax):  # 7
    t = "7  Approval vs rejection trend"
    if apps.empty:
        return _empty(ax, t)
    m = pd.crosstab(apps.application_month, apps.approval_status)
    cols = {"Approved": "#2a9d8f", "Rejected": "#e76f51", "Under Review": "#e9c46a"}
    ax.stackplot(
        m.index,
        *[m[c] if c in m else np.zeros(len(m)) for c in cols],
        labels=list(cols),
        colors=list(cols.values()),
        alpha=0.9,
    )
    ax.legend(fontsize=7, loc="upper left", ncol=3)
    ax.set_title(t, fontsize=11, loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=90, labelsize=7)


def high_risk_table(cust, n=15) -> pd.DataFrame:  # 8
    cols = [
        "customer_id",
        "state",
        "employment_type",
        "credit_score",
        "debt_to_income_ratio",
        "risk_score",
        "risk_category",
        "top_risk_drivers",
    ]
    return cust[cust.risk_category == "High Risk"].sort_values("risk_score", ascending=False)[cols].head(n)


def static_dashboard(apps: pd.DataFrame, cust: pd.DataFrame, path=None):
    """Composite PNG of all eight components (for the report / README)."""
    k = kpis(apps)
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(4, 4, height_ratios=[0.35, 1, 1, 1.05], hspace=0.55, wspace=0.35)
    fig.suptitle(
        "Credora Finance - Credit Risk & Loan Approval Dashboard", fontsize=18, fontweight="bold", x=0.02, ha="left"
    )
    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    items = [
        ("Applications", f"{k['applications']:,}"),
        ("Approval rate", f"{k['approval_rate']:.1f}%"),
        ("Default rate (disbursed)", f"{k['default_rate']:.1f}%"),
        ("Disbursed value", f"₹{k['disbursed_value_cr']:,.0f} Cr"),
        ("Avg risk score", f"{k['avg_risk_score']:.0f}"),
        ("High-risk share", f"{k['high_risk_share']:.0f}%"),
    ]
    for i, (a, b) in enumerate(items):
        x = i / len(items) + 0.01
        ax.text(x, 0.72, b, fontsize=20, fontweight="bold", color="#264653", transform=ax.transAxes)
        ax.text(x, 0.15, a, fontsize=10, color="grey", transform=ax.transAxes)
    approval_rate_trend(apps, fig.add_subplot(gs[1, :2]))
    default_by_loan_type(apps, fig.add_subplot(gs[1, 2]))
    risk_distribution(cust, fig.add_subplot(gs[1, 3]))
    credit_score_trend(apps, fig.add_subplot(gs[2, :2]))
    geography(apps, fig.add_subplot(gs[2, 2:]))
    monthly_applications(apps, fig.add_subplot(gs[3, :2]))
    approval_vs_rejection(apps, fig.add_subplot(gs[3, 2:]))
    if path:
        fig.savefig(path, dpi=110, bbox_inches="tight")
    return fig
