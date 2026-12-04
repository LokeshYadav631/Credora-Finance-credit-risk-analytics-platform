"""Credora Finance - Credit Risk & Loan Approval dashboard (Streamlit).

Run:   streamlit run dashboard/app.py
Needs: outputs/dashboard_data/*.csv  (created by `python run_pipeline.py`)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))
import charts  # noqa: E402
from src.monitoring import run_monitoring_demo  # noqa: E402
from src.risk_score import LOAN_TYPE_DEFAULTS, score_new_applicant  # noqa: E402

DATA = ROOT / "outputs" / "dashboard_data"
st.set_page_config(page_title="Credora Risk Dashboard", page_icon="📊", layout="wide")


@st.cache_data
def load():
    apps = pd.read_csv(DATA / "scored_applications.csv")
    cust = pd.read_csv(DATA / "scored_customers.csv")
    return apps, cust


@st.cache_data
def load_psi():
    return run_monitoring_demo(save=False)


if not (DATA / "scored_applications.csv").exists():
    st.error("Run `python run_pipeline.py` first - scored data not found.")
    st.stop()
apps, cust = load()

st.title("📊 Credora Finance - Credit Risk & Loan Approval Analytics")
st.caption(
    "Model-based default probability and 0-100 risk score for every application. "
    "Decision support, not automation - scores advise human underwriters and never auto-reject."
)

# ---------------- filters (loan type / state / risk category / application month)
with st.sidebar:
    st.header("Portfolio Filters")
    lt = st.multiselect("Loan type", sorted(apps.loan_type.unique()), default=sorted(apps.loan_type.unique()))
    stt = st.multiselect("State", sorted(apps.state.dropna().unique()), default=sorted(apps.state.dropna().unique()))
    rc = st.multiselect("Risk category", charts.RISK_ORDER, default=charts.RISK_ORDER)
    months = sorted(apps.application_month.unique())
    m0, m1 = st.select_slider("Application month", options=months, value=(months[0], months[-1]))
    st.markdown("---")
    st.caption("Score = round(100 x calibrated P(default)).  Low <= 20 | Medium 21-30 | High > 30")
    st.caption("Governance: PII excluded by design; scores never auto-reject.")

tab_overview, tab_score, tab_monitor = st.tabs(
    ["📊 Portfolio Overview", "🧮 Score a New Applicant", "📈 Monitoring Design (PSI)"]
)

with tab_overview:
    fa = apps[
        apps.loan_type.isin(lt) & apps.state.isin(stt) & apps.risk_category.isin(rc) & apps.application_month.between(m0, m1)
    ]
    fc = cust[cust.state.isin(stt) & cust.risk_category.isin(rc)]
    if "loan_type" in fc:
        fc = fc[fc.loan_type.isin(lt)]

    k = charts.kpis(fa)
    fmt = lambda v, spec: spec.format(v) if pd.notna(v) else "N/A"
    c = st.columns(6)
    c[0].metric("Applications", f"{k['applications']:,}")
    c[1].metric("Approval rate", fmt(k["approval_rate"], "{:.1f}%"))
    c[2].metric("Default rate (disbursed)", fmt(k["default_rate"], "{:.1f}%"))
    c[3].metric("Disbursed value", f"₹{k['disbursed_value_cr']:,.0f} Cr")
    c[4].metric("Avg risk score", fmt(k["avg_risk_score"], "{:.0f}"))
    c[5].metric("High-risk share", fmt(k["high_risk_share"], "{:.0f}%"))

    def draw(fn, df):
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        fn(df, ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    r1 = st.columns([2, 1, 1])
    with r1[0]:
        draw(charts.approval_rate_trend, fa)
    with r1[1]:
        draw(charts.default_by_loan_type, fa)
    with r1[2]:
        draw(charts.risk_distribution, fc)
    r2 = st.columns(2)
    with r2[0]:
        draw(charts.credit_score_trend, fa)
    with r2[1]:
        draw(charts.geography, fa)
    r3 = st.columns(2)
    with r3[0]:
        draw(charts.monthly_applications, fa)
    with r3[1]:
        draw(charts.approval_vs_rejection, fa)

    st.subheader("8  High-risk customer watchlist")
    n = st.slider("Rows", 10, 200, 25)
    tbl = charts.high_risk_table(fc, n)
    st.dataframe(tbl, width="stretch", hide_index=True)
    st.download_button("Download watchlist (CSV)", tbl.to_csv(index=False), "high_risk_watchlist.csv", "text/csv")
    st.caption("No names, e-mails or phone numbers are shown - contact fields are excluded by design.")

with tab_score:
    st.subheader("Score a New Applicant (Decision Support)")
    st.info(
        "Enter application and bureau details below to compute derived affordability ratios, "
        "score against `models/default_model.pkl`, and inspect the top 3 risk drivers. "
        "Decision support only — scores never auto-reject."
    )
    with st.form("score_applicant_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            annual_income = st.number_input(
                "Annual income (INR)", min_value=50000, max_value=50000000, value=600000, step=25000
            )
            credit_score = st.slider("Bureau credit score", min_value=300, max_value=900, value=660)
            utilization = st.slider("Credit utilization ratio", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
            employment_type = st.selectbox(
                "Employment type", ["Salaried", "Business Owner", "Self-Employed", "Retired", "Unemployed"]
            )
        with col2:
            loan_type = st.selectbox(
                "Loan type", sorted(LOAN_TYPE_DEFAULTS.keys()), index=sorted(LOAN_TYPE_DEFAULTS.keys()).index("Personal")
            )
            requested_amount = st.number_input(
                "Requested loan amount (INR)", min_value=10000, max_value=50000000, value=500000, step=25000
            )
            loan_term_months = st.select_slider(
                "Loan term (months)", options=[12, 24, 36, 48, 60, 84, 120, 180, 240], value=36
            )
            existing_emi = st.number_input(
                "Existing monthly EMI (INR)", min_value=0, max_value=2000000, value=5000, step=500
            )
        with col3:
            late_30d = st.number_input("30-day late payments", min_value=0, max_value=50, value=0, step=1)
            late_90d = st.number_input("90-day late payments", min_value=0, max_value=50, value=0, step=1)
            prior_defaults = st.number_input("Prior defaults", min_value=0, max_value=20, value=0, step=1)
            default_rate = LOAN_TYPE_DEFAULTS[loan_type][0]
            interest_rate = st.number_input(
                "Interest rate (% p.a.)", min_value=1.0, max_value=45.0, value=float(default_rate), step=0.25
            )

        submitted = st.form_submit_button("Compute Risk Score", type="primary")

    if submitted or "last_score_result" not in st.session_state:
        st.session_state["last_score_result"] = score_new_applicant(
            {
                "annual_income": annual_income,
                "credit_score": credit_score,
                "credit_utilization_ratio": utilization,
                "num_late_payments_30d": late_30d,
                "num_late_payments_90d": late_90d,
                "num_defaults_prior": prior_defaults,
                "loan_type": loan_type,
                "requested_amount": requested_amount,
                "loan_term_months": loan_term_months,
                "existing_emi": existing_emi,
                "employment_type": employment_type,
                "interest_rate": interest_rate,
            }
        )

    res = st.session_state["last_score_result"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk Score (0-100)", res["score"])
    m2.metric("Risk Band", res["band"])
    m3.metric("Calibrated P(default)", f"{res['p_default'] * 100:.1f}%")
    m4.metric("Computed DTI", f"{res['computed_features']['debt_to_income_ratio']:.2f}")

    if res["band"] == "High Risk":
        st.error(f"**Underwriter Guidance:** {res['recommendation']}")
    elif res["band"] == "Medium Risk":
        st.warning(f"**Underwriter Guidance:** {res['recommendation']}")
    else:
        st.success(f"**Underwriter Guidance:** {res['recommendation']}")

    st.markdown("**Top 3 Risk Drivers (from linear scorecard):**")
    if res["drivers"]:
        for idx, drv in enumerate(res["drivers"], start=1):
            st.write(f"{idx}. `{drv}`")
    else:
        st.write("No positive risk-raising drivers identified above baseline.")

    cf = res["computed_features"]
    st.caption(
        f"Derived ratios — Estimated New EMI: ₹{cf['estimated_new_emi']:,.0f}/mo | "
        f"Loan-to-Income: {cf['loan_to_income']:.2f}x | Interest Rate Used: {cf['interest_rate_used']:.2f}%"
    )

with tab_monitor:
    st.subheader("Monitoring Design (Simulated PSI Drift Check)")
    st.warning(
        "**Monitoring Design Demo (Not Live Production Telemetry):** This view simulates drift monitoring by "
        "comparing the training window (`2022-07` to `2023-12`) against the newest 6 months (`2024-01` to `2024-06`). "
        "Rule of thumb: PSI < 0.10 Stable, 0.10-0.25 Monitor, >= 0.25 Investigate."
    )
    psi_df = load_psi()
    st.dataframe(psi_df, width="stretch", hide_index=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ordered = psi_df.sort_values("psi")
    colors = ["#e76f51" if v >= 0.25 else "#e9c46a" if v >= 0.10 else "#2a9d8f" for v in ordered["psi"]]
    ax.barh(ordered["feature"], ordered["psi"], color=colors)
    ax.axvline(0.10, ls="--", c="#e9c46a", lw=1.2, label="Monitor (0.10)")
    ax.axvline(0.25, ls="--", c="#e76f51", lw=1.2, label="Investigate (0.25)")
    ax.set_title("Simulated Population Stability Index (PSI)")
    ax.set_xlabel("PSI")
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
