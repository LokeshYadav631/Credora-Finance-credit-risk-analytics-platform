"""Step 9: Business insights & recommendations - every number in the written report comes from here."""

import json

import numpy as np
import pandas as pd

from src import config as C
from src.features import TARGET


def run_insights(verbose=True):
    sa = pd.read_csv(C.DASH_DIR / "scored_applications.csv")
    sc = pd.read_csv(C.DASH_DIR / "scored_customers.csv")
    cust = pd.read_csv(C.DATA_DIR / "customers.csv")[["customer_id", "gender", "age"]]
    bands = json.load(open(C.REPORT_DIR / "risk_bands.json"))["bands"]
    disb = sa[sa[TARGET].notna()].copy()
    base = disb[TARGET].mean()
    out = {"base_default_rate_pct": round(base * 100, 2), "bands": bands}

    # 1) Does the score rank risk? (score bands on disbursed loans, out-of-fold scores)
    band = (
        disb.groupby("risk_category")
        .agg(
            loans=(TARGET, "size"),
            defaults=(TARGET, "sum"),
            default_rate_pct=(TARGET, lambda s: s.mean() * 100),
            disbursed_value_cr=("approved_amount", lambda s: s.sum() / 1e7),
        )
        .round(2)
        .reindex(["Low Risk", "Medium Risk", "High Risk"])
    )
    band["share_of_loans_pct"] = (band.loans / band.loans.sum() * 100).round(1)
    band["share_of_defaults_pct"] = (band.defaults / band.defaults.sum() * 100).round(1)
    band["lift_vs_portfolio"] = (band.default_rate_pct / (base * 100)).round(2)
    band.to_csv(C.REPORT_DIR / "insight_score_band_performance.csv")

    # 2) Policy simulation: what if loans above a score cut-off had been declined?
    rows = []
    for cut in [20, 25, 30, 35, 40, 45, 50]:
        keep, drop = disb[disb.risk_score <= cut], disb[disb.risk_score > cut]
        rows.append(
            dict(
                decline_if_score_above=cut,
                loans_declined=len(drop),
                pct_of_book_declined=round(len(drop) / len(disb) * 100, 1),
                defaults_avoided=int(drop[TARGET].sum()),
                pct_of_defaults_avoided=round(drop[TARGET].sum() / disb[TARGET].sum() * 100, 1),
                good_loans_lost=int((drop[TARGET] == 0).sum()),
                default_rate_after_pct=round(keep[TARGET].mean() * 100, 1),
                disbursed_value_declined_cr=round(drop.approved_amount.sum() / 1e7, 1),
                value_in_defaulted_loans_avoided_cr=round(drop.loc[drop[TARGET] == 1, "approved_amount"].sum() / 1e7, 1),
            )
        )
    sim = pd.DataFrame(rows)
    sim.to_csv(C.REPORT_DIR / "insight_policy_simulation.csv", index=False)

    # 3) Under-review queue triage (decision pending -> actionable)
    ur = sa[sa.approval_status == "Under Review"].sort_values("risk_score", ascending=False)
    ur_tbl = (
        ur.groupby("risk_category")
        .agg(applications=("application_id", "size"), requested_cr=("requested_amount", lambda s: s.sum() / 1e7))
        .round(2)
    )
    ur[
        ["application_id", "customer_id", "loan_type", "requested_amount", "risk_score", "risk_category", "top_risk_drivers"]
    ].to_csv(C.REPORT_DIR / "insight_under_review_triage.csv", index=False)

    # 4) Approved-and-disbursed book by band (what policy let through)
    appr = sa[sa.approval_status == "Approved"]
    rej = sa[sa.approval_status == "Rejected"]
    out["approved_high_risk_pct"] = round((appr.risk_category == "High Risk").mean() * 100, 1)
    out["rejected_low_risk_pct_modelled"] = round((rej.risk_category == "Low Risk").mean() * 100, 1)
    out["under_review_by_band"] = ur_tbl.to_dict("index")

    # 5) Segment hot-spots (disbursed): loan type, state, employment, month, with min volume filter
    def seg(col, minn=60):
        t = (
            disb.groupby(col)
            .agg(
                loans=(TARGET, "size"), default_rate_pct=(TARGET, lambda s: s.mean() * 100), avg_score=("risk_score", "mean")
            )
            .round(1)
        )
        return t[t.loans >= minn].sort_values("default_rate_pct", ascending=False)

    seg("loan_type").to_csv(C.REPORT_DIR / "insight_segment_loan_type.csv")
    seg("state").to_csv(C.REPORT_DIR / "insight_segment_state.csv")
    emp = (
        disb.merge(sc[["customer_id", "employment_type"]].rename(columns={"employment_type": "emp"}), on="customer_id")
        .groupby("emp")
        .agg(loans=(TARGET, "size"), default_rate_pct=(TARGET, lambda s: s.mean() * 100))
        .round(1)
        .sort_values("default_rate_pct", ascending=False)
    )
    emp.to_csv(C.REPORT_DIR / "insight_segment_employment.csv")
    monthly = (
        disb.groupby(disb.application_date.str[:7])
        .agg(
            loans=(TARGET, "size"),
            default_rate_pct=(TARGET, lambda s: s.mean() * 100),
            high_risk_share_pct=("risk_category", lambda s: (s == "High Risk").mean() * 100),
        )
        .round(1)
    )
    monthly.to_csv(C.REPORT_DIR / "insight_monthly_quality.csv")
    first, last = monthly.iloc[:12].default_rate_pct.mean(), monthly.iloc[12:].default_rate_pct.mean()
    out["monthly_default_first12_vs_last12"] = [round(first, 1), round(last, 1)]

    # 6) Watchlist: top 25 highest-risk customers with drivers (no PII)
    wl = sc[sc.risk_category == "High Risk"].head(25)[
        ["customer_id", "state", "employment_type", "credit_score", "debt_to_income_ratio", "risk_score", "top_risk_drivers"]
    ]
    wl.to_csv(C.REPORT_DIR / "insight_high_risk_watchlist_top25.csv", index=False)

    # 7) Extended descriptive fairness audit (gender / age were NOT/reviewed model inputs; report approval + error rates)
    all_m = sa.merge(cust, on="customer_id")
    all_m["age_band"] = pd.cut(all_m.age, [17, 25, 35, 45, 55, 100], labels=["<=25", "26-35", "36-45", "46-55", "56+"])

    def _fair_group(grp_col):
        decided = all_m[all_m.approval_status.isin(["Approved", "Rejected"])]
        appr_rate = decided.groupby(grp_col, observed=True).approval_status.apply(lambda s: (s == "Approved").mean() * 100)
        d_sub = all_m[all_m[TARGET].notna()].copy()
        d_sub["pred_high"] = (d_sub["risk_category"] == "High Risk").astype(int)

        def _err(g):
            y = g[TARGET].values
            p = g["pred_high"].values
            neg = (y == 0).sum()
            pos = (y == 1).sum()
            fp = ((p == 1) & (y == 0)).sum()
            fn = ((p == 0) & (y == 1)).sum()
            tp = ((p == 1) & (y == 1)).sum()
            return pd.Series(
                {
                    "loans": len(g),
                    "actual_default_pct": y.mean() * 100,
                    "avg_score": g["risk_score"].mean(),
                    "high_risk_flag_pct": p.mean() * 100,
                    "fpr_pct": (fp / neg * 100) if neg else np.nan,
                    "fnr_pct": (fn / pos * 100) if pos else np.nan,
                    "recall_pct": (tp / pos * 100) if pos else np.nan,
                }
            )

        tbl = d_sub.groupby(grp_col, observed=True).apply(_err, include_groups=False)
        tbl.insert(0, "approval_rate_pct", appr_rate)
        return tbl

    fair = pd.concat([_fair_group("gender"), _fair_group("age_band")]).round(1)
    fair.to_csv(C.REPORT_DIR / "insight_fairness_audit.csv")

    out["portfolio"] = {
        "disbursed_loans": int(len(disb)),
        "disbursed_value_cr": round(disb.approved_amount.sum() / 1e7, 1),
        "defaulted_value_cr": round(disb.loc[disb[TARGET] == 1, "approved_amount"].sum() / 1e7, 1),
        "defaulted_value_share_pct": round(
            disb.loc[disb[TARGET] == 1, "approved_amount"].sum() / disb.approved_amount.sum() * 100, 1
        ),
    }
    json.dump(out, open(C.REPORT_DIR / "insights_summary.json", "w"), indent=2, default=str)
    if verbose:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        print(band.to_string())
        print(sim.to_string(index=False))
        print(ur_tbl)
        print(json.dumps(out, indent=1, default=str))
        print(seg("loan_type"))
        print(seg("state").head(5))
        print(seg("state").tail(3))
        print(emp)
        print(fair)
        print(monthly.tail(6))
    return out


if __name__ == "__main__":
    run_insights()
