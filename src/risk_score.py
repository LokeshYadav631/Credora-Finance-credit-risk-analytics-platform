"""Step 6: Credit-risk scoring engine.  P(default) -> calibrated probability -> 0-100 score -> Low/Medium/High.

risk_score = round(100 * calibrated P(default))                       (PRD 13.7)
Band cut-offs are tuned on out-of-fold predictions (see choose_bands) instead of the PRD's illustrative 33/66,
because a book with a 23% base default rate rarely produces probabilities above 0.66.

  python -m src.risk_score        (needs models/all_models.pkl from src.train)
"""

from functools import lru_cache
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from src import config as C
from src.calibration import PlattCalibrator
from src.data_load import get_connection, read_csvs
from src.features import TARGET, build_master, disbursed_only, estimated_new_emi


# --------------------------------------------------------------------------- score bands
def choose_bands(score, y, low_ratio=0.5, high_ratio=2.0, step=5, min_share=0.08):
    """Transparent, business-readable band rule (cut-offs rounded to multiples of `step`):
      Low    : widest score range [0, low_max] whose observed default rate is <= low_ratio  x portfolio base rate
      High   : score range (medium_max, 100] with observed default rate >= high_ratio x base rate and >= min_share of loans
      Medium : everything in between.
    Returns (low_max, medium_max)."""
    s, y = np.asarray(score), np.asarray(y)
    base, n = y.mean(), len(y)
    cuts = list(range(step, 100, step))
    low_max = max([c for c in cuts if (s <= c).sum() >= min_share * n and y[s <= c].mean() <= low_ratio * base] or [step])
    hi = [c for c in cuts if c >= low_max + step and (s > c).sum() >= min_share * n and y[s > c].mean() >= high_ratio * base]
    medium_max = min(hi) if hi else low_max + step
    return int(low_max), int(medium_max)


def categorize(score, bands):
    lo, hi = bands
    return np.where(score <= lo, "Low Risk", np.where(score <= hi, "Medium Risk", "High Risk"))


# --------------------------------------------------------------------------- reference application
def reference_applications(raw: dict, apps: pd.DataFrame) -> pd.DataFrame:
    """For customers who never applied, score them on a standardised 'typical personal loan' so that every
    customer has a risk score. Amount is the median personal loan capped at 1.5x annual income."""
    applied = set(raw["loan_applications"].customer_id)
    c = raw["customers"][~raw["customers"].customer_id.isin(applied)].copy()
    pl = raw["loan_applications"].query("loan_type == 'Personal'")
    t = raw["transactions"].assign(emi=lambda x: x.amount.where(x.category == "EMI", 0)).groupby("customer_id").emi.sum() / 6
    c["existing_emi"] = c.customer_id.map(t).fillna(0).round(0)
    amt = np.minimum(pl.requested_amount.median(), 1.5 * c.annual_income).round(-3)
    term, rate = 48, float(pl.interest_rate.median())
    from src.features import estimated_new_emi

    new_emi = estimated_new_emi(amt, rate, term)
    mi = c.annual_income / 12
    ref = pd.DataFrame(
        {
            "application_id": "REF-" + c.customer_id,
            "customer_id": c.customer_id,
            "application_date": "2024-06-30",
            "loan_type": "Personal",
            "loan_purpose": "Reference",
            "requested_amount": amt,
            "loan_term_months": term,
            "interest_rate": rate,
            "applicant_monthly_income": mi.round(0),
            "existing_emi": c.existing_emi,
            "debt_to_income_ratio": ((c.existing_emi + new_emi) / mi).clip(upper=3).round(3),
            "collateral_flag": 0,
            "approval_status": "Reference",
            "approved_amount": 0,
            "decision_date": np.nan,
            "disbursed_flag": 0,
            TARGET: np.nan,
        }
    )
    return ref


# --------------------------------------------------------------------------- reason codes (explainability)
def reason_codes(lr_pipeline, X: pd.DataFrame, top_k=3) -> list:
    """Per-applicant top risk drivers from a linear scorecard: contribution = coefficient x standardised value."""
    prep, clf = lr_pipeline.named_steps["prep"], lr_pipeline.named_steps["clf"]
    Z = prep.transform(X)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    contrib = Z * clf.coef_[0]
    out = []
    for row in contrib:
        idx = np.argsort(-row)[:top_k]
        out.append("; ".join(names[i].replace("_", " ") for i in idx if row[i] > 0))
    return out


# --------------------------------------------------------------------------- main scoring routine
def score_everything(save=True, verbose=True):
    bundle = joblib.load(C.MODEL_DIR / "all_models.pkl")
    champ_name, feats = bundle["champion"], bundle["features"]
    raw = read_csvs()
    master = build_master(raw)
    d = disbursed_only(master)

    # 1) Out-of-fold probabilities for disbursed loans (honest scores: no loan is scored by a model that saw it)
    cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    template = clone(bundle["models"][champ_name])
    oof = cross_val_predict(template, d[feats], d[TARGET], cv=cv, groups=d.customer_id, method="predict_proba")[:, 1]
    calib = PlattCalibrator().fit(oof, d[TARGET])
    p_oof = calib.predict(oof)
    score_oof = np.round(100 * p_oof).astype(int)
    bands = choose_bands(score_oof, d[TARGET].values)

    # 2) Final model refit on all labelled loans, used for applications without an observed outcome
    final = clone(bundle["models"][champ_name]).fit(d[feats], d[TARGET])
    joblib.dump(
        {
            "model": final,
            "calibrator": calib,
            "bands": bands,
            "features": feats,
            "champion": champ_name,
            "lr_explainer": bundle["models"]["Logistic Regression"],
        },
        C.MODEL_DIR / "default_model.pkl",
    )

    apps = master.copy()
    apps["p_raw"] = final.predict_proba(apps[feats])[:, 1]
    apps["p_default"] = calib.predict(apps["p_raw"])
    lab = apps[TARGET].notna()
    oof_map = pd.Series(p_oof, index=d.application_id.values)
    apps.loc[lab, "p_default"] = apps.loc[lab, "application_id"].map(oof_map).values
    apps["risk_score"] = np.round(100 * apps.p_default).astype(int)
    apps["risk_category"] = categorize(apps.risk_score.values, bands)
    apps["top_risk_drivers"] = reason_codes(bundle["models"]["Logistic Regression"], apps[feats])

    # 3) Customer-level score: latest application; reference application for customers who never applied
    latest = apps.sort_values("application_date").groupby("customer_id").tail(1)
    ref = reference_applications(raw, apps)
    refm = build_master({**raw, "loan_applications": ref})
    refm["p_default"] = calib.predict(final.predict_proba(refm[feats])[:, 1])
    refm["risk_score"] = np.round(100 * refm.p_default).astype(int)
    refm["risk_category"] = categorize(refm.risk_score.values, bands)
    refm["top_risk_drivers"] = reason_codes(bundle["models"]["Logistic Regression"], refm[feats])
    latest = latest.assign(score_basis="latest application")
    refm = refm.assign(score_basis="reference personal loan (no application on file)")
    cols = [
        "customer_id",
        "application_id",
        "score_basis",
        "p_default",
        "risk_score",
        "risk_category",
        "top_risk_drivers",
        "city",
        "state",
        "employment_type",
        "age",
        "annual_income",
        "credit_score",
        "credit_utilization_ratio",
        "debt_to_income_ratio",
        "num_late_payments_30d",
        "num_defaults_prior",
        "loan_type",
        "requested_amount",
    ]
    sc = pd.concat([latest[cols], refm[cols]], ignore_index=True).sort_values("risk_score", ascending=False)
    sc["p_default"] = sc.p_default.round(4)
    assert sc.customer_id.is_unique and len(sc) == 5000

    app_cols = [
        "application_id",
        "customer_id",
        "application_date",
        "application_month",
        "loan_type",
        "requested_amount",
        "approval_status",
        "approved_amount",
        "disbursed_flag",
        TARGET,
        "state",
        "city",
        "p_default",
        "risk_score",
        "risk_category",
        "top_risk_drivers",
        "credit_score",
        "debt_to_income_ratio",
        "employment_type",
    ]
    sa = apps[app_cols].assign(p_default=lambda x: x.p_default.round(4))

    if save:
        sc.to_csv(C.DASH_DIR / "scored_customers.csv", index=False)
        sa.to_csv(C.DASH_DIR / "scored_applications.csv", index=False)
        con = get_connection()
        sc.to_sql("scored_customers", con, if_exists="replace", index=False)
        sa.to_sql("scored_applications", con, if_exists="replace", index=False)
        con.commit()
        con.close()
        json.dump(
            {
                "bands": {"low_max": bands[0], "medium_max": bands[1]},
                "champion": champ_name,
                "prd_default_bands": list(C.PRD_BANDS),
            },
            open(C.REPORT_DIR / "risk_bands.json", "w"),
            indent=2,
        )

    if verbose:
        band_tbl = (
            d.assign(score=score_oof, cat=categorize(score_oof, bands))
            .groupby("cat")
            .agg(loans=(TARGET, "size"), default_rate=(TARGET, "mean"))
            .round(3)
        )
        print("bands (Low<=%d, Medium<=%d, High>%d)" % (bands[0], bands[1], bands[1]))
        print(band_tbl)
        print("score quantiles", np.percentile(score_oof, [5, 25, 50, 75, 95, 100]))
        print(sc.risk_category.value_counts())
    return dict(scored_customers=sc, scored_applications=sa, bands=bands, oof_score=score_oof, oof_p=p_oof, d=d, calib=calib)


LOAN_TYPE_DEFAULTS = {
    "Auto": (11.56, 1),
    "Business": (16.01, 0),
    "Education": (10.90, 0),
    "Gold": (12.15, 1),
    "Home": (9.19, 1),
    "Personal": (17.48, 0),
}

BASE_PROFILE_DEFAULTS = {
    "dependents": 1,
    "years_at_residence": 9,
    "age": 38,
    "num_open_accounts": 3,
    "num_credit_inquiries_6m": 1,
    "num_late_payments_90d": 0,
    "num_defaults_prior": 0,
    "bankruptcies": 0,
    "oldest_account_age_months": 191,
    "customer_tenure_years": 3.85,
    "employment_type": "Salaried",
    "education": "Graduate",
    "residence_type": "Owned",
    "txn_count": 8.0,
    "txn_total_inflow": 38514.03,
    "txn_total_outflow": 40161.99,
    "txn_emi_outflow": 3207.75,
    "txn_salary_credits": 1.0,
    "txn_avg_balance": 63925.06,
    "txn_min_balance": 16023.62,
    "txn_balance_std": 32721.51,
    "txn_cash_withdrawal": 0.0,
    "txn_net_cashflow": 613.19,
    "txn_inflow_outflow_ratio": 1.016,
    "txn_emi_share_outflow": 0.102,
}

BAND_RECOMMENDATIONS = {
    "Low Risk": "Low risk - eligible for standard/fast-track underwriting review after KYC and income verification. (Decision support only; never auto-reject.)",
    "Medium Risk": "Medium risk - assign to standard manual underwriting; verify income stability and existing obligations. (Decision support only; never auto-reject.)",
    "High Risk": "High risk - refer to senior underwriter; consider lower amount, collateral, or co-applicant before decision. (Decision support only; never auto-reject.)",
}


@lru_cache(maxsize=1)
def load_scoring_bundle():
    """Load persisted default_model.pkl once per process."""
    return joblib.load(C.MODEL_DIR / "default_model.pkl")


def score_new_applicant(applicant: dict) -> dict:
    """Compute derived features for a single new applicant and return score, band, top drivers & guidance."""
    bundle = load_scoring_bundle()
    feats = bundle["features"]
    bands = tuple(bundle["bands"])

    loan_type = applicant.get("loan_type", "Personal")
    default_rate, default_collat = LOAN_TYPE_DEFAULTS.get(loan_type, (12.74, 0))
    annual_income = float(applicant["annual_income"])
    monthly_income = float(applicant.get("applicant_monthly_income", annual_income / 12.0))
    requested_amount = float(applicant["requested_amount"])
    term_months = int(applicant["loan_term_months"])
    interest_rate = float(applicant.get("interest_rate", default_rate))
    existing_emi = float(applicant.get("existing_emi", 0.0))
    credit_score = int(applicant["credit_score"])
    utilization = float(applicant["credit_utilization_ratio"])
    late_30d = int(applicant.get("num_late_payments_30d", 0))
    late_90d = int(applicant.get("num_late_payments_90d", BASE_PROFILE_DEFAULTS["num_late_payments_90d"]))
    prior_defaults = int(applicant.get("num_defaults_prior", BASE_PROFILE_DEFAULTS["num_defaults_prior"]))
    bankruptcies = int(applicant.get("bankruptcies", BASE_PROFILE_DEFAULTS["bankruptcies"]))
    oldest_acct = int(applicant.get("oldest_account_age_months", BASE_PROFILE_DEFAULTS["oldest_account_age_months"]))
    emp_type = applicant.get("employment_type", BASE_PROFILE_DEFAULTS["employment_type"])

    new_emi = float(estimated_new_emi(requested_amount, interest_rate, term_months))
    dti = float(applicant.get("debt_to_income_ratio", (existing_emi + new_emi) / max(monthly_income, 1.0)))
    total_credit_limit = float(applicant.get("total_credit_limit", max(annual_income * 0.5, 100000.0)))
    total_outstanding = float(applicant.get("total_outstanding_debt", total_credit_limit * utilization))
    inc_stab = {"Salaried": 3, "Business Owner": 2, "Self-Employed": 2, "Retired": 1, "Unemployed": 0}.get(emp_type, 1)

    row = {
        **BASE_PROFILE_DEFAULTS,
        **applicant,
        "loan_type": loan_type,
        "requested_amount": requested_amount,
        "loan_term_months": term_months,
        "interest_rate": interest_rate,
        "annual_income": annual_income,
        "applicant_monthly_income": monthly_income,
        "existing_emi": existing_emi,
        "debt_to_income_ratio": dti,
        "collateral_flag": int(applicant.get("collateral_flag", default_collat)),
        "credit_score": credit_score,
        "credit_utilization_ratio": utilization,
        "num_late_payments_30d": late_30d,
        "num_late_payments_90d": late_90d,
        "num_defaults_prior": prior_defaults,
        "bankruptcies": bankruptcies,
        "total_credit_limit": total_credit_limit,
        "total_outstanding_debt": total_outstanding,
        "oldest_account_age_months": oldest_acct,
        "loan_to_income": requested_amount / max(annual_income, 1.0),
        "emi_to_income": new_emi / max(monthly_income, 1.0),
        "total_obligation_ratio": (existing_emi + new_emi) / max(monthly_income, 1.0),
        "debt_to_limit": total_outstanding / max(total_credit_limit, 1.0),
        "debt_to_annual_income": total_outstanding / max(annual_income, 1.0),
        "repayment_history_score": late_30d + 3 * late_90d,
        "has_prior_default": int(prior_defaults > 0),
        "has_bankruptcy": int(bankruptcies > 0),
        "high_utilization_flag": int(utilization > 0.8),
        "thin_credit_file_flag": int(oldest_acct < 36),
        "income_stability": inc_stab,
        "credit_score_x_dti": (900 - credit_score) / 600.0 * dti,
    }
    X = pd.DataFrame([{col: row[col] for col in feats}])
    p_raw = float(bundle["model"].predict_proba(X)[:, 1][0])
    p_cal = float(bundle["calibrator"].predict([p_raw])[0])
    score = int(np.clip(np.round(100 * p_cal), 0, 100))
    band = str(categorize(np.array([score]), bands)[0])
    raw_drivers = reason_codes(bundle["lr_explainer"], X, top_k=3)[0]
    drivers = [d.strip() for d in raw_drivers.split(";") if d.strip()]
    return {
        "score": score,
        "band": band,
        "p_default": round(p_cal, 4),
        "drivers": drivers,
        "recommendation": BAND_RECOMMENDATIONS[band],
        "computed_features": {
            "estimated_new_emi": round(new_emi, 2),
            "debt_to_income_ratio": round(dti, 3),
            "loan_to_income": round(row["loan_to_income"], 3),
            "interest_rate_used": round(interest_rate, 2),
        },
    }


if __name__ == "__main__":
    score_everything()
