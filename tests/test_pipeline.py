"""Automated tests for Credora data integrity, leakage prevention, scoring invariants, and API."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config as C
from src.api import app
from src.data_load import read_csvs, validate_raw_data
from src.features import LEAKAGE_COLS, PII_COLS, build_master, disbursed_only, model_columns
from src.monitoring import compute_psi, run_monitoring_demo
from src.risk_score import categorize, score_new_applicant
from src.train import grouped_split, temporal_split


def test_join_row_counts():
    raw = read_csvs()
    master = build_master(raw)
    assert len(raw["loan_applications"]) == 7500
    assert len(master) == 7500
    assert master["application_id"].is_unique


def test_no_leakage_or_pii_in_model_inputs():
    master = build_master()
    nums, cats = model_columns(master)
    used = set(nums + cats)
    forbidden = set(LEAKAGE_COLS + PII_COLS + ["gender", "marital_status", "kyc_status", "loan_default"])
    assert used.isdisjoint(forbidden), f"Forbidden columns leaked into model inputs: {used & forbidden}"


def test_grouped_split_has_no_customer_leakage():
    d = disbursed_only(build_master())
    tr, te = grouped_split(d)
    train_custs = set(d.iloc[tr]["customer_id"])
    test_custs = set(d.iloc[te]["customer_id"])
    assert train_custs.isdisjoint(test_custs)


def test_temporal_split_ordering():
    d = disbursed_only(build_master())
    tr, te = temporal_split(d, cutoff_month="2024-01")
    assert len(tr) > 0 and len(te) > 0
    assert (d.iloc[tr]["application_month"] < "2024-01").all()
    assert (d.iloc[te]["application_month"] >= "2024-01").all()


def test_scores_bounds_and_monotone_bands():
    sa = pd.read_csv(C.DASH_DIR / "scored_applications.csv")
    sc = pd.read_csv(C.DASH_DIR / "scored_customers.csv")
    assert len(sa) == 7500
    assert len(sc) == 5000 and sc["customer_id"].is_unique

    for df in (sa, sc):
        assert df["risk_score"].between(0, 100).all()

    rank = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}
    ordered = sa.sort_values("risk_score")
    band_ranks = ordered["risk_category"].map(rank)
    assert band_ranks.is_monotonic_increasing


def test_categorize_monotone_across_full_range():
    scores = pd.Series(range(0, 101)).to_numpy()
    cats = categorize(scores, (20, 30))
    rank = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}
    assert pd.Series(cats).map(rank).is_monotonic_increasing


def test_data_validation_rejects_bad_inputs():
    raw = read_csvs()
    bad_score = {k: v.copy() for k, v in raw.items()}
    bad_score["credit_history"].loc[0, "credit_score"] = 950
    with pytest.raises(ValueError, match="credit_score"):
        validate_raw_data(bad_score)

    bad_util = {k: v.copy() for k, v in raw.items()}
    bad_util["credit_history"].loc[0, "credit_utilization_ratio"] = 1.5
    with pytest.raises(ValueError, match="credit_utilization_ratio"):
        validate_raw_data(bad_util)

    bad_dup = {k: v.copy() for k, v in raw.items()}
    bad_dup["customers"].loc[1, "customer_id"] = bad_dup["customers"].loc[0, "customer_id"]
    with pytest.raises(ValueError, match="unique"):
        validate_raw_data(bad_dup)


def test_score_new_applicant_and_api():
    low_risk_payload = {
        "annual_income": 1800000,
        "credit_score": 810,
        "credit_utilization_ratio": 0.12,
        "num_late_payments_30d": 0,
        "loan_type": "Personal",
        "requested_amount": 300000,
        "loan_term_months": 36,
        "existing_emi": 0,
    }
    high_risk_payload = {
        "annual_income": 240000,
        "credit_score": 480,
        "credit_utilization_ratio": 0.92,
        "num_late_payments_30d": 4,
        "loan_type": "Home",
        "requested_amount": 2500000,
        "loan_term_months": 60,
        "existing_emi": 15000,
    }
    r_low = score_new_applicant(low_risk_payload)
    r_high = score_new_applicant(high_risk_payload)
    assert 0 <= r_low["score"] <= 100
    assert 0 <= r_high["score"] <= 100
    assert r_high["score"] > r_low["score"]
    assert r_low["band"] in {"Low Risk", "Medium Risk", "High Risk"}

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    resp = client.post("/score", json=high_risk_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert set(["score", "band", "p_default", "drivers", "recommendation", "computed_features"]).issubset(body.keys())


def test_monitoring_psi_demo():
    psi_tbl = run_monitoring_demo(save=False)
    assert not psi_tbl.empty
    assert (psi_tbl["psi"] >= 0).all()
    assert compute_psi(pd.Series([1, 2, 3, 4, 5]), pd.Series([1, 2, 3, 4, 5])) < 0.01


def test_age_excluded_from_model_inputs_when_configured():
    master = build_master()
    nums, cats = model_columns(master)
    if C.EXCLUDE_AGE_FROM_MODEL:
        assert "age" not in nums + cats
    nums_with_age, _ = model_columns(master, exclude_age=False)
    assert "age" in nums_with_age


def test_powerbi_export_has_no_contact_pii_and_consistent_keys():
    from src.powerbi_export import export_powerbi

    t = export_powerbi(verbose=False)
    forbidden = {"first_name", "last_name", "email", "phone", "date_of_birth"}
    for name, df in t.items():
        assert forbidden.isdisjoint(df.columns), f"PII column in {name}"
    assert len(t["fact_applications"]) == 7500 and t["fact_applications"]["application_id"].is_unique
    assert len(t["dim_customer"]) == 5000 and t["dim_customer"]["customer_id"].is_unique
    assert set(t["fact_applications"]["customer_id"]).issubset(set(t["dim_customer"]["customer_id"]))
    assert set(t["customer_drivers"]["customer_id"]).issubset(set(t["dim_customer"]["customer_id"]))
