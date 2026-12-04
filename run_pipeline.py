"""One command, raw CSV -> database -> features -> models -> risk scores -> dashboard data -> insights.

python run_pipeline.py              # full run (~3-4 min on a laptop)
python run_pipeline.py --skip-train # re-use models/all_models.pkl, only re-score / rebuild outputs
"""

import argparse
import time

import pandas as pd

from src import config as C
from src import data_load, eda, evaluate, insights, monitoring, powerbi_export, risk_score, train


def step(name):
    print(f"\n{'=' * 8} {name} {'=' * 8}")
    return time.time()


def main(skip_train=False):
    t = step("1-2  Load CSVs into relational DB + integrity checks + 10 SQL analyses")
    con = data_load.build_database()
    rep = data_load.validate(con)
    rep.to_csv(C.REPORT_DIR / "data_integrity_report.csv", index=False)
    print(rep.to_string(index=False))
    data_load.run_analysis_queries(con)
    con.close()
    print(f"done in {time.time() - t:.1f}s")

    t = step("3  Exploratory data analysis (figures -> outputs/figures)")
    eda.run_eda(verbose=False)
    print(f"done in {time.time() - t:.1f}s")

    if not skip_train:
        t = step("4-5,7  Feature engineering + model training / tuning / comparison")
        out = train.run_training()
        print(out["res"][["cv_roc_auc", "test_roc_auc", "recall@tuned", "precision@tuned", "f1@tuned"]].round(3))
        print("champion:", out["champion"], f"| done in {time.time() - t:.1f}s")

    t = step("6  Risk scoring: probability -> 0-100 score -> Low/Medium/High -> scored tables")
    risk_score.score_everything()
    print(f"done in {time.time() - t:.1f}s")

    t = step("7,9  Evaluation figures, explainability, business insights")
    evaluate.evaluate(verbose=False)
    insights.run_insights(verbose=False)
    apps = pd.read_csv(C.DASH_DIR / "scored_applications.csv")
    apps.groupby("application_month").agg(
        applications=("application_id", "size"),
        approved=("approval_status", lambda s: (s == "Approved").sum()),
        rejected=("approval_status", lambda s: (s == "Rejected").sum()),
        avg_risk_score=("risk_score", "mean"),
    ).round(1).to_csv(C.DASH_DIR / "monthly_summary.csv")
    import sys

    sys.path.insert(0, str(C.ROOT / "dashboard"))
    import charts

    cust = pd.read_csv(C.DASH_DIR / "scored_customers.csv")
    charts.static_dashboard(apps, cust, C.FIG_DIR / "dashboard_static.png")
    print(f"done in {time.time() - t:.1f}s")

    t = step("8  Monitoring design (PSI) + Power BI star-schema export")
    monitoring.run_monitoring_demo(save=True)
    powerbi_export.export_powerbi(verbose=True)
    print(f"done in {time.time() - t:.1f}s\n\nAll outputs in {C.OUT_DIR}\nDashboard:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    main(ap.parse_args().skip_train)
