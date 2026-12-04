"""Monitoring design demo: Population Stability Index (PSI) between training window and newest months.

Note: This is a simulated monitoring design using the dataset's newest 6 months (2024-01..2024-06)
against the oldest 18 months (2022-07..2023-12) — not live production telemetry.

    python -m src.monitoring
"""

import numpy as np
import pandas as pd

from src import config as C
from src.features import build_master

MONITORED_FEATURES = [
    "risk_score",
    "credit_score",
    "debt_to_income_ratio",
    "credit_utilization_ratio",
    "annual_income",
    "requested_amount",
    "loan_to_income",
    "num_late_payments_30d",
]


def compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index using baseline quantile edges."""
    exp = pd.Series(expected).dropna().astype(float)
    act = pd.Series(actual).dropna().astype(float)
    if exp.empty or act.empty or exp.nunique() < 2:
        return 0.0
    edges = np.unique(np.quantile(exp, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    exp_pct = np.histogram(exp, bins=edges)[0] / len(exp)
    act_pct = np.histogram(act, bins=edges)[0] / len(act)
    eps = 1e-6
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def psi_status(psi_val: float) -> str:
    if psi_val < 0.10:
        return "Stable (<0.10)"
    if psi_val < 0.25:
        return "Monitor (0.10-0.25)"
    return "Investigate (>=0.25)"


def run_monitoring_demo(cutoff_month: str = "2024-01", save: bool = True) -> pd.DataFrame:
    """Compare baseline months (< cutoff_month) vs recent months (>= cutoff_month)."""
    master = build_master()
    sa = pd.read_csv(C.DASH_DIR / "scored_applications.csv")[["application_id", "risk_score"]]
    df = master.merge(sa, on="application_id", how="left")
    base = df[df["application_month"] < cutoff_month]
    recent = df[df["application_month"] >= cutoff_month]

    rows = []
    for col in MONITORED_FEATURES:
        psi = compute_psi(base[col], recent[col])
        rows.append(
            {
                "feature": col,
                "baseline_n": int(base[col].notna().sum()),
                "recent_n": int(recent[col].notna().sum()),
                "baseline_mean": round(float(base[col].mean()), 3),
                "recent_mean": round(float(recent[col].mean()), 3),
                "psi": round(psi, 4),
                "status": psi_status(psi),
            }
        )
    res = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    if save:
        res.to_csv(C.REPORT_DIR / "monitoring_psi_demo.csv", index=False)
    return res


if __name__ == "__main__":
    print("Monitoring Design Demo (Simulated: 2022-07..2023-12 vs 2024-01..2024-06)")
    print(run_monitoring_demo().to_string(index=False))
