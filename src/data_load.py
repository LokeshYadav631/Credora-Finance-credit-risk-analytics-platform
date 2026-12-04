"""Step 1-2: Data collection & integration.
Loads the four CSVs into a relational database (SQLite by default; PostgreSQL if CREDORA_PG_URL is set),
validates keys/constraints, and runs the ten analytical SQL queries.

    python -m src.data_load
"""

import os
import re
import sqlite3

import pandas as pd

from src import config as C

TABLES = {  # load order matters: parent first
    "customers": "customers.csv",
    "credit_history": "credit_history.csv",
    "loan_applications": "loan_applications.csv",
    "transactions": "transactions.csv",
}


def validate_raw_data(raw: dict) -> dict:
    """Enforce load-time schema, range, uniqueness and FK integrity rules on raw CSVs."""
    cust, hist, loan, txn = (
        raw["customers"],
        raw["credit_history"],
        raw["loan_applications"],
        raw["transactions"],
    )
    checks = [
        (cust["customer_id"].is_unique, "customers.customer_id must be unique"),
        (hist["credit_id"].is_unique, "credit_history.credit_id must be unique"),
        (hist["customer_id"].is_unique, "credit_history.customer_id must be unique"),
        (loan["application_id"].is_unique, "loan_applications.application_id must be unique"),
        (txn["transaction_id"].is_unique, "transactions.transaction_id must be unique"),
        (hist["credit_score"].between(300, 900).all(), "credit_score must be in [300, 900]"),
        (hist["credit_utilization_ratio"].between(0, 1).all(), "credit_utilization_ratio must be in [0, 1]"),
        (cust["age"].between(18, 100).all(), "customers.age must be in [18, 100]"),
        ((cust["annual_income"] >= 0).all(), "customers.annual_income must be >= 0"),
        ((loan["requested_amount"] > 0).all(), "loan_applications.requested_amount must be > 0"),
        ((loan["loan_term_months"] > 0).all(), "loan_applications.loan_term_months must be > 0"),
        (loan["loan_default"].dropna().isin([0, 1]).all(), "loan_default must be 0 or 1"),
        (set(hist["customer_id"]).issubset(set(cust["customer_id"])), "orphan customer_id in credit_history"),
        (set(loan["customer_id"]).issubset(set(cust["customer_id"])), "orphan customer_id in loan_applications"),
        (set(txn["customer_id"]).issubset(set(cust["customer_id"])), "orphan customer_id in transactions"),
    ]
    failures = [msg for ok, msg in checks if not bool(ok)]
    if failures:
        raise ValueError("Data validation failed: " + "; ".join(failures))
    return raw


def read_csvs(validate_inputs: bool = True) -> dict:
    """Read raw CSVs into DataFrames (also used by notebooks) and validate core invariants."""
    raw = {t: pd.read_csv(C.DATA_DIR / f) for t, f in TABLES.items()}
    return validate_raw_data(raw) if validate_inputs else raw


def build_database(db_path=C.DB_PATH) -> sqlite3.Connection:
    """Create schema with enforced PK/FK/CHECK constraints and bulk-load all CSVs."""
    if os.path.exists(db_path):
        os.remove(db_path)
    con = sqlite3.connect(db_path)
    con.executescript((C.SQL_DIR / "schema_sqlite.sql").read_text())
    for table, df in read_csvs().items():
        df.to_sql(table, con, if_exists="append", index=False)  # constraints reject invalid rows
    con.commit()
    return con


def validate(con: sqlite3.Connection) -> pd.DataFrame:
    """Data-integrity report: row counts, orphan FKs, duplicate keys, NULL/constraint checks."""
    q = lambda s: con.execute(s).fetchone()[0]
    rows = []
    for t in TABLES:
        rows.append((f"rows in {t}", q(f"SELECT COUNT(*) FROM {t}")))
    for t in ("credit_history", "loan_applications", "transactions"):
        rows.append(
            (
                f"orphan customer_id in {t}",
                q(f"SELECT COUNT(*) FROM {t} WHERE customer_id NOT IN (SELECT customer_id FROM customers)"),
            )
        )
    rows.append(("PRAGMA foreign_key_check violations", len(con.execute("PRAGMA foreign_key_check").fetchall())))
    rows.append(
        (
            "customers without bureau record",
            q("SELECT COUNT(*) FROM customers WHERE customer_id NOT IN (SELECT customer_id FROM credit_history)"),
        )
    )
    rows.append(
        (
            "disbursed loans missing target",
            q("SELECT COUNT(*) FROM loan_applications WHERE disbursed_flag=1 AND loan_default IS NULL"),
        )
    )
    rows.append(
        (
            "non-disbursed loans with a target",
            q("SELECT COUNT(*) FROM loan_applications WHERE disbursed_flag=0 AND loan_default IS NOT NULL"),
        )
    )
    rows.append(
        (
            "decision_date NULL (Under Review, expected)",
            q("SELECT COUNT(*) FROM loan_applications WHERE decision_date IS NULL"),
        )
    )
    rows.append(("duplicate transaction_id", q("SELECT COUNT(*)-COUNT(DISTINCT transaction_id) FROM transactions")))
    return pd.DataFrame(rows, columns=["check", "value"])


def run_analysis_queries(con: sqlite3.Connection) -> dict:
    """Execute every '-- Qn: name' block in sql/analysis_sqlite.sql and save each result as CSV."""
    text = (C.SQL_DIR / "analysis_sqlite.sql").read_text()
    blocks = re.split(r"^-- (Q\d+: \w+)\s*$", text, flags=re.M)[1:]
    results = {}
    for header, body in zip(blocks[0::2], blocks[1::2]):
        qid, name = header.split(": ")
        df = pd.read_sql_query(body.strip().rstrip(";"), con)
        df.to_csv(C.SQL_OUT_DIR / f"{qid.lower()}_{name}.csv", index=False)
        results[f"{qid}_{name}"] = df
    return results


def get_connection(db_path=C.DB_PATH) -> sqlite3.Connection:
    return sqlite3.connect(db_path)


if __name__ == "__main__":
    con = build_database()
    report = validate(con)
    print(report.to_string(index=False))
    report.to_csv(C.REPORT_DIR / "data_integrity_report.csv", index=False)
    for name, df in run_analysis_queries(con).items():
        print(f"\n== {name} ({len(df)} rows)\n{df.head(8).to_string(index=False)}")
