"""Builds the four notebooks in notebooks/ (valid nbformat-4 JSON, no extra dependency) and, with --check,
executes every code cell in order to prove they run end-to-end."""
import json, sys, textwrap
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
HEAD = "import sys, warnings; from pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT)); warnings.filterwarnings('ignore')\n%matplotlib inline" 

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(t).strip().splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": textwrap.dedent(t).strip().splitlines(True)}

NOTEBOOKS = {
"01_eda.ipynb": [
md("# 01 - Data Collection, Integration & EDA\n**Steps 1-3.** Load the four CSVs into a relational database, validate integrity, run the ten analytical SQL queries and explore the data in Python."),
code(HEAD + "\nimport pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns\nfrom IPython.display import Image, display\nfrom src import config as C, data_load, eda\npd.set_option('display.width', 200)"),
md("## 1. Collect: raw datasets"),
code("raw = data_load.read_csvs()\nfor name, df in raw.items():\n    print(f'{name:18s} rows={len(df):6d} cols={df.shape[1]:2d} duplicate rows={df.duplicated().sum()}')\nraw['loan_applications'].head()"),
md("## 2. Integrate: relational database with enforced keys\nSQLite is used so the project runs anywhere; the identical PostgreSQL DDL is in `sql/credit_risk_platform_postgres.sql`."),
code("con = data_load.build_database()\nreport = data_load.validate(con)\nreport"),
md("Zero orphan keys, zero duplicate IDs. The only NULLs are *expected*: `loan_default` is NULL for the 4,097 non-disbursed applications (no outcome yet) and `decision_date` is NULL for the 173 'Under Review' applications."),
md("## 3. SQL analysis (the ten PRD queries)"),
code("sql = data_load.run_analysis_queries(con)\nfor k in ['Q1_credit_score_analysis', 'Q5_default_rate_by_loan_type', 'Q10_top_default_predictors']:\n    print(k); display(sql[k])"),
code("sql['Q2_loan_approval_trends'].plot(x='month', y='approval_rate_pct', figsize=(10, 3), marker='o', title='Monthly approval rate (%)', legend=False)\nplt.xticks(rotation=90); plt.show()\nsql['Q3_customer_segmentation']"),
md("## 4. EDA in Python - demographics, income, credit history, repayment, loans, defaults"),
code("notes = eda.run_eda(verbose=False)\nnotes"),
code("for f in ['01_demographics', '02_income_employment_default', '03_credit_history', '04_repayment_behaviour']:\n    display(Image(str(C.FIG_DIR / f'{f}.png')))"),
code("for f in ['05_loan_distribution_default', '06_monthly_trends', '07_transaction_behaviour', '08_geography', '09_correlation_with_default']:\n    display(Image(str(C.FIG_DIR / f'{f}.png')))"),
md("### Findings\n* **Portfolio default rate is 23.4%** (3,403 disbursed loans).  The ordering of risk is intuitive and strong: default climbs from ~11% (bureau score 750+) to 50% (score <= 500); from 9.5% (DTI <= 0.25) to 51% (DTI > 2).\n* **Income:** applicants earning < ₹3L default at ~44% versus ~8% above ₹15L.\n* **Employment:** unemployed borrowers default at ~46% vs ~21% for salaried (but only 24 such loans - policy already rejects most).\n* **Loan type:** Home (31.6%) and Business (29.7%) are riskiest; Personal (20.3%) and Auto (21.3%) the safest.\n* **Time:** monthly default rate is flat (~23%) - there is no deterioration trend in the data.\n* **Strongest single correlations with default:** debt-to-income (+0.29), a credit-score x DTI stress term (+0.31), bureau score (-0.22)."),
],
"02_feature_engineering.ipynb": [
md("# 02 - Feature Engineering & Preprocessing\n**Steps 2 and 4.** One row per loan application; transactions are aggregated to one row per customer *before* joining (avoids duplication/leakage)."),
code(HEAD + "\nimport pandas as pd, numpy as np\nfrom IPython.display import display\nfrom src import config as C\nfrom src.features import *\npd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)"),
code("from src.data_load import read_csvs\nraw = read_csvs(); txn_feat = aggregate_transactions(raw['transactions'])\nprint(txn_feat.shape, '-> one row per customer:', txn_feat.customer_id.is_unique)\ntxn_feat.head()"),
code("master = build_master(raw)\nprint('master table:', master.shape, '| rows == applications:', len(master) == len(raw['loan_applications']))\nengineered = ['loan_to_income', 'emi_to_income', 'total_obligation_ratio', 'debt_to_limit', 'debt_to_annual_income', 'repayment_history_score',\n              'has_prior_default', 'has_bankruptcy', 'high_utilization_flag', 'thin_credit_file_flag', 'income_stability', 'customer_tenure_years',\n              'credit_score_x_dti', 'txn_net_cashflow', 'txn_inflow_outflow_ratio', 'txn_emi_share_outflow']\nmaster[engineered].describe().T.round(3)"),
md("### Engineered features\n| Feature | Definition | Why |\n|---|---|---|\n| `debt_to_income_ratio` | (existing + new EMI) / monthly income - *provided* | affordability |\n| `emi_to_income` | amortised EMI of requested loan / monthly income | burden of this loan alone |\n| `loan_to_income` | requested amount / annual income | loan size vs earning power |\n| `debt_to_limit` | outstanding debt / total credit limit | leverage |\n| `repayment_history_score` | late_30d + 3 x late_90d | severity-weighted payment behaviour |\n| `has_prior_default`, `has_bankruptcy`, `high_utilization_flag`, `thin_credit_file_flag` | binary risk flags | interpretable red flags |\n| `credit_score_x_dti` | (900 - score)/600 x DTI | joint stress: weak bureau score *and* high leverage |\n| `txn_*` | 6-month inflow, outflow, net cash-flow, EMI share, avg/min balance, salary credits | behavioural signal |"),
code("# Missing values, duplicates, encoding\nprint('duplicate application_ids:', master.application_id.duplicated().sum())\nmiss = master.isna().sum(); print(miss[miss > 0])\nnums, cats = model_columns(master)\nprint(f'\\n{len(nums)} numeric + {len(cats)} categorical model inputs')\nprint('categorical (one-hot encoded):', cats)\nprint('excluded as leakage:', LEAKAGE_COLS); print('excluded as PII / free text:', PII_COLS)"),
md("**Preprocessing rules** (implemented in `src/train.py` as a `ColumnTransformer`, so the identical transform is applied at scoring time):\n* numeric: median imputation (only 5 customers have no outflows -> NaN ratios), standard scaling for Logistic Regression only\n* categorical: 'Unknown' for missing, one-hot encoding (`loan_type`, `employment_type`, `education`, `residence_type`)\n* **Leakage control:** `approval_status`, `approved_amount`, `decision_date`, `disbursed_flag` are only known *after* underwriting and are never inputs\n* **Fair-lending hygiene:** gender, marital status and KYC status are *not* inputs (gender is only used in the bias audit)\n* **Target:** `loan_default`; only disbursed loans (3,403) have an observed outcome"),
code("d = disbursed_only(master)\nprint('modelling rows:', len(d), '| default rate:', round(d.loan_default.mean(), 4))\nprint('customers:', d.customer_id.nunique(), '| max loans per customer:', d.customer_id.value_counts().max())\nd[nums].corrwith(d.loan_default).sort_values(ascending=False).head(10).round(3)"),
md("Note: 3,403 loans belong to only **2,309 customers** (up to 6 loans each, sharing the same bureau and transaction features). A plain random split would put the same customer in train *and* test and flatter the scores, so `src/train.py` splits **by customer**."),
],
"03_modeling.ipynb": [
md("# 03 - Model Development & Evaluation\n**Steps 5 and 7.** Logistic Regression, Decision Tree, Random Forest and XGBoost on disbursed loans, 80/20 stratified customer-grouped split, 5-fold grouped CV for tuning, test set used once."),
code(HEAD + "\nimport pandas as pd, numpy as np, json\nfrom IPython.display import Image, display\nfrom src import config as C, train, evaluate\npd.set_option('display.width', 220)"),
code("out = train.run_training()        # ~3 min; tunes with RandomizedSearchCV and saves models/all_models.pkl\nres = out['res']\nres[['cv_roc_auc', 'test_roc_auc', 'test_pr_auc', 'accuracy@tuned', 'precision@tuned', 'recall@tuned', 'f1@tuned', 'champion']].round(3)"),
md("Threshold is chosen on **out-of-fold training predictions** to reach recall >= 0.70, then applied once to the test set (no test peeking)."),
code("summary, sweep, imp = evaluate.evaluate(verbose=False)\nprint(json.dumps(summary, indent=1))"),
code("for f in ['11_roc_pr_curves', '12_model_comparison', '13_confusion_matrices']:\n    display(Image(str(C.FIG_DIR / f'{f}.png')))"),
code("display(Image(str(C.FIG_DIR / '14_feature_importance.png'))); display(Image(str(C.FIG_DIR / '16_calibration.png')))\nsweep"),
md("### Reading the results honestly\n* All four models land within ~0.02 ROC-AUC of each other (CV 0.72-0.74): the data does not reward model complexity. **Logistic Regression is the champion** on CV ROC-AUC and is also the most explainable.\n* **The PRD target of ROC-AUC >= 0.80 is not reached** (test 0.72, bootstrap 95% CI 0.68-0.77). A probe with just *two* features (DTI + bureau score) already reaches CV AUC ~0.73 - the remaining 45 features add almost nothing, so the ceiling is in the data, not the algorithm.\n* **Recall >= 0.70:** the OOF-tuned threshold gave 0.65 recall on the test set (160 defaulters -> +-4 pts sampling noise); the threshold table shows the trade-off (recall 0.73 at threshold 0.45 flags 47% of loans, precision 0.36).\n* Top drivers: debt-to-income, the credit-score x DTI term, bureau score, 30-day late payments, income."),
],
"04_risk_scoring.ipynb": [
md("# 04 - Risk Scoring, Dashboard Data & Business Insights\n**Steps 6, 8, 9.** Probability -> 0-100 score -> Low/Medium/High; scored tables for the dashboard; recommendations."),
code(HEAD + "\nimport pandas as pd, numpy as np, json, matplotlib.pyplot as plt\nfrom IPython.display import Image, display\nfrom src import config as C, risk_score, insights\npd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)"),
code("r = risk_score.score_everything(save=True, verbose=True)\nsc = r['scored_customers']; sc.head(8)[['customer_id', 'p_default', 'risk_score', 'risk_category', 'top_risk_drivers']]"),
md("**Score** = `round(100 x calibrated P(default))`. Raw class-weighted probabilities are inflated, so a Platt calibration is fitted on out-of-fold predictions; a score of 30 then means ~30% chance of default. **Bands** use a transparent rule: Low = default rate <= 0.5 x portfolio rate; High = >= 2 x portfolio rate. The PRD's illustrative 33/66 cut-offs would leave almost nobody in 'High' because probabilities rarely exceed 0.66 in a book with a 23% base rate."),
code("oof = pd.DataFrame({'score': r['oof_score'], 'default': r['d'].loan_default.values})\nprint(oof.assign(band=pd.cut(oof.score, [-1, 10, 20, 30, 40, 50, 100])).groupby('band', observed=True).default.agg(['size', 'mean']).round(3))\nr['bands']"),
code("ins = insights.run_insights(verbose=False)\nfor f in ['insight_score_band_performance', 'insight_policy_simulation', 'insight_segment_loan_type', 'insight_fairness_audit']:\n    print(f); display(pd.read_csv(C.REPORT_DIR / f'{f}.csv'))"),
code("display(Image(str(C.FIG_DIR / 'dashboard_static.png'))) if (C.FIG_DIR / 'dashboard_static.png').exists() else print('run run_pipeline.py to render the dashboard preview')"),
md("**Launch the interactive dashboard:** `streamlit run dashboard/app.py`  (Power BI users: import the CSVs in `outputs/dashboard_data/`)."),
],
}

def build():
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        (NB / name).write_text(json.dumps(nb, indent=1))
    print("built", list(NOTEBOOKS))

def check(only=None):
    import os, matplotlib; matplotlib.use("Agg")
    os.chdir(NB)
    for name, cells in NOTEBOOKS.items():
        if only and only not in name: continue
        ns = {"display": print, "Image": lambda *a, **k: None}
        for i, c in enumerate(cells):
            if c["cell_type"] != "code": continue
            src = "".join(c["source"]).replace("%matplotlib inline", "")
            src = src.replace("from IPython.display import Image, display", "").replace("from IPython.display import display", "")
            try: exec(compile(src, f"{name}[cell {i}]", "exec"), ns)
            except Exception as e: print(f"FAIL {name} cell {i}: {type(e).__name__}: {e}"); raise
        print("OK", name)

if __name__ == "__main__":
    build()
    if "--check" in sys.argv: check(next((a.split("=")[1] for a in sys.argv if a.startswith("--only=")), None))
