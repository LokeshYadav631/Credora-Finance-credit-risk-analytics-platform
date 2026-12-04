# Power BI Dashboard Guide - Credora Credit Risk

**Files**
* `powerbi/Credora_Risk_Dashboard.pbix`: open with Power BI Desktop.
* `powerbi/Credora_Risk_Dashboard.pbip` (+ `.Report/` and `.SemanticModel/` folders): the same report as a source-controlled Power BI Project. It holds a TMDL semantic model and PBIR report JSON, so every change shows up as a readable diff on GitHub.
* `tools/build_powerbi.py`: regenerates the whole `.pbip` (model, measures, pages and visuals) from code.
* `outputs/figures/powerbi/*.png` and `Credora_PowerBI_Dashboard.pdf`: page screenshots and a PDF for the README and portfolio. Power BI web links need a work account, so the images are what recruiters will see.

## 1. Refresh workflow
1. `python run_pipeline.py`. The final step (`src/powerbi_export.py`) writes the star schema to `outputs/powerbi/`.
2. Open `powerbi/Credora_Risk_Dashboard.pbip` (or the `.pbix`) and click **Home > Refresh**.
3. If the project lives somewhere other than `C:\Users\lokes\Desktop\credora-platform`, go to **Transform data > Edit parameters > DataFolder** and point it at `<project>\outputs\powerbi\` (keep the trailing backslash). You can also run `python tools/build_powerbi.py --data-folder "<project>\outputs\powerbi\\"`.

## 2. Data model (star schema)

```
                 dim_date (date)            dim_risk_band (risk_category)
                        \                    /
                         \ 1:*         1:*  /
                        fact_applications (7,500 rows, one per application)
                                  | *:1
                           dim_customer (5,000 rows, one per customer)
                                  | 1:*
                           customer_drivers (15,000 rows: customer x top-3 reason codes)

Stand-alone tables: model_comparison, fairness_audit, profit_sensitivity, psi_monitoring, feature_importance
```

| Table | Grain | Key columns |
|---|---|---|
| `fact_applications` | application | application_id, customer_id, application_date, loan_type, approval_status, disbursed_flag, loan_default, p_default, risk_score, risk_category, credit_band, income_band, score_bucket, amounts |
| `dim_customer` | customer | customer_id, latest risk_score / band / PD, top_risk_drivers, state, employment, credit profile, age_band (no age, name, e-mail, phone or DOB) |
| `customer_drivers` | customer x driver | customer_id, driver_rank, driver_label |
| `dim_date` | day | date, year, quarter, month_label (sorted by year_month) |
| `dim_risk_band` | band | risk_category, band_order, score_range, band_color, underwriting_action |

Sort-by columns keep bands, credit bands, income bands and months in business order rather than alphabetical order. Implicit measures are disabled, so every number comes from a named DAX measure.

## 3. DAX measures

| Measure | Table | DAX |
|---|---|---|
| `Total Applications` | fact_applications | `COUNTROWS(fact_applications)` |
| `Approved Applications` | fact_applications | `CALCULATE(COUNTROWS(fact_applications), fact_applications[approval_status] = "Approved")` |
| `Approval Rate` | fact_applications | `DIVIDE(CALCULATE(COUNTROWS(fact_applications), fact_applications[approval_status] = "Approved"), CALCULATE(COUNTROWS(fact_applications), fact_applications[approval_status] <> "Under Review"))` |
| `Disbursed Loans` | fact_applications | `SUM(fact_applications[disbursed_flag])` |
| `Disbursed Amount (Rs Cr)` | fact_applications | `DIVIDE(SUM(fact_applications[disbursed_amount]), 10000000)` |
| `Default Rate` | fact_applications | `DIVIDE(SUM(fact_applications[loan_default]), COUNTROWS(FILTER(fact_applications, NOT ISBLANK(fact_applications[loan_default]))))` |
| `Defaults` | fact_applications | `SUM(fact_applications[loan_default])` |
| `Defaulted Amount (Rs Cr)` | fact_applications | `DIVIDE(SUM(fact_applications[defaulted_amount]), 10000000)` |
| `Avg Risk Score` | fact_applications | `AVERAGE(fact_applications[risk_score])` |
| `High Risk Applications` | fact_applications | `CALCULATE(COUNTROWS(fact_applications), fact_applications[risk_category] = "High Risk")` |
| `High Risk App Share` | fact_applications | `DIVIDE([High Risk Applications], [Total Applications])` |
| `Expected Loss Proxy (Rs Cr)` | fact_applications | `DIVIDE(SUM(fact_applications[expected_loss_proxy]), 10000000)` (PD x disbursed x **assumed** 60% LGD) |
| `Portfolio Default Rate` | fact_applications | `CALCULATE([Default Rate], REMOVEFILTERS(fact_applications), REMOVEFILTERS(dim_date), REMOVEFILTERS(dim_risk_band), REMOVEFILTERS(dim_customer))` |
| `Default Rate Lift` | fact_applications | `DIVIDE([Default Rate], [Portfolio Default Rate])` |
| `Avg Loan Amount (Rs L)` | fact_applications | `DIVIDE(AVERAGE(fact_applications[requested_amount]), 100000)` |
| `Customers` | dim_customer | `COUNTROWS(dim_customer)` |
| `High Risk Customers` | dim_customer | `CALCULATE(COUNTROWS(dim_customer), dim_customer[risk_category] = "High Risk")` |
| `High Risk Share` | dim_customer | `DIVIDE([High Risk Customers], [Customers])` |
| `Avg Customer Score` | dim_customer | `AVERAGE(dim_customer[risk_score])` |
| `Selected Customer` / `Score` / `PD` / `Band` / `Action` | dim_customer | `IF(HASONEVALUE(dim_customer[customer_id]), VALUES(...), ...)` for drill-through cards |
| `AUC Drop` | feature_importance | `SUM(feature_importance[perm_importance_auc_drop])` |

`Default Rate` divides only by rows where `loan_default` is not blank. Rejected and pending applications have no outcome, so they must not dilute the rate (this is the same selection-bias point made in the model card).

## 4. Pages
| # | Page | What it answers | Visuals |
|---|---|---|---|
| 1 | Executive Overview | How big is the book, how risky is it, and is it changing? | 6 KPI cards; approval and default rate by month; default rate by loan type; applications by risk band (donut); default rate by credit band; decision status; slicers for loan type and year |
| 2 | Risk Analysis | Does the score separate risk, and where does it sit? | Score distribution coloured by band; band performance table (default rate, lift); average score by month; risk band mix by state; default rate by income and employment; slicers for loan type, month, credit band and risk band |
| 3 | High-Risk Watchlist | Who should underwriters and collections look at first? | 4 KPI cards; High-band customers ranked by score with PD, DTI, utilisation and recommended action; high-risk count by state; slicers for state and employment |
| 4 | Customer Drivers (drill-through) | Why did this customer score that way? | Customer, score, PD, band and action cards; top-3 reason codes; credit profile; application history |
| 5 | Model & Governance | Can we trust the model and is it fair? | Model comparison (CV, test, out-of-time AUC); permutation importance; fairness audit by gender and age band; profit-cut-off sensitivity (assumed economics); PSI monitoring design |

**Drill-through:** on page 3, right-click any customer row and choose **Drill through > 4. Customer Drivers**.

**Colours:** Low = green `#2E9E5B`, Medium = amber `#F2A93B`, High = red `#D64545`, neutral = navy `#1F4E79`. These are used the same way on every page and match the Streamlit app.

## 5. Talking points for the demo
* About 1 in 4 disbursed loans defaulted (23.4%), but they hold 29.7% of the disbursed value, because larger Home and Business loans default more often.
* The High band is 24% of loans but holds 48% of defaults (47.0% default rate, 2.0x the portfolio rate). The Low band defaults at 11.3%.
* Default rate climbs steadily as the bureau band worsens (9.4% for Excellent to 39.9% for Poor) and as income falls (43.9% below Rs 3L to 8.1% above Rs 15L).
* 103 of the 173 applications still Under Review score High Risk (Rs 33 Cr requested), so the dashboard supports triage today.
