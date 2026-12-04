# Interview Prep - Credora Credit Risk Platform

Short, honest answers to the questions this project invites. Each answer has the claim, the evidence, and the trade-off.

## 1. "Why a customer-grouped split instead of a random split?"
One customer can hold several loans, and every loan from that customer shares the same bureau and transaction features. With a random split, the model sees a customer's profile in training and the same profile again in the test set, which inflates AUC. `StratifiedGroupKFold` keeps every customer entirely in train or entirely in test, and a test (`test_grouped_split_has_no_customer_leakage`) enforces it.

## 2. "Why also a time-based (out-of-time) validation?"
In production the model scores future applicants. Training on Jul 2022 - Dec 2023 and testing on Jan - Jun 2024 copies that set-up. AUC holds up (champion 0.723 out-of-time vs 0.723 grouped), so the model is not just memorising one period. Lenders trust out-of-time results more than random splits.

## 3. "How did you control leakage?"
* Post-decision fields (`approval_status`, `approved_amount`, `decision_date`, `disbursed_flag`) are never inputs, because they are only known after the decision.
* Transactions are aggregated to one row per customer **before** the join, so the 7,500-row application table is never duplicated (asserted in code and tested).
* Thresholds and band cut-offs are chosen on **out-of-fold training** predictions, never on the test set.
* Known caveat: the bureau and transaction snapshots are dated 2024, which is after many applications. In production, only point-in-time data may be used.

## 4. "What is calibration and why did you need it?"
A classifier ranks applicants well (AUC) but its raw probabilities can be over- or under-confident, especially with class weighting. Platt scaling, fitted on out-of-fold predictions, maps scores to probabilities that match observed default rates (`16_calibration.png`). That is what makes `risk_score = 100 x PD` meaningful: a score of 30 means roughly a 30% chance of default.

## 5. "Why are the bands rule-based (0-20 / 21-30 / 31-100) instead of 33/66?"
The portfolio default rate is 23%, so calibrated PDs rarely exceed 0.66. The PRD's 33/66 split would leave the High band almost empty. The bands follow a transparent rule: Low is the widest range whose default rate is at most half the base rate, and High is the range with at least twice the base rate and at least 8% of loans. The cut-offs are rounded to multiples of 5 so a credit committee can read and challenge them. The result is Low 11.3%, Medium 27.2% and High 47.0% default, which is monotone and well separated.

## 6. "Why is AUC 0.72 and not 0.80?"
Debt-to-income plus credit score alone give about 0.73 CV AUC. Four very different model families (linear, a single tree, bagging and boosting) all land at 0.72-0.74 on two different splits. When different methods agree like that, the limit is the signal in the data, not the tuning. I did not tune against the test set to chase 0.80; that would only have produced a number that would not hold up in production.

## 7. "Why is the champion Logistic Regression and not XGBoost?"
Their CV AUCs are within 0.003 of each other, which is inside the noise of a test set with 160 defaulters. With equal performance, the simpler and more explainable model wins: coefficients give per-applicant reason codes, regulators understand it, and it is cheaper to monitor. XGBoost is still trained, tracked in MLflow, and reported.

## 8. "How do you choose the decision threshold?"
There are two lenses:
* **Recall target:** a threshold on out-of-fold training predictions that catches at least 70% of defaulters (precision is about 0.37 at that point).
* **Profit:** `expected profit = margin x good loans kept - LGD x defaults accepted`. The data has no margin or LGD, so I used stated assumptions (12% / 60%) and a 3x3 sensitivity grid. The optimal cut-off moves between 15 and 25. The deliverable is the curve; finance picks the point once it supplies real unit economics.

## 9. "What about fairness?"
Gender, marital status and KYC are not inputs. The audit reports approval, false-positive and false-negative rates by gender and age band. Gender shows no material gap. For age, an ablation showed it adds nothing (0.7373 vs 0.7372 AUC), so I removed it. The honest follow-up is that applicants aged 25 or under are still flagged more often, through correlated features such as income and credit-file length. Removing a protected attribute is not enough on its own; you have to monitor outcomes.

## 10. "What is selection bias / reject inference here?"
Outcomes exist only for loans that were approved and disbursed (3,403 of 7,500). The model never sees how rejected applicants would have behaved, so their scores are extrapolations. Standard remedies are parceling (assigning rejected applicants to score bands with inflated default rates) and fuzzy augmentation (adding them as weighted good and bad cases). These are listed as next steps.

## 11. "How would this run in production?"
* The FastAPI `POST /score` endpoint takes the applicant's JSON and returns the score, band, PD, top drivers and recommendation (Docker-ready).
* Scores are **decision support**: a High band means "refer to senior underwriter", never an auto-reject.
* Monitoring: PSI on inputs and score, monthly default rate by band, and the fairness gaps, with retraining triggered when PSI exceeds 0.25 or band separation degrades.

## 12. "What did you engineer, beyond the model?"
Load-time data validation, 11 pytest tests (row counts, leakage, PII, splits, score bounds, monotone bands, API, PSI, Power BI export), ruff and black, GitHub Actions CI, pinned dependencies, MLflow tracking, a one-command pipeline, Docker, and a Power BI project generated from code (`tools/build_powerbi.py`), so the dashboard is reproducible too.

## Numbers to remember
7,500 applications | 3,403 disbursed | 23.4% default | Rs 441 Cr disbursed, 29.7% of value defaulted | champion LR CV 0.739, test 0.723, OOT 0.723 | bands 11.3% / 27.2% / 47.0% | High band = 24% of loans, 48% of defaults | PSI < 0.011.
