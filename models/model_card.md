# Model Card - Credora Loan-Default Model

| | |
|---|---|
| **Task** | Binary classification: P(default) for a loan application, before disbursal |
| **Champion** | Logistic Regression (L2, C = 0.003, class_weight = balanced), standardised numeric inputs, one-hot categoricals |
| **Selected by** | Highest 5-fold customer-grouped CV ROC-AUC (0.739), tie-broken in favour of explainability |
| **Output** | Platt-calibrated probability -> `risk_score = round(100 x P)` -> Low (<= 20) / Medium (21-30) / High (> 30) |
| **Artefacts** | `models/default_model.pkl` (final model + calibrator + bands + feature list), `models/all_models.pkl` (all four candidates) |
| **Training data** | 3,403 disbursed loans (2,309 customers), Jul 2022 - Jun 2024; 23.4% defaulted |
| **Inputs** | 46 numeric + 4 categorical (see `documentation/data_dictionary.md`); no PII, no gender / marital status / KYC / age, no post-decision fields |

## Performance
### Customer-grouped split (held-out test set: 682 loans, 160 defaulters; zero shared customers)
| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.739** | **0.723** | 0.372 | 0.663 | 0.476 | 0.658 |
| Decision Tree | 0.722 | 0.713 | 0.337 | 0.700 | 0.455 | 0.607 |
| Random Forest | 0.736 | 0.719 | 0.373 | 0.663 | 0.478 | 0.660 |
| XGBoost (`XGBClassifier`) | 0.736 | 0.723 | 0.389 | 0.669 | 0.492 | 0.676 |

Precision / recall / F1 / accuracy use the decision threshold chosen on out-of-fold *training* predictions to target recall >= 0.70 (LR: 0.476). Test ROC-AUC 95% bootstrap CI for the champion: **0.68 - 0.77**.

### Time-based (out-of-time) validation (train Jul 2022–Dec 2023: 2,629 loans; test Jan–Jun 2024: 774 loans)
| Model | Train CV ROC-AUC | OOT Test ROC-AUC | OOT PR-AUC | Recall (tuned) | Precision (tuned) |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.723 | 0.412 | 0.680 | 0.375 |
| Decision Tree | 0.706 | 0.715 | 0.386 | 0.737 | 0.355 |
| Random Forest | 0.725 | 0.726 | 0.410 | 0.703 | 0.377 |
| XGBoost (`XGBClassifier`) | 0.723 | 0.731 | 0.417 | 0.714 | 0.371 |

**Score bands (out-of-fold, disbursed loans):** Low 11.3% default (53% of loans) | Medium 27.2% (23%) | High 47.0% (24%, 48% of all defaults).

## PRD success metrics - status
| Target | Result | Status |
|---|---|---|
| ROC-AUC >= 0.80 | 0.72 (CI 0.68-0.77) | **Not met** - see "Why" below |
| Recall on defaulters >= 0.70 | 0.66 at the pre-set threshold; 0.73 at threshold 0.45 (precision 0.36) | Partly - achievable by threshold choice, at a precision cost |
| 0 orphan FKs, constraints enforced | 0 orphans | Met |
| 10 SQL queries run | 10/10 | Met |
| 8 dashboard components | 8/8 Streamlit + 5-page Power BI report | Met |
| Feature importance + SHAP + model card | Delivered | Met |
| Reproducible end-to-end | `python run_pipeline.py` reproduces every number | Met |

**Why 0.80 is not reached:** debt-to-income + bureau score alone give CV ROC-AUC ~0.73; adding the other ~45 features, interactions, or non-linear models moves it by < 0.01. Four different algorithm families converge to the same 0.72-0.74 (both customer-grouped and out-of-time), which points to a signal ceiling in the data rather than a modelling gap. We did not tune against the test set to chase the target.

## Explainability
Top drivers (permutation importance on test, drop in ROC-AUC): `debt_to_income_ratio` (0.031), `credit_score_x_dti` (0.015), `credit_score` (0.012), `num_late_payments_30d` (0.007), `annual_income` (0.004), backed by `outputs/figures/15_shap_summary.png`. Each scored application also carries `top_risk_drivers` — the three largest positive contributions (coefficient x standardised value) from the linear scorecard.
Caution: some coefficients are counter-intuitive (longer term and higher interest rate show *lower* risk after controlling for DTI) — they are conditional associations in this dataset, not causal effects. Do not use them to argue that raising rates reduces default.

## Limitations, Reject Inference & Responsible Use
* **Decision support, not automation:** Credora risk scores, bands, and plain-language recommendations advise human underwriters and **never auto-reject** an applicant. Every decline or high-risk override requires underwriter review and documented rationale.
* **Selection bias & Reject inference:** Only the 3,403 approved-and-disbursed loans have observed `loan_default` labels; the 4,097 rejected or non-disbursed applications lack outcomes, so scores on rejected applicants are out-of-sample extrapolations. A future version should incorporate **reject inference** (such as parceling by risk band or fuzzy augmentation) or external bureau outcomes on declined applicants.
* **Age feature governance decision (implemented in v2):** actual default is nearly flat across age bands (`23.5%` for `<=25` vs `22.9%` for `56+`), yet `<=25` applicants had lower historical approval (`37.6%` vs `59.0%`). An ablation on identical CV folds showed `age` adds nothing (champion CV ROC-AUC `0.7373` with age vs `0.7372` without, `outputs/reports/age_ablation.csv`), so **`age` is now excluded from model inputs** (`config.EXCLUDE_AGE_FROM_MODEL = True`). Honest finding: the gap in High-Risk flags (`27.2%` for `<=25` vs `17.8%` for `56+`; FPR `18.3%` vs `9.9%`) **persists after removal**, because younger applicants have lower incomes, shorter credit files and shorter tenure. Removing a protected attribute is not enough on its own; next steps are monitoring this gap each release and reviewing whether thin-file and tenure features act as age proxies.
* **Small test set:** 160 defaulters in the customer-grouped test set (and 175 in the 6-month OOT set) -> metrics carry roughly +/-3-4 points of sampling noise; differences between the four models are inside that noise.
* **Snapshot timing:** every bureau record is dated 2024-06-30 and transactions cover Jan-Jun 2024, i.e. *after* most applications (Jul 2022 onward). In production only point-in-time data available at application time may be used.
* **Bias audit (descriptive):** gender is not a model input; actual default 22.6% (F) vs 24.0% (M), approval rate 45.9% vs 46.9%, FPR 16.5% vs 16.3%, FNR 51.3% vs 53.2%.
