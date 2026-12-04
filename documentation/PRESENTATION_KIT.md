# Presentation Kit - Credora Credit Risk Platform

## 1. Resume bullets (pick 2-3)
* Built an end-to-end **credit-risk platform** on 7,500 loan applications: unified 4 sources in SQL, engineered 26 features, and compared LR, RF and **XGBoost** under customer-grouped and **out-of-time** validation (ROC-AUC 0.72-0.73).
* Converted calibrated default probabilities into a **0-100 risk score**. The High band covers 24% of loans but **48% of defaults** (2.0x portfolio default rate), and it powers a 5-page **Power BI** report with drill-through and a **Streamlit + FastAPI** scoring app.
* Added responsible-lending controls: SHAP reason codes, a fairness audit (age removed after an ablation showed no loss in AUC), a profit-based cut-off with sensitivity analysis, and PSI monitoring. Shipped with 11 pytest tests, GitHub Actions CI, Docker and MLflow.

## 2. GitHub settings (you push)
* **Description:** End-to-end credit risk analytics: SQL + ML (XGBoost) default prediction, 0-100 risk score, Power BI & Streamlit dashboards
* **Topics:** `credit-risk`, `machine-learning`, `xgboost`, `scikit-learn`, `shap`, `streamlit`, `fastapi`, `power-bi`, `sql`, `data-analytics`, `fintech`
* Pin the repo on your profile. After the first push, check that the CI badge in the README turns green.
* Suggested first commit message: `Credora credit risk platform: pipeline, models, scoring, Power BI + Streamlit dashboards`

## 3. Streamlit Community Cloud (you deploy)
1. Push the repo, then go to share.streamlit.io and choose **New app**.
2. Repository `LokeshYadav631/Credora-Finance-credit-risk-analytics-platform`, branch `main`, main file `dashboard/app.py`.
3. Advanced settings: Python 3.12 or 3.13. `requirements.txt` is read automatically.
4. Make sure `models/*.pkl` and `outputs/dashboard_data/*.csv` are committed. The app reads them; they are small and not git-ignored.
5. Put the public link at the top of the README and on your resume.

## 4. Demo video script (2.5-3 minutes)
| Time | Screen | Say |
|---|---|---|
| 0:00-0:20 | README top | "Credora Finance had customer, bureau, application and transaction data in silos. I built a platform that predicts loan default and gives every applicant a 0-100 risk score." |
| 0:20-0:45 | Architecture diagram | "Raw CSVs go into a validated SQL database, then 26 engineered features, then four models under customer-grouped and out-of-time validation, then a calibrated score, then the dashboards and an API." |
| 0:45-1:20 | Power BI page 1, then 2 | "Rs 441 crore disbursed, 23.4% default. The score separates risk clearly: Low defaults at 11%, High at 47%. The High band is a quarter of the book but half of all defaults." |
| 1:20-1:45 | Page 3, then right-click > Drill through > page 4 | "Underwriters get a ranked watchlist. Drilling into a customer shows the score, the probability, and the three reasons behind it." |
| 1:45-2:15 | Streamlit > Score New Applicant | "Here I score a new applicant live: change income or DTI and the score, band and recommendation update. It is decision support, so it never auto-rejects." |
| 2:15-2:45 | Power BI page 5 | "Logistic Regression and XGBoost tie at about 0.72 AUC, so I chose the explainable model. I removed age after a fairness ablation, and I show the profit cut-off under stated assumptions." |
| 2:45-3:00 | GitHub Actions / tests | "It has 11 automated tests, CI, Docker and MLflow, and the full pipeline reruns with one command." |

Record with OBS or the Xbox Game Bar (Win + Alt + R) at 1080p, and keep the mouse movements slow.

## 5. LinkedIn post (one image: Power BI page 1 or 2)
> I built an end-to-end **credit risk analytics platform** for a lending use case: SQL data integration, feature engineering, and Logistic Regression vs XGBoost under customer-grouped and out-of-time validation, turned into a **0-100 risk score**.
>
> The result: the **High-risk band holds 24% of loans but 48% of all defaults**, and a 5-page **Power BI** report plus a Streamlit scoring app turn that into underwriting decisions (decision support, never auto-reject).
>
> I also covered fairness (removed age after an ablation), profit-based cut-offs, SHAP reason codes and PSI monitoring.
>
> Code: <GitHub link> | Live app: <Streamlit link>
> #DataScience #CreditRisk #MachineLearning #PowerBI #XGBoost #Python

## 6. Portfolio page blurb
**Credora Finance - Credit Risk Platform.** Predicts loan default from bureau, application and transaction data and turns it into a 0-100 score with Low, Medium and High bands (11% / 27% / 47% default). The deliverables are a Power BI report with drill-through, a Streamlit scoring app and a FastAPI endpoint, together with a fairness audit and a model card. Stack: Python, SQL, scikit-learn, XGBoost, SHAP, Power BI, Streamlit, FastAPI, Docker, GitHub Actions.
