-- Ten analytical queries from the PRD (section 7), ported to SQLite syntax.
-- Each block starts with "-- Q<n>: <name>" and is executed by src/data_load.py -> outputs/sql_results/*.csv
-- (the original PostgreSQL versions are in sql/credit_risk_platform_postgres.sql)

-- Q1: credit_score_analysis
SELECT CASE WHEN credit_score>=750 THEN '1 Excellent (750-900)' WHEN credit_score>=700 THEN '2 Good (700-749)'
            WHEN credit_score>=650 THEN '3 Fair (650-699)' WHEN credit_score>=580 THEN '4 Poor (580-649)'
            ELSE '5 Very Poor (300-579)' END AS credit_band,
       COUNT(*) AS customers, ROUND(AVG(credit_score),0) AS avg_score,
       ROUND(AVG(credit_utilization_ratio),3) AS avg_utilization, ROUND(AVG(num_late_payments_30d),2) AS avg_late_30d
FROM credit_history GROUP BY 1 ORDER BY 1;

-- Q2: loan_approval_trends
SELECT strftime('%Y-%m', application_date) AS month, COUNT(*) AS applications,
       SUM(approval_status='Approved') AS approved,
       ROUND(100.0*SUM(approval_status='Approved')/COUNT(*),1) AS approval_rate_pct
FROM loan_applications GROUP BY 1 ORDER BY 1;

-- Q3: customer_segmentation
SELECT c.employment_type,
       CASE WHEN c.annual_income>=1500000 THEN 'High (15L+)' WHEN c.annual_income>=600000 THEN 'Mid (6-15L)' ELSE 'Entry (<6L)' END AS income_band,
       COUNT(DISTINCT c.customer_id) AS customers, ROUND(AVG(ch.credit_score),0) AS avg_credit_score,
       ROUND(100.0*AVG(CASE WHEN la.approval_status='Approved' THEN 1.0 ELSE 0 END),1) AS approval_rate_pct
FROM customers c JOIN credit_history ch ON ch.customer_id=c.customer_id
LEFT JOIN loan_applications la ON la.customer_id=c.customer_id
GROUP BY 1,2 ORDER BY 1,2;

-- Q4: high_risk_customers
SELECT c.customer_id, c.city, ch.credit_score, ch.credit_utilization_ratio, ch.num_late_payments_90d, ch.num_defaults_prior
FROM customers c JOIN credit_history ch ON ch.customer_id=c.customer_id
WHERE ch.credit_score<600 OR ch.credit_utilization_ratio>0.80 OR ch.num_defaults_prior>=1 OR ch.num_late_payments_90d>=2
ORDER BY ch.credit_score ASC LIMIT 100;

-- Q5: default_rate_by_loan_type
SELECT loan_type, COUNT(*) AS disbursed_loans, SUM(loan_default) AS defaults,
       ROUND(100.0*AVG(loan_default),2) AS default_rate_pct, ROUND(AVG(interest_rate),2) AS avg_interest_rate
FROM loan_applications WHERE disbursed_flag=1 AND loan_default IS NOT NULL
GROUP BY loan_type ORDER BY default_rate_pct DESC;

-- Q6: loan_amount_distribution
WITH r AS (SELECT loan_type, requested_amount,
                  ROW_NUMBER() OVER (PARTITION BY loan_type ORDER BY requested_amount) AS rn,
                  COUNT(*) OVER (PARTITION BY loan_type) AS n FROM loan_applications)
SELECT loan_type, MAX(n) AS applications, MIN(requested_amount) AS min_amount,
       ROUND(AVG(CASE WHEN rn IN ((n+1)/2, (n+2)/2) THEN requested_amount END),0) AS median_amount,
       ROUND(AVG(requested_amount),0) AS avg_amount, MAX(requested_amount) AS max_amount
FROM r GROUP BY loan_type ORDER BY avg_amount DESC;

-- Q7: monthly_approval_statistics
SELECT strftime('%Y-%m', application_date) AS month, COUNT(*) AS applications,
       SUM(approval_status='Approved') AS approved, SUM(approval_status='Rejected') AS rejected,
       SUM(approval_status='Under Review') AS under_review, ROUND(SUM(approved_amount)/1000000.0,2) AS approved_amount_mn
FROM loan_applications GROUP BY 1 ORDER BY 1;

-- Q8: risk_categorisation_rule_based
SELECT risk_category, COUNT(*) AS customers, ROUND(AVG(credit_score),0) AS avg_score
FROM (SELECT credit_score, CASE WHEN credit_score>=700 AND credit_utilization_ratio<0.4 THEN 'Low Risk'
                                WHEN credit_score>=620 THEN 'Medium Risk' ELSE 'High Risk' END AS risk_category
      FROM credit_history) t
GROUP BY risk_category ORDER BY MIN(credit_score) DESC;

-- Q9: transaction_behaviour_top50
SELECT customer_id, COUNT(*) AS txn_count,
       ROUND(SUM(CASE WHEN transaction_type='Credit' THEN amount ELSE 0 END),0) AS total_inflow,
       ROUND(SUM(CASE WHEN transaction_type='Debit' THEN amount ELSE 0 END),0) AS total_outflow,
       ROUND(SUM(CASE WHEN category='EMI' THEN amount ELSE 0 END),0) AS emi_outflow,
       ROUND(AVG(balance_after),0) AS avg_balance
FROM transactions GROUP BY customer_id ORDER BY total_outflow DESC LIMIT 50;

-- Q10: top_default_predictors
SELECT 'credit_score<600' AS driver, ROUND(100.0*AVG(la.loan_default),2) AS default_rate_pct, COUNT(*) AS n
FROM loan_applications la JOIN credit_history ch USING (customer_id) WHERE la.loan_default IS NOT NULL AND ch.credit_score<600
UNION ALL
SELECT 'dti>0.5', ROUND(100.0*AVG(loan_default),2), COUNT(*) FROM loan_applications WHERE loan_default IS NOT NULL AND debt_to_income_ratio>0.5
UNION ALL
SELECT 'prior_default>=1', ROUND(100.0*AVG(la.loan_default),2), COUNT(*)
FROM loan_applications la JOIN credit_history ch USING (customer_id) WHERE la.loan_default IS NOT NULL AND ch.num_defaults_prior>=1
UNION ALL
SELECT 'utilization>0.8', ROUND(100.0*AVG(la.loan_default),2), COUNT(*)
FROM loan_applications la JOIN credit_history ch USING (customer_id) WHERE la.loan_default IS NOT NULL AND ch.credit_utilization_ratio>0.8
UNION ALL
SELECT 'ALL disbursed (baseline)', ROUND(100.0*AVG(loan_default),2), COUNT(*) FROM loan_applications WHERE loan_default IS NOT NULL
ORDER BY default_rate_pct DESC;
