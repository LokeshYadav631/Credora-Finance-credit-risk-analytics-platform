-- PostgreSQL DDL for the scoring output tables (run AFTER sql/credit_risk_platform_postgres.sql).
-- Load the CSVs produced by `python run_pipeline.py`:
--   \copy scored_customers    FROM 'outputs/dashboard_data/scored_customers.csv'    CSV HEADER;
--   \copy scored_applications FROM 'outputs/dashboard_data/scored_applications.csv' CSV HEADER;
DROP TABLE IF EXISTS scored_customers; DROP TABLE IF EXISTS scored_applications;

CREATE TABLE scored_customers (
    customer_id VARCHAR(12) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    application_id VARCHAR(20), score_basis VARCHAR(60),
    p_default NUMERIC(5,4) CHECK (p_default BETWEEN 0 AND 1),
    risk_score SMALLINT CHECK (risk_score BETWEEN 0 AND 100),
    risk_category VARCHAR(12) CHECK (risk_category IN ('Low Risk','Medium Risk','High Risk')),
    top_risk_drivers TEXT, city VARCHAR(50), state VARCHAR(50), employment_type VARCHAR(20), age SMALLINT,
    annual_income NUMERIC(12,2), credit_score SMALLINT, credit_utilization_ratio NUMERIC(4,3),
    debt_to_income_ratio NUMERIC(6,3), num_late_payments_30d SMALLINT, num_defaults_prior SMALLINT,
    loan_type VARCHAR(20), requested_amount NUMERIC(12,2));

CREATE TABLE scored_applications (
    application_id VARCHAR(12) PRIMARY KEY REFERENCES loan_applications(application_id) ON DELETE CASCADE,
    customer_id VARCHAR(12) NOT NULL, application_date DATE, application_month CHAR(7), loan_type VARCHAR(20),
    requested_amount NUMERIC(12,2), approval_status VARCHAR(15), approved_amount NUMERIC(12,2), disbursed_flag SMALLINT,
    loan_default SMALLINT, state VARCHAR(50), city VARCHAR(50), p_default NUMERIC(5,4), risk_score SMALLINT,
    risk_category VARCHAR(12), top_risk_drivers TEXT, credit_score SMALLINT, debt_to_income_ratio NUMERIC(6,3), employment_type VARCHAR(20));
CREATE INDEX idx_scored_cust_cat ON scored_customers (risk_category, risk_score DESC);

-- Example: high-risk watchlist for collections / monitoring
-- SELECT customer_id, state, risk_score, top_risk_drivers FROM scored_customers WHERE risk_category='High Risk' ORDER BY risk_score DESC LIMIT 50;
