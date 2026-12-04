-- SQLite version of the Credora schema: same tables, keys and CHECK constraints as the PostgreSQL DDL in
-- sql/credit_risk_platform_postgres.sql. Lets the whole project run with zero installs.
PRAGMA foreign_keys = ON;
DROP TABLE IF EXISTS scored_applications; DROP TABLE IF EXISTS scored_customers;
DROP TABLE IF EXISTS transactions; DROP TABLE IF EXISTS loan_applications;
DROP TABLE IF EXISTS credit_history; DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
  customer_id TEXT PRIMARY KEY, first_name TEXT NOT NULL, last_name TEXT NOT NULL,
  gender TEXT CHECK (gender IN ('Male','Female','Other')),
  date_of_birth TEXT NOT NULL, age INTEGER CHECK (age BETWEEN 18 AND 100),
  marital_status TEXT, dependents INTEGER DEFAULT 0 CHECK (dependents >= 0),
  education TEXT, employment_type TEXT, occupation TEXT,
  annual_income REAL CHECK (annual_income >= 0), city TEXT, state TEXT, residence_type TEXT,
  years_at_residence INTEGER CHECK (years_at_residence >= 0),
  email TEXT, phone TEXT,
  kyc_status TEXT DEFAULT 'Pending' CHECK (kyc_status IN ('Verified','Pending','Rejected')),
  customer_since TEXT NOT NULL);

CREATE TABLE credit_history (
  credit_id TEXT PRIMARY KEY,
  customer_id TEXT NOT NULL UNIQUE REFERENCES customers(customer_id) ON DELETE CASCADE,
  as_of_date TEXT NOT NULL,
  credit_score INTEGER CHECK (credit_score BETWEEN 300 AND 900),
  num_open_accounts INTEGER CHECK (num_open_accounts >= 0),
  num_credit_inquiries_6m INTEGER CHECK (num_credit_inquiries_6m >= 0),
  credit_utilization_ratio REAL CHECK (credit_utilization_ratio BETWEEN 0 AND 1),
  num_late_payments_30d INTEGER DEFAULT 0, num_late_payments_90d INTEGER DEFAULT 0,
  num_defaults_prior INTEGER DEFAULT 0, bankruptcies INTEGER DEFAULT 0,
  total_credit_limit REAL CHECK (total_credit_limit >= 0),
  total_outstanding_debt REAL CHECK (total_outstanding_debt >= 0),
  oldest_account_age_months INTEGER CHECK (oldest_account_age_months >= 0));

CREATE TABLE loan_applications (
  application_id TEXT PRIMARY KEY,
  customer_id TEXT NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
  application_date TEXT NOT NULL, loan_type TEXT NOT NULL, loan_purpose TEXT,
  requested_amount REAL CHECK (requested_amount > 0), loan_term_months INTEGER CHECK (loan_term_months > 0),
  interest_rate REAL, applicant_monthly_income REAL, existing_emi REAL, debt_to_income_ratio REAL,
  collateral_flag INTEGER CHECK (collateral_flag IN (0,1)),
  approval_status TEXT CHECK (approval_status IN ('Approved','Rejected','Under Review')),
  approved_amount REAL DEFAULT 0, decision_date TEXT,
  disbursed_flag INTEGER DEFAULT 0 CHECK (disbursed_flag IN (0,1)),
  loan_default INTEGER CHECK (loan_default IN (0,1)),
  CHECK (decision_date IS NULL OR decision_date >= application_date));

CREATE TABLE transactions (
  transaction_id TEXT PRIMARY KEY,
  customer_id TEXT NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
  transaction_date TEXT NOT NULL, transaction_type TEXT CHECK (transaction_type IN ('Credit','Debit')),
  category TEXT, channel TEXT, amount REAL CHECK (amount >= 0), balance_after REAL);

CREATE INDEX idx_credit_score ON credit_history (credit_score);
CREATE INDEX idx_loan_customer ON loan_applications (customer_id);
CREATE INDEX idx_loan_status ON loan_applications (approval_status);
CREATE INDEX idx_loan_appdate ON loan_applications (application_date);
CREATE INDEX idx_loan_default ON loan_applications (loan_default);
CREATE INDEX idx_txn_customer ON transactions (customer_id);
CREATE INDEX idx_txn_date ON transactions (transaction_date);
CREATE INDEX idx_txn_category ON transactions (category);
