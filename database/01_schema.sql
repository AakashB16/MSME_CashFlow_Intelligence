-- MSME Cash Flow Intelligence: relational schema (SQLite; types are PostgreSQL-compatible)
-- Datasets are kept in separate tables because they cover different populations. No table joins firms across datasets.
PRAGMA foreign_keys = ON;
CREATE TABLE data_source (
  source_id TEXT PRIMARY KEY, title TEXT NOT NULL, original_publisher TEXT, is_msme TEXT, period TEXT, licence TEXT, original_url TEXT, retrieved_from TEXT, retrieved_on TEXT);
CREATE TABLE business (
  business_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES data_source(source_id), country TEXT NOT NULL,
  industry TEXT, state TEXT, first_year INTEGER, last_year INTEGER);
CREATE TABLE financial_statement (           -- US listed firms, USD millions
  business_id TEXT NOT NULL REFERENCES business(business_id), year INTEGER NOT NULL,
  current_assets REAL, cogs REAL, depreciation_amort REAL, ebitda REAL, inventory REAL, net_income REAL, receivables REAL, market_value REAL,
  net_sales REAL, total_assets REAL, long_term_debt REAL, ebit REAL, gross_profit REAL, current_liabilities REAL, retained_earnings REAL,
  total_liabilities REAL, operating_expenses REAL, PRIMARY KEY (business_id, year));
CREATE TABLE financial_ratio (
  business_id TEXT NOT NULL, year INTEGER NOT NULL, size_band TEXT, current_ratio REAL, quick_ratio REAL, working_capital REAL, debt_to_equity REAL, debt_to_assets REAL,
  roa REAL, roe REAL, operating_margin REAL, net_margin REAL, asset_turnover REAL, receivables_turnover REAL, days_sales_outstanding REAL, days_inventory REAL,
  operating_cycle REAL, altman_z REAL, PRIMARY KEY (business_id, year), FOREIGN KEY (business_id, year) REFERENCES financial_statement(business_id, year));
CREATE TABLE polish_statement (              -- publisher supplies ratios only; no firm identifier, so rows cannot be linked across files
  statement_id TEXT PRIMARY KEY, source_file INTEGER, horizon_years INTEGER, return_on_assets REAL, debt_to_assets REAL, current_ratio REAL, quick_ratio REAL,
  sales_growth REAL, interest_coverage REAL, receivable_days REAL, inventory_days REAL, short_term_liability_days REAL, operating_margin REAL, bankrupt INTEGER, is_duplicate INTEGER);
CREATE TABLE loan (                          -- one row per SBA-guaranteed loan to a small business
  loan_id TEXT PRIMARY KEY REFERENCES business(business_id), approval_fy INTEGER, approval_date TEXT, employees INTEGER, business_age TEXT, is_franchise INTEGER, location TEXT,
  gross_approved REAL, sba_guaranteed REAL, gross_disbursed REAL, term_months INTEGER, status TEXT, charged_off_amount REAL);
CREATE TABLE cash_flow_observation (         -- daily billings of one UK online retailer (sales inflow, not bank cash)
  obs_date TEXT PRIMARY KEY, gross_billings REAL, cancellations REAL, net_billings REAL, invoices INTEGER, customers INTEGER);
CREATE TABLE experiment_assignment (         -- genuine randomised trials of microcredit access
  household_id TEXT PRIMARY KEY, study TEXT, country TEXT, cluster_id TEXT, treatment INTEGER, had_business_at_baseline INTEGER, urban INTEGER);
CREATE TABLE experiment_outcome (            -- local currency, recall period as in each study
  household_id TEXT PRIMARY KEY REFERENCES experiment_assignment(household_id), revenues REAL, expenditures REAL, profit REAL, consumption REAL, to_usd_ppp_fortnight REAL);
-- One view of every adverse outcome. outcome_type keeps bankruptcy and loan default distinct.
CREATE VIEW financial_distress_indicator AS
  SELECT b.business_id AS entity_id, 'us_public' AS source_id, 'Bankruptcy filing within next year' AS outcome_type, s.year AS as_of_year,
         CASE WHEN d.event_year = s.year THEN 1 ELSE 0 END AS outcome
  FROM financial_statement s JOIN business b USING (business_id) LEFT JOIN bankruptcy_event d ON d.business_id = b.business_id
  UNION ALL SELECT statement_id, 'polish', 'Bankruptcy within ' || horizon_years || ' year(s)', NULL, bankrupt FROM polish_statement
  UNION ALL SELECT loan_id, 'sba', 'Loan charge-off', approval_fy, CASE status WHEN 'Charged off' THEN 1 WHEN 'Paid in full' THEN 0 END FROM loan WHERE status IS NOT NULL;
CREATE TABLE bankruptcy_event (business_id TEXT PRIMARY KEY REFERENCES business(business_id), event_year INTEGER NOT NULL);
CREATE INDEX ix_loan_fy ON loan(approval_fy); CREATE INDEX ix_biz_ind ON business(source_id, industry); CREATE INDEX ix_fs_year ON financial_statement(year);
