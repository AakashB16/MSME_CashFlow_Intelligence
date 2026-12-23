-- name: row_counts | Rows loaded per table
SELECT 'business' tbl, COUNT(*) n FROM business UNION ALL SELECT 'financial_statement', COUNT(*) FROM financial_statement UNION ALL SELECT 'financial_ratio', COUNT(*) FROM financial_ratio
UNION ALL SELECT 'polish_statement', COUNT(*) FROM polish_statement UNION ALL SELECT 'loan', COUNT(*) FROM loan UNION ALL SELECT 'cash_flow_observation', COUNT(*) FROM cash_flow_observation
UNION ALL SELECT 'experiment_assignment', COUNT(*) FROM experiment_assignment UNION ALL SELECT 'experiment_outcome', COUNT(*) FROM experiment_outcome;
-- name: duplicate_firm_years | Duplicate firm-years (window function); expected 0
SELECT COUNT(*) AS duplicate_rows FROM (SELECT ROW_NUMBER() OVER (PARTITION BY business_id, year ORDER BY business_id) rn FROM financial_statement) WHERE rn > 1;
-- name: polish_duplicates | Exact duplicate statements inside each Polish file
SELECT source_file, COUNT(*) AS statements, SUM(is_duplicate) AS exact_duplicates FROM polish_statement GROUP BY source_file;
-- name: accounting_identity | Firm-years where EBITDA - depreciation differs from EBIT by more than 1%
SELECT COUNT(*) AS violations FROM financial_statement WHERE ABS(ebitda - depreciation_amort - ebit) > 0.01 * (1 + ABS(ebit));
-- name: impossible_values | Values that cannot be right and are excluded from ratios
SELECT SUM(net_sales < 0) AS negative_sales, SUM(current_assets < 0) AS negative_current_assets, SUM(receivables < 0) AS negative_receivables, SUM(current_assets > total_assets * 1.001) AS current_exceeds_total FROM financial_statement;
-- name: missing_loan_fields | Missing values in the loan table (%)
SELECT ROUND(100.0*SUM(l.status IS NULL)/COUNT(*),2) AS status, ROUND(100.0*SUM(l.business_age IS NULL)/COUNT(*),2) AS business_age, ROUND(100.0*SUM(l.location IS NULL)/COUNT(*),2) AS location,
 ROUND(100.0*SUM(b.industry IS NULL)/COUNT(*),2) AS industry FROM loan l JOIN business b ON b.business_id = l.loan_id;
-- name: status_vs_chargeoff | Status label versus the charged-off amount (consistency)
SELECT COALESCE(status,'(missing)') AS status, COUNT(*) AS loans, SUM(charged_off_amount > 0) AS with_chargeoff_amount FROM loan GROUP BY status;
-- name: orphans | Outcomes without an assignment; expected 0
SELECT COUNT(*) AS orphans FROM experiment_outcome o LEFT JOIN experiment_assignment a USING (household_id) WHERE a.household_id IS NULL;
