-- name: default_by_sector | Join + aggregation: charge-off rate by sector, loans approved FY2001-2008
SELECT b.industry, COUNT(*) AS loans, ROUND(100.0*AVG(l.status='Charged off'),2) AS chargeoff_pct, ROUND(AVG(l.gross_approved)) AS avg_loan_usd,
 RANK() OVER (ORDER BY AVG(l.status='Charged off') DESC) AS risk_rank
FROM loan l JOIN business b ON b.business_id = l.loan_id WHERE l.approval_fy BETWEEN 2001 AND 2008 AND l.status IS NOT NULL AND b.industry IS NOT NULL GROUP BY b.industry ORDER BY risk_rank;
-- name: default_trend | Window functions: yearly charge-off rate, change and 3-year average
WITH y AS (SELECT approval_fy, COUNT(*) loans, 100.0*AVG(status='Charged off') pct FROM loan WHERE status IS NOT NULL AND approval_fy BETWEEN 1995 AND 2010 GROUP BY approval_fy)
SELECT approval_fy, loans, ROUND(pct,2) AS chargeoff_pct, ROUND(pct-LAG(pct) OVER (ORDER BY approval_fy),2) AS change_pp, ROUND(AVG(pct) OVER (ORDER BY approval_fy ROWS 2 PRECEDING),2) AS avg_3y FROM y;
-- name: firms_above_industry_leverage | Correlated subquery: 2018 firms with debt/assets above twice their industry mean
SELECT b.industry, COUNT(*) AS firms FROM financial_ratio r JOIN business b USING (business_id) WHERE r.year=2018 AND r.debt_to_assets > 2*(SELECT AVG(r2.debt_to_assets) FROM financial_ratio r2 JOIN business b2 USING (business_id) WHERE r2.year=2018 AND b2.industry=b.industry) GROUP BY b.industry ORDER BY firms DESC;
-- name: pre_bankruptcy_path | Ratios in the years before a bankruptcy filing (self-relative window)
SELECT e.event_year - r.year AS years_before_last_statement, COUNT(*) AS firms, ROUND(AVG(r.current_ratio),2) AS mean_current_ratio, ROUND(AVG(r.debt_to_assets),3) AS mean_debt_to_assets, ROUND(AVG(r.roa),3) AS mean_roa
FROM bankruptcy_event e JOIN financial_ratio r USING (business_id) WHERE e.event_year - r.year BETWEEN 0 AND 4 GROUP BY 1 ORDER BY 1;
-- name: revenue_growth_leaders | LAG + ROW_NUMBER: median-ranked firm growth by industry in 2018
WITH g AS (SELECT b.industry, s.business_id, s.year, s.net_sales, LAG(s.net_sales) OVER w AS prev, LAG(s.year) OVER w AS prev_year FROM financial_statement s JOIN business b USING (business_id) WINDOW w AS (PARTITION BY s.business_id ORDER BY s.year)),
r AS (SELECT industry, net_sales/prev-1 AS growth, ROW_NUMBER() OVER (PARTITION BY industry ORDER BY net_sales/prev) rn, COUNT(*) OVER (PARTITION BY industry) n FROM g WHERE year=2018 AND prev_year=2017 AND prev>0)
SELECT industry, n AS firms, ROUND(100*growth,2) AS median_growth_pct FROM r WHERE rn=(n+1)/2 ORDER BY median_growth_pct DESC;
-- name: retailer_cumulative | Running total and 28-day moving average of billings (last 10 trading days)
SELECT * FROM (SELECT obs_date, ROUND(net_billings) AS net_billings, ROUND(SUM(net_billings) OVER (ORDER BY obs_date)) AS running_total, ROUND(AVG(net_billings) OVER (ORDER BY obs_date ROWS 27 PRECEDING)) AS avg_28_trading_days FROM cash_flow_observation) ORDER BY obs_date DESC LIMIT 10;
-- name: rct_balance | Completed trials: arm sizes and clusters
SELECT country, treatment, COUNT(*) AS households, COUNT(DISTINCT cluster_id) AS clusters, ROUND(100.0*AVG(had_business_at_baseline),1) AS pct_with_business FROM experiment_assignment WHERE treatment IS NOT NULL GROUP BY country, treatment;
-- name: distress_by_outcome_type | The unified view keeps outcome definitions separate
SELECT source_id, outcome_type, COUNT(*) AS observations, SUM(outcome) AS events, ROUND(100.0*AVG(outcome),2) AS event_pct FROM financial_distress_indicator GROUP BY 1,2;
