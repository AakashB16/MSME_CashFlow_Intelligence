# Data lineage

```
data/raw (never edited, SHA-256 in raw_file_manifest.csv)
  -> src/ingest.py      -> data/processed/*.parquet      cleaned, one file per dataset
  -> src/features.py    -> data/processed/us_features.parquet, retailer_weekly.parquet
  -> src/database.py    -> database/msme_intelligence.db + reports/results/sql_*.csv
  -> src/stats_analysis.py, ml_models.py, experiment.py  -> reports/results, models
  -> src/kpi_and_export.py -> dashboards/tableau_data (CSV + .hyper)
```

## Derived variables
| Variable | Dataset | Origin and rule |
|---|---|---|
| default_flag | SBA | MIS_Status: CHGOFF = 1, P I F = 0, blank = excluded |
| sector | SBA | First two digits of NAICS; 0 = missing |
| approval_fy | SBA | First four digits of ApprovalFY |
| guarantee_share | SBA | SBA_Appv / GrAppv |
| same_state_bank | SBA | State = BankState |
| bankrupt_next_year | US | 1 only in the last observed year of a firm labelled failed |
| industry | US | SIC division from the April 2024 file, joined on firm and year (100% match). All money values come from the July 2022 file |
| bankrupt | Polish | As published; the horizon is 6 minus the file number |
| net_billings | Retail | Sum of Quantity x Price for product lines, less cancellations, exact duplicates removed |
| cash_shortfall | RCT | 1 if business expenses exceed revenue; both must be reported |
| profit_ppp, revenue_ppp, expense_ppp | RCT | Non-imputed value x the study's USD PPP per fortnight factor (Meager 2019) |
| had_business | RCT | existingbusiness: owned a business before the trial |

## Engineered features (US public companies)
| Feature | Formula | Source columns | Missing |
|---|---|---|---|
| current_ratio | `current_assets / current_liabilities` | current_assets, current_liabilities | 0.0% |
| quick_ratio | `(current_assets - inventory) / current_liabilities` | current_assets, inventory, current_liabilities | 0.0% |
| working_capital | `current_assets - current_liabilities` | current_assets, current_liabilities | 0.0% |
| wc_to_assets | `working_capital / total_assets` | current_assets, current_liabilities, total_assets | 0.0% |
| debt_to_equity | `total_liabilities / (total_assets - total_liabilities)` | total_liabilities, total_assets | 9.91% |
| debt_to_assets | `total_liabilities / total_assets` | total_liabilities, total_assets | 0.0% |
| negative_equity | `1 if total_liabilities > total_assets` | total_liabilities, total_assets | 0.0% |
| ltd_to_assets | `long_term_debt / total_assets` | long_term_debt, total_assets | 0.0% |
| roa | `net_income / total_assets` | net_income, total_assets | 0.0% |
| roe | `net_income / (total_assets - total_liabilities)` | net_income, total_assets, total_liabilities | 9.91% |
| ebit_to_assets | `ebit / total_assets` | ebit, total_assets | 0.0% |
| gross_margin | `gross_profit / net_sales` | gross_profit, net_sales | 0.02% |
| operating_margin | `ebit / net_sales` | ebit, net_sales | 0.02% |
| net_margin | `net_income / net_sales` | net_income, net_sales | 0.02% |
| re_to_assets | `retained_earnings / total_assets` | retained_earnings, total_assets | 0.0% |
| mv_to_liabilities | `market_value / total_liabilities` | market_value, total_liabilities | 0.0% |
| asset_turnover | `net_sales / total_assets` | net_sales, total_assets | 0.0% |
| ebitda_to_liabilities | `ebitda / total_liabilities` | ebitda, total_liabilities | 0.0% |
| receivables_turnover | `net_sales / receivables` | net_sales, receivables | 2.8% |
| days_sales_outstanding | `365 * receivables / net_sales` | receivables, net_sales | 0.02% |
| days_inventory | `365 * inventory / cogs` | inventory, cogs | 0.4% |
| operating_cycle | `days_sales_outstanding + days_inventory` | receivables, net_sales, inventory, cogs | 0.41% |
| log_assets | `ln(total_assets)` | total_assets | 0.0% |
| revenue_growth | `net_sales[t] / net_sales[t-1] - 1` | net_sales | 12.44% |
| asset_growth | `total_assets[t] / total_assets[t-1] - 1` | total_assets | 12.43% |
| liabilities_growth | `total_liabilities[t] / total_liabilities[t-1] - 1` | total_liabilities | 12.43% |
| current_ratio_change | `current_ratio[t] - current_ratio[t-1]` | current_assets, current_liabilities | 12.43% |
| roa_change | `roa[t] - roa[t-1]` | net_income, total_assets | 12.43% |
| debt_to_assets_change | `debt_to_assets[t] - debt_to_assets[t-1]` | total_liabilities, total_assets | 12.43% |
| roa_volatility_3y | `std(roa[t-2..t])` | net_income, total_assets | 23.43% |
| loss_years_3y | `count(net_income<0 in t-2..t)` | net_income | 0.0% |
| altman_z | `1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5` | see components | 0.0% |

## Fields deliberately excluded from models
| Field | Reason |
|---|---|
| SBA Term | Overwritten when loans fail; reveals the outcome |
| SBA ChgOffDate, ChgOffPrinGr, BalanceGross, DisbursementGross | Known only after approval |
| SBA RevLineCr, LowDoc | Codes unusable for about 40% of loans, or programme ended |
| Polish X21, X27, X37 | Blank at very different rates in the two groups |
| Polish X24 | Refers to profit over three years; the time window is ambiguous |
