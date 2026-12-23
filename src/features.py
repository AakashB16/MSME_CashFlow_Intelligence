"""Module 4: financial ratios and leakage-safe features.
Rule: a ratio is missing (never filled with a guess) when its numerator or denominator is unavailable or not meaningful.
Every feature of year t uses statements dated t or earlier."""
import numpy as np, pandas as pd
from config import *

# name: (formula, source columns, interpretation, module)
FEATURES = {
 "current_ratio":("current_assets / current_liabilities","current_assets, current_liabilities","Short-term obligations covered by short-term assets"),
 "quick_ratio":("(current_assets - inventory) / current_liabilities","current_assets, inventory, current_liabilities","Liquidity without relying on selling stock"),
 "working_capital":("current_assets - current_liabilities","current_assets, current_liabilities","Funds available for day-to-day operations (USD m)"),
 "wc_to_assets":("working_capital / total_assets","current_assets, current_liabilities, total_assets","Liquidity relative to size (Altman X1)"),
 "debt_to_equity":("total_liabilities / (total_assets - total_liabilities)","total_liabilities, total_assets","Leverage; missing when book equity <= 0"),
 "debt_to_assets":("total_liabilities / total_assets","total_liabilities, total_assets","Share of assets financed by creditors"),
 "negative_equity":("1 if total_liabilities > total_assets","total_liabilities, total_assets","Balance-sheet insolvency flag"),
 "ltd_to_assets":("long_term_debt / total_assets","long_term_debt, total_assets","Long-term borrowing burden"),
 "roa":("net_income / total_assets","net_income, total_assets","Profit per unit of assets"),
 "roe":("net_income / (total_assets - total_liabilities)","net_income, total_assets, total_liabilities","Return to owners; missing when book equity <= 0"),
 "ebit_to_assets":("ebit / total_assets","ebit, total_assets","Operating earning power (Altman X3)"),
 "gross_margin":("gross_profit / net_sales","gross_profit, net_sales","Pricing and production margin"),
 "operating_margin":("ebit / net_sales","ebit, net_sales","Operating profit per unit of sales"),
 "net_margin":("net_income / net_sales","net_income, net_sales","Bottom-line profit per unit of sales"),
 "re_to_assets":("retained_earnings / total_assets","retained_earnings, total_assets","Accumulated profitability (Altman X2)"),
 "mv_to_liabilities":("market_value / total_liabilities","market_value, total_liabilities","Market cushion over debts (Altman X4)"),
 "asset_turnover":("net_sales / total_assets","net_sales, total_assets","Sales generated per unit of assets (Altman X5)"),
 "ebitda_to_liabilities":("ebitda / total_liabilities","ebitda, total_liabilities","Earnings capacity to service debts (EBITDA is not cash flow)"),
 "receivables_turnover":("net_sales / receivables","net_sales, receivables","How often receivables are collected per year"),
 "days_sales_outstanding":("365 * receivables / net_sales","receivables, net_sales","Average days to collect; closing balances"),
 "days_inventory":("365 * inventory / cogs","inventory, cogs","Average days stock is held; closing balances"),
 "operating_cycle":("days_sales_outstanding + days_inventory","receivables, net_sales, inventory, cogs","Days from stock purchase to cash collection"),
 "log_assets":("ln(total_assets)","total_assets","Size"),
 "revenue_growth":("net_sales[t] / net_sales[t-1] - 1","net_sales","Year-on-year growth; missing after a gap year"),
 "asset_growth":("total_assets[t] / total_assets[t-1] - 1","total_assets","Expansion or contraction"),
 "liabilities_growth":("total_liabilities[t] / total_liabilities[t-1] - 1","total_liabilities","Debt growth"),
 "current_ratio_change":("current_ratio[t] - current_ratio[t-1]","current_assets, current_liabilities","Liquidity trend"),
 "roa_change":("roa[t] - roa[t-1]","net_income, total_assets","Profitability trend"),
 "debt_to_assets_change":("debt_to_assets[t] - debt_to_assets[t-1]","total_liabilities, total_assets","Solvency trend"),
 "roa_volatility_3y":("std(roa[t-2..t])","net_income, total_assets","Earnings instability; needs 3 consecutive years"),
 "loss_years_3y":("count(net_income<0 in t-2..t)","net_income","Persistence of losses; uses the years available up to t"),
 "altman_z":("1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5","see components","1968 Altman Z-score, used as the benchmark model"),
}
NOT_COMPUTED = {
 "Interest Coverage Ratio (US data)":"no interest expense column. The Polish data supply it directly as X27 (operating profit / financial expenses).",
 "Operating Cash Flow":"no dataset contains a cash-flow statement. EBITDA is reported as EBITDA and is never relabelled as cash flow.",
 "Accounts Payable Turnover / DPO":"no dataset separates trade payables from other short-term liabilities.",
 "Cash Conversion Cycle":"needs DPO, which is unavailable. The operating cycle (DSO + days inventory) is reported instead.",
}

def us_features():
    d = pd.read_parquet(PROC/"us_firm_years.parquet").sort_values(["firm_id","year"]).reset_index(drop=True)
    neg = {c:int((d[c] < 0).sum()) for c in ["net_sales","total_assets","current_assets","receivables","cogs","total_liabilities"]}
    eq = d.total_assets-d.total_liabilities
    d["current_ratio"] = ratio(d.current_assets, d.current_liabilities)
    d["quick_ratio"] = ratio(d.current_assets-d.inventory, d.current_liabilities)
    d["working_capital"] = d.current_assets-d.current_liabilities
    d["wc_to_assets"] = ratio(d.working_capital, d.total_assets)
    d["debt_to_equity"] = ratio(d.total_liabilities, eq); d["debt_to_assets"] = ratio(d.total_liabilities, d.total_assets)
    d["negative_equity"] = (eq < 0).astype(int)
    d["ltd_to_assets"] = ratio(d.long_term_debt, d.total_assets)
    d["roa"] = ratio(d.net_income, d.total_assets); d["roe"] = ratio(d.net_income, eq)
    d["ebit_to_assets"] = ratio(d.ebit, d.total_assets)
    d["gross_margin"] = ratio(d.gross_profit, d.net_sales); d["operating_margin"] = ratio(d.ebit, d.net_sales)
    d["net_margin"] = ratio(d.net_income, d.net_sales); d["re_to_assets"] = ratio(d.retained_earnings, d.total_assets)
    d["mv_to_liabilities"] = ratio(d.market_value, d.total_liabilities); d["asset_turnover"] = ratio(d.net_sales, d.total_assets)
    d["ebitda_to_liabilities"] = ratio(d.ebitda, d.total_liabilities)
    d["receivables_turnover"] = ratio(d.net_sales, d.receivables)
    d["days_sales_outstanding"] = 365*ratio(d.receivables, d.net_sales)
    d["days_inventory"] = 365*ratio(d.inventory, d.cogs); d["operating_cycle"] = d.days_sales_outstanding+d.days_inventory
    d["log_assets"] = np.log(d.total_assets)
    g = d.groupby("firm_id"); prev = g.year.shift(1) == d.year-1; prev2 = prev & (g.year.shift(2) == d.year-2)
    lag = lambda c: g[c].shift(1).where(prev)
    for n, c in [("revenue_growth","net_sales"),("asset_growth","total_assets"),("liabilities_growth","total_liabilities")]:
        d[n] = ratio(d[c], lag(c))-1
    for c in ["current_ratio","roa","debt_to_assets"]: d[c+"_change"] = d[c]-lag(c)
    d["roa_volatility_3y"] = g.roa.transform(lambda s: s.rolling(3).std()).where(prev2)
    d["loss_years_3y"] = (d.net_income < 0).astype(int).groupby(d.firm_id).transform(lambda s: s.rolling(3, min_periods=1).sum())
    d["altman_z"] = 1.2*d.wc_to_assets+1.4*d.re_to_assets+3.3*d.ebit_to_assets+.6*d.mv_to_liabilities+d.asset_turnover
    # Targets: next-year values, only when the next year is actually observed
    nxt = g.year.shift(-1) == d.year+1
    for c in ["roa","current_ratio"]: d[c+"_next"] = g[c].shift(-1).where(nxt)
    # EU SME financial ceilings (turnover 50m, balance sheet 43m) applied to USD figures. Listed firms are NOT MSMEs: this marks size only.
    d["size_band"] = np.where((d.net_sales <= 50) & (d.total_assets <= 43), "SME-scale (listed)", "Larger (listed)")
    d.to_parquet(PROC/"us_features.parquet", index=False)
    miss = {f: float(d[f].isna().mean()*100) for f in FEATURES}
    save_json(dict(negative_inputs=neg, feature_missing_pct=miss, sme_scale_share=float((d.size_band!="Larger (listed)").mean())), "features_us.json")
    return d

def retailer_weekly():
    d = pd.read_parquet(PROC/"retailer_daily.parquet").set_index("date")
    w = d[["gross_billings","cancellations","net_billings","invoices"]].resample("W-SUN").sum()
    # partial first/last weeks are dropped (data start Tue 1 Dec 2009, end Fri 9 Dec 2011)
    w = w[(w.index-pd.Timedelta(days=6) >= d.index.min()) & (w.index <= d.index.max())]
    w.index.name = "week_ending"; w = w.reset_index(); w["trading_days"] = [int((d.loc[e-pd.Timedelta(days=6):e].index).size) for e in w.week_ending]
    w.to_parquet(PROC/"retailer_weekly.parquet", index=False); return w

def polish_dictionary():
    names = ["net profit / total assets","total liabilities / total assets","working capital / total assets","current assets / short-term liabilities",
    "(cash + short-term securities + receivables - short-term liabilities) / (operating expenses - depreciation) * 365","retained earnings / total assets","EBIT / total assets",
    "book value of equity / total liabilities","sales / total assets","equity / total assets","(gross profit + extraordinary items + financial expenses) / total assets",
    "gross profit / short-term liabilities","(gross profit + depreciation) / sales","(gross profit + interest) / total assets","total liabilities * 365 / (gross profit + depreciation)",
    "(gross profit + depreciation) / total liabilities","total assets / total liabilities","gross profit / total assets","gross profit / sales","inventory * 365 / sales",
    "sales(n) / sales(n-1)","profit on operating activities / total assets","net profit / sales","gross profit (in 3 years) / total assets","(equity - share capital) / total assets",
    "(net profit + depreciation) / total liabilities","profit on operating activities / financial expenses","working capital / fixed assets","logarithm of total assets",
    "(total liabilities - cash) / sales","(gross profit + interest) / sales","current liabilities * 365 / cost of products sold","operating expenses / short-term liabilities",
    "operating expenses / total liabilities","profit on sales / total assets","total sales / total assets","(current assets - inventories) / long-term liabilities","constant capital / total assets",
    "profit on sales / sales","(current assets - inventory - receivables) / short-term liabilities","total liabilities / ((operating profit + depreciation) * 12/365)",
    "profit on operating activities / sales","rotation receivables + inventory turnover in days","receivables * 365 / sales","net profit / inventory","(current assets - inventory) / short-term liabilities",
    "inventory * 365 / cost of products sold","EBITDA / total assets","EBITDA / sales","current assets / total liabilities","short-term liabilities / total assets",
    "short-term liabilities * 365 / cost of products sold","equity / fixed assets","constant capital / fixed assets","working capital","(sales - cost of products sold) / sales",
    "(current assets - inventory - short-term liabilities) / (sales - gross profit - depreciation)","total costs / total sales","long-term liabilities / equity","sales / inventory",
    "sales / receivables","short-term liabilities * 365 / sales","sales / short-term liabilities","sales / fixed assets"]
    assert len(names) == 64
    p = pd.DataFrame({"variable":[f"X{i+1}" for i in range(64)],"formula":names}); p.to_csv(EXT/"polish_variables.csv", index=False); return p

if __name__ == "__main__":
    d = us_features(); w = retailer_weekly(); polish_dictionary()
    pd.DataFrame([dict(feature=k, formula=v[0], source_columns=v[1], interpretation=v[2], source_dataset="US public companies", missing_pct=round(d[k].isna().mean()*100,2)) for k,v in FEATURES.items()]
        + [dict(feature=k, formula="NOT COMPUTED", source_columns="", interpretation=v, source_dataset="", missing_pct=None) for k,v in NOT_COMPUTED.items()]).to_csv(DOCS/"feature_dictionary.csv", index=False)
    print("features:", d.shape, "| bankrupt_next_year =", int(d.bankrupt_next_year.sum()), "| SME-scale firm-years =", int((d.size_band!="Larger (listed)").sum()), "| retailer weeks =", len(w))
