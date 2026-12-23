"""Module 2: load the clean tables into SQLite, then run the validation and analytic SQL files and save each result."""
import re, sqlite3, pandas as pd
from config import *

SOURCES = [
 ("sba","SBA National loan data","U.S. Small Business Administration","Yes: SBA-eligible small businesses","1966-2014","US Government work (public domain)","https://doi.org/10.1080/10691898.2018.1434342","github.com/pengdsci/datasets (9-part copy)"),
 ("us_public","American bankruptcy dataset","Lombardo et al., University of Parma","No: NYSE/NASDAQ listed firms","1999-2018","CC BY 4.0","https://github.com/sowide/bankruptcy_dataset","authors' repository, commit 7f56a80"),
 ("polish","Polish companies bankruptcy","S. Tomczak / UCI","Unknown: publisher gives no size class","2000-2013","CC BY 4.0","https://archive.ics.uci.edu/dataset/365","github.com/pengdsci/datasets (ARFF copies)"),
 ("retail","Online Retail II","D. Chen / UCI","Yes: about 80 staff (Chen et al., 2012)","Dec 2009-Dec 2011","CC BY 4.0 (UCI); the R-package copy asks for non-commercial use","https://archive.ics.uci.edu/dataset/502","github.com/allanvc/onlineretail2 (with donor's permission)"),
 ("rct","Seven microcredit RCTs","Original trial authors; compiled by Meager (2019)","Household microenterprises","Endlines 12-36 months after rollout","GPL-3 (baggr package)","https://doi.org/10.1257/app.20170299","github.com/wwiecek/baggr"),
]

def run_file(con, path, tag):
    out = {}
    for name, title, sql in re.findall(r"-- name: (\w+) \| ([^\n]+)\n(.*?)(?=\n-- name:|\Z)", path.read_text(), flags=re.S):
        df = pd.read_sql(sql.strip().rstrip(";"), con); df.to_csv(RESULTS/f"sql_{tag}_{name}.csv", index=False); out[name] = (title, df)
    return out

def main():
    if DB.exists(): DB.unlink()
    con = sqlite3.connect(DB); con.executescript((ROOT/"database/01_schema.sql").read_text())
    put = lambda df, t: df.to_sql(t, con, if_exists="append", index=False, chunksize=50000)
    put(pd.DataFrame([(*s, RETRIEVED) for s in SOURCES], columns="source_id title original_publisher is_msme period licence original_url retrieved_from retrieved_on".split()), "data_source")
    u = pd.read_parquet(PROC/"us_features.parquet").rename(columns={"firm_id":"business_id"}); s = pd.read_parquet(PROC/"sba_loans.parquet")
    b = u.groupby("business_id").agg(industry=("industry","last"), first_year=("year","min"), last_year=("year","max")).reset_index(); b["source_id"]="us_public"; b["country"]="United States"
    put(b, "business")
    put(pd.DataFrame({"business_id":s.loan_id,"source_id":"sba","country":"United States","industry":s.sector,"state":s.state,"first_year":s.approval_fy,"last_year":s.approval_fy}), "business")
    cols = lambda t: [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
    put(u[cols("financial_statement")], "financial_statement"); put(u[cols("financial_ratio")], "financial_ratio")
    e = u[u.bankrupt_next_year==1][["business_id","year"]].rename(columns={"year":"event_year"}); put(e, "bankruptcy_event")
    p = pd.read_parquet(PROC/"polish_statements.parquet").rename(columns={"X1":"return_on_assets","X2":"debt_to_assets","X4":"current_ratio","X46":"quick_ratio","X21":"sales_growth","X27":"interest_coverage","X44":"receivable_days","X20":"inventory_days","X62":"short_term_liability_days","X42":"operating_margin"})
    put(p[cols("polish_statement")], "polish_statement")
    s["approval_date"] = s.approval_date.dt.strftime("%Y-%m-%d"); put(s[cols("loan")], "loan")
    r = pd.read_parquet(PROC/"retailer_daily.parquet"); r["obs_date"] = r.date.dt.strftime("%Y-%m-%d"); put(r[cols("cash_flow_observation")], "cash_flow_observation")
    x = pd.read_parquet(PROC/"rct_households.parquet").rename(columns={"existingbusiness":"had_business_at_baseline"})
    put(x[cols("experiment_assignment")], "experiment_assignment"); put(x[cols("experiment_outcome")], "experiment_outcome")
    con.commit(); assert not con.execute("PRAGMA foreign_key_check").fetchall()
    v = run_file(con, ROOT/"database/02_validation.sql", "validation"); a = run_file(con, ROOT/"database/03_analytics.sql", "analytics")
    con.execute("VACUUM"); con.close()
    print(f"database: {DB.stat().st_size/1e6:.0f} MB, {len(v)} validation and {len(a)} analytic queries run")
    return v, a

if __name__ == "__main__":
    import sys
    v, a = main()
    if "-v" in sys.argv:
        for t, df in [*v.values(), *a.values()]: print("\n##", t); print(df.to_string(index=False))
