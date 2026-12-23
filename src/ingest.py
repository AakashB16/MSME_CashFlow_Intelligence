"""Module 1-2: read the preserved originals, check them against the publishers' stated facts, write clean tables.
Raw files are never modified."""
import glob, io, re, subprocess, shutil
import numpy as np, pandas as pd
from config import *

checks = []
def check(ds, what, got, expected, note=""):
    ok = got == expected
    checks.append(dict(dataset=ds, check=what, observed=got, expected=expected, passed=bool(ok), note=note))
    if not ok: print("  CHECK DIFFERS:", ds, what, got, "vs", expected)

def money(s): return pd.to_numeric(s.str.replace(r"[$,\s]", "", regex=True), errors="coerce")

def sba():
    d = pd.concat([pd.read_csv(f, dtype=str, index_col=0) for f in sorted(glob.glob(str(RAW/"sba_national/w06*.csv")))])
    check("SBA National", "rows", len(d), 899164, "Li, Mickel & Taylor (2018)")
    check("SBA National", "variables", d.shape[1], 27, "Li, Mickel & Taylor (2018)")
    check("SBA National", "duplicate loan numbers", int(d.LoanNr_ChkDgt.duplicated().sum()), 0)
    prof = profile(d, "SBA National")
    for c in ["DisbursementGross","BalanceGross","ChgOffPrinGr","GrAppv","SBA_Appv"]: d[c] = money(d[c])
    for c in ["Term","NoEmp","CreateJob","RetainedJob","FranchiseCode"]: d[c] = pd.to_numeric(d[c])
    o = pd.DataFrame({"loan_id": d.LoanNr_ChkDgt, "state": d.State, "bank_state": d.BankState,
        "naics": d.NAICS.where(d.NAICS != "0"),
        "approval_fy": d.ApprovalFY.str.extract(r"(\d{4})")[0].astype(int),
        "approval_date": pd.to_datetime(d.ApprovalDate, format="%d-%b-%y", errors="coerce"),
        "term_months": d.Term, "employees": d.NoEmp,
        "business_age": d.NewExist.map({"1":"Existing","2":"New"}),
        "jobs_created": d.CreateJob, "jobs_retained": d.RetainedJob,
        "is_franchise": (d.FranchiseCode > 1).astype(int),
        "location": d.UrbanRural.map({"1":"Urban","2":"Rural"}),
        "revolving_line": d.RevLineCr.map({"Y":"Yes","N":"No"}), "low_doc": d.LowDoc.map({"Y":"Yes","N":"No"}),
        "gross_approved": d.GrAppv, "sba_guaranteed": d.SBA_Appv, "gross_disbursed": d.DisbursementGross,
        "charged_off_amount": d.ChgOffPrinGr, "status": d.MIS_Status.map({"P I F":"Paid in full","CHGOFF":"Charged off"})})
    # two-digit years parse 1966-68 as 2066-68
    fut = o.approval_date.dt.year > 2014
    o.loc[fut, "approval_date"] = o.loc[fut, "approval_date"] - pd.DateOffset(years=100)
    o["sector"] = o.naics.str[:2].map(NAICS)
    o["default_flag"] = o.status.map({"Paid in full":0,"Charged off":1})
    o["guarantee_share"] = ratio(o.sba_guaranteed, o.gross_approved)
    o["same_state_bank"] = np.where(o.bank_state.isna(), np.nan, (o.state == o.bank_state).astype(float))
    o.to_parquet(PROC/"sba_loans.parquet", index=False)
    return prof

US = ["current_assets","cogs","depreciation_amort","ebitda","inventory","net_income","receivables","market_value",
      "net_sales","total_assets","long_term_debt","ebit","gross_profit","current_liabilities","retained_earnings",
      "total_revenue","total_liabilities","operating_expenses"]
def us():
    f = sorted(glob.glob(str(RAW/"us_bankruptcy/*2022*.csv")))[0]; g = sorted(glob.glob(str(RAW/"us_bankruptcy/*2024*.csv")))[0]
    d, n = pd.read_csv(f), pd.read_csv(g)
    check("US public companies", "firm-years", len(d), 78682, "Lombardo et al. (2022)")
    check("US public companies", "firms", int(d.company_name.nunique()), 8262, "Paper says 8,262; file has more distinct IDs")
    check("US public companies", "missing cells", int(d.isna().sum().sum()), 0, "Authors state none")
    prof = profile(d, "US public companies")
    # the 2024 re-upload dropped decimal points AND reordered X1..X18: quantify, then use only its industry code
    xs = [f"X{i}" for i in range(1,19)]
    perm = dict(zip(US, ["X1","X3","X5","X7","X9","X11","X13","X15","X17","X2","X4","X6","X8","X10","X12","X14","X16","X18"]))
    bad = {}
    for name, new in perm.items():
        a, b = d[f"X{US.index(name)+1}"].values, n[new].values
        bad[name] = float((np.abs(a-b) > 1e-6*(1+np.abs(a))).mean())
    shifted = {name: float(np.isclose(d[f"X{US.index(name)+1}"].values*1000, n[new].values, rtol=1e-6).mean()) for name,new in perm.items()}
    assert (d.company_name.values == n.company_name.values).all() and (d.year.values == n.fyear.values).all()
    d = d.rename(columns={f"X{i+1}": c for i, c in enumerate(US)})
    d["year"] = d.year.astype(int); d["sic_division"] = n.Division.values
    d["industry"] = d.sic_division.map(SIC_DIV)
    # accounting identities confirm the variable mapping
    tol = lambda a,b: float((np.abs(a-b) <= .01*(1+np.abs(b))).mean())
    ident = {"gross_profit = net_sales - cogs": tol(d.net_sales-d.cogs, d.gross_profit),
             "ebit = ebitda - depreciation": tol(d.ebitda-d.depreciation_amort, d.ebit),
             "operating_expenses = net_sales - ebitda": tol(d.net_sales-d.ebitda, d.operating_expenses),
             "current_assets <= total_assets": float((d.current_assets <= d.total_assets*1.001).mean()),
             "total_revenue = net_sales": tol(d.total_revenue, d.net_sales)}
    save_json(dict(identities=ident, reupload_cells_differing=bad, reupload_cells_multiplied_by_1000=shifted), "us_integrity.json")
    # label: only the LAST observed year of a firm that later failed precedes the filing
    d = d.sort_values(["company_name","year"])
    last = d.groupby("company_name").year.transform("max")
    d["bankrupt_next_year"] = ((d.status_label == "failed") & (d.year == last)).astype(int)
    d = d.rename(columns={"company_name":"firm_id","status_label":"eventual_status"})
    d.to_parquet(PROC/"us_firm_years.parquet", index=False)
    return prof

def polish():
    exp = {1:(7027,271),2:(10173,400),3:(10503,495),4:(9792,515),5:(5910,410)}; L = []; dup = {}
    for i in range(1,6):
        t = (RAW/f"polish_bankruptcy/{i}yearbankrupt.arff").read_text()
        body = re.split(r"@data", t, flags=re.I)[1].strip()
        x = pd.read_csv(io.StringIO(body), header=None, na_values="?", names=[f"X{k}" for k in range(1,65)]+["bankrupt"])
        check("Polish companies", f"file {i}: rows, bankrupt", [len(x), int(x.bankrupt.sum())], list(exp[i]), "UCI page 365")
        dup[i] = int(x.duplicated().sum())
        x.insert(0, "source_file", i); x.insert(1, "horizon_years", 6-i); x.insert(2, "statement_id", [f"PL{i}-{k:05d}" for k in range(len(x))])
        L.append(x)
    d = pd.concat(L, ignore_index=True); prof = profile(d.drop(columns=["source_file","horizon_years","statement_id"]), "Polish companies")
    d["is_duplicate"] = d.drop(columns="statement_id").duplicated().astype(int)
    d.to_parquet(PROC/"polish_statements.parquet", index=False); save_json(dup, "polish_duplicates.json")
    return prof

def retail():
    import pyreadr
    d = list(pyreadr.read_r(str(RAW/"online_retail_ii/onlineretail2.rda")).values())[0]
    check("Online Retail II", "rows", len(d), 1067371, "UCI page 502")
    prof = profile(d, "Online Retail II")
    d = d.rename(columns={c: c.replace(" ","") for c in d.columns})
    d["InvoiceDate"] = pd.to_datetime(d.InvoiceDate).dt.tz_localize(None)
    d["amount"] = d.Quantity*d.Price
    dups = int(d.duplicated().sum())
    # the two source worksheets overlap in December 2010, so exact duplicates are removed
    d = d.drop_duplicates()
    code = d.StockCode.astype(str).str.upper()
    d["is_product"] = code.str.match(r"^\d{5}").astype(int)
    d["is_cancellation"] = d.Invoice.astype(str).str.upper().str.startswith("C").astype(int)
    k = d[(d.is_product == 1) & (d.Price > 0)].copy(); k["date"] = k.InvoiceDate.dt.normalize()
    day = k.groupby("date").agg(gross_billings=("amount", lambda s: s[s>0].sum()), cancellations=("amount", lambda s: -s[s<0].sum()),
        invoices=("Invoice","nunique"), customers=("CustomerID","nunique"), lines=("amount","size")).reset_index()
    day["net_billings"] = day.gross_billings-day.cancellations
    day.to_parquet(PROC/"retailer_daily.parquet", index=False)
    cu = k[k.CustomerID.notna()].groupby("CustomerID").amount.sum().sort_values(ascending=False)
    save_json(dict(rows=len(d)+dups, exact_duplicates_removed=dups, product_lines_used=len(k), first=str(k.date.min().date()), last=str(k.date.max().date()),
        net_total=k.amount.sum(), top10pct_customer_share=cu.iloc[:int(len(cu)*.1)].sum()/cu.sum(), customers=len(cu),
        net_2011=float(day[day.date.dt.year==2011].net_billings.sum()), net_dec09_nov10=float(day[day.date<'2010-12-01'].net_billings.sum())), "retailer_profile.json")
    return prof

def rct():
    out = EXT/"rct_extract.csv"
    src = RAW/"microcredit_rcts/microcredit_project_data.RData"
    if shutil.which("Rscript"):   # regenerate from the original when R is present, otherwise use the shipped extract
        subprocess.run(["Rscript","--vanilla",str(ROOT/"src/extract_rct.R"),str(src),str(out)],check=True,capture_output=True)
    d = pd.read_csv(out, low_memory=False, dtype={"cluster_id":str})
    check("Microcredit RCTs", "rows", len(d), 40267, "baggr documentation")
    i = d[d.study=="banerjee"]
    check("Microcredit RCTs", "India neighbourhoods", int(i.cluster_id.nunique()), 104, "Banerjee et al. (2015)")
    e = i.expenditures_non_imputed.dropna(); c = i[(i.treatment==0)].expenditures_non_imputed.dropna()
    check("Microcredit RCTs", "India expenses N, control mean (Rs)", [len(e), round(c.mean())], [6685, 4055], "Banerjee et al. (2015) Table 3")
    prof = profile(d.drop(columns=["row_in_study"]), "Microcredit RCTs")
    d["household_id"] = d.study.str[:3].str.upper()+"-"+d.row_in_study.astype(str).str.zfill(5)
    k = {"Mexico":1.0265e-01,"Mongolia":7.4939e-05,"Bosnia":4.2996e-02,"India":4.3336e-02,"Morocco":8.9238e-03,"Philippines":2.6772e-02,"Ethiopia":1.7730e-02}
    d["to_usd_ppp_fortnight"] = d.country.map(k)   # Meager (2019) business-flow standardiser stored in the source workspace
    d["cluster_id"] = np.where(d.cluster_id.isna()|(d.cluster_id==""), d.household_id, d.study.str[:3].str.upper()+"-"+d.cluster_id.fillna(""))
    d.to_parquet(PROC/"rct_households.parquet", index=False)
    return prof

def profile(d, name):
    miss = d.isna().mean()
    pd.DataFrame({"variable":d.columns,"dtype":[str(t) for t in d.dtypes],"missing_pct":(miss.values*100).round(3),
        "distinct":[int(d[c].nunique()) for c in d]}).to_csv(DOCS/f"profile_{name.lower().replace(' ','_')}.csv", index=False)
    return dict(dataset=name, rows=len(d), variables=d.shape[1], missing_pct=float(d.isna().to_numpy().mean()*100),
                worst_variable=str(miss.idxmax()), worst_missing_pct=float(miss.max()*100))

def main():
    prof = [f() for f in (sba, us, polish, retail, rct)]
    pd.DataFrame(prof).to_csv(DOCS/"dataset_profile_summary.csv", index=False); save_json(prof, "profiles.json")
    save_json(checks, "source_checks.json")
    man = [dict(file=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha256(p)) for p in sorted(RAW.rglob("*")) if p.is_file()]
    pd.DataFrame(man).to_csv(DOCS/"raw_file_manifest.csv", index=False)
    print(f"ingest: {sum(c['passed'] for c in checks)}/{len(checks)} source checks match")

if __name__ == "__main__": main()
