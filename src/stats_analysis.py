"""Module 3: descriptive, financial and inferential statistics on the real datasets."""
import numpy as np, pandas as pd, scipy.stats as st, statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep, proportion_confint
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.outliers_influence import variance_inflation_factor
from config import *; from plotting import *

def describe(s):
    s = s.dropna(); q1, q3 = s.quantile([.25,.75])
    return dict(n=len(s), mean=s.mean(), median=s.median(), mode=float(s.round(1).mode().iloc[0]), variance=s.var(), sd=s.std(), q1=q1, q3=q3, iqr=q3-q1, skewness=st.skew(s), excess_kurtosis=st.kurtosis(s))

def welch(a, b):
    r = st.ttest_ind(a, b, equal_var=False); ci = r.confidence_interval()
    sp = np.sqrt((a.var()+b.var())/2)
    return dict(statistic=r.statistic, df=r.df, p=r.pvalue, diff=a.mean()-b.mean(), ci=[ci.low, ci.high], cohens_d=(a.mean()-b.mean())/sp, mean_a=a.mean(), mean_b=b.mean(), n_a=len(a), n_b=len(b))

def cramers_v(t):
    c, p, dof, _ = st.chi2_contingency(t); return dict(statistic=c, df=dof, p=p, cramers_v=float(np.sqrt(c/t.values.sum()/(min(t.shape)-1))), n=int(t.values.sum()))

def main():
    T = {}; u = pd.read_parquet(PROC/"us_features.parquet"); pl = pd.read_parquet(PROC/"polish_statements.parquet"); s = pd.read_parquet(PROC/"sba_loans.parquet")
    c = s[s.default_flag.notna() & s.approval_fy.between(2001,2008)].copy()
    # ---------- descriptive ----------
    D = []
    for k in ["current_ratio","quick_ratio","debt_to_assets","roa","operating_margin","days_sales_outstanding","days_inventory","revenue_growth"]:
        D += [dict(dataset="US listed", variable=k, version="raw", **describe(u[k])), dict(dataset="US listed", variable=k, version="winsorised 1-99%", **describe(winsor(u[k])))]
    p5 = pl[(pl.source_file==5)&(pl.is_duplicate==0)]
    for k, n in [("X4","current_ratio"),("X46","quick_ratio"),("X2","debt_to_assets"),("X1","return_on_assets"),("X42","operating_margin"),("X44","receivable_days"),("X20","inventory_days")]:
        D += [dict(dataset="Polish (file 5)", variable=n, version="raw", **describe(p5[k])), dict(dataset="Polish (file 5)", variable=n, version="winsorised 1-99%", **describe(winsor(p5[k])))]
    for k in ["gross_approved","employees"]: D.append(dict(dataset="SBA FY2001-08", variable=k, version="raw", **describe(c[k])))
    pd.DataFrame(D).to_csv(RESULTS/"descriptive_statistics.csv", index=False)
    # ---------- financial trends and industry comparison ----------
    y = u.groupby("year").agg(firms=("firm_id","size"), median_sales=("net_sales","median"), median_opex=("operating_expenses","median"), median_operating_margin=("operating_margin","median"), median_net_margin=("net_margin","median"),
        median_current_ratio=("current_ratio","median"), median_debt_to_assets=("debt_to_assets","median"), share_loss_making=("net_income", lambda x:(x<0).mean()), bankrupt_next_year_rate=("bankrupt_next_year","mean")).reset_index()
    y.to_csv(RESULTS/"us_yearly_trends.csv", index=False)
    ind = u[u.year>=2014].groupby("industry").agg(firm_years=("firm_id","size"), current_ratio=("current_ratio","median"), quick_ratio=("quick_ratio","median"), debt_to_assets=("debt_to_assets","median"), operating_margin=("operating_margin","median"), dso=("days_sales_outstanding","median"), days_inventory=("days_inventory","median"), roa=("roa","median")).reset_index()
    ind.to_csv(RESULTS/"us_industry_comparison.csv", index=False)
    sz = u[u.year>=2014].groupby("size_band")[["current_ratio","debt_to_assets","operating_margin","roa","days_sales_outstanding"]].median(); sz.to_csv(RESULTS/"us_size_comparison.csv")
    # ---------- T1 Welch t-tests on Polish firms, one statement per row ----------
    names = {"X4":"Current ratio","X46":"Quick ratio","X2":"Debt / assets","X1":"Return on assets","X42":"Operating margin","X3":"Working capital / assets","X44":"Receivable days","X20":"Inventory days","X62":"Short-term liability days","X21":"Sales growth ratio","X6":"Retained earnings / assets","X27":"Interest coverage"}
    R = []
    for k, n in names.items():
        v = winsor(p5[k]); a, b = v[p5.bankrupt==1].dropna(), v[p5.bankrupt==0].dropna(); w = welch(a, b)
        U = st.mannwhitneyu(a, b); auc = U.statistic/(len(a)*len(b))
        R.append(dict(variable=k, ratio=n, median_bankrupt=a.median(), median_surviving=b.median(), **{q:w[q] for q in ("mean_a","mean_b","diff","statistic","df","p","cohens_d","n_a","n_b")}, ci_low=w["ci"][0], ci_high=w["ci"][1], mannwhitney_p=U.pvalue, prob_bankrupt_higher=auc))
    R = pd.DataFrame(R); R["p_holm"] = multipletests(R.p, method="holm")[1]; R["mw_p_holm"] = multipletests(R.mannwhitney_p, method="holm")[1]
    R.to_csv(RESULTS/"ttests_polish.csv", index=False); T["polish_ttests"] = R.to_dict("records")
    # ---------- T2 paired t: the same firms before and during the crisis ----------
    w = u[u.year.isin([2007,2009])].pivot(index="firm_id", columns="year", values=["current_ratio","operating_margin","revenue_growth","days_sales_outstanding","debt_to_assets"]); T["paired"] = {}
    for k in ["current_ratio","operating_margin","days_sales_outstanding","debt_to_assets"]:
        z = w[k].dropna(); lo, hi = u[k].quantile([.01,.99]); z = z.clip(lo, hi); r = st.ttest_rel(z[2009], z[2007]); ci = r.confidence_interval(); dz = z[2009]-z[2007]
        T["paired"][k] = dict(n=len(z), mean_2007=z[2007].mean(), mean_2009=z[2009].mean(), diff=dz.mean(), statistic=r.statistic, df=len(z)-1, p=r.pvalue, ci=[ci.low, ci.high], d_z=dz.mean()/dz.std(), wilcoxon_p=st.wilcoxon(dz).pvalue)
    # ---------- T3/T4 chi-square and two-proportion ----------
    T["chi_sector"] = cramers_v(pd.crosstab(c.sector, c.default_flag)); T["chi_age"] = cramers_v(pd.crosstab(c.business_age, c.default_flag)); T["chi_location"] = cramers_v(pd.crosstab(c.location, c.default_flag))
    def twop(col, a, b, d=c):
        x = [d[d[col]==g].default_flag for g in (a,b)]; k=[v.sum() for v in x]; n=[len(v) for v in x]; z,p = proportions_ztest(k,n); lo,hi = confint_proportions_2indep(k[0],n[0],k[1],n[1])
        return dict(groups=[a,b], rates=[k[0]/n[0],k[1]/n[1]], n=n, z=z, p=p, diff=k[0]/n[0]-k[1]/n[1], ci=[lo,hi])
    T["prop_new_existing"] = twop("business_age","New","Existing"); T["prop_urban_rural"] = twop("location","Urban","Rural")
    # ---------- T5 ANOVA ----------
    v = u[(u.year==2018)&(u.current_ratio>0)&~u.sic_division.isin(["J","A"])]; v = v.assign(l=np.log(v.current_ratio)); g = [x.l.values for _, x in v.groupby("industry")]
    F = st.f_oneway(*g); W = anova_oneway(g, use_var="unequal"); K = st.kruskal(*g); ssb = sum(len(x)*(x.mean()-v.l.mean())**2 for x in g)
    T["anova"] = dict(n=len(v), groups=len(g), F=F.statistic, df=[len(g)-1, len(v)-len(g)], p=F.pvalue, welch_F=W.statistic, welch_p=W.pvalue, levene_p=st.levene(*g).pvalue, kruskal_H=K.statistic, kruskal_p=K.pvalue, eta_sq=ssb/((v.l-v.l.mean())**2).sum(),
        means={k:[float(np.exp(x.mean())), *[float(np.exp(b)) for b in st.t.interval(.95,len(x)-1,x.mean(),st.sem(x))], len(x)] for k, x in v.groupby("industry").l})
    # ---------- T6 correlations: one row per firm (2017 ratios vs 2018 ROA) ----------
    z = u[(u.year==2017)&u.roa_next.notna()]; corr = []
    for k in ["current_ratio","debt_to_assets","operating_margin","days_sales_outstanding","asset_turnover","re_to_assets","roa_volatility_3y","revenue_growth"]:
        q = z[[k,"roa_next"]].dropna(); r, p = st.spearmanr(q); n = len(q); se = np.sqrt((1+r*r/2)/(n-3)); f = np.arctanh(r)
        corr.append(dict(ratio=k, n=n, spearman=r, p=p, ci_low=np.tanh(f-1.96*se), ci_high=np.tanh(f+1.96*se)))
    corr = pd.DataFrame(corr); corr["p_holm"] = multipletests(corr.p, method="holm")[1]; corr.to_csv(RESULTS/"correlations_next_roa.csv", index=False); T["correlations"] = corr.to_dict("records")
    # ---------- T7 OLS: next-year ROA ----------
    X = ["roa","current_ratio","debt_to_assets","re_to_assets","asset_turnover","log_assets","revenue_growth","days_sales_outstanding"]
    q = u[["firm_id","year","roa_next"]+X].dropna().copy()
    for k in X+["roa_next"]: q[k] = winsor(q[k])
    zs = q.copy(); zs[X] = (q[X]-q[X].mean())/q[X].std()
    m = smf.ols("roa_next ~ "+" + ".join(X)+" + C(year)", zs).fit(cov_type="cluster", cov_kwds={"groups":pd.factorize(zs.firm_id)[0]}); ci = m.conf_int()
    vif = {k:variance_inflation_factor(sm.add_constant(zs[X]).values, i+1) for i,k in enumerate(X)}
    T["ols"] = dict(n=len(q), firms=int(q.firm_id.nunique()), r2=m.rsquared, coef=[dict(term=k, beta=m.params[k], ci=[ci.loc[k,0],ci.loc[k,1]], t=m.tvalues[k], p=m.pvalues[k], vif=vif[k]) for k in X])
    # ---------- T8 logistic regression for loan charge-off (odds ratios) ----------
    q = c[c.sector.notna()&c.business_age.notna()&c.location.notna()&c.same_state_bank.notna()&(c.gross_approved>0)].copy(); q["log2_amount"]=np.log2(q.gross_approved); q["log2_staff"]=np.log2(q.employees.clip(0,500)+1); q["guar10"]=q.guarantee_share*10
    m = smf.logit("default_flag ~ log2_amount + log2_staff + guar10 + C(business_age, Treatment('Existing')) + is_franchise + C(location, Treatment('Rural')) + same_state_bank + C(sector, Treatment('Health & social care')) + C(approval_fy)", q).fit(disp=0, cov_type="cluster", cov_kwds={"groups":pd.factorize(q.state)[0]})
    ci = m.conf_int(); T["logit"] = dict(n=len(q), pseudo_r2=m.prsquared, clusters=int(q.state.nunique()), terms=[dict(term=k, odds_ratio=np.exp(m.params[k]), ci=[np.exp(ci.loc[k,0]),np.exp(ci.loc[k,1])], z=m.tvalues[k], p=m.pvalues[k]) for k in m.params.index if k!="Intercept"])
    # ---------- the Term leak ----------
    t = c.assign(m12=c.term_months%12==0).groupby("m12").default_flag.agg(["size","mean"]); T["term_leak"] = dict(multiple_of_12=dict(n=int(t.loc[True,"size"]), rate=t.loc[True,"mean"]), other=dict(n=int(t.loc[False,"size"]), rate=t.loc[False,"mean"]))
    save_json(T, "statistics.json")
    # ---------- figures ----------
    fig, ax = plt.subplots(figsize=(7.4,3.6)); f = pd.read_csv(RESULTS/"sql_analytics_default_trend.csv"); ax.plot(f.approval_fy, f.chargeoff_pct, color=BLUE, marker="o", ms=5); ax.axvspan(2000.5,2008.5,color="#f3f6fa",zorder=0); ax.text(2000.8,40.5,"modelling window",color=INK2,fontsize=8.5)
    pk=f.loc[f.chargeoff_pct.idxmax()]; ax.annotate(f"{pk.chargeoff_pct:.1f}% of FY{int(pk.approval_fy)} loans",(pk.approval_fy,pk.chargeoff_pct),xytext=(8,4),textcoords="offset points"); ax.set_ylim(0,48); ax.set_xlabel("Fiscal year the loan was approved"); ax.set_ylabel("Charged off (%)"); ax.set_title("Small-business loan failures peaked for loans approved just before the crisis"); save(fig,"01_sba_default_trend",S_SBA+"; resolved loans only")
    f = pd.read_csv(RESULTS/"sql_analytics_default_by_sector.csv"); f=f[f.loans>1000].sort_values("chargeoff_pct"); fig, ax = plt.subplots(figsize=(7.4,5)); ax.barh(f.industry,f.chargeoff_pct,color=BLUE,height=.62); [ax.text(v+.4,i,f"{v:.1f}",va="center",fontsize=8.5) for i,v in enumerate(f.chargeoff_pct)]; ax.grid(axis="y",visible=False); ax.set_xlabel("Loans charged off (%), approved FY2001-2008"); ax.set_title("Charge-off rates differ twofold between sectors"); save(fig,"02_sba_sector",S_SBA)
    fig, ax = plt.subplots(figsize=(7.4,2.5)); r=[T["term_leak"]["multiple_of_12"]["rate"]*100,T["term_leak"]["other"]["rate"]*100]; ax.barh(["Term is a multiple\nof 12 months","Any other term"],r,color=[GREY,ORANGE],height=.55); [ax.text(v+1,i,f"{v:.1f}%",va="center",fontweight="bold") for i,v in enumerate(r)]; ax.set_xlim(0,100); ax.grid(axis="y",visible=False); ax.set_xlabel("Charged off (%), approved FY2001-2008"); ax.set_title("The recorded loan term gives the outcome away, so it is not used"); save(fig,"03_term_leakage",S_SBA)
    fig, axs = plt.subplots(1,3,figsize=(10,3.1)); 
    for ax,(k,n,sc) in zip(axs,[("median_operating_margin","Median operating margin (%)",100),("median_current_ratio","Median current ratio",1),("share_loss_making","Share of firms making a loss (%)",100)]): ax.plot(y.year,y[k]*sc,color=BLUE); ax.set_title(n,fontsize=10); ax.set_xticks([2000,2006,2012,2018]); ax.set_ylim(0,None)
    fig.tight_layout(); save(fig,"04_us_trends",S_US)
    R2=R.sort_values("cohens_d"); fig, ax = plt.subplots(figsize=(7.4,4.2)); se=np.sqrt(1/R2.n_a+1/R2.n_b+R2.cohens_d**2/(2*(R2.n_a+R2.n_b))); ax.axvline(0,color="#999",lw=1); ax.errorbar(R2.cohens_d,R2.ratio,xerr=1.96*se,fmt="o",color=BLUE,ms=7,lw=2); ax.set_xlabel("Standardised difference, bankrupt minus surviving (Cohen's d, 95% CI)"); ax.set_title("One year ahead, profitability and debt separate the groups most"); save(fig,"05_distress_effect_sizes",S_PL+", 1-year horizon")
    A=pd.DataFrame(T["anova"]["means"],index=["m","lo","hi","n"]).T.sort_values("m"); fig, ax = plt.subplots(figsize=(7.4,3.4)); ax.errorbar(A.m,A.index,xerr=[A.m-A.lo,A.hi-A.m],fmt="o",color=BLUE,ms=7,lw=2); ax.set_xlabel("Current ratio, geometric mean with 95% CI, 2018"); ax.set_title("Typical liquidity depends heavily on industry"); save(fig,"06_industry_liquidity",S_US)
    print("statistics: done"); return T
if __name__ == "__main__": main()
