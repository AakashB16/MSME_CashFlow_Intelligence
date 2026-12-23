"""Module 6: (1) real completed trials of microcredit access, (2) sample sizes for the PROPOSED alerts trial. The proposed trial has no results and none are invented."""
import sys, numpy as np, pandas as pd, scipy.stats as st
from config import *; from plotting import *
sys.path.insert(0,str(EXPT)); from analyse_experiment import analyse, fit_effect, anova_icc
from statsmodels.stats.multitest import multipletests

def rct_data():
    d=pd.read_parquet(PROC/"rct_households.parquet"); d=d[d.treatment.notna()].copy(); d["unit_id"]=d.household_id; d["arm"]=np.where(d.treatment==1,"Microcredit access","Control"); k=d.to_usd_ppp_fortnight
    d["revenue_ppp"],d["expense_ppp"],d["profit_ppp"]=d.revenues_non_imputed*k,d.expenditures_non_imputed*k,d.profit_non_imputed*k
    both=d.revenues_non_imputed.notna()&d.expenditures_non_imputed.notna(); d["cash_shortfall"]=np.where(both,(d.expenditures_non_imputed>d.revenues_non_imputed).astype(float),np.nan)
    d["had_business"]=d.existingbusiness; return d

def pool(e,s):
    """DerSimonian-Laird random-effects mean with a Hartung-Knapp interval (suited to few studies)."""
    e,s=np.array(e),np.array(s); w=1/s**2; m=(w*e).sum()/w.sum(); Q=(w*(e-m)**2).sum(); k=len(e); t2=max(0,(Q-(k-1))/(w.sum()-(w**2).sum()/w.sum())); w=1/(s**2+t2); m=(w*e).sum()/w.sum(); se=np.sqrt((w*(e-m)**2).sum()/((k-1)*w.sum())); tc=st.t.ppf(.975,k-1)
    return dict(effect=m,se=se,ci=[m-tc*se,m+tc*se],p=float(2*st.t.sf(abs(m/se),k-1)),tau2=t2,i2=max(0,(Q-(k-1))/Q) if Q>0 else 0,studies=k)

def n_per_arm(p0,rel,alpha,power,m=1,icc=0,attrition=.15):
    p1=p0*(1-rel); z=st.norm.ppf(1-alpha/2)+st.norm.ppf(power); n=z**2*(p0*(1-p0)+p1*(1-p1))/(p0-p1)**2; return int(np.ceil(n*(1+(m-1)*icc)/(1-attrition)))
def n_up(p0,pp,alpha,power,attrition=.15): p1=p0+pp; z=st.norm.ppf(1-alpha/2)+st.norm.ppf(power); return int(np.ceil(z**2*(p0*(1-p0)+p1*(1-p1))/pp**2/(1-attrition)))
def power_of(n,p0,rel,alpha): p1=p0*(1-rel); return st.norm.cdf(abs(p0-p1)/np.sqrt((p0*(1-p0)+p1*(1-p1))/n)-st.norm.ppf(1-alpha/2))

def main():
    d=rct_data(); R=dict(countries=[],pooled={},published_check={}); biz=d[d.had_business==1]
    for pop,q in (("All households",d),("Business before the trial",biz)):
        for c,x in q.groupby("country"):
            for y in ("profit_ppp","revenue_ppp","expense_ppp","cash_shortfall"): e=fit_effect(x,y,"Microcredit access","Control",cluster="cluster_id"); R["countries"].append(dict(population=pop,country=c,outcome=y,**e))
    C=pd.DataFrame(R["countries"]); C["ci_low"]=[v[0] for v in C.ci]; C["ci_high"]=[v[1] for v in C.ci]; C.drop(columns="ci").to_csv(RESULTS/"rct_country_effects.csv",index=False)
    for (p,y),v in C.groupby(["population","outcome"]): R["pooled"][f"{p} | {y}"]=pool(v.effect,v.se)
    keys=list(R["pooled"]); 
    for k,h in zip(keys,multipletests([R["pooled"][k]["p"] for k in keys],method="holm")[1]): R["pooled"][k]["p_holm"]=float(h)
    # India in rupees: comparison with the published table, then the template end to end
    i=d[d.country=="India"].copy()
    for y in ("expenditures_non_imputed","profit_non_imputed"): R["published_check"][y]=fit_effect(i,y,"Microcredit access","Control",cluster="cluster_id")
    R["published_check"]["published"]=dict(expenses=dict(n=6685,control_mean=4055,effect=255,se=1056),profit=dict(n=6239,control_mean=745,effect=354,se=314),source="Banerjee et al. (2015), Table 3, estimates include area-level controls")
    ib=i[i.had_business==1]; cols=["unit_id","cluster_id","arm","cash_shortfall","profit_ppp","revenue_ppp"]; ib[cols].to_csv(EXPT/"example_input_india_rct.csv",index=False)
    R["india_template"]=analyse(ib,"Control",["cash_shortfall"],["profit_ppp","revenue_ppp"],cluster="cluster_id"); R["india_template"]["balance_had_business"]=fit_effect(i,"had_business","Microcredit access","Control",cluster="cluster_id")
    # ---- planning inputs taken from REAL control-group data ----
    ctl=ib[(ib.arm=="Control")&ib.cash_shortfall.notna()]; p0=ctl.cash_shortfall.mean(); icc=anova_icc(ctl.cash_shortfall,ctl.cluster_id); a=.05/4
    R["planning"]=dict(baseline_shortfall=p0,baseline_n=len(ctl),baseline_clusters=int(ctl.cluster_id.nunique()),icc=icc,alpha_family=.05,alpha_per_test=a,comparisons="2 treatment arms x 2 primary KPIs",attrition_assumed=.15,
        recommended=dict(power=.9,relative_reduction=.25,per_arm=n_per_arm(p0,.25,a,.9),total=3*n_per_arm(p0,.25,a,.9)))
    G=[dict(baseline=p0,relative_reduction=r,power=pw,alpha=a,design=lab,per_arm=n_per_arm(p0,r,a,pw,m,icc if m>1 else 0),total=3*n_per_arm(p0,r,a,pw,m,icc if m>1 else 0)) for r in (.15,.2,.25,.3,.4) for pw in (.8,.9) for lab,m in (("Firm-level randomisation",1),("Cluster randomisation, 20 firms each",20))]
    pd.DataFrame(G).to_csv(EXPT/"sample_size_shortage_incidence.csv",index=False)
    pd.DataFrame([dict(assumed_baseline_on_time_rate=b,increase_pp=100*pp,power=pw,alpha=a,per_arm=n_up(b,pp,a,pw),total=3*n_up(b,pp,a,pw)) for b in (.4,.5,.6,.7) for pp in (.05,.075,.1) for pw in (.8,.9)]).to_csv(EXPT/"sample_size_on_time_payment.csv",index=False)
    N=np.arange(100,6001,50); pc=pd.DataFrame([dict(per_arm_analysed=n,relative_reduction=r,power=power_of(n,p0,r,a)) for r in (.15,.25,.4) for n in N]); pc.to_csv(EXPT/"power_curve.csv",index=False)
    R["mde"]={str(n):float(next(r for r in np.arange(.01,.99,.005) if power_of(n,p0,r,a)>=.9)) for n in (500,1000,2000,4000)}
    save_json(R,"experiment_results.json")
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
    for k,(y,t,s) in enumerate([("profit_ppp","Business profit (USD PPP per fortnight)",1),("cash_shortfall","Cash-shortfall incidence (percentage points)",100)]):
        v=C[(C.population=="Business before the trial")&(C.outcome==y)].sort_values("country",ascending=False).reset_index(drop=True); P=R["pooled"][f"Business before the trial | {y}"]
        ax[k].errorbar(v.effect*s,v.index+1,xerr=[(v.effect-v.ci_low)*s,(v.ci_high-v.effect)*s],fmt="o",color=BLUE,ms=6); ax[k].errorbar([P["effect"]*s],[0],xerr=[[(P["effect"]-P["ci"][0])*s],[(P["ci"][1]-P["effect"])*s]],fmt="D",color=ORANGE,ms=8); ax[k].axvline(0,color="#999",lw=1); ax[k].set_yticks(range(8),["Pooled",*v.country]); ax[k].set_title(t,fontsize=10)
    fig.suptitle("Completed trials: effect of microcredit access is mostly imprecise",x=.01,ha="left",fontweight="bold",y=1.03); fig.tight_layout(); save(fig,"13_rct_effects",S_RCT+"; households with a business before the trial; 95% CI")
    fig,ax=plt.subplots(figsize=(7.4,3.6))
    for r,c in zip((.4,.25,.15),(AQUA,BLUE,ORANGE)): v=pc[pc.relative_reduction==r]; ax.plot(v.per_arm_analysed,v.power*100,color=c,label=f"{r:.0%} fewer shortages")
    ax.legend(loc="lower right")
    ax.axhline(90,color="#999",ls="--",lw=1); ax.set_ylim(0,102); ax.set_xlim(0,6000); ax.set_xlabel("MSMEs analysed per arm"); ax.set_ylabel("Power (%)"); ax.set_title("Detecting small effects needs thousands of firms per arm"); save(fig,"14_power_curve",f"analytic power; baseline {p0:.1%} from India RCT control group; two-sided alpha {a}")
    print("experiment: done")
if __name__=="__main__": main()
