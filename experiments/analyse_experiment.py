#!/usr/bin/env python3
"""Reusable analysis for a randomised experiment. It contains NO data and never generates any: it stops if a required column is missing.

  python experiments/analyse_experiment.py --data results.csv --control "Control" --binary shortage --continuous profit --covariates had_business --out report.json

Required columns: unit_id, arm. Optional: cluster_id (randomisation cluster), period (repeated measurements), any covariates measured BEFORE randomisation."""
import argparse, json, sys
import numpy as np, pandas as pd, scipy.stats as st, statsmodels.formula.api as smf, statsmodels.api as sm
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
from statsmodels.stats.multitest import multipletests

def anova_icc(y, g):
    """One-way ANOVA estimator of the intra-cluster correlation, floored at 0."""
    d = pd.DataFrame(dict(y=np.asarray(y,float), g=np.asarray(g))).dropna(); k = d.groupby("g").y.agg(["size","mean"]); n, G = len(d), len(k)
    if G in (0,1) or n == G: return np.nan
    msb = (k["size"]*(k["mean"]-d.y.mean())**2).sum()/(G-1); msw = ((d.y-d.g.map(k["mean"]))**2).sum()/(n-G); n0 = (n-(k["size"]**2).sum()/n)/(G-1)
    return float(max(0, (msb-msw)/(msb+(n0-1)*msw)))

def fit_effect(d, y, arm, control, covs=(), cluster=None):
    """Difference in means from a regression of y on treatment; covariates centred and interacted (Lin 2013); clustered or HC2 errors, t(G-1) reference."""
    q = d[d.arm.isin([arm,control])][[y,"arm"]+list(covs)+([cluster] if cluster else [])].dropna().copy(); q["t_"]=(q.arm==arm).astype(int); rhs="t_"
    for i,c in enumerate(covs): q[f"c{i}"]=q[c].astype(float)-q[c].astype(float).mean(); rhs+=f" + c{i} + t_:c{i}"
    m = smf.ols(f"Q('{y}') ~ {rhs}", q); clustered = cluster is not None and q[cluster].nunique() < len(q)
    f = m.fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(q[cluster])[0])) if clustered else m.fit(cov_type="HC2"); G = q[cluster].nunique() if clustered else None
    df = (G-1) if clustered else len(q)-len(f.params); b, s = f.params["t_"], f.bse["t_"]; tc = st.t.ppf(.975, df); mc = q.loc[q.t_==0,y].mean()
    return dict(n=len(q), clusters=G, control_mean=mc, effect=b, se=s, ci=[b-tc*s,b+tc*s], p=float(2*st.t.sf(abs(b/s),df)), relative_effect=(b/mc if mc else None), errors="cluster-robust" if clustered else "HC2 robust")

def analyse(d, control, binary=(), continuous=(), covariates=(), cluster=None, expected_ratio=None, alpha=.05):
    need = ["unit_id","arm",*binary,*continuous,*covariates]+([cluster] if cluster else []); miss=[c for c in need if c not in d]
    if miss: raise SystemExit(f"Cannot analyse: required columns missing: {miss}")
    if control not in set(d.arm): raise SystemExit(f"Control arm '{control}' not found in {sorted(set(d.arm))}")
    if d.arm.nunique() < 2: raise SystemExit("At least two arms are needed")
    arms=[a for a in sorted(d.arm.unique()) if a!=control]; R=dict(arms=d.arm.value_counts().to_dict(), alpha=alpha, checks={}, results=[], omnibus={}); u=d.drop_duplicates("unit_id")
    if expected_ratio is not None:   # sample-ratio mismatch; use only when units were randomised individually at a known ratio
        o=u.arm.value_counts().reindex(expected_ratio.keys()).fillna(0); e=np.array(list(expected_ratio.values()),float); e=e/e.sum()*o.sum(); R["checks"]["sample_ratio_p"]=float(st.chisquare(o,e).pvalue)
    R["checks"]["balance"]=[dict(covariate=c,arm=a,**{k:v for k,v in fit_effect(u,c,a,control,cluster=cluster).items() if k in("control_mean","effect","p")}) for c in covariates for a in arms]
    R["checks"]["outcome_missing_by_arm"]={y:d.groupby("arm")[y].apply(lambda s:float(s.isna().mean())).to_dict() for y in [*binary,*continuous]}
    for y in [*binary,*continuous]:
        kind="binary" if y in binary else "continuous"; g=[d[d.arm==a][y].dropna() for a in [control,*arms]]
        if len(arms)>1 or kind=="binary":
            if kind=="binary": c,p,dof,_=st.chi2_contingency([[x.sum() for x in g],[len(x)-x.sum() for x in g]],correction=False); R["omnibus"][y]=dict(test="chi-square",statistic=c,df=dof,p=p)
            else: F=st.f_oneway(*g); R["omnibus"][y]=dict(test="ANOVA",statistic=F.statistic,p=F.pvalue)
        for a,x in zip(arms,g[1:]):
            r=dict(outcome=y,kind=kind,arm=a,versus=control)
            if kind=="binary": z,p=proportions_ztest([x.sum(),g[0].sum()],[len(x),len(g[0])]); lo,hi=confint_proportions_2indep(x.sum(),len(x),g[0].sum(),len(g[0])); r["unclustered_test"]=dict(test="two-proportion z",statistic=z,p=p,ci=[lo,hi])
            else: t=st.ttest_ind(x,g[0],equal_var=False); ci=t.confidence_interval(); r["unclustered_test"]=dict(test="Welch t",statistic=t.statistic,p=t.pvalue,ci=[ci.low,ci.high])
            r["primary_estimate"]=fit_effect(d,y,a,control,cluster=cluster); r["adjusted_estimate"]=fit_effect(d,y,a,control,covariates,cluster) if covariates else None
            if cluster: r["icc"]=anova_icc(pd.concat([x,g[0]]).values-np.r_[np.full(len(x),x.mean()),np.full(len(g[0]),g[0].mean())], pd.concat([d.loc[x.index,cluster],d.loc[g[0].index,cluster]]).values)
            if "period" in d and d.period.nunique()>1:
                q=d[d.arm.isin([a,control])].dropna(subset=[y]).copy(); q["t_"]=(q.arm==a).astype(int); f=smf.gee(f"Q('{y}') ~ t_ + C(period)",groups=cluster or "unit_id",data=q,family=sm.families.Binomial() if kind=="binary" else sm.families.Gaussian(),cov_struct=sm.cov_struct.Exchangeable()).fit(); r["repeated_measures_gee"]=dict(coef=float(f.params["t_"]),p=float(f.pvalues["t_"]),scale="log-odds" if kind=="binary" else "outcome units")
            R["results"].append(r)
    ph=multipletests([r["primary_estimate"]["p"] for r in R["results"]],alpha=alpha,method="holm")[1]
    for r,p in zip(R["results"],ph): r["p_holm"]=float(p); r["significant_after_correction"]=bool(p<alpha)
    return R

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("--data",required=True); a.add_argument("--control",required=True); a.add_argument("--binary",nargs="*",default=[]); a.add_argument("--continuous",nargs="*",default=[]); a.add_argument("--covariates",nargs="*",default=[]); a.add_argument("--cluster"); a.add_argument("--out"); x=a.parse_args()
    r=analyse(pd.read_csv(x.data),x.control,x.binary,x.continuous,x.covariates,x.cluster); s=json.dumps(r,indent=1,default=lambda v: bool(v) if isinstance(v,np.bool_) else float(v)); (open(x.out,"w").write(s) if x.out else print(s))
