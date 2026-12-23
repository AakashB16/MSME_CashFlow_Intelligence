"""Module 5: classification, regression, forecasting, segmentation and anomaly detection.
Three classification problems are kept apart because their outcomes differ: loan charge-off (SBA), bankruptcy next year (US), bankruptcy within one year (Poland)."""
import warnings, joblib, numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import *
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier, XGBRegressor, DMatrix
from config import *
warnings.filterwarnings("ignore", category=UserWarning)

class Clip(BaseEstimator, TransformerMixin):
    """Winsorise with quantiles learned on the training data only."""
    def __init__(self, lo=.01, hi=.99): self.lo, self.hi = lo, hi
    def fit(self, X, y=None): X = np.asarray(X, float); self.a_, self.b_ = np.nanquantile(X, self.lo, axis=0), np.nanquantile(X, self.hi, axis=0); self.n_features_in_=X.shape[1]; return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.a_, self.b_)
    def get_feature_names_out(self, f=None): return np.asarray(f, object)

def best_threshold(y, p):
    """Threshold that maximises F2 (recall weighted above precision) - chosen on validation data, never on test data."""
    pr, rc, t = precision_recall_curve(y, p); f2 = 5*pr*rc/np.maximum(4*pr+rc, 1e-12); return float(t[np.argmax(f2[:-1])])

def evaluate(y, p, thr, boot=200):
    y, p = np.asarray(y), np.asarray(p); h = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, h, labels=[0,1]).ravel(); rng = np.random.default_rng(SEED); A = []; P = []
    for _ in range(boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): A.append(roc_auc_score(y[i], p[i])); P.append(average_precision_score(y[i], p[i]))
    k = max(1, int(round(.1*len(y)))); top = np.argsort(-p, kind="stable")[:k]
    return dict(n=len(y), events=int(y.sum()), base_rate=y.mean(), roc_auc=roc_auc_score(y,p), roc_auc_ci=np.quantile(A,[.025,.975]), pr_auc=average_precision_score(y,p), pr_auc_ci=np.quantile(P,[.025,.975]), threshold=thr,
        accuracy=accuracy_score(y,h), always_no_accuracy=1-y.mean(), precision=precision_score(y,h,zero_division=0), recall=recall_score(y,h), f1=f1_score(y,h), specificity=tn/(tn+fp), brier=brier_score_loss(y,np.clip(p,0,1)), confusion=dict(tn=tn,fp=fp,fn=fn,tp=tp), alert_rate=h.mean(), top_decile_capture=y[top].sum()/y.sum(), top_decile_precision=y[top].mean())

def curves(name, model, y, p):
    f, t, _ = roc_curve(y, p); i = np.unique(np.linspace(0, len(f)-1, 200).astype(int)); pr, rc, _ = precision_recall_curve(y, p); j = np.unique(np.searchsorted(-rc, -np.linspace(1, 0, 201)).clip(0, len(pr)-1))
    return pd.concat([pd.DataFrame(dict(problem=name, model=model, curve="ROC", x=f[i], y=t[i])), pd.DataFrame(dict(problem=name, model=model, curve="Precision-recall", x=rc[j], y=pr[j]))])

CURVES, IMPORT, CALIB, PRED = [], [], [], []
def calibration(name, model, y, p):
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False); g = pd.DataFrame(dict(y=np.asarray(y), p=p, q=q)).groupby("q").agg(predicted=("p","mean"), observed=("y","mean"), n=("y","size")).reset_index(); g["decile"]=g.q+1; g["problem"]=name; g["model"]=model; return g.drop(columns="q")

def pre(num, cat, scale, native_nan=False, flags=True):
    steps = [("clip", Clip())] + ([] if native_nan and flags else [("imp", SimpleImputer(strategy="median", add_indicator=flags))]) + ([("sc", StandardScaler())] if scale else [])
    t = [("num", Pipeline(steps), num)]
    if cat: t.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200, sparse_output=False), cat))
    return ColumnTransformer(t)

def zoo(num, cat, n, flags=True):
    leaf = max(20, n//2000)
    return {"Logistic Regression": Pipeline([("pre",pre(num,cat,True,False,flags)),("m",LogisticRegression(C=.1, max_iter=2000))]),
     "Decision Tree": Pipeline([("pre",pre(num,cat,False,False,flags)),("m",DecisionTreeClassifier(max_depth=6, min_samples_leaf=leaf*2, random_state=SEED))]),
     "Random Forest": Pipeline([("pre",pre(num,cat,False,False,flags)),("m",RandomForestClassifier(300, min_samples_leaf=leaf//4+2, max_features="sqrt", max_samples=min(1.0, 60000/n) if n>60000 else None, n_jobs=-1, random_state=SEED))]),
     "XGBoost": Pipeline([("pre",pre(num,cat,False,True,flags)),("m",XGBClassifier(n_estimators=400, max_depth=4, learning_rate=.04, subsample=.8, colsample_bytree=.6, min_child_weight=5, reg_lambda=5, eval_metric="logloss", n_jobs=2, random_state=SEED))])}

def importance(name, model, fit, X, y, n=20000):
    if len(X) > n: X = X.sample(n, random_state=SEED); y = y.loc[X.index]
    r = permutation_importance(fit, X, y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
    return pd.DataFrame(dict(problem=name, model=model, feature=X.columns, auc_drop=r.importances_mean, sd=r.importances_std)).sort_values("auc_drop", ascending=False)

def temporal_problem(name, d, y, num, cat, tr, va, te, keep, budget=None):
    """Fit on the past, set the threshold on the next period, report once on the final period."""
    out = {}; fitted = {}; ytr, yva, yte = d.loc[tr,y], d.loc[va,y], d.loc[te,y]; X = num+cat
    for m, est in zoo(num, cat, int(tr.sum())).items():
        est.fit(d.loc[tr,X], ytr); pv, pt = est.predict_proba(d.loc[va,X])[:,1], est.predict_proba(d.loc[te,X])[:,1]; thr = float(np.quantile(pv, 1-budget)) if budget else best_threshold(yva, pv)
        out[m] = dict(validation_auc=roc_auc_score(yva,pv), validation_pr_auc=average_precision_score(yva,pv), test=evaluate(yte,pt,thr)); fitted[m] = est; CURVES.append(curves(name,m,yte,pt)); CALIB.append(calibration(name,m,yte,pt))
        PRED.append(d.loc[te,keep].assign(problem=name, model=m, actual=yte, score=pt, flagged=(pt>=thr).astype(int)))
        print(f"  {name} | {m}: val AUC {out[m]['validation_auc']:.3f} test AUC {out[m]['test']['roc_auc']:.3f} PR-AUC {out[m]['test']['pr_auc']:.3f}", flush=True)
    best = max(out, key=lambda k: out[k]["validation_auc"]); IMPORT.append(importance(name,best,fitted[best],d.loc[te,X],yte)); joblib.dump(fitted[best], MODELS/f"{name.lower().replace(' ','_')}_best.joblib", compress=3)
    return dict(best_by_validation=best, models=out, n_train=int(tr.sum()), events_train=int(ytr.sum()), n_validation=int(va.sum()), n_test=int(te.sum())), fitted

SBA_NUM = ["log_amount","log_staff","guarantee_share","is_franchise","same_state_bank"]; SBA_CAT = ["business_age","location","sector","state"]
def sba_model():
    s = pd.read_parquet(PROC/"sba_loans.parquet"); d = s[s.default_flag.notna()&s.approval_fy.between(2001,2008)&(s.gross_approved>0)].reset_index(drop=True); d["default_flag"]=d.default_flag.astype(int)
    d["log_amount"]=np.log(d.gross_approved); d["log_staff"]=np.log1p(d.employees.clip(0,500)); d[SBA_CAT]=d[SBA_CAT].astype(object).where(d[SBA_CAT].notna(),"Unknown")
    tr, va, te = d.approval_fy<=2005, d.approval_fy==2006, d.approval_fy>=2007
    r, fit = temporal_problem("SBA loan charge-off", d, "default_flag", SBA_NUM, SBA_CAT, tr, va, te, ["loan_id","approval_fy","sector","state","gross_approved","charged_off_amount"], budget=.20)   # F2 would flag ~95% of loans here, so alerts are capped at the 20% a review team might handle
    # reference 1: random split (optimistic: hides the change in default rates). reference 2: the same split WITH the leaking Term field
    a, b = train_test_split(d.index, test_size=.2, stratify=d.default_flag, random_state=SEED); ref = {}
    for lab, num in [("Without loan term",SBA_NUM),("With loan term (leaks outcome)",SBA_NUM+["term_months"])]:
        m = zoo(num,SBA_CAT,len(a))["XGBoost"].fit(d.loc[a,num+SBA_CAT], d.loc[a,"default_flag"]); p = m.predict_proba(d.loc[b,num+SBA_CAT])[:,1]; ref[lab]=dict(roc_auc=roc_auc_score(d.loc[b,"default_flag"],p), pr_auc=average_precision_score(d.loc[b,"default_flag"],p), accuracy=accuracy_score(d.loc[b,"default_flag"],p>=.5))
    r["random_split_reference"] = ref; r["base_rates"] = dict(train=d[tr].default_flag.mean(), validation=d[va].default_flag.mean(), test=d[te].default_flag.mean())
    b = r["best_by_validation"]; t = d[te].assign(p=fit[b].predict_proba(d.loc[te,SBA_NUM+SBA_CAT])[:,1]).sort_values("p",ascending=False); t["decile"]=np.arange(len(t))*10//len(t)+1
    g = t.groupby("decile").agg(loans=("p","size"), mean_score=("p","mean"), chargeoff_rate=("default_flag","mean"), charged_off_usd=("charged_off_amount","sum"), approved_usd=("gross_approved","sum")).reset_index(); g["share_of_losses"]=g.charged_off_usd/g.charged_off_usd.sum(); g["share_of_approvals"]=g.approved_usd/g.approved_usd.sum(); g.to_csv(RESULTS/"sba_risk_deciles.csv",index=False)
    k=int(.2*len(t)); L=t.charged_off_amount.sum(); e=t.assign(el=t.p*t.gross_approved).sort_values("el",ascending=False).head(k); q=t.head(k); z=t.sort_values("gross_approved",ascending=False).head(k)
    r["loss_capture_top20pct"]={n:dict(share_of_losses=v.charged_off_amount.sum()/L, share_of_approvals=v.gross_approved.sum()/t.gross_approved.sum(), chargeoff_rate=v.default_flag.mean()) for n,v in [("ranked by default risk",q),("ranked by expected loss (risk x amount)",e),("ranked by loan size only",z)]}
    return r

US_NUM = ["current_ratio","quick_ratio","wc_to_assets","debt_to_assets","negative_equity","ltd_to_assets","roa","ebit_to_assets","gross_margin","operating_margin","net_margin","re_to_assets","mv_to_liabilities","asset_turnover","ebitda_to_liabilities",
  "days_sales_outstanding","days_inventory","log_assets","revenue_growth","asset_growth","liabilities_growth","current_ratio_change","roa_change","debt_to_assets_change","roa_volatility_3y","loss_years_3y"]
def us_model():
    d = pd.read_parquet(PROC/"us_features.parquet"); tr, va, te = d.year<=2011, d.year.between(2012,2014), d.year>=2015
    r, fit = temporal_problem("US bankruptcy next year", d, "bankrupt_next_year", US_NUM, [], tr, va, te, ["firm_id","year","industry","size_band","current_ratio","debt_to_assets","roa","altman_z"])
    z = -d.altman_z; thr = best_threshold(d.loc[va,"bankrupt_next_year"], z[va]); e = evaluate(d.loc[te,"bankrupt_next_year"], z[te], thr); e["brier"]=None; r["altman_z_benchmark"]=e; CURVES.append(curves("US bankruptcy next year","Altman Z (1968)",d.loc[te,"bankrupt_next_year"],z[te]))
    p = fit[r["best_by_validation"]].predict_proba(d.loc[te,US_NUM])[:,1]; q = d[te].assign(p=p); r["by_size"] = {k:dict(n=len(v),events=int(v.bankrupt_next_year.sum()),roc_auc=roc_auc_score(v.bankrupt_next_year,v.p)) for k,v in q.groupby("size_band")}
    # market value does not exist for unlisted MSMEs, so the version that could transfer to them is measured separately
    nm=[f for f in US_NUM if f!="mv_to_liabilities"]; r["without_market_value"]={}
    for m in ("Logistic Regression","XGBoost"): e=zoo(nm,[],int(tr.sum()))[m].fit(d.loc[tr,nm],d.loc[tr,"bankrupt_next_year"]); pp=e.predict_proba(d.loc[te,nm])[:,1]; r["without_market_value"][m]=dict(roc_auc=roc_auc_score(d.loc[te,"bankrupt_next_year"],pp),pr_auc=average_precision_score(d.loc[te,"bankrupt_next_year"],pp))
    r["label_note"] = dict(rows_labelled_failed_in_source=int((d.eventual_status=="failed").sum()), rows_that_precede_filing=int(d.bankrupt_next_year.sum()))
    return r

PL_X = [f"X{i}" for i in range(1,65) if i != 24]   # X24 "gross profit (in 3 years)" has an ambiguous time reference, so it is excluded as a possible leak
def artefacts(d, y, gap=.05):
    """Variables whose missing rate differs by more than 5 points between classes (training rows only). Blank cells here reflect how the two groups were collected, not firm risk."""
    m=d[PL_X].isna(); g=(m[y==1].mean()-m[y==0].mean()).abs(); return list(g[g>gap].index)

def polish_model():
    a = pd.read_parquet(PROC/"polish_statements.parquet"); a = a[a.is_duplicate==0]; name="Polish bankruptcy within 1 year"; d = a[a.source_file==5].reset_index(drop=True); y=d.bankrupt
    itr, ite = train_test_split(d.index, test_size=.25, stratify=y, random_state=SEED); ALL=PL_X; drop=artefacts(d.loc[itr],y[itr]); PX=[c for c in ALL if c not in drop]; cv = StratifiedKFold(5, shuffle=True, random_state=SEED); out, fitted = {}, {}
    for m, est in zoo(PX,[],len(itr),False).items():
        o = cross_val_predict(est, d.loc[itr,PX], y[itr], cv=cv, method="predict_proba")[:,1]; est.fit(d.loc[itr,PX],y[itr]); p = est.predict_proba(d.loc[ite,PX])[:,1]; thr = best_threshold(y[itr],o)
        fold=[roc_auc_score(y[itr].iloc[v],o[v]) for _,v in cv.split(itr,y[itr])]; out[m]=dict(validation_auc=np.mean(fold), validation_auc_sd=np.std(fold,ddof=1), validation_pr_auc=average_precision_score(y[itr],o), test=evaluate(y[ite],p,thr)); fitted[m]=est; CURVES.append(curves(name,m,y[ite],p)); CALIB.append(calibration(name,m,y[ite],p))
        PRED.append(d.loc[ite,["statement_id","X1","X2","X4"]].assign(problem=name, model=m, actual=y[ite], score=p, flagged=(p>=thr).astype(int))); print(f"  {name} | {m}: CV AUC {np.mean(fold):.3f} test AUC {out[m]['test']['roc_auc']:.3f} PR-AUC {out[m]['test']['pr_auc']:.3f}", flush=True)
    best=max(out,key=lambda k:out[k]["validation_auc"]); IMPORT.append(importance(name,best,fitted[best],d.loc[ite,PX],y[ite])); joblib.dump(fitted[best], MODELS/"polish_bankruptcy_best.joblib", compress=3); hz=[]; art=[]
    for f in range(1,6):
        q=a[a.source_file==f].reset_index(drop=True); qx=[c for c in PL_X if c not in artefacts(q,q.bankrupt)]
        for m in ("Logistic Regression","XGBoost"):
            for lab,cols,fl in (("Artefact-controlled",qx,False),("As published",PL_X,True)):
                s=[]
                for i,j in cv.split(q,q.bankrupt): e=clone(zoo(cols,[],len(i),fl)[m]).fit(q.loc[i,cols],q.bankrupt[i]); s.append(roc_auc_score(q.bankrupt[j],e.predict_proba(q.loc[j,cols])[:,1]))
                hz.append(dict(horizon_years=6-f, model=m, version=lab, auc=np.mean(s), sd=np.std(s,ddof=1), n=len(q), bankrupt=int(q.bankrupt.sum())))
        F=q[PL_X].isna().astype(int); s=[roc_auc_score(q.bankrupt[j],LogisticRegression(max_iter=1000).fit(F.iloc[i],q.bankrupt[i]).predict_proba(F.iloc[j])[:,1]) for i,j in cv.split(q,q.bankrupt)]
        art.append(dict(horizon_years=6-f, auc_from_blank_cells_only=np.mean(s), x27_missing_bankrupt=q.X27.isna()[q.bankrupt==1].mean(), x27_missing_surviving=q.X27.isna()[q.bankrupt==0].mean()))
    pd.DataFrame(hz).to_csv(RESULTS/"polish_horizon.csv", index=False)
    e=zoo(ALL,[],len(itr))["XGBoost"].fit(d.loc[itr,ALL],y[itr]); pub=roc_auc_score(y[ite],e.predict_proba(d.loc[ite,ALL])[:,1])
    core=["X1","X2","X4","X46","X6","X42","X62","X29","X9","X44"]; o=cross_val_predict(zoo(core,[],len(d),False)["Logistic Regression"], d[core], y, cv=cv, method="predict_proba")[:,1]
    return dict(best_by_validation=best, models=out, n_train=len(itr), events_train=int(y[itr].sum()), n_test=len(ite), horizon=hz, artefact_check=art, excluded_variables=drop, as_published_xgboost_test_auc=pub, ten_ratio_logit_cv_auc=roc_auc_score(y,o), ten_ratios=core)

def regression():
    d=pd.read_parquet(PROC/"us_features.parquet"); R={}
    for t, base in [("roa_next","roa"),("current_ratio_next","current_ratio")]:
        q=d[d[t].notna()]; tr,te=q.year<=2013,q.year>=2014; lo,hi=q.loc[tr,t].quantile([.01,.99]); ytr,yte=q.loc[tr,t].clip(lo,hi),q.loc[te,t].clip(lo,hi); M={"Persistence (this year's value)":q.loc[te,base].clip(lo,hi).values}
        for m,e in {"Linear Regression":LinearRegression(),"Random Forest":RandomForestRegressor(200,min_samples_leaf=10,max_features=.4,max_samples=.5,n_jobs=-1,random_state=SEED)}.items(): M[m]=Pipeline([("pre",pre(US_NUM,[],m[0]=="L")),("m",e)]).fit(q.loc[tr,US_NUM],ytr).predict(q.loc[te,US_NUM])
        M["XGBoost"]=Pipeline([("pre",pre(US_NUM,[],False,True)),("m",XGBRegressor(n_estimators=400,max_depth=4,learning_rate=.04,subsample=.8,colsample_bytree=.6,reg_lambda=5,n_jobs=2,random_state=SEED))]).fit(q.loc[tr,US_NUM],ytr).predict(q.loc[te,US_NUM])
        R[t]=dict(n_train=int(tr.sum()),n_test=int(te.sum()),target_clip=[lo,hi],models={k:dict(mae=mean_absolute_error(yte,v),rmse=root_mean_squared_error(yte,v),r2=r2_score(yte,v)) for k,v in M.items()})
    return R

def forecast():
    """Rolling-origin weekly forecasts of net billings: each week is predicted from earlier weeks only, then added to the history."""
    w=pd.read_parquet(PROC/"retailer_weekly.parquet"); y=w.net_billings.values; n=len(y); wk=w.week_ending.dt.isocalendar().week.values.astype(float); start=64; out=[]
    F=lambda o,t: [y[o],y[o-1],y[o-3:o+1].mean(),y[o-7:o+1].mean(),np.sin(2*np.pi*wk[t]/52),np.cos(2*np.pi*wk[t]/52)]
    for h in (1,4):
        for t in range(start,n):
            o=t-h; idx=[k for k in range(7+h,o+1)]; X=np.array([F(k-h,k) for k in idx]); Y=y[idx]; x=np.array([F(o,t)])
            P={"Last week":y[o],"4-week average":y[o-3:o+1].mean(),"Same week last year":y[t-52]}
            P["Linear Regression"]=make_pipeline(StandardScaler(),LinearRegression()).fit(X,Y).predict(x)[0]; P["Random Forest"]=RandomForestRegressor(200,min_samples_leaf=3,random_state=SEED,n_jobs=-1).fit(X,Y).predict(x)[0]
            P["XGBoost"]=float(XGBRegressor(n_estimators=120,max_depth=2,learning_rate=.05,reg_lambda=5,n_jobs=1,random_state=SEED).fit(X,Y).predict(x)[0])
            out+=[dict(horizon_weeks=h,week_ending=w.week_ending[t],model=m,actual=y[t],forecast=v) for m,v in P.items()]
    f=pd.DataFrame(out); f.to_csv(RESULTS/"retailer_forecasts.csv",index=False); g=[]
    for (h,m),v in f.groupby(["horizon_weeks","model"]): g.append(dict(horizon_weeks=h,model=m,n=len(v),mae=mean_absolute_error(v.actual,v.forecast),rmse=root_mean_squared_error(v.actual,v.forecast),r2=r2_score(v.actual,v.forecast),wape=(v.actual-v.forecast).abs().sum()/v.actual.sum()))
    return g

SEG=["current_ratio","debt_to_assets","roa","operating_margin","asset_turnover","revenue_growth","days_sales_outstanding","log_assets"]
def segment():
    d=pd.read_parquet(PROC/"us_features.parquet"); q=d[d.year>=2015].sort_values("year").groupby("firm_id").tail(1).dropna(subset=SEG).reset_index(drop=True); X=q[SEG].copy()
    for k in SEG: X[k]=winsor(X[k],.02,.98)
    Z=StandardScaler().fit_transform(X); rng=np.random.default_rng(SEED); i=rng.choice(len(Z),min(3000,len(Z)),replace=False); S=[]
    for k in range(2,9): S+= [dict(method="K-Means",k=k,silhouette=silhouette_score(Z,KMeans(k,n_init=10,random_state=SEED).fit_predict(Z))),dict(method="Hierarchical (Ward)",k=k,silhouette=silhouette_score(Z[i],AgglomerativeClustering(k).fit_predict(Z[i])))]
    S=pd.DataFrame(S); S.to_csv(RESULTS/"clustering_silhouette.csv",index=False); K=3; km=KMeans(K,n_init=20,random_state=SEED).fit(Z); q["segment"]=km.labels_; ari=adjusted_rand_score(km.labels_[i],AgglomerativeClustering(K).fit_predict(Z[i]))
    prof=q.groupby("segment").agg(firms=("firm_id","size"),**{k:(k,"median") for k in SEG},bankrupt_next_year=("bankrupt_next_year","mean"),loss_making=("net_income",lambda v:(v<0).mean())).reset_index().sort_values("roa").reset_index(drop=True); prof.to_csv(RESULTS/"clustering_profile.csv",index=False); q[["firm_id","year","industry","segment","bankrupt_next_year"]+SEG].to_parquet(PROC/"us_segments.parquet",index=False)
    return dict(n=len(q),k_used=K,silhouette_at_k=float(S[(S.method=="K-Means")&(S.k==K)].silhouette.iloc[0]),best_k=int(S[S.method=="K-Means"].sort_values("silhouette").k.iloc[-1]),best_silhouette=float(S[S.method=="K-Means"].silhouette.max()),agreement_ari=ari)

def anomalies():
    d=pd.read_parquet(PROC/"us_features.parquet"); F=["current_ratio","debt_to_assets","roa","operating_margin","asset_turnover","re_to_assets","days_sales_outstanding","days_inventory"]; a,b=d[d.year<=2011],d[d.year>=2012].copy()
    med=a[F].median(); mad=(a[F]-med).abs().median()*1.4826; iso=Pipeline([("i",SimpleImputer(strategy="median")),("m",IsolationForest(n_estimators=300,contamination=.05,random_state=SEED,n_jobs=-1))]).fit(a[F])
    b["iso_score"]=-iso.score_samples(b[F]); b["iso_flag"]=(iso.predict(b[F])==-1).astype(int); Rz=((b[F]-med)/mad).abs(); cut=((a[F]-med)/mad).abs().max(axis=1).quantile(.95); b["robust_z_flag"]=(Rz.max(axis=1)>cut).astype(int); joblib.dump(iso,MODELS/"isolation_forest.joblib",compress=3)
    b[["firm_id","year","industry","size_band","iso_score","iso_flag","robust_z_flag","bankrupt_next_year"]+F].to_parquet(PROC/"us_anomalies.parquet",index=False); base=b.bankrupt_next_year.mean()
    return dict(n=len(b),base_rate=base,flags={k:dict(flagged=int(b[k].sum()),share=b[k].mean(),bankrupt_rate=b[b[k]==1].bankrupt_next_year.mean(),lift=b[b[k]==1].bankrupt_next_year.mean()/base,recall=b[b[k]==1].bankrupt_next_year.sum()/b.bankrupt_next_year.sum()) for k in ("iso_flag","robust_z_flag")},both=int(((b.iso_flag==1)&(b.robust_z_flag==1)).sum()))

def main():
    M=dict(sba=sba_model(),us=us_model(),polish=polish_model()); M["regression"]=regression(); M["forecast"]=forecast(); M["segmentation"]=segment(); M["anomaly"]=anomalies(); save_json(M,"ml_results.json")
    pd.concat(CURVES).to_csv(RESULTS/"ml_curves.csv",index=False); pd.concat(IMPORT).to_csv(RESULTS/"ml_importance.csv",index=False); pd.concat(CALIB).to_csv(RESULTS/"ml_calibration.csv",index=False); pd.concat(PRED).to_parquet(PROC/"ml_test_predictions.parquet",index=False); print("models: done")
if __name__=="__main__":
    import ml_models; ml_models.main()   # imported so saved models can be loaded from other scripts
