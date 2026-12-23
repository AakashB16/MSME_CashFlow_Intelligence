"""Interactive HTML companion to the Tableau workbook: same tables, same four dashboards, no Tableau needed."""
import json, pandas as pd, numpy as np
from plotly.offline import get_plotlyjs
from config import *
t=lambda n: pd.read_csv(TAB/f"{n}.csv", low_memory=False)
def health():
    h=t("financial_health"); out={}
    for i in ["All industries",*sorted(h.industry.unique())]:
        for z in ["All sizes",*sorted(h.size_band.unique())]:
            q=h[((h.industry==i)|(i[:3]=="All"))&((h.size_band==z)|(z[:3]=="All"))]
            if len(q)<30: continue
            y=q.groupby("year").agg(n=("firm_id","size"),sales=("net_sales","median"),margin=("operating_margin","median"),cr=("current_ratio","median"),da=("debt_to_assets","median"),loss=("net_margin",lambda s:(s<0).mean())); y=y[y.n>=5]; cnt,ed=np.histogram(q.current_ratio.clip(0,8),bins=np.arange(0,8.5,.5))
            g=q.groupby("industry").agg(cr=("current_ratio","median"),da=("debt_to_assets","median"),n=("firm_id","size")); out[f"{i}|{z}"]=dict(firms=int(q.firm_id.nunique()),rows=len(q),year=y.index.tolist(),**{k:y[k].round(4).tolist() for k in ("sales","margin","cr","da","loss")},ind=g.index.tolist(),icr=g.cr.round(3).tolist(),ida=g.da.round(3).tolist(),hist=cnt.tolist(),bins=ed[:-1].tolist())
    return out
def main():
    s=t("sba_loans_summary"); a=s.groupby(["sector","approval_fy"])[["loans","charged_off_loans"]].sum().reset_index(); b=s.groupby("approval_fy")[["loans","charged_off_loans"]].sum().reset_index().assign(sector="All sectors"); a=pd.concat([b,a[a.loans>=100]]); a["rate"]=a.charged_off_loans/a.loans*100
    r=t("risk_scores"); dec=r.groupby(["problem","risk_decile"]).actual.agg(["mean","size","sum"]).reset_index(); bands=r.groupby(["problem","risk_band"]).actual.agg(["mean","size"]).reset_index(); hist=[]
    for p,q in r.groupby("problem"):
        for v in (0,1): c,e=np.histogram(q[q.actual==v].score,bins=np.linspace(0,1,41)); hist.append(dict(problem=p,actual=v,x=e[:-1].round(3).tolist(),y=(c/c.sum()*100).round(3).tolist()))
    rec=lambda d: json.loads(d.to_json(orient="records")); M=load_json("ml_results.json"); X=load_json("experiment_results.json"); key={"SBA loan charge-off":"sba","US bankruptcy next year":"us","Polish bankruptcy within 1 year":"polish"}
    D=dict(health=health(),sba={k:dict(x=v.approval_fy.tolist(),y=v.rate.round(2).tolist()) for k,v in a.groupby("sector")},sba_loans=int(s.loans.sum()),dec=rec(dec),bands=rec(bands),ind=rec(t("distress_indicators")),imp=rec(t("feature_importance")),met=rec(t("model_metrics")),conf=rec(t("confusion_matrix")),curves=rec(t("model_curves").round(4)),cal=rec(t("calibration").round(4)),hist=hist,design=rec(t("experiment_design")),power=rec(t("power_curve").round(4)),ss=rec(t("sample_size")),rct=rec(t("completed_trials")),best={k:M[v]["best_by_validation"] for k,v in key.items()},pooled=X["pooled"])
    html=(ROOT/"src/preview_template.html").read_text(encoding="utf-8").replace("/*DATA*/",json.dumps(D,separators=(",",":")).replace("</","<\\/")).replace("/*PLOTLY*/",get_plotlyjs()); p=DASH/"dashboard_preview.html"; p.write_text(html,encoding="utf-8"); print(f"preview: {p.stat().st_size/1e6:.1f} MB")
if __name__=="__main__": main()
