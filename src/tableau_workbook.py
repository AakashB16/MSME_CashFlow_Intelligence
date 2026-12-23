"""Module 8: write a packaged Tableau workbook (.twbx) with four dashboards, and validate it against Tableau's official XSD when that file is available.
Tableau itself is not needed to run this; the result must still be opened once in Tableau 2026.1 or later to confirm rendering."""
import uuid, zipfile, sys
import pandas as pd
from lxml import etree as E
from config import *
NS="http://www.tableausoftware.com/xml/user"; HY="Data/msme_dashboards.hyper"
R=__import__("random").Random(SEED); uid=lambda: "{"+str(uuid.UUID(int=R.getrandbits(128),version=4)).upper()+"}"
def el(p,tag,text=None,**a):
    e=E.SubElement(p,tag) if p is not None else E.Element(tag)
    for k,v in a.items(): e.set(k.rstrip("_").replace("__","-"),str(v))
    if text is not None: e.text=text
    return e
TYPE=lambda s: "integer" if pd.api.types.is_integer_dtype(s) else "real" if pd.api.types.is_float_dtype(s) else "string"
# calculated fields per table: name -> (caption, datatype, formula)
CALC={"sba_loans_summary":{"calc_rate":("Charge-off rate","real","SUM([charged_off_loans]) / SUM([loans])"),"calc_loss":("Loss share of approvals","real","SUM([charged_off_usd]) / SUM([approved_usd])")},
 "financial_health":{"calc_firms":("Number of businesses","integer","COUNTD([firm_id])"),"calc_loss":("Share making a loss","real","AVG(IIF([net_margin] < 0, 1.0, 0.0))"),"calc_band":("Liquidity band","string","IF [current_ratio] < 1 THEN 'Below 1.0' ELSEIF [current_ratio] < 1.5 THEN '1.0 to 1.5' ELSE 'Above 1.5' END"),"calc_z":("Altman zone","string","IF [altman_z] < 1.81 THEN 'Distress' ELSEIF [altman_z] <= 2.99 THEN 'Grey' ELSE 'Safe' END")},
 "risk_scores":{"calc_hit":("Observed failure rate","real","AVG(FLOAT([actual]))"),"calc_n":("Entities scored","integer","COUNT([entity_id])")},
 "completed_trials":{"calc_sig":("CI excludes zero","string","IF [ci_low] > 0 OR [ci_high] < 0 THEN 'Yes' ELSE 'No' END")}}
SPECIAL_AGG={"calc_rate","calc_loss","calc_firms","calc_hit","calc_n"}
class Book:
    def __init__(s): s.tables={p.stem:pd.read_csv(p,nrows=2000) for p in sorted(TAB.glob("*.csv"))}; s.sheets=[]; s.dash=[]
    def ds(s,t): return "federated."+t.replace("_","")+"0000001"
    def datasource(s,parent,t):
        d=el(parent,"datasource",caption=t.replace("_"," ").capitalize(),inline="true",name=s.ds(t),version="18.1"); c=el(d,"connection",class_="federated"); nc=el(el(c,"named-connections"),"named-connection",caption="msme_dashboards",name="hyper."+t.replace("_",""))
        el(nc,"connection",class_="hyper",dbname=HY,authentication="auth-none",author__locale="en_US",default__settings="yes",schema="Extract",sslmode="",tablename=t,username="tableau_internal_user"); el(c,"relation",connection="hyper."+t.replace("_",""),name=t,table=f"[Extract].[{t}]",type="table"); el(d,"aliases",enabled="yes")
        for col in s.tables[t].columns: s.column(d,t,col)
        for k in CALC.get(t,{}): s.column(d,t,k)
    def column(s,p,t,c):
        k=CALC.get(t,{}).get(c)
        if k:
            m=k[1]!="string"; e=el(p,"column",caption=k[0],datatype=k[1],name=f"[{c}]",role="measure" if m else "dimension",type="quantitative" if m else "nominal"); el(e,"calculation",class_="tableau",formula=k[2]); return
        ty=TYPE(s.tables[t][c]); dim=ty=="string" or c in("year","approval_fy","risk_decile","decile","importance_rank","point_order"); el(p,"column",caption=c.replace("_"," ").capitalize(),datatype=ty,name=f"[{c}]",role="dimension" if dim else "measure",type="nominal" if ty=="string" else "ordinal" if dim else "quantitative")
    def inst(s,t,f):
        """'dim', 'avg:col', 'sum:col', 'med:col', 'min:col', 'usr:calc', 'cont:col' -> (column, derivation, instance name, type)"""
        if ":" not in f: ty=TYPE(s.tables[t][f]) if f in s.tables[t] else "string"; return f,"None",f"[none:{f}:{'nk' if ty=='string' else 'ok'}]","nominal" if ty=="string" else "ordinal"
        a,c=f.split(":"); n={"avg":"Avg","sum":"Sum","med":"Median","min":"Min","usr":"User","cont":"None"}[a]; return c,n,f"[{'none' if a=='cont' else a}:{c}:qk]","quantitative"
    def sheet(s,name,t,rows,cols,mark,color=None,label=None,filters=(),order=None,title=None,size=None,detail=None):
        s.sheets.append(dict(name=name,t=t,rows=rows,cols=cols,mark=mark,color=color,label=label,filters=filters,title=title or name,detail=detail,order=order))
    def build_sheet(s,p,q):
        t=q["t"]; D=s.ds(t); w=el(p,"worksheet",name=q["name"]); lo=el(el(el(w,"layout-options"),"title"),"formatted-text"); el(lo,"run",q["title"],bold="true",fontsize="11"); tb=el(w,"table"); v=el(tb,"view"); el(el(v,"datasources"),"datasource",caption=t.replace("_"," ").capitalize(),name=D)
        dep=el(v,"datasource-dependencies",datasource=D); F=[*q["rows"],*q["cols"],*[x for x in(q["color"],q["label"],q["detail"],q["order"]) if x],*[f[0] for f in q["filters"]]]; I={f:s.inst(t,f) for f in dict.fromkeys(F)}; base=dict.fromkeys(i[0] for i in I.values())
        for c in list(base):   # calculated fields also need the columns they reference
            for r in __import__("re").findall(r"\[(\w+)\]",CALC.get(t,{}).get(c,("","",""))[2]): base[r]=None
        for c in base: s.column(dep,t,c)
        for c,d,n,ty in dict.fromkeys(I.values()): el(dep,"column-instance",column=f"[{c}]",derivation=d,name=n,pivot="key",type=ty)
        for f,val in q["filters"]:
            col=f"[{D}].{I[f][2]}"; x=el(v,"filter",class_="categorical",column=col)
            if val is None: g=el(x,"groupfilter",function="level-members",level=I[f][2])
            else: g=el(x,"groupfilter",function="member",level=I[f][2],member=f'"{val}"'); 
            g.set(f"{{{NS}}}ui-enumeration","all" if val is None else "inclusive"); g.set(f"{{{NS}}}ui-marker","enumerate")
        if q["order"]:
            dim=next(f for f in q["rows"] if ":" not in f); el(v,"computed-sort",column=f"[{D}].{I[dim][2]}",direction="DESC",using=f"[{D}].{I[q['order']][2]}")
        if q["filters"]:
            sl=el(v,"slices"); [el(sl,"column",f"[{D}].{I[f][2]}") for f,_ in q["filters"]]
        el(v,"aggregation",value="true"); el(tb,"style"); pn=el(el(tb,"panes"),"pane",selection__relaxation__option="selection-relaxation-allow"); el(el(pn,"view"),"breakdown",value="auto"); el(pn,"mark",class_=q["mark"])
        if q["color"] or q["label"] or q["detail"]:
            en=el(pn,"encodings")
            for k,tag in(("color","color"),("detail","lod"),("label","text")):
                if q[k]: el(en,tag,column=f"[{D}].{I[q[k]][2]}")
        if q["label"]: el(el(el(pn,"style"),"style-rule",element="mark"),"format",attr="mark-labels-show",value="true")
        sh=lambda L:(lambda z: z[0] if len(z)==1 else "("+" / ".join(z)+")")([f"[{D}].{I[f][2]}" for f in L]) if L else ""
        el(tb,"rows",sh(q["rows"])); el(tb,"cols",sh(q["cols"])); el(w,"simple-id",uuid=uid())
    def build_dash(s,p,name,head,sub,grid,filters):
        d=el(p,"dashboard",name=name); el(d,"style"); el(d,"size",maxheight="900",maxwidth="1400",minheight="900",minwidth="1400"); z=el(el(d,"zones"),"zone",h=100000,w=100000,x=0,y=0,id=2,type__v2="layout-basic"); n=[3]; used=[]
        def zone(**a): a["id"]=n[0]; n[0]+=1; return el(z,"zone",**a)
        tx=el(zone(h=9000,w=98000,x=1000,y=800,type__v2="text"),"formatted-text"); el(tx,"run",head,bold="true",fontsize="18"); el(tx,"run","\n"+sub,fontsize="10",fontcolor="#666666")
        wsum=82000 if filters else 98000; H=88500; nr=len(grid)
        for i,row in enumerate(grid):
            for j,sh in enumerate(row): zone(h=H//nr,w=wsum//len(row),x=1000+j*(wsum//len(row)),y=10500+i*(H//nr),name=sh); used.append(sh)
        for i,(sh,f) in enumerate(filters): q=next(x for x in s.sheets if x["name"]==sh); zone(h=11000,w=15500,x=83500,y=10500+i*11500,name=sh,type__v2="filter",mode="checkdropdown",param=f"[{s.ds(q['t'])}].{s.inst(q['t'],f)[2]}")
        el(d,"simple-id",uuid=uid()); s.dash.append((name,used))
    def write(s,layout,out):
        w=E.Element("workbook",nsmap={"user":NS}); [w.set(k,v) for k,v in {"original-version":"26.1","source-build":"0.0.0 (0000.0.0.0)","source-platform":"win","version":"26.1"}.items()]
        el(el(w,"document-format-change-manifest"),"ManifestByVersion"); D=el(w,"datasources"); [s.datasource(D,t) for t in dict.fromkeys(q["t"] for q in s.sheets)]
        W=el(w,"worksheets"); [s.build_sheet(W,q) for q in s.sheets]; B=el(w,"dashboards"); [s.build_dash(B,*l) for l in layout]; N=el(w,"windows",source__height="30")
        for name,used in s.dash: x=el(N,"window",class_="dashboard",name=name,maximized="true" if name==s.dash[0][0] else "false"); vp=el(x,"viewpoints"); [el(el(vp,"viewpoint",name=u),"zoom",type="entire-view") for u in used]; el(x,"active",id="-1"); el(x,"simple-id",uuid=uid())
        for q in s.sheets:
            x=el(N,"window",class_="worksheet",name=q["name"]); c=el(x,"cards")
            for e,cards in(("left",("pages","filters","marks")),("top",("columns","rows","title"))):
                g=el(c,"edge",name=e); [el(el(g,"strip",size="31" if e=="top" else "160"),"card",type=k) for k in cards]
            el(x,"simple-id",uuid=uid())
        xml=E.tostring(w,xml_declaration=True,encoding="utf-8",pretty_print=True); twb=out.with_suffix(".twb"); 
        with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z: z.writestr(twb.name,xml); z.write(TAB/"msme_dashboards.hyper",HY)
        return w

def main():
    b=Book(); S=b.sheet; H="financial_health"
    S("Businesses analysed",H,[],[],"Text",label="usr:calc_firms",filters=[("size_band",None),("industry",None)],title="Listed businesses analysed")
    S("Revenue trend",H,["med:net_sales"],["year"],"Line",filters=[("size_band",None),("industry",None)],title="Median net sales (USD m)"); S("Profitability trend",H,["med:operating_margin"],["year"],"Line",filters=[("size_band",None),("industry",None)],title="Median operating margin")
    S("Liquidity by industry",H,["industry"],["med:current_ratio"],"Bar",label="med:current_ratio",order="med:current_ratio",filters=[("size_band",None),("industry",None)],title="Median current ratio"); S("Solvency by industry",H,["industry"],["med:debt_to_assets"],"Bar",label="med:debt_to_assets",order="med:debt_to_assets",filters=[("size_band",None),("industry",None)],title="Median debt to assets")
    S("Liquidity distribution",H,["usr:calc_firms"],["calc_band"],"Bar",label="usr:calc_firms",filters=[("size_band",None),("industry",None)],title="Businesses by current-ratio band (any year)")
    K="sba_loans_summary"; S("Small-business charge-offs",K,["usr:calc_rate"],["approval_fy"],"Line",filters=[("sector",None)],title="SBA small businesses: loan charge-off rate by approval year")
    P="risk_scores"; Q=[("problem",None)]; S("Risk bands",P,["problem","risk_band"],["usr:calc_n"],"Bar",label="usr:calc_n",filters=Q,title="Entities by risk band"); S("Failure by decile",P,["problem","usr:calc_hit"],["risk_decile"],"Bar",filters=Q,title="Observed failure rate by risk decile (1 = riskiest)")
    S("Indicators",  "distress_indicators",["ratio"],["avg:cohens_d"],"Bar",label="avg:cohens_d",order="avg:cohens_d",title="Polish firms: standardised gap, bankrupt minus surviving"); S("Feature importance","feature_importance",["problem","feature"],["sum:auc_drop"],"Bar",filters=Q,title="Feature importance (loss in AUC)")
    S("Design","experiment_design",["section","item","detail"],[],"Text",title="Protocol summary: design prototype, no results"); S("Sample size","sample_size",["design","sum:per_arm"],["reduction"],"Bar",label="sum:per_arm",filters=[("power","90% power")],title="Firms per arm at 90% power, by reduction in shortages"); S("Power","power_curve",["avg:power"],["cont:per_arm_analysed"],"Line",color="scenario",title="Power by firms analysed per arm")
    S("Completed trials","completed_trials",["country"],["avg:effect"],"Circle",label="avg:effect",detail="calc_sig",filters=[("outcome","Cash-shortfall incidence (share)"),("population","Business before the trial")],title="SEPARATE real trials of microcredit access: effect on cash-shortfall share")
    S("Model comparison","model_metrics",["model"],["sum:value"],"Bar",label="sum:value",color="selected",filters=[("problem",None),("metric","Test ROC-AUC")],title="Test ROC-AUC (dark = selected on validation data)"); S("ROC curves","model_curves",["avg:y"],["cont:x"],"Line",color="model",filters=[("problem",None),("curve","ROC")],title="ROC curves"); S("Precision-recall","model_curves",["avg:y"],["cont:x"],"Line",color="model",filters=[("problem",None),("curve","Precision-recall")],title="Precision-recall curves")
    S("Confusion matrix","confusion_matrix",["model","actual"],["predicted"],"Square",color="sum:share_of_actual",label="sum:count",filters=[("problem",None)],title="Confusion matrix at the chosen threshold"); S("Calibration","calibration",["avg:observed"],["cont:predicted"],"Circle",color="model",detail="decile",filters=[("problem",None)],title="Observed versus predicted risk by decile")
    L=[("1 Financial health","Financial health","US listed firms, 1999-2018 (not MSMEs), beside SBA small-business loan outcomes. Medians; ratios winsorised at 1% and 99%.",[["Businesses analysed","Revenue trend","Profitability trend"],["Liquidity by industry","Solvency by industry"],["Liquidity distribution","Small-business charge-offs"]],[("Revenue trend","industry"),("Revenue trend","size_band"),("Small-business charge-offs","sector")]),
     ("2 Distress monitoring","Financial distress monitoring","Three separate outcomes: SBA loan charge-off, US bankruptcy filing, Polish bankruptcy. Scores come from held-out test data.",[["Risk bands","Failure by decile"],["Indicators","Feature importance"]],[("Risk bands","problem"),("Feature importance","problem")]),
     ("3 Experimentation","Experimentation: DESIGN PROTOTYPE, NOT RESULTS","The alerts trial has not been run. The lower-right chart shows different, completed trials of microcredit access.",[["Design"],["Sample size","Power","Completed trials"]],[]),
     ("4 Model performance","Machine learning performance","Choose ONE outcome at a time with the filters. SBA and US results use later years than the training data.",[["Model comparison","ROC curves","Precision-recall"],["Confusion matrix","Calibration"]],[(x,"problem") for x in("Model comparison","ROC curves","Precision-recall","Confusion matrix","Calibration")])]
    out=DASH/"MSME_CashFlow_Intelligence.twbx"; w=b.write(L,out); xsd=[*DOCS.glob("twb_2026.1*.xsd")]; status="not checked (XSD not found)"
    if xsd:
        X=E.parse(str(xsd[0]))
        for i in X.getroot().findall("{http://www.w3.org/2001/XMLSchema}import"): i.set("schemaLocation",("user" if "tableau" in i.get("namespace") else "xml")+"_ns_stub.xsd")
        s=E.XMLSchema(X); ok=s.validate(E.fromstring(E.tostring(w))); status="valid" if ok else "INVALID"; 
        if not ok: [print("  line",e.line,e.message[:260]) for e in list(s.error_log)[:12]]
    print(f"tableau workbook: {len(b.sheets)} worksheets, {len(b.dash)} dashboards, official schema check: {status}"); return status
if __name__=="__main__": main()
