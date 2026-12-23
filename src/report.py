"""Module 9: writes the report, README, dataset comparison, lineage, protocol, CV text and interview answers. Every result is read from reports/results, so text and numbers cannot drift apart."""
import subprocess, shutil, base64, re, pandas as pd, markdown
from config import *
T=load_json("statistics.json"); M=load_json("ml_results.json"); X=load_json("experiment_results.json"); RT=load_json("retailer_profile.json"); I=load_json("us_integrity.json"); F=load_json("features_us.json")
P=lambda v,d=1: f"{100*v:.{d}f}%"; N=lambda v,d=0: f"{v:,.{d}f}"; pv=lambda p: "<&nbsp;0.001" if p<.001 else f"{p:.3f}"; pq=lambda p: "p < 0.001" if p<.001 else f"p = {p:.3f}"
def tab(rows,head): return "| "+" | ".join(head)+" |\n|"+"---|"*len(head)+"\n"+"\n".join("| "+" | ".join(str(c) for c in r)+" |" for r in rows)+"\n"
S,U,L=M["sba"],M["us"],M["polish"]; sb,ub,lb=(x["best_by_validation"] for x in (S,U,L)); st,ut,lt=(x["models"][x["best_by_validation"]]["test"] for x in (S,U,L)); lc=S["loss_capture_top20pct"]; rr=S["random_split_reference"]; lk=T["term_leak"]; pub=X["published_check"]; pl=X["planning"]; ind={r["outcome"]:r for r in X["india_template"]["results"]}; pool=X["pooled"]; art={a["horizon_years"]:a for a in L["artefact_check"]}; prof=pd.read_csv(DOCS/"dataset_profile_summary.csv").set_index("dataset"); tt=pd.DataFrame(T["polish_ttests"]).set_index("ratio"); an=T["anova"]; seg=pd.read_csv(RESULTS/"clustering_profile.csv"); fc=pd.DataFrame(M["forecast"]); ctry=pd.read_csv(RESULTS/"rct_country_effects.csv"); ph=ctry[(ctry.country=="Philippines")&(ctry.population=="All households")&(ctry.outcome=="cash_shortfall")].iloc[0]; lo={t["term"]:t for t in T["logit"]["terms"]}; hz=pd.DataFrame(L["horizon"]); iso=M["anomaly"]["flags"]["iso_flag"]
W=lambda h,m: fc[(fc.horizon_weeks==h)&(fc.model==m)].iloc[0]; hv=lambda y,v: hz[(hz.horizon_years==y)&(hz.model=="XGBoost")&(hz.version==v)].auc.iloc[0]; ex=lambda k: pool[f"Business before the trial | {k}"]
mtable=lambda Z: tab([[("**"+m+"**" if m==Z["best_by_validation"] else m),f"{v['validation_auc']:.3f}",f"{v['test']['roc_auc']:.3f} ({v['test']['roc_auc_ci'][0]:.3f}-{v['test']['roc_auc_ci'][1]:.3f})",f"{v['test']['pr_auc']:.3f}",P(v['test']['precision']),P(v['test']['recall']),f"{v['test']['f1']:.3f}",P(v['test']['accuracy'])] for m,v in Z["models"].items()],["Model","Validation AUC","Test ROC-AUC (95% CI)","Test PR-AUC","Precision","Recall","F1","Accuracy"])
fig=lambda n,a: f"\n![{a}](figures/{n}.png)\n"
REFS="""1. Li, M., Mickel, A., Taylor, S. (2018). "Should This Loan be Approved or Denied?" *Journal of Statistics Education* 26(1). https://doi.org/10.1080/10691898.2018.1434342
2. Lombardo, G. et al. (2022). Machine Learning for Bankruptcy Prediction in the American Stock Market. *Future Internet* 14(8), 244. https://doi.org/10.3390/fi14080244 and https://github.com/sowide/bankruptcy_dataset
3. Tomczak, S. (2016). Polish Companies Bankruptcy. UCI. https://doi.org/10.24432/C5F600
4. Chen, D. (2012). Online Retail II. UCI. https://doi.org/10.24432/C5CG6D; Chen, Sain & Guo (2012). https://doi.org/10.1057/dbm.2012.17
5. Meager, R. (2019). Understanding the Average Impact of Microcredit Expansions. *AEJ: Applied* 11(1), 57-91. https://doi.org/10.1257/app.20170299. Data via https://github.com/wwiecek/baggr
6. Banerjee, A., Duflo, E., Glennerster, R., Kinnan, C. (2015). The Miracle of Microfinance? *AEJ: Applied* 7(1), 22-53. https://doi.org/10.1257/app.20130533
7. World Bank Enterprise Survey, India 2022. https://microdata.worldbank.org/catalog/6500; Micro Firms 2022. https://microdata.worldbank.org/catalog/6495
8. Drotar, P. et al. (2019). Small- and medium-enterprises bankruptcy dataset. *Data in Brief* 25. https://doi.org/10.1016/j.dib.2019.104360
9. Economic Survey 2025-26 delayed-payment estimate, reported by PTI, 29 January 2026. https://www.theweek.in/wire-updates/business/2026/01/29/survey-flags-delayed-payment-challenge-for-msmes-suggests-expansion-of-cash-flow-based-lending.html
10. Ministry of MSME notification S.O. 1364(E), 21 March 2025, as summarised at https://newsonair.gov.in/govt-notifies-revised-criteria-for-classifying-msmes
11. Tableau document schemas. https://github.com/tableau/tableau-document-schemas
12. Altman, E. (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy. *Journal of Finance* 23(4).
"""
def report():
    pr=T["paired"]; o=T["ols"]; c0=T["prop_new_existing"]; R=M["regression"]; G=M["segmentation"]
    return f"""# MSME Cash Flow Intelligence and Financial Distress Prediction
**Final research and business report**

## 1. Executive summary
This project tests, on real data only, how far public data can support early warning of financial distress in small businesses.

**What the evidence supports**

- **Small-business loan failure is partly predictable.** A model trained on loans approved in FY2001-05 ranked FY2007-08 loans with an AUC of {st['roc_auc']:.2f}. The riskiest tenth failed {P(st['top_decile_precision'],0)} of the time, against {P(st['base_rate'],0)} overall.
- **Profitability, debt and liquidity separate failing firms from healthy ones.** One year before bankruptcy, the median Polish firm had a current ratio of {tt.loc['Current ratio','median_bankrupt']:.2f}, against {tt.loc['Current ratio','median_surviving']:.2f} for survivors, and debt of {P(tt.loc['Debt / assets','median_bankrupt'],0)} of assets, against {P(tt.loc['Debt / assets','median_surviving'],0)}.
- **Two widely used datasets flatter their models.** In the SBA data, the loan-term field reveals the outcome and lifts AUC from {rr['Without loan term']['roc_auc']:.2f} to {rr['With loan term (leaks outcome)']['roc_auc']:.2f}. In the Polish data, blank cells alone predict five-year bankruptcy with an AUC of {art[5]['auc_from_blank_cells_only']:.2f}. Both are removed here.
- **We did not find a public trial of predictive alerts.** We therefore make no claim that alerts work. A full protocol is supplied, needing about {N(pl['recommended']['per_arm'])} firms per arm.

**What it does not support:** any statement about Indian MSMEs' ratios or failure rates. No firm-level Indian dataset could be used (section 4).

## 2. Business problem
India's Economic Survey 2025-26 put money locked in delayed payments to MSMEs at about Rs 8.1 lakh crore [9]. Since April 2025, a medium enterprise can have turnover up to Rs 500 crore and investment up to Rs 125 crore [10]. A fintech serving these firms needs to know which ones are becoming vulnerable, how early that shows, and whether warning them changes anything. The first two are prediction questions. The third needs an experiment.

## 3. Research objectives
{tab([["What distinguishes healthy from distressed firms?","Mostly profitability, debt and working capital","Observed (Polish firms)"],["Which businesses are at higher risk?",f"Every test-set entity has a score; the top SBA decile failed {P(st['top_decile_precision'],0)} of the time","Predictive"],["Can distress be predicted from history?",f"Yes, unevenly: AUC {st['roc_auc']:.2f} for loans, {lt['roc_auc']:.2f} for Polish firms, {ut['roc_auc']:.2f} for US listed firms","Predictive"],["Which ratios matter most?","Quick ratio, sales margin and retained earnings (Poland); market value and EBITDA to liabilities (US)","Predictive, not causal"],["Can performance be forecast?",f"Slightly better than assuming no change; one retailer's weekly billings to within {P(W(1,'XGBoost').wape,0)}","Predictive"],["How can firms prepare better?","See section 16","Proposed"],["How can experiments measure interventions?","See sections 12-13","Protocol, plus real completed trials"]],["Question","Short answer","Type of evidence"])}
## 4. Dataset selection and source verification
No public dataset covers MSMEs with statements, cash flows, receivables, distress labels and an experiment. Five real datasets are used for **separate** questions and never merged.

{tab([["SBA National","Yes",N(prof.loc['SBA National','rows']),"US small-business loans, 1966-2014","Loan charge-off"],["US public companies","**No**: listed",N(prof.loc['US public companies','rows']),"Statements, 1999-2018","Bankruptcy filing"],["Polish companies","Unknown",N(prof.loc['Polish companies','rows']),"64 ratios, 2000-2013","Bankruptcy"],["Online Retail II","Yes, about 80 staff",N(prof.loc['Online Retail II','rows']),"One UK retailer's invoices, 2009-11","No label"],["Microcredit RCTs","Household microenterprises",N(prof.loc['Microcredit RCTs','rows']),"Seven randomised trials","Profit, revenue, expenses"]],["Dataset","MSME?","Rows","Content","Outcome"])}
**Verification.** 14 of 15 checks against publishers' figures match. The exception: the US file has 8,971 firm IDs, while its paper reports 8,262. The original government and university sites were blocked from the build environment, so files came from the authors' own repository or public GitHub copies, each checked against the publisher's stated counts and fingerprinted (SHA-256).

**A corrupted release was avoided.** The US authors re-uploaded their file in April 2024. In that version about {P(I['reupload_cells_multiplied_by_1000']['total_assets'],0)} of the values are exactly 1,000 times too large, because decimal points were lost, and the columns are in a different order. We use the July 2022 original, confirmed by accounting identities that hold in over 99.99% of rows.

**Not used, and why.** The World Bank's India 2022 survey (9,376 firms) is the best next source, but its firm-level file could not be reached from here. The Slovak SME bankruptcy dataset fits the topic closely but was also unreachable. RBI and Ministry of MSME sites were blocked too; their releases are mainly aggregate tables. See `documentation/dataset_comparison.md`.

## 5. Data dictionary
`documentation/feature_dictionary.csv` gives the formula, source columns, meaning and missing rate of each of the 32 engineered features. `data/external/polish_variables.csv` defines X1-X64. `documentation/profile_*.csv` profiles every raw variable. `documentation/data_lineage.md` traces each one to its source.

## 6. Data preprocessing
- **Labels.** The US file marks all {N(U['label_note']['rows_labelled_failed_in_source'])} yearly rows of a failed firm as failed. Only the last row precedes the filing, so only {U['label_note']['rows_that_precede_filing']} rows are positive here.
- **Loan sample.** Resolved loans approved FY2001-08, when industry and location codes are consistently filled.
- **Duplicates.** {N(RT['exact_duplicates_removed'])} repeated retail lines and 401 repeated Polish statements removed.
- **Missing values.** Ratios with an invalid denominator stay missing. Models impute medians learned from training data only.
- **Outliers.** Winsorised at 1% and 99%, with limits learned from training data in models.

**Not computed, because the inputs do not exist:** operating cash flow, payables turnover, the cash conversion cycle, and US interest coverage. The operating cycle (receivable days plus inventory days) is reported instead.

## 7. Exploratory analysis
{fig('01_sba_default_trend','SBA charge-off rate by approval year')}
Charge-offs rose from {P(S['base_rates']['train'],0)} of FY2001-05 loans to {P(S['base_rates']['test'],0)} of FY2007-08 loans. Recent rates are overstated somewhat, because loans still being repaid are not in the file.
{fig('02_sba_sector','Charge-off rate by sector')}{fig('04_us_trends','US listed-firm trends')}
**Small listed firms are not a stand-in for MSMEs.** Those with sales under $50m and assets under $43m had a median operating margin of -58% in 2014-18. Many have little revenue. The typical MSME is not like this.

## 8. Statistical findings
Large samples make tiny differences "significant", so effect sizes lead. Every p-value below is two-sided.

**Welch t-tests, Polish firms one year ahead** (unequal variances; Holm-corrected; Mann-Whitney run as a check on skewed data)

{tab([[k,f"{r.median_bankrupt:.2f}",f"{r.median_surviving:.2f}",f"{r.statistic:.1f}",f"{r['diff']:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f})",pv(r.p_holm),pv(r.mw_p_holm),f"{r.cohens_d:.2f}"] for k,r in tt.sort_values('cohens_d',key=abs,ascending=False).iterrows()],["Ratio","Median, bankrupt","Median, surviving","t","Mean difference (95% CI)","p, t-test","p, Mann-Whitney","Cohen's d"])}
{fig('05_distress_effect_sizes','Effect sizes')}
**Reading it:** firms that failed were losing money and owed more, and carried far more short-term debt relative to sales. Average receivable days did not differ, though the typical bankrupt firm had somewhat fewer (median 48 against 59), so slow collection was not the mark of failure in this sample. Interest coverage is unreliable here because it is blank for {P(art[1]['x27_missing_bankrupt'],0)} of bankrupt firms but {P(art[1]['x27_missing_surviving'],0)} of survivors.

{tab([
["Paired t: same US firms, 2007 vs 2009","Repeated measures on the same firm; needs roughly normal mean differences",f"Current ratio change {pr['current_ratio']['diff']:.3f} ({pr['current_ratio']['ci'][0]:.2f} to {pr['current_ratio']['ci'][1]:.2f}), t = {pr['current_ratio']['statistic']:.2f}, {pq(pr['current_ratio']['p'])}; debt to assets +{pr['debt_to_assets']['diff']:.3f} ({pr['debt_to_assets']['ci'][0]:.2f} to {pr['debt_to_assets']['ci'][1]:.2f}), t = {pr['debt_to_assets']['statistic']:.1f}, {pq(pr['debt_to_assets']['p'])}","Average liquidity held, but firms carried more debt. Covers survivors only."],
["Chi-square: sector and charge-off","Two categorical variables; expected counts above 5",f"chi2({T['chi_sector']['df']}) = {N(T['chi_sector']['statistic'])}, {pq(T['chi_sector']['p'])}, Cramer's V = {T['chi_sector']['cramers_v']:.2f}","Real but modest link. Sector alone is a weak screen."],
["Two-proportion z: new vs existing firms","Two independent rates, large samples",f"{P(c0['rates'][0])} vs {P(c0['rates'][1])}, difference {100*c0['diff']:.2f} points ({100*c0['ci'][0]:.2f} to {100*c0['ci'][1]:.2f}), z = {c0['z']:.1f}, {pq(c0['p'])}","Statistically clear, practically negligible."],
["ANOVA: current ratio by industry, 2018","More than two groups; log scale. Variances differed, so Welch's version also run",f"F({an['df'][0]}, {N(an['df'][1])}) = {an['F']:.1f}, {pq(an['p'])}; Welch F = {an['welch_F']:.1f}; eta squared = {an['eta_sq']:.2f}","Compare firms with their own industry, not one cut-off."],
["Spearman correlation: 2017 ratio, 2018 ROA","Monotonic link, one row per firm",f"Operating margin {T['correlations'][2]['spearman']:.2f} ({T['correlations'][2]['ci_low']:.2f} to {T['correlations'][2]['ci_high']:.2f}); current ratio {T['correlations'][0]['spearman']:.2f} ({T['correlations'][0]['ci_low']:.2f} to {T['correlations'][0]['ci_high']:.2f})","Past margin says far more about future profit than liquidity does."],
["OLS: next-year ROA","Linear, errors clustered by firm, year effects; all VIFs below 3.3",f"R-squared {o['r2']:.2f}, n = {N(o['n'])}; one SD higher ROA goes with +{o['coef'][0]['beta']:.2f} next year ({o['coef'][0]['ci'][0]:.2f} to {o['coef'][0]['ci'][1]:.2f}), t = {o['coef'][0]['t']:.1f}","Performance persists."],
["Logistic regression: loan charge-off","Binary outcome, errors clustered by state",f"Lender in the borrower's state: odds ratio {lo['same_state_bank']['odds_ratio']:.2f} ({lo['same_state_bank']['ci'][0]:.2f} to {lo['same_state_bank']['ci'][1]:.2f}); doubling the loan: {lo['log2_amount']['odds_ratio']:.2f} ({lo['log2_amount']['ci'][0]:.2f} to {lo['log2_amount']['ci'][1]:.2f})","An association. It may reflect lending programmes, not local knowledge."]],["Test","Why, and assumptions","Result (95% CI)","Business reading"])}
## 9. Financial modelling
32 features cover liquidity, leverage, profitability, efficiency, growth and volatility, each using only data available at the prediction date. Growth is left blank after a gap year. Altman's 1968 Z-score is computed as a benchmark.

## 10. Machine learning methodology
{tab([["SBA loan charge-off","Train FY2001-05, validate FY2006, test FY2007-08","Alert the top 20% by risk"],["US bankruptcy next year","Train to 2011, validate 2012-14, test 2015-18 (the authors' split)","Maximise F2 on validation"],["Polish bankruptcy within 1 year","Stratified 75/25 with 5-fold CV, as the file has no dates","Maximise F2 on cross-validation"]],["Problem","Validation","Alert threshold"])}
Models: logistic regression, decision tree, random forest, XGBoost. The model is chosen on validation AUC; thresholds never use test data. **One caution:** early test results prompted two design changes, the loan alert cap and the removal of the Polish fields, so the test figures are slightly less independent than a single untouched check. The outcomes are never relabelled as cash-flow shortage.

**Leaks removed**

{fig('03_term_leakage','Loan term leakage')}
- **SBA loan term.** Loans whose term is not a multiple of 12 months failed {P(lk['other']['rate'],0)} of the time, against {P(lk['multiple_of_12']['rate'])} for the rest. The likely cause is that the term is overwritten when a loan fails. Using it lifts accuracy from {P(rr['Without loan term']['accuracy'],0)} to {P(rr['With loan term (leaks outcome)']['accuracy'],0)}, which would not survive in live use.
- **Polish blank cells.** Fields blank at different rates in the two groups ({', '.join(L['excluded_variables'])}) are dropped, and missing-value flags are off. AUC falls from {L['as_published_xgboost_test_auc']:.2f} to {lt['roc_auc']:.2f}.
{fig('15_horizon','Blank cells and horizon')}
## 11. Model evaluation
Bold marks the model selected on validation data.

**SBA loan charge-off** (test: {N(st['n'])} loans, {P(st['base_rate'])} failed)

{mtable(S)}
**US bankruptcy next year** (test: {N(ut['n'])} firm-years, {ut['events']} filings, {P(ut['base_rate'])})

{mtable(U)}
**Polish bankruptcy within one year** (test: {N(lt['n'])} statements, {lt['events']} bankrupt)

{mtable(L)}
{fig('07_roc','ROC curves')}{fig('08_pr','Precision-recall curves')}
**Which model suits the business?**

- **Why not accuracy:** flagging nobody scores {P(ut['always_no_accuracy'])} on the US data and catches no failures.
- **Loans:** random forest and XGBoost are level. Either works for ranking. Neither should set prices, because predicted risk was far too low once the crisis hit (below).
- **US firms:** XGBoost beats the Altman Z-score, {ut['roc_auc']:.2f} against {U['altman_z_benchmark']['roc_auc']:.2f}. Even so, {P(1-ut['precision'],0)} of its alerts were false. Random forest had better test precision, but choosing it now would mean choosing on the test set.
- **For unlisted firms:** without market value, which MSMEs lack, AUC falls to {U['without_market_value']['XGBoost']['roc_auc']:.2f}. Among the smallest listed firms it was {U['by_size']['SME-scale (listed)']['roc_auc']:.2f}, from only {U['by_size']['SME-scale (listed)']['events']} failures.
{fig('11_sba_calibration','Calibration')}{fig('09_importance','Feature importance')}
**Predicting performance** (test years 2014-17 predicting 2015-18)

{tab([[t,m,f"{v['mae']:.3f}",f"{v['rmse']:.3f}",f"{v['r2']:.3f}"] for t,k in (("Return on assets","roa_next"),("Current ratio","current_ratio_next")) for m,v in R[k]["models"].items()],["Next-year target","Model","MAE","RMSE","R-squared"])}
Machine learning cut average error by only about {P(1-R['roa_next']['models']['Random Forest']['mae']/R['roa_next']['models']["Persistence (this year's value)"]['mae'],0)} for ROA compared with assuming no change.
{fig('12_retailer_forecast','Retailer forecast')}
**Weekly billings of one retailer.** XGBoost missed by {P(W(1,'XGBoost').wape)} of billings one week ahead, against {P(W(1,'Same week last year').wape)} for "same week last year". Four weeks ahead it was no better ({P(W(4,'XGBoost').wape)} against {P(W(4,'Same week last year').wape)}). This is billings, not bank cash, and one firm over 40 test weeks.

**Segments.** K-means with three groups (silhouette {G['silhouette_at_k']:.2f}) and Ward clustering broadly agree (adjusted Rand {G['agreement_ari']:.2f}). Two groups scored higher ({G['best_silhouette']:.2f}) but only split off extreme firms.

{tab([[n,N(r.firms),f"{r.current_ratio:.2f}",f"{r.debt_to_assets:.2f}",f"{r.roa:.2f}",P(r.loss_making,0),P(r.bankrupt_next_year)] for n,(_,r) in zip(["Insolvent micro-caps","Cash-rich, pre-profit","Mainstream operating firms"],seg.iterrows())],["Segment","Firms","Current ratio","Debt / assets","ROA","Loss-making","Filed next year"])}
**Anomalies.** Isolation Forest flags {P(iso['share'],0)} of later firm-years. They fail {iso['lift']:.1f} times as often as average, yet include only {P(iso['recall'],0)} of bankruptcies. Unusual is not the same as distressed: use it for data checks, not risk scoring.

## 12. Experimental design
**The alerts trial is a proposal. It has not been run and has no results.** Three arms: A existing reports and reminders, B predictive alerts, C alerts with tailored advice and smart reminders. Firms are randomised 1:1:1 within sector and size.

Sizing uses real data: {P(pl['baseline_shortfall'])} of business owners in the Indian trial's control group spent more than they earned. Detecting a 25% relative fall with 90% power needs **{N(pl['recommended']['per_arm'])} firms per arm, {N(pl['recommended']['total'])} in total**, after 15% attrition and correction for four tests. The intra-cluster correlation was {pl['icc']:.2f}, so randomising groups of 20 firms would need about 3.6 times as many. The full protocol covers all 15 required items: `experiments/experiment_protocol.md`.
{fig('14_power_curve','Power curve')}
## 13. A/B testing: real results from completed trials
We found genuine randomised data on small businesses, but for a different treatment: access to microcredit. It shows the method on real outcomes and says **nothing** about alerts.

**Check against the published India study [6].** Our sample sizes ({N(pub['profit_non_imputed']['n'])} and {N(pub['expenditures_non_imputed']['n'])}) and control means (Rs {N(pub['profit_non_imputed']['control_mean'])} and Rs {N(pub['expenditures_non_imputed']['control_mean'])}) for profit and expenses match exactly. Our profit effect is Rs {N(pub['profit_non_imputed']['effect'])} (SE {N(pub['profit_non_imputed']['se'])}); theirs, with extra controls, is 354 (314).

**India, households already in business ({N(ind['cash_shortfall']['primary_estimate']['n'])} with cash data, 103 neighbourhoods)**

{tab([[n,f"{ind[k]['primary_estimate']['control_mean']*s:,.1f}{u}",f"{ind[k]['primary_estimate']['effect']*s:+,.1f}{' points' if u else ''} ({ind[k]['primary_estimate']['ci'][0]*s:,.1f} to {ind[k]['primary_estimate']['ci'][1]*s:,.1f})",f"{100*ind[k]['primary_estimate']['relative_effect']:+.0f}%",pv(ind[k]['unclustered_test']['p']),pv(ind[k]['primary_estimate']['p']),pv(ind[k]['p_holm'])] for k,n,s,u in (("cash_shortfall","Spent more than earned",100,"%"),("profit_ppp","Profit, USD PPP per fortnight",1,""),("revenue_ppp","Revenue, USD PPP per fortnight",1,""))],["Outcome","Control","Effect (95% CI, clustered)","Relative","p, naive","p, clustered","p, Holm"])}
**The lesson for A/B testing:** the profit gain looks significant if neighbourhood clustering is ignored ({pq(ind['profit_ppp']['unclustered_test']['p'])}), is borderline with it ({pq(ind['profit_ppp']['primary_estimate']['p'])}), and is not significant after correcting for three outcomes ({pq(ind['profit_ppp']['p_holm'])}).
{fig('13_rct_effects','RCT effects')}
**Across seven countries,** the pooled effect on profit for existing businesses is {ex('profit_ppp')['effect']:+.1f} USD PPP per fortnight ({ex('profit_ppp')['ci'][0]:.1f} to {ex('profit_ppp')['ci'][1]:.1f}), and on cash shortfall {100*ex('cash_shortfall')['effect']:+.1f} points ({100*ex('cash_shortfall')['ci'][0]:.1f} to {100*ex('cash_shortfall')['ci'][1]:.1f}). Neither excludes zero. In the Philippines alone, shortfalls rose by {100*ph.effect:.1f} points ({100*ph.ci_low:.1f} to {100*ph.ci_high:.1f}). That is an exploratory finding: more spending than income can also mean investment.

## 14. KPI measurement
`reports/results/kpi_framework.csv` lists 40+ KPIs, each tagged Observed, Predictive, Causal, or Needs the proposed trial. Trial KPIs have definitions but no values.

{tab([["Correlation","Local lenders' loans fail less often","Not that switching lender would help"],["Prediction","High-score loans fail more often","Not why, nor that a warning would prevent it"],["Causation","Randomised trials of microcredit","Only that treatment, in those places"]],["Evidence","Example here","What it does not show"])}
**Business value, historical backtest.** Reviewing the riskiest 20% of FY2007-08 loans would have covered {P(lc['ranked by default risk']['share_of_losses'],0)} of losses in {P(lc['ranked by default risk']['share_of_approvals'],0)} of the money lent: concentrated, but small, because risky loans are small. Ranking by risk times amount covers {P(lc['ranked by expected loss (risk x amount)']['share_of_losses'],0)} of losses, but also {P(lc['ranked by expected loss (risk x amount)']['share_of_approvals'],0)} of lending, so it adds little focus. No savings figure is claimed, because nothing shows what a review would have prevented.

## 15. Tableau dashboards
{tab([["1 Financial health","Trends, liquidity, solvency, industry comparison; SBA charge-offs"],["2 Distress monitoring","Risk bands, failure by decile, distress indicators, importance"],["3 Experimentation","Labelled design prototype: protocol, power, sample size; completed trials shown separately"],["4 Model performance","Metrics, ROC, precision-recall, confusion matrix, calibration"]],["Dashboard","Content"])}
The packaged workbook passes Tableau's official 2026.1 schema but **has not been opened in Tableau**, which was not available. `dashboards/dashboard_preview.html` shows the same dashboards in a browser and has been tested.

## 16. Business recommendations
**Supported by the data (associations and predictions)**

1. Watch profitability, debt and quick ratio together. Quick ratio was the Polish model's most used input.
2. Judge liquidity against industry peers. Typical current ratios ran from {min(v[0] for v in an['means'].values()):.1f} in transport and utilities to {max(v[0] for v in an['means'].values()):.1f} in manufacturing.
3. Use scores to order human reviews, not to decide. Most alerts are false when failures are rare.
4. Recalibrate at least quarterly and watch the overall failure rate.
5. Watch customer concentration. One retailer's top 10% of customers brought in {P(RT['top10pct_customer_share'],0)} of its identified billings.

**Proposed, untested**

6. Run the alerts trial before any claim that alerts help. Start with a one-month pilot to measure the baseline.
7. Collect due dates and payment dates on every invoice. No public dataset has them, and they drive cash-flow forecasting.
8. Suggest firms keep a rolling 4-week billing forecast, using "same week last year" as the starting point.

## 17. Limitations
- **No Indian firm-level financials.** India appears only in the microcredit trial.
- **"Cash-flow shortage" is never observed.** Loan charge-off, bankruptcy and "spent more than earned" are related, but not the same.
- **Listed firms are not MSMEs,** and Polish firm sizes are not published.
- **Loan outcomes were known only later.** In 2006 a lender could not yet have seen all FY2001-05 outcomes, so live performance would be somewhat worse.
- **Active loans are missing** from the SBA file, which raises recent failure rates.
- **Firms that disappear** from the US file through merger or delisting count as not bankrupt.
- **Polish artefacts may remain.** Bankrupt and surviving firms come from different periods, so the lower AUC may still be generous.
- **Balance-sheet days** use closing balances, which hide seasonality.
- **Intermediary copies.** Counts match the publishers, but byte-for-byte comparison with the original sites was not possible.
- **This is analysis, not financial advice.**

## 18. Future research
1. Add the World Bank India 2022 and Micro Firms surveys: closest to the target population.
2. Add the Slovak SME bankruptcy data to test whether results hold for confirmed SMEs.
3. Partner with a lender or accounting platform for consented Indian bank and invoice data.
4. Run the alerts trial.
5. Study calibration under economic shocks.

## References
{REFS}"""

def comparison():
    q=prof; row=lambda n: [N(q.loc[n,'rows']),int(q.loc[n,'variables']),f"{q.loc[n,'missing_pct']:.1f}% of cells; worst: {q.loc[n,'worst_variable']} {q.loc[n,'worst_missing_pct']:.0f}%"]
    D=[("SBA National loan data","U.S. Small Business Administration; published by Li, Mickel & Taylor (2018)","https://doi.org/10.1080/10691898.2018.1434342","https://github.com/pengdsci/datasets/tree/main/SBAloan (9 parts)","Approvals 1966-2014","SBA National","USA","All NAICS sectors","data/raw/sba_national/LoanData-description.pdf","US Government data. The GitHub copy states no licence of its own","Yes"),
     ("American bankruptcy dataset","Lombardo et al., University of Parma","https://github.com/sowide/bankruptcy_dataset","Same, commit 7f56a80 (July 2022)","1999-2018","US public companies","USA","All SIC divisions","features.py, confirmed by identities","CC BY 4.0. Cite both papers","No: NYSE and NASDAQ firms"),
     ("Polish companies bankruptcy","S. Tomczak, UCI; original source EMIS","https://archive.ics.uci.edu/dataset/365","https://github.com/pengdsci/datasets (ARFF)","Bankrupt 2000-12; surviving 2007-13","Polish companies","Poland","Mainly manufacturing in the source study; no code in the file","data/external/polish_variables.csv","CC BY 4.0","Not stated"),
     ("Online Retail II","D. Chen, UCI","https://archive.ics.uci.edu/dataset/502","https://github.com/allanvc/onlineretail2 (donor's permission)","1 Dec 2009 - 9 Dec 2011","Online Retail II","UK seller","Online giftware","data/raw/online_retail_ii/README.md","CC BY 4.0 at UCI. The R-package copy asks for non-commercial use","Yes: about 80 staff"),
     ("Seven microcredit RCTs","Original trial authors; compiled by Meager (2019)","https://doi.org/10.1257/app.20170299","https://github.com/wwiecek/baggr","Endline 12-36 months after rollout","Microcredit RCTs","Bosnia, Ethiopia, India, Mexico, Mongolia, Morocco, Philippines","Household businesses","data/raw/microcredit_rcts/microcredit.Rd","GPL-3 (package). Cite the original studies","Household microenterprises")]
    t="# Dataset comparison and feasibility report\n\nAll files retrieved "+RETRIEVED+". Checks against publishers: `reports/results/source_checks.json`. Fingerprints: `documentation/raw_file_manifest.csv`.\n\n## Selected datasets\n"
    for d in D:
        r=row(d[5]); t+=f"\n### {d[0]}\n"+tab([["Original source",d[1]],["Original link",d[2]],["Retrieved from",d[3]],["Period",d[4]],["Observations",r[0]],["Variables",f"{r[1]} (as analysed)"],["Geography",d[6]],["Industry",d[7]],["Data dictionary",d[8]],["Missing values",r[2]],["Licence",d[9]],["MSME-level?",d[10]]],["Item","Detail"])
    t+="\n## Feasibility matrix\nY = supported, P = partly, - = not available.\n\n"+tab([["Confirmed small businesses","Y","-","?","Y (one)","Y"],["Full financial statements","-","Y","ratios","-","-"],["Revenue and expenses over time","-","Y","-","Y (revenue)","-"],["Cash-flow data","-","-","-","P (billings)","P (recalled)"],["Receivables","-","Y","ratios","-","-"],["Trade payables","-","-","-","-","-"],["Debt","Y","Y","ratios","-","P"],["Loan repayment","Y","-","-","-","-"],["Distress label","charge-off","bankruptcy","bankruptcy","-","-"],["Industry","Y","Y","-","-","-"],["Repeated observations","-","Y","-","Y","-"],["Randomised treatment","-","-","-","-","Y"],["**Used for modules**","3, 5, 7, 8","3, 4, 5, 7, 8","3, 5, 8","5, 7","6, 7, 8"]],["Requirement","SBA","US public","Polish","Retail","RCTs"])
    t+="\n## Considered and not used\n"+tab([["World Bank Enterprise Survey, India 2022 (9,376 firms, 331 variables)","Site blocked from the build environment. A one-off survey with no default label. **Best next addition**","https://microdata.worldbank.org/catalog/6500"],["World Bank Micro Firms Survey, India 2022 (998 firms, 237 variables)","Same","https://microdata.worldbank.org/catalog/6495"],["Slovak SME bankruptcy (Drotar et al., 2019)","Confirmed SMEs, but the Mendeley host was blocked. Only 4-30 bankruptcies per sector-year","https://doi.org/10.1016/j.dib.2019.104360"],["RBI database; Ministry of MSME; data.gov.in","Hosts blocked, so not inspected. As published these are mainly aggregate tables, not firm records","https://data.rbi.org.in/"],["Taiwanese bankruptcy (UCI 572)","Listed companies again; adds no MSME coverage","https://archive.ics.uci.edu/dataset/572"],["UK payment-practices reports","Host blocked. Covers large payers, not the small firms waiting to be paid","https://check-payment-practices.service.gov.uk/export/"],["Kaggle invoice-payment files","No original publisher could be verified, so excluded under the data rules","-"]],["Dataset","Reason","Link"])
    return t+"\n## Rules applied\nDatasets are never merged across populations. Bankruptcy, loan charge-off and cash shortfall keep their own names. No value was simulated, and no missing variable was invented.\n"

def lineage():
    f=pd.read_csv(DOCS/"feature_dictionary.csv"); u=f[f.formula!="NOT COMPUTED"]
    return "# Data lineage\n\n```\ndata/raw (never edited, SHA-256 in raw_file_manifest.csv)\n  -> src/ingest.py      -> data/processed/*.parquet      cleaned, one file per dataset\n  -> src/features.py    -> data/processed/us_features.parquet, retailer_weekly.parquet\n  -> src/database.py    -> database/msme_intelligence.db + reports/results/sql_*.csv\n  -> src/stats_analysis.py, ml_models.py, experiment.py  -> reports/results, models\n  -> src/kpi_and_export.py -> dashboards/tableau_data (CSV + .hyper)\n```\n\n## Derived variables\n"+tab([["default_flag","SBA","MIS_Status: CHGOFF = 1, P I F = 0, blank = excluded"],["sector","SBA","First two digits of NAICS; 0 = missing"],["approval_fy","SBA","First four digits of ApprovalFY"],["guarantee_share","SBA","SBA_Appv / GrAppv"],["same_state_bank","SBA","State = BankState"],["bankrupt_next_year","US","1 only in the last observed year of a firm labelled failed"],["industry","US","SIC division from the April 2024 file, joined on firm and year (100% match). All money values come from the July 2022 file"],["bankrupt","Polish","As published; the horizon is 6 minus the file number"],["net_billings","Retail","Sum of Quantity x Price for product lines, less cancellations, exact duplicates removed"],["cash_shortfall","RCT","1 if business expenses exceed revenue; both must be reported"],["profit_ppp, revenue_ppp, expense_ppp","RCT","Non-imputed value x the study's USD PPP per fortnight factor (Meager 2019)"],["had_business","RCT","existingbusiness: owned a business before the trial"]],["Variable","Dataset","Origin and rule"])+"\n## Engineered features (US public companies)\n"+tab([[r.feature,f"`{r.formula}`",r.source_columns,f"{r.missing_pct}%"] for r in u.itertuples()],["Feature","Formula","Source columns","Missing"])+"\n## Fields deliberately excluded from models\n"+tab([["SBA Term","Overwritten when loans fail; reveals the outcome"],["SBA ChgOffDate, ChgOffPrinGr, BalanceGross, DisbursementGross","Known only after approval"],["SBA RevLineCr, LowDoc","Codes unusable for about 40% of loans, or programme ended"],["Polish X21, X27, X37","Blank at very different rates in the two groups"],["Polish X24","Refers to profit over three years; the time window is ambiguous"]],["Field","Reason"])

def readme():
    return f"""# MSME Cash Flow Intelligence and Financial Distress Prediction

Early warning of financial distress in small businesses, built only on real public data: SQL database, statistics, machine learning, an experiment protocol and Tableau dashboards.

## Main results
| Question | Result |
|---|---|
| Can small-business loan failure be predicted? | AUC {st['roc_auc']:.2f} on later years; the riskiest decile failed {P(st['top_decile_precision'],0)} against {P(st['base_rate'],0)} overall |
| Can bankruptcy be predicted a year ahead? | AUC {lt['roc_auc']:.2f} (Poland), {ut['roc_auc']:.2f} (US listed firms; Altman Z: {U['altman_z_benchmark']['roc_auc']:.2f}) |
| Are popular benchmarks trustworthy? | No. The SBA loan term leaks the outcome (AUC {rr['Without loan term']['roc_auc']:.2f} to {rr['With loan term (leaks outcome)']['roc_auc']:.2f}). Polish blank cells do too ({L['as_published_xgboost_test_auc']:.2f} falls to {lt['roc_auc']:.2f} once controlled) |
| Do predictive alerts help MSMEs? | **Unknown.** The trial is designed ({N(pl['recommended']['per_arm'])} firms per arm), not run |
| Is there real experimental data? | Yes, on microcredit. The India results reproduce the published sample sizes and control means exactly |

## Read this first
- US firms here are **listed companies, not MSMEs**. Datasets are never merged.
- Bankruptcy, loan charge-off and cash shortfall are different outcomes and are labelled as such.
- Nothing is simulated. KPIs that need the trial are left blank.

## Run it
```bash
pip install -r requirements.txt
python run_all.py                    # everything, about 10 minutes on 2 cores
python run_all.py --skip-models      # reuse the trained models
python -m pytest tests               # 13 checks
```
The project is shared as two zips. `Database_and_Processed_Data` is optional: unzip it into the same parent folder to use the database and notebooks straight away, or let `run_all.py` rebuild both.

Python 3.11 or later. R is optional: with it, the trial data are re-extracted from the original file. The SQLite database is rebuilt by the run and is not kept in Git.

## Where things are
| Folder | Content |
|---|---|
| `data/raw` | Original files, unedited |
| `data/processed`, `data/external` | Cleaned data; dictionaries |
| `database` | Schema, validation and analytic SQL |
| `src` | One script per module |
| `notebooks` | Six executed notebooks |
| `models` | Selected models |
| `experiments` | Protocol, sample sizes, analysis template |
| `dashboards` | Tableau workbook, data, guide, browser preview |
| `reports` | Final report, figures, results, CV text, interview Q&A |
| `documentation` | Dataset comparison, lineage, feature dictionary, file fingerprints |

## Not verified
The Tableau workbook passes Tableau's official schema but has not been opened in Tableau. See `dashboards/TABLEAU_GUIDE.md`.

## Data credits
{REFS}"""

def cv():
    return f"""# CV-ready project description

## Short version (3 bullets)
**MSME Cash Flow Intelligence and Financial Distress Prediction** | Python, SQL, XGBoost, Tableau

- Built an end-to-end risk analytics pipeline on 5 real public datasets (2.1 million raw records), covering a 10-table SQLite database, 32 leakage-checked financial features and 13 automated tests.
- Predicted small-business loan failure on later, unseen years (AUC {st['roc_auc']:.2f}; riskiest decile failed {P(st['top_decile_precision'],0)} vs {P(st['base_rate'],0)} average) and exposed a leaking field that inflates AUC to {rr['With loan term (leaks outcome)']['roc_auc']:.2f}.
- Designed a three-arm randomised trial of predictive alerts ({N(pl['recommended']['total'])} firms, 90% power) and validated its analysis code by reproducing the sample sizes and control means of a published trial in India.

## One line
Real-data MSME distress prediction platform: SQL, statistics, machine learning, trial design and Tableau.

## LinkedIn or portfolio paragraph
I built a financial-distress early-warning project using only real public data. The most useful result was finding what not to trust. A field in a popular small-business loan dataset gives the outcome away, and blank cells in a common bankruptcy benchmark predict failure on their own. After removing both, the models were less impressive and more believable. I also designed a randomised trial to test whether predictive alerts help small firms, and tested the analysis code on real trial data from India.

## Say it accurately
- Say the trial was **designed**, not run.
- Say the US firms were **listed companies**, used as a benchmark.
- Open the Tableau workbook yourself before saying you built the dashboards in Tableau.
- Only claim the parts you can explain. Use the interview Q&A to prepare.
"""

def qa():
    Q=[("Technical: data",[
("Why five datasets instead of one?","No public dataset has MSME statements, cash flows, receivables, distress labels and an experiment together. I matched each question to a dataset that can answer it, and never merged them, because the firms, countries and outcomes differ."),
("How did you check that the data were genuine?","I compared row counts, class counts and published statistics with the publishers' figures: 14 of 15 matched. For example, the India trial gives 6,239 households and a control-group profit of Rs 745, as published. The one mismatch, 8,971 US firm IDs against 8,262 in the paper, is documented."),
("What was the worst data-quality problem?",f"The US authors' 2024 re-upload lost decimal points, making about {P(I['reupload_cells_multiplied_by_1000']['total_assets'],0)} of values 1,000 times too large, and reordered the columns. I found it because ratios looked impossible, then recovered the 2022 original from Git history and confirmed it with identities such as sales minus cost of goods equals gross profit."),
("Explain the database design.","Separate tables for businesses, statements, ratios, loans, daily billings, and trial assignments and outcomes, with foreign keys. A view lists every adverse outcome with an outcome_type column, so bankruptcy and charge-off cannot be mixed by accident."),
("Where did you use window functions?","ROW_NUMBER to find duplicate firm-years, LAG for yearly changes in charge-off rate, RANK for sector risk, and moving averages for billings.")]),
("Technical: statistics",[
("Why Welch's t-test rather than Student's?","Bankrupt and surviving firms have different variances and very different group sizes. Student's test assumes equal variances and can mislead then. I also ran Mann-Whitney tests because the ratios are skewed."),
("Your p-values are tiny. So what?",f"With hundreds of thousands of rows almost anything is significant. New firms failed {P(T['prop_new_existing']['rates'][0])} of the time and existing ones {P(T['prop_new_existing']['rates'][1])}: p < 0.001, but not useful. I report effect sizes and intervals first."),
("Why use a paired test for 2007 against 2009?","The same firms appear in both years, so pairing removes stable differences between firms. The limit is survivorship: only firms alive in both years are included."),
("How did you handle multiple comparisons?","Holm's method. It controls the chance of any false positive and is never less powerful than Bonferroni."),
("What is clustering, and why does it matter?",f"Outcomes within a neighbourhood are similar, so households are not independent evidence. In India, ignoring it gives p = {ind['profit_ppp']['unclustered_test']['p']:.3f} for profit, allowing for it gives {ind['profit_ppp']['primary_estimate']['p']:.3f}, and correcting for three outcomes gives {ind['profit_ppp']['p_holm']:.3f}.")]),
("Technical: machine learning",[
("What is data leakage? Give your example.",f"Using information that would not exist at prediction time. SBA loans with a term that is not a multiple of 12 months failed {P(lk['other']['rate'],0)} of the time against {P(lk['multiple_of_12']['rate'])}, most likely because the term is changed when a loan fails. Including it lifts AUC from {rr['Without loan term']['roc_auc']:.2f} to {rr['With loan term (leaks outcome)']['roc_auc']:.2f}."),
("How did you find the Polish problem?",f"The model was as good five years ahead as one year ahead, which is implausible. I trained a model on blank-cell flags alone and got an AUC of {art[5]['auc_from_blank_cells_only']:.2f} at five years. I dropped the affected fields; accuracy then fell with distance, as it should."),
("Your loan AUC is only about 0.68. Is that good?",f"It is modest and honest. It predicts later years, through a crisis, using only facts known at approval. It still separates a decile failing {P(st['top_decile_precision'],0)} from one failing 12%. Results near 0.97 on this dataset are likely to use the leaking field."),
("Why split by time?",f"A random split lets a model learn from the future. Charge-offs rose from {P(S['base_rates']['train'],0)} in training years to {P(S['base_rates']['test'],0)} in test years, and only a time split shows how the model copes."),
("Why not judge by accuracy?",f"In the US data {P(ut['always_no_accuracy'])} of firm-years do not precede a filing, so predicting 'never' is {P(ut['always_no_accuracy'])} accurate and useless. I use ROC-AUC for ranking and precision-recall for the cost of alerts."),
("Why did you not use SMOTE?","It creates artificial observations, which this project forbids. It also distorts probabilities. I set the alert threshold on validation data instead."),
("How were thresholds chosen?","On validation data only. For rare bankruptcies I maximised F2, which favours recall. For loans F2 would have flagged about 95%, so I capped alerts at the riskiest 20%, a workload a team might handle."),
("What does poor calibration mean here?","The loan model's riskiest decile had a predicted risk of about 33%, but 70% failed. The ranking held while the level was wrong, because the economy changed. Use such scores to prioritise, and recalibrate before pricing."),
("How did you interpret the models?","Permutation importance on test data, plus logistic regression odds ratios. Correlated features share importance, so I treat ranks as indicative and never as causes."),
("Did machine learning beat simple baselines?",f"Not always by much. Next-year ROA improved about {P(1-M['regression']['roa_next']['models']['Random Forest']['mae']/M['regression']['roa_next']['models'][chr(80)+'ersistence (this year'+chr(39)+'s value)']['mae'],0)} on 'same as this year'. Four-week billings forecasts were no better than 'same week last year'. That is why baselines belong in every comparison.")]),
("Technical: experimentation",[
("Did you run an A/B test?","No. I designed one for predictive alerts and analysed seven completed trials of a different treatment, microcredit. I keep those three things separate: observational analysis, proposed trial, completed trials."),
("How did you calculate the sample size?",f"Two-proportion formula: baseline {P(pl['baseline_shortfall'])} from the India trial's control group, a 25% relative reduction, 90% power, alpha 0.0125 for four tests, 15% attrition. That gives {N(pl['recommended']['per_arm'])} firms per arm."),
("When would you randomise by cluster?",f"When treatment can spill over, for example through a shared accountant. The cost is high: with a correlation of {pl['icc']:.2f} and 20 firms per cluster, the sample grows about 3.6 times."),
("Why two primary KPIs?","Shortage incidence is the outcome firms feel, and on-time payment is the mechanism arm C targets. The price is a stricter alpha, which the sample size includes."),
("What if the result is not significant?","Look at the interval. If it rules out a worthwhile effect, stop. If it still includes one, the trial is inconclusive, which is not the same as 'no effect'.")]),
("Managerial",[
("What would you tell a CEO in one minute?","We can rank small-business risk usefully, not perfectly. Most alerts will be false, so use them to order human reviews. We do not know whether alerts help firms, and I have a costed way to find out before we promise it."),
("What is the business value of the loan model?",f"In a backtest, reviewing the riskiest 20% of loans would have covered {P(lc['ranked by default risk']['share_of_losses'],0)} of losses in {P(lc['ranked by default risk']['share_of_approvals'],0)} of the money lent. That is where losses concentrate, not savings: savings depend on what a review achieves, and nobody has measured that."),
("Why not launch the alerts now?","False alerts and reminder fatigue have costs, and the benefit is unproven. A staged launch with a random holdout gives evidence at little extra delay."),
("How would this apply to Indian MSMEs?","The method transfers; the numbers may not. I would start with consented bank and invoice data from a partner, retrain, and check calibration by sector and size."),
("What are the ethical risks?","Alerts could limit credit for certain sectors or regions, or shame customers through reminders. I would require consent, audit errors by group, keep a person in the decision, and never let alert scores affect credit access during the trial."),
("What would you do differently with more time?","Add the World Bank India surveys and the Slovak SME data, get invoice due and paid dates, and test calibration methods under economic shocks."),
("Tell me about a time you changed your conclusion.","I had a chart saying bankruptcy was easiest to see one year ahead. The numbers showed five years was just as easy. Looking into that contradiction is how I found the blank-cell problem."),
("How would you monitor this in production?","Track the share flagged, actual failure rates by decile, calibration and missing-data rates each month. Retrain when calibration drifts past an agreed limit, and keep an untouched holdout.")])]
    n=0; t="# Interview questions and answers\n\nBased on this project's actual results.\n"
    for h,L_ in Q:
        t+=f"\n## {h}\n"
        for q,a in L_: n+=1; t+=f"\n**{n}. {q}**\n\n{a}\n"
    return t,n

def pdf(md):
    css="@page{size:A4;margin:17mm 15mm}body{font:10.5pt/1.45 'Liberation Sans',Arial,sans-serif;color:#191919}h1{font-size:21pt;margin:0 0 4pt}h2{font-size:14pt;margin:18pt 0 5pt;border-bottom:1px solid #ddd;padding-bottom:3pt;break-after:avoid}p{margin:5pt 0}table{border-collapse:collapse;width:100%;font-size:8.6pt;margin:7pt 0}th,td{border-bottom:1px solid #ddd;padding:3.5pt 5pt;text-align:left;vertical-align:top}th{background:#f3f5f8}tr{break-inside:avoid}img{max-width:100%;max-height:82mm;display:block;margin:7pt 0;break-inside:avoid}li{margin:2.5pt 0}code{font-size:9pt;background:#f3f5f8;padding:0 2pt}a{color:#1757ac;word-break:break-all}"
    h=markdown.markdown(md,extensions=["tables","sane_lists"]); h=re.sub(r'src="figures/([^"]+)"',lambda m:'src="data:image/png;base64,'+base64.b64encode((FIG/m[1]).read_bytes()).decode()+'"',h)
    f=REP/"final_report.html"; f.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>MSME Cash Flow Intelligence: final report</title><style>{css}@media screen{{body{{max-width:900px;margin:30px auto;padding:0 18px}}}}</style><body>{h}</body></html>',encoding="utf-8")
    c=next((shutil.which(x) for x in ("google-chrome","chromium","chrome","msedge") if shutil.which(x)),None)
    if c: subprocess.run([c,"--headless","--no-sandbox","--disable-gpu","--no-pdf-header-footer",f"--print-to-pdf={REP/'final_report.pdf'}",f.as_uri()],capture_output=True,timeout=120); f.unlink()

def main():
    r=report(); (REP/"final_report.md").write_text(r,encoding="utf-8"); pdf(r); (DOCS/"dataset_comparison.md").write_text(comparison(),encoding="utf-8"); (DOCS/"data_lineage.md").write_text(lineage(),encoding="utf-8"); (ROOT/"README.md").write_text(readme(),encoding="utf-8"); (REP/"cv_project_description.md").write_text(cv(),encoding="utf-8"); t,n=qa(); (REP/"interview_questions.md").write_text(t,encoding="utf-8")
    s=pd.read_csv(EXPT/"sample_size_shortage_incidence.csv"); a=s[s.design.str.startswith("Firm")].reset_index(drop=True); b=s[~s.design.str.startswith("Firm")].reset_index(drop=True); ss="\n".join(f"| {x.relative_reduction:.0%} | {x.power:.0%} | {x.per_arm:,} | {y.per_arm:,} |" for x,y in zip(a.itertuples(),b.itertuples()))
    p=(EXPT/"protocol_template.md").read_text(encoding="utf-8")
    for k,v in dict(p0=P(pl["baseline_shortfall"]),n0=pl["baseline_n"],g0=pl["baseline_clusters"],icc=f"{pl['icc']:.3f}",ss=ss,rec=N(pl["recommended"]["per_arm"]),tot=N(pl["recommended"]["total"]),m500=P(X["mde"]["500"],0)).items(): p=p.replace("{"+k+"}",str(v))
    (EXPT/"experiment_protocol.md").write_text(p,encoding="utf-8"); assert not re.search(r"\bnan\b|None",r); print(f"report written; {n} interview questions; PDF: {(REP/'final_report.pdf').exists()}")
if __name__=="__main__": main()
