# MSME Cash Flow Intelligence and Financial Distress Prediction
**Final research and business report**

## 1. Executive summary
This project tests, on real data only, how far public data can support early warning of financial distress in small businesses.

**What the evidence supports**

- **Small-business loan failure is partly predictable.** A model trained on loans approved in FY2001-05 ranked FY2007-08 loans with an AUC of 0.68. The riskiest tenth failed 70% of the time, against 42% overall.
- **Profitability, debt and liquidity separate failing firms from healthy ones.** One year before bankruptcy, the median Polish firm had a current ratio of 0.96, against 1.71 for survivors, and debt of 72% of assets, against 44%.
- **Two widely used datasets flatter their models.** In the SBA data, the loan-term field reveals the outcome and lifts AUC from 0.72 to 0.97. In the Polish data, blank cells alone predict five-year bankruptcy with an AUC of 0.87. Both are removed here.
- **We did not find a public trial of predictive alerts.** We therefore make no claim that alerts work. A full protocol is supplied, needing about 2,099 firms per arm.

**What it does not support:** any statement about Indian MSMEs' ratios or failure rates. No firm-level Indian dataset could be used (section 4).

## 2. Business problem
India's Economic Survey 2025-26 put money locked in delayed payments to MSMEs at about Rs 8.1 lakh crore [9]. Since April 2025, a medium enterprise can have turnover up to Rs 500 crore and investment up to Rs 125 crore [10]. A fintech serving these firms needs to know which ones are becoming vulnerable, how early that shows, and whether warning them changes anything. The first two are prediction questions. The third needs an experiment.

## 3. Research objectives
| Question | Short answer | Type of evidence |
|---|---|---|
| What distinguishes healthy from distressed firms? | Mostly profitability, debt and working capital | Observed (Polish firms) |
| Which businesses are at higher risk? | Every test-set entity has a score; the top SBA decile failed 70% of the time | Predictive |
| Can distress be predicted from history? | Yes, unevenly: AUC 0.68 for loans, 0.88 for Polish firms, 0.92 for US listed firms | Predictive |
| Which ratios matter most? | Quick ratio, sales margin and retained earnings (Poland); market value and EBITDA to liabilities (US) | Predictive, not causal |
| Can performance be forecast? | Slightly better than assuming no change; one retailer's weekly billings to within 15% | Predictive |
| How can firms prepare better? | See section 16 | Proposed |
| How can experiments measure interventions? | See sections 12-13 | Protocol, plus real completed trials |

## 4. Dataset selection and source verification
No public dataset covers MSMEs with statements, cash flows, receivables, distress labels and an experiment. Five real datasets are used for **separate** questions and never merged.

| Dataset | MSME? | Rows | Content | Outcome |
|---|---|---|---|---|
| SBA National | Yes | 899,164 | US small-business loans, 1966-2014 | Loan charge-off |
| US public companies | **No**: listed | 78,682 | Statements, 1999-2018 | Bankruptcy filing |
| Polish companies | Unknown | 43,405 | 64 ratios, 2000-2013 | Bankruptcy |
| Online Retail II | Yes, about 80 staff | 1,067,371 | One UK retailer's invoices, 2009-11 | No label |
| Microcredit RCTs | Household microenterprises | 40,267 | Seven randomised trials | Profit, revenue, expenses |

**Verification.** 14 of 15 checks against publishers' figures match. The exception: the US file has 8,971 firm IDs, while its paper reports 8,262. The original government and university sites were blocked from the build environment, so files came from the authors' own repository or public GitHub copies, each checked against the publisher's stated counts and fingerprinted (SHA-256).

**A corrupted release was avoided.** The US authors re-uploaded their file in April 2024. In that version about 70% of the values are exactly 1,000 times too large, because decimal points were lost, and the columns are in a different order. We use the July 2022 original, confirmed by accounting identities that hold in over 99.99% of rows.

**Not used, and why.** The World Bank's India 2022 survey (9,376 firms) is the best next source, but its firm-level file could not be reached from here. The Slovak SME bankruptcy dataset fits the topic closely but was also unreachable. RBI and Ministry of MSME sites were blocked too; their releases are mainly aggregate tables. See `documentation/dataset_comparison.md`.

## 5. Data dictionary
`documentation/feature_dictionary.csv` gives the formula, source columns, meaning and missing rate of each of the 32 engineered features. `data/external/polish_variables.csv` defines X1-X64. `documentation/profile_*.csv` profiles every raw variable. `documentation/data_lineage.md` traces each one to its source.

## 6. Data preprocessing
- **Labels.** The US file marks all 5,220 yearly rows of a failed firm as failed. Only the last row precedes the filing, so only 609 rows are positive here.
- **Loan sample.** Resolved loans approved FY2001-08, when industry and location codes are consistently filled.
- **Duplicates.** 34,335 repeated retail lines and 401 repeated Polish statements removed.
- **Missing values.** Ratios with an invalid denominator stay missing. Models impute medians learned from training data only.
- **Outliers.** Winsorised at 1% and 99%, with limits learned from training data in models.

**Not computed, because the inputs do not exist:** operating cash flow, payables turnover, the cash conversion cycle, and US interest coverage. The operating cycle (receivable days plus inventory days) is reported instead.

## 7. Exploratory analysis

![SBA charge-off rate by approval year](figures/01_sba_default_trend.png)

Charge-offs rose from 18% of FY2001-05 loans to 42% of FY2007-08 loans. Recent rates are overstated somewhat, because loans still being repaid are not in the file.

![Charge-off rate by sector](figures/02_sba_sector.png)

![US listed-firm trends](figures/04_us_trends.png)

**Small listed firms are not a stand-in for MSMEs.** Those with sales under $50m and assets under $43m had a median operating margin of -58% in 2014-18. Many have little revenue. The typical MSME is not like this.

## 8. Statistical findings
Large samples make tiny differences "significant", so effect sizes lead. Every p-value below is two-sided.

**Welch t-tests, Polish firms one year ahead** (unequal variances; Holm-corrected; Mann-Whitney run as a check on skewed data)

| Ratio | Median, bankrupt | Median, surviving | t | Mean difference (95% CI) | p, t-test | p, Mann-Whitney | Cohen's d |
|---|---|---|---|---|---|---|---|
| Return on assets | -0.07 | 0.05 | -14.8 | -0.18 (-0.20 to -0.15) | <&nbsp;0.001 | <&nbsp;0.001 | -0.91 |
| Operating margin | -0.03 | 0.04 | -12.8 | -0.14 (-0.16 to -0.12) | <&nbsp;0.001 | <&nbsp;0.001 | -0.80 |
| Debt / assets | 0.72 | 0.44 | 12.6 | 0.34 (0.29 to 0.40) | <&nbsp;0.001 | <&nbsp;0.001 | 0.78 |
| Working capital / assets | -0.01 | 0.23 | -12.1 | -0.31 (-0.36 to -0.26) | <&nbsp;0.001 | <&nbsp;0.001 | -0.74 |
| Sales growth ratio | 0.91 | 1.12 | -11.8 | -0.24 (-0.28 to -0.20) | <&nbsp;0.001 | <&nbsp;0.001 | -0.71 |
| Short-term liability days | 125.54 | 71.64 | 10.6 | 114.90 (93.56 to 136.25) | <&nbsp;0.001 | <&nbsp;0.001 | 0.68 |
| Retained earnings / assets | -0.01 | 0.00 | -10.5 | -0.30 (-0.35 to -0.24) | <&nbsp;0.001 | <&nbsp;0.001 | -0.64 |
| Quick ratio | 0.47 | 1.12 | -4.4 | -0.73 (-1.06 to -0.41) | <&nbsp;0.001 | <&nbsp;0.001 | -0.24 |
| Current ratio | 0.96 | 1.71 | -3.9 | -0.84 (-1.27 to -0.42) | <&nbsp;0.001 | <&nbsp;0.001 | -0.21 |
| Inventory days | 37.33 | 38.64 | 2.2 | 6.91 (0.60 to 13.21) | 0.087 | 0.662 | 0.12 |
| Interest coverage | -1.29 | 1.02 | -2.2 | -57.40 (-108.91 to -5.90) | 0.087 | <&nbsp;0.001 | -0.11 |
| Receivable days | 48.23 | 59.08 | 0.8 | 3.28 (-4.61 to 11.17) | 0.414 | <&nbsp;0.001 | 0.05 |


![Effect sizes](figures/05_distress_effect_sizes.png)

**Reading it:** firms that failed were losing money and owed more, and carried far more short-term debt relative to sales. Average receivable days did not differ, though the typical bankrupt firm had somewhat fewer (median 48 against 59), so slow collection was not the mark of failure in this sample. Interest coverage is unreliable here because it is blank for 30% of bankrupt firms but 5% of survivors.

| Test | Why, and assumptions | Result (95% CI) | Business reading |
|---|---|---|---|
| Paired t: same US firms, 2007 vs 2009 | Repeated measures on the same firm; needs roughly normal mean differences | Current ratio change 0.003 (-0.08 to 0.08), t = 0.07, p = 0.948; debt to assets +0.116 (0.08 to 0.15), t = 6.9, p < 0.001 | Average liquidity held, but firms carried more debt. Covers survivors only. |
| Chi-square: sector and charge-off | Two categorical variables; expected counts above 5 | chi2(19) = 4,820, p < 0.001, Cramer's V = 0.10 | Real but modest link. Sector alone is a weak screen. |
| Two-proportion z: new vs existing firms | Two independent rates, large samples | 26.6% vs 26.0%, difference 0.56 points (0.28 to 0.84), z = 3.9, p < 0.001 | Statistically clear, practically negligible. |
| ANOVA: current ratio by industry, 2018 | More than two groups; log scale. Variances differed, so Welch's version also run | F(7, 2,700) = 38.7, p < 0.001; Welch F = 38.0; eta squared = 0.09 | Compare firms with their own industry, not one cut-off. |
| Spearman correlation: 2017 ratio, 2018 ROA | Monotonic link, one row per firm | Operating margin 0.71 (0.69 to 0.73); current ratio 0.06 (0.02 to 0.09) | Past margin says far more about future profit than liquidity does. |
| OLS: next-year ROA | Linear, errors clustered by firm, year effects; all VIFs below 3.3 | R-squared 0.55, n = 60,235; one SD higher ROA goes with +0.39 next year (0.37 to 0.42), t = 31.5 | Performance persists. |
| Logistic regression: loan charge-off | Binary outcome, errors clustered by state | Lender in the borrower's state: odds ratio 0.48 (0.42 to 0.56); doubling the loan: 0.90 (0.86 to 0.94) | An association. It may reflect lending programmes, not local knowledge. |

## 9. Financial modelling
32 features cover liquidity, leverage, profitability, efficiency, growth and volatility, each using only data available at the prediction date. Growth is left blank after a gap year. Altman's 1968 Z-score is computed as a benchmark.

## 10. Machine learning methodology
| Problem | Validation | Alert threshold |
|---|---|---|
| SBA loan charge-off | Train FY2001-05, validate FY2006, test FY2007-08 | Alert the top 20% by risk |
| US bankruptcy next year | Train to 2011, validate 2012-14, test 2015-18 (the authors' split) | Maximise F2 on validation |
| Polish bankruptcy within 1 year | Stratified 75/25 with 5-fold CV, as the file has no dates | Maximise F2 on cross-validation |

Models: logistic regression, decision tree, random forest, XGBoost. The model is chosen on validation AUC; thresholds never use test data. **One caution:** early test results prompted two design changes, the loan alert cap and the removal of the Polish fields, so the test figures are slightly less independent than a single untouched check. The outcomes are never relabelled as cash-flow shortage.

**Leaks removed**


![Loan term leakage](figures/03_term_leakage.png)

- **SBA loan term.** Loans whose term is not a multiple of 12 months failed 71% of the time, against 3.5% for the rest. The likely cause is that the term is overwritten when a loan fails. Using it lifts accuracy from 75% to 93%, which would not survive in live use.
- **Polish blank cells.** Fields blank at different rates in the two groups (X21, X27, X37) are dropped, and missing-value flags are off. AUC falls from 0.94 to 0.88.

![Blank cells and horizon](figures/15_horizon.png)

## 11. Model evaluation
Bold marks the model selected on validation data.

**SBA loan charge-off** (test: 111,107 loans, 42.2% failed)

| Model | Validation AUC | Test ROC-AUC (95% CI) | Test PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.635 | 0.631 (0.627-0.634) | 0.503 | 51.7% | 22.7% | 0.315 | 58.4% |
| Decision Tree | 0.659 | 0.668 (0.665-0.671) | 0.560 | 54.7% | 58.8% | 0.567 | 62.1% |
| **Random Forest** | 0.678 | 0.684 (0.681-0.687) | 0.591 | 63.2% | 33.2% | 0.435 | 63.6% |
| XGBoost | 0.677 | 0.685 (0.682-0.688) | 0.593 | 63.6% | 32.6% | 0.431 | 63.7% |

**US bankruptcy next year** (test: 12,282 firm-years, 119 filings, 1.0%)

| Model | Validation AUC | Test ROC-AUC (95% CI) | Test PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.898 | 0.853 (0.819-0.888) | 0.078 | 5.2% | 53.8% | 0.095 | 90.0% |
| Decision Tree | 0.793 | 0.841 (0.795-0.893) | 0.163 | 11.5% | 51.3% | 0.188 | 95.7% |
| Random Forest | 0.899 | 0.919 (0.895-0.944) | 0.261 | 16.4% | 50.4% | 0.248 | 97.0% |
| **XGBoost** | 0.902 | 0.917 (0.896-0.938) | 0.181 | 15.8% | 46.2% | 0.235 | 97.1% |

**Polish bankruptcy within one year** (test: 1,463 statements, 102 bankrupt)

| Model | Validation AUC | Test ROC-AUC (95% CI) | Test PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.826 | 0.850 (0.803-0.896) | 0.439 | 30.8% | 70.6% | 0.429 | 86.9% |
| Decision Tree | 0.792 | 0.834 (0.787-0.880) | 0.343 | 30.7% | 64.7% | 0.416 | 87.4% |
| Random Forest | 0.864 | 0.860 (0.821-0.901) | 0.419 | 36.5% | 64.7% | 0.466 | 89.7% |
| **XGBoost** | 0.878 | 0.877 (0.840-0.914) | 0.481 | 31.4% | 73.5% | 0.440 | 86.9% |


![ROC curves](figures/07_roc.png)

![Precision-recall curves](figures/08_pr.png)

**Which model suits the business?**

- **Why not accuracy:** flagging nobody scores 99.0% on the US data and catches no failures.
- **Loans:** random forest and XGBoost are level. Either works for ranking. Neither should set prices, because predicted risk was far too low once the crisis hit (below).
- **US firms:** XGBoost beats the Altman Z-score, 0.92 against 0.79. Even so, 84% of its alerts were false. Random forest had better test precision, but choosing it now would mean choosing on the test set.
- **For unlisted firms:** without market value, which MSMEs lack, AUC falls to 0.88. Among the smallest listed firms it was 0.73, from only 22 failures.

![Calibration](figures/11_sba_calibration.png)

![Feature importance](figures/09_importance.png)

**Predicting performance** (test years 2014-17 predicting 2015-18)

| Next-year target | Model | MAE | RMSE | R-squared |
|---|---|---|---|---|
| Return on assets | Persistence (this year's value) | 0.214 | 0.667 | 0.532 |
| Return on assets | Linear Regression | 0.219 | 0.584 | 0.641 |
| Return on assets | Random Forest | 0.209 | 0.576 | 0.651 |
| Return on assets | XGBoost | 0.210 | 0.581 | 0.645 |
| Current ratio | Persistence (this year's value) | 0.860 | 1.902 | 0.558 |
| Current ratio | Linear Regression | 0.875 | 1.728 | 0.635 |
| Current ratio | Random Forest | 0.836 | 1.677 | 0.656 |
| Current ratio | XGBoost | 0.836 | 1.673 | 0.658 |

Machine learning cut average error by only about 2% for ROA compared with assuming no change.

![Retailer forecast](figures/12_retailer_forecast.png)

**Weekly billings of one retailer.** XGBoost missed by 15.1% of billings one week ahead, against 16.5% for "same week last year". Four weeks ahead it was no better (16.6% against 16.5%). This is billings, not bank cash, and one firm over 40 test weeks.

**Segments.** K-means with three groups (silhouette 0.46) and Ward clustering broadly agree (adjusted Rand 0.78). Two groups scored higher (0.63) but only split off extreme firms.

| Segment | Firms | Current ratio | Debt / assets | ROA | Loss-making | Filed next year |
|---|---|---|---|---|---|---|
| Insolvent micro-caps | 142 | 0.05 | 10.19 | -6.55 | 96% | 4.9% |
| Cash-rich, pre-profit | 441 | 7.26 | 0.22 | -0.25 | 72% | 1.6% |
| Mainstream operating firms | 2,968 | 1.68 | 0.58 | 0.02 | 41% | 3.4% |

**Anomalies.** Isolation Forest flags 8% of later firm-years. They fail 1.6 times as often as average, yet include only 13% of bankruptcies. Unusual is not the same as distressed: use it for data checks, not risk scoring.

## 12. Experimental design
**The alerts trial is a proposal. It has not been run and has no results.** Three arms: A existing reports and reminders, B predictive alerts, C alerts with tailored advice and smart reminders. Firms are randomised 1:1:1 within sector and size.

Sizing uses real data: 18.7% of business owners in the Indian trial's control group spent more than they earned. Detecting a 25% relative fall with 90% power needs **2,099 firms per arm, 6,297 in total**, after 15% attrition and correction for four tests. The intra-cluster correlation was 0.14, so randomising groups of 20 firms would need about 3.6 times as many. The full protocol covers all 15 required items: `experiments/experiment_protocol.md`.

![Power curve](figures/14_power_curve.png)

## 13. A/B testing: real results from completed trials
We found genuine randomised data on small businesses, but for a different treatment: access to microcredit. It shows the method on real outcomes and says **nothing** about alerts.

**Check against the published India study [6].** Our sample sizes (6,239 and 6,685) and control means (Rs 745 and Rs 4,055) for profit and expenses match exactly. Our profit effect is Rs 426 (SE 316); theirs, with extra controls, is 354 (314).

**India, households already in business (1,955 with cash data, 103 neighbourhoods)**

| Outcome | Control | Effect (95% CI, clustered) | Relative | p, naive | p, clustered | p, Holm |
|---|---|---|---|---|---|---|
| Spent more than earned | 18.7% | +0.4 points (-6.6 to 7.3) | +2% | 0.837 | 0.917 | 0.917 |
| Profit, USD PPP per fortnight | 88.3 | +96.4 (3.7 to 189.2) | +109% | 0.020 | 0.042 | 0.125 |
| Revenue, USD PPP per fortnight | 628.6 | +132.0 (-173.4 to 437.4) | +21% | 0.193 | 0.393 | 0.787 |

**The lesson for A/B testing:** the profit gain looks significant if neighbourhood clustering is ignored (p = 0.020), is borderline with it (p = 0.042), and is not significant after correcting for three outcomes (p = 0.125).

![RCT effects](figures/13_rct_effects.png)

**Across seven countries,** the pooled effect on profit for existing businesses is +19.2 USD PPP per fortnight (-21.9 to 60.2), and on cash shortfall +1.6 points (-2.1 to 5.3). Neither excludes zero. In the Philippines alone, shortfalls rose by 9.3 points (4.5 to 14.1). That is an exploratory finding: more spending than income can also mean investment.

## 14. KPI measurement
`reports/results/kpi_framework.csv` lists 40+ KPIs, each tagged Observed, Predictive, Causal, or Needs the proposed trial. Trial KPIs have definitions but no values.

| Evidence | Example here | What it does not show |
|---|---|---|
| Correlation | Local lenders' loans fail less often | Not that switching lender would help |
| Prediction | High-score loans fail more often | Not why, nor that a warning would prevent it |
| Causation | Randomised trials of microcredit | Only that treatment, in those places |

**Business value, historical backtest.** Reviewing the riskiest 20% of FY2007-08 loans would have covered 14% of losses in 5% of the money lent: concentrated, but small, because risky loans are small. Ranking by risk times amount covers 63% of losses, but also 65% of lending, so it adds little focus. No savings figure is claimed, because nothing shows what a review would have prevented.

## 15. Tableau dashboards
| Dashboard | Content |
|---|---|
| 1 Financial health | Trends, liquidity, solvency, industry comparison; SBA charge-offs |
| 2 Distress monitoring | Risk bands, failure by decile, distress indicators, importance |
| 3 Experimentation | Labelled design prototype: protocol, power, sample size; completed trials shown separately |
| 4 Model performance | Metrics, ROC, precision-recall, confusion matrix, calibration |

The packaged workbook passes Tableau's official 2026.1 schema but **has not been opened in Tableau**, which was not available. `dashboards/dashboard_preview.html` shows the same dashboards in a browser and has been tested.

## 16. Business recommendations
**Supported by the data (associations and predictions)**

1. Watch profitability, debt and quick ratio together. Quick ratio was the Polish model's most used input.
2. Judge liquidity against industry peers. Typical current ratios ran from 1.0 in transport and utilities to 2.4 in manufacturing.
3. Use scores to order human reviews, not to decide. Most alerts are false when failures are rare.
4. Recalibrate at least quarterly and watch the overall failure rate.
5. Watch customer concentration. One retailer's top 10% of customers brought in 63% of its identified billings.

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
1. Li, M., Mickel, A., Taylor, S. (2018). "Should This Loan be Approved or Denied?" *Journal of Statistics Education* 26(1). https://doi.org/10.1080/10691898.2018.1434342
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
