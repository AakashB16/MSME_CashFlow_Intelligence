# Evaluating the Impact of Predictive Financial Alerts on MSME Financial Preparedness

**Status: proposed prospective trial. It has not been run. No assignments, outcomes or results exist.**

| Category | What this project contains |
|---|---|
| Real observational analysis | SBA loans, US and Polish firms, one UK retailer. Associations and predictions only. |
| Proposed experiment | This protocol. |
| Completed randomised experiments | Seven microcredit trials. Real, but a **different** intervention: access to loans, not alerts. |

## 1. Research question
Among consenting MSMEs, do predictive cash-flow alerts reduce the share of firms that run short of cash over six months, and does adding tailored advice and smart payment reminders help further?

## 2. Hypotheses
For each treatment arm T (B, C) and each primary KPI, against control A:
- H0: rate(T) = rate(A)
- H1: rate(T) ≠ rate(A), two-sided

C versus B is a planned secondary comparison.

## 3. Arms and delivery
| Arm | Delivery |
|---|---|
| A Control | Existing monthly report; standard payment reminders |
| B Alerts | A, plus a predicted-shortage alert at least 14 days ahead, by app and SMS, at most two a week |
| C Alerts + advice | B, plus one to three tailored actions per alert, plus reminders timed to each customer's payment history |

Freeze the model version before launch. Log every alert with its score, send time, delivery and open status. In arm A, compute scores but do not show them, so alert accuracy can be compared fairly between arms.

## 4. KPIs
| Role | KPI | Definition |
|---|---|---|
| Primary | Cash-flow shortage incidence | Firm has at least one day when the closing bank balance is below the next seven days' committed payments, during months 1-6 |
| Primary | On-time payment rate | Firm-level share of its customers' invoices paid by the due date, months 1-6 |
| Secondary | Payment delay | Mean days past due, paid and unpaid invoices |
| Secondary | Outstanding receivables | Open invoice value at month end / trailing 3-month sales |
| Secondary | Preparedness | Index fixed before launch: buffer days, forecast kept, credit line arranged |
| Secondary | Forecast accuracy | 1 - weighted absolute percentage error, 4 weeks ahead |
| Guardrail | False-alert rate | Alerts not followed by a shortage within 14 days / alerts |
| Guardrail | Opt-out rate | Firms switching alerts off / firms alerted |
| Guardrail | Cost | Delivery and support cost per treated firm |
| Guardrail | Complaints | From firms, and from their customers about reminders |

## 5. Eligibility
Include: registered MSME; 12 months or more of linked bank and invoice data; 10 or more credit invoices a month; written consent from an authorised person. Exclude: open insolvency proceedings, another cash-flow pilot, or shared ownership or bank account with an enrolled firm.

## 6. Randomisation
Unit: the firm. Ratio 1:1:1 in permuted blocks, stratified by sector (4 groups) and size (micro, small, medium). Generate the list with a logged seed before launch and conceal it from sales and support staff. If one adviser or accountant serves many firms, advice can spill over; then randomise by adviser and use the cluster sample sizes.

## 7. Sample size
Inputs measured in real data: **18.7%** of Indian business owners in the control group of a completed trial spent more than they earned (926 owners, 52 neighbourhoods), with an intra-cluster correlation of **0.136**. That measure is a proxy, not the shortage definition above, so replace it with the pilot month's rate before launch.

Two arms x two primary KPIs gives four tests, sized at alpha = 0.05/4 = 0.0125. Attrition allowance: 15% (assumption).

| Reduction to detect | Power | Per arm, firm-level | Per arm, clusters of 20 |
|---|---|---|---|
| 15% | 80% | 4,770 | 17,080 |
| 15% | 90% | 6,109 | 21,877 |
| 20% | 80% | 2,623 | 9,390 |
| 20% | 90% | 3,359 | 12,027 |
| 25% | 80% | 1,639 | 5,867 |
| 25% | 90% | 2,099 | 7,515 |
| 30% | 80% | 1,110 | 3,973 |
| 30% | 90% | 1,421 | 5,088 |
| 40% | 80% | 591 | 2,116 |
| 40% | 90% | 757 | 2,710 |

**Recommended: 2,099 firms per arm (6,297 in total)**, which detects a 25% relative reduction with 90% power. If only 500 firms per arm can be analysed, the smallest detectable reduction is about 45%.

On-time payment rate: no public dataset gives a baseline for Indian MSMEs, so `sample_size_on_time_payment.csv` covers assumed baselines of 40-70%.

## 8. Significance and power
Family-wise alpha 0.05, two-sided, 90% power. Holm's correction in the analysis (never less powerful than the Bonferroni level used for sizing).

## 9. Duration
One baseline month, six months of treatment, three months of follow-up. Six months covers two quarterly cycles. Do not stop early for benefit unless an alpha-spending rule is added before launch. An independent monitor may stop for harm.

## 10. Data required
`data_requirements.csv` lists every field. Analysis cannot start without: assignment log, consent log, daily balances, invoices with issue, due and paid dates, alert log, cost log.

## 11. Statistical analysis plan
1. **Population:** every randomised firm, in its assigned arm (intention to treat). Per-protocol results are supporting only.
2. **Checks first:** sample-ratio mismatch (chi-square; stop and investigate if p < 0.001), baseline balance, missingness by arm.
3. **Primary estimate:** difference in rates with a 95% CI, from a regression on treatment with pre-specified baseline covariates (Lin 2013), robust or cluster-robust errors.
4. **Supporting tests:** two-proportion z and chi-square (binary), Welch t (continuous), ANOVA across the three arms.
5. **Repeated monthly outcomes:** GEE with an exchangeable correlation, clustered by firm.
6. **Multiplicity:** Holm across the four primary tests. Secondary outcomes are labelled exploratory.
7. **Missing outcomes:** report by arm; repeat with worst-case bounds.
8. **Subgroups fixed now:** size, sector, baseline risk tertile. Interaction tests only.

`analyse_experiment.py` implements steps 2-6. It stops if required fields are missing. It has been tested on the real India trial data (`example_input_india_rct.csv`), not on simulated data.

## 12. Rollout rule
| Evidence | Decision |
|---|---|
| Shortage falls, Holm p < 0.05, CI excludes a reduction smaller than 10% relative, guardrails pass, net benefit > 0 | Roll out that arm |
| Significant, but the CI includes trivially small effects | Extend or roll out in stages with a holdout |
| Not significant, CI excludes a 25% reduction | Do not roll out |
| Not significant, CI includes a 25% reduction | Inconclusive: do not claim "no effect" |
| Any guardrail fails: opt-outs above 10%, false alerts above 60%, or complaints more than 1 point above control | Fix before any rollout |

Net benefit per firm = (reduction in shortage rate x cost of one shortage) - cost per treated firm. The guardrail limits and both cost inputs are business judgements to agree before launch.

## 13. Ethics
Informed consent, data minimisation, the right to withdraw, no effect on access to credit, and compliance with India's Digital Personal Data Protection Act 2023. Offer the better arm to controls afterwards. Register the trial before the first assignment.
