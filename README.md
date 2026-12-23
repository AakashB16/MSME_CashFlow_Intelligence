# MSME Cash Flow Intelligence and Financial Distress Prediction

Early warning of financial distress in small businesses, built only on real public data: SQL database, statistics, machine learning, an experiment protocol and Tableau dashboards.

## Main results
| Question | Result |
|---|---|
| Can small-business loan failure be predicted? | AUC 0.68 on later years; the riskiest decile failed 70% against 42% overall |
| Can bankruptcy be predicted a year ahead? | AUC 0.88 (Poland), 0.92 (US listed firms; Altman Z: 0.79) |
| Are popular benchmarks trustworthy? | No. The SBA loan term leaks the outcome (AUC 0.72 to 0.97). Polish blank cells do too (0.94 falls to 0.88 once controlled) |
| Do predictive alerts help MSMEs? | **Unknown.** The trial is designed (2,099 firms per arm), not run |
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
Raw data are not included, so first place the files listed in `data/README.md` in `data/raw`. The run then rebuilds the database, models and Tableau tables.

Python 3.11 or later. R is optional: with it, the trial data are re-extracted from the original file. The SQLite database is rebuilt by the run and is not kept in Git.

## Where things are
| Folder | Content |
|---|---|
| `data/raw` | Not in this repository because of size. `data/README.md` says where to get each file |
| `data/processed`, `data/external` | Created by the run |
| `database` | Schema, validation and analytic SQL |
| `src` | One script per module |
| `notebooks` | Six executed notebooks |
| `models` | Created by the run |
| `experiments` | Protocol, sample sizes, analysis template |
| `dashboards` | Tableau workbook, data, guide, browser preview |
| `reports` | Final report, figures and key results |
| `documentation` | Dataset comparison, lineage, feature dictionary, file fingerprints |

## Not verified
The Tableau workbook passes Tableau's official schema but has not been opened in Tableau. See `dashboards/TABLEAU_GUIDE.md`.

## Data credits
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
