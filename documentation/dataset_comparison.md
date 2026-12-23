# Dataset comparison and feasibility report

All files retrieved 2026-12-22 (UTC). Checks against publishers: `reports/results/source_checks.json`. Fingerprints: `documentation/raw_file_manifest.csv`.

## Selected datasets

### SBA National loan data
| Item | Detail |
|---|---|
| Original source | U.S. Small Business Administration; published by Li, Mickel & Taylor (2018) |
| Original link | https://doi.org/10.1080/10691898.2018.1434342 |
| Retrieved from | https://github.com/pengdsci/datasets/tree/main/SBAloan (9 parts) |
| Period | Approvals 1966-2014 |
| Observations | 899,164 |
| Variables | 27 (as analysed) |
| Geography | USA |
| Industry | All NAICS sectors |
| Data dictionary | data/raw/sba_national/LoanData-description.pdf |
| Missing values | 3.1% of cells; worst: ChgOffDate 82% |
| Licence | US Government data. The GitHub copy states no licence of its own |
| MSME-level? | Yes |

### American bankruptcy dataset
| Item | Detail |
|---|---|
| Original source | Lombardo et al., University of Parma |
| Original link | https://github.com/sowide/bankruptcy_dataset |
| Retrieved from | Same, commit 7f56a80 (July 2022) |
| Period | 1999-2018 |
| Observations | 78,682 |
| Variables | 21 (as analysed) |
| Geography | USA |
| Industry | All SIC divisions |
| Data dictionary | features.py, confirmed by identities |
| Missing values | 0.0% of cells; worst: company_name 0% |
| Licence | CC BY 4.0. Cite both papers |
| MSME-level? | No: NYSE and NASDAQ firms |

### Polish companies bankruptcy
| Item | Detail |
|---|---|
| Original source | S. Tomczak, UCI; original source EMIS |
| Original link | https://archive.ics.uci.edu/dataset/365 |
| Retrieved from | https://github.com/pengdsci/datasets (ARFF) |
| Period | Bankrupt 2000-12; surviving 2007-13 |
| Observations | 43,405 |
| Variables | 65 (as analysed) |
| Geography | Poland |
| Industry | Mainly manufacturing in the source study; no code in the file |
| Data dictionary | data/external/polish_variables.csv |
| Missing values | 1.5% of cells; worst: X37 44% |
| Licence | CC BY 4.0 |
| MSME-level? | Not stated |

### Online Retail II
| Item | Detail |
|---|---|
| Original source | D. Chen, UCI |
| Original link | https://archive.ics.uci.edu/dataset/502 |
| Retrieved from | https://github.com/allanvc/onlineretail2 (donor's permission) |
| Period | 1 Dec 2009 - 9 Dec 2011 |
| Observations | 1,067,371 |
| Variables | 8 (as analysed) |
| Geography | UK seller |
| Industry | Online giftware |
| Data dictionary | data/raw/online_retail_ii/README.md |
| Missing values | 2.9% of cells; worst: CustomerID 23% |
| Licence | CC BY 4.0 at UCI. The R-package copy asks for non-commercial use |
| MSME-level? | Yes: about 80 staff |

### Seven microcredit RCTs
| Item | Detail |
|---|---|
| Original source | Original trial authors; compiled by Meager (2019) |
| Original link | https://doi.org/10.1257/app.20170299 |
| Retrieved from | https://github.com/wwiecek/baggr |
| Period | Endline 12-36 months after rollout |
| Observations | 40,267 |
| Variables | 22 (as analysed) |
| Geography | Bosnia, Ethiopia, India, Mexico, Mongolia, Morocco, Philippines |
| Industry | Household businesses |
| Data dictionary | data/raw/microcredit_rcts/microcredit.Rd |
| Missing values | 11.4% of cells; worst: consumerdurables 65% |
| Licence | GPL-3 (package). Cite the original studies |
| MSME-level? | Household microenterprises |

## Feasibility matrix
Y = supported, P = partly, - = not available.

| Requirement | SBA | US public | Polish | Retail | RCTs |
|---|---|---|---|---|---|
| Confirmed small businesses | Y | - | ? | Y (one) | Y |
| Full financial statements | - | Y | ratios | - | - |
| Revenue and expenses over time | - | Y | - | Y (revenue) | - |
| Cash-flow data | - | - | - | P (billings) | P (recalled) |
| Receivables | - | Y | ratios | - | - |
| Trade payables | - | - | - | - | - |
| Debt | Y | Y | ratios | - | P |
| Loan repayment | Y | - | - | - | - |
| Distress label | charge-off | bankruptcy | bankruptcy | - | - |
| Industry | Y | Y | - | - | - |
| Repeated observations | - | Y | - | Y | - |
| Randomised treatment | - | - | - | - | Y |
| **Used for modules** | 3, 5, 7, 8 | 3, 4, 5, 7, 8 | 3, 5, 8 | 5, 7 | 6, 7, 8 |

## Considered and not used
| Dataset | Reason | Link |
|---|---|---|
| World Bank Enterprise Survey, India 2022 (9,376 firms, 331 variables) | Site blocked from the build environment. A one-off survey with no default label. **Best next addition** | https://microdata.worldbank.org/catalog/6500 |
| World Bank Micro Firms Survey, India 2022 (998 firms, 237 variables) | Same | https://microdata.worldbank.org/catalog/6495 |
| Slovak SME bankruptcy (Drotar et al., 2019) | Confirmed SMEs, but the Mendeley host was blocked. Only 4-30 bankruptcies per sector-year | https://doi.org/10.1016/j.dib.2019.104360 |
| RBI database; Ministry of MSME; data.gov.in | Hosts blocked, so not inspected. As published these are mainly aggregate tables, not firm records | https://data.rbi.org.in/ |
| Taiwanese bankruptcy (UCI 572) | Listed companies again; adds no MSME coverage | https://archive.ics.uci.edu/dataset/572 |
| UK payment-practices reports | Host blocked. Covers large payers, not the small firms waiting to be paid | https://check-payment-practices.service.gov.uk/export/ |
| Kaggle invoice-payment files | No original publisher could be verified, so excluded under the data rules | - |

## Rules applied
Datasets are never merged across populations. Bankruptcy, loan charge-off and cash shortfall keep their own names. No value was simulated, and no missing variable was invented.
