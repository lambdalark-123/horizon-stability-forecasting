# Data sources (raw data are not redistributed here)

| Dataset | Source | How to obtain | Licence / terms |
|---|---|---|---|
| Delhi AQI (4 CAAQMS stations, daily, 2015-2025) | Central Pollution Control Board (CPCB), Government of India, CAAQMS portal | https://app.cpcbccr.com/ccr/#/caaqm-dashboard-all/caaqm-landing -- download, aggregate to daily means, build the long-format CSV | **TO FILL: quote the portal's terms of use.** Do not redistribute the raw files unless the terms allow it. |
| ETTh1, ETTh2 | Zhou et al., Informer (AAAI 2021) | https://github.com/zhouhaoyi/ETDataset | **TO FILL: check the licence on that repository.** |
| Electricity (321 clients, hourly 2012-2014) | UCI ElectricityLoadDiagrams20112014, hourly version from the LSTNet repository | https://github.com/laiguokun/multivariate-time-series-data | **TO FILL: check the UCI page.** The harness uses the first 20 clients as covariates and client MT_321 as target. |
| Weather (21 variables, 10-minute, 2020) | Max Planck Institute for Biogeochemistry, Jena | https://www.bgc-jena.mpg.de/wetter/ (the file used in Autoformer/PatchTST benchmarks) | **TO FILL: check the site's terms.** The harness replaces the -9999 missing-value codes by interpolation. |
