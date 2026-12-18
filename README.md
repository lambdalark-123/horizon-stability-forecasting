# Does error growth across forecast horizons measure horizon stability?

Code, results and figures for the paper *"Does error growth across forecast horizons measure horizon stability? An information-matched evaluation of deep, linear and boosted direct multi-horizon forecasters"* (Rayala et al., 2026, under preparation).

## What is here
- `code/horizon_harness_v2.py` -- LSTM, TFT-style network, DLinear (each with and without a last-value anchor), persistence baselines, information-lag ablation, moving-block bootstrap. Runs on Delhi, ETTh1, ETTh2, Electricity, Weather.
- `code/cpu_experiments.py` -- first version of the ridge and LightGBM experiments (Delhi, ETTh1, ETTh2).
- `code/cpu_extensions.py` and `code/analyze_ext.py` -- ridge and LightGBM on all five datasets with RMSE, MAE and MASE denominators, four rolling-origin folds, and the paired block bootstrap with Holm correction. Run `python cpu_extensions.py main` then `python cpu_extensions.py rolling`, then `python analyze_ext.py` (files `delhi.csv`, `ett_ETTh1.csv`, `ett_ETTh2.csv`, `electricity.csv`, `weather.csv` in the working directory; the scripts import `horizon_harness_v2.py`).
- `code/synthetic_theory.py` -- AR(1) check of the closed-form growth results (Section 4).
- `code/make_figures.py` -- figures 1-6.
- `results/` -- per-run RMSE (and MAE where stored) for every neural model, lag and seed; `summary_by_lag.csv` is the basis of Table 10. `results/direct_models/` holds the ridge and LightGBM outputs, the bootstrap table and the rolling-origin summary (Section 6.9).
- `data_README/DATA.md` -- where each dataset comes from. Raw data are not redistributed.

## Run
```bash
pip install -r requirements.txt
# one dataset per session (the TFT-style network is slow on long inputs)
HH_DATASETS=Electricity HH_OUT=out_electricity HH_ELECTRICITY=path/to/electricity.csv HH_SEEDS=5 python code/horizon_harness_v2.py
```
Environment switches: `HH_DATASETS`, `HH_MODELS`, `HH_SEEDS`, `HH_OUT`, `HH_TFT_LR`, `HH_ELECTRICITY`, `HH_WEATHER`. Every finished run is written to `HH_OUT/runs_log.csv` immediately.

## Known limits
- `code/make_figures.py` still reads files from the authors' working folders and needs its paths edited before it runs.
- Weather TFT+anchor was run at lag 0 only; Electricity TFT+anchor at lag 1 has 3 seeds.
- The TFT-style network is a compact re-implementation, not the published TFT.

## Citation
Cite the Zenodo DOI of the release once it exists (see the repository's *Releases* page).

## Licence
Code: MIT. Data: see `data_README/DATA.md`.
