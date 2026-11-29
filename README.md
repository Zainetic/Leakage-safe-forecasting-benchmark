# Leakage-Safe Time-Series Forecasting Benchmark

A reproducible, strictly causal walk-forward time-series forecasting benchmark comparing classical baselines, `AutoARIMA`, `LightGBM` (direct multi-horizon), and zero-shot `amazon/chronos-bolt-small` on hourly French national electricity consumption, backed by automated adversarial leakage tests, local MLflow tracking, and an intentionally broken leakage negative control.

---

## 1. Problem

Time-series benchmarks frequently overstate model accuracy due to subtle look-ahead leakage: fitting scalers on the full series, using centered rolling windows, tuning hyperparameters on future folds, shuffling correlated timestamps via random $k$-fold cross-validation, or calling pretrained foundation models "zero-shot" on benchmark datasets present in their pretraining corpus.

This repository enforces **strict chronological causality** at every stage—data cleaning, feature engineering, scaling, inner hyperparameter tuning, and metric scaling—and proves it with automated invariance tests (`tests/test_leakage.py`) alongside a quantified negative-control demonstration (`just leakage-demo`).

---

## 2. Data

All provenance metadata is stored in [results/data_manifest.json](results/data_manifest.json).

### Primary Dataset: RTE éCO2mix France National Consumption (Hourly)
- **Source**: RTE éCO2mix via the public ODRÉ Explore v2.1 API (no API key), dataset `eco2mix-national-cons-def`.
- **Snapshot Query URL** (recorded in manifest):
  `https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-cons-def/exports/csv?select=date_heure%2Cdate%2Cheure%2Cconsommation%2Cnature&where=date_heure+%3E%3D+%272024-01-01T00%3A00%3A00Z%27&order_by=date_heure+asc`
- **Reproducibility Pin**: `src/data.py` pins `end_utc='2026-08-31T21:00:00Z'` by default (`--latest` refreshes newer RTE data, `just verify-data` checks local SHA-256 integrity against the manifest).
- **Snapshot Timestamp (UTC)**: `2026-11-28T21:25:43.146449+00:00` (`6,498,291` bytes, HTTP `200`).
- **Raw CSV SHA-256**: `a6c4c4d4bdee8089ff8c426f37e5e24cfc72d24dc16131dd77e1b4cbd6a7fe45`
- **DST & Causal Cleaning Audit** (`src/data.py`):
  - `93,500` raw sub-hourly rows (`46,751` empty `:15`/`:45` rows).
  - `12` UTC duplicate timestamps dropped across the 3 Spring-forward DST transitions (`2024-03-31`, `2025-03-30`, `2026-03-29`), where ODRÉ maps both phantom `02:xx` and real `03:xx` local slots onto `01:xxZ`; deterministic rule kept `03:xx` CEST observations.
  - `2` missing interior UTC hours (`2024-10-27T00:00:00+00:00` and `2025-10-26T00:00:00+00:00`, corresponding to Fall-back DST `02:00` CEST gaps), imputed strictly via **causal forward-fill** (`causal_forward_fill_only`, never backward-fill or centered interpolation).
  - Clean series: `23,374` continuous hourly UTC observations from `2024-01-01T00:00:00+00:00` to `2026-08-31T21:00:00+00:00` (min `30,367.5` MW, max `90,233.5` MW, mean `50,455.6136` MW).
- **Processed Parquet SHA-256**: `4e83a829851e5239080dfdf417f18d3a1df3eb3b99b5dd480f540bb0ebfbf575`

### Secondary Dataset (Sanity Check Only): M4 Hourly Subset
- **Source**: `datasetsforecast.m4.M4.load(group='Hourly')`.
- **Subset**: `100` of `414` series sampled with fixed `seed=42` (`91,440` rows, series lengths `748`–`1,008`).
- **Processed Parquet SHA-256**: `e0bb77ece0c6e27a6f263969deff81931ecceecec021badee2428f20eb552f5e`
- **Usage restriction**: M4 Hourly is in the Chronos pretraining benchmark suite and is **never** treated as a zero-shot evaluation.

---

## 3. Method

### Walk-Forward Validation Protocol (`src/validation.py`)
We use an **expanding-window** rolling-origin protocol with `12` origins spaced every `336` hours (14 days) from `2026-03-23T21:00:00Z` to `2026-08-24T21:00:00Z`, evaluated at horizons `H=24h` and `H=168h` (non-overlapping test windows, strictly `train_max_ds < test_min_ds`):

```text
Origin 0: [2024-01-01 00Z ... 2026-03-23 21Z (19,510h)] -> | Test H=24h / H=168h |
Origin 1: [2024-01-01 00Z ....... 2026-04-06 21Z (19,846h)] -> | Test H=24h / H=168h |
...
Origin 11:[2024-01-01 00Z .................. 2026-08-24 21Z (23,206h)] -> | Test H=24h / H=168h |
```

### Metrics & Statistical Significance
- **Primary Metric — MASE**: $\text{MAE}_{\text{test}} / \text{MAE}_{\text{in-sample seasonal naive }(m=24)}$, where the scaling denominator is recomputed **strictly on each origin's training window**.
- **Secondary Metrics**: RMSE (MW) and sMAPE ($\frac{200}{H}\sum \frac{|y - \hat{y}|}{|y| + |\hat{y}|}$).
- **Relative Improvement vs. `seasonal_naive_24`**: Computed per origin as $100 \times (\text{MASE}_{\text{snaive24}} - \text{MASE}_{\text{model}}) / \text{MASE}_{\text{snaive24}}$, summarized with mean, median, IQR, and min–max spread across origins.
- **Significance**: Two-sided Diebold–Mariano test with Harvey–Leybourne–Newbold (1997) small-sample correction (`diebold_mariano_hln`) on per-origin MAE loss differentials (`n=12` non-overlapping origins on RTE, `n=100` series on M4).

### Models (`src/models.py`, `src/features.py`)
1. **`naive`**: Persistence baseline ($\hat{y}_{t+h} = y_t$).
2. **`seasonal_naive_24` / `seasonal_naive_168`**: Repeats the last 24h or 168h of training data.
3. **`auto_arima`**: `statsforecast.models.AutoARIMA(season_length=24, max_p=2, max_q=2, max_P=1, max_Q=1, approximation=True, stepwise=True)` fit from scratch per origin.
4. **`lightgbm_direct`**: Pooled direct multi-horizon LightGBM with past-only origin lags, past-only rolling means/stds, causal target-aligned seasonal anchors (`target_lag_24` for $h \le 24$, `target_lag_168` for $h \le 168$, all guaranteed $\le t_{\text{origin}}$), deterministic `Europe/Paris` calendar + `holidays.France()` flags, train-only `StandardScaler`, and inner chronological hyperparameter tuning on the tail (`14` days) of each training window (`stride=6` for `H=24h`, `stride=24` for `H=168h`).
5. **`chronos_bolt_small`**: Zero-shot `amazon/chronos-bolt-small` on CPU (`float32`), median (`0.5`) quantile, fixed documented context length `2048` across all origins, no fine-tuning.

---

## 4. Results

All numbers are copied verbatim from [results/SUMMARY.md](results/SUMMARY.md) and the underlying CSVs in `results/`. Experiment runs are logged in local MLflow (`mlruns/`).

### RTE France `H=24h` (12 Expanding Origins, Clean Zero-Shot Window)
Source: [results/rte_h24_summary.csv](results/rte_h24_summary.csv) and [results/rte_h24_dm_tests.csv](results/rte_h24_dm_tests.csv)

| Model | Mean MASE | Median MASE | Mean RMSE (MW) | Mean sMAPE (%) | Impr. vs sNaive24 Mean (Median) | Spread: IQR [Min, Max] | DM-HLN vs sNaive24 ($p$-value) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm_direct` | **0.352204** | **0.270345** | **1064.73** | **1.9090** | **+34.14%** (+42.58%) | 28.79% [-23.93%, +72.78%] | `-3.2222` (`0.008127`, sig) |
| `chronos_bolt_small` | 0.374630 | 0.282881 | 1158.90 | 2.0152 | +33.41% (**+43.66%**) | 13.60% [-42.87%, +51.98%] | `-2.5800` (`0.025591`, sig) |
| `seasonal_naive_24` | 0.560432 | 0.480702 | 1647.01 | 3.1907 | 0.00% (0.00%) | 0.00% [0.00%, 0.00%] | — |
| `auto_arima` | 0.763178 | 0.759499 | 2280.32 | 4.1487 | -60.95% (-70.22%) | 108.70% [-176.63%, +42.57%] | `+2.2645` (`0.044735`, sig worse) |
| `seasonal_naive_168` | 1.118279 | 0.777257 | 3048.61 | 5.7257 | -95.56% (-72.51%) | 86.89% [-390.62%, +46.72%] | `+2.2499` (`0.045895`, sig worse) |
| `naive` | 1.651143 | 1.693955 | 4993.33 | 9.1501 | -270.66% (-215.44%) | 308.90% [-550.43%, -3.68%] | `+8.6532` (`0.000003`, sig worse) |

- **Top-2 comparison (`lightgbm_direct` vs `chronos_bolt_small`)**: DM-HLN stat = `-0.4783`, **$p = 0.641782$ (not significant at $\alpha = 0.05$)**.
- **Why `lightgbm_direct` edged ahead at 24h**: On Origin 8 (`2026-07-14`, Bastille Day public holiday in France), `lightgbm_direct` uses the deterministic `is_holiday_fr` flag (`MASE = 0.671792`), whereas univariate `chronos_bolt_small` cannot anticipate national holidays (`MASE = 1.089067`).
- **Why `auto_arima` lost**: Single-seasonality `AutoARIMA` ($m=24$) with `approximation=True` omits the 168h weekly cycle and showed optimizer convergence warnings (`minimize gave code 2`), underperforming `seasonal_naive_24`.

### RTE France `H=168h` (12 Expanding Origins, Clean Zero-Shot Window)
Source: [results/rte_h168_summary.csv](results/rte_h168_summary.csv) and [results/rte_h168_dm_tests.csv](results/rte_h168_dm_tests.csv)

| Model | Mean MASE | Median MASE | Mean RMSE (MW) | Mean sMAPE (%) | Impr. vs sNaive24 Mean (Median) | Spread: IQR [Min, Max] | DM-HLN vs sNaive24 ($p$-value) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chronos_bolt_small` | **0.727834** | **0.563328** | **2272.40** | **3.9460** | **+38.97%** (**+47.82%**) | 11.11% [-25.60%, +57.16%] | `-4.6965` (`0.000654`, sig) |
| `lightgbm_direct` | 1.022152 | 0.972708 | 2954.75 | 5.6476 | +7.04% (+7.79%) | 69.80% [-57.64%, +60.77%] | `-0.8606` (`0.407848`, not sig) |
| `seasonal_naive_168` | 1.116073 | 0.838328 | 3324.15 | 5.9162 | +5.83% (+27.31%) | 54.05% [-131.18%, +58.82%] | `-0.1121` (`0.912728`, not sig) |
| `seasonal_naive_24` | 1.139768 | 1.082371 | 3758.68 | 6.3464 | 0.00% (0.00%) | 0.00% [0.00%, 0.00%] | — |
| `auto_arima` | 1.173128 | 1.121134 | 3626.62 | 6.4697 | -3.57% (-0.80%) | 22.76% [-22.24%, +19.51%] | `+0.6459` (`0.531558`, not sig) |
| `naive` | 1.928695 | 1.933057 | 5945.78 | 10.7855 | -75.95% (-75.92%) | 55.53% [-143.33%, -11.19%] | `+9.5759` (`0.000001`, sig worse) |

- **Top-2 comparison (`chronos_bolt_small` vs `lightgbm_direct`)**: DM-HLN stat = `-1.5431`, **$p = 0.151078$ (not significant at $\alpha = 0.05$)**. Note that at $H=168\text{h}$, `lightgbm_direct` loses `target_lag_24` for $h > 24$ and trains with `stride=24`, so its advantage over `seasonal_naive_24` is not statistically significant ($p = 0.407848$), whereas `chronos_bolt_small` significantly outperforms `seasonal_naive_24` ($p = 0.000654$).

### M4 Hourly `100` Series `H=24h` (In-Domain Sanity Check Only — NOT Zero-Shot)
Source: [results/m4_h24_summary.csv](results/m4_h24_summary.csv) and [results/m4_h24_dm_tests.csv](results/m4_h24_dm_tests.csv)

| Model | Mean MASE | Median MASE | Mean RMSE | Mean sMAPE (%) | DM-HLN vs sNaive24 ($p$-value) |
|---|---:|---:|---:|---:|---:|
| `chronos_bolt_small` | 0.836563 | 0.620778 | 333.55 | 10.3759 | `-1.9842` (`0.050007`, not sig) |
| `auto_arima` | 0.868551 | 0.721093 | 456.68 | 14.3897 | `-1.3704` (`0.173651`, not sig) |
| `seasonal_naive_24` | 1.018970 | 0.918957 | 536.50 | 14.4367 | — |
| `seasonal_naive_168` | 2.977622 | 1.393819 | 496.79 | 15.1574 | `-0.7722` (`0.441863`, not sig) |
| `naive` | 11.570442 | 3.736435 | 2033.17 | 45.9137 | `+1.9405` (`0.055166`, not sig) |

- `top2: chronos_bolt_small vs auto_arima`: DM-HLN stat = `-2.3295`, $p = 0.021863$ (significant).

### RTE France `H=24h` Probabilistic Evaluation (80% Prediction Intervals, Stretch)
Source: [results/rte_h24_probabilistic_summary.csv](results/rte_h24_probabilistic_summary.csv) (`just probabilistic`)

| Model | Target Coverage | Empirical Coverage Mean (Median) | Mean Width (MW) | Pinball $q_{0.10}$ | Pinball $q_{0.90}$ | Mean Pinball Loss (80% PI) |
|---|---:|---:|---:|---:|---:|---:|
| `lightgbm_quantile` | 80.00% | **75.35%** (75.00%) | **2648.54** | 209.83 | 200.86 | **205.35** |
| `chronos_bolt_small` | 80.00% | 90.97% (100.00%) | 3900.78 | 320.72 | **192.42** | 256.57 |
| `auto_arima` | 80.00% | 94.79% (97.92%) | 7702.25 | 557.91 | 259.41 | 408.66 |

- `lightgbm_quantile` achieves the sharpest intervals (`2,648.54` MW) and lowest mean pinball loss (`205.35`), with slight uncalibrated under-coverage (`75.35%` vs 80% target). `chronos_bolt_small` and `auto_arima` over-cover (`90.97%` and `94.79%`) during calmer spring/summer weeks relative to full-year training variance.

### Plots
![Forecasts vs Actuals (Origin 11)](results/plot_forecasts_vs_actuals.png)
![MASE Across Walk-Forward Origins](results/plot_mase_by_origin.png)
![Mean MASE Comparison](results/plot_mase_bar.png)
![80% Prediction Intervals (Origin 11)](results/plot_intervals_origin11.png)

---

## 5. Leakage Tests & Deliberate Leakage Demo

### Automated Guardrails (`tests/test_leakage.py`, `tests/test_probabilistic.py`)
- **End-to-end future-perturbation invariance**: passes full, un-sliced clean vs. post-Origin-0 corrupted DataFrames (`y` replaced with `1e6`–`9e6`) directly into `run_rte_benchmark()` and `run_probabilistic_benchmark()`, asserting bit-identical Origin 0 predictions, quantile intervals, and `mase_scale` across all models (`naive`, `seasonal_naive_24`, `seasonal_naive_168`, `auto_arima`, `lightgbm_direct`, `lightgbm_quantile`, `chronos_bolt_small`).
- **Feature-timestamp recomputation**: every feature row at timestamp $t$ matches recomputation from truncated prefix $\le t$ only.
- **Chronological split check**: `train_max_ds < test_min_ds` and disjoint timestamp sets across all splits and saved CSVs.
- **Scaler isolation check**: `LightGBMDirectForecaster.scaler_` matches a training-only `StandardScaler` fit.

### Deliberate Leakage Demo (`just leakage-demo`)
> **WARNING: The variants marked `(BROKEN)` below are intentionally wrong and included for illustration only. Do NOT use them.**

Evaluated on the exact same 12 RTE France `H=24h` origins using the same MASE scaling ([results/leakage_demo_comparison.csv](results/leakage_demo_comparison.csv)):

| Variant | Mean MASE | Median MASE | Mean RMSE (MW) | Mean sMAPE (%) | Apparent MASE Reduction vs Clean |
|---|---:|---:|---:|---:|---:|
| `clean_walk_forward_lgbm` | 0.352204 | 0.270345 | 1064.73 | 1.9090 | 0.00% |
| `leaky_kfold_global_scaler (BROKEN)` | 0.281503 | 0.233259 | 884.32 | 1.5375 | **20.07% flattered** |
| `leaky_future_features_global_scaler (BROKEN)` | 0.153394 | 0.137328 | 473.83 | 0.8346 | **56.45% flattered** |

![Leakage Demo Comparison](results/leakage_demo_comparison.png)

---

## 6. Foundation Model Contamination Note

Per the `amazon/chronos-bolt-small` Hugging Face model card (released `2024-11-26`, context length `2048`, native prediction length `64`) and the Chronos paper (*Chronos: Learning the Language of Time Series*, Ansari et al., TMLR 2024, `arXiv:2403.07815`):
- **Pretraining corpus**: Nearly `100B` time-series observations combining public corpora (Monash, M1/M3/M4/M5, Kaggle, energy/weather/retail datasets including *Electricity* and *ERCOT Load*) and synthetic series (`KernelSynth`, `TSMixup`).
- **RTE France (2026 evaluation origins `2026-03-23` to `2026-08-24`)**: **Temporally unseen** (strictly postdates the `2024-11-26` release by 16+ months), though domain-adjacent to public electricity load datasets in pretraining.
- **M4 Hourly**: **Contaminated / In-domain** — M4 (Hourly) is explicitly listed in Benchmark I (In-Domain) of the Chronos paper and must not be claimed as zero-shot.

---

## 7. Limitations

1. **Single country / single aggregate series**: Primary evaluation covers one national aggregate series (France RTE load); conclusions do not automatically generalize to volatile, intermittent, or sub-hourly meter-level series.
2. **Aggregate national load is relatively smooth**: Strong 24h and 168h seasonality makes `seasonal_naive_24` a strong baseline (`0.560432` MASE at `H=24h` during March–August 2026).
3. **Limited probabilistic calibration**: `H=24h` 80% prediction intervals (`just probabilistic`) are evaluated without post-hoc conformal calibration (`lightgbm_quantile` under-covers slightly at `75.35%`, while `auto_arima` and `chronos_bolt_small` over-cover at `94.79%` and `90.97%`), and `H=168h` / M4 remain point-only.
4. **Foundation model not tuned or covariate-augmented**: `amazon/chronos-bolt-small` runs strictly univariate zero-shot without fine-tuning or French holiday/temperature covariates, whereas `lightgbm_direct` uses French public holidays (`holidays.France()`). Also note Chronos-Bolt recommends `prediction_length <= 64`, so `H=168h` uses autoregressive rollout beyond its native 64-step decoder.
5. **Compute limits**: All runs executed on CPU; `AutoARIMA` used `max_p=2, max_q=2, max_P=1, max_Q=1, approximation=True` (omitting dual 24h+168h seasonality), and `LightGBM` at `H=168h` used `origin_stride=24` (`stride=6` at `H=24h`) to keep CPU runtime tractable.

---

## 8. How to Reproduce in 3 Commands

Requires Python `3.12.14` (cross-platform pinned dependencies in [requirements.txt](requirements.txt) / [pyproject.toml](pyproject.toml)) and `just` (with `Makefile` for Unix environments and GitHub Actions CI in `.github/workflows/ci.yml`):

```powershell
# 1. Download & causally clean the pinned RTE France snapshot + M4 Hourly (writes data/ & results/data_manifest.json)
.venv\Scripts\just.exe data

# 2. Run walk-forward point & probabilistic benchmarks (logs parent/child runs to mlruns/)
.venv\Scripts\just.exe bench; .venv\Scripts\just.exe probabilistic

# 3. Run lint, formatting & leakage tests, run leakage demo, regenerate plots/SUMMARY.md & print tables
.venv\Scripts\just.exe test; .venv\Scripts\just.exe leakage-demo; .venv\Scripts\just.exe report; .venv\Scripts\just.exe print
```

*(On Linux/macOS after `uv venv && uv pip install -r requirements.txt`, invoke `just data`, `just bench && just probabilistic`, and `just test && just leakage-demo && just report && just print`.)*
