# Leakage-Safe Time-Series Forecasting Benchmark

[![CI](https://github.com/Zainetic/Leakage-safe-forecasting-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Zainetic/Leakage-safe-forecasting-benchmark/actions/workflows/ci.yml)

A reproducible, strictly causal walk-forward time-series forecasting benchmark comparing classical baselines, `AutoARIMA`, multi-seasonal `MSTL`, `LightGBM` (direct multi-horizon + Split CQR quantiles), and zero-shot `amazon/chronos-bolt-small` (+ Split CQR) on hourly French national electricity consumption, backed by end-to-end adversarial leakage tests, Holm–Bonferroni statistical testing, CPU/memory telemetry, local MLflow tracking, and an intentionally broken leakage negative control.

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
- **Significance**: Two-sided Diebold–Mariano test with Harvey–Leybourne–Newbold (1997) small-sample correction (`diebold_mariano_hln`) on per-origin MAE loss differentials (`n=12` non-overlapping origins on RTE, `n=100` series on M4), paired with **Holm–Bonferroni step-down adjustment** (`p_value_holm`) across the baseline comparison family.

### Models (`src/models.py`, `src/features.py`)
1. **`naive`**: Persistence baseline ($\hat{y}_{t+h} = y_t$).
2. **`seasonal_naive_24` / `seasonal_naive_168`**: Repeats the last 24h or 168h of training data.
3. **`auto_arima`**: `statsforecast.models.AutoARIMA(season_length=24, max_p=2, max_q=2, max_P=1, max_Q=1, approximation=True, stepwise=True)` fit from scratch per origin.
4. **`mstl`**: Multi-seasonal decomposition `statsforecast.models.MSTL(season_length=[24, 168])` with non-seasonal `AutoETS` trend, modeling both daily (`24h`) and weekly (`168h`) electricity cycles.
5. **`lightgbm_direct` / `lightgbm_quantile` / `lightgbm_cqr`**: Pooled direct multi-horizon LightGBM with past-only origin lags, past-only rolling means/stds, causal target-aligned seasonal anchors (`target_lag_24` for $h \le 24$, `target_lag_168` for $h \le 168$, all guaranteed $\le t_{\text{origin}}$), deterministic `Europe/Paris` calendar + `holidays.France()` flags, train-only `StandardScaler`, inner chronological hyperparameter tuning on the tail (`14` days) of each training window (`stride=6` for `H=24h`, `stride=24` for `H=168h`), and strictly train-tail **Split Conformalized Quantile Regression (CQR)** for `lightgbm_cqr`.
6. **`chronos_bolt_small` / `chronos_cqr`**: Zero-shot `amazon/chronos-bolt-small` on CPU (`float32`), median (`0.5`) quantile, fixed documented context length `2048` across all origins, no fine-tuning, plus causal train-tail Split CQR (`chronos_cqr`) for 80% prediction intervals.

---

## 4. Results

All numbers are copied verbatim from [results/SUMMARY.md](results/SUMMARY.md) and the underlying CSVs in `results/`. Experiment runs are logged in local MLflow (`mlruns/`).

### RTE France `H=24h` (12 Expanding Origins, Clean Zero-Shot Window)
Source: [results/rte_h24_summary.csv](results/rte_h24_summary.csv) and [results/rte_h24_dm_tests.csv](results/rte_h24_dm_tests.csv)

| Model | Mean MASE | Median MASE | Mean RMSE (MW) | Mean sMAPE (%) | Impr. vs sNaive24 Mean (Median) | Spread: IQR [Min, Max] | DM-HLN vs sNaive24 (raw $p$ / Holm $p$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm_direct` | **0.352204** | **0.270345** | **1064.73** | **1.9090** | **+34.14%** (+42.58%) | 28.79% [-23.93%, +72.78%] | `-3.2222` (`0.008127` / **`0.040635` sig**) |
| `chronos_bolt_small` | 0.374630 | 0.282881 | 1158.90 | 2.0152 | +33.41% (**+43.66%**) | 13.60% [-42.87%, +51.98%] | `-2.5800` (`0.025591` / `0.102365` not sig_holm) |
| `mstl` | 0.438702 | 0.353969 | 1317.48 | 2.3359 | +15.42% (+20.97%) | 83.07% [-65.16%, +71.16%] | `-1.1238` (`0.285040` / `0.285040` not sig) |
| `seasonal_naive_24` | 0.560432 | 0.480702 | 1647.01 | 3.1907 | 0.00% (0.00%) | 0.00% [0.00%, 0.00%] | — |
| `auto_arima` | 0.763178 | 0.759499 | 2280.32 | 4.1487 | -60.95% (-70.22%) | 108.70% [-176.63%, +42.57%] | `+2.2645` (`0.044735` / `0.134204` not sig_holm) |
| `seasonal_naive_168` | 1.118279 | 0.777257 | 3048.61 | 5.7257 | -95.56% (-72.51%) | 86.89% [-390.62%, +46.72%] | `+2.2499` (`0.045895` / `0.134204` not sig_holm) |
| `naive` | 1.651143 | 1.693955 | 4993.33 | 9.1501 | -270.66% (-215.44%) | 308.90% [-550.43%, -3.68%] | `+8.6532` (`0.000003` / **`0.000018` sig worse**) |

- **Top-2 comparison (`lightgbm_direct` vs `chronos_bolt_small`)**: DM-HLN stat = `-0.4783`, **$p = 0.641782$ (not significant at $\alpha = 0.05$)**. Note also that after Holm–Bonferroni FWER adjustment across the 6 baseline tests, only `lightgbm_direct` (`p_holm = 0.040635`) remains significantly better than `seasonal_naive_24` at $\alpha = 0.05$.
- **Why `lightgbm_direct` edged ahead at 24h**: Across normal `Weekday` hours (`n=264`, [results/rte_h24_error_by_regime.csv](results/rte_h24_error_by_regime.csv)), univariate `chronos_bolt_small` actually edges out `lightgbm_direct` (`782.01` vs `816.09` MW MAE), whereas on Origin 8 (`2026-07-14`, Bastille Day public holiday in France), `lightgbm_direct` leverages the deterministic `is_holiday_fr` flag (`1689.51` vs `2738.92` MW MAE; MASE `0.671792` vs `1.089067`).
- **Classical diagnosis (`auto_arima` vs `mstl`)**: Single-seasonality `AutoARIMA` ($m=24$) omits the 168h weekly cycle and triggered optimizer warnings (`minimize gave code 2`), scoring `0.763178` MASE. Modeling both `[24, 168]` seasonal periods cleanly with `mstl` fixes that misspecification (`0.438702` MASE, **3.3x faster** than `AutoARIMA`).

### RTE France `H=168h` (12 Expanding Origins, Clean Zero-Shot Window)
Source: [results/rte_h168_summary.csv](results/rte_h168_summary.csv) and [results/rte_h168_dm_tests.csv](results/rte_h168_dm_tests.csv)

| Model | Mean MASE | Median MASE | Mean RMSE (MW) | Mean sMAPE (%) | Impr. vs sNaive24 Mean (Median) | Spread: IQR [Min, Max] | DM-HLN vs sNaive24 (raw $p$ / Holm $p$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mstl` | **0.718580** | 0.605155 | **2255.63** | **3.8937** | **+39.07%** (+47.72%) | 13.81% [-14.53%, +63.81%] | `-5.2385` (`0.000277` / **`0.001387` sig**) |
| `chronos_bolt_small` | 0.727834 | **0.563328** | 2272.40 | 3.9460 | +38.97% (**+47.82%**) | 11.11% [-25.60%, +57.16%] | `-4.6965` (`0.000654` / **`0.002616` sig**) |
| `lightgbm_direct` | 1.022152 | 0.972708 | 2954.75 | 5.6476 | +7.04% (+7.79%) | 69.80% [-57.64%, +60.77%] | `-0.8606` (`0.407848` / `1.000000` not sig) |
| `seasonal_naive_168` | 1.116073 | 0.838328 | 3324.15 | 5.9162 | +5.83% (+27.31%) | 54.05% [-131.18%, +58.82%] | `-0.1121` (`0.912728` / `1.000000` not sig) |
| `seasonal_naive_24` | 1.139768 | 1.082371 | 3758.68 | 6.3464 | 0.00% (0.00%) | 0.00% [0.00%, 0.00%] | — |
| `auto_arima` | 1.173128 | 1.121134 | 3626.62 | 6.4697 | -3.57% (-0.80%) | 22.76% [-22.24%, +19.51%] | `+0.6459` (`0.531558` / `1.000000` not sig) |
| `naive` | 1.928695 | 1.933057 | 5945.78 | 10.7855 | -75.95% (-75.92%) | 55.53% [-143.33%, -11.19%] | `+9.5759` (`0.000001` / **`0.000007` sig worse**) |

- **Top-2 comparison (`mstl` vs `chronos_bolt_small`)**: DM-HLN stat = `-0.3373`, **$p = 0.742218$ (statistically indistinguishable at $\alpha = 0.05$)**. Dual-seasonal `mstl` (`24h+168h`) and zero-shot `chronos_bolt_small` both beat `seasonal_naive_24` even after Holm–Bonferroni adjustment (`p_holm = 0.001387` and `0.002616`), whereas `lightgbm_direct` loses its strongest causal feature (`target_lag_24`, worth `2,770.14` MW MAE importance) for $h > 24$ and is not significantly better than baseline (`p = 0.407848`).

### M4 Hourly `100` Series `H=24h` (In-Domain Sanity Check Only — NOT Zero-Shot)
Source: [results/m4_h24_summary.csv](results/m4_h24_summary.csv) and [results/m4_h24_dm_tests.csv](results/m4_h24_dm_tests.csv)

| Model | Mean MASE | Median MASE | Mean RMSE | Mean sMAPE (%) | DM-HLN vs sNaive24 (raw $p$ / Holm $p$) |
|---|---:|---:|---:|---:|---:|
| `chronos_bolt_small` | 0.836563 | 0.620778 | 333.55 | 10.3759 | `-1.9842` (`0.050007` / `0.250033` not sig) |
| `auto_arima` | 0.868551 | 0.721093 | 456.68 | 14.3897 | `-1.3704` (`0.173651` / `0.347302` not sig) |
| `seasonal_naive_24` | 1.018970 | 0.918957 | 536.50 | 14.4367 | — |
| `mstl` | 1.029264 | 0.627954 | **314.34** | 14.7868 | `-1.7353` (`0.085791` / `0.257372` not sig) |
| `seasonal_naive_168` | 2.977622 | 1.393819 | 496.79 | 15.1574 | `-0.7722` (`0.441863` / `0.441863` not sig) |
| `naive` | 11.570442 | 3.736435 | 2033.17 | 45.9137 | `+1.9405` (`0.055166` / `0.250033` not sig) |

- `top2: chronos_bolt_small vs auto_arima`: DM-HLN stat = `-2.3295`, $p = 0.021863$ (significant).

### RTE France `H=24h` Probabilistic Evaluation & Causal Split CQR (80% Prediction Intervals)
Source: [results/rte_h24_probabilistic_summary.csv](results/rte_h24_probabilistic_summary.csv) (`just probabilistic`)

| Model | Target | Coverage Mean (Median) | Mean Width (MW) | Mean CQR $\hat{q}$ (MW) | Pinball $q_{0.10}$ | Pinball $q_{0.90}$ | Mean Pinball (80% PI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm_quantile` | 80.00% | 75.35% (75.00%) | **2648.54** | 0.00 | 209.83 | 200.86 | **205.35** |
| `lightgbm_cqr` | 80.00% | 85.07% (89.58%) | 3633.94 | `+418.66` | **196.40** | 237.79 | 217.10 |
| `chronos_cqr` | 80.00% | 84.03% (91.67%) | 3102.74 | `-399.02` | 308.03 | **184.24** | 246.14 |
| `chronos_bolt_small` | 80.00% | 90.97% (100.00%) | 3900.78 | 0.00 | 320.72 | 192.42 | 256.57 |
| `mstl` | 80.00% | **81.25%** (91.67%) | 3040.17 | 0.00 | 319.46 | 206.25 | 262.86 |
| `auto_arima` | 80.00% | 94.79% (97.92%) | 7702.25 | 0.00 | 557.91 | 259.41 | 408.66 |

- Strictly causal **train-tail Split CQR** (14 trailing non-overlapping daily windows strictly inside each origin's training window) fixes both miscalibration directions: adding `+418.66` MW lifts `lightgbm_quantile` from `75.35%` under-coverage to `85.07%` (`lightgbm_cqr`), while subtracting `-399.02` MW tightens `chronos_bolt_small` from `90.97%` over-coverage to `84.03%` and lowers mean pinball loss (`256.57 -> 246.14`). `mstl` achieves the closest native empirical coverage (`81.25%`).

### CPU Latency Telemetry, Error Slicing & Feature Attribution
Sources: [results/rte_h24_telemetry.csv](results/rte_h24_telemetry.csv), [results/rte_h168_error_by_regime.csv](results/rte_h168_error_by_regime.csv), [results/rte_h24_lgbm_inner_importance.csv](results/rte_h24_lgbm_inner_importance.csv)

- **Accuracy vs. CPU Compute (`H=24h` per origin)**: `chronos_bolt_small` finishes in **`0.5067s`/origin** (`6.08s` batched total, `1201.4` MB RSS), **27x faster** than `mstl` (`13.6843s`), **39x faster** than `lightgbm_direct` (`19.8256s` incl. inner tuning; `27.7388s` at `H=168h`), and **90x faster** than `auto_arima` (`45.6031s`, p95 `100.0542s`).
- **`H=168h` Regime Breakdown (MAE in MW)**: On `Weekday` (`1369h`) and `Weekend` (`551h`), `mstl` (`1680.14` / `1922.42` MW) and `chronos_bolt_small` (`1724.22` / `1920.86` MW) strongly outperform `seasonal_naive_24` (`2150.21` / `4522.45` MW). On `Holiday (FR)` (`96h`), `auto_arima` (`2206.17` MW) and `lightgbm_direct` (`2372.86` MW) beat `chronos_bolt_small` (`2968.54` MW) and `mstl` (`3091.25` MW).
- **Causal Permutation Importance (`H=24h` inner-validation tail only)**: Top drivers of LightGBM MAE are `target_lag_24` (`2770.14` ± `702.77` MW), `target_lag_168` (`960.86` ± `467.20` MW), `dayofweek_paris` (`857.57` ± `142.04` MW), `hour_paris` (`476.00` ± `134.50` MW), `origin_diff_24` (`228.41` ± `113.74` MW), and `is_holiday_fr` (`118.60` ± `170.52` MW)—explaining why LightGBM degrades once `target_lag_24` becomes non-causal past step $h > 24$.

### Plots
![Forecasts vs Actuals (Origin 11)](results/plot_forecasts_vs_actuals.png)
![MASE Across Walk-Forward Origins](results/plot_mase_by_origin.png)
![Mean MASE Comparison](results/plot_mase_bar.png)
![80% Prediction Intervals (Origin 11)](results/plot_intervals_origin11.png)
![Error Diagnostics by Regime and Lead Hour](results/plot_diagnostics.png)
![LightGBM Train-Tail Permutation Importance](results/plot_feature_importance.png)

---

## 5. Leakage Tests & Deliberate Leakage Demo

### Automated Guardrails (`tests/test_leakage.py`, `tests/test_probabilistic.py`)
- **End-to-end future-perturbation invariance**: passes full, un-sliced clean vs. post-Origin-0 corrupted DataFrames (`y` replaced with `1e6`–`9e6`) directly into `run_rte_benchmark()` and `run_probabilistic_benchmark()`, asserting bit-identical Origin 0 predictions, quantile intervals (`lightgbm_cqr`, `chronos_cqr`, `mstl`, `auto_arima`), and `mase_scale` across all models.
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
3. **Limited probabilistic scope**: `H=24h` 80% intervals include causal train-tail Split CQR (`lightgbm_cqr` `85.07%` coverage, `chronos_cqr` `84.03%`), while `H=168h` and M4 remain point-only.
4. **Foundation model not tuned or covariate-augmented**: `amazon/chronos-bolt-small` runs strictly univariate zero-shot without fine-tuning or French holiday/temperature covariates, whereas `lightgbm_direct` uses French public holidays (`holidays.France()`). Also note Chronos-Bolt recommends `prediction_length <= 64`, so `H=168h` uses autoregressive rollout beyond its native 64-step decoder.
5. **Compute limits**: All runs executed on CPU; `AutoARIMA` used `max_p=2, max_q=2, max_P=1, max_Q=1, approximation=True` (omitting dual 24h+168h seasonality addressed by `MSTL`), and `LightGBM` at `H=168h` used `origin_stride=24` (`stride=6` at `H=24h`) to keep CPU runtime tractable.

---

## 8. Repository Structure

```text
├── .github/workflows/ci.yml   # Cross-platform CI (ruff + offline/Chronos leakage tests)
├── docs/DESIGN.md             # Benchmark architecture, metrics & leakage threat model
├── src/
│   ├── data.py                # ODRÉ RTE & M4 ingestion, DST/causal forward-fill, SHA-256 check
│   ├── features.py            # Strictly causal origin lags, rolling stats & Paris calendar/holidays
│   ├── models.py              # Baselines, AutoARIMA, MSTL, LightGBM Direct/CQR, Chronos-Bolt
│   ├── validation.py          # Walk-forward splits, train-only MASE, DM-HLN, Holm & Split CQR
│   ├── benchmark.py           # Point benchmark runner, CPU/RSS telemetry & MLflow logging
│   ├── probabilistic.py       # Phase 7 80% prediction intervals & causal Split CQR calibration
│   ├── diagnostics.py         # Calendar-regime & horizon-step error slicing
│   ├── leakage_demo.py        # Intentionally broken negative-control leakage pipelines
│   └── report.py              # Plot generation & provenance-linked results/SUMMARY.md
├── scripts/                   # CLI entrypoints wired to justfile / Makefile targets
├── tests/                     # Unit, report & end-to-end adversarial leakage test suite
└── results/                   # Saved CSV/JSON outputs, SUMMARY.md & publication plots
```

---

## 9. How to Reproduce in 3 Commands

Requires Python `3.12.14` (cross-platform pinned dependencies in [requirements.txt](requirements.txt) / [pyproject.toml](pyproject.toml)) and `just` (with `Makefile` for Unix environments and GitHub Actions CI in `.github/workflows/ci.yml`):

```powershell
# 1. Download & causally clean the pinned RTE France snapshot + M4 Hourly (writes data/ & results/data_manifest.json)
.venv\Scripts\just.exe data

# 2. Run walk-forward point & probabilistic Split-CQR benchmarks (logs parent/child runs & telemetry to mlruns/)
.venv\Scripts\just.exe bench; .venv\Scripts\just.exe probabilistic

# 3. Run lint, formatting & leakage tests, run leakage demo + diagnostics, regenerate plots/SUMMARY.md & print tables
.venv\Scripts\just.exe test; .venv\Scripts\just.exe leakage-demo; .venv\Scripts\just.exe diagnostics; .venv\Scripts\just.exe report; .venv\Scripts\just.exe print
```

*(On Linux/macOS after `uv venv && uv pip install -r requirements.txt`, invoke `just data`, `just bench && just probabilistic`, and `just test && just leakage-demo && just diagnostics && just report && just print`.)*
