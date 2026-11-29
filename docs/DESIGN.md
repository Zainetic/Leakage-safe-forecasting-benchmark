# Design: Leakage-Safe Time-Series Forecasting Benchmark

## 1. Goal & Scope
Evaluate classical baselines, statistical forecasting, gradient boosting, and a pretrained time-series foundation model under strict chronological walk-forward validation, backed by end-to-end automated leakage tests, a negative-control leakage demonstration, and 80% prediction interval evaluation. Every reported number is generated from saved CSV/JSON outputs and tracked in local MLflow (`mlruns/`).

## 2. Datasets
- **Primary (Zero-Shot Clean Window):** Hourly national electricity consumption (MW) for France from **RTE éCO2mix** via the public ODRÉ Explore v2.1 API (`eco2mix-national-cons-def`, no API key). Queries pin `start_utc=2024-01-01T00:00:00Z` and snapshot `end_utc=2026-08-31T21:00:00Z` by default (`--latest` fetches newer data) so walk-forward origins stay reproducible. DST UTC collisions, causal forward-fill logs, and SHA-256 digests (`--verify-manifest`) are saved in `results/data_manifest.json`.
- **Secondary (Sanity Check Only):** **M4 Hourly** subset (`n = 100` series, fixed seed `42`, integer index) via `datasetsforecast`. Evaluated with baselines, `AutoARIMA`, and `Chronos-Bolt` strictly as an in-domain sanity check—never as a zero-shot benchmark—because M4 Hourly belongs to the Chronos pretraining corpus.

## 3. Validation Scheme
- **Protocol:** Expanding-window walk-forward (rolling-origin) evaluation across $K = 12$ evenly spaced forecast origins ($336\text{h}$ spacing, non-overlapping test windows), anchored at horizons $H = 24\text{h}$ and $H = 168\text{h}$.
- **Strict Causality:** At origin $t_k$, causal forward-fill imputation, train-only standardization, lagged/rolling feature engineering, inner chronological hyperparameter tuning on the training tail, and model fitting observe strictly timestamps $t \le t_k$.

## 4. Metrics & Significance
- **Primary Metric — MASE:** Scaled per origin using the in-sample seasonal-naive ($m = 24$) MAE computed strictly on each origin's training window:
  $$\text{MASE}_k = \frac{\frac{1}{H}\sum_{h=1}^{H} |y_{t_k+h} - \hat{y}_{t_k+h}|}{\frac{1}{T_k - m}\sum_{t=m+1}^{T_k} |y_t - y_{t-m}|}$$
- **Secondary Metrics:** RMSE and sMAPE, reported per origin, mean, median, and relative % improvement over Seasonal Naive ($m=24$) with IQR and min–max spread.
- **Probabilistic Metrics (Phase 7):** Empirical 80% prediction interval coverage, mean interval width (MW), pinball loss ($q = 0.10, q = 0.90$, mean 80% PI pinball), and causal train-tail Split Conformalized Quantile Regression (`Split CQR`, $\alpha = 0.20$).
- **Statistical Test:** Two-sided Diebold–Mariano test with Harvey–Leybourne–Newbold (1997) small-sample correction (`horizon=1` across non-overlapping origin MAEs) paired with Holm–Bonferroni step-down adjustment across the vs-baseline family.
- **Systems Telemetry & Attribution:** Per-origin CPU wall-clock timing, `psutil` RSS memory, calendar regime slicing (`Weekday`, `Weekend`, `Holiday (FR)`), and fold-safe LightGBM inner-validation permutation importance.

## 5. Models
1. **Baselines:** Persistence Naive ($\hat{y}_{t_k+h} = y_{t_k}$), Seasonal Naive ($m=24$), Seasonal Naive ($m=168$).
2. **Statistical:** `AutoARIMA` (`statsforecast`, `season_length=24`, `max_p=2, max_q=2, max_P=1, max_Q=1, approximation=True`), and multi-seasonal `MSTL` (`season_length=[24, 168]` with non-seasonal `AutoETS` trend), both with 80% parametric/model intervals.
3. **Gradient Boosting:** `LightGBMDirectForecaster` (`lightgbm_direct`, `lightgbm_quantile`, and train-tail Split-CQR `lightgbm_cqr`) using past-only lags/rolling stats, causal target seasonal anchors ($\le t_k$), `Europe/Paris` calendar + `holidays.France()`, inner chronological tuning, and train-only `StandardScaler`.
4. **Foundation Model (Zero-Shot):** `amazon/chronos-bolt-small` on CPU (`float32`, fixed context length `2048`, batch inference, no fine-tuning) producing 0.5 median forecasts and 0.1/0.9 intervals, plus causal train-tail Split-CQR calibration (`chronos_cqr`) and an explicit corpus contamination audit.

## 6. What "Leakage" Means Per Model
| Model | Failure Mode / Leakage Vector | Guardrail & Test |
|---|---|---|
| **Baselines & Stats** | Computing MASE denominator over full series; fitting ARIMA on post-origin data; non-causal imputation. | Train-only MASE denominator; split disjointness check (`max(train_ts) < min(test_ts)`); end-to-end pipeline perturbation invariance. |
| **LightGBM** | Global full-series scaler; unshifted/centered rolling stats peeking into $t > t_k$; random $k$-fold CV across autocorrelated hours. | End-to-end `run_rte_benchmark` & `run_probabilistic_benchmark` perturbation invariance; prefix recomputation test ($t \le t_k$); train-only scaler test; `leakage-demo` negative control. |
| **Chronos-Bolt** | Passing context beyond $t_k$; claiming zero-shot on corpora seen in pretraining (e.g., M4 Hourly). | End-to-end pipeline context invariance check; explicit model-card/paper contamination audit in `README.md`. |
