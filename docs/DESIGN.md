# Design: Leakage-Safe Time-Series Forecasting Benchmark

## 1. Goal & Scope
Evaluate classical baselines, statistical forecasting, gradient boosting, and a pretrained time-series foundation model under strict chronological walk-forward validation, backed by automated leakage tests and a reproducible negative-control leakage demonstration. Every reported number is generated from saved CSV/JSON outputs and tracked in local MLflow (`mlruns/`).

## 2. Datasets
- **Primary (Zero-Shot Clean Window):** Hourly national electricity consumption (MW) for France from **RTE éCO2mix** via the public ODRÉ Explore v2.1 API (`opendata.reseaux-energies.fr`, no API key). At least 24 months of hourly history extending into a recent evaluation period postdating foundation-model pretraining cutoffs. Exact query URL, snapshot timestamp, SHA-256 checksum, DST duplicate resolution, and causal missing-value logs are saved in Phase 1. *(Fallback if unreachable: UCI ElectricityLoadDiagrams.)*
- **Secondary (Sanity Check Only):** **M4 Hourly** subset (`n = 100` series, fixed seed `42`) via `datasetsforecast`. Treated strictly as a sanity check, never as a zero-shot benchmark, because M4 is commonly included in foundation-model pretraining corpora.

## 3. Validation Scheme
- **Protocol:** Expanding-window walk-forward (rolling-origin) evaluation across $K \ge 8$ evenly spaced forecast origins $t_1 < \dots < t_K$, with primary horizon $H = 24\text{h}$ (and $H = 168\text{h}$ secondary).
- **Strict Causality:** At origin $t_k$, all imputation, scaling, feature statistics, hyperparameter tuning (via an inner chronological split inside $(-\infty, t_k]$), and model fitting observe strictly timestamps $t \le t_k$. Evaluation runs on $(t_k, t_k + H]$.

## 4. Metrics & Significance
- **Primary Metric — MASE:** Scaled per origin using the in-sample seasonal-naive ($m = 24$) MAE computed strictly on that origin's training window:
  $$\text{MASE}_k = \frac{\frac{1}{H}\sum_{h=1}^{H} |y_{t_k+h} - \hat{y}_{t_k+h}|}{\frac{1}{T_k - m}\sum_{t=m+1}^{T_k} |y_t - y_{t-m}|}$$
- **Secondary Metrics:** RMSE and sMAPE, reported per origin, mean, and median, plus relative % improvement over Seasonal Naive ($m=24$) with spread (IQR and min–max across origins).
- **Statistical Test:** Two-sided Diebold–Mariano test with Harvey–Leybourne–Newbold (1997) small-sample correction on squared/absolute error differentials between each model and Seasonal Naive ($m=24$), and between the top two models. Non-significant differences ($p \ge 0.05$) are explicitly reported as inconclusive.

## 5. Models
1. **Baselines:** Persistence Naive ($\hat{y}_{t_k+h} = y_{t_k}$), Seasonal Naive ($m=24$), Seasonal Naive ($m=168$).
2. **Statistical:** `AutoARIMA` (`statsforecast`, seasonal period $m=24$), refit from scratch per origin.
3. **Gradient Boosting:** `LightGBM` using direct multi-horizon forecasting ($H$ horizon-specific models or direct horizon index), lags, past-only shifted rolling statistics, and deterministic calendar features (hour, weekday, France holidays via `holidays`). Tuned via an inner chronological validation split inside each training window.
4. **Foundation Model (Zero-Shot):** `amazon/chronos-bolt-small` on CPU with fixed documented context length (up to 2048 steps), batched inference, and no fine-tuning. Includes a pretraining-corpus contamination audit from the model card/paper.

## 6. What "Leakage" Means Per Model
| Model | Failure Mode / Leakage Vector | Guardrail & Test |
|---|---|---|
| **Baselines & Stats** | Computing MASE denominator over full series; fitting ARIMA or seasonal order on post-origin data; non-causal missing-value interpolation. | Train-only MASE denominator; per-origin slice check (`max(train_ts) < min(test_ts)`). |
| **LightGBM** | Global scaler fitted on full series; unshifted/centered rolling stats peeking into $t > t_k$; tuning hyperparameters on test origins; random $k$-fold CV. | Future-perturbation invariance test; timestamp recomputation test ($t \le t_k$); scaler train-only test; deliberate `leakage-demo` negative control. |
| **Chronos-Bolt** | Passing context beyond $t_k$; claiming "zero-shot" on series or periods seen during pretraining (e.g., M4 or pre-cutoff public energy data). | Input context slice assertion (`<= t_k`); explicit contamination audit in `README.md`. |
