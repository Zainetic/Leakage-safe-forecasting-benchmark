# Benchmark Results Summary (Provenance-Linked)

Every number below is read directly from files in `results/`.

## 1. Datasets (`results/data_manifest.json`)
- Primary RTE dataset: `eco2mix-national-cons-def`, downloaded `2026-11-28T21:25:43.146449+00:00`, `6498291` bytes, raw SHA-256 `a6c4c4d4bdee8089ff8c426f37e5e24cfc72d24dc16131dd77e1b4cbd6a7fe45`.
- Cleaning: `93500` raw rows -> `23374` hourly UTC observations (`2024-01-01T00:00:00+00:00` to `2026-08-31T21:00:00+00:00`), `12` Spring-DST UTC duplicates dropped, `2` Fall-DST interior hours causally forward-filled (`causal_forward_fill_only`).
- Processed RTE parquet SHA-256: `4e83a829851e5239080dfdf417f18d3a1df3eb3b99b5dd480f540bb0ebfbf575` (`min=30367.5` MW, `max=90233.5` MW, `mean=50455.6136` MW).
- Secondary M4 Hourly subset: `100` of `414` series (`seed=42`), `91440` rows, processed SHA-256 `e0bb77ece0c6e27a6f263969deff81931ecceecec021badee2428f20eb552f5e`.

## 2. RTE France H=24h (`results/rte_h24_summary.csv` & `results/rte_h24_dm_tests.csv`)
- `lightgbm_direct` (`n=12`): MASE mean `0.352204` (median `0.270345`, std `0.205835`), RMSE mean `1064.73` MW, sMAPE mean `1.9090%`, improvement vs `seasonal_naive_24` `34.14%` mean / `42.58%` median (IQR `28.79%`, range `[-23.93%, 72.78%]`).
- `chronos_bolt_small` (`n=12`): MASE mean `0.374630` (median `0.282881`, std `0.270989`), RMSE mean `1158.90` MW, sMAPE mean `2.0152%`, improvement vs `seasonal_naive_24` `33.41%` mean / `43.66%` median (IQR `13.60%`, range `[-42.87%, 51.98%]`).
- `mstl` (`n=12`): MASE mean `0.438702` (median `0.353969`, std `0.315278`), RMSE mean `1317.48` MW, sMAPE mean `2.3359%`, improvement vs `seasonal_naive_24` `15.42%` mean / `20.97%` median (IQR `83.07%`, range `[-65.16%, 71.16%]`).
- `seasonal_naive_24` (`n=12`): MASE mean `0.560432` (median `0.480702`, std `0.324187`), RMSE mean `1647.01` MW, sMAPE mean `3.1907%`, improvement vs `seasonal_naive_24` `0.00%` mean / `0.00%` median (IQR `0.00%`, range `[0.00%, 0.00%]`).
- `auto_arima` (`n=12`): MASE mean `0.763178` (median `0.759499`, std `0.255758`), RMSE mean `2280.32` MW, sMAPE mean `4.1487%`, improvement vs `seasonal_naive_24` `-60.95%` mean / `-70.22%` median (IQR `108.70%`, range `[-176.63%, 42.57%]`).
- `seasonal_naive_168` (`n=12`): MASE mean `1.118279` (median `0.777257`, std `1.109260`), RMSE mean `3048.61` MW, sMAPE mean `5.7257%`, improvement vs `seasonal_naive_24` `-95.56%` mean / `-72.51%` median (IQR `86.89%`, range `[-390.62%, 46.72%]`).
- `naive` (`n=12`): MASE mean `1.651143` (median `1.693955`, std `0.247136`), RMSE mean `4993.33` MW, sMAPE mean `9.1501%`, improvement vs `seasonal_naive_24` `-270.66%` mean / `-215.44%` median (IQR `308.90%`, range `[-550.43%, -3.68%]`).

- DM-HLN `lightgbm_direct vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `-3.2222`, p-value `0.008127`, significant_0_05=`True`, Holm p-value `0.040635` (sig_holm=`True`).
- DM-HLN `chronos_bolt_small vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `-2.5800`, p-value `0.025591`, significant_0_05=`True`, Holm p-value `0.102365` (sig_holm=`False`).
- DM-HLN `mstl vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `-1.1238`, p-value `0.285040`, significant_0_05=`False`, Holm p-value `0.285040` (sig_holm=`False`).
- DM-HLN `auto_arima vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `2.2645`, p-value `0.044735`, significant_0_05=`True`, Holm p-value `0.134204` (sig_holm=`False`).
- DM-HLN `seasonal_naive_168 vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `2.2499`, p-value `0.045895`, significant_0_05=`True`, Holm p-value `0.134204` (sig_holm=`False`).
- DM-HLN `naive vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `8.6532`, p-value `0.000003`, significant_0_05=`True`, Holm p-value `0.000018` (sig_holm=`True`).
- DM-HLN `top2: lightgbm_direct vs chronos_bolt_small` (`results/rte_h24_dm_tests.csv`): stat `-0.4783`, p-value `0.641782`, significant_0_05=`False`, Holm p-value `0.641782` (sig_holm=`False`).

## 3. RTE France H=168h (`results/rte_h168_summary.csv` & `results/rte_h168_dm_tests.csv`)
- `mstl` (`n=12`): MASE mean `0.718580` (median `0.605155`), RMSE mean `2255.63` MW, sMAPE mean `3.8937%`, improvement vs `seasonal_naive_24` `39.07%` mean / `47.72%` median (IQR `13.81%`).
- `chronos_bolt_small` (`n=12`): MASE mean `0.727834` (median `0.563328`), RMSE mean `2272.40` MW, sMAPE mean `3.9460%`, improvement vs `seasonal_naive_24` `38.97%` mean / `47.82%` median (IQR `11.11%`).
- `lightgbm_direct` (`n=12`): MASE mean `1.022152` (median `0.972708`), RMSE mean `2954.75` MW, sMAPE mean `5.6476%`, improvement vs `seasonal_naive_24` `7.04%` mean / `7.79%` median (IQR `69.80%`).
- `seasonal_naive_168` (`n=12`): MASE mean `1.116073` (median `0.838328`), RMSE mean `3324.15` MW, sMAPE mean `5.9162%`, improvement vs `seasonal_naive_24` `5.83%` mean / `27.31%` median (IQR `54.05%`).
- `seasonal_naive_24` (`n=12`): MASE mean `1.139768` (median `1.082371`), RMSE mean `3758.68` MW, sMAPE mean `6.3464%`, improvement vs `seasonal_naive_24` `0.00%` mean / `0.00%` median (IQR `0.00%`).
- `auto_arima` (`n=12`): MASE mean `1.173128` (median `1.121134`), RMSE mean `3626.62` MW, sMAPE mean `6.4697%`, improvement vs `seasonal_naive_24` `-3.57%` mean / `-0.80%` median (IQR `22.76%`).
- `naive` (`n=12`): MASE mean `1.928695` (median `1.933057`), RMSE mean `5945.78` MW, sMAPE mean `10.7855%`, improvement vs `seasonal_naive_24` `-75.95%` mean / `-75.92%` median (IQR `55.53%`).

- DM-HLN `mstl vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `-5.2385`, p-value `0.000277`, significant_0_05=`True`, Holm p-value `0.001387` (sig_holm=`True`).
- DM-HLN `chronos_bolt_small vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `-4.6965`, p-value `0.000654`, significant_0_05=`True`, Holm p-value `0.002616` (sig_holm=`True`).
- DM-HLN `lightgbm_direct vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `-0.8606`, p-value `0.407848`, significant_0_05=`False`, Holm p-value `1.000000` (sig_holm=`False`).
- DM-HLN `seasonal_naive_168 vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `-0.1121`, p-value `0.912728`, significant_0_05=`False`, Holm p-value `1.000000` (sig_holm=`False`).
- DM-HLN `auto_arima vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `0.6459`, p-value `0.531558`, significant_0_05=`False`, Holm p-value `1.000000` (sig_holm=`False`).
- DM-HLN `naive vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `9.5759`, p-value `0.000001`, significant_0_05=`True`, Holm p-value `0.000007` (sig_holm=`True`).
- DM-HLN `top2: mstl vs chronos_bolt_small` (`results/rte_h168_dm_tests.csv`): stat `-0.3373`, p-value `0.742218`, significant_0_05=`False`, Holm p-value `0.742218` (sig_holm=`False`).

## 4. M4 Hourly 100 Series H=24h Sanity Check (`results/m4_h24_summary.csv` & `results/m4_h24_dm_tests.csv`)
- `chronos_bolt_small` (`n=100`): MASE mean `0.836563` (median `0.620778`), RMSE mean `333.55`, sMAPE mean `10.3759%`.
- `auto_arima` (`n=100`): MASE mean `0.868551` (median `0.721093`), RMSE mean `456.68`, sMAPE mean `14.3897%`.
- `seasonal_naive_24` (`n=100`): MASE mean `1.018970` (median `0.918957`), RMSE mean `536.50`, sMAPE mean `14.4367%`.
- `mstl` (`n=100`): MASE mean `1.029264` (median `0.627954`), RMSE mean `314.34`, sMAPE mean `14.7868%`.
- `seasonal_naive_168` (`n=100`): MASE mean `2.977622` (median `1.393819`), RMSE mean `496.79`, sMAPE mean `15.1574%`.
- `naive` (`n=100`): MASE mean `11.570442` (median `3.736435`), RMSE mean `2033.17`, sMAPE mean `45.9137%`.
- DM-HLN `chronos_bolt_small vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `-1.9842`, p-value `0.050007`, significant_0_05=`False`, Holm p-value `0.250033` (sig_holm=`False`).
- DM-HLN `auto_arima vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `-1.3704`, p-value `0.173651`, significant_0_05=`False`, Holm p-value `0.347302` (sig_holm=`False`).
- DM-HLN `mstl vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `-1.7353`, p-value `0.085791`, significant_0_05=`False`, Holm p-value `0.257372` (sig_holm=`False`).
- DM-HLN `seasonal_naive_168 vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `-0.7722`, p-value `0.441863`, significant_0_05=`False`, Holm p-value `0.441863` (sig_holm=`False`).
- DM-HLN `naive vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `1.9405`, p-value `0.055166`, significant_0_05=`False`, Holm p-value `0.250033` (sig_holm=`False`).
- DM-HLN `top2: chronos_bolt_small vs auto_arima` (`results/m4_h24_dm_tests.csv`): stat `-2.3295`, p-value `0.021863`, significant_0_05=`True`, Holm p-value `0.021863` (sig_holm=`True`).

## 5. Leakage Demo — Intentionally Broken Controls (`results/leakage_demo_comparison.csv`)
- `clean_walk_forward_lgbm`: MASE mean `0.352204`, RMSE mean `1064.73` MW, apparent MASE reduction `0.00%`.
- `leaky_kfold_global_scaler (BROKEN)`: MASE mean `0.281503`, RMSE mean `884.32` MW, apparent MASE reduction `20.07%`.
- `leaky_future_features_global_scaler (BROKEN)`: MASE mean `0.153394`, RMSE mean `473.83` MW, apparent MASE reduction `56.45%`.

## 6. Foundation Model Contamination Audit (`results/benchmark_metadata.json`)
- Model: `amazon/chronos-bolt-small` (HF release `2024-11-26`, context length `2048`, native prediction length `64`).
- RTE France: Temporally unseen for 2025-2026 evaluation origins (strictly postdates Nov 2024 release); domain-adjacent to public electricity load datasets in pretraining.
- M4 Hourly: CONTAMINATED / IN-DOMAIN: M4 (Hourly) is explicitly in Benchmark I (In-Domain) of the Chronos paper. Never report M4 Hourly as zero-shot.

## 7. Probabilistic Evaluation — 80% Prediction Intervals & Causal Split CQR (`results/rte_h24_probabilistic_summary.csv`)
- `lightgbm_quantile` (`n=12`): coverage_80 mean `75.35%` (median `75.00%`), mean width `2648.54` MW, mean cqr_qhat `0.00` MW, pinball_q10 `209.83`, pinball_q90 `200.86`, pinball_mean_80 `205.35`.
- `lightgbm_cqr` (`n=12`): coverage_80 mean `85.07%` (median `89.58%`), mean width `3633.94` MW, mean cqr_qhat `418.66` MW, pinball_q10 `196.40`, pinball_q90 `237.79`, pinball_mean_80 `217.10`.
- `chronos_cqr` (`n=12`): coverage_80 mean `84.03%` (median `91.67%`), mean width `3102.74` MW, mean cqr_qhat `-399.02` MW, pinball_q10 `308.03`, pinball_q90 `184.24`, pinball_mean_80 `246.14`.
- `chronos_bolt_small` (`n=12`): coverage_80 mean `90.97%` (median `100.00%`), mean width `3900.78` MW, mean cqr_qhat `0.00` MW, pinball_q10 `320.72`, pinball_q90 `192.42`, pinball_mean_80 `256.57`.
- `mstl` (`n=12`): coverage_80 mean `81.25%` (median `91.67%`), mean width `3040.17` MW, mean cqr_qhat `0.00` MW, pinball_q10 `319.46`, pinball_q90 `206.25`, pinball_mean_80 `262.86`.
- `auto_arima` (`n=12`): coverage_80 mean `94.79%` (median `97.92%`), mean width `7702.25` MW, mean cqr_qhat `0.00` MW, pinball_q10 `557.91`, pinball_q90 `259.41`, pinball_mean_80 `408.66`.

## 8. CPU Telemetry & Error Diagnostics
- H=24h telemetry `seasonal_naive_168` (`results/rte_h24_telemetry.csv`): mean `0.0000s` / eval (p95 `0.0000s`, total `0.00s`), peak RSS `1210.2` MB (per_origin).
- H=24h telemetry `naive` (`results/rte_h24_telemetry.csv`): mean `0.0000s` / eval (p95 `0.0000s`, total `0.00s`), peak RSS `1210.2` MB (per_origin).
- H=24h telemetry `seasonal_naive_24` (`results/rte_h24_telemetry.csv`): mean `0.0000s` / eval (p95 `0.0001s`, total `0.00s`), peak RSS `1210.2` MB (per_origin).
- H=24h telemetry `chronos_bolt_small` (`results/rte_h24_telemetry.csv`): mean `0.5067s` / eval (p95 `0.5067s`, total `6.08s`), peak RSS `1201.4` MB (batched_amortized).
- H=24h telemetry `mstl` (`results/rte_h24_telemetry.csv`): mean `13.6843s` / eval (p95 `26.1069s`, total `164.21s`), peak RSS `1210.2` MB (per_origin).
- H=24h telemetry `lightgbm_direct` (`results/rte_h24_telemetry.csv`): mean `19.8256s` / eval (p95 `33.1380s`, total `237.91s`), peak RSS `1230.5` MB (per_origin).
- H=24h telemetry `auto_arima` (`results/rte_h24_telemetry.csv`): mean `45.6031s` / eval (p95 `100.0542s`, total `547.24s`), peak RSS `1210.2` MB (per_origin).
- H=168h telemetry `seasonal_naive_168` (`results/rte_h168_telemetry.csv`): mean `0.0000s` / eval (p95 `0.0000s`, total `0.00s`).
- H=168h telemetry `naive` (`results/rte_h168_telemetry.csv`): mean `0.0000s` / eval (p95 `0.0000s`, total `0.00s`).
- H=168h telemetry `seasonal_naive_24` (`results/rte_h168_telemetry.csv`): mean `0.0000s` / eval (p95 `0.0001s`, total `0.00s`).
- H=168h telemetry `chronos_bolt_small` (`results/rte_h168_telemetry.csv`): mean `0.5067s` / eval (p95 `0.5067s`, total `6.08s`).
- H=168h telemetry `mstl` (`results/rte_h168_telemetry.csv`): mean `13.6843s` / eval (p95 `26.1069s`, total `164.21s`).
- H=168h telemetry `lightgbm_direct` (`results/rte_h168_telemetry.csv`): mean `27.7388s` / eval (p95 `39.6567s`, total `332.87s`).
- H=168h telemetry `auto_arima` (`results/rte_h168_telemetry.csv`): mean `45.6031s` / eval (p95 `100.0542s`, total `547.24s`).

- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Holiday (FR)` | `auto_arima` (`n=96h`) -> MAE `2206.17` MW, RMSE `2895.45` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Holiday (FR)` | `lightgbm_direct` (`n=96h`) -> MAE `2372.86` MW, RMSE `2977.38` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Holiday (FR)` | `chronos_bolt_small` (`n=96h`) -> MAE `2968.54` MW, RMSE `3894.03` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Holiday (FR)` | `mstl` (`n=96h`) -> MAE `3091.25` MW, RMSE `3801.00` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Holiday (FR)` | `seasonal_naive_168` (`n=96h`) -> MAE `3586.35` MW, RMSE `4463.65` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Holiday (FR)` | `seasonal_naive_24` (`n=96h`) -> MAE `3782.41` MW, RMSE `4560.07` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Holiday (FR)` | `naive` (`n=96h`) -> MAE `4748.50` MW, RMSE `6311.73` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekday` | `mstl` (`n=1369h`) -> MAE `1680.14` MW, RMSE `2404.12` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekday` | `chronos_bolt_small` (`n=1369h`) -> MAE `1724.22` MW, RMSE `2461.74` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekday` | `seasonal_naive_24` (`n=1369h`) -> MAE `2150.21` MW, RMSE `2860.31` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekday` | `lightgbm_direct` (`n=1369h`) -> MAE `2649.92` MW, RMSE `3223.03` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekday` | `auto_arima` (`n=1369h`) -> MAE `2828.22` MW, RMSE `3589.63` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekday` | `seasonal_naive_168` (`n=1369h`) -> MAE `2902.68` MW, RMSE `4162.31` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekday` | `naive` (`n=1369h`) -> MAE `4619.41` MW, RMSE `5556.66` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekend` | `chronos_bolt_small` (`n=551h`) -> MAE `1920.86` MW, RMSE `2571.90` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekend` | `mstl` (`n=551h`) -> MAE `1922.42` MW, RMSE `2490.03` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekend` | `lightgbm_direct` (`n=551h`) -> MAE `2442.04` MW, RMSE `2950.92` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekend` | `seasonal_naive_168` (`n=551h`) -> MAE `2477.43` MW, RMSE `3213.77` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekend` | `auto_arima` (`n=551h`) -> MAE `3417.12` MW, RMSE `4102.98` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekend` | `seasonal_naive_24` (`n=551h`) -> MAE `4522.45` MW, RMSE `5443.96` MW.
- H=168h regime (`results/rte_h168_error_by_regime.csv`): `Weekend` | `naive` (`n=551h`) -> MAE `5491.60` MW, RMSE `6826.70` MW.

- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `target_lag_24` -> mean MAE drop `2770.14` MW (std `702.77` MW).
- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `target_lag_168` -> mean MAE drop `960.86` MW (std `467.20` MW).
- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `dayofweek_paris` -> mean MAE drop `857.57` MW (std `142.04` MW).
- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `hour_paris` -> mean MAE drop `476.00` MW (std `134.50` MW).
- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `origin_diff_24` -> mean MAE drop `228.41` MW (std `113.74` MW).
- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `is_holiday_fr` -> mean MAE drop `118.60` MW (std `170.52` MW).
- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `origin_lag_168` -> mean MAE drop `60.86` MW (std `44.45` MW).
- LightGBM H=24h train-tail permutation importance (`results/rte_h24_lgbm_inner_importance.csv`): `origin_roll_std_24` -> mean MAE drop `41.06` MW (std `51.03` MW).
