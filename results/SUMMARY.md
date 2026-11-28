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
- `seasonal_naive_24` (`n=12`): MASE mean `0.560432` (median `0.480702`, std `0.324187`), RMSE mean `1647.01` MW, sMAPE mean `3.1907%`, improvement vs `seasonal_naive_24` `0.00%` mean / `0.00%` median (IQR `0.00%`, range `[0.00%, 0.00%]`).
- `auto_arima` (`n=12`): MASE mean `0.763178` (median `0.759499`, std `0.255758`), RMSE mean `2280.32` MW, sMAPE mean `4.1487%`, improvement vs `seasonal_naive_24` `-60.95%` mean / `-70.22%` median (IQR `108.70%`, range `[-176.63%, 42.57%]`).
- `seasonal_naive_168` (`n=12`): MASE mean `1.118279` (median `0.777257`, std `1.109260`), RMSE mean `3048.61` MW, sMAPE mean `5.7257%`, improvement vs `seasonal_naive_24` `-95.56%` mean / `-72.51%` median (IQR `86.89%`, range `[-390.62%, 46.72%]`).
- `naive` (`n=12`): MASE mean `1.651143` (median `1.693955`, std `0.247136`), RMSE mean `4993.33` MW, sMAPE mean `9.1501%`, improvement vs `seasonal_naive_24` `-270.66%` mean / `-215.44%` median (IQR `308.90%`, range `[-550.43%, -3.68%]`).

- DM-HLN `lightgbm_direct vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `-3.2222`, p-value `0.008127`, significant_0_05=`True`.
- DM-HLN `chronos_bolt_small vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `-2.5800`, p-value `0.025591`, significant_0_05=`True`.
- DM-HLN `auto_arima vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `2.2645`, p-value `0.044735`, significant_0_05=`True`.
- DM-HLN `seasonal_naive_168 vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `2.2499`, p-value `0.045895`, significant_0_05=`True`.
- DM-HLN `naive vs seasonal_naive_24` (`results/rte_h24_dm_tests.csv`): stat `8.6532`, p-value `0.000003`, significant_0_05=`True`.
- DM-HLN `top2: lightgbm_direct vs chronos_bolt_small` (`results/rte_h24_dm_tests.csv`): stat `-0.4783`, p-value `0.641782`, significant_0_05=`False`.

## 3. RTE France H=168h (`results/rte_h168_summary.csv` & `results/rte_h168_dm_tests.csv`)
- `chronos_bolt_small` (`n=12`): MASE mean `0.727834` (median `0.563328`), RMSE mean `2272.40` MW, sMAPE mean `3.9460%`, improvement vs `seasonal_naive_24` `38.97%` mean / `47.82%` median (IQR `11.11%`).
- `lightgbm_direct` (`n=12`): MASE mean `1.022152` (median `0.972708`), RMSE mean `2954.75` MW, sMAPE mean `5.6476%`, improvement vs `seasonal_naive_24` `7.04%` mean / `7.79%` median (IQR `69.80%`).
- `seasonal_naive_168` (`n=12`): MASE mean `1.116073` (median `0.838328`), RMSE mean `3324.15` MW, sMAPE mean `5.9162%`, improvement vs `seasonal_naive_24` `5.83%` mean / `27.31%` median (IQR `54.05%`).
- `seasonal_naive_24` (`n=12`): MASE mean `1.139768` (median `1.082371`), RMSE mean `3758.68` MW, sMAPE mean `6.3464%`, improvement vs `seasonal_naive_24` `0.00%` mean / `0.00%` median (IQR `0.00%`).
- `auto_arima` (`n=12`): MASE mean `1.173128` (median `1.121134`), RMSE mean `3626.62` MW, sMAPE mean `6.4697%`, improvement vs `seasonal_naive_24` `-3.57%` mean / `-0.80%` median (IQR `22.76%`).
- `naive` (`n=12`): MASE mean `1.928695` (median `1.933057`), RMSE mean `5945.78` MW, sMAPE mean `10.7855%`, improvement vs `seasonal_naive_24` `-75.95%` mean / `-75.92%` median (IQR `55.53%`).

- DM-HLN `chronos_bolt_small vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `-4.6965`, p-value `0.000654`, significant_0_05=`True`.
- DM-HLN `lightgbm_direct vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `-0.8606`, p-value `0.407848`, significant_0_05=`False`.
- DM-HLN `seasonal_naive_168 vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `-0.1121`, p-value `0.912728`, significant_0_05=`False`.
- DM-HLN `auto_arima vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `0.6459`, p-value `0.531558`, significant_0_05=`False`.
- DM-HLN `naive vs seasonal_naive_24` (`results/rte_h168_dm_tests.csv`): stat `9.5759`, p-value `0.000001`, significant_0_05=`True`.
- DM-HLN `top2: chronos_bolt_small vs lightgbm_direct` (`results/rte_h168_dm_tests.csv`): stat `-1.5431`, p-value `0.151078`, significant_0_05=`False`.

## 4. M4 Hourly 100 Series H=24h Sanity Check (`results/m4_h24_summary.csv` & `results/m4_h24_dm_tests.csv`)
- `chronos_bolt_small` (`n=100`): MASE mean `0.836563` (median `0.620778`), RMSE mean `333.55`, sMAPE mean `10.3759%`.
- `auto_arima` (`n=100`): MASE mean `0.868551` (median `0.721093`), RMSE mean `456.68`, sMAPE mean `14.3897%`.
- `seasonal_naive_24` (`n=100`): MASE mean `1.018970` (median `0.918957`), RMSE mean `536.50`, sMAPE mean `14.4367%`.
- `seasonal_naive_168` (`n=100`): MASE mean `2.977622` (median `1.393819`), RMSE mean `496.79`, sMAPE mean `15.1574%`.
- `naive` (`n=100`): MASE mean `11.570442` (median `3.736435`), RMSE mean `2033.17`, sMAPE mean `45.9137%`.
- DM-HLN `chronos_bolt_small vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `-1.9842`, p-value `0.050007`, significant_0_05=`False`.
- DM-HLN `auto_arima vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `-1.3704`, p-value `0.173651`, significant_0_05=`False`.
- DM-HLN `seasonal_naive_168 vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `-0.7722`, p-value `0.441863`, significant_0_05=`False`.
- DM-HLN `naive vs seasonal_naive_24` (`results/m4_h24_dm_tests.csv`): stat `1.9405`, p-value `0.055166`, significant_0_05=`False`.
- DM-HLN `top2: chronos_bolt_small vs auto_arima` (`results/m4_h24_dm_tests.csv`): stat `-2.3295`, p-value `0.021863`, significant_0_05=`True`.

## 5. Leakage Demo — Intentionally Broken Controls (`results/leakage_demo_comparison.csv`)
- `clean_walk_forward_lgbm`: MASE mean `0.352204`, RMSE mean `1064.73` MW, apparent MASE reduction `0.00%`.
- `leaky_kfold_global_scaler (BROKEN)`: MASE mean `0.281503`, RMSE mean `884.32` MW, apparent MASE reduction `20.07%`.
- `leaky_future_features_global_scaler (BROKEN)`: MASE mean `0.153394`, RMSE mean `473.83` MW, apparent MASE reduction `56.45%`.

## 6. Foundation Model Contamination Audit (`results/benchmark_metadata.json`)
- Model: `amazon/chronos-bolt-small` (HF release `2024-11-26`, context length `2048`, native prediction length `64`).
- RTE France: Temporally unseen for 2025-2026 evaluation origins (strictly postdates Nov 2024 release); domain-adjacent to public electricity load datasets in pretraining.
- M4 Hourly: CONTAMINATED / IN-DOMAIN: M4 (Hourly) is explicitly in Benchmark I (In-Domain) of the Chronos paper. Never report M4 Hourly as zero-shot.

## 7. Probabilistic Evaluation — 80% Prediction Intervals (`results/rte_h24_probabilistic_summary.csv`)
- `lightgbm_quantile` (`n=12`): coverage_80 mean `75.35%` (median `75.00%`), mean width `2648.54` MW, pinball_q10 `209.83`, pinball_q90 `200.86`, pinball_mean_80 `205.35`.
- `chronos_bolt_small` (`n=12`): coverage_80 mean `90.97%` (median `100.00%`), mean width `3900.78` MW, pinball_q10 `320.72`, pinball_q90 `192.42`, pinball_mean_80 `256.57`.
- `auto_arima` (`n=12`): coverage_80 mean `94.79%` (median `97.92%`), mean width `7702.25` MW, pinball_q10 `557.91`, pinball_q90 `259.41`, pinball_mean_80 `408.66`.
