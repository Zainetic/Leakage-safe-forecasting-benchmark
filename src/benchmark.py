"""Walk-forward benchmark runner with MLflow tracking and statistical significance."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

from src.data import sha256_file
from src.models import (
    CHRONOS_CONTAMINATION_AUDIT,
    CHRONOS_MODEL_ID,
    ChronosBoltZeroShotForecaster,
    LightGBMDirectForecaster,
    predict_auto_arima,
    predict_naive,
    predict_seasonal_naive,
)
from src.validation import (
    WalkForwardSplit,
    compute_metrics,
    diebold_mariano_hln,
    generate_walk_forward_splits,
    summarize_against_baseline,
)

MODEL_ORDER = (
    "naive",
    "seasonal_naive_24",
    "seasonal_naive_168",
    "auto_arima",
    "lightgbm_direct",
    "chronos_bolt_small",
)


def _compute_dm_table(
    per_eval_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    id_col: str = "origin_id",
    baseline_model: str = "seasonal_naive_24",
) -> pd.DataFrame:
    """Run DM-HLN tests of each model vs baseline and between the top two models."""
    pivot = per_eval_df.pivot(index=id_col, columns="model", values="mae").sort_index()
    base_loss = pivot[baseline_model].to_numpy(dtype=np.float64)
    rows: list[dict[str, object]] = []

    for model in summary_df["model"].tolist():
        if model == baseline_model:
            continue
        res = diebold_mariano_hln(pivot[model].to_numpy(dtype=np.float64), base_loss, horizon=1)
        rows.append({"comparison": f"{model} vs {baseline_model}", **res})

    non_base = [m for m in summary_df["model"].tolist() if m not in {"naive"}]
    if len(non_base) >= 2:
        best, second = non_base[0], non_base[1]
        res_top2 = diebold_mariano_hln(
            pivot[best].to_numpy(dtype=np.float64),
            pivot[second].to_numpy(dtype=np.float64),
            horizon=1,
        )
        rows.append({"comparison": f"top2: {best} vs {second}", **res_top2})

    return pd.DataFrame(rows)


def configure_mlflow(mlruns_dir: Path, experiment_name: str) -> None:
    """Configure local MLflow file tracking URI and active experiment cleanly."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    mlflow.set_experiment(experiment_name)


def _log_horizon_to_mlflow(
    run_name: str,
    dataset_name: str,
    horizon: int,
    seed: int,
    data_sha256: str,
    per_origin_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    dm_df: pd.DataFrame,
    forecasts_df: pd.DataFrame,
    results_dir: Path,
    prefix: str,
    extra_params: dict[str, Any] | None = None,
    child_extra_metrics: dict[str, dict[int, dict[str, float]]] | None = None,
    child_extra_params: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Log one parent benchmark run and child model runs to MLflow."""
    per_origin_path = results_dir / f"{prefix}_per_origin.csv"
    summary_path = results_dir / f"{prefix}_summary.csv"
    dm_path = results_dir / f"{prefix}_dm_tests.csv"
    forecasts_path = results_dir / f"{prefix}_forecasts.csv"

    per_origin_df.to_csv(per_origin_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    dm_df.to_csv(dm_path, index=False)
    forecasts_df.to_csv(forecasts_path, index=False)

    with mlflow.start_run(run_name=run_name) as parent_run:
        mlflow.log_params(
            {
                "dataset": dataset_name,
                "horizon": horizon,
                "seed": seed,
                "data_sha256": data_sha256,
                "window_type": "expanding",
                **(extra_params or {}),
            }
        )
        mlflow.log_artifact(str(per_origin_path))
        mlflow.log_artifact(str(summary_path))
        mlflow.log_artifact(str(dm_path))
        mlflow.log_artifact(str(forecasts_path))

        for _, srow in summary_df.iterrows():
            model_name = str(srow["model"])
            m_df = per_origin_df[per_origin_df["model"] == model_name].sort_values("origin_id")
            m_fc_path = results_dir / f"_tmp_{prefix}_{model_name}_forecasts.csv"
            forecasts_df[forecasts_df["model"] == model_name].to_csv(m_fc_path, index=False)

            with mlflow.start_run(run_name=model_name, nested=True):
                mlflow.log_params(
                    {
                        "model": model_name,
                        "dataset": dataset_name,
                        "horizon": horizon,
                        "seed": seed,
                        "data_sha256": data_sha256,
                        "n_origins": int(srow["n_origins"]),
                    }
                )
                for _, orow in m_df.iterrows():
                    step = int(orow["origin_id"])
                    step_metrics = {
                        "origin_mase": float(orow["mase"]),
                        "origin_rmse": float(orow["rmse"]),
                        "origin_smape": float(orow["smape"]),
                    }
                    if (
                        child_extra_metrics
                        and model_name in child_extra_metrics
                        and step in child_extra_metrics[model_name]
                    ):
                        step_metrics.update(child_extra_metrics[model_name][step])
                    mlflow.log_metrics(step_metrics, step=step)
                if child_extra_params and model_name in child_extra_params:
                    mlflow.log_params(child_extra_params[model_name])
                child_metrics: dict[str, float] = {
                    "mase_mean": float(srow["mase_mean"]),
                    "mase_median": float(srow["mase_median"]),
                    "rmse_mean": float(srow["rmse_mean"]),
                    "smape_mean": float(srow["smape_mean"]),
                    "impr_vs_snaive24_mean_pct": float(srow["impr_vs_snaive24_mean_pct"]),
                    "impr_vs_snaive24_median_pct": float(srow["impr_vs_snaive24_median_pct"]),
                    "impr_vs_snaive24_iqr_pct": float(srow["impr_vs_snaive24_iqr_pct"]),
                }
                dm_match = dm_df[dm_df["comparison"] == f"{model_name} vs seasonal_naive_24"]
                if not dm_match.empty and np.isfinite(dm_match["dm_hln_stat"].iloc[0]):
                    child_metrics["dm_hln_stat_vs_snaive24"] = float(
                        dm_match["dm_hln_stat"].iloc[0]
                    )
                    child_metrics["dm_hln_pvalue_vs_snaive24"] = float(dm_match["p_value"].iloc[0])
                mlflow.log_metrics(child_metrics)
                mlflow.log_artifact(str(m_fc_path))
            m_fc_path.unlink(missing_ok=True)

        return parent_run.info.run_id


def run_rte_benchmark(
    df: pd.DataFrame,
    results_dir: Path,
    mlruns_dir: Path,
    data_sha256: str,
    n_origins: int = 12,
    step: int = 336,
    horizons: tuple[int, ...] = (24, 168),
    seed: int = 42,
    chronos_context_length: int = 2048,
    min_train_size: int = 24 * 365,
    lgbm_origin_stride: int = 6,
    lgbm_inner_val_hours: int = 14 * 24,
    include_auto_arima: bool = True,
    include_chronos: bool = True,
    experiment_name: str = "leakage-safe-forecasting-benchmark",
) -> dict[str, Any]:
    """Run expanding-window walk-forward benchmark on RTE France across horizons."""
    max_h = max(horizons)
    # Use identical origin timestamps across horizons so H=24 and H=168 are directly comparable.
    base_splits: list[WalkForwardSplit] = generate_walk_forward_splits(
        df,
        n_origins=n_origins,
        horizon=max_h,
        step=step,
        min_train_size=min_train_size,
    )

    configure_mlflow(mlruns_dir, experiment_name)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Precompute origin-invariant models once at `max_h` per origin, then slice `[:h]`.
    chronos_forecaster = (
        ChronosBoltZeroShotForecaster(context_length=chronos_context_length, batch_size=12)
        if include_chronos
        else None
    )
    train_contexts = [
        df["y"].iloc[: sp.train_end_idx].to_numpy(dtype=np.float64) for sp in base_splits
    ]
    chronos_outputs = (
        chronos_forecaster.predict_batch(train_contexts, horizon=max_h)
        if chronos_forecaster is not None
        else None
    )

    invariant_preds: dict[int, dict[str, np.ndarray]] = {}
    for idx, sp in enumerate(base_splits):
        train_df = df.iloc[: sp.train_end_idx].reset_index(drop=True)
        y_train = train_df["y"].to_numpy(dtype=np.float64)
        preds_for_origin: dict[str, np.ndarray] = {
            "naive": predict_naive(y_train, max_h).y_pred,
            "seasonal_naive_24": predict_seasonal_naive(y_train, max_h, 24).y_pred,
            "seasonal_naive_168": predict_seasonal_naive(y_train, max_h, 168).y_pred,
        }
        if include_auto_arima:
            preds_for_origin["auto_arima"] = predict_auto_arima(
                train_df, horizon=max_h, season_length=24
            ).y_pred
        if chronos_outputs is not None:
            preds_for_origin["chronos_bolt_small"] = chronos_outputs[idx].y_pred
        invariant_preds[sp.origin_id] = preds_for_origin

    outputs: dict[str, Any] = {"horizons": {}}
    for h in horizons:
        per_origin_rows: list[dict[str, object]] = []
        forecast_rows: list[dict[str, object]] = []
        lgbm_origin_metrics: dict[int, dict[str, float]] = {}
        lgbm_best_params: dict[str, str] = {}

        for sp in base_splits:
            train_df = df.iloc[: sp.train_end_idx].reset_index(drop=True)
            test_df = df.iloc[sp.test_start_idx : sp.test_start_idx + h].reset_index(drop=True)
            y_train = train_df["y"].to_numpy(dtype=np.float64)
            y_true = test_df["y"].to_numpy(dtype=np.float64)

            origin_preds = dict(invariant_preds[sp.origin_id])
            effective_stride = lgbm_origin_stride if h <= 24 else max(lgbm_origin_stride, 24)
            lgbm = LightGBMDirectForecaster(
                horizon=h,
                seed=seed,
                origin_stride=effective_stride,
                inner_val_hours=lgbm_inner_val_hours,
            )
            lgbm_out = lgbm.fit_and_predict(train_df)
            origin_preds["lightgbm_direct"] = lgbm_out.y_pred
            if "inner_val_mae" in lgbm_out.metadata:
                lgbm_origin_metrics[sp.origin_id] = {
                    "origin_inner_val_mae": float(lgbm_out.metadata["inner_val_mae"])
                }
            if "best_params" in lgbm_out.metadata:
                lgbm_best_params[f"origin_{sp.origin_id}_best_params"] = json.dumps(
                    lgbm_out.metadata["best_params"], sort_keys=True
                )

            for model_name in MODEL_ORDER:
                if model_name not in origin_preds:
                    continue
                y_pred = origin_preds[model_name][:h]
                metrics = compute_metrics(y_true, y_pred, y_train, m=24)
                per_origin_rows.append(
                    {
                        "origin_id": sp.origin_id,
                        "origin_ds": str(sp.origin_ds),
                        "train_len": len(train_df),
                        "test_start_ds": str(sp.test_min_ds),
                        "test_end_ds": str(test_df["ds"].iloc[-1]),
                        "model": model_name,
                        **metrics,
                    }
                )
                for step_idx in range(h):
                    forecast_rows.append(
                        {
                            "origin_id": sp.origin_id,
                            "origin_ds": str(sp.origin_ds),
                            "step": step_idx + 1,
                            "target_ds": str(test_df["ds"].iloc[step_idx]),
                            "model": model_name,
                            "y_true": float(y_true[step_idx]),
                            "y_pred": float(y_pred[step_idx]),
                        }
                    )

        per_origin_df = pd.DataFrame(per_origin_rows)
        summary_df = summarize_against_baseline(per_origin_df, baseline_model="seasonal_naive_24")
        dm_df = _compute_dm_table(per_origin_df, summary_df, id_col="origin_id")
        forecasts_df = pd.DataFrame(forecast_rows)

        prefix = f"rte_h{h}"
        run_id = _log_horizon_to_mlflow(
            run_name=f"rte_france_h{h}",
            dataset_name="rte_france_hourly",
            horizon=h,
            seed=seed,
            data_sha256=data_sha256,
            per_origin_df=per_origin_df,
            summary_df=summary_df,
            dm_df=dm_df,
            forecasts_df=forecasts_df,
            results_dir=results_dir,
            prefix=prefix,
            extra_params={
                "n_origins": n_origins,
                "step_hours": step,
                "chronos_model_id": CHRONOS_MODEL_ID if include_chronos else "disabled",
                "chronos_context_length": chronos_context_length,
            },
            child_extra_metrics={"lightgbm_direct": lgbm_origin_metrics},
            child_extra_params={"lightgbm_direct": lgbm_best_params},
        )
        outputs["horizons"][str(h)] = {
            "mlflow_run_id": run_id,
            "summary": summary_df.to_dict(orient="records"),
            "dm_tests": dm_df.to_dict(orient="records"),
        }

    return outputs


def run_m4_crosscheck(
    m4_df: pd.DataFrame,
    results_dir: Path,
    mlruns_dir: Path,
    data_sha256: str,
    horizon: int = 24,
    seed: int = 42,
    chronos_context_length: int = 2048,
    include_auto_arima: bool = True,
    include_chronos: bool = True,
    experiment_name: str = "leakage-safe-forecasting-benchmark",
) -> dict[str, Any]:
    """Cross-check baselines, AutoARIMA, and Chronos-Bolt across M4 Hourly series.

    Explicitly treated as an in-domain sanity check (not zero-shot) because M4 Hourly
    is in the Chronos pretraining benchmark suite.
    """
    configure_mlflow(mlruns_dir, experiment_name)
    results_dir.mkdir(parents=True, exist_ok=True)

    series_ids = sorted(m4_df["unique_id"].unique().tolist())
    train_parts: list[pd.DataFrame] = []
    test_map: dict[str, np.ndarray] = {}
    train_map: dict[str, np.ndarray] = {}

    for uid in series_ids:
        sdf = m4_df[m4_df["unique_id"] == uid].sort_values("ds").reset_index(drop=True)
        train_parts.append(sdf.iloc[:-horizon])
        train_map[uid] = sdf["y"].iloc[:-horizon].to_numpy(dtype=np.float64)
        test_map[uid] = sdf["y"].iloc[-horizon:].to_numpy(dtype=np.float64)

    train_all_df = pd.concat(train_parts, ignore_index=True)

    arima_preds: dict[str, np.ndarray] = {}
    if include_auto_arima:
        sf = StatsForecast(
            models=[
                AutoARIMA(
                    season_length=24,
                    max_p=2,
                    max_q=2,
                    max_P=1,
                    max_Q=1,
                    approximation=True,
                    stepwise=True,
                )
            ],
            freq=1,
            n_jobs=1,
        )
        sf.fit(train_all_df[["unique_id", "ds", "y"]])
        fc_df = sf.predict(h=horizon)
        for uid, grp in fc_df.groupby("unique_id", sort=False):
            arima_preds[str(uid)] = grp["AutoARIMA"].to_numpy(dtype=np.float64)

    chronos_preds: dict[str, np.ndarray] = {}
    if include_chronos:
        forecaster = ChronosBoltZeroShotForecaster(
            context_length=chronos_context_length, batch_size=32
        )
        batch_out = forecaster.predict_batch(
            [train_map[uid] for uid in series_ids], horizon=horizon
        )
        for uid, out in zip(series_ids, batch_out, strict=True):
            chronos_preds[uid] = out.y_pred

    per_series_rows: list[dict[str, object]] = []
    forecast_rows: list[dict[str, object]] = []

    for idx, uid in enumerate(series_ids):
        y_tr = train_map[uid]
        y_te = test_map[uid]
        preds_map: dict[str, np.ndarray] = {
            "naive": predict_naive(y_tr, horizon).y_pred,
            "seasonal_naive_24": predict_seasonal_naive(y_tr, horizon, 24).y_pred,
            "seasonal_naive_168": predict_seasonal_naive(y_tr, horizon, 168).y_pred,
        }
        if uid in arima_preds:
            preds_map["auto_arima"] = arima_preds[uid]
        if uid in chronos_preds:
            preds_map["chronos_bolt_small"] = chronos_preds[uid]

        for model_name, y_pred in preds_map.items():
            metrics = compute_metrics(y_te, y_pred, y_tr, m=24)
            per_series_rows.append(
                {
                    "origin_id": idx,
                    "unique_id": uid,
                    "train_len": len(y_tr),
                    "model": model_name,
                    **metrics,
                }
            )
            for step_idx in range(horizon):
                forecast_rows.append(
                    {
                        "origin_id": idx,
                        "unique_id": uid,
                        "step": step_idx + 1,
                        "model": model_name,
                        "y_true": float(y_te[step_idx]),
                        "y_pred": float(y_pred[step_idx]),
                    }
                )

    per_series_df = pd.DataFrame(per_series_rows)
    summary_df = summarize_against_baseline(per_series_df, baseline_model="seasonal_naive_24")
    dm_df = _compute_dm_table(per_series_df, summary_df, id_col="origin_id")
    forecasts_df = pd.DataFrame(forecast_rows)

    run_id = _log_horizon_to_mlflow(
        run_name=f"m4_hourly_100_h{horizon}_sanity_check",
        dataset_name="m4_hourly_100",
        horizon=horizon,
        seed=seed,
        data_sha256=data_sha256,
        per_origin_df=per_series_df,
        summary_df=summary_df,
        dm_df=dm_df,
        forecasts_df=forecasts_df,
        results_dir=results_dir,
        prefix=f"m4_h{horizon}",
        extra_params={"n_series": len(series_ids), "zero_shot_valid": False},
    )
    return {
        "mlflow_run_id": run_id,
        "summary": summary_df.to_dict(orient="records"),
        "dm_tests": dm_df.to_dict(orient="records"),
    }


def run_all_benchmarks(root: Path, seed: int = 42) -> dict[str, Any]:
    """Run RTE France (H=24 and H=168) and M4 Hourly (H=24) benchmarks."""
    rte_path = root / "data" / "processed" / "rte_france_hourly.parquet"
    m4_path = root / "data" / "processed" / "m4_hourly_100.parquet"
    results_dir = root / "results"
    mlruns_dir = root / "mlruns"

    rte_df = pd.read_parquet(rte_path)
    m4_df = pd.read_parquet(m4_path)
    rte_sha = sha256_file(rte_path)
    m4_sha = sha256_file(m4_path)

    rte_res = run_rte_benchmark(
        df=rte_df,
        results_dir=results_dir,
        mlruns_dir=mlruns_dir,
        data_sha256=rte_sha,
        n_origins=12,
        step=336,
        horizons=(24, 168),
        seed=seed,
    )
    m4_res = run_m4_crosscheck(
        m4_df=m4_df,
        results_dir=results_dir,
        mlruns_dir=mlruns_dir,
        data_sha256=m4_sha,
        horizon=24,
        seed=seed,
    )

    metadata = {
        "seed": seed,
        "rte_data_sha256": rte_sha,
        "m4_data_sha256": m4_sha,
        "chronos_contamination_audit": CHRONOS_CONTAMINATION_AUDIT,
        "rte": rte_res,
        "m4_sanity_check": m4_res,
    }
    (results_dir / "benchmark_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
