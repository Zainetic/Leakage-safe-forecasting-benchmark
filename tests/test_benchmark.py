"""End-to-end tests for walk-forward benchmark, M4 cross-check, and MLflow logging."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.benchmark import run_m4_crosscheck, run_rte_benchmark
from tests.conftest import make_synthetic_hourly, make_synthetic_m4_hourly


def test_benchmark_logs_mlflow_parent_and_children(tmp_path: Path) -> None:
    """Verify parent/child MLflow runs and results CSVs on a compact synthetic series."""
    df = make_synthetic_hourly(n=600, trend=0.5)
    results_dir = tmp_path / "results"
    mlruns_dir = tmp_path / "mlruns"

    out = run_rte_benchmark(
        df=df,
        results_dir=results_dir,
        mlruns_dir=mlruns_dir,
        data_sha256="testsha256",
        n_origins=3,
        step=24,
        horizons=(24,),
        seed=42,
        min_train_size=400,
        lgbm_origin_stride=24,
        lgbm_inner_val_hours=48,
        include_auto_arima=False,
        include_mstl=True,
        include_chronos=False,
        experiment_name="test-exp",
    )

    assert (results_dir / "rte_h24_summary.csv").exists()
    assert (results_dir / "rte_h24_per_origin.csv").exists()
    assert (results_dir / "rte_h24_dm_tests.csv").exists()
    assert (results_dir / "rte_h24_forecasts.csv").exists()
    assert (results_dir / "rte_h24_telemetry.csv").exists()
    assert (results_dir / "rte_h24_lgbm_inner_importance.csv").exists()
    dm_df = pd.read_csv(results_dir / "rte_h24_dm_tests.csv")
    assert {"p_value_holm", "significant_holm_0_05"}.issubset(dm_df.columns)

    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    client = MlflowClient()
    exp = client.get_experiment_by_name("test-exp")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    parent_id = out["horizons"]["24"]["mlflow_run_id"]
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent_id]
    # naive, seasonal_naive_24, seasonal_naive_168, mstl, lightgbm_direct
    assert len(children) == 5


def test_m4_crosscheck_logs_mlflow_and_marks_not_zeroshot(tmp_path: Path) -> None:
    """Verify M4 Hourly sanity-check runner completes cleanly and marks zero_shot_valid=False."""
    m4_df = make_synthetic_m4_hourly(n_series=4, length=400, seed=7)
    results_dir = tmp_path / "results"
    mlruns_dir = tmp_path / "mlruns"

    out = run_m4_crosscheck(
        m4_df=m4_df,
        results_dir=results_dir,
        mlruns_dir=mlruns_dir,
        data_sha256="m4sha256",
        horizon=24,
        seed=42,
        include_auto_arima=False,
        include_mstl=True,
        include_chronos=False,
        experiment_name="test-m4-exp",
    )

    assert (results_dir / "m4_h24_summary.csv").exists()
    assert (results_dir / "m4_h24_per_origin.csv").exists()
    assert (results_dir / "m4_h24_dm_tests.csv").exists()
    assert (results_dir / "m4_h24_forecasts.csv").exists()
    assert (results_dir / "m4_h24_telemetry.csv").exists()

    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    client = MlflowClient()
    parent_run = client.get_run(out["mlflow_run_id"])
    assert parent_run.data.params.get("zero_shot_valid") == "False"
