"""End-to-end test for walk-forward benchmark execution and MLflow logging."""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.benchmark import run_rte_benchmark


def test_benchmark_logs_mlflow_parent_and_children(tmp_path: Path) -> None:
    """Verify parent/child MLflow runs and results CSVs on a compact synthetic series."""
    n = 600
    t = np.arange(n, dtype=np.float64)
    df = pd.DataFrame(
        {
            "unique_id": "FR_load",
            "ds": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"),
            "y": 50000.0 + 5000.0 * np.sin(2.0 * np.pi * t / 24.0) + t * 0.5,
        }
    )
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
        include_chronos=False,
        experiment_name="test-exp",
    )

    assert (results_dir / "rte_h24_summary.csv").exists()
    assert (results_dir / "rte_h24_per_origin.csv").exists()
    assert (results_dir / "rte_h24_dm_tests.csv").exists()
    assert (results_dir / "rte_h24_forecasts.csv").exists()

    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    client = MlflowClient()
    exp = client.get_experiment_by_name("test-exp")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    parent_id = out["horizons"]["24"]["mlflow_run_id"]
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent_id]
    # naive, seasonal_naive_24, seasonal_naive_168, lightgbm_direct
    assert len(children) == 4
