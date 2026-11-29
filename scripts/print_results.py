"""Print benchmark results straight from MLflow (`mlruns/`) and `results/` CSVs."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parent.parent


def print_mlflow_runs(mlruns_dir: Path, experiment_name: str) -> None:
    """Query local MLflow tracking store and print parent/child run metrics."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        print("No MLflow experiment found.")
        return

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["attributes.start_time DESC"],
    )
    rows = []
    for r in runs:
        rows.append(
            {
                "run_name": r.info.run_name,
                "run_id": r.info.run_id[:8],
                "parent_id": r.data.tags.get("mlflow.parentRunId", "-")[:8],
                "dataset": r.data.params.get("dataset", ""),
                "horizon": r.data.params.get("horizon", ""),
                "model": r.data.params.get("model", "(parent)"),
                "mase_mean": r.data.metrics.get("mase_mean"),
                "mase_median": r.data.metrics.get("mase_median"),
                "impr_mean_pct": r.data.metrics.get("impr_vs_snaive24_mean_pct"),
            }
        )
    print("=== MLFLOW RUNS ===")
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    """Print MLflow run registry and saved summary/DM tables from results/."""
    mlruns_dir = ROOT / "mlruns"
    results_dir = ROOT / "results"
    print_mlflow_runs(mlruns_dir, "leakage-safe-forecasting-benchmark")

    for name, title in [
        ("rte_h24", "RTE France H=24h (Zero-Shot Clean Window)"),
        ("rte_h168", "RTE France H=168h (Zero-Shot Clean Window)"),
        ("m4_h24", "M4 Hourly 100 Series H=24h (In-Domain Sanity Check Only)"),
    ]:
        summary_file = results_dir / f"{name}_summary.csv"
        dm_file = results_dir / f"{name}_dm_tests.csv"
        if summary_file.exists():
            print(f"\n=== {title}: SUMMARY ===")
            print(pd.read_csv(summary_file).to_string(index=False))
        if dm_file.exists():
            print(f"\n=== {title}: DIEBOLD-MARIANO (HLN) ===")
            print(pd.read_csv(dm_file).to_string(index=False))

    prob_file = results_dir / "rte_h24_probabilistic_summary.csv"
    if prob_file.exists():
        print("\n=== RTE France H=24h: 80% PREDICTION INTERVALS ===")
        print(pd.read_csv(prob_file).to_string(index=False))

    leak_file = results_dir / "leakage_demo_comparison.csv"
    if leak_file.exists():
        print("\n=== DELIBERATE LEAKAGE DEMO (INTENTIONALLY BROKEN CONTROLS) ===")
        print(pd.read_csv(leak_file).to_string(index=False))

    tel24_file = results_dir / "rte_h24_telemetry.csv"
    if tel24_file.exists():
        print("\n=== RTE France H=24h: LATENCY & MEMORY TELEMETRY ===")
        print(pd.read_csv(tel24_file).to_string(index=False))

    reg168_file = results_dir / "rte_h168_error_by_regime.csv"
    if reg168_file.exists():
        print("\n=== RTE France H=168h: MAE BY CALENDAR REGIME ===")
        print(pd.read_csv(reg168_file).to_string(index=False))

    imp_file = results_dir / "rte_h24_lgbm_inner_importance.csv"
    if imp_file.exists():
        print("\n=== LIGHTGBM H=24h: TOP CAUSAL TRAIN-TAIL PERMUTATION IMPORTANCES ===")
        print(pd.read_csv(imp_file).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
