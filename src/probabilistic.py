"""Phase 7 probabilistic evaluation: 80% prediction intervals, coverage, and pinball loss."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd

from src.data import sha256_file
from src.models import (
    CHRONOS_CONTEXT_LENGTH,
    ChronosBoltZeroShotForecaster,
    LightGBMDirectForecaster,
    predict_auto_arima,
)
from src.validation import compute_interval_metrics, generate_walk_forward_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def run_probabilistic_benchmark(
    df: pd.DataFrame,
    results_dir: Path,
    mlruns_dir: Path,
    data_sha256: str,
    n_origins: int = 12,
    horizon: int = 24,
    step: int = 336,
    seed: int = 42,
    min_train_size: int = 24 * 365,
    lgbm_origin_stride: int = 6,
    lgbm_inner_val_hours: int = 14 * 24,
    include_auto_arima: bool = True,
    include_chronos: bool = True,
    experiment_name: str = "leakage-safe-forecasting-benchmark",
) -> pd.DataFrame:
    """Evaluate 80% prediction intervals across expanding-window walk-forward origins."""
    results_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_walk_forward_splits(
        df, n_origins=n_origins, horizon=168, step=step, min_train_size=min_train_size
    )

    chronos_outputs = None
    if include_chronos:
        forecaster = ChronosBoltZeroShotForecaster(
            context_length=CHRONOS_CONTEXT_LENGTH, batch_size=12
        )
        contexts = [df["y"].iloc[: sp.train_end_idx].to_numpy(dtype=np.float64) for sp in splits]
        chronos_outputs = forecaster.predict_batch(contexts, horizon=horizon)

    per_origin_rows: list[dict[str, object]] = []
    interval_rows: list[dict[str, object]] = []

    for idx, sp in enumerate(splits):
        train_df = df.iloc[: sp.train_end_idx].reset_index(drop=True)
        test_df = df.iloc[sp.test_start_idx : sp.test_start_idx + horizon].reset_index(drop=True)
        y_true = test_df["y"].to_numpy(dtype=np.float64)

        outputs = []
        if include_auto_arima:
            outputs.append(
                predict_auto_arima(
                    train_df, horizon=horizon, season_length=24, include_80_intervals=True
                )
            )
        lgbm_q = LightGBMDirectForecaster(
            horizon=horizon,
            seed=seed,
            origin_stride=lgbm_origin_stride,
            inner_val_hours=lgbm_inner_val_hours,
        )
        outputs.append(lgbm_q.fit_and_predict_quantiles(train_df))
        if chronos_outputs is not None:
            outputs.append(chronos_outputs[idx])

        for out in outputs:
            assert out.y_lo_80 is not None and out.y_hi_80 is not None
            im = compute_interval_metrics(y_true, out.y_lo_80, out.y_hi_80)
            per_origin_rows.append(
                {
                    "origin_id": sp.origin_id,
                    "origin_ds": str(sp.origin_ds),
                    "model": out.model_name,
                    **im,
                }
            )
            for s_idx in range(horizon):
                interval_rows.append(
                    {
                        "origin_id": sp.origin_id,
                        "step": s_idx + 1,
                        "model": out.model_name,
                        "y_true": float(y_true[s_idx]),
                        "y_pred": float(out.y_pred[s_idx]),
                        "y_lo_80": float(out.y_lo_80[s_idx]),
                        "y_hi_80": float(out.y_hi_80[s_idx]),
                    }
                )

    per_origin_df = pd.DataFrame(per_origin_rows)
    intervals_df = pd.DataFrame(interval_rows)

    summary_rows = []
    for model, grp in per_origin_df.groupby("model", sort=False):
        summary_rows.append(
            {
                "model": model,
                "n_origins": int(len(grp)),
                "coverage_80_mean": float(grp["coverage_80"].mean()),
                "coverage_80_median": float(grp["coverage_80"].median()),
                "coverage_gap_from_80_pct": float((grp["coverage_80"].mean() - 0.80) * 100.0),
                "mean_width_80_mw": float(grp["mean_width_80"].mean()),
                "pinball_q10_mean": float(grp["pinball_q10"].mean()),
                "pinball_q90_mean": float(grp["pinball_q90"].mean()),
                "pinball_mean_80": float(grp["pinball_mean_80"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("pinball_mean_80").reset_index(drop=True)

    per_origin_csv = results_dir / f"rte_h{horizon}_probabilistic_per_origin.csv"
    summary_csv = results_dir / f"rte_h{horizon}_probabilistic_summary.csv"
    intervals_csv = results_dir / f"rte_h{horizon}_probabilistic_intervals.csv"
    per_origin_df.to_csv(per_origin_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    intervals_df.to_csv(intervals_csv, index=False)

    # Plot Origin 11 80% prediction intervals
    plot_path = results_dir / "plot_intervals_origin11.png"
    target_origin = 11 if 11 in intervals_df["origin_id"].unique() else int(
        intervals_df["origin_id"].max()
    )
    sub_plot = intervals_df[intervals_df["origin_id"] == target_origin]
    models = sub_plot["model"].unique().tolist()
    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 4.0), sharey=True)
    if len(models) == 1:
        axes = [axes]
    palette = {
        "auto_arima": "#d95f02",
        "lightgbm_quantile": "#1b9e77",
        "chronos_bolt_small": "#7570b3",
    }
    for ax, model in zip(axes, models, strict=True):
        msub = sub_plot[sub_plot["model"] == model].sort_values("step")
        steps = msub["step"].to_numpy()
        c = palette.get(model, "#2b5c8f")
        ax.fill_between(
            steps, msub["y_lo_80"], msub["y_hi_80"], color=c, alpha=0.22, label="80% PI"
        )
        ax.plot(steps, msub["y_pred"], color=c, linewidth=1.6, label="Median/Point")
        ax.plot(steps, msub["y_true"], color="black", linewidth=1.8, linestyle="--", label="Actual")
        ax.set_title(model)
        ax.set_xlabel("Horizon Step (h)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Consumption (MW)")
    fig.suptitle(f"RTE France H={horizon}h: 80% Prediction Intervals (Origin {target_origin})")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    # Log to MLflow
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=f"rte_france_h{horizon}_probabilistic"):
        mlflow.log_params(
            {
                "dataset": "rte_france_hourly",
                "horizon": horizon,
                "n_origins": n_origins,
                "seed": seed,
                "target_coverage": 0.80,
                "data_sha256": data_sha256,
            }
        )
        mlflow.log_artifact(str(per_origin_csv))
        mlflow.log_artifact(str(summary_csv))
        mlflow.log_artifact(str(plot_path))
        for _, row in summary_df.iterrows():
            m_name = str(row["model"])
            with mlflow.start_run(run_name=f"{m_name}_pi80", nested=True):
                mlflow.log_params({"model": m_name, "horizon": horizon})
                mlflow.log_metrics(
                    {
                        "coverage_80_mean": float(row["coverage_80_mean"]),
                        "mean_width_80_mw": float(row["mean_width_80_mw"]),
                        "pinball_mean_80": float(row["pinball_mean_80"]),
                    }
                )

    return summary_df


def run_rte_probabilistic(root: Path) -> pd.DataFrame:
    """Convenience runner loading processed RTE parquet."""
    rte_path = root / "data" / "processed" / "rte_france_hourly.parquet"
    df = pd.read_parquet(rte_path)
    return run_probabilistic_benchmark(
        df=df,
        results_dir=root / "results",
        mlruns_dir=root / "mlruns",
        data_sha256=sha256_file(rte_path),
    )
