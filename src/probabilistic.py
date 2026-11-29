"""Phase 7 probabilistic evaluation: 80% intervals, causal Split CQR, coverage, and pinball loss."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import mlflow
import numpy as np
import pandas as pd

from src.benchmark import configure_mlflow
from src.data import sha256_file
from src.models import (
    CHRONOS_CONTEXT_LENGTH,
    ChronosBoltZeroShotForecaster,
    ForecastOutput,
    LightGBMDirectForecaster,
    predict_auto_arima,
    predict_mstl,
)
from src.validation import (
    apply_split_conformal_cqr,
    compute_cqr_nonconformity_qhat,
    compute_interval_metrics,
    generate_walk_forward_splits,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _calibrate_chronos_origin_cqr(
    forecaster: ChronosBoltZeroShotForecaster,
    y_train: np.ndarray,
    raw_output: ForecastOutput,
    horizon: int,
    cal_windows: int = 14,
    alpha: float = 0.20,
) -> ForecastOutput:
    """Calibrate Chronos 80% intervals strictly from trailing train-window residuals."""
    assert raw_output.y_lo_80 is not None and raw_output.y_hi_80 is not None
    n_train = len(y_train)
    cal_len = min(cal_windows * horizon + horizon, max(horizon * 3, n_train // 8))
    cal_start = max(horizon, n_train - cal_len)
    cal_origins = np.arange(cal_start, n_train - horizon, horizon, dtype=np.int64)
    if len(cal_origins) == 0:
        cal_origins = np.array([cal_start], dtype=np.int64)

    cal_contexts = [y_train[: int(idx) + 1] for idx in cal_origins]
    cal_preds = forecaster.predict_batch(cal_contexts, horizon=horizon)

    y_cal_list: list[np.ndarray] = []
    lo_cal_list: list[np.ndarray] = []
    hi_cal_list: list[np.ndarray] = []
    for idx, out in zip(cal_origins, cal_preds, strict=True):
        assert out.y_lo_80 is not None and out.y_hi_80 is not None
        y_cal_list.append(y_train[int(idx) + 1 : int(idx) + 1 + horizon])
        lo_cal_list.append(out.y_lo_80)
        hi_cal_list.append(out.y_hi_80)

    y_cal = np.concatenate(y_cal_list)
    lo_cal = np.concatenate(lo_cal_list)
    hi_cal = np.concatenate(hi_cal_list)
    q_hat = compute_cqr_nonconformity_qhat(y_cal, lo_cal, hi_cal, alpha=alpha)
    cal_lo, cal_hi = apply_split_conformal_cqr(raw_output.y_lo_80, raw_output.y_hi_80, q_hat)

    return ForecastOutput(
        model_name="chronos_cqr",
        y_pred=raw_output.y_pred,
        metadata={
            **raw_output.metadata,
            "cqr_qhat": q_hat,
            "cal_points": int(len(y_cal)),
        },
        y_lo_80=cal_lo,
        y_hi_80=cal_hi,
    )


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
    origin_anchor_horizon: int = 168,
    lgbm_origin_stride: int = 6,
    lgbm_inner_val_hours: int = 14 * 24,
    include_auto_arima: bool = True,
    include_mstl: bool = True,
    include_chronos: bool = True,
    include_cqr: bool = True,
    experiment_name: str = "leakage-safe-forecasting-benchmark",
) -> pd.DataFrame:
    """Evaluate 80% prediction intervals and causal Split CQR across walk-forward origins."""
    results_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_walk_forward_splits(
        df,
        n_origins=n_origins,
        horizon=max(horizon, origin_anchor_horizon),
        step=step,
        min_train_size=min_train_size,
    )

    chronos_forecaster: ChronosBoltZeroShotForecaster | None = None
    chronos_outputs = None
    if include_chronos:
        chronos_forecaster = ChronosBoltZeroShotForecaster(
            context_length=CHRONOS_CONTEXT_LENGTH, batch_size=12
        )
        contexts = [df["y"].iloc[: sp.train_end_idx].to_numpy(dtype=np.float64) for sp in splits]
        chronos_outputs = chronos_forecaster.predict_batch(contexts, horizon=horizon)

    per_origin_rows: list[dict[str, object]] = []
    interval_rows: list[dict[str, object]] = []

    for idx, sp in enumerate(splits):
        train_df = df.iloc[: sp.train_end_idx].reset_index(drop=True)
        test_df = df.iloc[sp.test_start_idx : sp.test_start_idx + horizon].reset_index(drop=True)
        y_train = train_df["y"].to_numpy(dtype=np.float64)
        y_true = test_df["y"].to_numpy(dtype=np.float64)

        outputs: list[ForecastOutput] = []
        if include_auto_arima:
            outputs.append(
                predict_auto_arima(
                    train_df, horizon=horizon, season_length=24, include_80_intervals=True
                )
            )
        if include_mstl:
            outputs.append(
                predict_mstl(
                    train_df, horizon=horizon, season_lengths=(24, 168), include_80_intervals=True
                )
            )
        lgbm_q = LightGBMDirectForecaster(
            horizon=horizon,
            seed=seed,
            origin_stride=lgbm_origin_stride,
            inner_val_hours=lgbm_inner_val_hours,
        )
        outputs.append(lgbm_q.fit_and_predict_quantiles(train_df))
        if include_cqr:
            lgbm_cqr = LightGBMDirectForecaster(
                horizon=horizon,
                seed=seed,
                origin_stride=lgbm_origin_stride,
                inner_val_hours=lgbm_inner_val_hours,
            )
            outputs.append(lgbm_cqr.fit_and_predict_quantiles_cqr(train_df))

        if chronos_outputs is not None and chronos_forecaster is not None:
            raw_chronos = chronos_outputs[idx]
            outputs.append(raw_chronos)
            if include_cqr:
                outputs.append(
                    _calibrate_chronos_origin_cqr(
                        chronos_forecaster,
                        y_train=y_train,
                        raw_output=raw_chronos,
                        horizon=horizon,
                    )
                )

        for out in outputs:
            assert out.y_lo_80 is not None and out.y_hi_80 is not None
            im = compute_interval_metrics(y_true, out.y_lo_80, out.y_hi_80)
            per_origin_rows.append(
                {
                    "origin_id": sp.origin_id,
                    "origin_ds": str(sp.origin_ds),
                    "model": out.model_name,
                    "cqr_qhat": float(out.metadata.get("cqr_qhat", 0.0)),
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
                "cqr_qhat_mean_mw": float(grp["cqr_qhat"].mean()),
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

    # Plot 80% prediction intervals for target origin (Origin 11 on full 12-origin runs)
    target_origin = (
        11 if 11 in intervals_df["origin_id"].unique() else int(intervals_df["origin_id"].max())
    )
    plot_path = results_dir / f"plot_intervals_origin{target_origin}.png"
    sub_plot = intervals_df[intervals_df["origin_id"] == target_origin]
    models = sub_plot["model"].unique().tolist()
    ncols = min(3, len(models))
    nrows = math.ceil(len(models) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows), sharey=True, squeeze=False
    )
    flat_axes = axes.ravel()
    palette = {
        "auto_arima": "#d95f02",
        "mstl": "#e6ab02",
        "lightgbm_quantile": "#1b9e77",
        "lightgbm_cqr": "#006d2c",
        "chronos_bolt_small": "#7570b3",
        "chronos_cqr": "#54278f",
    }
    for ax, model in zip(flat_axes, models, strict=False):
        msub = sub_plot[sub_plot["model"] == model].sort_values("step")
        steps = msub["step"].to_numpy()
        c = palette.get(model, "#2b5c8f")
        ax.fill_between(
            steps, msub["y_lo_80"], msub["y_hi_80"], color=c, alpha=0.22, label="80% PI"
        )
        ax.plot(steps, msub["y_pred"], color=c, linewidth=1.6, label="Median/Point")
        ax.plot(steps, msub["y_true"], color="black", linewidth=1.8, linestyle="--", label="Actual")
        cov_orig = float(
            per_origin_df.loc[
                (per_origin_df["origin_id"] == target_origin) & (per_origin_df["model"] == model),
                "coverage_80",
            ].iloc[0]
        )
        ax.set_title(f"{model} (cov={cov_orig * 100:.1f}%)")
        ax.set_xlabel("Horizon Step (h)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)
    for ax in flat_axes[len(models) :]:
        ax.set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel("Consumption (MW)")
    fig.suptitle(f"RTE France H={horizon}h: 80% Prediction Intervals (Origin {target_origin})")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    configure_mlflow(mlruns_dir, experiment_name)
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
                        "cqr_qhat_mean_mw": float(row["cqr_qhat_mean_mw"]),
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
