"""Intentionally broken leaky pipelines for demonstrating look-ahead bias (DO NOT USE IN PROD)."""

from __future__ import annotations

import os
from pathlib import Path

import lightgbm as lgb
import matplotlib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.features import build_direct_horizon_matrix
from src.models import LightGBMDirectForecaster
from src.validation import compute_metrics, generate_walk_forward_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _build_leaky_feature_matrix(
    df: pd.DataFrame,
    horizon: int,
    origin_indices: np.ndarray,
    include_targets: bool = True,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """INTENTIONALLY BROKEN: injects future-peeking features into the direct matrix.

    Bugs demonstrated:
      1. `leaky_centered_roll_25`: centered rolling mean over [i-12, i+12] peeking 12h ahead.
      2. `leaky_target_lead_1`: value at target_idx + 1 (classic off-by-one shift(-1) bug).
    """
    x_clean, y_target, origin_rep = build_direct_horizon_matrix(
        df, horizon=horizon, origin_indices=origin_indices, include_targets=include_targets
    )
    y_vals = df["y"].to_numpy(dtype=np.float64)
    y_series = pd.Series(y_vals)

    # Bug 1: centered rolling mean at origin peeks 12 hours into the future
    centered = y_series.rolling(window=25, center=True, min_periods=1).mean().to_numpy()
    leaky_centered = centered[origin_rep]

    # Bug 2: off-by-one future peek (t_target + 1)
    h_rep = x_clean["horizon_h"].to_numpy(dtype=np.int64)
    target_idx = origin_rep + h_rep
    lead1_idx = np.clip(target_idx + 1, 0, len(y_vals) - 1)
    leaky_lead1 = y_vals[lead1_idx]

    x_leaky = x_clean.copy()
    x_leaky["leaky_centered_roll_25"] = leaky_centered
    x_leaky["leaky_target_lead_1"] = leaky_lead1
    return x_leaky, y_target


def run_leakage_demo(
    df: pd.DataFrame,
    results_dir: Path,
    mlruns_dir: Path,
    n_origins: int = 12,
    horizon: int = 24,
    step: int = 336,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare clean walk-forward LightGBM against two intentionally broken leaky variants."""
    results_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_walk_forward_splits(
        df, n_origins=n_origins, horizon=168, step=step, min_train_size=24 * 365
    )

    # 1. Clean baseline (load saved results if exact match, else compute)
    clean_csv = results_dir / "rte_h24_per_origin.csv"
    if clean_csv.exists():
        saved = pd.read_csv(clean_csv)
        clean_rows = saved[saved["model"] == "lightgbm_direct"].sort_values("origin_id")
    else:
        clean_rows_list = []
        for sp in splits:
            tr_df = df.iloc[: sp.train_end_idx].reset_index(drop=True)
            te_df = df.iloc[sp.test_start_idx : sp.test_start_idx + horizon].reset_index(drop=True)
            out = LightGBMDirectForecaster(horizon=horizon, seed=seed).fit_and_predict(tr_df)
            m = compute_metrics(te_df["y"].to_numpy(), out.y_pred, tr_df["y"].to_numpy(), m=24)
            clean_rows_list.append({"origin_id": sp.origin_id, **m})
        clean_rows = pd.DataFrame(clean_rows_list)

    # 2. Leaky Variant A: Global full-series scaler + future-peeking features (same 12 origins)
    all_origins = np.arange(168, len(df) - horizon - 1, 6, dtype=np.int64)
    x_all_leaky, _ = _build_leaky_feature_matrix(df, horizon=horizon, origin_indices=all_origins)
    global_scaler = StandardScaler().fit(x_all_leaky.to_numpy(dtype=np.float64))

    leaky_feat_rows: list[dict[str, float]] = []
    for sp in splits:
        train_origins = np.arange(168, sp.train_end_idx - horizon, 6, dtype=np.int64)
        x_tr, y_tr = _build_leaky_feature_matrix(df, horizon=horizon, origin_indices=train_origins)
        x_te, y_te = _build_leaky_feature_matrix(
            df, horizon=horizon, origin_indices=np.array([sp.train_end_idx - 1], dtype=np.int64)
        )
        reg = lgb.LGBMRegressor(
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            n_estimators=250,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        reg.fit(global_scaler.transform(x_tr.to_numpy(dtype=np.float64)), y_tr)
        preds = reg.predict(global_scaler.transform(x_te.to_numpy(dtype=np.float64)))
        y_train_vals = df["y"].iloc[: sp.train_end_idx].to_numpy(dtype=np.float64)
        m = compute_metrics(y_te, preds, y_train_vals, m=24)
        leaky_feat_rows.append({"origin_id": sp.origin_id, **m})
    leaky_feat_df = pd.DataFrame(leaky_feat_rows)

    # 3. Leaky Variant B: Random K-Fold CV + Global Scaler (with clean features, no time split!)
    eval_origin_indices = np.array([sp.train_end_idx - 1 for sp in splits], dtype=np.int64)
    base_origins = np.arange(168, len(df) - horizon - 1, 6, dtype=np.int64)
    pool_origins = np.unique(np.concatenate([base_origins, eval_origin_indices]))
    x_pool, y_pool, orig_rep = build_direct_horizon_matrix(
        df, horizon=horizon, origin_indices=pool_origins, include_targets=True
    )
    kfold_scaler = StandardScaler().fit(x_pool.to_numpy(dtype=np.float64))
    x_pool_scaled = kfold_scaler.transform(x_pool.to_numpy(dtype=np.float64))

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof_preds = np.zeros(len(y_pool), dtype=np.float64)
    for tr_idx, va_idx in kf.split(x_pool_scaled):
        reg = lgb.LGBMRegressor(
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            n_estimators=250,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        reg.fit(x_pool_scaled[tr_idx], y_pool[tr_idx])
        oof_preds[va_idx] = reg.predict(x_pool_scaled[va_idx])

    leaky_kfold_rows: list[dict[str, float]] = []
    for sp in splits:
        mask = orig_rep == (sp.train_end_idx - 1)
        y_train_vals = df["y"].iloc[: sp.train_end_idx].to_numpy(dtype=np.float64)
        m = compute_metrics(y_pool[mask], oof_preds[mask], y_train_vals, m=24)
        leaky_kfold_rows.append({"origin_id": sp.origin_id, **m})
    leaky_kfold_df = pd.DataFrame(leaky_kfold_rows)

    clean_mase = float(clean_rows["mase"].mean())
    clean_rmse = float(clean_rows["rmse"].mean())

    summary_rows = []
    for label, sub in [
        ("clean_walk_forward_lgbm", clean_rows),
        ("leaky_kfold_global_scaler (BROKEN)", leaky_kfold_df),
        ("leaky_future_features_global_scaler (BROKEN)", leaky_feat_df),
    ]:
        mase_mean = float(sub["mase"].mean())
        rmse_mean = float(sub["rmse"].mean())
        smape_mean = float(sub["smape"].mean())
        summary_rows.append(
            {
                "variant": label,
                "mase_mean": mase_mean,
                "mase_median": float(sub["mase"].median()),
                "rmse_mean": rmse_mean,
                "smape_mean": smape_mean,
                "apparent_mase_reduction_vs_clean_pct": 100.0
                * (clean_mase - mase_mean)
                / clean_mase,
                "apparent_rmse_reduction_vs_clean_pct": 100.0
                * (clean_rmse - rmse_mean)
                / clean_rmse,
            }
        )

    comp_df = pd.DataFrame(summary_rows)
    comp_csv = results_dir / "leakage_demo_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    labels = ["Clean\nWalk-Forward", "Leaky K-Fold\n(BROKEN)", "Leaky Future\nFeatures (BROKEN)"]
    colors = ["#2b5c8f", "#d95f02", "#b2182b"]

    axes[0].bar(labels, comp_df["mase_mean"], color=colors, width=0.55)
    axes[0].set_ylabel("Mean MASE (lower = better)")
    axes[0].set_title("Apparent MASE Drop from Leakage")
    for idx, val in enumerate(comp_df["mase_mean"]):
        axes[0].text(idx, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(labels, comp_df["rmse_mean"], color=colors, width=0.55)
    axes[1].set_ylabel("Mean RMSE (MW)")
    axes[1].set_title("Apparent RMSE Drop from Leakage")
    for idx, val in enumerate(comp_df["rmse_mean"]):
        axes[1].text(idx, val + 20, f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("INTENTIONALLY BROKEN: Leakage Demo vs Clean LightGBM (RTE France H=24h)", y=1.02)
    fig.tight_layout()
    plot_path = results_dir / "leakage_demo_comparison.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Log to MLflow with explicit tag so it cannot be confused with clean runs
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    mlflow.set_experiment("leakage-demo-broken-controls")
    with mlflow.start_run(run_name="leakage_demo_comparison"):
        mlflow.set_tag("intentionally_broken", "true")
        for _, row in comp_df.iterrows():
            key = str(row["variant"]).split(" ")[0]
            mlflow.log_metric(f"{key}_mase_mean", float(row["mase_mean"]))
            mlflow.log_metric(
                f"{key}_apparent_mase_reduction_pct",
                float(row["apparent_mase_reduction_vs_clean_pct"]),
            )
        mlflow.log_artifact(str(comp_csv))
        mlflow.log_artifact(str(plot_path))

    return comp_df
