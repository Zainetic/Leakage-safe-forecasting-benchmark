"""Walk-forward validation splits, forecasting metrics, and Diebold-Mariano-HLN tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class WalkForwardSplit:
    """A single chronological expanding-window split."""

    origin_id: int
    origin_index: int
    train_start_idx: int
    train_end_idx: int
    test_start_idx: int
    test_end_idx: int
    origin_ds: object
    train_max_ds: object
    test_min_ds: object
    test_max_ds: object


def generate_walk_forward_splits(
    df: pd.DataFrame,
    n_origins: int = 12,
    horizon: int = 24,
    step: int = 336,
    min_train_size: int = 24 * 365,
    ds_col: str = "ds",
) -> list[WalkForwardSplit]:
    """Generate expanding-window walk-forward splits ending at the end of the series.

    Origins are placed backwards from `len(df) - horizon` in increments of `step`,
    ensuring non-overlapping test windows whenever `step >= horizon`.
    """
    if n_origins < 1:
        raise ValueError("n_origins must be >= 1.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if step < 1:
        raise ValueError("step must be >= 1.")

    n_total = len(df)
    last_origin = n_total - horizon
    first_origin = last_origin - (n_origins - 1) * step
    if first_origin < min_train_size:
        raise ValueError(
            f"Insufficient history: first_origin={first_origin} < min_train_size={min_train_size}."
        )

    splits: list[WalkForwardSplit] = []
    for k in range(n_origins):
        origin_idx = first_origin + k * step
        train_slice = df.iloc[:origin_idx]
        test_slice = df.iloc[origin_idx : origin_idx + horizon]
        train_max_ds = train_slice[ds_col].iloc[-1]
        test_min_ds = test_slice[ds_col].iloc[0]
        if not (train_max_ds < test_min_ds):
            raise AssertionError(
                f"Chronological violation at origin {k}: {train_max_ds} >= {test_min_ds}"
            )
        splits.append(
            WalkForwardSplit(
                origin_id=k,
                origin_index=origin_idx,
                train_start_idx=0,
                train_end_idx=origin_idx,
                test_start_idx=origin_idx,
                test_end_idx=origin_idx + horizon,
                origin_ds=train_max_ds,
                train_max_ds=train_max_ds,
                test_min_ds=test_min_ds,
                test_max_ds=test_slice[ds_col].iloc[-1],
            )
        )
    return splits


def seasonal_naive_insample_mae(y_train: np.ndarray, m: int = 24) -> float:
    """Compute in-sample seasonal naive MAE strictly on training observations."""
    y = np.asarray(y_train, dtype=np.float64)
    if len(y) <= m:
        raise ValueError(f"Training length {len(y)} must exceed seasonal period m={m}.")
    scale = float(np.mean(np.abs(y[m:] - y[:-m])))
    if scale <= 0.0:
        raise ValueError("In-sample seasonal naive denominator is non-positive.")
    return scale


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    m: int = 24,
) -> dict[str, float]:
    """Compute MASE (train-only seasonal naive scale), MAE, RMSE, and sMAPE (%)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    if np.isnan(yt).any() or np.isnan(yp).any():
        raise ValueError("NaN values found in evaluation arrays.")

    errors = yt - yp
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    scale = seasonal_naive_insample_mae(y_train, m=m)
    mase = mae / scale

    denom = np.abs(yt) + np.abs(yp)
    smape_terms = np.where(denom == 0.0, 0.0, 200.0 * np.abs(errors) / denom)
    smape = float(np.mean(smape_terms))

    return {
        "mase": mase,
        "mae": mae,
        "rmse": rmse,
        "smape": smape,
        "mase_scale": scale,
    }


def pinball_loss(y_true: np.ndarray, y_pred_q: np.ndarray, alpha: float) -> float:
    """Compute mean pinball (quantile) loss for quantile level `alpha` in (0, 1)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    yt = np.asarray(y_true, dtype=np.float64)
    yq = np.asarray(y_pred_q, dtype=np.float64)
    diff = yt - yq
    loss = np.maximum(alpha * diff, (alpha - 1.0) * diff)
    return float(np.mean(loss))


def compute_interval_metrics(
    y_true: np.ndarray,
    y_lo_80: np.ndarray,
    y_hi_80: np.ndarray,
) -> dict[str, float]:
    """Compute empirical 80% coverage, interval width, and pinball losses (q=0.10, q=0.90)."""
    yt = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(y_lo_80, dtype=np.float64)
    hi = np.asarray(y_hi_80, dtype=np.float64)
    if not (yt.shape == lo.shape == hi.shape):
        raise ValueError("y_true, y_lo_80, and y_hi_80 must have identical shapes.")

    coverage = float(np.mean((yt >= lo) & (yt <= hi)))
    mean_width = float(np.mean(hi - lo))
    q10_loss = pinball_loss(yt, lo, alpha=0.10)
    q90_loss = pinball_loss(yt, hi, alpha=0.90)
    return {
        "coverage_80": coverage,
        "mean_width_80": mean_width,
        "pinball_q10": q10_loss,
        "pinball_q90": q90_loss,
        "pinball_mean_80": 0.5 * (q10_loss + q90_loss),
    }


def compute_cqr_nonconformity_qhat(
    cal_true: np.ndarray,
    cal_lo: np.ndarray,
    cal_hi: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Compute finite-sample Split CQR adjustment quantile from strictly past calibration errors."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    yt = np.asarray(cal_true, dtype=np.float64)
    lo = np.asarray(cal_lo, dtype=np.float64)
    hi = np.asarray(cal_hi, dtype=np.float64)
    if not (yt.shape == lo.shape == hi.shape) or len(yt) == 0:
        raise ValueError("Calibration arrays must be non-empty and have identical shapes.")

    scores = np.maximum(lo - yt, yt - hi)
    n_cal = len(scores)
    level = min(float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal), 1.0)
    return float(np.quantile(scores, level, method="higher"))


def apply_split_conformal_cqr(
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    q_hat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Adjust prediction intervals symmetrically by signed Split CQR margin `q_hat`."""
    lo = np.asarray(y_lo, dtype=np.float64)
    hi = np.asarray(y_hi, dtype=np.float64)
    cal_lo = lo - q_hat
    cal_hi = hi + q_hat
    mid = 0.5 * (cal_lo + cal_hi)
    # Guard against interval inversion when a strongly negative q_hat shrinks narrow bands
    cal_lo = np.minimum(cal_lo, mid)
    cal_hi = np.maximum(cal_hi, mid)
    return cal_lo, cal_hi


def holm_bonferroni_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Apply step-down Holm-Bonferroni multiple-testing correction to an array of p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    sorted_p = p[order]
    factors = np.arange(m, 0, -1, dtype=np.float64)
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * factors))
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def summarize_against_baseline(
    per_origin_df: pd.DataFrame,
    baseline_model: str = "seasonal_naive_24",
    metric: str = "mase",
) -> pd.DataFrame:
    """Aggregate per-origin metrics and relative % improvement vs baseline across origins."""
    base = per_origin_df[per_origin_df["model"] == baseline_model][["origin_id", metric]].rename(
        columns={metric: "_base_metric"}
    )
    if base.empty:
        raise ValueError(f"Baseline model '{baseline_model}' not found in per_origin_df.")

    merged = per_origin_df.merge(base, on="origin_id", how="inner")
    denom = merged["_base_metric"].to_numpy(dtype=np.float64)
    val = merged[metric].to_numpy(dtype=np.float64)
    merged["rel_improvement_pct"] = np.where(
        denom == 0.0,
        0.0,
        100.0 * (denom - val) / np.where(denom == 0.0, 1.0, denom),
    )

    rows: list[dict[str, object]] = []
    for model, grp in merged.groupby("model", sort=False):
        impr = grp["rel_improvement_pct"].to_numpy(dtype=np.float64)
        q25, q75 = np.percentile(impr, [25, 75])
        rows.append(
            {
                "model": model,
                "n_origins": int(len(grp)),
                "mase_mean": float(grp["mase"].mean()),
                "mase_median": float(grp["mase"].median()),
                "mase_std": float(grp["mase"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "rmse_mean": float(grp["rmse"].mean()),
                "rmse_median": float(grp["rmse"].median()),
                "smape_mean": float(grp["smape"].mean()),
                "smape_median": float(grp["smape"].median()),
                "impr_vs_snaive24_mean_pct": float(np.mean(impr)),
                "impr_vs_snaive24_median_pct": float(np.median(impr)),
                "impr_vs_snaive24_iqr_pct": float(q75 - q25),
                "impr_vs_snaive24_q25_pct": float(q25),
                "impr_vs_snaive24_q75_pct": float(q75),
                "impr_vs_snaive24_min_pct": float(np.min(impr)),
                "impr_vs_snaive24_max_pct": float(np.max(impr)),
            }
        )
    summary = pd.DataFrame(rows).sort_values("mase_mean").reset_index(drop=True)
    return summary


def diebold_mariano_hln(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    horizon: int = 1,
    alpha: float = 0.05,
) -> dict[str, float | bool | int]:
    """Two-sided Diebold-Mariano test with Harvey-Leybourne-Newbold (1997) correction.

    Tests H0: E[loss_a - loss_b] == 0. Negative `dm_hln_stat` favors `loss_a`
    (lower loss than `loss_b`). Uses Bartlett weights if the raw rectangular
    long-run variance estimate is non-positive.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("loss_a and loss_b must be 1D arrays of equal length.")
    t_len = len(a)
    if t_len < 3:
        raise ValueError("Need at least 3 observations for Diebold-Mariano test.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if horizon >= t_len:
        raise ValueError(f"horizon ({horizon}) must be strictly less than n_obs ({t_len}).")

    d = a - b
    mean_d = float(np.mean(d))
    if np.allclose(d, 0.0):
        return {
            "n_obs": t_len,
            "horizon": horizon,
            "mean_loss_diff": 0.0,
            "dm_stat": 0.0,
            "dm_hln_stat": 0.0,
            "p_value": 1.0,
            "significant_0_05": False,
        }

    centered = d - mean_d
    gamma0 = float(np.dot(centered, centered) / t_len)
    lrv = gamma0
    max_lag = min(horizon - 1, t_len - 1)
    for lag in range(1, max_lag + 1):
        gamma_k = float(np.dot(centered[lag:], centered[:-lag]) / t_len)
        lrv += 2.0 * gamma_k

    if lrv <= 0.0 and max_lag > 0:
        lrv = gamma0
        for lag in range(1, max_lag + 1):
            weight = 1.0 - lag / (max_lag + 1.0)
            gamma_k = float(np.dot(centered[lag:], centered[:-lag]) / t_len)
            lrv += 2.0 * weight * gamma_k

    if lrv <= 0.0:
        if np.isclose(mean_d, 0.0):
            return {
                "n_obs": t_len,
                "horizon": horizon,
                "mean_loss_diff": 0.0,
                "dm_stat": 0.0,
                "dm_hln_stat": 0.0,
                "p_value": 1.0,
                "significant_0_05": False,
            }
        signed_inf = float(np.sign(mean_d) * np.inf)
        return {
            "n_obs": t_len,
            "horizon": horizon,
            "mean_loss_diff": mean_d,
            "dm_stat": signed_inf,
            "dm_hln_stat": signed_inf,
            "p_value": 0.0,
            "significant_0_05": True,
        }

    var_mean = lrv / t_len
    dm_stat = mean_d / float(np.sqrt(var_mean))
    hln_factor_sq = (t_len + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / t_len) / t_len
    hln_factor = float(np.sqrt(max(hln_factor_sq, 1e-12)))
    dm_hln_stat = dm_stat * hln_factor
    p_value = float(2.0 * stats.t.sf(np.abs(dm_hln_stat), df=t_len - 1))

    return {
        "n_obs": t_len,
        "horizon": horizon,
        "mean_loss_diff": mean_d,
        "dm_stat": float(dm_stat),
        "dm_hln_stat": float(dm_hln_stat),
        "p_value": p_value,
        "significant_0_05": bool(p_value < alpha),
    }
