"""Post-hoc forecast error slicing across calendar regimes and horizon steps."""

from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd


def compute_error_by_calendar_regime(forecasts_csv: Path, out_csv: Path) -> pd.DataFrame:
    """Slice forecast MAE/RMSE/sMAPE by France public holiday, weekend, and weekday."""
    df = pd.read_csv(forecasts_csv)
    target_paris = pd.to_datetime(df["target_ds"], utc=True).dt.tz_convert("Europe/Paris")
    fr_hol = holidays.country_holidays("FR", years=sorted(target_paris.dt.year.unique().tolist()))
    hol_dates = set(fr_hol.keys())
    is_hol = target_paris.dt.date.isin(hol_dates)
    is_wknd = target_paris.dt.day_of_week >= 5

    df["regime"] = np.where(is_hol, "Holiday (FR)", np.where(is_wknd, "Weekend", "Weekday"))
    df["abs_err"] = np.abs(df["y_true"] - df["y_pred"])
    df["sq_err"] = (df["y_true"] - df["y_pred"]) ** 2
    denom = np.abs(df["y_true"]) + np.abs(df["y_pred"])
    df["smape_term"] = np.where(denom == 0.0, 0.0, 200.0 * df["abs_err"] / denom)

    grouped = df.groupby(["model", "regime"], as_index=False).agg(
        n_hours=("abs_err", "count"),
        mae_mw=("abs_err", "mean"),
        mse=("sq_err", "mean"),
        smape_pct=("smape_term", "mean"),
    )
    grouped["rmse_mw"] = np.sqrt(grouped["mse"])
    grouped = grouped.drop(columns=["mse"]).sort_values(["regime", "mae_mw"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(out_csv, index=False)
    return grouped


def compute_error_by_horizon(
    forecasts_csv: Path,
    out_csv: Path,
    bucket_hours: int = 1,
) -> pd.DataFrame:
    """Compute MAE and RMSE per model across forecast lead steps (or daily buckets)."""
    df = pd.read_csv(forecasts_csv)
    df["bucket"] = (df["step"].astype(int) - 1) // bucket_hours + 1
    df["abs_err"] = np.abs(df["y_true"] - df["y_pred"])
    df["sq_err"] = (df["y_true"] - df["y_pred"]) ** 2

    grouped = df.groupby(["model", "bucket"], as_index=False).agg(
        n_obs=("abs_err", "count"),
        mae_mw=("abs_err", "mean"),
        mse=("sq_err", "mean"),
    )
    grouped["rmse_mw"] = np.sqrt(grouped["mse"])
    grouped = grouped.drop(columns=["mse"]).sort_values(["model", "bucket"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(out_csv, index=False)
    return grouped


def run_all_diagnostics(results_dir: Path) -> dict[str, pd.DataFrame]:
    """Generate calendar-regime and horizon-decay diagnostics from saved benchmark forecasts."""
    outputs: dict[str, pd.DataFrame] = {}
    h24_fc = results_dir / "rte_h24_forecasts.csv"
    if h24_fc.exists():
        outputs["h24_regime"] = compute_error_by_calendar_regime(
            h24_fc, results_dir / "rte_h24_error_by_regime.csv"
        )
        outputs["h24_horizon"] = compute_error_by_horizon(
            h24_fc, results_dir / "rte_h24_error_by_horizon.csv", bucket_hours=1
        )
    h168_fc = results_dir / "rte_h168_forecasts.csv"
    if h168_fc.exists():
        outputs["h168_regime"] = compute_error_by_calendar_regime(
            h168_fc, results_dir / "rte_h168_error_by_regime.csv"
        )
        outputs["h168_day"] = compute_error_by_horizon(
            h168_fc, results_dir / "rte_h168_error_by_day.csv", bucket_hours=24
        )
    return outputs
