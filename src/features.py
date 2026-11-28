"""Strictly causal feature engineering for tabular multi-horizon forecasting."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

DEFAULT_LAG_HOURS = (0, 1, 2, 3, 23, 24, 48, 168)
DEFAULT_ROLL_WINDOWS = (24, 168)


def _french_holiday_dates(years: list[int]) -> set[object]:
    """Return deterministic set of French public holiday dates for given years."""
    fr_holidays = holidays.country_holidays("FR", years=sorted(set(years)))
    return set(fr_holidays.keys())


def build_causal_timestamp_features(
    df: pd.DataFrame,
    ds_col: str = "ds",
    y_col: str = "y",
) -> pd.DataFrame:
    """Build single-step causal features at each row t using strictly observations <= t-1.

    Used for timestamp-causality verification and causal inspection: every feature
    at row `t` uses `y.shift(1)` or higher lag, so perturbing `y` at >= t leaves row t
    unchanged.
    """
    out = pd.DataFrame(index=df.index)
    out[ds_col] = df[ds_col]
    y = df[y_col].astype(np.float64)

    for lag in (1, 2, 3, 24, 48, 168):
        out[f"lag_{lag}"] = y.shift(lag)

    past = y.shift(1)
    for w in DEFAULT_ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = past.rolling(window=w, min_periods=w).mean()
        out[f"roll_std_{w}"] = past.rolling(window=w, min_periods=w).std(ddof=0)

    if pd.api.types.is_datetime64_any_dtype(df[ds_col]):
        ts_paris = pd.to_datetime(df[ds_col], utc=True).dt.tz_convert("Europe/Paris")
        hol_dates = _french_holiday_dates(ts_paris.dt.year.unique().tolist())
        out["hour_paris"] = ts_paris.dt.hour.astype(np.int16)
        out["dayofweek_paris"] = ts_paris.dt.day_of_week.astype(np.int16)
        out["is_weekend"] = (out["dayofweek_paris"] >= 5).astype(np.int8)
        out["is_holiday_fr"] = ts_paris.dt.date.isin(hol_dates).astype(np.int8)
    else:
        ds_int = df[ds_col].astype(np.int64)
        out["hour_mod_24"] = (ds_int % 24).astype(np.int16)
        out["hour_mod_168"] = (ds_int % 168).astype(np.int16)

    return out


def compute_origin_state_features(
    y_history: np.ndarray,
    ds_history: pd.Series,
    origin_indices: np.ndarray,
) -> pd.DataFrame:
    """Compute state features at each origin index `i` using strictly `y_history[:i+1]`.

    At origin index `i` (representing timestamp `ds_history.iloc[i]`), all lags and
    rolling statistics read only indices `<= i`, guaranteeing zero look-ahead beyond
    the forecast origin.
    """
    y_series = pd.Series(np.asarray(y_history, dtype=np.float64))
    cols: dict[str, np.ndarray] = {}

    for lag in DEFAULT_LAG_HOURS:
        shifted = y_series.shift(lag).to_numpy(dtype=np.float64)
        cols[f"origin_lag_{lag}"] = shifted[origin_indices]

    for w in DEFAULT_ROLL_WINDOWS:
        rmean = y_series.rolling(window=w, min_periods=w).mean().to_numpy(dtype=np.float64)
        rstd = y_series.rolling(window=w, min_periods=w).std(ddof=0).to_numpy(dtype=np.float64)
        cols[f"origin_roll_mean_{w}"] = rmean[origin_indices]
        cols[f"origin_roll_std_{w}"] = rstd[origin_indices]

    # Origin-to-origin differences strictly from past observations
    cols["origin_diff_1"] = cols["origin_lag_0"] - cols["origin_lag_1"]
    cols["origin_diff_24"] = cols["origin_lag_0"] - cols["origin_lag_24"]
    cols["origin_idx"] = origin_indices.astype(np.int64)
    cols["origin_ds"] = ds_history.iloc[origin_indices].to_numpy()

    return pd.DataFrame(cols)


def build_direct_horizon_matrix(
    df: pd.DataFrame,
    horizon: int,
    origin_indices: np.ndarray,
    include_targets: bool = True,
    ds_col: str = "ds",
    y_col: str = "y",
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray]:
    """Build pooled direct multi-horizon feature matrix for given origin indices.

    For each origin index `i` (last observed point before forecast) and step
    `h in 1..horizon` (predicting `i + h`), all target-dependent features use
    strictly indices `<= i`:
      - origin lags & rolling stats at `i`
      - `target_lag_24 = y[i + h - 24]` when `h <= 24` else NaN (guaranteed <= i)
      - `target_lag_168 = y[i + h - 168]` when `h <= 168` else NaN (guaranteed <= i)
      - deterministic calendar features of target timestamp `t_i + h`
    """
    y_vals = df[y_col].to_numpy(dtype=np.float64)
    ds_series = df[ds_col].reset_index(drop=True)
    origin_indices = np.asarray(origin_indices, dtype=np.int64)

    state_df = compute_origin_state_features(y_vals, ds_series, origin_indices)
    n_origins = len(origin_indices)
    hs = np.arange(1, horizon + 1, dtype=np.int64)

    # Repeat origin states across horizons 1..H
    repeated_state = state_df.loc[np.repeat(np.arange(n_origins), horizon)].reset_index(drop=True)
    origin_rep = np.repeat(origin_indices, horizon)
    h_rep = np.tile(hs, n_origins)
    target_idx = origin_rep + h_rep

    # Causal target-aligned seasonal anchors: guaranteed `src_idx <= origin_rep`
    lag24_src = target_idx - 24
    lag24_valid = (h_rep <= 24) & (lag24_src >= 0)
    target_lag_24 = np.where(lag24_valid, y_vals[np.clip(lag24_src, 0, len(y_vals) - 1)], np.nan)

    lag168_src = target_idx - 168
    lag168_valid = (h_rep <= 168) & (lag168_src >= 0)
    target_lag_168 = np.where(
        lag168_valid, y_vals[np.clip(lag168_src, 0, len(y_vals) - 1)], np.nan
    )

    repeated_state["horizon_h"] = h_rep.astype(np.int16)
    repeated_state["target_lag_24"] = target_lag_24
    repeated_state["target_lag_168"] = target_lag_168

    # Deterministic calendar features for target timestamp `ds(origin) + h hours`
    if pd.api.types.is_datetime64_any_dtype(ds_series):
        origin_ts_utc = pd.to_datetime(repeated_state["origin_ds"], utc=True)
        target_ts_utc = origin_ts_utc + pd.to_timedelta(h_rep, unit="h")
        target_paris = target_ts_utc.dt.tz_convert("Europe/Paris")
        hol_dates = _french_holiday_dates(target_paris.dt.year.unique().tolist())

        repeated_state["hour_paris"] = target_paris.dt.hour.to_numpy(dtype=np.int16)
        repeated_state["dayofweek_paris"] = target_paris.dt.day_of_week.to_numpy(dtype=np.int16)
        repeated_state["month_paris"] = target_paris.dt.month.to_numpy(dtype=np.int16)
        repeated_state["is_weekend"] = (repeated_state["dayofweek_paris"] >= 5).astype(np.int8)
        repeated_state["is_holiday_fr"] = target_paris.dt.date.isin(hol_dates).astype(np.int8)
        repeated_state["target_ds"] = target_ts_utc.to_numpy()
    else:
        origin_int = repeated_state["origin_ds"].to_numpy(dtype=np.int64)
        target_int = origin_int + h_rep
        repeated_state["hour_mod_24"] = (target_int % 24).astype(np.int16)
        repeated_state["hour_mod_168"] = (target_int % 168).astype(np.int16)
        repeated_state["target_ds"] = target_int

    feature_cols = [
        c for c in repeated_state.columns if c not in {"origin_idx", "origin_ds", "target_ds"}
    ]
    x_df = repeated_state[feature_cols]

    y_target: np.ndarray | None = None
    if include_targets:
        if np.any(target_idx >= len(y_vals)):
            raise ValueError("Target indices exceed available dataframe length.")
        y_target = y_vals[target_idx]

    return x_df, y_target, origin_rep
