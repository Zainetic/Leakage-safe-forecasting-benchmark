"""Unit tests for baselines, causal features, LightGBM, AutoARIMA, and Chronos-Bolt."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_causal_timestamp_features, build_direct_horizon_matrix
from src.models import (
    CHRONOS_CONTAMINATION_AUDIT,
    ChronosBoltZeroShotForecaster,
    LightGBMDirectForecaster,
    predict_auto_arima,
    predict_naive,
    predict_seasonal_naive,
)


def _make_synthetic_hourly(n: int = 800) -> pd.DataFrame:
    ds = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    t = np.arange(n, dtype=np.float64)
    y = 50000.0 + 6000.0 * np.sin(2.0 * np.pi * t / 24.0) + 1500.0 * np.cos(2.0 * np.pi * t / 168.0)
    return pd.DataFrame({"unique_id": "FR_load", "ds": ds, "y": y})


def test_baselines_exact_values() -> None:
    """Naive and seasonal naive baselines return expected lagged values."""
    y = np.arange(10, 200, dtype=float)
    assert np.all(predict_naive(y, horizon=5).y_pred == 199.0)
    s24 = predict_seasonal_naive(y, horizon=26, season_length=24).y_pred
    assert np.array_equal(s24[:24], y[-24:])
    assert np.array_equal(s24[24:], y[-24:-22])


def test_direct_horizon_features_shape_and_targets() -> None:
    """Direct feature builder generates H rows per origin and valid target anchors."""
    df = _make_synthetic_hourly(500)
    origins = np.array([200, 250])
    x_df, y_target, origin_rep = build_direct_horizon_matrix(
        df, horizon=24, origin_indices=origins, include_targets=True
    )
    assert len(x_df) == 48
    assert y_target is not None and len(y_target) == 48
    assert np.array_equal(origin_rep[:24], np.full(24, 200))
    assert x_df["horizon_h"].iloc[0] == 1
    assert x_df["horizon_h"].iloc[23] == 24
    # target_lag_24 for origin 200, h=1 must equal y[200 + 1 - 24] = y[177]
    assert x_df["target_lag_24"].iloc[0] == pytest.approx(df["y"].iloc[177])


def test_causal_timestamp_features_invariance() -> None:
    """Changing row >= t must never change causal features at row <= t."""
    df_a = _make_synthetic_hourly(250)
    df_b = df_a.copy()
    df_b.loc[200:, "y"] = 999999.0
    feat_a = build_causal_timestamp_features(df_a)
    feat_b = build_causal_timestamp_features(df_b)
    pd.testing.assert_frame_equal(feat_a.iloc[:201], feat_b.iloc[:201])


def test_lightgbm_direct_forecaster_runs_and_fits_train_scaler() -> None:
    """LightGBM direct forecaster produces finite predictions and records train max ds."""
    df = _make_synthetic_hourly(900)
    model = LightGBMDirectForecaster(horizon=24, seed=42, origin_stride=12, inner_val_hours=72)
    out = model.fit_and_predict(df)
    assert out.y_pred.shape == (24,)
    assert np.isfinite(out.y_pred).all()
    assert model.scaler_ is not None
    assert model.scaler_fit_max_ds_ == df["ds"].iloc[-1]


def test_auto_arima_runs_on_short_hourly_series() -> None:
    """AutoARIMA fits and returns finite 24-step forecasts."""
    df = _make_synthetic_hourly(300)
    out = predict_auto_arima(df, horizon=24, season_length=24)
    assert out.y_pred.shape == (24,)
    assert np.isfinite(out.y_pred).all()


def test_chronos_bolt_batched_zero_shot_and_audit() -> None:
    """Chronos-Bolt runs batched CPU inference and exposes contamination audit metadata."""
    assert "M4" in str(CHRONOS_CONTAMINATION_AUDIT["m4_hourly_status"])
    df = _make_synthetic_hourly(600)
    forecaster = ChronosBoltZeroShotForecaster(context_length=512, batch_size=2)
    outputs = forecaster.predict_batch([df["y"].to_numpy(), df["y"].to_numpy() * 1.1], horizon=24)
    assert len(outputs) == 2
    for out in outputs:
        assert out.y_pred.shape == (24,)
        assert np.isfinite(out.y_pred).all()
        assert out.metadata["context_length_used"] == 512
