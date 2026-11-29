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
    predict_mstl,
    predict_naive,
    predict_seasonal_naive,
)
from tests.conftest import make_synthetic_hourly


def test_baselines_exact_values() -> None:
    """Naive and seasonal naive baselines return expected lagged values."""
    y = np.arange(10, 200, dtype=float)
    assert np.all(predict_naive(y, horizon=5).y_pred == 199.0)
    s24 = predict_seasonal_naive(y, horizon=26, season_length=24).y_pred
    assert np.array_equal(s24[:24], y[-24:])
    assert np.array_equal(s24[24:], y[-24:-22])


def test_direct_horizon_features_shape_and_targets() -> None:
    """Direct feature builder generates H rows per origin and valid target anchors."""
    df = make_synthetic_hourly(500)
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
    df_a = make_synthetic_hourly(250)
    df_b = df_a.copy()
    df_b.loc[200:, "y"] = 999999.0
    feat_a = build_causal_timestamp_features(df_a)
    feat_b = build_causal_timestamp_features(df_b)
    pd.testing.assert_frame_equal(feat_a.iloc[:201], feat_b.iloc[:201])


def test_lightgbm_direct_forecaster_runs_and_fits_train_scaler() -> None:
    """LightGBM direct forecaster produces finite predictions and records train max ds."""
    df = make_synthetic_hourly(900)
    model = LightGBMDirectForecaster(horizon=24, seed=42, origin_stride=12, inner_val_hours=72)
    out = model.fit_and_predict(df)
    assert out.y_pred.shape == (24,)
    assert np.isfinite(out.y_pred).all()
    assert model.scaler_ is not None
    assert model.scaler_fit_max_ds_ == df["ds"].iloc[-1]


def test_auto_arima_runs_on_short_hourly_series() -> None:
    """AutoARIMA fits and returns finite 24-step forecasts."""
    df = make_synthetic_hourly(300)
    out = predict_auto_arima(df, horizon=24, season_length=24)
    assert out.y_pred.shape == (24,)
    assert np.isfinite(out.y_pred).all()


def test_mstl_multi_seasonal_runs_and_returns_intervals() -> None:
    """MSTL fits dual 24h+168h seasonal periods and outputs finite 80% intervals."""
    df = make_synthetic_hourly(450)
    out = predict_mstl(df, horizon=24, season_lengths=(24, 168), include_80_intervals=True)
    assert out.y_pred.shape == (24,)
    assert out.metadata["season_lengths"] == [24, 168]
    assert out.y_lo_80 is not None and out.y_hi_80 is not None
    assert np.isfinite(out.y_pred).all()
    assert np.all(out.y_lo_80 <= out.y_pred) and np.all(out.y_pred <= out.y_hi_80)


def test_lightgbm_cqr_returns_calibrated_non_crossing_intervals() -> None:
    """Split-CQR LightGBM produces non-crossing intervals and finite nonconformity quantile."""
    df = make_synthetic_hourly(650, noise_std=150.0)
    model = LightGBMDirectForecaster(horizon=24, seed=42, origin_stride=12, inner_val_hours=48)
    out = model.fit_and_predict_quantiles_cqr(df, cal_windows=4)
    assert out.model_name == "lightgbm_cqr"
    assert out.y_lo_80 is not None and out.y_hi_80 is not None
    assert np.isfinite(out.metadata["cqr_qhat"])
    assert np.all(out.y_lo_80 <= out.y_pred) and np.all(out.y_pred <= out.y_hi_80)


@pytest.mark.chronos
def test_chronos_bolt_batched_zero_shot_and_audit() -> None:
    """Chronos-Bolt runs batched CPU inference and exposes contamination audit metadata."""
    assert "M4" in str(CHRONOS_CONTAMINATION_AUDIT["m4_hourly_status"])
    df = make_synthetic_hourly(600)
    forecaster = ChronosBoltZeroShotForecaster(context_length=512, batch_size=2)
    outputs = forecaster.predict_batch([df["y"].to_numpy(), df["y"].to_numpy() * 1.1], horizon=24)
    assert len(outputs) == 2
    for out in outputs:
        assert out.y_pred.shape == (24,)
        assert np.isfinite(out.y_pred).all()
        assert out.metadata["context_length_used"] == 512
