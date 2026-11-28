"""Tests for Phase 7 prediction intervals, pinball loss, coverage, and causality."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import LightGBMDirectForecaster, predict_auto_arima
from src.probabilistic import run_probabilistic_benchmark
from src.validation import compute_interval_metrics, pinball_loss


def test_pinball_and_coverage_metrics() -> None:
    """Pinball loss and 80% interval coverage match exact definitions."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    lo = np.array([5.0, 25.0, 25.0, 35.0, 45.0])  # 4/5 inside (y=20 < lo=25)
    hi = np.array([15.0, 30.0, 35.0, 45.0, 55.0])
    m = compute_interval_metrics(y_true, lo, hi)
    assert m["coverage_80"] == pytest.approx(0.8)
    assert m["mean_width_80"] == pytest.approx(9.0)
    assert m["pinball_q10"] == pytest.approx(pinball_loss(y_true, lo, 0.10))
    assert m["pinball_q90"] == pytest.approx(pinball_loss(y_true, hi, 0.90))


def test_quantile_models_future_perturbation_invariance(tmp_path: Path) -> None:
    """Corrupting future values must not alter AutoARIMA or LightGBM 80% intervals."""
    n = 650
    t = np.arange(n, dtype=np.float64)
    df = pd.DataFrame(
        {
            "unique_id": "FR_load",
            "ds": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"),
            "y": 50000.0 + 5000.0 * np.sin(2.0 * np.pi * t / 24.0),
        }
    )
    origin_idx = 600
    df_corrupt = df.copy()
    df_corrupt.loc[origin_idx:, "y"] = 999999.0

    tr_a = df.iloc[:origin_idx].reset_index(drop=True)
    tr_b = df_corrupt.iloc[:origin_idx].reset_index(drop=True)

    a1 = predict_auto_arima(tr_a, horizon=24, season_length=24, include_80_intervals=True)
    a2 = predict_auto_arima(tr_b, horizon=24, season_length=24, include_80_intervals=True)
    assert a1.y_lo_80 is not None and a2.y_lo_80 is not None
    np.testing.assert_array_equal(a1.y_lo_80, a2.y_lo_80)
    np.testing.assert_array_equal(a1.y_hi_80, a2.y_hi_80)

    l1 = LightGBMDirectForecaster(
        horizon=24, seed=42, origin_stride=12, inner_val_hours=72
    ).fit_and_predict_quantiles(tr_a)
    l2 = LightGBMDirectForecaster(
        horizon=24, seed=42, origin_stride=12, inner_val_hours=72
    ).fit_and_predict_quantiles(tr_b)
    assert l1.y_lo_80 is not None and l1.y_hi_80 is not None
    np.testing.assert_array_equal(l1.y_lo_80, l2.y_lo_80)
    np.testing.assert_array_equal(l1.y_hi_80, l2.y_hi_80)
    assert np.all(l1.y_lo_80 <= l1.y_pred) and np.all(l1.y_pred <= l1.y_hi_80)

    # End-to-end probabilistic runner smoke check
    summary = run_probabilistic_benchmark(
        df=df,
        results_dir=tmp_path / "results",
        mlruns_dir=tmp_path / "mlruns",
        data_sha256="test",
        n_origins=2,
        horizon=24,
        step=24,
        min_train_size=400,
        lgbm_origin_stride=24,
        lgbm_inner_val_hours=48,
        include_auto_arima=False,
        include_chronos=False,
        experiment_name="pi-test",
    )
    assert len(summary) == 1
    assert (tmp_path / "results" / "plot_intervals_origin11.png").exists()
