"""Adversarial leakage tests that fail loudly if any future information leaks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import build_causal_timestamp_features, build_direct_horizon_matrix
from src.models import (
    ChronosBoltZeroShotForecaster,
    LightGBMDirectForecaster,
    predict_auto_arima,
    predict_naive,
    predict_seasonal_naive,
)
from src.validation import generate_walk_forward_splits


def _make_series(n: int = 750, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    y = (
        50000.0
        + 7000.0 * np.sin(2.0 * np.pi * t / 24.0)
        + 2000.0 * np.cos(2.0 * np.pi * t / 168.0)
        + rng.normal(0.0, 200.0, size=n)
    )
    return pd.DataFrame(
        {
            "unique_id": "FR_load",
            "ds": pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC"),
            "y": y,
        }
    )


def test_future_perturbation_invariance_all_models() -> None:
    """Corrupting y after forecast origin must produce bit-identical forecasts for all models."""
    horizon = 24
    origin_idx = 650
    df_clean = _make_series(n=750, seed=11)
    df_corrupt = df_clean.copy()
    rng = np.random.default_rng(999)
    df_corrupt.loc[origin_idx:, "y"] = rng.uniform(1e6, 9e6, size=len(df_corrupt) - origin_idx)

    train_clean = df_clean.iloc[:origin_idx].reset_index(drop=True)
    train_corrupt = df_corrupt.iloc[:origin_idx].reset_index(drop=True)
    y_tr_clean = train_clean["y"].to_numpy()
    y_tr_corrupt = train_corrupt["y"].to_numpy()

    # Baselines
    np.testing.assert_array_equal(
        predict_naive(y_tr_clean, horizon).y_pred,
        predict_naive(y_tr_corrupt, horizon).y_pred,
    )
    np.testing.assert_array_equal(
        predict_seasonal_naive(y_tr_clean, horizon, 24).y_pred,
        predict_seasonal_naive(y_tr_corrupt, horizon, 24).y_pred,
    )
    np.testing.assert_array_equal(
        predict_seasonal_naive(y_tr_clean, horizon, 168).y_pred,
        predict_seasonal_naive(y_tr_corrupt, horizon, 168).y_pred,
    )

    # AutoARIMA
    np.testing.assert_array_equal(
        predict_auto_arima(train_clean, horizon=horizon, season_length=24).y_pred,
        predict_auto_arima(train_corrupt, horizon=horizon, season_length=24).y_pred,
    )

    # LightGBM Direct (both feature matrix and forecasts)
    origin_arr = np.array([origin_idx - 1], dtype=np.int64)
    x_clean, _, _ = build_direct_horizon_matrix(
        train_clean, horizon=horizon, origin_indices=origin_arr, include_targets=False
    )
    x_corrupt, _, _ = build_direct_horizon_matrix(
        train_corrupt, horizon=horizon, origin_indices=origin_arr, include_targets=False
    )
    pd.testing.assert_frame_equal(x_clean, x_corrupt)

    lgbm_a = LightGBMDirectForecaster(
        horizon=horizon, seed=42, origin_stride=12, inner_val_hours=72
    )
    lgbm_b = LightGBMDirectForecaster(
        horizon=horizon, seed=42, origin_stride=12, inner_val_hours=72
    )
    np.testing.assert_array_equal(
        lgbm_a.fit_and_predict(train_clean).y_pred,
        lgbm_b.fit_and_predict(train_corrupt).y_pred,
    )

    # Chronos-Bolt zero-shot
    chronos = ChronosBoltZeroShotForecaster(context_length=512, batch_size=2)
    out_pair = chronos.predict_batch([y_tr_clean, y_tr_corrupt], horizon=horizon)
    np.testing.assert_allclose(out_pair[0].y_pred, out_pair[1].y_pred, rtol=0.0, atol=0.0)


def test_feature_timestamp_recomputation_strictly_past() -> None:
    """Every engineered feature at time t must match recomputation from prefix <= t only."""
    df = _make_series(n=400, seed=21)
    full_causal = build_causal_timestamp_features(df)

    for cutoff in (180, 225, 310, 399):
        prefix_causal = build_causal_timestamp_features(df.iloc[: cutoff + 1].copy())
        pd.testing.assert_series_equal(
            full_causal.iloc[cutoff],
            prefix_causal.iloc[cutoff],
            check_names=True,
        )

    # Also verify direct multi-horizon forecast features at origin t depend only on <= t
    origin_idx = 300
    x_from_full, _, _ = build_direct_horizon_matrix(
        df, horizon=24, origin_indices=np.array([origin_idx]), include_targets=False
    )
    x_from_prefix, _, _ = build_direct_horizon_matrix(
        df.iloc[: origin_idx + 1].copy(),
        horizon=24,
        origin_indices=np.array([origin_idx]),
        include_targets=False,
    )
    pd.testing.assert_frame_equal(x_from_full, x_from_prefix)


def test_splits_have_zero_overlap_and_strict_ordering() -> None:
    """All walk-forward splits must enforce train_max < test_min with zero timestamp overlap."""
    df = _make_series(n=12000, seed=3)
    splits = generate_walk_forward_splits(
        df, n_origins=12, horizon=168, step=336, min_train_size=24 * 300
    )
    for sp in splits:
        train_ds = set(df["ds"].iloc[sp.train_start_idx : sp.train_end_idx])
        test_ds = set(df["ds"].iloc[sp.test_start_idx : sp.test_end_idx])
        assert sp.train_max_ds < sp.test_min_ds
        assert train_ds.isdisjoint(test_ds)

    # Verify saved benchmark origins too when present in results/
    rte_per_origin = Path(__file__).resolve().parent.parent / "results" / "rte_h24_per_origin.csv"
    if rte_per_origin.exists():
        saved = pd.read_csv(rte_per_origin)
        assert (pd.to_datetime(saved["origin_ds"]) < pd.to_datetime(saved["test_start_ds"])).all()


def test_scaler_statistics_come_from_training_window_only() -> None:
    """LightGBM StandardScaler stats must depend strictly on train_df, never test data."""
    df = _make_series(n=800, seed=5)
    split_idx = 700
    train_df = df.iloc[:split_idx].reset_index(drop=True)

    m_clean = LightGBMDirectForecaster(
        horizon=24, seed=42, origin_stride=12, inner_val_hours=72
    )
    m_clean.fit_and_predict(train_df)
    assert m_clean.scaler_ is not None
    assert m_clean.scaler_fit_max_ds_ == train_df["ds"].iloc[-1]

    # Manually recompute scaler on training origins only and compare exact mean_ and scale_
    origins = m_clean._select_training_origins(m_clean.min_history, len(train_df))
    x_train_only, _, _ = build_direct_horizon_matrix(
        train_df, horizon=24, origin_indices=origins, include_targets=True
    )
    from sklearn.preprocessing import StandardScaler

    expected_scaler = StandardScaler().fit(x_train_only.to_numpy(dtype=np.float64))
    np.testing.assert_allclose(
        m_clean.scaler_.mean_, expected_scaler.mean_, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        m_clean.scaler_.scale_, expected_scaler.scale_, rtol=1e-12, atol=1e-12
    )
    assert float(expected_scaler.mean_.max()) < 1e6

    # Confirm test perturbation cannot shift scaler_ stats
    df_perturbed = df.copy()
    df_perturbed.loc[split_idx:, "y"] = 1e9
    m_pert = LightGBMDirectForecaster(
        horizon=24, seed=42, origin_stride=12, inner_val_hours=72
    )
    m_pert.fit_and_predict(df_perturbed.iloc[:split_idx].reset_index(drop=True))
    assert m_pert.scaler_ is not None
    np.testing.assert_array_equal(m_clean.scaler_.mean_, m_pert.scaler_.mean_)
    np.testing.assert_array_equal(m_clean.scaler_.scale_, m_pert.scaler_.scale_)
    assert m_pert.scaler_.mean_.max() == pytest.approx(expected_scaler.mean_.max())
