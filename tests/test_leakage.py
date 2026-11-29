"""Adversarial leakage tests that fail loudly if any future information leaks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.benchmark import run_rte_benchmark
from src.features import build_causal_timestamp_features, build_direct_horizon_matrix
from src.leakage_demo import run_leakage_demo
from src.models import LightGBMDirectForecaster
from src.validation import generate_walk_forward_splits
from tests.conftest import make_synthetic_hourly


def test_end_to_end_benchmark_future_perturbation_invariance(tmp_path: Path) -> None:
    """Corrupting y after Origin 0 inside run_rte_benchmark must leave Origin 0 bit-identical."""
    df_clean = make_synthetic_hourly(n=560, seed=11, noise_std=200.0)
    splits = generate_walk_forward_splits(
        df_clean, n_origins=3, horizon=24, step=24, min_train_size=400
    )
    origin0_train_end = splits[0].train_end_idx

    df_corrupt = df_clean.copy()
    rng = np.random.default_rng(999)
    # Deliberately corrupt BOTH Origin 0's test labels and all subsequent future rows
    df_corrupt.loc[origin0_train_end:, "y"] = rng.uniform(
        1e6, 9e6, size=len(df_corrupt) - origin0_train_end
    )

    run_rte_benchmark(
        df=df_clean,
        results_dir=tmp_path / "clean_res",
        mlruns_dir=tmp_path / "clean_mlruns",
        data_sha256="clean",
        n_origins=3,
        step=24,
        horizons=(24,),
        seed=42,
        min_train_size=400,
        lgbm_origin_stride=12,
        lgbm_inner_val_hours=72,
        include_auto_arima=True,
        include_mstl=True,
        include_chronos=False,
        experiment_name="leakage-e2e-clean",
    )
    run_rte_benchmark(
        df=df_corrupt,
        results_dir=tmp_path / "corrupt_res",
        mlruns_dir=tmp_path / "corrupt_mlruns",
        data_sha256="corrupt",
        n_origins=3,
        step=24,
        horizons=(24,),
        seed=42,
        min_train_size=400,
        lgbm_origin_stride=12,
        lgbm_inner_val_hours=72,
        include_auto_arima=True,
        include_mstl=True,
        include_chronos=False,
        experiment_name="leakage-e2e-corrupt",
    )

    fc_clean = pd.read_csv(tmp_path / "clean_res" / "rte_h24_forecasts.csv")
    fc_corrupt = pd.read_csv(tmp_path / "corrupt_res" / "rte_h24_forecasts.csv")
    o0_clean = fc_clean[fc_clean["origin_id"] == 0].sort_values(["model", "step"])
    o0_corrupt = fc_corrupt[fc_corrupt["origin_id"] == 0].sort_values(["model", "step"])

    assert set(o0_clean["model"]) == {
        "naive",
        "seasonal_naive_24",
        "seasonal_naive_168",
        "auto_arima",
        "mstl",
        "lightgbm_direct",
    }
    np.testing.assert_array_equal(
        o0_clean["y_pred"].to_numpy(),
        o0_corrupt["y_pred"].to_numpy(),
    )

    # Also verify Origin 0 in-sample MASE scale is invariant to post-origin corruption
    po_clean = pd.read_csv(tmp_path / "clean_res" / "rte_h24_per_origin.csv")
    po_corrupt = pd.read_csv(tmp_path / "corrupt_res" / "rte_h24_per_origin.csv")
    s0_clean = po_clean[po_clean["origin_id"] == 0].sort_values("model")
    s0_corrupt = po_corrupt[po_corrupt["origin_id"] == 0].sort_values("model")
    np.testing.assert_array_equal(
        s0_clean["mase_scale"].to_numpy(),
        s0_corrupt["mase_scale"].to_numpy(),
    )


@pytest.mark.chronos
def test_end_to_end_chronos_future_perturbation_invariance(tmp_path: Path) -> None:
    """Corrupting y after Origin 0 inside run_rte_benchmark leaves Chronos Origin 0 invariant."""
    df_clean = make_synthetic_hourly(n=560, seed=13, noise_std=200.0)
    splits = generate_walk_forward_splits(
        df_clean, n_origins=3, horizon=24, step=24, min_train_size=400
    )
    origin0_train_end = splits[0].train_end_idx

    df_corrupt = df_clean.copy()
    rng = np.random.default_rng(777)
    df_corrupt.loc[origin0_train_end:, "y"] = rng.uniform(
        1e6, 9e6, size=len(df_corrupt) - origin0_train_end
    )

    for tag, frame in (("clean", df_clean), ("corrupt", df_corrupt)):
        run_rte_benchmark(
            df=frame,
            results_dir=tmp_path / f"{tag}_res",
            mlruns_dir=tmp_path / f"{tag}_mlruns",
            data_sha256=tag,
            n_origins=3,
            step=24,
            horizons=(24,),
            seed=42,
            chronos_context_length=256,
            min_train_size=400,
            lgbm_origin_stride=24,
            lgbm_inner_val_hours=72,
            include_auto_arima=False,
            include_mstl=False,
            include_chronos=True,
            experiment_name=f"chronos-e2e-{tag}",
        )

    fc_clean = pd.read_csv(tmp_path / "clean_res" / "rte_h24_forecasts.csv")
    fc_corrupt = pd.read_csv(tmp_path / "corrupt_res" / "rte_h24_forecasts.csv")
    c0_clean = fc_clean[
        (fc_clean["origin_id"] == 0) & (fc_clean["model"] == "chronos_bolt_small")
    ].sort_values("step")
    c0_corrupt = fc_corrupt[
        (fc_corrupt["origin_id"] == 0) & (fc_corrupt["model"] == "chronos_bolt_small")
    ].sort_values("step")
    np.testing.assert_allclose(
        c0_clean["y_pred"].to_numpy(),
        c0_corrupt["y_pred"].to_numpy(),
        rtol=0.0,
        atol=0.0,
    )


def test_feature_timestamp_recomputation_strictly_past() -> None:
    """Every engineered feature at time t must match recomputation from prefix <= t only."""
    df = make_synthetic_hourly(n=400, seed=21, noise_std=200.0)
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
    df = make_synthetic_hourly(n=12000, seed=3, noise_std=200.0)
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
    """LightGBM StandardScaler stats must match strictly train-window fit."""
    df = make_synthetic_hourly(n=800, seed=5, noise_std=200.0)
    split_idx = 700
    train_df = df.iloc[:split_idx].reset_index(drop=True)

    m_clean = LightGBMDirectForecaster(horizon=24, seed=42, origin_stride=12, inner_val_hours=72)
    m_clean.fit_and_predict(train_df)
    assert m_clean.scaler_ is not None
    assert m_clean.scaler_fit_max_ds_ == train_df["ds"].iloc[-1]

    # Manually recompute scaler on training origins only and compare exact mean_ and scale_
    origins = m_clean._select_training_origins(m_clean.min_history, len(train_df))
    x_train_only, _, _ = build_direct_horizon_matrix(
        train_df, horizon=24, origin_indices=origins, include_targets=True
    )
    expected_scaler = StandardScaler().fit(x_train_only.to_numpy(dtype=np.float64))
    np.testing.assert_allclose(m_clean.scaler_.mean_, expected_scaler.mean_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        m_clean.scaler_.scale_, expected_scaler.scale_, rtol=1e-12, atol=1e-12
    )
    assert float(expected_scaler.mean_.max()) < 1e6


def test_leakage_demo_negative_controls_flatter_error(tmp_path: Path) -> None:
    """Verify intentional leaky controls flatter MASE on autocorrelated series."""
    df = make_synthetic_hourly(n=900, seed=19, noise_std=0.0)
    # Add realistic autocorrelated AR(1) demand regime shifts that future-peeking features exploit
    rng = np.random.default_rng(19)
    ar = np.zeros(len(df), dtype=np.float64)
    for i in range(1, len(df)):
        ar[i] = 0.96 * ar[i - 1] + rng.normal(0.0, 500.0)
    df["y"] = df["y"] + ar

    comp = run_leakage_demo(
        df=df,
        results_dir=tmp_path / "results",
        mlruns_dir=tmp_path / "mlruns",
        n_origins=3,
        horizon=24,
        step=24,
        seed=42,
        min_train_size=600,
        origin_anchor_horizon=24,
    )
    assert (tmp_path / "results" / "leakage_demo_comparison.csv").exists()
    assert (tmp_path / "results" / "leakage_demo_comparison.png").exists()
    assert set(comp["variant"]) == {
        "clean_walk_forward_lgbm",
        "leaky_kfold_global_scaler (BROKEN)",
        "leaky_future_features_global_scaler (BROKEN)",
    }
    leaky_feat = comp[comp["variant"] == "leaky_future_features_global_scaler (BROKEN)"].iloc[0]
    assert leaky_feat["apparent_mase_reduction_vs_clean_pct"] > 0.0
