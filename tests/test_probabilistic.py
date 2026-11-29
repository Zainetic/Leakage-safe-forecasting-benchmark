"""Tests for Phase 7 prediction intervals, causal Split CQR, pinball loss, and causality."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import LightGBMDirectForecaster, predict_auto_arima
from src.probabilistic import run_probabilistic_benchmark
from src.validation import compute_interval_metrics, generate_walk_forward_splits, pinball_loss
from tests.conftest import make_synthetic_hourly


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


def test_quantile_models_non_crossing_and_end_to_end_perturbation(tmp_path: Path) -> None:
    """Corrupting y after Origin 0 in run_probabilistic_benchmark keeps Origin 0 invariant."""
    df_clean = make_synthetic_hourly(n=560, seed=31, noise_std=150.0)
    splits = generate_walk_forward_splits(
        df_clean, n_origins=2, horizon=24, step=24, min_train_size=440
    )
    origin0_train_end = splits[0].train_end_idx

    df_corrupt = df_clean.copy()
    rng = np.random.default_rng(123)
    df_corrupt.loc[origin0_train_end:, "y"] = rng.uniform(
        1e6, 9e6, size=len(df_corrupt) - origin0_train_end
    )

    tr = df_clean.iloc[:origin0_train_end].reset_index(drop=True)
    a1 = predict_auto_arima(tr, horizon=24, season_length=24, include_80_intervals=True)
    assert a1.y_lo_80 is not None and a1.y_hi_80 is not None
    assert np.all(a1.y_lo_80 <= a1.y_hi_80)

    l1 = LightGBMDirectForecaster(
        horizon=24, seed=42, origin_stride=12, inner_val_hours=72
    ).fit_and_predict_quantiles(tr)
    assert l1.y_lo_80 is not None and l1.y_hi_80 is not None
    assert np.all(l1.y_lo_80 <= l1.y_pred) and np.all(l1.y_pred <= l1.y_hi_80)

    # End-to-end probabilistic pipeline (AutoARIMA, MSTL, LightGBM quantile, LightGBM CQR)
    for tag, frame in (("clean", df_clean), ("corrupt", df_corrupt)):
        run_probabilistic_benchmark(
            df=frame,
            results_dir=tmp_path / f"{tag}_res",
            mlruns_dir=tmp_path / f"{tag}_mlruns",
            data_sha256=tag,
            n_origins=2,
            horizon=24,
            step=24,
            min_train_size=440,
            origin_anchor_horizon=24,
            lgbm_origin_stride=24,
            lgbm_inner_val_hours=48,
            include_auto_arima=True,
            include_mstl=True,
            include_chronos=False,
            include_cqr=True,
            experiment_name=f"pi-{tag}",
        )

    assert (tmp_path / "clean_res" / "plot_intervals_origin1.png").exists()
    iv_clean = pd.read_csv(tmp_path / "clean_res" / "rte_h24_probabilistic_intervals.csv")
    iv_corrupt = pd.read_csv(tmp_path / "corrupt_res" / "rte_h24_probabilistic_intervals.csv")
    c0 = iv_clean[iv_clean["origin_id"] == 0].sort_values(["model", "step"])
    x0 = iv_corrupt[iv_corrupt["origin_id"] == 0].sort_values(["model", "step"])
    assert set(c0["model"]) == {"auto_arima", "mstl", "lightgbm_quantile", "lightgbm_cqr"}
    for col in ("y_pred", "y_lo_80", "y_hi_80"):
        np.testing.assert_array_equal(c0[col].to_numpy(), x0[col].to_numpy())


@pytest.mark.chronos
def test_chronos_cqr_end_to_end_future_perturbation_invariance(tmp_path: Path) -> None:
    """Corrupting y after Origin 0 keeps Chronos raw and Chronos-CQR Origin 0 invariant."""
    df_clean = make_synthetic_hourly(n=560, seed=45, noise_std=150.0)
    splits = generate_walk_forward_splits(
        df_clean, n_origins=2, horizon=24, step=24, min_train_size=440
    )
    origin0_train_end = splits[0].train_end_idx

    df_corrupt = df_clean.copy()
    rng = np.random.default_rng(456)
    df_corrupt.loc[origin0_train_end:, "y"] = rng.uniform(
        1e6, 9e6, size=len(df_corrupt) - origin0_train_end
    )

    for tag, frame in (("clean", df_clean), ("corrupt", df_corrupt)):
        run_probabilistic_benchmark(
            df=frame,
            results_dir=tmp_path / f"{tag}_res",
            mlruns_dir=tmp_path / f"{tag}_mlruns",
            data_sha256=tag,
            n_origins=2,
            horizon=24,
            step=24,
            min_train_size=440,
            origin_anchor_horizon=24,
            lgbm_origin_stride=24,
            lgbm_inner_val_hours=48,
            include_auto_arima=False,
            include_mstl=False,
            include_chronos=True,
            include_cqr=True,
            experiment_name=f"pi-chronos-{tag}",
        )

    iv_clean = pd.read_csv(tmp_path / "clean_res" / "rte_h24_probabilistic_intervals.csv")
    iv_corrupt = pd.read_csv(tmp_path / "corrupt_res" / "rte_h24_probabilistic_intervals.csv")
    for m_name in ("chronos_bolt_small", "chronos_cqr"):
        c0 = iv_clean[(iv_clean["origin_id"] == 0) & (iv_clean["model"] == m_name)].sort_values(
            "step"
        )
        x0 = iv_corrupt[
            (iv_corrupt["origin_id"] == 0) & (iv_corrupt["model"] == m_name)
        ].sort_values("step")
        assert not c0.empty
        for col in ("y_pred", "y_lo_80", "y_hi_80"):
            np.testing.assert_allclose(c0[col].to_numpy(), x0[col].to_numpy(), rtol=0.0, atol=0.0)
