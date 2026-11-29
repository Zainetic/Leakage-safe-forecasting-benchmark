"""Unit tests for walk-forward splits, MASE scaling, and DM-HLN test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import (
    apply_split_conformal_cqr,
    compute_cqr_nonconformity_qhat,
    compute_metrics,
    diebold_mariano_hln,
    generate_walk_forward_splits,
    holm_bonferroni_adjust,
    seasonal_naive_insample_mae,
    summarize_against_baseline,
)


def test_walk_forward_splits_non_overlapping_and_causal() -> None:
    """Every split must satisfy train_max < test_min and respect expanding windows."""
    n = 500
    df = pd.DataFrame(
        {
            "unique_id": "FR_load",
            "ds": pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC"),
            "y": np.arange(n, dtype=float),
        }
    )
    splits = generate_walk_forward_splits(df, n_origins=8, horizon=24, step=24, min_train_size=200)
    assert len(splits) == 8
    for i, sp in enumerate(splits):
        assert sp.train_start_idx == 0
        assert sp.train_end_idx == sp.test_start_idx
        assert sp.test_end_idx - sp.test_start_idx == 24
        assert sp.train_max_ds < sp.test_min_ds
        if i > 0:
            assert sp.train_end_idx > splits[i - 1].train_end_idx
            assert sp.test_min_ds >= splits[i - 1].test_max_ds


def test_mase_uses_strictly_training_denominator() -> None:
    """Perturbing future/test values must never alter the MASE denominator."""
    y_train = np.tile([10.0, 20.0, 30.0, 40.0], 10) + np.arange(40) * 0.5
    scale_a = seasonal_naive_insample_mae(y_train, m=4)
    y_true = np.array([100.0, 120.0, 140.0, 160.0])
    y_pred = np.array([101.0, 119.0, 141.0, 159.0])

    m_a = compute_metrics(y_true, y_pred, y_train, m=4)
    m_b = compute_metrics(y_true * 100.0, y_pred * 100.0, y_train, m=4)
    assert m_a["mase_scale"] == pytest.approx(scale_a)
    assert m_b["mase_scale"] == pytest.approx(scale_a)
    assert m_a["mae"] == pytest.approx(1.0)
    assert m_a["rmse"] == pytest.approx(1.0)
    assert m_a["mase"] == pytest.approx(1.0 / scale_a)


def test_summarize_against_baseline_spread_and_sign() -> None:
    """Relative improvement > 0 when model MASE < baseline MASE and < 0 when worse."""
    df = pd.DataFrame(
        [
            {"origin_id": 0, "model": "seasonal_naive_24", "mase": 1.0, "rmse": 10.0, "smape": 5.0},
            {
                "origin_id": 1,
                "model": "seasonal_naive_24",
                "mase": 2.0,
                "rmse": 20.0,
                "smape": 10.0,
            },
            {"origin_id": 0, "model": "better", "mase": 0.8, "rmse": 8.0, "smape": 4.0},
            {"origin_id": 1, "model": "better", "mase": 1.5, "rmse": 15.0, "smape": 7.5},
            {"origin_id": 0, "model": "worse", "mase": 1.2, "rmse": 12.0, "smape": 6.0},
            {"origin_id": 1, "model": "worse", "mase": 2.0, "rmse": 20.0, "smape": 10.0},
        ]
    )
    summary = summarize_against_baseline(df, baseline_model="seasonal_naive_24")
    better_row = summary[summary["model"] == "better"].iloc[0]
    assert better_row["impr_vs_snaive24_mean_pct"] == pytest.approx(22.5)
    assert better_row["impr_vs_snaive24_min_pct"] == pytest.approx(20.0)
    assert better_row["impr_vs_snaive24_max_pct"] == pytest.approx(25.0)
    worse_row = summary[summary["model"] == "worse"].iloc[0]
    assert worse_row["impr_vs_snaive24_mean_pct"] == pytest.approx(-10.0)


def test_diebold_mariano_hln_behavior() -> None:
    """DM-HLN detects consistent superiority and reports non-significance on ties/noise."""
    rng = np.random.default_rng(7)
    base_loss = np.full(12, 2.0) + rng.normal(0.0, 0.05, size=12)
    better_loss = base_loss - 0.5 + rng.normal(0.0, 0.05, size=12)
    res_sig = diebold_mariano_hln(better_loss, base_loss, horizon=1)
    assert res_sig["dm_hln_stat"] < 0.0
    assert res_sig["p_value"] < 0.001
    assert res_sig["significant_0_05"] is True

    res_tie = diebold_mariano_hln(base_loss, base_loss, horizon=1)
    assert res_tie["p_value"] == pytest.approx(1.0)
    assert res_tie["significant_0_05"] is False

    res_const = diebold_mariano_hln(base_loss - 0.5, base_loss, horizon=1)
    assert res_const["p_value"] == 0.0
    assert res_const["significant_0_05"] is True


def test_holm_bonferroni_adjust_stepdown_monotonicity() -> None:
    """Holm-Bonferroni preserves original order and enforces monotone step-down caps."""
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.50])
    np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.50])


def test_cqr_nonconformity_and_non_crossing_adjustment() -> None:
    """Split CQR expands intervals on misses, shrinks on slack, and prevents crossings."""
    y_cal = np.array([10.0, 20.0, 30.0, 40.0])
    lo_cal = np.array([12.0, 18.0, 28.0, 38.0])  # miss below at index 0 -> score +2.0
    hi_cal = np.array([15.0, 22.0, 32.0, 37.0])  # miss above at index 3 -> score +3.0
    q_hat = compute_cqr_nonconformity_qhat(y_cal, lo_cal, hi_cal, alpha=0.20)
    assert q_hat == pytest.approx(3.0)
    cal_lo, cal_hi = apply_split_conformal_cqr(np.array([20.0]), np.array([25.0]), q_hat)
    assert cal_lo[0] == pytest.approx(17.0)
    assert cal_hi[0] == pytest.approx(28.0)

    # Strong negative q_hat must clamp at midpoint rather than inverting bounds
    tight_lo, tight_hi = apply_split_conformal_cqr(np.array([20.0]), np.array([22.0]), -5.0)
    assert np.all(tight_lo <= tight_hi)
