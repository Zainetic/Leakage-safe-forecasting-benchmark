"""Tests for report plots and provenance-linked SUMMARY.md generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.report import generate_all_reports


def _write_minimal_results(results_dir: Path) -> None:
    """Create deterministic synthetic results files so tests run without pre-saved results/."""
    results_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "primary_rte_eco2mix": {
            "download": {
                "dataset_id": "eco2mix-national-cons-def",
                "downloaded_at_utc": "2026-11-28T00:00:00+00:00",
                "raw_bytes": 12345,
                "raw_sha256": "abc123",
            },
            "cleaning": {
                "raw_rows": 1000,
                "clean_hours": 500,
                "start_utc": "2026-01-01T00:00:00+00:00",
                "end_utc": "2026-01-21T19:00:00+00:00",
                "utc_duplicate_timestamps_dropped": 0,
                "interior_hours_forward_filled": 1,
                "imputation_method": "causal_forward_fill_only",
                "processed_sha256": "def456",
                "min_mw": 40000.0,
                "max_mw": 60000.0,
                "mean_mw": 50000.0,
            },
        },
        "secondary_m4_hourly": {
            "sampled_series": 100,
            "total_available_series": 414,
            "seed": 42,
            "total_rows": 91440,
            "processed_sha256": "ghi789",
        },
    }
    meta = {
        "chronos_contamination_audit": {
            "model_id": "amazon/chronos-bolt-small",
            "huggingface_release_date": "2024-11-26",
            "documented_context_length": 2048,
            "documented_native_prediction_length": 64,
            "rte_france_status": "Temporally unseen",
            "m4_hourly_status": "CONTAMINATED / IN-DOMAIN",
        }
    }
    (results_dir / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (results_dir / "benchmark_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    summary_rows = [
        {
            "model": "lightgbm_direct",
            "n_origins": 2,
            "mase_mean": 0.4,
            "mase_median": 0.4,
            "mase_std": 0.05,
            "rmse_mean": 900.0,
            "smape_mean": 2.0,
            "impr_vs_snaive24_mean_pct": 20.0,
            "impr_vs_snaive24_median_pct": 20.0,
            "impr_vs_snaive24_iqr_pct": 5.0,
            "impr_vs_snaive24_min_pct": 17.5,
            "impr_vs_snaive24_max_pct": 22.5,
        },
        {
            "model": "seasonal_naive_24",
            "n_origins": 2,
            "mase_mean": 0.5,
            "mase_median": 0.5,
            "mase_std": 0.05,
            "rmse_mean": 1100.0,
            "smape_mean": 2.5,
            "impr_vs_snaive24_mean_pct": 0.0,
            "impr_vs_snaive24_median_pct": 0.0,
            "impr_vs_snaive24_iqr_pct": 0.0,
            "impr_vs_snaive24_min_pct": 0.0,
            "impr_vs_snaive24_max_pct": 0.0,
        },
    ]
    pd.DataFrame(summary_rows).to_csv(results_dir / "rte_h24_summary.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(results_dir / "rte_h168_summary.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(results_dir / "m4_h24_summary.csv", index=False)

    dm_rows = [
        {
            "comparison": "lightgbm_direct vs seasonal_naive_24",
            "dm_hln_stat": -3.1,
            "p_value": 0.01,
            "significant_0_05": True,
        }
    ]
    for name in ("rte_h24_dm_tests.csv", "rte_h168_dm_tests.csv", "m4_h24_dm_tests.csv"):
        pd.DataFrame(dm_rows).to_csv(results_dir / name, index=False)

    po_rows = [
        {"origin_id": 0, "model": "lightgbm_direct", "mase": 0.4},
        {"origin_id": 0, "model": "seasonal_naive_24", "mase": 0.5},
        {"origin_id": 11, "model": "lightgbm_direct", "mase": 0.4},
        {"origin_id": 11, "model": "seasonal_naive_24", "mase": 0.5},
    ]
    pd.DataFrame(po_rows).to_csv(results_dir / "rte_h24_per_origin.csv", index=False)

    fc_rows = [
        {
            "origin_id": 11,
            "origin_ds": "2026-01-20 21:00:00+00:00",
            "step": s,
            "model": m,
            "y_true": 50000.0 + s * 10.0,
            "y_pred": 50050.0 + s * 10.0,
        }
        for m in ("seasonal_naive_24", "lightgbm_direct")
        for s in range(1, 25)
    ]
    pd.DataFrame(fc_rows).to_csv(results_dir / "rte_h24_forecasts.csv", index=False)

    pd.DataFrame(
        [
            {
                "variant": "clean_walk_forward_lgbm",
                "mase_mean": 0.4,
                "rmse_mean": 900.0,
                "apparent_mase_reduction_vs_clean_pct": 0.0,
            },
            {
                "variant": "leaky_future_features_global_scaler (BROKEN)",
                "mase_mean": 0.2,
                "rmse_mean": 450.0,
                "apparent_mase_reduction_vs_clean_pct": 50.0,
            },
        ]
    ).to_csv(results_dir / "leakage_demo_comparison.csv", index=False)

    pd.DataFrame(
        [
            {
                "model": "lightgbm_quantile",
                "n_origins": 2,
                "coverage_80_mean": 0.78,
                "coverage_80_median": 0.78,
                "mean_width_80_mw": 2500.0,
                "pinball_q10_mean": 190.0,
                "pinball_q90_mean": 195.0,
                "pinball_mean_80": 192.5,
            }
        ]
    ).to_csv(results_dir / "rte_h24_probabilistic_summary.csv", index=False)


def test_generate_reports_from_synthetic_fixture(tmp_path: Path) -> None:
    """Verify report generation always runs cleanly without requiring pre-saved results/."""
    _write_minimal_results(tmp_path)
    generate_all_reports(tmp_path)
    assert (tmp_path / "plot_forecasts_vs_actuals.png").stat().st_size > 1000
    assert (tmp_path / "plot_mase_by_origin.png").stat().st_size > 1000
    assert (tmp_path / "plot_mase_bar.png").stat().st_size > 1000
    summary_text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "## 7. Probabilistic Evaluation" in summary_text
    assert "0.400000" in summary_text


def test_generate_reports_from_saved_results(tmp_path: Path) -> None:
    """Verify report plots and SUMMARY.md build cleanly from saved results/ when present."""
    results_dir = Path(__file__).resolve().parent.parent / "results"
    if not (results_dir / "rte_h24_summary.csv").exists():
        return

    for fname in (
        "data_manifest.json",
        "benchmark_metadata.json",
        "rte_h24_summary.csv",
        "rte_h24_dm_tests.csv",
        "rte_h24_per_origin.csv",
        "rte_h24_forecasts.csv",
        "rte_h168_summary.csv",
        "rte_h168_dm_tests.csv",
        "m4_h24_summary.csv",
        "m4_h24_dm_tests.csv",
        "leakage_demo_comparison.csv",
        "rte_h24_probabilistic_summary.csv",
    ):
        src_path = results_dir / fname
        if src_path.exists():
            (tmp_path / fname).write_bytes(src_path.read_bytes())

    generate_all_reports(tmp_path)
    assert (tmp_path / "plot_forecasts_vs_actuals.png").stat().st_size > 1000
    assert (tmp_path / "plot_mase_by_origin.png").stat().st_size > 1000
    assert (tmp_path / "plot_mase_bar.png").stat().st_size > 1000
    summary_text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "0.352204" in summary_text
    assert "0.727834" in summary_text
    assert "0.153394" in summary_text
    assert "75.35%" in summary_text
