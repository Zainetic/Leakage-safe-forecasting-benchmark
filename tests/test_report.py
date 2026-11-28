"""Tests for report plots and provenance-linked SUMMARY.md generation."""

from __future__ import annotations

from pathlib import Path

from src.report import generate_all_reports


def test_generate_reports_from_saved_results(tmp_path: Path) -> None:
    """Verify report plots and SUMMARY.md build cleanly from saved results/."""
    results_dir = Path(__file__).resolve().parent.parent / "results"
    if not (results_dir / "rte_h24_summary.csv").exists():
        return

    # Copy required inputs into tmp_path so test does not mutate repo artifacts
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
    ):
        (tmp_path / fname).write_bytes((results_dir / fname).read_bytes())

    generate_all_reports(tmp_path)
    assert (tmp_path / "plot_forecasts_vs_actuals.png").stat().st_size > 1000
    assert (tmp_path / "plot_mase_by_origin.png").stat().st_size > 1000
    assert (tmp_path / "plot_mase_bar.png").stat().st_size > 1000
    summary_text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "0.352204" in summary_text
    assert "0.727834" in summary_text
    assert "0.153394" in summary_text
