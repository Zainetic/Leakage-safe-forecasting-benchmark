"""Generate benchmark plots and provenance-linked SUMMARY.md strictly from results/ files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_forecasts_vs_actuals(
    forecasts_csv: Path,
    out_path: Path,
    origin_id: int = 11,
) -> None:
    """Plot forecasts vs actuals for a single walk-forward origin."""
    df = pd.read_csv(forecasts_csv)
    sub = df[df["origin_id"] == origin_id].copy()
    if sub.empty:
        raise ValueError(f"origin_id={origin_id} not found in {forecasts_csv}")

    models_to_plot = [
        ("seasonal_naive_24", "Seasonal Naive (m=24)", "#7f7f7f", "--"),
        ("auto_arima", "AutoARIMA", "#d95f02", "-."),
        ("lightgbm_direct", "LightGBM Direct", "#1b9e77", "-"),
        ("chronos_bolt_small", "Chronos-Bolt Small (0-shot)", "#7570b3", "-"),
    ]

    actual = sub[sub["model"] == "seasonal_naive_24"].sort_values("step")
    steps = actual["step"].to_numpy()
    origin_ds = str(actual["origin_ds"].iloc[0])

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(steps, actual["y_true"].to_numpy(), color="black", linewidth=2.2, label="Actual (MW)")

    for model_key, label, color, ls in models_to_plot:
        msub = sub[sub["model"] == model_key].sort_values("step")
        if msub.empty:
            continue
        ax.plot(
            msub["step"].to_numpy(),
            msub["y_pred"].to_numpy(),
            color=color,
            linestyle=ls,
            linewidth=1.8,
            label=label,
        )

    ax.set_title(f"RTE France H=24h Forecasts vs Actuals (Origin {origin_id}: {origin_ds})")
    ax.set_xlabel("Forecast Horizon Step (hours ahead)")
    ax.set_ylabel("Electricity Consumption (MW)")
    ax.set_xticks(range(2, 25, 2))
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mase_by_origin(per_origin_csv: Path, out_path: Path) -> None:
    """Plot per-origin MASE across all walk-forward origins for each model."""
    df = pd.read_csv(per_origin_csv)
    models = [
        ("lightgbm_direct", "LightGBM Direct", "#1b9e77", "o"),
        ("chronos_bolt_small", "Chronos-Bolt Small", "#7570b3", "s"),
        ("seasonal_naive_24", "Seasonal Naive (m=24)", "#444444", "^"),
        ("auto_arima", "AutoARIMA", "#d95f02", "d"),
        ("seasonal_naive_168", "Seasonal Naive (m=168)", "#e7298a", "v"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for model_key, label, color, marker in models:
        sub = df[df["model"] == model_key].sort_values("origin_id")
        if sub.empty:
            continue
        ax.plot(
            sub["origin_id"].to_numpy(),
            sub["mase"].to_numpy(),
            color=color,
            marker=marker,
            linewidth=1.7,
            markersize=5,
            label=label,
        )

    ax.set_title("RTE France H=24h: MASE Across Walk-Forward Origins")
    ax.set_xlabel("Walk-Forward Origin ID (14-day spacing, 2026-03-23 to 2026-08-24)")
    ax.set_ylabel("MASE (train-only seasonal naive m=24 scale)")
    ax.set_xticks(sorted(df["origin_id"].unique().tolist()))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mase_bar(
    h24_summary_csv: Path,
    h168_summary_csv: Path,
    out_path: Path,
) -> None:
    """Plot bar charts of mean MASE per model with the seasonal-naive baseline line."""
    s24 = pd.read_csv(h24_summary_csv).sort_values("mase_mean")
    s168 = pd.read_csv(h168_summary_csv).sort_values("mase_mean")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, sdf, title in [
        (axes[0], s24, "RTE France H=24h (12 Origins)"),
        (axes[1], s168, "RTE France H=168h (12 Origins)"),
    ]:
        snaive_val = float(sdf.loc[sdf["model"] == "seasonal_naive_24", "mase_mean"].iloc[0])
        colors = [
            "#444444" if m == "seasonal_naive_24" else "#2b5c8f" for m in sdf["model"].tolist()
        ]
        bars = ax.bar(sdf["model"], sdf["mase_mean"], color=colors, width=0.58)
        ax.axhline(
            snaive_val,
            color="#b2182b",
            linestyle="--",
            linewidth=1.5,
            label=f"seasonal_naive_24 = {snaive_val:.3f}",
        )
        ax.set_title(title)
        ax.set_ylabel("Mean MASE (lower = better)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper left", frameon=True)
        for bar, val in zip(bars, sdf["mase_mean"], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_summary_markdown(results_dir: Path) -> Path:
    """Write results/SUMMARY.md with exact numbers and explicit source files."""
    manifest = json.loads((results_dir / "data_manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((results_dir / "benchmark_metadata.json").read_text(encoding="utf-8"))
    rte24 = pd.read_csv(results_dir / "rte_h24_summary.csv")
    dm24 = pd.read_csv(results_dir / "rte_h24_dm_tests.csv")
    rte168 = pd.read_csv(results_dir / "rte_h168_summary.csv")
    dm168 = pd.read_csv(results_dir / "rte_h168_dm_tests.csv")
    m4 = pd.read_csv(results_dir / "m4_h24_summary.csv")
    dm_m4 = pd.read_csv(results_dir / "m4_h24_dm_tests.csv")
    leak = pd.read_csv(results_dir / "leakage_demo_comparison.csv")

    dl = manifest["primary_rte_eco2mix"]["download"]
    cl = manifest["primary_rte_eco2mix"]["cleaning"]
    m4_meta = manifest["secondary_m4_hourly"]
    audit = meta["chronos_contamination_audit"]

    lines = [
        "# Benchmark Results Summary (Provenance-Linked)",
        "",
        "Every number below is read directly from files in `results/`.",
        "",
        "## 1. Datasets (`results/data_manifest.json`)",
        f"- Primary RTE dataset: `{dl['dataset_id']}`, downloaded `{dl['downloaded_at_utc']}`, "
        f"`{dl['raw_bytes']}` bytes, raw SHA-256 `{dl['raw_sha256']}`.",
        f"- Cleaning: `{cl['raw_rows']}` raw rows -> `{cl['clean_hours']}` hourly UTC observations "
        f"(`{cl['start_utc']}` to `{cl['end_utc']}`), `{cl['utc_duplicate_timestamps_dropped']}` "
        f"Spring-DST UTC duplicates dropped, `{cl['interior_hours_forward_filled']}` Fall-DST "
        f"interior hours causally forward-filled (`{cl['imputation_method']}`).",
        f"- Processed RTE parquet SHA-256: `{cl['processed_sha256']}` (`min={cl['min_mw']}` MW, "
        f"`max={cl['max_mw']}` MW, `mean={cl['mean_mw']:.4f}` MW).",
        f"- Secondary M4 Hourly subset: `{m4_meta['sampled_series']}` of "
        f"`{m4_meta['total_available_series']}` series (`seed={m4_meta['seed']}`), "
        f"`{m4_meta['total_rows']}` rows, processed SHA-256 `{m4_meta['processed_sha256']}`.",
        "",
        "## 2. RTE France H=24h (`results/rte_h24_summary.csv` & `results/rte_h24_dm_tests.csv`)",
    ]

    for _, r in rte24.iterrows():
        lines.append(
            f"- `{r['model']}` (`n={int(r['n_origins'])}`): MASE mean `{r['mase_mean']:.6f}` "
            f"(median `{r['mase_median']:.6f}`, std `{r['mase_std']:.6f}`), "
            f"RMSE mean `{r['rmse_mean']:.2f}` MW, sMAPE mean `{r['smape_mean']:.4f}%`, "
            f"improvement vs `seasonal_naive_24` `{r['impr_vs_snaive24_mean_pct']:.2f}%` mean / "
            f"`{r['impr_vs_snaive24_median_pct']:.2f}%` median "
            f"(IQR `{r['impr_vs_snaive24_iqr_pct']:.2f}%`, "
            f"range `[{r['impr_vs_snaive24_min_pct']:.2f}%, "
            f"{r['impr_vs_snaive24_max_pct']:.2f}%]`)."
        )
    lines.append("")
    for _, r in dm24.iterrows():
        lines.append(
            f"- DM-HLN `{r['comparison']}` (`results/rte_h24_dm_tests.csv`): "
            f"stat `{r['dm_hln_stat']:.4f}`, p-value `{r['p_value']:.6f}`, "
            f"significant_0_05=`{r['significant_0_05']}`."
        )

    lines.extend(
        [
            "",
            "## 3. RTE France H=168h (`results/rte_h168_summary.csv` & "
            "`results/rte_h168_dm_tests.csv`)",
        ]
    )
    for _, r in rte168.iterrows():
        lines.append(
            f"- `{r['model']}` (`n={int(r['n_origins'])}`): MASE mean `{r['mase_mean']:.6f}` "
            f"(median `{r['mase_median']:.6f}`), RMSE mean `{r['rmse_mean']:.2f}` MW, "
            f"sMAPE mean `{r['smape_mean']:.4f}%`, improvement vs `seasonal_naive_24` "
            f"`{r['impr_vs_snaive24_mean_pct']:.2f}%` mean / "
            f"`{r['impr_vs_snaive24_median_pct']:.2f}%` median "
            f"(IQR `{r['impr_vs_snaive24_iqr_pct']:.2f}%`)."
        )
    lines.append("")
    for _, r in dm168.iterrows():
        lines.append(
            f"- DM-HLN `{r['comparison']}` (`results/rte_h168_dm_tests.csv`): "
            f"stat `{r['dm_hln_stat']:.4f}`, p-value `{r['p_value']:.6f}`, "
            f"significant_0_05=`{r['significant_0_05']}`."
        )

    lines.extend(
        [
            "",
            "## 4. M4 Hourly 100 Series H=24h Sanity Check "
            "(`results/m4_h24_summary.csv` & `results/m4_h24_dm_tests.csv`)",
        ]
    )
    for _, r in m4.iterrows():
        lines.append(
            f"- `{r['model']}` (`n={int(r['n_origins'])}`): MASE mean `{r['mase_mean']:.6f}` "
            f"(median `{r['mase_median']:.6f}`), RMSE mean `{r['rmse_mean']:.2f}`, "
            f"sMAPE mean `{r['smape_mean']:.4f}%`."
        )
    for _, r in dm_m4.iterrows():
        lines.append(
            f"- DM-HLN `{r['comparison']}` (`results/m4_h24_dm_tests.csv`): "
            f"stat `{r['dm_hln_stat']:.4f}`, p-value `{r['p_value']:.6f}`, "
            f"significant_0_05=`{r['significant_0_05']}`."
        )

    lines.extend(
        [
            "",
            "## 5. Leakage Demo — Intentionally Broken Controls "
            "(`results/leakage_demo_comparison.csv`)",
        ]
    )
    for _, r in leak.iterrows():
        lines.append(
            f"- `{r['variant']}`: MASE mean `{r['mase_mean']:.6f}`, "
            f"RMSE mean `{r['rmse_mean']:.2f}` MW, "
            f"apparent MASE reduction `{r['apparent_mase_reduction_vs_clean_pct']:.2f}%`."
        )

    lines.extend(
        [
            "",
            "## 6. Foundation Model Contamination Audit (`results/benchmark_metadata.json`)",
            f"- Model: `{audit['model_id']}` (HF release `{audit['huggingface_release_date']}`, "
            f"context length `{audit['documented_context_length']}`, "
            f"native prediction length `{audit['documented_native_prediction_length']}`).",
            f"- RTE France: {audit['rte_france_status']}",
            f"- M4 Hourly: {audit['m4_hourly_status']}",
            "",
        ]
    )

    prob_path = results_dir / "rte_h24_probabilistic_summary.csv"
    if prob_path.exists():
        prob_df = pd.read_csv(prob_path)
        lines.extend(
            [
                "## 7. Probabilistic Evaluation — 80% Prediction Intervals "
                "(`results/rte_h24_probabilistic_summary.csv`)",
            ]
        )
        for _, r in prob_df.iterrows():
            lines.append(
                f"- `{r['model']}` (`n={int(r['n_origins'])}`): coverage_80 mean "
                f"`{r['coverage_80_mean'] * 100.0:.2f}%` "
                f"(median `{r['coverage_80_median'] * 100.0:.2f}%`), "
                f"mean width `{r['mean_width_80_mw']:.2f}` MW, "
                f"pinball_q10 `{r['pinball_q10_mean']:.2f}`, "
                f"pinball_q90 `{r['pinball_q90_mean']:.2f}`, "
                f"pinball_mean_80 `{r['pinball_mean_80']:.2f}`."
            )
        lines.append("")

    out_path = results_dir / "SUMMARY.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def generate_all_reports(results_dir: Path) -> None:
    """Generate all benchmark plots and results/SUMMARY.md."""
    plot_forecasts_vs_actuals(
        results_dir / "rte_h24_forecasts.csv",
        results_dir / "plot_forecasts_vs_actuals.png",
        origin_id=11,
    )
    plot_mase_by_origin(
        results_dir / "rte_h24_per_origin.csv",
        results_dir / "plot_mase_by_origin.png",
    )
    plot_mase_bar(
        results_dir / "rte_h24_summary.csv",
        results_dir / "rte_h168_summary.csv",
        results_dir / "plot_mase_bar.png",
    )
    write_summary_markdown(results_dir)
