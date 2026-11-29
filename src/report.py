"""Generate benchmark plots and provenance-linked SUMMARY.md strictly from results/ files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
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
        ("mstl", "MSTL (24h+168h)", "#e6ab02", ":"),
        ("lightgbm_direct", "LightGBM Direct", "#1b9e77", "-"),
        ("chronos_bolt_small", "Chronos-Bolt Small (0-shot)", "#7570b3", "-"),
    ]

    actual = sub[sub["model"] == "seasonal_naive_24"].sort_values("step")
    steps = actual["step"].to_numpy()
    origin_ds = str(actual["origin_ds"].iloc[0])

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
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
        ("mstl", "MSTL (24h+168h)", "#e6ab02", "P"),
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

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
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


def plot_feature_importance(imp_csv: Path, out_path: Path, top_k: int = 12) -> None:
    """Plot fold-safe permutation importance (mean MAE drop inside training validation tails)."""
    df = pd.read_csv(imp_csv).head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.barh(
        df["feature"],
        df["mean_mae_drop"],
        xerr=df["std_mae_drop"],
        color="#1b9e77",
        alpha=0.88,
        capsize=3,
    )
    ax.set_title(f"LightGBM H=24h: Top-{len(df)} Causal Inner-Validation Permutation Importances")
    ax.set_xlabel("Mean MAE Degradation on Shuffled Feature (MW, train-tail only)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_diagnostics(
    regime_csv: Path,
    horizon_csv: Path,
    out_path: Path,
    regime_title: str = "MAE by Calendar Regime",
    horizon_title: str = "MAE by Lead Hour (H=24h)",
) -> None:
    """Plot calendar-regime error breakdown and horizon-decay curves."""
    rdf = pd.read_csv(regime_csv)
    hdf = pd.read_csv(horizon_csv)

    models_order = [
        m
        for m in (
            "lightgbm_direct",
            "chronos_bolt_small",
            "mstl",
            "seasonal_naive_24",
            "auto_arima",
        )
        if m in rdf["model"].unique()
    ]
    colors = {
        "lightgbm_direct": "#1b9e77",
        "chronos_bolt_small": "#7570b3",
        "mstl": "#e6ab02",
        "seasonal_naive_24": "#444444",
        "auto_arima": "#d95f02",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
    regimes = [r for r in ("Weekday", "Weekend", "Holiday (FR)") if r in rdf["regime"].unique()]
    if not regimes:
        regimes = sorted(rdf["regime"].unique().tolist())

    x = np.arange(len(regimes), dtype=float)
    width = 0.78 / max(1, len(models_order))
    for idx, model in enumerate(models_order):
        sub = rdf[rdf["model"] == model].set_index("regime")
        vals = [float(sub.loc[r, "mae_mw"]) if r in sub.index else 0.0 for r in regimes]
        offset = (idx - (len(models_order) - 1) / 2.0) * width
        axes[0].bar(x + offset, vals, width=width, label=model, color=colors.get(model, "#2b5c8f"))

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(regimes)
    axes[0].set_ylabel("Mean Absolute Error (MW)")
    axes[0].set_title(regime_title)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper left", fontsize=8, frameon=True)

    for model in models_order:
        sub = hdf[hdf["model"] == model].sort_values("bucket")
        if sub.empty:
            continue
        axes[1].plot(
            sub["bucket"].to_numpy(),
            sub["mae_mw"].to_numpy(),
            marker="o",
            markersize=3.5,
            linewidth=1.6,
            color=colors.get(model, "#2b5c8f"),
            label=model,
        )
    axes[1].set_xlabel("Horizon Step / Bucket")
    axes[1].set_ylabel("Mean Absolute Error (MW)")
    axes[1].set_title(horizon_title)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper left", fontsize=8, frameon=True)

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
        holm_str = (
            f", Holm p-value `{r['p_value_holm']:.6f}` (sig_holm=`{r['significant_holm_0_05']}`)"
            if "p_value_holm" in r and pd.notna(r["p_value_holm"])
            else ""
        )
        lines.append(
            f"- DM-HLN `{r['comparison']}` (`results/rte_h24_dm_tests.csv`): "
            f"stat `{r['dm_hln_stat']:.4f}`, p-value `{r['p_value']:.6f}`, "
            f"significant_0_05=`{r['significant_0_05']}`{holm_str}."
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
        holm_str = (
            f", Holm p-value `{r['p_value_holm']:.6f}` (sig_holm=`{r['significant_holm_0_05']}`)"
            if "p_value_holm" in r and pd.notna(r["p_value_holm"])
            else ""
        )
        lines.append(
            f"- DM-HLN `{r['comparison']}` (`results/rte_h168_dm_tests.csv`): "
            f"stat `{r['dm_hln_stat']:.4f}`, p-value `{r['p_value']:.6f}`, "
            f"significant_0_05=`{r['significant_0_05']}`{holm_str}."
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
        holm_str = (
            f", Holm p-value `{r['p_value_holm']:.6f}` (sig_holm=`{r['significant_holm_0_05']}`)"
            if "p_value_holm" in r and pd.notna(r["p_value_holm"])
            else ""
        )
        lines.append(
            f"- DM-HLN `{r['comparison']}` (`results/m4_h24_dm_tests.csv`): "
            f"stat `{r['dm_hln_stat']:.4f}`, p-value `{r['p_value']:.6f}`, "
            f"significant_0_05=`{r['significant_0_05']}`{holm_str}."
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
                "## 7. Probabilistic Evaluation — 80% Prediction Intervals & Causal Split CQR "
                "(`results/rte_h24_probabilistic_summary.csv`)",
            ]
        )
        for _, r in prob_df.iterrows():
            qhat_str = (
                f", mean cqr_qhat `{r['cqr_qhat_mean_mw']:.2f}` MW"
                if "cqr_qhat_mean_mw" in r and pd.notna(r["cqr_qhat_mean_mw"])
                else ""
            )
            lines.append(
                f"- `{r['model']}` (`n={int(r['n_origins'])}`): coverage_80 mean "
                f"`{r['coverage_80_mean'] * 100.0:.2f}%` "
                f"(median `{r['coverage_80_median'] * 100.0:.2f}%`), "
                f"mean width `{r['mean_width_80_mw']:.2f}` MW{qhat_str}, "
                f"pinball_q10 `{r['pinball_q10_mean']:.2f}`, "
                f"pinball_q90 `{r['pinball_q90_mean']:.2f}`, "
                f"pinball_mean_80 `{r['pinball_mean_80']:.2f}`."
            )
        lines.append("")

    tel24_path = results_dir / "rte_h24_telemetry.csv"
    if tel24_path.exists():
        tel24 = pd.read_csv(tel24_path)
        lines.append("## 8. CPU Telemetry & Error Diagnostics")
        for _, r in tel24.iterrows():
            lines.append(
                f"- H=24h telemetry `{r['model']}` (`results/rte_h24_telemetry.csv`): "
                f"mean `{r['mean_seconds_per_eval']:.4f}s` / eval "
                f"(p95 `{r['p95_seconds_per_eval']:.4f}s`, total `{r['total_seconds']:.2f}s`), "
                f"peak RSS `{r['peak_rss_mb']:.1f}` MB ({r['execution_mode']})."
            )
        tel168_path = results_dir / "rte_h168_telemetry.csv"
        if tel168_path.exists():
            tel168 = pd.read_csv(tel168_path)
            for _, r in tel168.iterrows():
                lines.append(
                    f"- H=168h telemetry `{r['model']}` (`results/rte_h168_telemetry.csv`): "
                    f"mean `{r['mean_seconds_per_eval']:.4f}s` / eval "
                    f"(p95 `{r['p95_seconds_per_eval']:.4f}s`, total `{r['total_seconds']:.2f}s`)."
                )
        reg168_path = results_dir / "rte_h168_error_by_regime.csv"
        if reg168_path.exists():
            reg168 = pd.read_csv(reg168_path)
            lines.append("")
            for _, r in reg168.iterrows():
                lines.append(
                    f"- H=168h regime (`results/rte_h168_error_by_regime.csv`): "
                    f"`{r['regime']}` | `{r['model']}` (`n={int(r['n_hours'])}h`) -> "
                    f"MAE `{r['mae_mw']:.2f}` MW, RMSE `{r['rmse_mw']:.2f}` MW."
                )
        imp24_path = results_dir / "rte_h24_lgbm_inner_importance.csv"
        if imp24_path.exists():
            imp24 = pd.read_csv(imp24_path).head(8)
            lines.append("")
            for _, r in imp24.iterrows():
                lines.append(
                    f"- LightGBM H=24h train-tail permutation importance "
                    f"(`results/rte_h24_lgbm_inner_importance.csv`): "
                    f"`{r['feature']}` -> mean MAE drop `{r['mean_mae_drop']:.2f}` MW "
                    f"(std `{r['std_mae_drop']:.2f}` MW)."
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
    imp_csv = results_dir / "rte_h24_lgbm_inner_importance.csv"
    if imp_csv.exists():
        plot_feature_importance(imp_csv, results_dir / "plot_feature_importance.png")

    reg168 = results_dir / "rte_h168_error_by_regime.csv"
    reg24 = results_dir / "rte_h24_error_by_regime.csv"
    h24_step = results_dir / "rte_h24_error_by_horizon.csv"
    if reg168.exists() and h24_step.exists():
        plot_diagnostics(
            reg168,
            h24_step,
            results_dir / "plot_diagnostics.png",
            regime_title="RTE H=168h: MAE by Calendar Regime",
            horizon_title="RTE H=24h: MAE by Lead Hour",
        )
    elif reg24.exists() and h24_step.exists():
        plot_diagnostics(
            reg24,
            h24_step,
            results_dir / "plot_diagnostics.png",
            regime_title="RTE H=24h: MAE by Calendar Regime",
            horizon_title="RTE H=24h: MAE by Lead Hour",
        )

    write_summary_markdown(results_dir)
