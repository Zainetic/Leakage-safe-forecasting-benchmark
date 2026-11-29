"""Compute error slices (calendar regimes & horizon decay) from saved forecast CSVs."""

from __future__ import annotations

from pathlib import Path

from src.diagnostics import run_all_diagnostics

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Execute forecast error diagnostics and print key H=24h regime table."""
    res = run_all_diagnostics(ROOT / "results")
    if "h24_regime" in res:
        print("=== RTE France H=24h: MAE (MW) by Calendar Regime ===")
        print(res["h24_regime"].to_string(index=False))
    if "h168_day" in res:
        print("\n=== RTE France H=168h: MAE (MW) by Forecast Day (1..7) ===")
        pivot = res["h168_day"].pivot(index="model", columns="bucket", values="mae_mw")
        print(pivot.round(1).to_string())


if __name__ == "__main__":
    main()
