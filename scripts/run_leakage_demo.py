"""Run the intentionally broken leakage demo and print the flattered error comparison."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.leakage_demo import run_leakage_demo

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Execute the negative-control leakage demonstration on RTE France H=24h."""
    rte_df = pd.read_parquet(ROOT / "data" / "processed" / "rte_france_hourly.parquet")
    comp = run_leakage_demo(
        df=rte_df,
        results_dir=ROOT / "results",
        mlruns_dir=ROOT / "mlruns",
    )
    print("WARNING: Variants marked (BROKEN) are intentionally leaky for demonstration only.")
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
