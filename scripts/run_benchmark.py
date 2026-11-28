"""Run the full leakage-safe walk-forward benchmark and log results to MLflow."""

from __future__ import annotations

from pathlib import Path

from src.benchmark import run_all_benchmarks

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Execute benchmarks on RTE France and M4 Hourly and print summary path."""
    run_all_benchmarks(ROOT, seed=42)
    print(f"Benchmark complete. Results saved under {ROOT / 'results'} and {ROOT / 'mlruns'}.")


if __name__ == "__main__":
    main()
