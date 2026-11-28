"""Run Phase 7 80% prediction interval evaluation on RTE France H=24h."""

from __future__ import annotations

from pathlib import Path

from src.probabilistic import run_rte_probabilistic

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Execute 80% prediction interval evaluation and print summary table."""
    summary = run_rte_probabilistic(ROOT)
    print("=== RTE France H=24h: 80% Prediction Intervals ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
