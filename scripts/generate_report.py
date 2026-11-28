"""Generate benchmark plots and provenance-linked SUMMARY.md from saved results/."""

from __future__ import annotations

from pathlib import Path

from src.report import generate_all_reports

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Create plots and SUMMARY.md under results/."""
    results_dir = ROOT / "results"
    generate_all_reports(results_dir)
    print(f"Generated plots and {results_dir / 'SUMMARY.md'}.")


if __name__ == "__main__":
    main()
