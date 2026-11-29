"""Download and clean primary (RTE eco2mix) and secondary (M4 Hourly) datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import (
    DEFAULT_RTE_END_UTC,
    DEFAULT_RTE_START_UTC,
    clean_rte_eco2mix,
    download_rte_eco2mix,
    load_m4_hourly_subset,
    save_manifest,
    verify_manifest_checksums,
)

ROOT = Path(__file__).resolve().parent.parent


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and causally clean benchmark datasets.")
    parser.add_argument("--start-utc", default=DEFAULT_RTE_START_UTC)
    parser.add_argument("--end-utc", default=DEFAULT_RTE_END_UTC)
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Omit upper UTC cutoff to pull newly consolidated RTE data instead of pinned window.",
    )
    parser.add_argument(
        "--verify-manifest",
        action="store_true",
        help="Verify local raw/processed SHA-256 checksums against results/data_manifest.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Fetch raw datasets, perform causal cleaning, and record data_manifest.json."""
    args = _parse_args(argv)
    if args.verify_manifest:
        verified = verify_manifest_checksums(ROOT)
        print(json.dumps({"verified_sha256": verified}, indent=2))
        return

    raw_rte_path = ROOT / "data" / "raw" / "rte_eco2mix_cons_def.csv"
    clean_rte_path = ROOT / "data" / "processed" / "rte_france_hourly.parquet"
    m4_raw_dir = ROOT / "data" / "raw"
    m4_subset_path = ROOT / "data" / "processed" / "m4_hourly_100.parquet"
    manifest_path = ROOT / "results" / "data_manifest.json"

    end_utc = None if args.latest else args.end_utc
    download_meta = download_rte_eco2mix(raw_rte_path, start_utc=args.start_utc, end_utc=end_utc)
    _, rte_clean_log = clean_rte_eco2mix(raw_rte_path, processed_path=clean_rte_path)
    _, m4_meta = load_m4_hourly_subset(
        raw_dir=m4_raw_dir,
        processed_path=m4_subset_path,
        n_series=100,
        seed=42,
    )

    manifest = {
        "primary_rte_eco2mix": {
            "download": download_meta,
            "cleaning": rte_clean_log,
        },
        "secondary_m4_hourly": m4_meta,
    }
    save_manifest(manifest, manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
