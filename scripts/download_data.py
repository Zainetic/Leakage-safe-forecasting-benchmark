"""Download and clean primary (RTE eco2mix) and secondary (M4 Hourly) datasets."""

from __future__ import annotations

import json
from pathlib import Path

from src.data import (
    DEFAULT_RTE_START_UTC,
    clean_rte_eco2mix,
    download_rte_eco2mix,
    load_m4_hourly_subset,
    save_manifest,
)

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Fetch raw datasets, perform causal cleaning, and record data_manifest.json."""
    raw_rte_path = ROOT / "data" / "raw" / "rte_eco2mix_cons_def.csv"
    clean_rte_path = ROOT / "data" / "processed" / "rte_france_hourly.parquet"
    m4_raw_dir = ROOT / "data" / "raw"
    m4_subset_path = ROOT / "data" / "processed" / "m4_hourly_100.parquet"
    manifest_path = ROOT / "results" / "data_manifest.json"

    download_meta = download_rte_eco2mix(raw_rte_path, start_utc=DEFAULT_RTE_START_UTC)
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
