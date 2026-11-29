"""Data ingestion and causal cleaning for RTE eco2mix (France) and M4 Hourly."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from datasetsforecast.m4 import M4

RTE_DATASET_ID = "eco2mix-national-cons-def"
RTE_EXPORT_URL = (
    f"https://opendata.reseaux-energies.fr/api/explore/v2.1/catalog/datasets/"
    f"{RTE_DATASET_ID}/exports/csv"
)
DEFAULT_RTE_START_UTC = "2024-01-01T00:00:00Z"
DEFAULT_RTE_END_UTC = "2026-08-31T21:00:00Z"


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_rte_eco2mix(
    raw_path: Path,
    start_utc: str = DEFAULT_RTE_START_UTC,
    end_utc: str | None = DEFAULT_RTE_END_UTC,
    timeout: int = 120,
) -> dict[str, object]:
    """Download RTE eco2mix consolidated/final data from ODRÉ Explore v2.1 API."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    where_clause = f"date_heure >= '{start_utc}'"
    if end_utc is not None:
        where_clause = f"{where_clause} AND date_heure <= '{end_utc}'"
    params = {
        "select": "date_heure,date,heure,consommation,nature",
        "where": where_clause,
        "order_by": "date_heure asc",
    }
    response = requests.get(RTE_EXPORT_URL, params=params, timeout=timeout)
    response.raise_for_status()
    raw_path.write_bytes(response.content)

    return {
        "dataset_id": RTE_DATASET_ID,
        "base_url": RTE_EXPORT_URL,
        "request_url": response.url,
        "query_params": params,
        "end_utc_filter": end_utc,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "http_status": response.status_code,
        "raw_file": str(raw_path),
        "raw_bytes": len(response.content),
        "raw_sha256": sha256_file(raw_path),
    }


def clean_rte_eco2mix(
    raw_csv_path: Path,
    processed_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Clean raw RTE eco2mix CSV into a continuous causal hourly UTC series.

    DST fall-back duplicates in local `(date, heure)` are resolved via UTC
    `date_heure`. Missing interior hours are forward-filled strictly from past
    observations (never backward-filled or interpolated from future values).
    """
    raw = pd.read_csv(raw_csv_path, sep=";", encoding="utf-8-sig")
    raw_rows = int(len(raw))

    if {"date", "heure"}.issubset(raw.columns):
        local_dst_duplicates = int(raw.duplicated(subset=["date", "heure"]).sum())
    else:
        local_dst_duplicates = 0

    raw["timestamp_utc"] = pd.to_datetime(raw["date_heure"], utc=True, errors="raise")
    raw["consommation"] = pd.to_numeric(raw["consommation"], errors="coerce")
    null_subhourly_rows = int(raw["consommation"].isna().sum())

    # Sort chronologically and drop any duplicate UTC instants, preferring non-null
    # observations and preferring post-transition local `03:xx` over phantom `02:xx`.
    raw["_has_val"] = raw["consommation"].notna()
    sort_cols = ["timestamp_utc", "_has_val"]
    ascending = [True, False]
    if "heure" in raw.columns:
        sort_cols.append("heure")
        ascending.append(False)
    raw = raw.sort_values(sort_cols, ascending=ascending).drop(columns=["_has_val"])
    utc_duplicate_count = int(raw.duplicated(subset=["timestamp_utc"]).sum())
    if utc_duplicate_count > 0:
        raw = raw.drop_duplicates(subset=["timestamp_utc"], keep="first")

    valid = raw.dropna(subset=["consommation"]).copy()
    if valid.empty:
        raise ValueError("No valid non-null consommation observations found in raw RTE file.")

    valid["hour_utc"] = valid["timestamp_utc"].dt.floor("h")
    hourly = valid.groupby("hour_utc", sort=True)["consommation"].mean()

    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="1h", tz="UTC")
    hourly = hourly.reindex(full_index)

    # Trim leading/trailing missing edges before causal forward-fill so no future fill occurs.
    first_valid = hourly.first_valid_index()
    last_valid = hourly.last_valid_index()
    leading_trimmed = int((hourly.index < first_valid).sum())
    trailing_trimmed = int((hourly.index > last_valid).sum())
    hourly = hourly.loc[first_valid:last_valid]

    missing_mask = hourly.isna()
    ffill_timestamps = [ts.isoformat() for ts in hourly.index[missing_mask]]
    if missing_mask.any():
        hourly = hourly.ffill()

    if hourly.isna().any():
        raise RuntimeError("NaNs remain after causal forward-fill.")
    if not hourly.index.is_monotonic_increasing or not hourly.index.is_unique:
        raise RuntimeError("Hourly UTC index is not strictly monotonic and unique.")

    clean_df = pd.DataFrame(
        {
            "unique_id": "FR_load",
            "ds": hourly.index,
            "y": hourly.to_numpy(dtype="float64"),
        }
    )

    cleaning_log: dict[str, object] = {
        "raw_rows": raw_rows,
        "local_dst_duplicate_pairs": local_dst_duplicates,
        "utc_duplicate_timestamps_dropped": utc_duplicate_count,
        "null_subhourly_rows": null_subhourly_rows,
        "leading_hours_trimmed": leading_trimmed,
        "trailing_hours_trimmed": trailing_trimmed,
        "interior_hours_forward_filled": len(ffill_timestamps),
        "forward_filled_timestamps_sample": ffill_timestamps[:25],
        "imputation_method": "causal_forward_fill_only",
        "clean_hours": int(len(clean_df)),
        "start_utc": clean_df["ds"].iloc[0].isoformat(),
        "end_utc": clean_df["ds"].iloc[-1].isoformat(),
        "min_mw": float(clean_df["y"].min()),
        "max_mw": float(clean_df["y"].max()),
        "mean_mw": float(clean_df["y"].mean()),
    }

    if processed_path is not None:
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_parquet(processed_path, index=False)
        cleaning_log["processed_file"] = str(processed_path)
        cleaning_log["processed_sha256"] = sha256_file(processed_path)

    return clean_df, cleaning_log


def load_m4_hourly_subset(
    raw_dir: Path,
    processed_path: Path,
    n_series: int = 100,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load M4 Hourly via datasetsforecast and sample a reproducible subset."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    y_df, _, _ = M4.load(directory=str(raw_dir), group="Hourly", cache=True)
    all_ids = sorted(y_df["unique_id"].unique().tolist())
    if n_series > len(all_ids):
        raise ValueError(f"Requested {n_series} series, but M4 Hourly only has {len(all_ids)}.")

    rng = np.random.default_rng(seed)
    sampled_ids = sorted(rng.choice(all_ids, size=n_series, replace=False).tolist())
    subset = (
        y_df[y_df["unique_id"].isin(sampled_ids)]
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )
    subset["ds"] = subset["ds"].astype("int64")
    subset["y"] = subset["y"].astype("float64")
    subset.to_parquet(processed_path, index=False)

    lengths = subset.groupby("unique_id")["ds"].count()
    info: dict[str, object] = {
        "source": "datasetsforecast.m4.M4.load(group='Hourly')",
        "seed": seed,
        "total_available_series": len(all_ids),
        "sampled_series": n_series,
        "total_rows": int(len(subset)),
        "min_series_length": int(lengths.min()),
        "max_series_length": int(lengths.max()),
        "processed_file": str(processed_path),
        "processed_sha256": sha256_file(processed_path),
        "contamination_note": (
            "M4 Hourly is a well-known public benchmark likely in foundation-model "
            "pretraining corpora; treat as sanity check only, not zero-shot."
        ),
    }
    return subset, info


def save_manifest(manifest: dict[str, object], path: Path) -> None:
    """Write dataset manifest JSON with deterministic formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def verify_manifest_checksums(root: Path, manifest_path: Path | None = None) -> dict[str, str]:
    """Verify saved RTE raw/processed and M4 processed SHA-256 checksums against manifest."""
    m_path = manifest_path or (root / "results" / "data_manifest.json")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    checks = [
        (
            root / "data" / "raw" / "rte_eco2mix_cons_def.csv",
            manifest["primary_rte_eco2mix"]["download"]["raw_sha256"],
        ),
        (
            root / "data" / "processed" / "rte_france_hourly.parquet",
            manifest["primary_rte_eco2mix"]["cleaning"]["processed_sha256"],
        ),
        (
            root / "data" / "processed" / "m4_hourly_100.parquet",
            manifest["secondary_m4_hourly"]["processed_sha256"],
        ),
    ]
    verified: dict[str, str] = {}
    for file_path, expected in checks:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing dataset artifact for checksum check: {file_path}")
        actual = sha256_file(file_path)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {file_path.name}: expected {expected}, got {actual}"
            )
        verified[str(file_path)] = actual
    return verified
