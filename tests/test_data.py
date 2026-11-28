"""Tests for data cleaning causality, DST handling, and manifest integrity."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import clean_rte_eco2mix, sha256_file


def test_clean_rte_resolves_dst_duplicates_and_uses_causal_ffill(tmp_path: Path) -> None:
    """DST local duplicates must resolve via UTC and gaps must forward-fill only from past."""
    raw_csv = tmp_path / "raw_rte.csv"
    # Includes October 2024 fall-back DST duplicate local time 02:00 and a gap at 02:00Z.
    raw_csv.write_text(
        "\n".join(
            [
                "date_heure;date;heure;consommation;nature",
                "2024-10-27T00:00:00+00:00;2024-10-27;02:00;40000;Données consolidées",
                "2024-10-27T00:30:00+00:00;2024-10-27;02:30;40200;Données consolidées",
                "2024-10-27T01:00:00+00:00;2024-10-27;02:00;41000;Données consolidées",
                "2024-10-27T01:30:00+00:00;2024-10-27;02:30;41200;Données consolidées",
                # 02:00Z intentionally missing -> must ffill from 01:00Z (41100.0), not 03:00Z
                "2024-10-27T03:00:00+00:00;2024-10-27;04:00;45000;Données consolidées",
            ]
        ),
        encoding="utf-8-sig",
    )

    clean_df, log = clean_rte_eco2mix(raw_csv, processed_path=tmp_path / "clean.parquet")

    assert log["local_dst_duplicate_pairs"] == 2
    assert log["interior_hours_forward_filled"] == 1
    assert log["imputation_method"] == "causal_forward_fill_only"
    assert len(clean_df) == 4
    assert clean_df["ds"].is_monotonic_increasing
    assert clean_df["y"].isna().sum() == 0

    expected_by_hour = {
        pd.Timestamp("2024-10-27T00:00:00Z"): 40100.0,
        pd.Timestamp("2024-10-27T01:00:00Z"): 41100.0,
        pd.Timestamp("2024-10-27T02:00:00Z"): 41100.0,  # Causal ffill from 01:00Z
        pd.Timestamp("2024-10-27T03:00:00Z"): 45000.0,
    }
    actual = dict(zip(clean_df["ds"], clean_df["y"], strict=True))
    assert actual == expected_by_hour


def test_clean_rte_never_backfills_leading_or_future_perturbation(tmp_path: Path) -> None:
    """Changing future values must not change earlier cleaned/imputed hourly values."""
    base_rows = [
        "date_heure;date;heure;consommation;nature",
        "2024-05-01T00:00:00+00:00;2024-05-01;02:00;;Données consolidées",
        "2024-05-01T01:00:00+00:00;2024-05-01;03:00;50000;Données consolidées",
        "2024-05-01T02:00:00+00:00;2024-05-01;04:00;;Données consolidées",
    ]
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    csv_a.write_text(
        "\n".join([*base_rows, "2024-05-01T03:00:00+00:00;2024-05-01;05:00;60000;Données"]),
        encoding="utf-8-sig",
    )
    csv_b.write_text(
        "\n".join([*base_rows, "2024-05-01T03:00:00+00:00;2024-05-01;05:00;999999;Données"]),
        encoding="utf-8-sig",
    )

    df_a, log_a = clean_rte_eco2mix(csv_a)
    df_b, _ = clean_rte_eco2mix(csv_b)

    assert log_a["leading_hours_trimmed"] == 0
    assert df_a["ds"].iloc[0] == pd.Timestamp("2024-05-01T01:00:00Z")
    # 02:00Z forward-filled value must be invariant to 03:00Z change
    assert df_a.loc[df_a["ds"] == pd.Timestamp("2024-05-01T02:00:00Z"), "y"].iloc[0] == 50000.0
    assert df_b.loc[df_b["ds"] == pd.Timestamp("2024-05-01T02:00:00Z"), "y"].iloc[0] == 50000.0


def test_sha256_file_deterministic(tmp_path: Path) -> None:
    """SHA-256 helper returns exact hex digest."""
    f = tmp_path / "sample.txt"
    f.write_bytes(b"leakage-safe")
    assert len(sha256_file(f)) == 64
    assert sha256_file(f) == sha256_file(f)


def test_clean_rte_resolves_spring_dst_utc_collision(tmp_path: Path) -> None:
    """Spring-forward DST UTC collision keeps real 03:xx CEST over phantom 02:xx."""
    raw_csv = tmp_path / "spring_dst.csv"
    raw_csv.write_text(
        "\n".join(
            [
                "date_heure;date;heure;consommation;nature",
                "2026-03-29T00:00:00+00:00;2026-03-29;01:00;54000;Données consolidées",
                "2026-03-29T01:30:00+00:00;2026-03-29;02:30;54750;Données consolidées",
                "2026-03-29T01:30:00+00:00;2026-03-29;03:30;53875;Données consolidées",
            ]
        ),
        encoding="utf-8-sig",
    )
    clean_df, log = clean_rte_eco2mix(raw_csv)
    assert log["utc_duplicate_timestamps_dropped"] == 1
    row = clean_df.loc[clean_df["ds"] == pd.Timestamp("2026-03-29T01:00:00Z"), "y"]
    assert row.iloc[0] == 53875.0
