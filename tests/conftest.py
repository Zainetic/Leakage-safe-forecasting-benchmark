"""Shared test fixtures for synthetic hourly series and multi-series datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_hourly(
    n: int = 800,
    seed: int = 42,
    noise_std: float = 0.0,
    start: str = "2026-01-01",
    trend: float = 0.0,
) -> pd.DataFrame:
    """Create deterministic hourly UTC load series with 24h and 168h seasonality."""
    t = np.arange(n, dtype=np.float64)
    y = (
        50000.0
        + 6000.0 * np.sin(2.0 * np.pi * t / 24.0)
        + 1500.0 * np.cos(2.0 * np.pi * t / 168.0)
        + trend * t
    )
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        y = y + rng.normal(0.0, noise_std, size=n)
    return pd.DataFrame(
        {
            "unique_id": "FR_load",
            "ds": pd.date_range(start, periods=n, freq="1h", tz="UTC"),
            "y": y,
        }
    )


def make_synthetic_m4_hourly(n_series: int = 4, length: int = 300, seed: int = 7) -> pd.DataFrame:
    """Create multi-series integer-indexed M4-style hourly dataset."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)
    frames: list[pd.DataFrame] = []
    for i in range(n_series):
        base = 500.0 + 150.0 * i
        amp = 80.0 + 20.0 * i
        y = base + amp * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 5.0, size=length)
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"H{i + 1}",
                    "ds": np.arange(1, length + 1, dtype=np.int64),
                    "y": y,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
