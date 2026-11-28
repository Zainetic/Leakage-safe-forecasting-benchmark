"""Smoke tests for Phase 0 repository setup."""

from pathlib import Path


def test_repo_layout_exists() -> None:
    """Verify core directories and design doc exist."""
    root = Path(__file__).resolve().parent.parent
    for rel in ("src", "tests", "scripts", "results", "docs/DESIGN.md", "requirements.txt"):
        assert (root / rel).exists(), f"Missing required path: {rel}"


def test_core_dependencies_importable() -> None:
    """Verify pinned forecasting and tracking libraries import cleanly."""
    import chronos  # noqa: F401
    import datasetsforecast  # noqa: F401
    import holidays  # noqa: F401
    import lightgbm  # noqa: F401
    import mlflow  # noqa: F401
    import statsforecast  # noqa: F401
    import torch  # noqa: F401
