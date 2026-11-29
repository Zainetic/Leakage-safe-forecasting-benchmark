"""Forecasting models: baselines, AutoARIMA, LightGBM direct, and Chronos-Bolt zero-shot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoARIMA

from src.features import build_direct_horizon_matrix
from src.validation import apply_split_conformal_cqr, compute_cqr_nonconformity_qhat

CHRONOS_MODEL_ID = "amazon/chronos-bolt-small"
CHRONOS_CONTEXT_LENGTH = 2048

CHRONOS_CONTAMINATION_AUDIT: dict[str, object] = {
    "model_id": CHRONOS_MODEL_ID,
    "huggingface_release_date": "2024-11-26",
    "paper": (
        "Chronos: Learning the Language of Time Series (Ansari et al., TMLR 2024, arXiv:2403.07815)"
    ),
    "documented_context_length": CHRONOS_CONTEXT_LENGTH,
    "documented_native_prediction_length": 64,
    "pretraining_corpus_summary": (
        "~100B observations combining public time-series datasets (Monash, M1/M3/M4/M5, "
        "Kaggle, energy/weather/retail datasets including Electricity and ERCOT Load) plus "
        "synthetic series (KernelSynth and TSMixup)."
    ),
    "rte_france_status": (
        "Temporally unseen for 2025-2026 evaluation origins (strictly postdates Nov 2024 "
        "release); domain-adjacent to public electricity load datasets in pretraining."
    ),
    "m4_hourly_status": (
        "CONTAMINATED / IN-DOMAIN: M4 (Hourly) is explicitly in Benchmark I (In-Domain) of "
        "the Chronos paper. Never report M4 Hourly as zero-shot."
    ),
}


@dataclass
class ForecastOutput:
    """Container for point forecasts and optional prediction intervals from a single origin."""

    model_name: str
    y_pred: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    y_lo_80: np.ndarray | None = None
    y_hi_80: np.ndarray | None = None


def predict_naive(y_train: np.ndarray, horizon: int) -> ForecastOutput:
    """Persistence baseline: repeats the last observed training value."""
    last_val = float(y_train[-1])
    return ForecastOutput(model_name="naive", y_pred=np.full(horizon, last_val, dtype=np.float64))


def predict_seasonal_naive(y_train: np.ndarray, horizon: int, season_length: int) -> ForecastOutput:
    """Seasonal naive baseline repeating the last `season_length` training values."""
    y = np.asarray(y_train, dtype=np.float64)
    if len(y) < season_length:
        raise ValueError(f"Training length {len(y)} < season_length {season_length}.")
    pattern = y[-season_length:]
    reps = int(np.ceil(horizon / season_length))
    preds = np.tile(pattern, reps)[:horizon]
    return ForecastOutput(model_name=f"seasonal_naive_{season_length}", y_pred=preds)


def _predict_statsforecast(
    train_df: pd.DataFrame,
    horizon: int,
    model_obj: Any,
    model_name: str,
    col_prefix: str,
    metadata: dict[str, Any],
    ds_col: str = "ds",
    y_col: str = "y",
    uid_col: str = "unique_id",
    include_80_intervals: bool = False,
) -> ForecastOutput:
    """Fit a StatsForecast model strictly on `train_df` and extract point + 80% intervals."""
    sf_df = train_df[[uid_col, ds_col, y_col]].copy()
    freq: str | int = "h" if pd.api.types.is_datetime64_any_dtype(sf_df[ds_col]) else 1
    sf = StatsForecast(models=[model_obj], freq=freq, n_jobs=1)
    sf.fit(sf_df)
    fc = sf.predict(h=horizon, level=[80]) if include_80_intervals else sf.predict(h=horizon)
    preds = fc[col_prefix].to_numpy(dtype=np.float64)
    lo_80 = fc[f"{col_prefix}-lo-80"].to_numpy(dtype=np.float64) if include_80_intervals else None
    hi_80 = fc[f"{col_prefix}-hi-80"].to_numpy(dtype=np.float64) if include_80_intervals else None
    return ForecastOutput(
        model_name=model_name,
        y_pred=preds,
        metadata={"train_len": len(sf_df), **metadata},
        y_lo_80=lo_80,
        y_hi_80=hi_80,
    )


def predict_auto_arima(
    train_df: pd.DataFrame,
    horizon: int,
    season_length: int = 24,
    ds_col: str = "ds",
    y_col: str = "y",
    uid_col: str = "unique_id",
    include_80_intervals: bool = False,
) -> ForecastOutput:
    """Fit statsforecast AutoARIMA strictly on `train_df` and forecast `horizon` steps."""
    model = AutoARIMA(
        season_length=season_length,
        max_p=2,
        max_q=2,
        max_P=1,
        max_Q=1,
        approximation=True,
        stepwise=True,
    )
    return _predict_statsforecast(
        train_df=train_df,
        horizon=horizon,
        model_obj=model,
        model_name="auto_arima",
        col_prefix="AutoARIMA",
        metadata={"season_length": season_length},
        ds_col=ds_col,
        y_col=y_col,
        uid_col=uid_col,
        include_80_intervals=include_80_intervals,
    )


def resolve_mstl_seasons(
    n_obs: int,
    requested: tuple[int, ...] = (24, 168),
) -> list[int]:
    """Return seasonal periods supported by series length (`n_obs >= 2 * period`)."""
    valid = [s for s in requested if n_obs >= 2 * s]
    return valid if valid else [min(requested)]


def predict_mstl(
    train_df: pd.DataFrame,
    horizon: int,
    season_lengths: tuple[int, ...] = (24, 168),
    ds_col: str = "ds",
    y_col: str = "y",
    uid_col: str = "unique_id",
    include_80_intervals: bool = False,
) -> ForecastOutput:
    """Fit multi-seasonal MSTL (24h + 168h) strictly on `train_df` and forecast `horizon` steps."""
    seasons = resolve_mstl_seasons(len(train_df), requested=season_lengths)
    model = MSTL(season_length=seasons)
    return _predict_statsforecast(
        train_df=train_df,
        horizon=horizon,
        model_obj=model,
        model_name="mstl",
        col_prefix="MSTL",
        metadata={"season_lengths": seasons},
        ds_col=ds_col,
        y_col=y_col,
        uid_col=uid_col,
        include_80_intervals=include_80_intervals,
    )


class LightGBMDirectForecaster:
    """Direct multi-horizon LightGBM with train-only scaler and inner time-based tuning."""

    PARAM_GRID: tuple[dict[str, Any], ...] = (
        {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 30, "n_estimators": 200},
        {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 50, "n_estimators": 300},
        {"learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20, "n_estimators": 350},
        {"learning_rate": 0.08, "num_leaves": 15, "min_child_samples": 40, "n_estimators": 200},
    )

    def __init__(
        self,
        horizon: int = 24,
        seed: int = 42,
        origin_stride: int = 6,
        inner_val_hours: int = 14 * 24,
        min_history: int = 168,
    ) -> None:
        self.horizon = horizon
        self.seed = seed
        self.origin_stride = origin_stride
        self.inner_val_hours = inner_val_hours
        self.min_history = min_history
        self.scaler_: StandardScaler | None = None
        self.model_: lgb.LGBMRegressor | None = None
        self.best_params_: dict[str, Any] = {}
        self.feature_names_: list[str] = []
        self.scaler_fit_max_ds_: object = None
        self.inner_importance_: dict[str, float] = {}

    def _select_training_origins(self, start_idx: int, end_idx: int) -> np.ndarray:
        """Select valid origin indices `i` such that `[i - min_history, i + horizon]` is inside."""
        max_origin = end_idx - self.horizon - 1
        min_origin = max(start_idx, self.min_history)
        if max_origin < min_origin:
            raise ValueError(
                f"Insufficient training window [{start_idx}, {end_idx}) for horizon {self.horizon}."
            )
        return np.arange(min_origin, max_origin + 1, self.origin_stride, dtype=np.int64)

    def _tune_and_prepare(
        self,
        train_df: pd.DataFrame,
        objective: str,
        ds_col: str,
        y_col: str,
        alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], float]:
        """Tune strictly on an inner chronological tail split and build train-only scaled arrays.

        Note: tree splits do not require feature scaling, but fitting `StandardScaler`
        strictly on training origins enforces and exposes explicit scaler-isolation state
        (`scaler_`, `scaler_fit_max_ds_`) verified by adversarial leakage tests.
        """
        df = train_df.reset_index(drop=True)
        n_train = len(df)
        val_len = min(self.inner_val_hours, max(self.horizon + 24, n_train // 6))
        split_idx = n_train - val_len
        if split_idx - self.min_history < self.horizon + 24:
            raise ValueError("Training window too short for inner chronological validation split.")

        # Inner split: strictly inner_train (< split_idx) vs inner_val (>= split_idx)
        inner_train_df = df.iloc[:split_idx].reset_index(drop=True)
        inner_train_origins = self._select_training_origins(self.min_history, len(inner_train_df))
        x_itr, y_itr, _ = build_direct_horizon_matrix(
            inner_train_df,
            self.horizon,
            inner_train_origins,
            include_targets=True,
            ds_col=ds_col,
            y_col=y_col,
        )

        # Validation origins lie within [split_idx, n_train - horizon)
        inner_val_origins = np.arange(
            split_idx, n_train - self.horizon, max(self.horizon, 24), dtype=np.int64
        )
        if len(inner_val_origins) == 0:
            inner_val_origins = np.array([split_idx], dtype=np.int64)
        x_ival, y_ival, _ = build_direct_horizon_matrix(
            df, self.horizon, inner_val_origins, include_targets=True, ds_col=ds_col, y_col=y_col
        )

        inner_scaler = StandardScaler()
        x_itr_scaled = inner_scaler.fit_transform(x_itr.to_numpy(dtype=np.float64))
        x_ival_scaled = inner_scaler.transform(x_ival.to_numpy(dtype=np.float64))

        best_mae = float("inf")
        best_cfg: dict[str, Any] = dict(self.PARAM_GRID[0])
        best_inner_reg: lgb.LGBMRegressor | None = None
        base_kwargs: dict[str, Any] = {
            "objective": objective,
            "random_state": self.seed,
            "n_jobs": 1,
            "verbose": -1,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
        }
        if alpha is not None:
            base_kwargs["alpha"] = alpha

        for cfg in self.PARAM_GRID:
            reg = lgb.LGBMRegressor(**base_kwargs, **cfg)
            reg.fit(x_itr_scaled, y_itr)
            preds_val = reg.predict(x_ival_scaled)
            val_mae = float(np.mean(np.abs(y_ival - preds_val)))
            if val_mae < best_mae:
                best_mae = val_mae
                best_cfg = dict(cfg)
                best_inner_reg = reg

        # Refit final scaler strictly on outer `train_df`
        full_origins = self._select_training_origins(self.min_history, n_train)
        x_full, y_full, _ = build_direct_horizon_matrix(
            df, self.horizon, full_origins, include_targets=True, ds_col=ds_col, y_col=y_col
        )
        self.feature_names_ = list(x_full.columns)
        if best_inner_reg is not None:
            # Permutation importance strictly on the held-out inner tail (zero test leakage)
            perm = permutation_importance(
                best_inner_reg,
                x_ival_scaled,
                y_ival,
                scoring="neg_mean_absolute_error",
                n_repeats=5,
                random_state=self.seed,
                n_jobs=1,
            )
            self.inner_importance_ = {
                col: float(imp)
                for col, imp in zip(self.feature_names_, perm.importances_mean, strict=True)
            }
        self.scaler_ = StandardScaler()
        x_full_scaled = self.scaler_.fit_transform(x_full.to_numpy(dtype=np.float64))
        self.scaler_fit_max_ds_ = df[ds_col].iloc[-1]
        self.best_params_ = best_cfg

        forecast_origin = np.array([n_train - 1], dtype=np.int64)
        x_test, _, _ = build_direct_horizon_matrix(
            df, self.horizon, forecast_origin, include_targets=False, ds_col=ds_col, y_col=y_col
        )
        x_test_scaled = self.scaler_.transform(x_test.to_numpy(dtype=np.float64))
        return x_full_scaled, y_full, x_test_scaled, best_cfg, best_mae

    def fit_and_predict(
        self,
        train_df: pd.DataFrame,
        ds_col: str = "ds",
        y_col: str = "y",
    ) -> ForecastOutput:
        """Tune via inner chronological split inside `train_df`, refit, and predict."""
        x_full_scaled, y_full, x_test_scaled, best_cfg, best_mae = self._tune_and_prepare(
            train_df=train_df, objective="regression", ds_col=ds_col, y_col=y_col
        )
        self.model_ = lgb.LGBMRegressor(
            objective="regression",
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
            subsample=0.85,
            colsample_bytree=0.85,
            **best_cfg,
        )
        self.model_.fit(x_full_scaled, y_full)
        y_pred = self.model_.predict(x_test_scaled).astype(np.float64)

        return ForecastOutput(
            model_name="lightgbm_direct",
            y_pred=y_pred,
            metadata={
                "best_params": best_cfg,
                "inner_val_mae": best_mae,
                "n_train_rows": int(len(x_full_scaled)),
                "scaler_fit_max_ds": str(self.scaler_fit_max_ds_),
                "inner_importance": dict(self.inner_importance_),
            },
        )

    def _fit_quantile_bundle(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        best_cfg: dict[str, Any],
    ) -> dict[float, lgb.LGBMRegressor]:
        """Train quantile regressors for q in {0.10, 0.50, 0.90}."""
        regs: dict[float, lgb.LGBMRegressor] = {}
        for q in (0.10, 0.50, 0.90):
            reg = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                random_state=self.seed,
                n_jobs=1,
                verbose=-1,
                subsample=0.85,
                colsample_bytree=0.85,
                **best_cfg,
            )
            reg.fit(x_train, y_train)
            regs[q] = reg
        return regs

    @staticmethod
    def _predict_quantile_bundle(
        regs: dict[float, lgb.LGBMRegressor],
        x_scaled: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict non-crossing (q10, q50, q90) arrays."""
        preds = [regs[q].predict(x_scaled).astype(np.float64) for q in (0.10, 0.50, 0.90)]
        stacked = np.sort(np.vstack(preds), axis=0)
        return stacked[0], stacked[1], stacked[2]

    def fit_and_predict_quantiles(
        self,
        train_df: pd.DataFrame,
        ds_col: str = "ds",
        y_col: str = "y",
    ) -> ForecastOutput:
        """Fit train-only LightGBM quantile models (0.10, 0.50, 0.90) for 80% intervals."""
        x_full_scaled, y_full, x_test_scaled, best_cfg, best_mae = self._tune_and_prepare(
            train_df=train_df, objective="quantile", alpha=0.5, ds_col=ds_col, y_col=y_col
        )
        regs = self._fit_quantile_bundle(x_full_scaled, y_full, best_cfg)
        lo_80, med, hi_80 = self._predict_quantile_bundle(regs, x_test_scaled)
        return ForecastOutput(
            model_name="lightgbm_quantile",
            y_pred=med,
            metadata={
                "best_params": best_cfg,
                "inner_val_mae": best_mae,
                "n_train_rows": int(len(x_full_scaled)),
                "scaler_fit_max_ds": str(self.scaler_fit_max_ds_),
            },
            y_lo_80=lo_80,
            y_hi_80=hi_80,
        )

    def fit_and_predict_quantiles_cqr(
        self,
        train_df: pd.DataFrame,
        cal_windows: int = 14,
        alpha: float = 0.20,
        ds_col: str = "ds",
        y_col: str = "y",
    ) -> ForecastOutput:
        """Fit Split-CQR calibrated LightGBM quantile intervals using strictly train-tail data."""
        df = train_df.reset_index(drop=True)
        n_train = len(df)
        cal_len = min(
            cal_windows * self.horizon + self.horizon, max(self.horizon * 3, n_train // 8)
        )
        cal_split_idx = n_train - cal_len
        proper_train = df.iloc[:cal_split_idx].reset_index(drop=True)

        x_prop_scaled, y_prop, _, best_cfg, best_mae = self._tune_and_prepare(
            train_df=proper_train, objective="quantile", alpha=0.5, ds_col=ds_col, y_col=y_col
        )
        assert self.scaler_ is not None
        regs = self._fit_quantile_bundle(x_prop_scaled, y_prop, best_cfg)

        # Evaluate strictly held-out trailing calibration windows within train_df (< n_train)
        cal_origins = np.arange(cal_split_idx, n_train - self.horizon, self.horizon, dtype=np.int64)
        if len(cal_origins) == 0:
            cal_origins = np.array([cal_split_idx], dtype=np.int64)
        x_cal, y_cal, _ = build_direct_horizon_matrix(
            df, self.horizon, cal_origins, include_targets=True, ds_col=ds_col, y_col=y_col
        )
        assert y_cal is not None
        x_cal_scaled = self.scaler_.transform(x_cal.to_numpy(dtype=np.float64))
        cal_lo, _, cal_hi = self._predict_quantile_bundle(regs, x_cal_scaled)
        q_hat = compute_cqr_nonconformity_qhat(y_cal, cal_lo, cal_hi, alpha=alpha)

        # Predict at forecast origin `n_train - 1` and apply finite-sample conformal margin `q_hat`
        x_test, _, _ = build_direct_horizon_matrix(
            df,
            self.horizon,
            np.array([n_train - 1], dtype=np.int64),
            include_targets=False,
            ds_col=ds_col,
            y_col=y_col,
        )
        x_test_scaled = self.scaler_.transform(x_test.to_numpy(dtype=np.float64))
        raw_lo, med, raw_hi = self._predict_quantile_bundle(regs, x_test_scaled)
        cal_test_lo, cal_test_hi = apply_split_conformal_cqr(raw_lo, raw_hi, q_hat)

        return ForecastOutput(
            model_name="lightgbm_cqr",
            y_pred=med,
            metadata={
                "best_params": best_cfg,
                "inner_val_mae": best_mae,
                "cqr_qhat": q_hat,
                "cal_points": int(len(y_cal)),
                "proper_train_rows": int(len(x_prop_scaled)),
            },
            y_lo_80=cal_test_lo,
            y_hi_80=cal_test_hi,
        )


class ChronosBoltZeroShotForecaster:
    """Zero-shot wrapper for `amazon/chronos-bolt-small` with fixed context length."""

    def __init__(
        self,
        model_id: str = CHRONOS_MODEL_ID,
        context_length: int = CHRONOS_CONTEXT_LENGTH,
        batch_size: int = 32,
        device: str = "cpu",
    ) -> None:
        self.model_id = model_id
        self.context_length = context_length
        self.batch_size = batch_size
        self.device = device
        self._pipeline: BaseChronosPipeline | None = None

    def _get_pipeline(self) -> BaseChronosPipeline:
        if self._pipeline is None:
            self._pipeline = BaseChronosPipeline.from_pretrained(
                self.model_id,
                device_map=self.device,
                dtype=torch.float32,
            )
        return self._pipeline

    def predict_batch(
        self,
        contexts: list[np.ndarray],
        horizon: int,
    ) -> list[ForecastOutput]:
        """Run batched zero-shot median (0.5 quantile) forecasts using fixed context length."""
        pipe = self._get_pipeline()
        outputs: list[ForecastOutput] = []

        for start in range(0, len(contexts), self.batch_size):
            batch_np = contexts[start : start + self.batch_size]
            tensors = [
                torch.tensor(np.asarray(arr[-self.context_length :], dtype=np.float32))
                for arr in batch_np
            ]
            # predict_quantiles returns (quantiles [B, H, Q], mean [B, H]); index 4 is 0.5 median
            quantiles, _ = pipe.predict_quantiles(
                inputs=tensors,
                prediction_length=horizon,
                quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            )
            q_np = quantiles.cpu().numpy().astype(np.float64)
            for idx in range(len(batch_np)):
                ctx_used = min(len(batch_np[idx]), self.context_length)
                outputs.append(
                    ForecastOutput(
                        model_name="chronos_bolt_small",
                        y_pred=q_np[idx, :, 4],
                        metadata={
                            "model_id": self.model_id,
                            "context_length_used": ctx_used,
                            "quantile": 0.5,
                        },
                        y_lo_80=q_np[idx, :, 0],
                        y_hi_80=q_np[idx, :, 8],
                    )
                )
        return outputs

    def predict_single(self, y_train: np.ndarray, horizon: int) -> ForecastOutput:
        """Convenience wrapper for forecasting a single series."""
        return self.predict_batch([y_train], horizon=horizon)[0]
