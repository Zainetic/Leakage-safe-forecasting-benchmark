"""Forecasting models: baselines, AutoARIMA, LightGBM direct, and Chronos-Bolt zero-shot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from sklearn.preprocessing import StandardScaler
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

from src.features import build_direct_horizon_matrix

CHRONOS_MODEL_ID = "amazon/chronos-bolt-small"
CHRONOS_CONTEXT_LENGTH = 2048

CHRONOS_CONTAMINATION_AUDIT: dict[str, object] = {
    "model_id": CHRONOS_MODEL_ID,
    "huggingface_release_date": "2024-11-26",
    "paper": (
        "Chronos: Learning the Language of Time Series "
        "(Ansari et al., TMLR 2024, arXiv:2403.07815)"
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
    sf_df = train_df[[uid_col, ds_col, y_col]].copy()
    freq: str | int = "h" if pd.api.types.is_datetime64_any_dtype(sf_df[ds_col]) else 1
    model = AutoARIMA(
        season_length=season_length,
        max_p=2,
        max_q=2,
        max_P=1,
        max_Q=1,
        approximation=True,
        stepwise=True,
    )
    sf = StatsForecast(models=[model], freq=freq, n_jobs=1)
    sf.fit(sf_df)
    fc = sf.predict(h=horizon, level=[80]) if include_80_intervals else sf.predict(h=horizon)
    preds = fc["AutoARIMA"].to_numpy(dtype=np.float64)
    lo_80 = fc["AutoARIMA-lo-80"].to_numpy(dtype=np.float64) if include_80_intervals else None
    hi_80 = fc["AutoARIMA-hi-80"].to_numpy(dtype=np.float64) if include_80_intervals else None
    return ForecastOutput(
        model_name="auto_arima",
        y_pred=preds,
        metadata={"season_length": season_length, "train_len": len(sf_df)},
        y_lo_80=lo_80,
        y_hi_80=hi_80,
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

    def _select_training_origins(self, start_idx: int, end_idx: int) -> np.ndarray:
        """Select valid origin indices `i` such that `[i - min_history, i + horizon]` is inside."""
        max_origin = end_idx - self.horizon - 1
        min_origin = max(start_idx, self.min_history)
        if max_origin < min_origin:
            raise ValueError(
                f"Insufficient training window [{start_idx}, {end_idx}) for horizon {self.horizon}."
            )
        return np.arange(min_origin, max_origin + 1, self.origin_stride, dtype=np.int64)

    def fit_and_predict(
        self,
        train_df: pd.DataFrame,
        ds_col: str = "ds",
        y_col: str = "y",
    ) -> ForecastOutput:
        """Tune via inner chronological split inside `train_df`, refit, and predict."""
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
            inner_train_df, self.horizon, inner_train_origins, include_targets=True,
            ds_col=ds_col, y_col=y_col,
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

        # Fit inner scaler strictly on inner_train
        inner_scaler = StandardScaler()
        x_itr_scaled = inner_scaler.fit_transform(x_itr.to_numpy(dtype=np.float64))
        x_ival_scaled = inner_scaler.transform(x_ival.to_numpy(dtype=np.float64))

        best_mae = float("inf")
        best_cfg: dict[str, Any] = dict(self.PARAM_GRID[0])
        for cfg in self.PARAM_GRID:
            reg = lgb.LGBMRegressor(
                objective="regression",
                random_state=self.seed,
                n_jobs=1,
                verbose=-1,
                subsample=0.85,
                colsample_bytree=0.85,
                **cfg,
            )
            reg.fit(x_itr_scaled, y_itr)
            preds_val = reg.predict(x_ival_scaled)
            val_mae = float(np.mean(np.abs(y_ival - preds_val)))
            if val_mae < best_mae:
                best_mae = val_mae
                best_cfg = dict(cfg)

        # Refit final scaler and model strictly on outer `train_df`
        full_origins = self._select_training_origins(self.min_history, n_train)
        x_full, y_full, _ = build_direct_horizon_matrix(
            df, self.horizon, full_origins, include_targets=True, ds_col=ds_col, y_col=y_col
        )
        self.feature_names_ = list(x_full.columns)
        self.scaler_ = StandardScaler()
        x_full_scaled = self.scaler_.fit_transform(x_full.to_numpy(dtype=np.float64))
        self.scaler_fit_max_ds_ = df[ds_col].iloc[-1]

        self.best_params_ = best_cfg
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

        # Predict strictly from the last observed training row (`n_train - 1`)
        forecast_origin = np.array([n_train - 1], dtype=np.int64)
        x_test, _, _ = build_direct_horizon_matrix(
            df, self.horizon, forecast_origin, include_targets=False, ds_col=ds_col, y_col=y_col
        )
        x_test_scaled = self.scaler_.transform(x_test.to_numpy(dtype=np.float64))
        y_pred = self.model_.predict(x_test_scaled).astype(np.float64)

        return ForecastOutput(
            model_name="lightgbm_direct",
            y_pred=y_pred,
            metadata={
                "best_params": best_cfg,
                "inner_val_mae": best_mae,
                "n_train_rows": int(len(x_full)),
                "scaler_fit_max_ds": str(self.scaler_fit_max_ds_),
            },
        )

    def fit_and_predict_quantiles(
        self,
        train_df: pd.DataFrame,
        ds_col: str = "ds",
        y_col: str = "y",
    ) -> ForecastOutput:
        """Fit train-only LightGBM quantile models (0.10, 0.50, 0.90) for 80% intervals."""
        df = train_df.reset_index(drop=True)
        n_train = len(df)
        val_len = min(self.inner_val_hours, max(self.horizon + 24, n_train // 6))
        split_idx = n_train - val_len
        if split_idx - self.min_history < self.horizon + 24:
            raise ValueError("Training window too short for inner chronological validation split.")

        # Select hyperparameters strictly on inner chronological split using q=0.50 pinball loss
        inner_train_df = df.iloc[:split_idx].reset_index(drop=True)
        inner_train_origins = self._select_training_origins(self.min_history, len(inner_train_df))
        x_itr, y_itr, _ = build_direct_horizon_matrix(
            inner_train_df, self.horizon, inner_train_origins, include_targets=True,
            ds_col=ds_col, y_col=y_col,
        )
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
        for cfg in self.PARAM_GRID:
            reg = lgb.LGBMRegressor(
                objective="quantile",
                alpha=0.5,
                random_state=self.seed,
                n_jobs=1,
                verbose=-1,
                subsample=0.85,
                colsample_bytree=0.85,
                **cfg,
            )
            reg.fit(x_itr_scaled, y_itr)
            val_mae = float(np.mean(np.abs(y_ival - reg.predict(x_ival_scaled))))
            if val_mae < best_mae:
                best_mae = val_mae
                best_cfg = dict(cfg)

        full_origins = self._select_training_origins(self.min_history, n_train)
        x_full, y_full, _ = build_direct_horizon_matrix(
            df, self.horizon, full_origins, include_targets=True, ds_col=ds_col, y_col=y_col
        )
        self.feature_names_ = list(x_full.columns)
        self.scaler_ = StandardScaler()
        x_full_scaled = self.scaler_.fit_transform(x_full.to_numpy(dtype=np.float64))
        self.scaler_fit_max_ds_ = df[ds_col].iloc[-1]
        self.best_params_ = best_cfg

        x_test, _, _ = build_direct_horizon_matrix(
            df,
            self.horizon,
            np.array([n_train - 1], dtype=np.int64),
            include_targets=False,
            ds_col=ds_col,
            y_col=y_col,
        )
        x_test_scaled = self.scaler_.transform(x_test.to_numpy(dtype=np.float64))

        q_preds: dict[float, np.ndarray] = {}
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
            reg.fit(x_full_scaled, y_full)
            q_preds[q] = reg.predict(x_test_scaled).astype(np.float64)

        # Enforce non-crossing quantile ordering (lo <= med <= hi)
        stacked = np.sort(np.vstack([q_preds[0.10], q_preds[0.50], q_preds[0.90]]), axis=0)
        return ForecastOutput(
            model_name="lightgbm_quantile",
            y_pred=stacked[1],
            metadata={"best_params": best_cfg, "scaler_fit_max_ds": str(self.scaler_fit_max_ds_)},
            y_lo_80=stacked[0],
            y_hi_80=stacked[2],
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
