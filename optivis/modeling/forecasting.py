"""Leakage-free time-series forecasting, rolling-origin CV (TimeSeriesSplit), and residual diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelCVMetrics:
    """Rolling-origin cross-validation performance for one forecasting model."""

    model_name: str
    rmse_mean: float
    rmse_std: float
    mae_mean: float
    mae_std: float
    mape_mean: float
    r2_mean: float
    fold_rmse: list[float]
    fold_mae: list[float]
    oof_indices: NDArray[np.int64]
    oof_predictions: NDArray[np.float64]


@dataclass
class ResidualDiagnostics:
    """Statistical diagnostic summary for out-of-sample forecast residuals."""

    residuals: NDArray[np.float64]
    mean: float
    std: float
    shapiro_stat: float
    shapiro_p: float
    lag1_autocorr: float
    ljung_box_q: float
    ljung_box_p: float
    max_lag: int


@dataclass
class ForecastBenchmarkResult:
    """End-to-end rolling-CV comparison, residual diagnostics, and multi-step forecast."""

    series_name: str
    index: pd.Index
    actual: NDArray[np.float64]
    metrics_table: pd.DataFrame
    models_cv: dict[str, ModelCVMetrics]
    best_model_name: str
    best_model: Any
    diagnostics: ResidualDiagnostics
    future_index: pd.Index
    future_mean: NDArray[np.float64]
    future_lower_95: NDArray[np.float64]
    future_upper_95: NDArray[np.float64]
    future_lower_80: NDArray[np.float64]
    future_upper_80: NDArray[np.float64]
    lags: tuple[int, ...]
    rolling_windows: tuple[int, ...]
    feature_names: list[str] = field(default_factory=list)


def create_lag_features(
    series: pd.Series | Sequence[float],
    *,
    lags: Sequence[int] = (1, 2, 3, 6),
    rolling_windows: Sequence[int] = (3, 6),
    include_time_index: bool = True,
    seasonal_period: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build strictly causal lag, rolling-mean/std, trend, and Fourier features (no look-ahead)."""
    s = pd.Series(series).astype(float).reset_index(drop=True)
    if s.size < max(max(lags, default=1), max(rolling_windows, default=1)) + 8:
        raise ValueError("Time series is too short for the requested lags and rolling windows.")

    feats: dict[str, pd.Series] = {}
    for lag in sorted(set(int(k) for k in lags)):
        if lag < 1:
            raise ValueError("All lags must be >= 1.")
        feats[f"lag_{lag}"] = s.shift(lag)

    shifted = s.shift(1)
    for win in sorted(set(int(w) for w in rolling_windows)):
        if win < 2:
            raise ValueError("All rolling windows must be >= 2.")
        feats[f"roll_mean_{win}"] = shifted.rolling(win).mean()
        feats[f"roll_std_{win}"] = shifted.rolling(win).std(ddof=0)

    t_idx = np.arange(s.size, dtype=float)
    if include_time_index:
        feats["time_idx"] = pd.Series(t_idx)
    if seasonal_period is not None and seasonal_period >= 2:
        p = float(seasonal_period)
        feats["sin_season"] = pd.Series(np.sin(2.0 * np.pi * t_idx / p))
        feats["cos_season"] = pd.Series(np.cos(2.0 * np.pi * t_idx / p))

    X_df = pd.DataFrame(feats)
    valid = X_df.notna().all(axis=1) & s.notna()
    return X_df.loc[valid].copy(), s.loc[valid].copy()


def _safe_mape(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    denom = np.where(np.abs(y_true) > 1e-8, np.abs(y_true), np.nan)
    vals = np.abs((y_true - y_pred) / denom) * 100.0
    valid = vals[np.isfinite(vals)]
    return float(np.mean(valid)) if valid.size > 0 else 0.0


def compute_residual_diagnostics(residuals: NDArray[np.float64], max_lag: int = 8) -> ResidualDiagnostics:
    """Compute normality (Shapiro-Wilk) and autocorrelation (Ljung-Box Q) tests on residuals."""
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 5:
        raise ValueError("Need at least 5 residuals for diagnostics.")

    r_centered = r - np.mean(r)
    denom = float(np.dot(r_centered, r_centered))
    effective_lag = min(int(max_lag), max(1, n // 4))

    acf_vals: list[float] = []
    for k in range(1, effective_lag + 1):
        if denom <= 1e-15:
            acf_vals.append(0.0)
        else:
            num = float(np.dot(r_centered[:-k], r_centered[k:]))
            acf_vals.append(num / denom)

    q_stat = float(n * (n + 2) * sum((rk**2) / max(1, n - (k + 1)) for k, rk in enumerate(acf_vals)))
    lb_p = float(stats.chi2.sf(q_stat, df=effective_lag))

    sample_for_shapiro = r[:5000] if n > 5000 else r
    if float(np.std(sample_for_shapiro)) <= 1e-12:
        sh_stat, sh_p = 1.0, 1.0
    else:
        sh_res = stats.shapiro(sample_for_shapiro)
        sh_stat, sh_p = float(sh_res.statistic), float(sh_res.pvalue)

    return ResidualDiagnostics(
        residuals=r,
        mean=float(np.mean(r)),
        std=float(np.std(r, ddof=1)) if n > 1 else 0.0,
        shapiro_stat=sh_stat,
        shapiro_p=sh_p,
        lag1_autocorr=float(acf_vals[0]) if acf_vals else 0.0,
        ljung_box_q=q_stat,
        ljung_box_p=lb_p,
        max_lag=effective_lag,
    )


def default_forecast_models(seed: int = 42) -> dict[str, Any]:
    """Return a diverse 4-model scikit-learn forecasting benchmark suite."""
    return {
        "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=8, random_state=seed),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.06, random_state=seed
        ),
        "Extra Trees": ExtraTreesRegressor(n_estimators=120, max_depth=8, random_state=seed),
    }


class TimeSeriesBenchmarker:
    """Leakage-free TimeSeriesSplit model benchmarker with recursive bootstrap forecasting."""

    def __init__(
        self,
        *,
        lags: Sequence[int] = (1, 2, 3, 6),
        rolling_windows: Sequence[int] = (3, 6),
        seasonal_period: int | None = None,
        n_splits: int = 5,
        horizon: int = 12,
        n_bootstrap: int = 250,
        seed: int = 42,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")
        self.lags = tuple(sorted(set(int(k) for k in lags)))
        self.rolling_windows = tuple(sorted(set(int(w) for w in rolling_windows)))
        self.seasonal_period = seasonal_period
        self.n_splits = int(n_splits)
        self.horizon = int(horizon)
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)

    def _build_single_feature_row(
        self,
        history: list[float],
        step_index: int,
        feature_names: list[str],
    ) -> NDArray[np.float64]:
        row: list[float] = []
        n = len(history)
        for col in feature_names:
            if col.startswith("lag_"):
                lag = int(col.split("_")[1])
                row.append(float(history[n - lag]))
            elif col.startswith("roll_mean_"):
                w = int(col.split("_")[2])
                row.append(float(np.mean(history[n - w : n])))
            elif col.startswith("roll_std_"):
                w = int(col.split("_")[2])
                row.append(float(np.std(history[n - w : n], ddof=0)))
            elif col == "time_idx":
                row.append(float(step_index))
            elif col == "sin_season" and self.seasonal_period:
                row.append(float(np.sin(2.0 * np.pi * step_index / float(self.seasonal_period))))
            elif col == "cos_season" and self.seasonal_period:
                row.append(float(np.cos(2.0 * np.pi * step_index / float(self.seasonal_period))))
            else:
                raise ValueError(f"Unsupported feature column '{col}'.")
        return np.asarray(row, dtype=float).reshape(1, -1)

    def benchmark(
        self,
        series: pd.Series | Sequence[float],
        *,
        models: Mapping[str, Any] | None = None,
        series_name: str | None = None,
    ) -> ForecastBenchmarkResult:
        """Run rolling TimeSeriesSplit CV across models, diagnose residuals, and forecast ahead."""
        if isinstance(series, pd.Series):
            orig_index = series.index
            name = series_name or str(series.name or "Target Series")
            values = series.astype(float).to_numpy()
        else:
            values = np.asarray(series, dtype=float).ravel()
            orig_index = pd.RangeIndex(start=0, stop=values.size, step=1)
            name = series_name or "Target Series"

        X_df, y_s = create_lag_features(
            values,
            lags=self.lags,
            rolling_windows=self.rolling_windows,
            include_time_index=True,
            seasonal_period=self.seasonal_period,
        )
        feature_names = list(X_df.columns)
        X_arr = X_df.to_numpy(dtype=float)
        y_arr = y_s.to_numpy(dtype=float)
        orig_positions = y_s.index.to_numpy(dtype=np.int64)

        model_map = dict(models) if models is not None else default_forecast_models(seed=self.seed)
        if not model_map:
            raise ValueError("models dictionary must contain at least one estimator.")

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        models_cv: dict[str, ModelCVMetrics] = {}
        rows: list[dict[str, object]] = []

        for m_name, estimator in model_map.items():
            fold_rmse: list[float] = []
            fold_mae: list[float] = []
            fold_mape: list[float] = []
            fold_r2: list[float] = []
            oof_idx_list: list[NDArray[np.int64]] = []
            oof_pred_list: list[NDArray[np.float64]] = []

            for tr_idx, va_idx in tscv.split(X_arr):
                est = clone(estimator)
                est.fit(X_arr[tr_idx], y_arr[tr_idx])
                preds = np.asarray(est.predict(X_arr[va_idx]), dtype=float)
                y_va = y_arr[va_idx]

                fold_rmse.append(float(np.sqrt(mean_squared_error(y_va, preds))))
                fold_mae.append(float(mean_absolute_error(y_va, preds)))
                fold_mape.append(_safe_mape(y_va, preds))
                fold_r2.append(float(r2_score(y_va, preds)) if np.std(y_va) > 1e-12 else 0.0)
                oof_idx_list.append(orig_positions[va_idx])
                oof_pred_list.append(preds)

            oof_indices = np.concatenate(oof_idx_list)
            oof_preds = np.concatenate(oof_pred_list)

            cv_obj = ModelCVMetrics(
                model_name=m_name,
                rmse_mean=float(np.mean(fold_rmse)),
                rmse_std=float(np.std(fold_rmse, ddof=1)) if len(fold_rmse) > 1 else 0.0,
                mae_mean=float(np.mean(fold_mae)),
                mae_std=float(np.std(fold_mae, ddof=1)) if len(fold_mae) > 1 else 0.0,
                mape_mean=float(np.mean(fold_mape)),
                r2_mean=float(np.mean(fold_r2)),
                fold_rmse=fold_rmse,
                fold_mae=fold_mae,
                oof_indices=oof_indices,
                oof_predictions=oof_preds,
            )
            models_cv[m_name] = cv_obj
            rows.append(
                {
                    "Model": m_name,
                    "RMSE": cv_obj.rmse_mean,
                    "RMSE_Std": cv_obj.rmse_std,
                    "MAE": cv_obj.mae_mean,
                    "MAPE (%)": cv_obj.mape_mean,
                    "R2": cv_obj.r2_mean,
                }
            )

        metrics_df = pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
        best_name = str(metrics_df.iloc[0]["Model"])
        best_cv = models_cv[best_name]

        # Residual diagnostics on leakage-free OOF predictions of the winning model
        oof_residuals = values[best_cv.oof_indices] - best_cv.oof_predictions
        diagnostics = compute_residual_diagnostics(oof_residuals)

        # Refit best model on full dataset for multi-step recursive forecasting
        best_model = clone(model_map[best_name])
        best_model.fit(X_arr, y_arr)

        # Point forecast
        hist_point = values.tolist()
        point_fc: list[float] = []
        base_t = values.size
        for h in range(self.horizon):
            x_row = self._build_single_feature_row(hist_point, base_t + h, feature_names)
            yhat = float(best_model.predict(x_row)[0])
            point_fc.append(yhat)
            hist_point.append(yhat)

        # Residual-bootstrap prediction intervals (captures error compounding across horizon)
        rng = np.random.default_rng(self.seed)
        centered_res = oof_residuals - np.mean(oof_residuals)
        boot_paths = np.zeros((self.n_bootstrap, self.horizon), dtype=float)
        for b in range(self.n_bootstrap):
            hist_b = values.tolist()
            shocks = rng.choice(centered_res, size=self.horizon, replace=True)
            for h in range(self.horizon):
                x_row = self._build_single_feature_row(hist_b, base_t + h, feature_names)
                pred_b = float(best_model.predict(x_row)[0]) + float(shocks[h])
                boot_paths[b, h] = pred_b
                hist_b.append(pred_b)

        # Build matching future index
        if isinstance(orig_index, pd.DatetimeIndex) and orig_index.size >= 2:
            inferred_freq = orig_index.freq or pd.infer_freq(orig_index)
            if inferred_freq is not None:
                future_idx = pd.date_range(orig_index[-1], periods=self.horizon + 1, freq=inferred_freq)[1:]
            else:
                step = orig_index[-1] - orig_index[-2]
                future_idx = pd.DatetimeIndex([orig_index[-1] + step * (h + 1) for h in range(self.horizon)])
        elif pd.api.types.is_numeric_dtype(orig_index) and orig_index.size >= 2:
            step_num = float(orig_index[-1] - orig_index[-2])
            future_idx = pd.Index([orig_index[-1] + step_num * (h + 1) for h in range(self.horizon)])
        else:
            future_idx = pd.RangeIndex(start=values.size, stop=values.size + self.horizon, step=1)

        return ForecastBenchmarkResult(
            series_name=name,
            index=orig_index,
            actual=values,
            metrics_table=metrics_df,
            models_cv=models_cv,
            best_model_name=best_name,
            best_model=best_model,
            diagnostics=diagnostics,
            future_index=future_idx,
            future_mean=np.asarray(point_fc, dtype=float),
            future_lower_95=np.percentile(boot_paths, 2.5, axis=0),
            future_upper_95=np.percentile(boot_paths, 97.5, axis=0),
            future_lower_80=np.percentile(boot_paths, 10.0, axis=0),
            future_upper_80=np.percentile(boot_paths, 90.0, axis=0),
            lags=self.lags,
            rolling_windows=self.rolling_windows,
            feature_names=feature_names,
        )
