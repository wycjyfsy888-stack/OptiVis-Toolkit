"""Multidimensional normalization and criterion direction standardization."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

ScalingMethod = Literal["minmax", "zscore", "robust", "vector", "maxabs"]
IndicatorDirection = Literal["positive", "negative", "target", "interval"]


def positivize_series(
    series: pd.Series,
    direction: IndicatorDirection = "positive",
    target: float | None = None,
    interval: tuple[float, float] | None = None,
) -> pd.Series:
    """Convert cost, target-type, or interval-type indicators into benefit-type (higher is better).

    This transformation is a staple preprocessing step in MCM/ICM evaluation models
    (e.g., Entropy-TOPSIS and Grey Relational Analysis).
    """
    x = series.astype(float)
    if direction == "positive":
        return x.copy()
    if direction == "negative":
        return float(x.max()) - x
    if direction == "target":
        if target is None:
            raise ValueError("`target` must be provided when direction='target'.")
        diff = (x - target).abs()
        max_diff = float(diff.max())
        if max_diff == 0.0:
            return pd.Series(1.0, index=series.index)
        return 1.0 - diff / max_diff
    if direction == "interval":
        if interval is None or interval[0] > interval[1]:
            raise ValueError("Valid `interval=(a, b)` with a <= b must be provided.")
        a, b = interval
        m = max(a - float(x.min()), float(x.max()) - b)
        if m <= 0.0:
            return pd.Series(1.0, index=series.index)
        out = pd.Series(1.0, index=series.index, dtype=float)
        below = x < a
        above = x > b
        out.loc[below] = 1.0 - (a - x.loc[below]) / m
        out.loc[above] = 1.0 - (x.loc[above] - b) / m
        return out
    raise ValueError(f"Unsupported indicator direction: {direction}")


class MultiDimScaler:
    """Multidimensional numeric feature scaler with optional criterion direction alignment.

    Parameters
    ----------
    method:
        Normalization scheme:
        - ``"minmax"``: scales to ``feature_range`` (default ``(0, 1)``)
        - ``"zscore"``: zero mean, unit variance
        - ``"robust"``: median-centered, IQR-scaled
        - ``"vector"``: L2 column norm (commonly used in TOPSIS)
        - ``"maxabs"``: scaled by maximum absolute value
    feature_range:
        Target ``(min, max)`` range when ``method="minmax"``.
    directions:
        Optional mapping from column name to ``"positive"`` or ``"negative"`` so cost
        indicators are oriented positively before scaling.
    """

    def __init__(
        self,
        method: ScalingMethod = "minmax",
        feature_range: tuple[float, float] = (0.0, 1.0),
        directions: dict[str, IndicatorDirection] | None = None,
    ) -> None:
        valid: tuple[str, ...] = ("minmax", "zscore", "robust", "vector", "maxabs")
        if method not in valid:
            raise ValueError(f"Unsupported scaling method '{method}'. Choose from {valid}.")
        self.method: ScalingMethod = method
        self.feature_range = feature_range
        self.directions = directions or {}

        self._columns: list[str] = []
        self._params: dict[str, dict[str, float]] = {}

    def fit(self, data: pd.DataFrame, columns: list[str] | None = None) -> MultiDimScaler:
        """Compute scaling parameters for each numeric column."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("MultiDimScaler expects a pandas DataFrame.")

        self._columns = (
            [c for c in columns if c in data.columns]
            if columns is not None
            else data.select_dtypes(include=[np.number]).columns.tolist()
        )
        self._params = {}

        for col in self._columns:
            s = data[col].astype(float)
            direction = self.directions.get(col, "positive")
            orig_max = float(s.max())
            if direction == "negative":
                s = orig_max - s

            self._params[col] = {
                "orig_max": orig_max,
                "min": float(s.min()),
                "max": float(s.max()),
                "mean": float(s.mean()),
                "std": float(s.std(ddof=0)),
                "median": float(s.median()),
                "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
                "l2": float(np.sqrt(np.sum(np.square(s.to_numpy(dtype=float))))),
                "maxabs": float(s.abs().max()),
            }
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply learned scaling transformation to ``data``."""
        if not self._params:
            raise RuntimeError("MultiDimScaler must be fitted before calling transform().")

        out = data.copy()
        lo, hi = self.feature_range
        span_target = hi - lo

        for col in self._columns:
            if col not in out.columns:
                continue
            p = self._params[col]
            s = out[col].astype(float)
            if self.directions.get(col, "positive") == "negative":
                s = p["orig_max"] - s

            if self.method == "minmax":
                denom = p["max"] - p["min"]
                scaled = (s - p["min"]) / denom * span_target + lo if denom > 0 else pd.Series(lo, index=s.index)
            elif self.method == "zscore":
                scaled = (s - p["mean"]) / p["std"] if p["std"] > 0 else pd.Series(0.0, index=s.index)
            elif self.method == "robust":
                scaled = (s - p["median"]) / p["iqr"] if p["iqr"] > 0 else pd.Series(0.0, index=s.index)
            elif self.method == "vector":
                scaled = s / p["l2"] if p["l2"] > 0 else pd.Series(0.0, index=s.index)
            elif self.method == "maxabs":
                scaled = s / p["maxabs"] if p["maxabs"] > 0 else pd.Series(0.0, index=s.index)
            else:
                raise ValueError(f"Unsupported scaling method '{self.method}'.")

            out[col] = scaled
        return out

    def fit_transform(self, data: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        """Fit scaler and return transformed DataFrame."""
        return self.fit(data, columns=columns).transform(data)
