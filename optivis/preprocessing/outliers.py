"""Outlier detection and remediation (IQR, Z-score / Modified Z-score, Isolation Forest)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

OutlierMethod = Literal["iqr", "zscore", "modified_zscore", "isolation_forest"]
OutlierAction = Literal["none", "clip", "drop", "nan", "median"]


@dataclass
class OutlierDetectionResult:
    """Structured result from outlier detection."""

    method: OutlierMethod
    row_mask: pd.Series
    cell_mask: pd.DataFrame | None
    anomaly_scores: pd.Series
    outlier_indices: list[int | str]
    outlier_count: int
    outlier_rate: float
    per_feature_counts: dict[str, int]


class OutlierDetector:
    """Detect and handle anomalies in multivariate numeric tabular datasets.

    Parameters
    ----------
    method:
        Detection algorithm: ``"iqr"``, ``"zscore"``, ``"modified_zscore"``, or
        ``"isolation_forest"``.
    threshold:
        Multiplier for IQR (default ``1.5``) or Z-score cutoff (default ``3.0``).
        Ignored when ``method="isolation_forest"``.
    contamination:
        Expected proportion of anomalies for Isolation Forest (float in (0, 0.5] or ``"auto"``).
    min_outlier_features:
        For feature-wise methods (IQR / Z-score), minimum number of features that must
        exceed thresholds for a row to be flagged as an outlier.
    random_state:
        Random seed for Isolation Forest.
    """

    def __init__(
        self,
        method: OutlierMethod = "iqr",
        threshold: float | None = None,
        contamination: float | Literal["auto"] = 0.05,
        min_outlier_features: int = 1,
        random_state: int = 42,
    ) -> None:
        valid: tuple[str, ...] = ("iqr", "zscore", "modified_zscore", "isolation_forest")
        if method not in valid:
            raise ValueError(f"Unsupported outlier detection method '{method}'. Choose from {valid}.")
        self.method: OutlierMethod = method
        if threshold is None:
            self.threshold = 1.5 if method == "iqr" else 3.0
        else:
            self.threshold = float(threshold)
        self.contamination = contamination
        self.min_outlier_features = max(1, int(min_outlier_features))
        self.random_state = random_state

        self._bounds: dict[str, tuple[float, float]] = {}
        self._medians: dict[str, float] = {}

    def detect(
        self,
        data: pd.DataFrame,
        columns: list[str] | None = None,
    ) -> OutlierDetectionResult:
        """Detect outliers across numeric columns of ``data``."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("OutlierDetector expects a pandas DataFrame.")
        if data.empty:
            raise ValueError("Cannot detect outliers in an empty DataFrame.")

        num_cols = (
            [c for c in columns if c in data.columns]
            if columns is not None
            else data.select_dtypes(include=[np.number]).columns.tolist()
        )
        if not num_cols:
            raise ValueError("No numeric columns available for outlier detection.")

        sub = data[num_cols].astype(float)
        self._bounds = {}
        self._medians = {col: float(sub[col].median()) for col in num_cols}

        if self.method == "iqr":
            cell_mask = pd.DataFrame(False, index=data.index, columns=num_cols)
            score_df = pd.DataFrame(0.0, index=data.index, columns=num_cols)
            for col in num_cols:
                q1 = float(sub[col].quantile(0.25))
                q3 = float(sub[col].quantile(0.75))
                iqr = q3 - q1
                low = q1 - self.threshold * iqr
                high = q3 + self.threshold * iqr
                self._bounds[col] = (low, high)
                if iqr > 0:
                    cell_mask[col] = (sub[col] < low) | (sub[col] > high)
                    dist = np.maximum(0.0, np.maximum(low - sub[col], sub[col] - high))
                    score_df[col] = dist / iqr
            row_mask = cell_mask.sum(axis=1) >= self.min_outlier_features
            anomaly_scores = score_df.max(axis=1).fillna(0.0)
            per_feature_counts = {col: int(cell_mask[col].sum()) for col in num_cols}

        elif self.method == "zscore":
            cell_mask = pd.DataFrame(False, index=data.index, columns=num_cols)
            score_df = pd.DataFrame(0.0, index=data.index, columns=num_cols)
            for col in num_cols:
                mean = float(sub[col].mean())
                std = float(sub[col].std(ddof=0))
                if std > 0:
                    z = (sub[col] - mean).abs() / std
                    cell_mask[col] = z > self.threshold
                    score_df[col] = z
                    self._bounds[col] = (
                        mean - self.threshold * std,
                        mean + self.threshold * std,
                    )
                else:
                    self._bounds[col] = (mean, mean)
            row_mask = cell_mask.sum(axis=1) >= self.min_outlier_features
            anomaly_scores = score_df.max(axis=1).fillna(0.0)
            per_feature_counts = {col: int(cell_mask[col].sum()) for col in num_cols}

        elif self.method == "modified_zscore":
            cell_mask = pd.DataFrame(False, index=data.index, columns=num_cols)
            score_df = pd.DataFrame(0.0, index=data.index, columns=num_cols)
            for col in num_cols:
                med = float(sub[col].median())
                mad = float((sub[col] - med).abs().median())
                if mad > 0:
                    mz = 0.6745 * (sub[col] - med).abs() / mad
                    cell_mask[col] = mz > self.threshold
                    score_df[col] = mz
                    delta = self.threshold * mad / 0.6745
                    self._bounds[col] = (med - delta, med + delta)
                else:
                    self._bounds[col] = (med, med)
            row_mask = cell_mask.sum(axis=1) >= self.min_outlier_features
            anomaly_scores = score_df.max(axis=1).fillna(0.0)
            per_feature_counts = {col: int(cell_mask[col].sum()) for col in num_cols}

        else:  # isolation_forest
            filled = sub.fillna(sub.median())
            iso = IsolationForest(
                contamination=self.contamination,
                random_state=self.random_state,
            )
            preds = iso.fit_predict(filled)
            # Negative decision_function means more anomalous -> invert so larger = more anomalous
            raw_scores = -iso.decision_function(filled)
            row_mask = pd.Series(preds == -1, index=data.index)
            anomaly_scores = pd.Series(raw_scores, index=data.index, name="anomaly_score")
            cell_mask = None
            per_feature_counts = {}
            for col in num_cols:
                q1 = float(sub[col].quantile(0.01))
                q99 = float(sub[col].quantile(0.99))
                self._bounds[col] = (q1, q99)

        outlier_indices = data.index[row_mask].tolist()
        outlier_count = int(row_mask.sum())
        return OutlierDetectionResult(
            method=self.method,
            row_mask=row_mask,
            cell_mask=cell_mask,
            anomaly_scores=anomaly_scores,
            outlier_indices=outlier_indices,
            outlier_count=outlier_count,
            outlier_rate=outlier_count / max(len(data), 1),
            per_feature_counts=per_feature_counts,
        )

    def handle(
        self,
        data: pd.DataFrame,
        result: OutlierDetectionResult | None = None,
        action: OutlierAction = "clip",
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Remediate detected outliers via clipping, dropping, setting to NaN, or median replacement."""
        if result is None:
            result = self.detect(data, columns=columns)

        if action == "none":
            return data.copy()
        if action == "drop":
            return data.loc[~result.row_mask].copy()

        cleaned = data.copy()
        target_cols = [c for c in self._bounds if c in cleaned.columns]

        if action == "clip":
            for col in target_cols:
                low, high = self._bounds[col]
                cleaned[col] = cleaned[col].clip(lower=low, upper=high)
        elif action == "nan":
            if result.cell_mask is not None:
                for col in target_cols:
                    cleaned.loc[result.cell_mask[col], col] = np.nan
            else:
                cleaned.loc[result.row_mask, target_cols] = np.nan
        elif action == "median":
            if result.cell_mask is not None:
                for col in target_cols:
                    cleaned.loc[result.cell_mask[col], col] = self._medians[col]
            else:
                for col in target_cols:
                    cleaned.loc[result.row_mask, col] = self._medians[col]
        else:
            raise ValueError(f"Unsupported outlier action '{action}'.")

        return cleaned
