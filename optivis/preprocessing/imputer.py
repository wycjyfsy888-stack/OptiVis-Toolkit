"""Missing value imputation utilities for scientific and modeling datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
try:
    from sklearn.impute import IterativeImputer, KNNImputer
except ImportError:  # scikit-learn < 1.10 requires experimental opt-in
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer, KNNImputer

ImputeStrategy = Literal["mean", "median", "mode", "knn", "iterative", "interpolate"]


@dataclass
class ImputationReport:
    """Summary of missing values detected and imputed."""

    strategy: ImputeStrategy
    total_missing_before: int
    total_missing_after: int
    missing_by_column: pd.Series
    missing_rate_by_column: pd.Series


class MissingValueImputer:
    """One-click missing value imputer supporting statistical, KNN, MICE, and spline/linear interpolation.

    Parameters
    ----------
    strategy:
        Imputation strategy: ``"mean"``, ``"median"``, ``"mode"``, ``"knn"``,
        ``"iterative"`` (MICE), or ``"interpolate"``.
    n_neighbors:
        Number of neighbors when ``strategy="knn"``.
    max_iter:
        Maximum MICE iterations when ``strategy="iterative"``.
    interpolate_method:
        Pandas interpolation method when ``strategy="interpolate"`` (e.g., ``"linear"``, ``"cubic"``).
    random_state:
        Random seed for iterative imputation.
    """

    def __init__(
        self,
        strategy: ImputeStrategy = "median",
        n_neighbors: int = 5,
        max_iter: int = 10,
        interpolate_method: str = "linear",
        random_state: int = 42,
    ) -> None:
        valid: tuple[str, ...] = ("mean", "median", "mode", "knn", "iterative", "interpolate")
        if strategy not in valid:
            raise ValueError(f"Unsupported imputation strategy '{strategy}'. Choose from {valid}.")
        self.strategy: ImputeStrategy = strategy
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.interpolate_method = interpolate_method
        self.random_state = random_state

        self._numeric_cols: list[str] = []
        self._categorical_cols: list[str] = []
        self._fill_values: dict[str, float | str] = {}
        self._sklearn_imputer: KNNImputer | IterativeImputer | None = None
        self.report_: ImputationReport | None = None

    def fit(self, data: pd.DataFrame) -> MissingValueImputer:
        """Learn imputation statistics from ``data``."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("MissingValueImputer expects a pandas DataFrame.")
        if data.empty:
            raise ValueError("Cannot fit imputer on an empty DataFrame.")

        self._numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        self._categorical_cols = [c for c in data.columns if c not in self._numeric_cols]
        self._fill_values = {}
        self._sklearn_imputer = None

        for col in self._categorical_cols:
            mode_vals = data[col].dropna().mode()
            self._fill_values[col] = mode_vals.iloc[0] if not mode_vals.empty else ""

        if self._numeric_cols:
            num_df = data[self._numeric_cols]
            if self.strategy == "mean":
                self._fill_values.update(num_df.mean().fillna(0.0).to_dict())
            elif self.strategy == "median":
                self._fill_values.update(num_df.median().fillna(0.0).to_dict())
            elif self.strategy == "mode":
                for col in self._numeric_cols:
                    mode_vals = num_df[col].dropna().mode()
                    self._fill_values[col] = float(mode_vals.iloc[0]) if not mode_vals.empty else 0.0
            elif self.strategy == "knn":
                n_nb = max(1, min(self.n_neighbors, len(num_df)))
                self._sklearn_imputer = KNNImputer(n_neighbors=n_nb)
                self._sklearn_imputer.fit(num_df)
            elif self.strategy == "iterative":
                self._sklearn_imputer = IterativeImputer(
                    max_iter=self.max_iter,
                    random_state=self.random_state,
                )
                self._sklearn_imputer.fit(num_df)
            elif self.strategy == "interpolate":
                # Fallback values if leading/trailing values remain NaN after interpolation
                self._fill_values.update(num_df.median().fillna(0.0).to_dict())

        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values in ``data`` using fitted parameters."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("MissingValueImputer expects a pandas DataFrame.")

        missing_before = data.isna().sum()
        result = data.copy()

        for col in self._categorical_cols:
            if col in result.columns:
                result[col] = result[col].fillna(self._fill_values.get(col, ""))

        num_cols_present = [c for c in self._numeric_cols if c in result.columns]
        if num_cols_present:
            if self.strategy in ("mean", "median", "mode"):
                for col in num_cols_present:
                    result[col] = result[col].fillna(self._fill_values.get(col, 0.0))
            elif self.strategy in ("knn", "iterative"):
                if self._sklearn_imputer is None:
                    raise RuntimeError("Imputer must be fitted before calling transform().")
                imputed_arr = self._sklearn_imputer.transform(result[num_cols_present])
                result[num_cols_present] = imputed_arr
            elif self.strategy == "interpolate":
                interp_df = result[num_cols_present].interpolate(
                    method=self.interpolate_method,
                    limit_direction="both",
                )
                for col in num_cols_present:
                    interp_df[col] = interp_df[col].fillna(self._fill_values.get(col, 0.0))
                result[num_cols_present] = interp_df

        missing_after = int(result.isna().sum().sum())
        self.report_ = ImputationReport(
            strategy=self.strategy,
            total_missing_before=int(missing_before.sum()),
            total_missing_after=missing_after,
            missing_by_column=missing_before,
            missing_rate_by_column=(missing_before / max(len(data), 1)),
        )
        return result

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit imputer on ``data`` and return the imputed DataFrame."""
        return self.fit(data).transform(data)
