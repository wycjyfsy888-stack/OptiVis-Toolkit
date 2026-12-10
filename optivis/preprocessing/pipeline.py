"""End-to-end one-click data preprocessing pipeline for mathematical modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from optivis.preprocessing.correlation import CorrelationMethod, CorrelationSummary, analyze_correlation
from optivis.preprocessing.imputer import ImputationReport, ImputeStrategy, MissingValueImputer
from optivis.preprocessing.outliers import (
    OutlierAction,
    OutlierDetectionResult,
    OutlierDetector,
    OutlierMethod,
)
from optivis.preprocessing.scaling import IndicatorDirection, MultiDimScaler, ScalingMethod


@dataclass
class PreprocessingReport:
    """Comprehensive audit bundle produced by :class:`DataPreprocessor`."""

    original_shape: tuple[int, int]
    cleaned_shape: tuple[int, int]
    cleaned_data: pd.DataFrame
    scaled_data: pd.DataFrame
    imputation: ImputationReport
    outliers: OutlierDetectionResult
    correlation: CorrelationSummary | None

    def summary(self) -> str:
        """Return a readable multi-line summary of the preprocessing run."""
        lines = [
            f"Original shape : {self.original_shape}",
            f"Cleaned shape  : {self.cleaned_shape}",
            f"Imputation     : {self.imputation.strategy} "
            f"({self.imputation.total_missing_before} -> {self.imputation.total_missing_after} NaNs)",
            f"Outliers       : {self.outliers.method} "
            f"({self.outliers.outlier_count} rows, {self.outliers.outlier_rate:.1%})",
        ]
        if self.correlation is not None and not self.correlation.top_pairs.empty:
            top = self.correlation.top_pairs.iloc[0]
            lines.append(
                f"Top correlation: {top['feature_a']} <-> {top['feature_b']} "
                f"(r={top['correlation']:+.3f}, {top['significance']})"
            )
        return "\n".join(lines)


class DataPreprocessor:
    """One-click tabular data preprocessing pipeline.

    Chains missing-value imputation, outlier detection & remediation,
    multidimensional scaling, and statistical correlation analysis.
    """

    def __init__(
        self,
        impute_strategy: ImputeStrategy = "knn",
        outlier_method: OutlierMethod = "iqr",
        outlier_action: OutlierAction = "clip",
        outlier_threshold: float | None = None,
        contamination: float | Literal["auto"] = 0.05,
        scaling_method: ScalingMethod = "minmax",
        directions: dict[str, IndicatorDirection] | None = None,
        correlation_method: CorrelationMethod = "pearson",
        random_state: int = 42,
    ) -> None:
        self.imputer = MissingValueImputer(strategy=impute_strategy, random_state=random_state)
        self.outlier_detector = OutlierDetector(
            method=outlier_method,
            threshold=outlier_threshold,
            contamination=contamination,
            random_state=random_state,
        )
        self.outlier_action: OutlierAction = outlier_action
        self.scaler = MultiDimScaler(method=scaling_method, directions=directions)
        self.correlation_method: CorrelationMethod = correlation_method

    def run(
        self,
        data: pd.DataFrame,
        columns: list[str] | None = None,
        compute_correlation: bool = True,
    ) -> PreprocessingReport:
        """Execute the full preprocessing pipeline on ``data``."""
        original_shape = data.shape

        # Step 1: Impute missing values first so multivariate detectors (e.g., Isolation Forest) work cleanly
        imputed = self.imputer.fit_transform(data)
        assert self.imputer.report_ is not None

        # Step 2: Detect and handle outliers
        outlier_result = self.outlier_detector.detect(imputed, columns=columns)
        cleaned = self.outlier_detector.handle(
            imputed,
            result=outlier_result,
            action=self.outlier_action,
            columns=columns,
        )
        if self.outlier_action == "nan":
            cleaned = self.imputer.fit_transform(cleaned)

        # Step 3: Scale numeric features
        scaled = self.scaler.fit_transform(cleaned, columns=columns)

        # Step 4: Statistical correlation summary on cleaned physical-unit data
        corr_summary: CorrelationSummary | None = None
        if compute_correlation:
            num_cols = (
                [c for c in columns if c in cleaned.columns]
                if columns is not None
                else cleaned.select_dtypes(include="number").columns.tolist()
            )
            if len(num_cols) >= 2:
                corr_summary = analyze_correlation(
                    cleaned,
                    method=self.correlation_method,
                    columns=num_cols,
                )

        return PreprocessingReport(
            original_shape=original_shape,
            cleaned_shape=cleaned.shape,
            cleaned_data=cleaned,
            scaled_data=scaled,
            imputation=self.imputer.report_,
            outliers=outlier_result,
            correlation=corr_summary,
        )
