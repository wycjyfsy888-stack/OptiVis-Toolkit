"""Data preprocessing pipeline: imputation, outlier detection, scaling, and correlation."""

from optivis.preprocessing.correlation import (
    CorrelationMethod,
    CorrelationSummary,
    analyze_correlation,
    compute_vif,
)
from optivis.preprocessing.imputer import ImputationReport, ImputeStrategy, MissingValueImputer
from optivis.preprocessing.outliers import (
    OutlierAction,
    OutlierDetectionResult,
    OutlierDetector,
    OutlierMethod,
)
from optivis.preprocessing.pipeline import DataPreprocessor, PreprocessingReport
from optivis.preprocessing.scaling import (
    IndicatorDirection,
    MultiDimScaler,
    ScalingMethod,
    positivize_series,
)

__all__ = [
    "CorrelationMethod",
    "CorrelationSummary",
    "DataPreprocessor",
    "ImputationReport",
    "ImputeStrategy",
    "IndicatorDirection",
    "MissingValueImputer",
    "MultiDimScaler",
    "OutlierAction",
    "OutlierDetectionResult",
    "OutlierDetector",
    "OutlierMethod",
    "PreprocessingReport",
    "ScalingMethod",
    "analyze_correlation",
    "compute_vif",
    "positivize_series",
]
