"""MCM A/C-track modeling engines: ODE dynamical systems, rolling-CV forecasting, and Shapley explainability."""

from optivis.modeling.dynamics import (
    BifurcationResult,
    EquilibriumPoint,
    ODEEnsembleResult,
    ODEResult,
    ODESystem,
    PhasePortraitResult,
    lotka_volterra,
    seir_epidemic,
    van_der_pol,
)
from optivis.modeling.explainability import ModelExplainer, ShapleyResult
from optivis.modeling.forecasting import (
    ForecastBenchmarkResult,
    ModelCVMetrics,
    ResidualDiagnostics,
    TimeSeriesBenchmarker,
    compute_residual_diagnostics,
    create_lag_features,
    default_forecast_models,
)

__all__ = [
    "BifurcationResult",
    "EquilibriumPoint",
    "ForecastBenchmarkResult",
    "ModelCVMetrics",
    "ModelExplainer",
    "ODEEnsembleResult",
    "ODEResult",
    "ODESystem",
    "PhasePortraitResult",
    "ResidualDiagnostics",
    "ShapleyResult",
    "TimeSeriesBenchmarker",
    "compute_residual_diagnostics",
    "create_lag_features",
    "default_forecast_models",
    "lotka_volterra",
    "seir_epidemic",
    "van_der_pol",
]
